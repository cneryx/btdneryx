use crate::config::MapConfig;
use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;

const PATH_LUT_STEP_PX: f32 = 2.0;

pub const TERRAIN_LAND: u8 = 0;
pub const TERRAIN_TRACK: u8 = 1;
pub const TERRAIN_WATER: u8 = 2;
pub const TERRAIN_BLOCKED: u8 = 3;

pub const NUM_DART_ZONES: usize = 16;
pub const NUM_ACE_ZONES: usize = 4;
pub const NUM_FARM_SLOTS: usize = 16;
pub const NUM_PLACE_ZONES: usize = NUM_DART_ZONES + NUM_ACE_ZONES; // 20
pub const ZONE_FEAT_DIM: usize = 10;

/// v4 Unrestricted Coarse-to-Fine Spatial Placement Grid:
///   - Coarse: 30 x 40 = 1,200 blocks (16x16 px each across full 480x640 pitch, 19 u64 words)
///   - Fine:   8 x 8   = 64 sub-pixels per coarse block (2x2 px exact = full 240x320 = 76,800 spots, 1 u64 word!)
/// Exact 1:1 pixel parity with empirical 240x320 *_terrain.png LUTs; zero heuristic spot pruning!
pub const SPATIAL_W: usize = 30;
pub const SPATIAL_H: usize = 40;
pub const SPATIAL_CELLS: usize = SPATIAL_W * SPATIAL_H; // 1200 coarse blocks
pub const SPATIAL_WORDS: usize = (SPATIAL_CELLS + 63) / 64; // 19 u64 words
pub const SPATIAL_FINE_W: usize = 8;
pub const SPATIAL_FINE_H: usize = 8;
pub const SPATIAL_FINE_CELLS: usize = SPATIAL_FINE_W * SPATIAL_FINE_H; // 64 exact 2x2px sub-pixels (1 u64!)
pub const SPATIAL_FEAT_DIM: usize = 11;

/// Legacy Offside fixed anchor zones (preserved bit-for-bit for v2 checkpoint compatibility).
pub const OFFSIDE_LEGACY_DART_ZONES: [[f32; 2]; NUM_DART_ZONES] = [
    [444.0, 168.0],
    [418.0, 290.0],
    [340.0, 112.0],
    [344.0, 190.0],
    [244.0, 154.0],
    [294.0, 256.0],
    [372.0, 272.0],
    [348.0, 384.0],
    [426.0, 394.0],
    [268.0, 474.0],
    [354.0, 578.0],
    [238.0, 316.0],
    [242.0, 434.0],
    [124.0, 525.0],
    [102.0, 432.0],
    [136.0, 286.0],
];

pub const OFFSIDE_LEGACY_ACE_ZONES: [[f32; 2]; NUM_ACE_ZONES] = [
    [150.0, 205.0],
    [428.0, 535.0],
    [135.0, 145.0],
    [430.0, 120.0],
];

pub const OFFSIDE_LEGACY_FARM_SLOTS: [[f32; 2]; NUM_FARM_SLOTS] = [
    [74.0, 82.0],
    [144.0, 82.0],
    [214.0, 82.0],
    [284.0, 82.0],
    [74.0, 148.0],
    [144.0, 148.0],
    [214.0, 148.0],
    [74.0, 214.0],
    [144.0, 214.0],
    [426.0, 84.0],
    [74.0, 548.0],
    [426.0, 482.0],
    [246.0, 548.0],
    [426.0, 552.0],
    [74.0, 482.0],
    [246.0, 482.0],
];

#[derive(Debug, Clone)]
pub struct ArcLengthPath {
    pub waypoints: Vec<[f32; 2]>,
    pub total_length: f32,
    samples: Vec<[f32; 2]>,
    inv_step: f32,
}

impl ArcLengthPath {
    pub fn from_waypoints(waypoints: &[[f32; 2]]) -> Self {
        assert!(waypoints.len() >= 2, "Track path needs at least 2 waypoints");

        let mut cum = Vec::with_capacity(waypoints.len());
        cum.push(0.0_f32);
        let mut total = 0.0_f32;
        for w in waypoints.windows(2) {
            let dx = w[1][0] - w[0][0];
            let dy = w[1][1] - w[0][1];
            total += (dx * dx + dy * dy).sqrt();
            cum.push(total);
        }

        let num_samples = ((total / PATH_LUT_STEP_PX).ceil() as usize).max(2) + 1;
        let mut samples = Vec::with_capacity(num_samples + 2);
        let mut seg = 0usize;

        for i in 0..num_samples {
            let d = (i as f32 * PATH_LUT_STEP_PX).min(total);
            while seg + 1 < cum.len() - 1 && cum[seg + 1] < d {
                seg += 1;
            }
            let seg_len = (cum[seg + 1] - cum[seg]).max(1e-6);
            let t = ((d - cum[seg]) / seg_len).clamp(0.0, 1.0);
            let p0 = waypoints[seg];
            let p1 = waypoints[seg + 1];
            samples.push([p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t]);
        }
        // Duplicate terminal sentinel so branchless `sample_pos_inbounds` never reads OOB even on rounding edge cases.
        let last_pt = *samples.last().unwrap();
        samples.push(last_pt);
        samples.push(last_pt);

        Self {
            waypoints: waypoints.to_vec(),
            total_length: total,
            samples,
            inv_step: 1.0 / PATH_LUT_STEP_PX,
        }
    }

    #[inline]
    pub fn samples(&self) -> &[[f32; 2]] {
        &self.samples[..self.samples.len() - 2]
    }

    /// O(1) arc-length position lookup via precomputed 2px LUT.
    #[inline]
    pub fn sample_pos(&self, dist: f32) -> (f32, f32) {
        if dist <= 0.0 {
            let p = self.samples[0];
            return (p[0], p[1]);
        }
        if dist >= self.total_length {
            let p = *self.samples.last().unwrap();
            return (p[0], p[1]);
        }
        self.sample_pos_inbounds(dist)
    }

    /// Fast unchecked LUT lookup for callers that already verified `0.0 <= dist < self.total_length`.
    #[inline(always)]
    pub fn sample_pos_inbounds(&self, dist: f32) -> (f32, f32) {
        let f = dist * self.inv_step;
        let idx = unsafe { f.to_int_unchecked::<usize>() };
        let frac = f - idx as f32;
        let a = unsafe { *self.samples.get_unchecked(idx) };
        let b = unsafe { *self.samples.get_unchecked(idx + 1) };
        (a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac)
    }

    #[inline]
    pub fn min_dist_to_point_sq(&self, px: f32, py: f32) -> f32 {
        let mut best_sq = f32::INFINITY;
        for w in self.waypoints.windows(2) {
            let d2 = dist_point_to_segment_sq(px, py, w[0][0], w[0][1], w[1][0], w[1][1]);
            if d2 < best_sq {
                best_sq = d2;
            }
        }
        best_sq
    }

    pub fn min_dist_to_point(&self, px: f32, py: f32) -> f32 {
        self.min_dist_to_point_sq(px, py).sqrt()
    }
}

/// Deterministic map-specific placement zones + static geometric descriptors (shared between Rust sim & live bridge!).
#[derive(Debug, Clone)]
pub struct TacticalZones {
    pub dart_zones: [[f32; 2]; NUM_DART_ZONES],
    pub dart_valid: [bool; NUM_DART_ZONES],
    pub ace_zones: [[f32; 2]; NUM_ACE_ZONES],
    pub ace_valid: [bool; NUM_ACE_ZONES],
    pub farm_slots: [[f32; 2]; NUM_FARM_SLOTS],
    pub farm_valid: [bool; NUM_FARM_SLOTS],
    pub max_farm_slots: u8,
    /// Static geometric descriptors for 16 Dart + 4 Ace zones:
    /// `[valid, x_norm, y_norm, cov_r1_norm, cov_r2_norm, straightaway_score, bend_score, mean_track_frac, min_track_frac, occupied(0.0)]`
    pub zone_feats: [[f32; ZONE_FEAT_DIM]; NUM_PLACE_ZONES],
    /// Precomputed bitmask of AI lanes within 92px of each Dart zone (bit `li` set iff `min_dist_sq <= 92^2`).
    pub dart_zone_ai_lane_mask: [u8; NUM_DART_ZONES],
    /// Precomputed bitmask of Sent lanes within 92px of each Dart zone (empty when `same_paths`).
    pub dart_zone_sent_lane_mask: [u8; NUM_DART_ZONES],
}

/// Full-map unrestricted Coarse-to-Fine 30x40 x 8x8 (= 240x320 = 76,800 exact 2px positions)
/// spatial placement grid. Every legal 2x2px pixel on the map is directly selectable!
#[derive(Debug, Clone)]
pub struct SpatialGrid {
    pub cell_w: f32,     // 16.0 px
    pub cell_h: f32,     // 16.0 px
    pub inv_cell_w: f32, // 1/16
    pub inv_cell_h: f32, // 1/16
    pub sub_w: f32,      // 2.0 px
    pub sub_h: f32,      // 2.0 px
    /// Exact static 64-bit sub-pixel legality mask per coarse block (`[Dart, Farm, Ace]`, each len 1200).
    pub fine_static: [Vec<u64>; 3],
    /// Exact static 1200-bit coarse block legality mask (`[Dart, Farm, Ace]`, bit c set iff `fine_static[k][c] != 0`).
    pub coarse_static: [[u64; SPATIAL_WORDS]; 3],
    /// Neutral raw geometric descriptors per coarse block (`1200` entries):
    /// `[valid_dart, x_norm, y_norm, dist_to_track_norm, cov_r55_norm, cov_r132_norm, straight_norm, bend_norm, ai_mean_frac, farm_clear_norm, sent_mean_frac]`
    pub cell_feats: Vec<[f32; SPATIAL_FEAT_DIM]>,
}

/// Live dynamic coarse + fine legal masks for `[Dart, Farm, Ace]`.
#[derive(Debug, Clone)]
pub struct LiveSpatialMasks {
    pub coarse: [[u64; SPATIAL_WORDS]; 3],
    pub fine: [Vec<u64>; 3],
}

/// Compact 464-byte live coarse legality mask for `[Dart, Farm, Ace]` (64x smaller than `LiveSpatialMasks`!).
/// Exact 64-bit fine masks are computed on-demand via `SpatialGrid::fine_mask_for_cell`, eliminating
/// 88+ MB of L3-thrashing per-env fine arrays and 28.8 KB memcpys on every placement/reset!
#[derive(Debug, Clone, Copy)]
pub struct LiveCoarseMasks {
    pub coarse: [[u64; SPATIAL_WORDS]; 3],
    pub tower_count: usize,
    pub last_tail_id: u32,
}

impl LiveCoarseMasks {
    #[inline]
    pub fn from_static(coarse_static: [[u64; SPATIAL_WORDS]; 3]) -> Self {
        Self {
            coarse: coarse_static,
            tower_count: 0,
            last_tail_id: u32::MAX,
        }
    }

    #[inline]
    pub fn invalidate(&mut self) {
        self.tower_count = usize::MAX;
        self.last_tail_id = u32::MAX;
    }
}

impl SpatialGrid {
    pub fn empty(width: f32, height: f32) -> Self {
        let cell_w = width / SPATIAL_W as f32;
        let cell_h = height / SPATIAL_H as f32;
        let sub_w = cell_w / SPATIAL_FINE_W as f32;
        let sub_h = cell_h / SPATIAL_FINE_H as f32;
        Self {
            cell_w,
            cell_h,
            inv_cell_w: 1.0 / cell_w.max(1e-5),
            inv_cell_h: 1.0 / cell_h.max(1e-5),
            sub_w,
            sub_h,
            fine_static: [
                vec![0u64; SPATIAL_CELLS],
                vec![0u64; SPATIAL_CELLS],
                vec![0u64; SPATIAL_CELLS],
            ],
            coarse_static: [[0u64; SPATIAL_WORDS]; 3],
            cell_feats: vec![[0.0; SPATIAL_FEAT_DIM]; SPATIAL_CELLS],
        }
    }

    /// Exact canonical `(x, y)` coordinate for `(coarse_cell in 0..1200, fine_sub in 0..64)`.
    #[inline(always)]
    pub fn cell_sub_to_xy(&self, coarse: usize, fine: usize) -> [f32; 2] {
        let gx = coarse % SPATIAL_W;
        let gy = coarse / SPATIAL_W;
        let sx = fine & 7;
        let sy = fine >> 3;
        let x = gx as f32 * self.cell_w + (sx as f32 + 0.5) * self.sub_w;
        let y = gy as f32 * self.cell_h + (sy as f32 + 0.5) * self.sub_h;
        [x, y]
    }

    /// Computes the exact 64-bit (`8x8` at 2px) legal fine mask for a single `(tower_slot, coarse_cell)`
    /// on-demand in ~20-50 ns with zero heap allocations. Bit-for-bit identical to `LiveSpatialMasks::fine`.
    #[inline]
    pub fn fine_mask_for_cell(
        &self,
        slot: usize,
        cidx: usize,
        towers: &[crate::tower::Tower],
        tcfg: &crate::config::TowersConfig,
    ) -> u64 {
        let mut bits = self.fine_static[slot][cidx];
        if bits == 0 || towers.is_empty() {
            return bits;
        }
        let place_r = match slot {
            0 => tcfg.dart_monkey.footprint_radius,
            1 => tcfg.banana_farm.footprint_radius,
            _ => tcfg.monkey_ace.footprint_radius,
        };
        let gx = cidx % SPATIAL_W;
        let gy = cidx / SPATIAL_W;
        let cx0 = gx as f32 * self.cell_w;
        let cy0 = gy as f32 * self.cell_h;
        let cx1 = cx0 + self.cell_w;
        let cy1 = cy0 + self.cell_h;

        for t in towers {
            let min_d = place_r + t.my_footprint(tcfg);
            let min_d2 = min_d * min_d;
            let tx = t.x;
            let ty = t.y;
            // Fast AABB-to-circle reject (~95% of towers exit in 4 flops!)
            let dx_near = if tx < cx0 { cx0 - tx } else if tx > cx1 { tx - cx1 } else { 0.0 };
            let dy_near = if ty < cy0 { cy0 - ty } else if ty > cy1 { ty - cy1 } else { 0.0 };
            if dx_near * dx_near + dy_near * dy_near >= min_d2 {
                continue;
            }
            // Fast full-block interior clear: if farthest corner is inside min_d, all 64 sub-pixels are blocked!
            let fdx = (cx0 - tx).abs().max((cx1 - tx).abs());
            let fdy = (cy0 - ty).abs().max((cy1 - ty).abs());
            if fdx * fdx + fdy * fdy < min_d2 {
                return 0;
            }
            let mut rem = bits;
            while rem != 0 {
                let sub = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let sx = sub & 7;
                let sy = sub >> 3;
                let px = cx0 + (sx as f32 + 0.5) * self.sub_w;
                let py = cy0 + (sy as f32 + 0.5) * self.sub_h;
                let dx = px - tx;
                let dy = py - ty;
                if dx * dx + dy * dy < min_d2 {
                    bits &= !(1u64 << sub);
                }
            }
            if bits == 0 {
                return 0;
            }
        }
        bits
    }

    /// Computes stack-allocated compact `LiveCoarseMasks` (464 bytes, zero heap allocation).
    #[inline]
    pub fn compute_coarse_masks(
        &self,
        towers: &[crate::tower::Tower],
        tcfg: &crate::config::TowersConfig,
    ) -> LiveCoarseMasks {
        let mut live = LiveCoarseMasks::from_static(self.coarse_static);
        live.invalidate();
        self.update_coarse_masks_into(towers, tcfg, &mut live);
        live
    }

    /// Zero-allocation exact update of compact `LiveCoarseMasks`:
    ///   - Empty towers: 456-byte static copy (~15 ns)
    ///   - Monotonic single-tower append (90%+ of updates): checks ONLY the ~12 coarse cells in the
    ///     new tower's footprint bbox (exact even for multi-tower partial-cell overlap because
    ///     `fine_mask_for_cell` checks all towers!)
    ///   - Sell/reset/multi-change: clean full bbox pass from `coarse_static`
    ///
    /// **Contract**: Callers reusing `live` across `MatchState::reset*` or a map swap MUST call
    /// `live.invalidate()` first (since entity IDs reset to 1 on match reset).
    pub fn update_coarse_masks_into(
        &self,
        towers: &[crate::tower::Tower],
        tcfg: &crate::config::TowersConfig,
        live: &mut LiveCoarseMasks,
    ) {
        let n_t = towers.len();
        if n_t == 0 {
            live.coarse = self.coarse_static;
            live.tower_count = 0;
            live.last_tail_id = u32::MAX;
            return;
        }
        let place_radii = [
            tcfg.dart_monkey.footprint_radius,
            tcfg.banana_farm.footprint_radius,
            tcfg.monkey_ace.footprint_radius,
        ];
        // Safe monotonic append check: tower IDs strictly increase and push() only appends at the end.
        // If len == prev_len + 1 and the previous last tower's id is unchanged, NO earlier tower was sold/moved!
        let prev_len = live.tower_count;
        let is_monotonic_append = prev_len != usize::MAX
            && n_t == prev_len + 1
            && (prev_len == 0 || towers[prev_len - 1].id == live.last_tail_id);

        let scan_slice = if is_monotonic_append {
            &towers[prev_len..n_t]
        } else {
            live.coarse = self.coarse_static;
            towers
        };

        for t in scan_slice {
            let tr = t.my_footprint(tcfg);
            let tx = t.x;
            let ty = t.y;
            for k in 0..3 {
                let min_d = place_radii[k] + tr;
                let x_lo = (((tx - min_d) * self.inv_cell_w).floor() as isize)
                    .clamp(0, SPATIAL_W as isize - 1) as usize;
                let x_hi = (((tx + min_d) * self.inv_cell_w).floor() as isize)
                    .clamp(0, SPATIAL_W as isize - 1) as usize;
                let y_lo = (((ty - min_d) * self.inv_cell_h).floor() as isize)
                    .clamp(0, SPATIAL_H as isize - 1) as usize;
                let y_hi = (((ty + min_d) * self.inv_cell_h).floor() as isize)
                    .clamp(0, SPATIAL_H as isize - 1) as usize;
                let cm = &mut live.coarse[k];
                for gy in y_lo..=y_hi {
                    let row = gy * SPATIAL_W;
                    for gx in x_lo..=x_hi {
                        let cidx = row + gx;
                        let word = cidx >> 6;
                        let bit = 1u64 << (cidx & 63);
                        if (cm[word] & bit) == 0 {
                            continue;
                        }
                        if self.fine_mask_for_cell(k, cidx, towers, tcfg) == 0 {
                            cm[word] &= !bit;
                        }
                    }
                }
            }
        }
        live.tower_count = n_t;
        live.last_tail_id = towers[n_t - 1].id;
    }

    /// Nearest exact legal `(coarse_cell, fine_sub, fine_mask_u64)` using compact `LiveCoarseMasks`
    /// and on-demand `fine_mask_for_cell` (zero heap allocation!).
    pub fn nearest_legal_cell_sub_coarse(
        &self,
        slot: usize,
        x: f32,
        y: f32,
        coarse: &[u64; SPATIAL_WORDS],
        towers: &[crate::tower::Tower],
        tcfg: &crate::config::TowersConfig,
    ) -> Option<(usize, usize, u64)> {
        let gx = ((x * self.inv_cell_w) as isize).clamp(0, SPATIAL_W as isize - 1) as usize;
        let gy = ((y * self.inv_cell_h) as isize).clamp(0, SPATIAL_H as isize - 1) as usize;
        let c0 = gy * SPATIAL_W + gx;
        let mut best: Option<(usize, usize, u64)> = None;
        let mut best_d2 = f32::INFINITY;
        if (coarse[c0 >> 6] & (1u64 << (c0 & 63))) != 0 {
            let fm0 = self.fine_mask_for_cell(slot, c0, towers, tcfg);
            let mut rem = fm0;
            while rem != 0 {
                let sub = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let [px, py] = self.cell_sub_to_xy(c0, sub);
                let d2 = (px - x) * (px - x) + (py - y) * (py - y);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = Some((c0, sub, fm0));
                }
            }
            if best_d2 <= 4.0 {
                return best;
            }
        }
        for w in 0..SPATIAL_WORDS {
            let mut cbits = coarse[w];
            while cbits != 0 {
                let tz = cbits.trailing_zeros() as usize;
                let cidx = (w << 6) + tz;
                cbits &= cbits - 1;
                if cidx >= SPATIAL_CELLS {
                    break;
                }
                let bx = (cidx % SPATIAL_W) as f32 * self.cell_w;
                let by = (cidx / SPATIAL_W) as f32 * self.cell_h;
                let dx_box = if x < bx { bx - x } else if x > bx + self.cell_w { x - (bx + self.cell_w) } else { 0.0 };
                let dy_box = if y < by { by - y } else if y > by + self.cell_h { y - (by + self.cell_h) } else { 0.0 };
                if dx_box * dx_box + dy_box * dy_box >= best_d2 {
                    continue;
                }
                let fm = self.fine_mask_for_cell(slot, cidx, towers, tcfg);
                let mut rem = fm;
                while rem != 0 {
                    let sub = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let [px, py] = self.cell_sub_to_xy(cidx, sub);
                    let d2 = (px - x) * (px - x) + (py - y) * (py - y);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best = Some((cidx, sub, fm));
                    }
                }
            }
        }
        best
    }

    /// Exact O(n_towers * local_coarse_bbox) live 2px-resolution legal masks for `[Dart, Farm, Ace]`.
    pub fn compute_live_masks(
        &self,
        towers: &[crate::tower::Tower],
        tcfg: &crate::config::TowersConfig,
    ) -> LiveSpatialMasks {
        let mut live = LiveSpatialMasks {
            coarse: self.coarse_static,
            fine: self.fine_static.clone(),
        };
        self.update_live_masks_into(towers, tcfg, &mut live);
        live
    }

    /// Zero-allocation in-place update of `live` masks for `[Dart, Farm, Ace]`.
    pub fn update_live_masks_into(
        &self,
        towers: &[crate::tower::Tower],
        tcfg: &crate::config::TowersConfig,
        live: &mut LiveSpatialMasks,
    ) {
        live.coarse = self.coarse_static;
        for k in 0..3 {
            live.fine[k].copy_from_slice(&self.fine_static[k]);
        }
        if towers.is_empty() {
            return;
        }
        let place_radii = [
            tcfg.dart_monkey.footprint_radius,
            tcfg.banana_farm.footprint_radius,
            tcfg.monkey_ace.footprint_radius,
        ];
        for t in towers {
            let tr = t.my_footprint(tcfg);
            let tx = t.x;
            let ty = t.y;
            for k in 0..3 {
                let min_d = place_radii[k] + tr;
                let min_d2 = min_d * min_d;
                let x_lo = (((tx - min_d) * self.inv_cell_w).floor() as isize).clamp(0, SPATIAL_W as isize - 1) as usize;
                let x_hi = (((tx + min_d) * self.inv_cell_w).floor() as isize).clamp(0, SPATIAL_W as isize - 1) as usize;
                let y_lo = (((ty - min_d) * self.inv_cell_h).floor() as isize).clamp(0, SPATIAL_H as isize - 1) as usize;
                let y_hi = (((ty + min_d) * self.inv_cell_h).floor() as isize).clamp(0, SPATIAL_H as isize - 1) as usize;
                let cm = &mut live.coarse[k];
                let fm = &mut live.fine[k];
                for gy in y_lo..=y_hi {
                    let row = gy * SPATIAL_W;
                    let cy0 = gy as f32 * self.cell_h;
                    for gx in x_lo..=x_hi {
                        let cidx = row + gx;
                        let mut bits = fm[cidx];
                        if bits == 0 {
                            continue;
                        }
                        let cx0 = gx as f32 * self.cell_w;
                        // Fast full-block interior clear: if farthest corner is inside min_d, clear all 64 bits at once!
                        let fdx = (cx0 - tx).abs().max((cx0 + self.cell_w - tx).abs());
                        let fdy = (cy0 - ty).abs().max((cy0 + self.cell_h - ty).abs());
                        if fdx * fdx + fdy * fdy < min_d2 {
                            fm[cidx] = 0;
                            cm[cidx >> 6] &= !(1u64 << (cidx & 63));
                            continue;
                        }
                        let mut rem = bits;
                        while rem != 0 {
                            let sub = rem.trailing_zeros() as usize;
                            rem &= rem - 1;
                            let sx = sub & 7;
                            let sy = sub >> 3;
                            let px = cx0 + (sx as f32 + 0.5) * self.sub_w;
                            let py = cy0 + (sy as f32 + 0.5) * self.sub_h;
                            let dx = px - tx;
                            let dy = py - ty;
                            if dx * dx + dy * dy < min_d2 {
                                bits &= !(1u64 << sub);
                            }
                        }
                        fm[cidx] = bits;
                        if bits == 0 {
                            cm[cidx >> 6] &= !(1u64 << (cidx & 63));
                        }
                    }
                }
            }
        }
    }

    /// Maps an arbitrary `(x, y)` coordinate to its nearest exact legal `(coarse_cell, fine_sub)` pair!
    pub fn nearest_legal_cell_sub(
        &self,
        slot: usize,
        x: f32,
        y: f32,
        live: &LiveSpatialMasks,
    ) -> Option<(usize, usize)> {
        let cm = &live.coarse[slot];
        let fm = &live.fine[slot];
        // Fast path: check the containing coarse block first!
        let gx = ((x * self.inv_cell_w) as isize).clamp(0, SPATIAL_W as isize - 1) as usize;
        let gy = ((y * self.inv_cell_h) as isize).clamp(0, SPATIAL_H as isize - 1) as usize;
        let c0 = gy * SPATIAL_W + gx;
        let mut best: Option<(usize, usize)> = None;
        let mut best_d2 = f32::INFINITY;
        if fm[c0] != 0 {
            let mut rem = fm[c0];
            while rem != 0 {
                let sub = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let [px, py] = self.cell_sub_to_xy(c0, sub);
                let d2 = (px - x) * (px - x) + (py - y) * (py - y);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = Some((c0, sub));
                }
            }
            if best_d2 <= 4.0 {
                return best;
            }
        }
        // Full exact fallback over all legal coarse blocks
        for w in 0..SPATIAL_WORDS {
            let mut cbits = cm[w];
            while cbits != 0 {
                let tz = cbits.trailing_zeros() as usize;
                let cidx = (w << 6) + tz;
                cbits &= cbits - 1;
                if cidx >= SPATIAL_CELLS {
                    break;
                }
                // Lower-bound distance to coarse block AABB
                let bx = (cidx % SPATIAL_W) as f32 * self.cell_w;
                let by = (cidx / SPATIAL_W) as f32 * self.cell_h;
                let dx_box = if x < bx { bx - x } else if x > bx + self.cell_w { x - (bx + self.cell_w) } else { 0.0 };
                let dy_box = if y < by { by - y } else if y > by + self.cell_h { y - (by + self.cell_h) } else { 0.0 };
                if dx_box * dx_box + dy_box * dy_box >= best_d2 {
                    continue;
                }
                let mut rem = fm[cidx];
                while rem != 0 {
                    let sub = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let [px, py] = self.cell_sub_to_xy(cidx, sub);
                    let d2 = (px - x) * (px - x) + (py - y) * (py - y);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best = Some((cidx, sub));
                    }
                }
            }
        }
        best
    }
}

#[derive(Debug, Clone)]
pub struct BattleMap {
    pub name: String,
    pub slug: String,
    pub width: f32,
    pub height: f32,
    pub min_x: f32,
    pub max_x: f32,
    pub min_y: f32,
    pub max_y: f32,
    pub track_collision_half_width: f32,
    /// Primary lane 0 AI path (kept for zero-friction backward compatibility).
    pub ai_path: ArcLengthPath,
    /// Primary lane 0 Sent path.
    pub sent_path: ArcLengthPath,
    /// All AI lanes (1+ lanes; split-lane maps alternate across these).
    pub ai_paths: Vec<ArcLengthPath>,
    /// All Sent lanes (1+ lanes).
    pub sent_paths: Vec<ArcLengthPath>,
    /// Precomputed reciprocals `1.0 / total_length.max(1.0)` for AI lanes.
    pub inv_ai_lane_len: Vec<f32>,
    /// Precomputed reciprocals `1.0 / total_length.max(1.0)` for Sent lanes.
    pub inv_sent_lane_len: Vec<f32>,
    pub same_paths: bool,
    pub single_lane: bool,
    pub target_rbs: f32,
    lut_cell: f32,
    inv_lut_cell: f32,
    lut_w: usize,
    lut_h: usize,
    /// Precomputed distance from each grid cell center to the nearest track segment across all lanes.
    track_dist_lut: Vec<f32>,
    /// O(1) terrain type grid (`0=LAND, 1=TRACK, 2=WATER, 3=BLOCKED`).
    terrain_lut: Vec<u8>,
    /// True if `terrain_lut` came from an empirically measured BTDB1 Dart/Boat hover sweep PNG
    /// (where `LAND` already accounts for Dart's 12px footprint!).
    pub has_empirical_terrain: bool,
    /// True if `terrain_lut` has non-analytic water/obstacle cutouts (either empirical PNG or synthetic obstacles).
    pub has_terrain_mask: bool,
    /// Exact Euclidean clearance (px) from each `LAND` cell to nearest non-`LAND` cell.
    land_clear_lut: Vec<f32>,
    /// Exact Euclidean clearance (px) from each `WATER` cell to nearest non-`WATER` cell.
    water_clear_lut: Vec<f32>,
    /// Fraction of map area that is placeable water (`0.0..1.0`).
    pub water_frac: f32,
    /// Optional empirically refined 1px high-elo Dart priority spots from TOML.
    pub priority_spots: Vec<[f32; 2]>,
    /// Precomputed deterministic geometric tactical zones (16 Dart + 4 Ace + 16 Farm + 20x10 descriptors).
    pub tactical_zones: TacticalZones,
    /// Precomputed v4 unrestricted 60x80 (4,800-cell) legal spatial placement grid.
    pub spatial_grid: SpatialGrid,
    /// Candidate RL placement grid points across map (filtered statically by bounds).
    pub rl_grid_points: Vec<[f32; 2]>,
    /// Precomputed exact distance from each `rl_grid_points[i]` to the nearest track segment.
    rl_grid_track_dist: Vec<f32>,
    pub rl_grid_step: f32,
    pub inv_rl_grid_step: f32,
    pub rl_grid_w: usize,
    pub rl_grid_h: usize,
    /// L1-resident precomputed static validity bitsets keyed by `(radius_bits, is_water)`.
    /// Bit `i` is 1 iff `rl_grid_points[i]` passes the exact static placement check.
    static_valid_bitsets: Vec<(u32, bool, [u64; 70])>,
}

/// Backward-compatible alias for all v1/v2 callers.
pub type OffsideMap = BattleMap;

/// Exact O(W*H) 2D Euclidean distance transform (Felzenszwalb & Huttenlocher 2012)
/// returning distance in PIXELS from every cell where `inside[i] == true` to the nearest `false` cell.
fn euclidean_clearance_px(inside: &[bool], w: usize, h: usize, cell_px: f32) -> Vec<f32> {
    let inf = 1e12_f32;
    let mut f = vec![0.0_f32; w * h];
    for i in 0..(w * h) {
        f[i] = if inside[i] { inf } else { 0.0 };
    }
    let max_dim = w.max(h);
    let mut v = vec![0usize; max_dim];
    let mut z = vec![0.0_f32; max_dim + 1];
    let mut d = vec![0.0_f32; max_dim];

    let dt1d = |src: &[f32], n: usize, dst: &mut [f32], v: &mut [usize], z: &mut [f32]| {
        let mut k = 0usize;
        v[0] = 0;
        z[0] = f32::NEG_INFINITY;
        z[1] = f32::INFINITY;
        for q in 1..n {
            let fq = src[q];
            if fq >= inf * 0.5 {
                continue;
            }
            loop {
                let r = v[k];
                let fr = src[r];
                let s = ((fq + (q * q) as f32) - (fr + (r * r) as f32)) / (2.0 * (q as f32 - r as f32));
                if s <= z[k] {
                    if k == 0 {
                        v[0] = q;
                        z[0] = f32::NEG_INFINITY;
                        z[1] = f32::INFINITY;
                        break;
                    }
                    k -= 1;
                } else {
                    k += 1;
                    v[k] = q;
                    z[k] = s;
                    z[k + 1] = f32::INFINITY;
                    break;
                }
            }
        }
        // Handle all-inf case
        if src[v[0]] >= inf * 0.5 {
            dst[..n].fill(inf);
            return;
        }
        let mut kk = 0usize;
        for q in 0..n {
            while z[kk + 1] < q as f32 {
                kk += 1;
            }
            let diff = q as f32 - v[kk] as f32;
            dst[q] = diff * diff + src[v[kk]];
        }
    };

    // Pass 1: along rows
    let mut tmp = vec![0.0_f32; w * h];
    for y in 0..h {
        let row = &f[y * w..(y + 1) * w];
        dt1d(row, w, &mut d[..w], &mut v, &mut z);
        tmp[y * w..(y + 1) * w].copy_from_slice(&d[..w]);
    }
    // Pass 2: along columns
    let mut col_in = vec![0.0_f32; h];
    let mut out = vec![0.0_f32; w * h];
    for x in 0..w {
        for y in 0..h {
            col_in[y] = tmp[y * w + x];
        }
        dt1d(&col_in, h, &mut d[..h], &mut v, &mut z);
        for y in 0..h {
            let sq = d[y];
            out[y * w + x] = if sq >= inf * 0.5 {
                (w.max(h) as f32) * cell_px
            } else {
                sq.sqrt() * cell_px
            };
        }
    }
    out
}

fn load_terrain_png(path: &std::path::Path, lut_w: usize, lut_h: usize) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|e| format!("open terrain PNG {}: {e}", path.display()))?;
    let decoder = png::Decoder::new(BufReader::new(file));
    let mut reader = decoder
        .read_info()
        .map_err(|e| format!("decode terrain PNG header {}: {e}", path.display()))?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| format!("decode terrain PNG frame {}: {e}", path.display()))?;
    let bytes = &buf[..info.buffer_size()];
    let pw = info.width as usize;
    let ph = info.height as usize;
    let bpp = match info.color_type {
        png::ColorType::Grayscale => 1usize,
        png::ColorType::GrayscaleAlpha => 2usize,
        png::ColorType::Rgb => 3usize,
        png::ColorType::Rgba => 4usize,
        other => return Err(format!("Unsupported terrain PNG color type {other:?}")),
    };
    let mut out = vec![TERRAIN_BLOCKED; lut_w * lut_h];
    for gy in 0..lut_h {
        let sy = ((gy * ph) / lut_h).min(ph.saturating_sub(1));
        for gx in 0..lut_w {
            let sx = ((gx * pw) / lut_w).min(pw.saturating_sub(1));
            let pix = bytes[(sy * pw + sx) * bpp];
            out[gy * lut_w + gx] = if pix <= 42 {
                TERRAIN_LAND
            } else if pix <= 127 {
                TERRAIN_TRACK
            } else if pix <= 212 {
                TERRAIN_WATER
            } else {
                TERRAIN_BLOCKED
            };
        }
    }
    Ok(out)
}

fn resolve_terrain_path(cfg: &MapConfig) -> Option<PathBuf> {
    let rel = cfg.terrain_lut.as_ref()?;
    let p = PathBuf::from(rel);
    if p.is_absolute() && p.exists() {
        return Some(p);
    }
    if let Some(base) = &cfg.base_dir {
        let joined = base.join(&p);
        if joined.exists() {
            return Some(joined);
        }
    }
    if p.exists() {
        return Some(p);
    }
    None
}

struct TrackSampleDense {
    pts: Vec<[f32; 2]>,
    tangents: Vec<[f32; 2]>,
    fracs: Vec<f32>,
    curvatures: Vec<f32>,
}

fn build_dense_track_samples(paths: &[ArcLengthPath]) -> TrackSampleDense {
    let mut pts = Vec::new();
    let mut tangents = Vec::new();
    let mut fracs = Vec::new();
    let mut curvatures = Vec::new();

    for path in paths {
        let n_steps = ((path.total_length / 6.0).ceil() as usize).clamp(24, 400);
        let mut lane_pts = Vec::with_capacity(n_steps);
        for i in 0..n_steps {
            let frac = i as f32 / (n_steps - 1).max(1) as f32;
            let (x, y) = path.sample_pos(frac * path.total_length);
            lane_pts.push([x, y]);
            fracs.push(frac);
        }
        let mut lane_tan = Vec::with_capacity(n_steps);
        for i in 0..n_steps {
            let p0 = lane_pts[i.saturating_sub(1)];
            let p1 = lane_pts[(i + 1).min(n_steps - 1)];
            let dx = p1[0] - p0[0];
            let dy = p1[1] - p0[1];
            let norm = (dx * dx + dy * dy).sqrt().max(1e-5);
            lane_tan.push([dx / norm, dy / norm]);
        }
        for i in 0..n_steps {
            let t0 = lane_tan[i.saturating_sub(2)];
            let t1 = lane_tan[(i + 2).min(n_steps - 1)];
            let dot = (t0[0] * t1[0] + t0[1] * t1[1]).clamp(-1.0, 1.0);
            curvatures.push(1.0 - dot);
        }
        pts.extend_from_slice(&lane_pts);
        tangents.extend_from_slice(&lane_tan);
    }

    TrackSampleDense {
        pts,
        tangents,
        fracs,
        curvatures,
    }
}

fn describe_zone_point(
    x: f32,
    y: f32,
    valid: bool,
    width: f32,
    height: f32,
    dense: &TrackSampleDense,
) -> [f32; ZONE_FEAT_DIM] {
    if !valid || dense.pts.is_empty() {
        return [0.0; ZONE_FEAT_DIM];
    }
    let mut cov_r1 = 0.0_f32;
    let mut cov_r2 = 0.0_f32;
    let mut straight_cnt = 0.0_f32;
    let mut bend_sum = 0.0_f32;
    let mut frac_wsum = 0.0_f32;
    let mut w_sum = 0.0_f32;
    let mut min_frac = 1.0_f32;
    let mut nearest_frac = 0.5_f32;
    let mut nearest_d2 = f32::INFINITY;

    let r1_sq = 100.0_f32 * 100.0_f32;
    let r2_sq = 145.0_f32 * 145.0_f32;
    let jug_sq = 155.0_f32 * 155.0_f32;

    for i in 0..dense.pts.len() {
        let dx = dense.pts[i][0] - x;
        let dy = dense.pts[i][1] - y;
        let d2 = dx * dx + dy * dy;
        let fr = dense.fracs[i];
        if d2 < nearest_d2 {
            nearest_d2 = d2;
            nearest_frac = fr;
        }
        if d2 <= r2_sq {
            cov_r2 += 6.0;
            let w = if d2 <= r1_sq {
                cov_r1 += 6.0;
                1.5
            } else {
                1.0
            };
            frac_wsum += fr * w;
            w_sum += w;
            if fr < min_frac {
                min_frac = fr;
            }
            bend_sum += dense.curvatures[i];
        }
        if d2 <= jug_sq && d2 > 1.0 {
            let inv_d = 1.0 / d2.sqrt();
            let align = (dx * inv_d * dense.tangents[i][0] + dy * inv_d * dense.tangents[i][1]).abs();
            if align >= 0.90 {
                straight_cnt += 6.0;
            }
        }
    }

    let mean_frac = if w_sum > 0.0 {
        frac_wsum / w_sum
    } else {
        nearest_frac
    };
    if w_sum == 0.0 {
        min_frac = nearest_frac;
    }

    [
        1.0,
        (x / width).clamp(0.0, 1.0),
        (y / height).clamp(0.0, 1.0),
        (cov_r1 / 420.0).clamp(0.0, 2.0),
        (cov_r2 / 650.0).clamp(0.0, 2.0),
        (straight_cnt / 260.0).clamp(0.0, 2.0),
        (bend_sum / 12.0).clamp(0.0, 2.0),
        mean_frac.clamp(0.0, 1.0),
        min_frac.clamp(0.0, 1.0),
        0.0, // dynamic occupied flag written at obs extraction time
    ]
}

impl BattleMap {
    pub fn from_config(cfg: &MapConfig) -> Self {
        Self::from_config_with_radii(cfg, 8.0, 18.0, 28.0)
    }

    pub fn from_config_with_radii(
        cfg: &MapConfig,
        dart_r: f32,
        ace_r: f32,
        farm_r: f32,
    ) -> Self {
        let raw_ai = cfg.effective_ai_paths();
        let raw_sent = cfg.effective_sent_paths();
        let ai_paths: Vec<ArcLengthPath> = raw_ai
            .iter()
            .map(|wp| ArcLengthPath::from_waypoints(wp))
            .collect();
        let sent_paths: Vec<ArcLengthPath> = raw_sent
            .iter()
            .map(|wp| ArcLengthPath::from_waypoints(wp))
            .collect();
        let inv_ai_lane_len: Vec<f32> = ai_paths
            .iter()
            .map(|p| 1.0 / p.total_length.max(1.0))
            .collect();
        let inv_sent_lane_len: Vec<f32> = sent_paths
            .iter()
            .map(|p| 1.0 / p.total_length.max(1.0))
            .collect();
        let same_paths = raw_ai == raw_sent;
        let single_lane = ai_paths.len() == 1 && sent_paths.len() == 1;
        let ai_path = ai_paths[0].clone();
        let sent_path = sent_paths[0].clone();

        let lut_cell = cfg.lut_cell_size.max(1.0);
        let lut_w = (cfg.width / lut_cell).ceil() as usize;
        let lut_h = (cfg.height / lut_cell).ceil() as usize;
        let mut track_dist_lut = vec![0.0_f32; lut_w * lut_h];

        let min_dist_all_paths = |x: f32, y: f32| -> f32 {
            let mut best = f32::INFINITY;
            for p in &ai_paths {
                let d = p.min_dist_to_point_sq(x, y);
                if d < best {
                    best = d;
                }
            }
            if !same_paths {
                for p in &sent_paths {
                    let d = p.min_dist_to_point_sq(x, y);
                    if d < best {
                        best = d;
                    }
                }
            }
            best.sqrt()
        };

        for gy in 0..lut_h {
            let y = (gy as f32 + 0.5) * lut_cell;
            for gx in 0..lut_w {
                let x = (gx as f32 + 0.5) * lut_cell;
                track_dist_lut[gy * lut_w + gx] = min_dist_all_paths(x, y);
            }
        }

        // Load empirical 2px terrain LUT PNG if specified and present on disk
        let (terrain_lut, has_empirical_terrain, has_terrain_mask) =
            if let Some(png_path) = resolve_terrain_path(cfg) {
                match load_terrain_png(&png_path, lut_w, lut_h) {
                    Ok(lut) => (lut, true, true),
                    Err(e) => {
                        eprintln!("[BattleMap] Warning: {e}; falling back to analytic track LUT");
                        (vec![TERRAIN_LAND; lut_w * lut_h], false, false)
                    }
                }
            } else {
                // Analytic terrain grid from playable bounds & track_collision_half_width
                let mut lut = vec![TERRAIN_BLOCKED; lut_w * lut_h];
                for gy in 0..lut_h {
                    let y = (gy as f32 + 0.5) * lut_cell;
                    for gx in 0..lut_w {
                        let x = (gx as f32 + 0.5) * lut_cell;
                        let idx = gy * lut_w + gx;
                        if x < cfg.min_x || x > cfg.max_x || y < cfg.min_y || y > cfg.max_y {
                            lut[idx] = TERRAIN_BLOCKED;
                        } else if track_dist_lut[idx] < cfg.track_collision_half_width {
                            lut[idx] = TERRAIN_TRACK;
                        } else {
                            lut[idx] = TERRAIN_LAND;
                        }
                    }
                }
                (lut, false, false)
            };

        let is_land: Vec<bool> = terrain_lut.iter().map(|&v| v == TERRAIN_LAND).collect();
        let is_water: Vec<bool> = terrain_lut.iter().map(|&v| v == TERRAIN_WATER).collect();
        let water_cnt = is_water.iter().filter(|&&w| w).count();
        let water_frac = water_cnt as f32 / (lut_w * lut_h).max(1) as f32;
        let mut land_clear_lut = euclidean_clearance_px(&is_land, lut_w, lut_h, lut_cell);
        let mut water_clear_lut = euclidean_clearance_px(&is_water, lut_w, lut_h, lut_cell);
        // Treat the 4 outer pitch boundaries (x=0, x=width, y=0, y=height) as hard obstacles so
        // larger towers (Banana Farm r=28, Monkey Ace r=24) cannot park half off-screen on empirical borders!
        for gy in 0..lut_h {
            let py = (gy as f32 + 0.5) * lut_cell;
            let dy_edge = py.min(cfg.height - py).max(0.0);
            for gx in 0..lut_w {
                let px = (gx as f32 + 0.5) * lut_cell;
                let edge_clear = px.min(cfg.width - px).max(0.0).min(dy_edge);
                let idx = gy * lut_w + gx;
                if land_clear_lut[idx] > edge_clear {
                    land_clear_lut[idx] = edge_clear;
                }
                if water_clear_lut[idx] > edge_clear {
                    water_clear_lut[idx] = edge_clear;
                }
            }
        }

        let step = cfg.rl_grid_step.max(2.0);
        let mut rl_grid_points = Vec::new();
        let mut rl_grid_track_dist = Vec::new();
        let mut rl_grid_w = 0usize;
        let mut rl_grid_h = 0usize;
        let mut y = cfg.min_y;
        while y <= cfg.max_y {
            let mut row_w = 0usize;
            let mut x = cfg.min_x;
            while x <= cfg.max_x {
                rl_grid_points.push([x, y]);
                rl_grid_track_dist.push(min_dist_all_paths(x, y));
                x += step;
                row_w += 1;
            }
            if rl_grid_h == 0 {
                rl_grid_w = row_w;
            }
            rl_grid_h += 1;
            y += step;
        }

        let slug = cfg
            .slug
            .clone()
            .unwrap_or_else(|| cfg.name.to_lowercase().replace(' ', "_"));

        let placeholder_zones = TacticalZones {
            dart_zones: [[0.0; 2]; NUM_DART_ZONES],
            dart_valid: [false; NUM_DART_ZONES],
            ace_zones: [[0.0; 2]; NUM_ACE_ZONES],
            ace_valid: [false; NUM_ACE_ZONES],
            farm_slots: [[0.0; 2]; NUM_FARM_SLOTS],
            farm_valid: [false; NUM_FARM_SLOTS],
            max_farm_slots: 0,
            zone_feats: [[0.0; ZONE_FEAT_DIM]; NUM_PLACE_ZONES],
            dart_zone_ai_lane_mask: [0; NUM_DART_ZONES],
            dart_zone_sent_lane_mask: [0; NUM_DART_ZONES],
        };

        let mut map = Self {
            name: cfg.name.clone(),
            slug,
            width: cfg.width,
            height: cfg.height,
            min_x: cfg.min_x,
            max_x: cfg.max_x,
            min_y: cfg.min_y,
            max_y: cfg.max_y,
            track_collision_half_width: cfg.track_collision_half_width,
            ai_path,
            sent_path,
            ai_paths,
            sent_paths,
            inv_ai_lane_len,
            inv_sent_lane_len,
            same_paths,
            single_lane,
            target_rbs: cfg.target_rbs,
            lut_cell,
            inv_lut_cell: 1.0 / lut_cell,
            lut_w,
            lut_h,
            track_dist_lut,
            terrain_lut,
            has_empirical_terrain,
            has_terrain_mask,
            land_clear_lut,
            water_clear_lut,
            water_frac,
            priority_spots: cfg.priority_spots.clone(),
            tactical_zones: placeholder_zones,
            spatial_grid: SpatialGrid::empty(cfg.width, cfg.height),
            rl_grid_points,
            rl_grid_track_dist,
            rl_grid_step: step,
            inv_rl_grid_step: 1.0 / step,
            rl_grid_w,
            rl_grid_h,
            static_valid_bitsets: Vec::new(),
        };

        map.build_static_valid_bitsets(dart_r, ace_r, farm_r);
        map.tactical_zones = map.compute_tactical_zones(dart_r, ace_r, farm_r, &cfg.priority_spots);
        map.spatial_grid = map.compute_spatial_grid(dart_r, ace_r, farm_r);
        map
    }

    /// Computes legacy Offside fixed zones + exact v3 geometric descriptors (for v2/v3 Offside cross-play).
    pub fn compute_offside_legacy_zones(&self, dart_r: f32, ace_r: f32, farm_r: f32) -> TacticalZones {
        let dense = build_dense_track_samples(&self.ai_paths);
        let mut dart_valid = [false; NUM_DART_ZONES];
        let mut ace_valid = [false; NUM_ACE_ZONES];
        let mut farm_valid = [false; NUM_FARM_SLOTS];
        let mut zone_feats = [[0.0_f32; ZONE_FEAT_DIM]; NUM_PLACE_ZONES];
        for (i, &[x, y]) in OFFSIDE_LEGACY_DART_ZONES.iter().enumerate() {
            dart_valid[i] = self.can_place_static(x, y, dart_r);
            zone_feats[i] = describe_zone_point(x, y, dart_valid[i], self.width, self.height, &dense);
        }
        for (i, &[x, y]) in OFFSIDE_LEGACY_ACE_ZONES.iter().enumerate() {
            ace_valid[i] = self.can_place_static(x, y, ace_r);
            zone_feats[NUM_DART_ZONES + i] =
                describe_zone_point(x, y, ace_valid[i], self.width, self.height, &dense);
        }
        let mut max_farms = 0u8;
        for (i, &[x, y]) in OFFSIDE_LEGACY_FARM_SLOTS.iter().enumerate() {
            farm_valid[i] = self.can_place_static(x, y, farm_r);
            if farm_valid[i] {
                max_farms += 1;
            }
        }
        let (dart_zone_ai_lane_mask, dart_zone_sent_lane_mask) =
            self.compute_dart_zone_lane_masks(&OFFSIDE_LEGACY_DART_ZONES, &dart_valid);
        TacticalZones {
            dart_zones: OFFSIDE_LEGACY_DART_ZONES,
            dart_valid,
            ace_zones: OFFSIDE_LEGACY_ACE_ZONES,
            ace_valid,
            farm_slots: OFFSIDE_LEGACY_FARM_SLOTS,
            farm_valid,
            max_farm_slots: max_farms,
            zone_feats,
            dart_zone_ai_lane_mask,
            dart_zone_sent_lane_mask,
        }
    }

    fn compute_dart_zone_lane_masks(
        &self,
        dart_zones: &[[f32; 2]; NUM_DART_ZONES],
        dart_valid: &[bool; NUM_DART_ZONES],
    ) -> ([u8; NUM_DART_ZONES], [u8; NUM_DART_ZONES]) {
        let range_check_sq = 92.0_f32 * 92.0_f32;
        let n_ai = self.ai_paths.len().min(4);
        let n_sent = if self.same_paths { 0 } else { self.sent_paths.len().min(4) };
        let mut ai_masks = [0u8; NUM_DART_ZONES];
        let mut sent_masks = [0u8; NUM_DART_ZONES];
        for i in 0..NUM_DART_ZONES {
            if !dart_valid[i] {
                continue;
            }
            let [x, y] = dart_zones[i];
            let mut am = 0u8;
            for li in 0..n_ai {
                if self.ai_paths[li].min_dist_to_point_sq(x, y) <= range_check_sq {
                    am |= 1u8 << li;
                }
            }
            let mut sm = 0u8;
            for li in 0..n_sent {
                if self.sent_paths[li].min_dist_to_point_sq(x, y) <= range_check_sq {
                    sm |= 1u8 << li;
                }
            }
            ai_masks[i] = am;
            sent_masks[i] = sm;
        }
        (ai_masks, sent_masks)
    }

    /// Deterministic geometry-driven tactical zone generator (16 Dart + 4 Ace + 16 Farm + 20x10 descriptors).
    /// Respects empirically refined `priority_spots` from live calibration when provided!
    pub fn compute_tactical_zones(
        &self,
        dart_r: f32,
        ace_r: f32,
        farm_r: f32,
        priority_spots: &[[f32; 2]],
    ) -> TacticalZones {
        let dense = build_dense_track_samples(&self.ai_paths);

        // 1. Collect legal Dart candidates: priority_spots first (marked high-priority) + 8px interior lattice
        struct DartCand {
            x: f32,
            y: f32,
            cov_score: f32,
            jug_score: f32,
            min_frac: f32,
            mean_frac: f32,
            feats: [f32; ZONE_FEAT_DIM],
        }
        let mut cands: Vec<DartCand> = Vec::with_capacity(1200);
        let push_cand = |x: f32, y: f32, is_priority: bool, out: &mut Vec<DartCand>| {
            if !self.can_place_static(x, y, dart_r) {
                return;
            }
            let f = describe_zone_point(x, y, true, self.width, self.height, &dense);
            let cov = f[3] * 1.45 + f[4] * 1.0 + f[6] * 0.25 + if is_priority { 0.12 } else { 0.0 };
            let jug = f[5] * 1.2 + f[3] * 0.35 + if is_priority { 0.10 } else { 0.0 };
            out.push(DartCand {
                x,
                y,
                cov_score: cov,
                jug_score: jug,
                min_frac: f[8],
                mean_frac: f[7],
                feats: f,
            });
        };

        for &[px, py] in priority_spots {
            push_cand(px, py, true, &mut cands);
        }
        let mut y = (self.min_y + 6.0).max(24.0);
        while y <= (self.max_y - 6.0).min(self.height - 24.0) {
            let mut x = (self.min_x + 6.0).max(20.0);
            while x <= (self.max_x - 6.0).min(self.width - 20.0) {
                // Only consider cells within 155px of track for Dart zones
                if self.dist_to_track_fast(x, y) <= 155.0 {
                    push_cand(x, y, false, &mut cands);
                }
                x += 8.0;
            }
            y += 8.0;
        }
        // Fallback if very sparse map
        if cands.is_empty() {
            let mut fy = self.min_y + 16.0;
            while fy <= self.max_y - 16.0 {
                let mut fx = self.min_x + 16.0;
                while fx <= self.max_x - 16.0 {
                    push_cand(fx, fy, false, &mut cands);
                    fx += 16.0;
                }
                fy += 16.0;
            }
        }

        let mut chosen_dart: Vec<usize> = Vec::with_capacity(NUM_DART_ZONES);
        let min_sep = 36.0_f32;
        let pick_bucket = |chosen: &mut Vec<usize>,
                           cands: &[DartCand],
                           k: usize,
                           sep: f32,
                           score_fn: &dyn Fn(&DartCand) -> Option<f32>| {
            let mut order: Vec<(usize, f32)> = cands
                .iter()
                .enumerate()
                .filter_map(|(i, c)| score_fn(c).map(|s| (i, s)))
                .collect();
            order.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut picked = 0usize;
            let sep2 = sep * sep;
            for (idx, _) in order {
                if picked >= k || chosen.len() >= NUM_DART_ZONES {
                    break;
                }
                let cx = cands[idx].x;
                let cy = cands[idx].y;
                if chosen.iter().all(|&j| {
                    let dx = cx - cands[j].x;
                    let dy = cy - cands[j].y;
                    dx * dx + dy * dy >= sep2
                }) {
                    chosen.push(idx);
                    picked += 1;
                }
            }
        };

        // 4 tactical buckets -> 16 Dart zones:
        // 2 entrance anti-stall, 2 exit/goal defense, 4 Juggernaut straightaways, rest max coverage!
        pick_bucket(&mut chosen_dart, &cands, 2, min_sep, &|c| {
            if c.min_frac <= 0.16 && c.cov_score > 0.05 {
                Some(c.cov_score)
            } else {
                None
            }
        });
        pick_bucket(&mut chosen_dart, &cands, 2, min_sep, &|c| {
            if c.mean_frac >= 0.76 && c.cov_score > 0.05 {
                Some(c.cov_score)
            } else {
                None
            }
        });
        pick_bucket(&mut chosen_dart, &cands, 4, min_sep, &|c| {
            if c.jug_score > 0.25 {
                Some(c.jug_score)
            } else {
                None
            }
        });
        pick_bucket(&mut chosen_dart, &cands, NUM_DART_ZONES, min_sep, &|c| {
            Some(c.cov_score)
        });
        // If cramped map couldn't fill all 16 at 36px separation, relax to 26px (> 2*dart_r = 24px)
        if chosen_dart.len() < NUM_DART_ZONES {
            pick_bucket(&mut chosen_dart, &cands, NUM_DART_ZONES, 26.0, &|c| {
                Some(c.cov_score)
            });
        }
        // Sort chosen Dart zones cleanly along track progress (entrance -> exit) for stable visual/debug indexing!
        chosen_dart.sort_by(|&a, &b| cands[a].mean_frac.total_cmp(&cands[b].mean_frac));

        let mut dart_zones = [[0.0_f32; 2]; NUM_DART_ZONES];
        let mut dart_valid = [false; NUM_DART_ZONES];
        let mut zone_feats = [[0.0_f32; ZONE_FEAT_DIM]; NUM_PLACE_ZONES];
        for (slot, &ci) in chosen_dart.iter().enumerate().take(NUM_DART_ZONES) {
            dart_zones[slot] = [cands[ci].x, cands[ci].y];
            dart_valid[slot] = true;
            zone_feats[slot] = cands[ci].feats;
        }

        // 2. Select 4 well-spaced Monkey Ace runway zones (open legal Ace spots)
        let mut ace_cands: Vec<(f32, f32, f32)> = Vec::new();
        let mut ay = (self.min_y + ace_r).max(32.0);
        while ay <= (self.max_y - ace_r).min(self.height - 32.0) {
            let mut ax = (self.min_x + ace_r).max(28.0);
            while ax <= (self.max_x - ace_r).min(self.width - 28.0) {
                if self.can_place_static(ax, ay, ace_r) {
                    // Prefer central-ish runway spots with decent track clearance (doesn't waste prime Farm corners)
                    let dx_c = (ax - self.width * 0.5) / self.width;
                    let dy_c = (ay - self.height * 0.5) / self.height;
                    let center_bonus = 1.0 - (dx_c * dx_c + dy_c * dy_c).sqrt();
                    let clear_bonus = (self.dist_to_track_fast(ax, ay) / 140.0).clamp(0.0, 1.0);
                    ace_cands.push((ax, ay, center_bonus * 0.7 + clear_bonus * 0.3));
                }
                ax += 12.0;
            }
            ay += 12.0;
        }
        ace_cands.sort_by(|a, b| b.2.total_cmp(&a.2));
        let mut ace_zones = [[0.0_f32; 2]; NUM_ACE_ZONES];
        let mut ace_valid = [false; NUM_ACE_ZONES];
        let mut ace_cnt = 0usize;
        for min_ace_sep in [88.0_f32, 56.0_f32] {
            let sep2 = min_ace_sep * min_ace_sep;
            for &(ax, ay, _) in &ace_cands {
                if ace_cnt >= NUM_ACE_ZONES {
                    break;
                }
                let ok = (0..ace_cnt).all(|j| {
                    let dx = ax - ace_zones[j][0];
                    let dy = ay - ace_zones[j][1];
                    dx * dx + dy * dy >= sep2
                });
                if ok {
                    ace_zones[ace_cnt] = [ax, ay];
                    ace_valid[ace_cnt] = true;
                    zone_feats[NUM_DART_ZONES + ace_cnt] =
                        describe_zone_point(ax, ay, true, self.width, self.height, &dense);
                    ace_cnt += 1;
                }
            }
        }

        // 3. Pack up to 16 Banana Farm slots on LOW-track-value open turf (corners/edges first so Farms
        //    NEVER steal prime Dart chokes, tightly circle-packed at >= 2*farm_r + 2 = 58px!)
        let mut farm_cands: Vec<(f32, f32, f32)> = Vec::new();
        let mut fy = (self.min_y + 10.0).max(32.0);
        while fy <= (self.max_y - 10.0).min(self.height - 32.0) {
            let mut fx = (self.min_x + 10.0).max(28.0);
            while fx <= (self.max_x - 10.0).min(self.width - 28.0) {
                if self.can_place_static(fx, fy, farm_r) {
                    // Higher score = farther from track + closer to top/outer walls (classic tight Farm packing!)
                    let tdist = self.dist_to_track_fast(fx, fy).min(240.0);
                    let edge_pref = (1.0 - fy / self.height) * 18.0 + (1.0 - fx / self.width) * 10.0;
                    farm_cands.push((fx, fy, tdist + edge_pref));
                }
                fx += 10.0;
            }
            fy += 10.0;
        }
        farm_cands.sort_by(|a, b| b.2.total_cmp(&a.2));
        let mut farm_slots = [[0.0_f32; 2]; NUM_FARM_SLOTS];
        let mut farm_valid = [false; NUM_FARM_SLOTS];
        let mut farm_cnt = 0usize;
        let farm_sep = farm_r * 2.0 + 2.0;
        let farm_sep2 = farm_sep * farm_sep;
        for &(fx, fy, _) in &farm_cands {
            if farm_cnt >= NUM_FARM_SLOTS {
                break;
            }
            let ok = (0..farm_cnt).all(|j| {
                let dx = fx - farm_slots[j][0];
                let dy = fy - farm_slots[j][1];
                dx * dx + dy * dy >= farm_sep2
            });
            if ok {
                farm_slots[farm_cnt] = [fx, fy];
                farm_valid[farm_cnt] = true;
                farm_cnt += 1;
            }
        }

        let (dart_zone_ai_lane_mask, dart_zone_sent_lane_mask) =
            self.compute_dart_zone_lane_masks(&dart_zones, &dart_valid);
        TacticalZones {
            dart_zones,
            dart_valid,
            ace_zones,
            ace_valid,
            farm_slots,
            farm_valid,
            max_farm_slots: farm_cnt as u8,
            zone_feats,
            dart_zone_ai_lane_mask,
            dart_zone_sent_lane_mask,
        }
    }

    /// Procedural synthetic 480x640 BTDB1 map generator (1-2 lanes, 10-24s RBS, optional water/obstacle cutouts)
    /// used as a training regularizer so the v3 Zone Pointer Head learns true map geometry!
    pub fn generate_synthetic(seed: u64, dart_r: f32, ace_r: f32, farm_r: f32) -> Self {
        struct Rng(u64);
        impl Rng {
            fn next_u64(&mut self) -> u64 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                self.0
            }
            fn next_f(&mut self, lo: f32, hi: f32) -> f32 {
                let u = ((self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)) as f32;
                lo + (hi - lo) * u
            }
        }
        // SplitMix64 seed avalanche so consecutive seeds (1, 2, 3...) have fully independent high bits!
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let mut rng = Rng(z.max(1));

        let width = 480.0_f32;
        let height = 640.0_f32;
        let lut_cell = 2.0_f32;
        let lut_w = (width / lut_cell) as usize;
        let lut_h = (height / lut_cell) as usize;

        for attempt in 0..8 {
            let _ = attempt;
            let two_lanes = rng.next_f(0.0, 1.0) < 0.30;
            let n_lanes = if two_lanes { 2 } else { 1 };
            let mut raw_lanes: Vec<Vec<[f32; 2]>> = Vec::with_capacity(n_lanes);

            for lane in 0..n_lanes {
                let n_bends = (rng.next_u64() % 4) as usize + 3; // 3..6 interior bends -> 900..1900px length
                let mut pts: Vec<[f32; 2]> = Vec::with_capacity(n_bends + 2);
                let vertical_flow = (rng.next_u64() & 1) == 0;
                if vertical_flow {
                    let x_start = if two_lanes {
                        if lane == 0 { rng.next_f(80.0, 200.0) } else { rng.next_f(280.0, 400.0) }
                    } else {
                        rng.next_f(70.0, 410.0)
                    };
                    pts.push([x_start, 0.0]);
                    for b in 0..n_bends {
                        let frac = (b as f32 + 1.0) / (n_bends as f32 + 1.0);
                        let y = 55.0 + frac * (height - 110.0) + rng.next_f(-25.0, 25.0);
                        let x = if (b + lane) % 2 == 0 {
                            rng.next_f(65.0, 210.0)
                        } else {
                            rng.next_f(270.0, 415.0)
                        };
                        pts.push([x.clamp(55.0, width - 55.0), y.clamp(55.0, height - 55.0)]);
                    }
                    let x_end = rng.next_f(70.0, 410.0);
                    pts.push([x_end, height]);
                } else {
                    let y_start = if two_lanes {
                        if lane == 0 { rng.next_f(90.0, 260.0) } else { rng.next_f(380.0, 550.0) }
                    } else {
                        rng.next_f(90.0, 550.0)
                    };
                    pts.push([width, y_start]);
                    for b in 0..n_bends {
                        let frac = (b as f32 + 1.0) / (n_bends as f32 + 1.0);
                        let x = (width - 55.0) - frac * (width - 110.0) + rng.next_f(-30.0, 30.0);
                        let y = if (b + lane) % 2 == 0 {
                            rng.next_f(85.0, 280.0)
                        } else {
                            rng.next_f(360.0, 555.0)
                        };
                        pts.push([x.clamp(55.0, width - 55.0), y.clamp(65.0, height - 65.0)]);
                    }
                    let y_end = rng.next_f(90.0, 550.0);
                    pts.push([0.0, y_end]);
                }
                raw_lanes.push(pts);
            }

            let ai_paths: Vec<ArcLengthPath> = raw_lanes
                .iter()
                .map(|wp| ArcLengthPath::from_waypoints(wp))
                .collect();
            let avg_len = ai_paths.iter().map(|p| p.total_length).sum::<f32>() / ai_paths.len() as f32;
            let target_rbs = avg_len / 80.0;

            let mut track_dist_lut = vec![0.0_f32; lut_w * lut_h];
            let mut terrain_lut = vec![TERRAIN_LAND; lut_w * lut_h];
            for gy in 0..lut_h {
                let y = (gy as f32 + 0.5) * lut_cell;
                for gx in 0..lut_w {
                    let x = (gx as f32 + 0.5) * lut_cell;
                    let mut best_sq = f32::INFINITY;
                    for p in &ai_paths {
                        let d2 = p.min_dist_to_point_sq(x, y);
                        if d2 < best_sq {
                            best_sq = d2;
                        }
                    }
                    let d = best_sq.sqrt();
                    let idx = gy * lut_w + gx;
                    track_dist_lut[idx] = d;
                    if x < 24.0 || x > width - 24.0 || y < 32.0 || y > height - 32.0 {
                        terrain_lut[idx] = TERRAIN_BLOCKED;
                    } else if d < 16.0 {
                        terrain_lut[idx] = TERRAIN_TRACK;
                    }
                }
            }

            // Optional 0..2 water/obstacle cutouts (simulates Indoor Pools / Hydro Dam / Snowy Castle)
            let n_cutouts = (rng.next_u64() % 3) as usize;
            let has_cutouts = n_cutouts > 0;
            for _ in 0..n_cutouts {
                let cx = rng.next_f(70.0, width - 70.0);
                let cy = rng.next_f(80.0, height - 80.0);
                let rx = rng.next_f(40.0, 95.0);
                let ry = rng.next_f(40.0, 110.0);
                let ttype = if (rng.next_u64() & 1) == 0 {
                    TERRAIN_WATER
                } else {
                    TERRAIN_BLOCKED
                };
                for gy in 0..lut_h {
                    let y = (gy as f32 + 0.5) * lut_cell;
                    let dy = (y - cy) / ry;
                    if dy.abs() > 1.0 {
                        continue;
                    }
                    for gx in 0..lut_w {
                        let x = (gx as f32 + 0.5) * lut_cell;
                        let dx = (x - cx) / rx;
                        if dx * dx + dy * dy <= 1.0 {
                            let idx = gy * lut_w + gx;
                            if terrain_lut[idx] == TERRAIN_LAND && track_dist_lut[idx] >= 26.0 {
                                terrain_lut[idx] = ttype;
                            }
                        }
                    }
                }
            }

            let is_land: Vec<bool> = terrain_lut.iter().map(|&v| v == TERRAIN_LAND).collect();
            let is_water: Vec<bool> = terrain_lut.iter().map(|&v| v == TERRAIN_WATER).collect();
            let water_frac = is_water.iter().filter(|&&w| w).count() as f32 / (lut_w * lut_h) as f32;
            let land_clear_lut = euclidean_clearance_px(&is_land, lut_w, lut_h, lut_cell);
            let water_clear_lut = euclidean_clearance_px(&is_water, lut_w, lut_h, lut_cell);

            let placeholder_zones = TacticalZones {
                dart_zones: [[0.0; 2]; NUM_DART_ZONES],
                dart_valid: [false; NUM_DART_ZONES],
                ace_zones: [[0.0; 2]; NUM_ACE_ZONES],
                ace_valid: [false; NUM_ACE_ZONES],
                farm_slots: [[0.0; 2]; NUM_FARM_SLOTS],
                farm_valid: [false; NUM_FARM_SLOTS],
                max_farm_slots: 0,
                zone_feats: [[0.0; ZONE_FEAT_DIM]; NUM_PLACE_ZONES],
                dart_zone_ai_lane_mask: [0; NUM_DART_ZONES],
                dart_zone_sent_lane_mask: [0; NUM_DART_ZONES],
            };

            let mut rl_grid_points = Vec::new();
            let mut rl_grid_track_dist = Vec::new();
            let step = 8.0_f32;
            let mut rl_grid_w = 0usize;
            let mut rl_grid_h = 0usize;
            let mut gy_f = 32.0;
            while gy_f <= height - 32.0 {
                let mut rw = 0usize;
                let mut gx_f = 24.0;
                while gx_f <= width - 24.0 {
                    rl_grid_points.push([gx_f, gy_f]);
                    let ix = ((gx_f / lut_cell) as usize).min(lut_w - 1);
                    let iy = ((gy_f / lut_cell) as usize).min(lut_h - 1);
                    rl_grid_track_dist.push(track_dist_lut[iy * lut_w + ix]);
                    gx_f += step;
                    rw += 1;
                }
                if rl_grid_h == 0 {
                    rl_grid_w = rw;
                }
                rl_grid_h += 1;
                gy_f += step;
            }

            let ai_path = ai_paths[0].clone();
            let sent_path = ai_paths[0].clone();
            let sent_paths = ai_paths.clone();
            let inv_ai_lane_len: Vec<f32> = ai_paths
                .iter()
                .map(|p| 1.0 / p.total_length.max(1.0))
                .collect();
            let inv_sent_lane_len = inv_ai_lane_len.clone();
            let single_lane = ai_paths.len() == 1;
            let mut map = Self {
                name: format!("Synthetic_{seed}"),
                slug: format!("synthetic_{seed}"),
                width,
                height,
                min_x: 24.0,
                max_x: width - 24.0,
                min_y: 32.0,
                max_y: height - 32.0,
                track_collision_half_width: 16.0,
                ai_path,
                sent_path,
                ai_paths,
                sent_paths,
                inv_ai_lane_len,
                inv_sent_lane_len,
                same_paths: true,
                single_lane,
                target_rbs,
                lut_cell,
                inv_lut_cell: 1.0 / lut_cell,
                lut_w,
                lut_h,
                track_dist_lut,
                terrain_lut,
                has_empirical_terrain: false,
                has_terrain_mask: has_cutouts,
                land_clear_lut,
                water_clear_lut,
                water_frac,
                priority_spots: Vec::new(),
                tactical_zones: placeholder_zones,
                spatial_grid: SpatialGrid::empty(width, height),
                rl_grid_points,
                rl_grid_track_dist,
                rl_grid_step: step,
                inv_rl_grid_step: 1.0 / step,
                rl_grid_w,
                rl_grid_h,
                static_valid_bitsets: Vec::new(),
            };
            map.build_static_valid_bitsets(dart_r, ace_r, farm_r);
            map.tactical_zones = map.compute_tactical_zones(dart_r, ace_r, farm_r, &[]);
            map.spatial_grid = map.compute_spatial_grid(dart_r, ace_r, farm_r);
            let valid_darts = map.tactical_zones.dart_valid.iter().filter(|&&v| v).count();
            let valid_aces = map.tactical_zones.ace_valid.iter().filter(|&&v| v).count();
            if valid_darts >= 8 && valid_aces >= 2 {
                return map;
            }
        }
        // Guaranteed fallback: clean simple S-curve
        let fallback_cfg = MapConfig {
            name: format!("Synthetic_{seed}"),
            slug: Some(format!("synthetic_{seed}")),
            width,
            height,
            target_rbs: 15.0,
            min_x: 24.0,
            max_x: width - 24.0,
            min_y: 32.0,
            max_y: height - 32.0,
            track_collision_half_width: 16.0,
            lut_cell_size: 2.0,
            rl_grid_step: 8.0,
            terrain_lut: None,
            ai_path: vec![
                [480.0, 140.0],
                [120.0, 140.0],
                [120.0, 320.0],
                [360.0, 320.0],
                [360.0, 500.0],
                [0.0, 500.0],
            ],
            sent_path: vec![],
            ai_paths: vec![],
            sent_paths: vec![],
            priority_spots: vec![],
            base_dir: None,
        };
        Self::from_config_with_radii(&fallback_cfg, dart_r, ace_r, farm_r)
    }

    /// Builds the v4 unrestricted Coarse-to-Fine 30x40 x 8x8 (= 240x320 exact 2px) spatial grid
    /// with 100% exact per-subpixel static legality bitmasks and neutral geometric coarse features.
    pub fn compute_spatial_grid(&self, dart_r: f32, ace_r: f32, farm_r: f32) -> SpatialGrid {
        let mut grid = SpatialGrid::empty(self.width, self.height);
        let cw = grid.cell_w;
        let ch = grid.cell_h;
        let sw = grid.sub_w;
        let sh = grid.sub_h;
        let dense_ai = build_dense_track_samples(&self.ai_paths);
        let dense_sent_opt = if self.same_paths {
            None
        } else {
            Some(build_dense_track_samples(&self.sent_paths))
        };
        // For cov55/cov132/straight/bend when `!same_paths`, include ONLY geometrically distinct
        // sent-path segments (> 12px from every AI path segment) so reversed same-curve maps like
        // Offside keep identical coverage without double-counting, while true split-lane maps cover both lanes!
        let distinct_sent_indices: Vec<usize> = if let Some(ref ds) = dense_sent_opt {
            const DISTINCT_THRESH_SQ: f32 = 12.0 * 12.0;
            (0..ds.pts.len())
                .filter(|&i| {
                    let [px, py] = ds.pts[i];
                    let mut min_d2 = f32::INFINITY;
                    for ap in &self.ai_paths {
                        let d2 = ap.min_dist_to_point_sq(px, py);
                        if d2 < min_d2 {
                            min_d2 = d2;
                        }
                    }
                    min_d2 > DISTINCT_THRESH_SQ
                })
                .collect()
        } else {
            Vec::new()
        };
        let radii = [dart_r, farm_r, ace_r];

        let r55_sq = 55.0_f32 * 55.0_f32;
        let r132_sq = 132.7_f32 * 132.7_f32;
        let jug_sq = 180.0_f32 * 180.0_f32;

        for gy in 0..SPATIAL_H {
            let cy0 = gy as f32 * ch;
            for gx in 0..SPATIAL_W {
                let cx0 = gx as f32 * cw;
                let cidx = gy * SPATIAL_W + gx;
                let w = cidx >> 6;
                let cbit = 1u64 << (cidx & 63);
                let cx = cx0 + 0.5 * cw;
                let cy = cy0 + 0.5 * ch;

                let mut fine_bits = [0u64; 3];
                let mut best_dart_pt: Option<[f32; 2]> = None;
                let mut best_dart_d2 = f32::INFINITY;
                for sy in 0..SPATIAL_FINE_H {
                    let py = cy0 + (sy as f32 + 0.5) * sh;
                    for sx in 0..SPATIAL_FINE_W {
                        let px = cx0 + (sx as f32 + 0.5) * sw;
                        let sub = sy * SPATIAL_FINE_W + sx;
                        let sbit = 1u64 << sub;
                        if self.can_place_static(px, py, radii[0]) {
                            fine_bits[0] |= sbit;
                            let d2 = (px - cx) * (px - cx) + (py - cy) * (py - cy);
                            if d2 < best_dart_d2 {
                                best_dart_d2 = d2;
                                best_dart_pt = Some([px, py]);
                            }
                        }
                        if self.can_place_static(px, py, radii[1]) {
                            fine_bits[1] |= sbit;
                        }
                        if self.can_place_static(px, py, radii[2]) {
                            fine_bits[2] |= sbit;
                        }
                    }
                }
                for k in 0..3 {
                    grid.fine_static[k][cidx] = fine_bits[k];
                    if fine_bits[k] != 0 {
                        grid.coarse_static[k][w] |= cbit;
                    }
                }

                let valid_any = (fine_bits[0] | fine_bits[1] | fine_bits[2]) != 0;
                let [ax, ay] = best_dart_pt.unwrap_or([cx, cy]);

                let mut cov55 = 0.0_f32;
                let mut cov132 = 0.0_f32;
                let mut straight = 0.0_f32;
                let mut bend = 0.0_f32;
                let mut ai_frac_wsum = 0.0_f32;
                let mut ai_w_sum = 0.0_f32;
                let mut ai_nearest_frac = 0.5_f32;
                let mut ai_nearest_d2 = f32::INFINITY;

                if valid_any && !dense_ai.pts.is_empty() {
                    for i in 0..dense_ai.pts.len() {
                        let dx = dense_ai.pts[i][0] - ax;
                        let dy = dense_ai.pts[i][1] - ay;
                        let d2 = dx * dx + dy * dy;
                        let fr = dense_ai.fracs[i];
                        if d2 < ai_nearest_d2 {
                            ai_nearest_d2 = d2;
                            ai_nearest_frac = fr;
                        }
                        if d2 <= r132_sq {
                            cov132 += 6.0;
                            let wt = if d2 <= r55_sq {
                                cov55 += 6.0;
                                2.0
                            } else {
                                1.0
                            };
                            ai_frac_wsum += fr * wt;
                            ai_w_sum += wt;
                            bend += dense_ai.curvatures[i];
                        }
                        if d2 <= jug_sq && d2 > 1.0 {
                            let inv_d = 1.0 / d2.sqrt();
                            let align = (dx * inv_d * dense_ai.tangents[i][0]
                                + dy * inv_d * dense_ai.tangents[i][1])
                                .abs();
                            if align >= 0.90 {
                                straight += 6.0;
                            }
                        }
                    }
                }

                let ai_mean_frac = if ai_w_sum > 0.0 {
                    ai_frac_wsum / ai_w_sum
                } else {
                    ai_nearest_frac
                };

                let sent_mean_frac = if let Some(ref ds) = dense_sent_opt {
                    let mut sent_frac_wsum = 0.0_f32;
                    let mut sent_w_sum = 0.0_f32;
                    let mut sent_nearest_frac = 0.5_f32;
                    let mut sent_nearest_d2 = f32::INFINITY;

                    if valid_any && !ds.pts.is_empty() {
                        for i in 0..ds.pts.len() {
                            let dx = ds.pts[i][0] - ax;
                            let dy = ds.pts[i][1] - ay;
                            let d2 = dx * dx + dy * dy;
                            let fr = ds.fracs[i];
                            if d2 < sent_nearest_d2 {
                                sent_nearest_d2 = d2;
                                sent_nearest_frac = fr;
                            }
                            if d2 <= r132_sq {
                                let wt = if d2 <= r55_sq { 2.0 } else { 1.0 };
                                sent_frac_wsum += fr * wt;
                                sent_w_sum += wt;
                            }
                        }
                        // Add geometrically distinct sent-lane segments to coverage/straight/bend union
                        for &i in &distinct_sent_indices {
                            let dx = ds.pts[i][0] - ax;
                            let dy = ds.pts[i][1] - ay;
                            let d2 = dx * dx + dy * dy;
                            if d2 <= r132_sq {
                                cov132 += 6.0;
                                if d2 <= r55_sq {
                                    cov55 += 6.0;
                                }
                                bend += ds.curvatures[i];
                            }
                            if d2 <= jug_sq && d2 > 1.0 {
                                let inv_d = 1.0 / d2.sqrt();
                                let align = (dx * inv_d * ds.tangents[i][0]
                                    + dy * inv_d * ds.tangents[i][1])
                                    .abs();
                                if align >= 0.90 {
                                    straight += 6.0;
                                }
                            }
                        }
                    }

                    if sent_w_sum > 0.0 {
                        sent_frac_wsum / sent_w_sum
                    } else {
                        sent_nearest_frac
                    }
                } else {
                    ai_mean_frac
                };

                let lgx = ((ax * self.inv_lut_cell) as isize).clamp(0, self.lut_w as isize - 1) as usize;
                let lgy = ((ay * self.inv_lut_cell) as isize).clamp(0, self.lut_h as isize - 1) as usize;
                let lclear = self.land_clear_lut[lgy * self.lut_w + lgx];

                grid.cell_feats[cidx] = [
                    if fine_bits[0] != 0 { 1.0 } else { 0.0 },
                    (ax / self.width).clamp(0.0, 1.0),
                    (ay / self.height).clamp(0.0, 1.0),
                    (self.dist_to_track_fast(ax, ay) / 160.0).clamp(0.0, 1.0),
                    (cov55 / 220.0).clamp(0.0, 2.0),
                    (cov132 / 500.0).clamp(0.0, 2.0),
                    (straight / 260.0).clamp(0.0, 2.0),
                    (bend / 12.0).clamp(0.0, 2.0),
                    ai_mean_frac.clamp(0.0, 1.0),
                    (lclear / 40.0).clamp(0.0, 1.0),
                    sent_mean_frac.clamp(0.0, 1.0),
                ];
            }
        }
        grid
    }

    #[inline(always)]
    pub fn num_ai_lanes(&self) -> usize {
        self.ai_paths.len()
    }

    #[inline(always)]
    pub fn num_sent_lanes(&self) -> usize {
        self.sent_paths.len()
    }

    #[inline(always)]
    pub fn path_for(&self, is_sent: bool) -> &ArcLengthPath {
        if self.same_paths || !is_sent {
            &self.ai_path
        } else {
            &self.sent_path
        }
    }

    #[inline(always)]
    pub fn path_for_lane(&self, is_sent: bool, lane_idx: u8) -> &ArcLengthPath {
        if self.single_lane {
            return self.path_for(is_sent);
        }
        if self.same_paths || !is_sent {
            let len = self.ai_paths.len();
            let idx = lane_idx as usize;
            let i = if idx < len { idx } else { idx % len };
            unsafe { self.ai_paths.get_unchecked(i) }
        } else {
            let len = self.sent_paths.len();
            let idx = lane_idx as usize;
            let i = if idx < len { idx } else { idx % len };
            unsafe { self.sent_paths.get_unchecked(i) }
        }
    }

    fn build_static_valid_bitsets(&mut self, dart_r: f32, ace_r: f32, farm_r: f32) {
        self.static_valid_bitsets.clear();
        let n = self.rl_grid_points.len();
        if n == 0 || n > 70 * 64 {
            return;
        }
        let mut land_radii = [
            dart_r, ace_r, farm_r, 8.0, 12.0, 13.0, 14.0, 15.0, 16.0, 18.0, 20.0, 24.0, 25.0, 26.0,
            28.0,
        ];
        land_radii.sort_by(|a, b| a.total_cmp(b));
        let mut prev_bits = u32::MAX;
        for r in land_radii {
            let rb = r.to_bits();
            if rb == prev_bits {
                continue;
            }
            prev_bits = rb;
            let mut bits = [0u64; 70];
            for idx in 0..n {
                if self.can_place_grid_point_static(idx, r) {
                    bits[idx >> 6] |= 1u64 << (idx & 63);
                }
            }
            self.static_valid_bitsets.push((rb, false, bits));
        }
        if self.water_frac > 0.0 {
            for r in [14.0_f32, 17.0_f32] {
                let rb = r.to_bits();
                let mut bits = [0u64; 70];
                for idx in 0..n {
                    let [x, y] = self.rl_grid_points[idx];
                    if self.can_place_water_static(x, y, r) {
                        bits[idx >> 6] |= 1u64 << (idx & 63);
                    }
                }
                self.static_valid_bitsets.push((rb, true, bits));
            }
        }
    }

    /// Returns the precomputed L1-resident `[u64; 70]` static validity bitset for `(footprint_radius, is_water)`
    /// if the map's RL placement grid fits inside 4480 points and that radius is cached.
    #[inline]
    pub fn static_valid_bitset(&self, footprint_radius: f32, is_water: bool) -> Option<&[u64; 70]> {
        let rb = footprint_radius.to_bits();
        for (r, w, bits) in &self.static_valid_bitsets {
            if *r == rb && *w == is_water {
                return Some(bits);
            }
        }
        None
    }

    #[inline]
    pub fn dist_to_track_fast(&self, x: f32, y: f32) -> f32 {
        let gx = ((x * self.inv_lut_cell) as isize).clamp(0, self.lut_w as isize - 1) as usize;
        let gy = ((y * self.inv_lut_cell) as isize).clamp(0, self.lut_h as isize - 1) as usize;
        self.track_dist_lut[gy * self.lut_w + gx]
    }

    #[inline]
    pub fn terrain_at(&self, x: f32, y: f32) -> u8 {
        let gx = ((x * self.inv_lut_cell) as isize).clamp(0, self.lut_w as isize - 1) as usize;
        let gy = ((y * self.inv_lut_cell) as isize).clamp(0, self.lut_h as isize - 1) as usize;
        self.terrain_lut[gy * self.lut_w + gx]
    }

    /// Exact static validity check for precomputed `rl_grid_points[grid_idx]`.
    #[inline]
    pub fn can_place_grid_point_static(&self, grid_idx: usize, footprint_radius: f32) -> bool {
        let [x, y] = self.rl_grid_points[grid_idx];
        if self.has_terrain_mask {
            return self.can_place_static(x, y, footprint_radius);
        }
        let half_r = footprint_radius * 0.5;
        if x < self.min_x + half_r
            || x > self.max_x - half_r
            || y < self.min_y + half_r
            || y > self.max_y - half_r
        {
            return false;
        }
        self.rl_grid_track_dist[grid_idx] >= self.track_collision_half_width + footprint_radius
    }

    /// Exact O(1) static validity check for land towers (supports empirical 2px terrain PNGs + analytic maps!).
    #[inline]
    pub fn can_place_static(&self, x: f32, y: f32, footprint_radius: f32) -> bool {
        if x < 0.0 || x >= self.width || y < 0.0 || y >= self.height {
            return false;
        }
        if self.has_empirical_terrain {
            if x < self.min_x || x > self.max_x || y < self.min_y || y > self.max_y {
                return false;
            }
            let gx = ((x * self.inv_lut_cell) as isize).clamp(0, self.lut_w as isize - 1) as usize;
            let gy = ((y * self.inv_lut_cell) as isize).clamp(0, self.lut_h as isize - 1) as usize;
            let idx = gy * self.lut_w + gx;
            if self.terrain_lut[idx] != TERRAIN_LAND {
                return false;
            }
            // Empirical LAND LUT was measured with Dart Monkey (r=8px); larger towers need extra inward clearance!
            let extra_r = (footprint_radius - 8.0).max(0.0);
            return self.land_clear_lut[idx] >= extra_r;
        }

        if x < self.min_x + footprint_radius * 0.5
            || x > self.max_x - footprint_radius * 0.5
            || y < self.min_y + footprint_radius * 0.5
            || y > self.max_y - footprint_radius * 0.5
        {
            return false;
        }

        if self.has_terrain_mask {
            let gx = ((x * self.inv_lut_cell) as isize).clamp(0, self.lut_w as isize - 1) as usize;
            let gy = ((y * self.inv_lut_cell) as isize).clamp(0, self.lut_h as isize - 1) as usize;
            let idx = gy * self.lut_w + gx;
            if self.terrain_lut[idx] != TERRAIN_LAND || self.land_clear_lut[idx] < footprint_radius {
                return false;
            }
        }

        let min_clear = self.track_collision_half_width + footprint_radius;
        let approx = self.dist_to_track_fast(x, y);
        if approx >= min_clear + self.lut_cell {
            return true;
        }
        if approx + self.lut_cell < min_clear {
            return false;
        }
        let min_clear_sq = min_clear * min_clear;
        let mut exact_sq = f32::INFINITY;
        for p in &self.ai_paths {
            let d2 = p.min_dist_to_point_sq(x, y);
            if d2 < exact_sq {
                exact_sq = d2;
            }
        }
        if !self.same_paths {
            for p in &self.sent_paths {
                let d2 = p.min_dist_to_point_sq(x, y);
                if d2 < exact_sq {
                    exact_sq = d2;
                }
            }
        }
        exact_sq >= min_clear_sq
    }

    /// Exact O(1) static validity check for water towers (Buccaneer / Sub in Phase 2).
    #[inline]
    pub fn can_place_water_static(&self, x: f32, y: f32, footprint_radius: f32) -> bool {
        if x < 0.0 || x >= self.width || y < 0.0 || y >= self.height {
            return false;
        }
        let gx = ((x * self.inv_lut_cell) as isize).clamp(0, self.lut_w as isize - 1) as usize;
        let gy = ((y * self.inv_lut_cell) as isize).clamp(0, self.lut_h as isize - 1) as usize;
        let idx = gy * self.lut_w + gx;
        if self.terrain_lut[idx] != TERRAIN_WATER {
            return false;
        }
        let extra_r = if self.has_empirical_terrain {
            (footprint_radius - 16.0).max(0.0)
        } else {
            footprint_radius
        };
        self.water_clear_lut[idx] >= extra_r
    }

    /// Canonical horizontal mirror coordinate (maps right half <-> left half).
    #[inline]
    pub fn mirror_x(&self, x: f32) -> f32 {
        self.width - x
    }

    /// Effective Red bloon speed (px/s) for this map so AI bloons match `target_rbs` when configured.
    #[inline]
    pub fn effective_red_speed(&self, default_red_speed: f32) -> f32 {
        if self.target_rbs > 0.0 {
            let sum: f32 = self.ai_paths.iter().map(|p| p.total_length).sum();
            let avg_ai_len = sum / self.ai_paths.len().max(1) as f32;
            if avg_ai_len > 0.0 {
                return avg_ai_len / self.target_rbs;
            }
        }
        default_red_speed
    }

    /// Raw 2px terrain LUT bytes (`0=LAND, 1=TRACK, 2=WATER, 3=BLOCKED`) for deterministic sim hashing.
    #[inline]
    pub fn terrain_lut_bytes(&self) -> &[u8] {
        &self.terrain_lut
    }

    /// Average Red Bloon Seconds (RBS) across AI lanes at a given red speed.
    pub fn ai_rbs(&self, red_speed_px_per_s: f32) -> f32 {
        let sum: f32 = self.ai_paths.iter().map(|p| p.total_length).sum();
        (sum / self.ai_paths.len().max(1) as f32) / red_speed_px_per_s
    }

    /// Average Red Bloon Seconds (RBS) across Sent lanes at a given red speed.
    pub fn sent_rbs(&self, red_speed_px_per_s: f32) -> f32 {
        let sum: f32 = self.sent_paths.iter().map(|p| p.total_length).sum();
        (sum / self.sent_paths.len().max(1) as f32) / red_speed_px_per_s
    }
}

#[inline]
pub fn dist_point_to_segment_sq(
    px: f32,
    py: f32,
    ax: f32,
    ay: f32,
    bx: f32,
    by: f32,
) -> f32 {
    let abx = bx - ax;
    let aby = by - ay;
    let apx = px - ax;
    let apy = py - ay;
    let ab_len_sq = abx * abx + aby * aby;
    if ab_len_sq <= 1e-8 {
        return apx * apx + apy * apy;
    }
    let t = ((apx * abx + apy * aby) / ab_len_sq).clamp(0.0, 1.0);
    let cx = ax + abx * t;
    let cy = ay + aby * t;
    let dx = px - cx;
    let dy = py - cy;
    dx * dx + dy * dy
}
