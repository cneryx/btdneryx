use crate::config::MapConfig;

const PATH_LUT_STEP_PX: f32 = 2.0;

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
        let mut samples = Vec::with_capacity(num_samples);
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

        Self {
            waypoints: waypoints.to_vec(),
            total_length: total,
            samples,
            inv_step: 1.0 / PATH_LUT_STEP_PX,
        }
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
        let max_idx = self.samples.len() - 2;
        // Safe: caller guarantees 0.0 <= dist < self.total_length (finite and non-negative)
        let mut idx = unsafe { f.to_int_unchecked::<usize>() };
        if idx > max_idx {
            idx = max_idx;
        }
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

#[derive(Debug, Clone)]
pub struct OffsideMap {
    pub width: f32,
    pub height: f32,
    pub min_x: f32,
    pub max_x: f32,
    pub min_y: f32,
    pub max_y: f32,
    pub track_collision_half_width: f32,
    pub ai_path: ArcLengthPath,
    pub sent_path: ArcLengthPath,
    pub same_paths: bool,
    lut_cell: f32,
    inv_lut_cell: f32,
    lut_w: usize,
    lut_h: usize,
    /// Precomputed distance from each grid cell center to the nearest track segment.
    track_dist_lut: Vec<f32>,
    /// Candidate RL placement grid points across Offside (filtered statically by bounds).
    pub rl_grid_points: Vec<[f32; 2]>,
    /// Precomputed exact distance from each `rl_grid_points[i]` to the nearest track segment.
    rl_grid_track_dist: Vec<f32>,
    pub rl_grid_step: f32,
    pub inv_rl_grid_step: f32,
    pub rl_grid_w: usize,
    pub rl_grid_h: usize,
}

impl OffsideMap {
    pub fn from_config(cfg: &MapConfig) -> Self {
        let ai_path = ArcLengthPath::from_waypoints(&cfg.ai_path);
        let sent_path = ArcLengthPath::from_waypoints(&cfg.sent_path);
        let same_paths = cfg.ai_path == cfg.sent_path;

        let lut_cell = cfg.lut_cell_size.max(1.0);
        let lut_w = (cfg.width / lut_cell).ceil() as usize;
        let lut_h = (cfg.height / lut_cell).ceil() as usize;
        let mut track_dist_lut = vec![0.0_f32; lut_w * lut_h];

        for gy in 0..lut_h {
            let y = (gy as f32 + 0.5) * lut_cell;
            for gx in 0..lut_w {
                let x = (gx as f32 + 0.5) * lut_cell;
                let d = if same_paths {
                    ai_path.min_dist_to_point(x, y)
                } else {
                    ai_path.min_dist_to_point(x, y).min(sent_path.min_dist_to_point(x, y))
                };
                track_dist_lut[gy * lut_w + gx] = d;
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
                let d = if same_paths {
                    ai_path.min_dist_to_point(x, y)
                } else {
                    ai_path.min_dist_to_point(x, y).min(sent_path.min_dist_to_point(x, y))
                };
                rl_grid_track_dist.push(d);
                x += step;
                row_w += 1;
            }
            if rl_grid_h == 0 {
                rl_grid_w = row_w;
            }
            rl_grid_h += 1;
            y += step;
        }

        Self {
            width: cfg.width,
            height: cfg.height,
            min_x: cfg.min_x,
            max_x: cfg.max_x,
            min_y: cfg.min_y,
            max_y: cfg.max_y,
            track_collision_half_width: cfg.track_collision_half_width,
            ai_path,
            sent_path,
            same_paths,
            lut_cell,
            inv_lut_cell: 1.0 / lut_cell,
            lut_w,
            lut_h,
            track_dist_lut,
            rl_grid_points,
            rl_grid_track_dist,
            rl_grid_step: step,
            inv_rl_grid_step: 1.0 / step,
            rl_grid_w,
            rl_grid_h,
        }
    }

    #[inline(always)]
    pub fn path_for(&self, is_sent: bool) -> &ArcLengthPath {
        if self.same_paths || !is_sent {
            &self.ai_path
        } else {
            &self.sent_path
        }
    }

    #[inline]
    pub fn dist_to_track_fast(&self, x: f32, y: f32) -> f32 {
        let gx = ((x * self.inv_lut_cell) as isize).clamp(0, self.lut_w as isize - 1) as usize;
        let gy = ((y * self.inv_lut_cell) as isize).clamp(0, self.lut_h as isize - 1) as usize;
        self.track_dist_lut[gy * self.lut_w + gx]
    }

    /// Exact static validity check for precomputed `rl_grid_points[grid_idx]`.
    #[inline]
    pub fn can_place_grid_point_static(&self, grid_idx: usize, footprint_radius: f32) -> bool {
        let [x, y] = self.rl_grid_points[grid_idx];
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

    /// Exact static validity check (playable bounds + non-overlap with tracks).
    #[inline]
    pub fn can_place_static(&self, x: f32, y: f32, footprint_radius: f32) -> bool {
        if x < self.min_x + footprint_radius * 0.5
            || x > self.max_x - footprint_radius * 0.5
            || y < self.min_y + footprint_radius * 0.5
            || y > self.max_y - footprint_radius * 0.5
        {
            return false;
        }
        let min_clear = self.track_collision_half_width + footprint_radius;
        // Fast reject via LUT, exact verification near boundary
        let approx = self.dist_to_track_fast(x, y);
        if approx >= min_clear + self.lut_cell {
            return true;
        }
        if approx + self.lut_cell < min_clear {
            return false;
        }
        let min_clear_sq = min_clear * min_clear;
        let exact_sq = if self.same_paths {
            self.ai_path.min_dist_to_point_sq(x, y)
        } else {
            self.ai_path
                .min_dist_to_point_sq(x, y)
                .min(self.sent_path.min_dist_to_point_sq(x, y))
        };
        exact_sq >= min_clear_sq
    }

    /// Canonical horizontal mirror coordinate (maps right half <-> left half).
    #[inline]
    pub fn mirror_x(&self, x: f32) -> f32 {
        self.width - x
    }

    /// Approximate Red Bloon Seconds (RBS) for the AI track at a given red speed.
    pub fn ai_rbs(&self, red_speed_px_per_s: f32) -> f32 {
        self.ai_path.total_length / red_speed_px_per_s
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
