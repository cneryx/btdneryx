# Cross-Architecture H2H: `latest` (V5 `oracle_ptr`) vs `v4 Spatial`

- **sim_hash:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | **N:** `400` mirror-balanced games/pair | **sim2real:** `True` | **Elapsed:** `39.6s`

| v4 Opponent | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | V5 Farm% | v4 Farm% |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c3_t128_fork25/spatial_latest` | 400 | ** 66.4%** [61.6%, 70.8%] | 265-1-134 | 69.5% | 63.2% | +6.2pp | 12.8 | 0.0% | 1% | 100% |
| `c3_post_e2_cross_t128/spatial_latest` | 400 | ** 83.9%** [80.0%, 87.2%] | 335-1-64 | 82.0% | 85.8% | -3.8pp | 13.2 | 0.0% | 1% | 100% |
| `s1_stage2_unlocked/spatial_latest` | 400 | ** 22.4%** [18.6%, 26.7%] | 89-1-310 | 22.2% | 22.5% | -0.2pp | 12.2 | 0.0% | 0% | 100% |
| `checkpoints_step0/v4_bc_weighted_baked` | 400 | **100.0%** [99.0%, 100.0%] | 400-0-0 | 100.0% | 100.0% | +0.0pp | 13.0 | 0.0% | 0% | 100% |
