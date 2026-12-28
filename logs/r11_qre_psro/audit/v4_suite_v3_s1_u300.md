# Cross-Architecture H2H: `v3_s1_u300` (V5 `oracle_ptr`) vs `v4 Spatial`

- **sim_hash:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | **N:** `400` mirror-balanced games/pair | **sim2real:** `True` | **Elapsed:** `42.4s`

| v4 Opponent | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | V5 Farm% | v4 Farm% |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c3_t128_fork25/spatial_latest` | 400 | ** 66.6%** [61.9%, 71.1%] | 266-1-133 | 62.2% | 71.0% | -8.8pp | 12.8 | 0.0% | 4% | 100% |
| `c3_post_e2_cross_t128/spatial_latest` | 400 | ** 80.1%** [75.9%, 83.7%] | 320-1-79 | 79.5% | 80.8% | -1.2pp | 12.8 | 0.0% | 3% | 100% |
| `s1_stage2_unlocked/spatial_latest` | 400 | ** 71.9%** [67.3%, 76.1%] | 287-1-112 | 71.2% | 72.5% | -1.2pp | 13.0 | 0.0% | 3% | 100% |
| `checkpoints_step0/v4_bc_weighted_baked` | 400 | **100.0%** [99.0%, 100.0%] | 400-0-0 | 100.0% | 100.0% | +0.0pp | 12.8 | 0.0% | 4% | 100% |
