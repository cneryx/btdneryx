# Cross-Architecture H2H: `latest` (V5 `oracle_ptr`) vs `v4 Spatial`

- **sim_hash:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | **N:** `400` mirror-balanced games/pair | **sim2real:** `True` | **Elapsed:** `43.4s`

| v4 Opponent | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | V5 Farm% | v4 Farm% |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c3_t128_fork25/spatial_latest` | 400 | ** 79.4%** [75.1%, 83.1%] | 317-1-82 | 79.0% | 79.8% | -0.8pp | 13.1 | 0.0% | 0% | 100% |
| `c3_post_e2_cross_t128/spatial_latest` | 400 | ** 94.6%** [92.0%, 96.4%] | 378-1-21 | 92.2% | 97.0% | -4.8pp | 13.6 | 2.5% | 0% | 100% |
| `s1_stage2_unlocked/spatial_latest` | 400 | ** 83.0%** [79.0%, 86.4%] | 332-0-68 | 85.0% | 81.0% | +4.0pp | 13.6 | 0.0% | 0% | 100% |
| `checkpoints_step0/v4_bc_weighted_baked` | 400 | **100.0%** [99.0%, 100.0%] | 400-0-0 | 100.0% | 100.0% | +0.0pp | 13.1 | 0.8% | 0% | 100% |
