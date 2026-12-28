# Cross-Architecture H2H: `latest` (V5 `oracle_ptr`) vs `v4 Spatial`

- **sim_hash:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | **N:** `400` mirror-balanced games/pair | **sim2real:** `True` | **Elapsed:** `43.0s`

| v4 Opponent | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | V5 Farm% | v4 Farm% |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c3_t128_fork25/spatial_latest` | 400 | ** 87.2%** [83.6%, 90.2%] | 349-0-51 | 89.5% | 85.0% | +4.5pp | 13.3 | 0.0% | 0% | 100% |
| `c3_post_e2_cross_t128/spatial_latest` | 400 | ** 94.2%** [91.5%, 96.1%] | 377-0-23 | 95.0% | 93.5% | +1.5pp | 14.0 | 0.2% | 0% | 100% |
| `s1_stage2_unlocked/spatial_latest` | 400 | ** 75.0%** [70.5%, 79.0%] | 300-0-100 | 77.5% | 72.5% | +5.0pp | 13.7 | 0.0% | 0% | 100% |
| `checkpoints_step0/v4_bc_weighted_baked` | 400 | **100.0%** [99.0%, 100.0%] | 400-0-0 | 100.0% | 100.0% | +0.0pp | 13.8 | 0.0% | 0% | 100% |
