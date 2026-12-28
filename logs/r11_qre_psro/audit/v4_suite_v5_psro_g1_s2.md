# Cross-Architecture H2H: `latest` (V5 `oracle_ptr`) vs `v4 Spatial`

- **sim_hash:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | **N:** `400` mirror-balanced games/pair | **sim2real:** `True` | **Elapsed:** `36.2s`

| v4 Opponent | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | V5 Farm% | v4 Farm% |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c3_t128_fork25/spatial_latest` | 400 | ** 85.8%** [82.0%, 88.8%] | 343-0-57 | 84.0% | 87.5% | -3.5pp | 11.2 | 0.0% | 0% | 100% |
| `c3_post_e2_cross_t128/spatial_latest` | 400 | ** 95.5%** [93.0%, 97.1%] | 382-0-18 | 95.5% | 95.5% | +0.0pp | 11.7 | 0.0% | 0% | 100% |
| `s1_stage2_unlocked/spatial_latest` | 400 | ** 94.5%** [91.8%, 96.3%] | 378-0-22 | 95.0% | 94.0% | +1.0pp | 11.1 | 0.0% | 0% | 100% |
| `checkpoints_step0/v4_bc_weighted_baked` | 400 | **100.0%** [99.0%, 100.0%] | 400-0-0 | 100.0% | 100.0% | +0.0pp | 13.1 | 0.0% | 0% | 100% |
