# Cross-Architecture H2H: `latest` (V5 `oracle_ptr`) vs `v4 Spatial`

- **sim_hash:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | **N:** `400` mirror-balanced games/pair | **sim2real:** `True` | **Elapsed:** `40.1s`

| v4 Opponent | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | V5 Farm% | v4 Farm% |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c3_t128_fork25/spatial_latest` | 400 | ** 91.1%** [87.9%, 93.5%] | 364-1-35 | 91.0% | 91.2% | -0.2pp | 13.1 | 0.0% | 0% | 100% |
| `c3_post_e2_cross_t128/spatial_latest` | 400 | ** 97.5%** [95.5%, 98.6%] | 390-0-10 | 97.0% | 98.0% | -1.0pp | 13.6 | 0.0% | 0% | 100% |
| `s1_stage2_unlocked/spatial_latest` | 400 | ** 94.8%** [92.1%, 96.5%] | 379-0-21 | 94.0% | 95.5% | -1.5pp | 13.2 | 0.0% | 0% | 100% |
| `checkpoints_step0/v4_bc_weighted_baked` | 400 | **100.0%** [99.0%, 100.0%] | 400-0-0 | 100.0% | 100.0% | +0.0pp | 13.4 | 0.0% | 0% | 100% |
