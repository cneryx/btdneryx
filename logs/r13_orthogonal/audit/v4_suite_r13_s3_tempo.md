# Cross-Architecture H2H: `latest` (V5 `oracle_ptr`) vs `v4 Spatial`

- **sim_hash:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | **N:** `400` mirror-balanced games/pair | **sim2real:** `True` | **Elapsed:** `40.0s`

| v4 Opponent | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | V5 Farm% | v4 Farm% |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c3_t128_fork25/spatial_latest` | 400 | ** 77.8%** [73.4%, 81.6%] | 311-0-89 | 75.5% | 80.0% | -4.5pp | 13.0 | 0.0% | 1% | 100% |
| `c3_post_e2_cross_t128/spatial_latest` | 400 | ** 99.5%** [98.2%, 99.9%] | 398-0-2 | 99.5% | 99.5% | +0.0pp | 13.3 | 0.0% | 0% | 100% |
| `s1_stage2_unlocked/spatial_latest` | 400 | ** 82.0%** [77.9%, 85.5%] | 328-0-72 | 79.5% | 84.5% | -5.0pp | 13.2 | 0.0% | 0% | 100% |
| `checkpoints_step0/v4_bc_weighted_baked` | 400 | **100.0%** [99.0%, 100.0%] | 400-0-0 | 100.0% | 100.0% | +0.0pp | 13.1 | 0.2% | 0% | 100% |
