# Cross-Architecture H2H: `latest` (V5 `oracle_ptr`) vs `v4 Spatial`

- **sim_hash:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | **N:** `400` mirror-balanced games/pair | **sim2real:** `True` | **Elapsed:** `38.8s`

| v4 Opponent | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | V5 Farm% | v4 Farm% |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c3_t128_fork25/spatial_latest` | 400 | ** 88.2%** [84.7%, 91.0%] | 353-0-47 | 88.0% | 88.5% | -0.5pp | 12.9 | 0.0% | 0% | 100% |
| `c3_post_e2_cross_t128/spatial_latest` | 400 | ** 96.5%** [94.2%, 97.9%] | 386-0-14 | 98.0% | 95.0% | +3.0pp | 13.6 | 0.0% | 0% | 100% |
| `s1_stage2_unlocked/spatial_latest` | 400 | ** 95.2%** [92.7%, 96.9%] | 381-0-19 | 96.5% | 94.0% | +2.5pp | 13.5 | 0.0% | 0% | 100% |
| `checkpoints_step0/v4_bc_weighted_baked` | 400 | **100.0%** [99.0%, 100.0%] | 400-0-0 | 100.0% | 100.0% | +0.0pp | 12.8 | 0.0% | 2% | 100% |
