# Cross-Architecture H2H: `latest` (V5 `oracle_ptr`) vs `v4 Spatial`

- **sim_hash:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | **N:** `400` mirror-balanced games/pair | **sim2real:** `True` | **Elapsed:** `45.0s`

| v4 Opponent | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | V5 Farm% | v4 Farm% |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c3_t128_fork25/spatial_latest` | 400 | ** 81.6%** [77.5%, 85.1%] | 326-1-73 | 81.0% | 82.2% | -1.2pp | 12.9 | 0.0% | 0% | 100% |
| `c3_post_e2_cross_t128/spatial_latest` | 400 | ** 94.9%** [92.3%, 96.6%] | 378-3-19 | 94.8% | 95.0% | -0.2pp | 13.4 | 0.2% | 0% | 100% |
| `s1_stage2_unlocked/spatial_latest` | 400 | ** 96.0%** [93.6%, 97.5%] | 384-0-16 | 96.5% | 95.5% | +1.0pp | 13.7 | 0.0% | 0% | 100% |
| `checkpoints_step0/v4_bc_weighted_baked` | 400 | **100.0%** [99.0%, 100.0%] | 400-0-0 | 100.0% | 100.0% | +0.0pp | 13.1 | 0.2% | 0% | 100% |
