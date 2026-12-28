# Cross-Architecture H2H: `v3_s1_u300` (V5 `oracle_ptr`) vs `v4 Spatial`

- **sim_hash:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | **N:** `400` mirror-balanced games/pair | **sim2real:** `True` | **Elapsed:** `42.1s`

| v4 Opponent | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | V5 Farm% | v4 Farm% |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c3_t128_fork25/spatial_latest` | 400 | ** 66.6%** [61.9%, 71.1%] | 265-3-132 | 64.5% | 68.8% | -4.2pp | 12.8 | 0.0% | 3% | 100% |
| `c3_post_e2_cross_t128/spatial_latest` | 400 | ** 75.0%** [70.5%, 79.0%] | 300-0-100 | 77.0% | 73.0% | +4.0pp | 12.8 | 0.0% | 4% | 100% |
| `s1_stage2_unlocked/spatial_latest` | 400 | ** 71.0%** [66.4%, 75.2%] | 284-0-116 | 74.5% | 67.5% | +7.0pp | 13.1 | 0.0% | 2% | 100% |
| `checkpoints_step0/v4_bc_weighted_baked` | 400 | **100.0%** [99.0%, 100.0%] | 400-0-0 | 100.0% | 100.0% | +0.0pp | 12.8 | 0.2% | 4% | 100% |
