# Cross-Architecture H2H: `latest` (V5 `oracle_ptr`) vs `v4 Spatial`

- **sim_hash:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | **N:** `400` mirror-balanced games/pair | **sim2real:** `True` | **Elapsed:** `41.3s`

| v4 Opponent | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | V5 Farm% | v4 Farm% |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c3_t128_fork25/spatial_latest` | 400 | ** 93.5%** [90.6%, 95.5%] | 374-0-26 | 95.5% | 91.5% | +4.0pp | 12.8 | 0.0% | 4% | 100% |
| `c3_post_e2_cross_t128/spatial_latest` | 400 | ** 97.2%** [95.1%, 98.5%] | 389-0-11 | 97.5% | 97.0% | +0.5pp | 13.4 | 0.5% | 2% | 100% |
| `s1_stage2_unlocked/spatial_latest` | 400 | ** 98.2%** [96.4%, 99.2%] | 393-0-7 | 98.5% | 98.0% | +0.5pp | 13.0 | 0.0% | 6% | 100% |
| `checkpoints_step0/v4_bc_weighted_baked` | 400 | **100.0%** [99.0%, 100.0%] | 400-0-0 | 100.0% | 100.0% | +0.0pp | 12.5 | 0.0% | 1% | 100% |
