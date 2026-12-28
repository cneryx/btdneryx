# Cross-Architecture H2H: `latest` (V5 `oracle_ptr`) vs `v4 Spatial`

- **sim_hash:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | **N:** `400` mirror-balanced games/pair | **sim2real:** `True` | **Elapsed:** `46.5s`

| v4 Opponent | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | V5 Farm% | v4 Farm% |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c3_t128_fork25/spatial_latest` | 400 | ** 78.8%** [74.5%, 82.5%] | 315-0-85 | 75.0% | 82.5% | -7.5pp | 12.8 | 0.0% | 1% | 100% |
| `c3_post_e2_cross_t128/spatial_latest` | 400 | ** 53.5%** [48.6%, 58.3%] | 214-0-186 | 55.5% | 51.5% | +4.0pp | 12.6 | 0.0% | 5% | 100% |
| `s1_stage2_unlocked/spatial_latest` | 400 | ** 11.2%** [ 8.5%, 14.7%] | 45-0-355 | 13.5% | 9.0% | +4.5pp | 11.6 | 0.0% | 2% | 100% |
| `checkpoints_step0/v4_bc_weighted_baked` | 400 | ** 97.5%** [95.5%, 98.6%] | 390-0-10 | 96.5% | 98.5% | -2.0pp | 13.7 | 7.8% | 0% | 100% |
