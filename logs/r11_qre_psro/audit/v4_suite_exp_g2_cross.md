# Cross-Architecture H2H: `latest` (V5 `oracle_ptr`) vs `v4 Spatial`

- **sim_hash:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | **N:** `400` mirror-balanced games/pair | **sim2real:** `True` | **Elapsed:** `48.8s`

| v4 Opponent | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | V5 Farm% | v4 Farm% |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c3_t128_fork25/spatial_latest` | 400 | ** 87.4%** [83.8%, 90.3%] | 349-1-50 | 86.8% | 88.0% | -1.2pp | 13.0 | 0.0% | 0% | 100% |
| `c3_post_e2_cross_t128/spatial_latest` | 400 | ** 97.5%** [95.5%, 98.6%] | 390-0-10 | 99.0% | 96.0% | +3.0pp | 13.8 | 1.5% | 0% | 100% |
| `s1_stage2_unlocked/spatial_latest` | 400 | ** 97.2%** [95.1%, 98.5%] | 389-0-11 | 95.5% | 99.0% | -3.5pp | 13.5 | 0.5% | 0% | 100% |
| `checkpoints_step0/v4_bc_weighted_baked` | 400 | ** 99.2%** [97.8%, 99.7%] | 397-0-3 | 99.5% | 99.0% | +0.5pp | 14.1 | 5.0% | 0% | 100% |
