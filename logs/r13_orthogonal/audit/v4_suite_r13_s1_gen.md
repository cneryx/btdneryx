# Cross-Architecture H2H: `latest` (V5 `oracle_ptr`) vs `v4 Spatial`

- **sim_hash:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | **N:** `400` mirror-balanced games/pair | **sim2real:** `True` | **Elapsed:** `39.2s`

| v4 Opponent | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | V5 Farm% | v4 Farm% |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c3_t128_fork25/spatial_latest` | 400 | ** 93.8%** [90.9%, 95.7%] | 375-0-25 | 94.0% | 93.5% | +0.5pp | 13.0 | 0.0% | 10% | 100% |
| `c3_post_e2_cross_t128/spatial_latest` | 400 | ** 98.8%** [97.1%, 99.5%] | 395-0-5 | 99.5% | 98.0% | +1.5pp | 13.7 | 0.0% | 1% | 100% |
| `s1_stage2_unlocked/spatial_latest` | 400 | ** 97.8%** [95.8%, 98.8%] | 391-0-9 | 98.0% | 97.5% | +0.5pp | 13.3 | 0.0% | 1% | 100% |
| `checkpoints_step0/v4_bc_weighted_baked` | 400 | **100.0%** [99.0%, 100.0%] | 400-0-0 | 100.0% | 100.0% | +0.0pp | 13.0 | 0.2% | 4% | 100% |
