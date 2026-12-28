# Cross-Architecture H2H: `latest` (V5 `oracle_ptr`) vs `v4 Spatial`

- **sim_hash:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | **N:** `400` mirror-balanced games/pair | **sim2real:** `True` | **Elapsed:** `35.0s`

| v4 Opponent | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | V5 Farm% | v4 Farm% |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c3_t128_fork25/spatial_latest` | 400 | ** 74.9%** [70.4%, 78.9%] | 299-1-100 | 71.5% | 78.2% | -6.8pp | 10.9 | 0.0% | 0% | 100% |
| `c3_post_e2_cross_t128/spatial_latest` | 400 | ** 99.5%** [98.2%, 99.9%] | 398-0-2 | 99.5% | 99.5% | +0.0pp | 11.2 | 0.0% | 0% | 100% |
| `s1_stage2_unlocked/spatial_latest` | 400 | ** 95.8%** [93.3%, 97.3%] | 383-0-17 | 95.5% | 96.0% | -0.5pp | 11.0 | 0.0% | 0% | 100% |
| `checkpoints_step0/v4_bc_weighted_baked` | 400 | **100.0%** [99.0%, 100.0%] | 400-0-0 | 100.0% | 100.0% | +0.0pp | 13.0 | 0.0% | 0% | 100% |
