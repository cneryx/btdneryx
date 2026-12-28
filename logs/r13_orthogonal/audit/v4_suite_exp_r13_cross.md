# Cross-Architecture H2H: `latest` (V5 `oracle_ptr`) vs `v4 Spatial`

- **sim_hash:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | **N:** `400` mirror-balanced games/pair | **sim2real:** `True` | **Elapsed:** `48.2s`

| v4 Opponent | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | V5 Farm% | v4 Farm% |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c3_t128_fork25/spatial_latest` | 400 | ** 66.9%** [62.1%, 71.3%] | 267-1-132 | 66.2% | 67.5% | -1.2pp | 13.1 | 0.0% | 0% | 100% |
| `c3_post_e2_cross_t128/spatial_latest` | 400 | ** 80.9%** [76.7%, 84.4%] | 323-1-76 | 78.8% | 83.0% | -4.2pp | 13.7 | 0.8% | 0% | 100% |
| `s1_stage2_unlocked/spatial_latest` | 400 | ** 84.0%** [80.1%, 87.3%] | 335-2-63 | 82.8% | 85.2% | -2.5pp | 13.8 | 0.2% | 0% | 100% |
| `checkpoints_step0/v4_bc_weighted_baked` | 400 | ** 99.5%** [98.2%, 99.9%] | 398-0-2 | 99.5% | 99.5% | +0.0pp | 13.6 | 3.0% | 0% | 100% |
