# Cross-Architecture H2H: `v5min_clone_s303` (V5 `oracle_ptr`) vs `v4 Spatial`

- **sim_hash:** `c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228` | **N:** `400` mirror-balanced games/pair | **sim2real:** `True` | **Elapsed:** `48.4s`

| v4 Opponent | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | V5 Farm% | v4 Farm% |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `s303/spatial_latest` | 400 | ** 60.2%** [55.4%, 64.9%] | 241-0-159 | 59.5% | 61.0% | -1.5pp | 14.9 | 11.8% | 100% | 100% |
| `s101/spatial_latest` | 400 | ** 19.0%** [15.5%, 23.1%] | 70-12-318 | 21.0% | 17.0% | +4.0pp | 13.7 | 10.5% | 100% | 10% |
| `checkpoints_spatial_offside_v2/spatial_offside_v2_c16` | 400 | ** 97.8%** [95.8%, 98.8%] | 391-0-9 | 98.0% | 97.5% | +0.5pp | 10.4 | 0.5% | 85% | 0% |
| `checkpoints_spatial_offside_v3/spatial_latest` | 400 | **100.0%** [99.0%, 100.0%] | 400-0-0 | 100.0% | 100.0% | +0.0pp | 8.2 | 0.0% | 100% | 59% |
