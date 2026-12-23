# Cross-Architecture H2H: `latest` (V5 `oracle_ptr`) vs `v4 Spatial`

- **sim_hash:** `c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228` | **N:** `400` mirror-balanced games/pair | **sim2real:** `True` | **Elapsed:** `57.1s`

| v4 Opponent | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | V5 Farm% | v4 Farm% |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v4_s303/spatial_latest` | 400 | ** 11.5%** [ 8.7%, 15.0%] | 44-4-352 | 9.5% | 13.5% | -4.0pp | 13.6 | 34.2% | 100% | 100% |
| `s101/spatial_latest` | 400 | ** 21.8%** [18.0%, 26.1%] | 77-20-303 | 21.0% | 22.5% | -1.5pp | 13.9 | 37.0% | 100% | 42% |
| `s303/spatial_latest` | 400 | ** 91.5%** [88.4%, 93.9%] | 366-0-34 | 92.0% | 91.0% | +1.0pp | 17.8 | 83.8% | 100% | 100% |
| `checkpoints_spatial_offside_v2/spatial_offside_v2_c16` | 400 | **100.0%** [99.0%, 100.0%] | 400-0-0 | 100.0% | 100.0% | +0.0pp | 10.7 | 0.0% | 92% | 0% |
| `checkpoints_spatial_offside_v3/spatial_latest` | 400 | ** 99.8%** [98.6%, 100.0%] | 399-0-1 | 100.0% | 99.5% | +0.5pp | 11.1 | 0.0% | 100% | 0% |
