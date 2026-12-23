# Spatial Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-23T02:03:40Z` | **Elapsed:** `37.0s`
- **Sim Provenance:** `sim_hash=31154f9a6196879e...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.1-truth-gate` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=False` | `maps=data/maps/offside.toml`

## Checkpoint: `bc_gm_m5_250` (upd=0, tag=`bc_warmup`, obs=994)

| Opponent | N | WR% [95% Wilson CI] | Avg R | R18+% | R25+% | Farm% | MaxFarms | Darts | Aces | SellF | Boosts | Sends |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ProFarm | 400 | ** 67.8%** [63.0%, 72.1%] | 20.4 | 93.8% | 9.8% | 100.0% | 4.31 | 10.56 | 2.18 | 13.87 | 3.00 | 5.2 |
| Grandmaster | 400 | **  6.2%** [ 4.3%,  9.1%] | 12.1 | 16.0% | 0.2% | 100.0% | 3.99 | 3.87 | 0.44 | 4.13 | 2.17 | 0.9 |
| GreedyBot | 400 | **  3.8%** [ 2.3%,  6.1%] | 13.0 | 18.8% | 0.8% | 100.0% | 3.67 | 4.74 | 0.65 | 4.79 | 2.07 | 0.2 |
| FarmAllOut | 400 | ** 15.1%** [11.9%, 19.0%] | 15.7 | 44.8% | 0.5% | 100.0% | 3.60 | 7.03 | 0.81 | 4.52 | 1.67 | 0.7 |
| **ALL (Pooled / Macro 23.2%)** | 1600 | ** 23.2%** [21.2%, 25.4%] | 15.3 | 43.3% | 2.8% | 100.0% | 3.89 | 6.55 | 1.02 | 6.83 | 2.23 | - |
