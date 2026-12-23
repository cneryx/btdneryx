# Spatial Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-23T09:07:54Z` | **Elapsed:** `31.1s`
- **Sim Provenance:** `sim_hash=c582b611306ca3bf...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.3-gate0-frozen` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `spatial_latest` (upd=225, tag=`v4_spatial`, obs=994)

| Opponent | N | WR% [95% Wilson CI] | Avg R | R18+% | R25+% | Farm% | MaxFarms | Darts | Aces | SellF | Boosts | Sends |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ProFarm | 400 | ** 91.8%** [88.6%, 94.1%] | 20.2 | 100.0% | 2.2% | 100.0% | 7.84 | 14.93 | 1.85 | 11.74 | 2.21 | 6.4 |
| Grandmaster | 400 | ** 39.5%** [34.8%, 44.4%] | 19.2 | 97.8% | 0.0% | 100.0% | 7.08 | 14.88 | 2.71 | 12.16 | 2.17 | 3.7 |
| GreedyBot | 400 | ** 15.0%** [11.8%, 18.8%] | 16.0 | 46.2% | 0.0% | 100.0% | 5.87 | 10.79 | 1.54 | 9.80 | 1.68 | 1.9 |
| FarmAllOut | 400 | **  5.8%** [ 3.9%,  8.5%] | 15.3 | 35.8% | 0.0% | 100.0% | 6.45 | 8.59 | 1.24 | 8.11 | 0.94 | 0.9 |
| **ALL (Pooled / Macro 38.0%)** | 1600 | ** 38.0%** [35.7%, 40.4%] | 17.7 | 69.9% | 0.6% | 100.0% | 6.81 | 12.30 | 1.84 | 10.45 | 1.75 | - |
