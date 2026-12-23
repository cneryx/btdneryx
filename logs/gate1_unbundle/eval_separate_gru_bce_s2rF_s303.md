# Spatial Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-23T09:27:01Z` | **Elapsed:** `33.5s`
- **Sim Provenance:** `sim_hash=c582b611306ca3bf...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.3-gate0-frozen` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=False` | `maps=data/maps/offside.toml`

## Checkpoint: `spatial_latest` (upd=225, tag=`v4_spatial`, obs=994)

| Opponent | N | WR% [95% Wilson CI] | Avg R | R18+% | R25+% | Farm% | MaxFarms | Darts | Aces | SellF | Boosts | Sends |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ProFarm | 400 | ** 94.8%** [92.1%, 96.5%] | 20.3 | 100.0% | 3.2% | 100.0% | 3.26 | 11.13 | 3.46 | 7.51 | 2.31 | 6.0 |
| Grandmaster | 400 | ** 26.0%** [21.9%, 30.5%] | 19.2 | 98.8% | 0.2% | 100.0% | 2.94 | 10.09 | 3.56 | 7.24 | 2.28 | 3.8 |
| GreedyBot | 400 | ** 26.5%** [22.4%, 31.0%] | 16.6 | 55.0% | 0.2% | 100.0% | 3.06 | 8.20 | 2.81 | 7.67 | 2.73 | 3.1 |
| FarmAllOut | 400 | ** 44.5%** [39.7%, 49.4%] | 18.4 | 75.0% | 1.8% | 100.0% | 3.15 | 8.81 | 4.01 | 6.34 | 2.72 | 3.2 |
| **ALL (Pooled / Macro 47.9%)** | 1600 | ** 47.9%** [45.5%, 50.4%] | 18.6 | 82.2% | 1.4% | 100.0% | 3.10 | 9.56 | 3.46 | 7.19 | 2.51 | - |
