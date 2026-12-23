# Spatial Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-23T09:23:12Z` | **Elapsed:** `29.2s`
- **Sim Provenance:** `sim_hash=c582b611306ca3bf...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.3-gate0-frozen` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=False` | `maps=data/maps/offside.toml`

## Checkpoint: `spatial_latest` (upd=225, tag=`v4_spatial`, obs=994)

| Opponent | N | WR% [95% Wilson CI] | Avg R | R18+% | R25+% | Farm% | MaxFarms | Darts | Aces | SellF | Boosts | Sends |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ProFarm | 400 | ** 99.5%** [98.2%, 99.9%] | 20.3 | 100.0% | 2.5% | 100.0% | 5.92 | 12.63 | 2.77 | 10.47 | 2.04 | 8.1 |
| Grandmaster | 400 | ** 34.4%** [29.9%, 39.2%] | 19.3 | 99.5% | 0.8% | 100.0% | 4.75 | 12.29 | 2.79 | 6.28 | 1.91 | 4.2 |
| GreedyBot | 400 | ** 21.1%** [17.4%, 25.4%] | 15.9 | 49.0% | 0.0% | 100.0% | 4.41 | 9.63 | 1.55 | 6.39 | 1.82 | 2.2 |
| FarmAllOut | 400 | ** 10.8%** [ 8.1%, 14.2%] | 15.6 | 40.2% | 0.5% | 100.0% | 5.11 | 7.82 | 1.48 | 5.97 | 1.82 | 1.9 |
| **ALL (Pooled / Macro 41.4%)** | 1600 | ** 41.4%** [39.0%, 43.9%] | 17.8 | 72.2% | 0.9% | 100.0% | 5.05 | 10.60 | 2.15 | 7.28 | 1.90 | - |
