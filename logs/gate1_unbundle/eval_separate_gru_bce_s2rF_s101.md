# Spatial Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-23T09:19:24Z` | **Elapsed:** `28.1s`
- **Sim Provenance:** `sim_hash=c582b611306ca3bf...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.3-gate0-frozen` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=False` | `maps=data/maps/offside.toml`

## Checkpoint: `spatial_latest` (upd=225, tag=`v4_spatial`, obs=994)

| Opponent | N | WR% [95% Wilson CI] | Avg R | R18+% | R25+% | Farm% | MaxFarms | Darts | Aces | SellF | Boosts | Sends |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ProFarm | 400 | ** 99.0%** [97.5%, 99.6%] | 18.7 | 100.0% | 0.0% | 100.0% | 3.28 | 13.19 | 1.10 | 0.67 | 0.49 | 81.3 |
| Grandmaster | 400 | ** 62.2%** [57.4%, 66.9%] | 19.3 | 96.5% | 0.8% | 100.0% | 3.94 | 13.93 | 2.03 | 2.96 | 1.36 | 83.6 |
| GreedyBot | 400 | ** 16.2%** [13.0%, 20.2%] | 15.8 | 46.5% | 0.0% | 100.0% | 3.30 | 10.28 | 1.01 | 2.81 | 1.34 | 52.6 |
| FarmAllOut | 400 | ** 67.8%** [63.0%, 72.1%] | 18.8 | 95.5% | 0.2% | 100.0% | 3.17 | 13.13 | 1.65 | 3.31 | 1.67 | 73.4 |
| **ALL (Pooled / Macro 61.3%)** | 1600 | ** 61.3%** [58.9%, 63.7%] | 18.2 | 84.6% | 0.2% | 100.0% | 3.42 | 12.63 | 1.45 | 2.44 | 1.21 | - |
