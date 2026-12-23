# Spatial Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-23T09:30:49Z` | **Elapsed:** `31.1s`
- **Sim Provenance:** `sim_hash=c582b611306ca3bf...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.3-gate0-frozen` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `spatial_latest` (upd=225, tag=`v4_spatial`, obs=994)

| Opponent | N | WR% [95% Wilson CI] | Avg R | R18+% | R25+% | Farm% | MaxFarms | Darts | Aces | SellF | Boosts | Sends |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ProFarm | 400 | ** 94.2%** [91.5%, 96.1%] | 20.1 | 99.8% | 0.5% | 100.0% | 3.11 | 12.06 | 1.03 | 10.13 | 2.10 | 22.3 |
| Grandmaster | 400 | ** 28.9%** [24.7%, 33.5%] | 19.2 | 96.2% | 0.2% | 100.0% | 3.20 | 11.16 | 1.35 | 9.37 | 2.10 | 10.5 |
| GreedyBot | 400 | ** 15.8%** [12.5%, 19.6%] | 15.9 | 46.2% | 1.0% | 100.0% | 2.75 | 9.29 | 1.10 | 8.88 | 1.55 | 11.7 |
| FarmAllOut | 400 | **  2.0%** [ 1.0%,  3.9%] | 14.9 | 28.5% | 0.0% | 100.0% | 2.65 | 8.00 | 0.65 | 7.44 | 0.83 | 18.1 |
| **ALL (Pooled / Macro 35.2%)** | 1600 | ** 35.2%** [32.9%, 37.6%] | 17.5 | 67.7% | 0.4% | 100.0% | 2.93 | 10.13 | 1.03 | 8.96 | 1.65 | - |
