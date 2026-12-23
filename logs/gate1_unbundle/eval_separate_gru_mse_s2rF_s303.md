# Spatial Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-23T09:49:25Z` | **Elapsed:** `27.4s`
- **Sim Provenance:** `sim_hash=c582b611306ca3bf...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.3-gate0-frozen` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=False` | `maps=data/maps/offside.toml`

## Checkpoint: `spatial_latest` (upd=225, tag=`v4_spatial`, obs=994)

| Opponent | N | WR% [95% Wilson CI] | Avg R | R18+% | R25+% | Farm% | MaxFarms | Darts | Aces | SellF | Boosts | Sends |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ProFarm | 400 | ** 93.5%** [90.6%, 95.5%] | 20.2 | 100.0% | 0.0% | 100.0% | 4.08 | 14.08 | 4.28 | 4.74 | 2.00 | 7.3 |
| Grandmaster | 400 | ** 55.2%** [50.4%, 60.0%] | 19.4 | 99.8% | 0.0% | 100.0% | 4.03 | 14.29 | 3.90 | 5.46 | 1.67 | 4.2 |
| GreedyBot | 400 | ** 20.5%** [16.8%, 24.7%] | 16.5 | 58.2% | 0.0% | 100.0% | 3.96 | 11.46 | 2.89 | 6.83 | 1.79 | 1.0 |
| FarmAllOut | 400 | ** 23.2%** [19.4%, 27.6%] | 16.7 | 56.8% | 0.0% | 100.0% | 4.08 | 10.59 | 3.49 | 5.44 | 1.49 | 1.0 |
| **ALL (Pooled / Macro 48.1%)** | 1600 | ** 48.1%** [45.7%, 50.6%] | 18.2 | 78.7% | 0.0% | 100.0% | 4.04 | 12.60 | 3.64 | 5.62 | 1.74 | - |
