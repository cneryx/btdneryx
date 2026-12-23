# Spatial Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-23T09:11:47Z` | **Elapsed:** `32.1s`
- **Sim Provenance:** `sim_hash=c582b611306ca3bf...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.3-gate0-frozen` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `spatial_latest` (upd=225, tag=`v4_spatial`, obs=994)

| Opponent | N | WR% [95% Wilson CI] | Avg R | R18+% | R25+% | Farm% | MaxFarms | Darts | Aces | SellF | Boosts | Sends |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ProFarm | 400 | ** 98.5%** [96.8%, 99.3%] | 20.1 | 100.0% | 2.0% | 100.0% | 7.00 | 16.00 | 1.03 | 10.32 | 2.02 | 8.5 |
| Grandmaster | 400 | ** 41.0%** [36.3%, 45.9%] | 19.3 | 98.0% | 0.2% | 100.0% | 6.92 | 15.41 | 1.06 | 12.53 | 2.27 | 5.2 |
| GreedyBot | 400 | **  9.8%** [ 7.2%, 13.1%] | 15.6 | 40.5% | 0.0% | 100.0% | 5.71 | 8.76 | 0.52 | 9.18 | 1.85 | 3.6 |
| FarmAllOut | 400 | ** 40.5%** [35.8%, 45.4%] | 17.0 | 67.0% | 0.0% | 100.0% | 6.25 | 12.58 | 0.86 | 8.06 | 1.36 | 3.7 |
| **ALL (Pooled / Macro 47.4%)** | 1600 | ** 47.4%** [45.0%, 49.9%] | 18.0 | 76.4% | 0.6% | 100.0% | 6.47 | 13.19 | 0.87 | 10.02 | 1.88 | - |
