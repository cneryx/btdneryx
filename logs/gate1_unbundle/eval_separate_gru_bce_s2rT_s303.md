# Spatial Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-23T09:15:42Z` | **Elapsed:** `34.9s`
- **Sim Provenance:** `sim_hash=c582b611306ca3bf...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.3-gate0-frozen` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `spatial_latest` (upd=225, tag=`v4_spatial`, obs=994)

| Opponent | N | WR% [95% Wilson CI] | Avg R | R18+% | R25+% | Farm% | MaxFarms | Darts | Aces | SellF | Boosts | Sends |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ProFarm | 400 | ** 93.8%** [90.9%, 95.7%] | 20.3 | 100.0% | 4.8% | 100.0% | 4.55 | 16.33 | 3.24 | 8.79 | 2.27 | 6.9 |
| Grandmaster | 400 | ** 31.1%** [26.8%, 35.8%] | 19.4 | 100.0% | 0.0% | 100.0% | 4.94 | 15.21 | 3.29 | 9.42 | 1.77 | 3.4 |
| GreedyBot | 400 | ** 45.1%** [40.3%, 50.0%] | 18.0 | 74.2% | 0.5% | 100.0% | 4.00 | 12.23 | 3.13 | 8.72 | 2.94 | 6.7 |
| FarmAllOut | 400 | ** 35.9%** [31.3%, 40.7%] | 17.5 | 65.5% | 1.5% | 100.0% | 4.19 | 12.08 | 2.56 | 8.48 | 1.86 | 3.8 |
| **ALL (Pooled / Macro 51.5%)** | 1600 | ** 51.5%** [49.0%, 53.9%] | 18.8 | 84.9% | 1.7% | 100.0% | 4.42 | 13.96 | 3.05 | 8.85 | 2.21 | - |
