# Spatial Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-23T01:53:50Z` | **Elapsed:** `38.7s`
- **Sim Provenance:** `sim_hash=31154f9a6196879e...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.1-truth-gate` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=False` | `maps=data/maps/offside.toml`

## Checkpoint: `bc_gm_180` (upd=0, tag=`bc_warmup`, obs=994)

| Opponent | N | WR% [95% Wilson CI] | Avg R | R18+% | R25+% | Farm% | MaxFarms | Darts | Aces | SellF | Boosts | Sends |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ProFarm | 400 | ** 12.5%** [ 9.6%, 16.1%] | 22.7 | 87.2% | 48.0% | 100.0% | 2.85 | 13.17 | 1.98 | 54.16 | 3.42 | 1.5 |
| Grandmaster | 400 | **  6.5%** [ 4.5%,  9.4%] | 19.5 | 98.8% | 0.0% | 100.0% | 3.18 | 11.47 | 2.07 | 20.15 | 2.97 | 1.0 |
| GreedyBot | 400 | ** 58.2%** [53.4%, 63.0%] | 20.2 | 95.8% | 13.5% | 100.0% | 3.67 | 10.84 | 1.64 | 21.52 | 4.00 | 3.7 |
| FarmAllOut | 400 | ** 36.5%** [31.9%, 41.3%] | 19.8 | 84.8% | 19.5% | 100.0% | 2.61 | 11.72 | 1.92 | 23.56 | 3.42 | 1.0 |
| **ALL (Pooled / Macro 28.4%)** | 1600 | ** 28.4%** [26.3%, 30.7%] | 20.6 | 91.6% | 20.2% | 100.0% | 3.08 | 11.80 | 1.90 | 29.85 | 3.45 | - |
