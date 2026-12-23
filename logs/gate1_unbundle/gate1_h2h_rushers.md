# Spatial Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-23T10:27:30Z` | **Elapsed:** `154.4s`
- **Sim Provenance:** `sim_hash=c582b611306ca3bf...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.3-gate0-frozen` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=False` | `maps=data/maps/offside.toml`

## Checkpoint: `separate_gru_bce_s2rT_s303/spatial_latest` (upd=225, tag=`v4_spatial`, obs=994)

| Opponent | N | WR% [95% Wilson CI] | Avg R | R18+% | R25+% | Farm% | MaxFarms | Darts | Aces | SellF | Boosts | Sends |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ProFarm | 400 | ** 93.8%** [90.9%, 95.7%] | 20.3 | 100.0% | 4.8% | 100.0% | 4.55 | 16.33 | 3.24 | 8.79 | 2.27 | 6.9 |
| Grandmaster | 400 | ** 31.1%** [26.8%, 35.8%] | 19.4 | 100.0% | 0.0% | 100.0% | 4.94 | 15.21 | 3.29 | 9.42 | 1.77 | 3.4 |
| GreedyBot | 400 | ** 45.1%** [40.3%, 50.0%] | 18.0 | 74.2% | 0.5% | 100.0% | 4.00 | 12.23 | 3.13 | 8.72 | 2.94 | 6.7 |
| FarmAllOut | 400 | ** 35.9%** [31.3%, 40.7%] | 17.5 | 65.5% | 1.5% | 100.0% | 4.19 | 12.08 | 2.56 | 8.48 | 1.86 | 3.8 |
| **ALL (Pooled / Macro 51.5%)** | 1600 | ** 51.5%** [49.0%, 53.9%] | 18.8 | 84.9% | 1.7% | 100.0% | 4.42 | 13.96 | 3.05 | 8.85 | 2.21 | - |

## Checkpoint: `separate_gru_bce_s2rF_s101/spatial_latest` (upd=225, tag=`v4_spatial`, obs=994)

| Opponent | N | WR% [95% Wilson CI] | Avg R | R18+% | R25+% | Farm% | MaxFarms | Darts | Aces | SellF | Boosts | Sends |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ProFarm | 400 | ** 98.5%** [96.8%, 99.3%] | 18.8 | 99.8% | 0.8% | 100.0% | 3.26 | 13.19 | 1.09 | 0.72 | 0.53 | 81.1 |
| Grandmaster | 400 | ** 60.8%** [55.9%, 65.4%] | 19.4 | 98.2% | 0.0% | 100.0% | 3.96 | 14.12 | 2.01 | 2.88 | 1.30 | 83.9 |
| GreedyBot | 400 | ** 14.8%** [11.6%, 18.6%] | 15.5 | 41.0% | 0.0% | 100.0% | 3.27 | 9.82 | 0.88 | 2.81 | 1.36 | 51.1 |
| FarmAllOut | 400 | ** 68.8%** [64.0%, 73.1%] | 18.8 | 95.5% | 0.0% | 100.0% | 3.14 | 13.05 | 1.66 | 3.43 | 1.71 | 73.3 |
| **ALL (Pooled / Macro 60.7%)** | 1600 | ** 60.7%** [58.3%, 63.1%] | 18.1 | 83.6% | 0.2% | 100.0% | 3.41 | 12.54 | 1.41 | 2.46 | 1.23 | - |

## Checkpoint: `spatial_offside_v2_c16` (upd=3200, tag=`v4_spatial`, obs=994)

| Opponent | N | WR% [95% Wilson CI] | Avg R | R18+% | R25+% | Farm% | MaxFarms | Darts | Aces | SellF | Boosts | Sends |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ProFarm | 400 | ** 86.2%** [82.5%, 89.3%] | 17.2 | 88.8% | 0.0% | 0.0% | 0.00 | 19.08 | 0.02 | 0.00 | 3.49 | 98.0 |
| Grandmaster | 400 | ** 60.2%** [55.4%, 64.9%] | 14.7 | 14.2% | 0.0% | 0.0% | 0.00 | 25.16 | 0.09 | 0.00 | 4.34 | 101.5 |
| GreedyBot | 400 | ** 48.5%** [43.6%, 53.4%] | 15.7 | 56.0% | 0.0% | 0.0% | 0.00 | 19.39 | 0.01 | 0.00 | 4.32 | 78.3 |
| FarmAllOut | 400 | ** 82.0%** [77.9%, 85.5%] | 17.2 | 87.0% | 0.0% | 0.0% | 0.00 | 17.20 | 0.03 | 0.00 | 3.90 | 95.6 |
| **ALL (Pooled / Macro 69.2%)** | 1600 | ** 69.2%** [66.9%, 71.5%] | 16.2 | 61.5% | 0.0% | 0.0% | 0.00 | 20.21 | 0.04 | 0.00 | 4.01 | - |

## Checkpoint: `checkpoints_spatial_offside_v3/spatial_latest` (upd=6200, tag=`v4_spatial`, obs=994)

| Opponent | N | WR% [95% Wilson CI] | Avg R | R18+% | R25+% | Farm% | MaxFarms | Darts | Aces | SellF | Boosts | Sends |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ProFarm | 400 | **  0.0%** [ 0.0%,  1.0%] | 10.8 | 0.0% | 0.0% | 28.0% | 0.48 | 2.85 | 4.69 | 0.19 | 1.09 | 9.9 |
| Grandmaster | 400 | **  0.0%** [ 0.0%,  1.0%] | 10.4 | 0.0% | 0.0% | 0.0% | 0.00 | 2.13 | 4.00 | 0.00 | 0.58 | 12.2 |
| GreedyBot | 400 | **  0.0%** [ 0.0%,  1.0%] | 10.8 | 0.0% | 0.0% | 64.8% | 0.85 | 2.47 | 4.46 | 0.15 | 1.04 | 9.6 |
| FarmAllOut | 400 | **  0.0%** [ 0.0%,  1.0%] | 10.8 | 0.0% | 0.0% | 31.8% | 0.57 | 2.92 | 4.68 | 0.20 | 1.11 | 10.1 |
| **ALL (Pooled / Macro 0.0%)** | 1600 | **  0.0%** [ 0.0%,  0.2%] | 10.7 | 0.0% | 0.0% | 31.1% | 0.48 | 2.59 | 4.46 | 0.14 | 0.95 | - |

## Multi-Checkpoint Comparison (WR% [95% Wilson CI])

| Checkpoint (upd) | Pooled WR% | ProFarm | Grandmaster | GreedyBot | FarmAllOut |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `separate_gru_bce_s2rT_s303/spatial_latest` (225) | **51.5%** [49.0-53.9] | 93.8% [90.9-95.7] | 31.1% [26.8-35.8] | 45.1% [40.3-50.0] | 35.9% [31.3-40.7] |
| `separate_gru_bce_s2rF_s101/spatial_latest` (225) | **60.7%** [58.3-63.1] | 98.5% [96.8-99.3] | 60.8% [55.9-65.4] | 14.8% [11.6-18.6] | 68.8% [64.0-73.1] |
| `spatial_offside_v2_c16` (3200) | **69.2%** [66.9-71.5] | 86.2% [82.5-89.3] | 60.2% [55.4-64.9] | 48.5% [43.6-53.4] | 82.0% [77.9-85.5] |
| `checkpoints_spatial_offside_v3/spatial_latest` (6200) | **0.0%** [0.0-0.2] | 0.0% [0.0-1.0] | 0.0% [0.0-1.0] | 0.0% [0.0-1.0] | 0.0% [0.0-1.0] |

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `separate_gru_bce_s2rT_s303/spatial_latest` | `separate_gru_bce_s2rF_s101/spatial_latest` | `spatial_offside_v2_c16` | `checkpoints_spatial_offside_v3/spatial_latest` |
| :--- | :---: | :---: | :---: | :---: |
| `separate_gru_bce_s2rT_s303/spatial_latest` | — | **8.0%** [5.7-11.1] | **1.8%** [0.8-3.6] | **0.2%** [0.0-1.4] |
| `separate_gru_bce_s2rF_s101/spatial_latest` | **92.0%** [88.9-94.3] | — | **0.8%** [0.3-2.2] | **2.8%** [1.5-4.9] |
| `spatial_offside_v2_c16` | **98.2%** [96.4-99.2] | **99.2%** [97.8-99.7] | — | **31.2%** [26.9-36.0] |
| `checkpoints_spatial_offside_v3/spatial_latest` | **99.8%** [98.6-100.0] | **97.2%** [95.1-98.5] | **68.8%** [64.0-73.1] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`49.96%`, P1 WR=`50.04%`, skew=`-0.08pp` (`z=-0.04`, N=`2400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `separate_gru_bce_s2rT_s303/spatial_latest` | **  0.0%** [ 0.0%,  0.0%] |   0.2% |
| `separate_gru_bce_s2rF_s101/spatial_latest` | **  0.0%** [ 0.0%,  0.0%] |   2.8% |
| `spatial_offside_v2_c16` | **  0.0%** [ 0.0%,  0.0%] |  31.2% |
| `checkpoints_spatial_offside_v3/spatial_latest` | **100.0%** [100.0%, 100.0%] |  50.0% |
