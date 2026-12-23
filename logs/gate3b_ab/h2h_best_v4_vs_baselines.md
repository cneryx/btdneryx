# Spatial Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-23T14:12:05Z` | **Elapsed:** `78.3s`
- **Sim Provenance:** `sim_hash=c582b611306ca3bf...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.3-gate0-frozen` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=False` | `maps=data/maps/offside.toml`

## Checkpoint: `v4_s303/spatial_latest` (upd=800, tag=`v4_spatial`, obs=994)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `s101/spatial_latest` (upd=1200, tag=`v4_spatial`, obs=994)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `s303/spatial_latest` (upd=1200, tag=`v4_spatial`, obs=994)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `spatial_offside_v2_c16` (upd=3200, tag=`v4_spatial`, obs=994)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `checkpoints_spatial_offside_v3/spatial_latest` (upd=6200, tag=`v4_spatial`, obs=994)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `v4_s303/spatial_latest` | `s101/spatial_latest` | `s303/spatial_latest` | `spatial_offside_v2_c16` | `checkpoints_spatial_offside_v3/spatial_latest` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v4_s303/spatial_latest` | — | **92.1%** [89.1-94.4] | **75.8%** [71.3-79.7] | **98.8%** [97.1-99.5] | **100.0%** [99.0-100.0] |
| `s101/spatial_latest` | **7.9%** [5.6-10.9] | — | **61.4%** [56.5-66.0] | **100.0%** [99.0-100.0] | **97.8%** [95.8-98.8] |
| `s303/spatial_latest` | **24.2%** [20.3-28.7] | **38.6%** [34.0-43.5] | — | **99.8%** [98.6-100.0] | **100.0%** [99.0-100.0] |
| `spatial_offside_v2_c16` | **1.2%** [0.5-2.9] | **0.0%** [0.0-1.0] | **0.2%** [0.0-1.4] | — | **29.0%** [24.8-33.6] |
| `checkpoints_spatial_offside_v3/spatial_latest` | **0.0%** [0.0-1.0] | **2.2%** [1.2-4.2] | **0.0%** [0.0-1.0] | **71.0%** [66.4-75.2] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`49.05%`, P1 WR=`50.95%`, skew=`-1.90pp` (`z=-1.20`, N=`4000`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `v4_s303/spatial_latest` | **100.0%** [100.0%, 100.0%] |  50.0% |
| `s101/spatial_latest` | **  0.0%** [ 0.0%,  0.0%] |   7.9% |
| `s303/spatial_latest` | **  0.0%** [ 0.0%,  0.0%] |  24.2% |
| `spatial_offside_v2_c16` | **  0.0%** [ 0.0%,  0.0%] |   1.2% |
| `checkpoints_spatial_offside_v3/spatial_latest` | **  0.0%** [ 0.0%,  0.0%] |   0.0% |
