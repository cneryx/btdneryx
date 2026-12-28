# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-26T19:33:05Z` | **Elapsed:** `8.6s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `exp_r13_self` (`oracle_ptr`, upd=650, tag=`exp_r13_self`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `r13_s3_tempo` (`oracle_ptr`, upd=1000, tag=`r13_s3_tempo`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `exp_r13_self` | `r13_s3_tempo` |
| :--- | :---: | :---: |
| `exp_r13_self` | — | **65.6%** [60.8-70.1] |
| `r13_s3_tempo` | **34.4%** [29.9-39.2] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`48.12%`, P1 WR=`51.88%`, skew=`-3.75pp` (`z=-0.75`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `exp_r13_self` | **100.0%** [100.0%, 100.0%] |  50.0% |
| `r13_s3_tempo` | **  0.0%** [ 0.0%,  0.0%] |  34.4% |
