# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-26T19:11:20Z` | **Elapsed:** `8.8s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `exp_g2end_self` (`oracle_ptr`, upd=650, tag=`exp_g2end_self`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `r13_s3_tempo` (`oracle_ptr`, upd=1000, tag=`r13_s3_tempo`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `exp_g2end_self` | `r13_s3_tempo` |
| :--- | :---: | :---: |
| `exp_g2end_self` | — | **0.8%** [0.3-2.2] |
| `r13_s3_tempo` | **99.2%** [97.8-99.7] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`50.25%`, P1 WR=`49.75%`, skew=`+0.50pp` (`z=+0.10`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `exp_g2end_self` | **  0.0%** [ 0.0%,  0.0%] |   0.8% |
| `r13_s3_tempo` | **100.0%** [100.0%, 100.0%] |  50.0% |
