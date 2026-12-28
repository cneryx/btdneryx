# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-26T19:10:19Z` | **Elapsed:** `11.1s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `exp_g2end_cross` (`oracle_ptr`, upd=650, tag=`exp_g2end_cross`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `r13_s1_gen` (`oracle_ptr`, upd=1000, tag=`r13_s1_gen`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `exp_g2end_cross` | `r13_s1_gen` |
| :--- | :---: | :---: |
| `exp_g2end_cross` | — | **3.0%** [1.7-5.2] |
| `r13_s1_gen` | **97.0%** [94.8-98.3] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`50.00%`, P1 WR=`50.00%`, skew=`+0.00pp` (`z=+0.00`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `exp_g2end_cross` | **  0.0%** [ 0.0%,  0.0%] |   3.0% |
| `r13_s1_gen` | **100.0%** [100.0%, 100.0%] |  50.0% |
