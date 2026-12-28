# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-26T19:32:00Z` | **Elapsed:** `8.6s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `exp_r13_self` (`oracle_ptr`, upd=650, tag=`exp_r13_self`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `exp_r12_self` (`oracle_ptr`, upd=650, tag=`exp_g1_self`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `exp_r13_self` | `exp_r12_self` |
| :--- | :---: | :---: |
| `exp_r13_self` | — | **71.5%** [66.9-75.7] |
| `exp_r12_self` | **28.5%** [24.3-33.1] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`51.75%`, P1 WR=`48.25%`, skew=`+3.50pp` (`z=+0.70`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `exp_r13_self` | **100.0%** [100.0%, 100.0%] |  50.0% |
| `exp_r12_self` | **  0.0%** [ 0.0%,  0.0%] |  28.5% |
