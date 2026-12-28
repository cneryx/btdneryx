# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-26T19:52:28Z` | **Elapsed:** `11.9s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `exp_r13_cross` (`oracle_ptr`, upd=650, tag=`exp_r13_cross`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `exp_g2end_cross` (`oracle_ptr`, upd=650, tag=`exp_g2end_cross`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `exp_r13_cross` | `exp_g2end_cross` |
| :--- | :---: | :---: |
| `exp_r13_cross` | — | **97.1%** [95.0-98.4] |
| `exp_g2end_cross` | **2.9%** [1.6-5.0] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`51.12%`, P1 WR=`48.88%`, skew=`+2.25pp` (`z=+0.45`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `exp_r13_cross` | **100.0%** [100.0%, 100.0%] |  50.0% |
| `exp_g2end_cross` | **  0.0%** [ 0.0%,  0.0%] |   2.9% |
