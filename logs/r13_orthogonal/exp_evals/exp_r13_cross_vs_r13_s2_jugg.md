# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-26T19:53:24Z` | **Elapsed:** `12.1s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `exp_r13_cross` (`oracle_ptr`, upd=650, tag=`exp_r13_cross`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `r13_s2_jugg` (`oracle_ptr`, upd=1000, tag=`r13_s2_jugg`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `exp_r13_cross` | `r13_s2_jugg` |
| :--- | :---: | :---: |
| `exp_r13_cross` | — | **99.9%** [98.8-100.0] |
| `r13_s2_jugg` | **0.1%** [0.0-1.2] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`50.12%`, P1 WR=`49.88%`, skew=`+0.25pp` (`z=+0.05`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `exp_r13_cross` | **100.0%** [100.0%, 100.0%] |  50.0% |
| `r13_s2_jugg` | **  0.0%** [ 0.0%,  0.0%] |   0.1% |
