# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-26T01:07:33Z` | **Elapsed:** `9.4s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `exp_g4_self` (`oracle_ptr`, upd=650, tag=`exp_g4_self`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `v5_randlock_anchor` (`oracle_ptr`, upd=1000, tag=`v5_randlock_anchor`, obs=1103)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `exp_g4_self` | `v5_randlock_anchor` |
| :--- | :---: | :---: |
| `exp_g4_self` | — | **75.2%** [70.8-79.2] |
| `v5_randlock_anchor` | **24.8%** [20.8-29.2] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`46.75%`, P1 WR=`53.25%`, skew=`-6.50pp` (`z=-1.30`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `exp_g4_self` | **100.0%** [100.0%, 100.0%] |  50.0% |
| `v5_randlock_anchor` | **  0.0%** [ 0.0%,  0.0%] |  24.8% |
