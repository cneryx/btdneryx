# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-26T02:57:54Z` | **Elapsed:** `9.5s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `latest` (`oracle_ptr`, upd=650, tag=`exp_qre_self`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `exp_g4_self` (`oracle_ptr`, upd=650, tag=`exp_g4_self`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `latest` | `exp_g4_self` |
| :--- | :---: | :---: |
| `latest` | — | **76.2%** [71.8-80.2] |
| `exp_g4_self` | **23.8%** [19.8-28.2] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`53.75%`, P1 WR=`46.25%`, skew=`+7.50pp` (`z=+1.50`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `latest` | **100.0%** [100.0%, 100.0%] |  50.0% |
| `exp_g4_self` | **  0.0%** [ 0.0%,  0.0%] |  23.8% |
