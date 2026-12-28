# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-25T13:32:51Z` | **Elapsed:** `10.4s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `latest` (`oracle_ptr`, upd=650, tag=`exp_g1_self`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `v5_3b_search` (`oracle_ptr`, upd=765, tag=`phase3b_v5_mw_search_fork25`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `latest` | `v5_3b_search` |
| :--- | :---: | :---: |
| `latest` | — | **89.6%** [86.2-92.2] |
| `v5_3b_search` | **10.4%** [7.8-13.8] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`48.88%`, P1 WR=`51.12%`, skew=`-2.25pp` (`z=-0.45`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `latest` | **100.0%** [100.0%, 100.0%] |  50.0% |
| `v5_3b_search` | **  0.0%** [ 0.0%,  0.0%] |  10.4% |
