# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-25T07:50:27Z` | **Elapsed:** `12.1s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `v5_3b_search` (`oracle_ptr`, upd=765, tag=`phase3b_v5_mw_search_fork25`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `v5_3c_sparring` (`oracle_ptr`, upd=463, tag=`phase3c_v5_3c_sparring`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `v5_3b_search` | `v5_3c_sparring` |
| :--- | :---: | :---: |
| `v5_3b_search` | — | **33.0%** [28.6-37.8] |
| `v5_3c_sparring` | **67.0%** [62.2-71.4] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`51.50%`, P1 WR=`48.50%`, skew=`+3.00pp` (`z=+0.60`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `v5_3b_search` | **  0.0%** [ 0.0%,  0.0%] |  33.0% |
| `v5_3c_sparring` | **100.0%** [100.0%, 100.0%] |  50.0% |
