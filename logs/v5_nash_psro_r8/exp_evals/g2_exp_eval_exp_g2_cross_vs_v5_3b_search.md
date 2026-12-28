# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-25T20:51:42Z` | **Elapsed:** `9.3s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `latest` (`oracle_ptr`, upd=650, tag=`exp_g2_cross`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `v5_3b_search` (`oracle_ptr`, upd=765, tag=`phase3b_v5_mw_search_fork25`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `latest` | `v5_3b_search` |
| :--- | :---: | :---: |
| `latest` | — | **36.0%** [31.4-40.8] |
| `v5_3b_search` | **64.0%** [59.2-68.5] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`52.50%`, P1 WR=`47.50%`, skew=`+5.00pp` (`z=+1.00`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `latest` | **  0.0%** [ 0.0%,  0.0%] |  36.0% |
| `v5_3b_search` | **100.0%** [100.0%, 100.0%] |  50.0% |
