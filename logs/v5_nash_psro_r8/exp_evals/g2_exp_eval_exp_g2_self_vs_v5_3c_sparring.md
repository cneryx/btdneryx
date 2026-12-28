# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-25T20:04:49Z` | **Elapsed:** `8.4s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `latest` (`oracle_ptr`, upd=650, tag=`exp_g2_self`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `v5_3c_sparring` (`oracle_ptr`, upd=463, tag=`phase3c_v5_3c_sparring`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `latest` | `v5_3c_sparring` |
| :--- | :---: | :---: |
| `latest` | — | **84.5%** [80.6-87.7] |
| `v5_3c_sparring` | **15.5%** [12.3-19.4] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`50.50%`, P1 WR=`49.50%`, skew=`+1.00pp` (`z=+0.20`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `latest` | **100.0%** [100.0%, 100.0%] |  50.0% |
| `v5_3c_sparring` | **  0.0%** [ 0.0%,  0.0%] |  15.5% |
