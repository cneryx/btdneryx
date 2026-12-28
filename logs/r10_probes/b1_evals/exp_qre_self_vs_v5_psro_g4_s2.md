# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-26T02:58:17Z` | **Elapsed:** `9.5s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `latest` (`oracle_ptr`, upd=650, tag=`exp_qre_self`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `v5_psro_g4_s2` (`oracle_ptr`, upd=1000, tag=`v5_psro_g4_s2`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `latest` | `v5_psro_g4_s2` |
| :--- | :---: | :---: |
| `latest` | — | **78.4%** [74.1-82.1] |
| `v5_psro_g4_s2` | **21.6%** [17.9-25.9] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`51.88%`, P1 WR=`48.12%`, skew=`+3.75pp` (`z=+0.75`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `latest` | **100.0%** [100.0%, 100.0%] |  50.0% |
| `v5_psro_g4_s2` | **  0.0%** [ 0.0%,  0.0%] |  21.6% |
