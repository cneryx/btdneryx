# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-26T13:31:47Z` | **Elapsed:** `8.3s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `latest` (`oracle_ptr`, upd=650, tag=`exp_g2end_self`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `v5_psro_g2_s2` (`oracle_ptr`, upd=1000, tag=`v5_psro_g2_s2`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `latest` | `v5_psro_g2_s2` |
| :--- | :---: | :---: |
| `latest` | — | **39.2%** [34.6-44.1] |
| `v5_psro_g2_s2` | **60.8%** [55.9-65.4] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`45.25%`, P1 WR=`54.75%`, skew=`-9.50pp` (`z=-1.90`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `latest` | **  0.0%** [ 0.0%,  0.0%] |  39.2% |
| `v5_psro_g2_s2` | **100.0%** [100.0%, 100.0%] |  50.0% |
