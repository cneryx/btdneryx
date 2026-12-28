# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-26T14:46:34Z` | **Elapsed:** `9.2s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `exp_r11_g1_cross` (`oracle_ptr`, upd=650, tag=`exp_g1_cross`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `latest` (`oracle_ptr`, upd=1000, tag=`v5_psro_g1_s2`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `exp_r11_g1_cross` | `latest` |
| :--- | :---: | :---: |
| `exp_r11_g1_cross` | — | **1.5%** [0.7-3.2] |
| `latest` | **98.5%** [96.8-99.3] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`51.00%`, P1 WR=`49.00%`, skew=`+2.00pp` (`z=+0.40`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `exp_r11_g1_cross` | **  0.0%** [ 0.0%,  0.0%] |   1.5% |
| `latest` | **100.0%** [100.0%, 100.0%] |  50.0% |
