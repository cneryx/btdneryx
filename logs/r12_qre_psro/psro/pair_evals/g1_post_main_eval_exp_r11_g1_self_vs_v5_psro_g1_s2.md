# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-26T14:46:58Z` | **Elapsed:** `9.3s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `exp_r11_g1_self` (`oracle_ptr`, upd=650, tag=`exp_g1_self`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `latest` (`oracle_ptr`, upd=1000, tag=`v5_psro_g1_s2`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `exp_r11_g1_self` | `latest` |
| :--- | :---: | :---: |
| `exp_r11_g1_self` | — | **9.5%** [7.0-12.8] |
| `latest` | **90.5%** [87.2-93.0] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`50.00%`, P1 WR=`50.00%`, skew=`+0.00pp` (`z=+0.00`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `exp_r11_g1_self` | **  0.0%** [ 0.0%,  0.0%] |   9.5% |
| `latest` | **100.0%** [100.0%, 100.0%] |  50.0% |
