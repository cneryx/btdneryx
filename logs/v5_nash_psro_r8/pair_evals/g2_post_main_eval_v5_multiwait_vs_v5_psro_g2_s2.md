# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-25T19:18:40Z` | **Elapsed:** `9.6s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `v5_multiwait` (`oracle_ptr`, upd=354, tag=`phase3a_v5_multiwait`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `latest` (`oracle_ptr`, upd=1000, tag=`v5_psro_g2_s2`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `v5_multiwait` | `latest` |
| :--- | :---: | :---: |
| `v5_multiwait` | — | **5.1%** [3.4-7.7] |
| `latest` | **94.9%** [92.3-96.6] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`50.62%`, P1 WR=`49.38%`, skew=`+1.25pp` (`z=+0.25`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `v5_multiwait` | **  0.0%** [ 0.0%,  0.0%] |   5.1% |
| `latest` | **100.0%** [100.0%, 100.0%] |  50.0% |
