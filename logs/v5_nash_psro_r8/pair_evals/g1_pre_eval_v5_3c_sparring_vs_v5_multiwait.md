# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-25T07:50:54Z` | **Elapsed:** `11.3s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `v5_3c_sparring` (`oracle_ptr`, upd=463, tag=`phase3c_v5_3c_sparring`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `v5_multiwait` (`oracle_ptr`, upd=354, tag=`phase3a_v5_multiwait`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `v5_3c_sparring` | `v5_multiwait` |
| :--- | :---: | :---: |
| `v5_3c_sparring` | — | **69.4%** [64.7-73.7] |
| `v5_multiwait` | **30.6%** [26.3-35.3] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`51.62%`, P1 WR=`48.38%`, skew=`+3.25pp` (`z=+0.65`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `v5_3c_sparring` | **100.0%** [100.0%, 100.0%] |  50.0% |
| `v5_multiwait` | **  0.0%** [ 0.0%,  0.0%] |  30.6% |
