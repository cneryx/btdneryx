# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-26T01:05:21Z` | **Elapsed:** `9.2s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `v5_multiwait` (`oracle_ptr`, upd=354, tag=`phase3a_v5_multiwait`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `v5_randlock_anchor` (`oracle_ptr`, upd=1000, tag=`v5_randlock_anchor`, obs=1103)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `v5_multiwait` | `v5_randlock_anchor` |
| :--- | :---: | :---: |
| `v5_multiwait` | — | **15.0%** [11.8-18.8] |
| `v5_randlock_anchor` | **85.0%** [81.2-88.2] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`49.00%`, P1 WR=`51.00%`, skew=`-2.00pp` (`z=-0.40`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `v5_multiwait` | **  0.0%** [ 0.0%,  0.0%] |  15.0% |
| `v5_randlock_anchor` | **100.0%** [100.0%, 100.0%] |  50.0% |
