# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-26T07:54:21Z` | **Elapsed:** `9.4s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `v5_psro_g4_s1` (`oracle_ptr`, upd=1000, tag=`v5_psro_g4_s1`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `v5_randlock_anchor` (`oracle_ptr`, upd=1000, tag=`v5_randlock_anchor`, obs=1103)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `v5_psro_g4_s1` | `v5_randlock_anchor` |
| :--- | :---: | :---: |
| `v5_psro_g4_s1` | — | **74.5%** [70.0-78.5] |
| `v5_randlock_anchor` | **25.5%** [21.5-30.0] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`47.75%`, P1 WR=`52.25%`, skew=`-4.50pp` (`z=-0.90`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `v5_psro_g4_s1` | **100.0%** [100.0%, 100.0%] |  50.0% |
| `v5_randlock_anchor` | **  0.0%** [ 0.0%,  0.0%] |  25.5% |
