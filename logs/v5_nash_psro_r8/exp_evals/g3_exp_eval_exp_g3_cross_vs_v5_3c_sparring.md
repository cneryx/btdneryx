# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-25T23:05:21Z` | **Elapsed:** `11.8s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `latest` (`oracle_ptr`, upd=650, tag=`exp_g3_cross`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `v5_3c_sparring` (`oracle_ptr`, upd=463, tag=`phase3c_v5_3c_sparring`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `latest` | `v5_3c_sparring` |
| :--- | :---: | :---: |
| `latest` | — | **39.4%** [34.7-44.2] |
| `v5_3c_sparring` | **60.6%** [55.8-65.3] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`49.62%`, P1 WR=`50.38%`, skew=`-0.75pp` (`z=-0.15`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `latest` | **  0.0%** [ 0.0%,  0.0%] |  39.4% |
| `v5_3c_sparring` | **100.0%** [100.0%, 100.0%] |  50.0% |
