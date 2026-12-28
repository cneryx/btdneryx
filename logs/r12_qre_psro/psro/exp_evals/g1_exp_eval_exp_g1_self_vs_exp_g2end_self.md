# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-26T15:07:20Z` | **Elapsed:** `12.9s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `latest` (`oracle_ptr`, upd=650, tag=`exp_g1_self`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `exp_g2end_self` (`oracle_ptr`, upd=650, tag=`exp_g2end_self`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `latest` | `exp_g2end_self` |
| :--- | :---: | :---: |
| `latest` | — | **36.1%** [31.6-40.9] |
| `exp_g2end_self` | **63.9%** [59.1-68.4] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`44.88%`, P1 WR=`55.12%`, skew=`-10.25pp` (`z=-2.05`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `latest` | **  0.0%** [ 0.0%,  0.0%] |  36.1% |
| `exp_g2end_self` | **100.0%** [100.0%, 100.0%] |  50.0% |
