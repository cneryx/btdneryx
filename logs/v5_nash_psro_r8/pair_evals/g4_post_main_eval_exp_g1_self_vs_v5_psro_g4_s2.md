# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-25T23:56:56Z` | **Elapsed:** `9.3s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `exp_g1_self/latest:zero` (`oracle_ptr`, upd=650, tag=`exp_g1_self`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `v5_psro_g4_s2/latest:zero` (`oracle_ptr`, upd=1000, tag=`v5_psro_g4_s2`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `exp_g1_self/latest:zero` | `v5_psro_g4_s2/latest:zero` |
| :--- | :---: | :---: |
| `exp_g1_self/latest:zero` | — | **21.9%** [18.1-26.2] |
| `v5_psro_g4_s2/latest:zero` | **78.1%** [73.8-81.9] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`47.88%`, P1 WR=`52.12%`, skew=`-4.25pp` (`z=-0.85`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `exp_g1_self/latest:zero` | **  0.0%** [ 0.0%,  0.0%] |  21.9% |
| `v5_psro_g4_s2/latest:zero` | **100.0%** [100.0%, 100.0%] |  50.0% |
