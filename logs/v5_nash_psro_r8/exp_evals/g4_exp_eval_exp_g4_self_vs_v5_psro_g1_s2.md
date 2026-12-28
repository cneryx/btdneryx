# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-26T00:16:15Z` | **Elapsed:** `9.2s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `exp_g4_self/latest:zero` (`oracle_ptr`, upd=650, tag=`exp_g4_self`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `v5_psro_g1_s2/latest:zero` (`oracle_ptr`, upd=1000, tag=`v5_psro_g1_s2`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `exp_g4_self/latest:zero` | `v5_psro_g1_s2/latest:zero` |
| :--- | :---: | :---: |
| `exp_g4_self/latest:zero` | — | **73.1%** [68.6-77.2] |
| `v5_psro_g1_s2/latest:zero` | **26.9%** [22.8-31.4] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`46.88%`, P1 WR=`53.12%`, skew=`-6.25pp` (`z=-1.25`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `exp_g4_self/latest:zero` | **100.0%** [100.0%, 100.0%] |  50.0% |
| `v5_psro_g1_s2/latest:zero` | **  0.0%** [ 0.0%,  0.0%] |  26.9% |
