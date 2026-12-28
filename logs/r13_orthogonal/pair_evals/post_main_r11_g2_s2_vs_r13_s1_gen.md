# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-26T19:07:25Z` | **Elapsed:** `7.9s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `r11_g2_s2` (`oracle_ptr`, upd=1000, tag=`v5_psro_g2_s2`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `r13_s1_gen` (`oracle_ptr`, upd=1000, tag=`r13_s1_gen`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `r11_g2_s2` | `r13_s1_gen` |
| :--- | :---: | :---: |
| `r11_g2_s2` | — | **13.4%** [10.4-17.1] |
| `r13_s1_gen` | **86.6%** [82.9-89.6] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`50.12%`, P1 WR=`49.88%`, skew=`+0.25pp` (`z=+0.05`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `r11_g2_s2` | **  0.0%** [ 0.0%,  0.0%] |  13.4% |
| `r13_s1_gen` | **100.0%** [100.0%, 100.0%] |  50.0% |
