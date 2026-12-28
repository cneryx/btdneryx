# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-26T14:49:17Z` | **Elapsed:** `8.1s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `r11_v5_psro_g2_s2` (`oracle_ptr`, upd=1000, tag=`v5_psro_g2_s2`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `latest` (`oracle_ptr`, upd=1000, tag=`v5_psro_g1_s2`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `r11_v5_psro_g2_s2` | `latest` |
| :--- | :---: | :---: |
| `r11_v5_psro_g2_s2` | — | **38.4%** [33.7-43.2] |
| `latest` | **61.6%** [56.8-66.3] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`48.62%`, P1 WR=`51.38%`, skew=`-2.75pp` (`z=-0.55`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `r11_v5_psro_g2_s2` | **  0.0%** [ 0.0%,  0.0%] |  38.4% |
| `latest` | **100.0%** [100.0%, 100.0%] |  50.0% |
