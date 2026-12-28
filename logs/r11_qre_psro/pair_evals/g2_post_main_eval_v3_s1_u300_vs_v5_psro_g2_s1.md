# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-26T10:40:44Z` | **Elapsed:** `8.7s`
- **Sim Provenance:** `sim_hash=1978f5d76379096d...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_OBS_DIM=1102` | `V5_NUM_TYPES=52`
- **Eval Config:** `games=400` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `v3_s1_u300` (`oracle_ptr`, upd=300, tag=`v5_macro_farm_v3_s1`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Checkpoint: `latest` (`oracle_ptr`, upd=1000, tag=`v5_psro_g2_s1`, obs=1102)

_Bot suite skipped (`--skip-bots`)._

## Mirror-Balanced H2H Payoff Matrix (`N=400` games/pair, row vs col)

| Row \ Col | `v3_s1_u300` | `latest` |
| :--- | :---: | :---: |
| `v3_s1_u300` | — | **25.6%** [21.6-30.1] |
| `latest` | **74.4%** [69.9-78.4] | — |

- **Aggregate Seat Skew (P0 vs P1):** P0 WR=`48.88%`, P1 WR=`51.12%`, skew=`-2.25pp` (`z=-0.45`, N=`400`)

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000` [+0.0000, +0.0000], `max_expl=0.000000`)

| Strategy | Nash Weight% [95% Boot CI] | Expected WR% vs Nash |
| :--- | :---: | ---: |
| `v3_s1_u300` | **  0.0%** [ 0.0%,  0.0%] |  25.6% |
| `latest` | **100.0%** [100.0%, 100.0%] |  50.0% |
