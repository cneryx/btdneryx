# V5 Semi-MDP Policy Evaluation Scoreboard

- **Timestamp (UTC):** `2026-12-23T06:21:41Z` | **Elapsed:** `110.1s`
- **Sim Provenance:** `sim_hash=1937a91b22b8c539...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.2-sandbox-calibrated` | `V5_OBS_DIM=1030` | `V5_NUM_TYPES=51`
- **Eval Config:** `games=200` | `frame_skip=6` | `max_ticks=20000` | `greedy=False` | `sim2real=True` | `maps=data/maps/offside.toml`

## Checkpoint: `base_oracle/latest:uncond` (`oracle_ptr`, upd=240, tag=`base_oracle`, obs=1030)

| Opponent | N | WR% [95% Wilson CI] | Avg R | R18+% | R25+% | Farm% | MaxF | W(1/4/12)% | Res | Tgt | AceM | Dart/Ace | Sends | Boosts |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |
| ProFarm | 200 | **  0.0%** [ 0.0%,  1.9%] | 11.7 | 0.0% | 0.0% | 0.0% | 0.00 | 13/11/8 | 23.4 | 59.5 | 42.1 | 7.1/3.9 | 48.0 | 2.18 |
| Grandmaster | 200 | **  0.0%** [ 0.0%,  1.9%] | 11.0 | 0.0% | 0.0% | 11.0% | 0.12 | 10/6/9 | 25.0 | 48.7 | 71.7 | 10.6/5.8 | 37.2 | 2.12 |
| GreedyBot | 200 | **  0.0%** [ 0.0%,  1.9%] | 11.2 | 0.0% | 0.0% | 5.5% | 0.06 | 11/6/8 | 29.2 | 53.3 | 72.1 | 10.9/5.6 | 42.4 | 2.28 |
| **ALL (Macro 0.0%)** | 600 | **  0.0%** [ 0.0%,  0.6%] | 11.3 | 0.0% | 0.0% | 5.5% | 0.06 | 12/8/8 | 25.9 | 53.8 | 61.9 | 9.5/5.1 | 42.5 | 2.19 |

## Checkpoint: `latest:farm` (`oracle_ptr`, upd=360, tag=`farm_exploiter`, obs=1030)

| Opponent | N | WR% [95% Wilson CI] | Avg R | R18+% | R25+% | Farm% | MaxF | W(1/4/12)% | Res | Tgt | AceM | Dart/Ace | Sends | Boosts |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |
| ProFarm | 200 | **  1.5%** [ 0.5%,  4.3%] | 12.9 | 0.0% | 0.0% | 0.0% | 0.00 | 26/12/6 | 29.4 | 74.8 | 30.1 | 6.2/5.2 | 44.9 | 3.52 |
| Grandmaster | 200 | ** 32.0%** [25.9%, 38.8%] | 12.4 | 0.5% | 0.0% | 0.5% | 0.01 | 26/11/7 | 24.2 | 73.2 | 31.2 | 7.5/5.1 | 33.0 | 3.15 |
| GreedyBot | 200 | **  0.0%** [ 0.0%,  1.9%] | 12.5 | 0.5% | 0.0% | 4.5% | 0.04 | 18/12/8 | 26.4 | 70.7 | 40.4 | 8.3/6.1 | 35.4 | 3.02 |
| **ALL (Macro 11.2%)** | 600 | ** 11.2%** [ 8.9%, 13.9%] | 12.6 | 0.3% | 0.0% | 1.7% | 0.02 | 23/12/7 | 26.7 | 72.9 | 33.9 | 7.3/5.5 | 37.8 | 3.23 |

## Checkpoint: `latest:rush` (`oracle_ptr`, upd=360, tag=`rush_exploiter`, obs=1030)

| Opponent | N | WR% [95% Wilson CI] | Avg R | R18+% | R25+% | Farm% | MaxF | W(1/4/12)% | Res | Tgt | AceM | Dart/Ace | Sends | Boosts |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |
| ProFarm | 200 | **  0.0%** [ 0.0%,  1.9%] | 11.3 | 0.0% | 0.0% | 39.5% | 0.45 | 10/12/11 | 28.8 | 29.7 | 33.1 | 10.7/3.9 | 35.2 | 2.74 |
| Grandmaster | 200 | **  0.0%** [ 0.0%,  1.9%] | 10.3 | 0.0% | 0.0% | 97.0% | 1.12 | 8/5/9 | 29.9 | 51.5 | 20.8 | 25.0/1.6 | 35.9 | 5.14 |
| GreedyBot | 200 | **  0.0%** [ 0.0%,  1.9%] | 10.3 | 0.5% | 0.0% | 97.0% | 1.10 | 8/4/8 | 31.5 | 55.2 | 17.1 | 26.4/1.4 | 37.5 | 5.51 |
| **ALL (Macro 0.0%)** | 600 | **  0.0%** [ 0.0%,  0.6%] | 10.6 | 0.2% | 0.0% | 77.8% | 0.89 | 9/7/9 | 30.1 | 45.4 | 23.7 | 20.7/2.3 | 36.2 | 4.46 |

## Checkpoint: `main_distilled/latest:uncond` (`oracle_ptr`, upd=360, tag=`main_distilled`, obs=1030)

| Opponent | N | WR% [95% Wilson CI] | Avg R | R18+% | R25+% | Farm% | MaxF | W(1/4/12)% | Res | Tgt | AceM | Dart/Ace | Sends | Boosts |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: |
| ProFarm | 200 | **  0.0%** [ 0.0%,  1.9%] | 11.8 | 0.0% | 0.0% | 0.0% | 0.00 | 14/11/8 | 24.4 | 59.1 | 42.6 | 7.5/4.0 | 46.5 | 2.32 |
| Grandmaster | 200 | **  0.0%** [ 0.0%,  1.9%] | 11.1 | 0.0% | 0.0% | 15.5% | 0.17 | 11/6/9 | 25.4 | 49.3 | 70.1 | 10.7/5.8 | 36.6 | 2.24 |
| GreedyBot | 200 | **  0.0%** [ 0.0%,  1.9%] | 11.1 | 0.0% | 0.0% | 19.5% | 0.20 | 10/6/8 | 27.2 | 53.3 | 73.6 | 11.3/5.7 | 41.4 | 2.33 |
| **ALL (Macro 0.0%)** | 600 | **  0.0%** [ 0.0%,  0.6%] | 11.3 | 0.0% | 0.0% | 11.7% | 0.12 | 11/8/8 | 25.7 | 53.9 | 62.1 | 9.9/5.1 | 41.5 | 2.29 |

## Multi-Checkpoint Comparison (WR% [95% Wilson CI])

| Checkpoint (`arch`, upd) | Pooled WR% | ProFarm | Grandmaster | GreedyBot |
| :--- | :---: | :---: | :---: | :---: |
| `base_oracle/latest:uncond` (`oracle_ptr`, 240) | **0.0%** [0.0-0.6] | 0.0% [0.0-1.9] | 0.0% [0.0-1.9] | 0.0% [0.0-1.9] |
| `latest:farm` (`oracle_ptr`, 360) | **11.2%** [8.9-13.9] | 1.5% [0.5-4.3] | 32.0% [25.9-38.8] | 0.0% [0.0-1.9] |
| `latest:rush` (`oracle_ptr`, 360) | **0.0%** [0.0-0.6] | 0.0% [0.0-1.9] | 0.0% [0.0-1.9] | 0.0% [0.0-1.9] |
| `main_distilled/latest:uncond` (`oracle_ptr`, 360) | **0.0%** [0.0-0.6] | 0.0% [0.0-1.9] | 0.0% [0.0-1.9] | 0.0% [0.0-1.9] |

## Mirror-Balanced H2H Payoff Matrix (`N=200` games/pair, row vs col)

| Row \ Col | `base_oracle/latest:uncond` | `latest:farm` | `latest:rush` | `main_distilled/latest:uncond` |
| :--- | :---: | :---: | :---: | :---: |
| `base_oracle/latest:uncond` | — | **10.0%** [6.6-14.9] | **5.0%** [2.7-9.0] | **44.0%** [37.3-50.9] |
| `latest:farm` | **90.0%** [85.1-93.4] | — | **45.0%** [38.3-51.9] | **88.0%** [82.8-91.8] |
| `latest:rush` | **95.0%** [91.0-97.3] | **55.0%** [48.1-61.7] | — | **88.0%** [82.8-91.8] |
| `main_distilled/latest:uncond` | **56.0%** [49.1-62.7] | **12.0%** [8.2-17.2] | **12.0%** [8.2-17.2] | — |

### Exact Zero-Sum Maximin Nash Equilibrium (`solver=simplex_lp`, `game_val=+0.0000`, `max_expl=0.000000`)

| Strategy | Nash Weight% | Expected WR% vs Nash |
| :--- | ---: | ---: |
| `base_oracle/latest:uncond` | **  0.0%** |   5.0% |
| `latest:farm` | **  0.0%** |  45.0% |
| `latest:rush` | **100.0%** |  50.0% |
| `main_distilled/latest:uncond` | **  0.0%** |  12.0% |
