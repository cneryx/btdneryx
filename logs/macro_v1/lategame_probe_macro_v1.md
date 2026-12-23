# Gate 4 — Late-Game R20–R32 Survival & Micro Stress Probe

- **Archive:** `data/fork_archives/offside_dfa_brf_r14_35_v4.btdbarch` (`R20–R30`, `200` unique states -> `400` mirror-balanced games/pair, avg start `R24.97`)
- **sim_hash:** `c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228`
- **Elapsed:** `42.6s`

## Mirror-Balanced R20–R30 H2H Win Rate & Survival Round

| Matchup (A vs B) | A WR% [95% CI] | P0 / P1 WR% | W-D-L | Avg End R (Med / Max) | R25+% | R28+% | R30+% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **v4_macro_v1 vs v4_champ_v3** | **63.0%** [58.2%, 67.6%] | 61.0% / 65.0% | 252-0-148 | R25.66 (R25 / R32) | 64.8% | 38.5% | 19.0% |
| **v4_macro_v1 vs exploiter_vs_v3** | **80.0%** [75.8%, 83.6%] | 80.0% / 80.0% | 320-0-80 | R25.31 (R25 / R32) | 64.8% | 34.2% | 13.8% |
| **v4_champ_v3 vs exploiter_vs_v3** | **56.0%** [51.1%, 60.8%] | 56.5% / 55.5% | 224-0-176 | R26.40 (R26 / R45) | 64.5% | 37.5% | 21.2% |

## Late-Game Ability & Tower Micro Telemetry (Per-Game Averages)

| Matchup | Side | GZ Act (%/g) | SMFC Act (%/g) | Max GZ (%/g) | Max SMFC (%/g) | Max BRF (%/g) | SellAce | SellFarm | MOAB+ Sends |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v4_macro_v1 vs v4_champ_v3 | `v4_macro_v1` | 0.02 (2%) | 1.85 (82%) | 0.33 (33%) | 2.18 (93%) | 0.07 (7%) | 1.25 | 3.39 | 11.38 |
| v4_macro_v1 vs v4_champ_v3 | `v4_champ_v3` | 0.05 (5%) | 0.37 (32%) | 0.33 (33%) | 0.84 (72%) | 0.07 (7%) | 6.08 | 3.66 | 3.54 |
| v4_macro_v1 vs exploiter_vs_v3 | `v4_macro_v1` | 0.02 (2%) | 1.37 (82%) | 0.33 (33%) | 2.08 (93%) | 0.07 (7%) | 1.09 | 3.25 | 10.04 |
| v4_macro_v1 vs exploiter_vs_v3 | `exploiter_vs_v3` | 0.09 (9%) | 0.30 (29%) | 0.35 (35%) | 0.84 (72%) | 0.07 (7%) | 1.44 | 3.27 | 3.09 |
| v4_champ_v3 vs exploiter_vs_v3 | `v4_champ_v3` | 0.06 (6%) | 0.56 (34%) | 0.33 (33%) | 0.84 (72%) | 0.07 (7%) | 9.28 | 4.49 | 6.28 |
| v4_champ_v3 vs exploiter_vs_v3 | `exploiter_vs_v3` | 0.08 (8%) | 0.57 (37%) | 0.34 (34%) | 0.84 (72%) | 0.07 (7%) | 12.48 | 3.67 | 5.28 |
