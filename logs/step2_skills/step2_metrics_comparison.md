# Step 2 — 5-Metric Honest Progress Comparison (`v4_macro_v1` vs `v4_skill_bc` vs `v4_skill_cf`)

- **Timestamp (UTC):** `2026-12-24T00:05:48Z`
- **sim_hash:** `c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228`
- **Games per matchup:** `N = 400` (mirror-balanced for H2H & Late-Game R20–R30)
- **sim2real:** `True` | **Frame skip:** `6` | **Elapsed:** `655.7s`

## Metric 1: H2H vs `v4_macro_v1`, `exploiter_vs_macro_v1`, `v4_champ_v3`, and `DFA Ref` (N=400 Mirror)

| Checkpoint | vs `v4_macro_v1` | vs `exploiter_vs_macro_v1` | vs `v4_champ_v3` | vs `DFA Ref` | Mean H2H |
| :--- | :---: | :---: | :---: | :---: | ---: |
| `v4_macro_v1` | **49.9%** [45.0,54.8] (Δ+3.2) | **2.8%** [1.5,4.9] (Δ+0.5) | **85.6%** [81.8,88.7] (Δ-1.2) | **15.5%** [12.3,19.4] (Δ+0.0) | **38.4%** |
| `v4_skill_bc` | **4.0%** [2.5,6.4] (Δ+0.0) | **2.5%** [1.4,4.5] (Δ+1.0) | **4.4%** [2.8,6.8] (Δ+2.8) | **1.2%** [0.5,2.9] (Δ+0.5) | **3.0%** |
| `v4_skill_cf` | **3.2%** [1.9,5.5] (Δ+0.5) | **1.5%** [0.7,3.2] (Δ+0.0) | **6.9%** [4.8,9.8] (Δ-3.8) | **1.8%** [0.8,3.6] (Δ+2.5) | **3.3%** |

## Metric 2: `R25+` Rate vs Strong Defensive Opponents (Target `> 30%`)

| Checkpoint | vs `Grandmaster` (WR% / AvgR / R25+%) | vs `DFA Ref` (AvgR / R25+%) | vs `v4_macro_v1` (AvgR / R25+%) | Mean Def `R25+%` |
| :--- | :---: | :---: | :---: | ---: |
| `v4_macro_v1` | 97.5% / R18.3 / **0.0%** | R19.9 / **0.0%** | R17.8 / **0.0%** | **0.0%** |
| `v4_skill_bc` | 12.0% / R20.9 / **11.8%** | R22.2 / **7.5%** | R17.3 / **0.0%** | **6.4%** |
| `v4_skill_cf` | 13.5% / R21.0 / **12.8%** | R22.1 / **6.8%** | R17.0 / **0.0%** | **6.5%** |

## Metric 3: Upgraded Farming & Ability Micro Telemetry (Per Game, Mean Across All 5 Full-Game Matchups)

| Checkpoint | `UpgFarmP1` | `Max 2-0+` | `Max 3-0+` | `Max 4-0+` | `Max 4-2 BRF` | `ActSMFC` | `ActGZ` | `GM UpgFarmP1` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v4_macro_v1` | **0.01** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.03 |
| `v4_skill_bc` | **8.37** | 2.81 | 0.49 | 0.00 | 0.00 | 1.23 | 0.02 | 10.19 |
| `v4_skill_cf` | **8.98** | 2.68 | 0.49 | 0.00 | 0.00 | 1.24 | 0.02 | 11.31 |

## Metric 4: Placement Quality vs Simulated Oracle (Oracle Percentile `0–100%`, Mean / Med-of-Matchups)

| Checkpoint | Dart (`dart_trip`) | Jugg (`dart_jugg`) | Ace (`ace_ods`) | Farm (`farm_pack`) |
| :--- | :---: | :---: | :---: | :---: |
| `v4_macro_v1` | **38.0%** / 41.0% (n=11368) | **66.6%** / 72.3% (n=4178) | **65.6%** / 72.9% (n=5821) | **84.7%** / 86.3% (n=17758) |
| `v4_skill_bc` | **59.0%** / 62.5% (n=30663) | **72.9%** / 97.7% (n=7797) | **86.3%** / 100.0% (n=4408) | **97.7%** / 99.7% (n=9959) |
| `v4_skill_cf` | **59.8%** / 62.5% (n=27076) | **77.8%** / 97.7% (n=6365) | **74.8%** / 100.0% (n=5406) | **97.6%** / 99.7% (n=11118) |

## Metric 5: Held-Out Late-Game Performance (`R20–R30` Symmetric Fork Archive vs `v4_macro_v1`, N=400, Target `> 60%`)

| Checkpoint | WR% [95% Wilson CI] | W-D-L | P0 / P1 WR% | Avg End R (Med / Max) | R25+% | R30+% | `ActGZ` | `ActSMFC` | `UpgFarmP1` | `4-2 BRF` |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v4_macro_v1` | **48.5%** [43.6%, 53.4%] | 193-2-205 | 52.5% / 44.5% | R25.5 (25 / 32) | 63.5% | 16.0% | 0.02 | 1.98 | 0.00 | 0.00 |
| `v4_skill_bc` | **19.1%** [15.6%, 23.3%] | 76-1-323 | 19.8% / 18.5% | R25.7 (25 / 32) | 65.0% | 16.0% | 0.47 | 2.51 | 0.78 | 0.01 |
| `v4_skill_cf` | **23.8%** [19.8%, 28.2%] | 95-0-305 | 24.0% / 23.5% | R25.9 (26 / 32) | 66.0% | 19.2% | 0.81 | 2.55 | 1.22 | 0.01 |
