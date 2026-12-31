# Continuous Multi-Map Pure-RL League Report — Cycles 4–6

- **Date (UTC):** `2026-12-31`
- **Orchestrator:** [run_multimap_league.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_multimap_league.py)
- **Warm-Start Seed (Cycle 4):** [main_c1_macro_seed.pt](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_multimap_league/main_c1_macro_seed.pt) ([stage1_macro_seed_gate.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/stage1_macro_seed_gate.json))
- **Fork Schedule:** [fork_stages_multimap_brf_gz_ready.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/fork_stages_multimap_brf_gz_ready.json) (`--fork-match-map`, `--fork-burnin 4`, 5-map cash-ready BRF/GZ archive: `prob=0.45` for U1–U350, linearly annealed `0.45 -> 0.0` for U351–U600)
- **State, Logs & Diagnostics:** [progress.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/progress.md) | [state.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/state.json) | [cycle_history.jsonl](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_history.jsonl) | [campaign.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/campaign.log) | [cycle6_post_diagnostics.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle6_post_diagnostics.json)
- **Prior Baseline Report:** [multimap_league_cycles1_3_report.md](file:///C:/Users/Chris/.t3/projects/btdneryx/docs/multimap_league_cycles1_3_report.md)
- **Hardware:** Single NVIDIA RTX 5070 12GB (`torch.bfloat16`, `sim2real=True`) | **Total Wall Time (Cycles 4–6):** `4h 35m 37s`

---

## 1. Executive Summary & Honest Verdict

> **Cycle-6 Single-Policy Exploitability Verdict: `FAIL`** (`effective_worst_attacker_wr = 78.00%` vs `<= 68.0%` graduation bar — **down `-13.00 pp`** from Cycle 3's `91.00%`!)
> - **Known Pool Worst Attacker (Offside, `100g`):** `offside_s14_jugg_defender` = **`78.00%`** (`78-0-22`, paired 95% CI `[70.0, 86.0]`, `seat_skew=-4.00pp`, `AvgR=21.4`). Only **3 / 24** active pool members exceeded `68.0%` on Offside (`offside_s14_jugg_defender` `78.0%`, `exp_league_c2` `72.0%`, `exp_main_c6` `70.0%`), down from `6 / 16` in Cycle 3. Every former S13/S16/S18 Offside anchor collapsed below `50%` (`farm_s18_counter`: `91.0% -> 49.0%`, `farm_s13_flagship`: `88.0% -> 39.0%`, `farm_s16_wB`: `86.0% -> 45.0%`, `farm_s17_wB`: `46.0% -> 26.0%`)!
> - **Fresh 3-Seed Best-Iterate Exploitability Audit (24-map, `200g`):** **`76.75%`** (`s1_main:u300/u400`, `151-5-44`, paired 95% CI `[70.25, 83.01]`, `seat_skew=+2.50pp`, `AvgR=35.3`) — **down `-13.75 pp`** from Cycle 3's `90.50%`! Crucially, **2 of 3 fresh audit seeds now PASS `<= 68.0%`**: `s2_cross` = **`49.50%`** (`-22.50 pp` vs C3's `72.0%`) and `s3_rush` = **`62.50%`** (`-28.00 pp` vs C3's `90.5%`, completely closing Cycle 3's R13 rush vulnerability!). Mean 3-seed best-iterate WR dropped **`-14.25 pp`** (`77.17% -> 62.92%`).
> - **Massive Multi-Map Generalization Breakthrough:** `TRAIN_R14` jumped from `87.88%` (`battle_sands` `60.0%`) -> **`96.75%`** (`1548-0-52`, worst map `inlets` `86.0%`; C4 peaked at **`98.44%`**). Strictly held-out `OOD9` jumped `90.22% -> 95.44%` (`859-0-41`), and `OOD25` jumped `86.88%` (`the_rift` `29.0%`) -> **`94.76%`** (`2369-0-131`, worst map `the_rift` `73.0%`; C4 peaked at **`96.20%`**, worst `80.0%`), with **7 of 25 held-out maps at `100.0%` (`100-0-0`)** and **4 more at `99.0%` (`99-0-1`)**!
> - **Zero PFSP Starvation Confirmed:** Multiplicative Offside-aware PFSP (`--pfsp-offside-track`, `--pfsp-switch-every 1`, floor `0.03`) completely eliminated Cycle 3's `n=0` starvation across all three cycles (`min_n = 724` in C4, `326` in C5, `502` in C6; `min_off_n = 69 / 44 / 44` across all `18 / 21 / 22` opponents).
> - **Critic Sanity Verified (`0.0%` Inverted `x-1` Bias):** `--reset-critic-farm-residuals-init` (C4 only) + `critic_warmup=15` completely eliminated the inverted `+0.0169` stranded `x-1` critic bias: `main_c6.pt` scores **`dV = -0.00128`** (`0-0->0-1`), **`-0.00113`** (`1-0->1-1`), and **`-0.00102`** (`2-0->2-1`) on Offside R7 (**`0.0%` positive** across all 200 states!).
> - **Honest BRF / GZ Finding (Partial Retention in Forks, Full-R1 Bottleneck Still Open):**
>   - In **live late-game forks**, `main_c6` retained real `4-2 BRF` and `GZ` finishing: **`0.1187` net new `4-2 BRF/g`** and **`0.0187` `GZ/g`** at **`53.12%` WR** (`+16.87 pp` over `main_c1`'s `36.25%` / `0.0000` BRF) on Long-4 cash-ready forks vs `DfaRef`, and **`0.022–0.030` net new `4-2 BRF/g`** + **`0.07–0.09` `GZ/g`** at **`65.25%–83.75%` WR** (`+18.25 pp` to `+28.75 pp` over C3) on Offside M5 forks!
>   - However, under 1,800 updates of **zero-KL pure RL**, single-step Mondrian cash-ready `3-0->4-0 BRF` / `0-3->0-4 GZ` initiation probabilities decayed from `main_c1_macro_seed` (`22.59% / 88.59% / 84.67%`) -> `main_c4` (`7.30% / 18.59% / 19.99%`) -> `main_c5` (`3.74% / 0.28% / 0.40%`) -> **`main_c6` (`0.81% / 0.04% / 2.09%`)**, and **full R1 games** (`TRAIN_R14`, `OOD25`, Offside) still build `0.000` `4-2 BRF/g` and `0.000` `GZ/g` (winning instead via `1.0–1.5` `3-0` Republics, `18.8%–28.0%` Aces, and `6.3–15.2` SMFCs). That exact R35+ late-game gap is what `s1_main` (`76.75%`, `AvgR=35.3`) and `exp_main_c6` (`77.92%`, `AvgR=35.0`) exploited.

### Canonical Invariants & Upgraded League Controls Verified
| Invariant | Verified Value | Status |
| :--- | :--- | :---: |
| Training Pool & Zero `OOD25` Leakage | `32` slots, `24` unique maps (`5` Offside slots), **`0` `OOD25` offending slugs** | **PASS** |
| Single Unified Policy Architecture | `main_c4.pt`, `main_c5.pt`, `main_c6.pt`: `oracle_ptr`, `decoupled_v1`, `map_summary_dim=48`, `update=600` | **PASS** |
| 100% Unrestricted Pure RL (Zero Mask / Zero KL Leash) | `forbid_farm=False`, `forbid_subbrf_farm_p2=False`, `kl_anchor_coef=0.0`, `shaping=0.0`, `disable_reserve=True`, `wait1_only=True` | **PASS** |
| Upgraded Rollout Horizon & Critic Calibration | `256 x 512` (`153.6s` horizon), `critic_warmup=15`, `--fork-burnin 4`, `--reset-critic-farm-residuals-init` **C4 only** (preserved on C5 & C6) | **PASS** |
| Multiplicative Offside-Aware PFSP | `--pfsp-offside-track`, `--pfsp-switch-every 1`, floor `0.03`, cap `0.16`, **`0` starved (`n=0`) opponents** in C4/C5/C6 | **PASS** |
| 44× Faster Bit-Exact Multi-Map Eval | `23.6s` (C4, `1,640g`), `22.0s` (C5, `1,640g`), `49.0s` (C6, `4,100g`) vs `1,025.8s` (C1) / `1,115.9s` (C3) | **PASS** |
| Active Pool Cap (`<= 24`) & Automatic Disk Pruning | Active pool `24 / 24` (`8` anchors + `4` snaps + `12` exploiters; evicted `exp_main_c3`, `audit_s2_cross_c3`); pruned `2.38 + 2.50 + 3.47 = 8.35 GB` -> **`22.29 GB` free** on `C:` | **PASS** |

---

## 2. Single-Model Multi-Map Trajectory (`C1 / C3 / Seed -> C4 -> C5 -> C6`)

*Eval sample sizes: C1, Seed, C4, and C5 ran `--ood-games 20` (`640g` `TRAIN_R14`, `360g` `OOD9`, `1,000g` `OOD25`); C3 and C6 ran full `--ood-games 50` (`1,600g` `TRAIN_R14`, `900g` `OOD9`, `2,500g` `OOD25`), all `seat=P0` vs `Grandmaster` + `ProFarm`.*

### 2a. `TRAIN_R14` and Strictly Held-Out `OOD9` / `OOD25` / `OOD_EXT15`

| Checkpoint | `TRAIN_R14` `W-D-L` \| WR% [Wilson 95% CI] | `TRAIN_R14` Worst Map | `OOD9` `W-D-L` \| WR% [Wilson 95% CI] | `OOD25` `W-D-L` \| WR% [Wilson 95% CI] | `OOD25` Worst Map | `OOD_EXT15` WR% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **C1** (`main_c1`) | `603-0-37` \| **94.22%** `[92.1, 95.8]` | `roadblock` `70.0%` | `305-0-55` \| **84.72%** `[80.6, 88.1]` | `906-0-94` \| **90.60%** `[88.6, 92.3]` | `indoor_pools` `17.5%` | **93.67%** (`562-0-38`) |
| **C3** (`main_c3`) | `1406-0-194` \| **87.88%** `[86.2, 89.4]` | `battle_sands` `60.0%` | `812-0-88` \| **90.22%** `[88.1, 92.0]` | `2172-0-328` \| **86.88%** `[85.5, 88.2]` | `the_rift` `29.0%` | **84.27%** (`1264-0-236`) |
| **Seed** (`main_c1_macro_seed`) | `588-1-51` \| **91.95%** `[89.6, 93.8]` | `inlets` `75.0%` | `303-0-57` \| **84.17%** `[80.0, 87.6]` | `877-0-123` \| **87.70%** `[85.5, 89.6]` | — | **90.00%** (`540-0-60`) |
| **C4** (`main_c4`) | `630-0-10` \| **98.44%** `[97.2, 99.2]` | `battle_sands` `92.5%` | `348-0-12` \| **96.67%** `[94.3, 98.1]` | `962-0-38` \| **96.20%** `[94.8, 97.2]` | `the_rift` `80.0%` | **95.67%** (`574-0-26`) |
| **C5** (`main_c5`) | `614-0-26` \| **95.94%** `[94.1, 97.2]` | `dreadbloon` `85.0%` | `341-0-19` \| **94.72%** `[91.9, 96.6]` | `915-0-85` \| **91.50%** `[89.6, 93.1]` | `the_rift` `47.5%` | **89.17%** (`535-0-65`) |
| **C6** (`main_c6`, full) | `1548-0-52` \| **96.75%** `[95.8, 97.5]` | `inlets` `86.0%` | `859-0-41` \| **95.44%** `[93.9, 96.6]` | `2369-0-131` \| **94.76%** `[93.8, 95.6]` | `the_rift` `73.0%` | **94.07%** (`1411-0-89`) |

*Full reports: [cycle_4/eval_multimap.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_4/eval_multimap.md), [cycle_5/eval_multimap.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_5/eval_multimap.md), [cycle_6/eval_multimap.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_6/eval_multimap.md). Cycle-6 `OOD8` = `95.75%` (`766-0-34`), `OOD7` = `95.43%` (`668-0-32`). Seven `OOD25` maps hit `100.0%` (`100-0-0`): `zen_garden`, `hydro_dam`, `mine`, `space_station`, `ice_flow`, `celtic_knot`, `wattle_resorts`.*

### 2b. Key Strictly Held-Out OOD Benchmark Maps (`C1 / C3 -> C4 -> C5 -> C6`)

| Held-Out Map | C1 (`40g`) | C3 (`100g`) | C4 (`40g`) | C5 (`40g`) | C6 (`100g`) | C3 -> C6 Delta |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| **`bloon_circles`** | `36-0-4` \| `90.0%` | `92-0-8` \| `92.0%` | `39-0-1` \| `97.5%` | `40-0-0` \| `100.0%` | `93-0-7` \| **93.0%** `[86.2, 96.6]` (`R=31.1`) | `+1.0 pp` |
| **`battle_park`** | `39-0-1` \| `97.5%` | `96-0-4` \| `96.0%` | `40-0-0` \| `100.0%` | `39-0-1` \| `97.5%` | `99-0-1` \| **99.0%** `[94.6, 99.8]` (`R=27.1`) | `+3.0 pp` |
| **`battle_river`** | `30-0-10` \| `75.0%` | `84-0-16` \| `84.0%` | `39-0-1` \| `97.5%` | `37-0-3` \| `92.5%` | `98-0-2` \| **98.0%** `[93.0, 99.5]` (`R=27.7`) | **`+14.0 pp`** |
| **`the_rift`** | `28-0-12` \| `70.0%` | `29-0-71` \| `29.0%` | `32-0-8` \| `80.0%` | `19-0-21` \| `47.5%` | `73-0-27` \| **73.0%** `[63.6, 80.7]` (`R=23.6`) | **`+44.0 pp`** |
| **`mayan_temple`** | `33-0-7` \| `82.5%` | `42-0-58` \| `42.0%` | `40-0-0` \| `100.0%` | `35-0-5` \| `87.5%` | `95-0-5` \| **95.0%** `[88.8, 97.9]` (`R=21.7`) | **`+53.0 pp`** |
| **`indoor_pools`** | `7-0-33` \| `17.5%` | `92-0-8` \| `92.0%` | `33-0-7` \| `82.5%` | `28-0-12` \| `70.0%` | `89-0-11` \| **89.0%** `[81.4, 93.8]` (`R=13.2`) | `-3.0 pp` |

---

## 3. Long-Map & OOD Long-2 Endgame Telemetry

### 3a. Group Means Across Cycles

| Group | Checkpoint | WR% | `peak_42_brf` | `peak_30_plus` | `brf_40_plus` | `gz_per_game` | `ace_pct` | `smfc_per_game` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **In-Pool Long 4** (`vortex`, `mondrian`, `race_track`, `marsh`) | **C1** | `97.50%` | `0.000` | `1.156` | `0.000` | `0.000` | `1.88%` | `6.49` |
| **In-Pool Long 4** | **C3** | `91.50%` | `0.000` | `0.425` | `0.000` | `0.000` | `7.50%` | `5.57` |
| **In-Pool Long 4** | **Seed** | `95.62%` | `0.000` | `1.256` | `0.013` | `0.000` | `30.62%` | `6.18` |
| **In-Pool Long 4** | **C4** | **`98.75%`** | `0.000` | `1.087` | `0.000` | `0.000` | **`30.62%`** | `5.36` |
| **In-Pool Long 4** | **C5** | `98.12%` | `0.000` | `0.831` | `0.000` | `0.000` | `16.25%` | `6.68` |
| **In-Pool Long 4** | **C6** | **`98.50%`** | `0.000` | **`1.235`** | `0.000` | `0.000` | `18.75%` | `6.25` |
| **OOD Long 2** (`bloon_circles`, `battle_park`) | **C1** | `93.75%` | `0.000` | `1.012` | `0.000` | `0.000` | `2.50%` | `14.43` |
| **OOD Long 2** | **C3** | `94.00%` | `0.000` | `0.390` | `0.000` | `0.000` | `8.00%` | `11.76` |
| **OOD Long 2** | **Seed** | `90.00%` | `0.013` | `1.375` | `0.013` | `0.000` | `48.75%` | `12.79` |
| **OOD Long 2** | **C4** | **`98.75%`** | `0.000` | `1.225` | `0.000` | `0.000` | **`51.25%`** | `13.89` |
| **OOD Long 2** | **C5** | **`98.75%`** | `0.000` | `0.863` | `0.000` | `0.000` | `28.75%` | `12.45` |
| **OOD Long 2** | **C6** | `96.00%` | `0.000` | **`1.150`** | `0.000` | `0.000` | `28.00%` | `12.36` |

### 3b. Cycle-6 Per-Map Endurance Breakdown (`main_c6`, `100g` per map)

| Map | Partition | `W-D-L` \| WR% | AvgR | `peak_42_brf` | `peak_30_plus` | `brf_40_plus` | `gz_per_game` | `ace_pct` | `smfc_per_game` |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vortex` | `TRAIN_R14` | `96-0-4` \| `96.0%` | `26.3` | `0.000` | `1.410` | `0.000` | `0.000` | `19.0%` | `7.84` |
| `mondrian` | `TRAIN_R14` | `100-0-0` \| `100.0%` | `25.2` | `0.000` | `1.020` | `0.000` | `0.000` | `22.0%` | `5.66` |
| `race_track` | `TRAIN_R14` | `100-0-0` \| `100.0%` | `22.6` | `0.000` | `1.500` | `0.000` | `0.000` | `9.0%` | `3.51` |
| `marsh` | `TRAIN_R14` | `98-0-2` \| `98.0%` | `25.8` | `0.000` | `1.010` | `0.000` | `0.000` | `25.0%` | `7.99` |
| `offside` | `TRAIN_R14` | `98-0-2` \| `98.0%` | `18.7` | `0.000` | `0.510` | `0.000` | `0.000` | `5.0%` | `0.68` |
| `bloon_circles` | `OOD25` | `93-0-7` \| `93.0%` | `31.1` | `0.000` | `1.170` | `0.000` | `0.000` | `31.0%` | `15.24` |
| `battle_park` | `OOD25` | `99-0-1` \| `99.0%` | `27.1` | `0.000` | `1.130` | `0.000` | `0.000` | `25.0%` | `9.47` |
| `battle_river` | `OOD25` | `98-0-2` \| `98.0%` | `27.7` | `0.000` | `0.870` | `0.000` | `0.000` | `25.0%` | `10.26` |

**Finding:** Republic (`3-0+`) scaling rebounded nearly **3×** from Cycle 3 (`0.425 -> 1.235` on Long 4; `0.390 -> 1.150` on OOD Long 2), and `ace_pct` surged **2.5×–3.5×** (`7.5% -> 18.75%` on Long 4; `8.0% -> 28.0%` on OOD Long 2). However, full R1 games against `Grandmaster` / `ProFarm` still close at R22–R31 via `3-0` Republics + SMFC spam without building `4-2 BRF` (`0.000`) or `0-4 GZ` (`0.000`).

---

## 4. Offside Retention & Full Unrestricted Farm P2 Breakdown

*Tiers: C1, Seed, C4, C5 ran `--tier fast` (`900g` pooled); C3 and C6 ran `--tier full` (`9,800g` pooled + matched `3,400g` `fast_subset`). Full reports: [cycle_4/eval_offside_fast.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_4/eval_offside_fast.md), [cycle_5/eval_offside_fast.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_5/eval_offside_fast.md), [cycle_6/eval_offside_full.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_6/eval_offside_full.md).*

### 4a. Combat, Farming & M5 Late-Game Fork Summary

| Checkpoint (Tier) | `DfaRef` `W-D-L` \| WR% | `R13Punisher` `W-D-L` \| WR% | `M4` V5 Gauntlet Mean (Worst, Max \|Skew\|) | `M3` V4 Farmers / Rushers | `EarlyFarm%` | `Max 2-0+/g` | `Peak 3-0+ \| R18+` | M5 `v5_randlock` WR% (`Net42` / `GZ`) |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| **C1** (`fast`) | `96-0-4` \| `96.00%` | `94-0-6` \| `94.00%` | `85.00%` (`r17_s3_tempo` `58.0%`, `4.0pp`) | `40.0%` / `82.0%` | `99.9%` | `1.29` | `0.350` | — |
| **C3** (`full`) | `389-0-11` \| `97.25%` | `392-0-8` \| `98.00%` | `80.61%` (`r17_s3_tempo` `43.8%`, `8.5pp`) | `66.6%` / `91.1%` | `99.9%` | `1.23` | `0.032` | `56.75%` (`0.000` / `0.01`) |
| **Seed** (`fast`) | `93-0-7` \| `93.00%` | `96-0-4` \| `96.00%` | `78.75%` (`r17_s3_tempo` `45.0%`) | `38.0%` / `81.0%` | — | — | — | `58.00%` (`0.000` / `0.03`) |
| **C4** (`fast`) | `100-0-0` \| **`100.00%`** | `97-0-3` \| `97.00%` | **`89.00%`** (`r17_s3_tempo` `60.0%`, `6.0pp`) | `79.0%` / `83.0%` | `99.8%` | `1.08` | **`0.465`** | `72.00%` (`0.050` / `0.11`) |
| **C5** (`fast`) | `97-0-3` \| `97.00%` | `97-0-3` \| `97.00%` | `83.50%` (`r17_s3_tempo` `52.0%`, `6.0pp`) | `40.0%` / `89.0%` | `100.0%` | `1.01` | `0.445` | `73.00%` (`0.010` / `0.06`) |
| **C6** (`full`) | `397-0-3` \| **`99.25%`** | `396-0-4` \| **`99.00%`** | **`84.76%`** (`exp_r16_self` `62.0%`, `11.0pp`) | `66.3%` / `73.0%` | `99.6%` | `1.02` | **`0.439`** | **`75.00%`** (`0.030` / `0.07`) |

- **Cycle-6 `M2` 10-Bot Gauntlet:** **`99.35%`** (`1987-0-13`, Wilson 95% CI `[98.9, 99.6]`, worst bot `Grandmaster` `97.5%` — up `+2.30 pp` overall and `+6.50 pp` worst-bot vs Cycle 3's `97.05%` / `91.0%`).
- **Cycle-6 `M5` Late-Game Forks (`400g` paired-seed mirrored each, mean `|skew|=0.83pp`):**
  - `v5_randlock_anchor`: **`75.00%`** (`300-0-100`, CI `[70.5, 79.5]`, `skew=-1.0pp`, **`Net New 4-2 BRF/g = 0.030`**, `GZ/g = 0.07`, `AvgR = 30.0`) — **`+18.25 pp`** vs C3 (`56.75%`).
  - `c3_t256_fork25`: **`83.75%`** (`335-0-65`, CI `[79.5, 87.8]`, `skew=-0.5pp`, **`Net New 4-2 BRF/g = 0.030`**, `GZ/g = 0.09`, `AvgR = 26.6`) — **`+4.75 pp`** vs C3 (`79.00%`).
  - `r16_s6_counter_b`: **`65.25%`** (`260-2-138`, CI `[60.5, 70.2]`, `skew=-1.0pp`, **`Net New 4-2 BRF/g = 0.022`**, `GZ/g = 0.07`, `AvgR = 34.1`) — **`+28.75 pp`** vs C3 (`36.50%`).
- **Cycle-6 Offside `Peak 3-0+ | R18+`:** **`0.439`** (`0.46` on matched `fast_subset`) — a **13.7× recovery** from Cycle 3's `0.032`! Note `Max 2-0+/g = 1.02` reflects a lean 1-Farm-to-Republic anti-rush build (`100%` EarlyFarm, `ConvRatio = 0.827`, `1st 2-0 R = 8.04`, `Sell->Def = 87.4%`), which fails the Offside-only `Max 2-0+ >= 1.8` gate (`Tier-1 16/20 PASS`).

### 4b. Full Unrestricted Farm Upgrade Breakdown (`forbid_subbrf_farm_p2 = False`, Per-Game Means)

| Scope | `0-0->1-0` | `1-0->2-0` | `2-0->3-0` | `3-0->4-0` | Wasted `0-1/1-1` (`w01`) | Wasted `2-1/3-1` (`w21`) | Stranded `x-1%` | `VB x-2` | `Bank x-3` | `BIA x-4` | `CollectBank` (Fill%) | `BRF 4-1` | `BRF 4-2` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **C1 Pooled (`fast`, `900g`)** | `1.64` | `1.45` | `0.20` | `0.00` | `0.56` | `0.54` | `94.0%` | `0.07` | `0.001` | `0.00` | `0.00` (`N/A`) | `0.00` | `0.00` |
| **C3 Pooled (`full`, `9,800g`)** | `1.64` | `1.34` | `0.02` | `0.00` | `0.52` | `0.24` | `91.5%` | `0.07` | `0.003` | `0.00` | `0.00` (`21%`) | `0.00` | `0.00` |
| **C4 Pooled (`fast`, `900g`)** | `1.33` | `1.21` | `0.24` | `0.00` | `0.48` | `0.46` | `88.3%` | `0.11` | `0.01` | `0.00` | `0.00` (`21%`) | `0.00` | `0.00` |
| **C5 Pooled (`fast`, `900g`)** | `1.12` | `1.07` | `0.25` | `0.00` | `0.48` | `0.41` | `91.6%` | `0.07` | `0.00` | `0.00` | `0.00` (`N/A`) | `0.00` | `0.00` |
| **C6 Pooled (`full`, `9,800g`)** | `1.34` | `1.12` | `0.23` | `0.00` | `0.60` | `0.52` | `92.1%` | `0.09` | `0.01` | `0.00` | `0.01` (`21%`) | `0.00` | `0.00` |
| **C6 Matched (`fast_subset`, `3,400g`)** | `1.20` | `1.11` | `0.23` | `0.00` | `0.36` | `0.65` | `89.0%` | `0.11` | `0.03` | `0.00` | `0.01` (`21%`) | `0.00` | `0.00` |
| **C6 `M5_Forks` (`1,200g`)** | `0.04` | `0.03` | `0.04` | `0.00` | `0.07` | `1.72` | `69.8%` | `0.54` | `0.15` | `0.01` | `0.02` (`19%`) | `0.00` | **`0.03`** |

*Notice `2-0->3-0` jumped **11.5×** (`0.02 -> 0.23/g`) from C3 to C6, and `M5_Forks` unlocked real `4-2 BRF` (`0.03/g`), `VB x-2` (`0.54/g`), `Bank x-3` (`0.15/g`), and `BIA x-4` (`0.01/g`). On full R1 games, stranded `x-1` noise remains `~1.12/g` (`92.1%`) despite the critic now penalizing `x-0->x-1` on `100%` of states (Section 5a).*

---

## 5. Post-Cycle-6 Forensic Diagnostics

All three checks were executed post-training on RTX 5070 CUDA and archived in [cycle6_post_diagnostics.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle6_post_diagnostics.json).

### 5a. Critic Sanity (`dV` on 400 Real Offside Pre-20 States + Offside R7 `x-0 -> x-1`)

| Checkpoint | Offside R7 `0-0->0-1` (`%+`) | Offside R7 `1-0->1-1` (`%+`) | Offside R7 `2-0->2-1` (`%+`) | Pre-20 `0-0->0-1` `dV_net` `[95% CI]` | Pre-20 `1-0->2-0` | Pre-20 `2-0->3-0` | Late R20–26 `4-0->4-2` (`gross` / `cash`) |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| `main_c1` / `macro_seed` | `-0.00242` (`6.5%`) | `-0.00154` (`13.0%`) | `-0.00158` (`17.0%`) | `-0.00228` `[-0.00242, -0.00213]` | `+0.00565` | `+0.01405` | `+0.02148` (`+0.0416` / `-0.0225`) |
| `main_c3` | `-0.00239` (`0.0%`) | `-0.00183` (`0.5%`) | `-0.00130` (`2.0%`) | `-0.00209` `[-0.00217, -0.00200]` | `+0.00399` | `+0.00351` | `+0.02111` (`+0.0349` / `-0.0153`) |
| `main_c4` (post-reset) | `-0.00013` (`46.5%`) | `-0.00062` (`0.0%`) | `-0.00133` (`0.0%`) | `+0.00005` `[+0.00001, +0.00008]` | `+0.00083` | `-0.00427` | `+0.00760` (`+0.0244` / `-0.0155`) |
| `main_c5` | `-0.00038` (`24.5%`) | `-0.00064` (`0.5%`) | `-0.00100` (`0.0%`) | `-0.00030` `[-0.00036, -0.00024]` | `+0.00382` | `-0.00021` | `+0.00456` (`+0.0230` / `-0.0184`) |
| **`main_c6`** | **`-0.00128` (`0.0%`)** | **`-0.00113` (`0.0%`)** | **`-0.00102` (`0.0%`)** | **`-0.00121` `[-0.00123, -0.00119]`** | `+0.00051` | `+0.00104` | `-0.00094` (`+0.0089` / `-0.0112`) |

**Verdict:** The inverted `+0.0169` stranded `x-1` bias is **100% eliminated** on `main_c6.pt`: all three R7 `x-0 -> x-1` counterfactuals are strictly negative on **`100.0%` (`0.0%` positive)** of states (`-0.00128`, `-0.00113`, `-0.00102`), while `1-0->2-0` (`+0.00051`, `97.3%+`), `2-0->3-0` (`+0.00104`, `97.8%+`), `0-2->0-3 Bank` (`+0.00056`, `99.0%+`), and `0-3->0-4 BIA` (`+0.00101`, `100.0%+`) are all strictly positive. On authentic R20–26 BRF states, `main_c6`'s critic still assigns positive gross value (`+0.00894`) to `4-0->4-2`, slightly outweighed by the `$3,750` cash cushion cost (`-0.01123` -> net `-0.00094`, CI `[-0.00291, +0.00105]`).

### 5b. Mondrian Cash-Ready Action-Prob Probe (`500` Snaps from `multimap_long4_brf_gz_ready_train.btdbarch`)

| Checkpoint | `JOINT P(3-0->4-0 BRF)` (`n=109`) | `JOINT P(0-3->0-4 GZ)` (`n=33`) | `P(ptr=0-3 Ace \| UpgP2)` (`n=33`) | `JOINT P(4-x->4-2 BRF)` (`n=30`) |
| :--- | ---: | ---: | ---: | ---: |
| `main_c1` (pre-seed) | `0.18%` | `0.00%` | `0.00%` | `0.00%` |
| `main_c3` (pre-upgrade) | `0.75%` | `0.00%` | `0.00%` | `0.00%` |
| **`main_c1_macro_seed`** (Stage-1 seed) | **`22.59%`** | **`88.59%`** | **`96.99%`** | **`84.67%`** |
| `main_c4` (600u pure RL) | `7.30%` | `18.59%` | `23.80%` | `19.99%` |
| `main_c5` (1,200u pure RL) | `3.74%` | `0.28%` | `0.30%` | `0.40%` |
| **`main_c6`** (1,800u pure RL) | **`0.81%`** | **`0.04%`** | **`0.00%`** | **`2.09%`** |

### 5c. 160g Live Cash-Ready Fork Rollout vs `DfaRef` on Long 4 (`vortex`, `mondrian`, `race_track`, `marsh`; `40g/map`, `max_ticks=42000`)

| Checkpoint | `W-D-L` | WR% [Wilson 95% CI] | `AvgR` | `net_new_42_brf/g` | `3-0->4-0` upg/g | `net_new_gz/g` | `0-3->0-4` upg/g |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `main_c1` | `58-0-102` | `36.25%` `[29.2, 43.9]` | `28.6` | `0.0000` | `0.0000` | `0.0063` | `0.0000` |
| `main_c1_macro_seed` | `30-0-130` | `18.75%` `[13.5, 25.5]` | `28.3` | **`0.1812`** | **`0.3563`** | **`0.1250`** | **`0.1062`** |
| `main_c4` | `75-0-85` | `46.88%` `[39.3, 54.6]` | `30.5` | **`0.1812`** | `0.0312` | `0.0250` | `0.0125` |
| `main_c5` | `92-1-67` | **`57.81%`** `[50.1, 65.2]` | `31.7` | `0.1062` | `0.0063` | `0.0187` | `0.0000` |
| **`main_c6`** | `85-0-75` | **`53.12%`** `[45.4, 60.7]` | `31.1` | **`0.1187`** | `0.0000` | **`0.0187`** | `0.0000` |

**Diagnosis of BRF/GZ Decay:** Pure zero-KL RL converted the Stage-1 seed into a much stronger live late-game fighter (`+16.87 pp` WR over `main_c1` and `+34.37 pp` over `macro_seed` on the exact same Long-4 cash-ready snapshots) and **retained `4-0/4-1 -> 4-2` BRF completion (`0.1187/g`) and existing-GZ micro (`0.0187/g`)**, but **progressively pruned fresh `3-0 -> 4-0` BRF (`0.3563 -> 0.0312 -> 0.0063 -> 0.0000`) and `0-3 -> 0-4` GZ (`0.1062 -> 0.0125 -> 0.0000 -> 0.0000`) buys** over 1,800 updates (`750` of which were annealed pure-R1 updates).

---

## 6. Known Pool Attackers (Offside `100g` & Top-Threat Multi-Map `120g`) + PFSP Starvation Audit

### 6a. Complete Active Pool on Offside (`100g` Mirrored Paired-Seed H2H, Sorted by Cycle-6 Threat)

| Pool Attacker | Role | C1 | C3 | C4 | C5 | **C6 (`vs main_c6`)** | C6 `W-D-L` | C6 Paired 95% CI | C6 Skew | C6 AvgR |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| **`offside_s14_jugg_defender`** | Anchor | `53.0%` | `80.0%` | `58.5%` | `73.0%` | **`78.00%`** | `78-0-22` | `[70.0, 86.0]` | `-4.0pp` | `21.4` |
| **`exp_league_c2`** | Promoted (C2) | — | `47.5%` | `63.0%` | `46.0%` | **`72.00%`** | `72-0-28` | `[63.0, 81.0]` | `-12.0pp` | `13.8` |
| **`exp_main_c6`** | Promoted (C6) | — | — | — | — | **`70.00%`** | `70-0-30` | `[60.0, 80.0]` | `+8.0pp` | `28.6` |
| `exp_main_c4` | Promoted (C4) | — | — | **`90.0%`** | **`83.0%`** | `68.00%` | `68-0-32` | `[60.0, 76.0]` | `-4.0pp` | `27.3` |
| `offside_s18_rush_defender` | Anchor | `47.5%` | `64.0%` | `56.0%` | `61.0%` | `66.00%` | `66-0-34` | `[57.0, 75.0]` | `-4.0pp` | `13.7` |
| `exp_main_c2` | Promoted (C2) | — | `72.0%` | `74.0%` | `43.0%` | `63.00%` | `63-0-37` | `[55.0, 72.0]` | `+2.0pp` | `28.0` |
| `exp_farm18_self` | Anchor | `53.0%` | `58.0%` | `69.0%` | `68.0%` | `56.00%` | `56-0-44` | `[44.0, 68.0]` | `+0.0pp` | `35.3` |
| `exp_league_c4` | Promoted (C4) | — | — | `48.0%` | `43.0%` | `54.00%` | `54-0-46` | `[44.0, 63.0]` | `-4.0pp` | `19.2` |
| `exp_main_c1` | Promoted (C1) | `67.0%` | `60.0%` | `76.0%` | `69.0%` | `53.00%` | `53-0-47` | `[42.0, 64.0]` | `+6.0pp` | `25.2` |
| **`farm_s18_counter`** | Anchor | `42.0%` | **`91.0%`** | `74.0%` | `38.0%` | **`49.00%`** | `49-0-51` | `[38.0, 60.0]` | `-14.0pp` | `30.7` |
| `exp_main_c5` | Promoted (C5) | — | — | — | `72.0%` | `49.00%` | `49-0-51` | `[39.0, 59.0]` | `-6.0pp` | `25.0` |
| **`audit_s3_rush_c3`** | Promoted (C3) | — | `90.5%*` | `52.0%` | `42.0%` | **`47.00%`** | `47-0-53` | `[37.0, 57.0]` | `-18.0pp` | `13.7` |
| `main_c3_snap` | Main Snap (C3) | — | `56.0%` | `59.0%` | `44.0%` | `46.00%` | `46-0-54` | `[36.0, 56.0]` | `-4.0pp` | `24.3` |
| **`farm_s16_wB`** | Anchor | `43.0%` | **`86.0%`** | `52.0%` | `60.0%` | **`45.00%`** | `45-0-55` | `[35.0, 55.0]` | `-14.0pp` | `35.2` |
| `exp_league_c6` | Promoted (C6) | — | — | — | — | `42.00%` | `42-0-58` | `[32.0, 52.0]` | `+4.0pp` | `28.2` |
| `main_c6_snap` | Main Snap (C6) | — | — | — | — | `42.00%` | `42-0-58` | `[32.0, 52.0]` | `-8.0pp` | `27.0` |
| **`farm_s13_flagship`** | Anchor | `16.0%` | **`88.0%`** | `51.0%` | `34.0%` | **`39.00%`** | `39-0-61` | `[30.0, 49.0]` | `+2.0pp` | `30.8` |
| `main_c5_snap` | Main Snap (C5) | — | — | — | `53.0%` | `37.00%` | `37-0-63` | `[28.0, 46.0]` | `+14.0pp` | `24.8` |
| `exp_league_c3` | Promoted (C3) | — | `65.0%` | `48.0%` | `34.0%` | `32.00%` | `32-0-68` | `[23.0, 41.0]` | `+24.0pp` | `25.4` |
| `main_c4_snap` | Main Snap (C4) | — | — | `44.0%` | `39.0%` | `30.00%` | `30-0-70` | `[22.0, 38.0]` | `-8.0pp` | `23.6` |
| `exp_main_c3` *(evicted C6)* | Promoted (C3) | — | `71.0%` | `37.0%` | `33.0%` | `29.00%` | `29-0-71` | `[20.0, 38.0]` | `+6.0pp` | `23.0` |
| `exp_farm18_cross` | Anchor | `12.0%` | `10.0%` | `19.0%` | `13.0%` | `26.50%` | `26-1-73` | `[18.0, 35.5]` | `-15.0pp` | `19.1` |
| `farm_s17_wB` | Anchor | `44.0%` | `46.0%` | `60.0%` | `45.0%` | `26.00%` | `26-0-74` | `[18.0, 34.0]` | `+12.0pp` | `36.0` |
| `audit_s2_cross_c3` *(evicted C6)* | Promoted (C3) | — | `72.0%*` | `31.0%` | `30.0%` | `21.00%` | `21-0-79` | `[12.0, 31.0]` | `+6.0pp` | `18.1` |
| *`main_c1_snap` (aged out C5)* | Main Snap (C1) | `45.0%` | `63.0%` | `61.0%` | — | — | — | — | — | — |
| **Known Pool Max Attacker WR** | — | **`67.0%`** | **`91.0%`** | **`90.0%`** | **`83.0%`** | **`78.00%`** | — | — | — | — |

*\*C3 values for `audit_s3_rush_c3` (`90.5%`) and `audit_s2_cross_c3` (`72.0%`) are their 24-map fresh audit WRs vs `main_c3`.*

### 6b. Top-Threat 24-Map Multi-Map H2H (`120g` Mirrored Paired-Seed, `C4 -> C5 -> C6`)

| Attacker | C4 (`vs main_c4`) | C5 (`vs main_c5`) | **C6 (`vs main_c6`)** | C6 `W-D-L` | C6 Paired 95% CI | C6 Skew | C6 AvgR |
| :--- | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| `exp_main_c4` | `78.96%` (`240g`) | `68.75%` | **`55.83%`** | `63-8-49` | `[47.1, 64.6]` | `+1.67pp` | `33.2` |
| `exp_main_c5` | — | `57.08%` (`240g`) | **`55.42%`** | `65-3-52` | `[47.5, 63.3]` | `-14.17pp` | `33.2` |
| `exp_main_c2` | `69.58%` | `45.83%` | `42.08%` | `48-5-67` | `[32.9, 50.8]` | `-4.17pp` | `34.4` |
| `exp_main_c1` | `70.00%` | `47.50%` | `41.67%` | `50-0-70` | `[32.5, 50.8]` | `+3.33pp` | `29.5` |
| `exp_league_c2` | `51.67%` | `32.50%` | `36.67%` | `43-2-75` | `[27.9, 45.4]` | `+1.67pp` | `21.6` |
| `exp_league_c4` | `61.25%` (`240g`) | `34.17%` | `29.17%` | `34-2-84` | `[20.4, 38.3]` | `-3.33pp` | `21.8` |
| **`audit_s3_rush_c3`** | `31.67%` | `29.17%` | **`25.00%`** | `30-0-90` | `[16.7, 34.2]` | `+3.33pp` | `14.4` |
| `offside_s14_jugg_defender` | — | `40.42%` | **`23.33%`** | `27-2-91` | `[15.8, 30.8]` | `+1.67pp` | `24.0` |
| `exp_league_c3` | `48.33%` | `22.92%` | `21.67%` | `25-2-93` | `[13.8, 30.0]` | `-5.00pp` | `27.4` |
| `exp_main_c3` | `28.33%` | `21.67%` | `18.33%` | `22-0-98` | `[10.8, 26.7]` | `+6.67pp` | `22.4` |
| **`audit_s2_cross_c3`** | `28.75%` | `26.67%` | **`16.67%`** | `20-0-100` | `[10.0, 24.2]` | `+6.67pp` | `19.7` |
| `offside_s18_rush_defender` | — | — | **`13.33%`** | `16-0-104` | `[5.8, 21.7]` | `+0.00pp` | `13.8` |

*Look at the huge contrast between Offside and 24-map H2H: `offside_s14_jugg_defender` still scores `78.0%` on Offside but collapses to **`23.33%`** across all 24 maps (`27-2-91`)! Similarly, `audit_s3_rush_c3` collapsed from `90.5%` (C3) -> **`25.00%`** (C6, `-65.5 pp`!), and every single prior-cycle `exp_main`/`exp_league` attacker (`c1..c5`) is now held to `<= 55.83%` across 24 maps!*

### 6c. PFSP Starvation Audit (Step A `main_unified` Final Game Counts @ U600)

| Cycle | Pool Size | `min n` (Opponent) | `max n` (Opponent) | `min Offside n` | `n = 0` Starved Count | Key Anchor Counts (`s18_counter` / `s13_flagship` / `s16_wB` / `s14_jugg`) |
| :---: | ---: | :--- | :--- | ---: | :---: | :--- |
| **C3** *(old PFSP)* | `13` | **`0`** (`farm_s17_wB`) | `3,644` (`exp_farm18_cross`) | `0` | **1** (`+2 < 210`) | `527` / `321` / `70` / — |
| **C4** | `18` | **`724`** (`farm_s17_wB`) | `4,024` (`audit_s3_rush_c3`) | **`69`** | **`0` (PASS)** | `1,929 (183 off)` / `1,687 (149 off)` / `1,179 (104 off)` / `2,046 (218 off)` |
| **C5** | `21` | **`326`** (`farm_s17_wB`) | `3,406` (`offside_s18_rush`) | **`44`** | **`0` (PASS)** | `1,932 (212 off)` / `1,036 (108 off)` / `823 (76 off)` / `1,569 (147 off)` |
| **C6** | `22` | **`502`** (`farm_s18_counter`) | `2,884` (`offside_s18_rush`) | **`44`** | **`0` (PASS)** | `502 (44 off)` / `925 (87 off)` / `978 (94 off)` / `1,835 (193 off)` |

*Source logs: [cycle_4/step_a_main_unified.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_4/step_a_main_unified.log), [cycle_5/step_a_main_unified.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_5/step_a_main_unified.log), [cycle_6/step_a_main_unified.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_6/step_a_main_unified.log).*

---

## 7. Cycle-6 3-Seed Best-Iterate Exploitability Audit (`evaluate_single_policy_verdict`)

All 3 fresh audit exploiters trained pure R1 (`fork_stages_json=""`, `400u`, `mode=28`, `league_frac=1.0` vs single `main_c6.pt` across all 32 training slots) and were evaluated at `{u100, u200, u300, u400}` over `200g` mirrored paired-seed H2H across all 24 unique training maps:

| Seed (Init Checkpoint) | Iterate | `W-D-L` | Attacker WR% | Paired 95% CI | `seat_skew_pp` | `AvgR` | Best Iterate? (vs C3) |
| :--- | :---: | :---: | ---: | :---: | ---: | ---: | :---: |
| **`s1_main`** (`main_c6.pt`) | `u100` | `99-12-89` | `52.50%` | `[45.75, 58.76]` | `-2.00pp` | `33.7` | |
| **`s1_main`** | `u200` | `140-9-51` | `72.25%` | `[66.74, 77.75]` | `+4.50pp` | `35.7` | |
| **`s1_main`** | `u300` | `151-5-44` | **`76.75%`** | `[70.25, 83.01]` | `+2.50pp` | `35.3` | **Worst (`76.75%`, C3 `69.0%`)** |
| **`s1_main`** | `u400` | `151-5-44` | **`76.75%`** | `[70.75, 82.25]` | `-1.50pp` | `35.3` | Tied Best (`76.75%`) |
| **`s2_cross`** (`exp_farm18_cross`) | `u100` | `57-0-143` | `28.50%` | `[21.50, 36.00]` | `+1.00pp` | `20.0` | |
| **`s2_cross`** | `u200` | `85-0-115` | `42.50%` | `[35.50, 50.00]` | `+5.00pp` | `18.2` | |
| **`s2_cross`** | `u300` | `93-2-105` | `47.00%` | `[39.50, 54.50]` | `+3.00pp` | `18.8` | |
| **`s2_cross`** | `u400` | `96-6-98` | **`49.50%`** | `[42.50, 56.50]` | `+7.00pp` | `19.1` | **PASS (`49.50%`, `-22.5pp` vs C3)** |
| **`s3_rush`** (`offside_s18_rush_defender`) | `u100` | `88-0-112` | `44.00%` | `[36.50, 51.50]` | `+10.00pp` | `14.2` | |
| **`s3_rush`** | `u200` | `104-0-96` | `52.00%` | `[43.50, 60.50]` | `-2.00pp` | `15.5` | |
| **`s3_rush`** | `u300` | `125-0-75` | **`62.50%`** | `[54.50, 70.00]` | `+9.00pp` | `14.7` | **PASS (`62.50%`, `-28.0pp` vs C3)** |
| **`s3_rush`** | `u400` | `125-0-75` | **`62.50%`** | `[54.50, 70.00]` | `+3.00pp` | `14.6` | Tied Best (`62.50%`) |

### Verdict Comparison (`evaluate_single_policy_verdict`, Threshold = `68.0%`)

| Metric | Cycle 3 (`main_c3.pt`) | **Cycle 6 (`main_c6.pt`)** | Delta | Gate (`<= 68.0%`) |
| :--- | ---: | ---: | ---: | :---: |
| **`known_pool_max_wr`** | `91.00%` (`farm_s18_counter`) | **`78.00%`** (`offside_s14_jugg_defender`) | **`-13.00 pp`** | `FAIL` |
| **`fresh_exploit_max_wr`** | `90.50%` (`s3_rush:u400`) | **`76.75%`** (`s1_main:u300`) | **`-13.75 pp`** | `FAIL` |
| **`fresh_exploit_mean_best_iterate_wr`** | `77.17%` | **`62.92%`** | **`-14.25 pp`** | *(below 68%)* |
| **Fresh Seeds Passing (`<= 68.0%`)** | `0 / 3` | **`2 / 3`** (`s2_cross`, `s3_rush`) | **`+2 seeds`** | — |
| **`effective_worst_attacker_wr = max(known, fresh)`** | `91.00%` | **`78.00%`** | **`-13.00 pp`** | **`FAIL`** |

---

## 8. Promoted Exploiters, Pool State (`24/24`), and Disk Budget

Promotion gate: `>= 53.0%` over `240g` mirrored paired-seed H2H across all 24 unique training maps against `main_c{c}` (plus Cycle-6 audit exploiters `audit_s1_main_c6` and `audit_s3_rush_c6` auto-promoted at cycle end).

| Cycle | Exploiter | Init | 24-Map `240g` `W-D-L` | WR% | Paired 95% CI | `seat_skew_pp` | `AvgR` | Decision |
| :---: | :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: |
| C4 | `exp_main_c4` | `main_c4` | `187-5-48` | **78.96%** | `[73.54, 84.17]` | `+2.92pp` | `29.54` | **PROMOTED** |
| C4 | `exp_league_c4` | `main_c4` | `147-0-93` | **61.25%** | `[54.58, 67.92]` | `+12.50pp` | `18.72` | **PROMOTED** |
| C5 | `exp_main_c5` | `main_c5` | `134-6-100` | **57.08%** | `[50.00, 63.75]` | `-4.17pp` | `31.57` | **PROMOTED** |
| C5 | `exp_league_c5` | `main_c5` | `103-4-133` | `43.75%` | `[37.08, 50.63]` | `+10.83pp` | `19.44` | skipped |
| C6 | `exp_main_c6` | `main_c6` | `185-4-51` | **77.92%** | `[72.50, 83.13]` | `+0.83pp` | `34.98` | **PROMOTED** |
| C6 | `exp_league_c6` | `main_c6` | `169-7-64` | **71.88%** | `[65.83, 77.51]` | `-1.25pp` | `35.52` | **PROMOTED** |
| C6 | `audit_s1_main_c6` | `main_c6` | `151-5-44` (`200g`) | **76.75%** | `[70.25, 83.01]` | `+2.50pp` | `35.32` | **PROMOTED** |
| C6 | `audit_s3_rush_c6` | `offside_s18_rush_defender` | `125-0-75` (`200g`) | **62.50%** | `[54.50, 70.00]` | `+9.00pp` | `14.70` | **PROMOTED** |

- **Active Pool at Cycle 6 Completion:** **`24 / 24`** (exact cap): `8` immutable anchors + `4` rolling main snaps (`main_c3..c6_snap`) + `12` promoted exploiters (`audit_s3_rush_c3`, `audit_s3_rush_c6`, `exp_main_c6`, `audit_s1_main_c6`, `exp_league_c2`, `exp_league_c6`, `exp_main_c4`, `exp_main_c2`, `exp_main_c5`, `exp_league_c4`, `exp_main_c1`, `exp_league_c3`). Auto-evicted weakest threats in Cycle 6: `exp_main_c3` (`18.3%` MM / `29.0%` Offside) and `audit_s2_cross_c3` (`16.7%` MM / `21.0%` Offside).
- **Disk Space on `C:`:** **`22.29 GB` free** (up from `22.25 GB` pre-C4!) thanks to automatic post-cycle pruning (`2.38 GB` in C4 + `2.50 GB` in C5 + `3.47 GB` in C6 = **`8.35 GB` reclaimed**).

---

## 9. Root-Cause Synthesis & Honest Verdict vs `btdb_live/` Graduation Bar

### What Worked (Validated by Cycles 4–6)
1. **Multiplicative Offside-Aware PFSP + `switch_every=1` + Floor `0.03`** completely eradicated PFSP starvation (`0` starved opponents across all 3 cycles), slashing Offside anchor threats by `-41 pp` to `-49 pp` (`farm_s18_counter` `91% -> 49%`, `farm_s13_flagship` `88% -> 39%`, `farm_s16_wB` `86% -> 45%`) and shutting down `audit_s3_rush_c3` (`90.5% -> 25.0%` MM / `47.0%` Offside).
2. **Stage-1 Macro Seed + `256x512` `153.6s` Horizon + `--reset-critic-farm-residuals-init`** drove `TRAIN_R14` to `96.75%` (`inlets 86.0%`), `OOD25` to `94.76%` (`the_rift 73.0%`), `OOD9` to `95.44%`, `M2 10-Bot` to `99.35%`, `M5` forks up `+18 pp` to `+29 pp`, and eliminated the inverted `x-1` critic bias (`0.0%` positive on R7).
3. **R13 Rush & Cross-Seed Exploitability Are Now Under Control:** Both `s2_cross` (`49.50%`) and `s3_rush` (`62.50%`) passed the `<= 68.0%` fresh-audit bar against single `main_c6.pt`.

### What Still Blocks `<= 68.0%` Graduation (Two Exact Remaining Gaps)
1. **R35+ Ultra-Late-Game Macro Deficit (`s1_main` `76.75%` @ `AvgR=35.3`, `exp_main_c6` `77.92%` @ `AvgR=35.0`, `exp_league_c6` `71.88%` @ `AvgR=35.5`):**
   - Look at the `AvgR` shift from Cycle 3 to Cycle 6: in Cycle 3, the worst fresh attacker won at **`AvgR = 13.4`** (R13 rush). In Cycle 6, ALL THREE 70%+ multi-map exploiters (`exp_main_c6`, `exp_league_c6`, `s1_main`) win at **`AvgR = 35.0–35.5`**!
   - Why? Because `main_c6` relies on a single `3-0` Republic + SMFC spam (`0.00` full-R1 BRF/GZ; Mondrian `3-0->4-0` decayed `22.59% -> 0.81%`, `0-3->0-4 GZ` decayed `88.59% -> 0.04%`). Fresh mirror exploiters starting from `main_c6` out-grind `main_c6` in R30–R36 ZOMG stalemates!
2. **Two Residual Offside-Only Specialist Matchups (`offside_s14_jugg_defender` `78.0%` @ `R=21.4`, `exp_league_c2` `72.0%` @ `R=13.8`):**
   - On 24 maps, `main_c6` crushes both (`23.33%` and `36.67%` attacker WR), but on Offside (`5/32 = 15.6%` of slots), `offside_s14_jugg_defender`'s mid-game Jugg/rush tempo and `exp_league_c2`'s R13–R14 spike still score `78%` / `72%` against `main_c6`'s 1-Farm opening.

### Honest Verdict vs `btdb_live/` Graduation Bar
- **`btdb_live/` Competitive Human Match Readiness: NOT GRADUATED YET (`FAIL` at `78.00%` vs `<= 68.0%`, `0.00` full-R1 BRF/GZ).**
- **Massive Upgrade for Internal `btdb_live/` Testing:** `main_c6.pt` is overwhelmingly our strongest single multi-map policy ever built (`96.75%` `TRAIN_R14`, `95.44%` `OOD9`, `94.76%` `OOD25`, `99.35%` Offside 10-Bot, `99.25%` `DfaRef`, `99.00%` `R13Punisher`, `2/3` fresh audit seeds passing `<= 68.0%`, `100%` Offside anchor collapse fixed).
- **Clear Path for Cycles 7–9 to Break `<= 68.0%`:**
  1. Keep `exp_main_c6`, `exp_league_c6`, and `audit_s1_main_c6` (all `AvgR=35.0–35.5` late-game grinders) in the active pool (already promoted into `24/24`!) so Cycles 7–9 train directly against R35+ multi-map late-game pressure.
  2. Prevent Stage-1 BRF/GZ literacy from decaying during pure RL by keeping a **small non-zero late-game fork floor** (`0.45 -> 0.10` instead of `0.45 -> 0.0` at U600) AND/OR a light late-game-only (`R20+`) BRF/GZ preservation anchor or re-seeding only R20+ states before Cycle 7, plus investigating `offside_s14_jugg_defender` (`78%` Offside) via targeted Offside R12–R22 pressure forks.
  3. Once `effective_worst_attacker_wr <= 68.0%` on a single policy, run the **Phase-2 Search A/B** on `main_c9.pt` for `btdb_live/` deployment.
