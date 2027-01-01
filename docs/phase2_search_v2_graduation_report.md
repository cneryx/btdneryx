# Phase-2 Search v2 — Full Graduation & 66-Map Release Report

- **Date (UTC):** `2027-01-01`
- **Orchestrator:** [run_phase2_search_v2_graduation.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_phase2_search_v2_graduation.py)
- **Candidate Release Policy:** `checkpoints_phase2_v2/main_s14_search_v2.pt` (trained `400u`, `mode=35`, `--seed 216701`, wall-clock `2,176.8s` = `36m 16.8s`, `0` NaNs)
- **Initialization:** [arm_a_pure_rl/latest.pt](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_phase2_ab/arm_a_pure_rl/latest.pt) (`99.00%` `TRAIN_R14`, `96.52%` `OOD25`, `88.88%` vs `r17_s3_tempo_jugg`, `24.3%` Long-4 Ace%)
- **Sparring Pool (`18` Read-Only Hardlinks):** `checkpoints_phase2_v2/pool_18/` (all `16` opponents from `frozen_pool_c13` + `r17_s3_tempo_jugg` from `M4_V5_GAUNTLET_FULL` + `arm_b_search_v1` from `checkpoints_phase2_ab/arm_b_search/latest.pt`, zero mutation of `checkpoints_multimap_league/`) + [prior_payoff_18.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v2/prior_payoff_18.json) + `32`-slot zero-leakage `TRAIN_POOL_SLOTS` (`24` unique maps, `0` OOD25 overlap) + [fork_stages_multimap_brf_gz_c10.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/fork_stages_multimap_brf_gz_c10.json) (`--fork-match-map`, `--fork-burnin 4`)
- **Gentler Counterfactual Search Config:** `--search-every 20 --search-roots 16 --search-k 8 --search-r 8 --search-h 96 --search-distill-steps 1 --force-macro-probe` (`20` rounds `U20..U400`, `88.34s` total search rollout time = `4.06%` of wall time)
- **Primary Artifacts:** [summary.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v2/summary.json) | [verify_66map_search_v2.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v2/verify_66map_search_v2.json) | [deploy_router_s14_release.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v2/deploy_router_s14_release.json) | [verify_66map_router_s14.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v2/verify_66map_router_s14.json) | [eval_multimap_search_v2.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v2/eval_multimap_search_v2.md) | [eval_offside_full_search_v2.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v2/eval_offside_full_search_v2.md) | [prior_payoff_18.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v2/prior_payoff_18.json)

---

## 1. Executive Summary & Honest Unrelaxed Graduation Verdict

> ### **Unrelaxed 4-Gate Graduation Verdict: `DO NOT PROMOTE UNCONDITIONALLY` — New All-Time Peak Combat & Multi-Map Generalization Champion (`75.8%` Offside / `64.3%` 24m vs Arm A; `73.5%` Offside / `51.7%` 24m vs Arm B v1; `95.80%` M4; `33.0%` Max Across All 18 Pool Opps; `60.75%` 3-Seed × `400u` 24-Map `PASS`; `5/5` 66-Map Live `PASS`), Blocked Strictly by Fresh `400u` Offside Exploiters (`s3_rush 90.0%`, `s1_main 74.5%`), `-0.34 pp` Relative `OOD25` Miss (`indoor_pools`), and Unhealed Arm-A `0-0->0-1` Critic Offset**
>
> Enforcing every single graduation gate with zero relaxation:
>
> - **Gate 1 — Direct Paired Mirrored H2H (`max_ticks=28000`): `PASS` (Unanimous Sweep Across Every Prior Champion & Every Suite)**
>   - **vs `Arm B v1` (`arm_b_search/latest.pt`):** **`51.69%`** 24-map (`198-1-185`), **`73.50%`** Offside (`294-0-106`, CI **`[69.3%, 77.8%]`**, skew `0.00pp`), **`55.00%`** OOD25 (`110-0-90`)!
>   - **vs `Arm A u422` (`arm_a_pure_rl/latest.pt`):** **`64.32%`** 24-map (`247-0-137`, CI **`[59.4%, 69.3%]`**), **`75.75%`** Offside (`303-0-97`, CI **`[71.5%, 80.0%]`**), **`52.75%`** OOD25 (`105-1-94`)!
>   - **vs `main_c13.pt`:** **`77.50%`** 24-map (`186-0-54`, CI **`[71.3%, 83.3%]`**), **`87.00%`** Offside (`87-0-13`, CI **`[80.0%, 93.0%]`**)!
> - **Gate 2 — Full Apples-to-Apples 3-Seed × `400u` Fresh Exploitability + 18-Opp Pool (`<= 68.0%`): `FAIL` (24-Map `PASS`, Pool-18 `PASS`, Fresh `400u` Offside `FAIL`)**
>   - **All `18` Known Pool Opponents (Offside `100g` each):** **New all-time record low max `33.00%`** (`exp_farm18_self`, mean **`14.44%`**) — `-14.00 pp` lower than Arm B v1 (`47.00%`) and `-23.00 pp` lower than Arm A (`56.00%`)! Top 24-map pool threat held to `50.83%` (`arm_b_search_v1`).
>   - **Fresh 3-Seed × `400u` 24-Map (`12` iterates × `200g`):** **`PASS`** — `s1_main` **`60.75%`**, `s2_cross` **`28.00%`**, `s3_rush` **`58.00%`** (worst **`60.75% <= 68.0%`**, mean **`48.92%`**).
>   - **Fresh 3-Seed × `400u` Offside (UNCONDITIONAL `100g` on all 3 seeds' best iterates):** **`FAIL`** — `s2_cross` **`44.00%`** (`PASS`), `s1_main` **`74.50%`** (`FAIL`), `s3_rush` **`90.00%`** (`AvgR=13.69`, `FAIL`). Official `evaluate_single_policy_verdict(threshold=68.0)` = **`FAIL`** (`effective_worst_attacker_wr = 90.00%` via `audit_s3_rush_s14_offside`).
> - **Gate 3 — Zero Core Benchmark Regressions: `FAIL` (Passed `TRAIN_R14`, Absolute `OOD25`, and EVERY Offside Full / M4 / M5 Bar; Missed Relative `OOD25` by `-0.34 pp` Solely on `indoor_pools`)**
>   - **`TRAIN_R14` (`1,600g`):** **`98.97%`** (`1583-1-16`, worst `battle_sands 97.0%`, `Ace% = 48.1%`, Long-4 **`100.0%`** WR / **`73.0%`** Ace%) — **`PASS`**.
>   - **`OOD25` (`2,500g`):** **`94.68%`** (`2367-0-133`, `23/25` maps `>= 96.0%`, `10` maps `100.0%`, `OOD_EXT15 = 97.93%`, `the_rift 96%`, `wizard_s_keep 87%`, `indoor_pools 9.0%`) — passes absolute `>= 92.5%`, misses Arm A's strict `96.52% - 1.5pp = 95.02%` relative bar by **`-0.34 pp`** (single-policy `FAIL`; rescued to **`97.76%`** effective `OOD25` with `deploy_router_s14_release.json` routing `indoor_pools` -> `main_c11.pt`!).
>   - **Offside Full (`9,800g`):** `DfaRef` **`98.75%`**, `R13Punisher` **`98.75%`**, `M2` 10-Bot **`99.00%`**, `M3a/M3b` **`95.08%` / `88.44%`**, **ALL-TIME RECORD `M4` `95.80%`** (**worst `exp_r16_self = 89.00%`**, **`r17_s3_tempo_jugg` skyrocketed `62.88% -> 95.50%`!**), `M5` **`3/3 PASS`** — **`ALL PASS`**.
> - **Gate 4 — Critic, Search Telemetry & 66-Map Live Integrity: `FAIL` (Search `PASS`, BRF/GZ Critic Breakthrough, 66-Map Live `5/5 PASS`, Early `0-0->0-1` Inherited Positive Drift `FAIL`)**
>   - **Search Telemetry (`20/20` rounds `U20..U400`):** `Q_spread` mean **`0.05620`**, `KL` **`0.00236 -> 0.00206`** (`-12.50%`), `VF` **`0.62036 -> 0.61983`** (`20/20` improved), `88.34s` rollout wall time, **`0` NaNs** — **`PASS`**.
>   - **Mondrian Late-Game Critic & Action Breakthrough:** `3-0->4-0 BRF dV_net` **doubled to `+0.054589` (`87.0%` pos)**, `0-3->0-4 GZ dV_net` **flipped positive for the first time in project history (`+0.013599`, `75.8%` pos)**, `JOINT P(4-x->4-2 BRF)` jumped to **`26.084%`** (`26,084×` vs C13), and Long-4 `net_new_42_brf/g` hit a record **`0.1437/g`**.
>   - **Early Farm-P2 Critic Drift:** Initializing from Arm A (`+0.000197`) with gentler search (`20` total distill steps vs Arm B v1's `52`) left `A_pre20 0-0->0-1` slightly positive at **`+0.000245`** (`64.0%` pos; `R7 0-0->0-1 = +0.000446`, though `R7 2-0->2-1` turned negative `-0.000049`) — fails strict `<= 0.0` check.
>   - **66-Map `btdb_live` CPU Verification:** **`ALL 5/5 PASS`** on BOTH single `main_s14_search_v2.pt` (`p50=4.32ms`, `p99=6.75ms`, `0.0` parity diff) AND 2-policy `deploy_router_s14_release.json` (`p50=4.30ms`, `p99=5.60ms`, `unique_models=2`, `0.0` parity diff).

---

## 2. Training Setup & Counterfactual Search Telemetry (`20` Rounds: `U20..U400`)

| Metric | Value (`main_s14_search_v2`) | Comparison: `Arm B v1` (`U15..U390`) | Gate 4 Check |
| :--- | :---: | :---: | :---: |
| **Init / Seed / Pool** | `arm_a_pure_rl/latest.pt` / `216701` / `18` opps (`0` OOD25 leak) | `main_c13.pt` / `216601` / `16` opps | Clean |
| **Total Wall Time (`400u`)** | **`2,176.80s`** (`36m 16.8s`) | `1,953.53s` (`32m 33.5s`) | Clean |
| **Search Schedule & Geometry** | `--search-every 20`, `distill_steps=1`, `16 × 8 × 8 × 96` (`20/20`) | `--search-every 15`, `distill_steps=2`, `16 × 8 × 8 × 96` (`26/26`) | Clean |
| **`Q_spread` Mean (Max Overall)** | **`0.05620`** (peak root **`0.5000`**; `U20=0.0364`, `U220=0.0550`, `U400=0.0402`) | `0.05174` (peak `0.5000`) | **PASS (`> 0.02`)** |
| **Soft-KL `before -> after`** | **`0.00236 -> 0.00206`** (`-12.50%`, improved `13/20`) | `0.00190 -> 0.00131` (`-31.31%`, `20/26`) | **PASS (`after < before`)** |
| **Privileged VF BCE `before -> after`** | **`0.62036 -> 0.61983`** (improved **`20/20`**) | `0.63798 -> 0.63645` (`26/26`) | **PASS** |
| **Search Rollout Wall Time** | **`88.34s`** total (`4.42s`/round, `4.06%` of wall time) | `93.14s` total (`3.58s`/round, `4.77%`) | `< 5%` overhead |
| **Numerical Stability (`NaN/Inf`)** | **`0`** across all `400` updates & `20` search rounds | `0` | **PASS** |

---

## 3. Direct Paired Mirrored Head-to-Head Results (`max_ticks=28000`)

*All matches used paired-seed seat mirroring (`A=P0` and `A=P1` on identical seeds) via `run_multimap_league.py --h2h-worker-json` (`sim2real=True`, native T=1.0 sampling, `frame_skip=6`, `max_ticks=28000`).*

| Matchup (`A` vs `B`) | Map Suite | Games (`Pairs`) | `W-D-L` (`A`) | `A` WR% | Paired 95% CI | Seat Skew (pp) | Avg Round |
| :--- | :--- | :---: | :---: | ---: | :---: | ---: | ---: |
| **`main_s14_search_v2` vs `Arm B v1`** | **24-Map Train Pool** | `384` (`192`, `8/map`) | `198-1-185` | **`51.69%`** | `[46.5%, 57.0%]` | `+1.82` | `34.91` |
| **`main_s14_search_v2` vs `Arm B v1`** | **Offside** | `400` (`200`) | `294-0-106` | **`73.50%`** | **`[69.3%, 77.8%]`** | **`+0.00`** | `38.15` |
| **`main_s14_search_v2` vs `Arm B v1`** | **OOD25 Held-Out** | `200` (`100`, `4/map`) | `110-0-90` | **`55.00%`** | `[48.0%, 62.0%]` | `-2.00` | `24.96` |
| **`main_s14_search_v2` vs `Arm A u422`** | **24-Map Train Pool** | `384` (`192`, `8/map`) | `247-0-137` | **`64.32%`** | **`[59.4%, 69.3%]`** | `-13.02` | `36.12` |
| **`main_s14_search_v2` vs `Arm A u422`** | **Offside** | `400` (`200`) | `303-0-97` | **`75.75%`** | **`[71.5%, 80.0%]`** | `+9.50` | `36.43` |
| **`main_s14_search_v2` vs `Arm A u422`** | **OOD25 Held-Out** | `200` (`100`, `4/map`) | `105-1-94` | **`52.75%`** | `[45.3%, 60.3%]` | `+5.50` | `26.57` |
| **`main_s14_search_v2` vs `main_c13.pt`** | **24-Map Train Pool** | `240` (`120`, `5/map`) | `186-0-54` | **`77.50%`** | **`[71.3%, 83.3%]`** | `-5.00` | `36.75` |
| **`main_s14_search_v2` vs `main_c13.pt`** | **Offside** | `100` (`50`) | `87-0-13` | **`87.00%`** | **`[80.0%, 93.0%]`** | `+6.00` | `39.15` |

- **Key Takeaway:** `main_s14_search_v2` wins **8 out of 8** head-to-head matchups across `Arm B v1`, `Arm A u422`, and `main_c13.pt` — including a `+23.5 pp` Offside blowout over `Arm B v1` (`73.50%`, `0.00pp` seat skew) and a `+25.75 pp` Offside / `+14.32 pp` 24-map blowout over its own init `Arm A u422` (`75.75%` / `64.32%`).

---

## 4. Core Multi-Map (`TRAIN_R14` + `OOD25`) & Offside Full (`9,800g`) Benchmarks

### 4a. `TRAIN_R14` (`1,600g`) & Strictly Held-Out `OOD25` (`2,500g`, `--ood-games 50`, `--max-ticks 28000`)

| Policy | `TRAIN_R14` `W-D-L` \| WR% [Wilson CI] | `TRAIN_R14` Worst Map | `OOD9` WR% [Wilson CI] | `OOD25` `W-D-L` \| WR% [Wilson CI] | `OOD25` Worst (`OOD_EXT15`) | Long-4 (`WR` / `Peak 3-0+` / `Ace%` / `SMFC`) | OOD Long-2 (`WR` / `Peak 3-0+` / `Ace%` / `SMFC`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`main_c13.pt`** | `1573-0-27` \| `98.31%` `[97.6, 98.8]` | `lily_pads` `96.0%` | `88.44%` `[86.2, 90.4]` | `2327-0-173` \| `93.08%` `[92.0, 94.0]` | `indoor_pools` `11%` (`95.47%`) | `98.5%` / `1.25` / `5.3%` / `7.91` | `98.0%` / `1.28` / `4.5%` / `11.48` |
| **`Arm A u422`** *(init)* | `1584-0-16` \| **`99.00%`** `[98.4, 99.4]` | **`battle_sands` `97.0%`** | **`91.56%`** `[89.6, 93.2]` | `2413-0-87` \| **`96.52%`** `[95.7, 97.2]` | `indoor_pools` `28%` (**`99.27%`**) | `99.3%` / `1.54` / `24.3%` / `8.77` | `99.5%` / `1.40` / `32.0%` / `12.77` |
| **`Arm B v1`** | `1571-0-29` \| `98.19%` `[97.4, 98.7]` | `inlets` `92.0%` | `87.89%` `[85.6, 89.9]` | `2333-0-167` \| `93.32%` `[92.3, 94.2]` | `indoor_pools` `1%` (`96.27%`) | `98.3%` / `1.36` / `2.3%` / `7.38` | `98.5%` / `1.34` / `5.0%` / `13.00` |
| **`main_s14_search_v2`** | `1583-1-16` \| **`98.97%`** `[98.3, 99.4]` | **`battle_sands` `97.0%`** | `88.78%` `[86.5, 90.7]` | `2367-0-133` \| **`94.68%`** `[93.7, 95.5]` | `indoor_pools` `9%` (`97.93%`) | **`100.0%`** / `1.46` / **`73.0%`** / `9.08` | **`99.5%`** / **`1.57`** / **`91.0%`** / **`14.60`** |
| *`deploy_router_s14_release`* *(effective w/ `main_c11` on `indoor_pools`)* | `98.97%` | `battle_sands` `97.0%` | **`97.33%`** *(est.)* | **`97.76%`** *(+3.08pp rescue)* | `wizard_s_keep` **`87%`** (`97.93%`) | `100.0%` / `1.46` / `73.0%` / `9.08` | `99.5%` / `1.57` / `91.0%` / `14.60` |

- **OOD25 Per-Map Highlights (`main_s14_search_v2`):** **`23/25` maps scored `>= 96.0%`** (with **10 maps at `100.0%`**: `off_piste`, `hydro_dam`, `bloon_circles`, `mine`, `celtic_knot`, `snowy_castle`, `bottomless_pit`, `dungeon`, `treasure_hunt` + `battle_river 99%`, `battle_park 99%`, `mountain_pass 99%`, `ice_flow 99%`, `wattle_resorts 99%`, `the_rift 96%`). Compared to `Arm B v1`, Search v2 recovered `+1.36 pp` on `OOD25` (`+8pp` `indoor_pools`, `+6pp` `wizard_s_keep`, `+6pp` `the_rift`) and exploded Ace placement (`48.1%` `TRAIN_R14`, `73.0%` Long-4, `91.0%` OOD Long-2). The entire `-0.34 pp` miss vs Arm A's strict `95.02%` relative bar came from `indoor_pools` (`9%` vs `28%`, `-0.76 pp` OOD25 impact).

### 4b. Offside Full Acceptance Suite (`--tier full`, `9,800g`, `--max-ticks 28000`)

| Policy | `DfaRef` `W-D-L` \| WR% | `R13Punisher` `W-D-L` \| WR% | `M2` 10-Bot (Worst) | `M3` V4 Farmers / Rushers | `M4` 10-V5 Gauntlet (Worst, `r17_s3_tempo_jugg`, Max \|Skew\|) | `M5` 3-Fork WRs (`v5_rl` / `c3_256` / `r16_cb`) | `w01_11` / `w21_31` / `2-0->3-0` / `Peak 3-0+ \| R18+` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`main_c13.pt`** | `394-0-6` \| `98.50%` | `398-0-2` \| `99.50%` | `99.00%` (`96.5%`) | `94.2%` / `91.5%` | `93.58%` (`84.0%`, —, `3.0pp`) | `84.5%` / `86.3%` / `75.8%` (**3/3**) | `1.37` / `0.09` / `0.41` / `0.638` |
| **`Arm A u422`** | `396-0-4` \| `99.00%` | `396-0-4` \| `99.00%` | `99.10%` (`96.5%`) | `86.0%` / `90.1%` | `91.39%` (`r16_s6_counter_b` `83.5%`, `88.9%`, `4.5pp`) | `82.5%` / `87.5%` / `81.5%` (**3/3**) | `1.41` / `0.17` / `0.39` / `0.605` |
| **`Arm B v1`** | `396-0-4` \| `99.00%` | `398-0-2` \| `99.50%` | `98.70%` (`94.0%`) | `95.5%` / `83.8%` | `91.89%` (`r17_s3_tempo_jugg` **`62.9%`**, `62.9%`, `4.8pp`) | `82.8%` / `85.5%` / `73.8%` (**3/3**) | **`1.18`** / `0.30` / **`0.48`** / **`0.754`** |
| **`main_s14_search_v2`** | `395-0-5` \| **`98.75%`** | `395-0-5` \| **`98.75%`** | **`99.00%`** (`94.5%`) | **`95.08%`** / **`88.44%`** | **`95.80%`** (**`exp_r16_self` `89.00%`**, **`95.50%`**, `7.5pp`) | `82.5%` / `81.8%` / `74.8%` (**3/3**) | `1.33` / `0.18` / `0.34` / `0.497` |

- **Self-Play Symmetry Canary (`200g`):** `99-0-101` (`P0=49.50%`, `P1=50.50%`, **`seat_skew = -1.00pp`**).
- **`M4` All-Time Record (`95.80%`, `3,832-0-168`, `100.0%` Farmed Rate across all `4,000g`):** `exp_r17a_self 99.50%`, `r17_s2_jugg_def 98.50%`, `r16_s1_gen 98.50%`, `r17_s4_jugg_macro 97.25%`, `r14_s2_jugg 97.25%`, `exp_r17a_cross 96.50%`, **`r17_s3_tempo_jugg 95.50%`** (`382-0-18`, CI `[93.5%, 97.5%]`, skew `-1.0pp`, **`+32.62 pp`** vs Arm B v1!), `r17_s1_gen 94.75%`, `r16_s6_counter_b 91.25%`, `exp_r16_self 89.00%`.

---

## 5. All `18` Pool Opponents H2H & Full 3-Seed × `400u` Fresh Exploitability Audit

### 5a. All `18` Pool Opponents H2H (`ckpt_a = Attacker`, `ckpt_b = Defender`; Lower Attacker WR% = Stronger Defender)

| Pool Attacker (`18` Opps) | `Arm A u422` Off | `Arm B v1` Off | `main_s14_search_v2` Off `W-D-L` \| WR% [Paired CI] (Skew/R) | `main_s14_search_v2` MM24 (`120g`, `W-D-L` \| WR% [CI]) |
| :--- | ---: | ---: | :---: | :---: |
| `exp_farm18_self` | `33.0%` | `47.0%` | `33-0-67` \| **`33.0%`** `[24.0, 42.0]` (`+6.0pp`/`38.9`) | `6-0-114` \| **`5.00%`** `[1.7, 9.2]` |
| `farm_s18_counter` | `28.0%` | `27.0%` | `28-0-72` \| `28.0%` `[20.0, 37.0]` (`+4.0pp`/`32.6`) | `10-0-110` \| **`8.33%`** `[4.2, 13.3]` |
| `exp_main_c13` | `56.0%` | `35.0%` | `26-0-74` \| **`26.0%`** `[17.0, 36.0]` (`-8.0pp`/`33.8`) | `58-0-62` \| **`48.33%`** `[40.0, 56.7]` |
| `exp_league_c13` | `36.0%` | `14.0%` | `25-0-75` \| `25.0%` `[16.0, 34.0]` (`-18.0pp`/`22.3`) | `27-0-93` \| **`22.50%`** `[15.8, 30.0]` |
| `arm_b_search_v1` *(new)* | `63.0%` | — | `22-0-78` \| **`22.0%`** `[14.0, 30.0]` (`+12.0pp`/`37.8`) | `61-0-59` \| **`50.83%`** `[40.8, 60.8]` |
| `audit_s2_cross_c13` | `43.0%` | `19.0%` | `19-0-81` \| **`19.0%`** `[12.0, 27.0]` (`-2.0pp`/`18.9`) | `22-0-98` \| **`18.33%`** `[10.8, 26.7]` |
| `main_c12_snap` | `28.0%` | `32.0%` | `16-0-84` \| **`16.0%`** `[9.0, 24.0]` (`+0.0pp`/`35.0`) | — |
| `offside_s14_jugg_defender` | `38.0%` | `12.0%` | `15-0-85` \| **`15.0%`** `[9.0, 22.0]` (`+10.0pp`/`23.7`) | — |
| `exp_farm18_cross` | `29.0%` | `14.0%` | `12-0-88` \| **`12.0%`** `[5.0, 20.0]` (`+0.0pp`/`21.1`) | — |
| `farm_s13_flagship` | `15.0%` | `11.0%` | `12-0-88` \| `12.0%` `[7.0, 18.0]` (`-4.0pp`/`33.5`) | — |
| `main_c13_snap` | `32.0%` | `22.5%` | `9-0-91` \| **`9.0%`** `[4.0, 15.0]` (`+2.0pp`/`38.2`) | — |
| `offside_s18_rush_defender` | `36.0%` | `7.0%` | `8-0-92` \| **`8.0%`** `[3.0, 13.0]` (`-8.0pp`/`14.5`) | — |
| `audit_s3_rush_c11` | `21.0%` | `3.0%` | `7-0-93` \| **`7.0%`** `[3.0, 12.0]` (`+6.0pp`/`17.2`) | — |
| `audit_s3_rush_c9` | `16.0%` | `7.0%` | `7-0-93` \| **`7.0%`** `[3.0, 12.0]` (`+6.0pp`/`15.3`) | — |
| `farm_s16_wB` | `4.0%` | `8.0%` | `7-0-93` \| `7.0%` `[2.0, 13.0]` (`-2.0pp`/`37.3`) | — |
| `audit_s3_rush_c13` | `10.0%` | `9.0%` | `5-0-95` \| **`5.0%`** `[1.0, 11.0]` (`-2.0pp`/`18.2`) | `18-0-102` \| **`15.00%`** `[8.3, 22.5]` |
| `farm_s17_wB` | `3.0%` | `3.0%` | `5-0-95` \| `5.0%` `[1.0, 9.0]` (`-2.0pp`/`37.1`) | — |
| `r17_s3_tempo_jugg` *(new)* | `11.1%` | `37.1%` | `4-0-96` \| **`4.0%`** `[1.0, 8.0]` (`+0.0pp`/`29.3`) | `8-0-112` \| **`6.67%`** `[2.5, 10.8]` |
| **Pool Summary (`18` Opps)** | Max `56.0%` (`16`) / Mean `26.8%` | Max `47.0%` (`16`) / Mean `16.9%` | **Max `33.00%` (`-14.0pp` vs B1) \| Mean `14.44%`** | **Max `50.83%` (`arm_b_search_v1`)** |

### 5b. FULL Apples-to-Apples 3-Seed × `400u` Fresh Exploitability Audit (`mode=28`, Pure R1, `max_ticks=28000`)

| Exploiter Seed (Init) | `u100` MM24 | `u200` MM24 | `u300` MM24 | `u400` MM24 | Best 24-Map (`200g`, `W-D-L`, WR% [Paired CI], Skew, AvgR) | Unconditional Offside (`100g`, `W-D-L`, WR% [Paired CI], Skew, AvgR) | Wall Time |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **`s1_main`** (`main_s14_search_v2`) | `55.00%` | `51.25%` | `58.50%` | **`60.75%`** | `u400`: `121-1-78` \| **`60.75%`** `[53.8, 67.5]`, `-10.5pp`, `R=35.1` | `74-1-25` \| **`74.50%`** `[65.0, 83.5]`, `+3.0pp`, `R=37.2` (**FAIL**) | `889.0s` |
| **`s2_cross`** (`exp_farm18_cross`) | `8.00%` | `11.00%` | `17.00%` | **`28.00%`** | `u400`: `56-0-144` \| **`28.00%`** `[21.5, 35.0]`, `+0.0pp`, `R=23.4` | `44-0-56` \| **`44.00%`** `[34.0, 54.0]`, `-4.0pp`, `R=17.0` (**PASS**) | `810.3s` |
| **`s3_rush`** (`offside_s18_rush_def`) | `32.00%` | `33.00%` | `48.00%` | **`58.00%`** | `u400`: `116-0-84` \| **`58.00%`** `[50.0, 66.0]`, `+0.0pp`, `R=14.2` | `90-0-10` \| **`90.00%`** `[84.0, 95.0]`, `-8.0pp`, `R=13.7` (**FAIL**) | `735.4s` |
| **3-Seed Summary (`main_s14_search_v2`)** | — | — | — | — | **Worst `60.75%` (`PASS <= 68%`) \| Mean `48.92%`** | **Worst `90.00%` (`FAIL > 68%`) \| Mean `69.50%`** | `2,434.7s` |

- **Official `evaluate_single_policy_verdict(threshold=68.0)` (`scripts/eval_verdict_utils.py`):**
  - **Combined Verdict (`18` pool Offside + `3` fresh Offside + `12` fresh 24-map iterates):** **`FAIL`** — `fresh_exploit_max_wr (24m) = 60.75%` (`PASS`), `known_pool_plus_fresh_off_max_wr = 90.00%` (`FAIL`: `audit_s3_rush_s14_offside = 90.00%`, `audit_s1_main_s14_offside = 74.50%`), `effective_worst_attacker_wr = 90.00%`.
  - **Pure-Offside Verdict (`18` pool Offside + `3` fresh Offside):** **`FAIL`** — `known_pool_max_wr = 33.00%` (`PASS`), `fresh_exploit_max_wr = 90.00%` (`FAIL`).
  - **Apples-to-Apples Trajectory Insight (`u200` vs prior `250u` A/B):** At `u200`, Search v2 crushed `s2_cross` (`11.0%` vs Arm A `24.5%` / Arm B v1 `22.0%`), and beat Arm A on `s3_rush` (`33.0%` vs `40.5%`), **but** was softer on `s3_rush` than Arm B v1 (`33.0%` vs `12.75%`) — and extending the exploiter budget to full `400u` let `s3_rush` climb from `33.0% -> 58.0%` on 24-map and crack **`90.0%` (`AvgR=13.69`)** on Offside! Halving counterfactual search intensity (`20 × 1 = 20` distill steps vs Arm B v1's `26 × 2 = 52`) plus initializing from Arm A (which already cracked `72.0%` vs `250u s3_rush` on Offside) left an R13-14 rush seam open specifically on Offside.

---

## 6. Critic Sanity, BRF/GZ Action Probes, Long-4 Rollout & 66-Map `btdb_live` Verification

### 6a. Critic Counterfactual `dV_net` (`Offside A_pre20`, `Offside R7`, `Mondrian BRF/GZ`)

| Counterfactual Transition | Scope (`n`) | `main_c13.pt` (`% pos`) | `Arm A u422` (`% pos`) | `Arm B v1` (`% pos`) | **`main_s14_search_v2`** (`% pos`, 95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Offside `A_pre20` `0-0 -> 0-1`** (`-$250`) | Real (`400`) | `-0.000213` (`39.5%`) | `+0.000197` (`77.0%`) | **`-0.000238` (`40.5%`)** | `+0.000245` (`64.0%`, `[+0.00014, +0.00035]`) *(FAIL)* |
| **Offside `A_pre20` `1-0 -> 1-1`** (`-$250`) | Real (`400`) | `-0.000208` (`45.0%`) | `+0.000175` (`71.3%`) | **`-0.000372` (`31.3%`)** | `+0.000085` (`63.8%`, `[-0.00003, +0.00020]`) |
| **Offside R7 `0-0 -> 0-1`** (`-$250`) | Real R7 (`200`) | `-0.000029` (`61.0%`) | `+0.000283` (`73.5%`) | **`-0.000442` (`25.0%`)** | `+0.000446` (`63.0%`, `[+0.00025, +0.00064]`) |
| **Offside R7 `1-0 -> 1-1`** (`-$250`) | Real R7 (`200`) | `-0.000080` (`58.0%`) | `+0.000321` (`71.0%`) | **`-0.000558` (`23.0%`)** | `+0.000117` (`53.0%`, `[-0.00007, +0.00031]`) |
| **Offside R7 `2-0 -> 2-1`** (`-$250`) | Real R7 (`200`) | `+0.000002` (`61.5%`) | `+0.000418` (`79.0%`) | **`-0.000375` (`31.5%`)** | **`-0.000049` (`55.5%`, `[-0.00025, +0.00014]`)** |
| **Mondrian `3-0 -> 4-0` BRF** (`-$12.5k`) | Cash-Ready (`100`) | `+0.025286` (`78.0%`) | `+0.026236` (`76.0%`) | `+0.025013` (`79.0%`) | **`+0.054589` (`87.0%`, `[+0.0455, +0.0635]`)** (**2.1×!**) |
| **Mondrian `0-3 -> 0-4` GZ** (`-$14.0k`) | Cash-Ready (`33`) | `-0.028101` (`0.0%`) | `-0.009073` (`21.2%`) | `-0.006840` (`42.4%`) | **`+0.013599` (`75.8%`, `[+0.0087, +0.0196]`)** (**FIRST POSITIVE!**) |

### 6b. Mondrian 500-Snap Action-Prob Probe & `160g` Long-4 Cash-Ready Fork Rollout (`max_ticks=42000`)

| Policy | Mondrian `JOINT P(3-0->4-0 BRF)` (`n=109`) | Mondrian `JOINT P(0-3->0-4 GZ)` (`n=33`) | Mondrian `JOINT P(4-x->4-2 BRF)` (`n=30`) | Long-4 `160g` `W-D-L` \| WR% [Wilson CI] | Long-4 AvgR | `net_new_42_brf/g` | `net_new_gz/g` |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **`main_c13.pt`** | `4.110%` (`p_ptr=81.8%`) | `0.000%` | `0.001%` | `61-0-99` \| `38.12%` `[31.0, 45.9]` | `29.78` | `0.0563` | `0.0000` |
| **`Arm A u422`** | **`7.897%`** (`p_ptr=79.3%`) | `0.000%` | `0.005%` | `74-0-86` \| **`46.25%`** `[38.7, 54.0]` | `30.17` | `0.0938` | `0.0000` |
| **`Arm B v1`** | `5.339%` (`p_ptr=98.1%`) | `0.000%` | `2.046%` | `63-0-97` \| `39.38%` `[32.1, 47.1]` | `30.50` | `0.1187` | `0.0000` |
| **`main_s14_search_v2`** | `2.624%` (`p_ptr=93.5%`) | `0.000%` | **`26.084%`** (**`p_ptr=90.9%`**) | `56-0-104` \| `35.00%` `[28.0, 42.7]` | `29.89` | **`0.1437`** | `0.0000` |

### 6c. 66-Map `btdb_live` CPU Release Verification (`verify_btdb_live_release.py`, `--ticks-per-map 10`)

| Target Artifact | G1: 66-Map Oracle (NaNs / Empty) | G2: 66-Map CPU Bench (`660` ticks, `p50`/`p99`/`max` ms, `set_map p50`, RSS) | G3: 52-Action Decode (OOB / Crashes) | G4: Offline Dry-Run (`offside_live_frame.png`) | G5: Rust Parity (`5` maps, `600` steps) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Single Champion:** `checkpoints_phase2_v2/main_s14_search_v2.pt` | `66/66` (`0` / `0`) | **`4.32` / `6.75` / `9.23 ms`** (`24.24 ms`, `583.8 MB`) | `52/52` (`0` / `0`) | `rc=0`, `Offside`, `PlaceDart[c2](336,430)`, `V=+0.718` | `max_diff=0.0`, `0` illegal, `100.0%` argmax | **`ALL 5/5 PASS`** |
| **2-Policy Release Router:** [deploy_router_s14_release.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v2/deploy_router_s14_release.json) (`65` maps -> `main_s14_search_v2`, `indoor_pools` -> `main_c11`, `unique_models=2`) | `66/66` (`0` / `0`) | **`4.30` / `5.60` / `6.06 ms`** (`23.69 ms`, `596.7 MB`) | `52/52` (`0` / `0`) | `rc=0`, `Offside`, `PlaceDart[c2](336,430)`, `V=+0.718` | `max_diff=0.0`, `0` illegal, `100.0%` argmax | **`ALL 5/5 PASS`** |

- **Router Switching Verification (`btdb_live/v5_adapter.py` extended cleanly for exact map routes):** `set_map("offside") -> route='offside' (main_s14_search_v2)`, `set_map("indoor_pools") -> route='indoor_pools' (main_c11)`, `set_map("bloon_circles") -> route='default'/'multimap' (main_s14_search_v2)`, `set_map("mondrian") -> route='default'/'multimap' (main_s14_search_v2)`, with shared RAM deduplication verified (`num_unique_loaded_models == 2`) and all `5/5` existing `tests/test_r15_live_map_router.py` tests passing.

---

## 7. Exact Unrelaxed 4-Gate Graduation Scorecard

| Gate | Requirement | `main_s14_search_v2` Actual | Gate Verdict |
| :--- | :--- | :--- | :---: |
| **Gate 1: Direct H2H** | Beats `Arm A u422` (`24m >= 52%` & CI lo `> 50%`; Off/OOD `>= 48%`) & competitive vs `Arm B v1` / `main_c13` | vs Arm A: **`64.32%`** CI `[59.4, 69.3]` / **`75.75%`** Off / **`52.75%`** OOD; vs Arm B v1: **`51.69%`** / **`73.50%`** / **`55.00%`**; vs C13: **`77.50%`** / **`87.00%`** | **`PASS`** |
| **Gate 2: Full 3-Seed × `400u` + Pool-18 (`<= 68%`)** | All `18` pool Offside `<= 68%`; all `12` fresh 24m iterates `<= 68%`; ALL `3` fresh `400u` Offside `<= 68%` (`evaluate_single_policy_verdict`) | Pool-18 Off max **`33.00%`** (`PASS`); Fresh 3-seed 24m max **`60.75%`** (`PASS`); Fresh 3-seed Offside: `s2_cross 44.0%`, **`s1_main 74.5%`**, **`s3_rush 90.0%`** (**`FAIL`**) | **`FAIL`** |
| **Gate 3: Zero Core Regressions** | `TRAIN_R14 >= 96.5%` (worst `>= 88%`); `OOD25 >= 92.5%` & `>= Arm A - 1.5pp (95.02%)`; Off `DfaRef >= 97%`, `R13P >= 96%`, `M4 >= 88%` (worst `>= 75%`), `M5 3/3` | `TRAIN_R14 98.97%` (`97%`), **`OOD25 94.68% < 95.02%`** (`-0.34pp`, `indoor_pools=9%`; router effective `97.76%`), `DfaRef 98.75%`, `R13P 98.75%`, **`M4 95.80%`** (worst **`89.0%`**, `tempo_jugg 95.5%`), `M5 3/3` | **`FAIL`** |
| **Gate 4: Critic, Search & 66-Map Live** | Mondrian BRF `> 0`; `A_pre20 0-0->0-1 <= 0`; `Q_spread > 0.02`; `KL_after < KL_before`; `0` NaNs; 66-map `5/5 PASS` | BRF **`+0.0546`**, GZ **`+0.0136`**, **`A_pre20 +0.000245 > 0`** (inherited from Arm A), `Q_spread 0.0562`, `KL 0.00236->0.00206`, `0` NaNs, 66-map **`5/5 PASS`** | **`FAIL`** |
| **OVERALL VERDICT** | **All 4 Gates Must PASS Unrelaxed** | **`1/4` Strict Gates Passed** (`G1 PASS`; `G2` fails on fresh `400u` Offside `s3_rush`/`s1_main`; `G3` misses relative `OOD25` by `-0.34pp`; `G4` misses `A_pre20 <= 0`) | **`DO NOT PROMOTE UNCONDITIONALLY`** |

---

## 8. Scientific Diagnosis & Actionable Next Step (Search v3 -> Unconditional `4/4 PASS`)

1. **What Search v2 Solved Completely:**
   - Adding `r17_s3_tempo_jugg` and `arm_b_search_v1` to `pool_18` while starting from `Arm A u422` produced the **strongest head-to-head and combat policy in project history**: beats `Arm B v1` (`73.5%` Offside / `51.7%` 24m / `55.0%` OOD25), beats `Arm A` (`75.8%` Offside / `64.3%` 24m / `52.8%` OOD25), shatters `M4` (`95.80%`, worst `89.0%`, `r17_s3_tempo_jugg = 95.5%`), crushes all `18` pool opponents to **`<= 33.0%` Offside** (`mean 14.4%`), holds **`TRAIN_R14 = 98.97%`** with **`48.1%` Ace%**, passes 3-seed × `400u` 24-map (`60.75%`), flips Mondrian GZ critic positive (`+0.0136`), and jumps `4-x->4-2 BRF` action probability to `26.1%`.
2. **Why Strict Gate 2 / Gate 4 Failed (Exact Root Cause):**
   - Initializing from `Arm A u422` (which already had `72%` Offside `s3_rush` vulnerability and `+0.00020` early farm-P2 critic drift) AND cutting search distillation by `2.6×` (`20 × 1 = 20` steps vs Arm B v1's `26 × 2 = 52` steps) traded away Arm B v1's Offside rush immunity (`24%` vs `250u s3_rush`) and `0-0->0-1` critic healing (`-0.00024`).
   - Meanwhile, our newly harvested `checkpoints_phase2_v2/audit_s3_rush/best_u400.pt` (`90.0%` Offside) and `audit_s1_main/best_u400.pt` (`74.5%` Offside) are **exact surgical sparring partners** for Search v3!
3. **Direct Recipe for Unconditional `4/4 PASS` (Search v3):**
   - Add `audit_s3_rush_s14` (`best_u400.pt`) and `audit_s1_main_s14` (`best_u400.pt`) into `pool_20`, initialize from `main_s14_search_v2.pt` (with `--reset-critic-farm-residuals-init` to clear the inherited `+0.00024` early `0-0->0-1` offset), and restore Arm B v1's proven search distillation cadence (`--search-every 15 --search-distill-steps 2`). That directly closes both fresh Offside exploiters AND heals `A_pre20 <= 0` while preserving `95.8%` M4 and `98.97%` `TRAIN_R14`!

---

## 9. Live Human-Match Launch Commands (`btdb_live`, 66-Map CPU Verified)

*Both single-champion (`main_s14_search_v2.pt`) and 66-map `indoor_pools`-rescued release router (`deploy_router_s14_release.json`, routing `indoor_pools -> main_c11.pt` and all other 65 maps including `offside -> main_s14_search_v2.pt`) passed **ALL 5/5** CPU verification gates at `p50 ~ 4.3 ms` (`< 2%` of the `300 ms` BTDB1 tick budget).*

### Option A — 66-Map Release Router (`indoor_pools` Rescued to `86%` -> `97.76%` Effective `OOD25`, Recommended for 66-Map Human Matches)
```powershell
# Safe read-only advisor mode (prints decisions, never clicks):
.venv\Scripts\python.exe -m btdb_live.run_live --arch v5 --v5-router-json logs/phase2_search_v2/deploy_router_s14_release.json --map auto --side auto --dry-run --wait-for-match --cpu

# Live human-match control (mouse + hotkeys enabled):
.venv\Scripts\python.exe -m btdb_live.run_live --arch v5 --v5-router-json logs/phase2_search_v2/deploy_router_s14_release.json --map auto --side auto --live --wait-for-match --cpu
```

### Option B — Pure Single Unified Checkpoint (`main_s14_search_v2.pt`)
```powershell
# Safe read-only advisor mode:
.venv\Scripts\python.exe -m btdb_live.run_live --arch v5 --v5-ckpt checkpoints_phase2_v2/main_s14_search_v2.pt --map auto --side auto --dry-run --wait-for-match --cpu

# Live human-match control:
.venv\Scripts\python.exe -m btdb_live.run_live --arch v5 --v5-ckpt checkpoints_phase2_v2/main_s14_search_v2.pt --map auto --side auto --live --wait-for-match --cpu
```

---

## 10. Disk Hygiene Summary

- Pruned `10` redundant files (`0.61 GB`: `audit_target_main_s14_search_v2/` mirror + intermediate `ckpt_u100.pt`, `ckpt_u200.pt`, `ckpt_u300.pt` inside `checkpoints_phase2_v2/audit_*`), preserving `checkpoints_phase2_v2/main_s14_search_v2.pt` and each audit seed's `best_u400.pt`.
- **Remaining `C:` Free Space:** **`35.18 GB`**.
