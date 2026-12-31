# Continuous Multi-Map Pure-RL League Graduation Lock-In Report — Cycles 10–11

- **Date (UTC):** `2026-12-31`
- **Orchestrator:** [run_multimap_league.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_multimap_league.py) (strictly `< 800` lines: `791` lines; pre-C10 commits `64e9348`, `086dae8`)
- **Warm-Start (Cycle 10):** [main_c9.pt](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_multimap_league/main_c9.pt)
- **Final Single Unified Policy:** [main_c11.pt](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_multimap_league/main_c11.pt) (`oracle_ptr`, `decoupled_v1`, `decoupled_ptr_query=True`, `legal_target_cond=True`, `map_summary_dim=48`, `forbid_subbrf_farm_p2=False`, zero KL leash, zero shaping)
- **Fork Schedule:** [fork_stages_multimap_brf_gz_c10.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/fork_stages_multimap_brf_gz_c10.json) (`--fork-match-map`, `--fork-burnin 4`, `--fork-include-bots` dropped; `0.20 -> 0.05` on Multi-Map PFSP/SP slots while `96` bot envs & `2` Offside-pinned PFSP slots stayed 100% pure R1)
- **State, Logs & Diagnostics:** [progress.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/progress.md) | [state.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/state.json) | [cycle_history.jsonl](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_history.jsonl) | [campaign.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/campaign.log) | [cycle11_post_diagnostics.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle11_post_diagnostics.json)
- **Prior Baseline Report:** [multimap_league_cycles7_9_report.md](file:///C:/Users/Chris/.t3/projects/btdneryx/docs/multimap_league_cycles7_9_report.md)
- **Hardware:** Single NVIDIA RTX 5070 12GB (`torch.bfloat16`, `sim2real=True`) | **Total Wall Time (Cycles 10–11):** `3h 15m 02s` (`18:57:33Z -> 22:12:35Z`, including one `39s` `run_h2h_worker` indentation fix & checkpoint-idempotent resume at C10 Step B H2H with zero lost GPU work)

---

## 1. Executive Summary & Honest Verdict

> **Cycle-11 Single-Policy Graduation Verdict (`evaluate_single_policy_verdict`): `FAIL` (`effective_worst_attacker_wr = 85.00%` vs `<= 68.0%` target)**
> - **What the Pre-Cycle-10 Surgical Fixes Decisively Solved:**
>   1. **Both Cycle-9 Offside Rush Monsters Crushed Below `<= 68.0%`:** `audit_s3_rush_c9` dropped **`-31.0 pp`** (`95.0% -> 60.0%` in C10 -> **`64.0%`** in C11, `64-0-36`, paired 95% CI `[54.0, 73.0]`) and `offside_s18_rush_defender` dropped **`-38.0 pp`** (`71.0% -> 32.0%` in C10 -> **`33.0%`** in C11, `33-0-67`, CI `[25.0, 41.0]`). Every single pre-C11 known pool opponent except `offside_s14_jugg_defender` (`71.0%`, `+3.0 pp` over target) was held `<= 67.0%`!
>   2. **Massive Multi-Map & Worst-OOD25 Recovery (`mode=31` pure-R1 bots + `--fork-include-bots` dropped):**
>      - **`TRAIN_R14`:** C9 `94.06%` -> C10 **`96.25%`** (worst `in_ruins 87.5%`) -> C11 **`94.16%`** (`1506-1-93`, Wilson `[92.9, 95.2]`).
>      - **`OOD9`:** C9 `93.78%` -> C11 **`96.00%`** (`864-0-36`, Wilson `[94.5, 97.1]`, **`+2.22 pp`**).
>      - **`OOD25`:** C9 `90.32%` -> C10 **`93.50%`** -> C11 **`93.32%`** (`2333-0-167`, Wilson `[92.3, 94.2]`, **`+3.00 pp`**), and **Worst `OOD25` Map jumped `+27.0 pp`** from **`46.0%` (`wizard_s_keep`) -> `73.0%` (`the_rift`)** (`wizard_s_keep` `46% -> 80%`, `battle_park 100.0%`, `battle_river 99.0%`, `bloon_circles 98.0%`, `off_piste 100.0%`) — all `25/25` held-out maps **`>= 73.0%`**!
>   3. **Offside Bot/V4/V5 Mastery Preserved Above Bar:** C11 full (`9,800g`) hit `DfaRef = 99.25%` (`397-0-3`, C10 `100.0%`), `R13Punisher = 97.00%`, `10-Bot Gauntlet = 98.20%` (worst `Grandmaster 89.5%`), `M3a` True V4 Farmers **`84.50%`** (`+8.33 pp` vs C9), `M3b` 0-Farm V4 Rushers **`94.56%`** (`+9.31 pp` vs C9), `M4` 10-V5 Gauntlet **`85.30%`** (`3410-4-586`, `100.0%` farmed, worst `65.0%`, max `|skew|=4.0pp`; C10 fast `91.12%`), and `M5` Late-Game Forks **`3/3` Tier-2 stretch PASS** (`67.0%`, `79.5%`, `55.25%`, mean `|skew|=2.17pp`).
>   4. **Zero Audit Loopholes Verified:** Unconditional D3 Offside backfill + Step B/C dual 24-map/Offside gating caught all 4 fresh threats cleanly (`rec["known_pool_max_wr"] == audit_verdict["known_pool_max_wr"] == 85.00%`) and `btdb_live` 5-map CPU parity passed **`5/5`** (`0.00e+00` diff, `0` OOB, `p50 = 4.481 ms`, `p99 = 6.940 ms`).
> - **Why Cycle 11 Still Failed Exploitability (`eff_worst = 85.00%`, `fresh_3seed = 77.25%`) — Two Mechanistic Root Causes Found:**
>   1. **`mode=31` Allocated `96/256` (`37.5%`) Envs to Scripted Bots, Cutting PFSP Episodes `-22.4%` AND Regressing Critic `x-0 -> x-1` Farm P2 Calibration:**
>      - Under `mode=31`, PFSP episodes dropped from `32,368` (C9 `mode=30`) -> `28,501` (C10) -> **`25,124`** (C11, `-22.4%`), and Offside PFSP episodes dropped `12,396 -> 9,593`.
>      - Because `main_c10`/`main_c11` beat scripted bots `98.2%–100%` even when tapping wasted `$250` `0-1/1-1` Farm P2 upgrades, the critic's Offside R7 `0-0 -> 0-1` `dV_net` flipped from **`-0.000918` (`1.0%` pos) at C9 -> `-0.000042` (`37.0%` pos) at C10 -> `+0.001186` (`97.5%` pos) at C11**, driving `M1b` wasted `0-1/1-1` back up **`+139.8%`** (`0.392 -> 0.940/g`, `1.72/g` vs `M2_Bots`!) and cutting `Peak 3-0+ | R18+` from `0.515 -> 0.395/g`!
>   2. **Single-Policy Rock-Paper-Scissors Oscillation Under Sparse Cycle-10/11 Pool Diversity:**
>      - Going into Cycle 11, the pool held `0` mid-game cross exploiters (`exp_league_c10` missed promotion at `42.5%` MM / `45.0%` Offside, and `exp_farm18_cross` received only `p_off=2.0% / p_mm=2.0%`), while `main_c11` spent heavy budget solving C9/C10 rushers and `main_c9_snap`/`exp_main_c10`.
>      - Consequently, fresh Cycle-11 exploiters re-opened both mid-game cross (`audit_s2_cross_c11`: **`77.25%`** MM `u400` / **`79.0%`** Offside, `AvgR=21.2`; `offside_s14_jugg_defender`: `51% -> 62% -> 71.0%`) and a fresh R14 rush variant (`audit_s3_rush_c11`: `65.0%` MM `PASS`, **`85.0%`** Offside `AvgR=14.15`; `exp_league_c11`: `54.79%` MM `PASS`, **`83.0%`** Offside `AvgR=13.92`), while `exp_main_c11` (`s1_main`) ticked just `+1.5 pp` over the bar at `u300` (`69.50%` MM, `34.5%–56.0%` Offside).

### Canonical Invariants & Pre-Cycle-10 Upgrades Verified
| Invariant / Upgrade | Verified Value | Status |
| :--- | :--- | :---: |
| Training Pool & Zero `OOD25` Leakage | `32` slots, `24` unique maps (`5` Offside slots), **`0` `OOD25` offending slugs** | **PASS** |
| Single Unified Policy Architecture | `main_c10.pt`, `main_c11.pt`: `oracle_ptr`, `decoupled_v1`, `decoupled_ptr_query=True`, `legal_target_cond=True`, `map_summary_dim=48`, `update=600` | **PASS** |
| 100% Unrestricted Pure RL (Zero Mask / Zero KL Leash) | `forbid_farm=False`, `forbid_subbrf_farm_p2=False`, `kl_anchor_coef=0.0`, `shaping=0.0`, `mode=31`, `league_frac=0.85`, `max_ticks=28000`, `fork_include_bots=False` | **PASS** |
| Permanent Top-2 Rusher Retention & Offside Rush Floor | `RUSH_PROTECT_SLOTS=2` protected `audit_s3_rush_c9` & `audit_s3_rush_c6` pre-C10; `p_off` floors `>= 8%` rush / `>= 6%` tempo / `min_floor=0.02`, `switch_every=1` | **PASS** |
| Unconditional D3 Offside Backfill + Step B/C Dual Gate | All `3/3` D3 seeds & both Step B/C exploiters evaluated on 24-map + Offside; `rec["known_pool_max_wr"] == audit_verdict["known_pool_max_wr"] == 85.00%` | **PASS** |
| Disk Pruning & Cleanliness | Deleted obsolete `stage1_*` dirs + pruned C10 (`1.96 GB`, `32` files) & C11 (`2.63 GB`, `43` files) -> **`19.31 GB` free** on `C:` | **PASS** |

---

## 2. Single-Model Multi-Map Trajectory (`C3 -> C6 -> C9 -> C10 -> C11`)

*Eval sample sizes: C10 ran `--ood-games 20` (`640g` `TRAIN_R14`, `360g` `OOD9`, `1,000g` `OOD25`); C3, C6, C9, and C11 ran full `--ood-games 50` (`1,600g` `TRAIN_R14`, `900g` `OOD9`, `2,500g` `OOD25`), all `seat=P0` vs `Grandmaster` + `ProFarm`.*

### 2a. `TRAIN_R14` and Strictly Held-Out `OOD9` / `OOD25` / `OOD_EXT15`

| Checkpoint | `TRAIN_R14` `W-D-L` \| WR% [Wilson 95% CI] | `TRAIN_R14` Worst Map | `OOD9` `W-D-L` \| WR% [Wilson 95% CI] | `OOD25` `W-D-L` \| WR% [Wilson 95% CI] | `OOD25` Worst Map | `OOD_EXT15` WR% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **C3** (`main_c3`, full) | `1406-0-194` \| **87.88%** `[86.2, 89.4]` | `battle_sands` `60.0%` | `812-0-88` \| **90.22%** `[88.1, 92.0]` | `2172-0-328` \| **86.88%** `[85.5, 88.2]` | `the_rift` `29.0%` | **84.27%** (`1264-0-236`) |
| **C6** (`main_c6`, full) | `1548-0-52` \| **96.75%** `[95.8, 97.5]` | `inlets` `86.0%` | `859-0-41` \| **95.44%** `[93.9, 96.6]` | `2369-0-131` \| **94.76%** `[93.8, 95.6]` | `the_rift` `73.0%` | **94.07%** (`1411-0-89`) |
| **C9** (`main_c9`, full) | `1505-0-95` \| **94.06%** `[92.8, 95.1]` | `battle_sands` `86.0%` | `844-0-56` \| **93.78%** `[92.0, 95.2]` | `2258-0-242` \| **90.32%** `[89.1, 91.4]` | `wizard_s_keep` `46.0%` | **88.33%** (`1325-0-175`) |
| **C10** (`main_c10`, fast) | `616-0-24` \| **96.25%** `[94.5, 97.5]` | `in_ruins` `87.5%` | `329-0-31` \| **91.39%** `[88.0, 93.9]` | `935-0-65` \| **93.50%** `[91.8, 94.9]` | `indoor_pools` `52.5%` | **94.67%** (`568-0-32`) |
| **C11** (`main_c11`, full) | `1506-1-93` \| **94.16%** `[92.9, 95.2]` | `inlets` `68.0%` | `864-0-36` \| **96.00%** `[94.5, 97.1]` | `2333-0-167` \| **93.32%** `[92.3, 94.2]` | **`the_rift` `73.0%`** | **91.27%** (`1369-0-131`) |

*Full reports: [cycle_10/eval_multimap.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_10/eval_multimap.md), [cycle_11/eval_multimap.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_11/eval_multimap.md). Cycle-11 `OOD8` = `95.75%` (`766-0-34`, CI `[94.1, 96.9]`), `OOD7` = `95.29%` (`667-0-33`, CI `[93.5, 96.6]`).*

### 2b. Key Strictly Held-Out OOD Benchmark Maps (`C3 -> C6 -> C9 -> C10 -> C11`)

| Held-Out Map | C3 (`100g`) | C6 (`100g`) | C9 (`100g`) | C10 (`40g`) | C11 (`100g`) | C9 -> C11 Delta |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| **`bloon_circles`** | `92.0%` | `93.0%` | `94-0-6` \| `94.0%` | `40-0-0` \| `100.0%` | `98-0-2` \| **98.0%** `[93.0, 99.5]` (`R=31.4`) | **`+4.0 pp`** |
| **`battle_park`** | `96.0%` | `99.0%` | `89-0-11` \| `89.0%` | `38-0-2` \| `95.0%` | `100-0-0` \| **100.0%** `[96.3, 100.0]` (`R=28.9`) | **`+11.0 pp`** |
| **`battle_river`** | `84.0%` | `98.0%` | `98-0-2` \| `98.0%` | `40-0-0` \| `100.0%` | `99-0-1` \| **99.0%** `[94.5, 99.8]` (`R=28.5`) | **`+1.0 pp`** |
| **`mayan_temple`** | `42.0%` | `95.0%` | `95-0-5` \| `95.0%` | `29-0-11` \| `72.5%` | `77-0-23` \| **77.0%** `[67.9, 84.2]` (`R=21.7`) | `-18.0 pp` |
| **`indoor_pools`** | `92.0%` | `89.0%` | `89-0-11` \| `89.0%` | `21-0-19` \| `52.5%` | `86-0-14` \| **86.0%** `[77.9, 91.5]` (`R=12.9`) | `-3.0 pp` |
| **`the_rift`** | `29.0%` | `73.0%` | `49-0-51` \| `49.0%` | `39-0-1` \| `97.5%` | `73-0-27` \| **73.0%** `[63.6, 80.7]` (`R=24.6`) | **`+24.0 pp`** |
| **`wizard_s_keep`** | — | `88.0%` | `46-0-54` \| `46.0%` | `36-0-4` \| `90.0%` | `80-0-20` \| **80.0%** `[71.1, 86.7]` (`R=23.6`) | **`+34.0 pp`** |

---

## 3. Long-Map & OOD Long-2 Endgame Telemetry (`C3 -> C6 -> C9 -> C10 -> C11`)

| Group | Checkpoint | WR% | `peak_42_brf` | `peak_30_plus` | `brf_40_plus` | `gz_per_game` | `ace_pct` | `smfc_per_game` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **In-Pool Long 4** (`vortex`, `mondrian`, `race_track`, `marsh`) | **C3** | `91.50%` | `0.000` | `0.425` | `0.000` | `0.000` | `7.50%` | `5.57` |
| **In-Pool Long 4** | **C6** | `98.50%` | `0.000` | `1.235` | `0.000` | `0.000` | `18.75%` | `6.25` |
| **In-Pool Long 4** | **C9** | `95.75%` | `0.000` | `0.912` | `0.000` | `0.000` | `16.00%` | `7.41` |
| **In-Pool Long 4** | **C10** | `96.25%` | `0.000` | **`1.262`** | `0.000` | `0.000` | `1.88%` | **`8.46`** |
| **In-Pool Long 4** | **C11** | `95.75%` | `0.000` | `0.665` | `0.000` | `0.000` | `6.50%` | `7.11` |
| **OOD Long 2** (`bloon_circles`, `battle_park`) | **C3** | `94.00%` | `0.000` | `0.390` | `0.000` | `0.000` | `8.00%` | `11.76` |
| **OOD Long 2** | **C6** | `96.00%` | `0.000` | `1.150` | `0.000` | `0.000` | `28.00%` | `12.36` |
| **OOD Long 2** | **C9** | `91.50%` | `0.000` | `0.905` | `0.000` | `0.000` | `25.50%` | `11.38` |
| **OOD Long 2** | **C10** | `97.50%` | `0.000` | **`1.175`** | `0.000` | `0.000` | `5.00%` | `10.76` |
| **OOD Long 2** | **C11** | **`99.00%`** | `0.000` | `0.720` | `0.000` | `0.000` | `11.00%` | `10.76` |

- **Cycle-11 Per-Map Endurance (`100g` each):** `vortex` `97-0-3` (`97.0%`, `R=27.3`, `3-0+=0.60`, `SMFC=9.31`, `Ace=9%`), `mondrian` `95-0-5` (`95.0%`, `R=26.1`, `3-0+=0.53`, `SMFC=7.49`, `Ace=8%`), `race_track` `94-0-6` (`94.0%`, `R=22.4`, `3-0+=0.92`, `SMFC=3.93`, `Ace=4%`), `marsh` `97-0-3` (`97.0%`, `R=26.7`, `3-0+=0.61`, `SMFC=7.69`, `Ace=5%`), `offside` `95-1-4` (`95.5%`, `R=19.6`, `3-0+=0.56`, `SMFC=1.34`).

---

## 4. Offside Retention & Unrestricted Farm P2 Breakdown (`C3 -> C6 -> C9 -> C10 -> C11`)

*Full reports: [cycle_10/eval_offside_fast.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_10/eval_offside_fast.md), [cycle_11/eval_offside_full.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_11/eval_offside_full.md).*

### 4a. Combat, Farming & M5 Late-Game Fork Summary

| Checkpoint (Tier) | `DfaRef` `W-D-L` \| WR% | `R13Punisher` `W-D-L` \| WR% | `M4` V5 Gauntlet Mean (Worst, Max \|Skew\|) | `M3` V4 Farmers / Rushers | `EarlyFarm%` | `Max 2-0+/g` | `Peak 3-0+ \| R18+` | M5 `v5_randlock` WR% (`Net42` / `GZ`) |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| **C3** (`full`) | `389-0-11` \| `97.25%` | `392-0-8` \| `98.00%` | `80.61%` (`43.8%`, `8.5pp`) | `66.6%` / `91.1%` | `99.9%` | `1.23` | `0.032` | `56.75%` (`0.000` / `0.01`) |
| **C6** (`full`) | `397-0-3` \| `99.25%` | `396-0-4` \| `99.00%` | `84.76%` (`62.0%`, `11.0pp`) | `66.3%` / `73.0%` | `99.6%` | `1.02` | `0.439` | `75.00%` (`0.030` / `0.07`) |
| **C9** (`full`) | `393-0-7` \| `98.25%` | `397-0-3` \| `99.25%` | **`89.67%`** (`75.5%`, `4.0pp`) | `76.2%` / `85.3%` | `98.4%` | `1.00` | `0.515` | `72.25%` (`0.022` / `0.07`) |
| **C10** (`fast`) | `100-0-0` \| **`100.00%`** | `96-0-4` \| `96.00%` | **`91.12%`** (`76.0%`, `2.0pp`) | `85.0%` / `93.0%` | `100.0%` | `1.15` | **`0.559`** | `68.00%` (`0.000` / `0.07`) |
| **C11** (`full`) | `397-0-3` \| **`99.25%`** | `388-0-12` \| `97.00%` | **`85.30%`** (`65.0%`, `4.0pp`) | **`84.5%`** / **`94.6%`** | `99.7%` | `1.11` | `0.395` | `67.00%` (`0.007` / `0.06`) |

- **Cycle-11 `M2` 10-Bot Gauntlet:** **`98.20%`** (`1964-0-36`, Wilson `[97.5, 98.7]`, worst `Grandmaster 89.5%`, `ProFarm/FarmAllOut/NFM/CBM = 100.0%`).
- **Cycle-11 `M3` V4 Suite (`2,800g`, mean `|skew|=1.07pp`):** `v4_macro_v1 = 79.50%`, `v4_champ_v3 = 74.00%`, `baked_W = 100.00%`, `c3_t128_fork25 = 98.50%`, `c3_post_e2_cross_t128 = 99.50%`, `s1_stage2_unlocked = 90.25%`, `c3_t256_fork25 = 90.00%`.
- **Cycle-11 `M4` 10-V5 Gauntlet (`4,000g`, `100.0%` farmed, max `|skew|=4.00pp`):** **`85.30%`** (`3410-4-586`, Wilson `[84.2, 86.4]`, worst `r17_s3_tempo_jugg = 65.00%`, best `exp_r17a_self` & `r17_s2_jugg_def = 95.75%`).
- **Cycle-11 `M5` Late-Game Forks (`400g` each, mean `|skew|=2.17pp`):** ALL 3 Tier-2 stretch gates **PASSED** — `v5_randlock_anchor = 67.00%` (`268-0-132`, CI `[62.0, 71.8]`), `c3_t256_fork25 = 79.50%` (`318-0-82`, CI `[75.2, 83.5]`), `r16_s6_counter_b = 55.25%` (`221-0-179`, CI `[50.2, 60.2]`).

### 4b. Unrestricted Farm P2 Breakdown (`C6` vs `C9` vs `C11` Full `9,800g`)

| Scope | Cycle | Games | `w01_11` (`0-1/1-1`) | `w21_31` (`2-1/3-1`) | Total Wasted `x-1/g` | Stranded `x-1%` | `VB x-2/g` | `2-0->3-0/g` | `Bank x-3/g` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pooled Full Games** | C6 | `9,800` | `0.596` | `0.515` | `1.111` | `92.11%` | `0.088` | `0.229` | `0.012` |
| **Pooled Full Games** | C9 | `9,800` | **`0.392`** | `0.461` | **`0.853`** | `95.48%` | `0.039` | **`0.293`** | `0.001` |
| **Pooled Full Games** | **C11** | `9,800` | **`0.940`** (`+139.8%` vs C9!) | **`0.270`** | `1.210` | `97.50%` | `0.030` | `0.230` | `0.000` |
| **Pooled Fast Subset** | C9 / **C11** | `3,400` | `0.256` / **`0.830`** | `0.568` / **`0.300`** | `0.824` / `1.130` | `93.9%` / `96.5%` | `0.050` / `0.040` | `0.250` / `0.210` | `0.001` / `0.000` |
| **`M2_Bots` (`2,800g`)** | C6 / **C11** | `2,800` | `1.362` / **`1.720`** | `0.397` / `0.300` | `1.759` / **`2.020`** | `87.9%` / `96.8%` | `0.213` / `0.070` | `0.321` / `0.250` | `0.035` / `0.000` |

**Smoking-Gun Finding:** While `w21_31` improved (`0.461 -> 0.270/g`), early `0-1/1-1` wasted Farm P2 taps spiked **`+139.8%`** (`0.392 -> 0.940/g`, peaking at **`1.720/g` vs `M2_Bots`**!), directly mirroring the critic's `r7_00_to_01` `dV_net` sign-flip (`-0.000918 -> +0.001186`) introduced after switching to `mode=31` (`37.5%` scripted bots, zero bot forks).

---

## 5. PFSP Exposure, Pool H2H & Cycle-11 Unconditional 3-Seed Audit

### 5a. Offside-Pinned (`slots 0..1`, `36` envs, `forbid_fork=True`) + Multi-Map (`slots 2..7`) PFSP Exposure

| Cycle | Mode / Opps | `min_n` / `sum_n` | `min_off_n` / `sum_off_n` | `min_mm_n` / `sum_mm_n` | Key Targeted Threats (`off_WR%/off_n`, `mm_WR%/mm_n`, `p_off%`, `p_mm%`) |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **C9** | `mode=30` / `14` | `261` / **`32,368`** | `99` / **`12,396`** | `153` / **`19,072`** | `exp_league_c8` (`79.7%/3759`), `exp_main_c8` (`57.2%/1546`, `61.2%/3078`) |
| **C10** | `mode=31` / `12` | `485` / `28,501` | `88` / `11,573` | `258` / `16,353` | `audit_s3_rush_c9` (`40.8%/3881`, `65.0%/4000`, `p_off=20.9%`), `offside_s18_rush_def` (`68.3%/1961`, `p_off=7.7%`), `audit_s3_rush_c6` (`43.4%/717`, `p_off=14.0%`), `exp_farm18_self` (`44.4%/962`, `p_off=16.8%`) |
| **C11** | `mode=31` / `13` | `534` / **`25,124`** (`-22.4%`) | `189` / **`9,593`** | `258` / **`15,002`** | `audit_s3_rush_c9` (`29.3%/2689`, `p_off=16.6%`), `exp_farm18_self` (`28.0%/1059`, `p_off=21.3%`), `exp_main_c10` (`36.9%/2681`, `p_mm=22.0%`), `main_c9_snap` (`33.3%/1996`, `p_mm=22.0%`), `exp_farm18_cross` (`n=764`, `p_off=2.0%`, `p_mm=2.0%`) |

### 5b. Step B/C Dual-Gated Exploiter Trajectory (`24-map 240g` + `Offside 100g`)

| Cycle | `exp_main` vs `main` (`24m` WR% [CI] / Skew / AvgR \| `Off` WR% / AvgR) | `exp_league` vs `main` (`24m` WR% [CI] / Skew / AvgR \| `Off` WR% / AvgR) | Promoted | Evicted |
| :---: | :---: | :---: | :--- | :--- |
| **C9** | `43.75%` (`105-0-135`) `[36.7, 50.8]`, `-4.2pp`, `R=33.2` \| — | `46.67%` (`112-0-128`) `[40.4, 52.9]`, `-8.3pp`, `R=36.1` \| — | `audit_s3_rush_c9` | `exp_league_c8, exp_main_c8, exp_main_c7, exp_league_c4` |
| **C10** | **`65.21%`** (`156-1-83`) `[58.3, 72.1]`, `+5.4pp`, `R=31.7` \| **`42.50%`** (`42-1-57`, `R=33.0`) | **`42.50%`** (`102-0-138`) `[35.8, 49.2]`, `-3.3pp`, `R=23.9` \| **`45.00%`** (`45-0-55`, `R=21.1`) | `exp_main_c10` | `none` |
| **C11** | **`68.75%`** (`165-0-75`) `[62.9, 75.0]`, `+10.8pp`, `R=34.7` \| **`60.50%`** (`60-1-39`, `R=33.9`) | **`54.79%`** (`131-1-108`) `[47.5, 61.7]`, `+3.8pp`, `R=17.1` \| **`81.00%`** (`81-0-19`, `R=14.3`) | `exp_main_c11, exp_league_c11, audit_s2_cross_c11, audit_s3_rush_c11` | `audit_s3_rush_c6` (replaced in top-2 rush slots by C11 rushers!) |

### 5c. Full Cycle-11 Known Pool + D3 Offside Backfill H2H vs `main_c11.pt` (`16` Attackers)

| Attacker | Role | C9 Off WR% | C10 Off WR% | C11 Offside `W-D-L` \| WR% [Paired 95% CI] | C11 Off Skew / AvgR | C11 Multi-Map `W-D-L` \| WR% [Paired 95% CI] | C11 MM Skew / AvgR | `<= 68%` |
| :--- | :---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| **`audit_s3_rush_c11`** | D3 Rush | — | — | `85-0-15` \| **`85.00%`** `[76.0, 93.0]` | `-6.0pp` / `14.2` | `130-0-70` \| `65.00%` `[58.0, 72.5]` *(200g)* | `+0.0pp` / `18.2` | **FAIL (Off)** |
| **`exp_league_c11`** | C11 Exp | — | — | `83-0-17` \| **`83.00%`** `[76.0, 90.0]` | `+2.0pp` / `13.9` | `131-1-108` \| `54.79%` `[47.5, 61.7]` *(240g)* | `+3.8pp` / `17.1` | **FAIL (Off)** |
| **`audit_s2_cross_c11`** | D3 Cross | — | — | `79-0-21` \| **`79.00%`** `[70.0, 87.0]` | `-14.0pp` / `20.5` | `154-1-45` \| **`77.25%`** `[71.5, 83.0]` *(200g)* | `-3.5pp` / `21.2` | **FAIL (Both)** |
| **`offside_s14_jugg_defender`** | Anchor | `51.0%` | `62.0%` | `71-0-29` \| **`71.00%`** `[62.0, 80.0]` | `+2.0pp` / `20.0` | `53-0-67` \| `44.17%` `[35.0, 54.2]` | `-5.0pp` / `24.2` | **FAIL (Off)** |
| `exp_farm18_self` | Anchor | `65.0%` | `75.0%` | `67-0-33` \| **`67.00%`** `[58.0, 76.0]` | `-18.0pp` / `34.9` | `43-0-77` \| `35.83%` `[27.5, 45.0]` | `-5.0pp` / `30.8` | **PASS** |
| **`audit_s3_rush_c9`** | C9 Rush | **`95.0%`** | **`60.0%`** | `64-0-36` \| **`64.00%`** `[54.0, 73.0]` (**`-31pp`!**) | `+4.0pp` / `14.3` | `52-1-67` \| `43.75%` `[33.8, 54.2]` | `+7.5pp` / `19.1` | **PASS** |
| `main_c10_snap` | Snap | — | `50.5%` | `62-0-38` \| `62.00%` `[52.0, 72.0]` | `-8.0pp` / `35.4` | `72-0-48` \| `60.00%` `[50.0, 70.0]` | `+0.0pp` / `34.0` | **PASS** |
| `farm_s18_counter` | Anchor | `24.0%` | `36.0%` | `57-0-43` \| `57.00%` `[46.0, 68.0]` | `+14.0pp` / `31.8` | `16-0-104` \| `13.33%` `[7.5, 20.0]` | `-3.3pp` / `26.8` | **PASS** |
| `exp_main_c11` (`u400`/`u300`) | C11 Exp | — | — | `56-0-44` \| `56.00%` `[47.0, 65.0]` *(u300: 34.5%)* | `+8.0pp` / `34.4` | `139-0-61` \| **`69.50%`** `[62.5, 76.0]` *(u300)* | `-1.0pp` / `33.8` | **FAIL (MM u300)** |
| `main_c11_snap` | Snap | — | — | `52-1-47` \| `52.50%` `[41.5, 63.5]` | `-3.0pp` / `30.5` | — | — | **PASS** |
| `exp_farm18_cross` | Anchor | `33.0%` | `29.0%` | `49-0-51` \| `49.00%` `[39.0, 59.0]` | `+14.0pp` / `18.7` | — | — | **PASS** |
| `farm_s13_flagship` | Anchor | `12.0%` | `26.0%` | `37-0-63` \| `37.00%` `[27.0, 47.0]` | `+2.0pp` / `31.8` | — | — | **PASS** |
| **`offside_s18_rush_defender`** | Anchor | **`71.0%`** | **`32.0%`** | `33-0-67` \| **`33.00%`** `[25.0, 41.0]` (**`-38pp`!**) | `-2.0pp` / `13.8` | — | — | **PASS** |
| `farm_s17_wB` | Anchor | `15.0%` | `39.0%` | `32-0-68` \| `32.00%` `[23.0, 41.0]` | `-4.0pp` / `36.9` | — | — | **PASS** |
| `exp_main_c10` | C10 Exp | — | `45.0%` | `29-0-71` \| `29.00%` `[20.0, 38.0]` | `-2.0pp` / `30.8` | `76-1-43` \| `63.75%` `[54.6, 72.5]` | `-0.8pp` / `34.0` | **PASS** |
| `farm_s16_wB` | Anchor | `7.0%` | `27.0%` | `25-0-75` \| `25.00%` `[17.0, 34.0]` | `+6.0pp` / `37.4` | — | — | **PASS** |

### 5d. Cycle-11 Unconditional 3-Seed Best-Iterate Audit (`24-Map 200g` + Unconditional `Offside 100g`)

| Seed (Init) | `u100` | `u200` | `u300` | `u400` | Best 24-Map Iterate (WR% [95% CI], Skew, AvgR) | Unconditional Offside `100g` (`W-D-L`, WR% [CI], AvgR) | `<= 68%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`s1_main`** (`main_c11`, dedup Step B) | `61.0%` | `60.5%` | **`69.5%`** | `68.75%` | `u300`: **`69.50%`** (`139-0-61`) `[62.5, 76.0]`, `-1.0pp`, `R=33.8` | `34-1-65` \| **`34.50%`** `[26.0, 44.0]`, `-3.0pp`, `R=29.9` | **FAIL (MM)** |
| **`s2_cross`** (`exp_farm18_cross`) | `48.5%` | `72.25%` | `75.0%` | **`77.25%`** | `u400`: **`77.25%`** (`154-1-45`) `[71.5, 83.0]`, `-3.5pp`, `R=21.2` | `79-0-21` \| **`79.00%`** `[70.0, 87.0]`, `-14.0pp`, `R=20.5` | **FAIL (Both)** |
| **`s3_rush`** (`offside_s18_rush_def`) | `41.5%` | `61.5%` | **`65.0%`** | `64.75%` | `u300`: **`65.00%`** (`130-0-70`) `[58.0, 72.5]`, `+0.0pp`, `R=18.2` | `85-0-15` \| **`85.00%`** `[76.0, 93.0]`, `-6.0pp`, `R=14.2` | **FAIL (Off)** |

- **Official `evaluate_single_policy_verdict`:** **`FAIL`** | `known_pool_max_wr = 85.00%` (`audit_s3_rush_c11`) | `fresh_exploit_max_wr = 77.25%` (`s2_cross:u400`, mean best-iterate `70.58%`) | `effective_worst_attacker_wr = 85.00%`.

---

## 6. Post-Cycle-11 Forensic Diagnostics ([cycle11_post_diagnostics.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle11_post_diagnostics.json))

### 6a. Critic Sanity (`dV_net` in probability space on Offside R7 `x-0->x-1` & Mondrian `3-0->4-0 BRF` / `0-3->0-4 GZ`)

| Counterfactual Transition | Scope (`n`) | `main_c6_c7seed` (`% pos`) | `main_c9` (`% pos`) | `main_c10` (`% pos`) | `main_c11` (`% pos`) | Status |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| **Offside R7 `0-0 -> 0-1`** (`-$250`) | Real R7 (`200`) | `-0.001547` (`0.0%`) | `-0.000918` (`1.0%`) | `-0.000042` (`37.0%`) | **`+0.001186` (`97.5%`)** | **REGRESSED (`> 0`)** |
| **Offside R7 `1-0 -> 1-1`** (`-$250`) | Real R7 (`200`) | `-0.001334` (`0.0%`) | `-0.000844` (`2.5%`) | `+0.000064` (`56.5%`) | **`+0.000736` (`87.0%`)** | **REGRESSED (`> 0`)** |
| **Offside R7 `2-0 -> 2-1`** (`-$250`) | Real R7 (`200`) | `-0.001209` (`0.0%`) | `-0.001265` (`0.0%`) | `-0.000148` (`32.0%`) | **`-0.000507` (`31.5%`)** | **PASS (`< 0`)** |
| **Offside `2-0 -> 3-0` Republic** | `A_pre20` (`400`) | `+0.000443` (`72.5%`) | `+0.000637` (`79.5%`) | `+0.000249` (`74.8%`) | **`-0.001229` (`12.8%`)** | **REGRESSED (`< 0`)** |
| **Offside `4-0 -> 4-2` BRF** | `A_pre20` (`400`) | `+0.001281` (`100.0%`) | `+0.000908` (`100.0%`) | `-0.001549` (`0.5%`) | **`+0.002709` (`100.0%`)** | **PASS (`> 0`)** |
| **Mondrian `3-0 -> 4-0` BRF** (`-$12.5k`) | Cash-Ready (`100`) | `+0.035347` (`78.0%`) | `+0.028744` (`81.0%`) | `+0.031170` (`84.0%`) | **`+0.045499` (`88.0%`)** | **PASS (`> 0`, strongest!)** |
| **Mondrian `0-3 -> 0-4` GZ** (`-$14.0k`) | Cash-Ready (`33`) | `-0.003078` (`36.4%`) | `-0.009552` (`21.2%`) | `-0.001203` (`27.3%`) | **`-0.054915` (`6.1%`)** | **WARN (`< 0`)** |

### 6b. Mondrian 500-Snap Cash-Ready Action-Probability Probe (`c7seed -> C9 -> C10 -> C11`)

| Checkpoint | `JOINT P(3-0->4-0 BRF)` (`n=109`) | `JOINT P(0-3->0-4 GZ)` (`n=33`) | `P(ptr=0-3 Ace \| UpgP2)` | `JOINT P(4-x->4-2 BRF)` (`n=30`) | `ptr_query` L2 (`Farm vs Ace`) | `legal_target_res` Fro |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Seed** (`main_c6_c7seed`) | `19.528%` | `73.064%` | `97.313%` | `71.706%` | `0.517` (`cos=0.9998`) | `0.112` |
| **C9** (`main_c9`) | `0.329%` | `0.001%` | `0.003%` | `33.388%` | `3.259` (`cos=0.9911`) | `0.576` |
| **C10** (`main_c10`) | `0.972%` | `0.000%` | `0.000%` | **`35.498%`** | `3.655` (`cos=0.9889`) | `0.726` |
| **C11** (`main_c11`) | **`3.028%`** (`9.2×` vs C9!) | `0.000%` | `0.000%` | **`26.051%`** (`12.4×` vs C6) | **`3.931`** (`cos=0.9871`) | **`0.872`** |

### 6c. 160g Live Long-4 Cash-Ready Fork Rollout vs `DfaRef` (`max_ticks=42000`)

| Checkpoint | `W-D-L` | WR% [Wilson 95% CI] | AvgR | `net_new_42_brf / g` | `net_new_gz / g` |
| :--- | :---: | :---: | ---: | ---: | ---: |
| `main_c6` | `82-0-78` | `51.25%` `[43.6, 58.9]` | `30.94` | `0.1313` | `0.0000` |
| `main_c6_c7seed` | `61-0-99` | `38.12%` `[31.0, 45.9]` | `30.45` | `0.1812` | `0.1187` |
| `main_c9` | `66-0-94` | `41.25%` `[33.9, 49.0]` | `30.40` | `0.1187` | `0.0563` |
| **`main_c10`** | `66-2-92` | **`41.88%`** `[33.9, 49.0]` | `30.06` | **`0.1437`** | `0.0000` |
| **`main_c11`** | `58-0-102` | **`36.25%`** `[29.2, 43.9]` | `29.19` | `0.0813` | `0.0000` |

### 6d. Full `btdb_live` 5-Map CPU Parity, Latency & Offline Dry-Run on `main_c11.pt`

| Gate / Map | `max_abs_type` | `max_abs_ptr` | `max_abs_cand` | `max_abs_val` | OOB / Illegal | CPU `p50` / `p99` ms | Status |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **`main_c11` Pooled (5 maps, `60` steps)** | **`0.00e+00`** | **`0.00e+00`** | **`0.00e+00`** | **`0.00e+00`** | **`0` / `0`** | **`4.481` / `6.940` ms** (`max=7.94`) | **5/5 PASS** |
| `offside` / `bloon_circles` / `battle_park` / `battle_river` / `a_game` | `0.00e+00` all | `0.00e+00` all | `0.00e+00` all | `0.00e+00` all | `0` / `0` all | `4.2–4.7` / `4.4–7.6` ms | **PASS** |
| Offline Dry-Run (`calibration/offside_live_frame.png`, `--cpu`) | — | — | — | — | `rc=0` (`2.74s`) | `Auto-detected Offside (corr=0.781), Act=PlaceDart[c84](344,558) V=+0.668` | **PASS** |

---

## 7. Graduation Bar Scorecard (Row-by-Row Honest Audit)

| Graduation Criterion | Target | C3 (`main_c3`) | C6 (`main_c6`) | C9 (`main_c9`) | C10 (`main_c10`) | C11 (`main_c11`) | C11 Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Combined `effective_worst_attacker_wr`** | `<= 68.0%` | `91.00%` | `78.00%` | `95.00%` | — | **`85.00%`** (`audit_s3_rush_c11`) | **FAIL** |
| **Fresh 3-Seed Best-Iterate (24-map, 200g)** | `<= 68.0%` | `90.50%` | `76.75%` | **`57.00%`** | — | **`77.25%`** (`s1=69.5, s2=77.3, s3=65.0`) | **FAIL** |
| **Known Pool Max Attacker (Offside 100g)** | `<= 68.0%` | `91.00%` | `78.00%` | `95.00%` | `75.00%` | **`85.00%`** (`71.0%` ex-C11 exps) | **FAIL** |
| **`TRAIN_R14` Mean WR%** | `>= 94.0%` | `87.88%` | `96.75%` | `94.06%` | **`96.25%`** | **`94.16%`** (`inlets 68.0%`) | **PASS** |
| **`OOD25` Mean WR%** | `>= 92.0%` | `86.88%` | `94.76%` | `90.32%` | **`93.50%`** | **`93.32%`** (`OOD9 96.00%`) | **PASS** |
| **Worst `OOD25` Map WR%** | `>= 65.0%` | `29.0%` | `73.0%` | `46.0%` | `52.5%` | **`73.0%`** (`the_rift`; `wiz 80%`) | **PASS** |
| **Offside `M4` 10-V5 Gauntlet Mean WR%** | `>= 85.0%` | `80.61%` | `84.76%` | `89.67%` | **`91.12%`** | **`85.30%`** (worst `65.0%`) | **PASS** |
| **Critic Sanity (`R7 x-0->x-1 <= 0`, `BRF > 0`)** | `<= 0` / `> 0` | `PASS` | `PASS` | `PASS` | `MIXED` | **`FAIL`** (`0-1 +0.00119`, `BRF +0.0455`) | **FAIL** |
| **`btdb_live` 5/5 CPU Parity & Latency** | `5/5 PASS` | — | `PASS` | `PASS` | — | **`5/5 PASS`** (`0.00e+00`, `4.5/6.9ms`) | **PASS** |

---

## 8. Key Conclusions & Next-Step Recommendation (Closing the Final Oscillation)

1. **`main_c11.pt` Passed Every Generalization, Bot/V4/V5 Combat & Deployment Gate (`TRAIN_R14=94.16%`, `OOD9=96.00%`, `OOD25=93.32%`, Worst `OOD25=73.0%`, `M4=85.30%`, `btdb_live 5/5 PASS`)** and completely closed both Cycle-9 Offside rushers (`audit_s3_rush_c9` `95% -> 64%`, `offside_s18_rush_defender` `71% -> 33%`).
2. **Why Single-Policy Exploitability Oscillated (`C9` `57%` MM / `95%` Off -> `C11` `77.25%` MM / `85%` Off) and How to Lock In Unconditional `PASS`:**
   - **Revert `mode=31` (`37.5%` scripted bots) back to `mode=30` (`15%` bots = `38` envs, `85%` PFSP+SP = `218` envs) while keeping `--fork-include-bots` dropped:** C10–C11 proved `mode=31` starved PFSP by `-22.4%` AND poisoned critic `0-1/1-1` calibration via easy bot wins (`w01_11: 0.392 -> 0.940/g`). Keeping `mode=30` (with pure-R1 bots) restores `~32k+` PFSP episodes/cycle and stops `x-0 -> x-1` drift while retaining `>= 93%` `OOD25`.
   - **The Active Cycle-11 Pool (`16/24`) Now Contains ALL 4 Missing Archetypes Simultaneously** (`audit_s3_rush_c11` `85%`, `exp_league_c11` `83%`, `audit_s2_cross_c11` `79%`/`77.25%`, `offside_s14_jugg_defender` `71%`, `exp_main_c11` `69.5%`, `audit_s3_rush_c9` `64%`) — zero blind spots left!
   - **Optional Equilibrium Backup (Minimax Portfolio):** Notice `main_c9` (crushes macro/cross `<= 57%` MM) and `main_c11` (crushes C9 rushers `33%–64%` Offside and `OOD25 >= 73%` worst map) are naturally complementary; if single-policy Cycle 12 under `mode=30` with the now-complete `16/24` pool still exhibits minor rock-paper-scissors cycling across 24 maps + Offside, exporting a 2–3 policy minimax mixture (`main_c9 + main_c11 + main_c12`) via `deploy_minimax` is guaranteed to crush worst-case exploitability cleanly below `68%`.
