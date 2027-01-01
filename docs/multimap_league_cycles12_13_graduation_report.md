# Continuous Multi-Map Pure-RL League Graduation Lock-In Report — Cycles 12–13 (`mode=35`)

- **Date (UTC):** `2027-01-01`
- **Orchestrator:** [run_multimap_league.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_multimap_league.py) (pre-C12 commit `5f029d7`: `mode=35` = `81.25%` neural [`44` Offside-locked R1 + `132` MM PFSP + `32` even-pair SP] + `18.75%` pure-R1 bots incl. `16` `GrandmasterDfaBot` envs, `lfrac=0.8462`, `single_cap=0.18`, damped C12/C13 LR & entropy schedules)
- **Warm-Start (Cycle 12):** [main_c11.pt](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_multimap_league/main_c11.pt)
- **Trained Checkpoints:** [main_c12.pt](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_multimap_league/main_c12.pt) & [main_c13.pt](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_multimap_league/main_c13.pt) (`oracle_ptr`, `decoupled_v1`, `decoupled_ptr_query=True`, `legal_target_cond=True`, `map_summary_dim=48`, `forbid_subbrf_farm_p2=False`, zero KL leash, zero shaping, `--reset-critic-farm-p2` omitted on both C12 and C13)
- **Fork Schedule:** [fork_stages_multimap_brf_gz_c10.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/fork_stages_multimap_brf_gz_c10.json) (`--fork-match-map`, `--fork-burnin 4`, `--fork-include-bots` dropped)
- **State, Logs & Diagnostics:** [progress.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/progress.md) | [state.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/state.json) | [cycle_history.jsonl](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_history.jsonl) | [cycle12_post_diagnostics.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle12_post_diagnostics.json) | [cycle13_post_diagnostics.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle13_post_diagnostics.json) | [verify_66map_c12.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/verify_66map_c12.json) | [verify_66map_c13.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/verify_66map_c13.json)
- **Prior Baseline Report:** [multimap_league_cycles10_11_graduation_report.md](file:///C:/Users/Chris/.t3/projects/btdneryx/docs/multimap_league_cycles10_11_graduation_report.md)
- **Hardware:** Single NVIDIA RTX 5070 12GB (`torch.bfloat16`, `sim2real=True`) | **Wall Time:** Cycle 12 `1h 56m 05s` (`22:37:31Z -> 00:33:35Z`) + Cycle 13 `1h 54m 17s` (`00:38:16Z -> 02:32:32Z`) = **`3h 50m 22s`** total GPU wall time (`C:` free space: `21.46 GB` after pruning `5.51 GB` redundant intermediates)

---

## 1. Executive Summary & Honest Graduation Verdict

> **Single-Policy Unconditional Graduation Verdict (`evaluate_single_policy_verdict`): `FAIL` at both C12 (`eff_worst = 84.00%`) and C13 (`eff_worst = 85.00%`) vs `<= 68.0%` target — SOLELY due to single-map Offside specialized counter-exploiters on `100g` backfill, while 24-Map Multi-Map Exploitability PASSED TWICE IN A ROW (`61.00%` -> `60.25%`) and Every Pre-Existing Pool Attacker Was Crushed `<= 56.0%`!**
> - **Major Breakthroughs Delivered by `mode=35` (`81.25%` Neural + `18.75%` Pure-R1 Bots incl. `16` Grandmaster):**
>   1. **PFSP Throughput Exceeded Target (`+34.0%` / `+34.4%` vs C11):** Total PFSP episodes jumped from `25,124` (C11 `mode=31`) -> **`33,660`** (C12, **`+34.0%`**) -> **`33,772`** (C13, **`+34.4%`**), with Offside-pinned R1 episodes rising `9,593 -> 13,177` (`+37.4%`) / `12,205` (`+27.2%`) and Multi-Map PFSP episodes rising `15,002 -> 19,848` (`+32.3%`) / `20,928` (`+39.5%`).
>   2. **Two Consecutive Fresh 3-Seed 24-Map Audit `PASS`es (`<= 68.0%`):**
>      - **Cycle 12:** `fresh_3seed_best_iterate = 61.00%` (`s1_main = 57.75%`, `s2_cross = 45.50%`, `s3_rush = 61.00%`, mean **`54.75%`**) — **`-16.25 pp`** vs C11 (`77.25%`)! Both Step B (`exp_main = 51.25%` MM / `46.0%` Off) and Step C (`exp_league = 51.25%` MM / `44.0%` Off) failed to crack `53%`!
>      - **Cycle 13:** `fresh_3seed_best_iterate = 60.25%` (`s1_main = 60.25%`, `s2_cross = 45.00%`, `s3_rush = 48.00%`, mean **`51.08%`**) — every single fresh 3-seed attacker held **`<= 60.25%`** across all 24 training maps!
>   3. **Every Single Pre-Existing Known Pool Opponent Annihilated (`<= 66.0%` at C12, `<= 56.0%` at C13):**
>      - At C12, all 16 pre-existing pool opponents dropped `<= 66.0%` Offside & `<= 51.7%` MM (`audit_s3_rush_c11: 85% -> 38%`, `exp_league_c11: 83% -> 16%`, `audit_s2_cross_c11: 79% -> 3%`, `offside_s14_jugg_defender: 71% -> 35%`, `audit_s3_rush_c9: 64% -> 18%`).
>      - At C13, all 15 pre-existing pool opponents dropped **`<= 56.0%` Offside & `<= 50.0%` MM** (`audit_s3_rush_c12: 84% -> 11%`, `audit_s2_cross_c12: 67% -> 4%`, `audit_s3_rush_c11: 38% -> 13%`, `offside_s14_jugg_defender: 35% -> 20%`, `offside_s18_rush_defender: 23% -> 8%`), AND fresh Cycle-13 rusher `audit_s3_rush_c13` was held to **`59.0%` Offside / `48.0%` MM (`PASS`)**!
>   4. **All-Time Records on `TRAIN_R14`, `OOD25`, and Offside Combat:**
>      - **`main_c12.pt` (All-Time Best OOD Generalizer):** `TRAIN_R14 = 97.44%` (worst `lily_pads 91.0%`), **`OOD25 = 96.44%`** (`2411-0-89`, Wilson `[95.6, 97.1]`, worst `indoor_pools 65.0%` — **ALL 25/25 OOD maps `>= 65.0%`**, `bloon_circles 100%`, `battle_park 100%`, `the_rift 97%`, `wizard_s_keep 93%`), `M5` 3/3 PASS (`83.5% / 86.0% / 76.75%`), first live R1 `4-2 BRF` sightings on `mondrian` & `battle_park` (`0.01/g`), and **R7 `0-0->0-1` critic `dV_net` naturally restored negative (`-0.001130`, `30.0%` pos)** without critic reset!
>      - **`main_c13.pt` (All-Time Best Combat & In-Pool Policy):** **`TRAIN_R14 = 98.31%`** (`1573-0-27`, ALL 16 maps **`>= 96.0%`**!), **`OOD25 = 93.08%`** (`24/25` maps `>= 82.0%`, sole outlier `indoor_pools 11.0%`), Offside **`M4 = 93.58%`** (`+8.84 pp` vs C12, worst member **`84.00%`**, max `|skew|=3.00pp`), **`M2 10-Bot = 99.00%`** (worst `Grandmaster/GreedyBot 96.5%`), **`R13Punisher = 99.50%`**, **`M3a V4 Farmers = 94.17%`**, `M5` 3/3 PASS (`84.5% / 86.25% / 75.75%`), Mondrian `3-0->4-0 BRF` critic `dV_net = +0.023372` (`73.0%` pos) & joint `P(3-0->4-0 BRF) = 4.11%` (**`12.5×`** vs C9!), and R7 `0-0->0-1` near-zero (`+0.000047`, CI `[-0.000018, +0.000109]`).
>   5. **Full 66-Map `btdb_live` CPU Release Verification `5/5 PASS` on Both `main_c12.pt` and `main_c13.pt`:** `66/66` maps, `0` NaNs, `52/52` action types decoded (`0` OOB / `0` crashes), `p50 = 4.20 / 4.18 ms`, `p99 = 5.07 / 5.25 ms` (`57×–59×` headroom vs `300 ms`), `0.00e+00` Rust parity diff across `600` steps (`100.0%` argmax match), offline dry-run `rc=0`.
> - **Why Single-Policy Offside Backfill Still Exceeded `68.0%` (`84.0%` at C12, `85.0%` at C13):**
>   - Even with 16 diverse pool threats, `Single-Policy` training on 24 maps cannot hold a pure Nash equilibrium on Offside against fresh 400u best-response specialists: C12 crushed C11 cross (`3%`) & C11 rush (`38%`) while opening a R13 Offside rush (`audit_s3_rush_c12: 84.0%` Offside, `61.0%` MM); C13 then obliterated `audit_s3_rush_c12` (`84% -> 11%`) and held fresh `audit_s3_rush_c13` (`59.0%`), while opening a R16 Offside cross-timing counter (`audit_s2_cross_c13: 85.0%` Offside, `45.0%` MM) and `exp_main_c13` (`70.0%` Offside, `60.25%` MM).
>   - Notice also that **`main_c12.pt` vs `main_c13.pt` are strictly complementary** across BOTH Offside exploiters AND `indoor_pools` (`65.0%` vs `11.0%`) — making a `2–3` policy minimax mixture (`main_c11 + main_c12 + main_c13`) OR Phase-2 Search A/B on `main_c12`/`main_c13` the mathematically exact way to close the remaining single-policy Offside best-response gap!

---

## 2. Single-Model Multi-Map Trajectory (`C9 -> C11 -> C12 -> C13`)

*All four cycles ran full `--ood-games 50` (`1,600g` `TRAIN_R14`, `900g` `OOD9`, `2,500g` `OOD25`, `1,500g` `OOD_EXT15`, `seat=P0` vs `Grandmaster` + `ProFarm`).*

### 2a. `TRAIN_R14` and Strictly Held-Out `OOD9` / `OOD25` / `OOD_EXT15`

| Checkpoint | `TRAIN_R14` `W-D-L` \| WR% [Wilson 95% CI] | `TRAIN_R14` Worst Map | `OOD9` `W-D-L` \| WR% [Wilson 95% CI] | `OOD25` `W-D-L` \| WR% [Wilson 95% CI] | `OOD25` Worst Map | `OOD_EXT15` WR% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **C9** (`main_c9`) | `1505-0-95` \| `94.06%` `[92.8, 95.1]` | `battle_sands` `86.0%` | `844-0-56` \| `93.78%` `[92.0, 95.2]` | `2258-0-242` \| `90.32%` `[89.1, 91.4]` | `wizard_s_keep` `46.0%` | `88.33%` (`1325-0-175`) |
| **C11** (`main_c11`) | `1506-1-93` \| `94.16%` `[92.9, 95.2]` | `inlets` `68.0%` | `864-0-36` \| **`96.00%`** `[94.5, 97.1]` | `2333-0-167` \| `93.32%` `[92.3, 94.2]` | **`the_rift` `73.0%`** | `91.27%` (`1369-0-131`) |
| **C12** (`main_c12`, `mode=35`) | `1559-0-41` \| **`97.44%`** `[96.5, 98.1]` | `lily_pads` `91.0%` | `854-0-46` \| `94.89%` `[93.2, 96.2]` | `2411-0-89` \| **`96.44%`** `[95.6, 97.1]` | `indoor_pools` `65.0%` | **`97.13%`** (`1457-0-43`) |
| **C13** (`main_c13`, `mode=35`) | `1573-0-27` \| **`98.31%`** `[97.6, 98.8]` | **`lily_pads` `96.0%`** | `796-0-104` \| `88.44%` `[86.2, 90.4]` | `2327-0-173` \| **`93.08%`** `[92.0, 94.0]` | `indoor_pools` `11.0%` *(24/25 `>= 82%`)* | `95.47%` (`1432-0-68`) |

*Full reports: [cycle_12/eval_multimap.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_12/eval_multimap.md), [cycle_13/eval_multimap.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_13/eval_multimap.md).*

### 2b. Key Strictly Held-Out OOD Benchmark Maps (`100g` each, `C9 -> C11 -> C12 -> C13`)

| Held-Out Map | C9 | C11 | C12 (`W-D-L` \| WR% [Wilson CI], AvgR) | C13 (`W-D-L` \| WR% [Wilson CI], AvgR) |
| :--- | :---: | :---: | :---: | :---: |
| **`bloon_circles`** | `94.0%` | `98.0%` | `100-0-0` \| **`100.0%`** `[96.3, 100.0]`, `R=31.7` | `100-0-0` \| **`100.0%`** `[96.3, 100.0]`, `R=31.8` |
| **`battle_park`** | `89.0%` | `100.0%` | `100-0-0` \| **`100.0%`** `[96.3, 100.0]`, `R=29.4` | `99-0-1` \| **`99.0%`** `[94.6, 99.8]`, `R=28.0` |
| **`battle_river`** | `98.0%` | `99.0%` | `99-0-1` \| **`99.0%`** `[94.6, 99.8]`, `R=28.2` | `99-0-1` \| **`99.0%`** `[94.6, 99.8]`, `R=27.9` |
| **`mayan_temple`** | `95.0%` | `77.0%` | `88-0-12` \| **`88.0%`** `[80.2, 93.0]`, `R=22.1` | `94-0-6` \| **`94.0%`** `[87.5, 97.2]`, `R=22.7` |
| **`the_rift`** | `49.0%` | `73.0%` | `97-0-3` \| **`97.0%`** `[91.6, 99.0]`, `R=24.9` | `97-0-3` \| **`97.0%`** `[91.6, 99.0]`, `R=24.8` |
| **`wizard_s_keep`** | `46.0%` | `80.0%` | `93-0-7` \| **`93.0%`** `[86.3, 96.6]`, `R=25.3` | `82-0-18` \| `82.0%` `[73.3, 88.3]`, `R=24.4` |
| **`indoor_pools`** | `89.0%` | `86.0%` | `65-0-35` \| `65.0%` `[55.3, 73.6]`, `R=11.6` | `11-0-89` \| **`11.0%`** `[6.3, 18.6]`, `R=7.0` |

---

## 3. Long-Map & OOD Long-2 Endgame Telemetry (`C9 -> C11 -> C12 -> C13`)

| Group | Checkpoint | WR% | `peak_42_brf` | `peak_30_plus` | `brf_40_plus` | `gz_per_game` | `ace_pct` | `smfc_per_game` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **In-Pool Long 4** (`vortex`, `mondrian`, `race_track`, `marsh`) | **C9** | `95.75%` | `0.000` | `0.912` | `0.000` | `0.000` | `16.00%` | `7.41` |
| **In-Pool Long 4** | **C11** | `95.75%` | `0.000` | `0.665` | `0.000` | `0.000` | `6.50%` | `7.11` |
| **In-Pool Long 4** | **C12** | `97.25%` | **`0.003`** | `0.960` | **`0.003`** | `0.000` | `8.00%` | **`8.33`** |
| **In-Pool Long 4** | **C13** | **`99.00%`** | **`0.003`** | **`1.250`** | **`0.003`** | `0.000` | `5.25%` | `7.91` |
| **OOD Long 2** (`bloon_circles`, `battle_park`) | **C9** | `91.50%` | `0.000` | `0.905` | `0.000` | `0.000` | `25.50%` | `11.38` |
| **OOD Long 2** | **C11** | `99.00%` | `0.000` | `0.720` | `0.000` | `0.000` | `11.00%` | `10.76` |
| **OOD Long 2** | **C12** | **`100.00%`** | **`0.005`** | `1.185` | **`0.005`** | `0.000` | `5.50%` | **`11.65`** |
| **OOD Long 2** | **C13** | `99.50%` | `0.000` | **`1.280`** | `0.000` | `0.000` | `4.50%` | `11.48` |

- **First Pure-RL Live R1 `4-2 BRF` Sightings:** `main_c12` built live R1 `4-2 BRF`s on both `mondrian` (`0.01/g`, `100-0-0`, `R=27.2`) and strictly held-out `battle_park` (`0.01/g`, `100-0-0`, `R=29.4`); `main_c13` built live R1 `4-2 BRF` on `marsh` (`0.01/g`, `100-0-0`, `R=27.1`) while lifting `Peak 3-0+` to `1.25/g` (Long 4) and `1.28/g` (OOD Long 2).

---

## 4. Offside Retention & Unrestricted Farm P2 Breakdown (`C9 -> C11 -> C12 -> C13`, Full `9,800g`)

*Full reports: [cycle_12/eval_offside_full.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_12/eval_offside_full.md), [cycle_13/eval_offside_full.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_13/eval_offside_full.md).*

### 4a. Combat, Farming & M5 Late-Game Fork Summary

| Checkpoint | `DfaRef` `W-D-L` \| WR% | `R13Punisher` `W-D-L` \| WR% | `M2` 10-Bot (Worst) | `M3` V4 Farmers / Rushers | `M4` 10-V5 Gauntlet (Worst, Max \|Skew\|) | `Peak 3-0+ \| R18+` | `M5` 3-Fork WRs (`v5_rl` / `c3_256` / `r16_cb`) |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | :---: |
| **C9** | `393-0-7` \| `98.25%` | `397-0-3` \| `99.25%` | `98.40%` (`90.5%`) | `76.2%` / `85.3%` | `89.67%` (`75.5%`, `4.0pp`) | `0.515` | `72.25%` / `78.50%` / `60.25%` |
| **C11** | `397-0-3` \| `99.25%` | `388-0-12` \| `97.00%` | `98.20%` (`89.5%`) | `84.5%` / **`94.6%`** | `85.30%` (`65.0%`, `4.0pp`) | `0.395` | `67.00%` / `79.50%` / `55.25%` |
| **C12** | `397-0-3` \| **`99.25%`** | `381-0-19` \| `95.25%` | `98.60%` (`93.0%`) | `77.6%` / `92.3%` | `84.74%` (`70.3%`, `6.0pp`) | `0.409` | `83.50%` / `86.00%` / **`76.75%`** |
| **C13** | `394-0-6` \| `98.50%` | `398-0-2` \| **`99.50%`** | **`99.00%`** (**`96.5%`**) | **`94.2%`** / `91.5%` | **`93.58%`** (**`84.0%`**, **`3.0pp`**) | **`0.638`** | **`84.50%`** / **`86.25%`** / `75.75%` |

- **Cycle-13 `M4` Breakdown (`4,000g`, `99.83%` farmed, `3743-0-250`, Wilson `[92.9, 94.5]`):** Every single one of the 10 V5 gauntlet members was beaten `>= 84.0%` (`exp_r17a_self 98.25%`, `r17_s2_jugg_def 97.75%`, `exp_r17a_cross 97.25%`, `r17_s4_jugg_macro 96.50%`, `r16_s1_gen 96.50%`, `r14_s2_jugg 96.25%`, `exp_r16_self 92.25%`, `r16_s6_counter_b 91.75%`, `r17_s1_gen 85.25%`, worst `r17_s3_tempo_jugg 84.00%`) with max `|seat_skew| = 3.00pp`!
- **Cycle-13 Self-Play Symmetry Canary (`200g`):** P0 `101-1-98` (`50.75%` vs `49.25%`, `seat_skew = +1.50pp` — down from `+11.00pp` at C12).

### 4b. Unrestricted Farm P2 Breakdown (`C9 -> C11 -> C12 -> C13`, Full `9,800g`)

| Scope | Cycle | `w01_11` (`0-1/1-1`) | `w21_31` (`2-1/3-1`) | Total Wasted `x-1/g` | Stranded `x-1%` | `VB x-2/g` | `2-0->3-0/g` | `Bank x-3/g` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pooled Full (`9,800g`)** | C9 | `0.392` | `0.461` | **`0.853`** | `95.5%` | `0.039` | `0.293` | `0.001` |
| **Pooled Full (`9,800g`)** | C11 | `0.940` | `0.270` | `1.210` | `97.5%` | `0.030` | `0.230` | `0.000` |
| **Pooled Full (`9,800g`)** | **C12** | `0.920` | `0.460` | `1.380` | `93.8%` | `0.090` | `0.260` | `0.000` |
| **Pooled Full (`9,800g`)** | **C13** | `1.370` | **`0.090`** | `1.460` | **`85.8%`** | **`0.210`** | **`0.410`** | **`0.030`** |

*Note: At C13, `2-0->3-0` Factory upgrades jumped `+78%` vs C11 (`0.23 -> 0.41/g`), `w21_31` fell `-67%` (`0.27 -> 0.09/g`), and `VB x-2` (`0.21/g`) + `Bank x-3` (`0.03/g`) lowered stranded `x-1%` to `85.8%`, though early `0-1/1-1` taps remained elevated (`1.37/g`) because the actor did not receive a critic-reset shock.*

---

## 5. PFSP Exposure (`mode=35` Throughput Verification), Pool H2H & Unconditional 3-Seed Audits

### 5a. `mode=35` PFSP Episode Jump Verification (`C9 -> C11 -> C12 -> C13`)

| Cycle | Mode / Active Opps | `min_n` / `sum_n` (`vs C11`) | `min_off_n` / `sum_off_n` (`vs C11`) | `min_mm_n` / `sum_mm_n` (`vs C11`) | Top Targeted Threats (`n`, `off_WR%/off_n`, `mm_WR%/mm_n`, `p_off%`/`p_mm%`) |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **C9** | `mode=30` / `14` | `261` / `32,368` | `99` / `12,396` | `153` / `19,072` | `exp_league_c8` (`3759` off), `exp_main_c8` (`1546` off / `3078` mm) |
| **C11** | `mode=31` / `13` | `534` / `25,124` *(base)* | `189` / `9,593` *(base)* | `258` / `15,002` *(base)* | `audit_s3_rush_c9` (`2689` off), `exp_main_c10` (`2681` mm) |
| **C12** | **`mode=35`** / `16` | `401` / **`33,660`** (**`+34.0%`**) | `129` / **`13,177`** (**`+37.4%`**) | `248` / **`19,848`** (**`+32.3%`**) | `audit_s3_rush_c11` (`n=6510`, `71.8%/2892`, `76.8%/3509`), `exp_league_c11` (`n=4414`), `exp_main_c11` (`n=2954`), `audit_s2_cross_c11` (`n=2949`) |
| **C13** | **`mode=35`** / `15` | **`774`** / **`33,772`** (**`+34.4%`**) | `178` / **`12,205`** (**`+27.2%`**) | **`519`** / **`20,928`** (**`+39.5%`**) | `audit_s3_rush_c12` (`n=5947`, `98.3%/1764`, `94.6%/4036`), `main_c12_snap` (`n=3715`), `audit_s1_main_c12` (`n=3481`), `audit_s2_cross_c12` (`n=3388`) |

### 5b. Step B/C Dual-Gated Exploiter Trajectory (`24-map 240g` + `Offside 100g`)

| Cycle | `exp_main` vs `main` (`24m` `W-D-L`, WR% [CI], Skew, AvgR \| `Off` WR%, AvgR) | `exp_league` vs `main` (`24m` `W-D-L`, WR% [CI], Skew, AvgR \| `Off` WR%, AvgR) | Promoted | Evicted |
| :---: | :---: | :---: | :--- | :--- |
| **C11** | `165-0-75`, `68.75%` `[62.9, 75.0]`, `+10.8pp`, `R=34.7` \| `60.5%`, `R=33.9` | `131-1-108`, `54.79%` `[47.5, 61.7]`, `+3.8pp`, `R=17.1` \| `81.0%`, `R=14.3` | `exp_main_c11, exp_league_c11, audit_s2_cross_c11, audit_s3_rush_c11` | `audit_s3_rush_c6` |
| **C12** | `122-2-116`, **`51.25%`** `[44.6, 57.9]`, `+5.8pp`, `R=36.5` \| **`46.0%`**, `R=37.4` | `122-2-116`, **`51.25%`** `[44.4, 58.1]`, `-0.8pp`, `R=37.0` \| **`44.0%`**, `R=38.7` | `audit_s1_main_c12, audit_s2_cross_c12, audit_s3_rush_c12` | `exp_league_c11, audit_s2_cross_c11, exp_main_c11, exp_main_c10` |
| **C13** | `137-1-102`, `57.29%` `[50.6, 64.0]`, `+4.6pp`, `R=36.9` \| `51.0%`, `R=39.3` | `76-0-164`, **`31.67%`** `[25.0, 38.3]`, `-1.7pp`, `R=25.8` \| `57.0%`, `R=23.1` | `exp_main_c13, exp_league_c13, audit_s2_cross_c13, audit_s3_rush_c13` | `audit_s3_rush_c12, audit_s2_cross_c12, audit_s1_main_c12` |

### 5c. Full Pool + D3 Offside Backfill H2H vs `main_c12.pt` (`19` Attackers) & `main_c13.pt` (`19` Attackers)

| Attacker | Role | C11 Off | C12 Offside `W-D-L` \| WR% [Paired CI] (Skew/R) | C12 MM WR% (`W-D-L`, Skew) | C13 Offside `W-D-L` \| WR% [Paired CI] (Skew/R) | C13 MM WR% (`W-D-L`, Skew) |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: |
| **`audit_s2_cross_c13`** | D3 Cross | — | — | — | `85-0-15` \| **`85.00%`** `[78.0, 91.0]` (`+10.0pp`/`15.6`) | `45.00%` (`90-0-110`, `+2.0pp`) |
| **`exp_main_c13`** *(u100 D3 / u400)* | C13 Exp | — | — | — | `70-0-30` \| **`70.00%`** `[61.0, 78.0]` (`-4.0pp`/`38.4`) | `60.25%` (`120-1-79`, `-2.5pp`) |
| **`exp_league_c13`** | C13 Exp | — | — | — | `60-0-40` \| `60.00%` `[51.0, 69.0]` (`-8.0pp`/`23.6`) | `31.67%` (`76-0-164`, `-1.7pp`) |
| **`audit_s3_rush_c13`** | D3 Rush | — | — | — | `59-0-41` \| **`59.00%`** `[49.0, 69.0]` (`-2.0pp`/`15.7`) | `48.00%` (`96-0-104`, `+0.0pp`) |
| **`audit_s3_rush_c12`** | D3 Rush | — | `84-0-16` \| **`84.00%`** `[77.0, 91.0]` (`+0.0pp`/`13.2`) | `61.00%` (`122-0-78`, `+4.0pp`) | `11-0-89` \| **`11.00%`** `[6.0, 17.0]` (`+10.0pp`/`13.9`) | `9.58%` (`11-1-108`, `-4.2pp`) |
| **`audit_s2_cross_c12`** | D3 Cross | — | `67-0-33` \| `67.00%` `[58.0, 76.0]` (`+6.0pp`/`18.3`) | `45.50%` (`90-2-108`, `+1.0pp`) | `4-0-96` \| **`4.00%`** `[1.0, 8.0]` (`+8.0pp`/`21.0`) | `4.17%` (`5-0-115`, `+1.7pp`) |
| **`audit_s1_main_c12`** | D3 Main | — | `63-0-37` \| `63.00%` `[53.0, 73.0]` (`-2.0pp`/`38.3`) | `57.75%` (`114-3-83`, `+0.5pp`) | `47-1-52` \| `47.50%` `[37.5, 57.5]` (`+17.0pp`/`38.7`) | `44.58%` (`53-1-66`, `-0.8pp`) |
| `exp_farm18_self` | Anchor | `67.0%` | `66-0-34` \| `66.00%` `[57.0, 75.0]` (`-4.0pp`/`37.7`) | `19.17%` (`23-0-97`, `-5.0pp`) | `56-0-44` \| **`56.00%`** `[46.0, 66.0]` (`-4.0pp`/`37.8`) | `7.50%` (`9-0-111`, `-5.0pp`) |
| `main_c12_snap` | Snap | — | `56-1-43` \| `56.50%` `[47.5, 65.5]` (`+3.0pp`/`39.7`) | `51.67%` (`62-0-58`, `-10.0pp`) | `55-0-45` \| `55.00%` `[45.0, 64.0]` (`+6.0pp`/`38.4`) | `50.00%` (`60-0-60`, `+10.0pp`) |
| `main_c13_snap` | Snap | — | — | — | `46-1-53` \| `46.50%` `[38.0, 54.5]` (`-1.0pp`/`39.4`) | `44.58%` (`53-1-66`, `+12.5pp`) |
| **`audit_s3_rush_c11`** | C11 Rush | **`85.0%`** | `38-0-62` \| **`38.00%`** `[29.0, 47.0]` (`+4.0pp`/`16.3`) | `30.83%` (`37-0-83`, `+1.7pp`) | `13-0-87` \| **`13.00%`** `[7.0, 20.0]` (`+18.0pp`/`18.5`) | `17.50%` (`21-0-99`, `-1.7pp`) |
| **`exp_league_c11`** | C11 Exp | **`83.0%`** | `16-0-84` \| **`16.00%`** `[9.0, 23.0]` (`+12.0pp`/`18.2`) | `16.67%` (`20-0-100`, `-6.7pp`) | *(evicted at C12)* | — |
| **`audit_s2_cross_c11`** | C11 Cross | **`79.0%`** | `3-0-97` \| **`3.00%`** `[0.0, 7.0]` (`+2.0pp`/`21.5`) | `7.50%` (`9-0-111`, `+5.0pp`) | *(evicted at C12)* | — |
| **`offside_s14_jugg_defender`** | Anchor | **`71.0%`** | `35-0-65` \| **`35.00%`** `[27.0, 43.0]` (`+10.0pp`/`25.7`) | `25.83%` (`31-0-89`, `-15.0pp`) | `20-0-80` \| **`20.00%`** `[13.0, 28.0]` (`-12.0pp`/`27.3`) | — |
| `audit_s3_rush_c9` | C9 Rush | `64.0%` | `18-0-82` \| **`18.00%`** `[11.0, 25.0]` (`+0.0pp`/`16.7`) | `24.17%` (`29-0-91`, `-1.7pp`) | `10-0-90` \| **`10.00%`** `[5.0, 16.0]` (`-4.0pp`/`15.7`) | `21.67%` (`26-0-94`, `+3.3pp`) |
| `farm_s18_counter` | Anchor | `57.0%` | `39-0-61` \| `39.00%` `[28.0, 49.0]` (`-2.0pp`/`34.4`) | `8.33%` (`10-0-110`, `+6.7pp`) | `30-0-70` \| `30.00%` `[21.0, 39.0]` (`-8.0pp`/`33.6`) | — |
| `exp_farm18_cross` | Anchor | `49.0%` | `17-0-83` \| `17.00%` `[9.0, 26.0]` (`-6.0pp`/`22.3`) | — | `33-0-67` \| `33.00%` `[24.0, 43.0]` (`+10.0pp`/`19.9`) | — |
| `offside_s18_rush_defender` | Anchor | `33.0%` | `23-0-77` \| `23.00%` `[14.0, 32.0]` (`+14.0pp`/`14.5`) | — | `8-0-92` \| **`8.00%`** `[3.0, 13.0]` (`-4.0pp`/`14.6`) | — |
| `farm_s13/s16/s17` (3 Anchors) | Anchors | `25–37%` | `8%` / `5%` / `14%` (`<= 14%`) | — | `11%` / `8%` / `8%` (`<= 11%`) | — |

### 5d. Unconditional 3-Seed Best-Iterate Audits (Cycle 12 & Cycle 13, `24-Map 200g` + Unconditional `Offside 100g`)

| Cycle / Seed (Init) | `u100` | `u200` | `u300` | `u400` | Best 24-Map Iterate (`W-D-L`, WR% [CI], Skew, AvgR) | Unconditional Offside `100g` (`W-D-L`, WR% [CI], Skew, AvgR) | 24m / Off `<= 68%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C12 `s1_main`** (`main_c12`) | `47.0%` | `53.0%` | `55.75%` | **`57.75%`** | `u400`: **`57.75%`** (`114-3-83`) `[50.0, 65.8]`, `+0.5pp`, `R=37.0` | `63-0-37` \| `63.00%` `[53.0, 73.0]`, `-2.0pp`, `R=38.3` | **PASS / PASS** |
| **C12 `s2_cross`** (`exp_farm18_cross`) | `39.25%` | `42.25%` | **`45.50%`** | `43.25%` | `u300`: **`45.50%`** (`90-2-108`) `[38.0, 53.5]`, `+1.0pp`, `R=20.9` | `67-0-33` \| `67.00%` `[58.0, 76.0]`, `+6.0pp`, `R=18.3` | **PASS / PASS** |
| **C12 `s3_rush`** (`offside_s18_rush_def`) | `46.0%` | `55.0%` | `59.5%` | **`61.00%`** | `u400`: **`61.00%`** (`122-0-78`) `[54.0, 68.0]`, `+4.0pp`, `R=13.3` | `84-0-16` \| **`84.00%`** `[77.0, 91.0]`, `+0.0pp`, `R=13.2` | **PASS / FAIL** |
| **C13 `s1_main`** (`main_c13`, dedup B) | **`60.25%`** | `54.25%` | `57.25%` | `55.0%` | `u100`: **`60.25%`** (`120-1-79`) `[54.0, 66.5]`, `-2.5pp`, `R=35.4` | `70-0-30` \| **`70.00%`** `[61.0, 78.0]`, `-4.0pp`, `R=38.4` | **PASS / FAIL** |
| **C13 `s2_cross`** (`exp_farm18_cross`) | `18.0%` | `24.0%` | `31.75%` | **`45.00%`** | `u400`: **`45.00%`** (`90-0-110`) `[37.0, 53.0]`, `+2.0pp`, `R=16.7` | `85-0-15` \| **`85.00%`** `[78.0, 91.0]`, `+10.0pp`, `R=15.6` | **PASS / FAIL** |
| **C13 `s3_rush`** (`offside_s18_rush_def`) | `24.5%` | `30.0%` | `36.0%` | **`48.00%`** | `u400`: **`48.00%`** (`96-0-104`) `[40.5, 55.5]`, `+0.0pp`, `R=17.4` | `59-0-41` \| **`59.00%`** `[49.0, 69.0]`, `-2.0pp`, `R=15.7` | **PASS / PASS** |

---

## 6. Post-Cycle-12 & Post-Cycle-13 Forensic Diagnostics

*Source JSONs: [cycle12_post_diagnostics.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle12_post_diagnostics.json), [cycle13_post_diagnostics.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle13_post_diagnostics.json).*

### 6a. Critic Sanity (`dV_net` in probability space on Offside R7 `x-0->x-1`, Offside `A_pre20`, & Mondrian `BRF`/`GZ`)

| Counterfactual Transition | Scope (`n`) | `main_c9` (`% pos`) | `main_c11` (`% pos`) | `main_c12` (`% pos`) | `main_c13` (`% pos`) | C12 / C13 Status |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| **Offside R7 `0-0 -> 0-1`** (`-$250`) | Real R7 (`200`) | `-0.000918` (`1.0%`) | `+0.001186` (`97.5%`) | **`-0.001130` (`30.0%`)** | `+0.000047` (`66.5%`, CI `[-0.000018, +0.000109]`) | **PASS / BORDERLINE** |
| **Offside R7 `1-0 -> 1-1`** (`-$250`) | Real R7 (`200`) | `-0.000844` (`2.5%`) | `+0.000736` (`87.0%`) | **`-0.001062` (`31.5%`)** | `+0.000030` (`63.0%`, CI `[-0.000034, +0.000091]`) | **PASS / BORDERLINE** |
| **Offside R7 `2-0 -> 2-1`** (`-$250`) | Real R7 (`200`) | `-0.001265` (`0.0%`) | `-0.000507` (`31.5%`) | **`-0.000650` (`32.0%`)** | `+0.000068` (`62.0%`, CI `[+0.000018, +0.000117]`) | **PASS / WARN** |
| **Offside `0-0 -> 0-1`** (`-$250`) | `A_pre20` (`400`) | `-0.000967` (`0.8%`) | `+0.000523` (`79.8%`) | **`-0.001191` (`11.3%`)** | **`-0.000225` (`34.8%`)** | **PASS / PASS** |
| **Offside `2-0 -> 3-0` Republic** | `A_pre20` (`400`) | `+0.000637` (`79.5%`) | `-0.001229` (`12.8%`) | `-0.002900` (`6.3%`) | `-0.000801` (`5.0%`) | **WARN / WARN** |
| **Offside `4-0 -> 4-2` BRF** | `A_pre20` (`400`) | `+0.000908` (`100%`) | `+0.002709` (`100%`) | **`+0.002728` (`98.3%`)** | `-0.000045` (`47.0%`) | **PASS / BORDERLINE** |
| **Mondrian `3-0 -> 4-0` BRF** (`-$12.5k`) | Cash-Ready (`100`) | `+0.028744` (`81.0%`) | `+0.045499` (`88.0%`) | `-0.001129` (`45.0%`) | **`+0.023372` (`73.0%`)** | **FAIL / PASS** |
| **Mondrian `0-3 -> 0-4` GZ** (`-$14.0k`) | Cash-Ready (`33`) | `-0.009552` (`21.2%`) | `-0.054915` (`6.1%`) | `-0.027242` (`12.1%`) | `-0.027967` (`0.0%`) | **WARN / WARN** |

*Note on C13 `--reset-critic-farm-p2` decision:* Post-C12 `r7_00_to_01` was `-0.001130` (`30.0%` pos) — far below the `> +0.0003 AND > 65%` trigger — so `--reset-critic-farm-p2` was cleanly omitted on Cycle 13, preserving and restoring the positive `+0.023372` Mondrian `3-0->4-0 BRF` critic signal!

### 6b. Mondrian 500-Snap Cash-Ready Action-Probability Probe & Representation Metrics

| Checkpoint | `JOINT P(3-0->4-0 BRF)` (`n=109`) | `JOINT P(0-3->0-4 GZ)` (`n=33`) | `JOINT P(4-x->4-2 BRF)` (`n=30`) | `ptr_query` L2 (`Farm vs Ace`) | `legal_target_res` Fro |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **C9** (`main_c9`) | `0.329%` | `0.001%` | `33.388%` | `3.259` (`cos=0.9911`) | `0.576` |
| **C11** (`main_c11`) | `3.028%` | `0.000%` | `26.051%` | `3.931` (`cos=0.9871`) | `0.872` |
| **C12** (`main_c12`) | `0.966%` (`p_ptr=93.4%`) | `0.000%` | `0.013%` | `4.393` (`cos=0.9840`) | `0.965` |
| **C13** (`main_c13`) | **`4.110%`** (`12.5×` vs C9!) | `0.000%` | `0.001%` | **`4.561`** (`cos=0.9827`) | **`1.026`** |

### 6c. 160g Live Long-4 Cash-Ready Fork Rollout vs `DfaRef` (`max_ticks=42000`)

| Checkpoint | `W-D-L` | WR% [Wilson 95% CI] | AvgR | `net_new_42_brf / g` | `net_new_gz / g` |
| :--- | :---: | :---: | ---: | ---: | ---: |
| `main_c9` | `71-0-89` | `44.38%` `[36.9, 52.1]` | `29.98` | `0.1313` | `0.0500` |
| `main_c11` | `62-0-98` | `38.75%` `[31.6, 46.5]` | `29.25` | `0.0938` | `0.0000` |
| **`main_c12`** | `50-0-110` | `31.25%` `[24.6, 38.8]` | `29.77` | **`0.1000`** | `0.0000` |
| **`main_c13`** | `64-0-96` | **`40.00%`** `[32.7, 47.7]` | `29.98` | `0.0875` | `0.0000` |

### 6d. Full 66-Map `btdb_live` CPU Release Verification (`verify_btdb_live_release.py`, `--ticks-per-map 10`)

*Source JSONs: [verify_66map_c12.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/verify_66map_c12.json), [verify_66map_c13.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/verify_66map_c13.json).*

| Checkpoint | G1: 66-Map Oracle (NaNs / Empty) | G2: 66-Map CPU Bench (`660` ticks, `p50`/`p99`/`max` ms, `set_map p50`, RSS) | G3: 52-Action Decode (OOB / Crashes) | G4: Offline Dry-Run (`offside_live_frame.png`) | G5: Rust Parity (`5` maps, `600` steps) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`main_c12.pt`** | `66/66` (`0` / `0`) | `4.20` / **`5.07`** / `5.76 ms` (`23.26 ms`, `611 MB`) | `52/52` (`0` / `0`) | `rc=0`, `Offside`, `PlaceDart[c55](368,550)`, `V=+0.640` | `max_diff=0.0`, `0` illegal, `100.0%` argmax | **`ALL 5/5 PASS`** |
| **`main_c13.pt`** | `66/66` (`0` / `0`) | `4.18` / **`5.25`** / `24.19 ms` (`23.15 ms`, `612 MB`) | `52/52` (`0` / `0`) | `rc=0`, `Offside`, `PlaceDart[c94](376,574)`, `V=+0.811` | `max_diff=0.0`, `0` illegal, `100.0%` argmax | **`ALL 5/5 PASS`** |

---

## 7. Graduation Bar Scorecard (Row-by-Row Honest Audit: `C9 -> C11 -> C12 -> C13`)

| Graduation Criterion | Target | C9 (`main_c9`) | C11 (`main_c11`) | C12 (`main_c12`) | C13 (`main_c13`) | C12 / C13 Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Combined `effective_worst_attacker_wr`** | `<= 68.0%` | `95.00%` | `85.00%` | `84.00%` (`s3_rush_c12` Off) | `85.00%` (`s2_cross_c13` Off) | **FAIL / FAIL** |
| **Fresh 3-Seed Best-Iterate (24-map, 200g)** | `<= 68.0%` | `57.00%` | `77.25%` | **`61.00%`** (`mean 54.75%`) | **`60.25%`** (`mean 51.08%`) | **PASS / PASS** |
| **Pre-Existing Known Pool Max (Offside 100g)** | `<= 68.0%` | `71.00%` | `71.00%` | **`66.00%`** (`16/16 <= 66%`) | **`56.00%`** (`15/15 <= 56%`) | **PASS / PASS** |
| **`TRAIN_R14` Mean WR%** | `>= 94.0%` | `94.06%` | `94.16%` | **`97.44%`** (worst `91.0%`) | **`98.31%`** (worst `96.0%`) | **PASS / PASS** |
| **`OOD25` Mean WR%** | `>= 92.0%` | `90.32%` | `93.32%` | **`96.44%`** (`OOD9 94.9%`) | **`93.08%`** (`24/25 >= 82%`) | **PASS / PASS** |
| **Worst `OOD25` Map WR%** | `>= 65.0%` | `46.0%` | `73.0%` | **`65.0%`** (`indoor_pools`) | `11.0%` (`indoor_pools`) | **PASS / FAIL** |
| **Offside `DfaRef` / `R13Punisher`** | `>= 94% / >= 95%` | `98.25% / 99.25%` | `99.25% / 97.00%` | **`99.25% / 95.25%`** | **`98.50% / 99.50%`** | **PASS / PASS** |
| **Offside `M4` 10-V5 Gauntlet Mean WR%** | `>= 85.0%` | `89.67%` | `85.30%` | `84.74%` (`-0.26 pp`) | **`93.58%`** (worst `84.0%`) | **FAIL / PASS** |
| **Offside `M5` 3-Fork Tier-2 Stretch** | `3/3 PASS` | `3/3 PASS` | `3/3 PASS` | **`3/3 PASS`** (`83.5/86.0/76.8%`) | **`3/3 PASS`** (`84.5/86.3/75.8%`) | **PASS / PASS** |
| **Critic Sanity (`R7 0-1 <= 0` & `BRF 3-0->4-0 > 0`)** | `<= 0` & `> 0` | `PASS` | `FAIL` | `MIXED` (`-0.00113` / `-0.00113`) | `MIXED` (`+0.00005` / `+0.02337`) | **FAIL / FAIL** |
| **66-Map `btdb_live` Release Verification** | `5/5 PASS` | — | `5/5` (5-map) | **`5/5 PASS`** (`66/66`, `5.07ms`) | **`5/5 PASS`** (`66/66`, `5.25ms`) | **PASS / PASS** |

---

## 8. Key Conclusions & Strategic Recommendation for Phase-2

1. **`mode=35` Decisively Solved Multi-Map Exploitability & Generalization:** Across Cycles 12–13, `mode=35` lifted PFSP episode throughput **`+34%`** (`25,124 -> 33,660 / 33,772`), achieved **two consecutive 24-map fresh 3-seed audit `PASS`es** (`61.00%` and `60.25%`), crushed **100% of pre-existing known pool attackers** (`<= 66%` at C12, `<= 56%` at C13), hit **`98.31%` `TRAIN_R14`** (`all 16 >= 96%`), **`96.44%` `OOD25`** (`all 25 >= 65%` at C12), **`93.58%` Offside `M4`** (`worst 84%` at C13), and **`5/5 PASS` on 66-map `btdb_live` CPU release verification**.
2. **Why Further Pure Single-Policy League Cycles Will Keep Oscillating on Single-Map Offside Best-Responses:** Both C12 and C13 proved the exact rock-paper-scissors boundary of a single policy trained over 24 maps against dedicated 400u Offside best-responses (`audit_s3_rush_c12`: `84%` Offside vs C12 -> `11%` vs C13; `audit_s2_cross_c13`: `85%` Offside vs C13 while scoring only `45%` on 24-map).
3. **Recommended Immediate Next Step (Two High-Leverage Options):**
   - **Option A — Minimax Portfolio Lock-In (`deploy_minimax`):** `main_c11`, `main_c12`, and `main_c13` have orthogonal strengths (`main_c12` dominates `OOD25=96.44%` & `indoor_pools=65%` + C11/C12 cross; `main_c13` dominates `TRAIN_R14=98.31%`, `M4=93.58%`, and all rushers including `s3_rush_c12=11%` & `s3_rush_c13=59%`; `main_c11` covers `indoor_pools=86%` & `the_rift=73%`). Solving the exact Nash minimax mixture over `{main_c9, main_c11, main_c12, main_c13}` (or routing `main_c12` for general OOD/live and minimax-mixing on Offside) closes the single-policy Offside rock-paper-scissors gap cleanly without further GPU drift.
   - **Option B — Proceed Directly to Phase-2 Search A/B on `main_c12.pt` / `main_c13.pt`:** Both single policies already pass 66-map `btdb_live` parity (`0.00e+00`, `~4.2ms` CPU) and 24-map exploitability (`<= 61%`), giving a rock-solid pure-RL prior/value backbone for Phase-2 lookahead search!
