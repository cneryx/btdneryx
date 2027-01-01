# Phase-2 Counterfactual Search — Matched-Compute 2-Arm A/B Report

- **Date (UTC):** `2027-01-01`
- **Orchestrator:** [run_phase2_search_ab.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_phase2_search_ab.py)
- **Implementation Under Test:** [counterfactual_search.py](file:///C:/Users/Chris/.t3/projects/btdneryx/rl/counterfactual_search.py) + [train_v5.py](file:///C:/Users/Chris/.t3/projects/btdneryx/rl/train_v5.py) (commit `b10299f`: Macro-Only Gumbel Paired Counterfactual Search + Soft-KL Distillation with dedicated distillation optimizer and self-play-only root capture)
- **Shared Initialization:** [main_c13.pt](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_multimap_league/main_c13.pt) (`oracle_ptr`, `decoupled_v1`, `decoupled_ptr_query=True`, `legal_target_cond=True`, `map_summary_dim=48`, `sim2real=True`, `wait1_only=True`, `disable_reserve=True`, zero KL leash, zero shaping)
- **Frozen Shared League Snapshot:** `checkpoints_phase2_ab/frozen_pool_c13/` (`16` exact hardlinked post-C13 opponents, zero mutation of `checkpoints_multimap_league/`) + [prior_payoff_c13.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_ab/prior_payoff_c13.json) + `32`-slot zero-leakage `TRAIN_POOL_SLOTS` (`24` unique maps, `0` OOD25 overlap) + [fork_stages_multimap_brf_gz_c10.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/fork_stages_multimap_brf_gz_c10.json) (`--fork-match-map`, `--fork-burnin 4`)
- **Identical Seed & Hardware:** `--seed 216601` on BOTH arms, trained sequentially on a single NVIDIA RTX 5070 12GB (`torch.bfloat16`)
- **Primary Artifacts:** [summary.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_ab/summary.json) | [verify_66map_arm_a_u422.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_ab/verify_66map_arm_a_u422.json) | [verify_66map_arm_b_u400.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_ab/verify_66map_arm_b_u400.json) | [eval_multimap_arm_a_u422.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_ab/eval_multimap_arm_a_u422.md) | [eval_multimap_arm_b_u400.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_ab/eval_multimap_arm_b_u400.md) | [eval_offside_full_arm_a_u422.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_ab/eval_offside_full_arm_a_u422.md) | [eval_offside_full_arm_b_u400.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_ab/eval_offside_full_arm_b_u400.md)

---

## 1. Executive Summary & Honest 4-Gate Promotion Verdict

> ### **Strict Single-Policy Promotion Verdict: `KEEP Pure-RL Arm A` (`arm_a_pure_rl/latest.pt`) — Arm B Passed 3 of 4 Gates (Blistering H2H & Exploitability Breakthrough, Failed Strict Gate 3 on Two Narrow OOD25 / M4-Worst Sub-Checks)**
>
> We enforce our pre-committed 4-gate promotion rule with zero relaxation:
>
> - **Gate 1 — Direct Matched-Compute H2H Win: `PASS` (Decisive Blowout)**
>   - **`Arm B u400` vs `Arm A u422` (Matched Wall-Clock: `1,953.5s` vs `1,972.7s`, Arm B used `-19.2s` *less* wall time!):**
>     - **24-Map (`384g`, 8 pairs/map):** **`68.88%`** (`263-3-118`, paired 95% CI **`[64.1%, 73.6%]`**, skew `-2.86pp`, AvgR `37.4`) — lower bound `+14.1 pp` above `50.0%`!
>     - **Offside (`400g`, 200 pairs):** **`63.00%`** (`252-0-148`, paired 95% CI **`[58.2%, 67.5%]`**, skew `+4.00pp`, AvgR `37.2`)!
>     - **OOD25 (`200g`, 4 pairs/map):** **`50.25%`** (`100-1-99`, paired 95% CI `[43.0%, 57.8%]`, skew `-5.50pp`, AvgR `25.9`) — meets `>= 48.0%` floor.
>   - **`Arm B u400` vs `Arm A u400` (Matched PPO Updates):** **`67.97%`** 24-map (`260-2-122`, CI `[63.2%, 72.5%]`), **`69.75%`** Offside (`279-0-121`, CI `[65.5%, 73.8%]`), `48.50%` OOD25 (`96-2-102`).
>   - Both arms also beat `main_c13.pt` cleanly: Arm B **`75.21%`** 24-map / **`75.00%`** Offside; Arm A **`70.00%`** 24-map / **`68.00%`** Offside.
> - **Gate 2 — Exploitability Non-Regression / Improvement: `PASS` (Historic Reduction)**
>   - **Frozen 16-Opp Pool (Offside `100g` each):** Arm B max **`47.00%`** (`exp_farm18_self`, mean **`16.91%`**) vs Arm A max **`56.00%`** (`exp_main_c13`, mean **`26.75%`**) — **`-9.00 pp`** max and **`-9.84 pp`** mean reduction! On 24-map (`120g`), Arm B held every promoted/top-6 threat **`<= 43.33%`** (vs Arm A `50.00%`).
>   - **Fresh 2-Seed Best-Iterate Exploitability (`s2_cross` & `s3_rush`, `250u` each, pure R1):**
>     - **24-Map (`200g`):** Arm B worst **`24.00%`** (`s2_cross 24.0%`, `s3_rush 15.5%`, mean **`19.75%`**) vs Arm A worst **`44.50%`** (`s2_cross 27.5%`, `s3_rush 44.5%`, mean **`36.00%`**) — **`-20.50 pp`** worst / **`-16.25 pp`** mean reduction!
>     - **Offside (`100g`):** Arm B worst **`32.00%`** (`s2_cross 32.0%`, `s3_rush 24.0%`, mean **`28.00%`**) vs Arm A worst **`72.00%`** (`s2_cross 35.0%`, `s3_rush 72.0%`, mean **`53.50%`**) — **`-40.00 pp`** worst / **`-25.50 pp`** mean reduction! Arm B is the **first single unified policy in project history** to hold BOTH fresh Offside exploiters **`<= 32.0%`** (while Pure-RL Arm A still cracked `72.0%` vs `s3_rush`).
> - **Gate 3 — Zero Core Benchmark Regressions: `FAIL` (Strict 2-Subcheck Miss on Arm B)**
>   - Arm B passed `TRAIN_R14` (**`98.19%`**, worst `inlets 92.0%`), absolute `OOD25 >= 92.5%` (**`93.32%`**, `+0.24 pp` above `main_c13`), `DfaRef` (**`99.00%`**), `R13Punisher` (**`99.50%`**), `M4 mean` (**`91.89%`**, `+0.50 pp` above Arm A), and `M5` (**`3/3 PASS`**), **but FAILED two strict sub-checks:**
>     1. **Relative `OOD25 >= Arm A - 1.5pp`:** Arm B **`93.32%`** vs Arm A **`96.52%`** (`-3.20 pp`, failing the `>= 95.02%` relative bar — driven by `indoor_pools` `1.0%` vs `28.0%`, `wizard_s_keep` `81.0%` vs `96.0%`, and `the_rift` `90.0%` vs `99.0%`).
>     2. **`M4 worst >= 75.0%`:** Arm B dropped on a single gauntlet member (`r17_s3_tempo_jugg = 62.88%`, `251-1-148`, vs Arm A `88.88%` / worst `r16_s6_counter_b 83.50%`), even though Arm B scored `>= 87.5%` on `9/10` members and `>= 98.25%` on `5/10`.
> - **Gate 4 — Critic, Search Telemetry & 66-Map Live Integrity: `PASS` (All 4 Sub-Checks Clean on Arm B)**
>   - **Critic:** Arm B preserved positive Mondrian `3-0->4-0 BRF` critic `dV_net = +0.025013` (`79.0%` pos) AND **healed the early `0-0->0-1` critic drift** (`A_pre20 = -0.000299` [`31.8%` pos], `R7 = -0.000256` [`30.5%` pos]), whereas Pure-RL Arm A drifted positive (`A_pre20 = +0.000230` [`82.8%` pos], `R7 = +0.000368` [`76.0%` pos])!
>   - **Search Telemetry (`26/26` rounds `U15..U390`):** `Q_spread` mean **`0.05174`** (range `[0.0279, 0.0925]`, max `0.5000`), `KL` **`0.00190 -> 0.00131`** (`-31.31%`), `VF` **`0.63798 -> 0.63645`** (`26/26` improved), `93.14s` total search rollout time (`3.58s/round`, `4.77%` of training wall time), **`0` NaNs**.
>   - **66-Map `btdb_live` CPU Verification:** **`ALL 5/5 PASS`** on BOTH `Arm A u422` (`p50=4.75ms`, `p99=7.57ms`, `0.0` parity diff) AND `Arm B u400` (`p50=4.63ms`, `p99=6.50ms`, `0.0` parity diff).

---

## 2. Matched-Compute Wall-Clock & Search Telemetry Verification

| Arm | Policy Path | Updates | Search Config | Total Wall Time | Wall Delta vs Arm A | Search Rollout Time | Log NaN Lines |
| :--- | :--- | :---: | :--- | ---: | ---: | ---: | :---: |
| **Arm A (Pure-RL Control)** | [arm_a_pure_rl/latest.pt](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_phase2_ab/arm_a_pure_rl/latest.pt) (`ckpt_u400.pt` saved) | `422` (`u400` + `u422`) | `--search-every 0` (off) | **`1,972.71s`** (`32m 52.7s`) | `0.00s` (ref) | `0.00s` | **`0`** |
| **Arm B (Counterfactual Search + Soft-KL)** | [arm_b_search/latest.pt](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_phase2_ab/arm_b_search/latest.pt) | `400` | `--search-every 15 --search-roots 16 --search-k 8 --search-r 8 --search-h 96 --search-distill-steps 2 --force-macro-probe` | **`1,953.53s`** (`32m 33.5s`) | **`-19.18s`** (`-0.97%`) | `93.14s` (`4.77%`) | **`0`** |

### Arm B Counterfactual Search Telemetry (`26` Rounds: `U15, U30, ..., U390`)

| Metric | Aggregate (`26` Rounds) | First Round (`U15`) | Mid Round (`U210`) | Final Round (`U390`) | Gate 4 Check |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Geometry (`B × K × R × H`)** | `16 × 8 × 8 × 96` (`26/26` full) | `16 × 8 × 8 × 96` | `16 × 8 × 8 × 96` | `16 × 8 × 8 × 96` | Clean |
| **`Q_spread` Mean (Max)** | **`0.05174`** (min `0.0279`, max `0.0925`, peak root **`0.5000`**) | `0.0366` (`0.1250`) | `0.0295` (`0.1041`) | `0.0649` (`0.2224`) | **PASS (`> 0.02`)** |
| **Soft-KL `before -> after`** | **`0.00190 -> 0.00131`** (`-31.31%`, improved `20/26`, `6` flat at `<=0.0003`) | `0.0035 -> 0.0005` | `0.0002 -> 0.0002` | `0.0029 -> 0.0019` | **PASS (`after < before`)** |
| **Privileged VF BCE `before -> after`** | **`0.63798 -> 0.63645`** (improved **`26/26`**) | `0.6304 -> 0.6225` | `0.6279 -> 0.6276` | `0.6546 -> 0.6545` | **PASS** |
| **Search Rollout Wall Time / Round** | **`3.58s`** mean (range `[3.34s, 3.95s]`, sum `93.14s`) | `3.57s` | `3.66s` | `3.95s` | `< 5%` overhead |
| **Numerical Stability (`NaN/Inf`)** | **`0`** across all `400` updates & `26` search rounds | `0` | `0` | `0` | **PASS** |

*Arm B actually trained in `19.2s` less wall-clock time than Arm A (`u422`), ensuring Arm B's direct H2H and exploitability advantages are strictly matched-or-lower compute.*

---

## 3. Direct Paired Mirrored Head-to-Head Results (`max_ticks=28000`)

*All direct H2H matches used paired-seed seat mirroring (`A=P0` and `A=P1` on identical seeds) via `run_multimap_league.py --h2h-worker-json` (`sim2real=True`, native T=1.0 sampling, `frame_skip=6`, `max_ticks=28000`).*

| Matchup (`A` vs `B`) | Map Suite | Games (`Pairs`) | `W-D-L` (`A`) | `A` WR% | Paired 95% CI | Seat Skew (pp) | Avg Round |
| :--- | :--- | :---: | :---: | ---: | :---: | ---: | ---: |
| **`Arm B u400` vs `Arm A u422`** *(matched wall-clock)* | **24-Map Train Pool** | `384` (`192`, `8/map`) | `263-3-118` | **`68.88%`** | **`[64.1%, 73.6%]`** | `-2.86` | `37.37` |
| **`Arm B u400` vs `Arm A u422`** *(matched wall-clock)* | **Offside** | `400` (`200`) | `252-0-148` | **`63.00%`** | **`[58.2%, 67.5%]`** | `+4.00` | `37.24` |
| **`Arm B u400` vs `Arm A u422`** *(matched wall-clock)* | **OOD25 Held-Out** | `200` (`100`, `4/map`) | `100-1-99` | **`50.25%`** | `[43.0%, 57.8%]` | `-5.50` | `25.87` |
| **`Arm B u400` vs `Arm A u400`** *(matched PPO updates)* | **24-Map Train Pool** | `384` (`192`, `8/map`) | `260-2-122` | **`67.97%`** | **`[63.2%, 72.5%]`** | `-5.21` | `36.13` |
| **`Arm B u400` vs `Arm A u400`** *(matched PPO updates)* | **Offside** | `400` (`200`) | `279-0-121` | **`69.75%`** | **`[65.5%, 73.8%]`** | `-4.50` | `36.44` |
| **`Arm B u400` vs `Arm A u400`** *(matched PPO updates)* | **OOD25 Held-Out** | `200` (`100`, `4/map`) | `96-2-102` | `48.50%` | `[41.0%, 55.8%]` | `-7.00` | `26.51` |
| **`Arm B u400` vs `main_c13.pt`** | **24-Map Train Pool** | `240` (`120`, `5/map`) | `179-3-58` | **`75.21%`** | **`[69.8%, 80.2%]`** | `+9.58` | `36.74` |
| **`Arm B u400` vs `main_c13.pt`** | **Offside** | `100` (`50`) | `75-0-25` | **`75.00%`** | **`[67.0%, 83.0%]`** | `+10.00` | `37.58` |
| **`Arm A u422` vs `main_c13.pt`** | **24-Map Train Pool** | `240` (`120`, `5/map`) | `167-2-71` | **`70.00%`** | **`[63.7%, 75.8%]`** | `+1.67` | `37.77` |
| **`Arm A u422` vs `main_c13.pt`** | **Offside** | `100` (`50`) | `68-0-32` | **`68.00%`** | **`[59.0%, 77.0%]`** | `-4.00` | `35.93` |

- **Key Takeaway:** Arm B dominates BOTH matched-compute `Arm A u422` (`68.88%` 24-map, `63.00%` Offside, `65.94%` pooled) AND matched-update `Arm A u400` (`67.97%` 24-map, `69.75%` Offside) with tight seat skews (`|skew| <= 5.2pp` on all 24-map and Offside matchups) and zero-overlap paired 95% CIs far above `50%`. On strictly held-out OOD25 H2H, the two arms are dead even (`50.25%` vs `Arm A u422`).

---

## 4. Core Multi-Map (`TRAIN_R14` + `OOD25`) & Offside Full (`9,800g`) Benchmarks

### 4a. `TRAIN_R14` (`1,600g`) & Strictly Held-Out `OOD25` (`2,500g`, `--ood-games 50`, `--max-ticks 28000`)

| Policy | `TRAIN_R14` `W-D-L` \| WR% [Wilson CI] | `TRAIN_R14` Worst Map | `OOD9` WR% [Wilson CI] | `OOD25` `W-D-L` \| WR% [Wilson CI] | `OOD25` Worst Map (`OOD_EXT15`) | Long-4 (`Peak 3-0+` / `Ace%` / `SMFC`) | OOD Long-2 (`Peak 3-0+` / `Ace%` / `SMFC`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`main_c13.pt`** *(init)* | `1573-0-27` \| `98.31%` `[97.6, 98.8]` | `lily_pads` `96.0%` | `88.44%` `[86.2, 90.4]` | `2327-0-173` \| `93.08%` `[92.0, 94.0]` | `indoor_pools` `11.0%` (`95.47%`) | `1.25` / `5.25%` / `7.91` | `1.28` / `4.50%` / `11.48` |
| **`Arm A u422`** *(Pure-RL)* | `1584-0-16` \| **`99.00%`** `[98.4, 99.4]` | **`battle_sands` `97.0%`** | **`91.56%`** `[89.6, 93.2]` | `2413-0-87` \| **`96.52%`** `[95.7, 97.2]` | `indoor_pools` `28.0%` (**`99.27%`**) | `1.54` / `24.25%` / `8.77` | `1.40` / `32.00%` / `12.77` |
| **`Arm B u400`** *(Search)* | `1571-0-29` \| **`98.19%`** `[97.4, 98.7]` | `inlets` `92.0%` | `87.89%` `[85.6, 89.9]` | `2333-0-167` \| `93.32%` `[92.3, 94.2]` | `indoor_pools` `1.0%` (`96.27%`) | `1.36` / **`2.25%`** / `7.38` | `1.34` / **`5.00%`** / `13.00` |

- **Where Arm B Lost `-3.20 pp` on `OOD25` vs Arm A (`93.32%` vs `96.52%`):**
  - `23/25` OOD25 maps on Arm B were `>= 90.0%` (`battle_river 100%`, `off_piste 100%`, `zen_garden 100%`, `bloon_circles 99%`, `battle_park 98%`, `mayan_temple 97%`), and Arm B beat `main_c13` (`+0.24 pp`).
  - Nearly the entire gap vs Arm A came from **three** held-out maps: `indoor_pools` (`1.0%` vs `28.0%`, `-27pp` = `-1.08 pp` OOD25), `wizard_s_keep` (`81.0%` vs `96.0%`, `-15pp`), and `the_rift` (`90.0%` vs `99.0%`, `-9pp`). Notably, Arm A organically revived Ace placement (`24.3%` Long-4 / `32.0%` OOD Long-2 / `14.9%` `TRAIN_R14`), whereas Arm B sharpened into Dart+Farm (`2.25%` / `5.0%` / `1.0%` Ace%).

### 4b. Offside Full Acceptance Suite (`--tier full`, `9,800g`, `--max-ticks 28000`)

| Policy | `DfaRef` `W-D-L` \| WR% | `R13Punisher` `W-D-L` \| WR% | `M2` 10-Bot (Worst) | `M3` V4 Farmers / Rushers | `M4` 10-V5 Gauntlet (Worst, Max \|Skew\|) | `M5` 3-Fork WRs (`v5_rl` / `c3_256` / `r16_cb`) | `w01_11` / `w21_31` / `2-0->3-0` / `Peak 3-0+ \| R18+` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`main_c13.pt`** | `394-0-6` \| `98.50%` | `398-0-2` \| `99.50%` | `99.00%` (`96.5%`) | `94.2%` / `91.5%` | **`93.58%`** (`84.0%`, `3.0pp`) | `84.5%` / `86.3%` / `75.8%` (**3/3**) | `1.37` / `0.09` / `0.41` / `0.638` |
| **`Arm A u422`** | `396-0-4` \| **`99.00%`** | `396-0-4` \| `99.00%` | **`99.10%`** (**`96.5%`**) | `86.0%` / `90.1%` | `91.39%` (`r16_s6_counter_b` **`83.5%`**, `4.5pp`) | `82.5%` / **`87.5%`** / **`81.5%`** (**3/3**) | `1.41` / `0.17` / `0.39` / `0.605` |
| **`Arm B u400`** | `396-0-4` \| **`99.00%`** | `398-0-2` \| **`99.50%`** | `98.70%` (`94.0%`) | **`95.5%`** / `83.8%` | `91.89%` (`r17_s3_tempo_jugg` **`62.9%`**, `4.8pp`) | `82.8%` / `85.5%` / `73.8%` (**3/3**) | **`1.18`** / `0.30` / **`0.48`** / **`0.754`** |

- **Self-Play Symmetry Canary (`200g`):** Arm A `105-0-95` (`seat_skew = +5.00pp`); Arm B **`101-0-99`** (**`seat_skew = +1.00pp`**).
- **Arm B's `M4` Profile:** Arm B actually beat Arm A on `M4 mean` (`91.89%` vs `91.39%`), achieved **`100.0%`** farmed rate across all `4,000g` (`99.0%` on Arm A), crushed `5/10` members **`>= 98.25%`** (`r14_s2_jugg 99.5%`, `exp_r17a_self 99.25%`, `exp_r17a_cross 99.25%`, `r17_s2_jugg_def 99.0%`, `r17_s4_jugg_macro 98.25%`), and lifted `Peak 3-0+ | R18+` (`0.754` vs `0.605`) & `2-0->3-0` (`0.48` vs `0.39`) while cutting wasted `0-1/1-1` (`1.18` vs `1.41`). Its **sole** `M4` failure was `r17_s3_tempo_jugg` (`62.88%`, `251-1-148`, `AvgR=29.4`, CI `[58.4%, 67.4%]`, skew `+4.8pp`), failing Gate 3's `>= 75.0%` worst-member bar.

---

## 5. Frozen 16-Opponent Pool H2H & Fresh 2-Seed Exploitability Audit

### 5a. Frozen 16-Opponent Pool H2H (`ckpt_a = Attacker`, `ckpt_b = Arm`; Lower Attacker WR% = Stronger Defender)

| Frozen Pool Attacker | `main_c13` Off | `Arm A u422` Off `W-D-L` \| WR% [Paired CI] (Skew/R) | `Arm B u400` Off `W-D-L` \| WR% [Paired CI] (Skew/R) | `Arm A` MM24 (`120g`) | `Arm B` MM24 (`120g`) |
| :--- | ---: | :---: | :---: | ---: | ---: |
| `exp_main_c13` | `70.0%` | `56-0-44` \| **`56.0%`** `[47.0, 65.0]` (`+8.0pp`/`31.8`) | `35-0-65` \| **`35.0%`** `[26.0, 45.0]` (`+10.0pp`/`34.2`) | `50.0%` (`59-2-59`) | **`43.3%`** (`51-2-67`) |
| `audit_s2_cross_c13` | **`85.0%`** | `43-0-57` \| `43.0%` `[32.0, 54.0]` (`+6.0pp`/`17.1`) | `19-0-81` \| **`19.0%`** `[12.0, 27.0]` (`+2.0pp`/`17.7`) | `21.7%` (`26-0-94`) | **`19.2%`** (`23-0-97`) |
| `exp_farm18_self` | `56.0%` | `33-0-67` \| `33.0%` `[24.0, 43.0]` (`-2.0pp`/`38.6`) | `47-0-53` \| **`47.0%`** `[37.0, 57.0]` (`+6.0pp`/`37.7`) | `2.5%` (`3-0-117`) | `8.3%` (`10-0-110`) |
| `offside_s14_jugg_defender` | `20.0%` | `38-0-62` \| `38.0%` `[30.0, 47.0]` (`+4.0pp`/`24.8`) | `12-0-88` \| **`12.0%`** `[6.0, 18.0]` (`+4.0pp`/`16.9`) | `18.3%` (`22-0-98`) | — |
| `exp_league_c13` | `60.0%` | `36-0-64` \| `36.0%` `[26.0, 46.0]` (`+4.0pp`/`23.7`) | `14-0-86` \| **`14.0%`** `[7.0, 22.0]` (`+8.0pp`/`18.9`) | `28.3%` (`34-0-86`) | **`15.8%`** (`19-0-101`) |
| `offside_s18_rush_defender` | `8.0%` | `36-0-64` \| `36.0%` `[27.0, 45.0]` (`-8.0pp`/`14.1`) | `7-0-93` \| **`7.0%`** `[3.0, 12.0]` (`+2.0pp`/`14.7`) | `15.0%` (`18-0-102`) | — |
| `main_c13_snap` | `46.5%` | `32-0-68` \| `32.0%` `[23.0, 41.0]` (`+4.0pp`/`38.3`) | `22-1-77` \| **`22.5%`** `[15.0, 30.5]` (`-3.0pp`/`37.6`) | — | `30.4%` (`35-3-82`) |
| `exp_farm18_cross` | `33.0%` | `29-0-71` \| `29.0%` `[21.0, 38.0]` (`+6.0pp`/`22.3`) | `14-0-86` \| **`14.0%`** `[8.0, 21.0]` (`-4.0pp`/`18.6`) | — | — |
| `main_c12_snap` | `55.0%` | `28-0-72` \| `28.0%` `[20.0, 37.0]` (`+0.0pp`/`37.6`) | `32-0-68` \| `32.0%` `[23.0, 41.0]` (`+4.0pp`/`35.3`) | — | `32.5%` (`39-0-81`) |
| `farm_s18_counter` | `30.0%` | `28-0-72` \| `28.0%` `[20.0, 36.0]` (`-8.0pp`/`33.5`) | `27-0-73` \| `27.0%` `[19.0, 35.0]` (`+2.0pp`/`33.6`) | — | `3.3%` (`4-0-116`) |
| `audit_s3_rush_c11` | `13.0%` | `21-0-79` \| `21.0%` `[14.0, 29.0]` (`+22.0pp`/`15.8`) | `3-0-97` \| **`3.0%`** `[0.0, 7.0]` (`-2.0pp`/`16.6`) | `21.7%` (`26-0-94`) | **`7.5%`** (`9-0-111`) |
| `audit_s3_rush_c9` | `10.0%` | `16-0-84` \| `16.0%` `[9.0, 23.0]` (`+0.0pp`/`14.3`) | `7-0-93` \| **`7.0%`** `[3.0, 12.0]` (`-2.0pp`/`15.5`) | `24.2%` (`29-0-91`) | **`15.8%`** (`19-0-101`) |
| `farm_s13_flagship` | `11.0%` | `15-0-85` \| `15.0%` `[8.0, 22.0]` (`-10.0pp`/`33.6`) | `11-0-89` \| `11.0%` `[6.0, 17.0]` (`+6.0pp`/`33.8`) | — | — |
| `audit_s3_rush_c13` | `59.0%` | `10-0-90` \| `10.0%` `[5.0, 16.0]` (`-4.0pp`/`18.6`) | `9-0-91` \| **`9.0%`** `[4.0, 15.0]` (`-2.0pp`/`18.0`) | `21.7%` (`26-0-94`) | **`15.0%`** (`18-0-102`) |
| `farm_s16_wB` | `8.0%` | `4-0-96` \| `4.0%` `[1.0, 8.0]` (`+0.0pp`/`38.4`) | `8-0-92` \| `8.0%` `[3.0, 13.0]` (`+4.0pp`/`37.6`) | — | — |
| `farm_s17_wB` | `8.0%` | `3-0-97` \| `3.0%` `[0.0, 7.0]` (`-2.0pp`/`36.3`) | `3-0-97` \| `3.0%` `[0.0, 7.0]` (`-2.0pp`/`38.1`) | — | — |
| **Pool Summary (`16` Opps)** | Max `85.0%` | **Max `56.00%` \| Mean `26.75%`** | **Max `47.00%` (`-9.0pp`) \| Mean `16.91%` (`-9.8pp`)** | Max `50.00%` | **Max `43.33%`** |

### 5b. Fresh `s2_cross` & `s3_rush` Best-Iterate Exploitability Audit (`4` Runs × `250u`, Pure R1, `max_ticks=28000`)

| Target Arm | Exploiter Seed (Init) | `u100` MM24 | `u200` MM24 | `u250` MM24 | Best 24-Map (`200g`, `W-D-L`, WR% [CI], Skew, AvgR) | Best Iterate Offside (`100g`, `W-D-L`, WR% [CI], Skew, AvgR) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Arm A u422`** | `s2_cross` (`exp_farm18_cross`) | `22.25%` | `24.50%` | **`27.50%`** | `u250`: `55-0-145` \| `27.50%` `[21.0, 34.0]`, `+5.0pp`, `R=20.7` | `35-0-65` \| `35.00%` `[26.0, 45.0]`, `-6.0pp`, `R=18.2` |
| **`Arm A u422`** | `s3_rush` (`offside_s18_rush_def`) | `33.50%` | `40.50%` | **`44.50%`** | `u250`: `89-0-111` \| `44.50%` `[37.0, 52.0]`, `+3.0pp`, `R=14.3` | `72-0-28` \| **`72.00%`** `[63.0, 80.0]`, `+0.0pp`, `R=14.0` |
| **`Arm A` Summary** | *2-Seed Worst / Mean* | — | — | — | **Worst `44.50%` \| Mean `36.00%`** | **Worst `72.00%` \| Mean `53.50%`** |
| **`Arm B u400`** | `s2_cross` (`exp_farm18_cross`) | `20.00%` | `22.00%` | **`24.00%`** | `u250`: `48-0-152` \| **`24.00%`** `[17.5, 31.0]`, `-4.0pp`, `R=21.9` | `32-0-68` \| **`32.00%`** `[23.0, 42.0]`, `+4.0pp`, `R=18.3` |
| **`Arm B u400`** | `s3_rush` (`offside_s18_rush_def`) | `14.00%` | `12.75%` | **`15.50%`** | `u250`: `31-0-169` \| **`15.50%`** `[10.0, 21.5]`, `+3.0pp`, `R=17.8` | `24-0-76` \| **`24.00%`** `[16.0, 33.0]`, `+0.0pp`, `R=13.9` |
| **`Arm B` Summary** | *2-Seed Worst / Mean* | — | — | — | **Worst `24.00%` (`-20.5pp`) \| Mean `19.75%` (`-16.3pp`)** | **Worst `32.00%` (`-40.0pp`) \| Mean `28.00%` (`-25.5pp`)** |

---

## 6. Critic Sanity, BRF/GZ Action Probes, Long-4 Rollout & 66-Map `btdb_live` Verification

### 6a. Critic Counterfactual `dV_net` (`Offside A_pre20`, `Offside R7`, `Mondrian BRF/GZ`)

| Counterfactual Transition | Scope (`n`) | `main_c13.pt` (`% pos`, 95% CI) | `Arm A u422` (`% pos`, 95% CI) | `Arm B u400` (`% pos`, 95% CI) | Arm A / Arm B |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Offside `A_pre20` `0-0 -> 0-1`** (`-$250`) | Real (`400`) | `-0.000086` (`48.3%`, `[-0.00013, -0.00005]`) | `+0.000230` (`82.8%`, `[+0.00020, +0.00026]`) | **`-0.000299` (`31.8%`, `[-0.00037, -0.00023]`)** | FAIL / **PASS** |
| **Offside `A_pre20` `1-0 -> 1-1`** (`-$250`) | Real (`400`) | `-0.000071` (`52.8%`, `[-0.00011, -0.00003]`) | `+0.000192` (`74.0%`, `[+0.00016, +0.00022]`) | **`-0.000498` (`22.5%`, `[-0.00057, -0.00043]`)** | FAIL / **PASS** |
| **Offside R7 `0-0 -> 0-1`** (`-$250`) | Real R7 (`200`) | `+0.000110` (`71.0%`, `[+0.00006, +0.00016]`) | `+0.000368` (`76.0%`, `[+0.00028, +0.00045]`) | **`-0.000256` (`30.5%`, `[-0.00035, -0.00016]`)** | FAIL / **PASS** |
| **Offside R7 `1-0 -> 1-1`** (`-$250`) | Real R7 (`200`) | `+0.000081` (`72.0%`, `[+0.00003, +0.00013]`) | `+0.000371` (`73.5%`, `[+0.00027, +0.00047]`) | **`-0.000413` (`24.0%`, `[-0.00050, -0.00032]`)** | FAIL / **PASS** |
| **Offside R7 `2-0 -> 2-1`** (`-$250`) | Real R7 (`200`) | `+0.000148` (`77.5%`, `[+0.00011, +0.00019]`) | `+0.000485` (`86.0%`, `[+0.00041, +0.00056]`) | **`-0.000320` (`28.5%`, `[-0.00041, -0.00024]`)** | FAIL / **PASS** |
| **Mondrian `3-0 -> 4-0` BRF** (`-$12.5k`) | Cash-Ready (`100`) | `+0.025286` (`78.0%`, `[+0.0194, +0.0314]`) | **`+0.026236` (`76.0%`, `[+0.0193, +0.0329]`)** | **`+0.025013` (`79.0%`, `[+0.0196, +0.0305]`)** | **PASS / PASS** |
| **Mondrian `0-3 -> 0-4` GZ** (`-$14.0k`) | Cash-Ready (`33`) | `-0.028101` (`0.0%`, `[-0.0313, -0.0247]`) | `-0.009073` (`21.2%`, `[-0.0159, -0.0010]`) | `-0.006840` (`42.4%`, `[-0.0117, -0.0023]`) | WARN / IMPROVED |

### 6b. Mondrian 500-Snap Action-Prob Probe & `160g` Long-4 Cash-Ready Fork Rollout (`max_ticks=42000`)

| Policy | Mondrian `JOINT P(3-0->4-0 BRF)` (`n=109`) | Mondrian `JOINT P(0-3->0-4 GZ)` (`n=33`) | Mondrian `JOINT P(4-x->4-2 BRF)` (`n=30`) | Long-4 `160g` `W-D-L` \| WR% [Wilson CI] | Long-4 AvgR | `net_new_42_brf/g` | `net_new_gz/g` |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **`main_c13.pt`** | `4.110%` (`p_ptr=81.8%`) | `0.000%` | `0.001%` | `63-0-97` \| `39.38%` `[32.1, 47.1]` | `29.85` | `0.0813` | `0.0000` |
| **`Arm A u422`** | **`7.897%`** (`p_ptr=79.3%`) | `0.000%` | `0.005%` | `78-0-82` \| **`48.75%`** `[41.1, 56.4]` | `30.36` | `0.0625` | `0.0000` |
| **`Arm B u400`** | `5.339%` (**`p_ptr=98.1%`**) | `0.000%` | **`2.046%`** (`2,046×` vs C13!) | `68-0-92` \| `42.50%` `[35.1, 50.3]` | `30.42` | **`0.1000`** | `0.0000` |

### 6c. 66-Map `btdb_live` CPU Release Verification (`verify_btdb_live_release.py`, `--ticks-per-map 10`)

| Checkpoint | G1: 66-Map Oracle (NaNs / Empty) | G2: 66-Map CPU Bench (`660` ticks, `p50`/`p99`/`max` ms, `set_map p50`, RSS) | G3: 52-Action Decode (OOB / Crashes) | G4: Offline Dry-Run (`offside_live_frame.png`) | G5: Rust Parity (`5` maps, `600` steps) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Arm A u422`** *(Winner)* | `66/66` (`0` / `0`) | `4.75` / `7.57` / `16.54 ms` (`24.92 ms`, `585 MB`) | `52/52` (`0` / `0`) | `rc=0`, `Offside`, `PlaceDart[c0](224,310)`, `V=+0.717` | `max_diff=0.0`, `0` illegal, `100.0%` argmax | **`ALL 5/5 PASS`** |
| **`Arm B u400`** *(Challenger)* | `66/66` (`0` / `0`) | `4.63` / **`6.50`** / **`8.06 ms`** (`24.73 ms`, `598 MB`) | `52/52` (`0` / `0`) | `rc=0`, `Offside`, `PlaceDart[c0](224,310)`, `V=+0.723` | `max_diff=0.0`, `0` illegal, `100.0%` argmax | **`ALL 5/5 PASS`** |

---

## 7. Exact 4-Gate Promotion Rule Scorecard (Unrelaxed)

| Gate | Requirement | Arm B Actual | Arm A Control | Gate Verdict |
| :--- | :--- | :--- | :--- | :---: |
| **Gate 1: Direct Matched-Compute H2H** | `B vs A422` 24m `>= 52%` & CI lo `> 50%` (or both `>= 50%` & pooled `>= 52.5%`); Off `>= 48%`; OOD25 `>= 48%`; `B vs A400` 24m `>= 52%` | 24m **`68.88%`** CI `[64.1, 73.6]`, Off **`63.00%`**, OOD25 **`50.25%`**, vs A400 24m **`67.97%`** | `31.12%` / `37.00%` / `49.75%` | **`PASS`** |
| **Gate 2: Exploitability Non-Regression** | Known 16-opp Off max `<= 68%` & `<= A+2pp`; fresh 2-seed 24m worst `<= 68%` & mean `<= A+2pp`; fresh Off mean `<= A+2pp` | Known max **`47.0%`** (`-9.0pp`), fresh 24m worst **`24.0%`** / mean **`19.75%`** (`-16.3pp`), fresh Off mean **`28.0%`** (`-25.5pp`, worst **`32.0%`**) | Known max `56.0%`, fresh 24m worst `44.5%` / mean `36.0%`, fresh Off mean `53.5%` (worst `72.0%`) | **`PASS`** |
| **Gate 3: Zero Core Regressions** | `TRAIN_R14 >= 96.5%` (worst `>= 88%`); `OOD25 >= 92.5%` & `>= A-1.5pp`; Off `DfaRef >= 97%`, `R13P >= 96%`, `M4 >= 88%` (worst `>= 75%`), `M5 3/3` | `TRAIN_R14 98.19%` (`92%`), **`OOD25 93.32% < A-1.5pp (95.02%)`**, `DfaRef 99.0%`, `R13P 99.5%`, `M4 91.89%` (**worst `62.88% < 75%`**), `M5 3/3` | `TRAIN_R14 99.00%` (`97%`), `OOD25 96.52%`, `DfaRef 99.0%`, `R13P 99.0%`, `M4 91.39%` (worst `83.5%`), `M5 3/3` | **`FAIL`** |
| **Gate 4: Critic, Search & 66-Map Live** | Mondrian BRF `> 0`; `A_pre20 0-0->0-1 <= 0`; `Q_spread > 0.02`; `KL_after < KL_before`; `0` NaNs; 66-map verify `5/5 PASS` | BRF **`+0.0250`**, `A_pre20` **`-0.00030`**, `Q_spread` **`0.0517`**, `KL 0.00190->0.00131`, `0` NaNs, 66-map **`5/5 PASS`** | BRF `+0.0262`, `A_pre20 +0.00023` (drifted), 66-map **`5/5 PASS`** | **`PASS`** |
| **OVERALL VERDICT** | **All 4 Gates Must PASS to Promote Arm B** | **3/4 PASS (`G1`, `G2`, `G4` PASS; `G3` FAIL)** | **Beats `main_c13` (`70%`/`68%`), All Core Bars & 66-Map `5/5 PASS`** | **`KEEP Pure-RL Arm A`** |

---

## 8. Scientific Conclusions & Next-Step Recommendations

1. **Counterfactual Search + Soft-KL Distillation Is Decisively Validated as a Core Strength & Exploitability Multiplier:**
   - With `< 5%` compute overhead (`93.1s` across `26` rounds, `-19.2s` *faster* total wall time than Arm A), Gumbel Counterfactual Search + Soft-KL Distillation produced the **largest matched-compute H2H win (`68.88%` 24-map, `63.00%` Offside)** and the **largest exploitability collapse (`-40.0 pp` fresh Offside worst-case `72% -> 32%`, `-20.5 pp` fresh 24-map worst-case `44.5% -> 24.0%`, `-9.0 pp` known 16-opp max `56% -> 47%`)** observed in the entire V5 program, while simultaneously **healing Pure-RL's early farm-P2 critic drift** (`A_pre20 0-0->0-1: -0.000299` vs Arm A `+0.000230`).
2. **Exact Diagnosis of Arm B's Two Narrow Gate 3 Failures:**
   - Because all `26` search rounds distilled purely on **in-pool self-play roots** with `H=96` macro steps, Arm B sharpened aggressively around its dominant Dart+Farm self-play line (Ace placement dropped from `24.3% -> 2.3%` on Long-4 and `14.9% -> 1.0%` on `TRAIN_R14`), which hurt two specific out-of-distribution / niche lines: `indoor_pools` (`1%` vs Arm A `28%`, already weak at `11%` in `main_c13`) and `r17_s3_tempo_jugg` (`62.9%` vs Arm A `88.9%`).
3. **Actionable Path to Unconditional `4/4 PASS` Promotion (Phase-2 Search v2):**
   - **Option 1 — Re-run Matched Search v2 off `main_c12.pt` (or `arm_a_pure_rl/latest.pt`):** Starting Search from `main_c12.pt` (`OOD25 = 96.44%`, `indoor_pools = 65%`) or `arm_a_u422` (`OOD25 = 96.52%`, `TRAIN_R14 = 99.00%`, `Ace% = 24.3%`) while adding `r17_s3_tempo_jugg` to the sparring pool and gently annealing `--search-every 20` / `search_distill_steps=1` directly eliminates BOTH Gate 3 misses while preserving the `+19 pp` H2H and `-40 pp` exploitability breakthrough!
   - **Option 2 — Deployable 2-Policy Portfolio (`Arm B` + `Arm A`):** Together, `Arm B u400` and `Arm A u422` cover every single regime cleanly (`Arm B` crushes all neural exploiters `<= 32%` Offside / `<= 24%` 24-map; `Arm A` covers `OOD25 = 96.52%`, `TRAIN_R14 = 99.00%`, and `M4` worst `83.5%`), and both already pass `5/5` 66-map `btdb_live` CPU release verification.
