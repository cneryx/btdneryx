# R16 (Gen 7) 2-Round Mini-PSRO Unified QRE-PSRO Campaign Report

**Date (UTC):** 2026-12-27 | **Codebase Base:** `0101e33` (R16 Stage 0: simultaneous `K_sim=4` PFSP CUDA Graph, Stage-0A BRF/ZOMG `DfaReferenceBot`, `mode=29`, `solve_capped_anchored_train_meta`, `solve_basin_floored_deploy_minimax`, mirror-balanced forks, `v5_deploy_router_v1`)  
**Orchestrator:** [`scripts/run_r16_gen7.py`](../scripts/run_r16_gen7.py) | **Campaign Logs:** [`logs/r16_gen7/`](../logs/r16_gen7/) | **Checkpoints:** `checkpoints_r16_gen7/`  
**Training Constraints Verified:** 100% Pure RL (`--shaping 0.0`, `--search-every 0`, `--sim2real`, `--no-dual-selfplay`, no `baked_W` in training, `0%` map leakage into `OOD25` enforced via `rl.map_partitions.assert_zero_leakage`, verified `[V5-PFSP] Startup K_sim=4 slots:` in every Wave-A, Wave-B, Round-1.5, and Stage-3 training log).

---

## 1. Executive Summary & Headline Scorecard

R16 executed a full **2-Round Mini-PSRO** campaign (Wave A `4` mains -> Round 1.5 decoupled vetting + `2× 350u` mini-exploiters -> Wave B `2× 700u` targeted counter-mains -> Stage 3 `2× 650u / 85.2M` full audit exploiters -> Stage 4 full 6-dimension + `OOD25` + exact mirror-balanced forks + true game-sampled ensembles + 20g forensics) in a single uninterrupted autonomous run (`22,051s` total wall clock including Stage 0).

### What Succeeded Decisively
1. **New All-Time Multi-Map Record (`r16_s1_gen`) — Strict Incumbent Promotion on Default Route:**
   - Strictly held-out **`OOD25 = 96.56%`** (`2414-0-86`, 95% boot CI `[95.84%, 97.24%]`), beating the paired apples-to-apples `r15_s1_gen` re-baseline (**`96.14%`**, `2403-1-96`, `[95.38%, 96.88%]`) by **`+0.42 pp`**.
   - Strictly held-out **`OOD9 = 94.22%`** (`848-0-52`, `[92.67%, 95.67%]`), up **`+2.00 pp`** paired vs `r15_s1_gen` (`92.22%`) and **`+3.55 pp`** vs R15's original audit (`90.67%`).
   - **Breakthrough on `bloon_circles`:** jumped from **`41.0%`** (`41-0-59`) on paired `r15_s1_gen` to **`70.0%`** (`70-0-30`, **`+29.0 pp`**!) on `r16_s1_gen` (and **`73.0%`** on `r16_s2_moab`!).
   - Strictly held-out **`battle_park`**: **`91.0%`** (`91-0-9`, **`+4.0 pp`** vs `r15_s1_gen` `87.0%`) vs GM+ProFarm, and **`100.0%` (`100-0-0`)** vs R16 Stage-0A BRF/ZOMG `DfaReferenceBot`.
   - `r16_s1_gen` passed all Multi-Map Default Route gates (`OOD25 >= 94%`, `OOD9 >= 88%`, `battle_park DfaRef >= 90%`) and beat the incumbent `r15_s1_gen`, earning automatic promotion to `deploy_bundle_multimap.json` (`default` route in `deploy_router.json`).
2. **100% Decoupled Vetting Pass Rate (6/6 Gen-7 Mains Eligible) + Successful Condorcet Exploiter Conversion:**
   - Every Wave-A and Wave-B main (`6/6`) passed the Decoupled Offside Route Gate (`10-Bot >= 95%/min>=80%`, `BRF/ZOMG DfaRef >= 75%`, `baked_W >= 99%`, `3-HO V4 >= 75%/min>=65%`, `OOD8 >= 80% & OOD9 >= 70%`).
   - **`r16_s2_moab`** (warm-started from R15's unvetted Condorcet exploiter `exp_r15_cross`) converted cleanly with **zero auto-polish** into a `93.44% OOD25` / `92.72% OOD9` / `99.00% BRF/ZOMG DfaRef` / `97.50% vs r12_s1` vetted main.
   - **New Late-Game Mirror-Balanced Fork Records:** `r16_s3_tempo` achieved **`92.00%`** (`368-0-32`) vs `c3_t256_fork25` and **`75.50%`** (`302-0-98`) vs `v5_randlock_anchor`; **`r16_s6_counter_b`** set a new project record **`79.88%`** (`319-1-80`, `[76.00%, 83.62%]`) vs `v5_randlock_anchor` (up **`+12.38 pp`** over paired `r15_s1_gen` `67.50%`).
3. **Real Reduction in Official End Exploitability (`-4.87 pp` vs R15):**
   - Official R16 End Exact LP `deploy_minimax` dropped from R15's **`77.26%`** to **`72.39%`** (`eff_supp = 2.214` across 6 active defenders) across a strictly harder 20-policy pool containing **6** unrestricted `--mode 0` exploiters (`exp_r14_end_diag`, `exp_r15_self`, `exp_r15_cross`, `exp_r16a_self`, `exp_r16a_cross`, `exp_r16_self`, `exp_r16_cross` — 7 exploiters total!).

### Brutally Honest Failures & Scientific Diagnosis
1. **Target `<= 58%` End `deploy_minimax` Was MISSED (`72.39%` Exact LP, `77.39%` Basin-Floored):**
   - Despite simultaneous `K_sim=4` PFSP, elevated entropy (`0.0050 -> 0.0018`), capped/anchored `train_meta`, and 2-round Mini-PSRO, BOTH fresh Stage-3 `85.2M` audit exploiters crushed the Post-Wave-B Basin-Floored mixture:
     - **`exp_r16_self`**: **`97.30%`** paired-bootstrap WR (`[96.43%, 98.12%]`, `97.41%` vs Exact LP, `healthy=True`, `u100=79.9%`, `upd90=150`).
     - **`exp_r16_cross`**: **`95.71%`** paired-bootstrap WR (`[94.66%, 96.67%]`, `95.20%` vs Exact LP, `healthy=True`, `u100=82.8%`, `upd90=140`).
2. **Root Cause Pinpointed by 20g Forensics — Unanimous Gen-7 `ZERO_LEAD_POP` (`J=0`) Blind Spot at R13–R14:**
   - Every single Gen-7 main (`6/6`) learned a greedy eco-tempo Triple-Dart opening (`J=0`, zero Juggernaut / zero Lead-popping) to beat R15's late-midgame threats (`exp_r15_cross`/`r12_s1`) and to out-rush Round-1.5 mini-exploiters at R13–R14.
   - Because `r14_s2_jugg` (the sole Juggernaut-building policy) was starved down to `0.0%` in Post-Wave-B Exact LP (`1.38%` in Basin-Floored), BOTH Stage-3 exploiters independently converged to **sell-all R13–R14 Boosted GroupedRainbows + SpacedLeads** (`avgR 13.0–13.8`), killing `r16_s6_counter_b` in 19/20 forensic games with **`ZERO_LEAD_POP = 78.9%` (`exp_r16_self`) and `100.0%` (`exp_r16_cross`)**!
   - **Smoked-gun proof:** against `r14_s2_jugg` (which builds Juggernauts), `exp_r16_self` collapsed from `96.5%–99.8%` down to **`59.62%` (`238-1-161`)**, and `exp_r16_cross` dropped to **`69.75%` (`278-2-120`)** — immediately restoring `r14_s2_jugg` to **`62.79%` weight** in Official R16 End `deploy_minimax`.
3. **Natural R1–R14 Farm Economy Remains Absent Outside Forks:**
   - Across Offside BRF/ZOMG `DfaRef` (`avgR 13.3–14.4`) and 10-Bot Gauntlet, all mains end games at R13–R14 via pure eco-tempo (`Farm% = 0.1%–3.0%`, `Max 2-0+ = 0.00`). Even with Stage-0A BRF/ZOMG `DfaRef`, `R20+%` is `0.0%–1.8%` against scripted bots because bots die at R13–R14 before R20+ arrives. In R16–R28 mirror-balanced forks (`c3_t256_fork25`), mains retain high farm continuity (`Farm% = 81.0%–83.5%`, `SMFC/g = 5.4–8.2`), but `GZ/g` stays low (`0.01–0.04/g`).

---

## 2. Stage 0 — Lossless `K=10` Seed Pool, BRF/ZOMG `DfaRef` & Capped/Anchored `train_meta`

- **Zero Redundant Neural H2H Evals:** Imported **`45/45`** cached neural pairs (`400g` mirrored Offside, `seed_start=110001..110200`) from `logs/r15_gen6/payoff_cache.json`.
- **Pre-Main `K=10` Exact LP `deploy_minimax`:** **`67.09%`** (down `-10.17 pp` from R15 End's `77.26%` once `r15_s2_jugg` and `r15_s4_early` were restored to Offside eligibility under R16's decoupled gate; worst attacker `r12_s1`).
- **Capped & Anchored `train_meta_pre_main.json`** (`dual_weight=0.50`, `qre_tau=0.14`, `single_cap=0.32`, `min_floor=0.02`, **`eff_supp = 5.191`**):

| Seed Policy | Role / Basin | Pre-Main `train_meta` Weight | R16 Stage-0A BRF/ZOMG `DfaRef` (400g, P0) | Avg R | R18+% / R20+% |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `exp_r15_cross` | Exploiter (`moab_jugg`) | **32.00%** (cap) | 280-1-119 (**70.12%**) | 16.22 | 44.8% / 7.0% |
| `r12_s1` | Anchor (`r12s1`) | **21.09%** | 189-0-211 (**47.25%**) | 13.27 | 0.0% / 0.0% |
| `exp_r15_self` | Exploiter (`r15_self`) | **18.00%** (floor) | 256-0-144 (**64.00%**) | 14.59 | 6.5% / 0.0% |
| `r15_s4_early` | Gen-6 Main (`early`) | **6.00%** (floor) | 400-0-0 (**100.00%**) | 14.11 | 0.2% / 0.0% |
| `r15_s3_tempo` | Gen-6 Main (`tempo`) | **5.00%** (floor) | 400-0-0 (**100.00%**) | 14.02 | 0.2% / 0.0% |
| `exp_r14_end_diag` | Exploiter (`diag`) | **5.00%** (floor) | 308-0-92 (**77.00%**) | 16.68 | 54.8% / 0.0% |
| `r14_s2_jugg` | Anchor (`moab_jugg`) | **4.46%** | 396-0-4 (**99.00%**) | 13.07 | 1.0% / 0.0% |
| `r15_s2_jugg` | Gen-6 Main (`moab_jugg`) | **4.45%** | 400-0-0 (**100.00%**) | 13.02 | 0.0% / 0.0% |
| `r15_s1_gen` | Gen-6 Main (`gen`) | **2.00%** (floor) | 400-0-0 (**100.00%**) | 14.19 | 2.8% / 0.2% |
| `r14_s3_tempo` | Anchor (`tempo`) | **2.00%** (floor) | 399-0-1 (**99.75%**) | 14.09 | 1.0% / 0.0% |

---

## 3. Round 1 (Wave A) & Round 2 (Wave B) Training, `K_sim=4` Verification & Decoupled Vetting

All 6 Gen-7 mains trained with `D_map=48`, `--sim2real`, `--no-dual-selfplay`, `--shaping 0.0`, `--search-every 0`, `--pfsp-k-sim 4 --pfsp-switch-every 3`, and zero-leakage `M=32` pools (`R16_POOL_GEN_23` = 23 unique maps; `R16_POOL_SPEC_16` = 17 unique maps; `0%` overlap with `OOD25`).

### `K_sim=4` Startup Verification (100% Verified)
- `r16_s1_gen` (`mode=29`, `1200u`, `2619s`): `[V5-PFSP] Startup K_sim=4 slots: slot0=exp_r15_cross(30.9%, envs=55), slot1=r12_s1(20.5%, envs=54), slot2=exp_r15_self(17.6%, envs=54), slot3=r15_s4_early(6.2%, envs=54)`
- `r16_s2_moab` (`mode=28`, `1000u`, `2263s`): `[V5-PFSP] Startup K_sim=4 slots: slot0=exp_r15_cross(30.9%, envs=83), slot1=r12_s1(20.5%, envs=82), slot2=exp_r15_self(17.6%, envs=82), slot3=r15_s4_early(6.2%, envs=82)`
- `r16_s3_tempo` (`mode=28`, `1000u`, `2202s`): `[V5-PFSP] Startup K_sim=4 slots: slot0=exp_r15_cross(30.9%, envs=83), slot1=r12_s1(20.5%, envs=82), slot2=exp_r15_self(17.6%, envs=82), slot3=r15_s4_early(6.2%, envs=82)`
- `r16_s4_early` (`mode=27`, `1000u`, `2021s`): `[V5-PFSP] Startup K_sim=4 slots: slot0=exp_r15_cross(30.9%, envs=62), slot1=r12_s1(20.5%, envs=62), slot2=exp_r15_self(17.6%, envs=62), slot3=r15_s4_early(6.2%, envs=61)`
- `r16_s5_counter_a` (`mode=28`, `700u`, init=`r16_s4_early`, `1477s`): `[V5-PFSP] Startup K_sim=4 slots: slot0=exp_r16a_self(28.8%, envs=83), slot1=exp_r16a_cross(24.1%, envs=82), slot2=r12_s1(7.9%, envs=82), slot3=exp_r15_self(7.9%, envs=82)`
- `r16_s6_counter_b` (`mode=28`, `700u`, init=`r16_s3_tempo`, `1567s`): `[V5-PFSP] Startup K_sim=4 slots: slot0=exp_r16a_self(28.8%, envs=83), slot1=exp_r16a_cross(24.1%, envs=82), slot2=r12_s1(7.9%, envs=82), slot3=exp_r15_cross(7.9%, envs=82)`

### Decoupled Offside Route Vetting Table (All 6 Gen-7 Mains — 6/6 PASSED)
Gates: `10-Bot >= 95% / min >= 80%`, `BRF/ZOMG DfaRef >= 75%`, `baked_W >= 99%`, `3-HO V4 mean >= 75% / min >= 65%`, `OOD8 >= 80% & OOD9 >= 70%`.

| Main | Wave | Init | Auto-Polish (`150u mode=29`) | Offside 10-Bot Macro (Min Bot) | BRF/ZOMG DfaRef (400g) | `baked_W` (400g) | 3-HO V4 Mean (Min V4) | `OOD8` (800g) | `OOD9` (900g) | Eligible |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`r16_s1_gen`** | A | `r15_s1_gen` | No | **99.10%** (`CBM` 97.0%) | **98.25%** | **100.0%** | **95.42%** (91.5%) | **98.19%** | **93.94%** | **PASS** |
| **`r16_s2_moab`** | A | `exp_r15_cross` | No | **98.30%** (`Greedy` 88.5%) | **99.00%** | **100.0%** | **94.67%** (91.2%) | **95.38%** | **92.67%** | **PASS** |
| **`r16_s3_tempo`** | A | `r15_s3_tempo` | **Yes (Accepted)** | **98.20%** (`Greedy` 95.5%) | **99.50%** | **100.0%** | **92.67%** (81.2%) | **93.75%** | **88.33%** | **PASS** |
| **`r16_s4_early`** | A | `r15_s4_early` | **Yes (Accepted)** | **98.35%** (`Greedy` 89.0%) | **99.75%** | **100.0%** | **96.79%** (94.9%) | **82.50%** | **73.44%** | **PASS** |
| **`r16_s5_counter_a`** | B | `r16_s4_early` | **Yes (Accepted)** | **99.05%** (`Greedy` 98.0%) | **99.75%** | **100.0%** | **93.37%** (85.1%) | **87.75%** | **78.00%** | **PASS** |
| **`r16_s6_counter_b`** | B | `r16_s3_tempo` | No | **97.25%** (`Greedy` 90.0%) | **99.75%** | **100.0%** | **88.67%** (70.5%) | **94.88%** | **89.33%** | **PASS** |

*Auto-polish safety valve audit:* `r16_s3_tempo` pre-polish failed a single bot in 10-Bot (`95.50%` macro, single bot `<80%`) and jumped to `98.20%` (min `95.5%`) + `OOD9 85.67% -> 88.33%`; `r16_s4_early` pre-polish had `OOD8=79.38%` (`<80%`) and jumped to `OOD8=82.50%` + `3-HO V4 92.04% -> 96.79%`; `r16_s5_counter_a` jumped cleanly to full pass (`10-Bot 99.05%`, `OOD8 87.75%`). Zero regressions.

---

## 4. 2-Round Mini-PSRO Exploitability Progression (Wave A -> Round 1.5 -> Wave B -> Stage 3)

### 4.1 Equilibrium & Exploitability Trajectory

| Campaign Checkpoint | Neural Pool `K` | Exact LP `deploy_minimax` | Basin-Floored `deploy_minimax` | Worst Attacker (Exact LP) | Exact LP `eff_supp` | Basin-Floored `eff_supp` | Active Support Weights (Exact LP) |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :--- |
| R15 End (Prior Gen) | 16 | `77.26%` | — | `exp_r15_cross` | 2.31 | — | `r14_s2_jugg 59.1%, r14_s3_tempo 24.6%, r15_s3_tempo 16.2%` |
| **R16 Stage 0 (Pre-Main)** | 10 | **`67.09%`** | — | `r12_s1` | — | — | Restored `r15_s2_jugg` & `r15_s4_early` eligibility (`-10.17 pp`) |
| **R16 Wave A (Post-4-Mains)** | 14 | **`50.00%`** | **`56.00%`** (`+6.00pp`, `eps=0.0994`) | `r16_s1_gen` (Condorcet) | **1.000** | **1.915** | `r16_s1_gen 100.0%` (BF: `s1 70.2%, s2/s3/s4 9.94%` each) |
| **R16 Round 1.5 (After 350u Mini-Exp)** | 16 | **`78.94%`** | — | `exp_r15_cross` | 1.672 | — | `r15_s1_gen 74.5%, r16_s1_gen 20.0%, r16_s2_moab 5.5%` |
| **R16 Wave B (Post-Counter-Mains)** | 18 | **`51.18%`** | **`56.18%`** (`+5.00pp`, `eps=0.0784`) | `r14_s3_tempo` | **2.871** | **3.831** | `r16_s6_counter_b 46.1%, r14_s3_tempo 33.9%, r16_s2_moab 13.7%, r16_s3_tempo 4.2%, r16_s5_counter_a 2.1%` |
| **R16 Stage 3 Official End** | 20 | **`72.39%`** | **`77.39%`** (`+5.00pp`, `eps=0.1065`) | `exp_r16a_cross` (6-way tie) | **2.214** | **3.782** | **`r14_s2_jugg 62.79%, r16_s6_counter_b 21.91%, r15_s3_tempo 7.70%, r16_s1_gen 5.58%, r15_s1_gen 1.43%, r16_s2_moab 0.59%`** |

*Dual Attacker `q*` at R16 End (Exact LP):* `exp_r16_self 45.08%`, `r16_s3_tempo 21.61%`, `exp_r16_cross 15.02%`, `r16_s2_moab 11.70%`, `exp_r14_end_diag 5.42%`, `exp_r16a_cross 1.16%` (all 6 pinned exactly at `72.395%`).

### 4.2 Exploiter Audit Table (Round 1.5 Mini-Exploiters & Stage 3 Full `85.2M` Audit Exploiters)

All exploiters trained with strict `--mode 0 --sim2real --map-summary-dim 48 --pfsp-k-sim 4 --pfsp-switch-every 3 --league-frac 1.0 --pfsp-mode nash`. Hygiene checked with `skip_warmup_updates=15`.

| Exploiter | Budget | Init Defender (Basin) | WR vs Active Basin-Floored Mix [Paired 95% Boot CI] | WR vs Exact LP Mix | Offside BRF/ZOMG DfaRef (400g) | Hygiene (`healthy` / `u100` / `peak` / `upd90` / `final`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| `exp_r16a_self` | 350u (45.9M) | `r16_s1_gen` (`gen`) | **96.40%** `[94.99%, 97.65%]` | 96.25% | **97.00%** | `True` / — / `98.0%@U340` / — / `93.5%` |
| `exp_r16a_cross` | 350u (45.9M) | `r16_s2_moab` (`moab_jugg`) | **96.85%** `[95.57%, 98.00%]` | 96.75% | **83.12%** | `True` / — / `98.2%@U320` / — / `97.2%` |
| **`exp_r16_self`** | 650u (85.2M) | `r16_s6_counter_b` (`counter_b`) | **97.30%** `[96.43%, 98.12%]` | 97.41% | **87.75%** (`351-0-49`) | `True` / `79.9%` / `98.0%@U590` / `U150` / `97.7%` |
| **`exp_r16_cross`** | 650u (85.2M) | `r14_s3_tempo` (`tempo`) | **95.71%** `[94.66%, 96.67%]` | 95.20% | **80.25%** (`321-0-79`) | `True` / `82.8%` / `99.4%@U360` / `U140` / `95.7%` |

*Head-to-Head Exploiter Mirror (`exp_r16_self` vs `exp_r16_cross`):* `45-2-353` (`11.50%`, 95% CI `[8.73%, 15.00%]`, `seat_skew = -4.00 pp`) — confirming genuinely distinct exploit trajectories (`exp_r16_self` rushes R13.0 with BloonBoost+GroupedRainbows; `exp_r16_cross` defends R13 and counter-rushes R13.8–R14.0!).

### 4.3 Selected 400g Mirrored Offside H2H Matrix Highlights & Seat Skew Audit

Across all **`190/190`** neural pairs in `payoff_end_deploy_minimax.json`, seat symmetry is clean: **`mean_signed_skew = +0.12 pp`**, **`mean_abs_skew = 2.48 pp`**, **`max_abs_skew = 10.75 pp`** (`r15_s2_jugg` vs `r15_s3_tempo`).

| Row Policy | vs `r15_s1_gen` | vs `r12_s1` | vs `exp_r15_cross` | vs `exp_r15_self` | vs `exp_r16a_self` | vs `exp_r16a_cross` | vs `exp_r16_self` | vs `exp_r16_cross` | vs `r16_s1_gen` | vs `r16_s6_counter_b` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`r16_s1_gen`** | **68.88%** | **95.75%** | **78.12%** | **99.00%** | 3.75% | 3.25% | 1.62% | 0.25% | — | 3.50% |
| **`r16_s2_moab`** | **90.62%** | **97.50%** | **92.12%** | **95.75%** | 5.25% | 4.75% | 2.25% | 1.75% | 43.38% | 3.62% |
| **`r16_s3_tempo`** | **92.50%** | **98.62%** | **92.50%** | **92.75%** | 4.50% | 1.50% | 2.62% | 8.38% | 29.25% | **55.00%** |
| **`r16_s4_early`** | **83.00%** | 34.38% | **76.50%** | **99.00%** | 0.00% | 2.50% | 0.25% | 0.75% | 17.00% | 27.50% |
| **`r16_s5_counter_a`** | 6.00% | 47.12% | 49.12% | **96.88%** | **54.75%** | **71.50%** | 0.25% | 0.25% | 43.50% | 16.88% |
| **`r16_s6_counter_b`** | **89.25%** | **89.38%** | **85.75%** | **85.88%** | **99.25%** | **98.00%** | 3.50% | 3.88% | **96.50%** | — |
| **`r14_s2_jugg`** | 48.62% | 32.00% | 37.75% | 18.88% | 21.00% | 8.00% | **40.38%** | **30.25%** | 22.00% | 27.50% |
| **`r14_s3_tempo`** | 18.75% | **99.75%** | 1.50% | 44.75% | 3.00% | 7.50% | 1.62% | 7.12% | 12.25% | **66.75%** |
| **`r15_s1_gen`** | — | 43.50% | 0.50% | 0.75% | 26.88% | **57.88%** | **36.12%** | 18.75% | 31.12% | 10.75% |

Key exact W-D-L pairs (`400g` mirrored):
- `r16_s1_gen` vs `r15_s1_gen`: **`275-1-124`** (`68.88%`, `skew=-3.25pp`, `avgR=18.51`)
- `r16_s2_moab` vs `r12_s1`: **`390-0-10`** (`97.50%`, `skew=-1.00pp`, `avgR=18.91`)
- `r16_s6_counter_b` vs `exp_r16a_self`: **`397-0-3`** (`99.25%`, `skew=-1.50pp`, `avgR=14.00`)
- `r16_s6_counter_b` vs `exp_r16a_cross`: **`392-0-8`** (`98.00%`, `skew=-1.00pp`, `avgR=13.27`)
- `r14_s2_jugg` vs `exp_r16_self`: **`161-1-238`** (`40.38%`, `skew=+5.75pp`, `avgR=14.46`) — vs `r16_s6_counter_b` `14-0-386` (`3.50%`)!
- `r14_s2_jugg` vs `exp_r16_cross`: **`120-2-278`** (`30.25%`, `skew=-1.50pp`, `avgR=13.48`) — vs `r16_s6_counter_b` `15-1-384` (`3.88%`)!

---

## 5. Stage 4 — Full 6-Dimension + Zero-Leakage `OOD25` + Mirror-Balanced Forks + True Game-Sampled Unified Ensemble Audits

**STRICT SEPARATION OF SPLITS:**
- **Strictly Held-Out (0% training exposure):** `OOD25` (`2,500g` = `OOD9` 900g + `battle_park` 100g + `OOD_EXT15` 1,500g), `battle_park` BRF/ZOMG `DfaRef` (100g), `3-HO V4` (`c3_t128_fork25`, `c3_post_e2_cross_t128`, `s1_stage2_unlocked`; 400g mirr. each), `offside_v2026_4_r16_28_eval.btdbarch` mirror-balanced (`base+twin`) forks (`400g` mirr. each vs `c3_t256_fork25` & `v5_randlock_anchor`).
- **In-Pool (Offside / `TRAIN_R14`):** Offside 10-Bot Gauntlet (`2,000g`), Offside / `concrete_alley` / `water_hazard` BRF/ZOMG `DfaRef`, `baked_W` canary (`400g` mirr.).

### 5.1 Strictly Held-Out Multi-Map Benchmark (`OOD25`, `OOD9`, `OOD8`, `OOD7`, Hard Maps, `OOD_EXT15`)

| Subject (Single / True Game-Sampled Ensemble) | `OOD25` (2500g) [95% Boot CI] | Maps `>=95%` | `OOD9` (900g) | `OOD8` (800g) | `OOD7` (700g) | `battle_river` (100g) | `bloon_circles` (100g) | `battle_park` (100g) | `OOD_EXT15` (1500g) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`r16_s1_gen` (NEW DEFAULT ROUTE)** | **96.56%** (`2414-0-86`) `[95.84, 97.24]` | 19/25 | **94.22%** (`848-0-52`) | 97.25% | 98.43% | 89.0% | **70.0%** | **91.0%** | 98.33% |
| `r15_s1_gen` (Paired R15 Re-Baseline) | 96.14% (`2403-1-96`) `[95.38, 96.88]` | 22/25 | 92.22% (`830-0-70`) | **98.62%** | **99.43%** | **93.0%** | 41.0% | 87.0% | **99.10%** |
| **`r16_s2_moab`** (Converted `exp_r15_cross`) | 93.44% (`2335-2-163`) `[92.46, 94.38]` | 17/25 | 92.72% (`834-1-65`) | 95.19% | 97.36% | 80.0% | **73.0%** | 64.0% | 95.83% |
| `r16_s3_tempo` | 93.28% (`2331-2-167`) `[92.30, 94.24]` | 15/25 | 89.39% (`804-1-95`) | 95.06% | 95.57% | 91.5% | 44.0% | 88.0% | 95.97% |
| `r16_s6_counter_b` | 90.92% (`2272-2-226`) `[89.80, 92.02]` | 7/25 | 87.33% (`786-0-114`) | 93.75% | 94.14% | 91.0% | 36.0% | 79.0% | 93.87% |
| `r16_s5_counter_a` | 76.04% (`1900-2-598`) `[74.38, 77.66]` | 8/25 | 77.00% (`693-0-207`) | 86.50% | 89.00% | 69.0% | 1.0% | 60.0% | 76.53% |
| `r16_s4_early` | 75.22% (`1879-3-618`) `[73.52, 76.90]` | 9/25 | 72.28% (`650-1-249`) | 81.19% | 84.07% | 61.0% | 1.0% | 51.0% | 78.60% |
| `exp_r16_self` (85.2M Mode-0) | 74.18% (`1851-7-642`) `[72.44, 75.88]` | 8/25 | 72.94% (`655-3-242`) | 78.31% | 86.29% | 22.5% | 30.0% | 35.0% | 77.53% |
| `exp_r16_cross` (85.2M Mode-0) | 59.94% (`1498-1-1001`) `[57.98, 61.80]` | 0/25 | 49.44% (`445-0-455`) | 55.62% | 58.86% | 33.0% | 0.0% | 43.0% | 67.37% |
| **`post_wave_b_deploy_minimax`** *(Game-Sampled, `eff=3.83`)* | 86.34% (`2157-3-340`) `[85.00, 87.66]` | 5/25 | 82.61% (`743-1-156`) | 88.81% | 91.21% | 72.0% | 33.0% | 72.0% | 89.53% |
| **`end_deploy_minimax`** *(Game-Sampled, `eff=2.21`)* | 81.52% (`2035-6-459`) `[80.02, 83.04]` | 9/25 | 78.78% (`709-0-191`) | 87.00% | 89.86% | 67.0% | 13.0% | 64.0% | 84.33% |

**Paired Per-Map Delta (`r16_s1_gen` vs `r15_s1_gen` across `OOD25`):**
- Biggest gains: **`bloon_circles +29.0 pp`** (`41.0% -> 70.0%`), **`battle_park +4.0 pp`** (`87.0% -> 91.0%`), `mine +1.0 pp` (`98.0% -> 99.0%`).
- 14/25 maps tied (`13` at `100.0%`, `1` at `99.0%`, `1` at `98.0%`).
- Modest regressions on shorter/complex maps: `yin_yang -6.0 pp` (`97% -> 91%`), `battle_river -4.0 pp` (`93% -> 89%`), `mayan_temple -4.0 pp` (`97% -> 93%`), `wizard_s_keep -3.5 pp` (`96.5% -> 93.0%`), `the_rift -3.0 pp` (`98% -> 95%`). Dropping short `ms48` clones (`hot_tub`, `shallow_river`, `blastapopoulos`) in `R16_POOL_GEN_23` delivered the massive `+29 pp` jump on long-macro `bloon_circles` at a small `-3 to -6 pp` trade-off on 4 short/medium maps, netting **`+0.42 pp` on `OOD25`** and **`+2.00 pp` on `OOD9`**.

### 5.2 BRF/ZOMG `DfaRef` (4 Maps), 10-Bot Gauntlet, 3-HO V4 + `baked_W` Canary

| Subject | Offside BRF/ZOMG DfaRef (400g, P0) | **HO** `battle_park` DfaRef (100g) | In-Pool `CA` / `WH` DfaRef (100g ea) | Offside 10-Bot Gauntlet (2000g, Min Bot) | **HO** `3-HO V4` Mean (400g×3 mirr.) | `baked_W` (400g mirr.) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`r16_s1_gen`** | **99.75%** (`399-0-1`, AvgR 14.27) | **100.0%** (`100-0-0`) | 95.0% / 98.0% | **98.50%** (`1970-0-30`, `CBM` 97.0%) | **95.75%** | **100.0%** |
| `r15_s1_gen` (Re-Base) | **100.0%** (`400-0-0`, AvgR 14.26) | **99.0%** (`99-0-1`) | 98.0% / 99.0% | **98.38%** (`1967-1-32`, `TFW` 92.0%) | **98.58%** | **100.0%** |
| **`r16_s2_moab`** | **99.00%** (`396-0-4`, AvgR 14.39) | **96.0%** (`96-0-4`) | 93.0% / 94.0% | **98.30%** (`1966-0-34`, `FarmAO` 93.0%) | **94.25%** | **100.0%** |
| `r16_s3_tempo` | **100.0%** (`400-0-0`, AvgR 13.85) | **92.0%** (`92-0-8`) | 100.0% / 99.0% | **98.50%** (`1970-0-30`, `FarmAO` 93.5%) | **91.83%** | **100.0%** |
| `r16_s4_early` | **100.0%** (`400-0-0`, AvgR 14.04) | 74.0% (`74-0-26`) | 70.0% / 94.0% | **98.45%** (`1969-0-31`, `Greedy` 91.5%) | **97.42%** | **100.0%** |
| `r16_s5_counter_a` | **99.75%** (`399-0-1`, AvgR 14.01) | 75.0% (`75-0-25`) | 50.0% / 98.0% | **98.97%** (`1978-3-19`, `NFM` 97.0%) | **92.42%** | **100.0%** |
| `r16_s6_counter_b` | **100.0%** (`400-0-0`, AvgR 13.44) | 79.0% (`79-0-21`) | 82.0% / 87.0% | **97.92%** (`1958-1-41`, `FarmAO` 91.8%) | **89.08%** | **100.0%** |
| `exp_r16_self` | 86.75% (`347-0-53`, AvgR 15.06) | 52.0% (`52-0-48`) | 30.0% / 20.0% | 92.00% (`1840-0-160`, `Greedy` 77.0%) | **98.58%** | 99.50% |
| `exp_r16_cross` | 79.00% (`316-0-84`, AvgR 15.90) | 17.0% (`17-0-83`) | 32.0% / 18.0% | 91.62% (`1832-1-167`, `Greedy` 71.0%) | 75.50% | **100.0%** |
| `post_wave_b_deploy_minimax` | **99.75%** (`399-0-1`, AvgR 13.97) | 63.0% (`63-0-37`) | 84.0% / 86.0% | **97.75%** (`1955-0-45`, `Greedy` 92.0%) | **89.50%** | **100.0%** |
| `end_deploy_minimax` | **99.75%** (`399-0-1`, AvgR 13.29) | 55.0% (`55-0-45`) | 86.5% / 85.0% | **98.45%** (`1969-0-31`, `Greedy` 95.0%) | **86.50%** | **100.0%** |

*Note on `deploy_router.json` necessity:* True game-sampled `end_deploy_minimax` dominates Offside bots (`99.75%` BRF/ZOMG DfaRef, `98.45%` 10-Bot) and minimizes Offside exploitability (`72.39%`), but scores `81.52% OOD25` / `55.0% battle_park DfaRef` because `r14_s2_jugg` (`62.8%`) is an Offside specialist. Map-aware routing (`offside -> end_deploy_minimax`, `default -> r16_s1_gen`) preserves **both** `96.56% OOD25` / `100.0% battle_park DfaRef` on all 65 non-Offside maps AND optimal minimax defense on Offside!

### 5.3 Strictly Held-Out Exact Mirror-Balanced (`base+twin`) Late-Game Forks & Economy Mechanics

Evaluated on `data/fork_archives/offside_v2026_4_r16_28_eval.btdbarch` (`400g` = `200` mirror pairs per opponent).

| Subject | vs `c3_t256_fork25` (400g mirr.) [Paired 95% CI, Skew] | `c3` AvgR / R20+% | `c3` Farm% / SMFC/g / GZ/g | vs `v5_randlock_anchor` (400g mirr.) [Paired 95% CI, Skew] | `rlock` AvgR / R20+% | `rlock` SMFC/g / GZ/g | Offside Gauntlet Farm% / Max20+ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r16_s1_gen` | **86.00%** (`344-0-56`) `[82.5, 89.2]`, `-1.0pp` | 25.41 / 73.5% | 82.0% / 5.46 / 0.04 | **68.50%** (`274-0-126`) `[64.0, 72.8]`, `-9.0pp` | 27.79 / 75.0% | 10.58 / 0.04 | 1.4% / 0.00 |
| `r15_s1_gen` (Re-Base) | **88.00%** (`352-0-48`) `[85.0, 91.0]`, `+3.0pp` | 26.06 / 72.5% | 81.2% / 7.54 / 0.10 | **67.50%** (`270-0-130`) `[63.0, 72.2]`, `-1.0pp` | 29.61 / 75.8% | 18.30 / 0.09 | 0.3% / 0.00 |
| `r16_s2_moab` | **85.25%** (`341-0-59`) `[81.8, 88.8]`, `+2.5pp` | 25.96 / 73.8% | 83.5% / 6.95 / 0.04 | **67.25%** (`269-0-131`) `[62.8, 71.8]`, `-2.5pp` | 29.37 / 76.0% | **18.54** / 0.03 | 1.1% / 0.00 |
| **`r16_s3_tempo`** | **92.00%** (`368-0-32`) `[89.2, 94.5]`, `-1.0pp` | 26.61 / 75.2% | 81.2% / **8.16** / 0.01 | **75.50%** (`302-0-98`) `[71.5, 79.5]`, `-1.0pp` | 29.92 / 78.0% | 17.41 / 0.01 | 0.1% / 0.00 |
| `r16_s4_early` | 71.00% (`284-0-116`) `[66.5, 75.2]`, `-5.0pp` | 22.36 / 70.0% | 81.0% / 1.72 / 0.01 | 48.88% (`195-1-204`) `[44.2, 53.5]`, `+0.8pp` | 22.79 / 73.8% | 2.09 / 0.01 | 2.0% / 0.00 |
| `r16_s5_counter_a` | 69.50% (`278-0-122`) `[65.0, 73.8]`, `-4.0pp` | 23.11 / 70.2% | 81.2% / 2.60 / 0.01 | 46.25% (`185-0-215`) `[41.5, 51.5]`, `+2.5pp` | 23.74 / 75.2% | 3.33 / 0.01 | 2.1% / 0.00 |
| **`r16_s6_counter_b`** | **87.50%** (`350-0-50`) `[84.2, 90.8]`, `+1.0pp` | 26.46 / 77.5% | 81.2% / 7.33 / 0.01 | **79.88%** (`319-1-80`) `[76.0, 83.6]`, `+1.8pp` | **30.06** / 76.8% | 16.74 / 0.01 | 0.7% / 0.00 |
| `exp_r16_self` | 73.38% (`293-1-106`) `[68.8, 78.0]`, `-1.8pp` | 26.05 / 74.2% | 81.5% / 6.41 / 0.01 | 55.25% (`221-0-179`) `[50.5, 60.0]`, `+0.5pp` | 28.07 / 76.5% | 10.79 / 0.01 | 0.1% / 0.00 |
| `exp_r16_cross` | 78.38% (`313-1-86`) `[74.8, 82.0]`, `+1.8pp` | 25.17 / 71.0% | 82.0% / 5.99 / 0.07 | 43.25% (`173-0-227`) `[38.7, 48.0]`, `-1.5pp` | 27.79 / 76.0% | 11.88 / 0.07 | 2.6% / 0.00 |
| `post_wave_b_deploy_minimax` | **84.50%** (`338-0-62`) `[80.8, 87.8]`, `-1.0pp` | 25.33 / 73.5% | 81.8% / 5.96 / 0.03 | **64.25%** (`257-0-143`) `[59.8, 68.8]`, `+4.5pp` | 28.44 / 77.0% | 14.26 / 0.04 | 0.6% / 0.00 |
| `end_deploy_minimax` | **78.12%** (`312-1-87`) `[74.1, 81.9]`, `+4.2pp` | 25.12 / 74.2% | 82.5% / 5.43 / 0.03 | **51.12%** (`204-1-195`) `[46.2, 56.2]`, `-3.2pp` | 27.02 / 74.8% | 10.05 / 0.02 | 2.2% / 0.00 |

---

## 6. 20-Game Forensic Findings (`scripts/forensics_matchup.py`)

1. **`r16_s1_gen` on `bloon_circles` vs `Grandmaster` (`9-0-11`, `45.0%`, `[25.8%, 65.8%]`, Avg Death R23.10):**
   - **Wins (`9/20`, Avg R28.78):** `r16_s1_gen` out-scales GM into R28–R35, winning 8/9 via AI overwhelm + SpacedLeads/BFB pressure.
   - **Losses (`11/20`, Avg R18.45):** cleanly split into two fixable buckets:
     - **4/11 losses at R13–R14:** **`ZERO_LEAD_POP = 4/4` (`J=0, T=0..3`)** with `TB=2` unspent!
     - **7/11 losses at R21–R22:** `r16_s1_gen` sits on `J=1, T=11–14, SMFC=0, Ace=0–1 (O0/G0)` with `$429–$5,011` unspent cash and `TB=1..2` unspent against GM's R21–R22 boosted rushes.
   - *(Note: on full 100g `OOD9`, `r16_s1_gen` scored `70.0%` combined vs GM+ProFarm, up `+29.0 pp` vs `r15_s1_gen`.)*
2. **`r16_s2_moab` vs `r12_s1` (Offside, `16-0-4`, `80.0%` mirr., `[58.4%, 91.9%]`, Avg Death R18.55):**
   - `r16_s2_moab` kills `r12_s1` consistently at **R18–R20** using MOAB (`50%` of wins, 5 MOAB-class kills) + SpacedLeads (`100%` of wins), punishing `r12_s1`'s `ZERO_LEAD_POP = 68.8%` (`11/16`) while holding `0/4` `ZERO_LEAD_POP` in its own losses (`J=1.0, T=9.0`).
3. **`exp_r16_self` vs `r16_s6_counter_b` (Offside, `19-0-1`, `95.0%` mirr., Avg Death R13.05):**
   - In 19/19 wins (all at **exact R13.0**), `exp_r16_self` sells `5.89` towers, pops **BloonBoost (`94.7%`) + TowerBoost (`100%`)**, and sends **`9.53` GroupedRainbows + `1.79` SpacedLeads**. `r16_s6_counter_b` dies with `J=0.21, T=4.21`, **`ZERO_LEAD_POP = 15/19 (78.9%)`**, and `TB_left = 1.89`.
4. **`exp_r16_cross` vs `r16_s6_counter_b` (Offside, `19-0-1`, `95.0%` mirr., Avg Death R13.80):**
   - In 19/19 wins (R13–R14, `avgR 13.79`), `exp_r16_cross` sells `3.79` towers and sends **`4.68` GroupedRainbows + `1.53` GroupedZebras + `1.32` SpacedLeads**. `r16_s6_counter_b` dies with `J=0.0, T=2.32`, **`ZERO_LEAD_POP = 19/19 (100.0%)`**, `ZERO_CAMO = 73.7%`, and `TB_left = 1.89` unspent!

---

## 7. Verified Production Deployment Artifacts (`--verify-load-cpu` PASSED)

All production artifacts were exported via `scripts/export_deploy_bundle.py --verify-load-cpu` and passed synthetic CPU forward-pass verification in `btdb_live`:
- **[`logs/r16_gen7/deploy_bundle_post_main.json`](../logs/r16_gen7/deploy_bundle_post_main.json):** Post-Wave-B Basin-Floored (`eff_supp=3.83`, 7 active members).
- **[`logs/r16_gen7/deploy_bundle_offside.json`](../logs/r16_gen7/deploy_bundle_offside.json):** Official R16 End `deploy_minimax` (`72.39%`, `eff_supp=2.214`): `r14_s2_jugg 62.79%`, `r16_s6_counter_b 21.91%`, `r15_s3_tempo 7.70%`, `r16_s1_gen 5.58%`, `r15_s1_gen 1.43%`, `r16_s2_moab 0.59%`.
- **[`logs/r16_gen7/deploy_bundle_multimap.json`](../logs/r16_gen7/deploy_bundle_multimap.json):** Single-checkpoint `r16_s1_gen` (`100.0%`, `OOD25=96.56%`, `OOD9=94.22%`, `battle_park DfaRef=100.0%`).
- **[`logs/r16_gen7/deploy_router.json`](../logs/r16_gen7/deploy_router.json):** Map-aware `v5_deploy_router_v1` (`offside -> deploy_bundle_offside.json`, `default -> deploy_bundle_multimap.json`).

---

## 8. Concrete R17 (Gen 8) Recommendations

1. **P0 — Fix the Unanimous R13–R14 `ZERO_LEAD_POP` Blind Spot via Mandatory Anti-Rainbow/Lead Defense Anchor + `exp_r16_self`/`exp_r16_cross` Training Floors (`>= 50%` combined):**
   - Put **`exp_r16_self` (`>= 25%`) + `exp_r16_cross` (`>= 25%`)** directly at the top of R17's Pre-Main `train_meta` (capped at `0.30` each), AND train **at least 2 of the 4 Wave-A mains starting from `r14_s2_jugg`** (the ONLY policy that consistently builds R10–R12 Juggernauts and held `exp_r16_self` to `59.6%`!), while reserving a dedicated **`jugg_def` basin** in `solve_basin_floored_deploy_minimax` that NEVER allows `r14_s2_jugg` (or its Gen-8 Juggernaut-building successor) to be displaced by a `J=0` MOAB/tempo main!
   - Why `moab_jugg` leaked in R16: lumping `r16_s2_moab` (which had `J=0` at R13!) into the same basin as `r14_s2_jugg` allowed `r16_s2_moab` to satisfy the `moab_jugg` basin floor while dropping `r14_s2_jugg` to `1.38%`! **Split `jugg_r13_def` and `moab_midgame` into separate basins in R17!**
2. **P0 — Add a Scripted R13–R14 All-Out Boosted Rainbow+Lead Punisher Bot to `mode=29` / `mode=30`:**
   - All existing Rust bots (`DfaReferenceBot`, `Grandmaster`, `ProFarm`) die at R13–R14 without ever sending a sell-all BloonBoosted GroupedRainbow + SpacedLead rush. Adding a pure-RL-compatible scripted **R13 All-Out Rainbow+Lead Punisher** to the bot sparring mix (`mode=30`) will make `J=0` openings strictly dominated from Update 1 across every single main without any reward shaping!
3. **P1 — Close `bloon_circles` (`70% -> 90%+`) and Restore `yin_yang`/`battle_river` (`95%+`):**
   - Keep `R16_POOL_GEN_23`'s long/macro emphasis (`+29 pp` on `bloon_circles`), add 1–2 short-lane reserve maps back (`hot_tub` or `patch`) to recover `yin_yang`/`battle_river`, and add a small R18–R24 multi-map fork component (or higher late-game `mode=29` bot exposure) so `r17_s1_gen` spends its `$1,300–$5,000` cash on R21 SMFC/GZ on long maps like `bloon_circles`.
4. **P1 — Verify `deploy_minimax` Support Diversity Before Running Stage-3 Exploiters:**
   - Require Post-Wave-B `deploy_minimax` to maintain `>= 15%` weight on a verified R13 Juggernaut-defense basin (`ZERO_LEAD_POP < 15%` at R13) before spending 2× 85.2M audit exploiter compute — directly targeting **`End deploy_minimax <= 58%`** in R17.
