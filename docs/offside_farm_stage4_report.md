# Offside-Only Stage-4 Farming Graduation Campaign Report

**Date:** 2026-12-28  
**Map & Provenance:** 100% Offside-Only (`data/maps/offside.toml`), `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`, `--search-every 0`, `--wait1-only`, `--disable-reserve`  
**Verified `sim_hash`:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` (`btdb-sim-v2026.5-parity`, `v5-mask-2026.5-tgt1.5s-ace2s-24sends`)  
**Orchestrator:** [`scripts/run_offside_farm_stage4.py`](../scripts/run_offside_farm_stage4.py)  
**Evaluation Suite (100% Frozen):** [`scripts/eval_offside_farm_suite.py`](../scripts/eval_offside_farm_suite.py) (native `T=1.0` stochastic sampling, per-game GRU reset, 5,000-resample paired-by-seed / paired-by-snapshot 95% CIs, exact `base+twin` mirror-balanced forks)  
**Stage-4 Fork Archives (`sim_hash`-Matched):** `data/fork_archives/offside_v2026_5_r18_28_brf_gz_train.btdbarch` & `data/fork_archives/offside_v2026_5_r18_28_brf_gz_eval.btdbarch`

---

## 1. Executive Summary & 3-Pillar Graduation Verdict

> **OVERALL GRADUATION VERDICT: NOT YET GRADUATED (HISTORIC BREAKTHROUGH ON COMBAT, WAVE-B EARLY FARMING & EXACT LP DOMINANCE — `17/20` TIER-1 PASS, `12/20` TIER-2 STRETCH, `73.59%` M4 AT `99.92%` FARMED RATE & `6.50pp` MAX SKEW, `98.58%` 10-BOT GAUNTLET WITH `95.50%` WORST BOT, `50.00%` 23×23 EXACT LP / `51.13%` 26×26 EXACT LP WITH `70.54%` STAGE-4 FARMING SHARE & `56.23%` FARMING-ONLY LP — BUT POOLED DEEP-MACRO SCALING `Max 2-0+ / ConvRatio / Peak 3-0+` AND ISOLATED 3-MAIN FRESH `85.2M` M6 EXPLOITABILITY `95.33–99.10%` DID NOT CLEAR GRADUATION).**  
> Because Graduation requires ALL 3 Pillars to pass, `deploy_bundle_offside_farm.json` is intentionally **NOT** emitted.

### Explicit 3-Pillar Graduation Verdict Table

| Pillar | Graduation Criterion | Target | Stage-3 Best | Stage-4 Best (Model) | Verdict |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **A** | Frozen Tier-1 PASS (`500u` `KLA=0, shaping=0` pure-RL tail) | `>= 18 / 20` | 15 / 20 (`s3_macro`/`s3_combat`) | **17 / 20** (`farm_s4_counter`, `farm_s4_wB`) | **FAIL** (`-1` gate) |
| **A** | Pure-RL `500u` `KLA=0` Tail Drift (`Max 2-0+`) | `<= 15.0%` | `-0.1%` / `+2.8%` | **`-0.99%` / `+14.16%` / `-4.49%` / `-6.01%`** (all 4 mains) | **PASS** |
| **A** | M1 `EarlyFarm% (<=R5)` (incl. Wave-B) | `>= 90.0%` | 99.9% (`wB` 11.5%) | **`99.57%`** (`macro`), **`96.48%`** (`counter`), **`95.93%`** (`tempo`), **`94.16%`** (`wB`) | **PASS** |
| **A** | M1 Pooled `Max 2-0+` (`9,800g` full) | `>= 1.80 / g` | 1.313 / g | **`1.652 / g`** (`farm_s4_tempo`; `3.19/g` vs DfaRef, `2.66/g` SP) | **FAIL** (`-0.148/g`) |
| **A** | M1 Pooled `ConvRatio` (`9,800g` full) | `>= 0.700` | 0.645 | **`0.612`** (`farm_s4_counter`; `0.940` vs DfaRef) | **FAIL** (`-0.088`) |
| **A** | M1 `1st 2-0 Round` (`R8+`, pooled full) | `<= 7.50R` | 7.79R | **`7.75R`** (`farm_s4_counter`; PASSES Frozen Tier-1 `<=8.5R`) | **FAIL** (`+0.25R`) |
| **A** | M1 `Peak 3-0+ \| R18+` (pooled full) | `>= 0.80 / g` | 0.272 / g | **`0.094 / g`** (`tempo`/`counter`; `0.86/g` M5 forks) | **FAIL** (`-0.706/g`) |
| **B** | M4 10-V5 Mean WR / `WR\|Farmed` / Rate / `Max\|Skew\|` | `>=60% / >=60% / >=90% / <=8.0pp` | 63.34% / 63.36% / 99.8% / 9.75pp | **`73.59% / 73.59% / 99.92% / 6.50pp`** (`farm_s4_wB`) & **`72.19% / 72.30% / 99.85% / 8.00pp`** (`farm_s4_counter`) | **PASS** |
| **B** | M2 10-Bot Gauntlet Macro / Worst Bot | `>= 92% / >= 80%` | 95.62% / 87.75% | **`98.58% / 95.50%`** (`farm_s4_tempo`; ALL 4 mains `>=97.5% / >=88.5%`) | **PASS** |
| **B** | M2 `DfaRef` (`mode=26`, `400g`) | `>= 95.0%` | 98.75% | **`99.25%`** (`farm_s4_counter`; ALL 4 mains `>=98.5%`) | **PASS** |
| **B** | M2 `R13Punisher` (`mode=32`, `400g`) | `>= 95.0%` | 98.50% | **`98.50%`** (`farm_s4_macro`; ALL 4 mains `>=95.5%`) | **PASS** |
| **B** | M3 Split V4 Suite (`3a Farmers / 3b Rushers`) | `>= 85% / >= 85%` | 92.33% / 90.25% | **`96.67% / 92.62%`** (`macro`), **`93.50% / 94.44%`** (`tempo`), **`90.33% / 93.81%`** (`wB`) | **PASS** |
| **B** | M5 Late Forks (`v5_randlock / c3_t256`) | `>= 65% / >= 85%` | 67.75% / 88.00% | **`62.75% / 81.00%`** (`counter`), **`62.50% / 84.00%`** (`wB`), **`61.50% / 90.50%`** (`tempo`) | **FAIL** (`-2.25pp`) |
| **B** | M5d BRF+ZOMG `200g` (`DfaRef / Grandmaster`) | `>= 80% / >= 80%` | 83.00% / 80.50% | **`80.00% / 78.00%`** (`farm_s4_tempo`) | **FAIL** (`-2.00pp`) |
| **C** | Exact Offside LP Minimax Attacker WR (`25×25` -> `26×26`) | `<= 54.0%` | 53.72% (`20×20`) | **`52.80%`** (`25×25`) -> **`51.13%`** (`26×26`) (`50.00%` on `23×23`!) | **PASS** |
| **C** | Exact Offside LP Deploy `eff_sup` (`25×25` -> `26×26`) | `>= 2.30` | 2.89 (`20×20`) | **`2.92`** (`25×25` PASS) -> `1.76` (`26×26` FAIL; SymNash `2.38`) | **FAIL** (`26×26` single-main dominance) |
| **C** | Exact Offside LP Farming Mains Deploy Share (`25×25` -> `26×26`) | `>= 65.0%` | 60.73% (`20×20`) | `50.37%` (`25×25`) -> **`70.54%`** (`26×26`, 100% S4 `farm_s4_wB`!) | **PASS** (`26×26`) |
| **C** | Farming-Only Exact LP Minimax Attacker WR (`25×25` -> `26×26`) | `<= 60.0%` | — | `66.84%` (`25×25`) -> **`56.23%`** (`26×26`; S4-Only `58.48%`!) | **PASS** (`26×26`) |
| **C** | Fresh `85.2M` Dual-Basin M6 vs 3-Main Basin-Floored Portfolio (`eff_sup=2.273`) | `<= 68.0%` (stretch `<=62%`) | 99.50% (2-main Nash) | **`95.33%`** (`exp_farm4_self`) / **`99.10%`** (`exp_farm4_cross`) | **FAIL** (`+31.1pp`) |

### Stage-4 Master Comparison Table (All Final `500u` `KLA=0` Pure-RL Models)

| Model (Final Pure-RL Tail) | Tier-1 PASS | Tier-2 STRETCH | M1 EarlyFarm% | M1 Max 2-0+/g | M1 ConvRatio | M1 1st 2-0 R | M2 DfaRef / R13 / 10-Bot (Worst) | M3 V4 (3a / 3b) | M4 10-V5 Mean (`WR\|Farmed`, Rate, `Max\|Skew\|`) | M5 Forks (Rand / C3 / R16s6) | M5d 200g (DfaRef / GM) | 26×26 LP Share |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | ---: |
| *Stage-3 `farm_s3_macro` (`u1200`)* | 15/20 | 11/20 | 99.9% | 1.31 | 0.547 | 8.11R | 97.5 / 98.5 / 94.1% (72.0%) | 86.5 / 83.9% | 63.34% (63.4%, 99.8%, 9.8pp) | 66.8 / 88.0 / 37.0% | 81.0 / 75.5% | 0.00% |
| *Stage-3 `farm_s3_wB` (`u1000`)* | 14/20 | 8/20 | 11.5% | 1.09 | 0.526 | 11.91R | 97.8 / 89.8 / 95.6% (87.8%) | 92.3 / 90.3% | 58.84% (60.0%, 96.2%, 9.0pp) | 62.0 / 87.3 / 40.3% | 83.0 / 80.5% | 0.00% |
| **`farm_s4_macro` (`u1200`, Basin M)** | 15/20 | 10/20 | **99.6%** | 1.47 | 0.472 | 8.88R | 98.8 / **98.5** / 98.2% (**95.5%**) | **96.7** / 92.6% | 57.75% (58.0%, 99.0%, 8.0pp) | 51.3 / 75.0 / 33.1% | 70.0 / 75.5% | 0.00% |
| **`farm_s4_tempo` (`u1050`, Basin T)** | 15/20 | **12/20** | 95.9% | **1.65** | 0.522 | 8.60R | 98.5 / 95.5 / **98.6%** (**95.5%**) | 93.5 / **94.4%** | 66.14% (66.2%, 99.4%, 10.0pp) | 61.5 / **90.5** / **34.0%** | **80.0 / 78.0%** | 0.00% |
| **`farm_s4_counter` (`u1000`, Basin C)** | **17/20** | 10/20 | 96.5% | 1.29 | **0.612** | **7.75R** | **99.3** / 95.8 / 98.0% (88.5%) | 78.7 / 92.6% | 72.19% (72.3%, 99.9%, 8.0pp) | **62.8** / 81.0 / 31.8% | 79.5 / 71.5% | 0.00% |
| **`farm_s4_wB` (`u950`, Wave-B)** | **17/20** | 11/20 | 94.2% | 1.24 | 0.597 | 7.84R | 98.8 / 96.8 / 97.5% (89.5%) | 90.3 / 93.8% | **73.59%** (**73.6%**, **99.9%**, **6.5pp**) | 62.5 / 84.0 / 33.0% | 72.0 / 76.0% | **70.54%** |

---

## 2. Step 4.1 — `0-1`-Free Class-Weighted DAgger v4 (`v5_farm_seed_v4.pt`)

Trained via `rl/clone_v4_to_v5.py` (`--teacher-mode dfa_ref --mode 34 --map-summary-dim 48 --nonwait-weight 3.0 --macro-verb-weight 8.0 --upg-p2-farm-ptr-weight 4.0 --label-smooth 0.005 --label-smooth-wait-only --fork-archive data/fork_archives/offside_v2026_5_r18_28_brf_gz_train.btdbarch --fork-prob 0.35 --fork-include-bots --fork-burnin 12 --updates 350 --epochs 3 --minibatches 8 --beta-start 1.0 --beta-end 0.10 --lr 1.5e-3 --lr-end 1.5e-4 --seed 442`) against 6 frozen `D_map=48` V5 opponents (`exp_r17a_cross`, `r17_s1_gen`, `r17_s3_tempo_jugg`, `r16_s1_gen`, `exp_farm3_cross`, `farm_s3_combat`).

### DAgger v4 Final Metrics (`U350/350`)
- **`SubBrfP2Leak%`:** Dropped from **`6.5%` (`1,525 / 23,289`) at U1 -> `4.5%` (`227 / 4,994`) at U350** (`--upg-p2-farm-ptr-weight 4.0`).
- **`Acc(all / nw / ptr / cand)`:** **`93.5% / 63.1% / 90.7% / 96.8%`** (up from Stage-3 `92.0% / 60.6% / 90.5% / 98.9%`).
- **`Acc(FarmUpg)`:** **`66.4%`** | **`CE(t / ptr / cand)`:** `0.3802 / 0.2669 / 0.1004` | **`VF_BCE`:** `0.1867` (down from `0.2664` in Stage 3) | **`RollWR`:** `21.5%` (`R=19.9`).

### Seed Comparison (`v5_farm_seed_v4` vs Stage-3 `v5_farm_seed_v3`)

| Metric | Stage-3 `seed_v3` (`seed`) | Stage-4 `seed_v4` (`seed`) | Stage-3 `seed_v3` (`fast`) | Stage-4 `seed_v4` (`fast`) | Stage-4 Delta (`fast`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **Seed Gate / Fast Gate** | 3/4 | 3/4 | 2/11 | **3/11** | **+1 gate** |
| **M1 EarlyFarm% (`<=R5`)** | 99.67% | **100.00%** | 99.67% | **99.89%** | **+0.22pp** |
| **M1 Max 2-0+/g** | 2.49 | 2.34 | 1.45 | **1.54** (M4 `1.47`, SP `2.41`, M5 `2.69`) | **+0.09** |
| **M1 ConvRatio / UpgFarmP1/g** | 0.627 / 8.65 | 0.580 / 8.53 | 0.473 / 5.14 | **0.481 / 5.48** | **+0.008 / +0.34** |
| **M1 1st 2-0 Round (R8+)** | 5.43R | 6.12R | 6.67R | 7.11R | +0.44R |
| **M1 Peak 3-0+ \| R18+** | 0.75 | 0.67 | 0.74 | 0.56 (SP `0.90`, M5 `1.29`) | -0.18 |
| **M2 DfaRef / R13Punisher (`100g`)** | 5.0% / 24.5% | 2.0% / **35.0%** | 5.0% / 24.5% | 2.0% / **35.0%** | **+10.5pp R13** |
| **M3 `v4_macro_v1` / `c3_t128`** | — | — | 0.0% / 2.0% | 0.0% / **12.0%** | **+10.0pp C3** |
| **M4 Top-4 Mean (`WR\|F`, Rate)** | — | — | 10.25% (10.3%, 95.0%) | 10.00% (9.7%, **95.5%**) | +0.5pp Rate |
| **M5 `v5_randlock` (`100g`)** | — | — | 13.0% (SMFC `3.40`, GZ `0.03`) | **23.0%** (SMFC `3.81`, GZ `0.03`, skew `-2.0pp`) | **+10.0pp** |
| **M5d `DfaRef` (`100g`)** | — | — | 15.0% (GZ `0.20`) | **`24-0-76` (24.0%, CI `[16.0,33.0]`, skew `-12.0pp`, GZ `0.06`, Peak30 `1.40`)** | **+9.0pp** |

---

## 3. Step 4.2A — Stage-4 Macro-Republic Foundation (`farm_s4_foundation`)

Trained for `700u` (`T=256`, `mode=34`, `N=512`, `league_frac=0.72`, `v4_league_frac=0.125`, `--pfsp-mode nash_adapt --pfsp-k-sim 8`, `KLA 0.040 -> 0.015 @ U700`, `maxR=18`, `nw_mult=8.0`, `fork_prob 0.25 -> 0.15`) against the 20-member `league_20/` (`foundation_train_meta.json`, `eff_sup=13.74`: 30% S3 mirrors, 30% M4 mid-table, 28% All-4 Farm Exps, 12% floor).

| Checkpoint | Fast Gate | EarlyFarm% | Max 2-0+/g | ConvRatio | UpgFarmP1 | 1st 2-0 R | Peak 3-0+ | Sell->Def% | DfaRef | R13Pun | M3 (Mac / C3) | M4 Top-4 (`WR\|F`, Rate) | M5 Rand | vs `exp_farm2_cross` (`100g`) | vs `exp_farm3_cross` (`100g`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | :---: | :---: |
| `seed_v4` (`U0`) | 3/11 | 99.9% | 1.54 | 0.481 | 5.48 | 7.11R | 0.56 | 68.1% | 2.0% | 35.0% | 0 / 12% | 10.0% (9.7%, 95.5%) | 23.0% | — | — |
| `ckpt_u400` | 8/11 | 99.4% | 1.54 | 0.538 | 4.61 | 7.75R | 0.09 | 71.9% | 86.0% | 96.0% | 41 / 57% | 50.8% (51.2%, 97.8%) | 37.0% | `46-0-54` (46.0%) | `31-0-69` (31.0%) |
| **`ckpt_u700` (SELECTED)** | **10/11** | **100.0%** | **1.69** (DfaRef **2.87**, SP **2.58**) | **0.552** | **5.07** | **7.12R** | **0.14** | **77.7%** | **94.0%** | **95.0%** | **88 / 69%** | **53.3%** (52.9%, 98.3%) | **50.0%** | **`62-0-38` (62.0%)** | **`46-0-54` (46.0%)** |

`BEST_FOUNDATION_CKPT = farm_s4_foundation/ckpt_u700.pt` cleared **10/11 Fast Stop Gates** with `100.0% EarlyFarm`, `1.69 Max 2-0+` (`+0.21` over Stage-3 Foundation's `1.48`), `5.07 UpgFarmP1`, `7.12R 1st 2-0`, and strong anti-exploiter baselines (`62%` vs `exp_farm2_cross`, `46%` vs `exp_farm3_cross`).

---

## 4. Step 4.2B & Wave-B — Pure-RL `500u` `KLA=0` Tail Delta Trajectories

All four Stage-4 mains ran **`--pfsp-mode nash_adapt --pfsp-k-sim 8`** with strict **`500u` `KLA=0.0, shaping=0.0` pure-RL tails** (no `--cycle-updates`). Every single main satisfied `<= 15%` tail drift — and `farm_s4_tempo` **gained `+14.16%` `Max 2-0+`** during unanchored pure RL!

| Main (Lineage / Mode / KLA Window) | Checkpoint | Phase | Fast | EarlyFarm% | Max 2-0+/g | ConvRatio | UpgFarmP1 | 1st 2-0 R | Peak 3-0+ | DfaRef / R13 | M3 (Mac / C3) | M4 Top-4 (`WR\|F`, Rate) | M5 Rand | vs Exps (`100g` Probe) |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | :---: |
| **`farm_s4_macro`** *(init=found_u700, mode=34, maxR=18, `meta_s4_macro` `eff=13.73`)* | `u400` | KLA > 0 | 9/11 | 100.0% | 1.59 | 0.534 | 4.73 | 7.76R | 0.09 | 100 / 96% | 84 / 78% | 57.5% (57.4%, 99.8%) | 47.0% | F2X `61%` / F3X `56.5%` |
| | `u700` | **KLA = 0** | 10/11 | 99.9% | **1.51** | 0.572 | 4.29 | 8.23R | 0.08 | 100 / 98% | 93 / 82% | 68.8% (69.0%, 99.3%) | 58.0% | F2X `41%` / F3X `74%` |
| | **`u1200`** | **+500u Pure RL** | 9/11 | **100.0%** | **1.49** (`-1.0%`) | 0.501 | 4.63 | 8.68R | 0.14 | 99 / 100% | 98 / 78% | 68.0% (68.1%, 98.8%) | 56.5% | F2X **`78%`** / F3X **`90%`** |
| **`farm_s4_tempo`** *(init=s3_macro_u1200, mode=34, maxR=16, `meta_s4_tempo` `eff=12.19`)* | `u400` | KLA > 0 | 9/11 | 100.0% | 1.38 | 0.627 | 3.94 | 7.69R | 0.02 | 92 / 94% | 82 / 78% | 50.3% (50.1%, 98.8%) | 63.0% | F2X `15%` / F3X `23%` |
| | `u550` | **KLA = 0** | 10/11 | 99.1% | **1.53** | 0.612 | 4.36 | 8.18R | 0.02 | 95 / 96% | 94 / 76% | 47.0% (47.2%, 99.5%) | 57.0% | F2X `27%` / F3X `39%` |
| | **`u1050`** | **+500u Pure RL** | **10/11** | 97.8% | **1.75** (**`+14.2%`**) | 0.571 | **5.04** | 8.44R | **0.14** | 99 / 95% | 98 / 92% | 66.4% (66.5%, 98.3%) | 65.0% | F2X `42%` / F3X **`86%`** |
| **`farm_s4_counter`** *(init=s3_wB_u500, mode=30, maxR=14, `meta_s4_counter` `eff=11.21`)* | `u400` | KLA > 0 | 9/11 | 99.8% | 1.34 | 0.619 | 3.67 | 7.90R | 0.06 | 93 / 96% | 85 / 91% | 66.9% (66.9%, 100.0%) | 53.0% | F2X `92%` / F3X `69.5%` |
| | `u500` | **KLA = 0** | 9/11 | 99.6% | **1.40** | 0.637 | 3.95 | 7.62R | 0.13 | 96 / 94% | 95 / 83% | 60.5% (60.7%, 99.8%) | 57.0% | F2X `87%` / F3X `95%` |
| | **`u1000`** | **+500u Pure RL** | 9/11 | **99.0%** | **1.34** (`-4.5%`) | **0.632** | 3.79 | **7.43R** | 0.07 | 99 / 96% | 95 / 90% | 68.3% (68.6%, 99.5%) | **72.0%** | F2X **`96%`** / F3X **`97%`** |
| **`farm_s4_wB`** *(init=s4_counter_u1000, anchor=found_u700, mode=34, maxR=16, `wave_b_s4` `eff=8.07`)* | `u450` | **KLA = 0** | 9/11 | 99.7% | **1.38** | 0.617 | 3.71 | 7.93R | 0.03 | 95 / 97% | 95 / 66% | 72.3% (72.4%, 99.5%) | 59.0% | F4S `23%` / F4X `88%` |
| | **`u950`** | **+500u Pure RL** | 9/11 | **95.2%** | **1.30** (`-6.0%`) | 0.614 | 3.46 | **7.59R** | 0.03 | 98 / 97% | 98 / 87% | **83.8%** (**83.8%**, **100.0%**) | 67.0% | F4S **`64.5%`** / F4X **`93%`** |

*Note on `farm_s4_tempo` resume:* Mid-run C: disk exhaustion interrupted `farm_s4_tempo` after saving verified `ckpt_u900.pt`; disk space was reclaimed strictly inside `checkpoints_offside_farm_s4/` via NTFS hardlinks for league folders and pruning unprobed intermediate checkpoints, and `farm_s4_tempo` cleanly resumed via `--resume` from `ckpt_u900.pt` through `ckpt_u1050.pt` with exact scheduled `lr`/`ent_coef` continuation.

*Major Stage-4 Wave-B Discovery:* Unlike Stage-3's `farm_s3_wB` (which collapsed `EarlyFarm%` `98.4% -> 10.2%` to beat `exp_farm3_cross` and sacrificed `exp_farm2_cross` to `1.25%`), Stage-4's `farm_s4_wB` (`wave_b_s4_train_meta.json`: `exp_farm4_cross 18.93%`, `exp_farm4_self 18.00%`, `exp_farm2_cross 10.00%`, `exp_farm3_cross 10.00%`, `r17_s1_gen 8.00%`, `r16_s1_gen 8.00%`, `exp_r17a_cross 5.00%`, `4.00%` each on S4 Wave-A mains) **retained `95.2%` fast (`94.2%` full) EarlyFarm** AND **`-6.0%` tail drift** while crushing `exp_farm4_cross` (`94.0%`), `exp_farm4_self` (`77.8%`), `exp_farm3_cross` (`87.5%`), AND `exp_farm2_cross` (`83.9%`) simultaneously!

---

## 5. Official Frozen 20-Gate `--tier full` Audits (`9,800` Full Games + `1,200` M5 + `400` M5d per Model)

### 5.1 20-Check Frozen Tier-1 PASS & Tier-2 STRETCH Master Scorecard

| # | Frozen Tier-1 PASS Check (Target) | `farm_s4_macro` (`u1200`) | `farm_s4_tempo` (`u1050`) | `farm_s4_counter` (`u1000`) | `farm_s4_wB` (`u950`) |
| :-: | :--- | :---: | :---: | :---: | :---: |
| 1 | M1 EarlyFarm% `<=R5` (`>=75%`) | **99.57% PASS** | **95.93% PASS** | **96.48% PASS** | **94.16% PASS** |
| 2 | M1 Farm% (`>=85%`) | **100.00% PASS** | **100.00% PASS** | **100.00% PASS** | **100.00% PASS** |
| 3 | M1 Max 2-0+/g (`>=1.80`) | 1.474 FAIL | **1.652** FAIL | 1.291 FAIL | 1.244 FAIL |
| 4 | M1 ConvRatio (`>=0.70`) | 0.472 FAIL | 0.522 FAIL | **0.612** FAIL | 0.597 FAIL |
| 5 | M1 UpgFarmP1/g (`>=3.50`) | **4.923 PASS** | **5.399 PASS** | **3.972 PASS** | **3.646 PASS** |
| 6 | M1 Mean 1st 2-0 R (R8+) (`<=8.5R`) | 8.88R FAIL | 8.60R FAIL | **7.75R PASS** | **7.84R PASS** |
| 7 | M1 Peak 3-0+ \| R18+ (`>=0.80`) | 0.092 FAIL | **0.094** FAIL | **0.094** FAIL | 0.044 FAIL |
| 8 | M2 DfaRef mode=26 (`>=75%`) | **98.75% PASS** | **98.50% PASS** | **99.25% PASS** | **98.75% PASS** |
| 9 | M2 R13Punisher mode=32 (`>=75%`) | **98.50% PASS** | **95.50% PASS** | **95.75% PASS** | **96.75% PASS** |
| 10 | M2 10-Bot Macro (`>=90%`) | **98.15% PASS** | **98.58% PASS** | **97.95% PASS** | **97.53% PASS** |
| 11 | M2 10-Bot Worst Bot (`>=75%`) | **95.50% (`GM`) PASS** | **95.50% (`TFW`) PASS** | **88.50% (`GM`) PASS** | **89.50% (`GM`) PASS** |
| 12 | M3a V4 Farmers Mean (`>=65%`) | **96.67% PASS** | **93.50% PASS** | **78.71% PASS** | **90.33% PASS** |
| 13 | M3b V4 Rushers Mean (`>=60%`) | **92.62% PASS** | **94.44% PASS** | **92.59% PASS** | **93.81% PASS** |
| 14 | M4 10-V5 Mean WR (`>=50%`) | **57.75% PASS** | **66.14% PASS** | **72.19% PASS** | **73.59% PASS** |
| 15 | M4 `WR \| Farmed` (`>=50%`) | **57.95% PASS** | **66.19% PASS** | **72.30% PASS** | **73.59% PASS** |
| 16 | M4 Farmed Rate (`>=65%`) | **99.00% PASS** | **99.42% PASS** | **99.85% PASS** | **99.92% PASS** |
| 17 | M4 Max `\|seat_skew\|` (`<=8.0pp`) | **8.00pp PASS** | 10.00pp FAIL | **8.00pp PASS** | **6.50pp PASS** |
| 18 | M5 vs `v5_randlock` (`>=55%`) | 51.25% FAIL | **61.50% PASS** | **62.75% PASS** | **62.50% PASS** |
| 19 | M5 vs `c3_t256_fork25` (`>=60%`) | **75.00% PASS** | **90.50% PASS** | **81.00% PASS** | **84.00% PASS** |
| 20 | M5 Mean `\|seat_skew\|` (`<=6.0pp`) | **3.75pp PASS** | **2.00pp PASS** | **2.00pp PASS** | **1.00pp PASS** |
| | **Tier-1 PASS Total** | 15 / 20 | 15 / 20 | **17 / 20** | **17 / 20** |
| | **Tier-2 STRETCH Total** | 10 / 20 | **12 / 20** | 10 / 20 | 11 / 20 |

Notice that on **`farm_s4_counter`** and **`farm_s4_wB`**, **17 of 17 non-deep-macro checks PASSED** (including `EarlyFarm%`, `UpgFarmP1`, `1st 2-0 Round`, `10-Bot Worst Bot`, `M4 Max|Skew|`, `M5`, and `M5 Mean|Skew|`). The **ONLY** 3 remaining Tier-1 failures across both flagship models are the exact 3 deep-macro scaling telemetry gates (`Max 2-0+ >= 1.80`, `ConvRatio >= 0.70`, `Peak 3-0+ | R18+ >= 0.80`).

### 5.2 Full Anti-Fake-Farming Telemetry (M1 Pooled `9,800` Full Games & `200g` SelfPlay)

| Model | Scope | EarlyFarm% | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1 | 1st / 2nd 2-0 R | Peak 3-0+ \| R18+ | Peak 4-2 \| R22+ | Sell->Def% | P(PF\|R1-4) | SMFC/g | GZ/g | AvgR | SelfPlay (`200g`, Skew) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `farm_s4_macro` | Pooled Full | **99.57%** | 100.0% | 1.474 | 0.472 | 4.923 | 8.88 / 12.32 | 0.092 | 0.000 | 83.52% | 98.36% | 0.59 | 0.00 | 17.50 | `95-4-101` (`-3.0pp`) |
| `farm_s4_macro` | SelfPlay | 100.0% | 100.0% | 1.760 | 0.583 | 5.460 | 8.08 / 15.24 | 0.005 | 0.000 | 97.50% | — | 1.90 | 0.00 | 19.59 | `-3.0pp` |
| `farm_s4_tempo` | Pooled Full | 95.93% | 100.0% | **1.652** | 0.522 | **5.399** | 8.60 / 14.39 | **0.094** | 0.000 | **89.00%** | 92.15% | 1.33 | 0.00 | 17.99 | `107-0-93` (`+7.0pp`) |
| `farm_s4_tempo` | SelfPlay | 99.0% | 100.0% | **2.655** | 0.548 | **7.440** | 7.95 / 13.14 | **0.150** | 0.000 | **99.07%** | — | 10.04 | 0.00 | 25.00 | `+7.0pp` |
| `farm_s4_counter` | Pooled Full | 96.48% | 100.0% | 1.291 | **0.612** | 3.972 | **7.75 / 11.84** | **0.094** | 0.000 | 82.17% | **98.45%** | **1.91** | 0.00 | 18.27 | `113-1-86` (`+13.5pp`) |
| `farm_s4_counter` | SelfPlay | 100.0% | 100.0% | 1.495 | 0.560 | 5.000 | **6.99** / 14.34 | 0.055 | 0.000 | 90.28% | — | 8.30 | 0.00 | 24.39 | `+13.5pp` |
| `farm_s4_wB` | Pooled Full | 94.16% | 100.0% | 1.244 | 0.597 | 3.646 | 7.84 / **10.45** | 0.044 | 0.000 | 83.58% | 94.48% | 1.65 | 0.00 | 18.16 | **`100-0-100` (`0.0pp`)** |
| `farm_s4_wB` | SelfPlay | 81.5% | 100.0% | 1.490 | 0.518 | 4.975 | 7.08 / **10.93** | 0.005 | 0.000 | 91.80% | — | **11.26** | 0.00 | 27.15 | **`0.0pp`** |

### 5.3 M2 Offside Bot Combat (`400g` `DfaRef` / `R13Punisher` & `2,000g` 10-Bot Gauntlet)

| Model | `DfaRef` (`400g`) | `R13Punisher` (`400g`) | 10-Bot Macro (`2000g`) | `Grandmaster` | `ProFarm` | `GreedyBot` | `TFW` | `FarmAllOut / NFM / HFI / NFI / CBM / NIV` |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `farm_s4_macro` | `395-0-5` **98.75%** `[97.5,99.8]` (Max20 `2.86`, Conv `0.891`) | `394-0-6` **98.50%** `[97.3,99.5]` (Max20 `1.97`) | `1963-0-37` **98.15%** `[97.6,98.7]` | 95.5% | 98.0% | 97.0% | 99.0% | 96.5 / 99.0 / 99.0 / 100.0 / 100.0 / 97.5% |
| `farm_s4_tempo` | `394-0-6` **98.50%** `[97.3,99.5]` (Max20 **`3.19`**, Conv `0.838`) | `382-0-18` **95.50%** `[93.5,97.5]` (Max20 `1.71`) | `1971-1-28` **98.58%** `[98.1,99.1]` | **99.0%** | **100.0%** | 98.0% | 95.5% | **100.0** / 98.0 / 99.0 / 97.3 / 100.0 / 99.0% |
| `farm_s4_counter` | `397-0-3` **99.25%** `[98.3,100.0]` (Max20 `2.05`, Conv **`0.940`**) | `383-0-17` **95.75%** `[93.8,97.8]` (Max20 `1.98`) | `1959-0-41` **97.95%** `[97.3,98.6]` | 88.5% | **100.0%** | **98.5%** | 97.5% | 98.5 / 99.5 / 97.5 / 99.5 / 100.0 / 100.0% |
| `farm_s4_wB` | `395-0-5` **98.75%** `[97.5,99.8]` (Max20 `2.07`, Conv `0.939`) | `387-0-13` **96.75%** `[95.0,98.5]` (Max20 `1.99`, Conv `0.718`) | `1950-1-49` **97.53%** `[96.9,98.2]` | 89.5% | 98.0% | **98.5%** | 95.3% | 97.0 / **100.0** / 98.0 / 99.5 / 100.0 / 99.5% |

### 5.4 M3 Offside vs V4 Suite (`400g` Paired-Seed Mirrored Each)

| V4 Opponent (Group) | `farm_s4_macro` | `farm_s4_tempo` | `farm_s4_counter` | `farm_s4_wB` |
| :--- | :---: | :---: | :---: | :---: |
| `v4_macro_v1` (3a) | `395-0-5` 98.75% `[97.8,99.8]` (`-0.5pp`) | `396-0-4` **99.00%** `[98.0,99.8]` (`+0.0pp`) | `373-0-27` 93.25% `[90.8,95.5]` (`-0.5pp`) | `387-0-13` 96.75% `[94.8,98.5]` (`-2.5pp`) |
| `v4_champ_v3` (3a) | `365-0-35` **91.25%** `[88.3,94.0]` (`+1.5pp`) | `328-0-72` 82.00% `[78.0,85.8]` (`+1.0pp`) | `171-1-228` 42.88% `[37.8,48.1]` (`-1.3pp`) | `299-0-101` 74.75% `[70.3,79.0]` (`-4.5pp`) |
| `baked_W` (3a) | `400-0-0` **100.00%** `[100,100]` (`0.0pp`) | `398-0-2` 99.50% `[98.8,100]` (`0.0pp`) | `400-0-0` **100.00%** `[100,100]` (`0.0pp`) | `398-0-2` 99.50% `[98.8,100]` (`-1.0pp`) |
| `c3_t128_fork25` (3b) | `342-0-58` 85.50% `[82.0,88.8]` (`+2.0pp`) | `354-0-46` 88.50% `[85.3,91.5]` (`+10.0pp`) | `349-0-51` 87.25% `[83.8,90.5]` (`-2.5pp`) | `355-0-45` **88.75%** `[85.5,91.8]` (`-4.5pp`) |
| `c3_post_e2_cross_t128` (3b) | `389-0-11` **97.25%** `[95.5,98.8]` (`+0.5pp`) | `383-0-17` 95.75% `[93.8,97.5]` (`-0.5pp`) | `361-1-38` 90.38% `[87.4,93.3]` (`-1.8pp`) | `360-0-40` 90.00% `[87.0,92.8]` (`+1.0pp`) |
| `s1_stage2_unlocked` (3b) | `376-0-24` 94.00% `[91.5,96.3]` (`-2.0pp`) | `392-0-8` 98.00% `[96.5,99.3]` (`-2.0pp`) | `380-0-20` 95.00% `[92.8,97.0]` (`-2.0pp`) | `394-0-6` **98.50%** `[97.3,99.5]` (`0.0pp`) |
| `c3_t256_fork25` (3b) | `375-0-25` 93.75% `[91.3,96.0]` (`-2.5pp`) | `382-0-18` 95.50% `[93.3,97.3]` (`+4.0pp`) | `391-0-9` 97.75% `[96.3,99.0]` (`-0.5pp`) | `392-0-8` **98.00%** `[96.5,99.3]` (`+1.0pp`) |
| **3a / 3b Mean (Mean \|Skew\|)** | **96.67% / 92.62%** (`1.29pp`) | 93.50% / **94.44%** (`2.50pp`) | 78.71% / 92.59% (`1.21pp`) | 90.33% / 93.81% (`2.07pp`) |

### 5.5 M4 Per-Opponent 10-Member 0-Farm V5 Gauntlet (`400g` Paired-Seed Mirrored Each)

| V5 Opponent | `farm_s4_macro` (`u1200`) | `farm_s4_tempo` (`u1050`) | `farm_s4_counter` (`u1000`) | `farm_s4_wB` (`u950`) |
| :--- | :---: | :---: | :---: | :---: |
| `exp_r17a_self` | `289-0-111` 72.25% `[68.0,76.5]` (`+4.5pp`) | `260-1-139` 65.12% `[60.5,69.8]` (`+3.8pp`) | `332-0-68` 83.00% `[79.5,86.5]` (`-6.0pp`) | `374-0-26` **93.50%** `[91.0,96.0]` (`-1.0pp`) |
| `exp_r17a_cross` | `309-0-91` 77.25% `[73.0,81.3]` (`-2.5pp`) | `359-0-41` 89.75% `[86.8,92.8]` (`-3.5pp`) | `387-1-12` **96.88%** `[95.0,98.5]` (`-0.3pp`) | `357-0-43` 89.25% `[86.3,92.3]` (`-1.5pp`) |
| `r17_s4_jugg_macro` | `258-0-142` 64.50% `[60.0,69.0]` (`+8.0pp`) | `367-0-33` **91.75%** `[88.8,94.5]` (`+2.5pp`) | `333-0-67` 83.25% `[79.5,87.0]` (`-5.5pp`) | `356-0-44` 89.00% `[85.8,92.0]` (`+2.0pp`) |
| `r17_s2_jugg_def` | `213-0-187` 53.25% `[48.0,58.3]` (`+1.5pp`) | `224-0-176` 56.00% `[51.0,61.0]` (`+10.0pp`) | `300-0-100` 75.00% `[71.3,79.0]` (`+2.0pp`) | `371-0-29` **92.75%** `[90.0,95.3]` (`+3.5pp`) |
| `r17_s1_gen` | `235-0-165` 58.75% `[54.0,63.3]` (`+2.5pp`) | `166-2-232` 41.75% `[37.0,46.5]` (`-1.0pp`) | `243-0-157` **60.75%** `[56.0,65.8]` (`+3.5pp`) | `221-0-179` 55.25% `[50.5,60.3]` (`+2.5pp`) |
| `r17_s3_tempo_jugg` | `257-0-143` 64.25% `[60.0,68.8]` (`-2.5pp`) | `218-0-182` 54.50% `[49.5,59.3]` (`+1.0pp`) | `229-0-171` 57.25% `[52.5,61.8]` (`+6.5pp`) | `258-0-142` **64.50%** `[59.8,69.3]` (`+2.0pp`) |
| `exp_r16_self` | `160-0-240` 40.00% `[35.0,44.8]` (`-5.0pp`) | `252-2-146` **63.25%** `[58.6,68.3]` (`+0.0pp`) | `253-0-147` **63.25%** `[58.5,68.3]` (`+3.5pp`) | `181-0-219` 45.25% `[40.5,50.3]` (`+4.5pp`) |
| `r16_s6_counter_b` | `98-0-302` 24.50% `[20.3,29.0]` (`+3.0pp`) | `166-1-233` 41.62% `[36.9,46.5]` (`+5.3pp`) | `169-0-231` **42.25%** `[37.5,47.0]` (`-4.5pp`) | `163-1-236` 40.88% `[35.9,46.0]` (`-1.8pp`) |
| `r16_s1_gen` | `253-0-147` 63.25% `[58.8,68.0]` (`+4.5pp`) | `277-0-123` 69.25% `[64.8,73.8]` (`+0.5pp`) | `290-0-110` **72.50%** `[68.2,76.8]` (`-8.0pp`) | `289-0-111` 72.25% `[68.0,76.5]` (`+6.5pp`) |
| `r14_s2_jugg` | `238-0-162` 59.50% `[55.0,63.8]` (`-2.0pp`) | `352-3-45` 88.38% `[85.1,91.4]` (`+0.8pp`) | `351-0-49` 87.75% `[84.5,90.8]` (`-2.5pp`) | `373-0-27` **93.25%** `[90.8,95.5]` (`-1.5pp`) |
| **M4 Mean (`Max\|Skew\|`)** | 57.75% (`8.00pp`) | 66.14% (`10.00pp`) | 72.19% (`8.00pp`) | **73.59%** (**`6.50pp`**) |
| **`WR\|Farmed` (Rate, Wilson CI)** | 57.95% `2295-0-1665` (99.0%, `[56.4,59.5]`) | 66.19% `2628-9-1340` (99.4%, `[64.7,67.7]`) | 72.30% `2887-1-1106` (99.85%, `[70.9,73.7]`) | **73.59%** `2941-1-1055` (**99.92%**, `[72.2,74.9]`) |
| **`WR\|0-Farm` (Games)** | 37.50% `15-0-25` (40g) | 56.52% `13-0-10` (23g) | 0.00% `0-0-6` (6g) | 66.67% `2-0-1` (3g) |

### 5.6 M5 Frozen R16–R28 Late-Game Forks (`400g` Each) & M5d R18–R28 BRF+ZOMG Stress Audits (`200g` Each)

| Model | M5 `v5_randlock` (`400g`) | M5 `c3_t256_fork25` (`400g`) | M5 `r16_s6_counter_b` (`400g`) | M5 Mean `\|Skew\|` | M5d `DfaRef` (`200g`) | M5d `Grandmaster` (`200g`) |
| :--- | :---: | :---: | :---: | ---: | :---: | :---: |
| `farm_s4_macro` | `205-0-195` 51.25% `[45.8,56.8]` (`-4.5pp`) \| SMFC `6.04`, GZ `0.07`, NetBRF `0.020` | `300-0-100` 75.00% `[71.0,79.0]` (`+1.0pp`) \| SMFC `4.31`, GZ `0.07` | `132-1-267` 33.12% `[28.3,38.1]` (`+5.8pp`) \| SMFC `7.24`, GZ `0.12` | `3.75pp` | `140-0-60` 70.00% `[63.0,77.0]` (`-4.0pp`) \| GZ `0.02`, SMFC `3.90`, Peak30 `0.79` | `151-0-49` 75.50% `[69.5,81.0]` (`-1.0pp`) \| GZ `0.05`, SMFC `2.34`, Peak30 `0.82` |
| `farm_s4_tempo` | `246-0-154` 61.50% `[56.8,66.3]` (`+3.0pp`) \| SMFC `8.41`, GZ `0.05` | `362-0-38` **90.50%** `[87.5,93.3]` (`+2.0pp`) \| SMFC `5.53`, GZ `0.04` | `136-0-264` **34.00%** `[29.5,38.5]` (`-1.0pp`) \| SMFC `9.67`, GZ `0.04` | `2.00pp` | `160-0-40` **80.00%** `[74.5,85.5]` (`-10.0pp`) \| GZ `0.01`, SMFC `5.81`, Peak42 `0.093` | `156-0-44` **78.00%** `[71.5,84.0]` (`-6.0pp`) \| GZ `0.01`, SMFC `4.17`, Peak42 `0.104` |
| `farm_s4_counter` | `251-0-149` **62.75%** `[57.8,68.0]` (`+0.5pp`) \| SMFC `10.52`, GZ `0.07` | `324-0-76` 81.00% `[76.8,85.3]` (`-3.0pp`) \| SMFC `6.28`, GZ `0.07` | `127-0-273` 31.75% `[27.5,36.0]` (`+2.5pp`) \| SMFC `10.73`, GZ `0.06` | `2.00pp` | `159-0-41` 79.50% `[74.5,84.5]` (`+1.0pp`) \| GZ `0.02`, SMFC `6.64`, NetBRF `0.010` | `143-0-57` 71.50% `[65.0,77.5]` (`+3.0pp`) \| GZ `0.02`, SMFC `5.13`, Peak30 `0.82` |
| `farm_s4_wB` | `250-0-150` 62.50% `[58.0,67.0]` (`+1.0pp`) \| SMFC `9.36`, GZ `0.06` | `336-0-64` 84.00% `[79.5,88.0]` (`+2.0pp`) \| SMFC `5.95`, GZ `0.07` | `132-0-268` 33.00% `[28.8,37.3]` (`+0.0pp`) \| SMFC `10.86`, GZ `0.07` | **`1.00pp`** | `144-0-56` 72.00% `[66.0,77.5]` (`+4.0pp`) \| GZ `0.00`, SMFC `6.76`, Peak30 `0.78` | `152-0-48` 76.00% `[70.0,82.0]` (`-4.0pp`) \| GZ `0.01`, SMFC `4.72`, NetBRF `0.015` |

---

## 6. Orthogonality, Basin-Floored Portfolio, M6 `85.2M` Audit & `20×20 -> 23×23 -> 25×25 -> 26×26` Exact LP

### 6.1 Wave-A Orthogonality & Basin-Floored 3-Main Farming Portfolio (`m6_target_portfolio.json`)
- **Pairwise Matchup Pearson Correlations `r` across the 20 Baseline Opponents:**
  - `r(farm_s4_macro, farm_s4_tempo) = +0.6346`
  - `r(farm_s4_macro, farm_s4_counter) = +0.8048`
  - `r(farm_s4_tempo, farm_s4_counter) = +0.7232`
  - **`mean |r| = 0.7209`** (meaningful local splits — e.g., `macro` beat `r17_s1_gen` `58.8%` vs `tempo` `41.8%`, `tempo` beat `exp_r16_self` `63.3%` vs `macro` `40.0%`, `counter` beat `exp_farm2_cross` `92.8%` vs `tempo` `46.8%` — yet still moderately correlated globally because all three dominate the older S2/S3/R17 cast).
- **Vetting & Basin-Floored Solver (`solve_basin_floored_deploy_minimax`):**
  - Strict vetting (`EarlyFarm >= 85%`, `Max 2-0+ >= 1.50`): `farm_s4_tempo` strictly vetted (`95.9%`, `1.65`); `farm_s4_macro` (`99.6%`, `1.47`) and `farm_s4_counter` (`96.5%`, `1.29`) fell slightly below `1.50` -> logged fallback to all 3 Stage-4 Wave-A mains per specification.
  - Soft `max_penalty_pp = 3.0` yielded `{counter: 67.36%, macro: 16.32%, tempo: 16.32%}` (`eff_sup = 1.973`, `minimax_vs_23 = 60.75%`). Enforcing the `0.20` hard basin floor per basin satisfied BOTH `eff_sup >= 2.25` and `max_weight <= 0.60`:
  - **Final M6 Target Portfolio:** **`farm_s4_counter = 60.00%`, `farm_s4_macro = 20.00%`, `farm_s4_tempo = 20.00%`** (`eff_sup = 2.273`, `max_weight = 60.00%`, `minimax_vs_23 = 61.43%`, `lp_penalty = +3.68pp`, worst attacker `r16_s6_counter_b`).

### 6.2 Fresh `85.2M` (`650u`) Dual-Basin M6 Exploiters & Key Stage-4 H2H (`400g` Mirrored Each)

- **M6 Inits:** `exp_farm4_self` initialized from `farm_s4_counter` (`60%` weight); `exp_farm4_cross` initialized from **`r17_s1_gen`** (selected as highest-EV non-S4 attacker vs portfolio: `r17_s1_gen = 43.45%` > `r16_s1_gen = 30.00%` > `exp_farm2_cross = 19.30%` > `exp_farm3_cross = 8.73%` > `exp_r17a_cross = 8.47%` — notice every single prior exploiter was below `20%` EV!).
- **M6 Hygiene (`check_exploiter_hygiene`):** BOTH passed `healthy = True`:
  - `exp_farm4_self`: `u100 = 81.8%`, `peak = 98.0%@U640`, `final = 96.8%`, `AvgR = 20.3`.
  - `exp_farm4_cross`: `u100 = 80.0%`, `peak = 99.6%@U550`, `final = 97.0%`, `AvgR = 14.8`.
- **M6 Exact Mixture Exploitability vs Basin-Floored 3-Main Portfolio:**
  - `exp_farm4_self`: **`95.33%`** (Paired 95% CI `[93.85, 96.68]%` | vs `macro 91.63%`, `tempo 98.50%`, `counter 95.50%`).
  - `exp_farm4_cross`: **`99.10%`** (Paired 95% CI `[98.45, 99.65]%` | vs `macro 98.75%`, `tempo 99.75%`, `counter 99.00%`).

| Matchup (`A vs B`, `400g` Mirrored) | `W-D-L` (A) | A WR% | Paired 95% CI | `seat_skew_pp` | AvgR |
| :--- | :---: | ---: | :---: | ---: | ---: |
| `farm_s4_counter` vs `exp_r17a_cross` / `exp_farm2_cross` / `exp_farm3_cross` | `387-1-12` / `371-0-29` / `376-0-24` | **96.9% / 92.8% / 94.0%** | — | `-0.3 / +1.5 / +2.0pp` | 18.3 |
| `farm_s4_counter` vs `exp_farm2_self` / `exp_farm3_self` | `389-0-11` / `396-0-4` | **97.3% / 99.0%** | — | `+1.5 / +0.0pp` | 14.0 |
| `farm_s4_counter` vs `farm_s4_macro` / `farm_s4_tempo` | `274-0-126` / `260-0-140` | **68.50% / 65.00%** | `[63.8,73.0]` / `[60.5,69.5]` | `-1.0 / +2.0pp` | 20.6 |
| `farm_s4_macro` vs `farm_s4_tempo` | `262-2-136` | **65.75%** | `[61.0, 70.4]` | `-3.50pp` | 19.40 |
| **`farm_s4_wB` vs `exp_farm4_self`** | `311-0-89` | **77.75%** *(exp `22.25%`)* | `[73.5, 81.8]` | `+6.50pp` | 22.17 |
| **`farm_s4_wB` vs `exp_farm4_cross`** | `376-0-24` | **94.00%** *(exp `6.00%`)* | `[91.8, 96.0]` | `+0.00pp` | 18.26 |
| **`farm_s4_wB` vs `exp_farm2_self` / `exp_farm2_cross`** | `359-2-39` / `335-1-64` | **90.00% / 83.88%** | `[87.1,92.8]` / `[80.2,87.1]` | `+7.0 / +4.8pp` | 17.3 |
| **`farm_s4_wB` vs `exp_farm3_self` / `exp_farm3_cross`** | `382-0-18` / `350-0-50` | **95.50% / 87.50%** | `[93.5,97.5]` / `[84.5,90.5]` | `-3.0 / -7.0pp` | 17.7 |
| `farm_s4_wB` vs `farm_s4_macro` / `farm_s4_tempo` / `farm_s4_counter` | `314-0-86` / `253-0-147` / `272-0-128` | **78.5% / 63.3% / 68.0%** | — | `-2.0 / +4.5 / 0.0pp` | 22.1 |
| `farm_s4_wB` vs `farm_s3_macro` / `farm_s3_combat` / `farm_s3_wB` | `387-0-13` / `374-0-26` / `246-0-154` | **96.8% / 93.5% / 61.5%** | — | `-1.5 / -1.0 / -2.0pp` | 20.0 |

### 6.3 Exact Offside LP Progression (`10×10 -> 15×15 -> 20×20 -> 23×23 -> 25×25 -> 26×26`)

| Population Matrix | Mains | Restricted Minimax Deploy Attacker WR% | Worst Attacker | Deploy `eff_sup` | Farming Share | Farming-Only LP (S4-Only LP) | Deploy Mixture (Farming Mains in **Bold**) | Symmetric Nash (All Members) |
| :--- | :---: | ---: | :--- | ---: | ---: | :---: | :--- | :--- |
| **10×10** (0-Farm R17) | 7 | `77.00%` | `exp_r17a_self` | 1.00 | 0.00% | — | `r17_s4_jugg_macro 100%` | `exp_r17a_cross 100%` |
| **15×15** (Stage-2 Final) | 10 | `66.04%` | `exp_r17a_cross` | 1.84 | 64.72% | — | **`farm_wB_counter 64.7%`**, `r17_s4 35.3%` | `exp_r17a_cross 100%` |
| **20×20** (Stage-3 Final) | 13 | `53.72%` | `r17_s2_jugg_def` | 2.89 | 60.73% | — | **`farm_s3_wB 49.7%`**, `r17_s1 28.1%`, **`farm_s3_macro 11.0%`**, `r17_s4 7.8%`, `r17_s2 3.4%` | **`farm_s3_wB 41.5%`**, `exp_r17a_cross 41.1%`, `exp_farm2_cross 17.5%` |
| **23×23** (+ S4 Wave-A) | 16 | **`50.00%`** | `r17_s3_tempo_jugg` | 1.63 | **76.65%** | **55.46%** (`57.75%`) | **`farm_s4_counter 76.65%`**, `r17_s3_tempo_jugg 12.06%`, `r16_s6_counter_b 11.28%` | **`farm_s4_counter 76.65%`**, `r17_s3 12.06%`, `r16_s6 11.28%` (`eff=1.63`, **0% exploiters!**) |
| **25×25** (+ S4 M6 Exps) | 16 | **`52.80%`** | `farm_s4_counter` | **2.92** | 50.37% | 66.84% (`98.75%`) | **`farm_s4_counter 50.37%`**, `r17_s3 21.34%`, `r16_s6 19.17%`, `r17_s4 7.80%`, `r17_s1 1.32%` | **`farm_s4_counter 36.96%`**, `exp_farm4_cross 17.18%`, `exp_r17a_self 13.20%`, `farm_s1_macro 9.69%`, `r16_s6 9.65%`, `r17_s1 6.76%`, `r17_s3 6.56%` (`eff=4.74`) |
| **26×26** (+ S4 Wave-B `farm_s4_wB`) | 17 | **`51.13%`** | `exp_r16_self` | 1.76 | **70.54%** | **56.23%** (**`58.48%`**) | **`farm_s4_wB 70.54%`**, `r17_s1_gen 26.53%`, `r16_s6_counter_b 2.92%` | **`farm_s4_wB 57.45%`**, `exp_r16_self 22.34%`, `r17_s1_gen 20.21%` (**`eff=2.38`**) |

**Exploiter Collapse in `26×26`:** Against the `26×26` Deploy Mixture, EVERY exploiter ever trained sits well below `36%` (`exp_farm4_self = 19.12%`, `exp_farm4_cross = 12.39%`, `exp_farm3_cross = 9.59%`, `exp_farm2_cross = 13.73%`, `exp_r17a_cross = 35.15%`). Against the 4-Main S4-Only Deploy (`farm_s4_wB 52.92% + farm_s4_counter 47.08%`), `exp_farm4_self = 56.74%` (`[54.5, 59.0]%`) and `exp_farm4_cross = 49.79%` (`[48.5, 51.1]%`).

---

## 7. Root-Cause Analysis of Remaining Graduation Gaps & Next-Stage Roadmap

1. **Deep Multi-Plantation Economics Under Short-Round Combat (`Max 2-0+ = 1.65 vs 1.80`, `ConvRatio = 0.61 vs 0.70`, `Peak 3-0+ | R18+ = 0.09 vs 0.80`):**
   - Stage 4 proved that pure RL *can* reach `3.19` Plantations vs `DfaRef` and `2.66` in SelfPlay (`farm_s4_tempo`), and even *increase* `Max 2-0+` by `+14.2%` during `500u` of unanchored pure RL. However, `6,800` of the `9,800` pooled M1 games are M3/M4 matches vs 0-farm rushers (`AvgR = 14–19R`), where PPO's exact zero-sum optimum is **1 fast Plantation (`2-0` by R7.8) + early SMFC/rush defense** (`73.6%` WR!) rather than greedily adding a 2nd/3rd Plantation and `3-0` Republics. Notice `farm_s4_tempo` (`1.65/g`) is only `0.15/g` below `1.80`, while `Peak 3-0+ | R18+ = 0.094` reflects that pure RL converts extra cash into aggressive counter-rushes or SMFCs instead of `3-0` Republics once it already has a winning board on R18.
2. **Fresh `85.2M` M6 Exploitability Against Isolated Farming Portfolios (`95.3% / 99.1%` vs `<= 68%`):**
   - Although `farm_s4_wB` completely crushed both `exp_farm4_self` (`77.8%`) and `exp_farm4_cross` (`94.0%`) in Wave B — and drove `26×26` LP down to `51.13%` (`56.23%` Farming-Only) — the Wave-A 3-main portfolio had `mean|r| = 0.721` and shared common early-mid timing vulnerabilities (`exp_farm4_cross` ended games at `AvgR = 13.2–15.7`!). Achieving `<= 68%` against a *brand-new* `85.2M` exploiter requires **true structural orthogonality (`mean|r| <= 0.35`)** across defenders (e.g., pairing a fast-aggro anti-rusher farmer like `farm_s4_wB` with a true defensive late-game `3-0`/Ace-GZ turtle farmer and a mid-game R13-R18 counter-timing farmer, or running iterative multi-wave PSRO with explicit diversity regularization against prior exploiters).
3. **`M5 / M5d` Final 2pp Margin & `GZ/g` Preservation (`0.00–0.07/g`):**
   - `farm_s4_tempo` reached `80.0% / 78.0%` on M5d (`-2.0pp` on GM) and `90.5%` on M5 `c3_t256`, while `farm_s4_counter`/`wB` reached `62.75% / 62.50%` on M5 `v5_randlock` (`-2.25pp` vs `65%`). Increasing late-game fork exposure slightly during the `KLA=0` tail (keeping `fork_prob >= 0.18` with denser multi-ZOMG snapshots where SMFC alone cannot hold without GZ) should close both the `2pp` M5/M5d margin and lift `GZ/g`.

---

## 8. Provenance & Artifact Manifest

- **Orchestrator:** [`scripts/run_offside_farm_stage4.py`](../scripts/run_offside_farm_stage4.py)
- **Checkpoints (`checkpoints_offside_farm_s4/`):**
  - `v5_farm_seed_v4.pt` (Step 4.1 `0-1`-Free Class-Weighted DAgger v4, `350u`)
  - `farm_s4_foundation/ckpt_u700.pt` (Step 4.2A Macro-Republic Foundation Anchor, `700u`, `10/11` Fast)
  - `farm_s4_macro/ckpt_u1200.pt` (Basin M, `1200u`, `500u` pure-RL tail — `15/20` Tier-1, `10/20` Tier-2, `98.15%` 10-Bot)
  - `farm_s4_tempo/ckpt_u1050.pt` (Basin T, `1050u`, `500u` pure-RL tail — `15/20` Tier-1, **`12/20` Tier-2**, `1.65` Max 2-0+, `98.58%` 10-Bot)
  - `farm_s4_counter/ckpt_u1000.pt` (Basin C, `1000u`, `500u` pure-RL tail — **`17/20` Tier-1**, `10/20` Tier-2, `72.19%` M4)
  - `exp_farm4_self/latest.pt` & `exp_farm4_cross/latest.pt` (Step 4.3 M6 Fresh `85.2M` Dual-Basin Exploiters)
  - `farm_s4_wB/ckpt_u950.pt` (Step 4.3 Wave-B Counter-Farm, `950u`, `500u` pure-RL tail — **`17/20` Tier-1**, `11/20` Tier-2, **`73.59%` M4 @ `99.92%` farmed & `6.50pp` skew**, **`70.54%` 26×26 LP**, **`57.45%` #1 26×26 SymNash**)
- **Logs & Exact LP Matrices (`logs/offside_farm_s4/`):**
  - `seed_v4_seed.json`, `seed_v4_fast.json`, `foundation_train_meta.json`, `meta_s4_{macro,tempo,counter}.json`, `m6_target_portfolio.json`, `wave_b_s4_train_meta.json`
  - `farm_s4_{macro_u1200,tempo_u1050,counter_u1000,wB_u0950}_full.{json,md}`
  - `m5d_evals/*.json`, `pair_evals/*.json`, `probe_h2h/*.json`, `payoff_cache.json`
  - `payoff_23x23_lp.json`, `payoff_25x25_lp.json`, `payoff_26x26_lp.json`
