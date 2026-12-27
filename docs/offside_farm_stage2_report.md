# Offside-Only Stage-2 Farming Campaign Report

**Date:** 2026-12-27  
**Map & Provenance:** 100% Offside-Only (`data/maps/offside.toml`), `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`, `--search-every 0`, `--wait1-only`, `--disable-reserve`  
**Verified `sim_hash`:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` (`btdb-sim-v2026.5-parity`, `v5-mask-2026.5-tgt1.5s-ace2s-24sends`)  
**Orchestrator:** [`scripts/run_offside_farm_stage2.py`](../scripts/run_offside_farm_stage2.py)  
**Evaluation Suite:** [`scripts/eval_offside_farm_suite.py`](../scripts/eval_offside_farm_suite.py) (native `T=1.0` stochastic sampling, per-game GRU reset, 5,000-resample paired-by-seed / paired-by-snapshot 95% CIs, exact `base+twin` mirror-balanced forks)

---

## 1. Executive Summary & Capability Verdict

> **VERDICT: OFFSIDE FARMING CAPABILITY NOT YET ACHIEVED (PARTIAL — MAJOR COMBAT, M5 FORK, & EXACT-LP BREAKTHROUGHS; DEEP MULTI-PLANTATION FARMING & M6 EXPLOITABILITY REMAIN UNSOLVED).**

Stage 2 delivered massive, authentic pure-RL (`shaping=0.0`, `KLA=0` final tails of `450u–500u`) leaps in **Offside combat strength, late-game M5 fork mastery, and unconstrained 15×15 Exact LP co-defense** compared to Stage 1 (`track1_u300`), while our anti-fake-farming telemetry (`Max 2-0+`, `ConvRatio`, `UpgFarmP1`, `Peak 3-0+`, `M4 Farmed Rate`, `GZ/g`) and fresh `85.2M` M6 exploiters cleanly exposed the exact remaining gaps for Stage 3:

| Model (Final Pure-RL Tail) | Tier-1 PASS | Tier-2 STRETCH | M1 EarlyFarm% | M1 Max 2-0+/g | M1 ConvRatio | M2 DfaRef / R13 / 10-Bot | M3 V4 (3a / 3b) | M4 10-V5 Mean (WR\|Farmed, Rate) | M5 Forks (Rand / C3 / R16s6) | Exact LP Share |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| *Stage-1 `track1_u300` (KLA=0@U300)* | 8/20 | 3/20 | 99.3% | 0.99 | 0.451 | 82.5% / 53.4% / 70.7% | 73.1% / 73.3% | 18.64% (19.2%, 82.0%) | 19.0% / 53.8% / 11.8% | — |
| **`farm_s1_macro` (`u1200`, 500u KLA=0)** | **11/20** | **7/20** | 97.9% | 0.41 | 0.185 | 97.8% / **99.3%** / 91.4% | **93.1%** / **92.4%** | **57.51%** (44.8%, 7.3%) | 48.1% / 83.4% / 31.4% | **10.82%** (12×12 & 14×14) |
| **`farm_s2_combat` (`u1000`, 450u KLA=0)** | 10/20 | **7/20** | **100.0%** | **0.50** | **0.364** | 92.0% / 89.3% / 84.9% | 75.3% / 71.8% | 50.29% (44.3%, **36.9%**) | **75.5%** / **87.8%** / **57.5%** | 0.00% |
| **`farm_wB_counter` (`u900`, 450u KLA=0)** | 8/20 | 4/20 | 61.2% | 0.41 | 0.117 | **99.5%** / 98.0% / **92.4%** | 78.5% / 83.2% | 44.24% (**45.5%**, 6.3%) | 46.3% / 69.8% / 34.3% | **64.72%** (15×15) |

### Key Breakthroughs Achieved in Stage 2
1. **Combat Parity & Dominance vs 0-Farm R17 Gen-8 Gauntlet (`M4`):** `farm_s1_macro` jumped **+38.87pp** over Stage 1 (`18.64% -> 57.51%`), beating **6 of 10** R17 Gen-8 0-farm policies (`exp_r17a_self` `92.00%`, `r14_s2_jugg` `82.00%`, `r17_s3_tempo_jugg` `79.00%`, `r17_s2_jugg_def` `76.00%`, `r17_s4_jugg_macro` `71.38%`, `r16_s6_counter_b` `56.25%`). `farm_s2_combat` also cleared the `>= 50%` Tier-1 M4 gate (`50.29%`) while farming in `36.85%` (`1,474 / 4,000` games) of M4 matches.
2. **All 3 Tier-2 STRETCH M5 Late-Game Fork Gates Swept:** With the `<15%` safeguard enabling `--kl-anchor-max-round 15` (unconstrained R16–R28 fork exploration), `farm_s2_combat` crushed `v5_randlock_anchor` **75.50%** (`301-2-97`, **+56.5pp** vs Stage 1!), `c3_t256_fork25` **87.75%** (`351-0-49`, **+34.0pp**), and `r16_s6_counter_b` **57.50%** (`230-0-170`, **+45.75pp**), scaling to `12.34 SMFC/g` (`17.57/g` vs `r16_s6_counter_b`).
3. **Unconstrained Exact LP Co-Defense & Minimax Reduction (`77.00% -> 69.54% -> 66.04%`):**
   - Over the 10-member 0-farm R17 Gauntlet alone, exact LP minimax attacker WR is **77.00%** (`r17_s4_jugg_macro = 100%`, worst attacker `exp_r17a_self`).
   - Adding Wave-A `{farm_s1_macro, farm_s2_combat}` cuts minimax attacker WR by **-7.46pp** to **69.54%** (`r17_s4_jugg_macro 89.18% + farm_s1_macro 10.82%`), and this exact solution **survives M6 unchanged** in the 14×14 LP.
   - Adding Wave-B `farm_wB_counter` (which achieved `35.50%` vs `exp_r17a_cross` — higher than every single 0-farm R17 main — and flipped `exp_farm2_self` from `99.00%` exploit down to `42.25%`) cuts 15×15 minimax attacker WR a further **-3.50pp** to **66.04%** (`farm_wB_counter 64.72% + r17_s4_jugg_macro 35.28%`, `eff_support=1.84`).
4. **Genuine Pure-RL Tail Farming Rebound (`farm_s2_combat`):** During its `450u` strict `KLA=0` tail (`U550 -> U1000`), `farm_s2_combat` **increased** `Max 2-0+` (`0.542 -> 0.580/g`), more than doubled `ConvRatio` (`0.187 -> 0.448`), expanded `M4 Farmed Rate` (`33.5% -> 45.8%`), raised `M4 WR | Farmed` (`47.8% -> 54.4%` fast), and achieved `1.65 Max 2-0+/g` with **`0.937 ConvRatio`** against `DfaRef` (`92.00%` WR).

### Key Gaps Remaining (Why Capability Is NOT Yet Achieved)
1. **Shallow Single-Farm (`0-0`/`1-0`) Tempo Drift Instead of Deep Multi-Plantation Macro:** None of the 3 final mains cleared the 5 deep-farming M1 gates (`Max 2-0+ >= 1.8/g`, `ConvRatio >= 0.70`, `UpgFarmP1 >= 3.5/g`, `1st 2-0 Round <= 8.5R`, `Peak 3-0+ | R18+ >= 0.8/g`). Against the R8–R13 hyper-aggressive 0-farm Gauntlet (`AvgR = 12.5–14.5R`), pure RL converged toward placing 1 early farm (`EarlyFarm = 97.9%–100%` in Wave A; dropping to `31.7%` in M4 for Wave B) and selling it into R13 defense/counter-rush rather than scaling to `2–3× 2-0` Plantations and `3-0` Republics.
2. **Near-Zero Ground Zero (`GZ`) Usage (`0.00–0.01/g`):** Despite fork-aware DAgger v2, `v5_farm_seed_v2.pt` only fired `0.02 GZ/g` in M5 forks, and RL replaced GZ completely with massive SMFC spam (`5.1–17.6 SMFC/g`).
3. **M6 Fresh `85.2M` Exploitability:** Both M6 exploiters achieved `99.00%` (`exp_farm2_self`) and `100.00%` (`exp_farm2_cross`) against the Wave-A Nash (`farm_s1_macro=100%`) via R12–R13 rush kills. Wave-B flipped `exp_farm2_self` (`42.25%`), but because `exp_farm2_cross` only received `2.0%` (`min_floor`) PFSP mass in `wave_b_train_meta.json`, `exp_farm2_cross` remained `400-0-0` (`100.00%`) against `farm_wB_counter`.

---

## 2. Step 2.1 — Fork-Aware `v5_farm_seed_v2.pt` vs Stage-1 `v5_farm_seed_d48.pt`

`v5_farm_seed_v2.pt` was trained via `rl/clone_v4_to_v5.py` (`--teacher-mode dfa_ref --mode 34 --map-summary-dim 48 --fork-archive offside_v2026_4_r16_28_train.btdbarch --fork-prob 0.25 --fork-include-bots --fork-burnin 12 --updates 250 --epochs 3 --beta-start 1.0 --beta-end 0.15 --label-smooth 0.015 --lr 1.5e-3 --lr-end 1.5e-4 --seed 242`) against 4 frozen `D_map=48` V5 opponents (`r17_s2_jugg_def`, `exp_r17a_self`, `r17_s4_jugg_macro`, `r16_s6_counter_b`). At U250, DAgger reached `Acc(all/nw/ptr/cand) ≈ 92.5%/35%/90%/98.8%` with `VF_BCE ≈ 0.18` and live teacher `GZ/Ability` action share `0.14–0.24%`.

### Side-by-Side Comparison (`--tier seed` & `--tier fast`)

| Metric | Stage-1 `v5_farm_seed_d48` (`fast`) | Stage-2 `v5_farm_seed_v2` (`seed`) | Stage-2 `v5_farm_seed_v2` (`fast`) | Delta (`fast`) |
| :--- | ---: | ---: | ---: | :---: |
| **Seed Gate** | 2/4 (`FAIL`) | **3/4** (`FAIL`, only DfaRef WR) | 2/4 (`FAIL`) | +1 on `seed` |
| **M1 EarlyFarm% (`<=R5`)** | 99.78% | **99.33%** | **99.11%** | -0.67pp (`>=95%` PASS) |
| **M1 Max 2-0+/g (Seed / Pooled Fast)** | 1.54 /g (Bots 2.56, SP 2.68) | **2.40 /g** | 1.40 /g (Bots 2.38, SP 2.50) | `>=2.0` PASS on `seed` |
| **M1 ConvRatio / UpgFarmP1/g** | 0.419 / 5.29 | 0.540 / **8.54** | 0.395 / **5.34** | +0.05 UpgFarmP1 |
| **M1 Peak 3-0+ \| R18+ (Pooled)** | 0.47 | **0.65** | **0.54** (Bots 0.67) | **+0.07 (+15%)** |
| **M2 DfaRef (`mode=26`, 100g)** | `1-0-99` (`1.00%`, CI `[0.0, 3.0]`) | `6-0-94` (`6.00%`, CI `[2.0, 11.0]`) | `4-0-96` (`4.00%`, CI `[1.0, 8.0]`) | **+3.00pp (4×)** |
| **M2 R13Punisher (`mode=32`, 100g)** | `20-0-80` (`20.00%`) | `17-0-83` (`17.00%`) | `18-0-82` (`18.00%`) | -2.00pp |
| **M4 Top-4 V5 Mean WR (400g)** | `3.75%` (`WR\|Farmed 3.01%`) | — | **`6.00%`** (`WR\|Farmed 6.59%`) | **+2.25pp (+3.58pp Farmed)** |
| **M5 Fork vs `v5_randlock_anchor` (100g)** | `1-0-99` (`1.00%`, CI `[0.0, 3.0]`, skew `+2.0pp`) | — | **`10-0-90` (`10.00%`, CI `[4.0, 17.0]`, skew `+4.0pp`)** | **+9.00pp (10×)** |
| **M5 Fork Telemetry (`SMFC` / `GZ` / `3-0+` / `4-2 BRF`)** | `1.02` / `0.01` / `1.11` / `0.08` (`R25+=32%`, `AvgR=22.0`) | — | **`1.84` / `0.02` / `1.51` / `0.07`** (`R25+=59%`, `AvgR=24.2`, `UpgFarmP1=2.34`) | **+80% SMFC, +36% 3-0+, +27pp R25+** |

**Safeguard Triggered:** Although `v5_farm_seed_v2.pt` delivered a **10×** jump on M5 forks (`1% -> 10%`), `+27pp` R25+ survival, `+36%` Peak 3-0+, and `2.15×` fork `UpgFarmP1`, its M5 WR (`10.00%`) remained `< 15.0%` and `GZ/g` stayed `0.02`. Per the campaign safeguard, `--kl-anchor-max-round 15` was automatically enabled on `farm_s2_combat` so R16–R28 fork exploration was 100% unconstrained — which directly produced `farm_s2_combat`'s **75.50% / 87.75% / 57.50% M5 sweep**!

---

## 3. Step 2.2 & Wave-B — `KLA > 0 -> KLA = 0` Pure-RL Tail Delta Trajectories (`--tier fast`)

All three mains ran with strict `KLA = 0.0` pure-RL tails (`500u` on `farm_s1_macro`, `450u` on `farm_s2_combat`, `450u` on `farm_wB_counter`) at active learning rates (`lr >= 4e-5`).

### 3.1 `farm_s1_macro` (`1200u`, `T=256`, `mode=34`, `KLA 0.035 -> 0 @ U700`, `500u` Pure-RL Tail)

| Checkpoint | Phase | Fast Gate | EarlyFarm% | Max 2-0+/g | ConvRatio | UpgFarmP1 | 1st 2-0 R | Sell->Def% | DfaRef | R13Pun | M3 (Mac / C3) | M4 Top-4 (WR\|F, Rate) | M5 Rand (SMFC / GZ) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `seed_v2` (`U0`) | DAgger | 2/11 | 99.1% | 1.40 | 0.395 | 5.34 | 7.44 | 54.9% | 4.0% | 18.0% | 0.0% / 2.0% | 6.0% (6.6%, 83.5%) | 10.0% (1.84 / 0.02) |
| `ckpt_u200` | KLA > 0 | 7/11 | 99.7% | 1.09 | 0.350 | 4.41 | 9.17 | 61.4% | 66.0% | 82.5% | 11.0% / 56.5% | 54.9% (52.6%, 73.5%) | 30.0% (2.02 / 0.04) |
| `ckpt_u400` | KLA > 0 | 6/11 | 99.8% | 0.76 | 0.207 | 4.11 | 8.41 | 56.9% | 62.0% | 79.5% | 36.0% / 48.0% | 69.8% (**74.0%**, 37.5%) | 39.0% (1.48 / 0.00) |
| **`ckpt_u700`** | **KLA = 0** | 6/11 | 99.7% | **0.65** | 0.166 | 3.15 | 12.78 | 70.1% | 98.0% | 91.0% | 70.0% / 46.0% | 75.3% (32.1%, 7.0%) | 47.5% (3.47 / 0.00) |
| `ckpt_u900` | Tail +200u | 5/11 | 98.7% | 0.34 | 0.122 | 1.54 | 13.62 | 65.0% | 91.0% | 96.0% | 96.5% / 49.0% | 63.4% (43.2%, 5.5%) | 46.0% (5.43 / 0.00) |
| **`ckpt_u1200`** | **Tail +500u** | **8/11** | **98.0%** | **0.34** | **0.173** | **1.33** | 14.10 | **71.3%** | **100.0%** | **98.0%** | **99.0% / 82.0%** | **77.8%** (45.0%, 5.0%) | **55.0%** (6.37 / 0.00) |
| *Tail Delta (`U700->U1200`)* | *Pure RL* | *+2* | *-1.7pp* | *-0.31 (-48%)* | *+0.007* | *-1.82* | *+1.32R* | *+1.2pp* | *+2.0pp* | *+7.0pp* | *+29 / +36pp* | *+2.5pp (+12.9pp, -2.0pp)* | *+7.5pp (+2.90 SMFC)* |

*Note:* Because `Max 2-0+` drifted `-48%` (`> 20%` threshold) during the pure-RL tail (`U700 -> U1200`), `farm_s1_macro/ckpt_u700.pt` also received an official `--tier full` audit (Section 4). Notice also the striking `U400` datapoint: while still farming `37.5%` of M4 games (`73.5%` at `U200`), `farm_s1_macro` posted **74.0% `WR | Farmed`** against M4 Top-4 before trading 2-0 upgrades for faster R13 combat (`77.8%` M4 Top-4 at `U1200`).

### 3.2 `farm_s2_combat` (`1000u`, `T=256`, `mode=30`, Nash PFSP, `KLA 0.028 -> 0 @ U550`, `--kl-anchor-max-round 15`, `450u` Pure-RL Tail)

`stage2a_train_meta.json` (`eff_support=10.18`): `exp_r17a_cross=12.09%`, `exp_r17a_self=11.91%`, `r17_s4_jugg_macro=10.00%`, `r17_s1_gen=10.00%`, `r17_s3_tempo_jugg=10.00%`, `exp_r16_self=10.00%`, `track1_u300=10.00%`, `r16_s6_counter_b=9.00%`, `r16_s1_gen=9.00%`, `r17_s2_jugg_def=4.00%`, `r14_s2_jugg=4.00%`.

| Checkpoint | Phase | Fast Gate | EarlyFarm% | Max 2-0+/g | ConvRatio | UpgFarmP1 | 1st 2-0 R | Sell->Def% | DfaRef | R13Pun | M3 (Mac / C3) | M4 Top-4 (WR\|F, Rate) | M5 Rand (SMFC / GZ) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `ckpt_u200` | KLA > 0 | 7/11 | 100.0% | 1.03 | 0.287 | 4.49 | 8.49 | 67.6% | 86.0% | 76.5% | 16.0% / 50.0% | 56.5% (54.4%, 76.8%) | 27.0% (8.18 / 0.00) |
| `ckpt_u400` | KLA > 0 | 8/11 | 99.9% | 1.06 | 0.334 | 4.28 | 8.54 | 63.4% | 90.0% | 83.0% | 41.5% / 67.0% | 54.0% (54.2%, **81.3%**) | 51.0% (9.15 / 0.00) |
| **`ckpt_u550`** | **KLA = 0** | **9/11** | 99.7% | **0.54** | 0.187 | 2.87 | 11.24 | 63.0% | 74.0% | 90.0% | 67.0% / 51.0% | 68.5% (47.8%, 33.5%) | 52.0% (11.47 / 0.01) |
| `ckpt_u800` | Tail +250u | 6/11 | 100.0% | 0.39 | 0.277 | 1.65 | 10.78 | 79.9% | 91.0% | 87.0% | 87.0% / 47.0% | **72.8%** (44.0%, 18.8%) | 59.0% (13.36 / 0.00) |
| **`ckpt_u1000`** | **Tail +450u** | 8/11 | **99.9%** | **0.58** | **0.448** | **1.79** | **10.18** | **80.6%** | **92.0%** | 89.0% | **91.0%** / 52.0% | 65.6% (**54.4%**, **45.8%**) | **74.0%** (**13.40** / 0.00) |
| *Tail Delta (`U550->U1000`)* | *Pure RL* | *-1* | *+0.2pp* | ***+0.04 (+7%)*** | ***+0.261 (2.4×)*** | *-1.08* | ***-1.06R*** | ***+17.6pp*** | ***+18.0pp*** | *-1.0pp* | *+24 / +1pp* | *-2.9pp (**+6.6pp, +12.3pp**)* | ***+22.0pp (+1.93 SMFC)*** |

**Critical Positive Finding:** Unlike `farm_s1_macro`, `farm_s2_combat` did **NOT** drift away from farming during its 450-update pure-RL tail (`KLA=0`). Instead, `Max 2-0+` (+7%), `ConvRatio` (2.4×), `1st 2-0 Round` (-1.06R earlier), `M4 Farmed Rate` (+12.3pp), `M4 WR | Farmed` (+6.6pp), `Peak 3-0+ | R18+` (0.067 -> 0.130, nearly 2×), `Sell->Def%` (+17.6pp), and `M5 Forks` (+22.0pp) **all rose together under pure 0-shaping RL!**

### 3.3 `farm_wB_counter` (`900u`, `T=256`, `mode=30`, 14-Member Nash PFSP, `KLA 0.025 -> 0 @ U450`, `450u` Pure-RL Tail)

`wave_b_train_meta.json` (`eff_support=7.07`): `exp_r17a_cross=28.00%`, `exp_r17a_self=14.00%`, `farm_s1_macro=12.00%`, `farm_s2_combat=12.00%`, `r17_s4_jugg_macro=6.00%`, `r17_s3_tempo_jugg=6.00%`, `r17_s2_jugg_def=5.00%`, `exp_r16_self=5.00%`, and `2.00%` (`min_floor`) each on `r17_s1_gen`, `r16_s6_counter_b`, `r16_s1_gen`, `r14_s2_jugg`, `exp_farm2_self`, `exp_farm2_cross`. Initialized from `farm_s1_macro` (`ckpt_u1200.pt`), KL-anchored to `v5_farm_seed_v2.pt` (since `farm_s1_macro` `Max 2-0+ = 0.411 < 1.60/g`).

| Checkpoint | Phase | Fast Gate | EarlyFarm% | Max 2-0+/g | ConvRatio | UpgFarmP1 | 1st 2-0 R | Sell->Def% | DfaRef | R13Pun | M3 (Mac / C3) | M4 Top-4 (WR\|F, Rate) | M5 Rand (SMFC / GZ) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `ckpt_u200` | KLA > 0 | **8/11** | 99.6% | 0.53 | 0.126 | 3.17 | 11.28 | 59.9% | 80.0% | 85.5% | 93.0% / 66.0% | **80.5%** (**75.0%**, 8.0%) | 41.0% (4.10 / 0.00) |
| **`ckpt_u450`** | **KLA = 0** | 5/11 | 63.0% | **0.26** | 0.057 | 2.02 | 13.50 | 61.9% | 94.0% | 94.0% | 86.0% / 42.0% | 54.3% (33.3%, 0.8%) | 45.0% (3.03 / 0.00) |
| `ckpt_u700` | Tail +250u | 5/11 | 50.3% | 0.28 | 0.096 | 1.38 | 13.52 | 71.9% | 94.0% | 96.0% | 65.0% / 25.0% | 59.3% (60.0%, 1.3%) | 46.0% (3.02 / 0.00) |
| **`ckpt_u900`** | **Tail +450u** | 7/11 | **66.1%** | **0.39** | **0.122** | 1.88 | 14.70 | **74.1%** | **99.0%** | **97.0%** | 89.0% / 64.0% | 63.8% (50.0%, 6.5%) | **48.0%** (3.29 / 0.00) |
| *Tail Delta (`U450->U900`)* | *Pure RL* | *+2* | *+3.1pp* | ***+0.13 (+50%)*** | *+0.065 (2.1×)* | *-0.14* | *+1.20R* | *+12.2pp* | *+5.0pp* | *+3.0pp* | *+3 / +22pp* | *+9.5pp (+16.7pp, +5.7pp)* | *+3.0pp (+0.26 SMFC)* |

*Note:* `farm_wB_counter` also rebounded positively across its `U450 -> U900` pure-RL tail (`Max 2-0+` `+50%`), but its `EarlyFarm%` had already dropped sharply to `63%` by `U450` when heavy `exp_r17a_cross` (`28%` PFSP mass) pushed PPO to skip early farms against early rushers.

---

## 4. Official `--tier full` M1–M5 Audits (`400g` Mirrored Each; `9,800` Full Games + `1,200` Fork Games per Model)

### 4.1 20-Check Tier-1 PASS & Tier-2 STRETCH Master Scorecard

| # | Tier-1 PASS Check (Target) | `farm_s1_macro` (`u1200`) | `farm_s1_macro` (`u700` KLA=0) | `farm_s2_combat` (`u1000`) | `farm_wB_counter` (`u900`) |
| :-: | :--- | :---: | :---: | :---: | :---: |
| 1 | M1 EarlyFarm% `<=R5` (`>=75%`) | **97.90% PASS** | **99.82% PASS** | **99.96% PASS** | 61.21% FAIL |
| 2 | M1 Farm% (`>=85%`) | **99.74% PASS** | **99.97% PASS** | **99.98% PASS** | **98.88% PASS** |
| 3 | M1 Max 2-0+/g (`>=1.80`) | 0.411 FAIL | 0.733 FAIL | 0.497 FAIL | 0.411 FAIL |
| 4 | M1 ConvRatio (`>=0.70`) | 0.185 FAIL | 0.181 FAIL | 0.364 FAIL | 0.117 FAIL |
| 5 | M1 UpgFarmP1/g (`>=3.50`) | 1.493 FAIL | 3.438 FAIL | 1.767 FAIL | 2.118 FAIL |
| 6 | M1 Mean 1st 2-0 R (R8+) (`<=8.5R`) | 14.60R FAIL | 13.87R FAIL | 10.23R FAIL | 15.47R FAIL |
| 7 | M1 Peak 3-0+ \| R18+ (`>=0.80`) | 0.029 FAIL | 0.047 FAIL | 0.090 FAIL | 0.006 FAIL |
| 8 | M2 DfaRef mode=26 (`>=75%`) | **97.75% PASS** | **95.00% PASS** | **92.00% PASS** | **99.50% PASS** |
| 9 | M2 R13Punisher mode=32 (`>=75%`) | **99.25% PASS** | **88.75% PASS** | **89.25% PASS** | **98.00% PASS** |
| 10 | M2 10-Bot Macro (`>=90%`) | **91.40% PASS** | 86.35% FAIL | 84.90% FAIL | **92.40% PASS** |
| 11 | M2 10-Bot Worst Bot (`>=75%`) | 61.00% (`ProFarm`) FAIL | 46.00% (`ProFarm`) FAIL | 37.50% (`GM`) FAIL | 57.50% (`GM`) FAIL |
| 12 | M3a V4 Farmers Mean (`>=65%`) | **93.08% PASS** | **68.29% PASS** | **75.25% PASS** | **78.54% PASS** |
| 13 | M3b V4 Rushers Mean (`>=60%`) | **92.44% PASS** | 59.84% FAIL | **71.75% PASS** | **83.19% PASS** |
| 14 | M4 10-V5 Mean WR (`>=50%`) | **57.51% PASS** | **50.67% PASS** | **50.29% PASS** | 44.24% FAIL |
| 15 | M4 `WR \| Farmed` (`>=50%`) | 44.83% FAIL | 14.98% FAIL | 44.27% FAIL | 45.45% FAIL |
| 16 | M4 Farmed Rate (`>=65%`) | 7.25% FAIL | 11.60% FAIL | 36.85% FAIL | 6.33% FAIL |
| 17 | M4 Max `\|seat_skew\|` (`<=8.0pp`) | **6.00pp PASS** | **7.00pp PASS** | 8.75pp FAIL | 11.00pp FAIL |
| 18 | M5 vs `v5_randlock` (`>=55%`) | 48.12% FAIL | 50.00% FAIL | **75.50% PASS** | 46.25% FAIL |
| 19 | M5 vs `c3_t256_fork25` (`>=60%`) | **83.38% PASS** | **72.25% PASS** | **87.75% PASS** | **69.75% PASS** |
| 20 | M5 Mean `\|seat_skew\|` (`<=6.0pp`) | **1.92pp PASS** | **0.83pp PASS** | **2.17pp PASS** | **2.17pp PASS** |
| | **Tier-1 PASS Total** | **11 / 20** | 9 / 20 | 10 / 20 | 8 / 20 |
| | **Tier-2 STRETCH Total** | **7 / 20** | 4 / 20 | **7 / 20** | 4 / 20 |

**Tier-2 STRETCH Passes:**
- `farm_s1_macro (u1200)` (`7/20`): `EarlyFarm%` (97.9%>=85%), `Sell->Def%` (68.7%>=40%), `DfaRef` (97.8%>=85%), `R13Pun` (99.3%>=85%), `M3a` (93.1%>=80%), `M3b` (92.4%>=75%), `M5 c3_t256` (83.4%>=75%).
- `farm_s2_combat (u1000)` (`7/20`): `EarlyFarm%` (99.96%>=85%), `Sell->Def%` (77.5%>=40%), `DfaRef` (92.0%>=85%), `R13Pun` (89.3%>=85%), **`M5 v5_randlock` (75.5%>=65%)**, **`M5 c3_t256` (87.8%>=75%)**, **`M5 r16_s6_counter_b` (57.5%>=55%)** — all 3 M5 stretch gates!
- `farm_wB_counter (u900)` (`4/20`): `Sell->Def%` (62.8%>=40%), `DfaRef` (99.5%>=85%), `R13Pun` (98.0%>=85%), `M3b` (83.2%>=75%).

### 4.2 Full Anti-Fake-Farming Telemetry (M1 Pooled `9,800` Full Games + `1,200` M5 Forks)

| Model | Scope | EarlyFarm% | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1 | 1st / 2nd 2-0 R | Peak 3-0+ \| R18+ | Peak 4-2 \| R22+ | Sell->Def% | P(PF\|R1-4) | SMFC/g | GZ/g | AvgR | SelfPlay Skew |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `farm_s1_macro` (`u1200`) | Pooled Full | 97.9% | 99.7% | 0.41 | 0.185 | 1.49 | 14.60 / 16.00 | 0.03 | 0.00 | 68.7% | 64.09% | 0.46 | 0.00 | 16.4 | `-8.00pp` (`90-4-106`) |
| `farm_s1_macro` (`u1200`) | M5 Forks | 0.0% | 87.9% | 2.35 | 2.103 | 0.26 | 20.67 / 20.43 | 0.83 | 0.07 | 62.4% | N/A | 5.08 | 0.01 | 26.0 | — |
| `farm_s1_macro` (`u700`) | Pooled Full | 99.8% | 100.0% | 0.73 | 0.181 | 3.44 | 13.87 / 15.02 | 0.05 | 0.00 | 57.5% | 83.93% | 0.34 | 0.00 | 15.9 | `-9.50pp` (`90-1-109`) |
| `farm_s2_combat` (`u1000`) | Pooled Full | 100.0% | 100.0% | 0.50 | 0.364 | 1.77 | 10.23 / 12.81 | 0.09 | 0.00 | 77.5% | 60.65% | 0.37 | 0.00 | 16.0 | `-0.50pp` (`97-5-98`) |
| `farm_s2_combat` (`u1000`) | M5 Forks | 0.0% | 85.1% | 2.35 | 2.350 | 0.08 | 20.70 / 20.43 | 0.87 | 0.07 | 77.4% | N/A | **12.34** | 0.01 | 28.0 | — |
| `farm_wB_counter` (`u900`) | Pooled Full | 61.2% | 98.9% | 0.41 | 0.117 | 2.12 | 15.47 / 16.24 | 0.01 | 0.00 | 62.8% | 72.95% | 0.33 | 0.00 | 16.4 | `+9.00pp` (`109-0-91`) |
| `farm_wB_counter` (`u900`) | M5 Forks | 0.0% | 89.2% | 2.35 | 1.688 | 0.67 | 20.73 / 20.44 | 0.83 | 0.05 | 65.6% | N/A | 2.76 | 0.01 | 25.1 | — |

### 4.3 M2 Offside Bot Combat (`DfaRef`, `R13Punisher`, & 10-Bot Gauntlet incl. `TFW`)

| Model | `DfaRef` (`400g`) | `R13Punisher` (`400g`) | 10-Bot Macro (`2000g`) | `TFW` (`200g`) | `Grandmaster` | `ProFarm` | `GreedyBot` | `FarmAllOut` / `NFM` / `HFI` / `NFI` / `CBM` / `NIV` |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `farm_s1_macro` (`u1200`) | `391-0-9` (**97.75%**, CI `[96.2,99.0]`, Max20 `1.39`, Conv `0.635`) | `397-0-3` (**99.25%**, CI `[98.2,100.0]`) | `1828-0-172` (**91.40%**, CI `[90.2,92.6]`) | **92.5%** | 78.5% | 61.0% | 94.0% | 98.0 / 95.5 / 100.0 / 95.5 / 100.0 / 99.0% |
| `farm_s2_combat` (`u1000`) | `368-0-32` (**92.00%**, CI `[89.2,94.5]`, Max20 `1.65`, **Conv `0.937`**) | `357-0-43` (**89.25%**, CI `[86.0,92.2]`, Max20 `1.00`) | `1698-0-302` (84.90%, CI `[83.3,86.4]`) | 73.5% | 37.5% | **93.5%** | 78.0% | 97.0 / 88.0 / 93.0 / 92.0 / 98.5 / 98.0% |
| `farm_wB_counter` (`u900`) | `398-0-2` (**99.50%**, CI `[98.8,100.0]`, Max20 `1.41`, Conv `0.401`) | `392-0-8` (**98.00%**, CI `[96.5,99.2]`, Max20 `0.81`) | `1848-0-152` (**92.40%**, CI `[91.2,93.5]`) | **96.5%** | 57.5% | 83.5% | 95.0% | 98.0 / 98.5 / 100.0 / 99.5 / 99.0 / 96.5% |

*Comparison vs Stage-1 `track1_u300`:* Stage-1 `TFW` was `36.2%` and 10-Bot Macro was `70.67%`; Stage-2 `farm_s1_macro` (`TFW=92.5%`, `+56.3pp`) and `farm_wB_counter` (`TFW=96.5%`, `+60.3pp`) completely solved `TFW`.

### 4.4 M3 Offside vs V4 Suite (`400g` Paired-Seed Mirrored Each)

| V4 Opponent (Group) | `farm_s1_macro` (`u1200`) | `farm_s2_combat` (`u1000`) | `farm_wB_counter` (`u900`) |
| :--- | :---: | :---: | :---: |
| `v4_macro_v1` (3a Farmer) | `383-0-17` **95.75%** `[93.8,97.8]` (`+0.5pp`) | `339-2-59` 85.00% `[81.2,88.5]` (`-2.5pp`) | `352-0-48` 88.00% `[84.8,91.0]` (`+5.0pp`) |
| `v4_champ_v3` (3a Farmer) | `339-0-61` **84.75%** `[81.2,88.2]` (`-0.5pp`) | `184-18-198` 48.25% `[43.4,53.1]` (`+3.5pp`) | `199-1-200` 49.88% `[44.5,55.1]` (`+1.2pp`) |
| `baked_W` (3a Farmer) | `395-0-5` **98.75%** `[97.5,99.8]` (`+1.5pp`, Max20 `1.64`) | `370-0-30` 92.50% `[89.8,95.0]` (`-1.0pp`, Max20 `1.45`) | `391-0-9` 97.75% `[96.0,99.2]` (`+0.5pp`, Max20 `1.28`) |
| `c3_t128_fork25` (3b Rusher) | `347-0-53` **86.75%** `[83.5,90.0]` (`+0.5pp`) | `197-0-203` 49.25% `[44.8,54.0]` (`-6.5pp`) | `257-1-142` 64.38% `[59.6,69.0]` (`+1.8pp`) |
| `c3_post_e2_cross_t128` (3b) | `371-0-29` 92.75% `[90.0,95.2]` (`-2.5pp`) | `373-0-27` 93.25% `[90.8,95.5]` (`+4.5pp`) | `374-0-26` **93.50%** `[91.0,95.8]` (`-2.0pp`) |
| `s1_stage2_unlocked` (3b) | `382-0-18` **95.50%** `[93.5,97.2]` (`-1.0pp`) | `277-0-123` 69.25% `[64.8,73.8]` (`+1.5pp`) | `354-0-46` 88.50% `[85.2,91.5]` (`-5.0pp`) |
| `c3_t256_fork25` (3b) | `379-0-21` **94.75%** `[92.5,96.8]` (`-1.5pp`) | `301-0-99` 75.25% `[71.2,79.2]` (`-7.5pp`) | `345-1-54` 86.38% `[82.9,89.8]` (`-2.8pp`) |
| **3a / 3b Mean (Mean \|Skew\|)** | **93.08% / 92.44%** (`1.14pp`) | 75.25% / 71.75% (`3.86pp`) | 78.54% / 83.19% (`2.61pp`) |

### 4.5 M4 Per-Opponent 10-Member 0-Farm V5 Gauntlet (`400g` Mirrored Each, Exact `WR | Farmed` vs `WR | 0-Farm`)

#### `farm_s1_macro` (`ckpt_u1200.pt`)

| V5 Opponent | `W-D-L` | Overall WR% | Paired 95% CI | Skew | `WR \| Farmed` (`2-0+>=1`) | `WR \| 0-Farm` (`2-0+==0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | `368-0-32` | **92.00%** | `[89.5, 94.5]` | `-2.0pp` | **87.2%** (39g) | 92.5% (361g) | 98.2% | 0.10 | 12.7 |
| `exp_r17a_cross` | `100-0-300` | 25.00% | `[20.8, 29.2]` | `-4.0pp` | 16.9% (89g) | 27.3% (311g) | 94.2% | 0.22 | 16.8 |
| `r17_s4_jugg_macro` | `285-1-114` | **71.38%** | `[66.6, 76.1]` | `+1.2pp` | **54.8%** (31g) | 72.8% (369g) | 92.2% | 0.08 | 13.9 |
| `r17_s2_jugg_def` | `304-0-96` | **76.00%** | `[71.8, 80.0]` | `+3.0pp` | **65.7%** (35g) | 77.0% (365g) | 98.5% | 0.09 | 13.2 |
| `r17_s1_gen` | `91-0-309` | 22.75% | `[18.8, 27.0]` | `-5.5pp` | 21.1% (19g) | 22.8% (381g) | 96.0% | 0.05 | 16.0 |
| `r17_s3_tempo_jugg` | `316-0-84` | **79.00%** | `[75.0, 83.0]` | `+4.0pp` | **56.5%** (23g) | 80.4% (377g) | 94.2% | 0.06 | 12.8 |
| `exp_r16_self` | `127-0-273` | 31.75% | `[27.2, 36.3]` | `-3.5pp` | 100.0% (1g) | 31.6% (399g) | 95.0% | 0.00 | 13.4 |
| `r16_s6_counter_b` | `225-0-175` | **56.25%** | `[51.2, 61.2]` | `+5.5pp` | 45.5% (11g) | 56.6% (389g) | 91.0% | 0.03 | 12.5 |
| `r16_s1_gen` | `156-0-244` | 39.00% | `[34.2, 43.8]` | `+5.0pp` | 10.0% (20g) | 40.5% (380g) | 95.2% | 0.05 | 14.9 |
| `r14_s2_jugg` | `328-0-72` | **82.00%** | `[78.2, 85.5]` | `-6.0pp` | **72.7%** (22g) | 82.5% (378g) | 98.8% | 0.06 | 13.9 |
| **M4 Pooled / Mean** | `2300-1-1699` | **57.51%** | — | `max 6.00pp` | **44.83%** `130-0-160` (290g, 7.25%, Wilson `[39.2, 50.6]`) | **58.50%** `2170-1-1539` (3710g, 92.75%, Wilson `[56.9, 60.1]`) | 95.3% | 0.07 | 14.0 |

#### `farm_s2_combat` (`ckpt_u1000.pt`)

| V5 Opponent | `W-D-L` | Overall WR% | Paired 95% CI | Skew | `WR \| Farmed` (`2-0+>=1`) | `WR \| 0-Farm` (`2-0+==0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | `343-0-57` | **85.75%** | `[82.2, 89.0]` | `-0.5pp` | **78.0%** (191g) | 92.8% (209g) | 100.0% | 0.48 | 11.8 |
| `exp_r17a_cross` | `75-0-325` | 18.75% | `[15.0, 22.8]` | `-2.5pp` | **25.4%** (59g) *(+7.8pp)* | 17.6% (341g) | 100.0% | 0.15 | 17.7 |
| `r17_s4_jugg_macro` | `245-5-150` | **61.88%** | `[57.6, 66.4]` | `+8.8pp` | **54.7%** (225g) | 71.1% (175g) | 99.8% | 0.56 | 15.1 |
| `r17_s2_jugg_def` | `192-0-208` | 48.00% | `[43.0, 53.0]` | `-7.0pp` | 35.1% (228g) | 65.1% (172g) | 100.0% | 0.57 | 13.1 |
| `r17_s1_gen` | `71-1-328` | 17.88% | `[14.1, 21.6]` | `-0.2pp` | **21.6%** (153g) *(+6.0pp)* | 15.6% (247g) | 100.0% | 0.38 | 17.1 |
| `r17_s3_tempo_jugg` | `298-0-102` | **74.50%** | `[70.2, 78.8]` | `+8.0pp` | **59.0%** (117g) | 80.9% (283g) | 99.5% | 0.29 | 12.2 |
| `exp_r16_self` | `181-0-219` | 45.25% | `[40.2, 50.2]` | `+3.5pp` | 27.7% (94g) | 50.6% (306g) | 99.8% | 0.23 | 13.7 |
| `r16_s6_counter_b` | `241-0-159` | **60.25%** | `[55.5, 65.0]` | `+4.5pp` | 19.7% (66g) | 68.3% (334g) | 100.0% | 0.17 | 12.2 |
| `r16_s1_gen` | `109-1-290` | 27.38% | `[23.2, 31.5]` | `+0.8pp` | **36.4%** (132g) *(+13.5pp)* | 22.9% (268g) | 100.0% | 0.33 | 16.6 |
| `r14_s2_jugg` | `252-2-146` | **63.25%** | `[58.5, 67.9]` | `+7.5pp` | 46.2% (209g) | 81.9% (191g) | 99.8% | 0.52 | 13.2 |
| **M4 Pooled / Mean** | `2007-9-1984` | **50.29%** | — | `max 8.75pp` | **44.27%** `650-5-819` (1474g, **36.85%**, Wilson `[41.8, 46.8]`) | **53.80%** `1357-4-1165` (2526g, 63.15%, Wilson `[51.9, 55.7]`) | **99.9%** | **0.37** | 14.3 |

#### `farm_wB_counter` (`ckpt_u900.pt`)

| V5 Opponent | `W-D-L` | Overall WR% | Paired 95% CI | Skew | `WR \| Farmed` (`2-0+>=1`) | `WR \| 0-Farm` (`2-0+==0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | `345-1-54` | **86.38%** | `[82.8, 89.5]` | `-0.8pp` | 55.6% (9g) | 87.1% (391g) | 66.5% | 0.02 | 11.6 |
| `exp_r17a_cross` | `142-0-258` | **35.50%** | `[30.5, 40.8]` | `+6.0pp` | 17.5% (63g) | 38.9% (337g) | 9.0% | 0.16 | 16.7 |
| `r17_s4_jugg_macro` | `183-0-217` | 45.75% | `[41.0, 50.5]` | `+4.5pp` | 41.4% (29g) | 46.1% (371g) | 21.2% | 0.08 | 14.0 |
| `r17_s2_jugg_def` | `273-0-127` | **68.25%** | `[63.2, 73.0]` | `-1.5pp` | 41.2% (17g) | 69.5% (383g) | 45.8% | 0.04 | 12.5 |
| `r17_s1_gen` | `72-0-328` | 18.00% | `[14.2, 22.0]` | `-2.0pp` | 38.9% (18g) | 17.0% (382g) | 51.0% | 0.04 | 17.2 |
| `r17_s3_tempo_jugg` | `206-1-193` | **51.62%** | `[46.6, 56.6]` | `+1.2pp` | **57.1%** (56g) | 50.7% (344g) | 8.2% | 0.16 | 14.8 |
| `exp_r16_self` | `79-0-321` | 19.75% | `[16.2, 23.5]` | `-0.5pp` | 60.0% (5g) | 19.2% (395g) | 16.8% | 0.01 | 13.5 |
| `r16_s6_counter_b` | `106-1-293` | 26.62% | `[22.1, 31.1]` | `+0.8pp` | 66.7% (3g) | 26.3% (397g) | 9.8% | 0.01 | 12.9 |
| `r16_s1_gen` | `114-0-286` | 28.50% | `[24.0, 33.0]` | `+11.0pp` | 40.0% (15g) | 28.1% (385g) | 49.0% | 0.04 | 16.2 |
| `r14_s2_jugg` | `248-0-152` | **62.00%** | `[57.2, 66.8]` | `+2.0pp` | **79.0%** (38g) | 60.2% (362g) | 40.0% | 0.10 | 14.7 |
| **M4 Pooled / Mean** | `1768-3-2229` | 44.24% | — | `max 11.00pp` | **45.45%** `115-0-138` (253g, 6.33%, Wilson `[39.4, 51.6]`) | 44.16% `1653-3-2091` (3747g, 93.67%, Wilson `[42.6, 45.8]`) | 31.7% | 0.07 | 14.4 |

### 4.6 M5 Offside R16–R28 Mirror-Balanced Late-Game Forks (`200` snaps = `100` `base+twin` pairs, `400g` each)

| Model | `v5_randlock_anchor` (v5, primary) | `c3_t256_fork25` (v4, primary) | `r16_s6_counter_b` (v5, ref) | Mean `\|Skew\|` |
| :--- | :---: | :---: | :---: | ---: |
| `farm_s1_macro` (`u1200`) | `192-1-207` **48.12%** `[43.2,53.1]` (`+1.2pp`) \| SMFC `5.89`, GZ `0.01`, NetBRF `0.018`, AvgR `26.5` | `333-1-66` **83.38%** `[79.6,86.9]` (`+1.2pp`) \| SMFC `4.14`, GZ `0.01`, NetBRF `0.018`, AvgR `24.9` | `125-1-274` 31.37% `[27.0,35.9]` (`-3.2pp`) \| SMFC `5.21`, GZ `0.01`, NetBRF `0.020`, AvgR `26.5` | `1.92pp` |
| `farm_s2_combat` (`u1000`) | `301-2-97` **75.50%** `[71.1,79.8]` (`+0.0pp`) \| SMFC **`13.66`**, GZ `0.01`, NetBRF `0.020`, AvgR `28.5` | `351-0-49` **87.75%** `[84.0,91.0]` (`-2.5pp`) \| SMFC `5.77`, GZ `0.01`, NetBRF `0.018`, AvgR `25.6` | `230-0-170` **57.50%** `[52.2,62.8]` (`+4.0pp`) \| SMFC **`17.57`**, GZ `0.01`, NetBRF `0.022`, AvgR `30.1` | `2.17pp` |
| `farm_wB_counter` (`u900`) | `185-0-215` 46.25% `[41.0,51.5]` (`+0.5pp`) \| SMFC `3.23`, GZ `0.03`, NetBRF `0.005`, AvgR `25.4` | `279-0-121` **69.75%** `[65.8,73.5]` (`+4.5pp`) \| SMFC `2.71`, GZ `0.01`, NetBRF `0.007`, AvgR `24.1` | `137-0-263` 34.25% `[29.8,38.8]` (`-1.5pp`) \| SMFC `2.34`, GZ `0.01`, NetBRF `0.005`, AvgR `25.7` | `2.17pp` |

---

## 5. Exact Offside LP (`10×10 -> 12×12 -> 14×14 -> 15×15`) & M6 Fresh-`85.2M` Exploitability

### 5.1 Stage-2 Farming Head-to-Head & M6 Exploiters (`400g` Paired-Seed Mirrored Each)

| Matchup (`A vs B`) | `W-D-L` (A) | A WR% | Paired 95% CI | `seat_skew_pp` | AvgR |
| :--- | :---: | ---: | :---: | ---: | ---: |
| `farm_s1_macro` vs `farm_s2_combat` | `318-5-77` | **80.12%** | `[76.4, 83.9]` | `+0.75pp` | 18.79 |
| `farm_wB_counter` vs `farm_s1_macro` | `243-1-156` | **60.88%** | `[55.8, 65.9]` | `-4.25pp` | 18.77 |
| `farm_wB_counter` vs `farm_s2_combat` | `332-1-67` | **83.12%** | `[79.5, 86.5]` | `+0.75pp` | 18.88 |
| `exp_farm2_self` vs `farm_s1_macro` | `396-0-4` | **99.00%** | `[98.0, 99.8]` | `+0.00pp` | 12.64 |
| `exp_farm2_self` vs `farm_s2_combat` | `311-0-89` | **77.75%** | `[73.5, 81.8]` | `-9.50pp` | 17.93 |
| `exp_farm2_self` vs `farm_wB_counter` | `169-0-231` | **42.25%** | `[37.5, 47.0]` | `-4.50pp` | 18.76 |
| `exp_farm2_cross` vs `farm_s1_macro` | `400-0-0` | **100.00%** | `[100.0, 100.0]` | `+0.00pp` | 12.58 |
| `exp_farm2_cross` vs `farm_s2_combat` | `399-0-1` | **99.75%** | `[99.2, 100.0]` | `-0.50pp` | 12.99 |
| `exp_farm2_cross` vs `farm_wB_counter` | `400-0-0` | **100.00%** | `[100.0, 100.0]` | `+0.00pp` | 13.09 |
| `exp_farm2_cross` vs `exp_farm2_self` | `400-0-0` | **100.00%** | `[100.0, 100.0]` | `+0.00pp` | 13.05 |

### 5.2 M6 Fresh `85.2M` (`650u @ T=256, N=512`) Dual-Basin Exploitability Verdict

Both M6 exploiters ran unrestricted (`--mode 0 --shaping 0.0 --kl-anchor-coef 0.0 --pfsp-mode nash --pfsp-k-sim 2 --league-frac 1.0 --no-dual-selfplay`) targeting ONLY the symmetric Nash over `{farm_s1_macro, farm_s2_combat}` (`farm_s1_macro=100%, farm_s2_combat=0%`), and both passed all R7 hygiene checks (`healthy=True`, `u100=50.7%/91.6%`, `upd_to_90%=270/100`, `final_avgR=12.5/12.7`):

- **vs Wave-A Farming Nash (`{farm_s1_macro, farm_s2_combat}`):**
  - `exp_farm2_self` (init = `farm_s1_macro`): **`99.00%`** paired-seed CI `[98.0, 99.8]%` (`FAIL` gate `<=75%` / stretch `<=65%`).
  - `exp_farm2_cross` (init = `exp_r17a_cross`): **`100.00%`** paired-seed CI `[100.0, 100.0]%` (`FAIL`).
- **vs 3-Farming-Main Nash (`{farm_s1_macro, farm_s2_combat, farm_wB_counter}` -> `farm_wB_counter=100%`):**
  - `exp_farm2_self`: **`42.25%`** paired-seed CI `[37.5, 47.0]%` (**PASSES both gate & stretch!** Flipped by `-56.75pp`!).
  - `exp_farm2_cross`: **`100.00%`** paired-seed CI `[100.0, 100.0]%` (`FAIL` — under-sampled at `2.0%` in Wave-B).
- **Crucial Cross-Ecosystem Asymmetry:** Both M6 exploiters are narrow R12–R13 anti-farm specialists that get **crushed by the 0-farm R17 Gauntlet** (`r17_s4_jugg_macro` beats `exp_farm2_self` `87.62%` & `exp_farm2_cross` `96.25%`; `exp_r16_self` beats them `99.50%` & `98.75%`; `r17_s3_tempo_jugg` beats them `93.00%` & `96.25%`; `r14_s2_jugg` beats them `92.00%` & `97.00%`).

### 5.3 Unconstrained Offside Exact LP Progression (`solve_restricted_minimax_deploy` over all `role=="main"` defenders)

| Matrix | Defenders (`role=="main"`) | Minimax Attacker WR | Worst Attacker(s) | `eff_support` | Exact Unconstrained `deploy_minimax` Weights |
| :--- | :---: | ---: | :--- | ---: | :--- |
| **10×10** (0-Farm R17 Gauntlet only) | 7 mains | **77.00%** | `exp_r17a_self` (77.00%) | 1.00 | `r17_s4_jugg_macro = 100.00%` |
| **12×12** (+ Wave-A `farm_s1`, `farm_s2`) | 9 mains | **69.54%** (`-7.46pp`) | `exp_r17a_cross` (69.54%) | 1.24 | `r17_s4_jugg_macro = 89.18%`, **`farm_s1_macro = 10.82%`** |
| **14×14** (+ M6 `exp_farm2_self`, `cross`) | 9 mains | **69.54%** (`±0.00pp`) | `exp_r17a_cross` (69.54%) | 1.24 | `r17_s4_jugg_macro = 89.18%`, **`farm_s1_macro = 10.82%`** |
| **15×15** (+ Wave-B `farm_wB_counter`) | 10 mains | **66.04%** (`-10.96pp`) | `exp_r17a_cross` & `exp_farm2_cross` (tie `66.04%`) | **1.84** | **`farm_wB_counter = 64.72%`**, `r17_s4_jugg_macro = 35.28%` |

*15×15 Portfolio Worst-Case Profile:* Against the `64.72% farm_wB_counter + 35.28% r17_s4_jugg_macro` portfolio, every single R17 0-farm policy and M6 exploiter is held to `<= 66.04%` (`exp_r17a_self = 35.98%`, `r17_s2_jugg_def = 34.57%`, `r17_s3_tempo_jugg = 37.49%`, `r14_s2_jugg = 33.68%`, `exp_farm2_self = 31.71%`, `r16_s6_counter_b = 47.67%`, `r16_s1_gen = 51.04%`, `r17_s4_jugg_macro = 52.75%`, `exp_r16_self = 53.57%`, `r17_s1_gen = 56.95%`, `exp_r17a_cross = 66.04%`, `exp_farm2_cross = 66.04%`).

---

## 6. Root-Cause Diagnostics & Recommendations for Stage 3

Stage 2 proves that **V5 `oracle_ptr` (`D_map=48`) has zero representation bottleneck for Offside combat (`57.5%` M4 mean, `66.04%` 15×15 LP) or R16–R28 late-game macro (`75.5%/87.8%/57.5%` M5 sweep)**. The remaining blockers to a true `20/20` Tier-1 Offside Farming policy are cleanly isolated to three structural factors:

1. **Why Deep Farming (`Max 2-0+ >= 1.8`, `Peak 3-0+ >= 0.8`) Collapsed vs M4 0-Farm Rushers:**
   - The 10-member M4 pool (`league_frac=0.80–0.82`) finishes matches at `AvgR = 12.5–14.5` via nonstop R8–R13 sends. A 2-0 Plantation costs `$1,800` and needs ~4 rounds to break even; if the DAgger seed (`v5_farm_seed_v2.pt`, `6%` M4 WR) cannot survive R8–R13 while holding 2-0s, PPO takes the shortest gradient path: place a single 0-0/1-0 farm (or skip farms in Wave B), sell it at R12–R13 (`Sell->Def = 68.7%–77.5%`), and counter-rush for a fast win.
   - **Stage-3 Fix:** (a) **Two-Stage Farm-First Curriculum with Stronger R1–R15 Defense Teacher / Longer-Horizon Opponents:** First train against a macro-heavy league (`DfaRef`, `R13Punisher`, `v4_macro_v1`, `v4_champ_v3`, `farm_s2_combat`, and self-play) using **round-gated `--kl-anchor-max-round 12`** or an upgraded `DfaRef` teacher that reaches `>= 50%` vs `R13Punisher` *while holding 2× `2-0` Plantations*, so the policy masters R13 Juggernaut/Triple-Dart defense *before* facing `82%` 0-farm R8–R13 rushers; (b) **Evaluate whether `farm_s2_combat` @ U400** (`81.3%` M4 Farmed Rate, `54.2%` `WR | Farmed`, `1.06 Max 2-0+/g`, `51.0%` M5) can serve as a *verified combat-capable farming anchor* (`--kl-anchor-ckpt`) with `--kl-anchor-max-round 15` instead of anchoring back to `v5_farm_seed_v2.pt` (`6%` M4 WR).
2. **Why Ground Zero (`GZ/g = 0.00–0.01`) Never Emerged:**
   - Even in fork-aware DAgger v2, `v5_farm_seed_v2.pt` only fired `0.02 GZ/g`, while `farm_s2_combat` learned to defend R22–R30 ZOMGs purely via massive SMFC spam (`13.66–17.57 SMFC/g`, `75.5%` M5 WR!). Under `T=256`, saving `$16,750` for a 0-4 Ace + timing the GZ active + sell/rebuy micro is much harder credit assignment than incremental Dart/SMFC placement.
   - **Stage-3 Fix:** Include dedicated R20–R28 ZOMG/BFB micro forks where SMFC alone cannot clear densely stacked ZOMGs/fast-cooldown BFBs without GZ, and oversample `Ability(Ace)` / `UpgradeP2(Ace)` transitions in DAgger v3 (`--teacher-mode dfa_ref` with higher fork probability `0.40` or class-weighted CE on `Ability` / `UpgradeP2(Ace)`).
3. **Why Wave-B Failed to Close `exp_farm2_cross` (`400-0-0`):**
   - Because `exp_farm2_cross` was omitted from `WAVE_B_EXPLICIT_FLOORS` and loses heavily to the 0-farm Gauntlet (`q* = 0%`), it only received `2.0%` (`min_floor`) sampling weight in `wave_b_train_meta.json`!
   - **Stage-3 Fix:** Always enforce explicit floor mass (`>= 0.15` each) on **fresh M6 exploiters targeting the farming mains** (`exp_farm2_self`, `exp_farm2_cross`) inside Wave-B `train_meta`, independent of their score against 0-farm policies, AND cap `exp_r17a_cross` so Wave-B doesn't abandon `EarlyFarm%` (`97.9% -> 61.2%`)!

---

## 7. Artifact Index

- **Orchestrator:** [`scripts/run_offside_farm_stage2.py`](../scripts/run_offside_farm_stage2.py)
- **Checkpoints:**
  - [`checkpoints_offside_farm_s2/v5_farm_seed_v2.pt`](../checkpoints_offside_farm_s2/v5_farm_seed_v2.pt)
  - [`checkpoints_offside_farm_s2/farm_s1_macro/ckpt_u1200.pt`](../checkpoints_offside_farm_s2/farm_s1_macro/ckpt_u1200.pt) (and `ckpt_u700.pt`)
  - [`checkpoints_offside_farm_s2/farm_s2_combat/ckpt_u1000.pt`](../checkpoints_offside_farm_s2/farm_s2_combat/ckpt_u1000.pt) (and `ckpt_u400.pt`, `ckpt_u550.pt`)
  - [`checkpoints_offside_farm_s2/farm_wB_counter/ckpt_u900.pt`](../checkpoints_offside_farm_s2/farm_wB_counter/ckpt_u900.pt)
  - [`checkpoints_offside_farm_s2/exp_farm2_self/latest.pt`](../checkpoints_offside_farm_s2/exp_farm2_self/latest.pt) & [`checkpoints_offside_farm_s2/exp_farm2_cross/latest.pt`](../checkpoints_offside_farm_s2/exp_farm2_cross/latest.pt)
- **Logs, Audits, & Exact LP JSONs (`logs/offside_farm_s2/`):**
  - Seed audits: `seed_v2_seed.{json,md}`, `seed_v2_fast.{json,md}`
  - Full M1–M5 audits: `farm_s1_macro_u1200_full.{json,md}`, `farm_s1_macro_u0700_full.{json,md}`, `farm_s2_combat_u1000_full.{json,md}`, `farm_wB_counter_u0900_full.{json,md}`
  - Exact LPs & train metas: `stage2a_train_meta.json`, `m6_target_nash.json`, `wave_b_train_meta.json`, `payoff_12x12_lp.json`, `payoff_14x14_lp.json`, `payoff_15x15_lp.json`, `payoff_cache.json`
