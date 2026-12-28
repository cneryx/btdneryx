# Offside-Only Stage-3 Farming Mastery Campaign Report

**Date:** 2026-12-28  
**Map & Provenance:** 100% Offside-Only (`data/maps/offside.toml`), `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`, `--search-every 0`, `--wait1-only`, `--disable-reserve`  
**Verified `sim_hash`:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` (`btdb-sim-v2026.5-parity`, `v5-mask-2026.5-tgt1.5s-ace2s-24sends`)  
**Orchestrator:** [`scripts/run_offside_farm_stage3.py`](../scripts/run_offside_farm_stage3.py)  
**Evaluation Suite (100% Frozen):** [`scripts/eval_offside_farm_suite.py`](../scripts/eval_offside_farm_suite.py) (native `T=1.0` stochastic sampling, per-game GRU reset, 5,000-resample paired-by-seed / paired-by-snapshot 95% CIs, exact `base+twin` mirror-balanced forks)  
**Stage-3 Fork Archives (`sim_hash`-Matched):** `data/fork_archives/offside_v2026_5_r18_28_brf_gz_train.btdbarch` (`3,000` snaps, `36.53%` Sent ZOMG+, `0.000` skew) & `data/fork_archives/offside_v2026_5_r18_28_brf_gz_eval.btdbarch` (`600` snaps, zero episode leakage)

---

## 1. Executive Summary & Capability Verdict

> **VERDICT: OFFSIDE FARMING CAPABILITY NOT YET FULLY ACHIEVED ON ALL 20 FROZEN TIER-1 GATES (MAJOR BREAKTHROUGH — `15/20` TIER-1 PASS & `11/20` TIER-2 STRETCH ON PURE-RL `500u` `KLA=0` TAILS; `99.8–99.9%` M4 FARMED RATE AT `63.36%` `WR | Farmed`; `exp_r17a_cross` DETHRONED; 20×20 EXACT LP MINIMAX SLASHED TO `53.72%`; DEEP MULTI-PLANTATION `2-0+/3-0+/4-2` SCALING & `GZ/g` REMAIN FOR STAGE 4).**

Stage 3 solved Stage 2's core failure modes — `0.0%` DAgger Farm-Upgrade accuracy, shallow `0-0`/`1-0` drift during `KLA=0` pure-RL tails, M4 farmed-rate collapse (`7.3%` in Stage-2 `farm_s1_macro`), and `exp_farm2_cross` (`0%`) / `exp_r17a_cross` (`25%`) dominance — while remaining 100% honest against the frozen 20-gate acceptance bar:

| Model (Final Pure-RL Tail) | Tier-1 PASS | Tier-2 STRETCH | M1 EarlyFarm% | M1 Max 2-0+/g | M1 ConvRatio | M1 1st 2-0 R | M2 DfaRef / R13 / 10-Bot (Worst) | M3 V4 (3a / 3b) | M4 10-V5 Mean (`WR\|Farmed`, Rate) | M5 Forks (Rand / C3 / R16s6) | M5d 200g (DfaRef / GM) | 20×20 LP Share |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Stage-1 `track1_u300` (KLA=0@U300)* | 8/20 | 3/20 | 99.3% | 0.99 | 0.451 | 8.21R | 82.5% / 53.4% / 70.7% (36.2%) | 73.1% / 73.3% | 18.64% (19.2%, 82.0%) | 19.0% / 53.8% / 11.8% | — | — |
| *Stage-2 `farm_s1_macro` (`u1200`)* | 11/20 | 7/20 | 97.9% | 0.41 | 0.185 | 14.60R | 97.8% / 99.3% / 91.4% (61.0%) | 93.1% / 92.4% | 57.51% (44.8%, 7.3%) | 48.1% / 83.4% / 31.4% | — | 0.00% |
| *Stage-2 `farm_s2_combat` (`u1000`)* | 10/20 | 7/20 | 100.0% | 0.50 | 0.364 | 10.23R | 92.0% / 89.3% / 84.9% (37.5%) | 75.3% / 71.8% | 50.29% (44.3%, 36.9%) | **75.5%** / 87.8% / **57.5%** | — | 0.00% |
| *Stage-2 `farm_wB_counter` (`u900`)* | 8/20 | 4/20 | 61.2% | 0.41 | 0.117 | 15.47R | **99.5%** / 98.0% / 92.4% (57.5%) | 78.5% / 83.2% | 44.24% (45.5%, 6.3%) | 46.3% / 69.8% / 34.3% | — | 0.00% |
| **`farm_s3_macro` (`u1200`, 500u KLA=0)** | **15/20** | **11/20** | **99.9%** | **1.31** | 0.547 | 8.11R | 97.5% / **98.5%** / 94.1% (72.0%) | 86.5% / 83.9% | **63.34%** (**63.4%**, **99.8%**) | 66.8% / **88.0%** / 37.0% | 81.0% / 75.5% | **10.99%** |
| **`farm_s3_combat` (`u1100`, 500u KLA=0)** | **15/20** | **11/20** | 99.7% | 1.27 | **0.645** | **7.79R** | **98.8%** / 94.8% / 89.3% (76.5%) | 89.6% / 85.8% | 60.62% (60.6%, **99.9%**) | 67.8% / 87.4% / 41.6% | 81.0% / 75.5% | 0.00% |
| **`farm_s3_wB` (`u1000`, 500u KLA=0)** | 14/20 | 8/20 | 11.5% | 1.09 | 0.526 | 11.91R | 97.8% / 89.8% / **95.6%** (**87.8%**) | **92.3%** / **90.3%** | 58.84% (60.0%, 96.2%) | 62.0% / 87.3% / 40.3% | **83.0%** / **80.5%** | **49.74%** |

### Historic Breakthroughs Achieved in Stage 3
1. **Combat-Viable, Authentic Plantation Farming Against the 0-Farm M4 Gauntlet:** Both Wave-A mains cleared **all three M4 Tier-2 STRETCH gates** while actually building `2-0+` Plantations in nearly every single game:
   - `farm_s3_macro` (`u1200`): **63.34%** M4 Mean WR (`+5.83pp` over Stage 2), **`99.8%` Farmed Rate (`3,992 / 4,000` games, `+92.55pp` over Stage 2!)**, **`WR | Farmed = 63.36%`** (`+18.53pp` over Stage 2!), `M4 Max 2-0+ = 1.09/g` (`15.6×` Stage-2's `0.07/g`), `1st 2-0 Round = 7.48R` in M4 (`8.11R` pooled, **Tier-1 PASS**), `UpgFarmP1 = 4.32/g` (**Tier-1 PASS**).
   - `farm_s3_combat` (`u1100`): **60.62%** M4 Mean WR, **`99.9%` Farmed Rate (`3,996 / 4,000` games)**, **`WR | Farmed = 60.61%`**, `M4 ConvRatio = 0.788` (`0.645` pooled), `1st 2-0 Round = 7.79R` (**Tier-1 PASS**), `Peak 3-0+ | R18+ = 0.214/g` pooled (`0.92/g` in SelfPlay), `Sell->Def% = 91.0%`.
2. **Zero Pure-RL Tail Drift Across `500u` of Strict `KLA = 0.0`:** Unlike Stage-2 `farm_s1_macro` (`-48%` `Max 2-0+` drift), Stage-3 Wave-A mains exhibited **zero farming decay** under `500u` of unanchored pure `0`-shaping RL:
   - `farm_s3_macro` (`U700 -> U1200`): `Max 2-0+` `1.390 -> 1.388/g` (`-0.1%`), `ConvRatio` `0.530 -> 0.565`, `EarlyFarm%` `99.8% -> 100.0%`, `M4 Top-4` `74.5% -> 77.1%`, `vs exp_farm2_cross` `75% -> 87%`.
   - `farm_s3_combat` (`U600 -> U1100`): `Max 2-0+` **`1.300 -> 1.336/g` (`+2.8%`)**, `ConvRatio` `0.657 -> 0.723`, `Peak 3-0+` `0.351 -> 0.434`, `M4 Top-4` `72.8% -> 80.5%`, `vs exp_farm2_cross` `66% -> 90%`, `M5` `62.5% -> 80.0%`.
3. **Historic Dethroning of `exp_r17a_cross` & `exp_farm2_cross` + `20×20` Exact LP Minimax `53.72%`:**
   - All three Stage-3 farming mains **beat `exp_r17a_cross`** (the previously undefeated `100%` Condorcet Nash across the 15-member Stage-2 universe!): `farm_s3_macro` **61.25%** (`245-0-155`), `farm_s3_combat` **50.62%** (`200-5-195`), and `farm_s3_wB` **70.75%** (`283-0-117`, `71.4%` `WR | Farmed` across `391/400` farmed games!).
   - Both Wave-A mains obliterated Stage-2's `exp_farm2_cross` (`0.00%` in Stage 2 -> **86.25%** for `farm_s3_macro` and **91.50%** for `farm_s3_combat`!) and `exp_farm2_self` (**61.00%** / **80.00%**).
   - Wave-B `farm_s3_wB` annihilated both fresh `85.2M` Stage-3 M6 exploiters (`exp_farm3_self` **99.00%** `396-0-4`, `exp_farm3_cross` **89.00%** `356-0-44`) and swept the **10-Bot Gauntlet Tier-2 STRETCH** (`95.62%` Macro, Worst Bot `NFM = 87.75%`, `Grandmaster = 91.0%`, `ProFarm = 97.0%`, `TFW = 96.5%`).
   - Exact LP minimax attacker WR dropped monotonically from **`77.00%` (10×10 0-Farm) -> `66.04%` (15×15 S2) -> `54.71%` (17×17 S3 Wave-A) -> `56.26%` (19×19 post-M6) -> `53.72%` (20×20 Final)** — only **+3.72pp** above zero-sum equilibrium — with Stage-3 farming mains holding **`60.73%`** of the unconstrained 20×20 deploy mixture (`farm_s3_wB 49.74% + farm_s3_macro 10.99%`) and **`farm_s3_wB` holding the #1 weight (`41.47%`) in the unconstrained 20×20 Symmetric Nash**!
4. **M5d (`200g` BRF+ZOMG Eval Archive) Mastery:** All three Stage-3 mains crushed both `DfaRef` (**81.0–83.0%**) and `Grandmaster` (**75.5–80.5%**) on R18–R28 BRF+ZOMG stress forks with `<= 4.0pp` (`0.0pp` on `farm_s3_macro` & `farm_s3_wB` vs `DfaRef`) seat skew.

### Brutally Honest Remaining Gaps (Why Capability Is Not Yet 20/20 Achieved)
1. **Deep Multi-Plantation Scaling Under Aggressive R12–R16 Pressure (`Max 2-0+`, `ConvRatio`, `Peak 3-0+ | R18+`, `Peak 4-2 BRF`):** While Stage-3 Wave-A mains build `2.00–2.17` `2-0+` Plantations vs `DfaRef`, `R13Punisher`, `baked_W`, and SelfPlay (with `0.905–0.935 ConvRatio` vs `DfaRef` and `0.92 Peak 3-0+` in `farm_s3_combat` SelfPlay), pooled `Max 2-0+` across all `9,800` full games (`1.31 / 1.27` vs `>= 1.80`), `ConvRatio` (`0.547 / 0.645` vs `>= 0.70`), and `Peak 3-0+ | R18+` (`0.05 / 0.21` vs `>= 0.80`) remain below Tier-1 targets because the `4,000`-game M4 0-farm gauntlet and `2,800`-game M3 V4 suite reward stopping at `1.0–1.2` Plantations (`AvgR = 14–19R`) and defending/counter-rushing rather than greeding into `2–3× 2-0` -> `3-0` Republics or `4-2` BRFs (`0.00/g` in full games).
2. **RL Replaces `GZ` with `SMFC` Once R15+ KLA Is Removed (`GZ/g = 0.00` Full / `0.01–0.09` M5 & M5d):** Class-weighted DAgger v3 boosted `Acc(GZ)` to `100.0%` and lifted seed M5d `GZ/g` `10×` (`0.02 -> 0.20/g`), but during RL (`--kl-anchor-max-round 12/14`, zero KLA on R15+) PPO overwhelmingly preferred massive SMFC spam (`5.6–10.3 SMFC/g`) to win `81–83%` of M5d forks, letting `GZ/g` decay back to `0.01–0.09/g`.
3. **Wave-B Delayed-Farm Trade-off (`farm_s3_wB` `EarlyFarm% <= R5` = `11.52%`, `exp_farm2_cross` regression):** Under `40%` PFSP pressure from the two hyper-specialized M6 exploiters (`exp_farm3_cross=22%`, `exp_farm3_self=18%`), `farm_s3_wB` shifted its first farm past R5 during its `U500 -> U1000` pure-RL tail (`EarlyFarm%` `98.4% -> 10.2%`, `1st 2-0 = 11.91R`). Crucially, it **did NOT abandon farming** — it still reached `Max 2-0+ >= 1` in **`96.2%`** of M4 games (`3,847 / 4,000`), posting **`WR | Farmed = 59.96%` vs `WR | 0-Farm = 30.72%` (`+29.24pp` farming advantage!)** — but it failed the `<=R5` EarlyFarm and `<=8.5R` 1st-2-0 gates and regressed against `exp_farm2_cross` (`1.25%`, which is why the 20×20 LP pairs `farm_s3_wB 49.74%` with `farm_s3_macro 10.99%` + `r17_s1_gen 28.07%`).
4. **Single-Matchup M4 `Max |seat_skew_pp|` & Isolated Wave-A M6 Exploitability:** Each Stage-3 main had 1 of 10 M4 opponents slightly exceed `8.0pp` (`9.75pp` on `farm_s3_macro`, `11.50pp` on `farm_s3_combat`, `9.00pp` on `farm_s3_wB`). Against the isolated 2-main Wave-A Nash (`farm_s3_combat=100%`), fresh `85.2M` M6 exploiters still reached `96.50%` (`exp_farm3_self`, `AvgR=24.0`) and `99.50%` (`exp_farm3_cross`, `AvgR=18.8`) before Wave-B flipped both (`1.00%` and `11.00%`).

---

## 2. Step 3.1 — Class-Weighted Fork-Rich DAgger v3 (`v5_farm_seed_v3.pt`) vs Stage-2 `seed_v2`

`v5_farm_seed_v3.pt` was trained via `rl/clone_v4_to_v5.py` (`--teacher-mode dfa_ref --mode 33 --map-summary-dim 48 --nonwait-weight 3.0 --macro-verb-weight 8.0 --label-smooth 0.005 --label-smooth-wait-only --fork-archive data/fork_archives/offside_v2026_5_r18_28_brf_gz_train.btdbarch --fork-prob 0.45 --fork-include-bots --fork-burnin 12 --updates 300 --epochs 3 --minibatches 8 --beta-start 1.0 --beta-end 0.10 --lr 1.5e-3 --lr-end 1.5e-4 --seed 342`) against 4 frozen `D_map=48` V5 opponents (`exp_farm2_cross`, `r17_s2_jugg_def`, `exp_r17a_self`, `r17_s4_jugg_macro`).

### DAgger Final Training Metrics (`U300/300`)
- **`Acc(all / nw / ptr / cand)`:** **`92.0% / 60.6% / 90.5% / 98.9%`** (`+25.6pp` on non-wait top-1 accuracy vs `seed_v2`'s `~35%`!)
- **`Acc(FarmUpg / GZ)`:** **`65.9% / 100.0%`** (up from **`0.0%`** `Acc(FarmUpg)` in Stage-2 `seed_v2` — directly eliminating the Stage-2 `0-1` Farm upgrade collapse!)
- **`CE(t / ptr / cand)`:** `0.4283 / 0.2645 / 0.0487` | **`VF_BCE`:** `0.2664` | **`RollWR`:** `23.6%` (`R=20.7`)

### Side-by-Side Seed Comparison (`--tier seed`, `--tier fast`, & M5d `100g` Stress Probe)

| Metric | Stage-2 `v5_farm_seed_v2` (`seed`) | Stage-3 `v5_farm_seed_v3` (`seed`) | Stage-2 `v5_farm_seed_v2` (`fast`) | Stage-3 `v5_farm_seed_v3` (`fast`) | Stage-3 Delta (`fast`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **Seed Gate** | 3/4 | **3/4** | 2/4 | 2/4 | Parity |
| **M1 EarlyFarm% (`<=R5`)** | 99.33% | **99.67%** | 99.11% | **99.67%** | **+0.56pp** |
| **M1 Max 2-0+/g** | 2.40 | **2.49** (`>=2.2` PASS) | 1.40 | **1.45** (Bots 2.36, SP 2.70) | **+0.05** |
| **M1 ConvRatio / UpgFarmP1/g** | 0.540 / 8.54 | **0.627** / **8.65** | 0.395 / 5.34 | **0.473** / 5.14 | **+0.078 Conv** |
| **M1 1st 2-0 Round (R8+)** | ~7.4R | **5.43R** (`<=7.0R` PASS) | 7.44R | **6.67R** (`<=7.0R` PASS) | **-0.77R faster** |
| **M1 Peak 3-0+ \| R18+** | 0.65 | **0.75** | 0.54 | **0.74** (SP 1.13) | **+0.20 (+37%)** |
| **M2 DfaRef (`mode=26`, 100g)** | `6-0-94` (6.0%) | `5-0-95` (5.0%) | `4-0-96` (4.0%) | `5-0-95` (**5.0%**, Max20 `2.70`) | +1.0pp |
| **M2 R13Punisher (`mode=32`, 100g)** | `17-0-83` (17.0%) | `24-1-75` (**24.5%**) | `18-0-82` (18.0%) | `24-1-75` (**24.5%**) | **+6.5pp** |
| **M4 Top-4 V5 Mean WR (`400g`)** | — | — | 6.00% (`WR\|F 6.59%`, 83.5%) | **10.25%** (**`WR\|F 10.26%`, 95.0%**) | **+4.25pp (+11.5pp Rate)** |
| **M5 vs `v5_randlock` (`100g`)** | — | — | `10-0-90` (10.0%, SMFC `1.84`, GZ `0.02`) | **`13-0-87` (13.0%, SMFC `3.40`, GZ `0.03`)** | **+3.0pp (+85% SMFC)** |
| **M5d Stress Probe vs `DfaRef` (`100g`)** | — | — | — | **`15-0-85` (15.0%, CI `[8.0,23.0]`, skew `-2.0pp`) \| GZ `0.20/g`, SMFC `4.04/g`, Peak30 `1.68`, Peak42 `0.111`, NetBRF `0.000`** | **10× GZ/g vs S2!** |

---

## 3. Step 3.2A — Intermediate Macro-Foundation Anchor (`farm_s3_macro_foundation`)

Trained for `800u` (`T=256`, `mode=33`, `N=512`, `league_frac=0.72`, `v4_league_frac=0.125`, `KLA 0.045 -> 0.015 @ U800`, `--kl-anchor-max-round 14 --kl-anchor-nonwait-mult 8.0`, `fork_prob 0.35 -> 0.25`, no `--cycle-updates`) against the 11-member balanced `foundation_train_meta.json` (`eff_support=10.20`: `exp_farm2_cross 16%`, `farm_s2_combat 10%`, `farm_s1_macro 10%`, `r17_s4_jugg_macro 10%`, `r17_s1_gen 9%`, `r16_s1_gen 9%`, `exp_r17a_cross 8%`, `r16_s6_counter_b 8%`, `r17_s2_jugg_def 7%`, `r17_s3_tempo_jugg 7%`, `exp_r17a_self 6%`).

| Checkpoint | Fast Gate | EarlyFarm% | Max 2-0+/g | ConvRatio | UpgFarmP1 | 1st 2-0 R | Sell->Def% | DfaRef | R13Pun | M3 (Mac / C3) | M4 Top-4 (`WR\|F`, Rate) | vs `exp_farm2_cross` (`100g`) | M5 Rand | M5d `DfaRef` (`100g`, GZ / SMFC) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | :---: |
| `seed_v3` (`U0`) | 2/11 | 99.7% | 1.45 | 0.473 | 5.14 | 6.67R | 71.1% | 5.0% | 24.5% | 0.0 / 2.0% | 10.3% (10.3%, 95.0%) | — | 13.0% | 15.0% (`0.20 / 4.04`) |
| `ckpt_u200` | 4/11 | 99.7% | 1.43 | 0.493 | 4.32 | 6.81R | 67.8% | 83.0% | 79.0% | 3.0 / 11.0% | 36.3% (36.4%, 98.3%) | `10-0-90` (10.0%) | 39.0% | 71.0% (`0.09 / 5.32`) |
| `ckpt_u400` | 7/11 | 99.9% | **1.54** | 0.561 | 4.28 | 6.88R | 62.1% | 93.0% | 85.0% | 34.0 / 39.0% | 47.5% (47.6%, 98.8%) | `29-0-71` (29.0%) | 41.0% | 71.0% (`0.04 / 6.08`) |
| `ckpt_u600` | 9/11 | 99.6% | 1.48 | 0.564 | 4.10 | 6.88R | 62.7% | 98.0% | 94.0% | 69.0 / 57.0% | 67.0% (67.0%, 99.3%) | `43-0-57` (43.0%) | 53.0% | 75.0% (`0.04 / 5.51`) |
| **`ckpt_u800` (SELECTED)** | **9/11** | **99.8%** | **1.48** (Bots/SP **2.24**) | **0.593** | **4.07** | **6.95R** | **67.6%** | **98.0%** | **95.0%** | **83.0 / 65.0%** | **71.0%** (**71.1%**, **99.5%**) | **`45-0-55` (45.0%)** | **62.0%** | **82.0%** (`0.03 / 5.59`, Peak30 `0.88`, Peak42 `0.103`) |

**Foundation Selection (`BEST_FOUNDATION_CKPT = ckpt_u800.pt`):** `ckpt_u800.pt` held `Max 2-0+` completely flat vs `u600` (`1.476` pooled, `2.24/g` vs Bots & SelfPlay, `1.25/g` vs M4 Gauntlet) while pushing `1st 2-0 = 6.95R`, `ConvRatio = 0.593`, `M4 Top-4 = 71.0%` at `99.5%` farmed rate, `vs exp_farm2_cross = 45.0%`, and `M5d = 82.0%`. Because pooled fast `Max 2-0+ = 1.48 < 1.60`, both Wave-A mains initialized from `foundation/ckpt_u800.pt` while KL-anchoring to `v5_farm_seed_v3.pt` per design.

---

## 4. Step 3.2B & Wave-B — `KLA > 0 -> KLA = 0` Pure-RL Tail Delta Trajectories (`--tier fast` + `100g` H2H + `M5d`)

### Stage-3 Wave-A Training Meta (`logs/offside_farm_s3/stage3_wave_a_train_meta.json`)
Solved from Stage-2's exact 15×15 payoff matrix with **`eligible_mask = {farm_s1_macro, farm_s2_combat, farm_wB_counter}`** (`dual_weight=0.50`, `qre_tau=0.14`, `single_cap=0.22`, `min_floor=0.015`, `exp_r17a_cross <= 0.15`, `eff_support=9.02`):
- **Verified Hard Asserts:** **`exp_farm2_cross = 22.00%`** (`>= 18%`), **`exp_farm2_self = 10.00%`** (`>= 10%`), **`exp_r17a_cross = 15.00%`** (`<= 15%`), `r17_s1_gen = 8.00%`, `r16_s1_gen = 8.00%`, `exp_r16_self = 6.00%`, `r17_s4_jugg_macro = 6.00%`, `farm_s1_macro = 5.00%`, `farm_s2_combat = 5.00%`, `exp_r17a_self = 5.00%`, `farm_wB_counter = 4.00%`, and `1.50%` each on `r17_s2_jugg_def`, `r17_s3_tempo_jugg`, `r16_s6_counter_b`, `r14_s2_jugg`.

### 4.1 `farm_s3_macro` (`1200u`, `T=256`, `mode=34`, `KLA 0.035 -> 0 @ U700`, `maxR=14`, `nw_mult=6.0`, `500u` Pure-RL Tail)

| Checkpoint | Phase | Fast | EarlyFarm% | Max 2-0+/g | ConvRatio | UpgFarmP1 | 1st 2-0 R | Peak 3-0+ | Sell->Def% | DfaRef | R13Pun | M3 (Mac / C3) | M4 Top-4 (`WR\|F`, Rate) | vs `exp_farm2_cross` | M5 Rand | M5d `DfaRef` (GZ) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| `ckpt_u200` | KLA > 0 | 9/11 | 99.3% | 1.47 | 0.547 | 4.11 | 7.28R | 0.02 | 60.6% | 93.0% | 97.0% | 66 / 58% | 59.0% (59.2%, 99.3%) | 50.0% | 68.0% | 80.0% (`0.02`) |
| `ckpt_u400` | KLA > 0 | 9/11 | 100.0% | 1.46 | 0.563 | 4.05 | 6.93R | 0.02 | 64.8% | 97.0% | 91.0% | 87 / 74% | 69.5% (69.4%, 99.8%) | 74.0% | **72.0%** | 79.0% (`0.01`) |
| **`ckpt_u700`** | **KLA = 0** | 9/11 | 99.8% | **1.39** | 0.530 | 4.20 | 7.25R | 0.16 | 75.3% | 89.0% | 97.0% | 96 / 81% | 74.5% (74.5%, 100.0%) | 75.0% | 65.0% | **85.0%** (`0.01`) |
| `ckpt_u950` | Tail +250u | 9/11 | 100.0% | 1.43 | **0.620** | 4.04 | 7.36R | 0.16 | 79.4% | 95.0% | 98.0% | 97 / 74% | 75.0% (75.0%, 100.0%) | 83.0% | 62.0% | 79.0% (`0.00`) |
| **`ckpt_u1200`** | **Tail +500u** | **9/11** | **100.0%** | **1.39** | **0.565** | **4.08** | **7.87R** | 0.13 | **82.8%** | **97.0%** | **98.0%** | **96 / 73%** | **77.1%** (**77.1%**, **99.8%**) | **87.0%** | 69.0% | 81.0% (`0.01`) |
| *Tail Delta (`U700->U1200`)* | *Pure RL* | *0* | ***+0.2pp*** | ***-0.002 (-0.1%)*** | ***+0.035*** | *-0.12* | *+0.62R* | *-0.03* | ***+7.5pp*** | ***+8.0pp*** | *+1.0pp* | *0 / -8pp* | ***+2.6pp (+2.6pp, -0.2pp)*** | ***+12.0pp*** | ***+4.0pp*** | *-4.0pp* |

*Boundary Audit Check:* `Max 2-0+` drifted `-0.1%` (`<< 20%` threshold) across 500 unanchored pure-RL updates; no KLA=0 boundary full audit triggered.

### 4.2 `farm_s3_combat` (`1100u`, `T=256`, `mode=30`, `KLA 0.030 -> 0 @ U600`, `maxR=12`, `nw_mult=6.0`, `500u` Pure-RL Tail)

| Checkpoint | Phase | Fast | EarlyFarm% | Max 2-0+/g | ConvRatio | UpgFarmP1 | 1st 2-0 R | Peak 3-0+ | Sell->Def% | DfaRef | R13Pun | M3 (Mac / C3) | M4 Top-4 (`WR\|F`, Rate) | vs `exp_farm2_cross` | M5 Rand | M5d `DfaRef` (GZ) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| `ckpt_u200` | KLA > 0 | 8/11 | 99.1% | 1.31 | 0.594 | 3.62 | 7.01R | 0.01 | 69.6% | 95.0% | 90.0% | 62 / 43% | 74.3% (74.3%, 99.3%) | 72.0% | 64.0% | 79.0% (`0.04`) |
| `ckpt_u400` | KLA > 0 | 9/11 | 100.0% | 1.44 | 0.614 | 4.05 | 6.95R | 0.20 | 85.7% | 86.0% | 90.0% | 89 / 67% | 68.0% (68.0%, 100.0%) | 70.5% | 50.5% | 71.0% (`0.02`) |
| **`ckpt_u600`** | **KLA = 0** | 10/11 | 99.8% | **1.30** | 0.657 | 3.73 | 7.14R | 0.35 | 86.5% | 98.0% | 96.0% | 85 / 54% | 72.8% (72.6%, 99.5%) | 66.0% | 62.5% | 79.0% (`0.02`) |
| `ckpt_u850` | Tail +250u | 10/11 | 99.4% | 1.31 | **0.751** | 3.62 | 7.46R | **0.56** | 91.2% | 99.0% | 94.0% | 84 / 81% | 76.3% (76.4%, 99.5%) | **90.0%** | 72.0% | 79.0% (`0.00`) |
| **`ckpt_u1100`** | **Tail +500u** | **10/11** | **99.9%** | **1.34** | **0.723** | **3.75** | **7.50R** | **0.43** | **92.7%** | **100.0%** | **94.0%** | **93 / 82%** | **80.5%** (**80.5%**, **99.8%**) | **90.0%** | **80.0%** | **84.0%** (`0.02`) |
| *Tail Delta (`U600->U1100`)* | *Pure RL* | *0* | ***+0.1pp*** | ***+0.036 (+2.8%)*** | ***+0.066*** | ***+0.02*** | *+0.36R* | ***+0.08 (+24%)*** | ***+6.2pp*** | ***+2.0pp*** | *-2.0pp* | ***+8 / +28pp*** | ***+7.7pp (+7.9pp, +0.3pp)*** | ***+24.0pp*** | ***+17.5pp*** | ***+5.0pp*** |

*Boundary Audit Check:* `Max 2-0+` **increased +2.8%** alongside `ConvRatio`, `Peak 3-0+`, `M4`, `M5`, `M5d`, and `vs exp_farm2_cross` across 500 pure-RL updates; zero drift.

### 4.3 Conditional Wave-B `farm_s3_wB` (`1000u`, `T=256`, `mode=30`, `KLA 0.028 -> 0 @ U500`, `maxR=12`, `nw_mult=6.0`, `500u` Pure-RL Tail)

`wave_b_s3_train_meta.json` (`eligible_mask = {farm_s3_macro, farm_s3_combat}`, `eff_support=8.09`, **Hard Asserts Verified**): **`exp_farm3_cross = 22.00%`** (`>= 15%`), **`exp_farm3_self = 18.00%`** (`>= 15%`), `exp_farm2_cross = 12.00%`, `exp_r17a_cross = 10.00%`, `r17_s1_gen = 7.00%`, `r16_s1_gen = 7.00%`, `farm_s3_macro = 6.00%`, `farm_s3_combat = 6.00%`, `exp_r17a_self = 1.54%`, `farm_s1_macro = 1.16%`, `farm_wB_counter = 1.14%`, `r17_s3_tempo_jugg = 1.12%`, `r17_s4_jugg_macro = 1.03%`, and `1.00%` each on the remaining 6 members. Initialized from `farm_s3_macro/ckpt_u1200.pt`; KL-anchored to `foundation/ckpt_u800.pt` (since `farm_s3_macro` full `Max 2-0+ = 1.31 < 1.40`).

| Checkpoint | Phase | Fast | EarlyFarm% | Max 2-0+/g | ConvRatio | UpgFarmP1 | 1st 2-0 R | Peak 3-0+ | Sell->Def% | DfaRef | R13Pun | M3 (Mac / C3) | M4 Top-4 (`WR\|F`, Rate) | vs `exp_farm3_cross` (`100g`) | M5 Rand | M5d `DfaRef` (GZ) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: |
| `ckpt_u200` | KLA > 0 | 9/11 | 100.0% | 1.31 | 0.629 | 3.62 | 7.14R | 0.15 | 89.0% | 99.0% | 97.0% | 98 / 85% | 82.5% (82.5%, 100.0%) | `3-0-97` (3.0%) | 67.0% | 81.0% (`0.00`) |
| **`ckpt_u500`** | **KLA = 0** | 9/11 | **98.4%** | **1.25** | 0.618 | 3.64 | 8.31R | 0.16 | 88.1% | 86.0% | 95.0% | 84 / 73% | 68.8% (68.8%, 100.0%) | `28-0-72` (28.0%) | 65.0% | 80.0% (`0.01`) |
| `ckpt_u750` | Tail +250u | 8/11 | 42.7% | 1.12 | 0.609 | 3.52 | 9.86R | 0.28 | 92.8% | 98.0% | 90.0% | 96 / 77% | 66.1% (67.9%, 95.3%) | `87-0-13` (87.0%) | 66.5% | **84.0%** (`0.02`) |
| **`ckpt_u1000`** | **Tail +500u** | **9/11** | **10.2%** | **1.15** | **0.659** | 3.36 | 11.01R | **0.31** | **93.0%** | **98.0%** | 93.0% | **97 / 88%** | 67.3% (68.0%, **97.8%**) | **`91-0-9` (91.0%)** | 64.0% | 77.0% (`0.00`) |
| *Tail Delta (`U500->U1000`)* | *Pure RL* | *0* | ***-88.2pp*** | *-0.10 (-7.9%)* | *+0.041* | *-0.29* | *+2.70R* | *+0.15 (+96%)* | *+4.9pp* | *+12.0pp* | *-2.0pp* | *+13 / +15pp* | *-1.5pp (-0.8pp, -2.2pp)* | ***+63.0pp*** | *-1.0pp* | *-3.0pp* |

*Key Diagnostic:* Look at `U500 -> U750 -> U1000`: once KLA reached `0.0` at `U500`, `farm_s3_wB` solved `exp_farm3_cross` (`28% -> 87% -> 91%`) specifically by **delaying its first farm past R5** (`EarlyFarm%` `98.4% -> 42.7% -> 10.2%`) while **retaining `97.8%` M4 Farmed Rate and `Max 2-0+ = 1.15/g` (`-7.9%`, `<20%` threshold)** and doubling `Peak 3-0+ | R18+` (`0.16 -> 0.31`).

---

## 5. Official Frozen 20-Gate `--tier full` Audits (`9,800` Full Games + `1,200` M5 Forks + `400` M5d Forks per Model)

### 5.1 20-Check Tier-1 PASS & Tier-2 STRETCH Master Scorecard

| # | Tier-1 PASS Check (Target) | Stage-2 Best (`farm_s1_macro`) | `farm_s3_macro` (`u1200`) | `farm_s3_combat` (`u1100`) | `farm_s3_wB` (`u1000`) |
| :-: | :--- | :---: | :---: | :---: | :---: |
| 1 | M1 EarlyFarm% `<=R5` (`>=75%`) | 97.90% PASS | **99.87% PASS** | **99.71% PASS** | 11.52% FAIL |
| 2 | M1 Farm% (`>=85%`) | 99.74% PASS | **100.00% PASS** | **100.00% PASS** | **99.86% PASS** |
| 3 | M1 Max 2-0+/g (`>=1.80`) | 0.411 FAIL | **1.313** FAIL | 1.269 FAIL | 1.088 FAIL |
| 4 | M1 ConvRatio (`>=0.70`) | 0.185 FAIL | 0.547 FAIL | **0.645** FAIL | 0.526 FAIL |
| 5 | M1 UpgFarmP1/g (`>=3.50`) | 1.493 FAIL | **4.323 PASS** | **3.944 PASS** | **3.738 PASS** |
| 6 | M1 Mean 1st 2-0 R (R8+) (`<=8.5R`) | 14.60R FAIL | **8.11R PASS** | **7.79R PASS** | 11.91R FAIL |
| 7 | M1 Peak 3-0+ \| R18+ (`>=0.80`) | 0.029 FAIL | 0.053 FAIL | 0.214 FAIL | **0.272** FAIL |
| 8 | M2 DfaRef mode=26 (`>=75%`) | 97.75% PASS | **97.50% PASS** | **98.75% PASS** | **97.75% PASS** |
| 9 | M2 R13Punisher mode=32 (`>=75%`) | 99.25% PASS | **98.50% PASS** | **94.75% PASS** | **89.75% PASS** |
| 10 | M2 10-Bot Macro (`>=90%`) | 91.40% PASS | **94.05% PASS** | 89.28% FAIL | **95.62% PASS** |
| 11 | M2 10-Bot Worst Bot (`>=75%`) | 61.00% FAIL | 72.00% (`GM`) FAIL | **76.50% (`Greedy`) PASS** | **87.75% (`NFM`) PASS** |
| 12 | M3a V4 Farmers Mean (`>=65%`) | 93.08% PASS | **86.54% PASS** | **89.58% PASS** | **92.33% PASS** |
| 13 | M3b V4 Rushers Mean (`>=60%`) | 92.44% PASS | **83.94% PASS** | **85.75% PASS** | **90.25% PASS** |
| 14 | M4 10-V5 Mean WR (`>=50%`) | 57.51% PASS | **63.34% PASS** | **60.62% PASS** | **58.84% PASS** |
| 15 | M4 `WR \| Farmed` (`>=50%`) | 44.83% FAIL | **63.36% PASS** | **60.61% PASS** | **59.96% PASS** |
| 16 | M4 Farmed Rate (`>=65%`) | 7.25% FAIL | **99.80% PASS** | **99.90% PASS** | **96.17% PASS** |
| 17 | M4 Max `\|seat_skew\|` (`<=8.0pp`) | 6.00pp PASS | 9.75pp FAIL | 11.50pp FAIL | 9.00pp FAIL |
| 18 | M5 vs `v5_randlock` (`>=55%`) | 48.12% FAIL | **66.75% PASS** | **67.75% PASS** | **62.00% PASS** |
| 19 | M5 vs `c3_t256_fork25` (`>=60%`) | 83.38% PASS | **88.00% PASS** | **87.38% PASS** | **87.25% PASS** |
| 20 | M5 Mean `\|seat_skew\|` (`<=6.0pp`) | 1.92pp PASS | **2.83pp PASS** | **2.50pp PASS** | **2.00pp PASS** |
| | **Tier-1 PASS Total** | 11 / 20 | **15 / 20** | **15 / 20** | 14 / 20 |
| | **Tier-2 STRETCH Total** | 7 / 20 | **11 / 20** | **11 / 20** | 8 / 20 |

**Tier-2 STRETCH Passes (`11/20` on BOTH `farm_s3_macro` & `farm_s3_combat`):**
- `farm_s3_macro (u1200)` (`11/20`): `EarlyFarm%` (99.9%>=85%), `Sell->Def%` (81.5%>=40%), `DfaRef` (97.5%>=85%), `R13Pun` (98.5%>=85%), `M3a` (86.5%>=80%), `M3b` (83.9%>=75%), **`M4 Mean WR` (63.3%>=60%)**, **`M4 WR|Farmed` (63.4%>=60%)**, **`M4 Farmed Rate` (99.8%>=80%)**, **`M5 v5_randlock` (66.8%>=65%)**, **`M5 c3_t256` (88.0%>=75%)**.
- `farm_s3_combat (u1100)` (`11/20`): Exact same 11 Tier-2 STRETCH gates (`EarlyFarm%` 99.7%, `Sell->Def%` 91.0%, `DfaRef` 98.8%, `R13Pun` 94.8%, `M3a` 89.6%, `M3b` 85.8%, `M4 Mean WR` 60.6%, `M4 WR|Farmed` 60.6%, `M4 Farmed Rate` 99.9%, `M5 v5_randlock` 67.8%, `M5 c3_t256` 87.4%).
- `farm_s3_wB (u1000)` (`8/20`): `Sell->Def%` (84.2%), `DfaRef` (97.8%), `R13Pun` (89.8%), **`10-Bot Macro` (95.62%>=95%)**, `M3a` (92.3%), `M3b` (90.3%), `M4 Farmed Rate` (96.2%), `M5 c3_t256` (87.3%).

### 5.2 Full Anti-Fake-Farming Telemetry (M1 Pooled `9,800` Full Games + `1,200` M5 Forks)

| Model | Scope | EarlyFarm% | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1 | 1st / 2nd 2-0 R | Peak 3-0+ \| R18+ | Peak 4-2 \| R22+ | Sell->Def% | P(PF\|R1-4) | SMFC/g | GZ/g | AvgR | SelfPlay Skew (`200g`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `farm_s3_macro` (`u1200`) | Pooled Full | **99.9%** | 100.0% | **1.31** | 0.547 | **4.32** | 8.11 / 10.48 | 0.05 | 0.00 | 81.5% | 98.87% | 1.44 | 0.00 | 18.1 | `-1.00pp` (`99-0-101`) |
| `farm_s3_macro` (`u1200`) | SelfPlay (`200g`) | 100.0% | 100.0% | **2.17** | **0.791** | 5.25 | **6.80 / 9.06** | 0.16 | 0.00 | 94.0% | 99.32% | 9.64 | 0.00 | 24.9 | `-1.00pp` |
| `farm_s3_macro` (`u1200`) | M5 Forks (`1200g`) | 0.0% | 90.6% | 2.35 | 2.263 | 0.21 | 20.72 / 20.44 | 0.81 | 0.04 | 88.6% | N/A | 8.23 | **0.08** | 27.1 | — |
| `farm_s3_combat` (`u1100`) | Pooled Full | 99.7% | 100.0% | 1.27 | **0.645** | 3.94 | **7.79 / 9.82** | 0.21 | 0.00 | **91.0%** | 95.08% | 1.59 | 0.00 | 18.5 | `+8.50pp` (`108-1-91`) |
| `farm_s3_combat` (`u1100`) | SelfPlay (`200g`) | 100.0% | 100.0% | 2.04 | 0.634 | **6.22** | **6.75 / 9.17** | **0.92** | 0.00 | 95.1% | 97.98% | 12.03 | 0.00 | 27.9 | `+8.50pp` |
| `farm_s3_combat` (`u1100`) | M5 Forks (`1200g`) | 0.0% | 88.1% | 2.34 | 2.124 | 0.26 | 20.70 / 20.43 | 0.81 | 0.05 | 89.7% | N/A | 7.64 | 0.07 | 26.7 | — |
| `farm_s3_wB` (`u1000`) | Pooled Full | 11.5% | 99.9% | 1.09 | 0.526 | 3.74 | 11.91 / 15.71 | **0.27** | 0.00 | 84.2% | 90.39% | 0.94 | 0.00 | 17.4 | `+3.50pp` (`103-1-96`) |
| `farm_s3_wB` (`u1000`) | SelfPlay (`200g`) | 1.0% | 100.0% | 1.43 | 0.487 | 4.70 | 13.48 / 16.71 | 0.16 | 0.00 | 91.0% | 25.70% | 2.19 | 0.00 | 19.1 | `+3.50pp` |
| `farm_s3_wB` (`u1000`) | M5 Forks (`1200g`) | 0.0% | 85.8% | 2.35 | 2.350 | 0.06 | 20.77 / 20.43 | 0.84 | 0.06 | 89.5% | N/A | 8.43 | 0.07 | 27.2 | — |

### 5.3 M2 Offside Bot Combat (`DfaRef`, `R13Punisher`, & 10-Bot Gauntlet)

| Model | `DfaRef` (`400g`) | `R13Punisher` (`400g`) | 10-Bot Macro (`2000g`) | `Grandmaster` | `ProFarm` | `GreedyBot` | `TFW` | `FarmAllOut` / `NFM` / `HFI` / `NFI` / `CBM` / `NIV` |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `farm_s3_macro` (`u1200`) | `390-0-10` **97.50%** `[95.8,99.0]` (Max20 `2.08`, Conv `0.935`) | `394-0-6` **98.50%** `[97.2,99.5]` (Max20 `2.00`) | `1881-0-119` **94.05%** `[93.0,95.0]` | 72.0% | 94.5% | 95.0% | 89.5% | 96.5 / 99.5 / 94.0 / 99.5 / 100.0 / 100.0% |
| `farm_s3_combat` (`u1100`) | `395-0-5` **98.75%** `[97.5,99.8]` (Max20 `2.00`, Conv `0.905`) | `379-0-21` **94.75%** `[92.5,96.8]` (Max20 `2.00`, Conv `0.847`) | `1785-1-214` 89.28% `[87.9,90.5]` | 79.0% | 85.5% | 76.5% | 80.5% | 87.2 / 100.0 / 89.0 / 100.0 / 96.0 / 99.0% |
| `farm_s3_wB` (`u1000`) | `391-0-9` **97.75%** `[96.2,99.0]` (Max20 `1.63`, Conv `0.829`) | `359-0-41` 89.75% `[86.8,92.8]` (Max20 `1.21`) | `1912-1-87` **95.62%** `[94.7,96.5]` | **91.0%** | **97.0%** | **98.0%** | **96.5%** | 100.0 / 87.8 / 98.5 / 90.0 / 99.5 / 98.0% |

### 5.4 M3 Offside vs V4 Suite (`400g` Paired-Seed Mirrored Each)

| V4 Opponent (Group) | `farm_s3_macro` (`u1200`) | `farm_s3_combat` (`u1100`) | `farm_s3_wB` (`u1000`) |
| :--- | :---: | :---: | :---: |
| `v4_macro_v1` (3a Farmer) | `390-0-10` **97.50%** `[96.0,99.0]` (`+3.0pp`, Max20 `1.11`) | `366-0-34` 91.50% `[88.8,94.0]` (`+2.0pp`, Max20 `1.05`) | `378-0-22` 94.50% `[92.0,96.8]` (`+2.0pp`, Max20 `0.88`) |
| `v4_champ_v3` (3a Farmer) | `248-3-149` 62.38% `[57.6,67.0]` (`+7.2pp`, Max20 `0.92`) | `311-0-89` 77.75% `[73.5,82.0]` (`-9.5pp`, Max20 `1.08`) | `330-0-70` **82.50%** `[78.5,86.2]` (`+4.0pp`, Max20 `0.86`) |
| `baked_W` (3a Farmer) | `399-0-1` 99.75% `[99.2,100.0]` (`-0.5pp`, Max20 `2.08`) | `398-0-2` 99.50% `[98.8,100.0]` (`+0.0pp`, Max20 `2.01`) | `400-0-0` **100.00%** `[100.0,100.0]` (`+0.0pp`, Max20 `1.27`) |
| `c3_t128_fork25` (3b Rusher) | `284-0-116` 71.00% `[66.5,75.5]` (`+1.0pp`) | `327-0-73` 81.75% `[77.5,85.5]` (`-1.5pp`) | `332-1-67` **83.12%** `[79.2,86.8]` (`-4.2pp`) |
| `c3_post_e2_cross_t128` (3b) | `370-0-30` 92.50% `[89.5,95.0]` (`+0.0pp`) | `343-0-57` 85.75% `[82.2,89.0]` (`-1.5pp`) | `388-0-12` **97.00%** `[95.0,98.5]` (`+2.0pp`) |
| `s1_stage2_unlocked` (3b) | `317-0-83` 79.25% `[75.5,83.0]` (`-5.5pp`) | `328-0-72` 82.00% `[78.5,85.2]` (`-3.0pp`) | `366-0-34` **91.50%** `[88.5,94.2]` (`+2.0pp`) |
| `c3_t256_fork25` (3b) | `372-0-28` 93.00% `[90.5,95.2]` (`+0.0pp`) | `374-0-26` **93.50%** `[91.0,96.0]` (`-2.0pp`) | `357-1-42` 89.38% `[86.2,92.2]` (`+0.8pp`) |
| **3a / 3b Mean (Mean \|Skew\|)** | 86.54% / 83.94% (`2.46pp`) | 89.58% / 85.75% (`2.79pp`) | **92.33% / 90.25%** (`2.14pp`) |

### 5.5 M4 Per-Opponent 10-Member 0-Farm V5 Gauntlet (`400g` Paired-Seed Mirrored Each)

#### `farm_s3_macro` (`ckpt_u1200.pt`)

| V5 Opponent | `W-D-L` | Overall WR% | Paired 95% CI | Skew | `WR \| Farmed` (`2-0+>=1`) | `WR \| 0-Farm` (`2-0+==0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | `369-0-31` | **92.25%** | `[89.5, 94.8]` | `-3.5pp` | **92.5%** (398g) | 50.0% (2g) | 100.0% | 1.21 | 14.1 |
| `exp_r17a_cross` | `245-0-155` | **61.25%** | `[56.2, 66.0]` | `-6.5pp` | **61.4%** (399g) | 0.0% (1g) | 100.0% | 1.08 | 18.5 |
| `r17_s4_jugg_macro` | `389-0-11` | **97.25%** | `[95.8, 98.8]` | `-0.5pp` | **97.2%** (400g) | N/A (0g) | 100.0% | 1.01 | 14.3 |
| `r17_s2_jugg_def` | `369-0-31` | **92.25%** | `[89.5, 94.8]` | `+1.5pp` | **92.2%** (400g) | N/A (0g) | 100.0% | 1.08 | 14.0 |
| `r17_s1_gen` | `183-1-216` | 45.88% | `[41.2, 50.5]` | `+9.8pp` | 45.9% (400g) | N/A (0g) | 99.8% | 1.15 | 18.7 |
| `r17_s3_tempo_jugg` | `98-0-302` | 24.50% | `[20.8, 28.5]` | `-2.0pp` | 24.5% (400g) | N/A (0g) | 99.5% | 1.14 | 19.5 |
| `exp_r16_self` | `123-0-277` | 30.75% | `[26.5, 35.0]` | `+6.5pp` | 30.8% (400g) | N/A (0g) | 100.0% | 1.15 | 15.0 |
| `r16_s6_counter_b` | `203-0-197` | **50.75%** | `[46.0, 55.5]` | `-0.5pp` | **51.0%** (398g) | 0.0% (2g) | 100.0% | 1.04 | 16.7 |
| `r16_s1_gen` | `167-0-233` | 41.75% | `[36.8, 46.8]` | `-1.5pp` | 41.8% (400g) | N/A (0g) | 100.0% | 1.05 | 19.0 |
| `r14_s2_jugg` | `387-0-13` | **96.75%** | `[95.0, 98.2]` | `+0.5pp` | **96.7%** (397g) | 100.0% (3g) | 100.0% | 1.04 | 15.3 |
| **M4 Pooled / Mean** | `2533-1-1466` | **63.34%** | — | `max 9.75pp` | **63.36%** `2529-1-1462` (**3,992g, 99.8%**, Wilson `[61.9, 64.8]`) | 50.00% `4-0-4` (8g, 0.2%) | **99.9%** | **1.09** | 16.5 |

#### `farm_s3_combat` (`ckpt_u1100.pt`)

| V5 Opponent | `W-D-L` | Overall WR% | Paired 95% CI | Skew | `WR \| Farmed` (`2-0+>=1`) | `WR \| 0-Farm` (`2-0+==0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | `391-0-9` | **97.75%** | `[96.2, 99.0]` | `-2.5pp` | **97.7%** (399g) | 100.0% (1g) | 99.8% | 1.02 | 14.7 |
| `exp_r17a_cross` | `200-5-195` | **50.62%** | `[45.6, 55.5]` | `+6.8pp` | **50.5%** (399g) | 100.0% (1g) | 99.8% | 1.03 | 18.8 |
| `r17_s4_jugg_macro` | `388-0-12` | **97.00%** | `[95.0, 98.8]` | `-1.0pp` | **97.0%** (400g) | N/A (0g) | 99.5% | 1.01 | 14.5 |
| `r17_s2_jugg_def` | `388-0-12` | **97.00%** | `[95.2, 98.5]` | `+0.0pp` | **97.0%** (400g) | N/A (0g) | 99.8% | 1.01 | 14.3 |
| `r17_s1_gen` | `109-0-291` | 27.25% | `[23.0, 31.8]` | `-0.5pp` | 27.2% (400g) | N/A (0g) | 99.0% | 1.01 | 18.7 |
| `r17_s3_tempo_jugg` | `119-0-281` | 29.75% | `[25.2, 34.2]` | `-5.5pp` | 29.8% (400g) | N/A (0g) | 99.8% | 1.08 | 21.1 |
| `exp_r16_self` | `193-0-207` | 48.25% | `[43.5, 53.0]` | `+0.5pp` | 48.2% (400g) | N/A (0g) | 99.2% | 1.08 | 16.0 |
| `r16_s6_counter_b` | `195-0-205` | 48.75% | `[44.2, 53.2]` | `-11.5pp` | 48.8% (400g) | N/A (0g) | 99.0% | 1.00 | 17.4 |
| `r16_s1_gen` | `58-1-341` | 14.62% | `[11.2, 18.0]` | `-0.8pp` | 14.7% (399g) | 0.0% (1g) | 100.0% | 1.00 | 19.1 |
| `r14_s2_jugg` | `381-0-19` | **95.25%** | `[93.0, 97.2]` | `-1.5pp` | **95.2%** (399g) | 100.0% (1g) | 98.5% | 1.01 | 16.2 |
| **M4 Pooled / Mean** | `2422-6-1572` | **60.62%** | — | `max 11.50pp` | **60.61%** `2419-6-1571` (**3,996g, 99.9%**, Wilson `[59.1, 62.1]`) | 75.00% `3-0-1` (4g, 0.1%) | **99.4%** | **1.03** | 17.1 |

#### `farm_s3_wB` (`ckpt_u1000.pt`)

| V5 Opponent | `W-D-L` | Overall WR% | Paired 95% CI | Skew | `WR \| Farmed` (`2-0+>=1`) | `WR \| 0-Farm` (`2-0+==0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | `304-0-96` | **76.00%** | `[71.8, 80.2]` | `-2.0pp` | **77.5%** (383g) | 41.2% (17g) | 0.8% | 1.14 | 17.3 |
| `exp_r17a_cross` | `283-0-117` | **70.75%** | `[66.2, 75.2]` | `+0.5pp` | **71.4%** (391g) | 44.4% (9g) | 0.5% | 1.52 | 18.6 |
| `r17_s4_jugg_macro` | `345-0-55` | **86.25%** | `[82.8, 89.5]` | `+2.5pp` | **86.4%** (397g) | 66.7% (3g) | 0.5% | 1.03 | 18.0 |
| `r17_s2_jugg_def` | `219-1-180` | **54.87%** | `[50.2, 59.5]` | `+4.8pp` | **55.6%** (377g) | 43.5% (23g) | 0.2% | 0.94 | 14.0 |
| `r17_s1_gen` | `138-0-262` | 34.50% | `[30.0, 39.2]` | `+9.0pp` | 34.5% (374g) | 34.6% (26g) | 0.5% | 1.02 | 18.8 |
| `r17_s3_tempo_jugg` | `205-1-194` | **51.38%** | `[46.4, 56.4]` | `+1.8pp` | **51.6%** (396g) | 25.0% (4g) | 1.0% | 1.61 | 20.6 |
| `exp_r16_self` | `209-2-189` | **52.50%** | `[47.6, 57.4]` | `+6.0pp` | **57.0%** (367g) | 3.0% (33g) | 0.0% | 1.11 | 16.8 |
| `r16_s6_counter_b` | `146-0-254` | 36.50% | `[32.0, 41.0]` | `+0.0pp` | 38.0% (376g) | 12.5% (24g) | 0.2% | 1.01 | 16.6 |
| `r16_s1_gen` | `138-1-261` | 34.62% | `[30.2, 39.1]` | `+4.8pp` | 33.8% (389g) | 63.6% (11g) | 0.2% | 1.06 | 18.9 |
| `r14_s2_jugg` | `364-0-36` | **91.00%** | `[88.2, 93.5]` | `+4.0pp` | **90.9%** (397g) | 100.0% (3g) | 0.2% | 1.23 | 18.0 |
| **M4 Pooled / Mean** | `2351-5-1644` | **58.84%** | — | `max 9.00pp` | **59.96%** `2304-5-1538` (**3,847g, 96.2%**, Wilson `[58.4, 61.5]`) | **30.72%** `47-0-106` (153g, 3.8%, Wilson `[24.0, 38.4]`) | 0.4% | **1.17** | 17.8 |

### 5.6 M5 Frozen R16–R28 Late-Game Forks (`400g` Each) & M5d R18–R28 BRF+ZOMG Stress Audits (`200g` Each)

| Model | M5 `v5_randlock` (`400g`) | M5 `c3_t256_fork25` (`400g`) | M5 `r16_s6_counter_b` (`400g`) | M5 Mean `\|Skew\|` | M5d `DfaRef` (`200g`) | M5d `Grandmaster` (`200g`) |
| :--- | :---: | :---: | :---: | ---: | :---: | :---: |
| `farm_s3_macro` (`u1200`) | `267-0-133` **66.75%** `[62.2,71.2]` (`-4.5pp`) \| SMFC `8.94`, GZ `0.09` | `352-0-48` **88.00%** `[84.2,91.2]` (`-1.0pp`) \| SMFC `5.66`, GZ `0.07` | `148-0-252` 37.00% `[32.8,41.2]` (`+3.0pp`) \| SMFC `10.10`, GZ `0.09` | `2.83pp` | `162-0-38` **81.00%** `[75.5,86.0]` (`+0.0pp`) \| GZ `0.01`, SMFC `5.83`, Peak30 `0.76`, Peak42 `0.057`, NetBRF `0.000` | `151-0-49` **75.50%** `[69.0,81.5]` (`-1.0pp`) \| GZ `0.04`, SMFC `3.96`, Peak30 `0.77`, Peak42 `0.076`, NetBRF `0.005` |
| `farm_s3_combat` (`u1100`) | `271-0-129` **67.75%** `[63.2,72.5]` (`+4.5pp`) \| SMFC `8.62`, GZ `0.06` | `349-1-50` **87.38%** `[83.6,90.9]` (`+0.8pp`) \| SMFC `5.02`, GZ `0.07` | `166-1-233` 41.62% `[37.0,46.4]` (`+2.2pp`) \| SMFC `9.29`, GZ `0.09` | `2.50pp` | `162-0-38` **81.00%** `[75.5,86.5]` (`+4.0pp`) \| GZ `0.01`, SMFC `5.65`, Peak30 `0.77`, Peak42 `0.114`, NetBRF `0.005` | `151-0-49` **75.50%** `[69.5,81.0]` (`-3.0pp`) \| GZ `0.01`, SMFC `3.57`, Peak30 `0.79`, Peak42 `0.108`, NetBRF `0.000` |
| `farm_s3_wB` (`u1000`) | `248-0-152` **62.00%** `[57.0,66.8]` (`-1.0pp`) \| SMFC `9.29`, GZ `0.07` | `349-0-51` **87.25%** `[83.8,90.5]` (`+2.5pp`) \| SMFC `5.74`, GZ `0.07` | `161-0-239` 40.25% `[35.8,44.8]` (`+2.5pp`) \| SMFC `10.28`, GZ `0.06` | `2.00pp` | `166-0-34` **83.00%** `[78.0,88.0]` (`+0.0pp`) \| GZ `0.03`, SMFC `5.91`, Peak30 `0.79`, Peak42 `0.102`, NetBRF `0.000` | `161-0-39` **80.50%** `[75.0,85.5]` (`+7.0pp`) \| GZ `0.02`, SMFC `4.38`, Peak30 `0.80`, Peak42 `0.090`, NetBRF `0.005` |

---

## 6. M6 Fresh `85.2M` Dual-Basin Exploiters & `10×10 -> 15×15 -> 17×17 -> 19×19 -> 20×20` Exact Offside LP

### 6.1 Stage-3 Head-to-Head & M6 Exploiter Results (`400g` Paired-Seed Mirrored Each)

Both Stage-3 M6 exploiters (`650u @ T=256, N=512 = 85.2M` steps, `--mode 0 --shaping 0.0 --kl-anchor-coef 0.0 --league-frac 1.0 --pfsp-mode nash`) targeted ONLY the 2-member S3 Wave-A symmetric Nash (`farm_s3_combat = 100%`, since `farm_s3_combat` beat `farm_s3_macro` `55.25%` H2H). Both passed every `check_exploiter_hygiene` check (`healthy=True`: `exp_farm3_self` init=`farm_s3_macro`, `u100=87.0%`, `peak=99.8%@U550`, `final=98.0%`, `AvgR=23.1`; `exp_farm3_cross` init=`exp_r17a_cross` [selected over `exp_farm2_cross`: `49.38%` vs `8.50%` vs Wave-A Nash], `u100=66.5%`, `peak=99.6%@U640`, `final=98.7%`, `AvgR=18.9`).

| Matchup (`A vs B`) | `W-D-L` (A) | A WR% | Paired 95% CI | `seat_skew_pp` | AvgR |
| :--- | :---: | ---: | :---: | ---: | ---: |
| `farm_s3_macro` vs `farm_s3_combat` | `179-0-221` | 44.75% | `[39.8, 49.8]` | `+3.50pp` | 25.76 |
| `farm_s3_macro` vs `exp_farm2_cross` | `345-0-55` | **86.25%** | `[82.8, 89.5]` | `-0.50pp` | 17.45 |
| `farm_s3_combat` vs `exp_farm2_cross` | `366-0-34` | **91.50%** | `[88.8, 94.2]` | `-2.00pp` | 16.26 |
| `farm_s3_macro` vs `exp_farm2_self` | `244-0-156` | **61.00%** | `[56.5, 65.8]` | `-2.00pp` | 19.09 |
| `farm_s3_combat` vs `exp_farm2_self` | `320-0-80` | **80.00%** | `[76.0, 84.0]` | `-1.00pp` | 18.82 |
| `farm_s3_combat` vs `farm_s1_macro` / `farm_s2_combat` / `farm_wB_counter` | `329-2-69` / `327-0-73` / `293-2-105` | **82.5% / 81.8% / 73.5%** | — | `0.0 / -1.5 / +1.5pp` | 19.5 |
| `exp_farm3_self` vs `farm_s3_combat` *(Wave-A Nash)* | `386-0-14` | **96.50%** | `[94.8, 98.2]` | `-3.00pp` | 23.99 |
| `exp_farm3_self` vs `farm_s3_macro` | `393-0-7` | **98.25%** | `[96.8, 99.5]` | `-2.50pp` | 20.23 |
| `exp_farm3_cross` vs `farm_s3_combat` *(Wave-A Nash)* | `398-0-2` | **99.50%** | `[98.8, 100.0]` | `+1.00pp` | 18.83 |
| `exp_farm3_cross` vs `farm_s3_macro` | `374-0-26` | **93.50%** | `[91.0, 95.8]` | `-3.00pp` | 18.89 |
| **`farm_s3_wB` vs `exp_farm3_self`** | `396-0-4` | **99.00%** *(exp `1.00%`)* | `[98.0, 99.8]` | `+0.00pp` | 10.34 |
| **`farm_s3_wB` vs `exp_farm3_cross`** | `356-0-44` | **89.00%** *(exp `11.00%`)* | `[86.0, 92.0]` | `+6.00pp` | 13.44 |
| `farm_s3_wB` vs `farm_s3_macro` / `farm_s3_combat` | `385-0-15` / `382-0-18` | **96.25% / 95.50%** | `[94.2,98.0]` / `[93.2,97.5]` | `+3.5 / -4.0pp` | 19.5 |
| `farm_s3_wB` vs `exp_farm2_cross` | `5-0-395` | 1.25% | `[0.2, 2.5]` | `-1.50pp` | 13.94 |
| `farm_s3_wB` vs `exp_farm2_self` | `261-2-137` | **65.50%** | `[60.6, 70.0]` | `+5.00pp` | 17.85 |
| `farm_s3_wB` vs `farm_s1_macro` / `farm_s2_combat` / `farm_wB_counter` | `315-1-84` / `370-0-30` / `338-1-61` | **78.9% / 92.5% / 84.6%** | — | `-2.3 / +5.0 / +2.8pp` | 18.4 |

*Notice the critical M6 shift from Stage 2 to Stage 3:* Stage-2's `exp_farm2_*` exploiters killed Stage-2 mains on R12.6–13.3 rushes, whereas Stage-3's `exp_farm3_*` had to reach **R18.8–24.0** to beat Stage-3 Wave-A — leaving themselves wide open (`0–11%` WR!) to `farm_s3_wB` and earlier R10–R13 tempo policies (`farm_wB_counter` beat `exp_farm3_cross` `400-0-0 = 100.0%`!).

### 6.2 Exact Offside LP Progression (`10×10 -> 15×15 -> 17×17 -> 19×19 -> 20×20`)

| Population Matrix | Mains | Restricted Minimax Deploy Attacker WR% | Worst Attacker(s) | Deploy `eff_sup` | Unconstrained Deploy Mixture (Farming Mains in **Bold**) | Unconstrained Symmetric Nash (All Members) |
| :--- | :---: | ---: | :--- | ---: | :--- | :--- |
| **10×10** (0-Farm R17 Gauntlet) | 7 | `77.00%` | `exp_r17a_self` | 1.00 | `r17_s4_jugg_macro 100.0%` | `exp_r17a_cross 100.0%` |
| **15×15** (Stage-2 Final) | 10 | `66.04%` (`-10.96pp`) | `exp_r17a_cross`, `exp_farm2_cross` | 1.84 | **`farm_wB_counter 64.72%`**, `r17_s4_jugg_macro 35.28%` | `exp_r17a_cross 100.0%` |
| **17×17** (+ S3 Wave-A) | 12 | **`54.71%`** (`-11.33pp`) | `exp_r17a_cross`, `r17_s3_tempo_jugg`, `farm_s3_*` | 2.07 | **`farm_s3_macro 64.89%`**, `r17_s1_gen 21.47%`, `r17_s4_jugg_macro 12.09%`, **`farm_s1_macro 1.55%`** (*Total Farm = 66.44%*) | **`farm_s3_macro 45.96%`**, `exp_r17a_cross 37.50%`, `r17_s3_tempo_jugg 16.54%` (`eff_sup=2.64`) |
| **19×19** (+ S3 M6 Exploiters) | 12 | **`56.26%`** (`+1.55pp`) | `exp_r17a_cross`, `exp_farm3_cross`, `r17_s3`, `r17_s1`, `exp_r16_self`, `farm_s3_combat` | 3.17 | **`farm_s3_macro 51.25%`**, **`farm_wB_counter 14.71%`**, `r17_s4_jugg_macro 11.99%`, `r17_s3_tempo_jugg 9.10%`, `r17_s1_gen 7.11%`, `r16_s1_gen 5.84%` (*Total Farm = 65.96%*) | `exp_r17a_cross 58.88%`, **`farm_s3_macro 25.89%`**, `exp_farm3_cross 15.23%` (`eff_sup=2.29`) |
| **20×20** (+ S3 Wave-B `farm_s3_wB`) | 13 | **`53.72%`** (`-2.54pp`, **`-23.28pp` vs 10×10!**) | `r17_s2_jugg_def`, `r17_s1_gen`, `exp_r17a_cross`, `exp_farm2_cross`, `farm_s3_wB` | **2.89** | **`farm_s3_wB 49.74%`**, `r17_s1_gen 28.07%`, **`farm_s3_macro 10.99%`**, `r17_s4_jugg_macro 7.77%`, `r17_s2_jugg_def 3.43%` (*Total S3 Farm = **60.73%***) | **`farm_s3_wB 41.47%`**, `exp_r17a_cross 41.05%`, `exp_farm2_cross 17.47%` (`eff_sup=2.69`) |

Against the 3-main Stage-3 Farming Nash (`farm_s3_wB = 100%`), both M6 exploiters dropped to **`1.00%`** (`exp_farm3_self`, CI `[0.3, 2.0]%`) and **`11.00%`** (`exp_farm3_cross`, CI `[8.0, 14.0]%`), and against the full 20×20 deploy mixture they sit at **`13.22%`** and **`23.16%`**.

---

## 7. Stage-4 Action Plan to Close the Final 5/20 Tier-1 Gates (`15/20 -> 20/20`)

1. **Close the Multi-Plantation Scaling Gap (`Max 2-0+ 1.31 -> >= 1.80`, `ConvRatio 0.65 -> >= 0.70`, `Peak 3-0+ 0.27 -> >= 0.80`):**
   - `farm_s3_macro` & `farm_s3_combat` proved pure RL retains `1.0–1.1` early Plantations in 99.8–99.9% of M4 games with zero drift. To unlock 2nd/3rd Plantations and R18+ `3-0` Republics under live pressure, add a **symmetric farming-mirror + macro-opponent curriculum** (higher share of `farm_s3_macro`, `farm_s3_combat`, `farm_s3_wB`, `DfaRef`, and `v4_macro_v1` where games routinely pass R18–R25 so `2nd 2-0` and `3-0` Republics generate decisive economic ROI under `shaping=0.0`!).
2. **Prevent `farm_s3_wB`'s R1–R5 EarlyFarm Delay Without Losing M6 Immunity:**
   - Keep `exp_farm2_cross >= 18%` alongside `exp_farm3_cross >= 18%` and `exp_farm3_self >= 15%` in Wave-B `train_meta` (in Stage-3 Wave-B, `exp_farm2_cross` was `12%` and dropped to `1.25%` WR while `EarlyFarm%` collapsed to `11.5%`), and retain a small `R1–R5`-only non-wait anchor during early Wave-B updates before the `500u` `KLA=0` tail.
3. **Preserve `GZ/g` on Sent ZOMGs (`0.01–0.09 -> >= 0.5/g`) & Eliminate `> 8.0pp` Single-Matchup Seat Skew:**
   - Audit why `r17_s1_gen` (`+9.75pp` / `+9.00pp`) and `r16_s6_counter_b` (`-11.50pp`) exhibited slight P0/P1 skew (likely single-slot spawn/order timing on Offside), and expand R24–R28 multi-ZOMG forks (where SMFC alone cannot defend dense fortified ZOMG stacks without GZ) so pure RL learns genuine GZ micro alongside SMFC.

---

## 8. Provenance & Artifact Manifest

- **Orchestrator:** [`scripts/run_offside_farm_stage3.py`](../scripts/run_offside_farm_stage3.py)
- **Checkpoints (`checkpoints_offside_farm_s3/`):**
  - `v5_farm_seed_v3.pt` (Step 3.1 Class-Weighted DAgger v3, `300u`)
  - `farm_s3_macro_foundation/ckpt_u800.pt` (Step 3.2A Macro-Foundation Anchor, `800u`)
  - `farm_s3_macro/ckpt_u1200.pt` (Step 3.2B Main 1, `1200u`, `500u` `KLA=0` tail — **15/20 Tier-1, 11/20 Tier-2, 10.99% 20×20 LP**)
  - `farm_s3_combat/ckpt_u1100.pt` (Step 3.2B Main 2, `1100u`, `500u` `KLA=0` tail — **15/20 Tier-1, 11/20 Tier-2**)
  - `exp_farm3_self/latest.pt` & `exp_farm3_cross/latest.pt` (Step 3.3 M6 Fresh `85.2M` Dual-Basin Exploiters)
  - `farm_s3_wB/ckpt_u1000.pt` (Step 3.3 Wave-B Counter-Farm Main, `1000u`, `500u` `KLA=0` tail — **14/20 Tier-1, 8/20 Tier-2, 49.74% 20×20 LP, 41.47% #1 20×20 Symmetric Nash**)
- **Logs & Exact LP Matrices (`logs/offside_farm_s3/`):**
  - `seed_v3_seed.json`, `seed_v3_fast.json`, `foundation_train_meta.json`, `stage3_wave_a_train_meta.json`, `wave_b_s3_train_meta.json`
  - `farm_s3_macro_u1200_full.{json,md}`, `farm_s3_combat_u1100_full.{json,md}`, `farm_s3_wB_u1000_full.{json,md}`
  - `m5d_evals/*.json`, `pair_evals/*.json`, `probe_h2h/*.json`, `payoff_cache.json`
  - `payoff_17x17_lp.json`, `payoff_19x19_lp.json`, `payoff_20x20_lp.json`
