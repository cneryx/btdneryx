# Offside-Only Farming Stage 6 — Final Graduation Campaign Report

**Date (UTC):** 2026-12-28  
**Campaign Scope:** 100% Offside-Only (`data/maps/offside.toml`), `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`, `--search-every 0`, `--wait1-only` (with automatic `set_wait1_only_split(True, False)` verified on every mixed league), `--disable-reserve`, strict `500u` `KLA=0.0, shaping=0.0` pure-RL tails on every Stage-6 main.  
**Verified Environment Provenance:** `sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`, `V5_MASK_VERSION = v5-mask-2026.5-tgt1.5s-ace2s-24sends`.  
**Orchestrator:** [`scripts/run_offside_farm_stage6.py`](../scripts/run_offside_farm_stage6.py)  
**Final Disk Free (`C:`):** `40.83 GB` (intermediate `ckpt_u500.pt` pruned; `ckpt_u250.pt`, `ckpt_u750.pt`, and `latest.pt` preserved for all Stage-6 mains and `latest.pt` for all Stage-6 exploiters).

---

## 1. Executive Summary & Honest Graduation Verdict

### Final Graduation Verdict: **`NOT_GRADUATED`**

Per the strict graduation rules, **`logs/offside_farm_s6/deploy_bundle_offside_farm.json` was NOT emitted.**

Stage 6 delivered **historic combat and equilibrium breakthroughs** for Offside Farming — setting new all-time records on Frozen Tier-1 (`18/20`), Frozen Tier-2 (`14/20`), M4 0-Farm V5 Gauntlet (`88.54%` @ `99.97%` farmed), 10-Bot Gauntlet (`99.45%`), shattering the Stage-5 `0%` full-game wall against `exp_farm5_cross` (`79.12%` WR on `farm_s6_wB`), and driving the pre-M6 **`35×35` Exact LP (`595/595`)** all the way down to **`51.07%` with `100.00%` Stage-6 Farming Share** (a `-36.16 pp` drop in 100% Farming-Only LP from Stage 5's `87.23%`).

However, Stage 6 honestly failed both strict Graduation Pillars for two clear, actionable root causes:

| Graduation Pillar | Requirement | Stage-6 Best / Actual | Status |
| :--- | :--- | :--- | :---: |
| **Pillar 1 — Single Pure-RL Farming Main** | `>= 19/20` Tier-1, `M4 >= 68%` @ `>= 98%` farmed, `M5 >= 68%/88%`, `M5d >= 80%/78%`, `pre20_P2 <= 0.50/g`, `\|tail drift\| <= 15%` | Best: `farm_s6_aggro_macro` **`18/20` Tier-1**, `M4 = 86.65%` @ `100.0%` farmed, `M5 = 59.25%/77.50%`, `M5d = 82.50%/80.00%`, `pre20_P2 = 3.01/g`, tail `+22.05%` (upward); `farm_s6_anti_rush` **`17/20` Tier-1**, `14/20` Tier-2, `M4 = 88.54%`, `M5 = 68.50%/87.00%`, `pre20_P2 = 2.29/g`, tail `+9.71%` | **FAIL** |
| **Pillar 2 — Fresh `85.2M` Dual-Basin M6 Audit** | `max(self, cross) <= 68.0%` (Gold), `<= 75.0%` (Prod), or `<= 82.0%` + `All37 LP <= 53.0%` + `Deploy37 LP <= 58.0%` (Conditional) | Against `PURE_FARMING_ONLY` `final_deploy_portfolio_s6.json`: `exp_farm6_self` **`84.88%`** (`CI95=[82.97, 86.80]%`), `exp_farm6_cross` **`99.80%`** (`CI95=[99.55, 99.96]%`); `37×37` All-Main LP **`61.75%`**, `>=65%`-Farm LP **`64.19%`**, `100%` Farming-Only LP **`84.33%`** | **FAIL** |

---

## 2. Step 6.0 — Lossless Setup, `wait1_only` Split, V4 Pool & Fork Curriculums

- **Lossless `32×32` Import (`496/496` Pairs):** All `496/496` verified `400g` paired-seed mirrored Offside pairs were imported from `logs/offside_farm_s5/payoff_cache.json` into `logs/offside_farm_s6/payoff_cache.json` with zero recompute, and all 32 baseline policies were NTFS-hardlinked into `checkpoints_offside_farm_s6/league_32/`.
- **7-Model `v4_sparring_pool_s6`:** Populated via NTFS hardlinks (`c3_t128_fork25.pt`, `c3_t256_fork25.pt`, `exp_macro.pt`, `exp_v4_vs_v5_3c.pt`, `s2_stage2_unlocked.pt`, `v4_champ_v3.pt`, `v4_macro_v1.pt`).
- **Fork Stage Curriculums (all validated via `ForkStageScheduler.from_json`):**
  - `logs/offside_farm_s6/fork_stages_flagship.json`: 50/50 mix of `offside_v2026_4_r16_28_train.btdbarch` + `offside_v2026_5_r18_28_brf_gz_train.btdbarch`, annealing `0.30 -> 0.20` (`u0..u250`) and held at `0.20` through `u750`.
  - `logs/offside_farm_s6/fork_stages_antirush.json`: 3-archive equal mix (`offside_v2026_5_r12_14_antirush_train.btdbarch` + `v2026_4` + `v2026_5`), annealing `0.35 -> 0.25` (`u0..u250`) and held at `0.25` through `u750`.
  - `logs/offside_farm_s6/fork_stages_wB.json`: 3-archive equal mix (`antirush` + `v2026_4` + `v2026_5`), annealing `0.30 -> 0.20` (`u0..u250`) and held at `0.20` through `u750`.
- **Automatic `wait1_only` Split Verification:** Every single mixed-league training log (`farm_s6_aggro_macro.log`, `farm_s6_anti_rush.log`, `farm_s6_wB.log`, `exp_farm6a_self.log`, `exp_farm6a_cross.log`) logged and verified:
  - `[wait1_only] split=(p0=True, p1=False) active` (unlobotomizing all 10 `wait1_only=False` R14/R16/R17 opponents during training while keeping P0 and SelfPlay P1 strictly `wait1_only=True`).

---

## 3. Training Trajectories & Pure-RL Tail Stability (`u250 -> u750`, `KLA=0.0, shaping=0.0`)

Every Stage-6 main trained `750u` (`N=512, T=256`, `--mode 31`, `--shaping 0.0`, `--sim2real`, `--wait1-only`, `--disable-reserve`) with KL annealing to `0.0` at `u250` followed by a strict **`500u` pure-RL tail** (`u250..u750`).

| Main Policy | Ckpt | Fast Gate | EarlyFarm% | Max 2-0+/g | ConvRatio | 1st 2-0 R | Peak 3-0+ R18+ | `pre20_P2/g` | `subBrf_P2/g` | DfaRef WR% | R13 WR% | Fast M4 WR% | Fast M5 WR% |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `farm_s6_aggro_macro` | `u250` | 9/11 | 88.56% | 1.474 | 0.591 | 7.73R | 0.513 | 3.1200 | 4.4400 | 98.0% | 96.0% | 88.00% | 70.5% |
| `farm_s6_aggro_macro` | **`u750`** | **10/11** | **95.67%** | **1.799** (`+22.05%`) | 0.607 | **7.40R** | 0.493 | 3.0100 | 4.5700 | **99.0%** | **96.0%** | **93.25%** | **70.0%** |
| `farm_s6_anti_rush` | `u250` | 10/11 | 99.00% | 1.359 | 0.667 | 8.47R | 0.531 | 2.2400 | 3.2900 | 94.0% | 99.0% | 77.00% | 73.0% |
| `farm_s6_anti_rush` | **`u750`** | **10/11** | **86.11%** | **1.491** (`+9.71%`) | **0.769** | **7.97R** | **0.636** | **2.2900** | **3.7400** | **99.0%** | **95.0%** | **88.25%** | 66.0% |
| `farm_s6_wB` | `u250` | 10/11 | 94.33% | 1.567 | 0.625 | 7.28R | 0.553 | 3.9600 | 5.3100 | 92.0% | 94.0% | 77.75% | 52.0% |
| `farm_s6_wB` | **`u750`** | **11/11** | **100.00%** | **1.636** (`+4.40%`) | **0.735** | **7.20R** | 0.473 | 3.1800 | 4.3300 | **97.0%** | **96.0%** | **82.50%** | 61.0% |

### Key `100g` Mirrored Training Probes at `u750` (`W-D-L`, `(W+0.5D)/N`, Paired 95% CI, `seat_skew_pp`)

- **`farm_s6_aggro_macro` (`u750`)**:
  - vs `exp_farm5_self`: `51-0-49` (**51.00%**, `CI95=[42.0, 60.0]%`, `skew=+14.00pp`)
  - vs `exp_farm5_cross`: `0-0-100` (**0.00%**, `CI95=[0.0, 0.0]%`, `skew=+0.00pp`)
  - vs `r17_s1_gen`: `83-0-17` (**83.00%**, `CI95=[76.0, 89.0]%`, `skew=-6.00pp`)
  - vs `r16_s6_counter_b`: `68-0-32` (**68.00%**, `CI95=[59.0, 77.0]%`, `skew=+8.00pp`)
  - vs `farm_s5_aggro_tempo`: `66-0-34` (**66.00%**, `CI95=[55.0, 77.0]%`, `skew=+0.00pp`)
- **`farm_s6_anti_rush` (`u750`)**:
  - vs `exp_farm5_cross`: `22-0-78` (**22.00%**, `CI95=[14.0, 31.0]%`, `skew=+0.00pp`) — *broke Stage-5 `0%` full-game wall via R12-14 Anti-Rush fork archive*
  - vs `exp_farm5_self`: `34-0-66` (**34.00%**, `CI95=[26.0, 42.0]%`, `skew=-4.00pp`)
  - vs `r16_s6_counter_b`: `78-0-22` (**78.00%**, `CI95=[69.0, 86.0]%`, `skew=+16.00pp`)
  - vs `r17_s1_gen`: `85-0-15` (**85.00%**, `CI95=[78.0, 91.0]%`, `skew=-2.00pp`)
  - vs `farm_s6_aggro_macro`: `49-0-51` (**49.00%**, `CI95=[41.0, 57.0]%`, `skew=+10.00pp`)
- **`farm_s6_wB` (`u750`)**:
  - vs `exp_farm6a_self`: `49-0-51` (**49.00%**, `CI95=[38.0, 60.0]%`, `skew=-2.00pp`)
  - vs `exp_farm6a_cross`: `81-0-19` (**81.00%**, `CI95=[73.0, 88.0]%`, `skew=+10.00pp`)
  - vs `exp_farm5_self`: `47-0-53` (**47.00%**, `CI95=[37.0, 57.0]%`, `skew=-18.00pp`)
  - vs `exp_farm5_cross`: `87-0-13` (**87.00%**, `CI95=[81.0, 93.0]%`, `skew=-2.00pp`)
  - vs `r16_s6_counter_b`: `89-0-11` (**89.00%**, `CI95=[82.0, 95.0]%`, `skew=-2.00pp`)

**Critical Finding on `pre20_P2/g`:** Notice `Max 2-0+` actually **increased** during the `500u` `KLA=0` pure-RL tail on ALL THREE mains (`+22.05%`, `+9.71%`, `+4.40%`), confirming authentic pure-RL farming stability. However, `pre20_P2/g` stayed at `2.29–3.18/g` instead of dropping below `0.50/g`, because `--kl-anchor-mask-subbrf-farm-p2` masks out the KL penalty on sub-BRF Farm P2 actions rather than actively penalizing pre-existing `0-1`/`1-1` UpgradeP2 logits inherited from `farm_s5_aggro_tempo` (`2.96/g`). Only `farm_s6_anti_rush` — which anchored to `0-1`-free `farm_s5_macro` — showed a meaningful drop (`2.96 -> 2.29/g`).

---

## 4. Official Frozen `--tier full` & `M5d` Stress Audits (All 3 Stage-6 Mains)

### 4.1 Summary Scorecard vs Stage-5 Best (`farm_s5_aggro_tempo`)

| Metric | Tier-1 Threshold | Stage-5 Best (`farm_s5_aggro_tempo`) | `farm_s6_aggro_macro` (`u750`) | `farm_s6_anti_rush` (`u750`) | `farm_s6_wB` (`u750`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Frozen Tier-1 PASS** | `>= 19/20` (Pillar 1) | `16 / 20` | **`18 / 20`** | `17 / 20` | `16 / 20` |
| **Frozen Tier-2 STRETCH** | — | — | `13 / 20` | **`14 / 20`** | `12 / 20` |
| **M1 EarlyFarm% (`<= R5`)** | `>= 75.0%` | PASS | `94.28%` | `85.30%` | **`99.90%`** |
| **M1 Farm% (any)** | `>= 85.0%` | PASS | `100.00%` | `99.98%` | `100.00%` |
| **M1 Max 2-0+ Plantations/g** | `>= 1.80` | `1.681` (FAIL) | **`1.804`** (**PASS**) | `1.522` (FAIL) | `1.674` (FAIL) |
| **M1 ConvRatio** | `>= 0.70` | `0.629` (FAIL) | `0.605` (FAIL) | `0.663` (FAIL) | **`0.680`** (FAIL) |
| **M1 UpgFarmP1/g** | `>= 3.50` | PASS | **`5.525`** | `4.881` | `4.896` |
| **M1 Mean 1st 2-0 Round (R8+)** | `<= 8.50R` | `8.77R` (FAIL) | **`7.66R`** (**PASS**) | `8.37R` (**PASS**) | **`7.48R`** (**PASS**) |
| **M1 Peak 3-0+ Republics/g \| R18+** | `>= 0.80` | `0.393` (FAIL) | `0.344` (FAIL) | **`0.514`** (FAIL) | `0.318` (FAIL) |
| **M1 Farm-Sell-to-Defend%** | — | — | `91.13%` | `94.34%` | **`95.33%`** |
| **M2 DfaRef (`400g`)** | `>= 75.0%` | PASS | **`397-0-3` (`99.25%`)** | `392-0-8` (`98.00%`) | `389-0-11` (`97.25%`) |
| **M2 R13Punisher (`400g`)** | `>= 75.0%` | PASS | **`395-0-5` (`98.75%`)** | `383-0-17` (`95.75%`) | `387-0-13` (`96.75%`) |
| **M2 10-Bot Macro (`2000g`)** | `>= 90.0%` | PASS | `98.80%` (Worst: Greedy `96.0%`) | `98.35%` (Worst: NFM `95.0%`) | **`99.45%`** (Worst: Greedy `97.5%`) |
| **M3a True V4 Farmers (`1200g`)** | `>= 65.0%` | PASS | **`99.08%`** | `98.83%` | **`99.08%`** |
| **M3b 0-Farm V4 Rushers (`1600g`)** | `>= 60.0%` | PASS | **`97.69%`** (`skew 0.71pp`) | `93.94%` (`skew 1.07pp`) | `96.81%` (`skew 1.00pp`) |
| **M4 10-Member 0-Farm V5 (`4000g`)** | `>= 50.0%` (`P1 >= 68%`) | ~66.9% | **`86.65%`** (`3465-2-533`) | **`88.54%`** (`3539-3-457`) | **`82.49%`** (`3297-3-699`) |
| **M4 Farmed Rate (`2-0+ >= 1`)** | `>= 65.0%` (`P1 >= 98%`) | — | **`100.00%`** | **`99.97%`** | **`99.97%`** |
| **M4 Max `\|seat_skew_pp\|`** | `<= 8.0pp` | PASS | **`5.00pp`** | `5.50pp` | `8.00pp` |
| **M5 Fork vs `v5_randlock` (`400g`)** | `>= 55.0%` (`P1 >= 68%`) | PASS | `237-0-163` (`59.25%`, `skew +1.50pp`) | **`274-0-126` (`68.50%`, `skew +3.00pp`)** | `218-1-181` (`54.62%`, `skew -4.75pp`) |
| **M5 Fork vs `c3_t256` (`400g`)** | `>= 60.0%` (`P1 >= 88%`) | PASS | `310-0-90` (`77.50%`, `skew -1.00pp`) | **`348-0-52` (`87.00%`, `skew +4.00pp`)** | `258-0-142` (`64.50%`, `skew +3.00pp`) |
| **M5d BRF+ZOMG vs DfaRef (`200g`)** | `P1 >= 80.0%` | — | `165-0-35` (**82.50%**, `CI95=[77.0, 87.5]%`, `skew -7.00pp`) | **`171-0-29` (`85.50%`, `CI95=[80.5, 90.5]%`, `skew -3.00pp`)** | `147-0-53` (`73.50%`, `CI95=[67.0, 80.0]%`, `skew -9.00pp`) |
| **M5d BRF+ZOMG vs GM (`200g`)** | `P1 >= 78.0%` | — | **`160-0-40` (`80.00%`, `CI95=[75.0, 85.0]%`, `skew +8.00pp`)** | `152-0-48` (`76.00%`, `CI95=[70.0, 81.5]%`, `skew +6.00pp`) | `157-1-42` (`78.75%`, `CI95=[73.0, 84.5]%`, `skew +1.50pp`) |

### 4.2 Detailed M4 10-Member 0-Farm V5 Gauntlet (`400g` Mirrored Each)

| M4 Opponent | `farm_s6_aggro_macro` (`W-D-L`, WR%, CI95, Skew) | `farm_s6_anti_rush` (`W-D-L`, WR%, CI95, Skew) | `farm_s6_wB` (`W-D-L`, WR%, CI95, Skew) |
| :--- | :--- | :--- | :--- |
| `exp_r17a_self` | `379-0-21` (**94.75%**, `[92.5, 96.8]`, `-0.50pp`) | `356-0-44` (**89.00%**, `[85.8, 92.0]`, `-5.00pp`) | `399-0-1` (**99.75%**, `[99.2, 100.0]`, `-0.50pp`) |
| `exp_r17a_cross` | `386-0-14` (**96.50%**, `[94.5, 98.2]`, `-1.00pp`) | `385-0-15` (**96.25%**, `[94.2, 98.0]`, `+1.50pp`) | `359-0-41` (**89.75%**, `[86.8, 92.8]`, `+1.50pp`) |
| `r17_s4_jugg_macro` | `371-0-29` (**92.75%**, `[90.0, 95.2]`, `+3.50pp`) | `381-0-19` (**95.25%**, `[93.0, 97.2]`, `-2.50pp`) | `394-0-6` (**98.50%**, `[97.2, 99.5]`, `+0.00pp`) |
| `r17_s2_jugg_def` | `372-0-28` (**93.00%**, `[90.2, 95.5]`, `-1.00pp`) | `353-0-47` (**88.25%**, `[84.8, 91.5]`, `-5.50pp`) | `396-0-4` (**99.00%**, `[98.0, 99.8]`, `+1.00pp`) |
| `r17_s1_gen` | `291-0-109` (**72.75%**, `[68.2, 77.0]`, `-0.50pp`) | `355-0-45` (**88.75%**, `[85.5, 91.8]`, `+3.50pp`) | `231-1-168` (**57.88%**, `[53.1, 62.5]`, `-1.25pp`) |
| `r17_s3_tempo_jugg` | `324-0-76` (**81.00%**, `[77.0, 84.8]`, `+5.00pp`) | `358-0-42` (**89.50%**, `[86.8, 92.2]`, `+4.00pp`) | `168-0-232` (**42.00%**, `[37.5, 46.5]`, `+8.00pp`) |
| `exp_r16_self` | `344-1-55` (**86.12%**, `[82.8, 89.5]`, `+0.75pp`) | `358-0-42` (**89.50%**, `[86.8, 92.2]`, `+5.00pp`) | `308-0-92` (**77.00%**, `[72.8, 81.0]`, `-1.00pp`) |
| `r16_s6_counter_b` | `296-0-104` (**74.00%**, `[69.5, 78.2]`, `+0.00pp`) | `312-0-88` (**78.00%**, `[73.5, 82.2]`, `+3.00pp`) | `331-0-69` (**82.75%**, `[79.0, 86.2]`, `+1.50pp`) |
| `r16_s1_gen` | `330-1-69` (**82.62%**, `[78.8, 86.4]`, `+0.75pp`) | `373-1-26` (**93.38%**, `[91.0, 95.6]`, `-3.25pp`) | `319-2-79` (**80.00%**, `[76.1, 83.5]`, `+1.50pp`) |
| `r14_s2_jugg` | `372-0-28` (**93.00%**, `[90.5, 95.2]`, `+1.00pp`) | `309-2-89` (**77.50%**, `[73.2, 81.5]`, `+2.00pp`) | `393-0-7` (**98.25%**, `[96.8, 99.5]`, `-0.50pp`) |
| **M4 Pooled Mean** | **`86.65%`** (`100.0%` farmed) | **`88.54%`** (`99.97%` farmed) | **`82.49%`** (`99.97%` farmed) |

---

## 5. Exact LP Progression (`32×32 -> 34×34 -> 35×35 -> 37×37`) & Round-1.5 / Final M6 Audits

### 5.1 Complete Exact LP Trajectory (All Three LPs Reported Transparently)

| Matrix (Pairs) | All-Main Exact LP (Worst Attacker, `eff_sup`, FarmShare) | Constrained `>=65%`-Farm LP (`eff_sup`, FarmShare) | `100%` Farming-Only LP (Worst Attacker, `eff_sup`) |
| :--- | :--- | :--- | :--- |
| **Stage-5 `32×32`** (`496/496`) | `56.81%` (`exp_farm5_self`, `2.49`, `49.91%` Farm) | — | `87.23%` (`exp_farm5_self`, `1.59`) |
| **Stage-6 Wave-A `34×34`** (`561/561`) | `58.93%` (`exp_farm2_cross`, `2.20`, **`68.19%` S6 Farm**) | `58.93%` (`2.20`, `68.19%` — *zero penalty*) | **`72.68%`** (`exp_farm2_cross`, `2.68`, `-14.55pp`) |
| **Stage-6 Wave-B `35×35`** (`595/595`) | **`51.07%`** (`exp_farm5_self`, `2.35`, **`100.00%` S6 Farm**) | **`51.07%`** (`2.35`, **`100.00%` S6 Farm**) | **`51.07%`** (`farm_s6_anti_rush`, `2.35`, **`-36.16pp`**) |
| **Stage-6 Post-M6 `37×37`** (`666/666`) | **`61.75%`** (`exp_farm6_self`, `3.06`, **`60.53%` S6 Farm**) | **`64.19%`** (`3.45`, `65.00%` Farm) | **`84.33%`** (`exp_farm6_cross`, `1.49`, `-2.90pp` vs S5) |

**Exact `37×37` LP Support Breakdown:**
- **All-Main `37×37` (`61.75%`, `eff_sup=3.06`, `60.53%` Stage-6 Farm):** `r16_s6_counter_b=37.91%`, `farm_s6_anti_rush=30.84%`, `farm_s6_wB=29.69%`, `r17_s3_tempo_jugg=1.56%`. Dual Attackers: `farm_s6_anti_rush=45.47%`, `exp_farm6_self=34.98%`, `farm_s6_wB=19.50%`, `exp_farm6_cross=0.05%`.
- **Constrained `>=65%`-Farm `37×37` (`64.19%`, `eff_sup=3.45`, `65.00%` Farm):** `farm_s6_anti_rush=37.98%`, `r16_s6_counter_b=32.70%`, `farm_s6_wB=16.57%`, `farm_s4_macro=10.44%`, `r17_s3_tempo_jugg=2.30%`.
- **`100%` Farming-Only `37×37` (`84.33%`, `eff_sup=1.49`):** `farm_s4_macro=79.73%`, `farm_s6_wB=19.01%`, `farm_s4_wB=1.25%`.

### 5.2 Step 6.4 Round-1.5 Mini-Exploiters (`2 × 350u`, `--mode 28`, `--pfsp-k-sim 5`)

- **Portfolio (`r1_deploy_portfolio.json` on `34×34`):** `MAJORITY_FARMING_NASH`, `FarmShare=65.73%`, `eff_sup=3.200`, `max_w=32.25%`, `LP=60.13%` (`r16_s6_counter_b=32.25%`, `farm_s6_aggro_macro=32.25%`, `farm_s6_anti_rush=32.25%`, `r17_s1_gen=2.02%`, `farm_s5_aggro_tempo=1.24%`; 32-baseline ortho `mean_r=+0.129`, `mean|r|=0.412`).
- **`exp_farm6a_self`** (`init=farm_s6_aggro_macro`, `healthy=True`, `split=True`, `final=82.3%`, `avgR=22.5`): Weighted Mixture WR = **`82.90%`** (`CI95=[80.6, 85.1]%`):
  - vs `r17_s1_gen`: `235-2-163` (`59.00%`, `skew=+4.00pp`); vs `r16_s6_counter_b`: `332-0-68` (`83.00%`, `skew=-4.00pp`); vs `farm_s5_aggro_tempo`: `338-0-62` (`84.50%`, `skew=-4.00pp`); vs `farm_s6_aggro_macro`: `333-0-67` (`83.25%`, `skew=-1.50pp`); vs `farm_s6_anti_rush`: `335-1-64` (`83.88%`, `skew=-0.75pp`).
- **`exp_farm6a_cross`** (`init=exp_farm5_cross`, `healthy=True`, `split=True`, `final=87.5%`, `avgR=14.1`): Weighted Mixture WR = **`96.65%`** (`CI95=[95.9, 97.3]%`):
  - vs `r17_s1_gen`: `77-0-323` (**`19.25%`**, `skew=-4.50pp` — `r17_s1_gen` dominated `80.75%`); vs `r16_s6_counter_b`: `390-0-10` (`97.50%`, `skew=-1.00pp`); vs `farm_s5_aggro_tempo`: `393-0-7` (`98.25%`, `skew=+0.50pp`); vs `farm_s6_aggro_macro`: `395-0-5` (`98.75%`, `skew=+0.50pp`); vs `farm_s6_anti_rush`: `394-0-6` (`98.50%`, `skew=-1.00pp`).

### 5.3 Step 6.6 Final Fresh `85.2M` (`2 × 650u`, `--mode 28`, `--pfsp-k-sim 5`) Dual-Basin M6 Audit

Because `100%` Farming-Only `35×35` Exact LP reached **`51.07%` (`<= 58.0%`)**, Step 6.6 constructed a **`PURE_FARMING_ONLY` (`100.00%` Farming Share)** final deploy portfolio (`logs/offside_farm_s6/final_deploy_portfolio_s6.json`):

- **Members (`N=4`, `eff_sup=3.459`, `max_w=35.00%`, `35×35` LP = `58.60%`):**
  - `farm_s6_wB`: `35.00%`
  - `farm_s6_anti_rush`: `34.76%`
  - `farm_s6_aggro_macro`: `15.73%`
  - `farm_s1_macro`: `14.51%`
- **Pairwise Correlation Matrix `r` across 32 Baselines (`mean_r=+0.404`, `min_r=+0.222`, `max_r=+0.711`):**
  - `farm_s6_wB` vs `farm_s6_anti_rush`: `+0.325` | `farm_s6_wB` vs `farm_s6_aggro_macro`: `+0.527` | `farm_s6_wB` vs `farm_s1_macro`: `+0.222`
  - `farm_s6_anti_rush` vs `farm_s6_aggro_macro`: `+0.711` | `farm_s6_anti_rush` vs `farm_s1_macro`: `+0.354` | `farm_s6_aggro_macro` vs `farm_s1_macro`: `+0.284`

| Fresh `85.2M` Exploiter (`650u`) | Init From | Hygiene | Weighted Mixture WR% | Paired 95% CI | vs `farm_s6_wB` (`400g`) | vs `farm_s6_anti_rush` (`400g`) | vs `farm_s6_aggro_macro` (`400g`) | vs `farm_s1_macro` (`400g`) |
| :--- | :--- | :---: | ---: | :---: | :--- | :--- | :--- | :--- |
| **`exp_farm6_self`** | `farm_s6_wB` | `healthy=True` (`u100=83.4%`, `peak=96.4%`, `final=89.6%`, `avgR=22.5`) | **`84.88%`** | `[82.97, 86.80]%` | `325-0-75` (`81.25%`, `skew +3.50pp`) | `338-0-62` (`84.50%`, `skew -4.00pp`) | `325-0-75` (`81.25%`, `skew -2.50pp`) | `394-0-6` (`98.50%`, `skew +1.00pp`) |
| **`exp_farm6_cross`** | `exp_farm2_cross` (`58.60%` EV) | `healthy=True` (`u100=84.7%`, `peak=99.2%`, `final=98.6%`, `avgR=13.9`) | **`99.80%`** | `[99.55, 99.96]%` | `399-0-1` (`99.75%`, `skew -0.50pp`) | `400-0-0` (`100.00%`, `skew +0.00pp`) | `397-0-3` (`99.25%`, `skew +0.50pp`) | `400-0-0` (`100.00%`, `skew +0.00pp`) |

### 5.4 Key `400g` Cross-Check Matchups in `37×37` Matrix

| Matchup (`A vs B`) | `W-D-L` | Score `(W+0.5D)/N` | Paired 95% CI | `seat_skew_pp` | Avg Round |
| :--- | :---: | ---: | :---: | ---: | ---: |
| `farm_s6_wB` vs `exp_farm5_cross` | `316-1-83` | **79.12%** | `[75.1, 83.0]%` | `-2.75pp` | `14.0` |
| `farm_s6_wB` vs `exp_farm5_self` | `203-0-197` | **50.75%** | `[45.8, 55.5]%` | `-0.50pp` | `29.2` |
| `farm_s6_wB` vs `farm_s6_aggro_macro` | `229-0-171` | **57.25%** | `[52.0, 62.3]%` | `-8.50pp` | `27.7` |
| `farm_s6_anti_rush` vs `farm_s6_wB` | `207-0-193` | **51.75%** | `[47.0, 56.5]%` | `+4.50pp` | `26.1` |
| `r16_s6_counter_b` vs `exp_farm6_cross` | `389-0-11` | **97.25%** | `[95.5, 98.8]%` | `-0.50pp` | `13.0` |
| `r16_s6_counter_b` vs `exp_farm6_self` | `284-0-116` | **71.00%** | `[66.8, 75.2]%` | `-3.00pp` | `15.8` |
| `r17_s1_gen` vs `exp_farm6_cross` | `358-1-41` | **89.62%** | `[86.5, 92.5]%` | `+1.75pp` | `14.2` |
| `r17_s1_gen` vs `exp_farm6_self` | `257-3-140` | **64.62%** | `[59.9, 69.4]%` | `-1.25pp` | `18.9` |
| `exp_farm5_cross` vs `exp_farm6_cross` | `390-0-10` | **97.50%** | `[96.0, 99.0]%` | `-2.00pp` | `13.0` |

---

## 6. Root-Cause Analysis & Concrete Path to Stage-7 Graduation

1. **Why Pillar 1 Stopped at `18/20` (1 Check Short) + `pre20_P2 = 2.29–3.18/g`:**
   - Initializing from `farm_s5_aggro_tempo` carried over deeply entrenched `0-1`/`1-1` Valuable Bananas logits (`pre20_P2 = 2.96/g`). Masking sub-BRF Farm P2 out of the KL loss (`--kl-anchor-mask-subbrf-farm-p2`) removes anchoring pressure *without* introducing a negative gradient against `0-1`/`1-1`, so `pre20_P2` stayed high (`3.01/g` on `aggro_macro`, `3.18/g` on `wB`) and suppressed `ConvRatio` (`0.605–0.680` vs `>= 0.70`) and `Peak 3-0+ R18+` (`0.318–0.514` vs `>= 0.80`).
   - **Fix:** Either anchor/init from a `0-1`-free teacher/seed with strong `3-0` Republic depth (`Peak 3-0+ >= 1.2`) OR explicitly mask/redirect sub-BRF Farm P2 during KL anchoring (`target_p(UpgP2 | Farm p1<4) = 0`) so `pre20_P2` drops to `< 0.20/g` within `u0..u250` while preserving `farm_s6_aggro_macro`'s `86–88%` M4 combat strength.
2. **Why `PURE_FARMING_ONLY` Triggered Early and Lost to `exp_farm6_cross` (`99.80%`):**
   - `farm_s6_wB` **proved** a Farming agent *can* defend R13 all-outs decisively (`79.12%` vs `exp_farm5_cross`, `81.00%` vs `exp_farm6a_cross`, `96.75%` vs `R13Punisher`).
   - However, `exp_farm6_cross` (initialized from `exp_farm2_cross`) found a distinct R13-R14 rush window (notably losing `10-0-390` to `exp_farm5_cross` and `11-0-389` to `r16_s6_counter_b`) that swept all 4 pure-farming portfolio members (`99.80%`), whereas adding `r16_s6_counter_b` (`97.25%` vs `exp_farm6_cross`, `71.00%` vs `exp_farm6_self`) immediately stabilized the `37×37` All-Main LP to **`61.75%`** (`60.53%` Stage-6 Farming Share).
   - **Fix for Stage 7:**
     1. Harvest an expanded R12-R14 Anti-Rush fork archive covering **both** `exp_farm5_cross` AND `exp_farm6_cross` rush lines (plus `exp_farm6a_cross`), and train a Stage-7 Wave-C farming closer against the exact `37×37` Dual Attacker Mixture (`farm_s6_anti_rush`, `exp_farm6_self`, `farm_s6_wB`, plus `exp_farm6_cross` / `exp_farm5_cross`).
     2. In the deployment portfolio, retain a bounded orthogonal anti-rush anchor (`r16_s6_counter_b` or a dedicated fast-Jugg Farming anti-rush specialist trained on the expanded archive) so a fresh cross-basin exploiter cannot unilaterally sweep all 4–5 members with a single R13 rush timing.

---

## 7. Produced Artifacts

- Orchestrator: [`scripts/run_offside_farm_stage6.py`](../scripts/run_offside_farm_stage6.py)
- Stage-6 Checkpoints (`checkpoints_offside_farm_s6/`):
  - `farm_s6_aggro_macro/{ckpt_u250.pt, ckpt_u750.pt, latest.pt}`
  - `farm_s6_anti_rush/{ckpt_u250.pt, ckpt_u750.pt, latest.pt}`
  - `farm_s6_wB/{ckpt_u250.pt, ckpt_u750.pt, latest.pt}`
  - `exp_farm6a_self/latest.pt`, `exp_farm6a_cross/latest.pt`, `exp_farm6_self/latest.pt`, `exp_farm6_cross/latest.pt`
  - Zero-byte NTFS hardlink pools: `league_32/`, `league_33/`, `league_36/`, `v4_sparring_pool_s6/` (7 V4 models), `m6_r1_deploy_league/`, `m6_final_deploy_league/`
- Logs & Exact LP Matrices (`logs/offside_farm_s6/`):
  - `payoff_cache.json` (`666/666` verified `400g` paired-seed mirrored Offside pairs + `11` R1.5 diagnostic pairs)
  - `payoff_34x34_lp.json`, `payoff_35x35_lp.json`, `payoff_37x37_lp.json`
  - `r1_deploy_portfolio.json`, `final_deploy_portfolio_s6.json`
  - `farm_s6_aggro_macro_u0750_full.{json,md}`, `farm_s6_anti_rush_u0750_full.{json,md}`, `farm_s6_wB_u0750_full.{json,md}`
  - `m5d_evals/*.json`, `pre20_p2_evals/*.json`, `probe_h2h/*.json`, `pair_evals/*.json`
  - `deploy_bundle_offside_farm.json`: **NOT emitted** (honest `NOT_GRADUATED` verdict).
