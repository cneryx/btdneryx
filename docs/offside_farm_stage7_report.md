# Offside-Only Stage-7 Final Graduation Campaign Report

**Date:** `2026-12-29` (UTC)  
**Scope:** 100% Offside-Only (`data/maps/offside.toml`), `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`, `--search-every 0`, `--wait1-only` (automatic `set_wait1_only_split(True, False)` verified in every mixed-league log), `--disable-reserve`, strict `500u` (`u250..u750`) pure-RL tails (`KLA=0.0, beta_subbrf=0.0, conv_steer=0.0, shaping=0.0`) on every Stage-7 main.  
**Simulator Hash (Verified at Startup):** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` (`SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity`, `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends`).  
**Orchestrator:** [`scripts/run_offside_farm_stage7.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_offside_farm_stage7.py)  
**Final Verdict:** **`NOT_GRADUATED`** (Honest gate enforcement; `deploy_bundle_offside_farm.json` intentionally **NOT** emitted).

---

## 1. Executive Summary & Honest Graduation Verdict

Stage 7 achieved major structural breakthroughs across combat strength, self-basin exploitability, and cross-generation dominance — including producing two consecutive strict Condorcet winners (`farm_s7_fortress` on `39×39` and `farm_s7_wB` on `40×40`), cutting fresh `85.2M` self-basin exploitability by **-10.6 pp** (`84.88% -> 74.28%`, `<= 75.0%` production-ready threshold, and only `61.00%`–`68.12%` against Stage-7 farming mains), slashing `100%` All-Farm `42×42` LP by **-20.8 pp** (`84.33% -> 63.56%`), and dropping `pre20_P2` to `0.14–0.50/g` at `u250` under Stage-7.0 surgical regularization.

However, Stage 7 **did not clear both Graduation Pillars** under strict pure-RL tail rules, so the honest verdict is **`NOT_GRADUATED`**:

| Graduation Gate | Requirement | Best Stage-7 Result | Status |
| :--- | :--- | :--- | :---: |
| **Pillar 1 — Frozen Tier-1** | `>= 19 / 20` | `17 / 20` (`farm_s7_flagship`, `farm_s7_fortress`) | **FAIL** |
| **Pillar 1 — M4 0-Farm Gauntlet** | `>= 68%` @ `>= 98%` farmed, `max |skew| <= 8pp` | `86.69%` @ `100.0%` farmed (`skew=8.0pp`, `fortress`); `84.42%` (`skew=7.0pp`, `flagship`) | **PASS** |
| **Pillar 1 — M5 Late-Game Forks** | `>= 68%` (`v5_randlock`) / `>= 88%` (`c3_t256`) | `67.50% / 87.88%` (`farm_s7_flagship`, `-0.50pp / -0.12pp` short) | **FAIL** |
| **Pillar 1 — M5d Bot Forks (200g)** | `>= 80%` (`DfaRef`) / `>= 78%` (`Grandmaster`) | `80.50% / 78.75%` (`farm_s7_wB`); `86.50% / 75.50%` (`flagship`) | **PASS** (`wB`) |
| **Pillar 1 — `pre20_P2` Pure-RL Tail (`u750`)** | `<= 0.50 / g` | `1.77/g` (`flagship`), `2.13/g` (`wB`), `2.47/g` (`fortress`) *(was `0.14–0.50/g` at `u250`!)* | **FAIL** |
| **Pillar 1 — `tail_max20_drift` (`u250->u750`)** | `>= -15.0%` | `-5.31%` (`wB`), `-13.99%` (`flagship`), `-23.00%` (`fortress`) | **PASS** (`flagship`, `wB`) |
| **Pillar 2 — M6 Self-Basin (`exp_farm7_self`, 650u)** | `<= 75.0%` (Prod) / `<= 68.0%` (Gold) | **`74.28%`** (`CI95=[72.2, 76.4]%`, `healthy=True`, `split=True`) | **PASS (Prod)** |
| **Pillar 2 — M6 Cross-Basin (`exp_farm7_cross`, 650u)** | `<= 75.0%` (Prod) / `<= 82.0%` (Cond) | **`97.51%`** (`CI95=[96.7, 98.3]%`, `healthy=True`, `split=True`) | **FAIL** |
| **Exact `42×42` LP (`861/861`)** | All-42 `<= 53.0%` & Deploy-42 `<= 58.0%` (Cond) | All-Main `58.49%` / Vetted `>=65%`-Farm `69.70%` | **FAIL** |
| **Deploy Bundle Emission** | Emit ONLY if Graduated | **NOT emitted** (strictly withheld) | **ENFORCED** |

---

## 2. Step 7.0 — Lossless `37×37` Import & Fork Curriculums

- **Lossless Cache Import:** Imported all **`666 / 666`** verified `400g` paired-seed mirrored Offside H2H pairs from [`logs/offside_farm_s6/payoff_cache.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s6/payoff_cache.json) into [`logs/offside_farm_s7/payoff_cache.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s7/payoff_cache.json) with zero recompute.
- **Zero-Byte Hardlinks:** Hardlinked all 37 agents into `checkpoints_offside_farm_s7/league_37/` and reused the 7-model `checkpoints_offside_farm_s6/v4_sparring_pool_s6/`.
- **Validated Fork Curriculums (`ForkStageScheduler.from_json`):**
  - [`fork_stages_s7_flagship.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s7/fork_stages_s7_flagship.json): `55%` `v2026_4_r16_28_train` + `30%` `v2026_5_r18_28_brf_gz_train` + `15%` `v2026_7_r12_14_antirush_train` (`prob 0.35 -> 0.25` over `u0..u250`, held `0.25` through `u750`).
  - [`fork_stages_s7_fortress.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s7/fork_stages_s7_fortress.json): `50%` `v2026_7_r12_14_antirush_train` + `25%` `v2026_4` + `25%` `v2026_5` (`prob 0.35 -> 0.25` over `u0..u250`, held `0.25` through `u750`).
  - [`fork_stages_s7_wB.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s7/fork_stages_s7_wB.json): equal 3-way mix (`1/3` each; `prob 0.30 -> 0.20` over `u0..u250`, held `0.20` through `u750`).

---

## 3. Stage-7 Main Training, `subP2=` Verification & Pure-RL Tail Dynamics (`u250 -> u750`)

Every Stage-7 main ran `750u` (`N=512, T=256`, `critic-warmup-updates=20`, `lr 9e-5 -> 2.5e-5`, `ent 0.0020 -> 0.0004`, `clip=0.15`, `gamma=1.0`, `gae_lambda=0.998`, `shaping=0.0`), with `[wait1_only] split=(p0=True, p1=False) active` verified in all three training logs and exact zero `subP2`/`KLA`/`conv_steer` across all `500u` (`u251..u750`) pure-RL tails.

### 3.1 `subP2=` Complementary-NLL Trajectory (`u30..u240`) & `pre20_P2` Rollout Audit (`100g` vs DfaRef)

| Stage-7 Main | `mode` | `wait1_only` Split | `subP2` (`u30 -> min -> u240`) | `subP2` After `u250` | `pre20_P2` @ `u250` | `pre20_P2` @ `u750` | `Max20+` Drift (`u250->u750`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`farm_s7_flagship`** | `30` | Verified (`27T/10F`) | `0.0097 -> 0.0033@u150 -> 0.0062` | `0` hits (clean) | **`0.5000/g`** | `1.7700/g` | `1.651 -> 1.420` (**`-13.99%`**) |
| **`farm_s7_fortress`** | `31` | Verified (`28T/10F`) | `0.0082 -> 0.0030@u240 -> 0.0030` | `0` hits (clean) | **`0.1400/g`** | `2.4700/g` | `1.887 -> 1.453` (`-23.00%`) |
| **`farm_s7_wB`** | `31` | Verified (`31T/10F`) | `0.0074 -> 0.0024@u200 -> 0.0026` | `0` hits (clean) | **`0.4400/g`** | `2.1300/g` | `1.356 -> 1.284` (**`-5.31%`**) |

> [!IMPORTANT]
> **Key Scientific Finding — Pure-RL Rebound of Sub-BRF P2 Banana Farming:**  
> Stage-7.0 surgical regularization (`--kl-anchor-subbrf-p2-beta 0.12–0.15`, `--kl-anchor-mask-subbrf-farm-p2`, `--kl-anchor-farm-conv-steer 0.6–1.0`, `--kl-anchor-farm-p1-bonus 1.0–1.5`) worked **exactly as engineered during `u21..u250`**: `subP2` fell ~3× and `pre20_P2` dropped from Stage-6's `2.29–3.18/g` all the way down to **`0.14–0.50/g`** at `u250`.  
> However, once all regularization decayed to exact `0.0` for the mandatory `500u` pure-RL tail (`u250..u750`), pure win/loss PPO **deliberately re-adopted sub-BRF P2 (`1-1`/`2-1`/`2-2`)** (`1.77–2.47/g`) while simultaneously jumping from `7% -> 79.75%` vs `exp_farm6_cross` and `72.5% -> 84.42%` on M4. Under `shaping=0.0` pure RL in this simulator, early P2 farm upgrades (`Valuable Bananas` / quick cash-flow before R13 rushes) are an active pure-RL equilibrium preference, not a residual KL-anchor artifact.

---

## 4. Official `--tier full` & `M5d` Audits Across All Stage-7 Pure-RL Mains (`ckpt_u750.pt`)

| Metric | `farm_s7_flagship` | `farm_s7_fortress` | `farm_s7_wB` | Tier-1 / Pillar-1 Target |
| :--- | :---: | :---: | :---: | :---: |
| **Frozen Tier-1 Passed** | **`17 / 20`** | **`17 / 20`** | `14 / 20` | `>= 19 / 20` |
| **Frozen Tier-2 Passed** | `13 / 20` | `12 / 20` | `10 / 20` | Stretch |
| **M1 EarlyFarm% (`<=R5`)** | `95.53%` | `91.18%` | `54.00%` *(fail)* | `>= 75.0%` |
| **M1 Farm%** | `100.00%` | `99.99%` | `99.96%` | `>= 90.0%` |
| **M1 Max `2-0+` Plantations/g** | `1.422` *(fail)* | `1.465` *(fail)* | `1.190` *(fail)* | `>= 1.80` |
| **M1 ConvRatio (anti-dummy)** | `0.681` *(fail)* | `0.691` *(fail)* | `0.648` *(fail)* | `>= 0.70` |
| **M1 1st `2-0` Round (`R8+`)** | `7.80R` | `8.46R` | `8.71R` *(fail)* | `<= 8.50R` |
| **M1 Peak `3-0+` Republics \| `R18+`** | `0.425` *(fail)* | `0.265` *(fail)* | `0.445` *(fail)* | `>= 0.80` |
| **M2 DfaRef (400g)** | `99.25%` (`397-0-3`) | **`100.00%`** (`400-0-0`) | `99.25%` (`397-0-3`) | `>= 85%` |
| **M2 R13Punisher (400g)** | `94.75%` (`379-0-21`) | **`99.25%`** (`397-0-3`) | `98.25%` (`393-0-7`) | `>= 80%` |
| **M2 10-Bot Macro / Worst** | `98.45%` / `92.5%` (GM) | **`99.55%` / `98.5%`** (Greedy) | `99.15%` / `96.0%` (GM) | `>= 90% / >= 80%` |
| **M3a V4 Farmers / M3b V4 Rushers** | `98.62% / 94.31%` | `98.33% / 94.69%` | `98.00% / 98.31%` | `>= 80% / >= 80%` |
| **M4 10-V5 Mean WR% (`Rate%`, `Max|skew|`)** | `84.42%` (`100.0%`, `7.0pp`) | **`86.69%`** (`100.0%`, `8.0pp`) | `85.05%` (`99.95%`, `6.0pp`) | `>= 68% @ >= 98%, <= 8pp` |
| **M5 Forks (`v5_randlock` / `c3_t256` / `r16_s6`)** | **`67.50% / 87.88%`** `/ 44.38%` | `55.00% / 79.62% / 33.50%` | `54.00% / 73.00% / 35.00%` | `>= 68% / >= 88%` |
| **M5d DfaRef (200g)** | **`86.50%`** (`173-0-27`, `CI=[82.0,91.0]%`, `skew=-7.0pp`) | `83.50%` (`167-0-33`, `CI=[78.5,88.5]%`, `skew=-5.0pp`) | `80.50%` (`161-0-39`, `CI=[74.5,86.0]%`, `skew=-9.0pp`) | `>= 80.0%` |
| **M5d Grandmaster (200g)** | `75.50%` (`151-0-49`, `CI=[69.5,81.0]%`, `skew=-7.0pp`) | `75.50%` (`151-0-49`, `CI=[69.5,81.5]%`, `skew=+3.0pp`) | **`78.75%`** (`157-1-42`, `CI=[72.8,84.5]%`, `skew=+2.5pp`) | `>= 78.0%` |

Full eval reports:
- [`farm_s7_flagship_u0750_full.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s7/farm_s7_flagship_u0750_full.md)
- [`farm_s7_fortress_u0750_full.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s7/farm_s7_fortress_u0750_full.md)
- [`farm_s7_wB_u0750_full.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s7/farm_s7_wB_u0750_full.md)

---

## 5. Key `400g` Paired-Seed Mirrored Offside H2H Results (Stage-7 Mains)

| Matchup (`400g` mirrored) | `farm_s7_flagship` | `farm_s7_fortress` | `farm_s7_wB` |
| :--- | :---: | :---: | :---: |
| **vs `exp_farm5_cross`** | `295-0-105` (**`73.75%`**, `CI=[69.2,78.0]%`, `skew=+1.50pp`) | `344-0-56` (**`86.00%`**, `CI=[82.8,89.2]%`, `skew=+5.00pp`) | `315-0-85` (**`78.75%`**, `CI=[74.5,82.8]%`, `skew=+0.50pp`) |
| **vs `exp_farm6_cross`** | `319-0-81` (**`79.75%`**, `CI=[75.8,83.5]%`, `skew=-1.50pp`) | `314-0-86` (**`78.50%`**, `CI=[74.5,82.5]%`, `skew=+6.00pp`) | `379-0-21` (**`94.75%`**, `CI=[92.5,97.0]%`, `skew=+2.50pp`) |
| **vs `exp_farm6_self`** | `214-0-186` (**`53.50%`**, `CI=[48.5,58.5]%`, `skew=+1.00pp`) | `287-1-112` (**`71.88%`**, `CI=[67.4,76.2]%`, `skew=+2.25pp`) | `307-0-93` (**`76.75%`**, `CI=[72.5,80.8]%`, `skew=-8.50pp`) |
| **vs `r16_s6_counter_b`** | `343-0-57` (`85.75%`, `CI=[82.0,89.2]%`, `skew=+2.50pp`) | `328-0-72` (`82.00%`, `CI=[78.0,85.5]%`, `skew=-8.00pp`) | `299-0-101` (`74.75%`, `CI=[70.8,78.8]%`, `skew=+2.50pp`) |
| **vs `r17_s1_gen`** | `320-0-80` (`80.00%`, `CI=[76.2,83.8]%`, `skew=-2.00pp`) | `294-1-105` (`73.62%`, `CI=[69.0,78.2]%`, `skew=+0.75pp`) | `256-2-142` (`64.25%`, `CI=[59.8,68.8]%`, `skew=-1.50pp`) |
| **vs `r17_s3_tempo_jugg`** | `283-0-117` (`70.75%`, `CI=[66.2,75.0]%`, `skew=+2.50pp`) | `304-0-96` (`76.00%`, `CI=[72.0,79.8]%`, `skew=+1.00pp`) | `288-0-112` (`72.00%`, `CI=[67.5,76.5]%`, `skew=-2.00pp`) |
| **vs `farm_s6_aggro_macro`** | `270-2-128` (`67.75%`, `CI=[63.4,72.0]%`, `skew=+0.00pp`) | `254-1-145` (`63.62%`, `CI=[59.0,68.2]%`, `skew=-5.75pp`) | `293-1-106` (`73.38%`, `CI=[68.8,77.9]%`, `skew=-2.25pp`) |
| **vs `farm_s6_anti_rush`** | `270-0-130` (`67.50%`, `CI=[62.5,72.2]%`, `skew=-3.00pp`) | `295-0-105` (`73.75%`, `CI=[69.5,78.0]%`, `skew=+2.50pp`) | `287-0-113` (`71.75%`, `CI=[67.5,76.0]%`, `skew=+1.50pp`) |
| **vs `farm_s6_wB`** | `258-0-142` (`64.50%`, `CI=[60.0,68.8]%`, `skew=+7.00pp`) | `288-1-111` (`72.12%`, `CI=[67.9,76.2]%`, `skew=-9.25pp`) | `311-0-89` (`77.75%`, `CI=[73.5,81.8]%`, `skew=+0.50pp`) |
| **vs `farm_s7_flagship`** | — | `237-1-162` (`59.38%`, `CI=[54.2,64.4]%`, `skew=+2.25pp`) | `280-1-119` (`70.12%`, `CI=[65.4,74.8]%`, `skew=+7.75pp`) |
| **vs `farm_s7_fortress`** | `162-1-237` (`40.62%`, `CI=[35.6,45.8]%`, `skew=+2.25pp`) | — | `276-0-124` (`69.00%`, `CI=[64.2,73.5]%`, `skew=+0.00pp`) |
| **vs `exp_farm7_self`** | `127-1-272` (`31.88%`, `CI=[27.3,36.8]%`, `skew=+14.75pp`) | `156-0-244` (`39.00%`, `CI=[34.0,43.8]%`, `skew=+2.00pp`) | **`218-0-182` (`54.50%`, `CI=[49.5,59.5]%`, `skew=-10.00pp`)** |
| **vs `exp_farm7_cross`** | `13-0-387` (`3.25%`, `CI=[1.8,5.0]%`, `skew=-2.50pp`) | `11-0-389` (`2.75%`, `CI=[1.2,4.2]%`, `skew=-1.50pp`) | `36-1-363` (`9.12%`, `CI=[6.5,12.0]%`, `skew=+0.25pp`) |

---

## 6. Hardened Vetted 5-Main Portfolios & Dual-Basin M6 Audits

### 6.1 Step 7.4 — Round-1.5 Portfolio (`39×39`) & Mini-Exploiters (`2 × 300u`, `K_sim=5`, `mode=28`)

On `39×39`, `farm_s7_fortress` was a strict Condorcet winner (`50.00%` exact LP across all 4 LP variants) and BOTH `farm_s7_flagship` and `farm_s7_fortress` independently cleared `>= 70%` vs `exp_farm5_cross` (`73.75%` / `86.00%`) and `exp_farm6_cross` (`79.75%` / `78.50%`). Thus `PURE_FARMING_ONLY` triggered on [`r1_deploy_portfolio_s7.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s7/r1_deploy_portfolio_s7.json) (`N=5` vetted farming mains, `eff_sup=3.800`, `max_w=29.15%`, `mean_r=+0.595`):
- Weights: `farm_s7_fortress 29.15%`, `farm_s7_flagship 29.15%`, `farm_s6_aggro_macro 29.15%`, `farm_s6_wB 7.54%`, `farm_s6_anti_rush 5.00%`.

| Mini-Exploiter (`300u`) | Init | Healthy | Mixture WR% (`400g`/member) | Paired 95% CI | Per-Member Breakdown (`W-D-L`, WR%, `skew`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`exp_farm7a_self`** | `farm_s6_aggro_macro` | `True` (`avgR=25.6`) | **`69.51%`** | `[67.3, 71.7]%` | `s7_flagship: 249-0-151` (`62.25%`, `+2.5pp`), `s7_fortress: 262-2-136` (`65.75%`, `+2.5pp`), `s6_wB: 269-0-131` (`67.25%`, `-2.5pp`), `s6_anti_rush: 316-0-84` (`79.00%`, `+0.0pp`), `s6_aggro_macro: 318-0-82` (`79.50%`, `-6.0pp`) |
| **`exp_farm7a_cross`** | `exp_farm6_cross` | `True` (`avgR=14.6`) | **`96.99%`** | `[96.0, 97.9]%` | `s7_flagship: 378-0-22` (`94.50%`, `-3.0pp`), `s7_fortress: 393-0-7` (`98.25%`, `-0.5pp`), `s6_aggro_macro: 390-0-10` (`97.50%`, `+0.0pp`), `s6_anti_rush: 391-0-9` (`97.75%`, `-1.5pp`), `s6_wB: 397-0-3` (`99.25%`, `-1.5pp`) |

### 6.2 Step 7.6 — Final Portfolio (`40×40`) & Fresh `85.2M` Dual-Basin M6 Audit (`2 × 650u`, `K_sim=5`, `mode=28`)

On `40×40`, `farm_s7_wB` was properly excluded from the vetted farming pool (`Tier-1 = 14/20 < 16/20`), so the Vetted `100%` Farm-Only LP rose to `69.00%` (`> 52.0%`) and `_solve_s7_deploy_portfolio` constructed the hardened 5-main **`MAJORITY_FARMING_NASH`** portfolio ([`final_deploy_portfolio_s7.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s7/final_deploy_portfolio_s7.json)):
- **Portfolio Specs:** `N = 5` exact active members, **`FarmShare = 65.00%`**, **`AnchorShare = 35.00%`**, **`eff_sup = 4.082`** (`>= 3.8`), **`max_w = 30.00%`** (`<= 30%`), 32-baseline orthogonality **`mean_r = +0.158`**, `mean|r| = 0.333`, `min_r = -0.340`, `max_r = +0.735`.
- **Members:** `farm_s7_fortress 30.00%`, `farm_s7_flagship 30.00%`, `farm_s6_aggro_macro 5.00%`, `r17_s1_gen 20.00%`, `r16_s6_counter_b 15.00%`.
- **Mixed-League `wait1_only` Split Verification:** Confirmed `[wait1_only] split=(p0=True, p1=False) active: 3 wait1_only=True opps, 2 wait1_only=False opps` in BOTH `exp_farm7_self.log` and `exp_farm7_cross.log`.

| Final `85.2M` M6 Exploiter (`650u`) | Init | Healthy / Split | Mixture WR% (`400g`/member) | Paired 95% CI | Per-Member Breakdown (`W-D-L`, WR%, `CI95`, `skew`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`exp_farm7_self`** | `farm_s7_fortress` (`30.0%`) | `True` / `True` (`avgR=22.6`, `peak=88.8%@U620`, `final=79.6%`) | **`74.28%`** | `[72.2, 76.4]%` | `farm_s7_fortress (30%): 244-0-156` (**`61.00%`**, `[56.2,65.8]%`, `+2.0pp`)<br>`farm_s7_flagship (30%): 272-1-127` (**`68.12%`**, `[63.2,72.6]%`, `+14.75pp`)<br>`farm_s6_aggro_macro (5%): 289-0-111` (`72.25%`, `[67.8,76.8]%`, `-1.5pp`)<br>`r17_s1_gen (20%): 364-0-36` (`91.00%`, `[88.0,93.8]%`, `+2.0pp`)<br>`r16_s6_counter_b (15%): 366-0-34` (`91.50%`, `[88.5,94.2]%`, `-4.0pp`) |
| **`exp_farm7_cross`** | `exp_r17a_self` (`40.49%` EV) | `True` / `True` (`avgR=13.9`, `peak=96.5%@U500`, `final=93.8%`) | **`97.51%`** | `[96.7, 98.3]%` | `farm_s7_flagship (30%): 387-0-13` (`96.75%`, `[95.0,98.2]%`, `-2.5pp`)<br>`farm_s7_fortress (30%): 389-0-11` (`97.25%`, `[95.8,98.8]%`, `-1.5pp`)<br>`farm_s6_aggro_macro (5%): 396-0-4` (`99.00%`, `[98.0,99.8]%`, `+0.0pp`)<br>`r17_s1_gen (20%): 389-0-11` (`97.25%`, `[95.5,98.8]%`, `-0.5pp`)<br>`r16_s6_counter_b (15%): 397-1-2` (`99.38%`, `[98.5,100.0]%`, `+0.25pp`) |

---

## 7. Exact LP Progression (`37×37 -> 39×39 -> 40×40 -> 42×42`, `861/861` Verified Pairs)

All four exact LPs from [`payoff_42x42_lp.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s7/payoff_42x42_lp.json) reported transparently:

| Exact LP Variant | Stage-6 `37×37` | Stage-7 `39×39` (`741/741`) | Stage-7 `40×40` (`780/780`) | Stage-7 `42×42` (`861/861`) | `42×42` Active Support & Worst Attacker |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1) All-Main Exact LP** | `61.75%` | **`50.00%`** | **`50.00%`** | **`58.49%`** (`-3.26pp`) | `farm_s7_wB 61.39%` + `r17_s3_tempo_jugg 38.61%` (`eff_sup=1.90`, worst=`farm_s7_wB`) |
| **2) Vetted `>=65%`-Farm LP** | — | **`50.00%`** | `67.34%` | **`69.70%`** | `farm_s7_fortress 65.00%` + `r17_s3_tempo_jugg 30.52%` + `r17_s1_gen 4.48%` (`eff_sup=1.93`, worst=`exp_farm7_cross`) |
| **3) All-Mains `>=65%`-Farm LP** | `64.19%` | **`50.00%`** | **`50.00%`** | **`58.97%`** (`-5.22pp`) | `farm_s7_wB 62.09%` + `r17_s3_tempo_jugg 35.00%` + `farm_s5_jugg_def 2.91%` (`eff_sup=1.97`, worst=`farm_s7_wB`) |
| **4a) `100%` Farm-Only LP (All)** | `84.33%` | **`50.00%`** | **`50.00%`** | **`63.56%`** (`-20.77pp`) | Combines `farm_s5_jugg_def` + Stage-7 mains (`eff_sup=1.75`, worst=`exp_farm7_cross`) |
| **4b) `100%` Farm-Only LP (Vetted)** | — | **`50.00%`** | `69.00%` | **`92.45%`** | `farm_s6_anti_rush 90.53%` + `farm_s7_flagship 9.47%` (`eff_sup=1.21`, worst=`exp_farm7_cross`) |

---

## 8. Root-Cause Diagnosis & Clear Path Forward

The `42×42` matrix reveals the **exact** mechanistic reason `exp_farm7_cross` swept the portfolio despite our dual-anchor floor — and points directly to the fix:

1. **Missing Juggernaut-Defense Anchor (`jugg_*` Basin):**  
   In the `42×42` matrix, EVERY top defender against `exp_farm7_cross` (`avgR=13.9`) was a **Juggernaut-defense** agent:
   - `farm_s5_jugg_def` (Farming main!): **`387-0-13` (`96.75%`, `CI=[95.0,98.2]%`, `skew=-1.50pp`, `avgR=10.65`)**
   - `r17_s3_tempo_jugg` (0-Farm anchor): **`372-0-28` (`93.00%`, `CI=[90.2,95.5]%`, `skew=-1.00pp`, `avgR=14.55`)**
   - `r17_s4_jugg_macro`: **`356-0-44` (`89.00%`, `CI=[86.0,92.0]%`, `skew=+4.00pp`, `avgR=15.99`)**
   - `r17_s2_jugg_def`: **`330-1-69` (`82.62%`, `CI=[79.0,86.2]%`, `skew=+1.25pp`, `avgR=15.63`)**  
   By contrast, BOTH mandatory anchors hardcoded in Stage 7 (`r16_s6_counter_b` and `r17_s1_gen`) are non-Juggernaut openings and lost `99.38%` and `97.25%` to `exp_farm7_cross`! Replacing one mandatory anchor (or replacing `r16_s6_counter_b`) with **`r17_s3_tempo_jugg`** AND training a Stage-8 **Juggernaut-Opening Farming Main** (seeded from `farm_s5_jugg_def` / `farm_s7_fortress`) directly closes this exact `R13–R14` cross-basin hole.

2. **Self-Basin Exploitability Already Solved (`61%–68%` on Stage-7 Mains):**  
   Fresh `85.2M` `exp_farm7_self` scored only **`61.00%`** vs `farm_s7_fortress`, **`68.12%`** vs `farm_s7_flagship`, and **`45.50%`** vs `farm_s7_wB` (`farm_s7_wB` actually BEAT `exp_farm7_self` `218-0-182`!).

3. **Pillar-1 Farming Volume / `pre20_P2` Pure-RL Equilibrium Tradeoff:**  
   Under `shaping=0.0`, a `500u` pure-RL tail consistently re-adopts `pre20_P2` (`1.77–2.47/g`) and compresses `Max20+` (`1.42–1.47` vs `1.80`) & `Peak30|R18+` (`0.27–0.45` vs `0.80`) because aggressive R13–R15 combat favors compact early defense + cash-flow over greedy 2-0/3-0 farm expansion. Achieving `>= 19/20` Tier-1 AND `pre20_P2 <= 0.50/g` after a `500u` zero-regularization tail requires either (a) verifying whether sub-BRF P2 is genuinely suboptimal only in longer/higher-eco games (e.g., increasing late-game fork share beyond `0.25` in the pure-RL tail) or (b) evaluating whether `pre20_P2` and `Max20+ >= 1.80` reflect an overly prescriptive human heuristic relative to true Offside Nash play.

---

## 9. Artifact & Disk Hygiene

- **Pruned Checkpoints (`checkpoints_offside_farm_s7/`):** Kept strictly `ckpt_u250.pt`, `ckpt_u750.pt`, and `latest.pt` for all 3 Stage-7 mains (`farm_s7_flagship`, `farm_s7_fortress`, `farm_s7_wB`), and `latest.pt` for all 4 Stage-7 exploiters (`exp_farm7a_self`, `exp_farm7a_cross`, `exp_farm7_self`, `exp_farm7_cross`). Free disk on `C:` after campaign: **`39.81 GB`**.
- **Key Artifacts:**
  - [`logs/offside_farm_s7/payoff_cache.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s7/payoff_cache.json) (`861/861` verified `400g` Offside pairs)
  - [`logs/offside_farm_s7/payoff_39x39_lp.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s7/payoff_39x39_lp.json)
  - [`logs/offside_farm_s7/payoff_40x40_lp.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s7/payoff_40x40_lp.json)
  - [`logs/offside_farm_s7/payoff_42x42_lp.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s7/payoff_42x42_lp.json)
  - [`logs/offside_farm_s7/r1_deploy_portfolio_s7.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s7/r1_deploy_portfolio_s7.json)
  - [`logs/offside_farm_s7/final_deploy_portfolio_s7.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s7/final_deploy_portfolio_s7.json)
