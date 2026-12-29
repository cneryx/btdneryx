# Offside-Only Stage-9 Final Graduation Campaign Report

**Date:** `2026-12-29` (UTC)  
**Scope:** 100% Offside-Only (`data/maps/offside.toml`), `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`, `--search-every 0`, `--wait1-only` (automatic `set_wait1_only_split(True, False)` verified in every mixed-league training log), `--disable-reserve`, **`--forbid-subbrf-farm-p2`** on ALL 3 Stage-9 mains (zero `sim_hash` drift, `4-0 -> 4-1 -> 4-2` BRF preserved, automatic `set_forbid_subbrf_farm_p2_split(True, False)` verified in every main log), strict `500u` (`u250..u750`) pure-RL tails (`KLA=0.0, conv_steer=0.0, shaping=0.0`).  
**Simulator Hash (Verified at Startup):** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` (`SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity`, `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends`).  
**Orchestrator:** [`scripts/run_offside_farm_stage9.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_offside_farm_stage9.py)  
**End-to-End GPU Campaign Wall-Clock:** **`2.04h`** (`122.3 min`, `7338.8s`, single RTX 5070 12GB, zero crashes/retries; `32.60 GB` free on `C:` after checkpoint pruning).  
**Final Verdict:** **`NOT_GRADUATED`** (**Pillar 1 PASSED** for the first time in project history; Pillar 2 FAILED under fresh `85.2M` `650u` Dual-Basin M6 audit; `deploy_bundle_offside_farm.json` intentionally **NOT** emitted).

---

## 1. Executive Summary & Honest Graduation Verdict

Stage 9 achieved two historic milestones while isolating the exact remaining barrier to Pillar-2 equilibrium graduation:

1. **HISTORIC PILLAR 1 PASS (`farm_s9_flagship`, `u750` after `500u` pure-RL tail):** Enabling the structural `--forbid-subbrf-farm-p2` legality mask eliminated `pre20_P2` / `subBrf_P2` permanently (**`0.0000/g`** on both `DfaRef` and `r17_s1_gen` at both `u250` and `u750`) AND unlocked `+8.12%` positive pure-RL tail macro growth (`Max20+ 1.528 -> 1.652`, `Peak 3-0+|R18+ = 0.899`, `ConvRatio = 0.733`, `1st 2-0 = 7.00R`). **`farm_s9_flagship`** cleared EVERY single Pillar-1 criterion: **`19 / 20` Frozen Tier-1** (`15 / 20` Tier-2, `11 / 11` derived fast-gate), **`M4 = 90.48%` @ `100.0%` farmed (`Max|skew| = 5.50pp`)**, **`M5 = 72.00% / 91.50%`**, **`M5d = 84.50% / 86.00%`**, **`pre20_P2 = 0.0000/g`**, and **`tail_max20_drift = +8.12%`**.
2. **UNPRECEDENTED 100%-PURE CONDORCET DOMINANCE ON `22×22` AND `23×23`:**
   - On `22×22`, **`farm_s9_macro_counter`** was an exact **`50.00%`** 100%-pure Condorcet winner across all 4 LPs (beating ALL 21 prior agents, including `exp_farm8_cross 92.75%`, `exp_farm8_self 64.25%`, `exp_farm7_cross 70.62%`, `farm_s7_wB 55.25%`, `farm_s8_wB 68.50%`, and `farm_s9_flagship 52.75%`).
   - On `23×23`, **`farm_s9_wB`** superseded it as an even more dominant exact **`50.00%`** 100%-pure Condorcet winner across all 4 LPs — beating **EVERY SINGLE ONE of the 22 prior agents by `>= 63.50%`** (`M2 DfaRef 400-0-0 100.00%`, `R13Punisher 400-0-0 100.00%`, `10-Bot 99.80% / 98.50% GM`, **`M4 = 94.53% @ 100.0% farmed, Max|skew| = 5.50pp`**, `exp_farm8_cross 97.50%`, `exp_farm7_cross 73.75%`, `exp_farm6_cross 93.00%`, `exp_farm5_cross 95.00%`, `exp_farm8_self 73.00%`, `farm_s7_wB 67.75%`, `farm_s9_flagship 67.00%`, `farm_s9_macro_counter 63.50%`).
   - Against the `22×22` `100%` Pure-Farming R1 portfolio, both `300u` R1.5 mini-exploiters were firmly contained: **`exp_farm9a_self = 47.17%`** (`CI95=[44.7, 49.6]%`) and **`exp_farm9a_cross = 58.52%`** (`CI95=[56.4, 60.7]%`, with `farm_s9_macro_counter` beating `exp_farm9a_cross` **`80.88%`**).
3. **PILLAR 2 FAILED ON THE `100%` PURE-FARMING PORTFOLIO (`MaxM6 = 97.21%`) — CRYSTAL-CLEAR STRUCTURAL DIAGNOSIS:**
   - Because all 3 core 0-Farm Anchors (`r17_s1_gen`, `r17_s3_tempo_jugg`, `r16_s6_counter_b`) were excluded as sweepable (`>= 95%` loss to `exp_farm7_cross` or `exp_farm8_cross`), `_solve_s9_deploy_portfolio` selected a **`100% PURE_FARMING_ONLY`** 5-main portfolio (`87.46%` Stage-9 `forbid_subbrf_farm_p2=True` mains + `12.54%` Stage-8 mains, `mean_r = +0.557`, `r(macro_counter, wB) = +0.945`, **`0%` 0-Farm Anchors**).
   - Without ANY non-farming defender in the portfolio, the unconstrained `650u` cross-basin exploiter **`exp_farm9_cross`** (`init=exp_farm7_cross`, `avgR = 13.7`, `F = 0`) could specialize into a pure glass-cannon R13–R14 anti-farm rush — sweeping all 5 farming mains (`92.88%–98.75%`, weighted **`97.21%`**, `CI95=[96.4, 98.0]%`) while getting obliterated **`99.00%`** (`396-0-4`) by `r17_s3_tempo_jugg`, **`84.75%`** (`339-0-61`) by `r17_s1_gen`, and **`91.25%`** (`365-0-35`) by `exp_farm7_cross`!
   - Simultaneously, the unconstrained `650u` self-basin exploiter **`exp_farm9_self`** (`init=farm_s9_flagship`, `forbid_subbrf_farm_p2=False`, `avgR = 28.4`, `F = 257`) exploited the correlated late-game farming basin (`90.00%–95.25%`, weighted **`91.96%`**, `CI95=[90.5, 93.3]%`) by adopting an ultra-greedy late-game farming line that gets obliterated **`100.00%`** by `exp_farm5_cross` (`400-0-0`), **`100.00%`** by `exp_farm6_cross` (`400-0-0`), **`96.25%`** by `exp_farm7_cross` (`385-0-15`), **`99.25%`** by `exp_farm9_cross` (`397-0-3`), and **`89.00%`** by `r16_s6_counter_b` (`356-0-44`)!

| Graduation Gate | Requirement | Best Stage-9 Result | Status |
| :--- | :--- | :--- | :---: |
| **Pillar 1 — Frozen Tier-1** | `>= 19 / 20` | **`19 / 20`** (`farm_s9_flagship`; `18/20` `macro_counter` & `wB`) | **PASS** (`flagship`) |
| **Pillar 1 — M4 0-Farm Gauntlet** | `>= 68%` @ `>= 98%` farmed, `max \|skew\| <= 8pp` | **`94.53%`** (`wB`, `5.5pp`), **`92.88%`** (`macro_counter`, `4.25pp`), **`90.48%`** (`flagship`, `5.5pp`) | **PASS** (ALL 3!) |
| **Pillar 1 — M5 Late-Game Forks** | `>= 68%` (`v5_randlock`) / `>= 88%` (`c3_t256`) | **`72.00% / 91.50%`** (`farm_s9_flagship`) | **PASS** (`flagship`) |
| **Pillar 1 — M5d Bot Forks (200g)** | `>= 80%` (`DfaRef`) / `>= 78%` (`Grandmaster`) | **`84.50% / 86.00%`** (`farm_s9_flagship`) | **PASS** (`flagship`) |
| **Pillar 1 — `pre20_P2` Pure-RL Tail (`u750`)** | `<= 0.50 / g` (`DfaRef` & `r17_s1_gen`) | **`0.0000/g & 0.0000/g`** (ALL 3 Stage-9 mains!) | **PASS** (ALL 3!) |
| **Pillar 1 — `tail_max20_drift` (`u250->u750`)** | `>= -15.0%` (`u250_fast -> u750_full`) | **`+8.12%`** (`flagship`), **`-6.63%`** (`macro_counter`), **`-7.69%`** (`wB`) | **PASS** (ALL 3!) |
| **OVERALL PILLAR 1** | All 6 checks on `>= 1` pure-RL S9 main | **`farm_s9_flagship` PASSES 6 / 6** | **PASS** |
| **Pillar 2 — M6 Self-Basin (`exp_farm9_self`, 650u full)** | `<= 75.0%` (Prod) / `<= 68.0%` (Gold) | **`91.96%`** (`CI95=[90.5, 93.3]%`, `full650u=True`, `healthy=True`) | **FAIL** |
| **Pillar 2 — M6 Cross-Basin (`exp_farm9_cross`, 650u full)** | `<= 75.0%` (Prod) / `<= 80.0%` (Cond) | **`97.21%`** (`CI95=[96.4, 98.0]%`, `full650u=True`, `healthy=True`) | **FAIL** |
| **Exact `25×25` Core LP (`300/300`)** | All-25 `<= 55.0%` & Deploy-25 `<= 60.0%` (Cond) | All-Main **`67.09%`** / Vetted `100%`-Farm **`84.50%`** | **FAIL** |
| **Deploy Bundle Emission** | Emit ONLY if Graduated | **NOT emitted** (`deploy_bundle_offside_farm.json` strictly withheld) | **ENFORCED** |

---

## 2. All 5 Efficiency Pass Upgrades & Exact Wall-Clock Breakdown (`2.04h`)

All five Efficiency Pass upgrades were active end-to-end in [`scripts/run_offside_farm_stage9.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_offside_farm_stage9.py):

1. **CUDA-Graph `--batch-size 200` Evals & H2H:** `u250_fast` averaged **`29.8s`** (`29.4s / 28.9s / 31.1s`); `u750_full` averaged **`115.3s`** (`116.0s / 118.7s / 111.1s`); all `112` new `400g` paired-seed mirrored H2H pairs ran via CUDA Graph in **`1.7–6.0s/pair`** (`~6.9 min` total, zero eager fallbacks).
2. **Lossless `20`-Agent Active LP Core (`190/190` Pre-Cached Pairs):** Imported all `190/190` verified `400g` pairs from [`logs/offside_farm_s8/payoff_cache.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s8/payoff_cache.json) via [`active_lp_core_s9.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s8/active_lp_core_s9.json) (`0.000000 pp` LP delta, zero recompute), plus `9` core M4 anchor pairs imported zero-recompute from `--tier full` -> `20 -> 22 -> 23 -> 25` active core (`112` new `400g` GPU pairs total).
3. **Zero Duplicate `u750` Evals:** `--tier fast` ran ONLY at `u250`; `u750` fast-gate metrics were derived directly from `u750_full`; `u750` H2H tables were read directly from cached `400g` pairs.
4. **`--v4-league-frac 0` & `--pfsp-k-sim 6` on All 3 Stage-9 Mains:** `farm_s9_flagship` (`1135.1s`), `farm_s9_macro_counter` (`1131.5s`), `farm_s9_wB` (`1341.8s`, longer avg rounds due to stronger late-game macro play).
5. **Fail-Fast Runaway Early-Stop (`>= 94%`):** Active on both R1.5 (`min_upd=180, streak=40`) and Final M6 (`min_upd=250, streak=50`). All 4 exploiters completed full budgets (`early_stopped=False`, `healthy=True`, `full650u=True`).

| Campaign Component | Exact Wall-Clock | Details |
| :--- | ---: | :--- |
| Step 9.0 — Core-20 Import (`190/190` pairs) & 3 Fork JSONs | `0.6s` | Lossless `0.000000 pp` delta, `ForkStageScheduler` validated |
| Step 9.1 — `farm_s9_flagship` (`750u`) + `u250` fast + dual `pre20_P2` | `19.9 min` (`1193.4s`) | Train `1135.1s` + fast `29.4s` + dual `pre20_P2` `28.9s` |
| Step 9.2 — `farm_s9_macro_counter` (`750u`) + `u250` fast + dual `pre20_P2` | `19.8 min` (`1185.2s`) | Train `1131.5s` + fast `28.9s` + dual `pre20_P2` `24.8s` |
| Step 9.3 — Wave-A `u750` full + `M5d` + `pre20_P2` + `35` H2H pairs + `22×22` LP | `7.6 min` (`453.2s`) | `2 × full` (`234.7s`), `M5d`/`pre20` (`67.1s`), `35` H2H (`~150s`) |
| Step 9.4 — R1 Portfolio + `2 × 300u` R1.5 Mini-Exploiters + `11` H2H pairs | `14.9 min` (`894.8s`) | `exp_farm9a_self 419.8s`, `exp_farm9a_cross 418.3s`, `11` H2H (`~53s`) |
| Step 9.5 — `farm_s9_wB` (`750u`) + `u250`/`u750` audits + `19` H2H + `23×23` LP | `27.0 min` (`1619.3s`) | Train `1341.8s`, `u250` (`51.1s`), `u750` full+M5d+pre20 (`141.4s`), `19` H2H (`~84s`) |
| Step 9.6 — Final `2 × 650u` M6 Exploiters + `47` H2H pairs + `25×25` LP | `33.2 min` (`1989.9s`) | `exp_farm9_self 948.4s`, `exp_farm9_cross 874.7s`, `47` H2H (`~159s`) |
| **Total Campaign Wall-Clock (`--stage all`)** | **`2.04h` (`7338.8s`)** | **Zero errors, zero retries, `32.60 GB` free after pruning** |

---

## 3. Step 9.0–9.2 & 9.5 — Stage-9 Main Training, Mask Invariants & Pure-RL Tail Dynamics (`u250 -> u750`)

Every Stage-9 main trained `750u` (`N=512, T=256`, `mode=31`, `--v4-league-frac 0`, `--pfsp-k-sim 6`, `--forbid-subbrf-farm-p2`, `critic-warmup-updates=20`, `clip=0.15`, `gamma=1.0`, `gae_lambda=0.998`, `shaping=0.0`, `--kl-anchor-subbrf-p2-beta 0.0`, strict `500u` `KLA=0.0, conv_steer=0.0, shaping=0.0` pure-RL tail):

- **Validated Fork Curriculums:**
  - [`fork_stages_s9_flagship.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s9/fork_stages_s9_flagship.json): **0% Anti-Rush**, `50%` `v2026_4` + `50%` `v2026_5`, `prob 0.35 -> 0.30` (`u0..u250`), held `0.30` through `u750`.
  - [`fork_stages_s9_macro_counter.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s9/fork_stages_s9_macro_counter.json): `25%` `v2026_8_antirush` + `40%` `v2026_4` + `35%` `v2026_5`, `prob 0.35 -> 0.25` (`u0..u250`), held `0.25` through `u750`.
  - [`fork_stages_s9_wB.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s9/fork_stages_s9_wB.json): `20%` `v2026_8_antirush` + `40%` `v2026_4` + `40%` `v2026_5`, `prob 0.30 -> 0.20` (`u0..u250`), held `0.20` through `u750`.
- **Wave-B Auto-Selection (`Step 9.5`):** Selected `farm_s9_macro_counter` (`vetted_EF>=85=True`, `min(vs_e5c, vs_e6c, vs_e7c) = 70.62% >= 65%`, `T1=18/20`, `M4=92.88%`, `Max20=1.409`, `EF=96.1%`) over `farm_s9_flagship` (`min_e567c = 62.75% < 65%`) and `farm_s8_wB` (`EF = 80.3% < 85%`).

| Stage-9 Main | Init / Anchor | `wait1_only` Split | `forbid_subbrf` Split | `pre20_P2` & `subBrf_P2` (`u250` & `u750`, `DfaRef` / `r17_s1`) | `u250` Fast-Gate | `Max20+` Pure-RL Tail (`u250_fast -> u750_full`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`farm_s9_flagship`** | `s8_flagship/u750` / same | Verified (`17T/3F`) | Verified (`0T/20F`) | **`0.0000 / 0.0000`** (`0.0%`g) | **`11 / 11`** (`M5=84.0%`, `Peak30=1.01`) | `1.528 -> 1.652` (**`+8.12%`**) |
| **`farm_s9_macro_counter`** | `s8_wB/u750` / `s8_flagship/u750` | Verified (`18T/3F`) | Verified (`1T/20F`) | **`0.0000 / 0.0000`** (`0.0%`g) | **`11 / 11`** (`Conv=0.790`, `Peak30=0.98`) | `1.509 -> 1.409` (**`-6.63%`**) |
| **`farm_s9_wB`** | `s9_macro_counter/u750` / same | Verified (`21T/3F`) | Verified (`2T/22F`) | **`0.0000 / 0.0000`** (`0.0%`g) | `10 / 11` (`Conv=0.814`, `M4=96.25%`) | `1.417 -> 1.308` (**`-7.69%`**) |

### Structural `pre20_P2` & `subBrf_P2` Verification (`ckpt_u750.pt`, with `set_forbid_subbrf_farm_p2_split`)

| Stage-9 Main (`u750`) | `100g` vs `DfaRef` (`W-D-L`, WR%, CI95) | `DfaRef` `pre20_P2` / `subBrf_P2` | `100g` Mirrored vs `r17_s1_gen` (`W-D-L`, WR%, Paired CI95, `skew`) | `r17_s1` `pre20_P2` / `subBrf_P2` |
| :--- | :---: | :---: | :---: | :---: |
| **`farm_s9_flagship`** | `99-0-1` (`99.0%`, `[97.0, 100.0]%`) | **`0.0000 / 0.0000`** | `95-0-5` (`95.0%`, `[91.0, 99.0]%`, `skew=+6.00pp`) | **`0.0000 / 0.0000`** |
| **`farm_s9_macro_counter`** | `100-0-0` (`100.0%`, `[100.0, 100.0]%`) | **`0.0000 / 0.0000`** | `86-0-14` (`86.0%`, `[80.0, 92.0]%`, `skew=+0.00pp`) | **`0.0000 / 0.0000`** |
| **`farm_s9_wB`** | `100-0-0` (`100.0%`, `[100.0, 100.0]%`) | **`0.0000 / 0.0000`** | `92-0-8` (`92.0%`, `[87.0, 97.0]%`, `skew=-4.00pp`) | **`0.0000 / 0.0000`** |

---

## 4. Official `--tier full` & `M5d` Audits Across All Stage-9 Pure-RL Mains (`ckpt_u750.pt`)

| Metric | `farm_s9_flagship` (**PILLAR-1 PASS**) | `farm_s9_macro_counter` | `farm_s9_wB` | Tier-1 / Pillar-1 Target |
| :--- | :---: | :---: | :---: | :---: |
| **Frozen Tier-1 Passed** | **`19 / 20` (PASS)** | `18 / 20` | `18 / 20` | `>= 19 / 20` |
| **Frozen Tier-2 Passed** | **`15 / 20`** | `12 / 20` | `13 / 20` | Stretch |
| **Derived `u750` Fast-Gate** | **`11 / 11`** | `10 / 11` | `10 / 11` | Derived from `u750_full` |
| **M1 EarlyFarm% (`<=R5`)** | **`99.80%`** | `96.13%` | `99.24%` | `>= 75.0%` |
| **M1 Farm%** | **`100.00%`** | **`100.00%`** | **`100.00%`** | `>= 85.0%` |
| **M1 Max `2-0+` Plantations/g** | **`1.652`** *(only T1 miss)* | `1.409` *(fail)* | `1.308` *(fail)* | `>= 1.80` |
| **M1 ConvRatio (anti-dummy)** | **`0.733`** *(PASS)* | **`0.743`** *(PASS)* | **`0.769`** *(PASS)* | `>= 0.70` |
| **M1 `UpgFarmP1/g`** | **`4.819`** | `4.478` | `4.237` | `>= 3.50` |
| **M1 1st `2-0` Round (`R8+`)** | **`7.00R`** | `7.66R` | `7.48R` | `<= 8.50R` |
| **M1 Peak `3-0+` Republics \| `R18+`** | **`0.899`** *(PASS)* | `0.789` *(fail)* | **`0.892`** *(PASS)* | `>= 0.80` |
| **M2 DfaRef (400g)** | **`100.00%` (`400-0-0`)** | **`100.00%` (`400-0-0`)** | **`100.00%` (`400-0-0`)** | `>= 75%` |
| **M2 R13Punisher (400g)** | `96.00%` (`384-0-16`) | `99.00%` (`396-0-4`) | **`100.00%` (`400-0-0`)** | `>= 75%` |
| **M2 10-Bot Macro / Worst** | `99.55%` / `98.00%` (GM) | `99.50%` / `97.50%` (TFW) | **`99.80%` / `98.50%`** (GM) | `>= 90% / >= 75%` |
| **M3a V4 Farmers / M3b V4 Rushers** | `97.17% / 85.31%` | `99.25% / 98.12%` | **`99.58%` / `97.94%`** | `>= 65% / >= 60%` |
| **M4 10-V5 Mean WR% (`Rate%`, `Max\|skew\|`)** | `90.48%` (`100.0%`, `5.50pp`) | `92.88%` (`100.0%`, **`4.25pp`**) | **`94.53%`** (`100.0%`, `5.50pp`) | `>= 68% @ >= 98%, <= 8pp` |
| **M5 `v5_randlock_anchor` (400g)** | **`72.00%`** (`288-0-112`, `[67.5,76.5]%`, `skew=-2.00pp`) | `55.75%` (`223-0-177`, `[50.8,60.8]%`, `skew=+3.50pp`) | `53.50%` (`214-0-186`, `[48.5,58.5]%`, `skew=+3.00pp`) | `>= 68.0%` |
| **M5 `c3_t256_fork25` (400g)** | **`91.50%`** (`366-0-34`, `[88.5,94.2]%`, `skew=-1.00pp`) | `89.00%` (`356-0-44`, `[85.8,92.0]%`, `skew=+1.00pp`) | `86.25%` (`345-0-55`, `[83.0,89.5]%`, `skew=+1.50pp`) | `>= 88.0%` |
| **M5 `r16_s6_counter_b` ref (400g)** | **`45.00%`** (`180-0-220`, `[40.2,50.0]%`, `skew=-7.00pp`) | `36.25%` (`144-2-254`, `[31.8,40.8]%`, `skew=-10.00pp`) | `28.00%` (`112-0-288`, `[24.0,32.0]%`, `skew=+3.00pp`) | Reference |
| **M5d DfaRef (200g)** | **`84.50%`** (`169-0-31`, `[79.0,89.5]%`, `skew=-1.00pp`) | **`84.50%`** (`169-0-31`, `[79.0,89.0]%`, `skew=+1.00pp`) | `79.50%` (`159-0-41`, `[74.0,84.5]%`, `skew=-9.00pp`) | `>= 80.0%` |
| **M5d Grandmaster (200g)** | **`86.00%`** (`172-0-28`, `[81.0,91.0]%`, `skew=+0.00pp`) | `74.50%` (`149-0-51`, `[67.0,81.0]%`, `skew=-1.00pp`) | `74.00%` (`148-0-52`, `[67.5,80.0]%`, `skew=+6.00pp`) | `>= 78.0%` |

Official frozen scorecards:
- [`farm_s9_flagship_u0750_full.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s9/farm_s9_flagship_u0750_full.md)
- [`farm_s9_macro_counter_u0750_full.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s9/farm_s9_macro_counter_u0750_full.md)
- [`farm_s9_wB_u0750_full.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s9/farm_s9_wB_u0750_full.md)

---

## 5. Key `400g` Mirrored H2H Matchups of Stage-9 Mains vs Core League

| Opponent (`400g` paired-seed mirrored) | `farm_s9_flagship` | `farm_s9_macro_counter` | `farm_s9_wB` |
| :--- | :---: | :---: | :---: |
| **`exp_farm8_cross`** | `251-0-149` (`62.75%`, `[58.2,67.2]%`, `skew=-11.50pp`) | `371-0-29` (`92.75%`, `[89.8,95.2]%`, `skew=+0.50pp`) | **`390-0-10` (`97.50%`, `[95.8,99.0]%`, `skew=+1.00pp`)** |
| **`exp_farm7_cross`** | `251-0-149` (`62.75%`, `[57.8,67.5]%`, `skew=+0.50pp`) | `282-1-117` (`70.62%`, `[66.2,74.9]%`, `skew=-3.75pp`) | **`295-0-105` (`73.75%`, `[69.5,77.8]%`, `skew=-2.50pp`)** |
| **`exp_farm6_cross`** | `319-0-81` (`79.75%`, `[75.8,83.5]%`, `skew=+0.50pp`) | `330-0-70` (`82.50%`, `[78.5,86.2]%`, `skew=+2.00pp`) | **`372-0-28` (`93.00%`, `[90.2,95.5]%`, `skew=+6.00pp`)** |
| **`exp_farm5_cross`** | `339-1-60` (`84.88%`, `[81.4,88.4]%`, `skew=-0.25pp`) | `375-0-25` (`93.75%`, `[91.2,96.0]%`, `skew=-0.50pp`) | **`380-0-20` (`95.00%`, `[92.8,97.0]%`, `skew=+1.00pp`)** |
| **`exp_farm8_self`** | `206-1-193` (`51.62%`, `[46.5,56.5]%`, `skew=+6.75pp`) | `257-0-143` (`64.25%`, `[59.2,69.0]%`, `skew=+1.50pp`) | **`292-0-108` (`73.00%`, `[68.8,77.2]%`, `skew=+1.00pp`)** |
| **`exp_farm7_self`** | `218-1-181` (`54.62%`, `[50.0,59.2]%`, `skew=+2.25pp`) | `238-0-162` (`59.50%`, `[54.5,64.2]%`, `skew=-5.00pp`) | **`268-0-132` (`67.00%`, `[62.2,71.8]%`, `skew=-1.00pp`)** |
| **`farm_s7_wB`** | `234-0-166` (`58.50%`, `[53.2,63.8]%`, `skew=-4.00pp`) | `221-0-179` (`55.25%`, `[50.2,59.8]%`, `skew=-0.50pp`) | **`271-0-129` (`67.75%`, `[63.0,72.2]%`, `skew=+1.50pp`)** |
| **`farm_s8_wB`** | `235-1-164` (`58.88%`, `[53.9,63.8]%`, `skew=-5.25pp`) | `274-0-126` (`68.50%`, `[63.8,72.8]%`, `skew=+2.00pp`) | **`277-0-123` (`69.25%`, `[64.8,73.8]%`, `skew=-4.50pp`)** |
| **`farm_s8_flagship`** | `256-0-144` (`64.00%`, `[59.5,68.5]%`, `skew=-2.00pp`) | **`292-0-108` (`73.00%`, `[68.8,77.0]%`, `skew=-2.00pp`)** | `285-1-114` (`71.38%`, `[66.9,75.8]%`, `skew=+0.25pp`) |
| **`r17_s1_gen`** | `378-1-21` (`94.62%`, `[92.4,96.6]%`, `skew=+1.75pp`) | `353-1-46` (`88.38%`, `[85.4,91.4]%`, `skew=+4.25pp`) | **`380-0-20` (`95.00%`, `[92.8,97.0]%`, `skew=-2.00pp`)** |
| **`r17_s3_tempo_jugg`** | `325-0-75` (`81.25%`, `[77.5,85.0]%`, `skew=-5.50pp`) | `317-1-82` (`79.38%`, `[74.9,83.8]%`, `skew=+0.75pp`) | **`333-0-67` (`83.25%`, `[79.5,86.8]%`, `skew=-3.50pp`)** |
| **`r16_s6_counter_b`** | `321-1-78` (`80.38%`, `[76.1,84.5]%`, `skew=+4.25pp`) | **`371-0-29` (`92.75%`, `[90.0,95.2]%`, `skew=+0.50pp`)** | `369-0-31` (`92.25%`, `[89.5,94.8]%`, `skew=-5.50pp`) |
| **`farm_s9_flagship`** | `—` | `211-0-189` (`52.75%`, `[48.0,57.5]%`, `skew=+4.50pp`) | **`268-0-132` (`67.00%`, `[62.5,71.5]%`, `skew=+0.00pp`)** |
| **`farm_s9_macro_counter`** | `189-0-211` (`47.25%`, `[42.5,52.0]%`, `skew=+4.50pp`) | `—` | **`254-0-146` (`63.50%`, `[59.0,68.0]%`, `skew=+3.00pp`)** |

---

## 6. Pure-Farming Zero-Floor Portfolios, R1.5 Mini-Exploiters & Final `85.2M` M6 Audit

### 6.1 Anchor Sweepability Audit & Portfolio Construction (`_solve_s9_deploy_portfolio`)

All 3 legacy 0-Farm Anchors in the core were excluded by the `>= 95%` sweepable-anchor filter:
- `r17_s1_gen`: lost **`97.25%`** to `exp_farm7_cross` (`78.12%` to `exp_farm8_cross`) -> **excluded**
- `r17_s3_tempo_jugg`: lost **`97.62%`** to `exp_farm8_cross` (`7.00%` to `exp_farm7_cross`) -> **excluded**
- `r16_s6_counter_b`: lost **`99.38%`** to `exp_farm7_cross` (`0.75%` to `exp_farm8_cross`) -> **excluded**

Therefore BOTH `r1_deploy_portfolio_s9.json` (`22×22`) and `final_deploy_portfolio_s9.json` (`23×23`) solved as **`100% PURE_FARMING_ONLY`** (`FarmShare = 100.00%`, `AnchorShare = 0.00%`, `N = 5`, `eff_sup = 3.800`, `max_w = 29.15% <= 30%`, `min_w = 5.00%`):

- **R1 Portfolio (`22×22`, [`r1_deploy_portfolio_s9.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s9/r1_deploy_portfolio_s9.json)):** `farm_s9_flagship` (`29.15%`, `fsb=True`), `farm_s9_macro_counter` (`29.15%`, `fsb=True`), `farm_s8_jugg_tempo` (`29.15%`, `fsb=False`), `farm_s8_wB` (`7.54%`, `fsb=False`), `farm_s7_fortress` (`5.00%`, `fsb=False`); `22×22` Core LP = **`56.71%`** (`worst=farm_s9_macro_counter`); 20-baseline correlation `mean_r = +0.636` (`min_r=+0.483`, `max_r=+0.942`).
- **Final Portfolio (`23×23`, [`final_deploy_portfolio_s9.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s9/final_deploy_portfolio_s9.json)):** `farm_s9_flagship` (`29.15%`, `fsb=True`), `farm_s9_macro_counter` (`29.15%`, `fsb=True`), `farm_s9_wB` (`29.15%`, `fsb=True`), `farm_s8_jugg_tempo` (`7.54%`, `fsb=False`), `farm_s8_flagship` (`5.00%`, `fsb=False`); `23×23` Core LP = **`61.43%`** (`worst=farm_s9_wB`; non-S9 max attacker was `farm_s7_wB` at `42.72%`, `exp_farm8_self` at `40.94%`, `exp_farm7_cross` at `31.72%`, `exp_farm8_cross` at `23.30%`); 20-baseline correlation `mean_r = +0.557` (`min_r=+0.331`, `max_r=+0.945` between `macro_counter` and `wB`).

### 6.2 Round-1.5 Mini-Exploiters (`2 × 300u`, Unconstrained Adversaries vs R1 Portfolio)

| Mini-Exploiter (`300u`) | Init | Healthy / EarlyStop / `fsb_opp_mask` | Weighted Mixture WR% (`Paired CI95`) | Per-Member `400g` Results (`W-D-L`, WR%, `skew`) |
| :--- | :---: | :---: | :---: | :--- |
| **`exp_farm9a_self`** | `farm_s8_jugg_tempo` | `True` / `False` / `True` (`2T/3F`) | **`47.17%`** (`[44.7, 49.6]%`) | `s7_fortress 236-0-164 (59.00%, -3.00pp)`, `s8_jugg 215-0-185 (53.75%, -2.50pp)`, `s8_wB 233-0-167 (58.25%, -6.50pp)`, `s9_flagship 171-0-229 (42.75%, +5.50pp)`, `s9_macro_counter 160-1-239 (40.12%, -3.25pp)` |
| **`exp_farm9a_cross`** | `exp_farm8_cross` (`45.68%` EV) | `True` / `False` / `True` (`2T/3F`) | **`58.52%`** (`[56.4, 60.7]%`) | `s7_fortress 316-0-84 (79.00%, +5.00pp)`, `s8_jugg 338-0-62 (84.50%, +0.00pp)`, `s8_wB 306-1-93 (76.62%, -0.75pp)`, `s9_flagship 255-0-145 (63.75%, +6.50pp)`, **`s9_macro_counter 76-1-323 (19.12%, -2.75pp)`** |

### 6.3 Final Fresh `85.2M` Dual-Basin M6 Audit (`2 × 650u` Full, Unconstrained Adversaries vs Final Portfolio)

| Final M6 Exploiter (`650u` Full) | Init | Hygiene (`u100 / peak / final / avgR`) | EarlyStop / `fsb_opp_mask` | Weighted Mixture WR% (`Paired CI95`) | Per-Member `400g` Results (`W-D-L`, WR%, `Paired CI95`, `skew`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`exp_farm9_self`** | `farm_s9_flagship` (`29.2%`) | `healthy=True` (`52.0% / 93.6%@U590 / 90.8%@U650 / R=28.4`) | `False` / `True` (`3T/2F`) | **`91.96%`** (`[90.5, 93.3]%`) | `s8_flagship`: `375-0-25` (`93.75%`, `[91.2,96.0]%`, `+2.50pp`)<br>`s8_jugg_tempo`: `361-0-39` (`90.25%`, `[87.2,93.0]%`, `+2.50pp`)<br>`s9_flagship`: `363-0-37` (`90.75%`, `[87.5,93.8]%`, `+0.50pp`)<br>`s9_macro_counter`: `381-0-19` (`95.25%`, `[93.0,97.2]%`, `+1.50pp`)<br>`s9_wB`: `360-0-40` (`90.00%`, `[87.0,93.0]%`, `-1.00pp`) |
| **`exp_farm9_cross`** | `exp_farm7_cross` (`31.72%` EV) | `healthy=True` (`74.4% / 97.6%@U640 / 96.6%@U650 / R=13.7`) | `False` / `True` (`3T/2F`) | **`97.21%`** (`[96.4, 98.0]%`) | `s8_flagship`: `395-0-5` (`98.75%`, `[97.5,99.8]%`, `+0.50pp`)<br>`s8_jugg_tempo`: `371-1-28` (`92.88%`, `[90.2,95.1]%`, `-2.75pp`)<br>`s9_flagship`: `394-0-6` (`98.50%`, `[97.2,99.5]%`, `-1.00pp`)<br>`s9_macro_counter`: `389-0-11` (`97.25%`, `[95.5,98.8]%`, `+2.50pp`)<br>`s9_wB`: `387-0-13` (`96.75%`, `[95.0,98.2]%`, `+2.50pp`) |

---

## 7. Exact Active-Core LP Progression (`22×22 -> 23×23 -> 25×25`, All 4 LPs)

| Core LP Formulation | `22×22` (Post-Wave-A) | `23×23` (Post-Wave-B) | `25×25` (Post-Final M6, `300/300`) | `25×25` Support & Worst Attacker |
| :--- | :---: | :---: | :---: | :--- |
| **1) All-Main Exact Core LP** | **`50.00%`** (`100%` `s9_macro_counter`) | **`50.00%`** (`100%` `s9_wB`) | **`67.09%`** (`FarmShare=61.79%`, `eff_sup=1.99`) | `farm_s9_wB 61.79%`, `r17_s1_gen 34.44%`, `r16_s6_counter_b 3.77%`; dual: `s9_wB 60.1%`, `e9_self 23.2%`, `e9_cross 16.7%` |
| **2) Vetted `>=65%`-Farm Core LP** | **`50.00%`** (`100%` `s9_macro_counter`) | **`50.00%`** (`100%` `s9_wB`) | **`67.91%`** (`FarmShare=65.00%`, `eff_sup=2.60`) | `farm_s9_wB 52.98%`, `r17_s1_gen 29.45%`, `farm_s8_wB 12.02%`, `r16_s6_counter_b 5.55%` (worst=`farm_s9_wB`) |
| **3) All-Mains `>=65%`-Farm Core LP** | **`50.00%`** (`100%` `s9_macro_counter`) | **`50.00%`** (`100%` `s9_wB`) | **`67.81%`** (`FarmShare=65.00%`, `eff_sup=2.16`) | `farm_s9_wB 60.44%`, `r17_s1_gen 30.52%`, `farm_s5_jugg_def 4.56%`, `r16_s6_counter_b 4.48%` (worst=`exp_farm9_self`) |
| **4a) `100%` Farm-Only LP (All)** | **`50.00%`** (`100%` `s9_macro_counter`) | **`50.00%`** (`100%` `s9_wB`) | **`77.48%`** (`eff_sup=1.96`) | `farm_s5_jugg_def 57.55%`, `farm_s9_wB 42.45%` (worst=`farm_s9_wB`; dual: `e9_self 68.7%`, `s9_wB 31.3%`) |
| **4b) `100%` Farm-Only LP (Vetted)** | **`50.00%`** (`100%` `s9_macro_counter`) | **`50.00%`** (`100%` `s9_wB`) | **`84.50%`** (`eff_sup=1.00`) | `farm_s8_wB 100.00%` (worst=`exp_farm9_self` at `84.50%`) |
| **Symmetric Nash (`25×25`)** | — | — | `exploitability = 0.00 pp`, `eff_sup = 6.25` | `exp_farm9_cross 21.22%`, `r17_s3_tempo_jugg 19.44%`, `farm_s9_wB 18.01%`, `exp_farm7_cross 12.27%`, `exp_farm9_self 11.41%`, `farm_s8_wB 10.99%`, `r17_s1_gen 6.65%` |

Payoff JSONs:
- [`payoff_22x22_lp.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s9/payoff_22x22_lp.json)
- [`payoff_23x23_lp.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s9/payoff_23x23_lp.json)
- [`payoff_25x25_lp.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s9/payoff_25x25_lp.json)

---

## 8. Root-Cause Analysis & Concrete Recommendations for Stage 10

The contrast between Stage 8 (`MaxM6 = 78.54%` with `35%` 0-farm anchors) and Stage 9 (`MaxM6 = 97.21%` with `0%` 0-farm anchors, despite **much stronger** individual farming mains and **Pillar-1 PASS**) proves two structural laws of Offside Nash-PSRO:

1. **A Pure-Farming Portfolio (`0%` 0-Farm / Early-Pressure Anchors) Cannot Deter Glass-Cannon R13 Rushers:**
   - Look at `exp_farm9_cross`'s `25×25` profile: it swept all 5 pure-farming mains (`92.88%–98.75%`, `avgR = 13.7`) precisely because it sacrificed 100% of its non-farm matchup defense — losing **`99.00%`** (`396-0-4`) to `r17_s3_tempo_jugg`, **`84.75%`** (`339-0-61`) to `r17_s1_gen`, and **`91.25%`** (`365-0-35`) to `exp_farm7_cross`.
   - Look at `25×25` Symmetric Nash (`eff_sup = 6.25`): it STILL puts **`26.09%`** weight on 0-farm anchors (`r17_s3_tempo_jugg 19.44%` + `r17_s1_gen 6.65%`) AND `All-Main Core LP` puts **`38.21%`** weight on `r17_s1_gen (34.44%) + r16_s6_counter_b (3.77%)` to pin `exp_farm9_self` and `exp_farm9_cross` down from `92–97%` to **`67.09%`**.
   - **Actionable Fix for Stage 10:** Do NOT exclude all non-farming defenders via a single-exploiter sweep cutoff. Either:
     - Train a **dedicated Offside-only Stage-10 Anti-Rush / Eco-Tempo Anchor** (e.g., 0-farm or hybrid 1-farm R13 punisher that beats `exp_farm7_cross`, `exp_farm8_cross`, `exp_farm9_cross`, AND `exp_farm9_self`), OR
     - Include **`exp_farm9_cross`** and **`exp_farm9_self`** in the Stage-10 training core + anti-rush fork archive (`v2026_9`) AND enforce genuine multi-basin diversity (`mean_r <= 0.25`) in the deploy portfolio (combining `farm_s9_flagship` + `farm_s9_wB` + a true low-correlation tempo/anti-rush specialist main).
2. **Unconstrained (`forbid_subbrf_farm_p2=False`) Self-Basin Exploiters vs `87.5%` Masked Defenders:**
   - `exp_farm9_self` (`forbid_subbrf_farm_p2=False`) exploited the highly correlated late-game farming trio (`mean_r = +0.557`, `r(macro_counter, wB) = +0.945`) in `avgR = 31.2–31.6` mirrors (`90.0%–95.25%`), yet auto-lost **`100.00%`** to `exp_farm5_cross` / `exp_farm6_cross` and **`89.00%`** to `r16_s6_counter_b`.
   - Adding an aggressive mid-game rush/tempo farming main (or hybrid 1-farm R13–R15 tempo main) that crushes greedy late-game exploiters like `exp_farm9_self` (`avgR <= 16`) closes BOTH failure modes simultaneously without sacrificing Offside farming identity!
3. **Pillar 1 Is Solved:** Preserve `--forbid-subbrf-farm-p2` and `farm_s9_flagship`'s recipe (`19/20` Tier-1, `+8.12%` tail growth, `0.0000/g` `pre20_P2`, `M5 72.0%/91.5%`, `M5d 84.5%/86.0%`) as the permanent Pillar-1 blueprint!
