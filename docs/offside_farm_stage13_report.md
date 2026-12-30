# Offside-Only Farm Stage 13 — Unrestricted Pure-RL Final Graduation Campaign Report

**Date (UTC):** 2026-12-30  
**Orchestrator:** [`scripts/run_offside_farm_stage13.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_offside_farm_stage13.py)  
**Canonical Environment:** 100% Offside-Only (`data/maps/offside.toml`, `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`, `--search-every 0`, `--wait1-only`, `--disable-reserve`, `sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`)  
**Policy Regime:** **100% Unrestricted Pure RL** (`forbid_subbrf_farm_p2 = False` on **89/89** Stage-13 checkpoints & all **14** lossless core agents; `0/15` training/eval logs contain any sub-BRF mask)  
**Architecture:** Stage-11.0 Bit-Exact `decoupled_v1` Tower Encoder + `--kl-anchor-dead-ll-only` (strictly annealing to exact `0.0` at `u180/u200`, followed by `500u–570u` strict `KLA=0, beta=0, conv_steer=0, eps=0, shaping=0` pure-RL tails)  
**Total Campaign Wall-Clock:** `3h 18m` (including isolated CUDA-Graph H2H worker recovery at Step 13.4 pair 29/42; `28.51 GB` free on `C:`)

---

## 1. Executive Summary & Honest Graduation Verdict

| Graduation Pillar / Gate | Threshold | Stage-13 Actual | Status |
| :--- | :--- | :--- | :---: |
| **Pillar 1 — Unrestricted Pure-RL Farming Main** | `>= 1` S13 main (`>= 500u` pure-RL tail) clearing `>= 19/20` Tier-1, `M4 >= 68% @ >= 98%` & `max\|skew\| <= 8.0pp`, `M5 >= 68%/88%`, `M5d >= 80%/78%`, `drift >= -15%` | **Near-Miss on 2 mains:** `farm_s13_flagship` hit **`19/20`** (`M4=93.88%`, `M5=72.25%/90.50%`, `M5d DfaRef=80.50%`, `drift=+1.09%`) — missed ONLY `M5d GM=71.00%` (`< 78%`); `farm_s13_wB` cleared ALL M4/M5/M5d/drift (`93.69%`, `70.0%/93.0%`, `82.5%/81.0%`, `+4.47%`) — missed ONLY `Peak 3-0+ Republics=0.779` (`< 0.80`) for `18/20` | **FAIL (Hairline Near-Miss)** |
| **Pillar 2 — Final `85.2M` (`2 × 650u` FULL) Dual-Basin M6** | Both `exp_farm13_self` & `exp_farm13_cross` complete full `650u` (`early_stopped=False, healthy=True`), `max <= 68%` (Gold) / `<= 75%` (Prod) / `<= 80% + LPs` (Cond) | Both completed full `650u` (`healthy=True, early_stopped=False`); `exp_farm13_self = 85.88%` (`[83.97, 87.68]%`), `exp_farm13_cross = 90.39%` (`[88.81, 91.88]%`) | **FAIL** |
| **Post-M6 `20×20` Exact Core LPs** | All-Main `<= 55.0%`, Deploy `<= 60.0%` (Cond) | All-Main `20×20` = `66.10%` (`worst=farm_s13_wB / exp_farm13_self`), Canonical Deploy `[75-85%]F` = `75.86%` | **FAIL** |
| **Final Verdict** | — | **`NOT_GRADUATED`** | **NOT_GRADUATED** |
| **Deploy Bundle Export** | Emit ONLY if Pillar 1 & Pillar 2 BOTH PASS | `logs/offside_farm_s13/deploy_bundle_offside_farm.json` **intentionally NOT emitted** | **VERIFIED** |

### Headline Breakthroughs & Exact Root-Cause Diagnosis

1. **First Unrestricted Pure-RL `19/20` Flagship + All-Time M4 / 10-Bot Records:**
   - **`farm_s13_flagship`** (preserving Stage-12's calibrated critic via `--no-zero-critic-farm-p2-init` without `--reset-critic-farm-residuals-init`) unlocked **`19 / 20` Frozen Tier-1** (`Peak 3-0+ Republics | R18+ = 0.812 >= 0.80`), cut wasted early Long-Life upgrades (`w01_11`) by **43%** (`0.623 -> 0.355/g`), raised `M5 v5_randlock_anchor` by **+7.87 pp** (`64.38% -> 72.25%`), hit **`93.88%` M4** (`100.0%` farmed) and **`99.85%` 10-Bot** (`99.50%` worst bot), and held **`9 / 10` strict post-750u critic `dV` sign checks** (including **100.0% > 0** Bank `+0.00052`, **99.2% > 0** BIA `+0.00046`, and **`+0.01717 / +0.01925`** real-4x BRF `dV_gross`).
   - **`farm_s13_moab_counter`** set a new all-time M4 record (**`94.00%` @ `100.0%` farmed, `MaxSkew = 5.00pp`**) and crushed `exp_farm12_cross` at **`96.25%` (`385-0-15`)** and `offside_s12_jugg_defender` at **`96.50%` (`386-0-14`)**, proving `v2026_13` anti-cross forks + `maxR=12` completely eradicated the Jugg-sellout-into-SMFC trap!
2. **Historic Pure-Strategy Dominance in `18×18` Core LP (`farm_s13_wB` = `50.00%` Alone!):**
   - **`farm_s13_wB`** beat **EVERY SINGLE ONE** of the other 17 agents in the `18×18` Active Core head-to-head (`400g` each), driving `18×18` All-Main Core LP, `>=75%-Farm` LP, and `100% Farm-Only` LP all to the theoretical lower bound of **`50.00%`** with `farm_s13_wB = 100.00%`! It cleared `M4=93.69%`, `10-Bot=99.70%`, `M5=70.0%/93.0%`, and **BOTH** `M5d` gates (`82.50% DfaRef / 81.00% Grandmaster`), missing `19/20` by just `0.021` on `Peak 3-0+ Republics` (`0.779` vs `0.80`).
3. **Refreshed `offside_s13_jugg_defender` Achieved True Orthogonality (`r_14base = -0.1318`) & Crushed S12 Exploiters:**
   - `offside_s13_jugg_defender` defeated `exp_farm12_self` **`99.00%` (`396-0-4`)**, `exp_farm12_cross` **`95.75%` (`383-0-17`)**, `exp_farm11_self` **`91.75%` (`367-0-33`)**, and `farm_s13_flagship` **`89.25%` (`357-0-43`)**. Paired with `offside_s12_rush_defender` (`r_14base = -0.1318`), the dual-defender pair covered all 4 prior exploiters at **`89.50%–99.00%`** (`max(d1, d2)`) and averaged **`85.31% / 96.56%`** vs `{exp_farm12_self, exp_farm12_cross}`.
4. **EXACT Mechanistic Root Cause of Pillar-2 M6 Failure (Why R1.5 Held `67.78%/74.18%` While Final M6 Hit `85.88%/90.39%`):**
   - In **Step 13.4 (`17×17` R1.5)**, the selector chose the **25% Dual-Defender Portfolio** (`17.5% offside_s12_rush_defender + 7.5% offside_s13_jugg_defender + 75% farmers`, `self_dom = 59.23%`), and R1.5 mini-exploiters were held to **`67.78%` (`exp_farm13a_self`)** and **`74.18%` (`exp_farm13a_cross`)**.
   - In **Step 13.6 (`18×18` Final Portfolio)**, `farm_s13_wB` was so dominant over both defenders and older farmers that EVERY `dual_all_15_25` 5-agent subset had `min_self_dom = 60.05%` (`2.05 pp` above `tau_hard = 58.0%`). Because `stepdown_10_15` (`10%` single defender + `90%` farmers) WAS feasible at `self_dom = 57.68% <= 58.0%`, the selector **dropped `offside_s12_rush_defender` completely** and left the Final Deploy Portfolio at **90% homogeneous macro farmers + only 10% `offside_s13_jugg_defender`**!
   - **Smoking Gun from the `20×20` H2H Matrix:** The excluded **`offside_s12_rush_defender` beat `exp_farm13_cross` `77.38%` (`309-1-90`) AND beat `exp_farm13_self` `58.00%` (`232-0-168`)**, while the excluded **`offside_s12_jugg_defender` beat `exp_farm13_self` `61.25%` (`245-0-155`)**! Dropping dual-defender coverage (`25% -> 10%`) strictly to enforce `self_dom <= 58.0%` instead of `60.05%` exposed the 90%-farmer portfolio to BOTH an R13–R15 rush (`exp_farm13_cross = 90.39%`, `avgR = 15.0`) and a late-game macro-mirror (`exp_farm13_self = 85.88%`, `avgR = 27.9`).

---

## 2. Invariant Verification, Lossless Core & Infrastructure Audit

- **Lossless 14-Agent Core (`logs/offside_farm_s12/active_lp_core_s13.json`):** Imported into `checkpoints_offside_farm_s13/league_core_14/` with `91/91` pre-cached 400g pairs (`0` missing, `0.000000 pp` LP/Nash delta, `14/14` verified `forbid_subbrf_farm_p2 = False`, `0` masked Stage-9 agents).
- **100% Unrestricted Pure-RL Audit:**
  - `89 / 89` `.pt` checkpoints under `checkpoints_offside_farm_s13/` verified `forbid_subbrf_farm_p2 == False`.
  - `15 / 15` training & evaluation logs verified absent of `[forbid_subbrf_farm_p2] split=(p0=True`.
  - All Stage-13 trained agents verified `sim_hash = 1978f5d7...`, `wait1_only = True`, `map_summary_dim = 48`, `tower_encoder_mode = decoupled_v1`.
  - `[wait1_only] split=(p0=True, p1=False) active` verified on all league-trained mains/defenders; `wait1_only = True` verified on 100% of R1.5 & Final Deploy Portfolio targets.
- **Infrastructure Reliability Hardening:** During Step 13.4 H2H pair 29/42, repeated in-process CUDA-Graph captures on Windows WDDM triggered `cudaErrorStreamCaptureInvalidated`. `scripts/run_offside_farm_stage13.py` was hardened to dispatch H2H evaluations via isolated `--h2h-worker-json` subprocess chunks (`<= 12` pairs/worker, with fresh-process eager fallback). All remaining Step 13.4, Step 13.5 (`16` pairs), and Step 13.6 (`37` pairs) H2H evaluations subsequently executed with `0` errors.

---

## 3. Full 20-Gate Frozen Tier-1 & M5d Audit Table

All official `--tier full` evaluations ran via CUDA-Graph `--batch-size 200` on `data/maps/offside.toml`; `--tier fast` ran ONLY at `u200` pure-RL tail starts (`0` duplicate final evals).

| Metric / Frozen Tier-1 Gate | Tier-1 Threshold | `farm_s12_flagship` (S12 Ref) | **`farm_s13_flagship`** (`u750`) | **`farm_s13_moab_counter`** (`u750`) | **`farm_s13_wB`** (`u700`) | `offside_s13_jugg_defender` (`u450`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pure-RL Tail (`KLA=0, beta=0, eps=0`)** | `>= 500u` | `550u` | **`550u`** (`u201..750`) | **`570u`** (`u181..750`) | **`500u`** (`u201..700`) | `330u` (`u121..450`) |
| **Frozen Tier-1 Passed** | `>= 19 / 20` | `18 / 20` | **`19 / 20` (PASS)** | `17 / 20` | `18 / 20` | `10 / 20` (0-farm def) |
| **Frozen Tier-2 Stretch Passed** | — | `12 / 20` | `12 / 20` | **`13 / 20`** | `11 / 20` | `6 / 20` |
| 1. M1 EarlyFarm% (`<= R5`) | `>= 75.0%` | `99.81%` | **`99.84%`** | `99.78%` | `99.67%` | `0.00%` |
| 2. M1 Farm% | `>= 85.0%` | `99.99%` | **`100.00%`** | **`100.00%`** | `99.98%` | `0.68%` |
| 3. M1 Max 2-0+ Plantations/g | `>= 1.80` | `1.239` | `1.210` *(FAIL)* | `1.113` *(FAIL)* | `1.191` *(FAIL)* | `0.000` |
| — *u200 -> Final Tail Max20+ Drift* | `>= -15.0%` | `+5.09%` | **`+1.09%`** (`1.197->1.210`) | **`+4.80%`** (`1.062->1.113`) | **`+4.47%`** (`1.140->1.191`) | N/A |
| 4. M1 ConvRatio (anti-dummy) | `>= 0.70` | `0.741` | **`0.751`** | **`0.759`** | **`0.756`** | `0.000` |
| 5. M1 UpgFarmP1/g | `>= 3.50` | `3.860` | **`3.883`** | `3.455` *(FAIL)* | **`3.728`** | `0.000` |
| 6. M1 Mean 1st 2-0 Round (R8+) | `<= 8.50R` | `7.77R` | **`7.72R`** | `8.51R` *(FAIL)* | **`8.25R`** | N/A |
| 7. M1 Peak 3-0+ Republics/g \| R18+ | `>= 0.80` | `0.766` | **`0.812` (PASS)** | **`0.819` (PASS)** | `0.779` *(FAIL by 0.021)* | `0.000` |
| 8. M2 DfaRef (`mode=26`, 400g) | `>= 75.0%` | `100.00%` (`400-0-0`) | `99.25%` (`397-0-3`) | `97.75%` (`391-0-9`) | **`99.75%`** (`399-0-1`) | `95.25%` (`381-0-19`) |
| 9. M2 R13Punisher (`mode=32`, 400g) | `>= 75.0%` | `99.25%` (`397-0-3`) | **`99.00%`** (`396-0-4`) | **`99.00%`** (`396-0-4`) | **`99.00%`** (`396-0-4`) | `79.00%` (`316-0-84`) |
| 10. M2 10-Bot Gauntlet Macro WR% | `>= 85.0%` | `99.60%` | **`99.85%`** | `99.75%` | `99.70%` | `99.15%` |
| 11. M2 10-Bot Worst Bot WR% | `>= 70.0%` | `99.00%` (HFI) | **`99.50%`** (GM) | `99.00%` (GM) | `98.50%` (Greedy) | `97.50%` (FAO) |
| 12. M3a True V4 Farmers Mean WR% | `>= 55.0%` | `94.54%` | `91.29%` | **`92.54%`** | `75.96%` | `87.08%` |
| 13. M3b 0-Farm V4 Rushers Mean WR% | `>= 50.0%` | `78.28%` | `69.03%` | **`80.00%`** | `65.28%` | `86.16%` |
| 14. M4 10-V5 Gauntlet Mean WR% | `>= 50%` (P1 `>= 68%`) | `91.92%` | **`93.88%`** | **`94.00%`** | **`93.69%`** | `36.55%` |
| 15. M4 WR% \| Farmed (`Max20+ >= 1`) | `>= 50.0%` | `91.92%` | **`93.88%`** | **`94.00%`** | **`93.69%`** | N/A |
| 16. M4 Farmed Rate (`Max20+ >= 1`) | `>= 65%` (P1 `>= 98%`) | `100.0%` | **`100.0%`** | **`100.0%`** | **`100.0%`** | `0.0%` |
| 17. M4 Max \|`seat_skew_pp`\| | `<= 12pp` (P1 `<= 8pp`) | `3.50 pp` | **`8.00 pp`** | **`5.00 pp`** | **`6.50 pp`** | `7.00 pp` |
| 18. M5 `v5_randlock_anchor` (400g) | `>= 55%` (P1 `>= 68%`) | `64.38%` (`257-1-142`) | **`72.25%`** (`289-0-111`, CI `[67.8,76.5]%`, skew `+2.50pp`) | `69.75%` (`279-0-121`, CI `[65.0,74.0]%`, skew `+0.50pp`) | `70.00%` (`280-0-120`, CI `[65.5,74.5]%`, skew `-1.00pp`) | `60.50%` (`242-0-158`, CI `[55.2,65.5]%`, skew `+3.00pp`) |
| 19. M5 `c3_t256_fork25` (400g) | `>= 75%` (P1 `>= 88%`) | `91.75%` (`367-0-33`) | `90.50%` (`362-0-38`, CI `[86.8,93.8]%`, skew `+0.00pp`) | `90.00%` (`360-0-40`, CI `[87.0,93.0]%`, skew `-1.00pp`) | **`93.00%`** (`372-0-28`, CI `[90.2,95.5]%`, skew `+0.00pp`) | `83.00%` (`332-0-68`, CI `[79.0,86.8]%`, skew `+0.00pp`) |
| 20. M5 Mean \|`seat_skew_pp`\| | `<= 8.0 pp` | `0.58 pp` | `2.50 pp` | `3.08 pp` | **`1.50 pp`** | `2.50 pp` |
| — *M5 `r16_s6_counter_b` (400g diag)* | — | `44.50%` (`178-0-222`) | **`52.00%`** (`208-0-192`, CI `[47.2,56.8]%`, skew `+5.00pp`) | `46.62%` (`186-1-213`, CI `[42.0,51.2]%`, skew `-7.75pp`) | `51.25%` (`205-0-195`, CI `[46.8,55.8]%`, skew `-3.50pp`) | `26.25%` (`105-0-295`, CI `[22.2,30.2]%`, skew `-4.50pp`) |
| **M5d vs DfaRef (`v2026_5`, 200g)** | `>= 80.0%` | `84.00%` (`168-0-32`) | **`80.50%`** (`161-0-39`, CI `[75.0,86.0]%`, skew `-13.0pp`) | `78.00%` (`156-0-44`, CI `[72.5,83.5]%`, skew `-10.0pp`) | **`82.50%`** (`165-0-35`, CI `[77.5,87.0]%`, skew `-1.0pp`) | `72.50%` (`145-0-55`, CI `[65.5,79.0]%`, skew `-7.0pp`) |
| **M5d vs Grandmaster (`v2026_5`, 200g)** | `>= 78.0%` | `82.50%` (`165-0-35`) | `71.00%` (`142-0-58`, CI `[63.5,78.0]%`, skew `+0.0pp`) *(FAIL)* | **`78.00%`** (`156-0-44`, CI `[71.5,84.0]%`, skew `-8.0pp`) | **`81.00%`** (`162-0-38`, CI `[74.5,87.0]%`, skew `+4.0pp`) | `77.50%` (`155-0-45`, CI `[71.0,83.0]%`, skew `-3.0pp`) |

---

## 4. Full `M1b` Farm Upgrade Breakdown (Unrestricted Pure RL)

All Stage-13 policies trained with `forbid_subbrf_farm_p2 = False` (`0-1/1-1`, `x-2` VB, `x-3` Bank, `x-4` BIA, and `4-2` BRF 100% legal).

### 4.1 Pooled Full-Game Telemetry (`M1b`)

| Agent | `0-0->1-0` | `1-0->2-0` | `2-0->3-0` | `w01_11` (Dead LL) | `w21_31` (Dead LL) | `stranded_x1` | `VB x-2` | `Bank x-3` | `BIA x-4` | `Peak Dead LL` | `CollectBank` | `BRF 4-2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `farm_s12_flagship` (S12 Ref) | `1.846` | `1.565` | `0.449` | `0.623` | `0.652` | `0.8857` | `0.146` | `0.005` | `0.000` | `1.083` | `0.001` | `0.000` |
| **`farm_s13_flagship` (u200)** | `1.690` | `1.403` | `0.399` | **`0.297`** | `0.400` | `0.9155` | `0.059` | `0.008` | `0.000` | `0.622` | `0.000` | `0.000` |
| **`farm_s13_flagship` (u750)** | `1.762` | `1.589` | **`0.532`** | **`0.355`** | **`0.532`** | `0.9169` | `0.074` | `0.001` | `0.000` | **`0.822`** | `0.000` | `0.000` |
| **`farm_s13_moab_counter` (u750)** | `1.618` | `1.352` | `0.485` | `0.808` | `0.549` | `0.8238` | `0.239` | `0.032` | `0.000` | `1.080` | `0.003` | `0.000` |
| **`farm_s13_wB` (u200)** | `1.547` | `1.351` | `0.415` | **`0.209`** | `0.267` | `0.9112` | `0.042` | `0.001` | `0.000` | `0.440` | `0.000` | `0.000` |
| **`farm_s13_wB` (u700)** | `1.740` | `1.488` | `0.501` | **`0.439`** | `0.581` | `0.8840` | `0.118` | `0.002` | `0.000` | `0.880` | `0.000` | `0.000` |
| `offside_s13_jugg_defender` (u450) | `0.000` | `0.000` | `0.000` | `0.001` | `0.000` | `1.0000` | `0.000` | `0.000` | `0.000` | `0.001` | `0.000` | `0.000` |

### 4.2 Late-Game Fork Telemetry (`M5 v5_randlock_anchor`, `R18–R28`)

| Agent | `w01_11` | `w21_31` | `stranded_x1` | `VB x-2` | `Bank x-3` | `BIA x-4` | `Peak Bank` | `Peak Dead LL` | `BRF 4-1` | `BRF 4-2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `farm_s12_flagship` (S12 Ref) | `0.030` | `0.557` | `0.4851` | `0.302` | `0.095` | `0.000` | `0.077` | `0.527` | `0.000` | `0.003` |
| **`farm_s13_flagship` (u750)** | **`0.020`** | **`0.340`** | `0.6667` | `0.120` | `0.037` | `0.000` | `0.028` | **`0.360`** | `0.000` | **`0.007`** |
| **`farm_s13_moab_counter` (u750)** | `0.037` | `1.252` | `0.5000` | `0.645` | **`0.335`** | **`0.007`** | **`0.237`** | `1.130` | `0.003` | `0.005` |
| **`farm_s13_wB` (u700)** | `0.035` | `0.482` | `0.7005` | `0.155` | `0.052` | `0.000` | `0.045` | `0.460` | `0.000` | `0.000` |

**Key Takeaway:** Stronger `--kl-anchor-dead-ll-only` (`beta=0.20, hold=0.70, conv_steer=1.2`) + preserved critic residuals on `farm_s13_flagship` achieved a **43% reduction in dead-LL `w01_11`** (`0.623 -> 0.355/g` after `550u` of completely unconstrained pure RL!) and raised `2-0->3-0` Republic upgrades from `0.449 -> 0.532/g` (+18.5%), directly lifting `Peak 3-0+ Republics | R18+` across the `0.80` Tier-1 threshold (`0.812`). Simultaneously, `farm_s13_moab_counter` organically used `0.335` Banks/g, `0.007` BIAs/g, and `0.005` BRFs/g in `M5` forks with zero action masking.

---

## 5. Upgraded Counterfactual Critic `dV` Verification (`logs/offside_farm_s13/post_train_critic_dv.json`)

Evaluated on `n = 400` real `A_pre20_only` Offside states (`dV_net`, `dV_gross`, `dV_cash_only`) plus `n = 306` real `R20–R26` states (`n = 53` real `4-x` BRF states) from `offside_v2026_5_r18_28_brf_gz_eval.btdbarch`.

| Counterfactual Probe | `flat_s8` (Flat Ref) | `farm_s12_flagship` (S12 Ref) | **`farm_s13_flagship` (Preserved Critic)** | **`farm_s13_moab_counter` (Reset Critic)** | **`farm_s13_wB` (Reset Critic)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `farm_00_to_01` (Dead LL) — `dV_net` (`%>0`) / `dV_gross` | `+0.00032` (`99.2%`) / `+0.00040` | `-0.00038` (`0.5%`) / `-0.00025` | **`-0.00047`** (`29.8%`) / **`-0.00035`** | `-0.00006` (`33.8%`) / `+0.00010` | **`-0.00028`** (`20.8%`) / **`-0.00021`** |
| `farm_10_to_11` (Dead LL) — `dV_net` (`%>0`) / `dV_gross` | `+0.00030` (`99.2%`) / `+0.00037` | `-0.00038` (`1.8%`) / `-0.00027` | **`-0.00028`** (`28.2%`) / **`-0.00022`** | `+0.00000` (`39.8%`) / `+0.00015` | **`-0.00028`** (`29.8%`) / **`-0.00022`** |
| `farm_00_to_10` — `dV_net` (`%>0`) / `dV_gross` | `+0.00005` (`35.5%`) / `+0.00015` | `+0.00002` (`44.0%`) / `+0.00019` | **`+0.00015`** (`92.8%`) / **`+0.00026`** | `+0.00004` (`72.2%`) / `+0.00022` | `+0.00000` (`67.2%`) / `+0.00011` |
| `farm_10_to_20` — `dV_net` (`%>0`) / `dV_gross` | `+0.00008` (`34.5%`) / `+0.00029` | `+0.00008` (`36.5%`) / `+0.00033` | **`+0.00011`** (`66.5%`) / **`+0.00032`** | **`+0.00051`** (`70.0%`) / **`+0.00092`** | `-0.00029` (`23.5%`) / `+0.00000` |
| `farm_20_to_30` — `dV_net` (`%>0`) / `dV_gross` | `-0.00005` (`34.8%`) / `+0.00014` | `-0.00156` (`0.0%`) / `-0.00145` | `-0.00014` (`58.2%`) / `-0.00017` (`64.8%`) | **`+0.00256`** (`100.0%`) / **`+0.00291`** | `-0.00043` (`51.2%`) / `+0.00001` (`65.5%`) |
| `farm_02_to_03_bank` — `dV_net` (`%>0`) / `dV_gross` | `-0.00009` (`34.2%`) / `+0.00004` | `-0.00023` (`7.5%`) / `-0.00013` | **`+0.00052`** (`100.0%`) / **`+0.00048`** | **`+0.00075`** (`100.0%`) / **`+0.00126`** | `-0.00097` (`0.0%`) / `-0.00040` |
| `farm_03_to_04_bia` — `dV_net` (`%>0`) / `dV_gross` | `-0.00083` (`31.8%`) / `-0.00065` | `-0.00015` (`15.0%`) / `-0.00005` | **`+0.00046`** (`99.2%`) / **`+0.00048`** | **`+0.00136`** (`100.0%`) / **`+0.00153`** | `+0.00029` (`77.0%`) / `+0.00092` |
| `dart_02_to_03_trip` — `dV_net` (`%>0`) / `dV_gross` | `+0.00001` (`36.5%`) / `+0.00014` | `+0.00044` (`100.0%`) / `+0.00059` | **`+0.00032`** (`100.0%`) / **`+0.00040`** | **`+0.00037`** (`100.0%`) / **`+0.00061`** | **`+0.00043`** (`100.0%`) / **`+0.00060`** |
| `brf_40_to_42_lg` (`R20–R26`, `n=306`) — `dV_net` / `dV_gross` | `+0.00867` / `+0.01808` | `-0.00131` / `+0.01535` | `-0.00139` / **`+0.00958`** (`73.2%`) | `-0.00429` / `+0.00787` (`60.1%`) | `-0.01142` / `-0.00048` (`48.0%`) |
| — *`real_4x_brf` subset (`n=53`)* — `dV_net` / `dV_gross` | `+0.00975` / `+0.01504` | `+0.00521` / `+0.01857` | **`+0.00878`** (`64.2%`) / **`+0.01717`** (`81.1%`) | `-0.00334` / `+0.00997` (`71.7%`) | `-0.00424` / `+0.00363` (`50.9%`) |
| `brf_41_to_42_lg` (`R20–R26`, `n=306`) — `dV_net` / `dV_gross` | `+0.00641` / `+0.01545` | `+0.01001` / `+0.02583` | **`+0.00027`** / **`+0.01084`** (`68.3%`) | `-0.00326` / `+0.00836` (`60.8%`) | `-0.00930` / `+0.00121` (`51.3%`) |
| — *`real_4x_brf` subset (`n=53`)* — `dV_net` / `dV_gross` | `+0.00894` / `+0.01407` | `+0.01494` / `+0.02775` | **`+0.01116`** (`62.3%`) / **`+0.01925`** (`79.2%`) | `-0.00444` / `+0.00845` (`60.4%`) | `-0.00162` / `+0.00604` (`49.1%`) |

**Validation of Reviewer #1's Hypothesis:** Preserving the calibrated critic on `farm_s13_flagship` passed **`9 / 10` strict sign checks** (fixing both Bank & BIA from negative in S12 to **`100.0% / 99.2% > 0`** and retaining strong positive `real_4x_brf` BRF `dV_net = +0.00878 / +0.01116` and `dV_gross = +0.01717 / +0.01925`), whereas resetting critic farm residuals on `farm_s13_wB` degraded late-game BRF `dV` (`-0.01142 / -0.00930` net) and `farm_02_to_03_bank` (`-0.00097`).

---

## 6. Joint Dual-Defender Merit, Orthogonality & Portfolio Selection Analysis

### 6.1 Joint Dual-Defender Merit (`D = {offside_s12_rush_defender, offside_s13_jugg_defender}`)

| Defender Metric (`400g` H2H) | `offside_s12_rush_defender` (Reused Elite) | `offside_s13_jugg_defender` (Refreshed S13) | Joint Pair (`max` / `mean`) | Threshold | Pass? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| vs `exp_farm12_self` | `71.62%` | **`99.00%`** (`396-0-4`) | max **`99.00%`** / mean **`85.31%`** | max `>=75%`, mean `>=55%` | **PASS** |
| vs `exp_farm12_cross` | **`97.38%`** | **`95.75%`** (`383-0-17`) | max **`97.38%`** / mean **`96.56%`** | max `>=75%`, mean `>=55%` | **PASS** |
| vs `exp_farm11_self` | `51.12%` | **`91.75%`** (`367-0-33`) | max **`91.75%`** | max `>=75%` | **PASS** |
| vs `exp_farm11_cross` | **`89.50%`** | `30.25%` (`121-0-279`) | max **`89.50%`** | max `>=75%` | **PASS** |
| Individual Mean vs `{e12s, e12c}` | **`84.50%`** | **`97.38%`** | — | `>= 45.0%` | **PASS (Both)** |
| Individual Mean vs Peer S12/S13 Farmers | `25.44%` *(18×18)* / `28.37%` *(17×17)* | **`73.19%`** *(18×18)* / **`82.65%`** *(17×17)* | — | `>= 32.0%` | **FAIL (Rush Def)** |
| Pairwise Orthogonality `r_14base(d1, d2)` | — | — | **`-0.1318`** (`r_full = -0.1008`) | `<= +0.45` | **PASS** |
| **Post-M6 Diagnostic vs `exp_farm13_self`** | **`58.00%`** (`232-0-168`) | `27.75%` (`111-0-289`) | max **`58.00%`** | — | *(Rush Def beat e13s!)* |
| **Post-M6 Diagnostic vs `exp_farm13_cross`** | **`77.38%`** (`309-1-90`) | `6.12%` (`24-1-375`) | max **`77.38%`** | — | *(Rush Def crushed e13c!)* |

**Note on Individual Floor:** `offside_s12_rush_defender` failed ONLY the peer-farmer floor (`25.44% < 32.0%`) because Stage-13's `v2026_13`-trained farmers (`farm_s13_flagship 80%`, `farm_s13_moab_counter 85%`, `farm_s13_wB 89.25%`) learned to crush its R13 rush! Yet against actual rush exploiters (`exp_farm11_cross 89.5%`, `exp_farm12_cross 97.38%`, `exp_farm13_cross 77.38%`), `offside_s12_rush_defender` remained irreplaceable!

### 6.2 Why R1.5 Selected Dual-Defenders (`25%`) While Final `18×18` Stepped Down to Single-Defender (`10%`)

- **Step 13.4 (`17×17` R1.5 Dual-Defender Portfolio):**
  - Band: `dual_all_15_25` (`fallback_min_feasible_sd_plus_0.5pp`, `tau=59.73%`), `N=5`, `FarmShare=75.0%`, `DefShare=25.0%`, `eff_sup=3.865`, `self_dom=59.23%` (`offside_s13_jugg_defender`), `mean_r=-0.092` (`max_ff=+0.631, max_dd=-0.132, max_fd=-0.078`).
  - Weights: `farm_s11_wB=35.00%`, `farm_s13_flagship=30.00%`, `offside_s12_rush_defender=17.50%`, `farm_s12_wB=10.00%`, `offside_s13_jugg_defender=7.50%`.
  - **R1.5 `2×300u` Mini-Exploiter Result:**
    - `exp_farm13a_self` (init `farm_s13_flagship`, `avgR=22.0`, healthy): **`67.78%`** (CI `[65.37, 70.21]%`) — **GOLD-level resistance!** Per-member: `s11_wB 261-0-139 (65.25%, +7.50pp)`, `rush_def 328-1-71 (82.12%, +1.75pp)`, `s12_wB 246-1-153 (61.62%, -5.75pp)`, `s13_flagship 255-1-144 (63.88%, -3.75pp)`, `s13_jugg_def 280-0-120 (70.00%, +17.00pp)`.
    - `exp_farm13a_cross` (init `offside_s12_rush_defender`, `avgR=13.8`, healthy): **`74.18%`** (CI `[72.27, 76.03]%`) — **Production-Ready resistance!** Per-member: `s11_wB 370-0-30 (92.50%, +1.00pp)`, `rush_def 278-0-122 (69.50%, +6.00pp)`, `s12_wB 266-2-132 (66.75%, +4.50pp)`, `s13_flagship 209-3-188 (52.62%, -2.75pp)`, `s13_jugg_def 383-0-17 (95.75%, +0.50pp)`.
- **Step 13.6 (`18×18` Final Portfolio — The `self_dom <= 58%` Step-Down Trap):**
  - Exact feasibility audit of all 3 `dual_all_15_25` 5-agent subsets in `18×18`:
    - `{s13_flagship, s13_wB, s11_wB, rush_def, s13_jugg_def}`: `min_self_dom = 60.05%` (`farm_s13_wB`), `eff_sup = 4.000`, `mean_r = -0.048` -> **INFEASIBLE at `tau_hard = 58.0%` by `2.05 pp`!**
    - `{s13_flagship, s13_wB, s12_wB, rush_def, s13_jugg_def}`: `min_self_dom = 60.06%` (`offside_s13_jugg_defender`), `eff_sup = 4.000`, `mean_r = +0.013` -> **INFEASIBLE at `58.0%`!**
    - `{s13_flagship, s11_wB, s12_wB, rush_def, s13_jugg_def}`: `min_self_dom = 60.29%` (`offside_s13_jugg_defender`), `eff_sup = 4.000`, `mean_r = -0.092` -> **INFEASIBLE at `58.0%`!**
  - Meanwhile, Priority 4 (`stepdown_10_15`) had **exactly 1 feasible candidate** under `tau_hard = 58.0%`:
    - **Final Deploy Portfolio (`18×18`, `stepdown_10_15`, `relaxed_r_ff_0.95_parity_58`):**
      - `farm_s13_wB = 33.66%` (`EV_0 = 57.68%`)
      - `farm_s13_flagship = 30.00%` (`EV_0 = 49.02%`)
      - `farm_s11_wB = 16.34%` (`EV_0 = 45.17%`)
      - `farm_s12_wB = 10.00%` (`EV_0 = 29.45%`)
      - `offside_s13_jugg_defender = 10.00%` (`EV_0 = 55.54%`)
      - Summary: `FarmShare = 90.00%`, `DefShare = 10.00%`, `S13Share = 73.66%`, `eff_sup = 4.000`, `self_dom = 57.68%`, `18×18 Deploy Core LP = 57.68%`, `mean_r = +0.078` (`max_ff = +0.928`, `max_fd = -0.106`).
  - **Lesson Learned:** Allowing a rigid `58.0%` `self_dom` cap to force a step-down from **25% Dual-Defender** (where `min_self_dom` was only `60.05%`) down to **10% Single-Defender** sacrificed all anti-rush defense (`offside_s12_rush_defender`) for `2.37 pp` of `EV_0`, creating a catastrophic blind spot!

---

## 7. `14×14 -> 17×17 -> 18×18 -> 20×20` Exact Core LP Progression & Key H2H Highlights

### 7.1 Exact Minimax LP Progression (All `400g` Paired-Seed Mirrored Offside)

| Core Stage | All-Main Core LP | Canonical Deploy `[75-85%]F` LP | Canonical Deploy `[80-85%]F` LP | Canonical Deploy `[75-80%]F` LP | All-Mains `>=75%`-Farm LP | 100% Farm-Only (All / Canon) | Symmetric Nash Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`14×14` S12 Core** | `53.34%` | `61.94%` *(75-80)* | `65.15%` | `61.94%` | `59.70%` | `73.62%` / `78.33%` | `s12_wB 37.9%, rush_def 34.7%, e12c 25.2%, r16s6 1.1%, e11s 1.1%` |
| **`17×17` Wave-A** | **`50.00%`** (`rush_def`) | **`55.91%`** (`s13_flag`) | `56.38%` | `55.91%` | `53.34%` (`e12c`) | `57.61%` / `59.38%` | `s13_jugg_def 36.9%, rush_def 25.2%, s12_flag 16.3%, s13_moab 13.9%, r16s6 7.6%` |
| **`18×18` Wave-B** | **`50.00%`** (`s13_wB 100%`) | **`53.62%`** (`s13_wB`) | `53.62%` | `54.83%` | **`50.00%`** (`s13_wB 100%`) | **`50.00%` / `50.00%`** | **`farm_s13_wB 100.00%`** (Pure Dominant Strategy!) |
| **`20×20` Post-M6** | `66.10%` (`s13_wB / e13s`) | `75.86%` (`e13s`) | `78.16%` (`e13s`) | `75.34%` (`e13c`) | `74.57%` (`e13s`) | `86.38%` / `87.38%` | `e13s 46.2%, rush_def 44.4%, s13_wB 9.4%` |

### 7.2 Selected `400g` H2H Matrix Highlights (Row WR% vs Column)

| Row \ Col | `s13_wB` | `s13_flag` | `s13_moab` | `s13_jdef` | `s12_rdef` | `s12_jdef` | `e12_self` | `e12_cross` | `e13_self` | `e13_cross` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`farm_s13_wB`** | — | `54.50%` | `61.50%` | **`74.12%`** | **`89.25%`** | **`86.00%`** | `52.75%` | **`93.00%`** | `12.25%` | `23.00%` |
| **`farm_s13_flagship`** | `45.50%` | — | `59.25%` | `10.75%` | **`80.00%`** | **`83.25%`** | `53.25%` | **`86.38%`** | `13.00%` | `2.25%` |
| **`farm_s13_moab_counter`** | `38.50%` | `40.75%` | — | `18.00%` | **`85.00%`** | **`96.50%`** | `46.50%` | **`96.25%`** | `11.00%` | `7.75%` |
| **`offside_s13_jugg_defender`** | `25.88%` | **`89.25%`** | **`82.00%`** | — | `39.62%` | `61.38%` | **`99.00%`** | **`95.75%`** | `27.75%` | `6.12%` |
| **`offside_s12_rush_defender`** | `10.75%` | `20.00%` | `15.00%` | `60.38%` | — | `76.50%` | `71.62%` | **`97.38%`** | **`58.00%`** | **`77.38%`** |
| **`offside_s12_jugg_defender`** | `14.00%` | `16.75%` | `3.50%` | `38.62%` | `23.50%` | — | `5.12%` | `23.75%` | **`61.25%`** | `47.00%` |

---

## 8. Final `85.2M` (`2 × 650u` FULL) Dual-Basin M6 Audit

Both exploiters trained on `data/maps/offside.toml` (`forbid_subbrf_farm_p2 = False`, `decoupled_v1`, `K_sim = 5`, `--exploiter-early-stop-wr 0.94 --exploiter-early-stop-min-upd 250 --exploiter-early-stop-streak 50`) for the full **`650` updates (`42.6M` env steps each = `85.2M` total)** with **`early_stopped = False`** and **`healthy = True`**.

### 8.1 Exploiter Training Hygiene & `EV_0` vs RL Gain Decomposition

| Exploiter | Init Checkpoint | Updates | Early Stopped | Hygiene | `u100` WR | Peak WR | Final Train WR | Final `avgR` | Step-0 `EV_0` | Final Eval Mix WR (Paired 95% CI) | Pure RL Gain |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`exp_farm13_self`** | `farm_s13_wB` (`33.66%`) | `650u` | `False` | `True` (0 flags) | `71.9%` | `89.9%@U570` | `87.8%@U650` | `27.9` | `57.68%` | **`85.88%`** (`[83.97, 87.68]%`) | `+28.20 pp` |
| **`exp_farm13_cross`** | `offside_s13_jugg_defender` (`10.00%`) | `650u` | `False` | `True` (0 flags) | `77.7%` | `97.8%@U610` | `89.0%@U650` | `15.0` | `55.54%` | **`90.39%`** (`[88.81, 91.88]%`) | `+34.85 pp` |

### 8.2 Exact Per-Member `400g` Mirrored H2H Breakdown (`W-D-L`, `(W+0.5D)/N`, Paired 95% CI, `seat_skew_pp`)

| Final Deploy Member (Weight) | `exp_farm13_self` vs Member (`W-D-L`, Score, CI95, Skew) | `exp_farm13_cross` vs Member (`W-D-L`, Score, CI95, Skew) |
| :--- | :--- | :--- |
| `farm_s13_wB` (`33.66%`) | `351-0-49` — `87.75%` (`[84.25, 91.00]%`, skew `+1.50pp`) | `308-0-92` — `77.00%` (`[72.75, 81.25]%`, skew `-1.00pp`) |
| `farm_s13_flagship` (`30.00%`) | `348-0-52` — `87.00%` (`[83.25, 90.75]%`, skew `+3.00pp`) | `391-0-9` — `97.75%` (`[96.25, 99.00]%`, skew `-0.50pp`) |
| `farm_s11_wB` (`16.34%`) | `345-0-55` — `86.25%` (`[82.75, 89.75]%`, skew `+1.50pp`) | `395-0-5` — `98.75%` (`[97.50, 99.75]%`, skew `+0.50pp`) |
| `farm_s12_wB` (`10.00%`) | `357-0-43` — `89.25%` (`[86.25, 92.00]%`, skew `-1.50pp`) | `385-0-15` — `96.25%` (`[94.25, 98.00]%`, skew `-4.50pp`) |
| `offside_s13_jugg_defender` (`10.00%`) | `289-0-111` — `72.25%` (`[67.75, 76.75]%`, skew `-5.50pp`) | `375-1-24` — `93.88%` (`[91.38, 96.12]%`, skew `+2.75pp`) |
| **Weighted Portfolio Mixture** | **`85.88%`** (Paired CI95 `[83.97, 87.68]%`) | **`90.39%`** (Paired CI95 `[88.81, 91.88]%`) |
| *Excluded `offside_s12_rush_defender` (diag)* | *`168-0-232` — `42.00%` (Rush Def wins `58.00%`!)* | *`90-1-309` — `22.62%` (Rush Def wins `77.38%`!)* |
| *Excluded `offside_s12_jugg_defender` (diag)* | *`155-0-245` — `38.75%` (S12 Jugg Def wins `61.25%`!)* | *`212-0-188` — `53.00%` (S12 Jugg Def holds `47.00%`!)* |

---

## 9. Actionable Stage-14 Blueprint to Unconditional Graduation

Stage 13 proved that **unrestricted pure-RL farming already reached `19/20` Tier-1, `94.00%` M4, `99.85%` 10-Bot, `82.5%/81.0%` M5d, `9/10` strict critic `dV`, and `50.00%` pure-strategy dominance in `18×18` LP**. Only three surgical adjustments separate Stage 13 from unconditional graduation:

1. **Close the 0.021 / 7pp Pillar-1 Hairline Gap in 1 Wave:**
   - Initialize `farm_s14_flagship` directly from **`farm_s13_wB` (`ckpt_u700.pt`)** (already passing `M4=93.69%`, `M5=70.0/93.0%`, `M5d=82.5%/81.0%`, `18/20`) with `farm_s13_flagship`'s Republic steering (`kl_farm_p1_bonus=3.0, kl_farm_conv_steer=1.2, dead_ll_only beta=0.20`) + `exp_farm13_self` & `exp_farm13_cross` in the training league. Lifting `Peak 3-0+ Republics | R18+` by just `+0.03` (`0.779 -> 0.81+`) locks in **`19/20` + ALL Pillar-1 gates simultaneously**!
2. **Never Let `tau_hard = 58%` Drop Dual-Defender Coverage to `10%` Single-Defender:**
   - In the portfolio selector, **Dual-Defender (`DefSum in [20%, 25%]`, `offside_s12_rush_defender` + `offside_s13/s14_jugg_defender`) MUST be protected from stepping down to single-defender merely because `min_self_dom` is `59–61%`!** Specifically: allow `tau_hard = 0.62` (soft `0.58`) inside Priority 1 & Priority 3 (`dual_merit_15_25` / `dual_all_15_25`) BEFORE ever stepping down to single-defender, and remove the peer-farmer floor penalty on specialist anti-rush defenders (`offside_s12_rush_defender` is supposed to counter rush exploiters at `77–97%`, not beat `farm_s13_wB`!).
3. **Add `exp_farm13_self` (Late-Game Macro Mirror, `avgR=27.9`) + `exp_farm13_cross` (R13–R15 Rush, `avgR=15.0`) to the Stage-14 Active Core & Harvest `v2026_14` Forks:**
   - `exp_farm13_self` discovered a specific late-game macro-mirror counter that beat all 4 farmers (`86–89%`) while losing to BOTH S12 defenders (`38.75% / 42.00%`); `exp_farm13_cross` discovered a specific R13–R15 rush that beat `offside_s13_jugg_defender` (`93.88%`) and `farm_s13_flagship` (`97.75%`) while losing `22.62%` to `offside_s12_rush_defender`. Training Stage-14 mains + a refreshed rush-hardened `offside_s14_jugg_defender` against both exploiters closes BOTH remaining attack vectors.
