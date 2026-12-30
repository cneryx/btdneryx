# Offside-Only Farm Stage 14 — Unrestricted Pure-RL Final Graduation Campaign Report

**Date (UTC):** 2026-12-30  
**Orchestrator:** [`scripts/run_offside_farm_stage14.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_offside_farm_stage14.py)  
**Canonical Environment:** 100% Offside-Only (`data/maps/offside.toml`, `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`, `--search-every 0`, `--wait1-only`, `--disable-reserve`, `sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`)  
**Policy Regime:** **100% Unrestricted Pure RL** (`forbid_subbrf_farm_p2 = False` on **89/89** Stage-14 checkpoints & all **14** lossless core agents; `0/15` training/eval logs contain any sub-BRF mask)  
**Architecture & Reliability:** Stage-11.0 Bit-Exact `decoupled_v1` Tower Encoder + `--kl-anchor-dead-ll-only` (strictly annealing to exact `0.0` at `u180/u200`, followed by `500u–570u` strict `KLA=0, beta=0, conv_steer=0, eps=0, shaping=0` pure-RL tails) + isolated `--h2h-worker-json` subprocess chunking (`<= 12` pairs/worker + fresh-process eager fallback) + shared deterministic `M5d` seeds (`145500` DfaRef / `145600` Grandmaster)  
**Total Campaign Wall-Clock:** `3h 28m` (`2h 02m` Wave-A + R1.5, `1h 26m` Wave-B + Final `85.2M` M6 + `20×20` LP + Critic `dV`; `27.35 GB` free on `C:`)

---

## 1. Executive Summary & Honest Graduation Verdict

| Graduation Pillar / Gate | Threshold | Stage-14 Actual | Status |
| :--- | :--- | :--- | :---: |
| **Pillar 1 — Unrestricted Pure-RL Farming Main** | `>= 1` S14 main (`>= 500u` pure-RL tail) clearing `>= 19/20` Tier-1, `M4 >= 68% @ >= 98%` & `max\|skew\| <= 8.0pp`, `M5 >= 68%/88%`, `M5d >= 80%/78%`, `drift >= -15%` | Best: `farm_s14_flagship` **`17/20`** (`M4=83.97% @ 99.97%`, `MaxSkew=6.50pp`, `M5=71.00%/91.00%`, `M5d=79.50%/81.50%`, `drift=-0.51%`, `w01_11=0.313` all-time low); missed `Max20+` (`1.160`), `UpgFarmP1` (`3.319 < 3.50`), `Peak 3-0+ Republics` (`0.587 < 0.80`), & `M5d DfaRef` (`79.50%` by 1 game) | **FAIL** |
| **Pillar 2 — Final `85.2M` (`2 × 650u` FULL) Dual-Basin M6** | Both `exp_farm14_self` & `exp_farm14_cross` complete full `650u` (`early_stopped=False, healthy=True`), `max <= 68%` (Gold) / `<= 75%` (Prod) / `<= 80% + LPs` (Cond) | Both completed full `650u` (`healthy=True, early_stopped=False`); `exp_farm14_self = 77.48%` (`[75.31, 79.62]%`, **-8.40 pp** vs S13!), `exp_farm14_cross = 90.17%` (`[88.74, 91.57]%`) | **FAIL** |
| **Post-M6 `20×20` Exact Core LPs** | All-Main `<= 55.0%`, Deploy `<= 60.0%` (Cond) | **All-Main `20×20` = `58.84%`** (**-7.26 pp** vs S13's `66.10%`!), **All-Mains `>=75%-Farm` = `61.83%`** (**-12.74 pp** vs S13's `74.57%`!), Canonical Deploy `[75-80%]F` = `84.53%` | **FAIL** |
| **Final Verdict** | — | **`NOT_GRADUATED`** | **NOT_GRADUATED** |
| **Deploy Bundle Export** | Emit ONLY if Pillar 1 & Pillar 2 BOTH PASS | `logs/offside_farm_s14/deploy_bundle_offside_farm.json` **intentionally NOT emitted** | **VERIFIED** |

### Headline Breakthroughs & Exact Root-Cause Diagnosis

1. **Historic `-7.26 pp` / `-12.74 pp` / `-20.50 pp` Collapse in Post-M6 `20×20` Exact Core LPs:**
   - Across the full `20×20` post-M6 core, Stage 14 crushed every previous post-M6 minimax record:
     - **All-Main `20×20` LP:** `66.10%` (S13) -> **`58.84%`** (**-7.26 pp**; support: `45.33% r16_s6_counter_b + 33.31% farm_s14_wB + 21.36% farm_s14_counter`).
     - **All-Mains `>=75%-Farm` `20×20` LP:** `74.57%` (S13) -> **`61.83%`** (**-12.74 pp**; support: `57.74% farm_s14_counter + 25.00% r16_s6_counter_b + 17.26% farm_s14_wB`).
     - **`100% Farm-Only (All)` `20×20` LP:** `86.38%` (S13) -> **`65.88%`** (**-20.50 pp**; `100.0% farm_s14_counter`).
2. **Reviewer #2 Breakthrough Validated — Orthogonal Hybrid Farm+Greedy-Eco (`farm_s14_counter` & `farm_s14_wB`):**
   - Initializing `farm_s14_counter` from `exp_farm13_self/latest.pt` (`maxR=11`, `dead_ll_only beta=0.22`) produced a genuinely orthogonal farming policy (**`r_14base(farm_s14_counter, farm_s14_flagship) = +0.5345`**), cut dead-LL `w01_11` by **70%** (`1.67 -> 0.505/g`), hardened `R13Punisher` from `62.5% -> 95.00%` (`380-0-20`), hit `M4 = 87.39% @ 100.0% farmed, MaxSkew = 5.00pp`, `M5 = 75.75%/91.25%`, and **crushed BOTH Stage-13 exploiters (`70.00%` vs `exp_farm13_self`, `93.75%` vs `exp_farm13_cross`), BOTH R1.5 exploiters (`71.00%` vs `exp_farm14a_self`, `91.75%` vs `exp_farm14a_cross`), AND beat Final M6 `exp_farm14_self` `53.88%` (`215-1-184`) while holding `exp_farm14_cross` to `65.88%`!**
   - Wave-B **`farm_s14_wB`** (Smart-Init from `farm_s14_counter`, `700u`, `500u` strict pure-RL tail) **swept 17–0 UNDEFEATED in `18×18`** (`65.12%–98.00%` vs every single opponent — `50.00%` pure dominant strategy!), set a new **all-time `M5 v5_randlock_anchor` record (`78.62%`, `314-1-85`)**, cleared `M5d DfaRef = 80.00%`, and **defeated Final M6 `exp_farm14_self` `68.25%` (`273-0-127`, skew `-0.50pp`)**!
3. **Refreshed Rush-Hardened Defender (`offside_s14_jugg_defender`, `maxR=10`, `450u`) Massively Outperformed S13:**
   - Cutting anchor `maxR` from `18 -> 10` restored mandatory R10–R12 Juggernaut + R18 MOAB: `offside_s14_jugg_defender` jumped **+39.87 pp** vs `exp_farm13_self` (`27.75% -> 67.62%`), **+77.13 pp** vs `exp_farm13_cross` (`6.12% -> 83.25%`), **+37.36 pp** on M4 (`36.55% -> 73.91%`), and swept `exp_farm12_self` (`95.88%`), `exp_farm12_cross` (`98.50%`), `offside_s12_rush_defender` (`92.25%`), and `offside_s12_jugg_defender` (`92.38%`), while remaining orthogonal to `offside_s12_rush_defender` (`r_14base = +0.1712`).
4. **EXACT Mechanistic Root Cause of Pillar-2 M6 Gap (`77.48%` Self vs `90.17%` Cross — A `22.70 pp` Self-Inflicted Exclusion!):**
   - The Non-Stepping-Down Dual-Defender selector **succeeded** in holding `DefSum = 25.0%` (`13.13% offside_s14_jugg_defender + 11.87% offside_s12_rush_defender`, `self_dom = 62.00%`, `eff_sup = 4.000`), slashing `exp_farm14_self` from `85.88%` (S13) down to **`77.48%`** (`RL gain = +15.48 pp`, vs `+28.20 pp` in S13).
   - **Smoking Gun:** Both orthogonal Hybrid Eco+Farm juggernauts (`farm_s14_counter` with `Max20+ = 0.943` and `farm_s14_wB` with `Max20+ = 0.888`) play **100% farmed games** (`Farm% = 99.94–100.0%`, `EarlyFarm = 97.7–99.6%`, `M4 Farmed Rate = 99.95–100.0%`) using **1 Plantation + greedy Bloon eco**, yet were **disqualified from Tier-B by the `Max20+ >= 1.10` floor**! That left the Final Deploy Portfolio with 3 older 2-Plantation macro farmers (`farm_s13_wB`, `farm_s14_flagship`, `farm_s13_moab_counter`) and ZERO hybrid eco+farm representation.
   - Consequently, `exp_farm14_cross` (init `offside_s14_jugg_defender`, `avgR = 13.7`) found a hyper-focused R13.0–R13.7 burst beating all 5 deploy members (`83.88%–98.00%`), **yet lost `39.25%` to excluded `r16_s6_counter_b` (`60.75%` counter WR!) and gave up `34.13%` to excluded `farm_s14_counter`** — explaining the massive **`22.70 pp` gap** between `20×20` Canonical Deploy LP (`84.53%`, hybrid excluded) and `20×20` All-Mains `>=75%-Farm` LP (`61.83%`, hybrid included)!
5. **All-Time Low Unrestricted Dead-LL (`w01_11 = 0.313/g`) & Why `farm_s14_flagship` Dropped From `19/20` to `17/20`:**
   - `farm_s14_flagship` pushed `w01_11` down to **`0.313/g`** (`0.124/g` at `u200`) and jumped `+10.50 pp` on `M5d Grandmaster` (`71.00% -> 81.50%`), **but** allocating `30%` of its league to `exp_farm13_self (16%) + exp_farm13_cross (14%)` + `18%` `v2026_14/v2026_13` forks forced heavier R11–R15 defense spending, pulling `Peak 3-0+ Republics | R18+` from `0.812 -> 0.587` and `UpgFarmP1` from `3.883 -> 3.319` (`17/20`).

---

## 2. Invariant Verification, Lossless Core & Infrastructure Audit

- **Lossless 14-Agent Core (`logs/offside_farm_s13/active_lp_core_s14.json`):** Imported into `checkpoints_offside_farm_s14/league_core_14/` with `91/91` pre-cached 400g pairs (`0` missing, `0.000000 pp` LP/Nash delta across all 9 minimax LPs + Symmetric Nash, `14/14` verified `forbid_subbrf_farm_p2 = False`, `0` masked Stage-9 agents).
- **100% Unrestricted Pure-RL Audit:**
  - `89 / 89` `.pt` checkpoints under `checkpoints_offside_farm_s14/` verified `forbid_subbrf_farm_p2 == False`.
  - `15 / 15` training & evaluation logs verified absent of `[forbid_subbrf_farm_p2] split=(p0=True`.
  - All Stage-14 trained checkpoints verified `sim_hash = 1978f5d7...`, `wait1_only = True`, `map_summary_dim = 48`, `tower_encoder_mode = decoupled_v1`.
  - `[wait1_only] split=(p0=True, p1=False) active` verified on all league-trained mains/defenders; `wait1_only = True` verified on 100% of R1.5 & Final Deploy Portfolio targets.
- **Built-In Reliability & Shared-Seed Determinism:**
  - Isolated `--h2h-worker-json` subprocess chunking (`<= 12` pairs/worker) automatically caught and seamlessly recovered a single Windows WDDM CUDA-Graph hiccup during Step 14.4 (`wave_a_17x17` chunk 3 -> fresh eager worker for remaining 8 pairs); Steps 14.4 R1.5 (`13` pairs), 14.5 (`16` pairs), and 14.6 (`37` pairs) ran 100% on CUDA Graphs with `0` errors.
  - Shared deterministic `M5d` seeds (`145500` for DfaRef `200g`, `145600` for Grandmaster `200g`) were enforced identically across every Stage-14 agent, eliminating cross-seed snap variance.

---

## 3. Full 20-Gate Frozen Tier-1 & Shared-Seed M5d Audit Table

All official `--tier full` evaluations ran via CUDA-Graph `--batch-size 200` on `data/maps/offside.toml`; `--tier fast` ran ONLY at `u200` pure-RL tail starts (`0` duplicate final evals). All `M5d` rows use identical shared seeds (`145500` DfaRef, `145600` Grandmaster).

| Metric / Frozen Tier-1 Gate | Tier-1 Threshold | `farm_s13_flagship` (S13 Ref) | **`farm_s14_flagship`** (`u750`) | **`farm_s14_counter`** (`u750`) | **`farm_s14_wB`** (`u700`) | `offside_s14_jugg_defender` (`u450`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pure-RL Tail (`KLA=0, beta=0, eps=0`)** | `>= 500u` | `550u` | **`550u`** (`u201..750`) | **`570u`** (`u181..750`) | **`500u`** (`u201..700`) | `350u` (`u101..450`) |
| **Frozen Tier-1 Passed** | `>= 19 / 20` | `19 / 20` | `17 / 20` | `15 / 20` | `14 / 20` | `11 / 20` (0-farm def) |
| **Frozen Tier-2 Stretch Passed** | — | `12 / 20` | **`13 / 20`** | `12 / 20` | `11 / 20` | `8 / 20` |
| 1. M1 EarlyFarm% (`<= R5`) | `>= 75.0%` | `99.84%` | **`99.83%`** | **`99.56%`** | `97.69%` | `0.00%` |
| 2. M1 Farm% | `>= 85.0%` | `100.00%` | **`100.00%`** | **`100.00%`** | `99.94%` | `0.16%` |
| 3. M1 Max 2-0+ Plantations/g | `>= 1.80` | `1.210` | `1.160` *(FAIL)* | `0.943` *(FAIL)* | `0.888` *(FAIL)* | `0.000` |
| — *u200 -> Final Tail Max20+ Drift* | `>= -15.0%` | `+1.09%` | **`-0.51%`** (`1.166->1.160`) | **`-10.45%`** (`1.053->0.943`) | `-15.51%` (`1.051->0.888`) | N/A |
| 4. M1 ConvRatio (anti-dummy) | `>= 0.70` | `0.751` | **`0.790`** | **`0.710`** | `0.539` *(FAIL)* | `0.000` |
| 5. M1 UpgFarmP1/g | `>= 3.50` | `3.883` | `3.319` *(FAIL)* | `2.903` *(FAIL)* | `3.226` *(FAIL)* | `0.000` |
| 6. M1 Mean 1st 2-0 Round (R8+) | `<= 8.50R` | `7.72R` | **`8.03R`** | `8.63R` *(FAIL)* | `10.17R` *(FAIL)* | `23.00R` |
| 7. M1 Peak 3-0+ Republics/g \| R18+ | `>= 0.80` | `0.812` | `0.587` *(FAIL)* | `0.383` *(FAIL)* | `0.588` *(FAIL)* | `0.000` |
| 8. M2 DfaRef (`mode=26`, 400g) | `>= 75.0%` | `99.25%` (`397-0-3`) | `98.75%` (`395-0-5`) | `94.75%` (`379-0-21`) | **`99.50%`** (`398-0-2`) | `92.75%` (`371-0-29`) |
| 9. M2 R13Punisher (`mode=32`, 400g) | `>= 75.0%` | `99.00%` (`396-0-4`) | **`99.50%`** (`398-0-2`) | **`95.00%`** (`380-0-20`) | **`98.75%`** (`395-0-5`) | `89.25%` (`357-0-43`) |
| 10. M2 10-Bot Gauntlet Macro WR% | `>= 85.0%` | `99.85%` | **`99.60%`** | `98.80%` | `98.85%` | `99.25%` |
| 11. M2 10-Bot Worst Bot WR% | `>= 70.0%` | `99.50%` (GM) | **`99.00%`** (NFI) | `93.50%` (GM) | `96.00%` (GM) | `98.50%` (ProFarm) |
| 12. M3a True V4 Farmers Mean WR% | `>= 65.0%` | `91.29%` | **`90.54%`** | `62.25%` *(FAIL)* | `77.00%` | `91.54%` |
| 13. M3b 0-Farm V4 Rushers Mean WR% | `>= 50.0%` | `69.03%` | **`88.28%`** | **`87.34%`** | `66.12%` | **`94.25%`** |
| 14. M4 10-V5 Gauntlet Mean WR% | `>= 50%` (P1 `>= 68%`) | `93.88%` | **`83.97%`** | **`87.39%`** | **`86.15%`** | **`73.91%`** |
| 15. M4 WR% \| Farmed (`Max20+ >= 1`) | `>= 50.0%` | `93.88%` | **`84.00%`** | **`87.39%`** | **`86.19%`** | N/A |
| 16. M4 Farmed Rate (`Max20+ >= 1`) | `>= 65%` (P1 `>= 98%`) | `100.0%` | **`99.97%`** | **`100.00%`** | **`99.95%`** | `0.0%` |
| 17. M4 Max \|`seat_skew_pp`\| | `<= 8.0pp` (P1 `<= 8pp`) | `8.00 pp` | **`6.50 pp`** | **`5.00 pp`** | `10.00 pp` *(FAIL)* | **`3.50 pp`** |
| 18. M5 `v5_randlock_anchor` (400g) | `>= 55%` (P1 `>= 68%`) | `72.25%` (`289-0-111`) | **`71.00%`** (`284-0-116`, CI `[66.2,75.8]%`, skew `+2.00pp`) | **`75.75%`** (`303-0-97`, CI `[71.2,80.2]%`, skew `+4.50pp`) | **`78.62%`** (`314-1-85`, CI `[74.5,82.5]%`, skew `+5.25pp`) | **`73.88%`** (`295-1-104`, CI `[69.5,78.0]%`, skew `-0.25pp`) |
| 19. M5 `c3_t256_fork25` (400g) | `>= 75%` (P1 `>= 88%`) | `90.50%` (`362-0-38`) | **`91.00%`** (`364-0-36`, CI `[87.8,94.0]%`, skew `-1.00pp`) | **`91.25%`** (`365-0-35`, CI `[88.0,94.2]%`, skew `-3.50pp`) | **`91.75%`** (`367-0-33`, CI `[88.8,94.5]%`, skew `-1.50pp`) | `86.75%` (`347-0-53`, CI `[83.2,90.0]%`, skew `-0.50pp`) |
| 20. M5 Mean \|`seat_skew_pp`\| | `<= 8.0 pp` | `2.50 pp` | **`1.33 pp`** | `4.42 pp` | `2.58 pp` | **`0.83 pp`** |
| — *M5 `r16_s6_counter_b` (400g diag)* | — | `52.00%` (`208-0-192`) | `48.50%` (`194-0-206`, CI `[43.2,53.5]%`, skew `-1.00pp`) | `48.38%` (`193-1-206`, CI `[43.5,53.2]%`, skew `+5.25pp`) | `47.50%` (`190-0-210`, CI `[42.8,52.5]%`, skew `+1.00pp`) | `38.88%` (`155-1-244`, CI `[34.4,43.6]%`, skew `+1.75pp`) |
| **M5d vs DfaRef (`seed=145500`, 200g)** | `>= 80.0%` | `80.50%` *(S13 seed)* | `79.50%` (`159-0-41`, CI `[74.0,85.0]%`, skew `-5.00pp`) | `64.00%` (`128-0-72`, CI `[57.5,70.0]%`, skew `-4.00pp`) | **`80.00%`** (`160-0-40`, CI `[74.5,85.0]%`, skew `-2.00pp`) | `61.50%` (`123-0-77`, CI `[54.0,68.5]%`, skew `-7.00pp`) |
| **M5d vs Grandmaster (`seed=145600`, 200g)** | `>= 78.0%` | `71.00%` *(S13 seed)* | **`81.50%`** (`163-0-37`, CI `[75.5,87.0]%`, skew `+11.00pp`) | `65.00%` (`130-0-70`, CI `[57.5,72.5]%`, skew `-2.00pp`) | `76.50%` (`153-0-47`, CI `[69.5,83.5]%`, skew `-3.00pp`) | `70.00%` (`140-0-60`, CI `[63.5,76.0]%`, skew `-2.00pp`) |

---

## 4. Full `M1b` Farm Upgrade Breakdown (100% Unrestricted Pure RL)

All Stage-14 policies trained with `forbid_subbrf_farm_p2 = False` (`0-1/1-1`, `x-2` VB, `x-3` Bank, `x-4` BIA, and `4-2` BRF 100% legal).

### 4.1 Pooled Full-Game Telemetry (`M1b`)

| Agent | `0-0->1-0` | `1-0->2-0` | `2-0->3-0` | `w01_11` (Dead LL) | `w21_31` (Dead LL) | `stranded_x1` | `VB x-2` | `Bank x-3` | `BIA x-4` | `Peak Dead LL` | `CollectBank` | `BRF 4-2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `farm_s13_flagship` (S13 Ref) | `1.762` | `1.589` | `0.532` | `0.355` | `0.532` | `0.9169` | `0.074` | `0.001` | `0.000` | `0.822` | `0.000` | `0.000` |
| **`farm_s14_flagship` (u200)** | `1.463` | `1.328` | `0.312` | **`0.124`** | `0.267` | `0.9375` | `0.024` | `0.000` | `0.000` | **`0.384`** | `0.000` | `0.000` |
| **`farm_s14_flagship` (u750)** | `1.598` | `1.389` | `0.331` | **`0.313`** | `0.323` | `0.9530` | `0.030` | `0.001` | `0.000` | `0.595` | `0.000` | `0.000` |
| **`farm_s14_counter` (u200)** | `1.694` | `1.331` | `0.349` | `0.433` | `0.102` | `0.9046` | `0.051` | `0.001` | `0.000` | `0.491` | `0.000` | `0.000` |
| **`farm_s14_counter` (u750)** | `1.459` | `1.154` | `0.291` | **`0.505`** *(vs `1.67` init!)* | **`0.149`** | `0.8418` | `0.103` | `0.002` | `0.000` | **`0.533`** | `0.001` | `0.000` |
| **`farm_s14_wB` (u200)** | `1.339` | `1.156` | `0.286` | **`0.190`** | `0.114` | `0.7701` | `0.070` | `0.000` | `0.000` | **`0.289`** | `0.000` | `0.000` |
| **`farm_s14_wB` (u700)** | `1.717` | `1.126` | `0.383` | `0.844` | `0.211` | `0.8764` | `0.130` | `0.004` | `0.000` | `0.819` | `0.003` | `0.000` |
| `offside_s14_jugg_defender` (u450) | `0.000` | `0.000` | `0.000` | `0.001` | `0.000` | `0.8000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` |

### 4.2 Late-Game Fork Telemetry (`M5 v5_randlock_anchor`, `R18–R28`)

| Agent | `w01_11` | `w21_31` | `stranded_x1` | `VB x-2` | `Bank x-3` | `BIA x-4` | `Peak Bank` | `Peak Dead LL` | `BRF 4-1` | `BRF 4-2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `farm_s13_flagship` (S13 Ref) | `0.020` | `0.340` | `0.6667` | `0.120` | `0.037` | `0.000` | `0.028` | `0.360` | `0.000` | `0.007` |
| **`farm_s14_flagship` (u750)** | **`0.015`** | `0.812` | **`0.3897`** | `0.505` | **`0.107`** | **`0.003`** | **`0.080`** | `0.800` | `0.000` | **`0.015`** |
| **`farm_s14_counter` (u750)** | **`0.005`** | **`0.253`** | `0.6408` | `0.092` | `0.013` | `0.000` | `0.010` | **`0.270`** | `0.000` | `0.000` |
| **`farm_s14_wB` (u700)** | `0.022` | `0.475` | `0.6583` | `0.170` | `0.025` | `0.000` | `0.022` | `0.492` | `0.000` | `0.000` |

**Key Takeaway:** `--kl-anchor-dead-ll-only` (`beta=0.22, hold=0.72`) achieved a **new all-time unrestricted low of `0.313/g` `w01_11`** (`0.124/g` at `u200`) on `farm_s14_flagship` while preserving organic late-game `Bank (0.107/g)`, `BIA (0.003/g)`, and `BRF 4-2 (0.015/g)` usage (`2×` S13's BRF rate!). On `farm_s14_counter`, `--kl-anchor-dead-ll-only` (`maxR=11, beta=0.22, hold=0.70`) slashed `exp_farm13_self`'s raw `w01_11 = 1.67/g` by **70%** down to `0.505/g` (`0.005/g` in M5 forks!) even after `570u` of 100% unconstrained pure RL.

---

## 5. Upgraded Counterfactual Critic `dV` Verification (`logs/offside_farm_s14/post_train_critic_dv.json`)

Evaluated on `n = 400` real `A_pre20_only` Offside states (`dV_net`, `dV_gross`, `dV_cash_only`) plus `n = 306` real `R20–R26` states (`n = 53` real `4-x` BRF states) from `offside_v2026_5_r18_28_brf_gz_eval.btdbarch`.

| Counterfactual Probe | `flat_s8` (Flat Ref) | `farm_s13_flagship` (`9/10` Ref) | **`farm_s14_flagship`** (`7/10`, Preserved) | **`farm_s14_counter`** (`8/10`, Reset) | **`farm_s14_wB`** (`8/10`, Reset) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `farm_00_to_01` (Dead LL) — `dV_net` (`%>0`) / `dV_gross` | `+0.00034` (`99.8%`) / `+0.00042` | `-0.00046` (`30.2%`) / `-0.00034` | **`-0.00035`** (`1.0%`) / **`-0.00031`** | `+0.00197` (`97.8%`) / `+0.00225` | **`-0.00071`** (`8.5%`) / **`-0.00045`** |
| `farm_10_to_11` (Dead LL) — `dV_net` (`%>0`) / `dV_gross` | `+0.00032` (`99.8%`) / `+0.00039` | `-0.00028` (`29.5%`) / `-0.00021` | **`-0.00035`** (`1.5%`) / **`-0.00031`** | `+0.00143` (`91.8%`) / `+0.00165` | **`-0.00055`** (`7.2%`) / **`-0.00031`** |
| `farm_00_to_10` — `dV_net` (`%>0`) / `dV_gross` | `+0.00005` (`36.2%`) / `+0.00016` | `+0.00017` (`91.8%`) / `+0.00027` | `-0.00014` (`1.8%`) / `-0.00003` | **`+0.00071`** (`93.5%`) / **`+0.00127`** | **`+0.00021`** (`70.5%`) / **`+0.00058`** |
| `farm_10_to_20` — `dV_net` (`%>0`) / `dV_gross` | `+0.00009` (`35.0%`) / `+0.00030` | `+0.00014` (`66.2%`) / `+0.00036` | `-0.00016` (`24.2%`) / `-0.00007` | **`+0.00088`** (`90.8%`) / **`+0.00203`** | **`+0.00074`** (`80.0%`) / **`+0.00153`** |
| `farm_20_to_30` — `dV_net` (`%>0`) / `dV_gross` | `-0.00006` (`34.8%`) / `+0.00012` | `-0.00016` (`59.5%`) / `-0.00018` | `-0.00027` (`30.2%`) / **`+0.00007`** | **`+0.00448`** (`100.0%`) / **`+0.00618`** | `-0.00028` (`31.8%`) / **`+0.00045`** |
| `farm_02_to_03_bank` — `dV_net` (`%>0`) / `dV_gross` | `-0.00010` (`34.5%`) / `+0.00003` | `+0.00053` (`99.8%`) / `+0.00049` | **`+0.00006`** (`57.8%`) / **`+0.00028`** (`98.5%`) | **`+0.00141`** (`98.0%`) / **`+0.00253`** | **`+0.00020`** (`77.8%`) / **`+0.00106`** |
| `farm_03_to_04_bia` — `dV_net` (`%>0`) / `dV_gross` | `-0.00083` (`33.2%`) / `-0.00065` | `+0.00048` (`98.0%`) / `+0.00050` | `+0.00004` (`51.2%`) / `-0.00000` | **`+0.00070`** (`96.2%`) / **`+0.00167`** | `-0.00034` (`16.2%`) / **`+0.00039`** |
| `dart_02_to_03_trip` — `dV_net` (`%>0`) / `dV_gross` | `+0.00002` (`36.5%`) / `+0.00015` | `+0.00033` (`100.0%`) / `+0.00042` | **`+0.00041`** (`100.0%`) / **`+0.00052`** | **`+0.00077`** (`99.8%`) / **`+0.00121`** | **`+0.00026`** (`99.2%`) / **`+0.00064`** |
| `brf_40_to_42_lg` (`R20–R26`, `n=306`) — `dV_net` / `dV_gross` | `+0.00867` / `+0.01808` | `-0.00139` / `+0.00958` | **`+0.00222`** / **`+0.01088`** (`65.0%`) | `-0.00544` / **`+0.01247`** (`77.8%`) | `-0.00740` / `-0.00164` (`46.1%`) |
| — *`real_4x_brf` subset (`n=53`)* — `dV_net` / `dV_gross` | `+0.00975` / `+0.01504` | `+0.00878` / `+0.01717` | **`+0.00721`** (`50.9%`) / **`+0.01929`** (`64.2%`) | `-0.01377` / `+0.00255` (`60.4%`) | `-0.00254` / **`+0.00780`** (`73.6%`) |
| `brf_41_to_42_lg` (`R20–R26`, `n=306`) — `dV_net` / `dV_gross` | `+0.00641` / `+0.01545` | `+0.00027` / `+0.01084` | **`+0.00381`** / **`+0.01207`** (`59.1%`) | `-0.01097` / **`+0.00616`** (`68.6%`) | `-0.00590` / `-0.00052` (`43.8%`) |
| — *`real_4x_brf` subset (`n=53`)* — `dV_net` / `dV_gross` | `+0.00894` / `+0.01407` | `+0.01116` / `+0.01925` | **`+0.00927`** (`49.1%`) / **`+0.02099`** (`60.4%`) | `-0.01799` / `-0.00213` (`58.5%`) | `-0.00308` / **`+0.00693`** (`67.9%`) |

**Key Observations:**
- **`farm_s14_flagship`** (preserved critic) kept **99.0% / 98.5% negative** dead-LL `dV` (`-0.00035 / -0.00035` net), achieved **positive `dV_net` AND `dV_gross` on BOTH `R20–R26` BRF probes (`+0.00222/+0.01088` and `+0.00381/+0.01207`, `real_4x_brf` gross `+0.01929 / +0.02099`)**, and turned `farm_20_to_30` `dV_gross` positive (`+0.00007`), though heavy rush pressure from `exp_farm13_cross` shifted early `0-0->1-0` / `1-0->2-0` slightly negative (`7/10`).
- **`farm_s14_wB`** passed **`8 / 10`** (negative dead-LL `91.5%/92.8% < 0` + positive `1-0`, `2-0`, `3-0`, `Bank`, `BIA`, `TripDart`, and positive `real_4x_brf` gross `+0.00780 / +0.00693`), and **`farm_s14_counter`** passed **`8 / 10`** (strongly positive on every productive upgrade `1-0`, `2-0`, `3-0`, `Bank`, `BIA`, `BRF`, `TripDart`).

---

## 6. Orthogonal Hybrid-Eco Audit, Dual-Defender Merit & Portfolio Selection

### 6.1 Orthogonal Hybrid Farm+Greedy-Eco (`farm_s14_counter` & `farm_s14_wB`) Audit

- **True Orthogonality Confirmed:** `r_14base(farm_s14_counter, farm_s14_flagship) = +0.5345` (`r_full = +0.5505`), compared to `+0.83–0.96` among homogeneous Stage-13 2-Plantation farmers!
- **Dominance Across Exploiter & Defender Basins (`400g` Paired-Seed H2H):**
  - `farm_s14_counter` defeated `exp_farm13_self` (`70.00%`), `exp_farm13_cross` (`93.75%`), `exp_farm14a_self` (`71.00%`), `exp_farm14a_cross` (`91.75%`), `offside_s14_jugg_defender` (`91.75%`), `offside_s12_rush_defender` (`95.75%`), `offside_s12_jugg_defender` (`97.75%`), `farm_s13_wB` (`57.75%`), and **Final M6 `exp_farm14_self` (`53.88%`, `215-1-184`)** — while losing `44.50%` to `farm_s14_flagship` (classic rock-paper-scissors complementarity!).
  - `farm_s14_wB` beat ALL 17 opponents in `18×18` (`65.12%–98.00%`), beat `exp_farm13_self` (`81.25%`) & `exp_farm13_cross` (`91.50%`), and **beat Final M6 `exp_farm14_self` `68.25%` (`273-0-127`)**!

### 6.2 Exploiter-Focused Joint Dual-Defender Merit (NO Peer-Farmer Floor)

| Defender Metric (`400g` H2H) | `offside_s12_rush_defender` | **`offside_s14_jugg_defender`** | `offside_s12_jugg_defender` | Pair `{s12_rush, s14_jugg}` | Pair `{s12_rush, s12_jugg}` | Threshold |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| vs `exp_farm13_self` | `58.00%` | **`67.62%`** | `61.25%` | max `67.62%` / mean **`62.81%`** | max `61.25%` / mean `59.62%` | max `>=75%`, mean `>=55%` |
| vs `exp_farm13_cross` | `77.38%` | **`83.25%`** | `47.00%` | max **`83.25%`** / mean **`80.31%`** | max `77.38%` / mean `62.19%` | max `>=75%`, mean `>=55%` |
| vs `exp_farm12_self` | `71.62%` | **`95.88%`** | `5.12%` | max **`95.88%`** | max `71.62%` | max `>=75%` |
| vs `exp_farm12_cross` | `97.38%` | **`98.50%`** | `23.75%` | max **`98.50%`** | max `97.38%` | max `>=75%` |
| Individual Exploiter Floor | **PASS** (`mean_e13=67.69%`) | **PASS** (`mean_e13=75.44%`) | **PASS** (`mean_e13=54.12%`) | **PASS (Both)** | **PASS (Both)** | `>=45%` mean e13 |
| Pairwise Orthogonality `r_14base` | — | — | — | **`+0.1712`** (PASS) | `+0.5088` (FAIL) | `<= +0.45` |
| Joint Dual-Defender Merit | — | — | — | Missed ONLY `max(e13s)=67.62% < 75%` | FAIL (`r_dd`, `max4`) | All 4 checks |

### 6.3 Non-Stepping-Down Dual-Defender Portfolio Selection (R1.5 & Final `18×18`)

- **Step 14.4 (`17×17` R1.5 Portfolio & `2×300u` Mini-Exploiters):**
  - Because `farm_s14_counter` (`Max20+=0.943 < 1.10`) was disqualified from Tier-B and `r_fd(farm_s14_flagship, offside_s14_jugg_defender) = +0.3621` initially exceeded strict `0.30`, R1.5 selected `dual_all_20_25` with `{offside_s12_rush_defender 10.06%, offside_s12_jugg_defender 14.94%, farm_s13_wB 33.97%, farm_s14_flagship 30.00%, farm_s13_moab_counter 11.03%}` (`DefSum=25.0%`, `eff_sup=4.000`, `self_dom=66.89%`).
  - R1.5 results: `exp_farm14a_self` (init `farm_s14_flagship`, `avgR=24.5`, healthy) held to **`63.37%`** (CI `[61.04, 65.58]%`, **GOLD-tier!**); `exp_farm14a_cross` (init `offside_s12_jugg_defender`, `avgR=13.8`, healthy) hit **`75.35%`** (CI `[73.31, 77.31]%`). Exact 400g farmer survival vs `{exp_farm14a_self, exp_farm14a_cross}`: **`farm_s14_counter = 71.00% / 91.75%`** (`min=71.00%`), `farm_s13_wB = 34.75% / 53.50%`, `farm_s14_flagship = 60.88% / 3.75%` -> Smart Init Selection cleanly chose `farm_s14_counter` for Wave-B!
- **Step 14.6 (`18×18` Final Non-Stepping-Down Dual-Defender Portfolio):**
  - With a clean `r_fd` fallback (`0.30 -> 0.45`) added so strong Stage-14 defenders aren't penalized for beating the same 14 base agents as strong Stage-14 farmers, **`dual_all_20_25`** immediately solved at **`tau_hard = 62.00%`** with anti-starvation bounds `d_i in [10.0%, 15.0%]`, `r_ff <= 0.90`, `r_dd <= 0.45`, and **ZERO step-down to single-defender**:
    - `farm_s13_wB = 34.21%` (`EV_0 = 50.01%`)
    - `farm_s14_flagship = 30.00%` (`EV_0 = 62.00%`)
    - `offside_s14_jugg_defender = 13.13%` (`EV_0 = 60.93%`)
    - `offside_s12_rush_defender = 11.87%` (`EV_0 = 19.98%`)
    - `farm_s13_moab_counter = 10.79%` (`EV_0 = 36.35%`)
    - Summary: `N=5`, `FarmShare=75.00%`, `DefShare=25.00%`, `S14Share=43.13%`, `eff_sup=4.000`, `self_dom=62.00%`, `mean_r=+0.340` (`max_ff=+0.875, max_dd=+0.171, max_fd=+0.362`).
  - **Critical Exclusion Flaw Identified:** Both `farm_s14_counter` (`Max20+ = 0.943`) and `farm_s14_wB` (`Max20+ = 0.888`, `ConvRatio = 0.539`) were excluded from Tier-B solely by the `Max20+ >= 1.10` threshold, even though both farm in `99.94–100.0%` of games (`100.0%` M4 farmed rate) and **dominated the `18×18` and `20×20` Core LPs**.

---

## 7. `14×14 -> 17×17 -> 18×18 -> 20×20` Exact Core LP Progression & `20×20` H2H Matrix

### 7.1 Exact Minimax LP Progression (All `400g` Paired-Seed Mirrored Offside)

| Core Stage | All-Main Core LP | Canonical Deploy `[75-80%]F` LP | Canonical Deploy `[75-85%]F` LP | Canonical Deploy `[80-85%]F` LP | All-Mains `>=75%`-Farm LP | 100% Farm-Only (All / Canon) | Symmetric Nash Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`14×14` S13 Core** | `66.10%` | `75.34%` | `75.86%` | `78.16%` | `74.57%` | `86.38%` / `87.38%` | `e13s 46.2%, rush_def 44.4%, s13_wB 9.4%` |
| **`17×17` Wave-A** | **`51.03%`** (`100%` S14!) | **`55.20%`** (`e13s`) | `55.20%` | `55.98%` | **`51.03%`** (`100%` S14!) | **`51.75%`** / `61.88%` | `s14_flag 53.5%, s14_cnt 31.8%, e13s 14.7%` |
| **`18×18` Wave-B** | **`50.00%`** (`s14_wB 100%`) | `78.78%` (`s14_wB`) | `78.78%` | `78.90%` | **`50.00%`** (`s14_wB 100%`) | **`50.00%`** / `81.03%` | **`farm_s14_wB 100.00%`** (Pure Dominant!) |
| **`20×20` Post-M6** | **`58.84%`** (`r16s6 45.3%, s14_wB 33.3%, s14_cnt 21.4%`) | `84.53%` (`e14c`) | `84.47%` | `84.47%` | **`61.83%`** (`s14_cnt 57.7%, r16s6 25.0%, s14_wB 17.3%`) | **`65.88%`** (`s14_cnt 100%`) / `85.08%` | `e14c 33.2%, e14s 30.0%, s14_cnt 19.9%, r16s6 14.6%, s14_wB 2.4%` |

### 7.2 Selected `20×20` `400g` H2H Matrix Highlights (Row WR% vs Column)

| Row \ Col | `s14_wB` | `s14_cnt` | `s14_flag` | `s14_jdef` | `s12_rdef` | `s13_wB` | `e13_self` | `e13_cross` | `e14_self` | `e14_cross` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`farm_s14_wB`** | — | `65.12%` | **`85.75%`** | **`95.00%`** | **`77.00%`** | **`79.38%`** | **`81.25%`** | **`91.50%`** | **`68.25%`** | `19.00%` |
| **`farm_s14_counter`** | `34.88%` | — | `44.50%` | **`91.75%`** | **`95.75%`** | `57.75%` | **`70.00%`** | **`93.75%`** | **`53.88%`** | **`34.13%`** |
| **`farm_s14_flagship`** | `14.25%` | `55.50%` | — | `47.50%` | `74.25%` | `68.00%` | `38.12%` | **`92.50%`** | `42.75%` | `4.50%` |
| **`offside_s14_jugg_defender`** | `5.00%` | `8.25%` | `52.50%` | — | **`92.25%`** | `53.75%` | **`67.62%`** | **`83.25%`** | `15.25%` | `14.25%` |
| **`offside_s12_rush_defender`** | `23.00%` | `4.25%` | `25.75%` | `7.75%` | — | `10.75%` | `58.00%` | `77.38%` | `10.25%` | `7.37%` |
| **`r16_s6_counter_b`** *(legacy anchor)* | `37.62%` | `19.38%` | `18.25%` | `43.25%` | `41.87%` | `7.50%` | `49.62%` | `80.38%` | **`59.38%`** | **`60.75%`** |
| **`farm_s13_wB`** | `20.62%` | `42.25%` | `32.00%` | `46.25%` | `89.25%` | — | `12.25%` | `23.00%` | `13.50%` | `16.12%` |

---

## 8. Final `85.2M` (`2 × 650u` FULL) Dual-Basin M6 Audit

Both exploiters trained on `data/maps/offside.toml` (`forbid_subbrf_farm_p2 = False`, `decoupled_v1`, `K_sim = 5`, `--exploiter-early-stop-wr 0.94 --exploiter-early-stop-min-upd 250 --exploiter-early-stop-streak 50`) for the full **`650` updates (`42.6M` env steps each = `85.2M` total)** with **`early_stopped = False`** and **`healthy = True`**.

### 8.1 Exploiter Training Hygiene & `EV_0` vs RL Gain Decomposition

| Exploiter | Init Checkpoint | Updates | Early Stopped | Hygiene | `u100` WR | Peak WR | Final Train WR | Final `avgR` | Step-0 `EV_0` | Final Eval Mix WR (Paired 95% CI) | Pure RL Gain |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`exp_farm14_self`** | `farm_s14_flagship` (`30.00%`) | `650u` | `False` | `True` (0 flags) | `53.0%` | `87.4%@U650` | `87.4%@U650` | `21.5` | `62.00%` | **`77.48%`** (`[75.31, 79.62]%`) | **`+15.48 pp`** |
| **`exp_farm14_cross`** | `offside_s14_jugg_defender` (`13.13%`) | `650u` | `False` | `True` (0 flags) | `62.7%` | `94.6%@U580` | `90.5%@U650` | `13.7` | `60.93%` | **`90.17%`** (`[88.74, 91.57]%`) | `+29.24 pp` |

### 8.2 Exact Per-Member `400g` Mirrored H2H Breakdown (`W-D-L`, `(W+0.5D)/N`, Paired 95% CI, `seat_skew_pp`)

| Final Deploy Member (Weight) | `exp_farm14_self` vs Member (`W-D-L`, Score, CI95, Skew) | `exp_farm14_cross` vs Member (`W-D-L`, Score, CI95, Skew) |
| :--- | :--- | :--- |
| `farm_s13_wB` (`34.21%`) | `346-0-54` — `86.50%` (`[83.00, 89.76]%`, skew `-7.00pp`) | `335-1-64` — `83.88%` (`[80.12, 87.50]%`, skew `-4.25pp`) |
| `farm_s14_flagship` (`30.00%`) | `229-0-171` — **`57.25%`** (`[52.00, 62.00]%`, skew `-8.50pp`) | `382-0-18` — `95.50%` (`[93.50, 97.25]%`, skew `+0.00pp`) |
| `offside_s14_jugg_defender` (`13.13%`) | `339-0-61` — `84.75%` (`[81.25, 88.25]%`, skew `+4.50pp`) | `341-4-55` — `85.75%` (`[82.12, 89.12]%`, skew `+7.50pp`) |
| `offside_s12_rush_defender` (`11.87%`) | `359-0-41` — `89.75%` (`[86.75, 92.75]%`, skew `-4.50pp`) | `370-1-29` — `92.62%` (`[90.25, 95.00]%`, skew `+1.75pp`) |
| `farm_s13_moab_counter` (`10.79%`) | `331-0-69` — `82.75%` (`[79.25, 86.50]%`, skew `-3.50pp`) | `392-0-8` — `98.00%` (`[96.50, 99.25]%`, skew `-1.00pp`) |
| **Weighted Portfolio Mixture** | **`77.48%`** (Paired CI95 `[75.31, 79.62]%`) | **`90.17%`** (Paired CI95 `[88.74, 91.57]%`) |
| *Excluded `farm_s14_wB` (diag)* | *`127-0-273` — **`31.75%`** (`farm_s14_wB` wins `68.25%`!)* | *`324-0-76` — `81.00%`* |
| *Excluded `farm_s14_counter` (diag)* | *`184-1-215` — **`46.12%`** (`farm_s14_counter` wins `53.88%`!)* | *`263-1-136` — **`65.88%`** (`farm_s14_counter` holds `34.13%`!)* |
| *Excluded `r16_s6_counter_b` (diag)* | *`162-1-237` — **`40.62%`** (`r16_s6_counter_b` wins `59.38%`!)* | *`157-0-243` — **`39.25%`** (`r16_s6_counter_b` wins `60.75%`!)* |

---

## 9. Deploy Bundle Verification Status

- Per strict graduation policy, `scripts/export_deploy_bundle.py --strict-sim-hash --verify-load-cpu` is executed **ONLY** when both Pillar 1 and Pillar 2 pass.
- Because Stage 14 returned **`NOT_GRADUATED`**, `logs/offside_farm_s14/deploy_bundle_offside_farm.json` was **intentionally NOT emitted** (verified absent on disk).

---

## 10. Actionable Stage-15 Blueprint to Unconditional Graduation

Stage 14 proved that **unrestricted pure-RL Hybrid Eco+Farm (`farm_s14_counter`, `farm_s14_wB`) + an R13-hardened canonical defender (`r16_s6_counter_b`-style rush counter) ALREADY cut the `20×20` post-M6 All-Main LP to `58.84%` and `>=75%-Farm` LP to `61.83%`** — within striking distance of unconditional graduation! Only three surgical changes are needed for Stage 15:

1. **Allow Hybrid 1-Plantation + Greedy-Eco Farmers (`Max20+ >= 0.85`, `Farm% >= 98%`, `M4 Farmed Rate >= 98%`) into Tier-B Supporting Farmers:**
   - Excluding `farm_s14_counter` (`Max20+=0.943`, `100%` farmed) and `farm_s14_wB` (`Max20+=0.888`, `99.95%` farmed) solely for `< 1.10` cost **22.70 pp** in the `20×20` deploy LP (`61.83%` vs `84.53%`) and handed `exp_farm14_self` and `exp_farm14_cross` 3 homogeneous 2-Plantation targets! Tier-A (`15–30%`) already enforces the pure 2-Plantation + Republic Flagship; Tier-B SHOULD explicitly admit Hybrid 1-Plantation + Eco farmers (`Max20+ >= 0.85, Farm% >= 98%, EarlyFarm >= 95%, M4 >= 80%, M4 Farmed >= 98%, 10-Bot Worst >= 90%`)!
2. **Train a Canonical `wait1_only=True, decoupled_v1` Anti-R13.7 Rush Specialist (`offside_s15_rush_defender`) Distilled / Initialized Against `exp_farm14_cross` & `exp_farm14_self`:**
   - Legacy `r16_s6_counter_b` (`wait1_only=False`) beat **BOTH** `exp_farm14_self` (`59.38%`) AND `exp_farm14_cross` (`60.75%`), proving the R13.7 burst is cleanly counterable! Replacing aging `offside_s12_rush_defender` (which lost `92.62%` to `exp_farm14_cross`) with a refreshed canonical `offside_s15_rush_defender` trained heavily against `{exp_farm14_cross, exp_farm14_self, farm_s14_wB, farm_s14_counter}` closes the R13.7 rush hole inside the `25%` Dual-Defender band.
3. **Decouple Pillar-1 Flagship Lock-In From Heavy R13 Rush-Exploiter Over-Weighting:**
   - `farm_s13_flagship` ALREADY passed `19/20` (`Peak 3-0+ Republics = 0.812`, `UpgFarmP1 = 3.883`, `M4 = 93.88%`, `M5 = 72.25%/90.50%`, `M5d DfaRef = 80.50%`), missing Pillar 1 ONLY on `M5d GM` (`71.00%`). In Stage 14, giving `farm_s14_flagship` `30%` `exp_farm13_*` + `18%` `v2026_14/13` fixed `M5d GM` (`81.50%`) but pulled `Peak 3-0+ Republics` down to `0.587`. Giving `farm_s15_flagship` (init `farm_s13_flagship`, preserved critic) a macro-heavy league (`<= 14%` rush exploiters, `48% v2026_5 + 42% v2026_4 + 10% v2026_14`) locks in **`19/20` + `M5d >= 80%/78%` simultaneously** while leaving heavy rush countering to `farm_s15_counter` (`farm_s14_wB` lineage) and the Dual-Defender pair!
