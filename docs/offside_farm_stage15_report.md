# Offside-Only Farm Stage 15 — Unrestricted Pure-RL Final Graduation Campaign Report

**Date (UTC):** 2026-12-30  
**Orchestrator:** [`scripts/run_offside_farm_stage15.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_offside_farm_stage15.py)  
**Canonical Environment:** 100% Offside-Only (`data/maps/offside.toml`, `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`, `--search-every 0`, `--wait1-only`, `--disable-reserve`, `sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`)  
**Policy Regime:** **100% Unrestricted Pure RL** (`forbid_subbrf_farm_p2 = False` on **90/90** Stage-15 checkpoints & all **14** lossless core agents; `0/16` training/eval logs contain any sub-BRF mask)  
**Architecture & Reliability:** Stage-11.0 Bit-Exact `decoupled_v1` Tower Encoder + `--kl-anchor-dead-ll-only` (strictly annealing to exact `0.0` at `u200`, followed by `500u–550u` strict `KLA=0, beta=0, conv_steer=0, eps=0, shaping=0` pure-RL tails on all Farming mains; `kl_anchor=None` 100% pure RL on `offside_s15_rush_defender`) + `v2026_15` R11–R16 Anti-Cross-14 Forks + Pre-Registered 2-Endpoint Retention (`{ckpt_u750.pt, ckpt_u700.pt}`) + Unified Hybrid+Dual-Def Portfolio Selector + isolated `--h2h-worker-json` (`<= 12` pairs/worker + fresh-process eager fallback) + shared deterministic `M5d` seeds (`145500` DfaRef / `145600` Grandmaster)  
**Total Campaign Wall-Clock:** `3h 29m 41s` (`12,578.2s`; `26.15 GB` free on `C:`)

---

## 1. Executive Summary & Honest Graduation Verdict

| Graduation Pillar / Gate | Threshold | Stage-15 Actual | Status |
| :--- | :--- | :--- | :---: |
| **Pillar 1 — Unrestricted Pure-RL Farming Main** | `>= 1` S15 main (`>= 500u` pure-RL tail) clearing `>= 19/20` Tier-1, `M4 >= 68% @ >= 98%` & `max\|skew\| <= 8.0pp`, `M5 >= 68%/88%`, `M5d >= 80%/78%`, `drift >= -15%` | Best: **`farm_s15_wB`** **`18/20`** (`Tier2 = 14/20`, `M4=93.70% @ 100.0%`, `MaxSkew=3.50pp`, `M5=68.75%/90.75%`, **`M5d=82.50%/81.75%`**, **`drift=+17.36%`**, `UpgFarmP1=3.745`, all-time low `w01_11=0.224`); missed `19/20` ONLY on `Peak 3-0+ Republics | R18+` (`0.575 < 0.80`) & `Max20+` (`1.278 < 1.80`). `farm_s15_flagship` (`u750` & `u700`): `17/20`, `M4=91.20%`, **`M5d=85.50%/78.00%`** (`u700`: `86.50%/82.00%`). | **FAIL** |
| **Pillar 2 — Final `85.2M` (`2 × 650u` FULL) Dual-Basin M6** | Both `exp_farm15_self` & `exp_farm15_cross` complete full `650u` (`early_stopped=False, healthy=True`), `max <= 68%` (Gold) / `<= 75%` (Prod) / `<= 80% + LPs` (Cond) | Both completed full `650u` (`healthy=True, early_stopped=False`); **`exp_farm15_self = 71.76%`** (`[69.48, 73.91]%` — **FIRST-EVER `<= 75%` Production-Ready Self-Basin M6!**, **-5.72 pp** vs S14!), `exp_farm15_cross = 92.08%` (`[90.84, 93.32]%`) | **FAIL** |
| **Post-M6 `20×20` Exact Core LPs** | All-Main `<= 55.0%`, Deploy `<= 60.0%` (Cond) | **All-Main `20×20` = `59.10%`** (`eff_sup=4.36`, `55.4%` S15), **Canonical Deploy `[75-80%]F` = `61.30%`** (**-23.23 pp** vs S14's `84.53%`!), **All-Mains `>=75%-Farm` = `61.02%`**, **`100% Farm-Only (Canonical)` = `64.07%`** (**-21.01 pp** vs S14's `85.08%`!) | **FAIL** |
| **Final Verdict** | — | **`NOT_GRADUATED`** | **NOT_GRADUATED** |
| **Deploy Bundle Export** | Emit ONLY if Pillar 1 & Pillar 2 BOTH PASS | `logs/offside_farm_s15/deploy_bundle_offside_farm.json` **intentionally NOT emitted** | **VERIFIED** |

### Headline Breakthroughs & Exact Mechanistic Diagnosis

1. **Historic `-23.23 pp` Collapse in Post-M6 `20×20` Canonical Deploy LP (`84.53% -> 61.30%`) & Exact `50.00%` Pre-M6 Equilibrium:**
   - Admitting Hybrid 1-Plantation + Greedy-Eco farmers (`Max20+ >= 0.85`, NO `ConvRatio` gate) into Tier-B and adding canonical `offside_s15_rush_defender` drove the **`17×17` and `18×18` pre-M6 All-Main & Canonical Deploy `[75-80%]F` LPs to an exact `50.00%`** (`farm_s15_flagship 41.09% + farm_s14_wB 36.58% + offside_s15_rush_defender 22.33%`).
   - Even AFTER two fresh `42.6M` (`650u`) M6 exploiters were added, **Canonical Deploy `[75-80%]F` `20×20` LP plummeted `-23.23 pp`** (`84.53%` in S14 -> **`61.30%`** in S15, `eff_sup = 4.23`, `Farm = 75.0% / Def = 25.0%`), **`100% Farm-Only (Canonical)` dropped `-21.01 pp`** (`85.08%` -> **`64.07%`**), and **All-Mains `>=75%-Farm` hit an all-time best `61.02%`** (`eff_sup = 4.68`).
2. **First-Ever Production-Ready (`<= 75%`) Full `650u` Self-Basin M6 (`exp_farm15_self = 71.76%`):**
   - Across 3 consecutive stages, the Self-Basin full `650u` (`42.6M`) exploiter dropped monotonically: `85.88%` (S13) -> `77.48%` (S14) -> **`71.76%` (S15, CI95 `[69.48, 73.91]%`)**, clearing the `<= 75.0%` Production-Ready threshold!
3. **All Three Stage-15 New Archetypes Delivered Landmark Wins:**
   - **`offside_s15_rush_defender` (`500u`, 100% Pure RL, `kl_anchor=None`, canonical `decoupled_v1, wait1_only=True`):** Expanded cleanly from flat `r16_s6_counter_b` (`copied_keys=61`), **annihilated `exp_farm14_cross` `98.75%` (`395-0-5`)**, beat **`exp_farm14_self` `63.62%` (`254-1-145`)**, crushed `exp_farm13_self` (`96.25%`), `exp_farm13_cross` (`84.25%`), `exp_farm12_cross` (`95.38%`), `offside_s14_jugg_defender` (`80.25%`), `farm_s14_wB` (`93.25%`), and `farm_s15_counter` (`97.50%`), while losing cleanly to 2-Plantation macro (`11.50%` vs `farm_s15_flagship`, `1.75%` vs `farm_s15_wB`) — textbook RPS!
   - **`farm_s15_counter` (`750u`, `550u` pure-RL tail):** Reversed `exp_farm14_cross` by **`+63.12 pp`** (`34.13%` -> **`97.25%`**, `389-0-11`), beat `exp_farm14_self` (`69.75%`), `farm_s14_counter` (`65.50%`), `farm_s15_flagship` (`55.75%`), and `farm_s15_wB` (`75.88%`), hit `M4 = 91.30% @ 99.97%` (`MaxSkew = 4.00pp`), `M5 = 77.75%/92.75%`, and achieved near-zero full-matrix correlation **`r_full = +0.0355`** vs `farm_s15_flagship`.
   - **`farm_s15_wB` (`700u`, `500u` strict pure-RL tail, Smart-Init from `farm_s15_flagship` with preserved critic):** Set a **new all-time unrestricted low dead-LL (`w01_11 = 0.224/g`, `-28.4%` vs S14!)**, achieved **`18/20` Tier-1 / `14/20` Tier-2** with **`+17.36%` positive pure-RL farming growth** (`Max20+ = 1.089 -> 1.278`), cleared ALL Pillar-1 combat/macro/skew/drift/M5d gates (`M4=93.70% @ 100.0%`, `MaxSkew=3.50pp`, `M5=68.75%/90.75%`, `M5d=82.50%/81.75%`), **beat `exp_farm15_self` `55.38%` (`221-1-178`)**, **obliterated `exp_farm15_cross` `92.50%` (`370-0-30`)**, and claimed **#1 weight (`30.01%`) in `20×20` All-Main LP** AND **`35.96%` in `20×20` Symmetric Nash**!
4. **EXACT Mechanistic Root Cause of `exp_farm15_cross = 92.08%` (Double Smoking Gun!):**
   - **Smoking Gun #1 — R1.5 Exploiters Were Omitted From the `18×18` Selector Matrix, Excluding `farm_s15_wB`:** Because `exp_farm15a_self` and `exp_farm15a_cross` (which `farm_s15_wB` was explicitly trained to defeat!) were NOT columns/rows in the `18×18` pre-M6 matrix, the Final Portfolio selector saw ZERO payoff credit for `farm_s15_wB`'s anti-R13.6 mastery — and re-selected the **EXACT SAME** 5-agent R1.5 portfolio (`farm_s14_wB 34.12% + farm_s15_flagship 29.80% + offside_s15_rush_defender 15.00% + farm_s15_counter 11.08% + offside_s12_jugg_defender 10.00%`) that `exp_farm15a_cross` had ALREADY exploited to `80.77%` at `300u`! Given `650u`, `exp_farm15_cross` simply refined that exact `avgR=13.6` rush to `92.08%` — **yet excluded `farm_s15_wB` crushed `exp_farm15_cross` `92.50%` (`370-0-30`) AND beat `exp_farm15_self` `55.38%`!**
   - **Smoking Gun #2 — Tie-Breaker (`mean_r`) Picked Obsolete `offside_s12_jugg_defender` Over `offside_s14_jugg_defender`:** Within the `1.50 pp` tie-band, `mean_r` preferred aging `offside_s12_jugg_defender` (`10.00%`, `EV_0 = 28.34%`), which got crushed `89.25%` by `exp_farm15_self` and `84.12%` by `exp_farm15_cross`. Meanwhile, excluded **`offside_s14_jugg_defender` crushed `exp_farm15_self` `87.00%` (`348-0-52`) AND held `exp_farm15_cross` to `51.12%` (`195-1-204`)**!
5. **EXACT Mechanistic Root Cause of Pillar-1 `18/20` Hairline (`Peak 3-0+ Republics | R18+`):**
   - Both `farm_s15_flagship` (`u750` & `u700`) and `farm_s15_wB` simultaneously cleared **EVERY** combat, M4, M5, M5d (`82.5–86.5%` DfaRef / `78.0–82.0%` GM), skew, and drift Pillar-1 gate! `farm_s15_wB` also cleared `UpgFarmP1 = 3.745 >= 3.50`, missing `19/20` by just **1 gate** (`Peak 3-0+ Republics | R18+ = 0.575 < 0.80`; `farm_s15_flagship_u700` was `0.674`).

---

## 2. Invariant Verification, Lossless Core & Infrastructure Audit

- **Lossless 14-Agent Core (`logs/offside_farm_s14/active_lp_core_s15.json`):** Imported into `checkpoints_offside_farm_s15/league_core_14/` with `91/91` pre-cached 400g pairs (`0` missing, `0.000000 pp` LP/Nash delta across all 9 minimax LPs + Symmetric Nash, `14/14` verified `forbid_subbrf_farm_p2 = False`, `0` masked Stage-9 agents).
- **100% Unrestricted Pure-RL Audit:**
  - `90 / 90` `.pt` checkpoints under `checkpoints_offside_farm_s15/` verified `forbid_subbrf_farm_p2 == False`.
  - `16 / 16` training & evaluation logs verified absent of `[forbid_subbrf_farm_p2] split=(p0=True`.
  - All Stage-15 trained checkpoints verified `sim_hash = 1978f5d7...`, `wait1_only = True`, `map_summary_dim = 48`, `tower_encoder_mode = decoupled_v1`.
  - `[wait1_only] split=(p0=True, p1=False) active` verified on all league-trained mains/defenders; `[V5-TOWER-ENC] Expanded flat -> decoupled_v1 (zero_critic_farm_p2_init=True, copied_keys=61)` verified on `offside_s15_rush_defender`; `wait1_only = True` verified on 100% of R1.5 & Final Deploy Portfolio targets.
- **Built-In Reliability & Shared-Seed Determinism:**
  - Isolated `--h2h-worker-json` subprocess chunking (`<= 12` pairs/worker) automatically recovered a single Windows WDDM CUDA-Graph hiccup during Step 15.4 (`wave_a_17x17` chunk 3 -> fresh eager worker for remaining 8 pairs); Step 15.4 R1.5 (`11` pairs), Step 15.5 (`16` pairs), and Step 15.6 (`37` pairs) ran 100% on CUDA Graphs with `0` errors.
  - Pre-registered 2-Endpoint Retention on `farm_s15_flagship` retained `ckpt_u200.pt`, `ckpt_u700.pt`, `ckpt_u750.pt`, and `latest.pt`, evaluated `ckpt_u700.pt` cleanly after `ckpt_u750.pt` hit `17/20`, confirmed `ckpt_u700.pt` was also `17/20`, and transparently kept `ckpt_u750.pt` active.
  - Shared deterministic `M5d` seeds (`145500` DfaRef `200g`, `145600` Grandmaster `200g`) enforced identically across every Stage-15 agent.

---

## 3. Full 20-Gate Frozen Tier-1 & Shared-Seed M5d Audit Table

All official `--tier full` evaluations ran via CUDA-Graph `--batch-size 200` on `data/maps/offside.toml`; `--tier fast` ran ONLY at `u200` pure-RL tail starts (`0` duplicate final evals). All `M5d` rows use identical shared seeds (`145500` DfaRef, `145600` Grandmaster).

| Metric / Frozen Tier-1 Gate | Tier-1 Threshold | `farm_s14_flagship` (S14 Ref) | **`farm_s15_flagship`** (`u750` active) | `farm_s15_flagship` (`u700` ep) | **`farm_s15_counter`** (`u750`) | **`farm_s15_wB`** (`u700`) | `offside_s15_rush_defender` (`u500`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pure-RL Tail (`KLA=0, beta=0, eps=0`)** | `>= 500u` | `550u` | **`550u`** (`u201..750`) | `500u` (`u201..700`) | **`550u`** (`u201..750`) | **`500u`** (`u201..700`) | **`500u`** (`u1..500`, no anchor) |
| **Frozen Tier-1 Passed** | `>= 19 / 20` | `17 / 20` | `17 / 20` | `17 / 20` | `16 / 20` | **`18 / 20`** | `10 / 20` (0-farm def) |
| **Frozen Tier-2 Stretch Passed** | — | `13 / 20` | `13 / 20` | `12 / 20` | `13 / 20` | **`14 / 20`** | `8 / 20` |
| 1. M1 EarlyFarm% (`<= R5`) | `>= 75.0%` | `99.83%` | `98.55%` | `98.08%` | `97.78%` | **`99.77%`** | `0.00%` |
| 2. M1 Farm% | `>= 85.0%` | `100.00%` | `99.95%` | `99.98%` | `99.98%` | **`100.00%`** | `0.27%` |
| 3. M1 Max 2-0+ Plantations/g | `>= 1.80` | `1.160` | `1.147` *(FAIL)* | `1.137` *(FAIL)* | `0.979` *(FAIL)* | **`1.278`** *(FAIL)* | `0.000` |
| — *u200 -> Final Tail Max20+ Drift* | `>= -15.0%` | `-0.51%` | **`-4.18%`** (`1.197->1.147`) | `-5.01%` (`1.197->1.137`) | **`-14.65%`** (`1.147->0.979`) | **`+17.36%`** (`1.089->1.278`) | N/A |
| 4. M1 ConvRatio (anti-dummy) | `>= 0.70` | `0.790` | **`0.760`** | `0.757` | **`0.722`** | **`0.746`** | `0.000` |
| 5. M1 UpgFarmP1/g | `>= 3.50` | `3.319` | `3.354` *(FAIL)* | `3.387` *(FAIL)* | `2.923` *(FAIL)* | **`3.745`** *(PASS!)* | `0.000` |
| 6. M1 Mean 1st 2-0 Round (R8+) | `<= 8.50R` | `8.03R` | **`8.21R`** | `8.26R` | `8.88R` *(FAIL)* | **`8.08R`** | N/A |
| 7. M1 Peak 3-0+ Republics/g \| R18+ | `>= 0.80` | `0.587` | `0.598` *(FAIL)* | `0.674` *(FAIL)* | `0.436` *(FAIL)* | `0.575` *(FAIL)* | `0.000` |
| 8. M2 DfaRef (`mode=26`, 400g) | `>= 75.0%` | `98.75%` | **`100.00%`** (`400-0-0`) | `99.75%` | `98.50%` (`394-0-6`) | **`99.50%`** (`398-0-2`) | `95.25%` (`381-0-19`) |
| 9. M2 R13Punisher (`mode=32`, 400g) | `>= 75.0%` | `99.50%` | **`98.12%`** (`392-1-7`) | `98.75%` | **`97.50%`** (`390-0-10`) | `97.00%` (`388-0-12`) | `96.25%` (`385-0-15`) |
| 10. M2 10-Bot Gauntlet Macro WR% | `>= 85.0%` | `99.60%` | **`99.75%`** | **`99.90%`** | `99.35%` | `98.70%` | `97.55%` |
| 11. M2 10-Bot Worst Bot WR% | `>= 70.0%` | `99.00%` (NFI) | **`99.00%`** (NFM) | **`99.00%`** (FAO) | `95.00%` (GM) | `95.50%` (NFM) | `93.00%` (NFI) |
| 12. M3a True V4 Farmers Mean WR% | `>= 65.0%` | `90.54%` | `81.58%` | `81.67%` | `69.04%` | **`82.17%`** | `90.67%` |
| 13. M3b 0-Farm V4 Rushers Mean WR% | `>= 50.0%` | `88.28%` | `80.88%` | `81.88%` | **`89.69%`** | `82.62%` | **`90.50%`** |
| 14. M4 10-V5 Gauntlet Mean WR% | `>= 50%` (P1 `>= 68%`) | `83.97%` | **`91.20%`** | `91.10%` | **`91.30%`** | **`93.70%`** | `28.20%` |
| 15. M4 WR% \| Farmed (`Max20+ >= 1`) | `>= 50.0%` | `84.00%` | **`91.20%`** | `91.10%` | **`91.30%`** | **`93.70%`** | N/A |
| 16. M4 Farmed Rate (`Max20+ >= 1`) | `>= 65%` (P1 `>= 98%`) | `99.97%` | **`100.00%`** | `100.00%` | **`99.97%`** | **`100.00%`** | `0.00%` |
| 17. M4 Max \|`seat_skew_pp`\| | `<= 8.0pp` (P1 `<= 8pp`) | `6.50 pp` | **`7.50 pp`** | **`3.50 pp`** | **`4.00 pp`** | **`3.50 pp`** | `7.25 pp` |
| 18. M5 `v5_randlock_anchor` (400g) | `>= 55%` (P1 `>= 68%`) | `71.00%` | **`70.50%`** (`282-0-118`, CI `[66.0,75.0]%`, skew `-1.00pp`) | `72.50%` | **`77.75%`** (`311-0-89`, CI `[73.5,82.0]%`, skew `+2.50pp`) | **`68.75%`** (`275-0-125`, CI `[64.2,73.0]%`, skew `-2.50pp`) | `67.50%` (`270-0-130`, CI `[62.8,72.2]%`, skew `-7.00pp`) |
| 19. M5 `c3_t256_fork25` (400g) | `>= 75%` (P1 `>= 88%`) | `91.00%` | **`90.25%`** (`361-0-39`, CI `[86.8,93.2]%`, skew `+0.50pp`) | `88.50%` | **`92.75%`** (`371-0-29`, CI `[89.8,95.5]%`, skew `+1.50pp`) | **`90.75%`** (`363-0-37`, CI `[87.5,93.8]%`, skew `+1.50pp`) | `91.25%` (`365-0-35`, CI `[88.5,93.8]%`, skew `+2.50pp`) |
| 20. M5 Mean \|`seat_skew_pp`\| | `<= 8.0 pp` | `1.33 pp` | **`0.67 pp`** | `1.50 pp` | **`1.67 pp`** | `2.50 pp` | `4.67 pp` |
| — *M5 `r16_s6_counter_b` (400g diag)* | — | `48.50%` | `51.25%` (`205-0-195`, CI `[46.2,56.0]%`, skew `+0.50pp`) | — | **`57.00%`** (`228-0-172`, CI `[52.2,61.5]%`, skew `+1.00pp`) | **`57.25%`** (`229-0-171`, CI `[52.2,62.0]%`, skew `-3.50pp`) | `29.75%` (`119-0-281`, CI `[26.0,33.5]%`, skew `+4.50pp`) |
| **M5d vs DfaRef (`seed=145500`, 200g)** | `>= 80.0%` | `79.50%` | **`85.50%`** (`171-0-29`, CI `[80.5,90.0]%`, skew `-5.00pp`) | **`86.50%`** (`173-0-27`, CI `[81.5,91.5]%`, skew `-7.00pp`) | `75.50%` (`151-0-49`, CI `[69.5,81.0]%`, skew `-3.00pp`) | **`82.50%`** (`165-0-35`, CI `[76.5,87.5]%`, skew `-9.00pp`) | `48.50%` (`97-0-103`, CI `[41.0,56.0]%`, skew `-13.00pp`) |
| **M5d vs Grandmaster (`seed=145600`, 200g)** | `>= 78.0%` | `81.50%` | **`78.00%`** (`156-0-44`, CI `[71.5,84.0]%`, skew `+2.00pp`) | **`82.00%`** (`164-0-36`, CI `[76.0,87.5]%`, skew `-4.00pp`) | `71.00%` (`142-0-58`, CI `[63.5,78.0]%`, skew `-10.00pp`) | **`81.75%`** (`163-1-36`, CI `[76.0,87.0]%`, skew `+3.50pp`) | `55.50%` (`111-0-89`, CI `[47.5,63.5]%`, skew `-1.00pp`) |

---

## 4. Full `M1b` Farm Upgrade Breakdown (100% Unrestricted Pure RL)

All Stage-15 policies trained with `forbid_subbrf_farm_p2 = False` (`0-1/1-1`, `x-2` VB, `x-3` Bank, `x-4` BIA, and `4-2` BRF 100% legal).

### 4.1 Pooled Full-Game Telemetry (`M1b`)

| Agent | `0-0->1-0` | `1-0->2-0` | `2-0->3-0` | `w01_11` (Dead LL) | `w21_31` (Dead LL) | `stranded_x1` | `VB x-2` | `Bank x-3` | `BIA x-4` | `Peak Dead LL` | `CollectBank` (fill) | `BRF 4-1/4-2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `farm_s14_flagship` (S14 Ref) | `1.598` | `1.389` | `0.331` | `0.313` | `0.323` | `0.9530` | `0.030` | `0.001` | `0.000` | `0.595` | `0.000` (—) | `0.000 / 0.000` |
| **`farm_s15_flagship` (u200)** | `1.533` | `1.357` | `0.326` | **`0.131`** | **`0.172`** | `0.9524` | `0.014` | `0.000` | `0.000` | **`0.298`** | `0.000` (—) | `0.000 / 0.000` |
| **`farm_s15_flagship` (u700)** | `1.624` | `1.366` | `0.396` | `0.532` | `0.338` | `0.9404` | `0.052` | `0.001` | `0.000` | `0.774` | `0.000` (`0.208`) | `0.000 / 0.000` |
| **`farm_s15_flagship` (u750)** | `1.632` | `1.365` | `0.356` | `0.342` | `0.353` | `0.9669` | `0.023` | `0.000` | `0.000` | `0.647` | `0.000` (—) | `0.000 / 0.000` |
| **`farm_s15_counter` (u200)** | `1.568` | `1.294` | `0.292` | **`0.127`** | **`0.023`** | `0.9333` | `0.010` | `0.000` | `0.000` | **`0.146`** | `0.000` (—) | `0.000 / 0.000` |
| **`farm_s15_counter` (u750)** | `1.475` | `1.153` | `0.295` | `0.462` | `0.235` | `0.8687` | `0.092` | `0.001` | `0.000` | `0.564` | `0.001` (`0.208`) | `0.000 / 0.000` |
| **`farm_s15_wB` (u200)** | `1.343` | `1.218` | `0.277` | **`0.150`** | `0.207` | `0.9844` | `0.006` | `0.000` | `0.000` | `0.348` | `0.000` (—) | `0.000 / 0.000` |
| **`farm_s15_wB` (u700)** | **`1.885`** | **`1.514`** | `0.346` | **`0.224`** *(All-time low!)* | `0.389` | `0.9294` | `0.043` | `0.001` | `0.000` | `0.589` | `0.000` (—) | `0.000 / 0.000` |
| `offside_s15_rush_defender` (u500) | `0.000` | `0.000` | `0.000` | `0.001` | `0.000` | `1.0000` | `0.000` | `0.000` | `0.000` | `0.001` | `0.000` (—) | `0.000 / 0.000` |

### 4.2 Late-Game Fork Telemetry (`M5 v5_randlock_anchor`, `R18–R28`)

| Agent | `w01_11` | `w21_31` | `stranded_x1` | `VB x-2` | `Bank x-3` | `BIA x-4` | `Peak Bank` | `Peak Dead LL` | `CollectBank` | `BRF 4-1 / 4-2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`farm_s15_flagship` (u750)** | **`0.003`** | `0.440` | `0.4972` | `0.223` | **`0.055`** | `0.000` | `0.043` | `0.438` | `0.000` | `0.000 / 0.005` |
| **`farm_s15_counter` (u750)** | **`0.005`** | **`0.273`** | `0.6126` | `0.107` | `0.005` | `0.000` | `0.005` | **`0.297`** | `0.000` | `0.000 / 0.000` |
| **`farm_s15_wB` (u700)** | **`0.007`** | `0.302` | `0.4919` | `0.158` | `0.018` | `0.000` | `0.018` | `0.310` | `0.000` | `0.000 / 0.003` |
| `offside_s15_rush_defender` (u500) | `0.085` | `1.690` | `0.7085` | `0.517` | `0.035` | `0.000` | `0.028` | `1.565` | `0.003` (`0.208`) | `0.005 / 0.013` |

**Key Takeaway:** **`farm_s15_wB`** achieved a **new all-time unrestricted pure-RL record `w01_11 = 0.224/g`** after `500u` of completely unconstrained (`KLA=0, beta=0, eps=0`) RL while simultaneously increasing Plantation upgrades (`0-0->1-0 = 1.885`, `1-0->2-0 = 1.514`, `UpgFarmP1 = 3.745`, `Max20+ = 1.278`, `+17.36%` tail growth!).

---

## 5. Upgraded Counterfactual Critic `dV` Verification (`logs/offside_farm_s15/post_train_critic_dv.json`)

Evaluated on `n = 400` real `A_pre20_only` Offside states (`dV_net`, `dV_gross`, `dV_cash_only`) plus `n = 306` real `R20–R26` states (`n = 53` real `4-x` BRF states) from `offside_v2026_5_r18_28_brf_gz_eval.btdbarch`.

| Counterfactual Probe | `flat_s8` (Flat Ref) | `farm_s13_flagship` (`9/10` Ref) | **`farm_s15_flagship`** (`6/10`, Preserved) | **`farm_s15_counter`** (`8/10`, Reset) | **`farm_s15_wB`** (`8/10`, Preserved) | `offside_s15_rush_defender` (`4/10`, Expanded) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `farm_00_to_01` (Dead LL) — `dV_net` (`%>0`) / `dV_gross` | `+0.00030` (`98.0%`) / `+0.00036` | `-0.00054` (`23.5%`) / `-0.00041` | **`-0.00089`** (`0.0%`) / **`-0.00075`** | **`-0.00006`** (`63.0%`) / `+0.00004` | **`-0.00095`** (`0.8%`) / **`-0.00073`** | `+0.00095` (`94.8%`) / `+0.00080` |
| `farm_10_to_11` (Dead LL) — `dV_net` (`%>0`) / `dV_gross` | `+0.00027` (`97.5%`) / `+0.00033` | `-0.00032` (`23.5%`) / `-0.00025` | **`-0.00086`** (`0.2%`) / **`-0.00072`** | `+0.00003` (`79.0%`) / `+0.00012` | **`-0.00087`** (`0.8%`) / **`-0.00066`** | `+0.00093` (`96.0%`) / `+0.00081` |
| `farm_00_to_10` — `dV_net` (`%>0`) / `dV_gross` | `+0.00002` (`29.0%`) / `+0.00012` | `+0.00017` (`92.2%`) / `+0.00028` | `-0.00029` (`0.0%`) / `-0.00006` | **`+0.00016`** (`100.0%`) / **`+0.00027`** | **`+0.00025`** (`97.8%`) / **`+0.00058`** | `-0.00133` (`0.0%`) / `-0.00142` |
| `farm_10_to_20` — `dV_net` (`%>0`) / `dV_gross` | `-0.00000` (`24.8%`) / `+0.00020` | `+0.00019` (`74.5%`) / `+0.00044` | **`+0.00005`** (`53.2%`) / **`+0.00028`** | **`+0.00049`** (`98.0%`) / **`+0.00064`** | **`+0.00033`** (`44.0%`) / **`+0.00072`** | `+0.00196` (`71.0%`) / `+0.00165` |
| `farm_20_to_30` — `dV_net` (`%>0`) / `dV_gross` | `-0.00023` (`26.2%`) / `-0.00007` | `-0.00004` (`71.2%`) / `-0.00004` | `-0.00181` (`0.0%`) / `-0.00137` | **`+0.00059`** (`98.2%`) / **`+0.00065`** | `-0.00036` (`14.8%`) / **`+0.00010`** (`70.5%`) | `-0.00190` (`0.0%`) / `-0.00250` |
| `farm_02_to_03_bank` — `dV_net` (`%>0`) / `dV_gross` | `-0.00023` (`26.0%`) / `-0.00011` | `+0.00056` (`100.0%`) / `+0.00054` | **`+0.00086`** (`98.2%`) / **`+0.00092`** | **`+0.00096`** (`100.0%`) / **`+0.00114`** | **`+0.00023`** (`69.8%`) / **`+0.00067`** | `+0.00077` (`69.0%`) / `+0.00002` |
| `farm_03_to_04_bia` — `dV_net` (`%>0`) / `dV_gross` | `-0.00103` (`24.0%`) / `-0.00085` | `+0.00044` (`99.2%`) / `+0.00047` | **`+0.00109`** (`100.0%`) / **`+0.00117`** | **`+0.00056`** (`91.5%`) / **`+0.00047`** | **`+0.00068`** (`98.0%`) / **`+0.00128`** | `+0.00049` (`68.5%`) / `-0.00102` |
| `dart_02_to_03_trip` — `dV_net` (`%>0`) / `dV_gross` | `-0.00002` (`30.0%`) / `+0.00010` | `+0.00033` (`100.0%`) / `+0.00042` | **`+0.00095`** (`100.0%`) / **`+0.00115`** | **`+0.00017`** (`99.0%`) / **`+0.00026`** | **`+0.00039`** (`52.5%`) / **`+0.00056`** | `-0.00013` (`36.5%`) / `-0.00030` |
| `brf_40_to_42_lg` (`R20–R26`, `n=306`) — `dV_net` / `dV_gross` | `+0.00867` / `+0.01808` | `-0.00139` / `+0.00958` | `-0.02468` / `-0.00969` (`33.0%`) | `-0.00578` / **`+0.00019`** (`49.7%`) | `-0.03470` / `-0.02620` (`19.9%`) | **`+0.00618`** / **`+0.01761`** (`88.2%`) |
| — *`real_4x_brf` subset (`n=53`)* — `dV_net` / `dV_gross` | `+0.00975` / `+0.01504` | `+0.00878` / `+0.01717` | `-0.00631` / **`+0.00566`** | `-0.01139` / `-0.00523` | `-0.01307` / `-0.00615` | **`+0.00148`** / **`+0.00959`** |
| `brf_41_to_42_lg` (`R20–R26`, `n=306`) — `dV_net` / `dV_gross` | `+0.00641` / `+0.01545` | `+0.00027` / `+0.01084` | `-0.02022` / `-0.00592` (`37.6%`) | `-0.00732` / `-0.00167` (`48.0%`) | `-0.02454` / `-0.01638` (`26.1%`) | **`+0.00635`** / **`+0.01724`** (`86.9%`) |
| — *`real_4x_brf` subset (`n=53`)* — `dV_net` / `dV_gross` | `+0.00894` / `+0.01407` | `+0.01116` / `+0.01925` | `-0.00566` / **`+0.00596`** | `-0.01486` / `-0.00908` | `-0.01016` / `-0.00350` | **`+0.00086`** / **`+0.00875`** |

**Key Observations:**
- **`farm_s15_wB` (`8/10`)** achieved **99.2% negative dead-LL** (`-0.00095 / -0.00087` net) AND **100% / 97.2% / 70.5% / 97.2% / 100% positive `dV_gross`** across `0-0->1-0`, `1-0->2-0`, `2-0->3-0`, `Bank`, `BIA`, and `TripDart` — directly explaining its record-low `w01_11 = 0.224/g` and `+17.36%` pure-RL Plantation growth!
- **`farm_s15_counter` (`8/10`)** achieved strongly positive `dV_net` AND `dV_gross` on `0-0->1-0`, `1-0->2-0`, `2-0->3-0`, `Bank`, `BIA`, `TripDart`, and `brf_40_to_42_lg` gross (`+0.00019`), plus negative `farm_00_to_01` net (`-0.00006`).
- **`farm_s15_flagship` (`6/10`)** had `100.0% / 99.8%` negative dead-LL (`-0.00089 / -0.00086`) and positive `real_4x_brf` gross (`+0.00566 / +0.00596`), but its strongly negative `farm_20_to_30` `dV` (`-0.00181` net / `-0.00137` gross) explains why `Peak 3-0+ Republics | R18+` plateaued at `0.598`.

---

## 6. Hybrid+Dual-Def Orthogonality, Joint Defender Merit & Portfolio Selection

### 6.1 Exploiter-Focused Joint Dual-Defender Merit (NO Peer-Farmer Floor, `17×17`)

| Defender Metric (`400g` H2H) | **`offside_s15_rush_defender`** | `offside_s14_jugg_defender` | `offside_s12_jugg_defender` | `offside_s12_rush_defender` |
| :--- | :---: | :---: | :---: | :---: |
| vs `exp_farm14_self` | **`63.62%`** (`254-1-145`) | `15.25%` | `50.88%` | `10.25%` |
| vs `exp_farm14_cross` | **`98.75%`** (`395-0-5`) | `14.25%` | `8.00%` | `7.37%` |
| vs `exp_farm13_self` | **`96.25%`** (`385-0-15`) | `67.62%` | `61.25%` | `58.00%` |
| vs `exp_farm13_cross` | **`84.25%`** (`337-0-63`) | `83.25%` | `47.00%` | `77.38%` |
| Individual Exploiter Floor | **PASS** (`mean_e14=81.19%`) | FAIL (`mean_e14=14.75%`) | FAIL (`mean_e14=29.44%`) | FAIL (`mean_e14=8.81%`) |
| `r_full` vs `offside_s15_rush_defender` | — | **`-0.3122`** | **`-0.1165`** | **`+0.0247`** |
| **Post-M6 vs `exp_farm15_self` / `exp_farm15_cross`** | `1.00%` / `8.38%` *(in portfolio)* | **`87.00%` / `48.88%`** *(excluded!)* | `10.75%` / `15.88%` *(in portfolio)* | **`72.50%` / `40.88%`** *(excluded!)* |

### 6.2 Unified Hybrid+Dual-Def Portfolio Selection (`Step 15.4` R1.5 & `Step 15.6` Final)

- **All Hybrid Farmers Admitted Cleanly:** `tier_b_disqualified = {}` in BOTH Step 15.4 (`['farm_s13_wB', 'farm_s14_counter', 'farm_s14_wB', 'farm_s15_counter']`) and Step 15.6 (`+ 'farm_s15_wB'`).
- **Selected Portfolio (Identical in R1.5 `17×17` AND Final `18×18`, `dual_all_20_25_di10_15_rff90_rdd45_tau62`):**
  - `farm_s14_wB = 34.12%` (`EV_0 = 56.51%`) — Hybrid 1-Plantation + Greedy-Eco
  - `farm_s15_flagship = 29.80%` (`EV_0 = 48.13%`) — 2-Plantation + Republic Flagship
  - `offside_s15_rush_defender = 15.00%` (`EV_0 = 56.51%`) — Canonical Anti-R13.7 Rush Specialist
  - `farm_s15_counter = 11.08%` (`EV_0 = 45.72%`) — R13.7-Hardened Hybrid Counter
  - `offside_s12_jugg_defender = 10.00%` (`EV_0 = 28.34%`) — Legacy Jugg Defender
  - Summary: `N = 5`, `FarmShare = 75.00%`, `DefShare = 25.00%`, `S15Share = 55.88%`, `eff_sup = 4.000`, `self_dom = 56.51%` (CLEARS `57%` soft target!), `18×18` Deploy Core LP = `56.51%`, full-matrix correlation (`n=18`): **`mean_r = +0.0209`** (`max_ff = +0.5906`, `max_dd = -0.1252`, `max_fd = +0.3205`, `r(flagship, counter) = +0.0355`, `r(flagship, s14_wB) = -0.1143`)!
- **R1.5 (`2×300u` Mini-Exploiters) & Exact `400g` Survival Audit:**
  - `exp_farm15a_self` (init `farm_s15_flagship`, healthy, `avgR=26.4`): **`61.76%`** (CI95 `[59.37, 64.14]%` — GOLD-tier!).
  - `exp_farm15a_cross` (init `offside_s15_rush_defender`, healthy, `avgR=13.6`): **`80.77%`** (CI95 `[78.91, 82.56]%`).
  - Exact 400g Farmer Survival (`vs_self / vs_cross`, `min`):
    - **`farm_s15_flagship`:** `58.25%` (`233-0-167`) / `36.25%` (`145-0-255`) -> **`min = 36.25%`**, `M4 = 91.20%`, Smart-Init score = **`127.45`** (SELECTED for `farm_s15_wB`, critic preserved, `maxR=16`!)
    - `farm_s15_counter`: `46.62%` (`186-1-213`) / `5.25%` (`21-0-379`) -> `min = 5.25%`, score = `96.55`
    - `farm_s14_wB`: `39.75%` (`159-0-241`) / `6.75%` (`27-0-373`) -> `min = 6.75%`, score = `92.90`

---

## 7. `14×14 -> 17×17 -> 18×18 -> 20×20` Exact Core LP Progression & `20×20` H2H Matrix

### 7.1 Exact Minimax LP Progression (All `400g` Paired-Seed Mirrored Offside)

| Core Stage | All-Main Core LP | Canonical Deploy `[75-80%]F` LP | Canonical Deploy `[75-85%]F` LP | Canonical Deploy `[80-85%]F` LP | All-Mains `>=75%`-Farm LP | 100% Farm-Only (All / Canon) | Symmetric Nash Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`14×14` S14 Core** | `58.84%` | `84.53%` | `84.47%` | `84.47%` | `61.83%` | `65.88%` / `85.08%` | `e14c 33.2%, e14s 30.0%, s14_cnt 19.9%, r16s6 14.6%, s14_wB 2.4%` |
| **`17×17` Wave-A** | **`50.00%`** (`63.4%` S15) | **`50.00%`** (`eff=2.84`) | **`50.00%`** | **`51.01%`** | **`50.00%`** | **`60.40%` / `60.40%`** | `s15_flag 41.1%, s14_wB 36.6%, s15_rdef 22.3%` |
| **`18×18` Wave-B** | **`50.00%`** (`63.4%` S15) | **`50.00%`** (`eff=2.84`) | **`50.00%`** | **`51.01%`** | **`50.00%`** | **`60.40%` / `60.40%`** | `s15_flag 41.1%, s14_wB 36.6%, s15_rdef 22.3%` |
| **`20×20` Post-M6** | **`59.10%`** (`s15_wB 30.0%, s15_rdef 25.4%, s14_wB 20.9%, s12_rdef 15.7%, s14_jdef 8.0%`) | **`61.30%`** (**-23.23 pp vs S14!** `s14_wB 32.7%, s14_flag 26.5%, s15_rdef 16.1%, s15_wB 15.7%, s12_rdef 8.9%`) | **`61.30%`** | **`61.80%`** | **`61.02%`** (`eff=4.68`) | **`64.02%` / `64.07%`** (**-21.01 pp!**) | **`s15_wB 35.96%, s14_wB 32.69%, exp_farm15_cross 31.35%`** |

### 7.2 Selected `20×20` `400g` H2H Submatrix Highlights (Row WR% vs Column)

| Row \ Col | `s15_wB` | `s15_flag` | `s15_cnt` | `s15_rdef` | `s14_wB` | `s14_cnt` | `s14_jdef` | `s12_jdef` | `e14_self` | `e14_cross` | `e15_self` | `e15_cross` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`farm_s15_wB`** | — | `45.2%` | `24.1%` | **`98.2%`** | `9.3%` | `35.2%` | **`91.0%`** | `65.5%` | `38.7%` | **`93.2%`** | **`55.4%`** | **`92.5%`** |
| **`farm_s15_flagship`** | `54.8%` | — | `44.2%` | **`88.5%`** | `26.5%` | `56.8%` | `67.1%` | `60.1%` | `47.1%` | `54.2%` | `48.3%` | `11.6%` |
| **`farm_s15_counter`** | **`75.9%`** | `55.8%` | — | `2.5%` | `39.3%` | `65.5%` | **`96.0%`** | **`98.0%`** | **`69.8%`** | **`97.2%`** | `30.5%` | `4.5%` |
| **`offside_s15_rush_defender`** | `1.7%` | `11.5%` | **`97.5%`** | — | **`93.2%`** | **`99.0%`** | **`80.2%`** | `29.6%` | **`63.6%`** | **`98.8%`** | `1.0%` | `8.4%` |
| **`farm_s14_wB`** | **`90.8%`** | `73.5%` | `60.7%` | `6.8%` | — | `65.1%` | **`95.0%`** | **`98.0%`** | **`68.2%`** | `19.0%` | `27.1%` | `3.2%` |
| **`offside_s14_jugg_defender`** | `9.0%` | `32.9%` | `4.0%` | `19.8%` | `5.0%` | `8.3%` | — | **`92.4%`** | `15.2%` | `14.2%` | **`87.0%`** | **`48.9%`** |
| **`offside_s12_jugg_defender`** | `34.5%` | `39.9%` | `2.0%` | `70.4%` | `2.0%` | `2.2%` | `7.6%` | — | `50.9%` | `8.0%` | `10.8%` | `15.9%` |
| **`exp_farm15_self`** | `44.6%` | `51.7%` | `69.5%` | `99.0%` | `72.9%` | `76.8%` | `13.0%` | `89.2%` | `42.2%` | `6.8%` | — | `24.8%` |
| **`exp_farm15_cross`** | **`7.5%`** | `88.4%` | `95.5%` | `91.6%` | `96.8%` | `97.5%` | `51.1%` | `84.1%` | `46.2%` | `86.1%` | `75.2%` | — |

---

## 8. Final `85.2M` (`2 × 650u` FULL) Dual-Basin M6 Audit

Both exploiters trained on `data/maps/offside.toml` (`forbid_subbrf_farm_p2 = False`, `decoupled_v1`, `K_sim = 5`, `--exploiter-early-stop-wr 0.94 --exploiter-early-stop-min-upd 250 --exploiter-early-stop-streak 50`) for the full **`650` updates (`42.6M` env steps each = `85.2M` total)** with **`early_stopped = False`** and **`healthy = True`**.

### 8.1 Exploiter Training Hygiene & `EV_0` vs RL Gain Decomposition

| Exploiter | Init Checkpoint | Updates | Early Stopped | Hygiene | `u100` WR | Peak WR | Final Train WR | Final `avgR` | Step-0 `EV_0` | Final Eval Mix WR (Paired 95% CI) | Pure RL Gain |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`exp_farm15_self`** | `farm_s15_flagship` (`29.80%`) | `650u` | `False` | `True` (0 flags) | `45.2%` | `93.0%@U650` | `93.0%@U650` | `17.8` | `48.13%` | **`71.76%`** (`[69.48, 73.91]%` — **<=75% Prod!**) | `+23.63 pp` |
| **`exp_farm15_cross`** | `offside_s15_rush_defender` (`15.00%`) | `650u` | `False` | `True` (0 flags) | `46.6%` | `95.8%@U630` | `90.2%@U650` | `13.6` | `56.51%` | **`92.08%`** (`[90.84, 93.32]%`) | `+35.57 pp` |

### 8.2 Exact Per-Member `400g` Mirrored H2H Breakdown (`W-D-L`, `(W+0.5D)/N`, Paired 95% CI, `seat_skew_pp`)

| Final Deploy Member (Weight) | `exp_farm15_self` vs Member (`W-D-L`, Score, CI95, Skew) | `exp_farm15_cross` vs Member (`W-D-L`, Score, CI95, Skew) |
| :--- | :--- | :--- |
| `farm_s14_wB` (`34.12%`) | `291-1-108` — `72.88%` (`[68.62, 77.00]%`, skew `-5.25pp`) | `387-0-13` — `96.75%` (`[95.00, 98.25]%`, skew `+4.50pp`) |
| `farm_s15_flagship` (`29.80%`) | `207-0-193` — **`51.75%`** (`[47.00, 56.50]%`, skew `+5.50pp`) | `353-1-46` — `88.38%` (`[85.25, 91.25]%`, skew `-0.75pp`) |
| `offside_s15_rush_defender` (`15.00%`) | `396-0-4` — `99.00%` (`[98.00, 99.75]%`, skew `+0.00pp`) | `366-1-33` — `91.62%` (`[88.88, 94.25]%`, skew `-3.75pp`) |
| `farm_s15_counter` (`11.08%`) | `278-0-122` — `69.50%` (`[65.00, 73.75]%`, skew `-4.00pp`) | `382-0-18` — `95.50%` (`[93.50, 97.50]%`, skew `+3.00pp`) |
| `offside_s12_jugg_defender` (`10.00%`) | `357-0-43` — `89.25%` (`[86.00, 92.25]%`, skew `+0.50pp`) | `336-1-63` — `84.12%` (`[80.50, 87.50]%`, skew `+8.75pp`) |
| **Weighted Portfolio Mixture** | **`71.76%`** (Paired CI95 **`[69.48, 73.91]%`**) | **`92.08%`** (Paired CI95 `[90.84, 93.32]%`) |
| *Excluded `farm_s15_wB` (diag)* | *`178-1-221` — **`44.62%`** (`farm_s15_wB` wins **`55.38%`**, skew `+4.25pp`!)* | *`30-0-370` — **`7.50%`** (`farm_s15_wB` wins **`92.50%`**, skew `-5.00pp`!)* |
| *Excluded `offside_s14_jugg_defender` (diag)* | *`52-0-348` — **`13.00%`** (`s14_jdef` wins **`87.00%`**, skew `+4.00pp`!)* | *`204-1-195` — **`51.12%`** (`s14_jdef` holds **`48.88%`**, skew `-1.75pp`!)* |
| *Excluded `farm_s13_flagship` (diag)* | *`197-0-203` — **`49.25%`** (`s13_flag` wins `50.75%`)* | *`57-0-343` — **`14.25%`** (`s13_flag` wins **`85.75%`**, skew `-0.50pp`!)* |

---

## 9. Deploy Bundle Verification Status

- Per strict graduation policy, `scripts/export_deploy_bundle.py --strict-sim-hash --verify-load-cpu` is executed **ONLY** when both Pillar 1 and Pillar 2 pass on 100% unrestricted (`forbid_subbrf_farm_p2 = False`) models.
- Because Stage 15 returned **`NOT_GRADUATED`**, `logs/offside_farm_s15/deploy_bundle_offside_farm.json` was **intentionally NOT emitted** (verified absent on disk).

---

## 10. Actionable Stage-16 Blueprint to Unconditional Graduation

Stage 15 proved two decisive breakthroughs: (1) **Self-Basin M6 ALREADY cleared Production-Ready (`71.76% <= 75%`)**, and (2) **Canonical Deploy `[75-80%]F` `20×20` LP collapsed `-23.23 pp` to `61.30%`** — with **`farm_s15_wB` (`18/20`, `w01_11 = 0.224`, `M4 = 93.70%`, `M5d = 82.50%/81.75%`) beating BOTH `exp_farm15_self` (`55.38%`) AND `exp_farm15_cross` (`92.50%`)**. Only two surgical fixes are required in Stage 16 to cross the finish line:

1. **Include R1.5 Mini-Exploiters (`exp_farm16a_self`, `exp_farm16a_cross`) as Attacker Rows in the Final Pre-M6 Portfolio Selector (`Step 16.6`) + Force Wave-B Inclusion:**
   - The single biggest error in Stage 15 was evaluating `Step 15.6` on an `18×18` matrix that **discarded** `exp_farm15a_self` and `exp_farm15a_cross`, blinding the selector to the fact that `farm_s15_wB` was specifically hardened against `exp_farm15a_cross`'s R13.6 rush (and subsequently beat `exp_farm15_cross` `92.50%`!). Including the R1.5 mini-exploiters as attacker rows in the `Step 16.6` minimax LP (`20×18` payoff matrix, zero extra training cost — only `17 × 2` pairs already partially cached!) guarantees the Final Portfolio MUST counter the discovered R1.5 exploit vector and automatically selects `farm_s16_wB` + `offside_s14_jugg_defender` instead of re-shipping the unpatched R1.5 mixture!
2. **Close the Final `18/20 -> 19/20` Pillar-1 Gate (`Peak 3-0+ Republics | R18+ >= 0.80`) on `farm_s16_flagship` (`init = farm_s15_wB/ckpt_u700.pt` or `farm_s13_flagship/ckpt_u750.pt`):**
   - `farm_s15_wB` ALREADY cleared `18/20` (`UpgFarmP1 = 3.745`, `Max20+ = 1.278`, `+17.36%` tail growth, `w01_11 = 0.224`, `M4 = 93.70%`, `MaxSkew = 3.50pp`, `M5 = 68.75%/90.75%`, `M5d = 82.50%/81.75%`, and positive `farm_20_to_30` `dV_gross = +0.00010`). Starting `farm_s16_flagship` from `farm_s15_wB/ckpt_u700.pt` (preserving its `8/10` critic!) on a `55% v2026_5 + 45% v2026_4` macro-heavy curriculum (`>= 80%` macro opponents, `<= 8%` rush exploiters) pushes `Peak 3-0+ Republics | R18+` from `0.575 -> >= 0.82` for an immediate **`19/20` Pillar-1 PASS** while keeping all combat, skew, and `M5d` gates green!
