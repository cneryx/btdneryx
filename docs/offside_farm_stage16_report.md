# Offside-Only Farm Stage 16 — Unrestricted Pure-RL GOLD/PROD Final Graduation Campaign Report

**Date (UTC):** 2026-12-30  
**Orchestrator:** [`scripts/run_offside_farm_stage16.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_offside_farm_stage16.py)  
**Canonical Environment:** 100% Offside-Only (`data/maps/offside.toml`, `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`, `--search-every 0`, `--wait1-only`, `--disable-reserve`, `sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`)  
**Policy Regime:** **100% Unrestricted Pure RL** (`forbid_subbrf_farm_p2 = False` on **90/90** Stage-16 checkpoints & all **14** lossless core agents; `0/16` training & eval logs contain any sub-BRF mask)  
**Architecture & Key Innovations:** Stage-11.0 Bit-Exact `decoupled_v1` Tower Encoder + Cross-Anchor `farm_s16_flagship` (`init = farm_s15_wB/ckpt_u700.pt` with preserved critic, `kl_anchor = farm_s13_flagship/ckpt_u750.pt`, `conv_steer = 0.85`, strict `550u` `KLA=0, beta=0, eps=0, shaping=0` pure-RL tail, upgraded lexicographic 2-endpoint retention) + `v2026_16` R10–R22 Anti-S15Exp Forks (`2,400` snaps) + R14 SMFC / R18 MOAB-Hardened `farm_s16_counter` + Light R1–R10 Identity-Anchored `offside_s16_rush_defender` + Zero-Blind-Spot **`20×18` Rectangular R1.5-in-PreM6 Attacker-Row Matrix** + Unified Stage-16 R1.5-Aware Hybrid+Dual-Def Selector (`cross_dom` + `self_dom` LP guards, fixed Joint Dual-Defender Merit with retired `s12_jugg_def`, `s14_flagship`/`s13_flagship` Tier-B eligible, full-matrix `r_full`) + isolated `--h2h-worker-json` (`<= 12` pairs/worker + fresh-process eager fallback) + shared deterministic `M5d` seeds (`145500` DfaRef / `145600` Grandmaster)  
**Total Campaign Wall-Clock:** `3h 31m 52s` (`12,710.2s`; `25.83 GB` free on `C:`)

---

## 1. Executive Summary & Honest Graduation Verdict

| Graduation Pillar / Gate | Threshold | Stage-16 Actual | Status |
| :--- | :--- | :--- | :---: |
| **Pillar 1 — Unrestricted Pure-RL Farming Main** | `>= 1` S16 main (`>= 500u` pure-RL tail) clearing `>= 19/20` Tier-1, `M4 >= 68% @ >= 98%` & `max\|skew\| <= 8.0pp`, `M5 >= 68%/88%`, `M5d >= 80%/78%`, `drift >= -15%` | Best: **`farm_s16_flagship`** (`u750` active) **`18/20`** (`Tier2 = 13/20`, `M4 = 92.81% @ 100.0%`, `MaxSkew = 6.00pp`, `M5 = 78.00%/89.75%`, **`M5d = 80.50%/81.50%`**, **`drift = +14.64%`**, **`Max20+ = 1.394`**, **`UpgFarmP1 = 3.982`**); missed `19/20` ONLY on `Peak 3-0+ Republics \| R18+` (`0.588 < 0.80`) & `Max20+` (`1.394 < 1.80`). **`farm_s16_wB`** (`u700`): `17/20`, **`M4 = 94.14% @ 99.78%`**, **`M5 = 83.00%/92.50%`**, **`M5d = 82.50%/81.50%`**, `drift = +8.36%`. | **FAIL (1 gate short)** |
| **Pillar 2 — Final `85.2M` (`2 × 650u` FULL) Dual-Basin M6** | Both `exp_farm16_self` & `exp_farm16_cross` complete full `650u` (`early_stopped=False, healthy=True`), `max <= 68%` (Gold) / `<= 75%` (Prod) / `<= 80% + LPs` (Cond) | Both completed full `650u` (`healthy=True, early_stopped=False`): **`exp_farm16_self = 62.33%`** (`[60.03, 64.60]%` — **FIRST-EVER GOLD `<= 68%` Self-Basin M6!**, **`-9.43 pp`** vs S15!), **`exp_farm16_cross = 77.14%`** (`[75.26, 78.98]%` — **`-14.94 pp`** vs S15!) | **PASS (Conditional; Self=GOLD!)** |
| **Post-M6 `20×20` Exact Core LPs** | All-Main `<= 55.0%`, Deploy `<= 60.0%` (Cond) | **All-Main `20×20` = `50.00%`** (`100% farm_s16_wB`), **Canonical Deploy `[75-80%]F` = `57.80%`** (`-3.50 pp` vs S15, `-26.73 pp` vs S14!), **Canonical Deploy `[75-85%]F` = `55.85%`**, **All-Mains `>=75%-Farm` = `50.00%`**, **`100% Farm-Only (Canonical)` = `50.00%`**, **Symmetric Nash = `100% farm_s16_wB` (`0.00 pp` expl)** | **PASS** |
| **Final Verdict** | Both Pillar 1 AND Pillar 2 PASS | **`NOT_GRADUATED`** *(Pillar 2 cleared Conditional Graduation with GOLD Self-Basin M6 and `50.00%` All-Main LP; blocked strictly by Pillar-1 `18/20` vs `19/20`!)* | **NOT_GRADUATED** |
| **Deploy Bundle Export** | Emit ONLY if Pillar 1 & Pillar 2 BOTH PASS | `logs/offside_farm_s16/deploy_bundle_offside_farm.json` **strictly withheld (NOT emitted)** | **VERIFIED** |

### Headline Breakthroughs & Exact Mechanistic Diagnosis

1. **Pillar 2 CLEARED Conditional Graduation (`Max M6 = 77.14% <= 80.0%`, `All20 LP = 50.00% <= 55.0%`, `Deploy20 LP = 57.80% <= 60.0%`) with FIRST-EVER GOLD Self-Basin M6 (`62.33%`):**
   - Self-Basin full `650u` (`42.6M`) M6 dropped monotonically for the fourth straight stage: `85.88%` (S13) -> `77.48%` (S14) -> `71.76%` (S15) -> **`62.33%` (S16, CI95 `[60.03, 64.60]%`, RL gain `+11.14 pp` over `EV_0 = 51.19%`)**, shattering the `<= 68.0%` **GOLD** threshold!
   - Cross-Basin full `650u` (`42.6M`) M6 plunged **`-14.94 pp`** vs S15 (`92.08%` -> **`77.14%`**, CI95 `[75.26, 78.98]%`, `EV_0 = 45.00%`, RL gain `+32.14 pp`), clearing Conditional (`<= 80.0%`) and landing just `2.14 pp` above Production-Ready (`<= 75.0%`) — even though `farm_s16_wB` and `offside_s16_rush_defender` were excluded from the Final Portfolio!
2. **Historic `21 / 21` Undefeated Pure-RL Dominance by `farm_s16_wB` (`700u`, `500u` Pure-RL Tail, `9/10` Critic `dV`):**
   - Smart-Initialized from `farm_s16_counter` (`score = 140.65` vs `118.31` flagship / `115.95` `s15_wB`, preserved critic), `farm_s16_wB` **defeated ALL 19 other agents in the canonical `20×20` matrix AND BOTH R1.5 mini-exploiters (`21/21` opponents defeated at `67.00%–99.25%`!)**:
     - Beat **`exp_farm16_self` `67.00%` (`268-0-132`)** and **`exp_farm16_cross` `67.75%` (`271-0-129`)**!
     - Crushed **`exp_farm16a_cross` `99.00%` (`396-0-4`)**, **`exp_farm16a_self` `81.75%` (`327-0-73`)**, **`exp_farm15_cross` `98.25%` (`393-0-7`)**, **`exp_farm15_self` `72.62%` (`290-1-109`)**, **`offside_s16_rush_defender` `96.25%` (`385-0-15`)**, **`offside_s15_rush_defender` `99.25%` (`397-0-3`)**, **`farm_s16_flagship` `74.25%`**, **`farm_s16_counter` `75.00%`**, and **`farm_s15_wB` `84.25%`**!
     - Drove `20×20` All-Main Core LP, All-Mains `>=75%-Farm` LP, `100% Farm-Only (Canonical)` LP, and Symmetric Nash to an exact **`50.00%` solo (`100.0% farm_s16_wB`)**, achieved **`M4 = 94.14% @ 99.78%` (`MaxSkew = 6.25pp`)**, **`M5 = 83.00%/92.50%`** (`r16s6 = 72.00%`), **`M5d = 82.50%/81.50%`**, **`+8.36%` positive pure-RL tail growth** (`Max20+ = 1.149 -> 1.245`), `w01_11 = 0.260/g`, and **`9/10` strict Critic `dV` signs**!
3. **All Four Stage-16 New Agents Delivered Major Upgrades:**
   - **`farm_s16_flagship` (`750u`, `550u` pure-RL tail, Cross-Anchor `s15_wB -> s13_flagship`):** Achieved **`18/20` Tier-1**, **`+14.64%` positive pure-RL farming growth** (`Max20+ = 1.216 -> 1.394`, new unrestricted flagship record!), **`UpgFarmP1 = 3.982`** (`+0.628` vs S15 flagship!), **`M3a = 89.46%`** (`+7.88 pp` vs S15 flagship!), **`DfaRef = 100.0%` (`400-0-0`)**, **`10-Bot = 99.55%` (Worst `99.0%`)**, **`M4 = 92.81% @ 100.0%`**, **`M5 = 78.00%/89.75%`**, **`M5d = 80.50%/81.50%`**, `w01_11 = 0.293/g`, beat **`exp_farm16_self` `56.00%` (`224-0-176`)**, and restored **BOTH R20–R26 BRF gross `dV` signs** (`+0.00246` / `+0.00851` vs `s15_wB`'s negative `-0.02620` / `-0.01638`)!
   - **`farm_s16_counter` (`750u`, `550u` pure-RL tail):** Slashed dead-LL almost in half (`w01_11 = 0.462 -> 0.243/g`), beat **`exp_farm15_cross` `98.00%` (`392-0-8`)**, **`exp_farm14_cross` `98.25%` (`393-0-7`)**, **`exp_farm14_self` `80.75%`**, **`exp_farm15_self` `50.38%`**, **`exp_farm16_cross` `53.75%`**, **`offside_s16_rush_defender` `79.88%`**, and drove `17×17` All-Main LP to `50.00%` solo (only excluded from Tier-B by `M4 MaxSkew = 11.25pp > 10.0pp`).
   - **`offside_s16_rush_defender` (`500u`, `400u` pure-RL tail, Light R1–R10 anchor):** Crushed **ALL FOUR** key exploiters (`exp_farm15_cross = 93.88%`, `exp_farm15_self = 82.50%`, `exp_farm14_cross = 99.25%`, `exp_farm14_self = 67.75%`), crushed **`exp_farm16_cross` `85.50%` (`342-0-58`)**, cleared individual AND single merit (`0/4` exploiters `>= 85%`), and unlocked **2 Joint-Merit Dual-Defender pairs** (`[offside_s16_rush_defender, offside_s14_jugg_defender]` with `r_full = -0.0650`, and `[offside_s16_rush_defender, offside_s12_rush_defender]` with `r_full = +0.2450`)!
4. **EXACT Mechanistic Root Causes Blocking `GOLD_UNCONDITIONAL_GRADUATION` (Two Crisp Engineering Findings):**
   - **Finding #1 — Why `farm_s16_wB` & `offside_s16_rush_defender` Were Excluded From Final Deploy Portfolio (`self_dom <= 60%` Paradox!):**
     Because `farm_s16_wB` beat every single other agent in the `18×18` matrix at `72.6%–99.25%`, ANY 5-agent portfolio containing `farm_s16_wB` (`w <= 35%`) had `EV_0(farm_s16_wB) >= 0.35 * 50% + 0.65 * 74% ≈ 65.6% > tau_self = 60.0%` (even above the `64.0%` lock-in ceiling!). Thus the `tau_self` guard inadvertently **banned the single strongest undefeated agent (`farm_s16_wB`)** from the Final Portfolio, while `r15cap <= 72%` simultaneously filtered out `offside_s16_rush_defender` (because `exp_farm16a_cross` had specifically trained on `offside_s16_rush_defender` to `90.0%`). Consequently, the Final Portfolio fell back to `{farm_s14_wB 33.72%, farm_s16_flagship 30.00%, offside_s15_rush_defender 14.62%, farm_s13_wB 11.66%, offside_s12_rush_defender 10.00%}` — where `farm_s14_wB` (`94.25%` loss to `exp_farm16_cross`) and `offside_s15_rush_defender` (`83.12%` loss) carried `exp_farm16_cross` to `77.14%`, even though excluded `farm_s16_wB` beat `exp_farm16_cross` `67.75%` AND excluded `offside_s16_rush_defender` crushed `exp_farm16_cross` `85.50%`!
     **Fix for Stage 17:** Measure `self_dom` ONLY against **non-dominant peer members** or raise `tau_self` when an undefeated main (`min_wr_vs_all >= 65%`) exists (or allow `max_w <= 45%` for the dominant Tier-B anchor) so an undefeated Wave-B champion is NEVER disqualified for being too strong!
   - **Finding #2 — Why Pillar 1 Stopped at `18/20` (`Peak 3-0+ Republics | R18+ = 0.588 < 0.80`):**
     Cross-anchoring `farm_s15_wB` to `farm_s13_flagship` with `conv_steer = 0.85` eliminated Dart-P1 leakage and drove `Max20+` up to `1.394` (`+14.64%` tail growth) and `UpgFarmP1` up to `3.982`, clearing `18/20` Tier-1 gates + ALL Pillar-1 M4/M5/M5d/skew/drift gates simultaneously. The **sole** remaining 1-gate gap to `19/20` is `Peak 3-0+ Republics | R18+ = 0.588` vs `0.80` (`farm_s16_flagship` critic `dV[farm_20_to_30]` is still negative `-0.00171` net / `-0.00097` gross because full games vs fast-ending M2 bots / M4 rushers rarely require a 3-0 Republic when 2-0 Plantation + R14 SMFC/defend wins by R18–R22).

---

## 2. Invariant Verification, Lossless Core & Infrastructure Audit

- **Lossless 14-Agent Unrestricted Core ([`active_lp_core_s16.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s15/active_lp_core_s16.json)):** Imported into `checkpoints_offside_farm_s16/league_core_14/` with `91/91` pre-cached 400g pairs (`0` missing, `0.000000 pp` LP/Nash delta across all 9 minimax LPs + Symmetric Nash, `14/14` verified `forbid_subbrf_farm_p2 = False`, `offside_s12_jugg_defender` pruned, `0` masked Stage-9 agents).
- **100% Unrestricted Pure-RL Audit:**
  - `90 / 90` `.pt` checkpoints under `checkpoints_offside_farm_s16/` verified `forbid_subbrf_farm_p2 == False` AND canonical `sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`.
  - `16 / 16` training & evaluation logs verified absent of `[forbid_subbrf_farm_p2] split=(p0=True`.
  - All Stage-16 trained checkpoints verified `wait1_only = True`, `map_summary_dim = 48`, `tower_encoder_mode = decoupled_v1`, and critic preserved (NO `--reset-critic-farm-residuals-init`).
  - `logs/offside_farm_s16/deploy_bundle_offside_farm.json` verified **absent** (`BUNDLE_EXISTS: False`) per Strict Graduation Gate.
- **Built-In Reliability & Shared-Seed Determinism:**
  - Isolated `--h2h-worker-json` subprocess chunking (`<= 12` pairs/worker) automatically recovered a single Windows WDDM CUDA-Graph hiccup in Step 16.4 (`wave_a_17x17` chunk 3 -> fresh eager worker for remaining 5 pairs); Step 16.4 R1.5 (`14` pairs), Step 16.5 Wave-B (`17` pairs), Step 16.5 Zero-Blind-Spot `r15_att_rows_20x18` (`22` pairs), and Step 16.6 Final M6 (`37` pairs) ran 100% on CUDA Graphs with `0` errors.
  - Upgraded lexicographic 2-Endpoint Retention on `farm_s16_flagship` retained `ckpt_u200.pt`, `ckpt_u700.pt`, `ckpt_u750.pt`, and `latest.pt`; evaluated `ckpt_u700.pt` cleanly after `u750` hit `18/20` and deterministically selected `ckpt_u750.pt` (`rank_750 = (0, 18, 1, 1, 1, 0.588) >= rank_700 = (0, 18, 1, 1, 1, 0.531)`).
  - Shared deterministic `M5d` seeds (`145500` DfaRef `200g`, `145600` Grandmaster `200g`) enforced identically across every Stage-16 agent.

---

## 3. Full 20-Gate Frozen Tier-1 & Shared-Seed M5d Audit Table

All official `--tier full` evaluations ran via CUDA-Graph `--batch-size 200` on `data/maps/offside.toml`; `--tier fast` ran ONLY at `u200` pure-RL tail starts (`0` duplicate final evals). All `M5d` rows use identical shared seeds (`145500` DfaRef, `145600` Grandmaster).

| Metric / Frozen Tier-1 Gate | Tier-1 Threshold | `farm_s15_wB` (S15 Ref) | **`farm_s16_flagship`** (`u750` active) | `farm_s16_flagship` (`u700` ep) | **`farm_s16_counter`** (`u750`) | **`farm_s16_wB`** (`u700`) | `offside_s16_rush_defender` (`u500`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pure-RL Tail (`KLA=0, beta=0, eps=0`)** | `>= 500u` | `500u` | **`550u`** (`u201..750`) | `500u` (`u201..700`) | **`550u`** (`u201..750`) | **`500u`** (`u201..700`) | **`400u`** (`u101..500`) |
| **Frozen Tier-1 Passed** | `>= 19 / 20` | `18 / 20` | **`18 / 20`** | **`18 / 20`** | `16 / 20` | `17 / 20` | `9 / 20` (0-farm def) |
| **Frozen Tier-2 Stretch Passed** | — | `14 / 20` | `13 / 20` | `13 / 20` | `13 / 20` | `13 / 20` | `6 / 20` |
| 1. M1 EarlyFarm% (`<= R5`) | `>= 75.0%` | `99.77%` | **`99.73%`** | `99.60%` | **`100.00%`** | **`100.00%`** | `0.00%` |
| 2. M1 Farm% | `>= 85.0%` | `100.00%` | **`100.00%`** | `100.00%` | **`100.00%`** | **`100.00%`** | `1.00%` |
| 3. M1 Max 2-0+ Plantations/g | `>= 1.80` | `1.278` | **`1.394`** *(FAIL)* | `1.364` *(FAIL)* | `1.121` *(FAIL)* | `1.245` *(FAIL)* | `0.001` |
| — *u200 -> Final Tail Max20+ Drift* | `>= -15.0%` | `+17.36%` | **`+14.64%`** (`1.216->1.394`) | `+12.17%` (`1.216->1.364`) | **`-6.89%`** (`1.204->1.121`) | **`+8.36%`** (`1.149->1.245`) | N/A |
| 4. M1 ConvRatio (anti-dummy) | `>= 0.70` | `0.746` | **`0.737`** | **`0.739`** | **`0.779`** | **`0.776`** | `0.000` |
| 5. M1 UpgFarmP1/g | `>= 3.50` | `3.745` | **`3.982`** *(PASS!)* | **`3.853`** *(PASS!)* | `3.311` *(FAIL)* | `3.404` *(FAIL)* | `0.002` |
| 6. M1 Mean 1st 2-0 Round (R8+) | `<= 8.50R` | `8.08R` | **`8.07R`** | **`8.21R`** | **`7.85R`** | **`7.82R`** | `12.00R` |
| 7. M1 Peak 3-0+ Republics/g \| R18+ | `>= 0.80` | `0.575` | **`0.588`** *(FAIL)* | `0.531` *(FAIL)* | `0.503` *(FAIL)* | `0.376` *(FAIL)* | `0.000` |
| 8. M2 DfaRef (`mode=26`, 400g) | `>= 75.0%` | `99.50%` | **`100.00%`** (`400-0-0`) | `99.50%` | `97.50%` (`390-0-10`) | `98.50%` (`394-0-6`) | `98.75%` (`395-0-5`) |
| 9. M2 R13Punisher (`mode=32`, 400g) | `>= 75.0%` | `97.00%` | **`98.50%`** (`394-0-6`) | `100.00%` | **`99.50%`** (`398-0-2`) | `97.75%` (`391-0-9`) | `97.00%` (`388-0-12`) |
| 10. M2 10-Bot Gauntlet Macro WR% | `>= 85.0%` | `98.70%` | **`99.55%`** | `99.35%` | `99.45%` | `99.20%` | `98.70%` |
| 11. M2 10-Bot Worst Bot WR% | `>= 70.0%` | `95.50%` (NFM) | **`99.00%`** (GM) | `98.00%` (GM) | `97.50%` (TFW) | `97.50%` (GM) | `96.00%` (TFW) |
| 12. M3a True V4 Farmers Mean WR% | `>= 65.0%` | `82.17%` | **`89.46%`** | **`90.71%`** | `71.91%` | `66.38%` | `76.00%` |
| 13. M3b 0-Farm V4 Rushers Mean WR% | `>= 50.0%` | `82.62%` | `81.56%` | `83.06%` | **`95.94%`** | **`91.06%`** | `81.94%` |
| 14. M4 10-V5 Gauntlet Mean WR% | `>= 50%` (P1 `>= 68%`) | `93.70%` | **`92.81%`** | **`93.66%`** | **`92.65%`** | **`94.14%`** | `39.22%` |
| 15. M4 WR% \| Farmed (`Max20+ >= 1`) | `>= 50.0%` | `93.70%` | **`92.81%`** | **`93.66%`** | **`92.65%`** | **`94.12%`** | N/A |
| 16. M4 Farmed Rate (`Max20+ >= 1`) | `>= 65%` (P1 `>= 98%`) | `100.00%` | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`99.78%`** | `0.00%` |
| 17. M4 Max \|`seat_skew_pp`\| | `<= 8.0pp` (P1 `<= 8pp`) | `3.50 pp` | **`6.00 pp`** | **`5.00 pp`** | `11.25 pp` *(FAIL)* | **`6.25 pp`** | `11.75 pp` |
| 18. M5 `v5_randlock_anchor` (400g) | `>= 55%` (P1 `>= 68%`) | `68.75%` | **`78.00%`** (`312-0-88`, CI `[74.0,82.0]%`, skew `-3.00pp`) | `73.75%` | **`76.75%`** (`307-0-93`, CI `[72.25,81.0]%`, skew `-0.50pp`) | **`83.00%`** (`332-0-68`, CI `[79.0,87.0]%`, skew `-4.00pp`) | `56.75%` (`227-0-173`, CI `[51.25,62.0]%`, skew `-3.50pp`) |
| 19. M5 `c3_t256_fork25` (400g) | `>= 75%` (P1 `>= 88%`) | `90.75%` | **`89.75%`** (`359-0-41`, CI `[86.25,93.0]%`, skew `+2.50pp`) | `90.25%` | **`93.00%`** (`372-0-28`, CI `[90.25,95.5]%`, skew `+2.00pp`) | **`92.50%`** (`370-0-30`, CI `[89.5,95.25]%`, skew `-1.00pp`) | `89.50%` (`358-0-42`, CI `[86.5,92.25]%`, skew `-6.00pp`) |
| 20. M5 Mean \|`seat_skew_pp`\| | `<= 8.0 pp` | `2.50 pp` | **`2.42 pp`** | `3.33 pp` | **`1.50 pp`** | **`2.67 pp`** | `3.50 pp` |
| — *M5 `r16_s6_counter_b` (400g diag)* | — | `57.25%` | `52.62%` (`210-1-189`, CI `[47.62,57.38]%`, skew `-1.75pp`) | — | `57.50%` (`230-0-170`, CI `[52.75,62.25]%`, skew `+2.00pp`) | **`72.00%`** (`288-0-112`, CI `[67.25,76.5]%`, skew `-3.00pp`) | `18.00%` (`72-0-328`, CI `[14.0,22.0]%`, skew `+1.00pp`) |
| **M5d vs DfaRef (`seed=145500`, 200g)** | `>= 80.0%` | `82.50%` | **`80.50%`** (`161-0-39`, CI `[75.0,86.0]%`, skew `-5.00pp`) | **`83.50%`** (`167-0-33`, CI `[78.5,88.5]%`, skew `-5.00pp`) | `78.00%` (`156-0-44`, CI `[72.5,83.0]%`, skew `+0.00pp`) | **`82.50%`** (`165-0-35`, CI `[77.0,87.5]%`, skew `+3.00pp`) | `42.00%` (`84-0-116`, CI `[35.0,49.0]%`, skew `-2.00pp`) |
| **M5d vs Grandmaster (`seed=145600`, 200g)** | `>= 78.0%` | `81.75%` | **`81.50%`** (`163-0-37`, CI `[75.5,87.0]%`, skew `-3.00pp`) | **`80.00%`** (`160-0-40`, CI `[73.5,86.0]%`, skew `+8.00pp`) | `75.50%` (`151-0-49`, CI `[68.5,82.0]%`, skew `-9.00pp`) | **`81.50%`** (`163-0-37`, CI `[75.0,87.0]%`, skew `-3.00pp`) | `53.00%` (`106-0-94`, CI `[45.0,61.0]%`, skew `+2.00pp`) |

---

## 4. Full `M1b` Farm Upgrade Breakdown (100% Unrestricted Pure RL)

All Stage-16 policies trained with `forbid_subbrf_farm_p2 = False` (`0-1/1-1`, `x-2` VB, `x-3` Bank, `x-4` BIA, and `4-2` BRF 100% legal).

### 4.1 Pooled Full-Game Telemetry (`M1b`)

| Agent | `0-0->1-0` | `1-0->2-0` | `2-0->3-0` | `w01_11` (Dead LL) | `w21_31` (Dead LL) | `stranded_x1` | `VB x-2` | `Bank x-3` | `BIA x-4` | `Peak Dead LL` | `CollectBank` (fill) | `BRF 4-1/4-2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `farm_s15_wB` (S15 Ref) | `1.885` | `1.514` | `0.346` | `0.224` | `0.389` | `0.9294` | `0.043` | `0.001` | `0.000` | `0.589` | `0.000` (—) | `0.000 / 0.000` |
| **`farm_s16_flagship` (u200)** | `1.557` | `1.329` | `0.278` | **`0.090`** | `0.212` | `0.9743` | `0.008` | `0.001` | `0.000` | **`0.296`** | `0.001` (`0.161`) | `0.000 / 0.000` |
| **`farm_s16_flagship` (u700)** | `1.938` | `1.596` | `0.319` | `0.286` | `0.344` | `0.9658` | `0.022` | `0.000` | `0.000` | `0.587` | `0.000` (—) | `0.000 / 0.000` |
| **`farm_s16_flagship` (u750)** | **`1.980`** | **`1.646`** | **`0.355`** | **`0.293`** | `0.410` | `0.9504` | `0.035` | `0.001` | `0.000` | `0.644` | `0.000` (—) | `0.000 / 0.000` |
| **`farm_s16_counter` (u200)** | `1.512` | `1.354` | `0.260` | **`0.057`** | **`0.098`** | `0.9281` | `0.011` | `0.001` | `0.001` | **`0.152`** | `0.000` (—) | `0.000 / 0.000` |
| **`farm_s16_counter` (u750)** | `1.591` | `1.379` | `0.341` | **`0.243`** | **`0.324`** | `0.9408` | `0.034` | `0.000` | `0.000` | **`0.534`** | `0.000` (—) | `0.000 / 0.000` |
| **`farm_s16_wB` (u200)** | `1.430` | `1.223` | `0.243` | **`0.147`** | **`0.099`** | `0.9910` | `0.002` | `0.001` | `0.000` | **`0.244`** | `0.000` (—) | `0.000 / 0.000` |
| **`farm_s16_wB` (u700)** | `1.734` | `1.434` | `0.236` | **`0.260`** | `0.501` | `0.9220` | `0.059` | `0.001` | `0.000` | `0.719` | `0.000` (`0.208`) | `0.000 / 0.000` |
| `offside_s16_rush_defender` (u500) | `0.002` | `0.001` | `0.000` | `0.002` | `0.000` | `1.0000` | `0.000` | `0.000` | `0.000` | `0.002` | `0.000` (—) | `0.000 / 0.000` |

### 4.2 Late-Game Fork Telemetry (`M5 v5_randlock_anchor`, `R18–R28`)

| Agent | `w01_11` | `w21_31` | `stranded_x1` | `VB x-2` | `Bank x-3` | `BIA x-4` | `Peak Bank` | `Peak Dead LL` | `CollectBank` | `BRF 4-1 / 4-2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`farm_s16_flagship` (u750)** | `0.007` | `0.318` | `0.2385` | `0.247` | `0.045` | `0.000` | `0.025` | `0.295` | `0.000` | `0.000 / 0.003` |
| **`farm_s16_counter` (u750)** | `0.005` | `0.092` | `0.3590` | `0.062` | `0.010` | `0.000` | `0.010` | `0.125` | `0.000` | `0.000 / 0.000` |
| **`farm_s16_wB` (u700)** | **`0.003`** | **`0.087`** | `0.4167` | `0.052` | `0.005` | `0.000` | `0.005` | **`0.117`** | `0.000` | `0.000 / 0.000` |
| `offside_s16_rush_defender` (u500) | `0.085` | `1.603` | `0.7437` | `0.432` | `0.048` | `0.000` | `0.030` | `1.448` | `0.000` | `0.005 / 0.007` |

**Key Takeaway:** All three Stage-16 Farming mains kept dead-LL `w01_11 <= 0.293/g` after `500u–550u` of 100% unconstrained pure RL (`farm_s16_counter` hit **`0.243/g`**, cutting S15 counter's `0.462/g` by **`-47.4%`**!; `farm_s16_wB` hit `0.260/g` full-game and **`0.003/g`** in late-game forks!).

---

## 5. Wave-A (`17×17`), Joint Dual-Defender Merit, R1.5 Mini-M6 & Wave-B (`18×18` / `20×18`)

### 5.1 Stage-16 Fixed Joint Dual-Defender Merit (Full `20`-Opponent Matrix)

| Defender | Indiv Pass | `max_vs_4` | Beaten `>=85%` | vs `exp_farm15_self` | vs `exp_farm15_cross` | vs `exp_farm14_self` | vs `exp_farm14_cross` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`offside_s16_rush_defender`** *(NEW)* | **PASS** *(Single Merit PASS!)* | **`99.25%`** | **`0 / 4`** | **`82.50%`** | **`93.88%`** | **`67.75%`** | **`99.25%`** |
| `offside_s14_jugg_defender` | **PASS** | `87.00%` | `1 / 4` | **`87.00%`** | `48.88%` | `15.25%` | `14.25%` |
| `offside_s15_rush_defender` | **PASS** | `98.75%` | `2 / 4` | `1.00%` | `8.38%` | `63.62%` | `98.75%` |
| `offside_s12_rush_defender` | **PASS** | `72.50%` | `2 / 4` | `72.50%` | `40.88%` | `10.25%` | `7.38%` |

- **Joint-Merit Passing Pairs (`2 / 6`):**
  1. **`offside_s16_rush_defender + offside_s14_jugg_defender`**: **`PASS`** (`r_full = -0.0650 <= 0.45`, joint max vs 4 exps = `87.00% / 93.88% / 67.75% / 99.25%`, `3/4 >= 75%`, `4/4 >= 60%`).
  2. **`offside_s16_rush_defender + offside_s12_rush_defender`**: **`PASS`** (`r_full = +0.2450 <= 0.45`, joint max vs 4 exps = `82.50% / 93.88% / 67.75% / 99.25%`, `3/4 >= 75%`, `4/4 >= 60%`).

### 5.2 R1.5 Portfolio (`17×17`) & `2 × 300u` Mini-Exploiters

- **R1.5 Portfolio (`dual_merit_20_25_primary_ts60_tc45_alldef_di10_15_rff90_rdd45`):** `farm_s16_flagship 30.00% (EV0=59.54%) + farm_s13_wB 23.95% (41.95%) + farm_s15_counter 21.05% (59.63%) + offside_s16_rush_defender 15.00% (45.00%) + offside_s12_rush_defender 10.00% (27.89%)` (`Farm = 75.0% / Def = 25.0%`, `eff_sup = 4.461`, `self_dom = 59.63%`, `cross_dom = 45.00%`, `mean_r = +0.080`).
- **R1.5 Mini-Exploiter Mixture Scores (400g paired-seed mirrored per target):**
  - `exp_farm16a_self` (`init = farm_s16_flagship`, `300u`, `healthy=True, early_stopped=False`): **`73.01%`** (`CI95 [71.1, 74.8]%`; vs `s16_flagship`: `71.75%`, `s15_counter`: `48.12%`, `s13_wB`: `75.88%`, `s16_rush_def`: `93.75%`, `s12_rush_def`: `91.25%`).
  - `exp_farm16a_cross` (`init = offside_s16_rush_defender`, `300u`, `healthy=True, early_stopped=False`): **`85.12%`** (`CI95 [83.5, 86.7]%`; vs `s16_flagship`: `78.50%`, `s15_counter`: `94.00%`, `s13_wB`: `86.25%`, `s16_rush_def`: `90.00%`, `s12_rush_def`: `76.25%`).
- **Wave-B Smart-Init Exact 400g Survival Audit:**
  - **`farm_s16_counter` (SELECTED):** `M4 = 92.65%`, `vs e16a_self = 53.75%` (`215-0-185`, CI `[49.0, 58.5]%`, skew `+6.50pp`), `vs e16a_cross = 48.00%` (`192-0-208`, CI `[43.0, 53.25]%`, skew `+2.00pp`), `min_surv = 48.00%`, `score = 140.65`.
  - `farm_s16_flagship`: `M4 = 92.81%`, `vs e16a_self = 28.25%`, `vs e16a_cross = 21.50%`, `T1_bonus = +4.0`, `score = 118.31`.
  - `farm_s15_wB`: `M4 = 93.70%`, `vs e16a_self = 33.25%`, `vs e16a_cross = 18.25%`, `T1_bonus = +4.0`, `score = 115.95`.

### 5.3 Zero-Blind-Spot `20×18` Rectangular Attacker-Row Completion & `farm_s16_wB` Dominance

After training `farm_s16_wB` (`700u`, `500u` strict pure-RL tail), all `22` missing `400g` pairs between `{exp_farm16a_self, exp_farm16a_cross}` and all `18` pre-M6 agents were evaluated (`r15_att_rows_20x18`), yielding a `0`-blind-spot exact `20×18` matrix:
- **`farm_s16_wB` vs `exp_farm16a_self`:** **`81.75%`** (`327-0-73`, CI `[77.8, 85.5]%`, skew `-3.50pp`)
- **`farm_s16_wB` vs `exp_farm16a_cross`:** **`99.00%`** (`396-0-4`, CI `[98.0, 99.8]%`, skew `-2.00pp`)
- **`farm_s16_wB` vs ALL 17 pre-M6 agents:** `72.62%` (`exp_farm15_self`) to `99.25%` (`offside_s15_rush_defender`) — **100% undefeated across 19/19 opponents pre-M6 and 21/21 post-M6!**

---

## 6. Final R1.5-Aware Deploy Portfolio (`20×18`), Final `85.2M` M6 & `20×20` Exact Core LPs

### 6.1 Final Deploy Portfolio ([`final_deploy_portfolio_s16.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s16/final_deploy_portfolio_s16.json))

- **Regime:** `r15cap_dual_all_20_25_fb_a_ts60_tc45_defsub_di10_15_rff90_rdd45` (`20×18` rectangular selector, `r15_att_cap <= 72.0%` enforced: `exp_farm16a_self = 67.38%`, `exp_farm16a_cross = 68.83%`, `Farm = 75.38% / Def = 24.62%`, `PassiveFlag = 30.00% <= 30%`, `eff_sup = 4.021`, `self_dom = 60.00% [farm_s14_wB]`, `cross_dom_def_sub = 45.00% [offside_s15_rush_defender]`, `cross_dom_all = 51.85% [offside_s16_rush_defender]`, `r_full(n=20): mean_r = +0.054, max_ff = +0.551, max_dd = -0.290`).
- **Active Members (100% canonical `sim_hash=1978f5d7`, `wait1_only=True`, `forbid_subbrf_farm_p2=False`):**
  - `farm_s14_wB`: `33.72%` (`EV_0 = 60.00%`)
  - `farm_s16_flagship`: `30.00%` (`EV_0 = 51.19%`)
  - `offside_s15_rush_defender`: `14.62%` (`EV_0 = 45.00%`)
  - `farm_s13_wB`: `11.66%` (`EV_0 = 39.42%`)
  - `offside_s12_rush_defender`: `10.00%` (`EV_0 = 32.37%`)

### 6.2 Final `85.2M` (`2 × 650u` FULL) Dual-Basin M6 Results

| Exploiter (Init, Budget) | Hygiene / Full 650u | `EV_0` -> Final Mix WR% (RL Gain) | Paired 95% CI | `farm_s14_wB` (`33.72%`) | `farm_s16_flagship` (`30.00%`) | `offside_s15_rush_def` (`14.62%`) | `farm_s13_wB` (`11.66%`) | `offside_s12_rush_def` (`10.00%`) | vs Excluded `farm_s16_wB` | vs Excluded `offside_s16_rush_def` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`exp_farm16_self`** (`farm_s16_flagship`, `650u`) | `healthy=True`, `early_stopped=False`, `avgR=19.4` | `51.19%` -> **`62.33%`** (`+11.14 pp`) **GOLD!** | **`[60.03, 64.60]%`** | **`47.00%`** (`188-0-212`, `[42.25,52.0]%`, `+10.0pp`) | **`44.00%`** (`176-0-224`, `[38.75,49.25]%`, `+2.0pp`) | `99.00%` (`396-0-4`, `[98.0,99.75]%`, `+1.0pp`) | `80.25%` (`321-0-79`, `[76.5,83.75]%`, `-4.5pp`) | `94.50%` (`378-0-22`, `[92.0,96.75]%`, `+1.0pp`) | **`33.00%`** (`132-0-268`, `-2.0pp`) | `89.00%` (`356-0-44`, `-1.0pp`) |
| **`exp_farm16_cross`** (`offside_s15_rush_def`, `650u`) | `healthy=True`, `early_stopped=False`, `avgR=14.0` | `45.00%` -> **`77.14%`** (`+32.14 pp`) | **`[75.26, 78.98]%`** | `94.25%` (`377-0-23`, `[92.0,96.25]%`, `-2.5pp`) | `70.75%` (`283-0-117`, `[66.25,75.0]%`, `+6.5pp`) | `83.12%` (`332-1-67`, `[79.38,86.62]%`, `+2.25pp`) | **`36.50%`** (`146-0-254`, `[31.74,41.5]%`, `-2.0pp`) | `77.25%` (`307-4-89`, `[73.0,81.38]%`, `+0.5pp`) | **`32.25%`** (`129-0-271`, `-3.5pp`) | **`14.50%`** (`58-0-342`, `+0.0pp`) |

### 6.3 Exact Core LP Progression Across Stages (`14×14` -> `17×17` -> `18×18` -> `20×20`)

| Exact LP Metric | Stage-14 Post-M6 (`20×20`) | Stage-15 Post-M6 (`20×20`) | Stage-16 Wave-A (`17×17`) | Stage-16 Wave-B (`18×18`) | **Stage-16 Post-M6 (`20×20`)** | Delta vs S15 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **All-Main Core LP** | `58.96%` | `59.10%` | **`50.00%`** (`100% s16_cnt`) | **`50.00%`** (`100% s16_wB`) | **`50.00%`** (`100% farm_s16_wB`) | **`-9.10 pp`** |
| **Canonical Deploy `[75-80%]F` LP** | `84.53%` | `61.30%` | `59.20%` | `57.80%` | **`57.80%`** (`80% s16_wB + 20% s14_jugg`) | **`-3.50 pp`** |
| **Canonical Deploy `[75-85%]F` LP** | `84.53%` | `61.30%` | `58.35%` | `55.85%` | **`55.85%`** (`85% s16_wB + 15% s14_jugg`) | **`-5.45 pp`** |
| **All-Mains `>=75%-Farm` LP** | `75.29%` | `61.02%` | **`50.00%`** | **`50.00%`** | **`50.00%`** (`100% farm_s16_wB`) | **`-11.02 pp`** |
| **`100% Farm-Only (Canonical)` LP** | `85.08%` | `64.07%` | `62.90%` | **`50.00%`** | **`50.00%`** (`100% farm_s16_wB`) | **`-14.07 pp`** |
| **Symmetric Nash Exploitability** | `0.00 pp` | `0.00 pp` | `0.00 pp` | `0.00 pp` | **`0.00 pp`** (`100% farm_s16_wB`) | — |

---

## 7. Upgraded Post-Training Counterfactual Critic `dV` Audit ([`post_train_critic_dv.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s16/post_train_critic_dv.json))

Probed on `n = 400` real Offside midgame states + `n = 306` late-game `R20–R26` states (`53` real `4-x` BRF states, `209` `R20–R24`, `97` `R25–R26` from `offside_v2026_5_r18_28_brf_gz_eval.btdbarch`):

| Counterfactual Probe (Strict Sign) | `farm_s15_wB` (`8/10`) `net / gross` | **`farm_s16_flagship_u750`** (`8/10`) `net / gross` | **`farm_s16_counter_u750`** (`8/10`) `net / gross` | **`farm_s16_wB_u700`** (**`9/10`**) `net / gross` | `offside_s16_rush_def` (`7/10`) `net / gross` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `farm_00_to_01` (`net < 0`) | `-0.00098 / -0.00074` | **`-0.00001`** `/ +0.00052` | **`-0.00007`** `/ -0.00000` | **`-0.00106 / -0.00104`** | `-0.00215 / -0.00098` |
| `farm_10_to_11` (`net < 0`) | `-0.00092 / -0.00069` | `+0.00009 / +0.00053` *(FAIL)* | **`-0.00015 / -0.00010`** | **`-0.00125 / -0.00124`** | `-0.00214 / -0.00097` |
| `farm_00_to_10` (`gross > 0`) | `+0.00023 / +0.00060` | **`+0.00045 / +0.00108`** | **`+0.00032 / +0.00046`** | **`+0.00013 / +0.00025`** | `-0.00217 / -0.00020` *(FAIL)* |
| `farm_10_to_20` (`gross > 0`) | `+0.00038 / +0.00075` | **`+0.00095 / +0.00159`** | **`+0.00132 / +0.00151`** | `-0.00016 / -0.00004` *(FAIL)* | `-0.00177 / -0.00022` *(FAIL)* |
| `farm_20_to_30` (`gross > 0`) | `-0.00037 / +0.00007` | `-0.00171 / -0.00097` *(FAIL)* | `-0.00132 / -0.00117` *(FAIL)* | `-0.00114 / +0.00001` *(PASS!)* | `-0.00363 / -0.00058` *(FAIL)* |
| `farm_02_to_03_bank` (`gross > 0`) | `+0.00028 / +0.00068` | **`+0.00007 / +0.00078`** | **`+0.00127 / +0.00136`** | **`+0.00039 / +0.00065`** | `-0.00098 / +0.00007` |
| `farm_03_to_04_bia` (`gross > 0`) | `+0.00076 / +0.00133` | **`+0.00071 / +0.00093`** | `-0.00025 / -0.00007` *(FAIL)* | **`+0.00110 / +0.00172`** | `+0.00173 / +0.00330` |
| `dart_02_to_03_trip` (`gross > 0`) | `+0.00042 / +0.00061` | **`+0.00158 / +0.00196`** | **`+0.00029 / +0.00045`** | **`+0.00044 / +0.00053`** | `+0.00238 / +0.00398` |
| **`R20–R26 BRF 4-0->4-2`** (`gross > 0`) | `-0.03470 / -0.02620` *(FAIL)* | `-0.00374 /` **`+0.00246`** *(PASS!)* | `-0.00124 /` **`+0.00869`** *(PASS!)* | **`+0.00044 / +0.00858`** *(PASS!)* | `+0.01595 / +0.02677` *(PASS!)* |
| **`R20–R26 BRF 4-1->4-2`** (`gross > 0`) | `-0.02454 / -0.01638` *(FAIL)* | **`+0.00261 / +0.00851`** *(PASS!)* | `-0.00505 /` **`+0.00444`** *(PASS!)* | `-0.00068 /` **`+0.00701`** *(PASS!)* | `+0.01832 / +0.02853` *(PASS!)* |

**Key Takeaway:** ALL FOUR Stage-16 agents restored positive `R20–R26 BRF` `dV_gross` (`4-0->4-2` AND `4-1->4-2`), and **`farm_s16_wB_u700` hit `9/10` strict critic signs** (matching `farm_s13_flagship_u750`'s `9/10`, while ALSO passing `farm_20_to_30` gross `> 0` and strongly penalizing dead-LL `0-1`/`1-1` at `-0.00106`/`-0.00125`)!

---

## 8. Key Artifact Paths

- Orchestrator: [`scripts/run_offside_farm_stage16.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_offside_farm_stage16.py)
- Campaign Log: [`logs/offside_farm_s16/campaign.log`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s16/campaign.log)
- Canonical `20×20` LP Payoff Matrix: [`logs/offside_farm_s16/payoff_20x20_lp.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s16/payoff_20x20_lp.json)
- Final R1.5-Aware Deploy Portfolio (`20×18`): [`logs/offside_farm_s16/final_deploy_portfolio_s16.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s16/final_deploy_portfolio_s16.json)
- Critic `dV` Probe Report: [`logs/offside_farm_s16/post_train_critic_dv.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s16/post_train_critic_dv.json)
- Final Verdict Summary Marker: [`logs/offside_farm_s16/.done_step_16_6_final_m6.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s16/.done_step_16_6_final_m6.json)
- Checkpoints (90/90 unrestricted `forbid_subbrf_farm_p2=False`):
  - `checkpoints_offside_farm_s16/farm_s16_flagship/ckpt_u750.pt` (also `ckpt_u200.pt`, `ckpt_u700.pt`)
  - `checkpoints_offside_farm_s16/farm_s16_counter/ckpt_u750.pt` (also `ckpt_u200.pt`)
  - `checkpoints_offside_farm_s16/offside_s16_rush_defender/ckpt_u500.pt`
  - `checkpoints_offside_farm_s16/farm_s16_wB/ckpt_u700.pt` (also `ckpt_u200.pt`)
  - `checkpoints_offside_farm_s16/exp_farm16_self/latest.pt`, `checkpoints_offside_farm_s16/exp_farm16_cross/latest.pt`
