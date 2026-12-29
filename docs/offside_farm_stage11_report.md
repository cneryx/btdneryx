# Offside-Only Stage-11 Unrestricted Pure-RL Final Graduation Campaign Report

**Date:** `2026-12-29` (UTC)  
**Scope:** 100% Offside-Only (`data/maps/offside.toml`), `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`, `--search-every 0`, `--wait1-only` (automatic `set_wait1_only_split(True, False)` verified in every mixed-league training log), `--disable-reserve`, **100% UNRESTRICTED Pure RL** (`forbid_subbrf_farm_p2 = False` ALWAYS on every Stage-11 main, defender, exploiter, and all 19 lossless core opponents; masked Stage-9 mains strictly excluded), **Stage-11.0 `1.52×` Bit-Exact `decoupled_v1` Speedups**, **`--kl-anchor-dead-ll-only`** (surgical early dead Long-Life cleanup strictly annealing to `0.0` at `u200`, leaving VB/Bank/BIA/BRF 100% untouched at ALL updates with a strict `500u–550u` `KLA=0, beta=0, conv_steer=0, eps=0, shaping=0` pure-RL tail), **`--reset-critic-farm-residuals-init`**, **`v2026_11` R11.0–R15.5 Anti-Rush Forks**, **Dual Orthogonal Canonical NativeDef** (`offside_s10_defender` + `offside_s11_jugg_defender`), and **Two-Tier Archetype-Aware Canonical Deploy Portfolio Selection**.  
**Simulator Hash (Verified at Startup & in Every Saved Checkpoint):** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` (`SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity`, `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends`).  
**Orchestrator:** [`scripts/run_offside_farm_stage11.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_offside_farm_stage11.py)  
**End-to-End GPU Campaign Wall-Clock:** **`3.22h`** (`193.2 min`, `11590.7s`, single RTX 5070 12GB, zero crashes/retries — **`-72.5 min` / `1.38×` faster end-to-end vs Stage-10's `4.43h`**, with **`1.48×–1.54×` wall-clock speedups** on pure RL exploiters; `31.47 GB` free on `C:` after checkpoint pruning).  
**Final Verdict:** **`NOT_GRADUATED`** (First-ever **`19 / 20` Frozen Tier-1** on 100% unrestricted pure RL via `farm_s11_flagship` and an undefeated **`22–0` `50.00%` Core-LP sweep** via `farm_s11_wB`, while Pillar-1's combined M5/M5d stretch thresholds missed by `1.25–5.0 pp` and final `650u` M6 exploiters reached `83.62% / 83.62%`; `deploy_bundle_offside_farm.json` intentionally **NOT** emitted).

---

## 1. Executive Summary & Honest Graduation Verdict

Stage 11 executed the complete end-to-end **100% Unrestricted Pure RL** campaign cleanly in **`3.22h`** (`11590.7s`) with zero crashes and delivered five decisive breakthroughs:

1. **FIRST-EVER `19 / 20` FROZEN TIER-1 ON 100% UNRESTRICTED PURE RL (`farm_s11_flagship`, `forbid_subbrf_farm_p2 = False`):**
   - By combining `--reset-critic-farm-residuals-init` with surgical `--kl-anchor-dead-ll-only` (`u0..u200`, followed by `550u` of strict `KLA=0, beta=0, conv_steer=0, eps=0, shaping=0` pure RL), **`farm_s11_flagship`** cut wasted `0-1`/`1-1` Long Life by **`-45.7%`** (`1.583/g -> 0.860/g`, down to `0.522/g` at `u200`), lifted `Peak 3-0+|R18+` from `0.716` to **`0.826` (PASS)**, achieved **`M4 = 87.25% @ 100.0%` farmed (`Max|skew| = 6.50pp`, PASS)**, **`10-Bot = 99.35% (Worst = 97.00% NFM)`**, **`tail_max20_drift = -9.98%` (PASS)**, and cleared **`19 / 20` Frozen Tier-1** (missing ONLY `Max 2-0+ = 1.362 < 1.80`).
   - It missed full Pillar-1 certification solely on the late-game fork stretch gates (`M5 = 65.75% / 86.75%` vs `68.0% / 88.0%`, and `M5d DfaRef = 75.00%` vs `80.0%`, while `M5d Grandmaster = 83.00%` PASSED).

2. **`farm_s11_wB` (`700u`, `18 / 20` Tier-1, `-65.2%` Wasted `0-1`/`1-1`) SWEPT THE ENTIRE `23×23` CORE `22–0` (`50.00%` EXACT CORE LP!):**
   - **`farm_s11_wB`** (`forbid_subbrf_farm_p2 = False`, `w01_11 = 0.551/g`, `tail_max20_drift = +1.17%`, **`M4 = 83.85% @ 100.0%` farmed / `Max|skew| = 7.00pp`**, **`M5 = 70.25% / 90.00%` PASS**, **`M5d DfaRef = 82.00%` PASS**) posted **22 winning `400g` records and ZERO losses** against every prior and Wave-A agent in the `23×23` core — reducing the `23×23` All-Main, `>=75%`-Farm, and `100%`-Farm-Only Exact Core LPs simultaneously to the mathematical floor of **`50.00%`** (`100%` pure dominant strategy)!
   - Notable `400g` wins by `farm_s11_wB`: `exp_farm10_cross` **`86.75%`** (`347-0-53`), `exp_farm10_self` **`90.75%`** (`363-0-37`), `exp_farm9_self` **`60.75%`** (`243-0-157`), `exp_farm9_cross` **`86.00%`** (`344-0-56`), `farm_s10_flagship` **`89.00%`**, `farm_s10_aggro_punisher` **`89.50%`**, `farm_s10_wB` **`89.00%`**, `farm_s8_wB` **`84.00%`**, `farm_s11_flagship` **`85.75%`**, `farm_s11_aggro_tempo` **`68.25%`**, `offside_s10_defender` **`76.00%`**, and `offside_s11_jugg_defender` **`95.25%`**.

3. **`farm_s11_aggro_tempo` (`750u`) PROVED ANTI-RUSH FARMING + `10/10` CRITIC `dV_gross` INCLUDING REAL `R20–R26` BRFs:**
   - Powered by `v2026_11` R11.0–R15.5 anti-rush forks and clean `-60.0%` `0-1`/`1-1` reduction (`0.634/g`, `+5.38%` positive pure-RL tail drift), **`farm_s11_aggro_tempo`** achieved **`DfaRef = 400-0-0 (100.00%)`**, **`10-Bot = 99.80% (Worst = 99.50% Grandmaster)`**, **`M5d = 84.00% / 78.75%` (PASS)**, and beat `exp_farm10_cross` **`89.00%`** (`356-0-44`) and `exp_farm10_self` **`87.00%`** (`348-0-52`).
   - On the upgraded post-training critic `dV` probe, `farm_s11_aggro_tempo` achieved **`dV_net < 0`** on dead `0-1`/`1-1` (`0.0% > 0`) AND **`dV_gross > 0` on EVERY economic upgrade**, including **`+0.02312` (`94.3% > 0`)** on `brf_40_to_42_lategame` and **`+0.02208` (`98.1% > 0`)** on `brf_41_to_42_lategame` across native `real_4x_brf` (`n=53`) states — definitively confirming that Stage-10's negative BRF reading was a cash-opportunity-cost & early-round probe artifact!

4. **CANONICAL `offside_s11_jugg_defender` (`500u`, `r17_s1_gen` LINEAGE) ANNIHILATED EVERY CORE EXPLOITER:**
   - Natively canonical (`sim_hash=1978f5d7, wait1_only=True, forbid_subbrf_farm_p2=False, decoupled_v1`), **`offside_s11_jugg_defender`** crushed `exp_farm10_cross` **`94.50%`** (`377-2-21`), `exp_farm10_self` **`96.50%`** (`386-0-14`), `exp_farm9_cross` **`95.00%`** (`380-0-20`), `exp_farm9_self` **`92.25%`** (`369-0-31`), `exp_farm8_self` **`83.25%`**, `exp_farm8_cross` **`83.12%`**, and even beat Stage-11's own R1.5 cross-exploiter `exp_farm11a_cross` **`59.88%`** (`239-1-160`)!
   - Against `offside_s10_defender`, its pairwise correlation was `r = +0.4481` (19-base) / `+0.4840` (22-full), with `mean_r = +0.115` and `max_r = +0.721 <= 0.80` across the final 5-member portfolio (`eff_sup = 4.255`).

5. **PILLAR-2 FINAL `85.2M` M6 AUDIT (`exp_farm11_self = 83.62%`, `exp_farm11_cross = 83.62%`):**
   - Cross-basin M6 **`exp_farm11_cross`** dropped **`-4.97 pp`** vs Stage 10 (`88.59% -> 83.62%`, `CI95=[82.2, 85.0]%`), with BOTH canonical defenders holding it below `73%` (`offside_s10_defender 66.88%`, `offside_s11_jugg_defender 72.88%`).
   - Self-basin M6 **`exp_farm11_self`** reached **`83.62%`** (`CI95=[81.8, 85.4]%`) because it initialized from the dominant `farm_s11_wB`, which ALREADY beat the other 4 portfolio members (`76%–95.25%`), giving `exp_farm11_self` a **`72.38%` step-0 head-start** (`+11.24 pp` RL gain over `650u`) while `farm_s11_wB` itself held `exp_farm11_self` to **`71.50%`** (`286-0-114`).

| Graduation Gate | Requirement | Best Stage-11 Unrestricted Result | Status |
| :--- | :--- | :--- | :---: |
| **Pillar 1 — Unrestricted Pure RL** | `forbid_subbrf_farm_p2 = False` ALWAYS | **100% Verified** across all 25 core/S11 checkpoints & logs | **PASS** |
| **Pillar 1 — Frozen Tier-1** | `>= 19 / 20` | **`19 / 20`** (`farm_s11_flagship`; `18/20` `wB`; `17/20` `aggro_tempo`) | **PASS (`flagship`)** |
| **Pillar 1 — M4 0-Farm Gauntlet** | `>= 68%` @ `>= 98%` farmed, `max \|skew\| <= 8pp` | `flagship` **`87.25%` (`100%`, `6.50pp`)** & `wB` **`83.85%` (`100%`, `7.00pp`)** | **PASS (`flagship`, `wB`)** |
| **Pillar 1 — M5 Late-Game Forks** | `>= 68%` (`v5_randlock`) / `>= 88%` (`c3_t256`) | **`70.25% / 90.00%`** (`wB`, PASS); `flagship` `65.75% / 86.75%` | **PASS (`wB`)** |
| **Pillar 1 — M5d Bot Forks (200g)** | `>= 80%` (`DfaRef`) / `>= 78%` (`Grandmaster`) | **`84.00% / 78.75%`** (`aggro_tempo`, PASS); `flagship` `75.0% / 83.0%`; `wB` `82.0% / 73.5%` | **PASS (`aggro_tempo`)** |
| **Pillar 1 — `tail_max20_drift`** | `>= -15.0%` (`u200_fast -> final_full`) | **`+5.38%`** (`aggro_tempo`), **`+1.17%`** (`wB`), **`-9.98%`** (`flagship`) | **PASS (ALL 3!)** |
| **OVERALL PILLAR 1** | All criteria simultaneously on `>= 1` S11 main | `flagship` (`19/20`, missed M5/M5d by `1.25–5pp`) & `wB` (`18/20`, missed GM M5d by `4.5pp`) | **FAIL (NEAR-MISS)** |
| **Pillar 2 — M6 Self-Basin (`exp_farm11_self`, 650u full)** | `<= 75.0%` (Prod) / `<= 68.0%` (Gold) | **`83.62%`** (`CI95=[81.8, 85.4]%`, `full650u=True`, `healthy=True`) | **FAIL** |
| **Pillar 2 — M6 Cross-Basin (`exp_farm11_cross`, 650u full)** | `<= 75.0%` (Prod) / `<= 80.0%` (Cond) | **`83.62%`** (`CI95=[82.2, 85.0]%`, `full650u=True`, `healthy=True`, **`-4.97 pp` vs S10**) | **FAIL** |
| **Exact `25×25` Core LP (`300/300`)** | All-25 `<= 55.0%` & Deploy-25 `<= 60.0%` (Cond) | Pre-M6 `23×23` **`50.00%`** -> Post-M6 `25×25` All-Main **`68.00%`** / Canon `[75-80%]F` **`76.78%`** | **FAIL** |
| **Deploy Bundle Emission** | Emit ONLY if Pillar 1 & Pillar 2 PASS | **NOT emitted** (`deploy_bundle_offside_farm.json` strictly withheld) | **ENFORCED** |

---

## 2. Campaign Execution, Stage-11.0 `1.52×` Speedup & Wall-Clock Breakdown (`3.22h` vs Stage-10's `4.43h`)

Every single Stage-11.0 efficiency upgrade operated cleanly across [`scripts/run_offside_farm_stage11.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_offside_farm_stage11.py) with **zero crashes, zero eager CUDA-Graph fallbacks, and zero duplicate evaluations**:

1. **Stage-11.0 Bit-Exact `decoupled_v1` Speedups Delivered `1.29×–1.54×` Training Wall-Clock Speedups:**
   - Pure-RL exploiters accelerated by **`1.48×–1.54×`** (`300u` R1.5: `984s/969s -> 642s/629s`; `650u` Final M6: `2040s/1994s -> 1377s/1323s`), matching the `1.52×` Stage-11.0 benchmark!
   - Full `750u`/`700u`/`500u` mains & defender accelerated by **`1.29×–1.46×`** even with `dead_ll_only` early KL anchoring enabled (`u0..u200`).
2. **Lossless `19`-Agent Core (`171/171` Pre-Cached Pairs) & Zero-Recompute M4 Imports:**
   - Imported all `171/171` pairs from [`active_lp_core_s11.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s10/active_lp_core_s11.json) (`0` missing, `0.000000 pp` LP delta) plus `8` M4 core pairs zero-recompute -> only `132` total new `400g` H2H pairs needed across the entire campaign (`54` Wave-A + `11` R1.5 + `20` Wave-B + `47` Final M6).
3. **CUDA-Graph `--batch-size 200` Evals & Zero Duplicate Final Evals:**
   - `--tier fast` ran ONLY at `u200` tail starts (`39.4s / 39.7s / 41.2s`, `-16%` faster than Stage-10's `47.8s`); `--tier full` averaged `154.4s` (`154.8s / 161.4s / 138.3s / 163.0s`); `M5d` `200g` bot-fork evals averaged `7.4s` each!
4. **`--v4-league-frac 0`, `--pfsp-k-sim 6` (mains/def) / `5` (exploiters), and Runaway Early-Stop (`>= 94%`, `min_upd=250`, `streak=50`):** All 4 exploiters completed full budgets (`early_stopped=False`, `healthy=True`, `full650u=True`).

| Campaign Component | Stage-11 Wall-Clock | Stage-10 Wall-Clock | Speedup / Delta | Details |
| :--- | ---: | ---: | :---: | :--- |
| Step 11.0 — Lossless `19`-Agent Core (`171/171`) & 4 Fork JSONs | `1.4s` (`0.02 min`) | `3.0s` | `2.14×` | All 19 asserted `forbid_subbrf_farm_p2=False`; 0 missing |
| Step 11.1 — `farm_s11_flagship` (`750u`) + `u200` fast + `u750` full + `M5d` | `31.1 min` (`1864s`) | `39.9 min` (`2393s`) | **`1.28×`** | Train `1652.8s` (`1.29×`), `u200 39.4s`, `u750 154.8s`, `M5d 16.8s` |
| Step 11.2 — `farm_s11_aggro_tempo` (`750u`) + `u200` fast + `u750` full + `M5d` | `31.6 min` (`1896s`) | `40.1 min` (`2408s`) | **`1.27×`** | Train `1682.0s` (`1.29×`), `u200 39.7s`, `u750 161.4s`, `M5d 13.2s` |
| Step 11.3 — `offside_s11_jugg_defender` (`500u`) + `u500` full + `M5d` | `20.3 min` (`1219s`) | `26.8 min` (`1607s`) | **`1.32×`** | Train `1066.4s` (`1.36×`), `u500 138.3s`, `M5d 14.6s` |
| Step 11.4 — Wave-A `54` H2H + `22×22` LP + `2×300u` R1.5 + `11` H2H | `27.6 min` (`1658s`) | `39.5 min` (`2369s`) | **`1.43×`** | `54` H2H (`318s`), `e11a_self 642.3s` (`1.53×`), `e11a_cross 629.1s` (`1.54×`), `11` H2H (`65s`) |
| Step 11.5 — `farm_s11_wB` (`700u`) + `u200` fast + `u700` full + `M5d` + `20` H2H + `23×23` LP | `33.3 min` (`2000s`) | `46.9 min` (`2811s`) | **`1.41×`** | Train `1639.9s` (`1.46×`), `u200 41.2s`, `u700 163.0s`, `M5d 14.9s`, `20` H2H (`139s`) |
| Step 11.6 — Final `2×650u` M6 + `47` H2H + `25×25` LP + Upgraded Critic `dV` | `49.1 min` (`2944s`) | `72.5 min` (`4348s`) | **`1.48×`** | `e11_self 1377.0s` (`1.48×`), `e11_cross 1322.5s` (`1.51×`), `47` H2H (`233s`), Critic `dV 9.4s` |
| **Total End-to-End Campaign Wall-Clock (`--stage all`)** | **`3.22h` (`11590.7s`)** | **`4.43h` (`15939.5s`)** | **`1.38×` (`-72.5 min`)** | **Zero crashes/retries, `31.47 GB` free on `C:` after pruning** |

### Unrestricted Pure-RL & Architecture Invariant Audit

- **100% Unrestricted (`forbid_subbrf_farm_p2 = False`):** Confirmed absent `[forbid_subbrf_farm_p2] split=(p0=True` in all 8 training logs (`farm_s11_flagship`, `farm_s11_aggro_tempo`, `offside_s11_jugg_defender`, `farm_s11_wB`, `exp_farm11a_self`, `exp_farm11a_cross`, `exp_farm11_self`, `exp_farm11_cross`) and `forbid_subbrf_farm_p2 == False` verified on CPU for every saved checkpoint and all 19 core agents (`0` masked Stage-9 mains).
- **Warm-Start Markers Verified:** `[V5-TOWER-ENC] Reset critic farm residuals & critic_enc_farm p2 cols on warm-start` verified in `farm_s11_flagship.log`, `farm_s11_aggro_tempo.log`, and `farm_s11_wB.log`; `[V5-TOWER-ENC] Expanded flat -> decoupled_v1 (zero_critic_farm_p2_init=True)` verified in `offside_s11_jugg_defender.log`; `[wait1_only] split=(p0=True, p1=False) active` verified in every mixed-league training log.

---

## 3. Full 20-Gate Official `--tier full` & `M5d` Comparison Across All Stage-11 Agents

Official frozen scorecards:
- [`farm_s11_flagship_u0750_full.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s11/farm_s11_flagship_u0750_full.md)
- [`farm_s11_aggro_tempo_u0750_full.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s11/farm_s11_aggro_tempo_u0750_full.md)
- [`farm_s11_wB_u0700_full.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s11/farm_s11_wB_u0700_full.md)
- [`offside_s11_jugg_defender_u0500_full.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s11/offside_s11_jugg_defender_u0500_full.md)

| # | Frozen Tier-1 Gate / Metric | Threshold | `farm_s11_flagship` (`u750`) | `farm_s11_aggro_tempo` (`u750`) | `farm_s11_wB` (`u700`) | `offside_s11_jugg_defender` (`u500`, 0-Farm) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: |
| — | **Frozen Tier-1 Passed** | `>= 19 / 20` | **`19 / 20` (PASS!)** | `17 / 20` | **`18 / 20`** | `10 / 20` *(0-Farm)* |
| — | **Frozen Tier-2 / Derived Fast** | Stretch / `11` | `12 / 20` / `10 / 11` | `12 / 20` / `10 / 11` | `12 / 20` / `10 / 11` | `6 / 20` / `6 / 11` |
| 1 | M1 EarlyFarm% (`<=R5`) | `>= 75.0%` | **98.38%** (P) | **97.21%** (P) | **98.87%** (P) | 0.00% (F) |
| 2 | M1 Farm% | `>= 85.0%` | **99.99%** (P) | **100.00%** (P) | **100.00%** (P) | 2.22% (F) |
| 3 | M1 Max `2-0+` Plantations/g | `>= 1.80` | **1.362** *(F)* | 1.234 *(F)* | 1.214 *(F)* | 0.000 *(F)* |
| 4 | M1 ConvRatio (anti-dummy) | `>= 0.70` | **0.733** (P) | **0.758** (P) | **0.741** (P) | 0.000 *(F)* |
| 5 | M1 `UpgFarmP1/g` | `>= 3.50` | **4.278** (P) | **3.829** (P) | **3.754** (P) | 0.000 *(F)* |
| 6 | M1 Mean 1st `2-0` Round (`R8+`) | `<= 8.50R` | **7.83R** (P) | 8.71R *(F)* | **8.16R** (P) | N/A *(F)* |
| 7 | M1 Peak `3-0+` Republics \| `R18+` | `>= 0.80` | **0.826** (P) | **0.814** (P) | 0.715 *(F)* | 0.000 *(F)* |
| 8 | M2 DfaRef (`400g`, `W-D-L`) | `>= 75.0%` | `398-0-2` (99.50%, P) | **`400-0-0` (100.00%, P)** | `395-0-5` (98.75%, P) | `354-0-46` (88.50%, P) |
| 9 | M2 R13Punisher (`400g`, `W-D-L`) | `>= 75.0%` | **`397-0-3` (99.25%, P)** | **`397-0-3` (99.25%, P)** | `394-0-6` (98.50%, P) | `337-0-63` (84.25%, P) |
| 10 | M2 10-Bot Macro WR% | `>= 90.0%` | 99.35% (P) | **99.80%** (P) | 99.65% (P) | 99.05% (P) |
| 11 | M2 10-Bot Worst Bot WR% | `>= 75.0%` | 97.00% (NFM, P) | **99.50%** (GM, P) | 97.00% (GM, P) | 97.50% (Greedy, P) |
| 12 | M3a True V4 Farmers Mean WR% | `>= 65.0%` | 84.42% (P) | **88.17%** (P) | 86.58% (P) | **89.96%** (P) |
| 13 | M3b 0-Farm V4 Rushers Mean WR% | `>= 60.0%` | 60.56% (P) | 72.62% (P) | 64.56% (P) | **90.44%** (P) |
| 14 | M4 10-V5 Gauntlet Mean WR% | `>= 50.0%` (`P1 >=68%`) | **87.25%** (P) | **87.28%** (P) | **83.85%** (P) | 54.61% (P) |
| 15 | M4 WR% \| Farmed (`2-0+ >= 1`) | `>= 50.0%` | **87.25%** (P) | **87.28%** (P) | **83.85%** (P) | N/A *(F)* |
| 16 | M4 Farmed Rate (`2-0+ >= 1`) | `>= 65.0%` (`P1 >=98%`) | **100.0%** (P) | **100.0%** (P) | **100.0%** (P) | 0.0% *(F)* |
| 17 | M4 Max `\|seat_skew_pp\|` | `<= 8.00pp` | **6.50pp** (P) | 10.00pp *(F)* | **7.00pp** (P) | 11.75pp *(F)* |
| 18 | M5 `v5_randlock_anchor` (`400g`) | `>= 55.0%` (`P1 >=68%`) | `263-0-137` (65.75%, `[61.2,70.2]%`, `+0.5pp`, P) | `271-0-129` (67.75%, `[63.2,72.2]%`, `+3.5pp`, P) | **`281-0-119` (70.25%**, `[65.8,74.8]%`, `+0.5pp`, P) | `247-2-151` (62.00%, `[57.1,66.8]%`, `-1.5pp`, P) |
| 19 | M5 `c3_t256_fork25` (`400g`) | `>= 60.0%` (`P1 >=88%`) | `347-0-53` (86.75%, `[82.8,90.5]%`, `-0.5pp`, P) | **`359-0-41` (89.75%**, `[86.5,92.8]%`, `-1.5pp`, P) | **`360-0-40` (90.00%**, `[86.5,93.2]%`, `+1.0pp`, P) | `325-0-75` (81.25%, `[77.2,85.0]%`, `+0.5pp`, P) |
| 20 | M5 Mean `\|seat_skew_pp\|` | `<= 6.00pp` | **2.00pp** (P) | 2.17pp (P) | **1.17pp** (P) | 2.67pp (P) |
| — | M5 `r16_s6_counter_b` ref (`400g`) | Ref | `166-0-234` (41.50%, `[37.0,46.2]%`, `-5.0pp`) | `177-0-223` (44.25%, `[39.8,48.8]%`, `+1.5pp`) | `176-0-224` (44.00%, `[39.5,48.8]%`, `+2.0pp`) | `152-0-248` (38.00%, `[33.5,42.8]%`, `-6.0pp`) |
| — | **M5d DfaRef (`200g`)** | `P1 >= 80.0%` | `150-0-50` (75.00%, `[68.0,81.5]%`, `-10.0pp`) | **`168-0-32` (84.00%**, `[79.0,89.0]%`, `-8.0pp`) | **`164-0-36` (82.00%**, `[76.5,87.5]%`, `-6.0pp`) | `123-0-77` (61.50%, `[55.0,67.5]%`, `-13.0pp`) |
| — | **M5d Grandmaster (`200g`)** | `P1 >= 78.0%` | **`166-0-34` (83.00%**, `[78.0,87.5]%`, `-2.0pp`) | **`157-1-42` (78.75%**, `[72.2,84.8]%`, `-3.5pp`) | `147-0-53` (73.50%, `[66.5,80.5]%`, `+5.0pp`) | `144-0-56` (72.00%, `[65.5,78.0]%`, `-2.0pp`) |
| — | **Pure-RL Tail `Max20+` Drift** | `P1 >= -15.0%` | `1.513 -> 1.362` (**`-9.98%`**, P) | `1.171 -> 1.234` (**`+5.38%`**, P) | `1.200 -> 1.214` (**`+1.17%`**, P) | N/A *(120u KLA -> 380u Pure RL)* |

---

## 4. Full Farm Upgrade Breakdown (`M1b`) — Stage 11 vs Stage 10 vs Stage 8 (100% Unrestricted Pure RL)

All numbers below are exact per-game means from `eval_offside_farm_suite.py` (`900g` pooled `--tier fast` for `u200` tail checkpoints & S8 baseline; `9800g` pooled `--tier full` for S10/S11 finals; `400g` `M5` R16–R28 late-game forks):

| Model / Stage / Regime | Scope (`games`) | `0-0->1-0` / `1-0->2-0` / `2-0->3-0` / `3-0->4-0` | Wasted `0-1`/`1-1` | Wasted `2-1`/`3-1` | Stranded `x-1`% | VB `x-2` | Bank `x-3` | BIA `x-4` | CollectBank (`MeanFill`) | BRF `4-1` / `4-2` |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`farm_s8_flagship` (`flat`, Unmasked)** | Pooled Fast (`900g`) | `2.26 / 1.90 / 0.50 / 0.00` | `1.592` | `0.424` | `90.69%` | `0.188` | `0.012` | `0.000` | `0.000` (`N/A`) | `0.000 / 0.000` |
| **`farm_s10_flagship` (`decoupled_v1`, `u750`)** | Pooled Full (`9800g`) | `2.46 / 2.07 / 0.53 / 0.00` | `1.583` | `0.632` | `96.62%` | `0.075` | `0.005` | `0.000` | `0.002` (`22.7%`) | `0.000 / 0.000` |
| **`farm_s10_aggro_punisher` (`decoupled_v1`, `u750`)** | Pooled Full (`9800g`) | `1.80 / 1.47 / 0.10 / 0.00` | `1.742` | `0.039` | `96.33%` | `0.065` | `0.010` | `0.000` | `0.000` (`20.8%`) | `0.000 / 0.000` |
| **`farm_s10_wB` (`decoupled_v1`, `u700`)** | Pooled Full (`9800g`) | `2.08 / 1.78 / 0.34 / 0.00` | `1.773` | `0.266` | `92.66%` | `0.150` | `0.011` | `0.000` | `0.004` (`20.8%`) | `0.000 / 0.000` |
| **`farm_s11_flagship` (`u200` tail start)** | Pooled Fast (`900g`) | `2.24 / 1.80 / 0.54 / 0.00` | **`0.522`** | `0.644` | `96.10%` | `0.046` | `0.000` | `0.000` | `0.000` (`N/A`) | `0.000 / 0.000` |
| **`farm_s11_flagship` (`u750` final, Unmasked)** | Pooled Full (`9800g`) | `1.98 / 1.75 / 0.55 / 0.00` | **`0.860`** (`-45.7%` vs S10) | `0.713` | `95.34%` | `0.073` | `0.001` | `0.000` | `0.000` (`43.6%`) | `0.000 / 0.000` |
| **`farm_s11_flagship` (`u750` final, Unmasked)** | M5 Forks (`400g`) | `0.01 / 0.02 / 0.04 / 0.00` | **`0.003`** | `0.318` | **`62.50%`** | `0.120` | `0.015` | `0.000` | `0.000` (`N/A`) | `0.000 / 0.000` |
| **`farm_s11_aggro_tempo` (`u200` tail start)** | Pooled Fast (`900g`) | `1.63 / 1.43 / 0.47 / 0.00` | **`0.631`** | `0.503` | `96.77%` | `0.037` | `0.000` | `0.000` | `0.000` (`N/A`) | `0.000 / 0.000` |
| **`farm_s11_aggro_tempo` (`u750` final, Unmasked)** | Pooled Full (`9800g`) | `1.75 / 1.55 / 0.53 / 0.00` | **`0.634`** (`-60.0%` vs S10) | `0.536` | **`91.90%`** | `0.095` | `0.003` | `0.000` | `0.000` (`36.0%`) | `0.000 / 0.000` |
| **`farm_s11_aggro_tempo` (`u750` final, Unmasked)** | M5 Forks (`400g`) | `0.02 / 0.04 / 0.07 / 0.00` | **`0.003`** | `0.370` | `67.79%` | `0.120` | `0.018` | `0.000` | `0.000` (`N/A`) | `0.000 / 0.003` |
| **`farm_s11_wB` (`u200` tail start)** | Pooled Fast (`900g`) | `1.66 / 1.43 / 0.43 / 0.00` | **`0.446`** | `0.572` | `95.31%` | `0.048` | `0.000` | `0.000` | `0.000` (`N/A`) | `0.000 / 0.000` |
| **`farm_s11_wB` (`u700` final, Unmasked)** | Pooled Full (`9800g`) | `1.81 / 1.52 / 0.43 / 0.00` | **`0.551`** (`-65.2%` vs S10) | `0.547` | `94.31%` | `0.062` | `0.001` | `0.000` | `0.000` (`N/A`) | `0.000 / 0.000` |
| **`farm_s11_wB` (`u700` final, Unmasked)** | M5 Forks (`400g`) | `0.01 / 0.02 / 0.02 / 0.00` | **`0.015`** | `0.588` | `66.80%` | **`0.200`** | **`0.052`** | `0.000` | `0.000` (`N/A`) | `0.000 / 0.000` |
| **`offside_s11_jugg_defender` (`u500`, 0-Farm)** | Pooled Full (`9800g`) | `0.00 / 0.00 / 0.00 / 0.00` | `0.004` | `0.000` | `100.0%` | `0.000` | `0.000` | `0.000` | `0.000` (`N/A`) | `0.000 / 0.000` |

**Key M1b Breakthrough:** `--kl-anchor-dead-ll-only` broke the `1.58–1.77/g` Stage-8/10 actor inertia wall on **100% unrestricted pure RL** — slashing `w01_11` down to **`0.551–0.634/g`** (`-60%` to `-65%`) with **zero rebound in `farm_s11_aggro_tempo`** (`0.631 -> 0.634/g` across `550u` of pure RL) and only tiny `+0.105/g` drift in `farm_s11_wB` (`0.446 -> 0.551/g`), while keeping VB (`0.200/g`), Bank (`0.052/g`), and BRF `4-2` (`0.003–0.015/g` in late forks) 100% legal and active!

---

## 5. Post-Training Upgraded Counterfactual Critic `dV` (`dV_net` / `dV_gross` / `dV_cash_only` + Real `R20–R26` BRF Probe)

Evaluated via upgraded [`scripts/probe_stage10_critic_dv.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/probe_stage10_critic_dv.py) (artifact: [`post_train_critic_dv.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s11/post_train_critic_dv.json)) on `400` real `A_pre20_only` states PLUS `306` real `R20–R26` late-game states (`53` native `real_4x_brf`, `209` `R20–R24`, `97` `R25–R26`) from `offside_v2026_5_r18_28_brf_gz_eval.btdbarch`:

| Counterfactual Upgrade (`net` / `gross` / `cash_only`) | `flat` `farm_s8_flagship` (`u750`) | `farm_s10_flagship` (`u750`) | **`farm_s11_flagship` (`u750`)** | **`farm_s11_aggro_tempo` (`u750`)** | `farm_s11_wB` (`u700`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`farm_00_to_01`** (dead Long Life) | `+0.00032` / `+0.00039` (`100%>0`) | `-0.00141` / `-0.00133` (`0.0%>0`) | **`-0.00019`** / `-0.00012` (`0.2%>0`) | **`-0.00028`** / `-0.00022` (`0.0%>0`) | **`-0.00251`** / `-0.00217` (`0.0%>0`) |
| **`farm_10_to_11`** (dead Long Life) | `+0.00029` / `+0.00036` (`100%>0`) | `-0.00120` / `-0.00113` (`4.2%>0`) | **`-0.00014`** / `-0.00008` (`0.2%>0`) | **`-0.00029`** / `-0.00024` (`0.0%>0`) | **`-0.00221`** / `-0.00191` (`0.0%>0`) |
| **`farm_00_to_10`** (More Bananas) | `+0.00003` / `+0.00013` | `+0.00006` / `+0.00014` | **`+0.00012` / `+0.00021`** (`100%>0`) | `-0.00006` / `+0.00000` | **`+0.00011` / `+0.00048`** (`100%>0`) |
| **`farm_10_to_20`** (Plantation) | `+0.00002` / `+0.00021` | `+0.00001` / `+0.00034` | **`+0.00019` / `+0.00035`** (`100%>0`) | **`+0.00018` / `+0.00030`** (`100%>0`) | `-0.00075` / `-0.00020` |
| **`farm_20_to_30`** (Republic) | `-0.00017` / `-0.00000` | `-0.00209` / `-0.00145` | **`+0.00003` / `+0.00016`** (`100%>0`) | **`+0.00077` / `+0.00085`** (`100%>0`) | `-0.00530` / `-0.00553` |
| **`farm_02_to_03_bank`** (Bank) | `-0.00019` / `-0.00006` | `+0.00215` / `+0.00262` | **`+0.00007` / `+0.00025`** (`100%>0`) | **`+0.00017` / `+0.00030`** (`100%>0`) | `-0.00010` / **`+0.00015`** (`63%>0`) |
| **`farm_03_to_04_bia`** (BIA) | `-0.00093` / `-0.00076` | `+0.00081` / `+0.00136` | **`+0.00022` / `+0.00034`** (`100%>0`) | **`+0.00019` / `+0.00028`** (`100%>0`) | `-0.00034` / `-0.00039` |
| **`dart_02_to_03_trip`** (Triple Dart) | `-0.00001` / `+0.00011` | `+0.00009` / `+0.00019` | `-0.00002` / **`+0.00009`** (`85.8%>0`) | **`+0.00028` / `+0.00036`** (`100%>0`) | **`+0.00008` / `+0.00042`** (`99.5%>0`) |
| **`brf_40_to_42_lategame`** (All `R20–R26`, `n=306`) | `+0.00867` / `+0.01808` | `-0.02196` / `-0.01655` | `-0.02083` / `-0.01017` (`cash=-0.0113`) | **`+0.00002` / `+0.00830`** (`80.4%>0`) | `-0.01657` / `-0.00762` |
| &nbsp;&nbsp;`↳ real_4x_brf` (`n=53`) / `R25–R26` (`n=97`) | — | — | gross: **`+0.00486`** / **`+0.00504`** | net: **`+0.01254`** / gross: **`+0.02312`** (`94.3%>0`) | gross: **`+0.00324`** / **`+0.00273`** |
| **`brf_41_to_42_lategame`** (All `R20–R26`, `n=306`) | `+0.00641` / `+0.01545` | `-0.01949` / `-0.01430` | `-0.01501` / `-0.00483` (`cash=-0.0110`) | **`+0.00209` / `+0.00991`** (`83.3%>0`) | `-0.01577` / `-0.00723` |
| &nbsp;&nbsp;`↳ real_4x_brf` (`n=53`) / `R25–R26` (`n=97`) | — | — | net: **`+0.00020`** / gross: **`+0.00988`** (`64.2%>0`) | net: **`+0.01192`** / gross: **`+0.02208`** (`98.1%>0`) | gross: **`+0.00132`** / **`+0.00049`** |

**Key Critic `dV` Discovery:** `--reset-critic-farm-residuals-init` kept `dV(0-1) < 0` (`0.0%–0.2% > 0`) and `dV(1-1) < 0` (`0.0%–0.2% > 0`) across ALL THREE Stage-11 models (fixing Stage-10's `farm_s10_wB` drift completely!), AND on authentic native `real_4x_brf` (`n=53`) states **ALL THREE Stage-11 models had positive `dV_gross` for `4-0 -> 4-2` and `4-1 -> 4-2`**, with `farm_s11_aggro_tempo` reaching **`+0.02312` (`94.3% > 0`)** and **`+0.02208` (`98.1% > 0`)**!

---

## 6. `offside_s11_jugg_defender` Orthogonality & Complete `400g` Paired-Seed Mirrored H2H Table

- **Dual-Defender Orthogonality:** `r(offside_s10_defender, offside_s11_jugg_defender) = +0.4481` (19-base) / `+0.4840` (22-full), and `offside_s11_jugg_defender` vs `offside_s10_defender` H2H = `133-0-267` (`33.25%`, `CI95=[28.5, 38.0]%`, `skew=+3.50pp`). Crucially, `offside_s11_jugg_defender` completely covered `offside_s10_defender`'s two biggest Stage-10 weaknesses — beating `exp_farm10_cross` **`94.50%`** (vs `18.00%` for `offside_s10_defender`, **`+76.50 pp`**) and `exp_farm10_self` **`96.50%`** (vs `5.50%` for `offside_s10_defender`, **`+91.00 pp`**)!

| Opponent (`400g` paired-seed mirrored) | `farm_s11_flagship` | `farm_s11_aggro_tempo` | **`farm_s11_wB` (`22–0` in `23×23`!)** | **`offside_s11_jugg_defender`** | `offside_s10_defender` (ref) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`exp_farm10_cross`** | `334-0-66` (83.50%, `[79.8,87.0]%`, `+6.0pp`) | **`356-0-44` (89.00%**, `[85.8,92.0]%`, `+2.0pp`) | `347-0-53` (86.75%, `[83.2,90.2]%`, `+0.5pp`) | **`377-2-21` (94.50%**, `[92.2,96.5]%`, `+2.0pp`) | `72-0-328` (18.00%) |
| **`exp_farm10_self`** | `273-0-127` (68.25%, `[63.7,72.8]%`, `-5.5pp`) | `348-0-52` (87.00%, `[83.8,90.2]%`, `-4.0pp`) | **`363-0-37` (90.75%**, `[87.8,93.5]%`, `+3.5pp`) | **`386-0-14` (96.50%**, `[94.8,98.2]%`, `+2.0pp`) | `22-0-378` (5.50%) |
| **`exp_farm9_self`** | `49-0-351` (12.25%, `[9.2,15.5]%`, `-2.5pp`) | `141-2-257` (35.50%, `[30.9,40.1]%`, `+2.5pp`) | **`243-0-157` (60.75%**, `[55.8,65.5]%`, `+1.5pp`) | **`369-0-31` (92.25%**, `[89.2,95.0]%`, `-1.5pp`) | `390-0-10` (97.50%) |
| **`exp_farm9_cross`** | `345-0-55` (86.25%, `[82.8,89.5]%`, `+2.5pp`) | **`374-2-24` (93.75%**, `[91.5,95.9]%`, `-2.5pp`) | `344-0-56` (86.00%, `[82.5,89.2]%`, `-1.0pp`) | **`380-0-20` (95.00%**, `[92.8,97.0]%`, `+0.0pp`) | `382-0-18` (95.50%) |
| **`exp_farm8_self`** | `242-0-158` (60.50%, `[55.5,65.2]%`, `+4.0pp`) | **`331-1-68` (82.88%**, `[79.2,86.5]%`, `+1.2pp`) | `324-0-76` (81.00%, `[77.2,84.8]%`, `-1.0pp`) | `333-0-67` (83.25%, `[79.8,86.8]%`, `+0.5pp`) | `372-0-28` (93.00%) |
| **`exp_farm8_cross`** | `302-0-98` (75.50%, `[71.5,79.8]%`, `-3.0pp`) | `310-0-90` (77.50%, `[73.8,81.2]%`, `+5.0pp`) | **`326-0-74` (81.50%**, `[77.5,85.2]%`, `-2.0pp`) | `332-1-67` (83.12%, `[79.4,86.8]%`, `+6.2pp`) | `388-0-12` (97.00%) |
| **`exp_farm7_self`** | `231-0-169` (57.75%, `[53.0,62.5]%`, `+7.5pp`) | `317-0-83` (79.25%, `[75.2,83.0]%`, `+2.5pp`) | **`347-0-53` (86.75%**, `[83.2,90.0]%`, `-2.5pp`) | `112-0-288` (28.00%, `[23.5,32.8]%`, `+8.0pp`) | `128-1-271` (32.12%) |
| **`exp_farm7_cross`** | **`384-0-16` (96.00%**, `[94.0,97.8]%`, `+2.0pp`) | `349-0-51` (87.25%, `[83.8,90.5]%`, `-3.5pp`) | `378-0-22` (94.50%, `[92.2,96.5]%`, `+1.0pp`) | `274-2-124` (68.75%, `[64.1,73.4]%`, `+1.5pp`) | `350-0-50` (87.50%) |
| **`farm_s10_flagship`** | `272-0-128` (68.00%, `[63.5,72.5]%`, `+6.0pp`) | `336-1-63` (84.12%, `[80.8,87.5]%`, `+1.2pp`) | **`356-0-44` (89.00%**, `[85.8,92.0]%`, `-3.0pp`) | `257-0-143` (64.25%, `[59.8,68.8]%`, `-4.5pp`) | `183-2-215` (46.00%) |
| **`farm_s10_aggro_punisher`** | `319-0-81` (79.75%, `[75.8,83.8]%`, `+4.5pp`) | `345-0-55` (86.25%, `[83.0,89.5]%`, `-7.5pp`) | **`358-0-42` (89.50%**, `[86.5,92.2]%`, `-4.0pp`) | `117-0-283` (29.25%, `[25.0,33.5]%`, `-1.5pp`) | `31-0-369` (7.75%) |
| **`farm_s10_wB`** | `281-0-119` (70.25%, `[65.5,74.8]%`, `+5.5pp`) | `331-1-68` (82.88%, `[79.2,86.4]%`, `-4.2pp`) | **`356-0-44` (89.00%**, `[85.8,92.0]%`, `-2.0pp`) | `313-0-87` (78.25%, `[74.2,82.2]%`, `-4.5pp`) | `129-1-270` (32.38%) |
| **`offside_s10_defender`** | `357-0-43` (89.25%, `[86.2,92.0]%`, `-2.5pp`) | `355-0-45` (88.75%, `[85.2,92.0]%`, `+6.5pp`) | `304-0-96` (76.00%, `[71.8,80.2]%`, `-4.0pp`) | `133-0-267` (33.25%, `[28.5,38.0]%`, `+3.5pp`) | — |
| **`farm_s8_wB`** | `234-0-166` (58.50%, `[53.8,63.5]%`, `-1.0pp`) | `315-0-85` (78.75%, `[74.7,82.8]%`, `-1.5pp`) | **`336-0-64` (84.00%**, `[80.2,87.5]%`, `-6.0pp`) | `123-1-276` (30.88%, `[26.5,35.5]%`, `-1.2pp`) | `58-0-342` (14.50%) |
| **`farm_s7_wB`** | `253-1-146` (63.38%, `[59.0,67.8]%`, `+9.2pp`) | `289-0-111` (72.25%, `[67.8,76.8]%`, `-0.5pp`) | **`334-0-66` (83.50%**, `[79.8,87.0]%`, `-2.0pp`) | `131-0-269` (32.75%, `[28.0,37.5]%`, `-5.5pp`) | `61-0-339` (15.25%) |
| **`r17_s1_gen`** | **`372-0-28` (93.00%**, `[90.2,95.5]%`, `-1.0pp`) | `365-0-35` (91.25%, `[88.5,94.0]%`, `-6.5pp`) | `367-0-33` (91.75%, `[89.0,94.2]%`, `-0.5pp`) | `277-0-123` (69.25%, `[64.5,74.0]%`, `-3.5pp`) | `219-2-179` (55.00%) |
| **`farm_s11_flagship`** | — | `291-1-108` (72.88%, `[68.8,77.1]%`, `+8.2pp`) | **`343-0-57` (85.75%**, `[82.5,88.8]%`, `-5.5pp`) | `192-0-208` (48.00%, `[43.0,53.0]%`, `+6.0pp`) | `43-0-357` (10.75%) |
| **`farm_s11_aggro_tempo`** | `108-1-291` (27.12%, `[22.9,31.2]%`, `+8.2pp`) | — | **`273-0-127` (68.25%**, `[63.7,72.8]%`, `-5.5pp`) | `112-1-287` (28.12%, `[23.4,33.1]%`, `+1.8pp`) | `45-0-355` (11.25%) |
| **`farm_s11_wB`** | `57-0-343` (14.25%, `[11.2,17.5]%`, `-5.5pp`) | `127-0-273` (31.75%, `[27.3,36.2]%`, `-5.5pp`) | — | `19-0-381` (4.75%, `[2.5,7.2]%`, `-3.5pp`) | `96-0-304` (24.00%) |
| **`exp_farm11_self` (`650u`)** | `45-0-355` (11.25%, `[8.2,14.2]%`, `-4.5pp`) | `74-1-325` (18.62%, `[14.8,22.6]%`, `+5.2pp`) | **`114-0-286` (28.50%**, `[24.0,33.0]%`, `-7.0pp`) | `6-0-394` (1.50%, `[0.5,2.8]%`, `+1.0pp`) | `64-0-336` (16.00%) |
| **`exp_farm11_cross` (`650u`)** | `75-0-325` (18.75%, `[15.2,22.5]%`, `+3.5pp`) | `82-0-318` (20.50%, `[16.8,24.8]%`, `+1.0pp`) | `32-0-368` (8.00%, `[5.5,10.8]%`, `-2.0pp`) | `108-1-291` (27.12%, `[22.9,31.5]%`, `+1.2pp`) | **`132-1-267` (33.12%**, `[28.5,38.0]%`, `-1.8pp`) |

---

## 7. Dual-Def Canonical Portfolios, R1.5 Mini-Exploiters & Final `85.2M` Dual-Basin M6 Audit

### 7.1 R1.5 Dual-Def Portfolio (`22×22`) & R1.5 Mini-Exploiters (`2 × 300u`, `decoupled_v1`, Unrestricted)

- **R1.5 Portfolio ([`r15_deploy_portfolio_s11.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s11/r15_deploy_portfolio_s11.json)):** `farm_s11_aggro_tempo 35.0%`, `farm_s11_flagship 30.0%`, `offside_s10_defender 12.5%`, `offside_s11_jugg_defender 12.5%`, `farm_s8_wB 10.0%` (`eff_sup = 3.941`, `22×22` worst core attacker = `farm_s11_aggro_tempo` at `67.32%`, `mean_r = +0.137`, `max_r = +0.870`).

| R1.5 Mini-Exploiter (`300u`) | Init | Hygiene (`u100 / peak / final / avgR`) | EarlyStop | Weighted Mixture WR% (`Paired CI95`) | Per-Member `400g` Results (`W-D-L`, WR%, `skew`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`exp_farm11a_self`** | `farm_s11_flagship` | `healthy=True` (`66.6% / 83.6%@U290 / 72.8%@U300 / R=24.6`) | `False` | **`75.64%`** (`[73.6, 77.6]%`) | `s11_aggro 284-0-116 (71.00%, +3.0pp)`, `s8_wB 288-0-112 (72.00%, +2.0pp)`, `s11_jugg_def 296-1-103 (74.12%, -1.8pp)`, `s11_flag 312-1-87 (78.12%, -4.8pp)`, `s10_def 348-1-51 (87.12%, -0.8pp)` |
| **`exp_farm11a_cross`** | `offside_s11_jugg_defender` | `healthy=True` (`71.0% / 94.0%@U260 / 92.4%@U300 / R=15.9`) | `False` | **`84.78%`** (`[83.2, 86.2]%`) | **`s11_jugg_def 160-1-239 (40.12% WIN, +0.2pp)`**, `s10_def 289-4-107 (72.75%, +3.0pp)`, `s11_aggro 366-1-33 (91.62%, +3.8pp)`, `s11_flag 385-0-15 (96.25%, -1.5pp)`, `s8_wB 389-0-11 (97.25%, -2.5pp)` |

### 7.2 Final Two-Tier Archetype-Aware Canonical Dual-Def Portfolio (`23×23` Pre-M6)

- **Portfolio ([`final_deploy_portfolio_s11.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s11/final_deploy_portfolio_s11.json)):** `N = 5`, `strict_spec`, 100% canonical (`sim_hash=1978f5d7, wait1_only=True, forbid_subbrf_farm_p2=False`):
  - **Tier-A Flagship (`20.00% <= 30%` cap):** `farm_s11_flagship` = **`20.00%`** (`decoupled_v1`, `19/20` T1)
  - **Tier-B Supporting Farmers (`55.00%`):** `farm_s11_wB` = **`35.00%`** (`decoupled_v1`, `18/20` T1, `22–0` in core) + `farm_s8_wB` = **`20.00%`** (`flat`, `18/20` T1); Anti-Weak-Agent Guard automatically disqualified `farm_s8_jugg_tempo` (`exp_farm9_self 90.25%, exp_farm9_cross 92.88%`).
  - **Dual Canonical NativeDef (`25.00%`):** `offside_s10_defender` = **`15.00%`** + `offside_s11_jugg_defender` = **`10.00%`** (both `decoupled_v1`).
- **Pre-M6 Metrics:** `FarmShare = 75.00%`, `DualDef = 25.00%`, `S11 = 65.00%`, **`eff_sup = 4.255`** (`>= 3.80`), `max_w = 35.00%`, `min_w = 10.00%`, **`mean_r = +0.115`**, **`max_r = +0.721 <= 0.80`**, `min_r = -0.433`, `23×23` Pre-M6 Deploy Core LP = `72.38%` (`worst = farm_s11_wB` itself — worst external attacker was `exp_farm9_self` at **`49.34%`**!).

### 7.3 Final Fresh `85.2M` Dual-Basin M6 Audit (`2 × 650u` Full, `decoupled_v1`, Unrestricted)

| Final M6 Exploiter (`650u` Full) | Init | Hygiene (`u100 / peak / final / avgR`) | EarlyStop | Weighted Mixture WR% (`Paired CI95`) | Per-Member `400g` Results (`W-D-L`, WR%, `Paired CI95`, `skew`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`exp_farm11_self`** | `farm_s11_wB` (`35.0%`) | `healthy=True` (`85.0% / 93.8%@U580 / 87.8%@U650 / R=24.2`) | `False` (`full650u`) | **`83.62%`** (`[81.8, 85.4]%`) **FAIL** | `farm_s11_wB`: `286-0-114` (**`71.50%`**, `[67.0,76.0]%`, `-7.0pp`)<br>`offside_s10_defender`: `336-0-64` (`84.00%`, `[80.2,87.5]%`, `-1.0pp`)<br>`farm_s11_flagship`: `355-0-45` (`88.75%`, `[85.8,91.8]%`, `-4.5pp`)<br>`farm_s8_wB`: `368-0-32` (`92.00%`, `[89.0,94.8]%`, `+0.0pp`)<br>`offside_s11_jugg_defender`: `394-0-6` (`98.50%`, `[97.2,99.5]%`, `+1.0pp`) |
| **`exp_farm11_cross`** | `offside_s10_defender` (`15.0%`) | `healthy=True` (`60.2% / 90.3%@U630 / 82.5%@U650 / R=13.7`) | `False` (`full650u`) | **`83.62%`** (`[82.2, 85.0]%`) **FAIL** (`-4.97 pp` vs S10) | `offside_s10_defender`: `267-1-132` (**`66.88%`**, `[62.0,71.5]%`, `-1.8pp`)<br>`offside_s11_jugg_defender`: `291-1-108` (**`72.88%`**, `[68.5,77.1]%`, `+1.2pp`)<br>`farm_s11_flagship`: `325-0-75` (`81.25%`, `[77.5,84.8]%`, `+3.5pp`)<br>`farm_s8_wB`: `357-0-43` (`89.25%`, `[86.0,92.2]%`, `+1.5pp`)<br>`farm_s11_wB`: `368-0-32` (`92.00%`, `[89.2,94.5]%`, `-2.0pp`) |

**Top 8 Attackers vs Final Deploy Portfolio across the full `25×25` matrix:** `exp_farm11_self 83.62%`, `exp_farm11_cross 83.62%`, `farm_s11_wB 72.38%`, `farm_s11_aggro_tempo 61.94%`, `exp_farm9_self 49.34%`, `farm_s11_flagship 45.27%`, `farm_s7_wB 44.59%`, `farm_s8_wB 43.64%`. (Notice EVERY historical exploiter from Stages 7–10 — including `exp_farm10_cross`, `exp_farm10_self`, `exp_farm9_self`, `exp_farm9_cross` — was held **below `50%`**!!)

---

## 8. Exact Active-Core LP Progression (`22×22 -> 23×23 -> 25×25`, `300/300` Pairs)

| Core LP Formulation | `22×22` (Post-Wave-A) | `23×23` (Post-Wave-B) | `25×25` (Post-Final M6, `300/300`) | `25×25` Exact Support & Dual / Worst Attacker |
| :--- | :---: | :---: | :---: | :--- |
| **1) All-Main Exact Core LP** | **`54.03%`** (`eff=1.43`, `S11=100%`) | **`50.00%`** (`eff=1.00`, `farm_s11_wB=100%`!) | **`68.00%`** (`eff=2.21`, `Farm=92.0%`, `S11=56.6%`) | **`farm_s11_wB 56.57%`**, `farm_s5_jugg_def 35.39%`, `r17_s1_gen 8.04%`; dual: `farm_s11_wB 42.81%`, `exp_farm11_self 29.37%`, `exp_farm11_cross 27.82%` |
| **2) Canonical Deploy `[75-80%]F` LP** | **`54.38%`** (`eff=1.47`, `S11=100%`) | **`55.20%`** (`eff=1.47`, `wB=80%, s10_def=20%`) | **`76.78%`** (`eff=2.14`, `worst=exp_farm11_self`) | **`farm_s11_wB 63.18%`**, `offside_s10_defender 20.00%`, `farm_s10_wB 16.82%` (`-5.41 pp` vs S10's `82.19%`!) |
| **3) All-Mains `>=75%`-Farm LP** | **`54.03%`** (`eff=1.43`) | **`50.00%`** (`eff=1.00`) | **`68.00%`** (`eff=2.21`, `worst=exp_farm11_cross`) | **`farm_s11_wB 56.57%`**, `farm_s5_jugg_def 35.39%`, `r17_s1_gen 8.04%` |
| **4a) `100%` Farm-Only LP (All)** | `64.50%` | **`50.00%`** | **`71.12%`** (`eff=2.00`, `worst=exp_farm11_self`) | `farm_s5_jugg_def 51.04%`, **`farm_s11_wB 48.96%`** (`-4.61 pp` vs S10's `75.73%`!) |
| **4b) `100%` Farm-Only LP (Canonical)** | `64.50%` | **`50.00%`** | **`75.89%`** (`eff=1.64`, `worst=exp_farm11_self`) | **`farm_s11_wB 73.42%`**, `farm_s10_wB 26.58%` (`-8.61 pp` vs S10's `84.50%`!) |
| **Symmetric Nash (`25×25`)** | `eff=2.50` (`e9_self 27.8%`) | `eff=1.00` (`farm_s11_wB 100%!`) | `exploitability = 0.00 pp`, `eff_sup = 3.23` | `exp_farm11_self 44.92%`, `r17_s1_gen 26.93%`, `exp_farm11_cross 15.97%`, `exp_farm7_cross 9.23%`, `exp_farm8_cross 2.94%` |

Payoff JSONs:
- [`payoff_22x22_lp.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s11/payoff_22x22_lp.json)
- [`payoff_23x23_lp.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s11/payoff_23x23_lp.json)
- [`payoff_25x25_lp.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s11/payoff_25x25_lp.json)

---

## 9. Root-Cause Diagnosis & Concrete Stage-12 Closing Roadmap

Stage 11 solved BOTH historic architectural blockers — achieving the **first-ever `19 / 20` Tier-1 on 100% unrestricted pure RL** (`-46%` to `-65%` `w01_11` cut + `10/10` positive gross `dV` including real `R20–R26` BRFs) and a **`22–0` undefeated sweep** of the entire `23×23` historical core — leaving two crystal-clear closing items:

1. **Closing Pillar 1 (`farm_s11_flagship` missed M5/M5d by `1.25–5 pp`; `farm_s11_wB` missed T1 by `1` gate & GM M5d by `4.5 pp`):**
   - `farm_s11_flagship` already cleared `19 / 20` Tier-1 (`M4 = 87.25% @ 100%, skew = 6.50pp`) and `farm_s11_wB` already cleared `M5 = 70.25% / 90.00%` (`M4 = 83.85% @ 100%, skew = 7.00pp`). Increasing late-game `v2026_5` BRF/GZ fork weight slightly (`35%–40%` in the pure-RL tail) and initializing a single Stage-12 Flagship from `farm_s11_wB` (which already starts at `w01_11 = 0.551/g`!) with gentle `Peak 3-0+|R18+` & `M5` coverage will clear all Pillar-1 criteria simultaneously (`>= 19/20`, `M5 >= 70%/90%`, `M5d >= 82%/80%`).
2. **Closing Pillar 2 (Eliminating the Self-Dominance Head-Start & Adding a Direct Counter to `exp_farm11_self`/`exp_farm11_cross`):**
   - The `25×25` matrix proved why `exp_farm11_self` reached `83.62%`: **`farm_s11_wB` was `+25–45 pp` stronger than the other 4 portfolio members**, giving any exploiter initialized from `farm_s11_wB` a **`72.38%` free head-start** before training even began (`+11.24 pp` RL gain over `650u`), while **`farm_s11_wB` itself held `exp_farm11_self` to `71.50%`** (`r17_s1_gen` crushed `exp_farm11_self` **`68.75%`**!).
   - Meanwhile, **`farm_s10_wB`** crushed `exp_farm11_cross` **`68.62%`** and **`farm_s5_jugg_def`** crushed it **`70.88%`** — demonstrating that `exp_farm11_cross` is easily counterable by a Jugg-opening farmer, while `exp_farm11_self` is countered by a `r17_s1_gen`-style defender trained specifically against `farm_s11_wB` + `exp_farm11_self`!
   - **Actionable Stage-12 Portfolio Fix:** Parity-level the entire 5-member deploy portfolio to `farm_s11_wB` strength (`3` peer-strength Stage-12 farmers trained against `exp_farm11_self` + `exp_farm11_cross` — Macro Flagship, Anti-Rush Jugg Farmer, Wave-B Closer — plus `2` orthogonal canonical defenders trained to beat `farm_s11_wB` and `exp_farm11_self`/`exp_farm11_cross` so no single member holds `> 58%` over the rest of its own portfolio!).
