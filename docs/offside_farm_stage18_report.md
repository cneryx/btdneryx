# Offside-Only Farm Stage 18 — Unrestricted Pure-RL GOLD Unconditional Graduation Campaign Report

**Date (UTC):** 2026-12-30  
**Orchestrator:** [`scripts/run_offside_farm_stage18.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_offside_farm_stage18.py)  
**Canonical Environment:** 100% Offside-Only (`data/maps/offside.toml`, `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`, `--search-every 0`, `--wait1-only`, `--disable-reserve`, `sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`)  
**Policy Regime:** **100% Unrestricted Pure RL** (`forbid_subbrf_farm_p2 = False` on **96/96** Stage-18 checkpoints & all **14** lossless core agents + **17/17** dedicated Flagship parity league checkpoints; `0/16` individual training & eval logs contain any sub-BRF mask)  
**Architecture & Key Innovations:** Stage-11.0 Bit-Exact `decoupled_v1` Tower Encoder + Cash-Gated Conv-Steer (`--kl-anchor-conv-steer-cash-gate`, verified `conv_cash_gate=1`) + Dedicated 17-Agent Parity-Matched Flagship League (`league_flagship_s18`, `--league-frac 0.50`, `init & anchor = farm_s13_flagship/ckpt_u750.pt`, preserved `9/10` critic, 2-endpoint lexicographic retention) + Truly Orthogonal Lineage-B2 `farm_s18_counter` (`init & anchor = farm_s16_flagship/ckpt_u750.pt`, zero `s16_wB` ancestry, `kl_max_round=10`, preserved `8/10` critic) + Patched Rush Partner `offside_s18_rush_defender` (`init & anchor = offside_s16_rush_defender.pt`, `400u` pure-RL tail, keeping `offside_s14_jugg_defender` frozen) + Zero-Blind-Spot **`20×18` Rectangular R1.5-in-PreM6 Attacker-Row Matrix** + **Unified Stage-18 Anti-Clone Selector v3** (Mandatory `LINEAGE_CONFLICT_GROUPS` Anti-Clone Guard + `r_ff <= 0.85/0.88` + Permanent Defender Pool Hygiene & Non-Free-Rider Cross-Archetype `1 Jugg + 1 Rush` Merit vs `KEY_4_EXPLOITERS_S18` + Tightened `tau_self=0.58/0.60/0.62`, `tau_cross=0.45/0.48/0.50` + Pass 2 Dominant-Champion Box + Adversarial Honest `self_init`) + isolated `--h2h-worker-json` (`<= 12` pairs/worker + fresh eager fallback) + shared deterministic `M5d` seeds (`145500` DfaRef / `145600` Grandmaster)  
**Total Campaign Wall-Clock:** `3h 31m 46s` (`12,706.2s`; `23.27 GB` free on `C:`)

---

## 1. Executive Summary & Honest Graduation Verdict

| Graduation Pillar / Gate | Threshold | Stage-18 Actual | Status |
| :--- | :--- | :--- | :---: |
| **Pillar 1 — Unrestricted Pure-RL Farming Main** | `>= 1` S18 main (`>= 500u` pure-RL tail) clearing `>= 19/20` Tier-1, `M4 >= 68% @ >= 98%` & `max\|skew\| <= 8.0pp`, `M5 >= 68%/88%`, `M5d >= 80%/78%`, `drift >= -15%` | Best: **`farm_s18_flagship`** (`ckpt_u700.pt` promoted via pre-registered 2-endpoint retention, `500u` pure-RL tail): **`18/20`** Tier-1, `UpgFarmP1 = 4.237`, `Max20+ = 1.389` (**`+18.82%` positive tail drift!**), `Peak 3-0+ \| R18+ = 0.625`, `M4 = 89.40% @ 100.0%` (`MaxSkew = 7.50pp`, `MeanSkew = 3.00pp`), `M5 = 76.25%/88.75%`, **`M5d = 84.00%/81.50%`**; missed `19/20` ONLY on `Max20+` (`1.389 < 1.80`) & `Peak 3-0+ \| R18+` (`0.625 < 0.80`). **`farm_s18_counter`** (`u750`, Lineage-B2): `17/20` (`Tier2 = 14/20`), **`M4 = 95.80% @ 100.0%`** (`MaxSkew = 3.75pp`, `MeanSkew = 1.30pp`), **`10Bot = 99.85%`** (`Worst = 99.50% NFI`, new record!), **`M3a = 95.71%`** (new record!), **`Peak 3-0+ \| R18+ = 0.654`** (new unrestricted pure-RL record!), `UpgFarmP1 = 4.301`, `M5 = 74.00%/91.50%`, `M5d = 80.50%/82.50%`, `drift = -1.59%` (missed `ConvRatio` by `0.022`: `0.678 < 0.70`). **`farm_s18_wB`** (`u650`): `17/20`, `M4 = 96.04% @ 99.88%` (`MaxSkew = 6.00pp`), `M5 = 82.88%/92.50%`, `M5d = 79.00%/74.00%`, `drift = -13.08%`. | **FAIL (1 gate short)** |
| **Pillar 2 — Final `85.2M` (`2 × 650u` FULL) Dual-Basin M6** | Both `exp_farm18_self` & `exp_farm18_cross` complete full `650u` (`early_stopped=False, healthy=True`), `max <= 68%` (Gold) / `<= 75%` (Prod) / `<= 80% + LPs` (Cond) | Both completed full `650u` (`healthy=True, early_stopped=False`): **`exp_farm18_self = 94.35%`** (`CI95 [93.20, 95.43]%`, adversarial honest init from `farm_s18_wB [45%]`, `EV_0 = 66.74%`, RL gain `+27.61 pp`) and **`exp_farm18_cross = 89.79%`** (`CI95 [88.26, 91.28]%`, init from `offside_s14_jugg_defender [15%]`, `EV_0 = 18.24%`, RL gain `+71.55 pp`). *(Contrast R1.5 `17×17` balanced peer portfolio: `exp_farm18a_self = 62.66%`, `exp_farm18a_cross = 53.27%` — BOTH sub-68% GOLD!)* | **FAIL** |
| **Post-M6 `20×20` Exact Core LPs** | All-Main `<= 55.0%`, Deploy `<= 60.0%` (Cond) | **All-Main `20×20` = `74.22%`** (`98.86% farm_s17_counter + 1.14% offside_s14_jugg_defender`, worst=`exp_farm17_self`/`exp_farm18_self`), **Canonical Deploy `[75-80%]F` = `76.76%`** (`80.0% s17_counter + 17.28% s17_jugg + 2.72% s14_jugg`), **`100% Farm-Only (Canonical)` = `74.22%`**, **Symmetric Nash = `70.59% e18_cross + 22.22% s16_wB + 7.19% e18_self` (`0.00 pp` expl)**. *(Pre-M6 `18×18` All-Main LP was `50.00%` solo `farm_s18_wB`!)* | **FAIL** |
| **Final Verdict** | Both Pillar 1 AND Pillar 2 PASS | **`NOT_GRADUATED`** | **NOT_GRADUATED** |
| **Deploy Bundle Export** | Emit ONLY if Pillar 1 & Pillar 2 BOTH PASS | `logs/offside_farm_s18/deploy_bundle_offside_farm.json` **strictly withheld (NOT emitted)** | **VERIFIED** |

### Headline Breakthroughs & Exact Mechanistic Diagnosis

1. **Wave-A Engineered Three Major Component Breakthroughs:**
   - **Parity-Matched `farm_s18_flagship` (`u700` promoted) Delivered Positive Tail Expansion (`+18.82%` `Max20+` Drift) & `UpgFarmP1 = 4.237`:** Dedicated 17-agent parity league (`league_flagship_s18`) + `--league-frac 0.50` raised `farm_s18_flagship` from `u200: Max20+ = 1.169, UpgFarmP1 = 3.246, Peak30|R18+ = 0.738` to `u700: Max20+ = 1.389 (+18.82%), UpgFarmP1 = 4.237 (+0.892 vs S17 flagship!), 18/20 Tier-1, M4 = 89.40% @ 100.0% (MaxSkew = 7.50pp), M5 = 76.25%/88.75%, M5d = 84.00%/81.50%`. Pre-registered 2-endpoint retention deterministically caught late-tail M3b/skew drift at `u750` (`16/20`) and promoted `ckpt_u700.pt` (`500u` pure-RL tail, `18/20`).
   - **Truly Orthogonal Lineage-B2 `farm_s18_counter` (Zero `s16_wB` Ancestry) Shattered Combat Records & Held `exp_farm17_self`:** Initialized from `farm_s16_flagship/ckpt_u750.pt`, `farm_s18_counter` hit **`M4 = 95.80% @ 100.0%`** (`MaxSkew = 3.75pp, MeanSkew = 1.30pp`), **`10Bot = 99.85%` (`Worst = 99.50% NFI`)**, **`DfaRef = 100.0% (400-0-0)`**, **`M3a = 95.71%`**, **`Peak 3-0+ | R18+ = 0.654`** (new unrestricted high!), **`UpgFarmP1 = 4.301`**, beat `exp_farm17_self` **`61.25%`** (`245-0-155`), `exp_farm17_cross` **`83.50%`** (`334-0-66`), and `farm_s17_wB` **`50.75%`** (`203-0-197`, `r_full = +0.6588`).
   - **`offside_s18_rush_defender` Delivered Clean Cross-Archetype Merit (`+33.0 pp` vs `exp_farm17_self`!):** Crushed `exp_farm17_self` **`75.12%`** (`300-1-99`, vs `42.12%` for `s16_rush`), `exp_farm17_cross` **`91.62%`** (`366-1-33`), `exp_farm16_cross` **`95.25%`** (`381-0-19`), `offside_s16_rush_defender` **`80.00%`** (`314-12-74`), and `offside_s14_jugg_defender` **`98.00%`** (`392-0-8`), scoring `9/10` Critic `dV` signs and unlocking the non-free-rider cross-archetype pair **`offside_s18_rush_defender + offside_s14_jugg_defender`** (`r_full = +0.280`, margins `+57.5 / +29.8 pp`, joint coverage `75.12% / 91.62% / 72.25% / 95.25%`).
2. **Exact Mechanistic Root Cause of the R1.5 (`62.66% / 53.27%`) vs Final M6 (`94.35% / 89.79%`) Inversion:**
   - **At R1.5 (`17×17`, BEFORE `farm_s18_wB`):** Anti-Clone Selector v3 built a balanced peer portfolio (`farm_s18_counter 33.66% + farm_s17_wB 30.00% + farm_s17_flagship 16.34% + offside_s14_jugg 10.00% + offside_s18_rush 10.00%`, `eff_sup = 4.000`, `self_dom = 60.21%`). Against this Lineage-A + Lineage-B2 peer mix, BOTH `300u` R1.5 exploiters stayed sub-68%: **`exp_farm18a_self = 62.66%`** and **`exp_farm18a_cross = 53.27%`**!
   - **At Wave-B & Final M6 (`20×18`):** `farm_s18_wB` (Smart-Init from Lineage-A `farm_s17_wB`, trained on a narrow **8-agent league** with `50%` weight on `e18a_s/c`) swept all `19` pre-M6 opponents (`min_wr = 58.88%`, `mean_wr = 79.49%`, `solo_LP = 50.00%`), triggering **Pass 2 Dominant-Champion Box** (`max_w = 45.00%`, `EV_0 = 66.74%`). Simultaneously, registering `farm_s18_wB` in Lineage A barred co-selecting `farm_s17_wB`, `farm_s17_counter`, or `farm_s16_wB`, while `r15cap <= 59.66%` excluded `farm_s18_counter` (beaten `68.62%` by `e18a_self`). Selector v3 was therefore forced to pair **`45.00%` overfitted `farm_s18_wB`** with **two weak legacy passive flagships (`farm_s16_flagship 20.00% + farm_s14_flagship 10.00%`)** + `15% s14_jugg` + `10% s18_rush`.
   - **Resulting Glass-Cannon Collapse Under Full `650u` M6:** Concentrating `45%` weight on a narrow-league overfit champion (`s18_wB`) surrounded by weak legacy flagships gave `exp_farm18_self` a high `EV_0 = 66.74%` launchpad and allowed BOTH `exp_farm18_self` (`94.35%`) and `exp_farm18_cross` (`89.79%`) to exploit `s18_wB`'s narrow-league blind spots (`3.75%` / `7.75%` survival for `s18_wB`) while sweeping the weak legacy flagships (`86.25%–94.00%`). Tellingly, **excluded** `farm_s16_wB` **beat** `exp_farm18_cross` `52.75%` (`211-0-189`), **excluded** `farm_s17_counter` scored `26.00% / 30.12%` (and immediately took `98.86%` of the post-M6 `20×20` Core LP at `74.22%`), and **excluded** `offside_s17_jugg_defender` held `44.62%` vs `exp_farm18_cross`.
3. **Why Pillar 1 Remains 1 Gate Short at `18/20`:**
   - Both `farm_s18_flagship_u700` (`18/20`, `UpgFarmP1 = 4.237`, `Max20+ = 1.389`, `Peak30|R18+ = 0.625`, `M5d = 84.0%/81.5%`) and `farm_s18_counter` (`17/20`, `Peak30|R18+ = 0.654`, `UpgFarmP1 = 4.301`, `M4 = 95.80%`) pushed `UpgFarmP1` far past `3.50` (`> 4.23`) and raised `Max20+` (`1.389`) and `Peak30|R18+` (`0.654`), yet under pure RL (`shaping = 0.0`) on Offside, decisive wins against bots and V4/V5 opponents close before building a 2nd Plantation (`>= 1.80`) or `>= 0.80` pooled `Peak 3-0+ | R18+` is optimal (`farm_s18_flagship_u700` hit `Peak30 = 0.805` and `farm_s18_counter` hit `Peak30 = 0.835` in `M5d` late-game DfaRef forks!).

---

## 2. Invariant Verification, Lossless Core & Infrastructure Audit

- **Lossless 14-Agent Unrestricted Core ([`active_lp_core_s18.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s17/active_lp_core_s18.json)):** Imported into `checkpoints_offside_farm_s18/league_core_14/` with `91/91` pre-cached 400g pairs (`0` missing, `0.000000 pp` LP/Nash delta across all 9 minimax LPs + Symmetric Nash, `14/14` verified `forbid_subbrf_farm_p2 = False`, `offside_s12_rush_defender` & `offside_s15_rush_defender` permanently retired, `0` masked Stage-9 agents).
- **Dedicated 17-Agent Parity-Matched Flagship League (`checkpoints_offside_farm_s18/league_flagship_s18/`):** `14` core agents + `3` parity anchors (`farm_s13_flagship/ckpt_u750.pt`, `exp_farm15_self/latest.pt`, `exp_farm15_cross/latest.pt`), **`17/17`** verified `forbid_subbrf_farm_p2 = False` and canonical `sim_hash`.
- **100% Unrestricted Pure-RL & Canonical Hash Audit:**
  - **`96 / 96`** `.pt` checkpoints under `checkpoints_offside_farm_s18/` verified `forbid_subbrf_farm_p2 == False` AND canonical `sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`.
  - **`16 / 16`** individual training & evaluation logs verified completely absent of `[forbid_subbrf_farm_p2] split=(p0=True`.
  - All Stage-18 trained checkpoints verified `wait1_only = True`, `map_summary_dim = 48`, `tower_encoder_mode = decoupled_v1`, critic preserved (NO `--reset-critic-farm-residuals-init`), and `conv_cash_gate=1` verified on all 3 Farming mains.
  - `logs/offside_farm_s18/deploy_bundle_offside_farm.json` verified **absent** (`BUNDLE_EXISTS: False`) per Strict Graduation Gate.
- **Built-In Reliability & Shared-Seed Determinism:**
  - Isolated `--h2h-worker-json` subprocess chunking (`<= 12` pairs/worker) automatically recovered a single Windows WDDM CUDA-Graph hiccup in Step 18.4 (`wave_a_17x17` chunk 3 -> fresh eager worker for remaining 5 pairs); R1.5 (`12` pairs), Wave-B (`17` pairs), Zero-Blind-Spot `r15_att_rows_20x18` (`24` pairs), and Final M6 (`37` pairs) ran 100% on CUDA Graphs with `0` errors.
  - Pre-registered 2-Endpoint Lexicographic Retention on `farm_s18_flagship` retained `ckpt_u200.pt`, `ckpt_u700.pt`, `ckpt_u750.pt`, and `latest.pt`; evaluated `ckpt_u700.pt` after `u750` hit `16/20` and promoted `ckpt_u700.pt` (`rank_700 = (0, 18, 1, 1, 1, 0.625) > rank_750 = (0, 16, 1, 1, 0, 0.578)`).
  - Shared deterministic `M5d` seeds (`145500` DfaRef `200g`, `145600` Grandmaster `200g`) enforced identically across every Stage-18 agent.

---

## 3. Full 20-Gate Frozen Tier-1 & Shared-Seed M5d Audit Table

All official `--tier full` evaluations ran via CUDA-Graph `--batch-size 200` on `data/maps/offside.toml`; `--tier fast` ran ONLY at `u200`/`u150` pure-RL tail starts (`0` duplicate final evals). All `M5d` rows use identical shared seeds (`145500` DfaRef, `145600` Grandmaster).

| Metric / Frozen Tier-1 Gate | Tier-1 Threshold | `farm_s17_wB` (S17 Ref) | **`farm_s18_flagship`** (`u700` active) | `farm_s18_flagship` (`u750` ep) | **`farm_s18_counter`** (`u750`) | **`farm_s18_wB`** (`u650`) | `offside_s18_rush_defender` (`u500`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pure-RL Tail (`KLA=0, beta=0, eps=0`)** | `>= 500u` | `500u` | **`500u`** (`u201..700`) | `550u` (`u201..750`) | **`550u`** (`u201..750`) | **`500u`** (`u151..650`) | **`400u`** (`u101..500`) |
| **Frozen Tier-1 Passed** | `>= 19 / 20` | `17 / 20` | **`18 / 20`** | `16 / 20` | `17 / 20` | `17 / 20` | `9 / 20` (0-farm def) |
| **Frozen Tier-2 Stretch Passed** | — | `15 / 20` | `12 / 20` | `11 / 20` | **`14 / 20`** | `13 / 20` | `7 / 20` |
| 1. M1 EarlyFarm% (`<= R5`) | `>= 75.0%` | `100.00%` | **`99.58%`** | `99.69%` | **`99.95%`** | **`99.91%`** | `0.00%` |
| 2. M1 Farm% | `>= 85.0%` | `100.00%` | **`100.00%`** | `100.00%` | **`100.00%`** | **`100.00%`** | `0.96%` |
| 3. M1 Max 2-0+ Plantations/g | `>= 1.80` | `1.142` | **`1.389`** *(FAIL)* | **`1.443`** *(FAIL)* | `1.361` *(FAIL)* | `1.103` *(FAIL)* | `0.000` |
| — *Tail Start -> Final Max20+ Drift* | `>= -15.0%` | `-5.70%` | **`+18.82%`** (`1.169->1.389`) | **`+23.44%`** (`1.169->1.443`) | **`-1.59%`** (`1.383->1.361`) | `-13.08%` (`1.269->1.103`) | N/A |
| 4. M1 ConvRatio (anti-dummy) | `>= 0.70` | `0.759` | **`0.733`** | **`0.721`** | `0.678` *(FAIL)* | **`0.780`** | `0.000` |
| 5. M1 UpgFarmP1/g | `>= 3.50` | `3.427` | **`4.237`** *(PASS!)* | **`4.430`** *(PASS!)* | **`4.301`** *(PASS!)* | `3.245` *(FAIL)* | `0.000` |
| 6. M1 Mean 1st 2-0 Round (R8+) | `<= 8.50R` | `6.76R` | **`8.17R`** | **`8.02R`** | **`7.88R`** | **`7.58R`** | N/A |
| 7. M1 Peak 3-0+ Republics/g \| R18+ | `>= 0.80` | `0.527` | `0.625` *(FAIL)* | `0.578` *(FAIL)* | **`0.654`** *(FAIL)* | `0.483` *(FAIL)* | `0.000` |
| — *DfaRef `Peak 3-0+ \| R18+` (`DfaP30`)* | *(diag)* | `1.164` | `0.362` (`u200: 0.596`) | `0.365` | `0.422` (`u200: 0.210`) | **`0.750`** (`u150: 0.780`) | `0.000` |
| 8. M2 DfaRef (`mode=26`, 400g) | `>= 75.0%` | `99.00%` | **`99.50%`** (`398-0-2`) | `99.75%` (`399-0-1`) | **`100.00%`** (`400-0-0`) | **`98.00%`** (`392-0-8`) | `98.75%` (`395-0-5`) |
| 9. M2 R13Punisher (`mode=32`, 400g) | `>= 75.0%` | `98.75%` | **`98.50%`** (`394-0-6`) | `99.00%` (`396-0-4`) | **`99.25%`** (`397-0-3`) | **`98.75%`** (`395-0-5`) | `97.88%` (`391-1-8`) |
| 10. M2 10-Bot Gauntlet Macro WR% | `>= 85.0%` | `99.50%` | `99.50%` | `99.65%` | **`99.85%`** | `99.50%` | `99.25%` |
| 11. M2 10-Bot Worst Bot WR% | `>= 70.0%` | `97.00%` (GM) | `98.50%` (GM) | `99.00%` (Greedy) | **`99.50%`** (NFI) | `97.50%` (TFW) | `97.50%` (Greedy) |
| 12. M3a True V4 Farmers Mean WR% | `>= 65.0%` | `80.46%` | `84.58%` | `76.75%` | **`95.71%`** | `73.17%` | `83.67%` |
| 13. M3b 0-Farm V4 Rushers Mean WR% | `>= 60.0%` | `90.84%` | **`64.78%`** | `53.75%` *(FAIL)* | **`81.22%`** | **`89.31%`** | `83.94%` |
| 14. M4 10-V5 Gauntlet Mean WR% | `>= 50%` (P1 `>= 68%`) | `96.65%` | `89.40%` | `87.05%` | **`95.80%`** | **`96.04%`** | `37.68%` |
| 15. M4 WR% \| Farmed (`Max20+ >= 1`) | `>= 50.0%` | `96.65%` | `89.40%` | `87.05%` | **`95.80%`** | **`96.03%`** | N/A |
| 16. M4 Farmed Rate (`Max20+ >= 1`) | `>= 65%` (P1 `>= 98%`) | `99.95%` | **`100.00%`** | **`100.00%`** | **`100.00%`** | **`99.88%`** | `0.00%` |
| 17. M4 Max / Mean \|`seat_skew_pp`\| | Max `<= 8.0pp` | `3.25 / 1.15 pp` | **`7.50 / 3.00 pp`** | `9.50 / 3.15 pp` *(FAIL)* | **`3.75 / 1.30 pp`** | **`6.00 / 1.68 pp`** | `12.00 / 3.55 pp` |
| 18. M5 `v5_randlock_anchor` (400g) | `>= 55%` (P1 `>= 68%`) | `78.50%` | **`76.25%`** (`305-0-95`, CI `[71.8,80.8]%`, skew `+1.50pp`) | `73.25%` (`293-0-107`, CI `[68.8,77.5]%`, skew `-1.50pp`) | **`74.00%`** (`296-0-104`, CI `[69.3,78.8]%`, skew `+2.00pp`) | **`82.88%`** (`331-1-68`, CI `[79.5,86.3]%`, skew `-6.25pp`) | `56.50%` (`225-2-173`, CI `[51.4,61.6]%`, skew `+0.00pp`) |
| 19. M5 `c3_t256_fork25` (400g) | `>= 75%` (P1 `>= 88%`) | `92.50%` | **`88.75%`** (`355-0-45`, CI `[85.0,92.3]%`, skew `+0.50pp`) | `90.25%` (`361-0-39`, CI `[86.8,93.5]%`, skew `+1.50pp`) | **`91.50%`** (`366-0-34`, CI `[88.5,94.3]%`, skew `-2.00pp`) | **`92.50%`** (`370-0-30`, CI `[89.5,95.0]%`, skew `+0.00pp`) | `86.50%` (`346-0-54`, CI `[83.0,90.0]%`, skew `-5.00pp`) |
| 20. M5 Mean \|`seat_skew_pp`\| | `<= 8.0 pp` | `1.17 pp` | **`1.83 pp`** | `2.17 pp` | `3.00 pp` | `2.75 pp` | `1.75 pp` |
| — *M5 `r16_s6_counter_b` (400g diag)* | — | `63.75%` | `54.75%` (`219-0-181`, CI `[50.0,59.3]%`, skew `-3.50pp`) | `54.25%` (`217-0-183`, CI `[49.8,58.8]%`, skew `-3.50pp`) | `60.00%` (`240-0-160`, CI `[55.3,64.5]%`, skew `-5.00pp`) | **`69.00%`** (`276-0-124`, CI `[64.3,73.8]%`, skew `+2.00pp`) | `21.38%` (`85-1-314`, CI `[17.8,24.9]%`, skew `-0.25pp`) |
| **M5d vs DfaRef (`seed=145500`, 200g)** | `>= 80.0%` | `78.00%` | **`84.00%`** (`168-0-32`, CI `[78.5,89.0]%`, skew `-4.00pp`) | `82.50%` (`165-0-35`, CI `[77.0,87.5]%`, skew `-9.00pp`) | **`80.50%`** (`161-0-39`, CI `[75.0,85.5]%`, skew `-9.00pp`) | `79.00%` (`158-0-42`, CI `[73.0,85.0]%`, skew `-12.00pp`) | `45.00%` (`90-0-110`, CI `[38.5,51.5]%`, skew `-2.00pp`) |
| **M5d vs Grandmaster (`seed=145600`, 200g)** | `>= 78.0%` | `78.50%` | **`81.50%`** (`163-0-37`, CI `[75.5,87.0]%`, skew `+1.00pp`) | `80.00%` (`160-0-40`, CI `[73.5,86.0]%`, skew `-4.00pp`) | **`82.50%`** (`165-0-35`, CI `[75.5,88.5]%`, skew `+1.00pp`) | `74.00%` (`148-0-52`, CI `[67.5,80.5]%`, skew `-2.00pp`) | `54.50%` (`109-0-91`, CI `[46.0,62.0]%`, skew `+5.00pp`) |

---

## 4. Full `M1b` Farm Upgrade Breakdown (100% Unrestricted Pure RL + Cash-Gated Conv-Steer)

All Stage-18 policies trained with `forbid_subbrf_farm_p2 = False` (`0-1/1-1`, `x-2` VB, `x-3` Bank, `x-4` BIA, and `4-2` BRF 100% legal).

### 4.1 Pooled Full-Game Telemetry (`M1b`)

| Agent | `0-0->1-0` | `1-0->2-0` | `2-0->3-0` | `w01_11` (Dead LL) | `w21_31` (Dead LL) | `stranded_x1` | `VB x-2` | `Bank x-3` | `BIA x-4` | `Peak Dead LL` | `CollectBank` (fill) | `BRF 4-1 / 4-2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `farm_s17_wB` (S17 Ref) | `1.645` | `1.415` | `0.367` | `0.215` | `0.444` | `0.9678` | `0.021` | `0.000` | `0.000` | `0.605` | `0.000` (`0.208`) | `0.000 / 0.000` |
| **`farm_s18_flagship` (u200)** | `1.513` | `1.338` | `0.394` | `0.140` | `0.307` | `0.9527` | `0.021` | `0.000` | `0.000` | `0.438` | `0.000` (—) | `0.000 / 0.000` |
| **`farm_s18_flagship` (u700 active)** | `2.022` | `1.783` | **`0.431`** | `0.457` | `0.288` | `0.9652` | `0.026` | `0.001` | `0.000` | `0.660` | `0.000` (—) | `0.000 / 0.000` |
| `farm_s18_flagship` (u750) | `2.132` | `1.891` | `0.408` | `0.447` | `0.306` | `0.9671` | `0.025` | `0.000` | `0.000` | `0.668` | `0.000` (—) | `0.000 / 0.000` |
| **`farm_s18_counter` (u200)** | `1.798` | `1.528` | `0.248` | **`0.028`** | **`0.069`** | `0.9080` | `0.009` | `0.000` | `0.000` | **`0.091`** | `0.000` (—) | `0.000 / 0.000` |
| **`farm_s18_counter` (u750)** | **`2.208`** | **`1.671`** | **`0.422`** | `0.266` | `0.427` | `0.9441` | `0.039` | `0.002` | `0.000` | `0.608` | `0.000` (—) | `0.000 / 0.000` |
| **`farm_s18_wB` (u150)** | `1.781` | `1.480` | `0.311` | **`0.069`** | `0.110` | `0.9938` | `0.001` | `0.000` | `0.000` | `0.178` | `0.000` (—) | `0.000 / 0.000` |
| **`farm_s18_wB` (u650)** | `1.549` | `1.363` | `0.333` | **`0.238`** | `0.326` | `0.9698` | `0.017` | `0.000` | `0.000` | `0.518` | `0.000` (—) | `0.000 / 0.000` |
| `offside_s18_rush_defender` (u500) | `0.000` | `0.000` | `0.000` | `0.003` | `0.000` | `0.9655` | `0.000` | `0.000` | `0.000` | `0.003` | `0.000` (—) | `0.000 / 0.000` |

### 4.2 Late-Game Fork Telemetry (`M5 v5_randlock_anchor`, `R18–R28`)

| Agent | `w01_11` | `w21_31` | `stranded_x1` | `VB x-2` | `Bank x-3` | `BIA x-4` | `Peak Bank` | `Peak Dead LL` | `CollectBank` (fill) | `BRF 4-1 / 4-2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`farm_s18_flagship` (u700)** | `0.018` | `0.657` | `0.4778` | `0.352` | `0.117` | `0.000` | `0.083` | `0.675` | `0.003` (`0.208`) | `0.000 / 0.007` |
| **`farm_s18_counter` (u750)** | `0.035` | **`0.040`** | `0.6333` | **`0.028`** | `0.007` | `0.000` | `0.007` | **`0.095`** | `0.000` (—) | `0.000 / 0.000` |
| **`farm_s18_wB` (u650)** | **`0.005`** | `0.245` | `0.5300` | `0.117` | `0.007` | `0.000` | `0.007` | `0.242` | `0.000` (—) | `0.000 / 0.000` |
| `offside_s18_rush_defender` (u500) | `0.085` | `1.627` | `0.6686` | `0.568` | `0.055` | `0.000` | `0.045` | `1.548` | `0.000` (—) | `0.005 / 0.015` |

---

## 5. Wave-A (`17×17`), Permanent Non-Free-Rider Defender Merit, R1.5 Mini-M6 & Wave-B (`18×18` / `20×18`)

### 5.1 Stage-18 Permanent Defender Hygiene & Non-Free-Rider Merit (`KEY_4_EXPLOITERS_S18`, Full Matrix)

`offside_s12_rush_defender` permanently deleted. Individual floor requires `max_wr_vs_newest2 ({e17s, e17c}) >= 65.0%`, `n_exps_beating_ge90 <= 1`, and `mean_wr_vs_4exps >= 45.0%`.

| Defender (Archetype) | Indiv Floor | `max_new2` (`>=65%`) | `mean4` (`>=45%`) | Beaten `>=90%` (`<=1`) | vs `exp_farm17_self` | vs `exp_farm17_cross` | vs `exp_farm16_self` | vs `exp_farm16_cross` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`offside_s18_rush_defender`** *(Rush, NEW)* | **PASS** | **`91.62%`** | **`76.12%`** | **`0 / 4`** | **`75.12%`** | **`91.62%`** | `42.50%` | **`95.25%`** |
| **`offside_s14_jugg_defender`** *(Jugg, Frozen)* | **PASS** | **`72.00%`** | **`54.41%`** | **`0 / 4`** | **`72.00%`** | `35.62%` | **`72.25%`** | `37.75%` |
| **`offside_s16_rush_defender`** *(Rush)* | **PASS** | **`80.00%`** | **`54.66%`** | **`0 / 4`** | `42.12%` | **`80.00%`** | `11.00%` | **`85.50%`** |
| `offside_s17_jugg_defender` *(Jugg)* | **FAIL (killed!)** | `17.25%` *(FAIL)* | `48.88%` | `1 / 4` | `6.25%` | `17.25%` | `80.75%` | `91.25%` |

- **Non-Free-Rider Cross-Archetype Joint-Merit Passing Pairs (`2 / 6`):**
  1. **`offside_s18_rush_defender + offside_s14_jugg_defender`**: **`PASS`** (`r_full = +0.2608` on `17×17`, `+0.2797` on `20×18`; margins **`+57.5 / +29.8 pp`** `>= +15pp`; joint max = **`75.12% / 91.62% / 72.25% / 95.25%`** — `4/4 >= 72%`!).
  2. **`offside_s14_jugg_defender + offside_s16_rush_defender`**: **`PASS`** (`r_full = +0.2487` on `17×17`, `+0.2252` on `20×18`; margins **`+61.2 / +47.8 pp`** `>= +15pp`; joint max = **`72.00% / 80.00% / 72.25% / 85.50%`** — `4/4 >= 72%`!).
  - Rejected: `s18_rush + s16_rush` (same archetype, `r_full = +0.905`, failed marginal contribution `-9.75pp`); all `s17_jugg` pairs (failed individual floor `max_new2 = 17.25%`).

### 5.2 R1.5 Portfolio (`17×17`) & `2 × 300u` Mini-Exploiters (BOTH SUB-68% GOLD!)

- **R1.5 Anti-Clone Portfolio (`pass1_peer_lockin_dual_merit_20_25_all_canon_defs_di10_15_rff85_rdd45_tsp60.71_tsd60.71_tc28.78`):**
  `farm_s18_counter 33.66% (EV0=58.75%) + farm_s17_wB 30.00% (60.21%) + farm_s17_flagship 16.34% (43.36%) + offside_s18_rush_defender 10.00% (28.49%) + offside_s14_jugg_defender 10.00% (22.27%)` (`Farm = 80.0% / Def = 20.0%`, `eff_sup = 4.000`, `self_dom = peer_sd = 60.21%`, `cross_dom = 28.78%`, `r_full(n=17): mean_r = +0.345, max_ff = +0.659, max_dd = +0.261`).
- **R1.5 Mini-Exploiter Mixture Scores (400g paired-seed mirrored per target):**
  - **`exp_farm18a_self`** (`init = farm_s18_counter`, `300u`, `healthy=True, early_stopped=False`, `avgR = 19.6`): **`62.66%`** (`CI95 [60.2, 65.1]%` — **SUB-68% GOLD!**; vs `s17_wB`: **`42.00%`** `168-0-232`, `s14_jugg`: `57.00%` `228-0-172`, `s18_counter`: `68.62%` `274-1-125`, `s17_flagship`: `76.50%` `306-0-94`, `s18_rush`: `87.62%` `350-1-49`).
  - **`exp_farm18a_cross`** (`init = offside_s18_rush_defender`, `300u`, `healthy=True, early_stopped=False`, `avgR = 13.7`): **`53.27%`** (`CI95 [50.8, 55.7]%` — **SUB-68% GOLD!**; vs `s17_wB`: **`36.50%`** `145-2-253`, `s18_counter`: **`47.75%`** `191-0-209`, `s18_rush`: `62.62%` `248-5-147`, `s17_flagship`: `63.50%` `254-0-146`, `s14_jugg`: `96.12%` `384-1-15`).
- **Wave-B Lineage-Diversity Smart-Init Exact 400g Survival Audit:**
  - **`farm_s17_wB` (SELECTED):** `M4 = 96.65%`, `vs e18a_self = 58.00%` (`232-0-168`, CI `[53.0, 63.0]%`, skew `+2.00pp`), `vs e18a_cross = 63.50%` (`253-2-145`, CI `[58.8, 68.1]%`, skew `+5.00pp`), `min_surv = 58.00%`, `score = 154.65` (dynamic conflict edge `(farm_s17_wB, farm_s18_wB)` + Lineage-A membership registered).
  - `farm_s18_counter`: `M4 = 95.80%`, `vs e18a_self = 31.37%` (`125-1-274`), `vs e18a_cross = 52.25%` (`209-0-191`), `lin_div_bonus = +4.0`, `score = 131.17`.
  - `farm_s18_flagship`: `M4 = 89.40%`, `vs e18a_self = 18.00%` (`72-0-328`), `vs e18a_cross = 45.75%` (`183-0-217`), `T1_bonus = +4.0`, `lin_div_bonus = +4.0`, `score = 115.40`.

### 5.3 Zero-Blind-Spot `20×18` Rectangular Attacker-Row Completion & `farm_s18_wB` Pre-M6 Sweep

After training `farm_s18_wB` (`650u = 150u` anchor + `500u` strict pure-RL tail, 8-agent Wave-B league `meta_s18_wB.json`), all `24` missing `400g` pairs between `{exp_farm18a_self, exp_farm18a_cross}` and all `18` pre-M6 agents were evaluated (`r15_att_rows_20x18`), producing an exact zero-blind-spot `20×18` matrix:
- **`farm_s18_wB` swept 19 / 19 pre-M6 opponents (`min_wr = 58.88%`, `mean_wr = 79.49%`, `solo_LP = 50.00%`):**
  - vs `exp_farm18a_cross`: **`97.25%`** (`389-0-11`, CI `[95.5, 98.8]%`, skew `+0.50pp`)
  - vs `exp_farm18a_self`: **`79.00%`** (`316-0-84`, CI `[75.0, 83.0]%`, skew `+2.00pp`)
  - vs `farm_s17_wB`: **`80.75%`** (`323-0-77`, CI `[77.0, 84.8]%`, skew `-3.50pp`)
  - vs `farm_s16_wB`: **`75.50%`** (`302-0-98`, CI `[71.2, 79.8]%`, skew `+3.00pp`)
  - vs `farm_s18_counter`: **`65.25%`** (`261-0-139`, CI `[60.5, 69.8]%`, skew `-0.50pp`)
  - vs `exp_farm17_self`: **`62.62%`** (`249-3-148`, CI `[58.1, 67.0]%`, skew `+6.75pp`)
  - vs `farm_s17_counter`: **`58.88%`** (`235-1-164`, CI `[54.0, 63.8]%`, skew `-0.25pp`)
  - vs `offside_s18_rush_defender`: **`97.50%`** (`390-0-10`), vs `offside_s14_jugg_defender`: **`91.25%`** (`365-0-35`), vs `exp_farm17_cross`: **`95.25%`** (`381-0-19`).

---

## 6. Final Anti-Clone Selector v3 Portfolio (`20×18`), Final `85.2M` M6 & `20×20` Exact Core LPs

### 6.1 Final Deploy Portfolio ([`final_deploy_portfolio_s18.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s18/final_deploy_portfolio_s18.json))

- **Regime:** `r15cap60_pass2_dom_dual_merit_20_25_fb_b1_ts60_tc48_alldef_di10_15_rff85_rdd45` (`20×18` rectangular Anti-Clone Selector v3, **Band 1 `dual_merit_20_25`**, Pass 2 Dominant-Champion Box triggered for `farm_s18_wB`, `r15_att_cap <= 59.66%` enforced: `exp_farm18a_self = 45.19%`, `exp_farm18a_cross = 40.34%`, `ZERO` lineage conflicts verified, `Farm = 75.00% / Def = 25.00%`, `PassiveFlag = 30.00% <= 30%`, `S18 = 55.00%`, `eff_sup = 3.509`, `self_dom = 66.74% [farm_s18_wB]`, `peer_sd = 51.54% [farm_s16_flagship]`, `cross_dom = 34.42% [offside_s18_rush_defender]`, `r_full(n=20): mean_r = +0.356, max_ff = +0.629 <= 0.85, max_dd = +0.280 <= 0.45`).
- **Active Members (100% canonical `sim_hash=1978f5d7`, `wait1_only=True`, `forbid_subbrf_farm_p2=False`, ZERO lineage clones):**
  - `farm_s18_wB`: `45.00%` (`EV_0 = 66.74%`)
  - `farm_s16_flagship`: `20.00%` (`EV_0 = 51.54%`)
  - `offside_s14_jugg_defender`: `15.00%` (`EV_0 = 18.24%`)
  - `farm_s14_flagship`: `10.00%` (`EV_0 = 34.83%`)
  - `offside_s18_rush_defender`: `10.00%` (`EV_0 = 34.42%`)

### 6.2 Final `85.2M` (`2 × 650u` FULL) Dual-Basin M6 Results

| Exploiter (Adversarial Honest Init, Budget) | Hygiene / Full 650u | `EV_0` -> Final Mix WR% (RL Gain) | Paired 95% CI | `farm_s18_wB` (`45.00%`) | `farm_s16_flagship` (`20.00%`) | `offside_s14_jugg` (`15.00%`) | `farm_s14_flagship` (`10.00%`) | `offside_s18_rush` (`10.00%`) | vs Excluded `farm_s16_wB` | vs Excluded `farm_s17_counter` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`exp_farm18_self`** (`farm_s18_wB`, `650u`) | `healthy=True`, `early_stopped=False`, `avgR=22.9` | `66.74%` -> **`94.35%`** (`+27.61 pp`) | **`[93.20, 95.43]%`** | `96.25%` (`385-0-15`, `[94.5,98.0]%`, `-1.5pp`) | `92.25%` (`369-0-31`, `[89.5,94.8]%`, `-2.5pp`) | `93.00%` (`372-0-28`, `[90.5,95.3]%`, `+2.0pp`) | `88.25%` (`353-0-47`, `[85.0,91.3]%`, `-2.5pp`) | `98.12%` (`392-1-7`, `[96.8,99.3]%`, `+0.3pp`) | `77.00%` (`308-0-92`, `+7.0pp`) | `74.00%` (`296-0-104`, `+2.0pp`) |
| **`exp_farm18_cross`** (`offside_s14_jugg`, `650u`) | `healthy=True`, `early_stopped=False`, `avgR=17.8` | `18.24%` -> **`89.79%`** (`+71.55 pp`) | **`[88.26, 91.28]%`** | `92.25%` (`369-0-31`, `[89.8,94.8]%`, `-2.5pp`) | `86.25%` (`345-0-55`, `[83.0,89.5]%`, `-4.5pp`) | `89.25%` (`356-2-42`, `[85.8,92.4]%`, `-4.5pp`) | `94.00%` (`376-0-24`, `[91.5,96.3]%`, `-2.0pp`) | `82.38%` (`329-1-70`, `[78.3,86.4]%`, `-5.8pp`) | **`47.25%`** (`189-0-211`, `-1.5pp`) | `69.88%` (`279-1-120`, `+8.3pp`) |

### 6.3 Exact Core LP Progression Across Stages (`14×14` -> `17×17` -> `18×18` -> `20×20`)

| Exact LP Metric | Stage-16 Post-M6 (`20×20`) | Stage-17 Post-M6 (`20×20`) | Stage-18 Wave-A (`17×17`) | Stage-18 Wave-B (`18×18`) | **Stage-18 Post-M6 (`20×20`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **All-Main Core LP** | `50.00%` | `63.79%` | `58.37%` (`49.2% s18_cnt + 28.0% s17_wB + 22.8% s17_cnt`) | **`50.00%`** (`100.0% farm_s18_wB`) | **`74.22%`** (`98.86% farm_s17_counter + 1.14% offside_s14_jugg`) |
| **Canonical Deploy `[75-80%]F` LP** | `57.80%` | `64.14%` | `59.99%` (`eff_sup=4.52`) | `58.25%` (`eff_sup=1.47`) | **`76.76%`** (`worst=exp_farm18_self`, `eff_sup=1.49`) |
| **Canonical Deploy `[75-85%]F` LP** | `55.85%` | `64.14%` | `59.17%` (`eff_sup=4.19`) | `56.19%` (`eff_sup=1.34`) | **`76.09%`** (`worst=exp_farm18_self`, `eff_sup=1.35`) |
| **Canonical Deploy `[80-85%]F` LP** | `55.85%` | `64.76%` | `59.17%` (`eff_sup=4.19`) | `56.19%` (`eff_sup=1.34`) | **`76.09%`** (`worst=exp_farm18_self`, `eff_sup=1.35`) |
| **All-Mains `>=75%-Farm` LP** | `50.00%` | `64.14%` | `58.37%` | **`50.00%`** | **`74.22%`** |
| **`100% Farm-Only (Canonical)` LP** | `50.00%` | `67.68%` | `58.37%` | **`50.00%`** | **`74.22%`** (`98.52% s17_counter + 1.48% s18_counter`) |
| **Symmetric Nash Exploitability** | `0.00 pp` | `0.00 pp` | `0.00 pp` | `0.00 pp` | **`0.00 pp`** (`70.59% e18_cross + 22.22% s16_wB + 7.19% e18_self`) |

---

## 7. Upgraded Post-Training Counterfactual Critic `dV` Audit ([`post_train_critic_dv.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s18/post_train_critic_dv.json))

Probed on `n = 400` real Offside midgame states + `n = 306` late-game `R20–R26` states (`53` real `4-x` BRF states, `209` `R20–R24`, `97` `R25–R26` from `offside_v2026_5_r18_28_brf_gz_eval.btdbarch`):

| Counterfactual Probe (Strict Sign) | `farm_s13_flagship` (`9/10`) `net / gross` | `farm_s16_flagship` (`8/10`) `net / gross` | `farm_s17_wB` (`7/10`) `net / gross` | **`farm_s18_flagship_u700`** (`7/10`) `net / gross` | **`farm_s18_counter_u750`** (`8/10`) `net / gross` | **`farm_s18_wB_u650`** (**`9/10`**) `net / gross` | **`offside_s18_rush_def`** (**`9/10`**) `net / gross` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `farm_00_to_01` (`net < 0`) | `-0.00043 / -0.00032` | `-0.00008 / +0.00039` | `-0.00016 / -0.00010` | **`-0.00033 / -0.00025`** | **`-0.00035 / -0.00022`** | **`-0.00126 / -0.00108`** | **`-0.00007 / +0.00018`** |
| `farm_10_to_11` (`net < 0`) | `-0.00026 / -0.00019` | `+0.00003 / +0.00042` *(F)* | `+0.00009 / +0.00013` *(F)* | **`-0.00040 / -0.00030`** | **`-0.00029 / -0.00020`** | **`-0.00134 / -0.00119`** | **`-0.00009 / +0.00011`** |
| `farm_00_to_10` (`gross > 0`) | `+0.00016 / +0.00025` | `+0.00038 / +0.00094` | `+0.00006 / +0.00008` | `-0.00029 / -0.00010` *(F)* | `-0.00009 / -0.00000` *(F)* | **`+0.00027 / +0.00049`** | `-0.00040 / -0.00008` *(F)* |
| `farm_10_to_20` (`gross > 0`) | `+0.00011 / +0.00031` | `+0.00095 / +0.00155` | `+0.00014 / +0.00013` | **`+0.00006 / +0.00034`** | **`+0.00009 / +0.00011`** | `-0.00055 / -0.00024` *(F)* | **`-0.00051 / +0.00041`** |
| `farm_20_to_30` (`gross > 0`) | `-0.00017 / -0.00021` *(F)* | `-0.00134 / -0.00066` *(F)* | `-0.00080 / -0.00063` *(F)* | **`+0.00030 / +0.00055`** | **`+0.00036 / +0.00050`** | **`+0.00151 / +0.00212`** | **`+0.00021 / +0.00158`** |
| `farm_02_to_03_bank` (`gross > 0`) | `+0.00053 / +0.00048` | `+0.00014 / +0.00079` | `+0.00005 / -0.00000` *(F)* | **`+0.00028 / +0.00051`** | **`+0.00026 / +0.00047`** | **`+0.00166 / +0.00212`** | **`-0.00070 / +0.00013`** |
| `farm_03_to_04_bia` (`gross > 0`) | `+0.00049 / +0.00050` | `+0.00075 / +0.00095` | `+0.00022 / +0.00044` | **`+0.00018 / +0.00018`** | **`+0.00030 / +0.00042`** | **`+0.00077 / +0.00109`** | **`+0.00043 / +0.00157`** |
| `brf_40_to_42_lategame` (`gross > 0`) | `-0.00139 / +0.00958` | `-0.00374 / +0.00246` | `+0.00133 / +0.00958` | `-0.00917 / -0.00172` *(F)* | `-0.01093 / -0.00545` *(F)* | **`-0.00328 / +0.01168`** | **`+0.00387 / +0.02616`** |
| `brf_41_to_42_lategame` (`gross > 0`) | `+0.00027 / +0.01084` | `+0.00261 / +0.00851` | `-0.00188 / +0.00601` | `-0.00756 / -0.00046` *(F)* | **`-0.00317 / +0.00212`** | **`-0.00414 / +0.01020`** | **`-0.00070 / +0.02056`** |
| `dart_02_to_03_trip` (`gross > 0`) | `+0.00031 / +0.00039` | `+0.00142 / +0.00177` | `+0.00025 / +0.00029` | **`+0.00047 / +0.00067`** | **`+0.00025 / +0.00029`** | **`+0.00015 / +0.00025`** | **`+0.00135 / +0.00172`** |

**Critic Calibration Highlight:** Every single Stage-18 model (`4/4`) restored **strictly positive** `farm_20_to_30` `dV_net` and `dV_gross` (whereas ALL three prior reference checkpoints `s13_flagship`, `s16_flagship`, `s17_wB` had negative `farm_20_to_30`!), and BOTH `farm_s18_wB_u650` (`9/10`, `0.0% > 0` on dead-LL `0-0->0-1` and `1-0->1-1`, strong `+0.01168 / +0.01020` `R20–R26` BRF `dV_gross`) and `offside_s18_rush_defender_u500` (`9/10`, `+0.02616 / +0.02056` `R20–R26` BRF `dV_gross`) achieved `9/10` strict signs!

---

## 8. Canonical Artifacts & Concrete Next-Step Recommendations

- **Orchestrator:** [`scripts/run_offside_farm_stage18.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_offside_farm_stage18.py)
- **Payoff Cache & Exact `20×20` LP:** [`logs/offside_farm_s18/payoff_cache.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s18/payoff_cache.json), [`logs/offside_farm_s18/payoff_20x20_lp.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s18/payoff_20x20_lp.json)
- **Deploy Portfolios:** [`logs/offside_farm_s18/r15_deploy_portfolio_s18.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s18/r15_deploy_portfolio_s18.json), [`logs/offside_farm_s18/final_deploy_portfolio_s18.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s18/final_deploy_portfolio_s18.json)
- **Post-Training Critic `dV` Probe:** [`logs/offside_farm_s18/post_train_critic_dv.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s18/post_train_critic_dv.json)
- **Campaign Log:** [`logs/offside_farm_s18/campaign.log`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s18/campaign.log)
- **Deploy Bundle Status:** `logs/offside_farm_s18/deploy_bundle_offside_farm.json` **strictly withheld** (`NOT_GRADUATED`).

### Concrete Actions for Stage 19

1. **Eliminate the Glass-Cannon Pass-2 Single-Star + Legacy-Flagship Trap:**
   - **Never allow `max_w = 45%` + two weak legacy flagships (`s14_flag`, `s16_flag`)!** Require every Tier-B supporting farmer in the deploy portfolio to have a minimum H2H floor (e.g., `mean_wr >= 55%` vs active core) so legacy `s14_flagship` (`42.4%` mean WR) cannot act as dead weight, and keep `max_w <= 35%` (`eff_sup >= 4.00`) even when a dominant champion emerges.
   - **Train Wave-B on the FULL 19-agent league (NOT an 8-agent narrow league)** and initialize Wave-B from **orthogonal Lineage-B2 (`farm_s18_counter`)** so the Wave-B closer can legally co-deploy alongside Lineage-A (`farm_s17_wB` / `farm_s18_wB`) in a **true 2-Champion Peer Box** (just like the R1.5 `17×17` portfolio that held `exp_farm18a_self = 62.66%` and `exp_farm18a_cross = 53.27%`!).
2. **Close the Last 1-Gate Pillar-1 Gap (`18/20 -> >=19/20`):**
   - `farm_s18_flagship_u700` proved that dedicated parity matching + `--league-frac 0.50` delivers `+18.8%` positive `Max20+` tail growth (`1.389`) and `UpgFarmP1 = 4.237`, while `farm_s18_counter` reached `Peak 3-0+ | R18+ = 0.654` (`0.835` in `M5d`). Raising `farm_s19_flagship`'s self-play fraction / 2-Plantation-to-Republic macro fork share (or reviewing whether Offside's pure-RL Nash optimal win-path structurally caps pooled `Max20+` below `1.80` / `Peak 3-0+ | R18+` below `0.80`) directly targets the final `19/20` gate.
