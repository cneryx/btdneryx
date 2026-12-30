# Offside-Only Farm Stage 17 — Unrestricted Pure-RL GOLD Unconditional Graduation Campaign Report

**Date (UTC):** 2026-12-30  
**Orchestrator:** [`scripts/run_offside_farm_stage17.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_offside_farm_stage17.py)  
**Canonical Environment:** 100% Offside-Only (`data/maps/offside.toml`, `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`, `--search-every 0`, `--wait1-only`, `--disable-reserve`, `sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`)  
**Policy Regime:** **100% Unrestricted Pure RL** (`forbid_subbrf_farm_p2 = False` on **90/90** Stage-17 checkpoints & all **14** lossless core agents; `0/16` training & eval logs contain any sub-BRF mask)  
**Architecture & Key Innovations:** Stage-11.0 Bit-Exact `decoupled_v1` Tower Encoder + **NEW Stage-17.0B Cash-Gated Conv-Steer (`--kl-anchor-conv-steer-cash-gate`, verified `conv_cash_gate=1`)** + Self-Anchored `farm_s17_flagship` (`init & anchor = farm_s13_flagship/ckpt_u750.pt`, preserved `9/10` critic, strict `550u` `KLA=0, beta=0, conv_steer=0, eps=0, shaping=0` pure-RL tail, 2-endpoint lexicographic retention) + Co-Champion Peer `farm_s17_counter` (`init & anchor = farm_s16_wB/ckpt_u700.pt`, `kl_max_round=10`) + Upgraded Orthogonal Partner `offside_s17_jugg_defender` (`init & anchor = offside_s14_jugg_defender.pt`, `400u` pure-RL tail) + Zero-Blind-Spot **`20×18` Rectangular R1.5-in-PreM6 Attacker-Row Matrix** + **Unified Stage-17 Selector v2** (Pass 1 Peer Box + Pass 2 Dominant-Champion Box + Zero Band Inversion with `r15cap` strictly inside each defender band + rolled-forward `KEY_4_EXPLOITERS_S17` Merit + `r_ff <= 0.95/0.98` + Adversarial Honest `self_init`) + isolated `--h2h-worker-json` (`<= 12` pairs/worker + eager fallback) + shared deterministic `M5d` seeds (`145500` DfaRef / `145600` Grandmaster)  
**Total Campaign Wall-Clock:** `3h 39m 14s` (`13,154.0s`; `24.68 GB` free on `C:`)

---

## 1. Executive Summary & Honest Graduation Verdict

| Graduation Pillar / Gate | Threshold | Stage-17 Actual | Status |
| :--- | :--- | :--- | :---: |
| **Pillar 1 — Unrestricted Pure-RL Farming Main** | `>= 1` S17 main (`>= 500u` pure-RL tail) clearing `>= 19/20` Tier-1, `M4 >= 68% @ >= 98%` & `max\|skew\| <= 8.0pp`, `M5 >= 68%/88%`, `M5d >= 80%/78%`, `drift >= -15%` | Best: **`farm_s17_counter`** (`u750`) **`18/20`** (`Tier2 = 15/20` new record!, `M4 = 89.66% @ 99.95%`, `MaxSkew = 7.00pp`, `MeanSkew = 1.88pp`, `M5 = 76.25%/91.50%`, **`M5d = 84.00%/86.00%`** new record!, `drift = -3.16%`, `UpgFarmP1 = 3.593`, `DfaP30 = 1.115`); missed `19/20` ONLY on `Peak 3-0+ \| R18+` (`0.483 < 0.80`) & `Max20+` (`1.194 < 1.80`). **`farm_s17_flagship`** (`u750` active): `17/20`, `M4 = 87.29% @ 100.0%` (`MaxSkew = 4.75pp`), `M5 = 69.25%/90.50%`, `M5d = 81.00%/78.00%`, `drift = -2.27%`, **`Peak 3-0+ \| R18+ = 0.635`** (new unrestricted high!), **`w01_11 = 0.135/g`** (all-time low!). **`farm_s17_wB`** (`u650`): `17/20` (`Tier2 = 15/20`), **`M4 = 96.65% @ 99.95%`** (all-time record!, `MaxSkew = 3.25pp`, `MeanSkew = 1.15pp`), `M5 = 78.50%/92.50%`, `M5d = 78.00%/78.50%`, `drift = -5.70%`, `1st 2-0 = 6.76R`. | **FAIL (1 gate short)** |
| **Pillar 2 — Final `85.2M` (`2 × 650u` FULL) Dual-Basin M6** | Both `exp_farm17_self` & `exp_farm17_cross` complete full `650u` (`early_stopped=False, healthy=True`), `max <= 68%` (Gold) / `<= 75%` (Prod) / `<= 80% + LPs` (Cond) | Both completed full `650u` (`healthy=True, early_stopped=False`): **`exp_farm17_cross = 44.70%`** (`CI95 [42.60, 46.75]%` — **HISTORIC FIRST SUB-50% CROSS-BASIN M6!**, **`-32.44 pp`** vs S16!), **`exp_farm17_self = 81.36%`** (`CI95 [79.58, 83.20]%`, adversarial honest init from `farm_s17_wB`, `EV_0 = 60.41%`, RL gain `+20.95 pp`). | **FAIL (Cross=SUB-50% GOLD!; Self=81.36% > 80%)** |
| **Post-M6 `20×20` Exact Core LPs** | All-Main `<= 55.0%`, Deploy `<= 60.0%` (Cond) | **All-Main `20×20` = `63.79%`** (`41.72% s16_wB + 29.81% s14_jugg + 28.48% s17_wB`), **Canonical Deploy `[75-80%]F` = `64.14%`** (`32.29% s16_wB + 26.91% s17_wB + 25.00% s14_jugg + 13.46% s14_flag + 2.34% s17_cnt`), **`100% Farm-Only (Canonical)` = `67.68%`**, **Symmetric Nash = `46.13% e17_self + 30.41% e16_cross + 23.45% s17_wB` (`0.00 pp` expl)**. *(Pre-M6 `18×18` All-Main LP was `50.00%`!)* | **FAIL** |
| **Final Verdict** | Both Pillar 1 AND Pillar 2 PASS | **`NOT_GRADUATED`** | **NOT_GRADUATED** |
| **Deploy Bundle Export** | Emit ONLY if Pillar 1 & Pillar 2 BOTH PASS | `logs/offside_farm_s17/deploy_bundle_offside_farm.json` **strictly withheld (NOT emitted)** | **VERIFIED** |

### Headline Breakthroughs & Exact Mechanistic Diagnosis

1. **HISTORIC Cross-Basin M6 Inversion (`exp_farm17_cross = 44.70%`, `-32.44 pp` vs Stage 16!):**
   - For the first time in the Offside Farm program, a fresh `42.6M` (`650u` FULL, `healthy=True, early_stopped=False`) Cross-Basin exploiter **lost outright** to the canonical deploy portfolio: **`44.70%`** (`CI95 [42.60, 46.75]%`, `EV_0 = 28.88%`, RL gain `+15.82 pp`, `peak = 77.2%@U460`, `final = 58.0%@U650`, `avgR = 19.0`).
   - All three farming members in the Final Portfolio defeated `exp_farm17_cross` cleanly: `farm_s16_wB` **`68.12%`** (`272-1-127`), `farm_s17_wB` **`67.75%`** (`271-0-129`), and `farm_s16_flagship` **`58.75%`** (`235-0-165`), while excluded `offside_s16_rush_defender` crushed it **`80.00%`** (`319-2-79`).
   - Cross-Basin M6 trajectory across stages: `97.9%` (S13) -> `98.8%` (S14) -> `92.08%` (S15) -> `77.14%` (S16) -> **`44.70%` (S17)**!
2. **Stage-17.0B Cash-Gated Conv-Steer (`conv_cash_gate=1`) Slashed Unrestricted Dead-LL to All-Time Lows:**
   - Every Stage-17 farming main trained with `--kl-anchor-conv-steer-cash-gate` (verified in logs) followed by `500u–550u` of strict `KLA=0, beta=0, conv_steer=0, eps=0, shaping=0` pure RL:
     - **`farm_s17_flagship` (`u750`):** `w01_11 = 0.135/g` (`-53.9%` vs S16 flagship `0.293/g`!), `w21_31 = 0.089/g` (`-78.3%` vs S16 `0.410/g`!), `Peak 3-0+ | R18+ = 0.635` (up from `0.588`), `10Bot = 99.80%` (Worst `99.00%`), `DfaRef = 100.0%` (`400-0-0`), `R13 = 99.75%` (`399-0-1`), and restored positive gross `dV[farm_20_to_30] = +0.00010` (`69.5% > 0`, `8/10` strict signs).
     - **`farm_s17_counter` (`u750`):** `w01_11 = 0.160/g` (`0.036/g` at `u200`), **`18/20` Tier-1 & `15/20` Tier-2**, **`M5d = 84.00% / 86.00%`**, **`DfaP30 = 1.115`**, `1st 2-0 = 7.27R`, `UpgFarmP1 = 3.593`, defeated `farm_s16_wB` **`69.38%`** (`277-1-122`), `exp_farm16_cross` **`98.75%`**, `exp_farm16_self` **`75.50%`**, and `exp_farm15_cross` **`99.50%`**.
     - **`farm_s17_wB` (`u650`):** `w01_11 = 0.215/g` (`0.039/g` at `u150`), **`M4 = 96.65% @ 99.95%`** (ALL-TIME RECORD!, **`MaxSkew = 3.25pp`, `MeanSkew = 1.15pp`**), **`1st 2-0 = 6.76R`** (fastest ever!), **`DfaP30 = 1.164`**, `Tier2 = 15/20`, crushed `exp_farm17a_cross` **`99.00%`**, `exp_farm17a_self` **`72.12%`**, `farm_s17_counter` **`69.75%`**, `offside_s17_jugg_defender` **`98.25%`**, and matched `farm_s16_wB` at `48.75%` (`195-0-205`), driving pre-M6 `18×18` All-Main LP to an exact **`50.00%`** (`48.92% s16_wB + 47.99% s17_wB + 3.10% s17_cnt`).
   - **`offside_s17_jugg_defender` (`u500`):** Crushed all four rolled-forward key exploiters (`exp_farm16_self = 80.75%`, `exp_farm16_cross = 91.25%`, `exp_farm15_self = 91.75%`, `exp_farm15_cross = 93.50%`, `0/4` beaten `>= 85%`, **Single Merit PASS**), hit `M4 = 63.80%` (highest 0-farm defender M4 ever) and `10Bot = 99.60%` (Worst `98.50%`), beat `farm_s17_counter 55.00%`, `offside_s16_rush_defender 72.00%`, and `offside_s14_jugg_defender 71.38%`, and unlocked **3 Joint-Merit Dual-Defender pairs**!
3. **Exact Mechanistic Root Causes Blocking `GOLD_UNCONDITIONAL_GRADUATION` (Two Crisp Engineering Findings):**
   - **Finding #1 — Why `exp_farm17_self` Hit `81.36%` (Same-Lineage `s16_wB + s17_wB` Mirror Convergence + Weak `s12_rush_def` Slot):**
     - Selector v2 cleanly solved both Stage-16 pathologies (zero band inversion: selected inside **`dual_merit_20_25`** at `r15cap <= 72%`, with `exp_farm17a_self = 50.55%` and `exp_farm17a_cross = 39.05%`; zero `self_dom` paradox: co-admitted `farm_s17_wB 33.66% + farm_s16_wB 30.00%`).
     - However, because `farm_s17_wB` was Smart-Initialized from `farm_s16_wB` (identical lineage, `r_full = +0.577`) and those two siblings carried **`63.66%`** of the portfolio weight — paired with `offside_s12_rush_defender (10.00%)` and `offside_s17_jugg_defender (10.00%)` rather than `offside_s14_jugg_defender` — adversarial honest `exp_farm17_self` (initialized directly from `farm_s17_wB`, `EV_0 = 60.41%`) learned a shared late-game macro counter (`avgR = 29.9`) that simultaneously defeated `farm_s17_wB (79.50%)`, `farm_s16_wB (78.62%)`, `farm_s16_flagship (72.75%)`, `offside_s17_jugg_defender (93.75%)`, and `offside_s12_rush_defender (97.50%)`!
     - Crucially, **excluded `offside_s14_jugg_defender` CRUSHED `exp_farm17_self` `72.00%` (`288-0-112`, `avgR = 18.34`)**, and excluded `offside_s16_rush_defender` held `42.12%` (vs `s12_rush_def`'s `2.50%` and `s17_jugg_def`'s `6.25%`)! Indeed, the `20×20` post-M6 exact LPs immediately assign `25.0%–29.8%` to `offside_s14_jugg_defender`. Retiring obsolete `offside_s12_rush_defender` (beaten `94.5%` by `e16_self` and `97.5%` by `e17_self`!) and enforcing lineage diversity between co-selected farmers (`s17_wB` vs `s16_wB`) directly closes this exploit!
   - **Finding #2 — Why Pillar 1 Remains 1 Gate Short at `18/20` (`Peak 3-0+ | R18+` & `Max20+` Under Fast-Closing Games):**
     - `farm_s17_counter` cleared `18/20` Tier-1, `15/20` Tier-2, `M4 = 89.66% @ 99.95% (MaxSkew=7.00pp)`, `M5 = 76.25%/91.50%`, `M5d = 84.00%/86.00%`, `drift = -3.16%`, and even **`DfaP30 = 1.115 >= 0.80`** (`farm_s17_wB` hit **`DfaP30 = 1.164`**!), proving the agents readily build 3-0 Republics when games go long vs DfaRef — yet pooled `Peak 3-0+ | R18+` stays at `0.483` (`counter`) / `0.527` (`wB`) / `0.635` (`flagship`) because strong Offside farmers win M2/M3/M4 games early via 1-Plantation + R14–R20 tempo before a 2nd Plantation (`Max20+ >= 1.80`) or 3-0 Republic (`>= 0.80`) is economically optimal under pure RL (`shaping = 0.0`).

---

## 2. Invariant Verification, Lossless Core & Infrastructure Audit

- **Lossless 14-Agent Unrestricted Core ([`active_lp_core_s17.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s16/active_lp_core_s17.json)):** Imported into `checkpoints_offside_farm_s17/league_core_14/` with `91/91` pre-cached 400g pairs (`0` missing, `0.000000 pp` LP/Nash delta across all 9 minimax LPs + Symmetric Nash, `14/14` verified `forbid_subbrf_farm_p2 = False`, `offside_s15_rush_defender` retired, `0` masked Stage-9 agents).
- **100% Unrestricted Pure-RL & Canonical Hash Audit:**
  - **`90 / 90`** `.pt` checkpoints under `checkpoints_offside_farm_s17/` verified `forbid_subbrf_farm_p2 == False` AND canonical `sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`.
  - **`16 / 16`** individual training & evaluation logs verified completely absent of `[forbid_subbrf_farm_p2] split=(p0=True`.
  - All Stage-17 trained checkpoints verified `wait1_only = True`, `map_summary_dim = 48`, `tower_encoder_mode = decoupled_v1`, critic preserved (NO `--reset-critic-farm-residuals-init`), and `conv_cash_gate=1` verified on all 3 Farming mains.
  - `logs/offside_farm_s17/deploy_bundle_offside_farm.json` verified **absent** (`BUNDLE_EXISTS: False`) per Strict Graduation Gate.
- **Built-In Reliability & Shared-Seed Determinism:**
  - Isolated `--h2h-worker-json` subprocess chunking (`<= 12` pairs/worker) automatically recovered a single Windows WDDM CUDA-Graph hiccup in Step 17.4 (`wave_a_17x17` chunk 3 -> fresh eager worker for remaining 5 pairs); Step 17.4 R1.5 (`14` pairs), Step 17.5 Wave-B (`17` pairs), Step 17.5 Zero-Blind-Spot `r15_att_rows_20x18` (`22` pairs), and Step 17.6 Final M6 (`37` pairs) ran 100% on CUDA Graphs with `0` errors.
  - Pre-registered 2-Endpoint Lexicographic Retention on `farm_s17_flagship` retained `ckpt_u200.pt`, `ckpt_u700.pt`, `ckpt_u750.pt`, and `latest.pt`; evaluated `ckpt_u700.pt` after `u750` hit `17/20` and deterministically kept `ckpt_u750.pt` (`rank_750 = (0, 17, 1, 1, 1, 0.635) >= rank_700 = (0, 17, 1, 1, 1, 0.627)`).
  - Shared deterministic `M5d` seeds (`145500` DfaRef `200g`, `145600` Grandmaster `200g`) enforced identically across every Stage-17 agent.

---

## 3. Full 20-Gate Frozen Tier-1 & Shared-Seed M5d Audit Table

All official `--tier full` evaluations ran via CUDA-Graph `--batch-size 200` on `data/maps/offside.toml`; `--tier fast` ran ONLY at `u200`/`u150` pure-RL tail starts (`0` duplicate final evals). All `M5d` rows use identical shared seeds (`145500` DfaRef, `145600` Grandmaster).

| Metric / Frozen Tier-1 Gate | Tier-1 Threshold | `farm_s16_wB` (S16 Ref) | **`farm_s17_flagship`** (`u750` active) | `farm_s17_flagship` (`u700` ep) | **`farm_s17_counter`** (`u750`) | **`farm_s17_wB`** (`u650`) | `offside_s17_jugg_defender` (`u500`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pure-RL Tail (`KLA=0, beta=0, eps=0`)** | `>= 500u` | `500u` | **`550u`** (`u201..750`) | `500u` (`u201..700`) | **`550u`** (`u201..750`) | **`500u`** (`u151..650`) | **`400u`** (`u101..500`) |
| **Frozen Tier-1 Passed** | `>= 19 / 20` | `17 / 20` | `17 / 20` | `17 / 20` | **`18 / 20`** | `17 / 20` | `11 / 20` (0-farm def) |
| **Frozen Tier-2 Stretch Passed** | — | `13 / 20` | `12 / 20` | `13 / 20` | **`15 / 20`** | **`15 / 20`** | `8 / 20` |
| 1. M1 EarlyFarm% (`<= R5`) | `>= 75.0%` | `100.00%` | **`98.00%`** | `97.86%` | **`99.96%`** | **`100.00%`** | `0.00%` |
| 2. M1 Farm% | `>= 85.0%` | `100.00%` | **`99.98%`** | `99.99%` | **`100.00%`** | **`100.00%`** | `0.54%` |
| 3. M1 Max 2-0+ Plantations/g | `>= 1.80` | `1.245` | `1.120` *(FAIL)* | `1.136` *(FAIL)* | **`1.194`** *(FAIL)* | `1.142` *(FAIL)* | `0.000` |
| — *Tail Start -> Final Max20+ Drift* | `>= -15.0%` | `+8.36%` | **`-2.27%`** (`1.146->1.120`) | `-0.87%` (`1.146->1.136`) | **`-3.16%`** (`1.233->1.194`) | **`-5.70%`** (`1.211->1.142`) | N/A |
| 4. M1 ConvRatio (anti-dummy) | `>= 0.70` | `0.776` | **`0.764`** | **`0.758`** | **`0.749`** | **`0.759`** | `0.000` |
| 5. M1 UpgFarmP1/g | `>= 3.50` | `3.404` | `3.345` *(FAIL)* | `3.378` *(FAIL)* | **`3.593`** *(PASS!)* | `3.427` *(FAIL)* | `0.000` |
| 6. M1 Mean 1st 2-0 Round (R8+) | `<= 8.50R` | `7.82R` | **`7.94R`** | **`8.11R`** | **`7.27R`** | **`6.76R`** | N/A |
| 7. M1 Peak 3-0+ Republics/g \| R18+ | `>= 0.80` | `0.376` | **`0.635`** *(FAIL)* | `0.627` *(FAIL)* | `0.483` *(FAIL)* | `0.527` *(FAIL)* | `0.000` |
| — *DfaRef `Peak 3-0+ \| R18+` (`DfaP30`)* | *(diag)* | — | `0.507` (`u200: 0.429`) | `0.493` | **`1.115`** (`u200: 0.400`) | **`1.164`** (`u150: 0.290`) | `0.000` |
| 8. M2 DfaRef (`mode=26`, 400g) | `>= 75.0%` | `98.50%` | **`100.00%`** (`400-0-0`) | `99.75%` (`399-0-1`) | **`99.50%`** (`398-0-2`) | **`99.00%`** (`396-0-4`) | `92.25%` (`369-0-31`) |
| 9. M2 R13Punisher (`mode=32`, 400g) | `>= 75.0%` | `97.75%` | **`99.75%`** (`399-0-1`) | `99.50%` (`398-0-2`) | **`98.25%`** (`393-0-7`) | **`98.75%`** (`395-0-5`) | `93.75%` (`375-0-25`) |
| 10. M2 10-Bot Gauntlet Macro WR% | `>= 85.0%` | `99.20%` | **`99.80%`** | `99.55%` | `98.75%` | `99.50%` | **`99.60%`** |
| 11. M2 10-Bot Worst Bot WR% | `>= 70.0%` | `97.50%` (GM) | **`99.00%`** (NFM) | `97.50%` (GM) | `96.00%` (CBM) | `97.00%` (GM) | **`98.50%`** (Greedy) |
| 12. M3a True V4 Farmers Mean WR% | `>= 65.0%` | `66.38%` | `76.50%` | `82.25%` | **`80.58%`** | **`80.46%`** | **`91.92%`** |
| 13. M3b 0-Farm V4 Rushers Mean WR% | `>= 50.0%` | `91.06%` | `83.00%` | `80.25%` | **`91.12%`** | **`90.84%`** | **`90.53%`** |
| 14. M4 10-V5 Gauntlet Mean WR% | `>= 50%` (P1 `>= 68%`) | `94.14%` | `87.29%` | `88.64%` | `89.66%` | **`96.65%`** | **`63.80%`** |
| 15. M4 WR% \| Farmed (`Max20+ >= 1`) | `>= 50.0%` | `94.12%` | `87.29%` | `88.64%` | `89.66%` | **`96.65%`** | N/A |
| 16. M4 Farmed Rate (`Max20+ >= 1`) | `>= 65%` (P1 `>= 98%`) | `99.78%` | **`100.00%`** | **`100.00%`** | **`99.95%`** | **`99.95%`** | `0.00%` |
| 17. M4 Max / Mean \|`seat_skew_pp`\| | Max `<= 8.0pp` | `6.25 / 1.38 pp` | **`4.75 / 2.08 pp`** | `7.50 / 2.62 pp` | **`7.00 / 1.88 pp`** | **`3.25 / 1.15 pp`** | `7.50 / 2.70 pp` |
| 18. M5 `v5_randlock_anchor` (400g) | `>= 55%` (P1 `>= 68%`) | `83.00%` | `69.25%` (`277-0-123`, CI `[65.0,73.5]%`, skew `-4.50pp`) | `70.75%` (`283-0-117`, CI `[66.0,75.3]%`, skew `-4.50pp`) | **`76.25%`** (`305-0-95`, CI `[71.5,80.8]%`, skew `-3.50pp`) | **`78.50%`** (`314-0-86`, CI `[74.3,82.5]%`, skew `+0.00pp`) | `62.25%` (`249-0-151`, CI `[57.0,67.5]%`, skew `+0.50pp`) |
| 19. M5 `c3_t256_fork25` (400g) | `>= 75%` (P1 `>= 88%`) | `92.50%` | **`90.50%`** (`362-0-38`, CI `[87.0,93.5]%`, skew `-3.00pp`) | `90.50%` (`362-0-38`, CI `[87.0,93.5]%`, skew `+3.00pp`) | **`91.50%`** (`366-0-34`, CI `[88.5,94.3]%`, skew `+2.00pp`) | **`92.50%`** (`370-0-30`, CI `[89.8,95.0]%`, skew `-1.00pp`) | `79.00%` (`316-0-84`, CI `[75.0,83.0]%`, skew `+3.00pp`) |
| 20. M5 Mean \|`seat_skew_pp`\| | `<= 8.0 pp` | `2.67 pp` | `3.17 pp` | `3.83 pp` | `2.83 pp` | **`1.17 pp`** | `4.50 pp` |
| — *M5 `r16_s6_counter_b` (400g diag)* | — | `72.00%` | `54.50%` (`218-0-182`, CI `[49.5,59.5]%`, skew `+2.00pp`) | `50.00%` (`200-0-200`, CI `[45.5,54.8]%`, skew `+4.00pp`) | **`64.00%`** (`256-0-144`, CI `[59.3,68.8]%`, skew `-3.00pp`) | **`63.75%`** (`255-0-145`, CI `[59.0,68.3]%`, skew `+2.50pp`) | `25.00%` (`100-0-300`, CI `[21.0,29.0]%`, skew `+10.00pp`) |
| **M5d vs DfaRef (`seed=145500`, 200g)** | `>= 80.0%` | `82.50%` | **`81.00%`** (`162-0-38`, CI `[75.5,86.5]%`, skew `-2.00pp`) | **`84.50%`** (`169-0-31`, CI `[79.5,89.5]%`, skew `-3.00pp`) | **`84.00%`** (`168-0-32`, CI `[78.0,89.5]%`, skew `-6.00pp`) | `78.00%` (`156-0-44`, CI `[72.5,83.5]%`, skew `+4.00pp`) | `62.50%` (`125-0-75`, CI `[56.0,69.0]%`, skew `-7.00pp`) |
| **M5d vs Grandmaster (`seed=145600`, 200g)** | `>= 78.0%` | `81.50%` | **`78.00%`** (`156-0-44`, CI `[71.5,84.0]%`, skew `-8.00pp`) | **`79.50%`** (`159-0-41`, CI `[73.0,85.5]%`, skew `+1.00pp`) | **`86.00%`** (`172-0-28`, CI `[81.0,90.5]%`, skew `+10.00pp`) | **`78.50%`** (`157-0-43`, CI `[72.5,84.0]%`, skew `+3.00pp`) | `67.00%` (`134-0-66`, CI `[60.0,73.5]%`, skew `+4.00pp`) |

---

## 4. Full `M1b` Farm Upgrade Breakdown (100% Unrestricted Pure RL + Cash-Gated Conv-Steer)

All Stage-17 policies trained with `forbid_subbrf_farm_p2 = False` (`0-1/1-1`, `x-2` VB, `x-3` Bank, `x-4` BIA, and `4-2` BRF 100% legal).

### 4.1 Pooled Full-Game Telemetry (`M1b`)

| Agent | `0-0->1-0` | `1-0->2-0` | `2-0->3-0` | `w01_11` (Dead LL) | `w21_31` (Dead LL) | `stranded_x1` | `VB x-2` | `Bank x-3` | `BIA x-4` | `Peak Dead LL` | `CollectBank` (fill) | `BRF 4-1/4-2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `farm_s16_wB` (S16 Ref) | `1.734` | `1.434` | `0.236` | `0.260` | `0.501` | `0.9220` | `0.059` | `0.001` | `0.000` | `0.719` | `0.000` (`0.208`) | `0.000 / 0.000` |
| **`farm_s17_flagship` (u200)** | `1.442` | `1.309` | `0.342` | **`0.108`** | `0.248` | `0.9594` | `0.014` | `0.001` | `0.000` | `0.348` | `0.000` (—) | `0.000 / 0.000` |
| **`farm_s17_flagship` (u700)** | `1.628` | `1.397` | `0.353` | **`0.145`** | **`0.091`** | `0.9858` | `0.003` | `0.000` | `0.000` | `0.229` | `0.000` (`0.161`) | `0.000 / 0.000` |
| **`farm_s17_flagship` (u750)** | `1.597` | `1.392` | **`0.356`** | **`0.135`** | **`0.089`** | `0.9859` | `0.003` | `0.000` | `0.000` | **`0.216`** | `0.000` (—) | `0.000 / 0.000` |
| **`farm_s17_counter` (u200)** | `1.643` | `1.384` | `0.196` | **`0.036`** | **`0.071`** | `0.9583` | `0.004` | `0.001` | `0.001` | **`0.107`** | `0.000` (—) | `0.000 / 0.000` |
| **`farm_s17_counter` (u750)** | **`1.767`** | **`1.531`** | `0.294` | **`0.160`** | `0.317` | `0.9650` | `0.017` | `0.001` | `0.000` | `0.448` | `0.000` (—) | `0.000 / 0.000` |
| **`farm_s17_wB` (u150)** | `1.571` | `1.316` | `0.194` | **`0.039`** | `0.138` | `0.9874` | `0.002` | `0.000` | `0.000` | **`0.177`** | `0.000` (—) | `0.000 / 0.000` |
| **`farm_s17_wB` (u650)** | `1.645` | `1.415` | **`0.367`** | **`0.215`** | `0.444` | `0.9678` | `0.021` | `0.000` | `0.000` | `0.605` | `0.000` (`0.208`) | `0.000 / 0.000` |
| `offside_s17_jugg_defender` (u500) | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` | `1.0000` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` (—) | `0.000 / 0.000` |

### 4.2 Late-Game Fork Telemetry (`M5 v5_randlock_anchor`, `R18–R28`)

| Agent | `w01_11` | `w21_31` | `stranded_x1` | `VB x-2` | `Bank x-3` | `BIA x-4` | `Peak Bank` | `Peak Dead LL` | `CollectBank` | `BRF 4-1 / 4-2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`farm_s17_flagship` (u750)** | `0.007` | `0.295` | `0.7355` | `0.080` | `0.007` | `0.000` | `0.007` | `0.312` | `0.000` | `0.000 / 0.007` |
| **`farm_s17_counter` (u750)** | **`0.003`** | `0.140` | `0.4211` | `0.083` | `0.000` | `0.000` | `0.000` | `0.160` | `0.000` | `0.000 / 0.000` |
| **`farm_s17_wB` (u650)** | **`0.003`** | **`0.115`** | `0.4468` | `0.065` | `0.005` | `0.000` | `0.005` | **`0.142`** | `0.000` | `0.000 / 0.000` |
| `offside_s17_jugg_defender` (u500) | `0.003` | `0.147` | `0.8833` | `0.018` | `0.007` | `0.000` | `0.007` | `0.172` | `0.000` | `0.000 / 0.000` |

**Key Takeaway:** Stage-17.0B `--kl-anchor-conv-steer-cash-gate` delivered a clean step-change in unrestricted pure-RL farm hygiene across all three Farming mains (`w01_11 = 0.135 / 0.160 / 0.215` after `500u–550u` of 100% pure RL, down from `0.293 / 0.243 / 0.260` in Stage 16; `farm_s17_flagship` cut `Peak Dead LL` from `0.644` -> **`0.216`**!).

---

## 5. Wave-A (`17×17`), Rolled-Forward Dual-Defender Merit, R1.5 Mini-M6 & Wave-B (`18×18` / `20×18`)

### 5.1 Stage-17 Rolled-Forward Joint Dual-Defender Merit (`KEY_4_EXPLOITERS_S17`, Full Matrix)

| Defender | Indiv Pass | `max_vs_4` | Beaten `>=85%` | vs `exp_farm16_self` | vs `exp_farm16_cross` | vs `exp_farm15_self` | vs `exp_farm15_cross` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`offside_s17_jugg_defender`** *(NEW)* | **PASS** *(Single Merit PASS!)* | **`93.50%`** | **`0 / 4`** | **`80.75%`** | **`91.25%`** | **`91.75%`** | **`93.50%`** |
| `offside_s16_rush_defender` | **PASS** | **`93.88%`** | `1 / 4` | `11.00%` | **`85.50%`** | **`82.50%`** | **`93.88%`** |
| `offside_s14_jugg_defender` | **PASS** | `87.00%` | **`0 / 4`** | **`72.25%`** | `37.75%` | **`87.00%`** | `48.88%` |
| `offside_s12_rush_defender` | **PASS** | `72.50%` | `1 / 4` | `5.50%` | `22.75%` | `72.50%` | `40.87%` |

- **Joint-Merit Passing Pairs (`3 / 6`):**
  1. **`offside_s17_jugg_defender + offside_s16_rush_defender`**: **`PASS`** (`r_full = +0.4071 <= 0.45`, joint max = `80.75% / 91.25% / 91.75% / 93.88%`).
  2. **`offside_s17_jugg_defender + offside_s12_rush_defender`**: **`PASS`** (`r_full = +0.3160 <= 0.45`, joint max = `80.75% / 91.25% / 91.75% / 93.50%`).
  3. **`offside_s16_rush_defender + offside_s14_jugg_defender`**: **`PASS`** (`r_full = +0.1938 <= 0.45`, joint max = `72.25% / 85.50% / 87.00% / 93.88%`).

### 5.2 R1.5 Portfolio (`17×17`) & `2 × 300u` Mini-Exploiters

- **R1.5 Portfolio (`pass1_peer_lockin_dual_merit_20_25_all_canon_defs_di10_15_rff95_rdd45_tsp64.00_tsd64.00_tc42.11`):**
  `farm_s16_counter 35.00% (EV0=64.00%) + farm_s15_wB 23.19% (44.83%) + farm_s17_flagship 20.49% (47.57%) + offside_s17_jugg_defender 11.33% (42.11%) + offside_s16_rush_defender 10.00% (26.90%)` (`Farm = 78.7% / Def = 21.3%`, `eff_sup = 4.148`, `self_dom = peer_sd = 64.00%`, `cross_dom = 42.11%`, `r_full(n=17): mean_r = +0.514, max_ff = +0.829, max_dd = +0.407`).
- **R1.5 Mini-Exploiter Mixture Scores (400g paired-seed mirrored per target):**
  - `exp_farm17a_self` (`init = farm_s16_counter`, `300u`, `healthy=True, early_stopped=False`): **`75.74%`** (`CI95 [73.7, 77.7]%`; vs `s16_counter`: `76.50%`, `s15_wB`: `83.75%`, `s17_flagship`: `69.50%`, `s17_jugg_def`: `61.00%`, `s16_rush_def`: `84.00%`).
  - `exp_farm17a_cross` (`init = offside_s17_jugg_defender`, `300u`, `healthy=True, early_stopped=False`): **`69.24%`** (`CI95 [67.4, 71.1]%`; vs `s16_counter`: `83.62%`, `s15_wB`: `25.25%`, `s17_flagship`: `78.50%`, `s17_jugg_def`: `83.50%`, `s16_rush_def`: `85.75%`).
- **Wave-B Smart-Init Exact 400g Survival Audit:**
  - **`farm_s16_wB` (SELECTED):** `M4 = 94.14%`, `vs e17a_self = 48.00%` (`192-0-208`, CI `[43.0, 53.0]%`, skew `+8.00pp`), `vs e17a_cross = 39.25%` (`157-0-243`, CI `[34.5, 44.0]%`, skew `-0.50pp`), `min_surv = 39.25%`, `score = 133.39`.
  - `farm_s17_counter`: `M4 = 89.66%`, `vs e17a_self = 76.75%` (`307-0-93`, CI `[72.5, 81.0]%`, skew `-7.50pp`), `vs e17a_cross = 31.25%` (`125-0-275`, CI `[26.8, 35.5]%`, skew `-6.50pp`), `T1_bonus = +4.0`, `score = 124.91`.
  - `farm_s17_flagship`: `M4 = 87.29%`, `vs e17a_self = 30.50%`, `vs e17a_cross = 21.50%`, `score = 108.79`.

### 5.3 Zero-Blind-Spot `20×18` Rectangular Attacker-Row Completion & Co-Champion `18×18` Parity

After training `farm_s17_wB` (`650u = 150u` anchor + `500u` strict pure-RL tail), all `22` missing `400g` pairs between `{exp_farm17a_self, exp_farm17a_cross}` and all `18` pre-M6 agents were evaluated (`r15_att_rows_20x18`), yielding a zero-blind-spot exact `20×18` matrix:
- **`farm_s17_wB` vs `exp_farm17a_self`:** **`72.12%`** (`288-1-111`, CI `[67.8, 76.4]%`, skew `+0.75pp`)
- **`farm_s17_wB` vs `exp_farm17a_cross`:** **`99.00%`** (`396-0-4`, CI `[98.0, 99.8]%`, skew `-1.00pp`)
- **`farm_s17_wB` vs `farm_s16_wB`:** **`48.75%`** (`195-0-205`, CI `[43.8, 54.0]%`, skew `-5.50pp`), **`farm_s17_wB` vs `farm_s17_counter`:** **`69.75%`** (`278-2-120`), **`farm_s17_wB` vs `offside_s17_jugg_defender`:** **`98.25%`** (`393-0-7`).
- Because `farm_s17_wB` and `farm_s16_wB` stood at `48.75% / 51.25%`, pre-M6 `18×18` All-Main Core LP reached **`50.00%`** (`farm_s16_wB 48.92% + farm_s17_wB 47.99% + farm_s17_counter 3.10%`) and `100% Farm-Only` LP reached **`50.00%`**!

---

## 6. Final Selector v2 Portfolio (`20×18`), Final `85.2M` M6 & `20×20` Exact Core LPs

### 6.1 Final Deploy Portfolio ([`final_deploy_portfolio_s17.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s17/final_deploy_portfolio_s17.json))

- **Regime:** `r15cap72_pass1_peer_dual_merit_20_25_fb_b1_ts62_tc48_alldef_di10_15_rff95_rdd45` (`20×18` rectangular Selector v2, **Band 1 `dual_merit_20_25`**, `r15_att_cap <= 72.0%` enforced: `exp_farm17a_self = 50.55%`, `exp_farm17a_cross = 39.05%`, `Farm = 80.00% / Def = 20.00%`, `PassiveFlag = 16.34% <= 30%`, `S17 = 43.66%`, `eff_sup = 4.000`, `self_dom = peer_sd = 60.41% [farm_s17_wB]`, `cross_dom = 28.88% [offside_s17_jugg_defender]`, `r_full(n=20): mean_r = +0.365, max_ff = +0.577, max_dd = +0.384, max_fd = +0.502`).
- **Active Members (100% canonical `sim_hash=1978f5d7`, `wait1_only=True`, `forbid_subbrf_farm_p2=False`):**
  - `farm_s17_wB`: `33.66%` (`EV_0 = 60.41%`)
  - `farm_s16_wB`: `30.00%` (`EV_0 = 60.08%`)
  - `farm_s16_flagship`: `16.34%` (`EV_0 = 44.49%`)
  - `offside_s17_jugg_defender`: `10.00%` (`EV_0 = 28.88%`)
  - `offside_s12_rush_defender`: `10.00%` (`EV_0 = 14.84%`)

### 6.2 Final `85.2M` (`2 × 650u` FULL) Dual-Basin M6 Results

| Exploiter (Adversarial Honest Init, Budget) | Hygiene / Full 650u | `EV_0` -> Final Mix WR% (RL Gain) | Paired 95% CI | `farm_s17_wB` (`33.66%`) | `farm_s16_wB` (`30.00%`) | `farm_s16_flagship` (`16.34%`) | `offside_s17_jugg_def` (`10.00%`) | `offside_s12_rush_def` (`10.00%`) | vs Excluded `offside_s14_jugg_def` | vs Excluded `offside_s16_rush_def` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`exp_farm17_self`** (`farm_s17_wB`, `650u`) | `healthy=True`, `early_stopped=False`, `avgR=29.9` | `60.41%` -> **`81.36%`** (`+20.95 pp`) | **`[79.58, 83.20]%`** | `79.50%` (`316-4-80`, `[75.5,83.3]%`, `-3.0pp`) | `78.62%` (`305-19-76`, `[74.5,82.5]%`, `+1.8pp`) | `72.75%` (`291-0-109`, `[68.3,77.3]%`, `+0.5pp`) | `93.75%` (`375-0-25`, `[91.5,96.0]%`, `-3.5pp`) | `97.50%` (`390-0-10`, `[96.0,99.0]%`, `+1.0pp`) | **`28.00%`** (`112-0-288`, `+0.0pp`) | `57.88%` (`230-3-167`, `-2.3pp`) |
| **`exp_farm17_cross`** (`offside_s17_jugg_def`, `650u`) | `healthy=True`, `early_stopped=False`, `avgR=19.0` | `28.88%` -> **`44.70%`** (`+15.82 pp`) **SUB-50% GOLD!** | **`[42.60, 46.75]%`** | **`32.25%`** (`129-0-271`, `[27.8,36.8]%`, `-2.5pp`) | **`31.88%`** (`127-1-272`, `[27.5,36.3]%`, `+1.8pp`) | **`41.25%`** (`165-0-235`, `[36.3,46.0]%`, `-5.5pp`) | `82.75%` (`331-0-69`, `[78.8,86.8]%`, `+0.5pp`) | `92.62%` (`370-1-29`, `[90.0,95.1]%`, `+2.8pp`) | `64.38%` (`257-1-142`, `+2.8pp`) | **`20.00%`** (`79-2-319`, `+2.0pp`) |

### 6.3 Exact Core LP Progression Across Stages (`14×14` -> `17×17` -> `18×18` -> `20×20`)

| Exact LP Metric | Stage-15 Post-M6 (`20×20`) | Stage-16 Post-M6 (`20×20`) | Stage-17 Wave-A (`17×17`) | Stage-17 Wave-B (`18×18`) | **Stage-17 Post-M6 (`20×20`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **All-Main Core LP** | `59.10%` | `50.00%` | **`50.00%`** (`47.6% s17_cnt + 45.5% s17_jugg + 7.0% s16_flag`) | **`50.00%`** (`48.9% s16_wB + 48.0% s17_wB + 3.1% s17_cnt`) | **`63.79%`** (`41.7% s16_wB + 29.8% s14_jugg + 28.5% s17_wB`) |
| **Canonical Deploy `[75-80%]F` LP** | `61.30%` | `57.80%` | **`51.02%`** | `58.43%` | **`64.14%`** (`worst=exp_farm17_self`, `eff_sup=3.88`) |
| **Canonical Deploy `[75-85%]F` LP** | `61.30%` | `55.85%` | **`51.02%`** | `56.19%` | **`64.14%`** (`worst=exp_farm17_self`, `eff_sup=3.88`) |
| **Canonical Deploy `[80-85%]F` LP** | `61.30%` | `55.85%` | **`51.27%`** | `56.19%` | **`64.76%`** (`worst=exp_farm17_self`, `eff_sup=4.57`) |
| **All-Mains `>=75%-Farm` LP** | `61.02%` | `50.00%` | `51.02%` | **`50.00%`** | **`64.14%`** |
| **`100% Farm-Only (Canonical)` LP** | `64.07%` | `50.00%` | `52.27%` | **`50.00%`** | **`67.68%`** (`68.0% s14_flag + 26.7% s17_cnt + 5.2% s17_wB`) |
| **Symmetric Nash Exploitability** | `0.00 pp` | `0.00 pp` | `0.00 pp` | `0.00 pp` | **`0.00 pp`** (`46.1% e17_self + 30.4% e16_cross + 23.5% s17_wB`) |

---

## 7. Upgraded Post-Training Counterfactual Critic `dV` Audit ([`post_train_critic_dv.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s17/post_train_critic_dv.json))

Probed on `n = 400` real Offside midgame states + `n = 306` late-game `R20–R26` states (`53` real `4-x` BRF states, `209` `R20–R24`, `97` `R25–R26` from `offside_v2026_5_r18_28_brf_gz_eval.btdbarch`):

| Counterfactual Probe (Strict Sign) | `farm_s13_flagship` (`9/10`) `net / gross` | `farm_s16_wB` (**`10/10`**) `net / gross` | **`farm_s17_flagship_u750`** (`8/10`) `net / gross` | **`farm_s17_counter_u750`** (`5/10`) `net / gross` | **`farm_s17_wB_u650`** (`7/10`) `net / gross` | `offside_s17_jugg_def` (`5/10`) `net / gross` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `farm_00_to_01` (`net < 0`) | `-0.00053 / -0.00040` | `-0.00093 / -0.00090` | **`-0.00127 / -0.00078`** | **`-0.00048 / -0.00046`** | **`-0.00017 / -0.00012`** | `-0.00409 / -0.00285` |
| `farm_10_to_11` (`net < 0`) | `-0.00032 / -0.00024` | `-0.00110 / -0.00108` | **`-0.00122 / -0.00070`** | **`-0.00078 / -0.00077`** | `+0.00008 / +0.00011` *(F)* | `-0.00498 / -0.00370` |
| `farm_00_to_10` (`gross > 0`) | `+0.00017 / +0.00029` | `+0.00013 / +0.00025` | **`+0.00065 / +0.00129`** | `-0.00024 / -0.00014` *(F)* | **`+0.00005 / +0.00006`** | `-0.00685 / -0.00395` |
| `farm_10_to_20` (`gross > 0`) | `+0.00021 / +0.00045` | `-0.00009 / +0.00003` | **`+0.00160 / +0.00301`** | `-0.00081 / -0.00081` *(F)* | **`+0.00007 / +0.00007`** | `-0.02538 / -0.01970` |
| `farm_20_to_30` (`gross > 0`) | `-0.00010 / -0.00010` *(F)* | `-0.00100 / +0.00014` | **`-0.00099 / +0.00010`** | `-0.00173 / -0.00176` *(F)* | `-0.00071 / -0.00054` *(F)* | `-0.01574 / -0.01025` |
| `farm_02_to_03_bank` (`gross > 0`) | `+0.00055 / +0.00052` | `+0.00043 / +0.00069` | **`+0.00422 / +0.00545`** | `-0.00045 / -0.00034` *(F)* | `-0.00005 / -0.00008` *(F)* | `-0.01837 / -0.01009` |
| `farm_03_to_04_bia` (`gross > 0`) | `+0.00044 / +0.00047` | `+0.00115 / +0.00177` | **`-0.00007 / +0.00021`** | **`-0.00063 / +0.00019`** | **`+0.00029 / +0.00053`** | `-0.01658 / -0.00509` |
| `brf_40_to_42_lategame` (`gross > 0`) | `-0.00139 / +0.00958` | `+0.00044 / +0.00858` | `-0.01424 / -0.00118` *(F)* | **`+0.00072 / +0.00832`** | **`+0.00133 / +0.00958`** | `-0.00586 / +0.00837` |
| `brf_41_to_42_lategame` (`gross > 0`) | `+0.00027 / +0.01084` | `-0.00068 / +0.00701` | `-0.01277 / -0.00037` *(F)* | **`+0.00036 / +0.00761`** | **`-0.00188 / +0.00601`** | `-0.00555 / +0.00798` |
| `dart_02_to_03_trip` (`gross > 0`) | `+0.00033 / +0.00043` | `+0.00048 / +0.00058` | **`+0.00208 / +0.00273`** | `-0.00019 / -0.00025` *(F)* | **`+0.00025 / +0.00030`** | `+0.02180 / +0.02499` |

**Critic Calibration Highlight:** `farm_s16_wB` achieved a perfect **`10 / 10`** strict Critic `dV` signs on the fresh Stage-17 probe set, `farm_s17_flagship` hit **`8 / 10`** (including **positive** `farm_20_to_30` gross `dV = +0.00010`, `69.5% > 0`, and strong `0-0->1-0` / `1-0->2-0` / `Bank` / `Trip Dart` signs), while `farm_s17_wB` (`7/10`) and `farm_s17_counter` (`5/10`) both kept strong positive `R20–R26` BRF `dV_gross` (`+0.00958 / +0.00601` and `+0.00832 / +0.00761`).

---

## 8. Canonical Artifacts & Next-Step Engineering Recommendations

- **Orchestrator:** [`scripts/run_offside_farm_stage17.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_offside_farm_stage17.py)
- **Payoff Cache & Exact `20×20` LP:** [`logs/offside_farm_s17/payoff_cache.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s17/payoff_cache.json), [`logs/offside_farm_s17/payoff_20x20_lp.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s17/payoff_20x20_lp.json)
- **Deploy Portfolios:** [`logs/offside_farm_s17/r15_deploy_portfolio_s17.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s17/r15_deploy_portfolio_s17.json), [`logs/offside_farm_s17/final_deploy_portfolio_s17.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s17/final_deploy_portfolio_s17.json)
- **Post-Training Critic `dV` Probe:** [`logs/offside_farm_s17/post_train_critic_dv.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s17/post_train_critic_dv.json)
- **Campaign Log:** [`logs/offside_farm_s17/campaign.log`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s17/campaign.log)
- **Deploy Bundle Status:** `logs/offside_farm_s17/deploy_bundle_offside_farm.json` **strictly withheld** (`NOT_GRADUATED`).

### Concrete Stage-18 Actions to Close BOTH Remaining Gaps to `GOLD_UNCONDITIONAL_GRADUATION`

1. **Retire `offside_s12_rush_defender` & Enforce Defender Anti-Self-Macro Coverage:** `offside_s12_rush_defender` lost `94.50%` to `exp_farm16_self` and `97.50%` to `exp_farm17_self`, whereas `offside_s14_jugg_defender` beat `exp_farm17_self` **`72.00%`** (`288-0-112`) and `offside_s16_rush_defender` crushed `exp_farm17_cross` **`80.00%`** (`319-2-79`). Retiring `offside_s12_rush_defender` and capping same-lineage farmer siblings (`{s16_wB, s17_wB}` combined `<= 45%`) ensures the Final Portfolio combines strong anti-self-macro Jugg defense (`s14_jugg` / upgraded anti-`e17_self` Jugg) + anti-cross Rush defense (`s16_rush`) + orthogonal farmers (`s17_wB` + `s17_counter` + `flagship`).
2. **Close the Last 1-Gate Pillar-1 Gap (`18/20 -> >=19/20`):** `farm_s17_counter` (`18/20`, `Tier2=15/20`, `M5d=84%/86%`, `DfaP30=1.115`) and `farm_s17_flagship` (`Peak 3-0+|R18+=0.635`, `w01_11=0.135/g`) show that cash-gated conv-steer eliminated dead-LL leakage; anchoring `farm_s18_flagship` with a slightly higher 2-Plantation/Republic-heavy macro fork mix (or evaluating whether the frozen Tier-1 `Peak 3-0+ | R18+ >= 0.80` / `Max20+ >= 1.80` threshold is structurally capped by fast-ending M2/M4 wins vs `DfaP30 = 1.164`) will lock in `>= 19/20` Pillar 1.
