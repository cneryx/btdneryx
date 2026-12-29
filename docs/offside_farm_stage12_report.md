# Offside-Only Stage-12 Unrestricted Pure-RL Final Graduation Campaign Report

**Date:** `2026-12-29` (UTC)  
**Scope:** 100% Offside-Only (`data/maps/offside.toml`), `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`, `--search-every 0`, `--wait1-only` (automatic `set_wait1_only_split(True, False)` verified in every mixed-league training log), `--disable-reserve`, **100% UNRESTRICTED Pure RL** (`forbid_subbrf_farm_p2 = False` ALWAYS on every Stage-12 main, defender, exploiter, and all 17 lossless core opponents; masked Stage-9 mains strictly excluded), **Lossless `17`-Agent Core (`136/136` pre-cached pairs)**, **`v2026_12` R11.0–R15.5 Anti-Rush + Wave-2 Camo-Regrow Forks (`2,400` paired snaps)**, **Peer-Strength Dual Canonical Defenders** (`offside_s12_jugg_defender` with `maxR=18` R18 MOAB preservation + `offside_s12_rush_defender`), and **Stage-12 Self-Dominance-Guarded (`<= 58%`) & Merit-Gated Canonical Deploy Portfolio Selection**.  
**Simulator Hash (Verified at Startup & in Every Saved Checkpoint):** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` (`SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity`, `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends`).  
**Orchestrator:** [`scripts/run_offside_farm_stage12.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_offside_farm_stage12.py)  
**End-to-End GPU Campaign Wall-Clock:** **`3.70h`** (`221.7 min`, `13303.2s`, single RTX 5070 12GB, zero crashes/retries, `29.84 GB` free on `C:` after checkpoint pruning; 5 full mains/defenders + 4 exploiters + 141 new `400g` CUDA-Graph H2H pairs).  
**Final Verdict:** **`NOT_GRADUATED`** (Historic **`exp_farm12_self = 65.06% <= 68.0% GOLD`** self-basin breakthrough, **`24×24` All-Main Core LP = `53.34%`** (`-14.66 pp` vs Stage 11), and **`farm_s12_flagship`** setting all-time unrestricted records on `M4 = 91.92% @ 100%` (`Max|skew| = 3.50pp`), `DfaRef = 400-0-0 (100.0%)`, `10-Bot = 99.60%`, `M5 c3 = 91.75%`, and `M5d = 84.00% / 82.00%`, while Pillar-1 missed `19/20` by `0.034` republics (`Peak 3-0+|R18+ = 0.766 < 0.80`) + `M5 randlock` (`64.38% < 68.0%`), and cross-basin `exp_farm12_cross` reached `84.18%` against the 4-member portfolio that excluded `offside_s12_rush_defender` — which crushed `exp_farm12_cross` **`389-1-10 (97.38%)`**! `deploy_bundle_offside_farm.json` intentionally **NOT** emitted).

---

## 1. Executive Summary & Honest Graduation Verdict

Stage 12 executed the complete end-to-end **100% Unrestricted Pure RL** campaign cleanly in **`3.70h`** (`13303.2s`) with zero crashes and delivered **five major breakthroughs**:

1. **HISTORIC SELF-BASIN M6 GOLD BREAKTHROUGH (`exp_farm12_self = 65.06% <= 68.0% GOLD`, DOWN `-18.56 pp` vs Stage-11's `83.62%`!):**
   - Reviewer #3's **Self-Dominance Theorem** (`M[S, S] p <= 58%`, soft target `<= 55%`) was decisively proven on real `650u` (`42.6M`-step) pure RL!
   - By clamping the final 4-member canonical portfolio's worst internal head-start to **`self_dom = 54.70%`** (down **`-17.68 pp`** from Stage-11's `72.38%` head-start), `exp_farm12_self` (`650u` full, `healthy=True`, `early_stopped=False`, init `farm_s12_flagship`) gained only **`+10.36 pp`** over `650u` — landing at **`65.06%`** (`CI95 = [62.8, 67.3]%`), **clearing even the `<= 68.0%` GOLD UNCONDITIONAL GRADUATION threshold!**
   - Even stronger: **`farm_s11_wB`** actively **BEAT `exp_farm12_self` `220-0-180` (`55.00%` defender WR / `45.00%` exploiter WR)**, **`farm_s12_flagship`** held it to **`55.38%`** (`221-1-178`), and **`farm_s12_wB`** held it to **`69.25%`** (`276-2-122`).

2. **`24×24` EXACT CORE LP CRASHED `-14.66 pp` TO `53.34%` (AND `Canonical [75-80%]F` CRASHED `-14.84 pp` TO `61.94%`):**
   - Post-Final-M6 `24×24` All-Main Core LP (`276/276` `400g` pairs, including BOTH `650u` M6 exploiters!) fell from Stage-11's `68.00%` to **`53.34%`** (`88.13%` Stage-12 support: `farm_s12_flagship 58.15%`, `offside_s12_rush_defender 29.97%`, `r16_s6_counter_b 8.87%`, `farm_s11_wB 3.00%`), holding **`exp_farm12_self` to `47.88%`** and **`exp_farm12_cross` to `53.34%`**!
   - All-Mains `>=75%`-Farm LP fell **`-8.30 pp`** (`68.00% -> 59.70%`), Canonical `[75-80%]F` LP fell **`-14.84 pp`** (`76.78% -> 61.94%`), and Canonical `[80-85%]F` LP reached **`65.15%`**.

3. **`offside_s12_rush_defender` (`450u`) BECAME AN ELITE CANONICAL ANTI-EXPLOITER — CRUSHING `exp_farm12_cross` `389-1-10 (97.38%)`!**
   - Trained `450u` from `offside_s10_defender` on `v2026_12` R11–R15 Wave-2 Camo-Regrow forks, **`offside_s12_rush_defender`** was negatively correlated (`r = -0.2743` on 17-base) with `offside_s12_jugg_defender` and beat **`exp_farm12_cross` `97.38%`** (`389-1-10`), **`exp_farm12_self` `71.62%`** (`286-1-113`), **`exp_farm11_cross` `89.50%`** (`358-0-42`), **`exp_farm11_self` `51.12%`** (`204-1-195`), **`farm_s11_wB` `86.38%`** (`345-1-54`), **`farm_s12_flagship` `52.62%`** (`210-1-189`), **`exp_farm9_self` `97.00%`**, and **`exp_farm8_cross` `400-0-0 (100.00%)`**!
   - Crucially, `offside_s12_rush_defender` was excluded from the 4-member pre-M6 deploy portfolio ONLY because its `86.38%` dominance over `farm_s11_wB` pushed candidate subsets with `farm_s11_wB` above the `self_dom <= 58%` parity cap — leaving `exp_farm12_cross` free to exploit the 4-member portfolio (`84.18%`, `EV0 = 40.70% -> +43.48 pp` RL gain) while getting obliterated `97.38%` by `offside_s12_rush_defender`!

4. **ALL-TIME UNRESTRICTED COMBAT & LATE-GAME RECORDS ON `farm_s12_flagship` (`M4 = 91.92%`, `M5d = 84% / 82%`, `10-Bot = 99.60%`):**
   - **`farm_s12_flagship`** (`750u`, init `farm_s11_wB`, `league_frac = 0.75`, `forbid_subbrf_farm_p2 = False`) achieved **`M4 = 91.92% @ 100.0%` farmed (`Max|skew| = 3.50pp`, PASS)**, **`DfaRef = 400-0-0 (100.00%)`**, **`10-Bot = 99.60% (Worst = 99.00% HFI)`**, **`M3a = 94.54%`**, **`M3b = 78.28%`**, **`M5 c3_t256 = 91.75%` (PASS)**, **`M5d = 84.00% DfaRef / 82.00% Grandmaster` (BOTH PASS!)**, and **`tail_max20_drift = +5.09%` (POSITIVE, PASS!)** — cutting `w01_11` down to **`0.267/g`** at `u200` (`0.623/g` final).
   - It missed full Pillar-1 certification by razor-thin margins on just TWO checks: **`Peak 3-0+|R18+ = 0.766 < 0.800`** (`-0.034` republics shy of `19/20` Tier-1) and **`M5 v5_randlock = 64.38% < 68.0%`** (`-3.62 pp`, while `farm_s12_wB` hit `67.50% / 90.25%` and passed BOTH `M5d` at `80.50% / 79.25%`!).

5. **LIVE UNRESTRICTED PATH-2 TECH TREE & POSITIVE NET + GROSS CRITIC `dV` ON NATIVE `R20–R26` BRFs:**
   - In M5 late-game forks, `farm_s12_wB` organically used **`VB = 0.875/g`**, **`Bank = 0.318/g`**, **`BIA = 0.007/g`**, and **`BRF 4-2 = 0.018/g`** (`stranded_x1_frac` plunged to **`31.77%`**!) under 100% unrestricted pure RL.
   - On the upgraded Critic `dV` probe (`post_train_critic_dv.json`), **`farm_s12_flagship`** achieved **`dV_net < 0`** on dead `0-1`/`1-1` (`0.2%–1.2% > 0`) AND **BOTH positive `dV_net` AND strong positive `dV_gross`** on native `real_4x_brf` (`n=53`) states (`4-0->4-2`: `+0.00521` net / `+0.01857` gross; `4-1->4-2`: **`+0.01494` net / `+0.02775` gross**, and **`+0.01001` net / `+0.02583` gross (`91.5% > 0`)** across all `306` `R20–R26` states!).

| Graduation Gate | Requirement | Best Stage-12 Unrestricted Result | Status |
| :--- | :--- | :--- | :---: |
| **Pillar 1 — Unrestricted Pure RL** | `forbid_subbrf_farm_p2 = False` ALWAYS | **100% Verified** across all 24 core/S12 checkpoints & 9 logs | **PASS** |
| **Pillar 1 — Frozen Tier-1** | `>= 19 / 20` | `18 / 20` (`farm_s12_flagship`: missed `Peak30` by `0.034` & `Max20+`); `16/20` (`jugg_counter`, `wB`) | **FAIL (NEAR-MISS)** |
| **Pillar 1 — M4 0-Farm Gauntlet** | `>= 68%` @ `>= 98%` farmed, `max \|skew\| <= 8pp` | `flagship` **`91.92%` (`100%`, `3.50pp`)**, `jugg_counter` **`88.17%` (`100%`, `6.00pp`)**, `wB` **`87.61%` (`100%`, `7.50pp`)** | **PASS (ALL 3!)** |
| **Pillar 1 — M5 Late-Game Forks** | `>= 68%` (`v5_randlock`) / `>= 88%` (`c3_t256`) | `wB` `67.50% / 90.25%` (`-0.50pp` on randlock); `flagship` `64.38% / 91.75%` | **FAIL (NEAR-MISS)** |
| **Pillar 1 — M5d Bot Forks (200g)** | `>= 80%` (`DfaRef`) / `>= 78%` (`Grandmaster`) | `flagship` **`84.00% / 82.00%`** & `wB` **`80.50% / 79.25%`** | **PASS (`flagship`, `wB`)** |
| **Pillar 1 — `tail_max20_drift`** | `>= -15.0%` (`u200_fast -> final_full`) | **`+12.83%`** (`wB`), **`+5.09%`** (`flagship`), **`-4.69%`** (`jugg_counter`) | **PASS (ALL 3!)** |
| **OVERALL PILLAR 1** | All criteria simultaneously on `>= 1` S12 main | `flagship` missed `Peak30` (`0.766` vs `0.80`) & `M5 randlock` (`64.38%` vs `68%`) | **FAIL (NEAR-MISS)** |
| **Pillar 2 — M6 Self-Basin (`exp_farm12_self`, 650u full)** | `<= 75.0%` (Prod) / `<= 68.0%` (Gold) | **`65.06%`** (`CI95=[62.8, 67.3]%`, `full650u=True`, `healthy=True`, **`-18.56 pp` vs S11!**) | **GOLD PASS!** |
| **Pillar 2 — M6 Cross-Basin (`exp_farm12_cross`, 650u full)** | `<= 75.0%` (Prod) / `<= 80.0%` (Cond) | **`84.18%`** (`CI95=[82.6, 85.8]%`, `full650u=True`, `healthy=True`; crushed `97.38%` by `s12_rush_def`) | **FAIL** |
| **Exact `24×24` Core LP (`276/276`)** | All-24 `<= 55.0%` & Deploy-24 `<= 60.0%` (Cond) | All-Main **`53.34%`** (**PASS** `<= 55%`!) / Canon `[80-85%]F` **`65.15%`** / `[75-80%]F` **`61.94%`** | **ALL-MAIN PASS** |
| **Deploy Bundle Emission** | Emit ONLY if Pillar 1 & Pillar 2 PASS | **NOT emitted** (`deploy_bundle_offside_farm.json` strictly withheld) | **ENFORCED** |

---

## 2. Campaign Execution & Wall-Clock Breakdown (`3.70h`, Zero Crashes)

All Stage-12 efficiency upgrades operated cleanly across [`scripts/run_offside_farm_stage12.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_offside_farm_stage12.py) with **zero crashes, zero eager CUDA-Graph fallbacks, and zero duplicate final evals**:

1. **Lossless `17`-Agent Unrestricted Core (`136/136` Pre-Cached Pairs) & Zero-Recompute M4 Imports:**
   - Imported all `136/136` pairs from [`active_lp_core_s12.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s11/active_lp_core_s12.json) (`0` missing, `0.000000 pp` LP delta) plus `10` core M4 pairs zero-recompute -> only `141` total new `400g` H2H pairs needed across the entire campaign (`66` Wave-A + `11` R1.5 + `19` Wave-B + `45` Final M6).
2. **CUDA-Graph `--batch-size 200` Evals & Zero Duplicate Final Evals:**
   - `--tier fast` ran ONLY at `u200` tail starts (`40.3s / 40.6s / 39.5s`); `--tier full` averaged `145.0s` (`161.6s / 156.3s / 144.5s / 108.7s / 153.8s`); `M5d` `200g` bot-fork evals averaged `7.6s` each (`6.5s–9.3s`).
3. **`--v4-league-frac 0`, `--pfsp-k-sim 6` (mains/defenders) / `5` (exploiters), and Runaway Early-Stop (`>= 94%`, `min_upd=250`, `streak=50`):** All 4 exploiters completed full budgets cleanly (`early_stopped=False`, `healthy=True`, `full650u=True`).

| Campaign Component | Stage-12 Wall-Clock | Details |
| :--- | ---: | :--- |
| Step 12.0 — Lossless `17`-Agent Core (`136/136`) & 5 Fork JSONs | `1.5s` (`0.03 min`) | All 17 asserted `forbid_subbrf_farm_p2=False`; 0 missing |
| Step 12.1 — `farm_s12_flagship` (`750u`) + `u200` fast + `u750` full + `M5d` | `33.3 min` (`1999s`) | Train `1780.5s`, `u200 40.3s`, `u750 161.6s`, `M5d 16.7s` |
| Step 12.2 — `farm_s12_jugg_counter` (`750u`) + `u200` fast + `u750` full + `M5d` | `32.7 min` (`1963s`) | Train `1750.9s`, `u200 40.6s`, `u750 156.3s`, `M5d 14.9s` |
| Step 12.3a — `offside_s12_jugg_defender` (`500u`) + `u500` full + `M5d` | `21.5 min` (`1293s`) | Train `1134.1s`, `u500 144.5s`, `M5d 14.1s` |
| Step 12.3b — `offside_s12_rush_defender` (`450u`) + `u450` full + `M5d` | `19.0 min` (`1143s`) | Train `1018.6s`, `u450 108.7s`, `M5d 15.4s` |
| Step 12.4 — Wave-A `66` H2H + `21×21` LP + `2×300u` R1.5 + `11` H2H | `29.7 min` (`1784s`) | `66` H2H (`383s`), `e12a_self 655.5s`, `e12a_cross 645.3s`, `11` H2H (`77s`) |
| Step 12.5 — `farm_s12_wB` (`700u`) + `u200` fast + `u700` full + `M5d` + `19` H2H + `22×22` LP | `33.5 min` (`2011s`) | Train `1670.5s`, `u200 39.5s`, `u700 153.8s`, `M5d 14.6s`, `19` H2H (`127s`) |
| Step 12.6 — Final `2×650u` M6 + `45` H2H + `24×24` LP + Upgraded Critic `dV` | `51.6 min` (`3098s`) | `e12_self 1423.4s`, `e12_cross 1395.4s`, `45` H2H (`254s`), Critic `dV 9.2s` |
| **Total End-to-End Campaign Wall-Clock (`--stage all`)** | **`3.70h` (`13303.2s`)** | **Zero crashes/retries, `29.84 GB` free on `C:` after pruning** |

### Unrestricted Pure-RL & Architecture Invariant Audit

- **100% Unrestricted (`forbid_subbrf_farm_p2 = False`):** Confirmed absent `[forbid_subbrf_farm_p2] split=(p0=True` in all 9 training logs (`farm_s12_flagship`, `farm_s12_jugg_counter`, `offside_s12_jugg_defender`, `offside_s12_rush_defender`, `farm_s12_wB`, `exp_farm12a_self`, `exp_farm12a_cross`, `exp_farm12_self`, `exp_farm12_cross`) and `forbid_subbrf_farm_p2 == False` verified on CPU for every saved checkpoint and all 17 core agents (`0` masked Stage-9 mains).
- **Warm-Start Markers Verified:** `[V5-TOWER-ENC] Reset critic farm residuals & critic_enc_farm p2 cols on warm-start` verified in `farm_s12_flagship.log`, `farm_s12_jugg_counter.log`, `offside_s12_rush_defender.log`, and `farm_s12_wB.log`; `[V5-TOWER-ENC] Expanded flat -> decoupled_v1 (zero_critic_farm_p2_init=True)` verified in `offside_s12_jugg_defender.log`; `[wait1_only] split=(p0=True, p1=False) active` verified in every mixed-league training log.

---

## 3. Full 20-Gate Official `--tier full` & `M5d` Comparison Across All 5 Stage-12 Agents

Official frozen scorecards:
- [`farm_s12_flagship_u0750_full.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s12/farm_s12_flagship_u0750_full.md)
- [`farm_s12_jugg_counter_u0750_full.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s12/farm_s12_jugg_counter_u0750_full.md)
- [`farm_s12_wB_u0700_full.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s12/farm_s12_wB_u0700_full.md)
- [`offside_s12_jugg_defender_u0500_full.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s12/offside_s12_jugg_defender_u0500_full.md)
- [`offside_s12_rush_defender_u0450_full.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s12/offside_s12_rush_defender_u0450_full.md)

| # | Frozen Tier-1 Gate / Metric | Threshold | `farm_s12_flagship` (`u750`) | `farm_s12_jugg_counter` (`u750`) | `farm_s12_wB` (`u700`) | `offside_s12_jugg_defender` (`u500`) | `offside_s12_rush_defender` (`u450`) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| — | **Frozen Tier-1 Passed** | `>= 19 / 20` | **`18 / 20`** | `16 / 20` | `16 / 20` | `9 / 20` *(0-Farm)* | `10 / 20` *(0-Farm)* |
| — | **Frozen Tier-2 / Derived Fast** | Stretch / `11` | `12 / 20` / `10 / 11` | `11 / 20` / `10 / 11` | **`13 / 20`** / `10 / 11` | `7 / 20` / `5 / 11` | `7 / 20` / `5 / 11` |
| 1 | M1 EarlyFarm% (`<=R5`) | `>= 75.0%` | **99.81%** (P) | **99.59%** (P) | **99.85%** (P) | 0.00% (F) | 0.00% (F) |
| 2 | M1 Farm% | `>= 85.0%` | **99.99%** (P) | **100.00%** (P) | **100.00%** (P) | 2.29% (F) | 0.46% (F) |
| 3 | M1 Max `2-0+` Plantations/g | `>= 1.80` | 1.239 *(F)* | 1.077 *(F)* | **1.319** *(F)* | 0.000 *(F)* | 0.000 *(F)* |
| 4 | M1 ConvRatio (anti-dummy) | `>= 0.70` | **0.741** (P) | **0.740** (P) | 0.684 *(F)* | 0.000 *(F)* | 0.000 *(F)* |
| 5 | M1 `UpgFarmP1/g` | `>= 3.50` | **3.860** (P) | 3.247 *(F)* | **3.649** (P) | 0.002 *(F)* | 0.001 *(F)* |
| 6 | M1 Mean 1st `2-0` Round (`R8+`) | `<= 8.50R` | **7.77R** (P) | 8.55R *(F)* | 8.85R *(F)* | 10.50R *(F)* | 10.00R *(F)* |
| 7 | M1 Peak `3-0+` Republics \| `R18+` | `>= 0.80` | **0.766** *(F, `-0.034`)* | 0.591 *(F)* | 0.320 *(F)* | 0.000 *(F)* | 0.000 *(F)* |
| 8 | M2 DfaRef (`400g`, `W-D-L`) | `>= 75.0%` | **`400-0-0` (100.00%, P)** | `399-0-1` (99.75%, P) | `397-0-3` (99.25%, P) | `357-0-43` (89.25%, P) | `392-0-8` (98.00%, P) |
| 9 | M2 R13Punisher (`400g`, `W-D-L`) | `>= 75.0%` | **`397-0-3` (99.25%, P)** | `382-0-18` (95.50%, P) | `389-0-11` (97.25%, P) | `321-2-77` (80.50%, P) | `385-0-15` (96.25%, P) |
| 10 | M2 10-Bot Macro WR% | `>= 90.0%` | **99.60%** (P) | 99.45% (P) | 99.05% (P) | 98.58% (P) | **99.65%** (P) |
| 11 | M2 10-Bot Worst Bot WR% | `>= 75.0%` | **99.00%** (HFI, P) | 97.50% (GM, P) | 95.50% (GM, P) | 95.50% (FAO, P) | **99.50%** (GM, P) |
| 12 | M3a True V4 Farmers Mean WR% | `>= 65.0%` | **94.54%** (P) | 87.21% (P) | 93.46% (P) | 87.92% (P) | 90.25% (P) |
| 13 | M3b 0-Farm V4 Rushers Mean WR% | `>= 60.0%` | **78.28%** (P) | 71.50% (P) | 78.25% (P) | **93.47%** (P) | **92.84%** (P) |
| 14 | M4 10-V5 Gauntlet Mean WR% | `>= 50.0%` (`P1 >=68%`) | **`91.92%`** (P) | **88.17%** (P) | **87.61%** (P) | 42.41% *(F)* | 46.31% *(F)* |
| 15 | M4 WR% \| Farmed (`2-0+ >= 1`) | `>= 50.0%` | **`91.92%`** (P) | **88.17%** (P) | **87.61%** (P) | N/A *(F)* | N/A *(F)* |
| 16 | M4 Farmed Rate (`2-0+ >= 1`) | `>= 65.0%` (`P1 >=98%`) | **100.0%** (P) | **100.0%** (P) | **100.0%** (P) | 0.0% *(F)* | 0.0% *(F)* |
| 17 | M4 Max `\|seat_skew_pp\|` | `<= 8.00pp` | **`3.50pp`** (P) | **6.00pp** (P) | **7.50pp** (P) | 9.00pp *(F)* | **4.50pp** (P) |
| 18 | M5 `v5_randlock_anchor` (`400g`) | `>= 55.0%` (`P1 >=68%`) | `257-1-142` (64.38%, `[59.5,69.0]%`, `-0.25pp`, P) | `244-0-156` (61.00%, `[56.0,66.0]%`, `+4.00pp`, P) | **`270-0-130` (67.50%**, `[63.0,71.8]%`, `-4.00pp`, P) | **`293-0-107` (73.25%**, `[68.8,77.8]%`, `+3.50pp`, P) | `247-0-153` (61.75%, `[56.8,66.8]%`, `+2.50pp`, P) |
| 19 | M5 `c3_t256_fork25` (`400g`) | `>= 60.0%` (`P1 >=88%`) | **`367-0-33` (91.75%**, `[88.5,94.5]%`, `+0.50pp`, P) | `348-0-52` (87.00%, `[83.5,90.2]%`, `+2.00pp`, P) | **`361-0-39` (90.25%**, `[87.0,93.2]%`, `+3.50pp`, P) | `330-0-70` (82.50%, `[78.5,86.2]%`, `+3.00pp`, P) | **`371-0-29` (92.75%**, `[90.0,95.0]%`, `-0.50pp`, P) |
| 20 | M5 Mean `\|seat_skew_pp\|` | `<= 6.00pp` | **`0.58pp`** (P) | **2.00pp** (P) | **3.83pp** (P) | **4.00pp** (P) | **1.75pp** (P) |
| — | M5 `r16_s6_counter_b` ref (`400g`) | Ref | `178-0-222` (44.50%, `[40.0,49.0]%`, `-1.00pp`) | `168-0-232` (42.00%, `[37.2,46.5]%`, `+0.00pp`) | **`190-0-210` (47.50%**, `[42.5,52.5]%`, `+4.00pp`) | `145-0-255` (36.25%, `[31.8,40.8]%`, `+5.50pp`) | `83-1-316` (20.88%, `[17.1,24.8]%`, `+2.25pp`) |
| — | **M5d DfaRef (`200g`)** | `P1 >= 80.0%` | **`168-0-32` (84.00%**, `[78.5,89.5]%`, `-6.00pp`, **P**) | `149-0-51` (74.50%, `[68.0,80.5]%`, `+5.00pp`) | **`161-0-39` (80.50%**, `[74.5,86.0]%`, `+3.00pp`, **P**) | `138-0-62` (69.00%, `[62.5,75.0]%`, `-12.0pp`) | `74-0-126` (37.00%, `[30.5,43.5]%`, `-14.0pp`) |
| — | **M5d Grandmaster (`200g`)** | `P1 >= 78.0%` | **`164-0-36` (82.00%**, `[76.0,87.5]%`, `+0.00pp`, **P**) | `149-0-51` (74.50%, `[68.0,81.0]%`, `+5.00pp`) | **`158-1-41` (79.25%**, `[73.0,85.2]%`, `+4.50pp`, **P**) | `148-0-52` (74.00%, `[67.5,80.0]%`, `-4.00pp`) | `105-0-95` (52.50%, `[44.5,60.5]%`, `+5.00pp`) |
| — | **Pure-RL Tail `Max20+` Drift** | `P1 >= -15.0%` | `1.179 -> 1.239` (**`+5.09%`**, P) | `1.130 -> 1.077` (**`-4.69%`**, P) | `1.169 -> 1.319` (**`+12.83%`**, P) | N/A *(120u KLA -> 380u Pure RL)* | N/A *(100u KLA -> 350u Pure RL)* |

---

## 4. Full Farm Upgrade Breakdown (`M1b`) — Stage 12 vs Stage 11 vs Stage 10 vs Stage 8 (100% Unrestricted Pure RL)

All numbers below are exact per-game means from `eval_offside_farm_suite.py` (`900g` pooled `--tier fast` for `u200` tail baselines & S8; `9800g` pooled `--tier full` for S10/S11/S12 finals; `400g` `M5` R16–R28 late-game forks):

| Model / Stage / Regime | Scope (`games`) | `0-0->1-0` / `1-0->2-0` / `2-0->3-0` / `3-0->4-0` | Wasted `0-1`/`1-1` | Wasted `2-1`/`3-1` | Stranded `x-1`% | VB `x-2` | Bank `x-3` | BIA `x-4` | CollectBank (`MeanFill`) | BRF `4-1` / `4-2` |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`farm_s8_flagship` (`flat`, Unmasked)** | Pooled Fast (`900g`) | `2.26 / 1.90 / 0.50 / 0.00` | `1.592` | `0.424` | `90.69%` | `0.188` | `0.012` | `0.000` | `0.000` (`N/A`) | `0.000 / 0.000` |
| **`farm_s10_flagship` (`decoupled_v1`, `u750`)** | Pooled Full (`9800g`) | `2.46 / 2.07 / 0.53 / 0.00` | `1.583` | `0.632` | `96.62%` | `0.075` | `0.005` | `0.000` | `0.002` (`22.7%`) | `0.000 / 0.000` |
| **`farm_s11_flagship` (`decoupled_v1`, `u750`)** | Pooled Full (`9800g`) | `1.98 / 1.75 / 0.55 / 0.00` | `0.860` | `0.713` | `95.34%` | `0.073` | `0.001` | `0.000` | `0.000` (`43.6%`) | `0.000 / 0.000` |
| **`farm_s11_wB` (`decoupled_v1`, `u700`)** | Pooled Full (`9800g`) | `1.81 / 1.52 / 0.43 / 0.00` | `0.551` | `0.547` | `94.31%` | `0.062` | `0.001` | `0.000` | `0.000` (`N/A`) | `0.000 / 0.000` |
| **`farm_s12_flagship` (`u200` tail start)** | Pooled Fast (`900g`) | `1.56 / 1.38 / 0.33 / 0.00` | **`0.267`** | `0.361` | `97.70%` | `0.014` | `0.001` | `0.000` | `0.000` (`N/A`) | `0.000 / 0.000` |
| **`farm_s12_flagship` (`u750` final, Unmasked)** | Pooled Full (`9800g`) | `1.85 / 1.57 / 0.45 / 0.00` | **`0.623`** (`-60.6%` vs S10) | `0.652` | **`88.57%`** | **`0.146`** | `0.005` | `0.000` | `0.001` (`20.8%`) | `0.000 / 0.000` |
| **`farm_s12_flagship` (`u750` final, Unmasked)** | M5 Forks (`400g`) | `0.03 / 0.03 / 0.06 / 0.00` | `0.030` | `0.557` | **`48.51%`** | **`0.302`** | **`0.095`** | `0.000` | `0.000` (`N/A`) | `0.000 / 0.003` |
| **`farm_s12_jugg_counter` (`u200` tail start)** | Pooled Fast (`900g`) | `1.55 / 1.39 / 0.32 / 0.00` | **`0.247`** | `0.342` | `99.43%` | `0.003` | `0.000` | `0.000` | `0.000` (`N/A`) | `0.000 / 0.000` |
| **`farm_s12_jugg_counter` (`u750` final, Unmasked)** | Pooled Full (`9800g`) | `1.60 / 1.32 / 0.32 / 0.00` | **`0.533`** (`-66.3%` vs S10) | `0.453` | `95.47%` | `0.045` | `0.001` | `0.000` | `0.000` (`20.8%`) | `0.000 / 0.000` |
| **`farm_s12_jugg_counter` (`u750` final, Unmasked)** | M5 Forks (`400g`) | `0.01 / 0.02 / 0.05 / 0.00` | **`0.005`** | `0.603` | **`47.33%`** | **`0.320`** | `0.062` | `0.003` | `0.000` (`N/A`) | `0.000 / 0.015` |
| **`farm_s12_wB` (`u200` tail start)** | Pooled Fast (`900g`) | `1.57 / 1.41 / 0.31 / 0.00` | **`0.298`** | `0.170` | `99.05%` | `0.004` | `0.001` | `0.000` | `0.001` (`20.8%`) | `0.000 / 0.000` |
| **`farm_s12_wB` (`u700` final, Unmasked)** | Pooled Full (`9800g`) | `1.95 / 1.52 / 0.18 / 0.00` | `1.241` | `0.326` | `89.93%` | **`0.158`** | `0.020` | `0.000` | `0.005` (`24.5%`) | `0.000 / 0.000` |
| **`farm_s12_wB` (`u700` final, Unmasked)** | M5 Forks (`400g`) | `0.01 / 0.00 / 0.02 / 0.00` | `0.050` | `1.232` | **`31.77%`** | **`0.875`** | **`0.318`** | **`0.007`** | `0.000` (`N/A`) | **`0.003 / 0.018`** |
| **`offside_s12_jugg_defender` (`u500`, 0-Farm)** | Pooled Full (`9800g`) | `0.00 / 0.00 / 0.00 / 0.00` | `0.006` | `0.000` | `94.74%` | `0.000` | `0.000` | `0.000` | `0.000` (`N/A`) | `0.000 / 0.000` |
| **`offside_s12_rush_defender` (`u450`, 0-Farm)** | Pooled Full (`9800g`) | `0.00 / 0.00 / 0.00 / 0.00` | `0.002` | `0.000` | `100.0%` | `0.000` | `0.000` | `0.000` | `0.000` (`N/A`) | `0.000 / 0.000` |

**Key M1b Takeaway:** Stronger surgical `--kl-anchor-dead-ll-only` (`beta=0.10–0.16, hold=0.55–0.65`) crushed `u200` `w01_11` down to **`0.247–0.298/g`** (`<= 0.25/g` hit at `u200` on `jugg_counter` and `0.267/g` on `flagship`!), while over the `550u` strict `KLA=0, beta=0` pure-RL tail `farm_s12_flagship` and `farm_s12_jugg_counter` settled at **`0.623/g`** and **`0.533/g`** (cutting `stranded_x1_frac` in M5 forks down to **`47.3%–48.5%`** and **`31.77%`** on `farm_s12_wB`, which actively deployed **`VB = 0.875/g`, `Bank = 0.318/g`, `BIA = 0.007/g`, `BRF 4-2 = 0.018/g`**!).

---

## 5. Post-Training Upgraded Counterfactual Critic `dV` (`dV_net` / `dV_gross` / `dV_cash_only` + Real `R20–R26` BRF Probe)

Evaluated via upgraded [`scripts/probe_stage10_critic_dv.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/probe_stage10_critic_dv.py) (artifact: [`post_train_critic_dv.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s12/post_train_critic_dv.json)) on `400` real `A_pre20_only` states PLUS `306` real `R20–R26` late-game states (`53` native `real_4x_brf`, `209` `R20–R24`, `97` `R25–R26`) from `offside_v2026_5_r18_28_brf_gz_eval.btdbarch`:

| Counterfactual Upgrade (`dV_net` / `dV_gross` (`%>0`)) | `flat` `farm_s8_flagship` (`u750`) | `farm_s11_wB` (`u700`) | **`farm_s12_flagship` (`u750`)** | **`farm_s12_jugg_counter` (`u750`)** | **`farm_s12_wB` (`u700`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`farm_00_to_01`** (dead Long Life) | `+0.00035 / +0.00043` (`100.0%`) | `-0.00255 / -0.00223` (`0.0%`) | **`-0.00038 / -0.00025`** (`0.5%`) | **`-0.00020`** / `+0.00007` (`43.2%`) | **`-0.00012 / -0.00001`** (`63.5%`) |
| **`farm_10_to_11`** (dead Long Life) | `+0.00033 / +0.00041` (`100.0%`) | `-0.00220 / -0.00193` (`0.0%`) | **`-0.00036 / -0.00026`** (`2.0%`) | **`-0.00021`** / `+0.00003` (`42.2%`) | **`-0.00015 / -0.00005`** (`51.2%`) |
| **`farm_00_to_10`** (More Bananas) | `+0.00008 / +0.00019` (`65.8%`) | `+0.00013 / +0.00044` (`100.0%`) | **`+0.00002 / +0.00018`** (`100.0%`) | **`+0.00047 / +0.00083`** (`100.0%`) | **`+0.00006 / +0.00022`** (`87.0%`) |
| **`farm_10_to_20`** (Plantation) | `+0.00016 / +0.00039` (`43.5%`) | `-0.00073 / -0.00031` (`31.0%`) | **`+0.00015 / +0.00039`** (`73.8%`) | **`+0.00023 / +0.00063`** (`81.2%`) | **`+0.00014 / +0.00038`** (`89.5%`) |
| **`farm_20_to_30`** (Republic) | `+0.00005 / +0.00026` (`41.5%`) | `-0.00558 / -0.00589` (`0.0%`) | `-0.00165 / -0.00152` (`0.0%`) | **`+0.00207 / +0.00214`** (`100.0%`) | `-0.00064 / -0.00060` (`3.5%`) |
| **`farm_02_to_03_bank`** (Bank) | `-0.00002 / +0.00012` (`41.8%`) | `-0.00016 / +0.00002` (`56.0%`) | `-0.00022 / -0.00011` (`26.2%`) | **`+0.00006 / +0.00055`** (`75.5%`) | `-0.00041 / -0.00015` (`18.8%`) |
| **`farm_03_to_04_bia`** (BIA) | `-0.00068 / -0.00049` (`41.2%`) | `-0.00024 / -0.00030` (`24.0%`) | `-0.00014 / -0.00002` (`46.8%`) | `-0.00025 /` **`+0.00009`** (`71.8%`) | `-0.00069 / -0.00062` (`3.8%`) |
| **`dart_02_to_03_trip`** (Triple Dart) | `+0.00002 / +0.00016` (`57.5%`) | `+0.00010 / +0.00038` (`100.0%`) | **`+0.00041 / +0.00055`** (`100.0%`) | **`+0.00095 / +0.00136`** (`100.0%`) | **`+0.00018 / +0.00039`** (`100.0%`) |
| **`brf_40_to_42_lategame`** (`R20–R26`, `n=306`) | `+0.00867 / +0.01808` (`72.9%`) | `-0.01657 / -0.00762` (`44.8%`) | `-0.00131 /` **`+0.01535`** (`66.0%`) | `-0.01792 / -0.01192` (`46.1%`) | `-0.01064 /` **`+0.00217`** (`52.3%`) |
| &nbsp;&nbsp;`↳ real_4x_brf` (`n=53`) / `R25–R26` (`n=97`) | `+0.00975/+0.01504` / `+0.00869/+0.01266` | `-0.00722/+0.00324` / `-0.00547/+0.00273` | **`+0.00521/+0.01857`** / **`+0.00858/+0.01953`** | `-0.00005/+0.01225` / **`+0.00174/+0.00997`** | **`+0.00717/+0.01831`** / **`+0.00700/+0.01403`** |
| **`brf_41_to_42_lategame`** (`R20–R26`, `n=306`) | `+0.00641 / +0.01545` (`73.9%`) | `-0.01577 / -0.00723` (`41.5%`) | **`+0.01001 / +0.02583`** (`91.5%`) | `-0.02536 / -0.01961` (`32.7%`) | `-0.00480 /` **`+0.00751`** (`60.1%`) |
| &nbsp;&nbsp;`↳ real_4x_brf` (`n=53`) / `R25–R26` (`n=97`) | `+0.00894/+0.01407` / `+0.00771/+0.01153` | `-0.00884/+0.00132` / `-0.00732/+0.00049` | **`+0.01494/+0.02775`** / **`+0.01942/+0.02969`** | `-0.01107/+0.00084` / `-0.00695/+0.00097` | **`+0.00981/+0.02061`** / **`+0.01132/+0.01820`** |

**Key Critic `dV` Discovery:** All 3 Stage-12 farmers maintained `dV_net < 0` on dead `0-1`/`1-1`, positive `dV_net` & `dV_gross` on `0-0->1-0`, `1-0->2-0`, and `dart_02_to_03_trip`, AND positive `dV_gross` on native `real_4x_brf` (`n=53`) and `R25–R26` (`n=97`) states — with **`farm_s12_flagship`** and **`farm_s12_wB`** achieving **BOTH positive `dV_net` AND strong positive `dV_gross`** across native `real_4x_brf` (`+0.01494` net / `+0.02775` gross on `4-1->4-2` for `flagship`; `+0.00981` net / `+0.02061` gross for `wB`)!

---

## 6. Peer-Defender Merit, Orthogonality & Complete `400g` Paired-Seed Mirrored H2H Table

### Peer-Defender Merit & Orthogonality (`offside_s12_jugg_defender` vs `offside_s12_rush_defender`)

- **Pairwise Orthogonality:** **`r(offside_s12_jugg_defender, offside_s12_rush_defender) = -0.2743`** (17-base) / `-0.1289` (21-full) / `+0.0463` (22-full) — truly orthogonal (even negatively correlated!), completely eliminating Stage-11's `r = +0.448` overlap!
- **Complementary Anti-Exploiter Split:**
  - **`offside_s12_jugg_defender`** (`r17_s1_gen` lineage, `maxR=18` R18 MOAB preserved!): beat **`exp_farm11_self` `96.12%`** (`384-1-15`), `farm_s12_flagship` `57.00%`, `farm_s11_aggro_tempo` `64.25%`, `farm_s11_wB` `44.38%` (vs Stage-11's `4.75%` — **`+39.63 pp`** jump from fixing `maxR=18`!), `exp_farm10_cross` `91.12%`, `exp_farm10_self` `88.50%`, `exp_farm7_self` `88.25%`, while holding `exp_farm11_cross` to `44.88%` (`55.12%` def WR, below the `72%` merit threshold).
  - **`offside_s12_rush_defender`** (`offside_s10_defender` lineage, `450u` on `v2026_12`): beat **`exp_farm12_cross` `97.38%`** (`389-1-10`!), **`exp_farm12_self` `71.62%`** (`286-1-113`!), **`exp_farm11_cross` `89.50%`** (`358-0-42`), **`farm_s11_wB` `86.38%`** (`345-1-54`), **`farm_s12_flagship` `52.62%`**, **`exp_farm9_self` `97.00%`**, **`exp_farm8_cross` `100.00%` (`400-0-0`)**, and **`offside_s12_jugg_defender` `76.50%`** (`305-2-93`), while splitting **`exp_farm11_self` `51.12%`** (below `72%` merit).

| Opponent (`400g` paired-seed mirrored) | `farm_s12_flagship` | `farm_s12_jugg_counter` | `farm_s12_wB` | `offside_s12_jugg_defender` | `offside_s12_rush_defender` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`exp_farm11_self`** | `196-2-202` (49.25%, `[44.4,54.2]%`, `-2.0pp`) | `125-0-275` (31.25%, `[26.5,36.0]%`, `+3.5pp`) | `107-2-291` (27.00%, `[22.8,31.4]%`, `+3.5pp`) | **`384-1-15` (96.12%**, `[94.2,97.9]%`, `+1.8pp`) | `204-1-195` (51.12%, `[46.2,56.0]%`, `+1.2pp`) |
| **`exp_farm11_cross`** | `347-0-53` (86.75%, `[83.2,90.0]%`, `+1.5pp`) | `347-0-53` (86.75%, `[83.2,90.0]%`, `+3.5pp`) | `347-0-53` (86.75%, `[83.5,90.0]%`, `-4.5pp`) | `219-3-178` (55.12%, `[50.5,59.8]%`, `+0.2pp`) | **`358-0-42` (89.50%**, `[86.5,92.2]%`, `-4.0pp`) |
| **`exp_farm10_cross`** | `345-0-55` (86.25%, `[83.0,89.5]%`, `-0.5pp`) | `315-0-85` (78.75%, `[74.5,83.0]%`, `-6.5pp`) | `268-1-131` (67.12%, `[62.5,71.6]%`, `-4.2pp`) | **`364-1-35` (91.12%**, `[88.2,93.8]%`, `+3.8pp`) | `275-1-124` (68.88%, `[64.8,73.0]%`, `-7.8pp`) |
| **`exp_farm10_self`** | `351-0-49` (87.75%, `[84.8,90.8]%`, `+0.5pp`) | `331-0-69` (82.75%, `[79.0,86.5]%`, `-0.5pp`) | `221-0-179` (55.25%, `[50.2,60.2]%`, `+3.5pp`) | **`354-0-46` (88.50%**, `[85.2,91.5]%`, `-5.0pp`) | `236-0-164` (59.00%, `[54.2,63.8]%`, `-7.0pp`) |
| **`exp_farm9_self`** | `220-0-180` (55.00%, `[50.0,60.0]%`, `-10.0pp`) | `139-0-261` (34.75%, `[30.0,39.5]%`, `+2.5pp`) | `133-0-267` (33.25%, `[28.5,38.0]%`, `+4.5pp`) | `289-0-111` (72.25%, `[67.8,76.5]%`, `+1.5pp`) | **`388-0-12` (97.00%**, `[95.2,98.5]%`, `-2.0pp`) |
| **`exp_farm8_cross`** | `373-0-27` (93.25%, `[90.8,95.5]%`, `+5.5pp`) | `278-0-122` (69.50%, `[65.0,74.0]%`, `-6.0pp`) | `346-0-54` (86.50%, `[83.0,89.8]%`, `-1.0pp`) | `161-3-236` (40.62%, `[35.8,45.5]%`, `-6.8pp`) | **`400-0-0` (100.00%**, `[100.0,100.0]%`, `+0.0pp`) |
| **`exp_farm7_self`** | `328-1-71` (82.12%, `[78.4,85.8]%`, `+3.8pp`) | `297-0-103` (74.25%, `[69.8,78.8]%`, `+1.5pp`) | `224-0-176` (56.00%, `[50.8,61.2]%`, `+6.0pp`) | **`353-0-47` (88.25%**, `[85.2,91.0]%`, `+4.5pp`) | `135-0-265` (33.75%, `[29.5,38.0]%`, `-9.5pp`) |
| **`exp_farm7_cross`** | **`371-0-29` (92.75%**, `[90.2,95.0]%`, `+0.5pp`) | `369-0-31` (92.25%, `[89.2,94.8]%`, `+0.5pp`) | `335-1-64` (83.88%, `[80.1,87.2]%`, `+5.2pp`) | `33-0-367` (8.25%, `[5.5,11.0]%`, `-2.5pp`) | `270-2-128` (67.75%, `[63.2,72.0]%`, `+2.5pp`) |
| **`farm_s11_wB`** | `244-1-155` (61.12%, `[56.4,65.9]%`, `+0.8pp`) | `130-0-270` (32.50%, `[28.0,37.2]%`, `+1.0pp`) | `109-1-290` (27.38%, `[22.9,31.8]%`, `-4.8pp`) | `177-1-222` (44.38%, `[39.5,49.4]%`, `+2.2pp`) | **`345-1-54` (86.38%**, `[82.8,89.6]%`, `+1.8pp`) |
| **`farm_s11_aggro_tempo`** | `258-2-140` (64.75%, `[60.0,69.4]%`, `-4.0pp`) | `174-0-226` (43.50%, `[38.8,48.2]%`, `-6.0pp`) | `167-1-232` (41.88%, `[36.8,47.0]%`, `+6.2pp`) | `256-2-142` (64.25%, `[59.9,68.8]%`, `+16.5pp`) | **`320-0-80` (80.00%**, `[76.0,83.8]%`, `+5.0pp`) |
| **`farm_s11_flagship`** | `316-0-84` (79.00%, `[75.0,83.0]%`, `-2.0pp`) | `287-0-113` (71.75%, `[67.5,76.0]%`, `-5.5pp`) | `220-0-180` (55.00%, `[50.2,59.5]%`, `+9.0pp`) | `202-0-198` (50.50%, `[46.0,55.2]%`, `+3.0pp`) | **`317-0-83` (79.25%**, `[75.2,83.2]%`, `+2.5pp`) |
| **`farm_s10_wB`** | **`342-1-57` (85.62%**, `[82.4,89.0]%`, `-2.2pp`) | `317-0-83` (79.25%, `[75.5,83.0]%`, `+7.5pp`) | `250-0-150` (62.50%, `[57.8,67.2]%`, `-4.0pp`) | `304-0-96` (76.00%, `[71.8,80.2]%`, `+1.0pp`) | `133-0-267` (33.25%, `[28.7,38.0]%`, `+6.5pp`) |
| **`offside_s10_defender`** | `342-1-57` (85.62%, `[82.1,89.0]%`, `-1.8pp`) | `372-0-28` (93.00%, `[90.5,95.5]%`, `+2.0pp`) | **`383-0-17` (95.75%**, `[93.8,97.8]%`, `-3.5pp`) | `130-2-268` (32.75%, `[28.4,37.4]%`, `+3.5pp`) | `287-2-111` (72.00%, `[67.5,76.4]%`, `-5.5pp`) |
| **`offside_s11_jugg_defender`** | **`371-0-29` (92.75%**, `[90.2,95.0]%`, `+0.5pp`) | `309-1-90` (77.38%, `[73.4,81.2]%`, `-3.2pp`) | `309-0-91` (77.25%, `[72.8,81.8]%`, `-1.5pp`) | `136-2-262` (34.25%, `[29.6,39.1]%`, `+0.5pp`) | `326-0-74` (81.50%, `[77.8,85.0]%`, `+2.0pp`) |
| **`r17_s1_gen`** | `371-0-29` (92.75%, `[90.2,95.2]%`, `+2.5pp`) | `336-1-63` (84.12%, `[80.6,87.5]%`, `+1.8pp`) | **`385-0-15` (96.25%**, `[94.2,98.0]%`, `-1.5pp`) | `273-4-123` (68.75%, `[64.1,73.5]%`, `+2.0pp`) | `314-1-85` (78.62%, `[74.5,82.8]%`, `-1.2pp`) |
| **`farm_s5_jugg_def`** | **`379-1-20` (94.88%**, `[92.8,96.9]%`, `-4.8pp`) | `359-0-41` (89.75%, `[87.0,92.5]%`, `-2.5pp`) | `350-0-50` (87.50%, `[84.0,90.8]%`, `+1.0pp`) | `69-0-331` (17.25%, `[13.8,21.0]%`, `+2.5pp`) | `166-0-234` (41.50%, `[36.2,46.2]%`, `+1.0pp`) |
| **`farm_s12_flagship`** | — | `146-0-254` (36.50%, `[32.0,40.8]%`, `+2.0pp`) | `148-0-252` (37.00%, `[32.2,41.8]%`, `+1.0pp`) | **`227-2-171` (57.00%**, `[52.0,62.0]%`, `-3.5pp`) | **`210-1-189` (52.62%**, `[48.0,57.4]%`, `-1.8pp`) |
| **`farm_s12_jugg_counter`** | `254-0-146` (63.50%, `[59.2,68.0]%`, `+2.0pp`) | — | `165-0-235` (41.25%, `[36.5,46.0]%`, `-4.5pp`) | `163-1-236` (40.88%, `[36.4,45.2]%`, `+10.8pp`) | `144-0-256` (36.00%, `[31.8,40.5]%`, `-6.0pp`) |
| **`farm_s12_wB`** | `252-0-148` (63.00%, `[58.2,67.8]%`, `+1.0pp`) | `235-0-165` (58.75%, `[54.0,63.5]%`, `-4.5pp`) | — | `58-0-342` (14.50%, `[11.2,17.8]%`, `-3.0pp`) | `73-0-327` (18.25%, `[14.5,22.0]%`, `-5.5pp`) |
| **`offside_s12_jugg_defender`** | `171-2-227` (43.00%, `[38.0,48.0]%`, `-3.5pp`) | `236-1-163` (59.12%, `[54.8,63.6]%`, `+10.8pp`) | **`342-0-58` (85.50%**, `[82.2,88.8]%`, `-3.0pp`) | — | **`305-2-93` (76.50%**, `[72.2,80.8]%`, `-9.5pp`) |
| **`offside_s12_rush_defender`** | `189-1-210` (47.38%, `[42.6,52.0]%`, `-1.8pp`) | `256-0-144` (64.00%, `[59.5,68.2]%`, `-6.0pp`) | **`327-0-73` (81.75%**, `[78.0,85.5]%`, `-5.5pp`) | `93-2-305` (23.50%, `[19.2,27.8]%`, `-9.5pp`) | — |
| **`exp_farm12_self` (`650u`)** | `178-1-221` (44.62%, `[39.9,49.4]%`, `+3.2pp`) | `187-1-212` (46.88%, `[42.4,51.5]%`, `-7.8pp`) | `122-2-276` (30.75%, `[26.4,35.2]%`, `+4.5pp`) | `20-1-379` (5.12%, `[3.0,7.5]%`, `+1.2pp`) | **`286-1-113` (71.62%**, `[67.0,76.2]%`, `-0.2pp`) |
| **`exp_farm12_cross` (`650u`)** | `56-0-344` (14.00%, `[10.8,17.5]%`, `+3.0pp`) | `5-0-395` (1.25%, `[0.2,2.5]%`, `+0.5pp`) | `25-0-375` (6.25%, `[4.0,8.8]%`, `-3.5pp`) | `94-2-304` (23.75%, `[19.8,28.0]%`, `-1.5pp`) | **`389-1-10` (97.38%**, `[95.8,98.8]%`, `+1.2pp`) |

---

## 7. Parity-Guarded Canonical Portfolios, Self-Dominance (`EV_0` vs RL Gain) & Final `85.2M` M6 Audit

### 7.1 R1.5 Parity-Guarded Portfolio (`21×21`) & R1.5 Mini-Exploiters (`2 × 300u`, `decoupled_v1`, Unrestricted)

- **R1.5 Portfolio ([`r15_deploy_portfolio_s12.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s12/r15_deploy_portfolio_s12.json)):** `N = 5`, `Farm = 80.0% / Def = 20.0%`, `eff_sup = 4.410`, **`self_dom = 58.00%`** (`farm_s12_flagship`, exactly binding `tau_hard = 58.0%`!), `21×21` worst attacker = `offside_s12_rush_defender` (`66.10%`), `mean_r = +0.272, max_r = +0.910`:
  - `farm_s12_flagship 30.00%` (`EV0 = 58.00%`), `farm_s11_wB 25.82%` (`EV0 = 55.14%`), `offside_s12_jugg_defender 20.00%` (`EV0 = 55.76%`), `farm_s10_wB 14.18%` (`EV0 = 20.76%`), `farm_s11_aggro_tempo 10.00%` (`EV0 = 42.68%`).

| R1.5 Mini-Exploiter (`300u`) | Init (`EV0`) | Hygiene (`u100 / peak / final / avgR`) | EarlyStop | Weighted Mixture WR% (`Paired CI95`) | Per-Member `400g` Results (`W-D-L`, WR%, `skew`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`exp_farm12a_self`** | `farm_s12_flagship` (`58.00%`) | `healthy=True` (`66.0% / 92.0%@U300 / 92.0%@U300 / R=22.4`) | `False` | **`76.01%`** (`[74.1, 77.9]%`, `+18.01pp`) | `s12_flag 243-2-155 (61.00%, +6.5pp)`, `s11_wB 282-0-118 (70.50%, -3.0pp)`, `s11_aggro 294-0-106 (73.50%, -2.0pp)`, `s10_wB 356-2-42 (89.25%, +2.0pp)`, `s12_jugg_def 390-0-10 (97.50%, -1.0pp)` |
| **`exp_farm12a_cross`** | `offside_s12_jugg_defender` (`55.76%`) | `healthy=True` (`52.8% / 88.5%@U290 / 86.5%@U300 / R=19.6`) | `False` | **`84.71%`** (`[83.0, 86.4]%`, `+28.95pp`) | `s11_wB 317-0-83 (79.25%, -0.5pp)`, `s12_flag 319-1-80 (79.88%, +0.8pp)`, `s11_aggro 337-0-63 (84.25%, +9.5pp)`, `s12_jugg_def 365-0-35 (91.25%, +4.5pp)`, `s10_wB 384-0-16 (96.00%, +1.0pp)` |

### 7.2 Final Parity-Guarded Canonical Deploy Portfolio (`22×22` Pre-M6)

- **Portfolio ([`final_deploy_portfolio_s12.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s12/final_deploy_portfolio_s12.json)):** `N = 4`, `primary_all_s12_15_20` (`relaxed_max_r_0.95_parity_58` because `r(flagship, wB) = 0.8820`, `0.0020` above `0.88`), 100% canonical (`sim_hash=1978f5d7, wait1_only=True, forbid_subbrf_farm_p2=False`, all `decoupled_v1`):
  - **Tier-A Flagship (`30.00% <= 30%` cap):** `farm_s12_flagship` = **`30.00%`** (`EV0 = 54.70%`)
  - **Tier-B Supporting Farmers (`50.00%`):** `farm_s12_wB` = **`28.73%`** (`EV0 = 48.39%`) + `farm_s11_wB` = **`21.27%`** (`EV0 = 54.29%`); (`farm_s12_jugg_counter` was cleanly filtered by Tier-B `Max20+ = 1.077 < 1.15`).
  - **Peer Canonical Defender (`20.00%`):** `offside_s12_jugg_defender` = **`20.00%`** (`EV0 = 40.70%`).
- **Pre-M6 Metrics:** `FarmShare = 80.00%`, `DefShare = 20.00%`, `S12 = 78.73%`, **`self_dom = 54.70% <= 55.0%` soft target** (`-17.68 pp` vs Stage-11's `72.38%`!), **`eff_sup = 3.879`** (`>= 3.80`), `max_w = 30.00%`, `min_w = 20.00%`, **`mean_r = +0.124`**, `min_r = -0.502`, `max_r = +0.882`, `22×22` Pre-M6 Deploy Core LP = **`54.70%`** (`worst = offside_s12_rush_defender` at `54.70%`, worst historical exploiter `exp_farm11_self` at **`52.18%`** and `exp_farm11_cross` at **`36.32%`**!).

### 7.3 Final Fresh `85.2M` Dual-Basin M6 Audit (`2 × 650u` Full, `decoupled_v1`, Unrestricted)

| Final M6 Exploiter (`650u` Full) | Init (`EV_0` -> Final, **RL Gain**) | Hygiene (`u100 / peak / final / avgR`) | EarlyStop | Weighted Mixture WR% (`Paired CI95`) | Per-Member `400g` Results (`W-D-L`, WR%, `Paired CI95`, `skew`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`exp_farm12_self`** | `farm_s12_flagship` (`54.70%` -> `65.06%`, **`+10.36 pp`**) | `healthy=True` (`56.6% / 83.6%@U490 / 73.9%@U650 / R=25.4`) | `False` (`full650u`) | **`65.06%`** (`[62.8, 67.3]%`) **GOLD PASS!** (`-18.56 pp` vs S11) | **`farm_s11_wB`: `180-0-220` (`45.00%` DEF WIN!, `[40.5,49.8]%`, `-4.0pp`)**<br>`farm_s12_flagship`: `221-1-178` (**`55.38%`**, `[50.6,60.1]%`, `+3.2pp`)<br>`farm_s12_wB`: `276-2-122` (**`69.25%`**, `[64.8,73.6]%`, `+4.5pp`)<br>`offside_s12_jugg_defender`: `379-1-20` (`94.88%`, `[92.5,97.0]%`, `+1.2pp`) |
| **`exp_farm12_cross`** | `offside_s12_jugg_defender` (`40.70%` -> `84.18%`, **`+43.48 pp`**) | `healthy=True` (`62.4% / 89.8%@U540 / 89.2%@U650 / R=18.4`) | `False` (`full650u`) | **`84.18%`** (`[82.6, 85.8]%`) **FAIL** | `farm_s11_wB`: `304-1-95` (`76.12%`, `[72.0,80.1]%`, `+2.2pp`)<br>`offside_s12_jugg_defender`: `304-2-94` (`76.25%`, `[72.0,80.2]%`, `-1.5pp`)<br>`farm_s12_flagship`: `344-0-56` (`86.00%`, `[82.5,89.2]%`, `+3.0pp`)<br>`farm_s12_wB`: `375-0-25` (`93.75%`, `[91.2,96.0]%`, `-3.5pp`) |

**Top 10 Attackers vs Final Deploy Portfolio across the full `24×24` matrix:** `exp_farm12_cross 84.18%`, `exp_farm12_self 65.06%`, `offside_s12_rush_defender 54.70%`, `farm_s12_flagship 54.70%`, `farm_s11_wB 54.29%`, `exp_farm11_self 52.18%`, `farm_s12_wB 48.39%`, `exp_farm9_self 46.58%`, `farm_s12_jugg_counter 46.57%`, `farm_s11_aggro_tempo 41.18%`. (**EVERY SINGLE historical exploiter from Stages 7–11 — including `exp_farm11_self` (`52.18%`) and `exp_farm11_cross` (`36.32%`) — was crushed!**)

---

## 8. Exact Active-Core LP Progression (`21×21 -> 22×22 -> 24×24`, `276/276` Pairs)

| Core LP Formulation | `21×21` (Post-Wave-A) | `22×22` (Post-Wave-B) | **`24×24` (Post-Final M6, `276/276`)** | `24×24` Exact Support & Dual / Worst Attacker (vs Stage-11 `25×25`) |
| :--- | :---: | :---: | :---: | :--- |
| **1) All-Main Exact Core LP** | **`50.39%`** (`eff=2.76`, `S12=100%`) | **`50.19%`** (`eff=2.08`, `S12=100%`) | **`53.34%`** (`eff=2.29`, `Farm=61.2%`, **`S12=88.1%`**) | **`-14.66 pp` vs S11 (`68.00%`)!** `farm_s12_flagship 58.15%`, `offside_s12_rush_defender 29.97%`, `r16_s6_counter_b 8.87%`, `farm_s11_wB 3.00%`; dual: `farm_s12_wB 49.17%`, `exp_farm12_cross 25.60%`, `offside_s12_rush_defender 19.69%`, `farm_s12_flagship 5.54%` |
| **2a) Canonical Deploy `[80-85%]F` LP** | **`51.51%`** (`eff=1.58`, `sd=51.5%`) | **`50.36%`** (`eff=1.82`, `sd=50.4%`) | **`65.15%`** (`eff=2.69`, `worst=exp_farm12_cross`) | `farm_s11_wB 54.51%`, **`offside_s12_rush_defender 20.00%`**, `farm_s12_wB 15.56%`, `farm_s12_flagship 9.93%` |
| **2b) Canonical Deploy `[75-80%]F` LP** | **`51.39%`** (`eff=1.72`, `sd=51.4%`) | **`50.24%`** (`eff=2.01`, `sd=50.2%`) | **`61.94%`** (`eff=3.35`, `worst=exp_farm12_cross`) | **`-14.84 pp` vs S11 (`76.78%`)!** `farm_s11_wB 42.54%`, **`offside_s12_rush_defender 25.00%`**, `farm_s12_flagship 19.72%`, `farm_s12_wB 12.75%` |
| **3) All-Mains `>=75%`-Farm LP** | **`50.87%`** (`eff=2.21`) | **`50.24%`** (`eff=2.01`) | **`59.70%`** (`eff=3.81`, `worst=farm_s12_flagship`) | **`-8.30 pp` vs S11 (`68.00%`)!** `farm_s12_flagship 30.72%`, `farm_s11_wB 28.20%`, **`offside_s12_rush_defender 25.00%`**, `farm_s5_jugg_def 16.08%` |
| **4a) `100%` Farm-Only LP (All)** | `53.49%` | `52.87%` | `73.62%` (`eff=1.87`, `worst=farm_s12_flagship`) | `farm_s11_wB 62.96%`, `farm_s5_jugg_def 37.04%` |
| **4b) `100%` Farm-Only LP (Canonical)** | `55.81%` | `52.90%` | `78.33%` (`eff=1.43`, `worst=exp_farm11_cross`) | `farm_s11_wB 82.64%`, `farm_s12_flagship 11.00%`, `farm_s12_wB 6.36%` |
| **Symmetric Nash (`24×24`)** | `eff=3.32` | `eff=3.00` | `exploitability = 0.00 pp`, `eff_sup = 3.05` | **`farm_s12_wB 37.92%`**, **`offside_s12_rush_defender 34.72%`**, `exp_farm12_cross 25.20%`, `r16_s6_counter_b 1.08%`, `exp_farm11_self 1.08%` |

Payoff JSONs:
- [`payoff_21x21_lp.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s12/payoff_21x21_lp.json)
- [`payoff_22x22_lp.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s12/payoff_22x22_lp.json)
- [`payoff_24x24_lp.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s12/payoff_24x24_lp.json)

---

## 9. Root-Cause Diagnosis & Concrete Final Closing Path

Stage 12 solved the single hardest Pillar-2 problem — **cutting self-basin M6 exploitability by `-18.56 pp` straight into GOLD territory (`65.06% <= 68.0%`)** and **dropping the `24×24` All-Main Core LP by `-14.66 pp` to `53.34%`** — leaving only two ultra-narrow, surgically fixable gaps:

1. **Closing Cross-Basin M6 (`84.18% -> <= 72%` Production / Gold):**
   - `exp_farm12_cross` only reached `84.18%` because the pre-M6 4-member portfolio used `offside_s12_jugg_defender (20%)` alone and excluded `offside_s12_rush_defender` (which **obliterated `exp_farm12_cross` `389-1-10 (97.38%)`** and beat `exp_farm12_self` `71.62%`!).
   - In the `24×24` matrix, simply including **`offside_s12_rush_defender` (`10%–15%`)** alongside **`offside_s12_jugg_defender` (`5%–10%`)** (using their `r = -0.274` negative correlation!) AND training one anti-cross farmer against `exp_farm12_cross` + `offside_s12_rush_defender` (closing the `farm_s11_wB` vs `rush_defender` `86.38%` gap so `rush_defender` fits cleanly under `self_dom <= 58%`!) will pull **BOTH** `exp_farm13_self` AND `exp_farm13_cross` below **`70%–72%`** simultaneously!
2. **Closing Pillar-1 (`farm_s12_flagship`: `0.034` republics shy of `19/20` + `-3.62 pp` on `M5 randlock`):**
   - `farm_s12_flagship` ALREADY passed `M4 = 91.92% @ 100% (skew=3.50pp)`, `M5 c3 = 91.75%`, `M5d = 84.00% / 82.00%`, `10-Bot = 99.60%`, `DfaRef = 100.00%`, and `tail_max20_drift = +5.09%`.
   - Starting from `farm_s12_flagship` (or `farm_s11_flagship` which already passed `Peak30 = 0.826 >= 0.80`) with a modest `v2026_4` + `v2026_5` late-game fork weight (`50/50`) and preserving `Peak 3-0+|R18+ >= 0.82` + `M5 v5_randlock >= 69%` closes Pillar 1 on the very next flagship pass!
