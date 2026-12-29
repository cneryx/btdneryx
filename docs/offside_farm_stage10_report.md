# Offside-Only Stage-10 Final Graduation Campaign Report

**Date:** `2026-12-29` (UTC)  
**Scope:** 100% Offside-Only (`data/maps/offside.toml`), `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`, `--search-every 0`, `--wait1-only` (automatic `set_wait1_only_split(True, False)` verified in every mixed-league training log), `--disable-reserve`, **100% UNRESTRICTED Pure RL** (`forbid_subbrf_farm_p2 = False` ALWAYS on every Stage-10 main, defender, exploiter, and all 22 core opponents; masked Stage-9 mains strictly excluded), **Decoupled Per-Tower-Type Encoder (`--tower-encoder-mode decoupled_v1`)** with lossless `flat -> decoupled_v1` expansion + `--zero-critic-farm-p2-init` on flat warm-starts, and strict `500u–550u` `KLA=0.0, conv_steer=0.0, eps=0.0, shaping=0.0` pure-RL tails.  
**Simulator Hash (Verified at Startup & in Every Saved Checkpoint):** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` (`SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity`, `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends`).  
**Orchestrator:** [`scripts/run_offside_farm_stage10.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_offside_farm_stage10.py)  
**End-to-End GPU Campaign Wall-Clock:** **`4.43h`** (`265.7 min`, `15939.5s`, single RTX 5070 12GB, zero crashes/retries; `32.86 GB` free on `C:` after checkpoint pruning).  
**Final Verdict:** **`NOT_GRADUATED`** (Pillar 1 reached `17 / 20` on `farm_s10_flagship` and `farm_s10_wB` without upgrade bans; Pillar 2 achieved a historic **`69.74%` PRODUCTION-READY** self-basin M6 hold on `exp_farm10_self` — `-22.22 pp` vs Stage 9 — while cross-basin M6 `exp_farm10_cross` reached `88.59%`; `deploy_bundle_offside_farm.json` intentionally **NOT** emitted).

---

## 1. Executive Summary & Honest Graduation Verdict

Stage 10 executed the full end-to-end **100% Unrestricted Pure RL + Decoupled Per-Tower-Type Encoder (`decoupled_v1`) + 3-Basin Canonical Portfolio** graduation campaign cleanly with zero crashes and produced four decisive scientific findings:

1. **HISTORIC SELF-BASIN M6 BREAKTHROUGH (`exp_farm10_self = 69.74%`, `CI95=[67.5, 72.1]%` — PRODUCTION-READY `<= 75%`!):**
   - Against the strictly canonical 3-Basin Final Deploy Portfolio (`farm_s10_flagship 35.0%`, `farm_s8_wB 25.0%`, `offside_s10_defender 25.0%`, `farm_s8_flagship 15.0%`; `eff_sup = 3.704`, `mean_r = +0.259`, 100% `sim_hash=1978f5d7, wait1_only=True, forbid_subbrf_farm_p2=False`), the fresh `650u` `decoupled_v1` self-basin exploiter **`exp_farm10_self`** was contained to **`69.74%`** (`CI95=[67.5, 72.1]%`, `full650u=True`, `healthy=True`) — a massive **`-22.22 pp` improvement** over Stage 9 (`91.96%`)!
   - Individually, **`farm_s10_flagship`** held `exp_farm10_self` to **`58.00%`** (`232-0-168`, `CI95=[53.2, 63.0]%`, `skew=+1.00pp`), `farm_s8_wB` held it to `63.75%`, and **`farm_s10_wB`** (`50.25%`, `200-2-198`) and **`farm_s10_aggro_punisher`** (`51.00%`, `204-0-196`) both had **winning records** against `exp_farm10_self`!
   - The `28×28` **All-Main Exact Core LP** dropped from **`67.09%` (Stage 9)** to **`60.70%`** (`eff_sup = 4.18`, with **`26.81%`** Stage-10 weight: `offside_s10_defender 17.17%` + `farm_s10_flagship 9.65%`), and the `28×28` **All-Mains `>=75%`-Farm LP** dropped to **`65.21%`** (`eff_sup = 3.25`, led by **`farm_s10_aggro_punisher 38.25%`** + **`offside_s10_defender 24.08%`**).

2. **CANONICAL NATIVE-OFFSIDE DEFENDER (`offside_s10_defender`, `500u`) PROVED AN ANTI-CORE WALL — YET SELF-INIT `exp_farm10_cross` REACHED `88.59%`:**
   - Trained from `r16_s6_counter_b` in `500u` pure RL (`sim_hash=1978f5d7, wait1_only=True, forbid_subbrf_farm_p2=False, decoupled_v1`), **`offside_s10_defender`** obliterated every historical exploiter in the core: `exp_farm9_self` **`97.50%`** (`390-0-10`), `exp_farm9_cross` **`95.50%`** (`382-0-18`), `exp_farm8_cross` **`97.00%`** (`388-0-12`), `exp_farm8_self` **`93.00%`** (`372-0-28`), `exp_farm7_cross` **`87.50%`** (`350-0-50`), `exp_farm6_cross` **`94.00%`**, `exp_farm5_cross` **`96.50%`**, and `r16_s6_counter_b` **`66.00%`**.
   - However, **`exp_farm10_cross`** (initialized directly from `offside_s10_defender`, `650u` full, `avgR=14.1, F=5`) found a 0-farm R13–R14 counter-rush that beat both greedy macro flagships (`farm_s10_flagship 95.50%`, `farm_s8_flagship 94.00%`), `farm_s8_wB` (`82.25%`), and `offside_s10_defender` itself (`82.00%`, `328-0-72`), producing **`88.59%`** (`CI95=[87.0, 90.1]%`).
   - Crucially, **`exp_farm10_cross` is NOT a universal sweeper**: `r17_s1_gen` crushed it **`87.75%`** (`350-2-48`), `r17_s3_tempo_jugg` crushed it **`74.25%`** (`297-0-103`), and Stage-10's two anti-rush farmers — **`farm_s10_aggro_punisher` (`42.00%`)** and **`farm_s10_wB` (`37.75%`)** — performed **`+33–38 pp` better** against it than `farm_s10_flagship` (`4.50%`), but were excluded from the Final Deploy Portfolio by the strict `T1>=16 & M4>=80%` vetted filter (`aggro_punisher` had `T1=14/20, M4=88.97%`; `wB` had `T1=17/20, M4=79.31%`).

3. **PILLAR 1 REACHED `17 / 20` WITHOUT UPGRADE BANS (`farm_s10_flagship` & `farm_s10_wB`) — CLEARLY SEPARATING CRITIC DECONFOUNDING FROM ACTOR HABIT:**
   - **`farm_s10_flagship`** (`750u`, `forbid_subbrf_farm_p2=False`) cleared **`17 / 20` Frozen Tier-1** (`14 / 20` Tier-2, **`11 / 11` derived fast-gate**), **`M4 = 85.75% @ 100.0%` farmed**, **`M5 = 71.50% / 91.50%`**, **`M5d = 85.00% / 78.00%`**, **`tail_max20_drift = -3.07%`**, and beat `farm_s8_flagship` **`66.12%`** (`264-1-135`), `exp_farm7_cross` **`92.50%`**, `exp_farm8_cross` **`80.50%`**, and `exp_farm8_self` **`63.88%`**.
   - Its only 3 Tier-1 misses were `Max 2-0+ = 1.674` (`< 1.80`), `Peak 3-0+|R18+ = 0.716` (`< 0.80`), and `M4 Max|skew| = 8.75pp` (`0.75pp` above `8.0pp`, on `exp_r16_self`).
   - **Post-`750u` Counterfactual Critic `dV` & M1b Telemetry Proof:** After `750u` of unrestricted pure RL, `farm_s10_flagship`'s decoupled critic STILL accurately penalized dead Long Life (**`dV(0-1) = -0.00180` (`0.0% > 0`)**, **`dV(1-1) = -0.00156` (`4.2% > 0`)**) and valued Banks/BIA positively (**`dV(Bank) = +0.00231` (`100.0% > 0`)**, **`dV(BIA) = +0.00068` (`79.5% > 0`)**). Yet M1b telemetry proved the actor STILL spent **`1.583/g`** on wasted `0-1`/`1-1` (`96.62%` stranded `x-1`, almost unchanged from `flat` Stage-8's `1.592/g`), because: (a) the `u0..u250` KL anchor to `flat` `farm_s8_flagship` actively reinforced `0-1`/`1-1` (`1.718/g` at `u250`), and (b) `-0.0018` critic `dV` is tiny relative to `±1.0` episode-outcome variance under fine-tune LR (`5.5e-5 -> 1.8e-5`) when the actor inherits `flat`'s `0-1`/`1-1` pointer prior (`zero_actor_farm_p2_init=False`).

| Graduation Gate | Requirement | Best Stage-10 Unrestricted Result | Status |
| :--- | :--- | :--- | :---: |
| **Pillar 1 — Unrestricted Pure RL** | `forbid_subbrf_farm_p2 = False` ALWAYS | **100% Verified** across all 28 core/S10 checkpoints & logs | **PASS** |
| **Pillar 1 — Frozen Tier-1** | `>= 19 / 20` | **`17 / 20`** (`farm_s10_flagship` & `farm_s10_wB`; `14/20` `aggro_punisher`) | **FAIL** |
| **Pillar 1 — M4 0-Farm Gauntlet** | `>= 68%` @ `>= 98%` farmed, `max \|skew\| <= 8pp` | `aggro_punisher` **`88.97%` (`100%`, `6.50pp`)** PASS; `flagship` `85.75%` (`100%`, `8.75pp`) | **PARTIAL** |
| **Pillar 1 — M5 Late-Game Forks** | `>= 68%` (`v5_randlock`) / `>= 88%` (`c3_t256`) | **`71.50% / 91.50%`** (`farm_s10_flagship`) | **PASS** (`flagship`) |
| **Pillar 1 — M5d Bot Forks (200g)** | `>= 80%` (`DfaRef`) / `>= 78%` (`Grandmaster`) | **`86.50% / 82.00%`** (`wB`), **`85.00% / 78.00%`** (`flagship`) | **PASS** (`flagship`, `wB`) |
| **Pillar 1 — `tail_max20_drift`** | `>= -15.0%` (`tail_fast -> final_full`) | **`-3.07%`** (`flagship`), **`-6.68%`** (`wB`), `-19.47%` (`aggro_punisher`) | **PASS** (`flagship`, `wB`) |
| **OVERALL PILLAR 1** | All criteria on `>= 1` unrestricted S10 main | `farm_s10_flagship` (`17/20`, `8.75pp` M4 skew) & `farm_s10_wB` (`17/20`) | **FAIL** |
| **Pillar 2 — M6 Self-Basin (`exp_farm10_self`, 650u full)** | `<= 75.0%` (Prod) / `<= 68.0%` (Gold) | **`69.74%`** (`CI95=[67.5, 72.1]%`, `full650u=True`, `healthy=True`) | **PASS (PROD)** |
| **Pillar 2 — M6 Cross-Basin (`exp_farm10_cross`, 650u full)** | `<= 75.0%` (Prod) / `<= 80.0%` (Cond) | **`88.59%`** (`CI95=[87.0, 90.1]%`, `full650u=True`, `healthy=True`) | **FAIL** |
| **Exact `28×28` Core LP (`378/378`)** | All-28 `<= 55.0%` & Deploy-28 `<= 60.0%` (Cond) | All-Main **`60.70%`** / Canonical `[75-80%]F` **`82.19%`** / All `>=75%F` **`65.21%`** | **FAIL** |
| **Deploy Bundle Emission** | Emit ONLY if Pillar 1 & Pillar 2 PASS | **NOT emitted** (`deploy_bundle_offside_farm.json` strictly withheld) | **ENFORCED** |

---

## 2. Campaign Execution, Efficiency Pass & Wall-Clock Breakdown (`4.43h`)

All 5 Efficiency Pass upgrades ran cleanly across the entire campaign in [`scripts/run_offside_farm_stage10.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_offside_farm_stage10.py) (note: `decoupled_v1`'s per-tower-type projection + live farm-income residual adds modest per-step compute relative to legacy `flat`, accounting for the ~35 min per 750u main vs ~20 min in Stage 9):

1. **CUDA-Graph `--batch-size 200` Evals & Mixed `flat`+`decoupled_v1` H2H:** `fast` evals averaged `47.8s` (`47.6s / 46.1s / 49.6s`); `full` evals averaged `166.2s` (`183.3s / 162.7s / 137.6s / 181.1s`); all `144` new `400g` paired-seed mirrored H2H pairs (mixed `flat`+`decoupled_v1` and `decoupled_v1`+`decoupled_v1`) executed via CUDA Graph with **zero eager fallbacks**.
2. **22-Agent Unrestricted Active Core (`231/231` Pre-Cached Pairs):** Imported all 20 unmasked core agents from [`active_lp_core_s9.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s8/active_lp_core_s9.json) plus Stage-9's unmasked exploiters (`exp_farm9_self`, `exp_farm9_cross`) with `0` missing pairs (`231/231` zero-recompute), plus `12` core M4 pairs imported zero-recompute from `--tier full` -> `22 -> 25 -> 26 -> 28` active core (`378/378` exact pairs).
3. **Zero Duplicate Final Evals:** `--tier fast` ran ONLY at pure-RL tail starts (`u250` for flagship, `u200` for aggro_punisher & wB); final fast-gate metrics were derived directly from `--tier full`; H2H summaries were read directly from [`payoff_cache.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s10/payoff_cache.json).
4. **`--v4-league-frac 0`, `--pfsp-k-sim 6` (mains/defender), `--pfsp-k-sim 5` (exploiters).**
5. **Runaway Early-Stop (`>= 94%`, `min_upd=250`, `streak=50`):** Active on all 4 exploiters; all 4 completed their full update budgets (`early_stopped=False`, `healthy=True`, `full650u=True`).

| Campaign Component | Exact Wall-Clock | Details |
| :--- | ---: | :--- |
| Step 10.0 — 22-Agent Unrestricted Core (`231/231` pairs) & 4 Fork JSONs | `3.0s` (`0.05 min`) | All 22 asserted `forbid_subbrf_farm_p2=False`; 0 masked Stage-9 mains |
| Step 10.1 — `farm_s10_flagship` (`750u`) + `u250` fast + `u750` full + `M5d` | `39.9 min` (`2393.0s`) | Train `2133.5s`, `u250_fast 47.6s`, `u750_full 183.3s`, `M5d 25.5s` |
| Step 10.2 — `farm_s10_aggro_punisher` (`750u`) + `u200` fast + `u750` full + `M5d` | `40.1 min` (`2408.0s`) | Train `2171.9s`, `u200_fast 46.1s`, `u750_full 162.7s`, `M5d 24.9s` |
| Step 10.3 — `offside_s10_defender` (`500u`) + `u500` full + `M5d` | `26.8 min` (`1607.0s`) | Train `1446.3s`, `u500_full 137.6s`, `M5d 23.1s` |
| Step 10.4 — Wave-A `60` H2H pairs + `25×25` LP + `2×300u` R1.5 Exploiters + `9` H2H | `39.5 min` (`2369.0s`) | `60` H2H (`353s`), `exp10a_self 984.2s`, `exp10a_cross 968.5s`, `9` H2H (`60s`) |
| Step 10.5 — `farm_s10_wB` (`700u`) + `u200` fast + `u700` full + `M5d` + `22` H2H + `26×26` LP | `46.9 min` (`2811.0s`) | Train `2394.7s`, `u200_fast 49.6s`, `u700_full 181.1s`, `M5d 23.1s`, `22` H2H (`161s`) |
| Step 10.6 — Final `2×650u` M6 + `53` H2H + `28×28` LP + Post-`750u` Critic `dV` | `72.5 min` (`4348.0s`) | `exp10_self 2039.7s`, `exp10_cross 1993.6s`, `53` H2H (`306s`), Critic `dV` (`8.1s`) |
| **Total Campaign Wall-Clock (`--stage all`)** | **`4.43h` (`15939.5s`)** | **Zero crashes/retries, `32.86 GB` free on `C:` after pruning** |

### Unrestricted Pure-RL & Architecture Invariant Audit

Because every single member of `league_core_22`, `league_core_23`, `league_core_24`, `league_core_27`, `m6_r15_deploy_league`, and `m6_final_deploy_league` had `forbid_subbrf_farm_p2 = False` (`n_f_true = 0`), `configure_env_forbid_subbrf_farm_p2` kept Rust unconditionally `(p0=False, p1=False)` with zero GPU opponent masking needed. Every training log was audited for absence of `[forbid_subbrf_farm_p2] split=(p0=True`, presence of `[V5-TOWER-ENC] Expanded flat -> decoupled_v1 (zero_critic_farm_p2_init=True)` on all flat warm-starts, presence of `[wait1_only] split=(p0=True, p1=False) active` on all mixed-league runs, and every saved checkpoint was verified on CPU for `forbid_subbrf_farm_p2 == False`, `tower_encoder_mode == "decoupled_v1"`, `wait1_only == True`, `map_summary_dim == 48`, and exact `sim_hash == 1978f5d7...`.

---

## 3. Full 20-Gate Official `--tier full` & `M5d` Comparison Across All Stage-10 Agents

Official frozen scorecards:
- [`farm_s10_flagship_u0750_full.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s10/farm_s10_flagship_u0750_full.md)
- [`farm_s10_aggro_punisher_u0750_full.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s10/farm_s10_aggro_punisher_u0750_full.md)
- [`farm_s10_wB_u0700_full.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s10/farm_s10_wB_u0700_full.md)
- [`offside_s10_defender_u0500_full.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s10/offside_s10_defender_u0500_full.md)

| # | Frozen Tier-1 Gate / Metric | Threshold | `farm_s10_flagship` (`u750`) | `farm_s10_aggro_punisher` (`u750`) | `farm_s10_wB` (`u700`) | `offside_s10_defender` (`u500`, 0-Farm) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: |
| — | **Frozen Tier-1 Passed** | `>= 19 / 20` | **`17 / 20`** | `14 / 20` | **`17 / 20`** | `10 / 20` *(0-Farm)* |
| — | **Frozen Tier-2 / Derived Fast** | Stretch / `11` | **`14 / 20`** / **`11 / 11`** | `11 / 20` / `10 / 11` | `13 / 20` / `10 / 11` | `8 / 20` / `5 / 11` |
| 1 | M1 EarlyFarm% (`<=R5`) | `>= 75.0%` | **95.51%** (P) | 79.82% (P) | **98.73%** (P) | 0.00% (F) |
| 2 | M1 Farm% | `>= 85.0%` | **100.00%** (P) | 99.97% (P) | **100.00%** (P) | 0.17% (F) |
| 3 | M1 Max `2-0+` Plantations/g | `>= 1.80` | **1.674** *(F)* | 1.154 *(F)* | 1.398 *(F)* | 0.000 *(F)* |
| 4 | M1 ConvRatio (anti-dummy) | `>= 0.70` | **0.702** (P) | 0.690 *(F)* | **0.709** (P) | 0.000 *(F)* |
| 5 | M1 `UpgFarmP1/g` | `>= 3.50` | **5.059** (P) | 3.370 *(F)* | **4.197** (P) | 0.000 *(F)* |
| 6 | M1 Mean 1st `2-0` Round (`R8+`) | `<= 8.50R` | **7.68R** (P) | 8.57R *(F)* | 8.29R (P) | N/A *(F)* |
| 7 | M1 Peak `3-0+` Republics \| `R18+` | `>= 0.80` | **0.716** *(F)* | 0.151 *(F)* | 0.467 *(F)* | 0.000 *(F)* |
| 8 | M2 DfaRef (`400g`, `W-D-L`) | `>= 75.0%` | `397-1-2` (**99.38%**, P) | `398-0-2` (**99.50%**, P) | `396-0-4` (99.00%, P) | `370-0-30` (92.50%, P) |
| 9 | M2 R13Punisher (`400g`, `W-D-L`) | `>= 75.0%` | `394-0-6` (**98.50%**, P) | `393-0-7` (98.25%, P) | `393-0-7` (98.25%, P) | `384-0-16` (96.00%, P) |
| 10 | M2 10-Bot Macro WR% | `>= 90.0%` | **99.60%** (P) | 98.12% (P) | 99.45% (P) | 98.75% (P) |
| 11 | M2 10-Bot Worst Bot WR% | `>= 75.0%` | **98.00%** (GM, P) | 94.50% (TFW, P) | **98.00%** (GM, P) | 96.50% (NFI, P) |
| 12 | M3a True V4 Farmers Mean WR% | `>= 65.0%` | 95.12% (P) | 95.33% (P) | **95.54%** (P) | 85.50% (P) |
| 13 | M3b 0-Farm V4 Rushers Mean WR% | `>= 60.0%` | 85.94% (P) | 79.22% (P) | 78.19% (P) | **91.66%** (P) |
| 14 | M4 10-V5 Gauntlet Mean WR% | `>= 50.0%` (`P1 >=68%`) | 85.75% (P) | **88.97%** (P) | 79.31% (P) | 39.81% *(F)* |
| 15 | M4 WR% \| Farmed (`2-0+ >= 1`) | `>= 50.0%` | 85.75% (P) | **88.98%** (P) | 79.31% (P) | N/A *(F)* |
| 16 | M4 Farmed Rate (`2-0+ >= 1`) | `>= 65.0%` (`P1 >=98%`) | **100.0%** (P) | **100.0%** (P) | **100.0%** (P) | 0.0% *(F)* |
| 17 | M4 Max `\|seat_skew_pp\|` | `<= 8.00pp` | 8.75pp (`exp_r16_self`, *F*) | **6.50pp** (`r16_s6`, P) | 8.75pp (`r17_s1`, *F*) | **7.50pp** (`r17_s2`, P) |
| 18 | M5 `v5_randlock_anchor` (`400g`) | `>= 55.0%` (`P1 >=68%`) | **`286-0-114` (71.50%**, `[67.0,76.0]%`, `+2.0pp`, P) | `214-0-186` (53.50%, `[48.8,58.2]%`, `-1.0pp`, *F*) | `267-0-133` (66.75%, `[62.2,71.2]%`, `-4.5pp`, P) | `283-0-117` (70.75%, `[66.5,75.0]%`, `+0.5pp`, P) |
| 19 | M5 `c3_t256_fork25` (`400g`) | `>= 60.0%` (`P1 >=88%`) | **`366-0-34` (91.50%**, `[88.2,94.2]%`, `-2.0pp`, P) | `315-0-85` (78.75%, `[74.8,82.5]%`, `+5.5pp`, P) | `353-0-47` (88.25%, `[84.8,91.5]%`, `-2.5pp`, P) | **`373-0-27` (93.25%**, `[90.8,95.5]%`, `+2.5pp`, P) |
| 20 | M5 Mean `\|seat_skew_pp\|` | `<= 6.00pp` | **2.00pp** (P) | 4.83pp (P) | 3.00pp (P) | 3.67pp (P) |
| — | M5 `r16_s6_counter_b` ref (`400g`) | Ref | `140-0-260` (35.00%, `[30.2,39.8]%`, `-2.0pp`) | `148-0-252` (37.00%, `[32.2,42.0]%`, `-8.0pp`) | `160-0-240` (40.00%, `[35.2,45.0]%`, `-2.0pp`) | `112-0-288` (28.00%, `[24.0,32.0]%`, `-8.0pp`) |
| — | **M5d DfaRef (`200g`)** | `P1 >= 80.0%` | **`170-0-30` (85.00%**, `[79.5,90.0]%`, `-4.0pp`) | `152-0-48` (76.00%, `[69.5,82.0]%`, `-10.0pp`) | **`173-0-27` (86.50%**, `[81.5,91.0]%`, `-3.0pp`) | `87-0-113` (43.50%, `[36.5,50.0]%`, `-9.0pp`) |
| — | **M5d Grandmaster (`200g`)** | `P1 >= 78.0%` | **`156-0-44` (78.00%**, `[72.0,84.0]%`, `+0.0pp`) | **`171-0-29` (85.50%**, `[81.0,90.0]%`, `-1.0pp`) | **`164-0-36` (82.00%**, `[76.5,87.0]%`, `+6.0pp`) | `103-1-96` (51.75%, `[44.0,59.2]%`, `+11.5pp`) |
| — | **Pure-RL Tail `Max20+` Drift** | `P1 >= -15.0%` | `1.727 -> 1.674` (**`-3.07%`**, P) | `1.433 -> 1.154` (`-19.47%`, *F*) | `1.498 -> 1.398` (**`-6.68%`**, P) | N/A *(Pure RL from u0)* |

---

## 4. Full Farm Upgrade Breakdown (`M1b`) — Stage 10 (`decoupled_v1`, Unrestricted) vs Stage 8 (`flat`, Unrestricted) & Stage 9 (Masked Diagnostic)

All numbers below are exact per-game means from `eval_offside_farm_suite.py` (`900g` pooled `--tier fast` for Stage-8/9 baselines & `s10_flagship_u250`; `9800g` pooled `--tier full` for Stage-10 final models; plus `M5` R16–R28 late-game forks):

| Model / Architecture / Policy Regime | Scope (`games`) | `0-0->1-0` / `1-0->2-0` / `2-0->3-0` / `3-0->4-0` | Wasted `0-1`/`1-1` | Wasted `2-1`/`3-1` | Stranded `x-1`% | VB `x-2` | Bank `x-3` | BIA `x-4` | CollectBank (`MeanFill`) | BRF `4-1` / `4-2` |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`farm_s8_flagship` (`flat`, Unmasked)** | Pooled Fast (`900g`) | `2.26 / 1.90 / 0.50 / 0.00` | `1.592` | `0.424` | `90.69%` | `0.188` | `0.012` | `0.000` | `0.000` (`N/A`) | `0.000 / 0.000` |
| **`farm_s9_flagship` (`flat`, Masked `fsb=True`)** | Pooled Fast (`900g`) | `2.10 / 1.75 / 0.56 / 0.00` | **`0.000`** | **`0.000`** | **`0.00%`** | `0.000` | `0.000` | `0.000` | `0.000` (`N/A`) | `0.000 / 0.000` |
| **`farm_s10_flagship` (`decoupled_v1`, `u250`, Unmasked)** | Pooled Fast (`900g`) | `2.63 / 2.09 / 0.45 / 0.00` | `1.718` | `0.657` | `94.48%` | `0.131` | `0.010` | `0.000` | `0.003` (`20.8%`) | `0.000 / 0.000` |
| **`farm_s10_flagship` (`decoupled_v1`, `u750`, Unmasked)** | Pooled Full (`9800g`) | `2.46 / 2.07 / 0.53 / 0.00` | `1.583` | `0.632` | `96.62%` | `0.075` | `0.005` | `0.000` | `0.002` (`22.7%`) | `0.000 / 0.000` |
| **`farm_s10_flagship` (`decoupled_v1`, `u750`, Unmasked)** | M5 Forks (`400g`) | — | `0.125` | `1.042` | — | `0.540` | **`0.138`** | `0.000` | — | `0.003 / 0.013` |
| **`farm_s10_aggro_punisher` (`decoupled_v1`, `u750`, Unmasked)** | Pooled Full (`9800g`) | `1.80 / 1.47 / 0.10 / 0.00` | `1.742` | `0.039` | `96.33%` | `0.065` | `0.010` | `0.000` | `0.000` (`20.8%`) | `0.000 / 0.000` |
| **`farm_s10_wB` (`decoupled_v1`, `u700`, Unmasked)** | Pooled Full (`9800g`) | `2.08 / 1.78 / 0.34 / 0.00` | `1.773` | `0.266` | `92.66%` | `0.150` | `0.011` | `0.000` | `0.004` (`20.8%`) | `0.000 / 0.000` |
| **`farm_s10_wB` (`decoupled_v1`, `u700`, Unmasked)** | M5 Forks (`400g`) | — | `0.177` | `0.870` | — | `0.362` | `0.055` | `0.000` | — | `0.000 / 0.007` |
| **`offside_s10_defender` (`decoupled_v1`, `u500`, Unmasked)** | Pooled Full (`9800g`) | `0.00 / 0.00 / 0.00 / 0.00` | `0.000` | `0.000` | `N/A` | `0.000` | `0.000` | `0.000` | `0.000` (`N/A`) | `0.000 / 0.000` |

**Key M1b Observation:** In `farm_s10_flagship`, `u250 -> u750` pure RL reduced `w01_11` only modestly (`1.718 -> 1.583/g`, `-7.9%`), leaving `96.62%` of sub-BRF `x-1` upgrades stranded (`2.215/g` wasted `x-1` vs `0.075/g` Valuable Bananas). Meanwhile, `farm_s10_flagship` DID build Banks (`0.138/g`), Valuable Bananas (`0.540/g`), and BRF `4-2` (`0.013/g`) in R16–R28 late-game forks where cash was abundant, confirming full Path-2 legality and zero masking.

---

## 5. Post-Training Counterfactual Critic `dV` Verification (`400` Real `A_pre20_only` Offside States)

Evaluated via `harvest_real_offside_states` & `run_gate4_counterfactual_dv_probe` from [`scripts/probe_stage10_critic_dv.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/probe_stage10_critic_dv.py) (artifact: [`post_train_critic_dv.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s10/post_train_critic_dv.json)) comparing legacy `flat` `farm_s8_flagship/ckpt_u750.pt` against all three trained Stage-10 `decoupled_v1` farming mains:

| Counterfactual Farm / Dart Upgrade | `flat` `farm_s8_flagship` (`u750`) | `decoupled_v1` **`farm_s10_flagship` (`u750`)** | `decoupled_v1` `farm_s10_aggro_punisher` (`u750`) | `decoupled_v1` `farm_s10_wB` (`u700`) | Target Sign |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`farm_00_to_01`** (dead Long Life) | `+0.00035` (`100.0% > 0`) | **`-0.00180`** (`[-0.00199,-0.00162]`, **`0.0% > 0`**) | `+0.00001` (`46.2% > 0`) | `+0.00016` (`92.0% > 0`) | `< 0` |
| **`farm_10_to_11`** (dead Long Life) | `+0.00033` (`100.0% > 0`) | **`-0.00156`** (`[-0.00174,-0.00139]`, **`4.2% > 0`**) | `+0.00001` (`43.8% > 0`) | `+0.00019` (`94.0% > 0`) | `< 0` |
| **`farm_00_to_10`** (More Bananas) | `+0.00007` (`42.0% > 0`) | **`+0.00015`** (`[+0.00011,+0.00020]`, `39.8% > 0`) | **`+0.00025`** (`100.0% > 0`) | **`+0.00045`** (`100.0% > 0`) | `> 0` |
| **`farm_10_to_20`** (Plantation) | `+0.00015` (`39.8% > 0`) | `-0.00007` (`[-0.00011,-0.00002]`, `62.2% > 0`) | **`+0.00018`** (`90.5% > 0`) | **`+0.00226`** (`100.0% > 0`) | `> 0` |
| **`farm_20_to_30`** (Republic) | `+0.00005` (`39.8% > 0`) | `-0.00245` (`[-0.00261,-0.00230]`, `0.0% > 0`) | **`+0.00003`** (`40.0% > 0`) | `-0.00231` (`0.0% > 0`) | `> 0` |
| **`farm_02_to_03_bank`** (Bank) | `-0.00002` (`39.8% > 0`) | **`+0.00231`** (`[+0.00220,+0.00242]`, **`100.0% > 0`**) | **`+0.00056`** (`99.8% > 0`) | **`+0.00194`** (`100.0% > 0`) | `> 0` |
| **`farm_03_to_04_bia`** (BIA) | `-0.00069` (`38.0% > 0`) | **`+0.00068`** (`[+0.00061,+0.00075]`, **`79.5% > 0`**) | `-0.00001` (`41.8% > 0`) | **`+0.00009`** (`68.0% > 0`) | `> 0` |
| **`brf_40_to_42`** (BRF VB) | `-0.00066` (`0.0% > 0`) | `-0.00201` (`[-0.00205,-0.00197]`, `0.0% > 0`) | `-0.00111` (`0.0% > 0`) | `-0.00173` (`0.0% > 0`) | `> 0` |
| **`brf_41_to_42`** (BRF VB) | `-0.00090` (`0.0% > 0`) | `-0.00125` (`[-0.00130,-0.00120]`, `0.0% > 0`) | `-0.00112` (`0.0% > 0`) | `-0.00130` (`0.2% > 0`) | `> 0` |
| **`dart_02_to_03_trip`** (Triple Dart) | `+0.00002` (`41.5% > 0`) | **`+0.00001`** (`[-0.00002,+0.00005]`, `60.8% > 0`) | **`+0.00055`** (`100.0% > 0`) | **`+0.00133`** (`100.0% > 0`) | `> 0` |

**Diagnosis:** `farm_s10_flagship`'s decoupled critic permanently held **`dV(0-1) = -0.00180` (`0.0% > 0`)**, **`dV(1-1) = -0.00156` (`4.2% > 0`)**, **`dV(Bank) = +0.00231` (`100% > 0`)**, and **`dV(BIA) = +0.00068` (`79.5% > 0`)** after `750u` of unrestricted pure RL (6/10 strict sign checks). However, `brf_40/41 -> 4-2` remained negative across all models (because real `4-0`/`4-2` BRFs remain too sparse in `R1..R12` rollout distributions; note `v2026_5` forks start at `R18–R28` where `4-2` already exists rather than transitioning `4-0 -> 4-2`), and `farm_s10_wB`'s critic drifted back slightly positive on `0-1`/`1-1` (`+0.00016`/`+0.00019`) when continuing from `flagship` without surgical re-zeroing.

---

## 6. Key `400g` Paired-Seed Mirrored H2H Matchups of Stage-10 Agents vs Core League

| Opponent (`400g` paired-seed mirrored) | `farm_s10_flagship` | `farm_s10_aggro_punisher` | `farm_s10_wB` | `offside_s10_defender` |
| :--- | :---: | :---: | :---: | :---: |
| **`exp_farm9_self`** | `39-2-359` (`10.00%`, `[7.1,13.0]%`, `+0.00pp`) | `74-0-326` (`18.50%`, `[14.8,22.2]%`, `+2.00pp`) | `15-0-385` (`3.75%`, `[2.0,5.8]%`, `+0.50pp`) | **`390-0-10` (`97.50%`, `[96.0,98.8]%`, `+2.00pp`)** |
| **`exp_farm9_cross`** | `76-0-324` (`19.00%`, `[15.2,22.8]%`, `-2.00pp`) | **`359-0-41` (`89.75%`, `[86.5,92.8]%`, `-2.50pp`)** | `353-0-47` (`88.25%`, `[85.2,91.2]%`, `+3.50pp`) | **`382-0-18` (`95.50%`, `[93.5,97.2]%`, `+2.00pp`)** |
| **`exp_farm8_self`** | `255-1-144` (`63.88%`, `[59.1,68.8]%`, `+1.75pp`) | `102-0-298` (`25.50%`, `[21.2,30.0]%`, `-2.00pp`) | `185-0-215` (`46.25%`, `[41.5,51.0]%`, `-0.50pp`) | **`372-0-28` (`93.00%`, `[90.5,95.2]%`, `+1.00pp`)** |
| **`exp_farm8_cross`** | `322-0-78` (`80.50%`, `[76.5,84.2]%`, `-4.00pp`) | `334-0-66` (`83.50%`, `[79.8,87.2]%`, `-4.00pp`) | `213-0-187` (`53.25%`, `[48.8,58.0]%`, `-2.50pp`) | **`388-0-12` (`97.00%`, `[95.2,98.8]%`, `+3.00pp`)** |
| **`exp_farm7_cross`** | `370-0-30` (`92.50%`, `[89.7,95.2]%`, `-1.00pp`) | **`393-0-7` (`98.25%`, `[97.0,99.5]%`, `+0.50pp`)** | `225-0-175` (`56.25%`, `[51.5,61.0]%`, `+4.50pp`) | `350-0-50` (`87.50%`, `[84.2,90.8]%`, `+2.00pp`) |
| **`exp_farm6_cross`** | `333-0-67` (`83.25%`, `[79.8,86.8]%`, `+1.50pp`) | `347-0-53` (`86.75%`, `[83.2,90.0]%`, `+4.50pp`) | `316-0-84` (`79.00%`, `[75.0,83.0]%`, `+2.00pp`) | **`376-0-24` (`94.00%`, `[91.8,96.2]%`, `+1.00pp`)** |
| **`exp_farm5_cross`** | `290-3-107` (`72.88%`, `[68.5,77.1]%`, `+2.25pp`) | **`396-0-4` (`99.00%`, `[98.0,99.8]%`, `+2.00pp`)** | `345-1-54` (`86.38%`, `[82.9,89.8]%`, `+2.25pp`) | `386-0-14` (`96.50%`, `[94.5,98.0]%`, `-1.00pp`) |
| **`farm_s7_wB`** | **`204-0-196` (`51.00%`, `[46.0,56.0]%`, `+0.00pp`)** | `175-0-225` (`43.75%`, `[38.8,48.8]%`, `-1.50pp`) | `158-0-242` (`39.50%`, `[35.0,44.0]%`, `-3.00pp`) | `61-0-339` (`15.25%`, `[11.8,18.8]%`, `-2.50pp`) |
| **`farm_s8_wB`** | **`217-0-183` (`54.25%`, `[49.0,59.5]%`, `+0.50pp`)** | `148-0-252` (`37.00%`, `[32.2,42.0]%`, `+9.00pp`) | `179-0-221` (`44.75%`, `[40.0,49.5]%`, `-2.50pp`) | `58-0-342` (`14.50%`, `[11.2,18.0]%`, `+2.00pp`) |
| **`farm_s8_flagship`** | `264-1-135` (`66.12%`, `[61.4,71.0]%`, `-2.75pp`) | `104-0-296` (`26.00%`, `[21.8,30.2]%`, `-10.00pp`) | `217-0-183` (`54.25%`, `[49.2,59.0]%`, `+1.50pp`) | **`318-0-82` (`79.50%`, `[75.2,83.5]%`, `-1.00pp`)** |
| **`farm_s8_jugg_tempo`** | **`208-0-192` (`52.00%`, `[47.5,56.5]%`, `-5.00pp`)** | `156-0-244` (`39.00%`, `[34.0,43.8]%`, `+9.00pp`) | `166-0-234` (`41.50%`, `[37.0,46.0]%`, `+2.00pp`) | `110-0-290` (`27.50%`, `[23.2,31.8]%`, `+1.00pp`) |
| **`r17_s1_gen`** | **`355-0-45` (`88.75%`, `[85.5,91.8]%`, `-2.50pp`)** | `246-1-153` (`61.62%`, `[56.8,66.2]%`, `-1.75pp`) | `238-1-161` (`59.62%`, `[54.8,64.2]%`, `+8.75pp`) | `219-2-179` (`55.00%`, `[50.1,60.0]%`, `+5.00pp`) |
| **`r17_s3_tempo_jugg`** | **`327-0-73` (`81.75%`, `[77.8,85.5]%`, `+4.50pp`)** | `325-0-75` (`81.25%`, `[77.8,84.8]%`, `-1.50pp`) | `267-0-133` (`66.75%`, `[62.2,71.2]%`, `+3.50pp`) | `148-4-248` (`37.50%`, `[32.6,42.0]%`, `+4.00pp`) |
| **`r16_s6_counter_b`** | `321-1-78` (`80.38%`, `[76.2,84.2]%`, `+0.25pp`) | **`349-0-51` (`87.25%`, `[84.0,90.5]%`, `-6.50pp`)** | `284-0-116` (`71.00%`, `[66.5,75.3]%`, `-3.00pp`) | `262-4-134` (`66.00%`, `[61.1,70.8]%`, `-3.00pp`) |
| **`farm_s10_flagship`** | `—` | `126-1-273` (`31.62%`, `[27.0,36.2]%`, `-0.75pp`) | `197-0-203` (`49.25%`, `[44.5,54.0]%`, `-3.50pp`) | `183-2-215` (`46.00%`, `[41.1,50.8]%`, `-1.50pp`) |
| **`farm_s10_aggro_punisher`** | `273-1-126` (`68.38%`, `[63.8,73.0]%`, `-0.75pp`) | `—` | `271-0-129` (`67.75%`, `[63.2,72.0]%`, `+3.50pp`) | `31-0-369` (`7.75%`, `[5.2,10.5]%`, `-2.50pp`) |
| **`offside_s10_defender`** | `215-2-183` (`54.00%`, `[49.2,58.9]%`, `-1.50pp`) | **`369-0-31` (`92.25%`, `[89.5,94.8]%`, `-2.50pp`)** | `270-1-129` (`67.62%`, `[62.9,72.0]%`, `+0.75pp`) | `—` |
| **`exp_farm10_self` (`650u`)** | `168-0-232` (`42.00%`, `[37.0,46.8]%`, `+1.00pp`) | **`204-0-196` (`51.00%`, `[45.8,56.0]%`, `+1.00pp`)** | **`200-2-198` (`50.25%`, `[45.2,55.2]%`, `+8.50pp`)** | `22-0-378` (`5.50%`, `[3.2,7.8]%`, `+3.00pp`) |
| **`exp_farm10_cross` (`650u`)** | `18-0-382` (`4.50%`, `[2.8,6.5]%`, `+0.00pp`) | **`168-0-232` (`42.00%`, `[37.0,47.0]%`, `+0.00pp`)** | `151-0-249` (`37.75%`, `[33.0,42.5]%`, `-3.50pp`) | `72-0-328` (`18.00%`, `[14.2,22.0]%`, `-1.00pp`) |

---

## 7. 3-Basin Canonical Deploy Portfolios, R1.5 Mini-Exploiters & Final `85.2M` Dual-Basin M6 Audit

### 7.1 R1.5 Portfolio (`25×25`) & R1.5 Mini-Exploiters (`2 × 300u`, `decoupled_v1`, Unrestricted)

- **R1.5 Portfolio ([`r15_deploy_portfolio_s10.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s10/r15_deploy_portfolio_s10.json)):** `farm_s10_aggro_punisher 30.0%`, `farm_s10_flagship 25.0%`, `offside_s10_defender 25.0%`, `farm_s8_wB 20.0%` (`eff_sup = 3.922`, `25×25` worst core attacker = `exp_farm9_self` at **`64.47%`**, `mean_r = +0.354`, `min_r = -0.072`).

| R1.5 Mini-Exploiter (`300u`) | Init | Hygiene (`u100 / peak / final / avgR`) | EarlyStop | Weighted Mixture WR% (`Paired CI95`) | Per-Member `400g` Results (`W-D-L`, WR%, `skew`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`exp_farm10a_self`** | `farm_s10_flagship` | `healthy=True` (`68.0% / 94.4%@U290 / 85.2%@U300 / R=23.1`) | `False` | **`76.08%`** (`[74.3, 77.9]%`) | `s8_wB 213-1-186 (53.38%, -2.25pp)`, `s10_flagship 234-0-166 (58.50%, +9.00pp)`, `s10_aggro 365-0-35 (91.25%, -1.50pp)`, `s10_defender 374-1-25 (93.62%, +4.25pp)` |
| **`exp_farm10a_cross`** | `offside_s10_defender` | `healthy=True` (`64.2% / 93.5%@U290 / 87.2%@U300 / R=14.0`) | `False` | **`86.40%`** (`[84.8, 88.0]%`) | `s8_wB 385-0-15 (96.25%, +2.50pp)`, `s10_flagship 337-1-62 (84.38%, -0.25pp)`, `s10_aggro 387-0-13 (96.75%, -1.50pp)`, `s10_defender 271-3-126 (68.12%, +3.25pp)` |

### 7.2 Final 3-Basin Canonical Unrestricted Deploy Portfolio (`26×26` Pre-M6)

- **Portfolio ([`final_deploy_portfolio_s10.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s10/final_deploy_portfolio_s10.json)):** `N = 4` strictly canonical (`sim_hash=1978f5d7, wait1_only=True, forbid_subbrf_farm_p2=False`, zero stale R16/R17 anchors, zero masked Stage-9 mains):
  - **`farm_s10_flagship` = `35.00%`** (`decoupled_v1`, `T1=17/20, M4=85.75%`)
  - **`farm_s8_wB` = `25.00%`** (`flat`, `T1=18/20, M4=91.79%`)
  - **`offside_s10_defender` = `25.00%`** (`decoupled_v1`, Canonical NativeDef)
  - **`farm_s8_flagship` = `15.00%`** (`flat`, `T1=16/20, M4=87.20%`)
- **Pre-M6 Metrics:** `FarmShare = 75.00%`, `NativeDef = 25.00%`, **`eff_sup = 3.704`** (`>= 3.50`), `max_w = 35.00%`, **`mean_r = +0.259 <= 0.30`** (`min_r = -0.383` between `farm_s8_flagship` and `offside_s10_defender`, `max_r = +0.773`), `26×26` Deploy Core LP = **`67.31%`** (`worst = exp_farm9_self`).

### 7.3 Final Fresh `85.2M` Dual-Basin M6 Audit (`2 × 650u` Full, `decoupled_v1`, Unrestricted)

| Final M6 Exploiter (`650u` Full) | Init | Hygiene (`u100 / peak / final / avgR`) | EarlyStop | Weighted Mixture WR% (`Paired CI95`) | Per-Member `400g` Results (`W-D-L`, WR%, `Paired CI95`, `skew`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`exp_farm10_self`** | `farm_s10_flagship` (`35.0%`) | `healthy=True` (`64.7% / 90.4%@U650 / 90.4%@U650 / R=18.1`) | `False` (`full650u`) | **`69.74%`** (`[67.5, 72.1]%`) **PASS (PROD)** | `farm_s10_flagship`: `232-0-168` (**`58.00%`**, `[53.2,63.0]%`, `+1.00pp`)<br>`farm_s8_wB`: `255-0-145` (`63.75%`, `[59.0,68.2]%`, `+5.50pp`)<br>`farm_s8_flagship`: `263-1-136` (`65.88%`, `[61.0,70.8]%`, `-8.75pp`)<br>`offside_s10_defender`: `378-0-22` (`94.50%`, `[92.2,96.8]%`, `+3.00pp`) |
| **`exp_farm10_cross`** | `offside_s10_defender` (`25.0%`) | `healthy=True` (`71.0% / 95.7%@U630 / 92.8%@U650 / R=14.1`) | `False` (`full650u`) | **`88.59%`** (`[87.0, 90.1]%`) **FAIL** | `farm_s10_flagship`: `382-0-18` (`95.50%`, `[93.5,97.2]%`, `+0.00pp`)<br>`farm_s8_flagship`: `376-0-24` (`94.00%`, `[91.8,96.2]%`, `-2.00pp`)<br>`farm_s8_wB`: `329-0-71` (`82.25%`, `[78.5,86.0]%`, `+0.50pp`)<br>`offside_s10_defender`: `328-0-72` (`82.00%`, `[78.0,85.8]%`, `-1.00pp`) |

**Top 6 Attackers vs Final Deploy Portfolio across the full `28×28` matrix:** `exp_farm10_cross 88.59%`, `exp_farm10_self 69.74%`, `exp_farm9_self 67.31%`, `farm_s7_wB 63.53%`, `exp_farm9_cross 63.29%`, `farm_s8_wB 57.44%`.

---

## 8. Exact Active-Core LP Progression (`25×25 -> 26×26 -> 28×28`, `378/378` Pairs)

| Core LP Formulation | `25×25` (Post-Wave-A) | `26×26` (Post-Wave-B) | `28×28` (Post-Final M6, `378/378`) | `28×28` Exact Support & Dual / Worst Attacker |
| :--- | :---: | :---: | :---: | :--- |
| **1) All-Main Exact Core LP** | **`59.95%`** (`eff=3.57`, `S10=39.9%`) | **`59.95%`** (`eff=3.57`, `S10=39.9%`) | **`60.70%`** (`eff=4.18`, `Farm=59.1%`, `S10=26.8%`) | `farm_s7_wB 36.83%`, `r17_s1_gen 23.77%`, **`offside_s10_defender 17.17%`**, **`farm_s10_flagship 9.65%`**, `farm_s8_wB 8.08%`, `farm_s8_jugg_tempo 4.51%`; dual: `s7_wB 31.6%`, `e7_self 28.6%`, `e9_self 17.2%`, `e10_cross 15.3%`, `e7_cross 5.8%`, `s10_flagship 1.5%` |
| **2) Canonical Deploy `[75-80%]F` LP** | `66.38%` (`worst=s7_wB`) | `66.38%` (`worst=s7_wB`) | `82.19%` (`eff=1.60`, `worst=exp_farm10_cross`) | `farm_s8_wB 75.00%`, `offside_s10_defender 25.00%` *(excludes `s10_aggro_punisher` & `s10_wB` due to strict `T1>=16 & M4>=80%` filter)* |
| **3) All-Mains `>=75%`-Farm LP** | `63.57%` (`worst=e7_self`) | `63.57%` (`worst=s7_wB`) | **`65.21%`** (`eff=3.25`, `worst=exp_farm7_self`) | **`farm_s10_aggro_punisher 38.25%`**, `farm_s8_jugg_tempo 31.72%`, **`offside_s10_defender 24.08%`**, `farm_s7_wB 5.03%`, `r17_s1_gen 0.92%` |
| **4a) `100%` Farm-Only LP (All)** | `75.53%` | `75.53%` | `75.73%` (`eff=2.56`, `worst=exp_farm10_cross`) | `farm_s5_jugg_def 54.66%`, **`farm_s10_aggro_punisher 25.08%`**, `farm_s7_wB 16.50%`, `farm_s8_wB 3.76%` |
| **4b) `100%` Farm-Only LP (Canonical Vetted)** | `84.50%` | `84.50%` | `84.50%` (`eff=1.00`, `worst=exp_farm9_self`) | `farm_s8_wB 100.00%` |
| **Symmetric Nash (`28×28`)** | — | — | `exploitability = 0.00 pp`, `eff_sup = 3.97` | `exp_farm10_cross 34.08%`, `farm_s8_jugg_tempo 29.93%`, `r17_s1_gen 19.41%`, `exp_farm8_cross 6.98%`, `exp_farm7_cross 5.00%`, `exp_farm7_self 3.43%`, `farm_s10_aggro_punisher 1.17%` |

Payoff JSONs:
- [`payoff_25x25_lp.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s10/payoff_25x25_lp.json)
- [`payoff_26x26_lp.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s10/payoff_26x26_lp.json)
- [`payoff_28x28_lp.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s10/payoff_28x28_lp.json)

---

## 9. Root-Cause Diagnosis & Concrete Stage-11 Roadmap

Stage 10 eliminated two of the project's largest open questions (proving **Production-Ready Self-Basin M6 = `69.74%`** and proving **`decoupled_v1` critic deconfounding persists after `750u` of unrestricted pure RL**) while pinpointing the exact two surgical gaps remaining for full graduation:

1. **Gap A (Pillar 1 — Actor `0-1`/`1-1` Inertia Under Weak Advantage Signal):**
   - Decoupling the critic fixed **`dV(0-1) = -0.00180` (`0.0% > 0`)** and **`dV(1-1) = -0.00156` (`4.2% > 0`)**, yet the actor STILL made `1.583/g` wasted `0-1`/`1-1` upgrades because `flat` `farm_s8_flagship` was used BOTH as the actor init (`zero_actor_farm_p2_init=False`) AND as the `u0..u250` KL anchor (pulling `w01_11` up to `1.718/g`).
   - **Actionable Fix:** Either (i) warm-start the actor from `farm_s9_flagship` (which already has zero `0-1`/`1-1` habit) with `--forbid-subbrf-farm-p2` **DISABLED** (`forbid_subbrf_farm_p2=False`) + `decoupled_v1` critic so pure RL starts cleanly without `0-1`/`1-1` baggage while Banks/BIA/VB remain 100% legal, OR (ii) enable `--zero-actor-farm-p2-init` + omit `flat` `farm_s8_flagship` from the KL anchor on Farm `UpgradeP2` ticks!
2. **Gap B (Pillar 2 — Cross-Basin Anti-Rush Coverage in the Deploy Portfolio):**
   - Because `farm_s10_aggro_punisher` (`T1=14/20`, `M4=88.97%`, beat `exp_farm9_cross 89.75%`, held `exp_farm10_cross` to `58.0%`) and `farm_s10_wB` (`T1=17/20`, `M4=79.31%`, held `exp_farm10_cross` to `62.25%`) were excluded from the Final Deploy Portfolio, **`50%`** of the portfolio consisted of greedy macro flagships (`farm_s10_flagship 35% + farm_s8_flagship 15%`) that both lost `94–95.5%` to `exp_farm10_cross`.
   - Meanwhile, `r17_s1_gen` crushed `exp_farm10_cross` **`87.75%`** (`350-2-48`), and `All-Mains >=75%-Farm LP` using `farm_s10_aggro_punisher 38.25% + farm_s8_jugg_tempo 31.72% + offside_s10_defender 24.08%` already pushed the `28×28` minimax down to **`65.21%`**.
   - **Actionable Fix:** Train a canonical Offside-only **`r17_s1_gen`-lineage anti-rush defender** (`offside_s11_defender_b` initialized from `r17_s1_gen` alongside `offside_s10_defender`, specifically targeting `exp_farm10_cross` + `exp_farm9_cross`) AND keep **`farm_s10_aggro_punisher`** / a `T1>=17` anti-rush tempo farmer inside the `75%` Farm allocation (`>= 25%` anti-rush farmer + `<= 25%` greedy macro flagship) so no single R13–R14 cross-exploiter can sweep both the defender and the farmers simultaneously.
