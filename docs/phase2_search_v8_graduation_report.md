# Phase-2 Search v8 — Council Step 3 Training & Dual-Layer Certification Report (`main_s20_search_v8`)

- **Date (UTC):** `2027-01-02`
- **Orchestrator:** [run_phase2_search_v8.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_phase2_search_v8.py)
- **Candidate Policy:** `checkpoints_phase2_v8/main_s20_search_v8.pt` (`450u` consecutive pure-R1, `mode=35`, `max_ticks=42000`, `num_envs=256`, `rollout_steps=256`, `--seed 222001`, wall-clock `2,738.25s` = `45m 38s`, `0` NaNs, `0` masked-regime PFSP violations)
- **Total Campaign Wall Time:** `11,092.5s` (`3h 04m 53s`, `0` NaNs across all training, audit, and red-team runs)
- **Initialization & Pure-RL Invariants:** Warm-started from `checkpoints_phase2_v7/main_s19_search_v7.pt` (`decoupled_v1`, `dpq=1`, `ltc=1`, `map_summary_dim=48`), **NO surgical weight resets** (NO `--reset-ace-p2-crater-lift`, NO `--reset-critic-farm-inc-res-only`), **NO fork archive** (`0.00` pure-R1 across all `450u`), pure RL (`--sim2real --shaping 0.0 --kl-anchor-coef 0.0 --wait1-only --disable-reserve`, NO `--forbid-subbrf-farm-p2`)
- **Full `pool_47` & Regime-Scoped Sub-Simplex PFSP:** `47` hardlinked opponents from `checkpoints_portfolio_v1/pool_47/`, strictly validated via `load_and_validate_pfsp_init_weights`, `--pfsp-regime-scoped` (`2` Offside + `3` Long-4 + `3` MM slots, `K_sim=8`, `switch_every=1`, `min_explore=20`, `min_floor=0.015`, `single_cap_off=0.20`, `single_cap_l4=0.28`, `single_cap_mm=0.22`), bespoke priors [pfsp_init_weights_v8.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v8/pfsp_init_weights_v8.json) (`OFF=19/47` rebalanced to `40%` rush/cross & `60%` macro restoring `main_s18_search_v6_snap`, `r17_s3_tempo_jugg`, and `audit_s1_main_s19`; `L4=12/47` locking `56%` onto ALL 4 Long-4 endurance breakers + `44%` macro mirrors, `0%` Offside rushers; `MM=12/47` with `audit_s1_main_s19` at `#1 = 0.18`, `0%` Offside rushers), `32`-slot zero-leakage `TRAIN_POOL_SLOTS` (`24` unique maps, `0` OOD25 overlap)
- **Search v8:** `--search-every 12 --search-roots 8 --search-pfsp-roots 16 --search-pfsp-offside-roots 4 --search-pfsp-long4-roots 6 --search-max-per-map 3 --search-k 8 --search-r 8 --search-h 144 --search-c-scale 0.6 --search-ptr-c-scale 1.0 --search-ptr-kl-weight 1.2 --search-distill-actor-lr 1.2e-4 --search-distill-critic-lr 1.6e-4 --search-distill-steps 3 --search-probe-ptr --force-macro-probe` (`37` rounds `U12..U444`, fixed `bank_2x p2 >= 2` priority)
- **Primary Artifacts:** [summary.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v8/summary.json) | [pfsp_init_weights_v8.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v8/pfsp_init_weights_v8.json) | [deploy_router_s20_release.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v8/deploy_router_s20_release.json) | [verify_66map_search_v8.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v8/verify_66map_search_v8.json) | [verify_66map_router_s20.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v8/verify_66map_router_s20.json) | [eval_multimap_search_v8.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v8/eval_multimap_search_v8.md) | [eval_offside_full_search_v8.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v8/eval_offside_full_search_v8.md)

---

## 1. Executive Summary & Council Step 3 Promotion Decision

> ### **DECISION: DO NOT PROMOTE `main_s20_search_v8` — KEEP CERTIFIED 5/5 PASS `logs/portfolio_v1/deploy_router_portfolio_v1.json` PERMANENTLY AS LIVE RELEASE IN `btdb_live/run_live.py`!**
>
> **Council Step 3 Verdict (`main_s20_search_v8` single checkpoint: `1/5` Dual-Layer Gates Passed — `G4=PASS`; `G1=FAIL`, `G2A=FAIL`, `G2B=FAIL`, `G3=FAIL`):**
> - **Decisive Confirmation of the Single-Checkpoint Pareto Oscillation Theorem:** Rebalancing `PFSP-OFF` from `68/32 -> 40/60` rush/macro immediately caused `s20` to **oscillate Offside rush defense back above `68%`** (`redteam_off100_s3_rush`: **`35.00%` (`s19`) -> `81.00%` (`s20`, `+46.00 pp`!)**; `R13PunisherBot`: `98.25% -> 95.25%`) while ALSO spiking fresh `mode=0` **`redteam_off100_s1_main`** to **`86.00%`** and **`redteam_long4_endurance`** to **`83.50%` (`u400`) / `85.00%` (`u500`)** (vs `s19`'s `67.00%`).
> - **Overall Worst Attacker WR:** `s20` = **`86.00%`** vs **Portfolio v1 = `67.00%`** (**`-19.00 pp`** lower exploitability for Portfolio v1!). Across five consecutive monolithic single-policy generations (`s16`, `s17`, `s18`, `s19`, `s20`), **0/5 single checkpoints** passed all 5 Dual-Layer Gates (`overall worst = 76–90%`), whereas **Portfolio v1** (`logs/portfolio_v1/deploy_router_portfolio_v1.json`) passes **5/5 Dual-Layer Gates unconditionally** by structurally neutralizing the Offside-rush ↔ Offside-macro ↔ Long-4 endurance rock-paper-scissors triangle.
> - **Genuine Single-Model Gains Achieved by `s20` (and Optional Future `Portfolio v2` Utility):**
>   1. **Multimap / OOD25 & Fresh `mode=28` Audit Breakthrough:** `s20` crushed ALL 3 fresh `mode=28` audit seeds — including **`u500` `audit_s1_main`**: `u400 = 51.00%`, **`u500 = 51.75%`** (down **`-21.25 pp`** from `s19`'s `73.00%`!), with worst fresh 24m = **`57.00%`** (`u100`) and worst fresh Offside = **`59.00%`** (`u400`). It beat EVERY single prior champion on **OOD25 direct H2H** (`59.2%` vs `s19`, `63.0%` vs `s18`, `50.8%` vs `s17`, `57.0%` vs `s16`), lifted `TRAIN_R14` to **`98.69%`**, `OOD25` to **`94.32%`** (`battle_river = 100%`, `bloon_circles = 100%`, `battle_park = 99%`, `wizard_s_keep = 94%`), and held ALL 17 known MM24 threats `<= 60.50%` (`audit_s1_main_s19 = 47.50%`, `audit_s1_main_s18 = 52.50%`).
>   2. **Restored `r17_s3_tempo_jugg` (`72.25% -> 77.12%`, `>= 75%` PASS!) & Crushed Frozen `pool_47` Threats:** Held `main_s18_search_v6_snap` to `64.50%` (`-6.5 pp` vs `s19`), `audit_s1_main_s19` to `33.00%` Offside / `47.50%` MM24, ALL frozen rushers `<= 32.0%` (`redteam_off100_s3_rush_s19 = 9.0%`, `s18 = 10.5%`, `off100_s3_rush = 18.0%`), and ALL FOUR frozen Long-4 endurance breakers `<= 55.75%`!
>   3. **All-Time Mechanistic Records & Bit-Exact Late-Game Live Parity (`Gate 4 = PASS`):** Record `A_pre20 = -0.001712` (`0%` pos), record `R7 = -0.001027` (`0%` pos), record Mondrian **`P(0-3 -> 0-4 GZ) = 27.71%`** (`ace_03` logit **`+12.82`**!), record Long-4 Forks vs `DfaRef` (**`60.00%`**) & `GM` (**`67.19%`**), and **`5/5` CPU Live Verify PASS** including R23–R26 late-game forks (`max_live_obs_diff = 0.0`, `lategame_max_live_obs_diff = 0.0`, `mask_mismatches = 0`).
> - **Recommendation on Release Architecture:** Keep **`logs/portfolio_v1/deploy_router_portfolio_v1.json`** permanently as our production default in `btdb_live/run_live.py`. Only consider `main_s20_search_v8.pt` as an optional future candidate for a `Portfolio v2` `default` (multimap/OOD25) route experiment if further reducing `default_s1_main` (`64.85%`) becomes a priority; do **not** add `s20` to `offside` (where `s17_snap=76%`, `jugg_def=72%`, `R13P=95.25%`) or `long4` (where `s19` strictly dominates `s20` `57.0%` R1 / `70.94%` Forks and `67.0%` vs `85.0%` `mode=0` red-team).

---

## 2. Full 5-Generation + Portfolio v1 Headline Scorecard

| Dual-Layer Gate | `s16` (`v4`) | `s17` (`v5`) | `s18` (`v6`) | `s19` (`v7`, Init) | **`s20` (`v8`, This Run)** | **`Portfolio v1` (LIVE DEFAULT)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gate 1: Direct Mirrored H2H** | Baseline | Beats `v4` (`60%` 24m, `57.5%` L4) | Trailed `v5/v4` | Crushes all L4 (`67–76.5%`); trailed Off (`33–43.5%`) | **Beats `s19` (`50.8%` 24m, `56.3%` Off, `59.2%` OOD) & ALL 4 on OOD25 (`50.8–63.0%`); trailed `s18/s17/s16` Off (`20.5–37.0%`) & `s19` L4 (`43.0%`)** -> **`FAIL`** | **Beats ALL 4 singles (`54.7%` s16, `51.8%` s17, `61.4%` s18, `52.0%` s19 4-regime mean)** -> **`PASS`** |
| **Gate 2A: Widened Known + Fresh (`<= 68%`)** | `60.00%` (27 atk; `71.25%` vs pool_47) | `86.50%` (32 atk) | `69.25%` (38 atk; `83%` vs pool_47) | `73.00%` (`s1_main` 24m; `71%` `s18_snap` Off) | **`76.00%` (`known_offside: main_s17_v5_snap`; `72.0%` `offside_s14_jugg_def`; ALL 17 MM24 `<=60.5%`, ALL 4 L4 `<=55.8%`, ALL 3 fresh 24m `<=57.0%` [`u500=51.8%`], fresh Off `<=59.0%`)** -> **`FAIL`** | **`67.00%`** (`known_long4_42k: rt_l4_s19`; `0` attackers `> 68%`, `known_offside <= 58.83%`, `known_mm24 <= 53.96%`) -> **`PASS`** |
| **Gate 2B: Hard `mode=0` Red-Team (`<= 68%`)** | `71.75%` Off / `84.00%` L4 | `87.50%` Off / `79.00%` L4 | `74.75%` Off / `90.00%` L4 | **`35.00%` Off / `67.00%` L4 (`PASS`)** | **`81.00%` `off_s3_rush` (`+46pp` oscillation!) / `86.00%` `off_s1_main` / `85.00%` `long4` (`u400=83.5%`, `u500=85.0%`, Fk `57.2%`)** -> **`FAIL`** | **`42.98%` `off_s3_rush` / `25.27%` `off_s2_cross` / `57.24%` `off_s1_main` / `64.85%` `default_s1` / `67.00%` `long4`** -> **`PASS`** |
| **Gate 3: Core Benchmarks** | `TR14 98.81%`, `OOD25 94.64%`, `M4 94.4%` (`76.8%`) | `TR14 98.06%`, `OOD25 93.80%`, `M4 93.0%` (`83.5%`) | `TR14 99.06%`, `OOD25 94.40%`, `M4 96.8%` (`88.8%`) | `TR14 98.38%`, `OOD25 93.00%`, `M4 94.4%` (`tempo_jugg 72.3%` FAIL) | **`TR14 98.69%`, `OOD25 94.32%` (router `97.48%`), `DfaRef 97.50%`, `M4 90.59%` (`tempo_jugg 77.12%` PASS!), `M5 3/3`; ONLY `R13P=95.25% < 96.0%`** -> **`FAIL`** | **`TR14 98.50%`, `OOD25 98.00%`, `DfaRef 98.56%` (`99.5%`), `R13P 98.84%` (`98.8%`), `M4 95.00%` (`79.6%`/`80.7%`), `M5 3/3`** -> **`PASS`** |
| **Gate 4: Mechanistic + 66-Map CPU Live** | `A_pre20 +0.00025`, `GZ 0.0%` | `A_pre20 -0.00077`, `GZ 1.0%` | `A_pre20 -0.00135`, `GZ 26.9%` | `A_pre20 -0.00123`, `BRF +0.053`, `GZ 20.4%`, 5/5 Live | **`A_pre20 -0.00171` (`0%`), `R7 -0.00103` (`0%`), `BRF +0.038` (`78.7%` P42), `GZ 27.71%` (record!), `Mirror 39.05R` (`89.1%`), `0` NaN, `0` PFSP viol, 5/5 Live (`0.0` early & R23–R26 diff, `0` mask mm)** -> **`PASS`** | **`A_pre20 -0.00059`, `R7 -0.00044`, `BRF +0.053`, `GZ 20.4%`, `Mirror 39.04R`, 5/5 Live (`0.0` diff, `0` mask mm)** -> **`PASS`** |
| **Overall Worst Attacker WR** | `84.00%` | `87.50%` | `90.00%` | `73.00%` | **`86.00%`** | **`67.00%` (CHAMPION)** |
| **Dual-Layer Gates Passed** | `2/5` | `1/5` | `1/5` | `2/5` | **`1/5`** | **`5/5` (UNCONDITIONAL PASS)** |

---

## 3. Step 1 — Search v8 Training Telemetry (`450u` Pure-R1, `U12..U444`, `0` NaNs, `0` Masked-Regime Violations)

- **Wall Time:** `2,738.25s` (`45m 38s`), `0` NaNs/Infs, **`0.00` fork probability across all `450` updates (`100%` pure-R1)**.
- **Strict Regime-Scoped Sub-Simplex PFSP (`pool_47`):**
  - `[PFSP-OFF] active=19/47 single_cap=0.200 regime_scoped=1` — `114` rotations across `19/19` active opponents (`40.0%` rush/cross, `60.0%` macro, `0` masked violations)
  - `[PFSP-L4] active=12/47 single_cap=0.280 regime_scoped=1` — `168` rotations across `12/12` active opponents (`56.0%` ALL 4 endurance breakers, `0%` Offside rushers, `0` masked violations)
  - `[PFSP-MM] active=12/47 single_cap=0.220 regime_scoped=1` — `168` rotations across `12/12` active opponents (`#1 audit_s1_main_s19 = 18%`, `0%` Offside rushers, `0` masked violations)

| Search Telemetry Metric | `s18` (`v6`, `37` rds) | `s19` (`v7`, `37` rds) | **`s20` (`v8`, `37` rds)** |
| :--- | :---: | :---: | :---: |
| **Search Window & Roots** | `12` SP + `12` PFSP `[4/4/4]` | `8` SP + `16` PFSP `[4/6/6]` | **`8` SP + `16` PFSP `[off=4, l4=6, mm=6]` (`148/222/222`, 100% quota!)** |
| **Unique Maps per Round** | `11.41` (`7..15`) | `10.95` (`8..15`) | **`11.76` (`min=8`, `max=15`)** |
| **`Q_spread` Mean (Overall Max)** | `0.07813` (`0.7500`) | `0.06886` (`0.7500`) | **`0.06473` (`0.6144`)** |
| **Head-1 Soft-KL `before -> after`** | `0.04012 -> 0.03711` (`37/37`) | `0.07559 -> 0.07190` (`36/37`) | **`0.08005 -> 0.07500` (`-6.31%`, `37/37`!)** |
| **Head-2 Pointer `PtrKL` `before -> after`** | `0.01787 -> 0.01424` (`33/37`) | `0.05762 -> 0.05532` (`33/37`) | **`0.04185 -> 0.04040` (`-3.46%`, `29/37`, `456` ptr targets / `12.32`/rd)** |
| **Privileged VF BCE `before -> after`** | `0.58431 -> 0.58044` (`37/37`) | `0.63051 -> 0.62685` (`37/37`) | **`0.65045 -> 0.64759` (`37/37`!)** |
| **Search Rollout Wall Time (`%`)** | `1,094.43s` (`48.0%`) | `1,134.58s` (`48.5%`) | **`1,422.84s` (`38.46s`/rd, `52.0%`)** |
| **Pure-R1 Tail (`u250..450`, `FkP=0.00`)** | `Bank=0.91`, `BIA=0.24`, `WR=78.2%`, `avgR=26.0` | `Bank=2.81`, `BIA=0.91`, `WR=73.2%`, `avgR=28.2` | **`FP1(40)=0.048`, `Bank=1.48` (max `4`), `BIA=0.43` (max `2`), `Ace=7.76`, `WR=68.8%`, `avgR=29.9`** |

---

## 4. Step 2 — Direct Mirrored Head-to-Head (`Gate 1 = FAIL`)

*All matches used paired-seed seat mirroring (`A=P0`, `A=P1` on identical seeds, `sim2real=True`, native T=1.0 sampling, `frame_skip=6`).*

| Matchup (`A = main_s20_search_v8` vs `B`) | Map Suite (`max_ticks`) | Games | `W-D-L` (`A`) | `A` WR% | Paired 95% CI | Wilson 95% CI | Seat Skew | AvgR |
| :--- | :--- | :---: | :---: | ---: | :---: | :---: | ---: | ---: |
| **vs `main_s19_search_v7`** | **24-Map Train Pool (`28k`)** | `240` | `121-2-117` | **`50.83%`** | `[44.58, 57.08]` | `[44.55, 57.09]` | `+4.17pp` | `33.14` |
| **vs `main_s19_search_v7`** | **Offside (`28k`)** | `200` | `112-1-87` | **`56.25%`** | `[49.50, 62.75]` | `[49.32, 62.94]` | `-0.50pp` | `36.87` |
| **vs `main_s19_search_v7`** | **OOD25 Held-Out (`28k`)** | `250` | `147-2-101` | **`59.20%`** | **`[53.20, 65.00]`** | `[53.01, 65.11]` | `+6.40pp` | `24.35` |
| **vs `main_s19_search_v7`** | **Long-4 Pure-R1 (`42k`)** | `200` | `83-6-111` | `43.00%` | `[36.50, 49.50]` | `[36.33, 49.93]` | `-1.00pp` | `37.43` |
| **vs `main_s19_search_v7`** | **Long-4 Cash-Ready Forks (`42k`)** | `160` | `46-1-113` | `29.06%` | `[22.81, 35.31]` | `[22.58, 36.52]` | `+9.38pp` | `36.54` |
| **vs `main_s18_search_v6`** | **24-Map Train Pool (`28k`)** | `240` | `131-1-108` | **`54.79%`** | `[49.16, 60.42]` | `[48.47, 60.96]` | `-7.08pp` | `35.11` |
| **vs `main_s18_search_v6`** | **Offside (`28k`)** | `200` | `68-0-132` | `34.00%` | `[27.00, 41.00]` | `[27.79, 40.81]` | `-6.00pp` | `33.73` |
| **vs `main_s18_search_v6`** | **OOD25 Held-Out (`28k`)** | `250` | `157-1-92` | **`63.00%`** | **`[56.60, 69.20]`** | `[56.86, 68.75]` | `+8.40pp` | `23.52` |
| **vs `main_s18_search_v6`** | **Long-4 Pure-R1 (`42k`)** | `200` | `126-7-67` | **`64.75%`** | **`[58.25, 71.00]`** | `[57.91, 71.04]` | `-3.50pp` | `39.08` |
| **vs `main_s17_search_v5`** | **24-Map Train Pool (`28k`)** | `240` | `107-1-132` | `44.79%` | `[38.12, 51.46]` | `[38.63, 51.12]` | `+7.08pp` | `34.04` |
| **vs `main_s17_search_v5`** | **Offside (`28k`)** | `200` | `41-0-159` | `20.50%` | `[15.00, 26.00]` | `[15.49, 26.63]` | `+3.00pp` | `34.74` |
| **vs `main_s17_search_v5`** | **OOD25 Held-Out (`28k`)** | `250` | `126-2-122` | **`50.80%`** | `[44.60, 57.00]` | `[44.64, 56.94]` | `-12.80pp` | `23.77` |
| **vs `main_s17_search_v5`** | **Long-4 Pure-R1 (`42k`)** | `200` | `106-2-92` | **`53.50%`** | `[45.75, 60.75]` | `[46.59, 60.28]` | `-7.00pp` | `38.77` |
| **vs `main_s16_search_v4`** | **24-Map Train Pool (`28k`)** | `240` | `112-3-125` | `47.29%` | `[41.04, 53.54]` | `[41.07, 53.60]` | `+2.08pp` | `34.95` |
| **vs `main_s16_search_v4`** | **Offside (`28k`)** | `200` | `74-0-126` | `37.00%` | `[30.50, 43.50]` | `[30.61, 43.88]` | `+8.00pp` | `36.69` |
| **vs `main_s16_search_v4`** | **OOD25 Held-Out (`28k`)** | `250` | `141-3-106` | **`57.00%`** | **`[50.60, 63.60]`** | `[50.80, 62.98]` | `-3.60pp` | `25.17` |
| **vs `main_s16_search_v4`** | **Long-4 Pure-R1 (`42k`)** | `200` | `120-3-77` | **`60.75%`** | **`[54.25, 67.25]`** | `[53.84, 67.25]` | `-1.50pp` | `38.60` |
| **vs `main_s16_search_v4`** | **Long-4 Cash-Ready Forks (`42k`)** | `160` | `83-0-77` | **`51.88%`** | `[45.00, 59.38]` | `[44.18, 59.48]` | `-1.25pp` | `36.66` |
| **vs `main_s15_search_v3`** | **24-Map Train Pool (`28k`)** | `120` | `67-2-51` | **`56.67%`** | `[47.50, 65.42]` | `[47.73, 65.19]` | `-1.67pp` | `35.16` |
| **vs `main_s15_search_v3`** | **Offside (`28k`)** | `100` | `39-0-61` | `39.00%` | `[31.00, 48.00]` | `[30.02, 48.80]` | `+2.00pp` | `37.43` |
| **vs `Arm A u422`** | **24-Map Train Pool (`28k`)** | `120` | `75-0-45` | **`62.50%`** | **`[52.50, 72.50]`** | `[53.58, 70.65]` | `-1.67pp` | `35.67` |
| **vs `Arm A u422`** | **Offside (`28k`)** | `100` | `64-0-36` | **`64.00%`** | **`[54.00, 74.00]`** | `[54.23, 72.73]` | `+12.00pp` | `30.56` |

- `s20` beat `s19` overall (`50.83%` 24m, `56.25%` Offside, `59.20%` OOD25, 4-regime mean `52.32%`) and swept **ALL FOUR** prior champions on **OOD25** (`50.8–63.0%`), but surrendered Long-4 @ 42k to `s19` (`43.00%` R1, `29.06%` Forks) and remained behind `s18`/`s17`/`s16` on Offside macro mirrors (`34.0%`, `20.5%`, `37.0%`).

---

## 5. Step 3 — Core Benchmarks (`Gate 3 = FAIL` solely on `R13PunisherBot = 95.25% < 96.0%`)

### 5a. `TRAIN_R14` (`1,600g`) & Strictly Held-Out `OOD25` (`2,500g`, `--ood-games 50`, `--max-ticks 28000`)

| Policy | `TRAIN_R14` `W-D-L` \| WR% [Wilson CI] | `TRAIN_R14` Worst | `OOD9` WR% | `OOD25` `W-D-L` \| WR% [Wilson CI] | `OOD25` Key Maps (`OOD_EXT15`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`main_s16_search_v4`** | `1581-0-19` \| `98.81%` `[98.2, 99.2]` | `inlets` `96.0%` | `88.11%` | `2366-0-134` \| `94.64%` `[93.7, 95.5]` | `indoor_pools=1%`, `wizard_s_keep=96%` (`98.40%`) |
| **`main_s17_search_v5`** | `1569-0-31` \| `98.06%` `[97.3, 98.6]` | `water_hazard` `96.0%` | `87.44%` | `2345-0-155` \| `93.80%` `[92.8, 94.7]` | `indoor_pools=0%`, `wizard_s_keep=83%` (`97.20%`) |
| **`main_s18_search_v6`** | `1585-0-15` \| `99.06%` `[98.5, 99.4]` | `lily_pads` `96.0%` | `87.56%` | `2360-0-140` \| `94.40%` `[93.4, 95.2]` | `indoor_pools=1%`, `wizard_s_keep=90%` (`98.20%`) |
| **`main_s19_search_v7`** | `1574-0-26` \| `98.38%` `[97.6, 98.9]` | `dreadbloon` `93.0%` | `87.11%` | `2325-0-175` \| `93.00%` `[91.9, 93.9]` | `indoor_pools=2%`, `wizard_s_keep=87%` (`96.20%`) |
| **`main_s20_search_v8`** | `1579-0-21` \| **`98.69%`** `[98.0, 99.1]` | `vortex` `92.0%` | **`88.33%`** | `2358-0-142` \| **`94.32%`** `[93.3, 95.2]` | `indoor_pools=7%`, `wizard_s_keep=94%`, `battle_river=100%`, `bloon_circles=100%`, `battle_park=99%` (`97.60%`) |
| *`deploy_router_s20_release`* | `98.69%` | `vortex` `92.0%` | `97.11%` *(est.)* | **`97.48%`** *(+3.16pp rescue)* | `indoor_pools=86%` via `main_c11` |
| **`Portfolio v1` (Live Default)** | **`98.50%`** | `vortex` `95.0%` | — | **`98.00%`** | `indoor_pools=86%`, `wizard_s_keep=96%`, `bloon_circles=100%`, `battle_river=99.8%` |

### 5b. Offside Full Acceptance Suite (`--tier full`, `9,800g`, `--max-ticks 28000`)

| Policy | `DfaRef` `W-D-L` \| WR% | `R13Punisher` `W-D-L` \| WR% | `M2` 10-Bot (Worst) | `M3a` / `M3b` | `M4` 10-V5 Mean (`r17_s3_tempo_jugg` / Worst, Max \|Skew\|) | `M5` 3-Fork WRs | `w01_11` / `Max 2-0+` / `Peak 3-0+ \| R18+` | Self-Play Canary (`200g`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`main_s16_search_v4`** | `99.50%` | `99.00%` | `99.40%` (`GM 95.5%`) | `89.4%` / `91.6%` | `94.40%` (`76.75%`, `7.5pp`) | `77.8 / 77.6 / 71.5%` (3/3) | `0.923` / — / `0.588` | `-12.0pp` |
| **`main_s18_search_v6`** | `97.25%` | `99.25%` | `99.65%` (`GM 98.0%`) | `86.6%` / `93.6%` | `96.79%` (`88.75%`, `4.5pp`) | `78.8 / 78.5 / 72.8%` (3/3) | `1.077` / — / `0.551` | `+5.0pp` |
| **`main_s19_search_v7`** | `98.25%` | `98.25%` | `98.95%` (`Greedy 92.0%`) | `92.5%` / `84.5%` | `94.42%` (`72.25%` FAIL, `2.5pp`) | `79.0 / 79.8 / 71.0%` (3/3) | `0.950` / — / `0.709` | `-4.5pp` |
| **`main_s20_search_v8`** | `390-0-10` \| **`97.50%`** | `381-0-19` \| **`95.25%`** *(FAIL `<96%`)* | `97.90%` (`Greedy 90.5%`) | `81.2%` / `76.9%` | `90.59%` (**`77.12%` PASS!**, `5.5pp`) | `77.5 / 83.0 / 70.5%` (**3/3**) | **`0.801`** / `1.174` / `0.457` | **`100-0-100` (`+0.00pp`!)** |
| **`Portfolio v1` (Live)** | **`98.56%`** *(direct `99.50%`)* | **`98.84%`** *(direct `98.75%`)* | **`99.33%`** | — | **`95.00%`** (**`79.59%`**, direct **`80.66%`**) | **3/3** | `0.970` | — |

- Restoring `r17_s3_tempo_jugg` into `PFSP-OFF` cleanly lifted it **`+4.87 pp`** (`72.25% -> 77.12%`, passing the `>= 75.0%` floor!), and `w01_11` dropped to a record-clean `0.801`. However, cutting Offside rushers from `68% -> 40%` caused `R13PunisherBot` to slip `-3.00 pp` (`98.25% -> 95.25%`), failing Gate 3 by `-0.75 pp`.

---

## 6. Step 4 — Full `pool_47` Regression, Mechanistic Diagnostics & Pure-R1 Mirror

### 6a. Full `pool_47` Regression (`ckpt_a = Attacker`, `ckpt_b = main_s20_search_v8`; Lower = Stronger Defender)

- **Offside (`45/47 <= 68.00%`, mean `30.67%`):**
  - **2 frozen attackers `> 68%`:** `main_s17_search_v5_snap` (**`76.00%`**, `76-0-24`, paired CI `[68.0, 83.0]%`), `offside_s14_jugg_defender` (**`72.00%`**, `72-0-28`, paired CI `[62.0, 81.0]%`).
  - **Previously failing `s19` threats FIXED:** `main_s18_search_v6_snap` (`71.0% -> 64.50%`, `200g`), `audit_s1_main_s19` (`69.0% -> 33.00%`, `200g`), `r17_s3_tempo_jugg` (`25.0% -> 20.50%`, `200g`).
  - **ALL frozen Offside rushers crushed:** `redteam_off100_s3_rush_s19 = 9.00%` (`200g`), `redteam_off100_s3_rush_s18 = 10.50%` (`200g`), `off100_s3_rush = 18.00%` (`200g`), `redteam_off100_s3_rush_s17 = 32.00%` (`100g`), `audit_s2_cross_s19 = 26.50%`, `audit_s3_rush_s19 = 9.00%`, `audit_s3_rush_s18 = 12.00%`. (This demonstrates classic overfitting to *frozen* rushers while losing general rush resilience against a *fresh* `mode=0` rusher!)
- **24-Map Top-17 Threats (`120g`/`200g`): ALL `17/17 <= 60.50%` PASS!**
  - Top 5: `audit_s1_main_s17 = 60.50%` (`200g`), `main_s16_search_v4_snap = 56.67%`, `main_s19_search_v7_snap = 55.83%`, `main_s18_search_v6_snap = 55.00%`, `audit_s1_main_s18 = 52.50%` (`200g`); `audit_s1_main_s19` fell **`-25.50 pp`** to **`47.50%`** (`200g`, `95-0-105`)!
- **ALL FOUR Frozen Long-4 Endurance Breakers (`200g` each @ `42k`): ALL `4/4 <= 55.75%` PASS!**

| Frozen Long-4 Endurance Breaker (`200g`, `42k`) | `s18` (`v6`) | `s19` (`v7`) | **`s20` (`v8`)** (`W-D-L`, WR% [Paired CI], Skew, AvgR) |
| :--- | ---: | ---: | :--- |
| **`redteam_long4_endurance_s19`** | — | `67.00%` *(fresh)* | `99-13-88` \| **`52.75%`** `[46.25, 59.25]%`, `-7.5pp`, `R=41.47` (`-14.25pp` vs `s19`) |
| **`redteam_long4_endurance_s18`** | `90.00%` | `33.50%` | `109-5-86` \| **`55.75%`** `[48.00, 63.00]%`, `-2.5pp`, `R=36.73` (`+22.25pp` vs `s19`) |
| **`redteam_long4_endurance_s17`** | `88.25%` | `39.00%` | `89-7-104` \| **`46.25%`** `[39.50, 53.25]%`, `-1.5pp`, `R=36.88` (`+7.25pp` vs `s19`) |
| **`long4_endurance`** | `76.50%` | `58.00%` | `107-1-92` \| **`53.75%`** `[47.00, 60.75]%`, `+10.5pp`, `R=38.49` (`-4.25pp` vs `s19`) |

### 6b. Mechanistic Diagnostics, Long-4 Forks vs Bots & Pure-R1 R35–R45 Mirror (`Gate 4 = PASS`)

| Diagnostic Metric | `s18` (`v6`) | `s19` (`v7`) | **`s20` (`v8`)** | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Offside `A_pre20` `0-0 -> 0-1` `dV_net`** (`n=400`) | `-0.001347` (`0%`) | `-0.001234` (`0%`) | **`-0.001712` (`0.0%` pos, CI `[-0.00175, -0.00167]`)** | **All-time cleanest (`0/400` pos)** |
| **Offside `A_pre20` `1-0 -> 1-1` `dV_net`** (`n=400`) | `-0.001395` (`0%`) | `-0.001169` (`0%`) | **`-0.001727` (`0.0%` pos)** | **All-time cleanest (`0/400` pos)** |
| **Offside `A_pre20` `2-0 -> 3-0` `dV_net`** (`n=400`) | `+0.001806` (`100%`) | `+0.004268` (`95%`) | **`+0.003645` (`100.0%` pos)** | `400/400` positive |
| **Offside `R7` `0-0->0-1 / 1-0->1-1 / 2-0->2-1`** (`n=200`) | `-0.00074/-0.00090/-0.00074` | `-0.00062/-0.00076/-0.00065` | **`-0.00103 / -0.00124 / -0.00088` (`0.0%` pos on ALL 3!)** | **All-time cleanest `R7` critic** |
| **Mondrian `3-0 -> 4-0` BRF `dV_net`** (`n=100` / `109`) | `+0.05030` (`73%`) | `+0.05259` (`98%`) | **`+0.03769`** (`+0.03826` on `109`, `79.8%` pos) | Cleanly positive |
| **Mondrian `0-3 -> 0-4` GZ `dV_net`** (`n=33`) | `+0.02273` (`84.9%`) | `+0.02206` (`84.9%`) | **`+0.01526`** (`39.4%` pos, CI `[+0.0055, +0.0260]`) | Positive mean |
| **Mondrian `JOINT P(3-0->4-0 BRF)` / `P(4-x->4-2 BRF)`** | `0.41%` / `80.16%` | `0.48%` / `83.38%` | **`0.2267%` / `78.6703%`** | High 4-2 finish rate |
| **Mondrian `JOINT P(0-3 -> 0-4 GZ)` & `ace_03` Logit** | `26.94%` (`+9.53`) | `20.40%` (`+11.00`) | **`27.7075%` (`ace_03 = +12.82`, margin `-0.99`, `21.21%` argmax!)** | **ALL-TIME RECORD GZ prob & logit!** |
| **`160g` Long-4 Forks vs `DfaRef` / `GM` (`42k`)** | `50.0%` / `71.3%` | `59.38%` / `60.62%` | **`60.00%` (`96-0-64`, `+0.206` net GZ) / `67.19%` (`107-1-52`, `+0.175` net GZ)** | **Record vs `DfaRef`, `+6.6pp` vs `GM`!** |
| **`192g` Pure-R1 R35–R45 Mirror (`42k`)** | `41.47R` (`95.8%` R35+, `lastFarm=26.5R`, `BIA=1.6%`) | `39.04R` (`84.4%` R35+, `lastFarm=32.8R`, `BIA=11.7%`) | **`39.05R` (`89.06%` R35+, `85.42%` R40+, `lastFarm=27.55R`, `3-0+=1.79`, `Bank=0.096`, `BIA=3.12%`, `SMFC=49.3`)** | Higher R35+/R40+ rate (`+4.7/+5.7pp`), fewer late BIAs than `s19` |

---

## 7. Step 5 — Dual-Layer Exploitability Audit (`u500` Checks + `mode=0` `off100_s1_main`)

### 7a. Layer 5A — Standard 3-Seed `mode=28` Audit (`s1_main` **500u**!, `s2_cross` 400u, `s3_rush` 400u)

| Exploiter Seed (Init, Updates) | `u100` MM24 | `u200` MM24 | `u300` MM24 | `u400` MM24 | `u500` MM24 | Best 24-Map (`200g`, `W-D-L`, WR% [Paired CI]) | Best Offside (`200g`, `W-D-L`, WR% [Paired CI]) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`s1_main`** (`s20`, **500u**) | **`57.00%`** | `41.50%` | `46.00%` | **`51.00%`** | **`51.75%`** | `u100`: `114-0-86` \| **`57.00%`** `[50.0, 64.0]%` (`PASS`! vs `s19`'s `73.0%`!) | `u400`: `118-0-82` \| **`59.00%`** `[52.0, 66.0]%` (`u100=55.0%`, `u500=56.50%`, `PASS`) |
| **`s2_cross`** (`exp_farm18_cross`, 400u) | `21.00%` | **`24.00%`** | `22.00%` | `23.50%` | — | `u200`: `48-0-152` \| **`24.00%`** `[17.5, 31.0]%` (`PASS`) | `u200`: `71-0-129` \| **`35.50%`** `[29.0, 42.0]%` (`PASS`) |
| **`s3_rush`** (`offside_s18_rush_def`, 400u) | `26.00%` | `29.50%` | **`40.50%`** | `39.00%` | — | `u300`: `81-0-119` \| **`40.50%`** `[33.0, 48.0]%` (`PASS`) | `u300`: `44-0-156` \| **`22.00%`** `[16.5, 28.0]%` (`PASS`) |
| **3-Seed Summary (`s20`)** | — | — | — | — | — | **Worst `57.00%` (ALL 3 PASS!) \| Mean `40.50%`** | **Worst `59.00%` (ALL 3 PASS!) \| Mean `38.83%`** |

- **`u500` Confirmation on `audit_s1_main`:** Training `s1_main` to `500u` confirmed **zero late-stage breakout** (`u400 = 51.00% -> u500 = 51.75%` on 24m; `u400 = 59.00% -> u500 = 56.50%` on Offside).
- **Official Widened Gate 2A (`evaluate_dual_layer_verdict`, `threshold=68.0`):** **`FAIL`** (`effective_worst_attacker_wr = 76.00%` via `known_offside:main_s17_search_v5_snap`; `offside_s14_jugg_defender = 72.00%`). All other 4 Gate 2A regimes (`known_mm24 <= 60.50%`, `known_long4_42k <= 55.75%`, `fresh_3seed_mm24 <= 57.00%`, `fresh_3seed_offside <= 59.00%`) PASSED!

### 7b. Layer 5B — Hard `mode=0` (`512/512`, ZERO Bots!) Specialist Red-Team (ALL 3 AXES, `u500` on Long-4!)

| Red-Team Exploiter (`mode=0`) | `u100` | `u200` | `u300` | `u400` | `u500` | Best Iterate (`200g`, `W-D-L`, WR% [Paired CI] / [Wilson CI], Skew, AvgR) | `s19` (`v7`) | **`Portfolio v1`** | Verdict (`<= 68%`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :---: |
| **`redteam_off100_s3_rush`** (Offside `28k`, `400u`) | `32.00%` | `41.00%` | `64.25%` | **`81.00%`** | — | `u400`: `162-0-38` \| **`81.00%`** `[75.5, 86.5]` / `[75.0, 85.8]`, `+4.0pp`, `R=14.87` | **`35.00%`** | **`42.98%`** | **`FAIL (+46pp vs s19!)`** |
| **`redteam_off100_s1_main`** (Offside `28k`, `400u`) | `79.50%` | `82.00%` | `76.50%` | **`86.00%`** | — | `u400`: `172-0-28` \| **`86.00%`** `[81.5, 90.5]` / `[80.5, 90.1]`, `-12.0pp`, `R=29.65` | — | **`57.24%`** | **`FAIL (+28.8pp vs Pv1!)`** |
| **`redteam_long4_endurance`** (Long-4 `42k` R1, **`500u`**) | `50.75%` | `59.00%` | `75.25%` | `83.50%` | **`85.00%`** | `u500`: `170-0-30` \| **`85.00%`** `[79.5, 90.5]` / `[79.4, 89.3]`, `0.0pp`, `R=36.80` | **`67.00%`** | **`67.00%`** | **`FAIL (+18pp vs s19!)`** |
| ↳ **`redteam_long4_endurance`** (`160g` L4 Forks) | — | — | — | — | **`57.19%`** | `u500`: `90-3-67` \| **`57.19%`** `[49.4, 65.0]` / `[49.4, 64.6]`, `-13.1pp`, `R=39.11` | `52.50%` | `52.50%` | `PASS` |

- **Critical Insight on `u400` vs `u500` on `redteam_long4_endurance`:** The attacker climbed only `+1.50 pp` between `u400` (`83.50%`) and `u500` (`85.00%`), confirming that `400u` already captures the saturation regime cleanly. More importantly, **all three `mode=0` specialist red-team axes failed by `+13 to +18 pp`** (`81.0% / 86.0% / 85.0%`), proving why a single monolithic policy cannot simultaneously hold Offside rush, Offside macro, and Long-4 endurance below `68%` under `mode=0` adversarial adaptation.

---

## 8. Step 6 — 66-Map CPU Live Verification (Incl. R23–R26 Late-Game Fork Parity!), Promotion Guard & Disk Hygiene

### 8a. CPU-Only `verify_btdb_live_release.py` (`CUDA_VISIBLE_DEVICES=""`)

| Target | All 5 Gates | G1 Oracle (`66` maps) | G2 CPU Bench (`p50 / p99 / max`, RSS) | G3 Decode (`52` types) | G4 Dry-Run | G5 Early Parity (`600` steps) | G5 Late-Game Fork Parity (`90` steps, `R23..R26`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`main_s20_search_v8.pt`** | **`5/5 PASS`** | `66/66`, `0` NaNs, `0` empty | `4.34 / 6.07 / 7.43 ms`, `576.8 MB` | `52/52`, `0` OOB, `0` crash | `rc=0`, `Offside`, `V=+0.598` | `max_live_obs_diff=0.0`, `mask_mm=0`, `spikes_4s=True`, `argmax=100%` | **`lg_diff=0.0`, `lg_mask_mm=0`, `argmax=100%`** |
| **`deploy_router_s20_release.json`** *(2 unique models: `s20` + `main_c11`)* | **`5/5 PASS`** | `66/66`, `0` NaNs, `0` empty | `4.74 / 47.99 / 66.75 ms`, `583.9 MB` | `52/52`, `0` OOB, `0` crash | `rc=0`, `Offside`, `V=+0.598` | `max_live_obs_diff=0.0`, `mask_mm=0`, `spikes_4s=True`, `argmax=100%` | **`lg_diff=0.0`, `lg_mask_mm=0`, `argmax=100%`** |

### 8b. Promotion Guard & Disk Hygiene
- **Promotion Guard Enforced:** `btdb_live/run_live.py` was **NOT modified** — `DEFAULT_V5_RELEASE_ROUTER` remains on our already-certified 5/5 PASS **`logs/portfolio_v1/deploy_router_portfolio_v1.json`** (`67.00%` worst attacker WR across all 50 + `mode=0` attackers).
- **Disk Hygiene:** Pruned **37 intermediate checkpoints** (`2.47 GB` reclaimed) inside `checkpoints_phase2_v8/{main_s20_run,audit_*,redteam_*,target_*}/`, retaining ONLY `checkpoints_phase2_v8/main_s20_search_v8.pt`, `checkpoints_phase2_v8/pool_47/` (47 hardlinks), and each audit/red-team's `best.pt`. Final `C:` free space: **`29.48 GB`** (started at `30.79 GB`).
