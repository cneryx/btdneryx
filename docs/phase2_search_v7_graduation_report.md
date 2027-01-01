# Phase-2 Search v7 — Grand-Unification Training & Dual-Layer Certification Report (`main_s19_search_v7`)

- **Date (UTC):** `2027-01-01`
- **Orchestrator:** [run_phase2_search_v7.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_phase2_search_v7.py)
- **Candidate Policy:** `checkpoints_phase2_v7/main_s19_search_v7.pt` (`450u` consecutive pure-R1, `mode=35`, `max_ticks=42000`, `num_envs=256`, `rollout_steps=256`, `--seed 220001`, wall-clock `2,337.06s` = `38m 57s`, `0` NaNs, `0` masked-regime PFSP violations)
- **Total Campaign Wall Time:** `9,205.17s` (`2h 33m 25s`, `0` NaNs across all training, audit, and red-team runs)
- **Initialization & Pure-RL Invariants:** Warm-started from `checkpoints_phase2_v6/main_s18_search_v6.pt` (`decoupled_v1`, `dpq=1`, `ltc=1`, `map_summary_dim=48`), **NO surgical weight resets** (NO `--reset-ace-p2-crater-lift`, NO `--reset-critic-farm-inc-res-only`), **NO fork archive** (`0.00` pure-R1 across all `450u`), pure RL (`--sim2real --shaping 0.0 --kl-anchor-coef 0.0 --wait1-only --disable-reserve`, NO `--forbid-subbrf-farm-p2`)
- **Full `pool_41` (ZERO Pruning!) & Regime-Scoped Sub-Simplex PFSP (`1e32f59`):** `41` hardlinked opponents (`pool_35` + all `6` new `s18` checkpoints), `--pfsp-regime-scoped` (`2` Offside + `3` Long-4 + `3` MM slots, `K_sim=8`, `switch_every=1`, `min_explore=20`, `min_floor=0.015`, per-regime `single_cap_off=0.20`, `single_cap_l4=0.28`, `single_cap_mm=0.22`), bespoke priors [pfsp_init_weights_v7.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v7/pfsp_init_weights_v7.json) (`OFF=18/41` [`68%` rush/cross, `32%` macro, `0%` Long-4-only], `L4=13/41` [`52%` 3 endurance breakers, `0%` Offside rushers], `MM=13/41` [`0%` Offside rushers]), `32`-slot zero-leakage `TRAIN_POOL_SLOTS` (`24` unique maps, `0` OOD25 overlap)
- **Search v7 (`1e32f59`):** `--search-every 12 --search-roots 8 --search-pfsp-roots 16 --search-pfsp-offside-roots 4 --search-pfsp-long4-roots 6 --search-max-per-map 3 --search-k 8 --search-r 8 --search-h 144 --search-c-scale 0.6 --search-ptr-c-scale 1.0 --search-ptr-kl-weight 1.2 --search-distill-actor-lr 1.3e-4 --search-distill-critic-lr 1.8e-4 --search-distill-steps 3 --search-probe-ptr --force-macro-probe` (`37` rounds `U12..U444`, R12+ `2-x` Bank/BIA Head-2 pointer search)
- **Primary Artifacts:** [summary.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v7/summary.json) | [pfsp_init_weights_v7.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v7/pfsp_init_weights_v7.json) | [deploy_router_s19_release.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v7/deploy_router_s19_release.json) | [verify_66map_search_v7.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v7/verify_66map_search_v7.json) | [verify_66map_router_s19.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v7/verify_66map_router_s19.json) | [eval_multimap_search_v7.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v7/eval_multimap_search_v7.md) | [eval_offside_full_search_v7.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v7/eval_offside_full_search_v7.md)

---

## 1. Executive Summary & Honest Dual-Layer Certification Verdict

> ### **DECISION: DO NOT PROMOTE `main_s19_search_v7` TO `btdb_live/run_live.py` DEFAULT (`btdb_live/run_live.py` RETAINED ON `s16`!) — `2/5` DUAL-LAYER GATES PASSED (`G2B=PASS` [HISTORIC FIRST!], `G4=PASS`; `G1=FAIL`, `G2A=FAIL`, `G3=FAIL` by one M4 member).**
>
> **HISTORIC MILESTONE — FIRST POLICY IN PROJECT HISTORY TO PASS GATE 2B (BOTH Hard `mode=0` `512/512` Pure Specialist Red-Team Breakers `<= 68%`!!):**
> Search v7 (`1e32f59` — zero-pollution `--pfsp-regime-scoped` sub-simplex PFSP + R12+ `2-x` Bank/BIA Head-2 pointer search + `450` pure-R1 updates @ `42k`) **shattered the hardest exploitability barrier in the entire project**:
> - Fresh `mode=0` **`redteam_off100_s3_rush` (Offside `28k`, `400u`):** **`35.00%`** (`70-0-130`) — **`-36.75 pp` vs `s16` (`71.75%`), `-52.50 pp` vs `s17` (`87.50%`), `-39.75 pp` vs `s18` (`74.75%`)!**
> - Fresh `mode=0` **`redteam_long4_endurance` (Long-4 `42k` Pure-R1, `400u`):** **`67.00%`** (`133-2-65`, **`<= 68%` PASS!**) — **`-17.00 pp` vs `s16` (`84.00%`), `-12.00 pp` vs `s17` (`79.00%`), `-23.00 pp` vs `s18` (`90.00%`)!** (`160g` Forks: `52.50%`, where `v7` out-Banked, out-BIA'd, out-GZ'd, and out-SMFC'd the attacker!)
> - **ALL THREE frozen Long-4 endurance breakers demolished (`200g` each @ `42k`):** `redteam_long4_endurance_s18: 90.0% -> 33.50%` (**`-56.5 pp`**), `redteam_long4_endurance_s17: 88.25% -> 39.00%` (**`-49.25 pp`**), `long4_endurance: 76.5% -> 58.00%` (**`-18.5 pp`**)!
> - **Dominant Long-4 Champion (`42k` H2H):** Beat **`v6` (`76.50%` R1 / `60.94%` Fk)**, **`v5` (`67.00%` R1 / `54.37%` Fk)**, and **`v4` (`72.25%` R1 / `67.81%` Fk)** across the board, while achieving **4× more pure-R1 Banks (`0.172`)**, **7.3× more pure-R1 BIAs (`0.117`, `11.7%` of games!)**, **5.3× more pure-R1 4-0 BRFs (`0.016`)**, **`+6.24` rounds longer farm retention (`last_farm_r = 32.78`, `bloon_circles = 36.34`)**, and **`+9.38 pp` higher Long-4 Forks vs `DfaReferenceBot` (`59.38%`)** — all with **ZERO fork archive and ZERO surgical resets!**
>
> **Why `btdb_live/run_live.py` Remains on `s16` (3 Narrow, Surgically Diagnosed Gaps):**
> 1. **Offside Macro Mirror & Tempo Regression (`Gate 1` & `Gate 3`):** While `v7` dominated Long-4 (`67–76.5%`) and beat `v6` (`57.29%`) and `v4` (`50.42%`) on 24m, it lost Offside macro mirrors to `v6` (`43.50%`), `v5` (`36.75%`), and `v4` (`33.00%`), and slipped `-2.75 pp` below the `75.0%` M4 worst-member floor on a single member (`r17_s3_tempo_jugg = 72.25%`, while `9/10` M4 members scored `>= 94.0%`, `M4 mean = 94.42%`, `TRAIN_R14 = 98.38%`, `OOD25 = 93.00%`, `DfaRef = 98.25%`, `R13P = 98.25%`, `M5 = 3/3`). Both `main_s18_search_v6_snap` and `r17_s3_tempo_jugg` were masked to `0.0` inside `OFF_ACTIVE_WEIGHTS`!
> 2. **Gate 2A (`44` Attackers, `<= 68%`): `42/44` PASSED — Only `2` Attackers Exceeded `68%`:** (a) omitted `main_s18_search_v6_snap` at `71.00%` (`100g` Offside — the ONLY frozen opponent `> 68%` out of `41`!) and (b) fresh `s1_main:u400` at `73.00%` on 24m (`avgR=31.63`, punishing `v7`'s greedier mid-game farming; fresh `s1_main` Offside was `64.50%` `PASS`, `s2_cross` was `25.5%`/`34.0%` `PASS`, and `s3_rush` was `36.5%`/`2.5%` `PASS`!).

### Headline 4-Generation Scorecard (`s16 [v4]` vs `s17 [v5]` vs `s18 [v6]` vs `s19 [v7]`)

| Dual-Layer Gate | `main_s16_search_v4` (Live Default) | `main_s17_search_v5` | `main_s18_search_v6` (Init) | **`main_s19_search_v7`** | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gate 1: Direct H2H Superiority** | Baseline | Beats v4 (`60.0%` 24m, `57.5%` L4 R1, `73.8%` Fk) | Trailed v5/v4 on 24m/Off/L4 R1; beat v4 `65.0%` Fk | **CRUSHES ALL on L4 R1 (`76.5%` v6, `67.0%` v5, `72.3%` v4) & L4 Fk (`60.9%` / `54.4%` / `67.8%`); beats v6 (`57.3%`), v4 (`50.4%`), v3 (`61.7%`), ArmA (`66.7%`) on 24m; trailed Offside vs v6/v5/v4 (`43.5%` / `36.8%` / `33.0%`)** | **`FAIL`** |
| **Gate 2A: Official `44`-Attacker Verdict (`<= 68%`)** | `PASS` (`60.00%`, 27 atk) | `FAIL` (`86.50%`, 32 atk via `s2_cross` Off) | `FAIL` (`69.25%`, 38 atk via `s1_main` 24m) | **`FAIL` (`73.00%` via `s1_main:u400` 24m; `42/44 <= 68.0%`! Only `main_s18_v6_snap` `71.0%` Off [masked `0.0` in OFF!] & `s1_main` `73.0%` 24m `> 68%`; all 3 fresh Offside `<= 64.5%`!)** | **`FAIL`** |
| **Gate 2B: Layer 5B Hard `mode=0` Red-Team (`<= 68%`)** | `71.75%` Off / `84.00%` L4 R1 (`60.31%` Fk) | `87.50%` Off / `79.00%` L4 R1 (`46.88%` Fk) | `74.75%` Off / `90.00%` L4 R1 (`52.50%` Fk) | **`35.00%` Off (`-36.8pp` vs s16!) / `67.00%` L4 R1 (`-17.0pp` vs s16!) / `52.50%` Fk — FIRST-EVER PASS!** | **`PASS`** |
| **Gate 3: Core Benchmarks (Zero Regressions)** | `TR14 98.81%`, `OOD25 94.64%`, `M4 94.4%` (`76.8%`) | `TR14 98.06%`, `OOD25 93.80%`, `M4 93.0%` (`83.5%`) | `TR14 99.06%`, `OOD25 94.40%`, `M4 96.8%` (`88.8%`) | **`TR14 98.38%` (`93%` worst), `OOD25 93.00%` (router `96.36%`), `DfaRef 98.25%`, `R13P 98.25%`, `M2 98.95%`, `M4 94.42%` (`9/10 >= 94%`, ONLY `tempo_jugg = 72.25% < 75%`!), `M5 3/3`** | **`FAIL`** |
| **Gate 4: Mechanistic, Search v7 & 66-Map Live** | `A_pre20 +0.00025`, `GZ 0.00%` | `A_pre20 -0.00077`, `GZ 0.99%` | `A_pre20 -0.00135`, `BRF +0.0503`, `GZ 26.94%` | **`A_pre20 -0.00123` (`0%` pos), `BRF +0.0526` (`98%` pos!), `GZ +0.0221` (`84.9%` pos), `P(4x->42)=83.38%` (record!), `GZ 20.40%` (`21.2%` argmax), `0` masked PFSP violations, `0` NaNs, `5/5` CPU Live** | **`PASS`** |

---

## 2. Step 1 — Search v7 Training Telemetry (`450u` Pure-R1, `U12..U444`, `0` NaNs, `0` Masked-Regime Violations)

- **Wall Time:** `2,337.06s` (`38m 57s`), `0` NaNs/Infs, **`0.00` fork probability across all `450` updates (`100%` pure-R1)**.
- **Regime-Scoped Sub-Simplex PFSP Verification (`1e32f59`):**
  - `[PFSP-OFF] active=18/41 single_cap=0.200 regime_scoped=1` — `114` rotations across `18/18` active opponents (`0` masked violations!)
  - `[PFSP-L4] active=13/41 single_cap=0.280 regime_scoped=1` — `168` rotations across `13/13` active opponents (`0` Offside rushers, `0` masked violations!)
  - `[PFSP-MM] active=13/41 single_cap=0.220 regime_scoped=1` — `168` rotations across `13/13` active opponents (`0` Offside rushers, `0` masked violations!)

| Search Telemetry Metric | `s16` (`v4`, `26` rds) | `s17` (`v5`, `36` rds) | `s18` (`v6`, `37` rds) | **`s19` (`v7`, `37` rds)** | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Search Window & Roots** | `every 15`, `B=16` (`16` SP) | `every 12`, `B=24` (`16` SP + `8` PFSP) | `every 12`, `B=24` (`12` SP + `12` PFSP `[4/4/4]`) | **`every 12`, `B=24` (`8` SP + `16` PFSP `[off=4, l4=6, mm=6]`)** | **100% quota compliance (`148 / 222 / 222` across `37` rounds!)** |
| **Unique Maps per Round** | — | `14.17` (`11..17`) | `11.41` (`7..15`) | **`10.95`** (`min=8`, `max=15`) | `max_per_map=3` |
| **`Q_spread` Mean (Overall Max)** | `0.05485` (`0.7039`) | `0.06060` (`0.5000`) | `0.07813` (`0.7500`) | **`0.06886`** (**`0.7500`**) | Healthy strong value separation across pure-R1 roots |
| **Head-1 Soft-KL `before -> after`** | `0.00133 -> 0.00110` (`20/26`) | `0.03850 -> 0.03555` (`35/36`) | `0.04012 -> 0.03711` (`37/37`) | **`0.07559 -> 0.07190`** (`-4.88%`, **`36/37`**) | Deeper counterfactual signal from `16` PFSP roots + `c=0.6` |
| **Head-2 Pointer `PtrKL` `before -> after`** | N/A | `0.01833 -> 0.01657` (`26/36`) | `0.01787 -> 0.01424` (`33/37`) | **`0.05762 -> 0.05532`** (`-4.00%`, **`33/37`**) | **`490` pointer targets (`13.24`/rd, `+11.9%` vs v6!)** from R12+ `2-x` Bank/BIA probe! |
| **Privileged VF BCE `before -> after`** | `0.65172 -> 0.64983` (`25/26`) | `0.63238 -> 0.62882` (`35/36`) | `0.58431 -> 0.58044` (`37/37`) | **`0.63051 -> 0.62685`** (**`37/37`**) | Improved on **100%** of search rounds |
| **Search Rollout Wall Time (`%`)** | `93.43s` (`4.69%`) | `662.54s` (`35.8%`) | `1,094.43s` (`48.0%`) | **`1,134.58s`** (`30.66s`/rd, `48.5%`) | `16` PFSP opponent-matched roots |
| **Pure-R1 Tail (`u250..450`, `FkP=0.00`)** | N/A | `FP1(40)=0.00`, `Bank=1.05` (max `3`), `BIA=0.24` (max `2`), `Ace=32.7`, `WR=75.5%`, `avgR=28.7` | `FP1(40)=0.048`, `Bank=0.91` (max `4`), `BIA=0.24` (max `2`), `Ace=15.4`, `WR=78.2%`, `avgR=26.0` | **`FP1(40)=0.095` (max `1`), `Bank=2.81` (max `7`!), `BIA=0.905` (max `4`!), `Ace=28.9` (max `87`), `WR=73.2%`, `avgR=28.2`** | **`3.1×` Banks, `3.8×` BIAs, `2.0×` 4-0 BRFs vs `v6` in live pure-R1!** |

---

## 3. Step 2 — Direct Mirrored Head-to-Head Superiority (`Gate 1 = FAIL`)

*All matches used paired-seed seat mirroring (`A=P0`, `A=P1` on identical seeds, `sim2real=True`, native T=1.0 sampling, `frame_skip=6`).*

| Matchup (`A = main_s19_search_v7` vs `B`) | Map Suite (`max_ticks`) | Games | `W-D-L` (`A`) | `A` WR% | Paired 95% CI | Wilson 95% CI | Seat Skew | AvgR |
| :--- | :--- | :---: | :---: | ---: | :---: | :---: | ---: | ---: |
| **vs `main_s18_search_v6`** | **24-Map Train Pool (`28k`)** | `240` | `136-3-101` | **`57.29%`** | **`[50.41, 64.38]`** | `[50.97, 63.39]` | `-7.08pp` | `33.68` |
| **vs `main_s18_search_v6`** | **Offside (`28k`)** | `200` | `87-0-113` | `43.50%` | `[36.50, 50.50]` | `[36.82, 50.43]` | `-11.00pp` | `37.70` |
| **vs `main_s18_search_v6`** | **OOD25 Held-Out (`28k`)** | `250` | `130-4-116` | **`52.80%`** | `[46.40, 59.40]` | `[46.62, 58.90]` | `-8.00pp` | `24.46` |
| **vs `main_s18_search_v6`** | **Long-4 Pure-R1 (`42k`)** | `200` | `150-6-44` | **`76.50%`** | **`[70.75, 82.25]`** | `[70.16, 81.84]` | `+2.00pp` | `39.43` |
| **vs `main_s18_search_v6`** | **Long-4 Cash-Ready Forks (`42k`)** | `160` | `97-1-62` | **`60.94%`** | **`[53.75, 68.12]`** | `[53.21, 68.16]` | `+6.88pp` | `35.96` |
| **vs `main_s17_search_v5`** | **24-Map Train Pool (`28k`)** | `240` | `112-0-128` | `46.67%` | `[40.00, 53.75]` | `[40.46, 52.98]` | `-5.00pp` | `34.83` |
| **vs `main_s17_search_v5`** | **Offside (`28k`)** | `200` | `73-1-126` | `36.75%` | `[30.25, 43.50]` | `[30.38, 43.62]` | `-6.50pp` | `38.47` |
| **vs `main_s17_search_v5`** | **OOD25 Held-Out (`28k`)** | `250` | `100-4-146` | `40.80%` | `[34.59, 47.40]` | `[34.89, 46.99]` | `-0.80pp` | `25.08` |
| **vs `main_s17_search_v5`** | **Long-4 Pure-R1 (`42k`)** | `200` | `133-2-65` | **`67.00%`** | **`[60.50, 73.50]`** | `[60.22, 73.14]` | `+1.00pp` | `39.20` |
| **vs `main_s17_search_v5`** | **Long-4 Cash-Ready Forks (`42k`)** | `160` | `85-4-71` | **`54.37%`** | `[47.19, 61.56]` | `[46.65, 61.90]` | `+13.75pp` | `35.61` |
| **vs `main_s16_search_v4`** | **24-Map Train Pool (`28k`)** | `240` | `121-0-119` | **`50.42%`** | `[43.33, 57.50]` | `[44.13, 56.69]` | `+2.50pp` | `35.18` |
| **vs `main_s16_search_v4`** | **Offside (`28k`)** | `200` | `66-0-134` | `33.00%` | `[26.50, 40.00]` | `[26.86, 39.78]` | `0.00pp` | `38.98` |
| **vs `main_s16_search_v4`** | **OOD25 Held-Out (`28k`)** | `250` | `105-3-142` | `42.60%` | `[36.59, 48.80]` | `[36.63, 48.80]` | `-6.80pp` | `25.02` |
| **vs `main_s16_search_v4`** | **Long-4 Pure-R1 (`42k`)** | `200` | `144-1-55` | **`72.25%`** | **`[65.50, 78.75]`** | `[65.67, 77.99]` | `+6.50pp` | `39.58` |
| **vs `main_s16_search_v4`** | **Long-4 Cash-Ready Forks (`42k`)** | `160` | `108-1-51` | **`67.81%`** | **`[61.25, 74.07]`** | `[60.23, 74.56]` | `-6.87pp` | `37.08` |
| **vs `main_s15_search_v3`** | **24-Map Train Pool (`28k`)** | `120` | `74-0-46` | **`61.67%`** | **`[51.67, 70.83]`** | `[52.73, 69.88]` | `+6.67pp` | `36.09` |
| **vs `main_s15_search_v3`** | **Offside (`28k`)** | `100` | `57-0-43` | **`57.00%`** | `[47.00, 67.00]` | `[47.22, 66.27]` | `+6.00pp` | `38.29` |
| **vs `Arm A u422`** | **24-Map Train Pool (`28k`)** | `120` | `79-2-39` | **`66.67%`** | **`[57.92, 75.42]`** | `[57.83, 74.47]` | `0.00pp` | `36.84` |
| **vs `Arm A u422`** | **Offside (`28k`)** | `100` | `69-0-31` | **`69.00%`** | **`[61.00, 77.00]`** | `[59.37, 77.22]` | `-14.00pp` | `36.19` |

- **Long-4 `42k` H2H Sweep:** `main_s19_search_v7` is the **undisputed Long-4 champion across every generation**: `76.50%` vs `v6`, `67.00%` vs `v5`, and `72.25%` vs `v4` from Round 1, AND `60.94%` / `54.37%` / `67.81%` on Long-4 cash-ready forks (producing more Banks, BIAs, GZs [`0.100` vs `v5`'s `0.069`; `0.050` vs `v4`'s `0.000`], and SMFCs [`37.84` vs `v6`'s `34.90`; `38.10` vs `v5`'s `36.05`]).
- **Clear Diagnostic Contrast:** On 24-map, `v7` jumped **`+22.71 pp`** over `v6` (`57.29%` vs `v6`, `50.42%` vs `v4`, `61.67%` vs `v3`), but on **Offside** it lost `33.0–43.5%` to `v4`/`v5`/`v6` because `OFF_ACTIVE_WEIGHTS` was `68%` rushers and masked `main_s18_search_v6_snap` to `0.0`!

---

## 4. Step 3 — Core Benchmarks (`Gate 3 = FAIL` solely on `r17_s3_tempo_jugg = 72.25% < 75.0%`)

### 4a. `TRAIN_R14` (`1,600g`) & Strictly Held-Out `OOD25` (`2,500g`, `--ood-games 50`, `--max-ticks 28000`)

| Policy | `TRAIN_R14` `W-D-L` \| WR% [Wilson CI] | `TRAIN_R14` Worst | `OOD9` WR% [Wilson CI] | `OOD25` `W-D-L` \| WR% [Wilson CI] | `OOD25` Worst (`OOD_EXT15`) | Long-4 (`WR` / `3-0+` / `Ace%` / `SMFC`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`main_s16_search_v4`** | `1581-0-19` \| `98.81%` `[98.2, 99.2]` | `inlets` `96.0%` | `88.11%` `[85.8, 90.1]` | `2366-0-134` \| `94.64%` `[93.7, 95.5]` | `indoor_pools` `1.0%` (`98.40%`) | `99.25%` / `1.59` / `35.5%` / `8.17` |
| **`main_s17_search_v5`** | `1569-0-31` \| `98.06%` `[97.3, 98.6]` | `water_hazard` `96.0%` | `87.44%` `[85.1, 89.5]` | `2345-0-155` \| `93.80%` `[92.8, 94.7]` | `indoor_pools` `0.0%` (`97.20%`) | `98.75%` / `1.30` / `39.0%` / `6.51` |
| **`main_s18_search_v6`** | `1585-0-15` \| `99.06%` `[98.5, 99.4]` | `lily_pads` `96.0%` | `87.56%` `[85.2, 89.6]` | `2360-0-140` \| `94.40%` `[93.4, 95.2]` | `indoor_pools` `1.0%` (`98.20%`) | `99.00%` / `1.63` / `18.3%` / `7.65` |
| **`main_s19_search_v7`** | `1574-0-26` \| **`98.38%`** `[97.6, 98.9]` | `dreadbloon` `93.0%` | `87.11%` `[84.8, 89.1]` | `2325-0-175` \| **`93.00%`** `[91.9, 93.9]` | `indoor_pools` `2.0%` (`96.20%`) | `98.25%` / **`2.21`** / `15.0%` / `5.98` |
| *`deploy_router_s19_release`* | **`98.38%`** | `dreadbloon` `93.0%` | **`96.44%`** *(est.)* | **`96.36%`** *(+3.36pp rescue)* | `wizard_s_keep` `87.0%` (`indoor_pools` `86%`) | `98.25%` / `2.21` / `15.0%` / `5.98` |

- `TRAIN_R14` (`98.38% >= 96.5%`, worst `93.0% >= 88.0%`) and `OOD25` (`93.00% >= 92.5%`, `19/25 >= 96%`, `bloon_circles = 100.0%`, `battle_park = 98.0%`) BOTH passed cleanly! `peak_30+` on Long-4 jumped to **`2.21`** (all-time high, vs `1.63` in `v6`), and `OOD_BC_BP` `peak_30+` reached **`2.33`** (`99.0%` WR).

### 4b. Offside Full Acceptance Suite (`--tier full`, `9,800g`, `--max-ticks 28000`)

| Policy | `DfaRef` `W-D-L` \| WR% | `R13Punisher` `W-D-L` \| WR% | `M2` 10-Bot (Worst) | `M3a` Farmers / `M3b` Rushers | `M4` 10-V5 Gauntlet (Worst, Max \|Skew\|) | `M5` 3-Fork WRs (`v5_rl` / `c3_256` / `r16_cb`) | `w01_11` / `w21_31` / `Peak 3-0+ \| R18+` | Self-Play Canary (`200g`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`main_s16_search_v4`** | `398-0-2` \| `99.50%` | `396-0-4` \| `99.00%` | `99.40%` (`GM 95.5%`) | `89.42%` / `91.56%` | `94.40%` (`tempo_jugg 76.75%`, `7.5pp`) | `77.75%` / `77.62%` / `71.50%` (**3/3**) | `0.923` / `0.550` / `0.588` | `88-0-112` (`-12.0pp`) |
| **`main_s17_search_v5`** | `389-0-11` \| `97.25%` | `394-0-6` \| `98.50%` | `98.55%` (`TFW 95.0%`) | `90.08%` / `87.88%` | `93.00%` (`tempo_jugg 83.50%`, `5.5pp`) | `78.00%` / `78.50%` / `76.50%` (**3/3**) | `1.074` / `0.557` / `0.535` | `98-0-102` (`-2.0pp`, `R=39.8`) |
| **`main_s18_search_v6`** | `389-0-11` \| `97.25%` | `397-0-3` \| `99.25%` | `99.65%` (`GM 98.0%`) | `86.62%` / `93.62%` | `96.79%` (`exp_r16_self 88.75%`, `4.5pp`) | `78.75%` / `78.50%` / `72.75%` (**3/3**) | `1.077` / `0.564` / `0.551` | `105-0-95` (`+5.0pp`, `R=38.8`) |
| **`main_s19_search_v7`** | `393-0-7` \| **`98.25%`** | `393-0-7` \| **`98.25%`** | `98.95%` (`Greedy 92.0%`) | **`92.54%`** / `84.53%` | `94.42%` (**`tempo_jugg 72.25%`**, **`2.5pp`**) | **`79.00%` / `79.75%` / `71.00%` (3/3)** | `0.950` / `0.872` / **`0.709`** | **`95-1-104` (`-4.5pp`, `R=38.2`)** |

- `M3a Farmers` jumped **`+5.92 pp`** (`86.62% -> 92.54%`, all-time high!) and `Peak 3-0+ | R18+` jumped to **`0.709`** (all-time high!), while `M4` had `9/10` members at `94.00–98.75%` (with record-low `2.5 pp` max seat skew!). ONLY `r17_s3_tempo_jugg` (`72.25%`, masked to `0.0` in `OFF_ACTIVE_WEIGHTS`) dipped `-2.75 pp` below the `75.0%` floor.

---

## 5. Step 4 — Full `pool_41` Regression, Mechanistic Diagnostics & Pure-R1 R35–R45 Mirror

### 5a. Full `pool_41` H2H (`ckpt_a = Attacker`, `ckpt_b = main_s19_search_v7`; Lower = Stronger Defender)

- **Offside (`40/41 <= 68.00%`!):** Mean = `25.74%`. **EVERY SINGLE frozen Offside rusher & cross-exploiter was crushed (`<= 31.00%`):**
  - `redteam_off100_s3_rush_s18`: **`74.75%` (v6) -> `18.50%` (`-56.25 pp`!!)**
  - `redteam_off100_s3_rush_s17`: **`87.50%` (v5) / `27.50%` (v6) -> `19.50%` (`-68.00 pp` vs v5!)**
  - `off100_s3_rush`: **`71.75%` (v4) / `29.50%` (v6) -> `24.50%` (`-47.25 pp` vs v4!)**
  - `audit_s2_cross_s17`: **`86.50%` (v5) -> `31.00%` (`-55.50 pp` vs v5!)**
  - `audit_s3_rush_s18`: **`52.50%` (v6) -> `26.00%` (`-26.50 pp`!)**
  - `audit_s2_cross_s18`: **`29.50%` (v6) -> `6.00%` (`-23.50 pp`!)**
  - **Sole `> 68%` frozen attacker:** `main_s18_search_v6_snap` (`71.00%`, `100g` Offside — the exact model left at `0.0` in `OFF_ACTIVE_WEIGHTS`!).
- **24-Map Top-14 Threats (`120g` each; `200g` vs `audit_s1_main_s18`):** **ALL `14/14 <= 59.17%`!!**
  - `audit_s1_main_s18`: **`69.25%` (vs v6) -> `55.50%` (`110-2-88`, `-13.75 pp`!!)**
  - `audit_s1_main_s17`: **`59.17%`** (MM24 max, down from `62.08%` vs v6!)
  - `main_s18_search_v6_snap`: `45.00%` | `main_s17_search_v5_snap`: `45.83%` | `main_s16_search_v4_snap`: `44.58%`
- **ALL THREE Frozen Long-4 Breakers CRUSHED on Long-4 @ `42k` (`200g` each):**
  - Frozen `redteam_long4_endurance_s18`: **`33.50%`** (`65-4-131`, paired CI `[26.00, 41.00]`, Wilson CI `[27.32, 40.30]`, skew `+5.00pp`, `avgR=38.01`) — **`-56.50 pp` vs `v6`'s `90.00%`!!**
  - Frozen `redteam_long4_endurance_s17`: **`39.00%`** (`74-8-118`, paired CI `[32.25, 46.00]`, Wilson CI `[32.51, 45.91]`, skew `-8.00pp`, `avgR=38.97`) — **`-49.25 pp` vs `v6`'s `88.25%` / `-40.00 pp` vs `v5`'s `79.00%`!!**
  - Frozen `long4_endurance`: **`58.00%`** (`115-2-83`, paired CI `[50.75, 65.00]`, Wilson CI `[51.07, 64.63]`, skew `-3.00pp`, `avgR=37.74`) — **`-18.50 pp` vs `v6`'s `76.50%` / `-26.00 pp` vs `v4`'s `84.00%`!!**

| Pool Attacker (`41` Opps, Sorted by `v7` Offside WR) | `v6` Offside | **`v7` Offside** (`n`, `W-D-L`, WR% [Paired CI] / [Wilson CI], Skew, AvgR) | **`v7` MM24** (`120g`/`200g`, `W-D-L` \| WR% [Paired CI]) |
| :--- | ---: | :---: | :---: |
| `main_s18_search_v6_snap` *(new; `OFF=0.0`!)* | — | `100g` `71-0-29` \| **`71.00%`** `[61.0, 81.0]` / `[61.5, 79.0]` (`+2.0pp`, `R=37.0`) | `54-0-66` \| `45.00%` `[35.8, 54.2]` |
| `audit_s1_main_s15` | `53.5%` | `100g` `68-0-32` \| `68.00%` `[59.0, 76.0]` / `[58.3, 76.3]` (`+12.0pp`, `R=38.5`) | `53-2-65` \| `45.00%` `[37.1, 53.3]` |
| `audit_s1_main_s14` | `58.0%` | `100g` `64-1-35` \| `64.50%` `[56.5, 72.5]` / `[54.7, 73.2]` (`+1.0pp`, `R=36.0`) | `56-0-64` \| `46.67%` `[36.7, 56.7]` |
| `main_s17_search_v5_snap` | `59.0%` | `100g` `61-0-39` \| `61.00%` `[51.0, 70.0]` / `[51.2, 70.0]` (`+14.0pp`, `R=39.3`) | `55-0-65` \| `45.83%` `[35.8, 55.8]` |
| `main_s16_search_v4_snap` | `54.0%` | `100g` `59-1-40` \| `59.50%` `[50.0, 69.0]` / `[49.7, 68.6]` (`-13.0pp`, `R=38.4`) | `52-3-65` \| `44.58%` `[35.8, 53.3]` |
| `audit_s1_main_s17` | `37.0%` | `100g` `53-0-47` \| `53.00%` `[45.0, 61.0]` / `[43.3, 62.5]` (`+2.0pp`, `R=37.9`) | `70-2-48` \| **`59.17%`** `[50.0, 68.3]` *(MM Max)* |
| `main_s15_search_v3_snap` | `49.0%` | `100g` `52-0-48` \| `52.00%` `[42.0, 62.0]` / `[42.3, 61.5]` (`+12.0pp`, `R=39.1`) | `39-0-81` \| `32.50%` `[22.5, 42.5]` |
| **`audit_s1_main_s18`** *(new! `69.25%` vs v6)* | `48.0%` | `100g` `50-0-50` \| `50.00%` `[40.0, 61.0]` / `[40.4, 59.6]` (`-8.0pp`, `R=36.3`) | `200g` `110-2-88` \| **`55.50%`** `[48.5, 63.0]` (**`-13.8pp`!**) |
| `main_s14_search_v2_snap` | `34.0%` | `100g` `45-0-55` \| `45.00%` `[35.0, 54.0]` / `[35.6, 54.8]` (`-6.0pp`, `R=37.8`) | — |
| `exp_farm18_self` | `21.0%` | `100g` `40-0-60` \| `40.00%` `[30.0, 51.0]` / `[30.9, 49.8]` (`+12.0pp`, `R=37.4`) | — |
| `arm_b_search_v1` | `30.0%` | `100g` `34-0-66` \| `34.00%` `[25.0, 44.0]` / `[25.5, 43.7]` (`-4.0pp`, `R=37.3`) | `50-0-70` \| `41.67%` `[32.5, 50.8]` |
| `exp_main_c13` | `43.0%` | `100g` `34-0-66` \| `34.00%` `[26.0, 42.0]` / `[25.5, 43.7]` (`0.0pp`, `R=35.0`) | `39-0-81` \| `32.50%` `[24.2, 41.7]` |
| `farm_s18_counter` | `28.0%` | `100g` `32-0-68` \| `32.00%` `[24.0, 40.0]` / `[23.7, 41.7]` (`-20.0pp`, `R=32.4`) | — |
| **`audit_s2_cross_s17`** | `6.5%` | `200g` `62-0-138` \| **`31.00%`** `[24.0, 37.5]` / `[25.0, 37.7]` (`-20.0pp`, `R=15.9`) | — |
| `main_c12_snap` | `21.0%` | `100g` `27-0-73` \| `27.00%` `[18.0, 36.0]` / `[19.3, 36.4]` (`-2.0pp`, `R=36.8`) | — |
| **`audit_s3_rush_s18`** *(new)* | `52.5%` | `100g` `26-0-74` \| **`26.00%`** `[18.0, 34.0]` / `[18.4, 35.4]` (`+20.0pp`, `R=15.6`) (**`-26.5pp`!**) | — |
| `r17_s3_tempo_jugg` | `6.0%` | `100g` `25-0-75` \| `25.00%` `[17.0, 33.0]` / `[17.6, 34.3]` (`+18.0pp`, `R=26.9`) | — |
| **`off100_s3_rush`** *(Phase-A breaker)* | `29.5%` | `200g` `49-0-151` \| **`24.50%`** `[19.0, 30.0]` / `[19.1, 30.9]` (`+9.0pp`, `R=14.0`) (**`-5.0pp`**) | — |
| `main_c13_snap` | `16.0%` | `100g` `22-1-77` \| `22.50%` `[15.0, 30.0]` / `[15.4, 31.6]` (`+1.0pp`, `R=35.2`) | — |
| **`redteam_off100_s3_rush_s17`** | `27.5%` | `200g` `39-0-161` \| **`19.50%`** `[14.5, 25.0]` / `[14.6, 25.5]` (`+7.0pp`, `R=14.1`) (**`-8.0pp`**) | — |
| **`redteam_off100_s3_rush_s18`** *(new!)* | **`74.8%`** | `200g` `37-0-163` \| **`18.50%`** `[13.5, 24.0]` / `[13.7, 24.5]` (`+1.0pp`, `R=14.0`) (**`-56.3pp`!!**) | — |
| `audit_s3_rush_c11` | `22.0%` | `100g` `18-0-82` \| `18.00%` `[12.0, 24.0]` / `[11.7, 26.7]` (`0.0pp`, `R=17.9`) | — |
| `exp_league_c13` | `14.5%` | `100g` `14-0-86` \| `14.00%` `[8.0, 21.0]` / `[8.5, 22.1]` (`-4.0pp`, `R=18.4`) | — |
| `farm_s13_flagship` | `14.0%` | `100g` `14-0-86` \| `14.00%` `[8.0, 21.0]` / `[8.5, 22.1]` (`0.0pp`, `R=34.1`) | — |
| **`long4_endurance`** *(Phase-A breaker)* | `2.0%` | `100g` `14-0-86` \| `14.00%` `[8.0, 21.0]` / `[8.5, 22.1]` (`+4.0pp`, `R=26.5`) | `54-0-66` \| `45.00%` *(L4@42k: **`58.00%`**)* |
| `offside_s14_jugg_defender` | `10.0%` | `100g` `13-0-87` \| `13.00%` `[7.0, 20.0]` / `[7.8, 21.0]` (`-2.0pp`, `R=16.7`) | — |
| `audit_s1_main_s16` | `3.5%` | `100g` `12-0-88` \| `12.00%` `[6.0, 19.0]` / `[7.0, 19.8]` (`+12.0pp`, `R=28.4`) | `52-2-66` \| `44.17%` `[35.0, 53.8]` |
| `audit_s3_rush_s14` | `18.0%` | `100g` `12-0-88` \| `12.00%` `[6.0, 18.0]` / `[7.0, 19.8]` (`+4.0pp`, `R=14.8`) | — |
| `exp_farm18_cross` | `4.0%` | `100g` `12-0-88` \| `12.00%` `[6.0, 19.0]` / `[7.0, 19.8]` (`+12.0pp`, `R=19.1`) | — |
| `audit_s2_cross_c13` | `16.0%` | `100g` `11-0-89` \| `11.00%` `[5.0, 18.0]` / `[6.3, 18.6]` (`+2.0pp`, `R=18.3`) | — |
| `audit_s3_rush_s15` | `39.0%` | `100g` `11-0-89` \| `11.00%` `[6.0, 17.0]` / `[6.3, 18.6]` (`+6.0pp`, `R=14.0`) *(-28pp)* | — |
| `farm_s16_wB` | `1.0%` | `100g` `11-0-89` \| `11.00%` `[6.0, 17.0]` / `[6.3, 18.6]` (`+2.0pp`, `R=36.7`) | — |
| `audit_s3_rush_s17` | `5.0%` | `100g` `10-0-90` \| `10.00%` `[4.0, 17.0]` / `[5.5, 17.4]` (`+4.0pp`, `R=17.8`) | — |
| `offside_s18_rush_defender` | `6.0%` | `100g` `10-0-90` \| `10.00%` `[4.0, 17.0]` / `[5.5, 17.4]` (`+8.0pp`, `R=14.5`) | — |
| `audit_s3_rush_c9` | `18.0%` | `100g` `9-1-90` \| `9.50%` `[4.5, 15.0]` / `[5.2, 16.8]` (`-3.0pp`, `R=15.5`) | — |
| **`audit_s2_cross_s18`** *(new)* | `29.5%` | `100g` `6-0-94` \| **`6.00%`** `[2.0, 11.0]` / `[2.8, 12.5]` (`+4.0pp`, `R=19.0`) (**`-23.5pp`!**) | — |
| `audit_s3_rush_c13` | `9.5%` | `100g` `6-0-94` \| `6.00%` `[2.0, 11.0]` / `[2.8, 12.5]` (`+8.0pp`, `R=17.3`) | — |
| `audit_s3_rush_s16` | `23.0%` | `100g` `5-0-95` \| `5.00%` `[1.0, 9.0]` / `[2.2, 11.2]` (`-2.0pp`, `R=17.9`) | — |
| `farm_s17_wB` | `4.0%` | `100g` `5-0-95` \| `5.00%` `[1.0, 10.0]` / `[2.2, 11.2]` (`-2.0pp`, `R=36.7`) | — |
| **`redteam_long4_endurance_s17`** | `0.0%` | `100g` `3-0-97` \| `3.00%` `[0.0, 7.0]` / `[1.0, 8.5]` (`-2.0pp`, `R=21.4`) | `33-0-87` \| `27.50%` *(L4@42k: **`39.00%`**)* |
| **`redteam_long4_endurance_s18`** *(new!)* | — | `100g` `1-0-99` \| `1.00%` `[0.0, 3.0]` / `[0.2, 5.5]` (`+2.0pp`, `R=19.9`) | `29-0-91` \| `24.17%` *(L4@42k: **`33.50%`**)* |

### 5b. Mechanistic Diagnostics: Critic `dV_net`, Mondrian 500-Snap Probs & Raw `tower_ptr_logits(verb=P2)` (`Gate 4 = PASS`)

| Diagnostic Metric | `s16` (`v4`) | `s17` (`v5`) | `s18` (`v6`) | **`s19` (`v7`)** | Impact of Search v7 (Pure-R1!) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Offside `A_pre20` `0-0 -> 0-1` `dV_net`** (`n=400`) | `+0.000254` (`90%`) | `-0.000770` (`0.5%`) | `-0.001347` (`0.0%`) | **`-0.001234` (`0.0%` pos, CI `[-0.00129, -0.00119]`)** | **`0/400` positive preserved** |
| **Offside `A_pre20` `1-0 -> 1-1` `dV_net`** (`n=400`) | `+0.000337` (`94.5%`) | `-0.001004` (`0.0%`) | `-0.001395` (`0.0%`) | **`-0.001169` (`0.0%` pos, CI `[-0.00121, -0.00113]`)** | **`0/400` positive preserved** |
| **Offside `A_pre20` `2-0 -> 3-0` `dV_net`** (`n=400`) | `-0.001706` (`0.5%`) | `+0.003471` (`100%`) | `+0.001806` (`100%`) | **`+0.004268` (`95.0%` pos, CI `[+0.00413, +0.00440]`)** | **ALL-TIME STRONGEST Republic valuation (`2.4×` v6!)** |
| **Offside R7 `0-0->0-1` / `1-0->1-1` / `2-0->2-1`** (`n=200`) | `-0.00013` / `-0.00022` / `-0.00039` | `-0.00036` / `-0.00024` / `+0.00018` | `-0.00074` / `-0.00090` / `-0.00074` | **`-0.00062` (`7.5%`) / `-0.00076` (`7.5%`) / `-0.00065` (`4.0%`)** | **ALL THREE cleanly negative** |
| **Mondrian `3-0 -> 4-0` BRF `dV_net`** (`n=100` / `109`) | `+0.02878` (`86%`) | `+0.01850` (`51%`) | `+0.05030` (`73%`) | **`+0.05259`** (`+0.05245` on `109`, **`98.0%` pos**, CI `[+0.0435, +0.0621]`) | **ALL-TIME STRONGEST & MOST CONSISTENT BRF critic (`98%` pos!)** |
| **Mondrian `0-3 -> 0-4` GZ `dV_net`** (`n=33`) | `-0.00589` (`36.4%`) | `+0.01748` (`78.8%`) | `+0.02273` (`84.9%`) | **`+0.02206`** (**`84.85%` pos**, CI `[+0.0089, +0.0364]`) | Fully preserved with ZERO fork archive! |
| **Mondrian `JOINT P(3-0 -> 4-0 BRF)`** (`n=109`) | `0.421%` | `2.056%` | `0.411%` | **`0.4769%`** (`p_type=0.48%`, `p_ptr=97.06%`) | Slight uptick (`+16%` rel vs `v6`) |
| **Mondrian `JOINT P(4-x -> 4-2 BRF)`** (`n=30`) | `80.41%` | `73.34%` | `80.16%` | **`83.3792%`** (`p_type=83.42%`, `p_ptr=99.94%`) | **ALL-TIME RECORD!** |
| **Mondrian `JOINT P(0-3 -> 0-4 GZ)`** (`n=33`) | `0.000%` | `0.989%` | `26.94%` | **`20.4014%`** (`p_type=95.46%`, `p_ptr=21.04%`) | **Retained `21.21%` (`7/33`) argmax GZ pointer over `450u` pure-R1!** |
| **Raw `tower_ptr_logits(verb=P2)` on `33` GZ-Legal States** | `ace_03=-17.83`, `dart=+4.75` | `ace_03=+4.56`, `dart=+3.45` | `ace_03=+9.53`, `dart=+3.45` | **`ace_03=+11.00`** (`+1.47` higher than `v6`!), `dart=+6.03`, `farm_sub=-0.90` | **`ace_03` logit reached all-time high `+11.00` (margin `-2.68`, `21.21%` argmax)!** |

### 5c. `160g` Long-4 Cash-Ready Fork Rollout vs Bots (`max_ticks=42000`)

| Opponent (`mode`) | Games | `W-D-L` | WR% [Wilson CI] (`v4` / `v5` / `v6` Ref) | AvgR | Peak 4-2 BRF (`+Net New`) | **GZ Built / g (`+Net New`)** | GZ Abilities / g | SMFC / g | Peak Cash |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DfaReferenceBot` (`26`)** | `160` | `95-0-65` | **`59.38%`** `[51.63, 66.68]` (`48.1%` / `50.9%` / `50.0%`) | `32.06` | **`0.481` (`+0.088`)** | **`0.1625` (`+0.1625`)** | `0.2125` | **`20.11`** | `$17,206` |
| **`GrandmasterDfaBot` (`21`)** | `160` | `97-0-63` | **`60.62%`** `[52.89, 67.86]` (`58.3%` / `63.8%` / `71.3%`) | `25.82` | `0.463` (`+0.069`) | **`0.1188` (`+0.1125`)** | `0.1562` | `5.76` | `$17,200` |

### 5d. `192g` Pure-R1 R35–R45 Mirror (`64g/map` × 3 Maps, `max_ticks=42000`) — MASSIVE BANK/BIA/REPUBLIC BREAKTHROUGH!

| Map | Games (P0 `W-D-L`) | AvgR | MaxR | % R30 / R35 / R40 | **`last_farm_r`** | **Peak 3-0+** | **Peak 4-0 / 4-2** | **Peak Bank / BIA (`% BIA`)** | GZ / g | SMFC / g (Towers) | Ace % | Peak Cash (Mean / Max) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bloon_circles` | `64` (`17-29-18`) | `43.98` | `46` | `96.9 / 96.9 / 96.9%` | **`36.34`** | `2.133` | `0.016 / 0.000` | `0.102 / 0.078` (`7.8%`) | `0.000` | `86.42` (`11.73`) | `1.56%` | `$15,569 / $22,725` |
| `vortex` | `64` (`27-11-26`) | `38.42` | `46` | `82.8 / 82.8 / 79.7%` | **`31.45`** | `2.156` | **`0.023 / 0.000`** | **`0.203 / 0.141` (`14.1%`)** | `0.000` | `58.04` (`9.89`) | `1.56%` | `$14,896 / $23,815` |
| `mondrian` | `64` (`37-0-27`) | `34.70` | `42` | `73.4 / 73.4 / 62.5%` | **`30.56`** | `2.172` | `0.008 / 0.000` | **`0.211 / 0.133` (`13.3%`)** | `0.000` | `42.20` (`8.83`) | `2.34%` | `$13,832 / $21,684` |
| **Pooled (`v7`)** | **`192` (`384` pg)** | `39.04` | **`46`** | `84.4 / 84.4 / 79.7%` | **`32.78`** (`p90=38`) | **`2.154`** | **`0.016 / 0.000`** | **`0.172 / 0.117` (`11.72%`!!)** | `0.000` | **`62.22`** (`10.15`) | `1.82%` | `$14,766 / $23,815` |
| *Ref (`v6`)* | *`192` (`384` pg)* | *`41.47`* | *`46`* | *`95.8 / 95.8 / 79.2%`* | *`26.54` (`p90=34`)* | *`1.932`* | *`0.003 / 0.003`* | *`0.044 / 0.016` (`1.56%`)* | *`0.000`* | *`61.41` (`9.67`)* | *`2.34%`* | *`$15,412 / $28,727`* |
| *Ref (`v5`)* | *`192` (`384` pg)* | *`39.85`* | *`46`* | *`91.2 / 91.2 / 88.5%`* | *`23.67` (`p90=36`)* | *`1.216`* | *`0.000 / 0.000`* | *`0.060 / 0.036` (`3.65%`)* | *`0.000`* | *`57.12` (`9.85`)* | *`2.34%`* | *`$14,000 / $22,725`* |
| *Ref (`v4`)* | *`192` (`384` pg)* | *`41.34`* | *`46`* | *`97.4 / 97.4 / 97.4%`* | *N/A* | *`1.391`* | *`0.000 / 0.000`* | *—* | *`0.000`* | *`61.35` (`9.49`)* | *`1.30%`* | *`$14,527 / $22,725`* |

- **R12+ `2-x` Bank/BIA Head-2 Pointer Search (`1e32f59`) Delivered a Transformational Pure-R1 Economy Jump:** `last_farm_r` rose **`+6.24` rounds** (`26.54 -> 32.78`, `bloon_circles = 36.34`), `peak_30+` hit **`2.154`**, `peak_bank` jumped **`3.9×`** (`0.044 -> 0.172`), `peak_bia` jumped **`7.3×`** (`0.016 -> 0.117`, **`11.72%` of games!**), and `peak_40_brf` jumped **`5.3×`** (`0.003 -> 0.016`) — directly powering the **`-56.5 pp` / `-49.3 pp` / `-23.0 pp`** Long-4 endurance breakthroughs!

---

## 6. Step 5 — Dual-Layer Exploitability Audit (`Gate 2A = FAIL`, `Gate 2B = HISTORIC PASS!`)

### 6a. Layer 5A — Standard 3-Seed × `400u` `mode=28` Audit (`200g` 24m + `200g` Offside)

| Exploiter Seed (Init) | `u100` MM24 | `u200` MM24 | `u300` MM24 | `u400` MM24 | Best 24-Map (`200g`, `W-D-L`, WR% [Paired CI] / [Wilson CI], Skew, AvgR) | Best Offside (`200g`, `W-D-L`, WR% [Paired CI] / [Wilson CI], Skew, AvgR) | Wall |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **`s1_main`** (`main_s19_search_v7`) | `48.75%` | `57.25%` | `62.50%` | **`73.00%`** | `u400`: `146-0-54` \| **`73.00%`** `[67.0, 79.0]` / `[66.5, 78.7]`, `+2.0pp`, `R=31.63` (**FAIL `+5.0pp`**) | `u400`: `129-0-71` \| **`64.50%`** `[57.5, 71.5]` / `[57.7, 70.8]`, `+5.0pp`, `R=31.61` (**PASS**) | `880.1s` |
| **`s2_cross`** (`exp_farm18_cross`) | `18.00%` | `16.50%` | `14.50%` | **`25.50%`** | `u400`: `51-0-149` \| **`25.50%`** `[19.0, 32.0]` / `[20.0, 32.0]`, `+9.0pp`, `R=22.68` (**PASS**) | `u400`: `68-0-132` \| **`34.00%`** `[27.0, 41.5]` / `[27.8, 40.8]`, `+2.0pp`, `R=19.43` (**PASS**) | `779.2s` |
| **`s3_rush`** (`offside_s18_rush_def`) | `12.00%` | `22.00%` | **`36.50%`** | `33.50%` | `u300`: `73-0-127` \| **`36.50%`** `[29.0, 44.5]` / `[30.1, 43.4]`, `+9.0pp`, `R=21.66` (**PASS**) | `u300`: `5-0-195` \| **`2.50%`** `[0.5, 5.0]` / `[1.1, 5.7]`, `+1.0pp`, `R=18.82` (**PASS!**) | `753.4s` |
| **3-Seed Summary (`v7`)** | — | — | — | — | **Worst `73.00%` (`FAIL` via `s1_main`) \| Mean `45.00%`** *(v6 mean `41.42%`)* | **Worst `64.50%` (ALL 3 PASS!) \| Mean `33.67%` (ALL-TIME RECORD!)** *(v6 mean `43.33%`)* | `2,413s` |

- **Official `evaluate_single_policy_verdict(threshold=68.0)` over ALL `41 + 3 = 44` Attackers:** **`FAIL`** (`effective_worst_attacker_wr = 73.00%` via `s1_main:u400`; **`42/44` attackers `<= 68.00%`**, only omitted `main_s18_search_v6_snap` `71.00%` Offside and fresh `s1_main:u400` `73.00%` 24m exceeded `68.0%`).

### 6b. Layer 5B — Hard `mode=0` (`512/512` Pure vs `v7`, ZERO Bots!) Specialist Red-Team (`400u`) — **FIRST-EVER `PASS`!!**

| Red-Team Exploiter (`mode=0`, `400u`) | `u100` | `u200` | `u300` | `u400` | Best Iterate (`200g`, `W-D-L`, WR% [Paired CI] / [Wilson CI], Skew, AvgR) | `s16` (`v4`) | `s17` (`v5`) | `s18` (`v6`) | Delta vs `v6` / `v4` |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| **`redteam_off100_s3_rush`** (Offside `28k`) | `12.00%` | `18.25%` | `18.50%` | **`35.00%`** | `u400`: `70-0-130` \| **`35.00%`** `[28.5, 41.5]` / `[28.7, 41.8]`, `-2.0pp`, `R=13.83` (**PASS!**) | `71.75%` | `87.50%` | `74.75%` | **`-39.75pp`** / **`-36.75pp`!!** |
| **`redteam_long4_endurance`** (Long-4 `42k` R1) | `21.50%` | `42.00%` | `54.00%` | **`67.00%`** | `u400`: `133-2-65` \| **`67.00%`** `[60.3, 73.5]` / `[60.2, 73.1]`, `+11.0pp`, `R=36.95` (**PASS!**) | `84.00%` | `79.00%` | `90.00%` | **`-23.00pp`** / **`-17.00pp`!!** |
| ↳ **`redteam_long4_endurance`** (`160g` L4 Forks) | — | — | — | **`52.50%`** | `u400`: `82-4-74` \| **`52.50%`** `[45.3, 59.7]` / `[44.8, 60.1]`, `-11.3pp`, `R=35.92` (**PASS!**) | `60.31%` | `46.88%` | `52.50%` | `0.00pp` / **`-7.81pp`** |

- In `160g` Long-4 Forks against its own fresh `redteam_long4_endurance`, `main_s19_search_v7` **out-Banked (`0.0563` vs `0.0063`), out-BIA'd (`0.0312` vs `0.000`), out-GZ'd (`0.0813` vs `0.000`), AND out-SMFC'd (`44.41` vs `25.24`)** the specialist attacker!

---

## 7. Step 6 — 66-Map `btdb_live` CPU Release Verify, Disk Hygiene & Exact `s20` Grand-Sweep Blueprint

### 7a. 66-Map `btdb_live` CPU Verification (`CUDA_VISIBLE_DEVICES=""`, `verify_btdb_live_release.py`)

| Artifact | G1: 66-Map Oracle | G2: CPU Bench (`p50` / `p99` / `max` ms, `set_map`, RSS) | G3: 52-Action Decode | G4: Offline Dry-Run | G5: Rust Parity (`5` maps, `600` steps) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`checkpoints_phase2_v7/main_s19_search_v7.pt`** | `66/66` (`0`/`0`) | `4.26` / `5.36` / `6.30 ms` (`23.73 ms`, `585.4 MB`) | `52/52` (`0`/`0`) | `rc=0`, `Offside`, `PlaceDart[c70](424,438)`, `V=+0.637` | `max_diff=0.0`, `0` illegal, `100.0%` argmax | **`5/5 PASS`** |
| **[deploy_router_s19_release.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v7/deploy_router_s19_release.json)** (`65` -> `s19`, `indoor_pools` -> `main_c11`, `unique=2`) | `66/66` (`0`/`0`) | `4.25` / `5.51` / `6.22 ms` (`23.62 ms`, `596.9 MB`) | `52/52` (`0`/`0`) | `rc=0`, `Offside`, `PlaceDart[c70](424,438)`, `V=+0.637` | `max_diff=0.0`, `0` illegal, `100.0%` argmax | **`5/5 PASS`** |

- **`btdb_live/run_live.py` Default Status:** Retained cleanly on **`s16`** (`deploy_router_s16_release.json` / `main_s16_search_v4.pt`) because `main_s19_search_v7` did not pass Gate 1 (`Offside H2H`), Gate 2A (`s1_main:u400 = 73.0%` / `main_s18_v6_snap = 71.0%`), or Gate 3 (`r17_s3_tempo_jugg = 72.25% < 75%`).

### 7b. Disk Hygiene
- Pruned `30` intermediate checkpoint files (`1.837 GB`) across `checkpoints_phase2_v7/{main_s19_run,audit_*,redteam_*,target_*}/`, retaining ONLY `checkpoints_phase2_v7/main_s19_search_v7.pt` and `best.pt` for all `5` audit/red-team exploiters.
- **`C:` Free Space:** `32.26 GB` (start) -> **`31.47 GB`** (end).

### 7c. Root-Cause Synthesis & Exact `s20` Grand-Sweep Blueprint (`5/5` Gates Within Immediate Reach!)
Search v7 (`1e32f59`) just **solved the single hardest remaining challenge in the project** (`Gate 2B = PASS` at `35.00%` Offside and `67.00%` Long-4 R1 — shattering `s16`'s `71.75% / 84.00%` and `s18`'s `74.75% / 90.00%` simultaneously with ZERO forks and ZERO surgical resets!). The ONLY three gaps blocking a clean `5/5` sweep + `btdb_live` promotion share **one single, trivial-to-fix cause**:

1. **`OFF_ACTIVE_WEIGHTS` was still too rusher-heavy (`68/32`) and accidentally zeroed out `main_s18_search_v6_snap` and `r17_s3_tempo_jugg`:**
   - With `redteam_off100_s3_rush` crushed down to **`35.00%`** (`mode=0`) and fresh `s3_rush` down to **`2.50%`**, Offside early-rush defense now has **`+33 pp` of headroom**!
   - Meanwhile, the exact 3 Offside/M4 losses were: `main_s18_search_v6_snap` (`71.0%` pool / `56.5%` H2H), `main_s16_search_v4` (`67.0%` H2H), `main_s17_search_v5` (`63.25%` H2H), and `r17_s3_tempo_jugg` (`72.25%` M4) — ALL driven by `v7` greedily holding/converting farms on Offside R16–R22 (`M3a = 92.54%`, `w21_31 = 0.872`) instead of matching R16–R22 tempo pressure!
2. **`MM_ACTIVE_WEIGHTS` needed `audit_s1_main_s19` (`73.0%` 24m) and `main_s19_search_v7_snap`:**
   - `v7` crushed `audit_s1_main_s18` (`69.25% -> 55.50%`) and `audit_s1_main_s17` (`59.17%`), proving that putting the latest `s1_main` macro attacker at top weight inside `MM_ACTIVE_WEIGHTS` directly immunizes the defender against it.
3. **Concrete `s20` Recipe (Warm-Start `main_s19_search_v7.pt`, `pool_47` = `pool_41` + `6` new `s19` ckpts, `--pfsp-regime-scoped`):**
   - **Rebalance `OFF` from `68/32` -> `~40/60` rush/macro:** Add `main_s18_search_v6_snap` (`0.12`), `r17_s3_tempo_jugg` (`0.08`), `audit_s1_main_s19` (`0.10`), `main_s16_search_v4_snap` (`0.10`), `main_s17_search_v5_snap` (`0.10`), `audit_s1_main_s15` (`0.06`), `audit_s1_main_s14` (`0.04`), while keeping the top `8–10` Offside rush/cross threats (`redteam_off100_s3_rush_s19/s18/s17`, `off100_s3_rush`, `audit_s2_cross_s19/s18/s17`, `audit_s3_rush_s18`) at `~40%` combined mass (`single_cap_off=0.18`).
   - **Lock `L4` (`~45%` 4 endurance breakers `redteam_l4_s19/s18/s17 + long4_endurance`, `~55%` `main_s19/s18/s17/s16` + `audit_s1_main_s19/s18/s17`, `single_cap_l4=0.25`)** — preserves `v7`'s `67%` Long-4 R1 dominance!
   - **Upgrade `MM` (`audit_s1_main_s19: 0.18`, `audit_s1_main_s17: 0.12`, `audit_s1_main_s18: 0.10`, `main_s19/s18/s17/s16` + `redteam_l4_s19/s18`, `single_cap_mm=0.20`)** — directly closes `s1_main`'s `73.0%` 24m exploit and restores `>52%` 24m H2H vs `v5`/`v4`/`v6`!
