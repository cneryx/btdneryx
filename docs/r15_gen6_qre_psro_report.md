# R15 (Gen 6) Unified 4-Main Orthogonal QRE-PSRO Campaign Report

- **Date (UTC):** `2026-12-27`
- **Base Commit:** `dffbbb4` (R15 Stage 0 upgrades: Stage-0A `DfaReferenceBot` R20–R26 farm/GZ/BFB fix, exact mirror-balanced `select_stratified_fork_snaps`, `solve_basin_floored_deploy_minimax`, `v5_deploy_router_v1` map-aware router)
- **Sim Provenance:** `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity`, `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends`, Offside `sim_hash=1978f5d76379096d...`
- **Training Discipline:** Pure RL only (`--shaping 0.0`, no logit hacking, no `baked_W` in training, `--search-every 0`, `--sim2real` everywhere, `0%` map leakage into `OOD25` verified via `rl.map_partitions.assert_zero_leakage`)
- **Orchestrator & Artifacts:** `scripts/run_r15_gen6.py`, `checkpoints_r15_gen6/`, `logs/r15_gen6/`

---

## 1. Executive Summary & Headline Outcomes

R15 (Gen 6) achieved **three decisive production breakthroughs** while exposing **one brutally important equilibrium failure mode** on Offside that must be fixed in R16:

1. **Breakthrough #1 — Multi-Map / V4 / Late-Game Unification Succeeded Across ALL 4 Gen-6 Mains:**
   - Giving every Gen-6 main V4 sparring (`0.06–0.10`) and broad zero-leakage `M=32` pools (`POOL_GEN_24` / `POOL_SPEC_16`) eliminated R14's severe specialist collapse:
     - **`r15_s1_gen`** (25-map pool, `v4_frac=0.10`, `D_map=48`) set new all-time production records (paired apples-to-apples vs `r14_s1_gen` on identical seed `154001`):
       - **Zero-Leakage `OOD25`:** **`95.40%`** (`2385-0-115`, boot 95% CI `[94.56%, 96.20%]`, `+0.30 pp` vs `r14_s1_gen`'s `95.10%`), with **`22/25`** unseen maps `>= 95%` (vs `20/25`) and **`13/25`** at `100.0%` (vs `9/25`).
       - **`OOD8`:** **`98.25%`** (`+1.00 pp`), **`OOD7`:** **`98.71%`** (`+0.14 pp`), **`OOD_EXT15`:** **`98.87%`** (`+0.90 pp`), **`battle_river`:** **`95.00%`** (`+7.00 pp`), **`battle_park` GM+PF:** **`86.00%`** (`+8.00 pp`).
       - **Stage-0A `DfaReferenceBot` (R20–R26 farm/GZ/BFB fix):** **`99.75%`** Offside (`+2.00 pp`), **`98.00%`** `concrete_alley`, **`100.00%`** `water_hazard` (`+10.00 pp`), and **`97.00%`** (`97-0-3`, AvgR `27.84`, R20+ `89.0%`, R25+ `80.0%`) on strictly held-out `battle_park`.
       - **Strictly Held-Out 3-HO V4:** **`98.17%` mean** (`c3_t128` `97.50%`, `e2_cross` `97.25%`, `s1_st2` **`99.75%`** — **`+7.09 pp`** over `r14_s1_gen`'s `91.08%`, `+20.00 pp` on `s1_stage2_unlocked`).
       - **Exact Mirror-Balanced R16–R28 Forks:** **`90.75%`** (`363-0-37`, skew `-0.50pp`, SMFC/g `8.32`) vs `c3_t256_fork25` and **`68.00%`** (`272-0-128`, CI `[63.75%, 72.00%]`, SMFC/g **`19.02`**) vs `v5_randlock_anchor` (**`+5.12 pp`** over `r14_s1_gen`'s `62.88%`).
       - **Offside Blind-Spot Closure:** `r15_s1_gen` reversed its R14 Offside weaknesses completely — jumping from `3.25%` -> **`98.5%`** vs `exp_r14_cross` (`19-0-1` in 20g forensics) and `9.75%` -> **`99.8%`** vs `r14_s4_early` (`20-0-0` in 20g forensics), earning **`50.68%` #1 weight** in Exact LP Post-Main `deploy_minimax` (`55.51%`).
     - **All 3 Specialist Mains Unified Strongly:** `r15_s3_tempo` jumped to **`91.80%` `OOD25`** (`+10.32 pp` vs `r14_s3_tempo`) and **`95.87%` 3-HO V4** (`+12.54 pp`); `r15_s2_jugg` jumped to **`86.30%` `OOD25`** (`+12.86 pp`), **`81.00%` held-out `battle_park` DfaRef** (`+34.00 pp`), and **`90.96%` 3-HO V4** (`+7.42 pp`); `r15_s4_early` jumped to **`78.74%` `OOD25`** (`+18.08 pp`), **`64.00%` `battle_park` DfaRef** (`+62.00 pp`), and **`91.04%` 3-HO V4** (**`+65.54 pp`** over `r14_s4_early`'s `25.50%`).
     - **True Game-Sampled Ensembles Improved Across Every Out-of-Distribution Metric:** `Post-Main deploy_minimax` reached **`91.56%` `OOD25`** (`+15.02 pp` vs R14 Post-Main) and **`93.79%` 3-HO V4** (`+26.00 pp`); `End deploy_minimax` reached **`80.04%` `OOD25`** (`+8.52 pp` vs R14 End) and **`84.38%` 3-HO V4** (`+20.26 pp`).

2. **Breakthrough #2 — Exact Mirror-Balanced Forks (`select_stratified_fork_snaps`) Eliminated R14's Fork Seat Bias & Production Map-Aware Router Passed CPU Verification:**
   - Mirror-balanced `100` `base+twin` fork pairs (`200` snapshots, `400g` mirrored) eliminated R14's systematic `+11pp` to `+15pp` P0 skew on `v5_randlock_anchor` forks (`r14_s1_gen`: `+11.0pp` -> **`+0.75pp`**; `r15_s3_tempo`: **`+0.50pp`**; `r15_s2_jugg`: **`+0.75pp`**; `End deploy_minimax`: `+12.5pp` -> **`+1.25pp`**).
   - All three production deploy artifacts — `logs/r15_gen6/deploy_bundle_offside.json`, `logs/r15_gen6/deploy_bundle_multimap.json` (`r15_s1_gen`), and `logs/r15_gen6/deploy_router.json` (`v5_deploy_router_v1`) — exported with `0.00e+00` weight drift and passed `--verify-load-cpu` on `btdb_live.v5_adapter.V5LiveAgent` (`377.3 ms` router load, `4/4` deduplicated `D_map=48` models, `1.2–2.3 ms`/tick CPU latency).

3. **Brutally Honest Failure Mode — Offside `End deploy_minimax` Regressed to `77.26%` Exact LP (`79.26%` Basin-Floored), Missing the `<= 58%` Target by `+19.26 pp`:**
   - **Root Cause A (Self-Inflicted Gate Disqualification, `-10.17 pp` LP loss):** The new hard single-seed `OOD9 >= 80.0%` gate disqualified BOTH `r15_s2_jugg` (`79.39%` vetting OOD9, CI `[76.67, 82.00]`; `79.61%` Stage-4 OOD9) and `r15_s4_early` (`78.67%` vetting OOD9, CI `[76.00, 81.33]`; **`80.33%` Stage-4 OOD9**) by `< 1.4 pp` despite both crushing 10-Bot (`99.75%` / `97.08%`), Stage-0A `DfaRef` (`100.0%` / `99.5%`), `baked_W` (`100.0%`), and 3-HO V4 (`91.54%` / `91.37%`). Yet `r15_s4_early` **crushed `exp_r15_self` `95.25%` (`381-0-19`)** and `r15_s2_jugg` held `exp_r15_cross` to **`55.00%`**. Under counterfactual Offside eligibility (admitting all 4 Gen-6 mains), Post-Main `deploy_minimax` reaches **`50.0000%` (exact equilibrium)** and End `deploy_minimax` drops by **`-10.17 pp`** to **`67.09%`**.
   - **Root Cause B (Fresh-Exploiter Vulnerability Persists Even at `63.56%` / `57.51%`):** Stage-0 diagnostic exploiter `exp_r14_end_diag` cracked R14's `63.56%` 4-member End ensemble at **`96.69%`** `[96.06%, 97.27%]`, and both Stage-3 fresh `85.2M` exploiters cracked R15's Basin-Floored Post-Main ensemble (`exp_r15_self`: **`97.27%`** `[96.32%, 98.12%]`; `exp_r15_cross`: **`98.22%`** `[97.76%, 98.60%]`) because the `2.0 pp` penalty cap restricted the fallback `jugg`/`early` basin floors (`r14_s2_jugg`, `r14_s4_early`) to just `3.80%` each while `r15_s1_gen + r15_s3_tempo` absorbed `92.39%` of the mass.
   - **Root Cause C (`r12_s1` `ZERO_LEAD_POP` Blind Spot on `r15_s2_jugg` & `bloon_circles` Drop on `r15_s1_gen`):** Because `exp_r14_end_diag` pushed `r12_s1`'s dual weight `q*` to `0.00%` (`1.00%` floor), `r15_s2_jugg` still lost `16.0%` (`3-0-17` forensics, `17/17` losses with `ZERO_LEAD_POP`) to `r12_s1`. On `bloon_circles`, `r15_s1_gen` dropped from `52.0%` (`r14_s1_gen` paired re-baseline) to `30.0%` (`GM 10% / PF 50%`) despite adding reserve loop maps.

---

## 2. Stage 0 — R14 End Diagnostic Exploiter (`exp_r14_end_diag`), Smart `K=10` Seed Admission & `dw=0.60` `train_meta`

### 2.1 Stage-0 Diagnostic Exploiter (`exp_r14_end_diag`, `85.2M` Strict `--mode 0` vs R14 End `deploy_minimax`)

- **Init / Training:** Seed `1900`, init from `checkpoints_r14_gen5/r14_s3_tempo/latest.pt`, `650u` (`N=512`, `T=256`), `--pfsp-mode nash --payoff-json logs/r14_gen5/payoff_end_deploy_minimax.json --league-dir checkpoints_r14_gen5/end_league`.
- **Hygiene (`skip_warmup_updates=15`):** `healthy=True`, `u100=96.0%`, `upd90=30` (`sustained2=60`), `peak=100.0%@U450`, `final=97.9%`, `AvgR=13.8`, `flags=[]`.
- **Exact Paired-Bootstrap WR vs R14 End `deploy_minimax` (`63.56%`):** **`96.69%`** (paired 95% CI **`[96.06%, 97.27%]`**, `200` paired seeds):
  - Beat all 4 active R14 End defenders decisively: `r14_s2_jugg` (`45.02%` wt) **`99.50%`** (`398-0-2`, skew `-1.0pp`), `r14_s4_early` (`35.53%` wt) **`99.75%`** (`399-0-1`, skew `+0.5pp`), `r13_s1_gen` (`10.30%` wt) **`73.75%`** (`292-6-102`, skew `-3.5pp`), `r11_g2_s2` (`9.14%` wt) **`96.75%`** (`387-0-13`, skew `+2.5pp`).
  - Only lost to `r14_s3_tempo` (`37.00%`, `143-10-247`, which had `0.00%` weight in R14 End). Also beat `r14_s1_gen` (`58.00%`), `r12_s1` (`92.63%`), `exp_r14_self` (`61.25%`), and `exp_r14_cross` (`65.63%`).
- **Smart Admission Decision:** `96.69% > 68.0%` AND `healthy=True` -> **ADMITTED `exp_r14_end_diag` as the 10th seed** (replacing `exp_r13_cross`), with `36/36` Core-9 pairs imported from `logs/r14_gen5/payoff_cache.json` (`0` redundant evals).

### 2.2 Lossless `K=10` Seed Pool, Fresh Stage-0A `DfaRef` & `dw=0.60` Blended `train_meta_pre_main.json`

Pre-Main `K=10` `deploy_minimax` rose from `63.56%` -> **`70.27%`** upon admitting `exp_r14_end_diag`. All 10 seeds were evaluated fresh against R15 Stage-0A `DfaReferenceBot` (`mode=26`, `400g` Offside, seat=`P0`, `--sim2real`):

| Seed Member | Role / Basin | Fresh Stage-0A `DfaRef` Offside (In-Pool, seat=P0) | AvgR | R18+% | Dual LP `q*` | Blended `train_meta` (`dw=0.60`, `tau=0.12`, floor `1%`) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| **`exp_r14_end_diag`** | Stage-0 Diag Exploiter (`diag`) | `280-0-120` (`70.00%`) | 16.74 | 55.2% | 20.85% | **27.62%** (`slot0`) |
| **`exp_r14_self`** | Exploiter (`tempo`) | `368-0-32` (`92.00%`) | 15.39 | 23.2% | 29.76% | **21.57%** (`slot1`) |
| **`r14_s4_early`** | R14 Main (`early`) | `396-0-4` (`99.00%`) | 14.13 | 0.2% | 28.62% | **17.59%** |
| **`r14_s3_tempo`** | R14 Main (`tempo`) | `399-0-1` (`99.75%`) | 14.09 | 0.8% | 18.22% | **14.61%** |
| **`exp_r14_cross`** | Exploiter (`jugg`) | `386-0-14` (`96.50%`) | 14.30 | 1.0% | 2.55% | **12.01%** |
| `r14_s2_jugg` | R14 Main (`jugg`) | `398-0-2` (`99.50%`) | 13.04 | 0.5% | 0.00% | `1.88%` |
| `r14_s1_gen` | R14 Main (`gen`) | `393-0-7` (`98.25%`) | 14.14 | 2.5% | 0.00% | `1.72%` |
| `r13_s1_gen` | R13 Main (`gen`) | `342-0-58` (`85.50%`) | 15.72 | 38.8% | 0.00% | `1.00%` |
| `r11_g2_s2` | Backup Main (`r11g2s2`) | `322-0-78` (`80.50%`) | 15.08 | 29.8% | 0.00% | `1.00%` |
| `r12_s1` | Vetted Main (`r12s1`) | `196-0-204` (`49.00%`) | 13.25 | 0.0% | 0.00% | `1.00%` |

*(Note: All 4 Stage-1 runs verified `map_summary_dim=48` and exact startup slots `slot0=exp_r14_end_diag (26.7%)`, `slot1=exp_r14_self (21.0%)`.)*

---

## 3. Stage 1 & Stage 2 — 4 Unified `D_map=48` Gen-6 Mains: Vetting, Unification Auto-Polish & Forensics

### 3.1 Upgraded 5-Gate Mandatory Vetting & Unification Auto-Polish Safety Valve

Gates: Offside 10-Bot (`>=95.0%` macro, `min >=80.0%`), Offside Stage-0A `DfaRef` (`>=75.0%`), `baked_W` (`>=99.0%`), **`OOD9 >= 80.0%`**, and **`3-HO V4 >= 75.0%` mean (`min >= 65.0%`)**.

| Gen-6 Main | Init / Mode / Upd / Pool / V4 | 10-Bot (`2000g`, In-Pool) | Worst Bot | Stage-0A `DfaRef` (`400g`) | `baked_W` (`400g`) | `OOD9` (`900g`, Held-Out) | `3-HO V4` Mean (Min) | Auto-Polish? | Strict 5-Gate Eligible |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`r15_s1_gen`** | `r14_s1_gen` / `m27` / `1200u` / 25-map (`8×` Off) / `v4=0.10` | **97.90%** (`1958-0-42`) | `TFW 89.5%` | **100.00%** (`400-0-0`) | **100.00%** | **91.50%** (`823-1-76`) `[89.7, 93.3]` | **99.33%** (`99.25%`) | No | **PASS** |
| `r15_s2_jugg` *(pre)* | `r14_s2_jugg` / `m28` / `1200u` / 17-map (`16×` Off) / `v4=0.06` | `99.45%` | `GM 97.5%` | `99.75%` | `100.00%` | `78.89%` *(FAIL)* | `94.92%` (`91.0%`) | Triggered | *Polish* |
| **`r15_s2_jugg`** *(final)* | `+150u mode=27` polish (`21-map, v4=0.10, lr 8e-5->1e-5`) | **99.75%** (`1995-0-5`) | `PF 99.0%` | **100.00%** (`400-0-0`) | **100.00%** | `79.39%` (`714-1-185`) `[76.7, 82.0]` *(FAIL `-0.61pp`)* | **91.54%** (`86.50%`) | **Yes** | **FAIL (`OOD9`)** |
| `r15_s3_tempo` *(pre)* | `exp_r14_self` / `m28` / `1200u` / 17-map (`16×` Off) / `v4=0.06` | `97.80%` | `Greedy 94.0%` | `100.00%` | `100.00%` | `79.28%` *(FAIL)* | `93.58%` (`89.0%`) | Triggered | *Polish* |
| **`r15_s3_tempo`** *(final)* | `+150u mode=27` polish (`21-map, v4=0.10, lr 8e-5->1e-5`) | **99.28%** (`1985-1-14`) | `Greedy 97.0%` | **99.75%** (`399-0-1`) | **100.00%** | **86.11%** (`775-0-125`) `[83.8, 88.3]` | **95.92%** (`93.75%`) | **Yes** | **PASS** |
| `r15_s4_early` *(pre)* | `r14_s4_early` / `m27` / `1100u` / 17-map (`16×` Off) / `v4=0.08` | `97.60%` | `CBM 93.5%` | `99.63%` | `100.00%` | `79.67%` *(FAIL)* | `84.04%` (`69.25%`) | Triggered | *Polish* |
| **`r15_s4_early`** *(final)* | `+150u mode=27` polish (`21-map, v4=0.10, lr 8e-5->1e-5`) | **97.08%** (`1941-1-58`) | `Greedy 89.2%` | **99.50%** (`398-0-2`) | **100.00%** | `78.67%` (`708-0-192`) `[76.0, 81.3]` *(FAIL `-1.33pp`; Stage-4 `80.33%`)* | **91.37%** (`79.62%`) | **Yes** | **FAIL (`OOD9`)** |

- The Unification Auto-Polish Valve rescued `r15_s3_tempo` dramatically (`OOD9`: `79.28%` -> **`86.11%`**, `3-HO V4`: `93.58%` -> **`95.92%`**, `10-Bot`: `97.80%` -> **`99.28%`**) and lifted `r15_s4_early`'s `3-HO V4` from `84.04%` -> **`91.37%`** (min `69.25%` -> `79.62%`).
- Every Gen-6 main preserved its `pre_polish.pt` checkpoint when polished. Notice that BOTH `r15_s2_jugg` (`79.39%` `[76.67, 82.00]`) and `r15_s4_early` (`78.67%` `[76.00, 81.33]`, and **`80.33%`** on Stage-4 seed `154001`) sat statistically inside the `80.0%` CI on `OOD9`, yet the strict point-estimate gate excluded both from Offside `deploy_minimax`.

### 3.2 Blind-Spot Closure Forensics (`20g` Mirrored Offside)

| Matchup | W-D-L | Score [95% Wilson CI] | Seat Split (P0 / P1) | Avg Death R | Killing Threat Profile & Loser State | Blind Spot Closed? |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **`r15_s1_gen` vs `exp_r14_cross`** | `19-0-1` | **95.0%** `[76.4%, 99.1%]` | `9-0-1` / `10-0-0` | `R11.75` (`204.3s`) | `14` Sent:Lead, `1` Boosted Lead, `1` White; loser `ZERO_LEAD_POP=20/20 (100%)` | **YES (`+91.8 pp` vs R14)** |
| **`r15_s1_gen` vs `r14_s4_early`** | `20-0-0` | **100.0%** `[83.9%, 100.0%]` | `10-0-0` / `10-0-0` | `R12.55` (`217.7s`) | `10` Sent:Lead, `4` Boosted Pink, `3` Boosted Lead; loser `ZERO_LEAD_POP=20/20 (100%)` | **YES (`+90.3 pp` vs R14)** |
| **`r15_s2_jugg` vs `r12_s1`** | `3-0-17` | **15.0%** `[5.2%, 36.0%]` | `0-0-10` / `3-0-7` | `R18.00` (`327.2s`) | `r12_s1` killed `r15_s2_jugg` R11–R19 via Leads/Zebras/Rainbows; `r15_s2_jugg` died with `ZERO_LEAD_POP=17/17 (100%)` | **NO (still open)** |

---

## 4. Stage 2 & Stage 3 — 16×16 Neural H2H, Basin-Floored LP, Stage-3 Exploiters & `deploy_minimax` Trajectory

### 4.1 Mirror-Balance Seat Skew Audit (All `84` New `400g` Mirrored Offside Pairs)

- **Stage 0 (`9` diag pairs):** `mean_signed = +1.00pp`, `mean_abs = 2.78pp`, `max_abs = 9.00pp` (`r14_s3_tempo` vs `exp_r14_end_diag`).
- **Stage 2 (`46` Post-Main pairs):** `mean_signed = +0.09pp`, `mean_abs = 2.14pp`, `max_abs = 11.50pp` (`r13_s1_gen` vs `r15_s4_early`).
- **Stage 3 (`29` End exploiter pairs):** `mean_signed = +0.38pp`, `mean_abs = 2.74pp`, `max_abs = 11.00pp` (`r13_s1_gen` vs `exp_r15_self`).
- **All `84` new pairs pooled:** `mean_signed = +0.29pp`, `mean_abs = 2.41pp`, confirming clean mirror balance.

### 4.2 Exact LP vs. Basin-Floored vs. Counterfactual `deploy_minimax` Progression

| Milestone | Eligible / Pool | Worst-Case Attacker WR | `eff_support` | Active Defender Support (`p*`) | Tight Dual Attackers (`q*`) |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **R14 End (Baseline)** | 10 / 16 | `63.56%` | `2.874` | `r14_s2_jugg 45.0%`, `r14_s4_early 35.5%`, `r13_s1_gen 10.3%`, `r11_g2_s2 9.1%` | `exp_r14_self 35.7%`, `r14_s4_early 33.1%`, `r14_s3_tempo 20.8%`, `r12_s1 10.5%` |
| **R15 Pre-Main (`K=10` w/ `exp_r14_end_diag`)** | 7 / 10 | `70.27%` | `2.65` | — | `exp_r14_self 29.8%`, `r14_s4_early 28.6%`, `exp_r14_end_diag 20.9%`, `r14_s3_tempo 18.2%`, `exp_r14_cross 2.6%` |
| **R15 Post-Main (Exact LP, strict 5-gate)** | 9 / 14 | **55.51%** | `2.000` | **`r15_s1_gen 50.68%`**, **`r15_s3_tempo 49.32%`** | `r15_s3_tempo 85.3%`, `r15_s4_early 14.7%` |
| **R15 Post-Main (Basin-Floored, ACTIVE for Stage 3)** | 9 / 14 | **57.51%** *(+2.000pp cap, `eff_eps=3.80%`)* | `2.310` | `r15_s3_tempo 50.17%`, `r15_s1_gen 42.22%`, `r14_s2_jugg 3.80%`, `r14_s4_early 3.80%` | `r15_s3_tempo` & `r15_s4_early` tied at `57.51%` |
| **R15 End (Exact LP, strict 5-gate — OFFICIAL)** | 9 / 16 | **77.26%** *(misses `<=58%` target)* | `2.290` | `r14_s2_jugg 59.14%`, `r14_s3_tempo 24.64%`, `r15_s3_tempo 16.22%` | `exp_r15_self 45.9%`, `r15_s3_tempo 42.3%`, `exp_r15_cross 11.8%` |
| **R15 End (Basin-Floored Check)** | 9 / 16 | `79.26%` *(+2.000pp cap, `eff_eps=7.07%`)* | `2.776` | `r14_s2_jugg 53.82%`, `r14_s3_tempo 22.82%`, `r15_s3_tempo 9.21%`, `r15_s1_gen 7.07%`, `r14_s4_early 7.07%` | `exp_r15_self`, `exp_r15_cross`, `r15_s3_tempo` tied at `79.26%` |
| *Counterfactual Post-Main (all 4 Gen-6 mains eligible)* | *11 / 14* | ***50.00%*** *(exact 50-50)* | *2.511* | *`r15_s1_gen 50.68%`, `r15_s3_tempo 34.63%`, `r15_s4_early 14.70%`* | — |
| *Counterfactual End (all 4 Gen-6 mains eligible)* | *11 / 16* | ***67.09%*** *(`-10.17 pp` vs official)* | *2.466* | *`r14_s2_jugg 58.90%`, `r15_s4_early 16.75%`, `r15_s2_jugg 14.21%`, `r14_s3_tempo 10.13%`* | *`exp_r15_cross 58.7%`, `r12_s1 24.2%`, `exp_r15_self 15.9%`, `exp_r14_end_diag 1.2%`* |

- Against R15 Post-Main (Basin-Floored), EVERY prior R14 attacker collapsed completely: `exp_r14_end_diag` **`14.40%`** (`7.23%` vs exact LP), `exp_r14_self` **`9.90%`** (`5.67%`), `exp_r14_cross` **`6.82%`** (`2.12%`), `r14_s4_early` **`5.40%`** (`0.37%`).

### 4.3 Stage-3 Dual-Basin Fresh `85.2M` Strict `--mode 0` Offside Exploiters

| Exploiter | Init From (Basin) | Hygiene (`skip_warmup=15`) | vs Active Basin-Floored Post-Main [Paired 95% CI] | vs Exact LP Post-Main [Paired 95% CI] | vs `r15_s1_gen` | vs `r15_s2_jugg` | vs `r15_s3_tempo` | vs `r15_s4_early` | Stage-0A `DfaRef` Offside |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`exp_r15_self`** | `r15_s3_tempo` (`tempo`) | `healthy=True`, `u100=74.0%`, `upd90=50`, `peak=99.8%@U470`, `final=75.9%`, `AvgR=13.6` | **97.27%** `[96.32%, 98.12%]` | `97.95%` `[96.96%, 98.83%]` | `99.25%` (`397-0-3`) | `90.88%` (`355-17-28`) | `96.62%` (`385-3-12`) | **4.75%** (`19-0-381`, skew `-1.5pp`) | `66.13%` (`263-3-134`) |
| **`exp_r15_cross`** | `r15_s1_gen` (`gen`) | `healthy=True`, `u100=91.4%`, `upd90=30`, `peak=100.0%@U520`, `final=99.4%`, `AvgR=18.0` | **98.22%** `[97.76%, 98.60%]` | `99.62%` `[99.12%, 100.0%]` | `99.50%` (`398-0-2`) | **55.00%** (`220-0-180`, skew `-6.0pp`) | `99.75%` (`399-0-1`) | `75.38%` (`300-3-97`) | `72.50%` (`290-0-110`) |

- **Exploiter H2H:** `exp_r15_cross` defeated `exp_r15_self` **`67.75%`** (`271-0-129`, `seat_skew_pp = -4.50pp`).
- **Diagnostic Takeaway:** `exp_r15_self` is an aggressive R13–R14 tempo-rush exploiter (`AvgR=13.6`) that got **annihilated `4.75%`** by `r15_s4_early` (`381-0-19`) and held to `55.25%` by `r14_s3_tempo`; `exp_r15_cross` is a late-midgame R18 MOAB exploiter (`AvgR=18.0`) that was held to **`55.00%`** by `r15_s2_jugg` and `62.25%` by `r14_s2_jugg`.

### 4.4 Selected Gen-6 Offside H2H Matrix (`400g` Mirrored, Row WR%)

| Row \ Col | `r14_s1_gen` | `r14_s2_jugg` | `r14_s3_tempo` | `r14_s4_early` | `r12_s1` | `exp_r14_self` | `exp_r14_cross` | `exp_r14_end_diag` | `r15_s1_gen` | `r15_s2_jugg` | `r15_s3_tempo` | `r15_s4_early` | `exp_r15_self` | `exp_r15_cross` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`r15_s1_gen`** | 79.1% | 51.4% | 81.2% | **99.8%** | 43.5% | 91.2% | **98.5%** | **94.2%** | — | 54.9% | 39.1% | 75.6% | 0.8% | 0.5% |
| **`r15_s2_jugg`** | 94.5% | 80.0% | 97.8% | 97.5% | *16.0%* | 99.5% | 98.4% | **95.9%** | 45.1% | — | 33.4% | 0.0% | 9.1% | **45.0%** |
| **`r15_s3_tempo`** | 80.4% | 77.2% | 95.2% | 99.5% | **96.8%** | 97.5% | 97.2% | **91.2%** | 60.9% | 66.6% | — | 12.5% | 3.4% | 0.2% |
| **`r15_s4_early`** | 42.0% | 12.2% | 96.0% | 75.0% | *10.0%* | 98.2% | 69.6% | 75.2% | 24.4% | 100.0% | 87.5% | — | **95.2%** | 24.6% |

Notice the crisp 3-way Gen-6 rock-paper-scissors cycle: `r15_s1_gen` beats `r15_s4_early` (`75.6%`), `r15_s3_tempo` beats `r15_s1_gen` (`60.9%`), `r15_s4_early` beats `r15_s3_tempo` (`87.5%`) and `r15_s2_jugg` (`100.0%`) AND crushes `exp_r15_self` (`95.2%`), while `r15_s2_jugg` is the best Gen-6 counter to `exp_r15_cross` (`45.0%`).

---

## 5. Stage 4 — Full 6-Dimension + Zero-Leakage `OOD25` + Exact Mirror-Balanced Forks + True Game-Sampled Ensemble Audit

All 10 subjects were evaluated under the identical Stage-0A `DfaRef` + exact mirror-balanced fork (`100` `base+twin` pairs = `200` snaps, `400g` mirrored) + zero-leakage `OOD25` harness (`scripts/eval_r14_multimap_suite.py --suites all,ood_ext`, `seed=154001`, `--sim2real`). **In-Pool** and **Strictly Held-Out** splits are strictly separated below.

### 5.1 Strictly Held-Out Zero-Leakage Multi-Map Generalization (`OOD25`, `seat=P0`, `2,500g` per subject)

| Subject | `OOD25` (`2500g`, W-D-L, Boot 95% CI) | `OOD9` (`900g`) | `OOD8` (`800g`) | `OOD7` (`700g`) | `OOD_EXT15` (`1500g`) | `battle_river` (`100g`) | `bloon_circles` (`100g`) | `battle_park` GM+PF (`100g`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`r15_s1_gen`** *(25-map, `D_map=48`)* | **95.40%** (`2385-0-115`) `[94.56, 96.20]` | `90.67%` (`816-0-84`) | **98.25%** (`786-0-14`) | **98.71%** (`691-0-9`) | **98.87%** (`1483-0-17`) | **95.00%** (`95-0-5`) | `30.00%` (`30-0-70`) | **86.00%** (`86-0-14`) |
| `r14_s1_gen` *(paired re-baseline)* | `95.10%` (`2376-3-121`) `[94.26, 95.96]` | **92.22%** (`829-2-69`) | `97.25%` (`777-2-21`) | `98.57%` (`689-2-9`) | `97.97%` (`1469-1-30`) | `88.00%` (`88-0-12`) | **52.00%** (`52-0-48`) | `78.00%` (`78-0-22`) |
| *Delta (`r15_s1_gen` − `r14_s1_gen`)* | **`+0.30 pp`** | `-1.55 pp` | **`+1.00 pp`** | **`+0.14 pp`** | **`+0.90 pp`** | **`+7.00 pp`** | **`-22.00 pp`** | **`+8.00 pp`** |
| **`r15_s3_tempo`** *(17-map + polish)* | **91.80%** (`2294-2-204`) `[90.72, 92.82]` | `85.94%` (`773-1-126`) | `93.81%` (`750-1-49`) | `94.36%` (`660-1-39`) | `96.43%` (`1446-1-53`) | `90.00%` (`90-0-10`) | `23.00%` (`23-0-77`) | `75.00%` (`75-0-25`) |
| **`r15_s2_jugg`** *(17-map + polish)* | `86.30%` (`2157-1-342`) `[84.90, 87.62]` | `79.61%` (`716-1-183`) | `88.31%` (`706-1-93`) | `91.93%` (`643-1-56`) | `91.67%` (`1375-0-125`) | `63.00%` (`63-0-37`) | `10.00%` (`10-0-90`) | `66.00%` (`66-0-34`) |
| **`r15_s4_early`** *(17-map + polish)* | `78.74%` (`1968-1-531`) `[77.08, 80.28]` | `80.33%` (`723-0-177`) | `90.25%` (`722-0-78`) | `92.71%` (`649-0-51`) | `79.30%` (`1189-1-310`) | `73.00%` (`73-0-27`) | `1.00%` (`1-0-99`) | `56.00%` (`56-0-44`) |
| `exp_r15_cross` *(Offside `--mode 0`)* | `84.38%` (`2109-1-390`) `[83.02, 85.78]` | `79.44%` (`715-0-185`) | `89.25%` (`714-0-86`) | `96.57%` (`676-0-24`) | `89.90%` (`1348-1-151`) | `38.00%` (`38-0-62`) | `1.00%` (`1-0-99`) | `46.00%` (`46-0-54`) |
| `exp_r15_self` *(Offside `--mode 0`)* | `77.94%` (`1947-3-550`) `[76.36, 79.52]` | `74.67%` (`672-0-228`) | `83.75%` (`670-0-130`) | `89.00%` (`623-0-77`) | `81.97%` (`1228-3-269`) | `47.00%` (`47-0-53`) | `2.00%` (`2-0-98`) | `47.00%` (`47-0-53`) |
| `exp_r14_end_diag` *(Stage-0 diag)* | `44.70%` (`1117-1-1382`) `[42.68, 46.64]` | `44.11%` (`397-0-503`) | `49.50%` (`396-0-404`) | `56.43%` (`395-0-305`) | `47.33%` (`710-0-790`) | `1.00%` (`1-0-99`) | `1.00%` (`1-0-99`) | `10.50%` (`10-1-89`) |
| **`Post-Main deploy_minimax`** *(true sampled)* | **91.56%** (`2288-2-210`) `[90.48, 92.62]` | **86.61%** (`779-1-120`) | **94.81%** (`758-1-41`) | **95.50%** (`668-1-31`) | **95.57%** (`1433-1-66`) | **90.00%** (`90-0-10`) | `21.00%` (`21-0-79`) | `76.00%` (`76-0-24`) |
| **`End deploy_minimax`** *(true sampled)* | `80.04%` (`1998-6-496`) `[78.46, 81.60]` | `75.33%` (`677-2-221`) | `83.75%` (`669-2-129`) | `87.71%` (`613-2-85`) | `84.07%` (`1259-4-237`) | `56.00%` (`56-0-44`) | `8.00%` (`8-0-92`) | `62.00%` (`62-0-38`) |

*`r15_s1_gen` per-map outliers across all 25 strictly unseen maps:* only **3/25** maps scored `< 95%` (`bloon_circles` `30.0%` [GM `10%` / PF `50%`], `battle_park` `86.0%`, `yin_yang` `94.0%`). **22/25** unseen maps scored `>= 95.0%` and **13/25** hit `100.0%` (improving from `20/25` and `9/25` on paired `r14_s1_gen`).

### 5.2 Stage-0A `DfaReferenceBot` (R20–R26 Farm/GZ/BFB Fix — 4-Map: In-Pool vs. Strictly Held-Out `battle_park`, `seat=P0`)

| Subject | `offside` (`400g`, **In-Pool**) | `concrete_alley` (`100g`, **In-Pool**) | `water_hazard` (`100g`, **In-Pool**) | `battle_park` (`100g`, **STRICTLY HELD-OUT**) |
| :--- | :--- | :--- | :--- | :--- |
| **`r15_s1_gen`** | **99.75%** (`399-0-1`) `[98.6, 100.0]` \| AvgR `14.23`, R18+ `3.8%`, R20+ `0.5%`, Farm `0.0%`, Max20+ `0.00` | **98.00%** (`98-0-2`) `[93.0, 99.5]` \| AvgR `19.12`, R18+ `92.0%`, R20+ `40.0%`, R25+ `1.0%`, Farm `0.0%` | **100.00%** (`100-0-0`) `[96.3, 100.0]` \| AvgR `18.11`, R18+ `77.0%`, R20+ `3.0%`, Farm `1.0%` | **97.00%** (`97-0-3`) `[91.6, 99.0]` \| AvgR `27.84`, R18+ `91.0%`, **R20+ `89.0%`**, **R25+ `80.0%`**, Farm `2.0%`, Max20+ `0.00` |
| `r14_s1_gen` *(re-baseline)* | `97.75%` (`391-0-9`) `[95.8, 98.8]` \| AvgR `14.17`, R18+ `4.5%`, Farm `0.2%` | `98.00%` (`98-0-2`) `[93.0, 99.5]` \| AvgR `17.98`, R18+ `75.0%`, R20+ `20.0%`, Farm `1.0%` | `90.00%` (`90-0-10`) `[82.6, 94.5]` \| AvgR `18.57`, R18+ `90.0%`, R20+ `2.0%`, Farm `4.0%` | **97.00%** (`97-0-3`) `[91.6, 99.0]` \| AvgR `31.34`, R18+ `100.0%`, R20+ `99.0%`, R25+ `97.0%`, Farm `3.0%`, Max20+ `0.02` |
| `r15_s2_jugg` | **100.00%** (`400-0-0`) `[99.1, 100.0]` \| AvgR `13.01`, R18+ `0.0%`, Farm `0.5%` | `94.00%` (`94-0-6`) `[87.5, 97.2]` \| AvgR `13.07`, Farm `0.0%` | `99.00%` (`99-0-1`) `[94.6, 99.8]` \| AvgR `13.01`, Farm `0.0%` | **81.00%** (`81-0-19`) `[72.2, 87.5]` \| AvgR `13.19`, R18+ `0.0%`, Farm `3.0%`, Max20+ `0.00` |
| `r15_s3_tempo` | **99.75%** (`399-0-1`) `[98.6, 100.0]` \| AvgR `13.98`, R18+ `0.0%`, Farm `2.5%` | **98.00%** (`98-0-2`) `[93.0, 99.5]` \| AvgR `13.16`, Farm `0.0%` | **99.00%** (`99-0-1`) `[94.6, 99.8]` \| AvgR `13.99`, Farm `0.0%` | `45.00%` (`45-0-55`) `[35.6, 54.8]` \| AvgR `14.09`, R18+ `0.0%`, Farm `1.0%`, Max20+ `0.00` |
| `r15_s4_early` | **99.75%** (`399-0-1`) `[98.6, 100.0]` \| AvgR `14.13`, R18+ `0.2%`, Farm `0.0%` | `61.00%` (`61-0-39`) `[51.2, 70.0]` \| AvgR `14.02`, Farm `0.0%` | `96.00%` (`96-0-4`) `[90.2, 98.4]` \| AvgR `14.00`, Farm `1.0%` | `64.00%` (`64-0-36`) `[54.2, 72.7]` \| AvgR `14.33`, R18+ `1.0%`, Farm `0.0%`, Max20+ `0.00` |
| `exp_r15_self` | `62.50%` (`250-0-150`) \| AvgR `14.58`, R18+ `8.0%`, Farm `3.2%` | `31.00%` (`31-0-69`) \| AvgR `14.11` | `44.00%` (`44-0-56`) \| AvgR `14.12` | `10.00%` (`10-0-90`) `[5.5, 17.4]` \| AvgR `14.90`, R18+ `6.0%`, Farm `4.0%` |
| `exp_r15_cross` | `70.50%` (`282-0-118`) \| AvgR `15.96`, R18+ `40.5%`, R20+ `4.0%`, Farm `2.8%` | `49.00%` (`49-0-51`) \| AvgR `19.46`, R20+ `64.0%`, Farm `13.0%` | `61.00%` (`61-0-39`) \| AvgR `18.26`, R20+ `24.0%` | `49.00%` (`49-0-51`) `[39.4, 58.7]` \| AvgR `22.29`, R20+ `84.0%`, R25+ `41.0%`, Farm `24.0%`, Max20+ `0.01` |
| `exp_r14_end_diag` | `73.50%` (`294-0-106`) \| AvgR `16.75`, R18+ `56.5%`, Farm `3.5%` | `11.00%` (`11-0-89`) \| AvgR `14.74` | `4.00%` (`4-0-96`) \| AvgR `15.42` | `11.00%` (`11-0-89`) `[6.3, 18.6]` \| AvgR `15.20`, R20+ `8.0%`, Farm `2.0%` |
| **`Post-Main deploy_minimax`** | **100.00%** (`400-0-0`) `[99.1, 100.0]` \| AvgR `14.09`, R18+ `1.8%`, Farm `1.5%` | `93.00%` (`93-0-7`) `[86.3, 96.6]` \| AvgR `16.39`, R20+ `25.0%` | `91.00%` (`91-0-9`) `[83.8, 95.2]` \| AvgR `15.76`, R18+ `33.0%` | **76.00%** (`76-0-24`) `[66.8, 83.3]` \| AvgR `20.76`, R20+ `42.0%`, R25+ `39.0%`, Farm `2.0%` |
| **`End deploy_minimax`** | **99.50%** (`398-0-2`) `[98.2, 99.9]` \| AvgR `13.51`, R18+ `1.0%`, Farm `5.5%` | `84.00%` (`84-0-16`) `[75.6, 89.9]` \| AvgR `13.27`, Farm `7.0%` | `75.00%` (`75-0-25`) `[65.7, 82.5]` \| AvgR `13.89`, Farm `24.0%` | `50.00%` (`50-0-50`) `[40.4, 59.6]` \| AvgR `14.02`, R20+ `2.0%`, Farm `32.0%`, Max20+ `0.00` |

### 5.3 Offside 10-Bot Gauntlet (In-Pool), Strictly Held-Out 3-HO V4 + `baked_W`, and Exact Mirror-Balanced Held-Out R16–R28 Forks

| Subject | Offside 10-Bot Gauntlet (`2000g`, **In-Pool**, seat=P0) | Strictly Held-Out 3-HO V4 (`400g` mirr. each) | `baked_W` (`400g` mirr.) | Mirror-Balanced R16–R28 Forks vs `c3_t256_fork25` (`400g` mirr.) | Mirror-Balanced R16–R28 Forks vs `v5_randlock_anchor` (`400g` mirr.) |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **`r15_s1_gen`** | `97.65%` (`1953-0-47`) `[96.89, 98.23]`, Worst `TFW 83.0%`, AvgR `15.39`, R18+ `42.0%`, Farm `0.2%`, Max20+ `0.00` | **Mean 98.17%** (`\|skew\| 1.00pp`): `c3_t128` `97.50%` `[96.0, 99.0]` (`+2.0pp`), `e2_cross` `97.25%` `[95.5, 98.8]` (`+0.5pp`), `s1_st2` **99.75%** `[99.3, 100.0]` (`+0.5pp`) | **100.00%** (`400-0-0`, `0.0pp`) | **90.75%** (`363-0-37`) `[87.8, 93.5]`, skew **`-0.5pp`**, AvgR `26.50`, R25+ `62.0%`, **SMFC/g `8.32`**, **GZ/g `0.15`** | **68.00%** (`272-0-128`) `[63.8, 72.0]`, skew `-6.0pp`, AvgR `29.77`, R25+ `67.2%`, **SMFC/g `19.02`**, **GZ/g `0.12`** |
| `r14_s1_gen` *(re-baseline)* | **99.75%** (`1995-0-5`) `[99.42, 99.89]`, Worst `NIV 99.0%`, AvgR `14.35`, R18+ `31.2%`, Farm `0.7%`, Max20+ `0.00` | Mean `91.08%` (`\|skew\| 3.17pp`): `c3_t128` `94.25%` (`-2.5pp`), `e2_cross` `99.25%` (`+0.5pp`), `s1_st2` `79.75%` (`+6.5pp`) | **100.00%** (`400-0-0`, `0.0pp`) | `90.25%` (`361-0-39`) `[87.0, 93.3]`, skew **`-0.5pp`**, AvgR `26.02`, R25+ `59.8%`, SMFC/g `7.54`, GZ/g `0.21` | `62.88%` (`251-1-148`) `[58.1, 67.4]`, skew **`+0.8pp`**, AvgR `29.75`, R25+ `70.2%`, SMFC/g `16.69`, GZ/g `0.18` |
| **`r15_s2_jugg`** | **99.50%** (`1990-0-10`) `[99.08, 99.73]`, Worst `Greedy 98.5%`, AvgR `14.50`, R18+ `27.4%`, Farm `0.0%`, Max20+ `0.00` | Mean `90.96%` (`\|skew\| 4.92pp`): `c3_t128` `82.12%` (`+10.3pp`), `e2_cross` `93.75%` (`-3.5pp`), `s1_st2` `97.00%` (`+1.0pp`) | **100.00%** (`400-0-0`, `0.0pp`) | `74.38%` (`297-1-102`) `[70.0, 78.5]`, skew `-4.3pp`, AvgR `23.53`, R25+ `46.5%`, SMFC/g `2.69`, GZ/g `0.02` | `44.62%` (`178-1-221`) `[39.6, 49.6]`, skew **`+0.8pp`**, AvgR `24.77`, R25+ `57.0%`, SMFC/g `4.13`, GZ/g `0.03` |
| **`r15_s3_tempo`** | **99.45%** (`1989-0-11`) `[99.02, 99.69]`, Worst `Greedy 98.0%`, AvgR `15.30`, R18+ `39.1%`, Farm `0.5%`, Max20+ `0.00` | **Mean 95.87%** (`\|skew\| 0.75pp`): `c3_t128` `93.62%` (`-0.3pp`), `e2_cross` `99.25%` (`-0.5pp`), `s1_st2` `94.75%` (`-1.5pp`) | **100.00%** (`400-0-0`, `0.0pp`) | **89.50%** (`358-0-42`) `[86.3, 92.5]`, skew `+2.0pp`, AvgR `26.85`, R25+ `64.0%`, **SMFC/g `8.36`**, GZ/g `0.03` | **58.75%** (`235-0-165`) `[53.8, 63.5]`, skew **`+0.5pp`**, AvgR `29.74`, R25+ `70.2%`, **SMFC/g `16.59`**, GZ/g `0.03` |
| **`r15_s4_early`** | `96.80%` (`1935-2-63`) `[95.93, 97.49]`, Worst `Greedy 88.0%`, AvgR `11.83`, R18+ `0.0%`, Farm `11.2%`, Max20+ `0.00` | **Mean 91.04%** (`\|skew\| 1.25pp`): `c3_t128` `93.88%` (`+2.3pp`), `e2_cross` `99.00%` (`0.0pp`), `s1_st2` `80.25%` (`-1.5pp`) | **100.00%** (`400-0-0`, `0.0pp`) | `61.75%` (`247-0-153`) `[57.0, 66.3]`, skew `+5.5pp`, AvgR `22.83`, R25+ `43.0%`, SMFC/g `1.34`, GZ/g `0.05` | `39.25%` (`157-0-243`) `[34.0, 44.3]`, skew `-3.5pp`, AvgR `23.09`, R25+ `45.5%`, SMFC/g `1.49`, GZ/g `0.02` |
| `exp_r15_self` | `93.35%` (`1867-0-133`), Worst `TFW 77.5%`, AvgR `15.94`, Farm `2.8%` | Mean `96.34%` (`\|skew\| 1.50pp`): `92.88%`, `98.75%`, `97.38%` | **100.00%** (`400-0-0`) | `83.50%` (`334-0-66`) `[79.8, 87.0]`, skew `-3.0pp`, AvgR `26.26`, R25+ `59.2%`, SMFC/g `6.70`, GZ/g `0.08` | `52.50%` (`210-0-190`) `[47.5, 57.5]`, skew `-5.0pp`, AvgR `28.64`, R25+ `69.2%`, SMFC/g `11.51`, GZ/g `0.07` |
| `exp_r15_cross` | `97.20%` (`1944-0-56`), Worst `Greedy 87.0%`, AvgR `15.96`, Farm `5.9%` | Mean `95.21%` (`\|skew\| 0.92pp`): `95.88%`, `95.50%`, `94.25%` | `99.25%` (`397-0-3`) | `34.00%` (`136-0-264`) `[29.3, 39.0]`, skew `+4.0pp`, AvgR `24.12`, R25+ `53.0%`, SMFC/g `5.34`, GZ/g `0.11` | `24.25%` (`97-0-303`) `[19.8, 29.0]`, skew `-1.5pp`, AvgR `24.18`, R25+ `55.5%`, SMFC/g `5.01`, GZ/g `0.06` |
| `exp_r14_end_diag` | `76.78%` (`1534-3-463`), Worst `PF 45.5%`, AvgR `16.87`, Farm `0.9%` | Mean `73.92%` (`\|skew\| 5.50pp`): `87.50%`, `77.75%`, `56.50%` | `99.25%` (`397-0-3`) | `76.50%` (`306-0-94`) `[72.5, 80.8]`, skew `-3.0pp`, AvgR `25.64`, R25+ `57.2%`, SMFC/g `5.77`, GZ/g `0.14` | `36.00%` (`143-2-255`) `[31.0, 40.8]`, skew `-4.5pp`, AvgR `27.95`, R25+ `69.2%`, SMFC/g `10.75`, GZ/g `0.13` |
| **`Post-Main deploy_minimax`** *(true sampled)* | **98.30%** (`1966-0-34`) `[97.63, 98.78]`, Worst `TFW 89.5%`, AvgR `15.19`, R18+ `38.7%`, Farm `0.6%`, Max20+ `0.00` | **Mean 93.79%** (`\|skew\| 0.58pp`): `c3_t128` `92.88%` (`-0.8pp`), `e2_cross` `95.50%` (`0.0pp`), `s1_st2` `93.00%` (`-1.0pp`) | **100.00%** (`400-0-0`, `0.0pp`) | **87.25%** (`349-0-51`) `[83.8, 90.5]`, skew `+2.5pp`, AvgR `26.35`, R25+ `59.0%`, SMFC/g `7.87`, GZ/g `0.07` | **54.50%** (`217-2-181`) `[49.8, 59.3]`, skew `+3.5pp`, AvgR `29.77`, R25+ `69.0%`, **SMFC/g `18.18`**, GZ/g `0.05` |
| **`End deploy_minimax`** *(true sampled)* | **98.62%** (`1972-1-27`) `[98.01, 99.05]`, Worst `Greedy 94.0%`, AvgR `15.09`, R18+ `36.1%`, Farm `2.0%`, Max20+ `0.00` | **Mean 84.38%** (`\|skew\| 1.42pp`): `c3_t128` `78.25%` (`-2.5pp`), `e2_cross` `87.88%` (`+1.8pp`), `s1_st2` `87.00%` (`0.0pp`) | `99.75%` (`399-0-1`, `-0.5pp`) | **80.00%** (`320-0-80`) `[76.0, 83.8]`, skew `+8.0pp`, AvgR `24.97`, R25+ `56.2%`, SMFC/g `5.43`, GZ/g `0.06` | `46.62%` (`186-1-213`) `[41.6, 51.5]`, skew **`+1.3pp`**, AvgR `27.05`, R25+ `62.0%`, SMFC/g `10.03`, GZ/g `0.04` |

---

## 6. Production Deploy Bundles & Map-Aware Router Verification (`--verify-load-cpu`)

| Artifact | Schema | Active Members & Weights | CPU Load Verification |
| :--- | :--- | :--- | :--- |
| `logs/r15_gen6/deploy_bundle_post_main.json` | `v5_deploy_bundle_v1` | `r15_s3_tempo` `50.17%`, `r15_s1_gen` `42.22%`, `r14_s2_jugg` `3.80%`, `r14_s4_early` `3.80%` | **PASS** (`416.4 ms`, `4/4` members, `offside`) |
| `logs/r15_gen6/deploy_bundle_offside.json` | `v5_deploy_bundle_v1` | `r14_s2_jugg` `59.14%`, `r14_s3_tempo` `24.64%`, `r15_s3_tempo` `16.22%` | **PASS** (`339.0 ms`, `3/3` members, `1.1–2.2 ms`/tick, `offside`) |
| `logs/r15_gen6/deploy_bundle_multimap.json` | `v5_deploy_bundle_v1` | `r15_s1_gen` `100.00%` | **PASS** (`150.5 ms`, `1/1` member, `1.9 ms`/tick, `battle_park`) |
| **`logs/r15_gen6/deploy_router.json`** | **`v5_deploy_router_v1`** | `route=offside` -> `deploy_bundle_offside.json` (`3` models); `route=default` (65 maps) -> `r15_s1_gen` (`1` model) | **PASS** (`377.3 ms`, `4/4` unique `D_map=48` models, `1.2–2.3 ms`/tick) |

---

## 7. Brutally Honest Diagnostics & Concrete R16 Next Steps

### What Worked (Keep in R16)
1. **Universal V4 Sparring (`0.06–0.10`) + Broad Zero-Leakage `M=32` Pools:** Completely cured R14's V4 and OOD specialist collapse (`r15_s1_gen` `98.17%` 3-HO V4, `r15_s3_tempo` `95.87%`, `r15_s4_early` `+65.54 pp` to `91.04%`, `Post-Main` `91.56%` `OOD25` / `93.79%` 3-HO V4).
2. **Stage-0 Diagnostic Exploiter + Smart Admission Rule:** `exp_r14_end_diag` proved that R14's `63.56%` End ensemble was still `96.69%`-exploitable by a fresh attacker, and admitting it into the `K=10` seed pool allowed ALL 4 Gen-6 mains to crush it (`75.2%–95.9%`).
3. **Exact Mirror-Balanced Fork Sampling & `v5_deploy_router_v1`:** Eliminated the `+11pp` to `+15pp` fork seat bias and cleanly decoupled Offside minimax defense from 65-map multi-map deployment (`r15_s1_gen`).

### What Failed & Exact R16 Fixes (Prioritized)
1. **P0 — Decouple Offside-Router vs. Multi-Map-Router Vetting Gates (Reclaim `-10.17 pp` Immediately):**
   - Disqualifying `r15_s2_jugg` (`79.39%` OOD9) and `r15_s4_early` (`78.67%` vetting / `80.33%` Stage-4 OOD9) on a single-seed `OOD9 >= 80.0%` point estimate cost `-10.17 pp` on End `deploy_minimax` (`77.26%` vs `67.09%`) AND prevented `r15_s4_early` (which beat `exp_r15_self` `95.25%`!) and `r15_s2_jugg` (which held `exp_r15_cross` to `55.00%`) from defending Post-Main.
   - **R16 Fix:** Because `deploy_router.json` routes non-Offside maps to `r15_s1_gen`/`r16_s1_gen`, gate **Offside ensemble eligibility** on Offside 10-Bot (`>=95%`), Offside Stage-0A `DfaRef` (`>=75%`), `baked_W` (`>=99%`), `3-HO V4 >= 75%`, and **`OOD9 >= 70.0%` (or `OOD8 >= 80.0%`)**, while gating **Multi-Map default route eligibility** strictly on `OOD25 >= 93.0%` and `battle_park` `DfaRef >= 90.0%`.
2. **P1 — Close the Fresh-Exploiter Gap (`97%+` -> `< 65%`) via 2-Round Mini-PSRO or Strong Basin-Floor (`>= 12%` per basin, `max_penalty_pp = 5.0`) + Mandatory `r12_s1` Anchor Floor:**
   - A single-pass Post-Main mixture with `92.4%` mass on two similar R12–R15 eco-dart policies (`r15_s1_gen + r15_s3_tempo`) and only `3.8%` each on `jugg`/`early` is still `97–98%` exploitable by a fresh `85.2M` `--mode 0` specialist.
   - **R16 Fix:**
     - Seed R16's `K=10` pool with `exp_r15_self` (`q*=45.9%`), `exp_r15_cross` (`q*=11.8%` / `58.7%` counterfactual), `r15_s3_tempo`, `r15_s1_gen`, `r15_s2_jugg`, `r15_s4_early`, `r14_s2_jugg`, `r14_s3_tempo`, `r12_s1` (with an explicit **`>= 5%` lead-pressure floor** in `train_meta_pre_main.json` so `r16_s2_jugg` finally closes `r12_s1`'s `16.0%` `ZERO_LEAD_POP` blind spot!), and `exp_r14_end_diag`.
     - Enforce `min_basin_weight = 0.12` across all 4 vetted Gen-7 basins (`max_penalty_pp = 5.0`) for Stage-3 adversarial stress testing so exploiters face genuine 4-basin diversity rather than `3.8%` tokens.
3. **P2 — Fix `bloon_circles` (`30%` -> `>= 75%`) Without Touching `OOD25`:**
   - Inspect why `r15_s1_gen` regressed from `52%` (`r14_s1_gen`) to `30%` on `bloon_circles` (`GM 10% / PF 50%`) while jumping `+7pp` on `battle_river` (`95%`) and `+8pp` on `battle_park` (`86%`). Run 20g forensics on `bloon_circles` vs `Grandmaster` and check whether `D_map=48` tower placement / `POOL_RESERVE` loop-path representation (`patch`, `circuit_board`, `pinball_wizard`) needs higher multiplicity in `r16_s1_gen`'s pool.
4. **P3 — Pure-RL Late-Game Farm Progression (`Max 2-0+`):**
   - `r15_s1_gen` still beats Stage-0A `battle_park` `DfaRef` `97.00%` (`AvgR=27.84`, `R25+=80.0%`) with `Max 2-0+ = 0.00` via pure eco-dart + SMFC/GZ micro. True organic Banana Farm emergence under Pure RL will require an opponent in the training league that survives R13–R18 eco-dart aggression AND punishes 0-farm eco at R22–R26 (e.g., training a dedicated R22+ farm-sparring opponent or increasing `mode=26` / `DfaRef` multi-map weight on long `POOL_RESERVE` maps).

---

## 8. Key Artifacts & Provenance Paths

- **Campaign Orchestrator:** `scripts/run_r15_gen6.py`
- **Seed Manifest & Payoff Cache:** `logs/r15_gen6/seed_manifest.json`, `logs/r15_gen6/payoff_cache.json`
- **Solved Equilibria & CPU-Verified Deploy Artifacts:**
  - `logs/r15_gen6/train_meta_pre_main.json`, `logs/r15_gen6/payoff_pre_main.json`
  - `logs/r15_gen6/payoff_post_main_deploy_minimax.json` & `logs/r15_gen6/deploy_bundle_post_main.json` *(CPU verified)*
  - `logs/r15_gen6/payoff_end_deploy_minimax.json` & `logs/r15_gen6/deploy_bundle_offside.json` *(CPU verified)*
  - `logs/r15_gen6/deploy_bundle_multimap.json` *(CPU verified, `r15_s1_gen`)*
  - `logs/r15_gen6/deploy_router.json` *(CPU verified, `v5_deploy_router_v1`)*
- **Stage Summaries & Forensics:**
  - `logs/r15_gen6/stage0_summary.json`, `logs/r15_gen6/stage1_mains_summary.json`, `logs/r15_gen6/stage2_summary.json`, `logs/r15_gen6/stage3_summary.json`, `logs/r15_gen6/stage4_summary.json`
  - `logs/r15_gen6/forensic_r15_s1_gen_vs_exp_r14_cross_20g.md`, `logs/r15_gen6/forensic_r15_s1_gen_vs_r14_s4_early_20g.md`, `logs/r15_gen6/forensic_r15_s2_jugg_vs_r12_s1_20g.md`
- **Stage 4 Audits (`OOD25` + 6-Dim + Exact Mirror-Balanced Forks):** `logs/r15_gen6/audit/audit_*.{json,md}`
- **Checkpoints:** `checkpoints_r15_gen6/{r15_s1_gen,r15_s2_jugg,r15_s3_tempo,r15_s4_early,exp_r14_end_diag,exp_r15_self,exp_r15_cross}/latest.pt` and `checkpoints_r15_gen6/end_league/`
