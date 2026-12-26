# R11 Phase 2 — Reverse-Curriculum Farm Ladder Report (Fail-Fast Stop @ U700)

- **Generated (UTC):** `2026-12-26`
- **Simulator:** `btdb-sim-v2026.5-parity` (`sim2real=True`, `T=1.0`, unlocked `R1->End`, `frame_skip=6`, `max_ticks=20000`)
- **Hardware:** Single RTX 5070 12GB
- **Artifacts & Raw Logs:**
  - Harvest Manifest: [harvest_manifest.json](file:///C:/Users/Chris/.t3/projects/btdneryx/data/fork_archives/r11_farm_ladder/harvest_manifest.json)
  - 4-Stage Schedule: [fork_stages_r11.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r11_farm/fork_stages_r11.json) & Fallback Schedule: [fork_stages_r11_fallback.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r11_farm/fork_stages_r11_fallback.json)
  - Primary Gate JSON: [u700_gate_s1.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r11_farm/u700_gate_s1.json)
  - Fallback Gate JSON: [u700_gate_s1_fb.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r11_farm/u700_gate_s1_fb.json)
  - Stop Diagnostics JSON (Forensics + OOD9 + H2H): [r11_phase2_stop_diagnostics.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r11_farm/r11_phase2_stop_diagnostics.json)

---

## Executive Verdict (Brutally Honest)

1. **U700 Hard Fail-Fast Gate: FAIL (Primary & Fallback).** Both `v5_macro_farm_s1` (`ckpt_u700`, M=24 multi-map) and Reviewer #1's 300-update Long-Map-Only Fallback `v5_macro_farm_s1_fb` (`ckpt_u700`, `concrete_alley`/`lily_pads`/`interchange`) **failed** the mandatory `Max 2-0+ >= 0.6/g` and `UpgFarmP1 >= 1.5/g` gates, achieving **`Max 2-0+ = 0.00–0.01/g`** and **`UpgFarmP1 = 0.08–0.40/g`**. Per protocol, **training was halted immediately before Stage 4 and Seed 2**, saving ~50 minutes of GPU time.
2. **`PlaceFarm` Dead-Neuron Barrier WAS Broken:** `P(PlaceFarm | legal, R1–4)` jumped from **`0.00%`** (`v5_psro_g4_s1`) to **`5.62%`** on Offside (`4.98%` on `concrete_alley`), lifting `Farm%` from **`1.5%` → `95.5%`** (`MaxF = 1.04`). However, placed Farms were **100% churned** (`farm_places = 3.36`, `farm_sells = 3.36`), upgraded to Path 2 (`0-1` Valuable Bananas) 3× more often than Path 1 (`1.48` vs `0.52`), and upgraded from `1-0 → 2-0` on only **1 of 109 legal `$1,200+` opportunities (`0.9%`)**.
3. **Why `2-0` Plantations Failed — Three Proven Root Causes:**
   - **Entropy Blow-Up (`ent_coef = 0.020 → 0.025`):** Policy type entropy exploded from `H(t) = 1.46` (U1) to **`2.14` (U100) → `2.37` (U350) → `2.21–2.29` (U700)** (~9–10 uniform random actions/step), causing heavy tower buy/sell churn AND **eroding** `1-0 → 2-0` skill that `v5_psro_g4_s1` already had on Bucket B (`Max 2-0+` from Bucket B val dropped from **`0.92` at U0 → `0.52` at U200 → `0.20` at U400**).
   - **Early Eco Spam (`56–60` R1–R8 Eco Sends) Completely Exploited the Sparring Pool:** Without needing `2-0` Farms at all, `v5_macro_farm_s1/ckpt_u700` **crushed all 4 Gen 4 V5 champions `96.0%–100.0%` at `AvgR = 9.2–11.0`** (`200-0-0` vs `g4_s1`, `197-0-3` vs `g4_s2`, `192-0-8` vs `exp_g4_self`, `193-0-7` vs `randlock`) AND **crushed native Rust `DfaReferenceBot` `94.5%` on Offside** (`s1_fb_u700`: **`91.0%`** on `concrete_alley`) via R18 MOABs (`1.5–2.8/g`). No opponent in `mode=27` + `sparring_pool` forced R20–R28 outscaling where `2-0`/`3-0` Farms are mathematically required.
   - **OOD9 Still Fails on Ultra-Long Tracks & Fixed `ProFarm`:** While `s1_u700` improved `+7.45 pp` vs `Grandmaster` across the 9 strictly held-out Part A4 OOD maps (`47.11% → 54.56%`, jumping `0%→38%` on `yin_yang` and `0%→32%` on `battle_river`), it scored **`0.0%` (`0-0-50`)** on `bloon_circles` (`rbs=33.10`) and only `20.67%` vs newly fixed `ProFarm` (`37.61%` combined vs `g4_s1`'s `45.33%` pre-fix baseline).

---

## Step 1 — Multi-Map Farm Ladder Harvest Verification

Harvested via [harvest_farm_ladder_archives.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/harvest_farm_ladder_archives.py) (`--target-per-bucket 1800 --val-frac 0.10 --opp-ckpts g4_s1 g4_s2`, 65% native Rust `DfaReferenceBot` mirror + 35% vs `g4_s1`/`g4_s2`, zero overlap with Part A4's 9 held-out OOD eval maps, verified `tr_eps.isdisjoint(va_eps)` with `2,068` train / `230` val episodes):

| Bucket | Split | Count | Offside / OOD6 | Round Range | Mean Cash `[Min, Max]` |
| :--- | :---: | ---: | :---: | :---: | :---: |
| `bucket_a_r5_7_20` (`2-0+` live) | `train` / `val` | `1,615` / `185` (`1,800`) | `808` (50.0%) / `807` | `[5, 7]` | `$505` `[$402, $707]` |
| `bucket_b_r3_4_10` (`1-0` live) | `train` / `val` | `1,434` / `157` (`1,591`) | `677` (47.2%) / `757` | `[4, 4]` | `$709` `[$675, $853]` |
| `bucket_c_r1_2_00` (`0-0` live) | `train` / `val` | `1,617` / `183` (`1,800`) | `806` (49.8%) / `811` | `[1, 1]` | `$108` `[$103, $110]` |
| `bucket_c_long3` *(fallback)* | `train` | `404` | `0` / `404` (3 long maps) | `[1, 1]` | map-exact `concrete_alley` / `lily_pads` / `interchange` |

*Note:* Filtering `bucket_c_long3_train.btdbarch` to strictly `{concrete_alley, lily_pads, interchange}` prevented Rust `set_fork_archive` map-index fallback corruption when training on the 3-map fallback pool.

---

## Step 3 — U700 Hard Fail-Fast Gate (`mode=26` Native `DfaReferenceBot`, Unlocked R1→End)

Protocol: `200` games on `offside` + `100` games on `concrete_alley`, unlocked R1→End, `eps=0.0`, `T=1.0`, `sim2real=True`. Gate requires `Max 2-0+ >= 0.6/g` AND `UpgFarmP1 >= 1.5/g` AND `P(PlaceFarm | legal, R1–4) >= 3%`.

### 3.1 Primary Run (`v5_macro_farm_s1`, M=24: 18× Offside + 6× OOD6)

| Checkpoint | `actor_type.bias[4]` (Rank) | Map (`N`) | W-D-L | Score `[95% CI]` | AvgR (`R18+%` / `R20+%`) | `Farm%` | `MaxF` | `UpgFP1` | **`Max 2-0+`** | `Max 3-0+` | `P(PF \| R1–4)` | Gate |
| :--- | :---: | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `g4_s1` (U0) | `-0.0713` (`49/52`) | `offside` (200) | `106-0-94` | `53.0%` `[46.0, 60.0]` | `15.1` (`29%` / `11%`) | `1.5%` | `0.01` | `0.01` | **`0.00`** | `0.00` | `0.00%` | Ref |
| `g4_s1` (U0) | `-0.0713` (`49/52`) | `concrete_alley` (100) | `42-0-58` | `42.0%` `[32.0, 52.0]` | `16.0` (`38%` / `18%`) | `5.0%` | `0.05` | `0.00` | **`0.00`** | `0.00` | `0.00%` | Ref |
| `s1 / u200` | `-0.0713` (`49/52`) | `offside` (200) | `174-1-25` | `87.2%` `[82.8, 91.5]` | `17.3` (`76%` / `2%`) | `1.0%` | `0.01` | `0.01` | **`0.00`** | `0.00` | `0.00%` | — |
| `s1 / u200` | `-0.0713` (`49/52`) | `concrete_alley` (100) | `84-0-16` | `84.0%` `[76.0, 91.0]` | `18.2` (`85%` / `17%`) | `1.0%` | `0.01` | `0.02` | **`0.01`** | `0.00` | `0.00%` | — |
| `s1 / u400` | `-0.0810` (`51/52`) | `offside` (200) | `154-0-46` | `77.0%` `[71.0, 82.5]` | `18.3` (`98%` / `7%`) | `4.0%` | `0.04` | `0.01` | **`0.00`** | `0.00` | `0.01%` | — |
| `s1 / u400` | `-0.0810` (`51/52`) | `concrete_alley` (100) | `20-0-80` | `20.0%` `[13.0, 28.0]` | `20.0` (`100%` / `86%`) | `1.0%` | `0.01` | `0.00` | **`0.00`** | `0.00` | `0.01%` | — |
| **`s1 / u700`** | `-0.0698` (`48/52`) | `offside` (200) | `189-0-11` | **`94.5%`** `[91.0, 97.5]` | `18.0` (`98%` / `2%`) | **`95.5%`** | `1.04` | `0.40` | **`0.01`** | `0.00` | **`5.62%`** | **FAIL** |
| **`s1 / u700`** | `-0.0698` (`48/52`) | `concrete_alley` (100) | `37-0-63` | `37.0%` `[27.0, 46.0]` | `19.6` (`96%` / `71%`) | **`83.0%`** | `0.89` | `0.39` | **`0.01`** | `0.00` | **`4.98%`** | **FAIL** |

### 3.2 Reviewer #1 Long-Map-Only Fallback (`v5_macro_farm_s1_fb`, Resumed `ckpt_u400`, 300 Updates on Long-3)

| Checkpoint | `actor_type.bias[4]` (Rank) | Map (`N`) | W-D-L | Score `[95% CI]` | AvgR (`R18+%` / `R20+%`) | `Farm%` | `MaxF` | `UpgFP1` | **`Max 2-0+`** | `Max 3-0+` | `P(PF \| R1–4)` | Gate |
| :--- | :---: | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `s1_fb / u500` | `-0.0644` (`48/52`) | `offside` (200) | `148-0-52` | `74.0%` `[68.0, 80.0]` | `17.7` (`87%` / `0%`) | `93.0%` | `1.04` | `0.46` | **`0.01`** | `0.00` | `3.25%` | — |
| `s1_fb / u500` | `-0.0644` (`48/52`) | `concrete_alley` (100) | `52-0-48` | `52.0%` `[42.0, 62.0]` | `19.2` (`97%` / `50%`) | `90.0%` | `1.05` | `0.62` | **`0.03`** | `0.00` | `3.98%` | — |
| `s1_fb / u600` | `-0.0654` (`48/52`) | `offside` (200) | `173-1-26` | `86.8%` `[82.0, 91.2]` | `17.9` (`95%` / `0%`) | `76.0%` | `0.80` | `0.08` | **`0.01`** | `0.00` | `3.61%` | — |
| `s1_fb / u600` | `-0.0654` (`48/52`) | `concrete_alley` (100) | `84-0-16` | `84.0%` `[77.0, 91.0]` | `18.8` (`100%` / `19%`) | `76.0%` | `0.77` | `0.15` | **`0.00`** | `0.00` | `4.22%` | — |
| **`s1_fb / u700`** | `-0.0684` (`49/52`) | `offside` (200) | `168-0-32` | **`84.0%`** `[79.0, 89.0]` | `17.7` (`89%` / `1%`) | **`93.5%`** | `1.02` | `0.08` | **`0.00`** | `0.00` | `2.75%` | **FAIL** |
| **`s1_fb / u700`** | `-0.0684` (`49/52`) | `concrete_alley` (100) | `91-0-9` | **`91.0%`** `[85.0, 96.0]` | `18.4` (`99%` / `8%`) | **`86.0%`** | `0.92` | `0.11` | **`0.01`** | `0.00` | `2.83%` | **FAIL** |

---

## Root-Cause Diagnostics

### 1. Held-Out Bucket A/B/C Retention Probe (`N=64` Val Snapshots/Bucket vs `mode=26`)

Restoring directly to held-out val snapshots proves that **`v5_psro_g4_s1` ALREADY knew how to upgrade `1-0 → 2-0` (`0.92`) and `0-0 → 2-0` (`0.67`)**, and the Stage 1–2 high-entropy schedule (`H(t) = 1.46 → 2.37`) **destroyed** that behavior before Stage 3 even began:

| Checkpoint | Bucket A (`2-0` start): WR / `Max30+` / `SoldF` | Bucket B (`1-0` start): WR / **`Max20+`** / `SoldF` | Bucket C (`0-0` start): WR / `Max10+` / **`Max20+`** / `SoldF` |
| :--- | :---: | :---: | :---: |
| `g4_s1` (U0) | `40.6%` / `0.11` / `1.05` | `25.0%` / **`0.92`** / `1.00` | `20.3%` / `0.73` / **`0.67`** / `0.97` |
| `s1 / u200` | `92.2%` / `0.00` / `1.05` | `81.2%` / **`0.52`** / `1.03` | `67.2%` / `0.89` / `0.25` / `1.00` |
| `s1 / u400` | `85.9%` / `0.00` / `1.02` | `78.1%` / **`0.20`** / `1.06` | `43.8%` / `0.70` / `0.06` / `1.05` |
| `s1 / u500` | `85.9%` / `0.02` / `2.22` | `89.1%` / `0.22` / `1.95` | `78.1%` / `0.81` / `0.02` / `2.28` |
| `s1 / u700` | `92.2%` / `0.03` / `2.80` | `92.2%` / `0.36` / `2.78` | `95.3%` / `0.80` / `0.12` / `3.42` |

### 2. Cash, Eco, Churn & Upgrade Forensics (`N=64` Games vs `DfaReferenceBot`)

| Model / Map | WR | AvgR | `EcoSends (R1–8)` | `FarmPlace / FarmSell` | `FarmUpg P1 / P2` | `Games w/ $1200+ & 1-0` | `Upg2-0 Chosen / Legal` | `MOAB / GRbw / GZeb` |
| :--- | :---: | :---: | ---: | :---: | :---: | ---: | :---: | :---: |
| `s1_u700` / `offside` | `96.9%` | `18.1` | `55.6` | `3.36 / 3.36` | `0.52 / 1.48` | `7.8%` | `0 / 62` (`0.0%`) | `1.55 / 6.33 / 8.73` |
| `s1_u700` / `concrete_alley` | `54.7%` | `19.3` | `58.2` | `2.61 / 2.59` | `0.41 / 1.19` | `9.4%` | `1 / 47` (`2.1%`) | `2.84 / 7.72 / 6.47` |
| `s1_fb_u700` / `offside` | `89.1%` | `18.0` | `59.4` | `3.00 / 2.91` | `0.05 / 0.44` | `0.0%` | `0 / 0` | `1.44 / 4.69 / 14.09` |
| `s1_fb_u700` / `concrete_alley` | `95.3%` | `18.4` | `59.4` | `2.42 / 2.36` | `0.06 / 0.39` | `4.7%` | `0 / 29` (`0.0%`) | `2.06 / 5.23 / 13.59` |

### 3. Offside Mirrored H2H vs Gen 4 V5 Champions (`200` Games/Pair)

| Challenger | vs `v5_psro_g4_s1` | vs `v5_psro_g4_s2` | vs `exp_g4_self` | vs `v5_randlock_anchor` |
| :--- | :---: | :---: | :---: | :---: |
| **`s1_u700`** | **`100.00%`** (`200-0-0`, R9.5) | **`98.50%`** (`197-0-3`, R9.3) | **`96.00%`** (`192-0-8`, R11.0) | **`96.50%`** (`193-0-7`, R9.2) |
| **`s1_fb_u700`** | **`96.00%`** (`192-0-8`, R9.4) | **`97.50%`** (`195-0-5`, R9.4) | **`88.00%`** (`176-0-24`, R11.1) | **`89.00%`** (`178-0-22`, R9.2) |

*Key insight:* Sustained R1–R8 eco pressure (`~56–60` sends) kills every Gen 4 V5 model at R9–R11 (`96–100%`), removing all selective pressure for the learner to invest `$1,200` into `2-0` Plantations during PFSP training.

### 4. Zero-Leakage 9 Held-Out Part A4 OOD Eval Maps (`50`g/map × `2` Bots = `900` Games/Model)

| Map (`RBS`) | `g4_s1` (R10 Ref) GM / PF | `s1_u700` GM / PF | `s1_fb_u700` GM / PF |
| :--- | :---: | :---: | :---: |
| `indoor_pools` (`7.91`, 2L) | `0.0%` / `0.0%` | `22.0%` / `4.0%` | `0.0%` / `0.0%` |
| `off_piste` (`8.65`, 2L) | `96.0%` / `92.0%` | `78.0%` / `28.0%` | `32.0%` / `0.0%` |
| `zen_garden` (`10.36`, 1L) | `100.0%` / `100.0%` | `92.0%` / `40.0%` | `26.0%` / `0.0%` |
| `mountain_pass` (`10.46`, 1L) | `92.0%` / `100.0%` | `96.0%` / `48.0%` | `18.0%` / `0.0%` |
| `hydro_dam` (`18.19`, 1L) | `36.0%` / `0.0%` | **`57.0%`** / `2.0%` | `32.0%` / `4.0%` |
| `shipwreck` (`19.13`, 1L) | `100.0%` / `98.0%` | `76.0%` / `48.0%` | `34.0%` / `10.0%` |
| `yin_yang` (`19.47`, 1L) | `0.0%` / `2.0%` | **`38.0%`** / **`16.0%`** | `8.0%` / `2.0%` |
| `battle_river` (`23.82`, 1L) | `0.0%` / `0.0%` | **`32.0%`** / `0.0%` | `6.0%` / `6.0%` |
| `bloon_circles` (`33.10`, 1L) | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` |
| **Pooled OOD9 (`N=450` / `N=900`)** | `47.11%` / `43.56%` (**`45.33%`**) | **`54.56%`** / `20.67%` (**`37.61%`**) | `17.33%` / `2.44%` (**`9.89%`**) |

*(Note: `ProFarm` and `Grandmaster` were strengthened in R11 Phase 1; `s1_u700` still suffers from `H(t)=2.21` churn and zero `2-0` scaling on `bloon_circles`.)*

---

## Actionable Recommendations for Next Iteration (R11 Phase 2B / R12)

1. **Slash `ent_coef` 4–5× (`0.005 → 0.002`, NEVER `0.020–0.025`):** Keep `H(t) ∈ [0.8, 1.3]` nats so Stage 1–2 preserves `g4_s1`'s existing `0.92` `1-0 → 2-0` upgrade skill instead of destroying it with buy/sell churn; rely strictly on `type_explore_eps` (`0.02 → 0.005`) for `PlaceFarm` discovery.
2. **Harden `DfaReferenceBot` R18 MOAB Defense (or Include Fixed `ProFarm` + `s1_u700` in Sparring Pool):** Currently `mode=26` dies at R18 to `1.5–2.8` MOABs even on `concrete_alley`, and Gen 4 V5 dies at R9–R11 to eco spam. Adding `s1_u700` to the sparring pool + ensuring `DfaReferenceBot` defends R18 MOABs cleanly (with Fan Club / Juggernauts / Boost) will create genuine R20–R28 outscaling pressure where `2-0` Plantations and `3-0` Republics dominate pure eco.
3. **Add a U200/U400 Bucket B Retention Gate:** Assert `Max 2-0+ >= 0.70` on `bucket_b_r3_4_10_val` at U200 and U400 before transitioning to Stage 3 so entropy or opponent shifts can never silently wipe out `1-0 → 2-0` before R1→R2 bridging starts.
