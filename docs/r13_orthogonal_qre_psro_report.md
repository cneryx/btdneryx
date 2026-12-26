# R13 Report — Orthogonal 3-Main Portfolio (`r13_s1_gen`, `r13_s2_jugg`, `r13_s3_tempo`), Vetted `deploy_minimax`, Dual-Basin Fresh `85.2M` Exploiters & Full 6-Dimension Audit

## Executive Summary & Release Gate Verdict

- **Overall Verdict:** **MAJOR STRUCTURAL BREAKTHROUGH (`50.00%` EXACT ZERO-EXPLOITABILITY POST-MAIN `deploy_minimax`, `eff_support = 2.972`, `0/20` R11-TB-BAIT BLIND-SPOT DEATHS, `-20.09 pp` END `deploy_minimax` DROP TO `78.35%`, AND NEW ALL-TIME SINGLE-POLICY APEX `r13_s1_gen` ON 4-BUG-FIXED `DfaRef` / R16–R28 FORKS / 3-HO V4); FRESH `85.2M` OFFSIDE EXPLOITERS STILL FAIL RELEASE GATES (`90.09%` / `99.29%` > `78%` / `68%`) AND `bloon_circles` (`18.0%`) / OOD9 (`84.11%`) MISS TARGETS — NO-RELEASE FOR DEPLOY MIXTURE; PROMOTE `r13_s1_gen`, `r13_s2_jugg`, `r13_s3_tempo`, `exp_r13_self`, AND `exp_r13_cross` TO GEN 5.**
- **Run Provenance:**
  - Offside eval `sim_hash`: `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`
  - `r13_s1_gen` `M=30` train `sim_hash`: `99e49014981c6b40f918b26bf55cbcfdc30bd618305559a198957cc229ff2570`
  - `r13_s2_jugg` / `r13_s3_tempo` `M=30` (90% Offside / 10% OOD) train `sim_hash`: `16fb5e6436ac9937741e9d50c781a116a18fb7da1275881bc950ed239b54ce42`
  - `SIM_PHYSICS_VERSION`: `btdb-sim-v2026.5-parity` | `V5_MASK_VERSION`: `v5-mask-2026.5-tgt1.5s-ace2s-24sends`
  - `search_every = 0` (strict) | Zero NaNs or crashes across all 5 training runs (`3` Stage 1 mains × `1,000` upd + `2` Stage 3 exploiters × `650` upd).
  - Verified R13 Stage 0 `[V5-PFSP] Startup slots:` fix on ALL 5 runs (Stage 1 mains: `slot0=exp_r12_cross(36.3%), slot1=exp_g2end_cross(23.8%)`; Stage 3 exploiters: `slot0=r13_s1_gen(33.5%), slot1=r13_s2_jugg(31.5%)` — zero dead `v3_s1_u300` contamination).

### Release Gate Scorecard

| Gate / Target | Observed Result | Threshold | Verdict |
| :--- | :--- | :---: | :---: |
| **Mandatory Main Vetting (3/3 R13 Mains)** | All 3 pass: `10-Bot 99.30%–99.70%` (min bot `>= 95.5%`), 4-bug-fixed `DfaRef 99.75%–100.0%`, `baked_W 100.0%` | `10-Bot >= 95%` (min `>= 80%`), `DfaRef >= 75%`, `baked_W >= 99%` | **PASS (3/3)** |
| **Post-Main In-Pool `deploy_minimax`** | **`50.00%`** minimax attacker WR, **`eff_support = 2.972`** (`36.61% r13_s1_gen + 34.44% r13_s2_jugg + 28.95% r12_s1`) | `<= 55.0%` & `eff_supp >= 2.3` | **PASS (Exact Nash)** |
| **20g Forensic Blind-Spot (`r13_s2_jugg` vs `exp_r12_cross`)** | **`20-0-0` (`100.0%`)**, **`20/20`** `>= 1× 4-2` Juggernaut, **`0/20`** R11-TB-bait cooldown deaths (vs R12's `20/20`) | `<= 4/20` TB-bait deaths | **PASS (Total Closure)** |
| **Fresh `85.2M` Offside Exploiters vs Post-Main `deploy_minimax`** | `exp_r13_self = 90.09%` `[88.45, 91.66]` (`sust2=230`), `exp_r13_cross = 99.29%` `[98.82, 99.68]` (`sust2=260`) | `<= 78%` (Gen 4) / `<= 68%` (Rel) / `<= 65%` (Stretch) | **FAIL** *(+3.3–3.7× slower crack)* |
| **Simultaneous All-3 R13 Main Sweep (`>= 85%`)** | `exp_r13_self`: **NO** (`74.8% / 98.5% / 65.6%`); `exp_r13_cross`: **YES** (`98.4% / 99.9% / 92.5%`) | No single exploiter `>= 85%` on all 3 | **FAIL (`exp_r13_cross`)** |
| **Post-Admission End `deploy_minimax` (`A = 15` neural)** | **`78.35%`** (`eff_supp = 2.626`: `43.98% r11_g1_s2 + 40.36% r13_s3_tempo + 15.67% r12_s1`) — **`-20.09 pp` vs R12 (`98.44%`)** | `<= 55%` / `<= 78%` | **FAIL (Near-Miss vs `78%`)** |
| **Part A4 OOD9 Total (`900`g, strictly held-out)** | `r13_s1_gen = 84.11%` `[81.58, 86.35]` (`-0.11 pp` vs `r12_s2`'s `84.22%`); `r13_s3_tempo = 83.00%` | `>= 88–90%` | **FAIL** |
| **Part A4 `bloon_circles` (`100`g, strictly held-out)** | `r13_s1_gen = 18.0%` (`GM 4% / PF 32%`; **`+16.0 pp`** vs `r12_s2`'s `2.0%`) | `>= 40.0%` | **FAIL (+16 pp Progress)** |
| **Part A4 `battle_river` (`100`g, strictly held-out)** | `r13_s1_gen = 73.0%` (`GM 98% / PF 48%`; `-3.0 pp` vs `r12_s2`'s `76.0%`) | `>= 75.0%` | **NEAR MISS (-2.0 pp)** |
| **4-Map 4-Bug-Fixed `DfaRef` (`mode=26`, `seat=P0`)** | `r13_s1_gen = 100.0%` Offside, `97.0%` CA, `98.0%` WH, **`92.0%` held-out `battle_park`** (vs `r12_s2` `14.0%` BP, **`+78.0 pp`**!) | Beat 4-bug-fixed bot + organic farm | **PASS (`r13_s1_gen`)** *(0-0 Farm 77–87%, Max 2-0+ 0.01)* |
| **Held-Out R16–R28 Late-Game Forks (`400`g each)** | `r13_s1_gen`: **`77.25%`** vs `c3_t256_fork25` (`+9.25 pp`), **`47.75%`** vs `v5_randlock_anchor` (`+4.75 pp`, `SMFC 9.40/g`, `GZ 0.12/g`) | Lift forks + `GZ/g` | **PASS (All-Time High WR; GZ Flat)** |
| **10-Bot Gauntlet + 3-HO V4 + `baked_W` Canary** | `r13_s3_tempo`: **`99.70%`** 10-Bot (all-time high); `r13_s1_gen`: **`96.75%`** 3-HO V4 (all-time high), **`100.0%`** `baked_W` | Maintain / lift | **PASS (All-Time Highs)** |

---

## Strict In-Pool vs. Held-Out Partition

| Category | In-Pool (Seen During Training / PSRO Matrix) | Strictly Held-Out (Zero Training Exposure) |
| :--- | :--- | :--- |
| **Maps (`M=30`)** | `r13_s1_gen`: `14× offside`, `10× long/loop` (`2× vortex`, `2× marsh`, `mondrian`, `in_ruins`, `inlets`, `area_52`, `concrete_alley`, `race_track`), `6× short/mid` (`battle_sands`, `water_hazard`, `roadblock`, `lily_pads`, `dreadbloon`, `circuit_board`). `r13_s2_jugg` / `r13_s3_tempo`: `27× offside`, `1× marsh`, `1× inlets`, `1× battle_sands`. | **`battle_park`** + **Part A4 OOD9** (`indoor_pools`, `off_piste`, `zen_garden`, `mountain_pass`, `hydro_dam`, `shipwreck`, `yin_yang`, `battle_river`, `bloon_circles`) — **0% overlap** |
| **Opponents** | 10-seed neural pool (`r12_s2`, `r12_s1`, `r11_g2_s2`, `r11_g1_s1`, `r11_g1_s2`, `exp_r12_cross`, `exp_r12_self`, `exp_g2end_cross`, `exp_g2end_self`, `exp_r11_g2_self`), `r13_s1_gen`, `r13_s2_jugg`, `r13_s3_tempo`, 4-bug-fixed `dfa_ref`, `mode=27` bots (`ProFarm`, `FarmAllOut`, `Grandmaster`, `NFM`, `HFI`), V4 sparring (`r13_s1_gen` only: `c3_t256_fork25`, `exp_macro`, `v4_macro_v1`, `s2_stage2_unlocked`, `exp_v4_vs_v5_3c`) | **V4 Champions:** `c3_t128_fork25`, `c3_post_e2_cross_t128`, `s1_stage2_unlocked`, **`baked_W` canary**; **Bots:** `GreedyBot`, `NFI`, `TFW`, `CBM`, `NIV`; **Forks:** `offside_v2026_4_r16_28_eval.btdbarch` |

---

## Setup & Stage 1 — Pre-Main `train_meta` QRE (`tau = 0.08`) & Orthogonal 3-Main Training

- **Pre-Main 11-Member Matrix (`45/45` neural pairs imported from R12 cache + `10/10` evaluated fresh vs 4-bug-fixed `DfaRef`):**
  - Fresh 4-bug-fixed `DfaRef` Offside (`400`g) immediately separated the pool: `r11_g1_s2 97.00%`, `r11_g2_s2 95.50%`, `exp_g2end_self 94.25%`, `r12_s2 93.62%`, `exp_r12_self 91.00%`, `r11_g1_s1 82.75%`, `exp_r12_cross 72.38%`, `exp_g2end_cross 63.25%`, `exp_r11_g2_self 58.25%`, `r12_s1 50.00%`.
  - Pre-Main `train_meta` QRE (`tau = 0.08`) achieved **`eff_support = 4.063`** (neural PFSP `eff_support = 3.986`), naturally placing ALL 5 active exploiters well above the `>= 3.0%` floor: `exp_r12_cross 38.09%`, `exp_g2end_cross 24.78%`, `exp_r12_self 18.89%`, `exp_r11_g2_self 6.16%`, `exp_g2end_self 5.23%`, plus `r12_s2 3.78%`, `r12_s1 2.72%`, `r11_g1_s1 0.16%`, `r11_g2_s2 0.13%`, `r11_g1_s2 0.06%`.
- **Stage 1 Vetting Gate (Offside, `2,000`g 10-Bot / `400`g 4-Bug-Fixed `DfaRef` / `400`g `baked_W`):**

| New R13 Main | Parent Basin | 10-Bot Macro WR% [95% CI] (`W-D-L`) | Worst Single Bot | 4-Bug-Fixed `DfaRef` Offside (`W-D-L`, AvgR) | `baked_W` Canary (`W-D-L`) | Vetting Verdict |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| **`r13_s1_gen`** | `r12_s2` (`M=30` + 8% V4 + 15% forks) | **`99.30%`** `[98.83, 99.58]` (`1986-0-14`) | `GreedyBot` (`95.5%`) | **`100.00%`** (`400-0-0`, R15.5) | **`100.0%`** (`400-0-0`) | **PASS** |
| **`r13_s2_jugg`** | `exp_g2end_cross` (90% Offside, 5% forks) | **`99.35%`** `[98.89, 99.62]` (`1987-0-13`) | `GreedyBot` (`97.5%`) | **`99.75%`** (`399-0-1`, R13.7) | **`100.0%`** (`400-0-0`) | **PASS** |
| **`r13_s3_tempo`** | `exp_r12_self` (90% Offside, 5% forks) | **`99.70%`** `[99.35, 99.86]` (`1994-0-6`) | `GreedyBot` (`97.5%`) | **`100.00%`** (`400-0-0`, R14.0) | **`100.0%`** (`400-0-0`) | **PASS** |

- `mode=27` bots completely cured `exp_r12_self`'s `NFM 3.0%` defect (`r13_s3_tempo` hit `100.0%` NFM and a new all-time-high `99.70%` 10-Bot Gauntlet!).

---

## Dimension 1 — Exploitability, Orthogonal `deploy_minimax` & 20-Game Forensic Blind-Spot Closure (In-Pool Offside)

### 1a. Dual-View QRE & Asymmetric `deploy_minimax` Evolution

| Phase | `train_meta` QRE (`tau=0.08`, `eff_supp`) | `deploy_qre` Neural-Only (`eff_supp`) | Asymmetric `deploy_minimax` (`eff_supp`, Minimax Attacker WR%, Support Weights) |
| :--- | :---: | :---: | :--- |
| **Pre-Main** (`pop=11`) | `4.063` (`exp_r12_cross 37.7%`, `exp_g2end_cross 24.5%`, `exp_r12_self 18.7%`, `exp_r11_g2_self 6.1%`, `exp_g2end_self 5.2%`) | `3.986` | `1.025`, `98.76%` (`r12_s1 98.8%`, `r11_g2_s2 1.2%`; worst=`exp_g2end_self`) |
| **Post-Main** (`pop=14`) | `4.255` (`r13_s2_jugg 37.5%`, `r12_s1 21.2%`, `r13_s1_gen 16.4%`, `r13_s3_tempo 14.1%`, `exp_r12_self 4.3%`) | `4.244` | **`2.972`, `50.00%` (EXACT NASH — PASS `<=55%`)** (`r13_s1_gen 36.61%`, `r13_s2_jugg 34.44%`, `r12_s1 28.95%`; all 5 prior exploiters `1.3%–42.9%`!) |
| **Gen End** (`pop=16`) | `1.617` (`exp_r13_self 77.9%`, `r13_s3_tempo 8.5%`, `exp_r13_cross 3.6%`, `r13_s1_gen 3.4%`, `exp_r12_self 3.2%`) | `1.611` | **`2.626`, `78.35%`** (**`-20.09 pp` vs R12's `98.44%`**; `r11_g1_s2 43.98%`, `r13_s3_tempo 40.36%`, `r12_s1 15.67%`; worst=`exp_r13_self`/`exp_r13_cross`/`r13_s2_jugg`) |

- **Why Post-Main `deploy_minimax` Hit Exact `50.00%` (`eff_supp = 2.972`):** The 3 active defenders form a clean, genuinely orthogonal rock-paper-scissors triangle: `r13_s2_jugg` beats `r13_s1_gen` **`88.25%`** (`352-2-46`), `r12_s1` beats `r13_s2_jugg` **`98.38%`** (`391-5-4`), and `r13_s1_gen` beats `r12_s1` **`95.50%`** (`382-0-18`). Simultaneously, all 3 R13 mains crushed the prior R12 exploiters (`r13_s1_gen` / `r13_s2_jugg` / `r13_s3_tempo` vs `exp_r12_cross`: `96.12%` / `99.62%` / `98.75%`; vs `exp_g2end_self`: `99.50%` / `99.25%` / `99.25%`; vs `exp_r11_g2_self`: `98.75%` / `99.25%` / `99.25%`; vs `exp_r12_self`: `63.00%` / `96.50%` / `69.75%`).

### 1b. 20-Game Forensic Blind-Spot Check (`r13_s2_jugg` vs. `exp_r12_cross`, Mirrored Offside)

| Metric | R12 Baseline (`r12_s2` vs `exp_r12_cross`) | **R13 `r13_s2_jugg` vs `exp_r12_cross`** | Target | Verdict |
| :--- | :---: | :---: | :---: | :---: |
| **20g Mirrored Record & WR% [95% Wilson CI]** | `0-0-20` (`0.0%`) | **`20-0-0` \| `100.0%`** `[83.89, 100.0]` (AvgR `18.00`; 400g: `398-1-1` = **`99.62%`**) | Beat `exp_r12_cross` | **PASS** |
| **Games with `>= 1× 4-2` Juggernaut** | `0/20` (`0.0%`) | **`20/20` (`100.0%`)** (`>= 1× 4-x`: `20/20`) | Maintain `4-2` Jugg basin | **PASS** |
| **R11-TB-Bait Cooldown Deaths** | `20/20` (`100.0%`) | **`0/20` (`0.0%`)** | `<= 4/20` | **PASS (Total Closure)** |

### 1c. Fresh `85.2M` Strict `--mode 0` Offside Dual-Basin Exploiters vs. Post-Main `deploy_minimax`

*Target: `logs/r13_orthogonal/payoff_post_main_deploy_minimax.json` (`36.61% r13_s1_gen + 34.44% r13_s2_jugg + 28.95% r12_s1`). `400` mirrored Offside games per opponent; 10,000-resample multinomial bootstrap 95% CI; `check_exploiter_hygiene(..., skip_warmup_updates=15)`.*

| Exploiter | Init Basin | Weighted Mix WR% [95% Boot CI] | vs `r13_s1_gen` (`36.61%`) | vs `r13_s2_jugg` (`34.44%`) | vs `r12_s1` (`28.95%`) | vs `r13_s3_tempo` (`0%` wt) | `u100` / `upd_to_90` (`sust2`) / `tail5` | All 3 R13 Mains `>=85%`? | Gate (`<=78%` / `<=68%`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`exp_r13_self`** | `r13_s1_gen` (`gen_r12s2`) | **`90.09%`** `[88.45, 91.66]` | `296-6-98` \| **`74.75%`** `[70.3, 78.8]` | `394-0-6` \| `98.50%` `[96.8, 99.3]` | `398-0-2` \| `99.50%` `[98.2, 99.9]` | `260-5-135` \| **`65.62%`** `[60.8, 70.1]` | `85.4%` / `80` (**`230`**) / `86.3%` | **NO** | **FAIL** |
| **`exp_r13_cross`** | `r13_s2_jugg` (`jugg`) | **`99.29%`** `[98.82, 99.68]` | `391-5-4` \| `98.38%` `[96.6, 99.2]` | `399-1-0` \| `99.88%` `[98.8, 100.0]` | `399-0-1` \| `99.75%` `[98.6, 100.0]` | `369-2-29` \| `92.50%` `[89.5, 94.7]` | `56.2%` / `70` (**`260`**) / `99.1%` | **YES** | **FAIL** |

- **Additional Exploiter H2H & Hygiene Details:**
  - Direct Exploiter H2H: `exp_r13_self` beat `exp_r13_cross` **`84.50%`** (`337-2-61` `[80.6, 87.7]`).
  - Both exploiters passed hygiene (`healthy=True`, `flags=[]`, `final_avg_r = 13.94 / 16.17`). Notably, sustained 90% breakthrough slowed **3.3×–3.7×** compared to R12 (`sust2_upd_to_90 = 230 / 260` vs R12's `70 / 70`, and `exp_r13_cross` sat at only `56.2%` at U100 vs R12's `91.6%`).
  - **Key Non-Transitivity Proof:** `exp_r13_self` beat every prior exploiter (`88.62%` vs `exp_r12_cross`, `71.50%` vs `exp_r12_self`, `88.00%` vs `exp_g2end_cross`, `99.25%` vs `exp_g2end_self`, `87.38%` vs `exp_r11_g2_self`) yet was held to `65.62%` by `r13_s3_tempo` and `74.75%` by `r13_s1_gen`. Meanwhile `exp_r13_cross` beat all 3 R13 mains (`92.5%–99.9%`) and prior exploiters (`91.8%–97.1%`) yet was held to **`57.75%`** (`231-0-169`) by `r11_g1_s2` and **`68.38%`** (`273-1-126`) by `r11_g2_s2`, and lost `84.50%` to `exp_r13_self` — which is why Post-Admission End `deploy_minimax` dropped **`-20.09 pp`** from R12's `98.44%` to **`78.35%`**!

---

## Dimension 2 — Zero-Leakage Part A4 OOD9 (`900`g/Model = `50`g/Map × `2` Bots, Strictly Held-Out)

*Protocol: `50`g/map × `Grandmaster` (mode 21) + `50`g/map × `ProFarm` (mode 5) across all 9 strictly held-out Part A4 maps (`0%` overlap with R13 `M=30` training pools). Wilson 95% CIs.*

| Model | `Grandmaster` (`450`g) `W-D-L` \| Score [95% CI] | `ProFarm` (`450`g) `W-D-L` \| Score [95% CI] | **Combined OOD9 (`900`g)** `W-D-L` \| Score [95% CI] | `battle_river` (`GM/PF`) | `bloon_circles` (`GM/PF`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`r13_s1_gen`** *(M=30 gen)* | `396-0-54` \| **`88.00%`** `[84.67, 90.69]` | `361-0-89` \| `80.22%` `[76.29, 83.64]` | **`757-0-143` \| `84.11%`** `[81.58, 86.35]` | `98 / 48` (`73.0%`) | **`4 / 32` (`18.0%`)** |
| **`r13_s3_tempo`** *(90% Off)* | `382-0-68` \| `84.89%` `[81.29, 87.90]` | `365-0-85` \| **`81.11%`** `[77.24, 84.46]` | **`747-0-153` \| `83.00%`** `[80.41, 85.31]` | `78 / 58` (`68.0%`) | `2 / 4` (`3.0%`) |
| **`r13_s2_jugg`** *(90% Off)* | `362-1-87` \| `80.56%` `[76.65, 83.95]` | `348-0-102` \| `77.33%` `[73.24, 80.96]` | `710-1-189` \| `78.94%` `[76.16, 81.48]` | `60 / 62` (`61.0%`) | `0 / 0` (`0.0%`) |
| `r12_s2` *(R12 baseline)* | `395-0-55` \| `87.78%` `[84.43, 90.49]` | `363-0-87` \| `80.67%` `[76.76, 84.05]` | `758-0-142` \| **`84.22%`** `[81.70, 86.46]` | **`98 / 54` (`76.0%`)** | `0 / 4` (`2.0%`) |
| `r12_s1` *(R12 baseline)* | `372-3-75` \| `83.00%` `[79.25, 86.19]` | `345-0-105` \| `76.67%` `[72.54, 80.34]` | `717-3-180` \| `79.83%` `[77.09, 82.33]` | `64 / 70` (`67.0%`) | `2 / 14` (`8.0%`) |
| `r11_g1_s2` *(End support)* | `235-4-211` \| `52.67%` `[48.05, 57.24]` | `281-0-169` \| `62.44%` `[57.88, 66.80]` | `516-4-380` \| `57.56%` `[54.30, 60.75]` | `50 / 38` (`44.0%`) | `0 / 0` (`0.0%`) |
| `exp_r13_cross` *(R13 exp)* | `309-0-141` \| `68.67%` `[64.24, 72.78]` | `274-2-174` \| `61.11%` `[56.53, 65.50]` | `583-2-315` \| `64.89%` `[61.71, 67.94]` | `20 / 10` (`15.0%`) | `0 / 0` (`0.0%`) |
| `exp_r13_self` *(R13 exp)* | `301-0-149` \| `66.89%` `[62.41, 71.08]` | `247-0-203` \| `54.89%` `[50.27, 59.43]` | `548-0-352` \| `60.89%` `[57.66, 64.02]` | `74 / 8` (`41.0%`) | `0 / 0` (`0.0%`) |
| **Post-Main `deploy_minimax`** | `83.99%` *(weighted)* | `78.20%` *(weighted)* | **`81.09%`** *(36.6% `s1_gen` + 34.4% `s2_jugg` + 29.0% `r12_s1`)* | — | — |
| **End `deploy_minimax`** | `70.42%` *(weighted)* | `72.20%` *(weighted)* | `71.32%` *(44.0% `r11_g1_s2` + 40.4% `s3_tempo` + 15.7% `r12_s1`)* | — | — |

### Full Per-Map OOD9 Breakdown (`GM% / PF%`)

| Strictly Held-Out OOD9 Map | **`r13_s1_gen`** | **`r13_s3_tempo`** | **`r13_s2_jugg`** | `r12_s2` | `r12_s1` | `exp_r13_self` | `exp_r13_cross` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `indoor_pools` | **`100 / 98`** | `96 / 100` | `100 / 96` | `100 / 98` | `98 / 96` | `54 / 66` | `94 / 94` |
| `off_piste` | `100 / 90` | **`100 / 100`** | `100 / 98` | `98 / 94` | `100 / 78` | `60 / 54` | `100 / 92` |
| `zen_garden` | **`100 / 96`** | `98 / 96` | `100 / 90` | `100 / 98` | `100 / 94` | `92 / 76` | `100 / 82` |
| `mountain_pass` | **`100 / 100`** | `98 / 98` | `98 / 96` | `96 / 96` | `100 / 98` | `80 / 96` | `88 / 88` |
| `hydro_dam` | `100 / 70` | **`98 / 98`** | `100 / 80` | `100 / 90` | `89 / 62` | `86 / 54` | `90 / 50` |
| `shipwreck` | `100 / 96` | `100 / 90` | `100 / 94` | **`100 / 98`** | `98 / 100` | `98 / 80` | `96 / 82` |
| `yin_yang` | `90 / 92` | `94 / 86` | `67 / 80` | **`98 / 94`** | `96 / 78` | `58 / 60` | `30 / 52` |
| `battle_river` | `98 / 48` | `78 / 58` | `60 / 62` | **`98 / 54`** | `64 / 70` | `74 / 8` | `20 / 10` |
| `bloon_circles` | **`4 / 32`** | `2 / 4` | `0 / 0` | `0 / 4` | `2 / 14` | `0 / 0` | `0 / 0` |

- **Honest OOD9 Diagnosis:** Adding long/loop maps (`vortex`, `marsh`, `in_ruins`, `inlets`, `area_52`) gave `r13_s1_gen` a real **`+16.0 pp`** lift on `bloon_circles` (`2.0% -> 18.0%`, `PF 4% -> 32%`) and pushed `GM` to `88.00%` (`100%` on 6/9 maps!), but failed to reach `>= 40%` on `bloon_circles` and regressed `-20 pp` on `hydro_dam PF` (`90% -> 70%`) and `-8 pp` on `yin_yang GM` (`98% -> 90%`), keeping pooled OOD9 flat at `84.11%` (vs `84.22%` for `r12_s2`). Notice `r13_s3_tempo` hit `83.00%` OOD9 (and `98/98` `hydro_dam`!) despite only 10% OOD map share, confirming `r13_s1_gen`'s `hydro_dam` dip is policy variance rather than map-pool loss.

---

## Dimension 3 — 4-Map Newly 4-Bug-Fixed Native Rust `DfaReferenceBot` (`mode=26`, `seat=P0`)

*All 8 checkpoints evaluated FRESH against R13 Stage 0's 4-bug-fixed `DfaReferenceBot` (`seat=P0`, Wilson 95% CI). `offside`, `concrete_alley`, and `water_hazard` are **in-pool** for `r13_s1_gen` (only `offside` is in-pool for `r13_s2_jugg`/`r13_s3_tempo`); **`battle_park` is STRICTLY HELD-OUT for ALL models**.*

| Model | Offside (`400`g, In-Pool) `W-D-L` \| Score [95% CI] | Offside AvgR / R18+ / R20+ \| Farm% / Max20+ / UpgFP1 | `concrete_alley` (`100`g) | `water_hazard` (`100`g) | **`battle_park` (`100`g, HELD-OUT)** | `battle_park` AvgR / R18+ / R20+ \| Farm% / Max20+ / UpgFP1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`r13_s1_gen`** | **`400-0-0` \| `100.00%`** `[99.05, 100.0]` | `15.46` / `8.5%` / `0.0%` \| `2.3%` / `0.00` / `0.00` | **`97-0-3` (`97.0%`, R17.8, F87%)** | **`98-0-2` (`98.0%`, R17.9, F77%)** | **`92-0-8` \| `92.0%`** `[85.0, 95.9]` | `18.0` / `98.0%` / `0.0%` \| **`87.0%`** / `0.01` / `0.10` |
| **`r13_s2_jugg`** | **`399-0-1` \| `99.75%`** `[98.60, 99.96]` | `13.64` / `0.0%` / `0.0%` \| `0.0%` / `0.00` / `0.00` | `17-0-83` (`17.0%`, R13.9, F0%) | `9-0-91` (`9.0%`, R14.2, F0%) | `21-0-79` \| `21.0%` `[14.2, 30.0]` | `14.1` / `2.0%` / `0.0%` \| `0.0%` / `0.00` / `0.00` |
| **`r13_s3_tempo`** | **`398-0-2` \| `99.50%`** `[98.20, 99.86]` | `13.97` / `0.0%` / `0.0%` \| `0.0%` / `0.00` / `0.00` | `19-0-81` (`19.0%`, R16.3, F1%) | `34-0-66` (`34.0%`, R17.2, F1%) | `17-0-83` \| `17.0%` `[10.9, 25.6]` | `15.7` / `29.0%` / `2.0%` \| `4.0%` / `0.00` / `0.00` |
| `exp_r13_self` | `380-0-20` \| `95.00%` `[92.40, 96.74]` | `16.01` / `27.0%` / `0.0%` \| `5.3%` / `0.00` / `0.00` | `45-0-55` (`45.0%`, R17.5, F17%) | `16-0-84` (`16.0%`, R18.0, F12%) | `54-0-46` \| `54.0%` `[44.3, 63.4]` | `17.9` / `86.0%` / `6.0%` \| `41.0%` / `0.00` / `0.00` |
| `exp_r13_cross` | `383-0-17` \| `95.75%` `[93.30, 97.33]` | `14.30` / `1.0%` / `0.0%` \| `0.0%` / `0.00` / `0.00` | `3-0-97` (`3.0%`, R14.9, F0%) | `3-0-97` (`3.0%`, R16.6, F0%) | `4-0-96` \| `4.0%` `[1.6, 9.8]` | `15.4` / `32.0%` / `1.0%` \| `0.0%` / `0.00` / `0.00` |
| `r12_s2` *(baseline)* | `381-0-19` \| `95.25%` `[92.70, 96.94]` | `16.92` / `50.8%` / `0.0%` \| `0.0%` / `0.00` / `0.00` | `27-0-73` (`27.0%`, R17.5, F0%) | `59-1-40` (`59.5%`, R17.2, F0%) | `14-0-86` \| `14.0%` `[8.5, 22.1]` | `17.6` / `64.0%` / `5.0%` \| `0.0%` / `0.00` / `0.00` |
| `r12_s1` *(baseline)* | `170-0-230` \| `42.50%` `[37.75, 47.39]` | `13.39` / `0.0%` / `0.0%` \| `13.0%` / `0.00` / `0.00` | `4-0-96` (`4.0%`, R14.0, F4%) | `33-0-67` (`33.0%`, R13.7, F8%) | `4-0-96` \| `4.0%` `[1.6, 9.8]` | `14.6` / `9.0%` / `3.0%` \| `10.0%` / `0.00` / `0.00` |
| `r11_g1_s2` *(End supp)* | `384-0-16` \| `96.00%` `[93.60, 97.52]` | `15.68` / `13.0%` / `0.0%` \| `0.0%` / `0.00` / `0.00` | `0-0-100` (`0.0%`, R14.2, F0%) | `2-0-98` (`2.0%`, R14.0, F0%) | `1-0-99` \| `1.0%` `[0.2, 5.5]` | `15.0` / `2.0%` / `0.0%` \| `0.0%` / `0.00` / `0.00` |
| **Post-Main `deploy_minimax`** | `83.27%` *(weighted)* | — | `42.53%` | `48.53%` | `42.07%` *(weighted)* | — |
| **End `deploy_minimax`** | `89.03%` *(weighted)* | — | `8.29%` | `19.77%` | `7.93%` *(weighted)* | — |

- **Massive 4-Bug-Fixed `DfaRef` Breakthrough + First Organic Farm Signal:** Fixing the 4 `DfaRef` bugs cratered `r12_s2` from `96.0% -> 14.0%` on held-out `battle_park` and `r12_s1` from `92.0% -> 4.0%`. **`r13_s1_gen`** adapted cleanly to **`100.0%` Offside, `97.0%` `concrete_alley`, `98.0%` `water_hazard`, and `92.0%` strictly held-out `battle_park` (`+78.0 pp` over `r12_s2`!)**. Crucially, on the 3 non-Offside macro maps (`R18+ = 92%–98%`), `r13_s1_gen` organically placed Banana Farms in **`77.0%–87.0%` of games** (vs `0.0%` for `r12_s2`!), though upgraded farming remains embryonic (`UpgFP1 = 0.03–0.10`, `Max 2-0+ = 0.00–0.01`, still mostly `0-0` farms rather than `2-0` Plantation scaling).

---

## Dimension 4 — Held-Out R16–R28 Late-Game Forks (`400` Mirrored Games Each)

*Protocol: `200` stratified snapshots from strictly held-out `data/fork_archives/offside_v2026_4_r16_28_eval.btdbarch` × 2 seats = `400` games/opponent, paired-snapshot bootstrap 95% CI.*

| Model | vs `c3_t256_fork25` (V4) `W-D-L` \| Score [95% CI] | AvgR \| SMFC/g \| GZ/g | vs `v5_randlock_anchor` (V5) `W-D-L` \| Score [95% CI] | AvgR \| SMFC/g \| GZ/g |
| :--- | :---: | :---: | :---: | :---: |
| **`r13_s1_gen`** | **`309-0-91` \| `77.25%`** `[73.00, 81.25]` | `24.70` \| **`5.08`** \| `0.12` | **`191-0-209` \| `47.75%`** `[42.75, 52.75]` | `27.09` \| **`9.40`** \| `0.12` |
| `r12_s1` *(baseline)* | `291-0-109` \| `72.75%` `[68.25, 77.00]` | `24.34` \| `4.19` \| `0.08` | `158-0-242` \| `39.50%` `[34.50, 44.50]` | `25.55` \| `5.85` \| `0.08` |
| `exp_r13_self` *(R13 exp)* | `283-0-117` \| `70.75%` `[66.50, 75.00]` | `24.52` \| `4.00` \| `0.17` | `157-0-243` \| `39.25%` `[34.50, 44.00]` | `26.21` \| `6.04` \| `0.12` |
| `r12_s2` *(baseline)* | `272-0-128` \| `68.00%` `[63.50, 72.50]` | `23.77` \| `3.37` \| `0.12` | `172-0-228` \| `43.00%` `[38.00, 48.00]` | `24.03` \| `3.51` \| `0.10` |
| **`r13_s2_jugg`** | `246-1-153` \| `61.62%` `[56.75, 66.50]` | `23.64` \| `3.11` \| `0.06` | `144-0-256` \| `36.00%` `[31.50, 40.75]` | `23.98` \| `3.56` \| `0.06` |
| **`r13_s3_tempo`** | `245-1-154` \| `61.38%` `[56.50, 66.00]` | `23.52` \| `2.87` \| `0.13` | `176-0-224` \| `44.00%` `[39.00, 48.75]` | `23.64` \| `3.14` \| `0.10` |
| `exp_r13_cross` *(R13 exp)* | `239-1-160` \| `59.88%` `[54.87, 65.00]` | `22.79` \| `2.03` \| `0.02` | `151-2-247` \| `38.00%` `[33.00, 43.25]` | `23.22` \| `2.35` \| `0.02` |
| `r11_g1_s2` *(End supp)* | `211-1-188` \| `52.88%` `[47.88, 57.88]` | `24.34` \| `3.63` \| `0.12` | `103-0-297` \| `25.75%` `[21.25, 30.50]` | `24.43` \| `4.16` \| `0.11` |
| **Post-Main `deploy_minimax`** | **`70.56%`** *(weighted)* | — | **`41.32%`** *(weighted)* | — |
| **End `deploy_minimax`** | `59.42%` *(weighted)* | — | `35.27%` *(weighted)* | — |

- `r13_s1_gen` pushed both held-out fork benchmarks to **new all-time highs** (`77.25%` vs V4 `c3_t256_fork25`, `+9.25 pp` over `r12_s2`; `47.75%` vs `v5_randlock_anchor`, `+4.75 pp`, with 95% CI straddling `50%` and `SMFC/g` surging to **`9.40/g`** at AvgR `27.09`), while `GZ/g` remained flat (`0.12/g`). Even the 5%-fork specialists (`r13_s2_jugg`, `r13_s3_tempo`) held `61.4%–61.6%` vs V4 and `36.0%–44.0%` vs `v5_randlock_anchor`.

---

## Dimension 5 — Offside 10-Bot Gauntlet (`2,000`g) & Strictly Held-Out 3-V4 Suite + `baked_W` Canary (`400`g Each)

### 5a. Offside 10-Bot Gauntlet (`200`g × 10 Bots = `2,000`g/Model)

| Model | Macro WR% [95% Wilson CI] | Total `W-D-L` | Worst Bot (WR%) | Best Bot (WR%) | AvgR | R18+% | R20+% | Max 2-0+ | UpgFP1 |
| :--- | :---: | :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`r13_s3_tempo`** | **`99.70%`** `[99.35, 99.86]` | **`1994-0-6`** | `GreedyBot` (`97.5%`) | `Grandmaster` (`100.0%`) | `14.51` | `33.65%` | `0.00%` | `0.000` | `0.000` |
| `r12_s2` *(baseline)* | `99.45%` `[99.02, 99.69]` | `1989-0-11` | `GreedyBot` (`96.5%`) | `ProFarm` (`100.0%`) | `14.93` | `33.75%` | `0.30%` | `0.000` | `0.000` |
| **`r13_s2_jugg`** | **`99.35%`** `[98.89, 99.62]` | `1987-0-13` | `GreedyBot` (`97.5%`) | `ProFarm` (`100.0%`) | `15.52` | `42.90%` | `0.95%` | `0.000` | `0.000` |
| **`r13_s1_gen`** | **`99.30%`** `[98.83, 99.58]` | `1986-0-14` | `GreedyBot` (`95.5%`) | `Grandmaster` (`100.0%`) | `13.58` | `15.95%` | `0.30%` | `0.000` | `0.000` |
| `r12_s1` *(baseline)* | `98.95%` `[98.40, 99.31]` | `1979-0-21` | `NIV` (`96.0%`) | `NFM` (`100.0%`) | `14.26` | `27.05%` | `0.00%` | `0.000` | `0.001` |
| `r11_g1_s2` *(End supp)* | `98.45%` `[97.81, 98.91]` | `1969-0-31` | `CBM` (`92.5%`) | `ProFarm` (`100.0%`) | `11.90` | `0.20%` | `0.00%` | `0.000` | `0.000` |
| `exp_r13_cross` *(R13 exp)* | `92.80%` `[91.58, 93.85]` | `1855-2-143` | `NIV` (`78.5%`) | `CBM` (`98.5%`) | `15.74` | `45.70%` | `3.25%` | `0.001` | `0.001` |
| `exp_r13_self` *(R13 exp)* | `91.40%` `[90.09, 92.55]` | `1828-0-172` | `GreedyBot` (`53.5%`) | `NFM` (`100.0%`) | `15.53` | `41.65%` | `1.60%` | `0.000` | `0.001` |
| **Post-Main `deploy_minimax`** | **`99.22%`** *(weighted)* | — | — | — | — | — | — | — | — |
| **End `deploy_minimax`** | **`99.03%`** *(weighted)* | — | — | — | — | — | — | — | — |

### 5b. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (`400`g Mirrored Each, Offside)

| Model | **3-HO V4 Mean** | vs `c3_t128_fork25` (`W-D-L`, [95% CI]) | vs `c3_post_e2_cross_t128` (`W-D-L`, [95% CI]) | vs `s1_stage2_unlocked` (`W-D-L`, [95% CI]) | vs **`baked_W` Canary** (`W-D-L`, [95% CI]) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| **`r13_s1_gen`** | **`96.75%`** | `93.75%` (`375-0-25`, `[90.9, 95.7]`) | **`98.75%`** (`395-0-5`, `[97.1, 99.5]`) | **`97.75%`** (`391-0-9`, `[95.8, 98.8]`) | **`100.0%`** (`400-0-0`, `[99.0, 100.0]`) |
| `r12_s2` *(baseline)* | `96.58%` | `94.50%` (`378-0-22`, `[91.8, 96.3]`) | `98.25%` (`393-0-7`, `[96.4, 99.2]`) | `97.00%` (`388-0-12`, `[94.8, 98.3]`) | `100.0%` (`400-0-0`, `[99.0, 100.0]`) |
| `exp_r13_self` *(R13 exp)* | `93.88%` | **`96.25%`** (`385-0-15`, `[93.9, 97.7]`) | `97.12%` (`388-1-11`, `[95.0, 98.4]`) | `88.25%` (`352-2-46`, `[84.7, 91.0]`) | `100.0%` (`400-0-0`, `[99.0, 100.0]`) |
| `r12_s1` *(baseline)* | `93.33%` | `88.25%` (`353-0-47`, `[84.7, 91.0]`) | `96.50%` (`386-0-14`, `[94.2, 97.9]`) | `95.25%` (`381-0-19`, `[92.7, 96.9]`) | `100.0%` (`400-0-0`, `[99.0, 100.0]`) |
| `r11_g1_s2` *(End supp)* | `91.00%` | `84.00%` (`336-0-64`, `[80.1, 87.3]`) | `92.25%` (`369-0-31`, `[89.2, 94.5]`) | `96.75%` (`387-0-13`, `[94.5, 98.1]`) | `100.0%` (`400-0-0`, `[99.0, 100.0]`) |
| **`r13_s3_tempo`** | `86.42%` | `77.75%` (`311-0-89`, `[73.4, 81.6]`) | **`99.50%`** (`398-0-2`, `[98.2, 99.9]`) | `82.00%` (`328-0-72`, `[77.9, 85.5]`) | **`100.0%`** (`400-0-0`, `[99.0, 100.0]`) |
| **`r13_s2_jugg`** | `85.67%` | `79.38%` (`317-1-82`, `[75.1, 83.1]`) | `94.62%` (`378-1-21`, `[92.0, 96.4]`) | `83.00%` (`332-0-68`, `[79.0, 86.4]`) | **`100.0%`** (`400-0-0`, `[99.0, 100.0]`) |
| `exp_r13_cross` *(R13 exp)* | `77.25%` | `66.88%` (`267-1-132`, `[62.1, 71.3]`) | `80.88%` (`323-1-76`, `[76.7, 84.4]`) | `84.00%` (`335-2-63`, `[80.1, 87.3]`) | `99.50%` (`398-0-2`, `[98.2, 99.9]`) |
| **Post-Main `deploy_minimax`** | **`91.94%`** | — | — | — | **`100.0%`** |
| **End `deploy_minimax`** | `89.52%` | — | — | — | **`100.0%`** |

---

## Dimension 6 — Brutally Honest Synthesis & Concrete R14 (Gen 5) Next Steps

1. **What Actually Worked in R13 (Major Real Gains):**
   - **Orthogonal Multi-Basin Portfolio Architecture Works:** Seeding 3 structurally distinct mains (`r13_s1_gen`, `r13_s2_jugg`, `r13_s3_tempo`) achieved our **first-ever `50.00%` exact zero-exploitability Post-Main `deploy_minimax` (`eff_supp = 2.972`)**, completely eliminated the R12 `exp_r12_cross` R11-TB-bait blind spot (**`20/20` `4-2` Juggernauts, `0/20` cooldown deaths, `99.62%` over 400g**), slowed fresh `85.2M` exploiter breakthrough by **3.3×–3.7×** (`sust2_upd_to_90: 70 -> 230/260`), and slashed **Post-Admission End `deploy_minimax` by `-20.09 pp` (`98.44% -> 78.35%`, `eff_supp = 2.626`)**.
   - **4-Bug-Fixed `DfaRef` Drove Real Macro Adaptation:** `r13_s1_gen` jumped **`+78.0 pp`** over `r12_s2` on strictly held-out `battle_park` (`14.0% -> 92.0%`), achieved all-time highs on held-out R16–R28 forks (`77.25%` vs V4 / `47.75%` vs `v5_randlock_anchor`, `SMFC 9.40/g`) and 3-HO V4 (`96.75%`), and triggered the **first organic R1 farm placement (`77%–87%` Farm% on non-Offside macro maps)**.
2. **What Still Failed (Honest Gaps):**
   - **Fresh `85.2M` Exploitability Still Fails (`90.09%` / `99.29%` vs `<= 78%` / `<= 68%`):** `exp_r13_cross` (R16–R18 mid/late timing initialized from `r13_s2_jugg`) still swept all 3 R13 mains `92.5%–99.9%` simultaneously, while `exp_r13_self` hit `90.09%` by exploiting `r13_s2_jugg` (`98.5%`) and `r12_s1` (`99.5%`). Crucially, both are strongly counterable in-pool (`r13_s3_tempo` holds `exp_r13_self` to `65.6%`; `r11_g1_s2` holds `exp_r13_cross` to `57.8%`; `exp_r13_self` beats `exp_r13_cross` `84.5%`).
   - **`bloon_circles` (`18.0%` vs `>= 40%`) & OOD9 (`84.11%` vs `>= 88–90%`):** Loop-map exposure (`vortex`, `marsh`) moved `bloon_circles` `+16 pp` (`2% -> 18%`), but `r13_s1_gen` still loses `96%` of `Grandmaster` games on `bloon_circles` and gave back `-20 pp` on `hydro_dam PF`. Adding `yellow_brick_road` / `shapes` (already cached in `data/oracle_cache/` and strictly disjoint from OOD9!) and inspecting `bloon_circles` death rounds is required to cross `>= 40%` on `bloon_circles` and `>= 88%` OOD9.
   - **No Upgraded R1 Farming (`Max 2-0+ = 0.01`) & Flat Fork `GZ/g` (`0.12/g`):** Even with `87%` `0-0` Farm placement on `battle_park`, `r13_s1_gen` still beats 4-bug-fixed `DfaRef` on R18 without upgrading farms to `2-0`, and R16–R28 forks still resolve via `SMFC` (`9.40/g`) rather than `GZ` (`0.12/g`).
3. **Next Step (R14 / Gen 5):**
   - Retain `r13_s1_gen`, `r13_s2_jugg`, `r13_s3_tempo`, `r11_g1_s2`, `r12_s1` alongside newly admitted `exp_r13_self` and `exp_r13_cross` (giving both high QRE mass!) and train 3 orthogonal Gen-5 mains — including a `r13_s3_tempo` / `exp_r13_self` hybrid main and a `r13_s2_jugg` / `exp_r13_cross` counter-Jugg main — to push Post-Admission End `deploy_minimax` below `65%` and fresh `85.2M` exploitability below the `78%` Gen-4 / `68%` release gates.

---

## Saved Artifacts & Raw JSONs

- **Setup & Pre-Main QRE:** `logs/r13_orthogonal/seed_manifest.json`, `payoff_cache.json`, `pre_main_dfa_ref_10seeds.json`, `payoff_pre_main.json`, `train_meta_pre_main.json`
- **Stage 1 Mains:** `logs/r13_orthogonal/stage1_mains_summary.json`, `r13_s1_gen.log`, `r13_s2_jugg.log`, `r13_s3_tempo.log`, `checkpoints_r13_orthogonal/{r13_s1_gen,r13_s2_jugg,r13_s3_tempo}/latest.pt`
- **Stage 2 Vetting, Post-Main `deploy_minimax` & Forensics:** `logs/r13_orthogonal/stage2_summary.json`, `payoff_post_main_deploy_minimax.json`, `forensic_r13_s2_jugg_vs_exp_r12_cross_20g.json`, `vetting/*`, `pair_evals/*`
- **Stage 3 Dual-Basin Exploiters & End `deploy_minimax`:** `logs/r13_orthogonal/stage3_summary.json`, `payoff_end_deploy_minimax.json`, `exp_r13_self.log`, `exp_r13_cross.log`, `exp_evals/*`, `checkpoints_r13_orthogonal/{exp_r13_self,exp_r13_cross}/latest.pt`
- **Stage 4 6-Dimension Audit:** `logs/r13_orthogonal/audit/audit_summary.json`, `audit_{r13_s1_gen,r13_s2_jugg,r13_s3_tempo,exp_r13_self,exp_r13_cross}.json`, `audit_prior_{r12_s2,r12_s1,r11_g1_s2}.json`, `gauntlet_*.json`, `v4_suite_*.json`.
