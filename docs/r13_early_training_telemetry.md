# R13 Early Training Telemetry Audit (`r13_s1_gen` & `r13_s2_jugg`)

- **Scope:** Read-only early audit of pre-main Stage 0 baseline (`train_meta_pre_main.json`, `pre_main_dfa_ref_10seeds.json`) and the two completed R13 Stage 1 mains (`r13_s1_gen`, `r13_s2_jugg`) over U1–U1000 (`checkpoints_r13_orthogonal/*/train_metrics.jsonl`, `logs/r13_orthogonal/*.log`).
- **Physics / Mask Provenance:** `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity`, `v5-mask-2026.5-tgt1.5s-ace2s-24sends`, `V5_OBS_DIM=1102`, `V5_NUM_TYPES=52`.

---

## 1. Stage 0 Startup PFSP Slot Fix Verification

The Stage 0 PFSP startup slot fix worked cleanly on **both** mains — neither run played dead `v3_s1_u300` or any unseeded placeholder on U1:

- **`r13_s1_gen`:**
  `[V5-PFSP] Startup slots: slot0=exp_r12_cross(36.3%, envs=151), slot1=exp_g2end_cross(23.8%, envs=99)` (`pfsp=250`, `sp=44`, `v4=41`)
- **`r13_s2_jugg`:**
  `[V5-PFSP] Startup slots: slot0=exp_r12_cross(36.3%, envs=174), slot1=exp_g2end_cross(23.8%, envs=114)` (`pfsp=288`, `sp=32`, `v4=0`)

Both initialized directly to the top two `neural_only_qre` (`tau=0.08`, 3% exploiter floor) opponents from [train_meta_pre_main.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r13_orthogonal/train_meta_pre_main.json): `exp_r12_cross` (`36.27%`), `exp_g2end_cross` (`23.78%`), `exp_r12_self` (`18.24%`), `exp_r11_g2_self` (`6.28%`), `exp_g2end_self` (`5.41%`), `r12_s2` (`4.05%`), `r12_s1` (`3.06%`), and `r11_*` (`0.97%` each). U10 `v5_pfsp` counts confirm that the first completed episodes were exclusively against `exp_r12_cross`, `exp_g2end_cross`, and `exp_r12_self`.

---

## 2. Pre-Main 10-Seed Baseline (`train_meta_pre_main.json` & `pre_main_dfa_ref_10seeds.json`)

- **Pre-main meta structure (`N=400`/pair on `offside.toml`):**
  - **Exact Nash LP:** 100% exploiter support (`exp_g2end_cross 39.7%`, `exp_r12_cross 39.1%`, `exp_r12_self 21.2%`; `eff_support=2.81`).
  - **Neural-only QRE (`tau=0.08`):** `exploitability=5.04%`, `eff_support=3.98`, dominated by `exp_r12_cross` (`38.0%`), `exp_g2end_cross` (`25.0%`), and `exp_r12_self` (`18.9%`).
  - **Deploy-Minimax over mains:** `r12_s1` (`98.8%`) + `r11_g2_s2` (`1.2%`) suffered **`98.76%` worst-case attacker WR** (`exp_r12_cross` and `exp_g2end_self`), illustrating severe pre-R13 exploitability.
- **Init-checkpoint baselines (Offside H2H & `DfaReferenceBot` `N=400`):**

| Init Checkpoint (Target Main) | vs `DfaRef` (Avg R) | vs `exp_r12_cross` | vs `exp_r12_self` | vs `exp_g2end_cross` | vs `exp_g2end_self` | vs `exp_r11_g2_self` | vs `r12_s2` | vs `r12_s1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r12_s2` → **`r13_s1_gen`** | **93.6%** (R17.1) | 0.8% | 5.2% | 98.5% | 29.6% | 75.4% | — | 81.2% |
| `exp_g2end_cross` → **`r13_s2_jugg`** | **63.2%** (R15.8) | 73.4% | 6.9% | — | 69.1% | 99.5% | 1.5% | 0.6% |

The two starting points have sharply orthogonal vulnerabilities (`r12_s2` loses hard to `exp_r12_cross`/`exp_r12_self`/`exp_g2end_self`; `exp_g2end_cross` beats `exp_r12_cross` and `exp_g2end_self` but loses hard to `exp_r12_self`, `r12_s2`, and `r12_s1`).

---

## 3. Training Trajectories (U10 → U1000)

### 3.1 `r13_s1_gen` (Multi-Map `M=30`, init `r12_s2`, `league_frac=0.85`, `v4_league_frac=0.08`, `fork_prob=0.15`)

Map pool: `14x offside`, `2x vortex`, `2x marsh`, plus `12` unique maps (`mondrian`, `in_ruins`, `inlets`, `area_52`, `concrete_alley`, `race_track`, `battle_sands`, `water_hazard`, `roadblock`, `lily_pads`, `dreadbloon`, `circuit_board`).
Final cumulative tally: `W/D/L = 334,797 / 827 / 78,189` (**`0.20%` draws**), `wall=2011.7s`.

| Update | WR% (`n=500`) | AvgR | `H(t/ptr/p1)` | `W(1/4/12)%` | `dt_m` | `F=` | `Tgt` | `Ace` | `vf` / `kl` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| U10 | 66.4% | 15.66 | 1.46 / 0.21 / 1.19 | 7 / 19 / 16 | 2.76 | 2 | 22,186 | 88 | 0.340 / 0.0019 |
| U100 | 85.1% | 15.61 | 1.51 / 0.20 / 1.22 | 13 / 16 / 17 | 2.59 | 0 | 22,395 | 100 | 0.354 / 0.0020 |
| U200 | 65.8% | 16.33 | 1.45 / 0.18 / 1.15 | 9 / 21 / 13 | 2.60 | 3 | 22,824 | 198 | 0.457 / 0.0013 |
| U400 | 79.7% | 16.62 | 1.45 / 0.20 / 1.29 | 11 / 18 / 15 | 2.60 | 16 | 23,042 | 190 | 0.365 / 0.0016 |
| U500 | 83.0% | 15.92 | 1.44 / 0.15 / 1.18 | 18 / 13 / 15 | 2.52 | 51 | 20,518 | 240 | 0.260 / 0.0010 |
| U600 | 88.0% | 15.34 | 1.42 / 0.14 / 1.18 | 19 / 19 / 11 | 2.40 | 22 | 20,242 | 169 | 0.253 / 0.0013 |
| U700 | 90.1% | 16.24 | 1.44 / 0.17 / 1.28 | 14 / 20 / 12 | 2.45 | 79 | 18,153 | 120 | 0.242 / 0.0008 |
| U800 | 81.6% | 15.83 | 1.47 / 0.12 / 1.13 | 18 / 18 / 11 | 2.41 | 35 | 16,105 | 77 | 0.319 / 0.0004 |
| U900 | 89.8% | 15.94 | 1.42 / 0.13 / 1.22 | 10 / 18 / 12 | 2.46 | 33 | 18,906 | 115 | 0.164 / 0.0004 |
| U1000 | 86.4% | 16.06 | 1.39 / 0.13 / 1.17 | 9 / 25 / 11 | 2.51 | 83 | 17,875 | 108 | 0.192 / 0.0003 |

- **Phase Averages:**
  - `U10–100`: mean WR **`70.4%`** (min `59.7%`, max `85.1%`), `AvgR=15.84`, `dt_m=2.76`, `F_avg=0.5` (max `3`), `Tgt=22,219`, `Ace=113`.
  - `U400–600`: mean WR **`83.6%`**, `AvgR=15.94`, `dt_m=2.41`, `F_avg=27.0` (max `51`), `Tgt=21,271`, `Ace=194`.
  - `U800–1000`: mean WR **`87.0%`** (min `78.9%`, max `92.0%`), `AvgR=15.85`, `dt_m=2.48`, `F_avg=53.9` (max `91`), `Tgt=17,326`, `Ace=120`.
- **Behavioral notes:**
  - Entropy annealed smoothly (`1.46/0.21/1.19` → `1.39/0.13/1.17`) with tiny late KL (`0.0003`) and falling value loss (`0.34 → 0.19`).
  - `F=` (farm placements per update) rose organically from ~0 in U1–U300 to `53.9`/upd (`max=91`, `83` at U1000 — roughly `0.13–0.20` farm placements/game across the 30-map pool). `Tgt` micro trimmed ~22% (`22.2k → 17.3k`) while `Ace` micro stayed active (`~120`/upd).
  - Wait distribution tightened from `W12=16–20%` early (`dt_m=2.76–3.09`) to `W4`-dominant `9/25/11%` (`dt_m=2.51`).

#### V4-PFSP Breakdown (`r13_s1_gen`, `v4_league_frac=0.08`, cumulative at U1000)

| V4 Opponent | Final EMA WR% | Cum WR% (`n`) | `r1` WR% (`n`) | `fk` WR% (`n`) | Final Sampling Prob |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `s2_stage2_unlocked` | 97.6% | 96.1% (`3,280`) | **98.3%** (`2,783`) | 83.7% (`497`) | 20.0% |
| `exp_v4_vs_v5_3c` | 96.3% | 95.8% (`3,312`) | **97.1%** (`2,812`) | 88.4% (`500`) | 20.0% |
| `c3_t256_fork25` | 95.3% | 92.1% (`4,395`) | **95.8%** (`3,788`) | **69.2%** (`607`) | 20.0% |
| `exp_macro` | 94.6% | 93.5% (`3,690`) | **94.1%** (`3,107`) | 90.5% (`583`) | 20.0% |
| `v4_macro_v1` | 94.3% | 91.3% (`4,688`) | **92.5%** (`3,992`) | 84.8% (`696`) | 20.0% |

All 5 V4 opponents converged to uniform `20.0%` PFSP probabilities by U700+ with `94.3%–97.6%` final EMA WR and `92.5%–98.3%` R1 WR. The only notable residual gap is late-game forks vs `c3_t256_fork25` (`fk=69.2%`).

---

### 3.2 `r13_s2_jugg` (Offside 4-2 Juggernaut, init `exp_g2end_cross`, `league_frac=0.90`, `v4_league_frac=0.0`, `fork_prob=0.05`)

Map pool: `27x offside`, `1x marsh`, `1x inlets`, `1x battle_sands` (90% Offside).
Final cumulative tally: `W/D/L = 332,434 / 44,544 / 46,105` (**`10.53%` draws** — 53x higher than `r13_s1_gen`!), `wall=1597.0s`.

| Update | WR% (`n=500`) | AvgR | `H(t/ptr/p1)` | `W(1/4/12)%` | `dt_m` | `F=` | `Tgt` | `Ace` | `vf` / `kl` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| U10 | 82.1% | 16.42 | 1.63 / 0.21 / 1.48 | 14 / 21 / 14 | 2.60 | 4 | 21,964 | 42 | 0.434 / 0.0022 |
| U100 | 71.4% | 16.18 | 1.69 / 0.21 / 1.35 | 12 / 21 / 12 | 2.50 | 0 | 21,390 | 53 | 0.420 / 0.0015 |
| U200 | 92.3% | 15.97 | 1.76 / 0.27 / 1.50 | 12 / 15 / 19 | 2.86 | 0 | 18,794 | 29 | 0.232 / 0.0017 |
| U400 | 92.1% | 16.06 | 1.75 / 0.31 / 1.63 | 13 / 24 / 12 | 2.56 | 0 | 16,547 | 56 | 0.321 / 0.0017 |
| U500 | 80.8% | 15.63 | 1.77 / 0.33 / 1.78 | 8 / 17 / 20 | 2.87 | 1 | 17,589 | 32 | 0.384 / 0.0009 |
| U600 | 94.8% | 16.10 | 1.68 / 0.30 / 1.92 | 5 / 18 / 18 | 2.86 | 0 | 20,466 | 55 | 0.171 / 0.0010 |
| U700 | 92.8% | 16.10 | 1.60 / 0.29 / 1.67 | 6 / 18 / 20 | 3.00 | 0 | 18,148 | 62 | 0.184 / 0.0006 |
| U800 | 82.4% | 15.54 | 1.62 / 0.29 / 1.63 | 9 / 26 / 16 | 2.83 | 0 | 18,481 | 40 | 0.379 / 0.0004 |
| U900 | 93.7% | 13.45 | 1.61 / 0.23 / 1.22 | 8 / 22 / 16 | 2.78 | 0 | 17,177 | 52 | 0.128 / 0.0002 |
| U1000 | 79.5% | 15.84 | 1.60 / 0.28 / 1.43 | 10 / 15 / 22 | 3.01 | 0 | 14,929 | 22 | 0.365 / 0.0003 |

- **Phase Averages:**
  - `U10–100`: mean WR **`73.7%`** (min `51.3%`, max `85.0%`), `AvgR=15.43`, `dt_m=2.62`, `F_avg=0.6` (max `4`), `Tgt=21,093`, `Ace=34`.
  - `U400–600`: mean WR **`84.6%`** (min `73.7%`, max `94.8%`), `AvgR=15.51`, `dt_m=2.90`, `F_avg=0.1` (max `1`), `Tgt=17,087`, `Ace=41`.
  - `U800–1000`: mean WR **`84.7%`** (min `64.3%`, max `95.0%`), `AvgR=15.25`, `dt_m=2.83`, `F_avg=0.1` (max `1`), `Tgt=17,365`, `Ace=45`.
- **Behavioral notes:**
  - Pure no-farm Dart/Juggernaut line (`F=0` on almost every update, minimal `Ace=22–87`).
  - Markedly higher entropy (`H=1.60/0.28/1.43` vs `r13_s1_gen`'s `1.39/0.13/1.17`) and slower macro cadence (`W12=22%`, `dt_m=3.01` vs `W12=11%`, `dt_m=2.51`).
  - Periodic sharp WR troughs (`55.1%` at U350, `69.1%` at U850, `64.3%` at U960) align one-for-one with `r12_s1` rotating into an active PFSP slot (`4.2%–6.6%` WR in those windows); U1000 (`79.5%`) dipped when `r11_g2_s2` (`46.5%`) and `exp_g2end_cross` (`61.5%`) occupied the slots.

---

## 4. Per-Opponent V5-PFSP Win Rates (Exploit Closure & Orthogonality)

Incremental **late-window (`U800→U1000`)** WRs isolate final checkpoint strength from early learning-curve drag (cumulative `U1→U1000` totals shown alongside).

| Opponent (Nash PFSP `p`) | Pre-Main `r12_s2` | **`r13_s1_gen`** Cum (`n`) | **`r13_s1_gen`** U800–1000 (`r1`) | Pre-Main `exp_g2end_cross` | **`r13_s2_jugg`** Cum (`n`) | **`r13_s2_jugg`** U800–1000 (`r1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`exp_r12_cross`** (`36.3%`) | 0.8% | 80.6% (`50,449`) | **93.1%** (`94.9%`, `n=8,454`) | 73.4% | 94.6% (`53,255`) | **97.4%** (`99.1%`, `n=9,895`) |
| **`exp_g2end_cross`** (`23.8%`) | 98.5% | 91.4% (`48,527`) | **94.9%** (`98.0%`, `n=10,740`) | 50.0% | 57.3% (`39,715`) | **61.0%** (`60.6%`, `n=7,406`) |
| **`exp_r12_self`** (`18.2%`) | 5.2% | 58.7% (`38,927`) | **74.9%** (`76.1%`, `n=9,217`) | 6.9% | 76.8% (`38,126`) | **91.6%** (`94.0%`, `n=7,240`) |
| **`exp_r11_g2_self`** (`6.3%`) | 75.4% | 80.8% (`16,392`) | **91.7%** (`96.7%`, `n=2,728`) | 99.5% | 94.9% (`10,866`) | **96.1%** (`98.4%`, `n=2,702`) |
| **`exp_g2end_self`** (`5.4%`) | 29.6% | 92.6% (`11,311`) | **96.2%** (`98.5%`, `n=3,149`) | 69.1% | 93.4% (`11,032`) | **96.7%** (`99.2%`, `n=2,231`) |
| `r12_s2` (`4.1%`) | 50.0% | 61.5% (`8,055`) | **76.3%** (`78.9%`, `n=1,160`) | 1.5% | 44.2% (`9,789`) | **66.6%** (`67.9%`, `n=2,637`) |
| `r12_s1` (`3.1%`) | 81.2% | 72.6% (`4,776`) | **80.2%** (`84.6%`, `n=1,099`) | 0.6% | **4.2%** (`6,482`) | **5.7%** (`4.0%`, `n=1,746`) |
| `r11_g2_s2` (`1.0%`) | 61.6% | 79.7% (`2,669`) | — (`U200–500: 82.4%`) | 90.9% | 56.2% (`2,600`) | **46.5%** (`46.1%`, `n=711`) |

---

## 5. Key Takeaways & Watchlist for Post-Train Evaluation

1. **Massive Exploiter Closure on Both Mains:**
   - `r13_s1_gen` closed every R12 exploiter hole from its `r12_s2` init: `exp_r12_cross` (`0.8% → 93.1%`), `exp_g2end_self` (`29.6% → 96.2%`), and `exp_r12_self` (`5.2% → 74.9%`, still climbing at U1000) while improving over its own parent (`76.3%` vs `r12_s2`) and maintaining `94.3%–97.6%` V4 EMA WR.
   - `r13_s2_jugg` turned `exp_r12_self` from `6.9%` into **`91.6%`** (`r1=94.0%`) and flipped `r12_s2` from `1.5%` into **`66.6%`**, while crushing `exp_r12_cross` (`97.4%`), `exp_g2end_self` (`96.7%`), and `exp_r11_g2_self` (`96.1%`).
2. **Clear Architectural/Strategic Orthogonality:**
   - `r13_s1_gen` dominates `r12_s1` (`80.2%`) and `exp_g2end_cross` (`94.9%`) with `0.20%` draws, tighter waits (`dt_m=2.51`), and emerging Farm/Ace usage; `exp_r12_self` (`74.9%`) is its toughest seed opponent.
   - `r13_s2_jugg` dominates `exp_r12_self` (`91.6%`) and `exp_r12_cross` (`97.4%`) with pure no-farm Juggernaut play, but retains a severe **`5.7%` blind spot vs `r12_s1`** (only `3.06%` PFSP weight → under-sampled) and regressed vs `r11_g2_s2` (`90.9% → 46.5%`).
3. **Audit Priorities Once Stage 1 Finishes:**
   - Run `scripts/forensics_matchup.py` on `r13_s2_jugg` vs `r12_s1` (diagnose the `5.7%` blind spot) and on `r13_s2_jugg` vs `exp_g2end_cross` (diagnose the `10.5%` draw rate — likely R18 simultaneous double-KO).
   - Run Offside-only `DfaReferenceBot` and 10-seed H2H evals on `r13_s1_gen` (since training WRs above are averaged across 30 maps, 47% Offside) and verify whether its late `F=54–83`/upd farming transfers to Offside or is map-specific.
   - Check `r13_s2_jugg` late-game fork fragility (`fk=43.6%–68.5%` across exploiters vs `r1=78.6%–97.1%`) given its `fork_prob=0.05` and zero V4 sparring.
