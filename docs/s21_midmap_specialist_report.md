# S21 Mid-Map Specialist Certification Report (`main_s21_midmap.pt`)

> Generated `2027-01-02T09:05:31Z` | Init: `C:\Users\Chris\.t3\projects\btdneryx\checkpoints_phase2_v6\main_s18_search_v6.pt` | Updates: `500u` (`mode=35`, `max_ticks=32000`, `H=144`, seed `225001`) | Synth Dual-Lane Maps: `True` | Total Wall: `6218.3s`

## 1. Executive Scorecard

| Gate / Target | Result | Target | Status |
|---|---:|---:|:---:|
| Crush `rt_default_s1_main` (`200g` Other-19 attacker WR) | **52.00%** (vs `64.85%` Portfolio v1) | `<= 42.0%` | **FAIL** |
| Fresh `500u` `mode=0` `rt_midmap_s1_main` (`Other-19` best) | **67.00%** (`u500`, `134-0-66`) | `<= 55.0%` | **FAIL** |
| Fresh `rt_midmap_s1_main` (`short_mid` / `mid_long` routes) | **74.17%** / **58.12%** | `<= 55.0%` both | **FAIL** |
| `TRAIN_R14` (`50g/map`) | **97.94%** (worst `lily_pads` `94.0%`) | `>= 99.2%` | **FAIL** |
| `OOD25` (`50g/map`, w/ `main_c8` `92%` on `indoor_pools`) | **97.32%** (native `96.96%`, `OOD24<21.8` `97.67%`) | `>= 99.0%` | **FAIL** |
| Search v8 & Stability (`NaN == 0`, KL drop) | `rounds=41`, `KL 0.1015->0.0978`, `NaNs=0` | `NaN == 0` | **PASS** |

## 2. Step 0 — Zero-Leakage Mid-Map Pool & Unified PFSP Priors

- **Training Map Pool:** `40` slots across `27` unique maps (`Other-19`=`32` slots w/ `2x` on 13 feast/weak maps + `POOL_RESERVE-6`=`6` + synthetic dual-AI-lane=`2`), **`0` OOD25 leakage**.
- **Sparring Pool (`pool_midmap_18/`):** `15` opponents (Exploiters `48.0%`, Champions `38.0%`, Rush Guards `14.0%`; optional `s20` included: `['audit_s1_main_s20', 'main_s20_search_v8']`).

## 3. Step 2 — Direct Mirrored H2H (`Other-19`, `short_mid`, `mid_long`)

| Matchup (A vs B) | Route / Maps | Games | W-D-L | A WR | Paired 95% CI | Seat Skew | Avg R |
|---|---|---:|---|---:|---|---:|---:|
| `rt_default_s1_main_vs_s21_other19` | `other19` | 200 | `104-0-96` | **52.00%** | `[45.00, 59.00]%` | `+8.00 pp` | 33.0 |
| `rt_default_s1_main_vs_s21_short_mid` | `short_mid` | 120 | `67-0-53` | **55.83%** | `[48.33, 63.33]%` | `-1.67 pp` | 25.9 |
| `rt_default_s1_main_vs_s21_mid_long` | `mid_long` | 160 | `91-0-69` | **56.88%** | `[48.75, 65.62]%` | `-1.25 pp` | 35.8 |
| `audit_s1_main_s19_vs_s21_other19` | `other19` | 200 | `87-0-113` | **43.50%** | `[36.00, 51.00]%` | `+15.00 pp` | 33.0 |
| `audit_s1_main_s18_vs_s21_other19` | `other19` | 120 | `61-1-58` | **51.25%** | `[41.25, 61.25]%` | `+5.83 pp` | 31.6 |
| `audit_s1_main_s20_vs_s21_other19` | `other19` | 200 | `96-0-104` | **48.00%** | `[41.50, 54.50]%` | `+10.00 pp` | 31.6 |
| `s21_vs_s16_other19` | `other19` | 200 | `115-0-85` | **57.50%** | `[49.50, 65.50]%` | `-1.00 pp` | 34.0 |
| `s21_vs_s16_short_mid` | `short_mid` | 120 | `65-0-55` | **54.17%** | `[45.83, 63.33]%` | `+5.00 pp` | 26.5 |
| `s21_vs_s16_mid_long` | `mid_long` | 160 | `85-0-75` | **53.12%** | `[45.00, 60.62]%` | `-6.25 pp` | 36.3 |
| `s21_vs_s17_other19` | `other19` | 200 | `113-0-87` | **56.50%** | `[49.00, 64.00]%` | `+1.00 pp` | 33.0 |
| `s21_vs_s17_short_mid` | `short_mid` | 120 | `53-0-67` | **44.17%** | `[35.00, 54.17]%` | `+1.67 pp` | 25.3 |
| `s21_vs_s17_mid_long` | `mid_long` | 160 | `77-0-83` | **48.12%** | `[40.00, 56.25]%` | `+18.75 pp` | 36.9 |
| `s21_vs_s18_other19` | `other19` | 200 | `125-0-75` | **62.50%** | `[55.00, 69.50]%` | `-1.00 pp` | 33.2 |
| `s21_vs_s18_short_mid` | `short_mid` | 120 | `62-0-58` | **51.67%** | `[42.50, 60.00]%` | `+3.33 pp` | 27.0 |
| `s21_vs_s18_mid_long` | `mid_long` | 160 | `93-0-67` | **58.12%** | `[50.62, 65.62]%` | `-11.25 pp` | 35.9 |
| `s21_vs_s19_other19` | `other19` | 200 | `113-1-86` | **56.75%** | `[49.50, 64.00]%` | `+7.50 pp` | 33.4 |
| `s21_vs_s19_short_mid` | `short_mid` | 120 | `69-0-51` | **57.50%** | `[48.31, 67.50]%` | `+15.00 pp` | 24.9 |
| `s21_vs_s19_mid_long` | `mid_long` | 160 | `95-0-65` | **59.38%** | `[51.25, 66.88]%` | `-13.75 pp` | 36.9 |
| `s21_vs_s20_other19` | `other19` | 200 | `113-0-87` | **56.50%** | `[50.00, 63.00]%` | `+3.00 pp` | 30.5 |
| `s21_vs_s20_short_mid` | `short_mid` | 120 | `64-0-56` | **53.33%** | `[44.17, 62.50]%` | `-6.67 pp` | 24.5 |
| `s21_vs_s20_mid_long` | `mid_long` | 160 | `92-2-66` | **58.12%** | `[50.94, 65.62]%` | `+8.75 pp` | 32.9 |

## 4. Step 3 — `TRAIN_R14` & `OOD25` Spotlight Breakdown

- **`TRAIN_R14`:** `97.94%` (worst `lily_pads` = `94.0%`)
- **`OOD25` Native:** `96.96%` (`OOD9` = `96.22%`, `OOD24` excl. `indoor_pools` = `97.54%`, `OOD24 < 21.8` = `97.67%`)
- **`OOD25` w/ `main_c8` (`92.0%`) on `indoor_pools`:** **`97.32%`**

| Spotlight OOD25 Map | Native `s21_midmap` WR |
|---|---:|
| `indoor_pools` | **83.0%** |
| `wizard_s_keep` | **91.0%** |
| `ink_blot` | **91.0%** |
| `the_rift` | **93.0%** |
| `leaky_pipes` | **98.0%** |
| `yin_yang` | **91.0%** |
| `hydro_dam` | **100.0%** |

## 5. Step 4 — Fresh `500u` `mode=0` Red-Team (`rt_midmap_s1_main`)

| Iterate / Route | Games | W-D-L | Attacker WR | Paired 95% CI | Wilson 95% CI | Seat Skew | Avg R |
|---|---:|---|---:|---|---|---:|---:|
| `Other-19` (`u100`) | 200 | `107-1-92` | **53.75%** | `[47.00, 60.75]%` | `[46.83, 60.52]%` | `+7.50 pp` | 32.1 |
| `Other-19` (`u200`) | 200 | `104-1-95` | **52.25%** | `[44.50, 59.75]%` | `[45.35, 59.06]%` | `-6.50 pp` | 33.0 |
| `Other-19` (`u300`) | 200 | `121-0-79` | **60.50%** | `[53.00, 68.00]%` | `[53.59, 67.02]%` | `-1.00 pp` | 32.5 |
| `Other-19` (`u400`) | 200 | `116-0-84` | **58.00%** | `[50.50, 65.50]%` | `[51.07, 64.63]%` | `-10.00 pp` | 32.2 |
| `Other-19` (`u500`) | 200 | `134-0-66` | **67.00%** | `[60.00, 74.00]%` | `[60.22, 73.14]%` | `+4.00 pp` | 31.8 |
| **`best.pt` on `short_mid`** | 120 | `89-0-31` | **74.17%** | `[65.83, 81.67]%` | `[65.67, 81.16]%` | `+1.67 pp` | 25.6 |
| **`best.pt` on `mid_long`** | 160 | `93-0-67` | **58.12%** | `[50.61, 65.62]%` | `[50.38, 65.49]%` | `-8.75 pp` | 34.9 |

## 6. Step 5 — Disk Hygiene

- Kept release checkpoint: `C:\Users\Chris\.t3\projects\btdneryx\checkpoints_s21_midmap\main_s21_midmap.pt` + best red-team attacker `C:\Users\Chris\.t3\projects\btdneryx\checkpoints_s21_midmap\rt_midmap_s1_main\best.pt`
- Pruned `13` intermediate files (`1.08 GB`); C: free `16.55 GB -> 66.20 GB`.
