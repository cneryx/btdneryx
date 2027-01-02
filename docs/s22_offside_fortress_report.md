# Wave-3 `s22_offside_fortress` — Offside Fortress Certification Report

- **Timestamp (UTC):** `2027-01-02T15:59:28Z`
- **Warm-Start Init Checkpoint:** `C:\Users\Chris\.t3\projects\btdneryx\checkpoints_s21_offside\main_s21_offside.pt`
- **Promoted Checkpoint:** `C:\Users\Chris\.t3\projects\btdneryx\checkpoints_s22_offside\main_s22_offside.pt` (selected iterate: **`u250`**)
- **Summary JSON:** `C:\Users\Chris\.t3\projects\btdneryx\logs\s22_offside_fortress\summary.json`
- **Optional Red-Team Executed:** `False` (Portfolio v3 runs fresh 500u mode=0 red-teams)

---

## 1. Scientific Goal & `pool_s22_offside` Composition

- **Root Cause Addressed (Portfolio v2 `HOLD_V1`):** `rt_v2_off_s2_cross` (`u500`, R13-16 cross-rush) broke through all 3 Offside route members (`s21_offside 90.0%`, `s16 82.5%`, `s18 81.5%`), and `rt_v2_off_s3_rush` reached `80.5%` vs `s21_offside`.
- **Training:** `100%` Offside (`data/maps/offside.toml`), `mode=35`, `N=256`, `T=256`, `max_ticks=42000`, `updates=350`, `save_every=50`, `seed=225001`.
- **Pure RL Invariants:** `--sim2real --shaping 0.0 --kl-anchor-coef 0.0 --wait1-only --disable-reserve --no-dual-selfplay`, `forbid_subbrf_farm_p2 = False`.
- **Search v8:** `every=12`, `12 SP + 12 PFSP = 24` Offside roots (`--search-max-per-map 12`), `K=8`, `R=8`, `H=144`.
- **Pool Size:** `47` Offside opponents (`single_cap=0.22`, `min_floor=0.005`), with `57.0%` pinned to the 6 Portfolio-v2 & `s21` Offside breakers:
  - `rt_v2_off_s2_cross: 0.18`, `rt_v2_off_s3_rush: 0.12`, `rt_s21_off_s2_cross: 0.08`, `rt_v2_off_s1_main: 0.08`, `rt_s21_off_s1_main: 0.06`, `rt_s21_off_s3_rush: 0.05`

### Step 1 Search Telemetry

- **Search Rounds:** `29` | **Mean Roots/Round:** `24.0` (SP `12.0`, PFSP `12.0`) | **NaN Lines:** `0`
- **Q-Spread Mean / Max:** `0.07033` / `0.6538` | **KL:** `0.06987 -> 0.06648` (`4.86%`) | **PtrKL:** `0.04459 -> 0.04203` (`5.74%`)

---

## 2. Step 2 — Iterate Selection (`{u250, u300, u350}`) on Offside Full + Top-12 Frozen Breakers

| Iterate | DfaRef | R13P | M2 Macro | M4 Mean | M4 Worst | M5 | `rt_v2_s2_cross` | `rt_v2_s3_rush` | Top-12 Worst WR | Top-12 Mean WR | Selected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `u250` | 99.25% | 99.75% | 99.55% | 96.66% | 90.38% | 3/3 | 25.50% | 4.50% | 52.25% (`rt_s21_off_s1_main`) | 34.77% | **YES** |
| `u300` | 99.25% | 99.75% | 99.65% | 96.59% | 85.75% | 3/3 | 15.50% | 2.50% | 62.00% (`main_s21_offside_snap`) | 37.94% |  |
| `u350` | 99.50% | 100.00% | 99.85% | 97.33% | 92.75% | 3/3 | 14.00% | 6.00% | 54.00% (`rt_s21_off_s1_main`) | 35.35% |  |

### Promoted `u250` (`main_s22_offside.pt`) vs Top-12 Frozen Breakers (`200g` Mirrored @ `42k`)

| Frozen Breaker | Breaker WR vs `main_s22_offside` | W-D-L | Seat Skew | Avg Round |
|---|---:|---:|---:|---:|
| `rt_v2_off_s2_cross` | **25.50%** | `51-0-149` | -1.00 pp | 16.44 |
| `rt_v2_off_s3_rush` | **4.50%** | `9-0-191` | -3.00 pp | 18.43 |
| `rt_v2_off_s1_main` | **36.00%** | `72-0-128` | -4.00 pp | 39.42 |
| `rt_s21_off_s2_cross` | **31.50%** | `63-0-137` | -3.00 pp | 23.68 |
| `rt_s21_off_s1_main` | **52.25%** | `104-1-95` | +7.50 pp | 38.55 |
| `rt_s21_off_s3_rush` | **22.50%** | `45-0-155` | +1.00 pp | 13.96 |
| `audit_s1_main_s17` | **47.50%** | `95-0-105` | +11.00 pp | 37.16 |
| `redteam_off100_s3_rush_s20` | **24.50%** | `49-0-151` | +9.00 pp | 15.13 |
| `main_s16_search_v4_snap` | **51.25%** | `102-1-97` | +1.50 pp | 39.51 |
| `main_s18_search_v6_snap` | **40.00%** | `80-0-120` | +4.00 pp | 38.10 |
| `main_s19_search_v7_snap` | **35.00%** | `70-0-130` | -10.00 pp | 38.12 |
| `main_s21_offside_snap` | **46.75%** | `93-1-106` | -1.50 pp | 39.30 |

---

## 3. Step 3 — Critic Diagnostics (`A_pre20`, `R7`) & Disk Hygiene

- **`main_s22_offside` `A_pre20` dV_net (`0-0 -> 0-1`):** `-0.000302` (`<= 0`: **True**)
- **`main_s22_offside` `R7` dV_net (`0-0 -> 0-1`):** `-0.000339` (`<= 0`: **True**)
- **Disk Cleanup:** pruned `8` intermediate file(s) (`0.816 GB` reclaimed); C: free `61.15 GB`.
