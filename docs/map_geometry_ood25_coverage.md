# 66-Map Geometry, `OOD25` Coverage & Feature-Saturation Audit

**Timestamp (UTC):** `2026-12-27`  
**Execution Mode:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `RAYON_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`), 100% read-only on all code/config/tests  
**Authoritative Sources Audited:** [`rl/map_partitions.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/rl/map_partitions.py), [`rl/cand_map_summary.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/rl/cand_map_summary.py), [`crates/btdb-sim/src/obs.rs`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/obs.rs), [`crates/btdb-sim/src/map.rs`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/map.rs), [`crates/btdb-sim/src/placement_oracle.rs`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/placement_oracle.rs), [`scripts/run_r17_gen8.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_r17_gen8.py), [`scripts/run_r16_gen7.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_r16_gen7.py), `data/maps/*.toml`, [`logs/r16_gen7/audit/audit_r16_s1_gen.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r16_gen7/audit/audit_r16_s1_gen.json), and [`logs/r16_gen7/audit/audit_r16_s2_moab.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r16_gen7/audit/audit_r16_s2_moab.json)  
**Raw Audit JSON Artifact:** [`logs/r17_map_geom/map_geometry_ood25_coverage.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r17_map_geom/map_geometry_ood25_coverage.json)

---

## Executive Summary

1. **Why `OOD25` Losses Concentrate on Long & Shared-Path (`sp==ap=Y`) Maps:**
   - Across all 25 strictly held-out `OOD25` maps, `r16_s1_gen` (`96.56%`, `86` losses) exhibits strong negative WR correlation with **`sent_rbs` (`r = -0.699`)**, **`sent_path_len` (`r = -0.689`)**, **`ai_rbs` (`r = -0.652`)**, and **`Grandmaster avg_round` (`r = -0.866`)**.
   - Just **`8 / 25` `OOD25` maps with `sent_path_len >= 1,900 px`** account for **`68 / 86` (`79.1%`)** of all `r16_s1_gen` losses (mean WR **`91.50%`** vs **`98.94%`** on the 17 maps `< 1,900 px`).
   - Even more sharply, **`7 / 25` `OOD25` maps with `same_paths = True` (`sp==ap=Y`)** account for **`64 / 86` (`74.4%`)** of all losses (mean WR **`90.86%`** vs **`98.78%`** on the 18 `same_paths = False` maps). The 3 long `sp==ap=Y` maps (`bloon_circles` `3,042 px`, `battle_park` `2,569 px`, `battle_river` `2,254 px`) alone produce **`50 / 86` (`58.1%`)** of all `OOD25` losses.
   - **Root Exposure Deficit:** In `R17_POOL_GEN_24`, every single `same_paths = True` training map is short-to-medium (`<= 1,757 px`, `<= 19.24 RBS`, mean `1,568 px`) where R13 liquidation all-ins still work. Moreover, **`R17_POOL_GEN_24` accidentally *dropped* 4 valuable long/shared maps that `R16_POOL_GEN_23` had trained on**: `race_track` (`2,117.1 px`, **#3 longest non-`OOD25` map**), `farmyard` (`2,026.7 px`, **#6 longest non-`OOD25`**), `moon_landing` (`1,824.5 px`, `cov132=2.00`), and `circuit_board` (`1,797.9 px`, **#1 longest non-`OOD25` `sp==ap=Y` map**), cutting `>= 2,000 px` slot weight from **`6/32` (`18.8%`) -> `5/32` (`15.6%`)**.
2. **Feature-Normalization & Saturation Audit (`obs[796:802]`, `D_map=48`, `map.rs`, `placement_oracle.rs`):**
   - **`obs[796:798]` (`ai_rbs / 25.0`, `sent_rbs / 25.0`, clamped `[0, 2]` = `50 RBS`) DO NOT SATURATE** on any of the 66 maps (`bloon_circles = 1.324`, `battle_park = 1.113`, `roadblock sent_rbs = 1.604`). **HOWEVER, `obs[796]` (`ai_rbs / 25.0`) EXTRAPOLATES STRICTLY OUT-OF-DISTRIBUTION on `bloon_circles` (`1.324`) and `battle_park` (`1.113`)** because `R17_POOL_GEN_24`'s `ai_rbs / 25` max is `1.087` (`vortex = 27.17`; `interchange = 30.10 -> 1.204` is unused in `POOL_RESERVE`).
   - **Two `obs[798..800]` Degeneracies Confirmed:**
     - `obs[798]` (`num_ai_lanes * 0.25`) is **identically `0.250` (`std = 0.000`) across ALL 41 non-`OOD25` maps** (`a_game` has `ai_lanes=1, sent_lanes=2`, so `num_sent_lanes` is completely invisible in `obs[798]`!), then jumps to `0.500` on `off_piste` and `indoor_pools`.
     - `obs[800]` (`max_farm_slots / 16.0`) **hard-saturates at `1.000` on `43 / 66` (`65.2%`) of maps** (erasing farm-capacity contrast between `offside` `128`, `bloon_circles` `101`, `battle_park` `65`, and `vortex` `62`).
   - **Three Hidden Upstream Clamps Found in `map.rs` & `placement_oracle.rs` (Affecting Long Maps Directly):**
     1. **`crates/btdb-sim/src/map.rs` line 860 (`build_dense_track_samples`):** `n_steps = ceil(total_length / 6.0).clamp(24, 400)` caps track samples at `400` (`2,400 px`), while `compute_spatial_grid` still adds a fixed `6.0 px` per sample! This **silently under-counts `cov55`, `cov132`, and `straight` by `-21.1%` on `bloon_circles` (`3,042.4 px`), `-6.6%` on `battle_park` (`2,568.7 px`), and `-2.9%` on `vortex` (`2,472.2 px`)** — the exact 3 maps `> 2,400 px`!
     2. **`crates/btdb-sim/src/placement_oracle.rs` line 866 (`evaluate_combat_role_detailed`):** `max_ticks = ...clamp(160, 1200)` caps every combat oracle rollout at `20.0 s` (`1,200` ticks). On `60 / 66` maps for `DartJugg`/`DartSmfc`/`AceOds` (and on `bloon_circles` even for `DartTrip`), waves terminate mid-track — on `bloon_circles` (`33.10 RBS`), slow bloons only reach **`57.4%` of the track** before cutoff (`47.4%` on `roadblock`, `68.3%` on `battle_park`)! Because each role is also **per-map max-normalized (`1 / max_role`)**, `D_map=48` is **completely blind to absolute track length (`sent_path_len`) and absolute `RBS`** — the policy relies 100% on `obs[796:798]` (`2` scalars out of `1,102`) for track length!
     3. **`map.rs` line 1859 (`cov132/500`, `straight/260`, `bend/12` clamped at `2.0`) + `rl/cand_map_summary.py` (`cov132_high` saturates at `cov132 >= 1.20`):** `7 / 66` maps hit `dart_cov132_max = 2.000` (including `bloon_circles` and `wizard_s_keep`, `6/61` spots), `6 / 66` hit `dart_straight_max = 2.000` (including `bloon_circles`, `5/128` spots), and `21%–53%` of Dart candidates saturate `cov132_high = 1.0` on dense looping maps. Meanwhile, **`rl/cand_map_summary.py`'s final `.clamp(-2.0, 2.0)` never triggers** (`all 48 dims` stay within `[-0.702, 2.000]`).
   - **`D_map=48` Extrapolation Outliers on the Worst 6 `OOD25` Maps:** `yin_yang` is OOB on **`10 / 48` dims** (`ace_micro_gain_mean = 0.1026`, `z = -6.13`; `ace_passive_mean = 0.7212`, `z = +5.61`; `dart_jugg_mean = 0.5256`, `z = -3.32`), `wizard_s_keep` hits **`dart_valid_frac = 0.477` (`z = -6.83`, below all 41 non-`OOD25` maps)**, and `bloon_circles` is OOB on **`5 / 48` dims** (`ace_micro_gain_{mean,max,top8}` at `z = +3.22, +2.61, +2.98`, `dart_jugg_mean = 0.7493`, `path_rev_dir_prox_mean = 0.0665`).
3. **Zero-Leakage R18 Recommendation (Zero `sim_hash` Change):**
   - **Immediate zero-code, zero-`sim_hash` lever:** Switch `R18_POOL_GEN` (`M=32`: `6x offside + 26 peers`, `0% OOD25` overlap verified via `assert_zero_leakage`) to **`R18_GEN_A`** (doubles `>= 2,000 px` share from `15.6% -> 34.4%` [`37.5%` `>= 1,999 px`], restores `race_track`×2, `farmyard`, `circuit_board`×2, `moon_landing`, raises p90 `sent_path_len` from `2,105 -> 2,324 px`, and cuts `bloon_circles` length z-score from `+3.54 σ -> +2.95 σ`) or **`R18_GEN_B`** (adds 1× `interchange` `ai_rbs = 30.10`, eliminating `battle_park` `obs[796]` OOB and cutting Top-6 Mahalanobis from `3.45 -> 3.13`).
   - **Do NOT touch `map.rs`, `obs.rs`, or `placement_oracle.rs` during R18** if preserving `sim_hash` and `*_k128_f17_v2.json` warm-start compatibility; defer the `n_steps=400` / `max_ticks=1200` / `obs[798]` fixes to a clean future sim-version bump (`v2026.6`), and keep `D_map=48` unchanged unless adding a zero-init track-scale residual in Python.

---

## Part 1: Full 66-Map Geometry Table by Partition

### 1.1 Partition Inventory & Coverage Summary

All `66` active maps in `rl/map_partitions.py` decompose into 5 pairwise-disjoint atomic blocks (`16 TRAIN_R14` [`1 OFFSIDE + 15 peers`] + `25 POOL_RESERVE` [`3 TRAIN_PRIOR + 22 reserve`] = **`41` strictly non-`OOD25` maps**; `9 HELD_OUT_OOD9` + `1 HELD_OUT_BP` + `15 HELD_OUT_EXTENDED` = **`25` strictly held-out `OOD25` maps**):

| Partition / Pool | Unique Maps | Total Slots (`M=32`) | `sent_px` `[min / med / max]` | `sent_rbs` `[min / med / max]` | `ai_rbs` `[min / med / max]` | `>=2,000 px` (Uniq / Slots) | `sp==ap=Y` (Uniq / Slots) |
|:---|---:|---:|:---:|:---:|:---:|:---:|:---:|
| `OFFSIDE` (`HOME_MAP`) | 1 | — | `1231 / 1231 / 1231` | `14.32 / 14.32 / 14.32` | `14.32 / 14.32 / 14.32` | 0 / — | 0 / — |
| `TRAIN_R14` (incl. `offside`) | 16 | — | `925 / 1798 / 2472` | `9.70 / 20.27 / 40.09` | `14.32 / 19.51 / 27.17` | 4 / — | 3 / — |
| `POOL_RESERVE` (`22` reserve + `3` prior) | 25 | — | `783 / 1507 / 2062` | `10.95 / 16.50 / 21.91` | `10.69 / 16.50 / 30.10` | 2 / — | 6 / — |
| **All Non-`OOD25` Available** | 41 | — | `783 / 1704 / 2472` | `9.70 / 18.43 / 40.09` | `10.69 / 19.20 / 30.10` | 6 / — | 9 / — |
| `R16_POOL_GEN_23` (9× off + 23 peers) | 23 | 32 | `925 / 1798 / 2472` | `9.70 / 19.59 / 40.09` | `13.30 / 19.59 / 27.17` | 6 / **6** (18.8%) | 6 / **6** (18.8%) |
| `R17_POOL_GEN_24` (8× off + 24 peers) | 23 | 32 | `925 / 1757 / 2472` | `9.70 / 19.40 / 40.09` | `13.30 / 20.12 / 27.17` | 4 / **5** (15.6%) | 5 / **5** (15.6%) |
| `R17_POOL_SPEC_16` (16× off + 16 peers) | 17 | 32 | `925 / 1798 / 2472` | `9.70 / 19.40 / 40.09` | `13.30 / 19.43 / 27.17` | 4 / **4** (12.5%) | 4 / **4** (12.5%) |
| `HELD_OUT_OOD9` | 9 | — | `562 / 1162 / 3042` | `6.86 / 18.19 / 33.10` | `7.91 / 18.19 / 33.10` | 2 / — | 3 / — |
| `HELD_OUT_BP` (`battle_park`) | 1 | — | `2569 / 2569 / 2569` | `27.82 / 27.82 / 27.82` | `27.82 / 27.82 / 27.82` | 1 / — | 1 / — |
| `HELD_OUT_EXTENDED` | 15 | — | `810 / 1454 / 2144` | `8.72 / 16.05 / 23.36` | `11.75 / 16.56 / 24.13` | 3 / — | 3 / — |
| **All `OOD25` (`HELD_OUT_ALL`)** | 25 | — | `562 / 1454 / 3042` | `6.86 / 16.51 / 33.10` | `7.91 / 16.83 / 33.10` | 6 / — | 7 / — |

### 1.2 Complete 66-Map Geometry & Pool Table (Grouped by Partition, Sorted by `sent_path_len` Descending)

*Columns: `ai_px` / `sent_px` = mean lane arc length in pixels; `ai_rbs` / `sent_rbs` = exact Rust `BattleMap::{ai,sent}_rbs` at map `eff_red_speed`; `L` = `ai_lanes/sent_lanes`; `sp==ap` = `Y` (identical), `rev` (reversed road), `N` (distinct); `land%`/`wat%` = empirical 2px terrain LUT area fractions; `D/F/A` = valid V5 oracle candidates out of `128`; `F16` = `TacticalZones::max_farm_slots` (capped `16`); `R16`/`R17` = slots out of `32` in `R16_POOL_GEN_23` / `R17_POOL_GEN_24`; `s1 WR` = official `r16_s1_gen` `OOD25` WR (`GM/PF`).*

#### A. Home Map (`OFFSIDE`, 1 map)

| # | Map Slug | `sent_px` | `ai_px` | `sent_rbs` | `ai_rbs` | `L` (`ai/s`) | `sp==ap` | `land%` | `wat%` | `D/F/A` (`F16`) | `cov132_t8` | `R16/R17` | `r16_s1_gen` `OOD25` WR (`GM/PF`) |
|---:|:---|---:|---:|---:|---:|:---:|:---:|---:|---:|:---:|---:|:---:|:---:|
| 1 | `offside` | 1231.4 | 1231.4 | 14.32 | 14.32 | `1/1` | `rev` | 62.2% | 0.0% | `128/128/128` (`16`) | 0.99 | `9/8` | — |

#### B. `TRAIN_R14` Peers (15 maps)

| # | Map Slug | `sent_px` | `ai_px` | `sent_rbs` | `ai_rbs` | `L` (`ai/s`) | `sp==ap` | `land%` | `wat%` | `D/F/A` (`F16`) | `cov132_t8` | `R16/R17` | `r16_s1_gen` `OOD25` WR (`GM/PF`) |
|---:|:---|---:|---:|---:|---:|:---:|:---:|---:|---:|:---:|---:|:---:|:---:|
| 1 | `vortex` | 2472.2 | 2376.1 | 28.27 | 27.17 | `1/1` | `N` | 35.8% | 2.1% | `128/62/126` (`16`) | 1.56 | `1/2` | — |
| 2 | `mondrian` | 2323.5 | 2362.7 | 25.36 | 25.79 | `1/1` | `N` | 37.6% | 0.2% | `128/67/128` (`16`) | 1.86 | `1/1` | — |
| 3 | `race_track` | 2117.1 | 2121.3 | 21.97 | 22.01 | `1/1` | `rev` | 23.5% | 3.9% | `128/36/74` (`13`) | 1.10 | `1/0` | — |
| 4 | `marsh` | 2109.7 | 1774.2 | 28.42 | 23.90 | `1/1` | `N` | 19.4% | 6.3% | `106/33/69` (`11`) | 1.71 | `1/1` | — |
| 5 | `in_ruins` | 1928.1 | 1932.0 | 22.84 | 22.89 | `1/1` | `rev` | 14.0% | 3.7% | `91/5/39` (`2`) | 1.14 | `1/1` | — |
| 6 | `concrete_alley` | 1905.0 | 1905.0 | 23.40 | 23.40 | `1/1` | `rev` | 23.6% | 1.6% | `118/55/89` (`13`) | 1.13 | `1/1` | — |
| 7 | `water_hazard` | 1837.4 | 1840.4 | 19.40 | 19.43 | `1/1` | `rev` | 38.2% | 11.9% | `128/112/128` (`16`) | 0.84 | `1/1` | — |
| 8 | `circuit_board` | 1797.9 | 1797.9 | 19.59 | 19.59 | `1/1` | `Y` | 49.0% | 0.0% | `128/115/128` (`16`) | 0.95 | `1/0` | — |
| 9 | `roadblock` | 1797.9 | 866.4 | 40.09 | 19.32 | `1/1` | `N` | 50.7% | 0.1% | `128/128/128` (`16`) | 1.50 | `2/2` | — |
| 10 | `area_52` | 1789.2 | 1566.2 | 20.95 | 18.34 | `1/1` | `rev` | 53.6% | 0.3% | `128/128/128` (`16`) | 2.00 | `1/1` | — |
| 11 | `inlets` | 1756.8 | 1756.8 | 19.24 | 19.24 | `1/1` | `Y` | 17.3% | 10.1% | `95/52/60` (`11`) | 1.45 | `1/1` | — |
| 12 | `lily_pads` | 1732.0 | 2362.1 | 18.29 | 24.95 | `1/1` | `rev` | 21.3% | 5.3% | `117/48/73` (`8`) | 1.72 | `1/1` | — |
| 13 | `dreadbloon` | 1716.4 | 1716.4 | 18.50 | 18.50 | `1/1` | `Y` | 52.4% | 0.0% | `128/120/128` (`16`) | 1.20 | `1/1` | — |
| 14 | `battle_sands` | 1394.6 | 1411.7 | 15.78 | 15.97 | `1/1` | `rev` | 49.1% | 1.7% | `128/113/128` (`16`) | 1.04 | `0/0` | — |
| 15 | `a_game` | 925.0 | 1390.9 | 9.70 | 14.59 | `1/2` | `N` | 42.8% | 0.0% | `128/97/128` (`16`) | 1.54 | `1/1` | — |

#### C. `POOL_RESERVE` — Used in `R17_POOL_GEN_24` (10 maps)

| # | Map Slug | `sent_px` | `ai_px` | `sent_rbs` | `ai_rbs` | `L` (`ai/s`) | `sp==ap` | `land%` | `wat%` | `D/F/A` (`F16`) | `cov132_t8` | `R16/R17` | `r16_s1_gen` `OOD25` WR (`GM/PF`) |
|---:|:---|---:|---:|---:|---:|:---:|:---:|---:|---:|:---:|---:|:---:|:---:|
| 1 | `bloonarius` | 2061.8 | 2038.1 | 21.91 | 21.66 | `1/1` | `rev` | 44.2% | 9.4% | `128/108/128` (`16`) | 1.39 | `1/1` | — |
| 2 | `riverside` | 1999.6 | 1994.7 | 20.96 | 20.91 | `1/1` | `rev` | 27.1% | 6.8% | `128/47/95` (`10`) | 1.28 | `1/1` | — |
| 3 | `patch` | 1842.8 | 2213.6 | 19.64 | 23.59 | `1/1` | `N` | 29.4% | 2.7% | `128/59/98` (`11`) | 1.11 | `0/1` | — |
| 4 | `park` | 1726.8 | 1896.7 | 18.79 | 20.64 | `1/1` | `N` | 46.8% | 1.9% | `128/101/128` (`16`) | 1.03 | `0/1` | — |
| 5 | `snowfall` | 1703.9 | 1705.5 | 20.10 | 20.12 | `1/1` | `rev` | 43.9% | 0.8% | `128/109/128` (`16`) | 1.03 | `0/1` | — |
| 6 | `swamp` *(prior)* | 1693.3 | 1693.3 | 18.02 | 18.02 | `1/1` | `Y` | 35.3% | 0.0% | `128/62/107` (`16`) | 1.06 | `1/1` | — |
| 7 | `sprinkler` | 1538.0 | 1538.0 | 16.50 | 16.50 | `1/1` | `Y` | 52.8% | 4.6% | `128/128/128` (`16`) | 1.30 | `1/1` | — |
| 8 | `pinball_wizard` | 1506.6 | 1491.4 | 15.68 | 15.52 | `1/1` | `N` | 26.6% | 0.0% | `128/51/93` (`13`) | 1.44 | `0/1` | — |
| 9 | `shapes` | 1471.3 | 2280.0 | 16.22 | 25.14 | `1/1` | `N` | 44.8% | 0.0% | `128/82/128` (`16`) | 1.49 | `1/1` | — |
| 10 | `ghostly_coast` | 1136.7 | 1136.7 | 13.30 | 13.30 | `1/1` | `Y` | 32.4% | 27.2% | `128/108/128` (`16`) | 1.07 | `1/1` | — |

#### D. `POOL_RESERVE` — Unused in `R17_POOL_GEN_24` (15 maps, incl. `3 TRAIN_PRIOR`)

| # | Map Slug | `sent_px` | `ai_px` | `sent_rbs` | `ai_rbs` | `L` (`ai/s`) | `sp==ap` | `land%` | `wat%` | `D/F/A` (`F16`) | `cov132_t8` | `R16/R17` | `r16_s1_gen` `OOD25` WR (`GM/PF`) |
|---:|:---|---:|---:|---:|---:|:---:|:---:|---:|---:|:---:|---:|:---:|:---:|
| 1 | `farmyard` | 2026.7 | 2016.3 | 21.41 | 21.30 | `1/1` | `rev` | 27.3% | 2.5% | `128/57/94` (`13`) | 1.30 | `1/0` | — |
| 2 | `moon_landing` | 1824.5 | 1792.3 | 19.55 | 19.20 | `1/1` | `rev` | 38.6% | 0.6% | `128/85/128` (`16`) | 1.89 | `1/0` | — |
| 3 | `frozen_river` | 1799.3 | 1218.7 | 18.90 | 12.80 | `1/1` | `N` | 33.8% | 2.1% | `128/64/121` (`16`) | 1.12 | `0/0` | — |
| 4 | `blastapopoulos` | 1701.2 | 1779.2 | 18.43 | 19.28 | `1/1` | `N` | 53.2% | 7.1% | `128/122/128` (`16`) | 1.30 | `0/0` | — |
| 5 | `shallow_river` | 1643.3 | 1272.7 | 17.38 | 13.46 | `1/1` | `N` | 29.1% | 2.3% | `128/68/111` (`12`) | 1.97 | `0/0` | — |
| 6 | `swan_lake` *(prior)* | 1449.6 | 1435.1 | 15.95 | 15.79 | `1/1` | `rev` | 27.6% | 9.6% | `128/55/110` (`14`) | 0.76 | `0/0` | — |
| 7 | `cards` | 1419.2 | 1392.1 | 15.35 | 15.06 | `1/1` | `N` | 52.9% | 1.0% | `128/128/128` (`16`) | 1.08 | `0/0` | — |
| 8 | `super_monkey_lane` | 1382.7 | 1382.7 | 14.96 | 14.96 | `1/1` | `Y` | 35.3% | 5.5% | `128/80/126` (`16`) | 0.87 | `0/0` | — |
| 9 | `yellow_brick_road` | 1379.7 | 1379.7 | 15.27 | 15.27 | `1/1` | `Y` | 49.2% | 0.0% | `128/125/128` (`16`) | 0.96 | `0/0` | — |
| 10 | `hot_tub` | 1310.2 | 1623.2 | 14.46 | 17.91 | `1/1` | `N` | 50.4% | 5.4% | `128/128/128` (`16`) | 1.47 | `0/0` | — |
| 11 | `baggage_claim` | 1295.8 | 1295.8 | 13.88 | 13.88 | `1/1` | `Y` | 47.7% | 5.3% | `128/123/128` (`16`) | 0.99 | `0/0` | — |
| 12 | `shipyard` | 1122.6 | 1125.8 | 12.66 | 12.70 | `1/1` | `rev` | 30.6% | 2.2% | `128/46/119` (`15`) | 0.93 | `0/0` | — |
| 13 | `glacier_melt` | 1033.0 | 1008.8 | 10.95 | 10.69 | `1/1` | `rev` | 49.4% | 2.9% | `128/128/128` (`16`) | 1.36 | `0/0` | — |
| 14 | `industrial_zone` | 978.6 | 1098.3 | 11.57 | 12.98 | `1/1` | `N` | 50.5% | 1.3% | `128/128/128` (`16`) | 1.19 | `0/0` | — |
| 15 | `interchange` *(prior)* | 782.7 | 1302.8 | 18.08 | 30.10 | `1/1` | `N` | 37.0% | 0.2% | `128/94/128` (`16`) | 1.27 | `0/0` | — |

#### E. `HELD_OUT_OOD9` + `HELD_OUT_BP` (10 strictly held-out maps)

| # | Map Slug | `sent_px` | `ai_px` | `sent_rbs` | `ai_rbs` | `L` (`ai/s`) | `sp==ap` | `land%` | `wat%` | `D/F/A` (`F16`) | `cov132_t8` | `R16/R17` | `r16_s1_gen` `OOD25` WR (`GM/PF`) |
|---:|:---|---:|---:|---:|---:|:---:|:---:|---:|---:|:---:|---:|:---:|:---:|
| 1 | `bloon_circles` | 3042.4 | 3042.4 | 33.10 | 33.10 | `1/1` | `Y` | 44.8% | 0.4% | `128/101/128` (`16`) | 1.62 | `0/0` | **70%** (`48/92`) |
| 2 | `battle_park` *(BP)* | 2568.7 | 2568.7 | 27.82 | 27.82 | `1/1` | `Y` | 31.5% | 1.3% | `128/65/114` (`16`) | 1.32 | `0/0` | **91%** (`100/82`) |
| 3 | `battle_river` | 2253.9 | 2253.9 | 23.82 | 23.82 | `1/1` | `Y` | 23.3% | 0.7% | `128/32/83` (`10`) | 1.47 | `0/0` | **89%** (`90/88`) |
| 4 | `yin_yang` | 1919.3 | 1919.3 | 19.47 | 19.47 | `1/1` | `rev` | 32.9% | 7.6% | `128/93/126` (`16`) | 1.00 | `0/0` | **91%** (`94/88`) |
| 5 | `shipwreck` | 1833.2 | 1830.2 | 19.16 | 19.13 | `1/1` | `rev` | 6.4% | 11.1% | `35/25/63` (`3`) | 0.98 | `0/0` | **100%** (`100/100`) |
| 6 | `hydro_dam` | 1162.5 | 1162.5 | 18.19 | 18.19 | `1/1` | `Y` | 12.6% | 14.1% | `69/42/46` (`8`) | 0.49 | `0/0` | **99%** (`100/98`) |
| 7 | `indoor_pools` | 977.0 | 729.5 | 10.59 | 7.91 | `2/1` | `N` | 30.1% | 9.2% | `128/82/101` (`16`) | 1.34 | `0/0` | **99%** (`100/98`) |
| 8 | `mountain_pass` | 932.8 | 958.6 | 10.18 | 10.46 | `1/1` | `N` | 15.9% | 0.1% | `93/36/55` (`6`) | 1.10 | `0/0` | **100%** (`100/100`) |
| 9 | `zen_garden` | 832.6 | 966.3 | 8.93 | 10.36 | `1/1` | `N` | 42.4% | 2.1% | `128/108/128` (`16`) | 1.13 | `0/0` | **100%** (`100/100`) |
| 10 | `off_piste` | 561.9 | 708.0 | 6.86 | 8.65 | `2/1` | `N` | 29.4% | 3.9% | `128/54/95` (`16`) | 1.66 | `0/0` | **100%** (`100/100`) |

#### F. `HELD_OUT_EXTENDED` (15 strictly held-out maps)

| # | Map Slug | `sent_px` | `ai_px` | `sent_rbs` | `ai_rbs` | `L` (`ai/s`) | `sp==ap` | `land%` | `wat%` | `D/F/A` (`F16`) | `cov132_t8` | `R16/R17` | `r16_s1_gen` `OOD25` WR (`GM/PF`) |
|---:|:---|---:|---:|---:|---:|:---:|:---:|---:|---:|:---:|---:|:---:|:---:|
| 1 | `mayan_temple` | 2143.7 | 1480.2 | 23.36 | 16.13 | `1/1` | `N` | 29.4% | 5.5% | `128/37/96` (`10`) | 1.42 | `0/0` | **93%** (`98/88`) |
| 2 | `bottomless_pit` | 2072.7 | 1975.3 | 21.15 | 20.16 | `1/1` | `rev` | 31.0% | 3.0% | `128/51/114` (`16`) | 1.34 | `0/0` | **100%** (`100/100`) |
| 3 | `treasure_hunt` | 2070.1 | 2063.5 | 22.01 | 21.94 | `1/1` | `rev` | 11.0% | 8.2% | `71/38/38` (`6`) | 1.13 | `0/0` | **100%** (`100/100`) |
| 4 | `dungeon` | 1954.6 | 1956.6 | 21.51 | 21.53 | `1/1` | `rev` | 42.9% | 0.0% | `128/113/128` (`16`) | 1.07 | `0/0` | **98%** (`100/96`) |
| 5 | `celtic_knot` | 1598.0 | 1593.2 | 16.51 | 16.46 | `1/1` | `N` | 25.4% | 0.0% | `128/45/84` (`14`) | 1.64 | `0/0` | **100%** (`100/100`) |
| 6 | `wattle_resorts` | 1587.6 | 1587.6 | 16.83 | 16.83 | `1/1` | `Y` | 42.3% | 1.9% | `128/96/128` (`16`) | 1.06 | `0/0` | **99%** (`98/100`) |
| 7 | `snowy_castle` | 1539.6 | 1539.6 | 16.56 | 16.56 | `1/1` | `rev` | 22.8% | 7.7% | `128/37/77` (`8`) | 0.93 | `0/0` | **100%** (`100/100`) |
| 8 | `wizard_s_keep` | 1453.8 | 1453.8 | 16.05 | 16.05 | `1/1` | `Y` | 12.1% | 25.3% | `61/34/45` (`5`) | 1.99 | `0/0` | **93%** (`92/94`) |
| 9 | `ice_flow` | 1418.2 | 1413.8 | 15.14 | 15.09 | `1/1` | `rev` | 9.1% | 23.8% | `53/37/33` (`5`) | 0.92 | `0/0` | **100%** (`100/100`) |
| 10 | `space_station` | 1324.7 | 1327.6 | 14.24 | 14.27 | `1/1` | `rev` | 24.0% | 0.0% | `116/61/91` (`16`) | 0.90 | `0/0` | **100%** (`100/100`) |
| 11 | `the_rift` | 1301.7 | 1301.7 | 14.31 | 14.31 | `1/1` | `Y` | 58.3% | 2.0% | `128/128/128` (`16`) | 1.31 | `0/0` | **95%** (`100/90`) |
| 12 | `temple` | 1208.0 | 1501.2 | 13.86 | 17.23 | `1/1` | `N` | 42.3% | 2.4% | `128/102/128` (`16`) | 0.99 | `0/0` | **100%** (`100/100`) |
| 13 | `leaky_pipes` | 921.1 | 1099.4 | 9.84 | 11.75 | `1/1` | `N` | 43.3% | 6.2% | `128/113/128` (`16`) | 1.01 | `0/0` | **100%** (`100/100`) |
| 14 | `ink_blot` | 833.8 | 2157.4 | 8.72 | 22.57 | `1/1` | `N` | 34.7% | 0.7% | `128/99/128` (`16`) | 1.74 | `0/0` | **98%** (`96/100`) |
| 15 | `mine` | 809.8 | 2103.9 | 9.29 | 24.13 | `1/2` | `N` | 42.4% | 0.4% | `128/87/128` (`16`) | 1.19 | `0/0` | **99%** (`100/98`) |

---

## Part 2: Strictly Non-`OOD25` Long-Track Inventory & Under-Weighted Maps (`41` Maps)

Can we expand long-track and shared-path coverage with **zero `OOD25` leakage**? Yes — but the 41 non-`OOD25` maps have a **hard physical ceiling at `vortex = 2,472.2 px`** (still below `battle_park = 2,568.7 px` and `bloon_circles = 3,042.4 px`), making **every single `>= 1,900 px` non-`OOD25` map and every long `sp==ap=Y` map precious**.

### 2.1 Top 20 Strictly Non-`OOD25` Maps Ranked by `sent_path_len` (With `R16` vs `R17` Slot Audit)

| Rank | Map Slug | Partition | `sent_px` | `sent_rbs` | `ai_rbs` | `eff_spd` | `sp==ap` | `wat%` | `F` (`F16`) | `R16` | `R17` | Audit Finding |
|---:|:---|:---|---:|---:|---:|---:|:---:|---:|:---:|---:|---:|:---|
| 1 | `vortex` | `TRAIN_R14` | 2472.2 | 28.27 | 27.17 | 87.5 | `N` | 2.1% | `62` (`16`) | 1 | 2 | **Longest non-`OOD25` (`2,472 px`)**; upweighted `1 -> 2` in R17, recommend `3` in R18 |
| 2 | `mondrian` | `TRAIN_R14` | 2323.5 | 25.36 | 25.79 | 91.6 | `N` | 0.2% | `67` (`16`) | 1 | 1 | **#2 longest (`2,324 px`)**; only `1` slot in R17 (`3.1%`), under-weighted! |
| 3 | `race_track` | `TRAIN_R14` | 2117.1 | 21.97 | 22.01 | 96.4 | `rev` | 3.9% | `36` (`13`) | 1 | 0 | **#3 longest (`2,117 px`) — DROPPED IN R17 (`1 -> 0`)!** Tight farms (`36`), close to `battle_river`/`mayan_temple` |
| 4 | `marsh` | `TRAIN_R14` | 2109.7 | 28.42 | 23.90 | 74.2 | `N` | 6.3% | `33` (`11`) | 1 | 1 | **#4 longest (`2,110 px`) & #2 `sent_rbs` (`28.42`)**; 6 loops; only `1` slot in R17, under-weighted! |
| 5 | `bloonarius` | `POOL_RESERVE` | 2061.8 | 21.91 | 21.66 | 94.1 | `rev` | 9.4% | `108` (`16`) | 1 | 1 | **#5 longest (`2,062 px`)**; 2 loops + `9.4%` water; `1` slot in R17 |
| 6 | `farmyard` | `POOL_RESERVE` | 2026.7 | 21.41 | 21.30 | 94.7 | `rev` | 2.5% | `57` (`13`) | 1 | 0 | **#6 longest (`2,027 px`) — DROPPED IN R17 (`1 -> 0`)!** 2 loops, `21.41` RBS |
| 7 | `riverside` | `POOL_RESERVE` | 1999.6 | 20.96 | 20.91 | 95.4 | `rev` | 6.8% | `47` (`10`) | 1 | 1 | **#7 longest (`2,000 px`)**; `39%` retrace, `1` slot in R17 |
| 8 | `in_ruins` | `TRAIN_R14` | 1928.1 | 22.84 | 22.89 | 84.4 | `rev` | 3.7% | `5` (`2`) | 1 | 1 | #8 longest (`1,928 px`), `22.84` RBS, extreme tight-farm anchor (`5` spots) |
| 9 | `concrete_alley` | `TRAIN_R14` | 1905.0 | 23.40 | 23.40 | 81.4 | `rev` | 1.6% | `55` (`13`) | 1 | 1 | #9 longest (`1,905 px`), `23.40` RBS, `1` slot in R17 |
| 10 | `patch` | `POOL_RESERVE` | 1842.8 | 19.64 | 23.59 | 93.8 | `N` | 2.7% | `59` (`11`) | 0 | 1 | #10 (`1,843 px`), added `0 -> 1` in R17 |
| 11 | `water_hazard` | `TRAIN_R14` | 1837.4 | 19.40 | 19.43 | 94.7 | `rev` | 11.9% | `112` (`16`) | 1 | 1 | #11 (`1,837 px`), `11.9%` water, `1` slot in R17 |
| 12 | `moon_landing` | `POOL_RESERVE` | 1824.5 | 19.55 | 19.20 | 93.3 | `rev` | 0.6% | `85` (`16`) | 1 | 0 | #12 (`1,825 px`) — **DROPPED IN R17 (`1 -> 0`)**, `cov132=2.00` loop |
| 13 | `frozen_river` | `POOL_RESERVE` | 1799.3 | 18.90 | 12.80 | 95.2 | `N` | 2.1% | `64` (`16`) | 0 | 0 | #13 (`1,799 px`) — **never used (`0/0`)**, `sent > ai` (`18.90` vs `12.80` RBS) |
| 14 | `circuit_board` | `TRAIN_R14` | 1797.9 | 19.59 | 19.59 | 91.8 | `Y` | 0.0% | `115` (`16`) | 1 | 0 | **#1 longest non-`OOD25` `sp==ap=Y` (`1,798 px`, `19.59` RBS) — DROPPED IN R17 (`1 -> 0`)!** |
| 15 | `roadblock` | `TRAIN_R14` | 1797.9 | 40.09 | 19.32 | 44.8 | `N` | 0.1% | `128` (`16`) | 2 | 2 | **#1 `sent_rbs` (`40.09`)**, but `44.8 px/s` speed outlier (`1,798 px`, `ai_rbs=19.32`); `2` slots in R17 |
| 16 | `area_52` | `TRAIN_R14` | 1789.2 | 20.95 | 18.34 | 85.4 | `rev` | 0.3% | `128` (`16`) | 1 | 1 | 3 loops / 7 xings, `20.95` RBS, `cov132=2.00` (`10/128` spots) |
| 17 | `inlets` | `TRAIN_R14` | 1756.8 | 19.24 | 19.24 | 91.3 | `Y` | 10.1% | `52` (`11`) | 1 | 1 | **#2 longest non-`OOD25` `sp==ap=Y` (`1,757 px`, `19.24` RBS)**, `10.1%` water, 2 loops |
| 18 | `lily_pads` | `TRAIN_R14` | 1732.0 | 18.29 | 24.95 | 94.7 | `rev` | 5.3% | `48` (`8`) | 1 | 1 | `59%` retrace, `ai_rbs = 24.95`, `1` slot in R17 |
| 19 | `park` | `POOL_RESERVE` | 1726.8 | 18.79 | 20.64 | 91.9 | `N` | 1.9% | `101` (`16`) | 0 | 1 | Added `0 -> 1` in R17 (`1,727 px`, shorter than dropped `race_track`/`farmyard`/`moon_landing`/`circuit_board`) |
| 20 | `dreadbloon` | `TRAIN_R14` | 1716.4 | 18.50 | 18.50 | 92.8 | `Y` | 0.0% | `120` (`16`) | 1 | 1 | #3 longest non-`OOD25` `sp==ap=Y` (`1,716 px`, `18.50` RBS) |

### 2.2 Top 12 Strictly Non-`OOD25` Maps Ranked by `sent_rbs` (And `ai_rbs` Outlier `interchange`)

| Rank | Map Slug | Partition | `sent_rbs` | `ai_rbs` | `sent_px` | `eff_spd` | `R16/R17` | Key Note |
|---:|:---|:---|---:|---:|---:|---:|:---:|:---|
| 1 | `roadblock` | `TRAIN_R14` | **40.09** | 19.32 | 1797.9 | 44.8 | `2/2` | Highest `sent_rbs` in game, but `0.47×` speed-scaling outlier (`ai_rbs=19.32`) |
| 2 | `marsh` | `TRAIN_R14` | **28.42** | 23.90 | 2109.7 | 74.2 | `1/1` | True long-track macro anchor (`>=2,110 px` & `>=25.3 RBS`) |
| 3 | `vortex` | `TRAIN_R14` | **28.27** | 27.17 | 2472.2 | 87.5 | `1/2` | True long-track macro anchor (`>=2,110 px` & `>=25.3 RBS`) |
| 4 | `mondrian` | `TRAIN_R14` | **25.36** | 25.79 | 2323.5 | 91.6 | `1/1` | True long-track macro anchor (`>=2,110 px` & `>=25.3 RBS`) |
| 5 | `concrete_alley` | `TRAIN_R14` | **23.40** | 23.40 | 1905.0 | 81.4 | `1/1` | Retained at `1` slot in R17 |
| 6 | `in_ruins` | `TRAIN_R14` | **22.84** | 22.89 | 1928.1 | 84.4 | `1/1` | Retained at `1` slot in R17 |
| 7 | `race_track` | `TRAIN_R14` | **21.97** | 22.01 | 2117.1 | 96.4 | `1/0` | **Dropped in R17 (`1 -> 0`) despite top-10 `sent_rbs` & `>2,000 px`!** |
| 8 | `bloonarius` | `POOL_RESERVE` | **21.91** | 21.66 | 2061.8 | 94.1 | `1/1` | Retained at `1` slot in R17 |
| 9 | `farmyard` | `POOL_RESERVE` | **21.41** | 21.30 | 2026.7 | 94.7 | `1/0` | **Dropped in R17 (`1 -> 0`) despite top-10 `sent_rbs` & `>2,000 px`!** |
| 10 | `riverside` | `POOL_RESERVE` | **20.96** | 20.91 | 1999.6 | 95.4 | `1/1` | Retained at `1` slot in R17 |
| 11 | `area_52` | `TRAIN_R14` | **20.95** | 18.34 | 1789.2 | 85.4 | `1/1` | Retained at `1` slot in R17 |
| 12 | `snowfall` | `POOL_RESERVE` | **20.10** | 20.12 | 1703.9 | 84.8 | `0/1` | Added in R17 (`1,704 px`, moderate `0.89×` speed scale) |

> [!IMPORTANT]
> **Two Critical Unused/Dropped Non-`OOD25` Gems:**
> 1. **Four dropped `R16 -> R17` maps (`race_track`, `farmyard`, `moon_landing`, `circuit_board`):** Their average `sent_path_len` is **`1,941.6 px`** (including the #3 & #6 longest non-`OOD25` maps and the #1 longest non-`OOD25` `sp==ap=Y` map), whereas the 4 new unique maps that replaced them in `R17_POOL_GEN_24` (`patch`, `park`, `snowfall`, `pinball_wizard`) average only **`1,695.0 px`** (`-246.6 px` shorter!).
> 2. **`interchange` (`POOL_RESERVE` / `TRAIN_PRIOR`, `ai_rbs = 30.10`, `obs[796] = 1.204`):** Although its `sent_path_len` is short (`782.7 px`, `sent_rbs = 18.08` at `43.3 px/s`), `interchange` is the **ONLY non-`OOD25` map with `ai_rbs > 27.17`**, making it the sole zero-leakage map whose `obs[796]` (`1.204`) brackets `battle_park` (`1.113`) and approaches `bloon_circles` (`1.324`).

### 2.3 All `18` Unused Non-`OOD25` Maps in `R17_POOL_GEN_24`

`race_track` (`2,117 px`, `TRAIN_R14`), `farmyard` (`2,027 px`), `moon_landing` (`1,825 px`), `frozen_river` (`1,799 px`), `circuit_board` (`1,798 px`, `sp==ap=Y`, `TRAIN_R14`), `blastapopoulos` (`1,701 px`), `shallow_river` (`1,643 px`), `swan_lake` (`1,450 px`, `9.6%` water, prior), `cards` (`1,419 px`), `battle_sands` (`1,395 px`, `TRAIN_R14`), `super_monkey_lane` (`1,383 px`, `sp==ap=Y`), `yellow_brick_road` (`1,380 px`, `sp==ap=Y`), `hot_tub` (`1,310 px`), `baggage_claim` (`1,296 px`, `sp==ap=Y`), `shipyard` (`1,123 px`), `glacier_melt` (`1,033 px`), `industrial_zone` (`979 px`), and `interchange` (`783 px`, `ai_rbs = 30.10`, prior).

---

## Part 3: Geometric Distance Ranking of All `25` `OOD25` Maps to `R17_POOL_GEN_24`

We compute standardized Euclidean and regularized Mahalanobis (`Σ_reg = Σ + 0.05 I`, `cond(Σ) = 35.7`) distances in the 6-dimensional geometric feature space **`(sent_rbs, ai_rbs, sent_path_len, valid_farm, max_lanes, dart_cov132_top8)`**, standardized by the **actual weighted `R17_POOL_GEN_24` (`M=32`) training distribution**:

- `R17_POOL_GEN_24` weighted `(mean ± std)`: `sent_rbs = 19.95 ± 6.93`, `ai_rbs = 19.19 ± 4.31`, `sent_path_len = 1659.2 ± 390.2 px`, `valid_farm = 93.0 ± 36.1`, `max_lanes = 1.031 ± 0.174`, `dart_cov132_top8 = 1.275 ± 0.298`.

### 3.1 `OOD25` Distance Ranking (Sorted by Nearest-Neighbor Standardized Euclidean Distance to `R17_POOL_GEN_24`)

| Rank | `OOD25` Map | Split | `s1` WR (`GM/PF`) | `sent_px` (`z`) | `sent_rbs` (`z`) | `ai_rbs` (`z`) | `F` | `L` | `cov8` | `NN_R17` Euclid (Neighbor) | `Cent` Euclid | `Cent` Mahal | `NN_41` Euclid (Best Non-`OOD25`) |
|---:|:---|:---|:---:|---:|---:|---:|---:|---:|---:|:---|---:|---:|:---|
| 1 | `mine` | `HELD_OUT_EXTENDED` | **99%** (`100/98`) | 810 (`-2.18`) | 9.29 (`-1.54`) | 24.13 (`+1.15`) | 87 | 2 | 1.19 | **2.55** (`a_game`) | 6.29 | **7.47** | 2.55 (`a_game`) |
| 2 | `hydro_dam` | `HELD_OUT_OOD9` | **99%** (`100/98`) | 1162 (`-1.27`) | 18.19 (`-0.25`) | 18.19 (`-0.23`) | 42 | 1 | 0.49 | **2.42** (`swamp`) | 3.28 | **4.40** | 1.39 (`swan_lake`) |
| 3 | `bloon_circles` | `HELD_OUT_OOD9` | **70%** (`48/92`) | 3042 (`+3.54`) | 33.10 (`+1.90`) | 33.10 (`+3.23`) | 101 | 1 | 1.62 | **2.39** (`vortex`) | 5.29 | **5.09** | 2.39 (`vortex`) |
| 4 | `ink_blot` | `HELD_OUT_EXTENDED` | **98%** (`96/100`) | 834 (`-2.12`) | 8.72 (`-1.62`) | 22.57 (`+0.79`) | 99 | 1 | 1.74 | **2.26** (`shapes`) | 3.19 | **5.99** | 2.19 (`hot_tub`) |
| 5 | `mountain_pass` | `HELD_OUT_OOD9` | **100%** (`100/100`) | 933 (`-1.86`) | 10.18 (`-1.41`) | 10.46 (`-2.03`) | 36 | 1 | 1.10 | **2.21** (`ghostly_coast`) | 3.53 | **4.49** | 1.02 (`shipyard`) |
| 6 | `off_piste` | `HELD_OUT_OOD9` | **100%** (`100/100`) | 562 (`-2.81`) | 6.86 (`-1.89`) | 8.65 (`-2.45`) | 54 | 2 | 1.66 | **2.12** (`a_game`) | 7.16 | **6.47** | 2.12 (`a_game`) |
| 7 | `wizard_s_keep` | `HELD_OUT_EXTENDED` | **93%** (`92/94`) | 1454 (`-0.53`) | 16.05 (`-0.56`) | 16.05 (`-0.73`) | 34 | 1 | 1.99 | **1.90** (`pinball_wizard`) | 3.09 | **4.62** | 1.23 (`shallow_river`) |
| 8 | `indoor_pools` | `HELD_OUT_OOD9` | **99%** (`100/98`) | 977 (`-1.75`) | 10.59 (`-1.35`) | 7.91 (`-2.62`) | 82 | 2 | 1.34 | **1.76** (`a_game`) | 6.55 | **6.44** | 1.76 (`a_game`) |
| 9 | `space_station` | `HELD_OUT_EXTENDED` | **100%** (`100/100`) | 1325 (`-0.86`) | 14.24 (`-0.83`) | 14.27 (`-1.14`) | 61 | 1 | 0.90 | **1.49** (`swamp`) | 2.26 | **2.52** | 0.59 (`super_monkey_lane`) |
| 10 | `ice_flow` | `HELD_OUT_EXTENDED` | **100%** (`100/100`) | 1418 (`-0.62`) | 15.14 (`-0.70`) | 15.09 (`-0.95`) | 37 | 1 | 0.92 | **1.36** (`swamp`) | 2.38 | **3.09** | 0.76 (`swan_lake`) |
| 11 | `mayan_temple` | `HELD_OUT_EXTENDED` | **93%** (`98/88`) | 2144 (`+1.24`) | 23.36 (`+0.49`) | 16.13 (`-0.71`) | 37 | 1 | 1.42 | **1.33** (`riverside`) | 2.23 | **4.19** | 1.33 (`riverside`) |
| 12 | `zen_garden` | `HELD_OUT_OOD9` | **100%** (`100/100`) | 833 (`-2.12`) | 8.93 (`-1.59`) | 10.36 (`-2.05`) | 108 | 1 | 1.13 | **1.24** (`ghostly_coast`) | 3.41 | **2.88** | 1.00 (`industrial_zone`) |
| 13 | `shipwreck` | `HELD_OUT_OOD9` | **100%** (`100/100`) | 1833 (`+0.45`) | 19.16 (`-0.11`) | 19.13 (`-0.01`) | 25 | 1 | 0.98 | **1.16** (`swamp`) | 2.19 | **2.83** | 1.16 (`swamp`) |
| 14 | `battle_river` | `HELD_OUT_OOD9` | **89%** (`90/88`) | 2254 (`+1.52`) | 23.82 (`+0.56`) | 23.82 (`+1.08`) | 32 | 1 | 1.47 | **1.11** (`marsh`) | 2.66 | **2.00** | 1.11 (`marsh`) |
| 15 | `snowy_castle` | `HELD_OUT_EXTENDED` | **100%** (`100/100`) | 1540 (`-0.31`) | 16.56 (`-0.49`) | 16.56 (`-0.61`) | 37 | 1 | 0.93 | **0.99** (`swamp`) | 2.12 | **2.80** | 0.82 (`swan_lake`) |
| 16 | `wattle_resorts` | `HELD_OUT_EXTENDED` | **99%** (`98/100`) | 1588 (`-0.18`) | 16.83 (`-0.45`) | 16.83 (`-0.55`) | 96 | 1 | 1.06 | **0.99** (`dreadbloon`) | 1.05 | **1.01** | 0.73 (`battle_sands`) |
| 17 | `temple` | `HELD_OUT_EXTENDED` | **100%** (`100/100`) | 1208 (`-1.16`) | 13.86 (`-0.88`) | 17.23 (`-0.45`) | 102 | 1 | 0.99 | **0.98** (`ghostly_coast`) | 1.82 | **1.69** | 0.71 (`battle_sands`) |
| 18 | `battle_park` | `HELD_OUT_BP` | **91%** (`100/82`) | 2569 (`+2.33`) | 27.82 (`+1.14`) | 27.82 (`+2.00`) | 65 | 1 | 1.32 | **0.87** (`vortex`) | 3.38 | **2.92** | 0.87 (`vortex`) |
| 19 | `leaky_pipes` | `HELD_OUT_EXTENDED` | **100%** (`100/100`) | 921 (`-1.89`) | 9.84 (`-1.46`) | 11.75 (`-1.73`) | 113 | 1 | 1.01 | **0.86** (`ghostly_coast`) | 3.14 | **2.23** | 0.85 (`industrial_zone`) |
| 20 | `the_rift` | `HELD_OUT_EXTENDED` | **95%** (`100/90`) | 1302 (`-0.92`) | 14.31 (`-0.81`) | 14.31 (`-1.13`) | 128 | 1 | 1.31 | **0.85** (`sprinkler`) | 1.94 | **1.68** | 0.85 (`cards`) |
| 21 | `dungeon` | `HELD_OUT_EXTENDED` | **98%** (`100/96`) | 1955 (`+0.76`) | 21.51 (`+0.22`) | 21.53 (`+0.54`) | 113 | 1 | 1.07 | **0.77** (`snowfall`) | 1.31 | **1.99** | 0.77 (`snowfall`) |
| 22 | `celtic_knot` | `HELD_OUT_EXTENDED` | **100%** (`100/100`) | 1598 (`-0.16`) | 16.51 (`-0.50`) | 16.46 (`-0.63`) | 45 | 1 | 1.64 | **0.76** (`pinball_wizard`) | 1.99 | **3.12** | 0.76 (`pinball_wizard`) |
| 23 | `treasure_hunt` | `HELD_OUT_EXTENDED` | **100%** (`100/100`) | 2070 (`+1.05`) | 22.01 (`+0.30`) | 21.94 (`+0.64`) | 38 | 1 | 1.13 | **0.65** (`riverside`) | 2.05 | **2.11** | 0.17 (`race_track`) |
| 24 | `yin_yang` | `HELD_OUT_OOD9` | **91%** (`94/88`) | 1919 (`+0.67`) | 19.47 (`-0.07`) | 19.47 (`+0.07`) | 93 | 1 | 1.00 | **0.62** (`park`) | 1.17 | **1.86** | 0.62 (`park`) |
| 25 | `bottomless_pit` | `HELD_OUT_EXTENDED` | **100%** (`100/100`) | 2073 (`+1.06`) | 21.15 (`+0.17`) | 20.16 (`+0.23`) | 51 | 1 | 1.34 | **0.34** (`riverside`) | 1.62 | **2.06** | 0.34 (`riverside`) |

### 3.2 Why Distance Is *Asymmetric*: Short-Track OOD Maps Score `98%–100%`, Long-Track OOD Maps Fail

| Metric vs `r16_s1_gen` `OOD25` WR (`n = 25`) | Pearson `r` | Interpretation |
|:---|---:|:---|
| `r16_s1_gm_avg_r` | **`-0.8659`** | Strongest predictor: maps that force R20+ games expose `SMFC=0` cash hoarding |
| `sent_rbs` | **`-0.6994`** | Longer sent travel time kills R13 liquidation all-ins and forces R20+ checks |
| `sent_path_len` | **`-0.6890`** | Matches `docs/btdb_live_r17_audit.md`; `>=1,900 px` maps hold `79.1%` of all losses |
| `ai_rbs` | **`-0.6518`** | Correlates with game duration; `bloon_circles`/`battle_park` exceed `R17` `ai_rbs` max |
| `dart_cov132_top8` | **`-0.3849`** | Loop/crossing density amplifies R13 bot defense survival & late-game micro demands |
| `nn_r17_euclid` | **`-0.2063`** | Weak undirected correlation because *short* extreme outliers (`mine`, `off_piste`, `mountain_pass`, `hydro_dam`) win `99%–100%`! |
| `mahal_cent_w` | **`-0.0995`** | Symmetric distance treats short multi-lane maps (`+5.6 σ` on `max_lanes`, `99%–100%` WR) identically to long maps (`bloon_circles`, `70%` WR) |

**Key Insight:** `bloon_circles` is simultaneously the **#3 farthest `OOD25` map by nearest-neighbor Euclidean distance (`2.39`, nearest=`vortex`)**, **#5 by Mahalanobis distance (`5.09`)**, and the **#1 extreme positive-length outlier (`sent_path_len z = +3.54`, `ai_rbs z = +3.72`)**. Meanwhile, `battle_park` (`nnE = 0.87` to `vortex`), `battle_river` (`nnE = 1.11` to `marsh`), and `yin_yang` (`nnE = 0.62` to `park`) appear geometrically moderate in 6D distance **only because `same_paths` (`obs[801]`) and `D_map=48` Ace/Dart topology are outside those 6 scalars** — once `same_paths = True` is accounted for, **`bloon_circles`, `battle_park`, and `battle_river` have ZERO long-track `sp==ap=Y` neighbors in `R17_POOL_GEN_24`** (longest is `inlets = 1,757 px`, `500–1,285 px` shorter!).

---

## Part 4: Feature-Normalization & Saturation Audit (`obs.rs`, `map.rs`, `placement_oracle.rs`, `cand_map_summary.py`)

### 4.1 `obs[796:802]` (`V3_MAP_SCALAR`, `crates/btdb-sim/src/obs.rs:1020-1028` & `crates/btdb-py/src/lib.rs:133-139`)

Exact Rust formula (copied verbatim into both `extract_observation_v4` and `StaticPlacementCache::v3_tail_bf16`):

```rust
out[0] = (map.ai_rbs(red_spd) * (1.0 / 25.0)).clamp(0.0, 2.0);      // obs[796]
out[1] = (map.sent_rbs(red_spd) * (1.0 / 25.0)).clamp(0.0, 2.0);    // obs[797]
out[2] = (map.num_ai_lanes() as f32 * 0.25).clamp(0.0, 2.0);        // obs[798]
out[3] = map.water_frac.clamp(0.0, 1.0);                            // obs[799]
out[4] = (zones.max_farm_slots as f32 * (1.0 / 16.0)).clamp(0.0, 1.0); // obs[800]
out[5] = if map.same_paths { 1.0 } else { 0.0 };                    // obs[801]
```

| Obs Idx | Feature | Clamp | All-66 `[min, max]` | `R17_POOL_GEN_24` `[min, max]` (`μ ± σ`) | `OOD25` `[min, max]` | Saturated Maps | `OOD25` OOB Maps (`R17` range) | Diagnosis |
|:---:|:---|:---:|:---:|:---:|:---:|---:|:---|:---|
| `796` | `ai_rbs / 25.0` | `[0, 2]` | `[0.316, 1.324]` | `[0.532, 1.087]` (`0.767 ± 0.172`) | `[0.316, 1.324]` | `0/66` | `battle_park` (1.11), `bloon_circles` (1.32), `indoor_pools` (0.32), `leaky_pipes` (0.47) (+3 more) | **NO clamp saturation**, but **HIGH-END OOB** on `bloon_circles` (`1.324`) & `battle_park` (`1.113`) + 5 short maps (`0.316–0.470`)! |
| `797` | `sent_rbs / 25.0` | `[0, 2]` | `[0.275, 1.604]` | `[0.388, 1.604]` (`0.798 ± 0.277`) | `[0.275, 1.324]` | `0/66` | `ink_blot` (0.35), `mine` (0.37), `off_piste` (0.27), `zen_garden` (0.36) | **NO clamp saturation** (`roadblock = 1.604` covers high end); 4 short maps OOB low (`0.275–0.372`), all win `98%–100%`. |
| `798` | `num_ai_lanes * 0.25` | `[0, 2]` | `[0.250, 0.500]` | `[0.250, 0.250]` (`0.250 ± 0.000`) | `[0.250, 0.500]` | `0/66` | `indoor_pools` (0.50), `off_piste` (0.50) | **DEAD CONSTANT `0.250` (`σ = 0.000`)** across all 41 non-`OOD25` maps! Ignores `num_sent_lanes()` (`a_game` `1/2` reads `0.250`); jumps to `0.500` on `off_piste`/`indoor_pools`. |
| `799` | `water_frac` | `[0, 1]` | `[0.000, 0.272]` | `[0.000, 0.272]` (`0.030 ± 0.054`) | `[0.000, 0.253]` | `0/66` | None | Clean (`0` saturated, `0` OOB); `ghostly_coast = 0.272` brackets `wizard_s_keep = 0.253` & `ice_flow = 0.238`. |
| `800` | `max_farm_slots / 16.0` | `[0, 1]` | `[0.125, 1.000]` | `[0.125, 1.000]` (`0.904 ± 0.196`) | `[0.188, 1.000]` | `43/66` | None | **HEAVY SATURATION: `43 / 66` (`65.2%`) maps pin at `1.000`!** Erases capacity difference between `offside` (`128`), `bloon_circles` (`101`), `battle_park` (`65`), and `vortex` (`62`). |
| `801` | `same_paths` | `{0, 1}` | `[0.000, 1.000]` | `[0.000, 1.000]` (`0.156 ± 0.363`) | `[0.000, 1.000]` | `16/66` | None | Binary (`16 / 66` maps = `1.0`). **Interaction blind spot:** all 5 `same_paths=1` maps in `R17` are `<= 19.24` RBS, while 3 of worst `OOD25` maps have `same_paths=1` AND `23.8–33.1` RBS! |

**Additional `obs.rs` Map-Scaling Note:** Bloon histograms (`obs[28:220]` AI, `obs[802:994]` Sent, `obs[1030:1094]` `lead_frac`) normalize bloon position by `frac = (b.dist / path.total_length).clamp(0.0, 0.9999)` into `16` progress buckets. That makes bloon progress **scale-invariant**: a rush at bucket `8/16` (`50%`) is **`16.55 s` from exit on `bloon_circles`** vs **`7.16 s` on `offside`**. Consequently, the network can ONLY infer actual time-to-exit (and whether an R13 liquidation will kill before counter-rush arrives) from **`obs[796:798]` (`ai_rbs/25`, `sent_rbs/25`)** — because `D_map=48` contains **zero** absolute track-length or RBS features!

### 4.2 Upstream Clamps in `map.rs` & `placement_oracle.rs` Feeding `D_map=48`

Before `rl/cand_map_summary.py` ever pools `cand_feats`, **four upstream normalizations/clamps** distort or erase long-map signal:

1. **Silent Track-Coverage Under-Counting Above `2,400 px` (`crates/btdb-sim/src/map.rs:860`):**
   - `build_dense_track_samples()` computes `let n_steps = ((path.total_length / 6.0).ceil() as usize).clamp(24, 400);`, then `compute_spatial_grid()` (`map.rs:1794-1834`) adds a **hardcoded `6.0` px per sample** to `cov55`, `cov132`, and `straight`!
   - Exactly **3 maps in the entire 66-map roster exceed `2,400 px`** — and 2 of them are top-3 `OOD25` failure maps:
     - **`bloon_circles` (`3,042.4 px`):** actual sample spacing = `7.63 px` -> `cov55`, `cov132`, and `straight` are systematically **under-counted by `-21.1%` (`0.789×`)**!
     - **`battle_park` (`2,568.7 px`):** actual spacing = `6.44 px` -> **under-counted by `-6.6%` (`0.934×`)**.
     - **`vortex` (`2,472.2 px` Sent / `2,376.1 px` AI):** Sent distinct segments **under-counted by `-2.9%` (`0.971×`)**.
2. **Combat Oracle Rollout Truncation at `1,200` Ticks = `20.0 s` (`crates/btdb-sim/src/placement_oracle.rs:866`):**
   - `max_ticks = (((spawn_span_s + max_rbs / min_speed_mult + 1.5) * 60.0).ceil() as u32).clamp(160, 1200)` caps EVERY oracle evaluation at `20.0 s`.
   - For `DartJugg`, `DartSmfc`, and `AceOds` (`min_speed_mult = 0.95`), **`60 / 66` maps exceed `1,200` raw ticks**! On **`bloon_circles` (`33.10` RBS)**, raw ticks = `2,529`, so slow Ceramic/Lead/MOAB waves only traverse **`57.4%` of the track** before cutoff (even `DartTrip` at `min_speed_mult = 1.75` hits `1,507 > 1,200` ticks on `bloon_circles`!). On `roadblock` (`40.09` RBS) waves stop at `47.4%`; on `battle_park` (`27.82` RBS) at `68.3%`; on `battle_river` (`23.82` RBS) at `79.8%`. Back-of-track spots near `frac > 0.60` therefore get systematically under-scored in the oracle cache on ultra-long maps.
3. **Per-Map Max-Score Normalization (`placement_oracle.rs:1545-1620`):**
   - Every oracle combat role score (`dart_trip`, `dart_jugg`, `dart_smfc`, `score_ai`, `score_sent`, `ace_micro`, `ace_passive`, `farm_total`) is divided by that map's own `max_score` (`1.0 / max_trip`, etc.). Thus **all 21 role/score dimensions in `D_map=48` are completely scale-invariant to track length and RBS** — a `3,042 px` map and a `925 px` map both normalize their best spot to `1.0`.
4. **Spatial-Cell Hard Clamps at `2.0` (`map.rs:1859`) & `cov132_high` Saturation at `1.20` (`rl/cand_map_summary.py:216`):**
   - `cov132 = (cov132_px / 500.0).clamp(0.0, 2.0)` saturates at `1,000 px` of covered track (`7 / 66` maps hit `2.000`: `area_52` `10/128`, `shallow_river` `6/128`, `wizard_s_keep` `6/61`, `ink_blot` `2/128`, `lily_pads` `2/117`, `moon_landing` `2/128`, `bloon_circles` `1/128` — and `bloon_circles` would saturate far more spots without the `-21.1%` `n_steps=400` under-count!).
   - `straight = (straight_px / 260.0).clamp(0.0, 2.0)` saturates at `520 px` (`6 / 66` maps hit `2.000`, led by `bloon_circles` with `5/128` spots at `2.000`).
   - `cov132_high = ((cov132 - 0.80) / 0.40).clamp(0.0, 1.0)` clips every candidate with `cov132 >= 1.20` (`>= 600 px` covered track) to `1.0` (`53.1%` of Dart candidates on `mondrian`, `43.8%` on `a_game`, `36.1%` on `wizard_s_keep`, `25.0%` on `mayan_temple`, `21.1%` on `bloon_circles` and `vortex`).
   - **Final `rl/cand_map_summary.py:259` `.clamp(-2.0, 2.0)`:** Never clips any additional dimension beyond upstream `[0, 2]` clamps (`all 48 dims` across all 66 maps lie in `[-0.702, 2.000]`, zero NaNs/Infs).

### 4.3 Complete 48-Dimension `rl/cand_map_summary.py` Saturation & `OOD25` Extrapolation Audit

| Dim | Feature Name | `R17_POOL_GEN_24` `[min, max]` (`μ ± σ`) | `OOD25` `[min, max]` | `=2.0` / `=1.0` / `=0.0` (All 66) | `OOD25` OOB | Max `|z|` (`OOD25` Map) | `r` w/ `s1` WR |
|---:|:---|:---:|:---:|:---:|---:|:---|---:|
| `00` | `dart_valid_frac` | `[0.711, 1.000]` (`0.972 ± 0.073`) | `[0.273, 1.000]` | `0 / 54 / 0` | 5 | **9.63** (`shipwreck`) | -0.184 |
| `01` | `dart_cov55_mean` | `[0.079, 0.314]` (`0.182 ± 0.061`) | `[0.012, 0.309]` | `0 / 0 / 0` | 2 | 2.77 (`hydro_dam`) | -0.102 |
| `02` | `dart_cov55_max` | `[0.518, 1.364]` (`0.907 ± 0.213`) | `[0.273, 1.036]` | `0 / 0 / 0` | 2 | 2.98 (`shipwreck`) | -0.282 |
| `03` | `dart_cov55_top8` | `[0.477, 1.122]` (`0.701 ± 0.141`) | `[0.078, 0.890]` | `0 / 0 / 0` | 2 | **4.41** (`shipwreck`) | -0.203 |
| `04` | `dart_cov132_mean` | `[0.335, 1.126]` (`0.659 ± 0.172`) | `[0.101, 1.008]` | `0 / 0 / 0` | 1 | **3.24** (`hydro_dam`) | -0.170 |
| `05` | `dart_cov132_max` | `[0.948, 2.000]` (`1.361 ± 0.317`) | `[0.816, 2.000]` | `7 / 0 / 0` | 1 | 2.02 (`bloon_circles`) | **-0.489** |
| `06` | `dart_cov132_top8` | `[0.843, 2.000]` (`1.275 ± 0.298`) | `[0.488, 1.986]` | `1 / 0 / 0` | 1 | 2.65 (`hydro_dam`) | **-0.385** |
| `07` | `dart_straight_mean` | `[0.335, 0.913]` (`0.533 ± 0.145`) | `[0.080, 0.886]` | `0 / 0 / 0` | 3 | **3.13** (`hydro_dam`) | **-0.392** |
| `08` | `dart_straight_max` | `[0.923, 2.000]` (`1.353 ± 0.374`) | `[0.692, 2.000]` | `6 / 0 / 0` | 6 | 1.76 (`ice_flow`) | **-0.399** |
| `09` | `dart_straight_top8` | `[0.813, 1.998]` (`1.190 ± 0.314`) | `[0.389, 1.969]` | `0 / 0 / 0` | 4 | 2.55 (`hydro_dam`) | **-0.487** |
| `10` | `dart_bend_mean` | `[0.079, 0.609]` (`0.328 ± 0.146`) | `[0.039, 0.464]` | `0 / 0 / 0` | 3 | 1.98 (`hydro_dam`) | -0.045 |
| `11` | `dart_bend_max` | `[0.210, 2.000]` (`0.875 ± 0.410`) | `[0.157, 1.171]` | `1 / 0 / 0` | 2 | 1.75 (`yin_yang`) | -0.237 |
| `12` | `dart_bend_top8` | `[0.178, 1.691]` (`0.813 ± 0.374`) | `[0.149, 1.060]` | `0 / 0 / 0` | 1 | 1.78 (`yin_yang`) | -0.143 |
| `13` | `dart_cov132_high_mean` | `[0.007, 0.624]` (`0.201 ± 0.145`) | `[0.001, 0.505]` | `0 / 0 / 0` | 1 | 2.10 (`celtic_knot`) | -0.286 |
| `14` | `dart_dist_track_mean` | `[0.272, 0.606]` (`0.404 ± 0.074`) | `[0.267, 0.837]` | `0 / 0 / 0` | 2 | **5.84** (`hydro_dam`) | +0.112 |
| `15` | `dart_clearance_mean` | `[0.160, 0.618]` (`0.381 ± 0.108`) | `[0.180, 0.503]` | `0 / 0 / 0` | 0 | 1.86 (`celtic_knot`) | -0.136 |
| `16` | `dart_trip_mean` | `[0.515, 0.756]` (`0.648 ± 0.064`) | `[0.283, 0.820]` | `0 / 0 / 0` | 5 | **5.74** (`hydro_dam`) | +0.046 |
| `17` | `dart_jugg_mean` | `[0.545, 0.739]` (`0.679 ± 0.046`) | `[0.393, 0.780]` | `0 / 0 / 0` | 5 | **6.18** (`hydro_dam`) | -0.146 |
| `18` | `dart_smfc_mean` | `[0.745, 0.885]` (`0.813 ± 0.036`) | `[0.591, 0.904]` | `0 / 0 / 0` | 5 | **6.18** (`hydro_dam`) | **-0.350** |
| `19` | `dart_score_ai_mean` | `[0.727, 0.999]` (`0.854 ± 0.064`) | `[0.636, 1.233]` | `0 / 0 / 0` | 3 | **5.92** (`mine`) | +0.063 |
| `20` | `dart_score_ai_top8` | `[0.873, 1.272]` (`1.036 ± 0.081`) | `[0.954, 1.515]` | `0 / 0 / 0` | 2 | **5.89** (`mine`) | +0.171 |
| `21` | `dart_score_sent_mean` | `[0.736, 1.088]` (`0.865 ± 0.077`) | `[0.482, 0.989]` | `0 / 0 / 0` | 3 | **4.96** (`ink_blot`) | -0.168 |
| `22` | `dart_score_sent_top8` | `[0.883, 1.343]` (`1.055 ± 0.096`) | `[0.623, 1.390]` | `0 / 0 / 0` | 3 | **4.50** (`mine`) | +0.081 |
| `23` | `path_same_dir_err_mean` | `[0.000, 0.462]` (`0.270 ± 0.165`) | `[0.000, 0.531]` | `0 / 0 / 16` | 3 | 1.64 (`battle_park`) | **+0.384** |
| `24` | `path_rev_dir_err_mean` | `[0.000, 0.512]` (`0.165 ± 0.194`) | `[0.000, 0.729]` | `0 / 0 / 2` | 2 | 2.91 (`hydro_dam`) | -0.282 |
| `25` | `path_same_dir_prox_mean` | `[0.025, 1.000]` (`0.409 ± 0.314`) | `[0.000, 1.000]` | `0 / 16 / 1` | 1 | 1.88 (`battle_park`) | **-0.462** |
| `26` | `path_rev_dir_prox_mean` | `[0.126, 1.000]` (`0.638 ± 0.384`) | `[0.015, 1.000]` | `0 / 3 / 0` | 4 | 1.63 (`hydro_dam`) | +0.260 |
| `27` | `path_score_asym_abs_mean` | `[0.000, 0.361]` (`0.110 ± 0.093`) | `[0.000, 0.702]` | `0 / 0 / 16` | 2 | **6.39** (`mine`) | +0.264 |
| `28` | `path_score_asym_signed_mean` | `[-0.263, 0.361]` (`0.011 ± 0.123`) | `[-0.702, 0.203]` | `0 / 0 / 16` | 2 | **5.82** (`mine`) | -0.135 |
| `29` | `farm_valid_frac` | `[0.039, 1.000]` (`0.727 ± 0.282`) | `[0.195, 1.000]` | `0 / 9 / 0` | 0 | 1.88 (`shipwreck`) | -0.151 |
| `30` | `farm_total_mean` | `[0.643, 0.922]` (`0.757 ± 0.066`) | `[0.598, 0.837]` | `0 / 0 / 0` | 1 | 2.42 (`space_station`) | +0.130 |
| `31` | `farm_non_interf_mean` | `[0.606, 0.882]` (`0.745 ± 0.087`) | `[0.528, 0.907]` | `0 / 0 / 0` | 5 | 2.51 (`space_station`) | -0.002 |
| `32` | `farm_non_interf_top8` | `[0.812, 1.000]` (`0.981 ± 0.042`) | `[0.727, 1.000]` | `0 / 39 / 0` | 1 | **5.99** (`shipwreck`) | -0.143 |
| `33` | `farm_pack_mean` | `[0.294, 0.610]` (`0.504 ± 0.083`) | `[0.232, 0.637]` | `0 / 0 / 0` | 3 | **3.28** (`snowy_castle`) | -0.204 |
| `34` | `farm_pack_max` | `[0.350, 0.837]` (`0.722 ± 0.110`) | `[0.350, 0.837]` | `0 / 0 / 0` | 0 | **3.39** (`snowy_castle`) | -0.259 |
| `35` | `farm_pack_top8` | `[0.294, 0.777]` (`0.684 ± 0.112`) | `[0.350, 0.790]` | `0 / 0 / 0` | 1 | 2.99 (`snowy_castle`) | -0.234 |
| `36` | `farm_dist_track_mean` | `[0.344, 0.696]` (`0.535 ± 0.106`) | `[0.338, 0.908]` | `0 / 0 / 0` | 3 | **3.51** (`hydro_dam`) | +0.137 |
| `37` | `farm_clearance_mean` | `[0.460, 0.790]` (`0.685 ± 0.075`) | `[0.456, 0.810]` | `0 / 0 / 0` | 4 | **3.05** (`celtic_knot`) | -0.034 |
| `38` | `farm_cov132_mean` | `[0.244, 0.967]` (`0.494 ± 0.221`) | `[0.032, 0.906]` | `0 / 0 / 0` | 2 | 2.09 (`hydro_dam`) | -0.047 |
| `39` | `ace_valid_frac` | `[0.305, 1.000]` (`0.894 ± 0.187`) | `[0.258, 1.000]` | `0 / 33 / 0` | 2 | **3.40** (`ice_flow`) | -0.221 |
| `40` | `ace_micro_mean` | `[0.737, 0.866]` (`0.817 ± 0.029`) | `[0.678, 0.913]` | `0 / 0 / 0` | 5 | **4.85** (`ink_blot`) | -0.132 |
| `41` | `ace_passive_mean` | `[0.472, 0.624]` (`0.552 ± 0.030`) | `[0.441, 0.721]` | `0 / 0 / 0` | 7 | **5.61** (`yin_yang`) | +0.097 |
| `42` | `ace_passive_max` | `[0.715, 0.902]` (`0.798 ± 0.036`) | `[0.647, 0.962]` | `0 / 0 / 0` | 4 | **4.56** (`mine`) | +0.044 |
| `43` | `ace_passive_top8` | `[0.652, 0.878]` (`0.762 ± 0.041`) | `[0.615, 0.937]` | `0 / 0 / 0` | 4 | **4.21** (`mine`) | +0.071 |
| `44` | `ace_micro_gain_mean` | `[0.201, 0.334]` (`0.265 ± 0.026`) | `[0.103, 0.350]` | `0 / 0 / 0` | 7 | **6.13** (`yin_yang`) | -0.242 |
| `45` | `ace_micro_gain_max` | `[0.398, 0.610]` (`0.510 ± 0.054`) | `[0.347, 0.651]` | `0 / 0 / 0` | 3 | **3.02** (`yin_yang`) | **-0.439** |
| `46` | `ace_micro_gain_top8` | `[0.362, 0.543]` (`0.464 ± 0.047`) | `[0.265, 0.604]` | `0 / 0 / 0` | 5 | **4.24** (`yin_yang`) | **-0.412** |
| `47` | `ace_cov132_mean` | `[0.280, 1.054]` (`0.608 ± 0.178`) | `[0.078, 0.895]` | `0 / 0 / 0` | 1 | 2.97 (`hydro_dam`) | -0.094 |

### 4.4 Exact `obs[796:802]` & `D_map=48` Vectors on the 9 Spotlight Maps

#### A. `obs[796:802]` Scalars & Upstream Saturation on the 9 Spotlight Maps

| Spotlight Map | Partition | `sent_px` | `obs[796]` `ai_rbs/25` | `obs[797]` `sent_rbs/25` | `obs[798]` `ai_lanes/4` | `obs[799]` `wat_frac` | `obs[800]` `farms/16` | `obs[801]` `same_p` | `n_steps` Scale | `cov132==2` / `>=1.2` | `D_map` OOB (`max |z|`) |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|
| `offside` | `OFFSIDE` | 1231.4 | 0.573 | 0.573 | 0.250 | 0.000 | **1.000** (sat) | 0 | 1.000× | `0` / `0` (`/128`) | 0 (`1.20`) |
| `vortex` | `TRAIN_R14` | 2472.2 | 1.087 | 1.131 | 0.250 | 0.021 | **1.000** (sat) | 0 | **0.971×** | `0` / `27` (`/128`) | 0 (`2.11`) |
| `roadblock` | `TRAIN_R14` | 1797.9 | 0.773 | 1.604 | 0.250 | 0.001 | **1.000** (sat) | 0 | 1.000× | `0` / `21` (`/128`) | 0 (`3.02`) |
| `bloon_circles` | `HELD_OUT_OOD9` | 3042.4 | **1.324*** | 1.324 | 0.250 | 0.004 | **1.000** (sat) | 1 | **0.789×** | `1` / `27` (`/128`) | **5** (`3.22`) |
| `battle_park` | `HELD_OUT_BP` | 2568.7 | **1.113*** | 1.113 | 0.250 | 0.013 | **1.000** (sat) | 1 | **0.934×** | `0` / `17` (`/128`) | **2** (`2.34`) |
| `battle_river` | `HELD_OUT_OOD9` | 2253.9 | 0.953 | 0.953 | 0.250 | 0.007 | 0.625 | 1 | 1.000× | `0` / `17` (`/128`) | 0 (`1.96`) |
| `yin_yang` | `HELD_OUT_OOD9` | 1919.3 | 0.779 | 0.779 | 0.250 | 0.076 | **1.000** (sat) | 0 | 1.000× | `0` / `0` (`/128`) | **10** (`6.13`) |
| `mayan_temple` | `HELD_OUT_EXTENDED` | 2143.7 | 0.645 | 0.934 | 0.250 | 0.055 | 0.625 | 0 | 1.000× | `0` / `32` (`/128`) | 0 (`1.77`) |
| `wizard_s_keep` | `HELD_OUT_EXTENDED` | 1453.8 | 0.642 | 0.642 | 0.250 | 0.253 | 0.312 | 1 | 1.000× | `6` / `22` (`/61`) | **2** (`6.83`) |

*`*` indicates `obs[796]` strictly exceeds `R17_POOL_GEN_24` max (`1.087` on `vortex`).*

#### B. Key `D_map=48` Dimensions Across All 9 Spotlight Maps (`†` = strictly OOB vs `R17_POOL_GEN_24`)

| Dim | Feature | `offside` | `vortex` | `roadblock` | `bloon_circles` | `battle_park` | `battle_river` | `yin_yang` | `mayan_temple` | `wizard_s_keep` |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `00` | `dart_valid_frac` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | **0.477†** |
| `04` | `dart_cov132_mean` | 0.484 | 0.812 | 0.771 | 0.752 | 0.737 | 0.650 | 0.542 | 0.788 | 0.839 |
| `05` | `dart_cov132_max` | 1.032 | 1.740 | 1.536 | 2.000 | 1.428 | 1.512 | 1.068 | 1.512 | 2.000 |
| `06` | `dart_cov132_top8` | 0.988 | 1.560 | 1.503 | 1.618 | 1.319 | 1.470 | 0.996 | 1.419 | 1.986 |
| `07` | `dart_straight_mean` | 0.393 | 0.768 | 0.492 | 0.886 | 0.733 | 0.608 | **0.269†** | 0.563 | 0.393 |
| `08` | `dart_straight_max` | 0.969 | 1.938 | 1.500 | 2.000 | 1.569 | 1.431 | 1.246 | 1.846 | 1.754 |
| `09` | `dart_straight_top8` | 0.865 | 1.618 | 1.232 | 1.962 | 1.408 | 1.318 | 1.030 | 1.486 | 1.359 |
| `10` | `dart_bend_mean` | 0.374 | 0.301 | 0.609 | 0.325 | 0.284 | 0.206 | **0.076†** | 0.256 | 0.340 |
| `11` | `dart_bend_max` | 1.024 | 0.586 | 1.413 | 1.104 | 0.520 | 0.504 | **0.157†** | 0.750 | 0.917 |
| `13` | `dart_cov132_high_mean` | 0.067 | 0.319 | 0.318 | 0.318 | 0.267 | 0.189 | 0.039 | 0.382 | 0.395 |
| `16` | `dart_trip_mean` | 0.618 | 0.756 | 0.669 | 0.645 | 0.698 | 0.595 | 0.529 | 0.596 | 0.623 |
| `17` | `dart_jugg_mean` | 0.720 | 0.707 | 0.678 | **0.749†** | 0.690 | 0.603 | **0.526†** | 0.728 | 0.606 |
| `18` | `dart_smfc_mean` | 0.777 | 0.826 | 0.849 | 0.874 | 0.838 | 0.819 | 0.819 | 0.808 | 0.796 |
| `21` | `dart_score_sent_mean` | 0.848 | 0.911 | 1.088 | 0.886 | 0.869 | 0.825 | 0.823 | 0.946 | 0.816 |
| `23` | `path_same_dir_err_mean` | 0.399 | 0.401 | 0.084 | 0.000 | 0.000 | 0.000 | 0.327 | 0.456 | 0.000 |
| `24` | `path_rev_dir_err_mean` | 0.000 | 0.039 | 0.379 | 0.476 | **0.512†** | 0.475 | 0.000 | 0.148 | 0.478 |
| `25` | `path_same_dir_prox_mean` | 0.221 | 0.195 | 0.690 | 1.000 | 1.000 | 1.000 | 0.203 | 0.179 | 1.000 |
| `26` | `path_rev_dir_prox_mean` | 1.000 | 0.843 | 0.133 | **0.067†** | 0.132 | 0.168 | 1.000 | 0.464 | 0.271 |
| `27` | `path_score_asym_abs_mean` | 0.080 | 0.097 | 0.361 | 0.000 | 0.000 | 0.000 | 0.088 | 0.202 | 0.000 |
| `29` | `farm_valid_frac` | 1.000 | 0.484 | 1.000 | 0.789 | 0.508 | 0.250 | 0.727 | 0.289 | 0.266 |
| `31` | `farm_non_interf_mean` | 0.826 | 0.633 | 0.803 | 0.725 | **0.573†** | 0.872 | 0.751 | 0.698 | 0.652 |
| `32` | `farm_non_interf_top8` | 1.000 | 0.891 | 1.000 | 1.000 | 0.972 | 1.000 | 1.000 | 1.000 | 0.999 |
| `37` | `farm_clearance_mean` | 0.746 | 0.633 | 0.726 | 0.659 | 0.510 | 0.602 | **0.810†** | 0.639 | 0.711 |
| `38` | `farm_cov132_mean` | 0.245 | 0.768 | 0.564 | 0.526 | 0.746 | 0.500 | 0.454 | 0.887 | 0.857 |
| `39` | `ace_valid_frac` | 1.000 | 0.984 | 1.000 | 1.000 | 0.891 | 0.648 | 0.984 | 0.750 | 0.352 |
| `40` | `ace_micro_mean` | 0.805 | 0.859 | 0.835 | 0.831 | 0.814 | 0.814 | 0.824 | 0.778 | 0.755 |
| `41` | `ace_passive_mean` | 0.540 | 0.561 | 0.539 | 0.480 | 0.552 | 0.497 | **0.721†** | 0.545 | 0.500 |
| `44` | `ace_micro_gain_mean` | 0.265 | 0.298 | 0.295 | **0.350†** | 0.262 | 0.317 | **0.103†** | 0.233 | 0.255 |
| `45` | `ace_micro_gain_max` | 0.520 | 0.584 | 0.554 | **0.651†** | 0.457 | 0.557 | **0.347†** | 0.503 | **0.611†** |
| `46` | `ace_micro_gain_top8` | 0.470 | 0.543 | 0.518 | **0.604†** | 0.413 | 0.513 | **0.265†** | 0.451 | 0.514 |
| `47` | `ace_cov132_mean` | 0.448 | 0.782 | 0.669 | 0.631 | 0.693 | 0.566 | 0.491 | 0.753 | 0.888 |

*(All 48 exact float32 values per map are persisted in [`logs/r17_map_geom/map_geometry_ood25_coverage.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r17_map_geom/map_geometry_ood25_coverage.json).)*

#### C. Per-Map Diagnostic Takeaways on the 6 Worst `OOD25` Maps

- **`bloon_circles` (`70%` WR, `30/86` losses):** Triple compounding failure — (1) `obs[796] = 1.324` extrapolates `+22%` above `R17` max (`1.087`) while `sent_path_len = 3,042 px` is `+3.54 σ` OOB; (2) `map.rs` `n_steps=400` silently shrinks its `cov55`/`cov132`/`straight` by `-21.1%` while `max_ticks=1200` truncates oracle waves at `57.4%` of the track; (3) `same_paths = 1.0` (`path_same_dir_prox = 1.0`) is paired with `33.10 RBS`, a regime unseen in `R17` (where all `same_paths=1` maps are `<= 19.24 RBS`); (4) `5/48` `D_map` dims are OOB (`ace_micro_gain_{mean,max,top8}` at `z = +3.22/+2.61/+2.98`, `dart_jugg_mean = 0.7493`, `path_rev_dir_prox = 0.0665`).
- **`battle_park` (`91%` WR, `9/86` losses):** `obs[796] = 1.113` exceeds `R17` max (`1.087`), `n_steps=400` clips coverage `-6.6%`, `same_paths = 1.0` at `27.82 RBS` (`+8.6 RBS` above `R17`'s longest `same_paths=1` map), and `farm_non_interf_mean = 0.573` is OOB low (`z = -1.98`).
- **`battle_river` (`89%` WR, `11/86` losses):** Zero `D_map=48` dims are OOB (`max|z| = 1.96`), proving its `11` losses are **NOT feature saturation** — they are pure training-distribution gap (`same_paths = 1.0` at `2,254 px` / `23.82 RBS` + tight `32` farm slots, matching dropped `race_track` `36` farm slots / `2,117 px`!).
- **`yin_yang` (`91%` WR, `9/86` losses):** **Extreme `D_map=48` outlier (`10/48` OOB dims, `max|z| = 6.13`)!** Its smooth circular S-curve produces the lowest `ace_micro_gain_mean` (`0.103`, `z = -6.13`) and highest `ace_passive_mean` (`0.721`, `z = +5.61`) of all 66 maps, plus lowest `dart_bend_{mean,max,top8}` and `dart_jugg_mean = 0.526` (`z = -3.32`), causing the map-summary residual to extrapolate on a map where `100%` of `r16_s1_gen` losses are R13 `J=0` liquidations.
- **`mayan_temple` (`93%` WR, `7/86` losses):** Zero `D_map=48` OOB (`max|z| = 1.77`), `obs[796:802]` all in-range — pure long-track (`2,144 px`, `23.36` RBS, `37` farm slots) R20–R22 & R13 liquidation deficit.
- **`wizard_s_keep` (`93%` WR, `7/86` losses):** **`dart_valid_frac = 0.477` (`61/128`, `z = -6.83` OOB)** — strictly lower than ALL `41` non-`OOD25` maps (lowest non-`OOD25` is `in_ruins = 91/128 = 0.711`), combined with `25.3%` water, `same_paths = 1.0`, and `6/61` Dart spots clamped at `cov132 = 2.000`.

---

## Part 5: Actionable Zero-Leakage R18 Recommendations

### 5.1 Recommended Zero-Leakage R18 `M=32` Map-Weight Schedules (Zero Code/Sim Changes)

All proposed schedules pass `rl.map_partitions.assert_zero_leakage(...)` with **`0 / 25` `OOD25` overlap**.

#### Option A (Primary Default): `R18_POOL_GEN_26` (`6× offside + 26 peers = 32 slots`, 21 unique maps)

- **Tier 1 — Long-Track Endurance Core (`>= 2,000 px`, `12/32 = 37.5%` incl. `riverside` `1,999.6 px`):**
  `vortex` (**×3**), `mondrian` (**×2**), `race_track` (**×2**, *restored*), `marsh` (**×2**), `bloonarius` (×1), `farmyard` (×1, *restored*), `riverside` (×1)
- **Tier 2 — Upper-Mid High-RBS / Tight-Land / High-Retrace (`1,732–1,928 px`, `6/32 = 18.8%`):**
  `in_ruins` (×1, `5` farm spots), `concrete_alley` (×1), `moon_landing` (×1, *restored*), `roadblock` (×1, *trimmed `2 -> 1`* since `44.8 px/s` speed outlier), `area_52` (×1, `3` loops / `7` xings), `lily_pads` (×1, `59%` retrace)
- **Tier 3 — Shared-Path `sp==ap=Y` Anchors (`6/32 = 18.8%`, restoring longest available `sp==ap=Y`):**
  `circuit_board` (**×2**, `1,798 px / 19.59 RBS`, *restored*), `inlets` (×1, `1,757 px`, `10.1%` water), `dreadbloon` (×1, `1,716 px`), `sprinkler` (×1), `ghostly_coast` (×1, `27.2%` water)
- **Tier 4 — Multi-Lane & Winding Diversity (`2/32 = 6.2%`):**
  `shapes` (×1, `ai_rbs = 25.14`), `a_game` (×1, sole non-`OOD25` multi-lane)
- **Home Anchor (`6/32 = 18.8%`):** `offside` (**×6**, down from `8×` in R17 because Offside minimax is carried by `deploy_router.json`'s dedicated `offside` portfolio while `s1_gen` serves all `65` other maps!)

#### Option B (`obs[796]`-Bracketed Variant): `R18_POOL_GEN_26_INTERCH`

- Identical to Option A, swapping `1×` of `circuit_board` for `1×` **`interchange`** (`POOL_RESERVE` / `TRAIN_PRIOR`, `ai_rbs = 30.10 -> obs[796] = 1.204`).
- **Benefit:** Raises training `obs[796]` max from **`1.087 -> 1.204`**, completely eliminating `battle_park` (`1.113`) high-end OOB and cutting `bloon_circles` (`1.324`) `obs[796]` extrapolation overshoot in half (`+0.237 -> +0.120`).
- **Trade-off:** `interchange` is a `43.3 px/s` speed-scaling map (`sent_px = 783 px`), so keep it at `1/32` (`3.1%`) max.

#### Specialist Pool Update: `R18_POOL_SPEC_16` (`16× offside + 16 peers = 32 slots`)

- Peers: `vortex` (**×2**), `mondrian`, `race_track`, `marsh`, `bloonarius`, `farmyard`, `riverside`, `in_ruins`, `concrete_alley`, `roadblock`, `circuit_board`, `inlets`, `lily_pads`, `ghostly_coast`, `a_game` (raises `>= 2,000 px` slots from `4 -> 7` [`8` `>= 1,999 px`] and `>= 20 RBS` slots from `7 -> 11`).

#### Quantitative Before / After Pool Comparison (`M = 32`, Verified Zero-Leakage)

| Pool (`M=32`) | Uniq | `offside` | `>=2k px` (`>=1999`) | `>=20 RBS` | Mean `sent_px` | p90 `sent_px` | Mean `sRBS` | Max `aRBS` | `sp==ap=Y` (`max px`) | `OOD25` Mahal | Top-6 Mahal | `bc` `px z` | `bp` `px z` |
|:---|---:|---:|:---:|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| `R16_POOL_GEN_23` | 23 | 9 | `6` (`7`) | 12 | `1,651` | `2,105` | `19.78` | `27.17` | `6` (`1,798`) | `3.58` | `3.69` | `+3.62` | `+2.39` |
| `R17_POOL_GEN_24` | 23 | 8 | `5` (`6`) | 12 | `1,659` | `2,105` | `19.95` | `27.17` | `5` (`1,757`) | `3.44` | `3.45` | `+3.54` | `+2.33` |
| **`R18_GEN_A` (Primary)** | 21 | 6 | **`11` (`12`)** | **16** | **`1,785`** | **`2,324`** | **`20.76`** | `27.17` | **`6` (`1,798`)** | `3.43` | **`3.30`** | **`+2.95`** | **`+1.84`** |
| **`R18_GEN_B` (+`interch`)** | 22 | 6 | **`11` (`12`)** | **16** | `1,753` | **`2,324`** | `20.71` | **`30.10`** | `5` (`1,798`) | **`3.20`** | **`3.13`** | **`+2.80`** | **`+1.77`** |
| `R17_POOL_SPEC_16` | 17 | 16 | `4` (`4`) | 7 | `1,501` | `2,049` | `17.74` | `27.17` | `4` (`1,757`) | `3.92` | `4.09` | `+4.02` | `+2.78` |
| **`R18_SPEC_16` (Long)** | 16 | 16 | **`7` (`8`)** | **11** | **`1,571`** | **`2,116`** | **`18.50`** | `27.17` | `3` (`1,798`) | `4.08` | `4.21` | **`+3.33`** | **`+2.26`** |

### 5.2 Feature & Curriculum Recommendations (Strictly Separating Zero-`sim_hash` vs Breaking Changes)

| Lever | `sim_hash` Impact | Oracle Cache Impact | Warm-Start Compat | Recommendation for R18 |
|:---|:---:|:---:|:---:|:---|
| **1. `R18_GEN_A` / `R18_GEN_B` map pool + R19–R22 MOAB/BFB forks on `vortex`/`mondrian`/`race_track`/`marsh`** | **ZERO** | **ZERO** | **100% Exact** | **DO IN R18 (Highest ROI):** Directly addresses `93.8%` of remaining `OOD25` losses (`R13 J=0` liquidation on long tracks + `R20–R22 SMFC=0` cash hoarding) with zero breaking changes. |
| **2. Python-side `cand_map_summary` outlier clamping / z-regularization (`yin_yang` `z=-6.13`, `wizard_s_keep` `z=-6.83`)** | **ZERO** | **ZERO** | Soft (re-fine-tune) | **OPTIONAL R18 ABLATION:** `CandMapSummaryResidual` already has `LayerNorm(48)`, which keeps activation norms bounded, so hard feature edits are unnecessary unless R17 Gen-8 still shows `yin_yang`/`wizard_s_keep` regressions. If ablated, prefer light `dart_valid_frac` / `ace_micro_gain` dropout or synthetic candidate subsampling (`0.45–1.00`) in Python rather than changing the `D_map=48` schema. |
| **3. Fix `map.rs:860` `n_steps.clamp(24, 400)` (`-21.1%` coverage bias on `bloon_circles`) & `placement_oracle.rs:866` `max_ticks.clamp(160, 1200)`** | **CHANGES** (`SpatialGrid`) | **REBUILD ALL 66** | Breaks cached oracle alignment | **DEFER TO NEXT SIM VERSION (`v2026.6`):** Real bugs, especially `n_steps=400` (`cov += actual_step_px` instead of hardcoded `6.0`) and `max_ticks` cap (`2400` or unclamped `3000`), but fixing them changes `SpatialGrid` and invalidates all 66 `*_k128_f17_v2.json` caches. Not worth breaking R18 warm-start from R17 checkpoints! |
| **4. Fix `obs[798]` (`max(ai_lanes, sent_lanes)*0.25`) & uncap `obs[800]` (`valid_farm/128`)** | **CHANGES** (`obs`) | **ZERO** | Breaks `obs` distribution | **DEFER TO `v2026.6`:** `obs[798]` only affects `off_piste` (`100%` WR) and `indoor_pools` (`99%` WR), and `D_map[29]` (`farm_valid_frac`) already supplies unclipped farm capacity `[0.039, 1.000]` to the policy! |

### 5.3 Bottom Line for R18 Planning

1. **No `obs[796:798]` clamp saturation exists on `bloon_circles` or `battle_park`** — the `r = -0.689` length-vs-WR failure is driven primarily by **training-pool exposure & curriculum** (only `15.6%` `>= 2,000 px` slots in `R17_POOL_GEN_24`, `0` `same_paths=True` maps above `1,757 px`, `obs[796]` OOB above `1.087`, and missing R19–R22 MOAB/BFB forks on long tracks), amplified on `bloon_circles` by the hidden `-21.1%` `n_steps=400` coverage under-count and `1,200`-tick oracle wave truncation.
2. **Zero-`sim_hash`, zero-leakage R18 action:** Deploy `R18_GEN_A` (or `R18_GEN_B` with `1× interchange` to bracket `obs[796]`), restoring `race_track`×2, `farmyard`, `circuit_board`×2, and `moon_landing`, raising `>= 2,000 px` exposure to `34.4%` (`37.5%` `>= 1,999 px`), and pairing it with R19–R22 MOAB/BFB mid-game forks on `vortex`/`mondrian`/`race_track`/`marsh` inside the generalist seed.
