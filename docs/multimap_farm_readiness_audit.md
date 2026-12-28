# Multi-Map Banana Farming Readiness Audit (Pre-Stage M1.0)

**Date:** `2026-12-28`  
**Execution Mode:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `RAYON_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `torch.set_num_threads(2)`), 100% read-only on all source/config/checkpoint files.  
**Authoritative Sources Audited:** [`docs/map_geometry_ood25_coverage.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/docs/map_geometry_ood25_coverage.md), [`docs/r18_stage0_prespec.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/docs/r18_stage0_prespec.md), [`rl/map_partitions.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/rl/map_partitions.py), [`crates/btdb-sim/src/bots.rs`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/bots.rs), [`crates/btdb-sim/src/placement_oracle.rs`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/placement_oracle.rs), [`crates/btdb-sim/src/state.rs`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/state.rs), [`crates/btdb-sim/src/v5_mdp.rs`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/v5_mdp.rs), [`crates/btdb-py/src/lib.rs`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-py/src/lib.rs), [`data/towers.toml`](file:///C:/Users/Chris/.t3/projects/btdneryx/data/towers.toml), `data/oracle_cache/*_k128_f17_v2.json` (all 66 active maps), and [`checkpoints_offside_farm_s4/farm_s4_wB/ckpt_u950.pt`](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_offside_farm_s4/farm_s4_wB/ckpt_u950.pt).

---

## Executive Summary

1. **Zero-Shot Offside-to-Multi-Map Farming Transfer Is Already Strikingly Strong on Medium & Scarce-Land Maps (`84%–89%` Mean WR), But Splits Cleanly Into Two Exact Failure Regimes:**
   - Probing [`farm_s4_wB/ckpt_u950.pt`](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_offside_farm_s4/farm_s4_wB/ckpt_u950.pt) (`oracle_ptr`, `D_map=48`, trained 100% Offside-only) zero-shot across 10 diverse non-Offside maps (16g/map vs `DfaRef(26)` and `NfmBot(9)`):
     - **Medium & Scarce-Land Maps (`circuit_board`, `in_ruins`, `shipwreck`, plus `offside`):** **`87.5%–93.8%` WR vs `DfaRef`** (`75.0%–87.5%` vs `NfmBot`), **`100%` EarlyFarm (`<= R5`)**, **`Max 2-0+ = 2.00–2.19`**, `Conv = 1.00`. On `in_ruins` (`maxP=2`), `farm_s4_wB` actually *out-farms* `DfaReferenceBot` (`2.00` vs `1.00` farms, `87.5%` WR) because it places farms before defense towers claim the second legal spot; on `shipwreck` (`OOD25`, `maxP=4`), `D_map=48` naturally modulates `P(PlaceFarm|R1-4)` down from `88.2%` to `31.0%` while winning **`93.8%` vs `DfaRef`** and **`81.2%` vs `NfmBot`**.
     - **Failure Regime A — Long & Ultra-Long Maps (`vortex`, `marsh`, `battle_park`, `bloon_circles`):** WR drops to **`12.5%–56.2%` vs `DfaRef`** (`31.2%–62.5%` vs `NfmBot`). Early farming transfers cleanly (`EF = 100%`, `Mx20 = 2.06–2.56`), and games reach `AvgR = 27.4–31.0`, **but `farm_s4_wB` builds `0.00` `4-2` BRFs across all 59 R22+ games** (`Peak 3-0+ = 0.19–0.69` vs `DfaRef`'s `2.00–3.00` Republics + `1.00` BRF) and gets outscaled on R25–R31.
     - **Failure Regime B — Ultra-Short & Multi-Lane Maps (`a_game` `9.70 RBS / 1v2L`, `zen_garden` `8.93 RBS`, `indoor_pools` `10.59 RBS / 2v1L`):** WR collapses to **`0.0%–18.8%` vs `NfmBot`** (`AvgR = 5.9–8.1`!) and **`25.0%–62.5%` vs `DfaRef`**. The Offside-trained policy fires `P(PlaceFarm|R1-4) = 84.5%–96.5%` blindly into R1–R7 Grouped Reds/Blues/Greens/Yellows and dies before Farm #1 upgrades to `2-0`.
2. **Every Non-Offside Map Is Strictly Tighter Than Offside, and `in_ruins` (`R18_GEN_B`) Is a Hard-Cap Outlier (`maxP = 2`, `aftCore = 1`):**
   - **`offside` is the #1 most spacious farm-packing map of all 66 maps** (`valid_f = 128`, `maxP = 42` non-overlapping farms at `2 × 28 px = 56 px`, `aftCore = 35/39`, `0%` water).
   - Across `R18_GEN_B` (`22` unique maps, `0%` `OOD25` overlap), `21/22` maps fit `>= 11` farms (`>= 8` after core defense), **except `in_ruins` (`valid_f = 5`, `F16 = 2`, `maxP = 2`, `aftCore = 1`)**. Across `OOD25` (`25` strictly held-out maps), **`shipwreck` (`maxP = 4`, `aftCore = 3`, `ni = 0.53`)**, **`ice_flow` (`maxP = 7`, `aftCore = 5`)**, and **`treasure_hunt` (`maxP = 7`, `aftCore = 6`)** are the tightest scarce-farm tests.
3. **Three Concrete Rust `DfaReferenceBot` Bugs Confirmed Both Statically and Empirically (All Fixable With Zero `sim_hash` Drift):**
   - **Bug 1 (CRITICAL — Ultra-Short Map R6–R9 Collapse):** `DfaReferenceBot` goes **`0/16` (`0.0%` WR)** against BOTH `TfwBot(7)` and `NfmBot(9)` on `a_game` (R8–R9), `zen_garden` (R6–R8), and `indoor_pools` (R7–R8). It builds `2` Farms (`F20 + F00/F10`) while `tb_trigger` (`bots.rs:5835-5865`) completely gates off Tower Boost before R8 and never sells a Farm to stop R6–R8 eco-spam on `< 11.5 RBS` / multi-lane tracks. Running unpatched `DfaRef` DAgger on `a_game` (`R18_GEN_B`) will teach suicidal greedy openings.
   - **Bug 2 (HIGH — `in_ruins` R9–R11 Total Freeze & R18–R25 Rebuild Starvation):** On `in_ruins`, `DfaReferenceBot`'s core towers leave only `1` legal farm spot (`aftCore = 1`). At [`bots.rs:7370-7385`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/bots.rs#L7370-L7385), `farms.len() < 2` hits `pick_spot(FarmPack) == None` and executes an **unconditional `return;`**, paralyzing `DfaRef` for **`66 / 70` macro frames (`19.8s`, 0 actions across R9–R11)**. At [`bots.rs:7533`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/bots.rs#L7533), `r20_calm_farm_rebuild_prio` checks `n_plant_plus < 2` without checking `pick_spot(FarmPack).is_some()`, starving fan darts/ODS/camo for **`164 / 217` (`75.6%`)** of R18–R25 frames and yielding **`0.00` `4-2` BRFs**.
   - **Bug 3 (MEDIUM — `expert_dfa_ref_v5_labels_into` Atomic Multi-Action Lag):** In [`crates/btdb-py/src/lib.rs:7655-7672`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-py/src/lib.rs#L7655-L7672), V5 DAgger extracts only `raw_acts[0]`. While **R1–R19 farming labels are 100% lossless** (`EF%`, `Mx20`, `30@18`, `42@22` match native `DfaRef` identically on all 11 maps with zero crashes), late-game atomic Buy-Nuke-Sell GZ / Buy-Resell SMFC sequences stretch across 3–7 macro ticks (`0.9s–2.1s`), causing `DfaRef(V5-P0)` to go `0/16` against native `DfaRef(P1)` in mirrors and drop `circuit_board` vs `TfwBot` (R20) and `bloon_circles` vs `NfmBot` (R26).

---

## Part 1: Canonical Map Pool Confirmation (`R18_GEN_B` vs `OOD25`)

Verified directly against [`rl/map_partitions.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/rl/map_partitions.py) and [`docs/map_geometry_ood25_coverage.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/docs/map_geometry_ood25_coverage.md) (`assert_zero_leakage` = **0 / 25** overlap):

- **`R18_GEN_B` Training Pool (`22` unique maps, `32` slots, `0%` `OOD25` overlap):**
  - *Home (`6/32` = 18.75%):* `offside` (×6).
  - *Tier 1 Long Endurance `>= 1,999 px` (`12/32` = 37.5%):* `vortex` (×3), `mondrian` (×2), `race_track` (×2), `marsh` (×2), `bloonarius` (×1), `farmyard` (×1), `riverside` (×1).
  - *Tier 2 Upper-Mid / Scarce / Loop (`6/32` = 18.75%):* `in_ruins` (×1), `concrete_alley` (×1), `moon_landing` (×1), `roadblock` (×1), `area_52` (×1), `lily_pads` (×1).
  - *Tier 3 Shared-Path `sp==ap=Y` + `obs[796]` Bracket (`6/32` = 18.75%):* `circuit_board` (×1), `interchange` (×1, `ai_rbs = 30.10`), `inlets` (×1), `dreadbloon` (×1), `sprinkler` (×1), `ghostly_coast` (×1, `27.2%` water).
  - *Tier 4 Winding & Multi-Lane (`2/32` = 6.25%):* `shapes` (×1), `a_game` (×1, `1/2` lanes).
- **`OTHER_NON_OOD` Unused Reserve (`19` unique maps, `0%` `OOD25` overlap):** `baggage_claim`, `battle_sands`, `blastapopoulos`, `cards`, `frozen_river`, `glacier_melt`, `hot_tub`, `industrial_zone`, `park`, `patch`, `pinball_wizard`, `shallow_river`, `shipyard`, `snowfall`, `super_monkey_lane`, `swamp`, `swan_lake`, `yellow_brick_road` (plus note `battle_sands` from `TRAIN_R14` and 18 from `POOL_RESERVE`; total non-OOD = `22 + 19 = 41`).
  - **Note for Multi-Map Farming:** `R18_GEN_B` contains **only ONE short map `< 1,200 px`** with short `sent_rbs` (`a_game`, `9.70` RBS, `1/32 = 3.1%` weight; `interchange` is `18.08` sent RBS due to slow speed, `ghostly_coast` is `13.30` RBS). Adding 1–2 short single-lane non-OOD maps from `OTHER_NON_OOD` (`glacier_melt` `10.95` RBS / `1,033 px`, `industrial_zone` `11.57` RBS / `979 px`, or `shipyard` `12.66` RBS / `1,123 px`) is a clean zero-leakage option if Stage M1.0 needs stronger short-map farm-vs-defend discipline.
- **`OOD25` Strictly Held-Out Test Pool (`25` unique maps — NEVER in training specs):**
  - `HELD_OUT_OOD9` (9): `indoor_pools`, `off_piste`, `zen_garden`, `mountain_pass`, `hydro_dam`, `shipwreck`, `yin_yang`, `battle_river`, `bloon_circles`.
  - `HELD_OUT_BP` (1): `battle_park`.
  - `HELD_OUT_EXTENDED` (15): `ink_blot`, `mine`, `leaky_pipes`, `temple`, `space_station`, `the_rift`, `ice_flow`, `wizard_s_keep`, `celtic_knot`, `snowy_castle`, `wattle_resorts`, `bottomless_pit`, `dungeon`, `treasure_hunt`, `mayan_temple`.

---

## Part 2: 66-Map Banana Farm Oracle & Packing Geometry Audit

From [`data/towers.toml`](file:///C:/Users/Chris/.t3/projects/btdneryx/data/towers.toml) and [`crates/btdb-sim/src/state.rs:315-333`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/state.rs#L315-L333), tower-to-tower legality requires center distance `>= r_1 + r_2` with `r_farm = 28.0 px` (`2 × r_farm = 56.0 px`), `r_dart = 8.0 px` (`farm + dart = 36.0 px`), and `r_ace = 18.0 px` (`farm + ace = 46.0 px`). From [`crates/btdb-sim/src/placement_oracle.rs:1470-1474`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/placement_oracle.rs#L1470-L1474), each map's `*_k128_f17_v2.json` oracle stores up to `K = 128` Banana Farm candidates (80% `farm_pack` non-interference + 20% farthest-point coverage, 24px NMS).

We computed for all **66 active maps** (`offside` hash `1978f5d76379`):
- **`vF`**: Valid Banana Farm oracle candidates out of `128`.
- **`F16`**: `TacticalZones::max_farm_slots` (capped at `16`, feeds `obs[800] = F16 / 16.0`).
- **`dfaP`**: Exact non-overlapping farms placed greedily in `DfaReferenceBot`'s exact `order_farm_pack` (`farm_total_norm` desc).
- **`maxP`**: Max independent set (non-overlapping `>= 56 px`) across the oracle's `vF` candidates (min-degree peeling + 5 sweeps).
- **`aftCore` (`dfa / max`)**: Non-overlapping farms still legally placeable *after* `DfaReferenceBot`'s core 4 Darts (`Trip`, `TripExit`, `Jugg`, `JuggExit`) + 1 Ace (`AceOds`) are placed first.

### 2.1 Summary by Map Pool (`66` Maps)

| Pool | Maps | `vF` `[min / med / max]` | `maxP` `[min / med / max]` | `dfaP` `[min / med]` | `aftCore` `[min / med]` | Maps w/ `maxP < 4` | Maps w/ `maxP < 8` | Maps w/ `aftCore < 4` |
|:---|---:|:---:|:---:|:---:|:---:|:---|:---|:---|
| **`R18_GEN_B` (Train)** | 22 | `5 / 85 / 128` | `2 / 25 / 42` | `2 / 22` | `1 / 20` | `in_ruins` (2) | `in_ruins` (2) | `in_ruins` (1) |
| **`OTHER_NON_OOD`** | 19 | `46 / 109 / 128` | `14 / 29 / 37` | `13 / 26` | `12 / 25` | None | None | None |
| **`OOD25` (Held-Out)** | 25 | `25 / 61 / 128` | `4 / 20 / 38` | `4 / 17` | `3 / 16` | None | `shipwreck` (4), `ice_flow` (7), `treasure_hunt` (7) | `shipwreck` (3) |

### 2.2 Summary by Path Length & Geometry Regime (`66` Maps)

| Geometry Bucket | Maps | `vF` `[min / med / max]` | `maxP` `[min / med / max]` | `aftCore` `[min / med]` | Key Farming Implication |
|:---|---:|:---:|:---:|:---:|:---|
| **Short (`< 1,200 px`)** | 14 | `36 / 97 / 128` | `8 / 25 / 34` | `7 / 22` | Plenty of farm space; bottleneck is **early-rush survival**, not land. |
| **Medium (`1,200–1,899 px`)** | 35 | `25 / 96 / 128` | `4 / 28 / 42` | `3 / 22` | Broadest variety; contains both `offside` (`maxP=42`) and `shipwreck` (`maxP=4`). |
| **Long (`>= 1,900 px`)** | 17 | `5 / 55 / 113` | `2 / 18 / 30` | `1 / 14` | Noticeably tighter land than short/medium; contains `in_ruins` (`2`), `treasure_hunt` (`7`), `battle_river`/`marsh`/`mayan_temple` (`12`). |
| **Shared-Path (`same_paths=Y`)** | 16 | `32 / 101 / 128` | `8 / 29 / 38` | `6 / 24` | High farm capacity on most maps (`bloon_circles=30`, `circuit_board=34`), tighter on `wizard_s_keep`/`hydro_dam` (`8`). |
| **Split-Path (`same_paths=N`)** | 50 | `5 / 82 / 128` | `2 / 23 / 42` | `1 / 18` | Contains all `< 8` farm-slot outliers (`in_ruins`, `shipwreck`, `ice_flow`, `treasure_hunt`). |
| **Multi-Lane (`ai>1` or `sent>1`)** | 4 | `54 / 87 / 97` | `19 / 28 / 30` | `16 / 26` | `a_game`, `indoor_pools`, `off_piste`, `mine`: abundant land (`19–30` farms), severe early split-lane rush threat. |
| **Water-Heavy (`>= 8%` water)** | 11 | `25 / 52 / 112` | `4 / 12 / 29` | `3 / 8` | Median farm capacity cut in half (`12` vs `25+`); `shipwreck`, `ice_flow`, `wizard_s_keep`, `hydro_dam`, `treasure_hunt` all cluster here. |
| **`bloon_circles` (`OOD25`)** | 1 | `101 / 101 / 101` | `30 / 30 / 30` | `26 / 26` | Zero farm-space constraint (`26` post-core farms); pure R22+ BRF/ZOMG scaling test. |

### 2.3 All Scarce-Farm & Tight-Placement Maps (`maxP <= 12` or `vF < 40`, Sorted by `maxP`)

| Rank | Map Slug | Pool | `sent_px` | `sent_rbs` | `sp==ap` | `wat%` | `vF` (`/128`) | `F16` | `dfaP` | `maxP` | `aftCore` (`dfa/max`) | `farm_ni` | Geometry / Placement Risk |
|---:|:---|:---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|:---|
| 1 | **`in_ruins`** | **`R18_GEN_B`** | 1928.1 | 22.84 | N | 3.7% | **5** | **2** | **2** | **2** | **1 / 1** | 0.81 | **#1 Extreme Bottleneck:** Core defense steals Farm slot #2 (`aftCore=1`), triggering `DfaRef` R9–R11 freeze & R18–R25 starvation! |
| 2 | **`shipwreck`** | `OOD25` | 1833.2 | 19.16 | N | 11.1% | **25** | **3** | **4** | **4** | **3 / 3** | **0.53** | **Lowest `farm_ni` (0.53) & `valid_dart=35`:** Farms directly compete with core Dart/Ace land islands! |
| 3 | **`ice_flow`** | `OOD25` | 1418.2 | 15.14 | N | 23.8% | **37** | **5** | 7 | **7** | **5 / 5** | 0.73 | Heavy water (`23.8%`), only `53` Dart / `33` Ace spots; tight mid-game farm packing. |
| 4 | **`treasure_hunt`** | `OOD25` | 2070.1 | 22.01 | N | 8.2% | **38** | **6** | 7 | **7** | **6 / 6** | 0.73 | Long track (`2,070 px`) + scarce land (`11%`, `38` Ace spots); fits `6` post-core farms cleanly. |
| 5 | **`wizard_s_keep`** | `OOD25` | 1453.8 | 16.05 | Y | 25.3% | **34** | **5** | 8 | 8 | **6 / 6** | 0.65 | `25.3%` water + `valid_dart=61` (`z=-6.83` OOB); moderate farm-defense interference (`ni=0.65`). |
| 6 | **`hydro_dam`** | `OOD25` | 1162.5 | 18.19 | Y | 14.1% | 42 | 8 | 7 | 8 | 7 / 7 | 0.89 | Narrow dam ledges (`12.6%` land), high `ni=0.89` (farms sit cleanly off-track). |
| 7 | **`mountain_pass`** | `OOD25` | 932.8 | 10.18 | N | 0.1% | **36** | **6** | 8 | 9 | 7 / 8 | 0.91 | Short track + narrow cliffs (`15.9%` land); high `ni=0.91` avoids Dart overlap. |
| 8 | **`lily_pads`** | **`R18_GEN_B`** | 1732.0 | 18.29 | N | 5.3% | 48 | 8 | 10 | 11 | 10 / 11 | 0.88 | Safe (`>= 10` farms post-core), good mid-tightness training anchor. |
| 9 | **`battle_river`** | `OOD25` | 2253.9 | 23.82 | Y | 0.7% | **32** | 10 | 12 | 12 | 12 / 12 | 0.87 | Sparse oracle density (`vF=32`) but well-separated (`12` farms fit cleanly). |
| 10 | **`marsh`** | **`R18_GEN_B`** | 2109.7 | 28.42 | N | 6.3% | **33** | 11 | 11 | 12 | 9 / 10 | 0.80 | Long + high RBS (`28.42`); `9–10` post-core farms sufficient for full BRF scaling. |
| 11 | **`mayan_temple`** | `OOD25` | 2143.7 | 23.36 | N | 5.5% | **37** | 10 | 12 | 12 | 10 / 11 | 0.70 | Long track; `10–11` post-core farms. |
| 12 | **`snowy_castle`** | `OOD25` | 1539.6 | 16.56 | N | 7.7% | **37** | 8 | 12 | 12 | 9 / 9 | 0.81 | `9` post-core farms; lowest `farm_pack` in `OOD25`. |
| 13 | **`inlets`** | **`R18_GEN_B`** | 1756.8 | 19.24 | Y | 10.1% | 52 | 11 | 11 | 12 | 8 / 8 | **0.61** | Low `ni=0.61` (`10.1%` water); core towers eliminate `4` farm spots (`12 -> 8`), making `inlets` the best `R18_GEN_B` proxy for `shipwreck`/`wizard_s_keep` interference! |
| 14 | **`race_track`** | **`R18_GEN_B`** | 2117.1 | 21.97 | N | 3.9% | **36** | 13 | 13 | 14 | 12 / 14 | **0.62** | Low `ni=0.62`, sparse `vF=36`, long track — strong proxy for `mayan_temple`/`battle_river`. |

> [!NOTE]
> **Every single remaining map (52 / 66 maps)** supports **`>= 14` max non-overlapping farms** (`>= 12` after core defense), up to **`offside` (`maxP = 42`, `aftCore = 35/39`)**. Thus `MAX_OBS_TOWERS = 24` (and `DfaRef`'s `max_farms_cap = 7`) is never space-bound on 52/66 maps, mildly constrained on 12/66 maps (`maxP = 7–14`), and **critically space-bound on exactly 2 maps: `in_ruins` (`maxP = 2`, `aftCore = 1`) and `shipwreck` (`maxP = 4`, `aftCore = 3`)**.

---

## Part 3: Static Audit of `DfaReferenceBot` & `expert_dfa_ref_v5_labels_into`

### 3.1 What Is Already Map-Agnostic (Good News)
- **Zero hardcoded Offside `(x, y)` coordinates** exist anywhere in `DfaReferenceBot` ([`bots.rs:4946-8820`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/bots.rs#L4946-L8820)) — unlike legacy `ProFarm`/`DfaStandardBot`, `DfaReferenceBot` uses `V5OracleCandidates` exclusively (with `SpatialGrid` fallback) and keys its sorted role cache (`ensure_oracle_cache`, `bots.rs:5055`) on `orc.map_slug`, so multi-map episode switching invalidates and rebuilds role orders cleanly.
- `sent_rbs` and `same_paths` are read dynamically from `state.map` ([`bots.rs:5428-5545`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/bots.rs#L5428-L5545)).

### 3.2 Five Offside-Biased Assumptions & Multi-Map Bugs Found

| # | Severity | Exact Code Location | Root Cause | Concrete Multi-Map Failure |
|---:|:---:|:---|:---|:---|
| **1** | **CRITICAL** | [`bots.rs:5543-5545`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/bots.rs#L5543-L5545), [`5826-5865`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/bots.rs#L5826-L5865), [`7196-7245`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/bots.rs#L7196-L7245) | **Single `short_map = sent_rbs < 19.0` cliff tuned to Offside (`14.32 RBS`), plus zero R1–R7 Tower Boost & zero R1–R9 emergency Farm-sell.** | On ultra-short / multi-lane maps (`sent_rbs < 11.5`: `a_game` `9.70`, `zen_garden` `8.93`, `indoor_pools` `10.59`, `off_piste` `6.86`), `DfaRef` builds 2 Farms (`F20 + F00/F10`) while `tb_trigger` is gated off until `rnd >= 8`, dying **`0/16` on R6–R9** vs `TfwBot`/`NfmBot` with 3 unused Tower Boosts and 2 unsold Farms! |
| **2** | **HIGH** | [`bots.rs:7370-7385`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/bots.rs#L7370-L7385) | **Unconditional `return;` when `farms.len() < 2` and `pick_spot(FarmPack)` returns `None`.** | Verified on `in_ruins`: core defense leaves `1` farm slot (`fmask0 = True`). On R9–R11 calm screens, `DfaRef` executes **`66 / 70` idle waits (`19.8s`, 0 actions)**, never building Jugg #2, Ace, 3rd Trip, or upgrading Farm #1 `2-0 -> 3-0` until R12 camo! |
| **3** | **HIGH** | [`bots.rs:7533-7545`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/bots.rs#L7533-L7545), [`bots.rs:8281`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/bots.rs#L8281), [`8340`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/bots.rs#L8340) | **`r20_calm_farm_rebuild_prio` (`n_plant_plus < 2`) ignores `pick_spot(FarmPack).is_some()`; `target_brfs = 2` ignores map farm capacity.** | Verified on `in_ruins`: **`164 / 217` (`75.6%`)** of R18–R25 frames have `fmask0 = True`, keeping `r20_calm_farm_rebuild_prio == true` permanently — suppressing 5th–7th fan darts, 1-3 ODS, and 2-0 camo upgrades while delaying BRF #1 (`0.00` `4-2` BRFs on `in_ruins`). |
| **4** | **MEDIUM** | [`bots.rs:5090-5112`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/bots.rs#L5090-L5112), [`5779`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/bots.rs#L5779), [`v5_mdp.rs:1039-1048`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/v5_mdp.rs#L1039-L1048) | **Multi-lane blind spots (`a_game` `1/2`, `indoor_pools` `2/1`, `off_piste` `2/1`, `mine` `1/2`).** | (a) `ai_exit_pos` (`bots.rs:5779`) only checks `map.ai_path` (lane 0); (b) `order_dart_trip_exit` / `order_dart_jugg_exit` pick highest single-spot `sent_frac >= 0.78 / 0.65`, which can leave lane 1 uncovered on 2-sent-lane maps; (c) `obs[798]` is identically `0.250` on all 41 non-OOD maps (blind to `a_game`'s 2 sent lanes). |
| **5** | **MEDIUM** | [`crates/btdb-py/src/lib.rs:7490-7672`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-py/src/lib.rs#L7490-L7672) | **`expert_dfa_ref_v5_labels_into` maps only `raw_acts[0]` per 0.30s tick + no max-distance guard on `Place` snap.** | R1–R19 farming labels are **100% exact** (0 crashes, identical `EF%`/`Mx20`/`30@18`/`42@22`), **but** R20+ atomic GZ/SMFC combos (`Sell + 4×Upgrade + Ability`) stretch across `0.9s–2.1s`, causing V5-labeled `DfaRef` to lose `0/16` in mirrors vs native `DfaRef` and drop `circuit_board` vs `TfwBot` (R20) & `bloon_circles` vs `NfmBot` (R26). Also on `same_paths=true`, `PlaceSpikesAi` maps to V5 action `27` which decodes to `PlaceSpikes { track_frac: 0.65 }` (minor harmless mismatch since `DfaRef` emits `PlaceSpikes` on `same_paths=true`). |

---

## Part 4: Lightweight CPU Multi-Map Diagnostic Benchmarks (`11` Diverse Maps, `16` Games/Map)

### 4.1 `DfaReferenceBot` (V5-Mapped P0 via `expert_dfa_ref_v5_labels_into`) vs Native `DfaRef(26)`, `TfwBot(7)`, and `NfmBot(9)`

*All runs: `16g/map`, `frame_skip=18` (`0.30s`), `max_ticks=36000`, `wait1_only=True`, zero crashes across all `528` games. `30@18` = Peak `3-0+` Republics conditioned on `EndRnd >= 18` (`n`); `42@22` = Peak `4-2` BRFs conditioned on `EndRnd >= 22` (`n`); `0FMk` = mean macro frames/game with zero legal Farm oracle spots.*

#### A. Mirror: `DfaRef(V5-P0)` vs Native `DfaRef(26)`

| Map | Pool / Regime | P0 WR% | AvgR | P0 `EF%` | P0 `MxF` | P0 `Mx20` | P0 `30@18` (`n`) | P0 `42@22` (`n`) | `0FMk` | Native P1 `EF%` / `Mx20` / `30@18` / `42@22` |
|:---|:---|---:|---:|---:|---:|---:|:---:|:---:|---:|:---|
| `offside` | `R18_GEN_B` / base | 0.0% | 29.0 | 100.0 | 3.00 | 3.00 | 2.00 (16) | 1.00 (16) | 0 | `100.0 / 3.00 / 2.00 / 1.00` |
| **`in_ruins`** | `R18_GEN_B` / scarce(2) | 0.0% | 27.0 | 100.0 | **1.00** | **1.00** | **1.00** (16) | **0.00** (16) | **479** | `100.0 / 1.00 / 1.00 / 0.00` |
| `vortex` | `R18_GEN_B` / long | 0.0% | 32.0 | 100.0 | 3.00 | 3.00 | 2.00 (16) | 1.00 (16) | 0 | `100.0 / 3.00 / 2.00 / 1.00` |
| `marsh` | `R18_GEN_B` / long-tight | 0.0% | 26.0 | 100.0 | 3.00 | 3.00 | 3.00 (16) | 1.00 (16) | 0 | `100.0 / 3.00 / 3.00 / 1.00` |
| `circuit_board` | `R18_GEN_B` / `sp=Y` | 0.0% | 25.0 | 100.0 | 3.00 | 3.00 | 3.00 (16) | 1.00 (16) | 0 | `100.0 / 3.00 / 3.00 / 1.00` |
| `a_game` | `R18_GEN_B` / short-2L | 0.0% | 27.0 | 100.0 | 3.00 | 3.00 | 2.00 (16) | 1.00 (16) | 0 | `100.0 / 3.00 / 2.00 / 1.00` |
| `bloon_circles` | `OOD25` / ultra-long | 0.0% | 28.0 | 100.0 | 3.00 | 3.00 | 2.00 (16) | 1.00 (16) | 0 | `100.0 / 3.00 / 2.00 / 1.00` |
| `battle_park` | `OOD25` / long `sp=Y` | 0.0% | 25.0 | 100.0 | 3.00 | 3.00 | 3.00 (16) | 1.00 (16) | 0 | `100.0 / 3.00 / 3.00 / 1.00` |
| `zen_garden` | `OOD25` / ultra-short | 0.0% | 24.0 | 100.0 | 3.00 | 3.00 | 2.00 (16) | **0.00** (16) | 0 | `100.0 / 3.00 / 2.00 / 0.00` |
| **`indoor_pools`** | `OOD25` / short-2L-wat | 0.0% | **19.0** | 100.0 | 3.00 | 3.00 | **0.00** (16) | n/a | 0 | `100.0 / 3.00 / 0.00 / n/a` |
| `shipwreck` | `OOD25` / scarce(4)-wat | 0.0% | 27.0 | 100.0 | 3.00 | 3.00 | 2.00 (16) | 1.00 (16) | **176** | `100.0 / 3.00 / 2.00 / 1.00` |

#### B. Combat vs Built-In Pressure Bots: `DfaRef(V5-P0)` vs `TfwBot(7)` and `NfmBot(9)`

| Map | Pool / Regime | vs `TfwBot(7)` WR% | AvgR | `EF%` / `Mx20` / `30@18` | vs `NfmBot(9)` WR% | AvgR | `EF%` / `Mx20` / `30@18` | Failure Diagnosis |
|:---|:---|---:|---:|:---|---:|---:|:---|:---|
| `offside` | `R18_GEN_B` / base | **100.0%** | 22.0 | `100 / 2.00 / 0.00` | **100.0%** | 23.0 | `100 / 2.00 / 0.00` | Clean sweep |
| `in_ruins` | `R18_GEN_B` / scarce(2) | **100.0%** | 22.0 | `100 / 1.00 / 1.00` | **100.0%** | 23.0 | `100 / 1.00 / 1.00` | Hard-capped at `1.00` farm (`0FMk = 409–425`) |
| `vortex` | `R18_GEN_B` / long | **100.0%** | 23.0 | `100 / 3.00 / 0.00` | **100.0%** | 23.0 | `100 / 3.00 / 0.00` | Clean sweep |
| `marsh` | `R18_GEN_B` / long-tight | **100.0%** | 22.0 | `100 / 3.00 / 0.00` | **100.0%** | 23.0 | `100 / 3.00 / 0.00` | Clean sweep |
| `circuit_board` | `R18_GEN_B` / `sp=Y` | **0.0%** | 20.0 | `100 / 3.00 / 1.00` | **100.0%** | 18.0 | `100 / 3.00 / 1.00` | V5 single-action lag mid-Ace-upgrade (`A02`) @ R20 vs TFW |
| **`a_game`** | `R18_GEN_B` / short-2L | **0.0%** | **9.0** | `100 / 1.00 / n/a` | **0.0%** | **8.0** | `100 / 2.00 / n/a` | **BUG 1:** Greedy 2-Farm opening dies R8–R9 (0 TB, 0 sells)! |
| `bloon_circles` | `OOD25` / ultra-long | **100.0%** | 22.0 | `100 / 3.00 / 0.00` | **0.0%** | 26.0 | `100 / 3.00 / 0.00` | V5 single-action lag mid-GZ-buy (`A01`) @ R26 vs NFM |
| `battle_park` | `OOD25` / long `sp=Y` | **100.0%** | 24.0 | `100 / 3.00 / 0.00` | **100.0%** | 24.0 | `100 / 3.00 / 0.00` | Clean sweep |
| **`zen_garden`** | `OOD25` / ultra-short | **0.0%** | **8.0** | `100 / 1.00 / n/a` | **0.0%** | **6.0** | `100 / 1.00 / n/a` | **BUG 1:** Greedy 2-Farm (`F20, F00/F10`) dies R6–R8! |
| **`indoor_pools`** | `OOD25` / short-2L-wat | **0.0%** | **7.0** | `100 / 1.00 / n/a` | **0.0%** | **8.0** | `100 / 2.00 / n/a` | **BUG 1:** Greedy 2-Farm + 2 AI lanes dies R7–R8! |
| `shipwreck` | `OOD25` / scarce(4)-wat | **100.0%** | 20.0 | `100 / 2.00 / 2.00` | **100.0%** | 20.0 | `100 / 2.00 / 2.00` | Clean sweep despite `0FMk = 224–228` |

---

### 4.2 Zero-Shot CPU Probe: [`farm_s4_wB/ckpt_u950.pt`](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_offside_farm_s4/farm_s4_wB/ckpt_u950.pt) Across All `11` Maps (`D_map=48`, Offside-Only Trained)

*All runs: CPU `float32`, `T=1.0` stochastic sampling, `sim2real=True`, `wait1_only=True`, `disable_reserve=True`, `16g/map`, `max_ticks=28800`. `P(PF)` = exact mean `P(PlaceFarm | legal, R1-4)`.*

#### A. Zero-Shot vs `DfaRef(26)`

| Map | Pool / Regime | WR% | W/D/L | AvgR | `EF%` | `Fm%` | `MxF` | `Mx20` | `Conv` | `UFP1` | `30@18` (`n`) | `42@22` (`n`) | `P(PF)` |
|:---|:---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|
| `offside` | baseline (`R18_GEN_B`) | **87.5%** | 14/0/2 | 25.2 | 100.0 | 100.0 | 2.06 | 2.06 | 1.00 | 4.94 | 0.50 (16) | 0.00 (14) | 88.2% |
| `circuit_board` | `R18_GEN_B` / med `sp=Y` | **87.5%** | 14/0/2 | 26.1 | 100.0 | 100.0 | 2.19 | 2.19 | 1.00 | 5.19 | 0.62 (16) | 0.00 (16) | 85.9% |
| `in_ruins` | `R18_GEN_B` / scarce(2) | **87.5%** | 14/0/2 | 25.9 | 100.0 | 100.0 | **2.00** | **2.00** | 1.00 | 5.69 | **1.25** (16) | 0.00 (15) | **64.9%** |
| `shipwreck` | `OOD25` / scarce(4)-wat | **93.8%** | 15/0/1 | 24.4 | 100.0 | 100.0 | **2.00** | **2.00** | 1.00 | 4.94 | **0.88** (16) | 0.00 (11) | **31.0%** |
| `vortex` | `R18_GEN_B` / long | **50.0%** | 8/0/8 | 27.5 | 100.0 | 100.0 | 2.06 | 2.06 | 1.00 | 4.31 | 0.19 (16) | **0.00** (15) | 95.1% |
| `marsh` | `R18_GEN_B` / long-tight | **31.2%** | 5/0/11 | 27.9 | 100.0 | 100.0 | 2.56 | 2.56 | 1.00 | 5.88 | 0.69 (16) | **0.00** (14) | 77.7% |
| `battle_park` | `OOD25` / long `sp=Y` | **56.2%** | 9/0/7 | 27.4 | 100.0 | 100.0 | 2.44 | 2.44 | 1.00 | 5.44 | 0.31 (16) | **0.00** (14) | 86.3% |
| **`bloon_circles`** | `OOD25` / ultra-long | **12.5%** | 2/0/14 | **31.0** | 100.0 | 100.0 | 2.38 | 2.38 | 1.00 | 5.50 | 0.25 (16) | **0.00** (16) | 88.5% |
| `a_game` | `R18_GEN_B` / short-2L | **37.5%** | 6/0/10 | 20.2 | 100.0 | 100.0 | 2.31 | 2.31 | 1.00 | 5.12 | 0.38 (16) | 0.00 (1) | 96.5% |
| `zen_garden` | `OOD25` / ultra-short | **62.5%** | 10/0/6 | 17.9 | 100.0 | 100.0 | 2.12 | 2.12 | 1.00 | 4.81 | 0.69 (13) | 0.00 (1) | 84.5% |
| **`indoor_pools`** | `OOD25` / short-2L-wat | **25.0%** | 4/0/12 | **13.5** | 100.0 | 100.0 | 1.94 | 1.81 | 0.94 | 4.56 | 0.80 (5) | n/a | 91.7% |

#### B. Zero-Shot vs `NfmBot(9)`

| Map | Pool / Regime | WR% | W/D/L | AvgR | `EF%` | `Fm%` | `MxF` | `Mx20` | `Conv` | `UFP1` | `30@18` (`n`) | `42@22` (`n`) | `P(PF)` |
|:---|:---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|
| `offside` | baseline (`R18_GEN_B`) | **93.8%** | 15/0/1 | 17.9 | 93.8 | 100.0 | 1.50 | 1.12 | 0.75 | 5.44 | 0.60 (15) | n/a | 96.0% |
| `circuit_board` | `R18_GEN_B` / med `sp=Y` | **87.5%** | 14/0/2 | 17.6 | 100.0 | 100.0 | 1.62 | 1.38 | 0.85 | 4.81 | 0.29 (14) | n/a | 64.4% |
| `in_ruins` | `R18_GEN_B` / scarce(2) | **75.0%** | 12/0/4 | 19.2 | 100.0 | 100.0 | 1.62 | 1.44 | 0.88 | 6.31 | 0.36 (14) | 0.00 (3) | 87.4% |
| `shipwreck` | `OOD25` / scarce(4)-wat | **81.2%** | 13/0/3 | 16.4 | 100.0 | 100.0 | 1.62 | 1.38 | 0.85 | 4.75 | 0.15 (13) | n/a | 83.6% |
| `vortex` | `R18_GEN_B` / long | **62.5%** | 10/0/6 | 22.0 | 93.8 | 100.0 | 1.69 | 1.56 | 0.93 | 4.94 | 0.25 (16) | 0.00 (7) | 91.2% |
| `marsh` | `R18_GEN_B` / long-tight | **62.5%** | 10/0/6 | 20.6 | 100.0 | 100.0 | 1.88 | 1.56 | 0.83 | 6.06 | 0.00 (15) | 0.00 (5) | 85.2% |
| `battle_park` | `OOD25` / long `sp=Y` | **62.5%** | 10/0/6 | 20.8 | 87.5 | 100.0 | 1.81 | 1.19 | 0.66 | 5.06 | 0.00 (16) | 0.00 (2) | 90.4% |
| **`bloon_circles`** | `OOD25` / ultra-long | **31.2%** | 5/0/11 | 25.4 | 100.0 | 100.0 | 1.94 | 1.50 | 0.77 | 5.31 | 0.00 (16) | **0.00** (14) | 94.1% |
| **`a_game`** | `R18_GEN_B` / short-2L | **6.2%** | 1/0/15 | **7.8** | 68.8 | 93.8 | 0.94 | **0.31** | 0.33 | 1.12 | n/a | n/a | 87.9% |
| **`zen_garden`** | `OOD25` / ultra-short | **0.0%** | 0/0/16 | **5.9** | 100.0 | 100.0 | 1.00 | **0.19** | 0.19 | 1.00 | n/a | n/a | 89.5% |
| **`indoor_pools`** | `OOD25` / short-2L-wat | **18.8%** | 3/0/13 | **8.1** | 87.5 | 87.5 | 0.88 | **0.56** | 0.64 | 1.56 | n/a | n/a | 92.8% |

---

## Part 5: Recommended Stage M1.0 Action Plan (Multi-Map Farming Expansion)

### 5.1 Pre-M1.0 Rust `bots.rs` Fixes (Zero `sim_hash` Drift, ~35 LOC)

Apply BEFORE harvesting any multi-map DAgger/BC labels or running Stage M1.0 training:

1. **Fix `in_ruins` R9–R12 Return Freeze ([`bots.rs:7378-7385`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/bots.rs#L7378-L7385)):**
   Only `return;` when `self.pick_spot(state, player_idx, oracle, DfaRefRole::FarmPack)` actually succeeds (or when `cash_eps < farm_base` AND a legal farm spot exists). If `pick_spot` returns `None`, **fall through** to Jugg #2 / Ace / 3rd Trip / Priority 4d (`2-0 -> 3-0` Republic)!
2. **Gate `r20_calm_farm_rebuild_prio` & `target_brfs` on Live Farm Space ([`bots.rs:7533`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/bots.rs#L7533), [`8281`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/bots.rs#L8281)):**
   Compute `let has_farm_spot = self.pick_spot(state, player_idx, oracle, DfaRefRole::FarmPack).is_some();`. Require `has_farm_spot || first_farm_00.is_some() || first_farm_10.is_some()` inside `r20_calm_farm_rebuild_prio`, and cap `target_brfs = if has_farm_spot { 2 } else { farms.len().clamp(1, 2) }` so `in_ruins` upgrades its lone Republic to `4-2` BRF cleanly on R20–R23 without starving ODS/fan darts!
3. **Add `ultra_short_map` Guard (`sent_rbs < 12.0 || map.num_ai_lanes() > 1 || map.num_sent_lanes() > 1`) for R1–R9 Survival ([`bots.rs:5544`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/bots.rs#L5544), [`5835`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/bots.rs#L5835), [`7196`](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/bots.rs#L7196)):**
   - Enable emergency Tower Boost on `rnd >= 5` whenever `ultra_short_map && (lives <= 95.0 || sent.rbe_55 >= 30.0 || ai.rbe_65 >= 35.0)`.
   - On `ultra_short_map`, require `n_trips >= 2` (and `>= 3` when `sent.rbe >= 25.0 || lives <= 130.0`) *before* placing Farm #2 in Priority 4c, and allow selling a `0-0`/`1-0` Farm for emergency Trip Dart #3 if `lives <= 75.0 && rnd <= 9`.
   - Add 2 fast CPU unit tests in `bots.rs`: (i) `in_ruins` R9–R11 non-freeze + R22+ `4-2` BRF reach, and (ii) `a_game` / `zen_garden` R1–R12 survival vs `NfmBot` / `TfwBot`.

### 5.2 Stage M1.0 Multi-Map Farming Training & Curriculum Recommendations (Zero `OOD25` Leakage)

1. **Warm-Start Directly From Graduated Offside Stage-5 Farming Policy (Skip Full Scratch BC):**
   The zero-shot probe proves `farm_s4_wB` already retains `100%` EarlyFarm and `84%–89%` WR on medium & scarce-land maps (`circuit_board`, `in_ruins`, `shipwreck`) via `D_map=48` + `oracle_ptr`. Stage M1.0 does **not** need heavy BC re-teaching of early farming — it only needs targeted multi-map RL + light anchor regularization to close the two exact failure modes.
2. **Use `R18_GEN_B` + Short-Map Farming Anchor (Zero `OOD25` Overlap):**
   - `R18_GEN_B` (`37.5%` `>= 1,999 px` slots + `interchange` `ai_rbs=30.10`) directly targets Failure Regime A (`bloon_circles`/`battle_park`/`vortex`/`marsh` R22+ BRF scaling).
   - Because `R18_GEN_B` only has **1 short map (`a_game`, `1/32 = 3.1%`)**, add `1× glacier_melt` (`10.95` RBS, `1,033 px`, `POOL_RESERVE`) and `1× industrial_zone` (`11.57` RBS, `979 px`, `POOL_RESERVE`) — e.g. replacing `1× offside` (`6 -> 5`) and `1× sprinkler` — raising `< 12 RBS` exposure from `3.1% -> 9.4%` (`3/32`) with **0% `OOD25` leakage** to fix Failure Regime B (`zen_garden` / `indoor_pools` / `a_game` R6–R8 deaths vs `NfmBot`/`TfwBot`).
3. **Enable Per-Map Fork Matching (`match_map=True`) With Long-Map R19–R22 Farming Forks (`vortex`, `mondrian`, `race_track`, `marsh`):**
   As audited in [`docs/r18_stage0_prespec.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/docs/r18_stage0_prespec.md), fix the silent wrong-map fallback and Offside-hijack in `VecOffsideEnv::set_fork_archive` (`match_map=True`) and harvest `R19–R22` forks on `vortex`/`mondrian`/`race_track`/`marsh` featuring `2× 2-0 / 3-0` Farms so the policy actually experiences R22–R30 `3-0 -> 4-2` BRF + ZOMG closing on long tracks (fixing the `0.00` `4-2` BRF gap on `bloon_circles`/`vortex`/`marsh`/`battle_park`).
4. **Adapt M1 Telemetry Acceptance Gates for `in_ruins` & Ultra-Short Maps:**
   - Do **not** apply a uniform `Max 2-0+ >= 1.80` gate on `in_ruins` (`maxP = 2`, `aftCore = 1` for bots) or penalize defensive delayed farming (`R6–R8`) on `< 11 RBS` / multi-lane maps (`a_game`, `zen_garden`, `indoor_pools`) against aggressive R1–R7 rushers (`NfmBot`/`TfwBot`) — on ultra-short maps, **delayed R4–R6 Farm + 3× Trip defense beats greedy R1 Farm + R6 death**.
5. **Defer Breaking Sim/Obs Changes to `v2026.6`:**
   Keep `sim_hash` untouched during Stage M1.0 so Stage-5 Offside checkpoints warm-start cleanly. Defer fixing `map.rs:860` (`n_steps=400`, `-21.1%` coverage on `bloon_circles`), `placement_oracle.rs:866` (`max_ticks=1200`), `obs[798]` (`max(ai_lanes, sent_lanes)*0.25` to expose `a_game`'s 2 sent lanes), and `obs[800]` (`valid_farm/128` unclipping) to the next clean sim-version bump.
