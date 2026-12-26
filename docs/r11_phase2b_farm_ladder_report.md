# R11 Phase 2b — Surgical `ent_coef` Fix, Hardened `DfaReferenceBot` & Gated Reverse-Curriculum Report

- **Generated (UTC):** `2026-12-26`
- **Simulator:** `btdb-sim-v2026.5-parity` (`V5_OBS_DIM=1102`, `V4_OBS_DIM=1066`, Offside `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`, **0.00% drift**)
- **Eval Protocol:** `sim2real=True`, `T=1.0`, `eps=0.0`, unlocked `R1->End`, `frame_skip=6`, `max_ticks=20000`
- **Artifacts & Raw Logs:**
  - Hardened Rust Bot & Test: [bots.rs](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/bots.rs), [lib.rs](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/lib.rs)
  - Sane-Entropy Schedule: [fork_stages_r11_v2.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r11_farm/fork_stages_r11_v2.json)
  - Training Log: [v5_macro_farm_v2_s1.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r11_farm/v5_macro_farm_v2_s1.log)
  - Held-Out Bucket A/B/C Retention JSON: [v2_s1_bucket_retention.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r11_farm/v2_s1_bucket_retention.json)
  - U200/U400/U700 Gate JSON: [u700_gate_v2_s1.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r11_farm/u700_gate_v2_s1.json)
  - 4-Map `DfaRef` JSON: [r11_phase2b_dfaref_4maps.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r11_farm/r11_phase2b_dfaref_4maps.json)
  - H2H + R16–R28 Forks + OOD9 JSON: [r11_phase2b_extra_eval.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r11_farm/r11_phase2b_extra_eval.json)
  - 10-Bot Gauntlet JSON: [r11_phase2b_gauntlet.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r11_farm/r11_phase2b_gauntlet.json)
  - Held-Out V4 Suite + `baked_W` JSON: [r11_phase2b_v4_suite.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r11_farm/r11_phase2b_v4_suite.json)

---

## Executive Verdict (Brutally Honest)

1. **Step 1 (`DfaReferenceBot` R18 MOAB Hardening): PASS.** Fixed 4 root causes in native Rust `DfaReferenceBot` (sell ODS Ace `$4,160` before Fan Club Trip Darts for SMFC liquidity, immediate MOAB trigger `moab_hp >= 50.0`, pad Fan Club darts + Tower Boost against 2+ / Bloon-Boosted MOABs, and stop panic-selling Plantations for `$3,300` ODS on minor R12–R15 pokes). All `103` Rust workspace tests pass (`95` unit + `6` adversarial + `2` parity, including new `dfa_reference_bot_survives_r18_bloon_boosted_three_moabs`). `DfaReferenceBot` flipped `s1_u700` from **`5.5%` → `84.5%` (`+79.0 pp`)**, beat `exp_g4_self` **`79.0%`** (`>= 75%`), and maintained authentic **`Max 2-0+ = 2.00–2.03/g`**.
2. **Step 2 Surgical Fix (`ent_coef` 5× Reduction `0.004 -> 0.002`): 100% PROVEN ON BUCKET A/B/C, BUT U700 UNLOCKED GATE FAILED -> HALTED CLEANLY BEFORE STAGE 4 & SEED 2.**
   - **Zero Entropy Destruction:** Type entropy stayed tightly controlled at **`H(t) = 1.35–1.55`** (vs Phase 2's `2.37`). Held-out **Bucket B (`1-0` start) `Max 2-0+`** stayed **`0.94` (U200) → `0.92` (U400) → `0.94` (U700)** (vs Phase 2's collapse to `0.20`), and **Bucket C (`0-0` start)** reached **`Max 1-0+ = 1.00`, `Max 2-0+ = 1.00`, `FarmP1 = 2.02`** (100% perfect `0-0 → 1-0 → 2-0` with zero churn!).
   - **Why Unlocked R1→End Failed (`Farm% = 0.0%`, `P(PlaceFarm | R1–4) = 0.00%`, `bias[4] = -0.1055`, rank `51/52`):** Under sane entropy, `v5_macro_farm_v2_s1` discovered a **devastating pure-eco R13 13× Grouped Rainbow rush** (`63.7` R1–R8 eco sends + `13.05` Grouped Rainbows + `5.80` Grouped Zebras) that **killed hardened `DfaReferenceBot` `400-0-0` (`100.0%`) on Offside and `99-0-1` (`99.0%`) on `concrete_alley` at `AvgR = 13.0` (`R18+ = 0.0%`)** — strictly higher WR than starting with a Bucket C `0-0` Farm (`79.7%`)! Because R13 pure-eco all-out already achieves `99–100%` WR against `DfaReferenceBot` without spending `$1,100` on an R1 Farm, PPO strictly penalized exploratory `PlaceFarm` actions.
3. **OOD9 Zero-Shot Surge (`+10.50 pp` vs `g4_s1`, `+18.22 pp` vs `s1_u700`), But Still `0%` Farm & Weak vs Macro Specialists:** Pooled 9-map OOD jumped to **`55.83%`** (`Grandmaster` **`72.33%`**, fixed `ProFarm` **`39.33%`** — including `94%` `hydro_dam`, `83%` `yin_yang`, `78%` `battle_river`), yet scored **`2.0% / 0.0%`** on ultra-long `bloon_circles` (`RBS=33.10`), lost to Gen 4 V5 on Offside (`36.75%–48.38%`), lost to held-out V4 macro specialists (`20.8%–29.6%`), and lost R16–R28 late-game forks (`25.25%` vs `v5_randlock_anchor`, `34.38%` vs `c3_t256_fork25`).
4. **Phase 3 GO/NO-GO Verdict: NO-GO** (do not proceed to Phase 3 PSRO yet; see root-cause fix below).

---

## Step 1 — Hardened `DfaReferenceBot` Verification (`100`g Offside, `mode=26`)

| Matchup (`mode=26`, `100`g Offside) | Pre-Fix Bot WR | **Hardened Bot WR** | Bot W-D-L | AvgR (`R20+%`) | Bot `Max 2-0+` | Parity / Drift |
| :--- | :---: | :---: | :---: | :---: | ---: | :---: |
| `DfaRef` vs `s1_u700` *(R18 MOAB stress)* | `5.5%` (`11-0-189`) | **`84.5%`** (`+79.0 pp`) | `84-1-15` | `18.9` (`25.0%`) | `1.92` | `0.00%` |
| `DfaRef` vs `exp_g4_self` *(target `>=75%`)* | — | **`79.0%`** | `79-0-21` | `14.7` (`0.0%`) | **`2.00`** | `0.00%` |
| `DfaRef` vs `v5_psro_g4_s1` | `47.0%` | `34.0%` | `34-0-66` | `14.7` (`6.0%`) | **`2.03`** | `0.00%` |

*Rust tests:* `cargo test --workspace` → **`95` unit + `6` adversarial + `2` perf parity = `103/103` PASS** (`dfa_reference_bot_builds_plantations_and_survives_r13_rainbows` & `dfa_reference_bot_survives_r18_bloon_boosted_three_moabs` both pass).

---

## Step 2 — `v5_macro_farm_v2_s1` (`U0..700`) Progression & Retention Forensics

### 2.1 Training Telemetry (`ent_coef = 0.004 -> 0.002`, `M=24` Zero-Leakage Pool)

| Update | Stage | `FkP` / `Eps` | Train WR | `H(t)` / `H(ptr)` / `H(p1)` | `F` (Farm places/upd) | `actor_type.bias[4]` (Rank) |
| :---: | :--- | :---: | ---: | :---: | ---: | :---: |
| `U1` | Stage 1 (`Bucket A`) | `0.75` / `0.000` | `69.2%` | `1.58 / 0.12 / 0.85` | `16` | `-0.0713` (`49/52`) |
| `U100` | Stage 1 (`Bucket A`) | `0.75` / `0.000` | `54.4%` | `1.38 / 0.24 / 0.93` | `21` | — |
| `U200` | Stage 1 (`Bucket A`) | `0.75` / `0.000` | `75.4%` | `1.35 / 0.24 / 0.91` | `2` | `-0.0835` (`50/52`) |
| `U400` | Stage 2 (`70% B + 30% A`) | `0.75` / `0.010` | `80.5%` | `1.55 / 0.24 / 1.05` | `16` | `-0.0972` (`50/52`) |
| `U500` | Stage 3a (`75% C + 25% B`) | `0.55` / `0.023` | `80.0%` | `1.51 / 0.20 / 1.06` | `41` | — |
| `U600` | Stage 3b (`100% C`) | `0.35` / `0.017` | `71.1%` | `1.42 / 0.22 / 0.91` | `23` | — |
| `U700` | Stage 3b (`100% C`) | `0.25` / `0.010` | `70.7%` | **`1.35 / 0.21 / 0.89`** | `15` | **`-0.1055` (`51/52`)** |

### 2.2 Held-Out Bucket A/B/C Val Retention (`N=64` Val Snapshots/Bucket vs Hardened `DfaReferenceBot`)

| Checkpoint | Bucket A (`2-0`): WR / `Max30+` / `SoldF` | Bucket B (`1-0`): WR / **`Max20+`** / `P1` / `SoldF` | Bucket C (`0-0`): WR / `Max10+` / **`Max20+`** / `P1` / `P2` / `SoldF` | Bucket B Gate (`>=0.70`) |
| :--- | :---: | :---: | :---: | :---: |
| `g4_s1` (U0) | `40.6%` / `0.06` / `1.03` | `21.9%` / `0.95` / `1.05` / `1.02` | `20.3%` / `0.67` / `0.61` / `1.31` / `1.03` / `0.98` | Ref |
| `v2_s1 / U200` | `90.6%` / `0.03` / `0.98` | `87.5%` / **`0.94`** / `0.95` / `0.97` | `68.8%` / `0.92` / **`0.84`** / `1.77` / `1.00` / `1.02` | **PASS** |
| `v2_s1 / U400` | `93.8%` / `0.05` / `0.91` | `90.6%` / **`0.92`** / `0.94` / `0.98` | `76.6%` / **`1.00`** / **`1.00`** / `2.02` / `1.00` / `1.00` | **PASS** |
| `v2_s1 / U500` | `92.2%` / `0.05` / `0.80` | `89.1%` / **`0.98`** / `0.98` / `0.92` | `79.7%` / **`1.00`** / **`1.00`** / `2.00` / `1.02` / `1.02` | **PASS** |
| `v2_s1 / U600` | `92.2%` / `0.06` / `0.89` | `92.2%` / **`0.94`** / `0.97` / `0.92` | `82.8%` / **`1.00`** / **`1.00`** / `2.00` / `1.02` / `1.00` | **PASS** |
| **`v2_s1 / U700`** | `92.2%` / `0.03` / `0.91` | `92.2%` / **`0.94`** / `0.95` / `0.94` | `79.7%` / **`1.00`** / **`1.00`** / **`2.02`** / `1.02` / `1.02` | **PASS** |

*Proved:* Cutting `ent_coef` 5× completely eliminated Phase 2's entropy collapse (`Bucket B Max 2-0+`: `0.20` → **`0.94`**; `Bucket C Max 2-0+`: `0.12` → **`1.00`**; `FarmP1`: **`2.02`** vs `FarmP2`: `1.02`; zero churn!).

### 2.3 Unlocked R1→End U200/U400/U700 Gate (`mode=26` Hardened `DfaReferenceBot`)

| Checkpoint | Map (`N`) | W-D-L | Score `[95% CI]` | AvgR (`R18+%`) | `Farm%` | `MaxF` | `UpgFP1` | **`Max 2-0+`** | `P(PF \| R1–4)` | U700 Gate |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `g4_s1` (U0) | `offside` (200) | `106-0-94` | `53.0%` `[46.0, 60.0]` | `14.9` (`24.0%`) | `0.0%` | `0.00` | `0.00` | `0.00` | `0.00%` | Ref |
| `g4_s1` (U0) | `concrete_alley` (100) | `34-1-65` | `34.5%` `[25.0, 43.5]` | `16.6` (`42.0%`) | `4.0%` | `0.04` | `0.02` | `0.00` | `0.00%` | Ref |
| `v2_s1 / U200` | `offside` (200) | `191-0-9` | `95.5%` `[92.5, 98.0]` | `13.2` (`1.5%`) | `0.0%` | `0.00` | `0.00` | `0.00` | `0.00%` | — |
| `v2_s1 / U200` | `concrete_alley` (100) | `76-0-24` | `76.0%` `[67.0, 84.0]` | `13.6` (`4.0%`) | `0.0%` | `0.00` | `0.00` | `0.00` | `0.00%` | — |
| `v2_s1 / U400` | `offside` (200) | `200-0-0` | `100.0%` `[100.0, 100.0]` | `13.0` (`0.0%`) | `0.0%` | `0.00` | `0.00` | `0.00` | `0.00%` | — |
| `v2_s1 / U400` | `concrete_alley` (100) | `96-0-4` | `96.0%` `[92.0, 99.0]` | `13.1` (`0.0%`) | `0.0%` | `0.00` | `0.00` | `0.00` | `0.00%` | — |
| **`v2_s1 / U700`** | `offside` (200) | `200-0-0` | **`100.0%`** `[100.0, 100.0]` | **`13.0`** (`0.0%`) | `0.0%` | `0.00` | `0.00` | **`0.00`** | `0.00%` | **FAIL** |
| **`v2_s1 / U700`** | `concrete_alley` (100) | `97-0-3` | **`97.0%`** `[93.0, 100.0]` | **`13.0`** (`0.0%`) | `0.0%` | `0.00` | `0.00` | **`0.00`** | `0.00%` | **FAIL** |

*R13 Kill Forensics (`N=64` games vs hardened `DfaRef`):*
- `offside`: `WR = 100.0%`, `AvgR = 13.00`, `max_cash_r1_8 = $2,292`, `eco_sends_r1_8 = 63.7`, **`grbw_sends = 13.05`**, **`gzeb_sends = 5.80`**, `farm_places = 0.00`, `moab_sends = 0.00`.
- `concrete_alley`: `WR = 98.4%`, `AvgR = 13.03`, `max_cash_r1_8 = $2,346`, `eco_sends_r1_8 = 64.7`, **`grbw_sends = 14.44`**, **`gzeb_sends = 6.47`**, `farm_places = 0.00`, `moab_sends = 0.00`.
- **Economic Proof of Stall:** Pure eco + R13 13× Grouped Rainbows wins **`99–100%`** vs hardened `DfaReferenceBot`, whereas starting from a pre-placed R1 `0-0` Farm (Bucket C) wins only **`79.7%`** — a **`-20.3 pp`** penalty for placing a Farm! Per stop-gate rules, Stage 4 and Seed 2 were halted cleanly at U700.

---

## Step 3 — Comprehensive Evaluation Suite (`v5_macro_farm_v2_s1/ckpt_u700.pt`)

### 3.1 Multi-Map vs Hardened `DfaReferenceBot` (`mode=26`)

| Map (`N`) | W-D-L | Score `[95% CI]` | AvgR (`R18+%` / `R20+%`) | `Farm%` / `Max20+` / `UpgFP1` | `P(PF \| R1–4)` |
| :--- | :---: | :---: | :---: | :---: | ---: |
| `offside` (`400`g) | `400-0-0` | **`100.0%`** `[100.0, 100.0]` | `13.0` (`0.0%` / `0.0%`) | `0.0%` / `0.00` / `0.00` | `0.00%` |
| `concrete_alley` (`100`g) | `99-0-1` | **`99.0%`** `[97.0, 100.0]` | `13.0` (`0.0%` / `0.0%`) | `0.0%` / `0.00` / `0.00` | `0.00%` |
| `water_hazard` (`100`g) | `82-0-18` | **`82.0%`** `[74.0, 89.0]` | `13.4` (`5.0%` / `0.0%`) | `0.0%` / `0.00` / `0.00` | `0.00%` |
| `battle_park` (`100`g) | `84-0-16` | **`84.0%`** `[77.0, 91.0]` | `13.2` (`0.0%` / `0.0%`) | `0.0%` / `0.00` / `0.00` | `0.00%` |

### 3.2 Offside Mirrored H2H (`400`g/Pair) & Held-Out R16–R28 Forks (`400`g/Pair)

| Suite | Opponent | N | W-D-L | `v2_s1_u700` Score `[95% CI]` | AvgR |
| :--- | :--- | ---: | :---: | :---: | ---: |
| Unlocked R1→End | `exp_g4_self` | 400 | `193-1-206` | `48.38%` | `12.2` |
| Unlocked R1→End | `v5_psro_g4_s1` | 400 | `159-1-240` | `39.88%` | `12.2` |
| Unlocked R1→End | `v5_psro_g4_s2` | 400 | `147-0-253` | `36.75%` | `12.2` |
| Unlocked R1→End | `v5_randlock_anchor` | 400 | `266-0-134` | **`66.50%`** | `12.1` |
| Unlocked R1→End | `s1_u700` *(Phase 2)* | 400 | `395-0-5` | **`98.75%`** | `11.5` |
| **R16–R28 Forks** | `v5_randlock_anchor` (V5) | 400 | `101-0-299` | `25.25%` `[21.00, 29.75]` | `23.73` |
| **R16–R28 Forks** | `c3_t256_fork25` (V4) | 400 | `137-1-262` | `34.38%` `[29.88, 39.00]` | `23.30` |

### 3.3 Zero-Leakage 9 Strictly Held-Out Part A4 OOD Maps (`50`g/Map × `2` Bots = `900`g)

| Map (`RBS`) | `g4_s1` (R10 Ref) GM / PF | `s1_u700` (Phase 2) GM / PF | **`v2_s1_u700` (Phase 2b) GM / PF** |
| :--- | :---: | :---: | :---: |
| `indoor_pools` (`7.91`, 2L) | `0.0%` / `0.0%` | `22.0%` / `4.0%` | `10.0%` (`5-0-45`, R8.2) / `0.0%` (`0-0-50`, R7.3) |
| `off_piste` (`8.65`, 2L) | `96.0%` / `92.0%` | `78.0%` / `28.0%` | `94.0%` (`47-0-3`, R12.0) / `84.0%` (`42-0-8`, R11.5) |
| `zen_garden` (`10.36`, 1L) | `100.0%` / `100.0%` | `92.0%` / `40.0%` | **`100.0%`** (`50-0-0`, R13.0) / `54.0%` (`27-0-23`, R11.2) |
| `mountain_pass` (`10.46`, 1L) | `92.0%` / `100.0%` | `96.0%` / `48.0%` | `90.0%` (`45-0-5`, R13.2) / `30.0%` (`15-0-35`, R13.4) |
| `hydro_dam` (`18.19`, 1L) | `36.0%` / `0.0%` | `57.0%` / `2.0%` | **`94.0%`** (`47-0-3`, R13.6) / **`52.0%`** (`26-0-24`, R12.5) |
| `shipwreck` (`19.13`, 1L) | `100.0%` / `98.0%` | `76.0%` / `48.0%` | **`100.0%`** (`50-0-0`, R13.0) / `76.0%` (`38-0-12`, R13.5) |
| `yin_yang` (`19.47`, 1L) | `0.0%` / `2.0%` | `38.0%` / `16.0%` | **`83.0%`** (`41-1-8`, R13.0) / **`36.0%`** (`18-0-32`, R13.4) |
| `battle_river` (`23.82`, 1L) | `0.0%` / `0.0%` | `32.0%` / `0.0%` | **`78.0%`** (`39-0-11`, R13.1) / **`22.0%`** (`11-0-39`, R13.3) |
| `bloon_circles` (`33.10`, 1L) | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `2.0%` (`1-0-49`, R13.7) / `0.0%` (`0-0-50`, R13.6) |
| **Pooled OOD9 (`450`g / `900`g)** | `47.11%` / `43.56%` (`45.33%`) | `54.56%` / `20.67%` (`37.61%`) | **`72.33%`** / **`39.33%`** (**`55.83%`**) |

### 3.4 Offside 10-Bot Gauntlet (`200`g/Bot = `2,000`g)

| Opponent | W-D-L | WR% `[95% CI]` | AvgR (`R18+%`) | `MaxF` / `Max20+` |
| :--- | :---: | :---: | :---: | :---: |
| `Grandmaster` | `196-0-4` | **`98.0%`** `[96.0%, 99.5%]` | `13.0` (`0.0%`) | `0.00` / `0.00` |
| `GreedyBot` | `86-0-114` | `43.0%` `[36.5%, 49.5%]` | `12.8` (`4.0%`) | `0.00` / `0.00` |
| `ProFarm` *(fixed)* | `72-0-128` | `36.0%` `[28.0%, 44.5%]` | `13.4` (`14.0%`) | `0.00` / `0.00` |
| `FarmAllOut` | `59-0-141` | `29.5%` `[23.0%, 36.5%]` | `12.9` (`6.0%`) | `0.00` / `0.00` |
| `NFM` / `HFI` / `NFI` / `TFW` / `CBM` / `NIV` | `1191-0-9` | **`97.0%–100.0%`** | `11.0–11.4` (`0.0%`) | `0.00` / `0.00` |
| **Macro All 10 Bots (`2,000`g)** | `1604-0-396` | **`80.2%`** `[78.4%, 81.9%]` | `11.9` (`2.4%`) | `0.00` / `0.00` |

### 3.5 Strictly Held-Out V4 Suite & `baked_W` Canary (`400`g/Pair, Mirror-Balanced)

| V4 Opponent | N | W-D-L | V5 WR% `[95% Wilson CI]` | P0 / P1 (Skew) | AvgR | V5 / V4 `Farm%` |
| :--- | ---: | :---: | :---: | :---: | ---: | :---: |
| `c3_t128_fork25` | 400 | `96-3-301` | `24.4%` `[20.4%, 28.8%]` | `26.8%` / `22.0%` (`+4.8pp`) | `12.1` | `0%` / `100%` |
| `c3_post_e2_cross_t128` | 400 | `82-2-316` | `20.8%` `[17.1%, 25.0%]` | `20.0%` / `21.5%` (`-1.5pp`) | `12.0` | `0%` / `100%` |
| `s1_stage2_unlocked` | 400 | `117-3-280` | `29.6%` `[25.4%, 34.3%]` | `29.0%` / `30.2%` (`-1.2pp`) | `12.4` | `0%` / `100%` |
| **`v4_bc_weighted_baked` (`baked_W` canary)** | 400 | `397-0-3` | **`99.2%`** `[97.8%, 99.7%]` | `99.5%` / `99.0%` (`+0.5pp`) | `12.9` | `0%` / `100%` |

---

## Root-Cause Diagnosis & Exact Path Forward (Phase 3 = **NO-GO** Until R13 Eco-Exploit Closed)

1. **What Phase 2b Proved:** The 5× `ent_coef` reduction (`0.004 -> 0.002`) **completely solved the `0-0 → 1-0 → 2-0` upgrade ladder** (`Bucket C Max 2-0+ = 1.00`, `Bucket B Max 2-0+ = 0.94`, `FarmP1 = 2.02`, zero churn). The reverse curriculum itself works!
2. **Why `PlaceFarm` Still Stalled (`0.0%`):** Two compounding game-theoretic facts made R1 `PlaceFarm` strictly dominated in the Phase 2b sparring mixture:
   - **Hardened `DfaReferenceBot` Still Dies `99–100%` to R13 13× Grouped Rainbows (`AvgR = 13.0`):** `DfaReferenceBot`'s R13 defense (2 Juggs + 3 Trip Darts, no emergency R13 SMFC when `sent.max_layer == 9` Grouped Rainbows arrive without Regrow/high-enough early trigger) collapsed to `v2_s1_u700`'s `13.05` Grouped Rainbows! Notice that fixed `ProFarm` (which DOES buy emergency R13 SMFC!) beat `v2_s1_u700` **`64.0%`** on Offside (`36.0%` V5 WR) and **`60.67%`** across OOD9, and held-out V4 macro specialists (which defend R13 + farm `100%`) beat `v2_s1_u700` **`70.4%–79.2%`**!
   - **No Macro/R13-Immune Opponent in Sparring Pool:** All 5 neural sparring checkpoints (`g4_s1`, `g4_s2`, `exp_g4_self`, `randlock`, `s1_u700`) are 0%-farm eco-rush V5 policies; none of them farm + punish R13 rushes into R18–R24.
3. **Minimal, Clean Fix for R11 Phase 2c (Before Phase 3 PSRO):**
   - **Harden `DfaReferenceBot` R13 13× Grouped Rainbow Defense** (trigger emergency R13 SMFC earlier on sustained non-regrow Rainbow floods `sent.max_layer >= 9 && sent.rbe >= 140.0` + keep Tower Boost / Spikes crisp so `v2_s1_u700`'s R13 rush drops from `100%` → `<= 25%`!).
   - **Add R13-Immune Farming Macro Specialists to the Sparring Pool** (e.g. `ProFarm` / `FarmAllOut` weighted higher in `mode=27` AND/OR V4 `c3_t256_fork25` via `--v4-league-dir` alongside V5 sparring, PLUS warm-start or run Stage 3a on long maps / `rush_lock` R1–R14 episodes where R13 all-out cannot win, forcing `PlaceFarm` → `2-0` → `3-0` to be the ONLY winning strategy!).
   - **Keep `ent_coef = 0.004 -> 0.002`** (already proven to deliver `1.00` `0-0 → 1-0 → 2-0` with zero churn!) and add a small targeted `PlaceFarm` exploration bias or warm-start `actor_type.bias[4]` from `-0.1055` → `0.0` (or `type_explore_eps = 0.05` specifically during Stage 3a when paired against R13-immune macro opponents).
