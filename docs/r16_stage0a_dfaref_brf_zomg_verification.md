# R16 Stage-0A BRF/ZOMG `DfaReferenceBot` Empirical Verification (`0101e33`)

**Date:** 2026-12-27  
**Verified Commit:** `0101e33` (`R16 Stage 0: simultaneous K_sim=4 PFSP CUDA Graph, DfaRef R20-R26 BRF+ZOMG, mode=29, capped/anchored train_meta`; `btdb_env` compiled at `0101e33`)  
**Provenance:** `SIM_PHYSICS_VERSION = "btdb-sim-v2026.5-parity"`, `V5_MASK_VERSION = "v5-mask-2026.5-tgt1.5s-ace2s-24sends"`, Offside `sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` *(100% invariant vs. `dffbbb4`)*  
**Eval Protocol:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `RAYON_NUM_THREADS=4`, `OMP_NUM_THREADS=4`), `40` games/map (`480` total games across `3` models × `4` maps), `seat=P0` vs. native Rust `DfaReferenceBot` (`bot_mode=26`) as `P1`, `--sim2real`, stochastic sampling (`greedy=False`), `frame_skip=6`, `max_ticks=20000`, canonical seed `202614` (`+ 26000 + m_idx * 101`). Every R18+ `Wait4`/`Wait12` sleep step was replayed at exact `0.30s` macro-frame resolution for lossless send/eco/farm telemetry, and every game's terminal step was replayed tick-by-tick (`frame_skip=1`, `ExactDeathReplayer`) for exact `original_kind` killing threats.  
**Subjects Tested:**
- **`r15_s1_gen`** (`checkpoints_r15_gen6/r15_s1_gen/latest.pt`, `D_map=48`, 25-map Gen-6 generalist — **primary acid test**)
- **`r14_s1_gen`** (`checkpoints_r14_gen5/r14_s1_gen/latest.pt`, `D_map=48`, 22-map Gen-5 generalist — direct paired comparison to `docs/r15_stage0a_dfaref_r20_verification.md`)
- **`r13_s1_gen`** (`checkpoints_r13_orthogonal/r13_s1_gen/latest.pt`, `D_map=0`, R13 generalist baseline — Stage-0D wall & Offside vetting check)

---

## Executive Verdict (Reviewer #3 Gate Scorecard)

| Reviewer #3 Stage-0 Gate (`battle_park` vs. `r15_s1_gen`, plus `offside` vetting) | Pre-R16 (`dffbbb4`) Baseline | Target | **Post-R16 (`0101e33`) Observed** | Gate Verdict |
| :--- | :---: | :---: | :---: | :---: |
| **Offside R1–R19 Bit-Identical & `>= 75%` Vetting Gate** | `100.0%` (`r15`/`r14`), `87.5%` (`r13`) | Bit-identical & `>= 75%` | **`100.0%`** (`r15`), **`100.0%`** (`r14`), **`78.75%`** (`r13`); `rnd < 20` 100% invariant | **PASS** |
| **`fc_bfb` Eco-Suicide Rate** (`eco < 150` without BRFs/Republics) | **`92.5%`** (eco crashed to `0.0`!) | **`0%`** | **`0.0%`** (`0/40`; `eco == 0.0` fell **`92.5% → 0.0%`**; `R20+ Min/End Eco = 247.3 / 247.3`) | **PASS** |
| **R26+ GZ Activation & Freeze Prevention** (`ODS%` / `GZ%` / `>=30s` freeze) | `72.5%` / `42.5%` (`47.2%` of R26+) / `0%` | High GZ, `0%` freeze | **`62.5%` ODS / `62.5%` GZ (`96.2%` of R26+!)** (`87.5%` / `100.0%` of R26+ vs. `r14_s1_gen`); **`0.00s` max freeze**, **`0/22` never-GZ AI deaths** | **PASS** |
| **R20+ Peak `3-0+` Republics/BRFs** | `0.00 / g` (`0.0%` `>=1`) | **`>= 1.50 / g`** | **`0.83 / g`** (`62.9%` `>=1`, `20.0%` `>=2` vs. `r15`; `1.05 / g`, `76.9%` `>=1` vs. `r14`) | **PARTIAL (below `1.50`)** |
| **R20+ Peak `4-0+` BRFs (`4-2` BRFs)** | `0.00 / g` (`0.0%`) | **`>= 0.80 / g`** | **`0.00 / g`** (`0/40` vs. `r15`; `0/40` vs. `r14` — **0 BRFs built across all 480 games!**) | **FAIL** |
| **`Sent ZOMG%`** (plus `Sent BFB%`) | `0.0%` ZOMG (`92.5%` BFB, `4.85/g`) | **`>= 50%` ZOMG** | **`0.0%` ZOMG (`0/40`) AND `0.0%` BFB (`0/40`, regressed `-92.5 pp`!)** | **FAIL** |
| **Acid Test: `r15_s1_gen` WR% on Held-Out `battle_park`** | `97.0–97.5%` | **`<= 70%`** | **`100.00% [91.2, 100.0]` (`40-0-0`)** (`92.50%` vs. `r14_s1_gen`, `0` losses past R20) | **FAIL** |

### Bottom Line for R17 Review

1. **Three Real Mechanical Wins Shipped Cleanly in `0101e33`:**
   - **`fc_bfb` eco-suicide is 100% dead (`92.5% → 0.0%`):** Across all `480` games, `DfaReferenceBot` never once eco-suicided below `150` without BRFs/Republics and never once hit `0.0` eco (`battle_park` `R20+ Min/End Eco`: `12.3 → 247.3` vs. `r15_s1_gen`, `232.6` vs. `r14_s1_gen`).
   - **R20+ `3-0` Republic scaling genuinely unlocked (`0.00 → 0.83–1.05/g`):** `DfaReferenceBot` upgraded into `>= 1×` `3-0` Republic in **`62.9%`** (`22/35`) of R20+ `battle_park` games vs. `r15_s1_gen` and **`76.9%`** (`30/39`) vs. `r14_s1_gen` (`2× 3-0` in `20.0%` / `28.2%`).
   - **R26+ GZ micro hit near-100% (`96.2%–100.0%` of R26+ games)** with `0.00s` max R26+ freeze and `0` never-GZ R26+ AI deaths, while Offside R1–R19 stayed bit-identical (`100.0%` `r15`/`r14`, `78.75%` `r13`) and `r13_s1_gen` remained pinned at `0.00%` (`0-0-40`) on `battle_park`.

2. **HOWEVER — R16 Stage-0A FAILED the `battle_park` BRF/ZOMG Acid Test (`40-0-0 = 100.0%` for 0-farm pure-eco `r15_s1_gen`) Due to Three Interlocking R20–R26 Logic Traps in `bots.rs`:**
   - **Trap #1 — R25 Emergency GZ Liquidates All `2-0`/`3-0` Farms Before `$14,000` BRF Is Ever Reached (`4-0+ BRFs = 0.00`):** Against real R13–R24 neural pressure (unlike the passive Rust unit test), `DfaRef` spends R20–R24 rebuilding `2× 2-0`, `1-3` ODS, and `1–2× 3-0` Republics. Because line 7837 (`first_farm_30`) has no `else { return; }` guard, `4d` (`2-0 → 3-0`, `$3,200`) spends cash on a 2nd Republic before saving `$14k` for BRF #1. Then on **R25**, the AI BFB/MOAB wave hits while SMFC is on cooldown (`cd=44s`), triggering Priority 2a Emergency GZ — which **liquidates every single farm (`farms = []`)**. At `rnd >= 26`, both `need_brf_scale` (`rnd <= 25`) and `calm_farm_rebuild` (`rnd <= 25`) shut off permanently, so **`96.2%` (`25/26`) vs. `r15_s1_gen` and `100.0%` (`35/35`) vs. `r14_s1_gen` finish R26+ with `0` farms**.
   - **Trap #2 — `bfb_eco_safe` Over-Corrected and Killed `Sent BFB%` From `92.5% → 0.0%` (`0/480` games):** During R20–R25, `need_brf_scale = true` skips Priority 5 completely (even with `2× 3-0` Republics, because `n_brf = 0 < target_brfs = 2`). Once R25 liquidates all farms, `DfaRef` enters R26+ with `n_brf = 0, n_rep = 0, n_plant_plus = 0` and `p.eco = 250.0`. Because `250.0 - 140.0 = 110.0 < 150.0`, `bfb_eco_safe` is **mathematically `false` forever** — reducing `DfaRef` to **`0` BFBs and `0` FC-BFBs across all 480 games**.
   - **Trap #3 — Priority 3 (`target_gz = 1`) + `gz_need` Still Intercepts Every `$14k–$24.3k` Cash Wave Before Priority 5 (`Sent ZOMG% = 0.0%`):** Even though **`24/26`** R26+ games vs. `r15_s1_gen` (median `$21,611`, max `$24,301`) and **`35/35`** vs. `r14_s1_gen` (median `$21,560`, max `$23,862`) accumulated `$14k+` cash, every cash spike occurred right after selling a cooldown GZ (`n_gz_aces == 0 < target_gz = 1`), so Priority 3 immediately consumed all cash on Ace→GZ rebuy before Priority 5 ran (and `gz_need = $17.5k–$22k` zeroed `avail` even otherwise).

---

## 1. Match Outcomes & Game-Length Distribution (4 Maps × 3 Real Models = 480 Games)

### 1.1 `r15_s1_gen` (`D_map=48`, Gen-6 Generalist) — Pre-R16 (`dffbbb4`) vs. Post-R16 (`0101e33`)

*Pre-R16 baselines from `docs/r15_gen6_qre_psro_report.md` (`400g` Offside, `100g` secondary maps, `seed=154001`, Stage-0A `dffbbb4`).*

| Map | Split | Pre-R16 WR% (AvgR) | **Post-R16 W-D-L** | **Post-R16 WR% [95% Wilson CI]** | Δ WR | **AvgR** | **MaxR** | **R18+%** | **R20+%** | **R25+%** | **R30+%** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `offside` | In-pool | `99.75%` (`14.23`) | **40-0-0** | **100.00% [91.2, 100.0]** *(PASS `>=75%`)* | `+0.25 pp` | **14.22** | `19` | `2.5%` | `0.0%` | `0.0%` | `0.0%` |
| `concrete_alley` | In-pool | `98.00%` (`19.12`) | **40-0-0** | **100.00% [91.2, 100.0]** | `+2.00 pp` | **18.82** | `22` | `87.5%` | `32.5%` | `0.0%` | `0.0%` |
| `water_hazard` | In-pool | `100.00%` (`18.11`) | **39-0-1** | **97.50% [87.1, 99.6]** | `-2.50 pp` | **17.70** | `20` | `72.5%` | `2.5%` | `0.0%` | `0.0%` |
| **`battle_park`** | **Held-out** | `97.00%` (`27.84`) | **40-0-0** | **100.00% [91.2, 100.0]** *(FAIL `<=70%`)* | **`+3.00 pp`** | **28.62** | **`38`** | **`90.0%`** | **`87.5%`** | **`70.0%`** | **`62.5%`** |

### 1.2 `r14_s1_gen` (`D_map=48`, Gen-5 Generalist) — Paired Seed Comparison (`dffbbb4` vs. `0101e33`)

*Paired seed formula (`202614 + 26000 + m_idx * 101`, `40g/map`) directly against `docs/r15_stage0a_dfaref_r20_verification.md`.*

| Map | Split | Pre-R16 (`dffbbb4`) WR% (AvgR) | **Post-R16 W-D-L** | **Post-R16 WR% [95% Wilson CI]** | Δ WR | **AvgR** | **MaxR** | **R18+%** | **R20+%** | **R25+%** | **R30+%** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `offside` | In-pool | `100.00%` (`14.15`) | **40-0-0** | **100.00% [91.2, 100.0]** *(PASS `>=75%`)* | `0.00 pp` | **13.88** | `16` | `0.0%` | `0.0%` | `0.0%` | `0.0%` |
| `concrete_alley` | In-pool | `97.50%` (`18.05`) | **38-0-2** | **95.00% [83.5, 98.6]** | `-2.50 pp` | **17.75** | `20` | `75.0%` | `15.0%` | `0.0%` | `0.0%` |
| `water_hazard` | In-pool | `85.00%` (`18.10`) | **34-0-6** | **85.00% [70.9, 92.9]** | `0.00 pp` | **18.57** | `20` | `85.0%` | `5.0%` | `0.0%` | `0.0%` |
| **`battle_park`** | **Held-out** | `97.50%` (`31.20`) | **37-0-3** | **92.50% [80.1, 97.4]** | `-5.00 pp`\* | **31.75** | **`39`** | **`100.0%`** | **`97.5%`** | **`90.0%`** | **`87.5%`** |

*\*All `3/3` `r14_s1_gen` losses on `battle_park` occurred at R18–R20 before SMFC (`2× [BB] Sent Moab`, `1× AI Rainbow`) — **`0` losses past R20**.*

### 1.3 `r13_s1_gen` (`D_map=0`, R13 Baseline) — Paired Seed Comparison (`dffbbb4` vs. `0101e33`)

| Map | Split | Pre-R16 (`dffbbb4`) WR% (AvgR) | **Post-R16 W-D-L** | **Post-R16 WR% [95% Wilson CI]** | **AvgR** | **MaxR** | **R18+%** | **R20+%** | **R25+%** | **R30+%** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `offside` | In-pool | `87.50%` (`15.70`) | **31-1-8** | **78.75% [63.9, 88.6]** *(PASS `>=75%`)* | **16.07** | `19` | `45.0%` | `0.0%` | `0.0%` | `0.0%` |
| `concrete_alley` | In-pool | `7.50%` (`18.70`) | **6-0-34** | **15.00% [7.1, 29.1]** | **18.45** | `20` | `90.0%` | `2.5%` | `0.0%` | `0.0%` |
| `water_hazard` | In-pool | `30.00%` (`18.15`) | **7-0-33** | **17.50% [8.7, 31.9]** | **18.23** | `20` | `95.0%` | `2.5%` | `0.0%` | `0.0%` |
| **`battle_park`** | **Held-out** | `0.00%` (`18.80`) | **0-0-40** | **0.00% [0.0, 8.8]** *(Wall 100% Intact)* | **18.95** | `20` | `100.0%` | `5.0%` | `0.0%` | `0.0%` |

> **Round Histograms (`W` / `L` / `D` split, Post-R16 `0101e33`):**
> - `r15_s1_gen`:
>   - `offside`: W `{R13:1, R14:35, R15:2, R17:1, R19:1}` | L `{}`
>   - `concrete_alley`: W `{R13:2, R15:3, R19:22, R20:10, R21:2, R22:1}` | L `{}`
>   - `water_hazard`: W `{R13:5, R14:2, R15:1, R16:2, R17:1, R19:27, R20:1}` | L `{R18:1}`
>   - `battle_park`: W `{R13:1, R15:3, R19:1, R20:2, R21:1, R22:1, R24:3, R25:2, R26:1, R31:1, R32:9, R33:2, R34:9, R35:2, R38:2}` | L `{}`
> - `r14_s1_gen`:
>   - `offside`: W `{R13:10, R14:26, R15:3, R16:1}` | L `{}`
>   - `concrete_alley`: W `{R13:8, R15:2, R19:24, R20:4}` | L `{R20:2}`
>   - `water_hazard`: W `{R16:3, R17:2, R19:28, R20:1}` | L `{R16:1, R18:3, R19:1, R20:1}`
>   - `battle_park`: W `{R20:1, R25:1, R30:2, R32:15, R33:2, R34:11, R35:1, R37:1, R38:2, R39:1}` | L `{R18:1, R20:2}`
> - `r13_s1_gen`:
>   - `offside`: W `{R13:2, R14:17, R15:3, R18:4, R19:5}` | L `{R18:3, R19:5}` | D `{R18:1}`
>   - `concrete_alley`: W `{R13:1, R14:1, R18:2, R19:2}` | L `{R14:1, R16:1, R18:2, R19:29, R20:1}`
>   - `water_hazard`: W `{R14:1, R15:1, R18:1, R19:4}` | L `{R18:22, R19:10, R20:1}`
>   - `battle_park`: W `{}` | L `{R18:4, R19:34, R20:2}`

---

## 2. Exact `DfaReferenceBot` (P1) R20+ & Full-Game Telemetry

All blimp sends track exact `0.30s` `send_cooldowns` transitions (replaying intermediate `Wait4`/`Wait12` sleep frames on R18+) and are 100% cross-checked against distinct `is_sent=True` blimp IDs (`original_kind` separated) on P0's track.

### 2.1 Direct Before/After Scorecard on Held-Out `battle_park`

| `DfaReferenceBot` Metric on `battle_park` | Pre-R16 (`dffbbb4`, vs. `r14_s1_gen`) | **Post-R16 (`0101e33`, vs. `r15_s1_gen`)** | **Post-R16 (`0101e33`, vs. `r14_s1_gen`)** | **R16 Stage-0A Verdict** |
| :--- | :---: | :---: | :---: | :--- |
| Neural Agent WR% (`W-D-L`) | `97.50%` (`39-0-1`) | **`100.00%`** (`40-0-0`) | **`92.50%`** (`37-0-3`) | **FAIL** (target `<= 70%`; 0-farm pure-eco unpunished) |
| `AvgR` / `MaxR` (`R20+%` / `R25+%` / `R30+%`) | `31.20` / `35` (`97.5%`/`95.0%`/`90.0%`) | **`28.62` / `38`** (`87.5%`/`70.0%`/`62.5%`) | **`31.75` / `39`** (`97.5%`/`90.0%`/`87.5%`) | Deeper R34–R39 endurance via GZ + 250 eco |
| **R20+ Peak `2-0+` Plantations+** (`>=1` rate) | `0.90` (`74.4%`) | **`1.37`** (`74.3%`, `n=35`) | **`1.61`** (`89.7%`, `n=39`) | **IMPROVED** (`+0.47` to `+0.71/g`) |
| **R20+ Peak `3-0+` Republics+** (`>=1` / `>=2`) | `0.00` (`0.0%` / `0.0%`) | **`0.83`** (`62.9%` / `20.0%`) | **`1.05`** (`76.9%` / `28.2%`) | **PARTIAL** (unlocked from `0.00`, below `>= 1.50` target) |
| **R20+ Peak `4-0+` BRFs (`4-2` BRFs)** | `0.00` (`0.00`) | **`0.00` (`0.00`)** (`0/35`) | **`0.00` (`0.00`)** (`0/39`) | **FAIL** (target `>= 0.80/g`; R25 GZ liquidates farms!) |
| **R16–R25 Calm `2-0+` Rebuild** (`>=1` / `>=2`) | `39/40` / `34/40` | **`36/40` (`90.0%`) / `22/40` (`55.0%`)** | **`39/40` (`97.5%`) / `31/40` (`77.5%`)** | Intact |
| **R20+ Zombie `0-0` Farm Streak** (`cash >= $1.6k`) | `0.0s` max | **`6.0s` max** (`2/35 >= 3s`)\* | **`6.3s` max** (`4/39 >= 3s`)\* | Minor (`<=6.3s` transient during heavy rush) |
| **`fc_bfb` Eco-Suicide Rate** (exact / `<150` w/o BRF/Rep) | **`92.5%`** (`37/40` hit `0.0`!) | **`0.0%` (`0/40`)** (`0.0%` hit `0.0`) | **`0.0%` (`0/40`)** (`0.0%` hit `0.0`) | **FIXED (`-92.5 pp`, PASS `0%` target)** |
| **R20+ `Min / End Eco`** (range) | `12.3 / 12.3` (`0.0–253.6`) | **`247.3 / 247.3`** (`202.0–250.0`) | **`232.6 / 232.6`** (`197.0–250.0`) | **FIXED (`+235` eco preserved)** |
| **`ODS%` / `GZ%`** (`GZ%` of R26+) | `72.5%` / `42.5%` (`47.2%` of R26+) | **`62.5%` / `62.5%` (`96.2%` of R26+!)** | **`87.5%` / `87.5%` (`100.0%` of R26+!)** | **MAJOR JUMP (`+49.0 to +52.8 pp` on R26+)** |
| **R26+ GZ Freeze `>= 30s`** (max streak) | `0/36` (`10.2s` max) | **`0/26` (`0.00s` max)** | **`0/35` (`0.00s` max)** | **100% ELIMINATED** |
| **R26+ AI Deaths w/ `$4k+` & `0` GZ** (never-GZ) | `27.8%` (`11.1%` never-GZ) | `18/22` post-sell (**`0/22 = 0.0%` never-GZ!**) | `29/34` post-sell (**`0/34 = 0.0%` never-GZ!**) | **`0%` never-GZ** (all `4k+` deaths are post-sell GZ cycles) |
| **`Sent MOAB%`** (avg/g; R22+ `fc_moab` total) | `35.0%` (`0.35/g`; `0` R22+) | **`7.5%`** (`0.10/g`; `0` R22+) | **`57.5%`** (`0.70/g`; `0` R22+) | Clean R18–R19 `Moab` only (`0` R22+ `fc_moab`) |
| **`Sent BFB%`** (avg/g) | **`92.5%`** (`4.85/g`) | **`0.0%` (`0.00/g`)** | **`0.0%` (`0.00/g`)** | **REGRESSED (`-92.5 pp` — `bfb_eco_safe` deadlocked!)** |
| **`Sent ZOMG%`** (avg/g) | `0.0%` (`0.00/g`) | **`0.0%` (`0.00/g`)** | **`0.0%` (`0.00/g`)** | **FAIL (target `>= 50%`; blocked by R25 GZ + `target_gz`)** |

*\*Transient `0-0` farm hold (`3.3–6.3s` in `2/35` / `4/39` R20+ games) occurs only while `heavy_rush` temporarily blocks `4b` (`can_upgrade_low_farm`) right before upgrading to `2-0`.*

### 2.2 Full 4-Map `DfaReferenceBot` Telemetry — All 3 Models (`0101e33`, `40g/map`)

| Model | Map | Full Peak Farms (`2-0+/3-0+/4-0+`) | **R20+ Peak Farms (`2-0+/3-0+/4-0+`, `n`)** | `Jugg/Trip/SMFC` | `ODS% / GZ%` | **Min / End Eco** (R20+) | **Sent MOAB%** (avg) | **Sent BFB%** | **Sent ZOMG%** | **Eco-Suic%** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`r15_s1_gen`** | `offside` | `2.00 / 0.00 / 0.00` | — (`n=0`) | `1.02 / 3.02 / 1.00` | `0.0% / 0.0%` | `250.0 / 250.0` (—) | `0.0%` (`0.00`) | `0.0%` | `0.0%` | `0.0%` |
| **`r15_s1_gen`** | `concrete_alley` | `2.00 / 0.00 / 0.00` | `0.08 / 0.00 / 0.00` (`n=13`) | `1.93 / 3.85 / 1.00` | `0.0% / 0.0%` | `250.0 / 250.0` (`250.0/250.0`) | `0.0%` (`0.00`) | `0.0%` | `0.0%` | `0.0%` |
| **`r15_s1_gen`** | `water_hazard` | `2.00 / 0.00 / 0.00` | `0.00 / 0.00 / 0.00` (`n=1`) | `1.98 / 3.80 / 0.97` | `0.0% / 0.0%` | `249.4 / 249.4` (`250.0/250.0`) | `2.5%` (`0.03`) | `0.0%` | `0.0%` | `0.0%` |
| **`r15_s1_gen`** | **`battle_park`** | `1.98 / 0.72 / 0.00` | **`1.37 / 0.83 / 0.00`** (`n=35`) | `2.00 / 3.90 / 0.97` | **`62.5% / 62.5%`** | **`247.6 / 247.6`** (`247.3/247.3`) | **`7.5%`** (`0.10`) | **`0.0%`** | **`0.0%`** | **`0.0%`** |
| `r14_s1_gen` | `offside` | `2.00 / 0.00 / 0.00` | — (`n=0`) | `1.50 / 3.00 / 0.93` | `0.0% / 0.0%` | `250.0 / 250.0` (—) | `0.0%` (`0.00`) | `0.0%` | `0.0%` | `0.0%` |
| `r14_s1_gen` | `concrete_alley` | `1.95 / 0.00 / 0.00` | `0.00 / 0.00 / 0.00` (`n=6`) | `1.82 / 3.73 / 1.00` | `0.0% / 0.0%` | `250.0 / 250.0` (`250.0/250.0`) | `0.0%` (`0.00`) | `0.0%` | `0.0%` | `0.0%` |
| `r14_s1_gen` | `water_hazard` | `2.00 / 0.00 / 0.00` | `0.00 / 0.00 / 0.00` (`n=2`) | `2.00 / 4.00 / 1.00` | `0.0% / 0.0%` | `246.6 / 247.6` (`238.0/238.0`) | `12.5%` (`0.12`) | `0.0%` | `0.0%` | `0.0%` |
| `r14_s1_gen` | **`battle_park`** | `2.00 / 1.02 / 0.00` | **`1.61 / 1.05 / 0.00`** (`n=39`) | `2.00 / 3.83 / 1.00` | **`87.5% / 87.5%`** | **`232.4 / 232.4`** (`232.6/232.6`) | **`57.5%`** (`0.70`) | **`0.0%`** | **`0.0%`** | **`0.0%`** |
| `r13_s1_gen` | `offside` | `2.00 / 0.00 / 0.00` | — (`n=0`) | `1.43 / 3.08 / 1.00` | `0.0% / 0.0%` | `234.9 / 235.8` (—) | `45.0%` (`0.55`) | `0.0%` | `0.0%` | `0.0%` |
| `r13_s1_gen` | `concrete_alley` | `2.00 / 0.00 / 0.00` | `0.00 / 0.00 / 0.00` (`n=1`) | `1.93 / 3.88 / 0.97` | `0.0% / 0.0%` | `248.8 / 273.2` (`250.0/250.0`) | `5.0%` (`0.05`) | `0.0%` | `0.0%` | `0.0%` |
| `r13_s1_gen` | `water_hazard` | `2.02 / 0.00 / 0.00` | `1.00 / 0.00 / 0.00` (`n=1`) | `2.00 / 3.95 / 1.00` | `5.0% / 0.0%` | `243.4 / 263.2` (`250.0/250.0`) | `27.5%` (`0.28`) | `0.0%` | `0.0%` | `0.0%` |
| `r13_s1_gen` | **`battle_park`** | `2.08 / 0.00 / 0.00` | `1.00 / 0.00 / 0.00` (`n=2`) | `2.00 / 4.00 / 1.00` | `2.5% / 0.0%` | `243.6 / 279.0` (`218.5/218.5`) | `25.0%` (`0.25`) | `0.0%` | `0.0%` | `0.0%` |

---

## 3. Exact Root-Cause Forensics: Why `4-0 BRF = 0.00`, `Sent ZOMG = 0.0%`, and `Sent BFB = 0.0%`

Direct live-trace inspection of `battle_park` vs. `r15_s1_gen` alongside `crates/btdb-sim/src/bots.rs` (`0101e33`, lines `7800–8180`) exposes the exact three-stage chain reaction that turned `DfaReferenceBot` into a passive R20–R38 defender — and explains why the synthetic Rust unit test (`dfa_reference_bot_scales_brfs_and_sends_zomg_vs_smfc_defender_on_battle_park`) passed while real games failed `0/74`:

1. **Why `4-0` BRF = `0.00` (`0/74` R20+ games vs. `r15_s1_gen` + `r14_s1_gen`):**
   - In the Rust unit test, the opponent sends `&[]` (zero bloons from R18–R27) and `DfaRef` starts R18 with a pre-built `$25k+` defense (`2× 4-2` Jugg, `1× 2-4` SMFC, `2× 2-3` Trip, `4× 2-0` Darts, `1× 1-3` ODS).
   - Against real `r15_s1_gen` / `r14_s1_gen`, relentless R13–R20 Lead/Zebra/Rainbow/MOAB pressure forces SMFC farm liquidations on R18–R20, leaving `DfaRef` at R20–R21 with `0–1× 2-0` farm, `0-2` Ace, and `~$800–$2,000` cash.
   - Across R20–R24, `DfaRef` rebuilds `2× 2-0`, upgrades `1-3` ODS (`$4,000`), and upgrades `1–2× 3-0` Republics (`$3,200` each). Crucially, line 7837 (`first_farm_30 -> 4-0`) has **no `else { return; }`**, so when `cash` hits `$3,200`, `4d` (`2-0 → 3-0`, line 7951) buys a **2nd `3-0` Republic** instead of saving toward the `$14,000` 1st BRF.
   - Then on **R25** (verified directly in trace: `G0 t=514.4s` & `G1 t=525.8s`, holding `['2-0', '3-0']` + `$2,500–$3,000`), the R25 AI BFB/MOAB wave arrives while SMFC is on cooldown (`cd=44s`), triggering **Priority 2a Emergency GZ**, which **liquidates 100% of `DfaRef`'s farms (`farms = []`)** to fund a `0-4`/`1-4` GZ!
   - At `rnd >= 26`, both `need_brf_scale` (`rnd <= 25`, line 7828) and `calm_farm_rebuild` (`rnd <= 25`, line 7928) turn permanently `false` — so `DfaRef` **never rebuilds a single farm from R26–R39** (`25/26 = 96.2%` vs. `r15_s1_gen` and `35/35 = 100.0%` vs. `r14_s1_gen` die on R26+ with `0` farms).

2. **Why `Sent BFB%` Collapsed From `92.5%` → `0.0%` (`0/480` games):**
   - During **R20–R25**, `need_brf_scale = true` skips Priority 5 completely (line 8026: `if rnd >= self.close_round && !extreme_rush && !need_brf_scale`). Even in the `20.0%–28.2%` of R20+ games that reached `2× 3-0` Republics, `n_brf = 0 < target_brfs (2)` kept `need_brf_scale = true` and blocked all sends!
   - During **R26–R39**, R25 Emergency GZ has already wiped all farms (`n_brf = 0, n_rep = 0, n_plant_plus = 0`), while `p.eco` sits at `250.0` (`232.6–247.3` avg) and `opp_has_moab_def = true` (`r15_s1_gen` has `4.80–7.23` SMFCs + `15.43` Trips). In `bfb_eco_safe` (line 8071):
     - `n_brf >= 1 || n_rep >= 2` is **`false`**, AND
     - `(n_plant_plus >= 2 || n_rep >= 1) && (p.eco - 140.0 >= 150.0)` is **doubly `false`** (`0` farms AND `250 - 140 = 110 < 150`!).
   - Consequently, `DfaReferenceBot` fired **`0` BFBs and `0` FC-BFBs** across all `480` games.

3. **Why `Sent ZOMG%` Remained `0.0%` (`0/480` games) Despite `$21.6k` Median Cash Spikes:**
   - Across R26+ `battle_park` games, **`24/26` (`92.3%`)** vs. `r15_s1_gen` (median `$21,611`, max `$24,301`) and **`35/35` (`100.0%`)** vs. `r14_s1_gen` (median `$21,560`, max `$23,862`) exceeded `$14,000` cash (`>= $11,000` `zomg_funded` threshold).
   - Yet **`0` ZOMGs** were ever sent because every cash spike happened immediately after selling a cooldown GZ (`n_gz_aces == 0 < target_gz = 1`), so **Priority 3 (`n_gz_aces < target_gz`, line 7857) intercepted 100% of cash spikes before Priority 5** — and even when `cash` hit `$9.1k–$10.3k` mid-cycle (e.g., `G1 t=655.1s cash=$9,768`, `G1 t=678.2s cash=$10,344`), `zomg_funded` required `cash >= $11,000` AND `gz_need = $17.5k–$22k` (line 8031) drove `avail = 0.0`!

---

## 4. Exact Forensic Death Causes (`frame_skip=1` Pre-Death Snapshots)

### 4.1 Neural Losses (`r15_s1_gen`: `1/160`; `r14_s1_gen`: `11/160`; `r13_s1_gen`: `115/160`)

| Model | Map | Neural Losses | Death Rounds | Exact Killing Threats (`original_layer` → child) | Loser Board State at Death | Root Cause |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **`r15_s1_gen`** | `offside` / `concrete_alley` / **`battle_park`** | **0 / 120** | — | **None (`120-0-0`)** | Zero losses (`battle_park`: `0.000` `2-0+` farms, `4.80` SMFCs [`7.23` in R26+, max `13`], `986.6` max eco [`1,153.1` in R26+]) | Pure-eco 0-farm SMFC board faced **`0` BFBs and `0` ZOMGs** on `battle_park`. |
| **`r15_s1_gen`** | `water_hazard` | **1 / 40** | `R18` (`1`) | **1× `[BB] Sent Moab`** (child: Blue) | `SMFC=0`, `TB=2`, `ZERO_LEAD=0` | Isolated R18 `[BB]` MOAB punish on short-medium track. |
| `r14_s1_gen` | `concrete_alley` | **2 / 40** | `R20` (`2`) | **2× AI Lead** (children: Pink, Blue) | `SMFC=0`, `TB=1.0`, `ZERO_LEAD=0` | Isolated R20 AI leaks. |
| `r14_s1_gen` | `water_hazard` | **6 / 40** | `R16` (`1`), `R18` (`3`), `R19` (`1`), `R20` (`1`) | **4× `[BB] Sent Moab`** (`3` Ceram, `1` Moab), `1× [BB] Sent Lead`, `1× AI Lead` | `SMFC=0`, `TB=1.5`, `ZERO_LEAD=1/6` | R18–R19 `[BB]` MOAB punish on `0-SMFC` board. |
| `r14_s1_gen` | **`battle_park`** | **3 / 40** | `R18` (`1`), `R20` (`2`) | **2× `[BB] Sent Moab`** (children: Pink), **1× AI Rainbow** (Blue) | `Jugg=1, Trip=7–10, SMFC=0, TB=1–2, eco=518–666` | All 3 losses pre-R21; **`0` losses R21–R39** (faced `0` BFBs, `0` ZOMGs). |
| `r13_s1_gen` | `offside` | **8 / 40** (+1D) | `R18` (`3`), `R19` (`5`) | **6× `[BB] Sent Moab`**, `1× [BB] Ceramic`, `1× [BB] Rainbow` | `ZERO_LEAD=5/8`, `SMFC=0`, `TB=1.88` | Standard R18–R19 MOAB punish. |
| `r13_s1_gen` | `concrete_alley` / `water_hazard` / **`battle_park`** | **107 / 120** (`40/40` on `bp`) | `R18–R20` (`105/107`) | **`battle_park` (`40/40`):** `11× [BB] Sent Lead`, `10× [BB] Sent Moab`, `19× AI` (`9` Rainbow, `9` White, `1` Black) | `battle_park`: **`ZERO_LEAD=37/40 (92.5%)`**, `ZERO_CAMO=13/40`, `SMFC=0`, `TB=1.77` | Exact Stage-0D R18–R19 Jugg self-liquidation wall 100% preserved. |

### 4.2 `DfaReferenceBot` Losses vs. `r15_s1_gen` (`159 / 160`) & `r14_s1_gen` (`149 / 160`)

| Model | Map | `DfaRef` Losses | Death Rounds | Primary Killing Threats (`original_layer`) | `DfaRef` State at Death | Root Cause |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **`r15_s1_gen`** | `offside` | **40 / 40** | `R13–R15` (`38`), `R17–R19` (`2`) | **36× Sent (`90.0%`)** (`29` Zebra, `3` White, `2` Lead, `1` `[BB]` Rainbow), `4× AI` | `cash=$221`, `eco=250.0`, `f20+=0.00`, `TB=0.97` | Clean R14 Zebra rush on short track (bit-identical R1–R19). |
| **`r15_s1_gen`** | `concrete_alley` | **40 / 40** | `R13–R15` (`5`), **`R19–R20` (`32`)**, `R21–R22` (`3`) | **32× AI (`80.0%`)** (`14` White, `10` Lead, `4` Zebra, `2` Rainbow), `8× Sent` (`5` Lead) | `cash=$761`, `eco=250.0`, `f20+=0.05`, `TB=0.17` | R19–R20 sustain break after R13–R18 SMFC farm liquidation. |
| **`r15_s1_gen`** | `water_hazard` | **39 / 40** | `R13–R17` (`11`), **`R19–R20` (`28`)** | **20× Sent (`51.3%`)** (`14` Lead, `4` Rainbow, `2` Zebra), **19× AI (`48.7%`)** (`8` Black, `8` White) | `cash=$888`, `eco=250.0`, `f20+=0.21`, `TB=0.33` | R19 Lead/AI break whenever R18 `[BB]` MOAB doesn't close. |
| **`r15_s1_gen`** | **`battle_park`** | **40 / 40** | `R13–R19` (`5`), `R20–R25` (`9`), **`R26–R38` (`26`)** (`R32:9, R34:9, R35:2, R38:2`) | **Overall:** `27× AI (67.5%)`, `13× Sent (32.5%)` (`6` Lead, `3` **Sent BFB**, `2` Rainbow). **R26+ (`26`):** **`22× AI (84.6%)`** (`10` AI Ceramic, `9` AI BFB, `1` AI MOAB, `2` other), `4× Sent` (`3` Sent BFB, `1` Sent MOAB) | `cash=$3,318` (max `$6,512`), `eco=247.6`, **`f20+=0.03` (`25/26` R26+ ended with `0` farms!)**, `GZ=0.00`, `ODS=0.62`, `TB=0.07` | **Post-R25 economic starvation:** R25 Emergency GZ wipes farms; `rnd <= 25` prevents rebuilding; `0` BFBs / `0` ZOMGs give `r15_s1_gen` a free ride to `7.23` SMFCs + `1,153` eco while `DfaRef` runs out of GZ-micro cash on R32–R38 AI Ceramic/BFB waves. |
| `r14_s1_gen` | **`battle_park`** | **37 / 40** | `R20–R25` (`2`), **`R30–R39` (`35`)** (`R32:15, R34:11, R37–R39:4`) | **R26+ (`35`):** **`34× AI (97.1%)`** (`16` AI Ceramic, `11` AI BFB, `5` AI MOAB, `2` other), `1× Sent` | `cash=$4,792` (max `$5,959`), `eco=233.6`, **`f20+=0.00` (`35/35` ended with `0` farms!)**, `GZ=0.00`, `ODS=0.95` | Identical R25 farm liquidation → zero-offense R32–R39 AI attrition death (lasting `+2–4` rounds longer than Pre-R16 thanks to `233.6` vs. `12.2` eco and `100%` R26+ GZ activation). |

---

## 5. Crisp Conclusion & Exact 4-Point R17 Remediation Plan (`bots.rs` Only, Zero `sim_hash` Impact)

**Summary Verdict:** R16 Stage-0A (`0101e33`) **cleanly eliminated `fc_bfb` eco-suicide (`92.5% → 0.0%`)**, **unlocked R20+ `3-0` Republics (`0.00 → 0.83–1.05/g`)**, **lifted R26+ GZ activation to `96.2%–100.0%` (`0.00s` freeze)**, and **preserved Offside R1–R19 bit-parity + the `r13_s1_gen` wall** — **but it FAILED the core `battle_park` BRF + ZOMG acid test (`4-0+ BRFs = 0.00`, `Sent ZOMG% = 0.0%`, `Sent BFB% = 0.0%`, `r15_s1_gen = 100.0%` WR)**. Until the 4 surgical fixes below land in R17 Stage-0A, `DfaReferenceBot` cannot force `r15_s1_gen` / `r16_s1_gen` out of 0-farm pure-eco SMFC play on long maps:

1. **R17 Fix #1 — Reach `1× 4-2` BRF Before R25 & Allow R26–R28 Farm Recovery:**
   - In `crates/btdb-sim/src/bots.rs` line 7837 (`first_farm_30 -> 4-0`), add an explicit save-return (`if n_brf == 0 && rnd >= self.close_round && need_brf_scale { return; }`) once `n_rep >= 1` so cash goes straight to the **1st `$14,000` `4-0`/`4-2` BRF** instead of spending `$3,200` in `4d` on a 2nd `3-0` Republic first.
   - Extend `need_brf_scale` and `calm_farm_rebuild` from `rnd <= 25` to `rnd <= 28` (when `n_brf < target_brfs`), and during R24–R25 AI BFB waves prefer **SMFC sell-rebuy (`~$5.2k` net)** over liquidating `3-0` Republics / `4-0` BRFs into a `$17.5k` Emergency GZ whenever an active SMFC cycle can pop the wave.
2. **R17 Fix #2 — Unblock Priority 5 ZOMGs Ahead of Proactive `target_gz` Rebuy:**
   - Stop blocking Priority 5 when `n_brf >= 1` (currently `need_brf_scale` holds off Priority 5 until `n_brf >= target_brfs = 2`, preventing even a `1`-BRF bot from sending on R22–R25!).
   - On R24+ when no immediate exit emergency exists (`!extreme_rush && !heavy_rush`) and `cash >= $9,000` (`n_brf >= 1 || n_rep >= 2 || (rnd >= 26 && cash >= 10000.0)`), allow Priority 5's **ZOMG (`$9,000`) + layered `[BB] fc_bfb`** to fire **before** Priority 3's proactive `target_gz = 1` rebuy drains `$17.5k–$21.6k` cash spikes (Priority 2a still guarantees atomic emergency GZ defense).
3. **R17 Fix #3 — Relax `bfb_eco_safe` From Deadlocking at `250` Base Eco (`Sent BFB%`: `0% → 70%+`):**
   - Because `DfaReferenceBot`'s standard farm-eco baseline is `250.0` eco and `fc_bfb` costs `-140.0` eco (`250 - 140 = 110 < 150`), requiring `next_eco >= 150.0` blocks **even a single `fc_bfb`** whenever `n_brf == 0 && n_rep < 2`.
   - Allow **stacked `[BB] fc_bfb` bursts** (`avail >= $5,000` or layered behind an active ZOMG) whenever `n_brf >= 1 || n_rep >= 2 || (n_rep >= 1 && p.eco >= 200.0)` — keeping `eco == 0` suicide dead while restoring real R22–R26 BFB pressure.
4. **R17 Fix #4 — Harden the Rust Unit Test Against Real R18–R25 Pressure:**
   - Upgrade `dfa_reference_bot_scales_brfs_and_sends_zomg_vs_smfc_defender_on_battle_park` to start from an actual post-R18 liquidation state (`1× 2-0` farm, `0-2` Ace, no pre-built `$25k` defense) under periodic R18–R24 opponent Lead/Rainbow sends so Rust CI catches R25 GZ farm liquidation and `0`-BRF / `0`-ZOMG regressions immediately.
