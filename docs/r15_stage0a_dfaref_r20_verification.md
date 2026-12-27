# R15 Stage-0A Hardened `DfaReferenceBot` (R20–R26 Farm/GZ/BFB Fix) Empirical Verification (`dffbbb4`)

**Date:** 2026-12-27  
**Verified Commit:** `dffbbb4` (`R15 Stage 0: DfaRef R20-R26 farm/GZ/BFB fix, exact mirror-balanced forks, basin-floored deploy LP, btdb_live map router`; `btdb_env` compiled at `dffbbb4`)  
**Provenance:** `SIM_PHYSICS_VERSION = "btdb-sim-v2026.5-parity"`, `V5_MASK_VERSION = "v5-mask-2026.5-tgt1.5s-ace2s-24sends"`, Offside `sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`  
**Eval Protocol:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `RAYON_NUM_THREADS=4`), `40` games/map (`320` primary games + `40` independent `battle_park` replication games), `seat=P0` vs native Rust `DfaReferenceBot` (`bot_mode=26`) as `P1`, `--sim2real`, stochastic sampling (`greedy=False`), `frame_skip=6`, `max_ticks=20000`, canonical seed `202614` (`+ 26000 + m_idx * 101`).  
**Subjects Tested:**
- `r14_s1_gen` (`checkpoints_r14_gen5/r14_s1_gen/latest.pt`, `D_map=48`, 22-map R14 generalist)
- `r13_s1_gen` (`checkpoints_r13_orthogonal/r13_s1_gen/latest.pt`, `D_map=0`, R13 generalist baseline)

---

## Executive Verdict

1. **Stage 0A mechanically fixed zombie `0-0` farms, R16–R22 `2-0` Plantation rebuilds, R22+ `fc_moab` eco-suicide, R26+ GZ freeze, and BFB launch rate — a massive telemetry transformation on held-out `battle_park` vs. `r14_s1_gen`:**
   - **Zombie `0-0` Farms on R20+ — ELIMINATED (`0.0s` max streak across `39/39` R20+ games):** After R13–R18 SMFC farm liquidations, `DfaReferenceBot` rebuilt `>= 1` `2-0` Plantation in **`39/40` (`97.5%`)** games (`2× 2-0` in `34/40 = 85.0%`), carrying upgraded farms into R20+ in **`74.4%`** of R20+ games (`R20+ Peak 2-0+ = 0.90` vs. Pre-Stage-0A `0.00`).
   - **R22+ `fc_moab` Eco-Suicide — ELIMINATED (`0` sends across all 320 games):** `Sent MOAB%` on `battle_park` (`35.0%`, `0.35/g`) consists exclusively of regular R18–R19 `Moab` sends; `0` R22+ `fc_moab` sends occurred.
   - **BFB Launch Rate — SURGED `+72.5 pp` (`20% → 92.5%`):** On `battle_park`, `DfaReferenceBot` sent BFBs in **`37/40` (`92.5%`, `94.9%` of R20+ games)** averaging **`4.85` BFBs/game** (`4.97`/R20+ game; independent replication draw confirmed `85.0%`, `4.03` BFBs/game, up to `8` in one game).
   - **R26+ GZ Unfreeze — DRAMATICALLY IMPROVED (`0% → 42.5%` GZ, `72.5%` ODS):** `DfaReferenceBot` built `ODS` in **`72.5%`** (`74.4%` of R20+) and built/micro'd `GZ` in **`42.5%`** (`17/40`, `47.2%` of R26+ games), with **`0/36` (`0.0%`)** hitting a `>= 30s` R26+ freeze (max streak `10.2s`). R26+ AI deaths holding `>= $4,000` cash with `0` GZ fell from Pre-Stage-0A **`88.2%`** to **`27.8%`** (`10/36`), and `6/10` of those had already built & micro'd GZ earlier before dying post-sell (only **`4/36 = 11.1%`** died with `>= $4k` having never built GZ, max cash `$5,626`).

2. **HOWEVER — Stage 0A did NOT punish 0-farm pure-eco `r14_s1_gen` on `battle_park` (`39-0-1`, `97.50% [87.1, 99.6]`), because two structural R22–R26 loopholes remain:**
   - **Loophole #1 (`fc_bfb` Eco-Suicide):** Stage 0A put an `eco < 150` guard on `fc_moab`, **but NOT on `fc_bfb` (`-140` eco per send)**! Firing `4–8` `fc_bfb`s on R23–R28 with `0–1` `2-0` farms drains `DfaReferenceBot`'s own eco straight to **`0.0` in `37/40` (`92.5%`) `battle_park` games** (`R20+ Min/End Eco = 12.3 / 12.3`, hitting `0.0` by R25–R29 in `100%` of R26+ games!). Meanwhile, 0-farm pure-eco `r14_s1_gen` scales to **`1,093` eco** and **`4.90` peak SMFCs** (up to `9–10` SMFCs + `11–19` Trip Darts), casually shredding single spaced `$2,500` `fc_bfb`s while `DfaReferenceBot` starves to death on **R30–R35 AI Ceramic/MOAB/BFB waves** (`35/39 = 89.7%` AI deaths, `25/39` on R32 alone).
   - **Loophole #2 (`Peak 3-0+ / 4-0+ Farms = 0.00` & `Sent ZOMG% = 0.0%`):** At `rnd >= 20`, `ready_to_close = true` disables `2-0 → 3-0 → 4-0` upgrades (`4d`/`4e`), and on R22+ Priority 5 sets `holding_for_heavy_send = true` whenever `fc_bfb` (`1.0s` cooldown) is ready, spending every `$2,500` on `fc_bfb`. Consequently, `0/19` non-GZ R26+ games ever accumulated `$7,500` (`zomg_economical`, max cash `$5,626`), while in `17/17` (`100%`) games that did exceed `$7,500` (`$9.1k–$23.6k` from GZ micro), Priority 3 (`n_gz_aces < target_gz`, `target_gz = 2–3`) immediately intercepted all cash to rebuy the Ace→GZ chain and returned before Priority 5 (`ZOMG`) was ever reached.

3. **Offside `>= 75%` Vetting Gate & Stage-0D Medium/Long-Map Wall — 100% INTACT:**
   - On `offside`, `r14_s1_gen` scored **`100.00% [91.2, 100.0]`** (`40-0-0`, `AvgR 14.15`) and `r13_s1_gen` scored **`87.50% [73.9, 94.5]`** (`35-0-5`, `AvgR 15.70`) — zero vetting regression.
   - Against `r13_s1_gen` (`D_map=0`), `DfaReferenceBot` preserves the full Stage-0D wall on medium/long maps: **`7.50%`** (`3-0-37`) on `concrete_alley`, **`30.00%`** (`12-0-28`) on `water_hazard`, and **`0.00%`** (`0-0-40`, `AvgR 18.80`) on held-out `battle_park`.

---

## 1. Match Outcomes & Game-Length Distribution vs. Pre-Stage-0A Baseline

### 1.1 `r14_s1_gen` (`D_map=48`) — Pre-Stage-0A (Stage 0D) vs. Post-Stage-0A (`dffbbb4`)

*Pre-Stage-0A baselines from `docs/r14_gen5_qre_psro_report.md` (100g–400g `eval_r14_multimap_suite.py`) and Reviewer #3's `battle_park` audit (`85–91%`, `AvgR 28.9–30.9`).*

| Map | Split | Pre-0A WR% | **Post-0A W-D-L** | **Post-0A WR% [95% Wilson CI]** | Δ WR | Pre-0A AvgR | **Post-0A AvgR** | **MaxR** | **R18+%** | **R20+%** | **R25+%** | **R30+%** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `offside` | In-pool | `98.25%` | **40-0-0** | **100.00% [91.2, 100.0]** *(PASS `>=75%`)* | `+1.75 pp` | `14.15` | **14.15** | `18` | `2.5%` | `0.0%` | `0.0%` | `0.0%` |
| `concrete_alley` | In-pool | `99.00%` | **39-0-1** | **97.50% [87.1, 99.6]** | `-1.50 pp` | `17.94` | **18.05** | `20` | `80.0%` | `22.5%` | `0.0%` | `0.0%` |
| `water_hazard` | In-pool | `88.00%` | **34-0-6** | **85.00% [70.9, 92.9]** | `-3.00 pp` | `18.37` | **18.10** | `20` | `82.5%` | `2.5%` | `0.0%` | `0.0%` |
| **`battle_park`** | **Held-out** | `85–91%` | **39-0-1**\* | **97.50% [87.1, 99.6]** | **`+6.5 to +12.5 pp`** | `28.9–30.9` | **31.20** | **`35`** | **`97.5%`** | **`97.5%`** | **`95.0%`** | **`90.0%`** |

*\*Replicated across two independent stochastic 40-game CPU draws on `battle_park`: Draw #1 = `39-0-1` (`97.50%`, `AvgR 30.38`, `MaxR 37`, `R25+ 85.0%`, `R30+ 85.0%`, `Sent BFB 85.0%`, `GZ 45.0%`); Draw #2 (exact `original_kind`-separated blimp tracker, reported in tables above) = `39-0-1` (`97.50%`, `AvgR 31.20`, `MaxR 35`, `R25+ 95.0%`, `R30+ 90.0%`, `Sent BFB 92.5%`, `GZ 42.5%`). Combined `battle_park` = `78-0-2` (`97.50% [91.3, 99.3]`).*

### 1.2 `r13_s1_gen` (`D_map=0`) — Stage-0D (`2c9e52a`) vs. Post-Stage-0A (`dffbbb4`)

*Paired seed formula (`202614 + 26000 + m_idx * 101`, `40g/map`) against `docs/r14_stage0d_dfaref_verification.md`.*

| Map | Split | Stage-0D WR% (40g / 100–400g) | **Post-0A W-D-L** | **Post-0A WR% [95% Wilson CI]** | Stage-0D AvgR | **Post-0A AvgR** | **MaxR** | **R18+%** | **R20+%** | **R25+%** | **R30+%** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `offside` | In-pool | `92.50%` / `87.75%` | **35-0-5** | **87.50% [73.9, 94.5]** *(PASS `>=75%`)* | `15.88` | **15.70** | `19` | `35.0%` | `0.0%` | `0.0%` | `0.0%` |
| `concrete_alley` | In-pool | `5.00%` / `2.00%` | **3-0-37** | **7.50% [2.6, 19.9]** | `18.88` | **18.70** | `20` | `95.0%` | `2.5%` | `0.0%` | `0.0%` |
| `water_hazard` | In-pool | `25.00%` / `15.00%` | **12-0-28** | **30.00% [18.1, 45.4]** | `18.48` | **18.15** | `19` | `92.5%` | `0.0%` | `0.0%` | `0.0%` |
| **`battle_park`** | **Held-out** | `0.00%` / `0.00%` | **0-0-40** | **0.00% [0.0, 8.8]** | `19.07` | **18.80** | `20` | `97.5%` | `2.5%` | `0.0%` | `0.0%` |

> **Round Histograms (`W` / `L` split, Post-Stage-0A):**
> - `r14_s1_gen`:
>   - `offside`: Wins `{R13:7, R14:27, R15:2, R16:2, R17:1, R18:1}` | Losses `{}`
>   - `concrete_alley`: Wins `{R13:7, R14:1, R19:23, R20:8}` | Losses `{R20:1}`
>   - `water_hazard`: Wins `{R13:2, R14:1, R16:2, R17:2, R18:4, R19:22, R20:1}` | Losses `{R18:6}`
>   - `battle_park`: Wins `{R14:1, R25:2, R30:3, R31:1, R32:25, R33:1, R35:6}` | Losses `{R20:1}`
> - `r13_s1_gen`:
>   - `offside`: Wins `{R14:20, R15:6, R18:7, R19:2}` | Losses `{R18:1, R19:4}`
>   - `concrete_alley`: Wins `{R13:1, R17:1, R19:1}` | Losses `{R18:5, R19:31, R20:1}`
>   - `water_hazard`: Wins `{R14:2, R16:1, R18:4, R19:5}` | Losses `{R16:1, R18:16, R19:11}`
>   - `battle_park`: Wins `{}` | Losses `{R16:1, R18:6, R19:32, R20:1}`

---

## 2. Exact `DfaReferenceBot` (P1) R20+ & Full-Game Telemetry

All blimp sends track exact `original_kind` on P0's track combined with P1 `send_cooldowns` transitions (strictly separating real sent MOABs from MOAB children spawned when a sent BFB pops).

### 2.1 Direct Before/After Scorecard on Held-Out `battle_park` vs. `r14_s1_gen`

| `DfaReferenceBot` Metric (`battle_park` vs. `r14_s1_gen`) | Pre-Stage-0A Baseline (Reviewer #3) | **Post-Stage-0A (`dffbbb4`, Primary 40g)** | **Stage-0A Verdict** |
| :--- | :---: | :---: | :--- |
| `r14_s1_gen` WR% (`W-D-L`) | `85–91%` (`91-0-9` in R14 audit) | **`97.50% [87.1, 99.6]`** (`39-0-1`) | **Not punished** (0-farm pure-eco still wins) |
| `AvgR` / `MaxR` (`R25+%` / `R30+%`) | `28.9–30.9` | **`31.20` / `35`** (`95.0%` / `90.0%`) | Games still reach R30–R35 attrition |
| **R16–R22 `2-0` Plantation Rebuild** (after 0-farm dip) | `0` upgraded farms | **`39/40` (`97.5%`) rebuilt `>=1`; `34/40` (`85.0%`) rebuilt `2×`** | **FIXED** |
| **R20+ Peak Farms (`2-0+` / `3-0+` / `4-0+`)** | `0.00 / 0.00 / 0.00` | **`0.90 / 0.00 / 0.00`** (`74.4%` had `>=1` `2-0+` in R20+) | **`2-0+` FIXED; `3-0+`/`4-0+` still blocked** |
| **R20+ Zombie `0-0` Farm Streak** (`cash >= $1.6k`) | Persistent deadlock | **`0.0s` max** (`0/39` R20+ games; `0% >= 3s` full-game) | **100% ELIMINATED** |
| **R20+ `Min / End Eco`** (range) | `0–83` eco | **`12.3 / 12.3`** (`0.0–253.6`; `0.0` in `37/40 = 92.5%`!) | **STILL BROKEN (`fc_bfb` eco-suicide!)** |
| **R22+ `fc_moab` Eco-Suicide** (`farms < 2, eco < 150`) | Frequent | **`0 / 40` (`0.0%`)** (`0` R22+ `fc_moab` sends!) | **100% ELIMINATED** |
| **Peak `ODS` / `GZ`** (`>= 1` rate) | Frozen before GZ | **`0.72` (`72.5%`) ODS / `0.42` (`42.5%`) GZ** (`47.2%` of R26+) | **MAJOR IMPROVEMENT** |
| **R26+ GZ Freeze** (`>= 30s` w/ `$4k+, eco<=150, 0 GZ`) | Chronic | **`0 / 36` (`0.0%`)** (max streak `10.2s`, `1/36 >= 10s`) | **ELIMINATED** |
| **R26+ AI Deaths w/ `$4k+` Cash & `0` GZ at Death** | **`88.2%`** (`$4k–$8k` frozen cash) | **`27.8%`** (`10/36`; only **`4/36 = 11.1%`** never built GZ!) | **MAJOR IMPROVEMENT (`-60.4 pp`)** |
| **`Sent MOAB%`** (avg/g) | — | **`35.0%`** (`0.35/g`, all R18–R19 regular `Moab`) | Clean (`0` R22+ `fc_moab` spam) |
| **`Sent BFB%`** (avg/g) | **`20%`** | **`92.5%`** (`4.85/g`; `94.9%` of R20+, `4.97/g`) | **MASSIVE JUMP (`+72.5 pp`)** |
| **`Sent ZOMG%`** (avg/g) | **`0%`** | **`0.0%`** (`0.00/g`) | **STILL `0%` (blocked by `fc_bfb` + `target_gz`)** |

### 2.2 Full 4-Map `DfaReferenceBot` Telemetry — vs. `r14_s1_gen` (`D_map=48`)

| Map | Full Peak Farms (`2-0+ / 3-0+ / 4-0+`) | **R20+ Peak Farms (`2-0+ / 3-0+ / 4-0+`, `n`)** | Rebuilt `2-0+` (`2×`) | `Jugg / Trip / SMFC` | `ODS%` / `GZ%` | **Min / End Eco** (R20+) | **Sent MOAB%** (avg) | **Sent BFB%** (avg) | **Sent ZOMG%** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `offside` | `2.00 / 0.00 / 0.00` | — (`n=0`) | `0/40` (`0`) | `1.65 / 3.00 / 0.95` | `0.0% / 0.0%` | `249.3 / 249.3` (—) | `2.5%` (`0.03`) | `0.0%` (`0.00`) | `0.0%` |
| `concrete_alley` | `1.98 / 0.00 / 0.00` | `0.00 / 0.00 / 0.00` (`n=9`) | `32/40` (`8`) | `1.82 / 3.77 / 1.00` | `0.0% / 0.0%` | `250.0 / 250.0` (`250.0/250.0`) | `0.0%` (`0.00`) | `0.0%` (`0.00`) | `0.0%` |
| `water_hazard` | `2.00 / 0.00 / 0.00` | `0.00 / 0.00 / 0.00` (`n=1`) | `37/40` (`32`) | `2.00 / 3.95 / 0.97` | `0.0% / 0.0%` | `244.4 / 244.4` (`250.0/250.0`) | `20.0%` (`0.20`) | `0.0%` (`0.00`) | `0.0%` |
| **`battle_park`** | `1.98 / 0.00 / 0.00` | **`0.90 / 0.00 / 0.00`** (`n=39`) | **`39/40` (`34`)** | `2.00 / 3.83 / 1.00` | **`72.5% / 42.5%`** | **`18.1 / 18.2`** (`12.3/12.3`) | **`35.0%`** (`0.35`) | **`92.5%`** (`4.85`) | **`0.0%`** |

### 2.3 Full 4-Map `DfaReferenceBot` Telemetry — vs. `r13_s1_gen` (`D_map=0`)

| Map | Full Peak Farms (`2-0+ / 3-0+ / 4-0+`) | **R20+ Peak Farms (`n`)** | Rebuilt `2-0+` (`2×`) | `Jugg / Trip / SMFC` | `ODS%` / `GZ%` | **Min / End Eco** | **Sent MOAB%** (avg) | **Sent BFB%** | **Sent ZOMG%** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `offside` | `2.00 / 0.00 / 0.00` | — (`n=0`) | `0/40` (`0`) | `1.40 / 2.95 / 1.00` | `0.0% / 0.0%` | `238.5 / 238.8` | `35.0%` (`0.42`) | `0.0%` | `0.0%` |
| `concrete_alley` | `2.00 / 0.00 / 0.00` | `0.00 / 0.00 / 0.00` (`n=1`) | `39/40` (`25`) | `1.98 / 3.88 / 0.97` | `0.0% / 0.0%` | `247.0 / 272.2` | `12.5%` (`0.12`) | `0.0%` | `0.0%` |
| `water_hazard` | `2.08 / 0.00 / 0.00` | — (`n=0`) | `38/40` (`33`) | `2.00 / 3.98 / 1.00` | `0.0% / 0.0%` | `243.9 / 262.3` | `25.0%` (`0.25`) | `0.0%` | `0.0%` |
| **`battle_park`** | `2.02 / 0.00 / 0.00` | `0.00 / 0.00 / 0.00` (`n=1`) | **`37/40` (`36`)** | `2.00 / 3.98 / 1.00` | `2.5% / 0.0%` | `245.2 / 280.1` | `20.0%` (`0.20`) | `0.0%` | `0.0%` |

### 2.4 Root-Cause Verification of the Two Remaining Stage-0A Loopholes (`bots.rs`)

1. **Why `DfaReferenceBot` still hits `0.0` Eco on `battle_park` (`37/40 = 92.5%`, `first_eco_zero_round` = R25–R29):**
   - In `crates/btdb-sim/src/bots.rs` Priority 5 (`rnd >= 22`), Stage 0A added `if farms.len() < 2 && p.eco + eco_delta < 150.0 { return None; }` inside `can_send_moab_safe` — which eliminated `fc_moab` eco-suicide completely (`0` sends!).
   - However, `can_send(bs.fc_bfb, 2500.0)` has **no eco floor check** (`FastCooldownBfb` carries `eco_delta = -140.0` and `cooldown_s = 1.0`). Starting R23–R27 (`first_bfb_round`: `{R23:3, R24:13, R25:12, R26:6, R27:3}`), `DfaReferenceBot` fires `3–8` `fc_bfb`s with `0–1` `2-0` farms, crashing its eco from `250 → 110 → 0.0` by R25–R29 (`first_eco_zero_round`: `{R25:14, R26:11, R27:2, R28:6, R29:4}`).
   - Once its `2-0` farms are liquidated for R26–R32 SMFC/GZ defense (`end_f20p = 0.13`), `DfaReferenceBot` has **literally `$0` passive income** (`0` farms + `0.0` eco), surviving solely on pop cash against escalating R30–R35 AI Ceramic/BFB waves while `r14_s1_gen` banks **`+$1,093` every 6s**.
2. **Why `Peak 3-0+ / 4-0+ Farms = 0.00` and `Sent ZOMG% = 0.0%` across all 320 games:**
   - At `rnd >= self.close_round` (`20`), `ready_to_close = true` blocks `4d` (`2-0 → 3-0`) and `4e` (`3-0 → 4-0`). In Priority 5, `fc_bfb_ready` is true every `1.0s`, setting `holding_for_heavy_send = true` and disabling the fallback `2-0 → 3-0` upgrades too. Every `$2,500` goes immediately into `fc_bfb`.
   - Across all `36` R26+ `battle_park` games:
     - **`19/36`** never built GZ and **never once reached `$7,500` cash** (`max_cash_no_gz <= $5,626`), so `zomg_economical` (`cash + farm_sell >= $7,500 || n_brf >= 1 || n_rep >= 2`) stayed permanently `false`.
     - **`17/36`** reached `max_cash_no_gz >= $7,500` (`$9,067–$23,646`), and **`17/17` (`100%`)** of those were GZ buy/sell micro spikes — where Priority 3 (`n_gz_aces < target_gz`, with `target_gz = 2` on R24–R26 and `3` on R27+) runs **before** Priority 5, immediately consuming all cash on the Ace→ODS→GZ rebuy chain and returning before `ZOMG` is ever evaluated.

---

## 3. Exact Forensic Death Causes & Rounds (Both Neural Losses & `DfaReferenceBot` Losses)

All death causes below were extracted via exact tick-by-tick (`frame_skip=1`) pre-death snapshot replay (`tick k-1`).

### 3.1 `r14_s1_gen` Losses (`8 / 160` Total Across 4 Maps)

| Map | `r14_s1_gen` Losses | Death Rounds | Exact Killing Threats | `r14_s1_gen` Board State at Death | Root Cause Diagnosis |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **`offside`** | **0 / 40** | — | None (`40-0-0`) | — | Clean R13–R15 Grouped Zebra/Rainbow & Lead kills overwhelm `DfaRef`. |
| **`concrete_alley`** | **1 / 40** | `R20` (`1`) | **1× AI Rainbow** (child: Blue) | `Jugg=1`, `Trip=8`, `SMFC=0`, `Ace=0`, `TB=2`, `$188`, `eco=651` | Isolated R20 AI leak with `2` unused Tower Boosts (`0` SMFC). |
| **`water_hazard`** | **6 / 40** | **`R18` (`6/6`)** | **6× `[BB] Sent MOAB`** (`100%`; children: `2` Pink, `1` Ceram, `1` Rainbow, `1` Black, `1` White) | `Jugg=1`, `Trip=5–8`, `SMFC=0`, `Ace=0`, `TB=1–2` (`avg 1.50`), `$10–$126`, `eco=527–603` | Only real map where `DfaRef` reliably punishes `r14_s1_gen`: R18 Bloon-Boosted MOAB catches `0-SMFC / 0-Ace` board on short-medium track. |
| **`battle_park`** *(Held-out)* | **1 / 40**\* | `R20` (`1`) | **1× AI Lead** | `Jugg=0` (**`ZERO_LEAD_POP`**), `Trip=10`, `SMFC=0`, `TB=0`, `$32`, `eco=657` | Single rare R20 Jugg-sell leak (`Draw #1` had `1/40` loss at `R21` to `AI Lead` with `Jugg=1, Trip=11, SMFC=0`). **Zero losses to `DfaRef`'s `194` total BFBs (`4.85/g`) across 40 games!** |

*\*Across both 40-game `battle_park` draws (`80` games total, `~355` sent BFBs), `r14_s1_gen` suffered **`0` losses to `DfaReferenceBot` BFBs** — both losses (`1` R20, `1` R21) were pre-BFB AI Lead leaks before `r14_s1_gen` built its SMFC chain.*

### 3.2 `DfaReferenceBot` Losses vs. `r14_s1_gen` (`152 / 160` Total Across 4 Maps)

| Map | `DfaRef` Losses | Death Rounds | Primary Killing Threats (Original Bloon Layer) | `DfaRef` State at Death | Root Cause Diagnosis |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **`offside`** | **40 / 40** | `R13` (`7`), **`R14` (`27`)**, `R15–R18` (`6`) | **36× Sent (`90.0%`)** (`15` Zebra, `10` `[BB]`/Reg Rainbow, `11` Lead), **4× AI (`10.0%`)** | `cash=$204`, `eco=249.3`, `f20p=0.05`, `TB=1.07` | Short track lets `r14_s1_gen`'s R13–R14 rushes overwhelm `DfaRef` before Jugg #2 finishes. |
| **`concrete_alley`** | **39 / 40** | `R13–R14` (`8`), **`R19` (`23`)**, **`R20` (`8`)** | **25× AI (`64.1%`)** (`11` White/Camo White, `3` Zebra, `2` Lead, etc.), **14× Sent (`35.9%`)** (`6` `[BB]` Rainbow, `5` Zebra, `3` Lead) | `cash=$676`, `eco=250.0`, `f20p=0.00`, `TB=0.38` | `r14_s1_gen` forces SMFC liquidation on R13–R18, then overwhelms `DfaRef`'s R19–R20 sustain under continuous Lead/Rainbow + AI pressure. |
| **`water_hazard`** | **34 / 40** | `R13–R17` (`7`), `R18` (`4`), **`R19` (`22`)**, `R20` (`1`) | **20× AI (`58.8%`)** (`12` White/Camo White, `2` Zebra, etc.), **14× Sent (`41.2%`)** (`12` Lead, `2` `[BB]` Rainbow) | `cash=$829`, `eco=248.6`, `f20p=0.29`, `TB=0.15` | Same R19 break pattern whenever `DfaRef` doesn't close with an R18 `[BB]` MOAB (`6/40` wins). |
| **`battle_park`** *(Held-out)* | **39 / 40** | `R14` (`1`), `R25` (`2`), `R30–R31` (`4`), **`R32` (`25`)**, `R33` (`1`), **`R35` (`6`)** | **35× AI (`89.7%`)** (`26` **AI Ceramic**, `2` AI MOAB, `1` AI BFB, `4` AI Regrow Zebra/Rainbow, `2` other), **4× Sent (`10.3%`)** (`1` Sent BFB, `1` Sent Zebra, `2` other) | `cash=$3,061` (`$76–$5,626`), **`eco=12.2` (`0.0` in `36/39`!)**, `f20p=0.13`, `GZ=0.0`, `ODS=0.74`, `TB=0.0` | **Economic starvation after `fc_bfb` eco-suicide:** `DfaRef` builds GZ in `42.5%` of games (unfrozen!) and survives to R32–R35, but with `0.0` eco and `0` farms it cannot sustain GZ micro + SMFC against R32–R35 AI Ceramics/BFBs. |

### 3.3 `r13_s1_gen` Losses (`110 / 160` Total Across 4 Maps — Unchanged Stage-0D Regime)

| Map | `r13_s1_gen` Losses | Death Rounds | Primary Killing Threats | `r13_s1_gen` Board State at Death | Root Cause Diagnosis |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **`offside`** | **5 / 40** | `R18` (`1`), `R19` (`4`) | **5× `[BB] Sent MOAB`** (`100%`) | `ZERO_LEAD=1/5`, `SMFC=0`, `TB=1.80` | Standard R18–R19 MOAB punish on `0-SMFC` board. |
| **`concrete_alley`** | **37 / 40** | `R18` (`5`), **`R19` (`31`)**, `R20` (`1`) | **23× AI (`62.2%`)**, **14× Sent (`37.8%`)** (`4` `[BB]` MOAB, `4` `[BB]` Camo Lead, `4` `[BB]` Lead) | **`ZERO_LEAD=37/37` (`100%`)**, `ZERO_CAMO=13/37`, `SMFC=0` | Exact Stage-0D R18–R19 Jugg self-liquidation collapse. |
| **`water_hazard`** | **28 / 40** | `R16` (`1`), **`R18` (`16`)**, **`R19` (`11`)** | **15× Sent (`53.6%`)** (`9` `[BB]` MOAB, `6` `[BB]` Lead/Camo Lead), **13× AI (`46.4%`)** | **`ZERO_LEAD=25/28` (`89.3%`)**, `ZERO_CAMO=5/28`, `SMFC=0` | Same R18–R19 Jugg self-liquidation + `[BB]` MOAB punish. |
| **`battle_park`** *(Held-out)* | **40 / 40** | `R16` (`1`), `R18` (`6`), **`R19` (`32`)**, `R20` (`1`) | **22× AI (`55.0%`)** (Rainbows/Whites), **18× Sent (`45.0%`)** (`6` `[BB]` MOAB, `7` `[BB]` Lead/Camo Lead) | **`ZERO_LEAD=39/40` (`97.5%`)**, `ZERO_CAMO=14/40`, `SMFC=0`, `TB=1.82` | Complete R18–R19 Jugg self-liquidation (`0-0-40`, `DfaRef` never loses once). |

---

## 4. Crisp Conclusion & Actionable Recommendations for R16 Review Cycle

1. **Keep R15 Stage 0A (`dffbbb4`) Shipped — It Cleanly Fixed 4 of 5 Mechanical Bugs With Zero Vetting Regression:**
   - Zombie `0-0` farm deadlock (`0.0s` R20+ max streak), calm R16–R22 `2-0` Plantation rebuild (`97.5%` rebuilt, `74.4%` carried into R20+), R22+ `fc_moab` eco-suicide (`0/320` games), R26+ GZ freeze (`0% >= 30s`, GZ built in `42.5%`, R26+ `$4k+` never-GZ AI deaths down from `88.2%` to `11.1%`), and BFB launch rate (`20% → 92.5%`, `4.85/g`) are all empirically verified working.
   - Both `r14_s1_gen` (`100.0%`) and `r13_s1_gen` (`87.5%`) comfortably clear the `>= 75%` `offside` vetting gate, and `r13_s1_gen` remains pinned at `0.0%` on `battle_park` and `7.5%` on `concrete_alley`.

2. **Why R15 Stage 0A Still Cannot Punish 0-Farm Pure-Eco `r14_s1_gen` on `battle_park` (and Two Exact R16 Fixes — Zero `sim_hash` Impact):**
   - Today, `r14_s1_gen` beats Stage-0A `DfaReferenceBot` **`97.50%` (`78-0-2` across two 40g draws)** on `battle_park` with **`0` upgraded farms** (`Max 2-0+ = 0.025`, `1,093` eco, `4.90` SMFCs) because `DfaReferenceBot` suicides to `0.0` eco firing single spaced `fc_bfb`s, never upgrades `2-0 → 3-0 → 4-0` farms (`0.00`), and never launches a single ZOMG (`0.0%`).
   - **R16 Fix #1 — Plug the `fc_bfb` Eco-Suicide Loophole & Unlock `3-0`/`4-0` Scaling:**
     - Apply an eco/farm floor to `fc_bfb` / `bfb` (e.g., disallow `fc_bfb` when `n_rep + n_brf == 0 && p.eco < 250.0`, or require `n_brf >= 1 || n_rep >= 2 || (farms.len() >= 2 && p.eco >= 200.0)`) so `DfaReferenceBot` stops draining its own eco to `0.0` on R25.
     - Allow `4d` (`2-0 → 3-0` Republic) and `4e` (`3-0 → 4-0` BRF) to upgrade on calm R18–R24 windows **ahead** of single `fc_bfb` dribbles (`ready_to_close` currently blocks `4d`/`4e` at `rnd >= 20`, and `fc_bfb`'s `1.0s` cooldown permanently sets `holding_for_heavy_send = true` on R22+). Genuine `3-0`/`4-0` farming is mandatory to out-scale a `1,100`-eco neural policy past R25.
   - **R16 Fix #2 — Unblock Real R24+ ZOMG & Multi-BFB Punishes (`Sent ZOMG%`: `0% → 50%+`):**
     - When `n_gz_aces >= 1` (or `n_brf == 0`), cap Priority 3's proactive `target_gz` at `1` instead of `2–3` so Priority 3 does not intercept every `$14k+` cash wave before Priority 5 (`ZOMG`) runs. Once `DfaReferenceBot` reaches `1–2` `4-2` BRFs + `1` ready GZ, holding for a real `$9k`/`$10k` **ZOMG** (backed by `fc_bfb`s + Bloon Boost) will force `r14_s1_gen`'s `0-farm / 0-GZ` pure-eco board to either learn real Banana Farming + GZ/ODS transition or die on R24–R28!
