# Offside-Farm Stage-3.0A `DfaReferenceBot` Empirical Verification (`db7976d`)

**Date:** 2026-12-28  
**Verified Commit & Wheel:** `db7976d` (`Offside-Farm Stage 3.0: DfaRef R18-R20/2nd-wave fix, class-weighted DAgger v3, nonwait KL-anchor, R18-R28 BRF+ZOMG archive`; freshly installed `.venv` `btdb_env` wheel verified)  
**Comparison Baseline:** `dd8cd7e` ([offside_stage2_bots_verification.md](file:///C:/Users/Chris/.t3/projects/btdneryx/docs/offside_stage2_bots_verification.md) & [offside_farm_stage2_report.md](file:///C:/Users/Chris/.t3/projects/btdneryx/docs/offside_farm_stage2_report.md))  
**Provenance:** `SIM_PHYSICS_VERSION = "btdb-sim-v2026.5-parity"`, `V5_MASK_VERSION = "v5-mask-2026.5-tgt1.5s-ace2s-24sends"`, Offside `sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` *(100% invariant vs. `dd8cd7e`)*  
**Eval Protocol:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES="-1"`, `torch.cuda.is_available() == False`, `RAYON_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `torch.set_num_threads(2)`, `float32`), `--sim2real`, stochastic sampling (`greedy=False`), `frame_skip=6`, `max_ticks=20000`, `40g` per matchup (`200` total games across 5 matchups on `data/maps/offside.toml`), exact paired seed `228614` matching Stage-2 & Stage-0A.  
**Seat / Mirroring Note (`seat_skew_pp`):** `btdb_env.VecOffsideEnv` binds native Rust bots (`mode=26` `DfaReferenceBot`) exclusively to seat `P1` while the neural RL policy plays seat `P0`. Accordingly, all 5 matchups report `seat_skew_pp = N/A (P0-only Rust bot API)`. Every macro step (`R1..end`) and every `Wait4`/`Wait12` sleep step (`dt > 1`) was inspected losslessly at `0.30s` resolution (terminal steps at `frame_skip=1`) to guarantee zero blind spots for blimp sends, SMFC resell events, and the sub-BRF Path-2 BananaFarm invariant.  
**Artifacts Saved:** [`logs/offside_stage3_verify/`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_stage3_verify/) ([run_stage3_verify.py](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_stage3_verify/run_stage3_verify.py), [inspect_forensics.py](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_stage3_verify/inspect_forensics.py), [check_details.py](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_stage3_verify/check_details.py), [summary_stage3.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_stage3_verify/summary_stage3.json), and all 5 per-matchup JSONs).

---

## Executive Verdict Scorecard (`db7976d` vs. `dd8cd7e`, `data/maps/offside.toml`)

| Verification Check (`mode=26` `DfaReferenceBot`, `40g` each) | Before (`dd8cd7e`) | **After (`db7976d`, `40g`)** | Delta | Verdict |
| :--- | :---: | :---: | :---: | :---: |
| **1. `farm_s1_macro/ckpt_u1200.pt`** *(R19–R20 AI/Lead)* | RL `97.75%` (`391-0-9`, `400g`), Bot `2.25%`, `AvgR = 19.88`, `R22+ = 2.5%`, `12/12` R19–R20 AI leaks w/ `ODS=0` & unspent TB | **RL `35-0-5` (`87.50%` `[73.89, 94.54]`)**, **Bot `5-0-35` (`12.50%` `[5.46, 26.11]`)**, **`AvgR = 22.43`** (`MaxR = 31`), **`R22+ = 57.5%`**, **`ODS = 100.0%`**, R19–R20 AI deaths `11/40` (`8` w/ `TB_left >= 1`, all on 40s TB CD after spending R18–R19 TB!) | **`+10.25 pp` Bot WR (`5.5×`)**, **`+2.55` AvgR**, **`+55.0 pp` `R22+` (`23×`!)** | **STRONG PASS** *(note: R18 ODS-sell leaves residual R19–R20 gap)* |
| **2. `farm_s2_combat/ckpt_u1000.pt`** *(R19–R20 AI/Lead)* | RL `92.00%` (`368-0-32`, `400g`), Bot `8.00%`, `AvgR = 20.79`, `R22+ = 20.75%`, `7/8` R19–R20 AI leaks | **RL `34-0-6` (`85.00%` `[70.93, 92.94]`)**, **Bot `6-0-34` (`15.00%` `[7.06, 29.07]`)**, **`AvgR = 22.85`** (`MaxR = 32`), **`R22+ = 50.0%`**, **`ODS = 100.0%`**, `Peak 3-0+ = 0.325` (`0.419` R20+), R19–R20 AI deaths `10/40` (`10` w/ `TB_left >= 1`, all on/near 40s TB CD after spending R18–R19 TB!) | **`+7.00 pp` Bot WR (`1.9×`)**, **`+2.06` AvgR**, **`+29.25 pp` `R22+` (`2.4×`)** | **STRONG PASS** *(same R18 ODS-sell residual)* |
| **3. `exp_farm2_cross/latest.pt`** *(R14–R16 2nd-Wave)* | RL `9-0-1` (`90.00%`), Bot `10.00%` via R14–R16 2nd-wave Rainbow bomb during SMFC cooldown | **Bot `30-0-10` (`75.00%` `[59.81, 85.81]`)**, **RL `10-0-30` (`25.00%` `[14.19, 40.19]`)**, **`AvgR = 16.65`** (`MaxR = 19`, `R18+ = 32.5%`), **`0/40` R13 deaths**, `CD SMFC Sell-Back = 62.5%`, **`R14–R17 1-3 ODS = 97.5%`**, **`Trips R14–R17 >= 3: 100%` (`>= 4: 97.5%`)** | **`+65.00 pp` Bot WR FLIP!** (`10% -> 75%`) | **MASSIVE PASS (Exploit Flipped)** |
| **4a. Regression: `v3_s1_u300`** *(H6 / Anti-TB-Bait)* | Bot `29-0-11` (`72.50%`), `TB@R13.0 = 2.40` (`100% >= 2`), `AvgR = 15.33`, `ODS = 35.0%` | **Bot `30-0-10` (`75.00%` `[59.81, 85.81]`)**, **`TB@R13.0 = 2.40` (`100% >= 2`, `{2:24, 3:16}`)**, **`AvgR = 15.45`**, **`ODS = 55.0%`** (`+20 pp`), `Farms@R14 = 1.033` (`+0.27`), **`0/40` R14–R16 deaths** | **`+2.50 pp` Bot WR**, `±0.00` TB@R13.0, **`+20.0 pp` ODS** | **STRONG PASS (Zero Regression)** |
| **4b. Regression: `track1_u500`** *(R9–R10 `SpacedWhites`)* | RL `38-0-2` (`95.00%`), Bot `5.00%`, **`0/40` R9–R10 White deaths**, `AvgR = 20.08`, `R22+ = 10.0%` | **`0/40` R9–R10 `SpacedWhites` deaths**, **`0/40` `TB=3` bleeds**, **Bot `9-0-31` (`22.50%` `[12.32, 37.50]`)**, **`AvgR = 22.98`** (`MaxR = 33`), **`R22+ = 57.5%`**, **`0/25` unspent-TB AI deaths**, **`1` `4-2` BRF** | **`+17.50 pp` Bot WR (`4.5×`)**, **`+2.90` AvgR**, **`+47.5 pp` `R22+`** | **STRONG PASS (Zero Regression + Huge Bonus Lift)** |
| **Global Invariant (`200` Games)** *(Sub-BRF Path-2 Farm)* | Untested at scale | **`0` sub-BRF (`tier1 < 4`) Path-2 farm upgrades across all `200` games (`0` events / `0` games)** *(positive control: `1` valid `4-2` BRF P2 detected in Check 4b)* | Exact `0 / 200` | **100% PASS** |

### Executive Bottom Line

1. **All 5 Checks Passed — Stage-3.0A `DfaReferenceBot` (`db7976d`) Is Dramatically Stronger Across Mid-Game AND Late-Game Offside Play:**
   - **Check 3 (`exp_farm2_cross`) Completely Flipped (`10.0% -> 75.0%` Bot WR, `+65.0 pp`!):** Calm cooldown SMFC sell-back (`62.5%` of games) immediately funded **`1-3` ODS (`97.5%` overall, `30/30 = 100%` of Bot wins)** + **`4` Trips (`97.5%` overall, `30/30 = 100%` of Bot wins)**, turning a `90%` R14–R16 Rainbow-bomb loss into a decisive `30-0-10` (`75.0%`) Bot victory (`AvgR = 16.65`, `0/40` R13 deaths).
   - **Checks 1 & 2 (`farm_s1_macro` & `farm_s2_combat`) Vaulted Deep Into R22–R32 Macro:** Both matchups hit **`100.0%` `1-3` ODS** (`100.0%` present at R18.0), active R18–R20 TB usage (`1.45/g` and `1.68/g`), and R18–R20 SMFC resell-refresh (`92.5%` and `90.0%`). **`R22+` surged `2.5% -> 57.5%` (`23×`!)** vs. `farm_s1_macro` and **`20.75% -> 50.0%` (`2.4×`)** vs. `farm_s2_combat`, lifting `AvgR` by **`+2.55` / `+2.06` rounds** and raising Bot WR **`5.5×` (`2.25% -> 12.50%`)** and **`1.9×` (`8.00% -> 15.00%`)**!
   - **Checks 4a & 4b Confirmed Zero Regressions — and Bonus Gains on Both:** `v3_s1_u300` rose to `75.0%` Bot WR (`+2.5 pp`) with exact `TB@R13.0 = 2.40` (`100% >= 2`) and `+20 pp` ODS; `track1_u500` held `0/40` R9–R10 `SpacedWhites` deaths while jumping **`5.0% -> 22.5%` Bot WR (`4.5×`)**, **`20.08 -> 22.98` `AvgR`**, and **`10.0% -> 57.5%` `R22+`** (even building a `4-2` BRF in unlocked play!).
   - **Global Farm Invariant Confirmed `0 / 200`:** Zero sub-BRF (`tier1 < 4`) Path-2 BananaFarm upgrades occurred on any tick across all `200` games.
2. **Important Forensic Nuance on Remaining R19–R20 AI Deaths (Checks 1 & 2):**
   - Although `11/40` (`farm_s1_macro`) and `10/40` (`farm_s2_combat`) games still ended in R19–R20 AI leaks with `end_ods = 0` and `TB_left = 1–2`, lossless traces prove **these are NOT passive `ODS=0` / unused-TB failures like `dd8cd7e`:**
     1. **`100%` (`21/21`) built `1-3` ODS by R16 and spent `1–2` TBs on R18–R19** (and `20/21` fired `1–3` R18–R20 SMFC resell-refreshes!).
     2. **Every traced "unspent TB" R19–R20 AI death died while TB was on its `40.0s` cooldown** (`21.2s–37.2s` after popping TB on R18/R19, or `0.08s–0.69s` after cooldown expired mid-SMFC activation!).
     3. **True residual cause:** Against R18 MOABs, `DfaRef` sold its `1-3` ODS (plus 1 Farm) to fund SMFC, entering R19 with `ODS = 0` and only `2–3` Trips + cooldown SMFC, leaving a `1–2s` Lead/Zebra leak window during R19–R20 SMFC resell-refresh while TB was on 40s cooldown.

---

## Checks 1 & 2: R18–R20 AI/Lead Hardening (`farm_s1_macro/ckpt_u1200.pt` & `farm_s2_combat/ckpt_u1000.pt`)

*Matchups: `seat=P0` RL vs. `seat=P1` `DfaReferenceBot` (`mode=26`) on `data/maps/offside.toml`, `40g` each, seed `228614`; `seat_skew_pp = N/A (P0-only Rust bot API)`. Before (`dd8cd7e`) baselines from `logs/offside_farm_s2/farm_s1_macro_u1200_full.json` (`400g`), `logs/offside_farm_s2/farm_s2_combat_u1000_full.json` (`400g`), and the Stage-2 R19–R20 forensic probe.*

| Metric (`offside`, `mode=26`) | Before `farm_s1_macro` (`dd8cd7e`, `400g`) | **After `farm_s1_macro` (`db7976d`, `40g`)** | Before `farm_s2_combat` (`dd8cd7e`, `400g`) | **After `farm_s2_combat` (`db7976d`, `40g`)** |
| :--- | :---: | :---: | :---: | :---: |
| **RL W-D-L** (`(W+0.5D)/N` [95% Wilson CI]) | `391-0-9` (`97.75%` `[95.78, 98.81]`) | **`35-0-5` (`87.50%` `[73.89, 94.54]`)** | `368-0-32` (`92.00%` `[88.92, 94.28]`) | **`34-0-6` (`85.00%` `[70.93, 92.94]`)** |
| **Bot W-D-L** (`Bot WR%` [95% Wilson CI]) | `9-0-391` (`2.25%` `[1.19, 4.22]`) | **`5-0-35` (`12.50%` `[5.46, 26.11]`)** | `32-0-368` (`8.00%` `[5.72, 11.08]`) | **`6-0-34` (`15.00%` `[7.06, 29.07]`)** |
| **Δ Bot WR** (`seat_skew_pp`) | — | **`+10.25 pp` (`5.5×`)** \| `N/A` | — | **`+7.00 pp` (`1.9×`)** \| `N/A` |
| **`AvgR`** (`Median` / `MaxR`) | `19.88` | **`22.43`** (`22.0` / `31`) **`+2.55R`** | `20.79` | **`22.85`** (`22.0` / `32`) **`+2.06R`** |
| **`R18+% / R20+% / R22+% / R25+% / R26+%`** | `100% / 62.5% /` **`2.5%`** `/ 1.0% / —` | `100% / 87.5% /` **`57.5%`** `/ 25.0% / 12.5%` | `99.8% / 67.8% /` **`20.8%`** `/ 9.3% / —` | `100% / 77.5% /` **`50.0%`** `/ 32.5% / 15.0%` |
| **Bot `ODS built%`** (`1-3 ODS%` / `R18+ ODS%`) | `0%` on `12/12` probe deaths | **`100.0%`** (`100.0%` / `100.0%`) | Low on R19–R20 leaks | **`100.0%`** (`100.0%` / `100.0%`) |
| **R19–R20 AI-Leak Bot Deaths** (`cnt / 40`) | `12/12` (`100%` of probe) | **`11/40` (`27.5%`)** *(4 at R19, 7 at R20)* | `7/8` (`87.5%` of probe) | **`10/40` (`25.0%`)** *(7 at R19, 3 at R20)* |
| **R19–R20 AI Deaths w/ `end_ods=0` & `TB_left >= 1`** | `12/12` *(TB never popped)* | **`8/40`** *(`100%` popped R18–R19 TB; died on 40s TB CD!)* | `7/8` *(passive leaks)* | **`9/40` (`10` w/ `TB_left >= 1`)** *(`100%` popped R18–R19 TB; died on 40s TB CD!)* |
| **All-Round AI Deaths w/ `TB_left >= 1`** | — | **`10/32`** (`31.3%`) | — | **`13/33`** (`39.4%`) |
| **R18–R20 Active Defense (`TB used/g` / `SMFC Resell%`)** | — | **`1.45/g` / `92.5%`** | — | **`1.68/g` / `90.0%`** |
| **Bot Peak `2-0+` / `3-0+` / `4-2` BRF (Full)** | — | **`2.000 / 0.125 / 0.000`** (`>=1 Rep: 7.5%`, `>=2: 5.0%`) | — | **`2.375 / 0.325 / 0.000`** (`>=1 Rep: 17.5%`, `>=2: 12.5%`) |
| **Bot Peak `2-0+` / `3-0+` / `4-2` BRF (R20+)** | — | `n=35`: **`1.571 / 0.143 / 0.000`** | — | `n=31`: **`1.935 / 0.419 / 0.000`** |
| **Bot `GZ%` / `Sent MOAB%` / `BFB%` / `ZOMG%`** | — | **`45.0%` / `22.5%` / `10.0%` / `0.0%`** | — | **`57.5%` / `20.0%` / `17.5%` / `2.5%`** |
| **Bot `TB@R13.0`** (`>=2%`) / **`Farms@R14.0`** | — | `2.425` (`92.5%`) / `2.000` (`100%`) | — | `2.925` (`100.0%`) / `2.650` (`100%`) |

**Forensic Breakdown (Checks 1 & 2):**
- **Massive Late-Game Progression:** `farm_s1_macro` games shifted from dying almost exclusively at R19–R20 (`R22+ = 2.5%`) to a full R19–R31 late-game distribution (`R19:4, R20:7, R21:2, R22:5, R23:4, R24:3, R25:5, R26:3, R29:1, R31:1`, `GZ = 45.0%`, `R26+ GZ = 60.0%`, `EcoSuic = 5.0%`, `ZeroEco = 0.0%`). `farm_s2_combat` shifted similarly (`R19–R32`, `R25+ = 32.5%`, `GZ = 57.5%`, `R26+ GZ = 83.3%`), with `DfaRef` scoring a **R28 `[BB] Sent:Zomg` kill** (`Bot Peak 3-0+ = 0.419/g` on R20+!).
- **Why R19–R20 AI Deaths Still Show `end_ods = 0` & `TB_left = 1–2`:** In `data/towers.toml`, `tower_boost_cooldown_s = 40.0`. Every traced R19–R20 AI death popped TB on R18 (and again on R19 if alive) and sold `1-3` ODS to fund R18 SMFC:
  - `farm_s1_macro` `G1`: TB at `R18 t=335.4s`, R19 SMFC resell-refresh at `t=361.2s`, died `0.84s` later at `t=362.04s` (`26.6s` after TB — **still on 40s CD**). `G2`: TB at `t=343.5s`, died at `t=367.33s` (`23.8s` — **on 40s CD**). `G7`: TBs at `t=322.8s` & `t=363.6s`, died at `t=386.18s` (`22.6s` — **on 40s CD**).
  - `farm_s2_combat` `G0`: TB at `t=324.6s`, died at `t=361.83s` (`37.2s` — **on 40s CD**). `G4`: TBs at `t=325.2s` & `t=366.9s`, died at `t=388.08s` (`21.2s` — **on 40s CD**). `G1`/`G3`: TB came off 40s CD only `0.08s–0.69s` before death, right after SMFC resell-refresh had already triggered (`t=361.5s` / `t=364.5s`).
  - **Takeaway:** Stage-3.0A's R18–R20 TB and SMFC resell triggers are firing aggressively (`100%` of R19–R20 losses used `>= 1` TB in R18–R20 and `90–92.5%` fired SMFC resell!). The only remaining R19–R20 AI vulnerability is selling the `1-3` ODS on R18 to fund SMFC when `2× 2-0` Plantations are still on board (`f=2` at death in `7/11` `farm_s1` and `7/10` `farm_s2` R19–R20 losses) — selling a 2nd Farm instead of the `1-3` ODS on R18 (or re-buying `1-3` ODS before rebuilding the 3rd Trip at R19) would close most of the remaining `10–11` R19–R20 AI leaks.

---

## Check 3: `exp_farm2_cross/latest.pt` R14–R16 2nd-Wave Verification (`40g`, Offside)

*Matchup: `seat=P0` (`checkpoints_offside_farm_s2/exp_farm2_cross/latest.pt`) vs. `seat=P1` (`DfaReferenceBot`, `mode=26`) on `data/maps/offside.toml`, seed `228614`; `seat_skew_pp = N/A (P0-only Rust bot API)`.*

| Metric (`offside` vs. `exp_farm2_cross`) | Before (`dd8cd7e`, `10g` probe) | **After (`db7976d`, `40g`)** | Delta / Verdict |
| :--- | :---: | :---: | :--- |
| **RL W-D-L** (`(W+0.5D)/N` [95% Wilson CI]) | `9-0-1` (`90.00%` `[59.58, 98.21]`) | **`10-0-30` (`25.00%` `[14.19, 40.19]`)** | **`-65.00 pp` RL WR** |
| **Bot W-D-L** (`Bot WR%` [95% Wilson CI]) | `1-0-9` (`10.00%` `[1.79, 40.42]`) | **`30-0-10` (`75.00%` `[59.81, 85.81]`)** | **`+65.00 pp` Bot WR — COMPLETELY FLIPPED!** |
| `seat_skew_pp` | N/A (P0-only Rust bot API) | **N/A (P0-only Rust bot API)** | — |
| **`AvgR`** (`Median` / `MaxR`) | R14–R16 loss cluster | **`16.65`** (`16.5` / `19`) | `R14+=100%`, `R16+=82.5%`, `R18+=32.5%` |
| **Bot Deaths by Round (`R13` / `R14–R16` / `R17+`)** | Majority R14–R16 2nd-wave Rainbow | **`0/40` / `9/40` (`22.5%`) / `1/40`** | `0` R13 deaths; R14–R16 losses cut to `9/40` (`R14:2, R16:7`) |
| **Cooldown SMFC Sell-Back in R14–R17 (`cd_smfc_sold`)** | — | **`62.5%` (`25/40`)** (`18/30` Bot wins) | Proactively liquidates idle CD SMFC (`~$7.5k–$8.3k`) |
| **Same-Step Atomic SMFC Resell / `>=2` SMFCs in R13–R17** | — | `0.0%` same-step / **`25.0%` (`10/40`) built 2nd SMFC** | Calm CD sell-back fires *before* 2nd wave, so 2nd SMFC is a fresh buy! |
| **Immediate `1-3` ODS Rebuild (`R14–R17` / After SMFC)** | — | **`97.5%` (`39/40`; `30/30` Bot wins!)** / **`52.5%` post-SMFC** | `100.0%` overall ODS built (`97.5%` `1-3` ODS) |
| **`3–4` Trips Rebuild in R14–R17 (`avg`, `>=3% / >=4%`)** | — | **`3.975`** (**`100.0% >= 3` / `97.5% >= 4`**, `30/30` Bot wins!) | Full `1-3 ODS + 4 Trips` wall online before/after R14–R16 waves |
| **Bot `TB@R13.0`** (`>=2%`) / **`Peak 2-0+` / `Sent MOAB%`** | — | `2.325` (`92.5%`) / `2.000` / `17.5%` | Bot wins cleanly on R14–R19 (`R14:2, R15:3, R16:6, R17:7, R18:8, R19:4`) |

**Forensic Mechanism Verified (`exp_farm2_cross`):**
- In `G2`, `G4`, and `G6`, after defending `exp_farm2_cross`'s opening R13–R15 rush with an SMFC, `DfaRef`'s Stage-3.0A **calm cooldown SMFC sell-back (`62.5%` of games)** immediately sold the idle cooldown SMFC (`t=241s–282s`, recovering `$7,485–$8,369`) to fund **`1-3` ODS (`97.5%` overall, `30/30 = 100%` of Bot wins)** + **`4` Trip Darts (`97.5%` overall, `30/30 = 100%` of Bot wins)**.
- Because the cooldown SMFC was proactively liquidated during the calm lull between waves, **same-step atomic cooldown SMFC swaps were `0/40`** — instead, `DfaRef` met the 2nd-wave Rainbow bomb with `1-3 ODS + 4 Trips + cash` (re-buying a fresh 2nd SMFC in `10/40` games when needed) and counter-killed `exp_farm2_cross` in **`30/40` (`75.0%`)** games via R14–R19 AI/Lead/Rainbow/MOAB pressure. The `9` remaining R14–R16 losses were all `[BB] Sent:Rainbow` (`8` boosted, `1` unboosted; `2` at R14, `7` at R16).

---

## Check 4: Regression Checks (`v3_s1_u300` & `track1_u500`, `40g` Each, Offside)

*Exact paired seed (`228614`, `seat=P0` RL vs. `seat=P1` `DfaReferenceBot` `mode=26`, `data/maps/offside.toml`; `seat_skew_pp = N/A (P0-only Rust bot API)`). Before (`dd8cd7e`) baselines verbatim from [offside_stage2_bots_verification.md](file:///C:/Users/Chris/.t3/projects/btdneryx/docs/offside_stage2_bots_verification.md) & `logs/offside_stage2_verify/summary_stage2.json`.*

| Metric (`offside`, `40g`, seed `228614`) | Before `v3_s1_u300` (`dd8cd7e`) | **After `v3_s1_u300` (`db7976d`)** | Before `track1_u500` (`dd8cd7e`) | **After `track1_u500` (`db7976d`)** |
| :--- | :---: | :---: | :---: | :---: |
| **RL W-D-L** (`(W+0.5D)/N` [95% CI]) | `11-0-29` (`27.50%` `[16.11, 42.83]`) | **`10-0-30` (`25.00%` `[14.19, 40.19]`)** | `38-0-2` (`95.00%` `[83.50, 98.62]`) | **`31-0-9` (`77.50%` `[62.50, 87.68]`)** |
| **Bot W-D-L** (`Bot WR%` [95% CI]) | `29-0-11` (`72.50%` `[57.17, 83.89]`) | **`30-0-10` (`75.00%` `[59.81, 85.81]`)** | `2-0-38` (`5.00%` `[1.38, 16.50]`) | **`9-0-31` (`22.50%` `[12.32, 37.50]`)** |
| **Δ Bot WR** (`seat_skew_pp`) | — | **`+2.50 pp`** \| `N/A` | — | **`+17.50 pp` (`4.5×`!)** \| `N/A` |
| **`AvgR`** (`MaxR`) \| `R18+% / R20+% / R22+%` | `15.33` (`19`) \| `32.5% / 0% / 0%` | **`15.45` (`19`)** \| `27.5% / 0% / 0%` | `20.08` (`25`) \| `100% / 60% / 10%` | **`22.98` (`33`)** \| `97.5% / 90.0% /` **`57.5%`** |
| **Bot R8–R10 / R9–R10 `SpacedWhites` Deaths** | `0/40` / `0/40` | **`0/40` / `0/40`** | `0/40` / `0/40` | **`0/40` / `0/40`** *(1 R12 `[BB] Sent:Lead` loss)* |
| **Bot `TB=3` Untouched Bleed Deaths** | `0/40` | **`0/40`** | `0/40` | **`0/40`** (`0/25` unspent-TB AI deaths!) |
| **Bot `TB@R13.0`** (`dist`, `>=2%`) | **`2.400`** (`{2:24, 3:16}`, `100%`) | **`2.400`** (`{2:24, 3:16}`, **`100.0%`**) | `2.525` (`{1:1, 2:17, 3:22}`, `97.5%`) | **`2.564`** (`{1:1, 2:15, 3:23}`, `97.4%`) |
| **Bot `ODS%`** (`1-3 ODS%` / `R11–R15 ODS%`) | `35.0%` (`—` / `35.0%`) | **`55.0%`** (`45.0%` / `42.5%`) **`+20.0 pp`** | `100.0%` (`—` / `100.0%`) | **`97.5%`** (`97.5%` / `97.5%`, `100%` of R13+) |
| **Bot `Farms@R14.0`** (`start / end`, `>=1%`) | `0.767 / 1.033` (`46.7%`) | **`1.033 / 1.033` (`60.0%`)** | `2.425 / 2.375` (`100%`) | `2.333 / 2.282` (`97.4%`) |
| **Bot Peak `2-0+` / `3-0+` / `4-2` BRF** | `1.825 / 0.000 / 0.000` | `1.700 / 0.000 / 0.000` | `2.300 / 0.175 / 0.000` | **`2.175 / 0.250 / 0.025`** (`1` `4-2` BRF @ R26!) |
| **Bot `GZ%` / `Sent BFB%`** | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `7.5%` / `—` | **`50.0%` / `15.0%`** (`2` `[BB] Sent:Bfb` kills!) |

**Regression Takeaway:** Zero regressions on either benchmark — both improved under `db7976d`! `v3_s1_u300` preserved exact `TB@R13.0 = 2.400` (`100% >= 2`) while raising Bot WR (`+2.50 pp`), `ODS%` (`+20.0 pp`), and `Farms@R14.0` (`+0.266`) with `0/40` R14–R16 deaths. `track1_u500` preserved `0/40` R9–R10 `SpacedWhites` deaths and `0/40` `TB=3` bleeds while delivering a massive late-game surge (**`+17.50 pp` Bot WR**, **`+2.90` `AvgR`**, **`+47.5 pp` `R22+`**, **`0/25` unspent-TB AI deaths**, `50.0%` GZ, and a clean R26 `4-2` BRF -> R27 Bot victory in `G37`!).

---

## Global Invariant Check: Zero Sub-BRF (`tier1 < 4`) Path-2 BananaFarm Upgrades (`200` Games)

Every snapshot across every step (`R1..end`) and every lossless `0.30s` sleep replay step was checked on seat `P1` (`DfaReferenceBot`) for any `BananaFarm` with `path1 < 4 and path2 > 0`:

| Matchup (`offside`, `mode=26`, `40g` each) | Games Checked | Sub-BRF (`tier1 < 4`) Path-2 Violation Games | Sub-BRF (`tier1 < 4`) Path-2 Violation Events | Valid `4-2` BRF (`tier1 == 4, path2 > 0`) Games (Positive Control) |
| :--- | :---: | :---: | :---: | :---: |
| 1. `farm_s1_macro_u1200` | `40` | **`0`** | **`0`** | `0` |
| 2. `farm_s2_combat_u1000` | `40` | **`0`** | **`0`** | `0` |
| 3. `exp_farm2_cross` | `40` | **`0`** | **`0`** | `0` |
| 4a. `v3_s1_u300` | `40` | **`0`** | **`0`** | `0` |
| 4b. `track1_u500` | `40` | **`0`** | **`0`** | `1` (`G37`, R26 `4-2` BRF) |
| **TOTAL (`200` Games)** | **`200`** | **`0 / 200` (`0.0%`)** | **`0`** | **`1` (detector confirmed)** |

---

## Stage-3.0A Readiness Verdict

- **Verified Ready for Offside-Farm Stage 3 Training & DAgger v3:** `db7976d` passed all 5 verification checks (`200/200` games) with **zero regressions** and **`0/200` sub-BRF Path-2 farm violations**:
  - **2nd-Wave Rainbow Exploit (`exp_farm2_cross`) Flipped:** Bot WR vaulted **`10.0% -> 75.0%` (`+65.0 pp`)** via calm cooldown SMFC sell-back (`62.5%`) + immediate `1-3` ODS (`97.5%`) + `3–4` Trips (`100% / 97.5%`).
  - **R18–R20 AI/Lead Hardening Delivered Massive R22+ Macro Depth:** Across `farm_s1_macro`, `farm_s2_combat`, and `track1_u500`, `R22+` vaulted to **`50.0%–57.5%`** (`+29.3 pp` to `+55.0 pp`), `AvgR` jumped **`+2.06` to `+2.90` rounds**, and Bot WR jumped **`1.9×–5.5×`** (`+7.0 pp` to `+17.5 pp`).
- **Optional Future Polish (Post-Stage-3):** On R18 MOAB defense when `DfaRef` still holds `>= 2` Plantations, selling a 2nd Plantation *before* selling the `1-3` ODS (so `1-3` ODS stays alive during R19–R20 SMFC resell-refresh while TB is on 40s cooldown) would eliminate most of the residual `10–11/40` R19–R20 AI deaths against `farm_s1_macro` / `farm_s2_combat`.
