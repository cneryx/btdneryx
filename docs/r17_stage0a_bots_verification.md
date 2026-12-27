# R17 Stage-0A Rust Bots Empirical Verification (`417f28e`)

**Date:** 2026-12-27  
**Verified Commit & Wheel:** `417f28e` (`R17 Stage 0: 4-pt DfaRef BRF/ZOMG fix, R13AllOutPunisherBot (mode=30/31/32), asymmetric hard-basin LP`; freshly installed `.venv` `btdb_env` wheel verified at `417f28e`)  
**Provenance:** `SIM_PHYSICS_VERSION = "btdb-sim-v2026.5-parity"`, `V5_MASK_VERSION = "v5-mask-2026.5-tgt1.5s-ace2s-24sends"`, Offside `sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` *(100% invariant vs. R16 `0101e33` and R15 `dffbbb4`)*  
**Eval Protocol:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES="-1"`, `torch.cuda.is_available() == False`, `RAYON_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `torch.set_num_threads(2)`, `float32`), `--sim2real`, stochastic sampling (`greedy=False`), `frame_skip=6`, `max_ticks=20000`, `40g/map` on **`offside`** and **`battle_park`** separately (`680` total verification games: `240` Part-1 primary + `40` Part-1 paired `r14_s1_gen` trace diagnostics + `400` Part-2 `R13AllOutPunisherBot`, plus `40` deep R18–R42 `battle_park` trace replays).  
**Seat / Mirroring Note (`seat_skew_pp`):** In `btdb_env.VecOffsideEnv` (`crates/btdb-py/src/lib.rs`), native Rust scripted bots (`OpponentKind::ScriptedDfaRef` `mode=26`, `OpponentKind::ScriptedR13Punisher` `mode=32`) are structurally bound to **seat `P1`** while the neural RL policy plays **seat `P0`**. Consequently, matching `docs/r16_stage0a_dfaref_brf_zomg_verification.md` and `scripts/eval_r14_multimap_suite.py`, all RL-vs-Rust-bot evaluations are `40g/map` (`seat=P0` RL vs. `seat=P1` Rust bot) with `seat_skew_pp = N/A (P0-only Rust bot API)`. Every `mode=26` R18+ `Wait4`/`Wait12` sleep step was replayed at lossless `0.30s` macro-frame resolution (`DfaReferenceBot` is stateless across ticks), and every terminal step was replayed at `frame_skip=1` for exact `original_kind` pre-death forensics.  
**Artifacts Saved:** `logs/r17_stage0a_verify/` (`run_stage0a_verify.py`, `trace_part1_deep.py`, `summary_part1.json`, `summary_part2.json`, `summary_trace_r14.json`, and per-matchup JSONs).

---

## Executive Verdict Scorecard

### Part 1: R17 4-Point `DfaReferenceBot` BRF/ZOMG Fix (`mode=26`) — Before (`0101e33`) vs. After (`417f28e`)

| Stage-0A Gate (`battle_park` + `offside` vetting) | R16 (`0101e33`) Baseline | Target | **R17 (`417f28e`) Observed** | Gate Verdict |
| :--- | :---: | :---: | :---: | :---: |
| **Offside R1–R19 Parity & `>= 75%` Vetting Gate** | `r16_s1`: `99.75%` (`399-0-1`), `r15_s1`: `100.0%` (`40-0-0`) | Intact & `>= 75%` | **`100.0%` (`40-0-0`)** for `r16_s1_gen`, `r15_s1_gen`, `r14_s2_jugg`; `r14_s1_gen` `100.0%` (`20-0-0`) | **PASS** |
| **R25 Farm Preservation** (enter R26 with `>=1` farm) | `3.8%` (`1/26` vs. `r15`), `0.0%` (`0/35` vs. `r14`) | High R25 survival | **`95.7%` (`22/23` vs. `r16`)**, **`90.6%` (`29/32` vs. `r15`)**, **`100.0%` (`17/17` vs. `r14`)** | **PASS (Big Win)** |
| **`fc_bfb` Eco-Suicide Rate** (`eco < 150` w/o BRF/Rep) | `0.0%` (`0/40`) | **`0%`** | **`0.0%`** (`0/40` across all matchups; *note: ZOMG `-250` eco caused `5%–10%` post-ZOMG `eco == 0`*) | **PASS** |
| **R20+ Peak `4-0+` BRFs (`4-2` BRFs) on `battle_park`** | `0.00 / g` (`0/74` R20+) | **`>= 0.80 / g`** | **`0.029 / g`** (`1/34` vs. `r16_s1_gen`), **`0.000 / g`** (`0/34` vs. `r15_s1_gen`, `0/18` vs. `r14_s1_gen`) | **FAIL** |
| **R20+ Peak `3-0+` Republics on `battle_park`** | `0.83 / g` (`r15`), `1.05 / g` (`r14`) | `>= 1.50 / g` | **`0.50 / g`** (`r16`), **`0.77 / g`** (`r15`), **`0.78 / g`** (`r14`) — **`0.0%` ever built `2×` Republics!** | **REGRESSED** |
| **`Sent ZOMG%` on `battle_park`** | `0.0%` (`0/40`) | **`>= 50%`** | **`10.0%`** (`4/40`, `0.15/g` vs. `r16`), **`5.0%`** (`2/40` vs. `r15`), **`5.0%`** (`1/20` vs. `r14`) | **FAIL** |
| **`Sent BFB%` on `battle_park`** | `0.0%` (`0/40`) | Recover (`70%+`) | **`0.0%`** (`0/100` `battle_park` games across `r16`/`r15`/`r14`!) | **FAIL** |
| **R26+ GZ Activation & Freeze Prevention** (`>=30s` / max idle) | `96.2%` GZ (`0/22` never-GZ), `0.00s` max freeze | High GZ, **`0.00s`** freeze | **`87.0%` (`r16`) / `84.4%` (`r15`) GZ**; **`3/16` (`18.8%`) / `5/31` (`16.1%`) never-GZ AI deaths**; `0% >= 30s` freeze, **`16.8s–22.5s` max `$4k+` idle** | **REGRESSED** |
| **Acid Test: 0-Farm RL WR% on `battle_park`** | `r16_s1`: `100.0%` (`100-0-0`), `r15_s1`: `100.0%` (`40-0-0`) | **`<= 70%`** | **`r16_s1_gen`: `87.50% [73.9, 94.5]` (`35-0-5`, `-12.5 pp`, `2` ZOMG kills!)**; **`r15_s1_gen`: `100.0% [91.2, 100.0]` (`40-0-0`)** | **PARTIAL / FAIL** |

### Part 2: Standalone `R13AllOutPunisherBot` (`mode=32`) — Readiness Scorecard

| Stage-0A Criterion (`offside` & `battle_park`, `40g/map` × 5 models = `400` games) | Observed Across `400` Games | Verdict |
| :--- | :--- | :---: |
| **All 3 Rush Variants Fire Cleanly (`V0`, `V1`, `V2`)** | **YES — all 3 fire across all 5 models & both maps** (`V0`: `196`, `V1`: `73`, `V2`: `89`, `None`/pre-trigger RL kill: `42` — `V1`/`V2` slightly under-represented only when RL R13.0 all-out ends the game before `R13.6`/`R14.0`) | **PASS** |
| **Safe Defense Floor Built (`>= 1× 4-2 Jugg + 2× 2-3 Trips`)** | **`100.0%` (`400/400`) built exact `1× 4-2 Jugg + 2× 2-3 Trips` by R13**; **`0/400` (`0.0%`) ever sold Juggernaut** (`plan_safe_sells` 100% intact; post-rush `RebuildForR18` hands back to `DfaRef` which upgrades 1 Trip → `2-4` SMFC) | **PASS** |
| **R18 Boosted MOAB Follow-Up Transition** | **`100.0%` (`8/8` games reaching R18+**: `7/7` vs. `r16_s1_gen` `bp` + `1/1` vs. `r14_s2_jugg` `off`) fired **`BloonBoost + Moab + GroupedRainbows`**, scoring `1` R18 `[BB] Moab` kill vs. `r16_s1_gen` and handing off cleanly to R20+ `DfaRef` (`MaxR=32`) | **PASS** |
| **Clean Separation of `J=0` / Unspent-TB Defenders vs. True `jugg_r13_def`** | **STRONG ON `battle_park` (`r16_s3_tempo` `95.0%` & `r16_s1_gen` `87.5%` vs. `r16_s4_early` `72.5%` & `r14_s2_jugg` `67.5%` [`0/11` vs. `V2`!]); WEAK ON `offside` (`97.5%–100.0%` for 4/5 models, only `r16_s4_early` dropped to `82.5%`)** because RL R13.0 counter-all-outs overwhelm the `1× Jugg + 2× Trip` floor on short tracks before `V1`/`V2` fire. Across all `46` RL R13–R15 losses, **`95.7%` (`44/46`) died with `J=0` (`ZERO_LEAD_POP`) and `100.0%` (`46/46`) died with unspent TB (`1.5–2.0` left)!** | **PASS (with `offside` floor note for R18)** |

### Executive Bottom Line for R18 Reviewers

1. **Part 1 (`DfaReferenceBot`, `mode=26`) proved the concept once (`G13` vs. `r16_s1_gen`: R24 `4-2` BRF → R25 survival → R26+R29 ZOMGs → killed 0-farm `r16_s1_gen` on R30!) and cut `r16_s1_gen` on `battle_park` from `100.0%` → `87.5%` (`-12.5 pp`), BUT FAILED the core BRF (`0.029/g` vs. `>=0.80/g`), ZOMG (`5–10%` vs. `>=50%`), and BFB (`0.0%`) targets AND regressed R26+ GZ/idle behavior.**
   - **Exact Root Cause (verified via lossless R20–R42 traces):**
     1. **R25 farm preservation actually worked (`91%–100%` entered R26 with farms!)**, **but `DfaRef` still spent R20–R25 with `0` farms (`f20=0` for 4–6 straight rounds)** because post-R19 SMFC sell-rebuy (`smfc_exact_buf`), `7× 2-0` support dart upgrades, and `1-3` ODS consumed all cash before `calm_farm_rebuild` could place farms!
     2. Extending `need_first_brf_base` to **`rnd <= 28`** created a devastating 3-way trap: (a) `first_farm_30`'s save-return blocked building a 2nd `3-0` Republic (`f30 >= 2` fell from `20%–28%` → **`0.0%`**), making `$14,000` unreachable before R26–R28 Emergency GZ wiped all farms (`End0F = 84%–94%`); (b) `!need_first_brf_base` **disabled Priority 5 completely on R20–R28** (`Sent BFB%` stayed **`0.0%`** across all 100 `battle_park` games!); and (c) `target_gz = 0` during `need_first_brf_base` left `DfaRef` holding `$4k–$9k` cash on R26–R28 with no GZ (`16.8s–22.5s` max idle streak, **`16%–19%` never-GZ R26–R28 AI deaths**, up from `0%` in R16!).
2. **Part 2 (`R13AllOutPunisherBot`, `mode=32`) IS PRODUCTION-READY AS AN R13/R14 PUNISHER AND R18 MOAB TRANSITION BOT.** Every mechanical subsystem works exactly as designed (`100%` exact `4-2 Jugg + 2× 2-3 Trips` floor, `0%` Jugg sells, all 3 variants firing, `100%` R18 Boosted MOAB follow-up, surgical punishment of Jugg-selling / unspent-TB mains — e.g. `11-0` vs. `r14_s2_jugg` on `V2_R14_CamoRegrow` `battle_park`!). Its only R18 tuning opportunity is hardening its `BuildUp` defense on short maps (`offside`), where RL R13.0 counter-rushes kill its `1× Jugg + 2× Trip` floor before `V1`/`V2` trigger.

---

## Part 1: R17 4-Point `DfaReferenceBot` BRF/ZOMG Verification (`mode=26`)

### 1.1 Match Outcomes — `offside` vs. `battle_park` (Direct Before/After vs. R16 `0101e33`)

*All matchups run `seat=P0` (RL) vs. `seat=P1` (native Rust `DfaReferenceBot`, `mode=26`); `seat_skew_pp = N/A (P0-only Rust bot API)`. Canonical seeds: `offside = 228614`, `battle_park = 228917` (paired with `docs/r16_stage0a_dfaref_brf_zomg_verification.md`). R16 baselines for `r16_s1_gen` from `logs/r16_gen7/audit/audit_r16_s1_gen.json` (`400g` offside / `100g` battle_park); `r15_s1_gen` and `r14_s1_gen` from `docs/r16_stage0a_dfaref_brf_zomg_verification.md` (`40g/map`).*

| Model | Map | N | R16 (`0101e33`) RL WR% (AvgR) | **R17 RL W-D-L** | **R17 RL `(W+0.5D)/N` [95% Wilson CI]** | **R17 Bot W-D-L** | **R17 Bot WR% [95% CI]** | Δ RL WR | `seat_skew_pp` | **AvgR** (MaxR) | **R20+% / R25+% / R30+%** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`r16_s1_gen`** | `offside` | 40 | `99.75%` (`14.27`) | **40-0-0** | **100.00% [91.24, 100.00]** | 0-0-40 | 0.00% [0.00, 8.76] | `+0.25 pp` | N/A | **14.45** (`19`) | `0.0% / 0.0% / 0.0%` |
| **`r16_s1_gen`** | **`battle_park`** | 40 | `100.00%` (`26.21`) | **35-0-5** | **87.50% [73.89, 94.54]** | **5-0-35** | **12.50% [5.46, 26.11]** | **`-12.50 pp`** | N/A | **27.95** (`42`) | `85.0% / 70.0% / 50.0%` |
| **`r15_s1_gen`** | `offside` | 40 | `100.00%` (`14.22`) | **40-0-0** | **100.00% [91.24, 100.00]** | 0-0-40 | 0.00% [0.00, 8.76] | `0.00 pp` | N/A | **14.12** (`16`) | `0.0% / 0.0% / 0.0%` |
| **`r15_s1_gen`** | **`battle_park`** | 40 | `100.00%` (`28.62`) | **40-0-0** | **100.00% [91.24, 100.00]** | 0-0-40 | 0.00% [0.00, 8.76] | `0.00 pp` | N/A | **30.30** (`39`) | `85.0% / 80.0% / 67.5%` |
| **`r14_s2_jugg`** | `offside` | 40 | — | **40-0-0** | **100.00% [91.24, 100.00]** | 0-0-40 | 0.00% [0.00, 8.76] | — | N/A | **13.00** (`13`) | `0.0% / 0.0% / 0.0%` |
| **`r14_s2_jugg`** | **`battle_park`** | 40 | — | **16-0-24** | **40.00% [26.35, 55.40]** | **24-0-16** | **60.00% [44.60, 73.65]** | — | N/A | **13.60** (`14`) | `0.0% / 0.0% / 0.0%` |
| `r14_s1_gen` *(paired trace)* | `offside` | 20 | `100.00%` (`13.88`) | **20-0-0** | **100.00% [83.89, 100.00]** | 0-0-20 | 0.00% [0.00, 16.11] | `0.00 pp` | N/A | **13.95** (`15`) | `0.0% / 0.0% / 0.0%` |
| `r14_s1_gen` *(paired trace)* | **`battle_park`** | 20 | `92.50%` (`31.75`) | **17-0-3** | **85.00% [63.96, 94.76]** | **3-0-17** | **15.00% [5.24, 36.04]** | `-7.50 pp` | N/A | **32.15** (`40`) | `90.0% / 90.0% / 80.0%` |

> **Round Histograms (`RL W` / `RL L`, R17 `417f28e`):**
> - `r16_s1_gen`: `offside` W `{R13:1, R14:32, R15:4, R19:3}` | `battle_park` W `{R13:2, R15:4, R20:1, R21:2, R22:1, R23:2, R25:5, R26:1, R28:2, R30:1, R32:3, R33:1, R34:2, R35:4, R36:1, R38:1, R39:2}`, **L `{R30:1, R32:2, R40:1, R42:1}`**
> - `r15_s1_gen`: `offside` W `{R13:3, R14:31, R15:4, R16:2}` | `battle_park` W `{R13:4, R15:2, R20:1, R23:1, R26:3, R28:2, R32:8, R34:4, R35:4, R37:4, R39:7}`, L `{}`
> - `r14_s2_jugg`: `offside` W `{R13:40}` | `battle_park` W `{R13:16}`, L `{R14:24}` *(all 40 games ended R13–R14 via mutual early rushes; `DfaRef` counter-killed `r14_s2_jugg` on R14 with Camo Leads / Boosted Rainbows / Zebras in `60.0%` of games)*
> - `r14_s1_gen` (`20g`): `offside` W `{R13:4, R14:13, R15:3}` | `battle_park` W `{R25:1, R28:1, R30:1, R32:2, R34:7, R35:2, R38:1, R39:2}`, L `{R14:1, R18:1, R40:1}`

---

### 1.2 Direct Before/After `DfaReferenceBot` Late-Game Telemetry on Held-Out `battle_park`

*All send counts come from exact `0.30s` `send_cooldowns` transitions (lossless macro-frame replay on R18+). `Peak 4-0+ BRFs` and `Peak 3-0+ Republics` reported over R20+ games (`n=34` / `n=34` / `n=18`) for exact apples-to-apples comparison to `docs/r16_stage0a_dfaref_brf_zomg_verification.md`.*

| `DfaReferenceBot` Metric on `battle_park` | R16 (`0101e33`) vs. `r15_s1_gen` | R16 (`0101e33`) vs. `r14_s1_gen` | **R17 (`417f28e`) vs. `r16_s1_gen`** | **R17 (`417f28e`) vs. `r15_s1_gen`** | **R17 (`417f28e`) vs. `r14_s1_gen` (`20g`)** | **R17 Status** |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| RL Agent WR% (`W-D-L`) | `100.0%` (`40-0-0`) | `92.5%` (`37-0-3`) | **`87.50%` (`35-0-5`)** | **`100.00%` (`40-0-0`)** | **`85.00%` (`17-0-3`)** | `-12.5 pp` vs. `r16`, `0 pp` vs. `r15` (target `<= 70%`) |
| `AvgR` / `MaxR` | `28.62` / `38` | `31.75` / `39` | **`27.95` / `42`** | **`30.30` / `39`** | **`32.15` / `40`** | Deeper R39–R42 games |
| **R20+ Peak `2-0+` Plantations+** (`>=1`%) | `1.37` (`74.3%`) | `1.61` (`89.7%`) | **`1.18` (`70.6%`, `n=34`)** | **`1.32` (`91.2%`, `n=34`)** | **`1.61` (`94.4%`, `n=18`)** | Similar peak, but delayed to R24–R27 |
| **R20+ Peak `3-0+` Republics+** (`>=1` / `>=2`%) | `0.83` (`62.9%` / `20.0%`) | `1.05` (`76.9%` / `28.2%`) | **`0.50` (`50.0%` / `0.0%`)** | **`0.77` (`76.5%` / `0.0%`)** | **`0.78` (`77.8%` / `0.0%`)** | **REGRESSED (`0.0% >= 2` Republics!)** |
| **R20+ Peak `4-0+` BRFs (`4-2` BRFs)** | `0.00` (`0.0%`) | `0.00` (`0.0%`) | **`0.029` (`2.9%`, `1/34`; `4-2=0.029`)** | **`0.000` (`0.0%`, `0/34`)** | **`0.000` (`0.0%`, `0/18`)** | **FAIL (`1/86` R20+ games; target `>= 0.80/g`)** |
| **Entered R26 w/ Farms Intact** (`r26_start_farms >= 1`) | `3.8%` (`1/26`) | `0.0%` (`0/35`) | **`95.7%` (`22/23`, avg `1.56`)** | **`90.6%` (`29/32`, avg `1.25`)** | **`100.0%` (`17/17`, avg `1.71`)** | **MAJOR WIN (R25 deferral works!)** |
| **Ended R26+ w/ `0` Farms** (`End0F`) | `96.2%` (`25/26`) | `100.0%` (`35/35`) | **`87.0%` (`20/23`)** | **`84.4%` (`27/32`)** | **`94.1%` (`16/17`)** | Liquidation shifted R25 → R26–R29 |
| **R20+ Zombie `0-0` Farm Streak** (`cash >= $1.6k`) | `6.0s` max | `6.3s` max | **`5.7s` max** | **`5.7s` max** | **`6.9s` max** | Unchanged (minor transient) |
| **`fc_bfb` Eco-Suicide Rate** (`eco < 150` w/o farm) | `0.0%` (`0/40`) | `0.0%` (`0/40`) | **`0.0%` (`0/40`)** | **`0.0%` (`0/40`)** | **`0.0%` (`0/20`)** | **PASS (`0%` target)** |
| **Hit `0.0` Eco Rate** (post-ZOMG `-250` eco) | `0.0%` | `0.0%` | **`10.0%` (`4/40`)** | **`5.0%` (`2/40`)** | **`5.0%` (`1/20`)** | Every ZOMG on `250` eco hits `0` eco |
| **R20+ `Min / End Eco`** | `247.3 / 247.3` | `232.6 / 232.6` | **`218.7 / 218.7`** | **`228.4 / 228.4`** | **`226.8 / 226.8`** | Clean except post-ZOMG drop |
| **`ODS%` / `GZ%`** (`GZ%` of R26+) | `62.5%` / `62.5%` (`96.2%`) | `87.5%` / `87.5%` (`100.0%`) | **`50.0%` / `50.0%` (`87.0%`)** | **`67.5%` / `67.5%` (`84.4%`)** | **`85.0%` / `80.0%` (`94.1%`)** | **REGRESSED (`-9 to -12 pp` on R26+)** |
| **R26+ Never-GZ AI Deaths** | `0/22` (`0.0%`) | `0/34` (`0.0%`) | **`3/16` (`18.8%`)** | **`5/31` (`16.1%`)** | **`1/16` (`6.3%`)** | **REGRESSED (`target_gz=0` on R26–R28)** |
| **R26+ Max Idle / Freeze Streak** (`>=30s` count) | `0.00s` (`0/26`) | `0.00s` (`0/35`) | **`16.80s` (`0/23 >= 30s`)** | **`22.49s` (`0/32 >= 30s`)** | **`22.49s` (`0/17 >= 30s`)** | **REGRESSED (`$4k+` idle holding for BRF/GZ)** |
| **`Sent MOAB%`** (avg/g; R22+ `fc_moab`) | `7.5%` (`0.10`; `0`) | `57.5%` (`0.70`; `0`) | **`7.5%` (`0.07`; `0`)** | **`10.0%` (`0.10`; `0`)** | **`40.0%` (`0.40`; `0`)** | Clean R18–R19 `Moab` only |
| **`Sent BFB%`** (avg/g) | `0.0%` (`0.00`) | `0.0%` (`0.00`) | **`0.0%` (`0.00`)** | **`0.0%` (`0.00`)** | **`0.0%` (`0.00`)** | **FAIL (`0/100` `battle_park` games!)** |
| **`Sent ZOMG%`** (avg/g; reg / `fc_zomg`) | `0.0%` (`0.00`) | `0.0%` (`0.00`) | **`10.0%` (`0.15`; `6 / 0`)** | **`5.0%` (`0.05`; `2 / 0`)** | **`5.0%` (`0.05`; `1 / 0`)** | **FAIL (target `>= 50%`, `7/100` games)** |

*RL 0-Farm Behavior on `battle_park` (R17 `417f28e`): `r16_s1_gen` (`peak_f20=0.000`, `peak_smfc=4.47` [`7.61` in R26+], `max_eco=882.0` [`1044.7` in R26+]); `r15_s1_gen` (`peak_f20=0.000`, `peak_smfc=6.62` [`8.25` in R26+], `max_eco=1022.6` [`1142.9` in R26+]); `r14_s1_gen` (`peak_f20=0.000`, `peak_smfc=8.70` [`10.18` in R26+], `max_eco=1127.9` [`1219.1` in R26+]). Pure-eco 0-farm SMFC play remains unpunished in `93%` of games.*

---

### 1.3 Key Questions Answered & Exact Trace Forensics (`bots.rs` @ `417f28e`)

#### Key Question 1: Did R17 `DfaRef` build `4-2` BRFs, send ZOMGs, and punish 0-farm `r16_s1_gen` on `battle_park`?
**Partially — proof-of-concept succeeded in `G13`, but systematically failed in `97%–100%` of R20+ games (`0.029/g` BRFs vs. `r16_s1_gen`, `0.000/g` vs. `r15_s1_gen`/`r14_s1_gen`; `5%–10%` ZOMG; `0%` BFB).**

- **What Worked (`G13` Proof of Concept vs. `r16_s1_gen`):** When `DfaRef` entered R20 with `2× 2-0` Plantations + `1-3` ODS already intact (`G13`), it upgraded `3-0` Republic on R21, banked cash straight through R22–R24 (`$5,225 → $7,356 → $10,454`), built **`1× 4-2` BRF on R24 (`t=522.5s`)**, survived R25 with BOTH farms intact (`r20_25_smfc_manageable_wave` worked!), fired **ZOMG #1 on R26 (`t=571.4s`)** and **ZOMG #2 on R29**, and **killed 0-farm `r16_s1_gen` on R30 (`Sent:Zomg->Green`, `p0` had `1` SMFC, `eco=522`, `$38`, `TB=0`)**! A second late-game R40 ZOMG pair (`G39`) also killed `r16_s1_gen` on R42 (`[BB] Sent:Zomg->Black`), plus 3 R32–R40 AI Ceramic/Rainbow kills (`G15`, `G31`, `G38`), bringing `r16_s1_gen` down from `100.0% → 87.5%`.
- **Why `85/86` Other R20+ `battle_park` Games Failed (3 Exact Root Causes in `bots.rs`):**
  1. **Root Cause A — R20–R25 Farm Starvation (`f20=0` for 4–6 rounds after R19 SMFC liquidation):** Live R20–R35 traces (`G9`, `G10`, `G11`, `G18`, `G4`) prove that after R18–R19 SMFC liquidation wipes `DfaRef`'s farms, Priority 3 (`7` non-Jugg Darts + `2-0` camo upgrades + `1-3` ODS) combined with `smfc_exact_buf` and R20–R25 SMFC sell-rebuy burns `DfaRef`'s `250`-eco cash stream every round (`G10`: `R20 $832 → R21 $2,252 → R22 $775 → R23 $729 → R24 $748 → R25 $817`, **`f20=0` all the way until R26–R27!**). Only `1/86` games (`G13`) arrived at R20 with `2× 2-0` farms + `1-3` ODS already built.
  2. **Root Cause B — `first_farm_30` Save-Return Killed `2× 3-0` Republic Scaling (`20%–28% → 0.0%`), Making `$14k` Unreachable Before R26–R28 GZ:** Even in games that rebuilt `2× 2-0` by R22–R23 (`G15` vs. `r15_s1_gen`: `R22 f20=2 → R23 f30=1 → R26 $5,824 → R27 $9,043`), line `7990` (`if n_brf == 0 && need_first_brf { return; }`) prevented upgrading the 2nd Plantation into a 2nd `3-0` Republic (`f30 >= 2 = 0.0%` across all 100 `battle_park` games!). With only `1× 3-0` + `1× 2-0` (`~$2k/round`), saving `$14k` takes 5–6 rounds — so on **R27** (`rnd > 26`, when `r20_25_smfc_manageable_wave` expires), Emergency GZ liquidates BOTH farms at `$9,043` cash (`R27 t=590.6s: 2→0 farms`), `~$5k` short of BRF #1!
  3. **Root Cause C — Extending `need_first_brf_base` to `rnd <= 28` Simultaneously Blocked Priority 5 (`Sent BFB% = 0.0%`) AND Disabled Proactive GZ (`target_gz = 0` on R26–R28):**
     - Line `8155` (`if rnd >= self.close_round && !extreme_rush && !need_first_brf_base`) kept Priority 5 **100% locked out through R28** whenever `n_brf == 0`. By R29 (when `need_first_brf_base` finally turned `false`), R26–R28 Emergency GZ had already liquidated all farms (`End0F = 84.4%–94.1%`), so `bfb_eco_safe` (`n_rep >= 1 || n_plant_plus >= 2`) was STILL `false` — leaving **`Sent BFB% = 0.0%` (`0/100`)**!
     - Line `8001` (`let target_gz = if need_first_brf_base || zomg_priority_now { 0 } else ...`) suppressed proactive GZ through R28 while `first_farm_30`'s `return;` held `$4k–$9k` cash idle for **`16.8s–22.5s`** — causing **`3/16` (`18.8%`, `r16`) and `5/31` (`16.1%`, `r15`) R26–R28 AI deaths with `0` GZs ever built** (regressing from `0/22` in R16!).

#### Key Question 2: Did `DfaRef` preserve R1–R19 behavior and stay clean on `offside`?
**YES — 100% clean.** On `offside`, `r16_s1_gen` (`40-0-0`, `AvgR=14.45`), `r15_s1_gen` (`40-0-0`, `AvgR=14.12`), `r14_s2_jugg` (`40-0-0`, `AvgR=13.00`), and `r14_s1_gen` (`20-0-0`, `AvgR=13.95`) show zero regressions, `0.0%` eco-suicide, `0.00s` freeze, and exact R1–R19 parity (`sim_hash` invariant). On `battle_park`, `DfaRef` also cleanly punished `r14_s2_jugg`'s R13 self-liquidation (`24-0-16`, `60.0%` Bot WR on R14).

---

## Part 2: Standalone `R13AllOutPunisherBot` Verification (`mode=32`)

### 2.1 Match Outcomes & Death-Round Distribution (`40g/map` × 5 Models × 2 Maps = `400` Games)

*All matchups run `seat=P0` (RL) vs. `seat=P1` (native Rust `R13AllOutPunisherBot`, `mode=32`); `seat_skew_pp = N/A (P0-only Rust bot API)`. Canonical seeds: `offside = 234614`, `battle_park = 234917`.*

| Model | Map | **RL W-D-L** | **RL `(W+0.5D)/N` [95% Wilson CI]** | **Bot W-D-L** | **Bot WR% [95% CI]** | `seat_skew_pp` | **AvgR** (MaxR) | **All Ends `R13–15 / R16–17 / R18–19 / R20+`** | **RL Losses (`n`): `R13–15 / R18–19 / R20+`** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`r16_s1_gen`** | `offside` | **40-0-0** | **100.00% [91.24, 100.00]** | 0-0-40 | 0.00% [0.00, 8.76] | N/A | **13.50** (`15`) | `100.0% / 0.0% / 0.0% / 0.0%` | `n=0` (—) |
| **`r16_s1_gen`** | **`battle_park`** | **35-0-5** | **87.50% [73.89, 94.54]** | **5-0-35** | **12.50% [5.46, 26.11]** | N/A | **15.38** (`32`) | **`72.5% / 10.0% / 12.5% / 5.0%`** | `n=5`: **`80.0% / 20.0% / 0.0%`** |
| **`r16_s6_counter_b`** | `offside` | **40-0-0** | **100.00% [91.24, 100.00]** | 0-0-40 | 0.00% [0.00, 8.76] | N/A | **13.15** (`14`) | `100.0% / 0.0% / 0.0% / 0.0%` | `n=0` (—) |
| **`r16_s6_counter_b`** | **`battle_park`** | **33-0-7** | **82.50% [68.05, 91.25]** | **7-0-33** | **17.50% [8.75, 31.95]** | N/A | **13.40** (`14`) | `100.0% / 0.0% / 0.0% / 0.0%` | `n=7`: **`100.0% / 0.0% / 0.0%`** |
| **`r16_s4_early`** | `offside` | **33-0-7** | **82.50% [68.05, 91.25]** | **7-0-33** | **17.50% [8.75, 31.95]** | N/A | **13.55** (`14`) | `100.0% / 0.0% / 0.0% / 0.0%` | `n=7`: **`100.0% / 0.0% / 0.0%`** |
| **`r16_s4_early`** | **`battle_park`** | **29-0-11** | **72.50% [57.17, 83.89]** | **11-0-29** | **27.50% [16.11, 42.83]** | N/A | **13.65** (`14`) | `100.0% / 0.0% / 0.0% / 0.0%` | `n=11`: **`100.0% / 0.0% / 0.0%`** |
| **`r14_s2_jugg`** | `offside` | **39-0-1** | **97.50% [87.12, 99.56]** | 1-0-39 | 2.50% [0.44, 12.88] | N/A | **13.22** (`18`) | `95.0% / 2.5% / 2.5% / 0.0%` | `n=1`: **`100.0% / 0.0% / 0.0%`** |
| **`r14_s2_jugg`** | **`battle_park`** | **27-0-13** | **67.50% [52.02, 79.92]** | **13-0-27** | **32.50% [20.08, 47.98]** | N/A | **13.28** (`14`) | `100.0% / 0.0% / 0.0% / 0.0%` | `n=13`: **`100.0% / 0.0% / 0.0%`** |
| **`r16_s3_tempo`** | `offside` | **40-0-0** | **100.00% [91.24, 100.00]** | 0-0-40 | 0.00% [0.00, 8.76] | N/A | **13.45** (`14`) | `100.0% / 0.0% / 0.0% / 0.0%` | `n=0` (—) |
| **`r16_s3_tempo`** | **`battle_park`** | **38-0-2** | **95.00% [83.50, 98.62]** | 2-0-38 | 5.00% [1.38, 16.50] | N/A | **13.22** (`15`) | `100.0% / 0.0% / 0.0% / 0.0%` | `n=2`: **`100.0% / 0.0% / 0.0%`** |

---

### 2.2 Bot Variant Firing, Safe Defense Floor, R18 Transition & RL Loser Forensics

| Model | Map | **Variants Fired `V0 / V1 / V2` (Pre-Trigger RL Kill)** | **RL WR% by Variant (`V0 / V1 / V2`)** | **Bot `4-2 Jugg + 2× 2-3 Trip` Floor Built** | **Bot Jugg Sold** | **R18+ Transition (`n`: MOAB% / BB% / RBW%)** | **RL R13.0 `J>=1`%** | **RL Loss State: `J=0` / `ZERO_LEAD` / `ZERO_CAMO` / `Unspent TB` (avg TB)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`r16_s1_gen`** | `offside` | `21 / 12 / 7` (`0`) | `100.0% / 100.0% / 100.0%` | **`100.0%`** | `0/40` | `n=0` (—) | `100.0%` | `n=0` |
| **`r16_s1_gen`** | `battle_park` | `18 / 10 / 12` (`0`) | `83.3% / 100.0% / 83.3%` | **`100.0%`** | `0/40` | **`n=7`: `100% / 100% / 100%`** | `100.0%` | `40.0%` / `40.0%` / `0.0%` / **`100.0%`** (`1.60`) |
| **`r16_s6_counter_b`** | `offside` | `22 / 9 / 3` (`6`) | `100.0% / 100.0% / 100.0%` | **`100.0%`** | `0/40` | `n=0` (—) | `57.5%` | `n=0` |
| **`r16_s6_counter_b`** | `battle_park` | `19 / 3 / 14` (`4`) | `89.5% / 100.0% / 64.3%` | **`100.0%`** | `0/40` | `n=0` (—) | `100.0%` | **`100.0%` / `100.0%` / `57.1%` / `100.0%`** (`2.00`) |
| **`r16_s4_early`** | `offside` | `21 / 11 / 7` (`1`) | `81.0% / 90.9% / 71.4%` | **`100.0%`** | `0/40` | `n=0` (—) | `100.0%` | **`100.0%` / `100.0%` / `71.4%` / `100.0%`** (`2.00`) |
| **`r16_s4_early`** | `battle_park` | `16 / 7 / 17` (`0`) | **`56.2%`** `/ 85.7% / 82.3%` | **`100.0%`** | `0/40` | `n=0` (—) | `97.5%` | **`100.0%` / `100.0%` / `54.5%` / `100.0%`** (`2.00`) |
| **`r14_s2_jugg`** | `offside` | `21 / 6 / 4` (`9`) | `95.2% / 100.0% / 100.0%` | **`100.0%`** | `0/40` | **`n=1`: `100% / 100% / 100%`** | `85.0%` | **`100.0%` / `100.0%` / `0.0%` / `100.0%`** (`2.00`) |
| **`r14_s2_jugg`** | `battle_park` | `19 / 2 / 11` (`8`) | `89.5% / 100.0% /` **`0.0%`** | **`100.0%`** | `0/40` | `n=0` (—) | `100.0%` | **`100.0%` / `100.0%` / `69.2%` / `100.0%`** (`1.92`) |
| **`r16_s3_tempo`** | `offside` | `22 / 10 / 8` (`0`) | `100.0% / 100.0% / 100.0%` | **`100.0%`** | `0/40` | `n=0` (—) | `85.0%` | `n=0` |
| **`r16_s3_tempo`** | `battle_park` | `18 / 3 / 7` (`12`) | `100.0% / 100.0% / 71.4%` | **`100.0%`** | `0/40` | `n=0` (—) | `100.0%` | **`100.0%` / `100.0%` / `50.0%` / `100.0%`** (`1.50`) |

### 2.3 Part 2 Key Diagnostics & Answer to Key Question

1. **All 3 Rush Variants Fire Cleanly (`V0`: `50%`, `V1`: `25%`, `V2`: `25%` design weights):**
   - Across the `358` games that survived past trigger time (`42` ended on R13.0 via RL counter-all-out before `V1`/`V2` triggered), observed shares are **`V0` = `196` (`54.7%`)**, **`V1` = `73` (`20.4%`)**, **`V2` = `89` (`24.9%`)** — matching the intended `50 / 25 / 25` split (with `V1`/`V2` slightly censored only when the RL opponent rushes first at R13.0).
   - `V0` (`R13.0 BB + Rainbows + Leads`) punished `r16_s4_early` hardest (`56.2%` RL WR on `battle_park`, `81.0%` on `offside`), while **`V2` (`R14.0 BB + CamoRegrowRainbows + CamoLeads`) was lethal against R13 self-liquidators**: **`0-0-11` (`0.0%` RL WR)** vs. `r14_s2_jugg` on `battle_park`, **`64.3%`** vs. `r16_s6_counter_b`, and **`71.4%`** vs. `r16_s4_early` (`offside`) and `r16_s3_tempo` (`battle_park`)!
2. **Safe Defense Floor (`1× 4-2 Jugg + 2× 2-3 Trips`) & R18 Transition Verified 100%:**
   - **`400/400` (`100.0%`)** games built the exact `1× 4-2 Jugg + 2× 2-3 Trips` floor by R13, and **`0/400` (`0.0%`)** ever sold the Juggernaut.
   - *Subtle `RebuildForR18` Nuance:* During `R13AllOut`, `plan_safe_sells` never sold any protected Trip. After `R13AllOut` finished and transitioned to `RebuildForR18`, `inner` (`DfaReferenceBot`) frequently upgraded 1 Trip into a `2-4` SMFC (`{'4-2': 1, '2-4': 1}`), occasionally liquidating the 2nd Trip to afford Emergency SMFC against an RL counter-all-out.
   - **R18 Follow-Up (`100.0%`):** In **all `8/8` games reaching R18+** (`7` vs. `r16_s1_gen` `battle_park`, `1` vs. `r14_s2_jugg` `offside`), `R13AllOutPunisherBot` cleanly executed **`BloonBoost + Moab + GroupedRainbows`** (`100%` MOAB, `100%` BB, `100%` Rainbows), scoring `1` R18 `[BB] Sent:Moab->Black` kill on `r16_s1_gen` (`battle_park`), and cleanly handed off to R20+ `DfaReferenceBot` (`2` games reached R20+, `MaxR=32`).
3. **Key Question — Does `R13AllOutPunisherBot` cleanly separate `J=0` / unspent-TB / greedy mains from true `jugg_r13_def` defenders across both `offside` and `battle_park`?**
   - **YES on `battle_park`, and PARTIALLY on `offside` (due to RL R13.0 counter-all-out race):**
     - **Surgical Discrimination on RL Losses:** Across ALL `46` RL losses in `400` games (`45` on R13–R15 + `1` R18 MOAB), **`95.7%` (`44/46`) died after self-liquidating their Juggernaut (`J=0`, `ZERO_LEAD_POP=100%`)**, **`54%–71%` had `ZERO_CAMO_DETECT`** (on `s6`/`s4`/`s2_jugg`/`s3`), and **`100.0%` (`46/46`) died with unspent Tower Boosts (`avg TB_left = 1.60–2.00`)!** Notice that `r16_s1_gen` was the ONLY policy that regularly kept its defense intact into R16–R32 (`27.5%` of `battle_park` games lasted past R15; `0%` for `s6`/`s4`/`s3`/`s2_jugg`).
     - **Why `offside` Separation Is Narrower (`97.5%–100.0%` for 4/5 models vs. `82.5%` for `r16_s4_early`):** On the short `offside` track, `R13AllOutPunisherBot` enters R13 with only `1× 4-2 Jugg + 2× 2-3 Trips` and spends its entire war chest on offense — so aggressive RL policies that fire their own R13.0 Boosted Rainbows (`r16_s1_gen`, `r16_s6_counter_b`, `r16_s3_tempo`, `r14_s2_jugg`) race and kill the bot on R13–R14 (`100%` of bot losses on `offside` were to `[BB] Sent:Rainbow` / `Zebra`, `42` times killing the bot before `V1`/`V2` even fired!). Only `r16_s4_early` (which sold its own Juggernaut without closing first) dropped to `82.5%` on `offside` (`72.5%` on `battle_park`).

---

## Actionable Recommendations for R18 Reviewers

### A. Surgical 4-Point R18 Fix for `DfaReferenceBot` (`mode=26`) to Finally Hit `>= 0.80` BRF & `>= 50%` ZOMG on `battle_park`
1. **Prioritize `2× 2-0` Farm Rebuild AHEAD of `7× 2-0` Support Darts & `1-3` ODS on R20–R23:** Right now, post-R19 SMFC liquidation leaves `DfaRef` with `f20=0` through R25 while Priority 3 drains `250`-eco cash on `2-0` dart upgrades (`$3,290`) and `1-3` ODS (`$4,000+`). On `rnd >= 20 && farms.len() < 2 && !heavy_rush && !extreme_rush && n_smfcs >= 1`, place & upgrade `2× 2-0` Plantations **before** non-essential `2-0` support dart upgrades and non-emergency ODS, and cap `smfc_exact_buf` when `farms.len() < 2 && !heavy_rush` so `2× 2-0` comes online by **R21** (replicating `G13`!).
2. **Allow `2× 3-0` Republics Before Saving for `$14k` BRF #1 (Do NOT Lock at `1× 3-0`):** Removing the `n_rep == 1` hard-save choke (only save for `$14k` BRF #1 once `n_rep >= 2` or `farms.len() == 1`, and keep `r20_25_smfc_manageable_wave` active through R27 when `n_rep >= 2`) cuts BRF #1 save time in half (`~3` rounds instead of `6`), putting BRF #1 online by **R24–R25** before R27–R28 GZ pressure hits!
3. **Cap `need_first_brf_base` at `rnd <= 25` (NEVER `rnd <= 28`) & Keep `target_gz = 1` on R26+:** Extending `need_first_brf_base` to `rnd <= 28` caused ALL THREE R17 regressions (`Sent BFB% = 0.0%`, `R26+` Never-GZ AI deaths jumping `0% → 16%–19%`, and `16.8s–22.5s` R26–R28 `$4k+` idle streaks). Ending BRF-only save lock at `rnd == 25` (and letting `2× 3-0` Republics or `1× 4-2` BRF fire Priority 5 ZOMGs + `[BB] fc_bfb` immediately from R24+) restores `0%` Never-GZ deaths, `0.00s` R26+ freeze, `70%+` BFB pressure, and `50%+` ZOMG pressure!
4. **Prevent ZOMG `-250` Eco Wipeout When `n_brf == 0`:** When sending a `$9,000` ZOMG on `250` base eco with `0` BRFs, `eco` drops to `0.0` (`5%–10%` of games). Prefer sending ZOMGs once `n_brf >= 1` (or `n_rep >= 2`) so BRF/Republic crates fund continuous R26–R32 follow-up ZOMGs + GZ cycles instead of stalling at `eco=0`.

### B. Optional R18 Hardening for `R13AllOutPunisherBot` (`mode=32`)
1. **Keep `mode=30`/`31`/`32` as shipped for R17 Gen-8 training** — `R13AllOutPunisherBot` already cleanly fires all 3 variants, preserves its `4-2 Jugg + 2× 2-3 Trips` floor (`0%` Jugg sells), executes `100%` R18 Boosted MOAB follow-ups, and surgically punishes Jugg-selling / unspent-TB policies (`95.7%` `J=0`, `100%` unspent TB across all RL losses).
2. **R18 Short-Map Hardening (`offside`):** In `BuildUp` on short maps (`sent_rbs < 18.0`), optionally trigger an immediate counter-SMFC or retain a `2nd 4-2 Jugg` / `3rd 2-3 Trip` when `opp` sends R13.0 Boosted Rainbows before `V1`/`V2`'s trigger time, preventing aggressive RL mains from racing past `V1`/`V2` on `offside` (`0-0-40` on `offside` vs. `s1`/`s6`/`s3`).
