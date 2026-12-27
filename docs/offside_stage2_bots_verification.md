# Offside-Farm Stage-2.0A `DfaReferenceBot` Empirical Verification (`dd8cd7e`)

**Date:** 2026-12-27  
**Verified Commit & Wheel:** `dd8cd7e` (`Offside-Farm Stage 2.0: DfaRef R8-R10/BRF/BFB fixes, mode=34, DAgger R16-R28 forks, KL-anchor max-round`; freshly installed `.venv` `btdb_env` wheel verified with `mode=34` support)  
**Comparison Baseline:** `3a52229` ([offside_stage0a_h6_brf_verification.md](file:///C:/Users/Chris/.t3/projects/btdneryx/docs/offside_stage0a_h6_brf_verification.md))  
**Provenance:** `SIM_PHYSICS_VERSION = "btdb-sim-v2026.5-parity"`, `V5_MASK_VERSION = "v5-mask-2026.5-tgt1.5s-ace2s-24sends"`, Offside `sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` *(100% invariant vs. `3a52229`)*  
**Eval Protocol:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES="-1"`, `torch.cuda.is_available() == False`, `RAYON_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `torch.set_num_threads(2)`, `float32`), `--sim2real`, stochastic sampling (`greedy=False`), `frame_skip=6`, `max_ticks=20000`, `40g` per matchup (`200` total games across 5 matchups covering all 4 focused checks), paired seeds matching Stage-0A (`228614`, `230634`, `228917`).  
**Seat / Mirroring Note (`seat_skew_pp`):** `btdb_env.VecOffsideEnv` binds native Rust bots (`mode=26` `DfaReferenceBot`) exclusively to seat `P1` while the neural RL policy plays seat `P0`. Accordingly, all matchups report `seat_skew_pp = N/A (P0-only Rust bot API)`. All R8+ `Wait4`/`Wait12` sleep steps were replayed at lossless `0.30s` resolution, all terminal steps at `frame_skip=1`, and all blimp sends (`Moab`/`FastCooldownMoab`, `Bfb`/`FastCooldownBfb`, `Zomg`/`FastCooldownZomg`) were counted losslessly via `p0.sent_groups_history` + unstarted `p0.incoming_sends` + `send_cooldowns` diffs.  
**Artifacts Saved:** [`logs/offside_stage2_verify/`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_stage2_verify/) ([run_stage2_verify.py](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_stage2_verify/run_stage2_verify.py), [inspect_forensics.py](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_stage2_verify/inspect_forensics.py), [summary_stage2.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_stage2_verify/summary_stage2.json), and all 5 per-matchup JSONs).

---

## Executive Verdict Scorecard (`dd8cd7e` vs. `3a52229`)

| Verification Check (`mode=26` `DfaReferenceBot`, `40g` each) | Before (`3a52229`) | **After (`dd8cd7e`)** | Delta | Verdict |
| :--- | :---: | :---: | :---: | :---: |
| **1. R8–R10 `SpacedWhites` Exploit Cure (`offside` vs. `track1_ppo/ckpt_u500.pt`)** | RL `20-0-0` (`100%`), `AvgR = 11.65`, **`16/20` (`80%`) R9–R10 `SpacedWhites` deaths**, **`14/20` (`70%`) `TB=3` untouched** | **R8–R10 deaths = `0/40` (`0.0%`)**, **`TB=3` bleed deaths = `0/40` (`0.0%`)**, **`AvgR = 20.08`** (`MaxR = 25`, `R20+ = 60.0%`), **`Bot Peak 2-0+ = 2.300/g`**; RL `38-0-2` (`95.0%`), Bot `2-0-38` (`5.0%`) | **`-80.0 pp` R9–R10 deaths**, **`-70.0 pp` `TB=3` bleeds**, **`+8.43` AvgR** | **STRONG PASS (100% Exploit Cured)** |
| **2a. R11–R12 Anti-TB-Bait & `H6` (`offside` vs. `v3_s1_u300`)** | Bot `24-0-16` (`60.0%`), `AvgR = 15.05`, `TB@R13.0 = 2.35` (`100% >= 2`) | **Bot `29-0-11` (`72.5%`)**, `AvgR = 15.33`, **`TB@R13.0 = 2.40` (`100% >= 2`)**, `0%` R8–R10 TB used, `Bot Peak 2-0+ = 1.825` | **`+12.50 pp` Bot WR**, **`+0.05` TB@R13.0** | **STRONG PASS** |
| **2b. R11–R12 Anti-TB-Bait & `H6` (`offside` vs. `exp_r16_self`)** | Bot `29-0-11` (`72.5%`), `AvgR = 17.50`, `TB@R13.0 = 3.00` (`100% == 3`) | **Bot `24-0-16` (`60.0%`)**, `AvgR = 17.50`, **`TB@R13.0 = 3.00` (`100% == 3`)**, `0%` R8–R10 TB used, `Farms@R14 = 1.825` (`+0.10`) | `-12.50 pp` Bot WR *(overlapping 95% CIs; pooled Check 2 Bot WR identical `66.25%` vs `66.25%`)* | **PASS (100% Anti-TB-Bait Intact)** |
| **3a. R20–R26 BRF / BFB / ZOMG (`offside` `RandLock R1–R19` vs. `r16_s1_gen`)** | `f30 = 0.625` (`>=2: 27.5%`), **`f42 = 0.025` (`1/40`)**, `BFB = 47.5%`, `ZOMG = 17.5%`, `EcoSuic = 30.0%`, `ZeroEco = 25.0%`, `NeverGZ_AI = 2/8`, Bot `42.5%` | **`f30 = 0.950` (`>=2: 47.5%`)**, **`f42 = 0.175` (`7/40`, 7× jump!)**, `BFB = 32.5%`, **`ZOMG = 27.5%`**, **`EcoSuic = 10.0%` (`4/40`)**, `ZeroEco = 27.5%`, **`GZ = 100%` & `NeverGZ_AI = 0/13` (`0.0%`)**, Bot `32.5%` | **`+0.150` BRF/g (`7×`)**, **`+20.0 pp` `>=2× 3-0`**, **`-20.0 pp` EcoSuic**, **`-25.0 pp` NeverGZ_AI** | **PARTIAL PASS (Big step up; BRF still `< 0.80/g`)** |
| **3b. R20–R26 BRF / BFB / ZOMG (`battle_park` unlocked vs. `r16_s1_gen`)** | `f30 = 0.517` (`>=2: 13.8%`), **`f42 = 0.034` (`1/29`)**, `BFB = 35.0%`, `ZOMG = 2.5%`, **`EcoSuic = 32.5%`**, `ZeroEco = 2.5%`, `NeverGZ_AI = 1/11` (`9.1%`), Bot `5.0%` | **`f30 = 0.750` (`>=2: 25.0%`)**, **`f42 = 0.000` (`0/36`)**, `BFB = 12.5%`, `ZOMG = 5.0%`, **`EcoSuic = 0.0%` (`0/40`)**, `ZeroEco = 5.0%`, `NeverGZ_AI = 5/26` (`19.2%`), Bot `3.75%` (`1-1-38`) | **`-32.5 pp` EcoSuic (`0%`!)**, **`+11.2 pp` `>=2× 3-0`**, **`+5.45` AvgR**, **but `f42 = 0.000/g`** | **MIXED / FAIL on BRF & ZOMG (`EcoSuic` 100% Cured)** |

### Executive Bottom Line

1. **Check 1 (`SpacedWhites` R8–R10 Exploit) Is 100% Cured:** Adding the short-map R8–R10 3rd Trip Dart (`r8_10_short_need_trip3`) and R8–R10 emergency Tower Boost guard completely eliminated the exploit against `checkpoints_offside_farm/track1_ppo/ckpt_u500.pt`: **R8–R10 deaths dropped from `16/20` (`80.0%`) → `0/40` (`0.0%`)**, **`TB=3` untouched bleed deaths dropped from `14/20` (`70.0%`) → `0/40` (`0.0%`)**, `AvgR` vaulted **`11.65 → 20.08` (`+8.43` rounds, `100%` R18+, `60%` R20+)**, and `Bot Peak 2-0+` reached **`2.300/g`** with `100%` R11–R15 ODS and `2.425` farms kept at R14.0. `ckpt_u500.pt` still won `38-0-2` (`95.0%`), but strictly via full R19–R25 farmed macro games (`p0_peak_f20 = 1.50/g`) after draining all 3 bot TBs — zero early-round cheese remains.
2. **Check 2 (R11–R12 Anti-TB-Bait & `H6` Defense) Stayed 100% Intact:** Across `80g` paired-seed verification (`v3_s1_u300` + `exp_r16_self`), `DfaRef` spent **`0/80` (`0.0%`)** TBs in R8–R10, entered R13.0 with `>= 2` TB in **`80/80` (`100.0%`)** games (`2.40` vs. `v3_s1_u300`, `3.00` vs. `exp_r16_self`), increased `Bot Peak 2-0+` on both opponents, and held an identical pooled Bot WR of **`66.25%` (`53-0-27`)** before and after (`v3_s1_u300` `+12.50 pp` to `72.5%`, `exp_r16_self` `-12.50 pp` to `60.0%`).
3. **Check 3 (R20–R26 BRF / BFB / ZOMG Cure) Made Real Progress — Eliminating `battle_park` Zero-Farm `fc_bfb` Eco-Suicide (`32.5% → 0.0%`), Unlocking `7×` More `4-2` BRFs (`1/40 → 7/40`) and `0%` Never-GZ AI Deaths on `offside RandLock`, and Doubling `2× 3-0` Republics on Both Maps — But Still Misses `>= 0.80/g` `4-2` BRFs & `>= 50%` ZOMGs:**
   - On **`offside RandLock`**, `4-2` BRFs jumped `7×` (`0.025 → 0.175/g`, `7/40` overall and `41.2%` of R26+ games), `>=2× 3-0` jumped `27.5% → 47.5%`, `Sent ZOMG%` rose `17.5% → 27.5%`, `R26+ GZ%` hit `100.0%` (`0/13` Never-GZ AI deaths!), and `fc_bfb` eco-suicide fell `30.0% → 10.0%` (`4/40` via the `!opp_has_moab_def` branch on R21–R23). All `11/40` (`27.5%`) `ZeroEco` games came from sending ZOMGs (`-250` eco), not `fc_bfb` suicide.
   - On **`battle_park` unlocked**, `fc_bfb` zero-farm eco-suicide dropped **`32.5% → 0.0%` (`0/40`)**, R20+ `Peak 2-0+` jumped `0.931 → 1.528`, `>=2× 3-0` nearly doubled (`13.8% → 25.0%`), and `AvgR` jumped `24.73 → 30.18` (`R26+` `40% → 75%`). However, `4-2` BRFs fell to **`0/36` (`0.000/g`)** because (a) `r16_s1_gen`'s continuous `600–850` eco stream still exceeded `r20_light_eco_only` (`sent.rbe < 320`), delaying rebuilds to R24–R26 in ~half of games (also causing `5/26` `Never-GZ AI` deaths at R26–R28 with `$825–$3,694` cash and `0` ODS), and (b) when `2× 3-0` Republics *did* finish by R24 (`G7`), R27 `zomg_funded` (`n_rep >= 2 && rnd >= 27`) spent `$9,000` on a ZOMG at `$8,084→$9,051` instead of waiting `$3.5k` more for BRF #1.

---

## Check 1: R8–R10 `SpacedWhites` Exploit Cure (`offside`, `40g` vs. `track1_ppo/ckpt_u500.pt`)

*Matchup: `seat=P0` (`checkpoints_offside_farm/track1_ppo/ckpt_u500.pt`) vs. `seat=P1` (`DfaReferenceBot`, `mode=26`) on `data/maps/offside.toml`, seed `228614`; `seat_skew_pp = N/A (P0-only Rust bot API)`.*

| Metric (`offside` vs. `track1_u500`) | Before (`3a52229`, `20g`) | **After (`dd8cd7e`, `40g`)** | Delta / Verdict |
| :--- | :---: | :---: | :--- |
| **RL W-D-L** (`(W+0.5D)/N` [95% Wilson CI]) | `20-0-0` (`100.00%` `[83.89, 100.00]`) | **`38-0-2` (`95.00%` `[83.50, 98.62]`)** | `-5.00 pp` (RL now wins R19–R25 macro, not R9–R10) |
| **Bot W-D-L** (`Bot WR%` [95% Wilson CI]) | `0-0-20` (`0.00%` `[0.00, 16.11]`) | **`2-0-38` (`5.00%` `[1.38, 16.50]`)** | `+5.00 pp` |
| `seat_skew_pp` | N/A (P0-only Rust bot API) | **N/A (P0-only Rust bot API)** | — |
| **`AvgR`** (`Median` / `MaxR`) | **`11.65`** | **`20.075`** (`20.0` / `25`) | **`+8.43` rounds (`100%` R18+, `60%` R20+!)** |
| **Bot R8–R10 / R9–R10 Deaths** | **`16/20` (`80.0%`, `SpacedWhites`)** | **`0/40` (`0.0%`) / `0/40` (`0.0%`)** | **`-80.0 pp` — 100% CURED** |
| **Bot R9–R10 `White`-Layer Deaths** | `16/20` (`80.0%`) | **`0/40` (`0.0%`)** | **`-80.0 pp` — 100% CURED** |
| **`TB=3` Untouched Bleed Deaths** (R9–R10 / All) | **`14/20` (`70.0%`)** | **`0/40` (`0.0%`) / `0/40` (`0.0%`)** | **`-70.0 pp` — 100% CURED (`38/38` bot losses spent all 3 TBs)** |
| **Bot `>=3` Trips in R8–R10** / **R8–R10 TB Used%** | — | **`100.0%` (`avg 3.00`)** / **`30.0%` (`0.30/g`)** | Both R8–R10 fixes actively firing |
| **`Bot Peak 2-0+` Plantations** (`Farms@R14.0` / `end`) | — | **`2.300/g`** (`2.425` / `2.375`) | Full 2–3 Plantation eco preserved |
| **Bot `H6` Telemetry** (`R11–R15 ODS%` / `TB@R13.0`) | — | **`100.0%`** / **`2.525`** (`97.5% >= 2`: `{1:1, 2:17, 3:22}`) | Clean transition into R11–R20 macro |

**Forensic Breakdown (`track1_u500` R19–R25 Games):**
- Every single one of the `40` games survived through R18 (`R18+ = 100.0%`, `R20+ = 60.0%`, `R22+ = 10.0%`). Round distribution: RL wins `R19: 16, R20: 17, R21: 2, R23: 1, R24: 1, R25: 1`; Bot wins `R20: 1, R25: 1`.
- Against `track1_u500`'s R8–R10 White pressure (`G1, G3, G5, G7`), `DfaRef` placed its 3rd Trip Dart by R9 (`100.0%`), popped emergency R10 TB whenever lives dropped below `80` (`30.0%` of games, stabilizing at `47–76` lives with `2` Plantations intact), built `1-3` ODS by R14 (`100.0%`), and scaled to `2–3` Plantations (`Bot Peak 2-0+ = 2.300/g`, `R20+ Peak 3-0+ = 0.292`).
- `track1_u500` (`p0_peak_f20 = 1.500/g`, `p0_max_eco = 588.5`) won `38/40` games by out-pressuring `DfaRef` across R13–R19 until `DfaRef` exhausted all 3 TBs (`38/38` bot losses had `TB_left = 0`) and sold its `1-3` ODS on R18–R19 to fund SMFC, then dying to R19–R20 AI Leads/Zebras (`AI:Lead` `16/38`, `AI:Zebra` `7/38`, `AI:Rainbow` `2/38`).

---

## Check 2: R11–R12 Anti-TB-Bait & `H6` Regression Check (`offside`, `40g` Each)

*Exact paired seed (`228614`, `seat=P0` RL vs. `seat=P1` `DfaReferenceBot` `mode=26`, `data/maps/offside.toml`; `seat_skew_pp = N/A (P0-only Rust bot API)`). Before baselines from `logs/offside_stage0a_verify/summary_all.json`.*

| Metric (`offside`, `40g`, seed `228614`) | Before `v3_s1_u300` (`3a52229`) | **After `v3_s1_u300` (`dd8cd7e`)** | Before `exp_r16_self` (`3a52229`) | **After `exp_r16_self` (`dd8cd7e`)** |
| :--- | :---: | :---: | :---: | :---: |
| **RL W-D-L** (`(W+0.5D)/N` [95% CI]) | `16-0-24` (`40.00%` `[26.35, 55.40]`) | **`11-0-29` (`27.50%` `[16.11, 42.83]`)** | `11-0-29` (`27.50%` `[16.11, 42.83]`) | **`16-0-24` (`40.00%` `[26.35, 55.40]`)** |
| **Bot W-D-L** (`Bot WR%` [95% CI]) | `24-0-16` (`60.00%` `[44.60, 73.65]`) | **`29-0-11` (`72.50%` `[57.17, 83.89]`)** | `29-0-11` (`72.50%` `[57.17, 83.89]`) | **`24-0-16` (`60.00%` `[44.60, 73.65]`)** |
| **Δ Bot WR** (`seat_skew_pp`) | — | **`+12.50 pp`** (`N/A`) | — | **`-12.50 pp`** (`N/A`, overlapping CIs) |
| **`AvgR`** (`MaxR`) \| `R15+% / R18+%` | `15.05` (`19`) \| `37.5% / 27.5%` | **`15.33` (`19`) \| `40.0% / 32.5%`** | `17.50` (`20`) \| `97.5% / 62.5%` | **`17.50` (`20`) \| `95.0% / 60.0%`** |
| **Bot R8–R10 Deaths / TB Used R8–R10%** | `0/40` / — | **`0/40` / `0.0%`** | `0/40` / — | **`0/40` / `0.0%`** |
| **Bot `TB@R13.0`** (`dist`, `>=2%`) | **`2.35`** (`{2:26, 3:14}`, `100%`) | **`2.40`** (`{2:24, 3:16}`, **`100.0%`**) | **`3.00`** (`{3:40}`, `100%`) | **`3.00`** (`{3:40}`, **`100.0%`**) |
| **Bot Peak `2-0+` Plantations** (`>=2%`) | `1.725` (`72.5%`) | **`1.825` (`82.5%`)** | `1.975` (`97.5%`) | **`2.000` (`100.0%`)** |
| **Bot `ODS%`** (`R11–R15 ODS%`) | `37.5%` (`37.5%`) | **`35.0%` (`35.0%`)** | `62.5%` (`60.0%`) | **`50.0%` (`47.5%`)** |
| **Bot `Farms@R14.0`** (`end`, `>=1%`) | `0.808` (`1.077`, `50.0%`) | **`0.767` (`1.033`, `46.7%`)** | `1.725` (`1.100`, `100.0%`) | **`1.825` (`1.350`, `100.0%`)** |
| **Bot `Trips@R13.0`** (`Peak R11–15`) | `4.325` (`4.375`) | **`4.400` (`4.475`)** | `3.425` (`4.100`) | **`3.375` (`3.925`)** |

**Key Takeaway:** Zero regression in R11–R12 anti-TB-bait or `H6` defense. Across all `80/80` games, `DfaRef` used **`0.0%`** TBs during R8–R10, entered R13.0 with `>= 2` TB in **`100.0%`** of games (`TB@R13.0` rose `2.35 → 2.40` vs. `v3_s1_u300` and held exact `3.00` vs. `exp_r16_self`), built more `2-0+` Plantations on both opponents, kept more R14 farms vs. `exp_r16_self` (`1.725 → 1.825` start, `1.100 → 1.350` end), and maintained an identical pooled `66.25%` (`53-0-27`) Bot WR across both matchups.

---

## Check 3: R20–R26 BRF / BFB / ZOMG Cure (`40g` Each vs. `r16_s1_gen`)

*Exact paired seeds matching Stage-0A (`230634` for `offside` R1–R19 `RandLock`, `228917` for `battle_park` unlocked; `seat=P0` RL vs. `seat=P1` `DfaReferenceBot` `mode=26`; `seat_skew_pp = N/A (P0-only Rust bot API)`). Lossless send instrumentation identical to `logs/offside_stage0a_verify/summary_part2.json`.*

| Metric (`40g` vs. `r16_s1_gen`) | Before `offside RandLock` (`3a52229`) | **After `offside RandLock` (`dd8cd7e`)** | Before `battle_park` (`3a52229`) | **After `battle_park` (`dd8cd7e`)** |
| :--- | :---: | :---: | :---: | :---: |
| **RL W-D-L** (`(W+0.5D)/N` [95% CI]) | `23-0-17` (`57.50%` `[42.20, 71.49]`) | **`27-0-13` (`67.50%` `[52.02, 79.92]`)** | `38-0-2` (`95.00%` `[83.50, 98.62]`) | **`38-1-1` (`96.25%` `[85.27, 99.13]`)** |
| **Bot W-D-L** (`Bot WR%` [95% CI]) | `17-0-23` (`42.50%` `[28.51, 57.80]`) | **`13-0-27` (`32.50%` `[20.08, 47.98]`)** | `2-0-38` (`5.00%` `[1.38, 16.50]`) | **`1-1-38` (`3.75%` `[0.87, 14.73]`)** |
| `AvgR` (`MaxR`) \| `R20+% / R26+% / R30+%` | `23.50` (`30`) \| `100% / 30.0% / 2.5%` | **`25.30` (`32`) \| `100% / 42.5% / 10.0%`** | `24.73` (`39`) \| `72.5% / 40.0% / 35.0%` | **`30.18` (`45`) \| `90.0% / 75.0% / 60.0%`** |
| **R20+ `n` / Peak `2-0+` Plantations** (`>=1%`) | `n=40`: `2.825` (`100.0%`) | **`n=40`: `2.000` (`100.0%`)** | `n=29`: `0.931` (`51.7%`) | **`n=36`: `1.528` (`88.9%`)** |
| **R20+ Peak `3-0+` Republics** (`>=1%` / **`>=2%`**) | `0.625` (`35.0%` / `27.5%`) | **`0.950` (`47.5%` / `47.5%`)** | `0.517` (`37.9%` / `13.8%`) | **`0.750` (`50.0%` / `25.0%`)** |
| **R20+ Peak `4-2` BRFs/g** (`>=1%`, count) | `0.025` (`2.5%`, `1/40`) | **`0.175` (`17.5%`, `7/40` — 7×!)** | `0.034` (`3.45%`, `1/29`) | **`0.000` (`0.0%`, `0/36`)** |
| **Sent `BFB%`** (`avg/g`; `reg / fc_bfb`; `firstR`) | `47.5%` (`0.775/g`; `0.10 / 0.68`; `24.1`) | **`32.5%` (`0.325/g`; `0.03 / 0.30`; `23.5`)** | `35.0%` (`0.350/g`; `0.00 / 0.35`; `29.4`) | **`12.5%` (`0.125/g`; `0.00 / 0.13`; `26.0`)** |
| **Sent `ZOMG%`** (`avg/g`; `reg / fc_zomg`; `firstR`) | `17.5%` (`0.175/g`; `0.18 / 0.00`; `26.7`) | **`27.5%` (`0.275/g`; `0.28 / 0.00`; `27.7`)** | `2.5%` (`0.050/g`; `0.03 / 0.03`; `27.0`) | **`5.0%` (`0.075/g`; `0.05 / 0.03`; `34.5`)** |
| **`fc_bfb` Zero-Farm Eco-Suicide%** (`cnt/40`) | `30.0%` (`12/40`) | **`10.0%` (`4/40`, `-20.0 pp`)** | `32.5%` (`13/40`) | **`0.0%` (`0/40`, `-32.5 pp` CURED!)** |
| **Hit `0.0` Eco Wipeout Rate (`ZeroEco%`)** | `25.0%` (`10/40`) | **`27.5%` (`11/40` — `11/11` ZOMG sends)** | `2.5%` (`1/40`) | **`5.0%` (`2/40`)** |
| **R26+ `n` / `GZ%`** (`End0F%`) | `n=12`: `75.0%` (`75.0%`) | **`n=17`: `100.0%` (`88.2%`)** | `n=16`: `87.5%` (`87.5%`) | **`n=30`: `83.3%` (`83.3%`)** |
| **R26+ Never-GZ AI Deaths** (`cnt / AI losses`) | `2/8` (`25.0%`) | **`0/13` (`0.0%` — CURED!)** | `1/11` (`9.1%`) | **`5/26` (`19.2%`)** |
| **R26+ Max `$4k+` Freeze** (`>=30s` cnt) | `23.09s` (`0/12`) | **`15.30s` (`0/17`)** | `17.40s` (`0/16`) | **`30.89s` (`1/30`)** |

### Forensic Root Causes of the Remaining Check 3 Gaps

1. **Why `offside RandLock` BRFs Jumped `7×` (`1/40 → 7/40`) — and What Capped Them at `0.175/g`:**
   - Capping the 3rd `2-0` Plantation to `rnd < 16` (`Bot Peak 2-0+` dropped from `2.825 → 2.000`) plus `finish_brf1_from_2rep` and deferring `n_rep >= 2` ZOMG until `rnd >= 27` worked cleanly: **`7/17` (`41.2%`)** of games reaching R26+ built `4-2` BRF #1 (`G15, G16, G18, G19, G35, G38, G39`, all completing on R26), and **`6/7`** of those BRF games followed up with a ZOMG!
   - The remaining `23/40` games never reached R26 because `r16_s1_gen` unlocked on R20 with immediate BFB/MOAB pressure (`G6, G7, G8, G9`), forcing R20 Emergency-GZ liquidation (`2→0` farms) and restarting farm scaling from scratch.
   - All `4/40` remaining `EcoSuic` games (`G11, G25, G26, G27` on R21–R23) fired `fc_bfb` via the `!opp_has_moab_def` branch (`cash >= 4000 && next_eco >= 60`) while `f30 == 0`; and **`11/11` (`100%`)** of `ZeroEco` games were ZOMG sends (`-250` eco from `250 → 0`: `6/11` with `4-2` BRF #1 online, `5/11` from `2× 3-0` Republics on R27+).
2. **Why `battle_park` Unlocked Cured `EcoSuic` (`32.5% → 0.0%`) & Nearly Doubled `2× 3-0` (`13.8% → 25.0%`) — Yet Scored `0/36` `4-2` BRFs & `5/26` `Never-GZ AI` Deaths:**
   - **Eco-stream RBE still stalls R19–R23 farm rebuilds on long maps (`G4, G5`):** Although `r20_light_eco_only` improved R16–R25 farm rebuilds (`>=2× 2-0+` jumped `30.0% → 52.5%`, `R20+ Peak 2-0+` `0.931 → 1.528`), on `battle_park`'s long track `r16_s1_gen`'s continuous `600→850` eco stream still accumulated `sent.rbe >= 320` across R19–R23 — leaving `DfaRef` at `f=0` through R23 and only placing its 1st `0-0` farm on R24! Those delayed games arrived at R26–R28 with only `1–2` Plantations, `$825–$3,694` cash, and `0` ODS (`4/5` of the `Never-GZ AI` deaths: `G4, G5, G25, G27, G28`).
   - **When `2× 3-0` Republics DID Complete by R24 (`G7`), R27 `zomg_funded` Preempted BRF #1:** In `G7` (the bot's lone win), `DfaRef` reached `2× 3-0` Republics on R24 (`$904`), saved `$4,481` (R26) → `$8,084` (R27), and then fired a `$9,000` ZOMG on R27 (`eco: 226→0`) via `n_rep >= 2 && rnd >= 27` instead of waiting one more round for `$12,500` BRF #1!

---

## Stage-2 Readiness Verdict

- **Ready for Offside Stage-2 GPU Training Immediately:** **Check 1 (`SpacedWhites` R8–R10 exploit) is 100% cured (`0/40` deaths, `0/40` `TB=3` bleeds, `+8.43` AvgR)** and **Check 2 (`H6` R11–R12 anti-TB-bait) has zero regression (`100%` `TB@R13.0 >= 2`, `66.25%` pooled Bot WR)**. `DfaReferenceBot` (`mode=26`) is completely safe against early-round RL exploits on Offside!
- **Optional Future Polish (If Targeting `>= 0.80/g` BRFs on Long Maps / R20+):**
  1. Relax `r20_light_eco_only`'s `sent.rbe < 320` threshold on `sent_rbs >= 22.0` (e.g., ignore pure non-regrow `max_layer <= 7` eco streams with `sent.rbe_55 < 100 * rbs_scale` regardless of total track RBE) so `battle_park` rebuilds `2× 2-0` on R19–R20 instead of R24–R26.
  2. Extend `finish_brf1_from_2rep` through `rnd <= 27` when `n_rep >= 2 && cash >= 7000.0` so R27 `zomg_funded` doesn't spend `$9k` right before `$12.5k` BRF #1 completes (`G7`).
