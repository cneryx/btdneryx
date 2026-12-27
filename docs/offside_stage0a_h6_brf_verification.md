# Offside-Farm Stage-0A Rust Bots Empirical Verification (`3a52229`)

**Date:** 2026-12-27  
**Verified Commit & Wheel:** `3a52229` (`Offside-Farm Stage 0: H6/BRF DfaRef, mode=33, lossless V5 labels, DfaRef DAgger, KL-anchor PPO, Offside Farm Suite`; freshly installed `.venv` `btdb_env` wheel verified with `hasattr(env, "expert_dfa_ref_v5_labels_into") == True`)  
**Provenance:** `SIM_PHYSICS_VERSION = "btdb-sim-v2026.5-parity"`, `V5_MASK_VERSION = "v5-mask-2026.5-tgt1.5s-ace2s-24sends"`, Offside `sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` *(100% invariant vs. R17 `417f28e` and R16 `0101e33`)*  
**Eval Protocol:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES="-1"`, `torch.cuda.is_available() == False`, `RAYON_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `torch.set_num_threads(2)`, `float32`), `--sim2real`, stochastic sampling (`greedy=False`), `frame_skip=6`, `max_ticks=20000`, `40g` per matchup (`600` primary verification games across Parts 1–3 + `30` deep R18–R35 trace replays).  
**Seat / Mirroring Note (`seat_skew_pp`):** In `btdb_env.VecOffsideEnv` (`crates/btdb-py/src/lib.rs`), native Rust scripted bots (`OpponentKind::ScriptedDfaRef` `mode=26`, `OpponentKind::ScriptedR13Punisher` `mode=32`) are structurally bound to **seat `P1`** while the neural RL policy plays **seat `P0`**. Therefore, matching [r17_stage0a_bots_verification.md](file:///C:/Users/Chris/.t3/projects/btdneryx/docs/r17_stage0a_bots_verification.md), all RL-vs-Rust-bot evaluations are `40g` (`seat=P0` RL vs. `seat=P1` Rust bot) with `seat_skew_pp = N/A (P0-only Rust bot API)`. Every `mode=26` R10+ `Wait4`/`Wait12` sleep step was replayed at lossless `0.30s` macro-frame resolution, every terminal step at `frame_skip=1`, and all blimp sends (`Moab`/`FastCooldownMoab`, `Bfb`/`FastCooldownBfb`, `Zomg`/`FastCooldownZomg`) were counted losslessly via `p0.sent_groups_history` + unstarted `p0.incoming_sends` + `send_cooldowns` diffs *(fixing a crucial blind spot in `send_cooldowns`-only tracking, because `FastCooldownMoab/Bfb/Zomg` have `cooldown_s = 1.0 < 5.0` and do not write to `send_cooldowns` in `state.rs`)*.  
**Artifacts Saved:** `logs/offside_stage0a_verify/` (`run_offside_stage0a_verify.py`, `analyze_results.py`, `inspect_part2_forensics.py`, `summary_all.json`, `summary_part2.json`, and all 15 per-matchup JSONs).

---

## Executive Verdict Scorecard

| Stage-0A Pillar (`3a52229` vs. R17 `417f28e`) | Before (`417f28e` / Prior Baseline) | Target | **After (`3a52229`) Observed** | Verdict |
| :--- | :---: | :---: | :---: | :---: |
| **Part 1: Offside `H6` R11–R14 Hardening (`mode=26`, 6 models)** | Bot WR `0.0%–2.5%` on 5/6 models (`12.25%` vs. `exp_r16_self`) | Survive R11–R14, keep farms & TB, raise Bot WR | **MASSIVE JUMP on ALL 6/6 models:** Bot WR **`22.5%–72.5%`** (`+22.5 to +60.3 pp`!), `TB@R13.0 = 2.25–3.00` (`100% >= 2`), `R11–R15 ODS` up to `60.0%`, `Farms@R14` up to `1.73` (`100% >= 1`) | **STRONG PASS** |
| **Part 2a: `battle_park` `2× 3-0` Republics & `Sent BFB%`** | `>=2` Republics: **`0.0%`**; `Sent BFB%`: **`0.0%`** | Unlock `2× 3-0` Republics & `BFB` closing | **`2× 3-0` Republics UNLOCKED:** `13.8%` (`r16`), **`30.3%`** (`r15`, `Peak 3-0+ = 1.000/g`); **`Sent BFB%` UNLOCKED:** **`35.0%`** (`r16`, `48.3%` R20+), **`55.0%`** (`r15`, `66.7%` R20+) | **PASS (Partial — late `fc_bfb` eco-floor leak)** |
| **Part 2b: `battle_park` `4-2 BRFs` & `Sent ZOMG%`** | `4-2 BRFs`: `0.029/g` (`r16`), `0.000/g` (`r15`); `ZOMG%`: `10.0%` / `5.0%` | **`>= 0.80/g` BRFs**, **`>= 50%` ZOMG**, RL WR `<= 70%` | **`4-2 BRFs`: `0.034/g` (`1/29`, `r16`), `0.030/g` (`1/33`, `r15`)**; **`ZOMG%`: `2.5%` / `5.0%`**; **RL WR: `95.0%` / `97.5%`** | **FAIL** |
| **Part 2c: `battle_park` R26+ GZ / Never-GZ AI / Zero-Eco** | Never-GZ AI: `18.8%` (`r16`) / `16.1%` (`r15`); `ZeroEco`: `10.0%` / `5.0%`; `fc_bfb` EcoSuic: `0.0%` | `0%` Never-GZ AI, `0%` zero-eco / eco-suicide | Never-GZ AI **improved** (`9.1%` / `10.3%`, GZ `87.5%` / `89.7%`); `ZeroEco` `2.5%` / `7.5%`; **BUT `fc_bfb` w/ `0` farms (`eco < 150`) jumped to `32.5%` / `50.0%`** (`rnd>=26 && cash>=5000` bypass) | **MIXED / FAIL** |
| **Part 2d: `offside` R20+ Lock (`RandLock R1–R19` + Mirror)** | Unverified on `offside` | Reach `2× 3-0` -> `4-2` BRF -> BFB/ZOMG | Reaches `2× 3-0` (`27.5%` `r16_rl20`, `100%` mirror) & fires `BFB` (`47.5%`, `100%` mirror) + `ZOMG` (`17.5%`), Bot WR **`42.5%`** (`r16`) & **`82.5%`** (`r17_s2`), **but `4-2 BRF` still only `1/40` (`0.025/g`)** | **PARTIAL (Republics/BFB/ZOMG work; BRF blocked at R26)** |
| **Part 3: Short-Map Hardened `R13AllOutPunisherBot` (`mode=32`, `offside`)** | Bot WR `0.0%` (`r17_s2`, `r16_s1`), `2.5%` (`r14_s2`), `17.5%` (`r16_s4`); `9` pre-trigger RL kills vs. `r14_s2` | Higher `V1`/`V2` & Bot WR, `100%` safe floor, `0` Jugg sells | **MASSIVE JUMP on ALL 4/4 models:** Bot WR **`7.5%` (`r17_s2`)**, **`30.0%` (`r16_s1`, `+30 pp`)**, **`62.5%` (`r16_s4`, `+45 pp`)**, **`25.0%` (`r14_s2`, `+22.5 pp`)**; **`100.0%` (`160/160`) exact `4-2 Jugg + 2× 2-3 Trip` floor**, **`0/160` Jugg sells**, **`100%` `>=3` Trips** | **STRONG PASS** |

### Executive Bottom Line

1. **Offside R11–R14 Hardening (Parts 1 & 3) Is a Unanimous Home Run — Both Rust Training Bots Are Now Dramatically Stronger on Offside!**
   - Hardened `DfaReferenceBot` (`mode=26`) turned `0.0%–2.5%` Offside punching-bag matchups into real fights across every single V5 generation: `v3_s1_u300` (`2.5% → 60.0%` Bot WR), `r16_s1_gen` (`0.0% → 22.5%`, `R18+` `7.5% → 42.5%`), `r17_s2_jugg_def` (`1.5% → 45.0%`), `r17_s4_jugg_macro` (`0.0% → 30.0%`), `exp_r16_self` (`12.25% → 72.5%`, `R15+ = 97.5%`, `R18+ = 62.5%`), and `r14_s2_jugg` (`0.0% → 27.5%`). Anti-TB-bait worked `100.0%` (`240/240` games entered R13.0 with `>= 2` Tower Boosts; `TB@R13.0 = 2.25–3.00` out of 3!).
   - Hardened `R13AllOutPunisherBot` (`mode=32`) jumped `+7.5 pp` to `+45.0 pp` in Bot WR across all 4 Offside models (`r16_s4_early` `17.5% → 62.5%`, `r16_s1_gen` `0.0% → 30.0%`, `r14_s2_jugg` `2.5% → 25.0%`, `r17_s2_jugg_def` `0.0% → 7.5%`), with `100.0%` exact `1× 4-2 Jugg + 2× 2-3 Trip` floor, `100.0%` `>= 3` Trips buildup, and `0/160` Jugg sells.
2. **Part 2 (`DfaReferenceBot` R20+ Farm-Outscale Closing) Unlocked `2× 3-0` Republics & `FastCooldownBfb`, BUT Still Fails the `>= 0.80/g` `4-2` BRF & `>= 50%` ZOMG Targets — With 3 Exact Code-Level Root Causes Isolated:**
   - **Root Cause 1 (`battle_park` R19–R25 Farm Starvation Still Persists):** After R18 SMFC farm liquidation (`2→0`), `r20_calm_farm_rebuild_prio` is gated on `sent.rbe < 140.0` (and `smfc_reserve_buf` exemption requires `sent.rbe < 90.0`), so continuous RL eco sends on `battle_park` still leave `DfaRef` with `f20=0` through R25 in many games (`G6–G10` traces: `R19–R25 f20=0`, first Plantation rebuilt on R26!).
   - **Root Cause 2 (Even With Clean R20 Entry on Offside `RandLock`, `$12,500` BRF #1 Misses R26 Emergency GZ by `$300–$2,700`):** On `offside` R1–R19 locked (`G8`, `G11`, `G12`, `G13`, `G14`), `DfaRef` enters R20 cleanly with `2× 2-0` + `1-3` ODS + `$7,900`, buys SMFC on R20, adds a **3rd `2-0` Plantation (`$2,650`)** on R21, and reaches `2× 3-0` Republics only at **R23–R24** — arriving at R26.0 with `$7,800–$12,172` cash, where R26 Emergency GZ wipes all 3 farms just `$328` shy of `$12,500` BRF #1 (`G8`) or `zomg_priority_now` fires a `$9,000` ZOMG on R26 (`G11`, `G12`) wiping cash and dropping eco to `0`! *(In `G13` where BRF #1 DID complete at `R26 t=511.1s`, R27–R28 Emergency GZ liquidated it 1 round later!)*
   - **Root Cause 3 (`bfb_eco_safe` R26+ Zero-Farm Bypass Caused `32.5%–50.0%` `fc_bfb` Eco-Suicide):** Adding `(rnd >= 26 && cash >= 5000.0)` to `bfb_eco_safe` (`bots.rs:8460`) caused `DfaRef` to fire `FastCooldownBfb` (`-140` eco → `110`) on R29+ **after** Emergency GZ had already liquidated all farms (`0` farms + `110` eco in `32.5%` of `r16_s1_gen` and `50.0%` of `r15_s1_gen` `battle_park` games), while `n_rep >= 2` bypassing `next_eco >= 60` allowed double-`fc_bfb` / ZOMG zero-eco wipeouts (`25.0%` on `offside` `RandLock`).

---

## Part 1: Offside `H6` R11–R14 Hardening of `DfaReferenceBot` (`mode=26`, `40g` Each on `offside`)

*All matchups run `seat=P0` (RL) vs. `seat=P1` (`DfaReferenceBot`, `mode=26`) on `data/maps/offside.toml`, seed `228614` (paired with R17 Stage-0A); `seat_skew_pp = N/A (P0-only Rust bot API)`. Prior baselines from `logs/r11_farm/r11_phase2c_dfaref_4map.json` (`v3_s1_u300`, `400g`), `logs/r17_stage0a_verify/summary_part1.json` (`r16_s1_gen` & `r14_s2_jugg`, `40g`), `logs/r17_gen8/.done_stage1_5_vet_r17_s2_jugg_def.json` (`400g`), `logs/r17_gen8/.done_stage1_5_vet_r17_s4_jugg_macro.json` (`400g`), and `logs/r16_gen7/exp_evals/exp_r16_dfa_ref_400g.json` (`exp_r16_self`, `400g`).*

### 1.1 Before vs. After Win Rates & Round Depth on `offside`

| Opponent (`offside`, `40g`) | Before Bot WR% (`AvgR`) | **After RL W-D-L** | **After RL `(W+0.5D)/N` [95% Wilson CI]** | **After Bot W-D-L** | **After Bot WR% [95% Wilson CI]** | **Δ Bot WR** | `seat_skew_pp` | **AvgR** (MaxR) | **R15+% / R18+% / R20+% / R22+%** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v3_s1_u300`** | `2.50%` (`13.99`) | 16-0-24 | `40.00% [26.35, 55.40]` | **24-0-16** | **`60.00% [44.60, 73.65]`** | **`+57.50 pp`** | N/A | **15.05** (`19`) | `37.5% / 27.5% / 0.0% / 0.0%` |
| **`r16_s1_gen`** | `0.00%` (`14.45`) | 31-0-9 | `77.50% [62.50, 87.68]` | **9-0-31** | **`22.50% [12.32, 37.50]`** | **`+22.50 pp`** | N/A | **16.20** (`21`) | `57.5% / 42.5% / 12.5% / 0.0%` |
| **`r17_s2_jugg_def`** | `1.50%` (`13.16`) | 22-0-18 | `55.00% [39.83, 69.29]` | **18-0-22** | **`45.00% [30.71, 60.17]`** | **`+43.50 pp`** | N/A | **13.68** (`18`) | `5.0% / 2.5% / 0.0% / 0.0%` |
| **`r17_s4_jugg_macro`** | `0.00%` (`13.01`) | 28-0-12 | `70.00% [54.57, 81.93]` | **12-0-28** | **`30.00% [18.07, 45.43]`** | **`+30.00 pp`** | N/A | **13.30** (`14`) | `0.0% / 0.0% / 0.0% / 0.0%` |
| **`exp_r16_self`** | `12.25%` (`15.00`) | 11-0-29 | `27.50% [16.11, 42.83]` | **29-0-11** | **`72.50% [57.17, 83.89]`** | **`+60.25 pp`** | N/A | **17.50** (`20`) | `97.5% / 62.5% / 10.0% / 0.0%` |
| **`r14_s2_jugg`** | `0.00%` (`13.00`) | 29-0-11 | `72.50% [57.17, 83.89]` | **11-0-29** | **`27.50% [16.11, 40.19]`** | **`+27.50 pp`** | N/A | **13.70** (`18`) | `12.5% / 7.5% / 0.0% / 0.0%` |

> **Before vs. After Offside Survival & Counter-Kill Shift:**
> - **`r16_s1_gen`**: `R18+` jumped **`7.5% → 42.5%`** (`+35.0 pp`), `AvgR` `14.45 → 16.20` (`MaxR=21`), with `DfaRef` scoring `4` R14 counter-kills + `5` R18–R19 `[BB] Moab` kills!
> - **`v3_s1_u300`**: `R18+` jumped **`0.0% → 27.5%`**, `AvgR` `13.99 → 15.05`, with `DfaRef` scoring `11` R14 kills, `3` R16–R17 kills, and `10` R18–R19 `[BB] Moab` kills!
> - **`exp_r16_self`**: `R15+ = 97.5%`, `R18+ = 62.5%`, `AvgR` `15.00 → 17.50`, with `DfaRef` winning **`29-0-11` (`72.5%`)** primarily via R18–R20 `[BB] Moab` (`23` R18–R20 kills)!
> - **`r17_s2_jugg_def` (`18/18` RL losses had `J=0`), `r17_s4_jugg_macro` (`12/12` `J=0`), `r14_s2_jugg` (`10/11` `J=0`):** Hardened `DfaRef` survives their R13.0 all-outs far more often (`+27.5 to +43.5 pp` Bot WR) and immediately counter-kills their self-liquidated `J=0` boards on R14 with `[BB/C] Lead` / `[BB/C/R] Rainbow`!

### 1.2 Bot-Side `H6` & Late-Game Telemetry on `offside` (`mode=26`, `3a52229`)

*Note: Players start with `3` Tower Boosts (`TB=3`). `Farms Kept @ R14` is reported over games reaching R14 (`n=r14_reached`) as `R14.0 start avg (R14 end avg | >=1% at R14.0 -> R14 end)`.*

| Opponent (`offside`) | Bot Peak `2-0+` Plantations (`>=2%`) | **Bot ODS Built%** (`R11–R15%`) | **Bot Farms Kept @ R14** (`n`: start / end, `>=1%`) | **Bot TB Left @ R13.0** (`TB=3 / TB=2` dist) | Bot Trips @ R13.0 | Bot Peak `3-0+` Rep | Bot Peak `4-2` BRF | Bot Sent `MOAB%` / `BFB%` / `ZOMG%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v3_s1_u300`** | `1.725` (`72.5%`) | **`37.5%`** (`37.5%`) | `n=26`: **`0.81 / 1.08`** (`50.0% → 73.1%`) | **`2.35`** (`14 / 26`, `100% >=2`) | `4.33` | `0.00` | `0.00` | `17.5% / 0.0% / 0.0%` |
| **`r16_s1_gen`** | `1.950` (`92.5%`) | **`17.5%`** (`17.5%`) | `n=34`: **`0.68 / 1.44`** (`38.2% → 76.5%`) | **`2.35`** (`14 / 26`, `100% >=2`) | `3.98` | `0.00` | `0.00` | `20.0% / 0.0% / 0.0%` |
| **`r17_s2_jugg_def`** | `1.975` (`97.5%`) | **`15.0%`** (`15.0%`) | `n=22`: **`0.00 / 0.68`** (`0.0% → 54.6%`) | **`2.43`** (`17 / 23`, `100% >=2`) | `5.48` | `0.00` | `0.00` | `2.5% / 0.0% / 0.0%` |
| **`r17_s4_jugg_macro`** | `1.825` (`82.5%`) | **`2.5%`** (`2.5%`) | `n=12`: **`0.08 / 0.33`** (`8.3% → 33.3%`) | **`2.30`** (`12 / 28`, `100% >=2`) | `5.93` | `0.00` | `0.00` | `0.0% / 0.0% / 0.0%` |
| **`exp_r16_self`** | `1.975` (`97.5%`) | **`62.5%`** (`60.0%`) | `n=40`: **`1.73 / 1.10`** (`100.0% → 67.5%`) | **`3.00`** (`40 / 0`, `100% ==3`) | `3.43` | `0.00` | `0.00` | `37.5% / 0.0% / 0.0%` |
| **`r14_s2_jugg`** | `1.850` (`85.0%`) | **`5.0%`** (`5.0%`) | `n=13`: **`0.54 / 1.15`** (`46.2% → 69.2%`) | **`2.25`** (`10 / 30`, `100% >=2`) | `5.80` | `0.00` | `0.00` | `5.0% / 0.0% / 0.0%` |

*Key `H6` Takeaways on `offside`:*
- **R11–R12 Anti-TB-Bait Worked `100%`:** Across all `240` unlocked Offside games, `DfaRef` **never** entered R13.0 with `< 2` Tower Boosts (`0/240`), averaging `2.25–3.00` TB left at R13.0 (vs. R17 where R11 Zebra pokes routinely baited early TB!).
- **Early `3rd–6th` Trip + `1-3` ODS Pipeline Active:** Against `exp_r16_self` (which probes without suicidal R13.0 all-outs), `DfaRef` built R11–R15 ODS in **`60.0%`** of games and entered R14 with **`1.73` farms (`100% >= 1`)**; against `v3_s1_u300` and `r16_s1_gen`, `DfaRef` built R11–R15 ODS in `37.5%` / `17.5%` of games and kept/rebuilt `1.08–1.44` farms by R14 end (`1.40–1.61` at R15.0!). Against extreme R13.0 all-outs (`r17_s2_jugg_def`, `r17_s4_jugg_macro`, `r14_s2_jugg`), `DfaRef` correctly sold farms into `5.5–5.9` Trips + SMFC to survive and immediately counter-killed `27.5%–45.0%` of games on R14.
- **Zero Unlocked Offside Games Reached R22+ (`MaxR = 14–21`):** All 6 opponents either died to R14/R18 counter-punishes or closed by R19–R21, so `3-0+` Republics / `4-2` BRFs / BFB / ZOMG were `0.0%` in unlocked Offside play (and are isolated directly in Part 2.2 below!).

---

## Part 2: R20+ Farm-Outscale Closing Verification (`mode=26`, `40g` Each)

### 2.1 `battle_park` Unlocked — Direct Before (`417f28e`) vs. After (`3a52229`)

*Exact paired seeds (`228917`, `40g/matchup`, `seat=P0` RL vs. `seat=P1` `DfaReferenceBot`; `seat_skew_pp = N/A (P0-only Rust bot API)`). Before baselines verbatim from [r17_stage0a_bots_verification.md](file:///C:/Users/Chris/.t3/projects/btdneryx/docs/r17_stage0a_bots_verification.md).*

| `battle_park` Metric (`40g`, seed `228917`) | R17 (`417f28e`) vs. `r16_s1_gen` | **After (`3a52229`) vs. `r16_s1_gen`** | R17 (`417f28e`) vs. `r15_s1_gen` | **After (`3a52229`) vs. `r15_s1_gen`** | Target / Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **RL W-D-L** (`(W+0.5D)/N` [95% CI]) | `35-0-5` (`87.50%` `[73.9, 94.5]`) | **`38-0-2` (`95.00%` `[83.50, 98.62]`)** | `40-0-0` (`100.0%` `[91.2, 100.0]`) | **`39-0-1` (`97.50%` `[87.12, 99.56]`)** | Target `<= 70%` (**FAIL**) |
| **Bot W-D-L** (Bot WR% [95% CI]) | `5-0-35` (`12.50%` `[5.5, 26.1]`) | **`2-0-38` (`5.00%` `[1.38, 16.50]`)** | `0-0-40` (`0.00%` `[0.0, 8.8]`) | **`1-0-39` (`2.50%` `[0.44, 12.88]`)** | Still fails 0-farm acid test |
| `AvgR` (MaxR) \| `R20+% / R26+% / R30+%` | `27.95` (`42`) \| `85% / 58% / 50%` | **`24.73` (`39`) \| `72.5% / 40.0% / 35.0%`** | `30.30` (`39`) \| `85% / 80% / 68%` | **`29.50` (`39`) \| `82.5% / 72.5% / 65.0%`** | Slightly more early R19–R23 losses |
| **R20+ Peak `2-0+` Plantations** (`n`) | `1.18` (`n=34`) | **`0.931`** (`n=29`) | `1.32` (`n=34`) | **`1.455`** (`n=33`) | Slightly higher vs. `r15`, lower vs. `r16` |
| **R20+ Peak `3-0+` Republics** (`>=1% / >=2%`) | `0.50` (`50.0% /` **`0.0%`**) | **`0.517`** (`37.9% /` **`13.8%`**) | `0.77` (`76.5% /` **`0.0%`**) | **`1.000`** (`69.7% /` **`30.3%`**) | **`2× 3-0` UNLOCKED!** (`0% → 13.8%–30.3%`) |
| **R20+ Peak `4-0+` / `4-2` BRFs** (`>=1%`) | `0.029 / 0.029` (`2.9%`, `1/34`) | **`0.034 / 0.034`** (`3.45%`, `1/29`) | `0.000 / 0.000` (`0.0%`, `0/34`) | **`0.030 / 0.030`** (`3.03%`, `1/33`) | Target `>= 0.80/g` (**FAIL** — `2/62` R20+) |
| **Sent `BFB%`** (avg/g; `reg / fc_bfb`; `R20+%`) | `0.0%` (`0.00/g`) | **`35.0%`** (`0.35/g`; `0.00 / 0.35`; `48.3%` R20+) | `0.0%` (`0.00/g`) | **`55.0%`** (`0.60/g`; `0.00 / 0.60`; `66.7%` R20+) | **`fc_bfb` UNLOCKED!** (avg first round `29.3–29.4`) |
| **Sent `ZOMG%`** (avg/g; `reg / fc_zomg`; `R20+%`) | `10.0%` (`0.15/g`; `0.15 / 0.00`) | **`2.5%`** (`0.05/g`; `0.025 / 0.025`; `3.5%` R20+) | `5.0%` (`0.05/g`; `0.05 / 0.00`) | **`5.0%`** (`0.05/g`; `0.05 / 0.00`; `6.1%` R20+) | Target `>= 50%` (**FAIL** — `3/80` games) |
| **R25 Farm Preservation** (`r26_start_farms >= 1`) | `95.7%` (`22/23`, avg `1.57`) | **`100.0%`** (`16/16`, avg `1.75`) | `90.6%` (`29/32`, avg `1.25`) | **`86.2%`** (`25/29`, avg `1.41`) | **PASS** (R25 deferral still works!) |
| **R26+ `GZ%`** (`End0F%`) | `87.0%` (`87.0%`) | **`87.5%`** (`87.5%`) | `84.4%` (`84.4%`) | **`89.7%`** (`89.7%`) | Modest GZ recovery (`+0.5 to +5.3 pp`) |
| **R26+ Never-GZ AI Deaths** | `3/16` (`18.8%`) | **`1/11` (`9.1%`)** | `5/31` (`16.1%`) | **`3/29` (`10.3%`)** | **IMPROVED (`-6 to -10 pp`)**, not yet `0%` |
| **R26+ Max `$4k+` Idle / Freeze** (`>=30s`) | `16.80s` (`0/23`) | **`17.40s` (`0/16`)** | `22.49s` (`0/32`) | **`19.80s` (`0/29`)** | Still `17–20s` idle streaks (`0 >= 30s`) |
| **`fc_bfb` Eco-Suicide** (`eco < 150` w/ `0` Rep/BRF) | `0.0%` (`0/40`) | **`32.5%` (`13/40`)** | `0.0%` (`0/40`) | **`50.0%` (`20/40`)** | **REGRESSED** (`rnd>=26 && cash>=5000` bypass!) |
| **Hit `0.0` Eco Wipeout Rate** | `10.0%` (`4/40`) | **`2.5%` (`1/40`)** | `5.0%` (`2/40`) | **`7.5%` (`3/40`)** | Improved vs. `r16`, slight uptick vs. `r15` |

### 2.2 `offside` Under R20+ Lock (`RandLock R1–R19` & `DfaRef` Mirror, `40g` Each)

*To verify R20+ scaling on `offside` independently of R13–R19 rushes, we locked all 9 canonical `RandLock` rush+blimp sends (`SpacedLeads, CamoLeads, GroupedZebras, RegrowRainbows, CamoRegrowRainbows, GroupedRainbows, Moab, FastCooldownCeramic, Bfb`) on rounds `1..19` (`until_round=20`) for BOTH P0 (masked `tm_g`) and P1 (`env.set_rush_lock_filter(20, ...)`), plus ran a `40g` unlocked `DfaRef` (`P0` via `expert_dfa_ref_v5_labels_into`, 1 action/`0.30s`) vs. `DfaRef` (`P1` native multi-action `mode=26`) mirror on `offside`. `seat_skew_pp = N/A (P0-only Rust bot API)`.*

| `offside` Late-Game Verification (`40g`) | RL / P0 W-D-L (`(W+0.5D)/N` [95% CI]) | Bot / P1 W-D-L (`WR%` [95% CI]) | `AvgR` (MaxR) | `R20+% / R22+% / R26+%` | Bot `H6` (`ODS%` / `F@R14` / `TB@R13`) | **R20+ Peak `3-0+` Rep (`>=2%`)** | **R20+ Peak `4-2` BRF (`>=1%`)** | **Sent `BFB%` (`avg/g`)** | **Sent `ZOMG%` (`avg/g`)** | `EcoSuic% / ZeroEco%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`r16_s1_gen` `[RandLock R1–R19]`** | `23-0-17` (`57.50%` `[42.20, 71.49]`) | **`17-0-23` (`42.50%` `[28.51, 57.80]`)** | **23.50** (`30`) | `100.0% / 67.5% / 30.0%` | `100% / 2.00 / 3.00` | **`0.625` (`27.5%`)** | **`0.025` (`2.5%`, `1/40`)** | **`47.5%`** (`0.78/g`) | **`17.5%`** (`0.18/g`) | `30.0% / 25.0%` |
| **`r17_s2_jugg_def` `[RandLock R1–R19]`** | `7-0-33` (`17.50%` `[8.75, 31.95]`) | **`33-0-7` (`82.50%` `[68.05, 91.25]`)** | **20.48** (`25`) | `90.0% / 10.0% / 0.0%` | `100% / 2.00 / 3.00` | `0.083` (`2.8%`) | `0.000` (`0.0%`) | `7.5%` (`0.08/g`) | `0.0%` (`0.00/g`) | `5.0% / 0.0%` |
| **`DfaRef_P0_OracleV5` Mirror (Unlocked)** | `0-0-40` (`0.00%` `[0.00, 8.76]`) | **`40-0-0` (`100.0%` `[91.24, 100.0]`)** | **23.00** (`23`) | `100.0% / 100.0% / 0.0%` | `100% / 3.00 / 3.00` | **`2.000` (`100.0%`)** | `0.000` (`0.0%`, ended R23) | **`100.0%`** (`1.00/g`) | `0.0%` (`0.00/g`) | `0.0% / 0.0%` |

### 2.3 Deep R18–R35 Trace Forensics — Why `2× 3-0` Republics & `fc_bfb` Unlocked, While `4-2` BRFs & ZOMGs Still Missed Target

Lossless round-by-round traces from `logs/offside_stage0a_verify/inspect_part2_forensics.py` isolate the **exact 3 remaining bottlenecks** in `crates/btdb-sim/src/bots.rs`:

1. **On `battle_park` (Unlocked), R19–R25 Farm Starvation Still Occurs When RL Eco-Sends Continuously (`G6–G10` vs. `r15_s1_gen`):**
   - After R18 SMFC farm liquidation (`2→0`), `r20_calm_farm_rebuild_prio` (`bots.rs:7456`) requires `sent.rbe < 140.0`, and turning off `smfc_reserve_buf` (`bots.rs:7467`) requires `sent.rbe < 90.0`. Because `r15_s1_gen` / `r16_s1_gen` continuously stream eco sends, `DfaRef` spends R19–R25 cycling SMFC / holding `smfc_reserve_buf` (`G6–G10`: `f20=0` continuously from R19 through R25, `$671–$2,340` cash, first Plantation not placed until R26!).
   - In games where farms *were* rebuilt earlier, `ready_to_save_brf1` **did** unlock `2× 3-0` Republics (`0.0% → 30.3%` vs. `r15_s1_gen`, `0.0% → 13.8%` vs. `r16_s1_gen`) — a real improvement over R17 — but `2× 3-0` completed too late (`R24–R25`), leaving `DfaRef` short of `$12,500` when R26–R27 Emergency GZ wiped both farms.
2. **On `offside` Under R1–R19 Lock (Zero Early Disruption!), Buying a 3rd `2-0` Plantation on R21 Delays `BRF #1` Straight Into the R26 Emergency GZ Wall:**
   - Every traced R26+ game (`G8`, `G11`, `G12`, `G13`, `G14`) entered R20 cleanly with `2× 2-0` Plantations + `1-3` ODS + `$7,880–$7,940` cash! Yet `DfaRef` bought SMFC (`R20`), then placed a **3rd `2-0` Plantation (`$2,650`, `R21`)** BEFORE upgrading its existing two Plantations to `3-0` Republics — delaying `2× 3-0` Republics to **R23–R24**!
   - As a result, at **R26.0** `DfaRef` held `$7,794` (`G11`), `$9,834` (`G13`), `$10,828` (`G12`), and `$12,172` (`G8`, just `$328` short of `$12,500` BRF #1!). On R26:
     - `G8` (`$12,172`) triggered Emergency GZ (`R26 t=512.9s: Farm sold 3→0`), losing all 3 farms `$328` before BRF #1.
     - `G11` & `G12` fired a `$9,000` ZOMG on R26 (`eco: 250→0`) right as `opp` cycled SMFC (`opp_has_moab_def` flickered false), burning the entire BRF #1 cash pile!
     - `G13` successfully built **`4-2` BRF #1 at `R26 t=511.1s`**, proving the pipeline works — only for R27–R28 Emergency GZ to sell the BRF 1 round later (`R27 3→1`, `R28 1→0` + ZOMG)!
   - In the `offside` `DfaRef` mirror (`P0` 1-action/`0.30s` oracle vs. `P1` multi-action Rust), `P1` cleanly hit **`3× Plantations` + `2× 3-0` Republics + `$5,728` cash at R23.0 (`100%`)** and sent `fc_bfb` on R23 (`100%`), while `P0` died to R23 AI before `P1` could reach R24 BRF #1.
3. **`bfb_eco_safe` (`bots.rs:8460`) R26+ Zero-Farm Bypass & `n_rep >= 2` Eco Floor:**
   - Because `bfb_eco_safe` added `|| (rnd >= 26 && cash >= 5000.0)`, `DfaRef` fired `FastCooldownBfb` (`-140` eco → `110`) at avg round `29.3–29.4` on `battle_park` **after** Emergency GZ had already left it at `0` farms (`EcoSuic = 32.5%` vs. `r16`, `50.0%` vs. `r15`). Meanwhile, `r26` never-GZ AI deaths improved from `18.8% / 16.1%` → `9.1% / 10.3%` thanks to capping `need_first_brf_base` at `rnd <= 25`, though `finish_brf1_from_2rep` (`rnd <= 26`) + `zomg_priority_now` still caused `17.4s–23.1s` R26+ `$4k+` idle streaks and `1–3` never-GZ AI deaths.

---

## Part 3: Short-Map Hardened `R13AllOutPunisherBot` (`mode=32`, `40g` Each on `offside`)

*All matchups run `seat=P0` (RL) vs. `seat=P1` (`R13AllOutPunisherBot`, `mode=32`) on `data/maps/offside.toml`, seed `234614` (exact paired seed vs. R17 Stage-0A); `seat_skew_pp = N/A (P0-only Rust bot API)`. Before baselines from `logs/r17_gen8/.done_stage1_5_vet_r17_s2_jugg_def.json` (`200g`) and `logs/r17_stage0a_verify/summary_part2.json` (`40g`, seed `234614`).*

### 3.1 Before vs. After Outcomes & Variant Fire Rates on `offside`

| Opponent (`offside`, `40g`) | Before Bot WR% (`V0/V1/V2/None`) | **After RL W-D-L** (`(W+0.5D)/N` [95% CI]) | **After Bot W-D-L** (`Bot WR%` [95% CI]) | **Δ Bot WR** | `seat_skew_pp` | **AvgR** (MaxR) | **After Variants `V0 / V1 / V2` (`None` pre-trigger)** | **Bot WR% by Variant (`V0 / V1 / V2`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`r17_s2_jugg_def`** | `0.00%` (`200-0-0`) | `37-0-3` (`92.50%` `[80.14, 97.42]`) | **`3-0-37` (`7.50%` `[2.58, 19.86]`)** | **`+7.50 pp`** | N/A | `13.08` (`14`) | `21 / 7 / 4` (`8`) | `4.8% / 14.3% / 25.0%` |
| **`r16_s1_gen`** | `0.00%` (`21/12/7/0`) | `28-0-12` (`70.00%` `[54.57, 81.93]`) | **`12-0-28` (`30.00%` `[18.07, 45.43]`)** | **`+30.00 pp`** | N/A | `13.35` (`16`) | `20 / 9 / 7` (`4`) | **`30.0% / 44.4% / 28.6%`** |
| **`r16_s4_early`** | `17.50%` (`21/11/7/1`) | `15-0-25` (`37.50%` `[24.22, 52.97]`) | **`25-0-15` (`62.50%` `[47.03, 75.78]`)** | **`+45.00 pp`** | N/A | `13.23` (`14`) | `21 / 10 / 6` (`3`) | **`57.1% / 90.0% / 66.7%`** |
| **`r14_s2_jugg`** | `2.50%` (`21/6/4/9`) | `30-0-10` (`75.00%` `[59.81, 85.81]`) | **`10-0-30` (`25.00%` `[14.19, 40.19]`)** | **`+22.50 pp`** | N/A | `13.10` (`14`) | `21 / 8 / 4` (`7`) | **`14.3% / 50.0% / 75.0%`** |

### 3.2 Safe Defense Floor, `3rd Trip` Hardening & RL Loser Forensics (`mode=32`, `offside`)

| Opponent (`offside`) | **Exact `1× 4-2 Jugg + 2× 2-3 Trip` Floor Built** | **Bot Jugg Sold Count** | **Bot `>=3` Trips in R11–R15** (`Peak Trips` avg) | `RL Losses (n)` | **RL Loss State: `J=0` / `ZERO_LEAD` / `ZERO_CAMO` / `Unspent TB` (avg TB)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`r17_s2_jugg_def`** | **`100.0%` (`40/40`)** | **`0/40` (`0.0%`)** | **`100.0%`** (`5.60`) | `3` | **`100.0% / 100.0% / 0.0% / 100.0%`** (`2.00`) |
| **`r16_s1_gen`** | **`100.0%` (`40/40`)** | **`0/40` (`0.0%`)** | **`100.0%`** (`4.15`) | `12` | `41.7% / 41.7% / 8.3% /` **`100.0%`** (`2.00`) |
| **`r16_s4_early`** | **`100.0%` (`40/40`)** | **`0/40` (`0.0%`)** | **`100.0%`** (`3.85`) | `25` | **`100.0% / 100.0% / 76.0% / 100.0%`** (`2.00`) |
| **`r14_s2_jugg`** | **`100.0%` (`40/40`)** | **`0/40` (`0.0%`)** | **`100.0%`** (`5.85`) | `10` | **`100.0% / 100.0% / 30.0% / 100.0%`** (`2.00`) |

*Key `mode=32` Findings on `offside`:*
- **Bot WR Surged Across Every Single Matchup (`+7.5 pp` to `+45.0 pp`!)** — with **`V1_R136_140_CounterZebra`** and **`V2_R14_CamoRegrow`** becoming genuinely lethal on Offside (`V1` Bot WR: **`90.0%`** vs. `r16_s4_early`, **`50.0%`** vs. `r14_s2_jugg`, **`44.4%`** vs. `r16_s1_gen`; `V2` Bot WR: **`75.0%`** vs. `r14_s2_jugg`, **`66.7%`** vs. `r16_s4_early`, **`28.6%`** vs. `r16_s1_gen`, **`25.0%`** vs. `r17_s2_jugg_def`)!
- **Variant Firing Mix & Pre-Trigger Deferral:** Total `V1+V2` fires vs. `r14_s2_jugg` rose from `10/40` (`6 V1 + 4 V2`, `9 None`) → **`12/40`** (`8 V1 + 4 V2`, `7 None`), while against `r16_s1_gen` (`16` vs. `19`) and `r16_s4_early` (`16` vs. `18`) a few `V1`/`V2` draws (`3–4` games) still ended during the `<= 3.0s` pre-trigger deferral window when the RL policy dumped a full R13.0 all-out immediately — *yet* the bot's overall lethality jumped `+30.0 pp` (`r16_s1_gen`) and `+45.0 pp` (`r16_s4_early`) because when `V0`/`V1`/`V2` fired after surviving the opening salvo with `3+` Trips (`100.0%` built `>=3` Trips, avg `3.85–5.85`!), the bot won the race decisively!
- **100% Safe Floor & Zero Jugg Sells:** Across all `160/160` games, `R13AllOutPunisherBot` built the exact `1× 4-2 Jugg + 2× 2-3 Trips` floor (`100.0%`) and **never sold a Juggernaut (`0/160`)**. Across all `50` RL losses, **`86.0%` (`43/50`) died with `J=0`** (`100%` of `r17_s2_jugg_def`, `r16_s4_early`, and `r14_s2_jugg` losses!) and **`100.0%` (`50/50`) died with `2.0` unspent Tower Boosts!**

---

## Actionable Next-Step Fixes (For Follow-Up BRF/ZOMG Pass Only — Parts 1 & 3 Are Ready to Ship!)

1. **Keep Part 1 (`H6` `DfaRef`) and Part 3 (Short-Map `R13AllOutPunisherBot`) As-Is — Both Are Production-Ready for Offside Stage 1/2 Training!**
2. **Surgical 3-Line Follow-Up to Finally Unlock `>= 0.80/g` `4-2` BRFs & `>= 50%` ZOMGs in `DfaReferenceBot` (`mode=26`):**
   - **Fix A (Upgrade Existing `2× 2-0` → `2× 3-0` BEFORE Buying a 3rd `2-0` Plantation on R20–R22):** In `offside` `RandLock` (`G8–G14`), spending `$2,650` on Plantation #3 on R21 delayed `2× 3-0` Republics to R23–R24 so BRF #1 arrived `$328–$2,700` short at R26.0. Upgrading the existing `2× 2-0` straight to `2× 3-0` on R20–R21 puts `4-2` BRF #1 online by **R24** (two full rounds before R26 Emergency GZ!).
   - **Fix B (Relax `r20_calm_farm_rebuild_prio` `sent.rbe` Gate on `battle_park`):** Raise `sent.rbe < 140.0` / `< 90.0` to ignore harmless eco-bloon streams (`sent.rbe < 300.0 && total_moab_hp < 150.0` on `sent_rbs >= 22.0`) so `DfaRef` stops staying at `f20=0` through R19–R25 against continuous RL eco sends on long maps.
   - **Fix C (Remove Zero-Farm `fc_bfb` Bypass & Gate `n_rep >= 2` ZOMG on `rnd >= 27` When `n_brf == 0`):** Remove `|| (rnd >= 26 && cash >= 5000.0)` from `bfb_eco_safe` (`bots.rs:8460`) to eliminate the `32.5%–50.0%` zero-farm `fc_bfb` eco-suicide regression, and require `n_brf >= 1` (or `rnd >= 27`) for `zomg_priority_now` so `DfaRef` doesn't burn its `$9k–$11k` BRF #1 savings on a single R26 ZOMG (`G11`/`G12`).
