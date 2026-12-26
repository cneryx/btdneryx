# R14 Stage-0D Hardened `DfaReferenceBot` Empirical Verification (`2c9e52a`)

**Date:** 2026-12-26  
**Verified Commit:** `2c9e52a` (`R14 Stage 0: ... DfaRef R18 SMFC guard`, `btdb_env` freshly compiled with Stage-0D changes)  
**Provenance:** `SIM_PHYSICS_VERSION = "btdb-sim-v2026.5-parity"`, `V5_MASK_VERSION = "v5-mask-2026.5-tgt1.5s-ace2s-24sends"`, `sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`  
**Eval Protocol:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `RAYON_NUM_THREADS=4`), `40` games/map (`320` total games), `seat=P0` vs native Rust `DfaReferenceBot` (`bot_mode=26`) as `P1`, `--sim2real`, stochastic sampling (`greedy=False`), `frame_skip=6`, `max_ticks=20000`, canonical seed `202614` (`+ 26000 + m_idx * 101`).  
**Subjects Tested:**
- `r13_s1_gen` (`checkpoints_r13_orthogonal/r13_s1_gen/latest.pt`, strongest R13 generalist neural policy)
- `r12_s2` (`checkpoints_r12_qre_psro/psro/v5_psro_g1_s2/latest.pt`, R12 QRE-PSRO anchor)

---

## Executive Verdict

1. **Stage 0D COMPLETELY broke the Pre-Stage-0D `R18` `DfaReferenceBot` death wall on medium & long maps — turning `DfaReferenceBot` from an easy target into a lethal R18–R20+ wall:**
   - Against our strongest R13 policy (`r13_s1_gen`), WR collapsed by **`-85.0 pp`** on `concrete_alley` (`90.0% → 5.00% [1.4, 16.5]`, `2-0-38`), dropped to **`25.00% [14.2, 40.2]`** (`10-0-30`) on `water_hazard`, and collapsed by **`-96.0 pp`** to **`0.00% [0.0, 8.8]`** (`0-0-40`) on strictly held-out `battle_park`!
   - Against `r12_s2`, `DfaReferenceBot` similarly crushed medium/long maps: **`22.50%`** (`9-0-31`) on `concrete_alley`, **`65.00%`** (`26-0-14`) on `water_hazard`, and **`12.50%`** (`5-0-35`, `R20+ = 27.5%`, `MaxR = 31`) on held-out `battle_park`.
2. **Offside `75%` Vetting Gate — PASS (with strong margin):**
   - On `offside`, `r13_s1_gen` moved only modestly from `100.0%` to **`92.50% [80.1, 97.4]`** (`37-0-3`, `AvgR 15.88`, `R18+ 42.5%`, `Sent MOAB 42.5%`). Even its 95% Wilson lower bound (`80.14%`) stays comfortably above the `75%` vetting gate. `r12_s2` also stays above the gate at **`82.50% [68.0, 91.2]`** (`33-0-7`).
3. **Did Stage 0D force `R20+` BFBs against `r13_s1_gen`? YES when `r13_s1_gen` survives R19 (`2/2 = 100%` conditional BFB rate on `battle_park`), but `95%` of `r13_s1_gen` games end early at R18–R19 due to self-liquidation:**
   - On `battle_park`, `R18+%` hit **`100.0%`**, `AvgR` rose `+1.09` (`17.98 → 19.07`, `MaxR = 24`), `R20+%` rose from `0.0% → 5.0%` (`2/40`), `R22+%` rose to `2.5%`, and **`Sent BFB%` rose from `0.0% → 5.0%` (`2/40`, i.e., `100%` of R20+ games!)** — verifying that Stage 0D's Priority 5 BFB-before-FC-MOAB fix fires cleanly once games cross R20.
   - The reason `95%` (`38/40`) of `r13_s1_gen`'s `battle_park` games still terminate on R18–R19 is **no longer `DfaReferenceBot` dying** — it is **`r13_s1_gen` dying**! Trained against pre-Stage-0D bots, `r13_s1_gen` liquidates its own Juggernaut and defense on R18–R19 (`ZERO_LEAD` at death in `39/40` `battle_park`, `35/38` `concrete_alley`, and `29/30` `water_hazard` losses!) to fund an all-out rush that Stage-0D `DfaReferenceBot` now cleanly absorbs with `2× Jugg + 4× Trip + 1× SMFC`.
4. **Residual R15 Opportunity in `DfaReferenceBot` (`F3+ = 0.00`, `ODS = 0.00–0.17`, `0.0%` BFB vs `r12_s2` despite `27.5%` R20+):**
   - Because `r13_s1_gen` and `r12_s2` apply continuous R13–R18 Zebra/Rainbow pressure with `0` upgraded farms, `DfaReferenceBot` liquidates its `2× 2-0` Plantations for R13–R17 SMFC defense and never rebuilds farms (`Max 3-0 = 0.00`, `Max 4-0 = 0.00` across all 320 games). On `battle_park` vs `r12_s2`, even in `11/40` (`27.5%`) R20+ games (`MaxR = 31`), `DfaReferenceBot` sits at `0` Farms and `250` eco, starving the `$3,500` (`$2,500 + $1,000` SMFC float) cash bar required to launch a R20 BFB (`Sent BFB% = 0.0%`).

---

## 1. Match Outcomes & Game-Length Distribution vs. Pre-Stage-0D Wave-2 Baseline

### 1.1 `r13_s1_gen` vs. Pre-Stage-0D Wave-2 Baseline (Reviewer #3)

| Map | Split | Pre-0D WR% | **Post-0D W-D-L** | **Post-0D WR% [95% Wilson CI]** | Δ WR | Pre-0D AvgR | **Post-0D AvgR** | **MaxR** | **R18+%** | Pre-0D R20+% | **Post-0D R20+%** | **R22+%** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `offside` | In-pool | `100.0%` | **37-0-3** | **92.50% [80.1, 97.4]** *(PASS `>=75%`)* | `-7.5 pp` | `15.28` | **15.88** | `19` | `42.5%` | `0.0%` | **0.0%** | `0.0%` |
| `concrete_alley` | In-pool | `90.0%` | **2-0-38** | **5.00% [1.4, 16.5]** | **`-85.0 pp`** | `17.70` | **18.88** | `20` | `97.5%` | `0.0%` | **2.5%** | `0.0%` |
| `water_hazard` | In-pool | — | **10-0-30** | **25.00% [14.2, 40.2]** | — | — | **18.48** | `19` | `97.5%` | — | **0.0%** | `0.0%` |
| **`battle_park`** | **Held-out** | `96.0%` | **0-0-40** | **0.00% [0.0, 8.8]** | **`-96.0 pp`** | `17.98` | **19.07** | **`24`** | **`100.0%`** | `0.0%` | **5.0%** | **2.5%** |

### 1.2 `r12_s2` (R12 QRE-PSRO Anchor) — Post-Stage-0D (`2c9e52a`)

| Map | Split | **Post-0D W-D-L** | **Post-0D WR% [95% Wilson CI]** | **AvgR** | **MedR** | **MaxR** | **R18+%** | **R20+%** | **R22+%** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `offside` | In-pool | **33-0-7** | **82.50% [68.0, 91.2]** *(PASS `>=75%`)* | `16.85` | `18.0` | `19` | `57.5%` | `0.0%` | `0.0%` |
| `concrete_alley` | In-pool | **9-0-31** | **22.50% [12.3, 37.5]** | `17.45` | `18.0` | `20` | `57.5%` | `2.5%` | `0.0%` |
| `water_hazard` | In-pool | **26-0-14** | **65.00% [49.5, 77.9]** | `17.70` | `18.0` | `20` | `70.0%` | `5.0%` | `0.0%` |
| **`battle_park`** | **Held-out** | **5-0-35** | **12.50% [5.5, 26.1]** | `18.55` | `19.0` | **`31`** | `70.0%` | **`27.5%`** | **`7.5%`** |

> **Round Histograms (`W` / `L` split):**
> - `r13_s1_gen`:
>   - `offside`: Wins `{R13:2, R14:17, R15:3, R16:1, R18:13, R19:1}` | Losses `{R19:3}`
>   - `concrete_alley`: Wins `{R14:1, R19:1}` | Losses `{R18:1, R19:36, R20:1}`
>   - `water_hazard`: Wins `{R16:1, R18:1, R19:8}` | Losses `{R18:17, R19:13}`
>   - `battle_park`: Wins `{}` | Losses `{R18:4, R19:34, R21:1, R24:1}`
> - `r12_s2`:
>   - `offside`: Wins `{R13:1, R14:6, R15:6, R16:3, R17:1, R18:12, R19:4}` | Losses `{R18:3, R19:4}`
>   - `concrete_alley`: Wins `{R14:1, R15:1, R16:2, R17:2, R19:3}` | Losses `{R16:9, R17:2, R18:13, R19:6, R20:1}`
>   - `water_hazard`: Wins `{R14:2, R15:2, R16:1, R17:4, R18:9, R19:6, R20:2}` | Losses `{R16:1, R17:2, R18:9, R19:2}`
>   - `battle_park`: Wins `{R13:2, R17:1, R18:1, R25:1}` | Losses `{R14:2, R15:1, R16:4, R17:2, R18:6, R19:10, R20:6, R21:2, R24:1, R31:1}`

---

## 2. Exact `DfaReferenceBot` Board & Blimp-Send Telemetry (P1)

All board counts are **exact per-game simultaneous peak counts** (average/game; `% >= 1` shown in parentheses where informative). Blimp sends track both cooldown transitions and live sent blimps on P0's track (exact, including FastCooldown variants).

### 2.1 `DfaReferenceBot` Telemetry vs. `r13_s1_gen`

| Map | Max Farms (`2-0` / `3-0` / `4-0`) | `Jugg` (`>=2%`) | `Trip` | `SMFC` (`>=1%`) | `ODS` (`>=1%`) | `GZ` (`>=1%`) | **Sent MOAB%** (avg/g) | **Sent BFB%** (avg/g) | **Sent ZOMG%** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `offside` | `2.00 / 0.00 / 0.00` | `1.45` (`45.0%`) | `3.02` | `0.97` (`97.5%`) | `0.00` (`0.0%`) | `0.00` (`0.0%`) | **42.5%** (`0.45`) | `0.0%` (`0.00`) | `0.0%` |
| `concrete_alley` | `2.00 / 0.00 / 0.00` | `1.98` (`97.5%`) | `3.88` | `1.00` (`100.0%`) | `0.00` (`0.0%`) | `0.00` (`0.0%`) | **10.0%** (`0.10`) | `0.0%` (`0.00`) | `0.0%` |
| `water_hazard` | `2.05 / 0.00 / 0.00` | `2.00` (`100.0%`) | `4.00` | `1.00` (`100.0%`) | `0.00` (`0.0%`) | `0.00` (`0.0%`) | **37.5%** (`0.38`) | `0.0%` (`0.00`) | `0.0%` |
| **`battle_park`** | `2.00 / 0.00 / 0.00` | **`2.00` (`100.0%`)** | **`4.00`** | **`1.00` (`100.0%`)** | `0.00` (`0.0%`) | `0.00` (`0.0%`) | **20.0%** (`0.23`) | **`5.0%`** (`0.05`)* | `0.0%` |

*\*Pre-Stage-0D Wave-2 baseline on `battle_park` was `BFB = 0.0%` (`R20+ = 0.0%`). Post-Stage-0D sent BFBs in **`2/2` (`100%`)** of `r13_s1_gen` games reaching R20+ (`g#19 R24` and `g#39 R21`).*

### 2.2 `DfaReferenceBot` Telemetry vs. `r12_s2`

| Map | Max Farms (`2-0` / `3-0` / `4-0`) | `Jugg` (`>=2%`) | `Trip` | `SMFC` (`>=1%`) | `ODS` (`>=1%`) | `GZ` (`>=1%`) | **Sent MOAB%** (avg/g) | **Sent BFB%** (avg/g) | **Sent ZOMG%** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `offside` | `2.00 / 0.00 / 0.00` | `1.38` (`37.5%`) | `3.05` | `1.00` (`100.0%`) | `0.00` (`0.0%`) | `0.00` (`0.0%`) | **55.0%** (`0.57`) | `0.0%` (`0.00`) | `0.0%` |
| `concrete_alley` | `2.02 / 0.00 / 0.00` | `2.00` (`100.0%`) | `3.80` | `1.00` (`100.0%`) | `0.00` (`0.0%`) | `0.00` (`0.0%`) | **30.0%** (`0.42`) | `0.0%` (`0.00`) | `0.0%` |
| `water_hazard` | `2.00 / 0.00 / 0.00` | `2.00` (`100.0%`) | `3.90` | `0.97` (`97.5%`) | **`0.17` (`17.5%`)** | `0.00` (`0.0%`) | **17.5%** (`0.17`) | `0.0%` (`0.00`) | `0.0%` |
| **`battle_park`** | `2.02 / 0.00 / 0.00` | **`2.00` (`100.0%`)** | **`3.88`** | `0.95` (`95.0%`) | **`0.10` (`10.0%`)** | **`0.03` (`2.5%`)** | **37.5%** (`0.57`) | `0.0%` (`0.00`) | `0.0%` |

### 2.3 Key Telemetry Takeaways (Stage-0D Mechanisms Verified)
- **R14–R18 Grouped Zebra/Rainbow Sustain (`2× Jugg + 4× Trip + 1× SMFC`):** On all three medium/long maps (`concrete_alley`, `water_hazard`, `battle_park`), `DfaReferenceBot` now reaches **`2× Jugg`** in `97.5%–100.0%` of games and **`3.80–4.00` peak Trip Darts** while retaining its **`1.00` SMFC** (protected by the R17+ `2c-bis` hold guard). On `offside`, its shorter track still allows `r13_s1_gen`'s sharp R14–R15 Grouped Rainbow/Zebra surges to kill `DfaRef` in `22/40` games (`R13–R15`) before Jugg #2 finishes (`>=2 Jugg = 45.0%`).
- **Why `Max Farms 3-0 / 4-0 = 0.00` across all 320 games:** Neither `r13_s1_gen` (`P0 Max 2-0+ = 0.00` across all 4 maps; places `1.1–1.4` raw `0-0` Farms on medium/long maps solely as R18 liquidation fodder) nor `r12_s2` (`P0 Max Farms = 0.00` everywhere) plays a farming macro. Both apply nonstop R13–R18 rush pressure, forcing `DfaReferenceBot` to liquidate its `2× 2-0` Plantations during R13–R17 SMFC defense (`P1 Farms @ death = 0.00` vs `r13_s1_gen`, `0.00–0.40` vs `r12_s2`) and keep cash cycling into sustain + R18 MOAB punishes rather than `3-0` Republics / `4-0` BRFs.

---

## 3. Exact Forensic Death Causes & Rounds (`r13_s1_gen` and `r12_s2`)

All death causes below were captured via exact tick-by-tick (`frame_skip=1`) pre-death replay (`tick k-1` right before auto-reset).

### 3.1 `r13_s1_gen` Death Cause Breakdown (111 Total Losses Across 4 Maps)

| Map | Losses | Death Rounds | Primary Killing Threats (by Original Bloon Layer) | `r13_s1_gen` Board State at Death | Root Cause Diagnosis |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **`offside`** | **3 / 40** | `R19` (`3/3`) | **3× `[BB] Sent MOAB`** (`100%`) | `Jugg=0.33`, `Trip=3.67`, `SMFC=0`, `ZERO_LEAD=2/3`, `TB_left=2.0` | `DfaRef` survives R13–R18 and punishes `0-SMFC / 0-Ace` board with R18–R19 Bloon-Boosted MOABs. |
| **`concrete_alley`** | **38 / 40** | `R18` (`1`), **`R19` (`36`)**, `R20` (`1`) | **16× `[BB] Sent Leads / Camo Leads`** (`10` Lead, `6` Camo Lead; `42.1%`), **18× AI R19 Waves** (`6` Rainbow, `5` Black, `5` White, `2` Zebra; `47.4%`), **4× `[BB] Sent MOAB`** (`10.5%`) | **`ZERO_LEAD=35/38` (`92.1%`)**, `ZERO_CAMO=10/38`, `avgTrip=1.97` (`<=1` in `17/38`), `SMFC=0`, `TB_left=1.97` | **`r13_s1_gen` self-liquidates!** Built `1.02` peak Juggs (`100%` of games), then **sold its Jugg + Trips at R18–R19** for an all-out rush that Stage-0D `DfaRef` now absorbs, dying immediately to Sent Leads/Camo Leads or R19 AI bloons. |
| **`water_hazard`** | **30 / 40** | **`R18` (`17`)**, **`R19` (`13`)** | **15× `[BB] Sent MOAB`** (`50.0%`), **6× `[BB] Sent Leads / Camo Leads`** (`3` Lead, `3` Camo Lead; `20.0%`), **9× AI R19 Waves** (`4` Rainbow, `2` Black, `1` Zebra, `1` White, `1` Lead; `30.0%`) | **`ZERO_LEAD=29/30` (`96.7%`)**, `ZERO_CAMO=1/30`, `avgTrip=3.77`, `SMFC=0`, `TB_left=1.87` | Exact same pattern: `r13_s1_gen` sells its Juggernaut on R18 (`100%` built → `1/30` left at death!) and gets punished 50% by `DfaRef`'s R18 Bloon-Boosted MOAB and 50% by Sent Leads / R19 AI. |
| **`battle_park`** *(Held-out)* | **40 / 40** | `R18` (`4`), **`R19` (`34`)**, `R21` (`1`), `R24` (`1`) | **25× AI R18–R19/R21 Waves** (`13` White, `11` Rainbow, `1` Lead; `62.5%`), **9× `[BB] Sent Camo Leads / Leads`** (`5` Camo Lead, `4` Lead; `22.5%`), **6× Sent MOAB** (`15.0%`, incl. `R24` after `DfaRef` BFB!) | **`ZERO_LEAD=39/40` (`97.5%`)**, `ZERO_CAMO=15/40`, `avgTrip=1.62` (`<=1` in `23/40`!), `SMFC=0`, `TB_left=1.88` | **Complete R18–R19 all-out liquidation collapse:** `r13_s1_gen` strips itself down to `0` Jugg and `0–2` Trip Darts (`57.5%` have `<=1` Trip!) trying to bust Stage-0D `DfaRef`, then leaks R19 AI/Camo Leads. In the **2 games (`g#19 R24`, `g#39 R21`)** where it kept `10–11` Trips past R19, **`DfaRef` sent BFBs in both (`2/2`)** and closed via MOAB/Lead pressure (`r13_s1_gen` still built `0` SMFC/ODS/GZ despite `$2,217–$6,277` cash!). |

### 3.2 `r12_s2` Death Cause Summary (87 Total Losses Across 4 Maps)

| Map | Losses | Death Rounds | Top Killing Threats | Key Behavioral Contrast vs. `r13_s1_gen` |
| :--- | :---: | :--- | :--- | :--- |
| **`offside`** | **7 / 40** | `R18` (`3`), `R19` (`4`) | **5× `[BB] Sent MOAB`**, **2× `[BB] Sent Rainbow`** | `DfaRef` launches `55.0%` MOABs; `r12_s2` (`0` SMFC / `0` Ace) dies to R18–R19 MOAB + Rainbow counter-pushes. |
| **`concrete_alley`** | **31 / 40** | `R16` (`9`), `R17` (`2`), `R18` (`13`), `R19` (`6`), `R20` (`1`) | **11× `[BB] Sent MOAB`**, **8× Sent Leads/Camo Leads**, **10× AI Zebras/Rainbows/Whites**, **1× Sent Zebra**, **1× AI Pink** | Liquidates earlier (`R16`–`R18`, `ZERO_LEAD=21/31`), losing to R16 AI Zebras and R18–R19 `[BB]` MOABs. |
| **`water_hazard`** | **14 / 40** | `R16` (`1`), `R17` (`2`), `R18` (`9`), `R19` (`2`) | **6× `[BB] Sent MOAB`**, **6× Sent Leads/Camo Leads**, **2× AI** | Holds `65.0%` WR because its faster R14–R19 rushes still pierce `DfaRef` `26/40` times on `water_hazard`. |
| **`battle_park`** *(Held-out)* | **35 / 40** | `R14–R17` (`9`), `R18–R19` (`16`), **`R20–R31` (`10`)** | **13× Sent MOAB** (`9` `[BB]` R18–R19 + `2` R20 MOAB children + `1` R24), **7× Sent Camo Leads/Leads**, **15× AI** (`7` Zebra, `3` Lead/Camo Lead, `5` other) | Reaches **`R20+` in `11/40` (`27.5%`)** games (incl. `R24`, `R25` win, `R31` where `r12_s2` bought `2× SMFC`!). Yet in all `10` R20+ losses, `DfaRef` had **`0` Farms & `250` eco** (`cash = $537–$2,082`), never accumulating the `$3,500` (`$2,500 + $1,000` SMFC reserve) needed to send a BFB (`BFB = 0.0%`). |

---

## 4. Crisp Conclusion & Actionable Takeaways for R15 Review Cycle

1. **R14 Stage 0D (`2c9e52a`) is a resounding empirical success — keep it shipped as-is for R14:**
   - The surgical `2c-bis` R17+ SMFC-sell guard + R14–R18 Grouped Zebra/Rainbow sustain transformed `DfaReferenceBot` from a free `90%–96%` win on medium/long maps into a formidable benchmark (`r13_s1_gen` dropped `90% → 5.0%` on `concrete_alley`, `96% → 0.0%` on held-out `battle_park`, and `25.0%` on `water_hazard`).
   - Crucially, it did **not** break the Offside vetting gate (`r13_s1_gen = 92.50% [80.1, 97.4]`, `r12_s2 = 82.50% [68.0, 91.2]`, both safely `>= 75%`), giving R14 multi-map learners a clean, sharp training gradient: **naive R18–R19 all-out liquidation (`0-Farm`, selling Juggernaut) now loses `75%–100%` on medium/long maps**, directly incentivizing genuine multi-map farming, Juggernaut retention, and SMFC/Ace transition!
2. **Diagnostic Warning for R14 Multi-Map Progress Tracking:**
   - Do **not** compare R14 `dfa_ref` WRs on `concrete_alley`, `water_hazard`, or `battle_park` against Pre-Stage-0D R13 reports (`90%` / `96%`) without noting this regime shift — on the hardened Stage-0D `DfaReferenceBot`, the true R13 baseline is **`92.5%` Offside / `5.0%` Concrete Alley / `25.0%` Water Hazard / `0.0%` Battle Park**.
3. **Two Targeted R15 `DfaReferenceBot` Polish Items (Zero `sim_hash` Impact, Deferred to R15):**
   - **Post-R15 Zero-Farm Rebuild (`4c` / `keep_smfc_resell_buf`):** Against 0-farm pressure policies that survive into R20+ (like `r12_s2` on `battle_park`: `27.5%` R20+, `MaxR = 31`), `DfaReferenceBot` sits at `0` Farms / `250` eco after liquidating for R13–R17 SMFC defense, starving `3-0`/`4-0` scaling (`0.00`) and stalling R20+ BFB sends (`0.0%` vs `r12_s2`). Allowing `DfaReferenceBot` to rebuild `1–2` `2-0` Plantations on calm R16–R20 windows (even when `rnd >= 19` and `farms.is_empty()`), and removing the extra `$1,000` Priority 5 BFB cash reserve when `ready_smfc.is_some()` (currently `avail` drops `$1,000` only when `first_cd_smfc`, which is clean, but `0` Farms + `250` eco still caps cash at `$600–$2,000`), will convert those R20–R31 attrition games into real **BFB/ZOMG/GZ** tests.
   - **Verified Working:** Priority 5 BFB-before-FC-MOAB (`bots.rs:7995`) already fired `2/2` (`100%`) times `r13_s1_gen` reached R20+ on `battle_park` (`Sent BFB% = 5.0%` vs Pre-0D `0.0%`), confirming no further Priority 5 ordering change is needed.
