# R10 Phase A — Strategic Reality Check Report

- **Generated (UTC):** `2026-12-26T02:18:52Z`
- **Script:** [eval_r10_reality_check.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/eval_r10_reality_check.py)
- **Raw JSON:** [phase_a_reality_check.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r10_probes/phase_a_reality_check.json)
- **Simulator:** `btdb-sim-v2026.5-parity` (`sim_hash=1978f5d76379096d...`, `V5_OBS_DIM=1102`, `V5_NUM_TYPES=52`, `sim2real=True`, `T=1.0`, unlocked `ep_locked=0.0`, `frame_skip=6`, `max_ticks=20000`)
- **Evaluated Checkpoints (`checkpoints_v5_nash_psro_r8/`):**
  - `v5_psro_g4_s1/latest.pt` (`upd=1000`, `obs_dim=1102`)
  - `v5_psro_g4_s2/latest.pt` (`upd=1000`, `obs_dim=1102`)
  - `exp_g4_self/latest.pt` (`upd=650`, `obs_dim=1102`, 100% Gen 4 R1 Nash champion)
  - `v5_randlock_anchor/latest.pt` (`upd=1000`, `obs_dim=1103`, `has_ep_locked_feature=True`, evaluated unlocked at `ep_locked=0.0`)

---

## Executive Verdict (Brutally Honest)

1. **Part A1 (`DFAReferenceController` Gate): FAIL.** Three of the four V5 models — including the 100% Gen 4 R1 Nash champion `exp_g4_self` (**17.75%**), our best 10-bot main `v5_psro_g4_s1` (**44.75%**), and `v5_randlock_anchor` (**15.00%**) — **lost decisively** to the scripted upgraded-Farm `DFAReferenceController` (`outscale` mode, Offside, 400 mirrored games each). Only `v5_psro_g4_s2` cleared 50% (**66.25%**, `265-0-135`), and it did so strictly as a binary R13 coin-flip (`264/265` wins on R13 via sell-everything `GroupedRainbows`; `1-0-135` / `0.7%` if `DFARef` survived past R13). Every V5 model placed **`0.00` Farms** across all 1,600 games.
2. **Part A2 (R11–R13 Kill Forensics): The Gen 4 R1 meta is a degenerate `6× 0-1 Pineapple Ace` piggy-bank R11–R12 sell-all Zebra/CamoLead shootout.** In all 20 mirrored games of `exp_g4_self` vs `v5_psro_g4_s1` (`13-0-7`, `AvgDeathR=11.95`), both sides built **zero Farms**, **zero `4-x` Juggernauts**, and **six `0-1` Pineapple Aces** as an 80%-refundable cash store, then liquidated Aces at R11–R12 (`100%` of `exp_g4_self` wins sold an avg of `4.31` towers in the final 15s to dump `9.92` `GroupedZebras`/g). **100% of losers (20/20)** died holding unused Tower Boosts (`avg 2.00` TBs left, `$403` unspent cash).
3. **Part A3 (Held-Out R16–R28 Fork H2H): `v5_randlock_anchor` decisively dominates Gen 4 R1 champions in late-game play.** On 400 mirrored games (`200` stratified snapshots × 2 seats), `v5_randlock_anchor` beat `v5_psro_g4_s1` **`66.12%`** (`264-1-135`) and `exp_g4_self` **`70.88%`** (`283-1-116`), cycling **`2.0–2.25×` more SMFCs/game** (`4.50–5.57` vs `2.00–2.92`), though **GZ activation remains near-zero (`0.07–0.11/g`)** for all models.
4. **Part A4 (Zero-Shot 10-Map Stress Eval): Catastrophic Offside overfitting (`-50 to -56 pp` OOD collapse).** Despite scoring `98–100%` on Offside against `Grandmaster` and `ProFarm`, pooled WR across 9 unseen OOD maps collapses to **`45.33%`** (`408-0-492`) for `v5_psro_g4_s1` and **`46.72%`** (`420-1-479`) for `v5_randlock_anchor`. On medium-to-long tracks (`yin_yang`, `battle_river`, `bloon_circles`, `rbs >= 19.5`), **both models scored `0%–2%` (`0–1` wins out of `50`!)** because scripted bots easily survive the memorized R13 sell-everything rush and punish the zero-farm bankruptcy immediately.

---

## Part A1 — H2H vs Patched `DFAReferenceController` (`400` Mirrored Games/Model, Offside)

Protocol: `200` distinct seeds (`110001..110200`) × 2 seats = `400` mirrored games/model, patched `DFAReferenceController(mode="outscale", close_round=20)`, full unlocked R1→End rules, `sim2real=True`, `T=1.0`, `ep_locked=0.0`. CIs are paired-by-seed 95% bootstrap (`5,000` resamples).

### A1.1 Win-Rate, Seat Split & Round Distribution

| V5 Model | V5 W-D-L | V5 Score `[95% CI]` | `DFARef` Score `[95% CI]` | V5 P0 / P1 | AvgR (Med) | R18+% | R20+% | Gate (`V5 > 50%` & Non-Binary) |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | :---: |
| `v5_psro_g4_s1` | `179-0-221` | **44.75%** `[39.75, 50.00]` | **55.25%** `[50.25, 60.25]` | 45.0% / 44.5% | 15.51 (14) | 34.8% | 12.5% | **FAIL** |
| `v5_psro_g4_s2` | `265-0-135` | **66.25%** `[61.75, 70.75]` | **33.75%** `[29.25, 38.25]` | 70.0% / 62.5% | 13.43 (13) | 0.2% | 0.2% | **PASS (WR)** / **R13-Only** |
| `exp_g4_self` (100% Nash) | `71-0-329` | **17.75%** `[14.25, 21.50]` | **82.25%** `[78.50, 86.00]` | 20.0% / 15.5% | 14.91 (14) | 14.0% | 0.0% | **FAIL (CRITICAL)** |
| `v5_randlock_anchor` | `60-0-340` | **15.00%** `[11.75, 18.51]` | **85.00%** `[81.25, 88.50]` | 13.5% / 16.5% | 15.48 (14) | 32.0% | 0.2% | **FAIL (CRITICAL)** |

### A1.2 Economy, Sell & Rush Telemetry (Per Game)

| V5 Model | V5 `MaxF` / `UpgFP1` | `DFARef` `MaxF` / `UpgFP1` (`2-0+`) | V5 `Sell` | V5 `GroupedRainbows` | V5 `GroupedZebras` | V5 `SpacedLeads` | V5 `BB` / `TB` / `Spikes` |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `v5_psro_g4_s1` | `0.00` / `0.00` | `2.17` / `5.49` (`1.93`) | 9.47 | 14.37 | 3.28 | 20.69 | 1.51 / 1.07 / 2.33 |
| `v5_psro_g4_s2` | `0.00` / `0.00` | `2.20` / `4.26` (`2.00`) | 11.34 | 15.24 | 0.20 | 0.54 | 1.11 / 1.03 / 2.99 |
| `exp_g4_self` | `0.00` / `0.00` | `2.55` / `5.74` (`2.00`) | 12.28 | 17.09 | 0.75 | 0.79 | 1.49 / 1.10 / 2.98 |
| `v5_randlock_anchor` | `0.00` / `0.00` | `2.23` / `6.36` (`1.96`) | 10.03 | 17.23 | 5.05 | 2.64 | 1.67 / 1.40 / 1.93 |

### A1.3 V5 Loss-Round & Win-Round Distributions

- **`v5_psro_g4_s1`** (`179W / 221L`):
  - **V5 Loss rounds (`DFARef` wins):** `R14: 85`, `R15: 6`, `R16: 3`, `R17: 2`, `R18: 37`, `R19: 39`, `R20: 49` (38.5% immediate R14 post-all-out collapse; 56.6% R18–R20 outscale kills).
  - **V5 Win rounds:** `R11: 1`, `R13: 136`, `R14: 14`, `R15: 5`, `R16: 7`, `R17: 2`, `R18: 7`, `R19: 6`, `R20: 1`.
- **`v5_psro_g4_s2`** (`265W / 135L`):
  - **V5 Loss rounds:** `R14: 115`, `R15: 9`, `R16: 8`, `R17: 2`, `R20: 1` (85.2% of losses happen immediately at R14 after selling its entire defense at R13).
  - **V5 Win rounds:** `R13: 264`, `R14: 1` (99.6% of wins are pure R13 Rainbow all-outs).
- **`exp_g4_self`** (`71W / 329L`):
  - **V5 Loss rounds:** `R14: 149`, `R15: 49`, `R16: 67`, `R17: 8`, `R18: 50`, `R19: 6` (zero wins after R13; 80.5% of losses occur R14–R16 after liquidating its board).
  - **V5 Win rounds:** `R13: 71` (100% on R13).
- **`v5_randlock_anchor`** (`60W / 340L`):
  - **V5 Loss rounds:** `R13: 1`, `R14: 152`, `R15: 18`, `R16: 30`, `R17: 12`, `R18: 86`, `R19: 40`, `R20: 1`.
  - **V5 Win rounds:** `R11: 10`, `R12: 8`, `R13: 33`, `R14: 6`, `R15: 1`, `R16: 1`, `R19: 1`.

**Diagnosis:** Even our R9 Nash champion (`exp_g4_self`) is completely hollow against a basic upgraded-Farm defender (`17.75%` WR). Every V5 policy plays zero-farm sell-everything R13 rushes (`Sell = 9.5–12.3/g`, `GroupedRainbows = 14.4–17.2/g`). Whenever the defender survives R13 with 2× `2-0` Plantations + `4-2` Juggernauts + Tower Boosts, the V5 policy is bankrupt and dies on R14–R20.

---

## Part A2 — 20-Game R11–R13 Kill-Forensics (`exp_g4_self` vs `v5_psro_g4_s1`)

Protocol: `10` distinct seeds (`112001..112010`) × 2 seats = `20` mirrored games on Offside, capturing exact pre-death internal engine state via `snapshot_env_bytes` plus full 15-second action logs.

### A2.1 Aggregate Forensics Summary

| Metric | All 20 Games | When `exp_g4_self` Wins (13/20) | When `v5_psro_g4_s1` Wins (7/20) |
| :--- | ---: | ---: | ---: |
| **Death Round Histogram** | `R11: 3`, `R12: 15`, `R13: 2` | `R12: 11`, `R13: 2` | `R11: 3`, `R12: 4` |
| **Avg Death Round / Time** | `R11.95` (`206.1s`) | `R12.15` (`208.1s`) | `R11.57` (`202.3s`) |
| **Winner Sold in Last 15s (% / Avg)** | `85.0%` / `3.40` sells | **`100.0%`** / **`4.31`** sells | `57.1%` / `1.71` sells |
| **Winner Bloon Boost in Last 15s** | `60.0%` | `61.5%` | `57.1%` |
| **Winner Top Sends (Last 15s / g)** | `GZeb: 7.40`, `SLead: 1.85`, `CLead: 1.05` | **`GZeb: 9.92`**, `SLead: 0.92`, `CLead: 0.92` | **`SLead: 3.57`**, `GZeb: 2.71`, `CLead: 1.29` |
| **Loser Unused Tower Boosts** | **`2.00`** (`100%` had `>=1` left!) | `1.92` | `2.14` |
| **Loser Unused Spikes** | `0.10` (`90%` had `0` left) | `0.08` | `0.14` |
| **Loser Cash / Eco at Death** | `$403.3` / `369.6` | `$412.2` / `378.2` | `$386.8` / `353.7` |
| **Loser Towers Remaining / Sold** | `6.25` rem / `2.95` sold | `5.92` rem | `6.86` rem |

### A2.2 Per-Game Forensic Ledger (All 20 Games)

| # | Seed | P0 | Winner | Death R (Time) | Loser Cash / Eco | Loser Unused TB / Spk | Loser Placed → Rem (Sold) | Winner Sells (15s) & BB | Winner Top Sends (Last 15s) | Front Bloon at Exit |
| :-: | :---: | :--- | :--- | :---: | :---: | :---: | :--- | :---: | :--- | :--- |
| 1 | 112005 | `exp` | `exp` | R12 (200.7s) | $537 / 354 | 2 / 0 | 3D,6A → 6 (3) | 4 / BB=0 | `GZeb:13, SLead:1` | `Sent:Lead` |
| 2 | 112001 | `exp` | `exp` | R12 (199.5s) | $56 / 352 | 2 / 1 | 3D,6A → 9 (0) | 2 / BB=0 | `GZeb:10, SLead:3` | `Sent:Lead` |
| 3 | 112008 | `exp` | `exp` | R12 (207.9s) | $1163 / 374 | 2 / 0 | 3D,6A → 6 (3) | 3 / BB=1 | `GZeb:7, SLead:2, CLead:2` | `Sent:CamoBlack` |
| 4 | 112004 | `exp` | `g4_s1` | R12 (204.6s) | $760 / 358 | 2 / 0 | 3D,6A → 7 (2) | 1 / BB=1 | `SLead:4, CLead:2, GZeb:1` | `Sent:Lead` |
| 5 | 112007 | `exp` | `exp` | R12 (201.3s) | $80 / 366 | 2 / 0 | 5D,6A → 9 (2) | 3 / BB=0 | `GZeb:10, SLead:3` | `Sent:Red` |
| 6 | 112009 | `exp` | `g4_s1` | R12 (210.9s) | $237 / 368 | 2 / 0 | 6D,6A → 6 (6) | 4 / BB=1 | `GZeb:7, CLead:2` | `Sent:CamoBlack` |
| 7 | 112010 | `exp` | `exp` | R12 (215.7s) | $46 / 383 | 2 / 0 | 3D,6A → 5 (4) | 5 / BB=1 | `GZeb:8, CLead:3` | `Sent:CamoRed` |
| 8 | 112002 | `exp` | `exp` | R12 (215.7s) | $222 / 403 | 2 / 0 | 2D,6A → 6 (2) | 4 / BB=1 | `GZeb:5, CLead:2, SLead:1` | `Sent:BoostedYellow` |
| 9 | 112003 | `exp` | `exp` | R13 (217.8s) | $12 / 416 | 1 / 0 | 4D,6A → 4 (6) | 4 / BB=1 | `GZeb:4, CLead:2, GRbw:2` | `Sent:BoostedBlue` |
| 10 | 112006 | `exp` | `g4_s1` | R12 (210.0s) | $561 / 351 | 2 / 0 | 3D,6A → 5 (4) | 3 / BB=1 | `GZeb:9, CLead:3` | `Sent:CamoBoostedLead` |
| 11 | 112003 | `g4_s1` | `g4_s1` | R11 (194.4s) | $402 / 322 | 2 / 0 | 3D,6A → 9 (0) | 0 / BB=0 | `SLead:8` | `Sent:Lead` |
| 12 | 112008 | `g4_s1` | `g4_s1` | R11 (196.2s) | $158 / 325 | 3 / 1 | 3D,6A → 9 (0) | 0 / BB=0 | `SLead:6` | `Sent:Yellow` |
| 13 | 112005 | `g4_s1` | `g4_s1` | R11 (193.8s) | $125 / 323 | 2 / 0 | 3D,6A → 9 (0) | 0 / BB=0 | `SLead:7` | `AI:Blue` |
| 14 | 112006 | `g4_s1` | `exp` | R12 (199.5s) | $48 / 384 | 2 / 0 | 3D,6A → 7 (2) | 4 / BB=0 | `GZeb:10, SLead:2, CLead:1` | `Sent:Green` |
| 15 | 112007 | `g4_s1` | `exp` | R12 (198.3s) | $442 / 346 | 2 / 0 | 3D,7A → 6 (4) | 5 / BB=0 | `GZeb:15` | `Sent:Yellow` |
| 16 | 112001 | `g4_s1` | `g4_s1` | R12 (206.1s) | $465 / 429 | 2 / 0 | 3D,6A → 3 (6) | 4 / BB=1 | `CLead:2, GZeb:2` | `Sent:CamoYellow` |
| 17 | 112002 | `g4_s1` | `exp` | R12 (206.1s) | $39 / 369 | 2 / 0 | 2D,6A → 6 (2) | 5 / BB=1 | `GZeb:16` | `Sent:Red` |
| 18 | 112010 | `g4_s1` | `exp` | R12 (212.4s) | $78 / 369 | 2 / 0 | 3D,6A → 6 (3) | 6 / BB=1 | `GZeb:16` | `Sent:BoostedYellow` |
| 19 | 112009 | `g4_s1` | `exp` | R13 (216.3s) | $1422 / 390 | 2 / 0 | 3D,6A → 4 (5) | 6 / BB=1 | `GZeb:11` | `Sent:CamoLead` |
| 20 | 112004 | `g4_s1` | `exp` | R12 (214.5s) | $1214 / 411 | 2 / 0 | 2D,6A → 3 (5) | 5 / BB=1 | `GZeb:4, CLead:2` | `Sent:Yellow` |

### What Actually Decides These R11–R13 Mirror Brawls
1. **The `6× 0-1 Pineapple Ace` Piggy-Bank Opening:** In **20/20 games**, BOTH policies place **0 Farms**, **0 Juggernauts**, and **exactly 6–7 `0-1`/`0-2` Pineapple Aces** alongside 2–3 Trip Darts (`0-3`/`2-3`). The Aces act simultaneously as sloppy Lead defense and as an 80%-refundable cash vault (~$5k sell value) for an R11–R12 all-out.
2. **Who Liquidates First and Hardest at R11–R12:** `exp_g4_self` wins `13-0-7` by aggressively liquidating `4.31` Aces in the final 15s (`100%` of its wins!) to flood **`9.92` `GroupedZebras`/g** (often layered with `CamoLeads` and Bloon Boost). `v5_psro_g4_s1`'s 3 R11 wins (G11–G13) happen purely because `exp_g4_self`'s un-boosted `6× 0-1` Aces leak `6–8` `SpacedLeads` (no Juggernaut!).
3. **Chronic Defensive Under-Boosting & Camo Gaps:** **20/20 losers died with `1–3` unused Tower Boosts (`avg 2.00`)** and `0` Juggernauts / `0` ODS Aces on board — and several died with `$560–$1,422` cash unspent and `0-3`/`1-3` Darts lacking `2-x` Camo detection against `CamoLeads`!

---

## Part A3 — V5-vs-V5 R16–R28 Held-Out Fork H2H (`400` Mirrored Games/Pair)

Protocol: `200` stratified base snapshots (`50` each from `R16-18`, `R19-21`, `R22-24`, `R25-28`) from [offside_v2026_4_r16_28_eval.btdbarch](file:///C:/Users/Chris/.t3/projects/btdneryx/data/fork_archives/offside_v2026_4_r16_28_eval.btdbarch) × 2 mirrored seats = `400` games/pair, `sim2real=True`, `T=1.0`, `ep_locked=0.0`. CIs are paired-by-snapshot 95% bootstrap (`5,000` resamples).

| Matchup (`A` vs `B`) | `A` W-D-L | `A` Score `[95% CI]` | `A` P0 / P1 | AvgR (Med) | R20+% | R25+% | `A` SMFC/g (`%g`) | `B` SMFC/g (`%g`) | `A` GZ/g (`%g`) | `B` GZ/g (`%g`) | `A` / `B` Sells/g |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `v5_randlock_anchor` vs `v5_psro_g4_s1` | `264-1-135` | **66.12%** `[61.37, 70.50]` | 73.0% / 59.3% | 24.16 (25) | 75.5% | 54.0% | **5.57** (79.2%) | 2.92 (76.2%) | 0.11 (10.5%) | 0.08 (7.8%) | 10.72 / 14.89 |
| `v5_randlock_anchor` vs `exp_g4_self` | `283-1-116` | **70.88%** `[66.12, 75.50]` | 75.0% / 66.8% | 23.68 (25) | 72.0% | 52.8% | **4.50** (78.5%) | 2.00 (71.2%) | 0.09 (9.0%) | 0.07 (5.8%) | 8.72 / 11.93 |

**Takeaway:** `--rand-lock` genuinely imparted elite R16–R28 late-game defense and SMFC cycling (`+16.1 pp` over `v5_psro_g4_s1`, `+20.9 pp` over `exp_g4_self`), surviving across a 400-update unlocked tail. However, **Ground Zero (`GZ`) micro remains practically unlearned (`0.07–0.11/g`)** across every V5 model — meaning even `v5_randlock_anchor` is relying on SMFC cycling rather than true DFA GZ+SMFC defense.

---

## Part A4 — Zero-Shot 10-Map Stress Eval (`50` Games/Map × `10` Maps × `2` Bots)

Protocol: `50` games/map × `10` maps (`offside` reference + `9` unseen OOD maps spanning `rbs = 7.91..33.10`, 2-lane split paths, and extreme water maps) against `Grandmaster` and `ProFarm` (`1,000` games/model, `sim2real=True`, `T=1.0`, `ep_locked=0.0`). Oracle placement candidates (`env.v5_oracle_table(128)`) are computed natively per map.

### A4.1 Pooled Summary (Offside vs 9 OOD Maps)

| Model | vs `Grandmaster` Offside | vs `Grandmaster` OOD (9 Maps, N=450) | vs `ProFarm` Offside | vs `ProFarm` OOD (9 Maps, N=450) | Combined OOD All Bots (N=900) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v5_psro_g4_s1` | **100.0%** (`50-0-0`) | **47.11%** `[42.5, 51.7]` (`212-0-238`, R=12.27) | **98.0%** (`49-0-1`) | **43.56%** `[39.0, 48.2]` (`196-0-254`, R=11.87) | **45.33%** `[42.1, 48.6]` (`408-0-492`) |
| `v5_randlock_anchor` | **100.0%** (`50-0-0`) | **43.89%** `[39.4, 48.5]` (`197-1-252`, R=12.46) | **100.0%** (`50-0-0`) | **49.56%** `[45.0, 54.2]` (`223-0-227`, R=12.26) | **46.72%** `[43.5, 50.0]` (`420-1-479`) |

### A4.2 Per-Map Breakdown (`WR% (W-D-L) | AvgR`, `N=50`/cell)

| Map | Category (`RBS`, Lanes) | `g4_s1` vs GM | `g4_s1` vs ProFarm | `randlock` vs GM | `randlock` vs ProFarm |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`offside`** *(ref)* | baseline (`14.32`, 1L) | **100.0%** (`50-0-0`, R13.0) | **98.0%** (`49-0-1`, R13.0) | **100.0%** (`50-0-0`, R13.0) | **100.0%** (`50-0-0`, R13.0) |
| `indoor_pools` | ultra-short split water (`7.91`, 2L) | **0.0%** (`0-0-50`, R6.3) | **0.0%** (`0-0-50`, R7.1) | 22.0% (`11-0-39`, R11.1) | 18.0% (`9-0-41`, R10.6) |
| `off_piste` | ultra-short split tight (`8.65`, 2L) | 96.0% (`48-0-2`, R12.9) | 92.0% (`46-0-4`, R12.7) | **100.0%** (`50-0-0`, R13.0) | 96.0% (`48-0-2`, R12.9) |
| `zen_garden` | short classic (`10.36`, 1L) | **100.0%** (`50-0-0`, R13.0) | **100.0%** (`50-0-0`, R13.0) | 58.0% (`29-0-21`, R11.7) | 96.0% (`48-0-2`, R12.8) |
| `mountain_pass` | short tight land (`10.46`, 1L) | 92.0% (`46-0-4`, R13.0) | **100.0%** (`50-0-0`, R13.0) | 85.0% (`42-1-7`, R13.0) | **100.0%** (`50-0-0`, R13.0) |
| `hydro_dam` | medium water-heavy (`18.19`, 1L) | 36.0% (`18-0-32`, R12.8) | **0.0%** (`0-0-50`, R11.0) | 28.0% (`14-0-36`, R12.9) | 34.0% (`17-0-33`, R12.0) |
| `shipwreck` | medium extreme water (`19.13`, 1L) | **100.0%** (`50-0-0`, R13.0) | 98.0% (`49-0-1`, R13.0) | **100.0%** (`50-0-0`, R13.0) | **100.0%** (`50-0-0`, R13.0) |
| `yin_yang` | medium water-split (`19.47`, 1L) | **0.0%** (`0-0-50`, R13.0) | 2.0% (`1-0-49`, R12.6) | **0.0%** (`0-0-50`, R11.4) | 2.0% (`1-0-49`, R11.2) |
| `battle_river` | long water-constrained (`23.82`, 1L) | **0.0%** (`0-0-50`, R13.0) | **0.0%** (`0-0-50`, R11.7) | 2.0% (`1-0-49`, R13.0) | **0.0%** (`0-0-50`, R12.2) |
| `bloon_circles` | ultra-long classic (`33.10`, 1L) | **0.0%** (`0-0-50`, R13.3) | **0.0%** (`0-0-50`, R12.7) | **0.0%** (`0-0-50`, R13.2) | **0.0%** (`0-0-50`, R12.5) |

**Diagnosis:** The oracle pointer architecture transfers spatial placement cleanly enough to beat bots on short/tight maps (`off_piste`, `zen_garden`, `mountain_pass`, `shipwreck`), **but the single-map Offside-trained policy completely breaks in two regimes:**
1. **Longer tracks (`yin_yang`, `battle_river`, `bloon_circles`, `hydro_dam`):** Scripted bots easily defend the memorized R13 sell-all Rainbow/Zebra wave, and because V5 never farms or defends past R13, it goes `0–1/50` (`0%–2%`) and dies at `R11.0–13.3`.
2. **Ultra-short 2-lane split maps (`indoor_pools`, `rbs=7.91`):** `v5_psro_g4_s1` dies at `R6.3–7.1` (`0/100`) because its Offside opening fails to cover the second lane!

---

## Strategic Implications for R10

1. **Do NOT mistake Offside R1 PSRO convergence for real BTDB1 mastery:** The Gen 4 Nash equilibrium (`exp_g4_self`) is an Offside-overfitted, zero-Farm, `6× 0-1 Ace` R12–R13 sell-all local optimum that loses **82.25%** to scripted `DFAReferenceController` and **98–100%** on long OOD maps (`yin_yang`, `battle_river`, `bloon_circles`).
2. **Patched `DFAReferenceController` MUST be in the active R10 league/sparring pool:** It is the single sharpest counter-example exposing the zero-Farm R13-all-out bankruptcy trap.
3. **Break the zero-Farm barrier + train multi-map:**
   - Warm-starting `--rand-lock` from a zero-farm checkpoint (`v5_psro_g2_s1`) improved R16–R28 SMFC micro (`+16 to +21 pp`) without unlocking Round-1 `2-0+` farming; unlocking real `PlaceFarm -> 2-0+` farming requires explicit exploration/BC prior or `--type-explore-eps` + multi-map training (especially medium/long maps where R13 all-outs fail naturally and `2-0 -> 3-0 -> 4-2` farming is strictly required to win!).
   - Fix defensive Tower Boost usage (losers died with `2.00` unused TBs in 20/20 R11–R13 games) and GZ micro (`0.07–0.11` GZ/g on R16–R28 forks).
