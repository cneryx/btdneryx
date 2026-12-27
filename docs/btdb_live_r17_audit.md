# R17 `btdb_live` Router Parity & `OOD25` Remaining-Loss Forensics Audit

**Timestamp (UTC):** `2026-12-27`  
**Execution Mode:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `RAYON_NUM_THREADS=2`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `device="cpu"`)  
**Deliverables:**
- Parity & Router Test Suite: [`tests/test_btdb_live_r17_parity.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/tests/test_btdb_live_r17_parity.py) (`3/3` tests **PASS**, exit code `0`, `7.58 s` total)
- Deploy Router Audited: [`logs/r16_gen7/deploy_router.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r16_gen7/deploy_router.json) (`schema=v5_deploy_router_v1`)
- Raw Audit & Forensics JSON Artifacts: `logs/r17_live_audit/`

---

## Executive Summary

1. **`btdb_live` Router & Sim-vs-Adapter Parity (`PASS — 0.00e+00` drift across 2,113 real CPU decision steps):**
   - **All-66-Map Dispatch:** `logs/r16_gen7/deploy_router.json` routes `offside` to the 6-member Offside `deploy_minimax` portfolio (200 deterministic seeded draws reproduce exactly and match target weights with `max_abs_err = 0.0230`) and routes all **65 other active maps** 100% to `default` (`multimap`: `r16_s1_gen`, `D_map=48`), while RAM-deduplicating shared `r16_s1_gen.pt` (`6` unique models across `7` route member slots).
   - **Exact Sim-vs-Adapter Parity:** Across full real CPU episodes via `btdb_env` (`btdb_py`) on 5 diverse maps (`offside`, `bloon_circles`, `battle_park`, `battle_river`, `a_game` — **2,113 awake decision steps**, 38 placements, 367 pointer verbs, 434 sends), `btdb_live/v5_adapter.py` matches an independently loaded `rl.train_v5.load_v5_model` reference to **`0.00e+00`** max abs error across observations, `D_map=48` map summaries, action-type logits, placement/pointer sub-logits, critic values, and GRU hidden states — with **100% legal actions** (`0` out-of-mask actions, `0` crashes, `0` NaNs).
   - **CPU Live Latency:** **`p50 = 0.58 ms`**, **`p99 = 1.16 ms`**, **`max = 2.76 ms`** against the `300 ms` live decision budget (**`257.8×` headroom** at p99).
   - **Live UI Mapping Verified:** `GroupedRainbows` (`act_type=51`, `send_idx=23`) maps cleanly to **Page 1 Slot 6** (`PRIVATE_SEND_UI_UV[6]`) with zero Camo/Regrow clicks on both `left` and `right` sides; `PlaceSpikesSentExit` (`act_type=26`) targets `sent_paths[0]@0.94` on `offside`, `bloon_circles`, and `battle_park` (explicitly `389.8 px` away from `ai_paths[0]@0.94` on `offside`).

2. **Per-Map `OOD25` Remaining-Loss Forensics (`r16_s1_gen` `96.56%` vs `r16_s2_moab` `93.44%`):**
   - Just **6 maps** (`bloon_circles` `70%`, `battle_river` `89%`, `battle_park` `91%`, `yin_yang` `91%`, and tied #5 `mayan_temple` `93%` & `wizard_s_keep` `93%`) account for **`73 / 86` (`84.9%`)** of ALL remaining `r16_s1_gen` losses across the 2,500-game `OOD25` benchmark (`66 / 86 = 76.7%` for the top 5).
   - Across our targeted CPU forensics (**860 games total**: 20g `seed=91001` suite + 50g `seed=164001` suite), **`93.8%` (`60 / 64`)** of `r16_s1_gen`'s losses on the worst 6 maps fall into **exactly two mechanisms**:
     1. **`R13–R14 J=0 ZERO_LEAD_POP` — Suicidal Juggernaut-Liquidation All-In (`26 / 64 = 40.6%` in 50g; `11 / 20 = 55.0%` in 20g):** Trajectory probes prove `r16_s1_gen` **enters R13 with `J=1, T=3, TB=3, $2.8k–$3.1k` in 10/10 games**, then **explicitly sells its own Juggernaut (`5/5` R13–R14 deaths checked!)** to dump 13–28 R13 rushes into extra-long OOD tracks where bots survive and counter-kill it with `$2–$92` left. Notably, **`R13–R14 TB_left=3 unspent` is `0/64 (0.0%)`** — that historical bug is 100% resolved.
     2. **`R20–R22 SMFC=0` Mid-Game Collapse & Cash Hoarding (`34 / 64 = 53.1%` in 50g: `16` cash-hoarding `>=$1k` up to `$6,369` + `18` low-cash `<$1k`):** `OOD25` WR correlates strongly with `sent_path_len` (**`r = -0.684`**); `bloon_circles` (`3,042 px`) and `battle_park` (`2,569 px`) are strictly longer than the longest map in `TRAIN_R14` (`vortex = 2,472 px`). On long tracks, bots survive R13 and force R20–R22 BFB/rush checks where `r16_s1_gen` has **`0/7` SMFCs at R20 start** despite often hoarding `$1.3k–$6.4k` unspent cash.
   - **Why `r16_s2_moab` beat `r16_s1_gen` on `bloon_circles` (`73%` vs `70%` official; `+12 pp` vs Grandmaster `60% vs 48%`, `-6 pp` vs ProFarm `86% vs 92%`):** Across 100 paired CPU games (`50 GM + 50 PF`, `seed=164001`), `r16_s2_moab` cuts R20–R23 deaths by **-43.5% (`13` vs `23`)**, cuts `>=$1k` cash hoarding by **-90.9% (`1` vs `11`)**, eliminates R21 deaths vs GM (`0` vs `7`), builds denser R20 Triple Darts (`11.22` vs `9.29`) with higher Dart track coverage (`72.3%` vs `66.8%`), and spends all TBs (`0.00` leftover on wins vs `0.39`) — but surrenders most of that gain via worse R13–R14 `J=0` liquidation against ProFarm (`11` vs `1` losses in 50g).

---

## Part 1: `btdb_live` R17 Router & Sim-vs-Adapter Parity Audit

### 1.1 All-66-Map Router Dispatch (`logs/r16_gen7/deploy_router.json`)

Verified by `TestBtdbLiveR17Parity.test_1_all_66_map_router_dispatch_and_seeded_sampling`:

- **Router Schema & Deduplication:** `v5_deploy_router_v1`, `total_route_member_slots = 7`, `num_unique_loaded_models = 6` (`r16_s1_gen.pt` verified pointer-identical across `routes.offside` and `routes.default`).
- **Map Routing Coverage:** `66 / 66` active maps in `rl.map_partitions.ALL_ACTIVE_MAPS`:
  - `offside` (`1 / 66`): `active_route = "offside"`, 6-member `deploy_minimax` portfolio, all `obs_dim = 1102`, `map_summary_dim = 48`.
  - All other `65 / 66` maps: `active_route = "default"` (`label = "multimap"`), 100% routed to `r16_s1_gen` (`obs_dim = 1102`, `map_summary_dim = 48`), all `map_summary` tensors shape `(1, 48)` and strictly finite.
- **Deterministic Seeded Sampling on `offside` (`N = 200`, `seed = 202617`):**
  - Exact sequence reproducibility across two fresh `V5LiveAgent` instances: **200 / 200 identical**.
  - Max absolute frequency error: **`0.0230`** (well within `max(0.035, 3.5 × SE)` for every member):

| Offside Portfolio Member | Target Weight | 200-Draw Count | Empirical Freq | SE | Abs Error | Status |
|---|---:|---:|---:|---:|---:|:---:|
| `r14_s2_jugg` | `62.79%` (`0.627943`) | `124` | `62.00%` | `0.0342` | `0.0079` | **PASS** |
| `r16_s6_counter_b` | `21.91%` (`0.219083`) | `40` | `20.00%` | `0.0292` | `0.0191` | **PASS** |
| `r15_s3_tempo` | `7.70%` (`0.077006`) | `20` | `10.00%` | `0.0189` | `0.0230` | **PASS** |
| `r16_s1_gen` | `5.58%` (`0.055795`) | `13` | `6.50%` | `0.0162` | `0.0092` | **PASS** |
| `r15_s1_gen` | `1.43%` (`0.014263`) | `1` | `0.50%` | `0.0084` | `0.0093` | **PASS** |
| `r16_s2_moab` | `0.59%` (`0.005911`) | `2` | `1.00%` | `0.0054` | `0.0041` | **PASS** |

### 1.2 Real-Sim vs Adapter Action Legality, Logit Parity & CPU Latency

Verified by `TestBtdbLiveR17Parity.test_2_sim_vs_adapter_parity_legality_and_latency` stepping full real `btdb_env.VecOffsideEnv` episodes (`mode=21` Grandmaster, `frame_skip=6`, `disable_reserve=True`) through `V5LiveAgent.act()` vs an independently loaded `rl.train_v5.load_v5_model` reference:

| Map | Route / Active Member | Awake Steps | Places / Ptrs / Sends | Terminal Round | Max Obs Diff | Max `D_map=48` Diff | Max Logit Diff (Type / Sub) | Max GRU `hx` Diff | CPU Latency `p50 / p99 / max` (ms) | Status |
|---|---|---:|---:|:---:|---:|---:|---:|---:|---:|:---:|
| `offside` | `offside` / `r14_s2_jugg` | `490` | `6 / 60 / 62` | R13 (Win) | `0.00e+00` | `0.00e+00` | `0.00e+00 / 0.00e+00` | `0.00e+00` | `0.56 / 1.05 / 2.76` | **PASS** |
| `bloon_circles` | `default` / `r16_s1_gen` | `676` | `18 / 125 / 145` | R22 (Loss) | `0.00e+00` | `0.00e+00` | `0.00e+00 / 0.00e+00` | `0.00e+00` | `0.57 / 1.17 / 1.68` | **PASS** |
| `battle_park` | `default` / `r16_s1_gen` | `291` | `5 / 59 / 80` | R13 (Win) | `0.00e+00` | `0.00e+00` | `0.00e+00 / 0.00e+00` | `0.00e+00` | `0.61 / 1.14 / 1.20` | **PASS** |
| `battle_river` | `default` / `r16_s1_gen` | `296` | `4 / 48 / 64` | R13 (Win) | `0.00e+00` | `0.00e+00` | `0.00e+00 / 0.00e+00` | `0.00e+00` | `0.62 / 1.24 / 1.48` | **PASS** |
| `a_game` | `default` / `r16_s1_gen` | `360` | `5 / 75 / 83` | R13 (Win) | `0.00e+00` | `0.00e+00` | `0.00e+00 / 0.00e+00` | `0.00e+00` | `0.60 / 1.09 / 1.59` | **PASS** |
| **Pooled Total** | **5 diverse maps** | **`2,113`** | **`38 / 367 / 434`** | **5/5 Finished** | **`0.00e+00`** | **`0.00e+00`** | **`0.00e+00 / 0.00e+00`** | **`0.00e+00`** | **`0.58 / 1.16 / 2.76`** | **PASS** |

- **Action Legality:** `2,113 / 2,113` (`100.0%`) strictly legal actions (`0` out-of-mask actions, `0` crashes, `0` NaNs), with exact greedy argmax identity against the `rl/eval` reference on every step.
- **Budget Headroom:** `p99 = 1.16 ms` vs `300 ms` live budget (**`257.8×` headroom**, `0` over-budget ticks).

### 1.3 Live UI Mapping Verification (`GroupedRainbows` & `PlaceSpikesSentExit`)

Verified by `TestBtdbLiveR17Parity.test_3_ui_mapping_grouped_rainbows_and_sent_exit_spikes`:

- **`GroupedRainbows` (`act_type=51`, `send_idx=23`):**
  - `resolve_send_ui_page_slot(23) == (1, 6)` (matches `RegrowRainbows` `send_idx=14` base button on Page 1 Slot 6).
  - Executed via zero-side-effect `RecordingExecutor` on `800×600` `ClientRect` for both `left` and `right` arena sides: clicks `UI_UV["send_next"]` once (Page `0 -> 1`), then clicks `PRIVATE_SEND_UI_UV[6]` (mirrored on `right`), with **zero** `CAMO_MOD_UV` / `REGROW_MOD_UV` clicks and 100% in-bounds coordinates.
- **`PlaceSpikesSentExit` (`act_type=26`) Targeting `sent_paths[0]@0.94`:**

| Map | `sent_paths[0]@0.94` `(x, y)` | `ai_paths[0]@0.94` `(x, y)` | Sent vs AI Exit Separation | Adapter Match | Click Bounds (`L` & `R`) |
|---|---|---|---:|:---:|:---:|
| `offside` | `(445.56, 206.49)` | `(72.24, 318.72)` | **`389.82 px`** | Exact (`<1e-4`) | `[0,800]×[0,600]` **PASS** |
| `bloon_circles` | `(146.73, 389.62)` | `(146.73, 389.62)` | `0.00 px` | Exact (`<1e-4`) | `[0,800]×[0,600]` **PASS** |
| `battle_park` | `(183.61, 540.75)` | `(183.61, 540.75)` | `0.00 px` | Exact (`<1e-4`) | `[0,800]×[0,600]` **PASS** |

---

## Part 2: Per-Map `OOD25` Remaining-Loss Forensics Baseline (`r16_s1_gen` vs `r16_s2_moab`)

### 2.1 Official `r16_gen7` `OOD25` Loss Concentration (`logs/r16_gen7/audit/`)

In the official 2,500-game `OOD25` audit (`25` strictly held-out maps × `50` `Grandmaster` + `50` `ProFarm` games, `seed=164001`):
- **`r16_s1_gen`:** **`96.56%`** (`2,414-0-86` = `86` total losses across 25 maps; `12/25` maps at `100.0%`, `4/25` at `99.0%`).
- **`r16_s2_moab`:** **`93.44%`** (`2,335-2-163` = `163` losses; notably beats `r16_s1_gen` on `bloon_circles` `73% vs 70%`, `mayan_temple` `95% vs 93%`, and `ink_blot` `99% vs 98%`, but regresses heavily on `battle_park` `64% vs 91%`, `battle_river` `80% vs 89%`, and `the_rift` `86% vs 95%`).

The **5 worst remaining `OOD25` maps** for `r16_s1_gen` (plus `wizard_s_keep`, tied #5 at `93.0%`) concentrate **`84.9%` (`73 / 86`)** of all remaining losses:

| Rank | Held-Out Map | `r16_s1_gen` OOD25 WR (`L`) | `s1` GM% / PF% | `r16_s2_moab` OOD25 WR (`L`) | `s2` GM% / PF% | `Sent` Track Len | `s1` GM / PF AvgR | Share of `s1` OOD25 Losses |
|:---:|---|---:|:---:|---:|:---:|---:|:---:|---:|
| 1 | `bloon_circles` | **70.00%** (`30`) | `48.0 / 92.0` | **73.00%** (`27`) | `60.0 / 86.0` | **`3,042.4 px`** | `23.1 / 32.2` | **34.9%** (`30/86`) |
| 2 | `battle_river` | **89.00%** (`11`) | `90.0 / 88.0` | 80.00% (`20`) | `84.0 / 76.0` | **`2,253.9 px`** | `13.2 / 19.4` | **12.8%** (`11/86`) |
| 3 | `battle_park` | **91.00%** (`9`) | `100.0 / 82.0` | 64.00% (`36`) | `46.0 / 82.0` | **`2,568.7 px`** | `13.2 / 22.6` | **10.5%** (`9/86`) |
| 4 | `yin_yang` | **91.00%** (`9`) | `94.0 / 88.0` | 86.50% (`13`) | `75.0 / 98.0` | **`1,919.3 px`** | `13.1 / 14.0` | **10.5%** (`9/86`) |
| 5 (tie) | `mayan_temple` | **93.00%** (`7`) | `98.0 / 88.0` | 95.00% (`5`) | `96.0 / 94.0` | **`2,143.7 px`** | `13.8 / 16.4` | **8.1%** (`7/86`) |
| 5 (tie) | `wizard_s_keep` | **93.00%** (`7`) | `92.0 / 94.0` | 87.50% (`12`) | `80.0 / 95.0` | `1,453.8 px` | `13.5 / 14.4` | **8.1%** (`7/86`) |
| — | **Top 6 Subtotal** | **87.83%** (`73`) | — | **81.00%** (`113`) | — | med `2,199 px` | — | **84.9%** (`73/86`) |
| — | **Other 19 OOD25 Maps** | **99.32%** (`13`) | — | **97.37%** (`50`) | — | med `1,325 px` | — | **15.1%** (`13/86`) |

### 2.2 Exact Loss-Mode Breakdown Across the Worst 6 `OOD25` Maps (`r16_s1_gen`)

We ran targeted CPU forensics via `scripts/forensics_matchup.py` in two independent suites:
- **20-Game Targeted Suite (`seed=91001`):** `20 GM + 20 PF` = `40` games/map across all 6 worst maps (`240` games, `20` losses).
- **50-Game High-Sample Suite (`seed=164001`, matching official audit seed):** `50` games/bot on every losing matchup across the 6 worst maps (`500` games, `64` losses).

| Map (`r16_s1_gen`) | Suite (`N` games) | Total Losses | `R13–R14 J=0` `ZERO_LEAD_POP` | `R13–R14 TB_left=3` Unspent | `R20–R22 SMFC=0` Cash Hoard (`>=$1k`) | `R20–R22 SMFC=0` Low Cash (`<$1k`) | `R20–R22` With SMFC | `R24+` Late |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bloon_circles` (GM+PF) | 50g (`100`) | `35` | `12` (`34.3%`) | `0` | **`11`** (`31.4%`, up to `$6,369`) | `10` (`28.6%`) | `2` | `0` |
| `battle_river` (GM+PF) | 50g (`100`) | `6` | `1` (`16.7%`) | `0` | **`3`** (`50.0%`, `$1.2k–$3.7k`) | `2` (`33.3%`) | `0` | `0` |
| `battle_park` (PF) | 50g (`50`) | `9` | **`4`** (`44.4%`) | `0` | `0` | **`3`** (`33.3%`) | `1` | `1` |
| `yin_yang` (GM+PF) | 50g (`100`) | `4` | **`4`** (`100.0%`) | `0` | `0` | `0` | `0` | `0` |
| `mayan_temple` (PF) | 50g (`50`) | `6` | `2` (`33.3%`) | `0` | **`2`** (`33.3%`, `$3.0k–$3.5k`) | `2` (`33.3%`) | `0` | `0` |
| `wizard_s_keep` (GM+PF) | 50g (`100`) | `4` | **`3`** (`75.0%`) | `0` | `0` | `1` (`25.0%`) | `0` | `0` |
| **Pooled 50g (`seed=164001`)** | **`500`** | **`64`** | **`26` (`40.6%`)** | **`0` (`0.0%`)** | **`16` (`25.0%`)** | **`18` (`28.1%`)** | **`3` (`4.7%`)** | **`1` (`1.6%`)** |
| **Pooled 20g (`seed=91001`)** | **`240`** | **`20`** | **`11` (`55.0%`)** | **`0` (`0.0%`)** | **`0` (`0.0%`)** | **`7` (`35.0%`)** | **`0` (`0.0%`)** | **`2` (`10.0%`)** |

#### Key Quantitative Findings from Loss Forensics

1. **Failure Mode A — `R13–R14 J=0 ZERO_LEAD_POP` (`40.6%` of 50g losses; `55.0%` of 20g losses; `100%` of losses on `yin_yang` and `75%` on `wizard_s_keep`):**
   - **Critical Root Cause (NOT failing to build a Juggernaut — SELLING it!):** A 10-game R13 trajectory probe across `bloon_circles`, `battle_park`, `battle_river`, `yin_yang`, and `offside` shows `r16_s1_gen` enters **R13 start with `J=1, T=3, TB=3, cash=$2,853–$3,103` in `10/10` (`100%`) of games** on every map. A direct trajectory trace of `bloon_circles` vs `Grandmaster` (`25` games, `seed=164001`) confirmed **`5/5` (`100%`) of R13–R14 `J=0` deaths had `J=1` prior to death and explicitly sold their own Juggernaut** (`3–17` sells + `13–28` sends on R13–R14) to fund an all-in rush!
   - On short/medium tracks (`<=1,600 px`), that R13 liquidation kills the bot before the counter-rush lands. On longer OOD tracks (`1,919–3,042 px`) or water-choked `wizard_s_keep` (`25%` water, `61` valid Dart spots), the bot survives or counter-rushes on R13–R14 with Regrow Zebras/Rainbows/Leads while `r16_s1_gen` sits at `J=0, T=0..3, cash=$2–$92` and dies immediately.
2. **Failure Mode B — `R13–R14 TB_left=3 unspent` (`0 / 64 = 0.0%` in 50g; `0 / 20 = 0.0%` in 20g):**
   - Completely eliminated in R16. In all `26` R13–R14 losses (50g), `r16_s1_gen` had already activated TB #1 (`14/26` died while TB #1 was actively `ON`; `12/26` died with TB #1 on cooldown).
3. **Failure Mode C — `R20–R22 SMFC=0` Collapse & Cash Hoarding (`53.1%` of 50g losses: `25.0%` cash hoarding `>=$1k` + `28.1%` low cash `<$1k`):**
   - `34 / 37` (`91.9%`) of all R20–R23 losses occur with **`SMFC=0`**.
   - Nearly half (`16 / 34 = 47.1%`) die while **hoarding `$1,083–$6,369` unspent cash** — most dramatically on `bloon_circles` vs ProFarm (`6/7` R21–R22 losses hoard `$1,083–$6,369`, avg **`$3,059`**), `bloon_circles` vs Grandmaster (`5/15` hoard `$2,070–$4,022`), `battle_river` (`3/5` hoard `$1,212–$3,700`), and `mayan_temple` (`2/4` hoard `$3,040–$3,517`).
   - In our R20 trajectory probe, **`0 / 7` games on `bloon_circles` and `0 / 4` on `battle_park` had built an SMFC by R20 start** (`avgSMFC=0.00`), even though `r16_s1_gen` finishes its R28–R32 *wins* on `bloon_circles` with **`2.83–4.05` SMFCs**! The policy knows how to use SMFCs late, but transitions **1–2 rounds too late** (hoarding cash toward `$8,000` instead of selling 2–3 low-tier darts or adding emergency defense before R21–R22 BFB/rush bursts hit).
4. **Failure Mode D — Map Geometry & Track-Length Extrapolation Gap:**
   - Across all 25 `OOD25` maps, `r16_s1_gen` WR correlates negatively with `sent_path_len` (**Pearson `r = -0.684`**) and strongly with `Grandmaster avg_round` (**`r = -0.866`**).
   - In `TRAIN_R14`, `sent_path_len` spans `1,054–2,472 px` (median `1,798 px`; longest is `vortex = 2,472 px`). Both `bloon_circles` (`3,042 px`) and `battle_park` (`2,569 px`) are **strictly out-of-distribution on track length**, forcing far higher R20+ frequency than `TRAIN_R14` exposure.
   - Placement quality probe (mean oracle candidate track-coverage percentile of placed Darts): `r16_s1_gen` places at `66.8%` on `bloon_circles`, `66.3%` on `battle_river`, `54.5%` on `battle_park`, and `55.4%` on `yin_yang` (vs `61.7%` on `offside`) — modest room for tighter interior-loop coverage on `battle_park`/`yin_yang`/`bloon_circles`, though secondary to R13 Juggernaut liquidation and R20–R22 SMFC timing.

---

### 2.3 Deep Head-to-Head Comparison: `r16_s1_gen` (`70%`) vs `r16_s2_moab` (`73%`) on `bloon_circles`

Why did `r16_s2_moab` reach `73%` (`60%` GM / `86%` PF) vs `r16_s1_gen`'s `70%` (`48%` GM / `92%` PF) on `bloon_circles` despite trailing `r16_s1_gen` by `-3.12 pp` on overall `OOD25`?

| Metric on `bloon_circles` | `r16_s1_gen` | `r16_s2_moab` | Delta (`s2 - s1`) | Mechanistic Takeaway |
|---|---:|---:|---:|---|
| Official `OOD25` Combined (`100g`) | `70.0%` (`48% GM / 92% PF`) | **`73.0%`** (`60% GM / 86% PF`) | **`+3.0 pp`** (`+12 GM / -6 PF`) | `s2` wins GM via mid-game, loses PF via R13 |
| CPU Forensics vs `Grandmaster` (`50g`, `seed=164001`) | `23-0-27` (`46.0%`) | **`26-0-24`** (`52.0%`) | **`+6.0 pp`** | Replicates official GM advantage |
| CPU Forensics vs `ProFarm` (`50g`, `seed=164001`) | **`42-0-8`** (`84.0%`) | `38-0-12` (`76.0%`) | `-8.0 pp` | Replicates official PF deficit |
| **R13–R15 Losses (`50 GM + 50 PF = 100g`)** | **`12`** (`11 GM + 1 PF`; `12` ZLP) | `23` (`12 GM + 11 PF`; `21` ZLP) | `+11` losses (`+91.7%`) | `s2` over-liquidates R13 vs ProFarm (`11` vs `1`) |
| **R20–R23 Losses (`50 GM + 50 PF = 100g`)** | `23` (`16 GM + 7 PF`) | **`13`** (`12 GM + 1 PF`) | **`-10` losses (`-43.5%`)** | **`s2` dominates R20–R22 survival!** |
| **R21 Deaths vs `Grandmaster` (`50g`)** | `7` | **`0`** | **`-7` (`-100%`)** | `s2` completely solves R21 vs GM! |
| **R20–R23 Cash Hoarding (`>=$1k`, `100g`)** | `11` (`5 GM + 6 PF`) | **`1`** (`1 GM + 0 PF`) | **`-10` (`-90.9%`)** | `s2` converts cash into defense instead of hoarding |
| **Avg Cash at R20–R23 Death (GM / PF)** | `$1,088` / `$3,059` | **`$425` / `$189`** | `-$663` / `-$2,870` | Dramatic cash-utilization gap |
| **R13 Start State (`10g` probe vs GM)** | `J=1.0, T=3.0, $3,103` | `J=1.0, T=3.1, $2,150` | `-$953` buffer | Lower R13 cash explains `s2`'s extra R13 fragility |
| **R20 Start State (`10g` probe vs GM)** | `J=1.0, T=9.29, SMFC=0.0` | **`J=1.0, T=11.22, SMFC=0.0`** | **`+1.93` Trip Darts** | Denser R20 defense survives R21 cleanly |
| **Defense & TB on Wins vs GM (`50g`)** | `J=1.00, T=16.7, SMFC=2.83, TB=0.39` | **`J=1.42, T=19.6, SMFC=2.23, TB=0.00`** | `+0.42 J, +2.9 T, -0.39 TB` | `s2` commits 100% of TBs & builds heavier Trip/Jugg wall |
| **Dart Placement Track-Coverage Percentile** | `66.8%` | **`72.3%`** | **`+5.5 pp`** | Better interior-ring placement DPS on `bloon_circles` |

#### Exact Explanation for R18 Reviewers

`r16_s2_moab` reached `73%` vs `70%` on `bloon_circles` for **four mutually reinforcing reasons** (all visible at game level):
1. **Eliminates R20–R22 cash hoarding (`-90.9%`):** Whereas `r16_s1_gen` dies on R21–R22 holding `$1,083–$6,369` unspent cash (`11` times per 100g), `r16_s2_moab` spends its cash immediately into Triple Darts & a 2nd Juggernaut (`1` hoard per 100g; `$425` avg cash at GM death vs `$1,088`, `$189` vs `$3,059` vs PF).
2. **Eliminates R21 deaths vs Grandmaster (`0` vs `7` in 50g):** Reaching R20 with `11.22` Triple Darts (vs `9.29`) and committing all Tower Boosts (`TB_left = 0.00` on wins vs `0.39`) carries `r16_s2_moab` past R21 every single time.
3. **Better interior-loop Dart placement (`72.3%` vs `66.8%` oracle coverage percentile):** Higher track coverage on `bloon_circles`' concentric rings gives higher sustained DPS per Dart against R21–R22 MOAB/BFB children.
4. **Why it stopped at `73%` instead of `85%+`:** `r16_s2_moab` enters R13 with `-$953` less cash (`$2,150` vs `$3,103`) and still suffers heavy R13–R14 `J=0` liquidation against ProFarm (`11` losses vs `1` for `r16_s1_gen` in 50g).

---

## Part 3: Concrete R18 Action Plan (Ready for Post-R17 Review)

If R17 Gen-8 still leaves any residual gap on `bloon_circles` / `battle_river` / `battle_park` / `yin_yang` / `mayan_temple`, the game-level forensics pinpoint **three surgical levers** targeting **`93.8%` (`60/64`)** of remaining OOD25 losses:

1. **Stop R13–R14 Juggernaut-Liquidation All-Ins on Long Tracks (`40.6%` of losses):**
   - `r16_s1_gen` already builds `J=1` by R13 in `10/10` games, then *sells* it on R13 to fund an all-in that fails on `sent_len > 1,900 px` tracks.
   - **Fix:** Increase training mix weight on long tracks (`vortex` `2,472 px`, `mondrian` `2,324 px`, `race_track` `2,117 px`, `marsh` `2,110 px`) against counter-rushing bots (`Grandmaster` + `ProFarm` + `DfaReferenceBot`) so the value function learns that selling your sole Lead-popping Juggernaut on R13 on a `>2,000 px` track has negative EV.
2. **Close the R20–R22 `SMFC=0` Cash-Hoarding Window (`53.1%` of losses; `25.0%` pure cash hoarding):**
   - Ensure R18 multi-map seeds include **R19–R22 MOAB/BFB mid-game forks on long `TRAIN_R14` maps** (`vortex`, `mondrian`, `race_track`) — mirroring how `r16_s2_moab` (trained with stronger MOAB/BFB late-game curriculum) slashed R20–R23 losses on `bloon_circles` by `-43.5%` and cash hoarding by `-90.9%`!
3. **Preserve `r16_s1_gen` R13 Cash Discipline (`$3,100` R13 entry) inside the Generalist (`s1`) Seed:**
   - Do *not* over-specialize `s1` into `s2`'s brittle R13 economy (`-8 pp` vs ProFarm on `bloon_circles`, `-27 pp` on `battle_park`); instead blend `s2`'s R20–R22 BFB/SMFC fork curriculum into `s1`'s multi-map pool so one generalist captures **both** `s1`'s R13 stability and `s2`'s R20–R22 survival.

---

## Reproducible CPU-Only Verification Commands

```powershell
# 1. Run full R17 btdb_live router dispatch, 5-map sim parity, UI mapping & CPU latency suite
$env:CUDA_VISIBLE_DEVICES=""; $env:RAYON_NUM_THREADS="2"; $env:OMP_NUM_THREADS="2"; $env:MKL_NUM_THREADS="2"
.\.venv\Scripts\python.exe tests/test_btdb_live_r17_parity.py

# 2. Example targeted CPU forensics reproduction (bloon_circles vs Grandmaster, 20g)
$env:CUDA_VISIBLE_DEVICES=""; $env:RAYON_NUM_THREADS="2"; $env:OMP_NUM_THREADS="2"; $env:MKL_NUM_THREADS="2"
.\.venv\Scripts\python.exe scripts/forensics_matchup.py `
  --ckpt-a checkpoints_r16_gen7/end_league/r16_s2_moab.pt `
  --bot-mode 21 `
  --map-path data/maps/bloon_circles.toml `
  --games 20 `
  --device cpu `
  --seed 91001 `
  --out-json logs/r17_live_audit/forensic_r16_s2_moab_bloon_circles_gm_20g.json
```
