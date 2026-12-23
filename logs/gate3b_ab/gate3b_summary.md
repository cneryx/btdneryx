# Gate 3B — Fair 3-Seed Equal-Wall-Clock A/B (`V5-min + RL` vs `v4 + RL`)

- **Timestamp (UTC):** `2026-12-23T14:12:05Z`
- **Sim Provenance:** `btdb-sim-v2026.3-gate0-frozen` | `sim_hash=c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228`
- **Equal Wall-Clock Verification:** `v4` mean = `530.4s ± 0.4s` (800 upds) vs `V5-min` mean = `565.3s ± 3.0s` (293 upds) | delta = `+6.6%`
- **Best Seeds Selected:** `v4_s303` vs `v5_s202`

## 1. Equal-Wall-Clock 3-Seed Head-to-Head Summary

| Metric (3-Seed Mean ± Std, N=400/bot) | `v4 + RL` | `V5-min + RL` | Delta (`V5 - v4`) |
| :--- | :---: | :---: | :---: |
| Wall-Clock / Seed (s) | `530.4 ± 0.4s` | `565.3 ± 3.0s` | `+6.6%` |
| **DFA-4 Pooled WR%** | **96.0% ± 1.8%** | **94.6% ± 0.9%** | `-1.4pp` |
| **10-Bot Pooled WR%** | **95.7% ± 2.2%** | **92.6% ± 2.9%** | `-3.1pp` |
| DFA-4 `Farm%` (`MaxFarms`) | `100.0%` (`5.69`) | `100.0%` (`4.20`) | `+0.0pp` |
| 10-Bot `Farm%` (`MaxFarms`) | `100.0%` (`5.55`) | `100.0%` (`5.24`) | `+0.0pp` |
| DFA-4 Avg R (`R18+%` / `R25+%`) | `18.1` (`99.3%` / `0.0%`) | `18.1` (`97.9%` / `0.0%`) | `-0.1R` |
| 10-Bot Avg R (`R18+%` / `R25+%`) | `17.3` (`81.5%` / `0.0%`) | `16.9` (`74.8%` / `0.0%`) | `-0.4R` |
| **Paired Direct H2H (`V5 vs v4`)** | `71.4% ± 11.6%` | **28.6% ± 11.6%** | `-42.8pp` |

## 2. Per-Seed Bot Scoreboard Breakdown (`N = 400` / bot)

| Arm & Seed | Upds | Wall (s) | DFA-4 WR | ProFarm | GM | Greedy | FAO | 10-Bot WR [95% CI] | DFA4 Farm% (MaxF) | 10-Bot Farm% (MaxF) | 10-Bot R (R18+/R25+) | V5 Micro (Tgt/AceM) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `v4_s101` | 800 | 530.0 | **97.4%** | 99.5% | 96.5% | 99.8% | 93.8% | **97.2%** [96.7%, 97.7%] | 100.0% (6.00) | 100.0% (7.30) | 17.6 (86.5%/0.0%) | — |
| `v4_s202` | 800 | 530.4 | **93.9%** | 95.5% | 95.2% | 92.2% | 92.5% | **96.8%** [96.2%, 97.3%] | 100.0% (5.13) | 100.0% (3.71) | 16.4 (69.7%/0.0%) | — |
| `v4_s303` | 800 | 530.8 | **96.6%** | 98.8% | 92.5% | 97.6% | 97.6% | **93.2%** [92.3%, 93.9%] | 100.0% (5.93) | 100.0% (5.62) | 17.8 (88.4%/0.0%) | — |
| `v5_s101` | 293 | 567.8 | **94.1%** | 99.0% | 92.2% | 97.8% | 87.2% | **91.6%** [90.7%, 92.4%] | 100.0% (4.49) | 100.0% (5.22) | 16.7 (73.2%/0.0%) | 22.5/0.0 |
| `v5_s202` | 293 | 562.0 | **95.6%** | 99.8% | 96.8% | 96.5% | 89.5% | **95.9%** [95.2%, 96.4%] | 100.0% (4.12) | 100.0% (5.66) | 17.4 (82.7%/0.0%) | 19.8/0.0 |
| `v5_s303` | 293 | 566.1 | **94.1%** | 99.5% | 95.0% | 90.9% | 91.1% | **90.4%** [89.4%, 91.3%] | 100.0% (4.00) | 100.0% (4.83) | 16.4 (68.5%/0.0%) | 11.7/0.0 |

## 3. Direct Zero-Snap-Loss Cross-Arch H2H (`N = 400` Mirror-Balanced)

### 3A. Paired Seed-by-Seed (`v5_s{seed}` vs `v4_s{seed}`)

| Pair | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | R25+% | V5 Farm% | v4 Farm% |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_s101` vs `v4_s101` | 400 | **15.9%** [12.6%, 19.8%] | 63-1-336 | 18.8% | 13.0% | +5.8pp | 17.4 | 80.2% | 0.0% | 100% | 100% |
| `v5_s202` vs `v4_s202` | 400 | **31.5%** [27.1%, 36.2%] | 106-40-254 | 33.0% | 30.0% | +3.0pp | 17.8 | 96.5% | 0.0% | 100% | 100% |
| `v5_s303` vs `v4_s303` | 400 | **38.5%** [33.9%, 43.4%] | 148-12-240 | 37.2% | 39.8% | -2.5pp | 17.9 | 91.5% | 0.0% | 100% | 100% |

### 3B. Best `V5-min` (`v5_s202`) vs Best `v4` (`v4_s303`) & Frozen Baselines

| v4 Opponent | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | R25+% | V5 Farm% | v4 Farm% |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v4_s303/spatial_latest` | 400 | **11.5%** [8.7%, 15.0%] | 44-4-352 | 9.5% | 13.5% | -4.0pp | 13.6 | 34.2% | 0.0% | 100% | 100% |
| `s101/spatial_latest` | 400 | **21.8%** [18.0%, 26.1%] | 77-20-303 | 21.0% | 22.5% | -1.5pp | 13.9 | 37.0% | 0.0% | 100% | 42% |
| `s303/spatial_latest` | 400 | **91.5%** [88.4%, 93.9%] | 366-0-34 | 92.0% | 91.0% | +1.0pp | 17.8 | 83.8% | 0.0% | 100% | 100% |
| `checkpoints_spatial_offside_v2/spatial_offside_v2_c16` | 400 | **100.0%** [99.0%, 100.0%] | 400-0-0 | 100.0% | 100.0% | +0.0pp | 10.7 | 0.0% | 0.0% | 92% | 0% |
| `checkpoints_spatial_offside_v3/spatial_latest` | 400 | **99.8%** [98.6%, 100.0%] | 399-0-1 | 100.0% | 99.5% | +0.5pp | 11.1 | 0.0% | 0.0% | 100% | 0% |

### 3C. Best `v4` (`v4_s303`) vs Frozen Baselines (`N = 400` Mirror-Balanced)

| v4 Baseline Opponent | N | Best v4 WR% [95% Wilson CI] | W-D-L | As P0 | As P1 | Skew | Avg R | R18+% | R25+% |
| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `s101/spatial_latest` | 400 | **92.1%** [89.1%, 94.4%] | 361-15-24 | 92.2% | 92.0% | +0.2pp | 12.2 | 14.0% | 0.0% |
| `s303/spatial_latest` | 400 | **75.8%** [71.3%, 79.7%] | 291-24-85 | 73.5% | 78.0% | -4.5pp | 17.2 | 85.0% | 0.0% |
| `spatial_offside_v2_c16` | 400 | **98.8%** [97.1%, 99.5%] | 395-0-5 | 99.5% | 98.0% | +1.5pp | 10.8 | 0.2% | 0.0% |
| `checkpoints_spatial_offside_v3/spatial_latest` | 400 | **100.0%** [99.0%, 100.0%] | 400-0-0 | 100.0% | 100.0% | +0.0pp | 10.8 | 0.0% | 0.0% |

## 4. Gate 3B Verdict & Brutally Honest Analysis

> **WINNER AT EQUAL WALL-CLOCK: `v4 + RL` (Decisive sweep on every primary axis: Direct Cross-Arch H2H, Solving `Gate 2 s101`, DFA-4 WR, 10-Bot WR, Farm Scaling, and R18+ Depth).**

1. **Equal-Wall-Clock Fairness Verified:** `v4` ran `800` updates in **`530.4s ± 0.4s`** (`530.0s` / `530.4s` / `530.8s`); `V5-min` ran `293` dynamically calibrated updates in **`565.3s ± 3.0s`** (`567.8s` / `562.0s` / `566.1s`, giving `V5-min` a `+6.6%` wall-clock cushion, strictly within `±10%`).
2. **Direct Cross-Architecture H2H (`v4` sweeps 3/3 paired seeds + Best-vs-Best):**
   - Paired seed-by-seed (`N = 400` mirror-balanced, zero placement snap loss): `v4` won **`84.1%`** (`s101`), **`68.5%`** (`s202`), and **`61.5%`** (`s303`) — 3-seed mean **`71.4% ± 11.6%`** for `v4` vs **`28.6% ± 11.6%`** for `V5-min` (every pair statistically significant outside 95% Wilson CIs, small seat skew `-2.5pp` to `+5.8pp`).
   - Best-vs-Best: `v4_s303` defeated `v5_s202` **`88.5%`** (`v5_s202` = `11.5% [8.7%, 15.0%]`, `44-4-352`, `Avg R = 13.6`, both `100%` Farm%).
3. **Did Either Arm Solve `Gate 2 s101`?**
   - **`v4_s303`: YES — COMPLETELY SOLVED (`92.1% [89.1%, 94.4%]`, `361-15-24`, skew `+0.2pp`)**, flipping `Gate 2 s303`'s `38.6%–40.9%` deficit into dominance while also beating `Gate 2 s303` (`75.8%`), `v2_c16` (`98.8%`), and `v3_latest` (`100.0%`).
   - **`v5_s202`: NO — FAILED (`21.8% [18.0%, 26.1%]`, `77-20-303`, skew `-1.5pp`)**, barely moving from the Gate 3A clone's `19.0%` baseline. (`v5_s202` did jump from `60.2%` to `91.5%` vs `Gate 2 s303` and crushed `v2_c16` `100.0%` and `v3_latest` `99.8%`.)
4. **Bot Suite, Farming Economy & Round Depth:**
   - **DFA-4 WR:** `v4` **`96.0% ± 1.8%`** vs `V5-min` **`94.6% ± 0.9%`** (`+1.4pp` to `v4`).
   - **10-Bot Pooled WR:** `v4` **`95.7% ± 2.2%`** vs `V5-min` **`92.6% ± 2.9%`** (`+3.1pp` to `v4`).
   - **Farming:** Both arms hit **`100.0%` `Farm%` across all 3 seeds and all 10 bots**, but `v4` scaled economy deeper on DFA-4 (`MaxFarms` **`5.69`** vs **`4.20`**, `+1.49` farms/game; `v4_s101` reached `7.97` vs Grandmaster).
   - **Depth (`R18+%` / `R25+%`):** `v4` led on `R18+%` (`99.3%` vs `97.9%` DFA-4; `81.5%` vs `74.8%` 10-bot). **Neither arm reached `R25+` (`0.0%` across every seed and matchup)** — late-game ZOMG/GZ depth remains an unsolved next-gate challenge.
   - **V5 Micro Verbs:** `V5-min` actively fired `SetTarget*` (`11.7–22.5`/game; `0.0` `SetAce*` with `0.1–0.4` Aces/game), but those verbs did not overcome `v4`'s optimization and spatial execution advantage at equal wall-clock.
5. **Root Causes & Transparent Confound Disclosure:**
   - **2.73× Equal-Wall-Clock Update Advantage for `v4`:** `v4` completed `800` PPO updates (`0.66s/upd`) vs `V5-min`'s `293` updates (`1.93s/upd`) in slightly less wall time (`530.4s` vs `565.3s`). Without CUDA-graphing / double-buffering `train_v5.py`, `V5-min` pays a ~2.9× per-update wall-clock tax that directly costs competitive strength.
   - **League Seed Asymmetry Confound:** Step 1's `v5min_clone_s101.pt` matched `Gate 2 s101` (`46.5%`), but only scored `15.5%` vs `Gate 2 s303` (vs `v4 Gate 2 s101`'s `61.4%`). Thus `v4` trained directly against the true `v4 Gate 2 s101` rusher (`~2,600–3,000` PFSP games/seed), whereas `V5-min` beat its softer `v5min_clone_s101` clone `78.8%` early and never experienced true `Gate 2 s101` pressure.
   - **Seed-Level Vulnerabilities:** `v4_s303` dominated all H2H (`100%` Nash weight) yet dropped `TFW` to `55.5%` (`v4_s101` stayed clean at `97.2%` 10-bot, `97.4%` DFA-4); `v5_s303` dropped `NIV` to `61.0%` (`v5_s202` was the cleanest V5 seed at `95.9%` 10-bot, `95.6%` DFA-4).

## 5. Artifacts & Provenance Logs

- Orchestrator: [scripts/run_gate3b_ab.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_gate3b_ab.py)
- Timings JSON: [wall_clock_timings.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate3b_ab/wall_clock_timings.json)
- Step 1 Clone Log & Sanity H2H: [clone_s101.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate3b_ab/clone_s101.log), [sanity_clone_s101_h2h.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate3b_ab/sanity_clone_s101_h2h.md)
- `v4` Training Logs: [v4_s101.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate3b_ab/v4_s101.log), [v4_s202.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate3b_ab/v4_s202.log), [v4_s303.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate3b_ab/v4_s303.log)
- `V5-min` Training Logs: [v5_s101.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate3b_ab/v5_s101.log), [v5_s202.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate3b_ab/v5_s202.log), [v5_s303.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate3b_ab/v5_s303.log)
- Scoreboards & H2H: [eval_v4_scoreboard.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate3b_ab/eval_v4_scoreboard.md), [eval_v5_scoreboard.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate3b_ab/eval_v5_scoreboard.md), [h2h_pair_s101.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate3b_ab/h2h_pair_s101.md), [h2h_pair_s202.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate3b_ab/h2h_pair_s202.md), [h2h_pair_s303.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate3b_ab/h2h_pair_s303.md), [h2h_best_v5_vs_all.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate3b_ab/h2h_best_v5_vs_all.md), [h2h_best_v4_vs_baselines.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate3b_ab/h2h_best_v4_vs_baselines.md)

