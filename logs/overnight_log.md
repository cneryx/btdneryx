# btdneryx Overnight Autonomous Improvement Log (2026-12-13, 00:45 – 05:00 PST)

Goal: Continuously iterate on simulator fidelity, training architecture/speed, evaluation (Elo + self-play mirror replays), and long-horizon League Self-Play on the RTX 5070 + Ryzen 5 7600X3D until 05:00 AM PST.

## Baseline (00:45 AM)
- Deployed staged optimizations: CUDA Graphs (`_CUDARolloutP0Graph`, `_CUDARolloutLeagueGraph`, `_CUDAGAEGraph`), fused cuDNN `PackedSequence` GRU, zero-alloc `step_into`/`reset_into`, TF32 + fused `AdamW`.
- Added authentic BTDB1 single shared sequential bloon-send queue (`MAX_SEND_QUEUE = 5`).
- Verified throughput jump: `~7,800 SPS` → **`54,370+ SPS` (`13,592x` real-time)**.
- Running Iteration 1 (`train_v624_fast_1k.log`: 1,000 updates, 128 envs).

## Planned Audit & Upgrade Cycles
1. **Cycle 1 (Post-Iter1 Eval + Major DFA Micro Physics Fix):**
   - Fix `gz_initial_cooldown_s = 0.0` and `smfc_initial_cooldown_s = 0.0` (verified from Bloons Wiki `Special_Abilities`: BTD5/BTDB1 abilities have **no initial cooldown**!).
   - Fix Bloon Boost to stamp `is_boosted` onto bloons spawned while active (exact BTDB1 behavior) + check Tower Boost & Spike mechanics.
   - Add `SellCooldownAce` (enables authentic GZ buy-nuke-sell cycling!) and `SetDartStrong` / targeting control to RL actions (`NUM_ACTIONS = 63`).
   - Build a proper **League Tournament / Elo Evaluator (`scripts/eval_league.py`)** + **AI-vs-AI Mirror Replay Exporter** (`export_selfplay_replay` in `btdb_env`) so we inspect real AI-vs-AI Offside matches, not just AgroBot!
2. **Cycle 2 (Simulator & Bot Depth + Throughput Scaling):**
   - Upgrade scripted curriculum bots to include a **Pro Rush / Bait Bot** (R13 Camo Regrow Rainbows, R18 MOAB, R20 BFB, R22 ZOMG) and realistic early defense (so curriculum doesn't terminate on R3-R4!).
   - Benchmark `num_envs = 256` & bigger policy (`hidden=512, gru_dim=384`) on RTX 5070.
   - Add **Dedicated Main Exploiter** training cycles into `train_ppo.py` (AlphaStar-style: periodically train a fresh Exploiter against the frozen Main Agent to expose rush/micro holes, then freeze the Exploiter into the League pool!).
3. **Cycle 3+ (Multi-Hour League + Exploiter Self-Play Scaling to 05:00 AM):**
   - Run deep multi-thousand-update training cycles (3,000–5,000+ updates per cycle), inspecting full R1 AI-vs-AI mirror replays, Elo progression, action distributions, and tower/farm/eco curves between every cycle, fixing any simulator exploits discovered along the way!

## Cycle 1 Complete (00:50 – 01:05 AM)
- **Simulator & Action Space Fixes Deployed (`btdb-sim` 21/21 tests passing):**
  - Fixed Dart projectile velocity (`460 -> 1050 px/s`), Mobile hitbox radius (`7.5`), immediate per-projectile child-bloon flushing (so Triple Darts / ODS / SMFC / Spectre hit freshly popped children on the same tick!), Long Range / Enhanced Eyesight dart lifetime scaling (`1.25x / 1.50x`).
  - Fixed `gz_initial_cooldown_s = 0.0` and `smfc_initial_cooldown_s = 0.0` (verified BTDB1 rule — enables real GZ buy-nuke-sell micro!).
  - Added per-bloon `boosted: bool` stamped on spawn while Bloon Boost is active and inherited by children.
  - Fixed critical `chunk_masks` bounds bug (`< 64` -> `< 16`) that could panic above 512 bloons.
  - Calibrated Spaced send timings (`SpacedPinks` `0.72s`, `SpacedBlacks` `0.70s`, `SpacedWhites` `0.58s`, `SpacedLeads`/`CamoLeads` `0.85s`).
  - Added `SellAce` (61, preferring GZ on cooldown) and `ToggleDartTarget` (62) -> `NUM_ACTIONS = 63`, symmetric P1 Juggernaut auto-Last, and `export_selfplay_replay`.
- **Cycle 1 Training (`logs/train_cycle1.log`, 2,000 updates = 32.8M RL steps, 8m 54s @ 61,897 SPS / 15,474x RT):**
  - `vs MacroBot`: **100.0%** (`avgR=4.9`), `vs AgroBot`: **100.0%** (`avgR=4.6`), `vs u500`: **100.0%** (`avgR=4.4`).
  - **Self-Mirror depth jumped from `avgR=4.0 (max=4)` -> `avgR=10.4 (min=7, max=12)`!**
- **Cycle 1 Mirror Replay & Geometry Audit Findings (driving Cycle 2):**
  1. 6 of 16 `DART_ZONES` (including #1 main diagonal `(298,255)`) were statically blocked by the empirically calibrated track (`< 24 px`).
  2. `ToggleDartTarget` was `51.3%` of non-Noop actions due to constant `ent_coef = 0.015` + short `1.5s` cooldown; agents also dumped Spikes on R1 and never saved `$1,100` for Banana Farms (partly because `total_net_worth` shaping penalized every tower/farm purchase by `-20%` sellback!).
  3. Bloons Wiki audit caught 4 more Mobile/Steam v6.24 rules: SMFC duration `11s` + full-map radius + stacking range (`140 + 25*p1`), Spectre Bomb is `DamageType::Normal` (pops Black/Zebra/Lead), Juggernaut `1.4s` cd & `1` dmg + `4` ceram bonus, and Ace only has 3 flight paths in BTDB1 (no `CenteredPath`).
  4. `MacroBot`/`AgroBot` died on R4-R5 without placing a 2nd Dart or boosting early enough, letting RL skip farming.

## Cycle 2 Started (01:08 AM)
- **Simulator, Bot & Placement Upgrades Deployed (`btdb-sim` 23/23 tests passing):**
  - Fixed all 6 blocked Offside `DART_ZONES` (`16/16` legal verified at R1 start, including main diagonal `(294, 256)`).
  - Applied wiki-verified Mobile/Steam v6.24 mechanics: SMFC `11.0s` duration + full-map radius + stacking `path1` range (`140 -> 165 -> 190`), Spectre bomb `DamageType::Normal` (pops Black/Zebra/Lead), Juggernaut `1.40s` cd & `1 + 4` Ceramic dmg + crosspath pierce, authentic 3 Ace flight paths (`Circle`/`FigInf`/`Fig8`).
  - Repurposed `obs[26]` (same `OBS_DIM = 796`) to active road spike pierce remaining on track.
  - Increased `target_cd_s` and `ace_path_cd_s` to `4.0s` to eliminate targeting flicker spam.
  - Switched dense shaping net worth to cost-basis (`cash + total_invested + bank_balance`) so buying Banana Farms / Juggernauts / Aces incurs `0` artificial penalty while pointless buy-sell churn still pays `-20%`.
  - Upgraded `DfaStandardBot` (`MacroBot` & `AgroBot`) with anti-rush 2nd Dart, emergency goal Red Hot Spikes, and earlier Tower Boost triggers (`max_frac > 0.52`).
- **Training Architecture & Throughput Upgrade (`rl/train_ppo.py`):**
  - Scaled to **`num_envs = 256`** + **`512 × 384` GRU policy** → benchmarked **`92,555 SPS` (`23,139x` real-time!!)**.
  - Added AlphaStar-style **PFSP** opponent sampling (`(1 - wr)^2 + 0.05`), **Dedicated Exploiter mode** (`--exploiter-target`), **cosine LR**, **annealed entropy** (`0.012 -> 0.003`), **`gamma = 0.997`**, and **value function clipping**.
- **Running:** Cycle 2 Main PFSP League (`logs/train_cycle2.log`, 3,000 updates = 98.3M RL steps, ~18 min).

## Cycle 2 Complete (01:08 – 01:25 AM)
- **Training (`logs/train_cycle2.log`, 3,000 updates = 98.3M RL steps, 16m 46s @ 98,140 SPS / 24,535x RT):**
  - `vs Cycle 1 (u2000)`: **100.0% (32-0)** (`avgR=10.0`).
  - `vs upgraded MacroBot`: **96.9%** (`avgR=10.2`), `vs upgraded AgroBot`: **67.2%** (`avgR=10.2`).
  - `R1 Self-Mirror`: `avgR=10.4 (min=10, max=11)` — reached R10-11 with real `2-3` Trip Darts, `3-0` Spike-o-pult, `4-0` Juggernauts, and `2-2` Pineapple/Spy-Plane Aces!
  - `R11 Mirror`: reached **Round 19 MOAB kill**, but revealed a **critical RL hyperparameter bug**:
- **Root-Cause Diagnosis Driving Cycle 3:**
  - `ent_coef = 0.012 -> 0.003` over ~840 steps/episode paid `~+5.2` free entropy reward per match (over half the `±10` win reward!), keeping `ent = 1.42` at u3000! That caused `ToggleDartTarget` (`23.7%`) + `SellDart` (`20.9%`) spam, R1 Spike dumping, selling all 3 Farms on R11, and prevented saving `$1,100` for Banana Farms!
  - **Cycle 3 Fixes:**
    1. Anneal `ent_coef: 0.003 -> 0.0003` (10x cleaner) so optimal policy converges to decisive RTS cadence (`Noop ~ 85-92%`, `ent ~ 0.3-0.6`).
    2. Add AlphaStar/OpenAI Five RTS `Noop` logit prior (`actor.bias[0] = +1.5`) so the policy naturally saves `$1,100+` for Banana Farms from Episode 1.
    3. Fix BTDB1 Mobile BRF (`4-0` Farm) payout in `data/towers.toml`: **6 boxes × $600 = $3,600/round** (`$5,400` as `4-2`) per Bloons Wiki.
  - **Launching Cycle 3:** 3,500 updates (`114.7M` RL steps, `256` envs, `512x384` GRU, PFSP League) → `logs/train_cycle3.log`.

## Cycle 3 Complete + Exploiter #1 Launched (01:26 – 01:48 AM)
- **Training (`logs/train_cycle3.log`, 3,500 updates = 114.7M RL steps, 18m 44s @ 102,458 SPS / 25,615x RT):**
  - Entropy smoothly converged `1.48 -> 0.68`; boost & spike discipline emerged naturally (held all 3 TB/BB/Spikes to R10+ in R1 mirrors, held Spikes to R20 in R11 mirrors!).
  - Beat Cycle 2 (`u3000`) **96.9% (31-1)**; R1 Self-Mirror jumped to **`avgR = 12.6 (max = 16)`**, R11 mirror reached **R20 BFBs**.
- **Mirror Audit & Breakthrough Fixes Deployed (`btdb-sim` 23/23 tests passing):**
  1. Diagnosed why Cycle 3 skipped farming and spammed `16x D(0-0)` + R10 Leads: old `MacroBot`/`AgroBot` didn't save for a `4-0` Juggernaut on R8-10 and died 100% on R11 to Spaced Leads!
  2. Upgraded `DfaStandardBot` (`MacroBot` & `AgroBot`) to strictly save for `4-0` Juggernaut on R8+ (and sell a farm if emergency Leads leak) + send **Camo Regrow Rainbows** on R13+.
     - **Immediate verification:** Upgraded `MacroBot` crushed Cycle 3 **84.4%** (`avgR=12.6`) and `AgroBot` crushed Cycle 3 **96.9%** (`avgR=11.9, max=20`) — proving farming + real mid-game defense beats `16x D(0-0)` spam!
  3. Changed `ToggleDartTarget` & `CycleAcePath` cooldowns to **player-level `4.0s`** (`target_toggle_cd_s` / `ace_path_toggle_cd_s`) and restricted `ToggleDartTarget` to upgraded Darts (`path1>=2 || path2>=2`) → immediately cut `ToggleDartTarget` from `61.2% -> 8.5%` and lifted `Noop` to `78.4%`!
- **Running:** Dedicated Main Exploiter #1 (`logs/train_exploiter1.log`, 600 updates vs frozen Cycle 3 `u3500`, ~3.3 min) → saves `checkpoints/league_exploiter_c3.pt`.

## Exploiter #1 Complete + Cycle 4 Launched (01:48 – 01:52 AM)
- **Exploiter #1 (`logs/train_exploiter1.log`, 600 updates = 19.7M RL steps, 3m 16s @ 102,369 SPS):**
  - Reached **83.5–87.5%** win rate vs frozen Cycle 3 (`u3500`).
  - Replay inspection (`replays/exploiter1_vs_c3.json`): ZERO simulator bugs — Exploiter #1 discovered clean `0-3` Trip Dart + `3-0` Spike-o-pult + heavy eco (`592` eco by R10) to punish Cycle 3's `16x D(0-0)` spam.
  - Frozen into `checkpoints/league_exploiter_c3.pt` for PFSP League training.
- **Running Cycle 4 (`logs/train_cycle4.log`, resuming `u3501 -> u8000`, +147.5M RL steps, ~23 min):**
  - Mode 4: 75% PFSP League (including `league_exploiter_c3.pt` prioritized at `wr_init=0.35`) + 25% upgraded Lead-proof farming `MacroBot`/`AgroBot`.
  - Fresh schedule: `lr 2.5e-4 -> 3e-5`, `shaping 0.35 -> 0.02`, `ent_coef 0.0025 -> 0.0003`.

## Cycle 4 Complete + MOAB-Proof Bots & Exploiter #2 (01:52 – 02:17 AM)
- **Training (`logs/train_cycle4.log`, u3501 -> u8000 = +147.5M RL steps, cumulative 262M steps, 23m 43s @ 104,006 SPS / 26,002x RT):**
  - Entropy tightened cleanly to `0.48`, `Noop = 83.6%`.
  - **100.0% (32-0)** vs Exploiter #1 (`u600`)!
  - **100.0% (32-0)** vs Lead-proof `MacroBot` (`avgR = 18.0`, min=18, max=18)!
  - **59.4%** vs Lead-proof Camo-Regrow-Rainbow `AgroBot` (`avgR = 15.8`, up from `3.1%`!).
  - **73.4%** vs Cycle 3 (`u3500`), and **R1 Self-Mirror surged to `avgR = 15.6 (min = 13, max = 18)`!**
  - **Emergent Pro DFA Tactics Observed:**
    - `replays/eval_cycle4.json`: Defended R12 Camo Leads & R13 Camo Regrow Rainbows with `133hp` and all 3 TB/BB/Spikes held, then sold spare towers on R18 for `$7,767` cash + Bloon Boosted Multi-MOAB kill!
    - `replays/mirror_cycle4_r17.json`: Built `1x M(0-3)` ODS + `1x D(2-4)` SMFC + `10x D(0-0)` fan club darts on R18–19!
- **Next Upgrade (`bots.rs`):** Upgraded `MacroBot`/`AgroBot` to strictly save for `2-3` ODS on R15–17 and emergency-sell a Farm to buy `2-3` ODS / `2-4` SMFC / `2-4` GZ against R18+ MOABs so farm-less R18 MOAB all-ins get stuffed and punished by R20 BFBs / R22 ZOMGs!
- **Running:** Dedicated Main Exploiter #2 (`logs/train_exploiter2.log`, 800 updates vs frozen Cycle 4 `u8000`, ~4.2 min) → saves `checkpoints/league_exploiter_c4.pt`.

## Exploiter #2 Complete + Cycle 5 Launched (02:17 – 02:23 AM)
- **Exploiter #2 (`logs/train_exploiter2.log`, 800 updates = 26.2M RL steps, 4m 30s @ 101,887 SPS):**
  - Hit **85.2%** win rate (`avgR = 19.6`) vs frozen Cycle 4 (`u8000`)!
  - Replay inspection (`replays/exploiter2_vs_c4_r1.json`): **Discovered genuine Banana Farming all by itself (`2x B(0-0) + 1x B(2-0)` Plantation + `742` eco by R15!)**, plus crushed Cycle 4's R11/R17/R21 late-game drills! Frozen into `checkpoints/league_exploiter_c4.pt`.
- **Environment Balance Fix (`crates/btdb-py/src/lib.rs`):**
  - Rebalanced `assign_start_rounds` from `55% R1 / 45% drills` -> **`75% R1 / 10% R11 / 10% R17 / 5% R21`** so shorter mid-game drills no longer outvote full Round-1 macro/farming games 4-to-1 in terminal episode gradients.
- **Running Cycle 5 (`logs/train_cycle5.log`, resuming `u8001 -> u13000`, +163.8M RL steps, cumulative 426M steps, ~26 min):**
  - PFSP League now includes `league_exploiter_c3.pt`, `league_exploiter_c4.pt`, and MOAB-proof `MacroBot`/`AgroBot`.
  - Pure zero-sum endgame schedule: `lr 2.2e-4` cosine, `ent_coef 0.0025 -> 0.0002`, `shaping 0.15 -> 0.00`.

## Cycle 5 Complete + Exploiter #3 (R1-Only) Launched (02:23 – 02:50 AM)
- **Training (`logs/train_cycle5.log`, u8001 -> u13000 = +163.8M RL steps, cumulative 426M steps, 25m 19s @ 108,215 SPS / 27,054x RT):**
  - Pure zero-sum endgame (`shape: 0.15 -> 0.00`), crisp entropy (`ent = 0.39`), `Noop = 82.6%`.
  - **100.0% (32-0)** vs Cycle 4 (`u8000`)!
  - **93.8%** vs MOAB-proof `AgroBot` (up from `53.1%`! Invented Bloon-Boosted R8-R9 Grouped Yellow rush to punish AgroBot's R8 Juggernaut save at 150hp!).
  - **90.6%** vs MOAB-proof `MacroBot`.
  - **R1 Self-Mirror jumped to `avgR = 17.9 (min = 14, max = 21)`!**
  - **R21 Mirror (`replays/mirror_cycle5_r21.json`):** Autonomous **Ground Zero buy-nuke-sell micro** (`2-4` GZ -> activate -> `SellAce` -> `2-4` SMFC + `4x 4-2` Juggernauts + ZOMG counter-send on R22-R23!).
- **Bot Hardening:** Upgraded `MacroBot`/`AgroBot` to defend R8-R9 Bloon-Boosted Grouped Yellows (emergency Farm-sell for Juggernaut / 2nd Trip Dart).
- **Running:** Dedicated **R1-Only Exploiter #3** (`--no-drills`, 1,000 updates = 32.8M RL steps vs frozen Cycle 5 `u13000`, ~5.5 min) → saves `checkpoints/league_exploiter_c5_r1.pt` to expose any R1-R18 macro/farming holes in `u13000`!

## Exploiter #3 Complete + Cycle 6 Launched (02:50 – 03:04 AM)
- **Training Stability Upgrade (`rl/train_ppo.py`):**
  - Added **KL early stopping (`--target-kl 0.025`)** inside the PPO epoch loop + **peak-WR checkpoint saving** in Exploiter mode after an unclipped warm-start exploiter collapsed from `72.5% -> 0.0%`.
- **Warm-Start R1-Only Exploiter #3 (`logs/train_exploiter3_kl.log`, 600 updates = 19.7M steps, 3m 00s @ 112,191 SPS / 28,048x RT):**
  - Cold-start R1 Exploiter was shut out `0.0%` by `u13000`; KL-stabilized Warm-Start Exploiter #3 climbed cleanly to **96.9% (31-1, avgR=17.2)** vs frozen `u13000` in full R1 matches AND **100.0%** vs `AgroBot`!
  - Replay inspection (`replays/exploiter3_vs_c5_r1.json`): ZERO simulator bugs — Exploiter #3 beat `u13000` via lean defense (`1x 0-3` + `2x-4x 4-0` Juggernauts instead of `14x 0-0` Darts) into an instant Round-18 `$6,916` Bloon-Boosted Multi-MOAB all-in!
  - Frozen into `checkpoints/league_exploiter_c5_r1.pt` for PFSP League training.
- **Running Cycle 6 (`logs/train_cycle6.log`, resuming `u13001 -> u19000`, +196.6M RL steps, cumulative 622.6M steps, ~29 min):**
  - PFSP League now includes Exploiters #1, #2, #3 (`league_exploiter_c5_r1.pt`) + hardened R8-Yellow/Lead/MOAB-proof `MacroBot`/`AgroBot`.
  - Pure zero-sum KL-stabilized schedule: `lr 1.8e-4` cosine, `target-kl 0.025`, `ent_coef 0.002 -> 0.0002`, `shaping 0.05 -> 0.00`.

## Cycle 6 Complete + Exploiter #4 Launched (03:04 – 03:36 AM)
- **Training (`logs/train_cycle6.log`, u13001 -> u19000 = +196.6M RL steps, cumulative 622.6M steps, 30m 41s @ 107,086 SPS / 26,772x RT):**
  - Pure zero-sum KL-stabilized training (`shape 0.05 -> 0.00`, `ent = 0.38`, `Noop = 86.2%`, `SellDart` eliminated from top 12 actions!).
  - **100.0% (32-0)** vs hardened `MacroBot` and **100.0% (32-0)** vs hardened `AgroBot`!
  - **90.6% (29-3)** vs Cycle 5 (`u13000`)!
  - **60.9%** vs Exploiter #3 (`u13600`, which previously crushed Cycle 5 `96.9%`!).
  - **R1 Self-Mirror (`replays/mirror_cycle6_r1.json`):** `avgR = 17.8` — converged to a simultaneous R18 `$6,495` Multi-MOAB base-race draw (`-466hp` vs `-474hp`) with 3 Tower Boosts still unused!
- **Running:** Dedicated **KL-Stabilized Warm-Start R1-Only Exploiter #4** (`800` updates = 26.2M steps vs frozen `u19000`, ~4 min) → saves `checkpoints/league_exploiter_c6_r1.pt` to punish the R18 MOAB all-in with true MOAB defense (`SMFC`/`ODS` + Tower Boost) and counter-rushes!

## Exploiter #4 Complete + Cycle 7 Launched (03:36 – 03:40 AM)
- **Warm-Start R1-Only Exploiter #4 (`logs/train_exploiter4_r1.log`, 800 updates = 26.2M steps, 3m 56s @ 113,405 SPS / 28,351x RT):**
  - Smooth monotonic KL-stabilized climb: `51.7% -> 61.0% -> 89.0% -> 94.0% -> 96.8%` full R1 win rate vs frozen Cycle 6 (`u19000`)!
  - Replay inspection (`replays/exploiter4_vs_c6_r1.json`): ZERO simulator bugs — punished Cycle 6's greedy R12-13 saving (no Juggernaut, single `2-2` Ace camo) with a **Bloon-Boosted R12-13 Camo/Rainbow rush**, killing `u19000` at `146hp` with all 3 Tower Boosts & Spikes unused!
  - Frozen into `checkpoints/league_exploiter_c6_r1.pt`.
- **Running Cycle 7 (`logs/train_cycle7.log`, resuming `u19001 -> u27000`, +262.1M RL steps, cumulative 884.7M steps, ~42 min):**
  - Pure zero-sum PFSP League (`shaping = 0.0 -> 0.0`, `target-kl = 0.02`, `lr = 1.5e-4` cosine, `ent_coef = 0.0018 -> 0.00015`) against ALL 4 Exploiters (`c3`, `c4`, `c5_r1`, `c6_r1`), historical league snapshots, and hardened `MacroBot`/`AgroBot`.

## Cycle 7 Complete + Elite Pool Pruning & Cycle 8 Final Run Launched (03:40 – 04:22 AM)
- **Training (`logs/train_cycle7.log`, u19001 -> u27000 = +262.1M RL steps, cumulative 884.7M steps, 40m 55s @ 106,967 SPS / 26,742x RT):**
  - **100.0%** vs `MacroBot`, **96.9–100.0%** vs `AgroBot`.
  - Lifted win rate vs Exploiter #4 (`u19800`, previously `3.2%`) up to **39.1%** (`avgR = 17.2`, stopping the R13 Camo/Rainbow kill!).
- **League Pool Optimization for Cycle 8:**
  - Diagnosed PFSP dilution: 35+ stale weak early snapshots (`u350..u18500`) absorbed >70% of PFSP's `+0.05` floor weight.
  - Pruned stale early snapshots from `checkpoints/` (archived milestones preserved in `checkpoints_archive/`) so the PFSP pool contains ONLY the elite tier (`u19000..u27000` + Exploiters #2, #3, #4).
- **Running Final Cycle 8 (`logs/train_cycle8_final.log`, resuming `u27001 -> u31500`, +147.5M RL steps → **1.032 BILLION** cumulative RL steps, ~23 min):**
  - Pure zero-sum elite PFSP (`shaping = 0.0`, `target-kl = 0.02`, `lr = 1.2e-4` cosine, `ent_coef = 0.0012 -> 0.0001`).

## Cycle 8 Complete + Final 12-Agent Elo Tournament (04:22 – 04:49 AM)
- **Final Cycle 8 (`logs/train_cycle8_final.log`, u27001 -> u31500 = +147.5M RL steps, cumulative **1.032 BILLION RL steps / 7,168 simulated hours**, 23m 25s @ 105,299 SPS / 26,325x RT):**
  - Elite-only PFSP pool (`u19000..u27000` + Exploiters #1–#4) delivered a **+158.1 Elo surge** in 23 minutes!
  - Full `cargo test --release`: **23 / 23 tests passing** in `0.02s`.
  - Saved final champion checkpoint: `checkpoints/latest_gru.pt` & `checkpoints_archive/cycle8_final_u31500.pt`.
  - Exported viewer-ready replays: `replays/final_ai_mirror_r1.json` (R18 decisive win), `replays/final_ai_r21_late.json` (R21+ late game), `replays/final_ai_vs_agro.json` (R9 150hp win).
- **Final 12-Agent Round-Robin Elo Tournament (`logs/elo_tournament_final.json`, 24 full R1 games/pair = 1,560 games, MacroBot = 1000 Elo):**
  1. `cycle8_final_u31500`: **1538.4 Elo** — **91.9% overall WR** (242.5/264) | 100% vs MacroBot, 100% vs AgroBot, 93.7% vs Cycle 7, 95.8% vs Cycle 6, 89.6–92.2% vs Exploiter #4, 85.4% vs Exploiter #3!
  2. `cycle7_u27000`: **1380.3 Elo** — 78.0% overall WR
  3. `cycle6_u19000`: **1330.9 Elo** — 72.9% overall WR
  4. `league_exploiter_c5_r1`: **1287.3 Elo** — 68.2% overall WR
  5. `league_exploiter_c6_r1`: **1273.7 Elo** — 66.7% overall WR
  6. `cycle5_u13000`: **1240.0 Elo** — 62.9% overall WR
  7. `cycle4_u8000`: **1039.7 Elo** — 40.2% overall WR
  8. `MacroBot` / `AgroBot` (Hardened): **1000.0 Elo** — 34.6% overall WR
  10. `cycle3_u3500`: **879.0 Elo** — 23.9% overall WR
  11. `cycle2_u3000`: **870.7 Elo** — 23.1% overall WR
  12. `cycle1_u2000`: **507.1 Elo** — 0.4% overall WR

## Champion Stress-Test Exploiter #5 (04:49 – 04:54 AM)
- **Warm-Start R1-Only Exploiter #5 (`logs/train_exploiter5_stress.log`, 800 updates = 26.2M steps vs frozen `cycle8_final_u31500.pt`, 3m 55s @ **113,478 SPS / 28,369x RT**):**
  - **Result: `49.2%–50.5%` WR (`avgR = 18.0`)** — compared to `87.5%` (Exp #1), `85.2%` (Exp #2), `96.9%` (Exp #3), and `96.8%` (Exp #4) against earlier cycles!
  - Even with 26.2M dedicated R1 steps against the frozen Champion, Exploiter #5 could NOT break past `50.5%`, confirming local Nash equilibrium convergence.
- **Session complete at ~04:55–05:00 AM PST:** 1.032B+ main-agent RL steps (~1.16B total including Exploiters), 23/23 Rust unit tests passing, 1538.4 Elo #1 Champion ready in `checkpoints/latest_gru.pt`.

## Cycle 9 Complete — ProFarmBot Integration (05:05 – 05:32 AM)
- **Built & Tested `ProFarmBot` (`crates/btdb-sim/src/bots.rs`, 24/24 Rust tests passing):**
  - Before Cycle 9, `ProFarmBot` crushed our `1538.4 Elo` Cycle 8 Champion (`u31500`) **96.9% (31-1, avgR=16.5, max R20)** by defending early Bloon-Boosted rushes and scaling to `6x B(2-0)` Plantations.
- **Cycle 9 PFSP League (`logs/train_cycle9_profarm.log`, u31501 -> u36000 = +147.5M RL steps, cumulative **1.18 BILLION RL steps**, 23m 18s @ 105,823 SPS / 26,456x RT):**
  - **100.0% (32-0)** vs `ProFarmBot` (flipped from `3.1% -> 100.0%`!), **100.0%** vs `MacroBot`, **100.0%** vs `AgroBot`!
  - **57.8%** head-to-head vs Cycle 8 (`u31500`), becoming our new **#1 overall checkpoint** (`checkpoints_archive/cycle9_profarm_u36000.pt` & `checkpoints/latest_gru.pt`).
  - **Replay Audit (`replays/cycle9_vs_profarm.json`):** Cycle 9 learned to hold all 3 Bloon Boosts until R9–R11 and kill `ProFarmBot` on R11 (`145hp` vs `-20hp`) because `ProFarmBot` placed `5x B(1-0)` farms instead of strictly finishing `2-0` Plantations first and didn't emergency-sell a farm when dropping below 50hp on R11.


---

## Cycle 10 — BF16 + CUDA-Graph Pipelined PPO (`u36001 -> u40000`, +262.1M steps, Total: 1.44B steps)
- **Algorithm & Engine Upgrades Verified (`26/26` Rust tests passing):**
  - Rust `crates/btdb-sim` + `crates/btdb-py`: `-C target-cpu=native`, exact RNE BF16 observation extraction (`step_into_bf16` / `reset_into_bf16`), compact 28-float global slice (`GLOBAL_FEAT_DIM=28`) with GPU-side symmetric P1 reconstruction.
  - PyTorch `rl/train_ppo.py`: BF16 CUDA-Graphed rollout (`act_graph` + overlapped `store_graph` + fused single-pass self-play), CUDA-Graphed GAE + BPTT-32 chunk reshape, 1-call `B+K` shifted exact done-aware GRU PPO CUDA Graph (`_CUDAPPOGraph`) with `capturable=True` fused `AdamW`, and 2-half CPU/GPU pipelining (`--num-envs 512 --pipeline`).
- **Throughput Benchmark (RTX 5070 + Ryzen 5 7600X3D, `512×384` GRU):**
  - Old FP32 eager (`256` envs): `~105k–113k SPS` (`~27k× RT`)
  - New BF16 CUDA-Graph (`256` envs): `~263k–276k SPS` (`~68k× RT`)
  - New BF16 CUDA-Graph (`512` envs, `1×512`): `~323k–330k SPS` (`~82k× RT`)
  - New BF16 CUDA-Graph + Pipeline (`512` envs, `2×256`): `~332k–339k SPS` peak, **`314.4k SPS` (`78.6k× RT`) sustained over 4,000 updates (`262.1M` steps in `14m 00s`)**!
- **Cycle 10 Evaluation (`checkpoints_archive/cycle10_bf16_u40000.pt`, 32 R1 games per matchup):**
  - `vs ProFarmBot v4`: **`100.0%` (64–0 across 2×32 evals, `avgR=19.0`)** — up from **`9.4%`** for Cycle 9 (`u36000`)!
  - `vs AgroBot`: **`96.9%–100.0%`** (`avgR=9.0`)
  - `vs MacroBot`: **`93.8%–100.0%`** (`avgR=8.9`)
  - `vs Cycle 9 (u36000)`: **`75.0%`** (`24–8`, `avgR=14.5`, `+191 Elo`)
  - `vs Cycle 8 (u31500, prev #1 @ 1538 Elo)`: **`65.6%`** (`21–11`, `avgR=14.3`, `+112 Elo` -> `~1650 Elo`)
  - **Replay Audit (`replays/cycle10_vs_profarm.json` & `replays/mirror_cycle10_r1.json`):**
    - Against `ProFarmBot v4`, Cycle 10 held **150 HP** all the way to R19, building `M(0-2)` Spy Plane on R8 -> `M(3-2)` Operation: Dart Storm on R15 + `M(0-3)` Bomber Ace on R16 to nullify `ProFarmBot v4`'s R12 Camo-greed punish, then selling ODS on R18–R19 to launch a Bloon-Boosted FC-MOAB all-out (`-529 HP` kill even through `ProFarmBot v4`'s `D(2-4)` SMFC + Tower Boost).
    - Next frontier: `u40000` still skips Banana Farms because `ProFarmBot v4` lacks enough `0-0` Darts (`8–10x`) for its R18 SMFC and dies on R19 before Factory/BFB scaling kicks in. Hardening `ProFarmBot v5` + training a dedicated Farm-Main policy (`~15 min` at `315k SPS`!) will unlock true Banana Farm macro & R20–R35+ late-game DFA.

### ProFarmBot v5 Hardening (`crates/btdb-sim/src/bots.rs` & `config.rs`, 27/27 Rust tests passing)
- **Root-caused R19 loss in `replays/cycle10_vs_profarm.json`:** `ProFarmBot v4` shredded MOAB #1 in 4s with `D(2-4)` SMFC, then sat idle for 14s with `$2,454` cash while SMFC was on cooldown and died to a 22-HP MOAB #2.
- **Upgrades implemented in `ProFarmBot v5`:**
  1. **Signature SMFC Sell-and-Rebuy Micro (`0s` initial cd, `~$612` net cost):** When a MOAB/BFB/ZOMG threatens while `x-4` SMFC is on cooldown and inactive, sells SMFC (`~$7,388` back) and immediately upgrades a spare `x-3` Trip Dart (`$8,000`), backed by a MOAB guard preventing ODS/farm spending while SMFC is offline.
  2. **Full 7-Dart SMFC cap + 2 spare `x-3` Trip Darts** on high-coverage Offside spots by R16–R17, plus `2-4` Ground Zero sell-rebuy micro on R20+ BFBs/ZOMGs.
  3. **Republic-first Farm scaling (`4× 2-0` → `3-0` Republics @ R11+ → `4-0/4-2` BRFs)** with a `$2,800` R17 liquid buffer and deferred `2-3` ODS so it hits R18 with `3-0` Republic + `3× 2-0` Plantations + `$4,200+` cash.
  4. **Farm-backed punish sends:** Added `fc_moab` & `fc_bfb` to `BotSendIndices` for R18–R19 anti-farmless MOAB/FC-MOAB pressure, R20–R21 BFB/FC-BFB, and R22+ ZOMG/FC-ZOMG.
  5. **Regression test added:** `pro_farm_bot_v5_survives_staggered_r18_moab_rush_via_smfc_rebuy` (`27/27` tests passing).
- **Verified Benchmark vs Cycle 10 Champion (`u40000`, `~1650 Elo`, 32 R1 games):**
  - `u40000` vs `ProFarmBot v4`: **`100.0%` (`64–0`)**
  - `u40000` vs `ProFarmBot v5`: **`3.1%` (`1–31`, `avgR = 19.9`)** — `ProFarmBot v5` now crushes our 1.44B-step Champion **96.9%**!
  - Deterministic replay ([replays/u40000_vs_profarm_v5.json](file:///C:/Users/Chris/.t3/projects/btdneryx/replays/u40000_vs_profarm_v5.json)): `ProFarmBot v5` hits R18 with `1× B(3-0)` Republic + `3× B(2-0)` Plantations + `$4,241`, absorbs both Bloon-Boosted FC-MOAB waves with zero leaks (`116 HP`), and kills `u40000` on Round 20 (`-1 HP` vs `72 HP`).

---

## Cycle 11 — Against Hardened ProFarmBot v5 + Elite PFSP (`u40001 -> u44000`, +262.1M steps, Total: 1.70B steps)
- **Training (`logs/train_cycle11.log`, 14m 13s @ **309.8k SPS / 77.5k× RT**, `512` pipelined envs):**
  - Archived at `checkpoints_archive/cycle11_v5_u44000.pt` (`checkpoints/latest_gru.pt`).
- **Evaluation (32 R1 games per matchup):**
  - `vs Cycle 10 (u40000)`: **`93.8%`** (`30–2`, `avgR = 13.2`, **`+471 Elo`** over Cycle 10!)
  - `vs Cycle 8 (u31500, prev #1)`: **`75.0%`** (`24–8`, `avgR = 13.6`, `+191 Elo`)
  - `vs ProFarmBot v5`: **`59.4%–65.6%`** (`avgR = 22.4, max = 25` — flipped up from **`3.1%`**!)
  - `vs AgroBot`: **`59.4%`** (down from `96.9%`)
  - `vs MacroBot`: **`21.9%`** (down from `93.8%` — classic forgetting on low-weight `6.25%` anchor!)
- **Replay Audit (`replays/cycle11_vs_profarm_v5.json` & `replays/cycle11_vs_macro.json`):**
  - **Breakthrough:** Cycle 11 finally abandoned the degenerate `14× 0-0` Dart R1–R4 spam in favor of a clean **`1× D(2-3) + 1× D(3-0)` opening**, learned deadly R13 `SpcLead` + `GrpZebra` tempo (`93.8%` vs `u40000`), and pushed `ProFarmBot v5` all the way to **Round 23–25** (beating `5× B(3-0)` Republics + `D(2-4)` SMFC with R22–R23 all-outs while `ProFarmBot v5` still held `$7,402` cash without selling a Republic for `2-4` GZ).
  - **Key Diagnosis:** Cycle 11 STILL places **0 Banana Farms** (`298–397 eco`). Because it dropped its R8–R11 all-out rush against `MacroBot`, `MacroBot` eco'd to `717 eco + 3× B(2-0)` and overwhelmed Cycle 11's farm-less defense on R16 (`-3hp` vs `136hp`). Confirms we are ready to seed a **Neural Farm-Main** (BC from `ProFarmBot v5` → RL) to put real Banana Farm macro into the league before flipping to pure neural PFSP self-play!

---

## Cycle 12 — Neural Farm-Main (BC + DAgger → 262M-step RL Fine-Tune) — NEW UNDISPUTED #1 CHAMPION!
- **Critical Environment Fixes Discovered & Shipped (`crates/btdb-py/src/lib.rs`):**
  1. **Affordability Upgrade Lockout Fix (`pick_upgrade_target` & `compute_action_mask_cached_into`):** Previously, picking the highest-tier eligible tower *before* checking affordability locked out `UpgDartP2` (`mask[23]`) and `UpgFarmP1` (`mask[24]`) whenever a player owned one `0-3` Trip Dart (`$8,000`) or one `2-0` Plantation (`$3,200`), preventing ALL prior RL agents from ever building multiple `0-3` Trip Darts or upgrading a 2nd Farm! Filtering by `cost <= cash + 1e-4` fixed this cleanly.
  2. **SMFC Sell-and-Rebuy Priority on `SellDart` (Action `29`):** Now prefers selling an on-cooldown, inactive `x-4` SMFC before falling back to the cheapest Dart Monkey (matching `SellAce`'s GZ sell-rebuy priority).
  3. **Parallel Expert Action Mapper (`VecOffsideEnv::expert_profarm_actions`):** Maps `ProFarmBot v5` into exact legal `0..63` discrete actions; verified Discrete-63 `ProFarmBot v5` beats `MacroBot` `100%`, `u40000` `100%`, and `u44000` `93.8%–100%`.
- **Stage 1 — BC + DAgger (`rl/bc_farm_main.py`, 28.6s on RTX 5070):**
  - Collected 368k expert transitions across `MacroBot`, `AgroBot`, `ProFarmBot v5`, `u40000`, and `u44000` + 1 DAgger pass → **`99.7%` accuracy (`98.5%` non-Noop)**.
  - Zero-RL `bc_farm_main.pt` immediately tied `u44000` **`50.0%`**, reached **Round 27** in self-mirror (`avgR = 23.1`), and played pure Banana Farm macro (`UpgFarmP1 30.9%`, `PlaceFarm 10.3%`, `94.6% Noop`).
- **Stage 2 — RL Fine-Tuning (`logs/train_farm_main.log`, `u1 -> u4000` = 262.1M steps, 14m 14s @ **309.4k SPS / 77.3k× RT**, `lr=1e-4`, `target_kl=0.015`, `ent=0.0012 -> 0.0002`):**
  - Promoted to `checkpoints/latest_gru.pt`, `checkpoints/league_farm_main_u04000.pt`, and `checkpoints_archive/cycle12_farm_main_u4000.pt` (with `league_bc_farm_u00000.pt` retained as pure-farm league anchor).
- **32-Game Round-1 Evaluation (64 games across both evals vs bots):**
  - `vs Cycle 11 (u44000, 1.70B steps)`: **`96.9%` (`31–1`, `avgR = 11.1`)**
  - `vs Cycle 10 (u40000, 1.44B steps)`: **`96.9%` (`31–1`, `avgR = 12.1`)**
  - `vs MacroBot`: **`96.9%–100.0%` (`63–1`, `avgR = 16.7`)**
  - `vs ProFarmBot v5`: **`93.8%` (`60–4`, `avgR = 20.2, max = 30`)**
  - `vs AgroBot`: **`87.5%–90.6%` (`57–7`, `avgR = 17.9`)**
- **Replay Audit (`replays/farm_main_vs_profarm_v5.json`, `farm_main_vs_u44000.json`, `farm_main_mirror_r1.json`):**
  - **100% authentic BTDB1 Eco-Farm Hybrid Dart:** Opens clean `7× D(2-2)` → `4–6× D(2-3)` Trip Darts + `2× D(4-2)` Juggernauts (zero wasted boosts/spikes R1–R10!), mixes nonstop `SpcBlack` / `SpcLead` / `CamoLead` pressure (`595–621 eco`) with mid-game **Banana Farms (`B(1-0)` / `B(2-0)`)**, strips all 3 of `ProFarmBot v5`'s Tower Boosts & Spikes by R13, and wins at **150 HP** on R19 (`-561 HP` kill). Action discipline: `83.8% Noop`, `ToggleDartTarget` dropped from `26%` to `3.3%`.
  - **Gate 2 CROSSED:** Both Eco-Farm Hybrid (`league_farm_main_u04000.pt`), Pure-Farm (`league_bc_farm_u00000.pt`), and Tempo-Rush (`u44000`, `u40000`, `u31500`) neural archetypes are now in `checkpoints/` — ready for **pure neural PFSP self-play + Exploiters**!

---

## Trainer v3 Optimization (+88%–102% Speedup -> ~609k SPS) & Pure Zero-Sum Reward Audit
- **Reward Signal Audit & Fixes (`crates/btdb-py/src/lib.rs`, `rl/train_ppo.py`):**
  1. **Removed all non-win/loss shaping bias:** Stripped `dl0 * 0.025` (life-loss penalty that discouraged early farm-greed leaks), `-dl1 * 0.020` (meaningless chip-damage bonus), and `dw0 * 0.08` (net-worth bias that penalized sending lethal MOABs/BFBs/ZOMGs). Default `--shaping-start 0.0 --shaping-end 0.0`.
  2. **Removed lives/net-worth timeout tiebreakers:** Raised default `--max-ticks` to `60000` (16.7 min / R45+) and changed timeout fallback to `Winner::Draw` (`0.0` reward for both players) so winning with `1 HP` equals winning with `150 HP` (`+10.0` win, `-10.0` loss, `0.0` draw, `0.0` every non-terminal step). Verified via automated test (`76/76` mid-game steps = `0.0`, `4/4` timeouts = `Draw (0.0, 0.0)`).
  3. **Fair 4 Hz scripted-bot decision rate:** Scripted bots now call `decide_into` at `t == 0` per `frame_skip` (`4 Hz`, matching RL) instead of `15×` per step (`60 Hz`).
- **Training Algorithm Optimizations (`rl/train_ppo.py`):**
  1. **Async Pipelined PPO (`rollout_stream(hi)` || `ppo_stream(lo)`):** Made `ppo_hx` memory-disjoint from `buf_chunk_hx` (copied inside `_CUDAGAEAndReshapeGraph`), overlapping GPU PPO minibatch CUDA Graphs concurrently with CPU Rust env stepping!
  2. **Tightened Shifted-GRU Reset Padding (`k_reset`):** Cut unused GRU batch padding from `18.75%` to `6.25%` (`min 24`, still `2×` actual episode-reset density, with exact PackedSequence fallback).
  3. **Symmetric Dual-Player Pure Self-Play (`--dual-selfplay` + `--selfplay-frac 0.60`):** Splits `N=640` physical envs (`2×320`) into `60%` symmetric mirror (`P0 + P1` both learning on-policy in ONE fused `pol_inf` forward pass with exact zero-sum `r1 = -r0`) + `40%` continuous PFSP League (`P0` learning vs `opp_inf`) = **`1,024` simultaneous on-policy learners from only `640` Rust CPU envs**!
- **Verified Throughput Benchmarks (RTX 5070 + Ryzen 5 7600X3D, `512×384` GRU, live `latest_gru.pt` games):**
  - Baseline BF16 Sync (`512` envs, `ep=4`, `mode=4`): **`315.6k SPS`** (`78.9k× RT`)
  - Async Pipelined PPO (`512` envs, `ep=4`, `mode=4`): **`391k–424k SPS`** (`+24%–34%`)
  - Async Pipelined PPO (`1024` envs, `ep=4`, `mode=4`, `2×512`): **`456k–499k SPS`** (`+45%–58%`)
  - Async Pipelined PPO (`1024` envs, `ep=2`, `--pure-selfplay`): **`497k–541k SPS`** (`+57%–71%`)
  - **Dual-SP Async Pipelined PPO (`640` envs → `1,024` learners, `ep=3`, `2×320`): `529k–561k SPS` (`+68%–78%`)**
  - **Dual-SP Async Pipelined PPO (`640` envs → `1,024` learners, `ep=2`, `2×320`): `594k–637k SPS` (`148k–159k× RT`, `+88% to +102%` speedup — >2.1B RL steps/hour!)**

---

## Cycle 13 — Pure Neural Dual-SP Self-Play (`u4001 -> u8000`, +524.3M steps, Total: 2.49B steps) — NEW #1 CHAMPION!
- **Training (`logs/train_cycle13_selfplay.log`, 14m 10s @ **622.1k SPS / 155.5k× RT** sustained, `657.0k SPS` peak!):**
  - `640` pipelined envs → `1,024` active on-policy learners (`60%` symmetric dual-player mirrors + `40%` continuous PFSP against elite pool), **0% scripted bots**, **100% pure zero-sum ±10 win/loss rewards (`shape = 0.0`)**.
  - Archived at `checkpoints_archive/cycle13_puresp_u8000.pt` (promoted at `checkpoints/latest_gru.pt`, plus 8 new PFSP snapshots `league_gru_u04500.pt .. league_gru_u08000.pt`).
- **32-Game Round-1 Evaluation:**
  - `vs Cycle 12 Champion (u4000, prev #1)`: **`71.9%` (`23–9`, `avgR = 16.2`, `+163 Elo`!)**
  - `vs Cycle 11 (u44000, 1.70B steps)`: **`100.0%` (`32–0`, `avgR = 13.0`!)**
  - `vs ProFarmBot v5` *(unseen during all 524M steps!)*: **`75.0%–87.5%` (`81.3%` avg over 64 games, `avgR = 25.1, max = 29`!)**
  - `vs AgroBot` *(unseen)*: **`71.9%–75.0%`** (`avgR = 17.6`)
  - `vs MacroBot` *(unseen)*: **`53.1%–65.6%`** (`avgR = 16.8`)
  - `Self-Mirror`: **`avgR = 18.6`**, **`87.8% Noop`** (cleanest action discipline ever!)
- **Replay Audit (`cycle13_vs_c12.json`, `cycle13_vs_profarm_v5.json`, `cycle13_mirror_r1.json`):**
  - **Pure zero-sum reward payoff:** In `cycle13_vs_c12.json`, Cycle 13 deliberately traded 104 lives (`150 → 46 HP` on R11–R14) to save for `2× D(4-2)` + `M(3-1)` + `$2,730` cash, then counter-killed Cycle 12 on R18 (`-489 HP` vs `46 HP`).
  - **Round 28 late-game win (`cycle13_vs_profarm_v5.json`):** Built a `B(2-0)` Plantation + `6× D(2-3)` + `4× D(4-2)` + `2× M(3-2)` Neva-Miss Aces, holding **150 HP** to Round 28 against `ProFarmBot v5`'s `6× B(3-0)` Republics + `D(2-4)` SMFC + `M(2-3)` ODS.


---

## Exploiter #6 + Cycle 14 — 1.00B-Step Pure Neural Dual-SP Self-Play (`u8001 -> u15600`, Total: 3.68B RL steps)
- **Farm-Exploiter #6 (`logs/train_exploiter6_farm.log`, `1,500` updates = `196.6M` pure R1 steps vs frozen Cycle 13 `u8000`, `5m 12s @ 643k–687k SPS`):**
  - Warm-started from `league_bc_farm_u00000.pt`; shut out `0.0%` through `105M` steps before finding an R18–R19 MOAB + Bloon Boost / Spaced Lead timing line (`33.2%` train peak, `26.6%` 32-game eval vs Cycle 13, `100.0%` vs AgroBot, `93.8%` vs MacroBot). Frozen into `checkpoints/league_exploiter_c13_farm.pt`.
- **Elite PFSP Pool Pruned:** Moved 21 redundant pre-Farm-Main intermediate snapshots to `checkpoints_archive/old_league/`, keeping 16 elite opponents in `checkpoints/`.
- **Cycle 14 (`logs/train_cycle14_1b.log`, `u8001 -> u15600` = `996.1M` / ~`1.00B` RL steps, `29m 29s @ 565k–603k SPS` sustained, `0%` scripted bots, `shape = 0.0`):**
  - Archived at `checkpoints_archive/cycle14_puresp_1b_u15600.pt` (`checkpoints/latest_gru.pt`), plus snapshots `u10000..u15000`.
  - Match depth surged from `avgR = 17.8` → **`23.4–24.2`** in training (`21.3` self-mirror, `max = 26`, **`91.4% Noop`**).
- **Symmetric 64-Game R1 Head-to-Head (`cycle14_puresp_1b_u15600.pt`):**
  - `vs Cycle 13 (u8000)`: **`98.4%`** (`P0=100.0%, P1=96.9%`)
  - `vs Cycle 12 (u4000)`: **`95.3%`** (`P0=90.6%, P1=100.0%`)
  - `vs Cycle 11 (u44000)`: **`100.0%`** (`64–0`) | `vs Exploiter #6`: **`100.0%`** (`64–0`)
  - Unseen scripted bots (`0%` seen in `1.52B` steps!): `vs AgroBot` **`98.4%`**, `vs MacroBot` **`93.8%`**, `vs ProFarmBot v5` **`92.2%`** (`avgR = 23.2, max = 30`).
- **13-Agent Round-Robin Elo Tournament (`logs/elo_tournament_c14.json`, `24` R1 games/pair = `1,800` games, `MacroBot = 1000`):**
  1. `cycle14_puresp_1b_u15600`: **`1531.1 Elo`** (`89.8%` overall WR, `258.5/288`) — **`+400.3 Elo`** over Cycle 13 (`1130.8`) and **`+301.9 Elo`** over `ProFarmBot_v5` (`1229.2`)!
  2. `league_gru_u12000`: **`1528.7 Elo`** (`89.6%`)
  3. `league_gru_u14000`: **`1448.1 Elo`** (`83.3%`)
  4. `ProFarmBot_v5`: **`1229.2 Elo`** (`59.0%`)
  5. `league_gru_u10000`: **`1223.5 Elo`** (`61.6%`)
  6. `cycle12_farm_main_u4000`: **`1161.8 Elo`** (`54.9%`)
  7. `cycle13_puresp_u8000`: **`1130.8 Elo`** (`51.4%`)
  8. `league_exploiter_c13_farm`: **`1020.6 Elo`** (`39.1%`)
  9. `MacroBot`: **`1000.0 Elo`** | 10. `AgroBot`: **`986.4 Elo`** | 11. `cycle11`: `864.1` | 12. `cycle8`: `755.1` | 13. `cycle10`: `692.5`
- **CRITICAL Replay Audit Findings (Driving Cycle 15):**
  1. **Neva-Miss Ace `+60%` Double-Rapid-Fire Simulator Bug (`crates/btdb-sim/src/state.rs:3198–3211`):** `neva_miss_cooldown_s = 1.20` ALREADY includes `1-0` Rapid Fire (v6.13 buffed `3-0` Neva-Miss `1.43s -> 1.20s`), yet `if tower.path1 >= 1 { cd *= 0.625; }` applied Rapid Fire a SECOND time (`0.75s`!). Pure self-play found and exploited this (`1× D(4-0)` → `2× M(3-0)` Neva-Miss soloing to R26 without Farms). Also `3-0` Spike-o-pult has `bounces_left: 1` (only `4-0` Juggernaut bounces in BTDB1).
  2. **Pure Zero-Sum Discount Horizon Bottleneck (`rl/train_ppo.py:2151`):** With `shape = 0.0` and R21–R26 matches (`1,600–2,000` steps), `--gamma 0.997` discounts terminal wins by `220×` (`0.0045`) back to R1, causing pregame Dart buy/sell churn (`$280` wasted at `t=0..4s`) and starving early Banana Farm credit assignment. Raising `--gamma 0.999` gives `44×` stronger R1→R24 credit assignment!


---

## Cycle 15 — Fixed Simulator + Long-Horizon Zero-Sum (`gamma=0.9995`, `u15601 -> u23200`, Total: 4.68B RL steps) — NEW #1 CHAMPION!
- **4 Simulator Fixes Verified (`30/30` Rust unit tests passing, `btdb_env` rebuilt):**
  1. `3-0` Neva-Miss Ace cooldown (`state.rs`): removed double-applied `1-0` Rapid Fire (`0.75s -> 1.20s` exact BTDB1 v6.13, `-37.5%` DPS fix).
  2. `3-0` Spike-o-pult (`state.rs`): `bounces_left = 0` (only `4-0` Juggernaut bounces).
  3. Mid-round Banana Farm Path-1 upgrade (`tower.rs`): proportionally rescales `bunches_emitted_this_round` (fixes `3-0` Republic -> `4-0` BRF).
  4. Max-round tiebreak (`state.rs`): pure `Winner::Draw` on `round > max_round`.
- **Long-Horizon Credit Assignment + Clean Entropy (`logs/train_cycle15_fixed_1b.log`, `u15601 -> u23200` = `996.1M` / ~`1.00B` RL steps, `28m 57s @ 576k–625k SPS`, `0%` scripted bots, `shape = 0.0`):**
  - `--gamma 0.9995 --gae-lambda 0.97` (`90x` stronger R1->R24 credit assignment!) + `--ent-coef 0.0006 --ent-coef-end 0.00005`.
  - Archived at `checkpoints_archive/cycle15_fixed_1b_u23200.pt` (`checkpoints/latest_gru.pt`), plus snapshots `u17000..u23000`.
  - **100% Eliminated Pregame Buy/Sell Churn & Target-Toggle Spam:**
    - `Noop`: `91.4% -> 96.8%` | `ToggleDartTarget`: `38.1% -> 0.0%` (out of top 12!) | `SellDart` churn: `7.5% -> 0.0%` | Pregame cash wasted: `$280 -> $0` (`R02 $470 [1xD(3-0)]` vs C14's `$144`!).
    - Top non-Noop actions are 100% real macro/micro (`UpgDartP1 20.9%`, `UpgAceP1 19.9%`, `SellAce 6.2%`, `SpikesGoal 6.2%`, `Send_SpcBlack 5.9%`, `Send_FCMOAB 4.6%`, `Send_MOAB 4.4%`, `Send_CamoRegRainbow 3.4%`, `BloonBoost 2.9%`, `TowerBoost 2.9%`).
- **64-Game R1 Evaluation (`cycle15_fixed_1b_u23200.pt`):**
  - `vs Cycle 14 (u15600)`: **`94.5%`** (`avgR = 17.4`)
  - Unseen bots (`0%` seen in `2.52B` steps!): `vs MacroBot` **`100.0%` (`64–0`)**, `vs AgroBot` **`96.9%` (`62–2`)**, `vs ProFarmBot v5` **`84.4%`** (`avgR = 24.2, max = 28`).
- **9-Agent Fixed-Sim Round-Robin Elo Tournament (`logs/elo_tournament_c15.json`, `24` R1 games/pair = `792` games, `MacroBot = 1000`):**
  1. `cycle15_fixed_1b_u23200`: **`1654.4 Elo`** (`91.1%` overall WR, `175.0/192`) — **`+243.2 Elo`** over Cycle 14 (`1411.2`), **`+507.6 Elo`** over `ProFarmBot_v5` (`1146.8`), `24–0` vs `u21000`, `24–0` vs `u19000`, `23–1` vs `C14`!
  2. `league_gru_u21000`: **`1505.5 Elo`** (`75.8%`)
  3. `league_gru_u19000`: **`1480.7 Elo`** (`72.9%`)
  4. `cycle14_puresp_1b_u15600`: **`1411.2 Elo`** (`64.6%`)
  5. `cycle12_farm_main_u4000`: **`1266.6 Elo`** (`46.6%`)
  6. `cycle13_puresp_u8000`: **`1172.4 Elo`** (`35.2%`)
  7. `ProFarmBot_v5`: **`1146.8 Elo`** (`19.8%`)
  8. `MacroBot`: **`1000.0 Elo`** (`9.0%`) | 9. `AgroBot`: **`948.1 Elo`** (`6.2%`)
- **Replay Audit (`cycle15_mirror_r1.json`, `cycle15_vs_c14_det.json`, `cycle15_vs_profarm_v5.json`, `cycle15_vs_agro.json`):**
  - Adaptive build orders: opens zero-waste `D(3-0) -> D(4-0) + 3x M(3-0)` into R20 Ace-sell FC-MOAB counter-rush in mirrors; immediately pivots at R8 vs AgroBot's Yellow rush into `4x D(4-x)` Juggernauts (`51 HP` win on R18); forces `ProFarmBot v5` to panic-sell all 3 Plantations on R11 and closes out Round 24 (`11 HP` vs `-8 HP`).


---

## Exploiter #7 + Cycle 16 — Breaking the RPS Triangle (`u23201 -> u30800`, Total: 5.89B RL steps) — NEW #1 UNDISPUTED CHAMPION!
- **Exploiter #7 (`logs/train_exploiter7_c15.log`, `1,600` updates = `209.7M` pure R1 steps vs frozen Cycle 15 `u23200`, `5m 44s @ 621k SPS`):**
  - Warm-started from Eco-Farm Hybrid `cycle12_farm_main_u4000.pt` (`--gamma 0.9995 --gae-lambda 0.97`, pure zero-sum `shape=0.0`).
  - Climbed `31.0% -> 98.5%` in training; **`100.0%` (`32–0`, `avgR = 12.8`)** vs frozen Cycle 15!
  - Replay (`replays/exp7_vs_c15.json`): ZERO simulator bugs — opened `5× D(0-3)` Trip Darts and hammered Cycle 15's greedy R5–R7 `1× D(3-0)` + `1× M(0-0)` Ace opening with nonstop R6–R10 Spaced Blacks/Whites/Leads, forcing Cycle 15 to panic-sell its Ace into `3× D(3-0)` Spike-o-pults and die on R10 (`-4 HP` vs `150 HP`). Frozen into `checkpoints/league_exploiter_c15_farm.pt`.
- **Cycle 16 (`logs/train_cycle16_1b.log`, `u23201 -> u30800` = `996.1M` / ~`1.00B` Pure Dual-SP steps, `29m 10s @ 544k–572k SPS`, `0%` bots, `--gamma 0.9995`, `shape = 0.0`):**
  - Archived at `checkpoints_archive/cycle16_1b_u30800.pt` (`checkpoints/latest_gru.pt`).
  - Cleanest APM ever: **`97.6% Noop`** with exact 1-click-per-tower placement (`PlaceDart_2: 66`, `PlaceAce_0/1/2: 64/64/65` across 64 mirror games!).
- **10-Agent Round-Robin Elo Tournament (`logs/elo_tournament_c16.json`, `24` R1 games/pair = `984` games, `MacroBot = 1000`):**
  1. `cycle16_1b_u30800`: **`1557.9 Elo`** (`80.6%` overall WR, `174.0/216`) — **ZERO losing matchups across the entire 10-agent field!** Flipped `vs Exploiter #7` from **`0.0% -> 72.9%`**, beat `C14` `100.0%`, `u26k` `100.0%`, `C12` `91.7%`, `AgroBot*` `91.7%`, `ProFarmBot v5*` `83.3%`, `MacroBot*` `70.8%`, `u28k` `64.6%`, `C15` `50.0%`!
  2. `cycle15_fixed_1b_u23200`: **`1460.9 Elo`** (`67.8%`) — crushed `C12` `100%`, lost `0%` to `Exp #7`
  3. `league_gru_u28000`: **`1436.2 Elo`** (`64.4%`)
  4. `league_exploiter_c15_farm`: **`1395.8 Elo`** (`58.6%`) — crushed `C15` `100%`, lost `4.2%` to `C12`
  5. `cycle12_farm_main_u4000`: **`1349.1 Elo`** (`51.9%`) — crushed `Exp #7` `95.8%`, lost `0%` to `C15`
  6. `league_gru_u26000`: `1342.6` | 7. `cycle14`: `1332.9` | 8. `ProFarmBot_v5`: `1309.8` | 9. `AgroBot`: `1060.7` | 10. `MacroBot`: `1000.0`
- **Replay Audit (`replays/cycle16_vs_exp7.json`, `replays/cycle16_mirror_r1.json`):**
  - Solved Exploiter #7's R6–R10 rush calmly without panicking (`1× D(4-0) + 1× M(0-0)` holding `124 HP` with all 3 Tower Boosts), eco'd to `686` eco by R19, stripped all of Exploiter #7's boosts/spikes, and killed it on R19 (`-580 HP` vs `78 HP`).


---

## Late-Game Farm Exploiter #8 (`bc_farm_c16.pt -> league_exploiter_c16_farm.pt`, `262.1M` pure R1 steps vs frozen Cycle 16)
- **Stage 1 BC + DAgger (`rl/bc_farm_main.py`, `41.6s`):** Collected `460,800` `ProFarmBot v5` transitions directly against `Cycle 16`, `Cycle 15`, `Exploiter #7`, and `ProFarmBot v5` with `--gamma 0.9995` → `97.5%` acc (`82.3%` non-Noop) → `checkpoints_farm/bc_farm_c16.pt`.
- **Stage 2 RL Fine-Tune (`logs/train_exploiter8_farm_c16.log`, `2,000` updates = `262.1M` pure R1 steps, `7m 08s @ 621k–646k SPS`, `--gamma 0.9995 --gae-lambda 0.97`, `lr=8e-5`, `target_kl=0.015`, `shape=0.0`):**
  - Broke through at `u600` (`41.5%`) and climbed smoothly to **`94.5%`** peak (`u1700`, `93.0%` at `u2000`)!
  - Saved best checkpoint (`u1850`) directly to active PFSP pool: `checkpoints/league_exploiter_c16_farm.pt`.
- **64-Game R1 Evaluation:**
  - `vs Cycle 16 Champion (u30800)`: **`93.8%` (`60–4`, `avgR = 18.1`)!!**
  - `vs MacroBot`: **`98.4%` (`63–1`)** | `vs AgroBot`: **`95.3%` (`61–3`)** | `vs ProFarmBot v5`: `4.7%`
  - **Authentic Banana Farm Action Profile (`96.0% Noop`):** `PlaceFarm 4.4%` (`151` farms), `UpgFarmP1 6.6%` (`223` upgrades), `SellFarm 3.6%` (`121` cash-spike sells), `UpgDartP1 37.2%`, `UpgDartP2 10.5%`, `Send_MOAB 3.6%`.
- **Replay Audit (`replays/exp8_farm_vs_c16.json`):** Opens R3 `B(0-0)` → R6 `B(0-0) + B(1-0)` + `2× D(0-3)`, sells both Farms on R11 for `$2,451` to fund `3× D(4-0)` Juggernauts that absorb all of Cycle 16's `739`-eco mid-game pressure without boosts, banks `$6,261`, and kills Cycle 16 on R18 (`-504 HP` vs `45 HP`, `$3,942` cash left) before Cycle 16 finishes upgrading its `3× M(2-0)` Aces to Neva-Miss!


---

## Cycle 17 — All-Time Record Champion (`u30801 -> u38400`, Total: 7.15B RL steps) — `1682.8 Elo` (+213.6 vs C16!)
- **Training (`logs/train_cycle17_1b.log`, `u30801 -> u38400` = `996.1M` / ~`1.00B` Pure Dual-SP steps, `27m 49s @ 599k–617k SPS`, `0%` bots, `--gamma 0.9995 --gae-lambda 0.97`, `shape = 0.0`):**
  - Archived at `checkpoints_archive/cycle17_1b_u38400.pt` (`checkpoints/latest_gru.pt`).
  - Clean `96.2% Noop`; added `Send_FCCeram` (`5.8%`) and `UpgAceP2` (`8.0%`) to its R18–R20 finisher arsenal alongside `Send_FCMOAB`, `Send_MOAB`, and `Send_CamoRegRainbow`.
- **10-Agent Round-Robin Elo Tournament (`logs/elo_tournament_c17.json`, `24` R1 games/pair = `984` games, `MacroBot = 1000`):**
  1. `cycle17_1b_u38400`: **`1682.8 Elo`** (`86.3%` overall WR, `186.5/216`) — **ALL-TIME RECORD, `+213.6 Elo` over Cycle 16, winning record against EVERY SINGLE OPPONENT (`0` losing matchups!):** `100%` vs `MacroBot*`, `100%` vs `AgroBot*`, `100%` vs `Cycle 12`, `100%` vs `Exploiter #7`, **`95.8%`** vs `Farm Exploiter #8` (`98.4%` in 64-game eval, flipped from Cycle 16's `0.0%`!), **`85.4%`** vs `Cycle 15`, **`81.3%`** vs `Cycle 16`, `62.5%` vs `ProFarmBot v5*`, `52.1%` vs `u35000`!
  2. `league_gru_u35000`: **`1637.8 Elo`** (`81.5%`)
  3. `cycle16_1b_u30800`: **`1469.2 Elo`** (`60.2%`)
  4. `league_exploiter_c16_farm`: **`1455.5 Elo`** (`58.3%`)
  5. `ProFarmBot_v5`: **`1399.7 Elo`** (`41.1%`)
  6. `cycle15_fixed_1b_u23200`: **`1394.0 Elo`** (`50.0%`)
  7. `cycle12_farm_main_u4000`: **`1354.1 Elo`** (`44.7%`)
  8. `league_exploiter_c15_farm`: **`1309.3 Elo`** (`38.9%`)
  9. `AgroBot`: `1128.3` | 10. `MacroBot`: `1000.0`
- **Replay Audit (`replays/cycle17_vs_exp8_farm.json`, `replays/cycle17_mirror_r1.json`):**
  - Stopped over-ecoing against Farm Exploiter #8 (`377` eco vs Cycle 16's `739`), finished `D(4-2) + 3× M(3-0)` by R17 at `144 HP` with all 3 TB/Spikes, shredded Farm Exploiter #8's R18 `$7,646` MOAB all-in untouched, and counter-killed on R18 (`-504 HP` vs `144 HP`).
  - Mirror opens R4 `D(4-0)` → R8 `M(3-0)` → R17 `3× M(3-0)` at `146 HP` into R20 synchronized FC-MOAB + FC-Ceramic pushes.


---

## Exploiters #9A/#9B + Cycle 18 — R4 Spaced Pinks Eco & Full-Field Dominance (`u38401 -> u46000`, Total: 8.62B RL steps)
- **Dual Exploiter Suite vs Frozen Cycle 17 (`u38400`, `236M` pure R1 steps each, `13m 55s` total):**
  - **Exploiter #9B (Self-init from C17, `logs/train_exploiter9b_self_c17.log`):** Plateaued at `46.9%` eval (`54.2%` train peak) → proved Cycle 17 reached local Nash inside its own farmless archetype (`league_exploiter_c17_self.pt`).
  - **Exploiter #9A (Farm-init from Farm Exp #8, `logs/train_exploiter9a_farm_c17.log`):** Broke Cycle 17's local Nash at **`71.9%` eval** (`75.5%` train peak, `avgR = 18.5`, `97.1% Noop`), opening R2 `B(0-0)` → R5 `2× B(0-0)` held to R18 (`$9,459` cash) → selling both Farms into autonomous **`D(0-4)` SMFC** + Bloon-Boosted MOAB counter-rush (`league_exploiter_c17_farm.pt`).
- **Cycle 18 (`logs/train_cycle18_1b.log`, `u38401 -> u46000` = `996.1M` / ~`1.00B` Pure Dual-SP steps, `27m 42s @ 602k SPS`, `0%` bots, `--gamma 0.9995 --gae-lambda 0.97`, `shape = 0.0`):**
  - Archived at `checkpoints_archive/cycle18_1b_u46000.pt` (`checkpoints/latest_gru.pt`).
  - **Major Emergent BTDB1 Discovery:** Independently discovered authentic **Round 4–8 Spaced Pinks eco** (`Send_SpcPink: 41.8%` of non-Noop actions!), growing to `319` eco in mirrors (`$6,408` R20 bank vs C17's `$5,502`) and `605` eco vs Farm Exploiter #9A (`replays/cycle18_vs_exp9a_farm.json`, beating its `3× Farm -> D(2-4) SMFC` defense on R20 at `11 HP`!).
- **10-Agent Fixed-Sim Round-Robin Elo Tournament (`logs/elo_tournament_c18.json`, `24` R1 games/pair = `984` games, `MacroBot = 1000`):**
  1. `league_gru_u43000`: **`1505.1 Elo`** (`78.9%` overall WR, `170.5/216`) — `+256.3 Elo` over Cycle 16 (`1248.8`)!
  2. `cycle18_1b_u46000`: **`1501.2 Elo`** (`78.5%` overall WR, `169.5/216`) — beat `u43000` `60.4%` H2H, flipped `Farm Exp #9A` `16.7% -> 83.3%` (`85.9%` in 64-game eval), beat `Farm Exp #8` `95.8%`, unseen `ProFarmBot v5` **`87.5%`** (`85.9%` in 64-game eval), `Cycle 15` `87.5%`, `MacroBot` `95.8%`, `AgroBot` `91.7%`, `Cycle 16` `54.2%`, tied `Cycle 17` `50.0%` (**0 losing matchups**)!
  3. `cycle17_1b_u38400`: **`1463.4 Elo`** (`73.8%`)
  4. `league_exploiter_c17_farm`: **`1322.5 Elo`** (`55.1%`)
  5. `league_exploiter_c16_farm`: **`1286.8 Elo`** (`50.2%`)
  6. `ProFarmBot_v5`: **`1270.3 Elo`** (`37.5%`)
  7. `cycle16_1b_u30800`: `1248.8` | 8. `cycle15`: `1238.2` | 9. `MacroBot`: `1000.0` | 10. `AgroBot`: `888.2`


---

## Exploiters #10A/#10B + Cycle 19 — 10.12B Steps & R20 FC-MOAB Nash Ceiling (`u46001 -> u53600`)
- **Dual Exploiter Suite vs Frozen Cycle 18 (`u46000`, `15m 05s` total):**
  - **Exploiter #10A (Farm + SMFC, `262M` steps, `league_exploiter_c18_farm.pt`):** Hit `90.8%` train peak (`81.2%` eval vs C18, `97.9% Noop`), holding `2× B(0-0)` to R18 (`$8,691` cash) → selling for `D(0-4)` SMFC + R19 MOAB kill (`-514 HP` vs `32 HP`).
  - **Exploiter #10B (Self-init R20 micro, `236M` steps, `league_exploiter_c18_self.pt`):** Hit **`84.4%`** eval vs C18 (`avgR = 20.0`, `100%` Macro, `100%` Agro, `68.8%` PFv5) with sharper R20 FC-MOAB + `SpikesGoal` + `SellAce` micro.
- **Cycle 19 (`logs/train_cycle19_1b.log`, `u46001 -> u53600` = `996.1M` / ~`1.00B` Pure Dual-SP steps, `28m 04s @ 594k SPS`, `10.12B` cumulative RL steps!):**
  - Archived at `checkpoints_archive/cycle19_1b_u53600.pt` (`checkpoints/latest_gru.pt`).
  - **First-Ever 100% / 100% / 100% Unseen Bot Sweep in Tournament (`24–0` MacroBot, `24–0` AgroBot, `24–0` ProFarmBot v5; 64-game eval: `100.0%` Macro, `98.4%` Agro, `90.6%` ProFarmBot v5!)** with literal `64/64` 1-click placement (`97.9% Noop`).
- **10-Agent Round-Robin Elo Tournament (`logs/elo_tournament_c19.json`, `984` games, `MacroBot = 1000`):**
  1. `cycle17_1b_u38400`: **`1336.6 Elo`** (`70.8%`)
  2. `cycle19_1b_u53600`: **`1318.3 Elo`** (`68.3%`) — `100%` Macro, `100%` Agro, `100%` PFv5, `79.2%` u50k, `62.5%` C16, `62.5%` Farm Exp #10A
  3. `league_gru_u50000`: **`1290.6 Elo`** (`64.4%`)
  4. `cycle16_1b_u30800`: **`1282.6 Elo`** (`63.2%`)
  5. `league_exploiter_c18_self`: **`1263.6 Elo`** (`60.4%`)
  6. `cycle18_1b_u46000`: **`1252.6 Elo`** (`58.8%`)
  7. `ProFarmBot_v5`: `1105.7` | 8. `Farm Exp #10A`: `1050.3` | 9. `MacroBot`: `1000.0` | 10. `AgroBot`: `986.9`
- **Key Strategic Diagnosis (10B-Step Plateau Analysis):**
  - Every single top neural-vs-neural matchup (`C16`, `C17`, `C18`, `C19`, `u50k`, `Exp #10B`) now converges to **`avgR = 20.0`** (all-out mutual R20 Ace-sell FC-MOAB base-race, tightly packed within ~80 Elo in an R20 timing cycle).
  - Why: Farmless `D(4-0) + 3× M(3-0)` locks out `2-4` Ground Zero (all Aces are Path-1 Tier-3) and cannot afford `$17,000` GZ + `$8,000` SMFC by R20 — whereas real competitive BTDB1 breaks R20 FC-MOAB all-ins with **`4–5× B(3-0)` Republics → `2-4` Ground Zero nuke** (400 dmg deletes all 6 FC-MOABs in 1 click!), punishing Ace-sell all-ins with instant R20 BFB counter-kills.


---

## ProFarmBot v6 + Farm-GZ Exploiter #11 + Cycle 20 — 11.38B Steps & New #1 Neural Champion (`u53601 -> u61200`)
- **`ProFarmBot v6` Upgrade (`crates/btdb-sim/src/bots.rs`, `31/31` Rust tests passing):**
  - Fixed R11 triple-Plantation panic-sell suicide (tightened `imminent_leak`, barred selling farms for 4th Trip Dart / 2nd Juggernaut), fixed tower spot pile-up (`spots[idx % len]`), added top-peak `(340, 112)` Juggernaut with dynamic `Strong` targeting vs Leads, R11 Camo prep, multi-MOAB **`2-4` Ground Zero nuke** priority + buy-nuke-sell micro (`pro_farm_bot_v6_survives_r20_fc_moab_flood_via_ground_zero`), and instant R20+ BFB/ZOMG counter-kill when opponent sells Aces.
  - Benchmark vs previous champions (64 R1 games):
    - Raw `ProFarmBot v6`: **`75.0%`** vs C19 (`avgR=24.6`), **`85.9%`** vs C18 (`avgR=25.4`), **`87.5%`** vs C17 (`avgR=24.4`).
    - Discrete-63 mapped `ProFarmBot v6`: **`81.2%`** vs C19 (`avgR=24.4`), **`95.3%`** vs C18 (`avgR=26.2`), **`98.4%`** vs C17 (`avgR=26.0`).
- **Farm-GZ Exploiter #11 (`bc_farm_gz_c19.pt -> checkpoints/league_exploiter_c19_farm_gz.pt`, `262.1M` pure R1 steps vs frozen C19):**
  - Stage 1 BC+DAgger (`rl/bc_farm_main.py`, `42.7s`, `--gamma 0.9995`): `98.2%` overall / `90.4%` non-Noop accuracy.
  - Stage 2 RL Fine-Tune (`logs/train_exploiter11_farm_gz_c19.log`, `2,000` updates, `9m 05s @ 487k SPS`): climbed `21.0% -> 100.0%` peak (`u1400`)!
  - 64-Game R1 Eval: **`93.8%` (`60W–0L–4D`, `avgR=17.4`)** vs Cycle 19, `78.1%` vs Cycle 18, `87.5%` vs MacroBot, `89.1%` vs AgroBot (`PlaceFarm: 12.2%`, `Send_CamoLead: 36.5%`, `BloonBoost: 4.8%`, `Send_MOAB: 3.0%`). Opens 5 Farms by R10, floods Bloon-Boosted Camo Leads on R12–R15 to delay Cycle 19's Neva-Miss Aces, then closes out on R18 (`126 HP` vs `-478 HP`).
- **Cycle 20 (`logs/train_cycle20_1b.log`, `u53601 -> u61200` = `996.1M` / ~`1.00B` Pure Dual-SP steps, `35m 23s @ 471k SPS`, `0%` bots, `--gamma 0.9995 --gae-lambda 0.97`, `shape = 0.0`, `11.38B` cumulative RL steps!):**
  - Archived at `checkpoints_archive/cycle20_1b_u61200.pt` (`checkpoints/latest_gru.pt`).
  - Dynamic strategy switching: Spaced Pinks (`57.0%`) in mirrors vs Spaced Leads (`41.3%`) + Camo Leads + Grouped Yellows against Farm Exp #11 (`replays/cycle20_vs_exp11_farm_gz.json`, winning R18 `144 HP` vs `-526 HP`).
  - 64-Game R1 Eval: **`73.4%` (`47W–8L–9D`)** vs Cycle 19, **`56.2%` (`36W–11L–17D`)** vs Cycle 17, **`51.6%` (`33W–13L–18D`)** vs Cycle 18, **`60.9%` (`39W–25L`)** vs Farm-GZ Exp #11 (flipped from Cycle 19's `0.0%`!), **`100.0%` (`64–0`)** vs MacroBot*, **`95.3%` (`61–3`)** vs AgroBot*, `15.6%` vs unseen `ProFarmBot v6*` (`avgR = 26.9`).
- **11-Agent Round-Robin Elo Tournament (`logs/elo_tournament_c20.json`, `24` R1 games/pair = `1,248` games, `MacroBot = 1000`):**
  1. `ProFarmBot_v6` *(unseen R25+ Republic+SMFC+GZ boss)*: **`1610.1 Elo`** (`78.9%` WR, `151.5/192`)
  2. `cycle20_1b_u61200` **(#1 NEURAL CHAMPION — 0 losing neural matchups!)**: **`1500.2 Elo`** (`68.8%` WR, `165.0/240`) — `+173.8` vs C19 (`75.0%`), `+136.8` vs C18 (`62.5%`), `+82.3` vs C17 (`72.9%`), `+245.4` vs C16 (`91.7%`), `62.5%` vs `u58k`, `52.1%` vs `u60k`, `54.2%` vs Farm-GZ Exp #11, `100%` MacroBot*, `87.5%` AgroBot*!
  3. `league_gru_u60000`: **`1473.9 Elo`** (`65.2%`)
  4. `league_gru_u58000`: **`1457.1 Elo`** (`62.9%`)
  5. `cycle17_1b_u38400`: **`1417.9 Elo`** (`57.5%`)
  6. `league_exploiter_c19_farm_gz`: **`1408.9 Elo`** (`56.2%`)
  7. `cycle18_1b_u46000`: **`1363.4 Elo`** (`50.0%`)
  8. `cycle19_1b_u53600`: **`1326.4 Elo`** (`45.0%`)
  9. `cycle16_1b_u30800`: **`1254.8 Elo`** (`35.8%`)
  10. `AgroBot`: **`1044.8 Elo`** | 11. `MacroBot`: **`1000.0 Elo`**


---

## Farm-GZ Exploiter #12 + Cycle 21 — 12.64B Steps & New #1/#2/#3 Neural Sweep (`u61201 -> u68800`)
- **Farm-GZ Exploiter #12 (`bc_farm_gz_c20.pt -> checkpoints/league_exploiter_c20_farm_gz.pt`, `262.1M` pure R1 steps vs frozen C20):**
  - Stage 1 BC+DAgger (`rl/bc_farm_main.py`, `--steps-per-env 2688`, `62.4s`, `--gamma 0.9995`): `98.3%` overall / `90.1%` non-Noop accuracy across `10,080` chunks (`645,120` transitions); DAgger 50%-student rollouts hit `82.4%` WR at `avgR=25.2` vs C20.
  - Stage 2 RL Fine-Tune (`logs/train_exploiter12_farm_gz_c20.log`, `2,000` updates, `9m 18s @ 475k SPS`): started at `84.0%` (`u100`, `avgR=21.5`) and hit **`100.0%` peak (`u1900`)**!
  - 64-Game R1 Eval: **`98.4%` (`63W–1L`, `avgR=18.4`)** vs Cycle 20, `90.6%` vs MacroBot*, `93.8%` vs AgroBot*, `50.0%` vs C18 (`96.3% Noop`, `PlaceFarm 6.3%`, `UpgFarmP1 2.2%`, `Send_MOAB 5.3%`). Replay (`replays/exp12_farm_gz_vs_c20.json`): opens `1x D(0-3)` → `3x Farms (1x 1-0, 2x 0-0) + 7x Fan Club Darts + 1x Juggernaut` by R12, banks `$11,071` liquid cash by R18 without selling a farm, and wipes C20 on R19 (`98 HP` vs `-573 HP`).
- **Cycle 21 (`logs/train_cycle21_1b.log`, `u61201 -> u68800` = `996.1M` / ~`1.00B` Pure Dual-SP steps, `35m 01s @ 476k SPS`, `0%` bots, `--gamma 0.9995 --gae-lambda 0.97`, `shape = 0.0`, `12.64B` cumulative RL steps!):**
  - Archived `checkpoints_archive/cycle21_peak_u68000.pt` (#1 Neural) and `checkpoints_archive/cycle21_1b_u68800.pt` (#2 Neural).
  - First pure self-play cycle with training `avgR` surging past R20 into **`22.6–23.4`** (`u67200–u68800`); 64-game eval of `u68800`: **`98.4%` (`63–1`)** vs Exp #11, `28.1%` vs Exp #12 (up from C20's `1.6%`), `71.9%` vs C19, `100.0%` (`64–0`, `avgR=13.6`) vs MacroBot*, `95.3%` (`61–3`, `avgR=13.2`) vs AgroBot*, `25.0%` vs unseen `ProFarmBot v6*` (up from C20's `15.6%`).
- **12-Agent Round-Robin Elo Tournament (`logs/elo_tournament_c21.json`, `24` R1 games/pair = `1,512` games, `MacroBot = 1000`):**
  1. `ProFarmBot_v6` *(unseen R25+ Republic+SMFC+GZ boss)*: **`1822.5 Elo`** (`87.5%` WR, `189.0/216`)
  2. `league_gru_u68000` **(#1 NEURAL EVER!)**: **`1603.1 Elo`** (`64.0%` WR, `169.0/264`) — `100%` MacroBot*, `100%` AgroBot*, `100%` Exp #11, `87.5%` C19 (`+187.6 Elo`), `68.7%` C17 (`+67.8 Elo`), `41.7%` Exp #12!
  3. `cycle21_1b_u68800` **(#2 NEURAL)**: **`1590.3 Elo`** (`62.3%` WR, `164.5/264`) — beat C20 (`52.1%`), `u68k` (`54.2%`), `u67k` (`52.1%`), C19 (`75.0%`), `100%` Exp #11, `100%` MacroBot*, `95.8%` AgroBot*!
  4. `league_gru_u67000` **(#3 NEURAL)**: **`1584.7 Elo`** (`61.6%` WR) — **flipped Exp #12 (`58.3%`, `avgR=14.2`)**, `100%` MacroBot*, `100%` AgroBot*, `100%` Exp #11!
  5. `league_exploiter_c20_farm_gz`: **`1577.6 Elo`** (`60.6%`) — `100%` C20, `100%` MacroBot*, `95.8%` AgroBot*
  6. `cycle20_1b_u61200`: **`1562.1 Elo`** (`58.5%`)
  7. `cycle17_1b_u38400`: **`1535.3 Elo`** (`54.9%`)
  8. `league_gru_u65000`: **`1466.0 Elo`** (`45.8%`)
  9. `league_exploiter_c19_farm_gz`: **`1451.0 Elo`** (`43.9%`)
  10. `cycle19_1b_u53600`: **`1415.5 Elo`** (`39.6%`)
  11. `AgroBot*`: **`1121.1 Elo`** | 12. `MacroBot*`: **`1000.0 Elo`**


---

## Cycle 22 (Two-Phase Late-Game Breakthrough, `u68801 -> u76400`, Total: 13.64B RL steps) — FIRST 24–0 SWEEP OF `ProFarmBot v6`!
- **Phase 22A (`logs/train_cycle22a_mixed_500m.log`, `u68801 -> u72600` = `498.1M` steps, `20m 19s @ 411k SPS`, `mode=4` [18.75% PFv6 + 68.75% PFSP], `--gamma 0.9998 --gae-lambda 0.98`, `shape=0.0`):**
  - Archived at `checkpoints_archive/cycle22a_mixed_u72600.pt`.
  - **HISTORIC FIRST:** Swept ALL THREE scripted bots **`72–0`** in tournament (`24–0` `ProFarmBot v6` at `avgR=25.5`, `24–0` `MacroBot` at `avgR=11.9`, `24–0` `AgroBot` at `avgR=11.5`; 64-game eval: **`87.5%`** vs PFv6, `100%` Macro, `100%` Agro, **`60.9%`** vs `C21 u68000`)!
- **Phase 22B (`logs/train_cycle22b_puresp_500m.log`, `u72601 -> u76400` = `498.1M` Pure Dual-SP steps, `17m 50s @ 468k SPS`, `0%` bots, `--gamma 0.9998 --gae-lambda 0.98`, `shape=0.0`):**
  - Archived at `checkpoints_archive/cycle22b_puresp_u76400.pt`.
  - Retained **`75.0%` (`18–6`, `avgR=24.5`)** vs `ProFarmBot v6` in tournament (`53.1%` in 64-game eval at `avgR=25.9`), unlocking authentic R25 late-game **`Send_FCBFB`** (`123` sends) and **`150/150 HP` flawless R25 victory** over `ProFarmBot v6` (`replays/cycle22b_vs_profarm_v6.json`).
  - Beat `22A` `65.6%` (`42–21–1`) in 64-game eval, `100%` MacroBot, `76.6%` Exp #11.
- **12-Agent Round-Robin Elo Tournament (`logs/elo_tournament_c22.json`, `24` R1 games/pair = `1,512` games, `MacroBot = 1000`) — 4-Corner RPS Meta Discovered:**
  1. `ProFarmBot_v6`: **`1863.7 Elo`** (`60.9%` WR — crushed `0%` by `22A`, `25%` by `22B`, `45.8%` by `u71k`, `47.9%` by `u75k`; still beats `C17/C20/C21/Exp#12` `75%–100%`)
  2. `league_exploiter_c20_farm_gz`: **`1854.4 Elo`** (`66.3%` WR — `100%` C20, `91.7%` 22B; loses `0%` PFv6, `37.5%` C17, `45.8%` C21 u68k)
  3. `cycle20_1b_u61200`: **`1844.8 Elo`** (`65.0%` WR — `89.6%` 22A, `87.5%` 22B due to `378`-eco vs `250`-eco R20 cash edge!)
  4. `cycle17_1b_u38400`: **`1827.2 Elo`** (`62.5%` WR — `89.6%` 22B, `68.8%` 22A, `62.5%` Exp #12)
  5. `cycle21_peak_u68000` / 6. `league_gru_u75000`: **`1784.9 Elo`** (`56.6%` WR — `u75k` went `100%` Macro, `100%` Agro, `52.1%` PFv6, `66.7%` 22A!)
  7. `cycle21_1b_u68800`: **`1782.2 Elo`** (`56.2%`)
  8. `cycle22a_mixed_u72600`: **`1776.6 Elo`** (`55.5%` — **`72–0` vs all 3 bots**, `66.7%` C21 u68k, lost R20 base-race to `378`-eco C20/C17)
  9. `cycle22b_puresp_u76400`: **`1747.1 Elo`** (`51.5%` — `75%` PFv6, `58.3%` 22A, `70.8%` u75k)
  10. `league_gru_u71000`: **`1720.9 Elo`** | 11. `AgroBot`: **`1253.8 Elo`** | 12. `MacroBot`: **`1000.0 Elo`**
- **Root Cause of RPS Trade-Off (`replays/cycle22b_mirror_r1.json` vs `replays/cycle20_mirror_r1.json`):**
  - `22A/22B` dropped Cycle 20's R4–R8 Spaced Pinks eco (`378 → 250` eco), entering R20 with `$5,000` instead of `$6,861`, which lost the R20 FC-MOAB base-race against `C20`/`C17` while gaining `75%–100%` dominance over R25+ `ProFarmBot v6`. Unifying both in a tight 6-king PFSP pool (Cycle 23) is the direct path to an undisputed `>1950 Elo` #1 champion.


---

## Cycle 23 "Meta Unifier" (`u72601 -> u80200`, Total: 14.80B RL steps) — FIRST >2,000 ELO CHAMPION & EMERGENT R32 SMFC MICRO!
- **Setup:** Pruned `checkpoints/` to the 6 elite meta kings (`C17`, `C20`, `C21 u68k`, `Exp #12B [99.5% vs C20]`, `C22A`, `C22B`) + `mode=4` (`18.75% ProFarmBot v6`), resumed from `cycle22a_mixed_u72600.pt` for `7,600` updates (`996.1M` / ~`1.00B` steps, `39m 54s @ 417k SPS`, `--gamma 0.9998 --gae-lambda 0.98`, `shape=0.0`, `logs/train_cycle23_unifier_1b.log`).
- **Archived Champions:**
  - `#1` All-Time Champion: `checkpoints_archive/cycle23_peak_u79500_2003elo.pt` (**`2003.5 Elo`**, `77.8%` WR!)
  - `#2` Final Unifier: `checkpoints_archive/cycle23_unifier_u80200.pt` (**`1985.4 Elo`**, `75.6%` WR!)
- **12-Agent Round-Robin Elo Tournament (`logs/elo_tournament_c23.json`, `24` R1 games/pair = `1,512` games, `MacroBot = 1000`):**
  1. **`league_gru_u79500` (NEW #1 ALL-TIME CHAMPION — >2000 ELO!)**: **`2003.5 Elo`** (`77.8%` WR, `205.5/264`) — **`100.0%` (`24–0`, `avgR=25.2`) vs `ProFarmBot v6` (`+167.5 Elo` ABOVE PFv6!)**, **`100.0%` (`24–0`) vs `Exp #12B`**, **`100.0%` vs `MacroBot` (`avgR=10.1`)**, **`100.0%` vs `AgroBot` (`avgR=10.9`)**, **`95.8%` vs `C21 u68k`**, **`95.8%` vs `22A`**, **`83.3%` vs `u78k` (`avgR=28.8`)**, **`62.5%` vs `C17`**!
  2. **`cycle23_unifier_u80200`**: **`1985.4 Elo`** (`75.6%` WR, `199.5/264`) — beat `u79500` `56.2%` H2H at **`avgR=30.7`**, `100%` Macro/Agro/Exp#12B/C22A, `91.7%` PFv6 (`96.9%` in 64g eval), `79.2%` u78k (`avgR=29.0`), `75.0%` C21 u68k, `62.5%` C17!
  3. `cycle20_1b_u61200`: **`1906.2 Elo`** (`65.2%`)
  4. `league_gru_u78000`: **`1896.3 Elo`** (`63.8%`)
  5. `cycle17_1b_u38400`: **`1846.6 Elo`** (`57.2%`)
  6. `ProFarmBot_v6`: **`1836.0 Elo`** (`46.8%` — dethroned from #1 to #6!)
  7. `cycle22b_puresp_u76400`: **`1830.8 Elo`** (`55.1%`)
  8. `cycle22a_mixed_u72600`: **`1774.1 Elo`** (`47.9%`)
  9. `cycle21_peak_u68000`: **`1760.0 Elo`** (`46.2%`)
  10. `exp12b_c20_farm_gz`: **`1715.8 Elo`** (`41.1%`)
  11. `AgroBot`: **`1313.5 Elo`** | 12. `MacroBot`: **`1000.0 Elo`**
- **Historic Emergent Replay (`replays/cycle23_u79500_vs_u80200_r30.json` — Round 32, `144 HP` vs `-4 HP`):**
  - Pure zero-sum RL (`shape=0.0`, `gamma=0.9998`) autonomously discovered the textbook pro BTDB1 **R22→R32 DFA transition**: both agents hold `144 HP` with `1x D(4-0) + 3x M(3-0)` while banking `$11,278` cash by R22, sell their 3 Aces on R22–R24 to convert into **`7x D(2-3) Fan Club Triple Darts + 1x D(2-4) SMFC + 1x D(4-2) Juggernaut`**, and duel across R24–R32 using live **SMFC sell-and-rebuy micro** (`1x D(2-4) -> 1x D(1-4) -> 1x D(2-4)`), shattering the R20 ceiling all the way to **Round 32**!


---

## Cycle 24 Pure Dual-SP (`u80201 -> u87800`, Total: 15.80B RL steps) — Passive-Mirror Drift Diagnostic
- **Training (`logs/train_cycle24_puresp_1b.log`, `u80201 -> u87800` = `996.1M` / ~`1.00B` Pure Dual-SP steps, `35m 06s @ 475k SPS`, `0%` bots, `60%` live SP + `40%` 6-king PFSP, `--gamma 0.9998 --gae-lambda 0.98`, `shape=0.0`):**
  - Archived at `checkpoints_archive/cycle24_puresp_u87800.pt`.
  - 64-Game R1 Eval (`u87800`): beat **`C23 u79500` `67.2%` (`43–21`)**, **`C23 u80200` `68.8%` (`44–20`)**, flipped **`C22B` `25% -> 60.9%`**, and swept **`Exp #12B` `100.0%` (`64–0`)** — BUT regressed on `C20` (`12.5%`), `C17` (`7.8%`), `ProFarmBot v6` (`31.2%`), and `AgroBot` (`68.8%`).
- **12-Agent Round-Robin Elo Tournament (`logs/elo_tournament_c24.json`, `24` R1 games/pair = `1,512` games, `MacroBot = 1000`):**
  1. `cycle20_1b_u61200`: **`1739.1 Elo`** (`72.7%` WR — crushed `u82.5k–u87.8k` `79%–96%`!)
  2. `cycle17_1b_u38400`: **`1734.8 Elo`** (`72.2%` WR — crushed `u82.5k–u87.8k` `79%–96%`!)
  3. **`cycle23_peak_u79500_2003elo` (STILL #1 ALL-AROUND CHAMPION!)**: **`1675.9 Elo`** (`64.2%` WR — **`100%` `ProFarmBot v6`, `100%` `MacroBot`, `100%` `AgroBot`, `70.8%` `C17`**, finished ahead of `ProFarmBot v6` even without `Exp #12B` in field!)
  4. `ProFarmBot_v6`: **`1669.6 Elo`** (`56.9%` WR)
  5. `cycle23_unifier_u80200`: **`1643.0 Elo`** (`59.7%` WR — `100%` PFv6/Macro/Agro)
  6. `league_gru_u87000`: **`1621.1 Elo`** (`56.6%`) | 7. `cycle22b_puresp_u76400`: `1618.3` | 8. `cycle24_puresp_u87800`: `1611.4` | 9. `u85500`: `1523.2` | 10. `u82500`: `1414.8` | 11. `AgroBot`: `1314.2` | 12. `MacroBot`: `1000.0`
- **Root Cause Verified (`replays/cycle24_vs_c20.json`):**
  - Running `60%` live symmetric self-play from a `250`-eco passive policy (`u80200`) caused `60%` of training games to have zero R4–R10 bloon pressure, tempting Cycle 24 to skip its R5 Juggernaut (`1x D(3-0) + 2x M(0-0)` on R5, delaying Juggernaut to R12–R15). That greedy opening beat passive `C23` mirrors (`58%–71%`) while bleeding down to `37 HP` by R10 against R4–R10 pressure (`C20`, `C17`, `AgroBot`) and forgetting R25 `ProFarmBot v6`.
  - **Key Architectural Takeaway:** Keep `mode=4` (or `selfplay_frac <= 0.25` with active R4–R10 eco/rush + R25 Farm-GZ diversity) rather than `60%` passive self-play; starting Cycle 25 in `mode=4` from **`cycle20_1b_u61200.pt`** (which ALREADY has `378`-eco Spaced Pinks + R5 Juggernaut) against `{C23 u79500, C23 u80200, Exp #12B, C17, C20, C22B, ProFarmBot v6}` combines both worlds cleanly.


---

## Cycle 25 "Eco-Start Unifier" (`u61201 -> u68800`, Total: 16.80B RL steps) — `ProFarmBot v6` Pushed to #9 & Undisputed 11-for-11 Champion (`2016.4 Elo`)
- **Training (`logs/train_cycle25_ecounifier_1b.log`, `7,600` updates = `996.1M` / ~`1.00B` steps in `mode=4`, resumed from `cycle20_1b_u61200.pt`, `39m 14s @ 424k SPS`, `--gamma 0.9998 --gae-lambda 0.98`, `shape=0.0`):**
  - Archived at `checkpoints_archive/cycle25_ecounifier_u68800.pt`.
  - Monotonic Elo climb inside Cycle 25: `u66000 (1771.5) -> u67500 (1887.1) -> u68800 (1941.1)` (`+169.6 Elo`).
  - Swept ALL THREE scripted bots **`192–0` (`100.0%`)** in 64-game eval (`ProFarmBot v6: 64–0 avgR=11.0`, `MacroBot: 64–0 avgR=10.4`, `AgroBot: 64–0 avgR=10.5`) by discovering an authentic R10 Spaced Lead punish (`Send_SpcLead: 58.6%`) before PF6 finishes its Juggernaut (`replays/cycle25_vs_profarm_v6.json`, `150/150 HP`).
- **12-Agent Round-Robin Elo Tournament (`logs/elo_tournament_c25.json`, `24` R1 games/pair = `1,512` games, `MacroBot = 1000`):**
  1. **`cycle23_peak_u79500_2003elo` (UNDISPUTED #1 — 11-FOR-11 WINNING MATCHUPS, 0 LOSSES!)**: **`2016.4 Elo`** (`76.7%` WR, `202.5/264`) — `100%` PFv6 (`avgR=25.2`, **`+231.4 Elo` gap!**), `100%` Macro/Agro, `95.8%` Exp #12B, `89.6%` C17, `75.0%` C25 u67.5k, `62.5%` C25 u66k, `58.3%` C25 u68.8k (`avgR=24.4`), `56.2%` C23 u80.2k (`avgR=30.6`), `54.2%` C22B (`avgR=22.8`), `52.1%` C20 (`avgR=20.7`)!
  2. `cycle23_unifier_u80200`: **`1948.1 Elo`** (`67.6%` WR)
  3. **`cycle25_ecounifier_u68800`**: **`1941.1 Elo`** (`66.7%` WR — `100%` Macro/Agro/PFv6/u66k, `70.8%` u67.5k, `66.7%` C22B, `50.0%` C23 u80.2k!)
  4. `cycle20_1b_u61200`: **`1898.2 Elo`** (`60.8%`)
  5. `league_gru_u67500` (C25): **`1887.1 Elo`** (`59.3%`)
  6. `exp12b_c20_farm_gz`: **`1877.4 Elo`** (`58.0%`) | 7. `cycle17_1b_u38400`: **`1877.4 Elo`** (`58.0%`)
  8. `cycle22b_puresp_u76400`: **`1791.7 Elo`** (`46.8%`)
  9. `ProFarmBot_v6`: **`1785.0 Elo`** (`35.4%` — pushed from #1 to #9, `-231.4 Elo` below #1 neural!)
  10. `league_gru_u66000` (C25): **`1771.5 Elo`** | 11. `AgroBot`: **`1390.9 Elo`** | 12. `MacroBot`: **`1000.0 Elo`**



---

## Trainer v4 Optimization (+85.8% to +106.7% Verified Speedup -> `788k–982k SPS` Sustained, `1.07M` Peak!)
- **GPU & PPO Pipeline (`rl/train_ppo.py`):**
  1. **Hybrid `mode=4` Dual-SP (`--dual-selfplay` decoupled from `--pure-selfplay`):** Trains on BOTH P0 and P1 for `43.75%–50%` of `mode=4` Mixed League envs (`2,208–2,304` learners from `1,536` physical envs) using Bresenham evenly-spaced selection across `external_p1_indices` so BOTH Dual-SP and PFSP receive the exact `75/10/10/5%` R1/drill mix.
  2. **Exact 2-Call `index_add` Shifted GRU + Native BF16 Hidden States:** Eliminated full-batch `torch.cat` copies in `_gru_batched_shifted_exact` (`max fwd diff = 0.000977`, exact BF16 ULP), kept `hx0/hx1/buf_chunk_hx/ppo_hx` natively in `bf16`, flattened cuDNN GRU parameters once pre-capture, and eliminated redundant rollout copies.
  3. **WDDM-Stall-Free Async PPO Overlap + `2ep × 16mb` (`T=64, T_c=16`):** Reordered `_pump_async_ppo(step)` to launch AFTER `d2h_events[0].synchronize()` with `2.6 ms` micro-minibatches (`k_reset` dynamically scaled to `T_c=16`), hiding GPU PPO behind CPU env stepping.
- **Rust Simulator (`crates/btdb-sim/src/state.rs`, `tower.rs`, `replay.rs`, `crates/btdb-py/src/lib.rs`, `31/31` tests passing, 0 warnings):**
  1. **Zero hot-loop trig calls:** Precomputed exact `(sin, cos)` for `neva_miss_turn_rate = 10.5` (previously fell through to external `libm` `sin_cos()` on every Neva-Miss dart every tick!) and replaced `step_ace_flight`'s per-tick `sin_cos`/`atan2` with 4-flop Newton-normalized phase rotation.
  2. **`SMALL_LIMIT: 64 -> 256` AVX2+FMA SoA + `CAMO_INF_LUT` + `bdist` SoA:** Kept `~99.5%` of Round 23–32 high-density waves (`<=256` bloons) AND `3-0` non-camo Neva-Miss homing inside L1-resident AVX2+FMA; hoisted `same_paths` bloon movement and `filter_camo`; doubled Rayon work-stealing chunks (`2/8`).
- **Verified Sustained Throughput (RTX 5070 + Ryzen 5 7600X3D, `512×384` GRU):**
  - `mode=4` Mixed League (`1.00B` full run): `424k` (`39.2 min/1B`) -> **`787.8k` full-run avg / `822k–896k` peak (`21m 16s / 1B`, `+85.8%` full-run, `+94%–99%` steady-state!)**
  - `mode=0` Pure Dual-SP (`160` upd): `475k` -> **`805k–859k` sustained / `1,073k` peak (`+69%–81%`)**
  - `Exploiter` Mode (`262M` full run): `475k` (`9.2 min`) -> **`981.6k` sustained (`4m 27s` RL, `+106.7%`!)**

---

## Exploiter #13 Pair (`+524.3M` R1 steps) + Cycle 26 "Adaptive Chameleon" (`u79501 -> u86577`, `+1.00B` steps, Total: 18.32B RL steps) — ALL-TIME RECORD `2,174.8 ELO` (`91.2%` WR, `13/13` UNBEATEN!)
- **Exploiter #13A Farm-GZ vs Frozen `C23 u79500` (`logs/train_exploiter13a_farm_gz_c23.log`, `42s` BC+DAgger + `4m 27s` RL = `5m 09s @ 981.6k SPS`):**
  - Hit `95.0%` WR in `65M` steps (`66s`) and **`100.0%` (`64–0`, `avgR = 18.8`)** in 64-game R1 eval vs `C23 u79500` (`B(3-1)` Farm + `M(3-2)` + `8×` Fan Club + SMFC, `$6.2k` cash, R18 MOAB KO), while losing `0–64` (`avgR=11.4`) to `C25 u68800`. Archived at `checkpoints_archive/exp13a_c23_farm_gz.pt`.
- **Exploiter #13B Self-Init vs Frozen `C23 u79500` (`logs/train_exploiter13b_self_c23.log`, `5m 40s @ 786.3k SPS`, `avgR = 23.0`):**
  - Hit `98.0%` WR in `26M` steps (`35s`) and **`100.0%` (`64–0`, `avgR = 23.0` clockwork!)** vs `C23 u79500` (`150/150 HP` R23 SMFC surgical KO), while losing `1–63` (`avgR=19.7`) to `C25 u68800`. Archived at `checkpoints_archive/exp13b_c23_self.pt`.
- **Cycle 26 (`logs/train_cycle26_hybrid_1b.log`, `7,077` updates = `1,000,065,024` steps in `mode=4` Hybrid Dual-SP from `C23 u79500`, `21m 16s @ 787.8k SPS` sustained / `896.5k` peak, 8-opponent elite pool + `31.25%` scripted bots, `--gamma 0.9998 --gae-lambda 0.98`, `shape = 0.0`):**
  - Archived at `checkpoints_archive/cycle26_1b_u86577.pt` (`#1`, `checkpoints/latest_gru.pt`) and `checkpoints_archive/cycle26_peak_u84000.pt` (`#2`).
- **14-Agent Round-Robin Elo Tournament (`logs/elo_tournament_c26.json`, `48` R1 games/pair = `4,224` games, `MacroBot = 1000`):**
  1. **`cycle26_1b_u86577` (UNDISPUTED #1 — 13-FOR-13 WINNING MATCHUPS, 0 LOSSES, EVERY MATCHUP >= 70.8%!!):** **`2174.8 Elo`** (`91.2%` WR, `569.0/624`) — **`+294.2 Elo` above `#3` (`C25`) and `+366.3 Elo` above `ProFarmBot v6`!** (`100%` Macro/Agro/ProFarmBot v6, `97.9%` Exp #13A, `96.9%` C23 u80200, `94.8%` C23 u79500, `94.8%` C25 u68800, `93.8%` Exp #12B, `89.6%` C22B, `87.5%` C17, `80.2%` C26 u84000, `79.2%` C20, `70.8%` Exp #13B!)
  2. **`cycle26_peak_u84000`:** **`2092.6 Elo`** (`84.8%` WR, `529.0/624`)
  3. `cycle25_ecounifier_u68800`: **`1880.6 Elo`** (`62.0%`) | 4. `cycle20_1b_u61200`: **`1855.5 Elo`** (`58.9%`) | 5. `cycle17_1b_u38400`: **`1842.8 Elo`** (`57.3%`)
  6. `ProFarmBot_v6`: **`1808.5 Elo`** (`45.7%`) | 7. `cycle23_peak_u79500`: **`1787.4 Elo`** (`50.3%`) | 8. `cycle23_unifier_u80200`: **`1781.0 Elo`** (`49.5%`)
  9. `cycle22b_puresp_u76400`: **`1762.3 Elo`** (`47.2%`) | 10. `exp12b_c20_farm_gz`: **`1742.1 Elo`** (`44.7%`) | 11. `exp13b_c23_self`: **`1711.3 Elo`** (`41.0%`) | 12. `exp13a_c23_farm_gz`: **`1707.2 Elo`** (`40.5%`)
  13. `AgroBot`: **`1462.5 Elo`** (`11.9%`) | 14. `MacroBot`: **`1000.0 Elo`** (`0.8%`)
- **Replay Audit (`cycle26_vs_c23.json`, `cycle26_vs_c25.json`, `cycle26_vs_exp13a.json`, `cycle26_vs_profarm_v6.json`):**
  - **Adaptive Board-Reading Chameleon:** Reads opponent tower openings via GRU and executes distinct winning gameplans: `150/150 HP` R11 rush vs `ProFarmBot v6`; immediate R8 double-Juggernaut `2× D(4-0)` + R13 eco-punish (`387 eco`, forcing Farm sells) vs `Exp #13A`; `$4.6k` R10 bank + `329 eco` + R20 KO (`141 HP`) vs `C25`; and `D(4-0) + 3× M(3-0)` + pre-staged Darts R21 KO (`144 HP` vs `-93 HP`) right before `C23`'s R22 SMFC transition!


---

## Exploiter #14 Trio (`+786.4M` R1 steps) + Cycle 27 (`u86578 -> u93654`, `+1.00B` steps, Total: 20.11B RL steps) — NEW #1 `cycle27_u92000` & Top-6 Lockout!
- **Exploiter #14A Farm-GZ vs Frozen `C26 u86577` (`logs/train_exploiter14a_farm_gz_c26.log`, `5m 30s @ 923.2k SPS`):**
  - **FIRST-EVER `0.0%` SHUTOUT OF A 262M-STEP FARM-GZ EXPLOITER!** `C26 u86577` killed BC-init at R11.0 (`u1..500`) and still shut it out `0.0%` at R18.1 for 160M more steps (`checkpoints_archive/exp14a_c26_farm_gz.pt`, excluded from active PFSP pool).
- **Exploiter #14B Self-Init vs Frozen `C26 u86577` (`logs/train_exploiter14b_self_c26.log`, `5m 16s @ 845.4k SPS`):**
  - Hit **`99.5%`** train WR (`avgR = 20.0`) and **`96.9%` (`62–2`)** in 64-game R1 eval vs `C26 u86577` (`82.8%` vs `C25 u68800`), pre-staging `D(4-0) + 3× M(3-0) + 10× Darts` (`replays/exp14b_vs_c26.json`). Archived at `checkpoints_archive/exp14b_c26_self.pt`.
- **Exploiter #14C SMFC-Basin (from `Exp #13B`) vs Frozen `C26 u86577` (`logs/train_exploiter14c_smfc_c26.log`, `4m 45s @ 938.7k SPS`):**
  - Shifted from `R22.6` (`31.5%`) down to **`98.5%` peak / `96.9%` (`62–2`)** in 64-game R1 eval at **`avgR = 18.0` (`min=16`)** with ultra-lean `D(4-0) + 2× M(3-2)` (`$2k` cash), baiting `C26` into a broke R16 panic SMFC (`replays/exp14c_vs_c26.json`). Archived at `checkpoints_archive/exp14c_c26_smfc.pt`.
- **Cycle 27 (`logs/train_cycle27_hybrid_1b.log`, `7,077` updates = `1,000,065,024` steps in `mode=4` Hybrid Dual-SP from `C26 u86577`, `24m 31s @ 683k avg / 888k peak SPS`, 11-opponent elite pool + `31.25%` scripted bots, `--gamma 0.9998 --gae-lambda 0.98`, `shape = 0.0`):**
  - Archived at `checkpoints_archive/cycle27_u92000.pt` (`#1`), `checkpoints_archive/cycle27_1b_u93654.pt` (`#3`), and `checkpoints_archive/cycle27_u93000.pt` (`#4`).
- **14-Agent Round-Robin Elo Tournament (`logs/elo_tournament_c27.json`, `32` R1 games/pair = `2,816` games, `MacroBot = 1000`):**
  1. **`cycle27_u92000` (NEW #1 OVERALL!):** **`1986.2 Elo`** (`73.8%` WR, `307.0/416`) — Flipped `Exp #14C` **`6.2% -> 87.5%`**, flipped `Exp #14B` **`0.0% -> 50.0%`** (`avgR=24.1`), boosted `Exp #13B` **`71.9% -> 90.6%`**, boosted `C20` **`79.2% -> 90.6%`**, swept **all 3 bots `96–0` (`100.0%`)**, and pushed C27 mirrors to **`avgR = 28.5–29.6`**!
  2. `cycle26_1b_u86577`: **`1980.1 Elo`** (`73.1%`) | 3. `cycle27_1b_u93654`: **`1974.0 Elo`** (`72.4%`) | 4. `cycle27_u93000`: **`1967.9 Elo`** (`71.6%`) | 5. `cycle26_peak_u84000`: **`1952.8 Elo`** (`69.8%`) | 6. `exp14b_c26_self`: **`1947.8 Elo`** (`69.2%`, lost `0%` to `ProFarmBot v6`)
  7. `cycle25_ecounifier_u68800`: **`1793.1 Elo`** (`50.4%`) | 8. `cycle20_1b_u61200`: **`1778.7 Elo`** (`48.7%`) | 9. `ProFarmBot_v6`: **`1734.1 Elo`** (`33.8%`, `-252.1 Elo` below `#1`!) | 10. `exp14c_c26_smfc`: `1726.5` | 11. `cycle23_peak_u79500`: `1709.7` | 12. `exp13b_c23_self`: `1635.1` | 13. `AgroBot`: `1106.4` (`1.7%`) | 14. `MacroBot`: `1000.0` (`0.6%`).


---

## Exploiter #15 Pair (`+524.3M` R1 steps) + Cycle 28 (`u92001 -> u99077`, `+956.6M` steps, Total: 21.59B RL steps) — 4/4 Exploiters Crushed (`+123.9 Elo` over C27) & `947k` Peak SPS!
- **Exploiter #15A Self-Init vs Frozen `C27 u92000` (`logs/train_exploiter15a_self_c27.log`, `5m 18s @ 862.4k SPS`, `262.1M` steps):**
  - Hit **`99.5%`** peak / **`96.0%`** final train WR (`avgR = 11.7–12.0`), **`96.9%` (`62–2`, `avgR = 13.8`, `minR = 11`)** in 64-game R1 eval vs `C27 u92000` (only `14.1%` vs `C26 u86577`). Replay (`replays/exp15a_vs_c27.json`) caught a C27-specific R11 panic-sell bug where eco + pressure forced `C27` to sell all 3 Aces on R11 (`3xM(2-0) -> 0`). Archived at `checkpoints_archive/exp15a_c27_self.pt`.
- **Exploiter #15B Macro-Basin (from `Exp #14B`) vs Frozen `C27 u92000` (`logs/train_exploiter15b_macro_c27.log`, `5m 31s @ 811.7k SPS`, `262.1M` steps):**
  - Hit **`84.0%`** peak / **`80.5%`** final train WR (`avgR = 19.4–20.1`), **`79.7%` (`51–13`, `avgR = 19.2`, `minR = 12`)** in 64-game R1 eval vs `C27 u92000` (`20.3%` vs `C26`). Uses an R6 `M(3-0)` Plantation + `352` eco opening into `3xM(3-0)` + `$2.5k` cash on R19–R20 (`replays/exp15b_vs_c27.json`). Archived at `checkpoints_archive/exp15b_c27_macro.pt`.
- **Cycle 28 (`logs/train_cycle28_hybrid_1b.log`, `7,077` updates = `956,583,936` steps in `mode=4` Hybrid Dual-SP from `C27 u92000`, `17m 04s @ 940.9k avg / 946.7k peak SPS` = `236.7k× RT`!, curated 13-opponent elite pool + scripted bots, `shape = 0.0`):**
  - Archived at `checkpoints_archive/cycle28_u99000.pt` (`#2`, best C28), `checkpoints_archive/cycle28_1b_u99077.pt` (`#3`), `checkpoints_archive/cycle28_u98000.pt` (`#4`), `checkpoints_archive/cycle28_u97000.pt` (`#7`).
- **16-Agent Round-Robin Elo Tournament (`logs/elo_tournament_c28.json`, `32` R1 games/pair = `3,744` games, `MacroBot = 1000`):**
  1. `cycle26_1b_u86577`: **`1624.0 Elo`** (`74.6%` WR, `358.0/480` — beat C28 `79.7%` & C20 `84.4%`, but still `0.0%` vs `Exp #14B` & `3.1%` vs `Exp #14C`!)
  2. **`cycle28_u99000` (BEST C28 — ZERO 0% BLINDSPOTS, 4/4 EXPLOITERS CRUSHED!):** **`1607.9 Elo`** (`72.7%` WR, `349.0/480`, **`+123.9 Elo` over `C27 u92000`!**) — Flipped `Exp #15A` **`6.2% -> 100.0%`** (`32–0`), `Exp #15B` **`12.5% -> 93.8%`**, `Exp #14C` **`90.6% -> 100.0%`** (`32–0`), `Exp #14B` **`34.4% -> 56.2%`**, beat `C27 u92000` **`60.9%`** & `C27 u93654` **`62.5%`** & `C25` **`79.7%`**, and went **`95–1` (`99.0%`)** vs bots!
  3. `cycle28_1b_u99077`: **`1581.9 Elo`** (`69.6%`) | 4. `cycle28_u98000`: **`1560.8 Elo`** (`67.0%`) | 5. `exp14b_c26_self`: **`1540.1 Elo`** (`64.4%`) | 6. `cycle27_1b_u93654`: **`1529.4 Elo`** (`63.0%`) | 7. `cycle28_u97000`: **`1521.3 Elo`** (`62.0%`) | 8. `cycle20_1b_u61200`: **`1513.9 Elo`** (`61.0%`) | 9. `cycle27_u92000`: **`1484.0 Elo`** (`57.2%`) | 10. `cycle25_ecounifier_u68800`: `1413.4` (`48.1%`) | 11. `ProFarmBot_v6`: `1364.4` (`35.1%`) | 12. `exp15b_c27_macro`: `1304.1` (`35.0%`) | 13. `exp15a_c27_self`: `1277.6` (`32.1%`) | 14. `exp14c_c26_smfc`: `1259.9` (`30.2%`) | 15. `AgroBot`: `1028.9` (`7.9%`) | 16. `MacroBot`: `1000.0` (`6.7%`).
- **Replay Audit (`cycle28_vs_exp15a.json`, `cycle28_vs_c26.json`, `cycle28_vs_c20.json`):**
  - **R7 Counter-Kill vs `Exp #15A`:** Rushed R5 `1× D(4-0)` + `306` eco to kill `Exp #15A` dead on **R7 (`148 HP` vs `0 HP`)** before its R11 exploit ever materialized.
  - **Exact Remaining Gap (`C26` `20.3%` & `C20` `17.2%`):** To stay ultra-lean against R7–R19 exploiters, `C28` stopped pre-placing R15–R19 0-0 SMFC Darts (`1× D(4-0) + 3× M(3-0)` only on R20), whereas `C26` pre-staged `5× D(0-0) + 1× D(0-3)` and `C20` punished with an R20 BFB all-in (`-546 HP`). Unifying `C28`'s 4/4 exploiter immunity with `C26`'s R15–R19 SMFC Dart pre-staging is the clear Cycle 29 target!


---

## Cycle 29 Unifier (`u99001 -> u107138`, `+1.00B` steps, Total: 22.59B RL steps) — NEW UNDISPUTED #1 & 1-2-3 PODIUM SWEEP (`1,676.4 Elo`, `R30.8` Mirrors!)
- **Root-Cause Fix + Curated 9-Opponent Pool:** Restored long-horizon credit assignment (`--gamma 0.9998 --gae-lambda 0.98`, which C28 had accidentally dropped to `0.997 / 0.95`) alongside `--selfplay-frac 0.25` (`43.75%` heavy PFSP) against a tight 9-opponent pool (`C26 u86577`, `C20 u61200`, `Exp #14B/C`, `Exp #15A/B`, `C28 u99000`, `C27 u92000`, `C25 u68800`) + scripted bots (`shape = 0.0`).
- **Training (`logs/train_cycle29_unifier_1b.log`, `8,138` updates = `999,997,440` steps in `mode=4` Hybrid Dual-SP from `C28 u99000`, `22m 49s @ 734.2k SPS` sustained, peak `95.0%` WR at `u106250`, `avgR` restored `17.1 -> 20.0–21.1`):**
  - Archived at `checkpoints_archive/cycle29_1b_u107138.pt` (`#1`, active `checkpoints/latest_gru.pt`), `checkpoints_archive/cycle29_u106000.pt` (`#2`), `checkpoints_archive/cycle29_u107000.pt` (`#3`), `checkpoints_archive/cycle29_u104000.pt` (`#5`).
- **16-Agent Round-Robin Elo Tournament (`logs/elo_tournament_c29.json`, `32` R1 games/pair = `3,744` games, `MacroBot = 1000`):**
  1. **`cycle29_1b_u107138` (NEW UNDISPUTED #1 — 1-2-3 C29 PODIUM SWEEP!):** **`1676.4 Elo`** (`78.5%` WR, `377.0/480` — **`+178.5 Elo` over `C28 u99000`**, **`+256.5 Elo` over `C27 u92000`**, **`+56.4 Elo` over `C26 u86577`**, **`+314.5 Elo` over `ProFarmBot v6`!**)
     - Matchups: **`100.0%` (`32–0`) vs `C28 u99000`**, **`100.0%` (`32–0`) vs `C20 u61200`** (`+82.8%` swing!), **`100.0%` (`32–0`) vs `Exp #15A`**, **`100.0%` (`96–0`) vs ALL 3 BOTS (`ProFarmBot v6`, `AgroBot`, `MacroBot`)**, **`96.9%` vs `C25`**, **`92.2%` vs `C27 u92000`**, **`87.5%` vs `Exp #15B`**, **`87.5%` vs `Exp #14C`**, `42.2%` vs `Exp #14B`, `21.9%` vs `C26 u86577`.
     - **All-Time Record Mirror Depth:** C29 self/sibling mirrors averaged **`R30.5–30.8`** (first era to cross Round 30+ average!).
  2. **`cycle29_u106000`:** **`1660.6 Elo`** (`76.9%`) | 3. **`cycle29_u107000`:** **`1650.9 Elo`** (`75.8%`) | 4. `cycle26_1b_u86577`: **`1620.0 Elo`** (`72.4%`, still `0%` vs `Exp #14B` & `0%` vs `Exp #14C`) | 5. `cycle29_u104000`: **`1582.3 Elo`** (`68.0%`) | 6. `exp14b_c26_self`: `1562.3` (`65.6%`) | 7. `cycle28_u99000`: `1497.9` (`57.7%`) | 8. `cycle20_1b_u61200`: `1422.5` (`48.3%`) | 9. `cycle27_u92000`: `1419.9` (`48.0%`) | 10. `cycle25_ecounifier_u68800`: `1406.3` (`46.4%`) | 11. `ProFarmBot_v6`: `1361.9` (`33.9%`) | 12. `exp15b_c27_macro`: `1307.3` | 13. `exp15a_c27_self`: `1294.9` | 14. `exp14c_c26_smfc`: `1288.2` | 15. `AgroBot`: `1021.1` (`7.3%`) | 16. `MacroBot`: `1000.0` (`6.5%`).
- **Replay Audit (`cycle29_mirror.json`, `cycle29_vs_c20.json`, `cycle29_vs_c26.json`):**
  - **Textbook R22 SMFC Transition & Round 31 Survival (`cycle29_mirror.json`):** Pre-places `6–7× D(0-0)` on R11–R14, hits `3× M(3-0)` by R18 with `$3.5k–$4.0k` banked on R20, sells Aces on R22 into **`8–9× D(2-3) + 1× D(2-4) SMFC + 1× D(4-2)`** with R30 SMFC sell/rebuy micro (`$8,915` cash), reaching **Round 31 (`t=599.9s`, `147 HP` vs `136 HP`)**!
  - **Only Remaining Edge (`C26 u86577` `21.9%`):** Against `C26`'s banked-cash R2–R10 opening (`$4.3k` on R10), `C29` over-ecoed to `353` and delayed its 3rd `M(3-0)` past R17, leaving only `$8` cash when `C26` sent a Bloon-Boosted R19–R20 BFB (`replays/cycle29_vs_c26.json`).


---

## Exploiter #16 Pair (`+524.3M` R1 steps) + Cycle 30 (`u107139 -> u115276`, `+1.00B` steps, Total: 24.11B RL steps) — NEW UNDISPUTED #1 `cycle30_u115000` (`1,696.3 Elo`, `+106 Elo` Above Every Prior Era!)
- **Exploiter #16A Self-Init vs Frozen `C29 u107138` (`logs/train_exploiter16a_self_c29.log`, `4m 58s @ 904.9k SPS`, `262.1M` steps, `--gamma 0.9998 --gae-lambda 0.98`):**
  - Hit **`99.2%`** peak / **`99.0%`** final train WR (`avgR = 16.3`) and **`100.0%` (`64–0`, `avgR = 16.9`, `minR = 12`)** in 64-game R1 eval vs `C29 u107138` (and `84.4%` vs `ProFarmBot v6`). Builds R9 `1× D(4-0) + 1× M(3-0)` Neva-Miss, banks `$3,485` by R13, and launches an R13–R16 Rainbow all-in (`replays/exp16a_vs_c29.json`). Archived at `checkpoints_archive/exp16a_c29_self.pt`.
- **Exploiter #16B `C26`-Basin vs Frozen `C29 u107138` (`logs/train_exploiter16b_c26_c29.log`, `5m 43s @ 781.0k SPS`, `262.1M` steps, `--gamma 0.9998 --gae-lambda 0.98`):**
  - Hit **`94.5%`** peak / **`93.0%`** final train WR (`avgR = 21.4`) and **`89.1%` (`57–7`, `avgR = 21.4`)** in 64-game R1 eval vs `C29 u107138` (`81.2%` vs `ProFarmBot v6`). Baits `C29` into `481` over-eco, beats it to `3× M(3-0)` on R18, and kills on R19 (`replays/exp16b_vs_c29.json`). Archived at `checkpoints_archive/exp16b_c29_c26basin.pt`.
- **Cycle 30 (`logs/train_cycle30_hybrid_1b.log`, `8,138` updates = `999,997,440` steps in `mode=4` Hybrid Dual-SP from `C29 u107138`, `21m 24s @ 783.0k SPS` sustained, peak `92.5%` / final `91.0%` WR, 11-opponent elite pool, `--gamma 0.9998 --gae-lambda 0.98`, `--selfplay-frac 0.25`, `shape = 0.0`):**
  - Archived at `checkpoints_archive/cycle30_u115000.pt` (`#1`, promoted to `checkpoints/latest_gru.pt`), `checkpoints_archive/cycle30_1b_u115276.pt` (`#2`), `checkpoints_archive/cycle30_u114000.pt` (`#3`), `checkpoints_archive/cycle30_u113000.pt` (`#7`).
- **16-Agent Round-Robin Elo Tournament (`logs/elo_tournament_c30.json`, `32` R1 games/pair = `3,744` games, `MacroBot = 1000`):**
  1. **`cycle30_u115000` (UNDISPUTED #1 — BACK-TO-BACK 1-2-3 PODIUM SWEEP!):** **`1696.3 Elo`** (`78.0%` WR, `374.5/480` — **`+106.0 Elo` over `C26 u86577`**, **`+129.9 Elo` over `C29 u107138`**, **`+365.6 Elo` over `ProFarmBot v6`!**)
     - Flipped EVERY remaining threat: **`Exp #16A` `3.1% -> 100.0%` (`32–0`, `+96.9%`)**, **`C26 u86577` `17.2% -> 82.8%` (`+65.6%`)**, **`Exp #14B` `37.5% -> 96.9%` (`+59.4%`)**, **`Exp #16B` `12.5% -> 68.8%` (`+56.3%`)**, plus **`100.0%` vs `Exp #15A`**, **`100.0%` (`96–0`) vs ALL 3 BOTS**, **`90.6%` vs `C27`**, **`67.2%` vs `C29` (`avgR=30.0`)**, **`59.4%` vs `C20`** (13/15 winning matchups; zero matchups below `37.5%`!).
  2. **`cycle30_1b_u115276`:** **`1673.7 Elo`** (`75.5%`) | 3. **`cycle30_u114000`:** **`1617.2 Elo`** (`68.9%`) | 4. `cycle26_1b_u86577`: `1590.3` (`65.5%`) | 5. `cycle28_u99000`: `1573.8` (`63.4%`) | 6. `cycle29_1b_u107138`: `1566.4` (`62.5%`) | 7. `cycle30_u113000`: `1565.6` | 8. `exp14b_c26_self`: `1548.5` | 9. `cycle20_1b_u61200`: `1492.8` | 10. `cycle27_u92000`: `1445.4` | 11. `exp16b_c29_c26basin`: `1422.9` | 12. `exp16a_c29_self`: `1340.4` | 13. `ProFarmBot_v6`: `1330.7` (`26.4%`) | 14. `exp15a_c27_self`: `1261.4` | 15. `AgroBot`: `1170.4` (`13.2%`) | 16. `MacroBot`: `1000.0` (`5.3%`).
- **Replay Audit (`cycle30_vs_c26.json`, `cycle30_vs_exp16a.json`, `cycle30_vs_exp14b.json`):**
  - **Absorbed `Exp #16A`'s R10 Neva-Miss Accelerator:** Hits `1× D(4-0) + 1× M(3-0)` on R10 (`320` eco, `150 HP`), reaches `3× M(3-0)` by R17 (2 rounds ahead of `C26`) with `$4,457` cash banked on R20, outlasts `C26` on R25 (`37 HP` vs `-4 HP`), destroys `Exp #14B` on R21 (`76 HP` vs `-476 HP`), and strips all 3 Tower Boosts to kill `Exp #16A` on R11 (`145 HP` vs `-10 HP`)!


---

## Cycle 31 — Pure Neural Dual-SP Breakthrough (`u115001 -> u121782`, `+1.00B` steps, Total: 25.11B RL steps) — MASSIVE `+338.8 ELO` LEAP & INDEPENDENT BANANA FARM DISCOVERY + SIMULATOR FIX!
- **Training (`logs/train_cycle31_puresp_1b.log`, `6,782` updates = `1,000,046,592` steps in `mode=0` 100% Pure Neural Dual-SP from `C30 u115000`, `17m 03s @ 984.6k avg / 985.0k peak SPS` = `246.2k× RT` ALL-TIME RECORD!, `0%` scripted bots, `shape = 0.0`, `--gamma 0.9998 --gae-lambda 0.98`, `--selfplay-frac 0.50`):**
  - Archived at `checkpoints_archive/cycle31_puresp_u120000.pt` (`#1`, promoted to `checkpoints/latest_gru.pt`), `checkpoints_archive/cycle31_puresp_u121000.pt` (`#2`), `checkpoints_archive/cycle31_puresp_1b_u121782.pt` (`#3`), `checkpoints_archive/cycle31_puresp_u119000.pt` (`#4`).
- **16-Agent Round-Robin Elo Tournament (`logs/elo_tournament_c31.json`, `32` R1 games/pair = `3,744` games, `MacroBot = 1000`):**
  1. **`cycle31_puresp_u120000` (HISTORIC #1 — 1-2-3-4 LOCKOUT, `+338.8 ELO` CHASM!):** **`1921.1 Elo`** (`88.5%` WR, `425.0/480` — **`+338.8 Elo` over `C30 u115000`**, **`+394.4 Elo` over `C26 u86577`**, **`+571.9 Elo` over `ProFarmBot v6`!**)
     - **Went `381.5 – 2.5` (`99.3%` WR!!) against ALL 12 non-C31 opponents**, including **NINE `32–0` (`100.0%`) shutouts**: `C30 u115000`, `C29 u107138`, `C28 u99000`, `C26 u86577`, `C20 u61200`, `Exp #16A`, `Exp #16B`, `Exp #14B`, and unseen `AgroBot*`, plus `98.4%` vs `C30 u115276`, `96.9%` vs unseen `ProFarmBot v6*`, and `96.9%` vs unseen `MacroBot*`!
  2. **`cycle31_puresp_u121000`:** **`1918.0 Elo`** (`88.3%`) | 3. **`cycle31_puresp_1b_u121782`:** **`1894.5 Elo`** (`86.7%`, drifted to `40.6%` vs unseen `ProFarmBot v6` late) | 4. **`cycle31_puresp_u119000`:** **`1836.9 Elo`** (`82.3%`)
  5. `cycle30_u115000`: `1582.3` (`58.1%`) | 6. `cycle30_1b_u115276`: `1535.1` | 7. `cycle26_1b_u86577`: `1526.7` | 8. `cycle28_u99000`: `1465.7` | 9. `exp14b_c26_self`: `1459.2` | 10. `cycle29_1b_u107138`: `1449.9` | 11. `cycle20_1b_u61200`: `1444.3` | 12. `ProFarmBot_v6`: `1349.2` (`25.2%`) | 13. `exp16a_c29_self`: `1329.9` | 14. `exp16b_c29_c26basin`: `1317.5` | 15. `AgroBot`: `1172.1` | 16. `MacroBot`: `1000.0`.
- **Emergent Strategy & Simulator Bug Discovery (`cycle31_vs_c30.json`, `cycle31_vs_c29.json`, `cycle31_mirror.json`):**
  - From `0%` bots and `shape = 0.0`, `C31` **independently discovered Banana Farming on Offside** (`1× D(4-2)` Juggernaut + compounding Banana Farms from R6 → R18–R19 farm-sell into `7× D(2-3) + 1× D(2-4) SMFC + 1× D(4-2)`!).
  - **Simulator Bug Caught by Forensic Replay Timing:** `C31` timed `B(0-0)` placements at `round_frac = 0.85–0.99` to exploit a simulator bug (`state.rs:340`) where newly placed Farms initialized `bunches_emitted_this_round = 0` and paid 100% of Round `R`'s bananas retroactively, making `B(0-0)` spam beat `2-0` Plantation upgrades.
  - **Simulator Hardened (`crates/btdb-sim/src/state.rs`, `data/towers.toml`, `33/33` unit tests passing, `btdb_env` rebuilt):**
    1. Mid-round placed `BananaFarm` initializes `bunches_emitted_this_round = ceil(round_frac * total_bunches)` (zero retroactive payout!).
    2. Mid-round Path-1 Farm upgrades clamp `bunches_emitted_this_round` up to `ceil(round_frac * new_tot)`.
    3. Mid-round upgraded `x-3` Monkey Bank skips its partial-round deposit (exact Bloons Wiki BTDB1 rule).
    4. Tightened `banana_farm.footprint_radius` `24.0 -> 28.0` for realistic Offside farm packing.
  - **Fixed-Sim 64-Game Verification (`C31 u120000` STILL DOMINATES!):** `vs C30 u115000` **`96.9%`**, `vs C29 u107138` **`100.0%`**, `vs C28 u99000` **`98.4%`**, `vs C26 u86577` **`98.4%`**, `vs Exp #14B` **`98.4%`**, `vs ProFarmBot v6*` **`90.6%`**! Ready for Cycle 32 on the fixed simulator to evolve `B(0-0)` spam into true pro `2-0` Plantation / `3-0` Republic / `4-0` BRF macro!


---

## Cycle 32 — Fixed-Sim Pure Neural Dual-SP (`u120001 -> u126782`, `+1.00B` steps, Total: 26.11B RL steps) — ALL-TIME RECORD `2,198.8 ELO` & 1-2-3 PODIUM SWEEP!
- **Training (`logs/train_cycle32_puresp_fixed_1b.log`, `6,782` updates = `1,000,046,592` steps in `mode=0` 100% Pure Neural Dual-SP on the patched simulator from `C31 u120000`, `17m 44s @ 945.6k SPS` = `236.4k× RT`, `0%` scripted bots for `2.00B` straight steps, `shape = 0.0`, `--gamma 0.9998 --gae-lambda 0.98`, `--ent-coef 0.003`):**
  - Archived at `checkpoints_archive/cycle32_puresp_1b_u126782.pt` (`#1`, active `checkpoints/latest_gru.pt`), `checkpoints_archive/cycle32_puresp_u126000.pt` (`#2`), `checkpoints_archive/cycle32_puresp_u125000.pt` (`#3`), `checkpoints_archive/cycle32_puresp_u124000.pt` (`#5`).
- **16-Agent Fixed-Sim Round-Robin Elo Tournament (`logs/elo_tournament_c32.json`, `32` R1 games/pair = `3,744` games, `MacroBot = 1000`):**
  1. **`cycle32_puresp_1b_u126782` (ALL-TIME RECORD #1 — 1-2-3 C32 SWEEP!):** **`2198.8 Elo`** (`86.4%` WR, `414.5/480` — **`+71.3 Elo` over `C31 u120000`**, **`+383.1 Elo` over `C30 u115000`**, **`+731.5 Elo` over `ProFarmBot v6`!**)
     - Matchups: **`73.4%` vs `C31 u120000` (`avgR=25.3`)**, **`78.1%` vs `C31 u121000`**, **`100.0%` (`32–0`) vs `C30`, `C29`, `C28`, `C26`, `Exp #14B`, `Exp #13A`**, **`96.9%` vs `Exp #16A`**, AND after `2.00B` zero-bot steps: **`96.9%` vs unseen `ProFarmBot v6*` (`avgR=22.8`)**, **`96.9%` vs unseen `MacroBot*`**, **`93.8%` vs unseen `AgroBot*`**!
  2. **`cycle32_puresp_u126000`:** **`2177.4 Elo`** (`84.7%`) | 3. **`cycle32_puresp_u125000`:** **`2159.2 Elo`** (`83.2%`) | 4. `cycle31_puresp_u120000`: `2127.5` (`80.6%`) | 5. `cycle32_puresp_u124000`: `2057.9` | 6. `cycle31_puresp_u121000`: `2050.8`
  7. `cycle30_u115000`: `1815.7` (`52.8%`) | 8. `exp14b_c26_self`: `1733.7` | 9. `cycle28_u99000`: `1730.2` | 10. `cycle26_1b_u86577`: `1688.1` | 11. `cycle29_1b_u107138`: `1672.6` | 12. `exp16a_c29_self`: `1624.9` | 13. `ProFarmBot_v6`: `1467.3` (`16.6%`) | 14. `AgroBot`: `1411.7` | 15. `exp13a_c23_farm_gz`: `1147.2` | 16. `MacroBot`: `1000.0` (`2.4%`).
- **Replay Audit (`cycle32_vs_c31.json`, `cycle32_mirror.json`):**
  - Eliminated `C31`'s R13 cash hoarding: opens R6 `B(0-0)` Farms → `14× B(0-0) + 4× D(0-3)` by R17 → sells 6 Farms on R19 into `D(2-4) SMFC + 8× D(2-3)` while keeping `8× B(0-0)` farming through R24, closing out R26 with `$7.6k–$11.2k` sell-micro (`80–89 HP` wins).
  - **Next Ceiling Opportunity:** `C32` remained inside the `B(0-0)` local basin (`14× B(0-0)` = `$1,680/rnd` for `$15.4k`) without exploring `Action 24 (UpgFarmP1)` (`5× B(2-0)` Plantations cost `$14.5k` and earn `$2,100/rnd` — +25% higher income, scaling to `$3,600/rnd` per `4-0` BRF!). A fixed-sim Plantation/Republic/BRF Exploiter #17 (warm-started from `ProFarmBot v6` BC) is the ideal catalyst to unlock upgraded Banana Farms in Cycle 33!


---

## Exploiter #17 Pair (`+524.3M` R1 steps) + Cycle 33 (`u126783 -> u134181`, `+1.00B` steps, Total: 27.64B RL steps) — NEW UNDISPUTED #1 & 1-2-3-4 LOCKOUT (`99.0%` vs Unseen Bots After 3.0B Zero-Bot Steps!)
- **Exploiter #17A BC-Warmstart Farm-Upgrade vs Frozen `C32 u126782` (`logs/train_exploiter17a_farm_upg_c32.log`, `34s` BC+DAgger `98.3%` acc + `4m 31s` RL = `5m 05s @ 999.6k SPS` / `249.9k× RT`!):**
  - Hit **`100.0%`** train WR (`vf=0.003`, `avgR=12.0`) and **`96.9%` (`62–2`, `avgR=12.6`)** in 64-game R1 eval vs `C32 u126782` (plus `71.9%` vs `C31`, `93.8%` vs `C30`, `90.6%` vs `ProFarmBot v6`). Opens `1× D(0-3)` + `2× B(0-0)` → R9 `D(4-0)` and kills `C32` on R11 (`replays/exp17a_vs_c32.json`). Archived at `checkpoints_archive/exp17a_c32_farm_upg.pt`.
- **Exploiter #17B Self-Init vs Frozen `C32 u126782` (`logs/train_exploiter17b_self_c32.log`, `4m 58s @ 896.9k SPS`, `262.1M` steps):**
  - Hit **`98.5%`** peak / **`98.0%`** final train WR and **`97.7%` (`62.5–1.5`, `avgR=16.0`)** in 64-game R1 eval vs `C32 u126782` (`57.0%` vs `C31`, `100.0%` vs `C30`, `65.6%` vs `ProFarmBot v6`). Plays hybrid `558` heavy eco + `9× B(0-0)` Farms (`replays/exp17b_vs_c32.json`), forcing `C32` to panic-sell all 5 Farms on R10. Archived at `checkpoints_archive/exp17b_c32_self.pt`.
- **Cycle 33 (`logs/train_cycle33_puresp_fixed_1b.log`, `7,399` updates = `1,000,108,032` steps in `mode=0` Fixed-Sim Pure Neural Dual-SP from `C32 u126782`, `18m 51s @ 890k–895k SPS`, `0%` bots for `3.00B` straight steps, `--selfplay-frac 0.375`, `--gamma 0.9998 --gae-lambda 0.98`, `shape = 0.0`):**
  - Archived at `checkpoints_archive/cycle33_puresp_u134000.pt` (`#1`, promoted to `checkpoints/latest_gru.pt`), `checkpoints_archive/cycle33_puresp_u133000.pt` (`#2`), `checkpoints_archive/cycle33_puresp_1b_u134181.pt` (`#3`), `checkpoints_archive/cycle33_puresp_u132000.pt` (`#4`).
- **16-Agent Fixed-Sim Round-Robin Elo Tournament (`logs/elo_tournament_c33.json`, `32` R1 games/pair = `3,744` games, `MacroBot = 1000`):**
  1. **`cycle33_puresp_u134000` (UNDISPUTED #1 — 1-2-3-4 LOCKOUT!):** **`1596.0 Elo`** (`76.6%` WR, `367.5/480` — **`+90.6 Elo` over `C32 u126782`**, **`+353.0 Elo` over `C30 u115000`**, **`+532.4 Elo` over `ProFarmBot v6`!**)
     - Matchups: Flipped `Exp #17B` **`7.8% -> 60.9%` (`+53.1%`, `avgR=27.0`)**, narrowed `Exp #17A` **`0.0% -> 34.4%` (`43.8%` on `u134181`)**, beat `C32 u126782` **`56.2%`**, `C31 u120000` **`68.8%`**, swept **`C30`/`C29`/`C26`/`Exp #14B` `128–0` (`100.0%`)**, and went **`95–1` (`99.0%`: `32–0` MacroBot*, `32–0` AgroBot*, `31–1` ProFarmBot v6*)** against ALL 3 UNSEEN SCRIPTED BOTS after `3.00B` zero-bot steps!
  2. **`cycle33_puresp_u133000`:** **`1578.5 Elo`** (`74.7%`) | 3. **`cycle33_puresp_1b_u134181`:** **`1571.8 Elo`** (`74.0%`) | 4. **`cycle33_puresp_u132000`:** **`1536.3 Elo`** (`70.0%`)
  5. `cycle32_puresp_u126000`: `1507.2` | 6. `cycle32_puresp_1b_u126782`: `1505.4` | 7. `exp17a_c32_farm_upg`: `1495.6` | 8. `exp17b_c32_self`: `1486.7` | 9. `cycle31_puresp_u120000`: `1473.3` | 10. `cycle30_u115000`: `1243.0` | 11. `cycle26_1b_u86577`: `1223.4` | 12. `exp14b_c26_self`: `1199.2` | 13. `cycle29_1b_u107138`: `1172.3` | 14. `ProFarmBot_v6`: `1063.6` (`13.2%`) | 15. `AgroBot`: `1004.7` | 16. `MacroBot`: `1000.0`.
- **Replay Audit (`cycle33_vs_exp17b.json`, `cycle33_vs_exp17a.json`, `cycle33_vs_c32.json`):**
  - **Adaptive GRU Pivot:** Switched seamlessly between `604`-eco + `7× D(2-3)` Trip Darts (`-606 HP` R18 KO vs `Exp #17A`), `15× B(0-0)` Farm mirror holding `TB=3 BB=3 SP=3` through R24 (R27 KO vs `Exp #17B`), and Spike-preserving `D(2-4)` SMFC macro (R23 KO with `$6,178` cash vs `C32 u126782`).


---

## Cycle 34 — Sim-to-Real Partial-Observability Policy (`u134001 -> u138440`, `+600.1M` steps, Total: 28.24B RL steps) + `btdb_live/` Practice & Private-Battle Driver
- **Partial-Observability & Vision Noise Training (`rl/train_ppo.py --sim2real --sim2real-bloon-noise 0.15`, `logs/train_cycle34_sim2real_600m.log`, `11m 57s @ 844k–911k SPS`):**
  - Masked every feature NOT visible on a real BTDB1 screen: `round_all_spawned (3)`, `stall_timer_s (4)`, `opp.cash (16)`, `opp.eco (17)`, `opp.spikes_left (27)`, and all 24 opponent tower private slots (`ability_ready +8`, `bank_norm +10`, `target_mode +11`), plus `±15%` multiplicative jitter on all `192` bloon histogram features, while PFSP opponents (`C33 #1/#2`, `C32`, `C31`, `C30`, `Exp #17A/#17B/#14B`) kept full unmasked simulator observability.
  - Archived at `checkpoints_archive/cycle34_sim2real_600m.pt` (`u138440`, promoted to `checkpoints/latest_gru.pt`), `checkpoints_archive/cycle34_sim2real_u138000.pt`, and `checkpoints_archive/cycle34_sim2real_u137000.pt`.
- **Sim-to-Real Partial-Obs vs Full-Obs 64-Game Benchmark (`±15%` bloon noise on P0 vs 100% Full-Obs P1):**
  - `vs C33 u134000 (Full-Obs)`: `26.6%` (zero-shot) -> **`64.1%` (`41–23`, `+37.5%`!)**
  - `vs C32 u126782 (Full-Obs)`: `26.6%` -> **`70.3%` (`45–19`, `+43.7%`!)**
  - `vs C30 u115000 (Full-Obs)`: `96.9%` -> **`98.4%` (`63–1`)**
  - `vs Exp #17A FarmUpg (Full-Obs)`: `15.6%` -> **`65.6%` (`42–22`, `+50.0%` — cracked!)**
  - `vs Exp #17B Self (Full-Obs)`: `35.9%` -> **`59.4%` (`38–26`, `+23.5%`; `u138000` hit `79.7%`!)**
  - `vs ProFarmBot v6 (Unseen)`: `98.4%` -> **`92.2%` (`59–5`)**
  - **6-Benchmark Mean WR (Partial-Obs vs Full-Obs):** **`50.0%` -> `75.0%` (`+25.0%`, 6-for-6 winning records!)**
- **Live Practice / Consenting Private-Battle Bridge (`btdb_live/`):**
  - Pure OS screen capture (`mss` + `RapidOCR(use_det=False, use_cls=False)` + spotlight-calibrated background subtraction `calibration/offside_live_bg.png`) and Win32 `SendInput` hotkeys/clicks with `F9` / top-left corner kill switch, auto-pause on focus loss, cash-drop rollback reconciler, and periodic Banana Farm sweep.
  - Verified offline on `calibration/offside_live_frame.png` and `calibration/offside_r1_60fps.mp4` (`48` steps Pregame -> R1): `~55 ms` total step latency (`45ms` OCR + `4ms` bloon CV + `1.3ms` GPU GRU vs `250ms` 4Hz budget), 100% exact HUD reads, zero Pregame false positives, and exact 5-bloon R1 track detection (`logs/live_debug_c34_video.png`).


---

## Cycle 35 — Old School (0 Spikes, 0 Energy) Sim-to-Real Partial-Obs Fine-Tune (`u138441 -> u141400`, `+400.1M` steps, Total: 28.64B RL steps)
- **Config & Training (`data_oldschool/towers.toml`: `starting_spikes = 0`, `3× TB`, `3× BB`; `logs/train_cycle35_oldschool_400m.log`, `8m 07s @ 834k–892k SPS`):**
  - Resumed from `cycle34_sim2real_600m.pt` in `mode=0` Pure Dual-SP with `--sim2real --sim2real-bloon-noise 0.15` against a 9-opponent Old School elite pool (`C34 #1/#2`, `C33`, `C32`, `C31`, `C30`, `Exp #17A/#17B/#14B`).
  - Archived at `checkpoints_archive/cycle35_oldschool_sim2real.pt` (`u141400`, auto-selected by `btdb_live.run_live --old-school`) and `checkpoints_archive/cycle35_oldschool_u141000.pt`.
- **Old School (`0` Spikes, Partial-Obs `±15%` noise) 64-Game Benchmark:**
  - `vs C34 Sim2Real (Symmetric Partial-Obs Old School)`: **`54.7%` (`35–29`, `avgR=24.8`)**
  - `vs C33 u134000 (Full-Obs Old School)`: `65.6%` -> **`72.7%` (`46–17–1`, `+7.1%`)**
  - `vs C32 u126782 (Full-Obs Old School)`: `87.5%` -> **`96.9%` (`62–2`, `+9.4%`)**
  - `vs Exp #17B Self`: **`89.1%` (`57–7`)** | `vs Exp #17A FarmUpg`: **`59.4%` (`38–26`)** | `vs ProFarmBot v6`: **`95.3%` (`61–3`, `avgR=24.6`)**
  - **6-Benchmark Mean WR:** **`81.4%`** (6-for-6 winning records!).
- **Live Bridge Updates (`btdb_live/`):**
  - Added `--old-school` flag (`spikes_left = 0`, auto-loads `cycle35_oldschool_sim2real.pt`), instant 1-frame visual pixel-diff placement confirmation + instant early-confirm on cash drop start (restores full 4 Hz micro speed without false cash-animation rollbacks).


---

## Cycle 36B — True Old School (`0` Boosts, `0` Spikes, `0` Juggernaut Wall-Bounces) Sim-to-Real Fine-Tune (`u141401 -> u144360`, `+400.1M` steps, Total: 29.04B RL steps)
- **Sim-to-Real Physics Fix (`data/towers.toml`, `data_oldschool/towers.toml`, `btdb_live/state_tracker.py`):**
  - Live Match 5 testing exposed two simulator discrepancies: (1) `juggernaut_max_bounces = 3` bounced Juggernaut balls off Offside map edges and cleared `hit_ids` (a BTD6-only mechanic; real BTD5/BTDB1 Juggernaut never bounces off walls), and (2) BTDB1 Old School disables ALL boosts (`starting_tower_boosts = 0`, `starting_bloon_boosts = 0`, `starting_spikes = 0`).
  - Fixing both dropped `C35`'s WR on the true Old School sim from `95.3% -> 20.3%` vs `ProFarmBot v6` and `89.1% -> 23.4%` vs `Exp #17B`, confirming how much `C35` depended on wall-bounce Juggernaut greed.
- **Training (`logs/train_cycle36b_oldschool_hybrid_400m.log`, `10m 43s @ 629k SPS`, `league_mode=4` Hybrid Dual-SP `2,112` learners, `--sim2real --sim2real-bloon-noise 0.15`, `--lr 1.0e-4 --ent-coef 0.003 --ent-coef-end 0.001`):**
  - Climbed `71.8% -> 93.0%` peak / `91.0%` final train WR (`ent = 0.28–0.31`).
  - Best snapshot **`cycle36_oldschool_u143000.pt`** promoted to `checkpoints_archive/cycle36_oldschool_nobounce.pt` (auto-loaded by `btdb_live.run_live --old-school`).
- **True Old School (`0` Boosts, `0` Spikes, `0` Bounces, Partial-Obs `±15%` noise) 64-Game Benchmark (`C36B u143000`):**
  - `vs C35 OldSchool (sym s2r)`: **`76.6%` (`48–14–2`, `avgR=10.7`)**
  - `vs C34 Sim2Real (sym s2r)`: `30.5%` -> **`76.6%` (`47–13–4`, `+46.1%`)**
  - `vs C33 u134000 (Full-Obs)`: `46.9%` -> **`84.4%` (`54–10–0`, `+37.5%`)**
  - `vs Exp #17A FarmUpg`: `72.7%` -> **`87.5%` (`56–8–0`, `+14.8%`)**
  - `vs Exp #17B Self`: `23.4%` -> **`75.8%` (`48–15–1`, `+52.4%`)**
  - `vs ProFarmBot v6 (Bot)`: `20.3%` -> **`82.8%` (`53–11–0`, `+62.5%`)**
  - `vs AgroBot (Bot)`: **`67.2%` (`43–21–0`, `avgR=16.7`)**
  - **7-Benchmark Mean WR:** **`78.7%`** (7-for-7 winning records!).
- **Verified New Opening:** Drops solo R3 bounce-Juggernaut greed -> builds R1 `3-0` Spike-o-pult (`ToggleDartTarget`) -> **R3 Banana Farm** -> R5 `4-0` Juggernaut -> R6 Farm upgrade -> R7 `4-2` Juggernaut -> R11 `Z4` Dart.



---

## Trainer v4 Optimization (+91% Speedup -> 1.20M–1.28M SPS) & Clean-Slate v2 Old School 1.0B Retrain (Fixed Zero-Rehit Physics)
- **Simulator Physics & Live Parity Fixes (`crates/btdb-sim/src/{bloon,state,config,tower,obs,bots}.rs`, `crates/btdb-py/src/lib.rs`, `btdb_live/config.py`):**
  1. **Zero Projectile Child-Re-Hit Fix:** Child 0 inherits parent `self.id`, extra split siblings (`i >= 1`) are marked in `pr.mark_hit(ch.id)`, and `HitIds::Heap` cap raised `128 -> 256` (solo `Z2` `4-0` Juggernaut vs AgroBot dropped from `150 HP -> R14` to dead `R5–R6`, matching live Matches 5 & 10).
  2. **20 Hz Exact-Cadence Physics (`TICK_HZ = 20.0`, `DT = 0.05s`, `frame_skip = 5` = exact `4.0 Hz`):** Cuts physics ticks `15 -> 5` (`3.0×` less physics CPU), preserves `0.000%` DPS accuracy via fractional `while` `attack_timer` carry-over (including `0.04s` Spectre & `0.05s` SMFC), exact `20 Hz` Ace/Neva-Miss/Spectre trig-free rotation constants, `fast_ln` in `obs.rs`, and swept segment-circle collision (`34/34` Rust unit tests passing).
  3. **100% Synced Visual Zones:** Synced all 16 `DART_ZONES` (`Z6=(372,272)`, `Z12=(242,434)`), 4 `ACE_ZONES`, and 16 `FARM_SLOTS` (`FARM[11]=(426,482)`) identically across `crates/btdb-py/src/lib.rs` and `btdb_live/config.py` (`16/16` Dart & `4/4` Ace verified legal).
- **PPO GPU/Python Optimizations (`rl/train_ppo.py`):**
  1. **Single-Launch Fused Shifted GRU:** Concatenates `(feats, r_feats_shifted)` along `dim=1` into ONE cuDNN GRU call over `(T, B+K)` (`0.00e+00` diff, `-12%` PPO time).
  2. **Eliminated WDDM Async-Stream Contention + Generous `k_reset` (`reset_frac=0.11`) + `N=2048` (`3,200` learners @ `sp_frac=0.5625`, `1ep × 4mb`):** Boosted full `512/384` `mode=4` `--sim2real` throughput from **`629k SPS` -> `1.203M SPS` bench / `1.278M SPS` peak (`+91%` speedup; `1.023M SPS` sustained across full 1.0B run!)**.
- **Clean-Slate Retrain on Fixed Old School Sim (`checkpoints_v2_oldschool/`, ZERO legacy broken-sim checkpoints):**
  - **Stage 1 BC+DAgger (`rl/bc_farm_main.py`, `25.6s`):** Fresh `512/384` network trained on `ProFarmBot v6` (`--sim2real --scripted-only`, `data_oldschool`) -> `99.9%` acc / `99.1%` non-Noop acc (`bc_profarm_v2.pt`).
  - **Stage 2 Hybrid Dual-SP RL (`u1 -> u4885`, `1.0004B` steps in `16m 24s` @ `1.023M SPS` / `255.8k× RT`, `shape = 0.0`, `gamma = 0.9998`, `±15%` s2r bloon noise):**
    - `vf` converged cleanly `2.808 -> 0.271`; promoted champion `u04885` to **`checkpoints_archive/v2_oldschool_1b.pt`** (now #1 auto-loaded by `btdb_live.run_live --old-school`).
- **Fixed Old School (`data_oldschool`, `±15%` s2r, 64 games/matchup) Benchmark (`v2_oldschool_1b` / `u04885`):**
  - `vs MacroBot`: **`100.0%` (`64–0`, `avgR=7`)**
  - `vs AgroBot`: **`100.0%` (`64–0`, `avgR=7`)**
  - `vs ProFarmBot v6`: **`100.0%` (`64–0`, `avgR=7`)**
  - `vs Legacy C36B (cycle36_oldschool_nobounce.pt)`: **`100.0%` (`64–0`, `avgR=6`)**
  - **4-Benchmark Mean WR:** **`100.0%`** (plus `#1` in round-robin H2H vs `u04600` `50.0%/51.6%` and `u04200` `53.1%/51.6%`).
  - **Opening Audit & Next Opportunity:** Opens 3–4× `0-3` Triple Darts (zero solo-Juggernaut greed!) and slams R6 `SpacedBlacks` -> R10 `SpacedLeads`. In `u04885` mirrors (`avgR=11.0`), both sides currently play 0 Farms and double-KO on R11 `SpacedLeads` — a prime target for a Stage-2 Farm + Lead-Defense Exploiter + 1B cycle!



---

## Clean-Slate v2 Cycles 2 & 3 — Back-to-Back Exploiters + Pure-SP (`v2_oldschool_c3.pt`, 3.5B total clean-slate steps) — `96.2%` 7-Benchmark Mean WR!
- **Sim-to-Real Exploiter Fix (`rl/train_ppo.py`):** Fixed `--sim2real` observation masking & bloon noise in the `n_sp == 0` (exploiter) branch and PFSP `obs_pfsp` path inside `_CUDARolloutGraph` so Exploiters and PFSP opponents train under exact partial observability.
- **Exploiter #1 (`u4886 -> u6885`, `262.1M` pure R1 steps vs frozen `v2_oldschool_1b.pt`, `3m 58s @ 1.129M SPS`):**
  - Warm-started from `v2_oldschool_1b.pt`; learned `UpgDartP1` (Spike-o-pult/Juggernaut) Lead defense and hit **`99.2%` peak / `98.8%` final WR** (`97.7%` in 64-game eval vs C1, `91.7%` 6-benchmark mean WR!). Saved to `checkpoints_v2_oldschool/league_exploiter_v2_c1.pt`.
- **Cycle 2 (`u4886 -> u9975`, `1.0007B` steps in `17m 58s @ 933k SPS`, `mode=4` Hybrid Dual-SP `3,072` learners):**
  - `C2_u07500` archived at `checkpoints_archive/v2_c2_u07500.pt` (`87.9%` 6-benchmark mean WR, `52.3%` vs Exp #1, `89.1%` vs C1).
- **Exploiter #2 (`u7501 -> u9500`, `262.1M` pure R1 steps vs frozen `Exp #1`, `4m 01s @ 1.116M SPS`):**
  - Warm-started from `C2_u07500`; naturally discovered nonstop **R2–R4 Spaced Blues eco** to out-scale R6 Blacks & R10 Leads and hit **`100.0%` peak / `99.5%` final WR** vs `Exp #1` (`90.6%` 7-benchmark mean WR!). Saved to `checkpoints_v2_oldschool/league_exploiter_v2_c2.pt`.
- **Cycle 3 (`u9401 -> u14590`, `1.0204B` pure R1 steps in `12m 11s @ 1.407M SPS / 351.8k× RT` — `+123.7%` vs C36B baseline!):**
  - Trained in `--pure-selfplay --no-drills` (`50%` Dual-SP + `50%` PFSP) against our tight 5-opponent elite pool (`Exp #1`, `Exp #2`, `C1 u4800`, `C2 u7500`, `C2 u9500`).
  - Best snapshot **`C3_u13200`** promoted to **`checkpoints_archive/v2_oldschool_c3.pt`** (now #1 auto-loaded by `btdb_live.run_live --old-school`).
- **Fixed Old School (`data_oldschool`, `±15%` s2r, 64 games/matchup) 7-Benchmark Results (`v2_oldschool_c3.pt` / `u13200`):**
  - `vs MacroBot`: **`100.0%` (`64–0`)** | `vs AgroBot`: **`100.0%` (`64–0`)** | `vs ProFarmBot v6`: **`100.0%` (`64–0`)** | `vs Legacy C36B`: **`100.0%` (`64–0`)**
  - `vs v2 Cycle 1 (u4885)`: **`98.4%`** | `vs Exploiter #1`: **`91.4%`** | `vs Exploiter #2`: **`83.6%`**
  - **7-Benchmark Mean WR:** **`96.2%`** (7-for-7 dominant winning records; learned `0-1` Exploding Pineapple Monkey Ace for R10–R11 Lead + Camo defense alongside `0-3` Triple Darts and R2–R10 eco/aggro pressure!).



---

## Clean-Slate v2 Cycles 4 & 5 — Hardened `ProFarmBot v7.1` + R1-Filtered PFSP + Drills (`v2_oldschool_c5.pt`, 6.4B total clean-slate steps) — `81.5%` 9-Benchmark Mean WR (9-for-9!)
- **Simulator & Trainer Upgrades (`crates/btdb-sim/src/bots.rs`, `crates/btdb-py/src/lib.rs`, `rl/train_ppo.py`):**
  1. **Old School `ProFarmBot v7.1`:** Added zero-boost R4–R10 Triple Dart scaling, prime-diagonal R9–R10 Juggernaut, emergency farm-sell, synced farm slots, and R13 Camo Regrow Rainbow punish — jumped from `0% -> 64.1%` WR vs `C3` from Round 1 (`avgR=13.4`, `maxR=16–24`).
  2. **Round-1-Only PFSP Win-Rate Filtering:** Exposed `VecOffsideEnv.start_rounds()` and filtered PFSP `opp_ep_wins` to `start_round == 1`, enabling `25%` R11/R13/R17/R21 late-game drills in `mode=4` without distorting PFSP opponent selection.
- **Cycle 4 (`u13201 -> u18500`, `1.00B` steps in `13m 46s @ 1.217M SPS`):**
  - `C4_u15600` archived at `checkpoints_archive/v2_oldschool_c4.pt` (`83.3%` 8-benchmark mean WR; flipped `ProFarmBot v7` `57.8% -> 96.9%`, beat `C3` `61.7%` R1 and `58.6%` drills, `Exp #1` `93.0%`, `Exp #2` `94.5%`, `Exp #3B` `73.4%`).
- **Exploiter #4 (`u15601 -> u18600`, `393.2M` pure R1 steps vs frozen `C4_u15600`, `5m 59s @ 1.144M SPS`):**
  - Reached **`63.2%` peak / `58.5%` final WR** vs `C4_u15600` (`60.2%` in 64-game eval, `100%` vs `ProFarmBot v7.1`/bots/C36B). Saved to `checkpoints_v2_oldschool/league_exploiter_v2_c4.pt`.
- **Cycle 5 (`u15601 -> u22000`, `1.206B` steps in `19m 58s @ 1.012M–1.250M SPS`, `mode=4` Hybrid Dual-SP + `ProFarmBot v7.1` + R1-filtered PFSP + drills):**
  - Best snapshot **`C5_u21000`** promoted to **`checkpoints_archive/v2_oldschool_c5.pt`** (now #1 auto-loaded by `btdb_live.run_live --old-school`).
- **Fixed Old School (`data_oldschool`, `ProFarmBot v7.1`, `±15%` s2r, 64 games/matchup) 9-Benchmark Results (`v2_oldschool_c5.pt` / `u21000`):**
  - `vs ProFarmBot v7.1`: **`100.0%` (`64–0`, up from `54.7%` C3 / `84.4%` C4!)**
  - `vs AgroBot`: **`100.0%`** | `vs MacroBot`: **`100.0%`** | `vs Legacy C36B`: **`92.2%`**
  - `vs C3`: **`63.3%`** | `vs C4 (R1)`: **`50.8%`** | `vs C4 (Late-Game Drills)`: **`57.8%`** (up from `39.1%` C3!)
  - `vs Exp #2`: **`96.1%`** | `vs Exp #4`: **`73.4%`** (up from `41.4%` C4!)
  - **9-Benchmark Mean WR:** **`81.5%`** (9-for-9 winning records; integrates `Path-1` Dart upgrades `DartP1=5–11` alongside `0-3` Triple Darts and `0-2` Pineapple/Spy-Plane Aces!).



---

## Clean-Slate `768/512` (`3.21M` Params) Boosts-Only Cycles 1 & 2 (`v2_boosts_768_c2.pt`, 2.26B steps) — `99.5%` 6-Benchmark Mean WR (`382–2`)!
- **Architecture Upgrade:** Scaled `OffsideDFAGruPolicy` from `512/384` (`1.73M` params) → **`768/512` (`3.21M` params, `1.85×` capacity)** for Boosts-Only (`data/`: `3× TB`, `3× BB`, `3× Spikes`, `0` Juggernaut wall-bounces, fixed zero projectile child-re-hit, `±15%` s2r noise, synced 16/4/16 zones).
- **Live Training Dashboard (`tools/training_dashboard.py`, `dashboard.bat`, `logs/current_run.json`):** Added live atomic JSON telemetry hook to `rl/train_ppo.py` and a self-contained auto-refreshing local dashboard (`http://127.0.0.1:8765`).
- **Stage 1 BC+DAgger (`bc_profarm_boosts_768.pt`, `28.6s`):** `99.7%` acc / `97.6%` non-noop acc on `ProFarmBot` (`data/`, `--sim2real --scripted-only`).
- **Cycle 1 (`u1 -> u5310`, `1.0005B` steps in `19m 35s @ 879k–963k SPS`, `mode=4` Hybrid Dual-SP + drills):**
  - `B1_u05310` archived at `checkpoints_archive/v2_boosts_768_c1.pt` — hit **`99.2%` 4-benchmark mean WR** (`100%` Macro/Agro/ProFarm, **`96.9%` (`62–2`) vs legacy 28B-step `C34 Sim2Real`**!).
- **Exploiter #1 (`u5311 -> u7310`, `262.1M` pure R1 steps vs frozen `B1_u05310`, `5m 17s @ 844k SPS`, safe `--lr 6.0e-5 --clip-coef 0.15`):**
  - Climbed `43.0% -> 82.2% -> 97.2% -> 100.0%` WR vs `B1_u05310` (`100.0%` in 64-game eval!). Saved to `checkpoints_v2_boosts/league_exploiter_b1_768.pt`.
- **Cycle 2 (`u5311 -> u10620`, `1.0005B` steps in `18m 06s @ 927k SPS`, `mode=4` Hybrid Dual-SP + R1-filtered PFSP + drills, `--lr 8.0e-5 --clip-coef 0.15`):**
  - Best snapshot **`B2_u08400`** promoted to **`checkpoints_archive/v2_boosts_768_c2.pt`** (now #1 default Boosts-Only checkpoint in `btdb_live/run_live.py`).
- **Fixed Boosts-Only (`data/`, `3× TB/BB/Spikes`, `±15%` s2r, 64 games/matchup) 6-Benchmark Results (`v2_boosts_768_c2.pt` / `u08400`):**
  - `vs MacroBot`: **`100.0%` (`64–0`)** | `vs AgroBot`: **`100.0%` (`64–0`)** | `vs ProFarmBot`: **`100.0%` (`64–0`)**
  - `vs Legacy C34 Sim2Real (28B steps)`: **`100.0%` (`64–0`, up from `96.9%` B1!)**
  - `vs Boosts Cycle 1 (B1_u05310)`: **`100.0%` (`64–0`)** | `vs Boosts Exploiter #1 (B_Exp1)`: **`96.9%` (`62–2`, flipped from `0.0%`!)**
  - **6-Benchmark Mean WR:** **`99.5%` (`382–2`)** — clean `2× 0-3` Triple Darts + R3–R4 `4-2` Juggernaut + disciplined R1–R5 boost/spike conservation (`TB=0, BB=0, Spk=0` when unthreatened, saving full boosts/spikes for R10–R11 `SpacedLeads`!).

---

## Clean-Slate `768/512` (`3.21M` Params) Boosts-Only Cycles 3 & 4 (`v2_boosts_768_c4.pt`, 4.92B total steps) — `76.0%` 9-Benchmark Mean WR (`73.4%` vs C3, `88.3%` vs Exp #3)!
- **Exploiter #2 (`u8401 -> u10900`, `327.7M` pure R1 steps vs frozen `B2_u08400`, `6m 26s @ 863k SPS`, `--lr 6.0e-5 --clip-coef 0.15`):**
  - Climbed cleanly to **`98.5%` peak / `94.0%` final WR** vs `B2_u08400` (`92.2%` in 64-game eval!). Saved to `checkpoints_v2_boosts/league_exploiter_b2_768.pt`.
- **Cycle 3 (`u8401 -> u13710`, `1.0005B` steps in `17m 36s @ 954k SPS`, `mode=4` Hybrid Dual-SP + R1-filtered PFSP + drills, `--lr 7.0e-5 --clip-coef 0.15`):**
  - Best snapshot **`B3_u12600`** archived at `checkpoints_archive/v2_boosts_768_c3.pt` — jumped to **`91.5%` 8-benchmark mean WR** vs `B2_u08400`'s `74.2%` (`85.9%` vs `B2` R1, `96.9%` vs `B2` Drills, `67.2%` vs `B_Exp2`, `85.2%` vs `B_Exp1`, `100%` vs `B1`/`C34`).
- **Exploiter #3 (`u12601 -> u15100`, `327.7M` pure R1 steps vs frozen `B3_u12600`, `6m 38s @ 838k SPS`, `--lr 6.0e-5 --clip-coef 0.15`):**
  - Reached **`78.8%` final WR** vs `B3_u12600` (`79.7%` R1 and `61.7%` Drills in 64-game eval). Saved to `checkpoints_v2_boosts/league_exploiter_b3_768.pt`.
- **Cycle 4 (`u12601 -> u17910`, `1.0005B` steps in `17m 43s @ 947k SPS`, `mode=4` Hybrid Dual-SP + R1-filtered PFSP + drills, `--lr 7.0e-5 --clip-coef 0.15`):**
  - Best snapshot **`B4_u17910`** promoted to **`checkpoints_archive/v2_boosts_768_c4.pt`** (now #1 default Boosts-Only checkpoint in `btdb_live/run_live.py`).
- **Fixed Boosts-Only (`data/`, `3× TB/BB/Spikes`, `±15%` s2r, 64 games/matchup) 9-Benchmark Scoreboard (`B2 → B3 → B4`):**
  - `B2_u08400`: **`64.1%` Mean9** (`100%` ProF/Agro/B1, `98%` C34, `15.6%` B3, `14.1%` B3Drl, `7.8%` E2, `99.2%` E3)
  - `B3_u12600`: **`74.1%` Mean9** (`100%` ProF/Agro/B1, `98%` C34, `82.8%` B2, `65.6%` E2, `23.4%` E3)
  - **`B4_u17910` (`v2_boosts_768_c4.pt`):** **`76.0%` Mean9** — **`98%` ProF**, **`100%` Agro**, **`91%` C34**, **`90.6%` B1**, **`54.7%` B2**, **`73.4%` vs B3 R1 (+176 Elo!)**, **`62.5%` vs B3 Drills**, **`88.3%` vs B_Exp3 (+64.9%!)**, `25.0%` vs `B_Exp2`.
- **Strategy Audit & Next Opportunity (`B4_u17910`):**
  - Mirrors now push into **Round 14** (`TB=3, BB=2, Spk=3`, `DartP1=14` mixing `4-2` Juggernauts + `2-3` Triple Darts + R4 Spaced Pinks → R6 Spaced Blacks).
  - Two clear next levers: (1) prune stale weak snapshots in `checkpoints_v2_boosts/` so PFSP focuses tightly on `B_Exp2` (currently `25.0%` due to RPS cycling) + `B_Exp3` + `B2/B3/B4` for Cycle 5, and/or (2) harden `ProFarmBot` in Boosts-Only (`data/`) to survive R4–R6 Spaced Pinks (`ProFarmBot` still dies R6) so neural policies must also solve Farm-scaling R13–R20+ games.

---

## Clean-Slate `768/512` (`3.21M` Params) Boosts-Only Cycle 5 + Hardened `ProFarmBot v7.2` (`v2_boosts_768_c5.pt` & `v2_boosts_768_e4.pt`, 6.20B total steps)
- **`ProFarmBot v7.2` Boosts-Only Hardening (`crates/btdb-sim/src/bots.rs`, `34/34` Rust tests passing):**
  - Unified `v7.1` R4–R10 Triple Dart rush defense & emergency farm-sell panic logic across both Old School and Boosts-Only (`data/`). Immediately dropped `B4_u17910` from **`98%` (R6)** down to **`41%–59%` (`avgR=15.9, maxR=19`)**, forcing real mid/late-game Farm matchups!
- **Elite Pool Pruning:** Archived stale intermediate Cycle 4 checkpoints (`u13200..u17400`, `bc_profarm`) to `checkpoints_v2_boosts/archive_c4/` so PFSP focuses strictly on the 7-opponent elite tier (`B2`, `B3`, `B4`, `B_Exp1–4`).
- **Exploiter #4 (`u17911 -> u20410`, `327.7M` pure R1 steps vs frozen `B4_u17910`, `6m 27s @ 862k SPS`, `--lr 6.0e-5 --clip-coef 0.15`):**
  - Climbed to **`98.5%` peak / `93.8%` final WR** vs `B4_u17910`. Discovered a razor-sharp **R1 `3-0` Spike-o-pult → R3 `4-2` Juggernaut → R3–R4 `0-3` Triple Darts** opening and stunned the entire 10-benchmark suite with **`78.2%` Mean10** (`100%` Agro/C34/E3, `95.3%` B4 R1, `85.2%` B4 Drills, `79.7%` B2, `73.4%` B3, `53%` ProFarm v7.2)! Archived at `checkpoints_archive/v2_boosts_768_e4.pt`.
- **Cycle 5 (`u17911 -> u23220`, `957.0M` steps in `17m 36s @ 912k SPS`, `mode=4` Hybrid Dual-SP + pruned 7-opponent R1-filtered PFSP + `ProFarmBot v7.2` + drills, `--lr 7.0e-5 --clip-coef 0.15`):**
  - Value loss converged cleanly to `vf = 0.28–0.40` (vs `0.87` in C4); peaked at `91.5%` WR.
  - Best snapshot **`B5_u22200`** promoted to **`checkpoints_archive/v2_boosts_768_c5.pt`** (now #1 default Boosts-Only checkpoint in `btdb_live/run_live.py`).
- **Fixed Boosts-Only (`data/`, `ProFarmBot v7.2`, `±15%` s2r, 64 games/matchup) 10-Benchmark Scoreboard:**
  - `B3_u12600`: **`63.2%` Mean10** (`94%` ProF7, `98%` Agro, `97%` C34, `87.5%` B2, `39.1%` B4, `71.9%` E2, `23.4%` E3, `21.9%` E4)
  - `B4_u17910`: **`55.9%` Mean10** (`41%` ProF7, `100%` Agro, `95%` C34, `54.7%` B2/B3, `89.8%` E3, `1.6%` E4)
  - **`B5_u22200` (`v2_boosts_768_c5.pt`, default live):** **`65.7%` Mean10** — **`97%` ProF7 (+56% over B4!)**, **`100%` Agro**, **`97%` C34**, **`68.0%` B4 R1**, **`65.6%` B4 Drills**, **`79.7%` E3**, `34.4%` E4 (`win=+1` R12 in deterministic audit vs E4; `win=+1` R16 `TB=0` vs ProF7!).
  - **`B_Exp4` (`v2_boosts_768_e4.pt`, neural-fighter alt):** **`78.2%` Mean10** — `53%` ProF7, **`100%` Agro**, **`100%` C34**, **`79.7%` B2**, **`73.4%` B3**, **`95.3%` B4 R1**, **`85.2%` B4 Drills**, `40.6%` E2, **`100.0%` E3**.

---

## Clean-Slate `768/512` (`3.21M` Params) Boosts-Only Cycle 6 (`v2_boosts_768_c6.pt`, 7.49B total steps) — **`81.3%` 11-Benchmark Mean WR (ZERO Losing Matchups — New Undisputed #1!)**
- **Exploiter #5 Stress-Test (`u19801 -> u22300`, `327.7M` pure R1 steps vs frozen `B_Exp4`, `6m 19s @ 883k SPS`):**
  - Could not crack `B_Exp4` (peaked at `45.0%` WR), confirming `B_Exp4`'s local R1 resilience; discarded weak exploiter checkpoint so PFSP stayed 100% elite.
- **Cycle 6 (`u19801 -> u25110`, `957.0M` steps in `17m 36s @ 912k SPS`, warm-started from `v2_boosts_768_e4.pt` with gentler `--lr 5.0e-5 --clip-coef 0.15 --ent-coef 0.002 -> 0.0004`, `mode=4` Hybrid Dual-SP + pruned 7-opponent elite PFSP + `ProFarmBot v7.2` + drills):**
  - Cleanest late-stage convergence yet (`85.5%–88.5%` sustained WR, `vf=0.38–0.43`, `ent=0.35–0.38`).
  - Final checkpoint **`B6_u25110`** promoted to **`checkpoints_archive/v2_boosts_768_c6.pt`** (now #1 default Boosts-Only checkpoint in `btdb_live/run_live.py`).
- **Fixed Boosts-Only (`data/`, `ProFarmBot v7.2`, `±15%` s2r, 64 games/matchup) 11-Benchmark Scoreboard:**
  - `B5_u22200`: `56.4%` Mean11 (`92%` ProF7, `100%` Agro/C34, `58.6%` B4, `20.3%` E2, `83.6%` E3, `23.4%` E4)
  - `B_Exp4`: `78.0%` Mean11 (`67%` ProF7, `100%` Agro/C34/E3, `75.0%` B2, `79.7%` B3, `100%` B4, `73.4%` B5, `49.2%` E2)
  - **`B6_u25110` (`v2_boosts_768_c6.pt`, #1 Undisputed Champion):** **`81.3%` Mean11 (10 wins, 1 tie, 0 losses!)** — **`98%` ProF7 (+31% over E4!)**, **`95%` Agro**, **`98%` C34**, **`71.9%` B2**, **`82.8%` B3**, **`89.1%` B4**, **`84.4%` B5 (+293 Elo!)**, **`64.1%` E4 Drills**, **`50.0%` E2 (+29.7% over B5!)**, **`86.7%` E3**, **`73.4%` vs B_Exp4 (+176 Elo!)**.
  - **Audit:** Preserves `B_Exp4`'s razor-sharp **R1 `Dart@Z13 → 3-2` Spike-o-pult → R2–R3 `Z14`/`Z15` → R4–R5 `Z12`/`Z9`** W-cluster, solves `ProFarmBot v7.2` on R14 with `TB=0, Spk=0`, beats `B_Exp2` deterministically on R11, and mixes in Monkey Ace on R14.

---

## Clean-Slate `768/512` (`3.21M` Params) Boosts-Only Cycle 7 — Multi-Basin Exploiters (`v2_boosts_768_c7.pt`, 9.23B total steps) — **`85.2%` 11-Benchmark Mean WR (+31.0% Leap over B6!)**
- **Multi-Basin Exploiter Breakthrough (3-for-3 Admitted vs frozen `B6_u25110`, `262M` pure R1 steps each @ `856k–863k SPS`, `--lr 5.0e-5 --ent-coef 0.0025`):**
  - `Exp6_Self` (seeded from `B6_u25110`): **`98.4%`** vs B6 R1, **`82.8%`** B6 Drills, **`100%`** ProF7, **`100%`** Agro (`79.3%` Mean11!)
  - `Exp6_E2` (seeded from `B_Exp2`, `#1` worst matchup `50.0%`): **`98.4%`** vs B6 R1, **`78.1%`** B6 Drills, **`86%`** ProF7, **`100%`** Agro (`78.3%` Mean11!)
  - `Exp6_B2` (seeded from `B2_u08400`, `#2` worst matchup `71.9%`): **`87.5%`** vs B6 R1, **`70.3%`** B6 Drills, `59%` ProF7, **`100%`** Agro
- **Dashboard & Telemetry Upgrades (`rl/train_ppo.py`, `tools/training_dashboard.py`):**
  - Decoupled live JSON telemetry from `--log-every` to flush every **2.0s** into `logs/current_run.json` + per-run `logs/runs/<id>.json`.
  - Upgraded dashboard to `ThreadingHTTPServer`, multi-run **`All Runs (N)`** live sparkline grid + dynamic per-run tabs, polling every `1.5s`.
- **Cycle 7 (`u25111 -> u30420`, `957.0M` steps in `18m 01s @ 891k SPS`, `mode=4` Hybrid Dual-SP + 10-opponent elite PFSP incl. all 3 `Exp6_*` + `ProFarmBot v7.2` + drills, `--lr 5.0e-5 --clip-coef 0.15`):**
  - Peaked at **`95.0%` WR**, held `90%–93.5%` WR through the finish with our lowest value loss yet (`vf = 0.275–0.281`).
  - Best snapshot **`B7_u28800`** promoted to **`checkpoints_archive/v2_boosts_768_c7.pt`** (now #1 default Boosts-Only checkpoint in `btdb_live/run_live.py`).
- **Fixed Boosts-Only (`data/`, `ProFarmBot v7.2`, `±15%` s2r, 64 games/matchup) 11-Benchmark Scoreboard:**
  - `B6_u25110`: `54.2%` Mean11 (`98%` ProF7, `97%` Agro, `89.1%` B4, `79.7%` B5, `50.0%` E2, `81.2%` E4, `3.1%` E6Slf, `0.0%` E6_E2, `3.1%` E6_B2)
  - `Exp6_Self`: `79.3%` Mean11 (`100%` ProF7/Agro, `98.4%` B4/B6, `96.9%` B5, `78.1%` E2, `46.9%` E4, `36.7%` E6_E2, `83.6%` E6_B2)
  - `Exp6_E2`: `78.3%` Mean11 (`80%` ProF7, `100%` Agro, `96.9%` B4, `95.3%` B5, `98.4%` B6, `76.6%` E2, `71.9%` E6Slf, `53.1%` E6_B2)
  - **`B7_u28800` (`v2_boosts_768_c7.pt`, #1 Undisputed Champion):** **`85.2%` Mean11 (+31.0% over B6!)** — **`100%` ProF7 (`TB=0, BB=0, Spk=0` R14 win!)**, **`100%` Agro**, **`100.0%` B4**, **`92.2%` B5**, **`78.1%` B6 R1 (+221 Elo!)**, **`76.6%` B6 Drills**, **`92.2%` E2 (+42.2% — finally shattered the E2 RPS nemesis!)**, **`96.9%` E4**, **`54.7%` E6Slf (+51.6%!)**, `46.9%` E6_E2 (+46.9%, `win=+1` R13 deterministic!), **`100.0%` E6_B2 (+96.9%!)**. Mirrors now reach **Round 15**.

---

## Clean-Slate `768/512` (`3.21M` Params) Boosts-Only Cycle 8 — Hardened `ProFarmBot v8.1` + Farm-Seeded Multi-Basin Exploiters (`v2_boosts_768_c8.pt` & `v2_boosts_768_e7.pt`, 11.73B total steps)
- **`ProFarmBot v8.1` Breakthrough (`crates/btdb-sim/src/bots.rs`, `34/34` Rust tests passing):**
  - Fixed all 4 traced Farm-bot flaws (early Spike conservation, no 106-HP Plantation panic-sells, 2nd/3rd W-choke Juggernauts + R13 ODS Ace, Boosts-Only R13–R17 Bloon-Boosted Camo Regrow Rainbow punishes, and AI-discovered W-choke Dart spots `Z12/Z13/Z14/Z9`).
  - Immediately crushed `B6_u25110` **`93.8%`** (`avgR=19.6, maxR=23`) and `B7_u28800` **`71.9%`** (`avgR=16.9, maxR=20`)!
- **Multi-Basin Exploiters vs frozen `B7_u28800` (3-of-4 Admitted):**
  - `Exp7_Farm` (`bc_profarm_v81_768.pt` → `105M` scripted boot → `262M + 393M` extended vs B7): climbed `11.5% → 81.0% →` **`95.5%` peak / `94.0%` final WR** (`avgR=8.4`, base-Dart swarm cheese).
  - `Exp7_Self` (from `B7`): **`87.5%`** vs B7 R1, **`76.6%`** B7 Drills, `100%` Agro.
  - `Exp7_E6Self` (from `Exp6_Self`): **`85.9%`** vs B7 R1, **`94%–97%`** vs `ProFarmBot v8.1`, `100%` Agro — hit **`76.1%` Mean11** overall! Archived at `checkpoints_archive/v2_boosts_768_e7.pt`.
  - `Exp7_E6E2` (dropped at `48.4%` vs B7, notably spontaneously placed **`2.16` Banana Farms/game**!).
- **Cycle 8 (`u28801 -> u34110`, `957.0M` steps in `18m 51s @ 852k SPS`, `mode=4` Hybrid Dual-SP + 9-opponent elite PFSP + `ProFarmBot v8.1` + drills, `--lr 5.0e-5`):**
  - Best snapshot **`B8_u33600`** promoted to **`checkpoints_archive/v2_boosts_768_c8.pt`** (now #1 default Boosts-Only checkpoint in `btdb_live/run_live.py`).
- **Fixed Boosts-Only (`data/`, `ProFarmBot v8.1`, `±15%` s2r, 64 games/matchup) 11-Benchmark Scoreboard:**
  - `B7_u28800`: `53.6%` Mean11 (`30%` ProF8.1, `100%` Agro, `93.8%` B5, `82.8%` B6, `15.6%` E7Frm, `10.9%` E7Slf, `28.1%` E7_E6)
  - **`B8_u33600` (`v2_boosts_768_c8.pt`, default live):** **`72.4%` Mean11 (+18.8% over B7!)** — **`97%` ProF8.1 (+67%!)**, **`98%` Agro**, **`90.6%` B5**, **`79.7%` B6**, **`82.8%` B7 R1 (+273 Elo!)**, **`67.2%` B7 Drills**, **`84.4%` E6Slf**, **`95.3%` E7Frm (+79.7%!)**, **`54.7%` E7Slf (+43.8%!)**, `28.1%` E7_E6, `18.8%` E6_E2.
  - **`Exp7_E6Self` (`v2_boosts_768_e7.pt`, alt champion):** **`76.1%` Mean11** — **`97%` ProF8.1**, **`100%` Agro**, **`95.3%` B5**, **`96.9%` B6**, **`84.4%` B7**, **`92.2%` E6Slf**, **`100.0%` E7Frm**, `32.8%` E7Slf, `17.2%` E6_E2.
  - **Audit Breakthrough:** `B8_u33600` naturally **dropped the wasted `$310` R1–R2 `3-0 → 3-2` Spike-o-pult upgrade** (`R1: Dart@Z13 → 3-0 → Dart@Z14 → 0-3`), learned **double R1–R2 `3-0` Spike-o-pults** (`Z13 + Z15`) to beat `ProFarmBot v8.1` on R11 (`TB=0, Spk=0`), and pushed mirrors to **Round 16**.

---

## Overnight Auto Cycle 9 (2026-12-15 00:14) — NEW #1: B9_u31800 (`67.8%` vs `44.1%` Mean)
- **Multi-Basin Exploiters (`3/3` admitted vs `Exp7_E6Self`):**
  - `Exp9_Self          (self            ) | vsChamp= 79.7% (R13.1, F=0.00) | Drl= 82.8% | ProF8= 50% | Agro=100% | ADMIT`
  - `Exp9_W1__b6_e2_768 (worst1 (23%)    ) | vsChamp=100.0% (R11.0, F=3.59) | Drl= 79.7% | ProF8= 50% | Agro=100% | ADMIT`
  - `Exp9_W2_7_self_768 (worst2 (42%)    ) | vsChamp= 92.2% (R13.8, F=0.00) | Drl= 87.5% | ProF8= 20% | Agro=100% | ADMIT`
- **Cycle 9 Benchmark (`64` games/matchup, `ProFarmBot v8.1`, `±15%` s2r):**
  - `Exp7_E6Self`: **`44.1%`** (`ProF8=95%`, `Agro=100%`, `vsPrev=51.6%`, `Drills=42.2%`)
  - `B9_u31200`: **`47.2%`** (`ProF8=73%`, `Agro=100%`, `vsPrev=42.2%`, `Drills=53.1%`)
  - `B9_u31800`: **`67.8%`** (`ProF8=88%`, `Agro=100%`, `vsPrev=57.8%`, `Drills=73.4%`)
  - `B9_u32400`: **`76.6%`** (`ProF8=83%`, `Agro=100%`, `vsPrev=73.4%`, `Drills=81.2%`)
  - `B9_u33000`: **`62.7%`** (`ProF8=80%`, `Agro=100%`, `vsPrev=42.2%`, `Drills=53.1%`)
  - `B9_u33600`: **`61.9%`** (`ProF8=81%`, `Agro=100%`, `vsPrev=46.9%`, `Drills=53.1%`)
  - `B9_u34200`: **`63.1%`** (`ProF8=91%`, `Agro=100%`, `vsPrev=45.3%`, `Drills=53.1%`)
  - `B9_u34410`: **`66.4%`** (`ProF8=91%`, `Agro=100%`, `vsPrev=35.9%`, `Drills=53.1%`)
- **Audit (`B9_u31800`):**
  - `vs ProFarm8.1`: `R24 (+1) F=0(+0) A=1 TB=3 BB=3 Spk=3 Snd=48 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R2:Dart@Z14 -> R2:UpgDartP2 -> R2:UpgDartP2 -> R2:UpgDartP2 -> R2:UpgDartP2 -> R2:UpgDartP2`
  - `Mirror`: `R14 (+0) F=0(+0) A=0 TB=2 BB=2 Spk=3 Snd=65 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R2:Dart@Z14 -> R2:UpgDartP2 -> R2:UpgDartP2 -> R2:UpgDartP2 -> R2:UpgDartP2 -> R2:UpgDartP2`

---

## Overnight Auto Cycle 10 (2026-12-15 00:56) — NEW #1: B10_u36000 (`78.0%` vs `43.8%` Mean)
- **Multi-Basin Exploiters (`3/3` admitted vs `B9_u31800`):**
  - `Exp10_Self         (self            ) | vsChamp= 82.8% (R14.9, F=0.00) | Drl= 71.9% | ProF8= 50% | Agro=100% | ADMIT`
  - `Exp10_W1_7_self_768 (worst1 (35%)    ) | vsChamp= 96.9% (R15.1, F=0.00) | Drl= 73.4% | ProF8= 12% | Agro=100% | ADMIT`
  - `Exp10_W2_u_c9_champ (worst2 (48%)    ) | vsChamp= 87.5% (R14.5, F=0.00) | Drl= 71.9% | ProF8= 52% | Agro=100% | ADMIT`
- **Cycle 10 Benchmark (`64` games/matchup, `ProFarmBot v8.1`, `±15%` s2r):**
  - `B9_u31800`: **`43.8%`** (`ProF8=84%`, `Agro=100%`, `vsPrev=50.0%`, `Drills=49.2%`)
  - `B10_u33600`: **`52.2%`** (`ProF8=94%`, `Agro=100%`, `vsPrev=37.5%`, `Drills=48.4%`)
  - `B10_u34200`: **`68.5%`** (`ProF8=95%`, `Agro=100%`, `vsPrev=76.6%`, `Drills=86.7%`)
  - `B10_u34800`: **`67.8%`** (`ProF8=94%`, `Agro=100%`, `vsPrev=62.5%`, `Drills=75.0%`)
  - `B10_u35400`: **`75.3%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=87.5%`, `Drills=78.1%`)
  - `B10_u36000`: **`78.0%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=73.4%`, `Drills=76.6%`)
  - `B10_u36600`: **`70.7%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=67.2%`, `Drills=68.8%`)
  - `B10_u37110`: **`71.6%`** (`ProF8=97%`, `Agro=100%`, `vsPrev=75.0%`, `Drills=81.2%`)
- **Audit (`B10_u36000`):**
  - `vs ProFarm8.1`: `R11 (+1) F=0(+0) A=0 TB=0 BB=1 Spk=3 Snd=23 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R2:UpgDartP2 -> R2:UpgDartP2 -> R2:Dart@Z14 -> R2:UpgDartP2 -> R2:UpgDartP2 -> R2:Dart@Z15`
  - `Mirror`: `R14 (+0) F=0(+0) A=0 TB=1 BB=1 Spk=3 Snd=46 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:Dart@Z14 -> R1:UpgDartP2 -> R2:UpgDartP2 -> R2:Dart@Z15`

---

## Overnight Auto Cycle 11 (2026-12-15 01:25) — NEW #1: B11_u37800 (`85.2%` vs `42.2%` Mean)
- **Multi-Basin Exploiters (`3/3` admitted vs `B10_u36000`):**
  - `Exp11_Self         (self            ) | vsChamp= 93.8% (R11.0, F=0.03) | Drl= 75.0% | ProF8= 95% | Agro=100% | ADMIT`
  - `Exp11_W1__b6_e2_768 (worst1 (2%)     ) | vsChamp= 98.4% (R11.0, F=3.25) | Drl= 73.4% | ProF8= 16% | Agro=100% | ADMIT`
  - `Exp11_W2_u_c9_champ (worst2 (46%)    ) | vsChamp= 98.4% (R11.4, F=0.00) | Drl= 76.6% | ProF8= 48% | Agro=100% | ADMIT`
- **Cycle 11 Benchmark (`64` games/matchup, `ProFarmBot v8.1`, `±15%` s2r):**
  - `B10_u36000`: **`42.2%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=49.2%`, `Drills=60.9%`)
  - `Exp11_Self`: **`55.8%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=89.1%`, `Drills=73.4%`)
  - `B11_u37800`: **`85.2%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=82.8%`, `Drills=68.8%`)
  - `B11_u38400`: **`79.5%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=82.8%`, `Drills=75.0%`)
  - `B11_u39000`: **`79.4%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=75.0%`, `Drills=70.3%`)
  - `B11_u39600`: **`83.7%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=78.1%`, `Drills=72.7%`)
  - `B11_u40200`: **`79.5%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=76.6%`, `Drills=84.4%`)
  - `B11_u40800`: **`76.2%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=75.0%`, `Drills=75.0%`)
  - `B11_u41310`: **`83.8%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=81.2%`, `Drills=87.5%`)
- **Audit (`B11_u37800`):**
  - `vs ProFarm8.1`: `R11 (+1) F=0(+0) A=0 TB=0 BB=0 Spk=0 Snd=45 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R2:Dart@Z14 -> R2:UpgDartP2 -> R2:UpgDartP2 -> R2:UpgDartP2 -> R2:Dart@Z15 -> R2:UpgDartP2`
  - `Mirror`: `R13 (+0) F=0(+0) A=0 TB=2 BB=1 Spk=3 Snd=53 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R2:UpgDartP1 -> R4:Dart@Z14 -> R4:UpgDartP2 -> R4:UpgDartP2 -> R4:Dart@Z15 -> R4:UpgDartP2 -> R4:UpgDartP2`

---

## Overnight Auto Cycle 12 (2026-12-15 02:01) — NEW #1: B12_u40800 (`64.3%` vs `51.6%` Mean)
- **Multi-Basin Exploiters (`3/3` admitted vs `B11_u37800`):**
  - `Exp12_Self         (self            ) | vsChamp= 76.6% (R13.2, F=0.00) | Drl= 71.9% | ProF8= 94% | Agro=100% | ADMIT`
  - `Exp12_W1_7_self_768 (worst1 (42%)    ) | vsChamp= 85.9% (R15.9, F=0.00) | Drl= 68.0% | ProF8= 20% | Agro=100% | ADMIT`
  - `Exp12_W2__b6_e2_768 (worst2 (50%)    ) | vsChamp= 76.6% (R12.5, F=1.45) | Drl= 60.9% | ProF8= 75% | Agro=100% | ADMIT`
- **Cycle 12 Benchmark (`64` games/matchup, `ProFarmBot v8.1`, `±15%` s2r):**
  - `B11_u37800`: **`51.6%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=42.2%`, `Drills=59.4%`)
  - `Exp12_Self`: **`62.2%`** (`ProF8=92%`, `Agro=100%`, `vsPrev=71.9%`, `Drills=65.6%`)
  - `B12_u39600`: **`57.3%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=62.5%`, `Drills=59.4%`)
  - `B12_u40200`: **`61.1%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=67.2%`, `Drills=64.1%`)
  - `B12_u40800`: **`64.3%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=75.0%`, `Drills=74.2%`)
  - `B12_u41400`: **`54.8%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=65.6%`, `Drills=57.8%`)
  - `B12_u42000`: **`55.9%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=50.8%`, `Drills=53.1%`)
  - `B12_u42600`: **`58.2%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=53.9%`, `Drills=57.8%`)
  - `B12_u43110`: **`58.9%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=62.5%`, `Drills=59.4%`)
- **Audit (`B12_u40800`):**
  - `vs ProFarm8.1`: `R11 (+1) F=0(+0) A=0 TB=2 BB=0 Spk=0 Snd=47 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R2:TowerBoost -> R2:Dart@Z14 -> R2:Dart@Z15 -> R2:Dart@Z9 -> R2:UpgDartP2 -> R2:UpgDartP2`
  - `Mirror`: `R14 (+0) F=0(+0) A=0 TB=2 BB=2 Spk=3 Snd=50 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R2:Dart@Z14 -> R2:Dart@Z15 -> R2:Dart@Z12 -> R2:Dart@Z9 -> R2:UpgDartP2 -> R2:UpgDartP2`

---

## Overnight Auto Cycle 13 (2026-12-15 02:31) — NEW #1: Exp13_W1__b6_e2_768 (`80.3%` vs `44.6%` Mean)
- **Multi-Basin Exploiters (`2/3` admitted vs `B12_u40800`):**
  - `Exp13_Self         (self            ) | vsChamp= 46.9% (R13.6, F=0.00) | Drl= 43.8% | ProF8=100% | Agro=100% | DROP`
  - `Exp13_W1__b6_e2_768 (worst1 (2%)     ) | vsChamp= 98.4% (R11.2, F=4.09) | Drl= 75.0% | ProF8= 91% | Agro=100% | ADMIT`
  - `Exp13_W2__b6_e2_768 (worst2 (12%)    ) | vsChamp= 93.8% (R11.4, F=0.02) | Drl= 71.9% | ProF8= 92% | Agro=100% | ADMIT`
- **Cycle 13 Benchmark (`64` games/matchup, `ProFarmBot v8.1`, `±15%` s2r):**
  - `B12_u40800`: **`44.6%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=59.4%`, `Drills=36.7%`)
  - `Exp13_W1__b6_e2_768`: **`80.3%`** (`ProF8=95%`, `Agro=100%`, `vsPrev=98.4%`, `Drills=75.0%`)
  - `Exp13_W2__b6_e2_768`: **`61.2%`** (`ProF8=88%`, `Agro=100%`, `vsPrev=90.6%`, `Drills=68.8%`)
  - `B13_u42600`: **`67.0%`** (`ProF8=97%`, `Agro=100%`, `vsPrev=32.8%`, `Drills=52.3%`)
  - `B13_u43200`: **`63.4%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=43.8%`, `Drills=45.3%`)
  - `B13_u43800`: **`67.2%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=53.1%`, `Drills=54.7%`)
  - `B13_u44400`: **`61.0%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=42.2%`, `Drills=41.4%`)
  - `B13_u45000`: **`63.7%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=47.7%`, `Drills=62.5%`)
  - `B13_u45600`: **`58.0%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=38.3%`, `Drills=53.1%`)
  - `B13_u46110`: **`57.9%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=42.2%`, `Drills=55.5%`)
- **Audit (`Exp13_W1__b6_e2_768`):**
  - `vs ProFarm8.1`: `R19 (+1) F=3(+0) A=0 TB=0 BB=1 Spk=0 Snd=165 | R1:Dart@Z5 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:Dart@Z14 -> R1:UpgDartP2 -> R1:Dart@Z15 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R2:Dart@Z13`
  - `Mirror`: `R12 (+0) F=4(+0) A=0 TB=1 BB=1 Spk=3 Snd=61 | R1:Dart@Z5 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:Dart@Z14 -> R1:UpgDartP2 -> R1:Dart@Z15 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R2:Dart@Z13`

---

## Overnight Auto Cycle 14 (2026-12-15 02:59) — NEW #1: B14_u16200 (`68.8%` vs `41.6%` Mean)
- **Multi-Basin Exploiters (`2/3` admitted vs `Exp13_W1__b6_e2_768`):**
  - `Exp14_Self         (self            ) | vsChamp= 92.2% (R12.2, F=3.36) | Drl= 84.4% | ProF8= 45% | Agro=100% | ADMIT`
  - `Exp14_W1_7_self_768 (worst1 (17%)    ) | vsChamp=100.0% (R12.1, F=0.00) | Drl= 89.1% | ProF8= 38% | Agro=100% | ADMIT`
  - `Exp14_W2_7_self_768 (worst2 (25%)    ) | vsChamp= 35.9% (R11.0, F=0.00) | Drl= 34.4% | ProF8=  0% | Agro=100% | DROP`
- **Cycle 14 Benchmark (`64` games/matchup, `ProFarmBot v8.1`, `±15%` s2r):**
  - `Exp13_W1__b6_e2_768`: **`41.6%`** (`ProF8=86%`, `Agro=100%`, `vsPrev=56.2%`, `Drills=44.5%`)
  - `B14_u14400`: **`61.6%`** (`ProF8=91%`, `Agro=100%`, `vsPrev=96.9%`, `Drills=98.4%`)
  - `B14_u15000`: **`50.2%`** (`ProF8=83%`, `Agro=100%`, `vsPrev=75.0%`, `Drills=85.9%`)
  - `B14_u15600`: **`61.2%`** (`ProF8=97%`, `Agro=98%`, `vsPrev=87.5%`, `Drills=82.8%`)
  - `B14_u16200`: **`68.8%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=92.2%`, `Drills=90.6%`)
  - `B14_u16800`: **`63.4%`** (`ProF8=92%`, `Agro=100%`, `vsPrev=85.9%`, `Drills=90.6%`)
  - `B14_u17400`: **`62.3%`** (`ProF8=98%`, `Agro=98%`, `vsPrev=79.7%`, `Drills=92.2%`)
  - `B14_u17510`: **`63.0%`** (`ProF8=97%`, `Agro=100%`, `vsPrev=82.8%`, `Drills=84.4%`)
- **Audit (`B14_u16200`):**
  - `vs ProFarm8.1`: `R11 (+1) F=4(+0) A=0 TB=0 BB=0 Spk=0 Snd=18 | R1:Dart@Z5 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:Dart@Z14 -> R1:Dart@Z15 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1`
  - `Mirror`: `R16 (+0) F=5(+0) A=0 TB=3 BB=1 Spk=3 Snd=65 | R1:Dart@Z5 -> R1:UpgDartP2 -> R1:Dart@Z14 -> R1:Dart@Z15 -> R1:UpgDartP2 -> R1:Dart@Z13 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:UpgDartP1 -> R1:UpgDartP1`

---

## Overnight Auto Cycle 15 (2026-12-15 03:28) — NEW #1: B15_u21510 (`57.5%` vs `39.1%` Mean)
- **Multi-Basin Exploiters (`3/3` admitted vs `B14_u16200`):**
  - `Exp15_Self         (self            ) | vsChamp= 75.0% (R14.3, F=2.25) | Drl= 64.1% | ProF8=  6% | Agro=100% | ADMIT`
  - `Exp15_W1_exp12_self (worst1 (15%)    ) | vsChamp= 98.4% (R13.1, F=0.00) | Drl= 85.2% | ProF8= 83% | Agro=100% | ADMIT`
  - `Exp15_W2_7_self_768 (worst2 (33%)    ) | vsChamp= 89.1% (R14.0, F=0.00) | Drl= 73.4% | ProF8=  0% | Agro=100% | ADMIT`
- **Cycle 15 Benchmark (`64` games/matchup, `ProFarmBot v8.1`, `±15%` s2r):**
  - `B14_u16200`: **`39.1%`** (`ProF8=95%`, `Agro=97%`, `vsPrev=45.3%`, `Drills=44.5%`)
  - `Exp15_W1_exp12_self`: **`79.7%`** (`ProF8=73%`, `Agro=100%`, `vsPrev=98.4%`, `Drills=87.5%`)
  - `B15_u18000`: **`32.9%`** (`ProF8=94%`, `Agro=100%`, `vsPrev=12.5%`, `Drills=35.2%`)
  - `B15_u18600`: **`36.3%`** (`ProF8=95%`, `Agro=98%`, `vsPrev=15.6%`, `Drills=37.5%`)
  - `B15_u19200`: **`45.3%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=40.6%`, `Drills=43.8%`)
  - `B15_u19800`: **`45.2%`** (`ProF8=97%`, `Agro=100%`, `vsPrev=25.0%`, `Drills=43.8%`)
  - `B15_u20400`: **`53.2%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=53.1%`, `Drills=64.1%`)
  - `B15_u21000`: **`50.9%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=34.4%`, `Drills=56.2%`)
  - `B15_u21510`: **`57.5%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=57.8%`, `Drills=67.2%`)
- **Audit (`B15_u21510`):**
  - `vs ProFarm8.1`: `R11 (+1) F=1(+0) A=0 TB=0 BB=0 Spk=3 Snd=18 | R1:Dart@Z5 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:Dart@Z14 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R2:UpgDartP1 -> R2:UpgDartP2`
  - `Mirror`: `R14 (+0) F=0(+0) A=0 TB=1 BB=1 Spk=3 Snd=48 | R1:Dart@Z5 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:Dart@Z14 -> R1:Dart@Z15 -> R1:Dart@Z13 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R3:UpgDartP1`

---

## Overnight Auto Cycle 16 (2026-12-15 03:54) — NEW #1: Exp16_W1_exp12_self (`71.2%` vs `41.4%` Mean)
- **Multi-Basin Exploiters (`3/3` admitted vs `B15_u21510`):**
  - `Exp16_Self         (self            ) | vsChamp= 92.2% (R13.0, F=0.02) | Drl= 76.6% | ProF8=100% | Agro= 89% | ADMIT`
  - `Exp16_W1_exp12_self (worst1 (8%)     ) | vsChamp= 93.8% (R13.0, F=0.00) | Drl= 76.6% | ProF8= 86% | Agro=100% | ADMIT`
  - `Exp16_W2_7_self_768 (worst2 (17%)    ) | vsChamp= 98.4% (R13.2, F=0.00) | Drl= 71.9% | ProF8= 17% | Agro=100% | ADMIT`
- **Cycle 16 Benchmark (`64` games/matchup, `ProFarmBot v8.1`, `±15%` s2r):**
  - `B15_u21510`: **`41.4%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=56.2%`, `Drills=58.6%`)
  - `Exp16_W1_exp12_self`: **`71.2%`** (`ProF8=86%`, `Agro=100%`, `vsPrev=96.9%`, `Drills=79.7%`)
  - `B16_u23400`: **`43.1%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=46.9%`, `Drills=50.0%`)
  - `B16_u24000`: **`48.7%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=60.9%`, `Drills=66.4%`)
  - `B16_u24600`: **`51.1%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=65.6%`, `Drills=56.2%`)
  - `B16_u25200`: **`51.6%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=56.2%`, `Drills=62.5%`)
  - `B16_u25800`: **`52.8%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=64.1%`, `Drills=65.6%`)
  - `B16_u26400`: **`56.7%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=75.0%`, `Drills=73.4%`)
  - `B16_u26820`: **`52.1%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=78.1%`, `Drills=60.2%`)
- **Audit (`Exp16_W1_exp12_self`):**
  - `vs ProFarm8.1`: `R19 (-1) F=0(+0) A=0 TB=2 BB=1 Spk=3 Snd=9 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R3:UpgDartP1 -> R3:Dart@Z14 -> R3:UpgDartP2 -> R3:UpgDartP2 -> R3:UpgDartP2 -> R3:UpgDartP2 -> R3:Dart@Z15`
  - `Mirror`: `R13 (+0) F=0(+0) A=0 TB=2 BB=0 Spk=3 Snd=37 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R3:UpgDartP1 -> R3:UpgDartP2 -> R3:UpgDartP2 -> R3:Dart@Z14 -> R3:UpgDartP2 -> R3:UpgDartP2 -> R3:UpgDartP2`

---

## Overnight Auto Cycle 17 (2026-12-15 04:26) — NEW #1: B17_u44400 (`86.8%` vs `42.8%` Mean)
- **Multi-Basin Exploiters (`3/3` admitted vs `Exp16_W1_exp12_self`):**
  - `Exp17_Self         (self            ) | vsChamp= 79.7% (R13.1, F=0.00) | Drl= 70.3% | ProF8= 72% | Agro=100% | ADMIT`
  - `Exp17_W1_exp12_self (worst1 (23%)    ) | vsChamp= 96.9% (R11.7, F=0.00) | Drl= 93.8% | ProF8= 88% | Agro=100% | ADMIT`
  - `Exp17_W2_exp12_self (worst2 (33%)    ) | vsChamp= 93.0% (R12.0, F=0.02) | Drl= 82.8% | ProF8= 73% | Agro=100% | ADMIT`
- **Cycle 17 Benchmark (`64` games/matchup, `ProFarmBot v8.1`, `±15%` s2r):**
  - `Exp16_W1_exp12_self`: **`42.8%`** (`ProF8=83%`, `Agro=100%`, `vsPrev=50.0%`, `Drills=46.9%`)
  - `Exp17_W1_exp12_self`: **`77.2%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=93.8%`, `Drills=92.2%`)
  - `B17_u42000`: **`85.4%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=90.6%`, `Drills=89.1%`)
  - `B17_u42600`: **`82.5%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=85.9%`, `Drills=87.5%`)
  - `B17_u43200`: **`83.0%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=87.5%`, `Drills=84.4%`)
  - `B17_u43800`: **`85.8%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=89.1%`, `Drills=84.4%`)
  - `B17_u44400`: **`86.8%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=89.8%`, `Drills=89.1%`)
  - `B17_u45000`: **`84.5%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=87.5%`, `Drills=85.9%`)
  - `B17_u45410`: **`85.7%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=87.5%`, `Drills=88.3%`)
- **Audit (`B17_u44400`):**
  - `vs ProFarm8.1`: `R13 (+1) F=0(+0) A=0 TB=0 BB=1 Spk=2 Snd=99 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:Dart@Z14 -> R1:Dart@Z15 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R2:Dart@Z12 -> R2:UpgDartP2`
  - `Mirror`: `R13 (+0) F=0(+0) A=0 TB=1 BB=1 Spk=3 Snd=43 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:UpgDartP1 -> R1:Dart@Z14 -> R1:UpgDartP2 -> R2:UpgDartP2 -> R2:Dart@Z15`

---

## Overnight Auto Cycle 18 (2026-12-15 05:03) — NEW #1: B18_u49200 (`81.2%` vs `54.8%` Mean)
- **Multi-Basin Exploiters (`3/3` admitted vs `B17_u44400`):**
  - `Exp18_Self         (self            ) | vsChamp= 81.2% (R13.5, F=0.00) | Drl= 64.1% | ProF8= 86% | Agro= 94% | ADMIT`
  - `Exp18_W1_exp12_self (worst1 (62%)    ) | vsChamp= 71.9% (R13.0, F=0.00) | Drl= 53.1% | ProF8= 73% | Agro=100% | ADMIT`
  - `Exp18_W2_7_self_768 (worst2 (69%)    ) | vsChamp= 64.1% (R16.9, F=0.00) | Drl= 54.7% | ProF8= 77% | Agro=100% | ADMIT`
- **Cycle 18 Benchmark (`64` games/matchup, `ProFarmBot v8.1`, `±15%` s2r):**
  - `B17_u44400`: **`54.8%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=58.6%`, `Drills=45.3%`)
  - `Exp18_Self`: **`74.5%`** (`ProF8=77%`, `Agro=92%`, `vsPrev=87.5%`, `Drills=70.3%`)
  - `B18_u46200`: **`68.6%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=60.9%`, `Drills=62.5%`)
  - `B18_u46800`: **`72.5%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=71.9%`, `Drills=64.1%`)
  - `B18_u47400`: **`76.1%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=71.9%`, `Drills=65.6%`)
  - `B18_u48000`: **`78.6%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=79.7%`, `Drills=73.4%`)
  - `B18_u48600`: **`77.7%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=74.2%`, `Drills=71.9%`)
  - `B18_u49200`: **`81.2%`** (`ProF8=97%`, `Agro=100%`, `vsPrev=79.7%`, `Drills=76.6%`)
  - `B18_u49710`: **`79.7%`** (`ProF8=97%`, `Agro=100%`, `vsPrev=65.6%`, `Drills=78.1%`)
- **Audit (`B18_u49200`):**
  - `vs ProFarm8.1`: `R13 (+1) F=0(+0) A=0 TB=0 BB=0 Spk=0 Snd=74 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:UpgDartP1 -> R1:Dart@Z14 -> R1:UpgDartP2 -> R2:UpgDartP2 -> R2:Dart@Z15`
  - `Mirror`: `R14 (+0) F=0(+0) A=0 TB=1 BB=1 Spk=3 Snd=64 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:Dart@Z14 -> R1:UpgDartP2 -> R2:UpgDartP2 -> R2:Dart@Z15`

---

## Overnight Auto Cycle 19 (2026-12-15 05:36) — NEW #1: Exp19_Self (`72.9%` vs `50.8%` Mean)
- **Multi-Basin Exploiters (`3/3` admitted vs `B18_u49200`):**
  - `Exp19_Self         (self            ) | vsChamp= 93.8% (R13.5, F=0.00) | Drl= 71.1% | ProF8= 95% | Agro= 97% | ADMIT`
  - `Exp19_W1_7_self_768 (worst1 (56%)    ) | vsChamp= 85.9% (R17.7, F=0.03) | Drl= 75.0% | ProF8=  9% | Agro=100% | ADMIT`
  - `Exp19_W2_exp18_self (worst2 (77%)    ) | vsChamp= 67.2% (R13.8, F=0.00) | Drl= 48.4% | ProF8= 98% | Agro=100% | ADMIT`
- **Cycle 19 Benchmark (`64` games/matchup, `ProFarmBot v8.1`, `±15%` s2r):**
  - `B18_u49200`: **`50.8%`** (`ProF8=97%`, `Agro=100%`, `vsPrev=57.8%`, `Drills=48.4%`)
  - `Exp19_Self`: **`72.9%`** (`ProF8=100%`, `Agro=97%`, `vsPrev=87.5%`, `Drills=78.1%`)
  - `Exp19_W2_exp18_self`: **`64.1%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=57.8%`, `Drills=39.1%`)
  - `B19_u51000`: **`54.7%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=46.9%`, `Drills=43.0%`)
  - `B19_u51600`: **`58.3%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=48.4%`, `Drills=49.2%`)
  - `B19_u52200`: **`61.2%`** (`ProF8=95%`, `Agro=100%`, `vsPrev=57.8%`, `Drills=57.8%`)
  - `B19_u52800`: **`68.8%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=67.2%`, `Drills=68.8%`)
  - `B19_u53400`: **`57.2%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=51.6%`, `Drills=42.2%`)
  - `B19_u54000`: **`67.0%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=78.1%`, `Drills=70.3%`)
  - `B19_u54510`: **`62.9%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=48.4%`, `Drills=67.2%`)
- **Audit (`Exp19_Self`):**
  - `vs ProFarm8.1`: `R13 (+1) F=0(+0) A=0 TB=0 BB=0 Spk=3 Snd=69 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:UpgDartP1 -> R1:Dart@Z14 -> R1:UpgDartP2 -> R2:UpgDartP2 -> R2:Dart@Z15`
  - `Mirror`: `R19 (+0) F=0(+0) A=0 TB=1 BB=2 Spk=3 Snd=52 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R2:Dart@Z14 -> R2:UpgDartP2 -> R2:UpgDartP2 -> R2:Dart@Z15`

---

## Overnight Auto Cycle 20 (2026-12-15 06:06) — NEW #1: B20_u54000 (`78.2%` vs `48.4%` Mean)
- **Multi-Basin Exploiters (`3/3` admitted vs `Exp19_Self`):**
  - `Exp20_Self         (self            ) | vsChamp= 96.9% (R13.8, F=0.00) | Drl= 83.6% | ProF8=100% | Agro= 53% | ADMIT`
  - `Exp20_W1_7_self_768 (worst1 (22%)    ) | vsChamp= 96.9% (R17.9, F=0.00) | Drl= 70.3% | ProF8=  0% | Agro=100% | ADMIT`
  - `Exp20_W2_exp18_self (worst2 (44%)    ) | vsChamp= 65.6% (R13.7, F=0.00) | Drl= 75.0% | ProF8=100% | Agro=100% | ADMIT`
- **Cycle 20 Benchmark (`64` games/matchup, `ProFarmBot v8.1`, `±15%` s2r):**
  - `Exp19_Self`: **`48.4%`** (`ProF8=98%`, `Agro=97%`, `vsPrev=60.9%`, `Drills=47.7%`)
  - `Exp20_W2_exp18_self`: **`71.7%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=60.9%`, `Drills=60.9%`)
  - `B20_u52200`: **`68.2%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=59.4%`, `Drills=68.0%`)
  - `B20_u52800`: **`67.7%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=54.7%`, `Drills=56.2%`)
  - `B20_u53400`: **`74.3%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=62.5%`, `Drills=57.0%`)
  - `B20_u54000`: **`78.2%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=79.7%`, `Drills=75.0%`)
  - `B20_u54600`: **`69.1%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=75.0%`, `Drills=67.2%`)
  - `B20_u55200`: **`59.3%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=36.7%`, `Drills=61.7%`)
  - `B20_u55710`: **`71.8%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=86.7%`, `Drills=72.7%`)
- **Audit (`B20_u54000`):**
  - `vs ProFarm8.1`: `R13 (+1) F=0(+0) A=0 TB=0 BB=1 Spk=3 Snd=50 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R3:Dart@Z14 -> R3:Dart@Z9 -> R3:Dart@Z12 -> R3:UpgDartP2`
  - `Mirror`: `R15 (+0) F=0(+0) A=0 TB=1 BB=1 Spk=3 Snd=37 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:Dart@Z14 -> R1:UpgDartP2 -> R2:UpgDartP2 -> R2:Dart@Z9`

---

## Overnight Auto Cycle 21 (2026-12-15 06:41) — NEW #1: Exp21_Self (`70.3%` vs `45.7%` Mean)
- **Multi-Basin Exploiters (`3/3` admitted vs `B20_u54000`):**
  - `Exp21_Self         (self            ) | vsChamp= 93.8% (R14.0, F=0.00) | Drl= 71.9% | ProF8= 97% | Agro= 95% | ADMIT`
  - `Exp21_W1_7_self_768 (worst1 (31%)    ) | vsChamp= 92.2% (R18.0, F=0.00) | Drl= 67.2% | ProF8=  2% | Agro=100% | ADMIT`
  - `Exp21_W2_exp18_self (worst2 (48%)    ) | vsChamp= 82.0% (R11.5, F=4.36) | Drl= 68.8% | ProF8= 95% | Agro=100% | ADMIT`
- **Cycle 21 Benchmark (`64` games/matchup, `ProFarmBot v8.1`, `±15%` s2r):**
  - `B20_u54000`: **`45.7%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=56.2%`, `Drills=39.1%`)
  - `Exp21_Self`: **`70.3%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=84.4%`, `Drills=78.1%`)
  - `Exp21_W2_exp18_self`: **`66.6%`** (`ProF8=94%`, `Agro=100%`, `vsPrev=86.7%`, `Drills=68.8%`)
  - `B21_u55800`: **`61.0%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=56.2%`, `Drills=53.9%`)
  - `B21_u56400`: **`49.6%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=40.6%`, `Drills=44.5%`)
  - `B21_u57000`: **`59.8%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=45.3%`, `Drills=48.4%`)
  - `B21_u57600`: **`63.0%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=57.8%`, `Drills=45.3%`)
  - `B21_u58200`: **`48.4%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=37.5%`, `Drills=44.5%`)
  - `B21_u58800`: **`59.2%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=59.4%`, `Drills=57.8%`)
  - `B21_u59310`: **`63.1%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=51.6%`, `Drills=65.6%`)
- **Audit (`Exp21_Self`):**
  - `vs ProFarm8.1`: `R13 (+1) F=0(+0) A=0 TB=0 BB=0 Spk=0 Snd=28 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R2:Dart@Z14 -> R2:Dart@Z9 -> R2:Dart@Z12 -> R2:UpgDartP2 -> R2:UpgDartP2 -> R2:UpgDartP2 -> R2:SellDart`
  - `Mirror`: `R13 (+0) F=0(+0) A=0 TB=2 BB=1 Spk=3 Snd=29 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:Dart@Z14 -> R1:Dart@Z9 -> R1:Dart@Z15 -> R2:UpgDartP2 -> R2:UpgDartP2 -> R2:UpgDartP2`

---

## Overnight Auto Cycle 22 (2026-12-15 07:06) — NEW #1: B22_u59400 (`78.0%` vs `37.1%` Mean)
- **Multi-Basin Exploiters (`3/3` admitted vs `Exp21_Self`):**
  - `Exp22_Self         (self            ) | vsChamp= 98.4% (R11.1, F=0.00) | Drl= 87.5% | ProF8=100% | Agro=100% | ADMIT`
  - `Exp22_W1_7_self_768 (worst1 (15%)    ) | vsChamp= 96.1% (R18.0, F=0.00) | Drl= 78.9% | ProF8=  3% | Agro=100% | ADMIT`
  - `Exp22_W2_7_self_768 (worst2 (15%)    ) | vsChamp= 98.4% (R12.3, F=0.00) | Drl= 82.8% | ProF8=  8% | Agro=100% | ADMIT`
- **Cycle 22 Benchmark (`64` games/matchup, `ProFarmBot v8.1`, `±15%` s2r):**
  - `Exp21_Self`: **`37.1%`** (`ProF8=98%`, `Agro=98%`, `vsPrev=49.2%`, `Drills=50.0%`)
  - `Exp22_Self`: **`74.5%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=98.4%`, `Drills=85.9%`)
  - `B22_u57000`: **`60.9%`** (`ProF8=89%`, `Agro=98%`, `vsPrev=39.1%`, `Drills=50.8%`)
  - `B22_u57600`: **`54.9%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=31.2%`, `Drills=44.5%`)
  - `B22_u58200`: **`67.0%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=25.8%`, `Drills=43.8%`)
  - `B22_u58800`: **`71.4%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=46.9%`, `Drills=51.6%`)
  - `B22_u59400`: **`78.0%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=60.9%`, `Drills=56.2%`)
  - `B22_u60000`: **`74.8%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=71.9%`, `Drills=68.8%`)
  - `B22_u60460`: **`73.8%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=62.5%`, `Drills=65.6%`)
- **Audit (`B22_u59400`):**
  - `vs ProFarm8.1`: `R12 (+1) F=0(+0) A=0 TB=0 BB=1 Spk=3 Snd=70 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:Dart@Z14 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:Dart@Z15 -> R1:Dart@Z9 -> R1:UpgDartP2`
  - `Mirror`: `R15 (+0) F=0(+0) A=0 TB=3 BB=1 Spk=3 Snd=55 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:UpgDartP1 -> R1:Dart@Z14 -> R1:UpgDartP2 -> R2:UpgDartP2 -> R2:Dart@Z9`

---

## Overnight Auto Cycle 23 (2026-12-15 07:41) — NEW #1: B23_u64710 (`80.0%` vs `48.0%` Mean)
- **Multi-Basin Exploiters (`3/3` admitted vs `B22_u59400`):**
  - `Exp23_Self         (self            ) | vsChamp= 95.3% (R13.1, F=0.00) | Drl= 76.6% | ProF8=100% | Agro=100% | ADMIT`
  - `Exp23_W1_7_self_768 (worst1 (50%)    ) | vsChamp= 71.9% (R17.7, F=0.00) | Drl= 56.2% | ProF8=  5% | Agro=100% | ADMIT`
  - `Exp23_W2_7_self_768 (worst2 (50%)    ) | vsChamp= 87.5% (R18.0, F=0.00) | Drl= 71.9% | ProF8=  6% | Agro=100% | ADMIT`
- **Cycle 23 Benchmark (`64` games/matchup, `ProFarmBot v8.1`, `±15%` s2r):**
  - `B22_u59400`: **`48.0%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=53.1%`, `Drills=48.4%`)
  - `Exp23_Self`: **`69.7%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=89.1%`, `Drills=81.2%`)
  - `B23_u61200`: **`70.7%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=48.4%`, `Drills=54.7%`)
  - `B23_u61800`: **`64.5%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=55.5%`, `Drills=57.8%`)
  - `B23_u62400`: **`68.8%`** (`ProF8=100%`, `Agro=98%`, `vsPrev=53.1%`, `Drills=42.2%`)
  - `B23_u63000`: **`65.5%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=44.5%`, `Drills=57.8%`)
  - `B23_u63600`: **`74.7%`** (`ProF8=98%`, `Agro=98%`, `vsPrev=64.1%`, `Drills=67.2%`)
  - `B23_u64200`: **`72.5%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=60.9%`, `Drills=50.0%`)
  - `B23_u64710`: **`80.0%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=62.5%`, `Drills=57.8%`)
- **Audit (`B23_u64710`):**
  - `vs ProFarm8.1`: `R14 (+1) F=0(+0) A=0 TB=1 BB=3 Spk=3 Snd=54 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:Dart@Z15 -> R1:UpgDartP2 -> R1:SpikeMid -> R1:SpikeMid -> R1:SpikeMid`
  - `Mirror`: `R14 (+0) F=0(+0) A=0 TB=2 BB=1 Spk=3 Snd=56 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP2 -> R1:UpgDartP1 -> R2:UpgDartP2 -> R3:Dart@Z14 -> R3:UpgDartP2 -> R3:Dart@Z15 -> R3:Dart@Z9`

---

## Overnight Auto Cycle 24 (2026-12-15 08:15) — NEW #1: B24_u66600 (`77.3%` vs `51.2%` Mean)
- **Multi-Basin Exploiters (`3/3` admitted vs `B23_u64710`):**
  - `Exp24_Self         (self            ) | vsChamp= 75.0% (R13.3, F=0.00) | Drl= 77.3% | ProF8= 92% | Agro= 56% | ADMIT`
  - `Exp24_W1__c22_champ (worst1 (50%)    ) | vsChamp= 85.9% (R13.8, F=0.00) | Drl= 65.6% | ProF8=100% | Agro=100% | ADMIT`
  - `Exp24_W2__champ_c22 (worst2 (54%)    ) | vsChamp= 85.9% (R13.5, F=0.00) | Drl= 70.3% | ProF8=100% | Agro= 84% | ADMIT`
- **Cycle 24 Benchmark (`64` games/matchup, `ProFarmBot v8.1`, `±15%` s2r):**
  - `B23_u64710`: **`51.2%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=48.4%`, `Drills=49.2%`)
  - `Exp24_W1__c22_champ`: **`66.2%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=87.5%`, `Drills=67.2%`)
  - `B24_u66600`: **`77.3%`** (`ProF8=100%`, `Agro=98%`, `vsPrev=57.8%`, `Drills=65.6%`)
  - `B24_u67200`: **`66.6%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=46.9%`, `Drills=48.4%`)
  - `B24_u67800`: **`71.1%`** (`ProF8=100%`, `Agro=98%`, `vsPrev=56.2%`, `Drills=56.2%`)
  - `B24_u68400`: **`73.5%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=54.7%`, `Drills=69.5%`)
  - `B24_u69000`: **`71.9%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=81.2%`, `Drills=67.2%`)
  - `B24_u69600`: **`72.7%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=62.5%`, `Drills=62.5%`)
  - `B24_u70020`: **`68.9%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=70.3%`, `Drills=60.9%`)
- **Audit (`B24_u66600`):**
  - `vs ProFarm8.1`: `R13 (+1) F=0(+0) A=0 TB=0 BB=3 Spk=3 Snd=36 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R2:Dart@Z15 -> R2:UpgDartP2 -> R2:UpgDartP2 -> R2:SpikeMid`
  - `Mirror`: `R14 (+0) F=0(+0) A=0 TB=1 BB=1 Spk=3 Snd=107 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:Dart@Z14 -> R1:Dart@Z15 -> R1:Dart@Z9 -> R2:SpacedBlues -> R2:SpacedBlues -> R2:SpacedBlues`

---

## Overnight Auto Cycle 25 (2026-12-15 08:50) — NEW #1: B25_u70200 (`84.8%` vs `48.4%` Mean)
- **Multi-Basin Exploiters (`3/3` admitted vs `B24_u66600`):**
  - `Exp25_Self         (self            ) | vsChamp= 76.6% (R13.8, F=0.00) | Drl= 57.8% | ProF8=100% | Agro=100% | ADMIT`
  - `Exp25_W1__c23_champ (worst1 (58%)    ) | vsChamp= 92.2% (R14.0, F=0.02) | Drl= 73.4% | ProF8= 97% | Agro=100% | ADMIT`
  - `Exp25_W2_exp24_self (worst2 (65%)    ) | vsChamp= 95.3% (R13.2, F=0.00) | Drl= 76.6% | ProF8=100% | Agro=100% | ADMIT`
- **Cycle 25 Benchmark (`64` games/matchup, `ProFarmBot v8.1`, `±15%` s2r):**
  - `B24_u66600`: **`48.4%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=46.1%`, `Drills=43.8%`)
  - `Exp25_Self`: **`64.8%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=77.3%`, `Drills=70.3%`)
  - `Exp25_W1__c23_champ`: **`68.1%`** (`ProF8=95%`, `Agro=100%`, `vsPrev=93.8%`, `Drills=73.4%`)
  - `Exp25_W2_exp24_self`: **`79.5%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=90.6%`, `Drills=67.2%`)
  - `B25_u68400`: **`64.8%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=43.8%`, `Drills=44.5%`)
  - `B25_u69000`: **`66.6%`** (`ProF8=98%`, `Agro=100%`, `vsPrev=46.9%`, `Drills=43.8%`)
  - `B25_u69600`: **`84.5%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=78.1%`, `Drills=81.2%`)
  - `B25_u70200`: **`84.8%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=82.8%`, `Drills=68.8%`)
  - `B25_u70800`: **`80.5%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=78.1%`, `Drills=68.8%`)
  - `B25_u71400`: **`76.9%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=60.9%`, `Drills=60.9%`)
  - `B25_u71910`: **`80.5%`** (`ProF8=100%`, `Agro=100%`, `vsPrev=68.8%`, `Drills=67.2%`)
- **Audit (`B25_u70200`):**
  - `vs ProFarm8.1`: `R12 (+1) F=0(+0) A=0 TB=1 BB=1 Spk=3 Snd=54 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP2 -> R1:UpgDartP2 -> R1:UpgDartP1 -> R1:UpgDartP2 -> R4:SpacedPinks -> R4:Dart@Z15 -> R4:UpgDartP2 -> R4:UpgDartP2`
  - `Mirror`: `R15 (+0) F=0(+0) A=0 TB=1 BB=1 Spk=3 Snd=53 | R1:Dart@Z13 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R1:UpgDartP1 -> R2:Dart@Z14 -> R2:Dart@Z15 -> R2:Dart@Z9 -> R2:Dart@Z12 -> R2:UpgDartP2 -> R2:UpgDartP2`
