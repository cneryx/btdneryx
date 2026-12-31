# Continuous Multi-Map Pure-RL League Report — Cycles 1–3

- **Date (UTC):** `2026-12-31`
- **Orchestrator:** [run_multimap_league.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_multimap_league.py)
- **Fork Schedule:** [fork_stages_multimap_brf_gz.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/fork_stages_multimap_brf_gz.json) (`--fork-match-map`, 5-map R18–R28 BRF/GZ archive: `prob=0.25` for U1–U350, linearly annealed `0.25 -> 0.0` for U351–U500)
- **State & Logs:** [progress.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/progress.md) | [state.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/state.json) | [cycle_history.jsonl](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_history.jsonl) | [campaign.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/campaign.log)
- **Hardware:** Single NVIDIA RTX 5070 12GB (`torch.bfloat16`, `sim2real=True`)

---

## 1. Executive Summary & Honest Verdict

> **Cycle-3 Single-Policy Exploitability Verdict: `FAIL`** (`effective_worst_attacker_wr = 91.00%` vs `<= 68.0%` threshold)
> - **Known Pool Worst Attacker (Offside, `100g`):** `farm_s18_counter` = **`91.00%`** (`91-0-9`, paired 95% CI `[85.0, 97.0]`, `seat_skew=-2.00pp`)
> - **Fresh 3-Seed Best-Iterate Worst Attacker (24-map, `200g`):** `s3_rush:u400` = **`90.50%`** (`181-0-19`, paired 95% CI `[86.0, 94.5]`, `seat_skew=-5.00pp`, `AvgR=13.4`) — all 3 fresh audit seeds exceeded `68.0%` (`s1_main=69.0%`, `s2_cross=72.0%`, `s3_rush=90.5%`, mean best-iterate = `77.17%`).
> - **0-BRF / 0-GZ Bottleneck:** **NOT broken.** Across all 3 cycles, `peak_42_brf = 0.000`, `brf_40_plus = 0.000`, and `gz_per_game = 0.000` on every `TRAIN_R14` and `OOD25` map (and `0.000` on Offside full games; only `0.01–0.02` GZ in M5 late-game forks). `ace_pct` did rise from `1.88% -> 8.75% -> 7.50%` on long maps, proving the policy occasionally places early Aces, but pure PPO never bridged the multi-step `$13k–$14k` save-and-upgrade chains to `4-2 BRF` or `0-4 GZ`.
> - **Unexpected Cross-Cycle Regression (`main_c1` vs `main_c3`):** Cycle 1 (`main_c1.pt`) achieved **`94.22%`** `TRAIN_R14`, **`90.60%`** `OOD25`, **`85.00%`** Offside M4, and **`67.00%`** known-pool max attacker WR. Across Cycles 2–3, `OOD9` improved (`84.72% -> 90.14% -> 90.22%`, fixing `indoor_pools` from `17.5% -> 92.0%`) and Offside `DfaRef`/`R13Punisher` rose (`96.0%/94.0% -> 97.25%/98.00%`), **but** `TRAIN_R14` slipped (`94.22% -> 87.97% -> 87.88%`), `OOD25` slipped (`90.60% -> 88.25% -> 86.88%`), Republic scaling collapsed (`1.16 -> 0.94 -> 0.42` on long maps; `0.35 -> 0.29 -> 0.032` on Offside), and known-pool Offside exploitability regressed sharply (`67.0% -> 84.0% -> 91.0%`).

### Canonical Invariants Verified
| Invariant | Verified Value | Status |
| :--- | :--- | :---: |
| Training Pool Size & Zero `OOD25` Leakage | `32` slots, `24` unique maps (`5` Offside slots), **`0` `OOD25` offending slugs** | **PASS** |
| Single Unified Policy Architecture | `main_c1.pt`, `main_c2.pt`, `main_c3.pt`: `oracle_ptr`, `tower_encoder_mode=decoupled_v1`, `map_summary_dim=48`, `update=500` | **PASS** |
| 100% Unrestricted Pure RL (No Sub-BRF Mask / No KL Leash) | `forbid_farm=False`, `forbid_subbrf_farm_p2=False`, `kl_anchor_coef=0.0`, `shaping=0.0`, `disable_reserve=True`, `wait1_only=True` | **PASS** |
| Equal Main / Exploiter Optimization Budget | `lr=2.0e-4 -> 4.0e-5`, `critic_lr=5.0e-4`, `ent_coef=0.004 -> 0.0005`, `clip=0.15`, `gamma=1.0`, `gae_lambda=0.996` | **PASS** |
| Active Pool Cap (`<= 24`) | `16 / 24` (`8` immutable anchors + `3` main snaps + `5` promoted exploiters; `0` evictions) | **PASS** |
| Engineering Note (Surgical Fix) | Fixed `KeyError: 'wins'` in `run_h2h_worker` ([run_multimap_league.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_multimap_league.py#L314-L325)) to read `a_wins`/`b_wins`/`paired_ci_lo_pct`/`paired_ci_hi_pct` from `evaluate_v5_h2h_pair`; resumed cleanly via checkpointing after Cycle 1 Step A/B training. | **FIXED** |

---

## 2. Single-Model Multi-Map Trajectory (`main_c1 -> main_c2 -> main_c3`)

*Eval sample sizes: Cycles 1 & 2 ran `--ood-games 20` (`640g` `TRAIN_R14`, `360g` `OOD9`, `1,000g` `OOD25`); Cycle 3 ran full `--ood-games 50` (`1,600g` `TRAIN_R14`, `900g` `OOD9`, `2,500g` `OOD25`), all `seat=P0` vs `Grandmaster` + `ProFarm`.*

### 2a. `TRAIN_R14` and Strictly Held-Out `OOD9` / `OOD25`

| Cycle | `TRAIN_R14` `W-D-L` \| WR% [Wilson 95% CI] | `TRAIN_R14` Worst Map | `OOD9` `W-D-L` \| WR% [Wilson 95% CI] | `OOD25` `W-D-L` \| WR% [Wilson 95% CI] | `OOD25` Worst Map | `OOD_EXT15` WR% |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **C1** (`main_c1`) | `603-0-37` \| **94.22%** `[92.1, 95.8]` | `roadblock` `70.0%` (`28-0-12`) | `305-0-55` \| **84.72%** `[80.6, 88.1]` | `906-0-94` \| **90.60%** `[88.6, 92.3]` | `indoor_pools` `17.5%` (`7-0-33`) | **93.67%** (`562-0-38`) |
| **C2** (`main_c2`) | `563-0-77` \| **87.97%** `[85.2, 90.3]` | `inlets` `67.5%` (`27-0-13`) | `324-1-35` \| **90.14%** `[86.6, 92.8]` | `882-1-117` \| **88.25%** `[86.1, 90.1]` | `the_rift` `40.0%` (`16-0-24`) | **86.33%** (`518-0-82`) |
| **C3** (`main_c3`) | `1406-0-194` \| **87.88%** `[86.2, 89.4]` | `battle_sands` `60.0%` (`60-0-40`) | `812-0-88` \| **90.22%** `[88.1, 92.0]` | `2172-0-328` \| **86.88%** `[85.5, 88.2]` | `the_rift` `29.0%` (`29-0-71`) | **84.27%** (`1264-0-236`) |

*Bootstrap 95% CIs closely matched Wilson CIs: `TRAIN_R14` `[92.3, 95.9]` / `[85.3, 90.5]` / `[86.3, 89.4]`; `OOD9` `[80.8, 88.3]` / `[86.9, 93.1]` / `[88.2, 92.1]`; `OOD25` `[88.7, 92.4]` / `[86.2, 90.3]` / `[85.6, 88.2]`. Full reports: [cycle_1/eval_multimap.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_1/eval_multimap.md), [cycle_2/eval_multimap.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_2/eval_multimap.md), [cycle_3/eval_multimap.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_3/eval_multimap.md).*

### 2b. Key Held-Out OOD Benchmark Maps (`bloon_circles`, `battle_park`, `battle_river`)

| Map (Held-Out) | Cycle 1 (`40g`) | Cycle 2 (`40g`) | Cycle 3 (`100g`) |
| :--- | :---: | :---: | :---: |
| **`bloon_circles`** | `36-0-4` \| **90.0%** `[77.0, 96.0]` (`R=31.9`) | `37-1-2` \| **93.8%** `[81.8, 98.0]` (`R=31.6`) | `92-0-8` \| **92.0%** `[85.0, 95.9]` (`R=30.9`) |
| **`battle_park`** | `39-0-1` \| **97.5%** `[87.1, 99.6]` (`R=28.5`) | `40-0-0` \| **100.0%** `[91.2, 100.0]` (`R=29.0`) | `96-0-4` \| **96.0%** `[90.2, 98.4]` (`R=27.9`) |
| **`battle_river`** | `30-0-10` \| **75.0%** `[59.8, 85.8]` (`R=27.1`) | `34-0-6` \| **85.0%** `[70.9, 92.9]` (`R=27.8`) | `84-0-16` \| **84.0%** `[75.6, 89.9]` (`R=27.6`) |

*Notable OOD25 outliers in Cycle 3 (`100g` each): `indoor_pools` jumped from `17.5% -> 67.5% -> 92.0%` (`92-0-8`), whereas short/split-path maps `the_rift` (`70.0% -> 40.0% -> 29.0%`), `mayan_temple` (`82.5% -> 55.0% -> 42.0%`), and `wizard_s_keep` (`90.0% -> 67.5% -> 61.0%`) regressed.*

---

## 3. Long-Map & OOD Long-Map Endgame Telemetry (BRF / GZ Bottleneck Check)

### 3a. Group Means Across Cycles

| Group | Cycle | WR% | `peak_42_brf` | `peak_30_plus` | `brf_40_plus` | `gz_per_game` | `ace_pct` | `smfc_per_game` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **In-Pool Long 4** (`vortex`, `mondrian`, `race_track`, `marsh`) | **C1** | **97.50%** | `0.000` | `1.156` | `0.000` | `0.000` | `1.88%` | `6.49` |
| **In-Pool Long 4** | **C2** | **88.75%** | `0.000` | `0.938` | `0.000` | `0.000` | `8.75%` | `6.01` |
| **In-Pool Long 4** | **C3** | **91.50%** | `0.000` | `0.425` | `0.000` | `0.000` | `7.50%` | `5.57` |
| **OOD Long 2** (`bloon_circles`, `battle_park`) | **C1** | **93.75%** | `0.000` | `1.012` | `0.000` | `0.000` | `2.50%` | `14.43` |
| **OOD Long 2** | **C2** | **96.88%** | `0.000` | `1.150` | `0.000` | `0.000` | `13.75%` | `12.00` |
| **OOD Long 2** | **C3** | **94.00%** | `0.000` | `0.390` | `0.000` | `0.000` | `8.00%` | `11.76` |

### 3b. Per-Map Breakdown at Cycle 3 (`main_c3`, `100g` per map)

| Map | Partition | `W-D-L` \| WR% | AvgR | `peak_42_brf` | `peak_30_plus` | `brf_40_plus` | `gz_per_game` | `ace_pct` | `smfc_per_game` |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vortex` | `TRAIN_R14` | `90-0-10` \| `90.0%` | `26.6` | `0.000` | `0.240` | `0.000` | `0.000` | `10.0%` | `6.67` |
| `mondrian` | `TRAIN_R14` | `94-0-6` \| `94.0%` | `26.9` | `0.000` | `0.530` | `0.000` | `0.000` | `13.0%` | `6.74` |
| `race_track` | `TRAIN_R14` | `96-0-4` \| `96.0%` | `21.8` | `0.000` | `0.620` | `0.000` | `0.000` | `1.0%` | `1.94` |
| `marsh` | `TRAIN_R14` | `86-0-14` \| `86.0%` | `25.1` | `0.000` | `0.310` | `0.000` | `0.000` | `6.0%` | `6.93` |
| `offside` | `TRAIN_R14` | `95-0-5` \| `95.0%` | `18.9` | `0.000` | `0.120` | `0.000` | `0.000` | `1.0%` | `0.48` |
| `bloon_circles` | `OOD25` | `92-0-8` \| `92.0%` | `30.9` | `0.000` | `0.350` | `0.000` | `0.000` | `9.0%` | `15.03` |
| `battle_park` | `OOD25` | `96-0-4` \| `96.0%` | `27.9` | `0.000` | `0.430` | `0.000` | `0.000` | `7.0%` | `8.48` |
| `battle_river` | `OOD25` | `84-0-16` \| `84.0%` | `27.6` | `0.000` | `0.270` | `0.000` | `0.000` | `6.0%` | `11.59` |

**Finding:** Even on R28–R32 endurance maps (`bloon_circles` `AvgR=30.9`, `battle_park` `AvgR=27.9`, `mondrian` `AvgR=26.9`), the policy solved late-game defense almost exclusively via **SMFC spam** (`6.7–15.0` SMFC/game) and never upgraded a `3-0` Republic to `4-0`/`4-2 BRF` (`0.000`) or an Ace to `0-4 GZ` (`0.000`).

---

## 4. Offside Retention & Full Farm Upgrade Breakdown

*Note on matched tiers: Cycles 1–2 ran `--tier fast` (`900g` pooled), while Cycle 3 ran `--tier full` (`9,800g` pooled). Both Cycle 3 `pooled_full_games` (`9,800g`) and matched `pooled_fast_subset` (`3,400g`) are reported below. Full reports: [cycle_1/eval_offside_fast.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_1/eval_offside_fast.md), [cycle_2/eval_offside_fast.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_2/eval_offside_fast.md), [cycle_3/eval_offside_full.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_3/eval_offside_full.md).*

### 4a. Combat & Macro Summary

| Cycle (Tier) | `DfaRef` `W-D-L` \| WR% | `R13Punisher` `W-D-L` \| WR% | `M4` V5 Gauntlet Mean (Worst, Max \|Skew\|) | `M3` V4 Farmers / Rushers | `EarlyFarm%` (<=R5) | `Max 2-0+/g` | `Peak 3-0+ \| R18+` | `AvgR` (`R18+%`/`R22+%`) |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| **C1** (`fast`, `900g`) | `96-0-4` \| **96.00%** `[90.2, 98.4]` | `94-0-6` \| **94.00%** `[87.5, 97.2]` | **85.00%** (`r17_s3_tempo_jugg` `58.0%`, `4.0pp`) | `40.0%` / `82.0%` | `99.9%` | `1.29` | `0.350` | `18.8` (`57%`/`21%`) |
| **C2** (`fast`, `900g`) | `93-0-7` \| **93.00%** `[86.2, 96.6]` | `92-0-8` \| **92.00%** `[85.0, 95.9]` | **79.00%** (`r17_s3_tempo_jugg` `50.0%`, `14.0pp`) | `37.0%` / `88.0%` | `99.9%` | `1.08` | `0.290` | `17.0` (`52%`/`11%`) |
| **C3** (`full`, `9,800g`) | `389-0-11` \| **97.25%** `[95.1, 98.5]` | `392-0-8` \| **98.00%** `[96.1, 99.0]` | **80.61%** (`r17_s3_tempo_jugg` `43.8%`, `8.5pp`) | `66.6%` / `91.1%` | `99.9%` | `1.23` | `0.032` | `16.9` (`56%`/`7%`) |
| **C3** (`fast_subset`, `3,400g`) | — | — | — | — | `100.0%` | `1.21` | `0.031` | `17.0` (`52%`/`16%`) |

*Cycle-3 `M2` 10-Bot Gauntlet: **`97.05%`** (`1941-0-59`, Wilson 95% CI `[96.2, 97.7]`, worst bot `Grandmaster` `91.0%`). Cycle-3 `M5` Late-Game Forks (`400g` each, mean `|skew|=3.5pp`): `v5_randlock_anchor` `56.75%` (`227-0-173`, `GZ=0.01`), `c3_t256_fork25` `79.00%` (`316-0-84`, `GZ=0.02`), `r16_s6_counter_b` `36.50%` (`146-0-254`, `GZ=0.01`); `Net New 4-2 BRF/g = 0.000` across all three.*

### 4b. Full Unrestricted Farm Upgrade Breakdown (`forbid_subbrf_farm_p2 = False`, Per-Game Means)

| Scope | `0-0->1-0` | `1-0->2-0` | `2-0->3-0` | `3-0->4-0` | Wasted `0-1/1-1` | Wasted `2-1/3-1` | Stranded `x-1%` | `VB x-2` (`0-2/2-2`) | `Bank x-3` (`0-3/2-3`) | `BIA x-4` (`0-4/2-4`) | `CollectBank` (Fill%) | `BRF 4-1` | `BRF 4-2` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| **C1 Pooled (`fast`, `900g`)** | `1.64` | `1.45` | `0.20` | `0.00` | `0.56` | `0.54` | `94.0%` | `0.07` | `0.001` | `0.00` | `0.00` (`N/A`) | `0.00` | `0.00` |
| **C2 Pooled (`fast`, `900g`)** | `1.15` | `1.11` | `0.15` | `0.00` | `0.34` | `0.42` | `89.7%` | `0.08` | `0.008` | `0.00` | `0.01` (`21%`) | `0.00` | `0.00` |
| **C3 Pooled (`full`, `9,800g`)** | `1.64` | `1.34` | `0.02` | `0.00` | `0.52` | `0.24` | `91.5%` | `0.07` | `0.003` | `0.00` | `0.00` (`21%`) | `0.00` | `0.00` |
| **C3 Matched (`fast_subset`, `3,400g`)** | `1.46` | `1.27` | `0.02` | `0.00` | `0.45` | `0.24` | `84.2%` | `0.11` | `0.007` | `0.00` | `0.001` (`21%`) | `0.00` | `0.00` |

*Under 100% unrestricted Farm Path-2 actions, `main_c1..c3` did NOT discover Bank (`0.001–0.008/g`, collected early at `21%` fill), BIA (`0.00/g`), or BRF (`0.00/g`), while continuing to leak `0.76–1.10/g` wasted `x-1` Farm P2 upgrades (`89.7%–94.0%` stranded at `x-1`).*

---

## 5. Known Pool Attackers on Offside (`100g` Mirrored Paired-Seed H2H)

### 5a. Cross-Cycle Progression (`Attacker WR% vs main_c{1,2,3}`)

| Pool Attacker | Role | C1 (`vs main_c1`) | C2 (`vs main_c2`) | C3 (`vs main_c3`) | C3 `W-D-L` | C3 Paired 95% CI | C3 Skew | C3 AvgR |
| :--- | :---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| **`farm_s18_counter`** | Anchor | `42.0%` | `77.0%` | **`91.00%`** | `91-0-9` | `[85.0, 97.0]` | `-2.00pp` | `26.4` |
| **`farm_s13_flagship`** | Anchor | `16.0%` | `72.0%` | **`88.00%`** | `88-0-12` | `[81.0, 94.0]` | `+4.00pp` | `26.3` |
| **`farm_s16_wB`** | Anchor | `43.0%` | `57.0%` | **`86.00%`** | `86-0-14` | `[80.0, 92.0]` | `+16.00pp` | `27.2` |
| **`offside_s14_jugg_defender`** | Anchor | `53.0%` | **`84.0%`** | **`80.00%`** | `80-0-20` | `[72.0, 88.0]` | `-12.00pp` | `17.9` |
| **`exp_main_c2`** | Promoted (C2) | — | `78.0%` | **`72.00%`** | `72-0-28` | `[63.0, 80.0]` | `+0.00pp` | `26.2` |
| **`exp_main_c3`** | Promoted (C3) | — | — | **`71.00%`** | `71-0-29` | `[61.0, 80.0]` | `+6.00pp` | `20.6` |
| `exp_league_c3` | Promoted (C3) | — | — | `65.00%` | `65-0-35` | `[55.0, 75.0]` | `+6.00pp` | `22.6` |
| `offside_s18_rush_defender` | Anchor | `47.5%` | `83.0%` | `64.00%` | `64-0-36` | `[54.0, 74.0]` | `+8.00pp` | `13.6` |
| `main_c1_snap` | Main Snap (C1) | `45.0%` | `52.0%` | `63.00%` | `63-0-37` | `[54.0, 72.0]` | `+2.00pp` | `26.6` |
| `exp_main_c1` | Promoted (C1) | **`67.0%`** | `68.0%` | `60.00%` | `60-0-40` | `[50.0, 69.0]` | `-12.00pp` | `24.7` |
| `exp_farm18_self` | Anchor | `53.0%` | `48.0%` | `58.00%` | `58-0-42` | `[48.0, 68.0]` | `+0.00pp` | `31.2` |
| `main_c3_snap` | Main Snap (C3) | — | — | `56.00%` | `56-0-44` | `[48.0, 65.0]` | `+12.00pp` | `25.0` |
| `main_c2_snap` | Main Snap (C2) | — | `55.0%` | `48.00%` | `48-0-52` | `[39.0, 57.0]` | `-4.00pp` | `23.3` |
| `exp_league_c2` | Promoted (C2) | — | `78.0%` | `47.50%` | `47-1-52` | `[37.5, 58.0]` | `-1.00pp` | `14.4` |
| `farm_s17_wB` | Anchor | `44.0%` | `53.0%` | `46.00%` | `46-0-54` | `[37.0, 55.0]` | `-16.00pp` | `30.3` |
| `exp_farm18_cross` | Anchor | `12.0%` | `7.0%` | `10.00%` | `10-0-90` | `[4.0, 16.0]` | `-8.00pp` | `17.9` |
| **Known Pool Max Attacker WR** | — | **`67.00%`** (`exp_main_c1`) | **`84.00%`** (`offside_s14_jugg_defender`) | **`91.00%`** (`farm_s18_counter`) | — | — | — | — |

Six known pool attackers exceeded `68.0%` against `main_c3.pt` on Offside (`farm_s18_counter` `91.0%`, `farm_s13_flagship` `88.0%`, `farm_s16_wB` `86.0%`, `offside_s14_jugg_defender` `80.0%`, `exp_main_c2` `72.0%`, `exp_main_c3` `71.0%`). Even `main_c1_snap` beat `main_c3` `63-0-37` (`63.0%`, CI `[54.0, 72.0]`), confirming non-transitive forgetting.

---

## 6. Cycle-3 3-Seed Best-Iterate Exploitability Audit (`evaluate_single_policy_verdict`)

All 3 fresh audit exploiters trained pure R1 (`fork_stages_json=""`, `400u`, `mode=28`, `league_frac=1.0` vs `main_c3.pt` across all 32 training slots) and were evaluated at `{u100, u200, u300, u400}` over `200g` mirrored paired-seed H2H across all 24 unique training maps:

| Seed (Init Checkpoint) | Iterate | `W-D-L` | Attacker WR% | Paired 95% CI | `seat_skew_pp` | `AvgR` | Best Iterate? |
| :--- | :---: | :---: | ---: | :---: | ---: | ---: | :---: |
| **`s1_main`** (`main_c3.pt`) | `u100` | `117-1-82` | `58.75%` | `[51.00, 66.25]` | `-0.50pp` | `22.1` | |
| **`s1_main`** | `u200` | `122-0-78` | `61.00%` | `[53.50, 68.00]` | `-8.00pp` | `18.5` | |
| **`s1_main`** | `u300` | `126-0-74` | `63.00%` | `[56.50, 69.50]` | `+12.00pp` | `19.8` | |
| **`s1_main`** | `u400` | `138-0-62` | **`69.00%`** | `[62.00, 75.50]` | `+6.00pp` | `18.0` | **Best (`69.00%`)** |
| **`s2_cross`** (`exp_farm18_cross`) | `u100` | `85-2-113` | `43.00%` | `[35.50, 50.50]` | `-3.00pp` | `18.7` | |
| **`s2_cross`** | `u200` | `135-4-61` | `68.50%` | `[61.25, 75.25]` | `+8.00pp` | `17.5` | |
| **`s2_cross`** | `u300` | `132-2-66` | `66.50%` | `[59.00, 73.75]` | `-5.00pp` | `17.0` | |
| **`s2_cross`** | `u400` | `143-2-55` | **`72.00%`** | `[65.00, 78.50]` | `-8.00pp` | `16.9` | **Best (`72.00%`)** |
| **`s3_rush`** (`offside_s18_rush_defender`) | `u100` | `150-0-50` | `75.00%` | `[68.00, 81.50]` | `-10.00pp` | `13.4` | |
| **`s3_rush`** | `u200` | `148-0-52` | `74.00%` | `[68.00, 80.00]` | `-8.00pp` | `13.7` | |
| **`s3_rush`** | `u300` | `156-0-44` | `78.00%` | `[71.50, 84.00]` | `-2.00pp` | `13.4` | |
| **`s3_rush`** | `u400` | `181-0-19` | **`90.50%`** | `[86.00, 94.50]` | `-5.00pp` | `13.4` | **Worst (`90.50%`)** |

### Verdict Summary (`evaluate_single_policy_verdict`, threshold = `68.0%`)
- **`known_pool_max_wr`:** **`91.00%`** (`farm_s18_counter`, `FAIL`)
- **`fresh_exploit_max_wr`:** **`90.50%`** (`s3_rush:u400`, `FAIL`; mean best-iterate = `77.17%`, min = `69.00%`)
- **`effective_worst_attacker_wr = max(known, fresh)`:** **`91.00%`** (`known_pool`: `farm_s18_counter`)
- **Final Honest Verdict:** **`FAIL`**

---

## 7. Promoted Exploiters & Pool State (`16/24`)

Promotion gate: `>= 53.0%` over `240g` mirrored paired-seed H2H across all 24 unique training maps against `main_c{c}`.

| Cycle | Exploiter | Init | 24-Map `240g` `W-D-L` | WR% | Paired 95% CI | `seat_skew_pp` | `AvgR` | Decision |
| :---: | :--- | :--- | :---: | ---: | :---: | ---: | ---: | :---: |
| C1 | `exp_main_c1` | `main_c1` | `171-0-69` | **71.25%** | `[65.42, 77.08]` | `+0.83pp` | `26.89` | **PROMOTED** |
| C1 | `exp_league_c1` | `exp_farm18_cross` | `121-0-119` | `50.42%` | `[43.75, 57.08]` | `-4.17pp` | `18.77` | skipped |
| C2 | `exp_main_c2` | `main_c2` | `182-4-54` | **76.67%** | `[71.04, 82.08]` | `+5.83pp` | `27.85` | **PROMOTED** |
| C2 | `exp_league_c2` | `offside_s18_rush_defender` | `133-1-106` | **55.63%** | `[48.96, 62.29]` | `+2.08pp` | `17.55` | **PROMOTED** |
| C3 | `exp_main_c3` | `main_c3` | `143-0-97` | **59.58%** | `[52.50, 66.25]` | `+19.17pp` | `20.47` | **PROMOTED** |
| C3 | `exp_league_c3` | `main_c3` | `150-0-90` | **62.50%** | `[56.25, 68.75]` | `+0.00pp` | `23.41` | **PROMOTED** |

Active pool at Cycle 3 completion: **`16 / 24`** (`8` immutable anchors + `3` main snaps `main_c1..c3_snap` + `5` promoted exploiters `exp_main_c1..c3`, `exp_league_c2..c3`; `0` evictions). Note `exp_main_c3` had a large `+19.17pp` seat skew on its 24-map gate.

---

## 8. Root-Cause Diagnosis

Inspecting [cycle_1/step_a_main_unified.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_1/step_a_main_unified.log), [cycle_2/step_a_main_unified.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_2/step_a_main_unified.log), and [cycle_3/step_a_main_unified.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_3/step_a_main_unified.log) exposes three exact structural root causes:

1. **Static Prior Misallocation + Multi-Map PFSP Dilution Caused Offside Catastrophic Forgetting:**
   - `compute_main_prior_weights()` statically placed `exp_farm18_cross` and `exp_farm18_self` into the `0.50` "hard" bucket regardless of measured threat. Thus `exp_farm18_cross` — which only scored `12% / 7% / 10%` on Offside — absorbed `33.3% / 25.0% / 16.7%` initial prior mass (`7,686 / 5,562 / 3,644` games in C1/C2/C3!).
   - Meanwhile, the actual deadliest Offside anchors (`farm_s18_counter` `91%`, `farm_s13_flagship` `88%`, `farm_s16_wB` `86%`, `offside_s14_jugg_defender` `80%`, `offside_s18_rush_defender` `64%`) started at only `3.1%` prior in Cycle 3 and were **starved down to `p=1.0%–1.4%`** (`n=70` for `farm_s16_wB`, `n=321` for `farm_s13_flagship`, `n=527` for `farm_s18_counter`, `n=0` for `farm_s17_wB` out of ~22,000 league games!). Why? Because Offside is only `5/32` (`15.6%`) of the map slots, so `main` beat those Offside-trained anchors on the other 23 maps (`ema ~ 58%–68%` pooled across 24 maps), fooling `nash_adapt` into thinking they were solved while `main` forgot how to beat them on Offside.
   - Similarly, `main_c1_snap` got only `p=1.4%` (`n=202`) in C3, allowing non-transitive drift (`main_c1_snap` beat `main_c3` `63-0-37`).

2. **Greedy R1–4 Farm Opening Exposed a Multi-Map R13 Rush Hole (`s3_rush = 90.5%` at `AvgR=13.4`):**
   - Across Cycles 1–3, `P(PlaceFarm | R1–4)` rose from `45.1% -> 57.9% -> 93.1%` (`EarlyFarm = 99.9%`). While `main_c3` crushed scripted `R13Punisher` (`98.0%`), a learned zero-farm multi-map rusher (`s3_rush`, initialized from `offside_s18_rush_defender`) immediately hit `75.0%` at `u100` and **`90.5%`** (`181-0-19`, `R=13.4`) at `u400` because `offside_s18_rush_defender` itself had been starved to `p=1.4%` (`n=962`) in Cycle 3!

3. **Pure On-Policy PPO Could Not Discover `$13k–$14k` Multi-Step BRF/GZ Chains Under Low Effective Fork Density:**
   - Because the 5-map BRF/GZ fork archive covered `13/32` (`40.6%`) of training env slots (`offside` + 4 long maps) under `--fork-match-map`, the effective global fork rate during U1–U350 was only `0.25 * 13/32 = 10.2%`, and annealed to `0%` over U351–U500.
   - Even during U1–U350 (`FkP=0.25`), `FP1(30->40) = 0`, `FP2(41/42) = 0/0`, and `Ace` placements peaked at `100` in C3 U100 before collapsing to `1` by U500 (`FkP=0.00`). With `0` initial probability on saving `$13.6k` for a `4-0 -> 4-2` BRF or `$14k+` for `0-4 GZ` (when SMFC costs a fraction and yields immediate defense), pure PPO without imitation/teacher bootstrapping or explicit late-game credit-assignment assistance never crossed the discovery barrier.

---

## 9. Concrete Next-Step Recommendations

### A. Cycle 4+ League Engineering (Before Running Further Cycles)
1. **Replace Static Prior Buckets with Measured Worst-Case Threat Weighting + Floor:**
   - Remove the hard-coded `S18_NASH_EXPLOITERS` `0.50` bucket in `compute_main_prior_weights()`. Compute prior weights directly from empirical worst-case attacker threat (`max(offside_wr, multimap_wr)` with a floor `>= 4%` per pool member so no anchor drops to `p=1%` / `n=0`).
   - Add **Offside-specific PFSP tracking** (or dedicate an Offside-only subset of league envs to Offside-hard attackers like `farm_s18_counter`, `farm_s13_flagship`, `farm_s16_wB`, `offside_s14_jugg_defender`) so multi-map averages cannot mask Offside collapse.
2. **Promote `s3_rush:u400` (`90.5%` multi-map R13 rusher) into the Active Pool Immediately:**
   - Do not discard the Cycle-3 audit exploiters! Promote `audit_s3_rush/latest.pt` (and optionally `audit_s2_cross/latest.pt`) into the Cycle-4 pool with high initial PFSP weight so `main_c4` directly inoculates against learned multi-map R13 rushes without sacrificing authentic farming.
3. **Warm-Start Decision for Cycle 4:**
   - Compare branching Cycle 4 from `main_c1.pt` (which retained `94.2%` `TRAIN_R14`, `90.6%` `OOD25`, `1.16` long-map Republics, and `67.0%` Offside pool max WR) vs continuing from `main_c3.pt` (better `OOD9` `90.2%` and `indoor_pools` `92%`) once the PFSP prior/floor bug is fixed.
4. **Breaking the 0-BRF / 0-GZ Discovery Barrier:**
   - Pure R18–R28 state-forking at `10.2%` effective rate is insufficient to bootstrap `4-2 BRF` / `0-4 GZ` from scratch when the policy's prior over those upgrade chains is ~0. To break the barrier cleanly without regressing combat:
     - Run a **short dedicated long-map R20–R28 macro curriculum** (higher fork prob on long maps + optional brief BC warm-seed from `DfaReferenceBot` / BRF-GZ teacher trajectories on R20–R28 long maps, followed by 100% pure-RL unmasked fine-tuning), OR
     - Verify whether `forbid_subbrf_farm_p2=False` stranded `x-1` noise (`91.5%`) is draining cash before `3-0 -> 4-0` can ever become affordable.

### B. Phase-2 Search A/B Readiness
- **Hold full Phase-2 Search deployment** until single-policy exploitability is reduced below `68%` (fixing the PFSP dilution bug first gives much larger, cheaper gains).
- However, a **targeted diagnostic A/B** of Phase-2 Search on `main_c1.pt` / `main_c3.pt` vs `s3_rush:u400` and on R22+ long maps (`bloon_circles` / `vortex`) would cheaply measure how much of the R13 rush defense and late-game macro gap search can already cover at inference time.

### C. `btdb_live/` Human Match Readiness
- **Verdict: NOT ready for competitive human matches yet.**
- While `main_c1..c3` already crush scripted bots (`97.25%` `DfaRef`, `98.0%` `R13Punisher`, `90.2%` `OOD9` / `90.6%` `OOD25` peak), any human player executing either (a) a disciplined R13 regen-rainbow/zebra rush (`s3_rush` = `90.5%` at `R=13.4`) or (b) standard `4-2 BRF` + `0-4 GZ` late-game macro (`farm_s18_counter` = `91.0%`, `0.00` BRF/GZ on `main_c3`) will exploit `main_c3.pt`.
- If an interim single-model checkpoint is needed for internal smoke-testing in `btdb_live/`, **`main_c1.pt`** is currently the stronger overall single policy (`94.2%` `TRAIN_R14`, `90.6%` `OOD25`, `85.0%` M4, `67.0%` pool max attacker WR, `1.16` long-map Republics), except on `indoor_pools` (`17.5%`).
