# Offside-Only Farming Acceptance Report (`tier=full`)

- **Checkpoint:** `ckpt_u1000` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s2\farm_s2_combat\ckpt_u1000.pt`) | **Update:** `1000` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0237` (rank **28/52**, range `[-0.080, +0.039]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `880.7s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.96% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.497/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 1.767/g | >= 3.0/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 92.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`6/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.96% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.497/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.364 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 1.767/g | >= 2.5/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 92.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 89.25% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 85.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 49.25% | >= 50.0% | **FAIL** |
| M4 V5 Gauntlet Mean WR% | 50.29% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 44.27% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock WR% | 75.5% | >= 50.0% | **PASS** |

### Tier-1 PASS Gate: **FAIL** (`10/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.96% | >= 75.0% | **PASS** |
| M1 Farm% | 99.98% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.497/g | >= 1.8/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.364 | >= 0.7 | **FAIL** |
| M1 UpgFarmP1/g | 1.767/g | >= 3.5/g | **FAIL** |
| M1 Mean 1st 2-0 Round (R8+) | 10.23R | <= 8.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.09/g | >= 0.8/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 92.0% | >= 75.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 89.25% | >= 75.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 84.9% | >= 90.0% | **FAIL** |
| M2 10-Bot Gauntlet Worst Bot WR% | 37.5% | >= 75.0% | **FAIL** |
| M3a True V4 Farmers Mean WR% | 75.25% | >= 65.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 71.75% | >= 60.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 50.29% | >= 50.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 44.27% | >= 50.0% | **FAIL** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 36.85% | >= 65.0% | **FAIL** |
| M4 Max \|seat_skew_pp\| | 8.75pp | <= 8.0pp | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 75.5% | >= 55.0% | **PASS** |
| M5 Fork vs c3_t256_fork25 WR% | 87.75% | >= 60.0% | **PASS** |
| M5 Mean \|seat_skew_pp\| | 2.17pp | <= 6.0pp | **PASS** |

### Tier-2 STRETCH Gate: **FAIL** (`7/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.96% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.497/g | >= 2.2/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.364 | >= 0.8 | **FAIL** |
| M1 UpgFarmP1/g | 1.767/g | >= 4.5/g | **FAIL** |
| M1 Mean 1st 2-0 Round (R8+) | 10.23R | <= 7.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.09/g | >= 1.5/g | **FAIL** |
| M1 Peak 4-2 BRFs/g \| R22+ | 0.0/g | >= 0.5/g | **FAIL** |
| M1 Farm-Sell-to-Defend% | 77.45% | >= 40.0% | **PASS** |
| M2 DfaRef (mode=26) WR% | 92.0% | >= 85.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 89.25% | >= 85.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 84.9% | >= 95.0% | **FAIL** |
| M3a True V4 Farmers Mean WR% | 75.25% | >= 80.0% | **FAIL** |
| M3b 0-Farm V4 Rushers Mean WR% | 71.75% | >= 75.0% | **FAIL** |
| M4 10-V5 Gauntlet Mean WR% | 50.29% | >= 60.0% | **FAIL** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 44.27% | >= 60.0% | **FAIL** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 36.85% | >= 80.0% | **FAIL** |
| M4 Worst Member WR% | 17.88% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 75.5% | >= 65.0% | **PASS** |
| M5 Fork vs c3_t256_fork25 WR% | 87.75% | >= 75.0% | **PASS** |
| M5 Fork vs r16_s6_counter_b (ref) WR% | 57.5% | >= 55.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 9800 | 100.0% | 100.0% | 0.50 | 0.364 | 1.77 | 10.23 | 12.81 | 0.09 | 0.00 | 77.5% (1786/2306) | 60.65% (n=16685) | 0.37 | 0.00 | 16.0 (54%/2%) |
| **M2_Bots** | 2800 | 100.0% | 100.0% | 0.78 | 0.459 | 2.53 | 10.36 | 12.32 | 0.13 | 0.00 | 78.0% (1112/1426) | 55.48% (n=5535) | 0.59 | 0.00 | 18.4 (88%/4%) |
| **M1_SelfPlay** | 200 | 100.0% | 100.0% | 0.52 | 0.460 | 1.65 | 9.46 | N/A | 0.01 | N/A | 76.7% (33/43) | 58.61% (n=350) | 1.05 | 0.00 | 18.9 (100%/0%) |
| **M3_V4** | 2800 | 100.0% | 100.0% | 0.40 | 0.283 | 1.50 | 10.04 | 13.83 | 0.10 | 0.00 | 69.9% (172/246) | 57.69% (n=4943) | 0.36 | 0.00 | 16.0 (43%/2%) |
| **M4_V5_Gauntlet** | 4000 | 99.9% | 100.0% | 0.37 | 0.351 | 1.42 | 10.25 | N/A | 0.01 | N/A | 79.4% (469/591) | 68.14% (n=5857) | 0.18 | 0.00 | 14.3 (35%/0%) |
| **M5_Forks** | 1200 | 0.0% | 85.1% | 2.35 | 2.350 | 0.08 | 20.70 | 20.43 | 0.87 | 0.07 | 77.4% (558/721) | N/A | 12.34 | 0.01 | 28.0 (94%/74%) |

- **Self-Play Symmetry Canary (`200g`):** P0 `W-D-L=97-5-98` | P0=49.75% vs P1=50.25% | `seat_skew=-0.50pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 400 | `368-0-32` | **92.00%** | [88.9, 94.3] | [89.2, 94.5] | 100.0% | 1.65 | 0.937 | 20.8 | 99.8% |
| `R13Punisher (mode=32)` | 400 | `357-0-43` | **89.25%** | [85.8, 91.9] | [86.0, 92.2] | 100.0% | 1.00 | 0.583 | 17.9 | 84.5% |
| **10-Bot Gauntlet (Macro / Pooled)** | 2000 | `1698-0-302` | **84.90%** (84.90%) | [83.3, 86.4] | [83.3, 86.4] | 100.0% | 0.56 | 0.338 | 18.0 | 86.1% |

- **10-Bot Gauntlet Worst Bot:** `Grandmaster` (37.50%) | **Best Bot:** `CBM` (98.50%)
- **Per-Bot WR%:** `Grandmaster`=37.5%, `GreedyBot`=78.0%, `ProFarm`=93.5%, `FarmAllOut`=97.0%, `NFM`=88.0%, `HFI`=93.0%, `NFI`=92.0%, `TFW`=73.5%, `CBM`=98.5%, `NIV`=98.0%

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 400 | `339-2-59` | **85.00%** | [81.2, 88.5] | 83.8% / 86.2% | -2.5 | 100.0% | 0.17 | 100.0% | 17.6 |
| 3a Farmer | `v4_champ_v3` | 400 | `184-18-198` | **48.25%** | [43.4, 53.1] | 50.0% / 46.5% | +3.5 | 99.8% | 0.46 | 100.0% | 16.5 |
| 3a Farmer | `baked_W` | 400 | `370-0-30` | **92.50%** | [89.8, 95.0] | 92.0% / 93.0% | -1.0 | 100.0% | 1.45 | 100.0% | 18.9 |
| 3b Rusher | `c3_t128_fork25` | 400 | `197-0-203` | **49.25%** | [44.8, 54.0] | 46.0% / 52.5% | -6.5 | 100.0% | 0.16 | 100.0% | 12.8 |
| 3b Rusher | `c3_post_e2_cross_t128` | 400 | `373-0-27` | **93.25%** | [90.8, 95.5] | 95.5% / 91.0% | +4.5 | 100.0% | 0.32 | 100.0% | 15.7 |
| 3b Rusher | `s1_stage2_unlocked` | 400 | `277-0-123` | **69.25%** | [64.8, 73.8] | 70.0% / 68.5% | +1.5 | 100.0% | 0.17 | 100.0% | 15.6 |
| 3b Rusher | `c3_t256_fork25` | 400 | `301-0-99` | **75.25%** | [71.2, 79.2] | 71.5% / 79.0% | -7.5 | 100.0% | 0.08 | 100.0% | 14.7 |

- **3a True V4 Farmers Mean WR:** `75.25%` | **3b 0-Farm V4 Rushers Mean WR:** `71.75%` | **Mean |seat_skew|:** `3.86pp`

## M4. Offside 0-Farm V5 Gauntlet (10 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 400 | `343-0-57` | **85.75%** | [82.2, 89.0] | -0.5 | **78.0%** (191g) | 92.8% (209g) | 100.0% | 0.48 | 11.8 |
| `exp_r17a_cross` | 400 | `75-0-325` | **18.75%** | [15.0, 22.8] | -2.5 | **25.4%** (59g) | 17.6% (341g) | 100.0% | 0.15 | 17.7 |
| `r17_s4_jugg_macro` | 400 | `245-5-150` | **61.88%** | [57.6, 66.4] | +8.8 | **54.7%** (225g) | 71.1% (175g) | 99.8% | 0.56 | 15.1 |
| `r17_s2_jugg_def` | 400 | `192-0-208` | **48.00%** | [43.0, 53.0] | -7.0 | **35.1%** (228g) | 65.1% (172g) | 100.0% | 0.57 | 13.1 |
| `r17_s1_gen` | 400 | `71-1-328` | **17.88%** | [14.1, 21.6] | -0.2 | **21.6%** (153g) | 15.6% (247g) | 100.0% | 0.38 | 17.1 |
| `r17_s3_tempo_jugg` | 400 | `298-0-102` | **74.50%** | [70.2, 78.8] | +8.0 | **59.0%** (117g) | 80.9% (283g) | 100.0% | 0.29 | 12.2 |
| `exp_r16_self` | 400 | `181-0-219` | **45.25%** | [40.2, 50.2] | +3.5 | **27.7%** (94g) | 50.6% (306g) | 99.8% | 0.23 | 13.7 |
| `r16_s6_counter_b` | 400 | `241-0-159` | **60.25%** | [55.5, 65.0] | +4.5 | **19.7%** (66g) | 68.3% (334g) | 100.0% | 0.17 | 12.2 |
| `r16_s1_gen` | 400 | `109-1-290` | **27.38%** | [23.2, 31.5] | +0.8 | **36.4%** (132g) | 22.9% (268g) | 100.0% | 0.33 | 16.6 |
| `r14_s2_jugg` | 400 | `252-2-146` | **63.25%** | [58.5, 67.9] | +7.5 | **46.2%** (209g) | 81.9% (191g) | 99.8% | 0.52 | 13.2 |

- **M4 Mean WR:** **50.29%** (Worst: `r17_s1_gen` 17.88%) | **Max |seat_skew|:** `8.75pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **44.27%** `650-5-819` (1474g, 36.9% of M4, Wilson 95% CI [41.8, 46.8])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 53.80% `1357-4-1165` (2526g, 63.1% of M4, Wilson 95% CI [51.9, 55.7])

## M5. Offside R16-R28 Late-Game Forks (`200` snaps = `100` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 400 | `301-2-97` | **75.50%** | [71.1, 79.8] | +0.0 | 13.66 | 0.01 | 0.020 | 28.5 | 68.8% |
| `c3_t256_fork25` (v4_spatial, primary) | 400 | `351-0-49` | **87.75%** | [84.0, 91.0] | -2.5 | 5.77 | 0.01 | 0.018 | 25.6 | 58.8% |
| `r16_s6_counter_b` (v5, reference) | 400 | `230-0-170` | **57.50%** | [52.2, 62.8] | +4.0 | 17.57 | 0.01 | 0.022 | 30.1 | 72.0% |

- **Strata:** `{'R16-18': 50, 'R19-21': 50, 'R22-24': 50, 'R25-28': 50}` | **Mean |seat_skew|:** `2.17pp`
