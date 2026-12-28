# Offside-Only Farming Acceptance Report (`tier=full`)

- **Checkpoint:** `ckpt_u1000` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s3\farm_s3_wB\ckpt_u1000.pt`) | **Update:** `1000` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0413` (rank **23/52**, range `[-0.133, +0.048]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `892.4s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 11.52% | >= 85.0% | **FAIL** |
| M1 Max 2-0+ Plantations/g | 1.088/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.738/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 97.75% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`8/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 11.52% | >= 60.0% | **FAIL** |
| M1 Max 2-0+ Plantations/g | 1.088/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.526 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 3.738/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 97.75% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 89.75% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 94.5% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 83.12% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 58.84% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 59.96% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 62.0% | >= 50.0% | **PASS** |

### Tier-1 PASS Gate: **FAIL** (`14/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 11.52% | >= 75.0% | **FAIL** |
| M1 Farm% | 99.86% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.088/g | >= 1.8/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.526 | >= 0.7 | **FAIL** |
| M1 UpgFarmP1/g | 3.738/g | >= 3.5/g | **PASS** |
| M1 Mean 1st 2-0 Round (R8+) | 11.91R | <= 8.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.272/g | >= 0.8/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 97.75% | >= 75.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 89.75% | >= 75.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 95.62% | >= 90.0% | **PASS** |
| M2 10-Bot Gauntlet Worst Bot WR% | 87.75% | >= 75.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 92.33% | >= 65.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 90.25% | >= 60.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 58.84% | >= 50.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 59.96% | >= 50.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 96.17% | >= 65.0% | **PASS** |
| M4 Max \|seat_skew_pp\| | 9.0pp | <= 8.0pp | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 62.0% | >= 55.0% | **PASS** |
| M5 Fork vs c3_t256_fork25 WR% | 87.25% | >= 60.0% | **PASS** |
| M5 Mean \|seat_skew_pp\| | 2.0pp | <= 6.0pp | **PASS** |

### Tier-2 STRETCH Gate: **FAIL** (`8/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 11.52% | >= 85.0% | **FAIL** |
| M1 Max 2-0+ Plantations/g | 1.088/g | >= 2.2/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.526 | >= 0.8 | **FAIL** |
| M1 UpgFarmP1/g | 3.738/g | >= 4.5/g | **FAIL** |
| M1 Mean 1st 2-0 Round (R8+) | 11.91R | <= 7.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.272/g | >= 1.5/g | **FAIL** |
| M1 Peak 4-2 BRFs/g \| R22+ | 0.0/g | >= 0.5/g | **FAIL** |
| M1 Farm-Sell-to-Defend% | 84.17% | >= 40.0% | **PASS** |
| M2 DfaRef (mode=26) WR% | 97.75% | >= 85.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 89.75% | >= 85.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 95.62% | >= 95.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 92.33% | >= 80.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 90.25% | >= 75.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 58.84% | >= 60.0% | **FAIL** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 59.96% | >= 60.0% | **FAIL** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 96.17% | >= 80.0% | **PASS** |
| M4 Worst Member WR% | 34.5% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 62.0% | >= 65.0% | **FAIL** |
| M5 Fork vs c3_t256_fork25 WR% | 87.25% | >= 75.0% | **PASS** |
| M5 Fork vs r16_s6_counter_b (ref) WR% | 40.25% | >= 55.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 9800 | 11.5% | 99.9% | 1.09 | 0.526 | 3.74 | 11.91 | 15.71 | 0.27 | 0.00 | 84.2% (8622/10244) | 90.39% (n=1188) | 0.94 | 0.00 | 17.4 (73%/2%) |
| **M2_Bots** | 2800 | 23.9% | 99.9% | 1.26 | 0.471 | 4.65 | 12.51 | 15.37 | 0.28 | 0.00 | 68.8% (2172/3156) | 92.75% (n=684) | 0.55 | 0.00 | 17.6 (74%/3%) |
| **M1_SelfPlay** | 200 | 1.0% | 100.0% | 1.43 | 0.487 | 4.70 | 13.48 | 16.71 | 0.16 | 0.00 | 91.0% (304/334) | 25.70% (n=6) | 2.19 | 0.00 | 19.1 (96%/2%) |
| **M3_V4** | 2800 | 15.8% | 99.6% | 0.77 | 0.395 | 2.90 | 12.72 | 14.54 | 0.22 | 0.00 | 92.4% (1688/1826) | 89.83% (n=479) | 0.74 | 0.00 | 16.5 (65%/1%) |
| **M4_V5_Gauntlet** | 4000 | 0.4% | 100.0% | 1.17 | 0.658 | 3.64 | 11.05 | 16.29 | 0.30 | 0.00 | 90.5% (4458/4928) | 40.01% (n=19) | 1.30 | 0.00 | 17.8 (78%/3%) |
| **M5_Forks** | 1200 | 0.0% | 85.8% | 2.35 | 2.350 | 0.06 | 20.77 | 20.43 | 0.84 | 0.06 | 89.5% (683/763) | N/A | 8.43 | 0.07 | 27.2 (94%/74%) |

- **Self-Play Symmetry Canary (`200g`):** P0 `W-D-L=103-1-96` | P0=51.75% vs P1=48.25% | `seat_skew=+3.50pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 400 | `391-0-9` | **97.75%** | [95.8, 98.8] | [96.2, 99.0] | 46.8% | 1.63 | 0.829 | 18.4 | 73.8% |
| `R13Punisher (mode=32)` | 400 | `359-0-41` | **89.75%** | [86.4, 92.3] | [86.8, 92.8] | 46.5% | 1.21 | 0.572 | 15.3 | 41.2% |
| **10-Bot Gauntlet (Macro / Pooled)** | 2000 | `1912-1-87` | **95.62%** (95.62%) | [94.6, 96.4] | [94.7, 96.5] | 14.8% | 1.20 | 0.379 | 17.9 | 80.0% |

- **10-Bot Gauntlet Worst Bot:** `NFM` (87.75%) | **Best Bot:** `FarmAllOut` (100.00%)
- **Per-Bot WR%:** `Grandmaster`=91.0%, `GreedyBot`=98.0%, `ProFarm`=97.0%, `FarmAllOut`=100.0%, `NFM`=87.8%, `HFI`=98.5%, `NFI`=90.0%, `TFW`=96.5%, `CBM`=99.5%, `NIV`=98.0%

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 400 | `378-0-22` | **94.50%** | [92.0, 96.8] | 95.5% / 93.5% | +2.0 | 17.5% | 0.88 | 100.0% | 17.8 |
| 3a Farmer | `v4_champ_v3` | 400 | `330-0-70` | **82.50%** | [78.5, 86.2] | 84.5% / 80.5% | +4.0 | 20.2% | 0.86 | 100.0% | 17.6 |
| 3a Farmer | `baked_W` | 400 | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | +0.0 | 42.5% | 1.27 | 100.0% | 14.5 |
| 3b Rusher | `c3_t128_fork25` | 400 | `332-1-67` | **83.12%** | [79.2, 86.8] | 81.0% / 85.2% | -4.2 | 0.8% | 0.35 | 100.0% | 14.6 |
| 3b Rusher | `c3_post_e2_cross_t128` | 400 | `388-0-12` | **97.00%** | [95.0, 98.5] | 98.0% / 96.0% | +2.0 | 16.0% | 0.29 | 100.0% | 15.8 |
| 3b Rusher | `s1_stage2_unlocked` | 400 | `366-0-34` | **91.50%** | [88.5, 94.2] | 92.5% / 90.5% | +2.0 | 3.5% | 0.89 | 100.0% | 17.7 |
| 3b Rusher | `c3_t256_fork25` | 400 | `357-1-42` | **89.38%** | [86.2, 92.2] | 89.8% / 89.0% | +0.8 | 9.8% | 0.86 | 100.0% | 17.5 |

- **3a True V4 Farmers Mean WR:** `92.33%` | **3b 0-Farm V4 Rushers Mean WR:** `90.25%` | **Mean |seat_skew|:** `2.14pp`

## M4. Offside 0-Farm V5 Gauntlet (10 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 400 | `304-0-96` | **76.00%** | [71.8, 80.2] | -2.0 | **77.5%** (383g) | 41.2% (17g) | 0.8% | 1.14 | 17.3 |
| `exp_r17a_cross` | 400 | `283-0-117` | **70.75%** | [66.2, 75.2] | +0.5 | **71.4%** (391g) | 44.4% (9g) | 0.5% | 1.52 | 18.6 |
| `r17_s4_jugg_macro` | 400 | `345-0-55` | **86.25%** | [82.8, 89.5] | +2.5 | **86.4%** (397g) | 66.7% (3g) | 0.5% | 1.03 | 18.0 |
| `r17_s2_jugg_def` | 400 | `219-1-180` | **54.87%** | [50.2, 59.5] | +4.8 | **55.6%** (377g) | 43.5% (23g) | 0.2% | 0.94 | 14.0 |
| `r17_s1_gen` | 400 | `138-0-262` | **34.50%** | [30.0, 39.2] | +9.0 | **34.5%** (374g) | 34.6% (26g) | 0.5% | 1.02 | 18.8 |
| `r17_s3_tempo_jugg` | 400 | `205-1-194` | **51.38%** | [46.4, 56.4] | +1.8 | **51.6%** (396g) | 25.0% (4g) | 1.0% | 1.61 | 20.6 |
| `exp_r16_self` | 400 | `209-2-189` | **52.50%** | [47.6, 57.4] | +6.0 | **57.0%** (367g) | 3.0% (33g) | 0.0% | 1.11 | 16.8 |
| `r16_s6_counter_b` | 400 | `146-0-254` | **36.50%** | [32.0, 41.0] | +0.0 | **38.0%** (376g) | 12.5% (24g) | 0.2% | 1.01 | 16.6 |
| `r16_s1_gen` | 400 | `138-1-261` | **34.62%** | [30.2, 39.1] | +4.8 | **33.8%** (389g) | 63.6% (11g) | 0.2% | 1.06 | 18.9 |
| `r14_s2_jugg` | 400 | `364-0-36` | **91.00%** | [88.2, 93.5] | +4.0 | **90.9%** (397g) | 100.0% (3g) | 0.2% | 1.23 | 18.0 |

- **M4 Mean WR:** **58.84%** (Worst: `r17_s1_gen` 34.50%) | **Max |seat_skew|:** `9.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **59.96%** `2304-5-1538` (3847g, 96.2% of M4, Wilson 95% CI [58.4, 61.5])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 30.72% `47-0-106` (153g, 3.8% of M4, Wilson 95% CI [24.0, 38.4])

## M5. Offside R16-R28 Late-Game Forks (`200` snaps = `100` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 400 | `248-0-152` | **62.00%** | [57.0, 66.8] | -1.0 | 9.29 | 0.07 | 0.010 | 27.7 | 70.0% |
| `c3_t256_fork25` (v4_spatial, primary) | 400 | `349-0-51` | **87.25%** | [83.8, 90.5] | +2.5 | 5.74 | 0.07 | 0.018 | 25.4 | 58.0% |
| `r16_s6_counter_b` (v5, reference) | 400 | `161-0-239` | **40.25%** | [35.8, 44.8] | +2.5 | 10.28 | 0.06 | 0.018 | 28.4 | 76.5% |

- **Strata:** `{'R16-18': 50, 'R19-21': 50, 'R22-24': 50, 'R25-28': 50}` | **Mean |seat_skew|:** `2.00pp`
