# Offside-Only Farming Acceptance Report (`tier=full`)

- **Checkpoint:** `ckpt_u750` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s6\farm_s6_anti_rush\ckpt_u750.pt`) | **Update:** `750` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0610` (rank **30/52**, range `[-0.149, +0.059]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `865.6s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 85.3% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.522/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.881/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **PASS** (`11/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 85.3% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.522/g | >= 1.5/g | **PASS** |
| M1 ConvRatio (anti-dummy) | 0.663 | >= 0.65 | **PASS** |
| M1 UpgFarmP1/g | 4.881/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 95.75% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 99.5% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 86.5% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 88.54% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 88.53% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 68.5% | >= 50.0% | **PASS** |

### Tier-1 PASS Gate: **FAIL** (`17/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 85.3% | >= 75.0% | **PASS** |
| M1 Farm% | 99.98% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.522/g | >= 1.8/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.663 | >= 0.7 | **FAIL** |
| M1 UpgFarmP1/g | 4.881/g | >= 3.5/g | **PASS** |
| M1 Mean 1st 2-0 Round (R8+) | 8.37R | <= 8.5R | **PASS** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.514/g | >= 0.8/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 75.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 95.75% | >= 75.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 98.35% | >= 90.0% | **PASS** |
| M2 10-Bot Gauntlet Worst Bot WR% | 95.0% | >= 75.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 98.83% | >= 65.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 93.94% | >= 60.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 88.54% | >= 50.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 88.53% | >= 50.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 99.97% | >= 65.0% | **PASS** |
| M4 Max \|seat_skew_pp\| | 5.5pp | <= 8.0pp | **PASS** |
| M5 Fork vs v5_randlock_anchor WR% | 68.5% | >= 55.0% | **PASS** |
| M5 Fork vs c3_t256_fork25 WR% | 87.0% | >= 60.0% | **PASS** |
| M5 Mean \|seat_skew_pp\| | 3.83pp | <= 6.0pp | **PASS** |

### Tier-2 STRETCH Gate: **FAIL** (`14/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 85.3% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.522/g | >= 2.2/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.663 | >= 0.8 | **FAIL** |
| M1 UpgFarmP1/g | 4.881/g | >= 4.5/g | **PASS** |
| M1 Mean 1st 2-0 Round (R8+) | 8.37R | <= 7.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.514/g | >= 1.5/g | **FAIL** |
| M1 Peak 4-2 BRFs/g \| R22+ | 0.0/g | >= 0.5/g | **FAIL** |
| M1 Farm-Sell-to-Defend% | 94.34% | >= 40.0% | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 85.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 95.75% | >= 85.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 98.35% | >= 95.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 98.83% | >= 80.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 93.94% | >= 75.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 88.54% | >= 60.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 88.53% | >= 60.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 99.97% | >= 80.0% | **PASS** |
| M4 Worst Member WR% | 77.5% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock_anchor WR% | 68.5% | >= 65.0% | **PASS** |
| M5 Fork vs c3_t256_fork25 WR% | 87.0% | >= 75.0% | **PASS** |
| M5 Fork vs r16_s6_counter_b (ref) WR% | 41.75% | >= 55.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 9800 | 85.3% | 100.0% | 1.52 | 0.663 | 4.88 | 8.37 | 14.50 | 0.51 | 0.00 | 94.3% (12141/12869) | 89.29% (n=6098) | 1.67 | 0.00 | 18.1 (76%/9%) |
| **M2_Bots** | 2800 | 80.4% | 100.0% | 1.69 | 0.593 | 5.79 | 8.24 | 12.72 | 0.53 | 0.00 | 87.2% (2982/3419) | 90.56% (n=2153) | 1.52 | 0.00 | 19.0 (87%/13%) |
| **M1_SelfPlay** | 200 | 99.0% | 100.0% | 1.91 | 0.610 | 6.75 | 7.63 | 15.44 | 0.77 | 0.00 | 98.2% (389/396) | 83.67% (n=213) | 9.97 | 0.00 | 26.1 (97%/70%) |
| **M3_V4** | 2800 | 72.7% | 100.0% | 1.33 | 0.607 | 4.38 | 8.85 | 15.42 | 0.43 | 0.00 | 96.6% (2551/2640) | 88.91% (n=1119) | 0.72 | 0.00 | 16.8 (71%/1%) |
| **M4_V5_Gauntlet** | 4000 | 96.9% | 100.0% | 1.52 | 0.754 | 4.50 | 8.17 | 15.44 | 0.54 | 0.00 | 97.0% (6219/6414) | 88.85% (n=2613) | 2.02 | 0.00 | 17.9 (70%/10%) |
| **M5_Forks** | 1200 | 0.0% | 85.5% | 2.35 | 2.344 | 0.08 | 20.71 | 20.43 | 0.86 | 0.06 | 91.7% (794/866) | N/A | 7.25 | 0.04 | 26.4 (92%/75%) |

- **Self-Play Symmetry Canary (`200g`):** P0 `W-D-L=91-0-109` | P0=45.50% vs P1=54.50% | `seat_skew=-9.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 400 | `392-0-8` | **98.00%** | [96.1, 99.0] | [96.5, 99.2] | 100.0% | 2.29 | 0.921 | 23.8 | 98.5% |
| `R13Punisher (mode=32)` | 400 | `383-0-17` | **95.75%** | [93.3, 97.3] | [93.5, 97.5] | 100.0% | 1.64 | 0.705 | 17.8 | 86.5% |
| **10-Bot Gauntlet (Macro / Pooled)** | 2000 | `1967-0-33` | **98.35%** (98.35%) | [97.7, 98.8] | [97.8, 98.9] | 72.5% | 1.57 | 0.505 | 18.3 | 84.5% |

- **10-Bot Gauntlet Worst Bot:** `NFM` (95.00%) | **Best Bot:** `ProFarm` (100.00%)
- **Per-Bot WR%:** `Grandmaster`=97.0%, `GreedyBot`=99.0%, `ProFarm`=100.0%, `FarmAllOut`=99.5%, `NFM`=95.0%, `HFI`=99.5%, `NFI`=97.5%, `TFW`=96.5%, `CBM`=100.0%, `NIV`=99.5%

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 400 | `398-0-2` | **99.50%** | [98.8, 100.0] | 99.0% / 100.0% | -1.0 | 47.2% | 1.21 | 100.0% | 17.6 |
| 3a Farmer | `v4_champ_v3` | 400 | `389-0-11` | **97.25%** | [95.5, 98.8] | 97.5% / 97.0% | +0.5 | 98.8% | 1.43 | 100.0% | 17.8 |
| 3a Farmer | `baked_W` | 400 | `399-0-1` | **99.75%** | [99.2, 100.0] | 99.5% / 100.0% | -0.5 | 100.0% | 1.92 | 100.0% | 16.6 |
| 3b Rusher | `c3_t128_fork25` | 400 | `346-0-54` | **86.50%** | [83.5, 89.5] | 85.0% / 88.0% | -3.0 | 48.0% | 1.04 | 100.0% | 14.3 |
| 3b Rusher | `c3_post_e2_cross_t128` | 400 | `376-0-24` | **94.00%** | [91.5, 96.2] | 93.5% / 94.5% | -1.0 | 93.5% | 1.07 | 100.0% | 15.9 |
| 3b Rusher | `s1_stage2_unlocked` | 400 | `389-0-11` | **97.25%** | [95.5, 98.8] | 97.5% / 97.0% | +0.5 | 61.8% | 1.29 | 100.0% | 17.7 |
| 3b Rusher | `c3_t256_fork25` | 400 | `392-0-8` | **98.00%** | [96.8, 99.2] | 97.5% / 98.5% | -1.0 | 59.5% | 1.34 | 100.0% | 17.7 |

- **3a True V4 Farmers Mean WR:** `98.83%` | **3b 0-Farm V4 Rushers Mean WR:** `93.94%` | **Mean |seat_skew|:** `1.07pp`

## M4. Offside 0-Farm V5 Gauntlet (10 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 400 | `356-0-44` | **89.00%** | [85.8, 92.0] | -5.0 | **89.0%** (400g) | N/A (0g) | 100.0% | 1.02 | 13.4 |
| `exp_r17a_cross` | 400 | `385-0-15` | **96.25%** | [94.2, 98.0] | +1.5 | **96.2%** (400g) | N/A (0g) | 93.8% | 1.92 | 18.7 |
| `r17_s4_jugg_macro` | 400 | `381-0-19` | **95.25%** | [93.0, 97.2] | -2.5 | **95.2%** (400g) | N/A (0g) | 96.5% | 1.43 | 17.7 |
| `r17_s2_jugg_def` | 400 | `353-0-47` | **88.25%** | [84.8, 91.5] | -5.5 | **88.2%** (400g) | N/A (0g) | 99.2% | 1.01 | 13.3 |
| `r17_s1_gen` | 400 | `355-0-45` | **88.75%** | [85.5, 91.8] | +3.5 | **88.8%** (400g) | N/A (0g) | 99.5% | 1.89 | 20.7 |
| `r17_s3_tempo_jugg` | 400 | `358-0-42` | **89.50%** | [86.8, 92.2] | +4.0 | **89.5%** (400g) | N/A (0g) | 91.2% | 1.94 | 23.5 |
| `exp_r16_self` | 400 | `358-0-42` | **89.50%** | [86.8, 92.2] | +5.0 | **89.5%** (400g) | N/A (0g) | 97.0% | 1.66 | 18.2 |
| `r16_s6_counter_b` | 400 | `312-0-88` | **78.00%** | [73.5, 82.2] | +3.0 | **78.0%** (400g) | N/A (0g) | 96.0% | 1.29 | 18.1 |
| `r16_s1_gen` | 400 | `373-1-26` | **93.38%** | [91.0, 95.6] | -3.2 | **93.4%** (399g) | 100.0% (1g) | 96.8% | 1.82 | 19.6 |
| `r14_s2_jugg` | 400 | `309-2-89` | **77.50%** | [73.2, 81.5] | +2.0 | **77.5%** (400g) | N/A (0g) | 98.8% | 1.27 | 16.4 |

- **M4 Mean WR:** **88.54%** (Worst: `r14_s2_jugg` 77.50%) | **Max |seat_skew|:** `5.50pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **88.53%** `3539-3-457` (3999g, 100.0% of M4, Wilson 95% CI [87.5, 89.5])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 100.00% `1-0-0` (1g, 0.0% of M4, Wilson 95% CI [20.6, 100.0])

## M5. Offside R16-R28 Late-Game Forks (`200` snaps = `100` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 400 | `274-0-126` | **68.50%** | [64.0, 73.0] | +3.0 | 8.10 | 0.04 | 0.010 | 27.0 | 68.5% |
| `c3_t256_fork25` (v4_spatial, primary) | 400 | `348-0-52` | **87.00%** | [83.5, 90.2] | +4.0 | 5.14 | 0.04 | 0.015 | 24.9 | 53.5% |
| `r16_s6_counter_b` (v5, reference) | 400 | `167-0-233` | **41.75%** | [36.8, 46.5] | +4.5 | 8.49 | 0.04 | 0.018 | 27.3 | 71.0% |

- **Strata:** `{'R16-18': 50, 'R19-21': 50, 'R22-24': 50, 'R25-28': 50}` | **Mean |seat_skew|:** `3.83pp`
