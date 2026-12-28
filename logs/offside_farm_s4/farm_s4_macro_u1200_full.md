# Offside-Only Farming Acceptance Report (`tier=full`)

- **Checkpoint:** `ckpt_u1200` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s4\farm_s4_macro\ckpt_u1200.pt`) | **Update:** `1200` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0332` (rank **19/52**, range `[-0.137, +0.065]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `847.6s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.57% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.474/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.923/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.75% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.57% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.474/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.472 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.923/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.75% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 98.5% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 98.75% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 85.5% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 57.75% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 57.95% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 51.25% | >= 50.0% | **PASS** |

### Tier-1 PASS Gate: **FAIL** (`15/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.57% | >= 75.0% | **PASS** |
| M1 Farm% | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.474/g | >= 1.8/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.472 | >= 0.7 | **FAIL** |
| M1 UpgFarmP1/g | 4.923/g | >= 3.5/g | **PASS** |
| M1 Mean 1st 2-0 Round (R8+) | 8.88R | <= 8.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.092/g | >= 0.8/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 98.75% | >= 75.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 98.5% | >= 75.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 98.15% | >= 90.0% | **PASS** |
| M2 10-Bot Gauntlet Worst Bot WR% | 95.5% | >= 75.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 96.67% | >= 65.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 92.62% | >= 60.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 57.75% | >= 50.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 57.95% | >= 50.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 99.0% | >= 65.0% | **PASS** |
| M4 Max \|seat_skew_pp\| | 8.0pp | <= 8.0pp | **PASS** |
| M5 Fork vs v5_randlock_anchor WR% | 51.25% | >= 55.0% | **FAIL** |
| M5 Fork vs c3_t256_fork25 WR% | 75.0% | >= 60.0% | **PASS** |
| M5 Mean \|seat_skew_pp\| | 3.75pp | <= 6.0pp | **PASS** |

### Tier-2 STRETCH Gate: **FAIL** (`10/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.57% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.474/g | >= 2.2/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.472 | >= 0.8 | **FAIL** |
| M1 UpgFarmP1/g | 4.923/g | >= 4.5/g | **PASS** |
| M1 Mean 1st 2-0 Round (R8+) | 8.88R | <= 7.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.092/g | >= 1.5/g | **FAIL** |
| M1 Peak 4-2 BRFs/g \| R22+ | 0.0/g | >= 0.5/g | **FAIL** |
| M1 Farm-Sell-to-Defend% | 83.52% | >= 40.0% | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.75% | >= 85.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 98.5% | >= 85.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 98.15% | >= 95.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 96.67% | >= 80.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 92.62% | >= 75.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 57.75% | >= 60.0% | **FAIL** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 57.95% | >= 60.0% | **FAIL** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 99.0% | >= 80.0% | **PASS** |
| M4 Worst Member WR% | 24.5% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 51.25% | >= 65.0% | **FAIL** |
| M5 Fork vs c3_t256_fork25 WR% | 75.0% | >= 75.0% | **PASS** |
| M5 Fork vs r16_s6_counter_b (ref) WR% | 33.12% | >= 55.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 9800 | 99.6% | 100.0% | 1.47 | 0.472 | 4.92 | 8.88 | 12.32 | 0.09 | 0.00 | 83.5% (13682/16382) | 98.36% (n=5914) | 0.59 | 0.00 | 17.5 (68%/5%) |
| **M2_Bots** | 2800 | 98.9% | 100.0% | 2.09 | 0.574 | 6.54 | 8.79 | 11.42 | 0.13 | 0.00 | 75.2% (2613/3474) | 98.54% (n=2222) | 0.51 | 0.00 | 19.6 (99%/15%) |
| **M1_SelfPlay** | 200 | 100.0% | 100.0% | 1.76 | 0.583 | 5.46 | 8.08 | 15.24 | 0.01 | 0.00 | 97.5% (507/520) | 94.72% (n=115) | 1.90 | 0.00 | 19.6 (100%/2%) |
| **M3_V4** | 2800 | 100.0% | 100.0% | 1.01 | 0.304 | 4.49 | 10.37 | 11.12 | 0.10 | 0.00 | 84.5% (2894/3425) | 98.99% (n=2697) | 0.55 | 0.00 | 17.3 (70%/1%) |
| **M4_V5_Gauntlet** | 4000 | 99.8% | 100.0% | 1.35 | 0.511 | 4.07 | 8.25 | 14.12 | 0.03 | 0.00 | 85.5% (7668/8963) | 96.42% (n=880) | 0.61 | 0.00 | 16.1 (43%/2%) |
| **M5_Forks** | 1200 | 0.0% | 88.2% | 2.36 | 2.109 | 0.65 | 20.80 | 20.46 | 0.84 | 0.06 | 74.7% (579/775) | N/A | 5.87 | 0.09 | 26.7 (94%/74%) |

- **Self-Play Symmetry Canary (`200g`):** P0 `W-D-L=95-4-101` | P0=48.50% vs P1=51.50% | `seat_skew=-3.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 400 | `395-0-5` | **98.75%** | [97.1, 99.5] | [97.5, 99.8] | 99.8% | 2.86 | 0.891 | 23.0 | 99.5% |
| `R13Punisher (mode=32)` | 400 | `394-0-6` | **98.50%** | [96.8, 99.3] | [97.2, 99.5] | 100.0% | 1.97 | 0.552 | 18.4 | 93.5% |
| **10-Bot Gauntlet (Macro / Pooled)** | 2000 | `1963-0-37` | **98.15%** (98.15%) | [97.5, 98.7] | [97.5, 98.7] | 98.5% | 1.96 | 0.515 | 19.2 | 99.5% |

- **10-Bot Gauntlet Worst Bot:** `Grandmaster` (95.50%) | **Best Bot:** `NFI` (100.00%)
- **Per-Bot WR%:** `Grandmaster`=95.5%, `GreedyBot`=97.0%, `ProFarm`=98.0%, `FarmAllOut`=96.5%, `NFM`=99.0%, `HFI`=99.0%, `NFI`=100.0%, `TFW`=99.0%, `CBM`=100.0%, `NIV`=97.5%

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 400 | `395-0-5` | **98.75%** | [97.8, 99.8] | 98.5% / 99.0% | -0.5 | 100.0% | 0.76 | 100.0% | 18.1 |
| 3a Farmer | `v4_champ_v3` | 400 | `365-0-35` | **91.25%** | [88.2, 94.0] | 92.0% / 90.5% | +1.5 | 100.0% | 1.05 | 100.0% | 17.5 |
| 3a Farmer | `baked_W` | 400 | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | +0.0 | 100.0% | 2.73 | 100.0% | 18.8 |
| 3b Rusher | `c3_t128_fork25` | 400 | `342-0-58` | **85.50%** | [82.0, 88.8] | 86.5% / 84.5% | +2.0 | 99.8% | 0.64 | 100.0% | 15.8 |
| 3b Rusher | `c3_post_e2_cross_t128` | 400 | `389-0-11` | **97.25%** | [95.5, 98.8] | 97.5% / 97.0% | +0.5 | 100.0% | 1.04 | 100.0% | 16.2 |
| 3b Rusher | `s1_stage2_unlocked` | 400 | `376-0-24` | **94.00%** | [91.5, 96.2] | 93.0% / 95.0% | -2.0 | 100.0% | 0.59 | 100.0% | 17.5 |
| 3b Rusher | `c3_t256_fork25` | 400 | `375-0-25` | **93.75%** | [91.2, 96.0] | 92.5% / 95.0% | -2.5 | 100.0% | 0.28 | 100.0% | 16.9 |

- **3a True V4 Farmers Mean WR:** `96.67%` | **3b 0-Farm V4 Rushers Mean WR:** `92.62%` | **Mean |seat_skew|:** `1.29pp`

## M4. Offside 0-Farm V5 Gauntlet (10 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 400 | `289-0-111` | **72.25%** | [68.0, 76.5] | +4.5 | **72.8%** (389g) | 54.5% (11g) | 100.0% | 1.31 | 14.6 |
| `exp_r17a_cross` | 400 | `309-0-91` | **77.25%** | [73.0, 81.2] | -2.5 | **77.1%** (398g) | 100.0% (2g) | 99.8% | 1.36 | 18.8 |
| `r17_s4_jugg_macro` | 400 | `258-0-142` | **64.50%** | [60.0, 69.0] | +8.0 | **64.7%** (399g) | 0.0% (1g) | 99.8% | 1.32 | 14.6 |
| `r17_s2_jugg_def` | 400 | `213-0-187` | **53.25%** | [48.0, 58.2] | +1.5 | **53.3%** (396g) | 50.0% (4g) | 100.0% | 1.14 | 13.7 |
| `r17_s1_gen` | 400 | `235-0-165` | **58.75%** | [54.0, 63.2] | +2.5 | **58.9%** (397g) | 33.3% (3g) | 99.8% | 1.46 | 17.1 |
| `r17_s3_tempo_jugg` | 400 | `257-0-143` | **64.25%** | [60.0, 68.8] | -2.5 | **64.2%** (400g) | N/A (0g) | 99.5% | 1.75 | 18.9 |
| `exp_r16_self` | 400 | `160-0-240` | **40.00%** | [35.0, 44.8] | -5.0 | **40.4%** (396g) | 0.0% (4g) | 100.0% | 1.19 | 15.4 |
| `r16_s6_counter_b` | 400 | `98-0-302` | **24.50%** | [20.2, 29.0] | +3.0 | **24.2%** (396g) | 50.0% (4g) | 99.5% | 1.09 | 14.8 |
| `r16_s1_gen` | 400 | `253-0-147` | **63.25%** | [58.8, 68.0] | +4.5 | **63.6%** (396g) | 25.0% (4g) | 99.8% | 1.48 | 17.7 |
| `r14_s2_jugg` | 400 | `238-0-162` | **59.50%** | [55.0, 63.8] | -2.0 | **60.3%** (393g) | 14.3% (7g) | 99.8% | 1.43 | 15.2 |

- **M4 Mean WR:** **57.75%** (Worst: `r16_s6_counter_b` 24.50%) | **Max |seat_skew|:** `8.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **57.95%** `2295-0-1665` (3960g, 99.0% of M4, Wilson 95% CI [56.4, 59.5])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 37.50% `15-0-25` (40g, 1.0% of M4, Wilson 95% CI [24.2, 53.0])

## M5. Offside R16-R28 Late-Game Forks (`200` snaps = `100` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 400 | `205-0-195` | **51.25%** | [45.8, 56.8] | -4.5 | 6.04 | 0.07 | 0.020 | 27.0 | 69.2% |
| `c3_t256_fork25` (v4_spatial, primary) | 400 | `300-0-100` | **75.00%** | [71.0, 79.0] | +1.0 | 4.31 | 0.07 | 0.015 | 24.9 | 54.0% |
| `r16_s6_counter_b` (v5, reference) | 400 | `132-1-267` | **33.12%** | [28.2, 38.1] | +5.8 | 7.24 | 0.12 | 0.018 | 28.2 | 72.2% |

- **Strata:** `{'R16-18': 50, 'R19-21': 50, 'R22-24': 50, 'R25-28': 50}` | **Mean |seat_skew|:** `3.75pp`
