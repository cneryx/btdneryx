# Offside-Only Farming Acceptance Report (`tier=full`)

- **Checkpoint:** `ckpt_u750` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s6\farm_s6_wB\ckpt_u750.pt`) | **Update:** `750` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0596` (rank **29/52**, range `[-0.135, +0.064]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `801.0s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.9% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.674/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.896/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 97.25% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **PASS** (`11/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.9% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.674/g | >= 1.5/g | **PASS** |
| M1 ConvRatio (anti-dummy) | 0.68 | >= 0.65 | **PASS** |
| M1 UpgFarmP1/g | 4.896/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 97.25% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 96.75% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 99.75% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 96.5% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 82.49% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 82.48% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 54.62% | >= 50.0% | **PASS** |

### Tier-1 PASS Gate: **FAIL** (`16/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.9% | >= 75.0% | **PASS** |
| M1 Farm% | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.674/g | >= 1.8/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.68 | >= 0.7 | **FAIL** |
| M1 UpgFarmP1/g | 4.896/g | >= 3.5/g | **PASS** |
| M1 Mean 1st 2-0 Round (R8+) | 7.48R | <= 8.5R | **PASS** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.318/g | >= 0.8/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 97.25% | >= 75.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 96.75% | >= 75.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 99.45% | >= 90.0% | **PASS** |
| M2 10-Bot Gauntlet Worst Bot WR% | 97.5% | >= 75.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 99.08% | >= 65.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 96.81% | >= 60.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 82.49% | >= 50.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 82.48% | >= 50.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 99.97% | >= 65.0% | **PASS** |
| M4 Max \|seat_skew_pp\| | 8.0pp | <= 8.0pp | **PASS** |
| M5 Fork vs v5_randlock_anchor WR% | 54.62% | >= 55.0% | **FAIL** |
| M5 Fork vs c3_t256_fork25 WR% | 64.5% | >= 60.0% | **PASS** |
| M5 Mean \|seat_skew_pp\| | 3.42pp | <= 6.0pp | **PASS** |

### Tier-2 STRETCH Gate: **FAIL** (`12/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.9% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.674/g | >= 2.2/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.68 | >= 0.8 | **FAIL** |
| M1 UpgFarmP1/g | 4.896/g | >= 4.5/g | **PASS** |
| M1 Mean 1st 2-0 Round (R8+) | 7.48R | <= 7.5R | **PASS** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.318/g | >= 1.5/g | **FAIL** |
| M1 Peak 4-2 BRFs/g \| R22+ | 0.0/g | >= 0.5/g | **FAIL** |
| M1 Farm-Sell-to-Defend% | 95.33% | >= 40.0% | **PASS** |
| M2 DfaRef (mode=26) WR% | 97.25% | >= 85.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 96.75% | >= 85.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 99.45% | >= 95.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 99.08% | >= 80.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 96.81% | >= 75.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 82.49% | >= 60.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 82.48% | >= 60.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 99.97% | >= 80.0% | **PASS** |
| M4 Worst Member WR% | 42.0% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 54.62% | >= 65.0% | **FAIL** |
| M5 Fork vs c3_t256_fork25 WR% | 64.5% | >= 75.0% | **FAIL** |
| M5 Fork vs r16_s6_counter_b (ref) WR% | 31.25% | >= 55.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 9800 | 99.9% | 100.0% | 1.67 | 0.680 | 4.90 | 7.48 | 15.11 | 0.32 | 0.00 | 95.3% (13866/14546) | 74.33% (n=11882) | 1.56 | 0.00 | 18.0 (74%/9%) |
| **M2_Bots** | 2800 | 100.0% | 100.0% | 2.22 | 0.647 | 6.66 | 6.89 | 14.66 | 0.40 | 0.00 | 94.4% (3864/4095) | 88.45% (n=3161) | 1.54 | 0.00 | 19.4 (97%/13%) |
| **M1_SelfPlay** | 200 | 100.0% | 100.0% | 2.85 | 0.731 | 7.88 | 6.13 | 15.20 | 0.20 | 0.00 | 97.3% (573/589) | 80.89% (n=253) | 12.95 | 0.00 | 28.7 (100%/94%) |
| **M3_V4** | 2800 | 99.8% | 100.0% | 1.49 | 0.553 | 4.93 | 8.05 | 15.76 | 0.23 | 0.00 | 94.8% (3595/3791) | 83.17% (n=2467) | 0.85 | 0.00 | 17.3 (81%/1%) |
| **M4_V5_Gauntlet** | 4000 | 99.9% | 100.0% | 1.36 | 0.789 | 3.49 | 7.56 | 15.33 | 0.32 | 0.00 | 96.1% (5834/6071) | 62.98% (n=6001) | 1.49 | 0.00 | 17.1 (52%/6%) |
| **M5_Forks** | 1200 | 0.0% | 87.7% | 2.34 | 2.238 | 0.09 | 20.68 | 20.43 | 0.83 | 0.05 | 95.0% (841/885) | N/A | 5.58 | 0.04 | 24.8 (94%/73%) |

- **Self-Play Symmetry Canary (`200g`):** P0 `W-D-L=98-0-102` | P0=49.00% vs P1=51.00% | `seat_skew=-2.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 400 | `389-0-11` | **97.25%** | [95.1, 98.5] | [95.5, 98.8] | 100.0% | 3.04 | 0.899 | 23.8 | 98.2% |
| `R13Punisher (mode=32)` | 400 | `387-0-13` | **96.75%** | [94.5, 98.1] | [94.8, 98.2] | 100.0% | 1.43 | 0.525 | 18.3 | 93.2% |
| **10-Bot Gauntlet (Macro / Pooled)** | 2000 | `1989-0-11` | **99.45%** (99.45%) | [99.0, 99.7] | [99.1, 99.8] | 100.0% | 2.21 | 0.621 | 18.7 | 97.1% |

- **10-Bot Gauntlet Worst Bot:** `GreedyBot` (97.50%) | **Best Bot:** `ProFarm` (100.00%)
- **Per-Bot WR%:** `Grandmaster`=99.0%, `GreedyBot`=97.5%, `ProFarm`=100.0%, `FarmAllOut`=99.0%, `NFM`=99.5%, `HFI`=100.0%, `NFI`=100.0%, `TFW`=100.0%, `CBM`=100.0%, `NIV`=99.5%

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 400 | `399-0-1` | **99.75%** | [99.2, 100.0] | 99.5% / 100.0% | -0.5 | 99.8% | 1.28 | 100.0% | 17.5 |
| 3a Farmer | `v4_champ_v3` | 400 | `390-0-10` | **97.50%** | [95.8, 99.0] | 97.0% / 98.0% | -1.0 | 100.0% | 1.32 | 100.0% | 17.9 |
| 3a Farmer | `baked_W` | 400 | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | +0.0 | 100.0% | 2.29 | 100.0% | 16.5 |
| 3b Rusher | `c3_t128_fork25` | 400 | `386-0-14` | **96.50%** | [94.5, 98.2] | 96.0% / 97.0% | -1.0 | 100.0% | 1.45 | 100.0% | 16.5 |
| 3b Rusher | `c3_post_e2_cross_t128` | 400 | `390-0-10` | **97.50%** | [96.0, 99.0] | 97.0% / 98.0% | -1.0 | 100.0% | 1.12 | 100.0% | 16.7 |
| 3b Rusher | `s1_stage2_unlocked` | 400 | `385-0-15` | **96.25%** | [94.2, 98.0] | 95.5% / 97.0% | -1.5 | 99.5% | 1.45 | 100.0% | 17.9 |
| 3b Rusher | `c3_t256_fork25` | 400 | `388-0-12` | **97.00%** | [95.2, 98.5] | 98.0% / 96.0% | +2.0 | 99.0% | 1.49 | 100.0% | 18.0 |

- **3a True V4 Farmers Mean WR:** `99.08%` | **3b 0-Farm V4 Rushers Mean WR:** `96.81%` | **Mean |seat_skew|:** `1.00pp`

## M4. Offside 0-Farm V5 Gauntlet (10 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 400 | `399-0-1` | **99.75%** | [99.2, 100.0] | -0.5 | **99.8%** (400g) | N/A (0g) | 100.0% | 1.00 | 14.0 |
| `exp_r17a_cross` | 400 | `359-0-41` | **89.75%** | [86.8, 92.8] | +1.5 | **89.8%** (400g) | N/A (0g) | 100.0% | 1.77 | 18.2 |
| `r17_s4_jugg_macro` | 400 | `394-0-6` | **98.50%** | [97.2, 99.5] | +0.0 | **98.5%** (399g) | 100.0% (1g) | 100.0% | 1.00 | 14.1 |
| `r17_s2_jugg_def` | 400 | `396-0-4` | **99.00%** | [98.0, 99.8] | +1.0 | **99.0%** (400g) | N/A (0g) | 100.0% | 1.00 | 13.9 |
| `r17_s1_gen` | 400 | `231-1-168` | **57.88%** | [53.1, 62.5] | -1.2 | **57.9%** (400g) | N/A (0g) | 100.0% | 1.81 | 19.4 |
| `r17_s3_tempo_jugg` | 400 | `168-0-232` | **42.00%** | [37.5, 46.5] | +8.0 | **42.0%** (400g) | N/A (0g) | 100.0% | 1.83 | 22.1 |
| `exp_r16_self` | 400 | `308-0-92` | **77.00%** | [72.8, 81.0] | -1.0 | **77.0%** (400g) | N/A (0g) | 100.0% | 1.04 | 17.7 |
| `r16_s6_counter_b` | 400 | `331-0-69` | **82.75%** | [79.0, 86.2] | +1.5 | **82.8%** (400g) | N/A (0g) | 99.5% | 1.26 | 16.8 |
| `r16_s1_gen` | 400 | `319-2-79` | **80.00%** | [76.1, 83.5] | +1.5 | **80.0%** (400g) | N/A (0g) | 100.0% | 1.92 | 19.7 |
| `r14_s2_jugg` | 400 | `393-0-7` | **98.25%** | [96.8, 99.5] | -0.5 | **98.2%** (400g) | N/A (0g) | 99.8% | 1.00 | 15.1 |

- **M4 Mean WR:** **82.49%** (Worst: `r17_s3_tempo_jugg` 42.00%) | **Max |seat_skew|:** `8.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **82.48%** `3297-3-699` (3999g, 100.0% of M4, Wilson 95% CI [81.3, 83.6])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 100.00% `1-0-0` (1g, 0.0% of M4, Wilson 95% CI [20.6, 100.0])

## M5. Offside R16-R28 Late-Game Forks (`200` snaps = `100` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 400 | `218-1-181` | **54.62%** | [49.8, 59.5] | -4.8 | 5.78 | 0.04 | 0.003 | 25.1 | 56.0% |
| `c3_t256_fork25` (v4_spatial, primary) | 400 | `258-0-142` | **64.50%** | [59.2, 69.5] | +3.0 | 4.14 | 0.03 | 0.005 | 23.7 | 48.0% |
| `r16_s6_counter_b` (v5, reference) | 400 | `124-2-274` | **31.25%** | [27.0, 35.5] | +2.5 | 6.82 | 0.05 | 0.005 | 25.6 | 63.5% |

- **Strata:** `{'R16-18': 50, 'R19-21': 50, 'R22-24': 50, 'R25-28': 50}` | **Mean |seat_skew|:** `3.42pp`
