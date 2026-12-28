# Offside-Only Farming Acceptance Report (`tier=full`)

- **Checkpoint:** `ckpt_u750` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s5\farm_s5_wB\ckpt_u750.pt`) | **Update:** `750` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0618` (rank **35/52**, range `[-0.134, +0.053]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `916.6s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 35.88% | >= 85.0% | **FAIL** |
| M1 Max 2-0+ Plantations/g | 1.262/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.891/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.5% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`8/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 35.88% | >= 60.0% | **FAIL** |
| M1 Max 2-0+ Plantations/g | 1.262/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.619 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 3.891/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.5% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 98.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 97.5% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 82.5% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 68.41% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 68.43% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 67.75% | >= 50.0% | **PASS** |

### Tier-1 PASS Gate: **FAIL** (`14/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 35.88% | >= 75.0% | **FAIL** |
| M1 Farm% | 99.71% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.262/g | >= 1.8/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.619 | >= 0.7 | **FAIL** |
| M1 UpgFarmP1/g | 3.891/g | >= 3.5/g | **PASS** |
| M1 Mean 1st 2-0 Round (R8+) | 10.4R | <= 8.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.332/g | >= 0.8/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 99.5% | >= 75.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 98.0% | >= 75.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 98.0% | >= 90.0% | **PASS** |
| M2 10-Bot Gauntlet Worst Bot WR% | 93.0% | >= 75.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 92.0% | >= 65.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 92.12% | >= 60.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 68.41% | >= 50.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 68.43% | >= 50.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 99.75% | >= 65.0% | **PASS** |
| M4 Max \|seat_skew_pp\| | 8.5pp | <= 8.0pp | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 67.75% | >= 55.0% | **PASS** |
| M5 Fork vs c3_t256_fork25 WR% | 83.25% | >= 60.0% | **PASS** |
| M5 Mean \|seat_skew_pp\| | 2.0pp | <= 6.0pp | **PASS** |

### Tier-2 STRETCH Gate: **FAIL** (`11/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 35.88% | >= 85.0% | **FAIL** |
| M1 Max 2-0+ Plantations/g | 1.262/g | >= 2.2/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.619 | >= 0.8 | **FAIL** |
| M1 UpgFarmP1/g | 3.891/g | >= 4.5/g | **FAIL** |
| M1 Mean 1st 2-0 Round (R8+) | 10.4R | <= 7.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.332/g | >= 1.5/g | **FAIL** |
| M1 Peak 4-2 BRFs/g \| R22+ | 0.0/g | >= 0.5/g | **FAIL** |
| M1 Farm-Sell-to-Defend% | 93.29% | >= 40.0% | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.5% | >= 85.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 98.0% | >= 85.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 98.0% | >= 95.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 92.0% | >= 80.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 92.12% | >= 75.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 68.41% | >= 60.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 68.43% | >= 60.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 99.75% | >= 80.0% | **PASS** |
| M4 Worst Member WR% | 20.0% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 67.75% | >= 65.0% | **PASS** |
| M5 Fork vs c3_t256_fork25 WR% | 83.25% | >= 75.0% | **PASS** |
| M5 Fork vs r16_s6_counter_b (ref) WR% | 39.0% | >= 55.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 9800 | 35.9% | 99.7% | 1.26 | 0.619 | 3.89 | 10.40 | 14.20 | 0.33 | 0.00 | 93.3% (9676/10372) | 95.12% (n=1041) | 1.60 | 0.00 | 18.0 (72%/9%) |
| **M2_Bots** | 2800 | 62.2% | 99.8% | 1.62 | 0.618 | 5.02 | 11.06 | 13.84 | 0.35 | 0.00 | 89.8% (2828/3148) | 96.16% (n=640) | 1.40 | 0.00 | 19.2 (95%/11%) |
| **M1_SelfPlay** | 200 | 7.0% | 100.0% | 1.77 | 0.587 | 5.88 | 8.99 | 15.81 | 0.11 | 0.00 | 84.2% (310/368) | N/A | 13.04 | 0.00 | 28.9 (100%/94%) |
| **M3_V4** | 2800 | 23.4% | 99.2% | 0.90 | 0.453 | 3.09 | 11.55 | 12.67 | 0.24 | 0.00 | 94.2% (1589/1686) | 93.59% (n=238) | 0.76 | 0.00 | 17.0 (74%/1%) |
| **M4_V5_Gauntlet** | 4000 | 27.6% | 100.0% | 1.24 | 0.739 | 3.56 | 9.43 | 15.31 | 0.42 | 0.00 | 95.7% (4949/5170) | 93.27% (n=163) | 1.76 | 0.00 | 17.4 (53%/9%) |
| **M5_Forks** | 1200 | 0.0% | 85.4% | 2.34 | 2.339 | 0.03 | 20.70 | 20.43 | 0.83 | 0.05 | 86.5% (723/836) | N/A | 7.91 | 0.05 | 26.7 (93%/77%) |

- **Self-Play Symmetry Canary (`200g`):** P0 `W-D-L=99-1-100` | P0=49.75% vs P1=50.25% | `seat_skew=-0.50pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 400 | `398-0-2` | **99.50%** | [98.2, 99.9] | [98.8, 100.0] | 99.5% | 2.02 | 0.981 | 22.3 | 99.5% |
| `R13Punisher (mode=32)` | 400 | `392-0-8` | **98.00%** | [96.1, 99.0] | [96.5, 99.2] | 99.2% | 1.83 | 0.741 | 18.1 | 87.8% |
| **10-Bot Gauntlet (Macro / Pooled)** | 2000 | `1960-0-40` | **98.00%** (98.00%) | [97.3, 98.5] | [97.4, 98.6] | 47.4% | 1.50 | 0.521 | 18.8 | 95.1% |

- **10-Bot Gauntlet Worst Bot:** `Grandmaster` (93.00%) | **Best Bot:** `ProFarm` (100.00%)
- **Per-Bot WR%:** `Grandmaster`=93.0%, `GreedyBot`=98.0%, `ProFarm`=100.0%, `FarmAllOut`=98.5%, `NFM`=98.0%, `HFI`=100.0%, `NFI`=98.5%, `TFW`=95.5%, `CBM`=100.0%, `NIV`=98.5%

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 400 | `390-0-10` | **97.50%** | [95.8, 99.0] | 96.5% / 98.5% | -2.0 | 0.5% | 0.88 | 100.0% | 17.4 |
| 3a Farmer | `v4_champ_v3` | 400 | `314-0-86` | **78.50%** | [74.2, 82.8] | 79.0% / 78.0% | +1.0 | 66.2% | 0.98 | 100.0% | 17.5 |
| 3a Farmer | `baked_W` | 400 | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | +0.0 | 94.2% | 1.91 | 100.0% | 17.5 |
| 3b Rusher | `c3_t128_fork25` | 400 | `330-0-70` | **82.50%** | [78.8, 86.0] | 86.0% / 79.0% | +7.0 | 0.0% | 0.72 | 100.0% | 16.4 |
| 3b Rusher | `c3_post_e2_cross_t128` | 400 | `376-0-24` | **94.00%** | [91.5, 96.2] | 94.5% / 93.5% | +1.0 | 2.2% | 0.09 | 100.0% | 14.8 |
| 3b Rusher | `s1_stage2_unlocked` | 400 | `385-0-15` | **96.25%** | [94.2, 98.0] | 95.5% / 97.0% | -1.5 | 0.0% | 0.91 | 100.0% | 17.8 |
| 3b Rusher | `c3_t256_fork25` | 400 | `383-0-17` | **95.75%** | [93.5, 97.8] | 96.0% / 95.5% | +0.5 | 0.2% | 0.80 | 100.0% | 17.9 |

- **3a True V4 Farmers Mean WR:** `92.00%` | **3b 0-Farm V4 Rushers Mean WR:** `92.12%` | **Mean |seat_skew|:** `1.86pp`

## M4. Offside 0-Farm V5 Gauntlet (10 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 400 | `325-0-75` | **81.25%** | [77.0, 85.2] | +6.5 | **81.4%** (398g) | 50.0% (2g) | 69.8% | 1.05 | 14.6 |
| `exp_r17a_cross` | 400 | `381-0-19` | **95.25%** | [93.0, 97.2] | +4.5 | **95.2%** (399g) | 100.0% (1g) | 2.2% | 1.56 | 18.9 |
| `r17_s4_jugg_macro` | 400 | `352-0-48` | **88.00%** | [85.0, 91.0] | -3.0 | **87.9%** (398g) | 100.0% (2g) | 6.8% | 1.08 | 15.5 |
| `r17_s2_jugg_def` | 400 | `339-0-61` | **84.75%** | [81.2, 88.0] | +1.5 | **84.8%** (400g) | N/A (0g) | 33.0% | 1.03 | 14.3 |
| `r17_s1_gen` | 400 | `216-1-183` | **54.12%** | [49.2, 58.9] | +5.2 | **54.1%** (398g) | 50.0% (2g) | 55.5% | 1.33 | 19.6 |
| `r17_s3_tempo_jugg` | 400 | `309-0-91` | **77.25%** | [73.2, 81.0] | +8.5 | **77.4%** (399g) | 0.0% (1g) | 28.0% | 1.81 | 23.6 |
| `exp_r16_self` | 400 | `145-0-255` | **36.25%** | [31.5, 41.0] | -4.5 | **36.2%** (400g) | N/A (0g) | 11.0% | 1.15 | 16.2 |
| `r16_s6_counter_b` | 400 | `80-0-320` | **20.00%** | [16.2, 23.8] | -1.0 | **20.1%** (399g) | 0.0% (1g) | 3.2% | 1.04 | 15.2 |
| `r16_s1_gen` | 400 | `246-0-154` | **61.50%** | [57.0, 66.0] | -1.0 | **61.5%** (400g) | N/A (0g) | 15.2% | 1.21 | 19.6 |
| `r14_s2_jugg` | 400 | `343-0-57` | **85.75%** | [82.5, 89.0] | -1.5 | **85.7%** (399g) | 100.0% (1g) | 51.8% | 1.16 | 16.6 |

- **M4 Mean WR:** **68.41%** (Worst: `r16_s6_counter_b` 20.00%) | **Max |seat_skew|:** `8.50pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **68.43%** `2730-1-1259` (3990g, 99.8% of M4, Wilson 95% CI [67.0, 69.9])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 60.00% `6-0-4` (10g, 0.2% of M4, Wilson 95% CI [31.3, 83.2])

## M5. Offside R16-R28 Late-Game Forks (`200` snaps = `100` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 400 | `271-0-129` | **67.75%** | [63.5, 72.0] | +1.5 | 8.55 | 0.04 | 0.010 | 27.2 | 68.5% |
| `c3_t256_fork25` (v4_spatial, primary) | 400 | `333-0-67` | **83.25%** | [78.8, 87.2] | -0.5 | 5.12 | 0.06 | 0.007 | 24.8 | 52.2% |
| `r16_s6_counter_b` (v5, reference) | 400 | `156-0-244` | **39.00%** | [34.5, 43.8] | -4.0 | 10.04 | 0.06 | 0.013 | 28.1 | 74.0% |

- **Strata:** `{'R16-18': 50, 'R19-21': 50, 'R22-24': 50, 'R25-28': 50}` | **Mean |seat_skew|:** `2.00pp`
