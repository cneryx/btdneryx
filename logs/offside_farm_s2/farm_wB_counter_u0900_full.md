# Offside-Only Farming Acceptance Report (`tier=full`)

- **Checkpoint:** `ckpt_u900` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s2\farm_wB_counter\ckpt_u900.pt`) | **Update:** `900` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0549` (rank **36/52**, range `[-0.090, +0.045]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `849.8s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`1/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 61.21% | >= 85.0% | **FAIL** |
| M1 Max 2-0+ Plantations/g | 0.411/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 2.118/g | >= 3.0/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 99.5% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`6/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 61.21% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.411/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.117 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 2.118/g | >= 2.5/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 99.5% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 98.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 88.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 64.38% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 44.24% | >= 45.0% | **FAIL** |
| M4 WR% \| Farmed (2-0+ >= 1) | 45.45% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 46.25% | >= 50.0% | **FAIL** |

### Tier-1 PASS Gate: **FAIL** (`8/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 61.21% | >= 75.0% | **FAIL** |
| M1 Farm% | 98.88% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.411/g | >= 1.8/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.117 | >= 0.7 | **FAIL** |
| M1 UpgFarmP1/g | 2.118/g | >= 3.5/g | **FAIL** |
| M1 Mean 1st 2-0 Round (R8+) | 15.47R | <= 8.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.006/g | >= 0.8/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 99.5% | >= 75.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 98.0% | >= 75.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 92.4% | >= 90.0% | **PASS** |
| M2 10-Bot Gauntlet Worst Bot WR% | 57.5% | >= 75.0% | **FAIL** |
| M3a True V4 Farmers Mean WR% | 78.54% | >= 65.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 83.19% | >= 60.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 44.24% | >= 50.0% | **FAIL** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 45.45% | >= 50.0% | **FAIL** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 6.33% | >= 65.0% | **FAIL** |
| M4 Max \|seat_skew_pp\| | 11.0pp | <= 8.0pp | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 46.25% | >= 55.0% | **FAIL** |
| M5 Fork vs c3_t256_fork25 WR% | 69.75% | >= 60.0% | **PASS** |
| M5 Mean \|seat_skew_pp\| | 2.17pp | <= 6.0pp | **PASS** |

### Tier-2 STRETCH Gate: **FAIL** (`4/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 61.21% | >= 85.0% | **FAIL** |
| M1 Max 2-0+ Plantations/g | 0.411/g | >= 2.2/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.117 | >= 0.8 | **FAIL** |
| M1 UpgFarmP1/g | 2.118/g | >= 4.5/g | **FAIL** |
| M1 Mean 1st 2-0 Round (R8+) | 15.47R | <= 7.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.006/g | >= 1.5/g | **FAIL** |
| M1 Peak 4-2 BRFs/g \| R22+ | 0.0/g | >= 0.5/g | **FAIL** |
| M1 Farm-Sell-to-Defend% | 62.78% | >= 40.0% | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.5% | >= 85.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 98.0% | >= 85.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 92.4% | >= 95.0% | **FAIL** |
| M3a True V4 Farmers Mean WR% | 78.54% | >= 80.0% | **FAIL** |
| M3b 0-Farm V4 Rushers Mean WR% | 83.19% | >= 75.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 44.24% | >= 60.0% | **FAIL** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 45.45% | >= 60.0% | **FAIL** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 6.33% | >= 80.0% | **FAIL** |
| M4 Worst Member WR% | 18.0% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 46.25% | >= 65.0% | **FAIL** |
| M5 Fork vs c3_t256_fork25 WR% | 69.75% | >= 75.0% | **FAIL** |
| M5 Fork vs r16_s6_counter_b (ref) WR% | 34.25% | >= 55.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 9800 | 61.2% | 98.9% | 0.41 | 0.117 | 2.12 | 15.47 | 16.24 | 0.01 | 0.00 | 62.8% (7163/11409) | 72.95% (n=7297) | 0.33 | 0.00 | 16.4 (60%/2%) |
| **M2_Bots** | 2800 | 70.9% | 100.0% | 0.88 | 0.208 | 4.32 | 15.50 | 16.29 | 0.01 | 0.00 | 53.4% (3196/5991) | 80.39% (n=2392) | 0.29 | 0.00 | 18.9 (96%/5%) |
| **M1_SelfPlay** | 200 | 97.0% | 100.0% | 0.76 | 0.192 | 3.54 | 15.63 | 16.70 | 0.01 | N/A | 76.8% (361/470) | 67.44% (n=295) | 1.04 | 0.00 | 18.9 (99%/0%) |
| **M3_V4** | 2800 | 91.1% | 98.9% | 0.41 | 0.148 | 1.75 | 15.35 | 16.04 | 0.01 | 0.00 | 76.6% (1774/2315) | 73.70% (n=3433) | 0.49 | 0.00 | 16.7 (65%/1%) |
| **M4_V5_Gauntlet** | 4000 | 31.7% | 98.0% | 0.07 | 0.028 | 0.76 | 15.70 | 16.83 | 0.00 | N/A | 69.6% (1832/2633) | 57.02% (n=1177) | 0.22 | 0.00 | 14.4 (29%/0%) |
| **M5_Forks** | 1200 | 0.0% | 89.2% | 2.35 | 1.688 | 0.67 | 20.73 | 20.44 | 0.83 | 0.05 | 65.6% (746/1137) | N/A | 2.76 | 0.01 | 25.1 (95%/73%) |

- **Self-Play Symmetry Canary (`200g`):** P0 `W-D-L=109-0-91` | P0=54.50% vs P1=45.50% | `seat_skew=+9.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 400 | `398-0-2` | **99.50%** | [98.2, 99.9] | [98.8, 100.0] | 100.0% | 1.41 | 0.401 | 19.3 | 99.8% |
| `R13Punisher (mode=32)` | 400 | `392-0-8` | **98.00%** | [96.1, 99.0] | [96.5, 99.2] | 100.0% | 0.81 | 0.232 | 17.8 | 84.5% |
| **10-Bot Gauntlet (Macro / Pooled)** | 2000 | `1848-0-152` | **92.40%** (92.40%) | [91.2, 93.5] | [91.2, 93.5] | 59.3% | 0.78 | 0.165 | 19.1 | 98.0% |

- **10-Bot Gauntlet Worst Bot:** `Grandmaster` (57.50%) | **Best Bot:** `HFI` (100.00%)
- **Per-Bot WR%:** `Grandmaster`=57.5%, `GreedyBot`=95.0%, `ProFarm`=83.5%, `FarmAllOut`=98.0%, `NFM`=98.5%, `HFI`=100.0%, `NFI`=99.5%, `TFW`=96.5%, `CBM`=99.0%, `NIV`=96.5%

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 400 | `352-0-48` | **88.00%** | [84.8, 91.0] | 90.5% / 85.5% | +5.0 | 99.5% | 0.35 | 100.0% | 17.6 |
| 3a Farmer | `v4_champ_v3` | 400 | `199-1-200` | **49.88%** | [44.5, 55.1] | 50.5% / 49.2% | +1.2 | 93.5% | 0.12 | 100.0% | 17.2 |
| 3a Farmer | `baked_W` | 400 | `391-0-9` | **97.75%** | [96.0, 99.2] | 98.0% / 97.5% | +0.5 | 99.5% | 1.28 | 100.0% | 18.0 |
| 3b Rusher | `c3_t128_fork25` | 400 | `257-1-142` | **64.38%** | [59.6, 69.0] | 65.2% / 63.5% | +1.8 | 60.8% | 0.06 | 100.0% | 13.6 |
| 3b Rusher | `c3_post_e2_cross_t128` | 400 | `374-0-26` | **93.50%** | [91.0, 95.8] | 92.5% / 94.5% | -2.0 | 100.0% | 0.21 | 100.0% | 16.5 |
| 3b Rusher | `s1_stage2_unlocked` | 400 | `354-0-46` | **88.50%** | [85.2, 91.5] | 86.0% / 91.0% | -5.0 | 91.2% | 0.48 | 100.0% | 17.1 |
| 3b Rusher | `c3_t256_fork25` | 400 | `345-1-54` | **86.38%** | [82.9, 89.8] | 85.0% / 87.8% | -2.8 | 93.0% | 0.39 | 100.0% | 16.7 |

- **3a True V4 Farmers Mean WR:** `78.54%` | **3b 0-Farm V4 Rushers Mean WR:** `83.19%` | **Mean |seat_skew|:** `2.61pp`

## M4. Offside 0-Farm V5 Gauntlet (10 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 400 | `345-1-54` | **86.38%** | [82.8, 89.5] | -0.8 | **55.6%** (9g) | 87.1% (391g) | 66.5% | 0.02 | 11.6 |
| `exp_r17a_cross` | 400 | `142-0-258` | **35.50%** | [30.5, 40.8] | +6.0 | **17.5%** (63g) | 38.9% (337g) | 9.0% | 0.16 | 16.7 |
| `r17_s4_jugg_macro` | 400 | `183-0-217` | **45.75%** | [41.0, 50.5] | +4.5 | **41.4%** (29g) | 46.1% (371g) | 21.2% | 0.08 | 14.0 |
| `r17_s2_jugg_def` | 400 | `273-0-127` | **68.25%** | [63.2, 73.0] | -1.5 | **41.2%** (17g) | 69.5% (383g) | 45.8% | 0.04 | 12.5 |
| `r17_s1_gen` | 400 | `72-0-328` | **18.00%** | [14.2, 22.0] | -2.0 | **38.9%** (18g) | 17.0% (382g) | 51.0% | 0.04 | 17.2 |
| `r17_s3_tempo_jugg` | 400 | `206-1-193` | **51.62%** | [46.6, 56.6] | +1.2 | **57.1%** (56g) | 50.7% (344g) | 8.2% | 0.16 | 14.8 |
| `exp_r16_self` | 400 | `79-0-321` | **19.75%** | [16.2, 23.5] | -0.5 | **60.0%** (5g) | 19.2% (395g) | 16.8% | 0.01 | 13.5 |
| `r16_s6_counter_b` | 400 | `106-1-293` | **26.62%** | [22.1, 31.1] | +0.8 | **66.7%** (3g) | 26.3% (397g) | 9.8% | 0.01 | 12.9 |
| `r16_s1_gen` | 400 | `114-0-286` | **28.50%** | [24.0, 33.0] | +11.0 | **40.0%** (15g) | 28.1% (385g) | 49.0% | 0.04 | 16.2 |
| `r14_s2_jugg` | 400 | `248-0-152` | **62.00%** | [57.2, 66.8] | +2.0 | **79.0%** (38g) | 60.2% (362g) | 40.0% | 0.10 | 14.7 |

- **M4 Mean WR:** **44.24%** (Worst: `r17_s1_gen` 18.00%) | **Max |seat_skew|:** `11.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **45.45%** `115-0-138` (253g, 6.3% of M4, Wilson 95% CI [39.4, 51.6])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 44.16% `1653-3-2091` (3747g, 93.7% of M4, Wilson 95% CI [42.6, 45.8])

## M5. Offside R16-R28 Late-Game Forks (`200` snaps = `100` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 400 | `185-0-215` | **46.25%** | [41.0, 51.5] | +0.5 | 3.23 | 0.03 | 0.005 | 25.4 | 62.0% |
| `c3_t256_fork25` (v4_spatial, primary) | 400 | `279-0-121` | **69.75%** | [65.8, 73.5] | +4.5 | 2.71 | 0.01 | 0.007 | 24.1 | 47.5% |
| `r16_s6_counter_b` (v5, reference) | 400 | `137-0-263` | **34.25%** | [29.8, 38.8] | -1.5 | 2.34 | 0.01 | 0.005 | 25.7 | 67.5% |

- **Strata:** `{'R16-18': 50, 'R19-21': 50, 'R22-24': 50, 'R25-28': 50}` | **Mean |seat_skew|:** `2.17pp`
