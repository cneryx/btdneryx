# Offside-Only Farming Acceptance Report (`tier=full`)

- **Checkpoint:** `ckpt_u750` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s5\farm_s5_aggro_tempo\ckpt_u750.pt`) | **Update:** `750` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0481` (rank **25/52**, range `[-0.139, +0.054]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `910.6s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 89.28% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.681/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 5.04/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.5% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`10/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 89.28% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.681/g | >= 1.5/g | **PASS** |
| M1 ConvRatio (anti-dummy) | 0.629 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 5.04/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.5% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 97.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 98.75% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 63.5% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 68.62% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 68.64% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 70.0% | >= 50.0% | **PASS** |

### Tier-1 PASS Gate: **FAIL** (`16/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 89.28% | >= 75.0% | **PASS** |
| M1 Farm% | 99.99% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.681/g | >= 1.8/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.629 | >= 0.7 | **FAIL** |
| M1 UpgFarmP1/g | 5.04/g | >= 3.5/g | **PASS** |
| M1 Mean 1st 2-0 Round (R8+) | 8.77R | <= 8.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.393/g | >= 0.8/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 99.5% | >= 75.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 97.0% | >= 75.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 97.55% | >= 90.0% | **PASS** |
| M2 10-Bot Gauntlet Worst Bot WR% | 90.5% | >= 75.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 92.0% | >= 65.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 87.06% | >= 60.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 68.62% | >= 50.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 68.64% | >= 50.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 99.9% | >= 65.0% | **PASS** |
| M4 Max \|seat_skew_pp\| | 6.0pp | <= 8.0pp | **PASS** |
| M5 Fork vs v5_randlock_anchor WR% | 70.0% | >= 55.0% | **PASS** |
| M5 Fork vs c3_t256_fork25 WR% | 89.75% | >= 60.0% | **PASS** |
| M5 Mean \|seat_skew_pp\| | 1.67pp | <= 6.0pp | **PASS** |

### Tier-2 STRETCH Gate: **FAIL** (`13/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 89.28% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.681/g | >= 2.2/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.629 | >= 0.8 | **FAIL** |
| M1 UpgFarmP1/g | 5.04/g | >= 4.5/g | **PASS** |
| M1 Mean 1st 2-0 Round (R8+) | 8.77R | <= 7.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.393/g | >= 1.5/g | **FAIL** |
| M1 Peak 4-2 BRFs/g \| R22+ | 0.0/g | >= 0.5/g | **FAIL** |
| M1 Farm-Sell-to-Defend% | 91.0% | >= 40.0% | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.5% | >= 85.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 97.0% | >= 85.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 97.55% | >= 95.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 92.0% | >= 80.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 87.06% | >= 75.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 68.62% | >= 60.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 68.64% | >= 60.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 99.9% | >= 80.0% | **PASS** |
| M4 Worst Member WR% | 41.0% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 70.0% | >= 65.0% | **PASS** |
| M5 Fork vs c3_t256_fork25 WR% | 89.75% | >= 75.0% | **PASS** |
| M5 Fork vs r16_s6_counter_b (ref) WR% | 41.25% | >= 55.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 9800 | 89.3% | 100.0% | 1.68 | 0.629 | 5.04 | 8.77 | 14.58 | 0.39 | 0.00 | 91.0% (14150/15550) | 95.74% (n=4553) | 1.57 | 0.00 | 18.0 (74%/10%) |
| **M2_Bots** | 2800 | 86.7% | 100.0% | 2.12 | 0.622 | 6.56 | 8.28 | 13.37 | 0.46 | 0.00 | 85.6% (3946/4609) | 96.12% (n=2044) | 1.68 | 0.00 | 19.3 (94%/15%) |
| **M1_SelfPlay** | 200 | 100.0% | 100.0% | 2.27 | 0.614 | 7.17 | 6.60 | 15.58 | 0.31 | 0.00 | 92.3% (456/494) | 96.76% (n=196) | 8.94 | 0.00 | 25.2 (96%/71%) |
| **M3_V4** | 2800 | 81.3% | 100.0% | 1.43 | 0.523 | 4.54 | 10.18 | 15.37 | 0.30 | 0.00 | 94.7% (3239/3422) | 96.70% (n=1204) | 0.93 | 0.00 | 17.1 (74%/3%) |
| **M4_V5_Gauntlet** | 4000 | 96.1% | 100.0% | 1.52 | 0.708 | 4.22 | 8.37 | 15.40 | 0.40 | 0.00 | 92.7% (6509/7025) | 93.83% (n=1109) | 1.58 | 0.00 | 17.4 (59%/8%) |
| **M5_Forks** | 1200 | 0.0% | 85.5% | 2.35 | 2.344 | 0.08 | 20.74 | 20.43 | 0.85 | 0.07 | 84.5% (702/831) | N/A | 8.80 | 0.09 | 27.6 (94%/75%) |

- **Self-Play Symmetry Canary (`200g`):** P0 `W-D-L=107-0-93` | P0=53.50% vs P1=46.50% | `seat_skew=+7.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 400 | `398-0-2` | **99.50%** | [98.2, 99.9] | [98.8, 100.0] | 100.0% | 2.85 | 0.932 | 22.5 | 95.2% |
| `R13Punisher (mode=32)` | 400 | `388-0-12` | **97.00%** | [94.8, 98.3] | [95.2, 98.5] | 100.0% | 1.95 | 0.621 | 18.8 | 87.5% |
| **10-Bot Gauntlet (Macro / Pooled)** | 2000 | `1951-0-49` | **97.55%** (97.55%) | [96.8, 98.1] | [96.8, 98.2] | 81.4% | 2.00 | 0.560 | 18.8 | 94.8% |

- **10-Bot Gauntlet Worst Bot:** `Grandmaster` (90.50%) | **Best Bot:** `HFI` (100.00%)
- **Per-Bot WR%:** `Grandmaster`=90.5%, `GreedyBot`=98.5%, `ProFarm`=99.0%, `FarmAllOut`=99.0%, `NFM`=98.5%, `HFI`=100.0%, `NFI`=98.0%, `TFW`=93.0%, `CBM`=100.0%, `NIV`=99.0%

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 400 | `395-0-5` | **98.75%** | [97.5, 99.8] | 99.0% / 98.5% | +0.5 | 73.0% | 1.62 | 100.0% | 17.9 |
| 3a Farmer | `v4_champ_v3` | 400 | `308-2-90` | **77.25%** | [73.0, 81.4] | 76.5% / 78.0% | -1.5 | 100.0% | 1.40 | 100.0% | 18.0 |
| 3a Farmer | `baked_W` | 400 | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | +0.0 | 98.5% | 2.48 | 100.0% | 18.2 |
| 3b Rusher | `c3_t128_fork25` | 400 | `254-0-146` | **63.50%** | [58.5, 68.2] | 66.0% / 61.0% | +5.0 | 87.8% | 0.71 | 100.0% | 14.3 |
| 3b Rusher | `c3_post_e2_cross_t128` | 400 | `369-0-31` | **92.25%** | [89.2, 95.0] | 90.5% / 94.0% | -3.5 | 73.5% | 0.72 | 100.0% | 15.5 |
| 3b Rusher | `s1_stage2_unlocked` | 400 | `385-0-15` | **96.25%** | [94.2, 98.0] | 97.0% / 95.5% | +1.5 | 61.5% | 1.55 | 100.0% | 17.8 |
| 3b Rusher | `c3_t256_fork25` | 400 | `385-0-15` | **96.25%** | [94.2, 98.0] | 96.0% / 96.5% | -0.5 | 75.0% | 1.56 | 100.0% | 17.9 |

- **3a True V4 Farmers Mean WR:** `92.00%` | **3b 0-Farm V4 Rushers Mean WR:** `87.06%` | **Mean |seat_skew|:** `1.79pp`

## M4. Offside 0-Farm V5 Gauntlet (10 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 400 | `327-0-73` | **81.75%** | [78.5, 85.0] | -4.5 | **81.8%** (400g) | N/A (0g) | 100.0% | 1.04 | 14.2 |
| `exp_r17a_cross` | 400 | `385-0-15` | **96.25%** | [94.2, 98.0] | -2.5 | **96.2%** (400g) | N/A (0g) | 93.5% | 2.09 | 18.8 |
| `r17_s4_jugg_macro` | 400 | `335-0-65` | **83.75%** | [80.2, 87.2] | +4.5 | **83.7%** (399g) | 100.0% (1g) | 92.5% | 1.32 | 16.2 |
| `r17_s2_jugg_def` | 400 | `286-0-114` | **71.50%** | [67.2, 75.5] | +5.0 | **71.4%** (399g) | 100.0% (1g) | 99.5% | 1.02 | 13.9 |
| `r17_s1_gen` | 400 | `168-0-232` | **42.00%** | [37.0, 46.8] | +6.0 | **42.0%** (400g) | N/A (0g) | 99.5% | 1.86 | 18.9 |
| `r17_s3_tempo_jugg` | 400 | `318-0-82` | **79.50%** | [75.5, 83.2] | +0.0 | **79.5%** (400g) | N/A (0g) | 97.2% | 2.05 | 23.0 |
| `exp_r16_self` | 400 | `216-0-184` | **54.00%** | [49.2, 58.8] | -1.0 | **54.0%** (400g) | N/A (0g) | 97.0% | 1.45 | 17.1 |
| `r16_s6_counter_b` | 400 | `164-0-236` | **41.00%** | [36.2, 46.0] | -2.0 | **41.2%** (398g) | 0.0% (2g) | 87.8% | 1.28 | 16.7 |
| `r16_s1_gen` | 400 | `220-1-179` | **55.12%** | [50.2, 59.6] | +1.8 | **55.1%** (400g) | N/A (0g) | 99.0% | 1.82 | 19.1 |
| `r14_s2_jugg` | 400 | `325-1-74` | **81.38%** | [77.2, 85.4] | -0.2 | **81.4%** (400g) | N/A (0g) | 95.0% | 1.27 | 16.6 |

- **M4 Mean WR:** **68.62%** (Worst: `r16_s6_counter_b` 41.00%) | **Max |seat_skew|:** `6.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **68.64%** `2742-2-1252` (3996g, 99.9% of M4, Wilson 95% CI [67.2, 70.1])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 50.00% `2-0-2` (4g, 0.1% of M4, Wilson 95% CI [15.0, 85.0])

## M5. Offside R16-R28 Late-Game Forks (`200` snaps = `100` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 400 | `280-0-120` | **70.00%** | [65.2, 74.2] | -4.0 | 9.34 | 0.08 | 0.015 | 28.1 | 71.5% |
| `c3_t256_fork25` (v4_spatial, primary) | 400 | `359-0-41` | **89.75%** | [86.2, 92.8] | -0.5 | 6.18 | 0.10 | 0.022 | 25.7 | 60.2% |
| `r16_s6_counter_b` (v5, reference) | 400 | `165-0-235` | **41.25%** | [36.8, 45.8] | +0.5 | 10.88 | 0.09 | 0.020 | 29.1 | 79.0% |

- **Strata:** `{'R16-18': 50, 'R19-21': 50, 'R22-24': 50, 'R25-28': 50}` | **Mean |seat_skew|:** `1.67pp`
