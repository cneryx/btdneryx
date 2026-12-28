# Offside-Only Farming Acceptance Report (`tier=full`)

- **Checkpoint:** `ckpt_u750` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s5\farm_s5_jugg_def\ckpt_u750.pt`) | **Update:** `750` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0261` (rank **27/52**, range `[-0.074, +0.045]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `801.4s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.97% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.291/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 1.522/g | >= 3.0/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 96.25% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`8/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.97% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.291/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.154 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 1.522/g | >= 2.5/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 96.25% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 92.38% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 89.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 83.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 68.29% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 58.28% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 77.75% | >= 50.0% | **PASS** |

### Tier-1 PASS Gate: **FAIL** (`12/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.97% | >= 75.0% | **PASS** |
| M1 Farm% | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.291/g | >= 1.8/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.154 | >= 0.7 | **FAIL** |
| M1 UpgFarmP1/g | 1.522/g | >= 3.5/g | **FAIL** |
| M1 Mean 1st 2-0 Round (R8+) | 11.28R | <= 8.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.082/g | >= 0.8/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 96.25% | >= 75.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 92.38% | >= 75.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 93.95% | >= 90.0% | **PASS** |
| M2 10-Bot Gauntlet Worst Bot WR% | 61.0% | >= 75.0% | **FAIL** |
| M3a True V4 Farmers Mean WR% | 80.67% | >= 65.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 89.81% | >= 60.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 68.29% | >= 50.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 58.28% | >= 50.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 4.08% | >= 65.0% | **FAIL** |
| M4 Max \|seat_skew_pp\| | 12.5pp | <= 8.0pp | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 77.75% | >= 55.0% | **PASS** |
| M5 Fork vs c3_t256_fork25 WR% | 89.5% | >= 60.0% | **PASS** |
| M5 Mean \|seat_skew_pp\| | 2.75pp | <= 6.0pp | **PASS** |

### Tier-2 STRETCH Gate: **FAIL** (`9/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.97% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.291/g | >= 2.2/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.154 | >= 0.8 | **FAIL** |
| M1 UpgFarmP1/g | 1.522/g | >= 4.5/g | **FAIL** |
| M1 Mean 1st 2-0 Round (R8+) | 11.28R | <= 7.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.082/g | >= 1.5/g | **FAIL** |
| M1 Peak 4-2 BRFs/g \| R22+ | 0.0/g | >= 0.5/g | **FAIL** |
| M1 Farm-Sell-to-Defend% | 82.97% | >= 40.0% | **PASS** |
| M2 DfaRef (mode=26) WR% | 96.25% | >= 85.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 92.38% | >= 85.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 93.95% | >= 95.0% | **FAIL** |
| M3a True V4 Farmers Mean WR% | 80.67% | >= 80.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 89.81% | >= 75.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 68.29% | >= 60.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 58.28% | >= 60.0% | **FAIL** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 4.08% | >= 80.0% | **FAIL** |
| M4 Worst Member WR% | 31.75% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 77.75% | >= 65.0% | **PASS** |
| M5 Fork vs c3_t256_fork25 WR% | 89.5% | >= 75.0% | **PASS** |
| M5 Fork vs r16_s6_counter_b (ref) WR% | 41.38% | >= 55.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 9800 | 100.0% | 100.0% | 0.29 | 0.154 | 1.52 | 11.28 | 14.63 | 0.08 | 0.00 | 83.0% (2070/2495) | 83.27% (n=12224) | 0.41 | 0.00 | 15.1 (40%/4%) |
| **M2_Bots** | 2800 | 100.0% | 100.0% | 0.63 | 0.300 | 2.46 | 11.37 | 14.34 | 0.11 | 0.00 | 85.2% (1426/1674) | 74.93% (n=4162) | 0.81 | 0.00 | 17.6 (76%/8%) |
| **M1_SelfPlay** | 200 | 100.0% | 100.0% | 0.28 | 0.208 | 1.54 | 11.53 | N/A | 0.02 | N/A | 86.5% (32/37) | 74.07% (n=288) | 1.06 | 0.00 | 18.8 (98%/0%) |
| **M3_V4** | 2800 | 100.0% | 100.0% | 0.31 | 0.169 | 1.36 | 11.14 | 15.11 | 0.09 | 0.00 | 77.4% (384/496) | 80.64% (n=3520) | 0.44 | 0.00 | 15.8 (35%/5%) |
| **M4_V5_Gauntlet** | 4000 | 100.0% | 100.0% | 0.04 | 0.039 | 0.98 | 11.02 | N/A | 0.00 | N/A | 79.2% (228/288) | 94.22% (n=4254) | 0.08 | 0.00 | 12.7 (16%/0%) |
| **M5_Forks** | 1200 | 0.0% | 85.2% | 2.34 | 2.343 | 0.08 | 20.70 | 20.42 | 0.87 | 0.04 | 74.9% (621/829) | N/A | 10.17 | 0.02 | 27.8 (94%/74%) |

- **Self-Play Symmetry Canary (`200g`):** P0 `W-D-L=87-2-111` | P0=44.00% vs P1=56.00% | `seat_skew=-12.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 400 | `385-0-15` | **96.25%** | [93.9, 97.7] | [94.5, 98.0] | 100.0% | 1.93 | 0.947 | 22.1 | 99.5% |
| `R13Punisher (mode=32)` | 400 | `369-1-30` | **92.38%** | [89.3, 94.6] | [89.6, 94.9] | 100.0% | 1.08 | 0.524 | 17.5 | 77.8% |
| **10-Bot Gauntlet (Macro / Pooled)** | 2000 | `1879-0-121` | **93.95%** (93.95%) | [92.8, 94.9] | [92.9, 95.0] | 100.0% | 0.28 | 0.126 | 16.7 | 71.3% |

- **10-Bot Gauntlet Worst Bot:** `Grandmaster` (61.00%) | **Best Bot:** `CBM` (100.00%)
- **Per-Bot WR%:** `Grandmaster`=61.0%, `GreedyBot`=96.5%, `ProFarm`=95.5%, `FarmAllOut`=98.5%, `NFM`=94.5%, `HFI`=99.0%, `NFI`=98.0%, `TFW`=96.5%, `CBM`=100.0%, `NIV`=100.0%

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 400 | `356-0-44` | **89.00%** | [86.0, 92.0] | 90.0% / 88.0% | +2.0 | 100.0% | 0.06 | 100.0% | 17.5 |
| 3a Farmer | `v4_champ_v3` | 400 | `227-4-169` | **57.25%** | [52.8, 61.9] | 54.5% / 60.0% | -5.5 | 99.8% | 0.14 | 100.0% | 14.8 |
| 3a Farmer | `baked_W` | 400 | `383-0-17` | **95.75%** | [93.8, 97.5] | 95.5% / 96.0% | -0.5 | 100.0% | 1.66 | 100.0% | 19.5 |
| 3b Rusher | `c3_t128_fork25` | 400 | `332-0-68` | **83.00%** | [79.5, 86.5] | 82.5% / 83.5% | -1.0 | 100.0% | 0.01 | 100.0% | 13.0 |
| 3b Rusher | `c3_post_e2_cross_t128` | 400 | `390-0-10` | **97.50%** | [95.8, 98.8] | 96.5% / 98.5% | -2.0 | 100.0% | 0.24 | 100.0% | 14.8 |
| 3b Rusher | `s1_stage2_unlocked` | 400 | `347-0-53` | **86.75%** | [83.2, 90.2] | 86.0% / 87.5% | -1.5 | 100.0% | 0.04 | 100.0% | 15.7 |
| 3b Rusher | `c3_t256_fork25` | 400 | `368-0-32` | **92.00%** | [89.0, 94.8] | 92.5% / 91.5% | +1.0 | 100.0% | 0.02 | 100.0% | 15.0 |

- **3a True V4 Farmers Mean WR:** `80.67%` | **3b 0-Farm V4 Rushers Mean WR:** `89.81%` | **Mean |seat_skew|:** `1.93pp`

## M4. Offside 0-Farm V5 Gauntlet (10 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 400 | `398-0-2` | **99.50%** | [98.8, 100.0] | +0.0 | **94.1%** (17g) | 99.7% (383g) | 100.0% | 0.04 | 10.4 |
| `exp_r17a_cross` | 400 | `216-2-182` | **54.25%** | [49.8, 58.9] | -2.5 | **61.5%** (13g) | 54.0% (387g) | 100.0% | 0.03 | 14.4 |
| `r17_s4_jugg_macro` | 400 | `360-0-40` | **90.00%** | [87.0, 92.8] | -4.0 | **61.9%** (21g) | 91.6% (379g) | 100.0% | 0.05 | 11.9 |
| `r17_s2_jugg_def` | 400 | `331-1-68` | **82.88%** | [79.0, 86.6] | +0.8 | **64.5%** (31g) | 84.4% (369g) | 100.0% | 0.08 | 11.9 |
| `r17_s1_gen` | 400 | `127-0-273` | **31.75%** | [27.2, 36.2] | -12.5 | **44.4%** (9g) | 31.5% (391g) | 100.0% | 0.02 | 15.6 |
| `r17_s3_tempo_jugg` | 400 | `344-0-56` | **86.00%** | [82.8, 89.2] | -3.0 | **33.3%** (15g) | 88.0% (385g) | 99.8% | 0.04 | 11.3 |
| `exp_r16_self` | 400 | `163-0-237` | **40.75%** | [36.0, 45.5] | +1.5 | **33.3%** (6g) | 40.9% (394g) | 100.0% | 0.01 | 12.9 |
| `r16_s6_counter_b` | 400 | `291-0-109` | **72.75%** | [68.8, 76.8] | +6.5 | **25.0%** (4g) | 73.2% (396g) | 100.0% | 0.01 | 11.6 |
| `r16_s1_gen` | 400 | `156-0-244` | **39.00%** | [34.2, 43.8] | +2.0 | **40.0%** (15g) | 39.0% (385g) | 100.0% | 0.04 | 15.0 |
| `r14_s2_jugg` | 400 | `344-0-56` | **86.00%** | [82.8, 89.2] | -1.0 | **62.5%** (32g) | 88.0% (368g) | 100.0% | 0.08 | 11.9 |

- **M4 Mean WR:** **68.29%** (Worst: `r17_s1_gen` 31.75%) | **Max |seat_skew|:** `12.50pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **58.28%** `95-0-68` (163g, 4.1% of M4, Wilson 95% CI [50.6, 65.6])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 68.71% `2635-3-1199` (3837g, 95.9% of M4, Wilson 95% CI [67.2, 70.2])

## M5. Offside R16-R28 Late-Game Forks (`200` snaps = `100` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 400 | `311-0-89` | **77.75%** | [73.8, 81.5] | +1.5 | 11.09 | 0.02 | 0.003 | 28.4 | 67.2% |
| `c3_t256_fork25` (v4_spatial, primary) | 400 | `358-0-42` | **89.50%** | [86.2, 92.5] | -2.0 | 5.37 | 0.03 | 0.003 | 25.5 | 58.5% |
| `r16_s6_counter_b` (v5, reference) | 400 | `165-1-234` | **41.38%** | [36.4, 46.1] | +4.8 | 14.05 | 0.03 | 0.003 | 29.6 | 69.0% |

- **Strata:** `{'R16-18': 50, 'R19-21': 50, 'R22-24': 50, 'R25-28': 50}` | **Mean |seat_skew|:** `2.75pp`
