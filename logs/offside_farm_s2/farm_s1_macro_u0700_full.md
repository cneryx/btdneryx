# Offside-Only Farming Acceptance Report (`tier=full`)

- **Checkpoint:** `ckpt_u700` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s2\farm_s1_macro\ckpt_u700.pt`) | **Update:** `700` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0400` (rank **30/52**, range `[-0.085, +0.031]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `835.0s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.82% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.733/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.438/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 95.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`7/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.82% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.733/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.181 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 3.438/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 95.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 88.75% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 73.12% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 40.5% | >= 50.0% | **FAIL** |
| M4 V5 Gauntlet Mean WR% | 50.67% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 14.98% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock WR% | 50.0% | >= 50.0% | **PASS** |

### Tier-1 PASS Gate: **FAIL** (`9/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.82% | >= 75.0% | **PASS** |
| M1 Farm% | 99.97% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.733/g | >= 1.8/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.181 | >= 0.7 | **FAIL** |
| M1 UpgFarmP1/g | 3.438/g | >= 3.5/g | **FAIL** |
| M1 Mean 1st 2-0 Round (R8+) | 13.87R | <= 8.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.047/g | >= 0.8/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 95.0% | >= 75.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 88.75% | >= 75.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 86.35% | >= 90.0% | **FAIL** |
| M2 10-Bot Gauntlet Worst Bot WR% | 46.0% | >= 75.0% | **FAIL** |
| M3a True V4 Farmers Mean WR% | 68.29% | >= 65.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 59.84% | >= 60.0% | **FAIL** |
| M4 10-V5 Gauntlet Mean WR% | 50.67% | >= 50.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 14.98% | >= 50.0% | **FAIL** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 11.6% | >= 65.0% | **FAIL** |
| M4 Max \|seat_skew_pp\| | 7.0pp | <= 8.0pp | **PASS** |
| M5 Fork vs v5_randlock_anchor WR% | 50.0% | >= 55.0% | **FAIL** |
| M5 Fork vs c3_t256_fork25 WR% | 72.25% | >= 60.0% | **PASS** |
| M5 Mean \|seat_skew_pp\| | 0.83pp | <= 6.0pp | **PASS** |

### Tier-2 STRETCH Gate: **FAIL** (`4/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.82% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.733/g | >= 2.2/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.181 | >= 0.8 | **FAIL** |
| M1 UpgFarmP1/g | 3.438/g | >= 4.5/g | **FAIL** |
| M1 Mean 1st 2-0 Round (R8+) | 13.87R | <= 7.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.047/g | >= 1.5/g | **FAIL** |
| M1 Peak 4-2 BRFs/g \| R22+ | 0.0/g | >= 0.5/g | **FAIL** |
| M1 Farm-Sell-to-Defend% | 57.53% | >= 40.0% | **PASS** |
| M2 DfaRef (mode=26) WR% | 95.0% | >= 85.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 88.75% | >= 85.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 86.35% | >= 95.0% | **FAIL** |
| M3a True V4 Farmers Mean WR% | 68.29% | >= 80.0% | **FAIL** |
| M3b 0-Farm V4 Rushers Mean WR% | 59.84% | >= 75.0% | **FAIL** |
| M4 10-V5 Gauntlet Mean WR% | 50.67% | >= 60.0% | **FAIL** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 14.98% | >= 60.0% | **FAIL** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 11.6% | >= 80.0% | **FAIL** |
| M4 Worst Member WR% | 13.0% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 50.0% | >= 65.0% | **FAIL** |
| M5 Fork vs c3_t256_fork25 WR% | 72.25% | >= 75.0% | **FAIL** |
| M5 Fork vs r16_s6_counter_b (ref) WR% | 37.5% | >= 55.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 9800 | 99.8% | 100.0% | 0.73 | 0.181 | 3.44 | 13.87 | 15.02 | 0.05 | 0.00 | 57.5% (5710/9925) | 83.93% (n=12274) | 0.34 | 0.00 | 15.9 (57%/2%) |
| **M2_Bots** | 2800 | 99.8% | 100.0% | 1.65 | 0.356 | 6.53 | 13.49 | 15.17 | 0.07 | 0.00 | 53.1% (2929/5515) | 86.56% (n=3425) | 0.49 | 0.00 | 19.0 (98%/5%) |
| **M1_SelfPlay** | 200 | 100.0% | 100.0% | 1.12 | 0.266 | 5.28 | 14.15 | 16.39 | 0.02 | N/A | 76.5% (299/391) | 80.05% (n=270) | 1.02 | 0.00 | 18.8 (100%/0%) |
| **M3_V4** | 2800 | 99.9% | 100.0% | 0.67 | 0.202 | 2.92 | 13.98 | 14.28 | 0.04 | 0.00 | 63.5% (1498/2359) | 85.66% (n=3458) | 0.52 | 0.00 | 16.6 (65%/3%) |
| **M4_V5_Gauntlet** | 4000 | 99.7% | 100.0% | 0.12 | 0.040 | 1.54 | 15.57 | 16.47 | 0.00 | N/A | 59.3% (984/1660) | 81.21% (n=5121) | 0.08 | 0.00 | 13.2 (20%/0%) |
| **M5_Forks** | 1200 | 0.0% | 91.0% | 2.36 | 1.431 | 1.50 | 20.70 | 20.43 | 0.86 | 0.05 | 59.7% (639/1071) | N/A | 2.75 | 0.01 | 23.7 (94%/72%) |

- **Self-Play Symmetry Canary (`200g`):** P0 `W-D-L=90-1-109` | P0=45.25% vs P1=54.75% | `seat_skew=-9.50pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 400 | `380-0-20` | **95.00%** | [92.4, 96.7] | [92.8, 97.0] | 100.0% | 2.48 | 0.645 | 20.2 | 100.0% |
| `R13Punisher (mode=32)` | 400 | `355-0-45` | **88.75%** | [85.3, 91.5] | [85.5, 91.8] | 100.0% | 1.57 | 0.352 | 18.4 | 93.2% |
| **10-Bot Gauntlet (Macro / Pooled)** | 2000 | `1727-0-273` | **86.35%** (86.35%) | [84.8, 87.8] | [84.8, 87.8] | 99.8% | 1.49 | 0.299 | 18.9 | 98.5% |

- **10-Bot Gauntlet Worst Bot:** `ProFarm` (46.00%) | **Best Bot:** `CBM` (100.00%)
- **Per-Bot WR%:** `Grandmaster`=58.5%, `GreedyBot`=95.5%, `ProFarm`=46.0%, `FarmAllOut`=96.5%, `NFM`=95.5%, `HFI`=95.0%, `NFI`=95.0%, `TFW`=84.5%, `CBM`=100.0%, `NIV`=97.0%

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 400 | `292-1-107` | **73.12%** | [68.6, 77.5] | 71.2% / 75.0% | -3.8 | 100.0% | 0.45 | 100.0% | 17.4 |
| 3a Farmer | `v4_champ_v3` | 400 | `172-0-228` | **43.00%** | [38.5, 47.2] | 43.5% / 42.5% | +1.0 | 99.8% | 0.74 | 100.0% | 17.3 |
| 3a Farmer | `baked_W` | 400 | `355-0-45` | **88.75%** | [85.5, 91.5] | 86.5% / 91.0% | -4.5 | 100.0% | 2.41 | 100.0% | 19.7 |
| 3b Rusher | `c3_t128_fork25` | 400 | `162-0-238` | **40.50%** | [35.8, 45.2] | 37.0% / 44.0% | -7.0 | 100.0% | 0.05 | 100.0% | 12.8 |
| 3b Rusher | `c3_post_e2_cross_t128` | 400 | `329-1-70` | **82.38%** | [78.8, 85.9] | 80.5% / 84.2% | -3.8 | 100.0% | 0.41 | 100.0% | 16.4 |
| 3b Rusher | `s1_stage2_unlocked` | 400 | `233-0-167` | **58.25%** | [53.5, 63.0] | 58.5% / 58.0% | +0.5 | 100.0% | 0.34 | 100.0% | 16.4 |
| 3b Rusher | `c3_t256_fork25` | 400 | `233-0-167` | **58.25%** | [53.2, 63.2] | 59.0% / 57.5% | +1.5 | 99.8% | 0.27 | 100.0% | 15.9 |

- **3a True V4 Farmers Mean WR:** `68.29%` | **3b 0-Farm V4 Rushers Mean WR:** `59.84%` | **Mean |seat_skew|:** `3.14pp`

## M4. Offside 0-Farm V5 Gauntlet (10 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 400 | `348-0-52` | **87.00%** | [83.5, 90.2] | +7.0 | **48.3%** (29g) | 90.0% (371g) | 99.8% | 0.07 | 11.6 |
| `exp_r17a_cross` | 400 | `69-0-331` | **17.25%** | [13.5, 21.0] | +0.5 | **13.1%** (153g) | 19.8% (247g) | 99.8% | 0.39 | 16.6 |
| `r17_s4_jugg_macro` | 400 | `238-1-161` | **59.62%** | [54.8, 64.5] | +1.2 | **37.5%** (20g) | 60.8% (380g) | 100.0% | 0.05 | 12.8 |
| `r17_s2_jugg_def` | 400 | `286-1-113` | **71.62%** | [67.0, 76.1] | -3.8 | **40.0%** (20g) | 73.3% (380g) | 100.0% | 0.05 | 12.2 |
| `r17_s1_gen` | 400 | `51-2-347` | **13.00%** | [9.8, 16.5] | +5.5 | **4.0%** (124g) | 17.0% (276g) | 100.0% | 0.33 | 15.7 |
| `r17_s3_tempo_jugg` | 400 | `296-0-104` | **74.00%** | [69.8, 78.2] | +4.0 | **9.5%** (21g) | 77.6% (379g) | 99.5% | 0.06 | 11.8 |
| `exp_r16_self` | 400 | `99-0-301` | **24.75%** | [20.5, 29.2] | +2.5 | **33.3%** (3g) | 24.7% (397g) | 99.8% | 0.01 | 12.6 |
| `r16_s6_counter_b` | 400 | `266-0-134` | **66.50%** | [62.0, 71.0] | +0.0 | **0.0%** (1g) | 66.7% (399g) | 98.8% | 0.00 | 11.5 |
| `r16_s1_gen` | 400 | `101-0-299` | **25.25%** | [21.2, 29.5] | +1.5 | **7.2%** (69g) | 29.0% (331g) | 100.0% | 0.17 | 14.5 |
| `r14_s2_jugg` | 400 | `271-0-129` | **67.75%** | [63.2, 72.2] | +0.5 | **29.2%** (24g) | 70.2% (376g) | 99.8% | 0.06 | 12.7 |

- **M4 Mean WR:** **50.67%** (Worst: `r17_s1_gen` 13.00%) | **Max |seat_skew|:** `7.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **14.98%** `69-1-394` (464g, 11.6% of M4, Wilson 95% CI [12.0, 18.5])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 55.36% `1956-3-1577` (3536g, 88.4% of M4, Wilson 95% CI [53.7, 57.0])

## M5. Offside R16-R28 Late-Game Forks (`200` snaps = `100` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 400 | `200-0-200` | **50.00%** | [45.0, 55.0] | -1.0 | 3.27 | 0.01 | 0.005 | 24.1 | 49.2% |
| `c3_t256_fork25` (v4_spatial, primary) | 400 | `289-0-111` | **72.25%** | [67.8, 76.8] | -1.5 | 2.67 | 0.01 | 0.007 | 23.3 | 39.8% |
| `r16_s6_counter_b` (v5, reference) | 400 | `150-0-250` | **37.50%** | [33.0, 42.2] | +0.0 | 2.32 | 0.00 | 0.013 | 23.8 | 43.0% |

- **Strata:** `{'R16-18': 50, 'R19-21': 50, 'R22-24': 50, 'R25-28': 50}` | **Mean |seat_skew|:** `0.83pp`
