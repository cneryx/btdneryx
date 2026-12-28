# Offside-Only Farming Acceptance Report (`tier=full`)

- **Checkpoint:** `ckpt_u750` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s6\farm_s6_aggro_macro\ckpt_u750.pt`) | **Update:** `750` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0542` (rank **27/52**, range `[-0.143, +0.057]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `845.8s`

## Acceptance Gate Verdict

### Seed Gate: **PASS** (`4/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 94.28% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.804/g | >= 1.7/g | **PASS** |
| M1 UpgFarmP1/g | 5.525/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.25% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`10/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 94.28% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.804/g | >= 1.5/g | **PASS** |
| M1 ConvRatio (anti-dummy) | 0.605 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 5.525/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.25% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 98.75% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 99.25% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 97.25% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 86.65% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 86.65% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 59.25% | >= 50.0% | **PASS** |

### Tier-1 PASS Gate: **FAIL** (`18/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 94.28% | >= 75.0% | **PASS** |
| M1 Farm% | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.804/g | >= 1.8/g | **PASS** |
| M1 ConvRatio (anti-dummy) | 0.605 | >= 0.7 | **FAIL** |
| M1 UpgFarmP1/g | 5.525/g | >= 3.5/g | **PASS** |
| M1 Mean 1st 2-0 Round (R8+) | 7.66R | <= 8.5R | **PASS** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.344/g | >= 0.8/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 99.25% | >= 75.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 98.75% | >= 75.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 98.8% | >= 90.0% | **PASS** |
| M2 10-Bot Gauntlet Worst Bot WR% | 96.0% | >= 75.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 99.08% | >= 65.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 97.69% | >= 60.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 86.65% | >= 50.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 86.65% | >= 50.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 100.0% | >= 65.0% | **PASS** |
| M4 Max \|seat_skew_pp\| | 5.0pp | <= 8.0pp | **PASS** |
| M5 Fork vs v5_randlock_anchor WR% | 59.25% | >= 55.0% | **PASS** |
| M5 Fork vs c3_t256_fork25 WR% | 77.5% | >= 60.0% | **PASS** |
| M5 Mean \|seat_skew_pp\| | 5.0pp | <= 6.0pp | **PASS** |

### Tier-2 STRETCH Gate: **FAIL** (`13/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 94.28% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.804/g | >= 2.2/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.605 | >= 0.8 | **FAIL** |
| M1 UpgFarmP1/g | 5.525/g | >= 4.5/g | **PASS** |
| M1 Mean 1st 2-0 Round (R8+) | 7.66R | <= 7.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.344/g | >= 1.5/g | **FAIL** |
| M1 Peak 4-2 BRFs/g \| R22+ | 0.0/g | >= 0.5/g | **FAIL** |
| M1 Farm-Sell-to-Defend% | 91.13% | >= 40.0% | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.25% | >= 85.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 98.75% | >= 85.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 98.8% | >= 95.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 99.08% | >= 80.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 97.69% | >= 75.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 86.65% | >= 60.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 86.65% | >= 60.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 100.0% | >= 80.0% | **PASS** |
| M4 Worst Member WR% | 72.75% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock_anchor WR% | 59.25% | >= 65.0% | **FAIL** |
| M5 Fork vs c3_t256_fork25 WR% | 77.5% | >= 75.0% | **PASS** |
| M5 Fork vs r16_s6_counter_b (ref) WR% | 39.25% | >= 55.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 9800 | 94.3% | 100.0% | 1.80 | 0.605 | 5.53 | 7.66 | 14.15 | 0.34 | 0.00 | 91.1% (17209/18885) | 91.07% (n=4621) | 1.68 | 0.00 | 18.3 (79%/9%) |
| **M2_Bots** | 2800 | 99.6% | 100.0% | 2.20 | 0.592 | 7.07 | 7.24 | 12.94 | 0.40 | 0.00 | 87.5% (4401/5030) | 93.09% (n=2118) | 1.67 | 0.00 | 19.4 (95%/14%) |
| **M1_SelfPlay** | 200 | 100.0% | 100.0% | 2.56 | 0.677 | 7.64 | 6.08 | 15.06 | 0.42 | 0.00 | 98.5% (510/518) | 92.36% (n=223) | 11.74 | 0.00 | 27.7 (100%/80%) |
| **M3_V4** | 2800 | 95.7% | 100.0% | 1.64 | 0.555 | 5.38 | 8.16 | 14.29 | 0.21 | 0.00 | 94.2% (4156/4413) | 91.65% (n=1147) | 0.87 | 0.00 | 17.4 (86%/1%) |
| **M4_V5_Gauntlet** | 4000 | 89.3% | 100.0% | 1.60 | 0.647 | 4.44 | 7.68 | 15.31 | 0.41 | 0.00 | 91.2% (8142/8924) | 86.48% (n=1133) | 1.74 | 0.00 | 17.6 (61%/7%) |
| **M5_Forks** | 1200 | 0.0% | 87.9% | 2.34 | 2.165 | 0.24 | 20.70 | 20.43 | 0.84 | 0.05 | 94.2% (862/915) | N/A | 6.40 | 0.02 | 25.8 (93%/74%) |

- **Self-Play Symmetry Canary (`200g`):** P0 `W-D-L=94-0-106` | P0=47.00% vs P1=53.00% | `seat_skew=-6.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 400 | `397-0-3` | **99.25%** | [97.8, 99.7] | [98.2, 100.0] | 99.5% | 3.00 | 0.856 | 23.2 | 97.8% |
| `R13Punisher (mode=32)` | 400 | `395-0-5` | **98.75%** | [97.1, 99.5] | [97.5, 99.8] | 100.0% | 1.97 | 0.542 | 18.6 | 94.2% |
| **10-Bot Gauntlet (Macro / Pooled)** | 2000 | `1976-0-24` | **98.80%** (98.80%) | [98.2, 99.2] | [98.3, 99.2] | 99.5% | 2.09 | 0.549 | 18.8 | 95.1% |

- **10-Bot Gauntlet Worst Bot:** `GreedyBot` (96.00%) | **Best Bot:** `ProFarm` (100.00%)
- **Per-Bot WR%:** `Grandmaster`=97.0%, `GreedyBot`=96.0%, `ProFarm`=100.0%, `FarmAllOut`=98.5%, `NFM`=100.0%, `HFI`=100.0%, `NFI`=99.5%, `TFW`=97.0%, `CBM`=100.0%, `NIV`=100.0%

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 400 | `397-0-3` | **99.25%** | [98.2, 100.0] | 99.5% / 99.0% | +0.5 | 92.8% | 1.57 | 100.0% | 17.2 |
| 3a Farmer | `v4_champ_v3` | 400 | `392-0-8` | **98.00%** | [96.5, 99.2] | 98.5% / 97.5% | +1.0 | 100.0% | 1.65 | 100.0% | 17.9 |
| 3a Farmer | `baked_W` | 400 | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | +0.0 | 100.0% | 2.54 | 100.0% | 16.8 |
| 3b Rusher | `c3_t128_fork25` | 400 | `389-0-11` | **97.25%** | [95.5, 98.8] | 96.0% / 98.5% | -2.5 | 82.0% | 1.42 | 100.0% | 17.3 |
| 3b Rusher | `c3_post_e2_cross_t128` | 400 | `387-0-13` | **96.75%** | [95.0, 98.2] | 97.0% / 96.5% | +0.5 | 98.2% | 1.37 | 100.0% | 16.8 |
| 3b Rusher | `s1_stage2_unlocked` | 400 | `391-0-9` | **97.75%** | [96.2, 99.0] | 98.0% / 97.5% | +0.5 | 99.5% | 1.45 | 100.0% | 17.9 |
| 3b Rusher | `c3_t256_fork25` | 400 | `396-0-4` | **99.00%** | [98.0, 99.8] | 99.0% / 99.0% | +0.0 | 97.2% | 1.47 | 100.0% | 18.0 |

- **3a True V4 Farmers Mean WR:** `99.08%` | **3b 0-Farm V4 Rushers Mean WR:** `97.69%` | **Mean |seat_skew|:** `0.71pp`

## M4. Offside 0-Farm V5 Gauntlet (10 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 400 | `379-0-21` | **94.75%** | [92.5, 96.8] | -0.5 | **94.8%** (400g) | N/A (0g) | 99.0% | 1.02 | 14.1 |
| `exp_r17a_cross` | 400 | `386-0-14` | **96.50%** | [94.5, 98.2] | -1.0 | **96.5%** (400g) | N/A (0g) | 85.2% | 1.97 | 18.6 |
| `r17_s4_jugg_macro` | 400 | `371-0-29` | **92.75%** | [90.0, 95.2] | +3.5 | **92.8%** (400g) | N/A (0g) | 88.5% | 1.25 | 15.3 |
| `r17_s2_jugg_def` | 400 | `372-0-28` | **93.00%** | [90.2, 95.5] | -1.0 | **93.0%** (400g) | N/A (0g) | 97.2% | 1.00 | 13.9 |
| `r17_s1_gen` | 400 | `291-0-109` | **72.75%** | [68.2, 77.0] | -0.5 | **72.8%** (400g) | N/A (0g) | 95.0% | 1.97 | 19.5 |
| `r17_s3_tempo_jugg` | 400 | `324-0-76` | **81.00%** | [77.0, 84.8] | +5.0 | **81.0%** (400g) | N/A (0g) | 91.0% | 2.40 | 23.4 |
| `exp_r16_self` | 400 | `344-1-55` | **86.12%** | [82.8, 89.5] | +0.8 | **86.1%** (400g) | N/A (0g) | 81.0% | 1.81 | 18.1 |
| `r16_s6_counter_b` | 400 | `296-0-104` | **74.00%** | [69.5, 78.2] | +0.0 | **74.0%** (400g) | N/A (0g) | 70.8% | 1.49 | 17.9 |
| `r16_s1_gen` | 400 | `330-1-69` | **82.62%** | [78.8, 86.4] | +0.8 | **82.6%** (400g) | N/A (0g) | 97.2% | 1.99 | 19.5 |
| `r14_s2_jugg` | 400 | `372-0-28` | **93.00%** | [90.5, 95.2] | +1.0 | **93.0%** (400g) | N/A (0g) | 87.8% | 1.14 | 15.7 |

- **M4 Mean WR:** **86.65%** (Worst: `r17_s1_gen` 72.75%) | **Max |seat_skew|:** `5.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **86.65%** `3465-2-533` (4000g, 100.0% of M4, Wilson 95% CI [85.6, 87.7])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** N/A `0-0-0` (0g, 0.0% of M4, Wilson 95% CI N/A)

## M5. Offside R16-R28 Late-Game Forks (`200` snaps = `100` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 400 | `237-0-163` | **59.25%** | [54.5, 64.0] | +1.5 | 6.90 | 0.02 | 0.007 | 26.2 | 63.2% |
| `c3_t256_fork25` (v4_spatial, primary) | 400 | `310-0-90` | **77.50%** | [73.0, 81.8] | -1.0 | 4.40 | 0.01 | 0.010 | 24.2 | 50.2% |
| `r16_s6_counter_b` (v5, reference) | 400 | `157-0-243` | **39.25%** | [35.0, 43.2] | +12.5 | 7.89 | 0.02 | 0.003 | 26.9 | 68.5% |

- **Strata:** `{'R16-18': 50, 'R19-21': 50, 'R22-24': 50, 'R25-28': 50}` | **Mean |seat_skew|:** `5.00pp`
