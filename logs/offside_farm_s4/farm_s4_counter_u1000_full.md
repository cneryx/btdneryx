# Offside-Only Farming Acceptance Report (`tier=full`)

- **Checkpoint:** `ckpt_u1000` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s4\farm_s4_counter\ckpt_u1000.pt`) | **Update:** `1000` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0330` (rank **21/52**, range `[-0.146, +0.050]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `906.1s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 96.48% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.291/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.972/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.25% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 96.48% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.291/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.612 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 3.972/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.25% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 95.75% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 93.25% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 87.25% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 72.19% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 72.3% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 62.75% | >= 50.0% | **PASS** |

### Tier-1 PASS Gate: **FAIL** (`17/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 96.48% | >= 75.0% | **PASS** |
| M1 Farm% | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.291/g | >= 1.8/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.612 | >= 0.7 | **FAIL** |
| M1 UpgFarmP1/g | 3.972/g | >= 3.5/g | **PASS** |
| M1 Mean 1st 2-0 Round (R8+) | 7.75R | <= 8.5R | **PASS** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.094/g | >= 0.8/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 99.25% | >= 75.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 95.75% | >= 75.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 97.95% | >= 90.0% | **PASS** |
| M2 10-Bot Gauntlet Worst Bot WR% | 88.5% | >= 75.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 78.71% | >= 65.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 92.59% | >= 60.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 72.19% | >= 50.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 72.3% | >= 50.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 99.85% | >= 65.0% | **PASS** |
| M4 Max \|seat_skew_pp\| | 8.0pp | <= 8.0pp | **PASS** |
| M5 Fork vs v5_randlock_anchor WR% | 62.75% | >= 55.0% | **PASS** |
| M5 Fork vs c3_t256_fork25 WR% | 81.0% | >= 60.0% | **PASS** |
| M5 Mean \|seat_skew_pp\| | 2.0pp | <= 6.0pp | **PASS** |

### Tier-2 STRETCH Gate: **FAIL** (`10/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 96.48% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.291/g | >= 2.2/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.612 | >= 0.8 | **FAIL** |
| M1 UpgFarmP1/g | 3.972/g | >= 4.5/g | **FAIL** |
| M1 Mean 1st 2-0 Round (R8+) | 7.75R | <= 7.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.094/g | >= 1.5/g | **FAIL** |
| M1 Peak 4-2 BRFs/g \| R22+ | 0.0/g | >= 0.5/g | **FAIL** |
| M1 Farm-Sell-to-Defend% | 82.17% | >= 40.0% | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.25% | >= 85.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 95.75% | >= 85.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 97.95% | >= 95.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 78.71% | >= 80.0% | **FAIL** |
| M3b 0-Farm V4 Rushers Mean WR% | 92.59% | >= 75.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 72.19% | >= 60.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 72.3% | >= 60.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 99.85% | >= 80.0% | **PASS** |
| M4 Worst Member WR% | 42.25% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 62.75% | >= 65.0% | **FAIL** |
| M5 Fork vs c3_t256_fork25 WR% | 81.0% | >= 75.0% | **PASS** |
| M5 Fork vs r16_s6_counter_b (ref) WR% | 31.75% | >= 55.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 9800 | 96.5% | 100.0% | 1.29 | 0.612 | 3.97 | 7.75 | 11.84 | 0.09 | 0.00 | 82.2% (10686/13005) | 98.45% (n=3651) | 1.91 | 0.00 | 18.3 (76%/8%) |
| **M2_Bots** | 2800 | 92.2% | 100.0% | 1.70 | 0.611 | 5.50 | 7.26 | 11.03 | 0.18 | 0.00 | 82.1% (3121/3802) | 98.30% (n=1922) | 1.62 | 0.00 | 19.5 (98%/11%) |
| **M1_SelfPlay** | 200 | 100.0% | 100.0% | 1.50 | 0.560 | 5.00 | 6.99 | 14.34 | 0.06 | 0.00 | 90.3% (288/319) | 99.28% (n=34) | 8.30 | 0.00 | 24.4 (100%/61%) |
| **M3_V4** | 2800 | 96.6% | 100.0% | 1.15 | 0.522 | 3.82 | 8.39 | 11.14 | 0.04 | 0.00 | 89.5% (2187/2445) | 98.46% (n=818) | 1.55 | 0.00 | 18.0 (84%/4%) |
| **M4_V5_Gauntlet** | 4000 | 99.2% | 100.0% | 1.10 | 0.678 | 2.96 | 7.70 | 15.92 | 0.04 | 0.00 | 79.0% (5090/6439) | 98.73% (n=877) | 2.04 | 0.00 | 17.3 (55%/7%) |
| **M5_Forks** | 1200 | 0.0% | 85.8% | 2.35 | 2.339 | 0.07 | 20.70 | 20.43 | 0.84 | 0.06 | 91.5% (743/812) | N/A | 9.18 | 0.06 | 27.0 (94%/74%) |

- **Self-Play Symmetry Canary (`200g`):** P0 `W-D-L=113-1-86` | P0=56.75% vs P1=43.25% | `seat_skew=+13.50pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 400 | `397-0-3` | **99.25%** | [97.8, 99.7] | [98.2, 100.0] | 100.0% | 2.05 | 0.940 | 22.3 | 100.0% |
| `R13Punisher (mode=32)` | 400 | `383-0-17` | **95.75%** | [93.3, 97.3] | [93.8, 97.8] | 100.0% | 1.98 | 0.636 | 18.9 | 96.0% |
| **10-Bot Gauntlet (Macro / Pooled)** | 2000 | `1959-0-41` | **97.95%** (97.95%) | [97.2, 98.5] | [97.3, 98.5] | 89.1% | 1.57 | 0.541 | 19.1 | 98.5% |

- **10-Bot Gauntlet Worst Bot:** `Grandmaster` (88.50%) | **Best Bot:** `ProFarm` (100.00%)
- **Per-Bot WR%:** `Grandmaster`=88.5%, `GreedyBot`=98.5%, `ProFarm`=100.0%, `FarmAllOut`=98.5%, `NFM`=99.5%, `HFI`=97.5%, `NFI`=99.5%, `TFW`=97.5%, `CBM`=100.0%, `NIV`=100.0%

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 400 | `373-0-27` | **93.25%** | [90.8, 95.5] | 93.0% / 93.5% | -0.5 | 94.8% | 1.00 | 100.0% | 18.4 |
| 3a Farmer | `v4_champ_v3` | 400 | `171-1-228` | **42.88%** | [37.8, 48.1] | 42.2% / 43.5% | -1.2 | 99.8% | 0.99 | 100.0% | 17.4 |
| 3a Farmer | `baked_W` | 400 | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | +0.0 | 95.8% | 1.95 | 100.0% | 19.7 |
| 3b Rusher | `c3_t128_fork25` | 400 | `349-0-51` | **87.25%** | [83.8, 90.5] | 86.0% / 88.5% | -2.5 | 96.2% | 1.04 | 100.0% | 17.5 |
| 3b Rusher | `c3_post_e2_cross_t128` | 400 | `361-1-38` | **90.38%** | [87.4, 93.2] | 89.5% / 91.2% | -1.8 | 96.8% | 0.97 | 100.0% | 16.0 |
| 3b Rusher | `s1_stage2_unlocked` | 400 | `380-0-20` | **95.00%** | [92.8, 97.0] | 94.0% / 96.0% | -2.0 | 96.8% | 1.03 | 100.0% | 18.4 |
| 3b Rusher | `c3_t256_fork25` | 400 | `391-0-9` | **97.75%** | [96.2, 99.0] | 97.5% / 98.0% | -0.5 | 96.2% | 1.04 | 100.0% | 18.4 |

- **3a True V4 Farmers Mean WR:** `78.71%` | **3b 0-Farm V4 Rushers Mean WR:** `92.59%` | **Mean |seat_skew|:** `1.21pp`

## M4. Offside 0-Farm V5 Gauntlet (10 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 400 | `332-0-68` | **83.00%** | [79.5, 86.5] | -6.0 | **83.0%** (400g) | N/A (0g) | 100.0% | 1.03 | 14.1 |
| `exp_r17a_cross` | 400 | `387-1-12` | **96.88%** | [95.0, 98.5] | -0.2 | **96.9%** (400g) | N/A (0g) | 99.5% | 1.23 | 19.1 |
| `r17_s4_jugg_macro` | 400 | `333-0-67` | **83.25%** | [79.5, 87.0] | -5.5 | **83.7%** (398g) | 0.0% (2g) | 99.8% | 1.03 | 15.3 |
| `r17_s2_jugg_def` | 400 | `300-0-100` | **75.00%** | [71.2, 79.0] | +2.0 | **75.4%** (398g) | 0.0% (2g) | 99.0% | 1.01 | 13.9 |
| `r17_s1_gen` | 400 | `243-0-157` | **60.75%** | [56.0, 65.8] | +3.5 | **60.8%** (400g) | N/A (0g) | 100.0% | 1.09 | 18.9 |
| `r17_s3_tempo_jugg` | 400 | `229-0-171` | **57.25%** | [52.5, 61.8] | +6.5 | **57.2%** (400g) | N/A (0g) | 99.5% | 1.40 | 23.0 |
| `exp_r16_self` | 400 | `253-0-147` | **63.25%** | [58.5, 68.2] | +3.5 | **63.2%** (400g) | N/A (0g) | 98.8% | 1.10 | 17.6 |
| `r16_s6_counter_b` | 400 | `169-0-231` | **42.25%** | [37.5, 47.0] | -4.5 | **42.4%** (399g) | 0.0% (1g) | 97.5% | 1.03 | 16.8 |
| `r16_s1_gen` | 400 | `290-0-110` | **72.50%** | [68.2, 76.8] | -8.0 | **72.7%** (399g) | 0.0% (1g) | 99.5% | 1.02 | 19.1 |
| `r14_s2_jugg` | 400 | `351-0-49` | **87.75%** | [84.5, 90.8] | -2.5 | **87.8%** (400g) | N/A (0g) | 98.5% | 1.03 | 15.5 |

- **M4 Mean WR:** **72.19%** (Worst: `r16_s6_counter_b` 42.25%) | **Max |seat_skew|:** `8.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **72.30%** `2887-1-1106` (3994g, 99.8% of M4, Wilson 95% CI [70.9, 73.7])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 0.00% `0-0-6` (6g, 0.1% of M4, Wilson 95% CI [0.0, 39.0])

## M5. Offside R16-R28 Late-Game Forks (`200` snaps = `100` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 400 | `251-0-149` | **62.75%** | [57.8, 68.0] | +0.5 | 10.52 | 0.07 | 0.018 | 27.9 | 72.2% |
| `c3_t256_fork25` (v4_spatial, primary) | 400 | `324-0-76` | **81.00%** | [76.8, 85.2] | -3.0 | 6.28 | 0.07 | 0.010 | 25.2 | 57.0% |
| `r16_s6_counter_b` (v5, reference) | 400 | `127-0-273` | **31.75%** | [27.5, 36.0] | +2.5 | 10.73 | 0.06 | 0.007 | 27.9 | 73.0% |

- **Strata:** `{'R16-18': 50, 'R19-21': 50, 'R22-24': 50, 'R25-28': 50}` | **Mean |seat_skew|:** `2.00pp`
