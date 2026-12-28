# Offside-Only Farming Acceptance Report (`tier=full`)

- **Checkpoint:** `ckpt_u1200` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s3\farm_s3_macro\ckpt_u1200.pt`) | **Update:** `1200` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0298` (rank **20/52**, range `[-0.139, +0.055]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `916.3s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.87% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.313/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.323/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 97.5% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.87% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.313/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.547 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.323/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 97.5% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 98.5% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 97.5% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 71.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 63.34% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 63.36% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 66.75% | >= 50.0% | **PASS** |

### Tier-1 PASS Gate: **FAIL** (`15/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.87% | >= 75.0% | **PASS** |
| M1 Farm% | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.313/g | >= 1.8/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.547 | >= 0.7 | **FAIL** |
| M1 UpgFarmP1/g | 4.323/g | >= 3.5/g | **PASS** |
| M1 Mean 1st 2-0 Round (R8+) | 8.11R | <= 8.5R | **PASS** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.053/g | >= 0.8/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 97.5% | >= 75.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 98.5% | >= 75.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 94.05% | >= 90.0% | **PASS** |
| M2 10-Bot Gauntlet Worst Bot WR% | 72.0% | >= 75.0% | **FAIL** |
| M3a True V4 Farmers Mean WR% | 86.54% | >= 65.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 83.94% | >= 60.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 63.34% | >= 50.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 63.36% | >= 50.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 99.8% | >= 65.0% | **PASS** |
| M4 Max \|seat_skew_pp\| | 9.75pp | <= 8.0pp | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 66.75% | >= 55.0% | **PASS** |
| M5 Fork vs c3_t256_fork25 WR% | 88.0% | >= 60.0% | **PASS** |
| M5 Mean \|seat_skew_pp\| | 2.83pp | <= 6.0pp | **PASS** |

### Tier-2 STRETCH Gate: **FAIL** (`11/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.87% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.313/g | >= 2.2/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.547 | >= 0.8 | **FAIL** |
| M1 UpgFarmP1/g | 4.323/g | >= 4.5/g | **FAIL** |
| M1 Mean 1st 2-0 Round (R8+) | 8.11R | <= 7.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.053/g | >= 1.5/g | **FAIL** |
| M1 Peak 4-2 BRFs/g \| R22+ | 0.0/g | >= 0.5/g | **FAIL** |
| M1 Farm-Sell-to-Defend% | 81.46% | >= 40.0% | **PASS** |
| M2 DfaRef (mode=26) WR% | 97.5% | >= 85.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 98.5% | >= 85.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 94.05% | >= 95.0% | **FAIL** |
| M3a True V4 Farmers Mean WR% | 86.54% | >= 80.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 83.94% | >= 75.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 63.34% | >= 60.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 63.36% | >= 60.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 99.8% | >= 80.0% | **PASS** |
| M4 Worst Member WR% | 24.5% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 66.75% | >= 65.0% | **PASS** |
| M5 Fork vs c3_t256_fork25 WR% | 88.0% | >= 75.0% | **PASS** |
| M5 Fork vs r16_s6_counter_b (ref) WR% | 37.0% | >= 55.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 9800 | 99.9% | 100.0% | 1.31 | 0.547 | 4.32 | 8.11 | 10.48 | 0.05 | 0.00 | 81.5% (11688/14348) | 98.87% (n=5746) | 1.44 | 0.00 | 18.1 (75%/9%) |
| **M2_Bots** | 2800 | 99.7% | 100.0% | 1.63 | 0.541 | 5.50 | 7.26 | 9.44 | 0.08 | 0.00 | 70.7% (2637/3731) | 99.63% (n=1870) | 1.74 | 0.00 | 20.0 (100%/19%) |
| **M1_SelfPlay** | 200 | 100.0% | 100.0% | 2.17 | 0.791 | 5.25 | 6.80 | 9.06 | 0.16 | 0.00 | 94.0% (422/449) | 99.32% (n=203) | 9.64 | 0.00 | 24.9 (100%/74%) |
| **M3_V4** | 2800 | 100.0% | 100.0% | 1.25 | 0.402 | 4.97 | 10.18 | 11.77 | 0.05 | 0.00 | 88.0% (3086/3509) | 98.61% (n=2822) | 1.36 | 0.00 | 18.1 (89%/7%) |
| **M4_V5_Gauntlet** | 4000 | 99.9% | 100.0% | 1.09 | 0.640 | 3.00 | 7.48 | 12.62 | 0.01 | 0.00 | 83.2% (5543/6659) | 97.96% (n=851) | 0.89 | 0.00 | 16.5 (48%/1%) |
| **M5_Forks** | 1200 | 0.0% | 90.6% | 2.35 | 2.263 | 0.21 | 20.72 | 20.44 | 0.81 | 0.04 | 88.6% (729/823) | N/A | 8.23 | 0.08 | 27.1 (95%/76%) |

- **Self-Play Symmetry Canary (`200g`):** P0 `W-D-L=99-0-101` | P0=49.50% vs P1=50.50% | `seat_skew=-1.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 400 | `390-0-10` | **97.50%** | [95.5, 98.6] | [95.8, 99.0] | 100.0% | 2.08 | 0.935 | 23.2 | 100.0% |
| `R13Punisher (mode=32)` | 400 | `394-0-6` | **98.50%** | [96.8, 99.3] | [97.2, 99.5] | 100.0% | 2.00 | 0.616 | 18.6 | 99.0% |
| **10-Bot Gauntlet (Macro / Pooled)** | 2000 | `1881-0-119` | **94.05%** (94.05%) | [92.9, 95.0] | [93.0, 95.0] | 99.5% | 1.46 | 0.447 | 19.7 | 99.5% |

- **10-Bot Gauntlet Worst Bot:** `Grandmaster` (72.00%) | **Best Bot:** `CBM` (100.00%)
- **Per-Bot WR%:** `Grandmaster`=72.0%, `GreedyBot`=95.0%, `ProFarm`=94.5%, `FarmAllOut`=96.5%, `NFM`=99.5%, `HFI`=94.0%, `NFI`=99.5%, `TFW`=89.5%, `CBM`=100.0%, `NIV`=100.0%

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 400 | `390-0-10` | **97.50%** | [96.0, 99.0] | 99.0% / 96.0% | +3.0 | 100.0% | 1.11 | 100.0% | 17.9 |
| 3a Farmer | `v4_champ_v3` | 400 | `248-3-149` | **62.38%** | [57.6, 67.0] | 66.0% / 58.8% | +7.2 | 100.0% | 0.92 | 100.0% | 17.3 |
| 3a Farmer | `baked_W` | 400 | `399-0-1` | **99.75%** | [99.2, 100.0] | 99.5% / 100.0% | -0.5 | 100.0% | 2.08 | 100.0% | 21.9 |
| 3b Rusher | `c3_t128_fork25` | 400 | `284-0-116` | **71.00%** | [66.5, 75.5] | 71.5% / 70.5% | +1.0 | 99.8% | 0.82 | 100.0% | 16.3 |
| 3b Rusher | `c3_post_e2_cross_t128` | 400 | `370-0-30` | **92.50%** | [89.5, 95.0] | 92.5% / 92.5% | +0.0 | 100.0% | 1.61 | 100.0% | 18.0 |
| 3b Rusher | `s1_stage2_unlocked` | 400 | `317-0-83` | **79.25%** | [75.5, 83.0] | 76.5% / 82.0% | -5.5 | 100.0% | 1.09 | 100.0% | 17.7 |
| 3b Rusher | `c3_t256_fork25` | 400 | `372-0-28` | **93.00%** | [90.5, 95.2] | 93.0% / 93.0% | +0.0 | 100.0% | 1.09 | 100.0% | 17.7 |

- **3a True V4 Farmers Mean WR:** `86.54%` | **3b 0-Farm V4 Rushers Mean WR:** `83.94%` | **Mean |seat_skew|:** `2.46pp`

## M4. Offside 0-Farm V5 Gauntlet (10 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 400 | `369-0-31` | **92.25%** | [89.5, 94.8] | -3.5 | **92.5%** (398g) | 50.0% (2g) | 100.0% | 1.21 | 14.1 |
| `exp_r17a_cross` | 400 | `245-0-155` | **61.25%** | [56.2, 66.0] | -6.5 | **61.4%** (399g) | 0.0% (1g) | 100.0% | 1.08 | 18.5 |
| `r17_s4_jugg_macro` | 400 | `389-0-11` | **97.25%** | [95.8, 98.8] | -0.5 | **97.2%** (400g) | N/A (0g) | 100.0% | 1.01 | 14.3 |
| `r17_s2_jugg_def` | 400 | `369-0-31` | **92.25%** | [89.5, 94.8] | +1.5 | **92.2%** (400g) | N/A (0g) | 100.0% | 1.08 | 14.0 |
| `r17_s1_gen` | 400 | `183-1-216` | **45.88%** | [41.2, 50.5] | +9.8 | **45.9%** (400g) | N/A (0g) | 99.8% | 1.15 | 18.7 |
| `r17_s3_tempo_jugg` | 400 | `98-0-302` | **24.50%** | [20.8, 28.5] | -2.0 | **24.5%** (400g) | N/A (0g) | 99.5% | 1.14 | 19.5 |
| `exp_r16_self` | 400 | `123-0-277` | **30.75%** | [26.5, 35.0] | +6.5 | **30.8%** (400g) | N/A (0g) | 100.0% | 1.15 | 15.0 |
| `r16_s6_counter_b` | 400 | `203-0-197` | **50.75%** | [46.0, 55.5] | -0.5 | **51.0%** (398g) | 0.0% (2g) | 100.0% | 1.04 | 16.7 |
| `r16_s1_gen` | 400 | `167-0-233` | **41.75%** | [36.8, 46.8] | -1.5 | **41.8%** (400g) | N/A (0g) | 100.0% | 1.05 | 19.0 |
| `r14_s2_jugg` | 400 | `387-0-13` | **96.75%** | [95.0, 98.2] | +0.5 | **96.7%** (397g) | 100.0% (3g) | 100.0% | 1.04 | 15.3 |

- **M4 Mean WR:** **63.34%** (Worst: `r17_s3_tempo_jugg` 24.50%) | **Max |seat_skew|:** `9.75pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **63.36%** `2529-1-1462` (3992g, 99.8% of M4, Wilson 95% CI [61.9, 64.8])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 50.00% `4-0-4` (8g, 0.2% of M4, Wilson 95% CI [21.5, 78.5])

## M5. Offside R16-R28 Late-Game Forks (`200` snaps = `100` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 400 | `267-0-133` | **66.75%** | [62.2, 71.2] | -4.5 | 8.94 | 0.09 | 0.000 | 27.6 | 70.2% |
| `c3_t256_fork25` (v4_spatial, primary) | 400 | `352-0-48` | **88.00%** | [84.2, 91.2] | -1.0 | 5.66 | 0.07 | 0.007 | 25.3 | 56.5% |
| `r16_s6_counter_b` (v5, reference) | 400 | `148-0-252` | **37.00%** | [32.8, 41.2] | +3.0 | 10.10 | 0.09 | 0.003 | 28.4 | 75.8% |

- **Strata:** `{'R16-18': 50, 'R19-21': 50, 'R22-24': 50, 'R25-28': 50}` | **Mean |seat_skew|:** `2.83pp`
