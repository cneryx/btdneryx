# Offside-Only Farming Acceptance Report (`tier=full`)

- **Checkpoint:** `ckpt_u950` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s4\farm_s4_wB\ckpt_u950.pt`) | **Update:** `950` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0535` (rank **28/52**, range `[-0.142, +0.053]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `907.4s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 94.16% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.244/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.646/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.75% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 94.16% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.244/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.597 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 3.646/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.75% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 96.75% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 96.75% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 88.75% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 73.59% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 73.59% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 62.5% | >= 50.0% | **PASS** |

### Tier-1 PASS Gate: **FAIL** (`17/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 94.16% | >= 75.0% | **PASS** |
| M1 Farm% | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.244/g | >= 1.8/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.597 | >= 0.7 | **FAIL** |
| M1 UpgFarmP1/g | 3.646/g | >= 3.5/g | **PASS** |
| M1 Mean 1st 2-0 Round (R8+) | 7.84R | <= 8.5R | **PASS** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.044/g | >= 0.8/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 98.75% | >= 75.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 96.75% | >= 75.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 97.53% | >= 90.0% | **PASS** |
| M2 10-Bot Gauntlet Worst Bot WR% | 89.5% | >= 75.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 90.33% | >= 65.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 93.81% | >= 60.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 73.59% | >= 50.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 73.59% | >= 50.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 99.92% | >= 65.0% | **PASS** |
| M4 Max \|seat_skew_pp\| | 6.5pp | <= 8.0pp | **PASS** |
| M5 Fork vs v5_randlock_anchor WR% | 62.5% | >= 55.0% | **PASS** |
| M5 Fork vs c3_t256_fork25 WR% | 84.0% | >= 60.0% | **PASS** |
| M5 Mean \|seat_skew_pp\| | 1.0pp | <= 6.0pp | **PASS** |

### Tier-2 STRETCH Gate: **FAIL** (`11/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 94.16% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.244/g | >= 2.2/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.597 | >= 0.8 | **FAIL** |
| M1 UpgFarmP1/g | 3.646/g | >= 4.5/g | **FAIL** |
| M1 Mean 1st 2-0 Round (R8+) | 7.84R | <= 7.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.044/g | >= 1.5/g | **FAIL** |
| M1 Peak 4-2 BRFs/g \| R22+ | 0.0/g | >= 0.5/g | **FAIL** |
| M1 Farm-Sell-to-Defend% | 83.58% | >= 40.0% | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.75% | >= 85.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 96.75% | >= 85.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 97.53% | >= 95.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 90.33% | >= 80.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 93.81% | >= 75.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 73.59% | >= 60.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 73.59% | >= 60.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 99.92% | >= 80.0% | **PASS** |
| M4 Worst Member WR% | 40.88% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 62.5% | >= 65.0% | **FAIL** |
| M5 Fork vs c3_t256_fork25 WR% | 84.0% | >= 75.0% | **PASS** |
| M5 Fork vs r16_s6_counter_b (ref) WR% | 33.0% | >= 55.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 9800 | 94.2% | 100.0% | 1.24 | 0.597 | 3.65 | 7.84 | 10.45 | 0.04 | 0.00 | 83.6% (11017/13181) | 94.48% (n=4186) | 1.65 | 0.00 | 18.2 (74%/9%) |
| **M2_Bots** | 2800 | 89.6% | 100.0% | 1.60 | 0.602 | 5.02 | 7.44 | 9.98 | 0.10 | 0.00 | 80.9% (3014/3724) | 93.27% (n=2035) | 1.50 | 0.00 | 19.5 (99%/11%) |
| **M1_SelfPlay** | 200 | 81.5% | 100.0% | 1.49 | 0.518 | 4.97 | 7.08 | 10.93 | 0.01 | 0.00 | 91.8% (336/366) | 97.04% (n=85) | 11.26 | 0.00 | 27.1 (100%/82%) |
| **M3_V4** | 2800 | 92.0% | 100.0% | 1.16 | 0.533 | 3.63 | 8.45 | 10.26 | 0.02 | 0.00 | 87.4% (2232/2555) | 94.39% (n=809) | 0.97 | 0.00 | 17.6 (85%/2%) |
| **M4_V5_Gauntlet** | 4000 | 99.5% | 100.0% | 1.04 | 0.641 | 2.63 | 7.73 | 15.67 | 0.00 | 0.00 | 83.2% (5435/6536) | 96.30% (n=1257) | 1.73 | 0.00 | 17.2 (48%/8%) |
| **M5_Forks** | 1200 | 0.0% | 86.7% | 2.35 | 2.326 | 0.10 | 20.72 | 20.43 | 0.84 | 0.06 | 88.0% (639/726) | N/A | 8.72 | 0.07 | 27.3 (92%/75%) |

- **Self-Play Symmetry Canary (`200g`):** P0 `W-D-L=100-0-100` | P0=50.00% vs P1=50.00% | `seat_skew=+0.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 400 | `395-0-5` | **98.75%** | [97.1, 99.5] | [97.5, 99.8] | 100.0% | 2.07 | 0.939 | 21.7 | 99.5% |
| `R13Punisher (mode=32)` | 400 | `387-0-13` | **96.75%** | [94.5, 98.1] | [95.0, 98.5] | 100.0% | 1.99 | 0.718 | 18.9 | 96.2% |
| **10-Bot Gauntlet (Macro / Pooled)** | 2000 | `1950-1-49` | **97.53%** (97.52%) | [96.8, 98.1] | [96.8, 98.2] | 85.5% | 1.44 | 0.512 | 19.2 | 99.8% |

- **10-Bot Gauntlet Worst Bot:** `Grandmaster` (89.50%) | **Best Bot:** `NFM` (100.00%)
- **Per-Bot WR%:** `Grandmaster`=89.5%, `GreedyBot`=98.5%, `ProFarm`=98.0%, `FarmAllOut`=97.0%, `NFM`=100.0%, `HFI`=98.0%, `NFI`=99.5%, `TFW`=95.2%, `CBM`=100.0%, `NIV`=99.5%

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 400 | `387-0-13` | **96.75%** | [94.8, 98.5] | 95.5% / 98.0% | -2.5 | 85.0% | 0.99 | 100.0% | 18.0 |
| 3a Farmer | `v4_champ_v3` | 400 | `299-0-101` | **74.75%** | [70.2, 79.0] | 72.5% / 77.0% | -4.5 | 98.5% | 1.04 | 100.0% | 16.6 |
| 3a Farmer | `baked_W` | 400 | `398-0-2` | **99.50%** | [98.8, 100.0] | 99.0% / 100.0% | -1.0 | 99.2% | 2.03 | 100.0% | 18.6 |
| 3b Rusher | `c3_t128_fork25` | 400 | `355-0-45` | **88.75%** | [85.5, 91.8] | 86.5% / 91.0% | -4.5 | 83.5% | 1.02 | 100.0% | 17.6 |
| 3b Rusher | `c3_post_e2_cross_t128` | 400 | `360-0-40` | **90.00%** | [87.0, 92.8] | 90.5% / 89.5% | +1.0 | 92.2% | 1.01 | 100.0% | 16.1 |
| 3b Rusher | `s1_stage2_unlocked` | 400 | `394-0-6` | **98.50%** | [97.2, 99.5] | 98.5% / 98.5% | +0.0 | 93.2% | 1.01 | 100.0% | 18.0 |
| 3b Rusher | `c3_t256_fork25` | 400 | `392-0-8` | **98.00%** | [96.5, 99.2] | 98.5% / 97.5% | +1.0 | 92.2% | 1.00 | 100.0% | 18.0 |

- **3a True V4 Farmers Mean WR:** `90.33%` | **3b 0-Farm V4 Rushers Mean WR:** `93.81%` | **Mean |seat_skew|:** `2.07pp`

## M4. Offside 0-Farm V5 Gauntlet (10 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 400 | `374-0-26` | **93.50%** | [91.0, 96.0] | -1.0 | **93.5%** (400g) | N/A (0g) | 100.0% | 1.01 | 14.0 |
| `exp_r17a_cross` | 400 | `357-0-43` | **89.25%** | [86.2, 92.2] | -1.5 | **89.2%** (400g) | N/A (0g) | 99.0% | 1.04 | 18.9 |
| `r17_s4_jugg_macro` | 400 | `356-0-44` | **89.00%** | [85.8, 92.0] | +2.0 | **89.0%** (399g) | 100.0% (1g) | 99.5% | 1.00 | 14.3 |
| `r17_s2_jugg_def` | 400 | `371-0-29` | **92.75%** | [90.0, 95.2] | +3.5 | **92.8%** (400g) | N/A (0g) | 99.8% | 1.00 | 14.0 |
| `r17_s1_gen` | 400 | `221-0-179` | **55.25%** | [50.5, 60.2] | +2.5 | **55.2%** (400g) | N/A (0g) | 99.8% | 1.08 | 18.9 |
| `r17_s3_tempo_jugg` | 400 | `258-0-142` | **64.50%** | [59.8, 69.2] | +2.0 | **64.5%** (400g) | N/A (0g) | 98.5% | 1.17 | 24.7 |
| `exp_r16_self` | 400 | `181-0-219` | **45.25%** | [40.5, 50.2] | +4.5 | **45.2%** (400g) | N/A (0g) | 99.2% | 1.03 | 16.0 |
| `r16_s6_counter_b` | 400 | `163-1-236` | **40.88%** | [35.9, 46.0] | -1.8 | **41.0%** (399g) | 0.0% (1g) | 99.2% | 1.00 | 16.4 |
| `r16_s1_gen` | 400 | `289-0-111` | **72.25%** | [68.0, 76.5] | +6.5 | **72.2%** (400g) | N/A (0g) | 100.0% | 1.04 | 19.5 |
| `r14_s2_jugg` | 400 | `373-0-27` | **93.25%** | [90.8, 95.5] | -1.5 | **93.2%** (399g) | 100.0% (1g) | 100.0% | 1.01 | 15.1 |

- **M4 Mean WR:** **73.59%** (Worst: `r16_s6_counter_b` 40.88%) | **Max |seat_skew|:** `6.50pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **73.59%** `2941-1-1055` (3997g, 99.9% of M4, Wilson 95% CI [72.2, 74.9])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 66.67% `2-0-1` (3g, 0.1% of M4, Wilson 95% CI [20.8, 93.8])

## M5. Offside R16-R28 Late-Game Forks (`200` snaps = `100` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 400 | `250-0-150` | **62.50%** | [58.0, 67.0] | +1.0 | 9.36 | 0.06 | 0.013 | 27.9 | 71.2% |
| `c3_t256_fork25` (v4_spatial, primary) | 400 | `336-0-64` | **84.00%** | [79.5, 88.0] | +2.0 | 5.95 | 0.07 | 0.010 | 25.4 | 57.5% |
| `r16_s6_counter_b` (v5, reference) | 400 | `132-0-268` | **33.00%** | [28.8, 37.2] | +0.0 | 10.86 | 0.07 | 0.010 | 28.6 | 76.5% |

- **Strata:** `{'R16-18': 50, 'R19-21': 50, 'R22-24': 50, 'R25-28': 50}` | **Mean |seat_skew|:** `1.00pp`
