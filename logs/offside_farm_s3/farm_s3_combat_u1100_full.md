# Offside-Only Farming Acceptance Report (`tier=full`)

- **Checkpoint:** `ckpt_u1100` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s3\farm_s3_combat\ckpt_u1100.pt`) | **Update:** `1100` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0209` (rank **18/52**, range `[-0.128, +0.059]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `983.7s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.71% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.269/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.944/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.75% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.71% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.269/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.645 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 3.944/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.75% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 94.75% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 91.5% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 81.75% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 60.62% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 60.61% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 67.75% | >= 50.0% | **PASS** |

### Tier-1 PASS Gate: **FAIL** (`15/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.71% | >= 75.0% | **PASS** |
| M1 Farm% | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.269/g | >= 1.8/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.645 | >= 0.7 | **FAIL** |
| M1 UpgFarmP1/g | 3.944/g | >= 3.5/g | **PASS** |
| M1 Mean 1st 2-0 Round (R8+) | 7.79R | <= 8.5R | **PASS** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.214/g | >= 0.8/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 98.75% | >= 75.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 94.75% | >= 75.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 89.28% | >= 90.0% | **FAIL** |
| M2 10-Bot Gauntlet Worst Bot WR% | 76.5% | >= 75.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 89.58% | >= 65.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 85.75% | >= 60.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 60.62% | >= 50.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 60.61% | >= 50.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 99.9% | >= 65.0% | **PASS** |
| M4 Max \|seat_skew_pp\| | 11.5pp | <= 8.0pp | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 67.75% | >= 55.0% | **PASS** |
| M5 Fork vs c3_t256_fork25 WR% | 87.38% | >= 60.0% | **PASS** |
| M5 Mean \|seat_skew_pp\| | 2.5pp | <= 6.0pp | **PASS** |

### Tier-2 STRETCH Gate: **FAIL** (`11/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.71% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.269/g | >= 2.2/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.645 | >= 0.8 | **FAIL** |
| M1 UpgFarmP1/g | 3.944/g | >= 4.5/g | **FAIL** |
| M1 Mean 1st 2-0 Round (R8+) | 7.79R | <= 7.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.214/g | >= 1.5/g | **FAIL** |
| M1 Peak 4-2 BRFs/g \| R22+ | 0.0/g | >= 0.5/g | **FAIL** |
| M1 Farm-Sell-to-Defend% | 90.99% | >= 40.0% | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.75% | >= 85.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 94.75% | >= 85.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 89.28% | >= 95.0% | **FAIL** |
| M3a True V4 Farmers Mean WR% | 89.58% | >= 80.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 85.75% | >= 75.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 60.62% | >= 60.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 60.61% | >= 60.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 99.9% | >= 80.0% | **PASS** |
| M4 Worst Member WR% | 14.62% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 67.75% | >= 65.0% | **PASS** |
| M5 Fork vs c3_t256_fork25 WR% | 87.38% | >= 75.0% | **PASS** |
| M5 Fork vs r16_s6_counter_b (ref) WR% | 41.62% | >= 55.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 9800 | 99.7% | 100.0% | 1.27 | 0.645 | 3.94 | 7.79 | 9.82 | 0.21 | 0.00 | 91.0% (9023/9916) | 95.08% (n=5226) | 1.59 | 0.00 | 18.5 (72%/11%) |
| **M2_Bots** | 2800 | 99.9% | 100.0% | 1.64 | 0.601 | 5.44 | 7.33 | 9.66 | 0.30 | 0.00 | 88.0% (3015/3424) | 95.74% (n=1943) | 2.13 | 0.00 | 20.2 (98%/20%) |
| **M1_SelfPlay** | 200 | 100.0% | 100.0% | 2.04 | 0.634 | 6.22 | 6.75 | 9.17 | 0.92 | 0.00 | 95.1% (443/466) | 97.98% (n=205) | 12.03 | 0.00 | 27.9 (100%/92%) |
| **M3_V4** | 2800 | 100.0% | 100.0% | 1.19 | 0.485 | 4.17 | 8.25 | 9.91 | 0.19 | 0.00 | 89.5% (2358/2636) | 94.93% (n=2847) | 1.17 | 0.00 | 18.1 (71%/9%) |
| **M4_V5_Gauntlet** | 4000 | 99.4% | 100.0% | 1.03 | 0.788 | 2.62 | 7.86 | 13.11 | 0.05 | 0.00 | 94.6% (3207/3390) | 88.80% (n=231) | 0.99 | 0.00 | 17.1 (53%/3%) |
| **M5_Forks** | 1200 | 0.0% | 88.1% | 2.34 | 2.124 | 0.26 | 20.70 | 20.43 | 0.81 | 0.05 | 89.7% (650/725) | N/A | 7.64 | 0.07 | 26.7 (95%/74%) |

- **Self-Play Symmetry Canary (`200g`):** P0 `W-D-L=108-1-91` | P0=54.25% vs P1=45.75% | `seat_skew=+8.50pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 400 | `395-0-5` | **98.75%** | [97.1, 99.5] | [97.5, 99.8] | 100.0% | 2.00 | 0.905 | 22.7 | 100.0% |
| `R13Punisher (mode=32)` | 400 | `379-0-21` | **94.75%** | [92.1, 96.5] | [92.5, 96.8] | 100.0% | 2.00 | 0.847 | 19.2 | 96.8% |
| **10-Bot Gauntlet (Macro / Pooled)** | 2000 | `1785-1-214` | **89.28%** (89.28%) | [87.8, 90.6] | [87.9, 90.5] | 99.8% | 1.49 | 0.491 | 19.9 | 98.4% |

- **10-Bot Gauntlet Worst Bot:** `GreedyBot` (76.50%) | **Best Bot:** `NFM` (100.00%)
- **Per-Bot WR%:** `Grandmaster`=79.0%, `GreedyBot`=76.5%, `ProFarm`=85.5%, `FarmAllOut`=87.2%, `NFM`=100.0%, `HFI`=89.0%, `NFI`=100.0%, `TFW`=80.5%, `CBM`=96.0%, `NIV`=99.0%

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 400 | `366-0-34` | **91.50%** | [88.8, 94.0] | 92.5% / 90.5% | +2.0 | 100.0% | 1.05 | 100.0% | 18.4 |
| 3a Farmer | `v4_champ_v3` | 400 | `311-0-89` | **77.75%** | [73.5, 82.0] | 73.0% / 82.5% | -9.5 | 100.0% | 1.08 | 100.0% | 17.7 |
| 3a Farmer | `baked_W` | 400 | `398-0-2` | **99.50%** | [98.8, 100.0] | 99.5% / 99.5% | +0.0 | 100.0% | 2.01 | 100.0% | 22.1 |
| 3b Rusher | `c3_t128_fork25` | 400 | `327-0-73` | **81.75%** | [77.5, 85.5] | 81.0% / 82.5% | -1.5 | 100.0% | 0.88 | 100.0% | 16.6 |
| 3b Rusher | `c3_post_e2_cross_t128` | 400 | `343-0-57` | **85.75%** | [82.2, 89.0] | 85.0% / 86.5% | -1.5 | 99.8% | 1.60 | 100.0% | 16.7 |
| 3b Rusher | `s1_stage2_unlocked` | 400 | `328-0-72` | **82.00%** | [78.5, 85.2] | 80.5% / 83.5% | -3.0 | 100.0% | 0.96 | 100.0% | 17.9 |
| 3b Rusher | `c3_t256_fork25` | 400 | `374-0-26` | **93.50%** | [91.0, 96.0] | 92.5% / 94.5% | -2.0 | 100.0% | 0.79 | 100.0% | 17.4 |

- **3a True V4 Farmers Mean WR:** `89.58%` | **3b 0-Farm V4 Rushers Mean WR:** `85.75%` | **Mean |seat_skew|:** `2.79pp`

## M4. Offside 0-Farm V5 Gauntlet (10 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 400 | `391-0-9` | **97.75%** | [96.2, 99.0] | -2.5 | **97.7%** (399g) | 100.0% (1g) | 99.8% | 1.02 | 14.7 |
| `exp_r17a_cross` | 400 | `200-5-195` | **50.62%** | [45.6, 55.5] | +6.8 | **50.5%** (399g) | 100.0% (1g) | 99.8% | 1.03 | 18.8 |
| `r17_s4_jugg_macro` | 400 | `388-0-12` | **97.00%** | [95.0, 98.8] | -1.0 | **97.0%** (400g) | N/A (0g) | 99.5% | 1.01 | 14.5 |
| `r17_s2_jugg_def` | 400 | `388-0-12` | **97.00%** | [95.2, 98.5] | +0.0 | **97.0%** (400g) | N/A (0g) | 99.8% | 1.01 | 14.3 |
| `r17_s1_gen` | 400 | `109-0-291` | **27.25%** | [23.0, 31.8] | -0.5 | **27.2%** (400g) | N/A (0g) | 99.0% | 1.01 | 18.7 |
| `r17_s3_tempo_jugg` | 400 | `119-0-281` | **29.75%** | [25.2, 34.2] | -5.5 | **29.8%** (400g) | N/A (0g) | 99.8% | 1.08 | 21.1 |
| `exp_r16_self` | 400 | `193-0-207` | **48.25%** | [43.5, 53.0] | +0.5 | **48.2%** (400g) | N/A (0g) | 99.2% | 1.08 | 16.0 |
| `r16_s6_counter_b` | 400 | `195-0-205` | **48.75%** | [44.2, 53.2] | -11.5 | **48.8%** (400g) | N/A (0g) | 99.0% | 1.00 | 17.4 |
| `r16_s1_gen` | 400 | `58-1-341` | **14.62%** | [11.2, 18.0] | -0.8 | **14.7%** (399g) | 0.0% (1g) | 100.0% | 1.00 | 19.1 |
| `r14_s2_jugg` | 400 | `381-0-19` | **95.25%** | [93.0, 97.2] | -1.5 | **95.2%** (399g) | 100.0% (1g) | 98.5% | 1.01 | 16.2 |

- **M4 Mean WR:** **60.62%** (Worst: `r16_s1_gen` 14.62%) | **Max |seat_skew|:** `11.50pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **60.61%** `2419-6-1571` (3996g, 99.9% of M4, Wilson 95% CI [59.1, 62.1])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 75.00% `3-0-1` (4g, 0.1% of M4, Wilson 95% CI [30.1, 95.4])

## M5. Offside R16-R28 Late-Game Forks (`200` snaps = `100` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 400 | `271-0-129` | **67.75%** | [63.2, 72.5] | +4.5 | 8.62 | 0.06 | 0.005 | 27.4 | 68.2% |
| `c3_t256_fork25` (v4_spatial, primary) | 400 | `349-1-50` | **87.38%** | [83.6, 90.9] | +0.8 | 5.02 | 0.07 | 0.005 | 24.7 | 53.5% |
| `r16_s6_counter_b` (v5, reference) | 400 | `166-1-233` | **41.62%** | [37.0, 46.4] | +2.2 | 9.29 | 0.09 | 0.015 | 27.9 | 70.5% |

- **Strata:** `{'R16-18': 50, 'R19-21': 50, 'R22-24': 50, 'R25-28': 50}` | **Mean |seat_skew|:** `2.50pp`
