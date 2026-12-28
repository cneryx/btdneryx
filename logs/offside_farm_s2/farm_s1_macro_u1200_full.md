# Offside-Only Farming Acceptance Report (`tier=full`)

- **Checkpoint:** `ckpt_u1200` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s2\farm_s1_macro\ckpt_u1200.pt`) | **Update:** `1200` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0564` (rank **36/52**, range `[-0.087, +0.032]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `854.4s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 97.9% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.411/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 1.493/g | >= 3.0/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 97.75% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`6/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 97.9% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.411/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.185 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 1.493/g | >= 2.5/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 97.75% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 99.25% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 95.75% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 86.75% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 57.51% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 44.83% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock WR% | 48.12% | >= 50.0% | **FAIL** |

### Tier-1 PASS Gate: **FAIL** (`11/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 97.9% | >= 75.0% | **PASS** |
| M1 Farm% | 99.74% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.411/g | >= 1.8/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.185 | >= 0.7 | **FAIL** |
| M1 UpgFarmP1/g | 1.493/g | >= 3.5/g | **FAIL** |
| M1 Mean 1st 2-0 Round (R8+) | 14.6R | <= 8.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.029/g | >= 0.8/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 97.75% | >= 75.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 99.25% | >= 75.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 91.4% | >= 90.0% | **PASS** |
| M2 10-Bot Gauntlet Worst Bot WR% | 61.0% | >= 75.0% | **FAIL** |
| M3a True V4 Farmers Mean WR% | 93.08% | >= 65.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 92.44% | >= 60.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 57.51% | >= 50.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 44.83% | >= 50.0% | **FAIL** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 7.25% | >= 65.0% | **FAIL** |
| M4 Max \|seat_skew_pp\| | 6.0pp | <= 8.0pp | **PASS** |
| M5 Fork vs v5_randlock_anchor WR% | 48.12% | >= 55.0% | **FAIL** |
| M5 Fork vs c3_t256_fork25 WR% | 83.38% | >= 60.0% | **PASS** |
| M5 Mean \|seat_skew_pp\| | 1.92pp | <= 6.0pp | **PASS** |

### Tier-2 STRETCH Gate: **FAIL** (`7/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 97.9% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.411/g | >= 2.2/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.185 | >= 0.8 | **FAIL** |
| M1 UpgFarmP1/g | 1.493/g | >= 4.5/g | **FAIL** |
| M1 Mean 1st 2-0 Round (R8+) | 14.6R | <= 7.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.029/g | >= 1.5/g | **FAIL** |
| M1 Peak 4-2 BRFs/g \| R22+ | 0.0/g | >= 0.5/g | **FAIL** |
| M1 Farm-Sell-to-Defend% | 68.7% | >= 40.0% | **PASS** |
| M2 DfaRef (mode=26) WR% | 97.75% | >= 85.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 99.25% | >= 85.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 91.4% | >= 95.0% | **FAIL** |
| M3a True V4 Farmers Mean WR% | 93.08% | >= 80.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 92.44% | >= 75.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 57.51% | >= 60.0% | **FAIL** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 44.83% | >= 60.0% | **FAIL** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 7.25% | >= 80.0% | **FAIL** |
| M4 Worst Member WR% | 22.75% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 48.12% | >= 65.0% | **FAIL** |
| M5 Fork vs c3_t256_fork25 WR% | 83.38% | >= 75.0% | **PASS** |
| M5 Fork vs r16_s6_counter_b (ref) WR% | 31.37% | >= 55.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 9800 | 97.9% | 99.7% | 0.41 | 0.185 | 1.49 | 14.60 | 16.00 | 0.03 | 0.00 | 68.7% (2700/3930) | 64.09% (n=14085) | 0.46 | 0.00 | 16.4 (64%/1%) |
| **M2_Bots** | 2800 | 99.6% | 100.0% | 0.93 | 0.378 | 3.09 | 14.62 | 16.26 | 0.05 | 0.00 | 64.2% (1435/2237) | 63.97% (n=4380) | 0.57 | 0.00 | 18.8 (97%/4%) |
| **M1_SelfPlay** | 200 | 99.5% | 100.0% | 0.52 | 0.318 | 1.77 | 14.93 | 14.00 | 0.01 | N/A | 85.5% (112/131) | 72.88% (n=265) | 1.44 | 0.00 | 18.9 (98%/0%) |
| **M3_V4** | 2800 | 99.7% | 100.0% | 0.36 | 0.181 | 1.26 | 14.43 | 15.68 | 0.02 | 0.00 | 78.8% (431/547) | 57.61% (n=4881) | 0.70 | 0.00 | 17.4 (81%/1%) |
| **M4_V5_Gauntlet** | 4000 | 95.3% | 99.4% | 0.07 | 0.046 | 0.52 | 14.77 | N/A | 0.00 | N/A | 71.1% (722/1015) | 70.62% (n=4559) | 0.17 | 0.00 | 14.0 (26%/0%) |
| **M5_Forks** | 1200 | 0.0% | 87.9% | 2.35 | 2.103 | 0.26 | 20.67 | 20.43 | 0.83 | 0.07 | 62.4% (503/806) | N/A | 5.08 | 0.01 | 26.0 (94%/75%) |

- **Self-Play Symmetry Canary (`200g`):** P0 `W-D-L=90-4-106` | P0=46.00% vs P1=54.00% | `seat_skew=-8.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 400 | `391-0-9` | **97.75%** | [95.8, 98.8] | [96.2, 99.0] | 100.0% | 1.39 | 0.635 | 19.9 | 100.0% |
| `R13Punisher (mode=32)` | 400 | `397-0-3` | **99.25%** | [97.8, 99.7] | [98.2, 100.0] | 100.0% | 0.45 | 0.198 | 17.8 | 87.8% |
| **10-Bot Gauntlet (Macro / Pooled)** | 2000 | `1828-0-172` | **91.40%** (91.40%) | [90.1, 92.5] | [90.2, 92.6] | 99.5% | 0.94 | 0.363 | 18.8 | 98.8% |

- **10-Bot Gauntlet Worst Bot:** `ProFarm` (61.00%) | **Best Bot:** `HFI` (100.00%)
- **Per-Bot WR%:** `Grandmaster`=78.5%, `GreedyBot`=94.0%, `ProFarm`=61.0%, `FarmAllOut`=98.0%, `NFM`=95.5%, `HFI`=100.0%, `NFI`=95.5%, `TFW`=92.5%, `CBM`=100.0%, `NIV`=99.0%

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 400 | `383-0-17` | **95.75%** | [93.8, 97.8] | 96.0% / 95.5% | +0.5 | 99.8% | 0.07 | 100.0% | 17.3 |
| 3a Farmer | `v4_champ_v3` | 400 | `339-0-61` | **84.75%** | [81.2, 88.2] | 84.5% / 85.0% | -0.5 | 100.0% | 0.42 | 100.0% | 17.3 |
| 3a Farmer | `baked_W` | 400 | `395-0-5` | **98.75%** | [97.5, 99.8] | 99.5% / 98.0% | +1.5 | 100.0% | 1.64 | 100.0% | 18.5 |
| 3b Rusher | `c3_t128_fork25` | 400 | `347-0-53` | **86.75%** | [83.5, 90.0] | 87.0% / 86.5% | +0.5 | 99.5% | 0.12 | 100.0% | 15.8 |
| 3b Rusher | `c3_post_e2_cross_t128` | 400 | `371-0-29` | **92.75%** | [90.0, 95.2] | 91.5% / 94.0% | -2.5 | 99.2% | 0.10 | 100.0% | 17.1 |
| 3b Rusher | `s1_stage2_unlocked` | 400 | `382-0-18` | **95.50%** | [93.5, 97.2] | 95.0% / 96.0% | -1.0 | 99.5% | 0.15 | 100.0% | 17.9 |
| 3b Rusher | `c3_t256_fork25` | 400 | `379-0-21` | **94.75%** | [92.5, 96.8] | 94.0% / 95.5% | -1.5 | 99.8% | 0.04 | 100.0% | 17.5 |

- **3a True V4 Farmers Mean WR:** `93.08%` | **3b 0-Farm V4 Rushers Mean WR:** `92.44%` | **Mean |seat_skew|:** `1.14pp`

## M4. Offside 0-Farm V5 Gauntlet (10 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 400 | `368-0-32` | **92.00%** | [89.5, 94.5] | -2.0 | **87.2%** (39g) | 92.5% (361g) | 98.2% | 0.10 | 12.7 |
| `exp_r17a_cross` | 400 | `100-0-300` | **25.00%** | [20.8, 29.2] | -4.0 | **16.9%** (89g) | 27.3% (311g) | 94.2% | 0.22 | 16.8 |
| `r17_s4_jugg_macro` | 400 | `285-1-114` | **71.38%** | [66.6, 76.1] | +1.2 | **54.8%** (31g) | 72.8% (369g) | 92.2% | 0.08 | 13.9 |
| `r17_s2_jugg_def` | 400 | `304-0-96` | **76.00%** | [71.8, 80.0] | +3.0 | **65.7%** (35g) | 77.0% (365g) | 98.5% | 0.09 | 13.2 |
| `r17_s1_gen` | 400 | `91-0-309` | **22.75%** | [18.8, 27.0] | -5.5 | **21.1%** (19g) | 22.8% (381g) | 96.0% | 0.05 | 16.0 |
| `r17_s3_tempo_jugg` | 400 | `316-0-84` | **79.00%** | [75.0, 83.0] | +4.0 | **56.5%** (23g) | 80.4% (377g) | 94.2% | 0.06 | 12.8 |
| `exp_r16_self` | 400 | `127-0-273` | **31.75%** | [27.2, 36.3] | -3.5 | **100.0%** (1g) | 31.6% (399g) | 95.0% | 0.00 | 13.4 |
| `r16_s6_counter_b` | 400 | `225-0-175` | **56.25%** | [51.2, 61.2] | +5.5 | **45.5%** (11g) | 56.6% (389g) | 91.0% | 0.03 | 12.5 |
| `r16_s1_gen` | 400 | `156-0-244` | **39.00%** | [34.2, 43.8] | +5.0 | **10.0%** (20g) | 40.5% (380g) | 95.2% | 0.05 | 14.9 |
| `r14_s2_jugg` | 400 | `328-0-72` | **82.00%** | [78.2, 85.5] | -6.0 | **72.7%** (22g) | 82.5% (378g) | 98.8% | 0.06 | 13.9 |

- **M4 Mean WR:** **57.51%** (Worst: `r17_s1_gen` 22.75%) | **Max |seat_skew|:** `6.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **44.83%** `130-0-160` (290g, 7.2% of M4, Wilson 95% CI [39.2, 50.6])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 58.50% `2170-1-1539` (3710g, 92.8% of M4, Wilson 95% CI [56.9, 60.1])

## M5. Offside R16-R28 Late-Game Forks (`200` snaps = `100` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 400 | `192-1-207` | **48.12%** | [43.2, 53.1] | +1.2 | 5.89 | 0.01 | 0.018 | 26.5 | 69.8% |
| `c3_t256_fork25` (v4_spatial, primary) | 400 | `333-1-66` | **83.38%** | [79.6, 86.9] | +1.2 | 4.14 | 0.01 | 0.018 | 24.9 | 54.0% |
| `r16_s6_counter_b` (v5, reference) | 400 | `125-1-274` | **31.37%** | [27.0, 35.9] | -3.2 | 5.21 | 0.01 | 0.020 | 26.5 | 70.8% |

- **Strata:** `{'R16-18': 50, 'R19-21': 50, 'R22-24': 50, 'R25-28': 50}` | **Mean |seat_skew|:** `1.92pp`
