# Offside-Only Farming Acceptance Report (`tier=full`)

- **Checkpoint:** `ckpt_u500` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm\track1_ppo\ckpt_u500.pt`) | **Update:** `500` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0282` (rank **29/52**, range `[-0.061, +0.038]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `806.1s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.32% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.533/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 2.579/g | >= 3.0/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 98.75% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`6/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.32% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.533/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.254 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 2.579/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.75% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 95.12% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 78.75% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 60.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 20.52% | >= 45.0% | **FAIL** |
| M4 WR% \| Farmed (2-0+ >= 1) | 18.73% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock WR% | 25.12% | >= 50.0% | **FAIL** |

### Tier-1 PASS Gate: **FAIL** (`9/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.32% | >= 75.0% | **PASS** |
| M1 Farm% | 99.91% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.533/g | >= 1.8/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.254 | >= 0.7 | **FAIL** |
| M1 UpgFarmP1/g | 2.579/g | >= 3.5/g | **FAIL** |
| M1 Mean 1st 2-0 Round (R8+) | 10.28R | <= 8.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.016/g | >= 0.8/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 98.75% | >= 75.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 95.12% | >= 75.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 75.2% | >= 90.0% | **FAIL** |
| M2 10-Bot Gauntlet Worst Bot WR% | 48.75% | >= 75.0% | **FAIL** |
| M3a True V4 Farmers Mean WR% | 86.5% | >= 65.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 66.28% | >= 60.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 20.52% | >= 50.0% | **FAIL** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 18.73% | >= 50.0% | **FAIL** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 48.77% | >= 65.0% | **FAIL** |
| M4 Max \|seat_skew_pp\| | 6.0pp | <= 8.0pp | **PASS** |
| M5 Fork vs v5_randlock_anchor WR% | 25.12% | >= 55.0% | **FAIL** |
| M5 Fork vs c3_t256_fork25 WR% | 66.75% | >= 60.0% | **PASS** |
| M5 Mean \|seat_skew_pp\| | 2.25pp | <= 6.0pp | **PASS** |

### Tier-2 STRETCH Gate: **FAIL** (`5/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.32% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.533/g | >= 2.2/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.254 | >= 0.8 | **FAIL** |
| M1 UpgFarmP1/g | 2.579/g | >= 4.5/g | **FAIL** |
| M1 Mean 1st 2-0 Round (R8+) | 10.28R | <= 7.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.016/g | >= 1.5/g | **FAIL** |
| M1 Peak 4-2 BRFs/g \| R22+ | 0.0/g | >= 0.5/g | **FAIL** |
| M1 Farm-Sell-to-Defend% | 55.91% | >= 40.0% | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.75% | >= 85.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 95.12% | >= 85.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 75.2% | >= 95.0% | **FAIL** |
| M3a True V4 Farmers Mean WR% | 86.5% | >= 80.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 66.28% | >= 75.0% | **FAIL** |
| M4 10-V5 Gauntlet Mean WR% | 20.52% | >= 60.0% | **FAIL** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 18.73% | >= 60.0% | **FAIL** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 48.77% | >= 80.0% | **FAIL** |
| M4 Worst Member WR% | 5.5% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 25.12% | >= 65.0% | **FAIL** |
| M5 Fork vs c3_t256_fork25 WR% | 66.75% | >= 75.0% | **FAIL** |
| M5 Fork vs r16_s6_counter_b (ref) WR% | 12.75% | >= 55.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 9800 | 99.3% | 99.9% | 0.53 | 0.254 | 2.58 | 10.28 | 14.95 | 0.02 | 0.00 | 55.9% (2115/3783) | 55.27% (n=17797) | 0.00 | 0.00 | 15.3 (39%/0%) |
| **M2_Bots** | 2800 | 98.8% | 99.9% | 0.82 | 0.289 | 3.83 | 10.96 | 15.57 | 0.03 | 0.00 | 49.6% (905/1824) | 45.04% (n=8669) | 0.01 | 0.00 | 16.0 (54%/1%) |
| **M1_SelfPlay** | 200 | 100.0% | 100.0% | 0.65 | 0.252 | 2.95 | 7.62 | N/A | 0.00 | N/A | 16.7% (2/12) | 64.11% (n=598) | 0.00 | 0.00 | 17.2 (74%/0%) |
| **M3_V4** | 2800 | 99.9% | 100.0% | 0.29 | 0.133 | 1.86 | 8.90 | 12.47 | 0.01 | 0.00 | 38.4% (33/86) | 63.83% (n=5037) | 0.00 | 0.00 | 13.7 (4%/0%) |
| **M4_V5_Gauntlet** | 4000 | 99.3% | 99.8% | 0.49 | 0.314 | 2.19 | 10.25 | 16.08 | 0.01 | 0.00 | 63.1% (1175/1861) | 66.80% (n=3493) | 0.00 | 0.00 | 15.9 (52%/0%) |
| **M5_Forks** | 1200 | 0.0% | 88.0% | 2.35 | 2.331 | 0.14 | 20.72 | 20.43 | 0.86 | 0.08 | 75.6% (489/647) | N/A | 7.80 | 0.04 | 26.6 (92%/70%) |

- **Self-Play Symmetry Canary (`200g`):** P0 `W-D-L=91-0-109` | P0=45.50% vs P1=54.50% | `seat_skew=-9.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 400 | `395-0-5` | **98.75%** | [97.1, 99.5] | [97.5, 99.8] | 100.0% | 0.85 | 0.376 | 11.4 | 15.5% |
| `R13Punisher (mode=32)` | 400 | `380-1-19` | **95.12%** | [92.5, 96.8] | [93.0, 97.0] | 100.0% | 0.72 | 0.336 | 10.8 | 4.2% |
| **10-Bot Gauntlet (Macro / Pooled)** | 2000 | `1503-2-495` | **75.20%** (75.20%) | [73.3, 77.0] | [73.3, 77.1] | 98.2% | 0.84 | 0.262 | 17.9 | 71.7% |

- **10-Bot Gauntlet Worst Bot:** `TFW` (48.75%) | **Best Bot:** `CBM` (97.50%)
- **Per-Bot WR%:** `Grandmaster`=73.0%, `GreedyBot`=63.0%, `ProFarm`=87.5%, `FarmAllOut`=71.0%, `NFM`=68.0%, `HFI`=84.0%, `NFI`=82.0%, `TFW`=48.8%, `CBM`=97.5%, `NIV`=77.2%

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 400 | `315-0-85` | **78.75%** | [74.5, 83.0] | 75.0% / 82.5% | -7.5 | 100.0% | 0.03 | 100.0% | 14.8 |
| 3a Farmer | `v4_champ_v3` | 400 | `324-0-76` | **81.00%** | [76.8, 84.8] | 80.5% / 81.5% | -1.0 | 99.5% | 0.56 | 100.0% | 14.7 |
| 3a Farmer | `baked_W` | 400 | `399-0-1` | **99.75%** | [99.2, 100.0] | 99.5% / 100.0% | -0.5 | 100.0% | 0.93 | 100.0% | 12.8 |
| 3b Rusher | `c3_t128_fork25` | 400 | `240-0-160` | **60.00%** | [55.0, 65.0] | 58.5% / 61.5% | -3.0 | 99.8% | 0.03 | 100.0% | 12.3 |
| 3b Rusher | `c3_post_e2_cross_t128` | 400 | `361-0-39` | **90.25%** | [87.2, 93.0] | 92.0% / 88.5% | +3.5 | 100.0% | 0.48 | 100.0% | 13.5 |
| 3b Rusher | `s1_stage2_unlocked` | 400 | `224-1-175` | **56.12%** | [51.4, 60.8] | 57.8% / 54.5% | +3.2 | 99.8% | 0.01 | 100.0% | 13.9 |
| 3b Rusher | `c3_t256_fork25` | 400 | `235-0-165` | **58.75%** | [53.8, 63.8] | 57.5% / 60.0% | -2.5 | 100.0% | 0.01 | 100.0% | 13.6 |

- **3a True V4 Farmers Mean WR:** `86.50%` | **3b 0-Farm V4 Rushers Mean WR:** `66.28%` | **Mean |seat_skew|:** `3.04pp`

## M4. Offside 0-Farm V5 Gauntlet (10 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 400 | `174-0-226` | **43.50%** | [38.2, 48.5] | +2.0 | **46.1%** (243g) | 39.5% (157g) | 100.0% | 0.61 | 14.6 |
| `exp_r17a_cross` | 400 | `40-0-360` | **10.00%** | [7.2, 12.8] | +6.0 | **5.1%** (117g) | 12.0% (283g) | 99.2% | 0.29 | 17.0 |
| `r17_s4_jugg_macro` | 400 | `98-2-300` | **24.75%** | [20.6, 29.0] | -1.0 | **22.2%** (259g) | 29.4% (141g) | 99.2% | 0.65 | 17.4 |
| `r17_s2_jugg_def` | 400 | `105-0-295` | **26.25%** | [22.2, 30.5] | -5.5 | **26.9%** (249g) | 25.2% (151g) | 99.2% | 0.62 | 14.7 |
| `r17_s1_gen` | 400 | `22-0-378` | **5.50%** | [3.5, 7.8] | +1.0 | **3.7%** (161g) | 6.7% (239g) | 99.0% | 0.40 | 17.1 |
| `r17_s3_tempo_jugg` | 400 | `52-0-348` | **13.00%** | [9.8, 16.2] | -5.0 | **7.4%** (298g) | 29.4% (102g) | 99.8% | 0.78 | 16.9 |
| `exp_r16_self` | 400 | `103-0-297` | **25.75%** | [21.5, 30.0] | +0.5 | **17.5%** (114g) | 29.0% (286g) | 99.8% | 0.28 | 14.9 |
| `r16_s6_counter_b` | 400 | `55-0-345` | **13.75%** | [10.5, 17.2] | -0.5 | **8.8%** (147g) | 16.6% (253g) | 97.5% | 0.37 | 14.9 |
| `r16_s1_gen` | 400 | `41-0-359` | **10.25%** | [7.2, 13.2] | +0.5 | **9.7%** (165g) | 10.6% (235g) | 99.2% | 0.41 | 16.9 |
| `r14_s2_jugg` | 400 | `130-0-270` | **32.50%** | [28.0, 37.0] | +3.0 | **23.2%** (198g) | 41.6% (202g) | 100.0% | 0.49 | 15.3 |

- **M4 Mean WR:** **20.52%** (Worst: `r17_s1_gen` 5.50%) | **Max |seat_skew|:** `6.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **18.73%** `365-1-1585` (1951g, 48.8% of M4, Wilson 95% CI [17.1, 20.5])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 22.23% `455-1-1593` (2049g, 51.2% of M4, Wilson 95% CI [20.5, 24.1])

## M5. Offside R16-R28 Late-Game Forks (`200` snaps = `100` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 400 | `100-1-299` | **25.12%** | [21.1, 29.4] | +1.8 | 8.57 | 0.04 | 0.025 | 27.0 | 66.2% |
| `c3_t256_fork25` (v4_spatial, primary) | 400 | `267-0-133` | **66.75%** | [61.8, 71.5] | +2.5 | 5.86 | 0.04 | 0.022 | 25.8 | 56.8% |
| `r16_s6_counter_b` (v5, reference) | 400 | `51-0-349` | **12.75%** | [9.8, 16.0] | -2.5 | 8.97 | 0.05 | 0.028 | 27.0 | 62.5% |

- **Strata:** `{'R16-18': 50, 'R19-21': 50, 'R22-24': 50, 'R25-28': 50}` | **Mean |seat_skew|:** `2.25pp`
