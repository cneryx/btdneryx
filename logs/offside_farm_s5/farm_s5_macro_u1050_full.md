# Offside-Only Farming Acceptance Report (`tier=full`)

- **Checkpoint:** `ckpt_u1050` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s5\farm_s5_macro\ckpt_u1050.pt`) | **Update:** `1050` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0381` (rank **24/52**, range `[-0.124, +0.084]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `853.9s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.281/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.788/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 97.25% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.281/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.629 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 3.788/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 97.25% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 96.5% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 98.25% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 75.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 55.15% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 55.12% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 55.5% | >= 50.0% | **PASS** |

### Tier-1 PASS Gate: **FAIL** (`16/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 75.0% | **PASS** |
| M1 Farm% | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.281/g | >= 1.8/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.629 | >= 0.7 | **FAIL** |
| M1 UpgFarmP1/g | 3.788/g | >= 3.5/g | **PASS** |
| M1 Mean 1st 2-0 Round (R8+) | 7.96R | <= 8.5R | **PASS** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.025/g | >= 0.8/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 97.25% | >= 75.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 96.5% | >= 75.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 96.0% | >= 90.0% | **PASS** |
| M2 10-Bot Gauntlet Worst Bot WR% | 83.5% | >= 75.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 97.33% | >= 65.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 90.53% | >= 60.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 55.15% | >= 50.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 55.12% | >= 50.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 99.83% | >= 65.0% | **PASS** |
| M4 Max \|seat_skew_pp\| | 8.5pp | <= 8.0pp | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 55.5% | >= 55.0% | **PASS** |
| M5 Fork vs c3_t256_fork25 WR% | 78.0% | >= 60.0% | **PASS** |
| M5 Mean \|seat_skew_pp\| | 3.83pp | <= 6.0pp | **PASS** |

### Tier-2 STRETCH Gate: **FAIL** (`9/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.281/g | >= 2.2/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.629 | >= 0.8 | **FAIL** |
| M1 UpgFarmP1/g | 3.788/g | >= 4.5/g | **FAIL** |
| M1 Mean 1st 2-0 Round (R8+) | 7.96R | <= 7.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.025/g | >= 1.5/g | **FAIL** |
| M1 Peak 4-2 BRFs/g \| R22+ | 0.0/g | >= 0.5/g | **FAIL** |
| M1 Farm-Sell-to-Defend% | 94.87% | >= 40.0% | **PASS** |
| M2 DfaRef (mode=26) WR% | 97.25% | >= 85.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 96.5% | >= 85.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 96.0% | >= 95.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 97.33% | >= 80.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 90.53% | >= 75.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 55.15% | >= 60.0% | **FAIL** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 55.12% | >= 60.0% | **FAIL** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 99.83% | >= 80.0% | **PASS** |
| M4 Worst Member WR% | 14.0% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 55.5% | >= 65.0% | **FAIL** |
| M5 Fork vs c3_t256_fork25 WR% | 78.0% | >= 75.0% | **PASS** |
| M5 Fork vs r16_s6_counter_b (ref) WR% | 31.25% | >= 55.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 9800 | 100.0% | 100.0% | 1.28 | 0.629 | 3.79 | 7.96 | 11.92 | 0.03 | 0.00 | 94.9% (8691/9161) | 88.07% (n=11208) | 0.69 | 0.00 | 17.7 (71%/7%) |
| **M2_Bots** | 2800 | 100.0% | 100.0% | 1.69 | 0.634 | 5.10 | 7.36 | 11.55 | 0.04 | 0.00 | 88.3% (1729/1959) | 84.29% (n=3350) | 0.73 | 0.00 | 20.0 (99%/21%) |
| **M1_SelfPlay** | 200 | 100.0% | 100.0% | 1.95 | 0.635 | 5.96 | 7.38 | 15.70 | 0.01 | 0.00 | 99.5% (401/403) | 92.81% (n=213) | 2.00 | 0.00 | 19.6 (99%/3%) |
| **M3_V4** | 2800 | 100.0% | 100.0% | 1.13 | 0.571 | 3.45 | 8.06 | 10.79 | 0.02 | 0.00 | 97.2% (1795/1847) | 92.15% (n=3061) | 0.79 | 0.00 | 17.6 (87%/2%) |
| **M4_V5_Gauntlet** | 4000 | 100.0% | 100.0% | 1.06 | 0.666 | 2.99 | 8.34 | 13.64 | 0.01 | 0.00 | 96.2% (4766/4952) | 87.89% (n=4584) | 0.53 | 0.00 | 16.1 (39%/2%) |
| **M5_Forks** | 1200 | 0.0% | 85.4% | 2.36 | 2.358 | 0.18 | 20.80 | 20.44 | 0.86 | 0.06 | 80.8% (530/656) | N/A | 7.66 | 0.03 | 27.3 (96%/76%) |

- **Self-Play Symmetry Canary (`200g`):** P0 `W-D-L=102-0-98` | P0=51.00% vs P1=49.00% | `seat_skew=+2.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 400 | `389-0-11` | **97.25%** | [95.1, 98.5] | [95.5, 98.8] | 100.0% | 2.21 | 0.984 | 24.5 | 100.0% |
| `R13Punisher (mode=32)` | 400 | `386-0-14` | **96.50%** | [94.2, 97.9] | [94.5, 98.2] | 100.0% | 1.80 | 0.713 | 18.4 | 98.8% |
| **10-Bot Gauntlet (Macro / Pooled)** | 2000 | `1920-0-80` | **96.00%** (96.00%) | [95.0, 96.8] | [95.1, 96.8] | 100.0% | 1.56 | 0.549 | 19.4 | 99.2% |

- **10-Bot Gauntlet Worst Bot:** `ProFarm` (83.50%) | **Best Bot:** `NFM` (100.00%)
- **Per-Bot WR%:** `Grandmaster`=85.5%, `GreedyBot`=96.5%, `ProFarm`=83.5%, `FarmAllOut`=97.0%, `NFM`=100.0%, `HFI`=98.0%, `NFI`=100.0%, `TFW`=99.5%, `CBM`=100.0%, `NIV`=100.0%

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 400 | `393-0-7` | **98.25%** | [97.0, 99.2] | 99.5% / 97.0% | +2.5 | 100.0% | 1.00 | 100.0% | 18.0 |
| 3a Farmer | `v4_champ_v3` | 400 | `381-0-19` | **95.25%** | [93.2, 97.2] | 95.0% / 95.5% | -0.5 | 100.0% | 1.00 | 100.0% | 17.7 |
| 3a Farmer | `baked_W` | 400 | `394-0-6` | **98.50%** | [97.2, 99.5] | 98.5% / 98.5% | +0.0 | 100.0% | 2.11 | 100.0% | 19.0 |
| 3b Rusher | `c3_t128_fork25` | 400 | `300-0-100` | **75.00%** | [70.8, 79.2] | 75.0% / 75.0% | +0.0 | 100.0% | 0.95 | 100.0% | 15.6 |
| 3b Rusher | `c3_post_e2_cross_t128` | 400 | `369-0-31` | **92.25%** | [89.5, 94.8] | 92.0% / 92.5% | -0.5 | 100.0% | 0.97 | 100.0% | 17.2 |
| 3b Rusher | `s1_stage2_unlocked` | 400 | `391-1-8` | **97.88%** | [96.4, 99.1] | 98.0% / 97.8% | +0.2 | 100.0% | 0.99 | 100.0% | 18.0 |
| 3b Rusher | `c3_t256_fork25` | 400 | `388-0-12` | **97.00%** | [95.2, 98.5] | 96.5% / 97.5% | -1.0 | 100.0% | 0.91 | 100.0% | 18.1 |

- **3a True V4 Farmers Mean WR:** `97.33%` | **3b 0-Farm V4 Rushers Mean WR:** `90.53%` | **Mean |seat_skew|:** `0.68pp`

## M4. Offside 0-Farm V5 Gauntlet (10 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 400 | `276-0-124` | **69.00%** | [64.5, 73.5] | -3.0 | **69.0%** (400g) | N/A (0g) | 100.0% | 1.16 | 14.0 |
| `exp_r17a_cross` | 400 | `250-5-145` | **63.12%** | [58.2, 67.9] | -1.8 | **63.3%** (399g) | 0.0% (1g) | 100.0% | 1.04 | 18.1 |
| `r17_s4_jugg_macro` | 400 | `291-0-109` | **72.75%** | [68.5, 77.0] | -3.5 | **72.5%** (397g) | 100.0% (3g) | 100.0% | 1.01 | 14.1 |
| `r17_s2_jugg_def` | 400 | `294-0-106` | **73.50%** | [69.2, 77.5] | +1.0 | **73.4%** (399g) | 100.0% (1g) | 100.0% | 1.08 | 13.9 |
| `r17_s1_gen` | 400 | `253-0-147` | **63.25%** | [58.5, 67.8] | -1.5 | **63.2%** (400g) | N/A (0g) | 100.0% | 1.06 | 19.1 |
| `r17_s3_tempo_jugg` | 400 | `151-0-249` | **37.75%** | [33.0, 42.5] | -8.5 | **37.8%** (400g) | N/A (0g) | 100.0% | 1.15 | 17.5 |
| `exp_r16_self` | 400 | `56-0-344` | **14.00%** | [10.5, 17.5] | -2.0 | **13.8%** (399g) | 100.0% (1g) | 100.0% | 1.02 | 14.5 |
| `r16_s6_counter_b` | 400 | `68-1-331` | **17.12%** | [13.4, 20.9] | -1.8 | **17.1%** (400g) | N/A (0g) | 100.0% | 1.00 | 14.8 |
| `r16_s1_gen` | 400 | `243-0-157` | **60.75%** | [56.0, 65.8] | +2.5 | **60.8%** (400g) | N/A (0g) | 100.0% | 1.03 | 19.7 |
| `r14_s2_jugg` | 400 | `321-0-79` | **80.25%** | [76.2, 84.2] | +1.5 | **80.5%** (399g) | 0.0% (1g) | 100.0% | 1.08 | 14.8 |

- **M4 Mean WR:** **55.15%** (Worst: `exp_r16_self` 14.00%) | **Max |seat_skew|:** `8.50pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **55.12%** `2198-6-1789` (3993g, 99.8% of M4, Wilson 95% CI [53.6, 56.7])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 71.43% `5-0-2` (7g, 0.2% of M4, Wilson 95% CI [35.9, 91.8])

## M5. Offside R16-R28 Late-Game Forks (`200` snaps = `100` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 400 | `222-0-178` | **55.50%** | [50.2, 60.5] | -3.0 | 7.50 | 0.02 | 0.010 | 27.3 | 66.8% |
| `c3_t256_fork25` (v4_spatial, primary) | 400 | `312-0-88` | **78.00%** | [74.0, 81.8] | +6.0 | 4.89 | 0.03 | 0.013 | 25.3 | 57.0% |
| `r16_s6_counter_b` (v5, reference) | 400 | `125-0-275` | **31.25%** | [26.8, 36.0] | +2.5 | 10.57 | 0.03 | 0.022 | 29.2 | 73.8% |

- **Strata:** `{'R16-18': 50, 'R19-21': 50, 'R22-24': 50, 'R25-28': 50}` | **Mean |seat_skew|:** `3.83pp`
