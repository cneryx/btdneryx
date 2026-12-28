# Offside-Only Farming Acceptance Report (`tier=full`)

- **Checkpoint:** `ckpt_u300` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm\track1_ppo\ckpt_u300.pt`) | **Update:** `300` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0219` (rank **29/52**, range `[-0.061, +0.032]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `786.5s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.27% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.992/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.394/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 82.5% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`4/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.27% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.992/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.451 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 3.394/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 82.5% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 53.37% | >= 65.0% | **FAIL** |
| M3 vs v4_macro_v1 WR% | 50.5% | >= 55.0% | **FAIL** |
| M3 vs c3_t128_fork25 WR% | 57.75% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 18.64% | >= 45.0% | **FAIL** |
| M4 WR% \| Farmed (2-0+ >= 1) | 19.19% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock WR% | 19.0% | >= 50.0% | **FAIL** |

### Tier-1 PASS Gate: **FAIL** (`8/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.27% | >= 75.0% | **PASS** |
| M1 Farm% | 99.97% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.992/g | >= 1.8/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.451 | >= 0.7 | **FAIL** |
| M1 UpgFarmP1/g | 3.394/g | >= 3.5/g | **FAIL** |
| M1 Mean 1st 2-0 Round (R8+) | 8.56R | <= 8.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.062/g | >= 0.8/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 82.5% | >= 75.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 53.37% | >= 75.0% | **FAIL** |
| M2 10-Bot Gauntlet Macro WR% | 70.67% | >= 90.0% | **FAIL** |
| M2 10-Bot Gauntlet Worst Bot WR% | 36.25% | >= 75.0% | **FAIL** |
| M3a True V4 Farmers Mean WR% | 73.08% | >= 65.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 73.31% | >= 60.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 18.64% | >= 50.0% | **FAIL** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 19.19% | >= 50.0% | **FAIL** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 81.95% | >= 65.0% | **PASS** |
| M4 Max \|seat_skew_pp\| | 2.25pp | <= 8.0pp | **PASS** |
| M5 Fork vs v5_randlock_anchor WR% | 19.0% | >= 55.0% | **FAIL** |
| M5 Fork vs c3_t256_fork25 WR% | 53.75% | >= 60.0% | **FAIL** |
| M5 Mean \|seat_skew_pp\| | 2.33pp | <= 6.0pp | **PASS** |

### Tier-2 STRETCH Gate: **FAIL** (`3/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.27% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.992/g | >= 2.2/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.451 | >= 0.8 | **FAIL** |
| M1 UpgFarmP1/g | 3.394/g | >= 4.5/g | **FAIL** |
| M1 Mean 1st 2-0 Round (R8+) | 8.56R | <= 7.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.062/g | >= 1.5/g | **FAIL** |
| M1 Peak 4-2 BRFs/g \| R22+ | 0.0/g | >= 0.5/g | **FAIL** |
| M1 Farm-Sell-to-Defend% | 65.89% | >= 40.0% | **PASS** |
| M2 DfaRef (mode=26) WR% | 82.5% | >= 85.0% | **FAIL** |
| M2 R13Punisher (mode=32) WR% | 53.37% | >= 85.0% | **FAIL** |
| M2 10-Bot Gauntlet Macro WR% | 70.67% | >= 95.0% | **FAIL** |
| M3a True V4 Farmers Mean WR% | 73.08% | >= 80.0% | **FAIL** |
| M3b 0-Farm V4 Rushers Mean WR% | 73.31% | >= 75.0% | **FAIL** |
| M4 10-V5 Gauntlet Mean WR% | 18.64% | >= 60.0% | **FAIL** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 19.19% | >= 60.0% | **FAIL** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 81.95% | >= 80.0% | **PASS** |
| M4 Worst Member WR% | 5.0% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 19.0% | >= 65.0% | **FAIL** |
| M5 Fork vs c3_t256_fork25 WR% | 53.75% | >= 75.0% | **FAIL** |
| M5 Fork vs r16_s6_counter_b (ref) WR% | 11.75% | >= 55.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 9800 | 99.3% | 100.0% | 0.99 | 0.451 | 3.39 | 8.56 | 11.49 | 0.06 | 0.00 | 65.9% (4121/6254) | 67.14% (n=12141) | 0.05 | 0.00 | 16.2 (45%/1%) |
| **M2_Bots** | 2800 | 98.6% | 100.0% | 1.34 | 0.472 | 4.71 | 8.64 | 11.47 | 0.10 | 0.00 | 67.5% (1992/2949) | 53.87% (n=5169) | 0.17 | 0.00 | 18.3 (77%/2%) |
| **M1_SelfPlay** | 200 | 100.0% | 100.0% | 1.31 | 0.413 | 4.36 | 8.06 | 9.12 | 0.00 | N/A | 34.6% (36/104) | 44.62% (n=572) | 0.00 | 0.00 | 18.1 (85%/0%) |
| **M3_V4** | 2800 | 99.9% | 100.0% | 0.83 | 0.409 | 2.75 | 8.72 | 11.45 | 0.11 | 0.00 | 51.2% (193/377) | 72.15% (n=3986) | 0.02 | 0.00 | 14.6 (14%/1%) |
| **M4_V5_Gauntlet** | 4000 | 99.2% | 99.9% | 0.85 | 0.468 | 2.87 | 8.43 | 13.30 | 0.01 | N/A | 67.3% (1900/2824) | 92.59% (n=2414) | 0.00 | 0.00 | 15.8 (42%/0%) |
| **M5_Forks** | 1200 | 0.0% | 90.5% | 2.35 | 2.276 | 0.24 | 20.70 | 20.44 | 0.89 | 0.07 | 85.5% (535/626) | N/A | 5.53 | 0.06 | 25.5 (93%/69%) |

- **Self-Play Symmetry Canary (`200g`):** P0 `W-D-L=92-1-107` | P0=46.25% vs P1=53.75% | `seat_skew=-7.50pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 400 | `330-0-70` | **82.50%** | [78.5, 85.9] | [78.5, 86.2] | 100.0% | 1.89 | 0.712 | 20.2 | 99.0% |
| `R13Punisher (mode=32)` | 400 | `213-1-186` | **53.37%** | [48.5, 58.2] | [48.5, 58.2] | 100.0% | 1.50 | 0.578 | 17.1 | 66.5% |
| **10-Bot Gauntlet (Macro / Pooled)** | 2000 | `1413-1-586` | **70.67%** (70.67%) | [68.6, 72.6] | [68.7, 72.7] | 98.1% | 1.19 | 0.403 | 18.1 | 74.8% |

- **10-Bot Gauntlet Worst Bot:** `TFW` (36.25%) | **Best Bot:** `CBM` (92.00%)
- **Per-Bot WR%:** `Grandmaster`=46.0%, `GreedyBot`=61.5%, `ProFarm`=87.5%, `FarmAllOut`=77.5%, `NFM`=59.0%, `HFI`=90.5%, `NFI`=82.5%, `TFW`=36.2%, `CBM`=92.0%, `NIV`=74.0%

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 400 | `202-0-198` | **50.50%** | [45.7, 55.5] | 49.0% / 52.0% | -3.0 | 99.8% | 0.69 | 100.0% | 15.6 |
| 3a Farmer | `v4_champ_v3` | 400 | `309-0-91` | **77.25%** | [73.2, 81.0] | 77.5% / 77.0% | +0.5 | 100.0% | 0.87 | 100.0% | 15.2 |
| 3a Farmer | `baked_W` | 400 | `366-0-34` | **91.50%** | [88.8, 94.2] | 93.5% / 89.5% | +4.0 | 100.0% | 1.57 | 100.0% | 16.3 |
| 3b Rusher | `c3_t128_fork25` | 400 | `231-0-169` | **57.75%** | [53.0, 62.5] | 59.5% / 56.0% | +3.5 | 99.8% | 0.61 | 100.0% | 12.8 |
| 3b Rusher | `c3_post_e2_cross_t128` | 400 | `374-0-26` | **93.50%** | [91.0, 95.8] | 92.5% / 94.5% | -2.0 | 100.0% | 0.91 | 100.0% | 13.8 |
| 3b Rusher | `s1_stage2_unlocked` | 400 | `289-0-111` | **72.25%** | [68.0, 76.2] | 71.0% / 73.5% | -2.5 | 100.0% | 0.61 | 100.0% | 14.5 |
| 3b Rusher | `c3_t256_fork25` | 400 | `279-0-121` | **69.75%** | [65.5, 74.0] | 69.5% / 70.0% | -0.5 | 99.8% | 0.56 | 100.0% | 14.3 |

- **3a True V4 Farmers Mean WR:** `73.08%` | **3b 0-Farm V4 Rushers Mean WR:** `73.31%` | **Mean |seat_skew|:** `2.29pp`

## M4. Offside 0-Farm V5 Gauntlet (10 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 400 | `191-0-209` | **47.75%** | [42.8, 52.8] | +0.5 | **47.7%** (348g) | 48.1% (52g) | 100.0% | 0.94 | 14.5 |
| `exp_r17a_cross` | 400 | `20-0-380` | **5.00%** | [3.0, 7.2] | +2.0 | **4.6%** (327g) | 6.8% (73g) | 98.2% | 0.82 | 17.5 |
| `r17_s4_jugg_macro` | 400 | `83-0-317` | **20.75%** | [17.0, 24.8] | +0.5 | **21.1%** (331g) | 18.8% (69g) | 100.0% | 0.86 | 17.1 |
| `r17_s2_jugg_def` | 400 | `223-2-175` | **56.00%** | [51.0, 60.9] | +0.5 | **58.4%** (334g) | 43.9% (66g) | 99.8% | 0.87 | 13.4 |
| `r17_s1_gen` | 400 | `23-0-377` | **5.75%** | [3.8, 8.0] | +1.5 | **5.9%** (320g) | 5.0% (80g) | 99.5% | 0.80 | 16.7 |
| `r17_s3_tempo_jugg` | 400 | `25-0-375` | **6.25%** | [4.0, 8.8] | -1.5 | **6.4%** (345g) | 5.5% (55g) | 99.5% | 0.94 | 17.2 |
| `exp_r16_self` | 400 | `26-0-374` | **6.50%** | [4.2, 9.0] | +1.0 | **6.2%** (321g) | 7.6% (79g) | 99.0% | 0.81 | 14.8 |
| `r16_s6_counter_b` | 400 | `40-0-360` | **10.00%** | [7.2, 13.0] | +0.0 | **9.7%** (309g) | 11.0% (91g) | 97.8% | 0.78 | 14.8 |
| `r16_s1_gen` | 400 | `34-1-365` | **8.62%** | [6.0, 11.4] | +2.2 | **9.6%** (303g) | 5.7% (97g) | 99.0% | 0.76 | 16.1 |
| `r14_s2_jugg` | 400 | `79-0-321` | **19.75%** | [16.0, 23.5] | -1.5 | **18.5%** (340g) | 26.7% (60g) | 99.5% | 0.89 | 16.3 |

- **M4 Mean WR:** **18.64%** (Worst: `exp_r17a_cross` 5.00%) | **Max |seat_skew|:** `2.25pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **19.19%** `628-2-2648` (3278g, 82.0% of M4, Wilson 95% CI [17.9, 20.6])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 16.14% `116-1-605` (722g, 18.1% of M4, Wilson 95% CI [13.6, 19.0])

## M5. Offside R16-R28 Late-Game Forks (`200` snaps = `100` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 400 | `76-0-324` | **19.00%** | [14.8, 23.2] | +0.0 | 5.62 | 0.05 | 0.020 | 25.5 | 62.8% |
| `c3_t256_fork25` (v4_spatial, primary) | 400 | `215-0-185` | **53.75%** | [49.2, 58.2] | +4.5 | 5.08 | 0.06 | 0.010 | 25.2 | 57.2% |
| `r16_s6_counter_b` (v5, reference) | 400 | `47-0-353` | **11.75%** | [8.8, 15.0] | +2.5 | 5.88 | 0.07 | 0.020 | 25.7 | 59.2% |

- **Strata:** `{'R16-18': 50, 'R19-21': 50, 'R22-24': 50, 'R25-28': 50}` | **Mean |seat_skew|:** `2.33pp`
