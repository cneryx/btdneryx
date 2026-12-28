# Offside-Only Farming Acceptance Report (`tier=full`)

- **Checkpoint:** `ckpt_u1050` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s4\farm_s4_tempo\ckpt_u1050.pt`) | **Update:** `1050` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0283` (rank **19/52**, range `[-0.138, +0.056]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `831.2s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 95.93% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.652/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 5.399/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.5% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`10/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 95.93% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.652/g | >= 1.5/g | **PASS** |
| M1 ConvRatio (anti-dummy) | 0.522 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 5.399/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.5% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 95.5% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 99.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 88.5% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 66.14% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 66.19% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 61.5% | >= 50.0% | **PASS** |

### Tier-1 PASS Gate: **FAIL** (`15/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 95.93% | >= 75.0% | **PASS** |
| M1 Farm% | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.652/g | >= 1.8/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.522 | >= 0.7 | **FAIL** |
| M1 UpgFarmP1/g | 5.399/g | >= 3.5/g | **PASS** |
| M1 Mean 1st 2-0 Round (R8+) | 8.6R | <= 8.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.094/g | >= 0.8/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 98.5% | >= 75.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 95.5% | >= 75.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 98.58% | >= 90.0% | **PASS** |
| M2 10-Bot Gauntlet Worst Bot WR% | 95.5% | >= 75.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 93.5% | >= 65.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 94.44% | >= 60.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 66.14% | >= 50.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 66.19% | >= 50.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 99.42% | >= 65.0% | **PASS** |
| M4 Max \|seat_skew_pp\| | 10.0pp | <= 8.0pp | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 61.5% | >= 55.0% | **PASS** |
| M5 Fork vs c3_t256_fork25 WR% | 90.5% | >= 60.0% | **PASS** |
| M5 Mean \|seat_skew_pp\| | 2.0pp | <= 6.0pp | **PASS** |

### Tier-2 STRETCH Gate: **FAIL** (`12/20` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 95.93% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.652/g | >= 2.2/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.522 | >= 0.8 | **FAIL** |
| M1 UpgFarmP1/g | 5.399/g | >= 4.5/g | **PASS** |
| M1 Mean 1st 2-0 Round (R8+) | 8.6R | <= 7.5R | **FAIL** |
| M1 Peak 3-0+ Republics/g \| R18+ | 0.094/g | >= 1.5/g | **FAIL** |
| M1 Peak 4-2 BRFs/g \| R22+ | 0.0/g | >= 0.5/g | **FAIL** |
| M1 Farm-Sell-to-Defend% | 89.0% | >= 40.0% | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.5% | >= 85.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 95.5% | >= 85.0% | **PASS** |
| M2 10-Bot Gauntlet Macro WR% | 98.58% | >= 95.0% | **PASS** |
| M3a True V4 Farmers Mean WR% | 93.5% | >= 80.0% | **PASS** |
| M3b 0-Farm V4 Rushers Mean WR% | 94.44% | >= 75.0% | **PASS** |
| M4 10-V5 Gauntlet Mean WR% | 66.14% | >= 60.0% | **PASS** |
| M4 WR% \| Farmed (Max 2-0+ >= 1) | 66.19% | >= 60.0% | **PASS** |
| M4 Farmed Rate (Max 2-0+ >= 1) | 99.42% | >= 80.0% | **PASS** |
| M4 Worst Member WR% | 41.62% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock_anchor WR% | 61.5% | >= 65.0% | **FAIL** |
| M5 Fork vs c3_t256_fork25 WR% | 90.5% | >= 75.0% | **PASS** |
| M5 Fork vs r16_s6_counter_b (ref) WR% | 34.0% | >= 55.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 9800 | 95.9% | 100.0% | 1.65 | 0.522 | 5.40 | 8.60 | 14.39 | 0.09 | 0.00 | 89.0% (16237/18244) | 92.15% (n=5519) | 1.33 | 0.00 | 18.0 (81%/6%) |
| **M2_Bots** | 2800 | 92.1% | 100.0% | 2.01 | 0.519 | 6.58 | 8.97 | 13.21 | 0.15 | 0.00 | 76.7% (3447/4495) | 92.70% (n=1975) | 0.98 | 0.00 | 19.0 (96%/9%) |
| **M1_SelfPlay** | 200 | 99.0% | 100.0% | 2.65 | 0.548 | 7.44 | 7.95 | 13.14 | 0.15 | 0.00 | 99.1% (636/642) | 97.34% (n=205) | 10.04 | 0.00 | 25.0 (100%/62%) |
| **M3_V4** | 2800 | 100.0% | 100.0% | 1.39 | 0.399 | 5.49 | 8.94 | 14.55 | 0.06 | 0.00 | 94.2% (4553/4834) | 91.94% (n=3064) | 0.85 | 0.00 | 17.2 (79%/2%) |
| **M4_V5_Gauntlet** | 4000 | 95.6% | 100.0% | 1.53 | 0.607 | 4.40 | 8.15 | 15.59 | 0.06 | 0.00 | 91.9% (7601/8273) | 86.69% (n=275) | 1.47 | 0.00 | 17.5 (70%/4%) |
| **M5_Forks** | 1200 | 0.0% | 94.3% | 2.34 | 2.034 | 0.13 | 20.70 | 20.43 | 0.83 | 0.06 | 81.5% (735/902) | N/A | 7.87 | 0.04 | 27.0 (94%/74%) |

- **Self-Play Symmetry Canary (`200g`):** P0 `W-D-L=107-0-93` | P0=53.50% vs P1=46.50% | `seat_skew=+7.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 400 | `394-0-6` | **98.50%** | [96.8, 99.3] | [97.2, 99.5] | 100.0% | 3.19 | 0.838 | 22.2 | 94.5% |
| `R13Punisher (mode=32)` | 400 | `382-0-18` | **95.50%** | [93.0, 97.1] | [93.5, 97.5] | 100.0% | 1.71 | 0.471 | 17.4 | 85.8% |
| **10-Bot Gauntlet (Macro / Pooled)** | 2000 | `1971-1-28` | **98.58%** (98.58%) | [98.0, 99.0] | [98.0, 99.0] | 89.0% | 1.84 | 0.465 | 18.6 | 98.2% |

- **10-Bot Gauntlet Worst Bot:** `TFW` (95.50%) | **Best Bot:** `ProFarm` (100.00%)
- **Per-Bot WR%:** `Grandmaster`=99.0%, `GreedyBot`=98.0%, `ProFarm`=100.0%, `FarmAllOut`=100.0%, `NFM`=98.0%, `HFI`=99.0%, `NFI`=97.2%, `TFW`=95.5%, `CBM`=100.0%, `NIV`=99.0%

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 400 | `396-0-4` | **99.00%** | [98.0, 99.8] | 99.0% / 99.0% | +0.0 | 100.0% | 1.33 | 100.0% | 17.5 |
| 3a Farmer | `v4_champ_v3` | 400 | `328-0-72` | **82.00%** | [78.0, 85.8] | 82.5% / 81.5% | +1.0 | 100.0% | 1.28 | 100.0% | 17.3 |
| 3a Farmer | `baked_W` | 400 | `398-0-2` | **99.50%** | [98.8, 100.0] | 99.5% / 99.5% | +0.0 | 100.0% | 2.59 | 100.0% | 16.7 |
| 3b Rusher | `c3_t128_fork25` | 400 | `354-0-46` | **88.50%** | [85.2, 91.5] | 93.5% / 83.5% | +10.0 | 99.8% | 1.14 | 100.0% | 16.7 |
| 3b Rusher | `c3_post_e2_cross_t128` | 400 | `383-0-17` | **95.75%** | [93.8, 97.5] | 95.5% / 96.0% | -0.5 | 100.0% | 1.04 | 100.0% | 16.5 |
| 3b Rusher | `s1_stage2_unlocked` | 400 | `392-0-8` | **98.00%** | [96.5, 99.2] | 97.0% / 99.0% | -2.0 | 100.0% | 1.24 | 100.0% | 17.7 |
| 3b Rusher | `c3_t256_fork25` | 400 | `382-0-18` | **95.50%** | [93.2, 97.2] | 97.5% / 93.5% | +4.0 | 100.0% | 1.12 | 100.0% | 17.6 |

- **3a True V4 Farmers Mean WR:** `93.50%` | **3b 0-Farm V4 Rushers Mean WR:** `94.44%` | **Mean |seat_skew|:** `2.50pp`

## M4. Offside 0-Farm V5 Gauntlet (10 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 400 | `260-1-139` | **65.12%** | [60.5, 69.8] | +3.8 | **65.2%** (395g) | 60.0% (5g) | 98.0% | 1.22 | 15.6 |
| `exp_r17a_cross` | 400 | `359-0-41` | **89.75%** | [86.8, 92.8] | -3.5 | **89.7%** (399g) | 100.0% (1g) | 95.5% | 1.69 | 18.9 |
| `r17_s4_jugg_macro` | 400 | `367-0-33` | **91.75%** | [88.8, 94.5] | +2.5 | **91.7%** (396g) | 100.0% (4g) | 97.8% | 1.65 | 17.4 |
| `r17_s2_jugg_def` | 400 | `224-0-176` | **56.00%** | [51.0, 61.0] | +10.0 | **56.0%** (398g) | 50.0% (2g) | 99.2% | 1.08 | 14.0 |
| `r17_s1_gen` | 400 | `166-2-232` | **41.75%** | [37.0, 46.5] | -1.0 | **41.8%** (400g) | N/A (0g) | 97.5% | 1.56 | 19.0 |
| `r17_s3_tempo_jugg` | 400 | `218-0-182` | **54.50%** | [49.5, 59.2] | +1.0 | **54.5%** (400g) | N/A (0g) | 92.8% | 2.06 | 20.7 |
| `exp_r16_self` | 400 | `252-2-146` | **63.25%** | [58.6, 68.2] | +0.0 | **63.3%** (398g) | 50.0% (2g) | 93.5% | 1.54 | 16.8 |
| `r16_s6_counter_b` | 400 | `166-1-233` | **41.62%** | [36.9, 46.5] | +5.2 | **41.9%** (397g) | 0.0% (3g) | 87.5% | 1.26 | 16.0 |
| `r16_s1_gen` | 400 | `277-0-123` | **69.25%** | [64.8, 73.8] | +0.5 | **69.1%** (398g) | 100.0% (2g) | 97.5% | 1.54 | 19.2 |
| `r14_s2_jugg` | 400 | `352-3-45` | **88.38%** | [85.1, 91.4] | +0.8 | **89.0%** (396g) | 25.0% (4g) | 96.8% | 1.69 | 17.7 |

- **M4 Mean WR:** **66.14%** (Worst: `r16_s6_counter_b` 41.62%) | **Max |seat_skew|:** `10.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **66.19%** `2628-9-1340` (3977g, 99.4% of M4, Wilson 95% CI [64.7, 67.7])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 56.52% `13-0-10` (23g, 0.6% of M4, Wilson 95% CI [36.8, 74.4])

## M5. Offside R16-R28 Late-Game Forks (`200` snaps = `100` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 400 | `246-0-154` | **61.50%** | [56.8, 66.2] | +3.0 | 8.41 | 0.05 | 0.013 | 27.4 | 69.0% |
| `c3_t256_fork25` (v4_spatial, primary) | 400 | `362-0-38` | **90.50%** | [87.5, 93.2] | +2.0 | 5.53 | 0.04 | 0.010 | 25.3 | 56.2% |
| `r16_s6_counter_b` (v5, reference) | 400 | `136-0-264` | **34.00%** | [29.5, 38.5] | -1.0 | 9.67 | 0.04 | 0.010 | 28.2 | 74.5% |

- **Strata:** `{'R16-18': 50, 'R19-21': 50, 'R22-24': 50, 'R25-28': 50}` | **Mean |seat_skew|:** `2.00pp`
