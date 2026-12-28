# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u450` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s4\farm_s4_wB\ckpt_u450.pt`) | **Update:** `450` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0418` (rank **22/52**, range `[-0.134, +0.050]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `141.2s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.67% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.38/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.714/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 95.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.67% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.38/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.617 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 3.714/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 95.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 97.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 95.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 66.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 72.25% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 72.36% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 59.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.7% | 100.0% | 1.38 | 0.617 | 3.71 | 7.93 | 10.43 | 0.03 | 0.00 | 88.1% (1390/1578) | 99.35% (n=447) | 2.78 | 0.00 | 18.1 (61%/18%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.02 | 0.772 | 5.00 | 7.33 | 9.11 | 0.07 | 0.00 | 91.8% (473/515) | 99.28% (n=202) | 3.60 | 0.00 | 20.2 (94%/25%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 1.83 | 0.612 | 5.37 | 7.79 | 9.93 | 0.03 | 0.00 | 93.4% (156/167) | 99.44% (n=97) | 8.64 | 0.00 | 24.5 (100%/65%) |
| **M3_V4** | 200 | 98.5% | 100.0% | 0.88 | 0.359 | 3.21 | 8.97 | N/A | 0.00 | N/A | 88.3% (173/196) | 98.60% (n=42) | 0.97 | 0.00 | 16.8 (76%/0%) |
| **M4_V5_Gauntlet** | 400 | 100.0% | 100.0% | 1.20 | 0.670 | 2.91 | 7.82 | 14.25 | 0.00 | 0.00 | 84.0% (588/700) | 99.70% (n=106) | 1.82 | 0.00 | 16.1 (28%/12%) |
| **M5_Forks** | 100 | 0.0% | 86.0% | 2.45 | 2.390 | 0.11 | 20.21 | 19.86 | 0.87 | 0.05 | 79.1% (68/86) | N/A | 12.12 | 0.02 | 27.9 (95%/78%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=50-0-50` | P0=50.00% vs P1=50.00% | `seat_skew=+0.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `95-0-5` | **95.00%** | [88.8, 97.8] | [90.0, 99.0] | 100.0% | 2.06 | 0.900 | 21.5 | 97.0% |
| `R13Punisher (mode=32)` | 100 | `97-0-3` | **97.00%** | [91.5, 99.0] | [93.0, 100.0] | 100.0% | 1.98 | 0.645 | 18.9 | 92.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `95-0-5` | **95.00%** | [91.0, 99.0] | 96.0% / 94.0% | +2.0 | 100.0% | 0.97 | 100.0% | 18.0 |
| 3b Rusher | `c3_t128_fork25` | 100 | `66-0-34` | **66.00%** | [57.0, 74.0] | 72.0% / 60.0% | +12.0 | 97.0% | 0.79 | 100.0% | 15.7 |

- **3a True V4 Farmers Mean WR:** `95.00%` | **3b 0-Farm V4 Rushers Mean WR:** `66.00%` | **Mean |seat_skew|:** `7.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `75-0-25` | **75.00%** | [66.0, 84.0] | +6.0 | **75.0%** (100g) | N/A (0g) | 100.0% | 1.25 | 13.6 |
| `r17_s4_jugg_macro` | 100 | `86-0-14` | **86.00%** | [79.0, 92.0] | +0.0 | **85.9%** (99g) | 100.0% (1g) | 100.0% | 1.05 | 14.5 |
| `r17_s2_jugg_def` | 100 | `85-0-15` | **85.00%** | [77.0, 92.0] | -6.0 | **85.9%** (99g) | 0.0% (1g) | 100.0% | 1.03 | 13.9 |
| `r17_s3_tempo_jugg` | 100 | `43-0-57` | **43.00%** | [34.0, 52.0] | -14.0 | **43.0%** (100g) | N/A (0g) | 100.0% | 1.46 | 22.6 |

- **M4 Mean WR:** **72.25%** (Worst: `r17_s3_tempo_jugg` 43.00%) | **Max |seat_skew|:** `14.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **72.36%** `288-0-110` (398g, 99.5% of M4, Wilson 95% CI [67.8, 76.5])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 50.00% `1-0-1` (2g, 0.5% of M4, Wilson 95% CI [9.4, 90.5])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `59-0-41` | **59.00%** | [49.0, 68.0] | +2.0 | 12.12 | 0.02 | 0.000 | 27.9 | 71.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `2.00pp`
