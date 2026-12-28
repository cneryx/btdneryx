# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u250` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s6\farm_s6_wB\ckpt_u250.pt`) | **Update:** `250` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0586` (rank **28/52**, range `[-0.140, +0.058]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `131.4s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 94.33% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.567/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.69/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 92.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`10/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 94.33% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.567/g | >= 1.5/g | **PASS** |
| M1 ConvRatio (anti-dummy) | 0.625 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.69/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 92.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 94.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 93.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 89.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 77.75% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 77.69% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 52.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 94.3% | 100.0% | 1.57 | 0.625 | 4.69 | 7.28 | 12.81 | 0.55 | 0.00 | 93.4% (1640/1756) | 94.54% (n=737) | 2.88 | 0.00 | 18.0 (51%/20%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.42 | 0.577 | 7.75 | 6.12 | 10.18 | 0.98 | 0.00 | 91.6% (601/656) | 97.94% (n=206) | 4.42 | 0.00 | 20.8 (87%/38%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.18 | 0.579 | 7.15 | 6.10 | 15.51 | 0.31 | 0.00 | 95.8% (229/239) | 96.21% (n=103) | 11.02 | 0.00 | 26.6 (98%/76%) |
| **M3_V4** | 200 | 83.0% | 100.0% | 1.26 | 0.559 | 4.06 | 8.96 | 16.19 | 0.10 | N/A | 92.9% (210/226) | 92.98% (n=84) | 0.77 | 0.00 | 16.2 (62%/0%) |
| **M4_V5_Gauntlet** | 400 | 95.8% | 100.0% | 1.14 | 0.694 | 2.86 | 7.36 | 14.38 | 0.65 | 0.00 | 94.5% (600/635) | 92.39% (n=344) | 1.14 | 0.00 | 15.4 (16%/7%) |
| **M5_Forks** | 100 | 0.0% | 90.0% | 2.44 | 1.846 | 0.52 | 20.11 | 19.86 | 0.90 | 0.05 | 85.4% (70/82) | N/A | 6.02 | 0.02 | 25.4 (93%/74%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=55-0-45` | P0=55.00% vs P1=45.00% | `seat_skew=+10.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `92-0-8` | **92.00%** | [85.0, 95.9] | [86.0, 97.0] | 100.0% | 2.84 | 0.585 | 22.9 | 93.0% |
| `R13Punisher (mode=32)` | 100 | `94-0-6` | **94.00%** | [87.5, 97.2] | [89.0, 98.0] | 100.0% | 1.99 | 0.570 | 18.6 | 81.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `93-0-7` | **93.00%** | [88.0, 97.0] | 92.0% / 94.0% | -2.0 | 76.0% | 1.33 | 100.0% | 17.2 |
| 3b Rusher | `c3_t128_fork25` | 100 | `89-0-11` | **89.00%** | [83.0, 94.0] | 86.0% / 92.0% | -6.0 | 90.0% | 1.19 | 100.0% | 15.2 |

- **3a True V4 Farmers Mean WR:** `93.00%` | **3b 0-Farm V4 Rushers Mean WR:** `89.00%` | **Mean |seat_skew|:** `4.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `91-0-9` | **91.00%** | [86.0, 96.0] | +2.0 | **91.0%** (100g) | N/A (0g) | 100.0% | 1.02 | 13.9 |
| `r17_s4_jugg_macro` | 100 | `89-0-11` | **89.00%** | [83.0, 94.0] | -10.0 | **89.0%** (100g) | N/A (0g) | 95.0% | 1.00 | 13.9 |
| `r17_s2_jugg_def` | 100 | `88-0-12` | **88.00%** | [81.0, 94.0] | +8.0 | **87.9%** (99g) | 100.0% (1g) | 94.0% | 0.99 | 13.9 |
| `r17_s3_tempo_jugg` | 100 | `43-0-57` | **43.00%** | [33.0, 53.0] | -14.0 | **43.0%** (100g) | N/A (0g) | 94.0% | 1.56 | 19.7 |

- **M4 Mean WR:** **77.75%** (Worst: `r17_s3_tempo_jugg` 43.00%) | **Max |seat_skew|:** `14.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **77.69%** `310-0-89` (399g, 99.8% of M4, Wilson 95% CI [73.4, 81.5])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 100.00% `1-0-0` (1g, 0.2% of M4, Wilson 95% CI [20.6, 100.0])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `52-0-48` | **52.00%** | [41.0, 63.0] | -4.0 | 6.02 | 0.02 | 0.000 | 25.4 | 59.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `4.00pp`
