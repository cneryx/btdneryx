# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u250` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s6\farm_s6_anti_rush\ckpt_u250.pt`) | **Update:** `250` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0588` (rank **30/52**, range `[-0.140, +0.052]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `129.2s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.359/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.173/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 94.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`10/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.0% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.359/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.667 | >= 0.65 | **PASS** |
| M1 UpgFarmP1/g | 4.173/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 94.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 99.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 98.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 92.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 77.0% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 76.94% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 73.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.0% | 100.0% | 1.36 | 0.667 | 4.17 | 8.47 | 13.11 | 0.53 | 0.00 | 93.7% (1285/1372) | 96.50% (n=342) | 2.47 | 0.00 | 18.3 (67%/18%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 1.88 | 0.752 | 5.54 | 6.62 | 10.77 | 0.75 | 0.00 | 90.8% (394/434) | 96.92% (n=207) | 5.01 | 0.00 | 21.8 (98%/46%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 1.73 | 0.526 | 6.15 | 8.73 | 16.04 | 0.35 | 0.00 | 94.2% (178/189) | 96.49% (n=81) | 4.29 | 0.00 | 20.7 (93%/20%) |
| **M3_V4** | 200 | 96.0% | 100.0% | 0.97 | 0.478 | 3.69 | 9.55 | 16.38 | 0.26 | N/A | 94.5% (155/164) | 96.31% (n=10) | 0.81 | 0.00 | 17.1 (81%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.8% | 100.0% | 1.20 | 0.754 | 3.23 | 8.82 | 15.16 | 0.65 | 0.00 | 95.4% (558/585) | 94.63% (n=44) | 1.57 | 0.00 | 16.6 (37%/11%) |
| **M5_Forks** | 100 | 0.0% | 85.0% | 2.46 | 2.425 | 0.14 | 20.28 | 19.86 | 0.90 | 0.05 | 80.8% (76/94) | N/A | 9.28 | 0.04 | 27.6 (94%/75%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=35-0-65` | P0=35.00% vs P1=65.00% | `seat_skew=-30.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `94-0-6` | **94.00%** | [87.5, 97.2] | [89.0, 98.0] | 100.0% | 2.06 | 0.844 | 25.6 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `99-0-1` | **99.00%** | [94.5, 99.8] | [97.0, 100.0] | 100.0% | 1.69 | 0.660 | 18.1 | 97.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `98-0-2` | **98.00%** | [95.0, 100.0] | 98.0% / 98.0% | +0.0 | 95.0% | 0.99 | 100.0% | 17.9 |
| 3b Rusher | `c3_t128_fork25` | 100 | `92-0-8` | **92.00%** | [87.0, 97.0] | 92.0% / 92.0% | +0.0 | 97.0% | 0.96 | 100.0% | 16.3 |

- **3a True V4 Farmers Mean WR:** `98.00%` | **3b 0-Farm V4 Rushers Mean WR:** `92.00%` | **Mean |seat_skew|:** `0.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `73-0-27` | **73.00%** | [63.0, 82.0] | -10.0 | **73.0%** (100g) | N/A (0g) | 100.0% | 1.03 | 14.4 |
| `r17_s4_jugg_macro` | 100 | `80-0-20` | **80.00%** | [73.0, 87.0] | +4.0 | **80.0%** (100g) | N/A (0g) | 100.0% | 1.17 | 15.8 |
| `r17_s2_jugg_def` | 100 | `74-0-26` | **74.00%** | [64.0, 83.0] | +4.0 | **73.7%** (99g) | 100.0% (1g) | 99.0% | 1.00 | 13.8 |
| `r17_s3_tempo_jugg` | 100 | `81-0-19` | **81.00%** | [74.0, 88.0] | -10.0 | **81.0%** (100g) | N/A (0g) | 100.0% | 1.60 | 22.1 |

- **M4 Mean WR:** **77.00%** (Worst: `exp_r17a_self` 73.00%) | **Max |seat_skew|:** `10.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **76.94%** `307-0-92` (399g, 99.8% of M4, Wilson 95% CI [72.6, 80.8])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 100.00% `1-0-0` (1g, 0.2% of M4, Wilson 95% CI [20.6, 100.0])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `73-0-27` | **73.00%** | [64.0, 81.0] | -6.0 | 9.28 | 0.04 | 0.000 | 27.6 | 69.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `6.00pp`
