# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u200` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s3\farm_s3_macro_foundation\ckpt_u200.pt`) | **Update:** `200` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0188` (rank **17/52**, range `[-0.134, +0.048]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `136.8s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.67% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.428/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.319/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 83.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`4/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.67% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.428/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.493 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.319/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 83.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 79.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 3.0% | >= 55.0% | **FAIL** |
| M3 vs c3_t128_fork25 WR% | 11.0% | >= 50.0% | **FAIL** |
| M4 V5 Gauntlet Mean WR% | 36.25% | >= 45.0% | **FAIL** |
| M4 WR% \| Farmed (2-0+ >= 1) | 36.39% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock WR% | 39.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.7% | 100.0% | 1.43 | 0.493 | 4.32 | 6.81 | 8.66 | 0.08 | 0.00 | 67.8% (856/1263) | 44.93% (n=1832) | 1.16 | 0.00 | 16.9 (43%/16%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.42 | 0.664 | 6.78 | 5.10 | 7.61 | 0.13 | 0.00 | 68.0% (306/450) | 23.49% (n=860) | 3.46 | 0.00 | 24.0 (98%/55%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.26 | 0.777 | 5.43 | 5.44 | 8.00 | 0.04 | 0.00 | 85.8% (139/162) | 25.19% (n=421) | 3.16 | 0.00 | 21.7 (100%/33%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.28 | 0.120 | 2.46 | 9.11 | N/A | 0.00 | N/A | 73.9% (17/23) | 91.00% (n=237) | 0.12 | 0.00 | 12.7 (16%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.2% | 100.0% | 1.29 | 0.523 | 3.75 | 7.69 | 10.93 | 0.03 | 0.00 | 62.7% (394/628) | 95.37% (n=314) | 0.02 | 0.00 | 14.4 (15%/0%) |
| **M5_Forks** | 100 | 0.0% | 90.0% | 2.51 | 2.183 | 0.83 | 20.44 | 19.95 | 0.88 | 0.06 | 84.3% (59/70) | N/A | 6.15 | 0.08 | 26.9 (96%/78%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=46-0-54` | P0=46.00% vs P1=54.00% | `seat_skew=-8.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `83-0-17` | **83.00%** | [74.5, 89.1] | [75.0, 90.0] | 100.0% | 2.70 | 0.752 | 27.0 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `79-0-21` | **79.00%** | [70.0, 85.8] | [71.0, 87.0] | 100.0% | 2.15 | 0.576 | 21.1 | 97.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `3-0-97` | **3.00%** | [0.0, 7.0] | 0.0% / 6.0% | -6.0 | 100.0% | 0.26 | 100.0% | 12.3 |
| 3b Rusher | `c3_t128_fork25` | 100 | `11-0-89` | **11.00%** | [5.0, 18.0] | 14.0% / 8.0% | +6.0 | 100.0% | 0.30 | 100.0% | 13.1 |

- **3a True V4 Farmers Mean WR:** `3.00%` | **3b 0-Farm V4 Rushers Mean WR:** `11.00%` | **Mean |seat_skew|:** `6.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `52-0-48` | **52.00%** | [42.0, 62.0] | +20.0 | **51.5%** (99g) | 100.0% (1g) | 100.0% | 1.41 | 13.8 |
| `r17_s4_jugg_macro` | 100 | `45-0-55` | **45.00%** | [34.0, 55.0] | -2.0 | **45.0%** (100g) | N/A (0g) | 100.0% | 1.21 | 13.6 |
| `r17_s2_jugg_def` | 100 | `42-0-58` | **42.00%** | [32.0, 52.0] | +12.0 | **42.3%** (97g) | 33.3% (3g) | 99.0% | 1.32 | 13.6 |
| `r17_s3_tempo_jugg` | 100 | `6-0-94` | **6.00%** | [2.0, 11.0] | +0.0 | **6.2%** (97g) | 0.0% (3g) | 98.0% | 1.24 | 16.4 |

- **M4 Mean WR:** **36.25%** (Worst: `r17_s3_tempo_jugg` 6.00%) | **Max |seat_skew|:** `20.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **36.39%** `143-0-250` (393g, 98.2% of M4, Wilson 95% CI [31.8, 41.2])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 28.57% `2-0-5` (7g, 1.8% of M4, Wilson 95% CI [8.2, 64.1])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `39-0-61` | **39.00%** | [30.0, 49.0] | +6.0 | 6.15 | 0.08 | 0.010 | 26.9 | 70.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `6.00pp`
