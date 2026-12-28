# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u200` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s2\farm_wB_counter\ckpt_u200.pt`) | **Update:** `200` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0408` (rank **30/52**, range `[-0.080, +0.035]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `129.1s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.56% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.531/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.172/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 80.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`8/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.56% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.531/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.126 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 3.172/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 80.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 85.5% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 93.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 66.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 80.5% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 75.0% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 41.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.6% | 99.9% | 0.53 | 0.126 | 3.17 | 11.28 | 12.31 | 0.03 | 0.00 | 59.9% (739/1233) | 80.72% (n=1112) | 0.49 | 0.00 | 15.6 (49%/2%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 1.61 | 0.330 | 7.00 | 10.76 | 12.28 | 0.05 | 0.00 | 59.3% (404/681) | 74.06% (n=269) | 0.96 | 0.00 | 19.4 (96%/8%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 0.84 | 0.156 | 5.88 | 11.59 | 12.88 | 0.02 | 0.00 | 49.1% (135/275) | 83.41% (n=133) | 1.00 | 0.00 | 18.9 (97%/1%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.20 | 0.072 | 1.97 | 14.88 | N/A | 0.00 | N/A | 78.7% (118/150) | 77.50% (n=262) | 0.68 | 0.00 | 16.5 (67%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.0% | 99.8% | 0.08 | 0.044 | 1.18 | 9.00 | N/A | 0.00 | N/A | 64.6% (82/127) | 85.81% (n=448) | 0.04 | 0.00 | 12.4 (6%/0%) |
| **M5_Forks** | 100 | 0.0% | 97.0% | 2.47 | 0.916 | 3.64 | 20.13 | 19.90 | 1.01 | 0.06 | 51.0% (50/98) | N/A | 4.10 | 0.00 | 25.4 (94%/73%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=57-0-43` | P0=57.00% vs P1=43.00% | `seat_skew=+14.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `80-0-20` | **80.00%** | [71.1, 86.7] | [72.0, 88.0] | 100.0% | 1.82 | 0.355 | 20.5 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `85-1-14` | **85.50%** | [77.3, 91.1] | [78.5, 92.0] | 100.0% | 1.40 | 0.306 | 18.3 | 92.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `93-0-7` | **93.00%** | [88.0, 97.0] | 96.0% / 90.0% | +6.0 | 100.0% | 0.27 | 100.0% | 17.7 |
| 3b Rusher | `c3_t128_fork25` | 100 | `66-0-34` | **66.00%** | [59.0, 73.0] | 64.0% / 68.0% | -4.0 | 100.0% | 0.13 | 100.0% | 15.3 |

- **3a True V4 Farmers Mean WR:** `93.00%` | **3b 0-Farm V4 Rushers Mean WR:** `66.00%` | **Mean |seat_skew|:** `5.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `91-0-9` | **91.00%** | [85.0, 96.0] | -14.0 | **88.9%** (9g) | 91.2% (91g) | 100.0% | 0.09 | 11.8 |
| `r17_s4_jugg_macro` | 100 | `72-0-28` | **72.00%** | [62.0, 81.0] | +8.0 | **75.0%** (8g) | 71.7% (92g) | 97.0% | 0.08 | 12.6 |
| `r17_s2_jugg_def` | 100 | `89-0-11` | **89.00%** | [82.0, 95.0] | -6.0 | **85.7%** (7g) | 89.2% (93g) | 100.0% | 0.07 | 12.3 |
| `r17_s3_tempo_jugg` | 100 | `70-0-30` | **70.00%** | [60.0, 79.0] | -4.0 | **50.0%** (8g) | 71.7% (92g) | 99.0% | 0.08 | 13.1 |

- **M4 Mean WR:** **80.50%** (Worst: `r17_s3_tempo_jugg` 70.00%) | **Max |seat_skew|:** `14.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **75.00%** `24-0-8` (32g, 8.0% of M4, Wilson 95% CI [57.9, 86.8])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 80.98% `298-0-70` (368g, 92.0% of M4, Wilson 95% CI [76.7, 84.7])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `41-0-59` | **41.00%** | [32.0, 51.0] | -6.0 | 4.10 | 0.00 | 0.000 | 25.4 | 62.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `6.00pp`
