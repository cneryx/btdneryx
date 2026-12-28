# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u1050` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s5\farm_s5_macro\ckpt_u1050.pt`) | **Update:** `1050` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0381` (rank **24/52**, range `[-0.124, +0.084]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `130.9s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.374/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.606/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 97.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`10/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.374/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.707 | >= 0.65 | **PASS** |
| M1 UpgFarmP1/g | 3.606/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 97.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 95.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 99.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 73.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 65.75% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 65.75% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 58.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 100.0% | 100.0% | 1.37 | 0.707 | 3.61 | 7.78 | 12.08 | 0.04 | 0.00 | 93.6% (999/1067) | 91.67% (n=974) | 0.78 | 0.00 | 17.2 (56%/12%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 1.98 | 0.852 | 4.47 | 6.49 | 9.87 | 0.07 | 0.00 | 84.9% (219/258) | 92.03% (n=216) | 1.38 | 0.00 | 21.3 (98%/46%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 1.91 | 0.632 | 5.86 | 7.54 | 15.94 | 0.02 | 0.00 | 99.0% (194/196) | 92.73% (n=108) | 1.98 | 0.00 | 19.7 (97%/7%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.99 | 0.552 | 3.11 | 8.32 | 17.00 | 0.00 | N/A | 97.6% (122/125) | 93.30% (n=210) | 0.77 | 0.00 | 16.7 (76%/0%) |
| **M4_V5_Gauntlet** | 400 | 100.0% | 100.0% | 1.13 | 0.730 | 2.86 | 8.21 | 13.15 | 0.05 | 0.00 | 95.1% (464/488) | 90.46% (n=440) | 0.20 | 0.00 | 14.8 (16%/3%) |
| **M5_Forks** | 100 | 0.0% | 85.0% | 2.44 | 2.405 | 0.35 | 20.11 | 19.86 | 0.96 | 0.05 | 77.3% (34/44) | N/A | 6.52 | 0.01 | 27.0 (94%/75%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=50-0-50` | P0=50.00% vs P1=50.00% | `seat_skew=+0.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `97-0-3` | **97.00%** | [91.5, 99.0] | [93.0, 100.0] | 100.0% | 2.16 | 0.978 | 24.4 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `95-0-5` | **95.00%** | [88.8, 97.8] | [90.0, 99.0] | 100.0% | 1.79 | 0.727 | 18.3 | 97.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `99-0-1` | **99.00%** | [97.0, 100.0] | 98.0% / 100.0% | -2.0 | 100.0% | 1.01 | 100.0% | 18.1 |
| 3b Rusher | `c3_t128_fork25` | 100 | `73-0-27` | **73.00%** | [64.0, 82.0] | 76.0% / 70.0% | +6.0 | 100.0% | 0.97 | 100.0% | 15.2 |

- **3a True V4 Farmers Mean WR:** `99.00%` | **3b 0-Farm V4 Rushers Mean WR:** `73.00%` | **Mean |seat_skew|:** `4.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `70-0-30` | **70.00%** | [61.0, 78.0] | -8.0 | **70.0%** (100g) | N/A (0g) | 100.0% | 1.21 | 14.0 |
| `r17_s4_jugg_macro` | 100 | `80-0-20` | **80.00%** | [71.0, 88.0] | +8.0 | **80.0%** (100g) | N/A (0g) | 100.0% | 1.01 | 13.9 |
| `r17_s2_jugg_def` | 100 | `73-0-27` | **73.00%** | [64.0, 81.0] | -2.0 | **73.0%** (100g) | N/A (0g) | 100.0% | 1.10 | 13.9 |
| `r17_s3_tempo_jugg` | 100 | `40-0-60` | **40.00%** | [30.0, 50.0] | +0.0 | **40.0%** (100g) | N/A (0g) | 100.0% | 1.21 | 17.6 |

- **M4 Mean WR:** **65.75%** (Worst: `r17_s3_tempo_jugg` 40.00%) | **Max |seat_skew|:** `8.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **65.75%** `263-0-137` (400g, 100.0% of M4, Wilson 95% CI [61.0, 70.2])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** N/A `0-0-0` (0g, 0.0% of M4, Wilson 95% CI N/A)

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `58-0-42` | **58.00%** | [47.0, 69.0] | +16.0 | 6.52 | 0.01 | 0.000 | 27.0 | 67.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `16.00pp`
