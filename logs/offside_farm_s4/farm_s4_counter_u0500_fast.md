# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u500` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s4\farm_s4_counter\ckpt_u500.pt`) | **Update:** `500` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0292` (rank **19/52**, range `[-0.136, +0.050]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `136.7s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.56% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.402/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.946/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 96.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.56% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.402/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.637 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 3.946/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 96.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 94.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 95.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 83.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 60.5% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 60.65% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 57.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.6% | 100.0% | 1.40 | 0.637 | 3.95 | 7.62 | 10.29 | 0.13 | 0.00 | 78.9% (1312/1662) | 98.06% (n=416) | 2.61 | 0.00 | 18.1 (62%/17%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.02 | 0.836 | 5.05 | 6.51 | 9.10 | 0.28 | 0.00 | 83.9% (413/492) | 97.24% (n=206) | 3.98 | 0.00 | 20.8 (98%/32%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 1.84 | 0.641 | 5.55 | 7.95 | 10.56 | 0.06 | 0.00 | 96.7% (173/179) | 99.90% (n=90) | 6.87 | 0.00 | 22.9 (100%/52%) |
| **M3_V4** | 200 | 98.0% | 100.0% | 1.00 | 0.411 | 3.98 | 8.89 | 15.60 | 0.01 | N/A | 93.2% (204/219) | 96.01% (n=31) | 1.33 | 0.00 | 17.5 (82%/0%) |
| **M4_V5_Gauntlet** | 400 | 100.0% | 100.0% | 1.18 | 0.651 | 2.98 | 7.46 | 12.93 | 0.10 | 0.00 | 67.6% (522/772) | 98.82% (n=89) | 1.49 | 0.00 | 15.7 (24%/10%) |
| **M5_Forks** | 100 | 0.0% | 86.0% | 2.44 | 2.375 | 0.09 | 20.11 | 19.86 | 0.89 | 0.05 | 95.2% (79/83) | N/A | 9.69 | 0.04 | 27.0 (96%/75%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=42-0-58` | P0=42.00% vs P1=58.00% | `seat_skew=-16.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `96-0-4` | **96.00%** | [90.2, 98.4] | [92.0, 99.0] | 100.0% | 2.04 | 0.972 | 22.1 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `94-0-6` | **94.00%** | [87.5, 97.2] | [89.0, 98.0] | 100.0% | 2.01 | 0.700 | 19.4 | 96.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `95-0-5` | **95.00%** | [91.0, 99.0] | 96.0% / 94.0% | +2.0 | 96.0% | 1.05 | 100.0% | 18.1 |
| 3b Rusher | `c3_t128_fork25` | 100 | `83-0-17` | **83.00%** | [76.0, 90.0] | 78.0% / 88.0% | -10.0 | 100.0% | 0.96 | 100.0% | 16.9 |

- **3a True V4 Farmers Mean WR:** `95.00%` | **3b 0-Farm V4 Rushers Mean WR:** `83.00%` | **Mean |seat_skew|:** `6.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `62-0-38` | **62.00%** | [53.0, 71.0] | +4.0 | **62.6%** (99g) | 0.0% (1g) | 100.0% | 1.28 | 13.7 |
| `r17_s4_jugg_macro` | 100 | `76-0-24` | **76.00%** | [67.0, 84.0] | -24.0 | **76.0%** (100g) | N/A (0g) | 100.0% | 1.04 | 14.1 |
| `r17_s2_jugg_def` | 100 | `76-0-24` | **76.00%** | [68.0, 84.0] | +4.0 | **76.0%** (100g) | N/A (0g) | 100.0% | 1.05 | 13.8 |
| `r17_s3_tempo_jugg` | 100 | `28-0-72` | **28.00%** | [19.0, 37.0] | -16.0 | **28.0%** (100g) | N/A (0g) | 100.0% | 1.35 | 21.2 |

- **M4 Mean WR:** **60.50%** (Worst: `r17_s3_tempo_jugg` 28.00%) | **Max |seat_skew|:** `24.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **60.65%** `242-0-157` (399g, 99.8% of M4, Wilson 95% CI [55.8, 65.3])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 0.00% `0-0-1` (1g, 0.2% of M4, Wilson 95% CI [0.0, 79.3])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `57-0-43` | **57.00%** | [47.0, 67.0] | +2.0 | 9.69 | 0.04 | 0.000 | 27.0 | 66.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `2.00pp`
