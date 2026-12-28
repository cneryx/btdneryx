# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u1000` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s3\farm_s3_wB\ckpt_u1000.pt`) | **Update:** `1000` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0413` (rank **23/52**, range `[-0.133, +0.048]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `149.4s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 10.22% | >= 85.0% | **FAIL** |
| M1 Max 2-0+ Plantations/g | 1.154/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.357/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 10.22% | >= 60.0% | **FAIL** |
| M1 Max 2-0+ Plantations/g | 1.154/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.659 | >= 0.65 | **PASS** |
| M1 UpgFarmP1/g | 3.357/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 93.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 97.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 88.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 67.25% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 68.03% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 64.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 10.2% | 99.9% | 1.15 | 0.659 | 3.36 | 11.01 | 15.13 | 0.31 | 0.00 | 93.0% (980/1054) | 85.51% (n=109) | 1.39 | 0.00 | 17.3 (67%/6%) |
| **M2_Bots** | 200 | 38.5% | 100.0% | 1.39 | 0.713 | 3.82 | 9.85 | 13.48 | 0.36 | 0.00 | 92.2% (261/283) | 93.56% (n=84) | 1.51 | 0.00 | 16.9 (55%/12%) |
| **M1_SelfPlay** | 100 | 0.0% | 100.0% | 1.50 | 0.518 | 4.79 | 13.50 | 16.62 | 0.08 | 0.00 | 96.4% (159/165) | N/A | 2.48 | 0.00 | 19.1 (95%/2%) |
| **M3_V4** | 200 | 7.0% | 99.5% | 0.64 | 0.323 | 2.62 | 13.12 | 16.38 | 0.27 | N/A | 94.3% (116/123) | 61.70% (n=22) | 0.59 | 0.00 | 16.1 (60%/0%) |
| **M4_V5_Gauntlet** | 400 | 0.2% | 100.0% | 1.21 | 0.836 | 3.13 | 10.27 | 15.88 | 0.38 | 0.00 | 91.9% (444/483) | 34.65% (n=3) | 1.47 | 0.00 | 17.6 (71%/7%) |
| **M5_Forks** | 100 | 0.0% | 85.0% | 2.44 | 2.440 | 0.06 | 20.11 | 19.86 | 0.89 | 0.05 | 91.9% (68/74) | N/A | 8.55 | 0.05 | 27.2 (93%/75%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=50-1-49` | P0=50.50% vs P1=49.50% | `seat_skew=+1.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `98-0-2` | **98.00%** | [93.0, 99.5] | [95.0, 100.0] | 37.0% | 1.64 | 0.836 | 18.7 | 73.0% |
| `R13Punisher (mode=32)` | 100 | `93-0-7` | **93.00%** | [86.2, 96.6] | [88.0, 97.0] | 40.0% | 1.14 | 0.590 | 15.0 | 37.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `97-0-3` | **97.00%** | [93.0, 100.0] | 96.0% / 98.0% | -2.0 | 14.0% | 0.91 | 100.0% | 17.7 |
| 3b Rusher | `c3_t128_fork25` | 100 | `88-0-12` | **88.00%** | [81.0, 94.0] | 92.0% / 84.0% | +8.0 | 0.0% | 0.37 | 100.0% | 14.5 |

- **3a True V4 Farmers Mean WR:** `97.00%` | **3b 0-Farm V4 Rushers Mean WR:** `88.00%` | **Mean |seat_skew|:** `5.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `73-0-27` | **73.00%** | [66.0, 80.0] | -10.0 | **76.8%** (95g) | 0.0% (5g) | 0.0% | 1.14 | 17.3 |
| `r17_s4_jugg_macro` | 100 | `91-0-9` | **91.00%** | [85.0, 96.0] | +2.0 | **91.0%** (100g) | N/A (0g) | 0.0% | 1.06 | 18.1 |
| `r17_s2_jugg_def` | 100 | `52-1-47` | **52.50%** | [42.5, 62.5] | -3.0 | **51.6%** (96g) | 75.0% (4g) | 0.0% | 0.98 | 14.0 |
| `r17_s3_tempo_jugg` | 100 | `52-1-47` | **52.50%** | [43.0, 61.5] | -13.0 | **52.5%** (100g) | N/A (0g) | 1.0% | 1.65 | 20.9 |

- **M4 Mean WR:** **67.25%** (Worst: `r17_s2_jugg_def` 52.50%) | **Max |seat_skew|:** `13.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **68.03%** `265-2-124` (391g, 97.8% of M4, Wilson 95% CI [63.2, 72.5])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 33.33% `3-0-6` (9g, 2.2% of M4, Wilson 95% CI [12.1, 64.6])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `64-0-36` | **64.00%** | [54.0, 74.0] | -12.0 | 8.55 | 0.05 | 0.000 | 27.2 | 65.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `12.00pp`
