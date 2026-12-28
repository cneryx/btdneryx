# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u700` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s4\farm_s4_foundation\ckpt_u700.pt`) | **Update:** `700` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0188` (rank **18/52**, range `[-0.136, +0.069]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `140.9s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.69/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 5.067/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 94.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`10/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.69/g | >= 1.5/g | **PASS** |
| M1 ConvRatio (anti-dummy) | 0.552 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 5.067/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 94.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 95.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 88.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 69.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 53.25% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 52.93% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 50.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 100.0% | 100.0% | 1.69 | 0.552 | 5.07 | 7.12 | 10.63 | 0.14 | 0.00 | 77.7% (1391/1791) | 86.85% (n=952) | 1.00 | 0.00 | 17.4 (56%/11%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.44 | 0.664 | 6.95 | 6.26 | 8.95 | 0.30 | 0.00 | 63.2% (295/467) | 72.45% (n=288) | 1.83 | 0.00 | 21.0 (99%/30%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.58 | 0.785 | 6.60 | 6.35 | 9.07 | 0.12 | 0.00 | 95.5% (254/266) | 87.07% (n=116) | 2.75 | 0.00 | 20.7 (100%/24%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 1.03 | 0.307 | 4.66 | 8.27 | 15.35 | 0.01 | N/A | 84.2% (186/221) | 95.68% (n=213) | 0.68 | 0.00 | 16.7 (58%/0%) |
| **M4_V5_Gauntlet** | 400 | 100.0% | 100.0% | 1.43 | 0.559 | 3.94 | 7.25 | 12.42 | 0.00 | 0.00 | 78.4% (656/837) | 93.52% (n=335) | 0.30 | 0.00 | 15.1 (22%/2%) |
| **M5_Forks** | 100 | 0.0% | 92.0% | 2.49 | 1.700 | 1.84 | 20.58 | 19.86 | 0.94 | 0.05 | 63.6% (42/66) | N/A | 8.15 | 0.04 | 27.6 (96%/78%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=49-1-50` | P0=49.50% vs P1=50.50% | `seat_skew=-1.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `94-0-6` | **94.00%** | [87.5, 97.2] | [89.0, 98.0] | 100.0% | 2.87 | 0.883 | 23.0 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `95-0-5` | **95.00%** | [88.8, 97.8] | [90.0, 99.0] | 100.0% | 2.00 | 0.446 | 19.0 | 98.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `88-0-12` | **88.00%** | [82.0, 94.0] | 88.0% / 88.0% | +0.0 | 100.0% | 1.32 | 100.0% | 18.5 |
| 3b Rusher | `c3_t128_fork25` | 100 | `69-0-31` | **69.00%** | [60.0, 78.0] | 66.0% / 72.0% | -6.0 | 100.0% | 0.74 | 100.0% | 14.9 |

- **3a True V4 Farmers Mean WR:** `88.00%` | **3b 0-Farm V4 Rushers Mean WR:** `69.00%` | **Mean |seat_skew|:** `3.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `58-0-42` | **58.00%** | [48.0, 68.0] | -12.0 | **57.7%** (97g) | 66.7% (3g) | 100.0% | 1.39 | 14.0 |
| `r17_s4_jugg_macro` | 100 | `52-0-48` | **52.00%** | [42.0, 61.0] | +0.0 | **52.5%** (99g) | 0.0% (1g) | 100.0% | 1.32 | 14.2 |
| `r17_s2_jugg_def` | 100 | `52-0-48` | **52.00%** | [42.0, 62.0] | -4.0 | **50.5%** (97g) | 100.0% (3g) | 100.0% | 1.25 | 13.6 |
| `r17_s3_tempo_jugg` | 100 | `51-0-49` | **51.00%** | [42.0, 60.0] | -10.0 | **51.0%** (100g) | N/A (0g) | 100.0% | 1.74 | 18.7 |

- **M4 Mean WR:** **53.25%** (Worst: `r17_s3_tempo_jugg` 51.00%) | **Max |seat_skew|:** `12.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **52.93%** `208-0-185` (393g, 98.2% of M4, Wilson 95% CI [48.0, 57.8])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 71.43% `5-0-2` (7g, 1.8% of M4, Wilson 95% CI [35.9, 91.8])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `50-0-50` | **50.00%** | [40.0, 60.0] | -4.0 | 8.15 | 0.04 | 0.000 | 27.6 | 68.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `4.00pp`
