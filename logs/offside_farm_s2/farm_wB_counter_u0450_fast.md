# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u450` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s2\farm_wB_counter\ckpt_u450.pt`) | **Update:** `450` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0442` (rank **32/52**, range `[-0.087, +0.041]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `129.0s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`1/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 63.0% | >= 85.0% | **FAIL** |
| M1 Max 2-0+ Plantations/g | 0.259/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 2.016/g | >= 3.0/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 94.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`5/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 63.0% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.259/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.057 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 2.016/g | >= 2.5/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 94.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 94.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 86.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 42.0% | >= 50.0% | **FAIL** |
| M4 V5 Gauntlet Mean WR% | 54.25% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 33.33% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock WR% | 45.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 63.0% | 96.3% | 0.26 | 0.057 | 2.02 | 13.50 | 15.44 | 0.01 | 0.00 | 61.9% (633/1022) | 77.60% (n=691) | 0.38 | 0.00 | 15.4 (49%/0%) |
| **M2_Bots** | 200 | 99.5% | 100.0% | 1.02 | 0.218 | 5.59 | 12.94 | 15.44 | 0.02 | 0.00 | 58.1% (359/618) | 88.95% (n=221) | 0.50 | 0.00 | 18.6 (93%/1%) |
| **M1_SelfPlay** | 100 | 83.0% | 99.0% | 0.19 | 0.044 | 2.52 | 16.95 | N/A | 0.01 | N/A | 63.3% (131/207) | 87.76% (n=93) | 0.96 | 0.00 | 18.8 (95%/0%) |
| **M3_V4** | 200 | 91.5% | 95.5% | 0.03 | 0.012 | 0.80 | 16.67 | N/A | 0.00 | N/A | 78.9% (56/71) | 81.44% (n=232) | 0.51 | 0.00 | 15.1 (50%/0%) |
| **M4_V5_Gauntlet** | 400 | 25.5% | 94.2% | 0.01 | 0.003 | 0.71 | 15.33 | N/A | 0.00 | N/A | 69.0% (87/126) | 47.67% (n=145) | 0.12 | 0.00 | 13.1 (15%/0%) |
| **M5_Forks** | 100 | 0.0% | 91.0% | 2.48 | 1.161 | 2.87 | 20.13 | 19.86 | 0.92 | 0.06 | 45.6% (63/138) | N/A | 3.03 | 0.00 | 24.6 (94%/72%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=42-0-58` | P0=42.00% vs P1=58.00% | `seat_skew=-16.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `94-0-6` | **94.00%** | [87.5, 97.2] | [89.0, 98.0] | 99.0% | 1.28 | 0.235 | 19.3 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `94-0-6` | **94.00%** | [87.5, 97.2] | [89.0, 98.0] | 100.0% | 0.77 | 0.202 | 17.8 | 86.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `86-0-14` | **86.00%** | [79.0, 92.0] | 82.0% / 90.0% | -8.0 | 96.0% | 0.04 | 100.0% | 17.7 |
| 3b Rusher | `c3_t128_fork25` | 100 | `42-0-58` | **42.00%** | [31.0, 53.0] | 44.0% / 40.0% | +4.0 | 87.0% | 0.02 | 100.0% | 12.5 |

- **3a True V4 Farmers Mean WR:** `86.00%` | **3b 0-Farm V4 Rushers Mean WR:** `42.00%` | **Mean |seat_skew|:** `6.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `77-0-23` | **77.00%** | [69.0, 84.0] | +6.0 | **33.3%** (3g) | 78.3% (97g) | 51.0% | 0.03 | 12.0 |
| `r17_s4_jugg_macro` | 100 | `35-0-65` | **35.00%** | [26.0, 44.0] | +2.0 | N/A (0g) | 35.0% (100g) | 16.0% | 0.00 | 14.5 |
| `r17_s2_jugg_def` | 100 | `53-0-47` | **53.00%** | [44.0, 62.0] | -10.0 | N/A (0g) | 53.0% (100g) | 29.0% | 0.00 | 12.4 |
| `r17_s3_tempo_jugg` | 100 | `52-0-48` | **52.00%** | [41.0, 63.0] | -8.0 | N/A (0g) | 52.0% (100g) | 6.0% | 0.00 | 13.5 |

- **M4 Mean WR:** **54.25%** (Worst: `r17_s4_jugg_macro` 35.00%) | **Max |seat_skew|:** `10.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **33.33%** `1-0-2` (3g, 0.8% of M4, Wilson 95% CI [6.2, 79.2])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 54.41% `216-0-181` (397g, 99.2% of M4, Wilson 95% CI [49.5, 59.2])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `45-0-55` | **45.00%** | [34.0, 56.0] | +2.0 | 3.03 | 0.00 | 0.000 | 24.6 | 58.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `2.00pp`
