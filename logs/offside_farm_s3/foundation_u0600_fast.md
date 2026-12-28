# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u600` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s3\farm_s3_macro_foundation\ckpt_u600.pt`) | **Update:** `600` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0293` (rank **21/52**, range `[-0.142, +0.051]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `143.4s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.56% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.476/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.104/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.56% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.476/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.564 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.104/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 94.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 69.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 57.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 67.0% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 67.0% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 53.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.6% | 100.0% | 1.48 | 0.564 | 4.10 | 6.88 | 8.37 | 0.03 | 0.00 | 62.7% (831/1325) | 53.75% (n=1477) | 1.47 | 0.00 | 17.7 (56%/16%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.39 | 0.771 | 5.97 | 5.10 | 7.78 | 0.07 | 0.00 | 57.1% (217/380) | 28.28% (n=712) | 2.83 | 0.00 | 22.2 (100%/41%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.45 | 0.892 | 5.23 | 5.11 | 7.70 | 0.00 | 0.00 | 77.7% (164/211) | 39.47% (n=254) | 5.82 | 0.00 | 22.6 (100%/53%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.69 | 0.259 | 3.31 | 9.48 | N/A | 0.00 | N/A | 81.1% (73/90) | 95.17% (n=211) | 0.66 | 0.00 | 16.3 (65%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.0% | 100.0% | 1.17 | 0.532 | 3.29 | 7.33 | 10.99 | 0.01 | 0.00 | 58.5% (377/644) | 97.15% (n=300) | 0.12 | 0.00 | 14.9 (18%/2%) |
| **M5_Forks** | 100 | 0.0% | 86.0% | 2.47 | 2.470 | 0.18 | 20.23 | 19.90 | 0.84 | 0.05 | 85.7% (48/56) | N/A | 7.24 | 0.07 | 26.8 (97%/75%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=44-0-56` | P0=44.00% vs P1=56.00% | `seat_skew=-12.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `98-0-2` | **98.00%** | [93.0, 99.5] | [95.0, 100.0] | 100.0% | 2.73 | 0.959 | 25.2 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `94-0-6` | **94.00%** | [87.5, 97.2] | [89.0, 98.0] | 100.0% | 2.05 | 0.583 | 19.2 | 100.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `69-0-31` | **69.00%** | [59.0, 78.0] | 78.0% / 60.0% | +18.0 | 100.0% | 0.76 | 100.0% | 17.4 |
| 3b Rusher | `c3_t128_fork25` | 100 | `57-0-43` | **57.00%** | [47.0, 67.0] | 50.0% / 64.0% | -14.0 | 100.0% | 0.61 | 100.0% | 15.3 |

- **3a True V4 Farmers Mean WR:** `69.00%` | **3b 0-Farm V4 Rushers Mean WR:** `57.00%` | **Mean |seat_skew|:** `16.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `78-0-22` | **78.00%** | [70.0, 86.0] | -12.0 | **78.8%** (99g) | 0.0% (1g) | 100.0% | 1.30 | 13.9 |
| `r17_s4_jugg_macro` | 100 | `77-0-23` | **77.00%** | [69.0, 85.0] | -2.0 | **77.0%** (100g) | N/A (0g) | 100.0% | 1.07 | 14.0 |
| `r17_s2_jugg_def` | 100 | `75-0-25` | **75.00%** | [67.0, 83.0] | -10.0 | **74.5%** (98g) | 100.0% (2g) | 100.0% | 1.18 | 13.8 |
| `r17_s3_tempo_jugg` | 100 | `38-0-62` | **38.00%** | [28.0, 48.0] | -4.0 | **38.0%** (100g) | N/A (0g) | 96.0% | 1.13 | 17.9 |

- **M4 Mean WR:** **67.00%** (Worst: `r17_s3_tempo_jugg` 38.00%) | **Max |seat_skew|:** `12.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **67.00%** `266-0-131` (397g, 99.2% of M4, Wilson 95% CI [62.2, 71.5])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 66.67% `2-0-1` (3g, 0.8% of M4, Wilson 95% CI [20.8, 93.8])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `53-0-47` | **53.00%** | [44.0, 62.0] | -10.0 | 7.24 | 0.07 | 0.000 | 26.8 | 69.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `10.00pp`
