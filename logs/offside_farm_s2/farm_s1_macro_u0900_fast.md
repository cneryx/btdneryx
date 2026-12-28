# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u900` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s2\farm_s1_macro\ckpt_u900.pt`) | **Update:** `900` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0500` (rank **35/52**, range `[-0.084, +0.032]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `135.1s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 98.67% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.336/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 1.541/g | >= 3.0/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 91.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`5/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 98.67% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.336/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.122 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 1.541/g | >= 2.5/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 91.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 96.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 96.5% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 49.0% | >= 50.0% | **FAIL** |
| M4 V5 Gauntlet Mean WR% | 63.38% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 43.18% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock WR% | 46.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 98.7% | 100.0% | 0.34 | 0.122 | 1.54 | 13.62 | 14.79 | 0.01 | 0.00 | 65.0% (410/631) | 76.22% (n=1087) | 0.46 | 0.00 | 15.4 (47%/2%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 1.15 | 0.381 | 4.12 | 12.84 | 14.79 | 0.01 | 0.00 | 61.4% (261/425) | 84.80% (n=248) | 0.96 | 0.00 | 19.0 (90%/7%) |
| **M1_SelfPlay** | 100 | 99.0% | 100.0% | 0.29 | 0.108 | 1.66 | 15.90 | N/A | 0.00 | N/A | 71.2% (37/52) | 78.35% (n=116) | 0.90 | 0.00 | 18.4 (95%/0%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.11 | 0.051 | 0.70 | 15.91 | N/A | 0.00 | N/A | 82.1% (23/28) | 77.62% (n=263) | 0.50 | 0.00 | 15.4 (53%/0%) |
| **M4_V5_Gauntlet** | 400 | 97.2% | 100.0% | 0.06 | 0.032 | 0.64 | 14.32 | N/A | 0.00 | N/A | 70.6% (89/126) | 70.26% (n=460) | 0.08 | 0.00 | 12.8 (10%/0%) |
| **M5_Forks** | 100 | 0.0% | 88.0% | 2.46 | 1.790 | 0.63 | 20.17 | 19.86 | 0.87 | 0.06 | 71.7% (43/60) | N/A | 5.43 | 0.00 | 25.6 (95%/73%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=42-0-58` | P0=42.00% vs P1=58.00% | `seat_skew=-16.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `91-0-9` | **91.00%** | [83.8, 95.2] | [85.0, 96.0] | 100.0% | 1.54 | 0.512 | 20.3 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `96-0-4` | **96.00%** | [90.2, 98.4] | [92.0, 99.0] | 100.0% | 0.75 | 0.251 | 17.6 | 80.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `96-1-3` | **96.50%** | [93.0, 99.5] | 100.0% / 93.0% | +7.0 | 100.0% | 0.19 | 100.0% | 17.8 |
| 3b Rusher | `c3_t128_fork25` | 100 | `49-0-51` | **49.00%** | [40.0, 58.0] | 42.0% / 56.0% | -14.0 | 100.0% | 0.03 | 100.0% | 13.1 |

- **3a True V4 Farmers Mean WR:** `96.50%` | **3b 0-Farm V4 Rushers Mean WR:** `49.00%` | **Mean |seat_skew|:** `10.50pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `73-0-27` | **73.00%** | [65.0, 81.0] | +2.0 | **33.3%** (6g) | 75.5% (94g) | 100.0% | 0.06 | 12.4 |
| `r17_s4_jugg_macro` | 100 | `41-1-58` | **41.50%** | [31.5, 51.0] | +1.0 | **41.7%** (6g) | 41.5% (94g) | 95.0% | 0.06 | 14.2 |
| `r17_s2_jugg_def` | 100 | `53-0-47` | **53.00%** | [45.0, 62.0] | -10.0 | **50.0%** (4g) | 53.1% (96g) | 97.0% | 0.04 | 12.7 |
| `r17_s3_tempo_jugg` | 100 | `86-0-14` | **86.00%** | [79.0, 92.0] | +0.0 | **50.0%** (6g) | 88.3% (94g) | 97.0% | 0.06 | 12.0 |

- **M4 Mean WR:** **63.38%** (Worst: `r17_s4_jugg_macro` 41.50%) | **Max |seat_skew|:** `10.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **43.18%** `9-1-12` (22g, 5.5% of M4, Wilson 95% CI [25.1, 63.3])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 64.55% `244-0-134` (378g, 94.5% of M4, Wilson 95% CI [59.6, 69.2])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `46-0-54` | **46.00%** | [36.0, 56.0] | -16.0 | 5.43 | 0.00 | 0.000 | 25.6 | 65.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `16.00pp`
