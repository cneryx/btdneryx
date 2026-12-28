# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u1000` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s2\farm_s2_combat\ckpt_u1000.pt`) | **Update:** `1000` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0237` (rank **28/52**, range `[-0.080, +0.039]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `140.2s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.89% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.58/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 1.79/g | >= 3.0/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 92.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`8/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.89% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.58/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.448 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 1.79/g | >= 2.5/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 92.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 89.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 91.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 52.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 65.62% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 54.37% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 74.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.9% | 99.9% | 0.58 | 0.448 | 1.79 | 10.18 | 12.92 | 0.13 | 0.00 | 80.6% (299/371) | 60.74% (n=1546) | 0.62 | 0.00 | 15.6 (51%/3%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 1.28 | 0.752 | 3.30 | 10.34 | 12.92 | 0.29 | 0.00 | 80.4% (213/265) | 56.84% (n=395) | 1.52 | 0.00 | 19.3 (92%/14%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 0.56 | 0.498 | 1.66 | 9.48 | N/A | 0.01 | N/A | 73.7% (14/19) | 58.35% (n=181) | 1.09 | 0.00 | 18.9 (100%/0%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.14 | 0.130 | 0.94 | 9.67 | N/A | 0.00 | N/A | 100.0% (4/4) | 56.25% (n=365) | 0.47 | 0.00 | 15.3 (48%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.8% | 99.8% | 0.46 | 0.442 | 1.49 | 10.32 | N/A | 0.05 | N/A | 81.9% (68/83) | 66.71% (n=605) | 0.12 | 0.00 | 13.1 (18%/0%) |
| **M5_Forks** | 100 | 0.0% | 84.0% | 2.45 | 2.428 | 0.14 | 20.11 | 19.90 | 0.96 | 0.06 | 87.3% (48/55) | N/A | 13.40 | 0.00 | 28.5 (94%/73%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=41-0-59` | P0=41.00% vs P1=59.00% | `seat_skew=-18.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `92-0-8` | **92.00%** | [85.0, 95.9] | [86.0, 97.0] | 100.0% | 1.58 | 0.938 | 20.8 | 98.0% |
| `R13Punisher (mode=32)` | 100 | `89-0-11` | **89.00%** | [81.4, 93.8] | [82.0, 95.0] | 100.0% | 0.98 | 0.567 | 17.9 | 87.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `91-0-9` | **91.00%** | [86.0, 96.0] | 90.0% / 92.0% | -2.0 | 100.0% | 0.12 | 100.0% | 17.9 |
| 3b Rusher | `c3_t128_fork25` | 100 | `52-0-48` | **52.00%** | [41.0, 63.0] | 58.0% / 46.0% | +12.0 | 100.0% | 0.15 | 100.0% | 12.8 |

- **3a True V4 Farmers Mean WR:** `91.00%` | **3b 0-Farm V4 Rushers Mean WR:** `52.00%` | **Mean |seat_skew|:** `7.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `85-0-15` | **85.00%** | [78.0, 91.0] | +6.0 | **76.2%** (42g) | 91.4% (58g) | 100.0% | 0.42 | 11.8 |
| `r17_s4_jugg_macro` | 100 | `62-1-37` | **62.50%** | [52.5, 72.5] | +13.0 | **59.4%** (48g) | 65.4% (52g) | 100.0% | 0.48 | 14.8 |
| `r17_s2_jugg_def` | 100 | `45-0-55` | **45.00%** | [35.0, 55.0] | -2.0 | **42.6%** (54g) | 47.8% (46g) | 100.0% | 0.54 | 12.9 |
| `r17_s3_tempo_jugg` | 100 | `70-0-30` | **70.00%** | [61.0, 79.0] | +20.0 | **41.0%** (39g) | 88.5% (61g) | 99.0% | 0.39 | 12.8 |

- **M4 Mean WR:** **65.62%** (Worst: `r17_s2_jugg_def` 45.00%) | **Max |seat_skew|:** `20.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **54.37%** `99-1-83` (183g, 45.8% of M4, Wilson 95% CI [47.1, 61.4])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 75.12% `163-0-54` (217g, 54.2% of M4, Wilson 95% CI [69.0, 80.4])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `74-0-26` | **74.00%** | [67.0, 81.0] | -12.0 | 13.40 | 0.00 | 0.000 | 28.5 | 69.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `12.00pp`
