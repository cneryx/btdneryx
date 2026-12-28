# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u650` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s5\farm_s5_foundation\ckpt_u650.pt`) | **Update:** `650` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0145` (rank **18/52**, range `[-0.122, +0.089]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `125.5s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.493/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.687/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 92.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`8/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.493/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.546 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.687/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 92.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 95.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 87.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 71.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 59.25% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 59.05% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 40.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 100.0% | 100.0% | 1.49 | 0.546 | 4.69 | 6.44 | 9.96 | 0.14 | 0.00 | 79.7% (1160/1455) | 45.87% (n=1977) | 0.87 | 0.00 | 17.6 (58%/12%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.19 | 0.703 | 6.17 | 5.08 | 8.51 | 0.27 | 0.00 | 64.6% (235/364) | 21.65% (n=937) | 2.09 | 0.00 | 22.8 (98%/49%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 1.98 | 0.560 | 6.91 | 5.13 | 10.10 | 0.13 | 0.00 | 97.5% (197/202) | 23.90% (n=417) | 1.50 | 0.00 | 19.6 (99%/6%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.88 | 0.338 | 3.92 | 7.65 | 16.50 | 0.01 | N/A | 90.2% (165/183) | 95.43% (n=211) | 0.71 | 0.00 | 16.9 (72%/0%) |
| **M4_V5_Gauntlet** | 400 | 100.0% | 100.0% | 1.33 | 0.569 | 3.77 | 6.93 | 11.74 | 0.04 | 0.00 | 79.8% (563/706) | 97.79% (n=412) | 0.17 | 0.00 | 14.8 (22%/0%) |
| **M5_Forks** | 100 | 0.0% | 90.0% | 2.48 | 2.114 | 0.76 | 20.35 | 19.86 | 1.03 | 0.05 | 86.4% (38/44) | N/A | 6.48 | 0.05 | 27.4 (92%/77%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=48-0-52` | P0=48.00% vs P1=52.00% | `seat_skew=-4.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `92-0-8` | **92.00%** | [85.0, 95.9] | [86.0, 97.0] | 100.0% | 2.37 | 0.860 | 26.9 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `95-0-5` | **95.00%** | [88.8, 97.8] | [90.0, 99.0] | 100.0% | 2.02 | 0.547 | 18.8 | 97.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `87-0-13` | **87.00%** | [81.0, 93.0] | 94.0% / 80.0% | +14.0 | 100.0% | 1.00 | 100.0% | 17.6 |
| 3b Rusher | `c3_t128_fork25` | 100 | `71-0-29` | **71.00%** | [62.0, 80.0] | 66.0% / 76.0% | -10.0 | 100.0% | 0.76 | 100.0% | 16.2 |

- **3a True V4 Farmers Mean WR:** `87.00%` | **3b 0-Farm V4 Rushers Mean WR:** `71.00%` | **Mean |seat_skew|:** `12.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `64-0-36` | **64.00%** | [55.0, 73.0] | +12.0 | **64.0%** (100g) | N/A (0g) | 100.0% | 1.37 | 13.6 |
| `r17_s4_jugg_macro` | 100 | `65-0-35` | **65.00%** | [56.0, 74.0] | +10.0 | **64.7%** (99g) | 100.0% (1g) | 100.0% | 1.15 | 14.7 |
| `r17_s2_jugg_def` | 100 | `65-0-35` | **65.00%** | [55.0, 75.0] | -2.0 | **65.0%** (100g) | N/A (0g) | 100.0% | 1.29 | 13.5 |
| `r17_s3_tempo_jugg` | 100 | `43-0-57` | **43.00%** | [33.0, 54.0] | -14.0 | **42.4%** (99g) | 100.0% (1g) | 100.0% | 1.50 | 17.4 |

- **M4 Mean WR:** **59.25%** (Worst: `r17_s3_tempo_jugg` 43.00%) | **Max |seat_skew|:** `14.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **59.05%** `235-0-163` (398g, 99.5% of M4, Wilson 95% CI [54.1, 63.8])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 100.00% `2-0-0` (2g, 0.5% of M4, Wilson 95% CI [34.2, 100.0])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `40-0-60` | **40.00%** | [30.0, 50.0] | +4.0 | 6.48 | 0.05 | 0.000 | 27.4 | 74.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `4.00pp`
