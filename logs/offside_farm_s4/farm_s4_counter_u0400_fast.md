# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u400` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s4\farm_s4_counter\ckpt_u400.pt`) | **Update:** `400` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0276` (rank **19/52**, range `[-0.132, +0.050]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `131.0s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.78% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.343/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.67/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 93.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.78% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.343/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.619 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 3.67/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 93.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 96.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 85.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 91.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 66.88% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 66.88% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 53.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.8% | 100.0% | 1.34 | 0.619 | 3.67 | 7.90 | 10.25 | 0.06 | 0.00 | 76.0% (1252/1648) | 99.04% (n=392) | 1.90 | 0.00 | 17.5 (61%/10%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.07 | 0.809 | 5.07 | 6.92 | 9.10 | 0.17 | 0.00 | 74.0% (387/523) | 98.63% (n=207) | 3.70 | 0.00 | 20.6 (98%/28%) |
| **M1_SelfPlay** | 100 | 99.0% | 100.0% | 1.51 | 0.596 | 4.63 | 8.08 | 9.57 | 0.02 | 0.00 | 90.8% (128/141) | 99.90% (n=62) | 3.36 | 0.00 | 20.1 (99%/12%) |
| **M3_V4** | 200 | 99.5% | 100.0% | 0.94 | 0.389 | 3.60 | 8.92 | N/A | 0.00 | N/A | 87.8% (165/188) | 99.47% (n=8) | 0.86 | 0.00 | 17.1 (80%/0%) |
| **M4_V5_Gauntlet** | 400 | 100.0% | 100.0% | 1.14 | 0.645 | 2.77 | 7.86 | 14.96 | 0.00 | 0.00 | 71.9% (572/796) | 99.29% (n=115) | 1.16 | 0.00 | 15.6 (24%/5%) |
| **M5_Forks** | 100 | 0.0% | 85.0% | 2.44 | 2.402 | 0.07 | 20.11 | 19.86 | 0.86 | 0.05 | 95.1% (78/82) | N/A | 8.99 | 0.05 | 26.7 (96%/76%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=47-0-53` | P0=47.00% vs P1=53.00% | `seat_skew=-6.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `93-0-7` | **93.00%** | [86.2, 96.6] | [88.0, 98.0] | 100.0% | 2.17 | 0.972 | 22.5 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `96-0-4` | **96.00%** | [90.2, 98.4] | [92.0, 99.0] | 100.0% | 1.97 | 0.646 | 18.6 | 95.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `85-0-15` | **85.00%** | [79.0, 91.0] | 94.0% / 76.0% | +18.0 | 99.0% | 0.94 | 100.0% | 17.3 |
| 3b Rusher | `c3_t128_fork25` | 100 | `91-0-9` | **91.00%** | [85.0, 96.0] | 92.0% / 90.0% | +2.0 | 100.0% | 0.95 | 100.0% | 16.9 |

- **3a True V4 Farmers Mean WR:** `85.00%` | **3b 0-Farm V4 Rushers Mean WR:** `91.00%` | **Mean |seat_skew|:** `10.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `84-0-16` | **84.00%** | [77.0, 90.0] | +4.0 | **84.0%** (100g) | N/A (0g) | 100.0% | 1.08 | 14.0 |
| `r17_s4_jugg_macro` | 100 | `86-0-14` | **86.00%** | [79.0, 92.0] | -4.0 | **86.0%** (100g) | N/A (0g) | 100.0% | 1.01 | 14.2 |
| `r17_s2_jugg_def` | 100 | `77-1-22` | **77.50%** | [69.5, 85.0] | +15.0 | **77.5%** (100g) | N/A (0g) | 100.0% | 1.02 | 13.8 |
| `r17_s3_tempo_jugg` | 100 | `20-0-80` | **20.00%** | [13.0, 28.0] | +0.0 | **20.0%** (100g) | N/A (0g) | 100.0% | 1.44 | 20.4 |

- **M4 Mean WR:** **66.88%** (Worst: `r17_s3_tempo_jugg` 20.00%) | **Max |seat_skew|:** `15.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **66.88%** `267-1-132` (400g, 100.0% of M4, Wilson 95% CI [62.1, 71.3])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** N/A `0-0-0` (0g, 0.0% of M4, Wilson 95% CI N/A)

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `53-0-47` | **53.00%** | [44.0, 62.0] | +14.0 | 8.99 | 0.05 | 0.000 | 26.7 | 68.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `14.00pp`
