# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u700` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s2\farm_s1_macro\ckpt_u700.pt`) | **Update:** `700` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0400` (rank **30/52**, range `[-0.085, +0.031]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `130.2s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.67% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.652/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.149/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`6/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.67% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.652/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.166 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 3.149/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 91.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 70.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 46.0% | >= 50.0% | **FAIL** |
| M4 V5 Gauntlet Mean WR% | 75.25% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 32.14% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock WR% | 47.5% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.7% | 100.0% | 0.65 | 0.166 | 3.15 | 12.78 | 14.01 | 0.06 | 0.00 | 70.1% (753/1074) | 84.70% (n=1125) | 0.47 | 0.00 | 15.2 (47%/2%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.04 | 0.487 | 6.97 | 11.25 | 13.54 | 0.11 | 0.00 | 67.3% (422/627) | 85.00% (n=257) | 1.09 | 0.00 | 19.4 (98%/10%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 1.08 | 0.249 | 5.15 | 14.57 | 16.72 | 0.02 | N/A | 73.0% (157/215) | 90.50% (n=121) | 1.00 | 0.00 | 18.8 (99%/0%) |
| **M3_V4** | 200 | 99.5% | 100.0% | 0.21 | 0.076 | 1.73 | 15.88 | 17.00 | 0.00 | N/A | 73.0% (92/126) | 85.95% (n=243) | 0.43 | 0.00 | 15.3 (51%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.5% | 100.0% | 0.07 | 0.029 | 1.45 | 13.39 | 17.00 | 0.00 | N/A | 77.4% (82/106) | 82.55% (n=504) | 0.04 | 0.00 | 12.2 (6%/0%) |
| **M5_Forks** | 100 | 0.0% | 89.0% | 2.46 | 1.505 | 2.08 | 20.04 | 19.86 | 0.90 | 0.05 | 43.6% (34/78) | N/A | 3.47 | 0.00 | 24.4 (93%/74%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=53-0-47` | P0=53.00% vs P1=47.00% | `seat_skew=+6.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `98-0-2` | **98.00%** | [93.0, 99.5] | [95.0, 100.0] | 100.0% | 2.55 | 0.636 | 20.4 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `91-0-9` | **91.00%** | [83.8, 95.2] | [85.0, 96.0] | 100.0% | 1.52 | 0.338 | 18.4 | 95.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `70-0-30` | **70.00%** | [61.0, 79.0] | 68.0% / 72.0% | -4.0 | 99.0% | 0.35 | 100.0% | 17.2 |
| 3b Rusher | `c3_t128_fork25` | 100 | `46-0-54` | **46.00%** | [36.0, 57.0] | 42.0% / 50.0% | -8.0 | 100.0% | 0.08 | 100.0% | 13.5 |

- **3a True V4 Farmers Mean WR:** `70.00%` | **3b 0-Farm V4 Rushers Mean WR:** `46.00%` | **Mean |seat_skew|:** `6.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `87-0-13` | **87.00%** | [81.0, 93.0] | -6.0 | **45.5%** (11g) | 92.1% (89g) | 99.0% | 0.11 | 11.8 |
| `r17_s4_jugg_macro` | 100 | `58-0-42` | **58.00%** | [48.0, 68.0] | +0.0 | **33.3%** (12g) | 61.4% (88g) | 100.0% | 0.12 | 13.2 |
| `r17_s2_jugg_def` | 100 | `76-0-24` | **76.00%** | [66.0, 85.0] | -8.0 | **0.0%** (3g) | 78.3% (97g) | 100.0% | 0.03 | 12.1 |
| `r17_s3_tempo_jugg` | 100 | `80-0-20` | **80.00%** | [72.0, 87.0] | +12.0 | **0.0%** (2g) | 81.6% (98g) | 99.0% | 0.03 | 11.6 |

- **M4 Mean WR:** **75.25%** (Worst: `r17_s4_jugg_macro` 58.00%) | **Max |seat_skew|:** `12.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **32.14%** `9-0-19` (28g, 7.0% of M4, Wilson 95% CI [17.9, 50.7])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 78.49% `292-0-80` (372g, 93.0% of M4, Wilson 95% CI [74.0, 82.4])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `47-1-52` | **47.50%** | [39.5, 55.0] | -17.0 | 3.47 | 0.00 | 0.000 | 24.4 | 51.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `17.00pp`
