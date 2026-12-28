# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u800` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s2\farm_s2_combat\ckpt_u800.pt`) | **Update:** `800` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0219` (rank **29/52**, range `[-0.081, +0.042]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `138.2s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.386/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 1.648/g | >= 3.0/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 91.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`6/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.386/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.277 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 1.648/g | >= 2.5/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 91.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 87.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 87.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 47.0% | >= 50.0% | **FAIL** |
| M4 V5 Gauntlet Mean WR% | 72.75% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 44.0% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock WR% | 59.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 100.0% | 100.0% | 0.39 | 0.277 | 1.65 | 10.78 | 15.00 | 0.15 | 0.00 | 79.9% (294/368) | 73.90% (n=1177) | 0.50 | 0.00 | 15.0 (46%/1%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 1.07 | 0.747 | 2.92 | 10.25 | 15.00 | 0.32 | 0.00 | 85.2% (196/230) | 79.41% (n=252) | 1.17 | 0.00 | 19.0 (92%/6%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 0.41 | 0.247 | 1.94 | 11.59 | N/A | 0.01 | N/A | 57.1% (36/63) | 73.21% (n=133) | 1.02 | 0.00 | 18.3 (94%/0%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.08 | 0.055 | 1.03 | 12.44 | N/A | 0.00 | N/A | 81.2% (13/16) | 67.70% (n=289) | 0.43 | 0.00 | 14.5 (43%/0%) |
| **M4_V5_Gauntlet** | 400 | 100.0% | 100.0% | 0.19 | 0.161 | 1.25 | 11.28 | N/A | 0.02 | N/A | 83.0% (49/59) | 74.89% (n=503) | 0.08 | 0.00 | 12.4 (12%/0%) |
| **M5_Forks** | 100 | 0.0% | 86.0% | 2.46 | 2.445 | 0.19 | 20.23 | 19.90 | 1.00 | 0.05 | 72.6% (45/62) | N/A | 13.36 | 0.00 | 28.9 (93%/74%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=47-3-50` | P0=48.50% vs P1=51.50% | `seat_skew=-3.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `91-0-9` | **91.00%** | [83.8, 95.2] | [85.0, 96.0] | 100.0% | 1.29 | 0.838 | 20.1 | 98.0% |
| `R13Punisher (mode=32)` | 100 | `87-0-13` | **87.00%** | [79.0, 92.2] | [80.0, 93.0] | 100.0% | 0.86 | 0.655 | 17.8 | 87.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `87-0-13` | **87.00%** | [79.0, 94.0] | 90.0% / 84.0% | +6.0 | 100.0% | 0.11 | 100.0% | 17.2 |
| 3b Rusher | `c3_t128_fork25` | 100 | `47-0-53` | **47.00%** | [37.0, 57.0] | 46.0% / 48.0% | -2.0 | 100.0% | 0.05 | 100.0% | 11.9 |

- **3a True V4 Farmers Mean WR:** `87.00%` | **3b 0-Farm V4 Rushers Mean WR:** `47.00%` | **Mean |seat_skew|:** `4.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `88-0-12` | **88.00%** | [82.0, 94.0] | +0.0 | **65.0%** (20g) | 93.8% (80g) | 100.0% | 0.20 | 11.6 |
| `r17_s4_jugg_macro` | 100 | `72-0-28` | **72.00%** | [63.0, 81.0] | +4.0 | **50.0%** (20g) | 77.5% (80g) | 100.0% | 0.20 | 13.7 |
| `r17_s2_jugg_def` | 100 | `50-0-50` | **50.00%** | [41.0, 59.0] | +8.0 | **30.8%** (26g) | 56.8% (74g) | 100.0% | 0.26 | 12.8 |
| `r17_s3_tempo_jugg` | 100 | `81-0-19` | **81.00%** | [72.0, 89.0] | -6.0 | **22.2%** (9g) | 86.8% (91g) | 100.0% | 0.09 | 11.8 |

- **M4 Mean WR:** **72.75%** (Worst: `r17_s2_jugg_def` 50.00%) | **Max |seat_skew|:** `8.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **44.00%** `33-0-42` (75g, 18.8% of M4, Wilson 95% CI [33.3, 55.2])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 79.38% `258-0-67` (325g, 81.2% of M4, Wilson 95% CI [74.7, 83.4])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `59-0-41` | **59.00%** | [49.0, 69.0] | +10.0 | 13.36 | 0.00 | 0.000 | 28.9 | 69.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `10.00pp`
