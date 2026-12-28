# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `v5_farm_seed_v3` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s3\v5_farm_seed_v3.pt`) | **Update:** `300` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0150` (rank **17/52**, range `[-0.136, +0.047]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `131.5s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.67% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.448/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 5.139/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 5.0% | >= 35.0% | **FAIL** |

### Fast Training-Loop Stop-Gate: **FAIL** (`2/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.67% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.448/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.473 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 5.139/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 5.0% | >= 60.0% | **FAIL** |
| M2 R13Punisher (mode=32) WR% | 24.5% | >= 65.0% | **FAIL** |
| M3 vs v4_macro_v1 WR% | 0.0% | >= 55.0% | **FAIL** |
| M3 vs c3_t128_fork25 WR% | 2.0% | >= 50.0% | **FAIL** |
| M4 V5 Gauntlet Mean WR% | 10.25% | >= 45.0% | **FAIL** |
| M4 WR% \| Farmed (2-0+ >= 1) | 10.26% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock WR% | 13.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.7% | 100.0% | 1.45 | 0.473 | 5.14 | 6.67 | 9.26 | 0.74 | 0.01 | 71.1% (692/973) | 69.96% (n=1300) | 1.05 | 0.01 | 17.0 (36%/23%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.36 | 0.547 | 9.02 | 5.57 | 8.46 | 0.65 | 0.00 | 74.0% (285/385) | 42.37% (n=484) | 3.04 | 0.02 | 23.9 (94%/58%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.70 | 0.725 | 9.01 | 5.44 | 8.56 | 1.13 | 0.01 | 63.6% (14/22) | 61.20% (n=170) | 3.25 | 0.07 | 27.9 (100%/91%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.21 | 0.089 | 2.38 | 9.55 | N/A | 0.00 | N/A | 83.3% (20/24) | 92.51% (n=228) | 0.05 | 0.00 | 11.8 (8%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.2% | 100.0% | 1.30 | 0.565 | 3.61 | 7.25 | 10.93 | 0.16 | 0.00 | 68.8% (373/542) | 93.19% (n=418) | 0.01 | 0.00 | 13.5 (5%/0%) |
| **M5_Forks** | 100 | 0.0% | 95.0% | 2.77 | 2.298 | 2.51 | 20.71 | 20.69 | 1.46 | 0.07 | 78.8% (26/33) | N/A | 3.40 | 0.03 | 26.3 (95%/76%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=50-0-50` | P0=50.00% vs P1=50.00% | `seat_skew=+0.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `5-0-95` | **5.00%** | [2.1, 11.2] | [1.0, 10.0] | 100.0% | 2.70 | 0.608 | 28.0 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `24-1-75` | **24.50%** | [17.1, 33.8] | [16.5, 33.0] | 100.0% | 2.02 | 0.486 | 19.8 | 88.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `0-0-100` | **0.00%** | [0.0, 0.0] | 0.0% / 0.0% | +0.0 | 100.0% | 0.20 | 100.0% | 11.7 |
| 3b Rusher | `c3_t128_fork25` | 100 | `2-0-98` | **2.00%** | [0.0, 5.0] | 2.0% / 2.0% | +0.0 | 100.0% | 0.22 | 100.0% | 12.0 |

- **3a True V4 Farmers Mean WR:** `0.00%` | **3b 0-Farm V4 Rushers Mean WR:** `2.00%` | **Mean |seat_skew|:** `0.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `25-0-75` | **25.00%** | [17.0, 34.0] | -2.0 | **25.5%** (94g) | 16.7% (6g) | 99.0% | 1.47 | 13.4 |
| `r17_s4_jugg_macro` | 100 | `4-0-96` | **4.00%** | [1.0, 8.0] | -4.0 | **4.2%** (96g) | 0.0% (4g) | 98.0% | 1.20 | 13.0 |
| `r17_s2_jugg_def` | 100 | `10-0-90` | **10.00%** | [5.0, 16.0] | +0.0 | **9.6%** (94g) | 16.7% (6g) | 100.0% | 1.26 | 13.1 |
| `r17_s3_tempo_jugg` | 100 | `2-0-98` | **2.00%** | [0.0, 5.0] | +0.0 | **2.1%** (96g) | 0.0% (4g) | 100.0% | 1.26 | 14.4 |

- **M4 Mean WR:** **10.25%** (Worst: `r17_s3_tempo_jugg` 2.00%) | **Max |seat_skew|:** `4.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **10.26%** `39-0-341` (380g, 95.0% of M4, Wilson 95% CI [7.6, 13.7])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 10.00% `2-0-18` (20g, 5.0% of M4, Wilson 95% CI [2.8, 30.1])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `13-0-87` | **13.00%** | [7.0, 19.0] | +10.0 | 3.40 | 0.03 | 0.010 | 26.3 | 74.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `10.00pp`
