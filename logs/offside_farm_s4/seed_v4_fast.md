# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `v5_farm_seed_v4` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s4\v5_farm_seed_v4.pt`) | **Update:** `350` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0117` (rank **17/52**, range `[-0.132, +0.067]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `136.4s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.89% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.537/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 5.476/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 2.0% | >= 35.0% | **FAIL** |

### Fast Training-Loop Stop-Gate: **FAIL** (`3/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.89% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.537/g | >= 1.5/g | **PASS** |
| M1 ConvRatio (anti-dummy) | 0.481 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 5.476/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 2.0% | >= 60.0% | **FAIL** |
| M2 R13Punisher (mode=32) WR% | 35.0% | >= 65.0% | **FAIL** |
| M3 vs v4_macro_v1 WR% | 0.0% | >= 55.0% | **FAIL** |
| M3 vs c3_t128_fork25 WR% | 12.0% | >= 50.0% | **FAIL** |
| M4 V5 Gauntlet Mean WR% | 10.0% | >= 45.0% | **FAIL** |
| M4 WR% \| Farmed (2-0+ >= 1) | 9.69% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock WR% | 23.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.9% | 99.9% | 1.54 | 0.481 | 5.48 | 7.11 | 9.58 | 0.56 | 0.00 | 68.1% (745/1094) | 68.15% (n=1367) | 1.20 | 0.00 | 17.4 (40%/24%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.21 | 0.541 | 8.53 | 6.04 | 8.73 | 0.60 | 0.00 | 70.2% (295/420) | 44.88% (n=486) | 3.23 | 0.01 | 24.1 (92%/64%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.41 | 0.640 | 8.64 | 6.26 | 9.25 | 0.90 | 0.00 | 82.5% (33/40) | 48.19% (n=218) | 3.53 | 0.00 | 26.8 (100%/85%) |
| **M3_V4** | 200 | 99.5% | 99.5% | 0.56 | 0.180 | 3.55 | 10.18 | 14.50 | 0.00 | N/A | 82.5% (99/120) | 92.42% (n=231) | 0.29 | 0.00 | 14.3 (32%/0%) |
| **M4_V5_Gauntlet** | 400 | 100.0% | 100.0% | 1.47 | 0.561 | 4.12 | 7.09 | 10.31 | 0.00 | 0.00 | 61.9% (318/514) | 91.42% (n=432) | 0.06 | 0.00 | 13.3 (4%/0%) |
| **M5_Forks** | 100 | 0.0% | 92.0% | 2.69 | 2.295 | 2.09 | 20.73 | 20.46 | 1.29 | 0.05 | 77.5% (31/40) | N/A | 3.81 | 0.03 | 26.5 (92%/79%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=57-0-43` | P0=57.00% vs P1=43.00% | `seat_skew=+14.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `2-0-98` | **2.00%** | [0.6, 7.0] | [0.0, 5.0] | 100.0% | 2.44 | 0.605 | 28.0 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `35-0-65` | **35.00%** | [26.4, 44.8] | [26.0, 44.0] | 100.0% | 1.99 | 0.476 | 20.2 | 83.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `0-0-100` | **0.00%** | [0.0, 0.0] | 0.0% / 0.0% | +0.0 | 100.0% | 0.75 | 100.0% | 14.9 |
| 3b Rusher | `c3_t128_fork25` | 100 | `12-0-88` | **12.00%** | [6.0, 19.0] | 10.0% / 14.0% | -4.0 | 99.0% | 0.36 | 100.0% | 13.8 |

- **3a True V4 Farmers Mean WR:** `0.00%` | **3b 0-Farm V4 Rushers Mean WR:** `12.00%` | **Mean |seat_skew|:** `2.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `19-0-81` | **19.00%** | [11.0, 27.0] | -10.0 | **18.6%** (97g) | 33.3% (3g) | 100.0% | 1.52 | 13.2 |
| `r17_s4_jugg_macro` | 100 | `7-0-93` | **7.00%** | [3.0, 12.0] | -2.0 | **7.1%** (98g) | 0.0% (2g) | 100.0% | 1.52 | 13.0 |
| `r17_s2_jugg_def` | 100 | `12-0-88` | **12.00%** | [6.0, 19.0] | -12.0 | **10.6%** (94g) | 33.3% (6g) | 100.0% | 1.47 | 13.0 |
| `r17_s3_tempo_jugg` | 100 | `2-0-98` | **2.00%** | [0.0, 5.0] | +0.0 | **2.1%** (93g) | 0.0% (7g) | 100.0% | 1.37 | 14.0 |

- **M4 Mean WR:** **10.00%** (Worst: `r17_s3_tempo_jugg` 2.00%) | **Max |seat_skew|:** `12.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **9.69%** `37-0-345` (382g, 95.5% of M4, Wilson 95% CI [7.1, 13.1])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 16.67% `3-0-15` (18g, 4.5% of M4, Wilson 95% CI [5.8, 39.2])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `23-0-77` | **23.00%** | [14.0, 32.0] | -2.0 | 3.81 | 0.03 | 0.000 | 26.5 | 76.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `2.00pp`
