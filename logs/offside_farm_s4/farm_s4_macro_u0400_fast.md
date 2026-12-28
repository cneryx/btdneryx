# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u400` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s4\farm_s4_macro\ckpt_u400.pt`) | **Update:** `400` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0240` (rank **18/52**, range `[-0.132, +0.066]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `143.2s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.587/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.732/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 100.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.587/g | >= 1.5/g | **PASS** |
| M1 ConvRatio (anti-dummy) | 0.534 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.732/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 100.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 96.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 84.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 78.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 57.5% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 57.39% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 47.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 100.0% | 100.0% | 1.59 | 0.534 | 4.73 | 7.76 | 10.73 | 0.09 | 0.00 | 78.5% (1360/1733) | 96.76% (n=749) | 0.70 | 0.00 | 17.2 (59%/6%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.48 | 0.723 | 6.38 | 7.17 | 9.07 | 0.22 | 0.00 | 65.0% (284/437) | 95.90% (n=212) | 0.89 | 0.00 | 20.3 (100%/22%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.32 | 0.655 | 6.73 | 7.42 | 9.38 | 0.04 | 0.00 | 95.9% (236/246) | 94.90% (n=105) | 1.70 | 0.00 | 19.8 (100%/3%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.78 | 0.249 | 3.98 | 9.45 | 16.43 | 0.00 | N/A | 83.8% (161/192) | 96.75% (n=200) | 0.62 | 0.00 | 16.5 (57%/0%) |
| **M4_V5_Gauntlet** | 400 | 100.0% | 100.0% | 1.36 | 0.553 | 3.79 | 7.51 | 13.85 | 0.01 | 0.00 | 79.1% (679/858) | 98.41% (n=232) | 0.40 | 0.00 | 15.5 (28%/3%) |
| **M5_Forks** | 100 | 0.0% | 92.0% | 2.46 | 2.117 | 0.62 | 20.33 | 19.86 | 0.95 | 0.05 | 64.5% (40/62) | N/A | 4.66 | 0.03 | 26.3 (93%/74%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=56-0-44` | P0=56.00% vs P1=44.00% | `seat_skew=+12.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `100-0-0` | **100.00%** | [96.3, 100.0] | [100.0, 100.0] | 100.0% | 2.99 | 0.940 | 21.7 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `96-0-4` | **96.00%** | [90.2, 98.4] | [92.0, 99.0] | 100.0% | 1.98 | 0.506 | 18.8 | 99.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `84-0-16` | **84.00%** | [77.0, 90.0] | 82.0% / 86.0% | -4.0 | 100.0% | 0.97 | 100.0% | 18.3 |
| 3b Rusher | `c3_t128_fork25` | 100 | `78-0-22` | **78.00%** | [69.0, 86.0] | 74.0% / 82.0% | -8.0 | 100.0% | 0.59 | 100.0% | 14.7 |

- **3a True V4 Farmers Mean WR:** `84.00%` | **3b 0-Farm V4 Rushers Mean WR:** `78.00%` | **Mean |seat_skew|:** `6.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `62-0-38` | **62.00%** | [53.0, 71.0] | +8.0 | **62.0%** (100g) | N/A (0g) | 100.0% | 1.32 | 14.1 |
| `r17_s4_jugg_macro` | 100 | `58-0-42` | **58.00%** | [50.0, 66.0] | +8.0 | **57.6%** (99g) | 100.0% (1g) | 100.0% | 1.15 | 14.8 |
| `r17_s2_jugg_def` | 100 | `58-0-42` | **58.00%** | [49.0, 67.0] | +16.0 | **58.0%** (100g) | N/A (0g) | 100.0% | 1.10 | 13.7 |
| `r17_s3_tempo_jugg` | 100 | `52-0-48` | **52.00%** | [41.0, 63.0] | +4.0 | **52.0%** (100g) | N/A (0g) | 100.0% | 1.86 | 19.3 |

- **M4 Mean WR:** **57.50%** (Worst: `r17_s3_tempo_jugg` 52.00%) | **Max |seat_skew|:** `16.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **57.39%** `229-0-170` (399g, 99.8% of M4, Wilson 95% CI [52.5, 62.1])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 100.00% `1-0-0` (1g, 0.2% of M4, Wilson 95% CI [20.6, 100.0])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `47-0-53` | **47.00%** | [36.0, 58.0] | +6.0 | 4.66 | 0.03 | 0.000 | 26.3 | 69.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `6.00pp`
