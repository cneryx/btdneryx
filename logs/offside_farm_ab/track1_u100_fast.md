# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u100` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm\track1_ppo\ckpt_u100.pt`) | **Update:** `100` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0188` (rank **27/52**, range `[-0.065, +0.030]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `112.0s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`1/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 54.56% | >= 85.0% | **FAIL** |
| M1 Max 2-0+ Plantations/g | 0.466/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 2.062/g | >= 3.0/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 44.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`0/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 54.56% | >= 60.0% | **FAIL** |
| M1 Max 2-0+ Plantations/g | 0.466/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.278 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 2.062/g | >= 2.5/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 44.0% | >= 60.0% | **FAIL** |
| M2 R13Punisher (mode=32) WR% | 16.0% | >= 65.0% | **FAIL** |
| M3 vs v4_macro_v1 WR% | 1.0% | >= 55.0% | **FAIL** |
| M3 vs c3_t128_fork25 WR% | 2.0% | >= 50.0% | **FAIL** |
| M4 V5 Gauntlet Mean WR% | 34.75% | >= 45.0% | **FAIL** |
| M4 WR% \| Farmed (2-0+ >= 1) | 22.52% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock WR% | 18.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 54.6% | 97.6% | 0.47 | 0.278 | 2.06 | 9.98 | 15.54 | 0.01 | 0.00 | 61.6% (287/466) | 79.14% (n=315) | 0.02 | 0.00 | 13.7 (18%/1%) |
| **M2_Bots** | 200 | 73.5% | 97.5% | 0.94 | 0.445 | 3.21 | 10.86 | 15.48 | 0.01 | 0.00 | 75.1% (172/229) | 75.42% (n=119) | 0.10 | 0.00 | 16.9 (54%/6%) |
| **M1_SelfPlay** | 100 | 48.0% | 94.0% | 0.21 | 0.155 | 1.53 | 8.76 | N/A | 0.00 | N/A | 100.0% (1/1) | 83.72% (n=30) | 0.00 | 0.00 | 11.8 (4%/0%) |
| **M3_V4** | 200 | 46.0% | 97.5% | 0.28 | 0.199 | 1.54 | 9.18 | N/A | 0.00 | N/A | 0.0% (0/1) | 74.09% (n=47) | 0.00 | 0.00 | 11.5 (2%/0%) |
| **M4_V5_Gauntlet** | 400 | 51.0% | 98.5% | 0.39 | 0.264 | 1.89 | 9.55 | 16.00 | 0.00 | N/A | 48.5% (114/235) | 83.70% (n=119) | 0.00 | 0.00 | 13.7 (10%/0%) |
| **M5_Forks** | 100 | 0.0% | 90.0% | 2.51 | 2.216 | 0.64 | 20.37 | 19.86 | 1.02 | 0.07 | 77.6% (45/58) | N/A | 3.69 | 0.06 | 23.5 (89%/62%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=49-0-51` | P0=49.00% vs P1=51.00% | `seat_skew=-2.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `44-0-56` | **44.00%** | [34.7, 53.8] | [35.0, 54.0] | 70.0% | 1.20 | 0.502 | 19.6 | 90.0% |
| `R13Punisher (mode=32)` | 100 | `16-0-84` | **16.00%** | [10.1, 24.4] | [9.0, 23.0] | 77.0% | 0.68 | 0.388 | 14.2 | 17.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `1-0-99` | **1.00%** | [0.0, 3.0] | 2.0% / 0.0% | +2.0 | 55.0% | 0.31 | 100.0% | 11.6 |
| 3b Rusher | `c3_t128_fork25` | 100 | `2-0-98` | **2.00%** | [0.0, 5.0] | 2.0% / 2.0% | +0.0 | 37.0% | 0.24 | 100.0% | 11.4 |

- **3a True V4 Farmers Mean WR:** `1.00%` | **3b 0-Farm V4 Rushers Mean WR:** `2.00%` | **Mean |seat_skew|:** `1.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `52-0-48` | **52.00%** | [42.0, 62.0] | -12.0 | **38.5%** (39g) | 60.7% (61g) | 58.0% | 0.40 | 13.0 |
| `r17_s4_jugg_macro` | 100 | `16-0-84` | **16.00%** | [10.0, 23.0] | +8.0 | **21.6%** (37g) | 12.7% (63g) | 46.0% | 0.37 | 14.8 |
| `r17_s2_jugg_def` | 100 | `32-0-68` | **32.00%** | [23.0, 41.0] | -8.0 | **18.9%** (37g) | 39.7% (63g) | 53.0% | 0.37 | 12.9 |
| `r17_s3_tempo_jugg` | 100 | `39-0-61` | **39.00%** | [28.0, 50.0] | -2.0 | **10.5%** (38g) | 56.5% (62g) | 47.0% | 0.41 | 14.0 |

- **M4 Mean WR:** **34.75%** (Worst: `r17_s4_jugg_macro` 16.00%) | **Max |seat_skew|:** `12.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **22.52%** `34-0-117` (151g, 37.8% of M4, Wilson 95% CI [16.6, 29.8])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 42.17% `105-0-144` (249g, 62.2% of M4, Wilson 95% CI [36.2, 48.4])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `18-0-82` | **18.00%** | [10.0, 27.0] | +8.0 | 3.69 | 0.06 | 0.000 | 23.5 | 49.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `8.00pp`
