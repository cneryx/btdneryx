# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u400` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s3\farm_s3_combat\ckpt_u400.pt`) | **Update:** `400` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0266` (rank **20/52**, range `[-0.134, +0.057]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `139.2s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.44/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.051/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 86.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.44/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.614 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.051/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 86.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 90.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 89.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 67.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 68.0% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 68.0% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 50.5% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 100.0% | 100.0% | 1.44 | 0.614 | 4.05 | 6.95 | 9.13 | 0.20 | 0.00 | 85.7% (1178/1374) | 88.17% (n=783) | 2.06 | 0.00 | 17.8 (61%/14%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.11 | 0.838 | 5.19 | 5.34 | 8.37 | 0.40 | 0.00 | 81.8% (381/466) | 77.38% (n=264) | 4.13 | 0.00 | 21.3 (98%/38%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.31 | 0.893 | 5.22 | 5.32 | 8.49 | 0.29 | 0.00 | 89.4% (126/141) | 85.37% (n=116) | 6.86 | 0.00 | 22.5 (100%/47%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.88 | 0.301 | 4.00 | 9.23 | 14.80 | 0.01 | N/A | 90.3% (158/175) | 96.12% (n=193) | 0.82 | 0.00 | 17.0 (75%/0%) |
| **M4_V5_Gauntlet** | 400 | 100.0% | 100.0% | 1.17 | 0.589 | 3.22 | 7.23 | 11.51 | 0.00 | 0.00 | 86.7% (513/592) | 95.98% (n=210) | 0.44 | 0.00 | 15.3 (24%/1%) |
| **M5_Forks** | 100 | 0.0% | 86.0% | 2.45 | 2.348 | 0.09 | 20.19 | 19.86 | 0.85 | 0.06 | 86.8% (59/68) | N/A | 9.16 | 0.05 | 26.5 (98%/72%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=50-0-50` | P0=50.00% vs P1=50.00% | `seat_skew=+0.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `86-0-14` | **86.00%** | [77.9, 91.5] | [79.0, 92.0] | 100.0% | 2.22 | 0.934 | 23.7 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `90-0-10` | **90.00%** | [82.6, 94.5] | [84.0, 95.0] | 100.0% | 2.00 | 0.742 | 18.9 | 97.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `89-0-11` | **89.00%** | [82.0, 95.0] | 88.0% / 90.0% | -2.0 | 100.0% | 0.94 | 100.0% | 17.9 |
| 3b Rusher | `c3_t128_fork25` | 100 | `67-0-33` | **67.00%** | [58.0, 75.0] | 64.0% / 70.0% | -6.0 | 100.0% | 0.81 | 100.0% | 16.1 |

- **3a True V4 Farmers Mean WR:** `89.00%` | **3b 0-Farm V4 Rushers Mean WR:** `67.00%` | **Mean |seat_skew|:** `4.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `86-0-14` | **86.00%** | [80.0, 92.0] | +8.0 | **86.0%** (100g) | N/A (0g) | 100.0% | 1.22 | 14.2 |
| `r17_s4_jugg_macro` | 100 | `90-0-10` | **90.00%** | [84.0, 95.0] | +4.0 | **90.0%** (100g) | N/A (0g) | 100.0% | 1.11 | 14.0 |
| `r17_s2_jugg_def` | 100 | `81-0-19` | **81.00%** | [74.0, 88.0] | +2.0 | **81.0%** (100g) | N/A (0g) | 100.0% | 1.14 | 13.8 |
| `r17_s3_tempo_jugg` | 100 | `15-0-85` | **15.00%** | [8.0, 24.0] | -10.0 | **15.0%** (100g) | N/A (0g) | 100.0% | 1.21 | 19.0 |

- **M4 Mean WR:** **68.00%** (Worst: `r17_s3_tempo_jugg` 15.00%) | **Max |seat_skew|:** `10.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **68.00%** `272-0-128` (400g, 100.0% of M4, Wilson 95% CI [63.3, 72.4])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** N/A `0-0-0` (0g, 0.0% of M4, Wilson 95% CI N/A)

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `50-1-49` | **50.50%** | [41.0, 60.0] | -13.0 | 9.16 | 0.05 | 0.000 | 26.5 | 64.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `13.00pp`
