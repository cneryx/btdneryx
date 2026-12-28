# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u400` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s4\farm_s4_tempo\ckpt_u400.pt`) | **Update:** `400` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0277` (rank **19/52**, range `[-0.136, +0.052]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `129.1s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.382/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.944/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 92.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.382/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.627 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 3.944/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 92.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 94.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 82.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 78.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 50.25% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 50.13% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 63.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 100.0% | 100.0% | 1.38 | 0.627 | 3.94 | 7.69 | 11.50 | 0.02 | 0.00 | 93.0% (1349/1451) | 98.96% (n=550) | 1.58 | 0.00 | 17.6 (71%/8%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.06 | 0.768 | 5.19 | 7.21 | 9.26 | 0.04 | 0.00 | 90.0% (416/462) | 99.63% (n=200) | 3.31 | 0.00 | 20.4 (94%/34%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 1.64 | 0.505 | 5.66 | 6.74 | 10.22 | 0.02 | 0.00 | 97.1% (203/209) | 98.50% (n=102) | 2.63 | 0.00 | 19.4 (100%/2%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.81 | 0.349 | 3.33 | 8.82 | 16.50 | 0.00 | N/A | 96.3% (182/189) | 98.73% (n=188) | 0.73 | 0.00 | 16.5 (72%/0%) |
| **M4_V5_Gauntlet** | 400 | 100.0% | 100.0% | 1.27 | 0.725 | 3.20 | 7.73 | 15.67 | 0.01 | 0.00 | 92.7% (548/591) | 98.22% (n=60) | 0.87 | 0.00 | 16.4 (51%/1%) |
| **M5_Forks** | 100 | 0.0% | 88.0% | 2.44 | 2.408 | 0.27 | 20.11 | 19.86 | 0.89 | 0.05 | 75.0% (60/80) | N/A | 10.03 | 0.05 | 27.9 (98%/76%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=46-0-54` | P0=46.00% vs P1=54.00% | `seat_skew=-8.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `92-0-8` | **92.00%** | [85.0, 95.9] | [86.0, 97.0] | 100.0% | 2.17 | 0.903 | 23.1 | 96.0% |
| `R13Punisher (mode=32)` | 100 | `94-0-6` | **94.00%** | [87.5, 97.2] | [89.0, 98.0] | 100.0% | 1.95 | 0.632 | 17.7 | 91.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `82-0-18` | **82.00%** | [75.0, 89.0] | 90.0% / 74.0% | +16.0 | 100.0% | 0.83 | 100.0% | 16.6 |
| 3b Rusher | `c3_t128_fork25` | 100 | `78-0-22` | **78.00%** | [70.0, 85.0] | 82.0% / 74.0% | +8.0 | 100.0% | 0.78 | 100.0% | 16.4 |

- **3a True V4 Farmers Mean WR:** `82.00%` | **3b 0-Farm V4 Rushers Mean WR:** `78.00%` | **Mean |seat_skew|:** `12.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `50-0-50` | **50.00%** | [40.0, 60.0] | -4.0 | **49.5%** (97g) | 66.7% (3g) | 100.0% | 1.12 | 14.9 |
| `r17_s4_jugg_macro` | 100 | `90-0-10` | **90.00%** | [84.0, 95.0] | +0.0 | **90.9%** (99g) | 0.0% (1g) | 100.0% | 1.27 | 17.8 |
| `r17_s2_jugg_def` | 100 | `38-0-62` | **38.00%** | [28.0, 48.0] | +12.0 | **38.0%** (100g) | N/A (0g) | 100.0% | 1.07 | 14.1 |
| `r17_s3_tempo_jugg` | 100 | `23-0-77` | **23.00%** | [16.0, 31.0] | +18.0 | **22.2%** (99g) | 100.0% (1g) | 100.0% | 1.61 | 19.0 |

- **M4 Mean WR:** **50.25%** (Worst: `r17_s3_tempo_jugg` 23.00%) | **Max |seat_skew|:** `18.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **50.13%** `198-0-197` (395g, 98.8% of M4, Wilson 95% CI [45.2, 55.0])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 60.00% `3-0-2` (5g, 1.2% of M4, Wilson 95% CI [23.1, 88.2])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `63-0-37` | **63.00%** | [54.0, 72.0] | +2.0 | 10.03 | 0.05 | 0.000 | 27.9 | 67.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `2.00pp`
