# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u1200` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s4\farm_s4_macro\ckpt_u1200.pt`) | **Update:** `1200` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0332` (rank **19/52**, range `[-0.137, +0.065]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `144.0s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.493/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.631/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.493/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.501 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.631/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 100.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 98.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 78.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 68.0% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 68.1% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 56.5% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 100.0% | 100.0% | 1.49 | 0.501 | 4.63 | 8.68 | 11.80 | 0.14 | 0.00 | 83.9% (1594/1899) | 98.34% (n=535) | 0.80 | 0.00 | 17.4 (60%/10%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.40 | 0.733 | 6.18 | 8.04 | 9.24 | 0.34 | 0.00 | 79.6% (340/427) | 99.38% (n=202) | 1.13 | 0.00 | 20.5 (95%/33%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 1.76 | 0.571 | 5.50 | 8.08 | 15.61 | 0.01 | 0.00 | 96.7% (261/270) | 94.51% (n=53) | 1.89 | 0.00 | 19.6 (100%/4%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.66 | 0.192 | 3.98 | 11.95 | 16.60 | 0.01 | N/A | 92.9% (222/239) | 99.36% (n=183) | 0.75 | 0.00 | 16.8 (70%/0%) |
| **M4_V5_Gauntlet** | 400 | 100.0% | 100.0% | 1.39 | 0.523 | 3.96 | 8.11 | 13.51 | 0.07 | 0.00 | 80.1% (771/963) | 96.36% (n=97) | 0.39 | 0.00 | 15.7 (28%/6%) |
| **M5_Forks** | 100 | 0.0% | 87.0% | 2.46 | 2.337 | 0.52 | 20.25 | 19.86 | 0.89 | 0.06 | 71.7% (38/53) | N/A | 5.02 | 0.02 | 26.4 (94%/73%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=45-1-54` | P0=45.50% vs P1=54.50% | `seat_skew=-9.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `99-0-1` | **99.00%** | [94.5, 99.8] | [97.0, 100.0] | 100.0% | 2.81 | 0.905 | 22.9 | 99.0% |
| `R13Punisher (mode=32)` | 100 | `100-0-0` | **100.00%** | [96.3, 100.0] | [100.0, 100.0] | 100.0% | 1.98 | 0.560 | 18.2 | 91.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `98-0-2` | **98.00%** | [95.0, 100.0] | 96.0% / 100.0% | -4.0 | 100.0% | 0.73 | 100.0% | 17.9 |
| 3b Rusher | `c3_t128_fork25` | 100 | `78-0-22` | **78.00%** | [70.0, 86.0] | 82.0% / 74.0% | +8.0 | 100.0% | 0.59 | 100.0% | 15.6 |

- **3a True V4 Farmers Mean WR:** `98.00%` | **3b 0-Farm V4 Rushers Mean WR:** `78.00%` | **Mean |seat_skew|:** `6.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `80-0-20` | **80.00%** | [72.0, 88.0] | +0.0 | **81.4%** (97g) | 33.3% (3g) | 100.0% | 1.26 | 14.7 |
| `r17_s4_jugg_macro` | 100 | `63-0-37` | **63.00%** | [53.0, 73.0] | +6.0 | **62.6%** (99g) | 100.0% (1g) | 100.0% | 1.31 | 14.3 |
| `r17_s2_jugg_def` | 100 | `55-0-45` | **55.00%** | [45.0, 65.0] | -2.0 | **54.5%** (99g) | 100.0% (1g) | 100.0% | 1.19 | 13.7 |
| `r17_s3_tempo_jugg` | 100 | `74-0-26` | **74.00%** | [65.0, 83.0] | -4.0 | **74.0%** (100g) | N/A (0g) | 100.0% | 1.81 | 19.9 |

- **M4 Mean WR:** **68.00%** (Worst: `r17_s2_jugg_def` 55.00%) | **Max |seat_skew|:** `6.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **68.10%** `269-0-126` (395g, 98.8% of M4, Wilson 95% CI [63.4, 72.5])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 60.00% `3-0-2` (5g, 1.2% of M4, Wilson 95% CI [23.1, 88.2])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `56-1-43` | **56.50%** | [46.0, 66.5] | -5.0 | 5.02 | 0.02 | 0.000 | 26.4 | 69.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `5.00pp`
