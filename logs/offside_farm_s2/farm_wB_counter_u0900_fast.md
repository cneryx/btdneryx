# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u900` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s2\farm_wB_counter\ckpt_u900.pt`) | **Update:** `900` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0549` (rank **36/52**, range `[-0.090, +0.045]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `128.9s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`1/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 66.11% | >= 85.0% | **FAIL** |
| M1 Max 2-0+ Plantations/g | 0.388/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 1.883/g | >= 3.0/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 99.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`7/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 66.11% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.388/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.122 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 1.883/g | >= 2.5/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 99.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 97.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 89.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 64.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 63.75% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 50.0% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 48.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 66.1% | 98.8% | 0.39 | 0.122 | 1.88 | 14.70 | 15.73 | 0.00 | 0.00 | 74.1% (809/1092) | 73.75% (n=720) | 0.36 | 0.00 | 15.6 (48%/0%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 1.05 | 0.311 | 4.12 | 13.70 | 15.45 | 0.01 | 0.00 | 76.9% (340/442) | 85.44% (n=242) | 0.41 | 0.00 | 18.4 (88%/2%) |
| **M1_SelfPlay** | 100 | 98.0% | 100.0% | 0.72 | 0.178 | 3.66 | 16.02 | 16.85 | 0.00 | N/A | 72.1% (186/258) | 68.88% (n=149) | 1.00 | 0.00 | 19.0 (100%/0%) |
| **M3_V4** | 200 | 80.5% | 97.0% | 0.20 | 0.077 | 1.07 | 16.71 | 17.00 | 0.00 | N/A | 84.2% (123/146) | 67.38% (n=247) | 0.50 | 0.00 | 15.5 (50%/0%) |
| **M4_V5_Gauntlet** | 400 | 34.0% | 98.8% | 0.07 | 0.036 | 0.73 | 14.23 | 17.00 | 0.00 | N/A | 65.0% (160/246) | 67.31% (n=82) | 0.10 | 0.00 | 13.4 (14%/0%) |
| **M5_Forks** | 100 | 0.0% | 85.0% | 2.44 | 1.489 | 1.02 | 20.11 | 19.86 | 0.91 | 0.05 | 63.6% (70/110) | N/A | 3.29 | 0.00 | 25.7 (93%/76%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=63-0-37` | P0=63.00% vs P1=37.00% | `seat_skew=+26.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `99-0-1` | **99.00%** | [94.5, 99.8] | [97.0, 100.0] | 100.0% | 1.37 | 0.400 | 19.3 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `97-0-3` | **97.00%** | [91.5, 99.0] | [93.0, 100.0] | 100.0% | 0.74 | 0.222 | 17.5 | 76.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `89-0-11` | **89.00%** | [83.0, 94.0] | 90.0% / 88.0% | +2.0 | 99.0% | 0.33 | 100.0% | 17.5 |
| 3b Rusher | `c3_t128_fork25` | 100 | `64-0-36` | **64.00%** | [55.0, 73.0] | 56.0% / 72.0% | -16.0 | 62.0% | 0.06 | 100.0% | 13.5 |

- **3a True V4 Farmers Mean WR:** `89.00%` | **3b 0-Farm V4 Rushers Mean WR:** `64.00%` | **Mean |seat_skew|:** `9.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `78-0-22` | **78.00%** | [69.0, 86.0] | -4.0 | **50.0%** (4g) | 79.2% (96g) | 57.0% | 0.04 | 12.1 |
| `r17_s4_jugg_macro` | 100 | `54-0-46` | **54.00%** | [44.0, 64.0] | -20.0 | **45.5%** (11g) | 55.1% (89g) | 24.0% | 0.12 | 14.5 |
| `r17_s2_jugg_def` | 100 | `70-0-30` | **70.00%** | [61.0, 78.0] | -8.0 | **100.0%** (1g) | 69.7% (99g) | 44.0% | 0.01 | 12.5 |
| `r17_s3_tempo_jugg` | 100 | `53-0-47` | **53.00%** | [43.0, 63.0] | +2.0 | **50.0%** (10g) | 53.3% (90g) | 11.0% | 0.10 | 14.5 |

- **M4 Mean WR:** **63.75%** (Worst: `r17_s3_tempo_jugg` 53.00%) | **Max |seat_skew|:** `20.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **50.00%** `13-0-13` (26g, 6.5% of M4, Wilson 95% CI [32.1, 67.9])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 64.71% `242-0-132` (374g, 93.5% of M4, Wilson 95% CI [59.7, 69.4])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `48-0-52` | **48.00%** | [38.0, 58.0] | +4.0 | 3.29 | 0.00 | 0.000 | 25.7 | 68.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `4.00pp`
