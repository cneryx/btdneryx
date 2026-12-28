# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u800` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s3\farm_s3_macro_foundation\ckpt_u800.pt`) | **Update:** `800` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0286` (rank **19/52**, range `[-0.141, +0.051]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `143.3s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.78% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.476/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.073/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.78% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.476/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.593 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.073/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 95.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 83.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 65.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 71.0% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 71.11% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 62.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.8% | 100.0% | 1.48 | 0.593 | 4.07 | 6.95 | 9.23 | 0.03 | 0.00 | 67.6% (934/1381) | 88.11% (n=868) | 2.04 | 0.00 | 18.2 (60%/19%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.24 | 0.811 | 5.54 | 5.17 | 8.27 | 0.06 | 0.00 | 59.2% (215/363) | 75.74% (n=265) | 3.17 | 0.00 | 22.2 (100%/42%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.24 | 0.891 | 4.81 | 5.29 | 8.61 | 0.03 | 0.00 | 93.5% (201/215) | 87.63% (n=116) | 9.13 | 0.00 | 25.1 (100%/77%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.78 | 0.298 | 3.60 | 9.67 | 11.90 | 0.00 | N/A | 90.8% (119/131) | 92.98% (n=221) | 0.71 | 0.00 | 16.5 (71%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.5% | 100.0% | 1.25 | 0.558 | 3.40 | 7.27 | 11.49 | 0.00 | 0.00 | 59.4% (399/672) | 96.62% (n=266) | 0.36 | 0.00 | 15.4 (25%/3%) |
| **M5_Forks** | 100 | 0.0% | 84.0% | 2.46 | 2.460 | 0.11 | 20.06 | 19.90 | 0.85 | 0.05 | 84.1% (58/69) | N/A | 7.26 | 0.05 | 27.0 (98%/77%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=45-0-55` | P0=45.00% vs P1=55.00% | `seat_skew=-10.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `98-0-2` | **98.00%** | [93.0, 99.5] | [95.0, 100.0] | 100.0% | 2.43 | 0.969 | 25.4 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `95-0-5` | **95.00%** | [88.8, 97.8] | [90.0, 99.0] | 100.0% | 2.05 | 0.653 | 18.9 | 100.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `83-0-17` | **83.00%** | [75.0, 90.0] | 84.0% / 82.0% | +2.0 | 100.0% | 0.96 | 100.0% | 17.1 |
| 3b Rusher | `c3_t128_fork25` | 100 | `65-0-35` | **65.00%** | [54.0, 75.0] | 62.0% / 68.0% | -6.0 | 100.0% | 0.59 | 100.0% | 15.9 |

- **3a True V4 Farmers Mean WR:** `83.00%` | **3b 0-Farm V4 Rushers Mean WR:** `65.00%` | **Mean |seat_skew|:** `4.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `77-0-23` | **77.00%** | [68.0, 85.0] | +10.0 | **77.0%** (100g) | N/A (0g) | 100.0% | 1.46 | 14.1 |
| `r17_s4_jugg_macro` | 100 | `79-0-21` | **79.00%** | [71.0, 86.0] | -2.0 | **78.8%** (99g) | 100.0% (1g) | 99.0% | 1.09 | 14.0 |
| `r17_s2_jugg_def` | 100 | `79-0-21` | **79.00%** | [71.0, 87.0] | -6.0 | **79.0%** (100g) | N/A (0g) | 100.0% | 1.23 | 13.8 |
| `r17_s3_tempo_jugg` | 100 | `49-0-51` | **49.00%** | [40.0, 58.0] | +10.0 | **49.5%** (99g) | 0.0% (1g) | 99.0% | 1.23 | 19.6 |

- **M4 Mean WR:** **71.00%** (Worst: `r17_s3_tempo_jugg` 49.00%) | **Max |seat_skew|:** `10.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **71.11%** `283-0-115` (398g, 99.5% of M4, Wilson 95% CI [66.5, 75.3])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 50.00% `1-0-1` (2g, 0.5% of M4, Wilson 95% CI [9.4, 90.5])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `62-0-38` | **62.00%** | [53.0, 71.0] | +4.0 | 7.26 | 0.05 | 0.000 | 27.0 | 72.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `4.00pp`
