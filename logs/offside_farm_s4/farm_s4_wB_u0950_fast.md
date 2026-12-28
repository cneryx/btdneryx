# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u950` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s4\farm_s4_wB\ckpt_u950.pt`) | **Update:** `950` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0535` (rank **28/52**, range `[-0.142, +0.053]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `140.9s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 95.22% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.297/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.459/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 95.22% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.297/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.614 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 3.459/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 97.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 98.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 87.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 83.75% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 83.75% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 67.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 95.2% | 100.0% | 1.30 | 0.614 | 3.46 | 7.59 | 10.09 | 0.03 | 0.00 | 84.8% (1431/1688) | 94.41% (n=377) | 3.16 | 0.00 | 18.9 (65%/21%) |
| **M2_Bots** | 200 | 99.5% | 100.0% | 2.04 | 0.828 | 4.73 | 6.49 | 9.17 | 0.09 | 0.00 | 84.7% (421/497) | 92.86% (n=209) | 3.31 | 0.00 | 20.4 (98%/24%) |
| **M1_SelfPlay** | 100 | 86.0% | 100.0% | 1.44 | 0.489 | 4.93 | 7.14 | 12.02 | 0.01 | 0.00 | 96.8% (181/187) | 96.51% (n=34) | 10.89 | 0.00 | 26.9 (100%/79%) |
| **M3_V4** | 200 | 88.0% | 100.0% | 0.99 | 0.475 | 3.40 | 8.88 | N/A | 0.00 | N/A | 92.5% (184/199) | N/A | 1.08 | 0.00 | 17.6 (92%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.0% | 100.0% | 1.04 | 0.607 | 2.48 | 7.62 | 15.94 | 0.00 | 0.00 | 80.1% (645/805) | 96.28% (n=134) | 2.20 | 0.00 | 16.9 (27%/15%) |
| **M5_Forks** | 100 | 0.0% | 86.0% | 2.44 | 2.413 | 0.07 | 20.11 | 19.86 | 0.88 | 0.05 | 90.3% (56/62) | N/A | 8.80 | 0.02 | 27.5 (93%/75%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=48-0-52` | P0=48.00% vs P1=52.00% | `seat_skew=-4.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `98-0-2` | **98.00%** | [93.0, 99.5] | [95.0, 100.0] | 99.0% | 2.07 | 0.941 | 21.9 | 99.0% |
| `R13Punisher (mode=32)` | 100 | `97-0-3` | **97.00%** | [91.5, 99.0] | [93.0, 100.0] | 100.0% | 2.00 | 0.715 | 18.9 | 96.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `98-0-2` | **98.00%** | [95.0, 100.0] | 98.0% / 98.0% | +0.0 | 84.0% | 0.98 | 100.0% | 17.9 |
| 3b Rusher | `c3_t128_fork25` | 100 | `87-0-13` | **87.00%** | [80.0, 93.0] | 86.0% / 88.0% | -2.0 | 92.0% | 1.00 | 100.0% | 17.4 |

- **3a True V4 Farmers Mean WR:** `98.00%` | **3b 0-Farm V4 Rushers Mean WR:** `87.00%` | **Mean |seat_skew|:** `1.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `89-0-11` | **89.00%** | [82.0, 95.0] | +2.0 | **89.0%** (100g) | N/A (0g) | 100.0% | 1.02 | 14.1 |
| `r17_s4_jugg_macro` | 100 | `95-0-5` | **95.00%** | [91.0, 99.0] | +2.0 | **95.0%** (100g) | N/A (0g) | 100.0% | 1.00 | 14.3 |
| `r17_s2_jugg_def` | 100 | `90-0-10` | **90.00%** | [83.0, 96.0] | +4.0 | **90.0%** (100g) | N/A (0g) | 99.0% | 1.01 | 14.0 |
| `r17_s3_tempo_jugg` | 100 | `61-0-39` | **61.00%** | [51.0, 71.0] | -6.0 | **61.0%** (100g) | N/A (0g) | 97.0% | 1.15 | 25.0 |

- **M4 Mean WR:** **83.75%** (Worst: `r17_s3_tempo_jugg` 61.00%) | **Max |seat_skew|:** `6.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **83.75%** `335-0-65` (400g, 100.0% of M4, Wilson 95% CI [79.8, 87.0])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** N/A `0-0-0` (0g, 0.0% of M4, Wilson 95% CI N/A)

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `67-0-33` | **67.00%** | [59.0, 75.0] | -10.0 | 8.80 | 0.02 | 0.000 | 27.5 | 72.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `10.00pp`
