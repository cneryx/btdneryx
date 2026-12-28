# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u200` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s3\farm_s3_combat\ckpt_u200.pt`) | **Update:** `200` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0262` (rank **19/52**, range `[-0.139, +0.053]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `142.7s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.11% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.309/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.618/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 95.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`8/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.11% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.309/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.594 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 3.618/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 95.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 90.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 61.5% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 43.0% | >= 50.0% | **FAIL** |
| M4 V5 Gauntlet Mean WR% | 74.25% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 74.31% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 64.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.1% | 100.0% | 1.31 | 0.594 | 3.62 | 7.01 | 8.88 | 0.01 | 0.00 | 69.6% (741/1064) | 88.91% (n=823) | 1.45 | 0.00 | 17.7 (57%/14%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.08 | 0.888 | 4.62 | 5.58 | 8.61 | 0.01 | 0.00 | 73.7% (202/274) | 85.81% (n=236) | 3.13 | 0.00 | 21.8 (97%/43%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.03 | 0.877 | 4.57 | 5.41 | 8.49 | 0.02 | 0.00 | 66.2% (96/145) | 77.69% (n=129) | 4.80 | 0.00 | 21.6 (97%/35%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.58 | 0.212 | 3.21 | 9.45 | 10.00 | 0.00 | N/A | 70.0% (35/50) | 92.89% (n=216) | 0.69 | 0.00 | 16.1 (62%/0%) |
| **M4_V5_Gauntlet** | 400 | 98.0% | 100.0% | 1.10 | 0.568 | 3.08 | 7.41 | 10.84 | 0.01 | 0.00 | 68.6% (408/595) | 94.35% (n=242) | 0.17 | 0.00 | 15.4 (25%/1%) |
| **M5_Forks** | 100 | 0.0% | 85.0% | 2.44 | 2.440 | 0.13 | 20.11 | 19.86 | 0.86 | 0.06 | 78.7% (48/61) | N/A | 8.22 | 0.02 | 27.2 (97%/73%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=55-0-45` | P0=55.00% vs P1=45.00% | `seat_skew=+10.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `95-0-5` | **95.00%** | [88.8, 97.8] | [90.0, 99.0] | 100.0% | 2.16 | 0.952 | 24.8 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `90-0-10` | **90.00%** | [82.6, 94.5] | [84.0, 95.0] | 100.0% | 2.00 | 0.824 | 18.8 | 94.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `61-1-38` | **61.50%** | [52.0, 70.5] | 54.0% / 69.0% | -15.0 | 100.0% | 0.78 | 100.0% | 17.5 |
| 3b Rusher | `c3_t128_fork25` | 100 | `43-0-57` | **43.00%** | [35.0, 51.0] | 48.0% / 38.0% | +10.0 | 100.0% | 0.39 | 100.0% | 14.7 |

- **3a True V4 Farmers Mean WR:** `61.50%` | **3b 0-Farm V4 Rushers Mean WR:** `43.00%` | **Mean |seat_skew|:** `12.50pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `88-0-12` | **88.00%** | [80.0, 94.0] | +12.0 | **87.9%** (99g) | 100.0% (1g) | 98.0% | 1.25 | 14.2 |
| `r17_s4_jugg_macro` | 100 | `89-0-11` | **89.00%** | [83.0, 94.0] | -2.0 | **89.9%** (99g) | 0.0% (1g) | 98.0% | 1.00 | 14.1 |
| `r17_s2_jugg_def` | 100 | `83-0-17` | **83.00%** | [76.0, 90.0] | +2.0 | **82.8%** (99g) | 100.0% (1g) | 98.0% | 1.07 | 13.9 |
| `r17_s3_tempo_jugg` | 100 | `37-0-63` | **37.00%** | [28.0, 46.0] | -6.0 | **37.0%** (100g) | N/A (0g) | 98.0% | 1.10 | 19.3 |

- **M4 Mean WR:** **74.25%** (Worst: `r17_s3_tempo_jugg` 37.00%) | **Max |seat_skew|:** `12.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **74.31%** `295-0-102` (397g, 99.2% of M4, Wilson 95% CI [69.8, 78.4])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 66.67% `2-0-1` (3g, 0.8% of M4, Wilson 95% CI [20.8, 93.8])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `64-0-36` | **64.00%** | [56.0, 72.0] | -4.0 | 8.22 | 0.02 | 0.000 | 27.2 | 68.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `4.00pp`
