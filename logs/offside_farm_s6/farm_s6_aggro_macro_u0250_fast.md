# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u250` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s6\farm_s6_aggro_macro\ckpt_u250.pt`) | **Update:** `250` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0508` (rank **27/52**, range `[-0.139, +0.052]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `137.0s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 88.56% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.474/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.546/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 88.56% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.474/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.591 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.546/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 96.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 100.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 83.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 88.0% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 88.22% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 70.5% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 88.6% | 100.0% | 1.47 | 0.591 | 4.55 | 7.73 | 12.96 | 0.51 | 0.00 | 89.8% (1734/1932) | 96.83% (n=477) | 2.99 | 0.00 | 18.5 (60%/23%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.23 | 0.611 | 7.33 | 6.03 | 10.23 | 0.83 | 0.00 | 88.3% (565/640) | 97.65% (n=206) | 4.25 | 0.00 | 21.1 (94%/43%) |
| **M1_SelfPlay** | 100 | 99.0% | 100.0% | 1.84 | 0.575 | 6.33 | 6.71 | 15.73 | 0.33 | 0.00 | 96.9% (187/193) | 96.43% (n=98) | 9.24 | 0.00 | 25.2 (98%/58%) |
| **M3_V4** | 200 | 54.5% | 100.0% | 0.86 | 0.452 | 3.15 | 9.80 | 16.91 | 0.13 | N/A | 86.7% (157/181) | 96.77% (n=16) | 0.58 | 0.00 | 15.9 (58%/0%) |
| **M4_V5_Gauntlet** | 400 | 97.2% | 100.0% | 1.31 | 0.654 | 3.40 | 8.00 | 14.98 | 0.53 | 0.00 | 89.9% (825/918) | 96.00% (n=157) | 1.99 | 0.00 | 16.8 (33%/16%) |
| **M5_Forks** | 100 | 0.0% | 93.0% | 2.45 | 2.316 | 0.33 | 20.23 | 19.86 | 0.89 | 0.05 | 83.2% (74/89) | N/A | 8.15 | 0.02 | 27.0 (96%/76%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=46-0-54` | P0=46.00% vs P1=54.00% | `seat_skew=-8.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `98-0-2` | **98.00%** | [93.0, 99.5] | [95.0, 100.0] | 100.0% | 2.55 | 0.762 | 24.1 | 99.0% |
| `R13Punisher (mode=32)` | 100 | `96-0-4` | **96.00%** | [90.2, 98.4] | [92.0, 99.0] | 100.0% | 1.90 | 0.459 | 18.2 | 89.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `100-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | +0.0 | 36.0% | 1.03 | 100.0% | 17.8 |
| 3b Rusher | `c3_t128_fork25` | 100 | `83-0-17` | **83.00%** | [76.0, 90.0] | 82.0% / 84.0% | -2.0 | 73.0% | 0.69 | 100.0% | 14.0 |

- **3a True V4 Farmers Mean WR:** `100.00%` | **3b 0-Farm V4 Rushers Mean WR:** `83.00%` | **Mean |seat_skew|:** `1.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `92-0-8` | **92.00%** | [87.0, 97.0] | +0.0 | **92.0%** (100g) | N/A (0g) | 100.0% | 1.01 | 14.1 |
| `r17_s4_jugg_macro` | 100 | `91-0-9` | **91.00%** | [86.0, 96.0] | -2.0 | **91.9%** (99g) | 0.0% (1g) | 95.0% | 1.24 | 15.6 |
| `r17_s2_jugg_def` | 100 | `89-0-11` | **89.00%** | [82.0, 95.0] | -2.0 | **89.0%** (100g) | N/A (0g) | 96.0% | 1.01 | 14.1 |
| `r17_s3_tempo_jugg` | 100 | `80-0-20` | **80.00%** | [71.0, 88.0] | +4.0 | **80.0%** (100g) | N/A (0g) | 98.0% | 2.00 | 23.6 |

- **M4 Mean WR:** **88.00%** (Worst: `r17_s3_tempo_jugg` 80.00%) | **Max |seat_skew|:** `4.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **88.22%** `352-0-47` (399g, 99.8% of M4, Wilson 95% CI [84.7, 91.0])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 0.00% `0-0-1` (1g, 0.2% of M4, Wilson 95% CI [0.0, 79.3])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `70-1-29` | **70.50%** | [62.0, 79.0] | -9.0 | 8.15 | 0.02 | 0.000 | 27.0 | 65.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `9.00pp`
