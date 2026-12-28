# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u700` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s3\farm_s3_macro\ckpt_u700.pt`) | **Update:** `700` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0283` (rank **20/52**, range `[-0.133, +0.052]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `146.0s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.78% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.39/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.204/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 89.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.78% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.39/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.53 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.204/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 89.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 97.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 96.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 81.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 74.5% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 74.5% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 65.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.8% | 100.0% | 1.39 | 0.530 | 4.20 | 7.25 | 9.55 | 0.16 | 0.00 | 75.3% (1603/2128) | 98.52% (n=640) | 2.23 | 0.00 | 18.2 (65%/16%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.08 | 0.768 | 5.61 | 5.75 | 8.68 | 0.33 | 0.00 | 74.5% (409/549) | 99.85% (n=204) | 3.52 | 0.00 | 21.0 (100%/32%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.22 | 0.916 | 5.11 | 5.43 | 8.77 | 0.25 | 0.00 | 94.2% (179/190) | 99.90% (n=100) | 8.79 | 0.00 | 24.6 (100%/67%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.92 | 0.275 | 4.63 | 10.20 | 15.22 | 0.00 | N/A | 89.7% (209/233) | 99.18% (n=195) | 0.94 | 0.00 | 17.6 (90%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.5% | 100.0% | 1.07 | 0.443 | 3.06 | 7.30 | 13.89 | 0.01 | 0.00 | 69.7% (806/1156) | 94.73% (n=141) | 0.59 | 0.00 | 15.6 (26%/4%) |
| **M5_Forks** | 100 | 0.0% | 85.0% | 2.44 | 2.440 | 0.08 | 20.11 | 19.86 | 0.87 | 0.05 | 90.8% (69/76) | N/A | 10.04 | 0.05 | 28.4 (97%/76%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=54-0-46` | P0=54.00% vs P1=46.00% | `seat_skew=+8.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `89-0-11` | **89.00%** | [81.4, 93.8] | [83.0, 95.0] | 100.0% | 2.16 | 0.965 | 23.3 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `97-0-3` | **97.00%** | [91.5, 99.0] | [93.0, 100.0] | 100.0% | 2.01 | 0.570 | 18.7 | 100.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `96-0-4` | **96.00%** | [92.0, 99.0] | 98.0% / 94.0% | +4.0 | 100.0% | 0.92 | 100.0% | 18.0 |
| 3b Rusher | `c3_t128_fork25` | 100 | `81-0-19` | **81.00%** | [73.0, 88.0] | 80.0% / 82.0% | -2.0 | 100.0% | 0.92 | 100.0% | 17.2 |

- **3a True V4 Farmers Mean WR:** `96.00%` | **3b 0-Farm V4 Rushers Mean WR:** `81.00%` | **Mean |seat_skew|:** `3.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `86-0-14` | **86.00%** | [79.0, 92.0] | -12.0 | **86.0%** (100g) | N/A (0g) | 100.0% | 1.07 | 14.1 |
| `r17_s4_jugg_macro` | 100 | `90-0-10` | **90.00%** | [84.0, 95.0] | +0.0 | **90.0%** (100g) | N/A (0g) | 100.0% | 1.01 | 14.0 |
| `r17_s2_jugg_def` | 100 | `88-0-12` | **88.00%** | [82.0, 93.0] | -4.0 | **88.0%** (100g) | N/A (0g) | 99.0% | 1.04 | 13.9 |
| `r17_s3_tempo_jugg` | 100 | `34-0-66` | **34.00%** | [25.0, 44.0] | -8.0 | **34.0%** (100g) | N/A (0g) | 99.0% | 1.16 | 20.1 |

- **M4 Mean WR:** **74.50%** (Worst: `r17_s3_tempo_jugg` 34.00%) | **Max |seat_skew|:** `12.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **74.50%** `298-0-102` (400g, 100.0% of M4, Wilson 95% CI [70.0, 78.5])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** N/A `0-0-0` (0g, 0.0% of M4, Wilson 95% CI N/A)

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `65-0-35` | **65.00%** | [55.0, 74.0] | -2.0 | 10.04 | 0.05 | 0.000 | 28.4 | 74.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `2.00pp`
