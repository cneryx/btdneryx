# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u1050` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s4\farm_s4_tempo\ckpt_u1050.pt`) | **Update:** `1050` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0283` (rank **19/52**, range `[-0.138, +0.056]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `134.4s`

## Acceptance Gate Verdict

### Seed Gate: **PASS** (`4/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 97.78% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.75/g | >= 1.7/g | **PASS** |
| M1 UpgFarmP1/g | 5.043/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`10/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 97.78% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.75/g | >= 1.5/g | **PASS** |
| M1 ConvRatio (anti-dummy) | 0.571 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 5.043/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 95.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 98.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 92.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 66.38% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 66.54% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 65.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 97.8% | 100.0% | 1.75 | 0.571 | 5.04 | 8.44 | 13.23 | 0.14 | 0.00 | 92.5% (1948/2105) | 93.07% (n=567) | 2.50 | 0.00 | 18.4 (69%/17%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.48 | 0.655 | 6.69 | 8.94 | 10.99 | 0.34 | 0.00 | 90.5% (551/609) | 91.33% (n=226) | 2.66 | 0.00 | 19.7 (87%/30%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.68 | 0.540 | 7.68 | 7.53 | 12.64 | 0.12 | 0.00 | 99.4% (337/339) | 97.34% (n=102) | 9.48 | 0.00 | 24.7 (100%/58%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 1.12 | 0.351 | 4.74 | 9.17 | 16.40 | 0.02 | N/A | 96.5% (359/372) | 93.65% (n=210) | 0.80 | 0.00 | 16.9 (78%/0%) |
| **M4_V5_Gauntlet** | 400 | 95.0% | 100.0% | 1.46 | 0.646 | 3.71 | 8.09 | 15.27 | 0.08 | 0.00 | 89.3% (701/785) | 87.45% (n=29) | 1.52 | 0.00 | 16.9 (48%/8%) |
| **M5_Forks** | 100 | 0.0% | 97.0% | 2.44 | 2.027 | 0.19 | 20.11 | 19.86 | 0.86 | 0.06 | 77.3% (68/88) | N/A | 8.66 | 0.04 | 27.6 (96%/73%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=55-0-45` | P0=55.00% vs P1=45.00% | `seat_skew=+10.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `99-0-1` | **99.00%** | [94.5, 99.8] | [97.0, 100.0] | 100.0% | 3.17 | 0.822 | 22.2 | 94.0% |
| `R13Punisher (mode=32)` | 100 | `95-0-5` | **95.00%** | [88.8, 97.8] | [90.0, 99.0] | 100.0% | 1.80 | 0.489 | 17.1 | 80.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `98-0-2` | **98.00%** | [95.0, 100.0] | 98.0% / 98.0% | +0.0 | 100.0% | 1.18 | 100.0% | 17.4 |
| 3b Rusher | `c3_t128_fork25` | 100 | `92-0-8` | **92.00%** | [87.0, 97.0] | 88.0% / 96.0% | -8.0 | 100.0% | 1.07 | 100.0% | 16.4 |

- **3a True V4 Farmers Mean WR:** `98.00%` | **3b 0-Farm V4 Rushers Mean WR:** `92.00%` | **Mean |seat_skew|:** `4.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `67-0-33` | **67.00%** | [57.0, 76.0] | +6.0 | **67.0%** (100g) | N/A (0g) | 98.0% | 1.24 | 15.6 |
| `r17_s4_jugg_macro` | 100 | `87-0-13` | **87.00%** | [80.0, 93.0] | -2.0 | **87.5%** (96g) | 75.0% (4g) | 93.0% | 1.53 | 17.1 |
| `r17_s2_jugg_def` | 100 | `63-1-36` | **63.50%** | [55.0, 72.0] | -1.0 | **63.8%** (98g) | 50.0% (2g) | 98.0% | 1.01 | 13.7 |
| `r17_s3_tempo_jugg` | 100 | `48-0-52` | **48.00%** | [38.0, 58.0] | +8.0 | **48.5%** (99g) | 0.0% (1g) | 91.0% | 2.07 | 21.0 |

- **M4 Mean WR:** **66.38%** (Worst: `r17_s3_tempo_jugg` 48.00%) | **Max |seat_skew|:** `8.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **66.54%** `261-1-131` (393g, 98.2% of M4, Wilson 95% CI [61.7, 71.0])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 57.14% `4-0-3` (7g, 1.8% of M4, Wilson 95% CI [25.1, 84.2])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `65-0-35` | **65.00%** | [57.0, 73.0] | +6.0 | 8.66 | 0.04 | 0.000 | 27.6 | 70.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `6.00pp`
