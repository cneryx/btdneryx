# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u200` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s3\farm_s3_macro\ckpt_u200.pt`) | **Update:** `200` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0258` (rank **19/52**, range `[-0.136, +0.048]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `150.3s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.33% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.47/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.111/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 93.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.33% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.47/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.547 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.111/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 93.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 97.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 66.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 58.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 59.0% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 59.19% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 68.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.3% | 100.0% | 1.47 | 0.547 | 4.11 | 7.28 | 9.34 | 0.02 | 0.00 | 60.5% (910/1503) | 95.61% (n=682) | 1.59 | 0.00 | 17.6 (56%/14%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.31 | 0.754 | 5.62 | 5.63 | 8.54 | 0.04 | 0.00 | 57.2% (245/428) | 91.47% (n=223) | 2.52 | 0.00 | 21.1 (100%/32%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.24 | 0.879 | 4.97 | 5.64 | 8.75 | 0.01 | 0.00 | 83.4% (156/187) | 99.58% (n=100) | 6.60 | 0.00 | 23.0 (94%/55%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.60 | 0.215 | 3.29 | 9.52 | 11.00 | 0.00 | N/A | 85.1% (97/114) | 97.31% (n=164) | 0.62 | 0.00 | 16.3 (68%/0%) |
| **M4_V5_Gauntlet** | 400 | 98.5% | 100.0% | 1.29 | 0.526 | 3.55 | 7.85 | 11.15 | 0.00 | 0.00 | 53.2% (412/774) | 96.88% (n=195) | 0.36 | 0.00 | 15.1 (20%/3%) |
| **M5_Forks** | 100 | 0.0% | 85.0% | 2.44 | 2.440 | 0.05 | 20.11 | 19.86 | 0.85 | 0.05 | 84.1% (58/69) | N/A | 7.68 | 0.03 | 27.1 (98%/77%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=42-0-58` | P0=42.00% vs P1=58.00% | `seat_skew=-16.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `93-0-7` | **93.00%** | [86.2, 96.6] | [88.0, 98.0] | 100.0% | 2.59 | 0.927 | 23.5 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `97-0-3` | **97.00%** | [91.5, 99.0] | [93.0, 100.0] | 100.0% | 2.02 | 0.581 | 18.8 | 100.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `66-0-34` | **66.00%** | [58.0, 74.0] | 70.0% / 62.0% | +8.0 | 100.0% | 0.74 | 100.0% | 16.9 |
| 3b Rusher | `c3_t128_fork25` | 100 | `58-0-42` | **58.00%** | [48.0, 68.0] | 60.0% / 56.0% | +4.0 | 100.0% | 0.46 | 100.0% | 15.7 |

- **3a True V4 Farmers Mean WR:** `66.00%` | **3b 0-Farm V4 Rushers Mean WR:** `58.00%` | **Mean |seat_skew|:** `6.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `67-0-33` | **67.00%** | [59.0, 75.0] | -10.0 | **67.7%** (99g) | 0.0% (1g) | 98.0% | 1.39 | 14.0 |
| `r17_s4_jugg_macro` | 100 | `70-0-30` | **70.00%** | [61.0, 79.0] | -4.0 | **69.7%** (99g) | 100.0% (1g) | 99.0% | 1.20 | 13.9 |
| `r17_s2_jugg_def` | 100 | `68-0-32` | **68.00%** | [59.0, 77.0] | -8.0 | **68.0%** (100g) | N/A (0g) | 100.0% | 1.28 | 13.8 |
| `r17_s3_tempo_jugg` | 100 | `31-0-69` | **31.00%** | [23.0, 39.0] | -2.0 | **31.3%** (99g) | 0.0% (1g) | 97.0% | 1.31 | 18.7 |

- **M4 Mean WR:** **59.00%** (Worst: `r17_s3_tempo_jugg` 31.00%) | **Max |seat_skew|:** `10.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **59.19%** `235-0-162` (397g, 99.2% of M4, Wilson 95% CI [54.3, 63.9])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 33.33% `1-0-2` (3g, 0.8% of M4, Wilson 95% CI [6.2, 79.2])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `68-0-32` | **68.00%** | [59.0, 76.0] | +0.0 | 7.68 | 0.03 | 0.000 | 27.1 | 68.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `0.00pp`
