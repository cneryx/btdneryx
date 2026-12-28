# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u400` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s4\farm_s4_foundation\ckpt_u400.pt`) | **Update:** `400` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0175` (rank **18/52**, range `[-0.137, +0.069]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `134.5s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.44% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.537/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.606/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 86.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`8/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.44% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.537/g | >= 1.5/g | **PASS** |
| M1 ConvRatio (anti-dummy) | 0.538 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.606/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 86.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 96.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 41.0% | >= 55.0% | **FAIL** |
| M3 vs c3_t128_fork25 WR% | 57.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 50.75% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 51.15% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 37.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.4% | 100.0% | 1.54 | 0.538 | 4.61 | 7.75 | 10.18 | 0.09 | 0.00 | 71.9% (1184/1646) | 95.14% (n=723) | 1.00 | 0.00 | 17.1 (52%/8%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.35 | 0.668 | 6.41 | 6.95 | 9.10 | 0.16 | 0.00 | 59.7% (284/476) | 93.57% (n=221) | 2.48 | 0.00 | 21.4 (99%/30%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.33 | 0.799 | 5.75 | 6.99 | 9.34 | 0.06 | 0.00 | 96.5% (223/231) | 99.91% (n=100) | 2.19 | 0.00 | 20.1 (99%/11%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.70 | 0.239 | 3.91 | 9.54 | 13.50 | 0.01 | N/A | 70.9% (112/158) | 98.84% (n=203) | 0.47 | 0.00 | 15.9 (49%/0%) |
| **M4_V5_Gauntlet** | 400 | 98.8% | 100.0% | 1.35 | 0.558 | 3.77 | 7.73 | 12.11 | 0.04 | 0.00 | 72.3% (565/781) | 90.72% (n=199) | 0.23 | 0.00 | 14.8 (19%/0%) |
| **M5_Forks** | 100 | 0.0% | 90.0% | 2.46 | 1.997 | 0.58 | 20.35 | 19.86 | 0.96 | 0.05 | 73.8% (59/80) | N/A | 7.42 | 0.04 | 26.9 (92%/75%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=48-0-52` | P0=48.00% vs P1=52.00% | `seat_skew=-4.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `86-0-14` | **86.00%** | [77.9, 91.5] | [79.0, 92.0] | 100.0% | 2.71 | 0.849 | 23.6 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `96-0-4` | **96.00%** | [90.2, 98.4] | [92.0, 99.0] | 100.0% | 1.99 | 0.487 | 19.1 | 98.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `41-0-59` | **41.00%** | [32.0, 51.0] | 50.0% / 32.0% | +18.0 | 100.0% | 0.87 | 100.0% | 17.6 |
| 3b Rusher | `c3_t128_fork25` | 100 | `57-0-43` | **57.00%** | [48.0, 66.0] | 52.0% / 62.0% | -10.0 | 100.0% | 0.53 | 100.0% | 14.3 |

- **3a True V4 Farmers Mean WR:** `41.00%` | **3b 0-Farm V4 Rushers Mean WR:** `57.00%` | **Mean |seat_skew|:** `14.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `69-0-31` | **69.00%** | [59.0, 79.0] | +10.0 | **69.4%** (98g) | 50.0% (2g) | 100.0% | 1.45 | 14.1 |
| `r17_s4_jugg_macro` | 100 | `61-0-39` | **61.00%** | [52.0, 70.0] | -2.0 | **61.9%** (97g) | 33.3% (3g) | 99.0% | 1.35 | 14.2 |
| `r17_s2_jugg_def` | 100 | `37-0-63` | **37.00%** | [28.0, 46.0] | -14.0 | **37.5%** (96g) | 25.0% (4g) | 99.0% | 1.13 | 13.6 |
| `r17_s3_tempo_jugg` | 100 | `36-0-64` | **36.00%** | [27.0, 45.0] | -12.0 | **36.0%** (100g) | N/A (0g) | 97.0% | 1.47 | 17.2 |

- **M4 Mean WR:** **50.75%** (Worst: `r17_s3_tempo_jugg` 36.00%) | **Max |seat_skew|:** `14.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **51.15%** `200-0-191` (391g, 97.8% of M4, Wilson 95% CI [46.2, 56.1])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 33.33% `3-0-6` (9g, 2.2% of M4, Wilson 95% CI [12.1, 64.6])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `37-0-63` | **37.00%** | [26.0, 48.0] | -10.0 | 7.42 | 0.04 | 0.000 | 26.9 | 70.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `10.00pp`
