# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u500` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s3\farm_s3_wB\ckpt_u500.pt`) | **Update:** `500` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0393` (rank **23/52**, range `[-0.134, +0.044]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `141.3s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 98.44% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.253/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.643/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 86.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 98.44% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.253/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.618 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 3.643/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 86.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 95.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 84.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 73.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 68.75% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 68.75% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 65.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 98.4% | 100.0% | 1.25 | 0.618 | 3.64 | 8.31 | 9.99 | 0.16 | 0.00 | 88.1% (1162/1319) | 95.98% (n=489) | 1.63 | 0.00 | 17.5 (62%/9%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.04 | 0.804 | 5.23 | 7.11 | 9.03 | 0.36 | 0.00 | 84.7% (392/463) | 98.90% (n=202) | 3.75 | 0.00 | 20.8 (96%/34%) |
| **M1_SelfPlay** | 100 | 97.0% | 100.0% | 1.48 | 0.598 | 4.44 | 7.73 | 9.25 | 0.08 | 0.00 | 90.4% (104/115) | 96.94% (n=65) | 2.06 | 0.00 | 19.1 (98%/4%) |
| **M3_V4** | 200 | 98.0% | 100.0% | 0.62 | 0.223 | 3.42 | 11.23 | 16.00 | 0.01 | N/A | 89.3% (125/140) | 92.74% (n=212) | 0.71 | 0.00 | 16.7 (68%/0%) |
| **M4_V5_Gauntlet** | 400 | 98.2% | 100.0% | 1.12 | 0.727 | 2.77 | 8.16 | 14.30 | 0.07 | 0.00 | 90.0% (541/601) | 99.29% (n=10) | 0.92 | 0.00 | 15.9 (34%/2%) |
| **M5_Forks** | 100 | 0.0% | 85.0% | 2.45 | 2.450 | 0.08 | 20.16 | 19.86 | 0.87 | 0.06 | 86.8% (59/68) | N/A | 8.95 | 0.04 | 27.2 (95%/73%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=47-0-53` | P0=47.00% vs P1=53.00% | `seat_skew=-6.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `86-0-14` | **86.00%** | [77.9, 91.5] | [79.0, 92.0] | 100.0% | 2.08 | 0.906 | 23.4 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `95-0-5` | **95.00%** | [88.8, 97.8] | [90.0, 99.0] | 100.0% | 2.00 | 0.703 | 18.1 | 91.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `84-0-16` | **84.00%** | [77.0, 90.0] | 82.0% / 86.0% | -4.0 | 98.0% | 0.67 | 100.0% | 17.4 |
| 3b Rusher | `c3_t128_fork25` | 100 | `73-0-27` | **73.00%** | [64.0, 82.0] | 74.0% / 72.0% | +2.0 | 98.0% | 0.58 | 100.0% | 16.0 |

- **3a True V4 Farmers Mean WR:** `84.00%` | **3b 0-Farm V4 Rushers Mean WR:** `73.00%` | **Mean |seat_skew|:** `3.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `90-0-10` | **90.00%** | [84.0, 95.0] | -4.0 | **90.0%** (100g) | N/A (0g) | 99.0% | 1.06 | 14.6 |
| `r17_s4_jugg_macro` | 100 | `92-0-8` | **92.00%** | [87.0, 97.0] | +8.0 | **92.0%** (100g) | N/A (0g) | 96.0% | 1.06 | 15.4 |
| `r17_s2_jugg_def` | 100 | `82-0-18` | **82.00%** | [74.0, 90.0] | +0.0 | **82.0%** (100g) | N/A (0g) | 100.0% | 1.04 | 13.8 |
| `r17_s3_tempo_jugg` | 100 | `11-0-89` | **11.00%** | [5.0, 18.0] | +2.0 | **11.0%** (100g) | N/A (0g) | 98.0% | 1.31 | 19.7 |

- **M4 Mean WR:** **68.75%** (Worst: `r17_s3_tempo_jugg` 11.00%) | **Max |seat_skew|:** `8.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **68.75%** `275-0-125` (400g, 100.0% of M4, Wilson 95% CI [64.0, 73.1])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** N/A `0-0-0` (0g, 0.0% of M4, Wilson 95% CI N/A)

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `65-0-35` | **65.00%** | [55.0, 75.0] | +14.0 | 8.95 | 0.04 | 0.000 | 27.2 | 69.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `14.00pp`
