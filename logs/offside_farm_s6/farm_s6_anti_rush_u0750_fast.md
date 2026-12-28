# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u750` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s6\farm_s6_anti_rush\ckpt_u750.pt`) | **Update:** `750` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0610` (rank **30/52**, range `[-0.149, +0.059]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `132.0s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 86.11% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.491/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.263/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`10/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 86.11% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.491/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.769 | >= 0.65 | **PASS** |
| M1 UpgFarmP1/g | 4.263/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 95.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 99.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 85.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 88.25% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 88.25% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 66.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 86.1% | 99.9% | 1.49 | 0.769 | 4.26 | 7.97 | 13.58 | 0.64 | 0.00 | 97.5% (1335/1370) | 88.13% (n=603) | 3.09 | 0.00 | 18.6 (66%/23%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 1.92 | 0.821 | 5.28 | 6.83 | 10.71 | 0.69 | 0.00 | 96.8% (422/436) | 92.76% (n=212) | 4.15 | 0.00 | 20.8 (96%/40%) |
| **M1_SelfPlay** | 100 | 99.0% | 100.0% | 2.01 | 0.624 | 6.89 | 7.61 | 15.53 | 0.70 | 0.00 | 97.6% (203/208) | 83.25% (n=107) | 10.34 | 0.00 | 26.5 (99%/68%) |
| **M3_V4** | 200 | 46.0% | 99.5% | 1.09 | 0.600 | 3.73 | 9.06 | 16.09 | 0.52 | N/A | 98.0% (146/149) | 77.48% (n=33) | 0.58 | 0.00 | 16.0 (58%/0%) |
| **M4_V5_Gauntlet** | 400 | 96.0% | 100.0% | 1.34 | 0.864 | 3.37 | 8.09 | 15.34 | 0.62 | 0.00 | 97.8% (564/577) | 87.70% (n=251) | 2.00 | 0.00 | 16.9 (47%/15%) |
| **M5_Forks** | 100 | 0.0% | 86.0% | 2.44 | 2.440 | 0.11 | 20.11 | 19.86 | 0.94 | 0.05 | 97.6% (80/82) | N/A | 8.72 | 0.04 | 27.4 (92%/76%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=52-0-48` | P0=52.00% vs P1=48.00% | `seat_skew=+4.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `99-0-1` | **99.00%** | [94.5, 99.8] | [97.0, 100.0] | 100.0% | 2.23 | 0.926 | 23.7 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `95-0-5` | **95.00%** | [88.8, 97.8] | [90.0, 99.0] | 100.0% | 1.61 | 0.716 | 17.8 | 91.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `99-0-1` | **99.00%** | [97.0, 100.0] | 98.0% / 100.0% | -2.0 | 50.0% | 1.16 | 100.0% | 17.7 |
| 3b Rusher | `c3_t128_fork25` | 100 | `85-0-15` | **85.00%** | [77.0, 92.0] | 84.0% / 86.0% | -2.0 | 42.0% | 1.03 | 100.0% | 14.2 |

- **3a True V4 Farmers Mean WR:** `99.00%` | **3b 0-Farm V4 Rushers Mean WR:** `85.00%` | **Mean |seat_skew|:** `2.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `89-0-11` | **89.00%** | [83.0, 94.0] | +2.0 | **89.0%** (100g) | N/A (0g) | 100.0% | 1.00 | 13.2 |
| `r17_s4_jugg_macro` | 100 | `93-0-7` | **93.00%** | [88.0, 97.0] | +6.0 | **93.0%** (100g) | N/A (0g) | 97.0% | 1.43 | 17.8 |
| `r17_s2_jugg_def` | 100 | `87-0-13` | **87.00%** | [81.0, 93.0] | +6.0 | **87.0%** (100g) | N/A (0g) | 98.0% | 1.01 | 13.3 |
| `r17_s3_tempo_jugg` | 100 | `84-0-16` | **84.00%** | [77.0, 91.0] | +8.0 | **84.0%** (100g) | N/A (0g) | 89.0% | 1.94 | 23.3 |

- **M4 Mean WR:** **88.25%** (Worst: `r17_s3_tempo_jugg` 84.00%) | **Max |seat_skew|:** `8.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **88.25%** `353-0-47` (400g, 100.0% of M4, Wilson 95% CI [84.7, 91.0])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** N/A `0-0-0` (0g, 0.0% of M4, Wilson 95% CI N/A)

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `66-0-34` | **66.00%** | [58.0, 74.0] | -8.0 | 8.72 | 0.04 | 0.000 | 27.4 | 71.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `8.00pp`
