# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u600` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s3\farm_s3_combat\ckpt_u600.pt`) | **Update:** `600` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0214` (rank **18/52**, range `[-0.131, +0.057]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `139.3s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.78% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.3/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.73/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`10/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.78% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.3/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.657 | >= 0.65 | **PASS** |
| M1 UpgFarmP1/g | 3.73/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 96.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 85.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 54.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 72.75% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 72.61% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 62.5% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.8% | 100.0% | 1.30 | 0.657 | 3.73 | 7.14 | 9.02 | 0.35 | 0.00 | 86.5% (930/1075) | 97.99% (n=564) | 1.91 | 0.00 | 17.8 (58%/14%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.01 | 0.938 | 4.72 | 6.00 | 8.79 | 0.54 | 0.00 | 85.6% (297/347) | 99.80% (n=203) | 3.30 | 0.00 | 20.8 (96%/31%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.03 | 0.930 | 5.08 | 6.06 | 8.97 | 0.78 | 0.00 | 92.6% (162/175) | 99.86% (n=99) | 8.66 | 0.00 | 24.5 (100%/65%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.74 | 0.259 | 3.71 | 8.61 | 10.67 | 0.00 | N/A | 70.9% (78/110) | 98.14% (n=203) | 0.67 | 0.00 | 16.6 (68%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.5% | 100.0% | 1.04 | 0.647 | 2.90 | 7.44 | 11.37 | 0.01 | 0.00 | 88.7% (393/443) | 88.16% (n=59) | 0.16 | 0.00 | 15.2 (24%/0%) |
| **M5_Forks** | 100 | 0.0% | 84.0% | 2.44 | 2.410 | 0.05 | 20.11 | 19.86 | 0.86 | 0.05 | 88.7% (55/62) | N/A | 8.01 | 0.05 | 26.6 (95%/76%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=54-1-45` | P0=54.50% vs P1=45.50% | `seat_skew=+9.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `98-0-2` | **98.00%** | [93.0, 99.5] | [95.0, 100.0] | 100.0% | 2.02 | 0.958 | 23.0 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `96-0-4` | **96.00%** | [90.2, 98.4] | [92.0, 99.0] | 100.0% | 2.00 | 0.918 | 18.6 | 93.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `85-0-15` | **85.00%** | [78.0, 92.0] | 86.0% / 84.0% | +2.0 | 100.0% | 0.85 | 100.0% | 17.9 |
| 3b Rusher | `c3_t128_fork25` | 100 | `54-0-46` | **54.00%** | [44.0, 64.0] | 60.0% / 48.0% | +12.0 | 100.0% | 0.63 | 100.0% | 15.3 |

- **3a True V4 Farmers Mean WR:** `85.00%` | **3b 0-Farm V4 Rushers Mean WR:** `54.00%` | **Mean |seat_skew|:** `7.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `86-0-14` | **86.00%** | [79.0, 92.0] | -4.0 | **85.9%** (99g) | 100.0% (1g) | 100.0% | 1.13 | 14.2 |
| `r17_s4_jugg_macro` | 100 | `91-0-9` | **91.00%** | [84.0, 97.0] | +2.0 | **91.0%** (100g) | N/A (0g) | 99.0% | 1.02 | 14.2 |
| `r17_s2_jugg_def` | 100 | `86-0-14` | **86.00%** | [79.0, 92.0] | -16.0 | **85.9%** (99g) | 100.0% (1g) | 99.0% | 0.99 | 14.0 |
| `r17_s3_tempo_jugg` | 100 | `28-0-72` | **28.00%** | [20.0, 37.0] | -4.0 | **28.0%** (100g) | N/A (0g) | 100.0% | 1.03 | 18.3 |

- **M4 Mean WR:** **72.75%** (Worst: `r17_s3_tempo_jugg` 28.00%) | **Max |seat_skew|:** `16.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **72.61%** `289-0-109` (398g, 99.5% of M4, Wilson 95% CI [68.0, 76.8])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 100.00% `2-0-0` (2g, 0.5% of M4, Wilson 95% CI [34.2, 100.0])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `62-1-37` | **62.50%** | [52.5, 72.0] | -7.0 | 8.01 | 0.05 | 0.000 | 26.6 | 66.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `7.00pp`
