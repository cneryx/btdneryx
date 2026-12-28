# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u250` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s5\farm_s5_aggro_tempo\ckpt_u250.pt`) | **Update:** `250` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0415` (rank **23/52**, range `[-0.144, +0.049]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `152.1s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 89.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.5/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.327/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 97.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`10/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 89.0% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.5/g | >= 1.5/g | **PASS** |
| M1 ConvRatio (anti-dummy) | 0.592 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.327/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 97.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 91.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 92.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 65.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 72.5% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 72.47% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 51.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 89.0% | 100.0% | 1.50 | 0.592 | 4.33 | 7.91 | 13.37 | 0.14 | 0.00 | 90.9% (1569/1726) | 93.59% (n=373) | 2.95 | 0.00 | 18.7 (68%/19%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.10 | 0.697 | 5.65 | 6.29 | 10.19 | 0.23 | 0.00 | 90.5% (459/507) | 91.40% (n=220) | 3.26 | 0.00 | 20.0 (89%/26%) |
| **M1_SelfPlay** | 100 | 95.0% | 100.0% | 1.58 | 0.438 | 5.76 | 7.61 | 15.89 | 0.09 | 0.00 | 93.9% (200/213) | 97.75% (n=47) | 7.99 | 0.00 | 24.0 (99%/54%) |
| **M3_V4** | 200 | 66.5% | 100.0% | 1.11 | 0.453 | 3.98 | 9.36 | 16.71 | 0.07 | N/A | 95.5% (233/244) | 93.27% (n=33) | 0.88 | 0.00 | 16.9 (78%/0%) |
| **M4_V5_Gauntlet** | 400 | 93.2% | 100.0% | 1.38 | 0.647 | 3.48 | 8.14 | 15.68 | 0.15 | 0.00 | 88.8% (677/762) | 97.65% (n=73) | 2.57 | 0.00 | 17.6 (45%/16%) |
| **M5_Forks** | 100 | 0.0% | 87.0% | 2.44 | 2.215 | 0.31 | 20.11 | 19.86 | 0.88 | 0.05 | 84.5% (71/84) | N/A | 12.61 | 0.05 | 29.1 (96%/74%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=51-0-49` | P0=51.00% vs P1=49.00% | `seat_skew=+2.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `97-0-3` | **97.00%** | [91.5, 99.0] | [93.0, 100.0] | 100.0% | 2.30 | 0.803 | 21.8 | 95.0% |
| `R13Punisher (mode=32)` | 100 | `91-0-9` | **91.00%** | [83.8, 95.2] | [85.0, 96.0] | 100.0% | 1.89 | 0.591 | 18.2 | 83.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `92-0-8` | **92.00%** | [86.0, 97.0] | 92.0% / 92.0% | +0.0 | 60.0% | 1.26 | 100.0% | 17.8 |
| 3b Rusher | `c3_t128_fork25` | 100 | `65-0-35` | **65.00%** | [56.0, 73.0] | 68.0% / 62.0% | +6.0 | 73.0% | 0.97 | 100.0% | 16.1 |

- **3a True V4 Farmers Mean WR:** `92.00%` | **3b 0-Farm V4 Rushers Mean WR:** `65.00%` | **Mean |seat_skew|:** `3.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `71-0-29` | **71.00%** | [62.0, 79.0] | -6.0 | **70.4%** (98g) | 100.0% (2g) | 98.0% | 1.06 | 14.4 |
| `r17_s4_jugg_macro` | 100 | `75-0-25` | **75.00%** | [66.0, 84.0] | -6.0 | **75.5%** (98g) | 50.0% (2g) | 89.0% | 1.35 | 17.2 |
| `r17_s2_jugg_def` | 100 | `77-0-23` | **77.00%** | [70.0, 84.0] | +2.0 | **77.0%** (100g) | N/A (0g) | 98.0% | 1.05 | 13.9 |
| `r17_s3_tempo_jugg` | 100 | `67-0-33` | **67.00%** | [57.0, 77.0] | -6.0 | **67.0%** (100g) | N/A (0g) | 88.0% | 2.04 | 24.8 |

- **M4 Mean WR:** **72.50%** (Worst: `r17_s3_tempo_jugg` 67.00%) | **Max |seat_skew|:** `6.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **72.47%** `287-0-109` (396g, 99.0% of M4, Wilson 95% CI [67.9, 76.6])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 75.00% `3-0-1` (4g, 1.0% of M4, Wilson 95% CI [30.1, 95.4])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `51-0-49` | **51.00%** | [42.0, 60.0] | +2.0 | 12.61 | 0.05 | 0.000 | 29.1 | 71.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `2.00pp`
