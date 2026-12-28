# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u750` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s5\farm_s5_wB\ckpt_u750.pt`) | **Update:** `750` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0618` (rank **35/52**, range `[-0.134, +0.053]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `141.1s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 39.22% | >= 85.0% | **FAIL** |
| M1 Max 2-0+ Plantations/g | 1.357/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.732/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 100.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 39.22% | >= 60.0% | **FAIL** |
| M1 Max 2-0+ Plantations/g | 1.357/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.722 | >= 0.65 | **PASS** |
| M1 UpgFarmP1/g | 3.732/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 100.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 97.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 100.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 79.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 82.25% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 82.25% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 75.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 39.2% | 99.3% | 1.36 | 0.722 | 3.73 | 9.67 | 12.97 | 0.37 | 0.00 | 94.1% (1249/1327) | 93.83% (n=144) | 3.12 | 0.00 | 18.9 (61%/23%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 1.96 | 0.870 | 4.88 | 9.38 | 10.95 | 0.44 | 0.00 | 91.7% (422/460) | 95.10% (n=112) | 2.81 | 0.00 | 19.9 (90%/25%) |
| **M1_SelfPlay** | 100 | 14.0% | 100.0% | 1.76 | 0.593 | 5.73 | 8.96 | 15.59 | 0.08 | 0.00 | 91.2% (165/181) | N/A | 12.59 | 0.00 | 28.5 (98%/91%) |
| **M3_V4** | 200 | 0.5% | 97.0% | 0.79 | 0.437 | 2.91 | 11.69 | 16.00 | 0.20 | N/A | 96.2% (127/132) | N/A | 0.78 | 0.00 | 16.7 (73%/0%) |
| **M4_V5_Gauntlet** | 400 | 34.5% | 100.0% | 1.24 | 0.824 | 3.07 | 9.21 | 14.75 | 0.68 | 0.00 | 96.6% (535/554) | 89.40% (n=32) | 2.08 | 0.00 | 17.0 (32%/16%) |
| **M5_Forks** | 100 | 0.0% | 86.0% | 2.44 | 2.440 | 0.02 | 20.11 | 19.86 | 0.87 | 0.05 | 80.5% (70/87) | N/A | 7.79 | 0.02 | 26.7 (95%/74%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=53-0-47` | P0=53.00% vs P1=47.00% | `seat_skew=+6.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `100-0-0` | **100.00%** | [96.3, 100.0] | [100.0, 100.0] | 100.0% | 2.03 | 0.975 | 22.0 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `97-0-3` | **97.00%** | [91.5, 99.0] | [93.0, 100.0] | 100.0% | 1.88 | 0.765 | 17.8 | 81.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `100-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | +0.0 | 1.0% | 0.89 | 100.0% | 17.3 |
| 3b Rusher | `c3_t128_fork25` | 100 | `79-0-21` | **79.00%** | [71.0, 86.0] | 78.0% / 80.0% | -2.0 | 0.0% | 0.68 | 100.0% | 16.0 |

- **3a True V4 Farmers Mean WR:** `100.00%` | **3b 0-Farm V4 Rushers Mean WR:** `79.00%` | **Mean |seat_skew|:** `1.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `86-0-14` | **86.00%** | [80.0, 92.0] | -12.0 | **86.0%** (100g) | N/A (0g) | 71.0% | 1.04 | 14.5 |
| `r17_s4_jugg_macro` | 100 | `91-0-9` | **91.00%** | [85.0, 96.0] | -2.0 | **91.0%** (100g) | N/A (0g) | 8.0% | 1.07 | 15.6 |
| `r17_s2_jugg_def` | 100 | `76-0-24` | **76.00%** | [66.0, 85.0] | -4.0 | **76.0%** (100g) | N/A (0g) | 36.0% | 1.03 | 14.0 |
| `r17_s3_tempo_jugg` | 100 | `76-0-24` | **76.00%** | [67.0, 85.0] | +4.0 | **76.0%** (100g) | N/A (0g) | 23.0% | 1.83 | 23.7 |

- **M4 Mean WR:** **82.25%** (Worst: `r17_s2_jugg_def` 76.00%) | **Max |seat_skew|:** `12.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **82.25%** `329-0-71` (400g, 100.0% of M4, Wilson 95% CI [78.2, 85.7])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** N/A `0-0-0` (0g, 0.0% of M4, Wilson 95% CI N/A)

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `75-0-25` | **75.00%** | [68.0, 82.0] | +6.0 | 7.79 | 0.02 | 0.000 | 26.7 | 63.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `6.00pp`
