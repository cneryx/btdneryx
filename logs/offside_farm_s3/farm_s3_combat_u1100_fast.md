# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u1100` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s3\farm_s3_combat\ckpt_u1100.pt`) | **Update:** `1100` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0209` (rank **18/52**, range `[-0.128, +0.059]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `156.7s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.89% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.336/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.753/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 100.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`10/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.89% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.336/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.723 | >= 0.65 | **PASS** |
| M1 UpgFarmP1/g | 3.753/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 100.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 94.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 93.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 82.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 80.5% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 80.45% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 80.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.9% | 100.0% | 1.34 | 0.723 | 3.75 | 7.50 | 9.32 | 0.43 | 0.00 | 92.7% (1082/1167) | 94.09% (n=555) | 2.75 | 0.00 | 18.9 (62%/21%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 1.99 | 0.887 | 5.04 | 6.70 | 9.05 | 0.66 | 0.00 | 90.9% (359/395) | 98.14% (n=203) | 3.25 | 0.00 | 21.1 (98%/34%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.04 | 0.589 | 6.23 | 6.67 | 9.08 | 0.86 | 0.00 | 95.9% (210/219) | 97.38% (n=104) | 12.52 | 0.00 | 28.3 (100%/93%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.94 | 0.408 | 3.87 | 8.52 | 16.00 | 0.03 | N/A | 86.3% (145/168) | 90.68% (n=212) | 0.84 | 0.00 | 17.6 (76%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.8% | 100.0% | 1.03 | 0.833 | 2.44 | 7.63 | 12.58 | 0.20 | 0.00 | 95.6% (368/385) | 81.80% (n=36) | 1.00 | 0.00 | 16.1 (28%/7%) |
| **M5_Forks** | 100 | 0.0% | 86.0% | 2.44 | 1.978 | 0.49 | 20.11 | 19.86 | 0.83 | 0.05 | 90.5% (57/63) | N/A | 7.90 | 0.05 | 26.9 (99%/74%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=44-2-54` | P0=45.00% vs P1=55.00% | `seat_skew=-10.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `100-0-0` | **100.00%** | [96.3, 100.0] | [100.0, 100.0] | 100.0% | 2.01 | 0.903 | 22.8 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `94-0-6` | **94.00%** | [87.5, 97.2] | [89.0, 98.0] | 100.0% | 1.97 | 0.870 | 19.5 | 95.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `93-0-7` | **93.00%** | [88.0, 97.0] | 92.0% / 94.0% | -2.0 | 100.0% | 1.00 | 100.0% | 18.5 |
| 3b Rusher | `c3_t128_fork25` | 100 | `82-0-18` | **82.00%** | [75.0, 88.0] | 84.0% / 80.0% | +4.0 | 100.0% | 0.89 | 100.0% | 16.8 |

- **3a True V4 Farmers Mean WR:** `93.00%` | **3b 0-Farm V4 Rushers Mean WR:** `82.00%` | **Mean |seat_skew|:** `3.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `96-0-4` | **96.00%** | [92.0, 99.0] | +0.0 | **96.0%** (99g) | 100.0% (1g) | 100.0% | 1.05 | 14.6 |
| `r17_s4_jugg_macro` | 100 | `97-0-3` | **97.00%** | [93.0, 100.0] | -2.0 | **97.0%** (100g) | N/A (0g) | 100.0% | 1.02 | 14.4 |
| `r17_s2_jugg_def` | 100 | `95-0-5` | **95.00%** | [90.0, 99.0] | +6.0 | **95.0%** (100g) | N/A (0g) | 100.0% | 1.00 | 14.2 |
| `r17_s3_tempo_jugg` | 100 | `34-0-66` | **34.00%** | [25.0, 44.0] | +4.0 | **34.0%** (100g) | N/A (0g) | 99.0% | 1.04 | 21.1 |

- **M4 Mean WR:** **80.50%** (Worst: `r17_s3_tempo_jugg` 34.00%) | **Max |seat_skew|:** `6.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **80.45%** `321-0-78` (399g, 99.8% of M4, Wilson 95% CI [76.3, 84.0])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 100.00% `1-0-0` (1g, 0.2% of M4, Wilson 95% CI [20.6, 100.0])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `80-0-20` | **80.00%** | [72.0, 87.0] | -4.0 | 7.90 | 0.05 | 0.000 | 26.9 | 65.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `4.00pp`
