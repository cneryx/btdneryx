# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u400` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s3\farm_s3_macro_foundation\ckpt_u400.pt`) | **Update:** `400` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0255` (rank **19/52**, range `[-0.144, +0.044]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `132.4s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.89% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.543/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.281/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 93.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`7/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.89% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.543/g | >= 1.5/g | **PASS** |
| M1 ConvRatio (anti-dummy) | 0.561 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.281/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 93.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 85.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 34.0% | >= 55.0% | **FAIL** |
| M3 vs c3_t128_fork25 WR% | 39.0% | >= 50.0% | **FAIL** |
| M4 V5 Gauntlet Mean WR% | 47.5% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 47.59% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 41.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.9% | 100.0% | 1.54 | 0.561 | 4.28 | 6.88 | 9.16 | 0.03 | 0.00 | 62.1% (774/1246) | 65.65% (n=1249) | 1.44 | 0.00 | 17.1 (50%/12%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.42 | 0.763 | 5.99 | 5.14 | 8.09 | 0.06 | 0.00 | 65.7% (258/393) | 39.95% (n=505) | 3.12 | 0.00 | 21.9 (100%/36%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.33 | 0.866 | 5.12 | 5.24 | 8.34 | 0.02 | 0.00 | 87.5% (112/128) | 51.56% (n=196) | 5.70 | 0.00 | 22.4 (99%/32%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.62 | 0.237 | 3.17 | 9.42 | 12.00 | 0.00 | N/A | 67.1% (49/73) | 94.84% (n=216) | 0.38 | 0.00 | 14.8 (41%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.8% | 100.0% | 1.37 | 0.545 | 3.77 | 7.43 | 11.01 | 0.00 | 0.00 | 54.5% (355/652) | 94.06% (n=332) | 0.08 | 0.00 | 14.5 (18%/0%) |
| **M5_Forks** | 100 | 0.0% | 87.0% | 2.46 | 2.445 | 0.25 | 20.17 | 19.90 | 0.92 | 0.05 | 89.8% (53/59) | N/A | 7.52 | 0.07 | 26.7 (95%/74%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=44-0-56` | P0=44.00% vs P1=56.00% | `seat_skew=-12.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `93-0-7` | **93.00%** | [86.2, 96.6] | [88.0, 98.0] | 100.0% | 2.72 | 0.917 | 24.5 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `85-0-15` | **85.00%** | [76.7, 90.7] | [78.0, 91.0] | 100.0% | 2.13 | 0.609 | 19.3 | 100.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `34-0-66` | **34.00%** | [26.0, 42.0] | 36.0% / 32.0% | +4.0 | 100.0% | 0.70 | 100.0% | 15.9 |
| 3b Rusher | `c3_t128_fork25` | 100 | `39-0-61` | **39.00%** | [29.0, 49.0] | 36.0% / 42.0% | -6.0 | 100.0% | 0.54 | 100.0% | 13.8 |

- **3a True V4 Farmers Mean WR:** `34.00%` | **3b 0-Farm V4 Rushers Mean WR:** `39.00%` | **Mean |seat_skew|:** `5.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `61-0-39` | **61.00%** | [50.0, 72.0] | +14.0 | **61.0%** (100g) | N/A (0g) | 100.0% | 1.59 | 13.6 |
| `r17_s4_jugg_macro` | 100 | `56-0-44` | **56.00%** | [46.0, 66.0] | +8.0 | **55.7%** (97g) | 66.7% (3g) | 99.0% | 1.17 | 13.6 |
| `r17_s2_jugg_def` | 100 | `45-0-55` | **45.00%** | [35.0, 55.0] | +30.0 | **45.0%** (100g) | N/A (0g) | 100.0% | 1.41 | 13.6 |
| `r17_s3_tempo_jugg` | 100 | `28-0-72` | **28.00%** | [20.0, 36.0] | +4.0 | **28.6%** (98g) | 0.0% (2g) | 100.0% | 1.30 | 17.2 |

- **M4 Mean WR:** **47.50%** (Worst: `r17_s3_tempo_jugg` 28.00%) | **Max |seat_skew|:** `30.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **47.59%** `188-0-207` (395g, 98.8% of M4, Wilson 95% CI [42.7, 52.5])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 40.00% `2-0-3` (5g, 1.2% of M4, Wilson 95% CI [11.8, 76.9])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `41-0-59` | **41.00%** | [32.0, 50.0] | -6.0 | 7.52 | 0.07 | 0.000 | 26.7 | 70.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `6.00pp`
