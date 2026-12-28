# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u400` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s2\farm_s1_macro\ckpt_u400.pt`) | **Update:** `400` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0361` (rank **28/52**, range `[-0.085, +0.030]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `115.7s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.78% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.76/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.107/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 62.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`6/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.78% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.76/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.207 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.107/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 62.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 79.5% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 36.0% | >= 55.0% | **FAIL** |
| M3 vs c3_t128_fork25 WR% | 48.0% | >= 50.0% | **FAIL** |
| M4 V5 Gauntlet Mean WR% | 69.75% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 74.0% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 39.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.8% | 100.0% | 0.76 | 0.207 | 4.11 | 8.41 | 10.15 | 0.09 | 0.00 | 56.9% (623/1095) | 85.22% (n=1130) | 0.43 | 0.00 | 15.7 (45%/5%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 1.95 | 0.355 | 9.01 | 8.13 | 10.22 | 0.19 | 0.00 | 54.0% (358/663) | 79.25% (n=285) | 1.18 | 0.00 | 20.3 (94%/24%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 1.06 | 0.217 | 5.93 | 8.19 | 9.64 | 0.01 | N/A | 49.1% (78/159) | 93.87% (n=115) | 0.76 | 0.00 | 18.6 (96%/0%) |
| **M3_V4** | 200 | 99.5% | 100.0% | 0.18 | 0.096 | 1.87 | 9.27 | N/A | 0.00 | N/A | 68.1% (47/69) | 89.67% (n=235) | 0.32 | 0.00 | 14.8 (39%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.8% | 100.0% | 0.38 | 0.185 | 2.32 | 8.68 | 11.00 | 0.00 | N/A | 68.6% (140/204) | 84.54% (n=495) | 0.02 | 0.00 | 13.2 (11%/0%) |
| **M5_Forks** | 100 | 0.0% | 93.0% | 2.44 | 1.170 | 2.21 | 20.11 | 19.86 | 0.98 | 0.06 | 53.5% (54/101) | N/A | 1.48 | 0.00 | 23.9 (95%/72%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=40-0-60` | P0=40.00% vs P1=60.00% | `seat_skew=-20.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `62-0-38` | **62.00%** | [52.2, 70.9] | [52.0, 71.0] | 100.0% | 2.07 | 0.309 | 22.3 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `79-1-20` | **79.50%** | [70.6, 86.2] | [71.5, 87.0] | 100.0% | 1.82 | 0.400 | 18.3 | 89.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `36-0-64` | **36.00%** | [28.0, 45.0] | 48.0% / 24.0% | +24.0 | 100.0% | 0.29 | 100.0% | 16.9 |
| 3b Rusher | `c3_t128_fork25` | 100 | `48-0-52` | **48.00%** | [39.0, 57.0] | 40.0% / 56.0% | -16.0 | 99.0% | 0.08 | 100.0% | 12.7 |

- **3a True V4 Farmers Mean WR:** `36.00%` | **3b 0-Farm V4 Rushers Mean WR:** `48.00%` | **Mean |seat_skew|:** `20.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `88-0-12` | **88.00%** | [80.0, 95.0] | -8.0 | **88.0%** (50g) | 88.0% (50g) | 100.0% | 0.50 | 12.4 |
| `r17_s4_jugg_macro` | 100 | `65-0-35` | **65.00%** | [56.0, 74.0] | +6.0 | **78.1%** (32g) | 58.8% (68g) | 100.0% | 0.32 | 13.9 |
| `r17_s2_jugg_def` | 100 | `77-0-23` | **77.00%** | [69.0, 85.0] | +6.0 | **82.0%** (39g) | 73.8% (61g) | 99.0% | 0.41 | 12.6 |
| `r17_s3_tempo_jugg` | 100 | `49-0-51` | **49.00%** | [39.0, 60.0] | -2.0 | **34.5%** (29g) | 54.9% (71g) | 100.0% | 0.29 | 13.9 |

- **M4 Mean WR:** **69.75%** (Worst: `r17_s3_tempo_jugg` 49.00%) | **Max |seat_skew|:** `8.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **74.00%** `111-0-39` (150g, 37.5% of M4, Wilson 95% CI [66.4, 80.4])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 67.20% `168-0-82` (250g, 62.5% of M4, Wilson 95% CI [61.2, 72.7])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `39-0-61` | **39.00%** | [29.0, 49.0] | +10.0 | 1.48 | 0.00 | 0.000 | 23.9 | 56.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `10.00pp`
