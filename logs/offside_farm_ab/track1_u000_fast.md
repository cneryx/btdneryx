# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `v5_farm_seed_d48` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm\v5_farm_seed_d48.pt`) | **Update:** `250` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0119` (rank **20/52**, range `[-0.060, +0.026]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `118.9s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.78% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.541/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 5.288/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 1.0% | >= 35.0% | **FAIL** |

### Fast Training-Loop Stop-Gate: **FAIL** (`3/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.78% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.541/g | >= 1.5/g | **PASS** |
| M1 ConvRatio (anti-dummy) | 0.419 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 5.288/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 1.0% | >= 60.0% | **FAIL** |
| M2 R13Punisher (mode=32) WR% | 20.0% | >= 65.0% | **FAIL** |
| M3 vs v4_macro_v1 WR% | 0.0% | >= 55.0% | **FAIL** |
| M3 vs c3_t128_fork25 WR% | 1.0% | >= 50.0% | **FAIL** |
| M4 V5 Gauntlet Mean WR% | 3.75% | >= 45.0% | **FAIL** |
| M4 WR% \| Farmed (2-0+ >= 1) | 3.01% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock WR% | 1.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.8% | 100.0% | 1.54 | 0.419 | 5.29 | 7.17 | 10.57 | 0.47 | 0.00 | 60.6% (654/1079) | 81.10% (n=1241) | 0.58 | 0.01 | 15.1 (31%/13%) |
| **M2_Bots** | 200 | 99.5% | 100.0% | 2.56 | 0.511 | 8.70 | 6.16 | 9.82 | 0.54 | 0.00 | 71.4% (330/462) | 78.03% (n=295) | 1.97 | 0.04 | 21.1 (83%/36%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.68 | 0.588 | 8.35 | 7.11 | 11.93 | 0.43 | 0.00 | 54.2% (58/107) | 84.80% (n=132) | 1.16 | 0.00 | 22.5 (100%/46%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.45 | 0.164 | 2.88 | 9.03 | 13.50 | 0.00 | N/A | 35.7% (5/14) | 85.90% (n=276) | 0.01 | 0.00 | 10.0 (4%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.8% | 100.0% | 1.29 | 0.459 | 4.02 | 7.37 | 10.45 | 0.00 | N/A | 52.6% (261/496) | 79.41% (n=538) | 0.02 | 0.00 | 12.8 (2%/0%) |
| **M5_Forks** | 100 | 0.0% | 94.0% | 2.52 | 1.977 | 1.09 | 20.34 | 19.90 | 1.11 | 0.08 | 79.5% (62/78) | N/A | 1.02 | 0.01 | 22.0 (84%/52%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=46-0-54` | P0=46.00% vs P1=54.00% | `seat_skew=-8.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `1-0-99` | **1.00%** | [0.2, 5.5] | [0.0, 3.0] | 99.0% | 3.14 | 0.595 | 25.2 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `20-0-80` | **20.00%** | [13.3, 28.9] | [13.0, 28.0] | 100.0% | 1.98 | 0.426 | 16.9 | 66.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `0-0-100` | **0.00%** | [0.0, 0.0] | 0.0% / 0.0% | +0.0 | 100.0% | 0.38 | 100.0% | 9.3 |
| 3b Rusher | `c3_t128_fork25` | 100 | `1-0-99` | **1.00%** | [0.0, 3.0] | 2.0% / 0.0% | +2.0 | 100.0% | 0.51 | 100.0% | 10.7 |

- **3a True V4 Farmers Mean WR:** `0.00%` | **3b 0-Farm V4 Rushers Mean WR:** `1.00%` | **Mean |seat_skew|:** `1.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `7-0-93` | **7.00%** | [3.0, 12.0] | -2.0 | **6.5%** (93g) | 14.3% (7g) | 99.0% | 1.35 | 12.7 |
| `r17_s4_jugg_macro` | 100 | `4-0-96` | **4.00%** | [1.0, 8.0] | -4.0 | **3.3%** (92g) | 12.5% (8g) | 100.0% | 1.24 | 12.8 |
| `r17_s2_jugg_def` | 100 | `4-0-96` | **4.00%** | [1.0, 8.0] | +0.0 | **2.2%** (90g) | 20.0% (10g) | 100.0% | 1.25 | 12.8 |
| `r17_s3_tempo_jugg` | 100 | `0-0-100` | **0.00%** | [0.0, 0.0] | +0.0 | **0.0%** (91g) | 0.0% (9g) | 100.0% | 1.34 | 13.1 |

- **M4 Mean WR:** **3.75%** (Worst: `r17_s3_tempo_jugg` 0.00%) | **Max |seat_skew|:** `4.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **3.01%** `11-0-355` (366g, 91.5% of M4, Wilson 95% CI [1.7, 5.3])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 11.76% `4-0-30` (34g, 8.5% of M4, Wilson 95% CI [4.7, 26.6])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `1-0-99` | **1.00%** | [0.0, 3.0] | +2.0 | 1.02 | 0.01 | 0.000 | 22.0 | 32.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `2.00pp`
