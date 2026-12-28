# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u750` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s5\farm_s5_jugg_def\ckpt_u750.pt`) | **Update:** `750` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0261` (rank **27/52**, range `[-0.074, +0.045]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `116.3s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.407/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 1.633/g | >= 3.0/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`8/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.407/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.217 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 1.633/g | >= 2.5/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 93.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 93.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 79.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 86.25% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 57.14% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 77.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 100.0% | 100.0% | 0.41 | 0.217 | 1.63 | 11.01 | 14.16 | 0.12 | 0.00 | 85.4% (369/432) | 83.37% (n=1127) | 0.71 | 0.00 | 15.0 (43%/6%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 1.53 | 0.742 | 3.92 | 10.69 | 14.16 | 0.23 | 0.00 | 85.2% (304/357) | 76.14% (n=284) | 2.19 | 0.00 | 19.8 (89%/26%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 0.27 | 0.172 | 1.59 | 11.89 | N/A | 0.03 | N/A | 76.0% (19/25) | 71.57% (n=163) | 1.04 | 0.00 | 18.8 (99%/0%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.02 | 0.013 | 0.59 | 15.25 | N/A | 0.00 | N/A | 75.0% (3/4) | 80.68% (n=255) | 0.43 | 0.00 | 15.2 (45%/0%) |
| **M4_V5_Gauntlet** | 400 | 100.0% | 100.0% | 0.07 | 0.068 | 1.02 | 11.68 | N/A | 0.00 | N/A | 93.5% (43/46) | 94.33% (n=425) | 0.02 | 0.00 | 11.4 (4%/0%) |
| **M5_Forks** | 100 | 0.0% | 84.0% | 2.45 | 2.450 | 0.09 | 20.11 | 19.90 | 0.97 | 0.05 | 74.1% (43/58) | N/A | 10.51 | 0.00 | 28.2 (90%/75%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=48-4-48` | P0=50.00% vs P1=50.00% | `seat_skew=+0.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `98-0-2` | **98.00%** | [93.0, 99.5] | [95.0, 100.0] | 100.0% | 1.95 | 0.938 | 22.1 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `93-0-7` | **93.00%** | [86.2, 96.6] | [88.0, 98.0] | 100.0% | 1.12 | 0.546 | 17.5 | 78.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `93-0-7` | **93.00%** | [88.0, 97.0] | 94.0% / 92.0% | +2.0 | 100.0% | 0.04 | 100.0% | 17.5 |
| 3b Rusher | `c3_t128_fork25` | 100 | `79-0-21` | **79.00%** | [71.0, 87.0] | 78.0% / 80.0% | -2.0 | 100.0% | 0.00 | 100.0% | 13.0 |

- **3a True V4 Farmers Mean WR:** `93.00%` | **3b 0-Farm V4 Rushers Mean WR:** `79.00%` | **Mean |seat_skew|:** `2.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `97-0-3` | **97.00%** | [93.0, 100.0] | -2.0 | **60.0%** (5g) | 99.0% (95g) | 100.0% | 0.05 | 10.5 |
| `r17_s4_jugg_macro` | 100 | `92-0-8` | **92.00%** | [87.0, 97.0] | +8.0 | **77.8%** (9g) | 93.4% (91g) | 100.0% | 0.09 | 11.6 |
| `r17_s2_jugg_def` | 100 | `80-0-20` | **80.00%** | [71.0, 88.0] | +4.0 | **66.7%** (6g) | 80.8% (94g) | 100.0% | 0.06 | 12.0 |
| `r17_s3_tempo_jugg` | 100 | `76-0-24` | **76.00%** | [68.0, 84.0] | -4.0 | **25.0%** (8g) | 80.4% (92g) | 100.0% | 0.08 | 11.8 |

- **M4 Mean WR:** **86.25%** (Worst: `r17_s3_tempo_jugg` 76.00%) | **Max |seat_skew|:** `8.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **57.14%** `16-0-12` (28g, 7.0% of M4, Wilson 95% CI [39.1, 73.5])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 88.44% `329-0-43` (372g, 93.0% of M4, Wilson 95% CI [84.8, 91.3])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `77-0-23` | **77.00%** | [68.0, 85.0] | +14.0 | 10.51 | 0.00 | 0.000 | 28.2 | 69.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `14.00pp`
