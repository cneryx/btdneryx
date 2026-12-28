# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u400` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s2\farm_s2_combat\ckpt_u400.pt`) | **Update:** `400` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0115` (rank **22/52**, range `[-0.079, +0.036]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `141.1s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.89% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.056/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.28/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 90.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`8/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.89% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.056/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.334 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.28/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 90.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 83.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 41.5% | >= 55.0% | **FAIL** |
| M3 vs c3_t128_fork25 WR% | 67.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 54.0% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 54.15% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 51.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.9% | 100.0% | 1.06 | 0.334 | 4.28 | 8.54 | 11.54 | 0.08 | 0.00 | 63.4% (840/1324) | 77.11% (n=1237) | 0.39 | 0.00 | 16.3 (53%/3%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 1.88 | 0.511 | 6.04 | 8.03 | 11.09 | 0.20 | 0.00 | 73.3% (340/464) | 78.32% (n=271) | 1.01 | 0.00 | 19.5 (90%/14%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 0.95 | 0.193 | 5.77 | 8.47 | 12.83 | 0.01 | N/A | 47.3% (78/165) | 74.83% (n=140) | 0.50 | 0.00 | 17.8 (89%/0%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.66 | 0.270 | 2.88 | 9.16 | N/A | 0.00 | N/A | 52.5% (84/160) | 73.84% (n=290) | 0.26 | 0.00 | 15.2 (42%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.8% | 100.0% | 0.87 | 0.313 | 3.73 | 8.61 | 14.35 | 0.03 | N/A | 63.2% (338/535) | 78.86% (n=536) | 0.11 | 0.00 | 14.9 (32%/0%) |
| **M5_Forks** | 100 | 0.0% | 85.0% | 2.44 | 2.355 | 0.19 | 20.11 | 19.86 | 0.98 | 0.06 | 73.1% (49/67) | N/A | 9.15 | 0.00 | 27.2 (93%/72%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=46-3-51` | P0=47.50% vs P1=52.50% | `seat_skew=-5.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `90-0-10` | **90.00%** | [82.6, 94.5] | [84.0, 95.0] | 100.0% | 2.12 | 0.593 | 21.4 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `83-0-17` | **83.00%** | [74.5, 89.1] | [75.0, 90.0] | 100.0% | 1.63 | 0.430 | 17.7 | 79.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `41-1-58` | **41.50%** | [33.0, 50.0] | 41.0% / 42.0% | -1.0 | 100.0% | 0.67 | 100.0% | 17.2 |
| 3b Rusher | `c3_t128_fork25` | 100 | `67-0-33` | **67.00%** | [57.0, 76.0] | 58.0% / 76.0% | -18.0 | 100.0% | 0.64 | 100.0% | 13.1 |

- **3a True V4 Farmers Mean WR:** `41.50%` | **3b 0-Farm V4 Rushers Mean WR:** `67.00%` | **Mean |seat_skew|:** `9.50pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `74-0-26` | **74.00%** | [65.0, 82.0] | +12.0 | **75.0%** (84g) | 68.8% (16g) | 100.0% | 0.89 | 13.7 |
| `r17_s4_jugg_macro` | 100 | `45-0-55` | **45.00%** | [37.0, 53.0] | +10.0 | **46.8%** (77g) | 39.1% (23g) | 99.0% | 0.79 | 15.8 |
| `r17_s2_jugg_def` | 100 | `73-0-27` | **73.00%** | [65.0, 81.0] | +10.0 | **73.8%** (80g) | 70.0% (20g) | 100.0% | 0.83 | 13.7 |
| `r17_s3_tempo_jugg` | 100 | `24-0-76` | **24.00%** | [17.0, 32.0] | -8.0 | **21.4%** (84g) | 37.5% (16g) | 100.0% | 0.98 | 16.4 |

- **M4 Mean WR:** **54.00%** (Worst: `r17_s3_tempo_jugg` 24.00%) | **Max |seat_skew|:** `12.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **54.15%** `176-0-149` (325g, 81.2% of M4, Wilson 95% CI [48.7, 59.5])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 53.33% `40-0-35` (75g, 18.8% of M4, Wilson 95% CI [42.2, 64.2])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `51-0-49` | **51.00%** | [43.0, 60.0] | +2.0 | 9.15 | 0.00 | 0.000 | 27.2 | 61.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `2.00pp`
