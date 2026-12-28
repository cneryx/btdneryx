# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u200` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s2\farm_s1_macro\ckpt_u200.pt`) | **Update:** `200` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0359` (rank **26/52**, range `[-0.084, +0.030]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `122.3s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.67% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.087/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.41/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 66.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`7/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.67% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.087/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.35 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.41/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 66.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 82.5% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 11.0% | >= 55.0% | **FAIL** |
| M3 vs c3_t128_fork25 WR% | 56.5% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 54.88% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 52.55% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 30.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.7% | 100.0% | 1.09 | 0.350 | 4.41 | 9.17 | 11.35 | 0.12 | 0.00 | 61.4% (773/1259) | 86.57% (n=1057) | 0.27 | 0.00 | 16.1 (47%/6%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 1.92 | 0.432 | 7.47 | 8.74 | 10.84 | 0.20 | 0.00 | 58.2% (287/493) | 83.65% (n=247) | 0.80 | 0.00 | 20.3 (96%/26%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 1.57 | 0.381 | 6.57 | 9.10 | 11.93 | 0.09 | N/A | 68.2% (144/211) | 91.20% (n=115) | 0.61 | 0.00 | 18.5 (97%/0%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.57 | 0.244 | 2.94 | 9.44 | 17.00 | 0.00 | N/A | 48.1% (51/106) | 87.12% (n=235) | 0.10 | 0.00 | 14.4 (29%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.2% | 100.0% | 0.81 | 0.355 | 3.08 | 9.36 | 12.83 | 0.03 | 0.00 | 64.8% (291/449) | 86.70% (n=460) | 0.02 | 0.00 | 14.2 (18%/0%) |
| **M5_Forks** | 100 | 0.0% | 97.0% | 2.56 | 1.419 | 2.36 | 20.57 | 20.00 | 1.03 | 0.05 | 52.3% (34/65) | N/A | 2.02 | 0.04 | 24.9 (92%/75%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=52-0-48` | P0=52.00% vs P1=48.00% | `seat_skew=+4.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `66-0-34` | **66.00%** | [56.3, 74.5] | [56.0, 75.0] | 100.0% | 2.22 | 0.494 | 22.4 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `82-1-17` | **82.50%** | [73.9, 88.7] | [75.0, 89.5] | 100.0% | 1.62 | 0.370 | 18.2 | 92.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `11-0-89` | **11.00%** | [5.0, 18.0] | 14.0% / 8.0% | +6.0 | 100.0% | 0.70 | 100.0% | 15.6 |
| 3b Rusher | `c3_t128_fork25` | 100 | `56-1-43` | **56.50%** | [47.0, 66.0] | 52.0% / 61.0% | -9.0 | 100.0% | 0.44 | 100.0% | 13.1 |

- **3a True V4 Farmers Mean WR:** `11.00%` | **3b 0-Farm V4 Rushers Mean WR:** `56.50%` | **Mean |seat_skew|:** `7.50pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `82-0-18` | **82.00%** | [75.0, 89.0] | +8.0 | **78.6%** (84g) | 100.0% (16g) | 100.0% | 0.94 | 13.4 |
| `r17_s4_jugg_macro` | 100 | `60-0-40` | **60.00%** | [51.0, 69.0] | -4.0 | **60.6%** (66g) | 58.8% (34g) | 100.0% | 0.71 | 13.8 |
| `r17_s2_jugg_def` | 100 | `67-1-32` | **67.50%** | [58.5, 76.0] | +7.0 | **69.5%** (64g) | 63.9% (36g) | 100.0% | 0.69 | 13.2 |
| `r17_s3_tempo_jugg` | 100 | `10-0-90` | **10.00%** | [5.0, 16.0] | +4.0 | **5.0%** (80g) | 30.0% (20g) | 97.0% | 0.89 | 16.4 |

- **M4 Mean WR:** **54.88%** (Worst: `r17_s3_tempo_jugg` 10.00%) | **Max |seat_skew|:** `8.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **52.55%** `154-1-139` (294g, 73.5% of M4, Wilson 95% CI [46.9, 58.2])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 61.32% `65-0-41` (106g, 26.5% of M4, Wilson 95% CI [51.8, 70.0])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `30-0-70` | **30.00%** | [21.0, 40.0] | +0.0 | 2.02 | 0.04 | 0.000 | 24.9 | 65.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `0.00pp`
