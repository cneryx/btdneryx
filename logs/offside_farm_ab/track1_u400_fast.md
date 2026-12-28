# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u400` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm\track1_ppo\ckpt_u400.pt`) | **Update:** `400` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0269` (rank **29/52**, range `[-0.061, +0.035]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `126.4s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.56% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.911/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 2.704/g | >= 3.0/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 89.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`5/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.56% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.911/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.544 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 2.704/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 89.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 41.0% | >= 65.0% | **FAIL** |
| M3 vs v4_macro_v1 WR% | 63.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 54.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 31.5% | >= 45.0% | **FAIL** |
| M4 WR% \| Farmed (2-0+ >= 1) | 30.86% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock WR% | 22.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.6% | 99.7% | 0.91 | 0.544 | 2.70 | 8.76 | 10.56 | 0.01 | 0.00 | 80.2% (503/627) | 63.84% (n=1553) | 0.03 | 0.00 | 16.2 (52%/1%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 1.52 | 0.687 | 3.96 | 8.43 | 10.54 | 0.04 | 0.00 | 78.3% (231/295) | 50.79% (n=717) | 0.15 | 0.00 | 17.6 (67%/2%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 0.97 | 0.438 | 3.10 | 7.91 | 9.00 | 0.01 | N/A | 50.0% (1/2) | 56.13% (n=333) | 0.00 | 0.00 | 17.8 (81%/0%) |
| **M3_V4** | 200 | 99.5% | 99.5% | 0.44 | 0.372 | 1.54 | 9.07 | N/A | 0.00 | N/A | 100.0% (5/5) | 93.05% (n=216) | 0.00 | 0.00 | 14.2 (20%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.2% | 99.5% | 0.82 | 0.585 | 2.56 | 9.11 | 13.50 | 0.01 | N/A | 81.8% (266/325) | 83.42% (n=287) | 0.00 | 0.00 | 16.1 (53%/0%) |
| **M5_Forks** | 100 | 0.0% | 87.0% | 2.47 | 2.470 | 0.18 | 20.21 | 19.95 | 0.94 | 0.06 | 82.7% (43/52) | N/A | 6.81 | 0.00 | 26.6 (92%/70%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=51-0-49` | P0=51.00% vs P1=49.00% | `seat_skew=+2.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `89-0-11` | **89.00%** | [81.4, 93.8] | [83.0, 95.0] | 100.0% | 1.65 | 0.727 | 19.7 | 95.0% |
| `R13Punisher (mode=32)` | 100 | `41-0-59` | **41.00%** | [31.9, 50.8] | [32.0, 51.0] | 100.0% | 1.40 | 0.647 | 15.6 | 39.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `63-0-37` | **63.00%** | [53.0, 73.0] | 60.0% / 66.0% | -6.0 | 99.0% | 0.42 | 100.0% | 15.8 |
| 3b Rusher | `c3_t128_fork25` | 100 | `54-0-46` | **54.00%** | [44.0, 64.0] | 54.0% / 54.0% | +0.0 | 100.0% | 0.46 | 100.0% | 12.6 |

- **3a True V4 Farmers Mean WR:** `63.00%` | **3b 0-Farm V4 Rushers Mean WR:** `54.00%` | **Mean |seat_skew|:** `3.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `46-0-54` | **46.00%** | [35.0, 57.0] | -12.0 | **44.6%** (83g) | 52.9% (17g) | 100.0% | 0.87 | 15.8 |
| `r17_s4_jugg_macro` | 100 | `20-0-80` | **20.00%** | [13.0, 27.0] | -12.0 | **20.8%** (77g) | 17.4% (23g) | 99.0% | 0.78 | 17.4 |
| `r17_s2_jugg_def` | 100 | `52-0-48` | **52.00%** | [43.0, 62.0] | +20.0 | **53.9%** (78g) | 45.5% (22g) | 100.0% | 0.78 | 13.8 |
| `r17_s3_tempo_jugg` | 100 | `8-0-92` | **8.00%** | [3.0, 13.0] | +4.0 | **5.8%** (86g) | 21.4% (14g) | 98.0% | 0.87 | 17.3 |

- **M4 Mean WR:** **31.50%** (Worst: `r17_s3_tempo_jugg` 8.00%) | **Max |seat_skew|:** `20.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **30.86%** `100-0-224` (324g, 81.0% of M4, Wilson 95% CI [26.1, 36.1])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 34.21% `26-0-50` (76g, 19.0% of M4, Wilson 95% CI [24.5, 45.4])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `22-0-78` | **22.00%** | [14.0, 31.0] | -8.0 | 6.81 | 0.00 | 0.000 | 26.6 | 65.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `8.00pp`
