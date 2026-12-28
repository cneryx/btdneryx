# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u200` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s2\farm_s2_combat\ckpt_u200.pt`) | **Update:** `200` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0155` (rank **24/52**, range `[-0.070, +0.032]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `126.4s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.031/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.487/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 86.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`7/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.031/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.287 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.487/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 86.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 76.5% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 16.0% | >= 55.0% | **FAIL** |
| M3 vs c3_t128_fork25 WR% | 50.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 56.5% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 54.4% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 27.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 100.0% | 100.0% | 1.03 | 0.287 | 4.49 | 8.49 | 10.16 | 0.06 | 0.00 | 67.6% (959/1418) | 83.41% (n=1135) | 0.25 | 0.00 | 16.1 (51%/2%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 1.80 | 0.428 | 6.45 | 7.81 | 9.94 | 0.12 | 0.00 | 74.1% (440/594) | 84.71% (n=254) | 0.95 | 0.00 | 19.3 (93%/10%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 1.39 | 0.203 | 6.95 | 7.81 | 9.09 | 0.01 | N/A | 47.3% (89/188) | 83.07% (n=138) | 0.12 | 0.00 | 18.2 (97%/0%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.50 | 0.179 | 2.73 | 9.93 | N/A | 0.00 | N/A | 38.2% (42/110) | 83.51% (n=258) | 0.03 | 0.00 | 14.9 (40%/0%) |
| **M4_V5_Gauntlet** | 400 | 100.0% | 100.0% | 0.82 | 0.292 | 3.77 | 8.66 | 14.14 | 0.03 | 0.00 | 73.8% (388/526) | 82.77% (n=485) | 0.04 | 0.00 | 14.7 (24%/0%) |
| **M5_Forks** | 100 | 0.0% | 88.0% | 2.44 | 2.087 | 0.30 | 20.11 | 19.86 | 0.88 | 0.06 | 84.7% (61/72) | N/A | 8.18 | 0.00 | 26.4 (94%/69%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=46-0-54` | P0=46.00% vs P1=54.00% | `seat_skew=-8.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `86-0-14` | **86.00%** | [77.9, 91.5] | [79.0, 92.0] | 100.0% | 1.88 | 0.420 | 20.4 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `76-1-23` | **76.50%** | [67.3, 83.7] | [68.0, 84.5] | 100.0% | 1.73 | 0.435 | 18.2 | 86.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `16-0-84` | **16.00%** | [9.0, 23.0] | 16.0% / 16.0% | +0.0 | 100.0% | 0.46 | 100.0% | 16.8 |
| 3b Rusher | `c3_t128_fork25` | 100 | `50-0-50` | **50.00%** | [40.0, 60.0] | 52.0% / 48.0% | +4.0 | 100.0% | 0.54 | 100.0% | 13.0 |

- **3a True V4 Farmers Mean WR:** `16.00%` | **3b 0-Farm V4 Rushers Mean WR:** `50.00%` | **Mean |seat_skew|:** `2.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `76-0-24` | **76.00%** | [67.0, 85.0] | -4.0 | **80.3%** (71g) | 65.5% (29g) | 100.0% | 0.73 | 13.6 |
| `r17_s4_jugg_macro` | 100 | `58-0-42` | **58.00%** | [48.0, 68.0] | +8.0 | **52.6%** (78g) | 77.3% (22g) | 100.0% | 0.79 | 14.8 |
| `r17_s2_jugg_def` | 100 | `80-0-20` | **80.00%** | [72.0, 87.0] | -4.0 | **80.3%** (76g) | 79.2% (24g) | 100.0% | 0.78 | 13.4 |
| `r17_s3_tempo_jugg` | 100 | `12-0-88` | **12.00%** | [6.0, 18.0] | -8.0 | **9.8%** (82g) | 22.2% (18g) | 100.0% | 0.98 | 16.9 |

- **M4 Mean WR:** **56.50%** (Worst: `r17_s3_tempo_jugg` 12.00%) | **Max |seat_skew|:** `8.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **54.40%** `167-0-140` (307g, 76.8% of M4, Wilson 95% CI [48.8, 59.9])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 63.44% `59-0-34` (93g, 23.2% of M4, Wilson 95% CI [53.3, 72.5])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `27-0-73` | **27.00%** | [19.0, 35.0] | +6.0 | 8.18 | 0.00 | 0.000 | 26.4 | 64.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `6.00pp`
