# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u500` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm\track1_ppo\ckpt_u500.pt`) | **Update:** `500` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0282` (rank **29/52**, range `[-0.061, +0.038]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `124.0s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.78% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.527/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 2.414/g | >= 3.0/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 97.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`5/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.78% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.527/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.277 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 2.414/g | >= 2.5/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 97.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 97.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 73.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 68.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 25.38% | >= 45.0% | **FAIL** |
| M4 WR% \| Farmed (2-0+ >= 1) | 22.06% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock WR% | 29.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.8% | 100.0% | 0.53 | 0.277 | 2.41 | 9.41 | 14.00 | 0.01 | 0.00 | 65.0% (223/343) | 65.23% (n=1644) | 0.00 | 0.00 | 14.5 (36%/0%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 0.76 | 0.349 | 2.88 | 8.97 | 12.86 | 0.05 | 0.00 | 87.5% (35/40) | 65.14% (n=566) | 0.01 | 0.00 | 11.1 (10%/0%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 0.64 | 0.228 | 3.05 | 7.67 | N/A | 0.00 | N/A | 12.5% (1/8) | 64.81% (n=296) | 0.00 | 0.00 | 17.6 (77%/0%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.04 | 0.028 | 1.22 | 9.75 | N/A | 0.00 | N/A | 42.9% (6/14) | 67.25% (n=311) | 0.00 | 0.00 | 13.7 (11%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.5% | 100.0% | 0.62 | 0.377 | 2.62 | 10.12 | 16.67 | 0.01 | N/A | 64.4% (181/281) | 64.26% (n=471) | 0.00 | 0.00 | 15.8 (51%/0%) |
| **M5_Forks** | 100 | 0.0% | 85.0% | 2.44 | 2.425 | 0.11 | 20.11 | 19.86 | 0.91 | 0.06 | 76.8% (43/56) | N/A | 7.85 | 0.02 | 26.7 (93%/70%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=51-0-49` | P0=51.00% vs P1=49.00% | `seat_skew=+2.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `97-0-3` | **97.00%** | [91.5, 99.0] | [93.0, 100.0] | 100.0% | 0.86 | 0.392 | 11.6 | 18.0% |
| `R13Punisher (mode=32)` | 100 | `97-0-3` | **97.00%** | [91.5, 99.0] | [93.0, 100.0] | 100.0% | 0.66 | 0.306 | 10.5 | 3.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `73-0-27` | **73.00%** | [64.0, 81.0] | 68.0% / 78.0% | -10.0 | 100.0% | 0.05 | 100.0% | 14.8 |
| 3b Rusher | `c3_t128_fork25` | 100 | `68-0-32` | **68.00%** | [59.0, 77.0] | 68.0% / 68.0% | +0.0 | 100.0% | 0.03 | 100.0% | 12.5 |

- **3a True V4 Farmers Mean WR:** `73.00%` | **3b 0-Farm V4 Rushers Mean WR:** `68.00%` | **Mean |seat_skew|:** `5.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `38-0-62` | **38.00%** | [29.0, 47.0] | -8.0 | **35.9%** (53g) | 40.4% (47g) | 99.0% | 0.53 | 14.6 |
| `r17_s4_jugg_macro` | 100 | `32-1-67` | **32.50%** | [23.0, 43.0] | -1.0 | **30.8%** (60g) | 35.0% (40g) | 100.0% | 0.60 | 17.0 |
| `r17_s2_jugg_def` | 100 | `22-0-78` | **22.00%** | [13.0, 31.0] | +4.0 | **18.3%** (60g) | 27.5% (40g) | 99.0% | 0.60 | 14.7 |
| `r17_s3_tempo_jugg` | 100 | `9-0-91` | **9.00%** | [4.0, 15.0] | +2.0 | **8.1%** (74g) | 11.5% (26g) | 100.0% | 0.77 | 16.9 |

- **M4 Mean WR:** **25.38%** (Worst: `r17_s3_tempo_jugg` 9.00%) | **Max |seat_skew|:** `8.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **22.06%** `54-1-192` (247g, 61.8% of M4, Wilson 95% CI [17.3, 27.6])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 30.72% `47-0-106` (153g, 38.2% of M4, Wilson 95% CI [24.0, 38.4])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `29-0-71` | **29.00%** | [20.0, 38.0] | -2.0 | 7.85 | 0.02 | 0.000 | 26.7 | 62.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `2.00pp`
