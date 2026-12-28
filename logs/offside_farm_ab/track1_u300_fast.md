# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u300` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm\track1_ppo\ckpt_u300.pt`) | **Update:** `300` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0219` (rank **29/52**, range `[-0.061, +0.032]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `121.1s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.077/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.253/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 77.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`5/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.077/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.528 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 3.253/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 77.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 57.0% | >= 65.0% | **FAIL** |
| M3 vs v4_macro_v1 WR% | 57.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 68.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 36.25% | >= 45.0% | **FAIL** |
| M4 WR% \| Farmed (2-0+ >= 1) | 36.07% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock WR% | 29.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 100.0% | 100.0% | 1.08 | 0.528 | 3.25 | 8.50 | 11.00 | 0.06 | 0.00 | 75.8% (565/745) | 61.63% (n=1338) | 0.10 | 0.00 | 16.2 (50%/2%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 1.72 | 0.645 | 4.83 | 8.26 | 11.29 | 0.17 | 0.00 | 80.6% (270/335) | 41.79% (n=641) | 0.43 | 0.00 | 18.4 (78%/7%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 1.32 | 0.420 | 4.18 | 7.91 | 9.09 | 0.00 | N/A | 33.3% (13/39) | 51.81% (n=244) | 0.00 | 0.00 | 17.8 (77%/0%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.67 | 0.404 | 2.12 | 9.23 | N/A | 0.00 | N/A | 25.0% (4/16) | 93.96% (n=193) | 0.00 | 0.00 | 14.4 (22%/0%) |
| **M4_V5_Gauntlet** | 400 | 100.0% | 100.0% | 0.90 | 0.558 | 2.80 | 8.52 | 12.30 | 0.01 | N/A | 78.3% (278/355) | 95.77% (n=260) | 0.00 | 0.00 | 15.6 (44%/0%) |
| **M5_Forks** | 100 | 0.0% | 90.0% | 2.45 | 2.301 | 0.31 | 20.19 | 19.86 | 0.96 | 0.06 | 81.8% (54/66) | N/A | 5.20 | 0.01 | 25.4 (95%/69%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=45-1-54` | P0=45.50% vs P1=54.50% | `seat_skew=-9.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `77-0-23` | **77.00%** | [67.8, 84.2] | [69.0, 85.0] | 100.0% | 1.92 | 0.716 | 20.3 | 99.0% |
| `R13Punisher (mode=32)` | 100 | `57-0-43` | **57.00%** | [47.2, 66.3] | [47.0, 67.0] | 100.0% | 1.51 | 0.573 | 16.6 | 57.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `57-0-43` | **57.00%** | [49.0, 65.0] | 66.0% / 48.0% | +18.0 | 100.0% | 0.67 | 100.0% | 15.9 |
| 3b Rusher | `c3_t128_fork25` | 100 | `68-0-32` | **68.00%** | [58.0, 77.0] | 62.0% / 74.0% | -12.0 | 100.0% | 0.66 | 100.0% | 12.9 |

- **3a True V4 Farmers Mean WR:** `57.00%` | **3b 0-Farm V4 Rushers Mean WR:** `68.00%` | **Mean |seat_skew|:** `15.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `62-0-38` | **62.00%** | [53.0, 71.0] | +8.0 | **61.2%** (85g) | 66.7% (15g) | 100.0% | 0.93 | 14.4 |
| `r17_s4_jugg_macro` | 100 | `23-0-77` | **23.00%** | [15.0, 31.0] | -14.0 | **23.3%** (86g) | 21.4% (14g) | 100.0% | 0.91 | 17.1 |
| `r17_s2_jugg_def` | 100 | `50-0-50` | **50.00%** | [39.0, 61.0] | -16.0 | **53.2%** (79g) | 38.1% (21g) | 100.0% | 0.82 | 13.6 |
| `r17_s3_tempo_jugg` | 100 | `10-0-90` | **10.00%** | [4.0, 17.0] | -4.0 | **9.9%** (91g) | 11.1% (9g) | 100.0% | 0.95 | 17.1 |

- **M4 Mean WR:** **36.25%** (Worst: `r17_s3_tempo_jugg` 10.00%) | **Max |seat_skew|:** `16.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **36.07%** `123-0-218` (341g, 85.2% of M4, Wilson 95% CI [31.1, 41.3])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 37.29% `22-0-37` (59g, 14.8% of M4, Wilson 95% CI [26.1, 50.0])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `29-0-71` | **29.00%** | [20.0, 38.0] | +22.0 | 5.20 | 0.01 | 0.000 | 25.4 | 59.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `22.00pp`
