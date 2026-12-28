# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u400` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s3\farm_s3_macro\ckpt_u400.pt`) | **Update:** `400` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0284` (rank **21/52**, range `[-0.136, +0.046]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `153.0s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.459/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.046/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 97.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.459/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.563 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.046/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 97.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 91.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 87.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 74.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 69.5% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 69.42% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 72.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 100.0% | 100.0% | 1.46 | 0.563 | 4.05 | 6.93 | 9.24 | 0.02 | 0.00 | 64.8% (1072/1654) | 92.85% (n=705) | 2.52 | 0.00 | 18.5 (62%/21%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.27 | 0.789 | 5.39 | 5.32 | 8.51 | 0.05 | 0.00 | 63.0% (257/408) | 89.10% (n=229) | 3.37 | 0.00 | 21.4 (100%/40%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.41 | 0.881 | 5.17 | 5.29 | 8.37 | 0.02 | 0.00 | 84.8% (173/204) | 90.89% (n=111) | 11.22 | 0.00 | 27.0 (100%/85%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.88 | 0.305 | 4.03 | 9.26 | 14.83 | 0.00 | N/A | 78.6% (147/187) | 98.11% (n=168) | 0.97 | 0.00 | 17.3 (82%/0%) |
| **M4_V5_Gauntlet** | 400 | 100.0% | 100.0% | 1.11 | 0.499 | 3.10 | 7.20 | 12.93 | 0.00 | 0.00 | 57.9% (495/855) | 93.82% (n=197) | 0.69 | 0.00 | 15.6 (24%/6%) |
| **M5_Forks** | 100 | 0.0% | 86.0% | 2.44 | 2.407 | 0.05 | 20.11 | 19.86 | 0.87 | 0.05 | 85.1% (57/67) | N/A | 8.64 | 0.04 | 27.2 (97%/74%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=54-0-46` | P0=54.00% vs P1=46.00% | `seat_skew=+8.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `97-0-3` | **97.00%** | [91.5, 99.0] | [93.0, 100.0] | 100.0% | 2.56 | 0.972 | 24.0 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `91-0-9` | **91.00%** | [83.8, 95.2] | [85.0, 96.0] | 100.0% | 1.97 | 0.607 | 18.8 | 99.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `87-0-13` | **87.00%** | [79.0, 94.0] | 88.0% / 86.0% | +2.0 | 100.0% | 0.95 | 100.0% | 17.6 |
| 3b Rusher | `c3_t128_fork25` | 100 | `74-0-26` | **74.00%** | [66.0, 82.0] | 78.0% / 70.0% | +8.0 | 100.0% | 0.81 | 100.0% | 16.9 |

- **3a True V4 Farmers Mean WR:** `87.00%` | **3b 0-Farm V4 Rushers Mean WR:** `74.00%` | **Mean |seat_skew|:** `5.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `83-0-17` | **83.00%** | [75.0, 90.0] | +10.0 | **82.8%** (99g) | 100.0% (1g) | 100.0% | 1.12 | 14.2 |
| `r17_s4_jugg_macro` | 100 | `85-0-15` | **85.00%** | [78.0, 92.0] | -10.0 | **85.0%** (100g) | N/A (0g) | 100.0% | 1.02 | 14.1 |
| `r17_s2_jugg_def` | 100 | `80-0-20` | **80.00%** | [72.0, 87.0] | +0.0 | **80.0%** (100g) | N/A (0g) | 100.0% | 1.07 | 13.9 |
| `r17_s3_tempo_jugg` | 100 | `30-0-70` | **30.00%** | [21.0, 39.0] | +0.0 | **30.0%** (100g) | N/A (0g) | 100.0% | 1.22 | 20.3 |

- **M4 Mean WR:** **69.50%** (Worst: `r17_s3_tempo_jugg` 30.00%) | **Max |seat_skew|:** `10.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **69.42%** `277-0-122` (399g, 99.8% of M4, Wilson 95% CI [64.7, 73.7])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 100.00% `1-0-0` (1g, 0.2% of M4, Wilson 95% CI [20.6, 100.0])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `72-0-28` | **72.00%** | [64.0, 80.0] | +0.0 | 8.64 | 0.04 | 0.000 | 27.2 | 69.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `0.00pp`
