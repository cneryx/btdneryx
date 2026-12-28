# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u550` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s4\farm_s4_tempo\ckpt_u550.pt`) | **Update:** `550` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0265` (rank **20/52**, range `[-0.141, +0.053]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `128.7s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.11% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.533/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.358/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 95.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`10/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.11% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.533/g | >= 1.5/g | **PASS** |
| M1 ConvRatio (anti-dummy) | 0.612 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.358/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 95.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 96.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 94.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 76.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 47.0% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 47.24% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 57.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.1% | 100.0% | 1.53 | 0.612 | 4.36 | 8.18 | 11.66 | 0.02 | 0.00 | 92.3% (1533/1661) | 97.91% (n=537) | 1.86 | 0.00 | 17.9 (71%/9%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.25 | 0.782 | 5.54 | 7.34 | 9.18 | 0.06 | 0.00 | 86.4% (400/463) | 98.74% (n=203) | 2.97 | 0.00 | 20.4 (95%/28%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.12 | 0.612 | 6.41 | 7.94 | 10.59 | 0.01 | 0.00 | 99.1% (229/231) | 98.29% (n=103) | 4.88 | 0.00 | 21.1 (100%/20%) |
| **M3_V4** | 200 | 99.5% | 100.0% | 0.89 | 0.294 | 4.17 | 10.21 | 16.36 | 0.00 | N/A | 97.2% (273/281) | 97.05% (n=201) | 0.81 | 0.00 | 17.0 (79%/0%) |
| **M4_V5_Gauntlet** | 400 | 98.2% | 100.0% | 1.35 | 0.687 | 3.35 | 7.83 | 15.43 | 0.00 | 0.00 | 92.0% (631/686) | 96.82% (n=30) | 1.08 | 0.00 | 16.3 (49%/1%) |
| **M5_Forks** | 100 | 0.0% | 87.0% | 2.45 | 2.413 | 0.09 | 20.16 | 19.86 | 0.87 | 0.05 | 87.5% (70/80) | N/A | 9.87 | 0.05 | 27.8 (97%/74%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=47-0-53` | P0=47.00% vs P1=53.00% | `seat_skew=-6.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `95-0-5` | **95.00%** | [88.8, 97.8] | [90.0, 99.0] | 100.0% | 2.52 | 0.931 | 22.8 | 99.0% |
| `R13Punisher (mode=32)` | 100 | `96-0-4` | **96.00%** | [90.2, 98.4] | [92.0, 99.0] | 100.0% | 1.98 | 0.634 | 17.9 | 91.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `94-0-6` | **94.00%** | [89.0, 98.0] | 94.0% / 94.0% | +0.0 | 100.0% | 0.93 | 100.0% | 17.8 |
| 3b Rusher | `c3_t128_fork25` | 100 | `76-0-24` | **76.00%** | [67.0, 84.0] | 78.0% / 74.0% | +4.0 | 99.0% | 0.84 | 100.0% | 16.2 |

- **3a True V4 Farmers Mean WR:** `94.00%` | **3b 0-Farm V4 Rushers Mean WR:** `76.00%` | **Mean |seat_skew|:** `2.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `58-0-42` | **58.00%** | [49.0, 67.0] | -12.0 | **58.0%** (100g) | N/A (0g) | 98.0% | 1.21 | 15.1 |
| `r17_s4_jugg_macro` | 100 | `84-0-16` | **84.00%** | [76.0, 91.0] | +8.0 | **85.7%** (98g) | 0.0% (2g) | 97.0% | 1.32 | 17.4 |
| `r17_s2_jugg_def` | 100 | `23-0-77` | **23.00%** | [15.0, 31.0] | +14.0 | **23.0%** (100g) | N/A (0g) | 100.0% | 1.05 | 13.5 |
| `r17_s3_tempo_jugg` | 100 | `23-0-77` | **23.00%** | [15.0, 32.0] | -2.0 | **23.0%** (100g) | N/A (0g) | 98.0% | 1.83 | 19.2 |

- **M4 Mean WR:** **47.00%** (Worst: `r17_s2_jugg_def` 23.00%) | **Max |seat_skew|:** `14.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **47.24%** `188-0-210` (398g, 99.5% of M4, Wilson 95% CI [42.4, 52.1])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 0.00% `0-0-2` (2g, 0.5% of M4, Wilson 95% CI [0.0, 65.8])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `57-0-43` | **57.00%** | [46.0, 67.0] | +2.0 | 9.87 | 0.05 | 0.000 | 27.8 | 72.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `2.00pp`
