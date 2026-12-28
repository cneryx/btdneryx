# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u250` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s5\farm_s5_jugg_def\ckpt_u250.pt`) | **Update:** `250` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0243` (rank **27/52**, range `[-0.075, +0.043]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `122.9s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.78% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.38/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 1.488/g | >= 3.0/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 91.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`7/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.78% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.38/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.242 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 1.488/g | >= 2.5/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 91.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 84.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 83.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 58.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 68.5% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 42.21% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock WR% | 76.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.8% | 99.8% | 0.38 | 0.242 | 1.49 | 11.34 | 14.68 | 0.11 | 0.00 | 86.7% (373/430) | 64.31% (n=1392) | 0.71 | 0.00 | 15.3 (46%/6%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 1.26 | 0.680 | 3.42 | 11.12 | 14.68 | 0.28 | 0.00 | 86.1% (284/330) | 72.54% (n=277) | 2.17 | 0.00 | 19.4 (85%/26%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 0.09 | 0.058 | 0.89 | 13.78 | N/A | 0.00 | N/A | 88.2% (15/17) | 54.12% (n=186) | 0.92 | 0.00 | 18.5 (95%/0%) |
| **M3_V4** | 200 | 99.5% | 99.5% | 0.01 | 0.007 | 0.55 | 18.00 | N/A | 0.00 | N/A | 50.0% (2/4) | 46.37% (n=414) | 0.43 | 0.00 | 14.5 (44%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.8% | 99.8% | 0.19 | 0.188 | 1.15 | 11.27 | N/A | 0.00 | N/A | 91.1% (72/79) | 77.98% (n=515) | 0.06 | 0.00 | 12.7 (15%/0%) |
| **M5_Forks** | 100 | 0.0% | 84.0% | 2.44 | 2.440 | 0.14 | 20.11 | 19.86 | 0.96 | 0.06 | 71.7% (43/60) | N/A | 13.14 | 0.00 | 28.1 (92%/73%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=51-1-48` | P0=51.50% vs P1=48.50% | `seat_skew=+3.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `91-0-9` | **91.00%** | [83.8, 95.2] | [85.0, 96.0] | 100.0% | 1.71 | 0.927 | 22.0 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `84-0-16` | **84.00%** | [75.6, 89.9] | [77.0, 91.0] | 100.0% | 0.82 | 0.433 | 16.9 | 70.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `83-0-17` | **83.00%** | [76.0, 90.0] | 88.0% / 78.0% | +10.0 | 100.0% | 0.03 | 100.0% | 17.3 |
| 3b Rusher | `c3_t128_fork25` | 100 | `58-0-42` | **58.00%** | [49.0, 67.0] | 56.0% / 60.0% | -4.0 | 99.0% | 0.00 | 100.0% | 11.8 |

- **3a True V4 Farmers Mean WR:** `83.00%` | **3b 0-Farm V4 Rushers Mean WR:** `58.00%` | **Mean |seat_skew|:** `7.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `85-0-15` | **85.00%** | [79.0, 91.0] | -10.0 | **66.7%** (12g) | 87.5% (88g) | 100.0% | 0.12 | 11.6 |
| `r17_s4_jugg_macro` | 100 | `71-1-28` | **71.50%** | [62.5, 80.0] | +7.0 | **58.3%** (18g) | 74.4% (82g) | 99.0% | 0.18 | 13.6 |
| `r17_s2_jugg_def` | 100 | `47-1-52` | **47.50%** | [38.0, 57.0] | +9.0 | **31.0%** (29g) | 54.2% (71g) | 100.0% | 0.29 | 12.6 |
| `r17_s3_tempo_jugg` | 100 | `70-0-30` | **70.00%** | [61.0, 79.0] | +8.0 | **27.8%** (18g) | 79.3% (82g) | 100.0% | 0.18 | 13.1 |

- **M4 Mean WR:** **68.50%** (Worst: `r17_s2_jugg_def` 47.50%) | **Max |seat_skew|:** `10.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **42.21%** `32-1-44` (77g, 19.2% of M4, Wilson 95% CI [31.8, 53.4])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 74.77% `241-1-81` (323g, 80.8% of M4, Wilson 95% CI [69.8, 79.2])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `76-0-24` | **76.00%** | [68.0, 84.0] | +0.0 | 13.14 | 0.00 | 0.000 | 28.1 | 63.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `0.00pp`
