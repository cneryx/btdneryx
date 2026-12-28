# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u850` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s3\farm_s3_combat\ckpt_u850.pt`) | **Update:** `850` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0221` (rank **19/52**, range `[-0.130, +0.055]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `147.2s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.44% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.314/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.624/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`10/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.44% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.314/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.751 | >= 0.65 | **PASS** |
| M1 UpgFarmP1/g | 3.624/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 94.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 84.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 81.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 76.25% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 76.38% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 72.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.4% | 100.0% | 1.31 | 0.751 | 3.62 | 7.46 | 9.35 | 0.56 | 0.00 | 91.2% (1009/1107) | 97.41% (n=555) | 2.20 | 0.00 | 18.2 (57%/17%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.01 | 0.901 | 5.02 | 6.22 | 9.07 | 0.81 | 0.00 | 90.3% (353/391) | 98.75% (n=200) | 3.29 | 0.00 | 21.1 (98%/34%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.00 | 0.812 | 5.62 | 6.16 | 9.44 | 1.22 | 0.00 | 96.1% (195/203) | 98.56% (n=102) | 10.53 | 0.00 | 26.3 (100%/81%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.83 | 0.356 | 3.73 | 8.67 | 14.33 | 0.00 | N/A | 77.7% (101/130) | 95.89% (n=202) | 0.62 | 0.00 | 17.0 (61%/0%) |
| **M4_V5_Gauntlet** | 400 | 98.8% | 100.0% | 1.03 | 0.859 | 2.38 | 7.92 | 11.25 | 0.07 | 0.00 | 94.0% (360/383) | 95.89% (n=51) | 0.35 | 0.00 | 15.4 (25%/1%) |
| **M5_Forks** | 100 | 0.0% | 85.0% | 2.44 | 2.163 | 0.31 | 20.11 | 19.86 | 0.86 | 0.05 | 92.7% (51/55) | N/A | 8.26 | 0.04 | 27.1 (96%/74%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=47-0-53` | P0=47.00% vs P1=53.00% | `seat_skew=-6.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `99-0-1` | **99.00%** | [94.5, 99.8] | [97.0, 100.0] | 100.0% | 2.03 | 0.903 | 23.3 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `94-0-6` | **94.00%** | [87.5, 97.2] | [89.0, 98.0] | 100.0% | 1.99 | 0.899 | 18.9 | 95.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `84-0-16` | **84.00%** | [77.0, 91.0] | 82.0% / 86.0% | -4.0 | 100.0% | 0.88 | 100.0% | 18.3 |
| 3b Rusher | `c3_t128_fork25` | 100 | `81-0-19` | **81.00%** | [73.0, 88.0] | 86.0% / 76.0% | +10.0 | 100.0% | 0.79 | 100.0% | 15.6 |

- **3a True V4 Farmers Mean WR:** `84.00%` | **3b 0-Farm V4 Rushers Mean WR:** `81.00%` | **Mean |seat_skew|:** `7.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `91-0-9` | **91.00%** | [85.0, 96.0] | +2.0 | **90.9%** (99g) | 100.0% (1g) | 99.0% | 1.12 | 14.3 |
| `r17_s4_jugg_macro` | 100 | `95-0-5` | **95.00%** | [91.0, 99.0] | -2.0 | **95.0%** (100g) | N/A (0g) | 98.0% | 1.01 | 14.1 |
| `r17_s2_jugg_def` | 100 | `96-0-4` | **96.00%** | [92.0, 99.0] | +4.0 | **96.0%** (100g) | N/A (0g) | 98.0% | 1.01 | 14.1 |
| `r17_s3_tempo_jugg` | 100 | `23-0-77` | **23.00%** | [14.0, 32.0] | -2.0 | **23.2%** (99g) | 0.0% (1g) | 100.0% | 1.00 | 19.1 |

- **M4 Mean WR:** **76.25%** (Worst: `r17_s3_tempo_jugg` 23.00%) | **Max |seat_skew|:** `4.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **76.38%** `304-0-94` (398g, 99.5% of M4, Wilson 95% CI [72.0, 80.3])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 50.00% `1-0-1` (2g, 0.5% of M4, Wilson 95% CI [9.4, 90.5])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `72-0-28` | **72.00%** | [63.0, 81.0] | +0.0 | 8.26 | 0.04 | 0.000 | 27.1 | 67.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `0.00pp`
