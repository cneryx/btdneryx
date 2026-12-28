# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u700` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s4\farm_s4_macro\ckpt_u700.pt`) | **Update:** `700` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0278` (rank **17/52**, range `[-0.133, +0.062]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `141.5s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.89% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.508/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.29/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 100.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`10/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.89% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.508/g | >= 1.5/g | **PASS** |
| M1 ConvRatio (anti-dummy) | 0.572 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 4.29/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 100.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 98.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 93.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 82.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 68.75% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 69.02% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 58.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.9% | 100.0% | 1.51 | 0.572 | 4.29 | 8.23 | 11.14 | 0.08 | 0.00 | 81.1% (1268/1563) | 94.97% (n=544) | 0.90 | 0.00 | 17.7 (65%/9%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.44 | 0.750 | 5.92 | 7.83 | 9.27 | 0.22 | 0.00 | 69.8% (271/388) | 93.81% (n=199) | 1.31 | 0.00 | 20.7 (96%/30%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.05 | 0.614 | 6.30 | 7.98 | 9.35 | 0.03 | 0.00 | 97.4% (222/228) | 90.20% (n=100) | 2.04 | 0.00 | 20.0 (100%/10%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.67 | 0.244 | 3.28 | 9.99 | N/A | 0.00 | N/A | 83.7% (144/172) | 99.89% (n=84) | 0.66 | 0.00 | 16.9 (68%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.8% | 100.0% | 1.32 | 0.636 | 3.48 | 7.91 | 15.20 | 0.01 | 0.00 | 81.4% (631/775) | 96.79% (n=161) | 0.52 | 0.00 | 16.1 (38%/4%) |
| **M5_Forks** | 100 | 0.0% | 89.0% | 2.46 | 2.405 | 0.28 | 20.19 | 19.90 | 0.88 | 0.05 | 68.9% (31/45) | N/A | 7.11 | 0.03 | 27.5 (97%/74%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=53-1-46` | P0=53.50% vs P1=46.50% | `seat_skew=+7.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `100-0-0` | **100.00%** | [96.3, 100.0] | [100.0, 100.0] | 100.0% | 2.94 | 0.956 | 22.9 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `98-0-2` | **98.00%** | [93.0, 99.5] | [95.0, 100.0] | 100.0% | 1.95 | 0.543 | 18.6 | 93.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `93-0-7` | **93.00%** | [88.0, 97.0] | 92.0% / 94.0% | -2.0 | 100.0% | 0.57 | 100.0% | 18.0 |
| 3b Rusher | `c3_t128_fork25` | 100 | `82-0-18` | **82.00%** | [73.0, 90.0] | 84.0% / 80.0% | +4.0 | 100.0% | 0.77 | 100.0% | 15.8 |

- **3a True V4 Farmers Mean WR:** `93.00%` | **3b 0-Farm V4 Rushers Mean WR:** `82.00%` | **Mean |seat_skew|:** `3.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `72-0-28` | **72.00%** | [64.0, 80.0] | +0.0 | **72.5%** (98g) | 50.0% (2g) | 100.0% | 1.12 | 14.8 |
| `r17_s4_jugg_macro` | 100 | `81-0-19` | **81.00%** | [74.0, 88.0] | +6.0 | **81.0%** (100g) | N/A (0g) | 100.0% | 1.30 | 16.0 |
| `r17_s2_jugg_def` | 100 | `61-0-39` | **61.00%** | [51.0, 71.0] | -10.0 | **61.6%** (99g) | 0.0% (1g) | 100.0% | 1.08 | 13.8 |
| `r17_s3_tempo_jugg` | 100 | `61-0-39` | **61.00%** | [51.0, 71.0] | +6.0 | **61.0%** (100g) | N/A (0g) | 99.0% | 1.79 | 19.8 |

- **M4 Mean WR:** **68.75%** (Worst: `r17_s2_jugg_def` 61.00%) | **Max |seat_skew|:** `10.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **69.02%** `274-0-123` (397g, 99.2% of M4, Wilson 95% CI [64.3, 73.4])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 33.33% `1-0-2` (3g, 0.8% of M4, Wilson 95% CI [6.2, 79.2])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `58-0-42` | **58.00%** | [48.0, 68.0] | -4.0 | 7.11 | 0.03 | 0.000 | 27.5 | 68.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `4.00pp`
