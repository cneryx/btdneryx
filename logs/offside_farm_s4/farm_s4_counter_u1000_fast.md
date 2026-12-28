# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u1000` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s4\farm_s4_counter\ckpt_u1000.pt`) | **Update:** `1000` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0330` (rank **21/52**, range `[-0.146, +0.050]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `139.8s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.339/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.786/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.0% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.339/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.632 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 3.786/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 96.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 95.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 90.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 68.25% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 68.59% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 72.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.0% | 100.0% | 1.34 | 0.632 | 3.79 | 7.43 | 11.29 | 0.07 | 0.00 | 82.4% (1343/1630) | 98.82% (n=328) | 2.97 | 0.00 | 18.6 (66%/20%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.01 | 0.785 | 5.20 | 6.05 | 9.25 | 0.11 | 0.00 | 82.3% (419/509) | 98.64% (n=202) | 3.27 | 0.00 | 20.3 (97%/24%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 1.47 | 0.535 | 5.10 | 7.14 | 14.79 | 0.08 | 0.00 | 91.5% (150/164) | 99.32% (n=19) | 9.09 | 0.00 | 25.1 (100%/68%) |
| **M3_V4** | 200 | 96.0% | 100.0% | 1.01 | 0.474 | 3.73 | 8.88 | 16.25 | 0.02 | N/A | 94.0% (188/200) | 99.03% (n=5) | 1.63 | 0.00 | 17.9 (88%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.8% | 100.0% | 1.13 | 0.659 | 2.78 | 7.46 | 15.31 | 0.10 | 0.00 | 77.4% (586/757) | 99.08% (n=102) | 1.96 | 0.00 | 16.5 (31%/15%) |
| **M5_Forks** | 100 | 0.0% | 87.0% | 2.45 | 2.423 | 0.13 | 20.19 | 19.86 | 0.89 | 0.06 | 94.1% (80/85) | N/A | 9.96 | 0.04 | 27.6 (96%/73%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=50-0-50` | P0=50.00% vs P1=50.00% | `seat_skew=+0.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `99-0-1` | **99.00%** | [94.5, 99.8] | [97.0, 100.0] | 100.0% | 2.03 | 0.943 | 21.8 | 98.0% |
| `R13Punisher (mode=32)` | 100 | `96-0-4` | **96.00%** | [90.2, 98.4] | [92.0, 99.0] | 100.0% | 1.99 | 0.627 | 18.9 | 96.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `95-0-5` | **95.00%** | [90.0, 99.0] | 96.0% / 94.0% | +2.0 | 95.0% | 0.99 | 100.0% | 18.4 |
| 3b Rusher | `c3_t128_fork25` | 100 | `90-0-10` | **90.00%** | [84.0, 95.0] | 90.0% / 90.0% | +0.0 | 97.0% | 1.04 | 100.0% | 17.4 |

- **3a True V4 Farmers Mean WR:** `95.00%` | **3b 0-Farm V4 Rushers Mean WR:** `90.00%` | **Mean |seat_skew|:** `1.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `79-0-21` | **79.00%** | [71.0, 87.0] | -18.0 | **79.0%** (100g) | N/A (0g) | 100.0% | 1.06 | 14.1 |
| `r17_s4_jugg_macro` | 100 | `78-0-22` | **78.00%** | [70.0, 85.0] | -8.0 | **78.0%** (100g) | N/A (0g) | 99.0% | 1.07 | 15.2 |
| `r17_s2_jugg_def` | 100 | `70-0-30` | **70.00%** | [61.0, 79.0] | +8.0 | **71.4%** (98g) | 0.0% (2g) | 100.0% | 1.00 | 13.8 |
| `r17_s3_tempo_jugg` | 100 | `46-0-54` | **46.00%** | [37.0, 55.0] | -8.0 | **46.0%** (100g) | N/A (0g) | 100.0% | 1.40 | 22.8 |

- **M4 Mean WR:** **68.25%** (Worst: `r17_s3_tempo_jugg` 46.00%) | **Max |seat_skew|:** `18.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **68.59%** `273-0-125` (398g, 99.5% of M4, Wilson 95% CI [63.9, 73.0])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 0.00% `0-0-2` (2g, 0.5% of M4, Wilson 95% CI [0.0, 65.8])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `72-0-28` | **72.00%** | [64.0, 80.0] | +0.0 | 9.96 | 0.04 | 0.000 | 27.6 | 71.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `0.00pp`
