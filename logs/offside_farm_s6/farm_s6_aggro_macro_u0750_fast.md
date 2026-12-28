# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u750` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s6\farm_s6_aggro_macro\ckpt_u750.pt`) | **Update:** `750` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0542` (rank **27/52**, range `[-0.143, +0.057]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `132.9s`

## Acceptance Gate Verdict

### Seed Gate: **PASS** (`4/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 95.67% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.799/g | >= 1.7/g | **PASS** |
| M1 UpgFarmP1/g | 5.258/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`10/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 95.67% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.799/g | >= 1.5/g | **PASS** |
| M1 ConvRatio (anti-dummy) | 0.607 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 5.258/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 96.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 99.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 95.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 93.25% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 93.25% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 70.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 95.7% | 100.0% | 1.80 | 0.607 | 5.26 | 7.40 | 13.44 | 0.49 | 0.00 | 92.2% (2049/2222) | 88.96% (n=477) | 3.18 | 0.00 | 18.8 (65%/23%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.50 | 0.669 | 7.67 | 6.04 | 10.13 | 0.87 | 0.00 | 93.3% (612/656) | 90.60% (n=223) | 4.20 | 0.00 | 20.8 (96%/38%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.53 | 0.671 | 7.44 | 6.05 | 15.29 | 0.30 | 0.00 | 96.6% (253/262) | 92.35% (n=112) | 10.78 | 0.00 | 26.8 (98%/76%) |
| **M3_V4** | 200 | 88.0% | 100.0% | 1.49 | 0.533 | 5.05 | 9.08 | 16.45 | 0.07 | N/A | 95.4% (312/327) | 82.98% (n=16) | 0.86 | 0.00 | 17.1 (84%/0%) |
| **M4_V5_Gauntlet** | 400 | 96.2% | 100.0% | 1.42 | 0.597 | 3.61 | 7.58 | 14.85 | 0.63 | 0.00 | 89.2% (872/977) | 83.82% (n=126) | 1.93 | 0.00 | 16.7 (32%/14%) |
| **M5_Forks** | 100 | 0.0% | 89.0% | 2.45 | 2.133 | 0.42 | 20.23 | 19.86 | 0.89 | 0.05 | 93.9% (92/98) | N/A | 6.65 | 0.00 | 26.1 (96%/75%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=55-0-45` | P0=55.00% vs P1=45.00% | `seat_skew=+10.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `99-0-1` | **99.00%** | [94.5, 99.8] | [97.0, 100.0] | 100.0% | 3.04 | 0.819 | 23.5 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `96-0-4` | **96.00%** | [90.2, 98.4] | [92.0, 99.0] | 100.0% | 1.95 | 0.520 | 18.2 | 91.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `99-0-1` | **99.00%** | [97.0, 100.0] | 100.0% / 98.0% | +2.0 | 93.0% | 1.60 | 100.0% | 16.9 |
| 3b Rusher | `c3_t128_fork25` | 100 | `95-0-5` | **95.00%** | [90.0, 99.0] | 96.0% / 94.0% | +2.0 | 83.0% | 1.38 | 100.0% | 17.3 |

- **3a True V4 Farmers Mean WR:** `99.00%` | **3b 0-Farm V4 Rushers Mean WR:** `95.00%` | **Mean |seat_skew|:** `2.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `96-0-4` | **96.00%** | [92.0, 99.0] | +0.0 | **96.0%** (100g) | N/A (0g) | 99.0% | 1.02 | 14.3 |
| `r17_s4_jugg_macro` | 100 | `99-0-1` | **99.00%** | [97.0, 100.0] | +2.0 | **99.0%** (100g) | N/A (0g) | 93.0% | 1.20 | 15.3 |
| `r17_s2_jugg_def` | 100 | `94-0-6` | **94.00%** | [89.0, 98.0] | +8.0 | **94.0%** (100g) | N/A (0g) | 99.0% | 1.01 | 13.9 |
| `r17_s3_tempo_jugg` | 100 | `84-0-16` | **84.00%** | [76.0, 91.0] | +4.0 | **84.0%** (100g) | N/A (0g) | 94.0% | 2.46 | 23.4 |

- **M4 Mean WR:** **93.25%** (Worst: `r17_s3_tempo_jugg` 84.00%) | **Max |seat_skew|:** `8.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **93.25%** `373-0-27` (400g, 100.0% of M4, Wilson 95% CI [90.4, 95.3])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** N/A `0-0-0` (0g, 0.0% of M4, Wilson 95% CI N/A)

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `70-0-30` | **70.00%** | [60.0, 80.0] | -8.0 | 6.65 | 0.00 | 0.000 | 26.1 | 65.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `8.00pp`
