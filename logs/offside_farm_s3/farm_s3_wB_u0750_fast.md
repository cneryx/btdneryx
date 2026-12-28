# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u750` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s3\farm_s3_wB\ckpt_u750.pt`) | **Update:** `750` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0430` (rank **23/52**, range `[-0.136, +0.047]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `148.4s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 42.67% | >= 85.0% | **FAIL** |
| M1 Max 2-0+ Plantations/g | 1.121/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.524/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`8/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 42.67% | >= 60.0% | **FAIL** |
| M1 Max 2-0+ Plantations/g | 1.121/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.609 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 3.524/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 90.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 96.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 77.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 66.12% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 67.85% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 66.5% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 42.7% | 99.8% | 1.12 | 0.609 | 3.52 | 9.86 | 13.75 | 0.28 | 0.00 | 92.8% (960/1034) | 93.99% (n=397) | 1.50 | 0.00 | 17.3 (67%/7%) |
| **M2_Bots** | 200 | 96.0% | 100.0% | 1.54 | 0.610 | 4.81 | 9.10 | 12.31 | 0.43 | 0.00 | 88.6% (302/341) | 96.64% (n=200) | 1.79 | 0.00 | 17.7 (62%/16%) |
| **M1_SelfPlay** | 100 | 66.0% | 100.0% | 1.22 | 0.407 | 4.69 | 9.70 | 15.40 | 0.11 | 0.00 | 93.0% (120/129) | 96.25% (n=67) | 2.71 | 0.00 | 19.1 (93%/6%) |
| **M3_V4** | 200 | 58.5% | 99.0% | 0.64 | 0.369 | 2.54 | 9.86 | 15.75 | 0.08 | N/A | 92.9% (78/84) | 88.59% (n=128) | 0.59 | 0.00 | 16.0 (56%/0%) |
| **M4_V5_Gauntlet** | 400 | 2.2% | 100.0% | 1.12 | 0.779 | 3.08 | 10.29 | 15.30 | 0.34 | 0.00 | 95.8% (460/480) | 98.78% (n=2) | 1.51 | 0.00 | 17.4 (68%/6%) |
| **M5_Forks** | 100 | 0.0% | 85.0% | 2.44 | 2.440 | 0.06 | 20.11 | 19.86 | 0.86 | 0.06 | 88.1% (52/59) | N/A | 9.84 | 0.03 | 27.7 (97%/71%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=45-0-55` | P0=45.00% vs P1=55.00% | `seat_skew=-10.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `98-0-2` | **98.00%** | [93.0, 99.5] | [95.0, 100.0] | 97.0% | 1.74 | 0.722 | 19.5 | 78.0% |
| `R13Punisher (mode=32)` | 100 | `90-0-10` | **90.00%** | [82.6, 94.5] | [84.0, 95.0] | 95.0% | 1.35 | 0.498 | 15.8 | 46.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `96-0-4` | **96.00%** | [92.0, 99.0] | 98.0% / 94.0% | +4.0 | 90.0% | 0.91 | 100.0% | 17.9 |
| 3b Rusher | `c3_t128_fork25` | 100 | `77-0-23` | **77.00%** | [69.0, 85.0] | 74.0% / 80.0% | -6.0 | 27.0% | 0.37 | 100.0% | 14.2 |

- **3a True V4 Farmers Mean WR:** `96.00%` | **3b 0-Farm V4 Rushers Mean WR:** `77.00%` | **Mean |seat_skew|:** `5.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `69-0-31` | **69.00%** | [61.0, 77.0] | +10.0 | **70.5%** (95g) | 40.0% (5g) | 3.0% | 1.09 | 17.0 |
| `r17_s4_jugg_macro` | 100 | `89-1-10` | **89.50%** | [83.5, 94.5] | +3.0 | **89.5%** (100g) | N/A (0g) | 0.0% | 1.08 | 18.1 |
| `r17_s2_jugg_def` | 100 | `51-0-49` | **51.00%** | [41.0, 60.0] | -2.0 | **53.9%** (89g) | 27.3% (11g) | 5.0% | 0.89 | 14.0 |
| `r17_s3_tempo_jugg` | 100 | `55-0-45` | **55.00%** | [48.0, 62.0] | -2.0 | **55.7%** (97g) | 33.3% (3g) | 1.0% | 1.44 | 20.5 |

- **M4 Mean WR:** **66.12%** (Worst: `r17_s2_jugg_def` 51.00%) | **Max |seat_skew|:** `10.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **67.85%** `258-1-122` (381g, 95.2% of M4, Wilson 95% CI [63.0, 72.3])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 31.58% `6-0-13` (19g, 4.8% of M4, Wilson 95% CI [15.4, 54.0])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `66-1-33` | **66.50%** | [56.5, 76.0] | -9.0 | 9.84 | 0.03 | 0.000 | 27.7 | 69.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `9.00pp`
