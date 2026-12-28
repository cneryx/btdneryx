# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `v5_farm_seed_v5` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s5\v5_farm_seed_v5.pt`) | **Update:** `350` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0062` (rank **16/52**, range `[-0.121, +0.090]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `129.8s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.33% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.616/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 5.651/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 13.0% | >= 35.0% | **FAIL** |

### Fast Training-Loop Stop-Gate: **FAIL** (`3/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.33% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.616/g | >= 1.5/g | **PASS** |
| M1 ConvRatio (anti-dummy) | 0.506 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 5.651/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 13.0% | >= 60.0% | **FAIL** |
| M2 R13Punisher (mode=32) WR% | 39.0% | >= 65.0% | **FAIL** |
| M3 vs v4_macro_v1 WR% | 0.0% | >= 55.0% | **FAIL** |
| M3 vs c3_t128_fork25 WR% | 1.0% | >= 50.0% | **FAIL** |
| M4 V5 Gauntlet Mean WR% | 11.0% | >= 45.0% | **FAIL** |
| M4 WR% \| Farmed (2-0+ >= 1) | 10.99% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock WR% | 13.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.3% | 100.0% | 1.62 | 0.506 | 5.65 | 6.11 | 9.14 | 0.96 | 0.01 | 69.2% (724/1047) | 51.06% (n=1768) | 1.34 | 0.01 | 16.9 (37%/23%) |
| **M2_Bots** | 200 | 99.0% | 100.0% | 2.42 | 0.544 | 9.51 | 5.42 | 8.11 | 0.91 | 0.00 | 69.8% (303/434) | 22.98% (n=874) | 3.77 | 0.01 | 24.2 (92%/62%) |
| **M1_SelfPlay** | 100 | 99.0% | 100.0% | 2.67 | 0.660 | 9.89 | 5.56 | 8.45 | 1.46 | 0.04 | 88.7% (55/62) | 39.41% (n=257) | 4.32 | 0.03 | 27.4 (100%/84%) |
| **M3_V4** | 200 | 99.5% | 100.0% | 0.35 | 0.137 | 2.78 | 8.08 | 14.00 | 0.04 | N/A | 91.2% (31/34) | 92.53% (n=224) | 0.03 | 0.00 | 11.7 (12%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.5% | 100.0% | 1.58 | 0.633 | 4.10 | 6.28 | 10.29 | 0.00 | 0.00 | 64.8% (335/517) | 95.21% (n=413) | 0.04 | 0.00 | 13.2 (5%/0%) |
| **M5_Forks** | 100 | 0.0% | 92.0% | 2.73 | 2.185 | 2.48 | 20.72 | 20.36 | 1.48 | 0.05 | 81.8% (27/33) | N/A | 4.20 | 0.09 | 26.4 (91%/77%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=46-1-53` | P0=46.50% vs P1=53.50% | `seat_skew=-7.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `13-0-87` | **13.00%** | [7.8, 21.0] | [7.0, 20.0] | 98.0% | 2.76 | 0.627 | 28.1 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `39-0-61` | **39.00%** | [30.0, 48.8] | [30.0, 49.0] | 100.0% | 2.09 | 0.461 | 20.2 | 84.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `0-0-100` | **0.00%** | [0.0, 0.0] | 0.0% / 0.0% | +0.0 | 100.0% | 0.52 | 100.0% | 12.1 |
| 3b Rusher | `c3_t128_fork25` | 100 | `1-0-99` | **1.00%** | [0.0, 3.0] | 2.0% / 0.0% | +2.0 | 99.0% | 0.18 | 100.0% | 11.3 |

- **3a True V4 Farmers Mean WR:** `0.00%` | **3b 0-Farm V4 Rushers Mean WR:** `1.00%` | **Mean |seat_skew|:** `1.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `17-0-83` | **17.00%** | [10.0, 25.0] | -2.0 | **17.9%** (95g) | 0.0% (5g) | 100.0% | 1.64 | 13.1 |
| `r17_s4_jugg_macro` | 100 | `10-0-90` | **10.00%** | [5.0, 16.0] | +0.0 | **10.0%** (100g) | N/A (0g) | 100.0% | 1.60 | 13.1 |
| `r17_s2_jugg_def` | 100 | `16-0-84` | **16.00%** | [10.0, 23.0] | +0.0 | **15.6%** (90g) | 20.0% (10g) | 99.0% | 1.47 | 12.8 |
| `r17_s3_tempo_jugg` | 100 | `1-0-99` | **1.00%** | [0.0, 3.0] | -2.0 | **1.0%** (97g) | 0.0% (3g) | 99.0% | 1.61 | 14.1 |

- **M4 Mean WR:** **11.00%** (Worst: `r17_s3_tempo_jugg` 1.00%) | **Max |seat_skew|:** `2.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **10.99%** `42-0-340` (382g, 95.5% of M4, Wilson 95% CI [8.2, 14.5])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 11.11% `2-0-16` (18g, 4.5% of M4, Wilson 95% CI [3.1, 32.8])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `13-0-87` | **13.00%** | [7.0, 20.0] | +2.0 | 4.20 | 0.09 | 0.000 | 26.4 | 77.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `2.00pp`
