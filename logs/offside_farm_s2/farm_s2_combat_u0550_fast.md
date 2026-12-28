# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u550` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s2\farm_s2_combat\ckpt_u550.pt`) | **Update:** `550` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0169` (rank **25/52**, range `[-0.080, +0.038]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `139.0s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.67% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.542/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 2.871/g | >= 3.0/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 74.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.67% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.542/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.187 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 2.871/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 74.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 90.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 67.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 51.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 68.5% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 47.76% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 52.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.7% | 100.0% | 0.54 | 0.187 | 2.87 | 11.24 | 14.68 | 0.07 | 0.00 | 63.0% (634/1007) | 70.59% (n=1337) | 0.43 | 0.00 | 15.9 (51%/3%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 1.29 | 0.389 | 4.77 | 10.37 | 14.55 | 0.16 | 0.00 | 70.6% (320/453) | 73.29% (n=302) | 0.89 | 0.00 | 19.3 (89%/13%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 0.63 | 0.155 | 3.79 | 12.63 | 17.00 | 0.01 | N/A | 55.9% (100/179) | 69.15% (n=154) | 0.96 | 0.00 | 18.2 (92%/0%) |
| **M3_V4** | 200 | 99.5% | 100.0% | 0.14 | 0.072 | 1.65 | 11.25 | N/A | 0.00 | N/A | 55.8% (43/77) | 67.08% (n=304) | 0.35 | 0.00 | 14.6 (40%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.5% | 100.0% | 0.34 | 0.153 | 2.30 | 11.77 | 16.50 | 0.02 | 0.00 | 57.4% (171/298) | 71.41% (n=577) | 0.10 | 0.00 | 14.2 (28%/0%) |
| **M5_Forks** | 100 | 0.0% | 87.0% | 2.44 | 2.282 | 0.22 | 20.11 | 19.86 | 0.91 | 0.06 | 75.8% (50/66) | N/A | 11.47 | 0.01 | 28.1 (95%/72%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=45-4-51` | P0=47.00% vs P1=53.00% | `seat_skew=-6.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `74-0-26` | **74.00%** | [64.6, 81.6] | [65.0, 82.0] | 100.0% | 1.63 | 0.514 | 20.9 | 98.0% |
| `R13Punisher (mode=32)` | 100 | `90-0-10` | **90.00%** | [82.6, 94.5] | [84.0, 95.0] | 100.0% | 0.96 | 0.264 | 17.6 | 80.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `67-0-33` | **67.00%** | [57.0, 77.0] | 64.0% / 70.0% | -6.0 | 100.0% | 0.22 | 100.0% | 17.0 |
| 3b Rusher | `c3_t128_fork25` | 100 | `51-0-49` | **51.00%** | [42.0, 60.0] | 52.0% / 50.0% | +2.0 | 99.0% | 0.06 | 100.0% | 12.2 |

- **3a True V4 Farmers Mean WR:** `67.00%` | **3b 0-Farm V4 Rushers Mean WR:** `51.00%` | **Mean |seat_skew|:** `4.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `89-0-11` | **89.00%** | [83.0, 95.0] | +2.0 | **76.7%** (30g) | 94.3% (70g) | 100.0% | 0.31 | 12.9 |
| `r17_s4_jugg_macro` | 100 | `58-0-42` | **58.00%** | [47.0, 69.0] | -12.0 | **50.0%** (30g) | 61.4% (70g) | 99.0% | 0.31 | 15.3 |
| `r17_s2_jugg_def` | 100 | `83-0-17` | **83.00%** | [76.0, 89.0] | -2.0 | **69.6%** (23g) | 87.0% (77g) | 100.0% | 0.23 | 13.3 |
| `r17_s3_tempo_jugg` | 100 | `44-0-56` | **44.00%** | [34.0, 54.0] | +12.0 | **19.6%** (51g) | 69.4% (49g) | 99.0% | 0.53 | 15.3 |

- **M4 Mean WR:** **68.50%** (Worst: `r17_s3_tempo_jugg` 44.00%) | **Max |seat_skew|:** `12.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **47.76%** `64-0-70` (134g, 33.5% of M4, Wilson 95% CI [39.5, 56.2])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 78.95% `210-0-56` (266g, 66.5% of M4, Wilson 95% CI [73.7, 83.4])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `52-0-48` | **52.00%** | [42.0, 62.0] | -12.0 | 11.47 | 0.01 | 0.000 | 28.1 | 67.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `12.00pp`
