# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u1200` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s2\farm_s1_macro\ckpt_u1200.pt`) | **Update:** `1200` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0564` (rank **36/52**, range `[-0.087, +0.032]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `132.9s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 98.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.34/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 1.334/g | >= 3.0/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 100.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`8/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 98.0% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 0.34/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.173 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 1.334/g | >= 2.5/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 100.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 98.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 99.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 82.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 77.75% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 45.0% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 55.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 98.0% | 99.9% | 0.34 | 0.173 | 1.33 | 14.10 | 16.02 | 0.02 | 0.00 | 71.3% (429/602) | 66.76% (n=1221) | 0.56 | 0.00 | 15.8 (51%/1%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 1.01 | 0.450 | 3.20 | 13.94 | 16.00 | 0.03 | 0.00 | 65.8% (246/374) | 67.01% (n=298) | 0.91 | 0.00 | 18.8 (92%/2%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 0.61 | 0.372 | 2.01 | 14.43 | 17.00 | 0.02 | N/A | 79.5% (62/78) | 70.04% (n=138) | 1.50 | 0.00 | 18.8 (97%/0%) |
| **M3_V4** | 200 | 99.5% | 99.5% | 0.11 | 0.072 | 0.66 | 14.45 | N/A | 0.01 | N/A | 79.2% (19/24) | 56.19% (n=320) | 0.67 | 0.00 | 16.5 (66%/0%) |
| **M4_V5_Gauntlet** | 400 | 95.8% | 100.0% | 0.05 | 0.035 | 0.57 | 13.85 | N/A | 0.00 | N/A | 81.0% (102/126) | 72.91% (n=465) | 0.10 | 0.00 | 13.1 (10%/0%) |
| **M5_Forks** | 100 | 0.0% | 86.0% | 2.44 | 1.930 | 0.45 | 20.11 | 19.86 | 0.88 | 0.05 | 60.0% (45/75) | N/A | 6.37 | 0.00 | 26.9 (95%/75%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=52-2-46` | P0=53.00% vs P1=47.00% | `seat_skew=+6.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `100-0-0` | **100.00%** | [96.3, 100.0] | [100.0, 100.0] | 100.0% | 1.44 | 0.654 | 19.9 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `98-0-2` | **98.00%** | [93.0, 99.5] | [95.0, 100.0] | 100.0% | 0.59 | 0.247 | 17.7 | 84.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `99-0-1` | **99.00%** | [97.0, 100.0] | 100.0% / 98.0% | +2.0 | 99.0% | 0.11 | 100.0% | 17.7 |
| 3b Rusher | `c3_t128_fork25` | 100 | `82-0-18` | **82.00%** | [75.0, 89.0] | 82.0% / 82.0% | +0.0 | 100.0% | 0.11 | 100.0% | 15.4 |

- **3a True V4 Farmers Mean WR:** `99.00%` | **3b 0-Farm V4 Rushers Mean WR:** `82.00%` | **Mean |seat_skew|:** `1.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `91-0-9` | **91.00%** | [86.0, 96.0] | +10.0 | **60.0%** (5g) | 92.6% (95g) | 98.0% | 0.05 | 12.6 |
| `r17_s4_jugg_macro` | 100 | `57-0-43` | **57.00%** | [48.0, 66.0] | +10.0 | **0.0%** (4g) | 59.4% (96g) | 92.0% | 0.04 | 14.3 |
| `r17_s2_jugg_def` | 100 | `77-0-23` | **77.00%** | [70.0, 84.0] | -2.0 | **71.4%** (7g) | 77.4% (93g) | 99.0% | 0.07 | 13.1 |
| `r17_s3_tempo_jugg` | 100 | `86-0-14` | **86.00%** | [78.0, 93.0] | +4.0 | **25.0%** (4g) | 88.5% (96g) | 94.0% | 0.04 | 12.4 |

- **M4 Mean WR:** **77.75%** (Worst: `r17_s4_jugg_macro` 57.00%) | **Max |seat_skew|:** `10.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **45.00%** `9-0-11` (20g, 5.0% of M4, Wilson 95% CI [25.8, 65.8])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 79.47% `302-0-78` (380g, 95.0% of M4, Wilson 95% CI [75.1, 83.2])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `55-0-45` | **55.00%** | [46.0, 64.0] | -6.0 | 6.37 | 0.00 | 0.000 | 26.9 | 70.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `6.00pp`
