# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u750` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s6\farm_s6_wB\ckpt_u750.pt`) | **Update:** `750` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0596` (rank **29/52**, range `[-0.135, +0.064]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `127.0s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.636/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.487/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 97.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **PASS** (`11/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.636/g | >= 1.5/g | **PASS** |
| M1 ConvRatio (anti-dummy) | 0.735 | >= 0.65 | **PASS** |
| M1 UpgFarmP1/g | 4.487/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 97.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 96.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 100.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 98.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 82.5% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 82.5% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 61.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 100.0% | 100.0% | 1.64 | 0.735 | 4.49 | 7.20 | 14.33 | 0.47 | 0.00 | 96.7% (1557/1610) | 71.79% (n=1106) | 3.25 | 0.00 | 18.8 (60%/25%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.22 | 0.695 | 5.90 | 6.19 | 12.43 | 0.60 | 0.00 | 96.8% (574/593) | 91.45% (n=223) | 4.31 | 0.00 | 21.1 (97%/38%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.78 | 0.722 | 7.76 | 6.07 | 15.24 | 0.29 | 0.00 | 97.2% (282/290) | 80.80% (n=114) | 12.88 | 0.00 | 28.6 (99%/94%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 1.38 | 0.514 | 4.90 | 8.23 | 16.47 | 0.28 | N/A | 95.0% (248/261) | 79.06% (n=139) | 0.82 | 0.00 | 17.0 (78%/0%) |
| **M4_V5_Gauntlet** | 400 | 100.0% | 100.0% | 1.19 | 0.869 | 2.75 | 7.47 | 14.51 | 0.74 | 0.00 | 97.2% (453/466) | 61.60% (n=630) | 1.52 | 0.00 | 16.0 (23%/12%) |
| **M5_Forks** | 100 | 0.0% | 87.0% | 2.44 | 2.216 | 0.23 | 20.11 | 19.86 | 0.88 | 0.06 | 94.3% (83/88) | N/A | 5.89 | 0.00 | 25.2 (95%/73%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=46-0-54` | P0=46.00% vs P1=54.00% | `seat_skew=-8.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `97-0-3` | **97.00%** | [91.5, 99.0] | [93.0, 100.0] | 100.0% | 3.06 | 0.913 | 23.9 | 99.0% |
| `R13Punisher (mode=32)` | 100 | `96-0-4` | **96.00%** | [90.2, 98.4] | [92.0, 99.0] | 100.0% | 1.38 | 0.476 | 18.4 | 95.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `100-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | +0.0 | 100.0% | 1.27 | 100.0% | 17.5 |
| 3b Rusher | `c3_t128_fork25` | 100 | `98-0-2` | **98.00%** | [95.0, 100.0] | 98.0% / 98.0% | +0.0 | 100.0% | 1.48 | 100.0% | 16.6 |

- **3a True V4 Farmers Mean WR:** `100.00%` | **3b 0-Farm V4 Rushers Mean WR:** `98.00%` | **Mean |seat_skew|:** `0.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `100-0-0` | **100.00%** | [100.0, 100.0] | +0.0 | **100.0%** (100g) | N/A (0g) | 100.0% | 1.02 | 13.9 |
| `r17_s4_jugg_macro` | 100 | `95-0-5` | **95.00%** | [91.0, 99.0] | -6.0 | **95.0%** (100g) | N/A (0g) | 100.0% | 1.00 | 14.1 |
| `r17_s2_jugg_def` | 100 | `100-0-0` | **100.00%** | [100.0, 100.0] | +0.0 | **100.0%** (100g) | N/A (0g) | 100.0% | 1.01 | 13.8 |
| `r17_s3_tempo_jugg` | 100 | `35-0-65` | **35.00%** | [25.0, 45.0] | +2.0 | **35.0%** (100g) | N/A (0g) | 100.0% | 1.72 | 22.0 |

- **M4 Mean WR:** **82.50%** (Worst: `r17_s3_tempo_jugg` 35.00%) | **Max |seat_skew|:** `6.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **82.50%** `330-0-70` (400g, 100.0% of M4, Wilson 95% CI [78.5, 85.9])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** N/A `0-0-0` (0g, 0.0% of M4, Wilson 95% CI N/A)

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `61-0-39` | **61.00%** | [51.0, 71.0] | -6.0 | 5.89 | 0.00 | 0.000 | 25.2 | 55.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `6.00pp`
