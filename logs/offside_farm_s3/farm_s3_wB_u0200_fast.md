# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u200` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s3\farm_s3_wB\ckpt_u200.pt`) | **Update:** `200` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0356` (rank **21/52**, range `[-0.126, +0.051]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `145.2s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.309/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.622/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`9/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 100.0% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.309/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.629 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 3.622/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 99.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 97.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 98.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 85.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 82.5% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 82.5% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 67.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 100.0% | 100.0% | 1.31 | 0.629 | 3.62 | 7.14 | 9.21 | 0.15 | 0.00 | 89.0% (1183/1330) | 98.03% (n=546) | 2.20 | 0.00 | 18.3 (65%/16%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.03 | 0.839 | 4.95 | 5.51 | 8.88 | 0.28 | 0.00 | 82.1% (299/364) | 98.21% (n=204) | 3.65 | 0.00 | 21.4 (100%/36%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.03 | 0.866 | 4.61 | 5.85 | 8.99 | 0.33 | 0.00 | 95.6% (194/203) | 99.71% (n=102) | 9.13 | 0.00 | 24.6 (100%/65%) |
| **M3_V4** | 200 | 100.0% | 100.0% | 0.69 | 0.222 | 3.88 | 10.08 | 12.43 | 0.00 | N/A | 89.4% (152/170) | 97.65% (n=203) | 0.88 | 0.00 | 17.6 (88%/0%) |
| **M4_V5_Gauntlet** | 400 | 100.0% | 100.0% | 1.07 | 0.669 | 2.58 | 7.30 | 11.37 | 0.00 | 0.00 | 90.7% (538/593) | 94.53% (n=37) | 0.40 | 0.00 | 15.6 (28%/2%) |
| **M5_Forks** | 100 | 0.0% | 87.0% | 2.45 | 2.343 | 0.29 | 20.19 | 19.86 | 0.84 | 0.05 | 88.9% (64/72) | N/A | 8.37 | 0.02 | 27.4 (98%/75%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=54-0-46` | P0=54.00% vs P1=46.00% | `seat_skew=+8.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `99-0-1` | **99.00%** | [94.5, 99.8] | [97.0, 100.0] | 100.0% | 2.04 | 0.933 | 23.8 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `97-0-3` | **97.00%** | [91.5, 99.0] | [93.0, 100.0] | 100.0% | 2.02 | 0.744 | 18.9 | 100.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `98-0-2` | **98.00%** | [95.0, 100.0] | 98.0% / 98.0% | +0.0 | 100.0% | 0.87 | 100.0% | 17.9 |
| 3b Rusher | `c3_t128_fork25` | 100 | `85-0-15` | **85.00%** | [77.0, 91.0] | 88.0% / 82.0% | +6.0 | 100.0% | 0.52 | 100.0% | 17.2 |

- **3a True V4 Farmers Mean WR:** `98.00%` | **3b 0-Farm V4 Rushers Mean WR:** `85.00%` | **Mean |seat_skew|:** `3.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `99-0-1` | **99.00%** | [97.0, 100.0] | -2.0 | **99.0%** (100g) | N/A (0g) | 100.0% | 1.14 | 14.3 |
| `r17_s4_jugg_macro` | 100 | `97-0-3` | **97.00%** | [93.0, 100.0] | -2.0 | **97.0%** (100g) | N/A (0g) | 100.0% | 1.02 | 14.3 |
| `r17_s2_jugg_def` | 100 | `97-0-3` | **97.00%** | [93.0, 100.0] | -2.0 | **97.0%** (100g) | N/A (0g) | 100.0% | 1.06 | 14.4 |
| `r17_s3_tempo_jugg` | 100 | `37-0-63` | **37.00%** | [28.0, 46.0] | -14.0 | **37.0%** (100g) | N/A (0g) | 100.0% | 1.08 | 19.4 |

- **M4 Mean WR:** **82.50%** (Worst: `r17_s3_tempo_jugg` 37.00%) | **Max |seat_skew|:** `14.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **82.50%** `330-0-70` (400g, 100.0% of M4, Wilson 95% CI [78.5, 85.9])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** N/A `0-0-0` (0g, 0.0% of M4, Wilson 95% CI N/A)

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `67-0-33` | **67.00%** | [58.0, 75.0] | -10.0 | 8.37 | 0.02 | 0.000 | 27.4 | 67.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `10.00pp`
