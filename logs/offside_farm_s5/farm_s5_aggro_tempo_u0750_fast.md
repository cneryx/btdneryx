# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u750` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s5\farm_s5_aggro_tempo\ckpt_u750.pt`) | **Update:** `750` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0481` (rank **25/52**, range `[-0.139, +0.054]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `143.7s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 94.89% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.664/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 4.779/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **PASS** (`11/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 94.89% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.664/g | >= 1.5/g | **PASS** |
| M1 ConvRatio (anti-dummy) | 0.658 | >= 0.65 | **PASS** |
| M1 UpgFarmP1/g | 4.779/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 98.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 96.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 100.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 67.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 76.62% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 76.62% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 81.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 94.9% | 100.0% | 1.66 | 0.658 | 4.78 | 8.20 | 13.65 | 0.54 | 0.00 | 92.4% (1645/1781) | 95.23% (n=479) | 2.80 | 0.00 | 18.6 (62%/23%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 2.39 | 0.762 | 6.77 | 6.04 | 10.26 | 0.81 | 0.00 | 91.0% (519/570) | 95.38% (n=213) | 4.05 | 0.00 | 21.0 (92%/44%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.21 | 0.596 | 7.11 | 6.85 | 15.58 | 0.34 | 0.00 | 92.5% (222/240) | 96.74% (n=91) | 8.40 | 0.00 | 24.8 (97%/66%) |
| **M3_V4** | 200 | 80.0% | 100.0% | 1.27 | 0.481 | 4.02 | 11.44 | 16.27 | 0.21 | N/A | 94.2% (226/240) | 94.56% (n=66) | 0.72 | 0.00 | 16.2 (64%/0%) |
| **M4_V5_Gauntlet** | 400 | 98.5% | 100.0% | 1.36 | 0.709 | 3.58 | 8.30 | 15.27 | 0.61 | 0.00 | 92.8% (678/731) | 94.07% (n=109) | 1.81 | 0.00 | 16.9 (38%/14%) |
| **M5_Forks** | 100 | 0.0% | 84.0% | 2.45 | 2.450 | 0.11 | 20.16 | 19.86 | 0.89 | 0.05 | 76.5% (62/81) | N/A | 9.59 | 0.04 | 28.2 (97%/77%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=53-0-47` | P0=53.00% vs P1=47.00% | `seat_skew=+6.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `98-0-2` | **98.00%** | [93.0, 99.5] | [95.0, 100.0] | 100.0% | 2.85 | 0.923 | 23.2 | 96.0% |
| `R13Punisher (mode=32)` | 100 | `96-0-4` | **96.00%** | [90.2, 98.4] | [92.0, 99.0] | 100.0% | 1.93 | 0.602 | 18.8 | 88.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `100-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | +0.0 | 74.0% | 1.66 | 100.0% | 18.0 |
| 3b Rusher | `c3_t128_fork25` | 100 | `67-0-33` | **67.00%** | [58.0, 76.0] | 76.0% / 58.0% | +18.0 | 86.0% | 0.88 | 100.0% | 14.5 |

- **3a True V4 Farmers Mean WR:** `100.00%` | **3b 0-Farm V4 Rushers Mean WR:** `67.00%` | **Mean |seat_skew|:** `9.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `81-0-19` | **81.00%** | [73.0, 89.0] | +10.0 | **81.0%** (100g) | N/A (0g) | 99.0% | 1.03 | 14.4 |
| `r17_s4_jugg_macro` | 100 | `81-0-19` | **81.00%** | [73.0, 88.0] | +6.0 | **81.0%** (100g) | N/A (0g) | 99.0% | 1.31 | 16.4 |
| `r17_s2_jugg_def` | 100 | `67-1-32` | **67.50%** | [56.5, 78.0] | +7.0 | **67.5%** (100g) | N/A (0g) | 98.0% | 1.03 | 13.9 |
| `r17_s3_tempo_jugg` | 100 | `77-0-23` | **77.00%** | [69.0, 85.0] | -2.0 | **77.0%** (100g) | N/A (0g) | 98.0% | 2.08 | 23.1 |

- **M4 Mean WR:** **76.62%** (Worst: `r17_s2_jugg_def` 67.50%) | **Max |seat_skew|:** `10.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **76.62%** `306-1-93` (400g, 100.0% of M4, Wilson 95% CI [72.2, 80.5])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** N/A `0-0-0` (0g, 0.0% of M4, Wilson 95% CI N/A)

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `81-0-19` | **81.00%** | [73.0, 89.0] | +6.0 | 9.59 | 0.04 | 0.000 | 28.2 | 70.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `6.00pp`
