# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `v5_farm_seed_v2` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s2\v5_farm_seed_v2.pt`) | **Update:** `250` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0332` (rank **25/52**, range `[-0.083, +0.034]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `126.3s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`2/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.11% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.398/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 5.344/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 4.0% | >= 35.0% | **FAIL** |

### Fast Training-Loop Stop-Gate: **FAIL** (`2/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.11% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.398/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.395 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 5.344/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 4.0% | >= 60.0% | **FAIL** |
| M2 R13Punisher (mode=32) WR% | 18.0% | >= 65.0% | **FAIL** |
| M3 vs v4_macro_v1 WR% | 0.0% | >= 55.0% | **FAIL** |
| M3 vs c3_t128_fork25 WR% | 2.0% | >= 50.0% | **FAIL** |
| M4 V5 Gauntlet Mean WR% | 6.0% | >= 45.0% | **FAIL** |
| M4 WR% \| Farmed (2-0+ >= 1) | 6.59% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock WR% | 10.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.1% | 99.9% | 1.40 | 0.395 | 5.34 | 7.44 | 11.07 | 0.54 | 0.00 | 54.9% (502/915) | 80.52% (n=1218) | 0.46 | 0.00 | 15.5 (37%/10%) |
| **M2_Bots** | 200 | 99.0% | 100.0% | 2.38 | 0.490 | 9.38 | 6.98 | 10.15 | 0.67 | 0.00 | 67.8% (248/366) | 81.65% (n=281) | 1.73 | 0.01 | 21.3 (86%/35%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 2.50 | 0.604 | 8.33 | 7.11 | 11.39 | 0.63 | 0.00 | 44.6% (29/65) | 89.60% (n=121) | 0.57 | 0.00 | 20.9 (100%/22%) |
| **M3_V4** | 200 | 99.0% | 99.5% | 0.53 | 0.180 | 3.23 | 9.07 | 16.50 | 0.11 | N/A | 63.2% (24/38) | 80.28% (n=270) | 0.03 | 0.00 | 11.7 (18%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.0% | 100.0% | 1.07 | 0.403 | 3.63 | 7.38 | 12.13 | 0.00 | N/A | 45.1% (201/446) | 78.04% (n=546) | 0.01 | 0.00 | 13.2 (7%/0%) |
| **M5_Forks** | 100 | 0.0% | 91.0% | 2.87 | 2.287 | 2.34 | 20.39 | 20.21 | 1.51 | 0.07 | 78.1% (25/32) | N/A | 1.84 | 0.02 | 24.2 (90%/61%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=53-0-47` | P0=53.00% vs P1=47.00% | `seat_skew=+6.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `4-0-96` | **4.00%** | [1.6, 9.8] | [1.0, 8.0] | 99.0% | 2.75 | 0.535 | 25.2 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `18-0-82` | **18.00%** | [11.7, 26.7] | [11.0, 26.0] | 99.0% | 2.00 | 0.446 | 17.4 | 73.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `0-0-100` | **0.00%** | [0.0, 0.0] | 0.0% / 0.0% | +0.0 | 100.0% | 0.65 | 100.0% | 12.0 |
| 3b Rusher | `c3_t128_fork25` | 100 | `2-0-98` | **2.00%** | [0.0, 5.0] | 4.0% / 0.0% | +4.0 | 98.0% | 0.41 | 100.0% | 11.4 |

- **3a True V4 Farmers Mean WR:** `0.00%` | **3b 0-Farm V4 Rushers Mean WR:** `2.00%` | **Mean |seat_skew|:** `2.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `12-0-88` | **12.00%** | [6.0, 19.0] | +4.0 | **12.5%** (88g) | 8.3% (12g) | 99.0% | 1.13 | 13.2 |
| `r17_s4_jugg_macro` | 100 | `6-0-94` | **6.00%** | [2.0, 11.0] | +8.0 | **7.1%** (84g) | 0.0% (16g) | 99.0% | 1.05 | 13.0 |
| `r17_s2_jugg_def` | 100 | `5-0-95` | **5.00%** | [1.0, 9.0] | -10.0 | **6.7%** (75g) | 0.0% (25g) | 99.0% | 0.93 | 12.5 |
| `r17_s3_tempo_jugg` | 100 | `1-0-99` | **1.00%** | [0.0, 3.0] | +2.0 | **0.0%** (87g) | 7.7% (13g) | 99.0% | 1.16 | 14.1 |

- **M4 Mean WR:** **6.00%** (Worst: `r17_s3_tempo_jugg` 1.00%) | **Max |seat_skew|:** `10.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **6.59%** `22-0-312` (334g, 83.5% of M4, Wilson 95% CI [4.4, 9.8])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 3.03% `2-0-64` (66g, 16.5% of M4, Wilson 95% CI [0.8, 10.4])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `10-0-90` | **10.00%** | [4.0, 17.0] | +4.0 | 1.84 | 0.02 | 0.000 | 24.2 | 59.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `4.00pp`
