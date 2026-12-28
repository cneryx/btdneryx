# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u250` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm\track1_ppo\ckpt_u250.pt`) | **Update:** `250` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0221` (rank **28/52**, range `[-0.059, +0.029]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `127.2s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.78% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.09/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.92/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 73.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`4/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 99.78% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.09/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.411 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 3.92/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 73.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 63.0% | >= 65.0% | **FAIL** |
| M3 vs v4_macro_v1 WR% | 27.0% | >= 55.0% | **FAIL** |
| M3 vs c3_t128_fork25 WR% | 52.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 28.0% | >= 45.0% | **FAIL** |
| M4 WR% \| Farmed (2-0+ >= 1) | 26.2% | >= 45.0% | **FAIL** |
| M5 Fork vs v5_randlock WR% | 18.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 99.8% | 100.0% | 1.09 | 0.411 | 3.92 | 8.43 | 10.85 | 0.08 | 0.00 | 69.6% (646/928) | 70.70% (n=1188) | 0.09 | 0.00 | 16.0 (48%/1%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 1.76 | 0.521 | 5.78 | 7.87 | 10.67 | 0.17 | 0.00 | 75.6% (340/450) | 49.28% (n=458) | 0.41 | 0.00 | 18.5 (78%/4%) |
| **M1_SelfPlay** | 100 | 100.0% | 100.0% | 1.31 | 0.395 | 4.58 | 7.92 | 9.00 | 0.02 | N/A | 18.8% (6/32) | 63.88% (n=183) | 0.00 | 0.00 | 17.0 (62%/0%) |
| **M3_V4** | 200 | 99.5% | 100.0% | 0.69 | 0.343 | 2.55 | 9.17 | N/A | 0.02 | N/A | 37.1% (13/35) | 88.20% (n=231) | 0.00 | 0.00 | 14.5 (30%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.8% | 100.0% | 0.90 | 0.394 | 3.51 | 8.59 | 14.70 | 0.03 | N/A | 69.8% (287/411) | 92.90% (n=316) | 0.00 | 0.00 | 15.3 (39%/0%) |
| **M5_Forks** | 100 | 0.0% | 93.0% | 2.46 | 2.223 | 0.42 | 20.17 | 19.86 | 1.01 | 0.05 | 74.0% (54/73) | N/A | 4.84 | 0.05 | 25.3 (93%/74%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=48-1-51` | P0=48.50% vs P1=51.50% | `seat_skew=-3.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `73-0-27` | **73.00%** | [63.6, 80.7] | [64.0, 81.0] | 100.0% | 1.95 | 0.541 | 20.2 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `63-0-37` | **63.00%** | [53.2, 71.8] | [54.0, 73.0] | 100.0% | 1.57 | 0.501 | 16.8 | 56.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `27-0-73` | **27.00%** | [18.0, 36.0] | 28.0% / 26.0% | +2.0 | 100.0% | 0.63 | 100.0% | 16.2 |
| 3b Rusher | `c3_t128_fork25` | 100 | `52-0-48` | **52.00%** | [43.0, 61.0] | 42.0% / 62.0% | -20.0 | 99.0% | 0.74 | 100.0% | 12.7 |

- **3a True V4 Farmers Mean WR:** `27.00%` | **3b 0-Farm V4 Rushers Mean WR:** `52.00%` | **Mean |seat_skew|:** `11.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `44-0-56` | **44.00%** | [35.0, 53.0] | -12.0 | **41.5%** (82g) | 55.6% (18g) | 100.0% | 0.85 | 14.1 |
| `r17_s4_jugg_macro` | 100 | `17-1-82` | **17.50%** | [10.5, 25.0] | -15.0 | **15.4%** (81g) | 26.3% (19g) | 100.0% | 0.86 | 17.1 |
| `r17_s2_jugg_def` | 100 | `42-1-57` | **42.50%** | [32.5, 53.0] | -5.0 | **44.9%** (78g) | 34.1% (22g) | 99.0% | 0.78 | 13.4 |
| `r17_s3_tempo_jugg` | 100 | `8-0-92` | **8.00%** | [3.0, 14.0] | +0.0 | **6.5%** (93g) | 28.6% (7g) | 100.0% | 1.12 | 16.7 |

- **M4 Mean WR:** **28.00%** (Worst: `r17_s3_tempo_jugg` 8.00%) | **Max |seat_skew|:** `15.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **26.20%** `87-1-246` (334g, 83.5% of M4, Wilson 95% CI [21.8, 31.2])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 37.12% `24-1-41` (66g, 16.5% of M4, Wilson 95% CI [26.5, 49.2])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `18-0-82` | **18.00%** | [11.0, 26.0] | +0.0 | 4.84 | 0.05 | 0.000 | 25.3 | 60.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `0.00pp`
