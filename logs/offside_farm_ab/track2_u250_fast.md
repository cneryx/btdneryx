# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u250` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm\track2_rlock20_26\ckpt_u250.pt`) | **Update:** `250` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0644` (rank **47/52**, range `[-0.118, +0.130]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `104.3s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`0/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 1.11% | >= 85.0% | **FAIL** |
| M1 Max 2-0+ Plantations/g | 0.0/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 0.0/g | >= 3.0/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 5.0% | >= 35.0% | **FAIL** |

### Fast Training-Loop Stop-Gate: **FAIL** (`0/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 1.11% | >= 60.0% | **FAIL** |
| M1 Max 2-0+ Plantations/g | 0.0/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.0 | >= 0.65 | **FAIL** |
| M1 UpgFarmP1/g | 0.0/g | >= 2.5/g | **FAIL** |
| M2 DfaRef (mode=26) WR% | 5.0% | >= 60.0% | **FAIL** |
| M2 R13Punisher (mode=32) WR% | 2.0% | >= 65.0% | **FAIL** |
| M3 vs v4_macro_v1 WR% | 2.0% | >= 55.0% | **FAIL** |
| M3 vs c3_t128_fork25 WR% | 20.5% | >= 50.0% | **FAIL** |
| M4 V5 Gauntlet Mean WR% | 24.0% | >= 45.0% | **FAIL** |
| M4 WR% \| Farmed (2-0+ >= 1) | N/A | >= 45.0% | **N/A** |
| M5 Fork vs v5_randlock WR% | 22.0% | >= 50.0% | **FAIL** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 1.1% | 1.7% | 0.00 | 0.000 | 0.00 | N/A | N/A | 0.00 | N/A | N/A (0/0) | 0.26% (n=6015) | 0.00 | 0.00 | 12.5 (5%/0%) |
| **M2_Bots** | 200 | 3.0% | 3.5% | 0.00 | 0.000 | 0.00 | N/A | N/A | 0.00 | N/A | N/A (0/0) | 0.41% (n=1478) | 0.00 | 0.00 | 13.3 (1%/0%) |
| **M1_SelfPlay** | 100 | 3.0% | 4.0% | 0.00 | 0.000 | 0.00 | N/A | N/A | N/A | N/A | N/A (0/0) | 0.21% (n=1348) | 0.00 | 0.00 | 10.5 (0%/0%) |
| **M3_V4** | 200 | 0.5% | 0.5% | 0.00 | 0.000 | 0.00 | N/A | N/A | N/A | N/A | N/A (0/0) | 0.22% (n=1791) | 0.00 | 0.00 | 11.0 (0%/0%) |
| **M4_V5_Gauntlet** | 400 | 0.0% | 0.8% | 0.00 | 0.000 | 0.00 | N/A | N/A | 0.00 | N/A | N/A (0/0) | 0.21% (n=1398) | 0.00 | 0.00 | 13.4 (11%/0%) |
| **M5_Forks** | 100 | 0.0% | 85.0% | 2.44 | 2.440 | 0.08 | 20.11 | 19.86 | 0.99 | 0.07 | 49.1% (28/57) | N/A | 1.32 | 0.01 | 23.3 (84%/62%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=49-4-47` | P0=51.00% vs P1=49.00% | `seat_skew=+2.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `5-0-95` | **5.00%** | [2.1, 11.2] | [1.0, 10.0] | 3.0% | 0.00 | 0.000 | 13.4 | 2.0% |
| `R13Punisher (mode=32)` | 100 | `2-0-98` | **2.00%** | [0.6, 7.0] | [0.0, 5.0] | 3.0% | 0.00 | 0.000 | 13.2 | 0.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `2-0-98` | **2.00%** | [0.0, 5.0] | 0.0% / 4.0% | -4.0 | 0.0% | 0.00 | 100.0% | 11.1 |
| 3b Rusher | `c3_t128_fork25` | 100 | `20-1-79` | **20.50%** | [13.0, 28.5] | 14.0% / 27.0% | -13.0 | 1.0% | 0.00 | 100.0% | 10.8 |

- **3a True V4 Farmers Mean WR:** `2.00%` | **3b 0-Farm V4 Rushers Mean WR:** `20.50%` | **Mean |seat_skew|:** `8.50pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `12-0-88` | **12.00%** | [5.0, 20.0] | +4.0 | N/A (0g) | 12.0% (100g) | 0.0% | 0.00 | 13.3 |
| `r17_s4_jugg_macro` | 100 | `9-0-91` | **9.00%** | [4.0, 15.0] | +6.0 | N/A (0g) | 9.0% (100g) | 0.0% | 0.00 | 16.1 |
| `r17_s2_jugg_def` | 100 | `7-0-93` | **7.00%** | [3.0, 12.0] | +2.0 | N/A (0g) | 7.0% (100g) | 0.0% | 0.00 | 12.8 |
| `r17_s3_tempo_jugg` | 100 | `68-0-32` | **68.00%** | [58.0, 78.0] | -4.0 | N/A (0g) | 68.0% (100g) | 0.0% | 0.00 | 11.3 |

- **M4 Mean WR:** **24.00%** (Worst: `r17_s2_jugg_def` 7.00%) | **Max |seat_skew|:** `6.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **N/A** `0-0-0` (0g, 0.0% of M4, Wilson 95% CI N/A)
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 24.00% `96-0-304` (400g, 100.0% of M4, Wilson 95% CI [20.1, 28.4])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `22-0-78` | **22.00%** | [13.0, 32.0] | -4.0 | 1.32 | 0.01 | 0.000 | 23.3 | 50.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `4.00pp`
