# Offside-Only Farming Acceptance Report (`tier=fast`)

- **Checkpoint:** `ckpt_u250` (`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_offside_farm_s5\farm_s5_wB\ckpt_u250.pt`) | **Update:** `250` | **Arch:** `oracle_ptr` | `obs_dim=1102` (`ep_locked=False`) | `map_summary_dim=48` | `wait1_only=True` | `disable_reserve=True`
- **PlaceFarm Bias:** `actor_type.bias[4]=-0.0569` (rank **32/52**, range `[-0.139, +0.052]`)
- **Env & Provenance:** `map=offside.toml` | `sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `device=cuda` (`torch.bfloat16`)
- **Eval Config:** `sim2real=True` | `greedy=False` (T=1.0) | `seed=180001` | `boot_resamples=5000` | `games_override=None` | **Elapsed:** `133.7s`

## Acceptance Gate Verdict

### Seed Gate: **FAIL** (`3/4` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 95.44% | >= 85.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.231/g | >= 1.7/g | **FAIL** |
| M1 UpgFarmP1/g | 3.211/g | >= 3.0/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 100.0% | >= 35.0% | **PASS** |

### Fast Training-Loop Stop-Gate: **FAIL** (`10/11` passed)

| Gate | Actual | Target | Status |
| :--- | ---: | ---: | :---: |
| M1 EarlyFarm% (<=R5) | 95.44% | >= 60.0% | **PASS** |
| M1 Max 2-0+ Plantations/g | 1.231/g | >= 1.5/g | **FAIL** |
| M1 ConvRatio (anti-dummy) | 0.743 | >= 0.65 | **PASS** |
| M1 UpgFarmP1/g | 3.211/g | >= 2.5/g | **PASS** |
| M2 DfaRef (mode=26) WR% | 100.0% | >= 60.0% | **PASS** |
| M2 R13Punisher (mode=32) WR% | 96.0% | >= 65.0% | **PASS** |
| M3 vs v4_macro_v1 WR% | 96.0% | >= 55.0% | **PASS** |
| M3 vs c3_t128_fork25 WR% | 88.0% | >= 50.0% | **PASS** |
| M4 V5 Gauntlet Mean WR% | 74.5% | >= 45.0% | **PASS** |
| M4 WR% \| Farmed (2-0+ >= 1) | 74.94% | >= 45.0% | **PASS** |
| M5 Fork vs v5_randlock WR% | 69.0% | >= 50.0% | **PASS** |

## M1. Authentic Farming Telemetry (Anti-Fake-Farming Audit)

| Scope | Games | EarlyFarm% (<=R5) | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1/g | 1st 2-0 R (R8+) | 2nd 2-0 R (R12+) | Peak 3-0+ \| R18+ | Peak 4-2 BRF \| R22+ | Sell->Def% | P(PF \| R1-4) | SMFC/g | GZ/g | AvgR (R18+/R22+%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Pooled Full Games** | 900 | 95.4% | 99.9% | 1.23 | 0.743 | 3.21 | 8.38 | 10.52 | 0.03 | 0.00 | 94.8% (1068/1126) | 94.38% (n=411) | 2.30 | 0.00 | 18.0 (64%/14%) |
| **M2_Bots** | 200 | 100.0% | 100.0% | 1.97 | 0.856 | 4.70 | 8.11 | 9.92 | 0.07 | 0.00 | 94.1% (418/444) | 96.66% (n=205) | 2.65 | 0.00 | 19.8 (100%/19%) |
| **M1_SelfPlay** | 100 | 99.0% | 100.0% | 1.18 | 0.507 | 4.26 | 7.90 | 12.94 | 0.00 | 0.00 | 94.3% (115/122) | 97.51% (n=38) | 6.63 | 0.00 | 23.4 (100%/40%) |
| **M3_V4** | 200 | 81.5% | 99.5% | 0.91 | 0.571 | 2.71 | 9.01 | N/A | 0.00 | N/A | 88.0% (95/108) | 42.97% (n=2) | 0.82 | 0.00 | 17.1 (81%/0%) |
| **M4_V5_Gauntlet** | 400 | 99.2% | 100.0% | 1.03 | 0.832 | 2.45 | 8.35 | 14.37 | 0.03 | 0.00 | 97.3% (440/452) | 91.48% (n=166) | 1.79 | 0.00 | 16.3 (30%/11%) |
| **M5_Forks** | 100 | 0.0% | 85.0% | 2.44 | 2.440 | 0.04 | 20.11 | 19.86 | 0.87 | 0.06 | 85.0% (68/80) | N/A | 7.04 | 0.02 | 26.4 (95%/73%) |

- **Self-Play Symmetry Canary (`100g`):** P0 `W-D-L=43-0-57` | P0=43.00% vs P1=57.00% | `seat_skew=-14.00pp`

## M2. Offside Bot Combat (`seat=P0`)

| Opponent | Games | `W-D-L` | WR% | Wilson 95% CI | Boot 95% CI | EarlyFarm% | Max 2-0+/g | ConvRatio | AvgR | R18+% |
| :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `DfaRef (mode=26)` | 100 | `100-0-0` | **100.00%** | [96.3, 100.0] | [100.0, 100.0] | 100.0% | 2.00 | 0.933 | 21.4 | 100.0% |
| `R13Punisher (mode=32)` | 100 | `96-0-4` | **96.00%** | [90.2, 98.4] | [92.0, 99.0] | 100.0% | 1.94 | 0.779 | 18.2 | 99.0% |

## M3. Offside vs V4 Suite (True Paired-Seed Mirrored)

| Group | V4 Opponent | Games | `W-D-L` | WR% | Paired 95% CI | P0 / P1 | Skew (pp) | EarlyFarm% | Max 2-0+/g | OppFarm% | AvgR |
| :--- | :--- | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 3a Farmer | `v4_macro_v1` | 100 | `96-0-4` | **96.00%** | [92.0, 99.0] | 98.0% / 94.0% | +4.0 | 77.0% | 0.85 | 100.0% | 17.6 |
| 3b Rusher | `c3_t128_fork25` | 100 | `88-0-12` | **88.00%** | [82.0, 94.0] | 88.0% / 88.0% | +0.0 | 86.0% | 0.97 | 100.0% | 16.6 |

- **3a True V4 Farmers Mean WR:** `96.00%` | **3b 0-Farm V4 Rushers Mean WR:** `88.00%` | **Mean |seat_skew|:** `2.00pp`

## M4. Offside 0-Farm V5 Gauntlet (4 Members, Paired-Seed Mirrored)

| V5 Opponent | Games | `W-D-L` | Overall WR% | Paired 95% CI | Skew (pp) | WR% \| Farmed (`2-0+ >= 1`) | WR% \| 0-Farm (`2-0+ == 0`) | EarlyFarm% | Max 2-0+/g | AvgR |
| :--- | ---: | :---: | ---: | :---: | ---: | :---: | :---: | ---: | ---: | ---: |
| `exp_r17a_self` | 100 | `90-0-10` | **90.00%** | [84.0, 95.0] | +8.0 | **89.9%** (99g) | 100.0% (1g) | 100.0% | 1.04 | 13.8 |
| `r17_s4_jugg_macro` | 100 | `84-0-16` | **84.00%** | [77.0, 90.0] | +4.0 | **84.8%** (99g) | 0.0% (1g) | 99.0% | 0.99 | 14.9 |
| `r17_s2_jugg_def` | 100 | `80-0-20` | **80.00%** | [72.0, 87.0] | +0.0 | **80.6%** (98g) | 50.0% (2g) | 100.0% | 1.00 | 13.8 |
| `r17_s3_tempo_jugg` | 100 | `44-0-56` | **44.00%** | [36.0, 53.0] | +8.0 | **44.4%** (99g) | 0.0% (1g) | 98.0% | 1.11 | 22.7 |

- **M4 Mean WR:** **74.50%** (Worst: `r17_s3_tempo_jugg` 44.00%) | **Max |seat_skew|:** `8.00pp`
- **M4 Pooled `WR | Farmed (Max 2-0+ >= 1)`:** **74.94%** `296-0-99` (395g, 98.8% of M4, Wilson 95% CI [70.4, 79.0])
- **M4 Pooled `WR | 0-Farm (Max 2-0+ == 0)`:** 40.00% `2-0-3` (5g, 1.2% of M4, Wilson 95% CI [11.8, 76.9])

## M5. Offside R16-R28 Late-Game Forks (`50` snaps = `25` exact base+twin pairs)

| Opponent (Arch / Role) | Games | `W-D-L` | WR% | Paired 95% CI | Skew (pp) | SMFC/g | GZ/g | Net New 4-2 BRF/g | AvgR | R25+% |
| :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (v5, primary) | 100 | `69-0-31` | **69.00%** | [60.0, 78.0] | +10.0 | 7.04 | 0.02 | 0.000 | 26.4 | 64.0% |

- **Strata:** `{'R16-18': 14, 'R19-21': 12, 'R22-24': 12, 'R25-28': 12}` | **Mean |seat_skew|:** `10.00pp`
