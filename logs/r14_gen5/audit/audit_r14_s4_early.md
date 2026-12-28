# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-26T23:57:33Z` | **Elapsed:** `153.5s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=144001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r14_s4_early`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=150, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r14_gen5\end_league\r14_s4_early.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r14_s4_early` | `557-5-338` \| **62.17%** [59.0, 65.3] / [59.0, 65.3] | **69.81%** [66.5, 72.9] | **75.64%** [72.3, 78.7] | `30/28` (29.0%) | `0/2` (1.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r14_s4_early` |
| :--- | :---: |
| `indoor_pools` | `82 / 82` (82-0-18) |
| `off_piste` | `100 / 96` (98-0-2) |
| `zen_garden` | `98 / 100` (99-0-1) |
| `mountain_pass` | `60 / 94` (76-2-22) |
| `hydro_dam` | `52 / 50` (51-0-49) |
| `shipwreck` | `98 / 98` (98-0-2) |
| `yin_yang` | `7 / 42` (24-1-75) |
| `battle_river` | `30 / 28` (28-2-70) |
| `bloon_circles` | `0 / 2` (1-0-99) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `r14_s4_early` | `912-4-584` \| **60.93%** [58.4, 63.4] / [58.5, 63.4] | 55.00% | 66.87% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r14_s4_early` |
| :--- | :---: |
| `ink_blot` | `86 / 88` (87-0-13) |
| `mine` | `96 / 100` (98-0-2) |
| `leaky_pipes` | `84 / 74` (79-0-21) |
| `temple` | `47 / 12` (29-1-70) |
| `space_station` | `26 / 60` (43-0-57) |
| `the_rift` | `4 / 72` (38-0-62) |
| `ice_flow` | `92 / 100` (96-0-4) |
| `wizard_s_keep` | `2 / 40` (21-0-79) |
| `celtic_knot` | `96 / 100` (98-0-2) |
| `snowy_castle` | `37 / 24` (30-1-69) |
| `wattle_resorts` | `10 / 32` (21-0-79) |
| `bottomless_pit` | `61 / 100` (80-1-19) |
| `dungeon` | `94 / 82` (88-0-12) |
| `treasure_hunt` | `88 / 56` (72-0-28) |
| `mayan_temple` | `2 / 63` (32-1-67) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r14_s4_early` | **62.17%** (`557-5-338`) [59.0, 65.3] | **69.81%** (`556-5-239`) [66.5, 72.9] | **75.64%** (`528-3-169`) [72.3, 78.7] | **29.00%** (`28-2-70`) [21.0, 38.5] | **1.00%** (`1-0-99`) [0.2, 5.5] | **43.00%** (`43-0-57`) [33.7, 52.8] | **60.93%** (`912-4-584`) [58.4, 63.4] | **60.66%** (`1512-9-979`) [58.7, 62.6] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r14_s4_early` | `offside` (in-pool) | `P0` | `395-0-5` | **98.75%** [97.1, 99.5] | 14.15 | 0.5% | 0.0% | 0.0% | 0.00 | 0.00 |
| `r14_s4_early` | `concrete_alley` (in-pool) | `P0` | `0-0-100` | **0.00%** [0.0, 3.7] | 14.15 | 0.0% | 0.0% | 0.0% | 0.00 | 0.00 |
| `r14_s4_early` | `water_hazard` (in-pool) | `P0` | `7-0-93` | **7.00%** [3.4, 13.8] | 14.44 | 2.0% | 0.0% | 0.0% | 0.00 | 0.00 |
| `r14_s4_early` | `battle_park` (**HELD-OUT**) | `P0` | `2-0-98` | **2.00%** [0.6, 7.0] | 14.45 | 0.0% | 0.0% | 0.0% | 0.00 | 0.00 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `r14_s4_early` | **97.60%** | `1951-2-47` | [96.8, 98.2] | `CBM` (94.5%) | 11.83 | 0.0% | 1.8% | 0.000 | 0.001 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r14_s4_early` | `c3_t128_fork25` | `171-2-227` | **43.00%** | [38.1, 47.8] | 44.5% / 41.5% | `+3.0pp` (`+0.61`) | 12.14 |
| `r14_s4_early` | `c3_post_e2_cross_t128` | `110-0-290` | **27.50%** | [23.2, 31.5] | 28.5% / 26.5% | `+2.0pp` (`+0.45`) | 11.53 |
| `r14_s4_early` | `s1_stage2_unlocked` | `24-0-376` | **6.00%** | [3.8, 8.5] | 6.0% / 6.0% | `+0.0pp` (`+0.00`) | 11.16 |
| `r14_s4_early` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.89 |
| **`r14_s4_early` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **25.50%** | — | — | mean \|skew\|=`1.67pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `r14_s4_early` | `c3_t256_fork25` | `259-0-141` | **64.75%** | [60.0, 69.2] | `+3.5pp` | 23.02 | 46.0% | 2.04 | 0.03 |
| `r14_s4_early` | `v5_randlock_anchor` | `180-0-220` | **45.00%** | [40.0, 50.0] | `+7.0pp` | 23.43 | 44.8% | 2.65 | 0.03 |

