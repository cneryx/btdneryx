# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-26T23:51:06Z` | **Elapsed:** `158.3s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=144001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r14_s2_jugg`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=1200, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r14_gen5\end_league\r14_s2_jugg.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r14_s2_jugg` | `634-0-266` \| **70.44%** [67.4, 73.3] / [67.4, 73.4] | **79.25%** [76.3, 81.9] | **84.29%** [81.4, 86.8] | `24/64` (44.0%) | `0/0` (0.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r14_s2_jugg` |
| :--- | :---: |
| `indoor_pools` | `74 / 94` (84-0-16) |
| `off_piste` | `94 / 96` (95-0-5) |
| `zen_garden` | `96 / 92` (94-0-6) |
| `mountain_pass` | `86 / 84` (85-0-15) |
| `hydro_dam` | `92 / 84` (88-0-12) |
| `shipwreck` | `84 / 98` (91-0-9) |
| `yin_yang` | `34 / 72` (53-0-47) |
| `battle_river` | `24 / 64` (44-0-56) |
| `bloon_circles` | `0 / 0` (0-0-100) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `r14_s2_jugg` | `1152-7-341` \| **77.03%** [74.8, 79.1] / [74.9, 79.2] | 69.87% | 84.20% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r14_s2_jugg` |
| :--- | :---: |
| `ink_blot` | `98 / 98` (98-0-2) |
| `mine` | `98 / 100` (99-0-1) |
| `leaky_pipes` | `88 / 96` (92-0-8) |
| `temple` | `64 / 78` (70-2-28) |
| `space_station` | `90 / 99` (94-1-5) |
| `the_rift` | `62 / 52` (57-0-43) |
| `ice_flow` | `84 / 96` (90-0-10) |
| `wizard_s_keep` | `35 / 75` (54-2-44) |
| `celtic_knot` | `86 / 94` (90-0-10) |
| `snowy_castle` | `74 / 72` (73-0-27) |
| `wattle_resorts` | `8 / 80` (44-0-56) |
| `bottomless_pit` | `69 / 86` (77-1-22) |
| `dungeon` | `92 / 96` (94-0-6) |
| `treasure_hunt` | `96 / 87` (91-1-8) |
| `mayan_temple` | `4 / 54` (29-0-71) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r14_s2_jugg` | **70.44%** (`634-0-266`) [67.4, 73.3] | **79.25%** (`634-0-166`) [76.3, 81.9] | **84.29%** (`590-0-110`) [81.4, 86.8] | **44.00%** (`44-0-56`) [34.7, 53.8] | **0.00%** (`0-0-100`) [0.0, 3.7] | **46.50%** (`46-1-53`) [37.0, 56.2] | **77.03%** (`1152-7-341`) [74.8, 79.1] | **73.44%** (`1832-8-660`) [71.7, 75.1] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r14_s2_jugg` | `offside` (in-pool) | `P0` | `399-0-1` | **99.75%** [98.6, 100.0] | 13.05 | 0.8% | 0.0% | 5.2% | 0.00 | 0.01 |
| `r14_s2_jugg` | `concrete_alley` (in-pool) | `P0` | `74-0-26` | **74.00%** [64.6, 81.6] | 13.31 | 1.0% | 0.0% | 12.0% | 0.00 | 0.02 |
| `r14_s2_jugg` | `water_hazard` (in-pool) | `P0` | `74-0-26` | **74.00%** [64.6, 81.6] | 13.30 | 0.0% | 0.0% | 19.0% | 0.00 | 0.05 |
| `r14_s2_jugg` | `battle_park` (**HELD-OUT**) | `P0` | `47-0-53` | **47.00%** [37.5, 56.7] | 13.61 | 1.0% | 0.0% | 40.0% | 0.00 | 0.10 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `r14_s2_jugg` | **98.58%** | `1971-1-28` | [98.0, 99.0] | `Grandmaster` (94.0%) | 15.46 | 40.4% | 2.9% | 0.001 | 0.003 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r14_s2_jugg` | `c3_t128_fork25` | `306-1-93` | **76.62%** | [72.4, 80.8] | 75.5% / 77.8% | `-2.2pp` (`-0.53`) | 13.02 |
| `r14_s2_jugg` | `c3_post_e2_cross_t128` | `349-0-51` | **87.25%** | [84.0, 90.2] | 91.0% / 83.5% | `+7.5pp` (`+2.25`) | 13.44 |
| `r14_s2_jugg` | `s1_stage2_unlocked` | `347-0-53` | **86.75%** | [83.8, 89.8] | 88.5% / 85.0% | `+3.5pp` (`+1.03`) | 13.75 |
| `r14_s2_jugg` | `baked_W` _(canary)_ | `399-0-1` | **99.75%** | [99.2, 100.0] | 100.0% / 99.5% | `+0.5pp` (`+1.00`) | 13.30 |
| **`r14_s2_jugg` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **83.54%** | — | — | mean \|skew\|=`4.42pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `r14_s2_jugg` | `c3_t256_fork25` | `307-2-91` | **77.00%** | [73.1, 80.9] | `-2.0pp` | 24.40 | 53.2% | 4.43 | 0.04 |
| `r14_s2_jugg` | `v5_randlock_anchor` | `140-0-260` | **35.00%** | [30.2, 39.8] | `+15.0pp` | 25.63 | 60.5% | 6.04 | 0.03 |

