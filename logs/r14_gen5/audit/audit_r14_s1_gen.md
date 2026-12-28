# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-26T23:48:26Z` | **Elapsed:** `204.1s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=144001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r14_s1_gen`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=1000, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r14_gen5\end_league\r14_s1_gen.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r14_s1_gen` | `826-0-74` \| **91.78%** [89.8, 93.4] / [89.9, 93.6] | **97.38%** [96.0, 98.3] | **98.43%** [97.2, 99.1] | `94/86` (90.0%) | `24/70` (47.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r14_s1_gen` |
| :--- | :---: |
| `indoor_pools` | `98 / 98` (98-0-2) |
| `off_piste` | `100 / 100` (100-0-0) |
| `zen_garden` | `100 / 100` (100-0-0) |
| `mountain_pass` | `100 / 100` (100-0-0) |
| `hydro_dam` | `100 / 96` (98-0-2) |
| `shipwreck` | `98 / 100` (99-0-1) |
| `yin_yang` | `94 / 94` (94-0-6) |
| `battle_river` | `94 / 86` (90-0-10) |
| `bloon_circles` | `24 / 70` (47-0-53) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `r14_s1_gen` | `1481-0-19` \| **98.73%** [98.0, 99.2] / [98.1, 99.3] | 99.47% | 98.00% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r14_s1_gen` |
| :--- | :---: |
| `ink_blot` | `100 / 98` (99-0-1) |
| `mine` | `100 / 100` (100-0-0) |
| `leaky_pipes` | `100 / 100` (100-0-0) |
| `temple` | `100 / 100` (100-0-0) |
| `space_station` | `100 / 100` (100-0-0) |
| `the_rift` | `100 / 96` (98-0-2) |
| `ice_flow` | `100 / 100` (100-0-0) |
| `wizard_s_keep` | `98 / 100` (99-0-1) |
| `celtic_knot` | `100 / 100` (100-0-0) |
| `snowy_castle` | `100 / 100` (100-0-0) |
| `wattle_resorts` | `96 / 98` (97-0-3) |
| `bottomless_pit` | `100 / 100` (100-0-0) |
| `dungeon` | `98 / 96` (97-0-3) |
| `treasure_hunt` | `100 / 100` (100-0-0) |
| `mayan_temple` | `100 / 82` (91-0-9) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r14_s1_gen` | **91.78%** (`826-0-74`) [89.8, 93.4] | **97.38%** (`779-0-21`) [96.0, 98.3] | **98.43%** (`689-0-11`) [97.2, 99.1] | **90.00%** (`90-0-10`) [82.6, 94.5] | **47.00%** (`47-0-53`) [37.5, 56.7] | **89.00%** (`89-0-11`) [81.4, 93.8] | **98.73%** (`1481-0-19`) [98.0, 99.2] | **95.84%** (`2396-0-104`) [95.0, 96.5] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r14_s1_gen` | `offside` (in-pool) | `P0` | `393-0-7` | **98.25%** [96.4, 99.2] | 14.15 | 3.5% | 0.0% | 0.2% | 0.00 | 0.00 |
| `r14_s1_gen` | `concrete_alley` (in-pool) | `P0` | `99-0-1` | **99.00%** [94.5, 99.8] | 17.94 | 74.0% | 23.0% | 1.0% | 0.00 | 0.00 |
| `r14_s1_gen` | `water_hazard` (in-pool) | `P0` | `88-0-12` | **88.00%** [80.2, 93.0] | 18.37 | 83.0% | 2.0% | 9.0% | 0.00 | 0.00 |
| `r14_s1_gen` | `battle_park` (**HELD-OUT**) | `P0` | `91-0-9` | **91.00%** [83.8, 95.2] | 30.87 | 99.0% | 96.0% | 4.0% | 0.02 | 0.05 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `r14_s1_gen` | **99.65%** | `1993-0-7` | [99.3, 99.8] | `FarmAllOut` (98.5%) | 14.39 | 31.4% | 0.7% | 0.000 | 0.000 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r14_s1_gen` | `c3_t128_fork25` | `364-0-36` | **91.00%** | [88.2, 93.5] | 90.0% / 92.0% | `-2.0pp` (`-0.70`) | 12.46 |
| `r14_s1_gen` | `c3_post_e2_cross_t128` | `399-0-1` | **99.75%** | [99.2, 100.0] | 99.5% / 100.0% | `-0.5pp` (`-1.00`) | 13.47 |
| `r14_s1_gen` | `s1_stage2_unlocked` | `319-1-80` | **79.88%** | [75.9, 83.8] | 79.0% / 80.8% | `-1.8pp` (`-0.44`) | 12.87 |
| `r14_s1_gen` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.81 |
| **`r14_s1_gen` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **90.21%** | — | — | mean \|skew\|=`1.42pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `r14_s1_gen` | `c3_t256_fork25` | `352-0-48` | **88.00%** | [84.8, 91.2] | `+1.0pp` | 25.98 | 60.5% | 7.61 | 0.17 |
| `r14_s1_gen` | `v5_randlock_anchor` | `248-0-152` | **62.00%** | [57.5, 66.5] | `+11.0pp` | 30.28 | 70.5% | 18.07 | 0.15 |

