# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T05:29:05Z` | **Elapsed:** `203.3s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=154001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r14_s1_gen`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=1000, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r15_gen6\end_league\r14_s1_gen.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r14_s1_gen` | `829-2-69` \| **92.22%** [90.3, 93.8] / [90.4, 93.9] | **97.25%** [95.9, 98.2] | **98.57%** [97.4, 99.2] | `96/80` (88.0%) | `28/76` (52.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r14_s1_gen` |
| :--- | :---: |
| `indoor_pools` | `98 / 100` (99-0-1) |
| `off_piste` | `100 / 98` (99-0-1) |
| `zen_garden` | `100 / 100` (100-0-0) |
| `mountain_pass` | `100 / 100` (100-0-0) |
| `hydro_dam` | `100 / 96` (98-0-2) |
| `shipwreck` | `98 / 100` (99-0-1) |
| `yin_yang` | `93 / 97` (94-2-4) |
| `battle_river` | `96 / 80` (88-0-12) |
| `bloon_circles` | `28 / 76` (52-0-48) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `r14_s1_gen` | `1469-1-30` \| **97.97%** [97.1, 98.6] / [97.2, 98.7] | 98.73% | 97.20% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r14_s1_gen` |
| :--- | :---: |
| `ink_blot` | `100 / 100` (100-0-0) |
| `mine` | `100 / 100` (100-0-0) |
| `leaky_pipes` | `98 / 100` (99-0-1) |
| `temple` | `100 / 94` (97-0-3) |
| `space_station` | `100 / 100` (100-0-0) |
| `the_rift` | `100 / 94` (97-0-3) |
| `ice_flow` | `100 / 100` (100-0-0) |
| `wizard_s_keep` | `98 / 92` (95-0-5) |
| `celtic_knot` | `100 / 100` (100-0-0) |
| `snowy_castle` | `100 / 98` (99-0-1) |
| `wattle_resorts` | `89 / 100` (94-1-5) |
| `bottomless_pit` | `100 / 100` (100-0-0) |
| `dungeon` | `96 / 90` (93-0-7) |
| `treasure_hunt` | `100 / 100` (100-0-0) |
| `mayan_temple` | `100 / 90` (95-0-5) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r14_s1_gen` | **92.22%** (`829-2-69`) [90.3, 93.8] | **97.25%** (`777-2-21`) [95.9, 98.2] | **98.57%** (`689-2-9`) [97.4, 99.2] | **88.00%** (`88-0-12`) [80.2, 93.0] | **52.00%** (`52-0-48`) [42.3, 61.5] | **78.00%** (`78-0-22`) [68.9, 85.0] | **97.97%** (`1469-1-30`) [97.1, 98.6] | **95.10%** (`2376-3-121`) [94.2, 95.9] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r14_s1_gen` | `offside` (in-pool) | `P0` | `391-0-9` | **97.75%** [95.8, 98.8] | 14.17 | 4.5% | 0.0% | 0.2% | 0.00 | 0.00 |
| `r14_s1_gen` | `concrete_alley` (in-pool) | `P0` | `98-0-2` | **98.00%** [93.0, 99.5] | 17.98 | 75.0% | 20.0% | 1.0% | 0.00 | 0.00 |
| `r14_s1_gen` | `water_hazard` (in-pool) | `P0` | `90-0-10` | **90.00%** [82.6, 94.5] | 18.57 | 90.0% | 2.0% | 4.0% | 0.00 | 0.00 |
| `r14_s1_gen` | `battle_park` (**HELD-OUT**) | `P0` | `97-0-3` | **97.00%** [91.5, 99.0] | 31.34 | 100.0% | 99.0% | 3.0% | 0.02 | 0.05 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `r14_s1_gen` | **99.75%** | `1995-0-5` | [99.4, 99.9] | `NIV` (99.0%) | 14.35 | 31.2% | 0.7% | 0.000 | 0.000 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r14_s1_gen` | `c3_t128_fork25` | `377-0-23` | **94.25%** | [92.0, 96.2] | 93.0% / 95.5% | `-2.5pp` (`-1.07`) | 12.48 |
| `r14_s1_gen` | `c3_post_e2_cross_t128` | `397-0-3` | **99.25%** | [98.2, 100.0] | 99.5% / 99.0% | `+0.5pp` (`+0.58`) | 13.43 |
| `r14_s1_gen` | `s1_stage2_unlocked` | `319-0-81` | **79.75%** | [75.8, 83.5] | 83.0% / 76.5% | `+6.5pp` (`+1.62`) | 12.84 |
| `r14_s1_gen` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.83 |
| **`r14_s1_gen` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **91.08%** | — | — | mean \|skew\|=`3.17pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `r14_s1_gen` | `c3_t256_fork25` | `361-0-39` | **90.25%** | [87.0, 93.2] | `-0.5pp` | 26.02 | 59.8% | 7.54 | 0.21 |
| `r14_s1_gen` | `v5_randlock_anchor` | `251-1-148` | **62.88%** | [58.1, 67.4] | `+0.8pp` | 29.75 | 70.2% | 16.69 | 0.18 |

