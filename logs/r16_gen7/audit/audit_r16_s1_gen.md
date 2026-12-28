# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T11:40:06Z` | **Elapsed:** `218.6s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=164001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r16_s1_gen`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=1200, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r16_gen7\end_league\r16_s1_gen.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r16_s1_gen` | `848-0-52` \| **94.22%** [92.5, 95.6] / [92.7, 95.7] | **97.25%** [95.9, 98.2] | **98.43%** [97.2, 99.1] | `90/88` (89.0%) | `48/92` (70.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r16_s1_gen` |
| :--- | :---: |
| `indoor_pools` | `100 / 98` (99-0-1) |
| `off_piste` | `100 / 100` (100-0-0) |
| `zen_garden` | `100 / 100` (100-0-0) |
| `mountain_pass` | `100 / 100` (100-0-0) |
| `hydro_dam` | `100 / 98` (99-0-1) |
| `shipwreck` | `100 / 100` (100-0-0) |
| `yin_yang` | `94 / 88` (91-0-9) |
| `battle_river` | `90 / 88` (89-0-11) |
| `bloon_circles` | `48 / 92` (70-0-30) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `r16_s1_gen` | `1475-0-25` \| **98.33%** [97.5, 98.9] / [97.7, 98.9] | 98.93% | 97.73% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r16_s1_gen` |
| :--- | :---: |
| `ink_blot` | `96 / 100` (98-0-2) |
| `mine` | `100 / 98` (99-0-1) |
| `leaky_pipes` | `100 / 100` (100-0-0) |
| `temple` | `100 / 100` (100-0-0) |
| `space_station` | `100 / 100` (100-0-0) |
| `the_rift` | `100 / 90` (95-0-5) |
| `ice_flow` | `100 / 100` (100-0-0) |
| `wizard_s_keep` | `92 / 94` (93-0-7) |
| `celtic_knot` | `100 / 100` (100-0-0) |
| `snowy_castle` | `100 / 100` (100-0-0) |
| `wattle_resorts` | `98 / 100` (99-0-1) |
| `bottomless_pit` | `100 / 100` (100-0-0) |
| `dungeon` | `100 / 96` (98-0-2) |
| `treasure_hunt` | `100 / 100` (100-0-0) |
| `mayan_temple` | `98 / 88` (93-0-7) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r16_s1_gen` | **94.22%** (`848-0-52`) [92.5, 95.6] | **97.25%** (`778-0-22`) [95.9, 98.2] | **98.43%** (`689-0-11`) [97.2, 99.1] | **89.00%** (`89-0-11`) [81.4, 93.8] | **70.00%** (`70-0-30`) [60.4, 78.1] | **91.00%** (`91-0-9`) [83.8, 95.2] | **98.33%** (`1475-0-25`) [97.5, 98.9] | **96.56%** (`2414-0-86`) [95.8, 97.2] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r16_s1_gen` | `offside` (in-pool) | `P0` | `399-0-1` | **99.75%** [98.6, 100.0] | 14.27 | 3.0% | 0.2% | 1.2% | 0.00 | 0.00 |
| `r16_s1_gen` | `concrete_alley` (in-pool) | `P0` | `95-0-5` | **95.00%** [88.8, 97.8] | 19.73 | 94.0% | 63.0% | 2.0% | 0.00 | 0.00 |
| `r16_s1_gen` | `water_hazard` (in-pool) | `P0` | `98-0-2` | **98.00%** [93.0, 99.5] | 18.61 | 87.0% | 12.0% | 0.0% | 0.00 | 0.00 |
| `r16_s1_gen` | `battle_park` (**HELD-OUT**) | `P0` | `100-0-0` | **100.00%** [96.3, 100.0] | 26.21 | 82.0% | 80.0% | 2.0% | 0.00 | 0.01 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `r16_s1_gen` | **98.50%** | `1970-0-30` | [97.9, 99.0] | `CBM` (97.0%) | 15.32 | 48.2% | 1.4% | 0.000 | 0.000 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r16_s1_gen` | `c3_t128_fork25` | `364-0-36` | **91.00%** | [88.2, 93.8] | 92.0% / 90.0% | `+2.0pp` (`+0.70`) | 12.99 |
| `r16_s1_gen` | `c3_post_e2_cross_t128` | `397-0-3` | **99.25%** | [98.2, 100.0] | 99.0% / 99.5% | `-0.5pp` (`-0.58`) | 14.20 |
| `r16_s1_gen` | `s1_stage2_unlocked` | `388-0-12` | **97.00%** | [95.2, 98.5] | 99.0% / 95.0% | `+4.0pp` (`+2.35`) | 13.41 |
| `r16_s1_gen` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 13.16 |
| **`r16_s1_gen` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **95.75%** | — | — | mean \|skew\|=`2.17pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `r16_s1_gen` | `c3_t256_fork25` | `344-0-56` | **86.00%** | [82.5, 89.2] | `-1.0pp` | 25.41 | 57.0% | 5.46 | 0.04 |
| `r16_s1_gen` | `v5_randlock_anchor` | `274-0-126` | **68.50%** | [64.0, 72.8] | `-9.0pp` | 27.79 | 66.8% | 10.58 | 0.04 |

