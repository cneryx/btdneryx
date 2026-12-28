# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T00:05:45Z` | **Elapsed:** `167.2s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=144001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r13_s1_gen`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=1000, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r14_gen5\end_league\r13_s1_gen.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r13_s1_gen` | `766-0-134` \| **85.11%** [82.6, 87.3] / [82.8, 87.4] | **94.25%** [92.4, 95.7] | **97.29%** [95.8, 98.3] | `100/46` (73.0%) | `2/22` (12.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r13_s1_gen` |
| :--- | :---: |
| `indoor_pools` | `100 / 98` (99-0-1) |
| `off_piste` | `96 / 98` (97-0-3) |
| `zen_garden` | `100 / 98` (99-0-1) |
| `mountain_pass` | `100 / 98` (99-0-1) |
| `hydro_dam` | `100 / 92` (96-0-4) |
| `shipwreck` | `100 / 100` (100-0-0) |
| `yin_yang` | `90 / 92` (91-0-9) |
| `battle_river` | `100 / 46` (73-0-27) |
| `bloon_circles` | `2 / 22` (12-0-88) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `r13_s1_gen` | `1453-0-47` \| **96.87%** [95.9, 97.6] / [96.0, 97.7] | 99.20% | 94.53% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r13_s1_gen` |
| :--- | :---: |
| `ink_blot` | `100 / 100` (100-0-0) |
| `mine` | `100 / 100` (100-0-0) |
| `leaky_pipes` | `100 / 100` (100-0-0) |
| `temple` | `100 / 90` (95-0-5) |
| `space_station` | `100 / 98` (99-0-1) |
| `the_rift` | `98 / 82` (90-0-10) |
| `ice_flow` | `98 / 100` (99-0-1) |
| `wizard_s_keep` | `98 / 96` (97-0-3) |
| `celtic_knot` | `100 / 100` (100-0-0) |
| `snowy_castle` | `100 / 100` (100-0-0) |
| `wattle_resorts` | `94 / 90` (92-0-8) |
| `bottomless_pit` | `100 / 100` (100-0-0) |
| `dungeon` | `100 / 94` (97-0-3) |
| `treasure_hunt` | `100 / 98` (99-0-1) |
| `mayan_temple` | `100 / 70` (85-0-15) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r13_s1_gen` | **85.11%** (`766-0-134`) [82.6, 87.3] | **94.25%** (`754-0-46`) [92.4, 95.7] | **97.29%** (`681-0-19`) [95.8, 98.3] | **73.00%** (`73-0-27`) [63.6, 80.7] | **12.00%** (`12-0-88`) [7.0, 19.8] | **70.00%** (`70-0-30`) [60.4, 78.1] | **96.87%** (`1453-0-47`) [95.9, 97.6] | **91.56%** (`2289-0-211`) [90.4, 92.6] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r13_s1_gen` | `offside` (in-pool) | `P0` | `350-2-48` | **87.75%** [84.2, 90.6] | 15.74 | 38.0% | 0.2% | 8.2% | 0.00 | 0.00 |
| `r13_s1_gen` | `concrete_alley` (in-pool) | `P0` | `2-0-98` | **2.00%** [0.6, 7.0] | 18.87 | 99.0% | 2.0% | 90.0% | 0.00 | 0.06 |
| `r13_s1_gen` | `water_hazard` (in-pool) | `P0` | `15-0-85` | **15.00%** [9.3, 23.3] | 18.25 | 96.0% | 0.0% | 78.0% | 0.00 | 0.04 |
| `r13_s1_gen` | `battle_park` (**HELD-OUT**) | `P0` | `0-0-100` | **0.00%** [0.0, 3.7] | 18.90 | 99.0% | 3.0% | 84.0% | 0.00 | 0.09 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `r13_s1_gen` | **99.80%** | `1996-0-4` | [99.5, 99.9] | `GreedyBot` (98.5%) | 13.58 | 15.3% | 4.0% | 0.000 | 0.001 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r13_s1_gen` | `c3_t128_fork25` | `380-2-18` | **95.25%** | [93.1, 97.1] | 94.0% / 96.5% | `-2.5pp` (`-1.18`) | 13.02 |
| `r13_s1_gen` | `c3_post_e2_cross_t128` | `398-0-2` | **99.50%** | [98.8, 100.0] | 99.5% / 99.5% | `+0.0pp` (`+0.00`) | 13.75 |
| `r13_s1_gen` | `s1_stage2_unlocked` | `397-0-3` | **99.25%** | [98.2, 100.0] | 99.5% / 99.0% | `+0.5pp` (`+0.58`) | 13.35 |
| `r13_s1_gen` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.96 |
| **`r13_s1_gen` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **98.00%** | — | — | mean \|skew\|=`1.00pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `r13_s1_gen` | `c3_t256_fork25` | `316-0-84` | **79.00%** | [75.0, 83.0] | `+9.0pp` | 24.72 | 56.8% | 5.13 | 0.13 |
| `r13_s1_gen` | `v5_randlock_anchor` | `183-0-217` | **45.75%** | [40.5, 51.0] | `+5.5pp` | 27.32 | 70.8% | 9.73 | 0.12 |

