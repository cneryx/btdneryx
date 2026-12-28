# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T11:44:22Z` | **Elapsed:** `253.7s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=164001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r16_s2_moab`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=1000, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r16_gen7\end_league\r16_s2_moab.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r16_s2_moab` | `834-1-65` \| **92.72%** [90.8, 94.2] / [91.1, 94.3] | **95.19%** [93.5, 96.5] | **97.36%** [95.9, 98.3] | `84/76` (80.0%) | `60/86` (73.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r16_s2_moab` |
| :--- | :---: |
| `indoor_pools` | `100 / 98` (99-0-1) |
| `off_piste` | `100 / 100` (100-0-0) |
| `zen_garden` | `100 / 98` (99-0-1) |
| `mountain_pass` | `100 / 100` (100-0-0) |
| `hydro_dam` | `98 / 96` (97-0-3) |
| `shipwreck` | `100 / 100` (100-0-0) |
| `yin_yang` | `75 / 98` (86-1-13) |
| `battle_river` | `84 / 76` (80-0-20) |
| `bloon_circles` | `60 / 86` (73-0-27) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `r16_s2_moab` | `1437-1-62` \| **95.83%** [94.7, 96.7] / [94.8, 96.8] | 95.73% | 95.93% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r16_s2_moab` |
| :--- | :---: |
| `ink_blot` | `98 / 100` (99-0-1) |
| `mine` | `100 / 98` (99-0-1) |
| `leaky_pipes` | `98 / 100` (99-0-1) |
| `temple` | `100 / 94` (97-0-3) |
| `space_station` | `100 / 100` (100-0-0) |
| `the_rift` | `96 / 76` (86-0-14) |
| `ice_flow` | `100 / 100` (100-0-0) |
| `wizard_s_keep` | `80 / 95` (87-1-12) |
| `celtic_knot` | `90 / 100` (95-0-5) |
| `snowy_castle` | `96 / 98` (97-0-3) |
| `wattle_resorts` | `86 / 100` (93-0-7) |
| `bottomless_pit` | `98 / 100` (99-0-1) |
| `dungeon` | `98 / 86` (92-0-8) |
| `treasure_hunt` | `100 / 98` (99-0-1) |
| `mayan_temple` | `96 / 94` (95-0-5) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r16_s2_moab` | **92.72%** (`834-1-65`) [90.8, 94.2] | **95.19%** (`761-1-38`) [93.5, 96.5] | **97.36%** (`681-1-18`) [95.9, 98.3] | **80.00%** (`80-0-20`) [71.1, 86.7] | **73.00%** (`73-0-27`) [63.6, 80.7] | **64.00%** (`64-0-36`) [54.2, 72.7] | **95.83%** (`1437-1-62`) [94.7, 96.7] | **93.44%** (`2335-2-163`) [92.4, 94.3] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r16_s2_moab` | `offside` (in-pool) | `P0` | `396-0-4` | **99.00%** [97.5, 99.6] | 14.39 | 5.5% | 1.8% | 1.0% | 0.00 | 0.00 |
| `r16_s2_moab` | `concrete_alley` (in-pool) | `P0` | `93-0-7` | **93.00%** [86.2, 96.6] | 20.56 | 94.0% | 81.0% | 0.0% | 0.00 | 0.00 |
| `r16_s2_moab` | `water_hazard` (in-pool) | `P0` | `94-0-6` | **94.00%** [87.5, 97.2] | 18.92 | 92.0% | 25.0% | 3.0% | 0.00 | 0.00 |
| `r16_s2_moab` | `battle_park` (**HELD-OUT**) | `P0` | `96-0-4` | **96.00%** [90.2, 98.4] | 29.80 | 92.0% | 89.0% | 14.0% | 0.00 | 0.00 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `r16_s2_moab` | **98.30%** | `1966-0-34` | [97.6, 98.8] | `FarmAllOut` (93.0%) | 15.79 | 54.0% | 1.1% | 0.000 | 0.000 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r16_s2_moab` | `c3_t128_fork25` | `371-0-29` | **92.75%** | [90.0, 95.2] | 92.5% / 93.0% | `-0.5pp` (`-0.19`) | 13.04 |
| `r16_s2_moab` | `c3_post_e2_cross_t128` | `384-0-16` | **96.00%** | [94.0, 97.8] | 98.5% / 93.5% | `+5.0pp` (`+2.55`) | 14.76 |
| `r16_s2_moab` | `s1_stage2_unlocked` | `376-0-24` | **94.00%** | [91.5, 96.2] | 94.0% / 94.0% | `+0.0pp` (`+0.00`) | 13.82 |
| `r16_s2_moab` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 15.03 |
| **`r16_s2_moab` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **94.25%** | — | — | mean \|skew\|=`1.83pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `r16_s2_moab` | `c3_t256_fork25` | `341-0-59` | **85.25%** | [81.8, 88.8] | `+2.5pp` | 25.96 | 58.5% | 6.95 | 0.04 |
| `r16_s2_moab` | `v5_randlock_anchor` | `269-0-131` | **67.25%** | [62.8, 71.8] | `-2.5pp` | 29.37 | 67.2% | 18.54 | 0.03 |

