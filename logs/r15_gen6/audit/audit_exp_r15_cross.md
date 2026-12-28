# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T05:22:29Z` | **Elapsed:** `207.1s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=154001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`exp_r15_cross`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=650, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r15_gen6\end_league\exp_r15_cross.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `exp_r15_cross` | `715-0-185` \| **79.44%** [76.7, 82.0] / [76.9, 82.1] | **89.25%** [86.9, 91.2] | **96.57%** [95.0, 97.7] | `56/20` (38.0%) | `0/2` (1.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `exp_r15_cross` |
| :--- | :---: |
| `indoor_pools` | `98 / 100` (99-0-1) |
| `off_piste` | `96 / 92` (94-0-6) |
| `zen_garden` | `100 / 94` (97-0-3) |
| `mountain_pass` | `98 / 96` (97-0-3) |
| `hydro_dam` | `100 / 98` (99-0-1) |
| `shipwreck` | `100 / 100` (100-0-0) |
| `yin_yang` | `88 / 92` (90-0-10) |
| `battle_river` | `56 / 20` (38-0-62) |
| `bloon_circles` | `0 / 2` (1-0-99) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `exp_r15_cross` | `1348-1-151` \| **89.90%** [88.3, 91.3] / [88.4, 91.4] | 90.53% | 89.27% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `exp_r15_cross` |
| :--- | :---: |
| `ink_blot` | `98 / 100` (99-0-1) |
| `mine` | `100 / 86` (93-0-7) |
| `leaky_pipes` | `100 / 100` (100-0-0) |
| `temple` | `100 / 92` (96-0-4) |
| `space_station` | `98 / 98` (98-0-2) |
| `the_rift` | `92 / 81` (86-1-13) |
| `ice_flow` | `96 / 96` (96-0-4) |
| `wizard_s_keep` | `70 / 66` (68-0-32) |
| `celtic_knot` | `94 / 100` (97-0-3) |
| `snowy_castle` | `100 / 92` (96-0-4) |
| `wattle_resorts` | `78 / 98` (88-0-12) |
| `bottomless_pit` | `96 / 84` (90-0-10) |
| `dungeon` | `86 / 92` (89-0-11) |
| `treasure_hunt` | `96 / 98` (97-0-3) |
| `mayan_temple` | `54 / 56` (55-0-45) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp_r15_cross` | **79.44%** (`715-0-185`) [76.7, 82.0] | **89.25%** (`714-0-86`) [86.9, 91.2] | **96.57%** (`676-0-24`) [95.0, 97.7] | **38.00%** (`38-0-62`) [29.1, 47.8] | **1.00%** (`1-0-99`) [0.2, 5.5] | **46.00%** (`46-0-54`) [36.6, 55.7] | **89.90%** (`1348-1-151`) [88.3, 91.3] | **84.38%** (`2109-1-390`) [82.9, 85.8] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp_r15_cross` | `offside` (in-pool) | `P0` | `282-0-118` | **70.50%** [65.8, 74.8] | 15.96 | 40.5% | 4.0% | 2.8% | 0.00 | 0.00 |
| `exp_r15_cross` | `concrete_alley` (in-pool) | `P0` | `49-0-51` | **49.00%** [39.4, 58.6] | 19.46 | 96.0% | 64.0% | 13.0% | 0.00 | 0.01 |
| `exp_r15_cross` | `water_hazard` (in-pool) | `P0` | `61-0-39` | **61.00%** [51.2, 70.0] | 18.26 | 86.0% | 24.0% | 5.0% | 0.00 | 0.00 |
| `exp_r15_cross` | `battle_park` (**HELD-OUT**) | `P0` | `49-0-51` | **49.00%** [39.4, 58.6] | 22.29 | 89.0% | 84.0% | 24.0% | 0.01 | 0.12 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `exp_r15_cross` | **97.20%** | `1944-0-56` | [96.4, 97.8] | `GreedyBot` (87.0%) | 15.96 | 55.5% | 5.9% | 0.000 | 0.006 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `exp_r15_cross` | `c3_t128_fork25` | `383-1-16` | **95.88%** | [93.9, 97.6] | 95.2% / 96.5% | `-1.2pp` (`-0.63`) | 13.12 |
| `exp_r15_cross` | `c3_post_e2_cross_t128` | `382-0-18` | **95.50%** | [93.2, 97.5] | 95.0% / 96.0% | `-1.0pp` (`-0.48`) | 15.96 |
| `exp_r15_cross` | `s1_stage2_unlocked` | `377-0-23` | **94.25%** | [91.8, 96.5] | 94.5% / 94.0% | `+0.5pp` (`+0.21`) | 13.85 |
| `exp_r15_cross` | `baked_W` _(canary)_ | `397-0-3` | **99.25%** | [98.2, 100.0] | 100.0% / 98.5% | `+1.5pp` (`+1.74`) | 15.17 |
| **`exp_r15_cross` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **95.21%** | — | — | mean \|skew\|=`0.92pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `exp_r15_cross` | `c3_t256_fork25` | `136-0-264` | **34.00%** | [29.2, 39.0] | `+4.0pp` | 24.12 | 53.0% | 5.34 | 0.11 |
| `exp_r15_cross` | `v5_randlock_anchor` | `97-0-303` | **24.25%** | [19.8, 29.0] | `-1.5pp` | 24.18 | 55.5% | 5.01 | 0.06 |

