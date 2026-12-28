# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T05:16:10Z` | **Elapsed:** `138.0s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=154001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r15_s4_early`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=150, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r15_gen6\end_league\r15_s4_early.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r15_s4_early` | `723-0-177` \| **80.33%** [77.6, 82.8] / [77.7, 83.0] | **90.25%** [88.0, 92.1] | **92.71%** [90.5, 94.4] | `92/54` (73.0%) | `0/2` (1.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r15_s4_early` |
| :--- | :---: |
| `indoor_pools` | `100 / 96` (98-0-2) |
| `off_piste` | `100 / 100` (100-0-0) |
| `zen_garden` | `98 / 100` (99-0-1) |
| `mountain_pass` | `96 / 100` (98-0-2) |
| `hydro_dam` | `96 / 54` (75-0-25) |
| `shipwreck` | `100 / 100` (100-0-0) |
| `yin_yang` | `68 / 90` (79-0-21) |
| `battle_river` | `92 / 54` (73-0-27) |
| `bloon_circles` | `0 / 2` (1-0-99) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `r15_s4_early` | `1189-1-310` \| **79.30%** [77.2, 81.3] / [77.2, 81.3] | 76.73% | 81.87% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r15_s4_early` |
| :--- | :---: |
| `ink_blot` | `88 / 92` (90-0-10) |
| `mine` | `100 / 100` (100-0-0) |
| `leaky_pipes` | `40 / 92` (66-0-34) |
| `temple` | `80 / 26` (53-0-47) |
| `space_station` | `94 / 96` (95-0-5) |
| `the_rift` | `36 / 66` (51-0-49) |
| `ice_flow` | `100 / 100` (100-0-0) |
| `wizard_s_keep` | `57 / 88` (72-1-27) |
| `celtic_knot` | `100 / 98` (99-0-1) |
| `snowy_castle` | `86 / 68` (77-0-23) |
| `wattle_resorts` | `26 / 50` (38-0-62) |
| `bottomless_pit` | `74 / 96` (85-0-15) |
| `dungeon` | `98 / 98` (98-0-2) |
| `treasure_hunt` | `98 / 92` (95-0-5) |
| `mayan_temple` | `74 / 66` (70-0-30) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r15_s4_early` | **80.33%** (`723-0-177`) [77.6, 82.8] | **90.25%** (`722-0-78`) [88.0, 92.1] | **92.71%** (`649-0-51`) [90.5, 94.4] | **73.00%** (`73-0-27`) [63.6, 80.7] | **1.00%** (`1-0-99`) [0.2, 5.5] | **56.00%** (`56-0-44`) [46.2, 65.3] | **79.30%** (`1189-1-310`) [77.2, 81.3] | **78.74%** (`1968-1-531`) [77.1, 80.3] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r15_s4_early` | `offside` (in-pool) | `P0` | `399-0-1` | **99.75%** [98.6, 100.0] | 14.13 | 0.2% | 0.0% | 0.0% | 0.00 | 0.00 |
| `r15_s4_early` | `concrete_alley` (in-pool) | `P0` | `61-0-39` | **61.00%** [51.2, 70.0] | 14.02 | 0.0% | 0.0% | 0.0% | 0.00 | 0.00 |
| `r15_s4_early` | `water_hazard` (in-pool) | `P0` | `96-0-4` | **96.00%** [90.2, 98.4] | 14.00 | 0.0% | 0.0% | 1.0% | 0.00 | 0.00 |
| `r15_s4_early` | `battle_park` (**HELD-OUT**) | `P0` | `64-0-36` | **64.00%** [54.2, 72.7] | 14.33 | 1.0% | 0.0% | 0.0% | 0.00 | 0.00 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `r15_s4_early` | **96.80%** | `1935-2-63` | [95.9, 97.5] | `GreedyBot` (88.0%) | 11.83 | 0.0% | 11.2% | 0.000 | 0.000 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r15_s4_early` | `c3_t128_fork25` | `375-1-24` | **93.88%** | [91.5, 96.0] | 95.0% / 92.8% | `+2.2pp` (`+0.94`) | 11.01 |
| `r15_s4_early` | `c3_post_e2_cross_t128` | `396-0-4` | **99.00%** | [98.0, 99.8] | 99.0% / 99.0% | `+0.0pp` (`+0.00`) | 11.39 |
| `r15_s4_early` | `s1_stage2_unlocked` | `320-2-78` | **80.25%** | [76.5, 83.8] | 79.5% / 81.0% | `-1.5pp` (`-0.38`) | 11.09 |
| `r15_s4_early` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.35 |
| **`r15_s4_early` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **91.04%** | — | — | mean \|skew\|=`1.25pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `r15_s4_early` | `c3_t256_fork25` | `247-0-153` | **61.75%** | [57.0, 66.2] | `+5.5pp` | 22.83 | 43.0% | 1.34 | 0.05 |
| `r15_s4_early` | `v5_randlock_anchor` | `157-0-243` | **39.25%** | [34.0, 44.2] | `-3.5pp` | 23.09 | 45.5% | 1.49 | 0.02 |

