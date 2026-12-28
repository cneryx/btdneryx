# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T11:53:53Z` | **Elapsed:** `144.9s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=164001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r16_s4_early`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=150, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r16_gen7\end_league\r16_s4_early.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r16_s4_early` | `650-1-249` \| **72.28%** [69.3, 75.1] / [69.3, 75.0] | **81.19%** [78.3, 83.7] | **84.07%** [81.2, 86.6] | `90/32` (61.0%) | `0/2` (1.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r16_s4_early` |
| :--- | :---: |
| `indoor_pools` | `88 / 98` (93-0-7) |
| `off_piste` | `98 / 100` (99-0-1) |
| `zen_garden` | `100 / 100` (100-0-0) |
| `mountain_pass` | `100 / 93` (96-1-3) |
| `hydro_dam` | `10 / 30` (20-0-80) |
| `shipwreck` | `100 / 98` (99-0-1) |
| `yin_yang` | `76 / 86` (81-0-19) |
| `battle_river` | `90 / 32` (61-0-39) |
| `bloon_circles` | `0 / 2` (1-0-99) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `r16_s4_early` | `1178-2-320` \| **78.60%** [76.5, 80.6] / [76.5, 80.6] | 78.53% | 78.67% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r16_s4_early` |
| :--- | :---: |
| `ink_blot` | `71 / 64` (67-1-32) |
| `mine` | `100 / 98` (99-0-1) |
| `leaky_pipes` | `26 / 80` (53-0-47) |
| `temple` | `84 / 28` (56-0-44) |
| `space_station` | `94 / 100` (97-0-3) |
| `the_rift` | `66 / 74` (70-0-30) |
| `ice_flow` | `96 / 100` (98-0-2) |
| `wizard_s_keep` | `85 / 88` (86-1-13) |
| `celtic_knot` | `96 / 100` (98-0-2) |
| `snowy_castle` | `94 / 80` (87-0-13) |
| `wattle_resorts` | `56 / 32` (44-0-56) |
| `bottomless_pit` | `54 / 60` (57-0-43) |
| `dungeon` | `96 / 100` (98-0-2) |
| `treasure_hunt` | `84 / 96` (90-0-10) |
| `mayan_temple` | `76 / 80` (78-0-22) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r16_s4_early` | **72.28%** (`650-1-249`) [69.3, 75.1] | **81.19%** (`649-1-150`) [78.3, 83.7] | **84.07%** (`588-1-111`) [81.2, 86.6] | **61.00%** (`61-0-39`) [51.2, 70.0] | **1.00%** (`1-0-99`) [0.2, 5.5] | **51.00%** (`51-0-49`) [41.4, 60.6] | **78.60%** (`1178-2-320`) [76.5, 80.6] | **75.22%** (`1879-3-618`) [73.5, 76.9] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r16_s4_early` | `offside` (in-pool) | `P0` | `400-0-0` | **100.00%** [99.0, 100.0] | 14.04 | 0.0% | 0.0% | 2.8% | 0.00 | 0.00 |
| `r16_s4_early` | `concrete_alley` (in-pool) | `P0` | `70-0-30` | **70.00%** [60.4, 78.1] | 14.00 | 0.0% | 0.0% | 0.0% | 0.00 | 0.00 |
| `r16_s4_early` | `water_hazard` (in-pool) | `P0` | `94-0-6` | **94.00%** [87.5, 97.2] | 14.02 | 0.0% | 0.0% | 1.0% | 0.00 | 0.00 |
| `r16_s4_early` | `battle_park` (**HELD-OUT**) | `P0` | `74-0-26` | **74.00%** [64.6, 81.6] | 14.46 | 2.0% | 0.0% | 0.0% | 0.00 | 0.00 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `r16_s4_early` | **98.45%** | `1969-0-31` | [97.8, 98.9] | `GreedyBot` (91.5%) | 11.80 | 0.0% | 2.0% | 0.000 | 0.000 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r16_s4_early` | `c3_t128_fork25` | `391-0-9` | **97.75%** | [96.2, 99.0] | 96.0% / 99.5% | `-3.5pp` (`-2.36`) | 11.03 |
| `r16_s4_early` | `c3_post_e2_cross_t128` | `394-0-6` | **98.50%** | [97.2, 99.5] | 98.5% / 98.5% | `+0.0pp` (`+0.00`) | 11.40 |
| `r16_s4_early` | `s1_stage2_unlocked` | `384-0-16` | **96.00%** | [94.0, 97.8] | 96.0% / 96.0% | `+0.0pp` (`+0.00`) | 11.12 |
| `r16_s4_early` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.66 |
| **`r16_s4_early` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **97.42%** | — | — | mean \|skew\|=`1.17pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `r16_s4_early` | `c3_t256_fork25` | `284-0-116` | **71.00%** | [66.5, 75.2] | `-5.0pp` | 22.36 | 37.2% | 1.72 | 0.01 |
| `r16_s4_early` | `v5_randlock_anchor` | `195-1-204` | **48.88%** | [44.2, 53.5] | `+0.8pp` | 22.79 | 40.0% | 2.09 | 0.01 |

