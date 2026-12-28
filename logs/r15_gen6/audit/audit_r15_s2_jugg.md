# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T05:10:52Z` | **Elapsed:** `157.7s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=154001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r15_s2_jugg`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=150, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r15_gen6\end_league\r15_s2_jugg.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r15_s2_jugg` | `716-1-183` \| **79.61%** [76.9, 82.1] / [77.0, 82.2] | **88.31%** [85.9, 90.4] | **91.93%** [89.7, 93.7] | `66/60` (63.0%) | `2/18` (10.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r15_s2_jugg` |
| :--- | :---: |
| `indoor_pools` | `100 / 98` (99-0-1) |
| `off_piste` | `100 / 98` (99-0-1) |
| `zen_garden` | `100 / 98` (99-0-1) |
| `mountain_pass` | `100 / 94` (97-0-3) |
| `hydro_dam` | `88 / 66` (77-0-23) |
| `shipwreck` | `100 / 98` (99-0-1) |
| `yin_yang` | `78 / 69` (73-1-26) |
| `battle_river` | `66 / 60` (63-0-37) |
| `bloon_circles` | `2 / 18` (10-0-90) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `r15_s2_jugg` | `1375-0-125` \| **91.67%** [90.2, 93.0] / [90.3, 93.1] | 87.60% | 95.73% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r15_s2_jugg` |
| :--- | :---: |
| `ink_blot` | `98 / 94` (96-0-4) |
| `mine` | `100 / 100` (100-0-0) |
| `leaky_pipes` | `100 / 100` (100-0-0) |
| `temple` | `98 / 94` (96-0-4) |
| `space_station` | `100 / 100` (100-0-0) |
| `the_rift` | `86 / 86` (86-0-14) |
| `ice_flow` | `96 / 100` (98-0-2) |
| `wizard_s_keep` | `76 / 96` (86-0-14) |
| `celtic_knot` | `100 / 100` (100-0-0) |
| `snowy_castle` | `100 / 100` (100-0-0) |
| `wattle_resorts` | `26 / 96` (61-0-39) |
| `bottomless_pit` | `90 / 94` (92-0-8) |
| `dungeon` | `98 / 100` (99-0-1) |
| `treasure_hunt` | `94 / 94` (94-0-6) |
| `mayan_temple` | `52 / 82` (67-0-33) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r15_s2_jugg` | **79.61%** (`716-1-183`) [76.9, 82.1] | **88.31%** (`706-1-93`) [85.9, 90.4] | **91.93%** (`643-1-56`) [89.7, 93.7] | **63.00%** (`63-0-37`) [53.2, 71.8] | **10.00%** (`10-0-90`) [5.5, 17.4] | **66.00%** (`66-0-34`) [56.3, 74.5] | **91.67%** (`1375-0-125`) [90.2, 93.0] | **86.30%** (`2157-1-342`) [84.9, 87.6] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r15_s2_jugg` | `offside` (in-pool) | `P0` | `400-0-0` | **100.00%** [99.0, 100.0] | 13.01 | 0.0% | 0.0% | 0.5% | 0.00 | 0.00 |
| `r15_s2_jugg` | `concrete_alley` (in-pool) | `P0` | `94-0-6` | **94.00%** [87.5, 97.2] | 13.07 | 0.0% | 0.0% | 0.0% | 0.00 | 0.00 |
| `r15_s2_jugg` | `water_hazard` (in-pool) | `P0` | `99-0-1` | **99.00%** [94.5, 99.8] | 13.01 | 0.0% | 0.0% | 0.0% | 0.00 | 0.00 |
| `r15_s2_jugg` | `battle_park` (**HELD-OUT**) | `P0` | `81-0-19` | **81.00%** [72.2, 87.5] | 13.19 | 0.0% | 0.0% | 3.0% | 0.00 | 0.01 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `r15_s2_jugg` | **99.50%** | `1990-0-10` | [99.1, 99.7] | `GreedyBot` (98.5%) | 14.50 | 27.4% | 0.0% | 0.000 | 0.000 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r15_s2_jugg` | `c3_t128_fork25` | `328-1-71` | **82.12%** | [78.5, 85.5] | 87.2% / 77.0% | `+10.2pp` (`+2.67`) | 13.13 |
| `r15_s2_jugg` | `c3_post_e2_cross_t128` | `374-2-24` | **93.75%** | [91.5, 96.0] | 92.0% / 95.5% | `-3.5pp` (`-1.45`) | 13.13 |
| `r15_s2_jugg` | `s1_stage2_unlocked` | `388-0-12` | **97.00%** | [95.2, 98.8] | 97.5% / 96.5% | `+1.0pp` (`+0.59`) | 13.66 |
| `r15_s2_jugg` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 13.22 |
| **`r15_s2_jugg` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **90.96%** | — | — | mean \|skew\|=`4.92pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `r15_s2_jugg` | `c3_t256_fork25` | `297-1-102` | **74.38%** | [70.0, 78.5] | `-4.2pp` | 23.53 | 46.5% | 2.69 | 0.02 |
| `r15_s2_jugg` | `v5_randlock_anchor` | `178-1-221` | **44.62%** | [39.6, 49.6] | `+0.8pp` | 24.77 | 57.0% | 4.13 | 0.03 |

