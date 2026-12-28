# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-26T23:54:58Z` | **Elapsed:** `229.7s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=144001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r14_s3_tempo`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=1200, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r14_gen5\end_league\r14_s3_tempo.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r14_s3_tempo` | `683-1-216` \| **75.94%** [73.0, 78.6] / [73.1, 78.7] | **82.44%** [79.7, 84.9] | **84.64%** [81.8, 87.1] | `88/46` (67.0%) | `10/38` (24.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r14_s3_tempo` |
| :--- | :---: |
| `indoor_pools` | `84 / 86` (85-0-15) |
| `off_piste` | `96 / 82` (89-0-11) |
| `zen_garden` | `68 / 96` (82-0-18) |
| `mountain_pass` | `79 / 100` (89-1-10) |
| `hydro_dam` | `64 / 84` (74-0-26) |
| `shipwreck` | `96 / 92` (94-0-6) |
| `yin_yang` | `70 / 88` (79-0-21) |
| `battle_river` | `88 / 46` (67-0-33) |
| `bloon_circles` | `10 / 38` (24-0-76) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `r14_s3_tempo` | `1282-1-217` \| **85.50%** [83.6, 87.2] / [83.7, 87.3] | 79.00% | 92.00% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r14_s3_tempo` |
| :--- | :---: |
| `ink_blot` | `88 / 96` (92-0-8) |
| `mine` | `96 / 92` (94-0-6) |
| `leaky_pipes` | `82 / 98` (90-0-10) |
| `temple` | `94 / 94` (94-0-6) |
| `space_station` | `78 / 94` (86-0-14) |
| `the_rift` | `54 / 86` (70-0-30) |
| `ice_flow` | `72 / 100` (86-0-14) |
| `wizard_s_keep` | `32 / 94` (63-0-37) |
| `celtic_knot` | `96 / 98` (97-0-3) |
| `snowy_castle` | `92 / 92` (92-0-8) |
| `wattle_resorts` | `45 / 90` (67-1-32) |
| `bottomless_pit` | `96 / 98` (97-0-3) |
| `dungeon` | `98 / 88` (93-0-7) |
| `treasure_hunt` | `84 / 92` (88-0-12) |
| `mayan_temple` | `78 / 68` (73-0-27) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r14_s3_tempo` | **75.94%** (`683-1-216`) [73.0, 78.6] | **82.44%** (`659-1-140`) [79.7, 84.9] | **84.64%** (`592-1-107`) [81.8, 87.1] | **67.00%** (`67-0-33`) [57.3, 75.4] | **24.00%** (`24-0-76`) [16.7, 33.2] | **71.00%** (`71-0-29`) [61.5, 79.0] | **85.50%** (`1282-1-217`) [83.6, 87.2] | **81.48%** (`2036-2-462`) [79.9, 83.0] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r14_s3_tempo` | `offside` (in-pool) | `P0` | `400-0-0` | **100.00%** [99.0, 100.0] | 14.08 | 0.5% | 0.0% | 0.0% | 0.00 | 0.00 |
| `r14_s3_tempo` | `concrete_alley` (in-pool) | `P0` | `57-0-43` | **57.00%** [47.2, 66.3] | 14.10 | 2.0% | 1.0% | 2.0% | 0.00 | 0.01 |
| `r14_s3_tempo` | `water_hazard` (in-pool) | `P0` | `62-0-38` | **62.00%** [52.2, 70.9] | 14.81 | 14.0% | 0.0% | 1.0% | 0.00 | 0.00 |
| `r14_s3_tempo` | `battle_park` (**HELD-OUT**) | `P0` | `39-0-61` | **39.00%** [30.0, 48.8] | 14.99 | 7.0% | 4.0% | 0.0% | 0.00 | 0.00 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `r14_s3_tempo` | **97.75%** | `1955-0-45` | [97.0, 98.3] | `GreedyBot` (85.5%) | 14.01 | 22.3% | 0.4% | 0.000 | 0.000 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r14_s3_tempo` | `c3_t128_fork25` | `341-1-58` | **85.38%** | [82.0, 88.6] | 82.2% / 88.5% | `-6.2pp` (`-1.77`) | 12.83 |
| `r14_s3_tempo` | `c3_post_e2_cross_t128` | `344-0-56` | **86.00%** | [82.8, 89.2] | 83.0% / 89.0% | `-6.0pp` (`-1.73`) | 13.11 |
| `r14_s3_tempo` | `s1_stage2_unlocked` | `314-1-85` | **78.62%** | [74.4, 82.6] | 80.0% / 77.2% | `+2.8pp` (`+0.67`) | 13.03 |
| `r14_s3_tempo` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.89 |
| **`r14_s3_tempo` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **83.33%** | — | — | mean \|skew\|=`5.00pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `r14_s3_tempo` | `c3_t256_fork25` | `346-0-54` | **86.50%** | [83.0, 89.8] | `+7.0pp` | 25.78 | 59.2% | 7.29 | 0.07 |
| `r14_s3_tempo` | `v5_randlock_anchor` | `219-0-181` | **54.75%** | [49.8, 59.8] | `+7.5pp` | 29.61 | 71.2% | 18.50 | 0.10 |

