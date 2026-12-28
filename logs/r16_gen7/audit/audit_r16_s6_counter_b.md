# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T11:51:21Z` | **Elapsed:** `217.0s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=164001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r16_s6_counter_b`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=700, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r16_gen7\end_league\r16_s6_counter_b.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r16_s6_counter_b` | `786-0-114` \| **87.33%** [85.0, 89.3] / [85.0, 89.6] | **93.75%** [91.8, 95.2] | **94.14%** [92.2, 95.7] | `96/86` (91.0%) | `2/70` (36.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r16_s6_counter_b` |
| :--- | :---: |
| `indoor_pools` | `88 / 86` (87-0-13) |
| `off_piste` | `100 / 98` (99-0-1) |
| `zen_garden` | `96 / 100` (98-0-2) |
| `mountain_pass` | `92 / 96` (94-0-6) |
| `hydro_dam` | `98 / 84` (91-0-9) |
| `shipwreck` | `100 / 100` (100-0-0) |
| `yin_yang` | `92 / 88` (90-0-10) |
| `battle_river` | `96 / 86` (91-0-9) |
| `bloon_circles` | `2 / 70` (36-0-64) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `r16_s6_counter_b` | `1407-2-91` \| **93.87%** [92.5, 95.0] / [92.7, 95.1] | 94.33% | 93.40% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r16_s6_counter_b` |
| :--- | :---: |
| `ink_blot` | `94 / 94` (94-0-6) |
| `mine` | `94 / 92` (93-0-7) |
| `leaky_pipes` | `100 / 100` (100-0-0) |
| `temple` | `100 / 98` (99-0-1) |
| `space_station` | `98 / 98` (98-0-2) |
| `the_rift` | `100 / 86` (93-0-7) |
| `ice_flow` | `84 / 98` (91-0-9) |
| `wizard_s_keep` | `88 / 87` (87-1-12) |
| `celtic_knot` | `100 / 100` (100-0-0) |
| `snowy_castle` | `95 / 94` (94-1-5) |
| `wattle_resorts` | `90 / 94` (92-0-8) |
| `bottomless_pit` | `98 / 90` (94-0-6) |
| `dungeon` | `96 / 90` (93-0-7) |
| `treasure_hunt` | `92 / 94` (93-0-7) |
| `mayan_temple` | `86 / 86` (86-0-14) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r16_s6_counter_b` | **87.33%** (`786-0-114`) [85.0, 89.3] | **93.75%** (`750-0-50`) [91.8, 95.2] | **94.14%** (`659-0-41`) [92.2, 95.7] | **91.00%** (`91-0-9`) [83.8, 95.2] | **36.00%** (`36-0-64`) [27.3, 45.8] | **79.00%** (`79-0-21`) [70.0, 85.8] | **93.87%** (`1407-2-91`) [92.5, 95.0] | **90.92%** (`2272-2-226`) [89.7, 92.0] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r16_s6_counter_b` | `offside` (in-pool) | `P0` | `400-0-0` | **100.00%** [99.0, 100.0] | 13.44 | 0.2% | 0.0% | 1.5% | 0.00 | 0.00 |
| `r16_s6_counter_b` | `concrete_alley` (in-pool) | `P0` | `82-0-18` | **82.00%** [73.3, 88.3] | 13.68 | 0.0% | 0.0% | 1.0% | 0.00 | 0.00 |
| `r16_s6_counter_b` | `water_hazard` (in-pool) | `P0` | `87-0-13` | **87.00%** [79.0, 92.2] | 13.99 | 0.0% | 0.0% | 0.0% | 0.00 | 0.00 |
| `r16_s6_counter_b` | `battle_park` (**HELD-OUT**) | `P0` | `79-0-21` | **79.00%** [70.0, 85.8] | 14.36 | 4.0% | 4.0% | 1.0% | 0.00 | 0.00 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `r16_s6_counter_b` | **97.92%** | `1958-1-41` | [97.2, 98.5] | `FarmAllOut` (91.8%) | 15.09 | 34.6% | 0.7% | 0.000 | 0.001 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r16_s6_counter_b` | `c3_t128_fork25` | `288-2-110` | **72.25%** | [67.6, 76.6] | 69.8% / 74.8% | `-5.0pp` (`-1.12`) | 12.99 |
| `r16_s6_counter_b` | `c3_post_e2_cross_t128` | `397-0-3` | **99.25%** | [98.2, 100.0] | 99.5% / 99.0% | `+0.5pp` (`+0.58`) | 13.43 |
| `r16_s6_counter_b` | `s1_stage2_unlocked` | `383-0-17` | **95.75%** | [93.8, 97.8] | 95.5% / 96.0% | `-0.5pp` (`-0.25`) | 13.57 |
| `r16_s6_counter_b` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.99 |
| **`r16_s6_counter_b` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **89.08%** | — | — | mean \|skew\|=`2.00pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `r16_s6_counter_b` | `c3_t256_fork25` | `350-0-50` | **87.50%** | [84.2, 90.8] | `+1.0pp` | 26.46 | 60.2% | 7.33 | 0.01 |
| `r16_s6_counter_b` | `v5_randlock_anchor` | `319-1-80` | **79.88%** | [76.0, 83.6] | `+1.8pp` | 30.06 | 71.2% | 16.74 | 0.01 |

