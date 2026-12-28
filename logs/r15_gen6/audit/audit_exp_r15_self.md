# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T05:19:00Z` | **Elapsed:** `167.6s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=154001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`exp_r15_self`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=650, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r15_gen6\end_league\exp_r15_self.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `exp_r15_self` | `672-0-228` \| **74.67%** [71.7, 77.4] / [71.9, 77.6] | **83.75%** [81.0, 86.1] | **89.00%** [86.5, 91.1] | `78/16` (47.0%) | `0/4` (2.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `exp_r15_self` |
| :--- | :---: |
| `indoor_pools` | `92 / 92` (92-0-8) |
| `off_piste` | `98 / 100` (99-0-1) |
| `zen_garden` | `98 / 96` (97-0-3) |
| `mountain_pass` | `92 / 90` (91-0-9) |
| `hydro_dam` | `74 / 58` (66-0-34) |
| `shipwreck` | `96 / 90` (93-0-7) |
| `yin_yang` | `80 / 90` (85-0-15) |
| `battle_river` | `78 / 16` (47-0-53) |
| `bloon_circles` | `0 / 4` (2-0-98) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `exp_r15_self` | `1228-3-269` \| **81.97%** [79.9, 83.8] / [80.0, 84.0] | 91.47% | 72.47% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `exp_r15_self` |
| :--- | :---: |
| `ink_blot` | `93 / 76` (84-1-15) |
| `mine` | `98 / 98` (98-0-2) |
| `leaky_pipes` | `96 / 94` (95-0-5) |
| `temple` | `100 / 56` (78-0-22) |
| `space_station` | `98 / 94` (96-0-4) |
| `the_rift` | `88 / 38` (63-0-37) |
| `ice_flow` | `98 / 98` (98-0-2) |
| `wizard_s_keep` | `83 / 59` (70-2-28) |
| `celtic_knot` | `94 / 98` (96-0-4) |
| `snowy_castle` | `100 / 72` (86-0-14) |
| `wattle_resorts` | `52 / 40` (46-0-54) |
| `bottomless_pit` | `94 / 74` (84-0-16) |
| `dungeon` | `96 / 64` (80-0-20) |
| `treasure_hunt` | `94 / 78` (86-0-14) |
| `mayan_temple` | `88 / 48` (68-0-32) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp_r15_self` | **74.67%** (`672-0-228`) [71.7, 77.4] | **83.75%** (`670-0-130`) [81.0, 86.1] | **89.00%** (`623-0-77`) [86.5, 91.1] | **47.00%** (`47-0-53`) [37.5, 56.7] | **2.00%** (`2-0-98`) [0.6, 7.0] | **47.00%** (`47-0-53`) [37.5, 56.7] | **81.97%** (`1228-3-269`) [79.9, 83.8] | **77.94%** (`1947-3-550`) [76.3, 79.5] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp_r15_self` | `offside` (in-pool) | `P0` | `250-0-150` | **62.50%** [57.7, 67.1] | 14.58 | 8.0% | 0.0% | 3.2% | 0.00 | 0.00 |
| `exp_r15_self` | `concrete_alley` (in-pool) | `P0` | `31-0-69` | **31.00%** [22.8, 40.6] | 14.11 | 0.0% | 0.0% | 6.0% | 0.00 | 0.00 |
| `exp_r15_self` | `water_hazard` (in-pool) | `P0` | `44-0-56` | **44.00%** [34.7, 53.8] | 14.12 | 1.0% | 0.0% | 10.0% | 0.00 | 0.00 |
| `exp_r15_self` | `battle_park` (**HELD-OUT**) | `P0` | `10-0-90` | **10.00%** [5.5, 17.4] | 14.90 | 6.0% | 0.0% | 4.0% | 0.00 | 0.00 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `exp_r15_self` | **93.35%** | `1867-0-133` | [92.2, 94.4] | `TFW` (77.5%) | 15.94 | 44.5% | 2.8% | 0.000 | 0.001 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `exp_r15_self` | `c3_t128_fork25` | `371-1-28` | **92.88%** | [90.4, 95.2] | 92.2% / 93.5% | `-1.2pp` (`-0.49`) | 13.15 |
| `exp_r15_self` | `c3_post_e2_cross_t128` | `395-0-5` | **98.75%** | [97.5, 99.8] | 97.5% / 100.0% | `-2.5pp` (`-2.25`) | 13.20 |
| `exp_r15_self` | `s1_stage2_unlocked` | `389-1-10` | **97.38%** | [95.8, 98.8] | 97.0% / 97.8% | `-0.8pp` (`-0.47`) | 13.24 |
| `exp_r15_self` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 13.32 |
| **`exp_r15_self` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **96.34%** | — | — | mean \|skew\|=`1.50pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `exp_r15_self` | `c3_t256_fork25` | `334-0-66` | **83.50%** | [79.8, 87.0] | `-3.0pp` | 26.26 | 59.2% | 6.70 | 0.08 |
| `exp_r15_self` | `v5_randlock_anchor` | `210-0-190` | **52.50%** | [47.5, 57.5] | `-5.0pp` | 28.64 | 69.2% | 11.51 | 0.07 |

