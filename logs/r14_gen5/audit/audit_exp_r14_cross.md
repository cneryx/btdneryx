# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T00:02:56Z` | **Elapsed:** `138.8s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=144001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`exp_r14_cross`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=650, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r14_gen5\end_league\exp_r14_cross.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `exp_r14_cross` | `230-1-669` \| **25.61%** [22.9, 28.6] / [22.8, 28.5] | **28.81%** [25.8, 32.0] | **31.93%** [28.6, 35.5] | `6/8` (7.0%) | `0/0` (0.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `exp_r14_cross` |
| :--- | :---: |
| `indoor_pools` | `14 / 12` (13-0-87) |
| `off_piste` | `26 / 46` (36-0-64) |
| `zen_garden` | `38 / 42` (40-0-60) |
| `mountain_pass` | `20 / 63` (41-1-58) |
| `hydro_dam` | `20 / 38` (29-0-71) |
| `shipwreck` | `22 / 70` (46-0-54) |
| `yin_yang` | `2 / 34` (18-0-82) |
| `battle_river` | `6 / 8` (7-0-93) |
| `bloon_circles` | `0 / 0` (0-0-100) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `exp_r14_cross` | `381-2-1117` \| **25.47%** [23.3, 27.7] / [23.3, 27.7] | 18.80% | 32.13% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `exp_r14_cross` |
| :--- | :---: |
| `ink_blot` | `6 / 64` (35-0-65) |
| `mine` | `48 / 54` (51-0-49) |
| `leaky_pipes` | `24 / 22` (23-0-77) |
| `temple` | `8 / 2` (5-0-95) |
| `space_station` | `0 / 28` (14-0-86) |
| `the_rift` | `4 / 16` (10-0-90) |
| `ice_flow` | `44 / 70` (57-0-43) |
| `wizard_s_keep` | `2 / 28` (15-0-85) |
| `celtic_knot` | `26 / 36` (31-0-69) |
| `snowy_castle` | `18 / 14` (16-0-84) |
| `wattle_resorts` | `0 / 18` (9-0-91) |
| `bottomless_pit` | `26 / 47` (36-1-63) |
| `dungeon` | `36 / 58` (47-0-53) |
| `treasure_hunt` | `40 / 19` (29-1-70) |
| `mayan_temple` | `0 / 6` (3-0-97) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp_r14_cross` | **25.61%** (`230-1-669`) [22.9, 28.6] | **28.81%** (`230-1-569`) [25.8, 32.0] | **31.93%** (`223-1-476`) [28.6, 35.5] | **7.00%** (`7-0-93`) [3.4, 13.8] | **0.00%** (`0-0-100`) [0.0, 3.7] | **5.00%** (`5-0-95`) [2.1, 11.2] | **25.47%** (`381-2-1117`) [23.3, 27.7] | **24.70%** (`616-3-1881`) [23.1, 26.4] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp_r14_cross` | `offside` (in-pool) | `P0` | `380-0-20` | **95.00%** [92.4, 96.7] | 14.31 | 2.0% | 0.0% | 0.0% | 0.00 | 0.00 |
| `exp_r14_cross` | `concrete_alley` (in-pool) | `P0` | `0-0-100` | **0.00%** [0.0, 3.7] | 14.14 | 0.0% | 0.0% | 0.0% | 0.00 | 0.00 |
| `exp_r14_cross` | `water_hazard` (in-pool) | `P0` | `2-0-98` | **2.00%** [0.6, 7.0] | 14.09 | 0.0% | 0.0% | 0.0% | 0.00 | 0.00 |
| `exp_r14_cross` | `battle_park` (**HELD-OUT**) | `P0` | `0-0-100` | **0.00%** [0.0, 3.7] | 14.25 | 0.0% | 0.0% | 0.0% | 0.00 | 0.00 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `exp_r14_cross` | **51.98%** | `1039-1-960` | [49.8, 54.2] | `Grandmaster` (16.0%) | 11.39 | 0.1% | 0.5% | 0.000 | 0.002 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `exp_r14_cross` | `c3_t128_fork25` | `229-6-165` | **58.00%** | [53.1, 62.9] | 55.0% / 61.0% | `-6.0pp` (`-1.22`) | 12.79 |
| `exp_r14_cross` | `c3_post_e2_cross_t128` | `166-1-233` | **41.62%** | [37.0, 46.4] | 39.2% / 44.0% | `-4.8pp` (`-0.96`) | 12.21 |
| `exp_r14_cross` | `s1_stage2_unlocked` | `81-2-317` | **20.50%** | [16.5, 24.5] | 19.8% / 21.2% | `-1.5pp` (`-0.37`) | 11.61 |
| `exp_r14_cross` | `baked_W` _(canary)_ | `397-0-3` | **99.25%** | [98.2, 100.0] | 99.0% / 99.5% | `-0.5pp` (`-0.58`) | 13.29 |
| **`exp_r14_cross` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **40.04%** | — | — | mean \|skew\|=`4.08pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `exp_r14_cross` | `c3_t256_fork25` | `228-0-172` | **57.00%** | [51.8, 62.0] | `+5.0pp` | 22.93 | 43.8% | 1.82 | 0.04 |
| `exp_r14_cross` | `v5_randlock_anchor` | `135-1-264` | **33.88%** | [29.2, 38.6] | `+7.2pp` | 22.58 | 38.2% | 1.81 | 0.04 |

