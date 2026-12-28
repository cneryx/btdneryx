# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T11:36:25Z` | **Elapsed:** `209.1s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=164001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r15_s1_gen`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=1200, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r16_gen7\end_league\r15_s1_gen.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r15_s1_gen` | `830-0-70` \| **92.22%** [90.3, 93.8] / [90.3, 93.9] | **98.62%** [97.5, 99.2] | **99.43%** [98.5, 99.8] | `100/86` (93.0%) | `22/60` (41.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r15_s1_gen` |
| :--- | :---: |
| `indoor_pools` | `100 / 100` (100-0-0) |
| `off_piste` | `100 / 100` (100-0-0) |
| `zen_garden` | `100 / 100` (100-0-0) |
| `mountain_pass` | `100 / 100` (100-0-0) |
| `hydro_dam` | `98 / 100` (99-0-1) |
| `shipwreck` | `100 / 100` (100-0-0) |
| `yin_yang` | `96 / 98` (97-0-3) |
| `battle_river` | `100 / 86` (93-0-7) |
| `bloon_circles` | `22 / 60` (41-0-59) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `r15_s1_gen` | `1486-1-13` \| **99.10%** [98.5, 99.5] / [98.6, 99.5] | 99.60% | 98.60% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r15_s1_gen` |
| :--- | :---: |
| `ink_blot` | `100 / 98` (99-0-1) |
| `mine` | `100 / 96` (98-0-2) |
| `leaky_pipes` | `100 / 100` (100-0-0) |
| `temple` | `100 / 100` (100-0-0) |
| `space_station` | `100 / 100` (100-0-0) |
| `the_rift` | `100 / 96` (98-0-2) |
| `ice_flow` | `100 / 100` (100-0-0) |
| `wizard_s_keep` | `96 / 97` (96-1-3) |
| `celtic_knot` | `100 / 100` (100-0-0) |
| `snowy_castle` | `100 / 100` (100-0-0) |
| `wattle_resorts` | `100 / 100` (100-0-0) |
| `bottomless_pit` | `100 / 100` (100-0-0) |
| `dungeon` | `98 / 98` (98-0-2) |
| `treasure_hunt` | `100 / 100` (100-0-0) |
| `mayan_temple` | `100 / 94` (97-0-3) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r15_s1_gen` | **92.22%** (`830-0-70`) [90.3, 93.8] | **98.62%** (`789-0-11`) [97.5, 99.2] | **99.43%** (`696-0-4`) [98.5, 99.8] | **93.00%** (`93-0-7`) [86.2, 96.6] | **41.00%** (`41-0-59`) [31.9, 50.8] | **87.00%** (`87-0-13`) [79.0, 92.2] | **99.10%** (`1486-1-13`) [98.5, 99.5] | **96.14%** (`2403-1-96`) [95.3, 96.8] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r15_s1_gen` | `offside` (in-pool) | `P0` | `400-0-0` | **100.00%** [99.0, 100.0] | 14.26 | 3.2% | 0.2% | 0.2% | 0.00 | 0.01 |
| `r15_s1_gen` | `concrete_alley` (in-pool) | `P0` | `98-0-2` | **98.00%** [93.0, 99.5] | 19.14 | 95.0% | 36.0% | 1.0% | 0.00 | 0.00 |
| `r15_s1_gen` | `water_hazard` (in-pool) | `P0` | `99-0-1` | **99.00%** [94.5, 99.8] | 18.37 | 86.0% | 2.0% | 1.0% | 0.00 | 0.00 |
| `r15_s1_gen` | `battle_park` (**HELD-OUT**) | `P0` | `99-0-1` | **99.00%** [94.5, 99.8] | 28.38 | 91.0% | 89.0% | 0.0% | 0.00 | 0.00 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `r15_s1_gen` | **98.38%** | `1967-1-32` | [97.7, 98.8] | `TFW` (92.0%) | 15.29 | 41.1% | 0.3% | 0.000 | 0.000 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r15_s1_gen` | `c3_t128_fork25` | `392-0-8` | **98.00%** | [96.5, 99.2] | 98.0% / 98.0% | `+0.0pp` (`+0.00`) | 12.92 |
| `r15_s1_gen` | `c3_post_e2_cross_t128` | `395-0-5` | **98.75%** | [97.5, 99.8] | 99.5% / 98.0% | `+1.5pp` (`+1.35`) | 13.95 |
| `r15_s1_gen` | `s1_stage2_unlocked` | `396-0-4` | **99.00%** | [98.0, 99.8] | 99.5% / 98.5% | `+1.0pp` (`+1.00`) | 13.51 |
| `r15_s1_gen` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.99 |
| **`r15_s1_gen` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **98.58%** | — | — | mean \|skew\|=`0.83pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `r15_s1_gen` | `c3_t256_fork25` | `352-0-48` | **88.00%** | [85.0, 91.0] | `+3.0pp` | 26.06 | 59.0% | 7.54 | 0.10 |
| `r15_s1_gen` | `v5_randlock_anchor` | `270-0-130` | **67.50%** | [63.0, 72.2] | `-1.0pp` | 29.61 | 67.0% | 18.30 | 0.09 |

