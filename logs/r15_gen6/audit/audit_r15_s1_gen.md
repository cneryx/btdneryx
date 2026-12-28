# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T05:08:13Z` | **Elapsed:** `208.7s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=154001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r15_s1_gen`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=1200, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r15_gen6\end_league\r15_s1_gen.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r15_s1_gen` | `816-0-84` \| **90.67%** [88.6, 92.4] / [88.8, 92.6] | **98.25%** [97.1, 99.0] | **98.71%** [97.6, 99.3] | `100/90` (95.0%) | `10/50` (30.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r15_s1_gen` |
| :--- | :---: |
| `indoor_pools` | `100 / 100` (100-0-0) |
| `off_piste` | `98 / 100` (99-0-1) |
| `zen_garden` | `100 / 100` (100-0-0) |
| `mountain_pass` | `100 / 100` (100-0-0) |
| `hydro_dam` | `100 / 96` (98-0-2) |
| `shipwreck` | `100 / 100` (100-0-0) |
| `yin_yang` | `94 / 94` (94-0-6) |
| `battle_river` | `100 / 90` (95-0-5) |
| `bloon_circles` | `10 / 50` (30-0-70) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `r15_s1_gen` | `1483-0-17` \| **98.87%** [98.2, 99.3] / [98.3, 99.4] | 99.60% | 98.13% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r15_s1_gen` |
| :--- | :---: |
| `ink_blot` | `100 / 100` (100-0-0) |
| `mine` | `100 / 98` (99-0-1) |
| `leaky_pipes` | `100 / 100` (100-0-0) |
| `temple` | `100 / 100` (100-0-0) |
| `space_station` | `100 / 100` (100-0-0) |
| `the_rift` | `100 / 90` (95-0-5) |
| `ice_flow` | `100 / 100` (100-0-0) |
| `wizard_s_keep` | `96 / 96` (96-0-4) |
| `celtic_knot` | `100 / 100` (100-0-0) |
| `snowy_castle` | `100 / 100` (100-0-0) |
| `wattle_resorts` | `98 / 100` (99-0-1) |
| `bottomless_pit` | `100 / 100` (100-0-0) |
| `dungeon` | `100 / 96` (98-0-2) |
| `treasure_hunt` | `100 / 100` (100-0-0) |
| `mayan_temple` | `100 / 92` (96-0-4) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r15_s1_gen` | **90.67%** (`816-0-84`) [88.6, 92.4] | **98.25%** (`786-0-14`) [97.1, 99.0] | **98.71%** (`691-0-9`) [97.6, 99.3] | **95.00%** (`95-0-5`) [88.8, 97.8] | **30.00%** (`30-0-70`) [21.9, 39.6] | **86.00%** (`86-0-14`) [77.9, 91.5] | **98.87%** (`1483-0-17`) [98.2, 99.3] | **95.40%** (`2385-0-115`) [94.5, 96.2] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r15_s1_gen` | `offside` (in-pool) | `P0` | `399-0-1` | **99.75%** [98.6, 100.0] | 14.23 | 3.8% | 0.5% | 0.0% | 0.00 | 0.00 |
| `r15_s1_gen` | `concrete_alley` (in-pool) | `P0` | `98-0-2` | **98.00%** [93.0, 99.5] | 19.12 | 92.0% | 40.0% | 0.0% | 0.00 | 0.00 |
| `r15_s1_gen` | `water_hazard` (in-pool) | `P0` | `100-0-0` | **100.00%** [96.3, 100.0] | 18.11 | 77.0% | 3.0% | 1.0% | 0.00 | 0.00 |
| `r15_s1_gen` | `battle_park` (**HELD-OUT**) | `P0` | `97-0-3` | **97.00%** [91.5, 99.0] | 27.84 | 91.0% | 89.0% | 2.0% | 0.00 | 0.00 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `r15_s1_gen` | **97.65%** | `1953-0-47` | [96.9, 98.2] | `TFW` (83.0%) | 15.39 | 42.0% | 0.2% | 0.000 | 0.000 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r15_s1_gen` | `c3_t128_fork25` | `390-0-10` | **97.50%** | [96.0, 99.0] | 98.5% / 96.5% | `+2.0pp` (`+1.28`) | 12.96 |
| `r15_s1_gen` | `c3_post_e2_cross_t128` | `389-0-11` | **97.25%** | [95.5, 98.8] | 97.5% / 97.0% | `+0.5pp` (`+0.31`) | 13.94 |
| `r15_s1_gen` | `s1_stage2_unlocked` | `399-0-1` | **99.75%** | [99.2, 100.0] | 100.0% / 99.5% | `+0.5pp` (`+1.00`) | 13.62 |
| `r15_s1_gen` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.96 |
| **`r15_s1_gen` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **98.17%** | — | — | mean \|skew\|=`1.00pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `r15_s1_gen` | `c3_t256_fork25` | `363-0-37` | **90.75%** | [87.8, 93.5] | `-0.5pp` | 26.50 | 62.0% | 8.32 | 0.15 |
| `r15_s1_gen` | `v5_randlock_anchor` | `272-0-128` | **68.00%** | [63.8, 72.0] | `-6.0pp` | 29.77 | 67.2% | 19.02 | 0.12 |

