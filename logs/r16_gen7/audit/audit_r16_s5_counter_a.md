# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T11:56:25Z` | **Elapsed:** `149.9s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=164001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r16_s5_counter_a`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=150, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r16_gen7\end_league\r16_s5_counter_a.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r16_s5_counter_a` | `693-0-207` \| **77.00%** [74.1, 79.6] / [74.1, 79.7] | **86.50%** [84.0, 88.7] | **89.00%** [86.5, 91.1] | `96/42` (69.0%) | `0/2` (1.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r16_s5_counter_a` |
| :--- | :---: |
| `indoor_pools` | `98 / 94` (96-0-4) |
| `off_piste` | `100 / 100` (100-0-0) |
| `zen_garden` | `100 / 100` (100-0-0) |
| `mountain_pass` | `96 / 98` (97-0-3) |
| `hydro_dam` | `48 / 50` (49-0-51) |
| `shipwreck` | `100 / 100` (100-0-0) |
| `yin_yang` | `70 / 92` (81-0-19) |
| `battle_river` | `96 / 42` (69-0-31) |
| `bloon_circles` | `0 / 2` (1-0-99) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `r16_s5_counter_a` | `1147-2-351` \| **76.53%** [74.3, 78.6] / [74.4, 78.6] | 78.07% | 75.00% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r16_s5_counter_a` |
| :--- | :---: |
| `ink_blot` | `94 / 58` (76-0-24) |
| `mine` | `100 / 80` (90-0-10) |
| `leaky_pipes` | `8 / 88` (48-0-52) |
| `temple` | `84 / 30` (57-0-43) |
| `space_station` | `86 / 76` (81-0-19) |
| `the_rift` | `80 / 70` (75-0-25) |
| `ice_flow` | `98 / 100` (99-0-1) |
| `wizard_s_keep` | `82 / 88` (85-0-15) |
| `celtic_knot` | `100 / 98` (99-0-1) |
| `snowy_castle` | `92 / 72` (82-0-18) |
| `wattle_resorts` | `62 / 64` (63-0-37) |
| `bottomless_pit` | `34 / 38` (36-0-64) |
| `dungeon` | `96 / 100` (98-0-2) |
| `treasure_hunt` | `71 / 95` (82-2-16) |
| `mayan_temple` | `84 / 68` (76-0-24) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r16_s5_counter_a` | **77.00%** (`693-0-207`) [74.1, 79.6] | **86.50%** (`692-0-108`) [84.0, 88.7] | **89.00%** (`623-0-77`) [86.5, 91.1] | **69.00%** (`69-0-31`) [59.4, 77.2] | **1.00%** (`1-0-99`) [0.2, 5.5] | **60.00%** (`60-0-40`) [50.2, 69.1] | **76.53%** (`1147-2-351`) [74.3, 78.6] | **76.04%** (`1900-2-598`) [74.3, 77.7] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r16_s5_counter_a` | `offside` (in-pool) | `P0` | `399-0-1` | **99.75%** [98.6, 100.0] | 14.01 | 0.0% | 0.0% | 0.2% | 0.00 | 0.00 |
| `r16_s5_counter_a` | `concrete_alley` (in-pool) | `P0` | `50-0-50` | **50.00%** [40.4, 59.6] | 14.02 | 0.0% | 0.0% | 0.0% | 0.00 | 0.00 |
| `r16_s5_counter_a` | `water_hazard` (in-pool) | `P0` | `98-0-2` | **98.00%** [93.0, 99.5] | 14.02 | 0.0% | 0.0% | 0.0% | 0.00 | 0.00 |
| `r16_s5_counter_a` | `battle_park` (**HELD-OUT**) | `P0` | `75-0-25` | **75.00%** [65.7, 82.5] | 14.20 | 0.0% | 0.0% | 0.0% | 0.00 | 0.00 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `r16_s5_counter_a` | **98.97%** | `1978-3-19` | [98.4, 99.3] | `NFM` (97.0%) | 11.80 | 0.0% | 2.1% | 0.000 | 0.000 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r16_s5_counter_a` | `c3_t128_fork25` | `392-0-8` | **98.00%** | [96.5, 99.2] | 97.0% / 99.0% | `-2.0pp` (`-1.43`) | 11.04 |
| `r16_s5_counter_a` | `c3_post_e2_cross_t128` | `396-0-4` | **99.00%** | [98.0, 99.8] | 99.0% / 99.0% | `+0.0pp` (`+0.00`) | 11.48 |
| `r16_s5_counter_a` | `s1_stage2_unlocked` | `320-2-78` | **80.25%** | [76.4, 84.1] | 80.8% / 79.8% | `+1.0pp` (`+0.25`) | 11.28 |
| `r16_s5_counter_a` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.23 |
| **`r16_s5_counter_a` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **92.42%** | — | — | mean \|skew\|=`1.00pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `r16_s5_counter_a` | `c3_t256_fork25` | `278-0-122` | **69.50%** | [65.0, 73.8] | `-4.0pp` | 23.11 | 42.8% | 2.60 | 0.01 |
| `r16_s5_counter_a` | `v5_randlock_anchor` | `185-0-215` | **46.25%** | [41.5, 51.5] | `+2.5pp` | 23.74 | 48.0% | 3.33 | 0.01 |

