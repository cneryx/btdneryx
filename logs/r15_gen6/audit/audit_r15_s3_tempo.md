# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T05:13:50Z` | **Elapsed:** `176.1s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=154001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r15_s3_tempo`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=150, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r15_gen6\end_league\r15_s3_tempo.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r15_s3_tempo` | `773-1-126` \| **85.94%** [83.5, 88.1] / [83.7, 88.2] | **93.81%** [91.9, 95.3] | **94.36%** [92.4, 95.8] | `98/82` (90.0%) | `6/40` (23.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r15_s3_tempo` |
| :--- | :---: |
| `indoor_pools` | `94 / 94` (94-0-6) |
| `off_piste` | `96 / 92` (94-0-6) |
| `zen_garden` | `96 / 80` (88-0-12) |
| `mountain_pass` | `98 / 100` (99-0-1) |
| `hydro_dam` | `96 / 90` (93-0-7) |
| `shipwreck` | `100 / 100` (100-0-0) |
| `yin_yang` | `85 / 100` (92-1-7) |
| `battle_river` | `98 / 82` (90-0-10) |
| `bloon_circles` | `6 / 40` (23-0-77) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `r15_s3_tempo` | `1446-1-53` \| **96.43%** [95.4, 97.3] / [95.5, 97.4] | 97.13% | 95.73% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r15_s3_tempo` |
| :--- | :---: |
| `ink_blot` | `98 / 90` (94-0-6) |
| `mine` | `100 / 78` (89-0-11) |
| `leaky_pipes` | `98 / 100` (99-0-1) |
| `temple` | `100 / 100` (100-0-0) |
| `space_station` | `100 / 100` (100-0-0) |
| `the_rift` | `100 / 96` (98-0-2) |
| `ice_flow` | `94 / 100` (97-0-3) |
| `wizard_s_keep` | `92 / 96` (94-0-6) |
| `celtic_knot` | `98 / 100` (99-0-1) |
| `snowy_castle` | `100 / 100` (100-0-0) |
| `wattle_resorts` | `80 / 98` (89-0-11) |
| `bottomless_pit` | `100 / 100` (100-0-0) |
| `dungeon` | `100 / 94` (97-0-3) |
| `treasure_hunt` | `98 / 100` (99-0-1) |
| `mayan_temple` | `99 / 84` (91-1-8) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r15_s3_tempo` | **85.94%** (`773-1-126`) [83.5, 88.1] | **93.81%** (`750-1-49`) [91.9, 95.3] | **94.36%** (`660-1-39`) [92.4, 95.8] | **90.00%** (`90-0-10`) [82.6, 94.5] | **23.00%** (`23-0-77`) [15.8, 32.1] | **75.00%** (`75-0-25`) [65.7, 82.5] | **96.43%** (`1446-1-53`) [95.4, 97.3] | **91.80%** (`2294-2-204`) [90.7, 92.8] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r15_s3_tempo` | `offside` (in-pool) | `P0` | `399-0-1` | **99.75%** [98.6, 100.0] | 13.98 | 0.0% | 0.0% | 2.5% | 0.00 | 0.00 |
| `r15_s3_tempo` | `concrete_alley` (in-pool) | `P0` | `98-0-2` | **98.00%** [93.0, 99.5] | 13.16 | 0.0% | 0.0% | 0.0% | 0.00 | 0.00 |
| `r15_s3_tempo` | `water_hazard` (in-pool) | `P0` | `99-0-1` | **99.00%** [94.5, 99.8] | 13.99 | 0.0% | 0.0% | 0.0% | 0.00 | 0.00 |
| `r15_s3_tempo` | `battle_park` (**HELD-OUT**) | `P0` | `45-0-55` | **45.00%** [35.6, 54.8] | 14.09 | 0.0% | 0.0% | 1.0% | 0.00 | 0.00 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `r15_s3_tempo` | **99.45%** | `1989-0-11` | [99.0, 99.7] | `GreedyBot` (98.0%) | 15.30 | 39.1% | 0.5% | 0.000 | 0.000 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r15_s3_tempo` | `c3_t128_fork25` | `374-1-25` | **93.62%** | [91.1, 95.9] | 93.5% / 93.8% | `-0.2pp` (`-0.10`) | 13.02 |
| `r15_s3_tempo` | `c3_post_e2_cross_t128` | `397-0-3` | **99.25%** | [98.2, 100.0] | 99.0% / 99.5% | `-0.5pp` (`-0.58`) | 13.22 |
| `r15_s3_tempo` | `s1_stage2_unlocked` | `379-0-21` | **94.75%** | [92.5, 96.8] | 94.0% / 95.5% | `-1.5pp` (`-0.67`) | 13.28 |
| `r15_s3_tempo` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.96 |
| **`r15_s3_tempo` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **95.87%** | — | — | mean \|skew\|=`0.75pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `r15_s3_tempo` | `c3_t256_fork25` | `358-0-42` | **89.50%** | [86.2, 92.5] | `+2.0pp` | 26.85 | 64.0% | 8.36 | 0.03 |
| `r15_s3_tempo` | `v5_randlock_anchor` | `235-0-165` | **58.75%** | [53.8, 63.5] | `+0.5pp` | 29.74 | 70.2% | 16.59 | 0.03 |

