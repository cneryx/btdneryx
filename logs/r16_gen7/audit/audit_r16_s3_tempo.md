# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T11:47:42Z` | **Elapsed:** `198.8s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=164001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r16_s3_tempo`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=150, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r16_gen7\end_league\r16_s3_tempo.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r16_s3_tempo` | `804-1-95` \| **89.39%** [87.2, 91.2] / [87.3, 91.4] | **95.06%** [93.3, 96.4] | **95.57%** [93.8, 96.9] | `97/86` (91.5%) | `0/88` (44.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r16_s3_tempo` |
| :--- | :---: |
| `indoor_pools` | `88 / 92` (90-0-10) |
| `off_piste` | `100 / 96` (98-0-2) |
| `zen_garden` | `100 / 100` (100-0-0) |
| `mountain_pass` | `98 / 96` (97-0-3) |
| `hydro_dam` | `100 / 86` (93-0-7) |
| `shipwreck` | `100 / 98` (99-0-1) |
| `yin_yang` | `88 / 96` (92-0-8) |
| `battle_river` | `97 / 86` (91-1-8) |
| `bloon_circles` | `0 / 88` (44-0-56) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `r16_s3_tempo` | `1439-1-60` \| **95.97%** [94.8, 96.8] / [94.9, 96.9] | 97.80% | 94.13% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r16_s3_tempo` |
| :--- | :---: |
| `ink_blot` | `87 / 94` (90-1-9) |
| `mine` | `98 / 98` (98-0-2) |
| `leaky_pipes` | `100 / 98` (99-0-1) |
| `temple` | `100 / 100` (100-0-0) |
| `space_station` | `98 / 100` (99-0-1) |
| `the_rift` | `98 / 80` (89-0-11) |
| `ice_flow` | `100 / 100` (100-0-0) |
| `wizard_s_keep` | `96 / 86` (91-0-9) |
| `celtic_knot` | `100 / 98` (99-0-1) |
| `snowy_castle` | `100 / 98` (99-0-1) |
| `wattle_resorts` | `94 / 100` (97-0-3) |
| `bottomless_pit` | `98 / 100` (99-0-1) |
| `dungeon` | `100 / 70` (85-0-15) |
| `treasure_hunt` | `100 / 98` (99-0-1) |
| `mayan_temple` | `98 / 92` (95-0-5) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r16_s3_tempo` | **89.39%** (`804-1-95`) [87.2, 91.2] | **95.06%** (`760-1-39`) [93.3, 96.4] | **95.57%** (`669-0-31`) [93.8, 96.9] | **91.50%** (`91-1-8`) [84.4, 95.5] | **44.00%** (`44-0-56`) [34.7, 53.8] | **88.00%** (`88-0-12`) [80.2, 93.0] | **95.97%** (`1439-1-60`) [94.8, 96.8] | **93.28%** (`2331-2-167`) [92.2, 94.2] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `r16_s3_tempo` | `offside` (in-pool) | `P0` | `400-0-0` | **100.00%** [99.0, 100.0] | 13.85 | 0.0% | 0.0% | 3.2% | 0.00 | 0.00 |
| `r16_s3_tempo` | `concrete_alley` (in-pool) | `P0` | `100-0-0` | **100.00%** [96.3, 100.0] | 13.19 | 0.0% | 0.0% | 1.0% | 0.00 | 0.00 |
| `r16_s3_tempo` | `water_hazard` (in-pool) | `P0` | `99-0-1` | **99.00%** [94.5, 99.8] | 14.00 | 0.0% | 0.0% | 1.0% | 0.00 | 0.00 |
| `r16_s3_tempo` | `battle_park` (**HELD-OUT**) | `P0` | `92-0-8` | **92.00%** [85.0, 95.9] | 14.51 | 7.0% | 7.0% | 1.0% | 0.01 | 0.02 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `r16_s3_tempo` | **98.50%** | `1970-0-30` | [97.9, 99.0] | `FarmAllOut` (93.5%) | 14.86 | 34.0% | 0.1% | 0.000 | 0.000 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r16_s3_tempo` | `c3_t128_fork25` | `318-0-82` | **79.50%** | [75.2, 83.5] | 80.5% / 78.5% | `+2.0pp` (`+0.49`) | 12.96 |
| `r16_s3_tempo` | `c3_post_e2_cross_t128` | `398-0-2` | **99.50%** | [98.8, 100.0] | 99.5% / 99.5% | `+0.0pp` (`+0.00`) | 13.36 |
| `r16_s3_tempo` | `s1_stage2_unlocked` | `386-0-14` | **96.50%** | [94.5, 98.2] | 95.5% / 97.5% | `-2.0pp` (`-1.09`) | 13.35 |
| `r16_s3_tempo` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.87 |
| **`r16_s3_tempo` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **91.83%** | — | — | mean \|skew\|=`1.33pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `r16_s3_tempo` | `c3_t256_fork25` | `368-0-32` | **92.00%** | [89.2, 94.5] | `-1.0pp` | 26.61 | 64.5% | 8.16 | 0.01 |
| `r16_s3_tempo` | `v5_randlock_anchor` | `302-0-98` | **75.50%** | [71.5, 79.5] | `-1.0pp` | 29.92 | 71.8% | 17.41 | 0.01 |

