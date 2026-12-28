# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T12:03:09Z` | **Elapsed:** `190.0s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=164001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`exp_r16_cross`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=650, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r16_gen7\end_league\exp_r16_cross.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `exp_r16_cross` | `445-0-455` \| **49.44%** [46.2, 52.7] / [46.2, 52.7] | **55.62%** [52.2, 59.0] | **58.86%** [55.2, 62.4] | `58/8` (33.0%) | `0/0` (0.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `exp_r16_cross` |
| :--- | :---: |
| `indoor_pools` | `36 / 30` (33-0-67) |
| `off_piste` | `90 / 24` (57-0-43) |
| `zen_garden` | `68 / 48` (58-0-42) |
| `mountain_pass` | `50 / 66` (58-0-42) |
| `hydro_dam` | `80 / 56` (68-0-32) |
| `shipwreck` | `90 / 72` (81-0-19) |
| `yin_yang` | `66 / 48` (57-0-43) |
| `battle_river` | `58 / 8` (33-0-67) |
| `bloon_circles` | `0 / 0` (0-0-100) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `exp_r16_cross` | `1010-1-489` \| **67.37%** [65.0, 69.7] / [64.9, 69.7] | 74.07% | 60.67% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `exp_r16_cross` |
| :--- | :---: |
| `ink_blot` | `75 / 52` (63-1-36) |
| `mine` | `76 / 34` (55-0-45) |
| `leaky_pipes` | `78 / 62` (70-0-30) |
| `temple` | `94 / 62` (78-0-22) |
| `space_station` | `76 / 64` (70-0-30) |
| `the_rift` | `82 / 58` (70-0-30) |
| `ice_flow` | `70 / 82` (76-0-24) |
| `wizard_s_keep` | `54 / 74` (64-0-36) |
| `celtic_knot` | `72 / 66` (69-0-31) |
| `snowy_castle` | `80 / 78` (79-0-21) |
| `wattle_resorts` | `64 / 48` (56-0-44) |
| `bottomless_pit` | `80 / 72` (76-0-24) |
| `dungeon` | `76 / 46` (61-0-39) |
| `treasure_hunt` | `72 / 74` (73-0-27) |
| `mayan_temple` | `62 / 38` (50-0-50) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp_r16_cross` | **49.44%** (`445-0-455`) [46.2, 52.7] | **55.62%** (`445-0-355`) [52.2, 59.0] | **58.86%** (`412-0-288`) [55.2, 62.4] | **33.00%** (`33-0-67`) [24.6, 42.7] | **0.00%** (`0-0-100`) [0.0, 3.7] | **43.00%** (`43-0-57`) [33.7, 52.8] | **67.37%** (`1010-1-489`) [65.0, 69.7] | **59.94%** (`1498-1-1001`) [58.0, 61.8] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp_r16_cross` | `offside` (in-pool) | `P0` | `316-0-84` | **79.00%** [74.7, 82.7] | 15.90 | 34.8% | 0.0% | 6.5% | 0.00 | 0.00 |
| `exp_r16_cross` | `concrete_alley` (in-pool) | `P0` | `32-0-68` | **32.00%** [23.7, 41.7] | 14.65 | 10.0% | 0.0% | 8.0% | 0.00 | 0.02 |
| `exp_r16_cross` | `water_hazard` (in-pool) | `P0` | `18-0-82` | **18.00%** [11.7, 26.7] | 15.38 | 30.0% | 0.0% | 14.0% | 0.00 | 0.01 |
| `exp_r16_cross` | `battle_park` (**HELD-OUT**) | `P0` | `17-0-83` | **17.00%** [10.9, 25.6] | 15.85 | 30.0% | 2.0% | 6.0% | 0.00 | 0.00 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `exp_r16_cross` | **91.62%** | `1832-1-167` | [90.3, 92.8] | `GreedyBot` (71.0%) | 15.40 | 38.5% | 2.6% | 0.000 | 0.001 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `exp_r16_cross` | `c3_t128_fork25` | `279-0-121` | **69.75%** | [65.0, 74.5] | 72.0% / 67.5% | `+4.5pp` (`+0.98`) | 12.72 |
| `exp_r16_cross` | `c3_post_e2_cross_t128` | `381-0-19` | **95.25%** | [93.0, 97.2] | 97.0% / 93.5% | `+3.5pp` (`+1.65`) | 13.40 |
| `exp_r16_cross` | `s1_stage2_unlocked` | `246-0-154` | **61.50%** | [56.8, 66.2] | 64.0% / 59.0% | `+5.0pp` (`+1.03`) | 12.67 |
| `exp_r16_cross` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 13.11 |
| **`exp_r16_cross` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **75.50%** | — | — | mean \|skew\|=`4.33pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `exp_r16_cross` | `c3_t256_fork25` | `313-1-86` | **78.38%** | [74.8, 82.0] | `+1.8pp` | 25.17 | 55.2% | 5.99 | 0.07 |
| `exp_r16_cross` | `v5_randlock_anchor` | `173-0-227` | **43.25%** | [38.7, 48.0] | `-1.5pp` | 27.79 | 67.0% | 11.88 | 0.07 |

