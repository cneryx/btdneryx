# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T11:59:58Z` | **Elapsed:** `210.5s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=164001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`exp_r16_self`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=650, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r16_gen7\end_league\exp_r16_self.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `exp_r16_self` | `655-3-242` \| **72.94%** [70.0, 75.7] / [70.0, 75.8] | **78.31%** [75.3, 81.0] | **86.29%** [83.5, 88.6] | `33/12` (22.5%) | `12/48` (30.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `exp_r16_self` |
| :--- | :---: |
| `indoor_pools` | `98 / 98` (98-0-2) |
| `off_piste` | `100 / 94` (97-0-3) |
| `zen_garden` | `98 / 100` (99-0-1) |
| `mountain_pass` | `89 / 92` (90-1-9) |
| `hydro_dam` | `57 / 42` (49-1-50) |
| `shipwreck` | `96 / 96` (96-0-4) |
| `yin_yang` | `58 / 90` (74-0-26) |
| `battle_river` | `33 / 12` (22-1-77) |
| `bloon_circles` | `12 / 48` (30-0-70) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `exp_r16_self` | `1161-4-335` \| **77.53%** [75.3, 79.6] / [75.5, 79.6] | 80.07% | 75.00% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `exp_r16_self` |
| :--- | :---: |
| `ink_blot` | `94 / 100` (97-0-3) |
| `mine` | `100 / 98` (99-0-1) |
| `leaky_pipes` | `98 / 98` (98-0-2) |
| `temple` | `86 / 81` (83-1-16) |
| `space_station` | `84 / 98` (91-0-9) |
| `the_rift` | `90 / 48` (69-0-31) |
| `ice_flow` | `100 / 96` (98-0-2) |
| `wizard_s_keep` | `49 / 50` (49-1-50) |
| `celtic_knot` | `84 / 90` (87-0-13) |
| `snowy_castle` | `98 / 86` (92-0-8) |
| `wattle_resorts` | `58 / 49` (53-1-46) |
| `bottomless_pit` | `68 / 77` (72-1-27) |
| `dungeon` | `78 / 46` (62-0-38) |
| `treasure_hunt` | `60 / 70` (65-0-35) |
| `mayan_temple` | `54 / 38` (46-0-54) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp_r16_self` | **72.94%** (`655-3-242`) [70.0, 75.7] | **78.31%** (`625-3-172`) [75.3, 81.0] | **86.29%** (`603-2-95`) [83.5, 88.6] | **22.50%** (`22-1-77`) [15.4, 31.6] | **30.00%** (`30-0-70`) [21.9, 39.6] | **35.00%** (`35-0-65`) [26.4, 44.8] | **77.53%** (`1161-4-335`) [75.3, 79.6] | **74.18%** (`1851-7-642`) [72.4, 75.9] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp_r16_self` | `offside` (in-pool) | `P0` | `347-0-53` | **86.75%** [83.1, 89.7] | 15.06 | 19.8% | 0.0% | 0.5% | 0.00 | 0.00 |
| `exp_r16_self` | `concrete_alley` (in-pool) | `P0` | `30-0-70` | **30.00%** [21.9, 39.6] | 19.69 | 63.0% | 30.0% | 1.0% | 0.00 | 0.00 |
| `exp_r16_self` | `water_hazard` (in-pool) | `P0` | `20-0-80` | **20.00%** [13.3, 28.9] | 16.42 | 47.0% | 0.0% | 0.0% | 0.00 | 0.00 |
| `exp_r16_self` | `battle_park` (**HELD-OUT**) | `P0` | `52-0-48` | **52.00%** [42.3, 61.5] | 25.55 | 84.0% | 74.0% | 3.0% | 0.00 | 0.00 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `exp_r16_self` | **92.00%** | `1840-0-160` | [90.7, 93.1] | `GreedyBot` (77.0%) | 15.67 | 36.4% | 0.1% | 0.000 | 0.001 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `exp_r16_self` | `c3_t128_fork25` | `391-0-9` | **97.75%** | [96.2, 99.0] | 99.0% / 96.5% | `+2.5pp` (`+1.69`) | 13.14 |
| `exp_r16_self` | `c3_post_e2_cross_t128` | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 13.24 |
| `exp_r16_self` | `s1_stage2_unlocked` | `392-0-8` | **98.00%** | [96.5, 99.2] | 98.5% / 97.5% | `+1.0pp` (`+0.71`) | 13.39 |
| `exp_r16_self` | `baked_W` _(canary)_ | `398-0-2` | **99.50%** | [98.8, 100.0] | 100.0% / 99.0% | `+1.0pp` (`+1.42`) | 13.72 |
| **`exp_r16_self` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **98.58%** | — | — | mean \|skew\|=`1.17pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `exp_r16_self` | `c3_t256_fork25` | `293-1-106` | **73.38%** | [68.8, 78.0] | `-1.8pp` | 26.05 | 61.0% | 6.41 | 0.01 |
| `exp_r16_self` | `v5_randlock_anchor` | `221-0-179` | **55.25%** | [50.5, 60.0] | `+0.5pp` | 28.07 | 68.8% | 10.79 | 0.01 |

