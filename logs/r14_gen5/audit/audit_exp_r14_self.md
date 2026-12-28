# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T00:00:35Z` | **Elapsed:** `179.4s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=144001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`exp_r14_self`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=650, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r14_gen5\end_league\exp_r14_self.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `exp_r14_self` | `648-0-252` \| **72.00%** [69.0, 74.8] / [68.9, 74.9] | **80.88%** [78.0, 83.5] | **86.57%** [83.8, 88.9] | `66/16` (41.0%) | `2/0` (1.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `exp_r14_self` |
| :--- | :---: |
| `indoor_pools` | `96 / 98` (97-0-3) |
| `off_piste` | `94 / 96` (95-0-5) |
| `zen_garden` | `98 / 82` (90-0-10) |
| `mountain_pass` | `82 / 94` (88-0-12) |
| `hydro_dam` | `90 / 64` (77-0-23) |
| `shipwreck` | `96 / 80` (88-0-12) |
| `yin_yang` | `62 / 80` (71-0-29) |
| `battle_river` | `66 / 16` (41-0-59) |
| `bloon_circles` | `2 / 0` (1-0-99) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `exp_r14_self` | `1210-4-286` \| **80.80%** [78.7, 82.7] / [78.8, 82.7] | 82.93% | 78.67% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `exp_r14_self` |
| :--- | :---: |
| `ink_blot` | `87 / 77` (81-2-17) |
| `mine` | `98 / 96` (97-0-3) |
| `leaky_pipes` | `96 / 100` (98-0-2) |
| `temple` | `92 / 72` (82-0-18) |
| `space_station` | `90 / 86` (88-0-12) |
| `the_rift` | `92 / 40` (66-0-34) |
| `ice_flow` | `68 / 100` (84-0-16) |
| `wizard_s_keep` | `61 / 55` (57-2-41) |
| `celtic_knot` | `86 / 98` (92-0-8) |
| `snowy_castle` | `90 / 86` (88-0-12) |
| `wattle_resorts` | `76 / 62` (69-0-31) |
| `bottomless_pit` | `86 / 90` (88-0-12) |
| `dungeon` | `76 / 80` (78-0-22) |
| `treasure_hunt` | `86 / 86` (86-0-14) |
| `mayan_temple` | `60 / 52` (56-0-44) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp_r14_self` | **72.00%** (`648-0-252`) [69.0, 74.8] | **80.88%** (`647-0-153`) [78.0, 83.5] | **86.57%** (`606-0-94`) [83.8, 88.9] | **41.00%** (`41-0-59`) [31.9, 50.8] | **1.00%** (`1-0-99`) [0.2, 5.5] | **47.00%** (`47-0-53`) [37.5, 56.7] | **80.80%** (`1210-4-286`) [78.7, 82.7] | **76.28%** (`1905-4-591`) [74.6, 77.9] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp_r14_self` | `offside` (in-pool) | `P0` | `351-0-49` | **87.75%** [84.2, 90.6] | 15.50 | 26.2% | 0.0% | 3.5% | 0.00 | 0.00 |
| `exp_r14_self` | `concrete_alley` (in-pool) | `P0` | `26-0-74` | **26.00%** [18.4, 35.4] | 14.51 | 3.0% | 0.0% | 3.0% | 0.00 | 0.00 |
| `exp_r14_self` | `water_hazard` (in-pool) | `P0` | `14-0-86` | **14.00%** [8.5, 22.1] | 15.00 | 14.0% | 0.0% | 12.0% | 0.00 | 0.01 |
| `exp_r14_self` | `battle_park` (**HELD-OUT**) | `P0` | `6-0-94` | **6.00%** [2.8, 12.5] | 14.81 | 10.0% | 0.0% | 4.0% | 0.00 | 0.00 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `exp_r14_self` | **95.28%** | `1905-1-94` | [94.3, 96.1] | `GreedyBot` (79.2%) | 15.01 | 32.6% | 6.0% | 0.001 | 0.004 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `exp_r14_self` | `c3_t128_fork25` | `362-0-38` | **90.50%** | [87.5, 93.2] | 92.0% / 89.0% | `+3.0pp` (`+1.02`) | 12.91 |
| `exp_r14_self` | `c3_post_e2_cross_t128` | `352-0-48` | **88.00%** | [84.8, 91.2] | 89.0% / 87.0% | `+2.0pp` (`+0.61`) | 13.20 |
| `exp_r14_self` | `s1_stage2_unlocked` | `369-0-31` | **92.25%** | [89.5, 95.0] | 95.0% / 89.5% | `+5.5pp` (`+2.06`) | 13.05 |
| `exp_r14_self` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 13.15 |
| **`exp_r14_self` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **90.25%** | — | — | mean \|skew\|=`3.50pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `exp_r14_self` | `c3_t256_fork25` | `339-0-61` | **84.75%** | [81.2, 88.2] | `+8.5pp` | 25.30 | 57.2% | 5.95 | 0.10 |
| `exp_r14_self` | `v5_randlock_anchor` | `160-0-240` | **40.00%** | [35.2, 45.0] | `+0.0pp` | 27.93 | 66.0% | 12.46 | 0.07 |

