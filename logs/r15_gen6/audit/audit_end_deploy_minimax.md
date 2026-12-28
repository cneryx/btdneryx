# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T05:43:51Z` | **Elapsed:** `412.5s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=154001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`end_deploy_minimax`** | True-Sampled Ensemble (`eff_supp=2.289`) | 3 members | `r14_s2_jugg`=59.14% (obs=1102, ep_lk=False), `r14_s3_tempo`=24.64% (obs=1102, ep_lk=False), `r15_s3_tempo`=16.22% (obs=1102, ep_lk=False) |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `end_deploy_minimax` | `677-2-221` \| **75.33%** [72.4, 78.0] / [72.6, 78.1] | **83.75%** [81.0, 86.1] | **87.71%** [85.1, 89.9] | `48/64` (56.0%) | `2/14` (8.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `end_deploy_minimax` |
| :--- | :---: |
| `indoor_pools` | `80 / 88` (84-0-16) |
| `off_piste` | `88 / 94` (91-0-9) |
| `zen_garden` | `98 / 98` (98-0-2) |
| `mountain_pass` | `88 / 98` (93-0-7) |
| `hydro_dam` | `86 / 72` (79-0-21) |
| `shipwreck` | `90 / 98` (94-0-6) |
| `yin_yang` | `70 / 80` (74-2-24) |
| `battle_river` | `48 / 64` (56-0-44) |
| `bloon_circles` | `2 / 14` (8-0-92) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `end_deploy_minimax` | `1259-4-237` \| **84.07%** [82.1, 85.8] / [82.2, 85.9] | 79.27% | 88.87% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `end_deploy_minimax` |
| :--- | :---: |
| `ink_blot` | `100 / 98` (99-0-1) |
| `mine` | `96 / 96` (96-0-4) |
| `leaky_pipes` | `98 / 100` (99-0-1) |
| `temple` | `77 / 86` (81-1-18) |
| `space_station` | `94 / 98` (96-0-4) |
| `the_rift` | `72 / 62` (67-0-33) |
| `ice_flow` | `88 / 98` (93-0-7) |
| `wizard_s_keep` | `47 / 80` (63-1-36) |
| `celtic_knot` | `80 / 100` (90-0-10) |
| `snowy_castle` | `88 / 86` (87-0-13) |
| `wattle_resorts` | `30 / 88` (59-0-41) |
| `bottomless_pit` | `79 / 90` (84-1-15) |
| `dungeon` | `90 / 87` (88-1-11) |
| `treasure_hunt` | `98 / 92` (95-0-5) |
| `mayan_temple` | `52 / 72` (62-0-38) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `end_deploy_minimax` | **75.33%** (`677-2-221`) [72.4, 78.0] | **83.75%** (`669-2-129`) [81.0, 86.1] | **87.71%** (`613-2-85`) [85.1, 89.9] | **56.00%** (`56-0-44`) [46.2, 65.3] | **8.00%** (`8-0-92`) [4.1, 15.0] | **62.00%** (`62-0-38`) [52.2, 70.9] | **84.07%** (`1259-4-237`) [82.1, 85.8] | **80.04%** (`1998-6-496`) [78.4, 81.6] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `end_deploy_minimax` | `offside` (in-pool) | `P0` | `398-0-2` | **99.50%** [98.2, 99.9] | 13.51 | 1.0% | 0.0% | 5.5% | 0.00 | 0.00 |
| `end_deploy_minimax` | `concrete_alley` (in-pool) | `P0` | `84-0-16` | **84.00%** [75.6, 89.9] | 13.27 | 0.0% | 0.0% | 7.0% | 0.00 | 0.01 |
| `end_deploy_minimax` | `water_hazard` (in-pool) | `P0` | `75-0-25` | **75.00%** [65.7, 82.5] | 13.89 | 5.0% | 0.0% | 24.0% | 0.00 | 0.02 |
| `end_deploy_minimax` | `battle_park` (**HELD-OUT**) | `P0` | `50-0-50` | **50.00%** [40.4, 59.6] | 14.02 | 2.0% | 2.0% | 32.0% | 0.00 | 0.01 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `end_deploy_minimax` | **98.62%** | `1972-1-27` | [98.0, 99.0] | `GreedyBot` (94.0%) | 15.09 | 36.1% | 2.0% | 0.000 | 0.000 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `end_deploy_minimax` | `c3_t128_fork25` | `313-0-87` | **78.25%** | [74.2, 82.2] | 77.0% / 79.5% | `-2.5pp` (`-0.61`) | 12.94 |
| `end_deploy_minimax` | `c3_post_e2_cross_t128` | `351-1-48` | **87.88%** | [84.5, 91.0] | 88.8% / 87.0% | `+1.8pp` (`+0.54`) | 13.27 |
| `end_deploy_minimax` | `s1_stage2_unlocked` | `348-0-52` | **87.00%** | [83.5, 90.2] | 87.0% / 87.0% | `+0.0pp` (`+0.00`) | 13.49 |
| `end_deploy_minimax` | `baked_W` _(canary)_ | `399-0-1` | **99.75%** | [99.2, 100.0] | 99.5% / 100.0% | `-0.5pp` (`-1.00`) | 13.30 |
| **`end_deploy_minimax` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **84.38%** | — | — | mean \|skew\|=`1.42pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `end_deploy_minimax` | `c3_t256_fork25` | `320-0-80` | **80.00%** | [76.0, 83.8] | `+8.0pp` | 24.97 | 56.2% | 5.43 | 0.06 |
| `end_deploy_minimax` | `v5_randlock_anchor` | `186-1-213` | **46.62%** | [41.6, 51.5] | `+1.2pp` | 27.05 | 62.0% | 10.03 | 0.04 |

## 6. True-Sampled Ensemble Per-Member Breakdown

### Ensemble `end_deploy_minimax` (`eff_support=2.289`)

| Suite / Match | Member | Target Wt | Sampled N (Emp Wt) | `W-D-L` | Member WR% [Wilson 95% CI] |
| :--- | :--- | ---: | :---: | :---: | :---: |
| `ood9` | `r14_s2_jugg` | 59.14% | 537 (59.7%) | `378-1-158` | 70.48% [66.5, 74.2] |
| `ood9` | `r14_s3_tempo` | 24.64% | 210 (23.3%) | `162-1-47` | 77.38% [71.3, 82.5] |
| `ood9` | `r15_s3_tempo` | 16.22% | 153 (17.0%) | `137-0-16` | 89.54% [83.7, 93.5] |
| `dfa_ref:offside` | `r14_s2_jugg` | 59.14% | 233 (58.2%) | `231-0-2` | 99.14% [96.9, 99.8] |
| `dfa_ref:offside` | `r14_s3_tempo` | 24.64% | 108 (27.0%) | `108-0-0` | 100.00% [96.6, 100.0] |
| `dfa_ref:offside` | `r15_s3_tempo` | 16.22% | 59 (14.8%) | `59-0-0` | 100.00% [93.9, 100.0] |
| `dfa_ref:concrete_alley` | `r14_s2_jugg` | 59.14% | 67 (67.0%) | `58-0-9` | 86.57% [76.4, 92.8] |
| `dfa_ref:concrete_alley` | `r14_s3_tempo` | 24.64% | 20 (20.0%) | `13-0-7` | 65.00% [43.3, 81.9] |
| `dfa_ref:concrete_alley` | `r15_s3_tempo` | 16.22% | 13 (13.0%) | `13-0-0` | 100.00% [77.2, 100.0] |
| `dfa_ref:water_hazard` | `r14_s2_jugg` | 59.14% | 59 (59.0%) | `40-0-19` | 67.80% [55.1, 78.3] |
| `dfa_ref:water_hazard` | `r14_s3_tempo` | 24.64% | 24 (24.0%) | `18-0-6` | 75.00% [55.1, 88.0] |
| `dfa_ref:water_hazard` | `r15_s3_tempo` | 16.22% | 17 (17.0%) | `17-0-0` | 100.00% [81.6, 100.0] |
| `dfa_ref:battle_park` | `r14_s2_jugg` | 59.14% | 63 (63.0%) | `34-0-29` | 53.97% [41.8, 65.7] |
| `dfa_ref:battle_park` | `r14_s3_tempo` | 24.64% | 25 (25.0%) | `11-0-14` | 44.00% [26.7, 62.9] |
| `dfa_ref:battle_park` | `r15_s3_tempo` | 16.22% | 12 (12.0%) | `5-0-7` | 41.67% [19.3, 68.0] |
| `gauntlet` | `r14_s2_jugg` | 59.14% | 1168 (58.4%) | `1151-1-16` | 98.59% [97.7, 99.1] |
| `gauntlet` | `r14_s3_tempo` | 24.64% | 487 (24.3%) | `477-0-10` | 97.95% [96.3, 98.9] |
| `gauntlet` | `r15_s3_tempo` | 16.22% | 345 (17.2%) | `344-0-1` | 99.71% [98.4, 100.0] |
| `v4:c3_t128_fork25` | `r14_s2_jugg` | 59.14% | 234 (58.5%) | `180-0-54` | 76.92% [71.1, 81.9] |
| `v4:c3_t128_fork25` | `r14_s3_tempo` | 24.64% | 106 (26.5%) | `78-0-28` | 73.58% [64.5, 81.0] |
| `v4:c3_t128_fork25` | `r15_s3_tempo` | 16.22% | 60 (15.0%) | `55-0-5` | 91.67% [81.9, 96.4] |
| `v4:c3_post_e2_cross_t128` | `r14_s2_jugg` | 59.14% | 230 (57.5%) | `198-1-31` | 86.30% [81.3, 90.2] |
| `v4:c3_post_e2_cross_t128` | `r14_s3_tempo` | 24.64% | 107 (26.8%) | `90-0-17` | 84.11% [76.0, 89.8] |
| `v4:c3_post_e2_cross_t128` | `r15_s3_tempo` | 16.22% | 63 (15.8%) | `63-0-0` | 100.00% [94.2, 100.0] |
| `v4:s1_stage2_unlocked` | `r14_s2_jugg` | 59.14% | 217 (54.2%) | `189-0-28` | 87.10% [82.0, 90.9] |
| `v4:s1_stage2_unlocked` | `r14_s3_tempo` | 24.64% | 106 (26.5%) | `86-0-20` | 81.13% [72.7, 87.4] |
| `v4:s1_stage2_unlocked` | `r15_s3_tempo` | 16.22% | 77 (19.2%) | `73-0-4` | 94.81% [87.4, 98.0] |
| `v4:baked_W` | `r14_s2_jugg` | 59.14% | 242 (60.5%) | `241-0-1` | 99.59% [97.7, 99.9] |
| `v4:baked_W` | `r14_s3_tempo` | 24.64% | 89 (22.2%) | `89-0-0` | 100.00% [95.9, 100.0] |
| `v4:baked_W` | `r15_s3_tempo` | 16.22% | 69 (17.2%) | `69-0-0` | 100.00% [94.7, 100.0] |
| `forks:c3_t256_fork25` | `r14_s2_jugg` | 59.14% | 240 (60.0%) | `182-0-58` | 75.83% [70.0, 80.8] |
| `forks:c3_t256_fork25` | `r14_s3_tempo` | 24.64% | 96 (24.0%) | `83-0-13` | 86.46% [78.2, 91.9] |
| `forks:c3_t256_fork25` | `r15_s3_tempo` | 16.22% | 64 (16.0%) | `55-0-9` | 85.94% [75.4, 92.4] |
| `forks:v5_randlock_anchor` | `r14_s2_jugg` | 59.14% | 247 (61.8%) | `92-0-155` | 37.25% [31.5, 43.4] |
| `forks:v5_randlock_anchor` | `r14_s3_tempo` | 24.64% | 87 (21.8%) | `52-0-35` | 59.77% [49.3, 69.5] |
| `forks:v5_randlock_anchor` | `r15_s3_tempo` | 16.22% | 66 (16.5%) | `42-1-23` | 64.39% [52.3, 74.9] |
| `ood_ext` | `r14_s2_jugg` | 59.14% | 893 (59.5%) | `701-4-188` | 78.72% [75.9, 81.3] |
| `ood_ext` | `r14_s3_tempo` | 24.64% | 380 (25.3%) | `339-0-41` | 89.21% [85.7, 92.0] |
| `ood_ext` | `r15_s3_tempo` | 16.22% | 227 (15.1%) | `219-0-8` | 96.48% [93.2, 98.2] |
| `ood25` | `r14_s2_jugg` | 59.14% | 1494 (59.8%) | `1115-5-374` | 74.80% [72.5, 76.9] |
| `ood25` | `r14_s3_tempo` | 24.64% | 610 (24.4%) | `516-1-93` | 84.67% [81.6, 87.3] |
| `ood25` | `r15_s3_tempo` | 16.22% | 396 (15.8%) | `367-0-29` | 92.68% [89.7, 94.8] |

