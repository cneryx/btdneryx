# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T05:36:57Z` | **Elapsed:** `469.1s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=154001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`post_main_deploy_minimax`** | True-Sampled Ensemble (`eff_supp=2.310`) | 4 members | `r14_s2_jugg`=3.80% (obs=1102, ep_lk=False), `r14_s4_early`=3.80% (obs=1102, ep_lk=False), `r15_s1_gen`=42.22% (obs=1102, ep_lk=False), `r15_s3_tempo`=50.17% (obs=1102, ep_lk=False) |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `post_main_deploy_minimax` | `779-1-120` \| **86.61%** [84.2, 88.7] / [84.4, 88.7] | **94.81%** [93.0, 96.2] | **95.50%** [93.7, 96.8] | `96/84` (90.0%) | `4/38` (21.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `post_main_deploy_minimax` |
| :--- | :---: |
| `indoor_pools` | `96 / 96` (96-0-4) |
| `off_piste` | `100 / 92` (96-0-4) |
| `zen_garden` | `98 / 94` (96-0-4) |
| `mountain_pass` | `100 / 100` (100-0-0) |
| `hydro_dam` | `98 / 88` (93-0-7) |
| `shipwreck` | `100 / 96` (98-0-2) |
| `yin_yang` | `86 / 93` (89-1-10) |
| `battle_river` | `96 / 84` (90-0-10) |
| `bloon_circles` | `4 / 38` (21-0-79) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `post_main_deploy_minimax` | `1433-1-66` \| **95.57%** [94.4, 96.5] / [94.5, 96.6] | 96.07% | 95.07% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `post_main_deploy_minimax` |
| :--- | :---: |
| `ink_blot` | `98 / 96` (97-0-3) |
| `mine` | `100 / 86` (93-0-7) |
| `leaky_pipes` | `97 / 98` (97-1-2) |
| `temple` | `96 / 96` (96-0-4) |
| `space_station` | `94 / 98` (96-0-4) |
| `the_rift` | `98 / 94` (96-0-4) |
| `ice_flow` | `94 / 100` (97-0-3) |
| `wizard_s_keep` | `86 / 98` (92-0-8) |
| `celtic_knot` | `100 / 100` (100-0-0) |
| `snowy_castle` | `98 / 90` (94-0-6) |
| `wattle_resorts` | `82 / 96` (89-0-11) |
| `bottomless_pit` | `100 / 100` (100-0-0) |
| `dungeon` | `100 / 94` (97-0-3) |
| `treasure_hunt` | `98 / 98` (98-0-2) |
| `mayan_temple` | `100 / 82` (91-0-9) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `post_main_deploy_minimax` | **86.61%** (`779-1-120`) [84.2, 88.7] | **94.81%** (`758-1-41`) [93.0, 96.2] | **95.50%** (`668-1-31`) [93.7, 96.8] | **90.00%** (`90-0-10`) [82.6, 94.5] | **21.00%** (`21-0-79`) [14.2, 30.0] | **76.00%** (`76-0-24`) [66.8, 83.3] | **95.57%** (`1433-1-66`) [94.4, 96.5] | **91.56%** (`2288-2-210`) [90.4, 92.6] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `post_main_deploy_minimax` | `offside` (in-pool) | `P0` | `400-0-0` | **100.00%** [99.0, 100.0] | 14.09 | 1.8% | 0.5% | 1.5% | 0.00 | 0.00 |
| `post_main_deploy_minimax` | `concrete_alley` (in-pool) | `P0` | `93-0-7` | **93.00%** [86.2, 96.6] | 16.39 | 48.0% | 25.0% | 1.0% | 0.00 | 0.00 |
| `post_main_deploy_minimax` | `water_hazard` (in-pool) | `P0` | `91-0-9` | **91.00%** [83.8, 95.2] | 15.76 | 33.0% | 0.0% | 2.0% | 0.00 | 0.00 |
| `post_main_deploy_minimax` | `battle_park` (**HELD-OUT**) | `P0` | `76-0-24` | **76.00%** [66.8, 83.3] | 20.76 | 42.0% | 42.0% | 2.0% | 0.00 | 0.01 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `post_main_deploy_minimax` | **98.30%** | `1966-0-34` | [97.6, 98.8] | `TFW` (89.5%) | 15.19 | 38.7% | 0.6% | 0.000 | 0.000 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `post_main_deploy_minimax` | `c3_t128_fork25` | `371-1-28` | **92.88%** | [90.1, 95.4] | 92.5% / 93.2% | `-0.8pp` (`-0.29`) | 12.96 |
| `post_main_deploy_minimax` | `c3_post_e2_cross_t128` | `382-0-18` | **95.50%** | [93.2, 97.5] | 95.5% / 95.5% | `+0.0pp` (`+0.00`) | 13.48 |
| `post_main_deploy_minimax` | `s1_stage2_unlocked` | `372-0-28` | **93.00%** | [90.2, 95.5] | 92.5% / 93.5% | `-1.0pp` (`-0.39`) | 13.33 |
| `post_main_deploy_minimax` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 13.01 |
| **`post_main_deploy_minimax` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **93.79%** | — | — | mean \|skew\|=`0.58pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `post_main_deploy_minimax` | `c3_t256_fork25` | `349-0-51` | **87.25%** | [83.8, 90.5] | `+2.5pp` | 26.35 | 59.0% | 7.87 | 0.07 |
| `post_main_deploy_minimax` | `v5_randlock_anchor` | `217-2-181` | **54.50%** | [49.8, 59.2] | `+3.5pp` | 29.77 | 69.0% | 18.18 | 0.05 |

## 6. True-Sampled Ensemble Per-Member Breakdown

### Ensemble `post_main_deploy_minimax` (`eff_support=2.310`)

| Suite / Match | Member | Target Wt | Sampled N (Emp Wt) | `W-D-L` | Member WR% [Wilson 95% CI] |
| :--- | :--- | ---: | :---: | :---: | :---: |
| `ood9` | `r14_s2_jugg` | 3.80% | 35 (3.9%) | `22-1-12` | 64.29% [47.7, 78.0] |
| `ood9` | `r14_s4_early` | 3.80% | 26 (2.9%) | `17-0-9` | 65.38% [46.2, 80.6] |
| `ood9` | `r15_s1_gen` | 42.22% | 402 (44.7%) | `362-0-40` | 90.05% [86.7, 92.6] |
| `ood9` | `r15_s3_tempo` | 50.17% | 437 (48.6%) | `378-0-59` | 86.50% [83.0, 89.4] |
| `dfa_ref:offside` | `r14_s2_jugg` | 3.80% | 16 (4.0%) | `16-0-0` | 100.00% [80.6, 100.0] |
| `dfa_ref:offside` | `r14_s4_early` | 3.80% | 12 (3.0%) | `12-0-0` | 100.00% [75.8, 100.0] |
| `dfa_ref:offside` | `r15_s1_gen` | 42.22% | 171 (42.8%) | `171-0-0` | 100.00% [97.8, 100.0] |
| `dfa_ref:offside` | `r15_s3_tempo` | 50.17% | 201 (50.2%) | `201-0-0` | 100.00% [98.1, 100.0] |
| `dfa_ref:concrete_alley` | `r14_s2_jugg` | 3.80% | 7 (7.0%) | `6-0-1` | 85.71% [48.7, 97.4] |
| `dfa_ref:concrete_alley` | `r14_s4_early` | 3.80% | 5 (5.0%) | `0-0-5` | 0.00% [0.0, 43.5] |
| `dfa_ref:concrete_alley` | `r15_s1_gen` | 42.22% | 50 (50.0%) | `49-0-1` | 98.00% [89.5, 99.7] |
| `dfa_ref:concrete_alley` | `r15_s3_tempo` | 50.17% | 38 (38.0%) | `38-0-0` | 100.00% [90.8, 100.0] |
| `dfa_ref:water_hazard` | `r14_s2_jugg` | 3.80% | 7 (7.0%) | `5-0-2` | 71.43% [35.9, 91.8] |
| `dfa_ref:water_hazard` | `r14_s4_early` | 3.80% | 4 (4.0%) | `0-0-4` | 0.00% [0.0, 49.0] |
| `dfa_ref:water_hazard` | `r15_s1_gen` | 42.22% | 44 (44.0%) | `43-0-1` | 97.73% [88.2, 99.6] |
| `dfa_ref:water_hazard` | `r15_s3_tempo` | 50.17% | 45 (45.0%) | `43-0-2` | 95.56% [85.2, 98.8] |
| `dfa_ref:battle_park` | `r14_s2_jugg` | 3.80% | 5 (5.0%) | `1-0-4` | 20.00% [3.6, 62.5] |
| `dfa_ref:battle_park` | `r14_s4_early` | 3.80% | 6 (6.0%) | `0-0-6` | 0.00% [0.0, 39.0] |
| `dfa_ref:battle_park` | `r15_s1_gen` | 42.22% | 47 (47.0%) | `47-0-0` | 100.00% [92.4, 100.0] |
| `dfa_ref:battle_park` | `r15_s3_tempo` | 50.17% | 42 (42.0%) | `28-0-14` | 66.67% [51.5, 79.0] |
| `gauntlet` | `r14_s2_jugg` | 3.80% | 73 (3.6%) | `73-0-0` | 100.00% [95.0, 100.0] |
| `gauntlet` | `r14_s4_early` | 3.80% | 64 (3.2%) | `63-0-1` | 98.44% [91.7, 99.7] |
| `gauntlet` | `r15_s1_gen` | 42.22% | 847 (42.4%) | `826-0-21` | 97.52% [96.2, 98.4] |
| `gauntlet` | `r15_s3_tempo` | 50.17% | 1016 (50.8%) | `1004-0-12` | 98.82% [98.0, 99.3] |
| `v4:c3_t128_fork25` | `r14_s2_jugg` | 3.80% | 13 (3.2%) | `7-0-6` | 53.85% [29.1, 76.8] |
| `v4:c3_t128_fork25` | `r14_s4_early` | 3.80% | 16 (4.0%) | `8-0-8` | 50.00% [28.0, 72.0] |
| `v4:c3_t128_fork25` | `r15_s1_gen` | 42.22% | 165 (41.2%) | `161-0-4` | 97.58% [93.9, 99.0] |
| `v4:c3_t128_fork25` | `r15_s3_tempo` | 50.17% | 206 (51.5%) | `195-1-10` | 94.90% [91.0, 97.2] |
| `v4:c3_post_e2_cross_t128` | `r14_s2_jugg` | 3.80% | 9 (2.2%) | `8-0-1` | 88.89% [56.5, 98.0] |
| `v4:c3_post_e2_cross_t128` | `r14_s4_early` | 3.80% | 18 (4.5%) | `7-0-11` | 38.89% [20.3, 61.4] |
| `v4:c3_post_e2_cross_t128` | `r15_s1_gen` | 42.22% | 162 (40.5%) | `160-0-2` | 98.77% [95.6, 99.7] |
| `v4:c3_post_e2_cross_t128` | `r15_s3_tempo` | 50.17% | 211 (52.8%) | `207-0-4` | 98.10% [95.2, 99.3] |
| `v4:s1_stage2_unlocked` | `r14_s2_jugg` | 3.80% | 15 (3.8%) | `11-0-4` | 73.33% [48.0, 89.1] |
| `v4:s1_stage2_unlocked` | `r14_s4_early` | 3.80% | 11 (2.8%) | `0-0-11` | 0.00% [0.0, 25.9] |
| `v4:s1_stage2_unlocked` | `r15_s1_gen` | 42.22% | 159 (39.8%) | `158-0-1` | 99.37% [96.5, 99.9] |
| `v4:s1_stage2_unlocked` | `r15_s3_tempo` | 50.17% | 215 (53.8%) | `203-0-12` | 94.42% [90.5, 96.8] |
| `v4:baked_W` | `r14_s2_jugg` | 3.80% | 15 (3.8%) | `15-0-0` | 100.00% [79.6, 100.0] |
| `v4:baked_W` | `r14_s4_early` | 3.80% | 14 (3.5%) | `14-0-0` | 100.00% [78.5, 100.0] |
| `v4:baked_W` | `r15_s1_gen` | 42.22% | 186 (46.5%) | `186-0-0` | 100.00% [98.0, 100.0] |
| `v4:baked_W` | `r15_s3_tempo` | 50.17% | 185 (46.2%) | `185-0-0` | 100.00% [98.0, 100.0] |
| `forks:c3_t256_fork25` | `r14_s2_jugg` | 3.80% | 15 (3.8%) | `10-0-5` | 66.67% [41.7, 84.8] |
| `forks:c3_t256_fork25` | `r14_s4_early` | 3.80% | 12 (3.0%) | `7-0-5` | 58.33% [31.9, 80.7] |
| `forks:c3_t256_fork25` | `r15_s1_gen` | 42.22% | 176 (44.0%) | `163-0-13` | 92.61% [87.8, 95.6] |
| `forks:c3_t256_fork25` | `r15_s3_tempo` | 50.17% | 197 (49.2%) | `169-0-28` | 85.79% [80.2, 90.0] |
| `forks:v5_randlock_anchor` | `r14_s2_jugg` | 3.80% | 18 (4.5%) | `5-0-13` | 27.78% [12.5, 50.9] |
| `forks:v5_randlock_anchor` | `r14_s4_early` | 3.80% | 16 (4.0%) | `7-1-8` | 46.88% [25.5, 69.5] |
| `forks:v5_randlock_anchor` | `r15_s1_gen` | 42.22% | 173 (43.2%) | `101-1-71` | 58.67% [51.2, 65.7] |
| `forks:v5_randlock_anchor` | `r15_s3_tempo` | 50.17% | 193 (48.2%) | `104-0-89` | 53.89% [46.9, 60.8] |
| `ood_ext` | `r14_s2_jugg` | 3.80% | 54 (3.6%) | `42-0-12` | 77.78% [65.1, 86.8] |
| `ood_ext` | `r14_s4_early` | 3.80% | 56 (3.7%) | `34-1-21` | 61.61% [48.5, 73.2] |
| `ood_ext` | `r15_s1_gen` | 42.22% | 663 (44.2%) | `659-0-4` | 99.40% [98.5, 99.8] |
| `ood_ext` | `r15_s3_tempo` | 50.17% | 727 (48.5%) | `698-0-29` | 96.01% [94.3, 97.2] |
| `ood25` | `r14_s2_jugg` | 3.80% | 94 (3.8%) | `66-1-27` | 70.74% [60.9, 79.0] |
| `ood25` | `r14_s4_early` | 3.80% | 85 (3.4%) | `52-1-32` | 61.76% [51.1, 71.4] |
| `ood25` | `r15_s1_gen` | 42.22% | 1110 (44.4%) | `1056-0-54` | 95.14% [93.7, 96.2] |
| `ood25` | `r15_s3_tempo` | 50.17% | 1211 (48.4%) | `1114-0-97` | 91.99% [90.3, 93.4] |

