# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T12:16:30Z` | **Elapsed:** `798.9s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=164001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`post_wave_b_deploy_minimax`** | True-Sampled Ensemble (`eff_supp=3.831`) | 7 members | `r14_s2_jugg`=1.38% (obs=1102, ep_lk=False), `r14_s3_tempo`=30.67% (obs=1102, ep_lk=False), `r16_s1_gen`=7.84% (obs=1102, ep_lk=False), `r16_s2_moab`=6.46% (obs=1102, ep_lk=False), `r16_s4_early`=7.84% (obs=1102, ep_lk=False), `r16_s5_counter_a`=7.84% (obs=1102, ep_lk=False), `r16_s6_counter_b`=37.97% (obs=1102, ep_lk=False) |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `post_wave_b_deploy_minimax` | `743-1-156` \| **82.61%** [80.0, 85.0] / [80.1, 84.9] | **88.81%** [86.4, 90.8] | **91.21%** [88.9, 93.1] | `92/52` (72.0%) | `10/56` (33.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `post_wave_b_deploy_minimax` |
| :--- | :---: |
| `indoor_pools` | `86 / 98` (92-0-8) |
| `off_piste` | `94 / 98` (96-0-4) |
| `zen_garden` | `94 / 96` (95-0-5) |
| `mountain_pass` | `88 / 98` (93-0-7) |
| `hydro_dam` | `86 / 74` (80-0-20) |
| `shipwreck` | `98 / 96` (97-0-3) |
| `yin_yang` | `84 / 87` (85-1-14) |
| `battle_river` | `92 / 52` (72-0-28) |
| `bloon_circles` | `10 / 56` (33-0-67) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `post_wave_b_deploy_minimax` | `1342-2-156` \| **89.53%** [87.9, 91.0] / [87.9, 91.0] | 88.53% | 90.53% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `post_wave_b_deploy_minimax` |
| :--- | :---: |
| `ink_blot` | `89 / 88` (88-1-11) |
| `mine` | `100 / 98` (99-0-1) |
| `leaky_pipes` | `80 / 94` (87-0-13) |
| `temple` | `94 / 86` (90-0-10) |
| `space_station` | `88 / 96` (92-0-8) |
| `the_rift` | `84 / 86` (85-0-15) |
| `ice_flow` | `86 / 100` (93-0-7) |
| `wizard_s_keep` | `67 / 100` (83-1-16) |
| `celtic_knot` | `100 / 100` (100-0-0) |
| `snowy_castle` | `94 / 84` (89-0-11) |
| `wattle_resorts` | `82 / 76` (79-0-21) |
| `bottomless_pit` | `84 / 86` (85-0-15) |
| `dungeon` | `98 / 90` (94-0-6) |
| `treasure_hunt` | `92 / 88` (90-0-10) |
| `mayan_temple` | `90 / 86` (88-0-12) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `post_wave_b_deploy_minimax` | **82.61%** (`743-1-156`) [80.0, 85.0] | **88.81%** (`710-1-89`) [86.4, 90.8] | **91.21%** (`638-1-61`) [88.9, 93.1] | **72.00%** (`72-0-28`) [62.5, 79.9] | **33.00%** (`33-0-67`) [24.6, 42.7] | **72.00%** (`72-0-28`) [62.5, 79.9] | **89.53%** (`1342-2-156`) [87.9, 91.0] | **86.34%** (`2157-3-340`) [84.9, 87.6] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `post_wave_b_deploy_minimax` | `offside` (in-pool) | `P0` | `399-0-1` | **99.75%** [98.6, 100.0] | 13.97 | 1.8% | 0.8% | 1.0% | 0.00 | 0.00 |
| `post_wave_b_deploy_minimax` | `concrete_alley` (in-pool) | `P0` | `84-0-16` | **84.00%** [75.6, 89.9] | 14.87 | 16.0% | 9.0% | 1.0% | 0.00 | 0.00 |
| `post_wave_b_deploy_minimax` | `water_hazard` (in-pool) | `P0` | `86-0-14` | **86.00%** [77.9, 91.5] | 14.78 | 14.0% | 1.0% | 1.0% | 0.00 | 0.00 |
| `post_wave_b_deploy_minimax` | `battle_park` (**HELD-OUT**) | `P0` | `63-0-37` | **63.00%** [53.2, 71.8] | 17.44 | 19.0% | 19.0% | 4.0% | 0.00 | 0.01 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `post_wave_b_deploy_minimax` | **97.75%** | `1955-0-45` | [97.0, 98.3] | `GreedyBot` (92.0%) | 14.36 | 28.9% | 0.6% | 0.000 | 0.000 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `post_wave_b_deploy_minimax` | `c3_t128_fork25` | `339-2-59` | **85.00%** | [81.5, 88.4] | 87.2% / 82.8% | `+4.5pp` (`+1.26`) | 12.65 |
| `post_wave_b_deploy_minimax` | `c3_post_e2_cross_t128` | `377-0-23` | **94.25%** | [92.0, 96.3] | 94.5% / 94.0% | `+0.5pp` (`+0.21`) | 13.09 |
| `post_wave_b_deploy_minimax` | `s1_stage2_unlocked` | `357-0-43` | **89.25%** | [86.2, 92.2] | 90.0% / 88.5% | `+1.5pp` (`+0.48`) | 13.02 |
| `post_wave_b_deploy_minimax` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 13.06 |
| **`post_wave_b_deploy_minimax` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **89.50%** | — | — | mean \|skew\|=`2.17pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `post_wave_b_deploy_minimax` | `c3_t256_fork25` | `338-0-62` | **84.50%** | [80.8, 87.8] | `-1.0pp` | 25.33 | 56.8% | 5.96 | 0.03 |
| `post_wave_b_deploy_minimax` | `v5_randlock_anchor` | `257-0-143` | **64.25%** | [59.8, 68.8] | `+4.5pp` | 28.44 | 65.2% | 14.26 | 0.04 |

## 6. True-Sampled Ensemble Per-Member Breakdown

### Ensemble `post_wave_b_deploy_minimax` (`eff_support=3.831`)

| Suite / Match | Member | Target Wt | Sampled N (Emp Wt) | `W-D-L` | Member WR% [Wilson 95% CI] |
| :--- | :--- | ---: | :---: | :---: | :---: |
| `ood9` | `r14_s2_jugg` | 1.38% | 11 (1.2%) | `9-0-2` | 81.82% [52.3, 94.9] |
| `ood9` | `r14_s3_tempo` | 30.67% | 279 (31.0%) | `214-0-65` | 76.70% [71.4, 81.3] |
| `ood9` | `r16_s1_gen` | 7.84% | 64 (7.1%) | `62-0-2` | 96.88% [89.3, 99.1] |
| `ood9` | `r16_s2_moab` | 6.46% | 66 (7.3%) | `64-0-2` | 96.97% [89.6, 99.2] |
| `ood9` | `r16_s4_early` | 7.84% | 81 (9.0%) | `58-0-23` | 71.60% [61.0, 80.3] |
| `ood9` | `r16_s5_counter_a` | 7.84% | 76 (8.4%) | `54-0-22` | 71.05% [60.0, 80.0] |
| `ood9` | `r16_s6_counter_b` | 37.97% | 323 (35.9%) | `282-1-40` | 87.46% [83.4, 90.6] |
| `dfa_ref:offside` | `r14_s2_jugg` | 1.38% | 7 (1.8%) | `7-0-0` | 100.00% [64.6, 100.0] |
| `dfa_ref:offside` | `r14_s3_tempo` | 30.67% | 118 (29.5%) | `118-0-0` | 100.00% [96.8, 100.0] |
| `dfa_ref:offside` | `r16_s1_gen` | 7.84% | 44 (11.0%) | `43-0-1` | 97.73% [88.2, 99.6] |
| `dfa_ref:offside` | `r16_s2_moab` | 6.46% | 26 (6.5%) | `26-0-0` | 100.00% [87.1, 100.0] |
| `dfa_ref:offside` | `r16_s4_early` | 7.84% | 36 (9.0%) | `36-0-0` | 100.00% [90.4, 100.0] |
| `dfa_ref:offside` | `r16_s5_counter_a` | 7.84% | 33 (8.2%) | `33-0-0` | 100.00% [89.6, 100.0] |
| `dfa_ref:offside` | `r16_s6_counter_b` | 37.97% | 136 (34.0%) | `136-0-0` | 100.00% [97.2, 100.0] |
| `dfa_ref:concrete_alley` | `r14_s2_jugg` | 1.38% | 1 (1.0%) | `1-0-0` | 100.00% [20.6, 100.0] |
| `dfa_ref:concrete_alley` | `r14_s3_tempo` | 30.67% | 34 (34.0%) | `26-0-8` | 76.47% [60.0, 87.6] |
| `dfa_ref:concrete_alley` | `r16_s1_gen` | 7.84% | 4 (4.0%) | `4-0-0` | 100.00% [51.0, 100.0] |
| `dfa_ref:concrete_alley` | `r16_s2_moab` | 6.46% | 12 (12.0%) | `12-0-0` | 100.00% [75.8, 100.0] |
| `dfa_ref:concrete_alley` | `r16_s4_early` | 7.84% | 6 (6.0%) | `5-0-1` | 83.33% [43.6, 97.0] |
| `dfa_ref:concrete_alley` | `r16_s5_counter_a` | 7.84% | 5 (5.0%) | `1-0-4` | 20.00% [3.6, 62.5] |
| `dfa_ref:concrete_alley` | `r16_s6_counter_b` | 37.97% | 38 (38.0%) | `35-0-3` | 92.11% [79.2, 97.3] |
| `dfa_ref:water_hazard` | `r14_s2_jugg` | 1.38% | 1 (1.0%) | `1-0-0` | 100.00% [20.6, 100.0] |
| `dfa_ref:water_hazard` | `r14_s3_tempo` | 30.67% | 34 (34.0%) | `24-0-10` | 70.59% [53.8, 83.2] |
| `dfa_ref:water_hazard` | `r16_s1_gen` | 7.84% | 9 (9.0%) | `9-0-0` | 100.00% [70.1, 100.0] |
| `dfa_ref:water_hazard` | `r16_s2_moab` | 6.46% | 3 (3.0%) | `3-0-0` | 100.00% [43.9, 100.0] |
| `dfa_ref:water_hazard` | `r16_s4_early` | 7.84% | 5 (5.0%) | `4-0-1` | 80.00% [37.5, 96.4] |
| `dfa_ref:water_hazard` | `r16_s5_counter_a` | 7.84% | 7 (7.0%) | `7-0-0` | 100.00% [64.6, 100.0] |
| `dfa_ref:water_hazard` | `r16_s6_counter_b` | 37.97% | 41 (41.0%) | `38-0-3` | 92.68% [80.6, 97.5] |
| `dfa_ref:battle_park` | `r14_s2_jugg` | 1.38% | 0 (0.0%) | `0-0-0` | n/a |
| `dfa_ref:battle_park` | `r14_s3_tempo` | 30.67% | 35 (35.0%) | `10-0-25` | 28.57% [16.3, 45.0] |
| `dfa_ref:battle_park` | `r16_s1_gen` | 7.84% | 6 (6.0%) | `6-0-0` | 100.00% [61.0, 100.0] |
| `dfa_ref:battle_park` | `r16_s2_moab` | 6.46% | 7 (7.0%) | `7-0-0` | 100.00% [64.6, 100.0] |
| `dfa_ref:battle_park` | `r16_s4_early` | 7.84% | 8 (8.0%) | `5-0-3` | 62.50% [30.6, 86.3] |
| `dfa_ref:battle_park` | `r16_s5_counter_a` | 7.84% | 10 (10.0%) | `8-0-2` | 80.00% [49.0, 94.3] |
| `dfa_ref:battle_park` | `r16_s6_counter_b` | 37.97% | 34 (34.0%) | `27-0-7` | 79.41% [63.2, 89.7] |
| `gauntlet` | `r14_s2_jugg` | 1.38% | 24 (1.2%) | `21-0-3` | 87.50% [69.0, 95.7] |
| `gauntlet` | `r14_s3_tempo` | 30.67% | 593 (29.6%) | `579-0-14` | 97.64% [96.1, 98.6] |
| `gauntlet` | `r16_s1_gen` | 7.84% | 144 (7.2%) | `143-0-1` | 99.31% [96.2, 99.9] |
| `gauntlet` | `r16_s2_moab` | 6.46% | 146 (7.3%) | `142-0-4` | 97.26% [93.2, 98.9] |
| `gauntlet` | `r16_s4_early` | 7.84% | 147 (7.3%) | `144-0-3` | 97.96% [94.2, 99.3] |
| `gauntlet` | `r16_s5_counter_a` | 7.84% | 157 (7.8%) | `154-0-3` | 98.09% [94.5, 99.3] |
| `gauntlet` | `r16_s6_counter_b` | 37.97% | 789 (39.5%) | `772-0-17` | 97.85% [96.6, 98.7] |
| `v4:c3_t128_fork25` | `r14_s2_jugg` | 1.38% | 5 (1.2%) | `4-0-1` | 80.00% [37.5, 96.4] |
| `v4:c3_t128_fork25` | `r14_s3_tempo` | 30.67% | 119 (29.8%) | `106-0-13` | 89.08% [82.2, 93.5] |
| `v4:c3_t128_fork25` | `r16_s1_gen` | 7.84% | 36 (9.0%) | `30-1-5` | 84.72% [69.7, 93.0] |
| `v4:c3_t128_fork25` | `r16_s2_moab` | 6.46% | 28 (7.0%) | `27-0-1` | 96.43% [82.3, 99.4] |
| `v4:c3_t128_fork25` | `r16_s4_early` | 7.84% | 28 (7.0%) | `28-0-0` | 100.00% [87.9, 100.0] |
| `v4:c3_t128_fork25` | `r16_s5_counter_a` | 7.84% | 35 (8.8%) | `35-0-0` | 100.00% [90.1, 100.0] |
| `v4:c3_t128_fork25` | `r16_s6_counter_b` | 37.97% | 149 (37.2%) | `109-1-39` | 73.49% [65.9, 79.9] |
| `v4:c3_post_e2_cross_t128` | `r14_s2_jugg` | 1.38% | 3 (0.8%) | `3-0-0` | 100.00% [43.9, 100.0] |
| `v4:c3_post_e2_cross_t128` | `r14_s3_tempo` | 30.67% | 125 (31.2%) | `105-0-20` | 84.00% [76.6, 89.4] |
| `v4:c3_post_e2_cross_t128` | `r16_s1_gen` | 7.84% | 30 (7.5%) | `30-0-0` | 100.00% [88.7, 100.0] |
| `v4:c3_post_e2_cross_t128` | `r16_s2_moab` | 6.46% | 24 (6.0%) | `23-0-1` | 95.83% [79.8, 99.3] |
| `v4:c3_post_e2_cross_t128` | `r16_s4_early` | 7.84% | 46 (11.5%) | `46-0-0` | 100.00% [92.3, 100.0] |
| `v4:c3_post_e2_cross_t128` | `r16_s5_counter_a` | 7.84% | 26 (6.5%) | `26-0-0` | 100.00% [87.1, 100.0] |
| `v4:c3_post_e2_cross_t128` | `r16_s6_counter_b` | 37.97% | 146 (36.5%) | `144-0-2` | 98.63% [95.1, 99.6] |
| `v4:s1_stage2_unlocked` | `r14_s2_jugg` | 1.38% | 4 (1.0%) | `4-0-0` | 100.00% [51.0, 100.0] |
| `v4:s1_stage2_unlocked` | `r14_s3_tempo` | 30.67% | 119 (29.8%) | `88-0-31` | 73.95% [65.4, 81.0] |
| `v4:s1_stage2_unlocked` | `r16_s1_gen` | 7.84% | 36 (9.0%) | `35-0-1` | 97.22% [85.8, 99.5] |
| `v4:s1_stage2_unlocked` | `r16_s2_moab` | 6.46% | 26 (6.5%) | `26-0-0` | 100.00% [87.1, 100.0] |
| `v4:s1_stage2_unlocked` | `r16_s4_early` | 7.84% | 26 (6.5%) | `22-0-4` | 84.62% [66.5, 93.8] |
| `v4:s1_stage2_unlocked` | `r16_s5_counter_a` | 7.84% | 26 (6.5%) | `24-0-2` | 92.31% [75.9, 97.9] |
| `v4:s1_stage2_unlocked` | `r16_s6_counter_b` | 37.97% | 163 (40.8%) | `158-0-5` | 96.93% [93.0, 98.7] |
| `v4:baked_W` | `r14_s2_jugg` | 1.38% | 1 (0.2%) | `1-0-0` | 100.00% [20.6, 100.0] |
| `v4:baked_W` | `r14_s3_tempo` | 30.67% | 127 (31.8%) | `127-0-0` | 100.00% [97.1, 100.0] |
| `v4:baked_W` | `r16_s1_gen` | 7.84% | 35 (8.8%) | `35-0-0` | 100.00% [90.1, 100.0] |
| `v4:baked_W` | `r16_s2_moab` | 6.46% | 32 (8.0%) | `32-0-0` | 100.00% [89.3, 100.0] |
| `v4:baked_W` | `r16_s4_early` | 7.84% | 27 (6.8%) | `27-0-0` | 100.00% [87.5, 100.0] |
| `v4:baked_W` | `r16_s5_counter_a` | 7.84% | 30 (7.5%) | `30-0-0` | 100.00% [88.7, 100.0] |
| `v4:baked_W` | `r16_s6_counter_b` | 37.97% | 148 (37.0%) | `148-0-0` | 100.00% [97.5, 100.0] |
| `forks:c3_t256_fork25` | `r14_s2_jugg` | 1.38% | 5 (1.2%) | `4-0-1` | 80.00% [37.5, 96.4] |
| `forks:c3_t256_fork25` | `r14_s3_tempo` | 30.67% | 115 (28.7%) | `95-0-20` | 82.61% [74.7, 88.5] |
| `forks:c3_t256_fork25` | `r16_s1_gen` | 7.84% | 38 (9.5%) | `28-0-10` | 73.68% [58.0, 85.0] |
| `forks:c3_t256_fork25` | `r16_s2_moab` | 6.46% | 22 (5.5%) | `19-0-3` | 86.36% [66.7, 95.2] |
| `forks:c3_t256_fork25` | `r16_s4_early` | 7.84% | 35 (8.8%) | `29-0-6` | 82.86% [67.3, 91.9] |
| `forks:c3_t256_fork25` | `r16_s5_counter_a` | 7.84% | 31 (7.8%) | `24-0-7` | 77.42% [60.2, 88.6] |
| `forks:c3_t256_fork25` | `r16_s6_counter_b` | 37.97% | 154 (38.5%) | `139-0-15` | 90.26% [84.5, 94.0] |
| `forks:v5_randlock_anchor` | `r14_s2_jugg` | 1.38% | 2 (0.5%) | `0-0-2` | 0.00% [0.0, 65.8] |
| `forks:v5_randlock_anchor` | `r14_s3_tempo` | 30.67% | 118 (29.5%) | `66-0-52` | 55.93% [46.9, 64.6] |
| `forks:v5_randlock_anchor` | `r16_s1_gen` | 7.84% | 37 (9.2%) | `26-0-11` | 70.27% [54.2, 82.5] |
| `forks:v5_randlock_anchor` | `r16_s2_moab` | 6.46% | 24 (6.0%) | `18-0-6` | 75.00% [55.1, 88.0] |
| `forks:v5_randlock_anchor` | `r16_s4_early` | 7.84% | 32 (8.0%) | `14-0-18` | 43.75% [28.2, 60.7] |
| `forks:v5_randlock_anchor` | `r16_s5_counter_a` | 7.84% | 30 (7.5%) | `14-0-16` | 46.67% [30.2, 63.9] |
| `forks:v5_randlock_anchor` | `r16_s6_counter_b` | 37.97% | 157 (39.2%) | `119-0-38` | 75.80% [68.5, 81.8] |
| `ood_ext` | `r14_s2_jugg` | 1.38% | 21 (1.4%) | `20-0-1` | 95.24% [77.3, 99.2] |
| `ood_ext` | `r14_s3_tempo` | 30.67% | 421 (28.1%) | `360-0-61` | 85.51% [81.8, 88.5] |
| `ood_ext` | `r16_s1_gen` | 7.84% | 134 (8.9%) | `132-0-2` | 98.51% [94.7, 99.6] |
| `ood_ext` | `r16_s2_moab` | 6.46% | 107 (7.1%) | `100-0-7` | 93.46% [87.1, 96.8] |
| `ood_ext` | `r16_s4_early` | 7.84% | 118 (7.9%) | `87-1-30` | 74.15% [65.6, 81.2] |
| `ood_ext` | `r16_s5_counter_a` | 7.84% | 126 (8.4%) | `102-0-24` | 80.95% [73.2, 86.8] |
| `ood_ext` | `r16_s6_counter_b` | 37.97% | 573 (38.2%) | `541-1-31` | 94.50% [92.3, 96.1] |
| `ood25` | `r14_s2_jugg` | 1.38% | 34 (1.4%) | `30-0-4` | 88.24% [73.4, 95.3] |
| `ood25` | `r14_s3_tempo` | 30.67% | 737 (29.5%) | `602-0-135` | 81.68% [78.7, 84.3] |
| `ood25` | `r16_s1_gen` | 7.84% | 205 (8.2%) | `201-0-4` | 98.05% [95.1, 99.2] |
| `ood25` | `r16_s2_moab` | 6.46% | 179 (7.2%) | `169-0-10` | 94.41% [90.0, 96.9] |
| `ood25` | `r16_s4_early` | 7.84% | 205 (8.2%) | `146-1-58` | 71.46% [64.9, 77.2] |
| `ood25` | `r16_s5_counter_a` | 7.84% | 210 (8.4%) | `161-0-49` | 76.67% [70.5, 81.9] |
| `ood25` | `r16_s6_counter_b` | 37.97% | 930 (37.2%) | `848-2-80` | 91.29% [89.3, 92.9] |

