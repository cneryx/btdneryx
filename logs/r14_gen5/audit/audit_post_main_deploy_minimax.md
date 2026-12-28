# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T00:13:18Z` | **Elapsed:** `450.9s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=144001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`post_main_deploy_minimax`** | True-Sampled Ensemble (`eff_supp=2.812`) | 3 members | `r11_g2_s2`=25.99% (obs=1102, ep_lk=False), `r14_s3_tempo`=45.44% (obs=1102, ep_lk=False), `r14_s4_early`=28.57% (obs=1102, ep_lk=False) |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `post_main_deploy_minimax` | `635-3-262` \| **70.72%** [67.7, 73.6] / [67.6, 73.7] | **78.44%** [75.5, 81.2] | **81.64%** [78.6, 84.3] | `66/46` (56.0%) | `2/16` (9.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `post_main_deploy_minimax` |
| :--- | :---: |
| `indoor_pools` | `90 / 82` (86-0-14) |
| `off_piste` | `86 / 92` (89-0-11) |
| `zen_garden` | `72 / 98` (85-0-15) |
| `mountain_pass` | `67 / 98` (82-1-17) |
| `hydro_dam` | `60 / 52` (55-2-43) |
| `shipwreck` | `100 / 94` (97-0-3) |
| `yin_yang` | `60 / 92` (76-0-24) |
| `battle_river` | `66 / 46` (56-0-44) |
| `bloon_circles` | `2 / 16` (9-0-91) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `post_main_deploy_minimax` | `1220-0-280` \| **81.33%** [79.3, 83.2] / [79.3, 83.3] | 78.13% | 84.53% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `post_main_deploy_minimax` |
| :--- | :---: |
| `ink_blot` | `94 / 88` (91-0-9) |
| `mine` | `98 / 100` (99-0-1) |
| `leaky_pipes` | `90 / 92` (91-0-9) |
| `temple` | `78 / 66` (72-0-28) |
| `space_station` | `66 / 94` (80-0-20) |
| `the_rift` | `46 / 80` (63-0-37) |
| `ice_flow` | `88 / 100` (94-0-6) |
| `wizard_s_keep` | `38 / 88` (63-0-37) |
| `celtic_knot` | `100 / 96` (98-0-2) |
| `snowy_castle` | `80 / 72` (76-0-24) |
| `wattle_resorts` | `58 / 62` (60-0-40) |
| `bottomless_pit` | `80 / 98` (89-0-11) |
| `dungeon` | `96 / 88` (92-0-8) |
| `treasure_hunt` | `90 / 86` (88-0-12) |
| `mayan_temple` | `70 / 58` (64-0-36) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `post_main_deploy_minimax` | **70.72%** (`635-3-262`) [67.7, 73.6] | **78.44%** (`626-3-171`) [75.5, 81.2] | **81.64%** (`570-3-127`) [78.6, 84.3] | **56.00%** (`56-0-44`) [46.2, 65.3] | **9.00%** (`9-0-91`) [4.8, 16.2] | **57.00%** (`57-0-43`) [47.2, 66.3] | **81.33%** (`1220-0-280`) [79.3, 83.2] | **76.54%** (`1912-3-585`) [74.8, 78.2] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `post_main_deploy_minimax` | `offside` (in-pool) | `P0` | `380-1-19` | **95.12%** [92.5, 96.8] | 14.22 | 6.2% | 0.0% | 0.5% | 0.00 | 0.00 |
| `post_main_deploy_minimax` | `concrete_alley` (in-pool) | `P0` | `30-0-70` | **30.00%** [21.9, 39.6] | 14.43 | 6.0% | 1.0% | 1.0% | 0.00 | 0.00 |
| `post_main_deploy_minimax` | `water_hazard` (in-pool) | `P0` | `39-0-61` | **39.00%** [30.0, 48.8] | 14.85 | 15.0% | 0.0% | 0.0% | 0.00 | 0.00 |
| `post_main_deploy_minimax` | `battle_park` (**HELD-OUT**) | `P0` | `17-1-82` | **17.50%** [11.3, 26.1] | 14.96 | 8.0% | 4.0% | 0.0% | 0.00 | 0.00 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `post_main_deploy_minimax` | **97.40%** | `1948-0-52` | [96.6, 98.0] | `GreedyBot` (87.5%) | 13.76 | 20.8% | 0.4% | 0.001 | 0.002 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `post_main_deploy_minimax` | `c3_t128_fork25` | `297-3-100` | **74.62%** | [70.6, 78.6] | 72.2% / 77.0% | `-4.8pp` (`-1.09`) | 12.75 |
| `post_main_deploy_minimax` | `c3_post_e2_cross_t128` | `264-0-136` | **66.00%** | [61.2, 70.5] | 67.0% / 65.0% | `+2.0pp` (`+0.42`) | 12.73 |
| `post_main_deploy_minimax` | `s1_stage2_unlocked` | `251-0-149` | **62.75%** | [57.8, 67.5] | 60.5% / 65.0% | `-4.5pp` (`-0.93`) | 12.58 |
| `post_main_deploy_minimax` | `baked_W` _(canary)_ | `399-0-1` | **99.75%** | [99.2, 100.0] | 99.5% / 100.0% | `-0.5pp` (`-1.00`) | 12.98 |
| **`post_main_deploy_minimax` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **67.79%** | — | — | mean \|skew\|=`3.75pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `post_main_deploy_minimax` | `c3_t256_fork25` | `272-0-128` | **68.00%** | [63.5, 72.2] | `-2.0pp` | 24.30 | 52.8% | 4.27 | 0.07 |
| `post_main_deploy_minimax` | `v5_randlock_anchor` | `182-1-217` | **45.62%** | [40.9, 50.5] | `+9.2pp` | 25.65 | 53.8% | 8.36 | 0.06 |

## 6. True-Sampled Ensemble Per-Member Breakdown

### Ensemble `post_main_deploy_minimax` (`eff_support=2.812`)

| Suite / Match | Member | Target Wt | Sampled N (Emp Wt) | `W-D-L` | Member WR% [Wilson 95% CI] |
| :--- | :--- | ---: | :---: | :---: | :---: |
| `ood9` | `r11_g2_s2` | 25.99% | 245 (27.2%) | `179-0-66` | 73.06% [67.2, 78.2] |
| `ood9` | `r14_s3_tempo` | 45.44% | 419 (46.6%) | `316-0-103` | 75.42% [71.1, 79.3] |
| `ood9` | `r14_s4_early` | 28.57% | 236 (26.2%) | `140-3-93` | 59.96% [53.6, 66.0] |
| `dfa_ref:offside` | `r11_g2_s2` | 25.99% | 109 (27.3%) | `90-1-18` | 83.03% [74.9, 88.9] |
| `dfa_ref:offside` | `r14_s3_tempo` | 45.44% | 190 (47.5%) | `189-0-1` | 99.47% [97.1, 99.9] |
| `dfa_ref:offside` | `r14_s4_early` | 28.57% | 101 (25.2%) | `101-0-0` | 100.00% [96.3, 100.0] |
| `dfa_ref:concrete_alley` | `r11_g2_s2` | 25.99% | 30 (30.0%) | `0-0-30` | 0.00% [0.0, 11.3] |
| `dfa_ref:concrete_alley` | `r14_s3_tempo` | 45.44% | 45 (45.0%) | `29-0-16` | 64.44% [49.8, 76.8] |
| `dfa_ref:concrete_alley` | `r14_s4_early` | 28.57% | 25 (25.0%) | `1-0-24` | 4.00% [0.7, 19.5] |
| `dfa_ref:water_hazard` | `r11_g2_s2` | 25.99% | 15 (15.0%) | `3-0-12` | 20.00% [7.0, 45.2] |
| `dfa_ref:water_hazard` | `r14_s3_tempo` | 45.44% | 51 (51.0%) | `34-0-17` | 66.67% [53.0, 78.0] |
| `dfa_ref:water_hazard` | `r14_s4_early` | 28.57% | 34 (34.0%) | `2-0-32` | 5.88% [1.6, 19.1] |
| `dfa_ref:battle_park` | `r11_g2_s2` | 25.99% | 28 (28.0%) | `2-0-26` | 7.14% [2.0, 22.6] |
| `dfa_ref:battle_park` | `r14_s3_tempo` | 45.44% | 46 (46.0%) | `15-1-30` | 33.70% [21.8, 48.1] |
| `dfa_ref:battle_park` | `r14_s4_early` | 28.57% | 26 (26.0%) | `0-0-26` | 0.00% [0.0, 12.9] |
| `gauntlet` | `r11_g2_s2` | 25.99% | 531 (26.6%) | `519-0-12` | 97.74% [96.1, 98.7] |
| `gauntlet` | `r14_s3_tempo` | 45.44% | 905 (45.2%) | `880-0-25` | 97.24% [96.0, 98.1] |
| `gauntlet` | `r14_s4_early` | 28.57% | 564 (28.2%) | `549-0-15` | 97.34% [95.7, 98.4] |
| `v4:c3_t128_fork25` | `r11_g2_s2` | 25.99% | 104 (26.0%) | `101-0-3` | 97.12% [91.9, 99.0] |
| `v4:c3_t128_fork25` | `r14_s3_tempo` | 45.44% | 197 (49.2%) | `157-1-39` | 79.95% [73.8, 84.9] |
| `v4:c3_t128_fork25` | `r14_s4_early` | 28.57% | 99 (24.8%) | `39-2-58` | 40.40% [31.3, 50.2] |
| `v4:c3_post_e2_cross_t128` | `r11_g2_s2` | 25.99% | 118 (29.5%) | `90-0-28` | 76.27% [67.8, 83.0] |
| `v4:c3_post_e2_cross_t128` | `r14_s3_tempo` | 45.44% | 172 (43.0%) | `144-0-28` | 83.72% [77.5, 88.5] |
| `v4:c3_post_e2_cross_t128` | `r14_s4_early` | 28.57% | 110 (27.5%) | `30-0-80` | 27.27% [19.8, 36.3] |
| `v4:s1_stage2_unlocked` | `r11_g2_s2` | 25.99% | 109 (27.3%) | `106-0-3` | 97.25% [92.2, 99.1] |
| `v4:s1_stage2_unlocked` | `r14_s3_tempo` | 45.44% | 184 (46.0%) | `144-0-40` | 78.26% [71.8, 83.6] |
| `v4:s1_stage2_unlocked` | `r14_s4_early` | 28.57% | 107 (26.8%) | `1-0-106` | 0.93% [0.2, 5.1] |
| `v4:baked_W` | `r11_g2_s2` | 25.99% | 99 (24.8%) | `99-0-0` | 100.00% [96.3, 100.0] |
| `v4:baked_W` | `r14_s3_tempo` | 45.44% | 179 (44.8%) | `179-0-0` | 100.00% [97.9, 100.0] |
| `v4:baked_W` | `r14_s4_early` | 28.57% | 122 (30.5%) | `121-0-1` | 99.18% [95.5, 99.9] |
| `forks:c3_t256_fork25` | `r11_g2_s2` | 25.99% | 108 (27.0%) | `49-0-59` | 45.37% [36.3, 54.8] |
| `forks:c3_t256_fork25` | `r14_s3_tempo` | 45.44% | 182 (45.5%) | `152-0-30` | 83.52% [77.4, 88.2] |
| `forks:c3_t256_fork25` | `r14_s4_early` | 28.57% | 110 (27.5%) | `71-0-39` | 64.55% [55.2, 72.9] |
| `forks:v5_randlock_anchor` | `r11_g2_s2` | 25.99% | 105 (26.2%) | `35-0-70` | 33.33% [25.1, 42.8] |
| `forks:v5_randlock_anchor` | `r14_s3_tempo` | 45.44% | 172 (43.0%) | `100-1-71` | 58.43% [51.0, 65.5] |
| `forks:v5_randlock_anchor` | `r14_s4_early` | 28.57% | 123 (30.8%) | `47-0-76` | 38.21% [30.1, 47.0] |
| `ood_ext` | `r11_g2_s2` | 25.99% | 364 (24.3%) | `340-0-24` | 93.41% [90.4, 95.5] |
| `ood_ext` | `r14_s3_tempo` | 45.44% | 693 (46.2%) | `606-0-87` | 87.45% [84.8, 89.7] |
| `ood_ext` | `r14_s4_early` | 28.57% | 443 (29.5%) | `274-0-169` | 61.85% [57.2, 66.2] |
| `ood25` | `r11_g2_s2` | 25.99% | 640 (25.6%) | `536-0-104` | 83.75% [80.7, 86.4] |
| `ood25` | `r14_s3_tempo` | 45.44% | 1160 (46.4%) | `956-0-204` | 82.41% [80.1, 84.5] |
| `ood25` | `r14_s4_early` | 28.57% | 700 (28.0%) | `420-3-277` | 60.21% [56.5, 63.8] |

