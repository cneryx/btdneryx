# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T12:26:12Z` | **Elapsed:** `579.2s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=164001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`end_deploy_minimax`** | True-Sampled Ensemble (`eff_supp=2.214`) | 6 members | `r15_s1_gen`=1.43% (obs=1102, ep_lk=False), `r15_s3_tempo`=7.70% (obs=1102, ep_lk=False), `r14_s2_jugg`=62.79% (obs=1102, ep_lk=False), `r16_s1_gen`=5.58% (obs=1102, ep_lk=False), `r16_s2_moab`=0.59% (obs=1102, ep_lk=False), `r16_s6_counter_b`=21.91% (obs=1102, ep_lk=False) |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `end_deploy_minimax` | `709-0-191` \| **78.78%** [76.0, 81.3] / [76.0, 81.4] | **87.00%** [84.5, 89.2] | **89.86%** [87.4, 91.9] | `58/76` (67.0%) | `6/20` (13.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `end_deploy_minimax` |
| :--- | :---: |
| `indoor_pools` | `84 / 94` (89-0-11) |
| `off_piste` | `100 / 100` (100-0-0) |
| `zen_garden` | `96 / 96` (96-0-4) |
| `mountain_pass` | `86 / 88` (87-0-13) |
| `hydro_dam` | `90 / 86` (88-0-12) |
| `shipwreck` | `94 / 98` (96-0-4) |
| `yin_yang` | `56 / 90` (73-0-27) |
| `battle_river` | `58 / 76` (67-0-33) |
| `bloon_circles` | `6 / 20` (13-0-87) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `end_deploy_minimax` | `1262-6-232` \| **84.33%** [82.4, 86.1] / [82.5, 86.2] | 80.00% | 88.67% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `end_deploy_minimax` |
| :--- | :---: |
| `ink_blot` | `99 / 96` (97-1-2) |
| `mine` | `100 / 100` (100-0-0) |
| `leaky_pipes` | `98 / 98` (98-0-2) |
| `temple` | `75 / 90` (82-1-17) |
| `space_station` | `98 / 96` (97-0-3) |
| `the_rift` | `84 / 60` (72-0-28) |
| `ice_flow` | `88 / 100` (94-0-6) |
| `wizard_s_keep` | `46 / 84` (65-0-35) |
| `celtic_knot` | `96 / 100` (98-0-2) |
| `snowy_castle` | `84 / 84` (83-2-15) |
| `wattle_resorts` | `26 / 84` (55-0-45) |
| `bottomless_pit` | `84 / 87` (85-1-14) |
| `dungeon` | `80 / 88` (84-0-16) |
| `treasure_hunt` | `98 / 92` (95-0-5) |
| `mayan_temple` | `44 / 71` (57-1-42) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `end_deploy_minimax` | **78.78%** (`709-0-191`) [76.0, 81.3] | **87.00%** (`696-0-104`) [84.5, 89.2] | **89.86%** (`629-0-71`) [87.4, 91.9] | **67.00%** (`67-0-33`) [57.3, 75.4] | **13.00%** (`13-0-87`) [7.8, 21.0] | **64.00%** (`64-0-36`) [54.2, 72.7] | **84.33%** (`1262-6-232`) [82.4, 86.1] | **81.52%** (`2035-6-459`) [80.0, 83.0] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `end_deploy_minimax` | `offside` (in-pool) | `P0` | `399-0-1` | **99.75%** [98.6, 100.0] | 13.29 | 0.5% | 0.2% | 3.0% | 0.00 | 0.00 |
| `end_deploy_minimax` | `concrete_alley` (in-pool) | `P0` | `86-1-13` | **86.50%** [78.4, 91.9] | 13.98 | 8.0% | 5.0% | 11.0% | 0.00 | 0.00 |
| `end_deploy_minimax` | `water_hazard` (in-pool) | `P0` | `85-0-15` | **85.00%** [76.7, 90.7] | 14.00 | 8.0% | 0.0% | 18.0% | 0.00 | 0.01 |
| `end_deploy_minimax` | `battle_park` (**HELD-OUT**) | `P0` | `55-0-45` | **55.00%** [45.2, 64.4] | 14.26 | 4.0% | 4.0% | 25.0% | 0.00 | 0.05 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `end_deploy_minimax` | **98.45%** | `1969-0-31` | [97.8, 98.9] | `GreedyBot` (95.0%) | 15.36 | 39.8% | 2.2% | 0.000 | 0.001 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `end_deploy_minimax` | `c3_t128_fork25` | `308-5-87` | **77.62%** | [73.6, 81.1] | 74.8% / 80.5% | `-5.8pp` (`-1.38`) | 13.03 |
| `end_deploy_minimax` | `c3_post_e2_cross_t128` | `364-1-35` | **91.12%** | [88.4, 93.8] | 90.5% / 91.8% | `-1.2pp` (`-0.44`) | 13.40 |
| `end_deploy_minimax` | `s1_stage2_unlocked` | `363-0-37` | **90.75%** | [87.8, 93.5] | 90.5% / 91.0% | `-0.5pp` (`-0.17`) | 13.65 |
| `end_deploy_minimax` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 13.27 |
| **`end_deploy_minimax` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **86.50%** | — | — | mean \|skew\|=`2.50pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `end_deploy_minimax` | `c3_t256_fork25` | `312-1-87` | **78.12%** | [74.1, 81.9] | `+4.2pp` | 25.12 | 55.2% | 5.43 | 0.03 |
| `end_deploy_minimax` | `v5_randlock_anchor` | `204-1-195` | **51.12%** | [46.2, 56.2] | `-3.2pp` | 27.02 | 63.0% | 10.05 | 0.02 |

## 6. True-Sampled Ensemble Per-Member Breakdown

### Ensemble `end_deploy_minimax` (`eff_support=2.214`)

| Suite / Match | Member | Target Wt | Sampled N (Emp Wt) | `W-D-L` | Member WR% [Wilson 95% CI] |
| :--- | :--- | ---: | :---: | :---: | :---: |
| `ood9` | `r15_s1_gen` | 1.43% | 13 (1.4%) | `13-0-0` | 100.00% [77.2, 100.0] |
| `ood9` | `r15_s3_tempo` | 7.70% | 63 (7.0%) | `53-0-10` | 84.13% [73.2, 91.1] |
| `ood9` | `r14_s2_jugg` | 62.79% | 578 (64.2%) | `425-0-153` | 73.53% [69.8, 77.0] |
| `ood9` | `r16_s1_gen` | 5.58% | 52 (5.8%) | `49-0-3` | 94.23% [84.4, 98.0] |
| `ood9` | `r16_s2_moab` | 0.59% | 8 (0.9%) | `8-0-0` | 100.00% [67.6, 100.0] |
| `ood9` | `r16_s6_counter_b` | 21.91% | 186 (20.7%) | `161-0-25` | 86.56% [80.9, 90.7] |
| `dfa_ref:offside` | `r15_s1_gen` | 1.43% | 7 (1.8%) | `7-0-0` | 100.00% [64.6, 100.0] |
| `dfa_ref:offside` | `r15_s3_tempo` | 7.70% | 35 (8.8%) | `34-0-1` | 97.14% [85.5, 99.5] |
| `dfa_ref:offside` | `r14_s2_jugg` | 62.79% | 260 (65.0%) | `260-0-0` | 100.00% [98.5, 100.0] |
| `dfa_ref:offside` | `r16_s1_gen` | 5.58% | 19 (4.8%) | `19-0-0` | 100.00% [83.2, 100.0] |
| `dfa_ref:offside` | `r16_s2_moab` | 0.59% | 4 (1.0%) | `4-0-0` | 100.00% [51.0, 100.0] |
| `dfa_ref:offside` | `r16_s6_counter_b` | 21.91% | 75 (18.8%) | `75-0-0` | 100.00% [95.1, 100.0] |
| `dfa_ref:concrete_alley` | `r15_s1_gen` | 1.43% | 1 (1.0%) | `1-0-0` | 100.00% [20.6, 100.0] |
| `dfa_ref:concrete_alley` | `r15_s3_tempo` | 7.70% | 11 (11.0%) | `11-0-0` | 100.00% [74.1, 100.0] |
| `dfa_ref:concrete_alley` | `r14_s2_jugg` | 62.79% | 61 (61.0%) | `50-0-11` | 81.97% [70.5, 89.6] |
| `dfa_ref:concrete_alley` | `r16_s1_gen` | 5.58% | 6 (6.0%) | `6-0-0` | 100.00% [61.0, 100.0] |
| `dfa_ref:concrete_alley` | `r16_s2_moab` | 0.59% | 0 (0.0%) | `0-0-0` | n/a |
| `dfa_ref:concrete_alley` | `r16_s6_counter_b` | 21.91% | 21 (21.0%) | `18-1-2` | 88.10% [68.2, 96.2] |
| `dfa_ref:water_hazard` | `r15_s1_gen` | 1.43% | 1 (1.0%) | `1-0-0` | 100.00% [20.6, 100.0] |
| `dfa_ref:water_hazard` | `r15_s3_tempo` | 7.70% | 12 (12.0%) | `11-0-1` | 91.67% [64.6, 98.5] |
| `dfa_ref:water_hazard` | `r14_s2_jugg` | 62.79% | 58 (58.0%) | `44-0-14` | 75.86% [63.5, 85.0] |
| `dfa_ref:water_hazard` | `r16_s1_gen` | 5.58% | 6 (6.0%) | `6-0-0` | 100.00% [61.0, 100.0] |
| `dfa_ref:water_hazard` | `r16_s2_moab` | 0.59% | 1 (1.0%) | `1-0-0` | 100.00% [20.6, 100.0] |
| `dfa_ref:water_hazard` | `r16_s6_counter_b` | 21.91% | 22 (22.0%) | `22-0-0` | 100.00% [85.1, 100.0] |
| `dfa_ref:battle_park` | `r15_s1_gen` | 1.43% | 0 (0.0%) | `0-0-0` | n/a |
| `dfa_ref:battle_park` | `r15_s3_tempo` | 7.70% | 14 (14.0%) | `7-0-7` | 50.00% [26.8, 73.2] |
| `dfa_ref:battle_park` | `r14_s2_jugg` | 62.79% | 57 (57.0%) | `24-0-33` | 42.11% [30.2, 55.0] |
| `dfa_ref:battle_park` | `r16_s1_gen` | 5.58% | 5 (5.0%) | `5-0-0` | 100.00% [56.5, 100.0] |
| `dfa_ref:battle_park` | `r16_s2_moab` | 0.59% | 0 (0.0%) | `0-0-0` | n/a |
| `dfa_ref:battle_park` | `r16_s6_counter_b` | 21.91% | 24 (24.0%) | `19-0-5` | 79.17% [59.5, 90.8] |
| `gauntlet` | `r15_s1_gen` | 1.43% | 27 (1.4%) | `27-0-0` | 100.00% [87.5, 100.0] |
| `gauntlet` | `r15_s3_tempo` | 7.70% | 150 (7.5%) | `149-0-1` | 99.33% [96.3, 99.9] |
| `gauntlet` | `r14_s2_jugg` | 62.79% | 1252 (62.6%) | `1238-0-14` | 98.88% [98.1, 99.3] |
| `gauntlet` | `r16_s1_gen` | 5.58% | 123 (6.2%) | `122-0-1` | 99.19% [95.5, 99.9] |
| `gauntlet` | `r16_s2_moab` | 0.59% | 11 (0.5%) | `11-0-0` | 100.00% [74.1, 100.0] |
| `gauntlet` | `r16_s6_counter_b` | 21.91% | 437 (21.9%) | `422-0-15` | 96.57% [94.4, 97.9] |
| `v4:c3_t128_fork25` | `r15_s1_gen` | 1.43% | 5 (1.2%) | `5-0-0` | 100.00% [56.5, 100.0] |
| `v4:c3_t128_fork25` | `r15_s3_tempo` | 7.70% | 27 (6.8%) | `24-1-2` | 90.74% [74.2, 97.1] |
| `v4:c3_t128_fork25` | `r14_s2_jugg` | 62.79% | 254 (63.5%) | `184-3-67` | 73.03% [67.3, 78.1] |
| `v4:c3_t128_fork25` | `r16_s1_gen` | 5.58% | 25 (6.2%) | `23-0-2` | 92.00% [75.0, 97.8] |
| `v4:c3_t128_fork25` | `r16_s2_moab` | 0.59% | 2 (0.5%) | `2-0-0` | 100.00% [34.2, 100.0] |
| `v4:c3_t128_fork25` | `r16_s6_counter_b` | 21.91% | 87 (21.8%) | `70-1-16` | 81.03% [71.5, 87.9] |
| `v4:c3_post_e2_cross_t128` | `r15_s1_gen` | 1.43% | 3 (0.8%) | `3-0-0` | 100.00% [43.9, 100.0] |
| `v4:c3_post_e2_cross_t128` | `r15_s3_tempo` | 7.70% | 31 (7.8%) | `30-0-1` | 96.77% [83.8, 99.4] |
| `v4:c3_post_e2_cross_t128` | `r14_s2_jugg` | 62.79% | 260 (65.0%) | `226-1-33` | 87.12% [82.5, 90.7] |
| `v4:c3_post_e2_cross_t128` | `r16_s1_gen` | 5.58% | 12 (3.0%) | `12-0-0` | 100.00% [75.8, 100.0] |
| `v4:c3_post_e2_cross_t128` | `r16_s2_moab` | 0.59% | 3 (0.8%) | `3-0-0` | 100.00% [43.9, 100.0] |
| `v4:c3_post_e2_cross_t128` | `r16_s6_counter_b` | 21.91% | 91 (22.8%) | `90-0-1` | 98.90% [94.0, 99.8] |
| `v4:s1_stage2_unlocked` | `r15_s1_gen` | 1.43% | 4 (1.0%) | `4-0-0` | 100.00% [51.0, 100.0] |
| `v4:s1_stage2_unlocked` | `r15_s3_tempo` | 7.70% | 24 (6.0%) | `22-0-2` | 91.67% [74.2, 97.7] |
| `v4:s1_stage2_unlocked` | `r14_s2_jugg` | 62.79% | 260 (65.0%) | `231-0-29` | 88.85% [84.4, 92.1] |
| `v4:s1_stage2_unlocked` | `r16_s1_gen` | 5.58% | 18 (4.5%) | `14-0-4` | 77.78% [54.8, 91.0] |
| `v4:s1_stage2_unlocked` | `r16_s2_moab` | 0.59% | 2 (0.5%) | `2-0-0` | 100.00% [34.2, 100.0] |
| `v4:s1_stage2_unlocked` | `r16_s6_counter_b` | 21.91% | 92 (23.0%) | `90-0-2` | 97.83% [92.4, 99.4] |
| `v4:baked_W` | `r15_s1_gen` | 1.43% | 1 (0.2%) | `1-0-0` | 100.00% [20.6, 100.0] |
| `v4:baked_W` | `r15_s3_tempo` | 7.70% | 29 (7.2%) | `29-0-0` | 100.00% [88.3, 100.0] |
| `v4:baked_W` | `r14_s2_jugg` | 62.79% | 253 (63.2%) | `253-0-0` | 100.00% [98.5, 100.0] |
| `v4:baked_W` | `r16_s1_gen` | 5.58% | 25 (6.2%) | `25-0-0` | 100.00% [86.7, 100.0] |
| `v4:baked_W` | `r16_s2_moab` | 0.59% | 2 (0.5%) | `2-0-0` | 100.00% [34.2, 100.0] |
| `v4:baked_W` | `r16_s6_counter_b` | 21.91% | 90 (22.5%) | `90-0-0` | 100.00% [95.9, 100.0] |
| `forks:c3_t256_fork25` | `r15_s1_gen` | 1.43% | 5 (1.2%) | `3-0-2` | 60.00% [23.1, 88.2] |
| `forks:c3_t256_fork25` | `r15_s3_tempo` | 7.70% | 36 (9.0%) | `29-0-7` | 80.56% [65.0, 90.2] |
| `forks:c3_t256_fork25` | `r14_s2_jugg` | 62.79% | 232 (58.0%) | `167-1-64` | 72.20% [66.1, 77.6] |
| `forks:c3_t256_fork25` | `r16_s1_gen` | 5.58% | 25 (6.2%) | `20-0-5` | 80.00% [60.9, 91.1] |
| `forks:c3_t256_fork25` | `r16_s2_moab` | 0.59% | 1 (0.2%) | `1-0-0` | 100.00% [20.6, 100.0] |
| `forks:c3_t256_fork25` | `r16_s6_counter_b` | 21.91% | 101 (25.2%) | `92-0-9` | 91.09% [83.9, 95.2] |
| `forks:v5_randlock_anchor` | `r15_s1_gen` | 1.43% | 2 (0.5%) | `2-0-0` | 100.00% [34.2, 100.0] |
| `forks:v5_randlock_anchor` | `r15_s3_tempo` | 7.70% | 30 (7.5%) | `22-0-8` | 73.33% [55.5, 85.8] |
| `forks:v5_randlock_anchor` | `r14_s2_jugg` | 62.79% | 257 (64.2%) | `98-1-158` | 38.33% [32.6, 44.4] |
| `forks:v5_randlock_anchor` | `r16_s1_gen` | 5.58% | 18 (4.5%) | `16-0-2` | 88.89% [67.2, 96.9] |
| `forks:v5_randlock_anchor` | `r16_s2_moab` | 0.59% | 2 (0.5%) | `1-0-1` | 50.00% [9.4, 90.5] |
| `forks:v5_randlock_anchor` | `r16_s6_counter_b` | 21.91% | 91 (22.8%) | `65-0-26` | 71.43% [61.4, 79.7] |
| `ood_ext` | `r15_s1_gen` | 1.43% | 23 (1.5%) | `23-0-0` | 100.00% [85.7, 100.0] |
| `ood_ext` | `r15_s3_tempo` | 7.70% | 107 (7.1%) | `106-0-1` | 99.07% [94.9, 99.8] |
| `ood_ext` | `r14_s2_jugg` | 62.79% | 967 (64.5%) | `750-6-211` | 77.87% [75.2, 80.4] |
| `ood_ext` | `r16_s1_gen` | 5.58% | 73 (4.9%) | `72-0-1` | 98.63% [92.6, 99.8] |
| `ood_ext` | `r16_s2_moab` | 0.59% | 9 (0.6%) | `9-0-0` | 100.00% [70.1, 100.0] |
| `ood_ext` | `r16_s6_counter_b` | 21.91% | 321 (21.4%) | `302-0-19` | 94.08% [90.9, 96.2] |
| `ood25` | `r15_s1_gen` | 1.43% | 38 (1.5%) | `37-0-1` | 97.37% [86.5, 99.5] |
| `ood25` | `r15_s3_tempo` | 7.70% | 182 (7.3%) | `170-0-12` | 93.41% [88.8, 96.2] |
| `ood25` | `r14_s2_jugg` | 62.79% | 1605 (64.2%) | `1204-6-395` | 75.20% [73.0, 77.2] |
| `ood25` | `r16_s1_gen` | 5.58% | 128 (5.1%) | `124-0-4` | 96.88% [92.2, 98.8] |
| `ood25` | `r16_s2_moab` | 0.59% | 17 (0.7%) | `17-0-0` | 100.00% [81.6, 100.0] |
| `ood25` | `r16_s6_counter_b` | 21.91% | 530 (21.2%) | `483-0-47` | 91.13% [88.4, 93.3] |

