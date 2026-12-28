# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T00:20:13Z` | **Elapsed:** `413.1s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=144001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`end_deploy_minimax`** | True-Sampled Ensemble (`eff_supp=2.874`) | 4 members | `r13_s1_gen`=10.30% (obs=1102, ep_lk=False), `r11_g2_s2`=9.14% (obs=1102, ep_lk=False), `r14_s2_jugg`=45.02% (obs=1102, ep_lk=False), `r14_s4_early`=35.53% (obs=1102, ep_lk=False) |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `end_deploy_minimax` | `619-3-278` \| **68.94%** [65.8, 71.9] / [65.9, 72.0] | **77.44%** [74.4, 80.2] | **83.21%** [80.3, 85.8] | `24/50` (37.0%) | `0/2` (1.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `end_deploy_minimax` |
| :--- | :---: |
| `indoor_pools` | `80 / 86` (83-0-17) |
| `off_piste` | `96 / 95` (95-1-4) |
| `zen_garden` | `100 / 92` (96-0-4) |
| `mountain_pass` | `71 / 92` (81-1-18) |
| `hydro_dam` | `80 / 70` (75-0-25) |
| `shipwreck` | `88 / 100` (94-0-6) |
| `yin_yang` | `43 / 72` (57-1-42) |
| `battle_river` | `24 / 50` (37-0-63) |
| `bloon_circles` | `0 / 2` (1-0-99) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `end_deploy_minimax` | `1122-5-373` \| **74.97%** [72.7, 77.1] / [72.8, 77.1] | 68.80% | 81.13% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `end_deploy_minimax` |
| :--- | :---: |
| `ink_blot` | `98 / 98` (98-0-2) |
| `mine` | `100 / 100` (100-0-0) |
| `leaky_pipes` | `90 / 98` (94-0-6) |
| `temple` | `64 / 56` (60-0-40) |
| `space_station` | `66 / 88` (77-0-23) |
| `the_rift` | `54 / 78` (66-0-34) |
| `ice_flow` | `91 / 100` (95-1-4) |
| `wizard_s_keep` | `25 / 72` (48-1-51) |
| `celtic_knot` | `82 / 96` (88-2-10) |
| `snowy_castle` | `64 / 56` (60-0-40) |
| `wattle_resorts` | `20 / 58` (39-0-61) |
| `bottomless_pit` | `62 / 88` (75-0-25) |
| `dungeon` | `92 / 88` (90-0-10) |
| `treasure_hunt` | `92 / 75` (83-1-16) |
| `mayan_temple` | `32 / 66` (49-0-51) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `end_deploy_minimax` | **68.94%** (`619-3-278`) [65.8, 71.9] | **77.44%** (`618-3-179`) [74.4, 80.2] | **83.21%** (`581-3-116`) [80.3, 85.8] | **37.00%** (`37-0-63`) [28.2, 46.8] | **1.00%** (`1-0-99`) [0.2, 5.5] | **43.00%** (`42-2-56`) [33.7, 52.8] | **74.97%** (`1122-5-373`) [72.7, 77.1] | **71.52%** (`1783-10-707`) [69.7, 73.3] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `end_deploy_minimax` | `offside` (in-pool) | `P0` | `390-0-10` | **97.50%** [95.5, 98.6] | 13.84 | 7.0% | 0.0% | 5.5% | 0.00 | 0.00 |
| `end_deploy_minimax` | `concrete_alley` (in-pool) | `P0` | `44-0-56` | **44.00%** [34.7, 53.8] | 14.31 | 14.0% | 0.0% | 11.0% | 0.00 | 0.01 |
| `end_deploy_minimax` | `water_hazard` (in-pool) | `P0` | `41-0-59` | **41.00%** [31.9, 50.8] | 14.19 | 9.0% | 0.0% | 20.0% | 0.00 | 0.01 |
| `end_deploy_minimax` | `battle_park` (**HELD-OUT**) | `P0` | `25-0-75` | **25.00%** [17.6, 34.3] | 14.69 | 11.0% | 0.0% | 25.0% | 0.00 | 0.02 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `end_deploy_minimax` | **98.45%** | `1969-0-31` | [97.8, 98.9] | `GreedyBot` (95.0%) | 14.03 | 24.2% | 1.1% | 0.001 | 0.002 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `end_deploy_minimax` | `c3_t128_fork25` | `265-0-135` | **66.25%** | [61.5, 70.8] | 65.5% / 67.0% | `-1.5pp` (`-0.32`) | 12.75 |
| `end_deploy_minimax` | `c3_post_e2_cross_t128` | `262-0-138` | **65.50%** | [60.8, 70.2] | 66.0% / 65.0% | `+1.0pp` (`+0.21`) | 12.77 |
| `end_deploy_minimax` | `s1_stage2_unlocked` | `242-1-157` | **60.62%** | [55.6, 65.5] | 59.8% / 61.5% | `-1.8pp` (`-0.36`) | 12.78 |
| `end_deploy_minimax` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 13.15 |
| **`end_deploy_minimax` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **64.12%** | — | — | mean \|skew\|=`1.42pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `end_deploy_minimax` | `c3_t256_fork25` | `274-0-126` | **68.50%** | [63.8, 72.8] | `-3.0pp` | 23.66 | 49.2% | 3.17 | 0.05 |
| `end_deploy_minimax` | `v5_randlock_anchor` | `150-4-246` | **38.00%** | [33.5, 42.8] | `+12.5pp` | 24.54 | 51.0% | 4.50 | 0.06 |

## 6. True-Sampled Ensemble Per-Member Breakdown

### Ensemble `end_deploy_minimax` (`eff_support=2.874`)

| Suite / Match | Member | Target Wt | Sampled N (Emp Wt) | `W-D-L` | Member WR% [Wilson 95% CI] |
| :--- | :--- | ---: | :---: | :---: | :---: |
| `ood9` | `r13_s1_gen` | 10.30% | 97 (10.8%) | `79-0-18` | 81.44% [72.6, 87.9] |
| `ood9` | `r11_g2_s2` | 9.14% | 86 (9.6%) | `67-1-18` | 78.49% [68.7, 85.8] |
| `ood9` | `r14_s2_jugg` | 45.02% | 422 (46.9%) | `299-1-122` | 70.97% [66.5, 75.1] |
| `ood9` | `r14_s4_early` | 35.53% | 295 (32.8%) | `174-1-120` | 59.15% [53.5, 64.6] |
| `dfa_ref:offside` | `r13_s1_gen` | 10.30% | 47 (11.8%) | `44-0-3` | 93.62% [82.8, 97.8] |
| `dfa_ref:offside` | `r11_g2_s2` | 9.14% | 30 (7.5%) | `25-0-5` | 83.33% [66.4, 92.7] |
| `dfa_ref:offside` | `r14_s2_jugg` | 45.02% | 197 (49.2%) | `195-0-2` | 98.98% [96.4, 99.7] |
| `dfa_ref:offside` | `r14_s4_early` | 35.53% | 126 (31.5%) | `126-0-0` | 100.00% [97.0, 100.0] |
| `dfa_ref:concrete_alley` | `r13_s1_gen` | 10.30% | 11 (11.0%) | `1-0-10` | 9.09% [1.6, 37.7] |
| `dfa_ref:concrete_alley` | `r11_g2_s2` | 9.14% | 8 (8.0%) | `0-0-8` | 0.00% [0.0, 32.4] |
| `dfa_ref:concrete_alley` | `r14_s2_jugg` | 45.02% | 51 (51.0%) | `43-0-8` | 84.31% [72.0, 91.8] |
| `dfa_ref:concrete_alley` | `r14_s4_early` | 35.53% | 30 (30.0%) | `0-0-30` | 0.00% [0.0, 11.3] |
| `dfa_ref:water_hazard` | `r13_s1_gen` | 10.30% | 6 (6.0%) | `1-0-5` | 16.67% [3.0, 56.4] |
| `dfa_ref:water_hazard` | `r11_g2_s2` | 9.14% | 5 (5.0%) | `2-0-3` | 40.00% [11.8, 76.9] |
| `dfa_ref:water_hazard` | `r14_s2_jugg` | 45.02% | 44 (44.0%) | `36-0-8` | 81.82% [68.0, 90.5] |
| `dfa_ref:water_hazard` | `r14_s4_early` | 35.53% | 45 (45.0%) | `2-0-43` | 4.44% [1.2, 14.8] |
| `dfa_ref:battle_park` | `r13_s1_gen` | 10.30% | 10 (10.0%) | `0-0-10` | 0.00% [0.0, 27.8] |
| `dfa_ref:battle_park` | `r11_g2_s2` | 9.14% | 12 (12.0%) | `2-0-10` | 16.67% [4.7, 44.8] |
| `dfa_ref:battle_park` | `r14_s2_jugg` | 45.02% | 44 (44.0%) | `21-0-23` | 47.73% [33.8, 62.1] |
| `dfa_ref:battle_park` | `r14_s4_early` | 35.53% | 34 (34.0%) | `2-0-32` | 5.88% [1.6, 19.1] |
| `gauntlet` | `r13_s1_gen` | 10.30% | 195 (9.8%) | `193-0-2` | 98.97% [96.3, 99.7] |
| `gauntlet` | `r11_g2_s2` | 9.14% | 186 (9.3%) | `183-0-3` | 98.39% [95.4, 99.5] |
| `gauntlet` | `r14_s2_jugg` | 45.02% | 916 (45.8%) | `907-0-9` | 99.02% [98.1, 99.5] |
| `gauntlet` | `r14_s4_early` | 35.53% | 703 (35.1%) | `686-0-17` | 97.58% [96.2, 98.5] |
| `v4:c3_t128_fork25` | `r13_s1_gen` | 10.30% | 37 (9.2%) | `35-0-2` | 94.59% [82.3, 98.5] |
| `v4:c3_t128_fork25` | `r11_g2_s2` | 9.14% | 45 (11.2%) | `45-0-0` | 100.00% [92.1, 100.0] |
| `v4:c3_t128_fork25` | `r14_s2_jugg` | 45.02% | 191 (47.8%) | `127-0-64` | 66.49% [59.5, 72.8] |
| `v4:c3_t128_fork25` | `r14_s4_early` | 35.53% | 127 (31.8%) | `58-0-69` | 45.67% [37.3, 54.3] |
| `v4:c3_post_e2_cross_t128` | `r13_s1_gen` | 10.30% | 46 (11.5%) | `46-0-0` | 100.00% [92.3, 100.0] |
| `v4:c3_post_e2_cross_t128` | `r11_g2_s2` | 9.14% | 40 (10.0%) | `34-0-6` | 85.00% [70.9, 92.9] |
| `v4:c3_post_e2_cross_t128` | `r14_s2_jugg` | 45.02% | 172 (43.0%) | `141-0-31` | 81.98% [75.5, 87.0] |
| `v4:c3_post_e2_cross_t128` | `r14_s4_early` | 35.53% | 142 (35.5%) | `41-0-101` | 28.87% [22.1, 36.8] |
| `v4:s1_stage2_unlocked` | `r13_s1_gen` | 10.30% | 38 (9.5%) | `38-0-0` | 100.00% [90.8, 100.0] |
| `v4:s1_stage2_unlocked` | `r11_g2_s2` | 9.14% | 46 (11.5%) | `44-0-2` | 95.65% [85.5, 98.8] |
| `v4:s1_stage2_unlocked` | `r14_s2_jugg` | 45.02% | 181 (45.2%) | `152-1-28` | 84.25% [78.2, 88.8] |
| `v4:s1_stage2_unlocked` | `r14_s4_early` | 35.53% | 135 (33.8%) | `8-0-127` | 5.93% [3.0, 11.3] |
| `v4:baked_W` | `r13_s1_gen` | 10.30% | 33 (8.2%) | `33-0-0` | 100.00% [89.6, 100.0] |
| `v4:baked_W` | `r11_g2_s2` | 9.14% | 39 (9.8%) | `39-0-0` | 100.00% [91.0, 100.0] |
| `v4:baked_W` | `r14_s2_jugg` | 45.02% | 181 (45.2%) | `181-0-0` | 100.00% [97.9, 100.0] |
| `v4:baked_W` | `r14_s4_early` | 35.53% | 147 (36.8%) | `147-0-0` | 100.00% [97.5, 100.0] |
| `forks:c3_t256_fork25` | `r13_s1_gen` | 10.30% | 35 (8.8%) | `27-0-8` | 77.14% [61.0, 87.9] |
| `forks:c3_t256_fork25` | `r11_g2_s2` | 9.14% | 44 (11.0%) | `20-0-24` | 45.45% [31.7, 59.9] |
| `forks:c3_t256_fork25` | `r14_s2_jugg` | 45.02% | 182 (45.5%) | `138-0-44` | 75.82% [69.1, 81.5] |
| `forks:c3_t256_fork25` | `r14_s4_early` | 35.53% | 139 (34.8%) | `89-0-50` | 64.03% [55.8, 71.5] |
| `forks:v5_randlock_anchor` | `r13_s1_gen` | 10.30% | 40 (10.0%) | `16-0-24` | 40.00% [26.4, 55.4] |
| `forks:v5_randlock_anchor` | `r11_g2_s2` | 9.14% | 30 (7.5%) | `7-0-23` | 23.33% [11.8, 40.9] |
| `forks:v5_randlock_anchor` | `r14_s2_jugg` | 45.02% | 179 (44.8%) | `64-2-113` | 36.31% [29.6, 43.6] |
| `forks:v5_randlock_anchor` | `r14_s4_early` | 35.53% | 151 (37.8%) | `63-2-86` | 42.38% [34.8, 50.4] |
| `ood_ext` | `r13_s1_gen` | 10.30% | 139 (9.3%) | `135-0-4` | 97.12% [92.8, 98.9] |
| `ood_ext` | `r11_g2_s2` | 9.14% | 145 (9.7%) | `134-1-10` | 92.76% [87.3, 96.0] |
| `ood_ext` | `r14_s2_jugg` | 45.02% | 678 (45.2%) | `524-2-152` | 77.43% [74.1, 80.4] |
| `ood_ext` | `r14_s4_early` | 35.53% | 538 (35.9%) | `329-2-207` | 61.34% [57.2, 65.4] |
| `ood25` | `r13_s1_gen` | 10.30% | 248 (9.9%) | `222-0-26` | 89.52% [85.1, 92.7] |
| `ood25` | `r11_g2_s2` | 9.14% | 240 (9.6%) | `207-2-31` | 86.67% [81.8, 90.4] |
| `ood25` | `r14_s2_jugg` | 45.02% | 1147 (45.9%) | `839-4-304` | 73.32% [70.7, 75.8] |
| `ood25` | `r14_s4_early` | 35.53% | 865 (34.6%) | `515-4-346` | 59.77% [56.5, 63.0] |

