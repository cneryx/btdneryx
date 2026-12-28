# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T05:25:40Z` | **Elapsed:** `189.4s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,dfa_ref,gauntlet,v4_heldout,forks,ood_ext` | `sim2real=True` | `greedy=False` | `seed=154001` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`exp_r14_end_diag`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=650, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r15_gen6\end_league\exp_r14_end_diag.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `exp_r14_end_diag` | `397-0-503` \| **44.11%** [40.9, 47.4] / [40.9, 47.3] | **49.50%** [46.0, 53.0] | **56.43%** [52.7, 60.1] | `2/0` (1.0%) | `2/0` (1.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `exp_r14_end_diag` |
| :--- | :---: |
| `indoor_pools` | `80 / 64` (72-0-28) |
| `off_piste` | `78 / 62` (70-0-30) |
| `zen_garden` | `64 / 68` (66-0-34) |
| `mountain_pass` | `72 / 48` (60-0-40) |
| `hydro_dam` | `24 / 26` (25-0-75) |
| `shipwreck` | `78 / 52` (65-0-35) |
| `yin_yang` | `34 / 40` (37-0-63) |
| `battle_river` | `2 / 0` (1-0-99) |
| `bloon_circles` | `2 / 0` (1-0-99) |

## 1b. Extended Strictly Held-Out 15 Maps (`OOD_EXT15` / `HELD_OUT_EXTENDED`, `seat=P0`)

| Subject | `OOD_EXT15` `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | GM WR% | PF WR% |
| :--- | :---: | ---: | ---: |
| `exp_r14_end_diag` | `710-0-790` \| **47.33%** [44.8, 49.9] / [44.9, 49.9] | 53.07% | 41.60% |

### Full Per-Map `OOD_EXT15` Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `exp_r14_end_diag` |
| :--- | :---: |
| `ink_blot` | `68 / 66` (67-0-33) |
| `mine` | `62 / 70` (66-0-34) |
| `leaky_pipes` | `58 / 56` (57-0-43) |
| `temple` | `78 / 46` (62-0-38) |
| `space_station` | `84 / 58` (71-0-29) |
| `the_rift` | `28 / 4` (16-0-84) |
| `ice_flow` | `74 / 82` (78-0-22) |
| `wizard_s_keep` | `4 / 12` (8-0-92) |
| `celtic_knot` | `82 / 70` (76-0-24) |
| `snowy_castle` | `76 / 30` (53-0-47) |
| `wattle_resorts` | `16 / 20` (18-0-82) |
| `bottomless_pit` | `44 / 24` (34-0-66) |
| `dungeon` | `58 / 34` (46-0-54) |
| `treasure_hunt` | `48 / 42` (45-0-55) |
| `mayan_temple` | `16 / 10` (13-0-87) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp_r14_end_diag` | **44.11%** (`397-0-503`) [40.9, 47.4] | **49.50%** (`396-0-404`) [46.0, 53.0] | **56.43%** (`395-0-305`) [52.7, 60.1] | **1.00%** (`1-0-99`) [0.2, 5.5] | **1.00%** (`1-0-99`) [0.2, 5.5] | **10.50%** (`10-1-89`) [5.9, 18.0] | **47.33%** (`710-0-790`) [44.8, 49.9] | **44.70%** (`1117-1-1382`) [42.8, 46.7] |

## 2. Native Rust `DfaReferenceBot` (`mode=26`, explicitly `seat=P0`)

_Note: Subject always plays `seat=P0` vs native Rust `DfaReferenceBot` (`mode=26`) as P1. `offside`, `concrete_alley`, and `water_hazard` are in-pool; **`battle_park`** is strictly held-out._

| Subject | Map (`in-pool` / `HELD-OUT`) | Seat | `W-D-L` | WR% [Wilson 95% CI] | AvgR | R18+% | R20+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exp_r14_end_diag` | `offside` (in-pool) | `P0` | `294-0-106` | **73.50%** [69.0, 77.6] | 16.75 | 56.5% | 0.0% | 3.5% | 0.00 | 0.00 |
| `exp_r14_end_diag` | `concrete_alley` (in-pool) | `P0` | `11-0-89` | **11.00%** [6.2, 18.6] | 14.74 | 11.0% | 1.0% | 2.0% | 0.00 | 0.00 |
| `exp_r14_end_diag` | `water_hazard` (in-pool) | `P0` | `4-0-96` | **4.00%** [1.6, 9.8] | 15.42 | 30.0% | 4.0% | 3.0% | 0.00 | 0.00 |
| `exp_r14_end_diag` | `battle_park` (**HELD-OUT**) | `P0` | `11-0-89` | **11.00%** [6.2, 18.6] | 15.20 | 17.0% | 8.0% | 2.0% | 0.00 | 0.00 |

## 3. Offside 10-Bot Gauntlet (`seat=P0`)

| Subject | Macro WR% | Total `W-D-L` | Pooled [Wilson 95% CI] | Worst Single Bot (WR%) | AvgR | R18+% | Farm% | Max 2-0+ | UpgFarmP1 |
| :--- | ---: | :---: | :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| `exp_r14_end_diag` | **76.78%** | `1534-3-463` | [74.9, 78.6] | `ProFarm` (45.5%) | 16.87 | 61.6% | 0.9% | 0.000 | 0.000 |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `exp_r14_end_diag` | `c3_t128_fork25` | `350-0-50` | **87.50%** | [84.0, 90.5] | 86.0% / 89.0% | `-3.0pp` (`-0.91`) | 12.80 |
| `exp_r14_end_diag` | `c3_post_e2_cross_t128` | `311-0-89` | **77.75%** | [73.8, 81.8] | 81.5% / 74.0% | `+7.5pp` (`+1.80`) | 12.94 |
| `exp_r14_end_diag` | `s1_stage2_unlocked` | `226-0-174` | **56.50%** | [51.8, 61.2] | 53.5% / 59.5% | `-6.0pp` (`-1.21`) | 12.70 |
| `exp_r14_end_diag` | `baked_W` _(canary)_ | `397-0-3` | **99.25%** | [98.2, 100.0] | 99.5% / 99.0% | `+0.5pp` (`+0.58`) | 14.16 |
| **`exp_r14_end_diag` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **73.92%** | — | — | mean \|skew\|=`5.50pp` | — |

## 5. Held-Out R16–R28 Late-Game Forks (True Paired-Snapshot Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | `seat_skew_pp` | AvgR | R25+% | SMFC/g | GZ/g |
| :--- | :--- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `exp_r14_end_diag` | `c3_t256_fork25` | `306-0-94` | **76.50%** | [72.5, 80.8] | `-3.0pp` | 25.64 | 57.2% | 5.77 | 0.14 |
| `exp_r14_end_diag` | `v5_randlock_anchor` | `143-2-255` | **36.00%** | [31.0, 40.8] | `-4.5pp` | 27.95 | 69.2% | 10.75 | 0.13 |

