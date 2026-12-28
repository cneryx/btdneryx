# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T04:03:21Z` | **Elapsed:** `66.4s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,v4_heldout` | `sim2real=True` | `greedy=False` | `seed=152201` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r15_s3_tempo`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=1200, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r15_gen6\r15_s3_tempo\latest.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r15_s3_tempo` | `712-3-185` \| **79.28%** [76.5, 81.8] / [76.6, 81.9] | **87.19%** [84.7, 89.3] | **88.29%** [85.7, 90.5] | `84/75` (79.5%) | `0/32` (16.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r15_s3_tempo` |
| :--- | :---: |
| `indoor_pools` | `66 / 91` (78-1-21) |
| `off_piste` | `94 / 88` (91-0-9) |
| `zen_garden` | `90 / 86` (88-0-12) |
| `mountain_pass` | `92 / 99` (95-1-4) |
| `hydro_dam` | `94 / 90` (92-0-8) |
| `shipwreck` | `94 / 96` (95-0-5) |
| `yin_yang` | `60 / 96` (78-0-22) |
| `battle_river` | `84 / 75` (79-1-20) |
| `bloon_circles` | `0 / 32` (16-0-84) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r15_s3_tempo` | **79.28%** (`712-3-185`) [76.5, 81.8] | **87.19%** (`696-3-101`) [84.7, 89.3] | **88.29%** (`617-2-81`) [85.7, 90.5] | **79.50%** (`79-1-20`) [70.6, 86.2] | **16.00%** (`16-0-84`) [10.1, 24.4] | — | — | — |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r15_s3_tempo` | `c3_t128_fork25` | `356-0-44` | **89.00%** | [86.0, 92.0] | 90.0% / 88.0% | `+2.0pp` (`+0.64`) | 13.02 |
| `r15_s3_tempo` | `c3_post_e2_cross_t128` | `387-0-13` | **96.75%** | [95.0, 98.2] | 97.0% / 96.5% | `+0.5pp` (`+0.28`) | 13.29 |
| `r15_s3_tempo` | `s1_stage2_unlocked` | `380-0-20` | **95.00%** | [92.8, 97.0] | 94.5% / 95.5% | `-1.0pp` (`-0.46`) | 13.28 |
| `r15_s3_tempo` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.87 |
| **`r15_s3_tempo` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **93.58%** | — | — | mean \|skew\|=`1.17pp` | — |

