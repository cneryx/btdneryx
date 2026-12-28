# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T08:57:58Z` | **Elapsed:** `84.1s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,v4_heldout` | `sim2real=True` | `greedy=False` | `seed=162201` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r16_s3_tempo`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=1000, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r16_gen7\r16_s3_tempo\latest.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r16_s3_tempo` | `771-0-129` \| **85.67%** [83.2, 87.8] / [83.3, 87.9] | **90.50%** [88.3, 92.3] | **92.57%** [90.4, 94.3] | `76/76` (76.0%) | `12/82` (47.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r16_s3_tempo` |
| :--- | :---: |
| `indoor_pools` | `94 / 94` (94-0-6) |
| `off_piste` | `98 / 94` (96-0-4) |
| `zen_garden` | `94 / 92` (93-0-7) |
| `mountain_pass` | `98 / 88` (93-0-7) |
| `hydro_dam` | `94 / 76` (85-0-15) |
| `shipwreck` | `100 / 98` (99-0-1) |
| `yin_yang` | `84 / 92` (88-0-12) |
| `battle_river` | `76 / 76` (76-0-24) |
| `bloon_circles` | `12 / 82` (47-0-53) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r16_s3_tempo` | **85.67%** (`771-0-129`) [83.2, 87.8] | **90.50%** (`724-0-76`) [88.3, 92.3] | **92.57%** (`648-0-52`) [90.4, 94.3] | **76.00%** (`76-0-24`) [66.8, 83.3] | **47.00%** (`47-0-53`) [37.5, 56.7] | — | — | — |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r16_s3_tempo` | `c3_t128_fork25` | `330-1-69` | **82.62%** | [79.1, 86.1] | 81.8% / 83.5% | `-1.8pp` (`-0.46`) | 13.01 |
| `r16_s3_tempo` | `c3_post_e2_cross_t128` | `394-0-6` | **98.50%** | [97.2, 99.5] | 98.5% / 98.5% | `+0.0pp` (`+0.00`) | 13.77 |
| `r16_s3_tempo` | `s1_stage2_unlocked` | `383-0-17` | **95.75%** | [93.8, 97.5] | 97.0% / 94.5% | `+2.5pp` (`+1.24`) | 13.53 |
| `r16_s3_tempo` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.99 |
| **`r16_s3_tempo` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **92.29%** | — | — | mean \|skew\|=`1.42pp` | — |

