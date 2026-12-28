# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T04:01:46Z` | **Elapsed:** `67.5s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,v4_heldout` | `sim2real=True` | `greedy=False` | `seed=152201` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r15_s2_jugg_polished`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=150, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r15_gen6\r15_s2_jugg\latest.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r15_s2_jugg_polished` | `714-1-185` \| **79.39%** [76.6, 81.9] / [76.7, 82.0] | **88.31%** [85.9, 90.4] | **92.36%** [90.2, 94.1] | `58/62` (60.0%) | `2/14` (8.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r15_s2_jugg_polished` |
| :--- | :---: |
| `indoor_pools` | `98 / 98` (98-0-2) |
| `off_piste` | `100 / 98` (99-0-1) |
| `zen_garden` | `100 / 100` (100-0-0) |
| `mountain_pass` | `98 / 100` (99-0-1) |
| `hydro_dam` | `88 / 72` (80-0-20) |
| `shipwreck` | `100 / 98` (99-0-1) |
| `yin_yang` | `65 / 78` (71-1-28) |
| `battle_river` | `58 / 62` (60-0-40) |
| `bloon_circles` | `2 / 14` (8-0-92) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r15_s2_jugg_polished` | **79.39%** (`714-1-185`) [76.6, 81.9] | **88.31%** (`706-1-93`) [85.9, 90.4] | **92.36%** (`646-1-53`) [90.2, 94.1] | **60.00%** (`60-0-40`) [50.2, 69.1] | **8.00%** (`8-0-92`) [4.1, 15.0] | — | — | — |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r15_s2_jugg_polished` | `c3_t128_fork25` | `346-0-54` | **86.50%** | [83.0, 89.8] | 86.5% / 86.5% | `+0.0pp` (`+0.00`) | 13.16 |
| `r15_s2_jugg_polished` | `c3_post_e2_cross_t128` | `371-1-28` | **92.88%** | [90.1, 95.2] | 92.5% / 93.2% | `-0.8pp` (`-0.29`) | 13.17 |
| `r15_s2_jugg_polished` | `s1_stage2_unlocked` | `381-0-19` | **95.25%** | [93.2, 97.0] | 95.5% / 95.0% | `+0.5pp` (`+0.23`) | 13.66 |
| `r15_s2_jugg_polished` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 13.18 |
| **`r15_s2_jugg_polished` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **91.54%** | — | — | mean \|skew\|=`0.42pp` | — |

