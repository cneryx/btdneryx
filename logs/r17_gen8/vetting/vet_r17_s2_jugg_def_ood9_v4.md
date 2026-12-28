# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T16:05:55Z` | **Elapsed:** `71.0s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,v4_heldout` | `sim2real=True` | `greedy=False` | `seed=172211` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r17_s2_jugg_def`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=1200, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r17_gen8\r17_s2_jugg_def\latest.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r17_s2_jugg_def` | `679-3-218` \| **75.61%** [72.7, 78.3] / [72.8, 78.4] | **84.56%** [81.9, 86.9] | **91.29%** [89.0, 93.2] | `31/44` (37.5%) | `0/8` (4.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r17_s2_jugg_def` |
| :--- | :---: |
| `indoor_pools` | `100 / 100` (100-0-0) |
| `off_piste` | `100 / 100` (100-0-0) |
| `zen_garden` | `100 / 100` (100-0-0) |
| `mountain_pass` | `98 / 100` (99-0-1) |
| `hydro_dam` | `82 / 62` (71-2-27) |
| `shipwreck` | `92 / 100` (96-0-4) |
| `yin_yang` | `60 / 84` (72-0-28) |
| `battle_river` | `31 / 44` (37-1-62) |
| `bloon_circles` | `0 / 8` (4-0-96) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r17_s2_jugg_def` | **75.61%** (`679-3-218`) [72.7, 78.3] | **84.56%** (`675-3-122`) [81.9, 86.9] | **91.29%** (`638-2-60`) [89.0, 93.2] | **37.50%** (`37-1-62`) [28.6, 47.3] | **4.00%** (`4-0-96`) [1.6, 9.8] | — | — | — |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r17_s2_jugg_def` | `c3_t128_fork25` | `289-1-110` | **72.38%** | [68.0, 76.6] | 71.2% / 73.5% | `-2.2pp` (`-0.50`) | 12.87 |
| `r17_s2_jugg_def` | `c3_post_e2_cross_t128` | `390-0-10` | **97.50%** | [96.0, 99.0] | 97.5% / 97.5% | `+0.0pp` (`+0.00`) | 13.17 |
| `r17_s2_jugg_def` | `s1_stage2_unlocked` | `338-0-62` | **84.50%** | [80.8, 88.0] | 86.5% / 82.5% | `+4.0pp` (`+1.10`) | 13.49 |
| `r17_s2_jugg_def` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 13.64 |
| **`r17_s2_jugg_def` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **84.79%** | — | — | mean \|skew\|=`2.08pp` | — |

