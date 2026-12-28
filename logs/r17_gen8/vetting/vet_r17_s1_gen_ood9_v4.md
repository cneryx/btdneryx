# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T16:04:09Z` | **Elapsed:** `88.5s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,v4_heldout` | `sim2real=True` | `greedy=False` | `seed=172201` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r17_s1_gen`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=1200, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r17_gen8\r17_s1_gen\latest.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r17_s1_gen` | `845-0-55` \| **93.89%** [92.1, 95.3] / [92.2, 95.3] | **98.38%** [97.2, 99.0] | **98.57%** [97.4, 99.2] | `100/94` (97.0%) | `34/82` (58.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r17_s1_gen` |
| :--- | :---: |
| `indoor_pools` | `98 / 96` (97-0-3) |
| `off_piste` | `98 / 100` (99-0-1) |
| `zen_garden` | `100 / 100` (100-0-0) |
| `mountain_pass` | `100 / 98` (99-0-1) |
| `hydro_dam` | `100 / 96` (98-0-2) |
| `shipwreck` | `100 / 100` (100-0-0) |
| `yin_yang` | `96 / 98` (97-0-3) |
| `battle_river` | `100 / 94` (97-0-3) |
| `bloon_circles` | `34 / 82` (58-0-42) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r17_s1_gen` | **93.89%** (`845-0-55`) [92.1, 95.3] | **98.38%** (`787-0-13`) [97.2, 99.0] | **98.57%** (`690-0-10`) [97.4, 99.2] | **97.00%** (`97-0-3`) [91.5, 99.0] | **58.00%** (`58-0-42`) [48.2, 67.2] | — | — | — |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r17_s1_gen` | `c3_t128_fork25` | `365-0-35` | **91.25%** | [88.5, 94.0] | 92.5% / 90.0% | `+2.5pp` (`+0.89`) | 12.99 |
| `r17_s1_gen` | `c3_post_e2_cross_t128` | `393-0-7` | **98.25%** | [97.0, 99.5] | 97.0% / 99.5% | `-2.5pp` (`-1.91`) | 14.45 |
| `r17_s1_gen` | `s1_stage2_unlocked` | `389-0-11` | **97.25%** | [95.5, 98.8] | 99.0% / 95.5% | `+3.5pp` (`+2.14`) | 13.96 |
| `r17_s1_gen` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 13.59 |
| **`r17_s1_gen` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **95.58%** | — | — | mean \|skew\|=`2.83pp` | — |

