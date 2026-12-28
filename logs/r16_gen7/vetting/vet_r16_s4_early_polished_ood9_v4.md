# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T09:13:32Z` | **Elapsed:** `58.4s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,v4_heldout` | `sim2real=True` | `greedy=False` | `seed=162251` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r16_s4_early_polished`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=150, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r16_gen7\r16_s4_early_polish\latest.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r16_s4_early_polished` | `661-0-239` \| **73.44%** [70.5, 76.2] / [70.6, 76.2] | **82.50%** [79.7, 85.0] | **85.43%** [82.6, 87.8] | `90/34` (62.0%) | `0/2` (1.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r16_s4_early_polished` |
| :--- | :---: |
| `indoor_pools` | `92 / 100` (96-0-4) |
| `off_piste` | `100 / 98` (99-0-1) |
| `zen_garden` | `100 / 100` (100-0-0) |
| `mountain_pass` | `98 / 100` (99-0-1) |
| `hydro_dam` | `16 / 28` (22-0-78) |
| `shipwreck` | `100 / 100` (100-0-0) |
| `yin_yang` | `74 / 90` (82-0-18) |
| `battle_river` | `90 / 34` (62-0-38) |
| `bloon_circles` | `0 / 2` (1-0-99) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r16_s4_early_polished` | **73.44%** (`661-0-239`) [70.5, 76.2] | **82.50%** (`660-0-140`) [79.7, 85.0] | **85.43%** (`598-0-102`) [82.6, 87.8] | **62.00%** (`62-0-38`) [52.2, 70.9] | **1.00%** (`1-0-99`) [0.2, 5.5] | — | — | — |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r16_s4_early_polished` | `c3_t128_fork25` | `393-0-7` | **98.25%** | [96.8, 99.5] | 98.0% / 98.5% | `-0.5pp` (`-0.38`) | 11.02 |
| `r16_s4_early_polished` | `c3_post_e2_cross_t128` | `389-0-11` | **97.25%** | [95.5, 98.8] | 97.5% / 97.0% | `+0.5pp` (`+0.31`) | 11.38 |
| `r16_s4_early_polished` | `s1_stage2_unlocked` | `379-1-20` | **94.88%** | [92.6, 96.9] | 97.5% / 92.2% | `+5.2pp` (`+2.38`) | 11.11 |
| `r16_s4_early_polished` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.61 |
| **`r16_s4_early_polished` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **96.79%** | — | — | mean \|skew\|=`2.08pp` | — |

