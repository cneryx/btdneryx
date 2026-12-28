# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T03:54:57Z` | **Elapsed:** `63.8s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,v4_heldout` | `sim2real=True` | `greedy=False` | `seed=152201` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r15_s2_jugg`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=1200, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r15_gen6\r15_s2_jugg\latest.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r15_s2_jugg` | `710-0-190` \| **78.89%** [76.1, 81.4] / [76.2, 81.6] | **87.75%** [85.3, 89.8] | **93.14%** [91.0, 94.8] | `48/52` (50.0%) | `2/14` (8.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r15_s2_jugg` |
| :--- | :---: |
| `indoor_pools` | `96 / 100` (98-0-2) |
| `off_piste` | `100 / 98` (99-0-1) |
| `zen_garden` | `100 / 100` (100-0-0) |
| `mountain_pass` | `100 / 96` (98-0-2) |
| `hydro_dam` | `92 / 74` (83-0-17) |
| `shipwreck` | `100 / 98` (99-0-1) |
| `yin_yang` | `56 / 94` (75-0-25) |
| `battle_river` | `48 / 52` (50-0-50) |
| `bloon_circles` | `2 / 14` (8-0-92) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r15_s2_jugg` | **78.89%** (`710-0-190`) [76.1, 81.4] | **87.75%** (`702-0-98`) [85.3, 89.8] | **93.14%** (`652-0-48`) [91.0, 94.8] | **50.00%** (`50-0-50`) [40.4, 59.6] | **8.00%** (`8-0-92`) [4.1, 15.0] | — | — | — |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r15_s2_jugg` | `c3_t128_fork25` | `364-0-36` | **91.00%** | [88.0, 93.8] | 88.5% / 93.5% | `-5.0pp` (`-1.75`) | 13.12 |
| `r15_s2_jugg` | `c3_post_e2_cross_t128` | `388-0-12` | **97.00%** | [95.0, 98.8] | 97.0% / 97.0% | `+0.0pp` (`+0.00`) | 13.23 |
| `r15_s2_jugg` | `s1_stage2_unlocked` | `387-0-13` | **96.75%** | [95.0, 98.2] | 97.0% / 96.5% | `+0.5pp` (`+0.28`) | 13.64 |
| `r15_s2_jugg` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 13.27 |
| **`r15_s2_jugg` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **94.92%** | — | — | mean \|skew\|=`1.83pp` | — |

