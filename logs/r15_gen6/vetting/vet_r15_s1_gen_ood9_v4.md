# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T03:53:24Z` | **Elapsed:** `81.9s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,v4_heldout` | `sim2real=True` | `greedy=False` | `seed=152201` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r15_s1_gen`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=1200, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r15_gen6\r15_s1_gen\latest.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r15_s1_gen` | `823-1-76` \| **91.50%** [89.5, 93.2] / [89.7, 93.3] | **98.06%** [96.8, 98.8] | **98.57%** [97.4, 99.2] | `100/89` (94.5%) | `20/58` (39.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r15_s1_gen` |
| :--- | :---: |
| `indoor_pools` | `100 / 100` (100-0-0) |
| `off_piste` | `100 / 98` (99-0-1) |
| `zen_garden` | `100 / 98` (99-0-1) |
| `mountain_pass` | `100 / 100` (100-0-0) |
| `hydro_dam` | `100 / 100` (100-0-0) |
| `shipwreck` | `100 / 98` (99-0-1) |
| `yin_yang` | `94 / 92` (93-0-7) |
| `battle_river` | `100 / 89` (94-1-5) |
| `bloon_circles` | `20 / 58` (39-0-61) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r15_s1_gen` | **91.50%** (`823-1-76`) [89.5, 93.2] | **98.06%** (`784-1-15`) [96.8, 98.8] | **98.57%** (`690-0-10`) [97.4, 99.2] | **94.50%** (`94-1-5`) [88.2, 97.5] | **39.00%** (`39-0-61`) [30.0, 48.8] | — | — | — |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r15_s1_gen` | `c3_t128_fork25` | `397-0-3` | **99.25%** | [98.2, 100.0] | 99.0% / 99.5% | `-0.5pp` (`-0.58`) | 12.96 |
| `r15_s1_gen` | `c3_post_e2_cross_t128` | `398-0-2` | **99.50%** | [98.8, 100.0] | 99.5% / 99.5% | `+0.0pp` (`+0.00`) | 13.93 |
| `r15_s1_gen` | `s1_stage2_unlocked` | `397-0-3` | **99.25%** | [98.2, 100.0] | 99.0% / 99.5% | `-0.5pp` (`-0.58`) | 13.65 |
| `r15_s1_gen` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 13.03 |
| **`r15_s1_gen` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **99.33%** | — | — | mean \|skew\|=`0.33pp` | — |

