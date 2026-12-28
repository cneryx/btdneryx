# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T16:08:00Z` | **Elapsed:** `91.3s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,v4_heldout` | `sim2real=True` | `greedy=False` | `seed=172221` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r17_s3_tempo_jugg`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=1000, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r17_gen8\r17_s3_tempo_jugg\latest.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r17_s3_tempo_jugg` | `795-0-105` \| **88.33%** [86.1, 90.3] / [86.2, 90.4] | **95.75%** [94.1, 96.9] | **96.43%** [94.8, 97.6] | `94/88` (91.0%) | `10/48` (29.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r17_s3_tempo_jugg` |
| :--- | :---: |
| `indoor_pools` | `96 / 98` (97-0-3) |
| `off_piste` | `100 / 100` (100-0-0) |
| `zen_garden` | `100 / 100` (100-0-0) |
| `mountain_pass` | `96 / 96` (96-0-4) |
| `hydro_dam` | `96 / 88` (92-0-8) |
| `shipwreck` | `100 / 100` (100-0-0) |
| `yin_yang` | `96 / 84` (90-0-10) |
| `battle_river` | `94 / 88` (91-0-9) |
| `bloon_circles` | `10 / 48` (29-0-71) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r17_s3_tempo_jugg` | **88.33%** (`795-0-105`) [86.1, 90.3] | **95.75%** (`766-0-34`) [94.1, 96.9] | **96.43%** (`675-0-25`) [94.8, 97.6] | **91.00%** (`91-0-9`) [83.8, 95.2] | **29.00%** (`29-0-71`) [21.0, 38.5] | — | — | — |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r17_s3_tempo_jugg` | `c3_t128_fork25` | `258-1-141` | **64.62%** | [60.0, 69.2] | 61.8% / 67.5% | `-5.8pp` (`-1.20`) | 13.01 |
| `r17_s3_tempo_jugg` | `c3_post_e2_cross_t128` | `397-0-3` | **99.25%** | [98.2, 100.0] | 99.5% / 99.0% | `+0.5pp` (`+0.58`) | 13.87 |
| `r17_s3_tempo_jugg` | `s1_stage2_unlocked` | `398-0-2` | **99.50%** | [98.8, 100.0] | 99.5% / 99.5% | `+0.0pp` (`+0.00`) | 14.79 |
| `r17_s3_tempo_jugg` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 13.95 |
| **`r17_s3_tempo_jugg` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **87.79%** | — | — | mean \|skew\|=`2.08pp` | — |

