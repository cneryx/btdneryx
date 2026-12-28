# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T08:53:49Z` | **Elapsed:** `91.1s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,v4_heldout` | `sim2real=True` | `greedy=False` | `seed=162201` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r16_s1_gen`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=1200, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r16_gen7\r16_s1_gen\latest.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r16_s1_gen` | `844-3-53` \| **93.94%** [92.2, 95.3] / [92.3, 95.4] | **98.19%** [97.0, 98.9] | **98.79%** [97.7, 99.4] | `96/92` (94.0%) | `36/84` (60.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r16_s1_gen` |
| :--- | :---: |
| `indoor_pools` | `100 / 100` (100-0-0) |
| `off_piste` | `100 / 100` (100-0-0) |
| `zen_garden` | `96 / 100` (98-0-2) |
| `mountain_pass` | `98 / 100` (99-0-1) |
| `hydro_dam` | `100 / 97` (98-1-1) |
| `shipwreck` | `98 / 100` (99-0-1) |
| `yin_yang` | `97 / 97` (96-2-2) |
| `battle_river` | `96 / 92` (94-0-6) |
| `bloon_circles` | `36 / 84` (60-0-40) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r16_s1_gen` | **93.94%** (`844-3-53`) [92.2, 95.3] | **98.19%** (`784-3-13`) [97.0, 98.9] | **98.79%** (`690-3-7`) [97.7, 99.4] | **94.00%** (`94-0-6`) [87.5, 97.2] | **60.00%** (`60-0-40`) [50.2, 69.1] | — | — | — |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r16_s1_gen` | `c3_t128_fork25` | `366-0-34` | **91.50%** | [88.8, 94.0] | 92.0% / 91.0% | `+1.0pp` (`+0.36`) | 12.99 |
| `r16_s1_gen` | `c3_post_e2_cross_t128` | `398-0-2` | **99.50%** | [98.8, 100.0] | 99.5% / 99.5% | `+0.0pp` (`+0.00`) | 14.24 |
| `r16_s1_gen` | `s1_stage2_unlocked` | `381-0-19` | **95.25%** | [93.2, 97.2] | 94.5% / 96.0% | `-1.5pp` (`-0.70`) | 13.46 |
| `r16_s1_gen` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 13.29 |
| **`r16_s1_gen` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **95.42%** | — | — | mean \|skew\|=`0.83pp` | — |

