# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T04:10:11Z` | **Elapsed:** `66.3s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,v4_heldout` | `sim2real=True` | `greedy=False` | `seed=152201` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r15_s3_tempo_polished`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=150, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r15_gen6\r15_s3_tempo\latest.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r15_s3_tempo_polished` | `775-0-125` \| **86.11%** [83.7, 88.2] / [83.8, 88.3] | **93.88%** [92.0, 95.3] | **94.57%** [92.6, 96.0] | `98/80` (89.0%) | `6/42` (24.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r15_s3_tempo_polished` |
| :--- | :---: |
| `indoor_pools` | `94 / 92` (93-0-7) |
| `off_piste` | `98 / 84` (91-0-9) |
| `zen_garden` | `98 / 88` (93-0-7) |
| `mountain_pass` | `98 / 100` (99-0-1) |
| `hydro_dam` | `100 / 90` (95-0-5) |
| `shipwreck` | `100 / 100` (100-0-0) |
| `yin_yang` | `90 / 92` (91-0-9) |
| `battle_river` | `98 / 80` (89-0-11) |
| `bloon_circles` | `6 / 42` (24-0-76) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r15_s3_tempo_polished` | **86.11%** (`775-0-125`) [83.7, 88.2] | **93.88%** (`751-0-49`) [92.0, 95.3] | **94.57%** (`662-0-38`) [92.6, 96.0] | **89.00%** (`89-0-11`) [81.4, 93.8] | **24.00%** (`24-0-76`) [16.7, 33.2] | — | — | — |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r15_s3_tempo_polished` | `c3_t128_fork25` | `375-0-25` | **93.75%** | [91.2, 96.0] | 92.5% / 95.0% | `-2.5pp` (`-1.03`) | 12.98 |
| `r15_s3_tempo_polished` | `c3_post_e2_cross_t128` | `397-0-3` | **99.25%** | [98.2, 100.0] | 99.0% / 99.5% | `-0.5pp` (`-0.58`) | 13.23 |
| `r15_s3_tempo_polished` | `s1_stage2_unlocked` | `379-0-21` | **94.75%** | [92.5, 96.8] | 94.0% / 95.5% | `-1.5pp` (`-0.67`) | 13.27 |
| `r15_s3_tempo_polished` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.98 |
| **`r15_s3_tempo_polished` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **95.92%** | — | — | mean \|skew\|=`1.50pp` | — |

