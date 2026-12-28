# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T16:15:47Z` | **Elapsed:** `95.5s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,v4_heldout` | `sim2real=True` | `greedy=False` | `seed=172251` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r17_s3_tempo_jugg_polished`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=150, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r17_gen8\r17_s3_tempo_jugg_polish\latest.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r17_s3_tempo_jugg_polished` | `826-0-74` \| **91.78%** [89.8, 93.4] / [90.0, 93.6] | **96.38%** [94.8, 97.5] | **97.14%** [95.6, 98.1] | `88/94` (91.0%) | `22/88` (55.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r17_s3_tempo_jugg_polished` |
| :--- | :---: |
| `indoor_pools` | `94 / 94` (94-0-6) |
| `off_piste` | `100 / 100` (100-0-0) |
| `zen_garden` | `98 / 100` (99-0-1) |
| `mountain_pass` | `98 / 96` (97-0-3) |
| `hydro_dam` | `98 / 90` (94-0-6) |
| `shipwreck` | `100 / 100` (100-0-0) |
| `yin_yang` | `98 / 94` (96-0-4) |
| `battle_river` | `88 / 94` (91-0-9) |
| `bloon_circles` | `22 / 88` (55-0-45) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r17_s3_tempo_jugg_polished` | **91.78%** (`826-0-74`) [89.8, 93.4] | **96.38%** (`771-0-29`) [94.8, 97.5] | **97.14%** (`680-0-20`) [95.6, 98.1] | **91.00%** (`91-0-9`) [83.8, 95.2] | **55.00%** (`55-0-45`) [45.2, 64.4] | — | — | — |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r17_s3_tempo_jugg_polished` | `c3_t128_fork25` | `249-0-151` | **62.25%** | [57.8, 66.8] | 60.5% / 64.0% | `-3.5pp` (`-0.72`) | 13.01 |
| `r17_s3_tempo_jugg_polished` | `c3_post_e2_cross_t128` | `395-0-5` | **98.75%** | [97.5, 99.8] | 99.5% / 98.0% | `+1.5pp` (`+1.35`) | 13.83 |
| `r17_s3_tempo_jugg_polished` | `s1_stage2_unlocked` | `390-0-10` | **97.50%** | [95.8, 99.0] | 98.0% / 97.0% | `+1.0pp` (`+0.64`) | 14.57 |
| `r17_s3_tempo_jugg_polished` | `baked_W` _(canary)_ | `399-0-1` | **99.75%** | [99.2, 100.0] | 100.0% / 99.5% | `+0.5pp` (`+1.00`) | 13.65 |
| **`r17_s3_tempo_jugg_polished` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **86.17%** | — | — | mean \|skew\|=`2.00pp` | — |

