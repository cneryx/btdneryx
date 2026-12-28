# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T09:05:16Z` | **Elapsed:** `75.9s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,v4_heldout` | `sim2real=True` | `greedy=False` | `seed=162251` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r16_s3_tempo_polished`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=150, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r16_gen7\r16_s3_tempo_polish\latest.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r16_s3_tempo_polished` | `795-0-105` \| **88.33%** [86.1, 90.3] / [86.2, 90.4] | **93.75%** [91.8, 95.2] | **94.57%** [92.6, 96.0] | `96/80` (88.0%) | `4/86` (45.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r16_s3_tempo_polished` |
| :--- | :---: |
| `indoor_pools` | `88 / 92` (90-0-10) |
| `off_piste` | `100 / 96` (98-0-2) |
| `zen_garden` | `100 / 96` (98-0-2) |
| `mountain_pass` | `100 / 94` (97-0-3) |
| `hydro_dam` | `98 / 74` (86-0-14) |
| `shipwreck` | `100 / 98` (99-0-1) |
| `yin_yang` | `92 / 96` (94-0-6) |
| `battle_river` | `96 / 80` (88-0-12) |
| `bloon_circles` | `4 / 86` (45-0-55) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r16_s3_tempo_polished` | **88.33%** (`795-0-105`) [86.1, 90.3] | **93.75%** (`750-0-50`) [91.8, 95.2] | **94.57%** (`662-0-38`) [92.6, 96.0] | **88.00%** (`88-0-12`) [80.2, 93.0] | **45.00%** (`45-0-55`) [35.6, 54.8] | — | — | — |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r16_s3_tempo_polished` | `c3_t128_fork25` | `325-0-75` | **81.25%** | [77.5, 85.0] | 80.5% / 82.0% | `-1.5pp` (`-0.38`) | 12.98 |
| `r16_s3_tempo_polished` | `c3_post_e2_cross_t128` | `396-0-4` | **99.00%** | [98.0, 99.8] | 99.0% / 99.0% | `+0.0pp` (`+0.00`) | 13.32 |
| `r16_s3_tempo_polished` | `s1_stage2_unlocked` | `391-0-9` | **97.75%** | [96.2, 99.0] | 97.0% / 98.5% | `-1.5pp` (`-1.01`) | 13.35 |
| `r16_s3_tempo_polished` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.89 |
| **`r16_s3_tempo_polished` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **92.67%** | — | — | mean \|skew\|=`1.00pp` | — |

