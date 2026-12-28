# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T10:46:53Z` | **Elapsed:** `78.6s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,v4_heldout` | `sim2real=True` | `greedy=False` | `seed=162401` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r16_s6_counter_b`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=700, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r16_gen7\r16_s6_counter_b\latest.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r16_s6_counter_b` | `804-0-96` \| **89.33%** [87.2, 91.2] / [87.3, 91.2] | **94.88%** [93.1, 96.2] | **94.71%** [92.8, 96.1] | `98/94` (96.0%) | `16/74` (45.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r16_s6_counter_b` |
| :--- | :---: |
| `indoor_pools` | `76 / 88` (82-0-18) |
| `off_piste` | `100 / 94` (97-0-3) |
| `zen_garden` | `100 / 96` (98-0-2) |
| `mountain_pass` | `100 / 92` (96-0-4) |
| `hydro_dam` | `98 / 96` (97-0-3) |
| `shipwreck` | `100 / 100` (100-0-0) |
| `yin_yang` | `94 / 92` (93-0-7) |
| `battle_river` | `98 / 94` (96-0-4) |
| `bloon_circles` | `16 / 74` (45-0-55) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r16_s6_counter_b` | **89.33%** (`804-0-96`) [87.2, 91.2] | **94.88%** (`759-0-41`) [93.1, 96.2] | **94.71%** (`663-0-37`) [92.8, 96.1] | **96.00%** (`96-0-4`) [90.2, 98.4] | **45.00%** (`45-0-55`) [35.6, 54.8] | — | — | — |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r16_s6_counter_b` | `c3_t128_fork25` | `281-2-117` | **70.50%** | [66.4, 74.5] | 71.5% / 69.5% | `+2.0pp` (`+0.44`) | 13.00 |
| `r16_s6_counter_b` | `c3_post_e2_cross_t128` | `393-0-7` | **98.25%** | [97.0, 99.5] | 99.5% / 97.0% | `+2.5pp` (`+1.91`) | 13.46 |
| `r16_s6_counter_b` | `s1_stage2_unlocked` | `389-0-11` | **97.25%** | [95.8, 98.8] | 96.5% / 98.0% | `-1.5pp` (`-0.92`) | 13.50 |
| `r16_s6_counter_b` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.97 |
| **`r16_s6_counter_b` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **88.67%** | — | — | mean \|skew\|=`2.00pp` | — |

