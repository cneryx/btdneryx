# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T09:06:46Z` | **Elapsed:** `59.8s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,v4_heldout` | `sim2real=True` | `greedy=False` | `seed=162201` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r16_s4_early`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=1000, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r16_gen7\r16_s4_early\latest.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r16_s4_early` | `635-2-263` \| **70.67%** [67.6, 73.5] / [67.6, 73.7] | **79.38%** [76.4, 82.0] | **82.14%** [79.1, 84.8] | `86/34` (60.0%) | `2/0` (1.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r16_s4_early` |
| :--- | :---: |
| `indoor_pools` | `86 / 94` (90-0-10) |
| `off_piste` | `98 / 100` (99-0-1) |
| `zen_garden` | `96 / 100` (98-0-2) |
| `mountain_pass` | `93 / 88` (90-1-9) |
| `hydro_dam` | `10 / 50` (30-0-70) |
| `shipwreck` | `100 / 100` (100-0-0) |
| `yin_yang` | `55 / 80` (67-1-32) |
| `battle_river` | `86 / 34` (60-0-40) |
| `bloon_circles` | `2 / 0` (1-0-99) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r16_s4_early` | **70.67%** (`635-2-263`) [67.6, 73.5] | **79.38%** (`634-2-164`) [76.4, 82.0] | **82.14%** (`574-2-124`) [79.1, 84.8] | **60.00%** (`60-0-40`) [50.2, 69.1] | **1.00%** (`1-0-99`) [0.2, 5.5] | — | — | — |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r16_s4_early` | `c3_t128_fork25` | `364-0-36` | **91.00%** | [88.0, 93.8] | 90.5% / 91.5% | `-1.0pp` (`-0.35`) | 11.03 |
| `r16_s4_early` | `c3_post_e2_cross_t128` | `390-0-10` | **97.50%** | [96.0, 99.0] | 97.0% / 98.0% | `-1.0pp` (`-0.64`) | 11.44 |
| `r16_s4_early` | `s1_stage2_unlocked` | `350-1-49` | **87.62%** | [84.4, 90.6] | 87.0% / 88.2% | `-1.2pp` (`-0.38`) | 11.23 |
| `r16_s4_early` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.66 |
| **`r16_s4_early` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **92.04%** | — | — | mean \|skew\|=`1.08pp` | — |

