# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T04:11:38Z` | **Elapsed:** `58.4s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,v4_heldout` | `sim2real=True` | `greedy=False` | `seed=152201` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r15_s4_early`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=1100, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r15_gen6\r15_s4_early\latest.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r15_s4_early` | `717-0-183` \| **79.67%** [76.9, 82.2] / [77.1, 82.3] | **89.50%** [87.2, 91.4] | **92.57%** [90.4, 94.3] | `88/48` (68.0%) | `0/2` (1.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r15_s4_early` |
| :--- | :---: |
| `indoor_pools` | `100 / 96` (98-0-2) |
| `off_piste` | `100 / 100` (100-0-0) |
| `zen_garden` | `100 / 100` (100-0-0) |
| `mountain_pass` | `94 / 100` (97-0-3) |
| `hydro_dam` | `96 / 46` (71-0-29) |
| `shipwreck` | `100 / 100` (100-0-0) |
| `yin_yang` | `78 / 86` (82-0-18) |
| `battle_river` | `88 / 48` (68-0-32) |
| `bloon_circles` | `0 / 2` (1-0-99) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r15_s4_early` | **79.67%** (`717-0-183`) [76.9, 82.2] | **89.50%** (`716-0-84`) [87.2, 91.4] | **92.57%** (`648-0-52`) [90.4, 94.3] | **68.00%** (`68-0-32`) [58.3, 76.3] | **1.00%** (`1-0-99`) [0.2, 5.5] | — | — | — |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r15_s4_early` | `c3_t128_fork25` | `337-1-62` | **84.38%** | [80.5, 88.1] | 84.2% / 84.5% | `-0.2pp` (`-0.07`) | 10.99 |
| `r15_s4_early` | `c3_post_e2_cross_t128` | `394-0-6` | **98.50%** | [97.2, 99.5] | 99.0% / 98.0% | `+1.0pp` (`+0.82`) | 11.45 |
| `r15_s4_early` | `s1_stage2_unlocked` | `276-2-122` | **69.25%** | [64.9, 73.5] | 73.8% / 64.8% | `+9.0pp` (`+1.95`) | 11.12 |
| `r15_s4_early` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.45 |
| **`r15_s4_early` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **84.04%** | — | — | mean \|skew\|=`3.42pp` | — |

