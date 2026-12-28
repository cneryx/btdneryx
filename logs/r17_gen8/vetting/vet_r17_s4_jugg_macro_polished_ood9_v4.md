# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T16:25:22Z` | **Elapsed:** `75.5s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,v4_heldout` | `sim2real=True` | `greedy=False` | `seed=172251` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r17_s4_jugg_macro_polished`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=150, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r17_gen8\r17_s4_jugg_macro_polish\latest.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r17_s4_jugg_macro_polished` | `700-4-196` \| **78.00%** [75.2, 80.6] / [75.2, 80.7] | **87.12%** [84.6, 89.3] | **91.71%** [89.4, 93.5] | `52/58` (55.0%) | `0/10` (5.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r17_s4_jugg_macro_polished` |
| :--- | :---: |
| `indoor_pools` | `100 / 92` (96-0-4) |
| `off_piste` | `100 / 86` (93-0-7) |
| `zen_garden` | `100 / 100` (100-0-0) |
| `mountain_pass` | `100 / 99` (99-1-0) |
| `hydro_dam` | `98 / 73` (85-1-14) |
| `shipwreck` | `96 / 98` (97-0-3) |
| `yin_yang` | `66 / 76` (70-2-28) |
| `battle_river` | `52 / 58` (55-0-45) |
| `bloon_circles` | `0 / 10` (5-0-95) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r17_s4_jugg_macro_polished` | **78.00%** (`700-4-196`) [75.2, 80.6] | **87.12%** (`695-4-101`) [84.6, 89.3] | **91.71%** (`640-4-56`) [89.4, 93.5] | **55.00%** (`55-0-45`) [45.2, 64.4] | **5.00%** (`5-0-95`) [2.1, 11.2] | — | — | — |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r17_s4_jugg_macro_polished` | `c3_t128_fork25` | `194-1-205` | **48.62%** | [44.0, 53.1] | 51.8% / 45.5% | `+6.2pp` (`+1.25`) | 12.67 |
| `r17_s4_jugg_macro_polished` | `c3_post_e2_cross_t128` | `377-0-23` | **94.25%** | [91.8, 96.5] | 93.5% / 95.0% | `-1.5pp` (`-0.64`) | 13.37 |
| `r17_s4_jugg_macro_polished` | `s1_stage2_unlocked` | `385-0-15` | **96.25%** | [94.5, 98.0] | 96.0% / 96.5% | `-0.5pp` (`-0.26`) | 13.59 |
| `r17_s4_jugg_macro_polished` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 13.26 |
| **`r17_s4_jugg_macro_polished` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **79.71%** | — | — | mean \|skew\|=`2.75pp` | — |

