# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T16:17:38Z` | **Elapsed:** `75.2s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,v4_heldout` | `sim2real=True` | `greedy=False` | `seed=172231` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r17_s4_jugg_macro`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=1000, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r17_gen8\r17_s4_jugg_macro\latest.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r17_s4_jugg_macro` | `682-3-215` \| **75.94%** [73.0, 78.6] / [73.1, 78.6] | **84.69%** [82.0, 87.0] | **89.57%** [87.1, 91.6] | `30/71` (50.5%) | `0/12` (6.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r17_s4_jugg_macro` |
| :--- | :---: |
| `indoor_pools` | `94 / 96` (95-0-5) |
| `off_piste` | `100 / 92` (96-0-4) |
| `zen_garden` | `100 / 94` (97-0-3) |
| `mountain_pass` | `100 / 99` (99-1-0) |
| `hydro_dam` | `94 / 59` (76-1-23) |
| `shipwreck` | `100 / 96` (98-0-2) |
| `yin_yang` | `48 / 82` (65-0-35) |
| `battle_river` | `30 / 71` (50-1-49) |
| `bloon_circles` | `0 / 12` (6-0-94) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r17_s4_jugg_macro` | **75.94%** (`682-3-215`) [73.0, 78.6] | **84.69%** (`676-3-121`) [82.0, 87.0] | **89.57%** (`626-2-72`) [87.1, 91.6] | **50.50%** (`50-1-49`) [40.9, 60.1] | **6.00%** (`6-0-94`) [2.8, 12.5] | — | — | — |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r17_s4_jugg_macro` | `c3_t128_fork25` | `195-3-202` | **49.12%** | [44.4, 54.0] | 48.5% / 49.8% | `-1.2pp` (`-0.25`) | 12.81 |
| `r17_s4_jugg_macro` | `c3_post_e2_cross_t128` | `387-0-13` | **96.75%** | [94.5, 98.5] | 96.5% / 97.0% | `-0.5pp` (`-0.28`) | 13.38 |
| `r17_s4_jugg_macro` | `s1_stage2_unlocked` | `395-1-4` | **98.88%** | [97.9, 99.8] | 99.0% / 98.8% | `+0.2pp` (`+0.24`) | 13.57 |
| `r17_s4_jugg_macro` | `baked_W` _(canary)_ | `398-0-2` | **99.50%** | [98.8, 100.0] | 99.5% / 99.5% | `+0.0pp` (`+0.00`) | 13.71 |
| **`r17_s4_jugg_macro` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **81.58%** | — | — | mean \|skew\|=`0.67pp` | — |

