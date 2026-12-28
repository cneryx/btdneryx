# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T10:45:02Z` | **Elapsed:** `58.9s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,v4_heldout` | `sim2real=True` | `greedy=False` | `seed=162251` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r16_s5_counter_a_polished`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=150, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r16_gen7\r16_s5_counter_a_polish\latest.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r16_s5_counter_a_polished` | `702-0-198` \| **78.00%** [75.2, 80.6] / [75.2, 80.7] | **87.75%** [85.3, 89.8] | **89.57%** [87.1, 91.6] | `100/50` (75.0%) | `0/0` (0.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r16_s5_counter_a_polished` |
| :--- | :---: |
| `indoor_pools` | `96 / 92` (94-0-6) |
| `off_piste` | `100 / 100` (100-0-0) |
| `zen_garden` | `100 / 100` (100-0-0) |
| `mountain_pass` | `94 / 98` (96-0-4) |
| `hydro_dam` | `62 / 56` (59-0-41) |
| `shipwreck` | `100 / 98` (99-0-1) |
| `yin_yang` | `60 / 98` (79-0-21) |
| `battle_river` | `100 / 50` (75-0-25) |
| `bloon_circles` | `0 / 0` (0-0-100) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r16_s5_counter_a_polished` | **78.00%** (`702-0-198`) [75.2, 80.6] | **87.75%** (`702-0-98`) [85.3, 89.8] | **89.57%** (`627-0-73`) [87.1, 91.6] | **75.00%** (`75-0-25`) [65.7, 82.5] | **0.00%** (`0-0-100`) [0.0, 3.7] | — | — | — |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r16_s5_counter_a_polished` | `c3_t128_fork25` | `386-0-14` | **96.50%** | [94.5, 98.2] | 96.0% / 97.0% | `-1.0pp` (`-0.54`) | 11.03 |
| `r16_s5_counter_a_polished` | `c3_post_e2_cross_t128` | `394-0-6` | **98.50%** | [97.2, 99.5] | 98.0% / 99.0% | `-1.0pp` (`-0.82`) | 11.52 |
| `r16_s5_counter_a_polished` | `s1_stage2_unlocked` | `339-3-58` | **85.12%** | [81.6, 88.4] | 85.2% / 85.0% | `+0.2pp` (`+0.07`) | 11.23 |
| `r16_s5_counter_a_polished` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.15 |
| **`r16_s5_counter_a_polished` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **93.37%** | — | — | mean \|skew\|=`0.75pp` | — |

