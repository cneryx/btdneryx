# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T08:56:01Z` | **Elapsed:** `97.3s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,v4_heldout` | `sim2real=True` | `greedy=False` | `seed=162201` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r16_s2_moab`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=1000, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r16_gen7\r16_s2_moab\latest.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r16_s2_moab` | `833-2-65` \| **92.67%** [90.8, 94.2] / [90.9, 94.3] | **95.38%** [93.7, 96.6] | **97.86%** [96.5, 98.7] | `78/78` (78.0%) | `60/82` (71.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r16_s2_moab` |
| :--- | :---: |
| `indoor_pools` | `94 / 100` (97-0-3) |
| `off_piste` | `100 / 98` (99-0-1) |
| `zen_garden` | `100 / 98` (99-0-1) |
| `mountain_pass` | `100 / 98` (99-0-1) |
| `hydro_dam` | `100 / 100` (100-0-0) |
| `shipwreck` | `100 / 100` (100-0-0) |
| `yin_yang` | `86 / 96` (90-2-8) |
| `battle_river` | `78 / 78` (78-0-22) |
| `bloon_circles` | `60 / 82` (71-0-29) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r16_s2_moab` | **92.67%** (`833-2-65`) [90.8, 94.2] | **95.38%** (`762-2-36`) [93.7, 96.6] | **97.86%** (`684-2-14`) [96.5, 98.7] | **78.00%** (`78-0-22`) [68.9, 85.0] | **71.00%** (`71-0-29`) [61.5, 79.0] | — | — | — |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r16_s2_moab` | `c3_t128_fork25` | `365-0-35` | **91.25%** | [88.2, 94.0] | 92.0% / 90.5% | `+1.5pp` (`+0.53`) | 12.96 |
| `r16_s2_moab` | `c3_post_e2_cross_t128` | `389-0-11` | **97.25%** | [95.5, 98.8] | 97.0% / 97.5% | `-0.5pp` (`-0.31`) | 14.77 |
| `r16_s2_moab` | `s1_stage2_unlocked` | `382-0-18` | **95.50%** | [93.5, 97.5] | 96.0% / 95.0% | `+1.0pp` (`+0.48`) | 13.79 |
| `r16_s2_moab` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 15.08 |
| **`r16_s2_moab` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **94.67%** | — | — | mean \|skew\|=`1.00pp` | — |

