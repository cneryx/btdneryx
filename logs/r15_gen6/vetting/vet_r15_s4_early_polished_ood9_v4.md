# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T04:18:11Z` | **Elapsed:** `55.4s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,v4_heldout` | `sim2real=True` | `greedy=False` | `seed=152201` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r15_s4_early_polished`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=150, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r15_gen6\r15_s4_early\latest.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r15_s4_early_polished` | `708-0-192` \| **78.67%** [75.9, 81.2] / [76.0, 81.3] | **88.38%** [86.0, 90.4] | **91.29%** [89.0, 93.2] | `90/46` (68.0%) | `0/2` (1.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r15_s4_early_polished` |
| :--- | :---: |
| `indoor_pools` | `100 / 98` (99-0-1) |
| `off_piste` | `100 / 100` (100-0-0) |
| `zen_garden` | `96 / 100` (98-0-2) |
| `mountain_pass` | `96 / 100` (98-0-2) |
| `hydro_dam` | `92 / 58` (75-0-25) |
| `shipwreck` | `100 / 100` (100-0-0) |
| `yin_yang` | `62 / 76` (69-0-31) |
| `battle_river` | `90 / 46` (68-0-32) |
| `bloon_circles` | `0 / 2` (1-0-99) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r15_s4_early_polished` | **78.67%** (`708-0-192`) [75.9, 81.2] | **88.38%** (`707-0-93`) [86.0, 90.4] | **91.29%** (`639-0-61`) [89.0, 93.2] | **68.00%** (`68-0-32`) [58.3, 76.3] | **1.00%** (`1-0-99`) [0.2, 5.5] | — | — | — |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r15_s4_early_polished` | `c3_t128_fork25` | `381-0-19` | **95.25%** | [93.2, 97.2] | 95.5% / 95.0% | `+0.5pp` (`+0.23`) | 11.02 |
| `r15_s4_early_polished` | `c3_post_e2_cross_t128` | `397-0-3` | **99.25%** | [98.2, 100.0] | 99.5% / 99.0% | `+0.5pp` (`+0.58`) | 11.36 |
| `r15_s4_early_polished` | `s1_stage2_unlocked` | `318-1-81` | **79.62%** | [75.9, 83.2] | 81.8% / 77.5% | `+4.2pp` (`+1.05`) | 11.11 |
| `r15_s4_early_polished` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.52 |
| **`r15_s4_early_polished` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **91.37%** | — | — | mean \|skew\|=`1.75pp` | — |

