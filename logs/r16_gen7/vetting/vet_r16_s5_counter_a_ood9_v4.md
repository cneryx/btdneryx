# Unified Multi-Map V5 Acceptance Report

- **Timestamp (UTC):** `2026-12-27T10:38:15Z` | **Elapsed:** `58.7s` | **Device:** `cuda` (`torch.bfloat16`)
- **Sim Provenance:** `offside_sim_hash=1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity` | `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `V5_OBS_DIM=1102`
- **Eval Config:** `suites=ood9,v4_heldout` | `sim2real=True` | `greedy=False` | `seed=162401` | `boot_resamples=5000`

## Evaluated Policies & Ensembles

| Subject | Kind | Arch / obs_dim (`ep_locked`) | Details |
| :--- | :--- | :---: | :--- |
| **`r16_s5_counter_a`** | Single Checkpoint | `oracle_ptr` / `1102` (`False`) | upd=700, `dis_res=True`, path=`C:\Users\Chris\.t3\projects\btdneryx\checkpoints_r16_gen7\r16_s5_counter_a\latest.pt` |

## 1. Strictly Held-Out Part A4 OOD9 (`Grandmaster` + `ProFarm`, `seat=P0`)

| Subject | OOD9 `W-D-L` \| WR% [Wilson 95% CI] / [Boot 95% CI] | OOD8 WR% [Wilson CI] | OOD7 WR% [Wilson CI] | `battle_river` (GM/PF) | `bloon_circles` (GM/PF) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `r16_s5_counter_a` | `619-2-279` \| **68.89%** [65.8, 71.8] / [65.9, 71.9] | **77.50%** [74.5, 80.3] | **79.07%** [75.9, 81.9] | `83/50` (66.5%) | `0/0` (0.0%) |

### Full Per-Map OOD9 Breakdown (`GM% / PF%` | Combined `W-D-L`)

| Held-Out Map | `r16_s5_counter_a` |
| :--- | :---: |
| `indoor_pools` | `78 / 92` (85-0-15) |
| `off_piste` | `100 / 98` (99-0-1) |
| `zen_garden` | `94 / 100` (97-0-3) |
| `mountain_pass` | `80 / 85` (82-1-17) |
| `hydro_dam` | `20 / 38` (29-0-71) |
| `shipwreck` | `100 / 100` (100-0-0) |
| `yin_yang` | `46 / 76` (61-0-39) |
| `battle_river` | `83 / 50` (66-1-33) |
| `bloon_circles` | `0 / 0` (0-0-100) |

## 1c. Consolidated Held-Out OOD Splits (`OOD9` / `OOD8` / `OOD7` / `battle_river` / `bloon_circles` / `battle_park` / `OOD_EXT15` / `OOD25`)

| Subject | `OOD9` | `OOD8` | `OOD7` | `battle_river` | `bloon_circles` | `battle_park` | `OOD_EXT15` | `OOD25` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `r16_s5_counter_a` | **68.89%** (`619-2-279`) [65.8, 71.8] | **77.50%** (`619-2-179`) [74.5, 80.3] | **79.07%** (`553-1-146`) [75.9, 81.9] | **66.50%** (`66-1-33`) [56.8, 75.0] | **0.00%** (`0-0-100`) [0.0, 3.7] | — | — | — |

## 4. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (True Paired-Seed Mirrored)

| Subject | Opponent | `W-D-L` | `(W+0.5D)/N` | Paired 95% Boot CI | P0 / P1 WR% | `seat_skew_pp` (`z`) | AvgR |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| `r16_s5_counter_a` | `c3_t128_fork25` | `361-0-39` | **90.25%** | [87.2, 93.0] | 89.5% / 91.0% | `-1.5pp` (`-0.51`) | 11.04 |
| `r16_s5_counter_a` | `c3_post_e2_cross_t128` | `398-0-2` | **99.50%** | [98.8, 100.0] | 99.5% / 99.5% | `+0.0pp` (`+0.00`) | 11.20 |
| `r16_s5_counter_a` | `s1_stage2_unlocked` | `311-1-88` | **77.88%** | [73.8, 82.0] | 79.8% / 76.0% | `+3.8pp` (`+0.90`) | 11.12 |
| `r16_s5_counter_a` | `baked_W` _(canary)_ | `400-0-0` | **100.00%** | [100.0, 100.0] | 100.0% / 100.0% | `+0.0pp` (`+0.00`) | 12.56 |
| **`r16_s5_counter_a` (3-HO V4 Mean)** | _3 held-out V4s_ | — | **89.21%** | — | — | mean \|skew\|=`1.75pp` | — |

