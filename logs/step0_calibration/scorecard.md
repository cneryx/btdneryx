# Step 0: Mandatory Pre-Training Calibration Scorecard

## Provenance
- **Timestamp (UTC):** `2026-12-24T04:43:32Z`
- **Git Rev:** `dcb6a7f`
- **SIM_PHYSICS_VERSION:** `btdb-sim-v2026.3-gate0-frozen`
- **sim_hash:** `c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228`
- **Map:** `data/maps/offside.toml` (R1 Offside, `frame_skip=6`, `max_ticks=20000`, `sim2real=True`)
- **Validation Sweep Seeds:** `94001..94100` (100 seeds × 2 seats = 200 mirrored games/cell)
- **Validation Opponent Reference Decoders:** `{'v4_macro_v1': 't1.0/stoch', 'exp_macro': 't1.0/stoch', 'exp_g3': 't1.0/stoch', 'v4_psro_g3': 't1.0/stoch', 'W': 't0.5/greedy'}`
- **Locked Confirmation / Baked Verification / Exploiter Eval Seeds:** `95001..95200` (200 seeds × 2 seats = 400 mirrored games/pair)
- **RNG:** Stateless vectorized counter-based Gumbel-max keyed by `(seed, decision_step, action_head, class_idx)` with seat-symmetric P0/P1 head IDs.

### Checkpoint SHA-256 Digests
| Label | Path | SHA-256 |
| :--- | :--- | :--- |
| `v4_macro_v1` | `checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt` | `b849baa4488034bb9a7dfe866d0f9e6e7ab09f66fae25cd000f20808368228ad` |
| `exp_macro` | `checkpoints_macro_v1/exploiter_vs_macro_v1/spatial_latest.pt` | `92d6d12b7da8f217f0eb25ffb8c730dc9c87d548df2931902debdeeff2d36225` |
| `exp_g3` | `checkpoints_psro/exp_g3/spatial_latest.pt` | `171622735fcb2c5bf3048e269ccc99523b55679bf4d17e4635386548048a700f` |
| `v4_psro_g3` | `checkpoints_psro/v4_psro_g3/spatial_latest.pt` | `b6d1fe15b3e72e1007ddc7c798337c4f20d04ad2c529a17a34bb89f2c84ef68b` |
| `W` | `checkpoints_imitation_ab/v4_bc_weighted.pt` | `176f80a9f29b0e2a8cefd6618f8b3647cddf92b701fb0b01b60d0383821a996e` |
| `W_baked` | `checkpoints_step0/v4_bc_weighted_baked.pt` | `70e607bc92f9224dd00c1c31321793d1452b0ba18e9fbadb5f6ee0e5e55ffc2f` |
| `exp_w_from_bakedw` | `checkpoints_step0/exp_w_from_bakedw/spatial_latest.pt` | `36b17532a7a6fe7a0b5d9337bf5a0511d9ef9218b7630a70065617263f61ef0b` |
| `exp_w_from_expmacro` | `checkpoints_step0/exp_w_from_expmacro/spatial_latest.pt` | `21c7ee7efa5e5a72417bb01955b1800252b610b5f0ada6cbf95d932ed684db44` |

## Step 0 Gate Verdicts

1. **PFSP Sparring Gate for Baked `W`:** **FAIL**
   - Reproduces `t0.5/greedy` within `<= 4 pp` (opp @ `1.0/stoch`): `True` (max `|diff| = 1.25 pp`)
   - Reproduces `t0.5/greedy` within `<= 4 pp` (opp @ `T*`): `True` (max `|diff| = 2.50 pp`)
   - Symmetric vs `v4_macro_v1` `>= 40%`: `True` (`60.38%`)
   - Fresh exploiters `<= 90%`: `False` (max `100.00%`)
2. **Step 2a Warm-Start Gate for Baked `W`:** **FAIL**
   - Mean vs `{v4_macro_v1, exp_macro, exp_g3}` at their own `T*`: `48.50%` (threshold: `>= 45%` pass, `35–45%` cautious)
   - Fresh exploiters `< 80%`: `False` (max `100.00%`)
   - Wins shift to `R18+`: `False` (med win round: `from_bakedw=R11.0` [0.3% R18+], `from_expmacro=R13.0` [0.0% R18+])
3. **Step 3 V5 Trigger Check (`>= 15 pp` PPO gain from `T < 1 + greedy spatial`):** **TRIGGERED**
   - Any PPO baseline mean gain `>= 15 pp`: `False`
   - Any PPO baseline single-matchup gain `>= 15 pp`: `True`

## Step 0.1A — Validation Sweep Selection (`94001..94100`, 200 games/cell)

| Checkpoint | Selected `(T*, spatial*)` | Val Worst-Opp Score | Worst Opponent | Val Mean Score (95% CI) |
| :--- | :---: | ---: | :--- | :---: |
| `v4_macro_v1` | `t0.4/stoch` | **4.00%** | `exp_macro` | 24.25% [21.75, 26.81] |
| `exp_macro` | `t0.5/stoch` | **27.50%** | `exp_g3` | 56.44% [53.50, 59.50] |
| `exp_g3` | `t0.75/stoch` | **16.50%** | `v4_macro_v1` | 61.38% [58.88, 63.75] |
| `v4_psro_g3` | `t1.0/stoch` | **0.50%** | `exp_g3` | 53.19% [51.25, 55.12] |
| `W` | `t0.6/stoch` | **5.50%** | `v4_psro_g3` | 29.44% [26.50, 32.38] |

### Step 3 V5 Trigger Diagnostic (Validation Sweep: Best `T < 1 + greedy` vs `1.0/stoch`)

| PPO Baseline | Best Mean Gain (`T<1/greedy - 1.0/stoch`) | Best Single-Matchup Gain | `>= 15 pp` Trigger? |
| :--- | :---: | :---: | :---: |
| `v4_macro_v1` | `t0.75/greedy`: **-7.31 pp** [-10.56, -3.94] | `t0.0/greedy` vs `W`: **+40.00 pp** [+31.00, +48.51] | **YES** |
| `exp_macro` | `t0.25/greedy`: **+12.75 pp** [+9.00, +16.38] | `t0.0/greedy` vs `W`: **+45.00 pp** [+37.50, +53.00] | **YES** |
| `exp_g3` | `t0.75/greedy`: **+5.56 pp** [+2.62, +8.50] | `t0.75/greedy` vs `W`: **+33.50 pp** [+24.50, +41.51] | **YES** |
| `v4_psro_g3` | `t0.75/greedy`: **-12.56 pp** [-15.31, -9.87] | `t0.4/greedy` vs `exp_g3`: **+0.00 pp** [-1.50, +1.50] | **NO** |

## Step 0.1B — Locked Round-Robin Confirmation (`95001..95200`, 400 games/pair)

### Regime 1: `1.0/stoch` vs `1.0/stoch`

| Row \ Col | `v4_macro_v1` | `exp_macro` | `exp_g3` | `v4_psro_g3` | `W` | Row Mean (95% CI) | Worst Opp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v4_macro_v1` (`t1.0/stoch`) | — | **1.2%** (5-0-395) | **86.5%** (346-0-54) | **51.6%** (86-241-73) | **88.6%** (354-1-45) | **57.00%** [55.5, 58.4] | 1.25% (`exp_macro`) |
| `exp_macro` (`t1.0/stoch`) | **98.8%** (395-0-5) | — | **20.8%** (83-0-317) | **44.0%** (176-0-224) | **96.0%** (384-0-16) | **64.88%** [63.2, 66.4] | 20.75% (`exp_g3`) |
| `exp_g3` (`t1.0/stoch`) | **13.5%** (54-0-346) | **79.2%** (317-0-83) | — | **100.0%** (400-0-0) | **96.2%** (385-0-15) | **72.25%** [70.9, 73.6] | 13.50% (`v4_macro_v1`) |
| `v4_psro_g3` (`t1.0/stoch`) | **48.4%** (73-241-86) | **56.0%** (224-0-176) | **0.0%** (0-0-400) | — | **98.8%** (395-0-5) | **50.78%** [49.2, 52.4] | 0.00% (`exp_g3`) |
| `W` (`t1.0/stoch`) | **11.4%** (45-1-354) | **4.0%** (16-0-384) | **3.8%** (15-0-385) | **1.2%** (5-0-395) | — | **5.09%** [4.0, 6.3] | 1.25% (`v4_psro_g3`) |

<details><summary>Detailed Pairwise Stats (W-D-L, Decisive WR, Score 95% CI)</summary>

| Matchup | W-D-L | Decisive WR | `(W+0.5D)/N` (95% CI) | P0 / P1 % | AvgR |
| :--- | :---: | ---: | :---: | :---: | ---: |
| `v4_macro_v1` vs `exp_macro` | 5-0-395 | 1.25% | **1.25%** [0.25, 2.75] | 1.0 / 1.5 | 17.3 |
| `v4_macro_v1` vs `exp_g3` | 346-0-54 | 86.50% | **86.50%** [83.00, 89.76] | 87.5 / 85.5 | 13.7 |
| `v4_macro_v1` vs `v4_psro_g3` | 86-241-73 | 54.09% | **51.62%** [48.50, 54.87] | 49.2 / 54.0 | 17.5 |
| `v4_macro_v1` vs `W` | 354-1-45 | 88.72% | **88.62%** [85.50, 91.62] | 87.2 / 90.0 | 17.4 |
| `exp_macro` vs `exp_g3` | 83-0-317 | 20.75% | **20.75%** [16.75, 24.75] | 19.0 / 22.5 | 11.0 |
| `exp_macro` vs `v4_psro_g3` | 176-0-224 | 44.00% | **44.00%** [39.00, 49.00] | 41.0 / 47.0 | 15.2 |
| `exp_macro` vs `W` | 384-0-16 | 96.00% | **96.00%** [93.75, 97.75] | 97.5 / 94.5 | 16.9 |
| `exp_g3` vs `v4_psro_g3` | 400-0-0 | 100.00% | **100.00%** [100.00, 100.00] | 100.0 / 100.0 | 11.1 |
| `exp_g3` vs `W` | 385-0-15 | 96.25% | **96.25%** [94.25, 98.00] | 96.5 / 96.0 | 15.7 |
| `v4_psro_g3` vs `W` | 395-0-5 | 98.75% | **98.75%** [97.50, 99.75] | 98.5 / 99.0 | 12.0 |

</details>

### Regime 2: `0.5/greedy` vs `0.5/greedy`

| Row \ Col | `v4_macro_v1` | `exp_macro` | `exp_g3` | `v4_psro_g3` | `W` | Row Mean (95% CI) | Worst Opp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v4_macro_v1` (`t0.5/greedy`) | — | **0.8%** (3-0-397) | **69.0%** (276-0-124) | **47.2%** (20-338-42) | **18.0%** (72-0-328) | **33.75%** [32.0, 35.4] | 0.75% (`exp_macro`) |
| `exp_macro` (`t0.5/greedy`) | **99.2%** (397-0-3) | — | **54.5%** (218-0-182) | **43.9%** (175-1-224) | **90.5%** (362-0-38) | **72.03%** [70.1, 73.9] | 43.88% (`v4_psro_g3`) |
| `exp_g3` (`t0.5/greedy`) | **31.0%** (124-0-276) | **45.5%** (182-0-218) | — | **100.0%** (400-0-0) | **71.0%** (284-0-116) | **61.88%** [59.9, 63.9] | 31.00% (`v4_macro_v1`) |
| `v4_psro_g3` (`t0.5/greedy`) | **52.8%** (42-338-20) | **56.1%** (224-1-175) | **0.0%** (0-0-400) | — | **90.2%** (361-0-39) | **49.78%** [48.3, 51.2] | 0.00% (`exp_g3`) |
| `W` (`t0.5/greedy`) | **82.0%** (328-0-72) | **9.5%** (38-0-362) | **29.0%** (116-0-284) | **9.8%** (39-0-361) | — | **32.56%** [30.8, 34.4] | 9.50% (`exp_macro`) |

<details><summary>Detailed Pairwise Stats (W-D-L, Decisive WR, Score 95% CI)</summary>

| Matchup | W-D-L | Decisive WR | `(W+0.5D)/N` (95% CI) | P0 / P1 % | AvgR |
| :--- | :---: | ---: | :---: | :---: | ---: |
| `v4_macro_v1` vs `exp_macro` | 3-0-397 | 0.75% | **0.75%** [0.00, 1.75] | 1.0 / 0.5 | 15.9 |
| `v4_macro_v1` vs `exp_g3` | 276-0-124 | 69.00% | **69.00%** [64.50, 73.50] | 67.5 / 70.5 | 14.2 |
| `v4_macro_v1` vs `v4_psro_g3` | 20-338-42 | 32.26% | **47.25%** [45.38, 49.12] | 46.5 / 48.0 | 17.5 |
| `v4_macro_v1` vs `W` | 72-0-328 | 18.00% | **18.00%** [14.50, 21.75] | 15.5 / 20.5 | 19.8 |
| `exp_macro` vs `exp_g3` | 218-0-182 | 54.50% | **54.50%** [49.75, 59.25] | 60.0 / 49.0 | 12.7 |
| `exp_macro` vs `v4_psro_g3` | 175-1-224 | 43.86% | **43.88%** [39.00, 48.75] | 41.0 / 46.8 | 16.9 |
| `exp_macro` vs `W` | 362-0-38 | 90.50% | **90.50%** [87.75, 93.25] | 88.5 / 92.5 | 14.9 |
| `exp_g3` vs `v4_psro_g3` | 400-0-0 | 100.00% | **100.00%** [100.00, 100.00] | 100.0 / 100.0 | 11.0 |
| `exp_g3` vs `W` | 284-0-116 | 71.00% | **71.00%** [66.50, 75.50] | 72.5 / 69.5 | 14.6 |
| `v4_psro_g3` vs `W` | 361-0-39 | 90.25% | **90.25%** [87.00, 93.25] | 89.5 / 91.0 | 12.7 |

</details>

### Regime 3: `T*/spatial*` vs `T*/spatial*`

| Row \ Col | `v4_macro_v1` | `exp_macro` | `exp_g3` | `v4_psro_g3` | `W` | Row Mean (95% CI) | Worst Opp |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v4_macro_v1` (`t0.4/stoch`) | — | **0.2%** (1-0-399) | **37.8%** (151-0-249) | **36.5%** (22-248-130) | **29.0%** (116-0-284) | **25.87%** [24.2, 27.6] | 0.25% (`exp_macro`) |
| `exp_macro` (`t0.5/stoch`) | **99.8%** (399-0-1) | — | **25.5%** (102-0-298) | **27.0%** (108-0-292) | **73.0%** (292-0-108) | **56.31%** [54.4, 58.2] | 25.50% (`exp_g3`) |
| `exp_g3` (`t0.75/stoch`) | **62.2%** (249-0-151) | **74.5%** (298-0-102) | — | **99.8%** (399-0-1) | **66.8%** (267-0-133) | **75.81%** [73.8, 77.6] | 62.25% (`v4_macro_v1`) |
| `v4_psro_g3` (`t1.0/stoch`) | **63.5%** (130-248-22) | **73.0%** (292-0-108) | **0.2%** (1-0-399) | — | **95.5%** (382-0-18) | **58.06%** [56.7, 59.5] | 0.25% (`exp_g3`) |
| `W` (`t0.6/stoch`) | **71.0%** (284-0-116) | **27.0%** (108-0-292) | **33.2%** (133-0-267) | **4.5%** (18-0-382) | — | **33.94%** [31.9, 35.9] | 4.50% (`v4_psro_g3`) |

<details><summary>Detailed Pairwise Stats (W-D-L, Decisive WR, Score 95% CI)</summary>

| Matchup | W-D-L | Decisive WR | `(W+0.5D)/N` (95% CI) | P0 / P1 % | AvgR |
| :--- | :---: | ---: | :---: | :---: | ---: |
| `v4_macro_v1` vs `exp_macro` | 1-0-399 | 0.25% | **0.25%** [0.00, 0.75] | 0.0 / 0.5 | 15.4 |
| `v4_macro_v1` vs `exp_g3` | 151-0-249 | 37.75% | **37.75%** [32.75, 42.50] | 37.0 / 38.5 | 15.6 |
| `v4_macro_v1` vs `v4_psro_g3` | 22-248-130 | 14.47% | **36.50%** [33.75, 39.12] | 33.8 / 39.2 | 16.4 |
| `v4_macro_v1` vs `W` | 116-0-284 | 29.00% | **29.00%** [24.75, 33.25] | 25.5 / 32.5 | 19.8 |
| `exp_macro` vs `exp_g3` | 102-0-298 | 25.50% | **25.50%** [21.25, 29.75] | 24.0 / 27.0 | 12.3 |
| `exp_macro` vs `v4_psro_g3` | 108-0-292 | 27.00% | **27.00%** [22.25, 31.75] | 27.0 / 27.0 | 15.7 |
| `exp_macro` vs `W` | 292-0-108 | 73.00% | **73.00%** [68.50, 77.25] | 72.5 / 73.5 | 16.9 |
| `exp_g3` vs `v4_psro_g3` | 399-0-1 | 99.75% | **99.75%** [99.25, 100.00] | 99.5 / 100.0 | 11.1 |
| `exp_g3` vs `W` | 267-0-133 | 66.75% | **66.75%** [62.00, 71.25] | 65.0 / 68.5 | 16.2 |
| `v4_psro_g3` vs `W` | 382-0-18 | 95.50% | **95.50%** [93.25, 97.50] | 96.0 / 95.0 | 12.2 |

</details>

### Round-Robin Regime Deltas vs Regime 1 (`1.0/stoch`, Paired-by-Seed Bootstrap 95% CI)

| Checkpoint | Regime 2 (`0.5/greedy`) − Regime 1 | Regime 3 (`T*/spatial*`) − Regime 1 |
| :--- | :---: | :---: |
| `v4_macro_v1` | -23.25 pp [-25.16, -21.28] | -31.12 pp [-33.25, -28.97] |
| `exp_macro` | +7.16 pp [+4.78, +9.53] | -8.56 pp [-11.00, -6.06] |
| `exp_g3` | -10.38 pp [-12.81, -7.88] | +3.56 pp [+1.31, +5.75] |
| `v4_psro_g3` | -1.00 pp [-3.12, +1.16] | +7.28 pp [+5.22, +9.34] |
| `W` | +27.47 pp [+25.22, +29.69] | +28.84 pp [+26.75, +30.91] |

## Step 0.2 — Baked `W` Verification (`95001..95200`, 400 games each)

### Opponents at Native `1.0/stoch`

| Opponent (Dec) | Baked `W` @ `1.0/stoch` (W-D-L / DecWR / Score CI) | Unbaked `W` @ `0.5/greedy` (W-D-L / DecWR / Score CI) | Baked − Unbaked (95% CI) | `<= 4 pp`? |
| :--- | :---: | :---: | :---: | :---: |
| `v4_macro_v1` (`t1.0/stoch`) | 241-1-158 / 60.40% / **60.38%** [55.6,65.0] | 241-1-158 / 60.40% / **60.38%** [55.6,65.0] | **+0.00 pp** [-3.38,+3.12] | **PASS** |
| `exp_macro` (`t1.0/stoch`) | 174-2-224 / 43.72% / **43.75%** [38.8,48.6] | 180-0-220 / 45.00% / **45.00%** [40.0,49.8] | **-1.25 pp** [-4.50,+1.88] | **PASS** |
| `exp_g3` (`t1.0/stoch`) | 227-0-173 / 56.75% / **56.75%** [52.0,61.5] | 226-0-174 / 56.50% / **56.50%** [52.0,61.0] | **+0.25 pp** [-2.25,+2.75] | **PASS** |
| **Mean (3 opps)** | **53.62%** [50.7,56.5] | **53.96%** [51.2,56.8] | **-0.33 pp** [-2.04,+1.38] | **PASS** (max `1.25 pp`) |

### Opponents at Their Own `T*/spatial*`

| Opponent (Dec) | Baked `W` @ `1.0/stoch` (W-D-L / DecWR / Score CI) | Unbaked `W` @ `0.5/greedy` (W-D-L / DecWR / Score CI) | Baked − Unbaked (95% CI) | `<= 4 pp`? |
| :--- | :---: | :---: | :---: | :---: |
| `v4_macro_v1` (`t0.4/stoch`) | 282-0-118 / 70.50% / **70.50%** [66.2,74.8] | 278-0-122 / 69.50% / **69.50%** [65.2,73.8] | **+1.00 pp** [-2.00,+3.75] | **PASS** |
| `exp_macro` (`t0.5/stoch`) | 105-0-295 / 26.25% / **26.25%** [21.8,30.8] | 115-0-285 / 28.75% / **28.75%** [24.2,33.5] | **-2.50 pp** [-5.25,+0.25] | **PASS** |
| `exp_g3` (`t0.75/stoch`) | 195-0-205 / 48.75% / **48.75%** [44.0,53.5] | 199-0-201 / 49.75% / **49.75%** [45.0,54.5] | **-1.00 pp** [-3.50,+1.50] | **PASS** |
| **Mean (3 opps)** | **48.50%** [46.0,51.1] | **49.33%** [46.8,52.0] | **-0.83 pp** [-2.50,+0.75] | **PASS** (max `2.50 pp`) |

## Step 0.3 — Fresh 650-Update Exploiters vs Frozen Baked `W` (`95001..95200`, 400 games each)

| Exploiter | Decoder | W-D-L | Decisive WR | `(W+0.5D)/N` (95% CI) | P0 / P1 % | Avg/Med Win Round | R18+ Wins % |
| :--- | :---: | :---: | ---: | :---: | :---: | :---: | ---: |
| `exp_w_from_bakedw` | `t1.0/stoch` | 398-0-2 | 99.50% | **99.50%** [98.75, 100.00] | 100.0 / 99.0 | R11.20 / R11.0 | 0.3% |
| `exp_w_from_bakedw` | `t0.5/greedy` | 385-0-15 | 96.25% | **96.25%** [94.25, 98.00] | 96.0 / 96.5 | R10.99 / R10.0 | 0.0% |
| `exp_w_from_expmacro` | `t1.0/stoch` | 400-0-0 | 100.00% | **100.00%** [100.00, 100.00] | 100.0 / 100.0 | R12.51 / R13.0 | 0.0% |
| `exp_w_from_expmacro` | `t0.5/greedy` | 400-0-0 | 100.00% | **100.00%** [100.00, 100.00] | 100.0 / 100.0 | R12.49 / R13.0 | 0.0% |

### Exploiter Win-Round Histograms & Top Sends (at Native `1.0/stoch`)
- **`exp_w_from_bakedw`:**
  - Win round histogram: `{'8': 1, '9': 85, '10': 87, '11': 64, '12': 17, '13': 125, '14': 10, '15': 5, '16': 2, '17': 1, '18': 1}`
  - Top sends per win: `[('SendSpacedWhites', 15.48), ('SendSpacedPinks', 12.12), ('SendSpacedLeads', 3.34), ('SendGroupedBlacks', 2.76), ('SendCamoRegrowRainbows', 0.83), ('SendSpacedBlacks', 0.74), ('SendGroupedPinks', 0.39), ('SendSpacedBlues', 0.38), ('SendGroupedBlues', 0.29), ('SendGroupedYellows', 0.25)]`
- **`exp_w_from_expmacro`:**
  - Win round histogram: `{'8': 6, '9': 41, '10': 6, '11': 32, '12': 11, '13': 215, '14': 89}`
  - Top sends per win: `[('SendSpacedPinks', 24.95), ('SendSpacedWhites', 17.61), ('SendGroupedWhites', 14.98), ('SendSpacedBlacks', 12.1), ('SendGroupedZebras', 7.81), ('SendSpacedLeads', 3.85), ('SendGroupedBlacks', 3.83), ('SendRegrowRainbows', 0.41), ('SendGroupedPinks', 0.09), ('SendSpacedBlues', 0.07)]`
