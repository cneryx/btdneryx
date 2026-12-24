# Offside DFA: V4 Weighted vs. Unweighted Single-Strategy Imitation A/B Scorecard

## Provenance
- **Timestamp (UTC):** `2026-12-24T03:13:07Z`
- **Git Rev:** `77e8481`
- **SIM_PHYSICS_VERSION:** `btdb-sim-v2026.3-gate0-frozen`
- **sim_hash:** `c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228`
- **Map:** `data/maps/offside.toml` (R1 start, no archive starts, `frame_skip=6`, `max_ticks=20000`, `sim2real=True`)
- **Fresh Matched Seeds:** `91001..91200` (200 seeds x 2 seats = 400 games per cell)
- **Held-out Opponent:** `exp_g3` (excluded from all training opponent pools)

### Checkpoint SHA-256 Digests
| Label | Path | SHA-256 |
| :--- | :--- | :--- |
| `W_weighted` | `checkpoints_imitation_ab/v4_bc_weighted.pt` | `176f80a9f29b0e2a8cefd6618f8b3647cddf92b701fb0b01b60d0383821a996e` |
| `U_unweighted` | `checkpoints_imitation_ab/v4_bc_unweighted.pt` | `8209c98eefe9215764e7dc5e81c8aa566e7e72b14b74ff7be1f3b81a4be7a1c1` |
| `C_v4_skill_bc` | `checkpoints_step2_skills/v4_skill_bc.pt` | `5a23afe7bf7f10dd5846c78c3b6a7aad911c7f2ae525338af8da293a00537cbc` |
| `v4_macro_v1` | `checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt` | `b849baa4488034bb9a7dfe866d0f9e6e7ab09f66fae25cd000f20808368228ad` |
| `exploiter_vs_macro_v1` | `checkpoints_macro_v1/exploiter_vs_macro_v1/spatial_latest.pt` | `92d6d12b7da8f217f0eb25ffb8c730dc9c87d548df2931902debdeeff2d36225` |
| `exp_g3` | `checkpoints_psro/exp_g3/spatial_latest.pt` | `171622735fcb2c5bf3048e269ccc99523b55679bf4d17e4635386548048a700f` |

## Main Scorecard (N = 400 per cell: 200 seeds x 2 seats, `greedy=False`, Zero Teacher Intervention)

| Opponent | Arm | W / D / L | Score % | P0 % | P1 % | AvgR (MedR) | First Leak R | UpgFarmP1 | Max 2-0+ | Max 3-0+ | SMFC / GZ | TB / BB | Wait % / Act % |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `v4_macro_v1` | `B_projected_v4` | 290/2/108 | **72.75%** | 76.0% | 69.5% | R19.5 (R20) | R4.5 (100%) | 6.03 | 2.72 | 0.01 | 3.63 / 0.00 | 3.00 / 0.41 | 92.82% / 7.18% |
| `v4_macro_v1` | `W_weighted` | 32/1/367 | **8.12%** | 8.8% | 7.5% | R17.4 (R18) | R4.5 (100%) | 6.88 | 2.34 | 0.09 | 1.36 / 0.00 | 2.95 / 0.18 | 91.13% / 8.87% |
| `v4_macro_v1` | `U_unweighted` | 19/0/381 | **4.75%** | 2.0% | 7.5% | R16.9 (R18) | R4.4 (100%) | 6.66 | 2.12 | 0.12 | 0.92 / 0.00 | 2.86 / 0.07 | 92.40% / 7.60% |
| `v4_macro_v1` | `C_v4_skill_bc` | 10/0/390 | **2.50%** | 2.5% | 2.5% | R17.2 (R18) | R4.5 (100%) | 6.55 | 2.14 | 0.06 | 0.85 / 0.00 | 2.94 / 0.05 | 91.80% / 8.20% |
| `exploiter_vs_macro_v1` | `B_projected_v4` | 226/1/173 | **56.62%** | 58.0% | 55.2% | R19.0 (R20) | R5.3 (100%) | 5.36 | 2.05 | 0.01 | 3.08 / 0.00 | 3.00 / 0.18 | 92.88% / 7.12% |
| `exploiter_vs_macro_v1` | `W_weighted` | 15/0/385 | **3.75%** | 4.5% | 3.0% | R16.8 (R18) | R5.3 (100%) | 6.52 | 1.89 | 0.06 | 0.62 / 0.00 | 2.98 / 0.10 | 91.57% / 8.43% |
| `exploiter_vs_macro_v1` | `U_unweighted` | 9/0/391 | **2.25%** | 4.0% | 0.5% | R16.4 (R18) | R5.3 (100%) | 6.56 | 1.80 | 0.17 | 0.37 / 0.00 | 2.92 / 0.02 | 92.70% / 7.30% |
| `exploiter_vs_macro_v1` | `C_v4_skill_bc` | 17/0/383 | **4.25%** | 3.0% | 5.5% | R16.6 (R18) | R5.4 (100%) | 5.77 | 1.64 | 0.05 | 0.40 / 0.00 | 2.94 / 0.02 | 91.97% / 8.03% |
| `exp_g3` | `B_projected_v4` | 322/0/78 | **80.50%** | 80.5% | 80.5% | R19.0 (R19) | R5.3 (100%) | 7.00 | 2.81 | 0.03 | 1.88 / 0.00 | 2.98 / 0.15 | 93.93% / 6.07% |
| `exp_g3` | `W_weighted` | 19/0/381 | **4.75%** | 3.5% | 6.0% | R15.5 (R17) | R5.4 (100%) | 5.74 | 1.45 | 0.06 | 0.13 / 0.00 | 2.93 / 0.07 | 91.36% / 8.64% |
| `exp_g3` | `U_unweighted` | 32/0/368 | **8.00%** | 9.0% | 7.0% | R15.1 (R16) | R4.8 (100%) | 6.17 | 1.93 | 0.25 | 0.38 / 0.00 | 2.87 / 0.03 | 92.83% / 7.17% |
| `exp_g3` | `C_v4_skill_bc` | 21/0/379 | **5.25%** | 5.5% | 5.0% | R15.3 (R16) | R5.3 (100%) | 4.75 | 1.50 | 0.04 | 0.07 / 0.00 | 2.96 / 0.02 | 91.72% / 8.28% |

## Action Breakdown (Per Game Averages, `greedy=False`)

| Opponent | Arm | Avg Steps | Wait % | Act % | Places | Upgrades | Sells | Sends |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v4_macro_v1` | `B_projected_v4` | 1215.5 | 92.82% | 7.18% | 16.49 | 54.13 | 6.29 | 0.32 |
| `v4_macro_v1` | `W_weighted` | 1059.6 | 91.13% | 8.87% | 19.89 | 55.10 | 11.31 | 0.15 |
| `v4_macro_v1` | `U_unweighted` | 1021.1 | 92.40% | 7.60% | 16.30 | 46.84 | 7.53 | 0.07 |
| `v4_macro_v1` | `C_v4_skill_bc` | 1039.4 | 91.80% | 8.20% | 18.11 | 51.16 | 9.01 | 0.12 |
| `exploiter_vs_macro_v1` | `B_projected_v4` | 1184.5 | 92.88% | 7.12% | 16.25 | 51.49 | 7.23 | 0.11 |
| `exploiter_vs_macro_v1` | `W_weighted` | 1019.1 | 91.57% | 8.43% | 17.79 | 51.97 | 9.29 | 0.14 |
| `exploiter_vs_macro_v1` | `U_unweighted` | 996.3 | 92.70% | 7.30% | 14.68 | 45.59 | 6.05 | 0.06 |
| `exploiter_vs_macro_v1` | `C_v4_skill_bc` | 1000.1 | 91.97% | 8.03% | 16.28 | 49.93 | 7.61 | 0.10 |
| `exp_g3` | `B_projected_v4` | 1219.9 | 93.93% | 6.07% | 14.79 | 46.91 | 4.13 | 0.14 |
| `exp_g3` | `W_weighted` | 965.5 | 91.36% | 8.64% | 16.84 | 51.97 | 8.21 | 0.21 |
| `exp_g3` | `U_unweighted` | 946.3 | 92.83% | 7.17% | 13.55 | 42.86 | 5.09 | 0.06 |
| `exp_g3` | `C_v4_skill_bc` | 950.5 | 91.72% | 8.28% | 15.99 | 49.44 | 7.11 | 0.09 |

## Paired Bootstrap Differences (5,000 Resamples by Seed, Both Seats Paired)

| Opponent | Comparison | Mean Diff (pp) | 95% CI (pp) | Excludes 0? |
| :--- | :--- | ---: | :---: | :---: |
| `v4_macro_v1` | `U_minus_W` | **-3.38** | [-6.38, -0.38] | YES |
| `v4_macro_v1` | `B_minus_U` | **+68.00** | [+63.25, +72.88] | YES |
| `v4_macro_v1` | `B_minus_W` | **+64.62** | [+59.12, +70.00] | YES |
| `v4_macro_v1` | `U_minus_C` | **+2.25** | [-0.50, +4.76] | NO |
| `exploiter_vs_macro_v1` | `U_minus_W` | **-1.50** | [-4.00, +1.00] | NO |
| `exploiter_vs_macro_v1` | `B_minus_U` | **+54.38** | [+49.25, +59.50] | YES |
| `exploiter_vs_macro_v1` | `B_minus_W` | **+52.88** | [+47.50, +57.88] | YES |
| `exploiter_vs_macro_v1` | `U_minus_C` | **-2.00** | [-4.50, +0.50] | NO |
| `exp_g3` | `U_minus_W` | **+3.25** | [-0.25, +6.75] | NO |
| `exp_g3` | `B_minus_U` | **+72.50** | [+68.00, +76.75] | YES |
| `exp_g3` | `B_minus_W` | **+75.75** | [+71.50, +80.00] | YES |
| `exp_g3` | `U_minus_C` | **+2.75** | [-0.50, +6.00] | NO |

## Secondary Diagnostic: Stochastic (`greedy=False`) vs Greedy (`greedy=True`) on `v4_macro_v1` (Seeds `91001..91200` x 2)

| Arm | Mode | W / D / L | Score % | P0 % | P1 % | AvgR (MedR) | UpgFarmP1 | Max 2-0+ | Max 3-0+ | SMFC / GZ | TB / BB | Wait % / Act % |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `W_weighted` | `greedy=False` | 32/1/367 | **8.12%** | 8.8% | 7.5% | R17.4 (R18) | 6.88 | 2.34 | 0.09 | 1.36 / 0.00 | 2.95 / 0.18 | 91.13% / 8.87% |
| `W_weighted` | `greedy=True` | 137/3/260 | **34.62%** | 37.5% | 31.8% | R19.5 (R20) | 6.33 | 2.77 | 0.33 | 3.27 / 0.00 | 2.99 / 0.00 | 93.18% / 6.82% |
| `U_unweighted` | `greedy=False` | 19/0/381 | **4.75%** | 2.0% | 7.5% | R16.9 (R18) | 6.66 | 2.12 | 0.12 | 0.92 / 0.00 | 2.86 / 0.07 | 92.40% / 7.60% |
| `U_unweighted` | `greedy=True` | 0/0/400 | **0.00%** | 0.0% | 0.0% | R17.4 (R18) | 5.89 | 2.21 | 1.06 | 0.59 / 0.00 | 2.99 / 0.00 | 94.91% / 5.09% |

| Comparison (`v4_macro_v1`) | Mean Diff (pp) | 95% CI (pp) | Excludes 0? |
| :--- | ---: | :---: | :---: |
| `W_greedy_minus_stoch` | **+26.50** | [+21.62, +31.50] | YES |
| `U_greedy_minus_stoch` | **-4.75** | [-7.00, -2.75] | YES |
| `U_greedy_minus_W_greedy` | **-34.62** | [-39.12, -30.12] | YES |

## Gap Recovery Verdict (Primary: `v4_macro_v1`)
- **Fresh-seed Arm B (`B_projected_v4`):** `72.75%`
- **Fresh-seed Arm C (`C_v4_skill_bc`):** `2.50%` (fresh-seed `B - C` gap = `+70.25 pp`; prior seeds `90001..90200` gap was `+67.75 pp`)
- **Arm W (`W_weighted`, single-strategy weighted):** `8.12%` (recovers `8.0%` of fresh `B - C` gap)
- **Arm U (`U_unweighted`, single-strategy unweighted):** `4.75%` (recovers `3.2%` of fresh `B - C` gap)
- **Unweighted vs Weighted lift (`U - W`):** `-3.38 pp` (95% CI `[-6.38, -0.38]`)
- **Remaining gap (`B - best_student`):** `+64.63 pp` (best student = `W_weighted`)
