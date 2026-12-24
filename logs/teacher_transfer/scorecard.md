# Offside DFA: Teacher Transfer Experiment Scorecard

## Provenance
- **Timestamp (UTC):** `2026-12-24T02:19:37Z`
- **Git Rev:** `5e11651`
- **SIM_PHYSICS_VERSION:** `btdb-sim-v2026.3-gate0-frozen`
- **sim_hash:** `c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228`
- **Map:** `data/maps/offside.toml` (R1 start, no archive starts, `frame_skip=6`, `max_ticks=20000`, `sim2real=True`, `greedy=False`)
- **Matched Seeds:** `90001..90200` (200 seeds x 2 seats = 400 games per cell; 3,600 total games)
- **P1 Asymmetric-Board Legality Check:** `PASSED` (buggy P0 lookup illegal on P1: `True`, fixed P1 lookup legal on P1: `True`, P1 V4 exec towers after: `[1, 2]`)

### Checkpoint SHA-256 Digests
| Label | Path | SHA-256 |
| :--- | :--- | :--- |
| `v4_skill_bc` | `checkpoints_step2_skills/v4_skill_bc.pt` | `5a23afe7bf7f10dd5846c78c3b6a7aad911c7f2ae525338af8da293a00537cbc` |
| `v4_macro_v1` | `checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt` | `b849baa4488034bb9a7dfe866d0f9e6e7ab09f66fae25cd000f20808368228ad` |
| `exploiter_vs_macro_v1` | `checkpoints_macro_v1/exploiter_vs_macro_v1/spatial_latest.pt` | `92d6d12b7da8f217f0eb25ffb8c730dc9c87d548df2931902debdeeff2d36225` |
| `exp_g3` | `checkpoints_psro/exp_g3/spatial_latest.pt` | `171622735fcb2c5bf3048e269ccc99523b55679bf4d17e4635386548048a700f` |

## Main Scorecard (N = 400 per cell: 200 seeds x 2 seats)

| Opponent | Arm | W / D / L | Score % | P0 % | P1 % | AvgR (MedR) | First Leak R (Rate) | TB / BB | Places | Tgt (Req->Exec) | B Mismatch/g |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | :---: | ---: |
| `v4_macro_v1` | `A_native_v5` | 318/0/82 | **79.50%** | 80.0% | 79.0% | R20.0 (R20) | R4.6 (100%) | 3.00 / 0.19 | 17.7 | 28.4->28.4 | - |
| `v4_macro_v1` | `B_projected_v4` | 286/4/110 | **72.00%** | 70.5% | 73.5% | R19.6 (R20) | R4.5 (100%) | 3.00 / 0.38 | 16.6 | 0.0->0.0 | 12.37 |
| `v4_macro_v1` | `C_v4_skill_bc` | 17/0/383 | **4.25%** | 4.5% | 4.0% | R17.3 (R18) | R4.6 (100%) | 2.94 / 0.05 | 18.7 | 0.0->0.0 | - |
| `exploiter_vs_macro_v1` | `A_native_v5` | 306/1/93 | **76.62%** | 73.5% | 79.8% | R19.5 (R20) | R5.3 (100%) | 3.00 / 0.13 | 17.7 | 39.0->39.0 | - |
| `exploiter_vs_macro_v1` | `B_projected_v4` | 240/0/160 | **60.00%** | 59.0% | 61.0% | R19.1 (R20) | R5.3 (100%) | 3.00 / 0.21 | 16.3 | 0.0->0.0 | 10.99 |
| `exploiter_vs_macro_v1` | `C_v4_skill_bc` | 12/0/388 | **3.00%** | 3.5% | 2.5% | R16.7 (R18) | R5.4 (100%) | 2.94 / 0.02 | 16.5 | 0.0->0.0 | - |
| `exp_g3` | `A_native_v5` | 376/0/24 | **94.00%** | 96.0% | 92.0% | R19.2 (R19) | R5.3 (100%) | 2.98 / 0.13 | 15.1 | 34.8->34.8 | - |
| `exp_g3` | `B_projected_v4` | 295/0/105 | **73.75%** | 76.0% | 71.5% | R18.8 (R19) | R5.3 (100%) | 3.00 / 0.14 | 14.5 | 0.0->0.0 | 8.06 |
| `exp_g3` | `C_v4_skill_bc` | 9/0/391 | **2.25%** | 2.0% | 2.5% | R15.2 (R16) | R5.3 (100%) | 2.97 / 0.01 | 15.4 | 0.0->0.0 | - |

## Arm B (`B_projected_v4`) Mismatch Breakdown (Per Game)

| Opponent | Total Mismatch | Place Fallback | NonPlace Fallback | Upg Slot Mismatch | Sell Slot Mismatch | Place Failed | Place Snapped (>16px) | Support-Dart Guard |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v4_macro_v1` | **12.37** | 0.000 | 0.000 | 11.185 | 1.185 | 0.000 | 0.000 | 36.820 |
| `exploiter_vs_macro_v1` | **10.99** | 0.000 | 0.000 | 9.613 | 1.380 | 0.000 | 0.000 | 23.642 |
| `exp_g3` | **8.06** | 0.000 | 0.000 | 7.620 | 0.440 | 0.000 | 0.000 | 54.608 |

## Paired Bootstrap Differences (5,000 Resamples by Seed, Both Seats Paired)

| Opponent | Comparison | Mean Diff (pp) | 95% CI (pp) | Excludes 0? | Flag (`>= 10 pp` & sig)? |
| :--- | :--- | ---: | :---: | :---: | :---: |
| `v4_macro_v1` | `A_minus_B` | **+7.50** | [+1.62, +13.50] | YES | no |
| `v4_macro_v1` | `B_minus_C` | **+67.75** | [+62.75, +72.50] | YES | **TRIGGERED** |
| `v4_macro_v1` | `A_minus_C` | **+75.25** | [+70.74, +79.75] | YES | **TRIGGERED** |
| `exploiter_vs_macro_v1` | `A_minus_B` | **+16.62** | [+10.88, +22.75] | YES | **TRIGGERED** |
| `exploiter_vs_macro_v1` | `B_minus_C` | **+57.00** | [+52.25, +61.75] | YES | **TRIGGERED** |
| `exploiter_vs_macro_v1` | `A_minus_C` | **+73.62** | [+69.25, +78.00] | YES | **TRIGGERED** |
| `exp_g3` | `A_minus_B` | **+20.25** | [+15.25, +25.25] | YES | **TRIGGERED** |
| `exp_g3` | `B_minus_C` | **+71.50** | [+67.00, +76.00] | YES | **TRIGGERED** |
| `exp_g3` | `A_minus_C` | **+91.75** | [+89.25, +94.25] | YES | **TRIGGERED** |

## Decision Rules Evaluation
1. **Primary (`v4_macro_v1`) `A - B` gap (`>= 10 pp`, 95% CI excludes 0):** `NOT TRIGGERED` (+7.50 pp, 95% CI [+1.62, +13.50])
2. **Primary (`v4_macro_v1`) `B - C` gap (`>= 10 pp`, 95% CI excludes 0):** `TRIGGERED` (+67.75 pp, 95% CI [+62.75, +72.50])
3. **Both teachers (A & B) lose to `exp_g3` (< 50%):** `NOT TRIGGERED` (Arm A = 94.00%, Arm B = 73.75%)
