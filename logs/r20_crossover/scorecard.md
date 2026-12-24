# Offside DFA: Experiment A — R20 Controller Crossover Scorecard

## Provenance
- **Timestamp (UTC):** `2026-12-24T03:38:32Z`
- **Git Rev:** `637f2d6`
- **sim_hash:** `c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228`
- **Map:** `data/maps/offside.toml` (R1 start, `frame_skip=6`, `max_ticks=20000`, `sim2real=True`)
- **Seeds:** `92001..92200` (200 seeds x 2 seats = 400 games per arm per opponent)
- **Student checkpoint:** `v4_bc_weighted` (`greedy=True`, `sim2real=True`, GRU updated continuously on every step including teacher steps)
- **Teacher:** Projected V4 Teacher (`mode=outscale, close_round=20, oracle_ptr, wait1_only=True, player_idx=seat`)
- **Switch point:** Immediately before first decision with `round >= 20` (once per game)

### Checkpoint SHA-256 Digests
| Label | Path | SHA-256 |
| :--- | :--- | :--- |
| `v4_bc_weighted` | `checkpoints_imitation_ab/v4_bc_weighted.pt` | `176f80a9f29b0e2a8cefd6618f8b3647cddf92b701fb0b01b60d0383821a996e` |
| `v4_bc_unweighted` | `checkpoints_imitation_ab/v4_bc_unweighted.pt` | `8209c98eefe9215764e7dc5e81c8aa566e7e72b14b74ff7be1f3b81a4be7a1c1` |
| `v4_skill_bc` | `checkpoints_step2_skills/v4_skill_bc.pt` | `5a23afe7bf7f10dd5846c78c3b6a7aad911c7f2ae525338af8da293a00537cbc` |
| `v4_macro_v1` | `checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt` | `b849baa4488034bb9a7dfe866d0f9e6e7ab09f66fae25cd000f20808368228ad` |
| `exploiter_vs_macro_v1` | `checkpoints_macro_v1/exploiter_vs_macro_v1/spatial_latest.pt` | `92d6d12b7da8f217f0eb25ffb8c730dc9c87d548df2931902debdeeff2d36225` |
| `exp_g3` | `checkpoints_psro/exp_g3/spatial_latest.pt` | `171622735fcb2c5bf3048e269ccc99523b55679bf4d17e4635386548048a700f` |

## Main Crossover Table (N = 400 per cell)

| Opponent | Arm (R1-19 -> R20+) | W / D / L | Score % | P0 % | P1 % | R20 Reach % | Cond R20+ Score % | AvgR (MedR) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `v4_macro_v1` | `A_T_to_T` | 299/1/100 | **74.88%** | 72.8% | 77.0% | 88.5% | 84.60% | R19.6 (R20) |
| `v4_macro_v1` | `B_S_to_S` | 123/0/277 | **30.75%** | 29.5% | 32.0% | 91.5% | 33.61% | R19.6 (R20) |
| `v4_macro_v1` | `C_S_to_T` | 276/2/122 | **69.25%** | 68.2% | 70.2% | 91.5% | 75.68% | R19.6 (R20) |
| `v4_macro_v1` | `D_T_to_S` | 170/0/230 | **42.50%** | 37.5% | 47.5% | 88.5% | 48.02% | R19.6 (R20) |
| `exploiter_vs_macro_v1` | `A_T_to_T` | 237/0/163 | **59.25%** | 55.5% | 63.0% | 63.8% | 88.24% | R19.0 (R20) |
| `exploiter_vs_macro_v1` | `B_S_to_S` | 67/0/333 | **16.75%** | 16.5% | 17.0% | 35.2% | 43.26% | R18.3 (R18) |
| `exploiter_vs_macro_v1` | `C_S_to_T` | 122/0/278 | **30.50%** | 32.0% | 29.0% | 35.2% | 82.27% | R18.3 (R18) |
| `exploiter_vs_macro_v1` | `D_T_to_S` | 110/0/290 | **27.50%** | 26.5% | 28.5% | 63.8% | 38.43% | R19.0 (R20) |
| `exp_g3` | `A_T_to_T` | 305/0/95 | **76.25%** | 74.5% | 78.0% | 27.5% | 99.09% | R18.8 (R19) |
| `exp_g3` | `B_S_to_S` | 134/1/265 | **33.62%** | 30.2% | 37.0% | 9.2% | 58.11% | R16.7 (R18) |
| `exp_g3` | `C_S_to_T` | 149/0/251 | **37.25%** | 34.0% | 40.5% | 9.2% | 97.30% | R16.7 (R18) |
| `exp_g3` | `D_T_to_S` | 297/0/103 | **74.25%** | 72.0% | 76.5% | 27.2% | 91.74% | R18.8 (R19) |

## Paired Bootstrap Differences (5,000 Resamples by Seed, Both Seats Paired)

| Opponent | Comparison | Mean Diff (pp) | 95% CI (pp) | Excludes 0? |
| :--- | :--- | ---: | :---: | :---: |
| `v4_macro_v1` | `A-B` | **+44.12** | [+38.12, +50.25] | YES |
| `v4_macro_v1` | `C-B` | **+38.50** | [+33.00, +44.00] | YES |
| `v4_macro_v1` | `D-B` | **+11.75** | [+4.75, +19.00] | YES |
| `v4_macro_v1` | `A-C` | **+5.62** | [+0.00, +11.25] | NO |
| `v4_macro_v1` | `A-D` | **+32.38** | [+27.00, +37.50] | YES |
| `v4_macro_v1` | `C-D` | **+26.75** | [+20.38, +33.12] | YES |
| `exploiter_vs_macro_v1` | `A-B` | **+42.50** | [+36.00, +48.51] | YES |
| `exploiter_vs_macro_v1` | `C-B` | **+13.75** | [+10.00, +17.50] | YES |
| `exploiter_vs_macro_v1` | `D-B` | **+10.75** | [+5.00, +16.50] | YES |
| `exploiter_vs_macro_v1` | `A-C` | **+28.75** | [+22.75, +35.25] | YES |
| `exploiter_vs_macro_v1` | `A-D` | **+31.75** | [+27.00, +36.75] | YES |
| `exploiter_vs_macro_v1` | `C-D` | **+3.00** | [-3.25, +9.00] | NO |
| `exp_g3` | `A-B` | **+42.62** | [+36.50, +49.00] | YES |
| `exp_g3` | `C-B` | **+3.62** | [+2.00, +5.50] | YES |
| `exp_g3` | `D-B` | **+40.62** | [+34.62, +46.75] | YES |
| `exp_g3` | `A-C` | **+39.00** | [+33.00, +45.00] | YES |
| `exp_g3` | `A-D` | **+2.00** | [+0.50, +3.51] | YES |
| `exp_g3` | `C-D` | **-37.00** | [-43.25, -30.75] | YES |

## Decision Rule Verdict (Primary: `v4_macro_v1`)
- **Verdict:** `C_APPROACHES_A`
- **Scores:** `A=74.88%`, `B=30.75%`, `C=69.25%` (recovers `87.2%` of `A-B`), `D=42.50%` (recovers `26.6%` of `A-B`)
- **Recommendation:** Prioritize R20 execution training (C recovers most of the A-B gap).

## R20 Entry State (Primary: `v4_macro_v1`, games reaching R20)

| Arm | n | Cash | Eco | Lives | Darts (Juggs / SMFC) | Farms (2-0+ / 3-0+) | Aces (GZ) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `A_T_to_T` | 354 | 1497 | 250 | 69.5 | 8.86 (2.00 / 0.97) | 0.56 (0.56 / 0.00) | 1.00 (0.00) |
| `B_S_to_S` | 366 | 2373 | 250 | 69.6 | 9.07 (2.00 / 0.93) | 0.30 (0.30 / 0.06) | 0.99 (0.00) |
| `C_S_to_T` | 366 | 2393 | 250 | 69.6 | 9.07 (2.00 / 0.93) | 0.30 (0.30 / 0.06) | 0.99 (0.00) |
| `D_T_to_S` | 354 | 1497 | 250 | 69.5 | 8.86 (2.00 / 0.97) | 0.56 (0.56 / 0.00) | 1.00 (0.00) |

*(Note: exact `net_worth` is not directly exposed by `VecOffsideEnv.get_env_summary`.)*

## Juggernaut & SMFC Telemetry (Primary: `v4_macro_v1`)

| Arm | Jugg %g (max) | Jugg Tiers | Jugg Targeting | SMFC %g (ready %g) | First Ready R | SMFC Acts (1st R) | SMFC Sell / Rebuy (iv s) |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| `A_T_to_T` | 100% (1.99) | 4-2:98%, 4-1:1%, 4-0:1% | Last:100% | 93% (93%) | R18.0 | 3.71 (R18.0) | 2.86 / 2.77 (0.2s) |
| `B_S_to_S` | 100% (2.00) | 4-2:98%, 4-1:1%, 4-0:1% | Last:100% | 92% (92%) | R18.0 | 3.31 (R18.0) | 2.43 / 2.40 (0.3s) |
| `C_S_to_T` | 100% (2.00) | 4-2:98%, 4-1:1%, 4-0:1% | Last:100% | 92% (92%) | R18.0 | 3.70 (R18.0) | 2.86 / 2.79 (0.2s) |
| `D_T_to_S` | 100% (1.99) | 4-2:98%, 4-1:1%, 4-0:1% | Last:100% | 93% (93%) | R18.0 | 3.37 (R18.0) | 2.51 / 2.44 (0.3s) |

## BloonBoost & FC-MOAB Telemetry at R20+ (Primary: `v4_macro_v1`)

| Arm | Action | R20+ Legal % | Cash When Legal | Student Mean Prob | Exec/g (R20+) | % Games | 1st R (Tick) |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | :---: |
| `A_T_to_T` | `BloonBoost` | 75.8% | 1162 | 0.0023 | 0.46 (0.52) | 46.0% | R20.0 (7330) |
| `A_T_to_T` | `FC-MOAB` | 18.9% | 4796 | 0.0080 | 0.34 (0.38) | 32.2% | R20.0 (7355) |
| `B_S_to_S` | `BloonBoost` | 100.0% | 2408 | 0.0016 | 0.00 (0.00) | 0.0% | - |
| `B_S_to_S` | `FC-MOAB` | 70.3% | 3612 | 0.0064 | 0.00 (0.00) | 0.0% | - |
| `C_S_to_T` | `BloonBoost` | 81.0% | 1362 | 0.0021 | 0.41 (0.45) | 40.8% | R20.0 (7338) |
| `C_S_to_T` | `FC-MOAB` | 19.6% | 4946 | 0.0095 | 0.33 (0.36) | 31.0% | R20.0 (7356) |
| `D_T_to_S` | `BloonBoost` | 100.0% | 2180 | 0.0020 | 0.00 (0.00) | 0.0% | - |
| `D_T_to_S` | `FC-MOAB` | 62.4% | 3692 | 0.0109 | 0.00 (0.00) | 0.0% | - |

## Fatal Leak Telemetry (Primary: `v4_macro_v1`, Losses Only)

| Arm | nL | Avg Death R (Med) | Lives Delta | Cash | Farms | Darts (Juggs) | Aces (GZ rdy%) | SMFC rdy%/act% | TB left (act%) |
| :--- | ---: | :---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| `A_T_to_T` | 100 | R18.2 (R20) | 10.9 | 1888 | 0.97 | 7.45 (1.95) | 0.94 (0%) | 9% / 24% | 0.05 (0%) |
| `B_S_to_S` | 277 | R19.4 (R20) | 27.2 | 2618 | 0.53 | 8.69 (2.00) | 0.97 (0%) | 0% / 14% | 0.01 (0%) |
| `C_S_to_T` | 122 | R18.7 (R20) | 17.8 | 1692 | 1.07 | 7.99 (1.99) | 0.95 (0%) | 10% / 17% | 0.02 (1%) |
| `D_T_to_S` | 230 | R19.2 (R20) | 15.2 | 2712 | 0.60 | 8.41 (1.98) | 0.97 (0%) | 1% / 10% | 0.02 (0%) |
