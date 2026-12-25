# R7 Diagnostic #3 — Frozen-Policy Monte-Carlo Critic Refit on `v5_3c`

- **Timestamp (UTC):** `2026-12-24T23:17:19Z` | **Git rev:** `c9a4105-dirty`
- **sim_hash:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`
- **Actor Freeze Assertion:** `max(|actor_after - actor_before|) == 0.0e+00` (100% frozen)
- **Refit Training:** `14,336` complete MC episodes (`gamma=1.0, gae_lambda=1.0`, BCE) across 6-opp pool (`546` critic-only optimizer steps)
- **Verdict:** **`FAIL_PARTIAL_CALIB_OK_BUT_LOW_DV_CORR`**
  - Calibration PASSED (|V-WR|=0.044 all-5, 0.045 held-out exploiters <= 0.15), but alive-only r(dV, dWR) remained < 0.30 (best=+0.094; r(dV5)=0.051, r(dV1)=0.0936). Global win-rate calibration succeeds, yet per-action counterfactual sensitivity is still too weak for search.

## 1. Held-Out R5–R9 Calibration (`mean |V - WR|`, Target `<= 0.15`)

- Seeds `101001..101120` (strictly held-out from refit), `R=8` continuation rollouts per root.

| Opponent | Split | Roots | True WR | Before `|V-WR|` [95% CI] | Before `mean V` | After `|V-WR|` [95% CI] | After `mean V` | Before -> After BCE |
| :--- | :---: | ---: | ---: | :---: | ---: | :---: | ---: | :---: |
| `v4_macro_v1` | held-out seeds | 119 | 90.1% | 0.095 [0.075, 0.117] | 0.969 | **0.094** [0.081, 0.108] | 0.896 | 0.356 -> **0.295** |
| `c3_t256_fork25` | held-out seeds | 120 | 97.5% | 0.028 [0.018, 0.040] | 0.994 | **0.038** [0.029, 0.049] | 0.970 | 0.122 -> **0.108** |
| `exp_v4_vs_v5_3c` | held-out seeds | 120 | 0.0% | 0.898 [0.878, 0.916] | 0.898 | **0.000** [0.000, 0.000] | 0.000 | 3.418 -> **0.000** |
| `c3_post_e2_cross_t256` | HELD-OUT EXP | 120 | 100.0% | 0.001 [0.001, 0.001] | 0.999 | **0.072** [0.054, 0.092] | 0.928 | 0.001 -> **0.085** |
| `exp_e2_cross_vs_s2_stage2` | HELD-OUT EXP | 120 | 99.9% | 0.002 [0.001, 0.004] | 0.999 | **0.017** [0.015, 0.020] | 0.983 | 0.008 -> **0.021** |
| **POOLED (all 5 opps)** | — | 599 | 77.5% | 0.205 [0.176, 0.234] | 0.972 | **0.044** [0.039, 0.051] | 0.755 | 0.781 -> **0.102** |
| **POOLED (2 strictly held-out exploiters)** | — | 240 | 100.0% | 0.002 [0.001, 0.003] | 0.999 | **0.045** [0.035, 0.056] | 0.956 | 0.004 -> **0.053** |
| **POOLED (3 R6 probe opps)** | — | 359 | 62.5% | 0.341 [0.299, 0.383] | 0.954 | **0.044** [0.037, 0.051] | 0.621 | 1.301 -> **0.134** |

## 2. Held-Out Forced-Action Alive-Only `r(dV, dWR)` (Target `>= 0.30`)

- Strictly **alive-only** pairs (BOTH Control and Forced arms alive at step `k`; `term_score` NEVER substituted).

| Subset | N (alive@5) | Before `r(dV1, dWR)` | After `r(dV1, dWR)` [95% CI] | Before `r(dV5, dWR)` | After `r(dV5, dWR)` [95% CI] | After `rho(dV5)` |
| :--- | ---: | :---: | :---: | :---: | :---: | ---: |
| **ALL 5 Opponents (pooled)** | 2346 | +0.050 | **+0.094** [+0.005, +0.184] | +0.073 | **+0.051** [-0.004, +0.138] | +0.040 |
| **R6 3 Opponents (pooled)** | 1496 | +0.047 | **+0.056** [-0.045, +0.153] | +0.076 | **+0.054** [-0.003, +0.173] | +0.089 |
| **2 Strictly Held-Out Exploiters** | 850 | +0.145 | **+0.333** [+0.146, +0.480] | +0.026 | **+0.036** [-0.132, +0.208] | -0.093 |
| `v4_macro_v1` | 439 | +0.211 | **+0.097** [-0.036, +0.230] | +0.220 | **+0.095** [-0.025, +0.227] | +0.061 |
| `c3_t256_fork25` | 408 | +0.048 | **-0.053** [-0.334, +0.215] | +0.110 | **+0.066** [-0.164, +0.286] | +0.188 |
| `exp_v4_vs_v5_3c` | 649 | -0.026 | **-0.004** [-0.009, -0.003] | -0.058 | **-0.003** [-0.007, -0.002] | +0.041 |
| `c3_post_e2_cross_t256` | 399 | +0.332 | **+0.438** [+0.185, +0.616] | +0.219 | **+0.063** [-0.202, +0.307] | -0.083 |
| `exp_e2_cross_vs_s2_stage2` | 451 | +0.103 | **+0.291** [+0.207, +0.376] | -0.022 | **-0.068** [-0.189, +0.065] | -0.126 |
| Category `PlaceFarm` | 566 | +0.215 | **+0.094** [-0.009, +0.199] | +0.231 | **+0.084** [+0.025, +0.205] | -0.016 |
| Category `LeadDef_DartP1_Spult` | 105 | — | — | — | — | — |
| Category `LeadDef_DartP1_Jugg` | 99 | -0.093 | **+0.030** [+0.010, +0.093] | -0.151 | **-0.034** [-0.077, -0.027] | -0.080 |
| Category `LeadDef_PlaceAce` | 410 | +0.113 | **+0.136** [-0.115, +0.369] | +0.149 | **+0.208** [+0.055, +0.379] | +0.310 |

## 3. Critic Refit Training Curve (Held-Out Exploiter Validation BCE)

| Batch | Cum Episodes | Grad Steps | Train BCE | Held-Out Exp BCE | Held-Out Exp MAE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0.0482 | **0.0482** | 0.0095 |
| 12 | 1,792 | 42 | 0.3855 | **0.0640** | 0.0365 |
| 24 | 3,584 | 114 | 0.3618 | **0.0630** | 0.0360 |
| 36 | 5,376 | 186 | 0.3433 | **0.0952** | 0.0525 |
| 48 | 7,168 | 258 | 0.3846 | **0.1199** | 0.0653 |
| 60 | 8,960 | 330 | 0.3473 | **0.1185** | 0.0661 |
| 72 | 10,752 | 402 | 0.4142 | **0.1462** | 0.0951 |
| 84 | 12,544 | 474 | 0.3522 | **0.1490** | 0.0874 |
| 96 | 14,336 | 546 | 0.3345 | **0.1412** | 0.0822 |
