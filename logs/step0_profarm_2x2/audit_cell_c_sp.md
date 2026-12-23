# Forked Critic Audit Report (Dart Placement ΔP(win))

- **Timestamp (UTC):** `2026-12-23T02:24:33Z` | **Elapsed:** `140.1s`
- **Checkpoint:** `spatial_latest` (`upd=225`, `tag=v4_spatial`, `critic=separate_gru/bce`, `obs_dim=994`)
- **Sim Provenance:** `sim_hash=31154f9a6196879e...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.1-truth-gate` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Audit Setup:** `states=200` | `R=20` | `total_forks=8,000` | `opp=SelfPlay` | `pair_mode=top1_vs_sample` | `rounds=R1-R12` | `gamma=1.0` | `gae_lambda=0.95`
- **Empirical ΔP(win) Spread:** mean=`-0.0146` | mean|ΔP|=`0.1116` | mean paired SE=`0.1342` | noise-ceiling `r_max=0.276` | avg spot dist=`81.2px`

## Signal Alignment vs True Empirical ΔP(win)

| Signal | Pearson r | Disatt. r | Spearman ρ | Sign Acc (|ΔP|≥0.05) [95% CI] | Sign Acc (|ΔP|≥0.10) | Sign Acc (≥2·SE) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| `delta_V_1` | -0.003 | -0.010 | 0.004 | **52.2%** [44.5-59.7] (n=162) | 51.0% (n=103) | 54.5% (n=11) |
| `delta_Q_1` | -0.003 | -0.011 | 0.004 | **52.2%** [44.5-59.7] (n=162) | 51.0% (n=103) | 54.5% (n=11) |
| `delta_V_5` | 0.005 | 0.020 | -0.068 | **46.6%** [39.1-54.3] (n=162) | 44.7% (n=103) | 36.4% (n=11) |
| `delta_Q_5` | 0.006 | 0.020 | -0.067 | **46.6%** [39.1-54.3] (n=162) | 44.7% (n=103) | 36.4% (n=11) |
| `delta_V_20` | 0.032 | 0.114 | -0.032 | **49.4%** [41.8-57.0] (n=162) | 49.0% (n=103) | 36.4% (n=11) |
| `delta_Q_20` | 0.032 | 0.114 | -0.032 | **49.4%** [41.8-57.0] (n=162) | 49.0% (n=103) | 36.4% (n=11) |
| `delta_A_GAE` | 0.011 | 0.041 | -0.083 | **47.2%** [39.7-54.9] (n=162) | 46.1% (n=103) | 36.4% (n=11) |
| `delta_logpi` | -0.164 | -0.595 | -0.134 | **43.8%** [36.4-51.5] (n=162) | 39.8% (n=103) | 45.5% (n=11) |

## Critic Value Calibration (`V(s)` vs Empirical `P(win)` & Discounted Return `G`)

| Metric | Value |
| :--- | ---: |
| State-level Brier Score (`P_hat(V)` vs `P_emp`) | `0.2176` |
| Rollout-level Brier Score (`P_hat(V)` vs `y ∈ {0,0.5,1}`) | `0.4279` |
| State-level RMSE (`P_hat(V)` vs `P_emp`) | `0.4664` |
| State-level ECE (10-bin) | `0.4248` |
| Post-Step-1 Brier / ECE (2M arms) | `0.2175` / `0.4180` |
| `V(s)` vs `P_emp` Pearson r / Spearman ρ | `0.166` / `0.082` |
| `V(s)` vs Discounted Return `G` RMSE / Bias | `0.466` / `+0.425` |
| Mean `V(s)` / Mean Empirical `P(win)` | `+0.940` / `51.5%` |

## Breakdown by Round Bucket

| Bucket | States | Mean ΔP(win) | r(ΔV₁) | r(ΔA_GAE) | r(Δlogπ) | State RMSE(P) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| R1-R4 | 96 | -0.0195 | -0.080 | -0.074 | -0.097 | 0.4619 |
| R5-R8 | 96 | -0.0073 | -0.036 | 0.017 | -0.224 | 0.4722 |
| R9-R12 | 8 | -0.0437 | 0.476 | 0.630 | -0.392 | 0.4501 |
