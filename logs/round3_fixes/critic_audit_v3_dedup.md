# Forked Critic Audit Report (Dart Placement ΔP(win))

- **Timestamp (UTC):** `2026-12-23T17:22:23Z` | **Elapsed:** `83.0s`
- **Checkpoint:** `spatial_latest` (`upd=800`, `tag=v4_spatial`, `critic=separate_gru/bce`, `obs_dim=994`)
- **Sim Provenance:** `sim_hash=c582b611306ca3bf...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.3-gate0-frozen` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Audit Setup:** `states=120` (`unique_states=120/120`) | `R=64` | `total_forks=15,360` | `opp=SelfPlay` | `pair_mode=top1_vs_sample` | `rounds=R1-R12` | `gamma=0.9997` | `gae_lambda=0.95`
- **Empirical ΔP(win) Spread:** mean=`+0.0078` | mean|ΔP|=`0.0346` | mean paired SE=`0.0465` | noise-ceiling `r_max=0.000` | avg spot dist=`91.0px`

## Signal Alignment vs True Empirical ΔP(win)

| Signal | Pearson r | Disatt. r | Spearman ρ | Sign Acc (|ΔP|≥0.05) [95% CI] | Sign Acc (|ΔP|≥0.10) | Sign Acc (≥2·SE) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| `delta_V_1` | 0.004 | n/a | 0.004 | **41.1%** [25.0-59.3] (n=28) | 57.1% (n=7) | 40.0% (n=5) |
| `delta_Q_1` | 0.004 | n/a | 0.004 | **41.1%** [25.0-59.3] (n=28) | 57.1% (n=7) | 40.0% (n=5) |
| `delta_V_5` | -0.041 | n/a | -0.022 | **37.5%** [22.1-55.9] (n=28) | 42.9% (n=7) | 20.0% (n=5) |
| `delta_Q_5` | -0.041 | n/a | -0.021 | **37.5%** [22.1-55.9] (n=28) | 42.9% (n=7) | 20.0% (n=5) |
| `delta_V_20` | 0.326 | n/a | 0.175 | **46.4%** [29.5-64.2] (n=28) | 50.0% (n=7) | 60.0% (n=5) |
| `delta_Q_20` | 0.326 | n/a | 0.176 | **46.4%** [29.5-64.2] (n=28) | 50.0% (n=7) | 60.0% (n=5) |
| `delta_A_GAE` | 0.291 | n/a | 0.036 | **46.4%** [29.5-64.2] (n=28) | 71.4% (n=7) | 60.0% (n=5) |
| `delta_logpi` | 0.078 | n/a | 0.000 | **60.7%** [42.4-76.4] (n=28) | 42.9% (n=7) | 60.0% (n=5) |

## Critic Value Calibration (`V(s)` vs Empirical `P(win)` & Discounted Return `G`)

| Metric | Value |
| :--- | ---: |
| State-level Brier Score (`P_hat(V)` vs `P_emp`) | `0.0158` |
| Rollout-level Brier Score (`P_hat(V)` vs `y ∈ {0,0.5,1}`) | `0.0684` |
| State-level RMSE (`P_hat(V)` vs `P_emp`) | `0.1255` |
| State-level ECE (10-bin) | `0.0835` |
| Post-Step-1 Brier / ECE (2M arms) | `0.0120` / `0.0664` |
| `V(s)` vs `P_emp` Pearson r / Spearman ρ | `0.228` / `0.262` |
| `V(s)` vs Discounted Return `G` RMSE / Bias | `0.117` / `+0.077` |
| Mean `V(s)` / Mean Empirical `P(win)` | `+0.536` / `45.2%` |

## Breakdown by Round Bucket

| Bucket | States | Mean ΔP(win) | r(ΔV₁) | r(ΔA_GAE) | r(Δlogπ) | State RMSE(P) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| R1-R4 | 42 | +0.0086 | -0.148 | -0.164 | 0.163 | 0.1735 |
| R5-R8 | 42 | +0.0033 | 0.134 | 0.154 | 0.083 | 0.0929 |
| R9-R12 | 36 | +0.0122 | 0.153 | 0.531 | 0.027 | 0.0856 |
