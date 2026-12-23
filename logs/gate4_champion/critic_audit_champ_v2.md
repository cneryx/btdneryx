# Forked Critic Audit Report (Dart Placement ΔP(win))

- **Timestamp (UTC):** `2026-12-23T15:18:19Z` | **Elapsed:** `60.2s`
- **Checkpoint:** `spatial_latest` (`upd=700`, `tag=v4_spatial`, `critic=separate_gru/bce`, `obs_dim=994`)
- **Sim Provenance:** `sim_hash=c582b611306ca3bf...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.3-gate0-frozen` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Audit Setup:** `states=120` | `R=64` | `total_forks=15,360` | `opp=SelfPlay` | `pair_mode=top1_vs_sample` | `rounds=R1-R12` | `gamma=1.0` | `gae_lambda=0.95`
- **Empirical ΔP(win) Spread:** mean=`-0.0091` | mean|ΔP|=`0.1062` | mean paired SE=`0.1023` | noise-ceiling `r_max=0.712` | avg spot dist=`71.5px`

## Signal Alignment vs True Empirical ΔP(win)

| Signal | Pearson r | Disatt. r | Spearman ρ | Sign Acc (|ΔP|≥0.05) [95% CI] | Sign Acc (|ΔP|≥0.10) | Sign Acc (≥2·SE) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| `delta_V_1` | 0.575 | 0.807 | 0.206 | **58.7%** [47.4-69.1] (n=75) | 57.1% (n=42) | 71.4% (n=14) |
| `delta_Q_1` | 0.575 | 0.807 | 0.206 | **58.7%** [47.4-69.1] (n=75) | 57.1% (n=42) | 71.4% (n=14) |
| `delta_V_5` | 0.543 | 0.762 | 0.336 | **58.0%** [46.7-68.5] (n=75) | 64.3% (n=42) | 78.6% (n=14) |
| `delta_Q_5` | 0.543 | 0.762 | 0.336 | **58.0%** [46.7-68.5] (n=75) | 64.3% (n=42) | 78.6% (n=14) |
| `delta_V_20` | 0.329 | 0.461 | 0.210 | **61.3%** [50.0-71.5] (n=75) | 59.5% (n=42) | 67.9% (n=14) |
| `delta_Q_20` | 0.329 | 0.461 | 0.210 | **61.3%** [50.0-71.5] (n=75) | 59.5% (n=42) | 67.9% (n=14) |
| `delta_A_GAE` | 0.448 | 0.629 | 0.224 | **57.3%** [46.0-67.9] (n=75) | 59.5% (n=42) | 71.4% (n=14) |
| `delta_logpi` | 0.184 | 0.259 | 0.126 | **53.3%** [42.2-64.2] (n=75) | 45.2% (n=42) | 28.6% (n=14) |

## Critic Value Calibration (`V(s)` vs Empirical `P(win)` & Discounted Return `G`)

| Metric | Value |
| :--- | ---: |
| State-level Brier Score (`P_hat(V)` vs `P_emp`) | `0.0523` |
| Rollout-level Brier Score (`P_hat(V)` vs `y ∈ {0,0.5,1}`) | `0.2535` |
| State-level RMSE (`P_hat(V)` vs `P_emp`) | `0.2287` |
| State-level ECE (10-bin) | `0.1613` |
| Post-Step-1 Brier / ECE (2M arms) | `0.0413` / `0.1077` |
| `V(s)` vs `P_emp` Pearson r / Spearman ρ | `0.656` / `0.595` |
| `V(s)` vs Discounted Return `G` RMSE / Bias | `0.229` / `+0.160` |
| Mean `V(s)` / Mean Empirical `P(win)` | `+0.586` / `42.6%` |

## Breakdown by Round Bucket

| Bucket | States | Mean ΔP(win) | r(ΔV₁) | r(ΔA_GAE) | r(Δlogπ) | State RMSE(P) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| R1-R4 | 42 | -0.0592 | 0.656 | 0.582 | 0.256 | 0.2391 |
| R5-R8 | 42 | +0.0011 | 0.132 | -0.010 | 0.168 | 0.2768 |
| R9-R12 | 36 | +0.0373 | -0.152 | -0.022 | 0.080 | 0.1350 |
