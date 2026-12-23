# Forked Critic Audit Report (Dart Placement ΔP(win))

- **Timestamp (UTC):** `2026-12-23T02:22:11Z` | **Elapsed:** `152.2s`
- **Checkpoint:** `spatial_latest` (`upd=225`, `tag=v4_spatial`, `critic=detached_linear/mse`, `obs_dim=994`)
- **Sim Provenance:** `sim_hash=31154f9a6196879e...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.1-truth-gate` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Audit Setup:** `states=200` | `R=20` | `total_forks=8,000` | `opp=SelfPlay` | `pair_mode=top1_vs_sample` | `rounds=R1-R12` | `gamma=1.0` | `gae_lambda=0.995`
- **Empirical ΔP(win) Spread:** mean=`-0.0021` | mean|ΔP|=`0.1069` | mean paired SE=`0.1300` | noise-ceiling `r_max=0.194` | avg spot dist=`216.6px`

## Signal Alignment vs True Empirical ΔP(win)

| Signal | Pearson r | Disatt. r | Spearman ρ | Sign Acc (|ΔP|≥0.05) [95% CI] | Sign Acc (|ΔP|≥0.10) | Sign Acc (≥2·SE) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| `delta_V_1` | -0.056 | -0.290 | 0.023 | **51.6%** [43.9-59.2] (n=160) | 53.6% (n=110) | 50.0% (n=15) |
| `delta_Q_1` | -0.056 | -0.290 | 0.023 | **51.6%** [43.9-59.2] (n=160) | 53.6% (n=110) | 50.0% (n=15) |
| `delta_V_5` | -0.072 | -0.371 | -0.028 | **51.2%** [43.6-58.9] (n=160) | 45.5% (n=110) | 36.7% (n=15) |
| `delta_Q_5` | -0.072 | -0.371 | -0.029 | **51.2%** [43.6-58.9] (n=160) | 45.5% (n=110) | 36.7% (n=15) |
| `delta_V_20` | -0.001 | -0.006 | 0.009 | **49.4%** [41.7-57.0] (n=160) | 45.9% (n=110) | 50.0% (n=15) |
| `delta_Q_20` | -0.001 | -0.006 | 0.011 | **49.4%** [41.7-57.0] (n=160) | 45.9% (n=110) | 50.0% (n=15) |
| `delta_A_GAE` | 0.418 | 2.153 | 0.486 | **73.8%** [66.4-80.0] (n=160) | 72.7% (n=110) | 86.7% (n=15) |
| `delta_logpi` | 0.009 | 0.045 | -0.017 | **52.5%** [44.8-60.1] (n=160) | 51.8% (n=110) | 46.7% (n=15) |

## Critic Value Calibration (`V(s)` vs Empirical `P(win)` & Discounted Return `G`)

| Metric | Value |
| :--- | ---: |
| State-level Brier Score (`P_hat(V)` vs `P_emp`) | `0.2283` |
| Rollout-level Brier Score (`P_hat(V)` vs `y ∈ {0,0.5,1}`) | `0.4525` |
| State-level RMSE (`P_hat(V)` vs `P_emp`) | `0.4778` |
| State-level ECE (10-bin) | `0.4482` |
| Post-Step-1 Brier / ECE (2M arms) | `0.2399` / `0.4594` |
| `V(s)` vs `P_emp` Pearson r / Spearman ρ | `-0.049` / `-0.075` |
| `V(s)` vs Discounted Return `G` RMSE / Bias | `9.583` / `-8.991` |
| Mean `V(s)` / Mean Empirical `P(win)` | `-8.805` / `50.9%` |

## Breakdown by Round Bucket

| Bucket | States | Mean ΔP(win) | r(ΔV₁) | r(ΔA_GAE) | r(Δlogπ) | State RMSE(P) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| R1-R4 | 96 | +0.0005 | -0.050 | 0.312 | 0.167 | 0.4611 |
| R5-R8 | 96 | -0.0070 | -0.085 | 0.512 | -0.183 | 0.4908 |
| R9-R12 | 8 | +0.0250 | 0.385 | 0.909 | -0.200 | 0.5151 |
