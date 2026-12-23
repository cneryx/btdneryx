# Forked Critic Audit Report (Dart Placement ΔP(win))

- **Timestamp (UTC):** `2026-12-23T02:27:02Z` | **Elapsed:** `147.2s`
- **Checkpoint:** `spatial_latest` (`upd=225`, `tag=v4_spatial`, `critic=separate_gru/bce`, `obs_dim=994`)
- **Sim Provenance:** `sim_hash=31154f9a6196879e...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.1-truth-gate` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Audit Setup:** `states=200` | `R=20` | `total_forks=8,000` | `opp=SelfPlay` | `pair_mode=top1_vs_sample` | `rounds=R1-R12` | `gamma=1.0` | `gae_lambda=0.995`
- **Empirical ΔP(win) Spread:** mean=`+0.0305` | mean|ΔP|=`0.1250` | mean paired SE=`0.1425` | noise-ceiling `r_max=0.368` | avg spot dist=`188.1px`

## Signal Alignment vs True Empirical ΔP(win)

| Signal | Pearson r | Disatt. r | Spearman ρ | Sign Acc (|ΔP|≥0.05) [95% CI] | Sign Acc (|ΔP|≥0.10) | Sign Acc (≥2·SE) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| `delta_V_1` | 0.069 | 0.187 | 0.051 | **54.1%** [46.6-61.4] (n=170) | 55.5% (n=127) | 65.0% (n=20) |
| `delta_Q_1` | 0.069 | 0.187 | 0.050 | **54.1%** [46.6-61.4] (n=170) | 55.5% (n=127) | 65.0% (n=20) |
| `delta_V_5` | 0.086 | 0.235 | 0.053 | **52.4%** [44.9-59.7] (n=170) | 52.0% (n=127) | 65.0% (n=20) |
| `delta_Q_5` | 0.086 | 0.235 | 0.053 | **52.4%** [44.9-59.7] (n=170) | 52.0% (n=127) | 65.0% (n=20) |
| `delta_V_20` | 0.008 | 0.021 | 0.032 | **51.2%** [43.7-58.6] (n=170) | 52.0% (n=127) | 65.0% (n=20) |
| `delta_Q_20` | 0.008 | 0.021 | 0.032 | **51.2%** [43.7-58.6] (n=170) | 52.0% (n=127) | 65.0% (n=20) |
| `delta_A_GAE` | 0.320 | 0.869 | 0.409 | **68.2%** [60.9-74.8] (n=170) | 71.7% (n=127) | 95.0% (n=20) |
| `delta_logpi` | -0.073 | -0.199 | -0.109 | **58.2%** [50.7-65.4] (n=170) | 57.5% (n=127) | 60.0% (n=20) |

## Critic Value Calibration (`V(s)` vs Empirical `P(win)` & Discounted Return `G`)

| Metric | Value |
| :--- | ---: |
| State-level Brier Score (`P_hat(V)` vs `P_emp`) | `0.2239` |
| Rollout-level Brier Score (`P_hat(V)` vs `y ∈ {0,0.5,1}`) | `0.4550` |
| State-level RMSE (`P_hat(V)` vs `P_emp`) | `0.4732` |
| State-level ECE (10-bin) | `0.4558` |
| Post-Step-1 Brier / ECE (2M arms) | `0.2262` / `0.4516` |
| `V(s)` vs `P_emp` Pearson r / Spearman ρ | `0.284` / `0.277` |
| `V(s)` vs Discounted Return `G` RMSE / Bias | `0.473` / `+0.456` |
| Mean `V(s)` / Mean Empirical `P(win)` | `+0.969` / `51.4%` |

## Breakdown by Round Bucket

| Bucket | States | Mean ΔP(win) | r(ΔV₁) | r(ΔA_GAE) | r(Δlogπ) | State RMSE(P) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| R1-R4 | 96 | +0.0464 | -0.074 | 0.102 | -0.067 | 0.4372 |
| R5-R8 | 96 | +0.0138 | 0.173 | 0.540 | -0.108 | 0.5030 |
| R9-R12 | 8 | +0.0406 | 0.233 | 0.769 | 0.406 | 0.5179 |
