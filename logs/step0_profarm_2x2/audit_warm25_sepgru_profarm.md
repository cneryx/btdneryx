# Forked Critic Audit Report (Dart Placement ΔP(win))

- **Timestamp (UTC):** `2026-12-23T02:32:35Z` | **Elapsed:** `144.3s`
- **Checkpoint:** `spatial_latest` (`upd=25`, `tag=v4_spatial`, `critic=separate_gru/bce`, `obs_dim=994`)
- **Sim Provenance:** `sim_hash=31154f9a6196879e...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.1-truth-gate` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Audit Setup:** `states=200` | `R=20` | `total_forks=8,000` | `opp=ProFarm` | `pair_mode=top1_vs_sample` | `rounds=R1-R12` | `gamma=1.0` | `gae_lambda=0.995`
- **Empirical ΔP(win) Spread:** mean=`+0.0289` | mean|ΔP|=`0.1101` | mean paired SE=`0.1312` | noise-ceiling `r_max=0.323` | avg spot dist=`155.0px`

## Signal Alignment vs True Empirical ΔP(win)

| Signal | Pearson r | Disatt. r | Spearman ρ | Sign Acc (|ΔP|≥0.05) [95% CI] | Sign Acc (|ΔP|≥0.10) | Sign Acc (≥2·SE) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| `delta_V_1` | -0.143 | -0.444 | 0.002 | **51.5%** [44.0-58.8] (n=173) | 51.3% (n=112) | 35.3% (n=17) |
| `delta_Q_1` | -0.143 | -0.444 | 0.002 | **51.5%** [44.0-58.8] (n=173) | 51.3% (n=112) | 35.3% (n=17) |
| `delta_V_5` | 0.074 | 0.230 | 0.020 | **47.7%** [40.4-55.1] (n=173) | 48.2% (n=112) | 35.3% (n=17) |
| `delta_Q_5` | 0.074 | 0.230 | 0.020 | **47.7%** [40.4-55.1] (n=173) | 48.2% (n=112) | 35.3% (n=17) |
| `delta_V_20` | 0.108 | 0.335 | 0.062 | **49.1%** [41.8-56.5] (n=173) | 54.5% (n=112) | 35.3% (n=17) |
| `delta_Q_20` | 0.108 | 0.335 | 0.062 | **49.1%** [41.8-56.5] (n=173) | 54.5% (n=112) | 35.3% (n=17) |
| `delta_A_GAE` | 0.443 | 1.372 | 0.549 | **76.9%** [70.0-82.5] (n=173) | 81.2% (n=112) | 100.0% (n=17) |
| `delta_logpi` | 0.070 | 0.218 | -0.010 | **54.3%** [46.9-61.6] (n=173) | 59.8% (n=112) | 76.5% (n=17) |

## Critic Value Calibration (`V(s)` vs Empirical `P(win)` & Discounted Return `G`)

| Metric | Value |
| :--- | ---: |
| State-level Brier Score (`P_hat(V)` vs `P_emp`) | `0.0434` |
| Rollout-level Brier Score (`P_hat(V)` vs `y ∈ {0,0.5,1}`) | `0.2506` |
| State-level RMSE (`P_hat(V)` vs `P_emp`) | `0.2084` |
| State-level ECE (10-bin) | `0.0196` |
| Post-Step-1 Brier / ECE (2M arms) | `0.0487` / `0.0227` |
| `V(s)` vs `P_emp` Pearson r / Spearman ρ | `-0.013` / `0.062` |
| `V(s)` vs Discounted Return `G` RMSE / Bias | `0.208` / `-0.018` |
| Mean `V(s)` / Mean Empirical `P(win)` | `+0.482` / `50.0%` |

## Breakdown by Round Bucket

| Bucket | States | Mean ΔP(win) | r(ΔV₁) | r(ΔA_GAE) | r(Δlogπ) | State RMSE(P) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| R1-R4 | 96 | +0.0549 | -0.267 | 0.741 | 0.109 | 0.1770 |
| R5-R8 | 96 | +0.0068 | 0.008 | 0.439 | 0.094 | 0.2321 |
| R9-R12 | 8 | -0.0188 | 0.791 | 0.643 | -0.242 | 0.2516 |
