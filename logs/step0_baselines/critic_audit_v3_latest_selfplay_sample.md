# Forked Critic Audit Report (Dart Placement ΔP(win))

- **Timestamp (UTC):** `2026-12-23T01:36:57Z` | **Elapsed:** `55.8s`
- **Checkpoint:** `spatial_latest` (`upd=6200`, `tag=v4_spatial`, `obs_dim=994`)
- **Sim Provenance:** `sim_hash=31154f9a6196879e...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.1-truth-gate` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Audit Setup:** `states=150` | `R=20` | `total_forks=6,000` | `opp=SelfPlay` | `pair_mode=top1_vs_sample` | `rounds=R1-R12` | `gamma=0.9997` | `gae_lambda=0.95`
- **Empirical ΔP(win) Spread:** mean=`+0.0247` | mean|ΔP|=`0.0840` | mean paired SE=`0.0959` | noise-ceiling `r_max=0.504` | avg spot dist=`43.7px`

## Signal Alignment vs True Empirical ΔP(win)

| Signal | Pearson r | Disatt. r | Spearman ρ | Sign Acc (|ΔP|≥0.05) [95% CI] | Sign Acc (|ΔP|≥0.10) | Sign Acc (≥2·SE) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| `delta_V_1` | -0.395 | -0.783 | -0.141 | **44.9%** [35.8-54.3] (n=107) | 46.0% (n=62) | 27.3% (n=11) |
| `delta_Q_1` | -0.395 | -0.783 | -0.141 | **44.9%** [35.8-54.3] (n=107) | 46.0% (n=62) | 27.3% (n=11) |
| `delta_V_5` | -0.495 | -0.983 | -0.216 | **41.6%** [32.7-51.1] (n=107) | 37.9% (n=62) | 9.1% (n=11) |
| `delta_Q_5` | -0.495 | -0.983 | -0.216 | **41.6%** [32.7-51.1] (n=107) | 37.9% (n=62) | 9.1% (n=11) |
| `delta_V_20` | -0.456 | -0.904 | -0.197 | **44.4%** [35.3-53.8] (n=107) | 37.9% (n=62) | 9.1% (n=11) |
| `delta_Q_20` | -0.456 | -0.904 | -0.197 | **44.4%** [35.3-53.8] (n=107) | 37.9% (n=62) | 9.1% (n=11) |
| `delta_A_GAE` | -0.446 | -0.885 | -0.153 | **43.9%** [34.9-53.4] (n=107) | 45.2% (n=62) | 18.2% (n=11) |
| `delta_logpi` | 0.313 | 0.622 | 0.122 | **55.1%** [45.7-64.2] (n=107) | 59.7% (n=62) | 90.9% (n=11) |

## Critic Value Calibration (`V(s)` vs Empirical `P(win)` & Discounted Return `G`)

| Metric | Value |
| :--- | ---: |
| State-level Brier Score (`P_hat(V)` vs `P_emp`) | `0.0682` |
| Rollout-level Brier Score (`P_hat(V)` vs `y ∈ {0,0.5,1}`) | `0.2551` |
| State-level RMSE (`P_hat(V)` vs `P_emp`) | `0.2612` |
| State-level ECE (10-bin) | `0.1051` |
| Post-Step-1 Brier / ECE (2M arms) | `0.0638` / `0.0652` |
| `V(s)` vs `P_emp` Pearson r / Spearman ρ | `0.030` / `-0.036` |
| `V(s)` vs Discounted Return `G` RMSE / Bias | `4.740` / `+1.828` |
| Mean `V(s)` / Mean Empirical `P(win)` | `+0.116` / `40.2%` |

## Breakdown by Round Bucket

| Bucket | States | Mean ΔP(win) | r(ΔV₁) | r(ΔA_GAE) | r(Δlogπ) | State RMSE(P) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| R1-R4 | 72 | +0.0483 | -0.471 | -0.501 | 0.330 | 0.1562 |
| R5-R8 | 72 | +0.0003 | -0.014 | -0.158 | 0.058 | 0.3285 |
| R9-R12 | 6 | +0.0333 | -0.277 | -0.180 | -0.102 | 0.3423 |
