# Forked Critic Audit Report (Dart Placement ΔP(win))

- **Timestamp (UTC):** `2026-12-23T17:20:51Z` | **Elapsed:** `61.7s`
- **Checkpoint:** `spatial_latest` (`upd=700`, `tag=v4_spatial`, `critic=separate_gru/bce`, `obs_dim=994`)
- **Sim Provenance:** `sim_hash=c582b611306ca3bf...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.3-gate0-frozen` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Audit Setup:** `states=120` (`unique_states=120/120`) | `R=64` | `total_forks=15,360` | `opp=SelfPlay` | `pair_mode=top1_vs_sample` | `rounds=R1-R12` | `gamma=0.9997` | `gae_lambda=0.95`
- **Empirical ΔP(win) Spread:** mean=`-0.0107` | mean|ΔP|=`0.0917` | mean paired SE=`0.1020` | noise-ceiling `r_max=0.417` | avg spot dist=`50.0px`

## Signal Alignment vs True Empirical ΔP(win)

| Signal | Pearson r | Disatt. r | Spearman ρ | Sign Acc (|ΔP|≥0.05) [95% CI] | Sign Acc (|ΔP|≥0.10) | Sign Acc (≥2·SE) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| `delta_V_1` | 0.153 | 0.368 | -0.052 | **47.1%** [36.8-57.6] (n=85) | 47.4% (n=39) | 72.2% (n=9) |
| `delta_Q_1` | 0.154 | 0.368 | -0.052 | **47.1%** [36.8-57.6] (n=85) | 47.4% (n=39) | 72.2% (n=9) |
| `delta_V_5` | 0.244 | 0.584 | 0.143 | **55.3%** [44.7-65.4] (n=85) | 61.5% (n=39) | 77.8% (n=9) |
| `delta_Q_5` | 0.243 | 0.584 | 0.143 | **55.3%** [44.7-65.4] (n=85) | 61.5% (n=39) | 77.8% (n=9) |
| `delta_V_20` | 0.088 | 0.211 | 0.061 | **52.4%** [41.9-62.6] (n=85) | 66.7% (n=39) | 72.2% (n=9) |
| `delta_Q_20` | 0.088 | 0.211 | 0.061 | **52.4%** [41.9-62.6] (n=85) | 66.7% (n=39) | 72.2% (n=9) |
| `delta_A_GAE` | 0.197 | 0.473 | 0.066 | **51.2%** [40.7-61.5] (n=85) | 57.7% (n=39) | 66.7% (n=9) |
| `delta_logpi` | -0.122 | -0.292 | -0.136 | **44.7%** [34.6-55.3] (n=85) | 43.6% (n=39) | 33.3% (n=9) |

## Critic Value Calibration (`V(s)` vs Empirical `P(win)` & Discounted Return `G`)

| Metric | Value |
| :--- | ---: |
| State-level Brier Score (`P_hat(V)` vs `P_emp`) | `0.0423` |
| Rollout-level Brier Score (`P_hat(V)` vs `y ∈ {0,0.5,1}`) | `0.2375` |
| State-level RMSE (`P_hat(V)` vs `P_emp`) | `0.2056` |
| State-level ECE (10-bin) | `0.1333` |
| Post-Step-1 Brier / ECE (2M arms) | `0.0389` / `0.1148` |
| `V(s)` vs `P_emp` Pearson r / Spearman ρ | `0.696` / `0.633` |
| `V(s)` vs Discounted Return `G` RMSE / Bias | `0.191` / `+0.123` |
| Mean `V(s)` / Mean Empirical `P(win)` | `+0.539` / `40.7%` |

## Breakdown by Round Bucket

| Bucket | States | Mean ΔP(win) | r(ΔV₁) | r(ΔA_GAE) | r(Δlogπ) | State RMSE(P) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| R1-R4 | 42 | -0.0041 | 0.214 | 0.239 | -0.227 | 0.1841 |
| R5-R8 | 42 | -0.0048 | 0.253 | 0.135 | -0.169 | 0.2645 |
| R9-R12 | 36 | -0.0252 | 0.041 | 0.394 | 0.146 | 0.1402 |
