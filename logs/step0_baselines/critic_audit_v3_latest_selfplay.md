# Forked Critic Audit Report (Dart Placement ΔP(win))

- **Timestamp (UTC):** `2026-12-23T01:35:48Z` | **Elapsed:** `85.7s`
- **Checkpoint:** `spatial_latest` (`upd=6200`, `tag=v4_spatial`, `obs_dim=994`)
- **Sim Provenance:** `sim_hash=31154f9a6196879e...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.1-truth-gate` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Audit Setup:** `states=250` | `R=20` | `total_forks=10,000` | `opp=SelfPlay` | `pair_mode=top1_vs_random` | `rounds=R1-R12` | `gamma=0.9997` | `gae_lambda=0.95`
- **Empirical ΔP(win) Spread:** mean=`+0.0211` | mean|ΔP|=`0.1147` | mean paired SE=`0.1191` | noise-ceiling `r_max=0.512` | avg spot dist=`314.0px`

## Signal Alignment vs True Empirical ΔP(win)

| Signal | Pearson r | Disatt. r | Spearman ρ | Sign Acc (|ΔP|≥0.05) [95% CI] | Sign Acc (|ΔP|≥0.10) | Sign Acc (≥2·SE) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| `delta_V_1` | -0.047 | -0.091 | -0.035 | **48.8%** [42.1-55.6] (n=207) | 47.2% (n=142) | 35.4% (n=24) |
| `delta_Q_1` | -0.047 | -0.091 | -0.035 | **48.8%** [42.1-55.6] (n=207) | 47.2% (n=142) | 35.4% (n=24) |
| `delta_V_5` | -0.141 | -0.276 | -0.157 | **43.2%** [36.7-50.0] (n=207) | 39.1% (n=142) | 27.1% (n=24) |
| `delta_Q_5` | -0.141 | -0.276 | -0.157 | **43.2%** [36.7-50.0] (n=207) | 39.1% (n=142) | 27.1% (n=24) |
| `delta_V_20` | -0.099 | -0.194 | -0.122 | **41.5%** [35.0-48.4] (n=207) | 38.7% (n=142) | 25.0% (n=24) |
| `delta_Q_20` | -0.099 | -0.194 | -0.122 | **41.5%** [35.0-48.4] (n=207) | 38.7% (n=142) | 25.0% (n=24) |
| `delta_A_GAE` | -0.075 | -0.147 | -0.123 | **43.5%** [36.9-50.3] (n=207) | 38.0% (n=142) | 25.0% (n=24) |
| `delta_logpi` | 0.169 | 0.329 | 0.149 | **56.5%** [49.7-63.1] (n=207) | 57.0% (n=142) | 70.8% (n=24) |

## Critic Value Calibration (`V(s)` vs Empirical `P(win)` & Discounted Return `G`)

| Metric | Value |
| :--- | ---: |
| State-level Brier Score (`P_hat(V)` vs `P_emp`) | `0.0714` |
| Rollout-level Brier Score (`P_hat(V)` vs `y ∈ {0,0.5,1}`) | `0.2543` |
| State-level RMSE (`P_hat(V)` vs `P_emp`) | `0.2673` |
| State-level ECE (10-bin) | `0.1125` |
| Post-Step-1 Brier / ECE (2M arms) | `0.0678` / `0.0734` |
| `V(s)` vs `P_emp` Pearson r / Spearman ρ | `0.046` / `-0.051` |
| `V(s)` vs Discounted Return `G` RMSE / Bias | `4.861` / `+1.902` |
| Mean `V(s)` / Mean Empirical `P(win)` | `+0.112` / `39.7%` |

## Breakdown by Round Bucket

| Bucket | States | Mean ΔP(win) | r(ΔV₁) | r(ΔA_GAE) | r(Δlogπ) | State RMSE(P) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| R1-R4 | 120 | +0.0092 | -0.025 | -0.020 | 0.245 | 0.1606 |
| R5-R8 | 120 | +0.0348 | -0.064 | -0.129 | 0.068 | 0.3281 |
| R9-R12 | 10 | -0.0000 | 0.122 | -0.315 | 0.189 | 0.4289 |
