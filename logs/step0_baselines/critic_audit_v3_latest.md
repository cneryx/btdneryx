# Forked Critic Audit Report (Dart Placement ΔP(win))

- **Timestamp (UTC):** `2026-12-23T01:33:09Z` | **Elapsed:** `84.6s`
- **Checkpoint:** `spatial_latest` (`upd=6200`, `tag=v4_spatial`, `obs_dim=994`)
- **Sim Provenance:** `sim_hash=31154f9a6196879e...` | `SIM_PHYSICS_VERSION=btdb-sim-v2026.1-truth-gate` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Audit Setup:** `states=250` | `R=20` | `total_forks=10,000` | `opp=ProFarm` | `pair_mode=top1_vs_random` | `rounds=R1-R12` | `gamma=0.9997` | `gae_lambda=0.95`
- **Empirical ΔP(win) Spread:** mean=`+0.0000` | mean|ΔP|=`0.0000` | mean paired SE=`0.0000` | noise-ceiling `r_max=n/a` | avg spot dist=`314.2px`

## Signal Alignment vs True Empirical ΔP(win)

| Signal | Pearson r | Disatt. r | Spearman ρ | Sign Acc (|ΔP|≥0.05) [95% CI] | Sign Acc (|ΔP|≥0.10) | Sign Acc (≥2·SE) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| `delta_V_1` | n/a | n/a | n/a | n/a (0) | n/a (0) | n/a (0) |
| `delta_Q_1` | n/a | n/a | n/a | n/a (0) | n/a (0) | n/a (0) |
| `delta_V_5` | n/a | n/a | n/a | n/a (0) | n/a (0) | n/a (0) |
| `delta_Q_5` | n/a | n/a | n/a | n/a (0) | n/a (0) | n/a (0) |
| `delta_V_20` | n/a | n/a | n/a | n/a (0) | n/a (0) | n/a (0) |
| `delta_Q_20` | n/a | n/a | n/a | n/a (0) | n/a (0) | n/a (0) |
| `delta_A_GAE` | n/a | n/a | n/a | n/a (0) | n/a (0) | n/a (0) |
| `delta_logpi` | n/a | n/a | n/a | n/a (0) | n/a (0) | n/a (0) |

## Critic Value Calibration (`V(s)` vs Empirical `P(win)` & Discounted Return `G`)

| Metric | Value |
| :--- | ---: |
| State-level Brier Score (`P_hat(V)` vs `P_emp`) | `0.0245` |
| Rollout-level Brier Score (`P_hat(V)` vs `y ∈ {0,0.5,1}`) | `0.0245` |
| State-level RMSE (`P_hat(V)` vs `P_emp`) | `0.1565` |
| State-level ECE (10-bin) | `0.1112` |
| Post-Step-1 Brier / ECE (2M arms) | `0.0192` / `0.1001` |
| `V(s)` vs `P_emp` Pearson r / Spearman ρ | `n/a` / `n/a` |
| `V(s)` vs Discounted Return `G` RMSE / Bias | `2.103` / `+0.727` |
| Mean `V(s)` / Mean Empirical `P(win)` | `-7.777` / `0.0%` |

## Breakdown by Round Bucket

| Bucket | States | Mean ΔP(win) | r(ΔV₁) | r(ΔA_GAE) | r(Δlogπ) | State RMSE(P) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| R1-R4 | 120 | +0.0000 | n/a | n/a | n/a | 0.2149 |
| R5-R8 | 120 | +0.0000 | n/a | n/a | n/a | 0.0682 |
| R9-R12 | 10 | +0.0000 | n/a | n/a | n/a | 0.0507 |
