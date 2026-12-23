# v4_champ_v3 vs v4_champ_v2 Ace-Churn & Hold-Time Ablation

- **v3**: `checkpoints_gate4/v4_champ_v3/spatial_latest.pt`
- **v2**: `checkpoints_gate4/v4_champ_v2/spatial_latest.pt`
- **sim_hash**: `c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228` | **games/cond**: `400` (mirror-balanced) | **sim2real**: `True`

## Win Rate Summary

| Condition | v3 WR% [95% CI] | W-D-L | P0 / P1 WR% (Skew) | Avg R | v3 Aces P/S | v2 Aces P/S | v3 Farms P/S | v2 Farms P/S |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline_stochastic` | **81.6%** [77.5%, 85.1%] | 326-1-73 | 79.2% / 84.0% (-4.8pp) | 14.45 | 6.81 / 4.96 | 7.71 / 7.40 | 3.02 / 3.02 | 5.38 / 5.35 |

## Per-Player Tower Upgrades & Hold-Time Distributions

| Condition | Player | UpgFarmP1 | UpgAceP1 / P2 | Sold Aces (n) | Ace <0.5s | Ace <1.0s | Ace <2.0s | Ace <5.0s | Ace Med(s) | Sold Farms (n) | Farm <1.0s | Farm <5.0s | Farm Med(s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline_stochastic` | **v3** | 0.00 | 0.49 / 0.04 | 1984 | 7 (0.4%) | 18 (0.9%) | 31 (1.6%) | 51 (2.6%) | 76.65 | 1206 | 2 (0.2%) | 4 (0.3%) | 88.80 |
| `baseline_stochastic` | **v2** | 0.00 | 0.29 / 1.10 | 2959 | 1465 (49.5%) | 2101 (71.0%) | 2365 (79.9%) | 2582 (87.3%) | 0.60 | 2141 | 69 (3.2%) | 287 (13.4%) | 50.40 |
