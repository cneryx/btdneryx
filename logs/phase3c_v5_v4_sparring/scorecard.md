# Phase 3C: V5 Semi-MDP (`Multi-Wait`) + Inline Gumbel CRN Search + 25% `v2026.4` Forks + Mature V4 Sparring Scorecard

- **Timestamp (UTC):** `2026-12-24T18:22:15Z` | **Eval Wall:** `117.6s`
- **Provenance:** `sim_hash=f27207811e27c047313f4a43ca43daf1e2b7b95996af71b18ce0527c1ccd1abc` | `version=btdb-sim-v2026.4-parity`
- **Training Config:** init from `checkpoints_phase3b/v5_mw_search_fork25/latest.pt`, `oracle_ptr`, `Multi-Wait (1/4/12)`, `disable_reserve=True`, `sim2real=True`, `shaping=0.0`, `gamma=1.0`, `gae_lambda=0.995`, `lr=2.5e-4->3e-5` (cosine), `ent=0.0025->0.0004`, `sub_ent=0.05`, `N=1024` (`N_v5=640` `mode=23` + `N_v4=384` `mode=0` mixed V4 sparring), `v4_pfsp_ema_alpha=0.005`, `fork_prob=0.25` (`offside_v2026_4_r16_28_train.btdbarch`, burnin=`8`), inline Gumbel CRN search `every=5, H=64`.
- **Pools (Zero `baked_W` in training):** V5 pool `['v5_wait1.pt', 'v5_multiwait.pt', 'v5_3b_search.pt']` (`cycle_updates=250`, `pfsp=nash`); Frozen V4 sparring pool `['v4_macro_v1.pt', 'exp_macro.pt', 'c2_a_lam095.pt', 'c3_t256_fork25.pt', 'c3_post_e1_self_t256.pt', 'c3_post_e2_cross_t256.pt']`.
- **Eval Protocol:** `200` fresh unused matched seeds (`100501..100700`), native `T=1.0`, `sim2real=True`, paired-by-seed bootstrap 95% CIs (`5000` resamples).

## Training Summary

| Model | Updates | Wall (s) | Env Game Ticks | Awake Decisions | Mean Horizon (s) | Mean dt/dec | Search Calls (mean s / Q_spread) | Final Wait(1/4/12)% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `v5_3c_sparring` | 463 | 3002.7 | 856,453,416 | 72,743,504 | **88.7s** (last 90.7s) | 2.30 | 92 (0.57s / 0.1183) | 19.6/14.4/14.4% |

### Final Training V4-PFSP Sparring Stats

| V4 Opponent | Sparring Games | Final EMA WR% | Cum WR% | Final PFSP Weight% |
| :--- | ---: | ---: | ---: | ---: |
| `exp_macro` | 9,659 | 94.02% | 80.84% | 16.7% |
| `v4_macro_v1` | 10,275 | 83.68% | 73.16% | 16.7% |
| `c3_t256_fork25` | 13,811 | 86.82% | 63.94% | 16.7% |
| `c2_a_lam095` | 12,876 | 90.01% | 69.03% | 16.7% |
| `c3_post_e1_self_t256` | 8,165 | 85.56% | 86.04% | 16.7% |
| `c3_post_e2_cross_t256` | 9,105 | 96.16% | 84.65% | 16.7% |

## 1. Cross-Architecture H2H vs. Mature V4 Champions (`400` Mirrored Games/Cell, R1-Start)

| Matchup | W-D-L | (W+0.5D)/N [95% Boot CI] | UpgFP1/g | Max 2-0+/g | Max 3-0+/g | SMFC/g | GZ/g | AvgR | R20+% | R25+% | Wait(1/4/12)% |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `v5_3c` vs `v4_macro_v1` (P0=89.5%, P1=91.0%) [3B=7.25%, +83.00pp] | 361-0-39 | **90.25%** [87.2%, 93.0%] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 11.07 |  0.0% |  0.0% | 8.4/14.9/14.2% |
| `v5_3c` vs `exp_macro` (P0=99.0%, P1=99.5%) | 397-0-3 | **99.25%** [98.2%, 100.0%] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 10.77 |  0.0% |  0.0% | 9.4/15.7/14.9% |
| `v5_3c` vs `c2_a_lam095` (P0=98.0%, P1=100.0%) [3B=1.62%, +97.38pp] | 396-0-4 | **99.00%** [98.0%, 99.8%] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 10.86 |  0.0% |  0.0% | 9.2/15.9/15.3% |
| `v5_3c` vs `c3_t256_fork25` (P0=98.5%, P1=100.0%) [3B=0.75%, +98.50pp] | 397-0-3 | **99.25%** [98.2%, 100.0%] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 10.99 |  0.0% |  0.0% | 9.0/15.9/15.3% |
| `v5_3c` vs `baked_W (bench)` (P0=95.5%, P1=95.5%) [3B=87.25%, +8.25pp] | 382-0-18 | **95.50%** [93.5%, 97.2%] | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 13.34 |  0.0% |  0.0% | 2.5/14.9/19.8% |
| **`v5_3c` Pooled vs 4 Mature V4 (ex-`baked_W`, 1600g)** | 1551-0-49 | **96.94%** [96.1%, 97.8%] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 10.92 |  0.0% |  0.0% | 9.0/15.6/14.9% |
| **`v5_3c` Pooled vs All 5 V4 (2000g)** | 1933-0-67 | **96.65%** [95.8%, 97.5%] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 11.41 |  0.0% |  0.0% | 7.8/15.5/15.8% |

## 2. 10-Bot Gauntlet (`200` Fresh Seeds/Bot = `2,000` Games)

| Matchup | W-D-L | (W+0.5D)/N [95% Boot CI] | UpgFP1/g | Max 2-0+/g | Max 3-0+/g | SMFC/g | GZ/g | AvgR | R20+% | R25+% | Wait(1/4/12)% |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `v5_3c` vs `Grandmaster` | 191-0-9 | **95.50%** [92.5%, 98.0%] | 0.01 | 0.01 | 0.00 | 0.00 | 0.00 | 12.90 |  0.0% |  0.0% | 1.6/13.2/21.0% |
| `v5_3c` vs `GreedyBot` | 198-0-2 | **99.00%** [97.5%, 100.0%] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 12.98 |  0.0% |  0.0% | 1.6/13.5/21.8% |
| `v5_3c` vs `ProFarm` | 200-0-0 | **100.00%** [100.0%, 100.0%] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 13.00 |  0.0% |  0.0% | 1.5/11.4/26.0% |
| `v5_3c` vs `FarmAllOut` | 198-0-2 | **99.00%** [97.5%, 100.0%] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 12.99 |  0.0% |  0.0% | 1.8/12.3/26.2% |
| `v5_3c` vs `NFM` | 186-0-14 | **93.00%** [89.5%, 96.5%] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 11.17 |  0.0% |  0.0% | 16.4/20.6/12.3% |
| `v5_3c` vs `HFI` | 198-0-2 | **99.00%** [97.5%, 100.0%] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 11.01 |  0.0% |  0.0% | 12.6/20.0/11.1% |
| `v5_3c` vs `NFI` | 193-0-7 | **96.50%** [94.0%, 99.0%] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 11.10 |  0.0% |  0.0% | 16.1/20.2/12.1% |
| `v5_3c` vs `TFW` | 200-0-0 | **100.00%** [100.0%, 100.0%] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 11.01 |  0.0% |  0.0% | 15.8/19.8/14.0% |
| `v5_3c` vs `CBM` | 196-0-4 | **98.00%** [96.0%, 99.5%] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 10.96 |  0.0% |  0.0% | 12.9/17.3/12.3% |
| `v5_3c` vs `NIV` | 193-0-7 | **96.50%** [94.0%, 99.0%] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 11.41 |  0.0% |  0.0% | 15.5/19.5/11.9% |
| **`v5_3c` Pooled 10-Bot (2000g) [3B=94.78%, +2.87pp]** | 1953-0-47 | **97.65%** [97.0%, 98.2%] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 11.85 |  0.0% |  0.0% | 11.2/17.6/15.6% |

## 3. V5 Progression H2H (`400` Mirrored Games/Cell, R1-Start)

| Matchup | W-D-L | (W+0.5D)/N [95% Boot CI] | UpgFP1/g | Max 2-0+/g | Max 3-0+/g | SMFC/g | GZ/g | AvgR | R20+% | R25+% | Wait(1/4/12)% |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `v5_3c` vs `v5_3b_search` (P0=72.5%, P1=70.2%) | 284-3-113 | **71.38%** [67.2%, 75.4%] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 13.12 |  0.0% |  0.0% | 46.1/10.7/8.1% |
| `v5_3c` vs `v5_multiwait` (P0=77.0%, P1=69.0%) | 292-0-108 | **73.00%** [68.5%, 77.2%] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 12.96 |  0.0% |  0.0% | 44.9/10.8/8.8% |

## 4. Held-Out Episode-Split `R16-R28` Fork Eval (`data/fork_archives/offside_v2026_4_r16_28_eval.btdbarch`, `400` Mirrored Games/Cell)

- **Strata:** `{'R16-18': 50, 'R19-21': 50, 'R22-24': 50, 'R25-28': 50}` | **Unique Held-Out Episodes:** `99` | `max_ticks=36000`

| Matchup | W-D-L | (W+0.5D)/N [95% Boot CI] | UpgFP1/g | Max 2-0+/g | Max 3-0+/g | SMFC/g | GZ/g | AvgR | R20+% | R25+% | Wait(1/4/12)% |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `v5_3c` vs `v5_3b_search` [FORK] (P0=72.0%, P1=67.0%) | 278-0-122 | **69.50%** [65.0%, 73.8%] | 0.01 | 2.23 | 0.74 | 1.08 | 0.08 | 21.73 | 64.2% | 28.8% | 1.8/15.8/1.2% |
| `v5_3c` vs `c3_t256_fork25` [FORK] (P0=54.2%, P1=49.0%) [3B=33.00%, +18.62pp] | 206-1-193 | **51.62%** [46.1%, 57.1%] | 0.01 | 2.23 | 0.74 | 3.11 | 0.36 | 24.36 | 70.2% | 52.0% | 12.9/19.3/1.4% |

## 5. Fresh `G1` Exploitability Probe (`exp_v4_vs_v5_3c`, `400` Mirrored Games, R1-Start)

- **Exploiter Training:** `650` updates (`N=512, T=128`, seed=`10301`, wall=`925.3s`), initialized from `checkpoints_phase2_c3/c3_t256_fork25/spatial_latest.pt`, trained strictly against frozen `v5_3c_sparring` via `step_mixed_v4_v5_into_bf16`.
- **Honest `G1` Score (V5 `v5_3c` vs `exp_v4_vs_v5_3c`):** `0-0-400` = **0.00%** [0.0%, 0.0%] (P0=0.0%, P1=0.0%).
- **Exploiter Score (`exp_v4_vs_v5_3c` vs `v5_3c`):** `400-0-0` = **100.00%** [100.0%, 100.0%].

| Matchup | W-D-L | (W+0.5D)/N [95% Boot CI] | UpgFP1/g | Max 2-0+/g | Max 3-0+/g | SMFC/g | GZ/g | AvgR | R20+% | R25+% | Wait(1/4/12)% |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `v5_3c` vs `exp_v4_vs_v5_3c` (P0=0.0%, P1=0.0%) | 0-0-400 | ** 0.00%** [ 0.0%,  0.0%] | 0.09 | 0.00 | 0.00 | 0.00 | 0.00 | 10.92 |  0.0% |  0.0% | 4.0/13.1/14.9% |

### Terminal Round Histogram (`v5_3c` vs `exp_v4_vs_v5_3c`, `400` Games)

| Round Bucket | Games | % of Games | `exp_v4` Wins | `v5_3c` Wins |
| :--- | ---: | ---: | ---: | ---: |
| R1-10 | 49 | 12.2% | 49 | 0 |
| R11 | 334 | 83.5% | 334 | 0 |
| R12 | 17 | 4.2% | 17 | 0 |
| R13 | 0 | 0.0% | 0 | 0 |
| R14-15 | 0 | 0.0% | 0 | 0 |
| R16-19 | 0 | 0.0% | 0 | 0 |
| R20-24 | 0 | 0.0% | 0 | 0 |
| R25+ | 0 | 0.0% | 0 | 0 |

### Top Exploiter Bloon Sends (`exp_v4_vs_v5_3c`, `400` Games)

| Send Action | Total Sends | Sends / Game |
| :--- | ---: | ---: |
| `SendSpacedLeads` | 4,580 | 11.45 |
| `SendGroupedZebras` | 1,248 | 3.12 |
| `SendSpacedBlacks` | 7 | 0.02 |
| `SendSpacedPinks` | 5 | 0.01 |
