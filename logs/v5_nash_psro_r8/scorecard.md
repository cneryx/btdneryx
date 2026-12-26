# Nash-Weighted Population PSRO Scorecard

- **Timestamp (UTC):** `2026-12-26T00:36:55Z`
- **Arch:** `v5` | **Dry-Run:** `False`
- **sim_hash:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | **mask_version:** `v5-mask-2026.5-tgt1.5s-ace2s-24sends`
- **Training Config:** `generations=4`, `updates_per_gen=1000`, `seeds=[101, 202]`, `rollout_steps=256`, `gae_lambda=0.998`, `search_every=0` (strict), `enable_reserve=False`, `enable_multi_wait=True`
- **Held-Out Canary (`baked_W`):** `checkpoints_step0/v4_bc_weighted_baked.pt` (strictly benchmark-only, NEVER in training pools)

## Generation 1

- **Payoff Cache:** `13 hits / 0 misses` | **Nash Solver:** `simplex_lp` | **Exploitability:** `0.000000` | **Exported:** `logs\v5_nash_psro_r8\payoff_gen1.json`

| Strategy | Role | Gen | Nash Weight | EV vs Nash |
|---|---|---:|---:|---:|
| `v5_3b_search` | anchor | 0 | 0.00% | 33.00% |
| `v5_3c_sparring` | anchor | 0 | 100.00% | 50.00% |
| `v5_multiwait` | anchor | 0 | 0.00% | 30.63% |

### Fresh 85.2M Exploiters vs Population Nash Mixture

| Exploiter | Init Basin | Mix WR% | 95% CI | Worst Member WR% | upd_to_90% | Gate (<=75%) | Stretch (<=65%) | Admitted (>55%) |
|---|---|---:|---|---:|---:|:---:|:---:|:---:|
| `exp_g1_self` | `v5_psro_g1_s1` | 89.50% | n/a | 93.25% (`v5_multiwait`) | None | False | False | True |
| `exp_g1_cross` | `v5_3b_search` | 43.75% | n/a | 70.00% (`v5_multiwait`) | None | True | True | False |

## Generation 2

- **Payoff Cache:** `43 hits / 0 misses` | **Nash Solver:** `simplex_lp` | **Exploitability:** `0.000000` | **Exported:** `logs\v5_nash_psro_r8\payoff_gen2.json`

| Strategy | Role | Gen | Nash Weight | EV vs Nash |
|---|---|---:|---:|---:|
| `v5_3b_search` | anchor | 0 | 0.00% | 10.38% |
| `v5_3c_sparring` | anchor | 0 | 0.00% | 12.88% |
| `v5_multiwait` | anchor | 0 | 0.00% | 6.75% |
| `v5_psro_g1_s1` | main | 1 | 0.00% | 10.50% |
| `v5_psro_g1_s2` | main | 1 | 0.00% | 10.25% |
| `exp_g1_self` | exploiter_self | 1 | 100.00% | 50.00% |

### Fresh 85.2M Exploiters vs Population Nash Mixture

| Exploiter | Init Basin | Mix WR% | 95% CI | Worst Member WR% | upd_to_90% | Gate (<=75%) | Stretch (<=65%) | Admitted (>55%) |
|---|---|---:|---|---:|---:|:---:|:---:|:---:|
| `exp_g2_self` | `v5_psro_g2_s1` | 77.62% | n/a | 92.25% (`v5_multiwait`) | 310 | False | False | True |
| `exp_g2_cross` | `v5_3b_search` | 98.50% | n/a | 98.50% (`v5_psro_g2_s1`) | 290 | False | False | True |

## Generation 3

- **Payoff Cache:** `90 hits / 21 misses` | **Nash Solver:** `simplex_lp` | **Exploitability:** `0.000000` | **Exported:** `logs\v5_nash_psro_r8\payoff_gen3.json`

| Strategy | Role | Gen | Nash Weight | EV vs Nash |
|---|---|---:|---:|---:|
| `v5_3b_search` | anchor | 0 | 0.00% | 40.37% |
| `v5_3c_sparring` | anchor | 0 | 0.00% | 20.47% |
| `v5_multiwait` | anchor | 0 | 0.00% | 46.69% |
| `v5_psro_g1_s1` | main | 1 | 0.00% | 12.23% |
| `v5_psro_g1_s2` | main | 1 | 0.00% | 27.18% |
| `exp_g1_self` | exploiter_self | 1 | 16.36% | 50.00% |
| `v5_psro_g2_s1` | main | 2 | 0.00% | 22.18% |
| `v5_psro_g2_s2` | main | 2 | 0.00% | 37.85% |
| `exp_g2_self` | exploiter_self | 2 | 26.77% | 50.00% |
| `exp_g2_cross` | exploiter_cross | 2 | 56.88% | 50.00% |

### Fresh 85.2M Exploiters vs Population Nash Mixture

| Exploiter | Init Basin | Mix WR% | 95% CI | Worst Member WR% | upd_to_90% | Gate (<=75%) | Stretch (<=65%) | Admitted (>55%) |
|---|---|---:|---|---:|---:|:---:|:---:|:---:|
| `exp_g3_self` | `v5_psro_g3_s1` | 76.25% | n/a | 91.75% (`v5_3c_sparring`) | None | False | False | True |
| `exp_g3_cross` | `v5_3b_search` | 27.00% | n/a | 67.50% (`v5_multiwait`) | None | True | True | False |

- **Pruned (max_size=12):** `['v5_psro_g1_s1']`

## Generation 4

- **Payoff Cache:** `132 hits / 25 misses` | **Nash Solver:** `simplex_lp` | **Exploitability:** `0.000000` | **Exported:** `logs\v5_nash_psro_r8\payoff_gen4.json`

| Strategy | Role | Gen | Nash Weight | EV vs Nash |
|---|---|---:|---:|---:|
| `v5_3b_search` | anchor | 0 | 0.00% | 13.25% |
| `v5_3c_sparring` | anchor | 0 | 0.00% | 8.25% |
| `v5_multiwait` | anchor | 0 | 0.00% | 10.25% |
| `v5_psro_g1_s2` | main | 1 | 0.00% | 12.38% |
| `exp_g1_self` | exploiter_self | 1 | 0.00% | 17.12% |
| `v5_psro_g2_s1` | main | 2 | 0.00% | 24.25% |
| `v5_psro_g2_s2` | main | 2 | 0.00% | 22.62% |
| `exp_g2_self` | exploiter_self | 2 | 0.00% | 29.38% |
| `exp_g2_cross` | exploiter_cross | 2 | 0.00% | 11.88% |
| `v5_psro_g3_s1` | main | 3 | 0.00% | 23.75% |
| `v5_psro_g3_s2` | main | 3 | 0.00% | 27.00% |
| `exp_g3_self` | exploiter_self | 3 | 100.00% | 50.00% |

### Fresh 85.2M Exploiters vs Population Nash Mixture

| Exploiter | Init Basin | Mix WR% | 95% CI | Worst Member WR% | upd_to_90% | Gate (<=75%) | Stretch (<=65%) | Admitted (>55%) |
|---|---|---:|---|---:|---:|:---:|:---:|:---:|
| `exp_g4_self` | `v5_psro_g4_s1` | 76.62% | n/a | 87.62% (`v5_psro_g2_s1`) | None | False | False | True |
| `exp_g4_cross` | `v5_psro_g4_s2` | 74.25% | n/a | 86.88% (`exp_g2_cross`) | 20 | True | False | True |

- **Pruned (max_size=12):** `['v5_psro_g1_s2', 'exp_g1_self', 'v5_psro_g2_s1', 'v5_psro_g2_s2']`

## Final Population

| Strategy | Role | Anchor | Gen |
|---|---|:---:|---:|
| `v5_3b_search` | anchor | True | 0 |
| `v5_3c_sparring` | anchor | True | 0 |
| `v5_multiwait` | anchor | True | 0 |
| `exp_g2_self` | exploiter_self | False | 2 |
| `exp_g2_cross` | exploiter_cross | False | 2 |
| `v5_psro_g3_s1` | main | False | 3 |
| `v5_psro_g3_s2` | main | False | 3 |
| `exp_g3_self` | exploiter_self | False | 3 |
| `v5_psro_g4_s1` | main | False | 4 |
| `v5_psro_g4_s2` | main | False | 4 |
| `exp_g4_self` | exploiter_self | False | 4 |
| `exp_g4_cross` | exploiter_cross | False | 4 |
