# Nash-Weighted Population PSRO Scorecard

- **Timestamp (UTC):** `2026-12-25T20:53:26Z`
- **Arch:** `v5` | **Dry-Run:** `False`
- **sim_hash:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | **mask_version:** `v4-mask-2026.5-ace2s-24sends`
- **Training Config:** `generations=2`, `updates_per_gen=1000`, `seeds=[101, 202]`, `rollout_steps=256`, `gae_lambda=0.998`, `search_every=0` (strict), `enable_reserve=False`, `enable_multi_wait=True`
- **Held-Out Canary (`baked_W`):** `checkpoints_step0/v4_bc_weighted_baked.pt` (strictly benchmark-only, NEVER in training pools)

## Generation 1

- **Payoff Cache:** `6 hits / 7 misses` | **Nash Solver:** `simplex_lp` | **Exploitability:** `0.000000` | **Exported:** `logs\v5_nash_psro_r8\payoff_gen1.json`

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

- **Payoff Cache:** `30 hits / 13 misses` | **Nash Solver:** `simplex_lp` | **Exploitability:** `0.000000` | **Exported:** `logs\v5_nash_psro_r8\payoff_gen2.json`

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

## Final Population

| Strategy | Role | Anchor | Gen |
|---|---|:---:|---:|
| `v5_3b_search` | anchor | True | 0 |
| `v5_3c_sparring` | anchor | True | 0 |
| `v5_multiwait` | anchor | True | 0 |
| `v5_psro_g1_s1` | main | False | 1 |
| `v5_psro_g1_s2` | main | False | 1 |
| `exp_g1_self` | exploiter_self | False | 1 |
| `v5_psro_g2_s1` | main | False | 2 |
| `v5_psro_g2_s2` | main | False | 2 |
| `exp_g2_self` | exploiter_self | False | 2 |
| `exp_g2_cross` | exploiter_cross | False | 2 |
