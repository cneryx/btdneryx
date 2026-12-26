# Nash-Weighted Population PSRO Scorecard

- **Timestamp (UTC):** `2026-12-26T11:21:35Z`
- **Arch:** `v5` | **Dry-Run:** `False`
- **sim_hash:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | **mask_version:** `v5-mask-2026.5-tgt1.5s-ace2s-24sends`
- **Training Config:** `generations=2`, `updates_per_gen=1000`, `seeds=[1401, 1402]`, `rollout_steps=256`, `gae_lambda=0.998`, `search_every=0` (strict), `enable_reserve=False`, `enable_multi_wait=True`
- **Held-Out Canary (`baked_W`):** `checkpoints_step0/v4_bc_weighted_baked.pt` (strictly benchmark-only, NEVER in training pools)

## Generation 1

- **Payoff Cache:** `15 hits / 28 misses` | **Nash Solver:** `qre_tau0.05` | **Exploitability:** `0.000207` | **Exported:** `logs\r11_qre_psro\payoff_gen1.json`

| Strategy | Role | Gen | Nash Weight | EV vs Nash |
|---|---|---:|---:|---:|
| `exp_g4_self` | anchor | 0 | 0.01% | 4.52% |
| `v3_s1_u300` | anchor | 0 | 99.96% | 50.02% |
| `v5_psro_g4_s1` | anchor | 0 | 0.01% | 3.52% |
| `v5_psro_g4_s2` | anchor | 0 | 0.01% | 2.77% |
| `v5_randlock_anchor` | anchor | 0 | 0.01% | 4.01% |
| `dfa_ref` | fixed_bot_anchor | 0 | 0.01% | 1.54% |

### Fresh 85.2M Exploiters vs Population Nash Mixture

| Exploiter | Init Basin | Mix WR% | 95% CI | Worst Member WR% | upd_to_90% | Gate (<=75%) | Stretch (<=65%) | Admitted (>55%) |
|---|---|---:|---|---:|---:|:---:|:---:|:---:|
| `exp_g1_self` | `v5_psro_g1_s1` | 98.99% | n/a | 100.00% (`v5_psro_g4_s1`) | 1 | False | False | True |
| `exp_g1_cross` | `v3_s1_u300` | 99.52% | n/a | 100.00% (`v5_psro_g4_s1`) | 180 | False | False | True |

## Generation 2

- **Payoff Cache:** `90 hits / 21 misses` | **Nash Solver:** `qre_tau0.05` | **Exploitability:** `0.011149` | **Exported:** `logs\r11_qre_psro\payoff_gen2.json`

| Strategy | Role | Gen | Nash Weight | EV vs Nash |
|---|---|---:|---:|---:|
| `exp_g4_self` | anchor | 0 | 0.01% | 3.10% |
| `v3_s1_u300` | anchor | 0 | 0.05% | 13.72% |
| `v5_psro_g4_s1` | anchor | 0 | 0.01% | 2.90% |
| `v5_psro_g4_s2` | anchor | 0 | 0.01% | 3.41% |
| `v5_randlock_anchor` | anchor | 0 | 0.00% | 1.38% |
| `dfa_ref` | fixed_bot_anchor | 0 | 0.38% | 23.65% |
| `v5_psro_g1_s1` | main | 1 | 0.01% | 6.66% |
| `v5_psro_g1_s2` | main | 1 | 7.91% | 38.87% |
| `exp_g1_self` | exploiter_self | 1 | 0.01% | 7.48% |
| `exp_g1_cross` | exploiter_cross | 1 | 91.61% | 51.11% |

### Fresh 85.2M Exploiters vs Population Nash Mixture

| Exploiter | Init Basin | Mix WR% | 95% CI | Worst Member WR% | upd_to_90% | Gate (<=75%) | Stretch (<=65%) | Admitted (>55%) |
|---|---|---:|---|---:|---:|:---:|:---:|:---:|
| `exp_g2_self` | `v5_psro_g2_s1` | 97.92% | n/a | 100.00% (`exp_g1_cross`) | 320 | False | False | True |
| `exp_g2_cross` | `exp_g1_self` | 99.67% | n/a | 100.00% (`exp_g4_self`) | 60 | False | False | True |

## Final Population

| Strategy | Role | Anchor | Gen |
|---|---|:---:|---:|
| `exp_g4_self` | anchor | True | 0 |
| `v3_s1_u300` | anchor | True | 0 |
| `v5_psro_g4_s1` | anchor | True | 0 |
| `v5_psro_g4_s2` | anchor | True | 0 |
| `v5_randlock_anchor` | anchor | True | 0 |
| `dfa_ref` | fixed_bot_anchor | True | 0 |
| `v5_psro_g1_s1` | main | False | 1 |
| `v5_psro_g1_s2` | main | False | 1 |
| `exp_g1_self` | exploiter_self | False | 1 |
| `exp_g1_cross` | exploiter_cross | False | 1 |
| `v5_psro_g2_s1` | main | False | 2 |
| `v5_psro_g2_s2` | main | False | 2 |
| `exp_g2_self` | exploiter_self | False | 2 |
| `exp_g2_cross` | exploiter_cross | False | 2 |
