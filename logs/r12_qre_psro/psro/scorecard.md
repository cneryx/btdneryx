# Nash-Weighted Population PSRO Scorecard

- **Timestamp (UTC):** `2026-12-26T15:29:46Z`
- **Arch:** `v5` | **Dry-Run:** `False`
- **sim_hash:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | **mask_version:** `v5-mask-2026.5-tgt1.5s-ace2s-24sends`
- **Training Config:** `generations=1`, `updates_per_gen=1000`, `seeds=[1601, 1602]`, `rollout_steps=256`, `gae_lambda=0.998`, `search_every=0` (strict), `enable_reserve=False`, `enable_multi_wait=True`
- **Held-Out Canary (`baked_W`):** `checkpoints_step0/v4_bc_weighted_baked.pt` (strictly benchmark-only, NEVER in training pools)

## Generation 1

- **Payoff Cache:** `121 hits / 36 misses` | **Nash Solver:** `qre_tau0.05` | **Exploitability:** `0.018600` | **Exported:** `logs\r12_qre_psro\psro\payoff_gen1.json`

| Strategy | Role | Gen | Nash Weight | EV vs Nash |
|---|---|---:|---:|---:|
| `exp_g2end_cross` | exploiter | 0 | 67.99% | 51.86% |
| `exp_g2end_self` | exploiter | 0 | 0.66% | 28.68% |
| `exp_r11_g1_cross` | exploiter | 0 | 0.06% | 16.81% |
| `exp_r11_g1_self` | exploiter | 0 | 1.88% | 33.93% |
| `exp_r11_g2_cross` | exploiter | 0 | 0.05% | 15.40% |
| `exp_r11_g2_self` | exploiter | 0 | 0.02% | 10.15% |
| `r11_v5_psro_g1_s1` | main | 0 | 0.07% | 17.35% |
| `r11_v5_psro_g1_s2` | main | 0 | 0.05% | 16.05% |
| `r11_v5_psro_g2_s1` | main | 0 | 0.01% | 5.22% |
| `r11_v5_psro_g2_s2` | main | 0 | 0.12% | 20.10% |
| `v3_s1_u300` | main | 0 | 0.01% | 9.76% |
| `dfa_ref` | fixed_bot_anchor | 0 | 29.08% | 47.61% |

### Fresh 85.2M Exploiters vs Population Nash Mixture

| Exploiter | Init Basin | Mix WR% | 95% CI | Worst Member WR% | upd_to_90% | Gate (<=75%) | Stretch (<=65%) | Admitted (>55%) |
|---|---|---:|---|---:|---:|:---:|:---:|:---:|
| `exp_g1_self` | `v5_psro_g1_s2` | 96.61% | n/a | 100.00% (`v3_s1_u300`) | 1 | False | False | True |
| `exp_g1_cross` | `exp_g2end_self` | 99.36% | n/a | 99.75% (`exp_r11_g2_cross`) | 1 | False | False | True |

- **Pruned (max_size=12):** `['r11_v5_psro_g1_s1', 'r11_v5_psro_g2_s1', 'r11_v5_psro_g2_s2', 'v3_s1_u300']`

## Final Population

| Strategy | Role | Anchor | Gen |
|---|---|:---:|---:|
| `exp_g2end_cross` | exploiter | False | 0 |
| `exp_g2end_self` | exploiter | False | 0 |
| `exp_r11_g1_cross` | exploiter | False | 0 |
| `exp_r11_g1_self` | exploiter | False | 0 |
| `exp_r11_g2_cross` | exploiter | False | 0 |
| `exp_r11_g2_self` | exploiter | False | 0 |
| `r11_v5_psro_g1_s2` | main | False | 0 |
| `dfa_ref` | fixed_bot_anchor | True | 0 |
| `v5_psro_g1_s1` | main | False | 1 |
| `v5_psro_g1_s2` | main | False | 1 |
| `exp_g1_self` | exploiter_self | False | 1 |
| `exp_g1_cross` | exploiter_cross | False | 1 |
