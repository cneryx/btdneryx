# R7 Diagnostic #2 — `v2026.5` Feasibility & 4-Arm CRN Free-Asset Probe

- **Timestamp (UTC):** `2026-12-24T23:07:22Z` | **Git rev:** `c9a4105-dirty`
- **sim_hash:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` (`v4-mask-2026.5-ace2s-24sends`)
- **Part 2B Verdict:** **`FARMING_WORTH_TARGETING`**
  - Free 2-0 Farm gained >= +10 pp (CI_lo > 0) on 3/3 opponents (['c3_t256_fork25', 'c3_t128_fork25', 'exp_e2_cross_vs_s2_stage2']); mean ΔWR across 3 opponents: free_2_0_farm=+46.94pp, equal_cash=+37.50pp, equal_defense=+1.87pp. Upgraded farming genuinely converts into wins once the early purchase-cost barrier is crossed.

## Part 2A — `DFAReferenceController` Feasibility on `btdb-sim-v2026.5-parity`

- Config: `mode="outscale"`, `close_round=20`, `wait1_only=True`, `oracle_ptr`, `400` mirrored games/cell (seeds `103201..103400`), paired-by-seed bootstrap 95% CIs.

| Opponent | W-D-L | DFA WR% [95% CI] | P0 / P1 WR% | AvgR | R20+% | UpgFarmP1/g | Max 2-0+/g | SMFC/g | GZ/g |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `s2_stage2_unlocked` | 364-0-36 | **91.00%** [88.0, 93.8] | 88.5% / 93.5% | 19.43 | 55.0% | 6.79 | 2.90 | 2.33 | 0.00 |
| `c3_t256_fork25` | 198-0-202 | **49.50%** [44.8, 54.2] | 52.5% / 46.5% | 17.64 | 24.0% | 6.74 | 2.34 | 1.50 | 0.00 |
| `exp_e2_cross_vs_s2_stage2` | 397-0-3 | **99.25%** [98.2, 100.0] | 99.0% / 99.5% | 19.13 | 13.0% | 6.05 | 3.00 | 2.45 | 0.00 |
| `exp_v4_vs_v5_3c` | 190-0-210 | **47.50%** [42.5, 52.2] | 48.5% / 46.5% | 15.07 | 2.5% | 6.22 | 1.70 | 0.18 | 0.00 |

### Part 2A Loss Forensics

- **`s2_stage2_unlocked` (36 losses):** death_rounds=`{13: 2, 14: 2, 15: 1, 18: 22, 19: 7, 20: 2}`, sent_max_layer=`{'MOAB': 10, 'Lead': 9, 'Ceramic': 7, 'Rainbow': 4, 'Zebra': 3, 'Pink': 2, 'White': 1}`, camo=`0.0%`, regrow=`0.0%`, mean_cash=`$1,497`, mean_NW=`$17,353`
- **`c3_t256_fork25` (202 losses):** death_rounds=`{9: 4, 10: 9, 11: 5, 13: 40, 14: 31, 15: 2, 18: 77, 19: 25, 20: 9}`, sent_max_layer=`{'Lead': 47, 'Zebra': 40, 'MOAB': 30, 'Rainbow': 29, 'Ceramic': 19, 'White': 17, 'Pink': 8, 'Green': 4, 'Black': 3, 'Yellow': 2, 'Red': 1, 'None': 1, 'Blue': 1}`, camo=`0.0%`, regrow=`0.0%`, mean_cash=`$1,288`, mean_NW=`$15,080`
- **`exp_e2_cross_vs_s2_stage2` (3 losses):** death_rounds=`{19: 2, 20: 1}`, sent_max_layer=`{'Lead': 1, 'Yellow': 1, 'Green': 1}`, camo=`0.0%`, regrow=`0.0%`, mean_cash=`$1,695`, mean_NW=`$20,541`
- **`exp_v4_vs_v5_3c` (210 losses):** death_rounds=`{11: 109, 12: 32, 13: 9, 14: 17, 16: 9, 17: 2, 18: 13, 19: 18, 20: 1}`, sent_max_layer=`{'Lead': 106, 'Zebra': 81, 'MOAB': 10, 'Black': 5, 'Ceramic': 3, 'White': 3, 'Rainbow': 2}`, camo=`0.5%`, regrow=`0.5%`, mean_cash=`$1,139`, mean_NW=`$12,722`

## Part 2B — 4-Arm CRN Free-Asset Probe on `s2_stage2_unlocked`

- **Roots:** `100` R4–R8 roots/opponent × `R=8` paired CRN rollouts/root = `800` rollouts/arm (`3200` rollouts/opponent).
- **Exact `$3,000` Value Parity (`v2026.5` `data/towers.toml`):**
  - `free_2_0_farm`: 1 free `2-0` Banana Plantation (`$1,100 + $400 + $1,500 = $3,000.0`) at top legal `farm_pack` oracle spot (zero cash spent).
  - `equal_cash`: `+$3,000.0` free cash.
  - `equal_defense`: 1 free `4-1` Juggernaut (`$200 + $90 + $160 + $500 + $1,900 + $140 = $2,990.0` in `v2026.5`; 100 pierce, Camo + Lead + Zebra + Ceramic) at top legal `dart_jugg` oracle spot + `+$10.0` cash = exact `$3,000.0`.
- **Holm-Bonferroni:** applied across all `9` arm-vs-control two-sided sign-flip permutation p-values (`10,000` permutations).

| Opponent | Arm | W-D-L | WR% [95% CI] | Paired ΔWR [95% CI] | perm p | Holm p | AvgR | R20+% | UpgFP1/g | SellFarm/g | Max2-0+/g |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c3_t256_fork25` | `control` | 517-7-276 | 65.06% [61.6, 68.5] | — (baseline) | — | — | 13.00 | 0.0% | 0.000 | 2.006 | 0.00 |
| `c3_t256_fork25` | `free_2_0_farm` | 763-0-37 | 95.38% [93.9, 96.8] | **+30.31pp** [+26.75, +34.00] | 0.0001 | 0.0009 | 13.00 | 0.0% | 0.000 | 3.038 | 1.00 |
| `c3_t256_fork25` | `equal_cash` | 696-4-100 | 87.25% [83.7, 90.3] | **+22.19pp** [+17.25, +27.06] | 0.0001 | 0.0009 | 13.00 | 0.0% | 0.000 | 2.954 | 0.00 |
| `c3_t256_fork25` | `equal_defense` | 337-3-460 | 42.31% [35.8, 49.2] | **-22.75pp** [-30.63, -14.75] | 0.0001 | 0.0009 | 12.40 | 0.0% | 0.000 | 1.626 | 0.00 |
| `c3_t128_fork25` | `control` | 347-6-447 | 43.75% [40.2, 47.2] | — (baseline) | — | — | 12.81 | 0.0% | 0.000 | 2.038 | 0.00 |
| `c3_t128_fork25` | `free_2_0_farm` | 611-4-185 | 76.62% [71.9, 81.0] | **+32.88pp** [+26.81, +38.88] | 0.0001 | 0.0009 | 12.58 | 0.0% | 0.000 | 3.199 | 1.00 |
| `c3_t128_fork25` | `equal_cash` | 590-0-210 | 73.75% [67.5, 79.8] | **+30.00pp** [+22.87, +36.69] | 0.0001 | 0.0009 | 12.78 | 0.0% | 0.000 | 2.984 | 0.00 |
| `c3_t128_fork25` | `equal_defense` | 249-3-548 | 31.31% [25.3, 37.8] | **-12.44pp** [-19.31, -5.19] | 0.0011 | 0.0011 | 12.14 | 0.0% | 0.000 | 1.794 | 0.00 |
| `exp_e2_cross_vs_s2_stage2` | `control` | 12-0-788 | 1.50% [0.8, 2.4] | — (baseline) | — | — | 12.95 | 0.0% | 0.000 | 1.982 | 0.00 |
| `exp_e2_cross_vs_s2_stage2` | `free_2_0_farm` | 632-2-166 | 79.12% [75.6, 82.6] | **+77.62pp** [+74.06, +81.12] | 0.0001 | 0.0009 | 12.95 | 0.0% | 0.000 | 2.792 | 1.00 |
| `exp_e2_cross_vs_s2_stage2` | `equal_cash` | 494-1-305 | 61.81% [56.9, 66.5] | **+60.31pp** [+55.50, +65.00] | 0.0001 | 0.0009 | 12.95 | 0.0% | 0.000 | 2.415 | 0.00 |
| `exp_e2_cross_vs_s2_stage2` | `equal_defense` | 338-1-461 | 42.31% [36.0, 48.8] | **+40.81pp** [+34.62, +47.25] | 0.0001 | 0.0009 | 12.79 | 0.0% | 0.000 | 1.739 | 0.00 |

### Part 2B Pooled Mean ΔWR Across 3 Opponents

- `free_2_0_farm`: **+46.94 pp** (opps >= +10pp & CI_lo > 0: `['c3_t256_fork25', 'c3_t128_fork25', 'exp_e2_cross_vs_s2_stage2']`)
- `equal_cash`: **+37.50 pp**
- `equal_defense`: **+1.87 pp** (opps >= +10pp & CI_lo > 0: `['exp_e2_cross_vs_s2_stage2']`)
