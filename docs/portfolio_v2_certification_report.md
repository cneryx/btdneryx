# Portfolio v2 — Master Certification Report

- **Timestamp (UTC):** `2027-01-02T13:24:10Z`
- **Release Router:** `C:\Users\Chris\.t3\projects\btdneryx\logs\portfolio_v2\deploy_router_portfolio_v2.json` (`v5_deploy_router_v1`)
- **Summary Artifact:** `C:\Users\Chris\.t3\projects\btdneryx\logs\portfolio_v2\summary.json`
- **Orchestrator:** `scripts/run_portfolio_v2_certification.py`
- **Discovered Wave-2 Specialists:** `['s21_long4', 's21_offside', 's21_midmap']` (pending: `[]`)
- **Strict Dominance Promotion Gate:** **`HOLD_V1`** (all 5 gates: `False`)

---

## 1. Executive Scorecard (All 5 Dual-Layer Gates)

| Gate | Result | Status |
|:---|:---|:---:|
| **Gate 1 — Direct Mirrored H2H** | vs `portfolio_v1`: `55.27%` (24m `53.63%`, OOD25 `54.35%`) | **PASS** |
| **Gate 2A — Widened Known Pool + Fresh (`<= 68.0%`)** | Worst: `85.85%` via `fresh_3seed_offside:rt_v2_off_s2_cross:u500` | **FAIL** |
| **Gate 2B — Per-Route `500u` `mode=0` Red-Team (`<= 68.0%`)** | Worst: `85.85%` via `off100_s2_cross` | **FAIL** |
| **Gate 3 — Core Benchmarks** | `TRAIN_R14=97.61%`, `OOD25=97.35%` (`indoor_pools=92.0%`), `DfaRef=98.85%`, `R13P=99.23%`, `M4_worst=83.91%` | **FAIL** |
| **Gate 4 — Mechanistic + 66-Map CPU Live Parity** | `verify_66map=True`, `max_live_obs_diff=0.0`, `mask_mismatches=0` | **PASS** |

---

## 2. Clean 5-Route Principled Geometric Architecture (66/66 Maps, ZERO OOD Overfitting)

| Route | Geometric Rule | Maps | Deployed Weights |
|:---|:---|---:|:---|
| `offside` | `slug == 'offside'` | 1 | `{'s16': 0.512116, 's18': 0.036123, 's21_offside': 0.451761}` |
| `dual_ai_short` | `num_ai_lanes >= 2 AND ai_sep_min >= 50.0px` | 1 | `{'main_c8': 1.0}` |
| `long_endurance` | `sent_rbs >= 21.8 AND ai_rbs >= 19.0` | 12 | `{'s21_long4': 0.467591, 's20': 0.532409}` |
| `mid_long` | `sent_rbs >= 17.5` (excl. `long_endurance`) | 22 | `{'s17': 0.564334, 's21_midmap': 0.435666}` |
| `short_mid` | `sent_rbs < 17.5` (excl. `offside`/`dual_ai_short`) | 30 | `{'s17': 0.9502, 's21_midmap': 0.0498}` |

---

## 3. Per-Route `500u` `mode=0` (`512/512`, ZERO Bots!) Red-Team Results

| Exploiter | Target Route | Reused Cert? | Best Iter | Best WR | Full 24m WR | Status (`<= 68%`) |
|:---|:---|:---|:---:|---:|---:|:---:|
| `rt_v2_off_s3_rush` | `offside` | `fresh_500u` | `u500` | **62.93%** | 30.77% | **PASS** |
| `rt_v2_off_s2_cross` | `offside` | `fresh_500u` | `u500` | **85.85%** | 35.01% | **FAIL** |
| `rt_v2_off_s1_main` | `offside` | `fresh_500u` | `u400` | **49.62%** | 31.39% | **PASS** |
| `rt_v2_long4_endurance` | `long_endurance` | `fresh_500u` | `u500` | **64.07%** | 29.53% | **PASS** |
| `rt_v2_default_s1_main` | `default_mid_short` | `fresh_500u` | `u400` | **63.17%** | 40.85% | **PASS** |

---

## 4. Direct Mirrored H2H (`Portfolio v2` vs `Portfolio v1` & Every Single Champion)

| Opponent | 24m Routed | Offside | OOD25 Routed | Long-4 @ 42k | 4-Regime Mean |
|:---|---:|---:|---:|---:|---:|
| **`portfolio_v1`** | 53.63% | 59.10% | 54.35% | 54.01% | **55.27%** |
| **`s16`** | 59.20% | 54.99% | 62.96% | 68.05% | **61.30%** |
| **`s17`** | 54.24% | 49.84% | 48.10% | 62.33% | **53.63%** |
| **`s18`** | 64.00% | 61.53% | 67.11% | 73.78% | **66.60%** |
| **`s19`** | 55.61% | 60.58% | 60.13% | 49.88% | **56.55%** |
| **`s20`** | 52.84% | 71.35% | 55.96% | 51.08% | **57.81%** |
| **`s21_long4`** | 67.18% | 89.97% | 70.61% | 47.55% | **68.83%** |
| **`s21_offside`** | 50.97% | 50.98% | 58.58% | 47.96% | **52.12%** |
| **`s21_midmap`** | 55.84% | 77.99% | 44.33% | 55.13% | **58.32%** |

---

## Portfolio v2 vs Portfolio v1 & Single Champions Comparison

| Candidate | Dual-Layer | G2A Worst (<=68%) | G2B Worst (<=68%) | Overall Worst | TRAIN_R14 | OOD25 | DfaRef | R13P | M4 Worst |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Portfolio v1** | PASS | 67.00% | 67.00% | 67.00% | 98.50% | 98.00% | 98.56% | 98.84% | 79.59% |
| **Portfolio v2** | FAIL | 85.85% | 85.85% | 85.85% | 97.61% | 97.35% | 98.85% | 99.23% | 83.91% |
| **s16** | FAIL | 60.00% | — | 60.00% | 98.81% | 94.64% | 99.50% | 99.00% | 76.75% |
| **s17** | FAIL | 86.50% | 87.50% | 87.50% | 98.06% | 93.80% | 97.25% | 98.50% | 83.50% |
| **s18** | FAIL | 69.25% | 90.00% | 90.00% | 99.06% | 94.40% | 97.25% | 99.25% | 88.75% |
| **s19** | FAIL | 73.00% | 67.00% | 73.00% | 98.38% | 93.00% | 98.25% | 98.25% | 72.25% |

### Strict Dominance Audit (Candidate vs Portfolio v1)
- **Portfolio v2** -> **HOLD_V1** (`strictly_dominates=False`, `gates_ok=False`)
  - Deltas: G2A=+18.85pp (worse), G2B=+18.85pp (worse), TRAIN_R14=-0.89pp (worse), OOD25=-0.65pp (worse), DfaRef=+0.29pp (better), R13P=+0.39pp (better), M4_worst=+4.32pp (better)
  - Notes: Candidate failed Dual-Layer Verdict (Gate 2A / 2B / 4).; Candidate failed Gate 3 Core Benchmarks.; effective_worst_attacker_wr: 67.00% -> 85.85% (+18.85pp worse); gate2b_worst_route_wr: 67.00% -> 85.85% (+18.85pp worse); overall_worst_attacker_wr: 67.00% -> 85.85% (+18.85pp worse); train_r14_wr_pct: 98.50% -> 97.61% (-0.89pp worse); ood25_wr_pct: 98.00% -> 97.35% (-0.65pp worse)

---

## 5. Promotion Decision & Disk Hygiene

- **Promotion Decision:** `HOLD_V1` (`--allow-promote` applied: `False`)
- **Notes:** `['Not all 5 Dual-Layer Gates passed.', 'Candidate failed Dual-Layer Verdict (Gate 2A / 2B / 4).', 'Candidate failed Gate 3 Core Benchmarks.', 'effective_worst_attacker_wr: 67.00% -> 85.85% (+18.85pp worse)', 'gate2b_worst_route_wr: 67.00% -> 85.85% (+18.85pp worse)', 'overall_worst_attacker_wr: 67.00% -> 85.85% (+18.85pp worse)', 'train_r14_wr_pct: 98.50% -> 97.61% (-0.89pp worse)', 'ood25_wr_pct: 98.00% -> 97.35% (-0.65pp worse)', 'Worst mode=0 exploitability did not strictly improve (67.00% -> 85.85%).', 'TRAIN_R14 regressed (98.50% -> 97.61%).', 'OOD25 regressed (98.00% -> 97.35%).']`
- **Disk Cleanup:** pruned `30` files (`1.839 GB` reclaimed; `C:` free `61.43 GB`).
- **66-Map CPU Verify Target:** `C:\Users\Chris\.t3\projects\btdneryx\logs\portfolio_v2\deploy_router_portfolio_v2.json` | `all_passed=True`
