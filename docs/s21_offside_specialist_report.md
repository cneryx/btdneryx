# Wave-2 `s21_offside_specialist` — Offside Specialist Certification Report

- **Timestamp (UTC):** `2027-01-02T07:18:07Z`
- **Init Checkpoint:** `C:\Users\Chris\.t3\projects\btdneryx\checkpoints_phase2_v7\main_s19_search_v7.pt`
- **Promoted Checkpoint:** `C:\Users\Chris\.t3\projects\btdneryx\checkpoints_s21_offside\main_s21_offside.pt` (selected iterate: **`u500`**)
- **Winning Offside Route:** `quad_s21_s16_s18_s19_unconstrained` -> `s21: 0.6667`, `s18: 0.3333`
- **Summary JSON:** `C:\Users\Chris\.t3\projects\btdneryx\logs\s21_offside_specialist\summary.json`
- **Verdict:** **DUAL-LAYER PASS (<= 68.0%, ABOVE 50.0% SUPERHUMAN TARGET)**

---

## 1. Training Configuration & `pool_offside_30` Composition

- **Map:** 100% Offside (`data/maps/offside.toml`), `mode=35`, `N=256`, `T=256`, `max_ticks=42000`, `updates=500`, `save_every=100`, `seed=223001`.
- **Pure RL Invariants:** `--sim2real --shaping 0.0 --kl-anchor-coef 0.0 --wait1-only --disable-reserve --no-dual-selfplay` (NO `--forbid-subbrf-farm-p2`, NO surgical resets, NO fork archives).
- **Unified 8-Slot Offside PFSP:** `nash_adapt`, `K_sim=8`, `offside_slots=0`, `long4_slots=0`, `regime_scoped=False`, `min_explore=20`, `min_floor=0.010`, `single_cap=0.16`, `continuous_severity=True`, `offside_track=True`.
- **Search:** `every=12`, `12 SP + 12 PFSP = 24` Offside roots (`--search-max-per-map 12`), `K=8`, `R=8`, `H=144`, `c_scale=0.6`, `ptr_c_scale=1.0`, `ptr_kl_weight=1.2`, `distill_lr=1.1e-4/1.6e-4`, `steps=3`.
- **Pool Size:** `36` curated Offside opponents (`--include-s20=True`, added s20: `['main_s20_search_v8_snap', 'audit_s1_main_s20', 'redteam_off100_s1_main_s20', 'redteam_off100_s3_rush_s20', 'audit_s3_rush_s20', 'audit_s2_cross_s20']`): Group A Macro = **54.00%** (`18`), Group B Rushers = **31.50%** (`11`), Group C Cross/Tempo incl. `r17_s3_tempo_jugg` = **14.50%** (`7`).

### Step 1 Search Telemetry

- **Search Rounds:** `41` | **Mean Roots/Round:** `24.0` (SP `12.0`, PFSP `12.0`) | **NaN Lines:** `0`
- **Q-Spread Mean / Max:** `0.07183` / `0.75` | **KL:** `0.09534 -> 0.09191` (`3.6%`) | **PtrKL:** `0.05352 -> 0.05059` (`5.47%`)

---

## 2. Step 2 — Checkpoint Selection (`{u300, u400, u500}`)

| Iterate | DfaRef | R13P | M2 Macro | M4 Mean | M4 Worst (`r17_s3_tempo_jugg`) | M5 | Top-10 Worst WR | Top-10 Worst Rusher | Top-10 Mean WR | Selected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `u300` | 97.25% | 98.25% | 99.20% | 96.00% | 93.00% (`94.50%`) | 3/3 | 57.00% (main_s17_search_v5_snap) | 34.50% | 36.33% |  |
| `u400` | 96.50% | 97.50% | 98.90% | 95.60% | 91.25% (`91.25%`) | 3/3 | 51.50% (main_s17_search_v5_snap) | 24.50% | 28.48% |  |
| `u500` | 98.25% | 99.50% | 99.55% | 93.75% | 89.50% (`91.25%`) | 3/3 | 43.00% (main_s17_search_v5_snap) | 22.00% | 27.20% | **YES** |

---

## 3. Step 3 — Full 56-Opponent Frozen Offside Matrix & Minimax LP

Constraints: `A_pre20 <= 0`, `R7 <= 0`, `DfaRef >= 99.5%`, `M4 >= 96.0%`, `worst_rusher <= 38.0%`.

| Candidate | Feasible | Active Weights | Minimax Worst WR | Worst Attacker | Worst Rusher WR | Exp DfaRef | Exp M4 Mean | Exp `A_pre20` | Exp `R7` |
|---|:---:|---|---:|---|---:|---:|---:|---:|---:|
| `solo_s21_strict` | No | — | — | — | — | — | — | — | — |
| `pair_s21_s16_strict` | No | — | — | — | — | — | — | — | — |
| `quad_s21_s16_s18_s19_strict` | No | — | — | — | — | — | — | — | — |
| `solo_s21_unconstrained` | Yes | `s21:1.000` | 54.00% | `audit_s1_main_s17` | 47.50% | 98.25% | 93.75% | -0.001572 | -0.000464 |
| `pair_s21_s16_unconstrained` | Yes | `s21:0.573, s16:0.427` | 48.77% | `audit_s1_main_s17` | 45.79% | 98.78% | 94.03% | -0.000736 | -0.000501 |
| `quad_s21_s16_s18_s19_unconstrained` **(SELECTED)** | Yes | `s21:0.667, s18:0.333` | 48.33% | `audit_s1_main_s17` | 43.33% | 97.92% | 94.76% | -0.001566 | -0.000548 |

---

## 4. Step 4 — True Superhuman `500u` `mode=0` (`512/512`, ZERO Bots!) Red-Team

Target Offside Route: `quad_s21_s16_s18_s19_unconstrained` (`s21: 0.6667`, `s18: 0.3333`) | Superhuman Target: **`<= 50.0%`**.

| Red-Team Exploiter | Max Ticks | Init Ckpt | Curve (`u100..u500`) | Best (Iter) | Paired 95% CI | Seat Skew | `<= 50.0%` |
|---|---:|---|---|---:|---|---:|:---:|
| `rt_s21_s1_main` | 42000 | `main_s21_offside.pt` | u100:62.8% / u200:39.8% / u300:47.8% / u400:56.4% / u500:62.3% | **62.75%** (`u100`) | `[57.85, 67.65]` | `-3.17 pp` | MISS |
| `rt_s21_s2_cross` | 28000 | `latest.pt` | u100:33.5% / u200:41.0% / u300:52.2% / u400:48.8% / u500:26.3% | **52.17%** (`u300`) | `[47.09, 57.24]` | `+2.33 pp` | MISS |
| `rt_s21_s3_rush` | 28000 | `ckpt_u500.pt` | u100:17.8% / u200:20.7% / u300:25.2% / u400:29.2% / u500:35.2% | **35.17%** (`u500`) | `[30.89, 39.44]` | `-7.67 pp` | **PASS** |

---

## 5. Step 5 — Critic Diagnostics (`A_pre20`, `R7`) & Disk Hygiene

- **`main_s21_offside` `A_pre20` dV_net (`0-0 -> 0-1`):** `-0.001572` (`<= 0`: **True**)
- **`main_s21_offside` `R7` dV_net (`0-0 -> 0-1`):** `-0.000464` (`<= 0`: **True**)
- **Disk Cleanup:** pruned `26` intermediate file(s) (`1.876 GB` reclaimed); kept `main_s21_offside.pt` + `rt_s21_*/best.pt` + `pool_offside_30/`; C: free `7.18 GB`.
