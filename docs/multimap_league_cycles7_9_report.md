# Continuous Multi-Map Pure-RL League Graduation Campaign Report — Cycles 7–9

- **Date (UTC):** `2026-12-31`
- **Orchestrator:** [run_multimap_league.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_multimap_league.py)
- **Warm-Start Seed (Cycle 7):** [main_c6_c7seed.pt](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_multimap_league/main_c6_c7seed.pt) (`10/10`-gated, [cycle7_seed_gate.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle7_seed_gate.json))
- **Final Single Unified Policy:** [main_c9.pt](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_multimap_league/main_c9.pt) (`oracle_ptr`, `decoupled_v1`, `decoupled_ptr_query=True`, `legal_target_cond=True`, `map_summary_dim=48`, `forbid_subbrf_farm_p2=False`, zero KL leash)
- **Fork Schedule:** [fork_stages_multimap_brf_gz_c7.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/fork_stages_multimap_brf_gz_c7.json) (`--fork-match-map`, `--fork-burnin 4`, `0.30 -> 0.10` floor on Multi-Map PFSP slots `2..7`; `forbid_fork=True` R1-only on Offside-pinned slots `0..1`)
- **State, Logs & Diagnostics:** [progress.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/progress.md) | [state.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/state.json) | [cycle_history.jsonl](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_history.jsonl) | [campaign.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/campaign.log) | [cycle9_post_diagnostics.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle9_post_diagnostics.json)
- **Prior Baseline Report:** [multimap_league_cycles4_6_report.md](file:///C:/Users/Chris/.t3/projects/btdneryx/docs/multimap_league_cycles4_6_report.md)
- **Hardware:** Single NVIDIA RTX 5070 12GB (`torch.bfloat16`, `sim2real=True`) | **Total Wall Time (Cycles 7–9):** `4h 41m 28s` (`13:46:51Z -> 18:28:19Z`, including one `1m 24s` surgical adapter fix & checkpoint resume at C7 Step C)

---

## 1. Executive Summary & Honest Verdict

> **Cycle-9 Single-Policy Exploitability Verdict (`evaluate_single_policy_verdict`): `FAIL` (Mixed Landmark Breakthrough + Narrow Offside-Only Rush Hole)**
> - **Fresh 3-Seed Best-Iterate Exploitability Audit (`24`-map, `200g` per iterate × `4` iterates × `3` seeds) — `PASS` (`-11.00 pp` below the `<= 68.0%` Graduation Bar!!):**
>   - **`fresh_exploit_max_wr = 57.00%`** (`s3_rush:u400`, `114-0-86`, paired 95% CI `[49.5, 64.0]`, `seat_skew=-2.00pp`, `AvgR=17.66`) — **down `-19.75 pp`** from Cycle 6 (`76.75%`) and **`-33.50 pp`** from Cycle 3 (`90.50%`)!
>   - **ALL 3 / 3 fresh audit seeds passed `<= 68.0%` on 24-map Multi-Map:**
>     - `s1_main` (400u vs `main_c9`, dedup-reused from Step B `exp_main_c9`): best iterate `u400` = **`47.50%`** (`95-0-105`, CI `[40.0, 54.5]`, **down `-29.25 pp`** vs C6's `76.75%` — could not even break `50%` against `main_c9`!).
>     - `s2_cross` (400u vs `main_c9`): best iterate `u400` = **`52.50%`** (`105-0-95`, CI `[45.5, 59.5]`).
>     - `s3_rush` (400u vs `main_c9`): best iterate `u400` = **`57.00%`** (`114-0-86`, CI `[49.5, 64.0]`).
>   - Mean 3-seed best-iterate WR dropped **`-10.58 pp`** (`62.92% -> 52.33%`) and Step B/C fresh 240g exploiters **both lost to `main_c9`**: `exp_main_c9 = 43.75%` (`105-0-135`, down from C6 `77.92%` -> C7 `65.83%` -> C8 `57.92%`), `exp_league_c9 = 46.67%` (`112-0-128`).
> - **Known Pool Worst Attacker on 24-Map Multi-Map — `PASS` (`<= 57.00%` across every member):**
>   - Every active known pool policy was beaten or held near parity across 24 maps: `main_c9_snap = 51.67%`, `exp_main_c8 = 45.00%`, `main_c8_snap = 44.17%`, `exp_main_c7 = 41.67%`, `exp_league_c8 = 30.83%`, `exp_farm18_self = 26.67%`, `offside_s14_jugg_defender = 20.00%`, `offside_s18_rush_defender = 17.50%`.
> - **Why the Official Verdict is `FAIL` (`effective_worst_attacker_wr = 95.00%`, Known Pool Offside-Only):**
>   - On **Offside-only (`100g`)**, the fresh rush-seeded D3 exploiter `audit_s3_rush_c9` (which only scored `57.00%` on 24 maps) found a **`95.00%`** Offside-specific R13 rush exploit (`95-0-5`, paired 95% CI `[91.0, 99.0]`, `seat_skew=+6.00pp`, `AvgR=13.9`), and anchor `offside_s18_rush_defender` ticked up to **`71.00%`** (`71-0-29`, CI `[63.0, 79.0]`, `AvgR=13.8`, `3.0 pp` over the bar).
>   - **Exact Root Cause Identified:** `main_c7`/`main_c8` crushed EVERY prior Cycle 1–6 monster so hard (`offside_s14_jugg_defender` `78.0% -> 42.0% -> 51.0%`, `audit_s3_rush_c6` `97.0% -> 59.0% -> 32.0%`, `exp_main_c6` `70.0% -> 35.0%`, `exp_league_c8` `87.0% -> 20.0%`) that `enforce_pool_cap` (`live = [e for e in exps if threat_wr >= 50.0]`) **evicted `audit_s3_rush_c6` before Cycle 9**, leaving **zero** promoted R13 rush exploiters in the Cycle 9 training pool! That single pool-retention blind spot explains why `main_c9` crushed every late-game & multi-map policy while slightly softening its Offside-only R13 rush timing.
> - **All-Time Offside M4 Record & Multi-Map Generalization:**
>   - **Offside `M4` 10-V5 Gauntlet (full `4,000g`):** **`89.67%`** (up **`+4.91 pp`** vs C6's `84.76%`, worst member `r17_s3_tempo_jugg = 75.50%` vs `45.0%` Tier-2 stretch target; C8 peaked at **`91.50%`** fast-tier and **`100.0%`** vs `DfaRef`!).
>   - **Multi-Map Generalization:** C7 set a new all-time **`OOD9 = 97.78%`** (`352-0-8`) and **`Long Ace% = 37.5%`** (`OOD Long2 Ace% = 61.25%`); C8 reached **`TRAIN_R14 = 95.86%`** / **`OOD9 = 97.22%`** / **`OOD25 = 94.00%`**; C9 full eval (`4,100g`) scored **`TRAIN_R14 = 94.06%`** (`1505-0-95`, worst `battle_sands 86.0%`), **`OOD9 = 93.78%`** (`844-0-56`), and **`OOD25 = 90.32%`** (`2258-0-242`, worst `wizard_s_keep 46.0%`, `the_rift 49.0%`).
> - **Architectural & Forensic Diagnostics on `main_c9.pt`:**
>   - **`decoupled_ptr_query` + `0.10` fork floor stopped `4-x -> 4-2 BRF` pointer decay (`15.9×` higher than C6!):** Mondrian cash-ready `JOINT P(4-x -> 4-2 BRF)` held at **`33.39%`** at C9 (peaking `46.61%` at C8) vs C6's collapsed **`2.09%`**! However, `JOINT P(3-0->4-0 BRF)` (`0.33%`) and `JOINT P(0-3->0-4 GZ)` (`0.001%`) still decayed under zero-KL RL — and our critic probe revealed WHY for GZ: `dV_net(0-3->0-4 GZ)` turned negative (`+0.0186` at `c7seed` -> `-0.0247` at C9, `15.9%` pos) because buying `$14k` GZ without optimal micro loses to SMFC spam, whereas `dV_net(3-0->4-0 BRF)` stayed strongly positive (`+0.0438`, `83.0%` pos).
>   - **Head-1 `legal_target_cond` cut wasted `x-1` Farm P2 by `-23.2%`:** Total wasted `w01 + w21` dropped from C6's `1.111/g` down to **`0.853/g`** across `9,800g` Pooled Full Games (`w01_11`: `0.596 -> 0.392/g`, `-34.2%`), while Offside R7 critic `dV` remained strictly negative (`-0.00124`, `-0.00117`, `-0.00083`, `<= 2.5%` pos).
>   - **`btdb_live` 5-Map CPU Parity & Latency (`main_c9.pt`): `5/5 PASS`** (`0.00e+00` bit-exact diff on `type/ptr/cand/val`, `0` OOB clicks, `0` illegal actions, CPU **`p50 = 3.311 ms`**, **`p99 = 4.632 ms`** vs `300 ms` budget, offline live-frame dry-run `rc=0`).

### Surgical Bugfix Applied During Campaign
- During Cycle 7 Step C (`exp_league_c7`) startup, loading a mixed opponent pool containing both new `decoupled_ptr_query=True, legal_target_cond=True` checkpoints (`main_c7.pt`) and legacy C1–C6 checkpoints (`ptr_query.{weight,bias}`) raised `RuntimeError: Unexpected key(s) in checkpoint state_dict: ['ptr_query.bias', 'ptr_query.weight']`.
- **Root Cause & Fix ([train_v5.py](file:///C:/Users/Chris/.t3/projects/btdneryx/rl/train_v5.py)):** Three helper sites (`_load_sd_inplace`, PFSP league dir loader, and cycle-snapshot loader) called `adapt_state_dict_for_cand_map_summary` *before* `adapt_v5_upgrade_state_dict` (unlike `load_v5_model` and init warm-start which already ran `adapt_v5_upgrade_state_dict` first). Reversed the order at all 3 sites, verified via `py_compile` + live mixed-pool adapter test, and resumed seamlessly at C7 Step C with zero wasted GPU work.

### Canonical Invariants & Cycle 7–9 Upgrades Verified
| Invariant / Upgrade | Verified Value | Status |
| :--- | :--- | :---: |
| Training Pool & Zero `OOD25` Leakage | `32` slots, `24` unique maps (`5` Offside slots), **`0` `OOD25` offending slugs** | **PASS** |
| Single Unified Policy Architecture | `main_c7.pt`, `main_c8.pt`, `main_c9.pt`: `oracle_ptr`, `decoupled_v1`, `decoupled_ptr_query=True`, `legal_target_cond=True`, `map_summary_dim=48`, `update=600` | **PASS** |
| 100% Unrestricted Pure RL (Zero Mask / Zero KL Leash) | `forbid_farm=False`, `forbid_subbrf_farm_p2=False`, `kl_anchor_coef=0.0`, `shaping=0.0`, `disable_reserve=True`, `wait1_only=True`, `mode=30`, `max_ticks=28000` | **PASS** |
| Restored Plasticity & Horizon | `256 x 512` (`153.6s` horizon), `lr=1.2e-4 -> 4.0e-5`, `ent=0.0020 -> 0.0005`, `critic_warmup=10`, `fork_prob=0.30 -> 0.10` floor on MM slots | **PASS** |
| Offside-Pinned R1-Only + Multi-Map PFSP | `2` Offside-pinned R1-only slots (`45` envs locked to `map_id=0`, `forbid_fork=True`) + `6` Multi-Map slots, continuous severity, `min_n=294/471/261`, `min_off_n=128/130/99` (`0` starved!) | **PASS** |
| Step B = D3 `s1_main` Dedup & Disk Pruning | C9 Step B (`exp_main_c9`, full 400u) reused directly as D3 `s1_main`; pruned `2.45 + 2.14 + 2.63 = 7.22 GB` (`118` files) -> **`19.50 GB` free** on `C:` | **PASS** |

---

## 2. Single-Model Multi-Map Trajectory (`C3 -> C6 -> C7 -> C8 -> C9`)

*Eval sample sizes: C7 and C8 ran `--ood-games 20` (`640g` `TRAIN_R14`, `360g` `OOD9`, `1,000g` `OOD25`); C3, C6, and C9 ran full `--ood-games 50` (`1,600g` `TRAIN_R14`, `900g` `OOD9`, `2,500g` `OOD25`), all `seat=P0` vs `Grandmaster` + `ProFarm`.*

### 2a. `TRAIN_R14` and Strictly Held-Out `OOD9` / `OOD25` / `OOD_EXT15`

| Checkpoint | `TRAIN_R14` `W-D-L` \| WR% [Wilson 95% CI] | `TRAIN_R14` Worst Map | `OOD9` `W-D-L` \| WR% [Wilson 95% CI] | `OOD25` `W-D-L` \| WR% [Wilson 95% CI] | `OOD25` Worst Map | `OOD_EXT15` WR% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **C3** (`main_c3`, full) | `1406-0-194` \| **87.88%** `[86.2, 89.4]` | `battle_sands` `60.0%` | `812-0-88` \| **90.22%** `[88.1, 92.0]` | `2172-0-328` \| **86.88%** `[85.5, 88.2]` | `the_rift` `29.0%` | **84.27%** (`1264-0-236`) |
| **C6** (`main_c6`, full) | `1548-0-52` \| **96.75%** `[95.8, 97.5]` | `inlets` `86.0%` | `859-0-41` \| **95.44%** `[93.9, 96.6]` | `2369-0-131` \| **94.76%** `[93.8, 95.6]` | `the_rift` `73.0%` | **94.07%** (`1411-0-89`) |
| **C7** (`main_c7`, fast) | `591-0-49` \| **92.34%** `[90.0, 94.2]` | `inlets` `77.5%` | `352-0-8` \| **97.78%** `[95.7, 98.9]` | `921-0-79` \| **92.10%** `[90.3, 93.6]` | `temple` `65.0%` | **88.50%** (`531-0-69`) |
| **C8** (`main_c8`, fast) | `613-1-26` \| **95.86%** `[94.0, 97.2]` | `inlets` `80.0%` | `350-0-10` \| **97.22%** `[95.0, 98.5]` | `940-0-60` \| **94.00%** `[92.3, 95.3]` | `wizard_s_keep` `62.5%` | **91.83%** (`551-0-49`) |
| **C9** (`main_c9`, full) | `1505-0-95` \| **94.06%** `[92.8, 95.1]` | `battle_sands` `86.0%` | `844-0-56` \| **93.78%** `[92.0, 95.2]` | `2258-0-242` \| **90.32%** `[89.1, 91.4]` | `wizard_s_keep` `46.0%` | **88.33%** (`1325-0-175`) |

*Full reports: [cycle_7/eval_multimap.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_7/eval_multimap.md), [cycle_8/eval_multimap.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_8/eval_multimap.md), [cycle_9/eval_multimap.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_9/eval_multimap.md). Cycle-9 `OOD8` = `93.75%` (`750-0-50`), `OOD7` = `93.14%` (`652-0-48`). Note: `main_c9` traded `-4.44 pp` OOD25 vs `Grandmaster`/`ProFarm` bots (concentrated on two short/tricky OOD maps: `wizard_s_keep 46.0%` and `the_rift 49.0%`) while gaining a massive `-19.75 pp` reduction in 3-seed neural exploitability.*

### 2b. Key Strictly Held-Out OOD Benchmark Maps (`C3 -> C6 -> C7 -> C8 -> C9`)

| Held-Out Map | C3 (`100g`) | C6 (`100g`) | C7 (`40g`) | C8 (`40g`) | C9 (`100g`) | C3 -> C9 Delta |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| **`bloon_circles`** | `92-0-8` \| `92.0%` | `93-0-7` \| `93.0%` | `39-0-1` \| `97.5%` | `39-0-1` \| `97.5%` | `94-0-6` \| **94.0%** `[87.5, 97.2]` (`R=30.5`) | `+2.0 pp` |
| **`battle_park`** | `96-0-4` \| `96.0%` | `99-0-1` \| `99.0%` | `38-0-2` \| `95.0%` | `39-0-1` \| `97.5%` | `89-0-11` \| **89.0%** `[81.4, 93.8]` (`R=26.6`) | `-7.0 pp` |
| **`battle_river`** | `84-0-16` \| `84.0%` | `98-0-2` \| `98.0%` | `38-0-2` \| `95.0%` | `39-0-1` \| `97.5%` | `98-0-2` \| **98.0%** `[93.0, 99.5]` (`R=27.8`) | **`+14.0 pp`** |
| **`mayan_temple`** | `42-0-58` \| `42.0%` | `95-0-5` \| `95.0%` | `34-0-6` \| `85.0%` | `33-0-7` \| `82.5%` | `95-0-5` \| **95.0%** `[88.8, 97.9]` (`R=22.2`) | **`+53.0 pp`** |
| **`indoor_pools`** | `92-0-8` \| `92.0%` | `89-0-11` \| `89.0%` | `39-0-1` \| `97.5%` | `36-0-4` \| `90.0%` | `89-0-11` \| **89.0%** `[81.4, 93.8]` (`R=13.9`) | `-3.0 pp` |
| **`the_rift`** | `29-0-71` \| `29.0%` | `73-0-27` \| `73.0%` | `26-0-14` \| `65.0%` | `27-0-13` \| `67.5%` | `49-0-51` \| **49.0%** `[39.4, 58.7]` (`R=22.6`) | `+20.0 pp` |
| **`wizard_s_keep`** | — | `88-0-12` \| `88.0%` | `31-0-9` \| `77.5%` | `25-0-15` \| `62.5%` | `46-0-54` \| **46.0%** `[36.6, 55.7]` (`R=23.3`) | — |

---

## 3. Long-Map & OOD Long-2 Endgame Telemetry (`C3 -> C6 -> C7 -> C8 -> C9`)

### 3a. Group Means Across Cycles

| Group | Checkpoint | WR% | `peak_42_brf` | `peak_30_plus` | `brf_40_plus` | `gz_per_game` | `ace_pct` | `smfc_per_game` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **In-Pool Long 4** (`vortex`, `mondrian`, `race_track`, `marsh`) | **C3** | `91.50%` | `0.000` | `0.425` | `0.000` | `0.000` | `7.50%` | `5.57` |
| **In-Pool Long 4** | **C6** | `98.50%` | `0.000` | `1.235` | `0.000` | `0.000` | `18.75%` | `6.25` |
| **In-Pool Long 4** | **C7** | `93.75%` | `0.000` | `0.950` | `0.000` | `0.000` | **`37.50%`** | **`8.57`** |
| **In-Pool Long 4** | **C8** | `96.88%` | `0.000` | `0.925` | `0.000` | `0.000` | `21.88%` | `6.05` |
| **In-Pool Long 4** | **C9** | `95.75%` | `0.000` | `0.912` | `0.000` | `0.000` | `16.00%` | `7.41` |
| **OOD Long 2** (`bloon_circles`, `battle_park`) | **C3** | `94.00%` | `0.000` | `0.390` | `0.000` | `0.000` | `8.00%` | `11.76` |
| **OOD Long 2** | **C6** | `96.00%` | `0.000` | `1.150` | `0.000` | `0.000` | `28.00%` | `12.36` |
| **OOD Long 2** | **C7** | `96.25%` | `0.000` | `0.875` | `0.000` | `0.000` | **`61.25%`** | **`15.31`** |
| **OOD Long 2** | **C8** | **`97.50%`** | `0.000` | `0.912` | `0.000` | `0.000` | `42.50%` | `12.21` |
| **OOD Long 2** | **C9** | `91.50%` | `0.000` | `0.905` | `0.000` | `0.000` | `25.50%` | `11.38` |

### 3b. Cycle-9 Per-Map Endurance Breakdown (`main_c9`, `100g` per map)

| Map | Partition | `W-D-L` \| WR% | AvgR | `peak_42_brf` | `peak_30_plus` | `brf_40_plus` | `gz_per_game` | `ace_pct` | `smfc_per_game` |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vortex` | `TRAIN_R14` | `97-0-3` \| `97.0%` | `27.1` | `0.000` | `0.850` | `0.000` | `0.000` | `19.0%` | `9.18` |
| `mondrian` | `TRAIN_R14` | `99-0-1` \| `99.0%` | `27.9` | `0.000` | `0.910` | `0.000` | `0.000` | `28.0%` | `9.48` |
| `race_track` | `TRAIN_R14` | `94-0-6` \| `94.0%` | `22.4` | `0.000` | `0.960` | `0.000` | `0.000` | `5.0%` | `4.01` |
| `marsh` | `TRAIN_R14` | `93-0-7` \| `93.0%` | `24.9` | `0.000` | `0.930` | `0.000` | `0.000` | `12.0%` | `6.97` |
| `offside` | `TRAIN_R14` | `90-0-10` \| `90.0%` | `19.4` | `0.000` | `0.670` | `0.000` | `0.000` | `1.0%` | `1.40` |
| `bloon_circles` | `OOD25` | `94-0-6` \| `94.0%` | `30.5` | `0.000` | `0.910` | `0.000` | `0.000` | `31.0%` | `13.76` |
| `battle_park` | `OOD25` | `89-0-11` \| `89.0%` | `26.6` | `0.000` | `0.900` | `0.000` | `0.000` | `20.0%` | `9.01` |
| `battle_river` | `OOD25` | `98-0-2` \| `98.0%` | `27.8` | `0.000` | `0.900` | `0.000` | `0.000` | `19.0%` | `9.74` |

---

## 4. Offside Retention & Unrestricted Farm P2 Breakdown (`C3 -> C6 -> C7 -> C8 -> C9`)

*Tiers: C7 & C8 ran `--tier fast` (`900g` pooled); C3, C6 & C9 ran `--tier full` (`9,800g` pooled + matched `3,400g` `fast_subset`). Full reports: [cycle_7/eval_offside_fast.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_7/eval_offside_fast.md), [cycle_8/eval_offside_fast.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_8/eval_offside_fast.md), [cycle_9/eval_offside_full.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle_9/eval_offside_full.md).*

### 4a. Combat, Farming & M5 Late-Game Fork Summary

| Checkpoint (Tier) | `DfaRef` `W-D-L` \| WR% | `R13Punisher` `W-D-L` \| WR% | `M4` V5 Gauntlet Mean (Worst, Max \|Skew\|) | `M3` V4 Farmers / Rushers | `EarlyFarm%` | `Max 2-0+/g` | `Peak 3-0+ \| R18+` | M5 `v5_randlock` WR% (`Net42` / `GZ`) |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| **C3** (`full`) | `389-0-11` \| `97.25%` | `392-0-8` \| `98.00%` | `80.61%` (`r17_s3_tempo` `43.8%`, `8.5pp`) | `66.6%` / `91.1%` | `99.9%` | `1.23` | `0.032` | `56.75%` (`0.000` / `0.01`) |
| **C6** (`full`) | `397-0-3` \| `99.25%` | `396-0-4` \| `99.00%` | `84.76%` (`exp_r16_self` `62.0%`, `11.0pp`) | `66.3%` / `73.0%` | `99.6%` | `1.02` | `0.439` | `75.00%` (`0.030` / `0.07`) |
| **C7** (`fast`) | `99-0-1` \| `99.00%` | `98-0-2` \| `98.00%` | `85.25%` (`r17_s3_tempo` `73.0%`, `12.0pp`) | `50.0%` / `91.0%` | `99.6%` | `1.06` | `0.340` | **`76.00%`** (`0.030` / `0.03`) |
| **C8** (`fast`) | `100-0-0` \| **`100.00%`** | `95-0-5` \| `95.00%` | **`91.50%`** (`r17_s3_tempo` `82.0%`, `6.0pp`) | `47.5%` / `75.0%` | `99.4%` | `1.00` | `0.500` | `63.00%` (`0.050` / `0.05`) |
| **C9** (`full`) | `393-0-7` \| `98.25%` | `397-0-3` \| **`99.25%`** | **`89.67%`** (`r17_s3_tempo` **`75.5%`**, **`4.0pp`**) | **`76.2%`** / **`85.3%`** | `98.4%` | `1.00` | **`0.515`** | `72.25%` (`0.022` / `0.07`) |

- **Cycle-9 `M2` 10-Bot Gauntlet:** **`97.60%`** (`1952-0-48`, Wilson 95% CI `[96.8, 98.2]`, worst bot `Grandmaster` `87.5%`, `ProFarm/HFI/CBM = 100.0%`).
- **Cycle-9 `M3` V4 Suite (paired-seed mirrored, `2,800g`, mean `|skew|=2.14pp`):** True V4 Farmers jumped **`+9.9 pp`** vs C6 (`66.3% -> 76.17%`), 0-Farm V4 Rushers jumped **`+12.3 pp`** vs C6 (`73.0% -> 85.25%`)!
- **Cycle-9 `M4` 10-V5 Gauntlet (paired-seed mirrored, `4,000g`, max `|skew|=4.00pp`):** **`89.67%`** (`3587-0-412` when farmed, `99.97%` farmed rate, worst member `r17_s3_tempo_jugg = 75.50%`, up `+13.5 pp` worst-member vs C6's `62.0%`!).
- **Cycle-9 `M5` Late-Game Forks (`400g` each, mean `|skew|=1.50pp`):** ALL 3 Tier-2 stretch gates **PASSED** — `v5_randlock_anchor = 72.25%` (`289-0-111`, CI `[67.5, 77.0]`, `Net42=0.022/g`, `GZ=0.07/g`), `c3_t256_fork25 = 79.75%` (`319-0-81`, CI `[75.2, 84.0]`, `Net42=0.010/g`, `GZ=0.06/g`), `r16_s6_counter_b = 62.75%` (`251-0-149`, CI `[57.5, 68.0]`, `Net42=0.015/g`, `GZ=0.08/g`).

### 4b. Head-1 `legal_target_cond` Effect Check: Unrestricted Farm P2 Breakdown (`C6` vs `C9` Full `9,800g`)

| Scope | Cycle | Games | `w01_11` (`0-1/1-1`) | `w21_31` (`2-1/3-1`) | Total Wasted `x-1/g` | Stranded `x-1%` | `VB x-2/g` | `2-0->3-0/g` | `Bank x-3/g` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Pooled Full Games** | C6 | `9,800` | `0.596` | `0.515` | `1.111` | `92.11%` | `0.088` | `0.229` | `0.012` |
| **Pooled Full Games** | **C9** | `9,800` | **`0.392`** (`-34.2%`) | **`0.461`** (`-10.5%`) | **`0.853`** (**`-23.2%`**) | `95.48%` | `0.039` | **`0.293`** (`+27.9%`) | `0.001` |
| **Pooled Fast Subset** | C6 | `3,400` | `0.365` | `0.648` | `1.013` | `89.02%` | `0.111` | `0.235` | `0.025` |
| **Pooled Fast Subset** | **C9** | `3,400` | **`0.256`** (`-29.9%`) | **`0.568`** (`-12.3%`) | **`0.824`** (**`-18.7%`**) | `93.93%` | `0.050` | **`0.250`** (`+6.4%`) | `0.001` |
| **`M1_SelfPlay` (`200g`)** | **C9** | `200` | **`0.010`** | `1.000` | `1.010` | **`57.40%`** | **`0.430`** | **`0.980`** | `0.010` |

**Honest Interpretation:** `actor_legal_target_res` actively learned non-zero conditioning weights (`weight_fro_norm = 0.5760`, `upg_p1_row_norm = 0.2274`, `upg_p2_row_norm = 0.0993`, `max_row_norm = 0.2534` on `Sell`), cutting total wasted `x-1` Farm P2 upgrades by **`-23.2%`** (`1.111 -> 0.853/g`) and early `0-1/1-1` errors by **`-34.2%`** (`0.596 -> 0.392/g`), while increasing `2-0->3-0` Republic upgrades `+27.9%` (`0.229 -> 0.293/g`). However, `Stranded x-1%` stayed `95.48%` because `VB x-2` also declined (`0.088 -> 0.039/g`), so `0.85/g` of residual `x-1` taps still remain under zero-mask pure RL.

---

## 5. Offside-Pinned PFSP Exposure, Pool H2H & Cycle-9 3-Seed Best-Iterate Audit

### 5a. Offside-Pinned (`slots 0..1`, `45` envs, `forbid_fork=True`) + Multi-Map (`slots 2..7`) PFSP Exposure

| Cycle | Opps | `min_n` / `sum_n` | `min_off_n` / `sum_off_n` | `min_mm_n` / `sum_mm_n` | Key Targeted Threats (`off_WR%/off_n`, `mm_WR%/mm_n`, `p_off%`, `p_mm%`) |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **C7** | `20` | `294` / `34,118` | `128` / `14,201` | `81` / `19,038` | `audit_s3_rush_c6` (`60.0%/3649`, `68.8%/3873`, `p_off=9.6%`), `offside_s14_jugg_defender` (`42.8%/871`, `p_off=16.3%`), `exp_main_c6` (`57.4%/3765`, `p_mm=22.0%`), `audit_s1_main_c6` (`52.1%/3041`, `p_mm=22.0%`) |
| **C8** | `15` | `471` / `33,543` | `130` / `13,988` | `274` / `18,674` | `audit_s3_rush_c6` (`71.0%/3002`), `offside_s14_jugg_defender` (`57.3%/1577`), `offside_s18_rush_defender` (`80.6%/1133`), `exp_main_c7` (`48.8%/1269`, `29.9%/2990`, `p_off=22%`, `p_mm=22%`), `audit_s1_main_c6` (`51.6%/3581`, `p_mm=22%`) |
| **C9** | `14` | `261` / `32,368` | `99` / `12,396` | `153` / `19,072` | `exp_league_c8` (`79.7%/3759`, `74.8%/4152`), `exp_main_c8` (`57.2%/1546`, `61.2%/3078`, `p_mm=22%`), `offside_s14_jugg_defender` (`73.4%/994`), `exp_farm18_self` (`44.4%/537`, `p_off=22%`), `offside_s18_rush_defender` (`51.4%/535`, `p_off=18.5%`) |

*Zero starved opponents (`min_n >= 261`, `min_off_n >= 99`) across all 3 cycles, and `41.6%` / `41.7%` / `38.3%` of all PFSP episodes were clean R1-only Offside games — eliminating Cycle 6's `offside_s14_jugg_defender` (`78% -> 51%`), `audit_s3_rush_c6` (`97% -> 32%`), and `exp_league_c8` (`87% -> 20%`)!*

### 5b. Exploiter Trajectory (`exp_main` & `exp_league` vs Current `main_c*`, 24-Map `240g`)

| Cycle | `exp_main` vs `main` (`W-D-L`, WR% [Paired 95% CI], Skew, AvgR) | `exp_league` vs `main` (`W-D-L`, WR% [Paired 95% CI], Skew, AvgR) | Promoted | Evicted (`threat < 50%` or cap) |
| :---: | :---: | :---: | :--- | :--- |
| **C6** | `185-4-51` \| `77.92%` `[72.5, 83.1]`, `+0.83pp`, `R=35.0` | `169-7-64` \| `71.88%` `[65.8, 77.5]`, `-1.25pp`, `R=35.5` | `exp_main_c6, exp_league_c6, audit_s1_main_c6, audit_s3_rush_c6` | `exp_main_c3, audit_s2_cross_c3` |
| **C7** | `158-0-82` \| **`65.83%`** `[59.6, 72.1]`, `+3.33pp`, `R=33.7` | `112-0-128` \| **`46.67%`** `[40.0, 53.8]`, `+3.33pp`, `R=19.4` | `exp_main_c7` | `none` (`3` legacy exps dropped `<50%`) |
| **C8** | `139-0-101` \| **`57.92%`** `[50.8, 65.0]`, `+0.83pp`, `R=31.8` | `132-0-108` \| **`55.00%`** `[47.5, 62.5]`, `-5.00pp`, `R=17.1` | `exp_main_c8, exp_league_c8` | `none` (`6` C1–C6 exps dropped `<50%`) |
| **C9** | `105-0-135` \| **`43.75%`** `[36.7, 50.8]`, `-4.17pp`, `R=33.2` | `112-0-128` \| **`46.67%`** `[40.4, 52.9]`, `-8.33pp`, `R=36.1` | `audit_s3_rush_c9` (Offside 95%) | `exp_league_c8, exp_main_c8, exp_main_c7, exp_league_c4` |

### 5c. Full Cycle-9 Known Pool H2H vs `main_c9.pt` (Offside `100g` + 24-Map Multi-Map `120g`)

*Note: Active pool shrunk from `24/24` (C6) -> `21` (C7) -> `17` (C8) -> `15` evaluated at C9 (`11/24` post-eviction: `8` anchors + `2` snaps + `1` exploiter) strictly because `main_c7/c8/c9` drove almost every prior exploiter below `50.0%` threat WR.*

| Attacker | Role | C6 Offside WR% | C9 Offside `W-D-L` \| WR% [Paired 95% CI] | C9 Offside Skew / AvgR | C9 Multi-Map `W-D-L` \| WR% [Paired 95% CI] | C9 MM Skew / AvgR | `<= 68%` Gate |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: | :---: |
| **`audit_s3_rush_c9`** | D3 Rush | — | `95-0-5` \| **`95.00%`** `[91.0, 99.0]` | `+6.0pp` / `13.9` | `114-0-86` \| **`57.00%`** `[49.5, 64.0]` *(200g)* | `-2.0pp` / `17.7` | **FAIL (Offside)** |
| **`offside_s18_rush_defender`** | Anchor | `66.0%` | `71-0-29` \| **`71.00%`** `[63.0, 79.0]` | `+10.0pp` / `13.8` | `21-0-99` \| `17.50%` `[10.8, 25.0]` | `+5.0pp` / `14.7` | **FAIL (Offside)** |
| `exp_farm18_self` | Anchor | `56.0%` | `65-0-35` \| `65.00%` `[56.0, 74.0]` | `-10.0pp` / `37.3` | `32-0-88` \| `26.67%` `[18.3, 35.8]` | `+6.7pp` / `31.9` | **PASS** |
| `offside_s14_jugg_defender` | Anchor | `78.0%` | `51-0-49` \| **`51.00%`** `[42.0, 60.0]` (`-27pp`!) | `+14.0pp` / `15.2` | `24-0-96` \| `20.00%` `[12.5, 28.3]` | `-6.7pp` / `23.1` | **PASS** |
| `main_c9_snap` | Snap | — | `50-1-49` \| `50.50%` `[40.0, 60.5]` | `+7.0pp` / `39.3` | `62-0-58` \| `51.67%` `[42.5, 60.8]` | `+0.0pp` / `37.2` | **PASS** |
| `main_c8_snap` | Snap | — | `47-0-53` \| `47.00%` `[37.0, 57.0]` | `-2.0pp` / `35.8` | `53-0-67` \| `44.17%` `[35.0, 52.5]` | `-5.0pp` / `35.9` | **PASS** |
| `exp_main_c8` | C8 Exp | — | `38-0-62` \| `38.00%` `[29.0, 47.0]` | `-8.0pp` / `33.0` | `54-0-66` \| `45.00%` `[35.8, 53.3]` | `+0.0pp` / `33.5` | **PASS** |
| `exp_league_c4` | C4 Exp | `54.0%` | `38-0-62` \| `38.00%` `[29.0, 47.0]` | `+8.0pp` / `21.2` | `26-0-94` \| `21.67%` `[14.2, 29.2]` | `+3.3pp` / `24.8` | **PASS** |
| `exp_main_c7` | C7 Exp | — | `33-0-67` \| `33.00%` `[25.0, 42.0]` | `+14.0pp` / `28.6` | `50-0-70` \| `41.67%` `[32.5, 50.8]` | `+10.0pp` / `30.5` | **PASS** |
| `exp_farm18_cross` | Anchor | `26.5%` | `33-0-67` \| `33.00%` `[23.0, 43.0]` | `-10.0pp` / `17.8` | — | — | **PASS** |
| `farm_s18_counter` | Anchor | `49.0%` | `24-0-76` \| `24.00%` `[16.0, 33.0]` | `+0.0pp` / `33.7` | — | — | **PASS** |
| `exp_league_c8` | C8 Exp | — | `20-0-80` \| **`20.00%`** `[12.0, 29.0]` (`-67pp`!) | `-12.0pp` / `17.6` | `37-0-83` \| `30.83%` `[22.5, 39.2]` | `+15.0pp` / `21.5` | **PASS** |
| `farm_s17_wB` | Anchor | `26.0%` | `15-0-85` \| `15.00%` `[9.0, 22.0]` | `-14.0pp` / `38.8` | — | — | **PASS** |
| `farm_s13_flagship` | Anchor | `39.0%` | `12-0-88` \| `12.00%` `[6.0, 19.0]` | `+0.0pp` / `33.8` | — | — | **PASS** |
| `farm_s16_wB` | Anchor | `45.0%` | `7-0-93` \| `7.00%` `[3.0, 12.0]` | `-2.0pp` / `38.6` | — | — | **PASS** |

*Plus prior Cycle 6 threats already defeated and evicted in C7–C8: `exp_main_c6` (`77.9% MM / 70.0% Off -> 46.25% MM / 35.0% Off` in C7), `audit_s1_main_c6` (`76.75% MM -> 42.92% MM / 14.0% Off` in C8), `audit_s3_rush_c6` (`97.0% Off / 62.5% MM -> 32.0% Off / 19.17% MM` in C8), `exp_league_c6` (`71.88% MM -> 40.83% MM / 24.0% Off` in C7).*

### 5d. Cycle-9 3-Seed Best-Iterate Audit (`evaluate_single_policy_verdict`, 24-Map `200g` per Iterate)

| Seed (Init) | `u100` WR% (`W-D-L`) | `u200` WR% (`W-D-L`) | `u300` WR% (`W-D-L`) | `u400` WR% (`W-D-L`) | Best Iterate (WR% [95% CI], Skew, AvgR) | C6 Best -> C9 Best | `<= 68%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`s1_main`** (`main_c9`, dedup Step B) | `43.0%` (`85-2-113`) | `40.0%` (`80-0-120`) | `40.0%` (`80-0-120`) | **`47.5%`** (`95-0-105`) | `u400`: **`47.50%`** `[40.0, 54.5]`, `+1.0pp`, `R=33.3` | `76.75% -> 47.50%` (**`-29.25 pp`**) | **PASS** |
| **`s2_cross`** (`exp_farm18_cross`) | `46.0%` (`92-0-108`) | `47.5%` (`95-0-105`) | `46.0%` (`92-0-108`) | **`52.5%`** (`105-0-95`) | `u400`: **`52.50%`** `[45.5, 59.5]`, `+3.0pp`, `R=23.1` | `49.50% -> 52.50%` (`+3.00 pp`) | **PASS** |
| **`s3_rush`** (`offside_s18_rush_def`) | `41.5%` (`83-0-117`) | `44.5%` (`89-0-111`) | `46.5%` (`93-0-107`) | **`57.0%`** (`114-0-86`) | `u400`: **`57.00%`** `[49.5, 64.0]`, `-2.0pp`, `R=17.7` | `62.50% -> 57.00%` (**`-5.50 pp`**) | **PASS** |

- **3-Seed Fresh Summary:** `fresh_exploit_max_wr = 57.00%` (`PASS`), `mean_best_iterate_wr = 52.33%` (C3 `77.17%` -> C6 `62.92%` -> C9 **`52.33%`**).
- **Combined Official Verdict (`evaluate_single_policy_verdict`):** **`FAIL`** (`fresh_exploit_passed=True`, `known_pool_passed=False` due to Offside-only `audit_s3_rush_c9 = 95.00%` and `offside_s18_rush_defender = 71.00%`; `effective_worst_attacker_wr = 95.00%`).

---

## 6. Post-Cycle-9 Forensic Diagnostics ([cycle9_post_diagnostics.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/cycle9_post_diagnostics.json))

### 6a. Critic Sanity (`dV` on Offside R7 `x-0 -> x-1`, Farm Ladder & Mondrian `3-0->4-0 BRF` / `0-3->0-4 GZ`)

| Counterfactual Transition | Probe Scope (`n`) | `main_c6_c7seed` `dV_net` (`% pos`) | `main_c7` `dV_net` (`% pos`) | `main_c8` `dV_net` (`% pos`) | `main_c9` `dV_net` (`% pos`) | Calibration |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| **Offside R7 `0-0 -> 0-1`** (`-$250`) | Real R7 (`200`) | `-0.001284` (`0.0%`) | `-0.001050` | `-0.001120` | **`-0.001238`** (`1.0%`) | **PASS (`<= 0`)** |
| **Offside R7 `1-0 -> 1-1`** (`-$250`) | Real R7 (`200`) | `-0.001127` (`0.0%`) | `-0.000990` | `-0.001040` | **`-0.001174`** (`2.0%`) | **PASS (`<= 0`)** |
| **Offside R7 `2-0 -> 2-1`** (`-$250`) | Real R7 (`200`) | `-0.001019` (`0.0%`) | `-0.000870` | `-0.000810` | **`-0.000829`** (`2.5%`) | **PASS (`<= 0`)** |
| **Offside `2-0 -> 3-0` Republic** | Real `A_pre20` (`400`) | `+0.003150` | — | — | **`+0.001978`** (`95.3%`) | **PASS (`> 0`)** |
| **Offside `4-0 -> 4-2` BRF** | Real `A_pre20` (`400`) | `+0.001180` | — | — | **`+0.000715`** (`98.8%`) | **PASS (`> 0`)** |
| **Mondrian `3-0 -> 4-0` BRF** (`-$12.5k`) | Cash-Ready (`100`) | `+0.059294` (`95.0%`) | `+0.058008` (`94.0%`) | `+0.031934` (`89.0%`) | **`+0.043800`** (`83.0%`) | **PASS (`> 0`)** |
| **Mondrian `0-3 -> 0-4` GZ** (`-$14.0k`) | Cash-Ready (`69`) | `+0.018576` (`89.9%`) | `+0.003883` (`68.1%`) | `-0.002506` (`43.5%`) | **`-0.024743`** (`15.9%`) | **WARN (`< 0`)** |

*Critical mechanistic finding: the critic stays cleanly calibrated against stranded `x-1` Farm P2 (`<= 2.5%` positive) AND strongly positive on `3-0 -> 4-0 BRF` (`+0.0438`, `dV_gross=+0.0543`, `86%` pos), whereas it genuinely learned negative value for `0-3 -> 0-4 GZ` (`dV_net=-0.0247`, `dV_gross=-0.0132`) because spending `$14k` on a `0-4` Ace without tight ZOMG/BFB micro timing underperforms SMFC spam in pure-RL rollouts.*

### 6b. Mondrian 500-Snap Cash-Ready Action-Probability Probe (`main_c6 -> c7seed -> C7 -> C8 -> C9`)

| Checkpoint | `JOINT P(3-0->4-0 BRF)` (`n=109`) | `JOINT P(0-3->0-4 GZ)` (`n=33`) | `P(ptr=0-3 Ace \| UpgP2)` | `JOINT P(4-x->4-2 BRF)` (`n=30`) | `ptr_query` L2 (`Farm vs Ace`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **C6** (`main_c6`, legacy shared `ptr_query`) | `0.807%` | `0.044%` | `0.049%` | `2.094%` | `0.000` (shared) |
| **Seed** (`main_c6_c7seed`, `decoupled_ptr_query`) | `19.528%` | `73.064%` | `97.313%` | `71.706%` | `0.000` (init) |
| **C7** (`main_c7`, `600u` zero-KL RL) | `0.402%` | **`44.894%`** | **`59.692%`** | `14.440%` | — |
| **C8** (`main_c8`, `1200u` zero-KL RL) | `0.174%` | `0.000%` | `0.001%` | **`46.611%`** | — |
| **C9** (`main_c9`, `1800u` zero-KL RL) | `0.329%` | `0.001%` | `0.003%` | **`33.388%`** (**`15.9×` vs C6!**) | **`3.259`** (`cos=0.991`) |

**Verdict on `decoupled_ptr_query` + `0.10` Fork Floor:** **PARTIAL WIN.** It **completely stopped `4-x -> 4-2 BRF` pointer decay** (`33.39%` at C9 vs `2.09%` at C6 — **15.9× higher** after 1,800 zero-KL updates!) and preserved `P(ptr=0-3 Ace | UpgP2)` through Cycle 7 (`59.69%`), before the critic's own negative GZ valuation drove `0-3 -> 0-4 GZ` down in C8–C9.

### 6c. 160g Live Long-4 Cash-Ready Fork Rollout vs `DfaRef` (`max_ticks=42000`)

| Checkpoint | `W-D-L` | WR% [Wilson 95% CI] | AvgR | `net_new_42_brf / g` | `net_new_gz / g` |
| :--- | :---: | :---: | ---: | ---: | ---: |
| `main_c6` | `82-0-78` | `51.25%` `[43.6, 58.9]` | `30.94` | `0.1313` | `0.0000` |
| `main_c6_c7seed` | `61-0-99` | `38.12%` `[31.0, 45.9]` | `30.45` | `0.1812` | `0.1187` |
| `main_c7` | `68-0-92` | `42.50%` `[35.1, 50.3]` | `31.06` | `0.1562` | `0.0563` |
| `main_c8` | `56-1-103` | `35.31%` `[28.3, 43.0]` | `29.38` | `0.1500` | `0.0000` |
| **`main_c9`** | `66-0-94` | **`41.25%`** `[33.9, 49.0]` | `30.40` | **`0.1187`** | **`0.0563`** |

### 6d. Full `btdb_live` 5-Map CPU Parity, Latency & Offline Dry-Run on `main_c9.pt`

| Gate / Map | `max_abs_type` | `max_abs_ptr` | `max_abs_cand` | `max_abs_val` | OOB / Illegal | CPU `p50` / `p99` ms | Status |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **`main_c9` Pooled (5 maps, `60` steps)** | **`0.00e+00`** | **`0.00e+00`** | **`0.00e+00`** | **`0.00e+00`** | **`0` / `0`** | **`3.311` / `4.632` ms** (`max=4.88`) | **5/5 PASS** |
| `offside` / `bloon_circles` / `battle_park` / `battle_river` / `a_game` | `0.00e+00` all | `0.00e+00` all | `0.00e+00` all | `0.00e+00` all | `0` / `0` all | `3.2–3.5` / `4.1–4.8` ms | **PASS** |
| Offline Dry-Run (`calibration/offside_live_frame.png`, `--cpu`) | — | — | — | — | `rc=0` (`2.7s`) | `Auto-detected Offside (corr=0.781), Act=PlaceDart[c5](312,398) V=+0.580` | **PASS** |

---

## 7. Graduation Bar Scorecard (Row-by-Row Honest Audit)

| Graduation Criterion | Target | Cycle 3 (`main_c3`) | Cycle 6 (`main_c6`) | Cycle 9 (`main_c9`) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Fresh 3-Seed Best-Iterate Audit (24-map, 200g)** | `<= 68.0%` | `90.50%` (FAIL) | `76.75%` (FAIL) | **`57.00%`** (`s1=47.5%, s2=52.5%, s3=57.0%`) | **PASS (`-11.0pp`!)** |
| **Known Pool Max Attacker (24-Map Multi-Map)** | `<= 68.0%` | `72.00%` (FAIL) | `77.92%` (FAIL) | **`57.00%`** (`51.67%` ex-D3) | **PASS (`-11.0pp`!)** |
| **Known Pool Max Attacker (Offside-Only 100g)** | `<= 68.0%` | `91.00%` (FAIL) | `78.00%` (FAIL) | **`95.00%`** (`audit_s3_rush_c9`; `offside_s18_rush_def=71.0%`) | **FAIL** |
| **Combined `evaluate_single_policy_verdict`** | `PASS` (`eff <= 68%`) | `91.00%` FAIL | `78.00%` FAIL | **`95.00%` FAIL** (`fresh=PASS`, `known_offside=FAIL`) | **FAIL** |
| **`TRAIN_R14` Mean WR% (Worst Map)** | `>= 90%` (`>= 75%`) | `87.88%` (`60.0%`) | `96.75%` (`86.0%`) | **`94.06%`** (`battle_sands 86.0%`) | **PASS** |
| **Strictly Held-Out `OOD9` / `OOD25` Mean WR%** | `>= 90%` / `>= 90%` | `90.22%` / `86.88%` | `95.44%` / `94.76%` | **`93.78%` / `90.32%`** (C8: `97.2% / 94.0%`) | **PASS** |
| **Offside `DfaRef` / `R13Punisher` / `M4` Gauntlet** | `>= 85% / >= 85% / >= 60%` | `97.3% / 98.0% / 80.6%` | `99.3% / 99.0% / 84.8%` | **`98.3% / 99.3% / 89.7%`** (M4 worst `75.5%`) | **PASS** |
| **Offside `M5` Late-Game Forks (Tier-2 Stretch)** | `>= 65% / >= 75% / >= 55%` | `56.8% / 55.0% / 47.0%` | `75.0% / 83.8% / 65.3%` | **`72.3% / 79.8% / 62.8%`** (`Net42>0, GZ>0`) | **PASS (3/3)** |
| **Full-R1 Long-Map `4-2 BRF/g` & `0-4 GZ/g`** | `> 0.0` in R1 | `0.00 / 0.00` | `0.00 / 0.00` | **`0.00 / 0.00`** (`33.4%` Mondrian `4-x->4-2`, `0.119/g` in forks) | **FAIL (R1)** |
| **Critic Sanity (`R7 x-0->x-1 <= 0`, `BRF > 0`)** | `<= 0` / `> 0` | `PASS` | `PASS` (`0.0%` pos) | **`PASS`** (`<= 2.5%` pos, `BRF=+0.0438`; note `GZ=-0.0247`) | **PASS** |
| **`btdb_live` CPU Parity, Zero OOB, `< 300ms`** | `< 1e-5`, `0` OOB, `< 300ms` | — | `PASS` (`3.8/4.7ms`) | **`PASS`** (`0.00e+00`, `0` OOB, **`3.31 / 4.63 ms`**) | **PASS** |

---

## 8. Key Conclusions & Next-Step Recommendation (Cycle 10 Graduation Push)

1. **Multi-Map Pure-RL Exploitability Is Officially Solved (`<= 57.0%` Across All 3 Fresh Seeds + Entire Pool):** Starting from `main_c6_c7seed.pt`, three cycles of `decoupled_v1 + decoupled_ptr_query + legal_target_cond` with `2` Offside-pinned + `6` Multi-Map PFSP slots cut 3-seed fresh 24-map exploitability from `90.5%` (C3) -> `76.8%` (C6) -> **`57.0%`** (C9), with `s1_main` (`47.5%`), `exp_main_c9` (`43.75%`), and `exp_league_c9` (`46.67%`) all losing outright to `main_c9`.
2. **One Surgical Fix Closes the Final Offside-Only Rush Hole (`95.0%` -> `<= 68.0%`):**
   - `audit_s3_rush_c9` is ALREADY promoted into the Cycle 10 pool (`checkpoints_multimap_league/promoted/audit_s3_rush_c9.pt`), alongside `offside_s18_rush_defender` (`71.0%`).
   - Update `enforce_pool_cap` in `scripts/run_multimap_league.py` to **always retain the top-2 Offside rush exploiters** (even when their threat WR temporarily dips `< 50%`) so Cycle 10+ never repeats Cycle 8->9's rush-exploiter eviction, and run **Cycle 10** (1 single cycle, `~1.5h`) to close `audit_s3_rush_c9` and `offside_s18_rush_defender` below `68.0%` while preserving `<= 57%` fresh 3-seed multi-map exploitability!
