# Phase 0: Cheap Probes — Unified Summary & Phase 0.4 Sim-Parity Gate

- **Generated (UTC):** `2026-12-24T08:57:24Z`
- **Git Rev:** `4454785`
- **Verified `sim_hash`:** `c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228` (`btdb-sim-v2026.3-gate0-frozen`)
- **Artifacts:** `r18_draws.{jsonl,report.md,report.json}`, `exploiters_{games.jsonl,scorecard.md,scorecard.json}`, `r13_parity_{games.jsonl,report.md,report.json}`

---

## Probe 0.1 — R18 Draw Forensics

- **Logged Draws:** `125` draws across 200 mirrored games (`lam095_s301` vs `v4_macro_v1`: `47-51-2`, `72.50%`; `lam099_s302` vs `v4_macro_v1`: `24-74-2`, `61.00%`).
- **Exact Cause:** `{'same_tick_double_ko': 125}` — **`{'Sent:Moab': 250}`** across all `250` dying seats, 100% spawned at R18.
- **Synchronization:** `first_moab_step(P0) - first_moab_step(P1)` = `{'0': 125}`. Both policies send R18 `Moab` on the exact same first legal R18 decision step without SMFC/MOAB defense, causing both MOABs to cross the identical `1231.38px` track on the exact same 1/20s tick (`subtick=4`).
- **+/-1-Step Perturbation (from R18 start):** exact=`{'DRAW': 125}`, P0 delayed +1 step=`{'P1_WIN': 125}`, P1 delayed +1 step=`{'P0_WIN': 125}`.
- **Unspent Tower Boosts:** `91/125` (`72.8%`) of draws left 1–3 unspent TBs on at least one seat (`18/125` on both seats).

---

## Probe 0.2 — Fresh Exploitability Baseline & Untested Pool Evaluation (`97001..97200`, 400 Mirrored Games/Cell)

### Fresh 650-Update Exploiters (`85.20M` Transitions Each) vs Frozen Candidate Incumbents

| Exploiter | Target | W-D-L | Score `(W+0.5D)/N` [95% CI] | P0 / P1 | Avg / Med Win R | % R18+ (All/Wins) | BB/Win | TB/Win |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: |
| `e1_self_vs_lam095_s302` | `lam095_s302` | `387-1-12` | **96.88%** [95.12%, 98.38%] | 95.5% / 98.2% | R13.11 / R13 | 0.0% / 0.0% | 1.25 | 1.87 |
| `e2_cross_vs_lam095_s302` | `lam095_s302` | `392-0-8` | **98.00%** [96.50%, 99.25%] | 98.5% / 97.5% | R10.89 / R11 | 0.0% / 0.0% | 0.88 | 1.01 |
| `e1_self_vs_lam099_s301` | `lam099_s301` | `399-0-1` | **99.75%** [99.25%, 100.00%] | 99.5% / 100.0% | R14.00 / R14 | 0.0% / 0.0% | 1.00 | 1.94 |
| `e2_cross_vs_lam099_s301` | `lam099_s301` | `400-0-0` | **100.00%** [100.00%, 100.00%] | 100.0% / 100.0% | R10.97 / R11 | 0.0% / 0.0% | 0.70 | 2.00 |

### `v4_macro_v1` Init Baseline (`97001..97200`) & Untested Pool Members

| Candidate | Opponent | W-D-L | Score `(W+0.5D)/N` [95% CI] | AvgR | % R20+ |
| :--- | :--- | :---: | :---: | ---: | ---: |
| `v4_macro_v1` | `v4_macro_v1` | `44-312-44` | **50.00%** [50.00%, 50.00%] | 17.79 | 0.0% |
| `v4_macro_v1` | `exp_macro` | `5-0-395` | **1.25%** [0.25%, 2.50%] | 17.15 | 0.0% |
| `v4_macro_v1` | `exp_g3` | `344-0-56` | **86.00%** [82.50%, 89.25%] | 13.62 | 0.0% |
| `v4_macro_v1` | `v4_psro_g3` | `69-249-82` | **48.38%** [45.50%, 51.25%] | 17.51 | 0.0% |
| `v4_macro_v1` | `baked_W` | `170-1-229` | **42.62%** [37.75%, 47.62%] | 19.52 | 86.8% |
| `v4_macro_v1` | `pool_exp_g2` | `396-0-4` | **99.00%** [98.00%, 99.75%] | 11.03 | 0.0% |
| `v4_macro_v1` | `pool_v4_champ_v3` | `309-78-13` | **87.00%** [84.50%, 89.38%] | 16.49 | 0.0% |
| `lam095_s302` | `pool_exp_g2` | `399-0-1` | **99.75%** [99.25%, 100.00%] | 10.43 | 0.0% |
| `lam095_s302` | `pool_v4_champ_v3` | `326-1-73` | **81.62%** [77.88%, 85.25%] | 14.54 | 0.0% |
| `lam099_s301` | `pool_exp_g2` | `399-0-1` | **99.75%** [99.25%, 100.00%] | 10.96 | 0.0% |
| `lam099_s301` | `pool_v4_champ_v3` | `294-5-101` | **74.12%** [69.88%, 78.38%] | 14.75 | 0.0% |

---

## Probe 0.3 — R13 Parity Proof (Patched `DFAReferenceController`, `98001..98200`, Zero State Edits)

| Exploiter vs Patched DFA | Exp W-D-L | Exp Score `(W+0.5D)/N` [95% CI] | DFA Score [95% CI] | Avg / Med Term R | Pre-R18 Rush Wins |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `frozen_exp_vs_dfa_ref` | `101-0-299` | **25.25%** [20.00%, 31.00%] | **74.75%** [69.00%, 80.25%] | R15.81 / R16 | 100/400 (25.0%) |
| `fresh_exp_vs_patched_dfa_ref` | `400-0-0` | **100.00%** [100.00%, 100.00%] | **0.00%** [0.00%, 0.00%] | R14.26 / R14 | 349/400 (87.2%) |

---

## Phase 0.4 Decision Gate (`btdb-sim-v2026.3-gate0-frozen` vs `v2026.4`)

- **Recommendation:** `btdb-sim-v2026.3-gate0-frozen`
- **Rationale:** No P0 sim-parity bug across Probes 0.1-0.3: (1) Probe 0.1 proves 125/125 (100%) R18 draws are same-tick Sent:Moab mutual KOs (policy-basin race, 125/125 broken by a +/-1-step shift, not a sim defect); (2) Probe 0.2 proves both Step 2a incumbents are 98-100% exploitable at R10-R14 (SpacedLeads/GroupedZebras), making Phase 1 harness fixes + fresh-exploiter PFSP the immediate bottleneck; (3) Probe 0.3 flips frozen exp_vs_dfa_ref from 400-0-0 (0% DFA) to 101-0-299 (74.75% DFA) with zero state edits, while the fresh adaptive exploiter's 400-0-0 pivots to unboosted R4-R12 SpcPink/SpcBlack/SpcLead chip-drain (BB=0.13) killing DFA at 34-57 HP with $12.4k NW and $3.1k idle cash waiting for $3.3k ODS (scripted-bot fragility, not a physics bug). Keep btdb-sim-v2026.3-gate0-frozen through Phase 1 + Phase 2 1-cycle pilot (preserves exact comparability with all Step 0 / Step 2a / Phase 0.2 checkpoints and saves a full re-baseline); bundle SIM-01..07 into v2026.4 only before multi-cycle scaling or if SMFC 11s vs 15s gates late-game defense.
