# R14 Stage 0 Evaluation Hygiene Checklist

This checklist catalogs every verified evaluation-hygiene gap remaining across our legacy PSRO & acceptance scripts (`scripts/eval_v5_scoreboard.py`, `scripts/eval_v4_vs_v5_h2h.py`, `scripts/run_nash_psro.py`, `rl/nash_psro.py`) so they can be fixed cleanly in **R14 Stage 0**, alongside the standards already enforced in the new unified evaluator [eval_r14_multimap_suite.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/eval_r14_multimap_suite.py).

---

## Priority 1 — Statistical Validity & Reporting Integrity

### 1. `eval_v5_scoreboard.py --dfa-ref-only`: P0-Only vs. Mirrored Labeling & Pseudo-Paired CI
- **Where:** [eval_v5_scoreboard.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/eval_v5_scoreboard.py#L421-L436), [eval_v5_scoreboard.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/eval_v5_scoreboard.py#L494-L652), [run_nash_psro.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_nash_psro.py#L464-L489), [run_nash_psro.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_nash_psro.py#L1230-L1243)
- **Observed Bug:**
  1. `evaluate_v5_vs_bot` always runs the neural policy in **`seat=P0`** and native Rust `DfaReferenceBot` (`mode=26`) in **`seat=P1`** (non-mirrored). Neither the JSON output nor the Markdown table labels `seat=P0`, yet `run_nash_psro.py` inserts that P0-only win rate directly into the symmetric PSRO payoff matrix alongside mirror-balanced neural-vs-neural pairs.
  2. `_summarize_v5_bot_telemetry` computes `paired_ci_lo_pct` / `paired_ci_hi_pct` by pairing adjacent games `(sc_arr[0::2], sc_arr[1::2])`, even though `evaluate_v5_vs_bot` games are independent P0-only rollouts rather than mirrored P0/P1 seed pairs.
- **R14 Stage 0 Fix:**
  - [ ] Explicitly write `"seat": "P0"` into `eval_v5_scoreboard.py` bot-eval JSON & Markdown headers whenever evaluating single-seat bots.
  - [ ] Replace adjacent-game pairing in `_summarize_v5_bot_telemetry` with true game-level non-parametric bootstrap (plus Wilson 95% CI).
  - [ ] Add a `--dfa-ref-mirrored` path (using `step_mixed_v4_v5_into_bf16` / Rust P0 `DfaReferenceBot` mode, matching [eval_r11_farm_gate.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/eval_r11_farm_gate.py)) for PSRO payoff matrix cells so `M[neural, dfa_ref]` is mirror-balanced with `seat_skew_pp` reported.
- **Status in `eval_r14_multimap_suite.py`:** **Mitigated** — `dfa_ref`, `ood9`, and `gauntlet` are explicitly labeled `seat="P0"` in both JSON and Markdown and report exact Wilson + game-level bootstrap 95% CIs.

### 2. `scorecard.json` / `scorecard.md`: Exploiter `ci_lo=null` / `ci_hi=null` (Missing Per-Seed Export)
- **Where:** [run_nash_psro.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_nash_psro.py#L1666-L1746), [run_nash_psro.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_nash_psro.py#L917-L921), observed in [scorecard.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r12_qre_psro/psro/scorecard.json#L778-L788)
- **Observed Bug:**
  - `evaluate_exploiter_vs_nash_mixture` only computes `ci_lo` / `ci_hi` when `seed_scores_by_member` is provided.
  - In `run_nash_psro.py`, `seed_scores_by_member` is populated **only in `--dry-run` mode** (lines 1689–1694). During real GPU runs (`eval_v5_scoreboard.py --h2h`), per-seed paired scores are not exported, so `scorecard.json` always records `"ci_lo": null, "ci_hi": null, "n_seeds_paired": 0, "n_boot": 0` and `scorecard.md` displays `"n/a"`.
- **R14 Stage 0 Fix:**
  - [ ] Export slot-indexed mirrored `pair_scores` (length `N/2` list of `{0.0, 0.25, 0.5, 0.75, 1.0}`) per pair in `eval_v5_scoreboard.py --h2h` JSON.
  - [ ] Persist `seed_scores` in `PayoffMatrixCache` and pass `seed_scores_by_member` into `evaluate_exploiter_vs_nash_mixture` during real PSRO runs.
  - [ ] Add a multinomial `(w, d, l)` bootstrap fallback in `evaluate_exploiter_vs_nash_mixture` for legacy cached cells lacking `seed_scores` so `scorecard.json` never emits `null` CIs.

### 3. Unpaired Seeds in Mirrored H2H (`seed_ab != seed_ba`)
- **Where:** [eval_v5_scoreboard.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/eval_v5_scoreboard.py#L1097-L1098), [eval_v4_vs_v5_h2h.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/eval_v4_vs_v5_h2h.py#L298-L299)
- **Observed Bug:**
  - Both scripts run Half 0 (`A=P0`) with `seed * 1000003 + 17` and Half 1 (`A=P1`) with `seed * 1000003 + 31`. Because the two halves use **different RNG seeds**, outcomes cannot be paired by seed (`0.5 * (p0[k] + p1[k])`), sacrificing paired-seed variance reduction and forcing unpaired Wilson CIs.
- **R14 Stage 0 Fix:**
  - [ ] Use the **exact same seed** for Half 0 (`A=P0`) and Half 1 (`A=P1`), record outcomes indexed by env slot `i` (never by episode completion order!), and compute paired-by-seed 95% bootstrap CIs alongside Wilson CIs.
- **Status in `eval_r14_multimap_suite.py`:** **Fixed** — both `v4_heldout` and `forks` use identical seeds/snapshots across P0 and P1 halves, slot-indexed outcomes, paired-by-seed/snapshot 95% bootstrap CIs, and exact `seat_skew_pp` + `seat_skew_z`.

### 4. Missing `seat_skew_pp`, Zeroed `avg_round` / `r20_pct`, and Dropped Draws in `payoff_*.json`
- **Where:** [nash_psro.py](file:///C:/Users/Chris/.t3/projects/btdneryx/rl/nash_psro.py#L935-L977), [nash_psro.py](file:///C:/Users/Chris/.t3/projects/btdneryx/rl/nash_psro.py#L1245-L1286), [run_nash_psro.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_nash_psro.py#L1280-L1295), [run_nash_psro.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_nash_psro.py#L1350-L1426), observed in [payoff_gen1_post_main_deploy_minimax.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r12_qre_psro/psro/payoff_gen1_post_main_deploy_minimax.json#L186-L197)
- **Observed Bugs:**
  1. `eval_v5_scoreboard.py` computes `a_as_p0_wr_pct`, `a_as_p1_wr_pct`, `seat_skew_pp`, and `seat_skew_z` for every H2H pair, but `run_nash_psro.py` drops all four fields when writing to `PayoffMatrixCache`, and `export_v5_payoff_json` never exports `seat_skew_pp` or matrix-level `h2h.seat_skew` into `payoff_*.json`.
  2. `run_nash_psro.py` never passes `meta["cells"]` into `export_v5_payoff_json(...)`. Consequently, every `payoff_gen*.json` silently emits `"avg_round": 0.0, "r20_pct": 0.0` and reconstructs `"draws": 0, "a_wins": round(sc * comp)` — which even causes `a_wins / completed` to disagree with `wr_pct` whenever a draw occurred (e.g., `276-0-124` printed alongside `wr_pct: 69.125` for a real `276-1-123` cell!).
- **R14 Stage 0 Fix:**
  - [ ] Store `a_as_p0_wr_pct`, `a_as_p1_wr_pct`, `seat_skew_pp`, and `seat_skew_z` in `PayoffMatrixCache` entries.
  - [ ] Pass exact cached cell metadata (`w, d, l, ci_lo, ci_hi, avg_r, r20_pct, seat_skew_pp, seat_skew_z`) via `meta["cells"]` into `export_v5_payoff_json(...)`.
  - [ ] Emit aggregate `h2h.seat_skew` summary in every exported `payoff_*.json` so seat bias regressions are caught automatically at every generation.

---

## Priority 2 — Deployment Realism & Benchmark Hygiene

### 5. True Game-by-Game Ensemble Sampling vs. Weighted-Average Approximation
- **Where:** Legacy per-round reports (e.g., [r12_qre_psro_report.md](file:///C:/Users/Chris/.t3/projects/btdneryx/docs/r12_qre_psro_report.md)) reported `deploy_minimax` acceptance metrics as linear weighted averages of single-checkpoint runs, omitting true W-D-L, CIs, `seat_skew_pp`, `AvgR`, `SMFC/g`, `GZ/g`, and per-map breakdowns.
- **R14 Stage 0 Fix:**
  - [ ] Run all release-candidate `deploy_minimax` / QRE mixtures through `scripts/eval_r14_multimap_suite.py --ensemble-json <payoff.json>` so every game samples an active checkpoint from the exact deployment weights, reporting both true sampled WR (+ CIs) and per-member breakdowns.

### 6. `sim2real=True` Default & V4 Opponent `sim2real` Provenance
- **Where:** [eval_v5_scoreboard.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/eval_v5_scoreboard.py#L1318), [eval_v4_vs_v5_h2h.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/eval_v4_vs_v5_h2h.py#L341-L342)
- **Observed Gap:** Both legacy scripts default `--sim2real` to `False` (opt-in), risking accidental privileged-observation evaluation if a command omits `--sim2real`.
- **R14 Stage 0 Fix:**
  - [ ] Flip `--sim2real` to default `True` (with explicit `--no-sim2real` escape hatch + loud warning banner), matching `eval_r14_multimap_suite.py`.
  - [ ] Log per-opponent `sim2real` status for every V4 benchmark (`c3_t128_fork25`, `c3_post_e2_cross_t128`, `s1_stage2_unlocked`, `baked_W`, `c3_t256_fork25`).

### 7. Zero-Leakage OOD Map Partition Guard & Extended OOD Coverage
- **Where:** Multi-map training map pools (`M=30` / future `M=32+` adding circular-loop training proxies like `yellow_brick_road` or `shapes`) vs. Part A4 `OOD9` and `OOD_EXT`.
- **R14 Stage 0 Fix:**
  - [ ] Add an automated pre-flight assertion in training & eval orchestrators verifying **0% overlap** between `--map-paths` and `OOD9_MAPS` (`indoor_pools`, `off_piste`, `zen_garden`, `mountain_pass`, `hydro_dam`, `shipwreck`, `yin_yang`, `battle_river`, `bloon_circles`) + `battle_park` + `OOD_EXT_MAPS`.
  - [ ] Periodically run `--suites all,ood_ext` on promotion candidates to detect overfitting to the 9-map OOD9 subset.
  - [ ] Always report `OOD9`, `OOD8` (non-circular), `OOD7` (core), `battle_river`, and `bloon_circles` together so single-map outliers never hide broader generalization gains (or vice versa).

### 8. Zero-Tick Fork Restoration (`extract_obs_v5_into_bf16`)
- **Where:** [eval_r10_reality_check.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/eval_r10_reality_check.py#L1147-L1164)
- **Observed Gap:** Legacy fork scripts stepped 1 dummy `Wait1` (`0.3s`) after `env.restore_env` to populate V5 observations, slightly advancing game state before the first decision.
- **R14 Stage 0 Fix:**
  - [ ] Standardize all fork evaluators on `env.extract_obs_v5_into_bf16(...)` immediately after `env.restore_env(...)` (already used in `eval_r14_multimap_suite.py`).

### 9. Align `run_nash_psro.py` Release Gate Constants & No-Raw-SPS Policy
- **Where:** [run_nash_psro.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_nash_psro.py#L55-L57) (`GATE_EXPLOITABILITY = 0.75` vs. R12/R13 release threshold `<= 68%`, stretch `<= 65%`, in-pool `deploy_minimax <= 58%`).
- **R14 Stage 0 Fix:**
  - [ ] Update `GATE_EXPLOITABILITY` default (or make it CLI-configurable, default `0.68`) and ensure `scorecard.md` headers reflect the active gate threshold rather than a hardcoded `<=75%` string.
  - [ ] Keep all acceptance reports, JSON payloads, and Markdown summaries strictly free of raw simulator SPS numbers.

---

## R14 Stage 0 Pre-Flight Sign-Off Matrix

| Check | Owner Script(s) | Status |
| :--- | :--- | :---: |
| Unified multi-map + true-sampled ensemble CLI (`ood9`, `dfa_ref`, `gauntlet`, `v4_heldout`, `forks`, `ood_ext`) | `scripts/eval_r14_multimap_suite.py` | **DONE** |
| True paired-seed / paired-snapshot mirroring + `seat_skew_pp` in acceptance suite | `scripts/eval_r14_multimap_suite.py` | **DONE** |
| Explicit `seat=P0` labeling for `DfaReferenceBot` & scripted bots | `scripts/eval_r14_multimap_suite.py` (done); `eval_v5_scoreboard.py` (pending R14 Stage 0) | **PARTIAL** |
| Export `pair_scores` + non-null exploiter `ci_lo`/`ci_hi` in `scorecard.json` | `scripts/eval_v5_scoreboard.py`, `scripts/run_nash_psro.py`, `rl/nash_psro.py` | **TODO (R14 Stage 0)** |
| Fix `seed_ab == seed_ba` in legacy H2H evaluators | `scripts/eval_v5_scoreboard.py`, `scripts/eval_v4_vs_v5_h2h.py` | **TODO (R14 Stage 0)** |
| Pass `cells` + `seat_skew_pp` into `PayoffMatrixCache` & `export_v5_payoff_json` | `scripts/run_nash_psro.py`, `rl/nash_psro.py` | **TODO (R14 Stage 0)** |
| Mirror-balanced `DfaReferenceBot` cell option in PSRO payoff matrix | `scripts/eval_v5_scoreboard.py`, `scripts/run_nash_psro.py` | **TODO (R14 Stage 0)** |
| Default `sim2real=True` + align `GATE_EXPLOITABILITY = 0.68` | `scripts/eval_v5_scoreboard.py`, `scripts/eval_v4_vs_v5_h2h.py`, `scripts/run_nash_psro.py` | **TODO (R14 Stage 0)** |
