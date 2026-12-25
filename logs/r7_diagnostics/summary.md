# R7 Cheap Diagnostics (Section 3) — Unified Summary & Section 4 Gating

- **Timestamp (UTC):** `2026-12-24T23:20:00Z`
- **Simulator:** `btdb-sim-v2026.5-parity` (`sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`, `v4-mask-2026.5-ace2s-24sends`, `v5-mask-2026.5-tgt1.5s-ace2s-24sends`)
- **Integrity Checks:** `0` edits to `crates/btdb-sim/`, `crates/btdb-py/`, or `data/*.toml`; `0` NaN/Inf across all `3` JSON reports and `5` JSONL files (`8,057` rows); actor freeze assertion exact (`max(|actor_after - actor_before|) == 0.0`).

---

## Executive Verdicts

| Diagnostic | Headline Verdict | Key Metric(s) | Report |
| :--- | :--- | :--- | :--- |
| **#1 Mixture Exploitability** | **`INTERMEDIATE_75_TO_90_MIXED_CYCLING_AND_SHARED_HOLE`** *(same-sim `v2026.5` pair `<= 75%`!)* | Full 4-mix worst exploiter: **`77.03%`** `[75.1, 79.0]` (`mix_exp_s2`), `76.75%` `[74.6, 78.8]` (`mix_exp_s1`); neither `>= 90%` by U300 (`40.5%` / `56.7%` at U300). On the two same-sim `v2026.5` policies (`s1_stage2` + `s2_stage2`): **`64.75%`** `[61.3, 68.1]` and **`71.50%`** `[68.5, 74.5]` (both `<= 75%`!). | [mixture_exploitability_report.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r7_diagnostics/mixture_exploitability_report.md) |
| **#2 `v2026.5` Feasibility + 4-Arm Free-Asset Probe** | **`FARMING_WORTH_TARGETING`** | **2A:** `DFAReferenceController` crushes `s2_stage2_unlocked` **`91.00%`** `[88.0, 93.8]` (`364-0-36`, R20+ `55.0%`) and `exp_e2_cross_vs_s2_stage2` **`99.25%`** `[98.2, 100.0]` (`397-0-3`), and goes even vs `c3_t256_fork25` (`49.50%`) and `exp_v4_vs_v5_3c` (`47.50%`). **2B:** Free `2-0` Farm gains **`+30.31 pp` to `+77.62 pp`** on **`3/3`** opps (mean **`+46.94 pp`**, all Holm `p = 0.0009`), beating `equal_cash` (`+37.50 pp`) by `+9.44 pp` and `equal_defense` (`+1.87 pp`) by `+45.07 pp`! | [feasibility_free_asset_report.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r7_diagnostics/feasibility_free_asset_report.md) |
| **#3 Frozen-Policy Critic Refit (`v5_3c`)** | **`FAIL_PARTIAL_CALIB_OK_BUT_LOW_DV_CORR`** *(FAIL overall — do NOT enable search)* | Held-out R5–R9 calibration **PASSED**: `|V - WR|` dropped `0.205 -> 0.044` (all 5 opps) and `0.341 -> 0.044` (3 R6 opps; `exp_v4_vs_v5_3c` `0.898 -> 0.000`). Alive-only `r(dV, dWR)` **FAILED**: pooled all-5 `r(dV1) = +0.094` `[+0.005, +0.184]`, `r(dV5) = +0.051` `[-0.004, +0.138]` (target `>= 0.30`). | [critic_refit_report.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r7_diagnostics/critic_refit_report.md) |

---

## Diagnostic #1 — Mixture Exploitability (`400` Mirrored Games/Cell, Seeds `103001..103200`)

- **Uniformity Verified (`--pfsp-uniform`):** `mix_exp_s1` played `25.7% / 24.7% / 27.5% / 22.1%` games across the 4 mixture members; `mix_exp_s2` played `18.8% / 24.3% / 30.2% / 26.6%`.
- **Single-policy cycling vs shared hole:**
  - Single-policy exploitability of `s2_stage2` was `88.62%` (`E1_self`) / `98.25%` (`E2_cross`).
  - Against the uniform 4-model mixture, worst exploiter dropped to **`77.03%`** (`1225-15-360`, `[75.1, 79.0]`) and **`76.75%`** (`1223-10-367`, `[74.6, 78.8]`), with `upd_to_90% = 620 / None` (`mix_exp_s1`) and `None / None` (`mix_exp_s2`) — nowhere near `90%` by U300.
  - **Crucial same-sim split:** Against the two same-sim `v2026.5` models (`s1_stage2` + `s2_stage2`, 800 games/exploiter), exploitability dropped to **`64.75%`** `[61.3, 68.1]` (`mix_exp_s1`) and **`71.50%`** `[68.5, 74.5]` (`mix_exp_s2`) — **both `<= 75%`!** The 4-model average exceeded `75%` solely because out-of-sim legacy `v2026.4` `c3_t128_fork25` (no `GroupedRainbows` action, weak R11/R12 Zebra defense under `v2026.5`) lost `93.25%` / `90.25%`.
  - **All 3,200 mixture-eval games still ended R10–R15** (`0` games reached R16+): top sends were `SendSpacedPinks/Blacks/Whites`, `SendGroupedZebras` (`8.25/g`), and `SendGroupedRainbows` (`5.00/g`).

| Exploiter | Full 4-Mix (1,600g) | Same-Sim `v2026.5` (800g) | Legacy `v2026.4` (800g) | `s1_stage2` | `s2_stage2` | `c3_t128_fork25` | `c3_t256_fork25` | `upd_to_90%` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mix_exp_s1` | **76.75%** [74.6, 78.8] | **64.75%** [61.3, 68.1] | 88.75% [86.5, 90.9] | 61.88% | 67.62% | 93.25% | 84.25% | 620 (1st) / None |
| `mix_exp_s2` | **77.03%** [75.1, 79.0] | **71.50%** [68.5, 74.5] | 82.56% [79.8, 85.3] | 76.75% | 66.25% | 90.25% | 74.88% | None / None |

---

## Diagnostic #2 — `v2026.5` Feasibility + 4-Arm CRN Free-Asset Probe

### Part 2A: `DFAReferenceController` (`400` Mirrored Games/Cell, Seeds `103201..103400`)

| Opponent | W-D-L | DFA WR% [95% CI] | AvgR | R20+% | UpgFarmP1/g | Max 2-0+/g | SMFC/g |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `s2_stage2_unlocked` (`v2026.5`) | 364-0-36 | **91.00%** [88.0, 93.8] | 19.43 | 55.0% | 6.79 | 2.90 | 2.33 |
| `exp_e2_cross_vs_s2_stage2` (`v2026.5` R13 Rainbow exp) | 397-0-3 | **99.25%** [98.2, 100.0] | 19.13 | 13.0% | 6.05 | 3.00 | 2.45 |
| `c3_t256_fork25` (`v2026.4`) | 198-0-202 | **49.50%** [44.8, 54.2] | 17.64 | 24.0% | 6.74 | 2.34 | 1.50 |
| `exp_v4_vs_v5_3c` (`v2026.4` R11 Lead+Zebra exp) | 190-0-210 | **47.50%** [42.5, 52.2] | 15.07 | 2.5% | 6.22 | 1.70 | 0.18 |

- Upgraded-farm DFA (`2-0+` Plantations -> SMFC) is **100% viable on `btdb-sim-v2026.5-parity`**, dominating both `v2026.5` neural policies (`91.0%` vs `s2_stage2`, `99.25%` vs the R13 Rainbow exploiter). Its losses against `exp_v4_vs_v5_3c` are concentrated at R11–R12 (`141/210` losses on Lead+Zebra), and against `c3_t256_fork25` at R13–R14 (`71/202`) and R18 MOABs (`77/202`).

### Part 2B: 4-Arm CRN Free-Asset Probe on `s2_stage2_unlocked` (`100` R4–R8 Roots/Opp × `R=8` CRN Rollouts)

- Exact `$3,000` parity in `v2026.5`: `free_2_0_farm` (`$1,100+$400+$1,500 = $3,000`), `equal_cash` (`+$3,000`), `equal_defense` (`4-1` Juggernaut `$2,990` + `$10` cash = `$3,000`).

| Opponent | `control` WR% | `free_2_0_farm` ΔWR [95% CI] (Holm p) | `equal_cash` ΔWR [95% CI] (Holm p) | `equal_defense` ΔWR [95% CI] (Holm p) |
| :--- | ---: | :---: | :---: | :---: |
| `c3_t256_fork25` | 65.06% | **+30.31pp** [+26.75, +34.00] (0.0009) | +22.19pp [+17.25, +27.06] (0.0009) | -22.75pp [-30.63, -14.75] (0.0009) |
| `c3_t128_fork25` | 43.75% | **+32.88pp** [+26.81, +38.88] (0.0009) | +30.00pp [+22.87, +36.69] (0.0009) | -12.44pp [-19.31, -5.19] (0.0011) |
| `exp_e2_cross_vs_s2_stage2` | 1.50% | **+77.62pp** [+74.06, +81.12] (0.0009) | +60.31pp [+55.50, +65.00] (0.0009) | +40.81pp [+34.62, +47.25] (0.0009) |
| **Pooled Mean (3 opps)** | **36.77%** | **+46.94 pp** (`3/3 >= +10pp`) | **+37.50 pp** | **+1.87 pp** |

- **Decisive interpretation:** Once a `2-0` Plantation is on the board by R4–R8, even `s2_stage2` (which never upgrades farms itself: `UpgFP1 = 0.000`) converts it into **`+30.3 to +77.6 pp`** WR — **beating `$3,000` instant cash by `+9.44 pp` on average** (`+17.31 pp` against the `98.25%` exploiter!). Note the mechanism: `AvgR` stays `12.58–13.00` (`R20+ = 0.0%`), and `SellFarm/g` rises `+0.81 to +1.16/g` — `s2_stage2` harvests `$420/round` from the `2-0` Plantation and sells it on R13 (`$2,400` sellback) to overpower the opponent. Meanwhile, `equal_defense` (`4-1` Juggernaut) actually **hurts** vs `c3_t256` (`-22.75 pp`) and `c3_t128` (`-12.44 pp`) because a Juggernaut generates `$0/round` and induces OOD behavior (`SellFarm` drops `2.0 -> 1.6`).

---

## Diagnostic #3 — Frozen-Policy MC Critic Refit on `v5_3c` (`14,336` Complete Episodes)

- **Calibration (`|V - WR|`, target `<= 0.15`): PASS.**
  - Pooled all 5 opponents (`599` held-out R5–R9 roots, `R=8`): `0.205 -> 0.044` (`BCE: 0.781 -> 0.102`).
  - Pooled 3 R6 opponents (`359` roots): `0.341 -> 0.044` (`BCE: 1.301 -> 0.134`). Specifically on `exp_v4_vs_v5_3c` (0% WR, in refit train pool, tested on held-out seeds `101001..101120`), `|V - WR|` collapsed from `0.898 -> 0.000` (`BCE: 3.418 -> 0.000`).
  - **Honest caveat on the 2 strictly held-out V4 exploiters (`c3_post_e2_cross_t256`, `exp_e2_cross_vs_s2_stage2`):** `v5_3c` already beats both `99.9–100.0%` (they were trained to exploit V4, not `v5_3c`), so their low `|V - WR|` (`0.045`) does NOT prove zero-shot OOD threat recognition against an unseen `v5_3c`-killer.
- **Alive-Only Action Sensitivity (`r(dV, dWR)`, target `>= 0.30`): FAIL.**
  - Pooled all 5 opponents (`N = 2,346` alive pairs at step 5): `r(dV_1, dWR) = +0.050 -> +0.094` `[+0.005, +0.184]`, `r(dV_5, dWR) = +0.073 -> +0.051` `[-0.004, +0.138]`.
  - Pooled 3 R6 opponents (`N = 1,496`): `r(dV_1) = +0.056`, `r(dV_5) = +0.054`. Even on `v4_macro_v1` (where `v5_3c` has a genuine 90/10 split), `r(dV_5)` *dropped* from `+0.220 -> +0.095` and `PlaceFarm` `r(dV_5)` *dropped* from `+0.231 -> +0.084`!
  - **Diagnosis:** With a frozen deterministic-outcome policy (`0%` vs `exp_v4_vs_v5_3c`, `90–100%` vs other V4s), an MC value head `V^\pi(s)` optimizes BCE by becoming an **opponent-identity classifier**, saturating near `0.000` or `0.97` regardless of single-action perturbations (`dV ≈ 0`). It is NOT yet sensitive enough to guide lookahead search (`r < 0.10` vs `>= 0.30` gate).

---

## Section 4 Gating Recommendations (Next Training Run)

1. **Move to Nash-Weighted Population Training (YES — strongly supported by Diagnostic #1):**
   - Same-sim `v2026.5` mixture exploitability (`64.75%` / `71.50%`) already clears the `<= 75%` cycling threshold (and full 4-mix is `76.75% / 77.03%`, down from `88.6–98.3%` single-policy, with zero U300 90% hits).
   - Run Nash-weighted population training (`>= 2` seeds, fixed PFSP `floor=0.005, uniform_mix=0.05`, aligned `--updates`, same-sim `v2026.5` league members prioritized; evaluate both single-policy and Nash-mixture exploitability).
2. **Target Upgraded Farming via Annealed Start-State `2-0` Farm Grant OR Clean Rush-Lock (YES — strongly supported by Diagnostic #2):**
   - Diagnostic #2 proved decisively that `2-0` Plantations are economically dominant on `v2026.5` (`+46.94 pp` vs control, `+9.44 pp` over `$3,000` instant cash; `DFAReferenceController` beats `s2_stage2` `91.0%` and `E2_cross` `99.25%`).
   - **Recommended first A/B (`>= 2` seeds):** Test an **annealed full-rules start-state `2-0` farm grant (`1 -> 0`, `>= 400` updates at `0`)** with a matched **no-grant control** (cleanest test of whether crossing the early `$1,100/$400/$1,500` purchase valley lets RL learn to build and retain `2-0+` farms under 100% full rules, without R18 cliff artifacts!). Alternatively, if rerunning rush-lock, enforce `--mode 0` (or Rust bot masking), fresh init/higher entropy, randomized unlock past R18 (covering `Moab`/`FastCooldownCeramic`), expose `ep_locked`, and run a matched no-lock control.
3. **Keep Inline Gumbel Search OFF & Inspect Critic Features / Action-Value Signal (REQUIRED by Diagnostic #3):**
   - Diagnostic #3 FAILED the alive-only `r(dV, dWR) >= 0.30` gate (`+0.051` / `+0.094`), even with exact complete-episode MC targets (`gamma=1.0, lambda=1.0`).
   - Do **NOT** re-enable inline Gumbel search or launch a search/lambda sweep yet. Keep `--search-every 0` and focus next on Nash population + farming curriculum; revisit critic action-sensitivity (e.g., training critic on diverse mixed-outcome self-play/off-policy data or inspecting opponent-history/action-effect features) only before any future search work.
