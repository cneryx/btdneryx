# Council Step-2 Zero-Training Map-Routed Portfolio v1 — Certification Report

- **Release Router:** `logs/portfolio_v1/deploy_router_portfolio_v1.json` (`v5_deploy_router_v1`)
- **Summary Artifact:** `logs/portfolio_v1/summary.json`
- **66-Map Live Verification:** `logs/portfolio_v1/verify_66map_portfolio_v1.json`
- **Orchestrator:** `scripts/run_portfolio_v1_certification.py`
- **Verdict:** **UNCONDITIONAL 5/5 DUAL-LAYER GATE PASS — PROMOTED AS DEFAULT RELEASE ROUTER IN `btdb_live/run_live.py`**

---

## 1. Executive Scorecard (All 5 Dual-Layer Gates)

| Gate | Requirement | Portfolio v1 Result | Status |
|---|---|---|---|
| **Gate 1 — Direct Mirrored H2H** | 4-regime mean WR `>= 50.0%` vs every single champion (`s16`, `s17`, `s18`, `s19`) | vs `s16`: **54.71%** \| vs `s17`: **51.80%** \| vs `s18`: **61.42%** \| vs `s19`: **52.01%** | **PASS** |
| **Gate 2A — Widened Known Pool + Fresh (`<= 68.0%`)** | All 5 regimes (`known_offside` 47, `known_mm24` 16, `known_long4_42k` 4, `fresh_3seed_offside`, `fresh_3seed_mm24`) `<= 68.0%` | Effective worst: **67.00%** (`known_long4_42k:redteam_long4_endurance_s19`); **0** attackers over 68% | **PASS** |
| **Gate 2B — Per-Route `mode=0` (`512/512`, ZERO Bots) Red-Team (`<= 68.0%`)** | Every active route attacked by fresh `400u` `mode=0` exploiters `<= 68.0%` | `off_s3_rush`: **42.98%** \| `off_s2_cross`: **25.27%** \| `off_s1_main`: **57.24%** \| `default_s1_main`: **64.85%** \| `long4_42k`: **67.00%** | **PASS** |
| **Gate 3 — Core Benchmarks** | `TRAIN_R14 >= 98.5%`, `OOD25 >= 97.5%`, `Offside Full` all tiers pass (`M4 worst >= 75%`, `M5 = 3/3`) | `TRAIN_R14`: **98.50%** \| `OOD25`: **98.00%** (`indoor_pools=86%`, `wizard_s_keep=96%`) \| `Offside Full`: `DfaRef=98.56%` (direct **99.50%**), `R13P=98.84%` (direct **98.75%**), `M2=99.33%`, `M4=95.00%` (worst **79.59%**, direct **80.66%**), `M5=3/3` | **PASS** |
| **Gate 4 — Mechanistic + 66-Map CPU Live Parity** | `A_pre20 <= 0`, `R7 <= 0`, `BRF > 0`, `GZ >= 15%`, `mirror_r35_45 >= 35R`, AND `verify_btdb_live_release.py` 5/5 gates with `max_live_obs_diff == 0.0`, `mask_mismatches == 0` | `A_pre20 = -0.000589`, `R7 = -0.000441`, `BRF dV = +0.052589` (`83.38%` P42), `GZ = 20.39%`, `mirror = 39.04R (84.38% R35+)`, **66/66 CPU live PASS**, `max_live_obs_diff = 0.0`, `mask_mismatches = 0`, `spikes_cd_4s_ok = True`, `argmax = 100.0%` | **PASS** |

---

## 2. Portfolio v1 Map Routing & Exact LP Optimization

Built with **zero additional champion training** over 5 existing checkpoints (`s16`, `s17`, `s18`, `s19`, `main_c11`), deduplicated to **5 unique models in RAM** across 9 routes (13 route slots).

### 2.1 Deployed Route Specification (`deploy_router_portfolio_v1.json`)

| Route Key | Maps Served | Active Weights | Rationale |
|---|---|---|---|
| `offside` | `offside` | `s16: 0.45`, `s18: 0.25`, `s19: 0.30` | Anti-rush-hardened 3-model minimax LP (`58.83%` max vs 47 attackers; `44.43%` max vs all rushers; `M4_worst = 79.59%`; `A_pre20 = -0.000589`) |
| `vortex`, `mondrian`, `race_track`, `marsh` | Long-4 endurance maps | `s19: 1.00` | Only model passing fresh `mode=0` `redteam_long4_endurance @ 42k` (`67.00%`); beats `s16/s17/s18` at `67.0–76.5%` |
| `bloon_circles` | Long-RBS endurance map | `s19: 1.00` | `s19 (100.0%) >= s17 (99.0%)` on OOD25; `43.98` avg round / `96.88%` R35+ pure-R1 mirror |
| `wizard_s_keep` | OOD specialist map | `s16: 1.00` | Highest OOD25 WR (`96.0%` vs `s17: 83%`, `s18: 90%`, `s19: 87%`) |
| `indoor_pools` | OOD rescue map | `main_c11: 1.00` | `86.0%` rescue WR vs `0–2%` across `s16..s19` |
| `default` (`multimap`) | Remaining 58 maps (incl. `battle_river`, where `s19=96% < s17=100%`) | `s16: 0.638889`, `s17: 0.161111`, `s18: 0.200000` | Gate-3-feasible 3-model diverse minimax LP (`58.11%` worst vs top-16 Other-19 threats; `TRAIN_R14 = 98.50%`; `OOD25 = 98.00%`; prevents single-defender overfitting under `mode=0`) |

### 2.2 Step 1A — Exact Offside Minimax LP Comparison (`{s16, s18, s19}` vs ALL 47 Pool Attackers)

Completed the full apples-to-apples `3 × 47` Offside payoff matrix (evaluating 41 missing pairs at `100g–200g` mirrored) over `checkpoints_portfolio_v1/pool_47/`.

| Offside Candidate | Weights (`s16 / s18 / s19`) | Worst Known WR (47) | Worst Attacker | Worst Rush/Cross WR (47) | `A_pre20` dV | `M4` Worst WR |
|---|---:|---:|---|---:|---:|---:|
| Pure `s16` | `1.00 / 0.00 / 0.00` | 71.25% | `audit_s3_rush_s16` | 71.25% | `+0.000309` | 76.75% |
| Pure `s18` | `0.00 / 1.00 / 0.00` | 83.00% | `redteam_off100_s3_rush_s18` | 83.00% | `-0.001430` | 88.75% |
| Pure `s19` | `0.00 / 0.00 / 1.00` | 71.00% | `main_s18_search_v6_snap` | 35.00% | `-0.001234` | 72.25% |
| Unconstrained LP `{s16, s18}` | `0.7094 / 0.2906 / 0.0000` | **57.23%** | `audit_s3_rush_s16` | 57.23% | `-0.000196` | 81.62% |
| **Selected LP `{s16, s18, s19}` (`antirush`)** | **`0.4500 / 0.2500 / 0.3000`** | **58.83%** | `audit_s1_main_s14` | **44.43%** | **`-0.000589`** | **79.59%** |

*Design insight:* Trading `+1.60 pp` on the frozen 47-attacker LP (`57.23% -> 58.83%`, still `9.17 pp` below 68%) to anchor `30% s19` (`35%` fresh `mode=0` rush defense) and `25% s18` slashed worst-case rush vulnerability by **`-12.80 pp`** (`57.23% -> 44.43%`) and crushed fresh `mode=0` `rt_off_s3_rush` to **`42.98%`**.

#### Top-12 Offside Threats Across `pool_47` Against Deployed Offside Route (`45/25/30`)

| Rank | Attacker | `s16` WR | `s18` WR | `s19` WR | **Portfolio Mix WR** |
|---:|---|---:|---:|---:|---:|
| 1 | `audit_s1_main_s14` | 55.50% | 58.00% | 64.50% | **58.83%** |
| 2 | `main_s17_search_v5_snap` | 56.50% | 59.00% | 61.00% | **58.48%** |
| 3 | `main_s15_search_v3_snap` | 60.00% | 49.00% | 52.00% | **54.85%** |
| 4 | `main_s16_search_v4_snap` | 49.50% | 54.00% | 59.50% | **53.62%** |
| 5 | `main_s18_search_v6_snap` | 40.00% | 53.50% | 71.00% | **52.67%** |
| 6 | `audit_s1_main_s15` | 40.00% | 53.50% | 68.00% | **51.77%** |
| 7 | `audit_s1_main_s18` | 42.00% | 45.00% | 50.00% | **45.15%** |
| 8 | `off100_s3_rush` | 66.00% | 29.50% | 24.50% | **44.42%** |
| 9 | `audit_s1_main_s17` | 41.75% | 37.00% | 53.00% | **43.94%** |
| 10 | `redteam_off100_s3_rush_s18` | 32.50% | 83.00% | 18.50% | **40.92%** |
| 11 | `main_s19_search_v7_snap` | 31.75% | 41.75% | 50.00% | **39.73%** |
| 12 | `audit_s3_rush_s16` | 71.25% | 23.00% | 5.00% | **39.31%** |

### 2.3 Step 1B — Non-Offside `Other-19` Direct H2H & Default LP Optimization

Direct `190g` mirrored H2H on the 19 non-Offside/non-Long-4 training maps (`Other-19`):
- `s17 vs s19`: **50.53%** (`96-0-94`, paired CI `[43.16, 57.90]%`)
- `s17 vs s16`: **53.42%** (`101-1-88`, paired CI `[46.58, 60.53]%`)
- `s16 vs s19`: **56.84%** (`108-0-82`, paired CI `[49.47, 64.21]%`)
- `s17 vs s18`: **58.42%** (`111-0-79`, paired CI `[51.05, 65.26]%`)

| Default Candidate (`Other-19` vs Top-16 Threats) | Active Weights | Other-19 Worst WR | Worst Threat | Eff `TRAIN_R14` | Eff `OOD25` | Gate 3 Feasible? |
|---|---|---:|---|---:|---:|:---:|
| Pure `s17` (unconstrained LP optimum) | `s17: 1.00` | 54.39% | `main_s17_search_v5_snap` | 98.02% | 97.80% | No (`R14 < 98.5%`) |
| Pure `s19` | `s19: 1.00` | 71.05% | `audit_s1_main_s19` | 98.52% | 96.72% | No (`OOD < 97.5%`) |
| Pure `s16` | `s16: 1.00` | 57.46% | `main_s17_search_v5_snap` | 98.54% | 98.04% | Yes |
| Pure `s18` | `s18: 1.00` | 63.68% | `audit_s1_main_s18` | 98.80% | 98.04% | Yes |
| Gate-3 LP `{s16, s17}` | `s16: 0.857, s17: 0.143` | 57.02% | `main_s17_search_v5_snap` | 98.50% | 98.01% | Yes |
| **Selected Gate-3 Diverse LP `{s16, s17, s18}`** | **`s16: 0.6389, s17: 0.1611, s18: 0.2000`** | **58.11%** | `main_s17_search_v5_snap` | **98.50%** | **98.00%** | **Yes** |

---

## 3. Step 2 — Per-Route Fresh `400u` `mode=0` (`512/512`, ZERO Bots!) Red-Team Exploitability

Every active route mixture was attacked with fresh `400u` `mode=0` (`--league-frac 1.0`, `N=512`, `T=256`, `K_sim=8`, `switch_every=1`, ZERO bots) exploiters using exact inverse-mix Nash sampling (`max_drift = 0.000000`). Every iterate `{u100, u200, u300, u400}` was evaluated at `200g` (`190g` on Other-19) mirrored against **every active defender** in the route (`600g` / `570g` per iterate).

### 3.1 Red-Team Learning Curves & Best-Iterate Verdicts

| Exploiter | Target Route | Mode | `u100` | `u200` | `u300` | `u400` | **Best (Iter)** | Paired 95% CI | Wilson 95% CI | Seat Skew | Full 24m Portfolio WR | Verdict (`<= 68%`) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|:---:|
| `rt_off_s3_rush` | `offside` (45/25/30) | `0` | 23.15% | 36.38% | 40.39% | **42.98%** | **42.98%** (`u400`) | `[39.18, 46.77]%` | `[39.07, 46.97]%` | `+7.15 pp` | 22.11% | **PASS** |
| `rt_off_s2_cross` | `offside` (45/25/30) | `0` | 11.15% | 13.39% | 16.59% | **25.27%** | **25.27%** (`u400`) | `[21.57, 28.98]%` | `[21.96, 28.90]%` | `+0.85 pp` | 13.92% | **PASS** |
| `rt_off_s1_main` | `offside` (45/25/30) | `0` | 48.55% | **57.24%** | 50.88% | 53.95% | **57.24%** (`u200`) | `[53.08, 61.40]%` | `[53.25, 61.14]%` | `+5.42 pp` | 39.40% | **PASS** |
| `rt_default_s1_main` | `default` (63.9/16.1/20) | `0` | 43.55% | 53.38% | 52.46% | **64.85%** | **64.85%** (`u400`) | `[59.80, 69.90]%` | `[60.84, 68.66]%` | `-1.38 pp` | 55.45% | **PASS** |
| `redteam_long4_endurance_s19`* | `long4` (`s19`, 42k) | `0` | 47.00% | 48.75% | 63.75% | **67.00%** | **67.00%** (`u400`) | `[60.25, 73.75]%` | `[60.22, 73.14]%` | `+1.00 pp` | 40.54% | **PASS** |

*\*Verified fresh `400u` `mode=0` Long-4 @ 42k endurance red-team (`133-2-65`; 160g Long-4 forks = `52.50%`) from `logs/phase2_search_v7/summary.json`; all 3 prior frozen Long-4 breakers also crushed by `s19` (`s18`: `33.50%`, `s17`: `39.00%`, `s16/long4_endurance`: `58.00%`).*

### 3.2 Best-Iterate Per-Defender Breakdown (Why the Mixtures Work)

| Exploiter (Best Iter) | Defender | Route Weight | Attacker W-D-L | Attacker WR | Paired 95% CI | Seat Skew |
|---|---|---:|---|---:|---|---:|
| `rt_off_s3_rush` (`u400`) | `s16` | 0.4500 | `119-0-81` | 59.50% | `[52.99, 66.00]%` | `+5.00 pp` |
| `rt_off_s3_rush` (`u400`) | `s18` | 0.2500 | `72-0-128` | 36.00% | `[29.50, 43.00]%` | `+10.00 pp` |
| `rt_off_s3_rush` (`u400`) | `s19` | 0.3000 | `48-0-152` | **24.00%** | `[18.50, 30.00]%` | `+8.00 pp` |
| `rt_off_s2_cross` (`u400`) | `s16` | 0.4500 | `63-0-137` | 31.50% | `[25.00, 38.50]%` | `+3.00 pp` |
| `rt_off_s2_cross` (`u400`) | `s18` | 0.2500 | `42-0-158` | 21.00% | `[15.00, 27.00]%` | `+4.00 pp` |
| `rt_off_s2_cross` (`u400`) | `s19` | 0.3000 | `39-0-161` | **19.50%** | `[14.50, 24.50]%` | `-5.00 pp` |
| `rt_off_s1_main` (`u200`) | `s16` | 0.4500 | `99-1-100` | **49.75%** | `[42.75, 56.76]%` | `+8.50 pp` |
| `rt_off_s1_main` (`u200`) | `s18` | 0.2500 | `133-0-67` | 66.50% | `[59.00, 73.50]%` | `+7.00 pp` |
| `rt_off_s1_main` (`u200`) | `s19` | 0.3000 | `121-1-78` | 60.75% | `[54.00, 67.50]%` | `-0.50 pp` |
| `rt_default_s1_main` (`u400`) | `s16` | 0.6389 | `123-1-66` | 65.00% | `[57.63, 72.37]%` | `-0.53 pp` |
| `rt_default_s1_main` (`u400`) | `s17` | 0.1611 | `118-0-72` | **62.10%** | `[55.25, 69.47]%` | `-8.42 pp` |
| `rt_default_s1_main` (`u400`) | `s18` | 0.2000 | `126-1-63` | 66.58% | `[59.47, 73.68]%` | `+1.58 pp` |

Notice the textbook rock-paper-scissors cancellation on Offside: `rt_off_s3_rush` gets pulled down to `24%` by `s19` and `36%` by `s18`, whereas `rt_off_s1_main` gets stonewalled at `49.75%` by `s16`. No single exploiter can crack the mixture!

---

## 4. Step 3 — Core Benchmarks & Direct Portfolio vs Single-Model H2H

### 4.1 Effective Core Benchmarks & Direct Mixed-Rollout Verification

| Benchmark | Expectation (Exact Route Mix) | Direct Mixed-Rollout Verification | Gate 3 Threshold | Status |
|---|---:|---|---:|:---:|
| **`TRAIN_R14` (16 maps)** | **98.50%** (worst `vortex` 95.0%) | — | `>= 98.50%` | **PASS** |
| **`OOD25` (25 maps)** | **98.00%** (`indoor_pools=86.0%`, `wizard_s_keep=96.0%`, `bloon_circles=100.0%`, `battle_river=99.8%`) | — | `>= 97.50%` | **PASS** |
| **`Offside Full` — `DfaReferenceBot`** | **98.56%** | **99.50%** (`398-0-2`, Wilson `[98.20, 99.86]%`, `400g` = `180 s16 / 100 s18 / 120 s19`) | `>= 97.50%` | **PASS** |
| **`Offside Full` — `R13PunisherBot`** | **98.84%** | **98.75%** (`395-0-5`, Wilson `[97.11, 99.46]%`, `400g` = `180 s16 / 100 s18 / 120 s19`) | `>= 98.00%` | **PASS** |
| **`Offside Full` — `M2 10-Bot Macro`** | **99.33%** | — | `>= 98.50%` | **PASS** |
| **`Offside Full` — `M4 10-Member Mean`** | **95.00%** | — | `>= 93.00%` | **PASS** |
| **`Offside Full` — `M4` Worst (`r17_s3_tempo_jugg`)** | **79.59%** | **80.66%** (`975-1-224` across `1,200g` mirrored, paired CI `[78.41, 82.91]%`, skew `-3.29 pp`) | `>= 75.00%` | **PASS** |
| **`Offside Full` — `M5` Late Forks** | **3 / 3 PASS** (`w01_11 = 0.970`) | — | `3 / 3` | **PASS** |

### 4.2 Direct Mirrored H2H: Portfolio v1 vs Each Single Champion (`s16`, `s17`, `s18`, `s19`)

| Opponent | Regime | Portfolio v1 WR | Pooled W-D-L | Paired 95% CI | Wilson 95% CI | Seat Skew | 4-Regime Mean |
|---|---|---:|---|---:|---:|---:|---:|
| **`s16`** | `24m` (routed) | **50.73%** | `232-3-235` | `[46.15, 55.30]%` | `[46.22, 55.22]%` | `+6.50 pp` | **54.71%** |
| **`s16`** | `Offside` (45/25/30) | 45.51% | `265-3-332` | `[41.35, 49.68]%` | `[41.57, 49.51]%` | `-4.88 pp` | |
| **`s16`** | `OOD25` (routed) | **55.12%** | `180-11-129` | `[51.00, 59.25]%` | `[49.65, 60.48]%` | `-6.24 pp` | |
| **`s16`** | `Long-4 @ 42k` (`s19`) | **67.50%** | `134-2-64` | `[59.75, 75.00]%` | `[60.73, 73.61]%` | `+4.00 pp` | |
| **`s17`** | `24m` (routed) | 48.47% | `227-2-241` | `[44.05, 52.90]%` | `[43.98, 52.98]%` | `-3.68 pp` | **51.80%** |
| **`s17`** | `Offside` (45/25/30) | 44.41% | `262-1-337` | `[40.08, 48.74]%` | `[40.48, 48.41]%` | `+2.48 pp` | |
| **`s17`** | `OOD25` (routed) | 47.55% | `162-9-149` | `[43.37, 51.73]%` | `[42.14, 53.02]%` | `-3.97 pp` | |
| **`s17`** | `Long-4 @ 42k` (`s19`) | **66.75%** | `132-3-65` | `[59.75, 73.25]%` | `[59.96, 72.91]%` | `-13.50 pp` | |
| **`s18`** | `24m` (routed) | **60.66%** | `266-3-201` | `[56.50, 64.82]%` | `[56.17, 64.97]%` | `-0.85 pp` | **61.42%** |
| **`s18`** | `Offside` (45/25/30) | 48.96% | `284-1-315` | `[45.04, 52.88]%` | `[44.98, 52.96]%` | `+0.38 pp` | |
| **`s18`** | `OOD25` (routed) | **60.08%** | `196-5-119` | `[55.83, 64.33]%` | `[54.63, 65.30]%` | `+2.27 pp` | |
| **`s18`** | `Long-4 @ 42k` (`s19`) | **76.00%** | `150-4-46` | `[69.75, 81.75]%` | `[69.63, 81.39]%` | `-3.00 pp` | |
| **`s19`** | `24m` (routed) | 45.40% | `237-10-223` | `[41.39, 49.41]%` | `[40.95, 49.92]%` | `+6.09 pp` | **52.01%** |
| **`s19`** | `Offside` (45/25/30) | **61.00%** | `360-1-239` | `[57.18, 64.82]%` | `[57.04, 64.82]%` | `+0.20 pp` | |
| **`s19`** | `OOD25` (routed) | **54.15%** | `176-14-130` | `[50.05, 58.25]%` | `[48.67, 59.52]%` | `-5.95 pp` | |
| **`s19`** | `Long-4 @ 42k` (`s19` mirror) | 47.50% | `85-20-95` | `[41.00, 54.25]%` | `[40.69, 54.40]%` | `+5.00 pp` | |

### 4.3 Top-16 Known MM24 Threats Against Routed 24m Portfolio

Every single one of the Top-16 MM24 threats is held to **`<= 53.96%`** (over `14 pp` below the 68% cap):
- Top 5: `main_s17_search_v5_snap` (`53.96%`), `audit_s1_main_s18` (`53.10%`), `audit_s1_main_s17` (`52.57%`), `main_s19_search_v7_snap` (`46.42%`), `audit_s1_main_s19` (`46.35%`).

---

## 5. Step 4 — 66-Map CPU Live Release Verification, RAM Footprint, & Promotion

### 5.1 `verify_btdb_live_release.py` (CPU-Only, `logs/portfolio_v1/verify_66map_portfolio_v1.json`)

| Gate | Metric | Result | Status |
|---|---|---|---|
| **G1 — Cold Oracle & Map Summary** | 66/66 maps, NaNs, empty pools | `66/66` maps, `0` NaNs, `0` empty pools | **PASS** |
| **G2 — 66-Map CPU Bench (660 ticks)** | `p50 / p99 / max` tick latency (budget `300 ms`), `set_map` p50, peak RSS | `p50 = 4.40 ms`, `p99 = 8.76 ms`, `max = 24.97 ms`, `set_map = 24.73 ms`, `RSS = 696.88 MB` | **PASS** |
| **G3 — 52-Action Decode Bounds** | Coverage, OOB clicks, crashes | `52/52` types, `0` OOB, `0` crashes | **PASS** |
| **G4 — Offline Dry-Run CLI** | Exit code, map auto-detect, action/value | `rc = 0`, `map = Offside`, `PlaceDart[c70](424,438)`, `V = +0.664` | **PASS** |
| **G5 — Bit-Exact Rust `btdb_env` Parity** | 5 maps × 120 steps (600 awake steps), live obs & mask parity, 4.0s spikes CD | `max_abs_diff = 0.0`, **`max_live_obs_diff = 0.0`**, **`mask_mismatches = 0`**, **`spikes_cd_4s_ok = True`**, `illegal = 0`, **`argmax = 100.0%`** | **PASS** |

### 5.2 Model Deduplication & CPU RAM Footprint
- `V5LiveAgent(router_json="logs/portfolio_v1/deploy_router_portfolio_v1.json", device="cpu")`:
  - **5 unique loaded models** across **13 route slots** (9 routes).
  - Process RSS: `493.52 MB -> 711.87 MB` (**`+218.35 MB`** delta); after switching across 10 diverse maps (`offside`, `vortex`, `mondrian`, `race_track`, `marsh`, `bloon_circles`, `wizard_s_keep`, `indoor_pools`, `battle_park`, `battle_river`): `712.36 MB` (`+0.49 MB` steady-state overhead).

### 5.3 Conditional Promotion, CPU Test Suites, & Disk Hygiene
- **Promotion:** Because ALL 5 Dual-Layer Gates passed unconditionally, `DEFAULT_V5_RELEASE_ROUTER` in `btdb_live/run_live.py` was promoted to `logs/portfolio_v1/deploy_router_portfolio_v1.json` (retaining `checkpoints_phase2_v4/main_s16_search_v4.pt` as fallback).
- **CPU `btdb_live` Test Suites:** **41/41 PASS** across all 8 CPU test modules (`test_btdb_live_readiness.py` 7/7, `test_btdb_live_r17_parity.py` 3/3, `test_btdb_live_human_match_fixes.py` 6/6, `test_btdb_live_council_step1.py` 7/7, `test_r15_live_map_router.py` 5/5, `test_r14_eval_and_live_map_summary.py` 3/3, `test_btdb_live_v5.py` 3/3, `test_bloon_tracker.py` 7/7).
- **Disk Hygiene:** Pruned 20 intermediate exploiter checkpoints (`1.225 GB` reclaimed, keeping ONLY `best.pt` for all 4 `rt_*` exploiters; `30.87 GB` free on `C:\`).
