# Phase 2: Rebaseline `v2026.4` Exploiters + 1-Cycle, 2-Lineage V4 Pilot

- **Generated (UTC):** `2026-12-24T11:07:59Z`
- **Git Rev:** `778138f`
- **Verified `sim_hash`:** `f27207811e27c047313f4a43ca43daf1e2b7b95996af71b18ce0527c1ccd1abc` (`btdb-sim-v2026.4-parity`)
- **V4 Mask Version:** `v4-mask-2026.4-ace2s-24sends`
- **Eval Protocol:** `200` fresh unused matched seeds (`99001..99200`) x `2` seats = `400` mirrored games/cell | native `T=1.0/stoch` | `sim2real=True` | stateless per-env RNG | GRU reset per game | paired-by-seed bootstrap 95% CIs (`5000` resamples).
- **Per-Game JSONL:** `logs/phase2_pilot/games.jsonl`

## 0. Gate Verdict Summary (`G1-G5`)

| Lineage | G1 (Exploitability) | G2 (Pool Strength) | G3 (Decoding Gap) | G4 (Late-Game / Farm) | G5 (Cleanliness) | Overall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pilot_a_lam095` | **FAIL** (worst 99.75%, med R11.0) | **PASS** (trio 98.50%, min7 88.38%) | **PASS** (max +0.75 pp) | **FAIL** (R20+ 0.0%, R22+ 0.0%, UpgF 0.00/g) | **PASS** (maxD 4.0%, Ace 0.75/g) | **FAIL** |
| `pilot_b_lam099` | **FAIL** (worst 95.38%, med R13.0) | **PASS** (trio 99.17%, min7 89.62%) | **PASS** (max +1.50 pp) | **FAIL** (R20+ 0.0%, R22+ 0.0%, UpgF 0.00/g) | **PASS** (maxD 9.0%, Ace 0.23/g) | **FAIL** |

## 1. Training Runs Summary (Stages 1, 2, 3)

| Stage | Run Name | Target / Lineage | Seed | Updates | Learners (`L`) | Transitions | Wall Time (min) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Stage 1 (`v2026.4` Exp) | `c1_e1_self_a` | vs `lam095_s302` (Lin A) | `5101` | `650` | `1024` | `85,196,800` | 8.33 |
| Stage 1 (`v2026.4` Exp) | `c1_e2_cross_a` | vs `lam095_s302` (Lin A) | `5102` | `650` | `1024` | `85,196,800` | 8.39 |
| Stage 1 (`v2026.4` Exp) | `c1_e1_self_b` | vs `lam099_s301` (Lin B) | `5201` | `650` | `1024` | `85,196,800` | 8.33 |
| Stage 1 (`v2026.4` Exp) | `c1_e2_cross_b` | vs `lam099_s301` (Lin B) | `5202` | `650` | `1024` | `85,196,800` | 8.40 |
| Stage 2 (Pilot) | `pilot_a_lam095` | Lin A (`lam=0.95`, `ent=0.002->0.0004`) | `6101` | `800` | `1344` | `137,625,600` | 10.96 |
| Stage 2 (Pilot) | `pilot_b_lam099` | Lin B (`lam=0.99`, `ent=0.001->0.0003`) | `6201` | `800` | `1344` | `137,625,600` | 11.02 |
| Stage 3 (Post Exp) | `post_e1_self_a` | vs `pilot_a_lam095` (Lin A) | `7101` | `650` | `1024` | `85,196,800` | 8.41 |
| Stage 3 (Post Exp) | `post_e2_cross_a` | vs `pilot_a_lam095` (Lin A) | `7102` | `650` | `1024` | `85,196,800` | 8.39 |
| Stage 3 (Post Exp) | `post_e1_self_b` | vs `pilot_b_lam099` (Lin B) | `7201` | `650` | `1024` | `85,196,800` | 8.25 |
| Stage 3 (Post Exp) | `post_e2_cross_b` | vs `pilot_b_lam099` (Lin B) | `7202` | `650` | `1024` | `85,196,800` | 8.29 |

### Stage 2 Final `[PFSP-STATS]`

- **`pilot_a_lam095`:** `[PFSP-STATS@upd=800] exp_g3(s2r=1):ema=90.3%/cum=86.6%(g=3978,st=2632953,sw=9) | exp_macro(s2r=1):ema=87.6%/cum=87.5%(g=2270,st=1632010,sw=6) | prior_self(s2r=1):ema=88.6%/cum=73.1%(g=6785,st=5028898,sw=18) | v4_macro_v1(s2r=1):ema=87.2%/cum=78.1%(g=2582,st=2081326,sw=7) | v4_psro_g3(s2r=1):ema=85.2%/cum=77.8%(g=3944,st=3162306,sw=11) | newest_c1_e1_self(s2r=1):ema=92.4%/cum=66.4%(g=6846,st=5205221,sw=19) | newest_c1_e2_cross(s2r=1):ema=73.3%/cum=41.7%(g=13368,st=9792243,sw=31) | spatial_c2(s2r=1):ema=78.8%/cum=67.3%(g=4347,st=3233043,sw=11) | spatial_c3(s2r=1):ema=50.0%/cum=0.0%(g=0,st=0,sw=0)`
- **`pilot_b_lam099`:** `[PFSP-STATS@upd=800] exp_g3(s2r=1):ema=97.2%/cum=93.9%(g=2081,st=1399640,sw=5) | exp_macro(s2r=1):ema=96.8%/cum=91.5%(g=3537,st=2483102,sw=9) | prior_self(s2r=1):ema=94.3%/cum=82.7%(g=5743,st=4318511,sw=16) | v4_macro_v1(s2r=1):ema=93.2%/cum=88.1%(g=3888,st=2996231,sw=11) | v4_psro_g3(s2r=1):ema=90.0%/cum=83.4%(g=2077,st=1577057,sw=6) | newest_c1_e1_self(s2r=1):ema=92.1%/cum=69.7%(g=12723,st=9377082,sw=33) | newest_c1_e2_cross(s2r=1):ema=86.2%/cum=65.8%(g=10386,st=7618489,sw=28) | spatial_c2(s2r=1):ema=56.5%/cum=51.7%(g=4077,st=2997888,sw=11) | spatial_c3(s2r=1):ema=50.0%/cum=0.0%(g=0,st=0,sw=0)`

## 2. Stage 1 — Rebaselined `v2026.4` Exploiters vs Frozen Step 2a Incumbents (`99001..99200`)

| Exploiter | Target | W-D-L | Score `(W+0.5D)/N` [95% CI] | P0 / P1 | Avg / Med Win R | GrpZebra (R11) /g (%wins) | GrpRainbow (R13) /g (%wins) | Top Sends / Win |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `c1_e1_self_a` | `lam095_s302` | `392-0-8` | **98.00%** [96.50%, 99.25%] | 98.0% / 98.0% | R11.90 / R12 | 9.08 (98.5%) | 0.04 (3.6%) | `SpacedPinks:12.5, SpacedBlacks:11.9, SpacedLeads:11.3, GroupedZebras:9.0` |
| `c1_e2_cross_a` | `lam095_s302` | `400-0-0` | **100.00%** [100.00%, 100.00%] | 100.0% / 100.0% | R11.25 / R11 | 0.12 (11.5%) | 0.61 (12.8%) | `SpacedLeads:8.7, SpacedPinks:4.8, SpacedBlacks:4.5, GroupedReds:0.8` |
| `c1_e1_self_b` | `lam099_s301` | `400-0-0` | **100.00%** [100.00%, 100.00%] | 100.0% / 100.0% | R13.00 / R13 | 0.10 (8.5%) | 8.13 (100.0%) | `GroupedRainbows:8.1, SpacedPinks:3.2, GroupedYellows:2.3, SpacedLeads:0.3` |
| `c1_e2_cross_b` | `lam099_s301` | `399-0-1` | **99.75%** [99.25%, 100.00%] | 100.0% / 99.5% | R11.30 / R11 | 1.17 (63.9%) | 0.88 (23.8%) | `SpacedPinks:20.2, SpacedBlacks:8.0, SpacedLeads:7.8, SpacedWhites:5.5` |

### Stage 1 Exploiter Winning Round Histograms

- **`c1_e1_self_a` vs `lam095_s302`:** `{'10': 3, '11': 118, '12': 189, '13': 80, '14': 2}`
- **`c1_e2_cross_a` vs `lam095_s302`:** `{'10': 3, '11': 346, '13': 51}`
- **`c1_e1_self_b` vs `lam099_s301`:** `{'13': 400}`
- **`c1_e2_cross_b` vs `lam099_s301`:** `{'10': 75, '11': 228, '12': 1, '13': 93, '14': 1, '15': 1}`

## 3. Gate `G1` — Post-Pilot Fresh Exploitability (`<= 75%` or Med Win `>= R18`)

| Exploiter | Pilot Target | W-D-L | Score `(W+0.5D)/N` [95% CI] | P0 / P1 | Avg / Med Win R | GrpZebra (R11) /g (%wins) | GrpRainbow (R13) /g (%wins) | Top Sends / Win |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `post_e1_self_a` | `pilot_a_lam095` | `381-1-18` | **95.38%** [93.38%, 97.25%] | 95.8% / 95.0% | R12.83 / R13 | 1.26 (16.0%) | 4.41 (88.5%) | `SpacedBlacks:5.4, SpacedWhites:5.4, GroupedRainbows:4.4, SpacedPinks:1.6` |
| `post_e2_cross_a` | `pilot_a_lam095` | `399-0-1` | **99.75%** [99.25%, 100.00%] | 100.0% / 99.5% | R10.93 / R11 | 3.40 (90.7%) | 0.00 (0.0%) | `SpacedPinks:16.4, SpacedBlues:15.9, SpacedBlacks:14.1, SpacedLeads:10.6` |
| `post_e1_self_b` | `pilot_b_lam099` | `381-1-18` | **95.38%** [93.12%, 97.38%] | 96.0% / 94.8% | R13.00 / R13 | 1.79 (89.8%) | 3.21 (100.0%) | `SpacedPinks:28.3, SpacedBlacks:11.5, SpacedLeads:5.9, GroupedRainbows:3.2` |
| `post_e2_cross_b` | `pilot_b_lam099` | `180-0-220` | **45.00%** [39.99%, 50.25%] | 44.0% / 46.0% | R10.99 / R11 | 0.18 (1.7%) | 0.04 (0.0%) | `SpacedPinks:26.6, SpacedBlacks:15.4, SpacedWhites:10.4, SpacedLeads:8.6` |

### Post-Pilot Exploiter Winning Round Histograms

- **`post_e1_self_a` vs `pilot_a_lam095`:** `{'9': 1, '10': 2, '11': 15, '12': 26, '13': 337}`
- **`post_e2_cross_a` vs `pilot_a_lam095`:** `{'10': 30, '11': 366, '12': 2, '13': 1}`
- **`post_e1_self_b` vs `pilot_b_lam099`:** `{'13': 381}`
- **`post_e2_cross_b` vs `pilot_b_lam099`:** `{'10': 6, '11': 169, '12': 5}`

## 4. Gate `G2` — Pool Strength & `v2026.4` Baseline Drop Check (`99001..99200`, Native `T=1.0/stoch`)

### 4a. `v2026.4` Frozen Step 2a Incumbent Baselines

| Incumbent | Opponent | W-D-L | Score `(W+0.5D)/N` [95% CI] | AvgR | R20+% | R22+% | `UpgFarmP1`/g | `CycleAcePath`/g |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `lam095_s302` | `v4_macro_v1` | `324-1-75` | **81.12%** [77.38%, 84.50%] | 13.94 | 0.0% | 0.0% | 0.00 | 7.09 |
| `lam095_s302` | `exp_macro` | `398-0-2` | **99.50%** [98.75%, 100.00%] | 10.80 | 0.0% | 0.0% | 0.00 | 0.47 |
| `lam095_s302` | `exp_g3` | `389-0-11` | **97.25%** [95.50%, 98.75%] | 10.57 | 0.0% | 0.0% | 0.01 | 0.43 |
| `lam095_s302` | `v4_psro_g3` | `340-1-59` | **85.12%** [81.50%, 88.50%] | 14.07 | 0.0% | 0.0% | 0.00 | 3.58 |
| `lam095_s302` | `baked_W` | `380-0-20` | **95.00%** [92.75%, 97.00%] | 13.97 | 3.0% | 0.0% | 0.00 | 3.96 |
| `lam099_s301` | `v4_macro_v1` | `325-2-73` | **81.50%** [77.75%, 85.25%] | 15.05 | 0.0% | 0.0% | 0.00 | 6.35 |
| `lam099_s301` | `exp_macro` | `375-1-24` | **93.88%** [91.50%, 96.00%] | 11.21 | 0.0% | 0.0% | 0.00 | 1.66 |
| `lam099_s301` | `exp_g3` | `396-0-4` | **99.00%** [98.00%, 99.75%] | 11.05 | 0.0% | 0.0% | 0.00 | 1.27 |
| `lam099_s301` | `v4_psro_g3` | `304-1-95` | **76.12%** [72.00%, 80.25%] | 15.28 | 0.0% | 0.0% | 0.00 | 4.50 |
| `lam099_s301` | `baked_W` | `211-0-189` | **52.75%** [48.00%, 57.50%] | 18.14 | 45.0% | 0.0% | 0.01 | 33.20 |

### 4b. Pilot Native Scorecard vs Full Pool, Prior Self, `baked_W` Canary, Self-Play, and H2H

| Pilot | Opponent | W-D-L | Score `(W+0.5D)/N` [95% CI] | P0 / P1 | Draw% | AvgR | R20+% | R22+% | `UpgFarmP1`/g | `Max20+`/g | `CycleAcePath`/g |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pilot_a_lam095` | `v4_macro_v1` | `395-0-5` | **98.75%** [97.50%, 99.75%] | 98.0% / 99.5% | 0.0% | 13.21 | 0.0% | 0.0% | 0.00 | 0.00 | 0.30 |
| `pilot_a_lam095` | `exp_macro` | `395-0-5` | **98.75%** [97.50%, 99.75%] | 98.5% / 99.0% | 0.0% | 12.90 | 0.0% | 0.0% | 0.00 | 0.00 | 0.38 |
| `pilot_a_lam095` | `exp_g3` | `392-0-8` | **98.00%** [96.50%, 99.25%] | 98.0% / 98.0% | 0.0% | 12.09 | 0.0% | 0.0% | 0.00 | 0.00 | 1.03 |
| `pilot_a_lam095` | `v4_psro_g3` | `387-0-13` | **96.75%** [94.75%, 98.50%] | 96.5% / 97.0% | 0.0% | 13.14 | 0.0% | 0.0% | 0.00 | 0.00 | 0.59 |
| `pilot_a_lam095` | `c1_e1_self_a` | `386-0-14` | **96.50%** [94.75%, 98.25%] | 95.0% / 98.0% | 0.0% | 12.99 | 0.0% | 0.0% | 0.00 | 0.00 | 0.35 |
| `pilot_a_lam095` | `c1_e2_cross_a` | `353-1-46` | **88.38%** [85.12%, 91.38%] | 88.5% / 88.2% | 0.2% | 12.92 | 0.0% | 0.0% | 0.00 | 0.00 | 2.24 |
| `pilot_a_lam095` | `lam095_s302` | `391-0-9` | **97.75%** [96.25%, 99.00%] | 97.0% / 98.5% | 0.0% | 12.98 | 0.0% | 0.0% | 0.00 | 0.00 | 0.37 |
| `pilot_a_lam095` | `baked_W` | `399-0-1` | **99.75%** [99.25%, 100.00%] | 99.5% / 100.0% | 0.0% | 12.18 | 0.2% | 0.0% | 0.00 | 0.00 | 0.11 |
| `pilot_a_lam095` | `pilot_a_lam095` | `192-16-192` | **50.00%** [50.00%, 50.00%] | 49.5% / 50.5% | 4.0% | 12.98 | 0.0% | 0.0% | 0.00 | 0.00 | 1.55 |
| `pilot_b_lam099` | `v4_macro_v1` | `394-0-6` | **98.50%** [97.25%, 99.50%] | 98.0% / 99.0% | 0.0% | 13.21 | 0.0% | 0.0% | 0.00 | 0.00 | 0.10 |
| `pilot_b_lam099` | `exp_macro` | `399-0-1` | **99.75%** [99.25%, 100.00%] | 100.0% / 99.5% | 0.0% | 13.11 | 0.0% | 0.0% | 0.00 | 0.00 | 0.12 |
| `pilot_b_lam099` | `exp_g3` | `397-0-3` | **99.25%** [98.25%, 100.00%] | 98.5% / 100.0% | 0.0% | 11.97 | 0.0% | 0.0% | 0.00 | 0.00 | 0.14 |
| `pilot_b_lam099` | `v4_psro_g3` | `385-0-15` | **96.25%** [94.25%, 98.00%] | 95.0% / 97.5% | 0.0% | 13.11 | 0.0% | 0.0% | 0.00 | 0.00 | 0.26 |
| `pilot_b_lam099` | `c1_e1_self_b` | `379-0-21` | **94.75%** [92.25%, 97.00%] | 93.5% / 96.0% | 0.0% | 13.00 | 0.0% | 0.0% | 0.00 | 0.00 | 0.31 |
| `pilot_b_lam099` | `c1_e2_cross_b` | `358-1-41` | **89.62%** [86.62%, 92.38%] | 89.0% / 90.2% | 0.2% | 12.93 | 0.0% | 0.0% | 0.00 | 0.00 | 0.60 |
| `pilot_b_lam099` | `lam099_s301` | `398-0-2` | **99.50%** [98.75%, 100.00%] | 99.5% / 99.5% | 0.0% | 13.02 | 0.0% | 0.0% | 0.00 | 0.00 | 0.10 |
| `pilot_b_lam099` | `baked_W` | `397-0-3` | **99.25%** [98.25%, 100.00%] | 98.5% / 100.0% | 0.0% | 13.14 | 0.8% | 0.0% | 0.00 | 0.00 | 0.20 |
| `pilot_b_lam099` | `pilot_b_lam099` | `182-36-182` | **50.00%** [50.00%, 50.00%] | 46.5% / 53.5% | 9.0% | 13.00 | 0.0% | 0.0% | 0.00 | 0.00 | 0.50 |
| `pilot_a_lam095` | `pilot_b_lam099` (H2H) | `205-13-182` | **52.88%** [48.25%, 57.63%] | 53.8% / 52.0% | 3.2% | 12.99 | 0.0% | 0.0% | 0.00 | 0.00 | 1.11 |

### 4c. Gate `G2` Sub-Checks

| Pilot | Mean vs Legacy Trio (`>= 55%`) | Min Pool-6 (`>= 45%`) | Min Pool-7 (`>= 45%`) | Delta vs Baseline `v4_macro_v1` (`>= -5 pp`) | Delta vs Baseline `v4_psro_g3` (`>= -5 pp`) | `G2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pilot_a_lam095` | **98.50%** [97.67%, 99.17%] | 88.38% (`c1_e2_cross_a`) | 88.38% (`c1_e2_cross_a`) | +17.62 pp [+14.12, +21.50] | +11.62 pp [+7.50, +15.88] | **PASS** |
| `pilot_b_lam099` | **99.17%** [98.67%, 99.59%] | 89.62% (`c1_e2_cross_b`) | 89.62% (`c1_e2_cross_b`) | +17.00 pp [+13.00, +21.00] | +20.12 pp [+15.75, +24.75] | **PASS** |

## 5. Gate `G3` — Decoding Gap Sweep (`{0.5/g, 0.5/s, 0.75/s}` vs Native `1.0/s`, `< 10 pp` per Opponent)

| Pilot | Opponent | `t1.0/stoch` | `t0.5/greedy` (Delta [95% CI]) | `t0.5/stoch` (Delta [95% CI]) | `t0.75/stoch` (Delta [95% CI]) | `best-T minus 1.0` | Worst Drop | Pass? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pilot_a_lam095` | `v4_macro_v1` | **98.75%** | 99.00% (+0.25 [-1.25, +1.75]) | 99.50% (+0.75 [-0.50, +2.00]) | 99.50% (+0.75 [-0.50, +2.00]) | **+0.75 pp** | +0.25 pp | **PASS** |
| `pilot_a_lam095` | `exp_macro` | **98.75%** | 96.50% (-2.25 [-4.50, -0.25]) | 95.25% (-3.50 [-5.76, -1.25]) | 97.25% (-1.50 [-3.50, +0.50]) | **+0.00 pp** | -3.50 pp | **PASS** |
| `pilot_a_lam095` | `exp_g3` | **98.00%** | 85.75% (-12.25 [-16.00, -8.50]) | 86.00% (-12.00 [-15.75, -8.50]) | 89.75% (-8.25 [-11.25, -5.25]) | **+0.00 pp** | -12.25 pp | **PASS** |
| `pilot_b_lam099` | `v4_macro_v1` | **98.50%** | 100.00% (+1.50 [+0.50, +2.75]) | 99.25% (+0.75 [-0.75, +2.25]) | 99.75% (+1.25 [+0.00, +2.50]) | **+1.50 pp** | +0.75 pp | **PASS** |
| `pilot_b_lam099` | `exp_macro` | **99.75%** | 100.00% (+0.25 [+0.00, +0.75]) | 99.75% (+0.00 [-0.75, +0.75]) | 100.00% (+0.25 [+0.00, +0.75]) | **+0.25 pp** | +0.00 pp | **PASS** |
| `pilot_b_lam099` | `exp_g3` | **99.25%** | 99.75% (+0.50 [-0.50, +1.50]) | 100.00% (+0.75 [+0.00, +1.75]) | 100.00% (+0.75 [+0.00, +1.75]) | **+0.75 pp** | +0.50 pp | **PASS** |

## 6. Gates `G4` (Late-Game Reach & Farming) & `G5` (Cleanliness)

| Pilot | vs Prior Self: R20+% (`>=25%`) / R22+% (`>5%`) | vs Prior Self: `UpgFarmP1`/g (`>=1.0`) / `Max20+`/g (`>=0.5`) | `baked_W` Canary: R20+% / R22+% / `UpgFarmP1`/g | Self-Play: R20+% / `UpgFarmP1`/g | Max Draw% (`<=10%`) | Pooled `CycleAcePath`/g (`<=30`) | `G4` / `G5` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pilot_a_lam095` | 0.0% / 0.0% | 0.00 / 0.00 | 0.2% / 0.0% / 0.00 | 0.0% / 0.00 | 4.0% (`vs_pilot_a_lam095`) | 0.75 (all: 0.77) | **FAIL** / **PASS** |
| `pilot_b_lam099` | 0.0% / 0.0% | 0.00 / 0.00 | 0.8% / 0.0% / 0.00 | 0.0% / 0.00 | 9.0% (`vs_pilot_b_lam099`) | 0.23 (all: 0.26) | **FAIL** / **PASS** |

## 7. Branch Triggers (`docs/research_audit_r5_pure_rl_plan.md`)

1. **Trigger 1 (Draws > 30%):** **NOT FIRED** — `pilot_a_lam095` max=4.0% (`vs_pilot_a_lam095`), `pilot_b_lam099` max=9.0% (`vs_pilot_b_lam099`)
2. **Trigger 2 (`G1-G3` pass, `UpgFarmP1 < 0.2/g` and self-play `R20+ < 5%`):** **NOT FIRED (strict)** (late-game wall present: **True**) — `pilot_a_lam095` G1-3=FAIL, UpgF(pool7)=0.00/g, SP R20+=0.0%, `pilot_b_lam099` G1-3=FAIL, UpgF(pool7)=0.00/g, SP R20+=0.0%
3. **Trigger 3 (Same-lineage seeds diverge > 20 pp on any gate):** **N/A (1 seed per lineage in Phase 2 pilot: A=6101, B=6201; re-check after expanding to >=2 seeds per lineage)** | Cross-lineage |A-B| deltas: `{'G1_worst_exploiter_pp': 4.37, 'G2_mean_trio_pp': 0.67, 'G2_min_pool7_pp': 1.24, 'G3_max_gap_pp': 0.75, 'G4_prior_r20_pp': 0.0, 'G5_max_draw_pp': 5.0}`
