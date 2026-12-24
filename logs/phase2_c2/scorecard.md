# Phase 2 Cycle 2: 2-Lineage V4 Pure-RL Push (`btdb-sim-v2026.4-parity`)

- **Generated (UTC):** `2026-12-24T12:26:13Z`
- **Git Rev:** `d74de6d`
- **Verified `sim_hash`:** `f27207811e27c047313f4a43ca43daf1e2b7b95996af71b18ce0527c1ccd1abc` (`btdb-sim-v2026.4-parity`)
- **V4 Mask Version:** `v4-mask-2026.4-ace2s-24sends`
- **Eval Protocol:** `200` fresh unused matched seeds (`99501..99700`) x `2` seats = `400` mirrored games/cell | native `T=1.0/stoch` | `sim2real=True` | stateless per-env RNG | GRU reset per game | paired-by-seed bootstrap 95% CIs (`5000` resamples).
- **Per-Game JSONL:** `logs/phase2_c2/games.jsonl`

## 0. Gate Verdict Summary (`G1-G5`)

| Lineage | G1 (Exploitability) | G2 (Pool Strength) | G3 (Decoding Gap) | G4 (Late-Game / Farm) | G5 (Cleanliness) | Overall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `c2_a_lam095` | **FAIL** (worst 97.75%, med R13.0) | **PASS** (trio 99.58%, min8 66.38%) | **PASS** (max +2.75 pp) | **FAIL** (R20+ 0.0%, R22+ 0.0%, UpgF 0.00/g) | **PASS** (maxD 4.0%, Ace 2.36/g) | **FAIL** |
| `c2_b_lam099` | **FAIL** (worst 99.50%, med R13.0) | **PASS** (trio 99.92%, min8 67.50%) | **PASS** (max +4.62 pp) | **FAIL** (R20+ 0.0%, R22+ 0.0%, UpgF 0.00/g) | **PASS** (maxD 3.5%, Ace 0.68/g) | **FAIL** |

## 1. Training Runs Summary (Stages 1 & 2)

| Stage | Run Name | Target / Lineage | Seed | Updates | Learners (`L`) | Transitions | Wall Time (min) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Stage 1 (C2 Main) | `c2_a_lam095` | Lin A (`lam=0.95`, `ent=0.0018->0.00035`) | `6102` | `1000` | `1344` | `172,032,000` | 13.69 |
| Stage 1 (C2 Main) | `c2_b_lam099` | Lin B (`lam=0.99`, `ent=0.001->0.00025`) | `6202` | `1000` | `1344` | `172,032,000` | 13.72 |
| Stage 2 (Post-C2 Exp) | `c2_post_e1_self_a` | vs `c2_a_lam095` (Lin A) | `8101` | `650` | `1024` | `85,196,800` | 8.29 |
| Stage 2 (Post-C2 Exp) | `c2_post_e2_cross_a` | vs `c2_a_lam095` (Lin A) | `8102` | `650` | `1024` | `85,196,800` | 8.37 |
| Stage 2 (Post-C2 Exp) | `c2_post_e1_self_b` | vs `c2_b_lam099` (Lin B) | `8201` | `650` | `1024` | `85,196,800` | 8.26 |
| Stage 2 (Post-C2 Exp) | `c2_post_e2_cross_b` | vs `c2_b_lam099` (Lin B) | `8202` | `650` | `1024` | `85,196,800` | 8.34 |

### Stage 1 Pool Isolation & Final `[PFSP-STATS]`

- **`c2_a_lam095`** (isolation verified=`True`, `spatial_c1.pt` upd=`500`, `spatial_c2.pt` upd=`1000` in `checkpoints_phase2_c2/pool_a`): `[PFSP-STATS@upd=1000] exp_g3(s2r=1):ema=98.6%/cum=96.2%(g=4165,st=2661364,sw=11) | exp_macro(s2r=1):ema=95.0%/cum=90.6%(g=4217,st=3136550,sw=12) | v4_macro_v1(s2r=1):ema=89.9%/cum=87.4%(g=3132,st=2409306,sw=9) | v4_psro_g3(s2r=1):ema=92.2%/cum=88.5%(g=4606,st=3437743,sw=13) | old_c1_e2_cross_a(s2r=1):ema=57.1%/cum=63.1%(g=4579,st=3325452,sw=13) | prior_self_c1(s2r=1):ema=72.8%/cum=59.7%(g=4217,st=3080204,sw=12) | newest_c2_e1_self_a(s2r=1):ema=86.8%/cum=64.4%(g=14003,st=10313732,sw=39) | newest_c2_e2_cross_a(s2r=1):ema=97.1%/cum=78.3%(g=12829,st=7934796,sw=31) | spatial_c1(s2r=1):ema=51.1%/cum=46.7%(g=6407,st=4660853,sw=18) | spatial_c2(s2r=1):ema=50.0%/cum=0.0%(g=0,st=0,sw=0)`
- **`c2_b_lam099`** (isolation verified=`True`, `spatial_c1.pt` upd=`500`, `spatial_c2.pt` upd=`1000` in `checkpoints_phase2_c2/pool_b`): `[PFSP-STATS@upd=1000] exp_g3(s2r=1):ema=98.0%/cum=95.7%(g=3280,st=2187630,sw=9) | exp_macro(s2r=1):ema=98.6%/cum=96.5%(g=3651,st=2732973,sw=10) | v4_macro_v1(s2r=1):ema=96.7%/cum=94.2%(g=2139,st=1606795,sw=6) | v4_psro_g3(s2r=1):ema=88.6%/cum=89.8%(g=4348,st=3287680,sw=13) | old_c1_e2_cross_b(s2r=1):ema=90.4%/cum=86.8%(g=4120,st=3009517,sw=12) | prior_self_c1(s2r=1):ema=58.9%/cum=53.6%(g=7685,st=5654419,sw=21) | newest_c2_e1_self_b(s2r=1):ema=97.4%/cum=87.9%(g=15577,st=10288595,sw=40) | newest_c2_e2_cross_b(s2r=1):ema=99.7%/cum=98.1%(g=14593,st=8800332,sw=34) | spatial_c1(s2r=1):ema=56.4%/cum=52.9%(g=4536,st=3392059,sw=14) | spatial_c2(s2r=1):ema=50.0%/cum=0.0%(g=0,st=0,sw=0)`

## 2. Gate `G1` — Post-Cycle-2 Fresh Exploitability (`<= 75%` or Med Win `>= R18`, Seeds `99501..99700`)

| Exploiter | Cycle 2 Target | W-D-L | Score `(W+0.5D)/N` [95% CI] | P0 / P1 | Avg / Med Win R | GrpZebra (R11) /g (%wins) | GrpRainbow (R13) /g (%wins) | Top Sends / Win |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `c2_post_e1_self_a` | `c2_a_lam095` | `390-2-8` | **97.75%** [96.25%, 99.00%] | 98.8% / 96.8% | R13.00 / R13 | 0.34 (30.5%) | 5.24 (100.0%) | `SpacedPinks:13.3, SpacedBlacks:12.0, GroupedRainbows:5.2, SpacedLeads:4.8` |
| `c2_post_e2_cross_a` | `c2_a_lam095` | `0-0-400` | **0.00%** [0.00%, 0.00%] | 0.0% / 0.0% | — | 0.00 (0.0%) | 0.00 (0.0%) | `—` |
| `c2_post_e1_self_b` | `c2_b_lam099` | `398-0-2` | **99.50%** [98.75%, 100.00%] | 99.5% / 99.5% | R12.99 / R13 | 1.05 (70.3%) | 4.00 (99.8%) | `SpacedBlacks:31.3, SpacedPinks:16.4, SpacedLeads:15.4, GroupedRainbows:4.0` |
| `c2_post_e2_cross_b` | `c2_b_lam099` | `122-0-278` | **30.50%** [26.00%, 35.00%] | 33.0% / 28.0% | R10.89 / R11 | 0.00 (0.0%) | 0.00 (0.0%) | `SpacedBlacks:16.3, SpacedWhites:13.7, SpacedLeads:8.5, GroupedBlues:0.0` |

### Post-Cycle-2 Exploiter Winning Round Histograms

- **`c2_post_e1_self_a` vs `c2_a_lam095`:** `{'13': 390}`
- **`c2_post_e2_cross_a` vs `c2_a_lam095`:** `{}`
- **`c2_post_e1_self_b` vs `c2_b_lam099`:** `{'11': 1, '13': 397}`
- **`c2_post_e2_cross_b` vs `c2_b_lam099`:** `{'8': 2, '9': 1, '10': 25, '11': 82, '12': 5, '13': 7}`

## 3. Gate `G2` — Pool-8 Strength & Matched-Seed Drop Check (`99501..99700`, Native `T=1.0/stoch`)

### 3a. Cycle 2 Native Scorecard vs Pool-8, `baked_W` Canary, Self-Play, and Cross-Lineage H2H

| Candidate | Opponent | W-D-L | Score `(W+0.5D)/N` [95% CI] | P0 / P1 | Draw% | AvgR | R20+% | R22+% | `UpgFarmP1`/g | `Max20+`/g | `CycleAcePath`/g |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c2_a_lam095` | `v4_macro_v1` | `395-0-5` | **98.75%** [97.50%, 99.75%] | 98.5% / 99.0% | 0.0% | 13.16 | 0.0% | 0.0% | 0.00 | 0.00 | 2.66 |
| `c2_a_lam095` | `exp_macro` | `400-0-0` | **100.00%** [100.00%, 100.00%] | 100.0% / 100.0% | 0.0% | 12.98 | 0.0% | 0.0% | 0.00 | 0.00 | 2.78 |
| `c2_a_lam095` | `exp_g3` | `400-0-0` | **100.00%** [100.00%, 100.00%] | 100.0% / 100.0% | 0.0% | 11.13 | 0.0% | 0.0% | 0.00 | 0.00 | 0.55 |
| `c2_a_lam095` | `v4_psro_g3` | `396-0-4` | **99.00%** [98.00%, 99.75%] | 98.5% / 99.5% | 0.0% | 12.85 | 0.0% | 0.0% | 0.00 | 0.00 | 1.11 |
| `c2_a_lam095` | `c1_e2_cross_a` | `265-1-134` | **66.38%** [61.88%, 70.75%] | 71.8% / 61.0% | 0.2% | 12.60 | 0.0% | 0.0% | 0.00 | 0.00 | 2.17 |
| `c2_a_lam095` | `pilot_a_lam095` | `348-3-49` | **87.38%** [84.00%, 90.62%] | 88.5% / 86.2% | 0.8% | 13.00 | 0.0% | 0.0% | 0.00 | 0.00 | 4.22 |
| `c2_a_lam095` | `post_e1_self_a` | `369-5-26` | **92.88%** [90.37%, 95.25%] | 94.2% / 91.5% | 1.2% | 12.99 | 0.0% | 0.0% | 0.00 | 0.00 | 4.38 |
| `c2_a_lam095` | `post_e2_cross_a` | `398-0-2` | **99.50%** [98.75%, 100.00%] | 100.0% / 99.0% | 0.0% | 10.94 | 0.0% | 0.0% | 0.00 | 0.00 | 1.01 |
| `c2_a_lam095` | `baked_W` | `354-0-46` | **88.50%** [85.25%, 91.75%] | 90.0% / 87.0% | 0.0% | 13.77 | 3.5% | 0.0% | 0.00 | 0.00 | 8.54 |
| `c2_a_lam095` | `c2_a_lam095` | `192-16-192` | **50.00%** [50.00%, 50.00%] | 50.5% / 49.5% | 4.0% | 13.00 | 0.0% | 0.0% | 0.00 | 0.00 | 3.86 |
| `c2_b_lam099` | `v4_macro_v1` | `399-0-1` | **99.75%** [99.25%, 100.00%] | 99.5% / 100.0% | 0.0% | 13.01 | 0.0% | 0.0% | 0.00 | 0.00 | 0.16 |
| `c2_b_lam099` | `exp_macro` | `400-0-0` | **100.00%** [100.00%, 100.00%] | 100.0% / 100.0% | 0.0% | 13.01 | 0.0% | 0.0% | 0.00 | 0.00 | 0.10 |
| `c2_b_lam099` | `exp_g3` | `400-0-0` | **100.00%** [100.00%, 100.00%] | 100.0% / 100.0% | 0.0% | 11.36 | 0.0% | 0.0% | 0.00 | 0.00 | 0.97 |
| `c2_b_lam099` | `v4_psro_g3` | `380-1-19` | **95.12%** [92.75%, 97.25%] | 96.5% / 93.8% | 0.2% | 13.07 | 0.0% | 0.0% | 0.00 | 0.00 | 1.37 |
| `c2_b_lam099` | `c1_e2_cross_b` | `376-0-24` | **94.00%** [91.50%, 96.25%] | 94.0% / 94.0% | 0.0% | 12.89 | 0.0% | 0.0% | 0.00 | 0.00 | 0.82 |
| `c2_b_lam099` | `pilot_b_lam099` | `263-14-123` | **67.50%** [63.00%, 71.88%] | 67.8% / 67.2% | 3.5% | 13.00 | 0.0% | 0.0% | 0.00 | 0.00 | 1.54 |
| `c2_b_lam099` | `post_e1_self_b` | `392-0-8` | **98.00%** [96.50%, 99.25%] | 98.5% / 97.5% | 0.0% | 11.26 | 0.0% | 0.0% | 0.00 | 0.00 | 0.32 |
| `c2_b_lam099` | `post_e2_cross_b` | `400-0-0` | **100.00%** [100.00%, 100.00%] | 100.0% / 100.0% | 0.0% | 10.96 | 0.0% | 0.0% | 0.00 | 0.00 | 0.10 |
| `c2_b_lam099` | `baked_W` | `380-0-20` | **95.00%** [92.75%, 97.00%] | 93.5% / 96.5% | 0.0% | 13.48 | 5.0% | 0.0% | 0.00 | 0.00 | 5.29 |
| `c2_b_lam099` | `c2_b_lam099` | `193-14-193` | **50.00%** [50.00%, 50.00%] | 45.2% / 54.8% | 3.5% | 13.00 | 0.0% | 0.0% | 0.00 | 0.00 | 1.61 |
| `c2_a_lam095` | `c2_b_lam099` (H2H) | `362-2-36` | **90.75%** [87.88%, 93.50%] | 90.0% / 91.5% | 0.5% | 13.00 | 0.0% | 0.0% | 0.00 | 0.00 | 2.72 |

### 3b. Matched-Seed Baselines (`99501..99700`) & Gate `G2` Sub-Checks

| Model | Mean vs Legacy Trio (`>= 55%`) | Mean vs Pool-8 | Min Pool-8 (`>= 45%`) | Delta vs Phase 0.2 `v4_macro_v1` / `v4_psro_g3` (`>= -5 pp`) | Delta vs Cycle 1 `v4_macro_v1` / `v4_psro_g3` | `G2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `c2_a_lam095` | **99.58%** [99.17%, 99.92%] | 92.98% [92.23%, 93.75%] | 66.38% (`c1_e2_cross_a`) | +18.75 [+14.75, +22.75] / +16.25 [+12.75, +20.00] | +0.50 [-1.25, +2.25] / +1.00 [-0.75, +2.75] | **PASS** |
| `c2_b_lam099` | **99.92%** [99.75%, 100.00%] | 94.30% [93.59%, 94.98%] | 67.50% (`pilot_b_lam099`) | +17.38 [+14.00, +20.75] / +19.50 [+14.50, +24.50] | +1.00 [-0.25, +2.25] / -0.38 [-3.12, +2.25] | **PASS** |

## 4. Gate `G3` — Decoding Gap Sweep (`{0.5/g, 0.5/s, 0.75/s}` vs Native `1.0/s`, `< 10 pp` per Opponent)

| Model | Opponent | `t1.0/stoch` | `t0.5/greedy` (Delta [95% CI]) | `t0.5/stoch` (Delta [95% CI]) | `t0.75/stoch` (Delta [95% CI]) | `best-T minus 1.0` | Worst Drop | Pass? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `c2_a_lam095` | `v4_macro_v1` | **98.75%** | 96.00% (-2.75 [-5.00, -0.75]) | 98.50% (-0.25 [-1.75, +1.25]) | 98.75% (+0.00 [-1.50, +1.50]) | **+0.00 pp** | -2.75 pp | **PASS** |
| `c2_a_lam095` | `exp_macro` | **100.00%** | 99.50% (-0.50 [-1.25, +0.00]) | 99.50% (-0.50 [-1.25, +0.00]) | 99.75% (-0.25 [-0.75, +0.00]) | **+0.00 pp** | -0.50 pp | **PASS** |
| `c2_a_lam095` | `exp_g3` | **100.00%** | 99.75% (-0.25 [-0.75, +0.00]) | 99.50% (-0.50 [-1.25, +0.00]) | 100.00% (+0.00 [+0.00, +0.00]) | **+0.00 pp** | -0.50 pp | **PASS** |
| `c2_a_lam095` | `pilot_a_lam095` | **87.38%** | 82.75% (-4.62 [-9.50, +0.25]) | 82.62% (-4.75 [-9.50, -0.12]) | 90.12% (+2.75 [-1.50, +7.12]) | **+2.75 pp** | -4.75 pp | **PASS** |
| `c2_b_lam099` | `v4_macro_v1` | **99.75%** | 100.00% (+0.25 [+0.00, +0.75]) | 99.50% (-0.25 [-1.00, +0.50]) | 99.25% (-0.50 [-1.50, +0.50]) | **+0.25 pp** | -0.50 pp | **PASS** |
| `c2_b_lam099` | `exp_macro` | **100.00%** | 100.00% (+0.00 [+0.00, +0.00]) | 100.00% (+0.00 [+0.00, +0.00]) | 100.00% (+0.00 [+0.00, +0.00]) | **+0.00 pp** | +0.00 pp | **PASS** |
| `c2_b_lam099` | `exp_g3` | **100.00%** | 98.50% (-1.50 [-2.75, -0.50]) | 98.75% (-1.25 [-2.50, -0.25]) | 100.00% (+0.00 [+0.00, +0.00]) | **+0.00 pp** | -1.50 pp | **PASS** |
| `c2_b_lam099` | `pilot_b_lam099` | **67.50%** | 68.50% (+1.00 [-5.62, +7.62]) | 68.88% (+1.38 [-4.75, +7.38]) | 72.12% (+4.62 [-1.38, +10.75]) | **+4.62 pp** | +1.00 pp | **PASS** |

## 5. Gates `G4` (Late-Game Reach & Farming) & `G5` (Cleanliness)

| Model | vs Prior C1: R20+% (`>=25%`) / R22+% (`>5%`) | vs Prior C1: `UpgFarmP1`/g (`>=1.0`) / `Max20+`/g (`>=0.5`) | `baked_W` Canary: R20+% / R22+% / `UpgFarmP1`/g | Self-Play: R20+% / `UpgFarmP1`/g | Max Draw% (`<=10%`) | Pooled `CycleAcePath`/g (`<=30`) | `G4` / `G5` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `c2_a_lam095` | 0.0% / 0.0% | 0.00 / 0.00 | 3.5% / 0.0% / 0.00 | 0.0% / 0.00 | 4.0% (`vs_c2_a_lam095`) | 2.36 (all: 3.13) | **FAIL** / **PASS** |
| `c2_b_lam099` | 0.0% / 0.0% | 0.00 / 0.00 | 5.0% / 0.0% / 0.00 | 0.0% / 0.00 | 3.5% (`vs_pilot_b_lam099`) | 0.68 (all: 1.23) | **FAIL** / **PASS** |

## 6. Branch Triggers (`docs/research_audit_r5_pure_rl_plan.md`)

1. **Trigger 1 (Draws > 30%):** **NOT FIRED** — `c2_a_lam095` max=4.0% (`vs_c2_a_lam095`), `c2_b_lam099` max=3.5% (`vs_pilot_b_lam099`)
2. **Trigger 2 (`G1-G3` pass, `UpgFarmP1 < 0.2/g` and self-play `R20+ < 5%`):** **NOT FIRED (strict)** (late-game wall present: **True**) — `c2_a_lam095` G1-3=FAIL, UpgF(pool8)=0.00/g, SP R20+=0.0%, `c2_b_lam099` G1-3=FAIL, UpgF(pool8)=0.00/g, SP R20+=0.0%
3. **Trigger 3 (Same-lineage seeds diverge > 20 pp on any gate):** **N/A (1 seed per lineage in Cycle 2: A=6102, B=6202; re-check after expanding to >=2 seeds per lineage)** | Cross-lineage |A-B| deltas: `{'G1_worst_exploiter_pp': 1.75, 'G2_mean_trio_pp': 0.34, 'G2_min_pool8_pp': 1.12, 'G3_max_gap_pp': 1.87, 'G4_prior_r20_pp': 0.0, 'G5_max_draw_pp': 0.5}`

## 7. Phase 3 V5 Pivot Triggers (`docs/research_audit_r5_pure_rl_plan.md`)

- **V4 Cycles Completed (`v2026.4`):** `2` | **Forks Tested Yet:** `False` (plan prerequisite: 2-3 V4 cycles **with forks**)
- **Strict V5 Pivot Trigger Fired Now:** **NO (forks prerequisite not yet run)** | **Raw V5 Symptom Present:** **True**

| Lineage | V5-A: Worst Exp > 75% & Med <= R13 | V5-B: PPO-vs-PPO Dec Gap > 10 pp | V5-C: Late-Game / Farm Stuck |
| :--- | :---: | :---: | :---: |
| `c2_a_lam095` | **HIT** (worst 97.75%, med R13.0) | **CLEAR** (max +2.75 pp) | **HIT** (UpgF=0.00/g, SP R20+=0.0%, Prior R20+=0.0%) |
| `c2_b_lam099` | **HIT** (worst 99.50%, med R13.0) | **CLEAR** (max +4.62 pp) | **HIT** (UpgF=0.00/g, SP R20+=0.0%, Prior R20+=0.0%) |

> **Note:** Plan requires 2-3 V4 cycles WITH forks before pivoting to V5 (and fixing the 3 Rust bugs in crates/btdb-py/src/lib.rs + resolving rl/train_v5.py rollout_steps wait cutoff before launching V5). Cycle 1 + Cycle 2 were R1-only (no forks).
