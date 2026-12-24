# Phase 2 Cycle 3: Episode-Split Neural-Only Forks (`v2026.4-parity`) + Matched-Transition Horizon Test (`T=128` vs `T=256`)

- **Generated (UTC):** `2026-12-24T13:55:55Z`
- **Git Rev:** `fdaf034`
- **Verified `sim_hash`:** `f27207811e27c047313f4a43ca43daf1e2b7b95996af71b18ce0527c1ccd1abc` (`btdb-sim-v2026.4-parity`)
- **V4 Mask Version:** `v4-mask-2026.4-ace2s-24sends`
- **R1-Start Eval Protocol:** `200` fresh unused matched seeds (`99701..99900`) x `2` seats = `400` mirrored games/cell | native `T=1.0/stoch` | `sim2real=True` | stateless per-env RNG | paired-by-seed bootstrap 95% CIs (`5000` resamples).
- **Held-Out Fork Eval Protocol:** `200` stratified base snapshots (`{'R16-18': 50, 'R19-21': 50, 'R22-24': 50, 'R25-28': 50}`, `104` held-out episodes from `data/fork_archives/offside_v2026_4_r16_28_eval.btdbarch`) x `2` seats = `400` mirrored games/cell.
- **Per-Game JSONL:** `logs/phase2_c3/games.jsonl`

## 0. Gate Verdict Summary (`G1-G5` + Step 2c Held-Out Fork Gate + Phase 3 V5 Pivot Verdict)

> **Phase 3 V5 Pivot Verdict (`TRIGGER_PHASE3_V5_PIVOT`):** FORMALLY TRIGGERED Phase 3 (V5 Semi-MDP + Search Pivot) after 3 V4 cycles on v2026.4 including episode-split neural-only R16-R28 forks + matched-transition T=256 horizon test. Triggered criteria: V5-A (worst fresh exploiter > 75% with median win <= R13 on both arms); V5-C (R1-start UpgFarmP1 < 0.2/g and R20+ < 5% still stuck on both arms even with 25% R16-R28 forks and T=256 horizon). Required before launching V5: fix the 3 Rust bugs in crates/btdb-py/src/lib.rs (step_mixed_v4_v5_into_bf16, step_slot_v5, build_awake_packed_gru_plan_into) and resolve rl/train_v5.py rollout_steps wait cutoff.

| Arm | G1 (Exploitability) | G2 (Pool Strength) | G3 (Decoding Gap) | G4 (R1 Late-Game/Farm) | G5 (Cleanliness) | Step 2c Held-Out Fork (`>=60%`) | Overall `G1-G5` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `c3_t128_fork25` | **FAIL** (worst 99.50%, med R12.0) | **PASS** (trio 99.17%, min8 65.12%) | **PASS** (max +8.38 pp) | **FAIL** (R20+ 0.0%, R22+ 0.0%, UpgF 0.00/g) | **PASS** (maxD 3.5%, Ace 1.73/g) | **PASS** (vs C2 78.25%, vs Macro 76.75%) | **FAIL** |
| `c3_t256_fork25` | **FAIL** (worst 94.50%, med R13.0) | **PASS** (trio 99.08%, min8 52.50%) | **PASS** (max +2.88 pp) | **FAIL** (R20+ 0.0%, R22+ 0.0%, UpgF 0.00/g) | **PASS** (maxD 3.0%, Ace 1.92/g) | **PASS** (vs C2 84.50%, vs Macro 86.62%) | **FAIL** |

## 1. Stage 1 — Zero-Leakage Episode-Split Fork Archives (`logs/phase2_c3/archive_manifest.json`)

- **Train Archive:** `data\fork_archives\offside_v2026_4_r16_28_train.btdbarch` — `2800` mirrored states (`{'R16-18': 700, 'R19-21': 700, 'R22-24': 700, 'R25-28': 700}`)
- **Eval Archive:** `data\fork_archives\offside_v2026_4_r16_28_eval.btdbarch` — `680` mirrored states (`{'R16-18': 170, 'R19-21': 170, 'R22-24': 170, 'R25-28': 170}`)
- **Anti-Leakage Assertions:** `{'split_by_source_episode_before_mirror': True, 'shared_episode_ids': 0, 'shared_inner_state_hashes': 0, 'shared_round_tick_sha_keys': 0, 'zero_leakage_pass': True}`
- **Neural-Only Fork Guard:** `{'retired_archive_blocked': True, 'mode23_external_slots': 20, 'mode23_bot_slots': 12, 'external_resets_observed': 20, 'external_resets_forked_r16_28': 20, 'bot_resets_observed': 12, 'bot_resets_forked': 0, 'neural_only_slot_guard_pass': True}`

## 2. Training Runs Summary (Stages 2 & 3)

| Stage | Run Name | Arm / Target | Seed | `N` x `T` | Updates | Learners (`L`) | Transitions | Wall Time (min) |
| :--- | :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| Stage 2 (C3 Main) | `c3_t128_fork25` | H1 (T=128, N=1024) (`lam=0.99`, `fork=0.25`) | `6103` | `1024x128` | `1000` | `1344` | `172,032,000` | 13.98 |
| Stage 2 (C3 Main) | `c3_t256_fork25` | H2 (T=256, N=512) (`lam=0.99`, `fork=0.25`) | `6103` | `512x256` | `1000` | `672` | `172,032,000` | 19.94 |
| Stage 3 (Post-C3 Exp) | `c3_post_e1_self_t128` | E1_self vs `c3_t128_fork25` | `9101` | `1024x128` | `650` | `1024` | `85,196,800` | 8.34 |
| Stage 3 (Post-C3 Exp) | `c3_post_e2_cross_t128` | E2_cross vs `c3_t128_fork25` | `9102` | `1024x128` | `650` | `1024` | `85,196,800` | 8.49 |
| Stage 3 (Post-C3 Exp) | `c3_post_e1_self_t256` | E1_self vs `c3_t256_fork25` | `9201` | `1024x128` | `650` | `1024` | `85,196,800` | 8.32 |
| Stage 3 (Post-C3 Exp) | `c3_post_e2_cross_t256` | E2_cross vs `c3_t256_fork25` | `9202` | `1024x128` | `650` | `1024` | `85,196,800` | 8.31 |

### Stage 2 Pool Isolation, Fork Load & Final `[PFSP-STATS]`

- **`c3_t128_fork25`** (isolation=`True`, `spatial_c1.pt` upd=`500`, `spatial_c2.pt` upd=`1000` in `checkpoints_phase2_c3/pool_t128`): `[FORK-ARCHIVE] Loaded 2800 snaps from data\fork_archives\offside_v2026_4_r16_28_train.btdbarch (prob=0.25, burnin=12, strata={'R16-18': 700, 'R19-21': 700, 'R22-24': 700, 'R25-28': 700})` | `[PFSP-STATS@upd=1000] exp_g3(s2r=1):ema=95.2%/cum=88.8%(g=2819,st=1417538,sw=6) | exp_macro(s2r=1):ema=98.1%/cum=91.0%(g=2487,st=1319078,sw=5) | v4_macro_v1(s2r=1):ema=96.8%/cum=87.5%(g=3958,st=2352600,sw=9) | v4_psro_g3(s2r=1):ema=90.2%/cum=77.6%(g=5671,st=3256497,sw=13) | old_c2_e1_self_a(s2r=1):ema=87.1%/cum=77.7%(g=3181,st=1786133,sw=7) | prior_self_c2(s2r=1):ema=69.0%/cum=51.6%(g=10781,st=6231939,sw=23) | newest_c3_e1_self_a(s2r=1):ema=86.4%/cum=61.0%(g=23931,st=13767947,sw=49) | newest_c3_e1_self_b(s2r=1):ema=95.7%/cum=85.4%(g=14350,st=7617887,sw=29) | spatial_c1(s2r=1):ema=61.9%/cum=52.8%(g=4869,st=3210381,sw=12) | spatial_c2(s2r=1):ema=50.0%/cum=0.0%(g=0,st=0,sw=0)`
- **`c3_t256_fork25`** (isolation=`True`, `spatial_c1.pt` upd=`500`, `spatial_c2.pt` upd=`1000` in `checkpoints_phase2_c3/pool_t256`): `[FORK-ARCHIVE] Loaded 2800 snaps from data\fork_archives\offside_v2026_4_r16_28_train.btdbarch (prob=0.25, burnin=12, strata={'R16-18': 700, 'R19-21': 700, 'R22-24': 700, 'R25-28': 700})` | `[PFSP-STATS@upd=1000] exp_g3(s2r=1):ema=94.6%/cum=90.1%(g=3176,st=1601635,sw=13) | exp_macro(s2r=1):ema=91.6%/cum=91.2%(g=2969,st=1616599,sw=13) | v4_macro_v1(s2r=1):ema=89.1%/cum=84.5%(g=2294,st=1374724,sw=11) | v4_psro_g3(s2r=1):ema=88.0%/cum=80.8%(g=2438,st=1400263,sw=11) | old_c2_e1_self_a(s2r=1):ema=85.2%/cum=76.3%(g=4517,st=2588657,sw=20) | prior_self_c2(s2r=1):ema=49.5%/cum=47.1%(g=15919,st=9150933,sw=63) | newest_c3_e1_self_a(s2r=1):ema=78.7%/cum=49.2%(g=23039,st=13440785,sw=90) | newest_c3_e1_self_b(s2r=1):ema=91.1%/cum=80.7%(g=11548,st=6178985,sw=45) | spatial_c1(s2r=1):ema=47.3%/cum=44.6%(g=5678,st=3607419,sw=27) | spatial_c2(s2r=1):ema=50.0%/cum=0.0%(g=0,st=0,sw=0)`

## 3. Gate `G1` — Post-Cycle-3 Fresh Exploitability (`<= 75%` or Med Win `>= R18`, Seeds `99701..99900`)

| Exploiter | Target Arm | W-D-L | Score `(W+0.5D)/N` [95% CI] | P0 / P1 | Avg / Med Win R | GrpZebra (R11) /g (%wins) | GrpRainbow (R13) /g (%wins) | Top Sends / Win |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `c3_post_e1_self_t128` | `c3_t128_fork25` | `375-0-25` | **93.75%** [91.50%, 96.00%] | 94.5% / 93.0% | R12.87 / R13 | 11.88 (100.0%) | 1.44 (72.0%) | `SpacedBlacks:15.6, GroupedZebras:12.1, SpacedPinks:11.2, SpacedWhites:7.8` |
| `c3_post_e2_cross_t128` | `c3_t128_fork25` | `398-0-2` | **99.50%** [98.75%, 100.00%] | 99.5% / 99.5% | R12.19 / R12 | 12.13 (100.0%) | 0.08 (6.5%) | `GroupedZebras:12.2, GroupedWhites:1.9, SpacedLeads:1.1, GroupedPinks:0.4` |
| `c3_post_e1_self_t256` | `c3_t256_fork25` | `346-6-48` | **87.25%** [84.12%, 90.25%] | 88.0% / 86.5% | R13.00 / R13 | 1.14 (62.7%) | 6.26 (100.0%) | `SpacedPinks:13.4, SpacedBlacks:9.7, GroupedRainbows:6.3, GroupedZebras:1.1` |
| `c3_post_e2_cross_t256` | `c3_t256_fork25` | `376-4-20` | **94.50%** [92.25%, 96.50%] | 94.2% / 94.8% | R12.97 / R13 | 2.32 (98.7%) | 3.95 (98.9%) | `SpacedBlacks:18.4, SpacedPinks:8.0, SpacedLeads:4.4, GroupedRainbows:4.0` |

### Post-Cycle-3 Exploiter Winning Round Histograms

- **`c3_post_e1_self_t128` vs `c3_t128_fork25`:** `{'11': 2, '12': 46, '13': 327}`
- **`c3_post_e2_cross_t128` vs `c3_t128_fork25`:** `{'12': 321, '13': 77}`
- **`c3_post_e1_self_t256` vs `c3_t256_fork25`:** `{'13': 346}`
- **`c3_post_e2_cross_t256` vs `c3_t256_fork25`:** `{'10': 4, '13': 372}`

## 4. Gate `G2` — R1-Start Pool-8 Strength & Regression Check (`99701..99900`, Native `T=1.0/stoch`)

| Candidate | Opponent | W-D-L | Score `(W+0.5D)/N` [95% CI] | P0 / P1 | Draw% | AvgR | R20+% | R22+% | `UpgFarmP1`/g | `Max20+`/g | `CycleAcePath`/g |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c3_t128_fork25` | `v4_macro_v1` | `397-0-3` | **99.25%** [98.25%, 100.00%] | 99.0% / 99.5% | 0.0% | 12.70 | 0.0% | 0.0% | 0.00 | 0.00 | 4.20 |
| `c3_t128_fork25` | `exp_macro` | `398-0-2` | **99.50%** [98.75%, 100.00%] | 99.5% / 99.5% | 0.0% | 11.08 | 0.0% | 0.0% | 0.00 | 0.00 | 1.66 |
| `c3_t128_fork25` | `exp_g3` | `395-0-5` | **98.75%** [97.50%, 99.75%] | 99.0% / 98.5% | 0.0% | 10.53 | 0.0% | 0.0% | 0.00 | 0.00 | 0.53 |
| `c3_t128_fork25` | `v4_psro_g3` | `372-1-27` | **93.12%** [90.50%, 95.50%] | 94.5% / 91.8% | 0.2% | 11.84 | 0.0% | 0.0% | 0.00 | 0.00 | 1.53 |
| `c3_t128_fork25` | `post_e1_self_a` | `385-0-15` | **96.25%** [94.25%, 98.00%] | 96.0% / 96.5% | 0.0% | 11.28 | 0.0% | 0.0% | 0.00 | 0.00 | 1.00 |
| `c3_t128_fork25` | `c2_a_lam095` | `260-1-139` | **65.12%** [60.38%, 69.75%] | 64.2% / 66.0% | 0.2% | 12.82 | 0.0% | 0.0% | 0.00 | 0.00 | 1.25 |
| `c3_t128_fork25` | `c2_post_e1_self_a` | `370-1-29` | **92.62%** [90.12%, 95.00%] | 90.2% / 95.0% | 0.2% | 12.29 | 0.0% | 0.0% | 0.00 | 0.00 | 2.52 |
| `c3_t128_fork25` | `c2_post_e1_self_b` | `400-0-0` | **100.00%** [100.00%, 100.00%] | 100.0% / 100.0% | 0.0% | 10.97 | 0.0% | 0.0% | 0.00 | 0.00 | 1.13 |
| `c3_t128_fork25` | `baked_W` | `379-0-21` | **94.75%** [92.50%, 96.75%] | 92.5% / 97.0% | 0.0% | 12.69 | 2.2% | 0.0% | 0.00 | 0.00 | 4.88 |
| `c3_t128_fork25` | `c3_t128_fork25` | `200-0-200` | **50.00%** [50.00%, 50.00%] | 54.0% / 46.0% | 0.0% | 12.77 | 0.0% | 0.0% | 0.00 | 0.00 | 2.02 |
| `c3_t256_fork25` | `v4_macro_v1` | `396-0-4` | **99.00%** [98.00%, 99.75%] | 99.5% / 98.5% | 0.0% | 13.03 | 0.0% | 0.0% | 0.00 | 0.00 | 2.49 |
| `c3_t256_fork25` | `exp_macro` | `394-0-6` | **98.50%** [97.25%, 99.50%] | 98.5% / 98.5% | 0.0% | 11.85 | 0.0% | 0.0% | 0.00 | 0.00 | 1.99 |
| `c3_t256_fork25` | `exp_g3` | `399-0-1` | **99.75%** [99.25%, 100.00%] | 100.0% / 99.5% | 0.0% | 10.31 | 0.0% | 0.0% | 0.00 | 0.00 | 0.03 |
| `c3_t256_fork25` | `v4_psro_g3` | `394-0-6` | **98.50%** [97.00%, 99.75%] | 98.5% / 98.5% | 0.0% | 13.18 | 0.0% | 0.0% | 0.00 | 0.00 | 0.66 |
| `c3_t256_fork25` | `post_e1_self_a` | `358-5-37` | **90.12%** [87.25%, 92.88%] | 89.5% / 90.8% | 1.2% | 13.00 | 0.0% | 0.0% | 0.00 | 0.00 | 3.61 |
| `c3_t256_fork25` | `c2_a_lam095` | `206-8-186` | **52.50%** [47.50%, 57.38%] | 53.0% / 52.0% | 2.0% | 13.00 | 0.0% | 0.0% | 0.00 | 0.00 | 2.66 |
| `c3_t256_fork25` | `c2_post_e1_self_a` | `359-2-39` | **90.00%** [87.00%, 92.75%] | 91.2% / 88.8% | 0.5% | 13.00 | 0.0% | 0.0% | 0.00 | 0.00 | 2.52 |
| `c3_t256_fork25` | `c2_post_e1_self_b` | `390-1-9` | **97.62%** [95.88%, 99.00%] | 97.2% / 98.0% | 0.2% | 11.49 | 0.0% | 0.0% | 0.00 | 0.00 | 1.38 |
| `c3_t256_fork25` | `baked_W` | `345-0-55` | **86.25%** [82.75%, 89.50%] | 85.0% / 87.5% | 0.0% | 14.70 | 8.2% | 0.0% | 0.00 | 0.00 | 10.82 |
| `c3_t256_fork25` | `c3_t256_fork25` | `194-12-194` | **50.00%** [50.00%, 50.00%] | 48.5% / 51.5% | 3.0% | 13.01 | 0.0% | 0.0% | 0.00 | 0.00 | 2.95 |
| `c3_t256_fork25` | `c3_t128_fork25` (R1 H2H) | `114-4-282` | **29.00%** [24.38%, 33.62%] | 34.2% / 23.8% | 1.0% | 12.73 | 0.0% | 0.0% | 0.00 | 0.00 | 2.76 |

### 4b. Matched-Seed Baselines (`99701..99900`) & Gate `G2` Sub-Checks

| Arm | Mean vs Legacy Trio (`>= 55%`) | Mean vs Pool-8 | Min Pool-8 (`>= 45%`) | vs Prior `c2_a_lam095` H2H | Delta vs Phase 0.2 `v4_macro_v1` / `v4_psro_g3` | Delta vs Cycle 2 `v4_macro_v1` / `v4_psro_g3` | `G2` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `c3_t128_fork25` | **99.17%** [98.67%, 99.67%] | 93.08% [92.34%, 93.83%] | 65.12% (`c2_a_lam095`) | 65.12% (`260-1-139`) | +16.50 [+12.75, +20.00] / +7.62 [+3.25, +11.75] | +0.50 [-0.75, +2.00] / -5.38 [-8.25, -2.62] | **PASS** |
| `c3_t256_fork25` | **99.08%** [98.50%, 99.58%] | 90.75% [89.81%, 91.61%] | 52.50% (`c2_a_lam095`) | 52.50% (`206-8-186`) | +16.25 [+12.50, +20.00] / +13.00 [+9.50, +16.75] | +0.25 [-1.25, +1.75] / +0.00 [-2.00, +1.75] | **PASS** |

## 5. Gate `G3` — Decoding Gap Sweep (`{0.5/g, 0.5/s, 0.75/s}` vs Native `1.0/s`, `< 10 pp` per Opponent)

| Arm | Opponent | `t1.0/stoch` | `t0.5/greedy` (Delta [95% CI]) | `t0.5/stoch` (Delta [95% CI]) | `t0.75/stoch` (Delta [95% CI]) | `best-T minus 1.0` | Worst Drop | Pass? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `c3_t128_fork25` | `v4_macro_v1` | **99.25%** | 100.00% (+0.75 [+0.00, +1.75]) | 99.00% (-0.25 [-1.50, +1.00]) | 98.50% (-0.75 [-2.25, +0.75]) | **+0.75 pp** | -0.75 pp | **PASS** |
| `c3_t128_fork25` | `exp_macro` | **99.50%** | 99.75% (+0.25 [-0.50, +1.00]) | 99.75% (+0.25 [-0.50, +1.25]) | 99.50% (+0.00 [-1.00, +1.00]) | **+0.25 pp** | +0.00 pp | **PASS** |
| `c3_t128_fork25` | `exp_g3` | **98.75%** | 99.75% (+1.00 [+0.00, +2.25]) | 99.25% (+0.50 [-0.75, +2.00]) | 99.50% (+0.75 [-0.50, +2.25]) | **+1.00 pp** | +0.50 pp | **PASS** |
| `c3_t128_fork25` | `c2_a_lam095` | **65.12%** | 73.50% (+8.38 [+2.00, +14.75]) | 73.38% (+8.25 [+1.87, +14.50]) | 72.50% (+7.38 [+1.12, +13.88]) | **+8.38 pp** | +7.38 pp | **PASS** |
| `c3_t256_fork25` | `v4_macro_v1` | **99.00%** | 99.75% (+0.75 [-0.25, +2.00]) | 99.75% (+0.75 [-0.25, +1.75]) | 99.25% (+0.25 [-1.00, +1.50]) | **+0.75 pp** | +0.25 pp | **PASS** |
| `c3_t256_fork25` | `exp_macro` | **98.50%** | 99.50% (+1.00 [-0.26, +2.50]) | 99.50% (+1.00 [-0.25, +2.50]) | 99.75% (+1.25 [+0.00, +2.50]) | **+1.25 pp** | +1.00 pp | **PASS** |
| `c3_t256_fork25` | `exp_g3` | **99.75%** | 100.00% (+0.25 [+0.00, +0.75]) | 100.00% (+0.25 [+0.00, +0.75]) | 100.00% (+0.25 [+0.00, +0.75]) | **+0.25 pp** | +0.25 pp | **PASS** |
| `c3_t256_fork25` | `c2_a_lam095` | **52.50%** | 51.25% (-1.25 [-8.00, +5.75]) | 50.00% (-2.50 [-9.50, +4.38]) | 55.38% (+2.88 [-3.75, +9.62]) | **+2.88 pp** | -2.50 pp | **PASS** |

## 6. Gates `G4` (R1 Late-Game Reach & Farming) & `G5` (Cleanliness)

| Arm | vs Prior `c2_a_lam095`: R20+% (`>=25%`) / R22+% (`>5%`) | vs Prior `c2_a_lam095`: `UpgFarmP1`/g (`>=1.0`) / `Max20+`/g (`>=0.5`) | `baked_W` Canary: R20+% / R22+% / `UpgFarmP1`/g | Self-Play: R20+% / `UpgFarmP1`/g | Max Draw% (`<=10%`) | Pooled `CycleAcePath`/g (`<=30`) | `G4` / `G5` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `c3_t128_fork25` | 0.0% / 0.0% | 0.00 / 0.00 | 2.2% / 0.0% / 0.00 | 0.0% / 0.00 | 3.5% (`fork_vs_v4_macro_v1`) | 1.73 (all: 2.07) | **FAIL** / **PASS** |
| `c3_t256_fork25` | 0.0% / 0.0% | 0.00 / 0.00 | 8.2% / 0.0% / 0.00 | 0.0% / 0.00 | 3.0% (`r1_vs_c3_t256_fork25`) | 1.92 (all: 2.91) | **FAIL** / **PASS** |

## 7. Step 2c Held-Out Episode-Split Fork Gate (`offside_v2026_4_r16_28_eval.btdbarch`, 400 Mirrored Games/Cell, Gate `>= 60%`)

| Candidate | Opponent | W-D-L | Score `(W+0.5D)/N` [95% CI] | P0 / P1 | Draw% | Avg / Med End R | R25+% | `SMFC`/g | `GZ`/g | `UpgFarmP1`/g | `4-2 BRF` Peak (New) /g | Gate `>=60%` |
| :--- | :--- | :---: | :---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `c3_t128_fork25` | `c2_a_lam095` | `311-4-85` | **78.25%** [74.00%, 82.38%] | 76.0% / 80.5% | 1.0% | R22.30 / R23 | 35.2% | 2.07 | 0.00 | 0.00 | 0.08 (+0.00) | **PASS** |
| `c3_t128_fork25` | `v4_macro_v1` | `300-14-86` | **76.75%** [72.75%, 80.62%] | 80.5% / 73.0% | 3.5% | R23.20 / R24 | 45.0% | 2.72 | 0.00 | 0.00 | 0.08 (+0.00) | **PASS** |
| `c3_t256_fork25` | `c2_a_lam095` | `338-0-62` | **84.50%** [80.75%, 88.00%] | 81.5% / 87.5% | 0.0% | R22.41 / R23 | 35.2% | 2.21 | 0.00 | 0.00 | 0.08 (+0.00) | **PASS** |
| `c3_t256_fork25` | `v4_macro_v1` | `346-1-53` | **86.62%** [83.38%, 89.75%] | 87.2% / 86.0% | 0.2% | R23.06 / R23 | 42.2% | 2.76 | 0.01 | 0.00 | 0.08 (+0.00) | **PASS** |
| `c3_t256_fork25` | `c3_t128_fork25` (Fork H2H) | `204-0-196` | **51.00%** [46.49%, 55.50%] | 46.0% / 56.0% | 0.0% | R25.73 / R27 | 55.8% | 4.97 | 0.00 | 0.00 | 0.08 (+0.00) | — |

## 8. Matched-Transition Horizon Test (`T=256, N=512` minus `T=128, N=1024`, Paired-by-Seed 95% CIs)

- **Direct R1-Start H2H (`c3_t256_fork25` vs `c3_t128_fork25`):** `114-4-282` -> **29.00%** [24.38%, 33.62%]
- **Direct Held-Out Fork H2H (`c3_t256_fork25` vs `c3_t128_fork25`):** `204-0-196` -> **51.00%** [46.49%, 55.50%]

| Comparison (`T=256` minus `T=128`) | Delta (pp) [95% Paired CI] |
| :--- | :---: |
| `r1_vs_c2_a_lam095` | **-12.62 pp** [-19.38, -5.88] |
| `r1_vs_v4_macro_v1` | **-0.25 pp** [-1.50, +1.00] |
| `r1_vs_baked_W` | **-8.50 pp** [-12.00, -5.00] |
| `fork_vs_c2_a_lam095` | **+6.25 pp** [+3.00, +9.62] |
| `fork_vs_v4_macro_v1` | **+9.88 pp** [+5.50, +14.12] |

## 9. Explicit Phase 3 (V5 Semi-MDP + Search) Pivot Gate Verdict

- **V4 Cycles Completed (`v2026.4`):** `3` | **Forks Tested in V4:** `True` | **Forks Prerequisite Met:** `True`
- **Any Arm Passed `G1-G5`:** `False` | **Strict Phase 3 V5 Pivot Fired:** **`True`**
- **Verdict (`TRIGGER_PHASE3_V5_PIVOT`):** FORMALLY TRIGGERED Phase 3 (V5 Semi-MDP + Search Pivot) after 3 V4 cycles on v2026.4 including episode-split neural-only R16-R28 forks + matched-transition T=256 horizon test. Triggered criteria: V5-A (worst fresh exploiter > 75% with median win <= R13 on both arms); V5-C (R1-start UpgFarmP1 < 0.2/g and R20+ < 5% still stuck on both arms even with 25% R16-R28 forks and T=256 horizon). Required before launching V5: fix the 3 Rust bugs in crates/btdb-py/src/lib.rs (step_mixed_v4_v5_into_bf16, step_slot_v5, build_awake_packed_gru_plan_into) and resolve rl/train_v5.py rollout_steps wait cutoff.

| Arm | V5-A: Worst Exp > 75% & Med <= R13 | V5-B: PPO-vs-PPO Dec Gap > 10 pp | V5-C: R1 Late-Game / Farm Stuck | Step 2c Fork Gate |
| :--- | :---: | :---: | :---: | :---: |
| `c3_t128_fork25` | **HIT** (worst 99.50%, med R12.0) | **CLEAR** (max +8.38 pp) | **HIT** (UpgF=0.00/g, SP R20+=0.0%, Prior R20+=0.0%) | **PASS** |
| `c3_t256_fork25` | **HIT** (worst 94.50%, med R13.0) | **CLEAR** (max +2.88 pp) | **HIT** (UpgF=0.00/g, SP R20+=0.0%, Prior R20+=0.0%) | **PASS** |
