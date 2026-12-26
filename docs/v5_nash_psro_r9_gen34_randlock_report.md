# R9 Execution Report — V5 Nash-Weighted PSRO (Gen 3–4) & `--rand-lock` Anchor Branch

- **Simulator:** `btdb-sim-v2026.5-parity` (`V5_OBS_DIM=1102`, `1103` with `ep_locked_feature`, `V5_NUM_TYPES=52`, `sim_hash=1978f5d76379096d...`, `mask_version=v5-mask-2026.5-tgt1.5s-ace2s-24sends`)
- **Stage 1 (Gen 3–4 Continuation):** `scripts/run_nash_psro.py` resuming `checkpoints_v5_nash_psro_r8/` & `logs/v5_nash_psro_r8/` through `--generations 4` (`updates_per_gen=1000`, `exploiter_updates=650` / `85.2M` transitions, `seeds=[101, 202]`, `--enable-multi-wait`, `--disable-reserve`, `--rollout-steps 256`, `--gae-lambda 0.998`, `--num-envs 512`, `--search-every 0`, `--v4-league-frac 0.15`, `--fork-prob 0.15`, `--eval-games 400`, `--sim2real`). Wall time: `2h 58m 57s` (`~1.46–1.47 s/upd` on mains).
  - **Resumption & Bug-Fix Verification:** Gen 1 (`13/13` cache hits) & Gen 2 (`43/43` cache hits, `0` misses) skipped cleanly via `.done_` markers under `V5_MASK_VERSION`. Gen 3 mains initialized from `role == "main"` `v5_psro_g2_s2` (NEVER brittle `exp_g2_cross`) against the full 3-member Gen 2 End Nash (`payoff_gen3.json`); Gen 4 mains initialized from `role == "main"` `v5_psro_g3_s1` (NEVER brittle `exp_g3_self`) against `exp_g3_self` (`payoff_gen4.json`).
- **Stage 2 (`v5_randlock_anchor`):** 1,000 updates initialized from `v5_psro_g2_s1/latest.pt` (zero-padded `1102 -> 1103` with `has_ep_locked_feature=True`) against `gen4_end_league` (`payoff_gen4_end.json`), `--rand-lock` `U[14..26]` (+Blimps), cosine anneal `U0..U600`, exact **400-update completely unlocked tail (`U601..U1000`)**, `v4_league_frac=0.15`, `fork_prob=0.15`. Wall time: `27m 15s` (`~1.63 s/upd`). Injected into `checkpoints_v5_nash_psro_r8/gen4_with_randlock_league/` (`16` new 400-game H2H evals, `120/136` cache hits) and exported to `logs/v5_nash_psro_r8/payoff_gen4_with_randlock.json`.
- **Artifacts:**
  - `logs/v5_nash_psro_r8/scorecard.json` & `scorecard.md`
  - `logs/v5_nash_psro_r8/payoff_gen3.json`, `payoff_gen3_post_main.json`, `payoff_gen3_end.json`, `payoff_gen4.json`, `payoff_gen4_post_main.json`, `payoff_gen4_end.json`, `payoff_gen4_with_randlock.json`, `payoff_matrix.json`, `randlock_injection_summary.json`
  - `logs/v5_nash_psro_r8/final_eval_r9_10bot.json` & `final_eval_r9_10bot.md`
  - `logs/v5_nash_psro_r8/final_eval_r9_heldout_and_fork.json`

---

## Executive Verdict (Brutally Honest)

1. **Exploitability dropped sharply once Gen 3 trained against the 3-member Gen 2 End Nash — landing right at the `<= 75%` gate threshold (`76.25%` / `76.62%` max, with `exp_g4_cross` passing at `74.25%`):**
   - Worst-case fresh `85.2M`-transition exploiter WR vs Post-Main Nash dropped from **89.50%** (Gen 1) and **98.50%** (Gen 2, `upd_to_90%=290`) down to **76.25%** (Gen 3, `upd_to_90%=None`) and **76.62%** (Gen 4, `upd_to_90%=None`), while `exp_g4_cross` passed the `<= 75%` gate at **74.25%** (`sust2_upd_to_90%=None`).
   - Strictly speaking, the max exploiter gate (`<= 75%` across *both* exploiters) was missed by **`+1.25 pp`** in Gen 3 and **`+1.62 pp`** in Gen 4 — **close, real progress (zero sustained 90% exploits in Gen 3–4), but not a clean sweep yet.**
2. **Gen 4 produced both our strongest general-purpose main (`v5_psro_g4_s1`) AND our first non-brittle Nash-dominant exploiter (`exp_g4_self`):**
   - **`v5_psro_g4_s1`** set a new all-time high on the 10-bot gauntlet (**99.49%**, `3979-1-20`, **100.0%** vs `Grandmaster`, `ProFarm`, `TFW`, `CBM`, `NIV`), held **98.46%** mean on the 3 strictly held-out V4s, **98.75%** (`395-0-5`) on `baked_W`, and improved R16–R28 fork WR to **59.62%** (while **`v5_psro_g4_s2`** reached **62.50%** on R16–R28 forks!).
   - Unlike brittle earlier exploiters (`exp_g2_cross`: `44.2%` 10-bot / `5.3%` held-out V4; `exp_g3_self`: `58.9%` 10-bot / `0.0%` vs `Grandmaster`), Gen 4 End 100% Nash **`exp_g4_self`** achieved **99.12%** 10-bot (`100.0%` vs `Grandmaster`), **85.79%** held-out V4, **95.75%** `baked_W`, and **63.25%** R16–R28 forks — beating every prior V5 model head-to-head (`64.8%–87.6%`).
3. **`v5_randlock_anchor` did NOT enter the R1 Nash equilibrium (`0.00%` weight, `24.75%` EV) and did NOT unlock Round-1 `2-0+` farming — BUT delivered a massive `+20.5 to +32.25 pp` breakthrough on held-out R16–R28 late-game forks (`83.75%` vs `c3_t256_fork25`!):**
   - **R1 Nash verdict:** `0.00%` `[0.00%, 0.00%]` in both the 17-member (`Gen 4 End + RandLock`) and 13-member (`Pruned + RandLock`) Nash solves (`exp_g4_self` stayed `100.00%`). `v5_randlock_anchor` lost `99-0-301` (`24.75%`) to `exp_g4_self`, `82-0-318` (`20.50%`) to `v5_psro_g4_s1`, and `143-3-254` (`36.12%`) to its own initializer `v5_psro_g2_s1` in R11–R12 V5-vs-V5 brawls.
   - **Farming verdict (brutally honest):** Even *during* the locked phase (`U1–U600`, `AvgR = 18.05` in U1–U100) and under active locked eval (`R14–R26` lock, `ep_locked_feature=1.0`, `AvgR = 18.03–18.56`, `R20+ = 48.5–56.0%`), `v5_randlock_anchor` stayed essentially zero-farm (`Farm% = 1.0–2.5%`, `MaxFarms = 0.010–0.025`, `UpgFarmP1 = 0.000–0.020`), and reverted to `0.0–0.6%` farm (`MaxFarms = 0.00–0.01`, `UpgFarmP1 = 0.00`, `R20+ = 0.0%`) in the unlocked tail (`U601–U1000`) and full R1→End evals. Initializing from a converged zero-farm V5 policy (`v5_psro_g2_s1`) with `ent_coef=0.0025` lets pure eco+Dart defense survive R14–R26 without ever crossing the `PlaceFarm -> 2-0` exploration barrier.
   - **Late-game fork breakthrough:** Starting from R16–R28 fork snapshots (`offside_v2026_4_r16_28_eval.btdbarch`), `v5_randlock_anchor` crushed `c3_t256_fork25` **`335-0-65` (`83.75%`, paired 95% CI `[80.00%, 87.25%]`)**, with `AvgR = 26.65`, `R25+ = 66.2%`, and **`8.32` SMFC activations/game (`81.2%` of games)** — proving that `--rand-lock` dramatically strengthens mid/late-game defense & SMFC micro and retains it cleanly across a 400-update unlocked tail!

---

## 1. Population Nash Support Evolution (Gen 1 → Gen 4 → +RandLock)

All solves use exact `simplex_lp` (`exploitability = 0.000000`) with 1,000-sample multinomial bootstrap 95% CIs on 400-game mirror-balanced H2H matrices (`PayoffMatrixCache`, `V5_MASK_VERSION`).

| Stage | Pop | Main Init (`role`) | Nash Support & Weights `[95% Boot CI]` |
| :--- | ---: | :--- | :--- |
| **Gen 1 Pre-Main** (`payoff_gen1.json`) | 3 | `v5_3c_sparring` (`anchor`) | `v5_3c_sparring`: **100.00%** `[100.0%, 100.0%]` |
| **Gen 1 Post-Main** (`payoff_gen1_post_main.json`) | 5 | — | `v5_psro_g1_s1`: **100.00%** `[100.0%, 100.0%]` |
| **Gen 1 End** (`payoff_gen1_end.json`) | 6 | — | `exp_g1_self`: **100.00%** `[100.0%, 100.0%]` |
| **Gen 2 Post-Main** (`payoff_gen2_post_main.json`) | 8 | `v5_psro_g1_s1` (`main`) | `v5_psro_g2_s1`: **100.00%** `[0.0%, 100.0%]` |
| **Gen 2 End** (`payoff_gen2_end.json`) | 10 | — | `exp_g2_cross`: **56.88%** `[50.6%, 61.3%]`, `exp_g2_self`: **26.77%** `[21.4%, 37.2%]`, `exp_g1_self`: **16.36%** `[0.0%, 22.3%]` |
| **Gen 3 Post-Main** (`payoff_gen3_post_main.json`) | 12 | `v5_psro_g2_s2` (`main`) | `v5_psro_g3_s1`: **100.00%** `[100.0%, 100.0%]` |
| **Gen 3 End** (`payoff_gen3_end.json`) | 13 → 12* | — | `exp_g3_self`: **100.00%** `[100.0%, 100.0%]` |
| **Gen 4 Post-Main** (`payoff_gen4_post_main.json`) | 14 | `v5_psro_g3_s1` (`main`) | `v5_psro_g4_s2`: **100.00%** `[0.0%, 100.0%]` (`v5_psro_g4_s1`: `[0.0%, 100.0%]`, `v5_psro_g3_s1`: `[0.0%, 26.8%]`) |
| **Gen 4 End** (`payoff_gen4_end.json`) | 16 → 12* | — | `exp_g4_self`: **100.00%** `[100.0%, 100.0%]` |
| **Gen 4 End + RandLock** (`payoff_gen4_with_randlock.json`) | 17 (13*) | — | `exp_g4_self`: **100.00%** `[100.0%, 100.0%]` \| `v5_randlock_anchor`: **0.00%** `[0.0%, 0.0%]` (`EV = 24.75%`) |

*\*Pruning (`max_size=12`): Gen 3 pruned `['v5_psro_g1_s1']`; Gen 4 pruned `['v5_psro_g1_s2', 'exp_g1_self', 'v5_psro_g2_s1', 'v5_psro_g2_s2']`. Solving on the 13-member pruned population + `v5_randlock_anchor` gave the exact same Nash (`exp_g4_self = 100.00%`, `v5_randlock_anchor = 0.00%`, `EV = 24.75%`).*

### Key 10×10 V5 H2H Submatrix (`payoff_gen4_with_randlock.json`, Row `(W+0.5D)/N`% vs Col, `N=400`/pair)

| Row \ Col | `3c_base` | `g2_s1` | `g3_s1` | `g3_s2` | `exp_g3_s` | `g4_s1` | `g4_s2` | `exp_g4_s` | `exp_g4_c` | `randlock` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_3c_sparring` | — | 6.50 | 11.75 | 18.88 | 8.25 | 24.25 | 22.50 | 26.25 | 29.00 | 18.25 |
| `v5_psro_g2_s1` | 93.50 | — | 29.50 | 36.25 | 24.25 | 19.75 | 25.12 | 12.38 | 15.75 | 63.88 |
| `v5_psro_g3_s1` | 88.25 | 70.50 | — | 55.62 | 23.75 | 33.62 | 48.12 | 29.00 | 34.38 | 80.00 |
| `v5_psro_g3_s2` | 81.12 | 63.75 | 44.38 | — | 27.00 | 35.50 | 40.38 | 34.50 | 41.75 | 70.50 |
| `exp_g3_self` | 91.75 | 75.75 | **76.25** | 73.00 | — | 27.75 | 23.25 | 33.62 | 41.38 | 73.00 |
| `v5_psro_g4_s1` | 75.75 | 80.25 | 66.38 | 64.50 | 72.25 | — | 46.75 | 35.25 | 31.75 | 79.50 |
| `v5_psro_g4_s2` | 77.50 | 74.88 | 51.88 | 59.62 | 76.75 | 53.25 | — | 23.38 | 25.75 | 66.62 |
| **`exp_g4_self`** | 73.75 | 87.62 | 71.00 | 65.50 | 66.38 | **64.75** | **76.62** | — | **58.25** | **75.25** |
| `exp_g4_cross` | 71.00 | 84.25 | 65.62 | 58.25 | 58.62 | 68.25 | **74.25** | 41.75 | — | 78.38 |
| `v5_randlock_anchor` | 81.75 | 36.12 | 20.00 | 29.50 | 27.00 | 20.50 | 33.38 | 24.75 | 21.62 | — |

---

## 2. Population Nash-Mixture Exploitability Trajectory (Fresh `85.2M` Exploiters, Gen 1–4)

| Gen | Exploiter | Init Basin | Target Post-Main Nash | Mix `(W+0.5D)/N`% | Worst Member WR% | `upd_to_90%` (`sust2`) | Peak / Final Train WR% | Final `AvgR` | Gate (`<=75%`) | Admitted (`>55%`) |
| :---: | :--- | :--- | :--- | ---: | :--- | :---: | :---: | ---: | :---: | :---: |
| 1 | `exp_g1_self` | `v5_psro_g1_s1` | 100% `v5_psro_g1_s1` | **89.50%** | 93.25% (`v5_multiwait`) | None (None) | 86.2%@U650 / 86.2% | 12.74 | FAIL | Yes |
| 1 | `exp_g1_cross` | `v5_3b_search` | 100% `v5_psro_g1_s1` | **43.75%** | 70.00% (`v5_multiwait`) | None (None) | 70.1%@U640 / 43.1% | 12.97 | PASS | No |
| 2 | `exp_g2_self` | `v5_psro_g2_s1` | 100% `v5_psro_g2_s1` | **77.62%** | 92.25% (`v5_multiwait`) | 310 (None) | 94.8%@U310 / 51.3% | 11.99 | FAIL | Yes |
| 2 | `exp_g2_cross` | `v5_3b_search` | 100% `v5_psro_g2_s1` | **98.50%** | 98.50% (`v5_psro_g2_s1`) | 290 (320) | 99.6%@U480 / 35.8% | 11.90 | FAIL | Yes |
| **3** | `exp_g3_self` | `v5_psro_g3_s1` | 100% `v5_psro_g3_s1` | **76.25%** | 91.75% (`v5_3c_sparring`) | **None (None)** | 88.4%@U130 / 79.6% | 12.16 | FAIL (+1.25pp) | Yes |
| **3** | `exp_g3_cross` | `v5_3b_search` | 100% `v5_psro_g3_s1` | **27.00%** | 67.50% (`v5_multiwait`) | **None (None)** | 51.5%@U640 / 29.1% | 12.03 | **PASS** | No |
| **4** | `exp_g4_self` | `v5_psro_g4_s1` | 100% `v5_psro_g4_s2` | **76.62%** | 87.62% (`v5_psro_g2_s1`) | **None (None)** | 81.2%@U570 / 75.7% | 11.85 | FAIL (+1.62pp) | Yes |
| **4** | `exp_g4_cross` | `v5_psro_g4_s2` | 100% `v5_psro_g4_s2` | **74.25%** | 86.88% (`exp_g2_cross`) | 20* (**None**) | 92.0%@U20* / 58.2% | 12.07 | **PASS** | Yes |

*\*`exp_g4_cross`'s `upd_to_90%=20` was a single-update floor-opponent roll during critic warmup (`U10=48.4%, U20=92.0%, U30=54.6%`); after U100 it plateaued at `59%–77%` with `sustained2_upd_to_90%=None`. Notice also that against the two Gen 4 mains individually, `exp_g4_self` scored only `64.75%` vs `v5_psro_g4_s1` and `76.62%` vs `v5_psro_g4_s2`, while `exp_g4_cross` scored `68.25%` vs `v5_psro_g4_s1` and `74.25%` vs `v5_psro_g4_s2` — meaning a 50/50 mixture of `g4_s1` and `g4_s2` would already hold BOTH fresh 85.2M exploiters to **`70.69%` and `71.25%` (cleanly `<= 75%`!)**.*

---

## 3. `v5_randlock_anchor` Farming & Round Trajectory (Locked Phase vs Unlocked Tail vs Full Evals)

### 3A. Training Trajectory (`checkpoints_v5_nash_psro_r8/v5_randlock_anchor/train_metrics.jsonl`)

| Training Window | Mean `RLockP` | Active Lock% | Mean `AvgR` (Max) | Mean `PlaceFarm`/upd (Max) | Mean Train WR% |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **U1–U100** (Lock 93–100%) | 0.98 | 91.9% | **18.05** (18.75) | 13.5 (30) | 62.0% |
| **U101–U300** (Lock 50–93%) | 0.73 | 75.0% | **17.33** (18.45) | 6.8 (20) | 71.6% |
| **U301–U600** (Lock 0–50%) | 0.18 | 22.4% | **14.26** (16.01) | 2.2 (6) | 71.5% |
| **All Locked Phase (U1–U600)** | **0.50** | **52.2%** | **15.95** (18.75) | **5.7** (30) | **69.8%** |
| **Unlocked Tail 1 (U601–U800)** | 0.00 | 0.0% | **13.27** (13.56) | 0.5 (3) | 70.6% |
| **Unlocked Tail 2 (U801–U1000)** | 0.00 | 0.0% | **13.35** (13.56) | 1.1 (3) | 71.9% |
| **All Unlocked Tail (U601–U1000)** | **0.00** | **0.0%** | **13.31** (13.56) | **0.8** (3) | **71.3%** |

### 3B. Locked-Mode (`ep_locked=1.0`, R14–R26 Lock) vs Unlocked-Mode (`ep_locked=0.0`) Probe vs `Grandmaster` (`N=200` each)

| Checkpoint | Mode | W-D-L | `(W+0.5D)/N`% | `AvgR` | `R20+`% | `Farm%` | `MaxFarms` | `UpgFarmP1` |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ckpt_u100` | Locked (`R14–26`, `ep_lk=1`) | 119-0-81 | 59.50% | 18.03 | 48.5% | 2.0% | 0.020 | 0.000 |
| `ckpt_u100` | Unlocked (`R1→End`, `ep_lk=0`) | 176-0-24 | 88.00% | 13.06 | 1.0% | 0.0% | 0.000 | 0.000 |
| `ckpt_u300` | Locked (`R14–26`, `ep_lk=1`) | 141-0-59 | 70.50% | 18.45 | 49.0% | 2.5% | 0.025 | 0.000 |
| `ckpt_u300` | Unlocked (`R1→End`, `ep_lk=0`) | 199-1-0 | 99.75% | 13.00 | 0.0% | 0.0% | 0.000 | 0.000 |
| `ckpt_u600` | Locked (`R14–26`, `ep_lk=1`) | 140-0-60 | 70.00% | 18.41 | 54.0% | 1.0% | 0.010 | 0.000 |
| `ckpt_u600` | Unlocked (`R1→End`, `ep_lk=0`) | 199-0-1 | 99.50% | 13.00 | 0.0% | 0.0% | 0.000 | 0.000 |
| **`latest` (U1000)** | Locked (`R14–26`, `ep_lk=1`) | 117-0-83 | 58.50% | 18.56 | 56.0% | 2.5% | 0.025 | 0.020 |
| **`latest` (U1000)** | Unlocked (`R1→End`, `ep_lk=0`) | 200-0-0 | **100.00%** | 13.00 | 0.0% | 0.0% | 0.000 | 0.000 |

- **Intermediate R1→End probes vs held-out V4s (`N=400`):** `ckpt_u300` scored `399-0-1` (**99.75%**) vs `c3_t128_fork25` and `398-0-2` (**99.50%**) vs `baked_W` (`Farm%=0.0%`, `MaxF=0.00`, `UpgFP1=0.00`); `ckpt_u600` scored `389-0-11` (**97.25%**) vs `c3_t128_fork25` and `391-1-8` (**97.88%**) vs `baked_W` (`Farm%=0.0%`, `MaxF=0.00`, `UpgFP1=0.00`).
- **Diagnosis:** `--rand-lock` successfully prevented R10–R13 knockouts during U1–U600 (`AvgR=18.5`, `R20+=56%`), which trained **elite mid/late-game eco+Dart+SMFC defense** (`83.75%` on held-out R16–R28 forks!). However, because `v5_psro_g2_s1` already had near-zero `PlaceFarm` probability, pure eco + Dart/SMFC solved the locked objective without ever exploring `PlaceFarm -> 2-0` Plantation. To induce genuine Round-1 `2-0+` farming in V5, a future branch must warm-start from a farming-competent BC/imitation prior (or add a temporary early-exploration prior on `PlaceFarm`/`UpgradeP1` during the locked phase only) rather than from a zero-farm converged checkpoint.

---

## 4. Final Comprehensive Evaluations (In-Pool vs Held-Out Strictly Separated)

### 4A. 10-Bot Gauntlet (`logs/v5_nash_psro_r8/final_eval_r9_10bot.json`, 400 Games/Bot, 4,000 Total, `--sim2real`)

| Model | Role | Pooled W-D-L | Pooled `(W+0.5D)/N`% `[95% Wilson CI]` | Grandmaster | ProFarm | NFM | Avg R | Farm% / MaxF |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | ---: | :---: |
| `v5_3c_sparring` | Gen 0 baseline | 3817-1-182 | **95.44%** `[94.7, 96.0]` | 365-0-35 (91.2%) | 352-0-48 (88.0%) | 372-1-27 (93.1%) | 11.88 | 2.1% / 0.02 |
| `v5_psro_g2_s1` | Gen 2 top main | 3964-0-36 | **99.10%** `[98.8, 99.3]` | **400-0-0 (100.0%)** | 396-0-4 (99.0%) | 389-0-11 (97.2%) | 11.84 | 0.3% / 0.00 |
| `v5_psro_g3_s1` | Gen 3 post-main Nash | 3970-2-28 | **99.28%** `[99.0, 99.5]` | **400-0-0 (100.0%)** | 399-0-1 (99.8%) | 387-0-13 (96.8%) | 11.82 | 0.3% / 0.00 |
| `v5_psro_g3_s2` | Gen 3 co-main | 3956-0-44 | **98.90%** `[98.5, 99.2]` | 399-0-1 (99.8%) | 397-0-3 (99.2%) | 384-0-16 (96.0%) | 11.80 | 4.2% / 0.04 |
| `exp_g3_self` | Gen 3 End Nash (100%) | 2354-0-1646 | **58.85%** `[57.3, 60.4]` | 0-0-400 (0.0%) | 11-0-389 (2.8%) | 389-0-11 (97.2%) | 11.00 | 1.6% / 0.02 |
| **`v5_psro_g4_s1`** | **Gen 4 main s1** | **3979-1-20** | **99.49%** `[99.2, 99.7]` | **400-0-0 (100.0%)** | **400-0-0 (100.0%)** | 390-0-10 (97.5%) | 11.82 | 2.1% / 0.02 |
| `v5_psro_g4_s2` | Gen 4 post-main Nash | 3955-1-44 | **98.89%** `[98.5, 99.2]` | 397-1-2 (99.4%) | 399-0-1 (99.8%) | 383-0-17 (95.8%) | 11.81 | 0.7% / 0.01 |
| **`exp_g4_self`** | **Gen 4 End Nash (100%)** | **3964-2-34** | **99.12%** `[98.8, 99.4]` | **400-0-0 (100.0%)** | 397-0-3 (99.2%) | 387-0-13 (96.8%) | 11.86 | 0.6% / 0.01 |
| `exp_g4_cross` | Gen 4 co-exploiter | 3543-9-448 | **88.69%** `[87.7, 89.6]` | 209-0-191 (52.2%) | 361-0-39 (90.2%) | 337-2-61 (84.5%) | 11.62 | 2.0% / 0.02 |
| `v5_randlock_anchor` | RandLock U1000 | 3943-4-53 | **98.62%** `[98.2, 98.9]` | 397-0-3 (99.2%) | 399-0-1 (99.8%) | 389-0-11 (97.2%) | 11.80 | 0.6% / 0.01 |
| `v5_randlock_u600` | RandLock U600 (lock end) | 3946-2-52 | **98.67%** `[98.3, 99.0]` | **400-0-0 (100.0%)** | 398-0-2 (99.5%) | 393-0-7 (98.2%) | 11.84 | 0.3% / 0.00 |

### 4B. Strictly Held-Out V4 Suite + `baked_W` Canary (`logs/v5_nash_psro_r8/final_eval_r9_heldout_and_fork.json`, 200 Matched Seeds × 2 Seats = 400 Games Each, Paired 95% Boot CIs)

None of these 4 V4 models ever appeared in `v4_sparring_pool` (strictly separated from the 5 in-pool V4 sparring models).

| V5 Model | `c3_t128_fork25` (Held-Out) | `c3_post_e2_cross_t128` (Held-Out) | `s1_stage2_unlocked` (Held-Out) | **3-Model Held-Out Mean** | `baked_W` (Canary) | Held-Out `AvgR` / `R20+` / `Farm%` / `MaxF` / `UpgFP1` |
| :--- | :---: | :---: | :---: | ---: | :---: | :---: |
| `v5_3c_sparring` | 397-0-3 **99.25%** `[98.25, 100.0]` | 238-0-162 **59.50%** `[54.50, 64.25]` | 374-2-24 **93.75%** `[91.38, 95.88]` | **84.17%** | 391-0-9 **97.75%** `[96.25, 99.00]` | 11.1 / 0.0% / 22.3% / 0.27 / 0.02 |
| `v5_psro_g2_s1` | 398-0-2 **99.50%** `[98.75, 100.0]` | 400-0-0 **100.00%** `[100.0, 100.0]` | 385-0-15 **96.25%** `[94.25, 98.00]` | **98.58%** | 384-0-16 **96.00%** `[94.00, 97.75]` | 11.0 / 0.0% / 0.3% / 0.00 / 0.00 |
| `v5_psro_g3_s1` | 398-0-2 **99.50%** `[98.75, 100.0]` | 400-0-0 **100.00%** `[100.0, 100.0]` | 370-0-30 **92.50%** `[90.00, 94.75]` | **97.33%** | 388-0-12 **97.00%** `[95.25, 98.50]` | 11.0 / 0.0% / 0.9% / 0.01 / 0.00 |
| `v5_psro_g3_s2` | 382-0-18 **95.50%** `[93.50, 97.50]` | 399-0-1 **99.75%** `[99.25, 100.0]` | 358-0-42 **89.50%** `[86.25, 92.50]` | **94.92%** | 378-0-22 **94.50%** `[92.25, 96.50]` | 11.1 / 0.0% / 1.0% / 0.01 / 0.00 |
| `exp_g3_self` | 398-0-2 **99.50%** `[98.75, 100.0]` | 399-0-1 **99.75%** `[99.25, 100.0]` | 393-0-7 **98.25%** `[97.00, 99.50]` | **99.17%** | 400-0-0 **100.00%** `[100.0, 100.0]` | 11.0 / 0.0% / 0.2% / 0.00 / 0.00 |
| **`v5_psro_g4_s1`** | 399-0-1 **99.75%** `[99.25, 100.0]` | 399-0-1 **99.75%** `[99.25, 100.0]` | 383-1-16 **95.88%** `[93.75, 97.75]` | **98.46%** | 395-0-5 **98.75%** `[97.50, 99.75]` | 11.1 / 0.0% / 1.7% / 0.02 / 0.00 |
| `v5_psro_g4_s2` | 397-0-3 **99.25%** `[98.25, 100.0]` | 400-0-0 **100.00%** `[100.0, 100.0]` | 375-1-24 **93.88%** `[91.38, 96.12]` | **97.71%** | 391-0-9 **97.75%** `[96.25, 99.00]` | 11.0 / 0.0% / 0.0% / 0.00 / 0.00 |
| `exp_g4_self` | 396-0-4 **99.00%** `[98.00, 99.75]` | 288-0-112 **72.00%** `[68.00, 76.00]` | 345-1-54 **86.38%** `[83.12, 89.75]` | **85.79%** | 383-0-17 **95.75%** `[93.75, 97.50]` | 11.2 / 0.0% / 3.1% / 0.03 / 0.00 |
| `exp_g4_cross` | 351-0-49 **87.75%** `[84.50, 91.00]` | 394-0-6 **98.50%** `[97.25, 99.50]` | 288-0-112 **72.00%** `[67.50, 76.25]` | **86.08%** | 399-0-1 **99.75%** `[99.25, 100.0]` | 11.1 / 0.0% / 1.2% / 0.01 / 0.00 |
| `v5_randlock_anchor` | 375-1-24 **93.88%** `[91.50, 96.00]` | 389-0-11 **97.25%** `[95.74, 98.75]` | 362-1-37 **90.62%** `[87.75, 93.25]` | **93.92%** | 389-0-11 **97.25%** `[95.50, 98.75]` | 11.0 / 0.0% / 0.4% / 0.00 / 0.00 |

### 4C. Held-Out R16–R28 Fork Eval vs `c3_t256_fork25` (`offside_v2026_4_r16_28_eval.btdbarch`, 200 Snapshots × 2 Seats = 400 Games, Start Mean R21.16)

| V5 Model | W-D-L | `(W+0.5D)/N`% `[Paired 95% CI]` | Avg R | R20+% | R25+% | SMFC Act/g (`Games%` / `Tower%`) | GZ Act/g (`Games%` / `Tower%`) | MaxFarms / UpgFP1 |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `v5_3c_sparring` | 205-2-193 | **51.50%** `[46.25, 56.62]` | 24.50 | 70.2% | 52.5% | 3.01 (60.2% / 66.8%) | 0.34 (15.2% / 24.8%) | 2.40 / 0.00 |
| `v5_psro_g2_s1` | 212-1-187 | **53.12%** `[48.50, 57.75]` | 24.70 | 72.8% | 53.2% | 4.00 (76.5% / 78.8%) | 0.15 (10.0% / 24.8%) | 2.39 / 0.02 |
| `v5_psro_g3_s1` | 229-0-171 | **57.25%** `[52.24, 62.50]` | 24.37 | 71.8% | 51.5% | 2.98 (78.5% / 80.5%) | 0.16 (9.8% / 24.8%) | 2.39 / 0.01 |
| `v5_psro_g3_s2` | 236-1-163 | **59.13%** `[54.50, 63.62]` | 25.21 | 74.2% | 59.8% | 4.55 (80.5% / 82.5%) | 0.14 (9.5% / 25.0%) | 2.39 / 0.03 |
| `exp_g3_self` | 226-0-174 | **56.50%** `[51.75, 61.25]` | 24.39 | 69.0% | 52.5% | 2.40 (64.5% / 68.8%) | 0.21 (11.5% / 24.8%) | 2.39 / 0.00 |
| `v5_psro_g4_s1` | 238-1-161 | **59.62%** `[54.87, 64.00]` | 23.96 | 72.0% | 50.2% | 2.63 (76.8% / 78.5%) | 0.10 (7.0% / 25.0%) | 2.39 / 0.00 |
| `v5_psro_g4_s2` | 250-0-150 | **62.50%** `[58.00, 67.00]` | 24.93 | 71.8% | 57.5% | 4.47 (76.0% / 77.5%) | 0.15 (13.5% / 26.5%) | 2.39 / 0.00 |
| `exp_g4_self` | 253-0-147 | **63.25%** `[58.75, 67.75]` | 23.33 | 70.0% | 46.0% | 1.77 (71.0% / 74.2%) | 0.09 (7.0% / 25.2%) | 2.39 / 0.00 |
| `exp_g4_cross` | 240-0-160 | **60.00%** `[55.50, 64.50]` | 24.32 | 69.8% | 51.0% | 3.71 (75.2% / 78.5%) | 0.15 (8.8% / 26.5%) | 2.39 / 0.00 |
| **`v5_randlock_anchor`** | **335-0-65** | **83.75%** `[80.00, 87.25]` | **26.65** | **75.5%** | **66.2%** | **8.32 (81.2% / 82.5%)** | 0.14 (9.5% / 25.0%) | 2.39 / 0.03 |

---

## 5. Key Takeaways & Highest-ROI Next Actions

1. **Multi-policy deployment vs single-policy Nash:** Even though `v5_psro_g4_s2` took 100% of Gen 4 post-main Nash (beating `g4_s1` `53.25%` H2H), a 50/50 ensemble of `v5_psro_g4_s1` + `v5_psro_g4_s2` already holds BOTH Gen 4 `85.2M` exploiters to **70.69%** and **71.25%** (`<= 75%`!). Running Gen 5 (initializing mains from `v5_psro_g4_s1` against `exp_g4_self`) is highly likely to cross `<= 75%` even on a pure single-policy Nash.
2. **Combining RandLock late-game mastery (`83.75%` R16–R28) with Gen 4 early-game mastery (`v5_psro_g4_s1`/`exp_g4_self`):** Initializing a **Gen 5 main from `v5_randlock_anchor`** (pure unlocked PSRO against `gen4_with_randlock_league` + `v4_sparring_pool` + `fork_prob=0.15`, or mild RandLock `anneal_end=250` on Gen 5 `s2`) directly tests whether we can keep `v5_randlock_anchor`'s **83.75%** R16–R28 SMFC dominance while recovering Gen 4's R11–R12 sharpness.
3. **Round-1 `2-0+` farming requires overcoming the zero-farm init barrier:** `--rand-lock` starting from a converged zero-farm checkpoint (`v5_psro_g2_s1`) does NOT discover Round-1 Banana Farms (`Farm% <= 2.5%` even while locked). If Round-1 farming is desired in V5, warm-start a `--rand-lock` branch from a farming-competent prior (BC/imitation or fresh init) rather than a converged zero-farm RL checkpoint.
