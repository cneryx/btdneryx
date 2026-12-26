# R10 Diagnostic Probes — Consolidated Report (Phase A, Phase B1 & Phase B2)

- **Generated (UTC):** `2026-12-26T03:20:00Z`
- **Simulator:** `btdb-sim-v2026.5-parity` (`sim_hash=1978f5d76379096d...`, `V5_OBS_DIM=1102`, `V5_NUM_TYPES=52`, `sim2real=True`, `T=1.0`, `frame_skip=6`, `max_ticks=20000`)
- **Primary Source Artifacts:**
  - Phase A Report & JSON: [r10_phase_a_reality_check.md](file:///C:/Users/Chris/.t3/projects/btdneryx/docs/r10_phase_a_reality_check.md) | [phase_a_reality_check.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r10_probes/phase_a_reality_check.json)
  - Phase B1 JSON & Eval Script: [phase_b1_qre_exploitability.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r10_probes/phase_b1_qre_exploitability.json) | [eval_r10_phase_b1.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/eval_r10_phase_b1.py)
  - Phase B2 JSON & Eval Script: [phase_b2_farming_discovery.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r10_probes/phase_b2_farming_discovery.json) | [eval_r10_phase_b2.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/eval_r10_phase_b2.py)

---

## Executive Scorecard — All 3 R10 Probe Gates

| Probe | Gate Criterion | Headline Result | Verdict | Strategic Decision |
| :--- | :--- | :--- | :---: | :--- |
| **Phase A** *(Reality Check)* | Beat patched `DFAReferenceController` (`> 50%`, non-binary) + hold OOD maps | 3/4 V5 models **lost** to `DFARef` (`exp_g4_self` **17.75%**, `g4_s1` **44.75%**, `randlock` **15.00%**); `0.00` Farms across 1,600 games; OOD 9-map WR collapses to **45.3%–46.7%** (`0–2%` on long tracks) | **FAIL** | Gen 4 R1 Nash is a zero-Farm Offside-overfitted `6× 0-1 Ace` R12 rush optimum. Add `DFARef` + multi-map to R10. |
| **Phase B1** *(3-Policy QRE Mix)* | Fresh `85.2M` exploiters `<= 68%` (`<= 65%` stretch) vs 3-policy QRE mix | `exp_qre_self` = **75.64%** `[73.11, 78.08]` (**FAIL**); `exp_qre_cross` = **67.55%** `[64.89, 70.19]` (PASS `<=68%`); **neither** ever hit 90% (`-18.1 pp` vs single-policy `93.75%`) | **FAIL** *(worst-of-2 > 68%)* | QRE mixing delivers huge `-18 pp` exploitability reduction, but 3 policies from the **same R12 Ace-rush basin** cannot break `<= 65–68%`. Need true cross-basin strategic diversity. |
| **Phase B2** *(Locked Farming Gate)* | Pure-RL `--type-explore-eps` + `100% RandLock` hits `UpgFarmP1 >= 1.5/g` **AND** `Max 2-0+ >= 0.7/g` | Warm arm: `UpgFarmP1 = 0.235–0.245/g`, `Max 2-0+ = 0.025–0.030/g`, `bias[4]` rank **51/52**. Fresh arm: `Max 2-0+ = 0.005–0.065/g`, `bias[4]` rank **52/52** (`0-0-200` vs GM) | **FAIL** | Pure-RL exploration + `RandLock` **cannot** bootstrap `0-0 -> 1-0 -> 2-0` Plantation macro in 300u. **Pivot directly to R5–R7 Early-Farm Fork Annealing.** |

**Step 0 GPU Parity Smoke:** [test_priority3_obs_wiring.py](file:///C:/Users/Chris/.t3/projects/btdneryx/tests/test_priority3_obs_wiring.py) passed (`4/4` tests, `0.00e+00` legacy logit drift); 2-update GPU CUDA-Graph smoke with `--type-explore-eps 0.03` passed with zero errors (`kl=0.0045 -> 0.0012`).

---

## 1. Phase A — Strategic Reality Check Summary

Full breakdown in [r10_phase_a_reality_check.md](file:///C:/Users/Chris/.t3/projects/btdneryx/docs/r10_phase_a_reality_check.md).

### A1. H2H vs Patched `DFAReferenceController` (`400` Mirrored Games/Model, Offside, Unlocked `ep_locked=0.0`)

| V5 Model | V5 W-D-L | V5 Score `[Paired 95% CI]` | V5 P0 / P1 | AvgR (Med) | R20+% | V5 `MaxF` / `UpgFP1` | `DFARef` `MaxF` / `UpgFP1` (`2-0+`) | Gate |
| :--- | :---: | :---: | :---: | :---: | ---: | :---: | :---: | :---: |
| `v5_psro_g4_s1` | `179-0-221` | **44.75%** `[39.75, 50.00]` | 45.0% / 44.5% | 15.51 (14) | 12.5% | `0.00` / `0.00` | `2.17` / `5.49` (`1.93`) | **FAIL** |
| `v5_psro_g4_s2` | `265-0-135` | **66.25%** `[61.75, 70.75]` | 70.0% / 62.5% | 13.43 (13) | 0.2% | `0.00` / `0.00` | `2.20` / `4.26` (`2.00`) | **R13-Only** |
| `exp_g4_self` *(100% Nash)* | `71-0-329` | **17.75%** `[14.25, 21.50]` | 20.0% / 15.5% | 14.91 (14) | 0.0% | `0.00` / `0.00` | `2.55` / `5.74` (`2.00`) | **FAIL (CRITICAL)** |
| `v5_randlock_anchor` | `60-0-340` | **15.00%** `[11.75, 18.51]` | 13.5% / 16.5% | 15.48 (14) | 0.2% | `0.00` / `0.00` | `2.23` / `6.36` (`1.96`) | **FAIL (CRITICAL)** |

- Every V5 model placed **`0.00` Farms** across all 1,600 games and liquidated `9.5–12.3` towers/g to spam `14.4–17.2` `GroupedRainbows`/g on R13. Whenever `DFARef` survived R13 (`2-0` Plantations + `4-2` Juggernauts + TBs), V5 was bankrupt (`v5_psro_g4_s2` went `1-0-135` / `0.7%` past R13; `exp_g4_self` went `0-0-329`).

### A2. R11–R13 Kill Forensics (`20` Mirrored Games, `exp_g4_self` vs `v5_psro_g4_s1`)

- **Degenerate `6× 0-1 Pineapple Ace` Piggy-Bank Meta:** `20/20` games featured `0` Farms, `0` `4-x` Juggernauts, and `6–7` `0-1`/`0-2` Aces used as an 80%-refundable cash vault (`AvgDeathR=11.95`). `100%` of `exp_g4_self` wins (`13/13`) liquidated an avg of `4.31` towers in the final 15s to flood `9.92` `GroupedZebras`/g.
- **Chronic Defensive Under-Boosting:** **`20/20` losers (100%)** died holding unused Tower Boosts (`avg 2.00` TBs left, `$403` unspent cash).

### A3. Held-Out R16–R28 Fork H2H (`400` Mirrored Games/Pair)

| Matchup (`A` vs `B`) | `A` W-D-L | `A` Score `[Paired 95% CI]` | AvgR | R25+% | `A` / `B` SMFC/g | `A` / `B` GZ/g |
| :--- | :---: | :---: | ---: | ---: | :---: | :---: |
| `v5_randlock_anchor` vs `v5_psro_g4_s1` | `264-1-135` | **66.12%** `[61.37, 70.50]` | 24.16 | 54.0% | **5.57** / 2.92 | 0.11 / 0.08 |
| `v5_randlock_anchor` vs `exp_g4_self` | `283-1-116` | **70.88%** `[66.12, 75.50]` | 23.68 | 52.8% | **4.50** / 2.00 | 0.09 / 0.07 |

- `RandLock` imparted real late-game SMFC micro (`+16 to +21 pp`), but **Ground Zero (`GZ`) activation remains broken (`0.07–0.11/g`)** for all models.

### A4. Zero-Shot 10-Map Stress Eval (`50` Games/Map × `10` Maps × `2` Bots)

| Model | Offside vs GM / ProFarm | 9 OOD Maps vs GM (N=450) | 9 OOD Maps vs ProFarm (N=450) | Combined 9 OOD Maps (N=900) | Long Maps (`yin_yang`, `battle_river`, `bloon_circles`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v5_psro_g4_s1` | **100.0%** / **98.0%** | **47.11%** `[42.5, 51.7]` (`212-0-238`) | **43.56%** `[39.0, 48.2]` (`196-0-254`) | **45.33%** `[42.1, 48.6]` (`408-0-492`) | **0%–2%** (`0–1` wins / `50`!) |
| `v5_randlock_anchor` | **100.0%** / **100.0%** | **43.89%** `[39.4, 48.5]` (`197-1-252`) | **49.56%** `[45.0, 54.2]` (`223-0-227`) | **46.72%** `[43.5, 50.0]` (`420-1-479`) | **0%–2%** (`0–1` wins / `50`!) |

- Catastrophic `-50 to -56 pp` OOD collapse: on longer tracks (`rbs >= 19.5`), bots easily survive the memorized R13 Rainbow all-out and punish V5's zero-Farm bankruptcy (`0%–2%` WR).

---

## 2. Phase B1 — Direct Fresh Exploiter Stress-Test on 3-Policy Gen 4 QRE Mix

### Protocol
- **Target 3-Policy QRE Mixture** ([qre_mix_payoff.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r10_probes/qre_mix_payoff.json)):
  `0.40 * exp_g4_self + 0.35 * v5_psro_g4_s1 + 0.25 * v5_psro_g4_s2` (verified in `train_v5.py` stdout: `39.7% / 34.9% / 25.4%`).
- **Exploiters:** 2 fresh `650`-update (`85.2M` transitions, `N=512, T=256`, exact Gen 4 exploiter hyperparams: `lr 2e-4 -> 3e-5`, `critic-lr 5e-4`, `critic-warmup-updates 15`, `ent 0.004 -> 0.0005`, `sub-ent-mult 0.05`, `target-kl 0.02`, `sim2real=True`, `--pfsp-mode nash`, `--league-frac 1.0`, `--no-dual-selfplay`):
  - `exp_qre_self` (seed `901`, init: `exp_g4_self/latest.pt`)
  - `exp_qre_cross` (seed `902`, init: `v5_randlock_anchor/latest.pt`, verified clean `1103 -> 1102` `drop_ep_locked=True` load)
- **Evaluation:** `400` mirrored games per exploiter × mixture member (`2,400` games total, `eval_v5_scoreboard.py --skip-bots --h2h --games 400 --sim2real`) + `check_exploiter_hygiene` on `train_metrics.jsonl`. Mixture 95% CIs computed via seat-stratified 5,000-resample bootstrap across all 3 members' mirrored P0/P1 binomials.

### B1.1 Exploiter Mixture Summary & Hygiene

| Exploiter (Init Basin) | Weighted Mix WR `[95% Boot CI]` | Worst Member (WR%) | Best Defended (WR%) | `upd_to_90%` | `tail5_mean_wr` | Final `avgR` | Hygiene | `<= 68%` Gate | `<= 65%` Stretch |
| :--- | :---: | :--- | :--- | :---: | ---: | ---: | :---: | :---: | :---: |
| **`exp_qre_self`** (`exp_g4_self`) | **75.64%** `[73.11, 78.08]` | `v5_psro_g4_s2` (**78.38%**) | `v5_psro_g4_s1` (73.00%) | **None** *(peak 78.6%)* | 74.82% | 12.08 | **HEALTHY** | **FAIL** | **FAIL** |
| **`exp_qre_cross`** (`v5_randlock_anchor`) | **67.55%** `[64.89, 70.19]` | `v5_psro_g4_s2` (**79.50%**) | `exp_g4_self` (54.88%) | **None** *(peak 82.1%)* | 73.74% | 12.30 | **HEALTHY** | **PASS** | **FAIL** |
| **Overall Phase B1 (Worst-of-2)** | **75.64%** *(vs 93.75% single-policy)* | `v5_psro_g4_s2` | `exp_g4_self` | **None** | — | — | **HEALTHY** | **FAIL** | **FAIL** |

### B1.2 Per-Member Mirrored H2H Breakdown (`N=400` Games/Cell, Offside)

| Exploiter | Target Member (QRE Weight) | W-D-L | `(W+0.5D)/N` `[95% Wilson CI]` | P0 / P1 WR | Seat Skew | AvgR | R18+% |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: |
| `exp_qre_self` | `exp_g4_self` (`0.40`) | `305-0-95` | **76.25%** `[71.84, 80.16]` | 80.0% / 72.5% | +7.5 pp | 12.15 | 0.0% |
| `exp_qre_self` | `v5_psro_g4_s1` (`0.35`) | `292-0-108` | **73.00%** `[68.45, 77.12]` | 74.0% / 72.0% | +2.0 pp | 12.07 | 0.0% |
| `exp_qre_self` | `v5_psro_g4_s2` (`0.25`) | `313-1-86` | **78.38%** `[74.08, 82.13]` | 80.2% / 76.5% | +3.8 pp | 11.91 | 0.0% |
| `exp_qre_cross` | `exp_g4_self` (`0.40`) | `219-1-180` | **54.88%** `[49.98, 59.68]` | 52.0% / 57.8% | -5.8 pp | 12.39 | 0.0% |
| `exp_qre_cross` | `v5_psro_g4_s1` (`0.35`) | `294-0-106` | **73.50%** `[68.97, 77.59]` | 73.0% / 74.0% | -1.0 pp | 12.24 | 0.0% |
| `exp_qre_cross` | `v5_psro_g4_s2` (`0.25`) | `318-0-82` | **79.50%** `[75.27, 83.17]` | 80.5% / 78.5% | +2.0 pp | 12.18 | 0.0% |

### Phase B1 Diagnosis (**FAIL** on `<= 68%` worst-of-2 gate, **strong partial validation of QRE**)
1. **QRE Mixing Massively Cuts Exploitability (`-18.1 pp`):** Against a 100% pure single policy, `85.2M` exploiters routinely hit `90–94%`. Against the 3-policy QRE mix, **neither exploiter ever touched 90%** (`upd_to_90% = None` for both), and the cross-basin exploiter actually cleared the `<= 68%` threshold (**67.55%**).
2. **Why `exp_qre_self` Still Broke Through at `75.64%`:** Every single game across all 2,400 evaluations ended on R11–R12 (`AvgR = 11.91–12.39`, **`R18+% = 0.0%`**!). All three Gen 4 members occupy the **exact same narrow zero-Farm `6× 0-1 Ace` R12 liquidation basin**, so a single self-seeded R12 counter-rush simultaneously scored `73.0%–78.4%` against all three.
3. **Implication:** QRE meta-solving is necessary and clearly works, **but QRE over homogeneous rush-basin clones hits a floor around `~75%`**. Breaking `<= 65–68%` requires mixing **genuinely orthogonal strategic basins** (at least one real `2-0+` Farming macro policy + one Rush/Tempo policy + one Anti-Rush/Late-Game Defender).

---

## 3. Phase B2 — 300-Update 100%-Locked Farming Discovery Gate

### Protocol
- **Training (`300` updates, Offside, `mode=22`, `sim2real=True`, `RLockP=1.00` on EVERY update `0..299`):**
  `--rand-lock --rand-lock-anneal-start 300 --rand-lock-anneal-end 600 --rand-lock-total-updates 1000 --rand-lock-min-round 14 --rand-lock-max-round 26 --rand-lock-schedule cosine`, `--v4-league-dir checkpoints_r10_probes/v4_farm_pressure_pool --v4-league-frac 0.30` (`v4_macro_v1`), `--ent-coef 0.015 --ent-coef-end 0.015 --sub-ent-mult 0.25`, `--lr 2.0e-4 --lr-end 1.0e-4`. Zero `exp_g4_self` in pool.
  - **Arm 1 (`b2_warm_eps003`, seed `801`):** `--init-ckpt checkpoints_v5_nash_psro_r8/v5_psro_g2_s1/latest.pt`, `--type-explore-eps 0.03`.
  - **Arm 2 (`b2_fresh_eps002`, seed `802`):** Fresh random initialization, `--type-explore-eps 0.02`.
- **Verification:** Confirmed `RLockP=1.00` (`95%–100%` active locked steps) across every logged update `U1..U300` for both arms.
- **Locked Evaluation (`200` games/opponent, `RandLock U[14..26]`, `ep_locked=1.0`, `T=1.0`, `sim2real=True`, Offside):**
  - vs `Grandmaster` (built-in bot, `200` games, Wilson + 5,000-resample bootstrap 95% CI)
  - vs `v4_macro_v1` (mirror-balanced `100` seeds × 2 seats = `200` games, paired-by-seed 95% bootstrap CI)
- **Gate:** **PASS** if either arm hits `UpgFarmP1 >= 1.5/g` **AND** `Max 2-0+ >= 0.7/g` → promote to Phase C `RandLock`; **FAIL** if `< 0.3` `UpgFarmP1/g` (or fails both thresholds) → pivot directly to **R5–R7 Early-Farm Fork Annealing**.

### B2.1 Locked Evaluation Results (`200` Games/Cell, `RandLock U[14..26]`, `ep_locked=1.0`)

| Arm | Opponent | W-D-L | `(W+0.5D)/N` `[95% CI]` | AvgR | R20+% | Farm% | MaxFarms | `PlaceFarm/g` | **`UpgFarmP1/g`** | **`Max 2-0+/g`** | `P(PlaceFarm \| legal, R1–8)` |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`b2_warm_eps003`** | `Grandmaster` | `115-0-85` | **57.50%** `[50.50, 64.50]` *(boot)* | 18.75 | 67.5% | 40.5% | 0.405 | 0.540 | **0.235** | **0.030** | `0.537%` *(n=7,352)* |
| **`b2_warm_eps003`** | `v4_macro_v1` | `171-0-29` | **85.50%** `[80.50, 90.50]` *(paired)* | 18.14 | 22.0% | 44.0% | 0.445 | 0.610 | **0.245** | **0.025** | `0.531%` *(n=4,870)* |
| **`b2_fresh_eps002`** | `Grandmaster` | `0-0-200` | **0.00%** `[0.00, 1.88]` *(Wilson)* | 15.80 | 2.0% | 96.0% | 1.855 | 3.230 | **1.030** | **0.065** | `3.589%` *(n=3,752)* |
| **`b2_fresh_eps002`** | `v4_macro_v1` | `131-0-69` | **65.50%** `[58.00, 73.00]` *(paired)* | 17.66 | 1.0% | 7.5% | 0.075 | 0.080 | **0.040** | **0.005** | `0.674%` *(n=1,173)* |

*(Zero `3-0+` Republics and zero `4-0+` BRFs were built across all 800 evaluation games: `Max 3-0+ = 0.000`, `Max 4-0+ = 0.000` for every arm and opponent.)*

### B2.2 Policy Logit Bias (`actor_type.bias[4]`) & `PlaceFarm` Training Trajectory (`U10 -> U300`)

| Checkpoint | `actor_type.bias[4]` | Rank (of 52) | Pooled `P(PlaceFarm \| legal, R1–8)` | `PlaceFarm` Count (`U10 → U50 → U100 → U150 → U200 → U250 → U300`) | `RLockP=1.00` All Updates? |
| :--- | ---: | :---: | ---: | :--- | :---: |
| `v5_psro_g2_s1` *(warm init baseline)* | `-0.0776` | `50 / 52` | — | *(baseline)* | — |
| **`b2_warm_eps003`** *(U300)* | **`-0.0755`** | **`51 / 52`** | **`0.535%`** *(n=12,222)* | `162 → 106 → 90 → 79 → 118 → 214 → 158` | **YES** (`95–99%` locked) |
| **`b2_fresh_eps002`** *(U300)* | **`-0.0485`** | **`52 / 52`** *(dead last!)* | **`2.895%`** *(n=4,925)* | `72 → 272 → 277 → 283 → 265 → 400 → 348` | **YES** (`97–100%` locked) |

### Phase B2 Diagnosis (**FAIL** — Pivot Directly to Early-Farm Fork Annealing)
1. **Zero Authentic Plantation Economy Discovered (`Max 2-0+ <= 0.065/g` vs `>= 0.7/g` Gate):**
   - **`b2_warm_eps003`** is cleanly below the `< 0.3` hard-fail floor on both opponents (`UpgFarmP1 = 0.235/g` vs GM, `0.245/g` vs `v4_macro_v1`, `Max 2-0+ = 0.025–0.030/g`). Even after 300 updates at `RLockP=1.00`, `ent_coef=0.015`, and `type_explore_eps=0.03`, `actor_type.bias[4]` stayed buried at **`-0.0755` (rank 51/52)** and `P(PlaceFarm | legal, R1–8)` remained **`0.535%`**.
   - **`b2_fresh_eps002`** actually pushed `actor_type.bias[4]` to **rank 52/52 (dead last!)** at `-0.0485`. Against `v4_macro_v1`, it played almost zero farms (`Farm%=7.5%`, `UpgFarmP1=0.040/g`, `Max 2-0+=0.005/g`). Its `1.030` `UpgFarmP1/g` vs `Grandmaster` is a pure high-entropy collapse artifact (`0-0-200` / `0.00%` WR, `H_p1=4.53`, randomly clicking `0-0`/`1-0` farms while dying on R15.8, yielding only **`0.065` `2-0+` Plantations/g** — **11× below** the `0.7/g` gate!).
2. **Why Pure-RL Exploration Fails to Discover Multi-Step `0-0 -> 1-0 -> 2-0` Farming:**
   - **Delayed Credit Horizon + Negative Immediate Return:** Placing a `$1,050` Farm (`0-0`) and investing another `$400 + $1,200` (`1-0 -> 2-0`) produces a net cash deficit for ~2–3 full rounds (`~150–250` Semi-MDP decisions) before compounding beats eco/defense. Random `2–3%` action-type exploration occasionally drops an isolated `0-0` Farm, almost never chains `PlaceFarm -> UpgradeP1 -> UpgradeP1` on the same slot, and thus experiences **negative PPO advantage** on `PlaceFarm`, driving `actor_type.bias[4]` to rank 51–52/52!
   - **Secondary Root Cause Found in Telemetry (`v4_macro_v1`):** Under `v4-mask-2026.5` + `RandLock`, legacy `v4_macro_v1` placed `2.04–2.93` `0-0`/`1-0` Farms (`100%` of games) but **`0.000` `2-0+` Plantations/g**! So `v4_macro_v1` did NOT apply genuine `2-0 -> 3-0 -> 4-2` economic outscaling pressure — both V5 arms beat it (`85.5%` / `65.5%`) without ever building a Plantation. By contrast, patched **`DFAReferenceController`** (Phase A1) consistently builds **`1.93–2.00` `2-0+` Plantations/g** (`4.26–6.36` `UpgFarmP1/g`) and annihilates zero-Farm V5 policies (`82.25%` vs `exp_g4_self`).

---

## 4. Recommended Next Move (Phase C / Phase D Execution Plan)

All three probes converged on a single, unambiguous engineering prescription — **skip pure-RL `RandLock` farming attempts and execute the 3-pillar Phase C/D pivot immediately:**

1. **Phase C — R5–R7 Early-Farm Fork Annealing + `DFAReferenceController` Sparring (Break the Zero-Farm Barrier):**
   - **Build an R5–R7 Early-Farm Fork Archive** (`~2,000` snapshots) generated from patched `DFAReferenceController` vs `DFAReferenceController` / `Grandmaster` / `v5_psro_g4_s1` games across **diverse maps** (starting with Offside + medium/long maps: `yin_yang`, `battle_river`, `bloon_circles`, `hydro_dam`, `zen_garden`, `indoor_pools`), capturing live R5–R7 boards that already have `1–2` active `1-0`/`2-0` Farms on the map.
   - **Curriculum Annealing (`fork_prob: 0.60 -> 0.00`):** Start training with high R5–R7 fork probability so PPO immediately experiences the **positive payoff of upgrading existing `1-0 -> 2-0 -> 3-0 -> 4-2` Plantations/Republics/BRFs and defending R13+ with Farm cash**, then anneal `fork_prob` smoothly to `0.0` (with a `>= 400`-update 100% Round-1 tail) so the policy back-chains the R1–R4 `PlaceFarm` opening naturally — OR combine with a lightweight 50-update warm-start BC/KL anchor on `DFAReferenceController` R1–R8 openings (`PlaceFarm` + `UpgradeP1` + `0-3`/`2-3`/`4-2` Dart defense) before pure-RL annealing!
   - **Promote Patched `DFAReferenceController` into Active Sparring (`20–30%` of envs):** Replace weak legacy `v4_macro_v1` (`0.00` `2-0+` farms) with patched `DFAReferenceController` (`2.00` `2-0+` farms, `4-2` Juggernaut R13 defense, R20+ ZOMG/BFB closing) as the primary macro sparring opponent.
   - **Phase C Gate:** Require `> 55%` vs patched `DFAReferenceController` (400 mirrored games, unlocked R1→End) **WITH** authentic `UpgFarmP1 >= 2.5/g`, `Max 2-0+ Farms >= 1.5/g`, non-zero R16+ win rate (`> 40%` of games surviving past R13), AND `> 75%` pooled zero-shot/multi-map WR across the 10-map stress suite!
2. **Phase D — Multi-Basin QRE-PSRO + Multi-Map Training + Late-Game GZ/TB Polish:**
   - Once Phase C produces a true **Farming Macro Specialist** (orthogonal to the R12 Rush/Tempo basin), run **QRE-PSRO** over a genuinely **multi-basin population** (Macro Farmer + Rush/Tempo + Late-Game `RandLock` Defender + `DFAReferenceController` anchor) across the multi-map pool.
   - Because Phase B1 already proved QRE mixing slashes exploitability by `-18.1 pp` even among homogeneous rush clones (`93.75% -> 75.64%`), mixing truly orthogonal **Farm Macro + Rush + Late-Game Defense** basins is the clean path to clearing the **`<= 65–68%` fresh `85.2M` exploitability ceiling** while fixing R11–R13 unused Tower Boosts (`2.00` unused/loss) and R16–R28 Ground Zero micro (`0.07–0.11/g`).
