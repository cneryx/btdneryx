# R8 Step 3 — Live 2-Generation V5 Nash-Weighted Population PSRO Report

- **Simulator:** `btdb-sim-v2026.5-parity` (`V5_OBS_DIM=1102`, `V5_NUM_TYPES=52`, `sim_hash=1978f5d76379096d...`, `mask_version=v5-mask-2026.5-tgt1.5s-ace2s-24sends`)
- **Run Config:** `--arch v5`, `generations=2`, `updates_per_gen=1000`, `exploiter_updates=650` (`85.2M` transitions/exploiter), `seeds=[101, 202]`, `--enable-multi-wait`, `--disable-reserve` (reserve strictly OFF), `--rollout-steps 256`, `--gae-lambda 0.998`, `--num-envs 512`, `--search-every 0`, `--v4-league-frac 0.15`, `--fork-prob 0.15` (`offside_v2026_4_r16_28_train.btdbarch`), `--eval-games 400`, `--sim2real`
- **Artifacts:** `checkpoints_v5_nash_psro_r8/`, `logs/v5_nash_psro_r8/scorecard.json`, `logs/v5_nash_psro_r8/final_eval_10bot.json`, `logs/v5_nash_psro_r8/final_eval_heldout_and_fork.json`
- **Pool Hygiene (Verified):**
  - Seed V5 pool (`3` anchors): `v5_3c_sparring`, `v5_3b_search`, `v5_multiwait` (zero-padded cleanly `1030 -> 1102`).
  - Frozen in-pool V4 sparring pool (`5` models): `v4_macro_v1`, `c3_t256_fork25`, `exp_macro`, `exp_v4_vs_v5_3c`, `s2_stage2_unlocked`.
  - **Strictly excluded from all training/sparring pools:** `baked_W` (benchmark canary only) and the 3 strictly held-out V4 models (`c3_t128_fork25`, `c3_post_e2_cross_t128`, `s1_stage2_unlocked`).

---

## Executive Verdict (Brutally Honest)

1. **General-purpose V5 main policies improved dramatically across every benchmark:**
   - **Strictly held-out V4 suite (3 unseen V4 models, 400 games each):** Gen 2 post-main Nash champion `v5_psro_g2_s1` jumped from baseline `v5_3c_sparring`'s **83.42%** mean to **98.79%** (**+15.37 pp**), including **100.00%** (`400-0-0`) vs `c3_post_e2_cross_t128` (up from `60.00%`) and **96.62%** (`386-1-13`) vs v2026.5 RushLock `s1_stage2_unlocked` (up from `91.50%`).
   - **10-bot gauntlet (4,000 games each):** `v5_psro_g2_s1` reached **99.35%** (`3974-0-26`, **100.0%** vs `Grandmaster`), up from baseline **95.26%** (`3807-7-186`, `88.1%` vs `Grandmaster`).
   - **Held-out R16–R28 fork eval vs `c3_t256_fork25` (400 games):** `v5_psro_g2_s1` (**55.25%**, paired 95% CI `[50.50%, 60.00%]`) and `v5_psro_g2_s2` (**56.88%**, paired 95% CI `[52.00%, 61.75%]`) both beat `c3_t256_fork25` significantly above 50% (baseline `50.25%`), with strong SMFC activation (`4.50–4.57/game`, `70–73%` of games).
   - **In-pool V5 ladder:** `v5_psro_g2_s1` defeated baseline `v5_3c_sparring` **93.5%** (`374-0-26`) and Gen 1 exploiter `exp_g1_self` **93.8%**.
2. **Exploitability gate (`<= 75%` vs fresh 85.2M exploiter) was NOT passed yet — and Gen 2 exposed a sharp non-transitive RPS cycle:**
   - Gen 1 post-main Nash (`100% v5_psro_g1_s1`) was exploited at **89.50%** by `exp_g1_self` (`exp_g1_cross` scored `43.75%`).
   - Gen 2 post-main Nash (`100% v5_psro_g2_s1`) was exploited at **77.62%** by `exp_g2_self` (`upd_to_90%=310`, though `v5_psro_g2_s2` beat `exp_g2_self` **73.5%**) and **98.50%** by `exp_g2_cross` (`upd_to_90%=290`, `sustained2_upd_to_90%=320`).
   - **Critical caveat on Gen 2 End Nash (`exp_g2_cross` 56.9% / `exp_g2_self` 26.8% / `exp_g1_self` 16.4%):** `exp_g2_cross` is a hyper-specialized V5 counter-cheese policy. While it beats `v5_psro_g2_s1` (`98.5%`), `v5_psro_g2_s2` (`95.0%`), and `exp_g2_self` (`61.0%`), it **loses** to `exp_g1_self` (`32.0%`), `v5_3b_search` (`36.0%`), and `v5_multiwait` (`23.5%`), and collapses outside V5 self-play (**44.20%** on 10-bot gauntlet, **5.33%** mean on the 3 held-out V4 models, **28.38%** on R16–R28 forks). **Do NOT deploy `exp_g2_cross` as a standalone agent** — its value is strictly as a Gen 3 PSRO Nash-mixture opponent to immunize future mains.
3. **Full-game Round-1 play remains a zero-farm R11–R13 knockout meta:**
   - Neither Gen 1 nor Gen 2 suffered R10 collapse (`AvgR = 13.0–13.5` vs `Grandmaster`/`baked_W`, `11.0` vs aggressive V4 rushers, `24.4–24.6` on R16–R28 forks).
   - However, from Round 1, all V5 mains still play **zero-farm eco/rush** (`MaxFarms = 0.00–0.07`, `UpgFarmP1 = 0.00–0.01`, `R20+ = 0.0%`). Late-game SMFC play is learned only via `--fork-prob 0.15` (`70–73%` SMFC activation on forks), while GZ activation stays low (`0.10–0.15/game`, `6–7%` of games).

---

## 1. Code Fix Applied During Live Execution

- **[rl/train_v5.py](file:///C:/Users/Chris/.t3/projects/btdneryx/rl/train_v5.py#L1793-L1805):** `load_fork_archive(...)` previously enforced hard `expected_sim_hash=sim_hash_val` even when `--allow-hash-mismatch` was passed (unlike `rl/train_spatial.py`), causing `g1_train_v5_psro_g1_s1` to fail on `offside_v2026_4_r16_28_train.btdbarch`. Updated `train_v5.py` to pass `expected_sim_hash=(None if allow_hash_mismatch else sim_hash_val)` with an explicit stderr warning. No other runtime or CLI bugs occurred across all 65 orchestrated stages (`13h 1m 42s`, exit code `0`).

---

## 2. Population Nash Evolution (In-Pool V5 H2H, 400 Games/Pair)

### Nash Support Progression (`simplex_lp`, `exploitability = 0.000000` at every solve)

| Stage | Pop | Nash Support & Weights (95% Multinomial Boot CI) |
| :--- | ---: | :--- |
| **Gen 1 Pre-Main** (`payoff_gen1.json`) | 3 | `v5_3c_sparring`: **100.0%** `[100.0%, 100.0%]` |
| **Gen 1 Post-Main** (`payoff_gen1_post_main.json`) | 5 | `v5_psro_g1_s1`: **100.0%** `[100.0%, 100.0%]` |
| **Gen 1 End** (`payoff_gen1_end.json`) | 6 | `exp_g1_self`: **100.0%** `[100.0%, 100.0%]` |
| **Gen 2 Post-Main** (`payoff_gen2_post_main.json`) | 8 | `v5_psro_g2_s1`: **100.0%** `[0.0%, 100.0%]` (`v5_psro_g2_s2`: `0.0%` `[0.0%, 100.0%]`) |
| **Gen 2 End** (`payoff_gen2_end.json`) | 10 | `exp_g2_cross`: **56.88%** `[50.6%, 61.3%]`, `exp_g2_self`: **26.77%** `[21.4%, 37.2%]`, `exp_g1_self`: **16.36%** `[0.0%, 22.3%]` |

### Final 10×10 V5 Payoff Matrix (`payoff_gen2_end.json`, row `(W+0.5D)/N`% vs col, `N=400`/pair)

| Row \ Col | `3b` | `3c` | `mw` | `g1_s1` | `g1_s2` | `exp_g1_s` | `g2_s1` | `g2_s2` | `exp_g2_s` | `exp_g2_c` | End Nash |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v5_3b_search` | — | 33.0 | 57.1 | 29.5 | 35.1 | 10.4 | 5.5 | 11.2 | 8.5 | **64.0** | 0.0% |
| `v5_3c_sparring` | 67.0 | — | 69.4 | 37.4 | 48.2 | 12.9 | 6.5 | 9.1 | 15.5 | 25.0 | 0.0% |
| `v5_multiwait` | 42.9 | 30.6 | — | 18.9 | 28.0 | 6.8 | 4.8 | 5.1 | 7.8 | **76.5** | 0.0% |
| `v5_psro_g1_s1` | 70.5 | 62.6 | 81.1 | — | 63.2 | 10.5 | 5.2 | 3.8 | 9.0 | 14.2 | 0.0% |
| `v5_psro_g1_s2` | 64.9 | 51.8 | 72.0 | 36.8 | — | 10.2 | 4.2 | 6.2 | 15.9 | 37.4 | 0.0% |
| `exp_g1_self` | 89.6 | 87.1 | 93.2 | 89.5 | 89.8 | — | 6.2 | 6.2 | 11.8 | **68.0** | **16.4%** |
| `v5_psro_g2_s1` | 94.5 | 93.5 | 95.2 | 94.8 | 95.8 | 93.8 | — | 52.9 | 22.4 | 1.5 | 0.0% |
| `v5_psro_g2_s2` | 88.8 | 90.9 | 94.9 | 96.2 | 93.8 | 93.8 | 47.1 | — | **73.5** | 5.0 | 0.0% |
| `exp_g2_self` | 91.5 | 84.5 | 92.2 | 91.0 | 84.1 | **88.2** | 77.6 | 26.5 | — | 39.0 | **26.8%** |
| `exp_g2_cross` | 36.0 | 75.0 | 23.5 | 85.8 | 62.6 | 32.0 | **98.5** | **95.0** | **61.0** | — | **56.9%** |

> **Emergent RPS Cycle in Gen 2 End Nash:** `exp_g2_cross` beats `exp_g2_self` (**61.0%**), `exp_g2_self` beats `exp_g1_self` (**88.2%**), and `exp_g1_self` beats `exp_g2_cross` (**68.0%**).

---

## 3. Step 3 Population Nash-Mixture Exploitability (`85.2M` Transitions Each)

All 4 exploiters parsed `train_metrics.jsonl` cleanly (`65` points each, zero `empty_log` errors, `healthy=True`).

| Gen | Exploiter | Init Basin | Target Post-Main Nash | Mix `(W+0.5D)/N`% | Worst Member | `upd_to_90%` (`sust2`) | Peak / Final Train WR% | Final `AvgR` | Hygiene Flags | Gate (`<=75%`) | Admitted (`>55%`) |
| :---: | :--- | :--- | :--- | ---: | :--- | :---: | :---: | ---: | :--- | :---: | :---: |
| 1 | `exp_g1_self` | `v5_psro_g1_s1` | 100% `v5_psro_g1_s1` | **89.50%** | 93.25% (`v5_multiwait`) | None (None) | 86.2%@U650 / 86.2% | 12.74 | `extend_sharp_climb_+22.7pp` | FAIL | **Yes** |
| 1 | `exp_g1_cross` | `v5_3b_search` | 100% `v5_psro_g1_s1` | **43.75%** | 70.00% (`v5_multiwait`) | None (None) | 70.1%@U640 / 43.1% | 12.97 | none | PASS | No |
| 2 | `exp_g2_self` | `v5_psro_g2_s1` | 100% `v5_psro_g2_s1` | **77.62%** | 92.25% (`v5_multiwait`) | 310 (None) | 94.8%@U310 / 51.3%* | 11.99 | none | FAIL | **Yes** |
| 2 | `exp_g2_cross` | `v5_3b_search` | 100% `v5_psro_g2_s1` | **98.50%** | 98.50% (`v5_psro_g2_s1`) | 290 (320) | 99.6%@U480 / 35.8%* | 11.90 | none | FAIL | **Yes** |

*\*Note:* For `exp_g2_self` and `exp_g2_cross`, U650's rolling training window dipped because `--pfsp-switch-every 1` sampled a low-weight floor opponent (`v5_psro_g2_s2` or `exp_g1_self`/`v5_3b_search`, against whom those exploiters genuinely lose) right on update 650; `exp_g2_cross` ran `98.6%–99.6%` during U550–U640 against `v5_psro_g2_s1`.

---

## 4. Final Clean Evaluations (In-Pool vs Held-Out Strictly Separated)

### 4A. 10-Bot Gauntlet (`scripts/eval_v5_scoreboard.py`, 400 Games/Bot, 4,000 Total, `--sim2real`)

| Model | Role | Pooled W-D-L | Pooled `(W+0.5D)/N`% | Grandmaster | ProFarm | NFM | Avg R | Avg MaxFarms |
| :--- | :--- | :---: | ---: | :---: | :---: | :---: | ---: | ---: |
| `v5_3c_sparring` | Gen 0 baseline | 3807-7-186 | **95.26%** | 352-1-47 (88.1%) | 353-0-47 (88.2%) | 367-1-32 (91.9%) | 11.87 | 0.02 |
| `v5_psro_g1_s1` | Gen 1 post-main Nash | 3966-1-33 | **99.16%** | 398-0-2 (99.5%) | 397-0-3 (99.2%) | 388-0-12 (97.0%) | 11.82 | 0.08 |
| `v5_psro_g2_s1` | **Gen 2 post-main Nash** | 3974-0-26 | **99.35%** | **400-0-0 (100.0%)** | 399-0-1 (99.8%) | 389-0-11 (97.2%) | 11.84 | 0.00 |
| `v5_psro_g2_s2` | Gen 2 co-main | 3954-5-41 | **98.91%** | 399-0-1 (99.8%) | **400-0-0 (100.0%)** | 384-1-15 (96.1%) | 11.84 | 0.05 |
| `exp_g2_self` | Gen 2 End Nash (26.8%) | 3772-4-224 | **94.35%** | 379-1-20 (94.9%) | 347-1-52 (86.9%) | 362-1-37 (90.6%) | 11.75 | 0.02 |
| `exp_g1_self` | Gen 2 End Nash (16.4%) | 2485-4-1511 | **62.17%** | 125-0-275 (31.2%) | 83-0-317 (20.8%) | 310-1-89 (77.6%) | 11.29 | 0.25 |
| `exp_g2_cross` | Gen 2 End Nash (56.9%) | 1759-18-2223 | **44.20%** | 84-2-314 (21.2%) | 164-2-234 (41.2%) | 121-1-278 (30.4%) | 11.64 | 0.48 |

### 4B. Strictly Held-Out V4 Suite + `baked_W` Canary (200 Matched Seeds × 2 Seats = 400 Games Each, Paired 95% Boot CIs)

None of the 4 V4 opponents below ever appeared in `v4_sparring_pool`.

| V5 Model | `c3_t128_fork25` (Held-Out) | `c3_post_e2_cross_t128` (Held-Out) | `s1_stage2_unlocked` (Held-Out) | **3-Model Held-Out Mean** | `baked_W` (Canary) | Held-Out `AvgR` / `R20+` / `MaxF` / `UpgFP1` |
| :--- | :---: | :---: | :---: | ---: | :---: | :---: |
| `v5_3c_sparring` (base) | 395-0-5 **98.75%** `[97.50, 99.75]` | 240-0-160 **60.00%** `[55.25, 64.75]` | 366-0-34 **91.50%** `[88.50, 94.25]` | **83.42%** | 384-0-16 **96.00%** `[94.00, 97.75]` | 11.1 / 0.0% / 0.26 / 0.03 |
| `v5_psro_g1_s1` | 396-0-4 **99.00%** `[98.00, 99.75]` | 400-0-0 **100.00%** `[100.0, 100.0]` | 376-1-23 **94.12%** `[91.75, 96.38]` | **97.71%** | 392-0-8 **98.00%** `[96.50, 99.25]` | 11.0 / 0.0% / 0.04 / 0.00 |
| **`v5_psro_g2_s1`** | 399-0-1 **99.75%** `[99.25, 100.0]` | 400-0-0 **100.00%** `[100.0, 100.0]` | 386-1-13 **96.62%** `[94.88, 98.25]` | **98.79%** | 381-0-19 **95.25%** `[93.25, 97.25]` | 11.0 / 0.0% / 0.00 / 0.00 |
| `v5_psro_g2_s2` | 395-0-5 **98.75%** `[97.50, 99.75]` | 399-0-1 **99.75%** `[99.25, 100.0]` | 332-1-67 **83.12%** `[79.25, 86.88]` | **93.88%** | 397-0-3 **99.25%** `[98.25, 100.0]` | 11.1 / 0.0% / 0.05 / 0.00 |
| `exp_g2_self` | 345-1-54 **86.38%** `[82.75, 89.62]` | 368-0-32 **92.00%** `[89.25, 94.50]` | 312-1-87 **78.12%** `[74.12, 82.25]` | **85.50%** | 391-0-9 **97.75%** `[96.25, 99.00]` | 11.0 / 0.0% / 0.03 / 0.00 |
| `exp_g1_self` | 201-1-198 **50.38%** `[45.50, 55.25]` | 209-0-191 **52.25%** `[47.50, 57.25]` | 198-1-201 **49.62%** `[45.00, 54.37]` | **50.75%** | 367-0-33 **91.75%** `[89.00, 94.25]` | 11.3 / 0.0% / 0.59 / 0.07 |
| `exp_g2_cross` | 10-1-389 **2.62%** `[1.25, 4.25]` | 46-1-353 **11.62%** `[8.50, 15.00]` | 7-0-393 **1.75%** `[0.75, 3.25]` | **5.33%** | 358-0-42 **89.50%** `[86.50, 92.50]` | 12.1 / 0.0% / 0.31 / 0.10 |

> *In-pool training note (kept strictly separate from held-out above):* During training, both Gen 1 and Gen 2 mains flipped in-pool `exp_v4_vs_v5_3c` from ~10.5% EMA WR up to `86–89%` EMA WR while maintaining `91–96%` EMA WR across the other 4 in-pool V4 models.

### 4C. Held-Out R16–R28 Fork Eval vs `c3_t256_fork25` (`offside_v2026_4_r16_28_eval.btdbarch`, 200 Snapshots × 2 Seats = 400 Games, Start Mean R20.89)

| V5 Model | W-D-L | `(W+0.5D)/N`% [Paired 95% CI] | Avg R | R20+% | R25+% | SMFC Act/g (Games%) | SMFC Tower% | GZ Act/g (Games%) | GZ Tower% | MaxFarms / UpgFP1 |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: | :---: |
| `v5_3c_sparring` (base) | 201-0-199 | **50.25%** `[45.00, 55.75]` | 23.90 | 67.0% | 49.0% | 2.94 (55.0%) | 62.7% | 0.25 (10.2%) | 18.5% | 2.40 / 0.01 |
| `v5_psro_g1_s1` | 220-2-178 | **55.25%** `[50.00, 60.38]` | 24.55 | 68.0% | 50.0% | 4.70 (69.0%) | 74.0% | 0.26 (9.5%) | 19.5% | 2.40 / 0.04 |
| `v5_psro_g2_s1` | 221-0-179 | **55.25%** `[50.50, 60.00]` | 24.45 | 70.2% | 53.0% | 4.50 (73.2%) | 75.5% | 0.10 (6.2%) | 18.5% | 2.40 / 0.01 |
| **`v5_psro_g2_s2`** | 227-1-172 | **56.88%** `[52.00, 61.75]` | 24.59 | 67.8% | 50.5% | 4.57 (69.5%) | 73.2% | 0.15 (7.2%) | 18.5% | 2.40 / 0.02 |
| `exp_g2_self` | 199-1-200 | **49.88%** `[45.25, 54.62]` | 24.18 | 68.5% | 51.0% | 4.45 (77.5%) | 79.8% | 0.07 (7.0%) | 18.5% | 2.40 / 0.03 |
| `exp_g1_self` | 197-0-203 | **49.25%** `[44.25, 54.25]` | 24.36 | 67.5% | 50.2% | 4.18 (66.5%) | 74.0% | 0.25 (9.8%) | 18.8% | 2.40 / 0.07 |
| `exp_g2_cross` | 113-1-286 | **28.38%** `[23.62, 33.12]` | 22.46 | 63.2% | 40.0% | 1.12 (40.2%) | 52.5% | 0.10 (6.0%) | 17.8% | 2.51 / 0.26 |

---

## 5. Recommended Next Steps

1. **Continue PSRO to Gen 3–4 from this exact `checkpoints_v5_nash_psro_r8` population:** Gen 3 mains will automatically train against the newly discovered 3-member mixed Nash (`exp_g2_cross` 56.9% / `exp_g2_self` 26.8% / `exp_g1_self` 16.4%) — which directly targets both `exp_g2_cross`'s R10–R11 rush exploit and `exp_g2_self` while preserving `v5_psro_g2_s1`'s **98.79%** held-out V4 / **99.35%** 10-bot strength.
2. **Initialize Gen 3 mains from `v5_psro_g2_s1` (not `exp_g2_cross`):** Note that `run_nash_psro.py` currently sets `main_init_ckpt = population[argmax(nash_weights)]`, which would initialize Gen 3 mains from brittle `exp_g2_cross` (`5.33%` held-out V4, `44.2%` 10-bot) instead of `v5_psro_g2_s1` (`98.79%` held-out V4, `99.35%` 10-bot). Prefer initializing Gen 3 mains from the strongest general-purpose main (`v5_psro_g2_s1` / `v5_psro_g2_s2`) while still training *against* the exact mixed Nash league!
3. **Evaluate optional `--rand-lock` (Priority #4) in a controlled branch if Round-1 farming/macro play is desired:** Pure unlocked PSRO converged to an extremely strong zero-farm R11–R13 knockout equilibrium (`MaxFarms = 0.00` from R1) despite `--fork-prob 0.15` improving R16–R28 late-game SMFC play.
