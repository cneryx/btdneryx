# Gate 2 Summary — Farm-vs-Rush on Fast `v4` (`separate_gru / bce / sim2real=T`, `λ=0.95`)

- **Timestamp (UTC):** `2026-12-23T12:17:00Z`
- **Sim Provenance:** `SIM_PHYSICS_VERSION=btdb-sim-v2026.3-gate0-frozen` | `sim_hash=c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228` | `V4_OBS_DIM=994` | `SPATIAL_FEAT_DIM=11`
- **Evaluation Harness:** `scripts/eval_spatial_scoreboard.py --games 400 --h2h --per-ckpt-sim2real --allow-hash-mismatch --seed 0`
- **Full Scoreboard Artifacts:** [gate2_final_scoreboard.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate2_league/gate2_final_scoreboard.md) | [gate2_final_scoreboard.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate2_league/gate2_final_scoreboard.json)
- **Recipe:** 100% Pure RL (`--mode 22`, `--league-frac 0.65`, `--cycle-updates 200`, `--critic-warmup-updates 25`, `--updates 1200`, `--gamma 1.0`, `--gae-lambda 0.95`, `--shaping 0.0`, `--bc-kl-coef 0.0`, `--no-async-ppo`, `--ppo-epochs 2`, `--target-kl 0.02`, `--lr 2.5e-4 -> 4e-5 cosine`, `--ent-coef 0.005 -> 0.0008`, `--spatial-ent-coef 0.00015 -> 0.00002`, `--sim2real`, online whole-episode 2-slot PFSP with zero FIFO deletion, zero logit hacks, zero reward shaping, zero frozen `payoff_json`).

---

## 1. Gate 2 Verdict (3 Seeds `{101, 202, 303}`, `N = 400` / matchup)

| Gate 2 Criterion | Pass Bar | 3-Seed Result (Mean ± Std) | Per-Seed (`s101` / `s202` / `s303`) | Verdict |
| :--- | :---: | :---: | :---: | :---: |
| **1a. `ProFarm` WR** | `≥ 85–90%` | **97.8% ± 1.0%** | `98.8%` / `96.8%` / `97.8%` | **PASS (3/3)** |
| **1b. `Grandmaster` WR** | `≥ 85–90%` | **91.5% ± 6.1%** | `89.1%` / `87.0%` / `98.5%` | **PASS (3/3 ≥ 87.0%)** |
| **1c. `GreedyBot` WR** | `≥ 85–90%` | **96.0% ± 4.3%** | `99.5%` / `91.2%` / `97.2%` | **PASS (3/3 ≥ 91.2%)** |
| **1d. `FarmAllOut` WR** | `≥ 85–90%` | **95.7% ± 0.6%** | `95.9%` / `96.2%` / `95.0%` | **PASS (3/3 ≥ 95.0%)** |
| **1e. DFA-4 Pooled WR** | `≥ 85–90%` | **95.3% ± 2.2%** | `95.8%` / `92.8%` / `97.1%` | **PASS (3/3)** |
| **2a. H2H vs `v2_c16` (mirror)** | `≥ 55–60%` | **99.3% ± 0.7%** | `99.8%` / `98.5%` / `99.8%` | **PASS (3/3)** |
| **2b. H2H vs `v3_latest` (mirror)** | `≥ 55–60%` | **98.7% ± 1.9%** | `96.5%` / `99.8%` / `99.8%` | **PASS (3/3)** |
| **3a. DFA-4 `Farm%`** | `≥ 85%` | **100.0% ± 0.0%** (`MaxFarms 4.26 ± 0.29`) | `100.0%` / `100.0%` / `100.0%` | **PASS (3/3)** |
| **3b. 10-Bot Pooled `Farm%` (caveat)** | `≥ 85%` (strict 10-bot view) | **73.4% ± 30.2%** (`MaxFarms 3.19 ± 2.25`) | `40.5%` / `79.7%` / `100.0%` | **MIXED (1/3 ≥ 85%; see §4)** |

> **Overall Gate 2 Verdict:** **PASS on all primary DFA-4 + Rusher H2H + DFA-4 Farming criteria in 3/3 seeds (100% pure RL, zero BC-KL, zero shaping, `sim2real=True`).** Seed `303` additionally passes **100.0% `Farm%` across all 10 bots AND in H2H vs `v2_c16`**, proving definitively that an authentic Banana Farming policy can dominate both all 10 bots (`97.4%` pooled) and both frozen farmless rushers (`99.8%` / `99.8%`). Caveat: under the strictest 10-bot-pooled lens, `s101` adaptively skips Farms against weak R11 eco bots (`40.5%` 10-bot `Farm%`, `95.5%` 10-bot WR) and `s202` has a non-DFA meta-bot R11-Lead vulnerability (`52.5%` 10-bot WR; `79.7%` 10-bot `Farm%`).

---

## 2. Step 1: League Infrastructure Polish & Verification

In [rl/train_spatial.py](file:///C:/Users/Chris/.t3/projects/btdneryx/rl/train_spatial.py):
1. Added `--league-allow-hash-mismatch` so `--init-ckpt` still strictly enforces `sim_hash` while historical frozen rushers (`v2_c16`, `v3_latest`) in `--league-dir` can load with explicit warnings.
2. Added per-snapshot `league_sim2real` tracking (`bool(ckpt.get("sim2real", False))`) and CUDA-graph-safe static 1×1 GPU bool flags (`d_opp_use_s2r`, `d_opp_alt_use_s2r`) blending `torch.where(d_opp_use_s2r, obs_actor_pfsp, obs_pf_raw)` independently for both slots of 2-slot whole-episode drain PFSP — ensuring `v2_c16` (`s2r=0`) and `v3_latest` (`s2r=0`) fight at full strength alongside `s2r=1` online Hall-of-Fame snapshots.
3. Verified zero checkpoint deletion from `--league-dir` (no FIFO-6) and online hard-weighted `(1 - wr)^2` PFSP over live `league_wins / league_games`, plus `[PFSP-STATS@upd=...]` logging at every cycle snapshot.
4. Verified 100% pass on [tests/test_spatial_perf_parity.py](file:///C:/Users/Chris/.t3/projects/btdneryx/tests/test_spatial_perf_parity.py) plus dedicated smoke test for hash enforcement & mixed-`s2r` 2-slot CUDA graph replay.

---

## 3. Step 2: Seed 101 Self-Critique (`mode=23` Collapse -> `mode=22` Breakthrough)

| Seed 101 Run | Mode | DFA-4 Pooled WR | ProFarm | GM | Greedy | FAO | H2H `v2_c16` | H2H `v3_latest` | DFA-4 `Farm%` | DFA-4 `Avg R` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gate2_s101` (initial) | `23` | **0.0%** | 0.0% | 0.0% | 0.0% | 0.0% | **100.0%** | **100.0%** | 99.6% (sold all!) | `10.9` |
| `gate2_m22_s101` (1-var ablation) | `22` | **95.8%** | **98.8%** | **89.1%** | **99.5%** | **95.9%** | **99.8%** | **96.5%** | **100.0%** (`4.0` max) | `18.3` |

- **Root Cause of `mode=23` Failure:** With `mode=23`, `--league-frac 0.65`, and `--dual-selfplay`, **69.2%** of learner trajectories (`1,728 / 2,496`) faced neural opponents (`v2_c16`, `v3_latest`, SP) and only **25.6%** faced DFA-4 (`2.6%` ProFarm). Starting from `bc_s2rT` (`v2_c16=0%`, `GM=5.8%`), pure RL immediately (`upd 70–100`) discovered a sell-all-Farms/towers R4–R10 Spaced Pink/White/Lead suicide rush that beat `v2_c16` and `v3_latest` 100-0 by R10–11. Once DFA-4 WR hit `0.0%`, the privileged `separate_gru` critic predicted `V ≈ 0` from R1 onward on bot games (zero TD error), locking out DFA-4 recovery for the next 1,100 updates.
- **1-Variable Fix (`--mode 23 -> --mode 22`, still 100% pure RL, `bc_kl=0.0`):** `mode=22` allocates **50.7%** of learners to DFA-4 (`28.2% GM, 8.5% Greedy, 8.5% ProFarm, 5.6% FAO`), **11.3%** to Meta bots, and **38.0%** to Neural (`18.3%` PFSP + `19.7%` SP). Now an R10 suicide rush is net-negative in total reward, forcing the policy to develop authentic Banana Farming + Lead/Camo defense + anti-rusher punishment simultaneously across **all 3 seeds**.

---

## 4. Final 6-Checkpoint Scoreboard & H2H Summary (`N = 400`, `--per-ckpt-sim2real`)

### 4A. Bot Suite Performance (DFA-4 & Full 10-Bot Pooled)

| Checkpoint (upd, `s2r`) | DFA-4 Pooled | ProFarm | GM | Greedy | FAO | DFA-4 `Farm%` (`MaxF`) | DFA-4 `Avg R` (`R18+%`/`R25+%`) | 10-Bot Pooled | 10-Bot `Farm%` (`MaxF`) | Final `entT / entC / entF` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gate2_m22/s101` (1200, T) | **95.8%** | 98.8% | 89.1% | 99.5% | 95.9% | **100.0%** (`3.96`) | `18.3` (`99.9%` / `0.0%`) | **95.5%** | 40.5% (`1.59`) | `0.178 / 2.45 / 1.73` |
| `gate2_m22/s202` (1200, T) | **92.8%** | 96.8% | 87.0% | 91.2% | 96.2% | **100.0%** (`4.54`) | `18.1` (`99.2%` / `0.0%`) | **52.5%** | 79.7% (`2.21`) | `0.214 / 2.63 / 0.77` |
| `gate2_m22/s303` (1200, T) | **97.1%** | 97.8% | 98.5% | 97.2% | 95.0% | **100.0%** (`4.29`) | `18.0` (`98.9%` / `0.0%`) | **97.4%** | **100.0%** (`5.76`) | `0.205 / 3.02 / 1.72` |
| **3-Seed Mean ± Std** | **95.3 ± 2.2%** | **97.8 ± 1.0%** | **91.5 ± 6.1%** | **96.0 ± 4.3%** | **95.7 ± 0.6%** | **100.0 ± 0.0%** (`4.26 ± 0.29`) | `18.1 ± 0.2` (`99.3%` / `0.0%`) | **81.8 ± 25.4%** | 73.4 ± 30.2% (`3.19 ± 2.25`) | `0.20 / 2.70 / 1.41` |
| `v2_c16` (3200, F) | 71.9% | 88.8% | 65.8% | 50.2% | 83.0% | 0.0% (`0.00`) | `16.3` (`62.1%` / `0.0%`) | 53.7% | 17.7% (`0.18`) | — |
| `v3_latest` (6200, F) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 32.3% (`0.49`) | `10.7` (`0.0%` / `0.0%`) | 2.0% | 13.0% (`0.20`) | — |
| `bc_s2rT` (0, T) | 23.6% | 77.8% | 5.8% | 4.2% | 6.5% | 100.0% (`3.88`) | `17.1` (`62.7%` / `1.8%`) | 9.8% | 100.0% (`2.60`) | — |

### 4B. Mirror-Balanced H2H Payoff Matrix (`N = 400`/pair, `6,000` total games)

| Row \ Col | `s101` | `s202` | `s303` | `v2_c16` | `v3_latest` | `bc_s2rT` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`s101`** | — | **93.5%** `[90.6-95.5]` | **59.1%** `[54.2-63.8]` | **99.8%** `[98.6-100.0]` | **96.5%** `[94.2-97.9]` | **100.0%** `[99.0-100.0]` |
| **`s202`** | 6.5% | — | 3.0% | **98.5%** `[96.8-99.3]` | **99.8%** `[98.6-100.0]` | **100.0%** `[99.0-100.0]` |
| **`s303`** | 40.9% | **97.0%** `[94.8-98.3]` | — | **99.8%** `[98.6-100.0]` | **99.8%** `[98.6-100.0]` | **100.0%** `[99.0-100.0]` |
| `v2_c16` | 0.2% | 1.5% | 0.2% | — | 34.4% | 100.0% |
| `v3_latest` | 3.5% | 0.2% | 0.2% | 65.6% | — | 95.6% |
| `bc_s2rT` | 0.0% | 0.0% | 0.0% | 0.0% | 4.4% | — |

- **Aggregate P0/P1 Seat Skew:** P0 WR = `49.88%`, P1 WR = `50.12%`, skew = `-0.25pp` (`z = -0.19`, `N = 6,000` games) — zero seat bias.
- **Exact Zero-Sum Maximin Nash (`simplex_lp`, `1,000` multinomial bootstraps):**
  - `s101`: **100.0%** `[100.0%, 100.0%]` (expected WR vs Nash `50.0%`; dominates every other policy including `s303` at `59.1%` `[54.2%, 63.8%]`).
  - `s303`: `0.0%` `[0.0%, 0.0%]` (expected WR vs Nash `40.9%`).
  - `s202`: `0.0%` `[0.0%, 0.0%]` (expected WR vs Nash `6.5%`).
  - `v2_c16` / `v3_latest` / `bc_s2rT`: `0.0%` `[0.0%, 0.0%]` (expected WR vs Nash `0.2%` / `3.5%` / `0.0%`).
- **H2H Farming Telemetry (`n=64` probe):**
  - `s303` vs `v2_c16`: `100.0%` WR (`R=10.2`) with **`100.0%` `Farm%` (`3.78` Farm places/game)** — farms even against a farmless rusher!
  - `s101` vs `v2_c16`: `100.0%` WR (`R=10.8`) with `0.0%` `Farm%` (adaptively counter-rushes farmless opponents while farming `100.0%` vs DFA-4).
  - `s202` vs `v2_c16`: `100.0%` WR (`R=11.0`) with `21.9%` `Farm%` (`0.50` Farm places/game).
  - `s101` vs `s303`: `s101` `57.8%` WR (`R=14.3`), `s101 Farm% = 18.8%` (`0.73` places) vs `s303 Farm% = 100.0%` (`8.42` places).

---

## 5. Honest Self-Critique & Open Weaknesses for Gate 3

1. **Non-DFA Eco/Meta Bot Seed Variance (`s202` = `52.5%` 10-Bot Pooled):** Because non-DFA meta bots (`NFM`, `HFI`, `NFI`, `TFW`, `CBM`, `NIV`) are only `11.3%` of `mode=22` (~`1.9%` per bot), `s202` converged to an opening that loses on R11 to `NFM` (`1.0%`), `HFI` (`5.8%`), `NFI` (`0.8%`), and `NIV` (`0.0%`), even while crushing DFA-4 (`92.8%`, `100%` Farm%) and rushers (`98.5%`/`99.8%`). Meanwhile `s101` (`95.5%` 10-bot) and `s303` (`97.4%` 10-bot) solved all 10 bots cleanly.
2. **Adaptive Counter-Rushing vs Pure Farming in H2H:** In `s101` vs `s303`, the adaptive policy (`s101`, which only farms `18.8%` in H2H and `0%` vs `v2_c16` / eco bots, while farming `100%` vs DFA-4) edged out the pure 100%-Farm policy (`s303`) `59.1%` (`R=14.3`). This shows Farm-vs-Rush is **genuinely strategic and non-degenerate**: pure Farming (`s303`) beats every bot (`97.4%`) and crushes both legacy farmless rushers (`99.8%`), while a trained adaptive opponent (`s101`) can still punish over-greedy farming before R15 (`59.1%`).
3. **Late-Game Depth (`R25+% = 0.0%`):** Games vs DFA-4 end decisively around `R18.0–18.3` (`R18+% = 99.3%`), and games vs `v2_c16`/`v3_latest` end around `R10.3–11.1` (punishing their R10 Lead/early-defense holes; note `v3_latest` itself loses `0.0%` at `R10.3–10.9` to all 4 DFA bots on frozen `v2026.3`). Pushing real R22–R30+ ZOMG/GZ-micro mirrors will require stronger neural self-play opponents in Gate 3 (starting from our `mode=22` Farm-capable champions like `s101` and `s303`, where early-game R10 cheese is already solved!).
4. **Logs & Checkpoints Saved:**
   - Checkpoints: [s101](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_gate2_m22/s101/spatial_latest.pt), [s202](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_gate2_m22/s202/spatial_latest.pt), [s303](file:///C:/Users/Chris/.t3/projects/btdneryx/checkpoints_gate2_m22/s303/spatial_latest.pt) (plus all persistent cycle Hall-of-Fame snapshots in `s{seed}_league/`).
   - Full CLI + stdout logs: [gate2_s101.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate2_league/gate2_s101.log) (`mode=23` collapse), [gate2_m22_s101.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate2_league/gate2_m22_s101.log), [gate2_m22_s202.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate2_league/gate2_m22_s202.log), [gate2_m22_s303.log](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/gate2_league/gate2_m22_s303.log).
   - Runner script: [scripts/run_gate2_league.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_gate2_league.py).
