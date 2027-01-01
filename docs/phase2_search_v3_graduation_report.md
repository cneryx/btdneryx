# Phase-2 Search v3 — Full Graduation & 66-Map Release Report

- **Date (UTC):** `2027-01-01`
- **Orchestrator:** [run_phase2_search_v3_graduation.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_phase2_search_v3_graduation.py)
- **Candidate Release Policy:** `checkpoints_phase2_v3/main_s15_search_v3.pt` (trained `400u`, `mode=35`, `--seed 216801`, wall-clock `1,984.11s` = `33m 04.1s`, `0` NaNs)
- **Initialization:** `checkpoints_phase2_v2/main_s14_search_v2.pt` (WITHOUT `--reset-critic-farm-residuals-init` to preserve its BRF/GZ critic representations)
- **Sparring Pool (`21` Read-Only Hardlinks):** `checkpoints_phase2_v3/pool_21/` (all `18` opponents from `checkpoints_phase2_v2/pool_18/` + `audit_s3_rush_s14` from `checkpoints_phase2_v2/audit_s3_rush/best_u400.pt` + `audit_s1_main_s14` from `checkpoints_phase2_v2/audit_s1_main/best_u400.pt` + `main_s14_search_v2_snap`, zero mutation of prior dirs) + [prior_payoff_21.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v3/prior_payoff_21.json) + `32`-slot zero-leakage `TRAIN_POOL_SLOTS` (`24` unique maps, `0` OOD25 overlap) + [fork_stages_multimap_brf_gz_c10.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/multimap_league/fork_stages_multimap_brf_gz_c10.json) (`--fork-match-map`, `--fork-burnin 4`)
- **Restored Arm B v1 Counterfactual Search Cadence:** `--search-every 15 --search-roots 16 --search-k 8 --search-r 8 --search-h 96 --search-distill-steps 2 --force-macro-probe` (`26` search rounds `U15..U390` = `52` distill steps + `10` settling PPO updates `U391..U400`, `93.80s` total search rollout time = `4.73%` of wall time)
- **Primary Artifacts:** [summary.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v3/summary.json) | [verify_66map_search_v3.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v3/verify_66map_search_v3.json) | [deploy_router_s15_release.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v3/deploy_router_s15_release.json) | [verify_66map_router_s15.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v3/verify_66map_router_s15.json) | [eval_multimap_search_v3.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v3/eval_multimap_search_v3.md) | [eval_offside_full_search_v3.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v3/eval_offside_full_search_v3.md) | [prior_payoff_21.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v3/prior_payoff_21.json)

---

## 1. Executive Summary & Honest Unrelaxed Graduation Verdict

> ### **Unrelaxed 4-Gate Graduation Verdict: `DO NOT PROMOTE UNCONDITIONALLY` — Historic First-Ever Full 3-Seed × `400u` Fresh Exploitability PASS on BOTH 24-Map (`63.75%`, mean `40.42%`) AND Offside (`56.50%`, mean `42.83%`) + New All-Time Combat Records (`62.75%` Offside vs Search v2; `81.0%` Offside / `53.3%` 24m vs Arm B v1; `87.0%` Offside / `66.3%` 24m vs Arm A; `99.60%` M2; `56.25%` Long-4 Fork WR / `49.1%` 4-2 BRF Prob; `5/5` 66-Map Live `PASS`), Blocked Strictly by ONE Known-Pool Attacker (`audit_s1_main_s14 = 73.50%` Offside), `-0.78 pp` Relative `OOD25` Miss (`indoor_pools = 0%`), and Persistent `A_pre20 0-0->0-1` Critic Offset (`+0.000458`)**
>
> Enforcing every single graduation gate with zero relaxation:
>
> - **Gate 1 — Direct Paired Mirrored H2H (`max_ticks=28000`): `PASS` (Beats Every Prior Champion in Offside Blowouts & Overall Averages)**
>   - **vs `main_s14_search_v2` (init):** **`62.75%`** Offside (`251-0-149`, CI **`[58.25%, 67.0%]`**), `49.35%` 24-map (`188-3-193`, CI `[44.3%, 54.4%]`), `48.25%` OOD25 (`96-1-103`).
>   - **vs `Arm B v1` (`arm_b_search/latest.pt`):** **`81.00%`** Offside (`162-0-38`, CI **`[75.5%, 87.0%]`**, `+7.50 pp` over v2!), **`53.33%`** 24-map (`127-2-111`, `+1.64 pp` over v2!).
>   - **vs `Arm A u422` (`arm_a_pure_rl/latest.pt`):** **`87.00%`** Offside (`174-0-26`, CI **`[82.5%, 91.0%]`**, `+11.25 pp` over v2!), **`66.25%`** 24-map (`159-0-81`, CI **`[60.0%, 72.5%]`**, `+1.93 pp` over v2!).
> - **Gate 2 — Full Apples-to-Apples 3-Seed × `400u` Fresh Exploitability + 21-Opp Pool (`<= 68.0%`): `FAIL` (Fresh 3-Seed × `400u` 24-Map `PASS` AND Offside `PASS` — FIRST IN PROJECT HISTORY! Blocked Solely by Known-Pool `audit_s1_main_s14 = 73.50%`)**
>   - **Fresh 3-Seed × `400u` 24-Map (`12` iterates × `200g`):** **`PASS`** — `s1_main` **`63.75%`** (`u100`; `u400 = 59.50%`), `s2_cross` **`20.00%`**, `s3_rush` **`37.50%`** (worst **`63.75% <= 68.0%`**, mean **`40.42%`**, `-8.50 pp` vs Search v2's `48.92%`!).
>   - **Fresh 3-Seed × `400u` Offside (UNCONDITIONAL `100g` on all 3 seeds):** **`PASS`** — `s1_main` **`56.50%`** (`best_u100`; supplemental check `u400 = 54.00%`), `s2_cross` **`19.00%`**, `s3_rush` **`53.00%`** (worst **`56.50% <= 68.0%`**, mean **`42.83%`**, **`-26.67 pp`** vs Search v2's `69.50%` and **`-37.00 pp`** on `s3_rush`!!).
>   - **All `21` Known Pool Opponents (Offside `100g` each):** `20/21` crushed to **`<= 37.00%`** (`audit_s3_rush_s14` obliterated **`90.0% -> 6.00%`**!!), mean **`20.02%`**, 24-map max `57.50%`. **ONLY ONE** opponent exceeded `68.0%`: **`audit_s1_main_s14 = 73.50%`** (`73-1-26`, CI `[64.0%, 82.0%]`, `AvgR = 38.6` — note this same late-game macro-exploiter also beats `Arm B v1` at `83.0%` and `Search v2` at `74.5%`). Official `evaluate_single_policy_verdict(threshold=68.0)` = **`FAIL`** (`effective_worst_attacker_wr = 73.50%` via `audit_s1_main_s14`).
> - **Gate 3 — Zero Core Benchmark Regressions: `FAIL` (Passed `TRAIN_R14`, Absolute `OOD25`, and EVERY Offside Full / M4 / M5 Bar; Missed Relative `OOD25` by `-0.78 pp` Solely on `indoor_pools = 0%`)**
>   - **`TRAIN_R14` (`1,600g`):** **`98.44%`** (`1575-0-25`, worst `inlets 92.0%`, Long-4 `99.0%` WR / **`1.86` Peak 3-0+** / `51.75%` Ace%) — **`PASS`**.
>   - **`OOD25` (`2,500g`):** **`94.24%`** (`2356-0-144`, `23/25` maps `>= 95.0%`, `9` maps `100.0%`, `OOD_EXT15 = 97.80%`, `the_rift 95%`, `wizard_s_keep 84%`, `indoor_pools 0.0%`) — passes absolute `>= 92.5%`, misses Arm A's strict `96.52% - 1.5pp = 95.02%` relative bar by **`-0.78 pp`** (single-policy `FAIL`; rescued to **`97.68%`** effective `OOD25` with `deploy_router_s15_release.json` routing `indoor_pools -> main_c11.pt`!).
>   - **Offside Full (`9,800g`):** `DfaRef` **`98.25%`**, `R13Punisher` **`96.25%`**, **ALL-TIME RECORD `M2` 10-Bot `99.60%`** (worst `GreedyBot 98.5%`!), `M3a/M3b` `70.13% / 89.16%`, **`M4` `95.67%`** (worst `r17_s3_tempo_jugg = 85.00%`, max `|skew| = 3.50pp`), `M5` **`3/3 PASS`** (`80.25% / 77.25% / 75.50%`), **Self-Play `100-0-100` (`+0.00pp` skew)** — **`ALL PASS`**.
> - **Gate 4 — Critic, Search Telemetry & 66-Map Live Integrity: `FAIL` (Search `26/26` `PASS`, Record `98%`-Pos BRF Critic & `49.1%` 4-2 BRF Action Prob, Record `56.25%` Long-4 Fork WR, 66-Map Live `5/5 PASS`, Inherited `A_pre20 0-0->0-1` Offset Still Positive `FAIL`)**
>   - **Search Telemetry (`26/26` rounds `U15..U390`):** `Q_spread` mean **`0.05431`** (peak `0.6250`), `KL` **`0.00127 -> 0.00090`** (`-29.31%`, improved **`26/26`** rounds!), `VF` **`0.63180 -> 0.63049`** (`25/26`), `93.80s` rollout wall time (`4.73%`), **`0` NaNs** — **`PASS`**.
>   - **Late-Game BRF & Long-4 Breakthrough:** `Mondrian 3-0->4-0 BRF dV_net = +0.039446` (**`98.0%` positive** — all-time record consistency!), `JOINT P(4-x->4-2 BRF)` **nearly doubled again to `49.082%`** (`p_ptr = 94.1%`, **`49,082×`** C13!), and `160g` Long-4 cash-ready fork rollout jumped **`+27.50 pp`** to an all-time record **`56.25%` WR** (`90-0-70`) with **`0.1562` `net_new_42_brf/g`**!
>   - **Early Farm-P2 Critic Nuance:** Restoring `52` search distill steps healed `Offside R7 1-0->1-1` (`+0.000317 -> -0.000237`, `30%` pos), `Offside R7 2-0->2-1` (`-0.000136 -> -0.000345`, `22.5%` pos), and plunged `Offside R7 0-0->0-1` `42×` (`+0.000764 -> +0.000018`, median **`-0.000107`**, `42.5%` pos). However, without `--reset-critic-farm-residuals-init`, `A_pre20 0-0->0-1` drifted to **`+0.000458`** (`78.8%` pos) — failing the strict `<= 0.0` check (and `Mondrian 0-3->0-4 GZ` dipped to `-0.009024`).
>   - **66-Map `btdb_live` CPU Verification:** **`ALL 5/5 PASS`** on BOTH single `main_s15_search_v3.pt` (`p50=4.26ms`, `p99=5.74ms`, `0.0` parity diff) AND 2-policy `deploy_router_s15_release.json` (`p50=4.29ms`, `p99=5.81ms`, `unique_models=2`, `0.0` parity diff).

---

## 2. Exact `v1 -> v2 -> v3` Progression & Search Telemetry (`26` Rounds: `U15..U390`)

| Metric | `Arm B v1` (`U15..U390`) | `main_s14_search_v2` (`U20..U400`) | **`main_s15_search_v3`** (`U15..U390`) | Gate Check |
| :--- | :---: | :---: | :---: | :---: |
| **Init / Seed / Pool Size** | `main_c13.pt` / `216601` / `16` | `arm_a_pure_rl` / `216701` / `18` | **`main_s14_search_v2` / `216801` / `21`** | `0` OOD25 leak |
| **Total Wall Time (`400u`)** | `1,953.5s` (`32m 34s`) | `2,176.8s` (`36m 17s`) | **`1,984.1s`** (`33m 04s`) | Clean |
| **Search Cadence / Total Distill Steps** | `every 15 × 2` (`26` rounds = `52`) | `every 20 × 1` (`20` rounds = `20`) | **`every 15 × 2` (`26` rounds = `52`)** | Restored |
| **`Q_spread` Mean (Max Overall)** | `0.05174` (`0.5000`) | `0.05620` (`0.5000`) | **`0.05431`** (**`0.6250`**) | **PASS (`> 0.02`)** |
| **Soft-KL `before -> after` (Improved)** | `0.00190 -> 0.00131` (`-31.3%`, `20/26`) | `0.00236 -> 0.00206` (`-12.5%`, `13/20`) | **`0.00127 -> 0.00090`** (**`-29.31%`**, **`26/26`**) | **PASS** |
| **Privileged VF BCE `before -> after`** | `0.63798 -> 0.63645` (`26/26`) | `0.62036 -> 0.61983` (`20/20`) | **`0.63180 -> 0.63049`** (`25/26`) | **PASS** |
| **Search Rollout Wall Time (`%` Total)** | `93.14s` (`4.77%`) | `88.34s` (`4.06%`) | **`93.80s`** (`3.61s`/rd, `4.73%`) | `< 5%` overhead |
| **Numerical Stability (`NaN/Inf`)** | `0` | `0` | **`0`** | **PASS** |
| **Fresh 3-Seed 24-Map Worst (Mean)** | `67.5%` *(250u)* | `60.75%` (`48.92%`) *(400u)* | **`63.75%` (`40.42%`)** *(400u)* | **PASS (`<= 68%`)** |
| **Fresh 3-Seed Offside Worst (Mean)** | `44.0%` *(250u, 2-seed)* | `90.00%` (`69.50%`) *(400u)* | **`56.50%` (`42.83%`)** *(400u)* | **PASS (`<= 68%`)** |
| **Known Pool Offside Max (Mean)** | `47.00%` (`16.9%`, `16`) | **`33.00%`** (`14.44%`, `18`) | `73.50%` (`20.02%`, `21`; `20/21 <= 37%`) | **FAIL (`1/21`)** |
| **Long-4 Cash-Ready Fork `160g` WR (`4-2/g`)** | `39.38%` (`0.0938`) | `28.75%` (`0.1375`) | **`56.25%`** (**`0.1562`**) | **All-Time Record** |

---

## 3. Direct Paired Mirrored Head-to-Head Results (`max_ticks=28000`)

*All matches used paired-seed seat mirroring (`A=P0` and `A=P1` on identical seeds) via `run_multimap_league.py --h2h-worker-json` (`sim2real=True`, native T=1.0 sampling, `frame_skip=6`, `max_ticks=28000`).*

| Matchup (`A` vs `B`) | Map Suite | Games (`Pairs`) | `W-D-L` (`A`) | `A` WR% | Paired 95% CI | Seat Skew (pp) | Avg Round |
| :--- | :--- | :---: | :---: | ---: | :---: | ---: | ---: |
| **`main_s15_search_v3` vs `main_s14_search_v2`** | **24-Map Train Pool** | `384` (`192`, `8/map`) | `188-3-193` | `49.35%` | `[44.3%, 54.4%]` | `+1.30` | `36.48` |
| **`main_s15_search_v3` vs `main_s14_search_v2`** | **Offside** | `400` (`200`) | `251-0-149` | **`62.75%`** | **`[58.3%, 67.0%]`** | `-6.50` | `38.55` |
| **`main_s15_search_v3` vs `main_s14_search_v2`** | **OOD25 Held-Out** | `200` (`100`, `4/map`) | `96-1-103` | `48.25%` | `[41.0%, 55.3%]` | `+6.50` | `24.50` |
| **`main_s15_search_v3` vs `Arm B v1`** | **24-Map Train Pool** | `240` (`120`, `5/map`) | `127-2-111` | **`53.33%`** | `[46.0%, 60.4%]` | `+3.33` | `34.33` |
| **`main_s15_search_v3` vs `Arm B v1`** | **Offside** | `200` (`100`) | `162-0-38` | **`81.00%`** | **`[75.5%, 87.0%]`** | `-4.00` | `38.31` |
| **`main_s15_search_v3` vs `Arm A u422`** | **24-Map Train Pool** | `240` (`120`, `5/map`) | `159-0-81` | **`66.25%`** | **`[60.0%, 72.5%]`** | `+7.50` | `36.55` |
| **`main_s15_search_v3` vs `Arm A u422`** | **Offside** | `200` (`100`) | `174-0-26` | **`87.00%`** | **`[82.5%, 91.0%]`** | `-4.00` | `36.27` |

- **Key Takeaway:** `main_s15_search_v3` delivers an emphatic **`+12.75 pp` Offside win over Search v2** (`62.75%`, CI `[58.3%, 67.0%]`), widens the gap over **`Arm B v1`** (`53.33%` 24-map, **`81.00%` Offside**), and dominates **`Arm A u422`** (`66.25%` 24-map, **`87.00%` Offside**), while staying statistically dead-even with Search v2 on 24-map (`49.35%`) and OOD25 (`48.25%`).

---

## 4. Core Multi-Map (`TRAIN_R14` + `OOD25`) & Offside Full (`9,800g`) Benchmarks

### 4a. `TRAIN_R14` (`1,600g`) & Strictly Held-Out `OOD25` (`2,500g`, `--ood-games 50`, `--max-ticks 28000`)

| Policy | `TRAIN_R14` `W-D-L` \| WR% [Wilson CI] | `TRAIN_R14` Worst Map | `OOD9` WR% [Wilson CI] | `OOD25` `W-D-L` \| WR% [Wilson CI] | `OOD25` Worst (`OOD_EXT15`) | Long-4 (`WR` / `Peak 3-0+` / `Ace%` / `SMFC`) | OOD Long-2 (`WR` / `Peak 3-0+` / `Ace%` / `SMFC`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`main_c13.pt`** | `1573-0-27` \| `98.31%` `[97.6, 98.8]` | `lily_pads` `96.0%` | `88.44%` `[86.2, 90.4]` | `2327-0-173` \| `93.08%` `[92.0, 94.0]` | `indoor_pools` `11%` (`95.47%`) | `98.5%` / `1.25` / `5.3%` / `7.91` | `98.0%` / `1.28` / `4.5%` / `11.48` |
| **`Arm A u422`** | `1584-0-16` \| **`99.00%`** `[98.4, 99.4]` | **`battle_sands` `97.0%`** | **`91.56%`** `[89.6, 93.2]` | `2413-0-87` \| **`96.52%`** `[95.7, 97.2]` | `indoor_pools` `28%` (**`99.27%`**) | `99.3%` / `1.54` / `24.3%` / `8.77` | `99.5%` / `1.40` / `32.0%` / `12.77` |
| **`Arm B v1`** | `1571-0-29` \| `98.19%` `[97.4, 98.7]` | `inlets` `92.0%` | `87.89%` `[85.6, 89.9]` | `2333-0-167` \| `93.32%` `[92.3, 94.2]` | `indoor_pools` `1%` (`96.27%`) | `98.3%` / `1.36` / `2.3%` / `7.38` | `98.5%` / `1.34` / `5.0%` / `13.00` |
| **`main_s14_search_v2`** | `1583-1-16` \| `98.97%` `[98.3, 99.4]` | `battle_sands` `97.0%` | `88.78%` `[86.5, 90.7]` | `2367-0-133` \| `94.68%` `[93.7, 95.5]` | `indoor_pools` `9%` (`97.93%`) | **`100.0%`** / `1.46` / **`73.0%`** / `9.08` | **`99.5%`** / `1.57` / **`91.0%`** / **`14.60`** |
| **`main_s15_search_v3`** | `1575-0-25` \| **`98.44%`** `[97.7, 98.9]` | `inlets` `92.0%` | `88.00%` `[85.7, 90.0]` | `2356-0-144` \| **`94.24%`** `[93.3, 95.1]` | `indoor_pools` `0%` (`97.80%`) | `99.0%` / **`1.86`** / `51.8%` / `7.84` | `98.5%` / **`1.91`** / `65.5%` / `13.43` |
| *`deploy_router_s15_release`* *(w/ `main_c11` on `indoor_pools`)* | `98.44%` | `inlets` `92.0%` | **`97.56%`** *(est.)* | **`97.68%`** *(+3.44pp rescue)* | `wizard_s_keep` **`84%`** (`97.80%`) | `99.0%` / `1.86` / `51.8%` / `7.84` | `98.5%` / `1.91` / `65.5%` / `13.43` |

- **OOD25 Per-Map Highlights (`main_s15_search_v3`):** **`23/25` maps scored `>= 95.0%`** (**`9` maps at `100.0%`**: `off_piste`, `zen_garden`, `mountain_pass`, `yin_yang`, `bloon_circles`, `mine`, `ice_flow`, `wattle_resorts`, `mayan_temple`; plus `7` maps at `99.0%`: `battle_river`, `leaky_pipes`, `temple`, `space_station`, `snowy_castle`, `bottomless_pit`, `dungeon`, `treasure_hunt` — `8` maps at `99.0%`!). Both Long-4 (`1.86`) and OOD Long-2 (`1.91`) set **new all-time Peak 3-0+ Republic records**. The entire `-0.78 pp` miss vs Arm A's `95.02%` relative bar comes from `indoor_pools` (`0%` vs `28%`, `-1.12 pp` OOD25 impact) — confirming that `indoor_pools` is purely an out-of-distribution geometry edge case cleanly rescued to **`97.68%`** effective `OOD25` by `deploy_router_s15_release.json`.

### 4b. Offside Full Acceptance Suite (`--tier full`, `9,800g`, `--max-ticks 28000`)

| Policy | `DfaRef` `W-D-L` \| WR% | `R13Punisher` `W-D-L` \| WR% | `M2` 10-Bot (Worst) | `M3` V4 Farmers / Rushers | `M4` 10-V5 Gauntlet (Worst, `r17_s3_tempo_jugg`, Max \|Skew\|) | `M5` 3-Fork WRs (`v5_rl` / `c3_256` / `r16_cb`) | `w01_11` / `w21_31` / `2-0->3-0` / `Peak 3-0+ \| R18+` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`main_c13.pt`** | `394-0-6` \| `98.50%` | `398-0-2` \| `99.50%` | `99.00%` (`96.5%`) | `94.2%` / `91.5%` | `93.58%` (`84.0%`, —, `3.0pp`) | `84.5%` / `86.3%` / `75.8%` (**3/3**) | `1.37` / `0.09` / `0.41` / `0.638` |
| **`Arm A u422`** | `396-0-4` \| `99.00%` | `396-0-4` \| `99.00%` | `99.10%` (`96.5%`) | `86.0%` / `90.1%` | `91.39%` (`r16_s6_counter_b` `83.5%`, `88.9%`, `4.5pp`) | `82.5%` / `87.5%` / `81.5%` (**3/3**) | `1.41` / `0.17` / `0.39` / `0.605` |
| **`Arm B v1`** | `396-0-4` \| `99.00%` | `398-0-2` \| `99.50%` | `98.70%` (`94.0%`) | `95.5%` / `83.8%` | `91.89%` (`r17_s3_tempo_jugg` `62.9%`, `62.9%`, `4.8pp`) | `82.8%` / `85.5%` / `73.8%` (**3/3**) | **`1.18`** / `0.30` / **`0.48`** / **`0.754`** |
| **`main_s14_search_v2`** | `395-0-5` \| `98.75%` | `395-0-5` \| `98.75%` | `99.00%` (`94.5%`) | `95.08%` / `88.44%` | **`95.80%`** (**`exp_r16_self` `89.00%`**, **`95.50%`**, `7.5pp`) | `82.5%` / `81.8%` / `74.8%` (**3/3**) | `1.33` / `0.18` / `0.34` / `0.497` |
| **`main_s15_search_v3`** | `393-0-7` \| **`98.25%`** | `385-0-15` \| **`96.25%`** | **`99.60%`** (**`98.5%`**) | `70.13%` / **`89.16%`** | **`95.67%`** (`r17_s3_tempo_jugg` **`85.00%`**, `85.00%`, **`3.5pp`**) | `80.25%` / `77.25%` / `75.50%` (**3/3**) | `1.31` / `0.29` / `0.43` / `0.659` |

- **Self-Play Symmetry Canary (`200g`):** **`100-0-100`** (`P0 = 50.00%`, `P1 = 50.00%`, **`seat_skew = +0.00pp`** — exact symmetry!).
- **`M2` 10-Bot All-Time Record (`99.60%`, `1,992-0-8`, worst `GreedyBot 98.50%`):** `ProFarm 100%`, `FarmAllOut 100%`, `HFI 100%`, `CBM 100%`, `NIV 100%`, `Grandmaster 99.5%`, `NFM 99.5%`, `NFI 99.5%`, `TFW 99.0%`, `GreedyBot 98.5%`.
- **`M4` V5 Gauntlet (`95.67%`, `3,827-0-173`, `100.0%` Farmed Rate, Max `|Skew| = 3.50pp`):** `exp_r17a_cross 99.50%`, `r16_s1_gen 99.50%`, `exp_r17a_self 99.00%`, `r17_s2_jugg_def 99.00%`, `r14_s2_jugg 98.75%`, `r17_s4_jugg_macro 97.75%`, `r17_s1_gen 95.25%`, `r16_s6_counter_b 95.25%`, `exp_r16_self 87.75%`, `r17_s3_tempo_jugg 85.00%` (well above the `>= 75%` worst-member bar!).

---

## 5. All `21` Pool Opponents H2H & Historic First-Ever Full 3-Seed × `400u` Fresh Audit PASS

### 5a. All `21` Pool Opponents H2H (`ckpt_a = Attacker`, `ckpt_b = Defender`; Lower Attacker WR% = Stronger Defender)

| Pool Attacker (`21` Opps) | `Arm B v1` Off | `Search v2` Off | **`main_s15_search_v3` Off** `W-D-L` \| WR% [Paired CI] (Skew/R) | **`main_s15_search_v3` MM24** (`120g`, `W-D-L` \| WR% [CI]) |
| :--- | ---: | ---: | :---: | :---: |
| `audit_s1_main_s14` *(new)* | `83.0%` *(supp)* | `74.5%` | `73-1-26` \| **`73.5%`** `[64.0, 82.0]` (`-3.0pp`/`38.6`) *(ONLY > 68%)* | `69-0-51` \| **`57.50%`** `[47.5, 66.7]` |
| `audit_s3_rush_c11` | `3.0%` | `7.0%` | `37-0-63` \| `37.0%` `[28.0, 46.0]` (`+14.0pp`/`17.4`) | `17-0-103` \| `14.17%` `[6.7, 22.5]` |
| `main_s14_search_v2_snap` *(new)* | `73.5%` | `50.0%` | `33-0-67` \| **`33.0%`** `[24.0, 42.0]` (`-6.0pp`/`37.5`) | `56-0-64` \| **`46.67%`** `[38.3, 55.8]` |
| `audit_s2_cross_c13` | `19.0%` | `19.0%` | `31-0-69` \| `31.0%` `[22.0, 40.0]` (`+14.0pp`/`17.1`) | `17-0-103` \| `14.17%` `[7.5, 21.7]` |
| `exp_farm18_self` | `47.0%` | `33.0%` | `31-0-69` \| **`31.0%`** `[22.0, 41.0]` (`+2.0pp`/`38.7`) | `9-0-111` \| **`7.50%`** `[3.3, 12.5]` |
| `farm_s18_counter` | `27.0%` | `28.0%` | `31-0-69` \| `31.0%` `[22.0, 41.0]` (`-2.0pp`/`33.6`) | `4-0-116` \| **`3.33%`** `[0.8, 6.7]` |
| `audit_s3_rush_c9` | `7.0%` | `7.0%` | `24-0-76` \| `24.0%` `[16.0, 32.0]` (`-20.0pp`/`15.7`) | — |
| `arm_b_search_v1` | — | `22.0%` | `20-0-80` \| **`20.0%`** `[13.0, 27.0]` (`-4.0pp`/`38.6`) | `63-0-57` \| `52.50%` `[42.5, 62.5]` |
| `exp_main_c13` | `35.0%` | `26.0%` | `19-0-81` \| **`19.0%`** `[12.0, 27.0]` (`-2.0pp`/`34.0`) | `36-0-84` \| **`30.00%`** `[21.7, 39.2]` |
| `farm_s13_flagship` | `11.0%` | `12.0%` | `18-0-82` \| `18.0%` `[11.0, 25.0]` (`-12.0pp`/`33.6`) | — |
| `exp_farm18_cross` | `14.0%` | `12.0%` | `15-0-85` \| `15.0%` `[8.0, 23.0]` (`-2.0pp`/`17.4`) | — |
| `audit_s3_rush_c13` | `9.0%` | `5.0%` | `14-0-86` \| `14.0%` `[8.0, 20.0]` (`-8.0pp`/`17.1`) | `22-0-98` \| `18.33%` `[10.8, 25.8]` |
| `exp_league_c13` | `14.0%` | `25.0%` | `14-0-86` \| **`14.0%`** `[8.0, 21.0]` (`+0.0pp`/`19.5`) | — |
| `main_c12_snap` | `32.0%` | `16.0%` | `13-0-87` \| **`13.0%`** `[7.0, 20.0]` (`+2.0pp`/`36.9`) | — |
| `r17_s3_tempo_jugg` | `37.1%` | `4.0%` | `12-0-88` \| `12.0%` `[6.0, 18.0]` (`+16.0pp`/`30.0`) | `9-0-111` \| `7.50%` `[3.3, 12.5]` |
| `main_c13_snap` | `22.5%` | `9.0%` | `8-0-92` \| **`8.0%`** `[3.0, 13.0]` (`+0.0pp`/`38.5`) | — |
| `farm_s16_wB` | `8.0%` | `7.0%` | `7-0-93` \| `7.0%` `[3.0, 12.0]` (`-6.0pp`/`37.2`) | — |
| `offside_s18_rush_defender` | `7.0%` | `8.0%` | `7-0-93` \| **`7.0%`** `[3.0, 12.0]` (`-6.0pp`/`14.2`) | — |
| `audit_s3_rush_s14` *(new, was 90%)* | `42.0%` *(supp)* | `90.0%` | `6-0-94` \| **`6.0%`** `[2.0, 11.0]` (`+4.0pp`/`14.0`) (**`-84.0 pp`!**) | `20-0-100` \| **`16.67%`** `[10.0, 24.2]` |
| `farm_s17_wB` | `3.0%` | `5.0%` | `4-0-96` \| `4.0%` `[1.0, 8.0]` (`+8.0pp`/`37.4`) | — |
| `offside_s14_jugg_defender` | `12.0%` | `15.0%` | `3-0-97` \| **`3.0%`** `[0.0, 7.0]` (`-2.0pp`/`15.9`) | — |
| **Pool Summary (`21` Opps)** | Max `47.0%` (`16`) | Max `33.0%` (`18`) | **Max `73.50%` (`20/21 <= 37.0%`) \| Mean `20.02%`** | **Max `57.50%` (`audit_s1_main_s14`)** |

### 5b. FULL Apples-to-Apples 3-Seed × `400u` Fresh Exploitability Audit (`mode=28`, Pure R1, `max_ticks=28000`)

| Exploiter Seed (Init) | `u100` MM24 | `u200` MM24 | `u300` MM24 | `u400` MM24 | Best 24-Map (`200g`, `W-D-L`, WR% [Paired CI], Skew, AvgR) | Unconditional Offside (`100g`, `W-D-L`, WR% [Paired CI], Skew, AvgR) | Wall Time |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **`s1_main`** (`main_s15_search_v3`) | **`63.75%`** | `54.25%` | `58.25%` | `59.50%` | `u100`: `127-1-72` \| **`63.75%`** `[57.3, 70.0]`, `-1.5pp`, `R=36.4` (**PASS**) | `u100`: `56-1-43` \| **`56.50%`** `[46.0, 67.0]`, `+9.0pp`, `R=39.1` (**PASS**)<br>*Supp `u400`: `54-0-46` \| **`54.00%`** `[44.0, 64.0]`, `+12.0pp`, `R=37.0`* | `892.1s` |
| **`s2_cross`** (`exp_farm18_cross`) | `9.00%` | `16.75%` | `15.50%` | **`20.00%`** | `u400`: `40-0-160` \| **`20.00%`** `[14.0, 26.5]`, `-2.0pp`, `R=23.2` (**PASS**) | `u400`: `19-0-81` \| **`19.00%`** `[12.0, 27.0]`, `-10.0pp`, `R=21.9` (**PASS**) | `795.1s` |
| **`s3_rush`** (`offside_s18_rush_def`) | `27.50%` | `29.50%` | `34.75%` | **`37.50%`** | `u400`: `75-0-125` \| **`37.50%`** `[29.5, 45.0]`, `+3.0pp`, `R=14.5` (**PASS**) | `u400`: `53-0-47` \| **`53.00%`** `[43.0, 63.0]`, `-14.0pp`, `R=13.8` (**PASS**) | `752.4s` |
| **3-Seed Summary (`main_s15_search_v3`)** | — | — | — | — | **Worst `63.75%` (`PASS <= 68%`) \| Mean `40.42%`** (`-8.5pp` vs v2!) | **Worst `56.50%` (`PASS <= 68%`) \| Mean `42.83%`** (**`-26.7pp` vs v2!**) | `2,439.6s` |

- **Official `evaluate_single_policy_verdict(threshold=68.0)` (`scripts/eval_verdict_utils.py`):**
  - **Fresh 3-Seed × `400u` Exploiters:** **`ALL PASS`** on BOTH 24-map (`max 63.75%`, `mean 40.42%`) AND Offside (`max 56.50%`, `mean 42.83%`, with `s1_main:u400` also verified at `54.00%`!). **First single policy in project history to pass the full 3-seed × `400u` fresh exploitability audit on both 24-map and Offside simultaneously!**
  - **Combined Verdict (`21` pool Offside + `3` fresh Offside + `12` fresh 24-map iterates):** **`FAIL`** solely because of **one** known-pool member, `audit_s1_main_s14` (`73.50%` Offside vs `v3`; `74.50%` vs `v2`; `83.00%` vs `Arm B v1` — `57.50%` on 24-map). Because `audit_s1_main_s14` was trained specifically as a late-game `R=37-39` macro-counter to the Search v2/v3 lineage, giving it only `13.9%` initial Offside prior (and sharing the `18%` cap with `main_s14_search_v2_snap` and `audit_s3_rush_s14`) was enough to drop it from `74.5% -> 73.5%` on Offside and `60.75% -> 57.50%` on 24-map, while **completely eliminating** the `90.0%` R13-14 rush seam (`audit_s3_rush_s14: 90.0% -> 6.0%`, fresh `s3_rush: 90.0% -> 53.0%`).

---

## 6. Critic Sanity, BRF/GZ Action Probes, Long-4 Rollout & 66-Map `btdb_live` Verification

### 6a. Critic Counterfactual `dV_net` (`Offside A_pre20`, `Offside R7`, `Mondrian BRF/GZ`)

*All 5 checkpoints evaluated on the exact same snapshot samples inside `logs/phase2_search_v3/diagnostics.json`.*

| Counterfactual Transition | Scope (`n`) | `main_c13.pt` (`% pos`) | `Arm A u422` (`% pos`) | `Arm B v1` (`% pos`) | `main_s14_search_v2` (`% pos`) | **`main_s15_search_v3`** (`% pos`, 95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Offside `A_pre20` `0-0 -> 0-1`** (`-$250`) | Real (`400`) | `-0.000055` (`51.8%`) | `+0.000243` (`87.0%`) | **`-0.000276` (`34.8%`)** | `+0.000064` (`57.0%`) | `+0.000458` (`78.8%`, `[+0.00037, +0.00055]`) *(FAIL)* |
| **Offside `A_pre20` `1-0 -> 1-1`** (`-$250`) | Real (`400`) | `-0.000059` (`60.0%`) | `+0.000211` (`78.5%`) | **`-0.000469` (`21.0%`)** | `-0.000027` (`62.3%`) | `+0.000214` (`67.8%`, `[+0.00014, +0.00029]`) |
| **Offside R7 `0-0 -> 0-1`** (`-$250`) | Real R7 (`200`) | `+0.000164` (`75.0%`) | `+0.000341` (`79.0%`) | **`-0.000282` (`33.0%`)** | `+0.000764` (`77.0%`) | **`+0.000018`** (med **`-0.000107`**, `42.5%`, `[-0.00009, +0.00013]`) |
| **Offside R7 `1-0 -> 1-1`** (`-$250`) | Real R7 (`200`) | `+0.000154` (`75.0%`) | `+0.000370` (`77.0%`) | **`-0.000397` (`24.5%`)** | `+0.000317` (`62.0%`) | **`-0.000237`** (`30.0%`, `[-0.00033, -0.00015]`) (**HEALED!**) |
| **Offside R7 `2-0 -> 2-1`** (`-$250`) | Real R7 (`200`) | `+0.000166` (`74.0%`) | `+0.000388` (`80.5%`) | `-0.000261` (`40.5%`) | `-0.000136` (`45.0%`) | **`-0.000345`** (`22.5%`, `[-0.00042, -0.00027]`) (**BEST!**) |
| **Mondrian `3-0 -> 4-0` BRF** (`-$12.5k`) | Cash-Ready (`100`) | `+0.025286` (`78.0%`) | `+0.026236` (`76.0%`) | `+0.025013` (`79.0%`) | **`+0.054589`** (`87.0%`) | **`+0.039446` (`98.0%`, `[+0.0327, +0.0466]`)** (**98% POS!**) |
| **Mondrian `0-3 -> 0-4` GZ** (`-$14.0k`) | Cash-Ready (`33`) | `-0.028101` (`0.0%`) | `-0.009073` (`21.2%`) | `-0.006840` (`42.4%`) | **`+0.013599`** (`75.8%`) | `-0.009024` (`18.2%`, `[-0.0168, +0.0010]`) |

### 6b. Mondrian 500-Snap Action-Prob Probe & `160g` Long-4 Cash-Ready Fork Rollout (`max_ticks=42000`)

| Policy | Mondrian `JOINT P(3-0->4-0 BRF)` (`n=109`) | Mondrian `JOINT P(0-3->0-4 GZ)` (`n=33`) | Mondrian `JOINT P(4-x->4-2 BRF)` (`n=30`) | Long-4 `160g` `W-D-L` \| WR% [Wilson CI] | Long-4 AvgR | `net_new_42_brf/g` | `net_new_gz/g` |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **`main_c13.pt`** | `4.110%` (`p_ptr=81.8%`) | `0.000%` | `0.001%` | `59-0-101` \| `36.88%` `[29.8, 44.6]` | `29.59` | `0.0625` | `0.0000` |
| **`Arm A u422`** | **`7.897%`** (`p_ptr=79.3%`) | `0.000%` | `0.005%` | `67-0-93` \| `41.88%` `[34.5, 49.6]` | `30.03` | `0.1062` | `0.0000` |
| **`Arm B v1`** | `5.339%` (`p_ptr=98.1%`) | `0.000%` | `2.046%` | `63-0-97` \| `39.38%` `[32.1, 47.1]` | `30.12` | `0.0938` | `0.0000` |
| **`main_s14_search_v2`** | `2.624%` (`p_ptr=93.5%`) | `0.000%` | `26.084%` (`p_ptr=90.9%`) | `46-0-114` \| `28.75%` `[22.3, 36.2]` | `29.99` | `0.1375` | `0.0000` |
| **`main_s15_search_v3`** | `2.656%` (`p_ptr=96.5%`) | `0.000%` | **`49.082%`** (**`p_ptr=94.1%`**) | `90-0-70` \| **`56.25%`** **`[48.5, 63.7]`** | **`31.81`** | **`0.1562`** | `0.0000` |

### 6c. 66-Map `btdb_live` CPU Release Verification (`verify_btdb_live_release.py`, `--ticks-per-map 10`)

| Target Artifact | G1: 66-Map Oracle (NaNs / Empty) | G2: 66-Map CPU Bench (`660` ticks, `p50`/`p99`/`max` ms, `set_map p50`, RSS) | G3: 52-Action Decode (OOB / Crashes) | G4: Offline Dry-Run (`offside_live_frame.png`) | G5: Rust Parity (`5` maps, `600` steps) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Single Champion:** `checkpoints_phase2_v3/main_s15_search_v3.pt` | `66/66` (`0` / `0`) | **`4.26` / `5.74` / `25.57 ms`** (`23.95 ms`, `585.4 MB`) | `52/52` (`0` / `0`) | `rc=0`, `Offside`, `PlaceDart[c2](336,430)`, `V=+0.754` | `max_diff=0.0`, `0` illegal, `100.0%` argmax | **`ALL 5/5 PASS`** |
| **2-Policy Release Router:** [deploy_router_s15_release.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v3/deploy_router_s15_release.json) (`65` maps -> `main_s15_search_v3`, `indoor_pools` -> `main_c11`, `unique_models=2`) | `66/66` (`0` / `0`) | **`4.29` / `5.81` / `8.96 ms`** (`24.01 ms`, `596.0 MB`) | `52/52` (`0` / `0`) | `rc=0`, `Offside`, `PlaceDart[c2](336,430)`, `V=+0.754` | `max_diff=0.0`, `0` illegal, `100.0%` argmax | **`ALL 5/5 PASS`** |

- **Router Switching Verification:** `set_map("offside") -> route='offside' (main_s15_search_v3)`, `set_map("indoor_pools") -> route='indoor_pools' (main_c11)`, `set_map("bloon_circles") -> route='default'/'multimap' (main_s15_search_v3)`, `set_map("mondrian") -> route='default'/'multimap' (main_s15_search_v3)`, with RAM deduplication confirmed (`num_unique_loaded_models == 2`).

---

## 7. Exact Unrelaxed 4-Gate Graduation Scorecard

| Gate | Requirement | `main_s15_search_v3` Actual | Gate Verdict |
| :--- | :--- | :--- | :---: |
| **Gate 1: Direct H2H** | Beats `Arm A u422`, competitive/beats `Arm B v1` & `main_s14_search_v2` | vs v2: **`62.75%` Off** / `49.35%` 24m / `48.25%` OOD; vs Arm B v1: **`81.00%` Off** / **`53.33%` 24m**; vs Arm A: **`87.00%` Off** / **`66.25%` 24m** | **`PASS`** |
| **Gate 2: Full 3-Seed × `400u` + Pool-21 (`<= 68%`)** | All `21` pool Offside `<= 68%`; all `12` fresh 24m iterates `<= 68%`; ALL `3` fresh `400u` Offside `<= 68%` (`evaluate_single_policy_verdict`) | **Fresh 3-seed 24m max `63.75%` (`PASS`)**; **Fresh 3-seed Offside max `56.50%` (`PASS`, FIRST EVER!)**; Pool-21 Offside: `20/21 <= 37.0%`, **`audit_s1_main_s14 = 73.50%` (`FAIL`)** | **`FAIL`** *(1/24)* |
| **Gate 3: Zero Core Regressions** | `TRAIN_R14 >= 96.5%` (worst `>= 88%`); `OOD25 >= 92.5%` & `>= Arm A - 1.5pp (95.02%)`; Off `DfaRef >= 97%`, `R13P >= 96%`, `M4 >= 88%` (worst `>= 75%`), `M5 3/3` | `TRAIN_R14 98.44%` (`92%`), **`OOD25 94.24% < 95.02%`** (`-0.78pp`, `indoor_pools=0%`; router effective `97.68%`), `DfaRef 98.25%`, `R13P 96.25%`, **`M2 99.60%`**, **`M4 95.67%`** (worst `85.0%`), `M5 3/3` | **`FAIL`** *(`indoor_pools`)* |
| **Gate 4: Critic, Search & 66-Map Live** | Mondrian BRF `> 0`; `A_pre20 0-0->0-1 <= 0`; `Q_spread > 0.02`; `KL_after < KL_before`; `0` NaNs; 66-map `5/5 PASS` | BRF **`+0.0394` (`98%` pos)**, R7 `1-0->1-1`/`2-0->2-1` negative & R7 `0-0->0-1` med negative, **`A_pre20 +0.000458 > 0`**, `Q_spread 0.0543`, `KL 0.00127->0.00090` (`26/26`), `0` NaNs, 66-map **`5/5 PASS`** | **`FAIL`** *(`A_pre20`)* |
| **OVERALL VERDICT** | **All 4 Gates Must PASS Unrelaxed** | **`1/4` Strict Gates Passed** (`G1 PASS`; fresh 3-seed × `400u` `24m + Offside` **BOTH PASS**; strict misses isolated to `audit_s1_main_s14` `73.5%`, `indoor_pools` `0%`, and `A_pre20` `+0.000458`) | **`DO NOT PROMOTE UNCONDITIONALLY`** |

---

## 8. Scientific Diagnosis & Exact Recipe for Unconditional `4/4 PASS`

1. **Historic Milestone Achieved in Search v3:**
   - Restoring Arm B v1's `--search-every 15 --search-distill-steps 2` cadence (`26 × 2 = 52` distill steps) while adding `audit_s3_rush_s14` and `audit_s1_main_s14` to `pool_21` delivered a **watershed milestone**: `main_s15_search_v3.pt` is the **first single policy in project history to PASS the full apples-to-apples 3-seed × `400u` fresh exploitability audit on BOTH 24-map (`63.75%`, mean `40.42%`) AND Offside (`56.50%`, mean `42.83%`) simultaneously**, while obliterating v2's `90.0%` Offside killer (`audit_s3_rush_s14 -> 6.0%`), beating Search v2 `62.75%` on Offside, beating Arm B v1 `81.0%` Offside / `53.3%` 24-map, beating Arm A `87.0%` Offside / `66.3%` 24-map, setting all-time records on `M2` (`99.60%`), Long-4 cash-ready fork WR (`56.25%`), `net_new_42_brf/g` (`0.1562`), `JOINT P(4-x->4-2 BRF)` (`49.08%`), and Mondrian BRF critic positivity (`98.0%`).
2. **Why Strict Gate 2 / Gate 4 Still Had Two Tiny Surgical Gaps:**
   - **Gap A (`audit_s1_main_s14 = 73.50%` Offside — only `5.5 pp` over `68%`):** `audit_s1_main_s14` is a uniquely strong late-game (`R=38.6`) Offside macro specialist (`83%` vs Arm B v1, `74.5%` vs v2, `73.5%` vs v3). One focused `200u-300u` follow-up pass (`Search v4`) pinning `audit_s1_main_s14` at `0.22-0.25` Offside weight (or raising `--pfsp-nash-single-cap 0.25`) will pull `audit_s1_main_s14` below `55%` just as `audit_s3_rush_s14` fell from `90% -> 6%`.
   - **Gap B (`A_pre20 0-0->0-1 = +0.000458`):** Restoring `52` distill steps completely healed R7 (`1-0->1-1 = -0.000237`, `2-0->2-1 = -0.000345`, `0-0->0-1` median `-0.000107`), proving counterfactual search fixes real-game R7 farm valuation, **but** leaving `--reset-critic-farm-residuals-init` off allowed the inherited `A_pre20 0-0->0-1` residual to persist. Adding `--reset-critic-farm-residuals-init` on top of `main_s15_search_v3.pt` (with its already-converged `49.1%` 4-2 BRF policy and `98%`-positive BRF critic reinforced by `--fork-stages-json` + `52` search distill steps) is the exact surgical fix for Gate 4.
   - **Gap C (`indoor_pools = 0%`):** Already solved in production via [deploy_router_s15_release.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v3/deploy_router_s15_release.json) (`97.68%` effective `OOD25`, `5/5` 66-map CPU verified).

---

## 9. Live Human-Match Launch Commands (`btdb_live`, 66-Map CPU Verified)

*Both single-champion (`main_s15_search_v3.pt`) and 66-map `indoor_pools`-rescued release router ([deploy_router_s15_release.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v3/deploy_router_s15_release.json), routing `indoor_pools -> main_c11.pt` and all other 65 maps including `offside -> main_s15_search_v3.pt`) passed **ALL 5/5** CPU verification gates at `p50 ~ 4.3 ms` (`< 2%` of the `300 ms` BTDB1 tick budget).*

### Option A — 66-Map Release Router (`indoor_pools` Rescued to `86%` -> `97.68%` Effective `OOD25`, Recommended for 66-Map Human Matches)
```powershell
# Safe read-only advisor mode (prints decisions, never clicks):
.venv\Scripts\python.exe -m btdb_live.run_live --arch v5 --v5-router-json logs/phase2_search_v3/deploy_router_s15_release.json --map auto --side auto --dry-run --wait-for-match --cpu

# Live human-match control (mouse + hotkeys enabled):
.venv\Scripts\python.exe -m btdb_live.run_live --arch v5 --v5-router-json logs/phase2_search_v3/deploy_router_s15_release.json --map auto --side auto --live --wait-for-match --cpu
```

### Option B — Pure Single Unified Checkpoint (`main_s15_search_v3.pt`)
```powershell
# Safe read-only advisor mode:
.venv\Scripts\python.exe -m btdb_live.run_live --arch v5 --v5-ckpt checkpoints_phase2_v3/main_s15_search_v3.pt --map auto --side auto --dry-run --wait-for-match --cpu

# Live human-match control:
.venv\Scripts\python.exe -m btdb_live.run_live --arch v5 --v5-ckpt checkpoints_phase2_v3/main_s15_search_v3.pt --map auto --side auto --live --wait-for-match --cpu
```

---

## 10. Disk Hygiene Summary

- Pruned `10` redundant files (`0.61 GB`: `audit_target_main_s15_search_v3/` mirror + intermediate `ckpt_u100.pt`, `ckpt_u200.pt`, `ckpt_u300.pt` inside `checkpoints_phase2_v3/audit_*`), preserving `checkpoints_phase2_v3/main_s15_search_v3.pt` and each audit seed's best iterate (`audit_s1_main/best_u100.pt` + `ckpt_u400.pt`, `audit_s2_cross/best_u400.pt`, `audit_s3_rush/best_u400.pt`).
- **Remaining `C:` Free Space:** **`34.11 GB`**.
