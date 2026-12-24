# R13 Grouped Zebra Sim-Parity & Defense Audit (`cneryx/btdneryx` @ `e3072ce`)

- **Timestamp (UTC):** `2026-12-24`
- **Git Rev:** `e3072ce` (READ-ONLY on `crates/btdb-sim/`, `crates/btdb-py/`, `data/*.toml`)
- **Verified `sim_hash`:** `c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228` (unchanged)
- **Audit Script:** [audit_r13_zebra_parity.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/audit_r13_zebra_parity.py)
- **Raw Data:** [audit_report.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r13_sim_audit/audit_report.json) / [audit_raw.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/r13_sim_audit/audit_raw.json)

---

## Executive Verdict

**The `400-0-0` R13 Grouped Zebra loss was caused ~100% by scripted defense bugs in `DFAReferenceController` ([test_dfa_feasibility.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/test_dfa_feasibility.py)), NOT by a P0 sim-parity bug.**

1. **Zero P0 sim-parity bugs found.** R1–R13 economy, round pacing (`R12 @ 205.3s`, `R13 @ 222.5s`, `37` eco ticks), 5-slot FIFO send queue, `0-0` Farm (`$1,100` / `$120/r` / `80%` sell), Tower Boost (`+80%`, `12s`, `40s` CD), Bloon Boost (`+20%` on newly spawned sent bloons, `12s`, `40s` CD), `2-3` Trip Dart, `4-2` Juggernaut, and `1-3` ODS Ace all match authentic BTDB1 Mobile/Steam v6.24 Boosts-Only.
2. **Confirmed Sim-Parity Discrepancies (1× P1, 4× P2 — none caused the R13 loss):**
   - **P1 (`SIM-01`)** [data/towers.toml:71](file:///C:/Users/Chris/.t3/projects/btdneryx/data/towers.toml#L71): `smfc_duration_s = 11.0` (pre-v6.22) instead of `15.0s` (buffed in BTDB1 v6.22; v6.23 reduced targets `10 -> 7`). Unused in the 400-0-0 losses (`ActSMFC = 0.00`).
   - **P2 (`SIM-02`)** [data/towers.toml:84-86](file:///C:/Users/Chris/.t3/projects/btdneryx/data/towers.toml#L84-L86), [state.rs:2850-2860](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/state.rs#L2850-L2860): Plantation cost is `$1,400` (authentic v3.1+ is `$1,500`), Long Life is `$500` (authentic is `$250`), and `x-3` Monkey Bank lacks its `+$30/r` eco bonus.
   - **P2 (`SIM-03`)** [data/towers.toml:25](file:///C:/Users/Chris/.t3/projects/btdneryx/data/towers.toml#L25), [state.rs:886-937](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/state.rs#L886-L937): `spikes_cooldown_s = 0.0` and missing v6.5+ `4.0s` global cross-power cooldown.
   - **P2 (`SIM-04`)** [data/sends.toml:154-187](file:///C:/Users/Chris/.t3/projects/btdneryx/data/sends.toml#L154-L187): `GroupedZebras` unlocks at `R13` instead of `R11` (delays rusher by 2 rounds); plain `$550` `GroupedRainbows` omitted from the 23-send list.
   - **P2 (`SIM-05`)** [state.rs:2736-2756](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/state.rs#L2736-L2756): `RoadSpikePile` passes `consumed * (1 + ceramic_bonus + moab_bonus)` as base damage, allowing Spike Factory bonus damage to cascade into children (zero impact on Red Hot Spikes or DFA).
3. **Why `DFAReferenceController` actually died `400-0-0`:**
   - Dumped **60/60 Red Hot Spikes on R4** (all 3 spikes within ~4.8s at 150 HP) due to `sent["rbe_75"] >= 10.0` ([test_dfa_feasibility.py:657-662](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/test_dfa_feasibility.py#L657-L662)).
   - Burned **59/60 Tower Boosts on R6–R12 spaced eco** due to `sent["rbe_55"] >= 18.0` ([test_dfa_feasibility.py:665-674](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/test_dfa_feasibility.py#L665-L674)), arriving at R13 with `0.05` TBs, `0.00` Spikes, and `71.1` HP.
   - At R13 death, `DFAReferenceController` was **`+$8,389` ahead in net worth** (`$13,754` vs Exploiter's `$5,365`), holding **`$5,772` in unsold Farms** + `$694`–`$1,556` cash, and took **~1 action during the entire R13 rush** (`SetTargetFirst`) because its panic-sell logic ignores layer-8 Zebras (`smfc_sent_threat` checks layer ≥ 9) and explicitly refuses to sell Plantations for Jugg #2 / ODS / SMFC ([test_dfa_feasibility.py:610-621, 725-731, 820](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/test_dfa_feasibility.py#L725-L731)).
4. **Counterfactual & `v4_macro_v1` Proof (inside exact frozen `btdb-sim`):**
   - Replaying the **exact 20 R13 Boosted Grouped Zebra rushes** (`96001..96020`):
     - `2× 4-2 Jugg + 1-3 ODS + Trip Darts + 1 TB`: **`20/20 (100.0%)` survive** (avg `66.1 / 71.1` HP!).
     - Even with **0 TB & 0 Spikes** at R13 start, selling Farms for `2× 4-2 Jugg + 1-3 ODS + Trip Darts`: **`12/20 (60.0%)` survive**.
     - `SMFC (full sell) + 1 TB` and `2× 4-2 Jugg + 4× Trip Darts + 1 TB`: **`16/20 (80.0%)` survive** each.
   - Closed-loop R1–End live `exp_vs_dfa_ref` vs a 15-line fixed `DFAReferenceController`: flips `20-0` Exploiter to **`17-3 (85.0% WR)` DFA** (exploiter dies to R16–R18 AI after selling all Farms).
   - Cross-check vs `v4_macro_v1` (100 mirrored games, seeds `96001..96050`): **`exp_vs_dfa_ref` loses `0-0-100` (`0.0%` WR)** — `v4_macro_v1` kills the zero-Lead-defense exploiter at R10–R13 (`R10: 6, R11: 91, R12: 2, R13: 1`).

**Recommendation:** **Keep `sim_hash` frozen** (`c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228`), fix the 4 scripted bugs in `DFAReferenceController` (`scripts/test_dfa_feasibility.py`), and **proceed directly to Step 2a/2b**. Defer `SIM-01`..`SIM-05` to the next planned `SIM_PHYSICS_VERSION` bump.

---

## Part 1 — Code & Config Sim-Parity Audit (vs BTDB1 v6.24 Boosts-Only)

| ID | Sev | Area | Location | Sim Value | Authentic BTDB1 v6.24 | Caused R13 Loss? |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: |
| `SIM-01` | **P1** | SMFC ability duration | [towers.toml:71](file:///C:/Users/Chris/.t3/projects/btdneryx/data/towers.toml#L71) | `11.0s` (v4.1 value) | `15.0s` (buffed in v6.22; v6.23 targets `10 -> 7`) | No (`ActSMFC=0`) |
| `SIM-02` | **P2** | Farm upgrade costs & Bank eco | [towers.toml:84-86](file:///C:/Users/Chris/.t3/projects/btdneryx/data/towers.toml#L84-L86), [state.rs:2850-2860](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/state.rs#L2850-L2860) | Plantation `$1400`, Long Life `$500`, Bank `+$0/r` eco | Plantation `$1500` (v3.1), Long Life `$250` (v3.1), Bank `+$30/r` eco (v3.6) | No (slightly helps farmer) |
| `SIM-03` | **P2** | Missing 4s global power CD / spikes CD | [towers.toml:25](file:///C:/Users/Chris/.t3/projects/btdneryx/data/towers.toml#L25), [state.rs:886-937](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/state.rs#L886-L937) | `spikes_cooldown_s = 0.0`, no cross-power CD | `4.0s` global minimal CD on all powers incl. Red Hot Spikes (v6.5+) | No (DFA R4 bug) |
| `SIM-04` | **P2** | GroupedZebras unlock & send roster | [sends.toml:154-187](file:///C:/Users/Chris/.t3/projects/btdneryx/data/sends.toml#L154-L187) | `GroupedZebras` `unlock_round=13`; no plain `$550` Rainbows | `GroupedZebras` (`$220/+6`) unlocks R11; plain `$550` Rainbows R13 | No (delays rusher) |
| `SIM-05` | **P2** | `RoadSpikePile` bonus damage cascade | [state.rs:2736-2756](file:///C:/Users/Chris/.t3/projects/btdneryx/crates/btdb-sim/src/state.rs#L2736-L2756) | `per_spike` bonuses passed as base `damage` | Ceramic/MOAB bonus should not cascade to children | No (Spactory only) |

### R1–R13 Economy Authenticity Math (20-Game Empirical Mean)
- **Round Timing (Offside):** R1=`0.0s`, R2=`22.5s`, R4=`54.1s`, R6=`100.8s`, R8=`137.1s`, R10=`171.6s`, R12=`205.3s` (vs live BTDB1 v6.24 `~202s`), **R13=`222.5s`** (`37` eco ticks at `6.0s`).
- **Send-Queue Capacity:** Exploiter's R2–R12 sends (`29.8 SpcPink`, `16.9 SpcBlack`, `21.5 SpcWhite`, `5.3 SpcLead`, `6.5 SpcBlue`, `2.5 GrpPink`, `1.7 GrpYellow`, `1.2 GrpWhite`, `1.1 GrpRed`) consume **`172.1s`** of FIFO queue time out of `200.0s` of R2–R12 elapsed time — well within the 5-slot FIFO cap.
- **Cash Budget:** `$650` start + `37` eco ticks (`~325` avg eco ≈ `$12,000`) + `993` natural pops + `~5` rounds of `0-0` Farm bunches (`~$1,700`) − `20%` Farm sellback loss (`~$1,030`) − `$5,350` R2–R12 sends − `~$1,890` Darts (`6×0-0, 1×0-1, 1×0-3`) = **`$5,627` cash (`$7,518` NW)** at `R13_start`. That easily pays for `15.35 × $220 = $3,377` of R13 Grouped Zebras (`12.5s / 0.95s ≈ 13.2` sets spawned + queue) with **`$3,546` cash left over**.
- **Relative Economy:** `DFAReferenceController` had **`$12,691` NW** at `R13_start` (**`+$5,173` richer** than Exploiter). The sim is NOT giving the rusher free/inflated money.

---

## Part 2 — Forensic Trace, Counterfactual Survival & `v4_macro_v1` Cross-Check

### 2.1 Forensic Checkpoint Averages (`exp_vs_dfa_ref` vs `DFAReferenceController`, 20 games, seeds `96001..96020`)

| Checkpoint | Avg Time | EXP Cash | EXP Eco | EXP NW | EXP Farms SV | EXP Sent `$` | DFA Lives | DFA Cash | DFA Farms SV | DFA NW | DFA TB Left (Act%) | DFA Spikes Left |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `R8_start` | 137.1s | $1,540 | 331 | $4,803 | $1,692 | $2,006 | 98.6 | $823 | $3,520 | $6,667 | 2.05 (0%) | **0.00** |
| `R10_start` | 171.6s | $3,763 | 382 | $5,654 | $0 | $3,479 | 87.0 | $525 | $3,520 | $8,891 | 1.10 (45%) | **0.00** |
| `R12_start` | 205.3s | $4,948 | 428 | $6,839 | $0 | $4,716 | 71.5 | $410 | $5,308 | $11,272 | 0.20 (60%) | **0.00** |
| `R13_start` | 222.5s | $5,627 | 452 | $7,518 | $0 | $5,350 | 71.1 | $716 | $5,772 | $12,691 | **0.05** (10%) | **0.00** |
| `first_zebra` | 225.1s | $5,197 | 470 | $7,088 | $0 | $6,032 | 71.1 | $852 | $5,772 | $12,902 | **0.00** (10%) | **0.00** |
| `R13_first_BB` | 230.7s | $4,056 | 515 | $5,921 | $0 | $7,679 | 65.6 | $1,274 | $5,768 | $13,495 | **0.00** (5%) | **0.00** |
| `pre_death` | 235.0s | $3,546 | 541 | $5,365 | $0 | $8,638 | 9.2 | $694 | **$5,772** | **$13,754** | **0.00** (5%) | **0.00** |

- **Game 0 (`seed 96001`) Trace:**
  - **Spikes burned:** `R4 @ 60.0s, 62.1s, 64.8s` (all 3 at 150 HP). Across all 20 games: **60/60 spikes dumped on R4**.
  - **Tower Boosts burned:** `R6 @ 117.3s (103 HP), R9 @ 163.8s (98 HP), R11 @ 204.0s (87 HP)`. Across all 20 games: **59/60 TBs burned on R6–R12** (`{6:12, 7:7, 8:7, 9:12, 10:2, 11:16, 12:3, 13:1}`).
  - **Board at `pre_death` (`t=233.1s`, R13):** `DFA` holds `{'1-0': 1, '2-0': 2}` Farms (`$5,840` sell value!), `$1,556` cash, `3× 2-3` Trip Darts, `1× 3-0` Spult, `1× 4-2` Jugg, `0` Aces, `0` TBs, and executed literally **1 action** on R13 (`SetTargetFirst(6)`).

### 2.2 Counterfactual R13 Defense Survival Test (Exact 20 Rushes Replayed Inside `btdb-sim`)

| Counterfactual Variant | Starting State | Survived / 20 | Survival % | Avg HP (if survived) | Min HP |
| :--- | :--- | :---: | ---: | ---: | ---: |
| `baseline` (`DFAReferenceController`) | Exact `R13_start` (`0.05` TB, `71.1` HP) | 0 / 20 | 0.0% | 0.0 | 0 |
| `2jugg_4trip_tb` | Exact `R13_start` (`0.05` TB, `71.1` HP) | 2 / 20 | 10.0% | 1.5 | 1 |
| `smfc_full_sell` | Exact `R13_start` (`0.05` TB, `71.1` HP) | 6 / 20 | 30.0% | 64.5 | 43 |
| `2jugg_ods_trips_tb` | Exact `R13_start` (`0.05` TB, `71.1` HP) | **12 / 20** | **60.0%** | **60.2** | 1 |
| `smfc_full_sell__with1TB` | `R13_start` + `1` saved TB (`71.1` HP) | **16 / 20** | **80.0%** | **55.4** | 1 |
| `2jugg_4trip_tb__with1TB` | `R13_start` + `1` saved TB (`71.1` HP) | **16 / 20** | **80.0%** | **56.2** | 11 |
| `2jugg_ods_trips_tb__with1TB` | `R13_start` + `1` saved TB (`71.1` HP) | **20 / 20** | **100.0%** | **66.1** | 1 |
| **Closed-loop R1–End `FullFixedDFA`** | Live adaptive `exp_vs_dfa_ref` from R1 | **17 / 20 Wins** | **85.0% WR** | — | — |

### 2.3 Cross-Check: `exp_vs_dfa_ref` vs `v4_macro_v1` (100 Mirrored Games, `T=1.0/stoch`, seeds `96001..96050`)

- **Score:** `exp_vs_dfa_ref` **`0-0-100`** `v4_macro_v1` (`0.0%` WR for `exp_vs_dfa_ref`; `0/50` P0, `0/50` P1).
- **`v4_macro_v1` win-round histogram:** `{10: 6, 11: 91, 12: 2, 13: 1}` (`100.0%` survival past R14).
- **Diagnosis:** `exp_vs_dfa_ref` overfitted to greedy-greeding against a zero-send scripted controller (keeping `6×0-0 + 1×0-1 + 1×0-3` Darts with **zero Lead popping**), so `v4_macro_v1` punished it immediately on R10–R11 with Spaced Leads in `97/100` games.
