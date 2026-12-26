# R11 Phase 3 Report — Multi-Basin Multi-Map QRE-PSRO (Gen 1–2)

## Executive Summary & Release Verdict

- **Overall Verdict:** **MAJOR SINGLE-POLICY & GENERALIZATION BREAKTHROUGH; EXPLOITABILITY & DEPLOY-MIXTURE GATES FAIL (NO-RELEASE FOR CURRENT MIXTURE; PROMOTE `v5_psro_g1_s1` & `v5_psro_g2_s2` INTO GEN 3+ PSRO).**
- **Run Provenance:** `sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` (Offside eval) | `72aac5446c8d76947a61b6dc4bae102f7d0419497e247f7985ddb7f425a44880` (24-map train pool) | `SIM_PHYSICS_VERSION = btdb-sim-v2026.5-parity` | `V5_MASK_VERSION = v5-mask-2026.5-tgt1.5s-ace2s-24sends` | `search_every = 0` (strict) | Zero NaNs/crashes across all 8 runs (`4` mains × `1,000` upd + `4` exploiters × `650` upd).
- **Pre-Flight Fix Applied:** Patched `_init_population` in `scripts/run_nash_psro.py` to deduplicate `--init-ckpt` against `--seed-pool-dir` by `sha256` (preventing `v3_s1_u300.pt` / `ckpt_u300.pt` duplicate entry). Verified via `--dry-run` + 2-update live GPU smoke test (`1103`-dim `v5_randlock_anchor.pt` auto-padded cleanly with `0.0`).
- **Four Genuine Breakthroughs (Gen 1–2 Multi-Basin Multi-Map Mains vs `v3_s1_u300` Baseline):**
  1. **Zero-Leakage Part A4 OOD9 (`900`g, 9 strictly held-out maps):** `v5_psro_g2_s2` reached **`78.44%`** `[75.64%, 81.01%]` (`706-0-194`) — **+12.61 pp** over `v3_s1_u300` (`65.83%`) and **+33.11 pp** over Gen 4 `g4_s1` (`45.33%`). `v5_psro_g1_s1` (`75.22%`) and `v5_psro_g2_s1` (`74.28%`) also surpassed `74%`.
  2. **Strictly Held-Out V4 Champions (`400`g mirrored each):** `v5_psro_g2_s2` achieved **`93.38%` mean** (`96.9%` vs `c3_t128_fork25`, `84.8%` vs `c3_post_e2_cross_t128`, `98.5%` vs `s1_stage2_unlocked`, **`100.0%`** `400-0-0` vs `baked_W`) — **+20.50 pp** over `v3_s1_u300` (`72.88%`). Every Gen 1–2 main exceeded **`90.0%` mean** (`90.04%–93.38%`) and `100.0%` vs `baked_W`.
  3. **Offside 10-Bot Gauntlet (`2,000`g) & `DfaReferenceBot` (`mode=26`, `seat=P0`):** `v5_psro_g1_s1` hit **`99.20%`** `[98.70%, 99.51%]` (`1983-2-15`, worst bot `97.2%`) and **`100.00%`** (`400-0-0` Offside, `100-0-0` `concrete_alley`, `100-0-0` `water_hazard`, `97-0-3` held-out `battle_park`). `v5_psro_g2_s2` hit **`98.22%`** 10-bot and **`100.00%`** (`400-0-0`) Offside `DfaRef` (`97.0%` held-out `battle_park`).
  4. **Held-Out R16–R28 Late-Game Forks (`400`g mirrored each):** `v5_psro_g1_s1` jumped **+30.88 pp** vs V4 `c3_t256_fork25` (`33.50% -> 64.38%` `[59.38%, 69.13%]`) and **+22.37 pp** vs `v5_randlock_anchor` (`25.75% -> 48.12%` `[43.50%, 52.88%]`, statistical parity with the late-game specialist).
- **Three Brutally Honest Failures Blocking Release:**
  1. **Exploitability Gate FAILED (`97.92%–99.67%` vs `<= 65%` / `<= 68%` gate):** At both Gen 1 post-main (`eff_support = 1.013`, `99.37%` on `g1_s1`) and Gen 2 post-main (`eff_support = 1.007`, `99.65%` on `g2_s2`), the newest main strictly dominated all predecessors (`81.8%–100.0%`), collapsing post-main QRE onto a single stationary policy that fresh `85.2M` exploiters crushed. The first genuine multi-strategy non-transitive cycle (**`eff_support = 3.955`** across 7 neural members) emerged only **after** Gen 2 exploiters were admitted (`payoff_gen2_end.json`) and has not yet been attack-tested by a Gen 3 exploiter.
  2. **Unregularized `--mode 0` Exploiters Pollute the Deploy QRE Mixture:** Pure-RL exploiters receive **`77.47%`** of Gen 2 End neural QRE mass (`exp_g2_cross=43.66%`, `exp_g1_self=13.02%`, `exp_g2_self=11.28%`, `exp_g1_cross=9.51%`), yet `exp_g2_self` collapsed to **`18.30%`** on the 10-bot gauntlet (`0.5%` vs `GreedyBot`) and **`27.11%`** on OOD9, and `exp_g2_cross` dropped to **`58.75%`** vs `DfaRef` and **`54.11%`** on OOD9. Consequently, the weighted Deploy QRE degrades to `54.79%` OOD9 and `81.38%` 10-bot (vs `78.44%` / `98.22%` for `g2_s2` and `75.22%` / `99.20%` for `g1_s1`).
  3. **Zero R1 Farming & Low GZ Usage:** Across all Gen 1–2 mains and exploiters, `Max 2-0+ = 0.00`, `UpgFarmP1 = 0.00`, `Farm% = 0.0%–1.5%`, and held-out fork `GZ/g = 0.04–0.22` (vs `SMFC/g = 2.06–4.33`).

---

## Strict In-Pool vs. Held-Out Partition

| Category | In-Pool (Seen During Training / PSRO Matrix) | Strictly Held-Out (Zero Training Exposure) |
| :--- | :--- | :--- |
| **Maps** | `offside` (`18/24`), `battle_sands`, `water_hazard`, `roadblock`, `concrete_alley`, `lily_pads`, `interchange` (`1/24` each) | **`battle_park`** + **Part A4 OOD9** (`indoor_pools`, `off_piste`, `zen_garden`, `mountain_pass`, `hydro_dam`, `shipwreck`, `yin_yang`, `battle_river`, `bloon_circles`) |
| **Opponents** | Seed V5 anchors (`v3_s1_u300`, `v5_randlock_anchor`, `g4_s1`, `g4_s2`, `exp_g4_self`), Gen 1–2 PSRO members, `dfa_ref` + `mode=27` bots (`ProFarm`, `FarmAllOut`, `Grandmaster`, `NFM`, `HFI`), V4 sparring (`c3_t256_fork25`, `exp_macro`, `v4_macro_v1`, `s2_stage2_unlocked`, `exp_v4_vs_v5_3c`) | **V4 Champions:** `c3_t128_fork25`, `c3_post_e2_cross_t128`, `s1_stage2_unlocked`, **`baked_W` canary**; **Bots:** `GreedyBot`, `NFI`, `TFW`, `CBM`, `NIV`; **Forks:** `offside_v2026_4_r16_28_eval.btdbarch` |

---

## Dimension 1 — Dual-View QRE Evolution & Deployable Neural-Only Mixture Exploitability (In-Pool Offside H2H)

### Dual-View Equilibrium Audit (`dfa_ref` Included in `train_meta`, Strictly Excluded from `deploy_qre` & Step 3 Exploiters)

| Stage | `train_meta` QRE (`eff_supp`, top weights) | `deploy_qre` Neural-Only (`eff_supp`, top weights) | `dfa_ref` Weight (`train_meta` / `deploy_qre`) |
| :--- | :--- | :--- | :---: |
| **Gen 1 Pre** (`pop=6`) | `1.001` (`v3_s1_u300=99.96%`) | `1.001` (`v3_s1_u300=99.96%`) | `0.01%` / **Excluded** |
| **Gen 1 Post-Main** (`pop=8`) | `1.013` (`g1_s1=99.37%`, `g1_s2=0.61%`) | `1.013` (`g1_s1=99.37%`, `g1_s2=0.61%`) | `0.00%` / **Excluded** |
| **Gen 1 End** (`pop=10`) | `1.182` (`exp_g1_cross=91.61%`, `g1_s2=7.91%`, `dfa_ref=0.38%`) | `1.169` (`exp_g1_cross=92.16%`, `g1_s2=7.74%`) | `0.38%` / **Excluded** |
| **Gen 2 Post-Main** (`pop=12`) | `1.007` (`g2_s2=99.64%`, `g2_s1=0.17%`) | `1.007` (`g2_s2=99.65%`, `g2_s1=0.17%`) | `0.00%` / **Excluded** |
| **Gen 2 End** (`pop=14`) | `3.964` (`exp_g2_cross=43.59%`, `g1_s1=14.03%`, `exp_g1_self=13.02%`, `exp_g2_self=11.29%`, `exp_g1_cross=9.50%`, `g1_s2=5.54%`, `g2_s2=2.81%`) | **`3.955`** (`exp_g2_cross=43.66%`, `g1_s1=14.03%`, `exp_g1_self=13.02%`, `exp_g2_self=11.28%`, `exp_g1_cross=9.51%`, `g1_s2=5.56%`, `g2_s2=2.80%`) | `0.00%` / **Excluded** |

- **Exact Nash LP at Gen 2 End (`simplex_lp`, `expl = 0.000000`):** 5-strategy non-transitive cycle (`exp_g2_cross = 55.24%`, `exp_g1_self = 23.56%`, `v5_psro_g1_s2 = 11.21%`, `exp_g2_self = 8.07%`, `v5_psro_g1_s1 = 1.92%`).
- **Distinct Seed Inits Verified:** Gen 1 (`s1=v3_s1_u300`, `s2=exp_g4_self`); Gen 2 (`s1=v5_psro_g1_s2`, `s2=exp_g1_cross`).

### Fresh `85.2M`-Transition Exploiters vs Post-Main Neural-Only QRE Mixture (`400`g Mirrored per Member)

*(95% CI computed analytically via weighted binomial variance across `N=400` mirrored evals per member; `scorecard.json` reported `n/a` because per-seed arrays are not serialized in pair JSONs.)*

| Gen | Exploiter | Init Basin (Strictly Earlier Gen for `cross`) | Target `eff_supp` | Weighted Mix WR% [95% CI] | Primary Target Cell (`W-D-L`, WR%) | Worst Pool Member (`W-D-L`, WR%) | `upd_to_90%` | Healthy | Gate (`<=65%` / `<=68%`) | Admitted |
| :---: | :--- | :--- | ---: | :---: | :--- | :--- | ---: | :---: | :---: | :---: |
| **1** | `exp_g1_self` | `v5_psro_g1_s1` | `1.013` | **`98.99%`** `[98.09, 99.90]` | `g1_s1` (`396-1-3`, `99.12%`) | `g1_s2` (`309-1-90`, `77.38%`) | `1` | `True` | **FAIL** | `True` |
| **1** | `exp_g1_cross` | `v3_s1_u300` | `1.013` | **`99.52%`** `[99.04, 100.0]` | `g1_s1` (`399-0-1`, `99.75%`) | `g1_s2` (`249-1-150`, `62.38%`) | `180` | `True` | **FAIL** | `True` |
| **2** | `exp_g2_self` | `v5_psro_g2_s1` | `1.007` | **`97.92%`** `[96.55, 99.29]` | `g2_s2` (`392-0-8`, `98.00%`) | `g1_s1` (`18-0-382`, `4.50%`) | `320` | `True` | **FAIL** | `True` |
| **2** | `exp_g2_cross` | `exp_g1_self` | `1.007` | **`99.67%`** `[99.18, 100.0]` | `g2_s2` (`399-0-1`, `99.75%`) | `g1_s2` (`125-1-274`, `31.38%`) | `60` | `True` | **FAIL** | `True` |

### Key Offside H2H Submatrix (`400`g Mirrored/Pair, Row WR% vs Col; Full 14×14 in `logs/r11_qre_psro/payoff_gen2_end.json`)

| Row \ Col | `v3_s1` | `dfa_ref` | `g1_s1` | `g1_s2` | `exp_g1_s` | `exp_g1_c` | `g2_s1` | `g2_s2` | `exp_g2_s` | `exp_g2_c` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v3_s1_u300` | — | `98.5%` | `0.2%` | `6.0%` | `9.2%` | `14.0%` | `25.6%` | `6.4%` | `57.5%` | `19.8%` |
| `v5_psro_g1_s1` | **`99.8%`** | **`99.8%`** | — | `75.5%` | `0.9%` | `0.2%` | `88.5%` | `12.0%` | **`95.5%`** | **`59.1%`** |
| `v5_psro_g1_s2` | `94.0%` | `99.0%` | `24.5%` | — | `22.6%` | `37.6%` | `65.8%` | `0.2%` | `8.5%` | **`68.6%`** |
| `exp_g1_self` | `90.8%` | `94.2%` | `99.1%` | `77.4%` | — | `1.0%` | `33.8%` | `14.5%` | `18.2%` | `47.4%` |
| `exp_g1_cross` | `86.0%` | `74.5%` | `99.8%` | `62.4%` | `99.0%` | — | `6.9%` | `0.5%` | `0.0%` | `25.9%` |
| `v5_psro_g2_s1` | `74.4%` | `99.2%` | `11.5%` | `34.2%` | `66.2%` | `93.1%` | — | `18.2%` | `7.0%` | `3.5%` |
| `v5_psro_g2_s2` | **`93.6%`** | **`100.0%`** | **`88.0%`** | **`99.8%`** | **`85.5%`** | **`99.5%`** | **`81.8%`** | — | `2.0%` | `0.2%` |
| `exp_g2_self` | `42.5%` | `81.8%` | `4.5%` | `91.5%` | `81.8%` | `100.0%` | `93.0%` | `98.0%` | — | `29.6%` |
| `exp_g2_cross` | `80.2%` | `63.0%` | `40.9%` | `31.4%` | `52.6%` | `74.1%` | `96.5%` | `99.8%` | `70.4%` | — |

- **Non-Transitive Cycle Mechanics:** `v5_psro_g2_s2` beat every earlier policy `81.8%–100.0%`, yet both Gen 2 exploiters that beat `g2_s2` (`98.0%`, `99.8%`) lost back to Gen 1 mains (`g1_s1` beat `exp_g2_self` `95.5%` and `exp_g2_cross` `59.1%`; `g1_s2` beat `exp_g2_cross` `68.6%`).

---

## Dimension 2 — vs. R13+R18-Hardened Native Rust `DfaReferenceBot` (`mode=26`, `seat=P0`)

*Note: `offside`, `concrete_alley`, and `water_hazard` are **in-pool** maps; `battle_park` is **strictly held-out**. All evaluations run with explicit `seat=P0`, Wilson 95% CI, and `(W+0.5D)/N`.*

| Model (`deploy_qre` wt) | Offside (`400`g, In-Pool) `W-D-L` \| Score [95% CI] | Offside AvgR / R18+ / R20+ \| Farm% / Max20+ / UpgFP1 | `concrete_alley` (`100`g, In-Pool) | `water_hazard` (`100`g, In-Pool) | **`battle_park` (`100`g, HELD-OUT)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v3_s1_u300` (`0.03%`) | `396-0-4` \| `99.00%` `[97.5, 99.6]` | `14.0` / `0.2%` / `0.0%` \| `4.0%` / `0.01` / `0.04` | `96-0-4` (`96.0%`, R14.0) | `31-0-69` (`31.0%`, R14.0) | `89-0-11` (`89.0%` `[81.4, 93.8]`, R15.1) |
| **`v5_psro_g1_s1`** (`14.03%`) | **`400-0-0` \| `100.00%`** `[99.0, 100.0]` | `14.0` / `0.0%` / `0.0%` \| `0.0%` / `0.00` / `0.00` | **`100-0-0` (`100.0%`)** | **`100-0-0` (`100.0%`)** | **`97-0-3` (`97.0%` `[91.5, 99.0]`, R14.2)** |
| `v5_psro_g1_s2` (`5.56%`) | `394-1-5` \| `98.62%` `[96.9, 99.4]` | `13.3` / `0.2%` / `0.0%` \| `0.0%` / `0.00` / `0.00` | `92-0-8` (`92.0%`, R15.2) | `93-0-7` (`93.0%`, R15.2) | `95-0-5` (`95.0%` `[88.8, 97.8]`, R16.6) |
| `v5_psro_g2_s1` (`0.10%`) | `399-0-1` \| `99.75%` `[98.6, 100.0]` | `13.4` / `0.2%` / `0.0%` \| `0.0%` / `0.00` / `0.00` | `98-0-2` (`98.0%`, R15.6) | `97-0-3` (`97.0%`, R15.5) | `92-0-8` (`92.0%` `[85.0, 95.9]`, R17.7) |
| **`v5_psro_g2_s2`** (`2.80%`) | **`400-0-0` \| `100.00%`** `[99.0, 100.0]` | `13.9` / `0.0%` / `0.0%` \| `0.8%` / `0.00` / `0.00` | **`100-0-0` (`100.0%`)** | **`98-0-2` (`98.0%`)** | **`97-0-3` (`97.0%` `[91.5, 99.0]`, R14.2)** |
| `exp_g1_self` (`13.02%`) | `386-0-14` \| `96.50%` `[94.2, 97.9]` | `13.8` / `0.0%` / `0.0%` \| `1.5%` / `0.00` / `0.00` | `84-0-16` (`84.0%`, R15.4) | `83-0-17` (`83.0%`, R14.4) | `96-0-4` (`96.0%` `[90.2, 98.4]`, R17.7) |
| `exp_g1_cross` (`9.51%`) | `310-0-90` \| `77.50%` `[73.2, 81.3]` | `14.1` / `0.2%` / `0.0%` \| `0.0%` / `0.00` / `0.00` | `87-0-13` (`87.0%`, R14.4) | `60-0-40` (`60.0%`, R14.1) | `70-0-30` (`70.0%` `[60.4, 78.1]`, R15.4) |
| `exp_g2_self` (`11.28%`) | `320-0-80` \| `80.00%` `[75.8, 83.6]` | `15.8` / `34.8%` / `3.8%` \| `0.0%` / `0.00` / `0.00` | `65-0-35` (`65.0%`, R18.2) | `68-0-32` (`68.0%`, R18.0) | `41-0-59` (`41.0%` `[31.9, 50.8]`, R22.3) |
| `exp_g2_cross` (`43.66%`) | `235-0-165` \| `58.75%` `[53.9, 63.5]` | `13.9` / `2.0%` / `0.5%` \| `0.0%` / `0.00` / `0.00` | `58-0-42` (`58.0%`, R14.6) | `37-0-63` (`37.0%`, R14.4) | `51-0-49` (`51.0%` `[41.4, 60.6]`, R19.5) |
| **Deploy-QRE Weighted** | **`77.06%`** (Offside weighted) | — | — | — | — |

---

## Dimension 3 — Zero-Leakage 9 Strictly Held-Out Part A4 OOD Maps (`900`g/Model)

*Protocol: `50`g/map × `2` newly-fixed bots (`Grandmaster` mode 21 + `ProFarm` mode 5) = `900`g/model across all 9 Part A4 maps (ZERO overlap with the 24-map training pool). Reference baselines: Gen 4 `g4_s1 = 45.33%`, `v3_s1_u300 = 65.83%`.*

| Model | `Grandmaster` (`450`g) `W-D-L` \| Score [95% CI] | `ProFarm` (`450`g) `W-D-L` \| Score [95% CI] | **Combined OOD9 (`900`g)** `W-D-L` \| Score [95% CI] | Delta vs `v3_s1_u300` / `g4_s1` |
| :--- | :---: | :---: | :---: | :---: |
| `g4_s1` *(prior ref)* | — | — | `45.33%` | `-20.50 pp` / `0.00 pp` |
| `v3_s1_u300` *(baseline)* | `324-0-126` \| `72.00%` `[67.7, 76.0]` | `267-3-180` \| `59.67%` `[55.1, 64.1]` | `591-3-306` \| `65.83%` `[62.67, 68.86]` | `0.00 pp` / `+20.50 pp` |
| **`v5_psro_g2_s2`** | `356-0-94` \| **`79.11%`** `[75.1, 82.6]` | `350-0-100` \| **`77.78%`** `[73.7, 81.4]` | **`706-0-194` \| `78.44%`** `[75.64, 81.01]` | **`+12.61 pp` / `+33.11 pp`** |
| **`v5_psro_g1_s1`** | `358-2-90` \| **`79.78%`** `[75.8, 83.2]` | `317-2-131` \| `70.67%` `[66.3, 74.7]` | **`675-4-221` \| `75.22%`** `[72.30, 77.93]` | **`+9.39 pp` / `+29.89 pp`** |
| **`v5_psro_g2_s1`** | `337-0-113` \| `74.89%` `[70.7, 78.7]` | `331-1-118` \| `73.67%` `[69.4, 77.5]` | **`668-1-231` \| `74.28%`** `[71.32, 77.03]` | **`+8.45 pp` / `+28.95 pp`** |
| `exp_g1_self` | `274-1-175` \| `61.00%` `[56.4, 65.4]` | `284-3-163` \| `63.44%` `[58.9, 67.8]` | `558-4-338` \| `62.22%` `[59.01, 65.33]` | `-3.61 pp` / `+16.89 pp` |
| `v5_psro_g1_s2` | `246-1-203` \| `54.78%` `[50.2, 59.3]` | `274-0-176` \| `60.89%` `[56.3, 65.3]` | `520-1-379` \| `57.83%` `[54.58, 61.02]` | `-8.00 pp` / `+12.50 pp` |
| `exp_g2_cross` | `245-0-205` \| `54.44%` `[49.8, 59.0]` | `242-0-208` \| `53.78%` `[49.2, 58.3]` | `487-0-413` \| `54.11%` `[50.84, 57.34]` | `-11.72 pp` / `+8.78 pp` |
| `exp_g1_cross` | `186-0-264` \| `41.33%` `[36.9, 45.9]` | `187-1-262` \| `41.67%` `[37.2, 46.3]` | `373-1-526` \| `41.50%` `[38.32, 44.75]` | `-24.33 pp` / `-3.83 pp` |
| `exp_g2_self` | `92-0-358` \| `20.44%` `[17.0, 24.4]` | `152-0-298` \| `33.78%` `[29.6, 38.3]` | `244-0-656` \| `27.11%` `[24.31, 30.11]` | `-38.72 pp` / `-18.22 pp` |
| **Deploy-QRE Weighted** | — | — | **`54.79%`** *(dragged by exploiters)* | `-11.04 pp` / `+9.46 pp` |

### Per-Map OOD9 Breakdown (`GM% / PF%`)

| Strictly Held-Out OOD9 Map | `v3_s1_u300` | `v5_psro_g1_s1` | `v5_psro_g2_s1` | **`v5_psro_g2_s2`** | `exp_g2_cross` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `indoor_pools` | `94 / 76` | `98 / 88` | `90 / 78` | **`96 / 96`** | `98 / 90` |
| `off_piste` | `100 / 92` | **`100 / 100`** | **`100 / 100`** | `82 / 96` | `96 / 78` |
| `zen_garden` | `98 / 92` | `100 / 98` | **`100 / 100`** | `90 / 98` | `98 / 86` |
| `mountain_pass` | `84 / 79` | **`98 / 92`** | `88 / 96` | `82 / 90` | `58 / 86` |
| `hydro_dam` | `92 / 55` | **`99 / 82`** | `46 / 52` | **`100 / 78`** | `22 / 16` |
| `shipwreck` | `96 / 84` | `100 / 94` | **`100 / 100`** | **`100 / 100`** | `96 / 88` |
| `yin_yang` | `56 / 43` | `88 / 62` | `70 / 87` | **`88 / 98`** | `16 / 28` |
| `battle_river` | `28 / 16` | `35 / 16` | **`80 / 50`** | **`74 / 44`** | `4 / 2` |
| `bloon_circles` | `0 / 0` | `0 / 4` | `0 / 0` | `0 / 0` | `2 / 10` |

- Adding 25% OOD6 maps (`6/24` slots) generalized powerfully to 8 of 9 held-out maps (`yin_yang` jumped `50% -> 93%`, `battle_river` jumped `22% -> 65%`), with only `bloon_circles` (`0%–6%`) remaining unsolved due to its unique circular loop geometry.

---

## Dimension 4 — Held-Out R16–R28 Late-Game Forks (`400` Mirrored Games Each)

*Protocol: `200` stratified snaps from strictly held-out `data/fork_archives/offside_v2026_4_r16_28_eval.btdbarch` × 2 seats = `400` games per opponent, paired-seed bootstrap 95% CI.*

| Model | vs `v5_randlock_anchor` (V5) `W-D-L` \| Score [95% CI] | AvgR \| SMFC/g \| GZ/g | vs `c3_t256_fork25` (V4) `W-D-L` \| Score [95% CI] | AvgR \| SMFC/g \| GZ/g |
| :--- | :---: | :---: | :---: | :---: |
| `v3_s1_u300` *(baseline)* | `103-0-297` \| `25.75%` `[21.75, 30.00]` | `23.15` \| `1.83` \| `0.05` | `134-0-266` \| `33.50%` `[29.00, 38.00]` | `23.23` \| `1.82` \| `0.07` |
| **`v5_psro_g1_s1`** | **`192-1-207` \| `48.12%`** `[43.50, 52.88]` | `22.70` \| `2.07` \| `0.05` | **`257-1-142` \| `64.38%`** `[59.38, 69.13]` | `22.53` \| `1.75` \| `0.04` |
| **`v5_psro_g2_s1`** | `159-0-241` \| `39.75%` `[34.75, 45.00]` | `24.51` \| **`4.33`** \| `0.10` | **`248-0-152` \| `62.00%`** `[57.25, 66.75]` | `24.10` \| **`3.60`** \| `0.10` |
| `v5_psro_g1_s2` | `102-1-297` \| `25.62%` `[21.12, 30.25]` | `24.46` \| **`4.08`** \| `0.11` | `219-0-181` \| `54.75%` `[50.00, 59.50]` | `24.50` \| **`3.79`** \| `0.15` |
| `v5_psro_g2_s2` | `112-0-288` \| `28.00%` `[23.00, 33.25]` | `23.25` \| `2.06` \| `0.07` | `184-0-216` \| `46.00%` `[41.00, 51.01]` | `23.32` \| `1.83` \| `0.08` |
| `exp_g2_self` | `148-0-252` \| `37.00%` `[32.25, 41.75]` | `23.62` \| `2.73` \| `0.04` | `237-0-163` \| `59.25%` `[54.50, 64.00]` | `23.34` \| `2.34` \| `0.05` |
| `exp_g1_self` | `114-0-286` \| `28.50%` `[24.00, 33.25]` | `23.66` \| `2.17` \| `0.08` | `194-1-205` \| `48.62%` `[44.00, 53.50]` | `23.56` \| `2.33` \| `0.10` |
| `exp_g2_cross` | `119-0-281` \| `29.75%` `[25.00, 34.75]` | `24.78` \| `2.26` \| `0.10` | `177-1-222` \| `44.38%` `[39.62, 49.12]` | `23.98` \| `2.22` \| `0.11` |
| `exp_g1_cross` | `101-0-299` \| `25.25%` `[20.75, 29.75]` | `24.42` \| `1.89` \| `0.12` | `136-0-264` \| `34.00%` `[29.50, 39.00]` | `24.05` \| `1.69` \| `0.22` |
| **Deploy-QRE Weighted** | **`32.28%`** | — | **`49.06%`** | — |

- **`v5_psro_g1_s1`** restored late-game competitiveness (`64.38%` vs V4 `c3_t256_fork25`, `48.12%` vs `v5_randlock_anchor`) via `--fork-prob 0.15` + V4 sparring, while `g2_s2` regressed back to `46.00%` / `28.00%` as it inherited from `--mode 0` `exp_g1_cross` (which had no fork training). `GZ/g` remained low (`0.04–0.22/g`) across every checkpoint.

---

## Dimension 5 — Offside 10-Bot Gauntlet (`2,000`g) & Strictly Held-Out V4 Suite + `baked_W` Canary (`400`g Each)

### 5a. Offside 10-Bot Gauntlet (`200`g × 10 Newly-Fixed Bots = `2,000`g/Model)

| Model | Macro WR% [95% CI] | Total `W-D-L` | Worst Bot (WR%) | Best Bot (WR%) | AvgR | R18+% | R20+% | Max 2-0+ | UpgFP1 |
| :--- | :---: | :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `v3_s1_u300` | `93.50%` `[92.33, 94.50]` | `1869-2-129` | `FarmAllOut` (`89.2%`) | `NIV` (`99.0%`) | `11.9` | `0.3%` | `0.0%` | `0.01` | `0.03` |
| **`v5_psro_g1_s1`** | **`99.20%`** `[98.70, 99.51]` | **`1983-2-15`** | `NIV` (`97.2%`) | `NFM` (`100.0%`) | `15.1` | `34.2%` | `1.6%` | `0.00` | `0.00` |
| **`v5_psro_g1_s2`** | **`98.75%`** `[98.16, 99.15]` | `1975-0-25` | `CBM` (`91.5%`) | `ProFarm` (`100.0%`) | `11.9` | `0.0%` | `0.0%` | `0.00` | `0.00` |
| **`v5_psro_g2_s1`** | **`98.70%`** `[98.10, 99.11]` | `1974-0-26` | `CBM` (`96.0%`) | `ProFarm` (`100.0%`) | `11.9` | `0.1%` | `0.0%` | `0.00` | `0.00` |
| **`v5_psro_g2_s2`** | **`98.22%`** `[97.55, 98.72]` | `1964-1-35` | `TFW` (`91.2%`) | `Grandmaster` (`100.0%`) | `15.3` | `40.0%` | `0.6%` | `0.00` | `0.00` |
| `exp_g1_self` | `94.70%` `[93.63, 95.60]` | `1893-2-105` | `Grandmaster` (`78.2%`) | `NFM` (`100.0%`) | `15.4` | `35.2%` | `0.7%` | `0.00` | `0.00` |
| `exp_g2_cross` | `85.08%` `[83.45, 86.57]` | `1700-3-297` | `TFW` (`63.2%`) | `CBM` (`98.5%`) | `15.5` | `43.0%` | `2.6%` | `0.00` | `0.00` |
| `exp_g1_cross` | `79.40%` `[77.57, 81.12]` | `1588-0-412` | `NFM` (`48.0%`) | `CBM` (`95.5%`) | `12.4` | `2.6%` | `0.1%` | `0.00` | `0.00` |
| `exp_g2_self` | **`18.30%`** `[16.67, 20.05]` | `366-0-1634` | `GreedyBot` (`0.5%`) | `CBM` (`59.0%`) | `11.7` | `5.5%` | `3.5%` | `0.00` | `0.00` |
| **Deploy-QRE Weighted** | **`81.38%`** | — | — | — | — | — | — | — | — |

### 5b. Strictly Held-Out V4 Champions + `baked_W` Canary (`400`g Mirrored Each, Offside)

| Model | **3-HO V4 Mean** | vs `c3_t128_fork25` (`W-D-L`, [95% CI]) | vs `c3_post_e2_cross_t128` (`W-D-L`, [95% CI]) | vs `s1_stage2_unlocked` (`W-D-L`, [95% CI]) | vs **`baked_W` Canary** (`W-D-L`, [95% CI]) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| `v3_s1_u300` | `72.88%` | `66.6%` (`266-1-133`, `[61.9, 71.1]`) | `80.1%` (`320-1-79`, `[75.9, 83.7]`) | `71.9%` (`287-1-112`, `[67.3, 76.1]`) | `100.0%` (`400-0-0`, `[99.0, 100.0]`) |
| **`exp_g2_cross`** | **`94.04%`** | `87.4%` (`349-1-50`, `[83.8, 90.3]`) | **`97.5%`** (`390-0-10`, `[95.5, 98.6]`) | `97.2%` (`389-0-11`, `[95.1, 98.5]`) | `99.2%` (`397-0-3`, `[97.8, 99.7]`) |
| **`v5_psro_g2_s2`** | **`93.38%`** | **`96.9%`** (`387-1-12`, `[94.7, 98.2]`) | `84.8%` (`339-0-61`, `[80.9, 87.9]`) | **`98.5%`** (`394-0-6`, `[96.8, 99.3]`) | **`100.0%`** (`400-0-0`, `[99.0, 100.0]`) |
| **`v5_psro_g1_s2`** | **`91.92%`** | `85.8%` (`343-0-57`, `[82.0, 88.8]`) | `95.5%` (`382-0-18`, `[93.0, 97.1]`) | `94.5%` (`378-0-22`, `[91.8, 96.3]`) | **`100.0%`** (`400-0-0`, `[99.0, 100.0]`) |
| **`v5_psro_g1_s1`** | **`90.83%`** | `81.6%` (`326-1-73`, `[77.5, 85.1]`) | `94.9%` (`378-3-19`, `[92.3, 96.6]`) | `96.0%` (`384-0-16`, `[93.6, 97.5]`) | **`100.0%`** (`400-0-0`, `[99.0, 100.0]`) |
| **`v5_psro_g2_s1`** | **`90.04%`** | `74.9%` (`299-1-100`, `[70.4, 78.9]`) | **`99.5%`** (`398-0-2`, `[98.2, 99.9]`) | `95.8%` (`383-0-17`, `[93.3, 97.3]`) | **`100.0%`** (`400-0-0`, `[99.0, 100.0]`) |
| `exp_g1_self` | `85.50%` | `87.2%` (`349-0-51`, `[83.6, 90.2]`) | `94.2%` (`377-0-23`, `[91.5, 96.1]`) | `75.0%` (`300-0-100`, `[70.5, 79.0]`) | `100.0%` (`400-0-0`, `[99.0, 100.0]`) |
| `exp_g1_cross` | `57.54%` | `66.4%` (`265-1-134`, `[61.6, 70.8]`) | `83.9%` (`335-1-64`, `[80.0, 87.2]`) | `22.4%` (`89-1-310`, `[18.6, 26.7]`) | `100.0%` (`400-0-0`, `[99.0, 100.0]`) |
| `exp_g2_self` | `47.83%` | `78.8%` (`315-0-85`, `[74.5, 82.5]`) | `53.5%` (`214-0-186`, `[48.6, 58.3]`) | `11.2%` (`45-0-355`, `[8.5, 14.7]`) | `97.5%` (`390-0-10`, `[95.5, 98.6]`) |
| **Deploy-QRE Weighted** | **`83.65%`** | — | — | — | **`99.39%`** |

---

## Dimension 6 — R1 Farming & Defensive Discipline Audit (Full R1→End Matches)

- **Farming Emergence:** Strictly **zero R1 farming** across every Gen 1–2 main and exploiter (`Max 2-0+ = 0.00`, `UpgFarmP1 = 0.00`, `Farm% = 0.0%–1.5%` across `DfaRef`, 10-Bot Gauntlet, and V4 matches — vs `100%` farming by all 4 V4 opponents!). Pure RL won `90.0%–94.0%` against `100%`-farming V4 champions and `98.2%–100.0%` against R13-hardened `DfaReferenceBot` without placing a single `2-0` Plantation.
- **Defensive Discipline & Game Length:**
  - `v5_psro_g1_s1` and `v5_psro_g2_s2` push hard meta-bot matches to `R18+` (`34.2%` and `40.0%` across the 10-bot gauntlet, `AvgR = 15.1–15.3`) with `98.2%–99.2%` WR, and `g1_s1` / `g2_s1` sustain `2.07–4.33` SMFC activations/game on R16–R28 forks.
  - However, `R20+%` on R1→End matches stays `0.0%–1.6%` for all mains (matches resolve cleanly by R13–R18), and Ground Zero (`GZ/g = 0.04–0.22`) remains under-utilized on late-game forks.

---

## Concrete Recommendations for R11 Phase 4 (Gen 3+ QRE-PSRO)

1. **Test Exploitability of the New `eff_support = 3.955` Mixture — Starting Gen 3 From a Clean Non-Brittle Deploy Pool:**
   - **Never deploy unregularized `--mode 0` exploiters directly into production mixtures** (`exp_g2_self` collapsed to `18.30%` 10-bot / `27.11%` OOD9 despite winning `98.0%` vs `g2_s2`). Either:
     - **Option A (Recommended):** Keep exploiters in `train_meta` as **training sparring counters only** (or enforce a minimum multi-opponent / bot robustness admission filter, e.g., `10-bot >= 85%` & `DfaRef >= 85%`), and solve `deploy_qre` over **robust mains only** — OR run Gen 3–4 mains (`v5_psro_g3_s1/s2`, `g4_s1/s2`) against the `eff_support = 3.955` Gen 2 End mixture so the **mains themselves** span the non-transitive cycle while preserving `>75%` OOD9 and `>98%` 10-bot!
     - **Option B:** Train exploiters with a small `--v4-league-frac 0.05` / bot regularization floor ONLY if they are intended for deployment (keep pure `--mode 0` exploiters strictly for worst-case exploitability auditing!).
2. **Preserve `v5_psro_g1_s1` & `v5_psro_g2_s2` as Dual Cornerstones:**
   - **`v5_psro_g1_s1`** is the best all-rounder (`99.20%` 10-bot, `100%` Offside/CA/WH `DfaRef`, `97%` held-out `battle_park`, `75.22%` OOD9, `90.83%` held-out V4, `64.38%` R16–R28 V4 forks, `48.12%` vs `v5_randlock_anchor`).
   - **`v5_psro_g2_s2`** is the strongest OOD9 (`78.44%`), held-out V4 (`93.38%`), and H2H (`88.0%` vs `g1_s1`) champion, needing only stronger late-game fork retention (`--fork-prob 0.20–0.25`) to match `g1_s1`'s fork WR.

---

## Saved Artifacts & Raw Evaluation JSONs

- **PSRO Orchestrator Scorecard & Payoff Matrices:** `logs/r11_qre_psro/scorecard.json`, `logs/r11_qre_psro/scorecard.md`, `logs/r11_qre_psro/payoff_gen1.json`, `logs/r11_qre_psro/payoff_gen1_post_main.json`, `logs/r11_qre_psro/payoff_gen1_post_main_neural.json`, `logs/r11_qre_psro/payoff_gen1_end.json`, `logs/r11_qre_psro/payoff_gen2.json`, `logs/r11_qre_psro/payoff_gen2_post_main.json`, `logs/r11_qre_psro/payoff_gen2_post_main_neural.json`, `logs/r11_qre_psro/payoff_gen2_end.json`.
- **Comprehensive 6-Dimension Audit JSONs (`9` checkpoints):** `logs/r11_qre_psro/audit/audit_summary.json`, `logs/r11_qre_psro/audit/audit_<model>.json`, `logs/r11_qre_psro/audit/gauntlet_<model>.json`, `logs/r11_qre_psro/audit/v4_suite_<model>.json`.
- **Checkpoints:** `checkpoints_r11_qre_psro/v5_psro_g1_s1/latest.pt`, `v5_psro_g1_s2/latest.pt`, `v5_psro_g2_s1/latest.pt`, `v5_psro_g2_s2/latest.pt`, `exp_g1_self/latest.pt`, `exp_g1_cross/latest.pt`, `exp_g2_self/latest.pt`, `exp_g2_cross/latest.pt`.
