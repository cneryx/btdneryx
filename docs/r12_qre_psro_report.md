# R12 Report — Gate #1 Exploitability, Multi-Map `M=30` QRE-PSRO (Gen 3), Hardened `DfaRef` & Asymmetric `deploy_minimax` Audit

## Executive Summary & Release Gate Verdict

- **Overall Verdict:** **NEW ALL-TIME SINGLE-POLICY APEX (`r12_s2` / `v5_psro_g1_s2`) & FIRST `<= 58%` IN-POOL `deploy_minimax` (`56.75%`); FRESH `85.2M` OFFSIDE EXPLOITABILITY FAILS BOTH GATES (`94.95%–99.36%`) — NO-RELEASE FOR DEPLOY MIXTURE; PROMOTE `r12_s2` & `r12_s1` AS GEN 4 CORNERSTONES.**
- **Run Provenance:**
  - `offside` eval `sim_hash`: `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`
  - `M=30` train `sim_hash`: `850f53a8d863cf2c6e00dd447f124d2daac70ef0a5cc62a2664e160a4cb1c88d`
  - `SIM_PHYSICS_VERSION`: `btdb-sim-v2026.5-parity` | `V5_MASK_VERSION`: `v5-mask-2026.5-tgt1.5s-ace2s-24sends`
  - `search_every = 0` (strict) | Zero NaNs or crashes across all 6 training runs (`2` Stage 1 exploiters × `650` upd + `2` Stage 2 mains × `1,000` upd + `2` Stage 2 exploiters × `650` upd).
  - Pre-Stage-2 patch: added optional `seed_manifest.json` role-tagging in `_init_population` (`scripts/run_nash_psro.py`, all CPU unit tests passing) so the 5 vetted generalists (`role="main"`) and 6 exploiters (`role="exploiter"`) are cleanly separated by `deploy_minimax` and `select_seed_init_members`.

### Release Gate Scorecard

| Gate / Target | Observed Result | Threshold | Verdict |
| :--- | :--- | :---: | :---: |
| **Stage 1 Gate #1:** Fresh `85.2M` Offside exploiter vs Gen 2 End QRE (`eff_supp = 3.955`) | `exp_g2end_self = 97.76%` `[97.30, 98.13]`, `exp_g2end_cross = 94.95%` `[94.38, 95.53]` | `<= 68%` / `<= 65%` | **FAIL** |
| **Stage 2 In-Pool `deploy_minimax` (Post-Main):** Worst of 13 neural attackers vs vetted mains | **`56.75%`** (`eff_supp = 1.970`: `56.22% r12_s2 + 43.78% r11_g2_s2`) | `<= 58%` | **PASS** |
| **Stage 2 Gate #2:** Fresh `85.2M` Offside exploiter vs Post-Main `deploy_minimax` | `exp_g1_self = 96.61%` `[95.28, 97.81]`, `exp_g1_cross = 99.36%` `[98.72, 99.86]` | `<= 68%` / `<= 65%` | **FAIL** |
| **Stage 2 End `deploy_minimax`:** Post-admission in-pool bound across 15 neural attackers | `98.44%` (both new exploiters beat all 7 vetted mains `91.3%–100.0%`) | `<= 58%` | **FAIL** |
| **Part A4 OOD9 Total** (`900`g, 9 strictly held-out maps) | `r12_s2 = 84.22%` `[81.70, 86.46]` (`+6.33 pp` vs `r11_g2_s2`) | `>= 85.0%` | **NEAR MISS (-0.78 pp)** |
| **Part A4 `battle_river`** (held-out, `100`g) | `r12_s2 = 76.0%` (`98% GM / 54% PF`; `+26.0 pp` vs `r11_g2_s2`) | `>= 75.0%` | **PASS** |
| **Part A4 `bloon_circles`** (held-out, `100`g) | `r12_s2 = 2.0%` (`0/4`), `r12_s1 = 8.0%` (`2/14`) | `>= 40.0%` | **FAIL** |
| **Hardened `DfaRef` (`mode=26`, P0)** (`offside` + held-out `battle_park`) | `r12_s1 = 100.0% / 92.0%`, `r12_s2 = 99.75% / 96.0%` (vs R11 `20%–38% / 26%–27%`) | Beat hardened bot | **PASS** |
| **Organic R1 Farming & Fork `GZ/g`** | `Max 2-0+ = 0.00`, `UpgFarmP1 = 0.00`; fork `GZ/g = 0.08–0.12` | Organic lift | **FAIL (No Emergence)** |
| **10-Bot Gauntlet + Strictly Held-Out 3-V4 + `baked_W` Canary** | `r12_s2 = 99.45%` 10-Bot, `96.58%` 3-V4, `100.0%` (`400-0-0`) `baked_W` | Maintain / lift | **PASS (All-Time High)** |

---

## Strict In-Pool vs. Held-Out Partition

| Category | In-Pool (Seen During Training / PSRO Matrix) | Strictly Held-Out (Zero Training Exposure) |
| :--- | :--- | :--- |
| **Maps (`M=30`)** | `offside` (`18/30`), plus 12 cached OOD maps (`1/30` each): `battle_sands`, `water_hazard`, `roadblock`, `concrete_alley`, `lily_pads`, `dreadbloon`, `swamp`, `swan_lake`, `vortex`, `mondrian`, `race_track`, `circuit_board` | **`battle_park`** + **Part A4 OOD9** (`indoor_pools`, `off_piste`, `zen_garden`, `mountain_pass`, `hydro_dam`, `shipwreck`, `yin_yang`, `battle_river`, `bloon_circles`) — **0% overlap** |
| **Opponents** | 11-member seed pool (`r11_g2_s2`, `r11_g1_s1`, `r11_g2_s1`, `r11_g1_s2`, `v3_s1_u300`, 4 R11 exploiters, 2 Stage 1 exploiters), `r12_s1`, `r12_s2`, hardened `dfa_ref` + `mode=27` bots (`ProFarm`, `FarmAllOut`, `Grandmaster`, `NFM`, `HFI`), V4 sparring (`c3_t256_fork25`, `exp_macro`, `v4_macro_v1`, `s2_stage2_unlocked`, `exp_v4_vs_v5_3c`) | **V4 Champions:** `c3_t128_fork25`, `c3_post_e2_cross_t128`, `s1_stage2_unlocked`, **`baked_W` canary**; **Bots:** `GreedyBot`, `NFI`, `TFW`, `CBM`, `NIV`; **Forks:** `offside_v2026_4_r16_28_eval.btdbarch` |

---

## Dimension 1 — Exploitability (Stage 1 Gate #1 + Stage 2 `deploy_minimax` Gate #2, In-Pool Offside)

### 1a. Stage 1 Gate #1 — Fresh `85.2M` Strict Offside Exploiters vs. Gen 2 End QRE (`eff_support = 3.955`)

Target: `logs/r12_qre_psro/g2end_neural_qre_payoff.json` (`13` neural policies, `dfa_ref` strictly absent; `9` evaluated members cover `99.9938%` of QRE mass; `400` mirrored Offside games/member, 10,000-resample multinomial bootstrap 95% CI).

| Exploiter | Init Basin | Weighted Mix WR% [95% Boot CI] | Best-Defended Member (`W-D-L`, WR%) | Worst-Defended Support Member (`W-D-L`, WR%) | `upd_to_90%` (`sust2`) | `tail5` WR% | Healthy / Admitted | Gate (`<=68%`) |
| :--- | :--- | :---: | :--- | :--- | :---: | ---: | :---: | :---: |
| `exp_g2end_self` | `v5_psro_g2_s2` | **`97.76%`** `[97.30, 98.13]` | `v5_psro_g2_s2` (`157-0-243`, `39.25%`) | `v5_psro_g1_s1` / `exp_g1_self` / `g1_s2` (`400-0-0`, `100.0%`) | `1` (`90`) | `99.36%` | `True` / `True` | **FAIL** |
| `exp_g2end_cross` | `v5_psro_g1_s1` | **`94.95%`** `[94.38, 95.53]` | `v5_psro_g1_s1` (`331-0-69`, `82.75%`) | `v5_psro_g1_s2` (`399-0-1`, `99.75%`) | `1` (`70`) | `93.34%` | `True` / `True` | **FAIL** |

- **Per-member breakdown (`exp_g2end_self` / `exp_g2end_cross`, `400`g each):** vs `exp_g2_cross` (`43.66%` wt): `99.25%` (`397-0-3`) / `99.62%` (`398-1-1`); vs `g1_s1` (`14.03%`): `100.0%` / `82.75%`; vs `exp_g1_self` (`13.02%`): `100.0%` / `84.88%`; vs `exp_g2_self` (`11.28%`): `99.00%` / `99.50%`; vs `exp_g1_cross` (`9.51%`): `99.00%` / `98.25%`; vs `g1_s2` (`5.56%`): `100.0%` / `99.75%`; vs `g2_s2` (`2.80%`): `39.25%` / `90.88%`; vs `g2_s1` (`0.10%`): `100.0%` / `100.0%`; vs `v3_s1_u300` (`0.03%`): `98.00%` / `98.50%`. Direct H2H: `exp_g2end_cross` beat `exp_g2end_self` `69.12%` (`276-1-123`).
- **Key Diagnosis:** Even with `eff_support = 3.955` across 7 active R11 neural policies, a single fresh Offside-only policy (`exp_g2end_cross`) simultaneously beat all 9 policies `82.75%–100.0%`. Both Stage 1 exploiters were admitted (`role="exploiter"`) into Stage 2's clean 11-member seed pool.

### 1b. Stage 2 Dual-View QRE & Asymmetric `deploy_minimax` Evolution (Gen 3)

Clean 11-member seed pool dropped all 4 dead Gen-0 R9 anchors (`55/55` neural pairs cached from R11 + Stage 1; `11/11` `dfa_ref` pairs evaluated fresh against Lead+Rainbow hardened `DfaReferenceBot`). Verified distinct seed inits in `orchestrator.log`: `v5_psro_g1_s1` (`r12_s1`) from `r11_v5_psro_g1_s1`, `v5_psro_g1_s2` (`r12_s2`) from `r11_v5_psro_g2_s2`.

| Phase | `train_meta` QRE (`eff_supp`, top weights) | `deploy_qre` Neural-Only (`eff_supp`) | Asymmetric `deploy_minimax` (`eff_supp`, minimax attacker WR%, weights) |
| :--- | :--- | :---: | :--- |
| **Pre-Main** (`pop=12`) | `1.827` (`exp_g2end_cross=68.0%`, **`dfa_ref=29.1%`**, `exp_r11_g1_self=1.9%`, `exp_g2end_self=0.7%`) | `1.050` | `1.601`, `84.78%` (`r11_g1_s1=75.0%`, `r11_g2_s2=25.0%`) |
| **Post-Main** (`pop=14`) | `3.473` (`exp_g2end_self=37.1%`, `r12_s2=35.5%`, `r11_g2_s2=10.3%`, `dfa_ref=8.8%`, `exp_g2end_cross=7.7%`) | `3.146` | **`1.970`, `56.75%` (PASS `<=58%`)** (`r12_s2=56.22%`, `r11_g2_s2=43.78%`; worst=`exp_r11_g2_self`) |
| **Gen End** (`pop=16`) | `4.094` (`exp_g1_cross=36.2%`, `exp_g1_self=25.1%`, `dfa_ref=15.6%`, `exp_g2end_cross=15.4%`, `exp_r11_g2_self=3.5%`, `r12_s2=1.6%`, `r12_s1=1.4%`) | `3.350` | `1.421`, `98.44%` (`v3_s1_u300=82.0%`, `r11_g1_s2=17.7%`, `r12_s1=0.3%`; worst=`exp_g2end_cross`) |

### 1c. Stage 2 Gate #2 — Fresh `85.2M` Strict Offside Exploiters vs. Post-Main `deploy_minimax` (`56.22% r12_s2 + 43.78% r11_g2_s2`)

| Exploiter | Init Basin | Weighted Mix WR% [95% Boot CI] | vs `r12_s2` (`56.22%` wt) `W-D-L` \| WR% | vs `r11_g2_s2` (`43.78%` wt) `W-D-L` \| WR% | `upd_to_90%` (`sust2`) | `tail5` WR% | Gate (`<=68%`) |
| :--- | :--- | :---: | :---: | :---: | :---: | ---: | :---: |
| `exp_g1_self` | `r12_s2` | **`96.61%`** `[95.28, 97.81]` | `377-4-19` \| `94.75%` `[92.1, 96.5]` | `396-0-4` \| `99.00%` `[97.5, 99.6]` | `1` (`70`) | `96.12%` | **FAIL** |
| `exp_g1_cross` | `exp_g2end_self` | **`99.36%`** `[98.72, 99.86]` | `397-0-3` \| `99.25%` `[97.8, 99.7]` | `398-0-2` \| `99.50%` `[98.2, 99.9]` | `1` (`70`) | `98.36%` | **FAIL** |

- **Why In-Pool `deploy_minimax` Passed (`56.75%`) Yet Fresh Exploiters Still Broke Through (`96.6%–99.4%`):**
  - `r12_s2` crushed every prior strategy in the pool (`98.5%` vs `exp_g2end_cross`, `97.25%` vs `r11_g1_s1`, `61.62%` vs `r11_g2_s2`, `81.25%` vs `r12_s1`, `99.75%` vs hardened `dfa_ref`), losing only to `exp_g2end_self` (`29.62%`) — which `r11_g2_s2` beat `60.75%`, dropping post-main in-pool `deploy_minimax` to **`56.75%`**.
  - However, `r12_s2` and `r11_g2_s2` are **parent and child from the same lineage** (and both split capacity across `M=30` maps + 20% R16–R28 forks + 12% V4 sparring). A fresh Offside-only exploiter (`exp_g1_cross`) simultaneously beat all 7 vetted mains (`98.38%–99.62%`), collapsing `deploy_minimax_end` back to `98.44%`.
  - Crucially, `exp_g1_cross` is still strictly non-transitive: it loses `93.0%` to `exp_r11_g2_self`, `73.4%` to `exp_g2end_cross`, and `81.25%` to hardened `DfaRef` — proving the underlying game has rich cycles, not a single dominant strategy, and that generalist mains still lack coverage of the `exp_g1_cross` / `exp_g1_self` counter-basins.

---

## Dimension 2 — Zero-Leakage Part A4 OOD9 (`900`g/Model = `50`g/Map × `2` Bots, Strictly Held-Out)

*Protocol: `50`g/map × `Grandmaster` (mode 21) + `50`g/map × `ProFarm` (mode 5) across all 9 strictly held-out Part A4 maps (`0%` overlap with `M=30` training pool). Wilson 95% CIs.*

| Model | `Grandmaster` (`450`g) `W-D-L` \| Score [95% CI] | `ProFarm` (`450`g) `W-D-L` \| Score [95% CI] | **Combined OOD9 (`900`g)** `W-D-L` \| Score [95% CI] | `battle_river` (`GM/PF`) | `bloon_circles` (`GM/PF`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`r12_s2` (`v5_psro_g1_s2`)** | `395-0-55` \| **`87.78%`** `[84.4, 90.5]` | `363-0-87` \| **`80.67%`** `[76.8, 84.1]` | **`758-0-142` \| `84.22%`** `[81.70, 86.46]` | **`98 / 54`** (`76.0%`) | `0 / 4` (`2.0%`) |
| **`r12_s1` (`v5_psro_g1_s1`)** | `373-1-76` \| `83.00%` `[79.2, 86.2]` | `344-2-104` \| `76.67%` `[72.5, 80.3]` | **`717-3-180` \| `79.83%`** `[77.09, 82.33]` | `64 / 70` (`67.0%`) | `2 / 14` (`8.0%`) |
| `r11_v5_psro_g2_s2` *(baseline)* | `358-0-92` \| `79.56%` `[75.6, 83.0]` | `343-0-107` \| `76.22%` `[72.1, 79.9]` | `701-0-199` \| `77.89%` `[75.06, 80.48]` | `74 / 26` (`50.0%`) | `0 / 0` (`0.0%`) |
| `r11_v5_psro_g1_s1` *(baseline)* | `358-0-92` \| `79.56%` `[75.6, 83.0]` | `317-1-132` \| `70.56%` `[66.2, 74.6]` | `675-1-224` \| `75.06%` `[72.13, 77.77]` | `38 / 9` (`23.5%`) | `0 / 0` (`0.0%`) |
| `v3_s1_u300` | `327-1-122` \| `72.78%` `[68.5, 76.7]` | `279-1-170` \| `62.11%` `[57.5, 66.5]` | `606-2-292` \| `67.44%` `[64.31, 70.43]` | `28 / 18` (`23.0%`) | `0 / 0` (`0.0%`) |
| `r11_v5_psro_g1_s2` | `236-2-212` \| `52.67%` `[48.0, 57.2]` | `280-2-168` \| `62.44%` `[57.9, 66.8]` | `516-4-380` \| `57.56%` `[54.30, 60.75]` | `50 / 38` (`44.0%`) | `0 / 0` (`0.0%`) |
| `exp_g1_self` *(R12 exploiter)* | `290-0-160` \| `64.44%` `[59.9, 68.7]` | `288-0-162` \| `64.00%` `[59.5, 68.3]` | `578-0-322` \| `64.22%` `[61.04, 67.29]` | `10 / 14` (`12.0%`) | `0 / 0` (`0.0%`) |
| `exp_g1_cross` *(R12 exploiter)* | `280-0-170` \| `62.22%` `[57.7, 66.6]` | `243-0-207` \| `54.00%` `[49.4, 58.6]` | `523-0-377` \| `58.11%` `[54.86, 61.29]` | `52 / 18` (`35.0%`) | `0 / 0` (`0.0%`) |
| **Post-Main `deploy_minimax`** | `84.18%` *(weighted)* | `78.72%` *(weighted)* | **`81.45%`** *(56.2% `r12_s2` + 43.8% `r11_g2_s2`)* | — | — |
| **End `deploy_minimax`** | `69.25%` *(weighted)* | `62.21%` *(weighted)* | `65.73%` *(82.0% `v3` + 17.7% `g1_s2` + 0.3% `r12_s1`)* | — | — |

### Full Per-Map OOD9 Breakdown (`GM% / PF%`)

| Strictly Held-Out OOD9 Map | **`r12_s2`** | **`r12_s1`** | `r11_g2_s2` | `r11_g1_s1` | `exp_g1_self` | `exp_g1_cross` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `indoor_pools` | **`100 / 98`** | `98 / 96` | `94 / 96` | `96 / 90` | `96 / 82` | `48 / 66` |
| `off_piste` | **`98 / 94`** | `100 / 78` | `76 / 96` | `100 / 92` | `98 / 96` | `68 / 54` |
| `zen_garden` | **`100 / 98`** | `100 / 94` | `98 / 100` | `100 / 100` | `98 / 98` | `82 / 72` |
| `mountain_pass` | `96 / 96` | **`100 / 98`** | `82 / 90` | `100 / 100` | `74 / 94` | `64 / 40` |
| `hydro_dam` | **`100 / 90`** | `89 / 62` | `98 / 82` | `92 / 62` | `88 / 52` | `96 / 60` |
| `shipwreck` | **`100 / 98`** | `98 / 100` | `100 / 100` | `100 / 100` | `100 / 88` | `96 / 94` |
| `yin_yang` | **`98 / 94`** | `96 / 78` | `94 / 96` | `90 / 82` | `16 / 52` | `54 / 82` |
| `battle_river` | **`98 / 54`** | `64 / 70` | `74 / 26` | `38 / 9` | `10 / 14` | `52 / 18` |
| `bloon_circles` | `0 / 4` | **`2 / 14`** | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` |

- Expanding training diversity from `6/24` (`25%`) to `12/30` (`40%`) zero-leakage OOD maps drove `r12_s2` to **`94.50%` across the 8 non-circular held-out maps** (`756/800`) and lifted `battle_river` past the `75%` target (`76.0%`), leaving `bloon_circles` (`2.0%` / `8.0%`) as the sole remaining OOD geometric outlier (requiring a long circular-loop training proxy or placement-geometry inspection).

---

## Dimension 3 — vs. Newly Lead+Rainbow Hardened Native Rust `DfaReferenceBot` (`mode=26`, `seat=P0`)

*Note: `offside`, `concrete_alley`, and `water_hazard` are **in-pool** maps; `battle_park` is **strictly held-out**. All evaluations run with `seat=P0`, Wilson 95% CI, against Stage 0 Lead+Rainbow hardened `DfaReferenceBot`.*

| Model | Offside (`400`g, In-Pool) `W-D-L` \| Score [95% CI] | Offside AvgR / R18+ / R20+ \| Farm% / Max20+ / UpgFP1 | `concrete_alley` (`100`g, In-Pool) | `water_hazard` (`100`g, In-Pool) | **`battle_park` (`100`g, HELD-OUT)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`r12_s1` (`v5_psro_g1_s1`)** | **`400-0-0` \| `100.00%`** `[99.05, 100.0]` | `12.06` / `0.0%` / `0.0%` \| `8.25%` / `0.00` / `0.00` | **`100-0-0` (`100.0%`, R12.6)** | **`99-0-1` (`99.0%`, R12.5)** | **`92-0-8` (`92.0%` `[85.0, 95.9]`, R12.7)** |
| **`r12_s2` (`v5_psro_g1_s2`)** | **`399-0-1` \| `99.75%`** `[98.60, 99.96]` | `14.98` / `3.5%` / `0.0%` \| `0.00%` / `0.00` / `0.00` | **`97-0-3` (`97.0%`, R18.1)** | **`98-0-2` (`98.0%`, R17.4)** | **`96-0-4` (`96.0%` `[90.2, 98.4]`, R18.4)** |
| `exp_g1_self` *(R12 exploiter)* | `384-0-16` \| `96.00%` `[93.60, 97.52]` | `14.44` / `0.5%` / `0.0%` \| `0.00%` / `0.00` / `0.00` | `76-0-24` (`76.0%`, R18.3) | `82-0-18` (`82.0%`, R17.3) | `40-0-60` (`40.0%` `[30.9, 49.8]`, R18.3) |
| `r11_v5_psro_g1_s2` *(R11)* | `189-0-211` \| `47.25%` `[42.40, 52.15]` | `14.38` / `2.0%` / `0.0%` \| `0.00%` / `0.00` / `0.00` | `29-0-71` (`29.0%`, R14.8) | `24-0-76` (`24.0%`, R14.5) | `44-0-56` (`44.0%` `[34.7, 53.8]`, R16.9) |
| `r11_v5_psro_g2_s2` *(baseline)* | `150-1-249` \| `37.62%` `[33.01, 42.47]` | `13.97` / `0.25%` / `0.0%` \| `0.50%` / `0.00` / `0.00` | `64-0-36` (`64.0%`, R16.0) | `55-0-45` (`55.0%`, R15.7) | `27-0-73` (`27.0%` `[19.3, 36.4]`, R17.8) |
| `v3_s1_u300` | `119-0-281` \| `29.75%` `[25.48, 34.41]` | `13.71` / `1.0%` / `0.0%` \| `5.25%` / `0.02` / `0.06` | `32-0-68` (`32.0%`, R14.7) | `30-0-70` (`30.0%`, R16.0) | `14-0-86` (`14.0%` `[8.5, 22.1]`, R17.9) |
| `exp_g1_cross` *(R12 exploiter)* | `84-0-316` \| `21.00%` `[17.29, 25.26]` | `14.65` / `11.8%` / `7.8%` \| `2.25%` / `0.00` / `0.00` | `3-0-97` (`3.0%`, R15.6) | `8-0-92` (`8.0%`, R15.2) | `18-0-82` (`18.0%` `[11.7, 26.7]`, R16.8) |
| `r11_v5_psro_g1_s1` *(baseline)* | `80-0-320` \| `20.00%` `[16.37, 24.20]` | `13.84` / `0.0%` / `0.0%` \| `0.25%` / `0.00` / `0.00` | `31-0-69` (`31.0%`, R14.3) | `68-0-32` (`68.0%`, R13.9) | `26-0-74` (`26.0%` `[18.4, 35.4]`, R15.7) |
| **Post-Main `deploy_minimax`** | **`72.55%`** *(weighted)* | — | — | — | **`65.79%`** *(weighted)* |
| **End `deploy_minimax`** | `33.05%` *(weighted)* | — | — | — | `19.54%` *(weighted)* |

- **Hardened `DfaRef` Impact & Farming Audit:** Stage 0's Lead+Rainbow fix dropped R11 champions from `100%` to `20.0%–37.6%` on Offside and `26%–27%` on held-out `battle_park`, letting `dfa_ref` take `29.08%` of Pre-Main QRE mass. Both R12 mains then adapted cleanly (`100.0%` / `99.75%` Offside; `92.0%` / `96.0%` held-out `battle_park`, with `r12_s2` winning R17–R19 macro games on non-Offside maps), **yet still with strictly zero upgraded R1 farming (`Max 2-0+ = 0.00`, `UpgFarmP1 = 0.00`)**.

---

## Dimension 4 — Held-Out R16–R28 Late-Game Forks (`400` Mirrored Games Each)

*Protocol: `200` stratified snaps from strictly held-out `data/fork_archives/offside_v2026_4_r16_28_eval.btdbarch` × 2 seats = `400` games per opponent, paired-seed bootstrap 95% CI.*

| Model | vs `c3_t256_fork25` (V4) `W-D-L` \| Score [95% CI] | AvgR \| SMFC/g \| GZ/g | vs `v5_randlock_anchor` (V5) `W-D-L` \| Score [95% CI] | AvgR \| SMFC/g \| GZ/g |
| :--- | :---: | :---: | :---: | :---: |
| **`r12_s1` (`v5_psro_g1_s1`)** | **`291-0-109` \| `72.75%`** `[68.25, 77.00]` | `24.34` \| **`4.19`** \| `0.08` | `158-0-242` \| `39.50%` `[34.50, 44.50]` | `25.55` \| **`5.85`** \| `0.08` |
| **`r12_s2` (`v5_psro_g1_s2`)** | **`272-0-128` \| `68.00%`** `[63.50, 72.50]` | `23.77` \| `3.37` \| `0.12` | **`172-0-228` \| `43.00%`** `[38.00, 48.00]` | `24.03` \| `3.51` \| `0.10` |
| `r11_v5_psro_g1_s1` *(baseline)* | `246-2-152` \| `61.75%` `[57.12, 66.38]` | `22.64` \| `1.85` \| `0.06` | **`189-0-211` \| `47.25%`** `[42.49, 52.25]` | `22.81` \| `2.11` \| `0.05` |
| `exp_g1_self` *(R12 exploiter)* | `221-0-179` \| `55.25%` `[50.25, 60.25]` | `23.66` \| `2.56` \| `0.14` | `134-0-266` \| `33.50%` `[28.75, 38.25]` | `23.86` \| `2.70` \| `0.14` |
| `r11_v5_psro_g1_s2` | `211-1-188` \| `52.88%` `[47.88, 57.88]` | `24.34` \| `3.63` \| `0.12` | `103-0-297` \| `25.75%` `[21.25, 30.50]` | `24.43` \| `4.16` \| `0.11` |
| `r11_v5_psro_g2_s2` *(baseline)* | `175-1-224` \| `43.88%` `[38.75, 49.25]` | `23.34` \| `1.91` \| `0.08` | `106-1-293` \| `26.62%` `[22.00, 31.75]` | `23.20` \| `1.98` \| `0.08` |
| `exp_g1_cross` *(R12 exploiter)* | `143-0-257` \| `35.75%` `[31.00, 40.75]` | `23.06` \| `2.09` \| `0.06` | `85-0-315` \| `21.25%` `[17.00, 26.00]` | `23.01` \| `2.00` \| `0.04` |
| `v3_s1_u300` | `130-3-267` \| `32.88%` `[28.62, 37.12]` | `23.05` \| `1.64` \| `0.07` | `94-0-306` \| `23.50%` `[19.50, 28.00]` | `23.19` \| `1.90` \| `0.06` |
| **Post-Main `deploy_minimax`** | **`57.44%`** *(weighted)* | — | **`35.83%`** *(weighted)* | — |
| **End `deploy_minimax`** | `36.54%` *(weighted)* | — | `23.94%` *(weighted)* | — |

- `--fork-prob 0.20` + `--fork-include-bots` delivered a massive **+24.12 pp** fork gain vs V4 for `r12_s2` (`43.88% -> 68.00%`) and **+11.00 pp** for `r12_s1` (`61.75% -> 72.75%`, with `SMFC/g` jumping to `4.19–5.85/g`), while `r12_s2` gained **+16.38 pp** vs `v5_randlock_anchor` (`26.62% -> 43.00%`). However, **`GZ/g` did NOT lift (`0.08–0.12/g`)** — Ace micro/Ground Zero remains unused in pure RL without deeper R22–R32 ZOMG/BFB fork exposure.

---

## Dimension 5 — Offside 10-Bot Gauntlet (`2,000`g) & Strictly Held-Out 3-V4 Suite + `baked_W` Canary (`400`g Each)

### 5a. Offside 10-Bot Gauntlet (`200`g × 10 Bots = `2,000`g/Model)

| Model | Macro WR% [95% Wilson CI] | Total `W-D-L` | Worst Bot (WR%) | Best Bot (WR%) | AvgR | R18+% | R20+% | Max 2-0+ | UpgFP1 |
| :--- | :---: | :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`r12_s2` (`v5_psro_g1_s2`)** | **`99.45%`** `[99.02, 99.69]` | **`1989-0-11`** | `GreedyBot` (`96.5%`) | `ProFarm` (`100.0%`) | `14.93` | `33.75%` | `0.30%` | `0.000` | `0.000` |
| `r11_v5_psro_g1_s1` *(baseline)* | `99.08%` `[98.55, 99.41]` | `1981-1-18` | `NIV` (`96.0%`) | `NFM` (`100.0%`) | `15.09` | `34.80%` | `1.25%` | `0.000` | `0.000` |
| **`r12_s1` (`v5_psro_g1_s1`)** | **`98.95%`** `[98.40, 99.31]` | `1979-0-21` | `NIV` (`96.0%`) | `NFM` (`100.0%`) | `14.26` | `27.05%` | `0.00%` | `0.000` | `0.001` |
| `r11_v5_psro_g1_s2` | `98.45%` `[97.81, 98.91]` | `1969-0-31` | `CBM` (`92.5%`) | `ProFarm` (`100.0%`) | `11.90` | `0.20%` | `0.00%` | `0.000` | `0.000` |
| `r11_v5_psro_g2_s2` *(baseline)* | `98.40%` `[97.75, 98.86]` | `1968-0-32` | `TFW` (`93.0%`) | `Grandmaster` (`100.0%`) | `15.35` | `40.20%` | `0.70%` | `0.000` | `0.000` |
| `v3_s1_u300` | `92.85%` `[91.64, 93.90]` | `1855-4-141` | `NFM` (`87.0%`) | `NIV` (`97.8%`) | `11.95` | `0.15%` | `0.00%` | `0.009` | `0.028` |
| `exp_g1_cross` *(R12 exploiter)* | `86.30%` `[84.72, 87.74]` | `1726-0-274` | `TFW` (`30.5%`) | `FarmAllOut` (`100.0%`) | `14.38` | `21.40%` | `0.90%` | `0.000` | `0.001` |
| `exp_g1_self` *(R12 exploiter)* | `84.62%` `[82.98, 86.14]` | `1692-1-307` | `NFM` (`3.0%`) | `HFI` (`100.0%`) | `14.65` | `15.65%` | `5.60%` | `0.001` | `0.002` |
| **Post-Main `deploy_minimax`** | **`98.99%`** *(weighted)* | — | — | — | — | — | — | — | — |
| **End `deploy_minimax`** | `93.86%` *(weighted)* | — | — | — | — | — | — | — | — |

### 5b. Strictly Held-Out 3-V4 Suite + `baked_W` Canary (`400`g Mirrored Each, Offside)

| Model | **3-HO V4 Mean** | vs `c3_t128_fork25` (`W-D-L`, [95% CI]) | vs `c3_post_e2_cross_t128` (`W-D-L`, [95% CI]) | vs `s1_stage2_unlocked` (`W-D-L`, [95% CI]) | vs **`baked_W` Canary** (`W-D-L`, [95% CI]) |
| :--- | ---: | :---: | :---: | :---: | :---: |
| **`r12_s2` (`v5_psro_g1_s2`)** | **`96.58%`** | **`94.50%`** (`378-0-22`, `[91.8, 96.3]`) | **`98.25%`** (`393-0-7`, `[96.4, 99.2]`) | **`97.00%`** (`388-0-12`, `[94.8, 98.3]`) | **`100.0%`** (`400-0-0`, `[99.1, 100.0]`) |
| `exp_g1_cross` *(R12 exploiter)* | `96.33%` | `93.50%` (`374-0-26`, `[90.7, 95.5]`) | `97.25%` (`389-0-11`, `[95.1, 98.5]`) | `98.25%` (`393-0-7`, `[96.4, 99.2]`) | `100.0%` (`400-0-0`, `[99.1, 100.0]`) |
| `exp_g1_self` *(R12 exploiter)* | `94.46%` | `91.12%` (`364-1-35`, `[87.9, 93.5]`) | `97.50%` (`390-0-10`, `[95.5, 98.6]`) | `94.75%` (`379-0-21`, `[92.1, 96.5]`) | `100.0%` (`400-0-0`, `[99.1, 100.0]`) |
| `r11_v5_psro_g2_s2` *(baseline)* | `94.17%` | `96.75%` (`387-0-13`, `[94.5, 98.1]`) | `88.00%` (`352-0-48`, `[84.5, 90.8]`) | `97.75%` (`391-0-9`, `[95.8, 98.8]`) | `100.0%` (`400-0-0`, `[99.1, 100.0]`) |
| **`r12_s1` (`v5_psro_g1_s1`)** | **`93.33%`** | `88.25%` (`353-0-47`, `[84.7, 91.1]`) | `96.50%` (`386-0-14`, `[94.2, 97.9]`) | `95.25%` (`381-0-19`, `[92.7, 96.9]`) | **`100.0%`** (`400-0-0`, `[99.1, 100.0]`) |
| `r11_v5_psro_g1_s2` | `91.00%` | `84.00%` (`336-0-64`, `[80.1, 87.3]`) | `92.25%` (`369-0-31`, `[89.2, 94.5]`) | `96.75%` (`387-0-13`, `[94.5, 98.1]`) | `100.0%` (`400-0-0`, `[99.1, 100.0]`) |
| `r11_v5_psro_g1_s1` *(baseline)* | `90.88%` | `82.00%` (`328-0-72`, `[77.9, 85.5]`) | `94.12%` (`376-1-23`, `[91.4, 96.0]`) | `96.50%` (`386-0-14`, `[94.2, 97.9]`) | `100.0%` (`400-0-0`, `[99.1, 100.0]`) |
| `v3_s1_u300` | `70.88%` | `66.62%` (`265-3-132`, `[61.9, 71.1]`) | `75.00%` (`300-0-100`, `[70.5, 79.0]`) | `71.00%` (`284-0-116`, `[66.4, 75.2]`) | `100.0%` (`400-0-0`, `[99.1, 100.0]`) |
| **Post-Main `deploy_minimax`** | **`95.52%`** | — | — | — | **`100.0%`** |
| **End `deploy_minimax`** | `74.51%` | — | — | — | `100.0%` |

---

## Dimension 6 — Root-Cause Synthesis & Concrete R13 Recommendations

1. **Why Exploitability Still Hit `95%–99.4%` Despite `eff_support = 3.955` (Stage 1) and `deploy_minimax = 56.75%` (Stage 2):**
   - **Shared zero-farm R1–R15 structural blind spot:** Every vetted generalist main in the pool (`r11_g1_*`, `r11_g2_*`, `r12_s1`, `r12_s2`) is a zero-farm Dart-only policy (`Max 2-0+ = 0.00`, `Ace = 0.0`). Even when post-main `deploy_minimax` combined 2 generalists (`r12_s2` + its own parent `r11_g2_s2`), a single `85.2M` Offside-only exploiter (`exp_g1_cross`) found a counter-timing that beat **all 7 mains simultaneously** (`98.4%–99.6%`) while remaining vulnerable to older exploiters (`exp_r11_g2_self`, `exp_g2end_cross`) and hardened `DfaRef`.
   - **Next Step (R13 Gen 4+):** (a) Train **3–4 structurally distinct main seeds per generation** — including at least one **Offside-heavy specialist main** (`90%+` Offside, initialized from `exp_g1_self` or `r12_s2`) alongside multi-map `M=30` generalists — so `deploy_minimax` spans genuinely orthogonal defensive archetypes rather than parent+child generalists; (b) protect top `deploy_minimax` mains from pruning in `prune_population` (notice `r11_v5_psro_g2_s2` and `r11_v5_psro_g1_s1` were pruned at Gen 1 End because `max_pop_size=12` ranked purely by QRE weight rather than `deploy_minimax` support!).
2. **Closing the Last 0.78 pp of Part A4 OOD9 (`84.22% -> >= 85%`):**
   - `r12_s2` already averages `94.50%` across 8 of 9 OOD9 maps; fixing `bloon_circles` (`2.0%`) alone adds `+5–10 pp` to OOD9. Inspect why V5 oracle candidate selection fails on single-lane circular loop maps (`bloon_circles`) and add a cached circular-loop training map (`yellow_brick_road` or `shapes`, both already cached in `data/oracle_cache/` and strictly disjoint from OOD9!).
3. **Why Neither Organic R1 Farming Nor Fork `GZ/g` Emerged:**
   - Even against Lead+Rainbow hardened `DfaReferenceBot`, pure-RL zero-farm Dart eco+rush achieves `99.75%–100.0%` Offside and `96%` held-out `battle_park` — so `DfaRef` still dies before its farm investment pays off (R12–R15 on Offside, R17–R18 on longer maps). Until an opponent survives R12–R20 reliably with farms (or a dedicated farm-seeded main branch is maintained in the PSRO population alongside zero-farm mains), pure RL has zero gradient incentive to build `2-0` Plantations or `0-4` Ground Zero.

---

## Saved Artifacts & Raw JSONs

- **Stage 1 Gate #1:** `logs/r12_qre_psro/stage1_g2end_exploitability.json`, `logs/r12_qre_psro/g2end_neural_qre_payoff.json`, `logs/r12_qre_psro/stage1_evals/*.json`
- **Stage 2 PSRO Gen 3:** `logs/r12_qre_psro/psro/scorecard.json`, `scorecard.md`, `orchestrator.log`, `payoff_gen1.json`, `payoff_gen1_post_main.json`, `payoff_gen1_post_main_neural.json`, `payoff_gen1_post_main_deploy_minimax.json`, `payoff_gen1_end.json`, `payoff_matrix.json`
- **Stage 3 6-Dimension Audit (`8` checkpoints):** `logs/r12_qre_psro/audit/audit_summary.json`, `audit_<model>.json`, `gauntlet_<model>.json`, `v4_suite_<model>.json`
- **Checkpoints:** `checkpoints_r12_qre_psro/psro/v5_psro_g1_s1/latest.pt` (`r12_s1`), `checkpoints_r12_qre_psro/psro/v5_psro_g1_s2/latest.pt` (`r12_s2`), `checkpoints_r12_qre_psro/psro/exp_g1_self/latest.pt`, `checkpoints_r12_qre_psro/psro/exp_g1_cross/latest.pt`, `checkpoints_r12_qre_psro/exp_g2end_self/latest.pt`, `checkpoints_r12_qre_psro/exp_g2end_cross/latest.pt`.
