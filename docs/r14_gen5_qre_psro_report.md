# R14 (Gen 5) 4-Main Orthogonal QRE-PSRO Campaign Report

- **Date (UTC):** `2026-12-27`
- **Base Commit:** `2c9e52a` (Stage 0 upgrades: `D_map=48` single-linear residual, `mode=28 --no-dual-selfplay`, `solve_blended_train_meta`, zero-leakage `OOD25` evaluator, Stage-0D `DfaReferenceBot` R18 SMFC guard, `F-01` MOAB wake, `F-04` OOD coord guards)
- **Sim Provenance:** `SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity`, `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends`, Offside `sim_hash=1978f5d76379096d...`
- **Training Discipline:** Pure RL only (`--shaping 0.0`, no logit hacking, no `baked_W` in training, `--search-every 0`, `--sim2real` everywhere, `0%` map leakage into `OOD25`)
- **Orchestrator & Artifacts:** `scripts/run_r14_gen5.py`, `checkpoints_r14_gen5/`, `logs/r14_gen5/`

---

## 1. Executive Summary & Headline Outcomes

R14 (Gen 5) delivered **two major breakthroughs** and **one brutally clear structural trade-off** that directly defines R15:

1. **Breakthrough #1 — Offside Post-Admission `End deploy_minimax` broke the `<= 65%` barrier:**
   - Worst-case attacker WR across the full 16-member neural population (including BOTH fresh `85.2M` strict `--mode 0` Stage-3 exploiters `exp_r14_self` and `exp_r14_cross`) dropped from **`78.35%` (R13 End)** to **`63.56%` (R14 End)** — a **`-14.79 pp`** reduction (`eff_support = 2.874` across 4 orthogonal defenders: `r14_s2_jugg` `45.02%`, `r14_s4_early` `35.53%`, `r13_s1_gen` `10.30%`, `r11_g2_s2` `9.14%`).
   - Both R13 blind spots were completely closed: in 20-game mirrored Offside forensics, `r14_s2_jugg` beat `exp_r13_cross` **`20-0-0 (100.0%)`** and `r14_s3_tempo` beat `exp_r13_self` **`19-0-1 (95.0%)`**. On 400g mirrored H2H, `r14_s2_jugg` beat BOTH fresh Stage-3 exploiters (`69.38%` vs `exp_r14_self`, `68.00%` vs `exp_r14_cross`).
   - Both `logs/r14_gen5/deploy_bundle_post_main.json` and `logs/r14_gen5/deploy_bundle_end.json` exported cleanly and passed `--verify-load-cpu` on `btdb_live.v5_adapter.V5LiveAgent` (including mixed `D_map=48` + `D_map=0` members, `1.1–2.3 ms` CPU inference per tick).

2. **Breakthrough #2 — `r14_s1_gen` (`D_map=48`, 22-map zero-leakage pool) shattered multi-map & late-game records (paired apples-to-apples vs `r13_s1_gen`):**
   - **Strictly Held-Out Zero-Leakage `OOD25`:** **`95.84%`** (`2396-0-104`, boot 95% CI `[95.04%, 96.60%]`) vs `r13_s1_gen`'s `91.56%` (`+4.28 pp`); **`20/25`** unseen maps `>= 95%`, **`12/25`** at `100.0%`.
   - **Hardest Unseen Maps:** `battle_river` **`90.00%`** (`+17.00 pp` vs `r13_s1_gen`), `bloon_circles` **`47.00%`** (`+35.00 pp`, nearly `4x`), `battle_park` GM+PF **`89.00%`** (`+19.00 pp`), `OOD_EXT15` **`98.73%`** (`1481-0-19`, `+1.86 pp`).
   - **Stage-0D `DfaReferenceBot` (R18 SMFC Guard):** **`98.25%`** Offside (`+10.50 pp`), **`99.00%`** `concrete_alley` (`+97.00 pp`), **`88.00%`** `water_hazard` (`+73.00 pp`), and **`91.00%`** on strictly held-out `battle_park` (`91-0-9`, AvgR `30.87`, R20+ `96.0%`, **`+91.00 pp`** over `r13_s1_gen`'s `0.00%`).
   - **Held-Out R16–R28 Forks (with `F-01` MOAB wake):** **`88.00%`** vs `c3_t256_fork25` (`+9.00 pp`) and **`62.00%`** (`248-0-152`, SMFC/g `18.07`) vs `v5_randlock_anchor` (`+16.25 pp`, first Gen-5 policy to decisively beat `v5_randlock_anchor` on late-game forks).

3. **Brutally Honest Failure Mode — The R14 Offside-Minimax vs. Multi-Map/V4 Bifurcation:**
   - Because `r14_s2_jugg`, `r14_s3_tempo`, and `r14_s4_early` trained on the narrow Offside-heavy 5-map pool (`28× offside + 4 peers`) with `v4_frac = 0.0`, the Offside-solved `End deploy_minimax` ensemble (`80.55%` mass on `r14_s2_jugg + r14_s4_early`) scores only **`71.52%` on `OOD25`** (`bloon_circles` `1.00%`, `battle_park` DfaRef `25.00%`) and **`64.12%` on 3-HO V4** (dragged down by `r14_s4_early`'s `25.50%` 3-HO V4).
   - Meanwhile, `r14_s1_gen` (`95.84%` `OOD25`, `90.21%` 3-HO V4, `91.00%` held-out `battle_park` DfaRef) receives `0.00%` Offside `End deploy_minimax` weight because it loses `9.75%` to `r14_s4_early` and `3.25%` to `exp_r14_cross` on Offside.
   - **Pre-Admission Fresh Exploiters Still Cracked Post-Main:** Although `End deploy_minimax` held all 16 policies to `63.56%`, both fresh Stage-3 exploiters still beat the 3-member *Post-Main* mixture (`exp_r14_self`: **`95.86%`** `[94.54%, 97.12%]`; `exp_r14_cross`: **`86.35%`** `[84.78%, 87.90%]`) because Post-Main had placed `0.00%` weight on `r14_s2_jugg` prior to Stage 3.

---

## 2. Stage 0 — Pruned 10-Neural Seed Pool, Stage-0D `DfaRef` & Dual-LP Blended `train_meta`

Pruning 5 dominated seeds (`r11_g1_s1`, `r12_s2`, `exp_g2end_cross`, `exp_g2end_self`, `exp_r11_g2_self`) preserved the exact `78.3534%` R13 End `deploy_minimax` value while importing all `45/45` neural pairs (`0` redundant H2H evals) from `logs/r13_orthogonal/payoff_cache.json`.

All 10 seeds were evaluated fresh on Stage-0D `DfaReferenceBot` (`mode=26`, `400g` Offside, seat=`P0`, `--sim2real`), revealing the real difficulty of the R18 SMFC guard:

| Seed Member | Role / Tier | Fresh Stage-0D `DfaRef` Offside (In-Pool, seat=P0) | AvgR | R18+% | Dual LP `q*` | QRE (`tau=0.12`) | Blended `train_meta` (`w_d=0.70`, floor `1%`) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `exp_r13_self` | Exploiter | `317-0-83` (**79.25%**) | 16.90 | 57.2% | 50.62% | 62.57% | **52.85%** (`slot0`) |
| `exp_r13_cross` | Exploiter | `172-0-228` (**43.00%**) | 16.77 | 58.8% | 27.70% | 10.70% | **22.03%** (`slot1`) |
| `r13_s2_jugg` | Vetted Main | `338-0-62` (**84.50%**) | 14.92 | 20.2% | 21.68% | 2.78% | **15.61%** |
| `r13_s3_tempo` | Vetted Main | `386-0-14` (**96.50%**) | 14.71 | 9.2% | 0.00% | 9.08% | **2.66%** |
| `r13_s1_gen` | Vetted Main | `346-0-54` (**86.50%**) | 15.86 | 40.2% | 0.00% | 5.30% | **1.55%** |
| `exp_r12_self` | Exploiter | `292-0-108` (**73.00%**) | 16.31 | 41.2% | 0.00% | 4.46% | **1.31%** |
| `r11_g1_s2` | Vetted Main | `293-0-107` (**73.25%**) | 16.00 | 38.0% | 0.00% | 1.86% | **1.00%** |
| `r12_s1` | Vetted Main | `185-0-215` (**46.25%**) | 13.34 | 0.0% | 0.00% | 0.69% | **1.00%** |
| `r11_g2_s2` | Backup Main | `323-1-76` (**80.88%**) | 14.84 | 26.2% | 0.00% | 1.01% | **1.00%** |
| `exp_r12_cross` | Exploiter | `290-0-110` (**72.50%**) | 14.40 | 19.5% | 0.00% | 1.55% | **1.00%** |

All 4 Stage-1 training runs logged exact startup verification:
- `[V5-MAP-SUMMARY] Warm-started legacy map_summary_dim=0 -> 48 (mode=warm_start_legacy, zero_init=['actor_map_res', 'critic_map_res'])`
- `[V5-PFSP] Startup slots: slot0=exp_r13_self(50.7%, ...), slot1=exp_r13_cross(21.4%, ...)`

---

## 3. Stage 1 & Stage 2 — 4 Orthogonal Gen-5 Mains: Training, Vetting, Auto-Polish & Forensics

### 3.1 Mandatory Offside Vetting & Auto-Polish Safety Valve

| Gen-5 Main | Init Basin / Mode / Updates / Map Pool | 10-Bot Gauntlet (`2000g`, In-Pool, seat=P0) | Worst Bot | Stage-0D `DfaRef` (`400g`, In-Pool, seat=P0) | `baked_W` (`400g` mirr.) | Auto-Polish? | Eligible |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **`r14_s1_gen`** | `r13_s1_gen` / `m27` / `1000u` / 22-map (`11×` Offside) + 8% V4 | **99.95%** (`1999-0-1`) `[99.72, 99.99]` | `TFW` (`99.5%`) | **99.25%** (`397-0-3`) `[97.82, 99.75]`, AvgR `14.21` | **100.00%** (`400-0-0`) | No | **PASS** |
| **`r14_s2_jugg`** | `exp_r13_cross` / `m28` / `1200u` / 5-map (`28×` Offside) | **98.70%** (`1974-0-26`) `[98.10, 99.11]` | `Grandmaster` (`93.0%`) | **99.75%** (`399-0-1`) `[98.60, 99.96]`, AvgR `13.06` | **100.00%** (`400-0-0`) | No | **PASS** |
| **`r14_s3_tempo`** | `exp_r13_self` / `m28` / `1200u` / 5-map (`28×` Offside) | **97.50%** (`1950-0-50`) `[96.72, 98.10]` | `GreedyBot` (`83.0%`) | **99.75%** (`399-0-1`) `[98.60, 99.96]`, AvgR `14.14` | **100.00%** (`400-0-0`) | No | **PASS** |
| **`r14_s4_early`** *(pre-polish)* | `r11_g1_s2` / `m28` / `1200u` / 5-map (`28×` Offside) | `86.68%` *(FAIL)* | `Grandmaster` (`59.0%`) | `99.00%` | `100.00%` | Triggered | *Polish* |
| **`r14_s4_early`** *(final)* | `+150u mode=27` polish (`lr 8e-5->1e-5`, `league=0.80`) | **97.38%** (`1947-1-52`) `[96.58, 97.99]` | `GreedyBot` (`93.5%`, GM `98.5%`) | **99.75%** (`399-0-1`) `[98.60, 99.96]`, AvgR `14.07` | **100.00%** (`400-0-0`) | **Yes** (`pre_polish.pt` kept) | **PASS** |

- Every Gen-5 main jumped to **`99.25%–99.75%`** against Stage-0D `DfaReferenceBot` on Offside (compared to `43.0%–96.5%` for the R13 seed pool).
- The Reviewer-mandated `150u mode=27` auto-polish valve worked exactly as designed on `r14_s4_early`: restoring 10-Bot Macro from `86.68%` -> `97.38%` (`Grandmaster` `59.0%` -> `98.5%`) while lifting `DfaRef` to `99.75%` and preserving `r14_s4_early`'s orthogonal early-pressure identity.

### 3.2 Blind-Spot Closure Forensics (20g Mirrored Offside)

| Matchup | W-D-L | Score [95% Wilson CI] | Seat Split (P0 / P1) | Avg Death R | Killing Threat Profile | Blind Spot Closed? |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **`r14_s2_jugg` vs `exp_r13_cross`** | `20-0-0` | **100.0%** `[83.9%, 100.0%]` | `10-0-0` / `10-0-0` | `R18.05` (`328.9s`) | `18/20` MOAB kills (`16` Boosted Moab, `2` Moab; avg remaining HP `77.1`), `95%` counter-MOAB + `95%` TB | **YES (100%)** |
| **`r14_s3_tempo` vs `exp_r13_self`** | `19-0-1` | **95.0%** `[76.4%, 99.1%]` | `10-0-0` / `9-0-1` | `R13.95` (`240.3s`) | `19/19` Sent R13–R14 GroupedRainbows (`5.74/g`) + SpacedLeads (`1.32/g`); `exp_r13_self` died with `ZERO_LEAD_POP` in `18/19` losses (`94.7%`) | **YES (95%)** |

---

## 4. Stage 2 & Stage 3 — Full 16×16 Neural H2H, Stage-3 Exploiters & `deploy_minimax` Trajectory

### 4.1 Post-Main vs. End `deploy_minimax` Progression (Offside 400g Mirrored, `seed_ab == seed_ba`)

- **Seat Skew Audit (Mirror Balance):**
  - Post-Main 14×14 (`46` new pairs): `mean_signed_pp = -0.03pp`, `mean_abs_pp = 2.30pp`, `max_abs_pp = 8.75pp`.
  - End 16×16 (`75` new pairs): `mean_signed_pp = -0.18pp`, `mean_abs_pp = 2.35pp`, `max_abs_pp = 10.00pp` (`exp_r14_self` vs `exp_r14_cross`).

| Milestone | Pool Size | Worst-Case Attacker WR (`deploy_minimax`) | `eff_support` | Active Defender Support (`p*`) | Tight Dual Attackers (`q*`) |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **R13 End (Pre-Main Baseline)** | 10 neural | **78.35%** | `2.626` | `r11_g1_s2` `43.98%`, `r13_s3_tempo` `40.36%`, `r12_s1` `15.67%` | `exp_r13_self` `50.62%`, `exp_r13_cross` `27.70%`, `r13_s2_jugg` `21.68%` |
| **R14 Post-Main** | 14 neural | **53.06%** (`-25.30 pp`) | `2.812` | `r14_s3_tempo` `45.44%`, `r14_s4_early` `28.57%`, `r11_g2_s2` `25.99%` | `r14_s4_early` `48.47%`, `exp_r12_cross` `28.89%`, `r14_s3_tempo` `22.64%` |
| **R14 End (Post-Admission)** | 16 neural | **63.56%** (`-14.79 pp` vs R13; **beats `<= 65%` target**) | `2.874` | `r14_s2_jugg` `45.02%`, `r14_s4_early` `35.53%`, `r13_s1_gen` `10.30%`, `r11_g2_s2` `9.14%` | `exp_r14_self` `35.68%`, `r14_s4_early` `33.09%`, `r14_s3_tempo` `20.75%`, `r12_s1` `10.47%` |

- Against Post-Main `deploy_minimax`, `exp_r13_self` collapsed to **`29.59%`** and `exp_r13_cross` collapsed to **`18.24%`**.
- Against End `deploy_minimax`, EVERY SINGLE one of the 16 policies (including `exp_r14_self`, `exp_r14_cross`, `r14_s3_tempo`, `r14_s4_early`, `r12_s1`) is capped at **`<= 63.56%`** (`exp_r14_cross` at `62.20%`, `exp_r14_self` / `r14_s3_tempo` / `r14_s4_early` / `r12_s1` tied at `63.56%`).

### 4.2 Stage-3 Dual-Basin Fresh `85.2M` Strict `--mode 0` Offside Exploiters

| Exploiter | Init From (Basin) | Hygiene (`skip_warmup=15`) | vs Post-Main `deploy_minimax` [Paired 95% Boot CI] | vs `r14_s1_gen` | vs `r14_s2_jugg` | vs `r14_s3_tempo` | vs `r14_s4_early` | Stage-0D `DfaRef` Offside |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`exp_r14_self`** | `r14_s3_tempo` (`tempo`) | `healthy=True`, `u100=90.6%`, `upd90=20`, `peak=100.0%@U530`, `final=99.2%`, `AvgR=13.9` | **95.86%** `[94.54%, 97.12%]` *(paired, 200 seeds)* | `57.25%` (`229-0-171`, skew `+2.5pp`) | **30.63%** (`122-1-277`, skew `-1.25pp`) | `91.63%` (`366-1-33`, skew `+4.25pp`) | `99.50%` (`398-0-2`, skew `0.0pp`) | `86.25%` (`345-0-55`) |
| **`exp_r14_cross`** | `r14_s4_early` (`early`) | `healthy=True`, `u100=49.8%`, `upd90=230`, `peak=99.2%@U550`, `final=49.9%`, `AvgR=12.9` | **86.35%** `[84.78%, 87.90%]` *(paired, 200 seeds)* | `96.75%` (`387-0-13`, skew `+0.5pp`) | **32.00%** (`128-0-272`, skew `+2.0pp`) | `97.88%` (`391-1-8`, skew `-0.25pp`) | `94.38%` (`377-1-22`, skew `+1.75pp`) | `95.25%` (`381-0-19`) |

- **Exploiter H2H:** `exp_r14_cross` defeated `exp_r14_self` **`81.25%`** (`323-4-73`, `seat_skew_pp = -10.0pp`).
- **Key Orthogonality Insight:** Both fresh exploiters were trained exclusively against Post-Main `deploy_minimax` (`r14_s3_tempo` + `r14_s4_early` + `r11_g2_s2`), where `r14_s2_jugg` had `0%` weight. Consequently, BOTH exploiters over-specialized against R12–R14 tempo/early lines and walked straight into `r14_s2_jugg` (`69.38%` and `68.00%` wins for `r14_s2_jugg`!), which immediately promoted `r14_s2_jugg` to the #1 anchor (`45.02%`) of `End deploy_minimax`.

### 4.3 Selected Gen-5 Offside H2H Matrix (`400g` Mirrored, Row WR%)

| Row \ Col | `r13_s1_gen` | `r13_s2_jugg` | `r13_s3_tempo` | `exp_r13_self` | `exp_r13_cross` | `r14_s1_gen` | `r14_s2_jugg` | `r14_s3_tempo` | `r14_s4_early` | `exp_r14_self` | `exp_r14_cross` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`r14_s1_gen`** | 83.0% | 90.2% | 41.5% | 82.2% | 89.1% | — | 66.1% | 29.5% | 9.8% | 42.8% | 3.2% |
| **`r14_s2_jugg`** | 96.8% | 97.6% | 98.2% | 99.5% | 99.1% | 33.9% | — | 12.2% | 17.5% | **69.4%** | **68.0%** |
| **`r14_s3_tempo`** | 87.2% | 98.5% | 88.6% | 91.8% | 99.8% | 70.5% | 87.8% | — | 17.2% | 8.4% | 2.1% |
| **`r14_s4_early`** | 80.0% | 87.0% | 79.9% | 97.0% | 98.8% | 90.2% | 82.5% | 82.8% | — | 0.5% | 5.6% |

Notice the textbook rock-paper-scissors cycle among the 4 Gen-5 mains: `r14_s1_gen` beats `r14_s2_jugg` (`66.1%`), `r14_s3_tempo` beats `r14_s1_gen` (`70.5%`) and `r14_s2_jugg` (`87.8%`), `r14_s4_early` beats all three other Gen-5 mains (`82.5%–90.2%`) while losing to `r11_g2_s2` (`4.5%`) and `r12_s1` (`24.2%`), and `r14_s2_jugg` beats BOTH fresh Stage-3 exploiters (`69.4%`, `68.0%`)!

---

## 5. Stage 4 — Full 6-Dimension + Zero-Leakage `OOD25` + True Game-Sampled Ensemble Audit

All 9 subjects were evaluated under the identical Stage-0D `DfaRef` + `F-01` MOAB wake + `F-04` OOD25 harness (`scripts/eval_r14_multimap_suite.py --suites all,ood_ext`, `seed=144001`, `--sim2real`). **In-Pool** and **Strictly Held-Out** splits are strictly separated below.

### 5.1 Strictly Held-Out Zero-Leakage Multi-Map Generalization (`OOD25`, `seat=P0`, `2,500g` per subject)

| Subject | `OOD25` (`2500g`, W-D-L, Boot 95% CI) | `OOD9` (`900g`) | `OOD8` (`800g`) | `OOD7` (`700g`) | `OOD_EXT15` (`1500g`) | `battle_river` (`100g`) | `bloon_circles` (`100g`) | `battle_park` GM+PF (`100g`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`r14_s1_gen`** *(22-map, `D_map=48`)* | **95.84%** (`2396-0-104`) `[95.04, 96.60]` | **91.78%** (`826-0-74`) | **97.38%** (`779-0-21`) | **98.43%** (`689-0-11`) | **98.73%** (`1481-0-19`) | **90.00%** (`90-0-10`) | **47.00%** (`47-0-53`) | **89.00%** (`89-0-11`) |
| `r13_s1_gen` *(paired re-baseline, `D_map=0`)* | `91.56%` (`2289-0-211`) `[90.44, 92.60]` | `85.11%` (`766-0-134`) | `94.25%` (`754-0-46`) | `97.29%` (`681-0-19`) | `96.87%` (`1453-0-47`) | `73.00%` (`73-0-27`) | `12.00%` (`12-0-88`) | `70.00%` (`70-0-30`) |
| *Delta (`r14_s1_gen` − `r13_s1_gen`)* | **`+4.28 pp`** | **`+6.67 pp`** | **`+3.13 pp`** | **`+1.14 pp`** | **`+1.86 pp`** | **`+17.00 pp`** | **`+35.00 pp`** | **`+19.00 pp`** |
| `r14_s3_tempo` *(5-map, `D_map=48`)* | `81.48%` (`2036-2-462`) `[79.94, 83.00]` | `75.94%` (`683-1-216`) | `82.44%` (`659-1-140`) | `84.64%` (`592-1-107`) | `85.50%` (`1282-1-217`) | `67.00%` (`67-0-33`) | `24.00%` (`24-0-76`) | `71.00%` (`71-0-29`) |
| `r14_s2_jugg` *(5-map, `D_map=48`)* | `73.44%` (`1832-8-660`) `[71.70, 75.20]` | `70.44%` (`634-0-266`) | `79.25%` (`634-0-166`) | `84.29%` (`590-0-110`) | `77.03%` (`1152-7-341`) | `44.00%` (`44-0-56`) | `0.00%` (`0-0-100`) | `46.50%` (`46-1-53`) |
| `r14_s4_early` *(5-map, `D_map=48`)* | `60.66%` (`1512-9-979`) `[58.74, 62.56]` | `62.17%` (`557-5-338`) | `69.81%` (`556-5-239`) | `75.64%` (`528-3-169`) | `60.93%` (`912-4-584`) | `29.00%` (`28-2-70`) | `1.00%` (`1-0-99`) | `43.00%` (`43-0-57`) |
| `exp_r14_self` *(Offside-only `--mode 0`)* | `76.28%` (`1905-4-591`) `[74.60, 77.96]` | `72.00%` (`648-0-252`) | `80.88%` (`647-0-153`) | `86.57%` (`606-0-94`) | `80.80%` (`1210-4-286`) | `41.00%` (`41-0-59`) | `1.00%` (`1-0-99`) | `47.00%` (`47-0-53`) |
| `exp_r14_cross` *(Offside-only `--mode 0`)* | `24.70%` (`616-3-1881`) `[23.00, 26.42]` | `25.61%` (`230-1-669`) | `28.81%` (`230-1-569`) | `31.93%` (`223-1-476`) | `25.47%` (`381-2-1117`) | `7.00%` (`7-0-93`) | `0.00%` (`0-0-100`) | `5.00%` (`5-0-95`) |
| **`Post-Main deploy_minimax`** *(true sampled)* | `76.54%` (`1912-3-585`) `[74.86, 78.20]` | `70.72%` (`635-3-262`) | `78.44%` (`626-3-171`) | `81.64%` (`570-3-127`) | `81.33%` (`1220-0-280`) | `56.00%` (`56-0-44`) | `9.00%` (`9-0-91`) | `57.00%` (`57-0-43`) |
| **`End deploy_minimax`** *(true sampled)* | `71.52%` (`1783-10-707`) `[69.76, 73.28]` | `68.94%` (`619-3-278`) | `77.44%` (`618-3-179`) | `83.21%` (`581-3-116`) | `74.97%` (`1122-5-373`) | `37.00%` (`37-0-63`) | `1.00%` (`1-0-99`) | `43.00%` (`42-2-56`) |

*`r14_s1_gen` per-map outliers across all 25 unseen maps:* only 5 maps scored `< 95%` (`bloon_circles` `47.0%` [GM `24%` / PF `70%`], `battle_park` `89.0%` [GM `100%` / PF `78%`], `battle_river` `90.0%` [GM `94%` / PF `86%`], `mayan_temple` `91.0%` [GM `100%` / PF `82%`], `yin_yang` `94.0%`). All other 20/25 unseen maps scored `>= 97.0%`, with 12/25 at `100.0%`.

### 5.2 Stage-0D `DfaReferenceBot` (4-Map: In-Pool vs. Strictly Held-Out `battle_park`, `seat=P0`)

| Subject | `offside` (`400g`, **In-Pool**) | `concrete_alley` (`100g`, **In-Pool** for gen) | `water_hazard` (`100g`, **In-Pool** for gen) | `battle_park` (`100g`, **STRICTLY HELD-OUT**) |
| :--- | :--- | :--- | :--- | :--- |
| **`r14_s1_gen`** | **98.25%** (`393-0-7`) `[96.4, 99.2]` \| AvgR `14.15`, R18+ `3.5%`, R20+ `0.0%`, Farm `0.2%`, Max20+ `0.00` | **99.00%** (`99-0-1`) `[94.6, 99.8]` \| AvgR `17.94`, R18+ `74.0%`, R20+ `23.0%`, Farm `1.0%` | **88.00%** (`88-0-12`) `[80.2, 93.0]` \| AvgR `18.37`, R18+ `83.0%`, R20+ `2.0%`, Farm `9.0%` | **91.00%** (`91-0-9`) `[83.8, 95.2]` \| AvgR `30.87`, R18+ `99.0%`, R20+ `96.0%`, Farm `4.0%`, Max20+ `0.02` |
| `r13_s1_gen` *(re-baseline)* | `87.75%` (`350-2-48`) `[84.2, 90.6]` \| AvgR `15.74`, R18+ `38.0%`, R20+ `0.2%`, Farm `8.2%` | `2.00%` (`2-0-98`) `[0.6, 7.0]` \| AvgR `18.87`, R18+ `99.0%`, Farm `90.0%`, Max20+ `0.00` | `15.00%` (`15-0-85`) `[9.3, 23.3]` \| AvgR `18.25`, R18+ `96.0%`, Farm `78.0%` | `0.00%` (`0-0-100`) `[0.0, 3.7]` \| AvgR `18.90`, R18+ `99.0%`, R20+ `3.0%`, Farm `84.0%`, Max20+ `0.00` |
| `r14_s2_jugg` | **99.75%** (`399-0-1`) `[98.6, 100.0]` \| AvgR `13.05`, R18+ `0.8%`, Farm `5.2%` | `74.00%` (`74-0-26`) `[64.6, 81.6]` \| AvgR `13.31`, Farm `12.0%` *(unseen)* | `74.00%` (`74-0-26`) `[64.6, 81.6]` \| AvgR `13.30`, Farm `19.0%` *(unseen)* | `47.00%` (`47-0-53`) `[37.5, 56.7]` \| AvgR `13.61`, R18+ `1.0%`, Farm `40.0%`, Max20+ `0.00` |
| `r14_s3_tempo` | **100.00%** (`400-0-0`) `[99.1, 100.0]` \| AvgR `14.08`, R18+ `0.5%`, Farm `0.0%` | `57.00%` (`57-0-43`) `[47.2, 66.3]` \| AvgR `14.10`, Farm `2.0%` *(unseen)* | `62.00%` (`62-0-38`) `[52.2, 70.9]` \| AvgR `14.81`, Farm `1.0%` *(unseen)* | `39.00%` (`39-0-61`) `[30.0, 48.8]` \| AvgR `14.99`, R18+ `7.0%`, R20+ `4.0%`, Farm `0.0%` |
| `r14_s4_early` | **98.75%** (`395-0-5`) `[97.1, 99.5]` \| AvgR `14.15`, R18+ `0.5%`, Farm `0.0%` | `0.00%` (`0-0-100`) `[0.0, 3.7]` \| AvgR `14.15` *(unseen)* | `7.00%` (`7-0-93`) `[3.4, 13.8]` \| AvgR `14.44` *(unseen)* | `2.00%` (`2-0-98`) `[0.6, 7.0]` \| AvgR `14.45`, R18+ `0.0%`, Farm `0.0%` |
| `exp_r14_self` | `87.75%` (`351-0-49`) `[84.2, 90.6]` \| AvgR `15.50`, R18+ `26.2%`, Farm `3.5%` | `26.00%` (`26-0-74`) \| AvgR `14.51` | `14.00%` (`14-0-86`) \| AvgR `15.00` | `6.00%` (`6-0-94`) `[2.8, 12.5]` \| AvgR `14.81`, R18+ `10.0%`, Farm `4.0%` |
| `exp_r14_cross` | `95.00%` (`380-0-20`) `[92.4, 96.7]` \| AvgR `14.31`, R18+ `2.0%`, Farm `0.0%` | `0.00%` (`0-0-100`) \| AvgR `14.14` | `2.00%` (`2-0-98`) \| AvgR `14.09` | `0.00%` (`0-0-100`) `[0.0, 3.7]` \| AvgR `14.25`, R18+ `0.0%`, Farm `0.0%` |
| **`Post-Main deploy_minimax`** | **95.12%** (`380-1-19`) `[92.6, 96.8]` \| AvgR `14.22`, R18+ `6.2%`, Farm `0.5%` | `30.00%` (`30-0-70`) \| AvgR `14.43` | `39.00%` (`39-0-61`) \| AvgR `14.85` | `17.50%` (`17-1-82`) `[11.3, 26.1]` \| AvgR `14.96`, R18+ `8.0%`, R20+ `4.0%`, Farm `0.0%` |
| **`End deploy_minimax`** | **97.50%** (`390-0-10`) `[95.5, 98.6]` \| AvgR `13.84`, R18+ `7.0%`, Farm `5.5%` | `44.00%` (`44-0-56`) \| AvgR `14.31`, Farm `11.0%` | `41.00%` (`41-0-59`) \| AvgR `14.19`, Farm `20.0%` | `25.00%` (`25-0-75`) `[17.6, 34.3]` \| AvgR `14.69`, R18+ `11.0%`, R20+ `0.0%`, Farm `25.0%` |

### 5.3 Offside 10-Bot Gauntlet (In-Pool), Strictly Held-Out 3-HO V4 + `baked_W`, and Held-Out R16–R28 Forks

| Subject | Offside 10-Bot Gauntlet (`2000g`, **In-Pool**, seat=P0) | Strictly Held-Out 3-HO V4 (`400g` mirr. each) | `baked_W` (`400g` mirr.) | Held-Out R16–R28 Forks vs `c3_t256_fork25` (`400g` mirr.) | Held-Out R16–R28 Forks vs `v5_randlock_anchor` (`400g` mirr.) |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **`r14_s1_gen`** | **99.65%** (`1993-0-7`) `[99.28, 99.83]`, Worst `FAO 98.5%`, AvgR `14.39`, R18+ `31.4%`, Farm `0.7%`, Max20+ `0.00` | **Mean 90.21%** (`\|skew\| 1.42pp`): `c3_t128` `91.00%` `[88.3, 93.5]` (`-2.0pp`), `e2_cross` `99.75%` `[99.3, 100.0]` (`-0.5pp`), `s1_st2` `79.88%` `[75.9, 83.8]` (`-1.75pp`) | **100.00%** (`400-0-0`, `0.0pp`) | **88.00%** (`352-0-48`) `[84.8, 91.3]`, skew `+1.0pp`, AvgR `25.98`, R25+ `60.5%`, **SMFC/g `7.61`**, **GZ/g `0.17`** | **62.00%** (`248-0-152`) `[57.5, 66.5]`, skew `+11.0pp`, AvgR `30.28`, R25+ `70.5%`, **SMFC/g `18.07`**, **GZ/g `0.15`** |
| `r13_s1_gen` *(re-baseline)* | **99.80%** (`1996-0-4`) `[99.49, 99.92]`, Worst `Greedy 98.5%`, AvgR `13.58`, R18+ `15.3%`, Farm `4.0%`, Max20+ `0.00` | **Mean 98.00%** (`\|skew\| 1.00pp`): `c3_t128` `95.25%` (`-2.5pp`), `e2_cross` `99.50%` (`0.0pp`), `s1_st2` `99.25%` (`+0.5pp`) | **100.00%** (`400-0-0`, `0.0pp`) | `79.00%` (`316-0-84`) `[75.0, 83.0]`, skew `+9.0pp`, AvgR `24.72`, R25+ `56.8%`, SMFC/g `5.13`, GZ/g `0.13` | `45.75%` (`183-0-217`) `[40.5, 51.0]`, skew `+5.5pp`, AvgR `27.32`, R25+ `70.8%`, SMFC/g `9.73`, GZ/g `0.12` |
| `r14_s2_jugg` | `98.58%` (`1971-1-28`) `[97.95, 99.01]`, Worst `GM 94.0%`, AvgR `15.46`, R18+ `40.4%`, Farm `2.9%`, Max20+ `0.00` | Mean `83.54%` (`\|skew\| 4.42pp`): `c3_t128` `76.62%` (`-2.25pp`), `e2_cross` `87.25%` (`+7.5pp`), `s1_st2` `86.75%` (`+3.5pp`) | `99.75%` (`399-0-1`, `+0.5pp`) | `77.00%` (`307-2-91`) `[73.1, 80.9]`, skew `-2.0pp`, AvgR `24.40`, R25+ `53.2%`, SMFC/g `4.43`, GZ/g `0.04` | `35.00%` (`140-0-260`) `[30.3, 39.8]`, skew `+15.0pp`, AvgR `25.63`, R25+ `60.5%`, SMFC/g `6.04`, GZ/g `0.03` |
| `r14_s3_tempo` | `97.75%` (`1955-0-45`) `[97.00, 98.31]`, Worst `Greedy 85.5%`, AvgR `14.01`, R18+ `22.3%`, Farm `0.4%`, Max20+ `0.00` | Mean `83.33%` (`\|skew\| 5.00pp`): `c3_t128` `85.38%` (`-6.25pp`), `e2_cross` `86.00%` (`-6.0pp`), `s1_st2` `78.62%` (`+2.75pp`) | **100.00%** (`400-0-0`, `0.0pp`) | **86.50%** (`346-0-54`) `[83.0, 89.8]`, skew `+7.0pp`, AvgR `25.78`, R25+ `59.2%`, SMFC/g `7.29`, GZ/g `0.07` | `54.75%` (`219-0-181`) `[49.8, 59.8]`, skew `+7.5pp`, AvgR `29.61`, R25+ `71.2%`, **SMFC/g `18.50`**, GZ/g `0.10` |
| `r14_s4_early` | `97.60%` (`1951-2-47`) `[96.83, 98.19]`, Worst `CBM 94.5%`, AvgR `11.83`, R18+ `0.0%`, Farm `1.8%`, Max20+ `0.00` | **Mean `25.50%`** *(weak!)* (`\|skew\| 1.67pp`): `c3_t128` `43.00%`, `e2_cross` `27.50%`, `s1_st2` `6.00%` | **100.00%** (`400-0-0`, `0.0pp`) | `64.75%` (`259-0-141`) `[60.0, 69.3]`, skew `+3.5pp`, AvgR `23.02`, R25+ `46.0%`, SMFC/g `2.04`, GZ/g `0.03` | `45.00%` (`180-0-220`) `[40.0, 50.0]`, skew `+7.0pp`, AvgR `23.43`, R25+ `44.8%`, SMFC/g `2.65`, GZ/g `0.03` |
| `exp_r14_self` | `95.28%` (`1905-1-94`), Worst `Greedy 79.2%`, AvgR `15.01`, Farm `6.0%` | Mean `90.25%` (`\|skew\| 3.50pp`): `90.50%`, `88.00%`, `92.25%` | **100.00%** (`400-0-0`) | `84.75%` (`339-0-61`) `[81.3, 88.3]`, skew `+8.5pp`, AvgR `25.30`, R25+ `57.2%`, SMFC/g `5.95`, GZ/g `0.10` | `40.00%` (`160-0-240`) `[35.3, 45.0]`, skew `0.0pp`, AvgR `27.93`, R25+ `66.0%`, SMFC/g `12.46`, GZ/g `0.07` |
| `exp_r14_cross` | `51.98%` (`1039-1-960`), Worst `GM 16.0%`, AvgR `11.39`, Farm `0.5%` | Mean `40.04%` (`\|skew\| 4.08pp`): `58.00%`, `41.62%`, `20.50%` | `99.25%` (`397-0-3`) | `57.00%` (`228-0-172`) `[51.8, 62.0]`, skew `+5.0pp`, AvgR `22.93`, R25+ `43.8%`, SMFC/g `1.82`, GZ/g `0.04` | `33.88%` (`135-1-264`) `[29.3, 38.6]`, skew `+7.3pp`, AvgR `22.58`, R25+ `38.2%`, SMFC/g `1.81`, GZ/g `0.04` |
| **`Post-Main deploy_minimax`** *(true sampled)* | `97.40%` (`1948-0-52`) `[96.61, 98.01]`, Worst `Greedy 87.5%`, AvgR `13.76`, R18+ `20.8%`, Farm `0.4%`, Max20+ `0.00` | Mean `67.79%` (`\|skew\| 3.75pp`): `c3_t128` `74.62%` (`-4.75pp`), `e2_cross` `66.00%` (`+2.0pp`), `s1_st2` `62.75%` (`-4.5pp`) | `99.75%` (`399-0-1`, `-0.5pp`) | `68.00%` (`272-0-128`) `[63.5, 72.3]`, skew `-2.0pp`, AvgR `24.30`, R25+ `52.8%`, SMFC/g `4.27`, GZ/g `0.07` | `45.62%` (`182-1-217`) `[40.9, 50.5]`, skew `+9.25pp`, AvgR `25.65`, R25+ `53.8%`, SMFC/g `8.36`, GZ/g `0.06` |
| **`End deploy_minimax`** *(true sampled)* | **98.45%** (`1969-0-31`) `[97.81, 98.91]`, Worst `Greedy 95.0%`, AvgR `14.03`, R18+ `24.2%`, Farm `1.1%`, Max20+ `0.00` | Mean `64.12%` (`\|skew\| 1.42pp`): `c3_t128` `66.25%` (`-1.5pp`), `e2_cross` `65.50%` (`+1.0pp`), `s1_st2` `60.62%` (`-1.75pp`) | **100.00%** (`400-0-0`, `0.0pp`) | `68.50%` (`274-0-126`) `[63.8, 72.8]`, skew `-3.0pp`, AvgR `23.66`, R25+ `49.2%`, SMFC/g `3.17`, GZ/g `0.05` | `38.00%` (`150-4-246`) `[33.5, 42.8]`, skew `+12.5pp`, AvgR `24.54`, R25+ `51.0%`, SMFC/g `4.50`, GZ/g `0.06` |

---

## 6. Brutally Honest Diagnostics & Concrete R15 Recommendations

### What Worked (Keep Unchanged in R15)
1. **`D_map=48` Single-Linear Residual + 22-Map Zero-Leakage Pool (`r14_s1_gen`):** Unquestionable win. Delivered `+4.28 pp` `OOD25` (`95.84%`), `+17 pp` `battle_river`, `+35 pp` `bloon_circles`, `+91 pp` held-out `battle_park` Stage-0D `DfaRef`, and `+16.25 pp` vs `v5_randlock_anchor` forks (`62.00%`) with zero reward shaping and zero OOD25 leakage.
2. **Dual-LP Blended `train_meta` (`dual_weight=0.70, qre_tau=0.12, min_floor=0.01`):** Completely solved R13's vanilla-QRE starvation bug (`exp_r13_cross` jumped from `3.6%` to `22.0%`), enabling simultaneous closure of BOTH R13 exploiters and cutting End `deploy_minimax` from `78.35%` -> `63.56%`.
3. **150-Update `mode=27` Auto-Polish Valve:** Rescued `r14_s4_early` from `86.68%` 10-Bot (`59.0%` GM) to `97.38%` (`98.5%` GM) and `99.75%` Stage-0D `DfaRef` in ~4 minutes, directly enabling `r14_s4_early`'s `35.53%` anchor role in the `63.56%` `End deploy_minimax` ensemble.

### What Must Be Fixed in R15 (Prioritized)
1. **P0 — Eliminate the Offside-Minimax vs. Multi-Map/V4 Bifurcation (Broaden ALL Orthogonal Mains):**
   - **Root cause:** `r14_s2_jugg`, `r14_s3_tempo`, and `r14_s4_early` used `v4_frac=0.0` and only 5 maps (`28× offside + 4 peers`), causing `End deploy_minimax` to drop to `71.52%` `OOD25` and `64.12%` 3-HO V4 (`r14_s4_early` alone was `25.50%` 3-HO V4 and `0.00%` on `concrete_alley` DfaRef).
   - **R15 fix:** Give EVERY Gen-6 main (1) `--v4-league-frac 0.06` against the V4 sparring pool AND (2) a balanced `M=32` zero-leakage multi-map pool (e.g., `16× offside + 16 diverse non-OOD25 peers` for specialists, `11× offside + 21 peers` for the generalist), plus add a **mandatory vetting gate** of `3-HO V4 >= 75%` and `OOD9 >= 80%` for generalist/deploy eligibility (or explicitly maintain two deployed bundles: `deploy_bundle_offside.json` vs `deploy_bundle_multimap.json`, where `r14_s1_gen` is ALREADY a `95.84% OOD25` / `91.0% battle_park DfaRef` production multi-map champion today).
2. **P1 — Close the Remaining `exp_r14_self` / `exp_r14_cross` Cycle & Target `End deploy_minimax <= 58%`:**
   - R15 Pre-Main `train_meta` (computed directly from the 16-member End matrix via `solve_blended_train_meta`) places tight attacker mass on `exp_r14_self` (`q*=35.7%`), `r14_s4_early` (`33.1%`), `r14_s3_tempo` (`20.8%`), and `r12_s1` (`10.5%`), plus `exp_r14_cross` via QRE.
   - Train Gen-6 orthogonal mains seeded from `r14_s1_gen`, `r14_s2_jugg`, `r14_s3_tempo`, and `exp_r14_cross` (or `r14_s4_early`) against this exact blended `train_meta` so `r14_s1_gen`'s lineage learns to defend `r14_s4_early` / `exp_r14_cross` early R12–R13 pressures while keeping its `95.8%+ OOD25` strength.
3. **P2 — Investigate `v5_randlock_anchor` Fork Seat Skew (`+11pp` to `+15pp`):**
   - Across `r14_s1_gen` (`+11.0pp`), `r14_s2_jugg` (`+15.0pp`), and `End deploy_minimax` (`+12.5pp`), R16–R28 forks against `v5_randlock_anchor` exhibit a systematic positive P0 seat skew despite identical mirrored snapshot pairs (`seed_ab == seed_ba`). Inspect whether `v5_randlock_anchor` (1103-dim `has_ep_locked_feature=True`) or fork snapshot P0/P1 burn-in asymmetry drives that skew before R15.
4. **P3 — `bloon_circles` & Pure-RL Farm Progression (`Max 2-0+`):**
   - `r14_s1_gen` lifted `bloon_circles` from `12%` -> `47%` (`70%` vs ProFarm, `24%` vs Grandmaster), proving `D_map=48` can learn circular-loop geometry without ever seeing `bloon_circles`. Adding 1–2 zero-leakage loop/short-path `POOL_RESERVE` maps (e.g., `patch`, `moon_landing`, `pinball_wizard`) to the Gen-6 training pool should push `bloon_circles` past `75%` and `OOD25` past `97%` without leaking a single `OOD25` map.
   - Pure-RL policies remain overwhelmingly zero-farm (`Max 2-0+ = 0.00` on Offside) because R13–R18 eco-dart aggression beats current opponents without needing Banana Farms; only longer maps (`battle_park` DfaRef, AvgR `30.87`) show early farming (`4%–40%` Farm).

---

## 7. Key Artifacts & Provenance Paths

- **Campaign Orchestrator:** `scripts/run_r14_gen5.py`
- **Seed Manifest & Payoff Cache:** `logs/r14_gen5/seed_manifest.json`, `logs/r14_gen5/payoff_cache.json`
- **Solved Equilibrium & Deploy Bundles:**
  - `logs/r14_gen5/train_meta_pre_main.json`
  - `logs/r14_gen5/payoff_post_main_deploy_minimax.json` & `logs/r14_gen5/deploy_bundle_post_main.json` *(CPU verified)*
  - `logs/r14_gen5/payoff_end_deploy_minimax.json` & `logs/r14_gen5/deploy_bundle_end.json` *(CPU verified)*
- **Stage Summaries & Forensics:**
  - `logs/r14_gen5/stage1_mains_summary.json`, `logs/r14_gen5/stage2_summary.json`, `logs/r14_gen5/stage3_summary.json`, `logs/r14_gen5/stage4_summary.json`
  - `logs/r14_gen5/forensic_r14_s2_jugg_vs_exp_r13_cross_20g.md`, `logs/r14_gen5/forensic_r14_s3_tempo_vs_exp_r13_self_20g.md`
- **Stage 4 Audits (`OOD25` + 6-Dim):** `logs/r14_gen5/audit/audit_*.{json,md}`
- **Checkpoints:** `checkpoints_r14_gen5/{r14_s1_gen,r14_s2_jugg,r14_s3_tempo,r14_s4_early,exp_r14_self,exp_r14_cross}/latest.pt` and `checkpoints_r14_gen5/end_league/`
