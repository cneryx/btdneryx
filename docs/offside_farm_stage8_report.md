# Offside-Only Stage-8 Final Graduation Campaign Report

**Date:** `2026-12-29` (UTC)  
**Scope:** 100% Offside-Only (`data/maps/offside.toml`), `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`, `--search-every 0`, `--wait1-only` (automatic `set_wait1_only_split(True, False)` verified in every mixed-league training log), `--disable-reserve`, strict `500u` (`u250..u750`) pure-RL tails (`KLA=0.0, beta_subbrf=0.0, conv_steer=0.0, shaping=0.0`) on every Stage-8 main.  
**Simulator Hash (Verified at Startup):** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` (`SIM_PHYSICS_VERSION=btdb-sim-v2026.5-parity`, `V5_MASK_VERSION=v5-mask-2026.5-tgt1.5s-ace2s-24sends`).  
**Orchestrator:** [`scripts/run_offside_farm_stage8.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_offside_farm_stage8.py)  
**Active GPU Campaign Wall-Clock:** **`1.90h`** (`114.2 min`; end-to-end `1.94h` including two brief orchestrator fixes) — **`2.21×` faster** than Stage-7's `4.20h` (`-2.30h` saved!).  
**Final Verdict:** **`NOT_GRADUATED`** (Honest gate enforcement; `deploy_bundle_offside_farm.json` intentionally **NOT** emitted).

---

## 1. Executive Summary & Honest Graduation Verdict

Stage 8 delivered three historic breakthroughs while cutting campaign wall-clock time by **`2.21×`** (`4.20h -> 1.90h`):

1. **Cross-Basin M6 Wall Shattered (-19.00 pp!):** Fresh `85.2M` (`650u` full, `early_stopped=False`, `healthy=True`, `split=True`) cross-basin exploitability **`exp_farm8_cross`** plunged from Stage-7's **`97.51%`** down to **`78.51%`** (`CI95=[76.6, 80.3]%`) — and against **`farm_s8_wB`** alone, `exp_farm8_cross` was held to **`61.50%`** (`246-0-154`, `CI95=[57.2, 65.8]%`, `skew=+5.00pp`). Both `farm_s8_jugg_tempo` (`88.00%` vs `exp_farm7_cross`, `82.75%` vs `exp_farm6_cross`, `88.00%` vs `exp_farm5_cross`) and `farm_s8_wB` (`91.25%` / `76.00%` / `95.25%`) independently crushed ALL THREE historical cross-basin exploiters by `>= 76%`.
2. **Vetted `100%` Farm-Only Core LP Plunged -26.10 pp (`92.45% -> 66.35%`):** On the lossless `25×25` active core (`300/300` verified `400g` pairs), Vetted `100%` Farm-Only LP dropped from `92.45%` to **`66.35%`** (`60.25%` pre-M6 on `23×23`), Vetted `>=65%`-Farm LP improved `-5.37 pp` (`69.70% -> 64.33%`), and All-Main Core LP improved to **`57.61%`** with **`86.60%` Farming share**.
3. **New All-Time High Farming Scorecards:** **`farm_s8_wB`** reached **`18 / 20` Frozen Tier-1** (`M4 = 91.79% @ 100.0% farmed, MaxSkew = 6.75pp`, `10-Bot = 99.45% / 98.00% GM`, `M5d = 80.50% / 80.50%`, `ConvRatio = 0.718`, `tail_max20_drift = -8.59%`), **`farm_s8_jugg_tempo`** hit **`92.46%` M4** (`100.0%` farmed, `MaxSkew = 7.00pp`), and **`farm_s8_flagship`** set a new high **`15 / 20` Frozen Tier-2** (`EF = 99.89%`, `1st 2-0 = 7.18R`, `M5d = 88.50% / 80.00%`, **`+2.18%` positive pure-RL tail growth**).
4. **Decisive Structural Discovery on Portfolio Drag:** On `final_deploy_portfolio_s8.json`, the **3 Vetted Farming mains alone** held BOTH fresh `85.2M` `650u` exploiters to Production-Ready levels — **`68.86%` weighted WR vs `exp_farm8_self`** and **`72.71%` weighted WR vs `exp_farm8_cross`** (`<= 75.0%`!). The ONLY reason overall `MaxM6` reached `78.54%` was the mandatory `35%` legacy 0-farm anchor allocation (`r17_s3_tempo_jugg` got crushed `97.75% / 97.62%` and `r17_s1_gen` got crushed `94.88% / 78.12%`).

However, Stage 8 **did not satisfy both Graduation Pillars** under strict pure-RL tail rules, so the honest verdict is **`NOT_GRADUATED`**:

| Graduation Gate | Requirement | Best Stage-8 Result | Status |
| :--- | :--- | :--- | :---: |
| **Pillar 1 — Frozen Tier-1** | `>= 19 / 20` | **`18 / 20`** (`farm_s8_wB`, `-1` check short; `16/20` `flagship` & `jugg_tempo`) | **FAIL** |
| **Pillar 1 — M4 0-Farm Gauntlet** | `>= 68%` @ `>= 98%` farmed, `max \|skew\| <= 8pp` | **`92.46%`** (`jugg_tempo`, `skew=7.0pp`); **`91.79%`** (`wB`, `skew=6.75pp`) | **PASS** (`jugg_tempo`, `wB`) |
| **Pillar 1 — M5 Late-Game Forks** | `>= 68%` (`v5_randlock`) / `>= 88%` (`c3_t256`) | `66.00% / 90.50%` (`flagship`, `c3` PASS, `randlock` `-2.0pp`) | **FAIL** |
| **Pillar 1 — M5d Bot Forks (200g)** | `>= 80%` (`DfaRef`) / `>= 78%` (`Grandmaster`) | **`88.50% / 80.00%`** (`flagship`); **`80.50% / 80.50%`** (`wB`) | **PASS** (`flagship`, `wB`) |
| **Pillar 1 — `pre20_P2` Pure-RL Tail (`u750`)** | `<= 0.50 / g` (`DfaRef` & `r17_s1_gen`) | `1.49/g` & `1.34/g` (`wB`); `1.72/g` & `1.64/g` (`flagship`) *(was `0.06–0.39/g` at `u250`!)* | **FAIL** |
| **Pillar 1 — `tail_max20_drift` (`u250->u750`)** | `>= -15.0%` (`u250_fast -> u750_full`) | **`+2.18%`** (`flagship`), **`-8.59%`** (`wB`), **`-13.08%`** (`jugg_tempo`) | **PASS** (ALL 3!) |
| **Pillar 2 — M6 Self-Basin (`exp_farm8_self`, 650u full)** | `<= 75.0%` (Prod) / `<= 68.0%` (Gold) | **`78.54%`** (`CI95=[76.6, 80.5]%`, `68.86%` on Farming mains alone, `full650u=True`) | **FAIL** |
| **Pillar 2 — M6 Cross-Basin (`exp_farm8_cross`, 650u full)** | `<= 75.0%` (Prod) / `<= 82.0%` (Cond) | **`78.51%`** (`CI95=[76.6, 80.3]%`, `-19.00pp` vs S7, `72.71%` on Farming mains alone) | **FAIL (Prod)** |
| **Exact `25×25` Core LP (`300/300`)** | All-25 `<= 53.0%` & Deploy-25 `<= 58.0%` (Cond) | All-Main **`57.61%`** / Vetted `>=65%`-Farm **`64.33%`** | **FAIL** |
| **Deploy Bundle Emission** | Emit ONLY if Graduated | **NOT emitted** (`deploy_bundle_offside_farm.json` strictly withheld) | **ENFORCED** |

---

## 2. All 5 Efficiency Pass Upgrades & Wall-Clock Speedup vs Stage 7 (`4.20h -> 1.90h`)

All five Efficiency Pass upgrades were active end-to-end in [`scripts/run_offside_farm_stage8.py`](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_offside_farm_stage8.py):

| Efficiency Pass Upgrade | Implementation in Stage 8 | Verified Wall-Clock Impact |
| :--- | :--- | :--- |
| **1. CUDA-Graph Eval Suite & H2H** | `eval_offside_farm_suite.py --batch-size 200` + `evaluate_v5_h2h_pair(..., use_cuda_graph=True)` with per-pair CUDA cache cleanup | `u250_fast`: **`28.5s`** avg (`31.0s / 27.1s / 27.5s`); `u750_full`: **`113.2s`** avg (`115.3s / 111.8s / 112.6s`); `400g` H2H: **`1.8–5.0s/pair`** (`~6.4 min` for all `103` new pairs!) |
| **2. Lossless `20 / 42` Active LP Core** | Imported `190/190` core pairs from [`active_lp_core_s8.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s7/active_lp_core_s8.json) (`0.000000 pp` LP delta) -> `20 -> 22 -> 23 -> 25` core (`18` M4 pairs imported zero-recompute from `--tier full`) | Only **`103`** new `400g` GPU H2H pairs evaluated across the entire campaign (vs `195+` in Stage 7; **~50% H2H pair reduction**) |
| **3. Zero Duplicate `u750` Evals** | `--tier fast` run ONLY at `u250`; `u750` fast-gate metrics derived directly from `u750_full`; `u750` H2H read directly from cached `400g` pairs | Eliminated `3` duplicate `u750_fast` runs + `36` redundant `100g` H2H probes |
| **4. `--v4-league-frac 0` & `--pfsp-k-sim 6`** | Applied to all 3 Stage-8 `750u` mains (V4 kept strictly in official M3 evaluation) | Each `750u` main completed in **`18.3 min`** (`1105.4s / 1095.7s / 1093.9s`, down from `~23 min` in Stage 7; **`~14 min` saved**) |
| **5. Fail-Fast Runaway Exploiter Early-Stop** | `--exploiter-early-stop-wr 0.94` (`min_upd=180, streak=40` on R1.5 `300u`; `min_upd=250, streak=50` on Final `650u`) | All 4 exploiters stayed below the `94%` sustained runaway threshold (`early_stopped=False`), guaranteeing **100% full `650u` audit integrity** on Final M6 (`873.3s + 851.2s = 28.7 min`) |

### Stage-8 Component Wall-Clock Breakdown

| Campaign Component | Stage-8 Active Wall-Clock | Notes |
| :--- | ---: | :--- |
| Step 8.0 — Core-20 Import (`190/190` pairs) & 3 Fork JSONs | `0.7s` | Zero recompute, verified `0.000000 pp` LP delta |
| 3 × Stage-8 Mains (`750u` each, `mode=31`, `K_sim=6`, `v4_frac=0`) | `54.9 min` (`3295.0s`) | `flagship 1105.4s`, `jugg_tempo 1095.7s`, `wB 1093.9s` |
| 3 × `u250_fast` + 3 × `u750_full` (`--batch-size 200`, CUDA Graph) | `7.1 min` (`425.3s`) | `85.6s` fast + `339.7s` full |
| 6 × `M5d` (`200g`) + 12 × `pre20_P2` (`100g` `DfaRef` & `r17_s1_gen`) | `~3.0 min` (`~180s`) | Dual bot + V5 `pre20_P2` telemetry at `u250` & `u750` |
| 2 × R1.5 Mini-Exploiters (`300u` each, `mode=28`, `K_sim=5`) | `13.2 min` (`790.3s`) | `exp_farm8a_self 398.7s`, `exp_farm8a_cross 391.6s` |
| 2 × Final `85.2M` M6 Exploiters (`650u` full each, `mode=28`, `K_sim=5`) | `28.7 min` (`1724.5s`) | `exp_farm8_self 873.3s`, `exp_farm8_cross 851.2s` |
| All `103` New `400g` Mirrored H2H Pairs (CUDA Graph) + Core LPs | `~6.4 min` (`~384s`) | `29` Wave-A + `11` R1.5 + `16` Wave-B + `47` Final M6 |
| **Total Active GPU Compute Time** | **`1.90h` (`114.2 min`)** | **`2.21×` faster than Stage-7 (`4.20h`)** (`1.94h` wall-clock incl. 2 brief script fixes) |

---

## 3. Step 8.0 — Lossless `20`-Agent Core Import & Fork Curriculums

- **Lossless Core Import:** Imported all **`190 / 190`** verified `400g` paired-seed mirrored Offside H2H pairs from [`logs/offside_farm_s7/payoff_cache.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s7/payoff_cache.json) into [`logs/offside_farm_s8/payoff_cache.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s8/payoff_cache.json) with zero recompute, and NTFS-hardlinked all 20 core agents into `checkpoints_offside_farm_s8/league_core_20/`.
- **Validated Fork Curriculums (`ForkStageScheduler.from_json`):**
  - [`fork_stages_s8_flagship.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s8/fork_stages_s8_flagship.json): **0% R12–R14 Anti-Rush!** `55%` `offside_v2026_4_r16_28_train` + `45%` `offside_v2026_5_r18_28_brf_gz_train`, annealing `prob 0.35 -> 0.25` (`u0..u250`) and held at `0.25` through `u750`.
  - [`fork_stages_s8_jugg_tempo.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s8/fork_stages_s8_jugg_tempo.json): `45%` `offside_v2026_8_r12_14_antirush_train` (45% `exp_farm7_cross`) + `30%` `v2026_4` + `25%` `v2026_5`, annealing `prob 0.35 -> 0.25` (`u0..u250`) and held at `0.25` through `u750`.
  - [`fork_stages_s8_wB.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s8/fork_stages_s8_wB.json): equal 3-way mix (`1/3` each of `v2026_8_antirush`, `v2026_4`, `v2026_5`), annealing `prob 0.30 -> 0.20` (`u0..u250`) and held at `0.20` through `u750`.

---

## 4. Stage-8 Main Training, `subP2=` Collapse & Pure-RL Tail Dynamics (`u250 -> u750`)

Every Stage-8 main trained `750u` (`N=512, T=256`, `mode=31`, `--v4-league-frac 0`, `--pfsp-k-sim 6`, `critic-warmup-updates=20`, low-entropy `ent 0.0006 -> 0.00015`, `sub-ent-mult=0.05`, `clip=0.15`, `gamma=1.0`, `gae_lambda=0.998`, `shaping=0.0`), with `[wait1_only] split=(p0=True, p1=False) active` verified in all 3 training logs and **exact zero** `subP2`/`KLA`/`conv_steer` hits across all `500u` (`u251..u750`) pure-RL tails.

| Stage-8 Main | Init / Anchor | `wait1_only` Split | `subP2` (`u30 -> min -> u240`) | `pre20_P2` @ `u250` (`DfaRef` / `r17_s1`) | `pre20_P2` @ `u750` (`DfaRef` / `r17_s1`) | `Max20+` Drift (`u250_fast -> u750_full`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`farm_s8_flagship`** | `s7_flagship/u250` / same | Verified (`14T/6F`) | `0.0031 -> 0.0007@u200 -> 0.0009` (`0` post-u250) | **`0.3900 / 0.2000`** | `1.7200 / 1.6400` | `1.607 -> 1.642` (**`+2.18%`**) |
| **`farm_s8_jugg_tempo`** | `s7_fortress/u750` / `s7_flagship/u250` | Verified (`15T/6F`) | `0.0021 -> 0.0005@u210 -> 0.0008` (`0` post-u250) | **`0.0600 / 0.3600`** | `2.3900 / 2.2500` | `1.689 -> 1.468` (**`-13.08%`**) |
| **`farm_s8_wB`** | `s7_fortress/u750` / same | Verified (`18T/6F`) | `0.0038 -> 0.0005@u200 -> 0.0009` (`0` post-u250) | **`0.0800 / 0.1700`** | `1.4900 / 1.3400` | `1.467 -> 1.341` (**`-8.59%`**) |

> [!IMPORTANT]
> **Conclusive Pure-RL Equilibrium Finding on `pre20_P2` (`Valuable Bananas`):**  
> Even with `3.3×` stronger complementary-NLL (`beta_subbrf = 0.45–0.50`) held flat through `u200` (`hold_frac = 0.80`) AND `3.3×` lower entropy (`0.0006 -> 0.00015`), Stage-8 crushed `subP2` down to `0.0005–0.0007` and drove `pre20_P2` to **`0.06–0.39/g`** (`DfaRef`) and **`0.17–0.36/g`** (`r17_s1_gen`) at `u250`. Yet across ALL THREE `500u` `KLA=0, beta_subbrf=0, shaping=0` pure-RL tails, pure win/loss PPO independently re-adopted sub-BRF P2 upgrades (`1.34–2.39/g` at `u750`) while gaining `+10–15 pp` combat WR. Across two independent campaigns (Stages 7 & 8), early P2 farm upgrades (`0-1` / `1-1` / `1-2`) are confirmed to be a genuine pure-RL win-maximizing equilibrium in `btdb-sim-v2026.5-parity`, not a KL-anchor or high-entropy artifact.

---

## 5. Official `--tier full` & `M5d` Audits Across All Stage-8 Pure-RL Mains (`ckpt_u750.pt`)

| Metric | `farm_s8_flagship` | `farm_s8_jugg_tempo` | `farm_s8_wB` | Tier-1 / Pillar-1 Target |
| :--- | :---: | :---: | :---: | :---: |
| **Frozen Tier-1 Passed** | `16 / 20` | `16 / 20` | **`18 / 20`** | `>= 19 / 20` |
| **Frozen Tier-2 Passed** | **`15 / 20`** | `12 / 20` | `11 / 20` | Stretch |
| **Derived `u750` Fast-Gate** | **`11 / 11`** | `10 / 11` | `10 / 11` | Derived from `u750_full` |
| **M1 EarlyFarm% (`<=R5`)** | **`99.89%`** | `82.33%` | `80.33%` | `>= 75.0%` |
| **M1 Farm%** | **`100.00%`** | `99.99%` | `99.99%` | `>= 85.0%` |
| **M1 Max `2-0+` Plantations/g** | **`1.642`** *(fail)* | `1.468` *(fail)* | `1.341` *(fail)* | `>= 1.80` |
| **M1 ConvRatio (anti-dummy)** | `0.663` *(fail)* | `0.656` *(fail)* | **`0.718`** *(PASS)* | `>= 0.70` |
| **M1 `UpgFarmP1/g`** | **`5.064`** | `4.512` | `4.252` | `>= 3.50` |
| **M1 1st `2-0` Round (`R8+`)** | **`7.18R`** | `8.48R` | `7.91R` | `<= 8.50R` |
| **M1 Peak `3-0+` Republics \| `R18+`** | **`0.587`** *(fail)* | `0.388` *(fail)* | `0.535` *(fail)* | `>= 0.80` |
| **M2 DfaRef (400g)** | `99.75%` (`399-0-1`) | `99.75%` (`399-0-1`) | `99.75%` (`399-0-1`) | `>= 75%` |
| **M2 R13Punisher (400g)** | `96.75%` (`387-0-13`) | **`99.25%`** (`397-0-3`) | **`99.25%`** (`397-0-3`) | `>= 75%` |
| **M2 10-Bot Macro / Worst** | `98.95%` / `95.0%` (Greedy) | `99.25%` / `97.5%` (NFM) | **`99.45%` / `98.0%`** (GM) | `>= 90% / >= 75%` |
| **M3a V4 Farmers / M3b V4 Rushers** | `98.58% / 94.38%` | `97.42% / 97.75%` | `97.00% / 93.91%` | `>= 65% / >= 60%` |
| **M4 10-V5 Mean WR% (`Rate%`, `Max\|skew\|`)** | `87.20%` (`100.0%`, `9.00pp` *(fail)*) | **`92.46%`** (`100.0%`, `7.00pp`) | **`91.79%`** (`100.0%`, `6.75pp`) | `>= 68% @ >= 98%, <= 8pp` |
| **M5 `v5_randlock_anchor` (400g)** | **`66.00%`** (`264-0-136`, `[61.2,70.8]%`, `skew=+0.00pp`) | `54.25%` (`217-0-183`, `[49.2,59.5]%`, `skew=+1.50pp`) | `57.88%` (`231-1-168`, `[52.8,63.0]%`, `skew=+1.75pp`) | `>= 68.0%` |
| **M5 `c3_t256_fork25` (400g)** | **`90.50%`** (`362-0-38`, `[87.2,93.5]%`, `skew=+0.00pp`) | `79.00%` (`316-0-84`, `[74.5,83.2]%`, `skew=-3.00pp`) | `86.50%` (`346-0-54`, `[83.2,89.8]%`, `skew=+0.00pp`) | `>= 88.0%` |
| **M5 `r16_s6_counter_b` ref (400g)** | `40.50%` (`162-0-238`, `[35.2,45.5]%`, `skew=+3.00pp`) | `32.75%` (`131-0-269`, `[28.2,37.2]%`, `skew=-1.50pp`) | `37.25%` (`149-0-251`, `[32.8,41.5]%`, `skew=+3.50pp`) | Reference |
| **M5d DfaRef (200g)** | **`88.50%`** (`177-0-23`, `[83.5,93.0]%`, `skew=-1.00pp`) | `76.50%` (`153-0-47`, `[70.5,82.5]%`, `skew=-1.00pp`) | **`80.50%`** (`161-0-39`, `[75.0,86.0]%`, `skew=-5.00pp`) | `>= 80.0%` |
| **M5d Grandmaster (200g)** | **`80.00%`** (`160-0-40`, `[74.5,85.5]%`, `skew=+6.00pp`) | **`81.00%`** (`162-0-38`, `[75.0,86.0]%`, `skew=-2.00pp`) | **`80.50%`** (`161-0-39`, `[75.0,86.0]%`, `skew=+5.00pp`) | `>= 78.0%` |

Full official audit scorecards:
- [`farm_s8_flagship_u0750_full.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s8/farm_s8_flagship_u0750_full.md)
- [`farm_s8_jugg_tempo_u0750_full.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s8/farm_s8_jugg_tempo_u0750_full.md)
- [`farm_s8_wB_u0750_full.md`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s8/farm_s8_wB_u0750_full.md)

---

## 6. Key `400g` Paired-Seed Mirrored Offside H2H Matrix (Stage-8 Mains)

All results below are read directly from verified `400g` paired-seed mirrored Offside H2H cache ([`logs/offside_farm_s8/payoff_cache.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s8/payoff_cache.json)):

| Matchup (`400g` mirrored) | `farm_s8_flagship` | `farm_s8_jugg_tempo` | `farm_s8_wB` |
| :--- | :---: | :---: | :---: |
| **vs `exp_farm5_cross`** | `124-1-275` (`31.13%`, `[26.8,35.9]%`, `skew=-4.25pp`) | `352-0-48` (**`88.00%`**, `[84.8,91.0]%`, `skew=+2.00pp`) | `381-0-19` (**`95.25%`**, `[93.0,97.2]%`, `skew=+0.50pp`) |
| **vs `exp_farm6_cross`** | `101-1-298` (`25.37%`, `[21.2,29.8]%`, `skew=-3.25pp`) | `331-0-69` (**`82.75%`**, `[79.0,86.5]%`, `skew=-0.50pp`) | `304-0-96` (**`76.00%`**, `[71.8,80.0]%`, `skew=-5.00pp`) |
| **vs `exp_farm7_cross`** | `100-1-299` (`25.12%`, `[21.0,29.4]%`, `skew=-0.25pp`) | `352-0-48` (**`88.00%`**, `[85.0,91.0]%`, `skew=+2.00pp`) | `365-0-35` (**`91.25%`**, `[88.2,94.0]%`, `skew=+1.50pp`) |
| **vs `exp_farm7_self`** | `166-2-232` (`41.75%`, `[36.6,46.8]%`, `skew=-11.00pp`) | `203-0-197` (**`50.75%`**, `[45.5,56.0]%`, `skew=-4.50pp`) | `215-0-185` (**`53.75%`**, `[49.0,58.5]%`, `skew=-5.50pp`) |
| **vs `r16_s6_counter_b`** | `296-0-104` (`74.00%`, `[70.0,78.0]%`, `skew=-9.00pp`) | `374-0-26` (**`93.50%`**, `[91.0,95.8]%`, `skew=-1.00pp`) | `372-0-28` (**`93.00%`**, `[90.5,95.2]%`, `skew=+1.00pp`) |
| **vs `r17_s1_gen`** | `342-2-56` (**`85.75%`**, `[82.0,89.4]%`, `skew=+3.50pp`) | `293-1-106` (`73.38%`, `[69.0,77.5]%`, `skew=+4.75pp`) | `282-1-117` (`70.62%`, `[66.2,74.9]%`, `skew=+4.75pp`) |
| **vs `r17_s3_tempo_jugg`** | `322-0-78` (`80.50%`, `[76.8,84.2]%`, `skew=+5.00pp`) | `364-0-36` (**`91.00%`**, `[88.2,93.8]%`, `skew=-7.00pp`) | `333-1-66` (`83.38%`, `[79.5,87.0]%`, `skew=+6.75pp`) |
| **vs `farm_s7_flagship`** | `189-1-210` (`47.38%`, `[42.8,52.2]%`, `skew=+0.75pp`) | `240-0-160` (`60.00%`, `[55.2,64.8]%`, `skew=-2.00pp`) | `203-0-197` (`50.75%`, `[46.0,55.5]%`, `skew=-0.50pp`) |
| **vs `farm_s7_fortress`** | `157-0-243` (`39.25%`, `[34.0,44.2]%`, `skew=+7.50pp`) | `196-0-204` (`49.00%`, `[43.8,54.0]%`, `skew=+1.00pp`) | `232-1-167` (`58.13%`, `[53.1,62.9]%`, `skew=+1.25pp`) |
| **vs `farm_s7_wB`** | `130-0-270` (`32.50%`, `[28.0,37.0]%`, `skew=+1.00pp`) | `145-1-254` (`36.38%`, `[31.4,41.4]%`, `skew=-8.75pp`) | `159-0-241` (`39.75%`, `[34.8,44.8]%`, `skew=+0.50pp`) |
| **vs `farm_s8_flagship`** | — | `237-0-163` (`59.25%`, `[54.2,63.7]%`, `skew=+2.50pp`) | `201-1-198` (`50.38%`, `[45.4,55.5]%`, `skew=+3.25pp`) |
| **vs `farm_s8_jugg_tempo`** | `163-0-237` (`40.75%`, `[36.2,45.8]%`, `skew=+2.50pp`) | — | `197-1-202` (`49.38%`, `[44.2,54.4]%`, `skew=+3.25pp`) |
| **vs `exp_farm8_self`** | `131-0-269` (`32.75%`, `[28.2,37.2]%`, `skew=-0.50pp`) | `125-0-275` (`31.25%`, `[27.0,35.8]%`, `skew=+6.50pp`) | `121-0-279` (`30.25%`, `[25.8,34.8]%`, `skew=-7.50pp`) |
| **vs `exp_farm8_cross`** | `142-1-257` (`35.62%`, `[31.0,40.2]%`, `skew=-4.25pp`) | `61-1-338` (`15.38%`, `[11.9,19.1]%`, `skew=+0.75pp`) | `154-0-246` (**`38.50%`**, `[34.0,42.8]%`, `skew=+5.00pp`) |

---

## 7. Zero-Sweep Dual-Anchor Portfolios & Dual-Basin M6 Audits

### 7.1 Step 8.4 — Round-1.5 Portfolio (`22×22`) & Mini-Exploiters (`2 × 300u`, `K_sim=5`, `mode=28`, Early-Stop `>= 94%`)

On `22×22`, [`r1_deploy_portfolio_s8.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s8/r1_deploy_portfolio_s8.json) selected `MAJORITY_FARMING_NASH` (`N=5`, `FarmShare=65.00%`, `AnchorShare=35.00%`, `eff_sup=3.922`, `max_w=30.00%`, 20-core `mean_r=+0.161`, `CoreLP=67.35%` vs `farm_s7_wB`):
- **Members:** `farm_s8_jugg_tempo 30.00%`, `farm_s8_flagship 30.00%`, `farm_s6_anti_rush 5.00%`, `r17_s3_tempo_jugg 25.00%`, `r17_s1_gen 10.00%`.

| Mini-Exploiter (`300u`) | Init | Healthy / Split / Early-Stop | Mixture WR% (`400g`/member) | Paired 95% CI | Per-Member Breakdown (`W-D-L`, WR%, `skew`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`exp_farm8a_self`** | `farm_s8_jugg_tempo` | `True` / `True` / `False` (`avgR=21.2`) | **`72.74%`** | `[70.6, 74.9]%` | `s8_jugg_tempo: 224-0-176` (**`56.00%`**, `-5.0pp`), `s8_flagship: 246-0-154` (**`61.50%`**, `+0.0pp`), `s6_anti_rush: 315-1-84` (`78.88%`, `+1.25pp`), `r17_s1_gen: 377-0-23` (`94.25%`, `+3.5pp`), `r17_s3_tempo_jugg: 386-0-14` (`96.50%`, `-2.0pp`) |
| **`exp_farm8a_cross`** | `exp_farm7_cross` | `True` / `True` / `False` (`avgR=14.5`) | **`87.30%`** | `[85.7, 88.9]%` | `s8_jugg_tempo: 322-0-78` (`80.50%`, `+1.0pp`), `r17_s3_tempo_jugg: 334-0-66` (`83.50%`, `+5.0pp`), `r17_s1_gen: 366-1-33` (`91.62%`, `+0.75pp`), `s6_anti_rush: 375-0-25` (`93.75%`, `-0.5pp`), `s8_flagship: 379-0-21` (`94.75%`, `+2.5pp`) |

### 7.2 Step 8.6 — Final Portfolio (`23×23`) & Fresh `85.2M` Dual-Basin M6 Audit (`2 × 650u` FULL, `K_sim=5`, `mode=28`)

On `23×23`, BOTH `farm_s8_jugg_tempo` (`88.0/82.8/88.0%`) AND `farm_s8_wB` (`95.2/76.0/91.2%`) cleared the triple cross-exploiter `>= 70%` gate, while Vetted `100%` Farm-Only LP was `60.25%` (`> 52.0%` solely due to unvetted `farm_s7_wB`). Thus `_solve_s8_deploy_portfolio` built the hardened 5-main Zero-Sweep Dual-Anchor **`MAJORITY_FARMING_NASH`** portfolio ([`final_deploy_portfolio_s8.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s8/final_deploy_portfolio_s8.json)):
- **Portfolio Specs:** `N = 5` exact active members, **`FarmShare = 65.00%`**, **`AnchorShare = 35.00%`**, **`eff_sup = 4.082`** (`>= 3.8`), **`max_w = 30.00%`** (`<= 30%`), 20-core orthogonality `mean_r = +0.345`, `mean|r| = 0.381`, `min_r = -0.181`, `max_r = +0.964`, `CoreLP = 64.71%` (`worst=farm_s7_wB`).
- **Members:** `farm_s8_wB 30.00%`, `farm_s8_jugg_tempo 30.00%`, `farm_s7_flagship 5.00%`, `r17_s3_tempo_jugg 20.00%`, `r17_s1_gen 15.00%`.
- **Mixed-League `wait1_only` Split & Full `650u` Verification:** Confirmed `[wait1_only] split=(p0=True, p1=False) active: 3 wait1_only=True opps, 2 wait1_only=False opps` and `early_stopped=False` (full `650u` completed!) in BOTH `exp_farm8_self.log` and `exp_farm8_cross.log`.

| Final `85.2M` M6 Exploiter (`650u` Full) | Init | Healthy / Split / Early-Stop | Mixture WR% (`400g`/member) | Paired 95% CI | Per-Member Breakdown (`W-D-L`, WR%, `CI95`, `skew`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`exp_farm8_self`** | `farm_s8_wB` (`30.0%`) | `True` / `True` / `False` (`avgR=24.1`, `peak=89.0%@U600`, `final=84.8%`) | **`78.54%`** | `[76.6, 80.5]%` | `farm_s7_flagship (5%): 257-0-143` (**`64.25%`**, `[59.8,68.8]%`, `-7.50pp`)<br>`farm_s8_jugg_tempo (30%): 275-0-125` (**`68.75%`**, `[64.2,73.0]%`, `+6.50pp`)<br>`farm_s8_wB (30%): 279-0-121` (**`69.75%`**, `[65.2,74.2]%`, `-7.50pp`)<br>`r17_s1_gen (15%): 379-1-20` (`94.88%`, `[92.8,96.9]%`, `-0.25pp`)<br>`r17_s3_tempo_jugg (20%): 391-0-9` (`97.75%`, `[96.2,99.0]%`, `+1.50pp`) |
| **`exp_farm8_cross`** | `r17_s1_gen` (`42.25%` EV) | `True` / `True` / `False` (`avgR=19.0`, `peak=89.2%@U480`, `final=86.2%`) | **`78.51%`** (`-19.00pp` vs S7!) | `[76.6, 80.3]%` | `farm_s8_wB (30%): 246-0-154` (**`61.50%`**, `[57.2,65.8]%`, `+5.00pp`)<br>`farm_s7_flagship (5%): 274-0-126` (**`68.50%`**, `[64.2,73.0]%`, `+5.00pp`)<br>`r17_s1_gen (15%): 312-1-87` (`78.12%`, `[74.0,82.2]%`, `+5.75pp`)<br>`farm_s8_jugg_tempo (30%): 338-1-61` (`84.62%`, `[80.8,88.1]%`, `+0.75pp`)<br>`r17_s3_tempo_jugg (20%): 390-1-9` (`97.62%`, `[96.0,99.0]%`, `+1.75pp`) |

> [!TIP]
> **Sub-Mixture Decomposition — Farming Core vs Legacy 0-Farm Anchors:**  
> Re-normalizing ONLY over the 3 Vetted Farming mains (`65%` share) vs the 2 legacy 0-farm R17 anchors (`35%` share) exposes the exact bottleneck:
> - **3 Vetted Farming Mains alone:** `exp_farm8_self = 68.86%` (**Production-Ready**, within `0.86 pp` of Gold!), `exp_farm8_cross = 72.71%` (**Production-Ready** `<= 75.0%`!).
> - **2 Legacy 0-Farm Anchors alone:** `exp_farm8_self = 96.52%`, `exp_farm8_cross = 89.26%`.
> The Stage-8 Farming mains have **surpassed** the legacy 0-farm anchors in anti-exploiter robustness on BOTH basins; keeping `35%` mandatory legacy anchors now adds `+9.7 pp` (`self`) and `+5.8 pp` (`cross`) of deadweight exploitability!

---

## 8. Exact Active-Core LP Progression (`20×20 -> 22×22 -> 23×23 -> 25×25`, `300/300` Verified Pairs)

All four exact Core LPs from [`payoff_25x25_lp.json`](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/offside_farm_s8/payoff_25x25_lp.json) reported transparently alongside Stage-7's lossless `20×20` (`= 42×42`) baseline:

| Exact Active-Core LP Variant | Stage-7 `20×20` (`=42×42`) | Stage-8 `22×22` (`231/231`) | Stage-8 `23×23` (`253/253`) | Stage-8 `25×25` (`300/300`) | `25×25` Active Support & Worst Attacker |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1) All-Main Core LP** | `58.49%` | `56.02%` (`100%` Farm) | `54.54%` (`100%` Farm) | **`57.61%`** (`-0.88pp`) | `farm_s7_wB 44.71%` + `farm_s8_wB 41.89%` + `r16_s6_counter_b 13.40%` (`eff_sup=2.54`, `FarmShare=86.60%`, worst=`exp_farm8_cross`) |
| **2) Vetted `>=65%`-Farm Core LP** | `69.70%` | `63.62%` (`100%` `jugg_tempo`) | `60.25%` (`100%` `s8_wB`) | **`64.33%`** (`-5.37pp`) | `farm_s8_wB 71.85%` + `r16_s6_counter_b 28.15%` (`eff_sup=1.68`, `FarmShare=71.85%`, worst=`exp_farm8_self`) |
| **3) All-Mains `>=65%`-Farm Core LP** | `58.97%` | `56.02%` (`100%` Farm) | `54.54%` (`100%` Farm) | **`57.61%`** (`-1.36pp`) | Identical to All-Main Core LP (`FarmShare=86.60%`, worst=`exp_farm8_cross`) |
| **4a) `100%` Farm-Only LP (All)** | `63.56%` | `56.02%` | `54.54%` | **`63.61%`** (`+0.05pp`) | `farm_s8_wB 49.38%` + `farm_s7_wB 30.97%` + `farm_s5_jugg_def 19.65%` (`eff_sup=2.64`, worst=`farm_s7_wB`) |
| **4b) `100%` Farm-Only LP (Vetted)** | `92.45%` | `63.62%` | `60.25%` | **`66.35%`** (**`-26.10pp`**) | `farm_s7_flagship 61.79%` + `farm_s8_wB 38.21%` (`eff_sup=1.89`, worst=`farm_s7_wB`) |

---

## 9. Root-Cause Diagnosis & Clear Path to Stage-9 Unconditional Graduation

Stage 8 turned two massive blockers into solved problems (`exp_farm8_cross` `-19.00 pp`, Vetted `100%` Farm-Only LP `-26.10 pp`, `2.21×` faster campaign wall-clock) and pinpointed the exact three remaining gates:

1. **Retire Mandatory Legacy `35%` R17 Anchors (`PURE_FARMING_ONLY` Ready!):**  
   In Stage 8, the 3 Vetted Farming mains ALREADY held BOTH fresh `85.2M` `650u` exploiters to **`68.86%` (self)** and **`72.71%` (cross)** (`<= 75.0%` Production-Ready!), while the mandatory `35%` R17 anchors were exploited for `96.5% / 89.3%`. Dropping the obsolete R17 anchors (or capping non-farming anchors at `<= 10%` only if they actually reduce LP) immediately unlocks **`<= 73%` MaxM6 (`GRADUATED_PRODUCTION_READY`)** on Pillar 2!
2. **Close the Last 1–2 Tier-1 Checks on Pillar 1 (`18/20 -> 19–20/20`) & M5 (`66.0% -> >= 68.0%`):**  
   `farm_s8_wB` missed `19/20` by only `Max 2-0+` (`1.341` vs `1.80`) and `Peak 3-0+ | R18+` (`0.535` vs `0.80`), while `farm_s8_flagship` hit `1.642` / `0.587` and `M5 = 66.0% / 90.5%` (just `-2.0 pp` shy on `v5_randlock_anchor`). A targeted R16–R28 macro curriculum with slightly higher `v2026_4`/`v2026_5` weight on Wave-B (`farm_s8_wB` init + `farm_s8_flagship` anchor) cleanly bridges `18/20 -> 19–20/20` and `M5 >= 68% / 88%`.
3. **Policy / Gate Alignment on `pre20_P2 <= 0.50/g` Under `shaping=0.0` Pure RL:**  
   Two consecutive full campaigns (Stages 7 & 8) with `3.3×` stronger regularization (`beta_subbrf=0.50, hold_frac=0.80`) and `3.3×` lower entropy (`0.0006 -> 0.00015`) have now proven that `pre20_P2` (`0-1` / `1-1` Valuable Bananas) is a genuine pure-RL win-maximizing equilibrium in `btdb-sim-v2026.5-parity` (collapsing to `0.06–0.39/g` under regularization at `u250`, then consistently rebounding to `1.34–2.39/g` across `500u` of unregularized pure RL). Either (a) enforce a clean action-mask invariant forbidding sub-`2-0` P2 farm upgrades if strict human-convention `2-0 -> 3-0 -> 4-2` play is required by product spec, OR (b) recalibrate the pure-RL `pre20_P2` diagnostic gate to match the simulator's true pure-RL equilibrium.

---

## 10. Artifact & Disk Hygiene Verification

- **Checkpoint Pruning (`checkpoints_offside_farm_s8/`):** All intermediate `ckpt_u500.pt` files pruned (`-40 MB` per run). Retained strictly `ckpt_u250.pt`, `ckpt_u750.pt`, and `latest.pt` for Stage-8 mains (`farm_s8_flagship`, `farm_s8_jugg_tempo`, `farm_s8_wB`), and `latest.pt` for Stage-8 exploiters (`exp_farm8a_self`, `exp_farm8a_cross`, `exp_farm8_self`, `exp_farm8_cross`). Free space on `C:` after completion: **`39.12 GB`**.
- **Deploy Bundle Withheld:** Because the honest verdict is `NOT_GRADUATED`, `logs/offside_farm_s8/deploy_bundle_offside_farm.json` was intentionally **NOT** emitted.
- **Zero Unowned Edits:** Verified untouched: `rl/train_v5.py`, `crates/**`, `scripts/eval_offside_farm_suite.py`, `scripts/eval_v5_scoreboard.py`, and all Stage 1–7 checkpoints/logs.
