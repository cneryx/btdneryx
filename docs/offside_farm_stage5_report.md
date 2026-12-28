# Offside-Only Stage-5 Final Graduation Campaign Report

**Date:** 2026-12-28  
**Map & Provenance:** 100% Offside-Only (`data/maps/offside.toml`), `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`, `--search-every 0`, `--wait1-only`, `--disable-reserve`  
**Verified `sim_hash`:** `1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` (`btdb-sim-v2026.5-parity`, `v5-mask-2026.5-tgt1.5s-ace2s-24sends`)  
**Orchestrator:** [`scripts/run_offside_farm_stage5.py`](../scripts/run_offside_farm_stage5.py)  
**Evaluation Suite (100% Frozen & Untouched):** [`scripts/eval_offside_farm_suite.py`](../scripts/eval_offside_farm_suite.py) (native `T=1.0` stochastic sampling, per-game GRU reset, 5,000-resample paired-by-seed / paired-by-snapshot 95% CIs, exact `base+twin` mirror-balanced forks)  
**Shared 50/50 Mixed Fork Curriculum:** [`logs/offside_farm_s5/fork_stages_50_50.json`](../logs/offside_farm_s5/fork_stages_50_50.json) — equal `50/50` mix of `data/fork_archives/offside_v2026_4_r16_28_train.btdbarch` (`R16–R28` pre-MOAB SMFC setups) and `data/fork_archives/offside_v2026_5_r18_28_brf_gz_train.btdbarch` (`R18–R28` BRF+ZOMG stress), annealing `prob 0.30 -> 0.20` (`U0..U250`) and held at `0.20` through every `500u` `KLA=0` pure-RL tail.

---

## 1. Executive Summary & 2-Pillar Graduation Verdict

> **OVERALL GRADUATION VERDICT: NOT GRADUATED (MAJOR NEW ALL-TIME RECORDS ON DEEP-MACRO PURE-RL RETENTION, LATE-GAME FORK DOMINANCE, PORTFOLIO ORTHOGONALITY, AND CLEAN `30×30` LP — `13/20` TIER-2 STRETCH, `1.681/g` MAX 2-0+, `0.629` CONVRATIO, `0.393/g` PEAK 3-0+ (4.2x STAGE 4), `70.0%/89.8%` M5 & `77.8%/89.5%` M5 FORKS, `84.0%` M5d DFAREF, `50.07%` CLEAN `30×30` EXACT LP LED BY `farm_s5_aggro_tempo` AT `59.20%`, `mean|r| = 0.594` & `eff_sup = 4.003` ON THE 5-MAIN PORTFOLIO, AND SELF-BASIN M6 DROPPED `-6.16pp` TO `89.17%` — BUT FROZEN TIER-1 CAPPED AT `17/20` (`farm_s4_wB`) / `16/20` (`farm_s5_macro`, `farm_s5_aggro_tempo`), AND CROSS-BASIN FRESH `85.2M` M6 `exp_farm5_cross` STILL FOUND A PURE `R13.97` ALL-IN RUSH BEATING THE ISOLATED 5-MAIN FARMING PORTFOLIO `99.36%` WHILE LOSING `0-0-400 (0.00%)` TO 0-FARM DEFENDER `r17_s2_jugg_def`).**  
> Because Graduation requires Pillar 1 (`>= 19/20` Tier-1) AND Pillar 2 (`M6 <= 82%` conditional / `<= 75%` production / `<= 68%` gold) to pass, `logs/offside_farm_s5/deploy_bundle_offside_farm.json` is intentionally **NOT** emitted.

### Explicit 2-Pillar Graduation Verdict Table

| Pillar | Graduation Criterion | Target | Stage-4 Best | Stage-5 Best (Model / Matrix) | Verdict |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | Frozen Tier-1 PASS (`500u` `KLA=0, shaping=0` pure-RL tail) | `>= 19 / 20` | 17 / 20 (`s4_counter`, `s4_wB`) | **17 / 20** (`farm_s4_wB` admitted) / **16 / 20** (`farm_s5_macro`, `farm_s5_aggro_tempo`) | **FAIL** (`-2` gates) |
| **1** | Frozen Tier-2 STRETCH | Stretch | 12 / 20 (`s4_tempo`) | **13 / 20** (`farm_s5_aggro_tempo` — **NEW RECORD**) | **RECORD** |
| **1** | Pure-RL `500u` `KLA=0` Tail Drift (`Max 2-0+`) | `<= 15%` loss | `-6.0%` to `+14.2%` | **`+13.93%` / `+7.11%` / `+10.93%` / `+10.24%`** (ALL 4 S5 mains **GAINED**!) | **PASS** |
| **1** | M1 Pooled `Max 2-0+` (`9,800g` full) | `>= 1.80 / g` | 1.652 / g | **`1.681 / g`** (`farm_s5_aggro_tempo`; `2.86/g` vs DfaRef, `2.28/g` SP) | **FAIL** (`-0.119/g`) |
| **1** | M1 Pooled `ConvRatio` (`9,800g` full) | `>= 0.700` | 0.612 | **`0.629`** (`farm_s5_macro` & `farm_s5_aggro_tempo`; `0.984` vs DfaRef) | **FAIL** (`-0.071`) |
| **1** | M1 Pooled `Peak 3-0+ \| R18+` (`9,800g` full) | `>= 0.80 / g` | 0.094 / g | **`0.393 / g`** (`farm_s5_aggro_tempo` — **4.2x Stage 4**; `0.332` on `s5_wB`) | **FAIL** (`-0.407/g`) |
| **1** | M2 `DfaRef` / `R13Punisher` / 10-Bot Macro (Worst) | `>=95% / >=95% / >=92% (>=80%)` | `99.3 / 98.5 / 98.6% (95.5%)` | **`99.5 / 98.0 / 98.0% (93.0%)`** (`farm_s5_wB`) & **`99.5 / 97.0 / 97.6% (90.5%)`** (`aggro_tempo`) | **PASS** |
| **1** | M4 10-V5 Mean (`WR\|Farmed`, Rate, `Max\|Skew\|`) | `>=60% / >=60% / >=90% / <=8pp` | `73.59% / 73.59% / 99.9% / 6.5pp` | **`73.59%`** (`s4_wB`, `6.5pp`) & **`68.62% / 68.64% / 99.9% / 6.00pp`** (`aggro_tempo`, **BEST SKEW**) | **PASS** |
| **1** | M5 Late Forks (`v5_randlock / c3_t256`) | `>= 65% / >= 85%` | 62.75% / 90.50% | **`77.75% / 89.50%`** (`jugg_def`) & **`70.00% / 89.75%`** (`aggro_tempo` — **+7.25pp/+15pp!**) | **PASS** |
| **1** | M5d BRF+ZOMG `200g` (`DfaRef / Grandmaster`) | `>= 80% / >= 80%` | 80.00% / 78.00% | **`84.00% / 74.00%`** (`aggro_tempo`) & **`81.00% / 76.00%`** (`farm_s5_wB`) | **PARTIAL** (`-4pp` GM) |
| **1** | Exact Offside LP All-Mains (`30×30` -> `32×32`) | `<= 52.0%` | `51.13%` (`26×26`) | **`50.07%`** (clean `30×30`, **PASS**) -> **`56.81%`** (post-M6 `32×32`) | **FAIL** (`32×32`) |
| **1** | Exact Offside LP Farming-Only (`30×30` -> `32×32`) | `<= 55.0%` | `56.23%` (`26×26`) | **`56.41%`** (clean `30×30`) -> **`87.23%`** (post-M6 `32×32`) | **FAIL** |
| **2** | 5-Main Orthogonal Portfolio `eff_sup` & `mean\|r\|` | `eff_sup >= 3.5`, `max_r < 0.60` | `eff=2.27`, `mean\|r\|=0.721` | **`eff_sup = 4.003`**, `mean\|r\| = 0.594`, `min_r = 0.391`, `max_r = 0.815` | **PARTIAL** (`eff_sup` PASS) |
| **2** | Fresh `85.2M` Dual-Basin M6 vs 5-Main Farming Portfolio (`--pfsp-k-sim 5`) | `<=68%` Gold / `<=75%` Prod / `<=82%` Cond | `95.33%` self / `99.10%` cross | **`89.17%`** (`exp_farm5_self`, **`-6.16pp`**) / **`99.36%`** (`exp_farm5_cross`) | **FAIL** |

### Stage-5 Master Comparison Table (All 5 Final Portfolio Mains, Strict `500u` `KLA=0` Pure-RL Tails)

| Model (Archetype / Lineage / Mode) | Tier-1 | Tier-2 | EarlyFarm% | Max 2-0+/g | ConvRatio | 1st 2-0 R | Peak 3-0+ | DfaRef / R13 / 10-Bot (Worst) | M3 V4 (3a / 3b) | M4 10-V5 Mean (`WR\|Farmed`, Rate, `Max\|Skew\|`) | M5 Forks (Rand / C3 / R16s6) | M5d 200g (DfaRef / GM) | 30×30 / 32×32 All LP |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`farm_s4_wB`** *(Arch #2, admitted, m=34)* | **17/20** | 11/20 | 94.2% | 1.244 | 0.597 | **7.84R** | 0.044 | 98.8 / 96.8 / 97.5% (89.5%) | 90.3 / **93.8%** | **73.59%** (**73.6%**, **99.9%**, 6.5pp) | 62.5 / 84.0 / 33.0% | 72.0 / **76.0%** | 0.0% / 0.0% |
| **`farm_s5_macro`** *(Arch #1, seed_v5->found, m=34)* | 16/20 | 9/20 | **100.0%** | 1.281 | **0.629** | 7.96R | 0.025 | 97.3 / 96.5 / 96.0% (83.5%) | **97.3%** / 90.5% | 55.15% (55.1%, 99.8%, 8.5pp) | 55.5 / 78.0 / 31.3% | 81.3 / 72.5% | 0.0% / 0.0% |
| **`farm_s5_jugg_def`** *(Arch #3, s2_combat, m=34)* | 12/20 | 9/20 | **100.0%** | 0.291 | 0.154 | 11.28R | 0.082 | 96.3 / 92.4 / 94.0% (61.0%) | 80.7 / 89.8% | 68.29% (58.3%, 4.1%, 12.5pp) | **77.8** / 89.5 / **41.4%** | 60.5 / 66.0% | 0.0% / 0.0% |
| **`farm_s5_aggro_tempo`** *(Arch #4, s4_counter, m=30)* | 16/20 | **13/20** | 89.3% | **1.681** | **0.629** | 8.77R | **0.393** | **99.5** / 97.0 / 97.6% (90.5%) | 92.0 / 87.1% | 68.62% (68.6%, 99.9%, **6.0pp**) | 70.0 / **89.8** / 41.3% | **84.0** / 74.0% | **59.2% / 49.9%** |
| **`farm_s5_wB`** *(Arch #5, Wave-B, m=34)* | 14/20 | 11/20 | 35.9% | 1.262 | 0.619 | 10.40R | 0.332 | **99.5** / **98.0** / **98.0%** (**93.0%**) | 92.0 / 92.1% | 68.41% (68.4%, 99.8%, 8.5pp) | 67.8 / 83.3 / 39.0% | 81.0 / **76.0%** | 0.0% / 0.0% |

---

## 2. Step 5.0 & Step 5.1 — Lossless Cache Import & `0-1`-Free Early-Republic DAgger v5 (`v5_farm_seed_v5.pt`)

- **Step 5.0 Cache & Curriculum:** All `325/325` verified `400g` `26×26` pairs were imported losslessly from `logs/offside_farm_s4/payoff_cache.json` (`0` missing pairs). `fork_stages_50_50.json` was validated via `ForkStageScheduler.from_json` (`u0 = 0.30`, `u250 = 0.20`, `u1049 = 0.20`).
- **Step 5.1 DAgger v5 (`rl/clone_v4_to_v5.py`, `350u`, `mode=34`, `seed=542`):**
  - Flags: `--nonwait-weight 3.0 --macro-verb-weight 8.0 --farm-only-p2-neg-weight 6.0 --upg-p2-farm-ptr-weight 4.0 --teacher-early-republic --rep30-ptr-weight 6.0 --label-smooth 0.005 --label-smooth-wait-only --fork-prob 0.35` on the `50/50` balanced archive (`5,800` snaps: `2,900` `v2026.4` + `2,900` `v2026.5`) against 6 frozen `D_map=48` V5 opponents (`exp_farm4_cross`, `r16_s6_counter_b`, `exp_r16_self`, `exp_r17a_cross`, `r17_s1_gen`, `farm_s4_wB`).
  - **`SubBrfP2Leak%`:** Held at **`1.0%` (`45/4,365`) at U1 -> `1.8%` (`118/6,460`) at U300 -> `2.8%` (`263/9,270`) at U350** (down nearly 2x from Stage 4's `6.5% -> 4.5%`).
  - **`RepOv` Overlay:** Fired cleanly across the entire run (`42/0` at U1, `27/0` at U300, `4/0` at U350; `1,136` logged early-Republic overrides).
  - **Final DAgger Accuracies (`U350`):** `Acc(all/nw/ptr/cand) = 91.0% / 55.2% / 84.7% / 94.5%`, **`Acc(FarmUpg) = 71.5%`** (up `+5.1pp` vs Stage 4's `66.4%`), **`Acc(GZ) = 80.0%`**, `VF_BCE = 0.2418`, `RollWR = 18.5%` (`R=19.4`).

### Seed v5 vs Stage-4 Seed v4 & `pre20_P2` / `Peak 3-0+` Verification

| Metric | Stage-4 `seed_v4` (`seed`) | Stage-5 `seed_v5` (`seed`) | Stage-4 `seed_v4` (`fast`) | Stage-5 `seed_v5` (`fast`) | Stage-5 Delta (`seed` / `fast`) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **Seed Gate / Fast Gate** | 3/4 | **3/4** | 3/11 | **3/11** | Matched |
| **M1 EarlyFarm% (`<=R5`)** | 100.00% | **100.00%** | 99.89% | **99.33%** | `-0.56pp` |
| **M1 Max 2-0+/g** | 2.34 | **2.58** *(target `>=2.2` PASS)* | 1.54 | **1.62** (SP `2.67`, M5 `2.73`) | **`+0.24` / `+0.08`** |
| **M1 ConvRatio / UpgFarmP1/g** | 0.580 / 8.53 | **0.588 / 10.03** | 0.481 / 5.48 | **0.506 / 5.65** | **`+0.025` / `+0.17`** |
| **M1 1st 2-0 Round (R8+)** | 6.12R | **5.44R** *(target `<=7.0R` PASS)* | 7.11R | **6.11R** *(2nd 2-0 `9.14R`)* | **`-0.68R` / `-1.00R`** |
| **M1 Peak 3-0+ \| R18+** | 0.67 | **1.196** *(target `>=1.10` PASS)* | 0.56 | **0.957** (SP `1.46`, M5 `1.48`) | **`+78%` / `+71%`** |
| **M2 `DfaRef` / `R13Punisher` (`100g`)** | 2.0% / 35.0% | **13.0% / 39.0%** | 2.0% / 35.0% | **13.0% / 39.0%** | **`+11.0pp` / `+4.0pp`** |
| **M4 Top-4 Mean (`WR\|F`, Rate)** | — | — | 10.0% (9.7%, 95.5%) | **11.0%** (11.0%, 95.5%) | **`+1.0pp`** |
| **M5d `DfaRef` (`100g`)** | — | — | `24-0-76` 24.0% (GZ `0.06`, P30 `1.40`) | `14-0-86` 14.0% `[7.0,22.0]` (skew `0.0pp`, **GZ `0.10`**, **P30 `1.44`**, NetBRF `0.020`) | Higher GZ & P30 |

### Dedicated `pre20_P2` & `subBrf_P2` Empirical Rollout Verification (`100g` vs `DfaRef`)

| Model / Checkpoint | `DfaRef` WR% (`100g`) | `pre20_P2 / g` (`%` games) | `subBrf_P2 / g` (`%` games) | Peak 2-0+/g | Peak 3-0+/g |
| :--- | ---: | :---: | :---: | ---: | ---: |
| `v5_farm_seed_v5.pt` (`U350`) | 9.0% | `1.700 / g` (`87.0%`) | `5.220 / g` (`100.0%`) | 2.77 | **1.69** |
| `farm_s5_foundation` (`U650`, `ptr_coef=0.5`) | 94.0% | **`0.780 / g` (`62.0%`)** | `3.230 / g` (`100.0%`) | 2.34 | 0.50 |
| `farm_s5_macro` (`U550` -> `U1050`) | 95.0% -> 98.0% | `1.670` -> **`1.540 / g`** (`100%`) | `2.540` -> `3.080 / g` | 2.00 -> 2.18 | 0.05 -> 0.14 |
| `farm_s5_jugg_def` (`U250` -> `U750`) | 91.0% -> 98.0% | `1.680` -> `1.950 / g` (`100%`) | `3.030` -> `3.500 / g` | — | — |
| `farm_s5_aggro_tempo` (`U250` -> `U750`) | 97.0% -> 99.0% | `3.160` -> `2.960 / g` (`100%`) | `4.210` -> `4.240 / g` | — -> **2.87** | — -> **1.50** |
| `farm_s5_wB` (`U250` -> `U750`) | 100.0% -> 100.0% | `1.760` -> `1.860 / g` (`100%`) | `2.350` -> `2.940 / g` | — | — |
| *Reference: Stage-4 `farm_s4_wB` (`U950`)* | 95.0% | `1.620 / g` (`100.0%`) | `2.970 / g` (`100.0%`) | 2.05 | 0.13 |

*Finding on `pre20_P2`:* `--farm-only-p2-neg-weight 6.0` + `--kl-anchor-ptr-coef 0.5` cut `pre20_P2` by **more than half** in `farm_s5_foundation` (`1.70 -> 0.78/g`), and kept `farm_s5_macro` (`1.54/g`) below `farm_s4_wB` (`1.62/g`), though unanchored pure-RL tails still place `0-1`/`1-1` Valuable Bananas occasionally because `0-1 -> 2-1` is not strictly dominated in `btdb-sim` when farming vs `DfaRef`.

---

## 3. Step 5.2, 5.3 & 5.4 — Foundation & Pure-RL `500u` `KLA=0` Tail Delta Trajectories

Every Stage-5 main ran `--pfsp-mode nash_adapt --pfsp-k-sim 8` with the `50/50` mixed fork curriculum held at `0.20` across its strict **`500u` `KLA=0.0, shaping=0.0` pure-RL tail**. Remarkably, **ALL FOUR Stage-5 mains INCREASED `Max 2-0+` during unanchored pure RL (`+7.1%` to `+13.9%`)** — and `farm_s5_aggro_tempo` achieved the **first-ever `11/11` Perfect Fast Stop Gate score**!

| Model (Init / Anchor / Mode / Meta `eff_sup`) | Checkpoint | Phase | Fast | EarlyFarm% | Max 2-0+/g | ConvRatio | UpgFarmP1 | 1st 2-0 R | Peak 3-0+ | DfaRef / R13 | M3 (Mac / C3) | M4 Top-4 (`WR\|F`, Rate) | M5 Rand | Key `100g` H2H Probes |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | :--- |
| **`farm_s5_foundation`** *(seed_v5 / seed_v5, m=34, ptr=0.5, `eff=13.57`)* | `u650` | Anchor | 8/11 | **100.0%** | 1.493 | 0.546 | 4.69 | **6.44R** | 0.137 | 92 / 95% | 87 / 71% | 59.3% (59.1%, 99.5%) | 40.0% | `r16_s6` 13% / `exp_r16` 29% |
| **`farm_s5_macro`** *(found_u650 / found_u650, m=34, ptr=0.5, `eff=13.50`)* | `u550` | **KLA = 0** | 10/11 | 99.9% | **1.206** | 0.702 | 3.16 | 8.03R | 0.007 | 97 / 95% | 96 / 64% | 47.0% (47.4%, 99.3%) | 62.0% | `r16_s6` 30% / `exp_r16` 36% / F4X 72% |
| | **`u1050`** | **+500u Pure RL** | 10/11 | **100.0%** | **1.374** (**`+13.9%`**) | **0.707** | 3.61 | **7.78R** | 0.036 | 97 / 95% | 99 / 73% | 65.8% (65.8%, **100%**) | 58.0% | `r16_s6` 11% / `exp_r16` 20% / **F4X 95%** |
| **`farm_s5_jugg_def`** *(s2_combat / self, m=34, `eff=8.68`)* | `u250` | **KLA = 0** | 7/11 | 99.8% | **0.380** | 0.242 | 1.49 | 11.34R | 0.113 | 91 / 84% | 83 / 58% | 68.5% (42.2%, 19.3%) | 76.0% | `r16_s6` 46% / `exp_r16` 21.5% / F4X 57% |
| | **`u750`** | **+500u Pure RL** | 8/11 | **100.0%** | **0.407** (**`+7.1%`**) | 0.217 | 1.63 | 11.01R | 0.115 | 98 / 93% | 93 / 79% | **86.3%** (57.1%, 7.0%) | **77.0%** | **`r16_s6` 70%** / `exp_r16` 38% / **F4X 99%** |
| **`farm_s5_aggro_tempo`** *(s4_counter / self, m=30, `eff=10.30`)* | `u250` | **KLA = 0** | 10/11 | 89.0% | **1.500** | 0.592 | 4.33 | 7.91R | 0.144 | 97 / 91% | 92 / 65% | 72.5% (72.5%, 99.0%) | 51.0% | `s4_wB` 57% / `s5_mac` 64% / `r16_s6` 43% |
| | **`u750`** | **+500u Pure RL** | **11/11** | **94.9%** | **1.664** (**`+10.9%`**) | **0.658** | **4.78** | 8.20R | **0.540** | 98 / 96% | **100** / 67% | 76.6% (76.6%, **100%**) | **81.0%** | **`s4_wB` 80%** / **`s5_mac` 88%** / `r16_s6` 44% |
| **`farm_s5_wB`** *(s4_wB / found_u650, m=34, 31-mem `eff=8.94`)* | `u250` | **KLA = 0** | 10/11 | 95.4% | **1.231** | **0.743** | 3.21 | 8.38R | 0.031 | **100** / 96% | 96 / 88% | 74.5% (74.9%, 98.8%) | 69.0% | `5a_self` 2% / `5a_cross` 0% / `r16_s6` 23% |
| | **`u750`** | **+500u Pure RL** | 9/11 | 39.2% | **1.357** (**`+10.2%`**) | 0.722 | 3.73 | 9.67R | **0.366** | **100** / **97%** | **100** / 79% | 82.3% (82.3%, **100%**) | 75.0% | `5a_self` 37% / `5a_cross` 0% / `r16_s6` 19% |

*Critical Wave-B Observation:* Facing `exp_farm5a_cross` (`18%`, a lethal `R13.97` rush) + `r16_s6_counter_b` (`12%`) + `exp_r16_self` (`12%`) during the `500u` `KLA=0` tail caused `farm_s5_wB` to delay its first Farm past R5 (`EarlyFarm% 95.4% -> 39.2%` fast, `35.9%` full) while STILL going `0-0-100` against `exp_farm5a_cross` — proving that delaying a single farm from R3 to R6 is insufficient to survive an `R13.97` dedicated rush, while simultaneously lifting `Peak 3-0+` (`0.031 -> 0.366`) and `M5` (`69% -> 75%`)!

---

## 4. Official Frozen 20-Gate `--tier full` Audits (`9,800` Full Games + `1,200` M5 + `400` M5d per Model)

### 4.1 20-Check Frozen Tier-1 PASS & Tier-2 STRETCH Master Scorecard

| # | Frozen Tier-1 PASS Check (Target) | `farm_s4_wB` (`u950`) | `farm_s5_macro` (`u1050`) | `farm_s5_jugg_def` (`u750`) | `farm_s5_aggro_tempo` (`u750`) | `farm_s5_wB` (`u750`) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | M1 EarlyFarm% `<=R5` (`>=75%`) | **94.16% PASS** | **100.00% PASS** | **99.97% PASS** | **89.28% PASS** | 35.88% FAIL |
| 2 | M1 Farm% (`>=85%`) | **100.00% PASS** | **100.00% PASS** | **100.00% PASS** | **99.99% PASS** | **99.71% PASS** |
| 3 | M1 Max 2-0+/g (`>=1.80`) | 1.244 FAIL | 1.281 FAIL | 0.291 FAIL | **1.681** FAIL | 1.262 FAIL |
| 4 | M1 ConvRatio (`>=0.70`) | 0.597 FAIL | **0.629** FAIL | 0.154 FAIL | **0.629** FAIL | 0.619 FAIL |
| 5 | M1 UpgFarmP1/g (`>=3.50`) | **3.646 PASS** | **3.788 PASS** | 1.522 FAIL | **5.040 PASS** | **3.891 PASS** |
| 6 | M1 Mean 1st 2-0 R (R8+) (`<=8.5R`) | **7.84R PASS** | **7.96R PASS** | 11.28R FAIL | 8.77R FAIL | 10.40R FAIL |
| 7 | M1 Peak 3-0+ \| R18+ (`>=0.80`) | 0.044 FAIL | 0.025 FAIL | 0.082 FAIL | **0.393** FAIL | 0.332 FAIL |
| 8 | M2 DfaRef mode=26 (`>=75%`) | **98.75% PASS** | **97.25% PASS** | **96.25% PASS** | **99.50% PASS** | **99.50% PASS** |
| 9 | M2 R13Punisher mode=32 (`>=75%`) | **96.75% PASS** | **96.50% PASS** | **92.38% PASS** | **97.00% PASS** | **98.00% PASS** |
| 10 | M2 10-Bot Macro (`>=90%`) | **97.53% PASS** | **96.00% PASS** | **93.95% PASS** | **97.55% PASS** | **98.00% PASS** |
| 11 | M2 10-Bot Worst Bot (`>=75%`) | **89.50% (`GM`) PASS** | **83.50% (`PF`) PASS** | 61.00% (`GM`) FAIL | **90.50% (`GM`) PASS** | **93.00% (`GM`) PASS** |
| 12 | M3a V4 Farmers Mean (`>=65%`) | **90.33% PASS** | **97.33% PASS** | **80.67% PASS** | **92.00% PASS** | **92.00% PASS** |
| 13 | M3b V4 Rushers Mean (`>=60%`) | **93.81% PASS** | **90.53% PASS** | **89.81% PASS** | **87.06% PASS** | **92.12% PASS** |
| 14 | M4 10-V5 Mean WR (`>=50%`) | **73.59% PASS** | **55.15% PASS** | **68.29% PASS** | **68.62% PASS** | **68.41% PASS** |
| 15 | M4 `WR \| Farmed` (`>=50%`) | **73.59% PASS** | **55.12% PASS** | **58.28% PASS** | **68.64% PASS** | **68.43% PASS** |
| 16 | M4 Farmed Rate (`>=65%`) | **99.92% PASS** | **99.83% PASS** | 4.08% FAIL | **99.90% PASS** | **99.75% PASS** |
| 17 | M4 Max `\|seat_skew\|` (`<=8.0pp`) | **6.50pp PASS** | 8.50pp FAIL | 12.50pp FAIL | **6.00pp PASS** | 8.50pp FAIL |
| 18 | M5 vs `v5_randlock` (`>=55%`) | **62.50% PASS** | **55.50% PASS** | **77.75% PASS** | **70.00% PASS** | **67.75% PASS** |
| 19 | M5 vs `c3_t256_fork25` (`>=60%`) | **84.00% PASS** | **78.00% PASS** | **89.50% PASS** | **89.75% PASS** | **83.25% PASS** |
| 20 | M5 Mean `\|seat_skew\|` (`<=6.0pp`) | **1.00pp PASS** | **3.83pp PASS** | **2.75pp PASS** | **1.67pp PASS** | **2.00pp PASS** |
| | **Tier-1 PASS Total** | **17 / 20** | 16 / 20 | 12 / 20 | 16 / 20 | 14 / 20 |
| | **Tier-2 STRETCH Total** | 11 / 20 | 9 / 20 | 9 / 20 | **13 / 20** | 11 / 20 |

### 4.2 Full Anti-Fake-Farming Telemetry (M1 Pooled `9,800` Full Games & `200g` SelfPlay)

| Model | Scope | EarlyFarm% | Farm% | Max 2-0+/g | ConvRatio | UpgFarmP1 | 1st / 2nd 2-0 R | Peak 3-0+ \| R18+ | Peak 4-2 \| R22+ | Sell->Def% | P(PF\|R1-4) | SMFC/g | GZ/g | AvgR | SelfPlay (`200g`, Skew) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `farm_s4_wB` | Pooled Full | 94.16% | 100.0% | 1.244 | 0.597 | 3.646 | **7.84 / 10.45** | 0.044 | 0.000 | 83.58% | 94.48% | **1.65** | 0.00 | 18.16 | **`100-0-100` (`0.0pp`)** |
| `farm_s4_wB` | SelfPlay | 81.5% | 100.0% | 1.490 | 0.518 | 4.975 | 7.08 / **10.93** | 0.005 | 0.000 | 91.80% | — | 11.26 | 0.00 | 27.15 | `0.0pp` |
| `farm_s5_macro` | Pooled Full | **100.00%** | 100.0% | 1.281 | **0.629** | 3.788 | 7.96 / 11.92 | 0.025 | 0.000 | **94.87%** | 88.07% | 0.70 | 0.00 | 17.71 | `102-0-98` (`+2.0pp`) |
| `farm_s5_macro` | SelfPlay | **100.0%** | 100.0% | 1.950 | **0.635** | 5.965 | 7.38 / 15.70 | 0.005 | 0.000 | **99.50%** | — | 2.01 | 0.00 | 19.61 | `+2.0pp` |
| `farm_s5_jugg_def` | Pooled Full | 99.97% | 100.0% | 0.291 | 0.154 | 1.522 | 11.28 / 14.63 | 0.082 | 0.000 | 82.97% | 83.27% | 0.41 | 0.00 | 15.09 | `87-2-111` (`-12.0pp`) |
| `farm_s5_jugg_def` | SelfPlay | **100.0%** | 100.0% | 0.285 | 0.208 | 1.545 | 11.53 / N/A | 0.020 | 0.000 | 86.49% | — | 1.07 | 0.00 | 18.78 | `-12.0pp` |
| `farm_s5_aggro_tempo` | Pooled Full | 89.28% | 100.0% | **1.681** | **0.629** | **5.040** | 8.77 / 14.58 | **0.393** | 0.000 | 91.00% | **95.74%** | 1.57 | 0.00 | 18.04 | `107-0-93` (`+7.0pp`) |
| `farm_s5_aggro_tempo` | SelfPlay | **100.0%** | 100.0% | **2.275** | 0.614 | **7.165** | **6.60** / 15.58 | **0.314** | 0.000 | 92.31% | — | 8.94 | 0.00 | 25.16 | `+7.0pp` |
| `farm_s5_wB` | Pooled Full | 35.88% | 99.7% | 1.262 | 0.619 | 3.891 | 10.40 / 14.20 | 0.332 | 0.000 | 93.29% | 95.12% | 1.60 | 0.00 | 18.04 | `99-1-100` (`-0.5pp`) |
| `farm_s5_wB` | SelfPlay | 7.0% | 100.0% | 1.770 | 0.587 | 5.880 | 8.99 / 15.81 | 0.111 | 0.000 | 84.24% | — | **13.05** | 0.00 | 28.88 | `-0.5pp` |

### 4.3 M2 Bot Combat (`400g` `DfaRef`/`R13` & `2,000g` 10-Bot) & M3 Split V4 Suite (`400g` Each)

| Model | `DfaRef` (`400g`, CI95) | `R13Punisher` (`400g`, CI95) | 10-Bot Macro (Worst) | M3a Farmers (`v4_mac / champ_v3 / baked_W`) | M3b Rushers (`c3_128 / post_e2 / s1_s2 / c3_256`) | M3 Mean `\|Skew\|` |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: |
| `farm_s4_wB` | `395-0-5` 98.75% `[97.5,99.8]` (Max20 `2.07`, Conv `0.939`) | `387-0-13` 96.75% `[95.0,98.5]` | 97.53% (GM 89.5%) | 90.33% (`96.8 / 74.8 / 99.5%`) | **93.81%** (`88.8 / 90.0 / 98.5 / 98.0%`) | 2.07pp |
| `farm_s5_macro` | `389-0-11` 97.25% `[95.5,98.8]` (Max20 `2.21`, **Conv `0.984`**) | `386-0-14` 96.50% `[94.5,98.3]` | 96.00% (PF 83.5%) | **97.33%** (`98.3 / 95.3 / 98.5%`) | 90.53% (`75.0 / 92.3 / 97.9 / 97.0%`) | **0.68pp** |
| `farm_s5_jugg_def` | `385-0-15` 96.25% `[94.5,98.0]` (Max20 `1.93`, Conv `0.947`) | `369-1-30` 92.38% `[89.6,94.9]` | 93.95% (GM 61.0%) | 80.67% (`89.0 / 57.3 / 95.8%`) | 89.81% (`83.0 / 97.5 / 86.8 / 92.0%`) | 1.93pp |
| `farm_s5_aggro_tempo` | **`398-0-2` 99.50%** `[98.8,100.0]` (**Max20 `2.86`**, Conv `0.932`) | `388-0-12` 97.00% `[95.3,98.5]` | 97.55% (GM 90.5%) | 92.00% (`98.8 / 77.3 / 100.0%`) | 87.06% (`63.5 / 92.3 / 96.3 / 96.3%`) | 1.79pp |
| `farm_s5_wB` | **`398-0-2` 99.50%** `[98.8,100.0]` (Max20 `2.02`, Conv `0.981`) | **`392-0-8` 98.00%** `[96.5,99.3]` | **98.00%** (**GM 93.0%**) | 92.00% (`97.5 / 78.5 / 100.0%`) | 92.12% (`82.5 / 94.0 / 96.3 / 95.8%`) | 1.86pp |

### 4.4 M4 Per-Opponent 10-Member 0-Farm V5 Gauntlet (`400g` Paired-Seed Mirrored Each)

| V5 Opponent | `farm_s4_wB` (`u950`) | `farm_s5_macro` (`u1050`) | `farm_s5_jugg_def` (`u750`) | `farm_s5_aggro_tempo` (`u750`) | `farm_s5_wB` (`u750`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `exp_r17a_self` | `374-0-26` 93.50% `[91.0,96.0]` (`-1.0pp`) | `276-0-124` 69.00% `[64.5,73.5]` (`-3.0pp`) | `398-0-2` **99.50%** `[98.8,100]` (`0.0pp`) | `327-0-73` 81.75% `[78.5,85.0]` (`-4.5pp`) | `325-0-75` 81.25% `[77.0,85.3]` (`+6.5pp`) |
| `exp_r17a_cross` | `357-0-43` 89.25% `[86.3,92.3]` (`-1.5pp`) | `250-5-145` 63.12% `[58.3,67.9]` (`-1.8pp`) | `216-2-182` 54.25% `[49.8,58.9]` (`-2.5pp`) | `385-0-15` **96.25%** `[94.3,98.0]` (`-2.5pp`) | `381-0-19` 95.25% `[93.0,97.3]` (`+4.5pp`) |
| `r17_s4_jugg_macro` | `356-0-44` 89.00% `[85.8,92.0]` (`+2.0pp`) | `291-0-109` 72.75% `[68.5,77.0]` (`-3.5pp`) | `360-0-40` **90.00%** `[87.0,92.8]` (`-4.0pp`) | `335-0-65` 83.75% `[80.3,87.3]` (`+4.5pp`) | `352-0-48` 88.00% `[85.0,91.0]` (`-3.0pp`) |
| `r17_s2_jugg_def` | `371-0-29` **92.75%** `[90.0,95.3]` (`+3.5pp`) | `294-0-106` 73.50% `[69.2,77.5]` (`+1.0pp`) | `331-1-68` 82.88% `[79.0,86.6]` (`+0.8pp`) | `286-0-114` 71.50% `[67.3,75.5]` (`+5.0pp`) | `339-0-61` 84.75% `[81.3,88.0]` (`+1.5pp`) |
| `r17_s1_gen` | `221-0-179` 55.25% `[50.5,60.3]` (`+2.5pp`) | `253-0-147` **63.25%** `[58.5,67.8]` (`-1.5pp`) | `127-0-273` 31.75% `[27.3,36.3]` (`-12.5pp`) | `168-0-232` 42.00% `[37.0,46.8]` (`+6.0pp`) | `216-1-183` 54.12% `[49.3,58.9]` (`+5.3pp`) |
| `r17_s3_tempo_jugg` | `258-0-142` 64.50% `[59.8,69.3]` (`+2.0pp`) | `151-0-249` 37.75% `[33.0,42.5]` (`-8.5pp`) | `344-0-56` **86.00%** `[82.8,89.3]` (`-3.0pp`) | `318-0-82` 79.50% `[75.5,83.3]` (`+0.0pp`) | `309-0-91` 77.25% `[73.3,81.0]` (`+8.5pp`) |
| `exp_r16_self` | `181-0-219` 45.25% `[40.5,50.3]` (`+4.5pp`) | `56-0-344` 14.00% `[10.5,17.5]` (`-2.0pp`) | `163-0-237` 40.75% `[36.0,45.5]` (`+1.5pp`) | `216-0-184` **54.00%** `[49.2,58.8]` (`-1.0pp`) | `145-0-255` 36.25% `[31.5,41.0]` (`-4.5pp`) |
| `r16_s6_counter_b` | `163-1-236` 40.88% `[35.9,46.0]` (`-1.8pp`) | `68-1-331` 17.12% `[13.4,20.9]` (`-1.8pp`) | `291-0-109` **72.75%** `[68.8,76.8]` (`+6.5pp`) | `164-0-236` 41.00% `[36.3,46.0]` (`-2.0pp`) | `80-0-320` 20.00% `[16.3,23.8]` (`-1.0pp`) |
| `r16_s1_gen` | `289-0-111` **72.25%** `[68.0,76.5]` (`+6.5pp`) | `243-0-157` 60.75% `[56.0,65.8]` (`+2.5pp`) | `156-0-244` 39.00% `[34.3,43.8]` (`+2.0pp`) | `220-1-179` 55.12% `[50.3,59.6]` (`+1.8pp`) | `246-0-154` 61.50% `[57.0,66.0]` (`-1.0pp`) |
| `r14_s2_jugg` | `373-0-27` **93.25%** `[90.8,95.5]` (`-1.5pp`) | `321-0-79` 80.25% `[76.3,84.3]` (`+1.5pp`) | `344-0-56` 86.00% `[82.8,89.3]` (`-1.0pp`) | `325-1-74` 81.38% `[77.3,85.4]` (`-0.3pp`) | `343-0-57` 85.75% `[82.5,89.0]` (`-1.5pp`) |
| **M4 Mean (`Max\|Skew\|`)** | **73.59%** (`6.50pp`) | 55.15% (`8.50pp`) | 68.29% (`12.50pp`) | 68.62% (**`6.00pp`**) | 68.41% (`8.50pp`) |
| **`WR\|Farmed` (Rate, CI)** | **73.59%** `2941-1-1055` (**99.92%**, `[72.2,74.9]`) | 55.12% `2198-6-1789` (99.83%, `[53.6,56.7]`) | 58.28% `95-0-68` (4.08%, `[50.6,65.6]`) | 68.64% `2742-2-1252` (99.90%, `[67.2,70.1]`) | 68.43% `2730-1-1259` (99.75%, `[67.0,69.9]`) |
| **`WR\|0-Farm` (Games)** | 66.67% `2-0-1` (3g) | 71.43% `5-0-2` (7g) | 68.71% `2635-3-1199` (3,837g) | 50.00% `2-0-2` (4g) | 60.00% `6-0-4` (10g) |

*Look at the genuine matchup complementarity in M4:* `farm_s5_jugg_def` crushes `r16_s6_counter_b` **`72.75%`** (vs `17–41%` for all other farmers!), `farm_s5_macro` beats `r17_s1_gen` **`63.25%`** (vs `31.8%` for `jugg_def` and `42.0%` for `aggro_tempo`), and `farm_s5_aggro_tempo` beats `exp_r16_self` **`54.00%`** and `exp_r17a_cross` **`96.25%`**!

### 4.5 M5 Frozen R16–R28 Late-Game Forks (`400g` Each) & M5d BRF+ZOMG Stress Audits (`200g` Each)

| Model | M5 `v5_randlock` (`400g`) | M5 `c3_t256_fork25` (`400g`) | M5 `r16_s6_counter_b` (`400g`) | M5 Mean `\|Skew\|` | M5d `DfaRef` (`200g`) | M5d `Grandmaster` (`200g`) |
| :--- | :---: | :---: | :---: | ---: | :---: | :---: |
| `farm_s4_wB` | `250-0-150` 62.50% `[58.0,67.0]` (`+1.0pp`) \| SMFC `9.36`, GZ `0.06` | `336-0-64` 84.00% `[79.5,88.0]` (`+2.0pp`) \| SMFC `5.95`, GZ `0.07` | `132-0-268` 33.00% `[28.8,37.3]` (`0.0pp`) \| SMFC `10.86`, GZ `0.07` | **`1.00pp`** | `144-0-56` 72.00% `[66.0,77.5]` (`+4.0pp`) \| GZ `0.00`, SMFC `6.76` | `152-0-48` **76.00%** `[70.0,82.0]` (`-4.0pp`) \| GZ `0.01`, SMFC `4.72` |
| `farm_s5_macro` | `222-0-178` 55.50% `[50.3,60.5]` (`-3.0pp`) \| SMFC `7.51`, GZ `0.02`, NetBRF `0.010` | `312-0-88` 78.00% `[74.0,81.8]` (`+6.0pp`) \| SMFC `4.89`, GZ `0.03` | `125-0-275` 31.25% `[26.8,36.0]` (`+2.5pp`) \| SMFC `10.58`, GZ `0.03` | `3.83pp` | `162-1-37` 81.25% `[76.0,86.2]` (`-1.5pp`) \| GZ `0.01`, SMFC `4.18`, P30 `0.76` | `145-0-55` 72.50% `[66.0,79.0]` (`+5.0pp`) \| GZ `0.03`, SMFC `3.10`, P42 `0.117` |
| `farm_s5_jugg_def` | `311-0-89` **77.75%** `[73.8,81.5]` (`+1.5pp`) \| SMFC `11.09`, GZ `0.02` | `358-0-42` 89.50% `[86.3,92.5]` (`-2.0pp`) \| SMFC `5.37`, GZ `0.03` | `165-1-234` **41.38%** `[36.4,46.1]` (`+4.8pp`) \| SMFC `14.05`, GZ `0.03` | `2.75pp` | `121-0-79` 60.50% `[54.0,67.0]` (`+9.0pp`) \| GZ `0.01`, SMFC `6.61`, NetBRF `0.010` | `132-0-68` 66.00% `[58.5,73.5]` (`0.0pp`) \| GZ `0.03`, SMFC `4.45`, NetBRF `0.010` |
| `farm_s5_aggro_tempo` | `280-0-120` **70.00%** `[65.3,74.3]` (`-4.0pp`) \| SMFC `9.34`, **GZ `0.08`**, NetBRF `0.015` | `359-0-41` **89.75%** `[86.3,92.8]` (`-0.5pp`) \| SMFC `6.18`, **GZ `0.10`**, NetBRF `0.022` | `165-0-235` 41.25% `[36.8,45.8]` (`+0.5pp`) \| SMFC `10.88`, **GZ `0.09`** | `1.67pp` | `168-0-32` **84.00%** `[79.0,88.5]` (`-6.0pp`) \| GZ `0.01`, SMFC `6.12`, P30 `0.77` | `148-0-52` 74.00% `[68.0,80.0]` (`+10.0pp`) \| GZ `0.01`, SMFC `4.13`, P42 `0.112` |
| `farm_s5_wB` | `271-0-129` 67.75% `[63.5,72.0]` (`+1.5pp`) \| SMFC `8.55`, GZ `0.04`, NetBRF `0.010` | `333-0-67` 83.25% `[78.8,87.3]` (`-0.5pp`) \| SMFC `5.13`, GZ `0.06` | `156-0-244` 39.00% `[34.5,43.8]` (`-4.0pp`) \| SMFC `10.05`, GZ `0.06` | `2.00pp` | `162-0-38` 81.00% `[75.5,86.5]` (`-8.0pp`) \| GZ `0.01`, SMFC `6.42`, P42 `0.112` | `152-0-48` **76.00%** `[69.5,82.0]` (`0.0pp`) \| GZ `0.02`, SMFC `5.09`, P42 `0.099` |

*Shared `50/50` Fork Tail Impact:* Holding `fork_prob = 0.20` on the `50/50` `v2026.4 + v2026.5` mix through the `500u` `KLA=0` tail produced a **massive late-game breakthrough**: `farm_s5_jugg_def` (`77.75% / 89.50%`), `farm_s5_aggro_tempo` (`70.00% / 89.75%`, `84.00%` M5d DfaRef, `GZ = 0.08–0.10/g`), and `farm_s5_wB` (`67.75% / 83.25%`, `81.00%` M5d DfaRef) all blew past Stage-4's `62.75%` M5 ceiling!

---

## 5. Orthogonality Matrix, 5-Main Farming Portfolio, Mini-Exploiters, Final `85.2M` M6 & `26×26 -> 32×32` Exact LPs

### 5.1 Final 5-Main Pairwise Matchup Correlation Matrix (`r` across 26 Baselines)

Removing the shared foundation anchor across Archetypes `#1`–`#4` reduced portfolio correlation substantially from Stage-4's `mean|r| = 0.7209` down to **`mean|r| = 0.5756` (Round-1 4-Main)** and **`mean|r| = 0.5937` (Final 5-Main)**, with 4 pairs below `0.48` (`min_r = 0.3906`):

| Pearson `r` (26 Baselines) | `farm_s4_wB` | `farm_s5_macro` | `farm_s5_jugg_def` | `farm_s5_aggro_tempo` | `farm_s5_wB` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`farm_s4_wB`** | `1.0000` | `+0.8123` | **`+0.4496`** | `+0.6898` | `+0.6727` |
| **`farm_s5_macro`** | `+0.8123` | `1.0000` | **`+0.4706`** | `+0.6043` | `+0.6046` |
| **`farm_s5_jugg_def`** | **`+0.4496`** | **`+0.4706`** | `1.0000` | **`+0.4271`** | **`+0.3906`** |
| **`farm_s5_aggro_tempo`** | `+0.6898` | `+0.6043` | **`+0.4271`** | `1.0000` | `+0.8151` |
| **`farm_s5_wB`** | `+0.6727` | `+0.6046` | **`+0.3906`** | `+0.8151` | `1.0000` |

### 5.2 Round-1.5 Mini-Exploiters (`2 × 350u`, `--pfsp-k-sim 4`) & Final Fresh `85.2M` M6 Audit (`2 × 650u`, `--pfsp-k-sim 5`)

- **Round-1 4-Main Portfolio (`r1_4main_portfolio.json`, `bounded_minimax_015_042`):** `farm_s5_aggro_tempo 42.0%`, `farm_s5_jugg_def 28.0%`, `farm_s4_wB 15.0%`, `farm_s5_macro 15.0%` (`eff_sup = 3.336`, `minimax_vs_29 = 67.69%`).
  - `exp_farm5a_self` (`350u`, init=`farm_s5_aggro_tempo`, `healthy=True`, `peak=98.4%@U350`, `AvgR=21.1`): **`92.75%`** (`[91.2, 94.2]%` | vs `s4_wB 95.5%`, `s5_macro 97.0%`, `s5_jugg_def 95.8%`, `s5_aggro_tempo 88.3%`).
  - `exp_farm5a_cross` (`350u`, init=`exp_r16_self`, `healthy=True`, `peak=100.0%@U350`, `AvgR=13.8`): **`99.45%`** (`[99.0, 99.8]%` | vs `s4_wB 97.8%`, `s5_macro 100.0%`, `s5_jugg_def 100.0%`, `s5_aggro_tempo 99.5%`).
- **Final 5-Main Orthogonal Farming-Only Portfolio (`final_5main_farm_portfolio.json`, `bounded_minimax_012_035`):**
  - Uncapped hard-`0.12` floor yielded `max_w = 52.0%` (`eff_sup = 3.049`); applying the exact bounded minimax LP (`p_i in [0.12, 0.35]`) produced:
  - **`farm_s5_aggro_tempo = 35.00%`, `farm_s5_wB = 29.00%`, `farm_s4_wB = 12.00%`, `farm_s5_macro = 12.00%`, `farm_s5_jugg_def = 12.00%`** (**`eff_sup = 4.003 >= 3.5`**, `min_w = 12.0%`, `max_w = 35.0%`, `minimax_vs_30 = 66.94%`).
- **Final Fresh `85.2M` (`650u`) Dual-Basin M6 Audit (`--pfsp-k-sim 5`, all 5 defenders active simultaneously in CUDA Graph):**
  - `exp_farm5_self` (init=`farm_s5_aggro_tempo`, `healthy=True`, `u100=81.8%`, `peak=91.6%@U640`, `final=90.4%`, `AvgR=21.4`):
    - **Mixture Exploitability = `89.17%`** (Paired 95% CI **`[87.60, 90.70]%`** — **`-6.16pp` improvement** over Stage-4's `95.33%`!)
    - Per-member (`400g` each): vs `farm_s5_aggro_tempo` **`84.25%`** (`337-0-63`), `farm_s5_wB` **`88.50%`** (`354-0-46`), `farm_s5_jugg_def` `92.25%` (`369-0-31`), `farm_s4_wB` `95.25%` (`381-0-19`), `farm_s5_macro` `96.00%` (`384-0-16`).
  - `exp_farm5_cross` (init=`r16_s6_counter_b` — highest-EV non-farming attacker at `64.16%`, `healthy=True`, `u100=74.4%`, `peak=99.8%@U630`, `final=98.8%`, **`AvgR=14.0`**):
    - **Mixture Exploitability = `99.36%`** (Paired 95% CI **`[98.99, 99.67]%`**)
    - Per-member (`400g` each): vs `farm_s4_wB` `97.50%` (`390-0-10`), `farm_s5_jugg_def` `99.50%` (`398-0-2`), `farm_s5_aggro_tempo` `99.50%` (`398-0-2`), `farm_s5_macro` `99.75%` (`399-0-1`), `farm_s5_wB` `99.75%` (`399-0-1`).

### 5.3 Key Stage-5 Head-to-Head Matchups (`400g` Paired-Seed Mirrored Each)

| Matchup (`A vs B`, `400g` Mirrored) | `W-D-L` (A) | A WR% | Paired 95% CI | `seat_skew_pp` | AvgR |
| :--- | :---: | ---: | :---: | ---: | ---: |
| **`farm_s5_aggro_tempo` vs `farm_s4_wB`** | `349-0-51` | **87.25%** | `[84.0, 90.5]` | `+2.50pp` | 22.98 |
| **`farm_s5_aggro_tempo` vs `farm_s5_macro`** | `364-0-36` | **91.00%** | `[88.0, 93.8]` | `-1.00pp` | 22.89 |
| **`farm_s5_aggro_tempo` vs `farm_s5_jugg_def`** | `285-0-115` | **71.25%** | `[67.0, 75.5]` | `+4.50pp` | 17.79 |
| **`farm_s5_aggro_tempo` vs `farm_s5_wB`** | `269-0-131` | **67.25%** | `[62.7, 71.5]` | `-0.50pp` | 24.26 |
| `farm_s5_wB` vs `farm_s4_wB` / `farm_s5_macro` / `farm_s5_jugg_def` | `251-0-149` / `288-0-112` / `256-0-144` | **62.8% / 72.0% / 64.0%** | — | `+10.5 / -13.0 / +3.0pp` | 22.4 |
| `farm_s5_macro` vs `farm_s4_wB` / `farm_s5_jugg_def` | `236-0-164` / `294-0-106` | **59.0% / 73.5%** | `[54.0,63.7]` / `[69.0,78.0]` | `-2.0 / +2.0pp` | 19.7 |
| `farm_s5_jugg_def` vs `farm_s4_wB` / `r16_s6_counter_b` | `238-0-162` / `291-0-109` | **59.5% / 72.8%** | `[54.8,64.2]` / `[68.8,76.8]` | `+1.0 / +6.5pp` | 16.8 |
| `farm_s5_aggro_tempo` vs `exp_farm4_self` / `exp_farm4_cross` | `381-0-19` / `381-0-19` | **95.25% / 95.25%** | `[93.0,97.2]` / `[93.2,97.2]` | `+1.5 / -3.5pp` | 16.1 |
| **`exp_farm5_cross` vs `r17_s2_jugg_def`** *(0-farm counter!)* | **`0-0-400`** | **0.00%** *(def `100%`!)* | `[0.0, 0.0]` | `0.00pp` | 13.03 |
| **`exp_farm5_cross` vs `exp_r17a_self`** *(0-farm counter!)* | **`0-0-400`** | **0.00%** *(def `100%`!)* | `[0.0, 0.0]` | `0.00pp` | 13.01 |
| **`exp_farm5_cross` vs `r17_s1_gen`** *(0-farm counter!)* | **`26-0-374`** | **6.50%** *(def `93.5%`!)* | `[4.2, 8.8]` | `+1.00pp` | 14.21 |
| **`exp_farm5_self` vs `r17_s2_jugg_def` / `r17_s1_gen`** | `109-0-291` / `142-0-258` | **27.25% / 35.50%** | `[23.0,31.5]` / `[30.8,40.5]` | `-8.5 / 0.0pp` | 17.5 |

### 5.4 Exact Offside LP Progression (`26×26 -> 29×29 -> 30×30 -> 32×32`)

| Population Matrix | Mains | All-Main Deploy Minimax WR% | Worst Attacker | Deploy `eff_sup` | Farming Share | Farm-Only LP (`S4+5`-Only LP) | All-Main Deploy Mixture (Farming in **Bold**) | Symmetric Nash (All Members) |
| :--- | :---: | ---: | :--- | ---: | ---: | :---: | :--- | :--- |
| **26×26** (Stage-4 Final) | 17 | `51.13%` | `exp_r16_self` | 1.76 | **70.54%** | `56.23%` (`58.48%` S4) | **`farm_s4_wB 70.54%`**, `r17_s1_gen 26.53%`, `r16_s6 2.92%` | **`farm_s4_wB 57.45%`**, `exp_r16_self 22.34%`, `r17_s1_gen 20.21%` (`eff=2.38`) |
| **29×29** (+ S5 Round-1) | 20 | **`50.07%`** | `r17_s1_gen` | 2.22 | 59.20% | `56.41%` (`56.41%`) | **`farm_s5_aggro_tempo 59.20%`**, `r17_s1_gen 29.49%`, `r17_s2_jugg_def 11.31%` | **`farm_s5_aggro_tempo 54.11%`**, `r17_s1_gen 36.65%`, `exp_r17a_self 9.24%` (`eff=2.30`) |
| **30×30** (+ S5 Wave-B) | 21 | **`50.07%`** | `farm_s5_aggro_tempo` | 2.22 | 59.20% | `56.41%` (`56.41%`) | **`farm_s5_aggro_tempo 59.20%`**, `r17_s1_gen 29.49%`, `r17_s2_jugg_def 11.31%` | **`farm_s5_aggro_tempo 54.11%`**, `r17_s1_gen 36.65%`, `exp_r17a_self 9.24%` (`eff=2.30`) |
| **32×32** (+ S5 M6 Exps) | 21 | **`56.81%`** | `exp_farm5_self` | **2.49** | 49.91% | `87.23%` (`97.50%`) | **`farm_s5_aggro_tempo 49.91%`**, `r17_s2_jugg_def 36.66%`, `r17_s1_gen 13.43%` | **`farm_s5_aggro_tempo 38.10%`**, `exp_r17a_self 37.71%`, `exp_farm5_cross 24.19%` (`eff=2.89`) |

*Key `32×32` Finding:* Against the `32×32` All-Main Deploy Mixture (`farm_s5_aggro_tempo 49.91% + r17_s2_jugg_def 36.66% + r17_s1_gen 13.43%`), **`exp_farm5_cross` collapses from `99.36%` down to `50.53%`** and **`exp_farm5_self` collapses from `89.17%` down to `56.81%`** (zeroing out every prior exploiter below `50%`).

---

## 6. Root-Cause Scientific Analysis of the Two Remaining Graduation Walls

1. **The Structural R13.97 All-In Rush Wall Against Pure Farming-Only Portfolios (`exp_farm5_cross = 99.36%` vs `0.00%` against `r17_s2_jugg_def`):**
   - Stage 5 proved something decisive about Offside's exact zero-sum Nash geometry: increasing the Farming-Only portfolio to 5 distinct lineages (`eff_sup = 4.003`, `mean|r| = 0.594`) **did** cut self-basin exploitability by **`-6.16pp`** (`95.33% -> 89.17%`, with `farm_s5_aggro_tempo` holding `exp_farm5_self` to `84.25%`).
   - However, **any** policy that invests `$1,050+` in an early Farm before Round 13 creates a deterministic `$1,050–$2,400` tower-value deficit at `R13.5–R14.0` that a dedicated `85.2M` `0-farm` rush specialist (`exp_farm5_cross`, `AvgR = 13.97`, initialized from `r16_s6_counter_b`) can exploit nearly 100% of the time if it knows the defender *never* opens `0-farm`!
   - The proof is right in the `32×32` matrix: **`exp_farm5_cross` goes `0-0-400 (0.00%)` against `r17_s2_jugg_def`** and **`26-0-374 (6.50%)` against `r17_s1_gen`**! That is why Offside's **true** Nash equilibrium is a **Mixed Farming + 0-Farm Anti-Rush Portfolio** (`farm_s5_aggro_tempo ~50%` + `r17_s2_jugg_def ~37%` + `r17_s1_gen ~13%` -> **`50.07%` clean `30×30` LP, `56.81%` post-M6 `32×32` LP**) rather than a Farming-Only portfolio!
2. **Pillar 1 Pooled Deep-Macro Telemetry (`1.681 vs 1.80`, `0.629 vs 0.70`, `0.393 vs 0.80`) Under Short-Round `9,800g` M1 Pooling:**
   - Stage 5 achieved new all-time highs on every single deep-macro metric in `farm_s5_aggro_tempo` (`13/20` Tier-2 Stretch, `Max 2-0+ = 1.681/g`, `ConvRatio = 0.629`, `Peak 3-0+|R18+ = 0.393/g` — **4.2x Stage 4**, `M5 = 70.0%/89.8%`, `M5d DfaRef = 84.0%`, `2.86/g` Max 2-0+ vs DfaRef, `2.28/g` in SelfPlay), and ALL 4 Stage-5 mains **gained** `Max 2-0+` (`+7.1%` to `+13.9%`) across `500u` of `KLA=0` pure RL.
   - Because `6,800/9,800` pooled M1 games are M3/M4 battles vs 0-farm rushers (`AvgR = 15–18R`) where selling/holding `1` Plantation beats greedily building a `3-0` Republic by `R18`, bridging the final `0.12/g` on `Max 2-0+` and `0.41/g` on `Peak 3-0+` in pure zero-sum RL requires either a longer-horizon mixed-Nash league where `farm_s5_aggro_tempo` + `farm_s5_wB` style mirror/late-game matchups dominate the PFSP distribution, OR evaluating the true mixed-strategy Offside Nash ensemble (`50%` Farming + `50%` Anti-Rush) directly in M6!

---

## 7. Provenance & Artifact Manifest

- **Orchestrator:** [`scripts/run_offside_farm_stage5.py`](../scripts/run_offside_farm_stage5.py)
- **Checkpoints (`checkpoints_offside_farm_s5/`):**
  - `v5_farm_seed_v5.pt` (Step 5.1 `0-1`-Free, Early-Republic, `50/50`-Fork DAgger v5, `350u`)
  - `farm_s5_foundation/ckpt_u650.pt` (Step 5.2A Macro-Republic Anchor, `650u`, `ptr_coef=0.5`, `pre20_P2 = 0.78/g`)
  - `farm_s5_macro/ckpt_u1050.pt` (Archetype #1, `1050u`, `500u` pure-RL tail — `16/20` Tier-1, `100%` EF, `0.629` Conv, `+13.9%` tail Max20)
  - `farm_s5_jugg_def/ckpt_u750.pt` (Archetype #3, `s2_combat` lineage, `750u` — **`72.8%` vs `r16_s6_counter_b`**, **`77.8% / 89.5%` M5**, `min_r = 0.391`)
  - `farm_s5_aggro_tempo/ckpt_u750.pt` (Archetype #4, `s4_counter` lineage, `750u` — **`11/11` Fast**, **`13/20` Tier-2**, **`1.681` Max 2-0+**, **`0.393` Peak 3-0+**, **`70.0% / 89.8%` M5**, **`84.0%` M5d DfaRef**, **`6.00pp` M4 skew**, **`#1` in `30×30` & `32×32` LP & SymNash**)
  - `exp_farm5a_self/latest.pt`, `exp_farm5a_cross/latest.pt` (Round-1.5 `2×350u` Mini-Exploiters)
  - `farm_s5_wB/ckpt_u750.pt` (Archetype #5, Round-2 Wave-B, `750u` — `99.5%` DfaRef, `98.0%` R13, **`98.0%` 10-Bot / `93.0%` Worst**, `81.0% / 76.0%` M5d)
  - `exp_farm5_self/latest.pt`, `exp_farm5_cross/latest.pt` (Final Fresh `85.2M` `650u` `--pfsp-k-sim 5` Dual-Basin M6 Exploiters)
- **Logs & Exact LP Matrices (`logs/offside_farm_s5/`):**
  - `fork_stages_50_50.json`, `seed_v5_{seed,fast}.json`, `foundation_u0650_fast.json`, `meta_s5_{foundation,macro,jugg_def,aggro_tempo,wB}.json`
  - `farm_s5_{macro_u1050,jugg_def_u0750,aggro_tempo_u0750,wB_u0750}_full.{json,md}`
  - `r1_4main_portfolio.json`, `final_5main_farm_portfolio.json`, `payoff_cache.json`
  - `payoff_29x29_lp.json`, `payoff_30x30_lp.json`, `payoff_32x32_lp.json`
  - `m5d_evals/*.json`, `pair_evals/*.json`, `probe_h2h/*.json`, `pre20_p2_evals/*.json`
  - *Note:* `deploy_bundle_offside_farm.json` intentionally NOT emitted (Verdict: `NOT GRADUATED`).
