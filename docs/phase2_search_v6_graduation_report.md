# Phase-2 Search v6 — Training & Dual-Layer Certification Report (`main_s18_search_v6`)

- **Date (UTC):** `2027-01-01`
- **Orchestrator:** [run_phase2_search_v6.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_phase2_search_v6.py)
- **Candidate Policy:** `checkpoints_phase2_v6/main_s18_search_v6.pt` (`450u`, `mode=35`, `max_ticks=42000`, `num_envs=256`, `rollout_steps=256`, `--seed 219001`, wall-clock `2,281.89s` = `38m 02s`, `0` NaNs)
- **Total Campaign Wall Time:** `8,658.0s` (`2h 24m 18s`, `0` NaNs across all training, audit, and red-team runs)
- **Initialization & Surgical Warm-Start:** `checkpoints_phase2_v5/main_s17_search_v5.pt` (`decoupled_v1`, `dpq=1`, `ltc=1`, `map_summary_dim=48`) + `--reset-ace-p2-crater-lift 6.0` (`max_off_verb_leak = 1.42e-6`, **NO critic reset** — preserved `s17`'s 4 healthy critics), pure RL (`--sim2real --shaping 0.0 --kl-anchor-coef 0.0 --wait1-only --disable-reserve`, NO Farm Path-2 ban!)
- **Full `pool_35` (ZERO Pruning!) & 3-Regime Locked PFSP:** `35` hardlinked opponents (`pool_29_eval` + all `6` new `s17` checkpoints), `3` Offside-pinned + `3` Long-4-pinned + `2` Multi-Map PFSP slots (`K_sim=8`, `switch_every=1`, `min_explore=25`, `min_floor=0.012`, `single_cap=0.18`), bespoke priors [pfsp_init_weights_v6.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v6/pfsp_init_weights_v6.json) (`75.49%` Offside cross/rush cluster, `12.75%` Offside mirrors, `34.29%` Long-4 two-breaker mass), `32`-slot zero-leakage `TRAIN_POOL_SLOTS` (`24` unique maps, `0` OOD25 overlap)
- **Search v6 (`abf1be3`) & 3-Stage Long-4 Fork Schedule:** `--search-every 12 --search-roots 12 --search-pfsp-roots 12 --search-pfsp-offside-roots 4 --search-pfsp-long4-roots 4 --search-max-per-map 3 --search-k 8 --search-r 8 --search-h 144 --search-c-scale 0.5 --search-ptr-c-scale 0.8 --search-ptr-kl-weight 1.0 --search-distill-actor-lr 1.5e-4 --search-distill-critic-lr 2.0e-4 --search-distill-steps 3 --search-probe-ptr --force-macro-probe` (`37` rounds `U12..U444`) + strictly Long-4 3-stage fork schedule [fork_stages_search_v6_long4.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v6/fork_stages_search_v6_long4.json) (`u0..110` `0.14->0.08` 60/40 R20–28/ready, `u110..210` `0.08->0.00` ready, `u210..450` `0.00` pure-R1 tail = `240` consecutive pure-R1 updates)
- **Primary Artifacts:** [summary.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v6/summary.json) | [pfsp_init_weights_v6.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v6/pfsp_init_weights_v6.json) | [fork_stages_search_v6_long4.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v6/fork_stages_search_v6_long4.json) | [deploy_router_s18_release.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v6/deploy_router_s18_release.json) | [verify_66map_search_v6.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v6/verify_66map_search_v6.json) | [verify_66map_router_s18.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v6/verify_66map_router_s18.json) | [eval_multimap_search_v6.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v6/eval_multimap_search_v6.md) | [eval_offside_full_search_v6.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v6/eval_offside_full_search_v6.md)

---

## 1. Executive Summary & Honest Dual-Layer Certification Verdict

> ### **DECISION: DO NOT PROMOTE `main_s18_search_v6` TO `btdb_live/run_live.py` DEFAULT (`btdb_live/run_live.py` RETAINED ON `s16`!) — `2/5` DUAL-LAYER GATES PASSED (`G3=PASS`, `G4=PASS`; `G1=FAIL`, `G2A=FAIL`, `G2B=FAIL`).**
>
> Search v6 (`abf1be3`) **completely eradicated the `s17` Offside early-rush vulnerability** (`audit_s2_cross_s17: 86.50% -> 6.50%`, `redteam_off100_s3_rush_s17: 87.50% -> 27.50%`, fresh `audit_s2_cross: 86.50% -> 29.50%`, **Offside-only 38-attacker verdict `PASS` at `<= 59.00%`!**), set **all-time records** on `TRAIN_R14` (`99.06%`), Offside `M2` (`99.65%`), `M4` (`96.79%`, worst `88.75%`), critic cleanliness (`A_pre20` `0.0%` pos, `R7` `0.5–2.0%` pos, `BRF dV +0.0503`, `GZ dV +0.0227`), **27× higher Mondrian GZ probability (`26.94%`, FIRST-EVER `21.21%` argmax GZ pointer!)**, **`0.2625` GZs/g** on Long-4 forks, and **FIRST-EVER pure-R1 4-2 BRF in a live mirror** (`last_farm_r = 26.54`, `+2.87` rounds later than `s17`).
>
> **However, the heavy anti-rush training allocation (`75.5%` Offside cross/rush prior + `pool_35` rush density + `4` Offside PFSP search roots) caused a sharp macro/economy conservatism trade-off:** `v6` trailed `v5` and `v4` in direct H2H (`34.6–47.0%` vs `v5`; `41.9–49.8%` vs `v4`, though beating `v4` `65.00%` on Long-4 forks), missed Gate 2A by just **`+1.25 pp`** on a single macro attacker (`s1_main:u400 = 69.25%` on 24m while `37/38` attackers `<= 59.00%`!), and lost `90.00%` to fresh `redteam_long4_endurance` (which built `43–68` Banks / `27–41` BIAs / `3–5` 4-0 BRFs per update in pure R1).

### Headline Scorecard (`main_s18_search_v6` vs `main_s17_search_v5` vs `main_s16_search_v4`)

| Dual-Layer Gate | `main_s16_search_v4` (Live Default) | `main_s17_search_v5` (Init) | **`main_s18_search_v6`** | Delta vs `v5` / `v4` & Diagnosis | Verdict |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **Gate 1: Direct H2H Superiority** | Baseline | Beats v4 (`60.0%` 24m, `57.5%` L4 R1, `73.8%` L4 Fk) | **vs v5: `34.6%` 24m, `38.0%` Off, `39.0%` OOD, `47.0%` L4 R1, `36.9%` L4 Fk** / **vs v4: `41.9%` 24m, `45.5%` Off, `43.8%` OOD, `49.8%` L4 R1, `65.0%` L4 Fk** | Over-defensive anti-rush play lost mirror/macro tempo vs `v5`/`v4`/`v3`; still beats `v4` `65.0%` on L4 Forks & Arm A `60.0%/75.0%` | **`FAIL`** |
| **Gate 2A: Official 38-Attacker Verdict (`<= 68%`)** | `PASS` (`60.00%`, 27 atk) | `FAIL` (`86.50%`, 32 atk via `s2_cross` Off) | **`FAIL` (`69.25%` via `s1_main:u400` 24m; `37/38 <= 59.0%`, Offside-only `PASS <= 59.0%`!)** | **Offside completely fixed (`-34.0pp` fresh worst, `-57.0pp` on `s2_cross`!)**; missed 24m threshold by just **`+1.25pp`** (`s1_main:u400 = 69.25%`) | **`FAIL`** |
| **Gate 2B: Layer 5B Hard `mode=0` Red-Team (`<= 68%`)** | `71.75%` Off / `84.00%` L4 R1 (`60.31%` Fk) | `87.50%` Off / `79.00%` L4 R1 (`46.88%` Fk) | **`74.75%` Off / `90.00%` L4 R1 (`52.50%` Fk)** | Offside red-team slashed **`-12.75pp`** vs `v5` (`+3.0pp` vs `v4`); Long-4 R1 regressed `+11.0pp` vs `v5` (`+6.0pp` vs `v4`) | **`FAIL`** |
| **Gate 3: Core Benchmarks (Zero Regressions)** | `TR14 98.81%`, `OOD25 94.64%`, `M4 94.4%` (`76.8%`) | `TR14 98.06%`, `OOD25 93.80%`, `M4 93.0%` (`83.5%`) | **`TR14 99.06%`, `OOD25 94.40%`, `DfaRef 97.25%`, `R13P 99.25%`, `M2 99.65%`, `M4 96.79%` (`88.75%`), `M5 3/3`** | **All-time records on `TRAIN_R14`, `R13P`, `M2`, `M4` (`+3.79pp` mean / `+5.25pp` worst vs v5!)**; router rescues `OOD25` to **`97.80%`** | **`PASS`** |
| **Gate 4: Mechanistic Critic, Search v6 & 66-Map Live** | `A_pre20 +0.00025`, `GZ 0.00%`, `ace03 -17.8` | `A_pre20 -0.00077`, `GZ 0.99%`, `ace03 +4.56` | **`A_pre20 -0.00135` (`0%` pos), `BRF +0.0503`, `GZ +0.0227` (`85%` pos), `GZ P=26.94%` (`21.2%` argmax!), `0.263` GZ/g, `5/5` CPU Live** | **All-time cleanest critics, 27× higher GZ prob, FIRST argmax GZ pointer, FIRST pure-R1 4-2 BRF**, `37/37` Search v6 rounds (`PtrKL -20.3%`), `66/66` CPU `5/5 PASS` | **`PASS`** |

---

## 2. Step 1 — Search v6 Training Telemetry (`450u`, `U12..U444`, `0` NaNs)

- **Wall Time:** `2,281.89s` (`38m 02s`), `0` NaNs/Infs.
- **Warm-Start Verification Logs:**
  - `[V5-FORK-LADDER] Loaded 3 stages from logs/phase2_search_v6/fork_stages_search_v6_long4.json (cached_files=2, stage_snaps={0: 5200, 1: 2000, 2: 0}, init_stage=0, init_prob=0.14, burnin=4, include_bots=False, match_map=True)`
  - `[V5-ACE-LIFT] Applied Ace UpgradeP2 pointer crater lift: delta=6.00 | k_ref_norm=7.3618 | u1_norm=1.8129 | max_off_verb_leak=1.42e-06`

| Search Telemetry Metric | `main_s16_search_v4` (`26` rds) | `main_s17_search_v5` (`36` rds) | **`main_s18_search_v6`** (`37` rds) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Search Window & Roots** | `every 15`, `B=16` (`16` SP) | `every 12`, `B=24` (`16` SP + `8` PFSP) | **`every 12`, `B=24` (`12` SP + `12` PFSP `[off=4, l4=4, mm=4]`)** | **100% quota compliance (`148/148/148` total across 37 rounds!)** |
| **Unique Maps per Round** | — | `14.17` (`min=11`, `max=17`) | **`11.41`** (`min=7`, `max=15`) | `max_per_map=3` |
| **`Q_spread` Mean (Overall Max)** | `0.05485` (`0.7039`) | `0.06060` (`0.5000`) | **`0.07813`** (**`0.7500`**) | **`+28.9%` stronger root value spread vs v5** |
| **Head-1 Soft-KL `before -> after`** | `0.00133 -> 0.00110` (`-17.6%`, `20/26`) | `0.03850 -> 0.03555` (`-7.66%`, `35/36`) | **`0.04012 -> 0.03711`** (`-7.49%`, **`37/37`**) | Improved on **100%** of search rounds |
| **Head-2 Pointer `PtrKL` `before -> after`** | N/A | `0.01833 -> 0.01657` (`-9.58%`, `26/36`) | **`0.01787 -> 0.01424`** (**`-20.34%`**, **`33/37`**) | **`438` pointer targets (`11.84`/rd); `2.1×` deeper PtrKL drop!** |
| **Privileged VF BCE `before -> after`** | `0.65172 -> 0.64983` (`25/26`) | `0.63238 -> 0.62882` (`35/36`) | **`0.58431 -> 0.58044`** (**`37/37`**) | Improved on **100%** of search rounds |
| **Search Rollout Wall Time (`%`)** | `93.43s` (`4.69%`) | `662.54s` (`18.40s`/rd, `35.8%`) | **`1,094.43s`** (`29.58s`/rd, `48.0%`) | `12` PFSP opponent-matched roots + `c=0.5/0.8` |
| **Pure-R1 Tail (`u250..450`, `FkP=0.00`)** | N/A | `FP1(40)=0.00`, `Bank=1.05` (max `3`), `BIA=0.24` (max `2`), `Ace=32.7`, `WR=75.5%`, `avgR=28.7` | **`FP1(40)=0.048` (max `1`), `Bank=0.91` (max `4`), `BIA=0.24` (max `2`), `Ace=15.4`, `WR=78.2%`, `avgR=26.0`** | First non-zero pure-R1 `3-0->4-0` upgrade; shorter avgR (`26.0` vs `28.7`) reflects higher Offside rusher mix |

---

## 3. Step 2 — Direct Mirrored Head-to-Head Superiority (`Gate 1 = FAIL`)

*All matches used paired-seed seat mirroring (`A=P0`, `A=P1` on identical seeds, `sim2real=True`, native T=1.0 sampling, `frame_skip=6`).*

| Matchup (`A = main_s18_search_v6` vs `B`) | Map Suite (`max_ticks`) | Games | `W-D-L` (`A`) | `A` WR% | Paired 95% CI | Wilson 95% CI | Seat Skew | AvgR |
| :--- | :--- | :---: | :---: | ---: | :---: | :---: | ---: | ---: |
| **vs `main_s17_search_v5`** | **24-Map Train Pool (`28k`)** | `240` | `82-2-156` | **`34.58%`** | `[28.96, 40.42]` | `[28.85, 40.80]` | `-13.33pp` | `35.45` |
| **vs `main_s17_search_v5`** | **Offside (`28k`)** | `200` | `76-0-124` | **`38.00%`** | `[31.50, 44.50]` | `[31.56, 44.89]` | `+4.00pp` | `38.72` |
| **vs `main_s17_search_v5`** | **OOD25 Held-Out (`28k`)** | `250` | `97-1-152` | **`39.00%`** | `[32.80, 45.40]` | `[33.16, 45.17]` | `+6.00pp` | `24.49` |
| **vs `main_s17_search_v5`** | **Long-4 Pure-R1 (`42k`)** | `200` | `92-4-104` | **`47.00%`** | `[40.75, 53.01]` | `[40.20, 53.91]` | `-4.00pp` | `39.70` |
| **vs `main_s17_search_v5`** | **Long-4 Cash-Ready Forks (`42k`)** | `160` | `59-0-101` | **`36.88%`** | `[30.00, 43.75]` | `[29.79, 44.58]` | `-3.75pp` | `35.36` |
| **vs `main_s16_search_v4`** | **24-Map Train Pool (`28k`)** | `240` | `100-1-139` | **`41.88%`** | `[35.83, 48.12]` | `[35.81, 48.20]` | `+2.92pp` | `35.38` |
| **vs `main_s16_search_v4`** | **Offside (`28k`)** | `200` | `91-0-109` | **`45.50%`** | `[38.50, 53.00]` | `[38.75, 52.42]` | `-7.00pp` | `38.92` |
| **vs `main_s16_search_v4`** | **OOD25 Held-Out (`28k`)** | `250` | `109-1-140` | **`43.80%`** | `[37.00, 50.60]` | `[37.79, 50.00]` | `+4.40pp` | `25.29` |
| **vs `main_s16_search_v4`** | **Long-4 Pure-R1 (`42k`)** | `200` | `99-1-100` | **`49.75%`** | `[43.00, 56.75]` | `[42.89, 56.62]` | `+1.50pp` | `38.95` |
| **vs `main_s16_search_v4`** | **Long-4 Cash-Ready Forks (`42k`)** | `160` | `104-0-56` | **`65.00%`** | **`[58.13, 71.25]`** | `[57.34, 71.96]` | `+5.00pp` | `35.94` |
| **vs `main_s15_search_v3`** | **24-Map Train Pool (`28k`)** | `120` | `49-1-70` | **`41.25%`** | `[31.67, 50.83]` | `[32.85, 50.20]` | `-12.50pp` | `35.21` |
| **vs `main_s15_search_v3`** | **Offside (`28k`)** | `100` | `39-1-60` | **`39.50%`** | `[30.00, 49.00]` | `[30.48, 49.30]` | `-5.00pp` | `38.78` |
| **vs `Arm A u422`** | **24-Map Train Pool (`28k`)** | `120` | `72-0-48` | **`60.00%`** | **`[51.67, 68.33]`** | `[51.06, 68.32]` | `+10.00pp` | `35.84` |
| **vs `Arm A u422`** | **Offside (`28k`)** | `100` | `75-0-25` | **`75.00%`** | **`[66.00, 83.00]`** | `[65.70, 82.45]` | `+2.00pp` | `36.83` |

- **Long-4 `42k` Fork H2H Telemetry:** vs `v4` (`65.00%` win), `v6` built **`0.150` GZs/g** (`peak_gz=0.175`) vs `v4`'s `0.000`. vs `v5` (`36.88%` loss), both built similar GZs (`0.0688` vs `0.0750`), but `v5` produced more net-new 4-2 BRFs (`0.2437` vs `0.2125`) and slightly higher SMFC volume (`34.91` vs `33.88`).

---

## 4. Step 3 — Core Benchmarks (`Gate 3 = PASS` — ALL-TIME RECORDS!)

### 4a. `TRAIN_R14` (`1,600g`) & Strictly Held-Out `OOD25` (`2,500g`, `--ood-games 50`, `--max-ticks 28000`)

| Policy | `TRAIN_R14` `W-D-L` \| WR% [Wilson CI] | `TRAIN_R14` Worst | `OOD9` WR% [Wilson CI] | `OOD25` `W-D-L` \| WR% [Wilson CI] | `OOD25` Worst (`OOD_EXT15`) | Long-4 (`WR` / `3-0+` / `Ace%` / `SMFC`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`main_s16_search_v4`** | `1581-0-19` \| `98.81%` `[98.2, 99.2]` | `inlets` `96.0%` | `88.11%` `[85.8, 90.1]` | `2366-0-134` \| `94.64%` `[93.7, 95.5]` | `indoor_pools` `1.0%` (`98.40%`) | `99.25%` / `1.59` / `35.5%` / `8.17` |
| **`main_s17_search_v5`** | `1569-0-31` \| `98.06%` `[97.3, 98.6]` | `water_hazard` `96.0%` | `87.44%` `[85.1, 89.5]` | `2345-0-155` \| `93.80%` `[92.8, 94.7]` | `indoor_pools` `0.0%` (`97.20%`) | `98.75%` / `1.30` / `39.0%` / `6.51` |
| **`main_s18_search_v6`** | **`1585-0-15` \| `99.06%`** `[98.5, 99.4]` | **`lily_pads` `96.0%`** | `87.56%` `[85.2, 89.6]` | `2360-0-140` \| **`94.40%`** `[93.4, 95.2]` | `indoor_pools` `1.0%` (`98.20%`) | `99.00%` / **`1.63`** / `18.3%` / `7.65` |
| *`deploy_router_s18_release`* | **`99.06%`** | `lily_pads` `96.0%` | **`97.00%`** *(est.)* | **`97.80%`** *(+3.40pp rescue)* | `wizard_s_keep` **`90.0%`** (`indoor_pools` `86%`) | `99.00%` / `1.63` / `18.3%` / `7.65` |

- **`21/25` OOD25 maps scored `>= 96.0%`** (up from `20/25` in `v5`); `wizard_s_keep` jumped **`+7.0 pp`** (`83% -> 90%`) and `the_rift` jumped **`+4.0 pp`** (`94% -> 98%`). Only `4` OOD25 maps fell below `96%`: `indoor_pools (1%)`, `wizard_s_keep (90%)`, `ink_blot (94%)`, `off_piste (95%)`.

### 4b. Offside Full Acceptance Suite (`--tier full`, `9,800g`, `--max-ticks 28000`)

| Policy | `DfaRef` `W-D-L` \| WR% | `R13Punisher` `W-D-L` \| WR% | `M2` 10-Bot (Worst) | `M3a` Farmers / `M3b` Rushers | `M4` 10-V5 Gauntlet (Worst, Max \|Skew\|) | `M5` 3-Fork WRs (`v5_rl` / `c3_256` / `r16_cb`) | `w01_11` / `w21_31` / `Peak 3-0+ \| R18+` | Self-Play Canary (`200g`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`main_s16_search_v4`** | `398-0-2` \| `99.50%` | `396-0-4` \| `99.00%` | `99.40%` (`GM 95.5%`) | `89.42%` / `91.56%` | `94.40%` (`tempo_jugg 76.75%`, `7.5pp`) | `77.75%` / `77.62%` / `71.50%` (**3/3**) | `0.923` / `0.550` / `0.588` | `88-0-112` (`-12.0pp`) |
| **`main_s17_search_v5`** | `389-0-11` \| `97.25%` | `394-0-6` \| `98.50%` | `98.55%` (`TFW 95.0%`) | `90.08%` / `87.88%` | `93.00%` (`tempo_jugg 83.50%`, `5.5pp`) | `78.00%` / `78.50%` / `76.50%` (**3/3**) | `1.074` / `0.557` / `0.535` | `98-0-102` (`-2.0pp`, `R=39.8`) |
| **`main_s18_search_v6`** | `389-0-11` \| **`97.25%`** | **`397-0-3` \| `99.25%`** | **`99.65%` (`GM 98.0%`)** | `86.62%` / **`93.62%`** | **`96.79%`** (**`exp_r16_self 88.75%`**, **`4.5pp`**) | **`78.75%` / `78.50%` / `72.75%` (3/3)** | `1.077` / `0.564` / `0.551` | **`105-0-95` (`+5.0pp`, `R=38.8`)** |

- `r17_s3_tempo_jugg` inside M4 jumped to **`93.50%`** (`+10.0 pp` over `v5`, `+16.75 pp` over `v4`), and `M3b` Rushers jumped **`+5.74 pp`** (`87.88% -> 93.62%`) while `M3a` Farmers slipped `-3.46 pp` (`90.08% -> 86.62%`) — directly confirming the anti-rush vs macro-greed shift!

---

## 5. Step 4 — Full `pool_35` Regression, Mechanistic Diagnostics & Pure-R1 R35–R45 Mirror

### 5a. Full `pool_35` H2H (`ckpt_a = Attacker`, `ckpt_b = main_s18_search_v6`; Lower = Stronger Defender)

- **Offside (`35/35 <= 59.00%`, ALL PASS!):** Worst frozen opponent = `main_s17_search_v5_snap` (`59.00%`), mean = **`22.36%`** (`-1.54 pp` better than `v5`'s `23.90%`!). **EVERY SINGLE Offside rusher & cross-exploiter was obliterated:**
  - `audit_s2_cross_s17`: **`86.50%` (vs v5) -> `6.50%` (`-80.00 pp`!!)**
  - `redteam_off100_s3_rush_s17`: **`87.50%` (vs v5) -> `27.50%` (`-60.00 pp`!!)**
  - `audit_s3_rush_s17`: **`52.00%` (vs v5) -> `5.00%` (`-47.00 pp`!!)**
  - `exp_league_c13`: **`52.00%` (vs v5) -> `14.50%` (`-37.50 pp`!!)**
  - `exp_farm18_cross`: **`35.00%` (vs v5) -> `4.00%` (`-31.00 pp`!!)**
  - `off100_s3_rush`: **`71.75%` (v4) / `40.00%` (v5) -> `29.50%` (`-10.50 pp` vs v5, `-42.25 pp` vs v4!)**
- **24-Map Top-14 Threats (`120g` each):** ALL `<= 62.08%` (`audit_s1_main_s17` `74-1-45`, `main_s17_search_v5_snap` `57.50%`, `main_s16_search_v4_snap` `57.50%`).
- **Frozen Long-4 Breakers on Long-4 @ `42k` (`200g` each):**
  - Frozen `long4_endurance`: **`76.50%`** (`153-0-47`, paired CI `[70.50, 82.50]`, Wilson CI `[70.16, 81.84]`, skew `-5.00pp`, `avgR=39.45`) *(regressed `+17.50 pp` vs `v5`'s `59.00%`, still `-7.50 pp` better than `v4`'s `84.00%`)*
  - Frozen `redteam_long4_endurance_s17`: **`88.25%`** (`175-3-22`, paired CI `[84.00, 92.00]`, Wilson CI `[83.05, 92.01]`, skew `-1.50pp`, `avgR=39.05`) *(regressed `+9.25 pp` vs `v5`'s `79.00%`)*

| Pool Attacker (`35` Opps, Sorted by `v6` Offside WR) | `v5` Offside | **`v6` Offside** (`n`, `W-D-L`, WR% [Paired CI] / [Wilson CI], Skew, AvgR) | **`v6` MM24** (`120g`, `W-D-L` \| WR% [Paired CI]) |
| :--- | ---: | :---: | :---: |
| `main_s17_search_v5_snap` *(new)* | `50.0%` | `100g` `59-0-41` \| **`59.00%`** `[50.0, 68.0]` / `[49.2, 68.1]` (`-6.0pp`, `R=38.4`) | `69-0-51` \| `57.50%` `[48.3, 65.8]` |
| `audit_s1_main_s14` | `43.5%` | `100g` `58-0-42` \| `58.00%` `[48.0, 68.0]` / `[48.2, 67.2]` (`+4.0pp`, `R=36.5`) | `53-2-65` \| `45.00%` `[35.8, 54.6]` |
| `main_s16_search_v4_snap` | `44.0%` | `100g` `54-0-46` \| `54.00%` `[45.0, 63.0]` / `[44.3, 63.4]` (`0.0pp`, `R=39.1`) | `69-0-51` \| `57.50%` `[48.3, 66.7]` |
| `audit_s1_main_s15` | `49.0%` | `100g` `53-1-46` \| `53.50%` `[42.5, 64.5]` / `[43.8, 63.0]` (`-21.0pp`, `R=38.3`) | `64-1-55` \| `53.75%` `[44.2, 63.3]` |
| `main_s15_search_v3_snap` | `45.0%` | `100g` `49-0-51` \| `49.00%` `[38.0, 60.0]` / `[39.4, 58.7]` (`-18.0pp`, `R=39.3`) | `54-0-66` \| `45.00%` `[35.8, 54.2]` |
| `exp_main_c13` | `12.0%` | `100g` `43-0-57` \| `43.00%` `[34.0, 52.0]` / `[33.7, 52.8]` (`-2.0pp`, `R=31.9`) | `53-0-67` \| `44.17%` `[35.0, 53.3]` |
| `audit_s3_rush_s15` | `17.0%` | `100g` `39-0-61` \| `39.00%` `[29.0, 49.0]` / `[30.0, 48.8]` (`+14.0pp`, `R=13.9`) | — |
| `audit_s1_main_s17` *(new)* | `37.0%` | `100g` `37-0-63` \| `37.00%` `[27.0, 47.0]` / `[28.2, 46.8]` (`-2.0pp`, `R=35.6`) | `74-1-45` \| **`62.08%`** `[53.8, 70.0]` *(MM Max)* |
| `main_s14_search_v2_snap` | `28.0%` | `100g` `34-0-66` \| `34.00%` `[26.0, 42.0]` / `[25.5, 43.7]` (`-8.0pp`, `R=38.3`) | — |
| `arm_b_search_v1` | `15.0%` | `100g` `30-0-70` \| `30.00%` `[20.0, 40.0]` / `[21.9, 39.6]` (`-4.0pp`, `R=36.9`) | `66-0-54` \| `55.00%` `[45.8, 64.2]` |
| **`off100_s3_rush`** *(Phase-A breaker)* | `40.0%` | `200g` `59-0-141` \| **`29.50%`** `[23.5, 35.5]` / `[23.6, 36.2]` (`+15.0pp`, `R=13.9`) (**`-10.5pp`**) | — |
| `farm_s18_counter` | `21.0%` | `100g` `28-0-72` \| `28.00%` `[20.0, 36.0]` / `[20.1, 37.5]` (`-20.0pp`, `R=32.7`) | — |
| **`redteam_off100_s3_rush_s17`** *(new!)* | **`87.5%`** | `200g` `54-2-144` \| **`27.50%`** `[21.3, 34.0]` / `[21.8, 34.1]` (`-5.0pp`, `R=14.0`) (**`-60.0pp`!**) | — |
| `audit_s3_rush_s16` | `21.5%` | `100g` `23-0-77` \| `23.00%` `[15.0, 32.0]` / `[15.8, 32.2]` (`+2.0pp`, `R=17.8`) | — |
| `audit_s3_rush_c11` | `28.0%` | `100g` `22-0-78` \| `22.00%` `[15.0, 30.0]` / `[15.0, 31.1]` (`-4.0pp`, `R=17.1`) | — |
| `exp_farm18_self` | `40.0%` | `100g` `21-0-79` \| `21.00%` `[13.0, 29.0]` / `[14.2, 30.0]` (`-2.0pp`, `R=37.8`) | — |
| `main_c12_snap` | `13.0%` | `100g` `21-0-79` \| `21.00%` `[13.0, 29.0]` / `[14.2, 30.0]` (`+10.0pp`, `R=37.2`) | — |
| `audit_s3_rush_c9` | `10.0%` | `100g` `18-0-82` \| `18.00%` `[11.0, 25.0]` / `[11.7, 26.7]` (`-4.0pp`, `R=15.2`) | — |
| `audit_s3_rush_s14` | `32.0%` | `100g` `18-0-82` \| `18.00%` `[11.0, 26.0]` / `[11.7, 26.7]` (`+8.0pp`, `R=14.5`) | — |
| `audit_s2_cross_c13` | `38.0%` | `100g` `16-0-84` \| `16.00%` `[9.0, 23.0]` / `[10.1, 24.4]` (`-4.0pp`, `R=17.6`) *(-22pp)* | — |
| `main_c13_snap` | `8.0%` | `100g` `16-0-84` \| `16.00%` `[9.0, 24.0]` / `[10.1, 24.4]` (`0.0pp`, `R=37.6`) | — |
| **`exp_league_c13`** | **`52.0%`** | `200g` `29-0-171` \| **`14.50%`** `[10.0, 19.5]` / `[10.3, 20.1]` (`-3.0pp`, `R=18.3`) (**`-37.5pp`!**) | — |
| `farm_s13_flagship` | `4.0%` | `100g` `14-0-86` \| `14.00%` `[7.0, 22.0]` / `[8.5, 22.1]` (`+4.0pp`, `R=33.1`) | — |
| `offside_s14_jugg_defender` | `31.0%` | `100g` `10-0-90` \| `10.00%` `[5.0, 16.0]` / `[5.5, 17.4]` (`-8.0pp`, `R=16.1`) *(-21pp)* | — |
| `audit_s3_rush_c13` | `33.0%` | `100g` `9-1-90` \| `9.50%` `[4.5, 15.0]` / `[5.2, 16.8]` (`-11.0pp`, `R=16.8`) *(-23.5pp)* | — |
| **`audit_s2_cross_s17`** *(new!)* | **`86.5%`** | `200g` `13-0-187` \| **`6.50%`** `[3.0, 10.0]` / `[3.8, 10.8]` (`+1.0pp`, `R=15.6`) (**`-80.0pp`!!**) | `11-0-109` \| `9.17%` `[4.2, 15.0]` |
| `offside_s18_rush_defender` | `6.0%` | `100g` `6-0-94` \| `6.00%` `[2.0, 11.0]` / `[2.8, 12.5]` (`-4.0pp`, `R=14.5`) | — |
| `r17_s3_tempo_jugg` | `15.0%` | `100g` `6-0-94` \| `6.00%` `[1.0, 12.0]` / `[2.8, 12.5]` (`0.0pp`, `R=30.4`) | — |
| **`audit_s3_rush_s17`** *(new!)* | **`52.0%`** | `100g` `5-0-95` \| **`5.00%`** `[1.0, 10.0]` / `[2.2, 11.2]` (`-2.0pp`, `R=17.1`) (**`-47.0pp`!**) | `23-0-97` \| `19.17%` `[11.7, 28.3]` |
| `exp_farm18_cross` | `35.0%` | `100g` `4-0-96` \| `4.00%` `[1.0, 8.0]` / `[1.6, 9.8]` (`+4.0pp`, `R=17.9`) *(-31pp)* | — |
| `farm_s17_wB` | `3.0%` | `100g` `4-0-96` \| `4.00%` `[1.0, 8.0]` / `[1.6, 9.8]` (`+4.0pp`, `R=37.8`) | — |
| `audit_s1_main_s16` | `3.0%` | `100g` `3-1-96` \| `3.50%` `[0.5, 7.5]` / `[1.3, 9.2]` (`-3.0pp`, `R=28.2`) | `62-0-58` \| `51.67%` `[42.5, 60.8]` |
| **`long4_endurance`** *(Phase-A breaker)* | `2.0%` | `100g` `2-0-98` \| `2.00%` `[0.0, 5.0]` / `[0.6, 7.0]` (`+4.0pp`, `R=27.2`) | `49-1-70` \| `41.25%` `[31.7, 51.7]` *(L4@42k: `76.50%`)* |
| `farm_s16_wB` | `4.0%` | `100g` `1-0-99` \| `1.00%` `[0.0, 3.0]` / `[0.2, 5.5]` (`-2.0pp`, `R=37.7`) | — |
| **`redteam_long4_endurance_s17`** *(new!)* | — | `100g` `0-0-100` \| `0.00%` `[0.0, 0.0]` / `[0.0, 3.7]` (`0.0pp`, `R=19.3`) | `57-0-63` \| `47.50%` `[36.7, 57.5]` *(L4@42k: `88.25%`)* |

### 5b. Mechanistic Diagnostics: Critic `dV_net`, Mondrian 500-Snap Probs & Raw `tower_ptr_logits(verb=P2)` (`Gate 4 = PASS`)

| Diagnostic Metric | `main_s16_search_v4` | `main_s17_search_v5` | **`main_s18_search_v6`** | Impact of Search v6 |
| :--- | :---: | :---: | :---: | :--- |
| **Offside `A_pre20` `0-0 -> 0-1` `dV_net`** (`n=400`) | `+0.000254` (`90.0%` pos) | `-0.000770` (`0.5%` pos) | **`-0.001347` (`0.0%` pos, CI `[-0.00137, -0.00133]`)** | **ALL-TIME CLEANEST (`0/400` positive!)** |
| **Offside `A_pre20` `1-0 -> 1-1` `dV_net`** (`n=400`) | `+0.000337` (`94.5%` pos) | `-0.001004` (`0.0%` pos) | **`-0.001395` (`0.0%` pos, CI `[-0.00141, -0.00138]`)** | **ALL-TIME CLEANEST (`0/400` positive!)** |
| **Offside `A_pre20` `2-0 -> 3-0` `dV_net`** (`n=400`) | `-0.001706` (`0.5%` pos) | `+0.003471` (`100.0%` pos) | **`+0.001806` (`100.0%` pos, CI `[+0.00177, +0.00184]`)** | `400/400` positive Republic valuation |
| **Offside R7 `0-0->0-1` / `1-0->1-1` / `2-0->2-1` `dV_net`** (`n=200`) | `-0.00001` / `-0.00022` / `-0.00039` | `-0.00023` / `-0.00024` / `+0.00018` (`69%`) | **`-0.00074` (`2%`) / `-0.00090` (`0.5%`) / `-0.00074` (`1%`)** | **ALL THREE cleanly negative (fixed `v5`'s `2-0->2-1`!)** |
| **Mondrian `3-0 -> 4-0` BRF `dV_net`** (`n=100` / `109`) | `+0.02878` (`86.0%` pos) | `+0.01850` (`51.0%` pos) | **`+0.05030`** (`+0.04998` on `109`, `74.3%` pos, CI `[+0.0387, +0.0618]`) | **`2.7×` stronger BRF critic valuation!** |
| **Mondrian `0-3 -> 0-4` GZ `dV_net`** (`n=33`) | `-0.00589` (`36.4%` pos) | `+0.01748` (`78.8%` pos) | **`+0.02273`** (`84.85%` pos, CI `[+0.0144, +0.0322]`) | **ALL-TIME HIGHEST GZ critic valuation!** |
| **Mondrian `JOINT P(3-0 -> 4-0 BRF)`** (`n=109`) | `0.421%` (`p_type=0.44%`, `p_ptr=96.3%`) | `2.056%` (`p_type=2.26%`, `p_ptr=94.7%`) | **`0.4114%`** (`p_type=0.42%`, `p_ptr=96.39%`) | Regressed back to `v4` level despite `+0.050` critic! |
| **Mondrian `JOINT P(4-x -> 4-2 BRF)`** (`n=30`) | `80.409%` (`p_ptr=99.98%`) | `73.341%` (`p_ptr=99.99%`) | **`80.1645%`** (`p_type=80.26%`, `p_ptr=99.87%`) | Restored `+6.8pp` to peak `80.2%`! |
| **Mondrian `JOINT P(0-3 -> 0-4 GZ)`** (`n=33`) | `0.0000%` (`p_ptr=0.000%`) | `0.9891%` (`p_ptr=1.069%`) | **`26.9416%`** (`p_type=96.31%`, **`p_ptr=28.13%`**) | **`27.2×` JUMP OVER `v5`!!** |
| **Raw `tower_ptr_logits(verb=P2)` on `33` GZ-Legal States** | `ace_03=-17.83`, `dart=+4.75`, `farm_sub=-4.92` | `ace_03=+4.56`, `dart=+3.45`, `farm_sub=-4.39` | **`ace_03=+9.53`**, `dart=+3.45`, `farm_sub=-3.36` | **`+4.97` lift over `v5` (`+27.36` over `v4`!)** |
| **Exact `ace_03 - max(other legal P2)` Margin** | `-30.45` (`0/33` argmax) | `-5.25` (`0/33` argmax) | **`-0.937`** (`[-2.29, +2.42]`, **`21.21%` = `7/33` ARGMAX!!**) | **FIRST-EVER ARGMAX GZ POINTER!** |

### 5c. `160g` Long-4 Cash-Ready Fork Rollout vs Bots (`max_ticks=42000`)

| Opponent (`mode`) | Games | `W-D-L` | WR% [Wilson CI] (`v4` / `v5` Ref) | AvgR | Peak 4-2 BRF (`+Net New`) | **GZ Built / g (`+Net New`)** | GZ Abilities / g | SMFC / g | Peak Cash |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DfaReferenceBot` (`26`)** | `160` | `80-0-80` | **`50.00%`** `[42.34, 57.66]` (`48.1%` / `50.9%`) | `31.34` | `0.475` (`+0.081`) | **`0.2625` (`+0.2437`)** *(v5: `0.1125`)* | **`0.3063`** | `16.38` | `$17,953` |
| **`GrandmasterDfaBot` (`21`)** | `160` | `114-0-46` | **`71.25%`** `[63.80, 77.70]` (`58.3%` / `63.8%`) | `25.74` | `0.469` (`+0.075`) | **`0.1625` (`+0.1625`)** *(v5: `0.1625`)* | **`0.2188`** | `5.13` | `$17,657` |

### 5d. `192g` Pure-R1 R35–R45 Mirror (`64g/map` × 3 Maps, `max_ticks=42000`)

| Map | Games (P0 `W-D-L`) | AvgR | MaxR | % R30 / R35 / R40 | **`last_farm_r`** | **Peak 3-0+** | **Peak 4-0 / 4-2** | Peak Bank / BIA | GZ / g | SMFC / g (Towers) | Ace % | Peak Cash (Mean / Max) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bloon_circles` | `64` (`18-23-23`) | `45.02` | `46` | `100.0 / 100.0 / 100.0%` | **`30.80`** | `1.969` | `0.000 / 0.000` | `0.031 / 0.016` | `0.000` | `76.41` (`10.48`) | `1.56%` | `$15,441 / $28,727` |
| `vortex` | `64` (`33-2-29`) | `40.09` | `46` | `93.8 / 93.8 / 67.2%` | `24.45` | `1.914` | **`0.008 / 0.008`** | `0.039 / 0.016` | `0.000` | `55.09` (`9.19`) | `0.78%` | `$15,753 / $28,727` |
| `mondrian` | `64` (`31-0-33`) | `39.30` | `45` | `93.8 / 93.8 / 70.3%` | `24.37` | `1.914` | `0.000 / 0.000` | `0.062 / 0.016` | `0.000` | `52.73` (`9.34`) | `4.69%` | `$15,042 / $27,411` |
| **Pooled (`v6`)** | **`192` (`384` pg)** | **`41.47`** | **`46`** | **`95.8 / 95.8 / 79.2%`** | **`26.54`** (`p90=34`) | **`1.932`** | **`0.003 / 0.003`** | `0.044 / 0.016` (`1.56%`) | `0.000` | `61.41` (`9.67`) | `2.34%` | **`$15,412 / $28,727`** |
| *Ref (`v5`)* | *`192` (`384` pg)* | *`39.85`* | *`46`* | *`91.2 / 91.2 / 88.5%`* | *`23.67` (`p90=36`)* | *`1.216`* | *`0.000 / 0.000`* | *`0.060 / 0.036` (`3.65%`)* | *`0.000`* | *`57.12` (`9.85`)* | *`2.34%`* | *`$14,000 / $22,725`* |
| *Ref (`v4`)* | *`192` (`384` pg)* | *`41.34`* | *`46`* | *`97.4 / 97.4 / 97.4%`* | *N/A* | *`1.391`* | *`0.000 / 0.000`* | *—* | *`0.000`* | *`61.35` (`9.49`)* | *`1.30%`* | *`$14,527 / $22,725`* |

- **Real Pure-R1 Progress — Yet Still Far Behind Bank/BIA/BRF Specialists:** `v6` held farms **`+2.87` rounds later** (`26.54`, `bloon_circles = 30.80`), raised peak `3-0+` Republics by **`+59%`** (`1.216 -> 1.932`), raised mean peak cash by **`+$1,412`** (`$14,000 -> $15,412`, max `$28,727`), and built the **first-ever pure-R1 4-2 BRF** in a mirror (`vortex`). However, `peak_40/42 = 0.003` and `peak_bank/bia = 0.044/0.016` remain orders of magnitude below `redteam_long4_endurance`'s Bank/BIA/BRF boom.

---

## 6. Step 5 — Dual-Layer Exploitability Audit (`Gate 2A = FAIL`, `Gate 2B = FAIL`)

### 6a. Layer 5A — Standard 3-Seed × `400u` `mode=28` Audit (`200g` 24m + `200g` Offside)

| Exploiter Seed (Init) | `u100` MM24 | `u200` MM24 | `u300` MM24 | `u400` MM24 | Best 24-Map (`200g`, `W-D-L`, WR% [Paired CI] / [Wilson CI], Skew, AvgR) | Best Offside (`200g`, `W-D-L`, WR% [Paired CI] / [Wilson CI], Skew, AvgR) | Wall |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **`s1_main`** (`main_s18_search_v6`) | `50.50%` | `47.75%` | `53.00%` | **`69.25%`** | `u400`: `137-3-60` \| **`69.25%`** `[62.5, 75.8]` / `[62.5, 75.2]`, `+0.5pp`, `R=34.3` (**FAIL `+1.25pp`**) | `u400`: `96-0-104` \| **`48.00%`** `[40.5, 55.0]` / `[41.2, 54.9]`, `+6.0pp`, `R=35.7` (**PASS**) | `895.9s` |
| **`s2_cross`** (`exp_farm18_cross`) | `16.50%` | `24.00%` | `26.00%` | **`27.00%`** | `u400`: `54-0-146` \| **`27.00%`** `[21.0, 33.5]` / `[21.3, 33.5]`, `-6.0pp`, `R=20.8` (**PASS**) | `u400`: `59-0-141` \| **`29.50%`** `[23.5, 35.5]` / `[23.6, 36.2]`, `+3.0pp`, `R=19.5` (**PASS `-57.0pp`!**) | `773.5s` |
| **`s3_rush`** (`offside_s18_rush_def`) | `19.50%` | `24.25%` | `20.75%` | **`28.00%`** | `u400`: `56-0-144` \| **`28.00%`** `[21.0, 35.5]` / `[22.2, 34.6]`, `-4.0pp`, `R=17.3` (**PASS**) | `u400`: `105-0-95` \| **`52.50%`** `[46.0, 59.0]` / `[45.6, 59.3]`, `+9.0pp`, `R=15.2` (**PASS**) | `749.9s` |
| **3-Seed Summary (`v6`)** | — | — | — | — | **Worst `69.25%` (`FAIL` via `s1_main`) \| Mean `41.42%`** *(v5 mean `48.42%`)* | **Worst `52.50%` (`PASS`! `-34.0pp` vs v5!) \| Mean `43.33%`** *(v5 mean `58.50%`)* | `2,419s` |

- **Official `evaluate_single_policy_verdict(threshold=68.0)` over ALL `35 + 3 = 38` Attackers:** **`FAIL`** (`effective_worst_attacker_wr = 69.25%` via `s1_main:u400`; **`37/38` attackers `<= 59.00%`**, only `s1_main:u400` exceeded `68.0%` by `+1.25 pp`).
- **Official Offside-Only Verdict (`35 + 3 = 38` Attackers, `<= 68.0%`):** **`PASS`** (`effective_worst_attacker_wr = 59.00%` via `main_s17_search_v5_snap`; fresh worst `52.50%`).

### 6b. Layer 5B — Hard `mode=0` (`512/512` Pure vs `v6`, ZERO Bots!) Specialist Red-Team (`400u`, Apples-to-Apples vs `s16` & `s17`)

| Red-Team Exploiter (`mode=0`, `400u`) | `u100` | `u200` | `u300` | `u400` | Best Iterate (`200g`, `W-D-L`, WR% [Paired CI] / [Wilson CI], Skew, AvgR) | `s16` (`v4`) | `s17` (`v5`) | Delta vs `v5` / `v4` |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| **`redteam_off100_s3_rush`** (Offside `28k`) | `46.00%` | `61.50%` | `72.25%` | **`74.75%`** | `u400`: `149-1-50` \| **`74.75%`** `[69.0, 80.3]` / `[68.3, 80.3]`, `-8.5pp`, `R=13.96` | `71.75%` | `87.50%` | **`-12.75pp`** / `+3.00pp` |
| **`redteam_long4_endurance`** (Long-4 `42k` R1) | `66.25%` | `85.00%` | `84.50%` | **`90.00%`** | `u400`: `180-0-20` \| **`90.00%`** `[86.0, 94.0]` / `[85.1, 93.4]`, `+4.0pp`, `R=39.28` | `84.00%` | `79.00%` | `+11.00pp` / `+6.00pp` |
| ↳ **`redteam_long4_endurance`** (`160g` L4 Forks) | — | — | — | **`52.50%`** | `u400`: `84-0-76` \| **`52.50%`** `[45.6, 58.8]` / `[44.8, 60.1]`, `-10.0pp`, `R=34.98` | `60.31%` | `46.88%` | `+5.62pp` / **`-7.81pp`** |

- In the `160g` Long-4 Forks H2H against `redteam_long4_endurance`, `v6` still built **`0.0938` GZs/g** (`peak_gz=0.1313`) vs the attacker's `0.0063` GZs/g and stayed statistically even (`47.50%`, CI `[41.2, 54.4]`), whereas the attacker won `90.00%` from Round 1 by building **`0.369` peak Banks / `0.138` peak BIAs** (`43–68` Banks + `27–41` BIAs + `3–5` 4-0 BRFs per update in pure R1!) while `v6` built `0.013` Banks / `0.000` BIAs!

---

## 7. Step 6 — 66-Map `btdb_live` CPU Release Verify, Disk Hygiene & Root-Cause Action Plan

### 7a. 66-Map `btdb_live` CPU Verification (`CUDA_VISIBLE_DEVICES=""`, `verify_btdb_live_release.py`)

| Artifact | G1: 66-Map Oracle | G2: CPU Bench (`p50` / `p99` / `max` ms, `set_map`, RSS) | G3: 52-Action Decode | G4: Offline Dry-Run | G5: Rust Parity (`5` maps, `600` steps) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`checkpoints_phase2_v6/main_s18_search_v6.pt`** | `66/66` (`0`/`0`) | `4.32` / `5.89` / `6.55 ms` (`23.75 ms`, `584.8 MB`) | `52/52` (`0`/`0`) | `rc=0`, `Offside`, `PlaceDart[c70](424,438)`, `V=+0.664` | `max_diff=0.0`, `0` illegal, `100.0%` argmax | **`5/5 PASS`** |
| **[deploy_router_s18_release.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v6/deploy_router_s18_release.json)** (`65` -> `s18`, `indoor_pools` -> `main_c11`, `unique=2`) | `66/66` (`0`/`0`) | `4.42` / `5.74` / `6.92 ms` (`23.87 ms`, `596.1 MB`) | `52/52` (`0`/`0`) | `rc=0`, `Offside`, `PlaceDart[c70](424,438)`, `V=+0.664` | `max_diff=0.0`, `0` illegal, `100.0%` argmax | **`5/5 PASS`** |

- **`btdb_live/run_live.py` Default Status:** Retained cleanly on **`s16`** (`deploy_router_s16_release.json` / `main_s16_search_v4.pt`) because `main_s18_search_v6` did not pass Gate 1 (`H2H`), Gate 2A (`s1_main:u400 = 69.25%`), or Gate 2B (`74.75%` / `90.00%`).

### 7b. Disk Hygiene
- Pruned `30` intermediate checkpoint files (`1.837 GB`) across `checkpoints_phase2_v6/{main_s18_run,audit_*,redteam_*,target_*}/`, retaining ONLY `checkpoints_phase2_v6/main_s18_search_v6.pt` and `best.pt` for all `5` audit/red-team exploiters.
- **`C:` Free Space:** `32.79 GB` (start) -> **`32.28 GB`** (end).

### 7c. Root-Cause Synthesis: The Exact Complementary Yin-Yang Between `s17 (v5)` and `s18 (v6)`
Comparing `s17 (v5)` and `s18 (v6)` side by side reveals the exact Pareto frontier and why neither alone closed both layers simultaneously:

1. **Search v6's engineering fixes (`abf1be3`) worked *exactly* as intended — we simply swung the training prior pendulum too far toward anti-rush:**
   - In `s17 (v5)`, pruning 7 rushers + starving `exp_league_c13` caused Offside early-rush to collapse (`s2_cross = 86.5%`, `redteam_off = 87.5%`), while its lighter Offside pressure let it dominate macro/endurance (`60.0%` 24m vs `v4`, `53.25%` 3-seed 24m record, `59.0%` vs `long4_endurance`).
   - In `s18 (v6)`, putting **`75.5%` Offside cross/rush prior + `pool_35` rush density + `4` Offside PFSP search roots + `3` Offside slots** made `v6` the **strongest anti-rush / bot-suite defender ever trained** (`audit_s2_cross_s17: 86.5% -> 6.5%`, fresh `s2_cross: 86.5% -> 29.5%`, `TRAIN_R14 = 99.06%`, `M4 = 96.79%`), **but** pushed its early/mid-game play too defensive across all maps, costing it `-15 pp` in 24m macro H2H (`s1_main:u400 = 69.25%`) and letting pure-R1 Bank/BIA/BRF greed (`redteam_long4_endurance`, `long4_endurance`) out-scale it `90.0%` / `76.5%`.
2. **Pure-R1 Long-4 Economy (`Bank/BIA/BRF`) Still Has a Sharp Exploration Gap Despite `+0.0503` BRF Critic & `26.9%` GZ Policy:**
   - `v6`'s critic now values `3-0 -> 4-0` BRF at **`+0.0503`** (`2.7×` v5) and `0-3 -> 0-4` GZ at **`+0.0227`** (`85%` pos), and its pointer head picks `ace_03` (`28.1%`, `21.2%` argmax!).
   - Yet in pure R1 (`192g` mirror), `v6` builds only `0.003` BRFs and `0.044` Banks / `0.016` BIAs, while `redteam_long4_endurance` (trained with `mode=0` Long-4 forks + `ent=0.004`, NO anti-rush dilution) effortlessly discovers **pure-R1 Bank -> BIA -> 4-0 BRF** scaling (`43–68` Banks + `27–41` BIAs + `3–5` 4-0 BRFs per update!) and beats `v6` `90.0%` from R1!
3. **Concrete Blueprint for `s19` (Closing BOTH Layers Simultaneously):**
   - **Rebalance the Pareto pendulum (`~45%` Offside cross/rush, `~35%` macro mirrors, `~20%` floor; `2` Offside + `3` Long-4 + `3` MM PFSP slots, `sp=12 + pfsp=12 [off=3, l4=5, mm=4]`):** Keeps `audit_s2_cross_s17`, `redteam_off100_s3_rush_s17`, `redteam_off100_s3_rush_s18`, and `exp_league_c13` pinned enough to hold Offside `<= 55–65%`, without sacrificing macro tempo vs `s1_main` (`audit_s1_main_s18` `69.25%` + `main_s17_search_v5` + `main_s18_search_v6`!).
   - **Bridge Pure-R1 Bank/BIA/BRF Discovery Directly:** Add `redteam_long4_endurance_s18` (`90%` Bank/BIA/BRF specialist) into the Long-4 pool AND seed a **Long-4 Bank/BIA/BRF pure-R1 warm-start or imitation/distill anchor** (or longer `H=192–240` Long-4 search roots with forced `UpgradeP1(3-0->4-0)` / `UpgradeP2(2-2->2-3 Bank)` probes when `cash >= $3k–$12.5k` and `round >= 14`) so the unified champion learns to build Banks/BIAs/BRFs from Round 1 on Long-4 maps *without* surrendering R13–R16 Offside defense!
