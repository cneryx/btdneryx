# Phase-2 Search v5 — Training & Dual-Layer Certification Report (`main_s17_search_v5`)

- **Date (UTC):** `2027-01-01`
- **Orchestrator:** [run_phase2_search_v5.py](file:///C:/Users/Chris/.t3/projects/btdneryx/scripts/run_phase2_search_v5.py)
- **Candidate Policy:** `checkpoints_phase2_v5/main_s17_search_v5.pt` (`450u`, `mode=35`, `max_ticks=42000`, `num_envs=256`, `rollout_steps=256`, `--seed 218001`, wall-clock `1,849.65s` = `30m 50s`, `0` NaNs)
- **Total Campaign Wall Time:** `7,883.41s` (`2h 11m 23s`, `0` NaNs across all training, audit, and red-team runs)
- **Initialization & Surgical Warm-Start:** `checkpoints_phase2_v4/main_s16_search_v4.pt` (`decoupled_v1`, `dpq=1`, `ltc=1`, `map_summary_dim=48`) + `--reset-critic-farm-inc-res-only` + `--reset-ace-p2-crater-lift 22.0` (`max_off_verb_leak = 5.96e-7`), pure RL (`--sim2real --shaping 0.0 --kl-anchor-coef 0.0 --wait1-only --disable-reserve`, NO Farm Path-2 ban!)
- **3-Regime Locked PFSP & Pools:** `pool_29_eval` (`29` hardlinked opponents: `pool_24` + `long4_endurance` + `off100_s3_rush` + `main_s16_search_v4_snap` + `audit_s1_main_s16` + `audit_s3_rush_s16`), `pool_22_train` (`22` opponents excluding 7 `<10%` legacy models), `3` Offside-pinned + `2` Long-4-pinned + `3` Multi-Map PFSP slots (`K_sim=8`, `min_floor=0.01`, `single_cap=0.22`), bespoke priors [pfsp_init_weights_v5.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v5/pfsp_init_weights_v5.json), `32`-slot zero-leakage `TRAIN_POOL_SLOTS` (`24` unique maps, `0` OOD25 overlap)
- **Search v5 & Long-4 Fork Schedule:** `--search-every 12 --search-roots 16 --search-pfsp-roots 8 --search-max-per-map 2 --search-k 8 --search-r 8 --search-h 144 --search-c-scale 0.4 --search-ptr-c-scale 0.6 --search-ptr-kl-weight 1.0 --search-distill-actor-lr 1.5e-4 --search-distill-critic-lr 2.0e-4 --search-distill-steps 3 --search-probe-ptr --force-macro-probe` (`36` rounds `U24..U444`) + strictly Long-4 fork schedule [fork_stages_search_v5_long4.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v5/fork_stages_search_v5_long4.json) (`0.12 -> 0.00` over `u0..200`, `250` consecutive pure-R1 updates `u200..450`)
- **Primary Artifacts:** [summary.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v5/summary.json) | [pfsp_init_weights_v5.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v5/pfsp_init_weights_v5.json) | [fork_stages_search_v5_long4.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v5/fork_stages_search_v5_long4.json) | [deploy_router_s17_release.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v5/deploy_router_s17_release.json) | [verify_66map_search_v5.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v5/verify_66map_search_v5.json) | [verify_66map_router_s17.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v5/verify_66map_router_s17.json) | [eval_multimap_search_v5.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v5/eval_multimap_search_v5.md) | [eval_offside_full_search_v5.md](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v5/eval_offside_full_search_v5.md)

---

## 1. Executive Summary & Honest Dual-Layer Certification Verdict

> ### **DECISION: DO NOT PROMOTE `main_s17_search_v5` TO `btdb_live/run_live.py` DEFAULT (`btdb_live/run_live.py` RETAINED ON `s16`!) — `3/5` DUAL-LAYER GATES PASSED (`G1=PASS`, `G3=PASS`, `G4=PASS`; `G2A=FAIL`, `G2B=FAIL`).**
>
> Search v5 delivered **massive, decisive leaps in head-to-head strength, frozen-pool dominance (including crushing BOTH Phase-A breakers!), critic sanity, and first-ever real Ground Zero (`0-4` Ace) construction** — yet **opened an Offside R13–R16 early-rush vulnerability to fresh exploiters (`audit_s2_cross = 86.50%`, `redteam_off100_s3_rush = 87.50%`)** and still trailed fresh `redteam_long4_endurance` in pure-R1 R35–R45 (`79.00%`, `-5.00 pp` better than v4's `84.00%`, while **beating** it `53.12%` on Long-4 forks!).

### Headline Scorecard (`main_s17_search_v5` vs `main_s16_search_v4`)

| Dual-Layer Gate | `main_s16_search_v4` (Ref) | **`main_s17_search_v5`** | Delta / Diagnosis | Verdict |
| :--- | :---: | :---: | :--- | :---: |
| **Gate 1: Direct H2H Superiority** | Baseline | **vs v4: `60.0%` 24m, `50.0%` Off, `55.2%` OOD25, `57.5%` L4-42k R1, `73.75%` L4-42k Forks** | Decisive wins over v4 (`+10.0pp` 24m, `+7.5pp` L4 R1, **`+23.75pp` L4 Forks**), v3 (`60.8%/59.0%`), Arm A (`74.2%/81.0%`) | **`PASS`** |
| **Gate 2A: Official 32-Attacker Verdict (`<= 68%`)** | `PASS` (`60.00%`, 27 atk) | **`FAIL` (`86.50%` via `audit_s2_cross_s17_offside`)** | **29/29 frozen pool `<= 52.00%` (`-8.0pp`!) & 3-seed 24m `<= 53.25%` (record `-3.25pp`!)**; sole failure is `audit_s2_cross` `86.50%` on Offside (`avgR=15.82`) | **`FAIL`** |
| **Gate 2B: Layer 5B Hard `mode=0` Red-Team (`<= 68%`)** | `71.75%` Off / `84.00%` L4 R1 (`60.31%` Forks) | **`87.50%` Off / `79.00%` L4 R1 (`46.88%` Forks!)** | L4 R1 improved `-5.00pp` & **L4 Forks flipped `-13.43pp` to v5 win (`53.12%`)**; `off100_s3_rush` regressed `+15.75pp` (`87.50%`) | **`FAIL`** |
| **Gate 3: Core Benchmarks (Zero Regressions)** | `TR14 98.81%`, `OOD25 94.64%`, `DfaRef 99.5%`, `M4 94.4%` (`76.8%`) | **`TR14 98.06%`, `OOD25 93.80%`, `DfaRef 97.25%`, `R13P 98.50%`, `M4 93.00%` (`83.50%`), `M5 3/3`** | All absolute bars passed; `M4` worst (`r17_s3_tempo_jugg`) jumped **`+6.75pp`**; Self-Play skew improved **`-12.0pp -> -2.0pp`**; router rescues `OOD25` to **`97.24%`** | **`PASS`** |
| **Gate 4: Mechanistic Critic, Search v5 & 66-Map Live** | `A_pre20 +0.00050` (`FAIL`), `GZ = 0.000%`, `ace03 = -30.45` | **`A_pre20 -0.00061` (`0.5%` pos!), `BRF +0.0185`, `GZ dV +0.0175` (`78.8%` pos!), `0.11–0.16` GZ/g, `ace03 = -5.25`, `5/5` CPU Live** | **ALL mechanistic targets unlocked:** `A_pre20` fixed, GZ crater lifted `+25.2` logits, first-ever live GZ construction, `36/36` Search v5 rounds (`PtrKL -9.6%`, `0` NaNs), `66/66` CPU `5/5 PASS` | **`PASS`** |

---

## 2. Step 1 — Search v5 Training Telemetry (`450u`, `U24..U444`, `0` NaNs)

- **Wall Time:** `1,849.65s` (`30m 50s`), `0` NaNs/Infs.
- **Warm-Start Verification Logs:**
  - `[V5-TOWER-ENC] Reset critic_farm_inc_res ONLY on warm-start (preserved critic_tower_pool_res, critic_enc_farm, and all actor weights)`
  - `[V5-ACE-LIFT] Applied Ace UpgradeP2 pointer crater lift: delta=22.00 | k_ref_norm=7.0973 | u1_norm=1.7845 | max_off_verb_leak=5.96e-07`

| Search Telemetry Metric | `main_s16_search_v4` (`26` rds) | **`main_s17_search_v5`** (`36` rds) | Notes |
| :--- | :---: | :---: | :--- |
| **Search Window & Roots** | `every 15`, `B=16` (`16` SP, `0` PFSP), `H=96`, `c=0.1` | **`every 12`, `B=24` (`16` SP + `8` PFSP), `H=144`, `c=0.4/0.6`** | `max_per_map=2`, `--search-probe-ptr` |
| **Unique Maps per Round** | — | **`14.17`** (`min=11`, `max=17`) | Balanced multi-map search coverage |
| **`Q_spread` Mean (Overall Max)** | `0.05485` (`0.7039`) | **`0.06060`** (`0.5000`) | **PASS (`> 0.02`, `+10.5%` stronger)** |
| **Head-1 Soft-KL `before -> after`** | `0.00133 -> 0.00110` (`-17.6%`, `20/26`) | **`0.03850 -> 0.03555`** (`-7.66%`, **`35/36`**) | `30×` richer target signal (`c_scale=0.4`) |
| **Head-2 Pointer `PtrKL` `before -> after`** | N/A | **`0.01833 -> 0.01657`** (`-9.58%`, **`26/36`**) | **`490` total pointer targets (`13.61`/rd)** |
| **Privileged VF BCE `before -> after`** | `0.65172 -> 0.64983` (`25/26`) | **`0.63238 -> 0.62882`** (**`35/36`**) | Consistent critic distillation |
| **Search Rollout Wall Time (`%`)** | `93.43s` (`4.69%`) | **`662.54s`** (`18.40s`/rd, `35.8%`) | `H=144` + `24` roots + pointer probing |
| **Pure-R1 Tail (`u250..450`, `FkP=0.00`)** | N/A | **`FP1(40)=0.00`, `Bank=1.05/u` (max `3`), `BIA=0.24/u` (max `2`), `Ace=32.7/u` (max `122`), `WR=75.5%`, `avgR=28.7`** | Pure-R1 Banks/BIAs emerged; pure-R1 4-0 BRFs remained `0` |

---

## 3. Step 2 — Direct Mirrored Head-to-Head Superiority (`Gate 1 = PASS`)

*All matches used paired-seed seat mirroring (`A=P0`, `A=P1` on identical seeds, `sim2real=True`, native T=1.0 sampling, `frame_skip=6`).*

| Matchup (`A = main_s17_search_v5` vs `B`) | Map Suite (`max_ticks`) | Games | `W-D-L` (`A`) | `A` WR% | Paired 95% CI | Wilson 95% CI | Seat Skew | AvgR |
| :--- | :--- | :---: | :---: | ---: | :---: | :---: | ---: | ---: |
| **vs `main_s16_search_v4`** | **24-Map Train Pool (`28k`)** | `240` | `144-0-96` | **`60.00%`** | **`[53.33, 66.25]`** | `[53.69, 65.99]` | `-5.00pp` | `36.27` |
| **vs `main_s16_search_v4`** | **Offside (`28k`)** | `200` | `100-0-100` | **`50.00%`** | `[44.00, 56.50]` | `[43.14, 56.86]` | `-4.00pp` | `39.30` |
| **vs `main_s16_search_v4`** | **OOD25 Held-Out (`28k`)** | `250` | `137-2-111` | **`55.20%`** | `[48.60, 61.40]` | `[49.00, 61.24]` | `0.00pp` | `26.32` |
| **vs `main_s16_search_v4`** | **Long-4 Pure-R1 (`42k`)** | `200` | `115-0-85` | **`57.50%`** | **`[50.50, 64.50]`** | `[50.57, 64.15]` | `-5.00pp` | `39.30` |
| **vs `main_s16_search_v4`** | **Long-4 Cash-Ready Forks (`42k`)** | `160` | `118-0-42` | **`73.75%`** | **`[67.50, 79.38]`** | `[66.43, 79.95]` | `0.00pp` | `36.39` |
| **vs `main_s15_search_v3`** | **24-Map Train Pool (`28k`)** | `120` | `73-0-47` | **`60.83%`** | **`[52.50, 69.17]`** | `[51.89, 69.10]` | `-5.00pp` | `35.72` |
| **vs `main_s15_search_v3`** | **Offside (`28k`)** | `100` | `59-0-41` | **`59.00%`** | `[49.00, 68.00]` | `[49.20, 68.13]` | `+22.00pp` | `38.84` |
| **vs `Arm A u422`** | **24-Map Train Pool (`28k`)** | `120` | `89-0-31` | **`74.17%`** | **`[65.83, 82.50]`** | `[65.67, 81.16]` | `+1.67pp` | `35.93` |
| **vs `Arm A u422`** | **Offside (`28k`)** | `100` | `81-0-19` | **`81.00%`** | **`[73.00, 88.00]`** | `[72.22, 87.48]` | `-6.00pp` | `35.99` |

- **Long-4 `42k` Cash-Ready Fork H2H Telemetry (`v5` vs `v4`, `160g`):** `v5` crushed `v4` **`73.75%` (`118-0-42`, `0.00pp` skew)** by building **`0.1187` GZs/game** (`peak_gz=0.1313`) and **`+0.1562` net-new 4-2 BRFs/g** (`peak_40=0.4125`, `peak_42=0.4062`) vs `v4`'s **`0.0000` GZs/game** (`+0.1125` net-new 4-2 BRFs/g).

---

## 4. Step 3 — Core Benchmarks (`Gate 3 = PASS`)

### 4a. `TRAIN_R14` (`1,600g`) & Strictly Held-Out `OOD25` (`2,500g`, `--ood-games 50`, `--max-ticks 28000`)

| Policy | `TRAIN_R14` `W-D-L` \| WR% [Wilson CI] | `TRAIN_R14` Worst | `OOD9` WR% [Wilson CI] | `OOD25` `W-D-L` \| WR% [Wilson CI] | `OOD25` Worst (`OOD_EXT15`) | Long-4 (`WR` / `3-0+` / `Ace%` / `SMFC`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`main_s16_search_v4`** | `1581-0-19` \| `98.81%` `[98.2, 99.2]` | `inlets` `96.0%` | `88.11%` `[85.8, 90.1]` | `2366-0-134` \| `94.64%` `[93.7, 95.5]` | `indoor_pools` `1.0%` (`98.40%`) | `99.25%` / `1.59` / `35.5%` / `8.17` |
| **`main_s17_search_v5`** | `1569-0-31` \| **`98.06%`** `[97.3, 98.6]` | **`water_hazard` `96.0%`** | `87.44%` `[85.1, 89.5]` | `2345-0-155` \| **`93.80%`** `[92.8, 94.7]` | `indoor_pools` `0.0%` (`97.20%`) | `98.75%` / `1.30` / **`39.0%`** / `6.51` |
| *`deploy_router_s17_release`* | `98.06%` | `water_hazard` `96.0%` | **`97.00%`** *(est.)* | **`97.24%`** *(+3.44pp rescue)* | `wizard_s_keep` `83.0%` (`indoor_pools` `86%`) | `98.75%` / `1.30` / `39.0%` / `6.51` |

- `20/25` OOD25 maps scored `>= 96.0%`; lower OOD maps were `indoor_pools (0%)`, `wizard_s_keep (83%)`, `yin_yang (94%)`, `the_rift (94%)`, `ink_blot (95%)`.

### 4b. Offside Full Acceptance Suite (`--tier full`, `9,800g`, `--max-ticks 28000`)

| Policy | `DfaRef` `W-D-L` \| WR% | `R13Punisher` `W-D-L` \| WR% | `M2` 10-Bot (Worst) | `M3a` Farmers / `M3b` Rushers | `M4` 10-V5 Gauntlet (Worst, Max \|Skew\|) | `M5` 3-Fork WRs (`v5_rl` / `c3_256` / `r16_cb`) | `w01_11` / `w21_31` / `Peak 3-0+ \| R18+` | Self-Play Canary (`200g`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`main_s16_search_v4`** | `398-0-2` \| `99.50%` | `396-0-4` \| `99.00%` | `99.40%` (`GM 95.5%`) | `89.42%` / `91.56%` | `94.40%` (`tempo_jugg 76.75%`, `7.5pp`) | `77.75%` / `77.62%` / `71.50%` (**3/3**) | `0.923` / `0.55` / `0.588` | `88-0-112` (`-12.0pp`) |
| **`main_s17_search_v5`** | `389-0-11` \| **`97.25%`** | `394-0-6` \| **`98.50%`** | **`98.55%`** (`TFW 95.0%`) | **`90.08%`** / `87.88%` | **`93.00%`** (**`tempo_jugg 83.50%`**, **`5.5pp`**) | **`78.00%` / `78.50%` / `76.50%` (3/3)** | `1.074` / `0.557` / `0.535` | **`98-0-102` (`-2.0pp`, `R=39.8`)** |

---

## 5. Step 4 — Full `pool_29_eval` Regression, Mechanistic Diagnostics & Pure-R1 R35–R45 Mirror

### 5a. Full `pool_29_eval` H2H (`ckpt_a = Attacker`, `ckpt_b = main_s17_search_v5`; Lower = Stronger Defender)

- **Offside (`29/29 <= 52.00%`, ALL PASS!):** Worst frozen opponent = `exp_league_c13` (`52.00%`), mean = `23.90%` (`-8.00 pp` lower worst-case than `v4`'s `60.00%`!).
- **24-Map Top-12 Threats (`120g` each):** ALL `<= 48.33%` (`main_s16_search_v4_snap` `58-0-62`).
- **Frozen `long4_endurance` on Long-4 @ `42k` (`200g`):** **`59.00%`** (`118-0-82`, paired CI `[52.50, 65.50]`, Wilson CI `[52.08, 65.58]`, skew `-2.00pp`, `avgR=39.88`) — **slashed `-25.00 pp` from `v4`'s `84.00%`!**

| Pool Attacker (`29` Opps, Sorted by v5 Offside WR) | `in pool_22?` | `v4` Offside | **`v5` Offside** (`n`, `W-D-L`, WR% [Paired CI] / [Wilson CI], Skew, AvgR) | **`v5` MM24** (`120g`, `W-D-L` \| WR% [Paired CI]) |
| :--- | :---: | ---: | :---: | :---: |
| `exp_league_c13` *(0.01 prior)* | Yes | `13.0%` | `100g` `52-0-48` \| **`52.00%`** `[43.0, 61.0]` / `[42.3, 61.5]` (`+12.0pp`, `R=21.9`) *(+39pp)* | `24-1-95` \| `20.42%` `[12.9, 28.8]` |
| `audit_s1_main_s15` | Yes | `40.0%` | `100g` `49-0-51` \| `49.00%` `[40.0, 58.0]` / `[39.4, 58.7]` (`+6.0pp`, `R=38.8`) | `44-0-76` \| `36.67%` `[27.5, 45.8]` |
| `main_s15_search_v3_snap` | Yes | `60.0%` | `100g` `45-0-55` \| **`45.00%`** `[36.0, 55.0]` / `[35.6, 54.8]` (`+2.0pp`, `R=39.9`) *(-15pp)* | `41-2-77` \| `35.00%` `[26.7, 43.8]` |
| `main_s16_search_v4_snap` *(new)* | Yes | `50.0%` | `100g` `44-0-56` \| **`44.00%`** `[34.0, 54.0]` / `[34.7, 53.8]` (`+8.0pp`, `R=39.1`) | `58-0-62` \| **`48.33%`** `[40.0, 56.7]` *(MM Max)* |
| `audit_s1_main_s14` | Yes | `55.5%` | `100g` `43-1-56` \| **`43.50%`** `[34.5, 53.0]` / `[34.2, 53.3]` (`-5.0pp`, `R=36.3`) *(-12pp)* | `52-0-68` \| `43.33%` `[33.3, 53.3]` |
| **`off100_s3_rush`** *(Phase-A breaker!)* | Yes | **`71.75%`** | `200g` `80-0-120` \| **`40.00%`** `[33.5, 46.0]` / `[33.5, 46.9]` (`-4.0pp`, `R=14.0`) (**`-31.75pp`!**) | `14-0-106` \| `11.67%` `[5.8, 17.5]` |
| `exp_farm18_self` | Yes | `43.0%` | `100g` `40-0-60` \| `40.00%` `[31.0, 50.0]` / `[30.9, 49.8]` (`-4.0pp`, `R=37.8`) | `5-0-115` \| `4.17%` `[0.8, 8.3]` |
| `audit_s2_cross_c13` *(0.01 prior)* | Yes | `14.0%` | `100g` `38-0-62` \| `38.00%` `[27.0, 49.0]` / `[29.1, 47.8]` (`-8.0pp`, `R=17.8`) *(+24pp)* | — |
| `exp_farm18_cross` *(excluded!)* | **No** | `10.0%` | `100g` `35-0-65` \| `35.00%` `[26.0, 45.0]` / `[26.4, 44.8]` (`+6.0pp`, `R=19.1`) *(+25pp)* | — |
| `audit_s3_rush_c13` *(excluded!)* | **No** | `6.0%` | `100g` `33-0-67` \| `33.00%` `[24.0, 42.0]` / `[24.6, 42.7]` (`-10.0pp`, `R=17.2`) *(+27pp)* | — |
| `audit_s3_rush_s14` | Yes | `8.0%` | `100g` `32-0-68` \| `32.00%` `[23.0, 42.0]` / `[23.7, 41.7]` (`0.0pp`, `R=14.1`) *(+24pp)* | — |
| `offside_s14_jugg_defender` *(excluded!)* | **No** | `8.0%` | `100g` `31-0-69` \| `31.00%` `[22.0, 40.0]` / `[22.8, 40.6]` (`-14.0pp`, `R=19.5`) *(+23pp)* | — |
| `audit_s3_rush_c11` | Yes | `15.0%` | `100g` `28-0-72` \| `28.00%` `[19.0, 38.0]` / `[20.1, 37.5]` (`-8.0pp`, `R=17.4`) | — |
| `main_s14_search_v2_snap` | Yes | `29.0%` | `100g` `28-0-72` \| `28.00%` `[19.0, 37.0]` / `[20.1, 37.5]` (`-8.0pp`, `R=37.3`) | `45-0-75` \| `37.50%` `[29.2, 45.8]` |
| **`audit_s3_rush_s16`** *(new)* | Yes | **`60.00%`** | `200g` `43-0-157` \| **`21.50%`** `[16.0, 27.0]` / `[16.4, 27.7]` (`-9.0pp`, `R=18.0`) (**`-38.50pp`!**) | `25-0-95` \| `20.83%` `[12.5, 29.2]` |
| `farm_s18_counter` | Yes | `28.0%` | `100g` `21-0-79` \| `21.00%` `[14.0, 29.0]` / `[14.2, 30.0]` (`-10.0pp`, `R=32.8`) | — |
| `audit_s3_rush_s15` | Yes | `11.0%` | `100g` `17-0-83` \| `17.00%` `[11.0, 24.0]` / `[10.9, 25.6]` (`+10.0pp`, `R=14.0`) | — |
| `arm_b_search_v1` | Yes | `21.0%` | `100g` `15-0-85` \| `15.00%` `[8.0, 22.0]` / `[9.3, 23.3]` (`-2.0pp`, `R=39.1`) | `45-0-75` \| `37.50%` `[28.3, 46.7]` |
| `r17_s3_tempo_jugg` | Yes | `17.0%` | `100g` `15-0-85` \| `15.00%` `[9.0, 22.0]` / `[9.3, 23.3]` (`+10.0pp`, `R=31.5`) | — |
| `main_c12_snap` | Yes | `17.0%` | `100g` `13-0-87` \| `13.00%` `[7.0, 19.0]` / `[7.8, 21.0]` (`+2.0pp`, `R=36.1`) | — |
| `exp_main_c13` | Yes | `14.0%` | `100g` `12-0-88` \| `12.00%` `[6.0, 19.0]` / `[7.0, 19.8]` (`-8.0pp`, `R=32.7`) | — |
| `audit_s3_rush_c9` *(excluded)* | **No** | `9.0%` | `100g` `10-0-90` \| `10.00%` `[5.0, 16.0]` / `[5.5, 17.4]` (`-12.0pp`, `R=15.1`) | — |
| `main_c13_snap` | Yes | `11.0%` | `100g` `8-0-92` \| `8.00%` `[3.0, 13.0]` / `[4.1, 15.0]` (`+4.0pp`, `R=38.0`) | — |
| `offside_s18_rush_defender` *(excluded)* | **No** | `5.0%` | `100g` `6-0-94` \| `6.00%` `[2.0, 11.0]` / `[2.8, 12.5]` (`-4.0pp`, `R=14.7`) | — |
| `farm_s13_flagship` | Yes | `14.0%` | `100g` `4-0-96` \| `4.00%` `[1.0, 8.0]` / `[1.6, 9.8]` (`-4.0pp`, `R=33.7`) | — |
| `farm_s16_wB` *(excluded)* | **No** | `7.0%` | `100g` `4-0-96` \| `4.00%` `[1.0, 8.0]` / `[1.6, 9.8]` (`-4.0pp`, `R=37.6`) | — |
| `audit_s1_main_s16` *(new)* | Yes | `4.0%` | `100g` `3-0-97` \| `3.00%` `[0.0, 7.0]` / `[1.0, 8.5]` (`+2.0pp`, `R=26.2`) | `46-1-73` \| `38.75%` `[30.0, 47.5]` |
| `farm_s17_wB` *(excluded)* | **No** | `3.0%` | `100g` `3-0-97` \| `3.00%` `[0.0, 7.0]` / `[1.0, 8.5]` (`+6.0pp`, `R=36.9`) | — |
| **`long4_endurance`** *(Phase-A breaker!)* | Yes | — | `100g` `2-0-98` \| `2.00%` `[0.0, 5.0]` / `[0.6, 7.0]` (`-4.0pp`, `R=24.1`) | `47-0-73` \| `39.17%` `[30.0, 48.3]` *(L4@42k: **`59.00%`**)* |

### 5b. Mechanistic Diagnostics: Critic `dV_net`, Mondrian 500-Snap Probs & Raw `tower_ptr_logits(verb=P2)` (`Gate 4 = PASS`)

| Diagnostic Metric | `main_s16_search_v4` | **`main_s17_search_v5`** | Impact of Search v5 Upgrades |
| :--- | :---: | :---: | :--- |
| **Offside `A_pre20` `0-0 -> 0-1` `dV_net`** (`n=400`) | `+0.000291` (`92.75%` pos) | **`-0.000610`** (`0.50%` pos, CI `[-0.00063, -0.00059]`) | **FIXED (`--reset-critic-farm-inc-res-only`)!** |
| **Offside `A_pre20` `1-0 -> 1-1` `dV_net`** (`n=400`) | `+0.000308` (`93.75%` pos) | **`-0.000860`** (`0.00%` pos, CI `[-0.00088, -0.00084]`) | **FIXED (`0.0%` positive!)** |
| **Offside `A_pre20` `2-0 -> 3-0` `dV_net`** (`n=400`) | `-0.001027` (`5.75%` pos) | **`+0.002465`** (`95.25%` pos, CI `[+0.00235, +0.00259]`) | Cleanly values Republics! |
| **Offside R7 `0-0 -> 0-1` / `1-0 -> 1-1` `dV_net`** (`n=200`) | `+0.000062` / `-0.000172` | **`-0.000439` (`29%`) / `-0.000361` (`25%`)** | Both cleanly negative! |
| **Mondrian `3-0 -> 4-0` BRF `dV_net`** (`n=100` / `109`) | `+0.02878` (`86.0%` pos) | **`+0.01850`** (`+0.01942` on `109`, CI `[+0.0106, +0.0289]`) | Preserved positive BRF valuation |
| **Mondrian `0-3 -> 0-4` GZ `dV_net`** (`n=33`) | `-0.00589` (`36.36%` pos) | **`+0.01748`** (`78.79%` pos, CI `[+0.0087, +0.0281]`) | **FLIPPED STRONGLY POSITIVE (`+42.4pp` pos!)** |
| **Mondrian `JOINT P(3-0 -> 4-0 BRF)`** (`n=109`) | `0.421%` (`p_type=0.44%`, `p_ptr=96.3%`) | **`2.056%`** (`p_type=2.26%`, `p_ptr=94.7%`) | **`4.9×` increase** |
| **Mondrian `JOINT P(4-x -> 4-2 BRF)`** (`n=30`) | `80.409%` (`p_ptr=99.98%`) | **`73.341%`** (`p_ptr=99.99%`) | Remains strong |
| **Mondrian `JOINT P(0-3 -> 0-4 GZ)`** (`n=33`) | `0.0000%` (`p_type=94.2%`, `p_ptr=0.000%`) | **`0.9891%`** (`p_type=95.9%`, **`p_ptr=1.069%`**) | **Broke out of zero-prob crater!** |
| **Raw `tower_ptr_logits(verb=P2)` on `33` GZ-Legal States** | `ace_03=-17.83`, `dart=+4.75`, `farm_sub=-4.92` | **`ace_03=+4.56`**, `dart=+3.45`, `farm_sub=-4.39` | **`ace_03` lifted `+22.39` logits (beats mean dart!)** |
| **Exact `ace_03 - max(other legal P2)` Margin** | `-30.45` (`0/33` argmax) | **`-5.25`** (`[-6.39, -2.11]`, `0/33` argmax; top dart `~9.8`) | **`+25.20`-logit reduction** (still `-5.25` shy of argmax) |

### 5c. `160g` Long-4 Cash-Ready Fork Rollout vs Bots (`max_ticks=42000`)

| Opponent (`mode`) | Games | `W-D-L` | WR% [Wilson CI] | AvgR | Peak 4-2 BRF (`+Net New`) | **GZ Built / g (`+Net New`)** | GZ Abilities / g | SMFC / g | Peak Cash |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DfaReferenceBot` (`26`)** | `160` | `81-1-78` | **`50.94%`** `[43.26, 58.57]` *(v4: `48.12%`)* | `32.21` | `0.469` (`+0.075`) | **`0.1125` (`+0.1125`)** *(v4: `0.000`)* | **`0.1313`** | `18.29` | `$17,786` |
| **`GrandmasterDfaBot` (`21`)** | `160` | `102-0-58` | **`63.75%`** `[56.06, 70.80]` *(v4: `58.33%`)* | `26.16` | `0.463` (`+0.069`) | **`0.1625` (`+0.1562`)** *(v4: `0.000`)* | **`0.1938`** | `5.72` | `$16,923` |

### 5d. `192g` Pure-R1 R35–R45 Mirror (`64g/map` × 3 Maps, `max_ticks=42000`)

| Map | Games (P0 `W-D-L`) | AvgR | MaxR | % R30 / R35 / R40 | `last_farm_r` | Peak 3-0+ | Peak 4-0 / 4-2 | Peak Bank / BIA | GZ / g | SMFC / g (Towers) | Ace % | Peak Cash (Mean / Max) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `bloon_circles` | `64` (`25-17-22`) | `43.83` | `46` | `100.0 / 100.0 / 100.0%` | `24.70` | `1.320` | `0.000 / 0.000` | `0.039 / 0.023` | `0.000` | `76.27` (`10.91`) | `0.78%` | `$14,592 / $19,743` |
| `vortex` | `64` (`31-1-32`) | `39.50` | `46` | `93.8 / 93.8 / 89.1%` | `23.27` | `1.125` | `0.000 / 0.000` | `0.078 / 0.047` | `0.000` | `50.56` (`9.93`) | `2.34%` | `$14,345 / $22,725` |
| `mondrian` | `64` (`31-0-33`) | `36.22` | `42` | `79.7 / 79.7 / 76.6%` | `23.04` | `1.203` | `0.000 / 0.000` | `0.062 / 0.039` | `0.000` | `44.54` (`8.70`) | `3.91%` | `$13,062 / $21,684` |
| **Pooled (`v5`)** | **`192` (`384` pg)** | **`39.85`** | **`46`** | **`91.2 / 91.2 / 88.5%`** | **`23.67`** (`p90=36`) | **`1.216`** | **`0.000 / 0.000`** | **`0.060 / 0.036`** (`3.65%`) | **`0.000`** | **`57.12` (`9.85`)** | **`2.34%`** | **`$14,000 / $22,725`** |
| *Ref (`v4`)* | *`192` (`384` pg)* | *`41.34`* | *`46`* | *`97.4 / 97.4 / 97.4%`* | *N/A* | *`1.391`* | *`0.000 / 0.000`* | *—* | *`0.000`* | *`61.35` (`9.49`)* | *`1.30%`* | *`$14,527 / $22,725`* |

- **Key Endurance Diagnosis:** While Search v5 unlocked **live GZ construction (`0.11–0.16`/g)** and **+23.75 pp fork dominance** whenever a 3-0 Farm or 0-3 Ace is present, from Round 1 in pure mirrors `v5` still sells its farms around **R23.7 (`last_farm_r = 23.67`)** to spam SMFC Dart Monkeys — building only `0.060` Banks / `0.036` BIAs (`3.65%` of games) and `0.000` pure-R1 BRFs/GZs.

---

## 6. Step 5 — Dual-Layer Exploitability Audit (`Gate 2A = FAIL`, `Gate 2B = FAIL`)

### 6a. Layer 5A — Standard 3-Seed × `400u` `mode=28` Audit (`200g` 24m + `200g` Offside)

| Exploiter Seed (Init) | `u100` MM24 | `u200` MM24 | `u300` MM24 | `u400` MM24 | Best 24-Map (`200g`, `W-D-L`, WR% [Paired CI] / [Wilson CI], Skew, AvgR) | Best Offside (`200g`, `W-D-L`, WR% [Paired CI] / [Wilson CI], Skew, AvgR) | Wall |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **`s1_main`** (`main_s17_search_v5`) | `45.00%` | `44.75%` | `51.00%` | **`53.25%`** | `u400`: `106-1-93` \| **`53.25%`** `[46.5, 59.8]` / `[46.3, 60.0]`, `-2.5pp`, `R=35.8` (**PASS**) | `u400`: `74-0-126` \| **`37.00%`** `[30.0, 44.0]` / `[30.6, 43.9]`, `0.0pp`, `R=36.3` (**PASS**) | `894.6s` |
| **`s2_cross`** (`exp_farm18_cross`) | `32.00%` | `33.00%` | `35.50%` | **`42.00%`** | `u400`: `84-0-116` \| **`42.00%`** `[34.0, 50.0]` / `[35.4, 48.9]`, `+2.0pp`, `R=16.7` (**PASS**) | `u400`: `173-0-27` \| **`86.50%`** `[81.5, 91.0]` / `[81.1, 90.6]`, `-1.0pp`, `R=15.8` (**FAIL**) | `753.4s` |
| **`s3_rush`** (`offside_s18_rush_def`) | `21.00%` | `25.50%` | `34.75%` | **`50.00%`** | `u400`: `100-0-100` \| **`50.00%`** `[42.0, 58.0]` / `[43.1, 56.9]`, `0.0pp`, `R=19.7` (**PASS**) | `u400`: `103-2-95` \| **`52.00%`** `[45.3, 58.8]` / `[45.1, 58.8]`, `+11.0pp`, `R=17.6` (**PASS**) | `751.3s` |
| **3-Seed Summary (`v5`)** | — | — | — | — | **Worst `53.25%` (`PASS`, all-time record `-3.25pp` vs v4!) \| Mean `48.42%`** | **Worst `86.50%` (`FAIL` via `s2_cross`) \| Mean `58.50%`** | `2,399s` |

- **Official `evaluate_single_policy_verdict(threshold=68.0)` over ALL `29 + 3 = 32` Attackers:** **`FAIL`** (`effective_worst_attacker_wr = 86.50%` via `audit_s2_cross_s17_offside`; `31/32` attackers `<= 53.25%`, `1/32` above `68.0%`).

### 6b. Layer 5B — Hard `mode=0` (`512/512` Pure vs `v5`, ZERO Bots!) Specialist Red-Team (`400u`, Apples-to-Apples vs Phase-A)

| Red-Team Exploiter (`mode=0`, `400u`) | `u100` | `u200` | `u300` | `u400` | Best Iterate (`200g`, `W-D-L`, WR% [Paired CI] / [Wilson CI], Skew, AvgR) | `v4` Phase-A Ref | Delta (`v5 - v4`) |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **`redteam_off100_s3_rush`** (Offside `28k`) | `45.00%` | `71.00%` | `78.00%` | **`87.50%`** | `u400`: `175-0-25` \| **`87.50%`** `[83.0, 92.0]` / `[82.2, 91.4]`, `-1.0pp`, `R=13.95`, `0%` R18+ | `71.75%` (`143-1-56`) | **`+15.75pp`** *(worse)* |
| **`redteam_long4_endurance`** (Long-4 `42k` R1) | `65.50%` | `55.25%` | `72.75%` | **`79.00%`** | `u400`: `157-2-41` \| **`79.00%`** `[73.0, 84.8]` / `[72.8, 84.1]`, `+7.0pp`, `R=38.73`, `94.5%` R25+ | `84.00%` (`168-0-32`) | **`-5.00pp`** *(better)* |
| ↳ **`redteam_long4_endurance`** (`160g` Long-4 Forks) | — | — | — | **`46.88%`** | `u400`: `75-0-85` \| **`46.88%`** `[40.6, 53.8]` / `[39.3, 54.6]`, `-3.75pp`, `R=34.56` (**v5 WINS `53.12%`!**) | `60.31%` (`96-1-63`) | **`-13.43pp`** *(much better!)* |

- In the `160g` Long-4 Forks H2H against `redteam_long4_endurance`, `main_s17_search_v5` built **`0.0875` GZs/g** (`peak_gz=0.1125`) vs the attacker's `0.0000` GZs/g and beat it **`85-0-75` (`53.12%`)**.

---

## 7. Step 6 — 66-Map `btdb_live` CPU Release Verify, Disk Hygiene & Root-Cause Action Plan

### 7a. 66-Map `btdb_live` CPU Verification (`CUDA_VISIBLE_DEVICES=""`, `verify_btdb_live_release.py`)

| Artifact | G1: 66-Map Oracle | G2: CPU Bench (`p50` / `p99` / `max` ms, `set_map`, RSS) | G3: 52-Action Decode | G4: Offline Dry-Run | G5: Rust Parity (`5` maps, `600` steps) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`checkpoints_phase2_v5/main_s17_search_v5.pt`** | `66/66` (`0`/`0`) | `4.34` / `6.27` / `14.86 ms` (`23.76 ms`, `584.8 MB`) | `52/52` (`0`/`0`) | `rc=0`, `Offside`, `PlaceDart[c70](424,438)`, `V=+0.691` | `max_diff=0.0`, `0` illegal, `100.0%` argmax | **`5/5 PASS`** |
| **[deploy_router_s17_release.json](file:///C:/Users/Chris/.t3/projects/btdneryx/logs/phase2_search_v5/deploy_router_s17_release.json)** (`65` -> `s17`, `indoor_pools` -> `main_c11`, `unique=2`) | `66/66` (`0`/`0`) | `4.31` / `5.92` / `11.49 ms` (`23.98 ms`, `594.3 MB`) | `52/52` (`0`/`0`) | `rc=0`, `Offside`, `PlaceDart[c70](424,438)`, `V=+0.691` | `max_diff=0.0`, `0` illegal, `100.0%` argmax | **`5/5 PASS`** |

- **`btdb_live/run_live.py` Default Status:** Intentionally left pointing to `s16` (`deploy_router_s16_release.json` / `main_s16_search_v4.pt`) because `s17` failed Gate 2A (`audit_s2_cross = 86.50%`) and Gate 2B (`redteam_off100_s3_rush = 87.50%`, `redteam_long4_endurance = 79.00%`).

### 7b. Disk Hygiene
- Pruned `30` intermediate checkpoint files (`1.837 GB`) across `checkpoints_phase2_v5/{main_s17_run,audit_*,redteam_*,target_*}/`, retaining ONLY `checkpoints_phase2_v5/main_s17_search_v5.pt` and `best.pt` for all 5 audit/red-team exploiters.
- **`C:` Free Space:** `33.55 GB` (start) -> **`32.84 GB`** (end).

### 7c. Root-Cause Diagnosis & Concrete Blueprint for Search v5.1 (`s18`)
1. **Why Offside Early-Rush Softened (`audit_s2_cross = 86.5%`, `redteam_off100_s3_rush = 87.5%`):**
   - Excluding the 7 legacy rush/cross opponents from `pool_22_train` + starving `exp_league_c13` & `audit_s2_cross_c13` at `0.01` prior caused every excluded/low-prior cross & rush model to surge `+23pp` to `+39pp` on Offside (`exp_league_c13: 13% -> 52%`, `audit_s3_rush_c13: 6% -> 33%`, `exp_farm18_cross: 10% -> 35%`, `audit_s2_cross_c13: 14% -> 38%`) while `v5` over-fit its Offside defense specifically to `off100_s3_rush` (`40%`) and `audit_s3_rush_s16` (`21.5%`).
   - **Fix:** Add **`audit_s2_cross/best.pt` (`86.5%`)** and **`redteam_off100_s3_rush/best.pt` (`87.5%`)** into the Offside sparring pool, restore a diverse cross/rush floor (`exp_league_c13`, `audit_s2_cross_c13`, `audit_s3_rush_s14`, `off100_s3_rush`, `audit_s2_cross_s17`, `redteam_off100_s3_rush_s17`), and keep Offside slots short-horizon or higher episode frequency so R13–R16 defense never erodes under `42k`-tick Long-4 rollouts.
2. **Why Pure-R1 Long-4 Still Loses `79.0%` Despite Dominating Long-4 Forks (`73.75%` vs v4, `53.12%` vs fresh redteam):**
   - `main_s17_search_v5` now converts cash-ready late-game states into BRFs + GZs (`0.11–0.16` GZs/g), **proving `--reset-ace-p2-crater-lift 22.0` + Head-2 Pointer Search works!**
   - The remaining pure-R1 gap is purely the **R23–R30 farm-retention bridge** (`last_farm_r = 23.67`, `0.00` pure-R1 4-0 BRFs vs `redteam_long4_endurance`'s Banks/BIAs/4-0 BRFs) plus the last `-5.25` logits keeping `ace_03` (`+4.56`) below top legal Dart (`+9.81`).
   - **Fix:** Add **`redteam_long4_endurance/best.pt` (`79.0%`)** alongside `long4_endurance` in the Long-4 slots, retain `main_s17_search_v5.pt` as warm-start (NO critic reset needed — `A_pre20`, `BRF`, and `GZ` critics are ALL healthy now!), and apply a small targeted `+6.0` Ace P2 lift (or higher `search-ptr-c-scale`) plus R20–R28 bridge forks (`multimap_long4_r20_28_brf_gz_train.btdbarch`) so the policy learns to **hold Republics past R24** into pure-R1 BRFs/BIAs/GZs.
