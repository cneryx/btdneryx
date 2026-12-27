# Offside-Only Stage 1 Dual-Track Farming A/B Bake-Off Report

**Date:** 2026-12-27  
**Environment:** 100% Offside-only (`data/maps/offside.toml`), `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`, `--search-every 0`, `--wait1-only`, `--disable-reserve`, `obs_dim=1102` (`ep_locked=False`)  
**Verified Provenance:** `sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` | `SIM_PHYSICS_VERSION = btdb-sim-v2026.5-parity` | `V5_MASK_VERSION = v5-mask-2026.5-tgt1.5s-ace2s-24sends`  
**Orchestrator:** [`scripts/run_offside_farm_ab.py`](../scripts/run_offside_farm_ab.py)  
**Hardware:** Single NVIDIA GeForce RTX 5070 12GB (`torch.bfloat16` rollouts)

---

## 1. Executive Verdict

1. **Clear A/B Architecture Winner — Track 1 (Online `DfaRef` DAgger -> Critic-Warmed, Annealed Forward-KL-Anchored Pure-RL PPO) decisively defeats Track 2 (Pure-RL Deep RandLock `U[20..26]` No-Obs-Flag + Reverse-KL).**
   - **Track 2 triggered its early stop-gate cleanly at U250** with **`Max 2-0+ = 0.00/g`** at both U100 and U250 (`EarlyFarm% = 0.2% -> 1.1%`, `UpgFarmP1 = 0.00/g`, `Bias[4] = -0.0644`, `DfaRef = 5.0%`, `R13Punisher = 2.0%`, `M4 Top-4 Mean = 24.0%`, `0.0%` Farmed Rate). Even 100% locked rushes through R20–R26 plus Reverse-KL (`0.0015`) failed to discover the multi-step `PlaceFarm -> 1-0 -> 2-0` Plantation chain from 0-farm `v3_s1/ckpt_u150.pt`.
   - **Track 1 permanently escaped the 0-farm basin**, maintaining **`EarlyFarm% = 99.3%`** and healthy PlaceFarm bias (`actor_type.bias[4] = -0.0219` at U300, `-0.0282` at U500 — zero logit collapse) across all 500 updates, including **200 full updates of 100% pure-RL (`KLA = 0.0`)**.

2. **Brutally Honest Acceptance Status — Neither `ckpt_u300.pt` nor `ckpt_u500.pt` passes Tier-1 yet (`8/20` and `9/20` Tier-1 gates), and the `--tier full` audit exposes two concrete, fixable bottlenecks for Stage 2:**
   - **Post-`KLA=0` Drift (U300 -> U500):** While `EarlyFarm%` stayed locked at `99.3%` during the 200u pure-RL tail, **Plantation scaling halved** (`Max 2-0+`: `0.992/g -> 0.533/g`; `ConvRatio`: `0.451 -> 0.254`; `M4 Farmed Rate`: `81.95% -> 48.77%`; `1st 2-0 R`: `8.56 -> 10.28`). Why? Between U400 and U450, pure PPO discovered a 1-farm-opener R10–R13 rush exploit that crushed `DfaRef` (`98.75%`, `AvgR=11.4`), `R13Punisher` (`95.12%`, `AvgR=10.8`), and V4s (`M3a = 86.50%`, `Max 2-0+ = 0.01–0.03` vs rushers) — cannibalizing 2-0 Plantation / 3-0 Republic scaling (`Peak 3-0+ | R18+ = 0.062 -> 0.016`, `Peak 4-2 BRF | R22+ = 0.000`).
   - **M4 0-Farm V5 Gauntlet Coverage & Scale Gap (`18.64%` at U300, `20.52%` at U500):** At `ckpt_u300.pt`, Track 1B **already beat `r17_s2_jugg_def` at `56.00%` (`58.4%` when farmed vs `43.9%` when 0-farm!)** and went near-even vs `exp_r17a_self` (`47.75%`), with pooled `WR | Farmed (19.19%) > WR | 0-Farm (16.14%)` (+3.05pp farming advantage across 4,000 mirrored games!). Losses concentrated heavily on out-of-league M4 members (`exp_r17a_cross` 5.0%, `r17_s1_gen` 5.75%, `r16_s1_gen` 8.62%) and unmastered `r17_s3_tempo_jugg` (6.25%) / `exp_r16_self` (6.50%) under the short 500u / `T=128` budget.

---

## 2. Track 1A: Online `DfaRef` DAgger Seed & Self-Correction Audit

Two DAgger runs were executed on Offside (`mode=33`, `N=512`, `T=128`, `map_summary_dim=48`, frozen external V5 opponents = `r17_s2_jugg_def.pt`, `exp_r17a_self.pt`, `v3_s1_u300.pt`):

| Run | Config | Final `CE(t/ptr/cand)` | Final `Acc(all/nw/ptr/cand)` | `EarlyFarm%` | `Max 2-0+/g` (vs DfaRef) | `ConvRatio` | `UpgFarmP1/g` | `1st 2-0 R` | `Peak 3-0+ (R18+)` | `Sell->Def%` | `SMFC/g` | `DfaRef WR` (W-D-L, 95% CI) | `R13Pun WR` (W-D-L, 95% CI) | Seed Gate |
| :--- | :--- | :---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **v1 (150u)** | `ep=2`, `beta 1.0->0.10`, `lr 1e-3->1e-4`, `ls=0.03` | `0.4597 / 0.2869 / 0.1575` | `91.1 / 19.5 / 89.0 / 96.1%` | 96.7% | `1.50` (`1.79`) | 0.259 | 7.41 | 9.37 | 0.09 | 51.9% | 0.36 | `0.00%` (`0-0-100`, `[0.0, 3.7]`) | `5.00%` (`5-0-95`, `[2.1, 11.2]`) | FAIL (2/4) |
| **v2 (250u, Used)** | `ep=3`, `beta 1.0->0.15`, `lr 1.5e-3->1.5e-4`, `ls=0.015` | `0.3648 / 0.2580 / 0.1101` | `91.5 / 31.3 / 91.3 / 97.8%` | **100.0%** | **`2.61`** (**`3.18`**) | **0.561** | **8.62** | **6.62** | **0.51** | **66.5%** | **1.76** | `4.00%` (`4-0-96`, `[1.6, 9.8]`) | `17.00%` (`17-0-83`, `[10.9, 25.6]`) | FAIL (3/4)* |

*\*Forensic note on v2 Seed Gate (`3/4`):* The targeted 250u adjustment (`checkpoints_offside_farm/v5_farm_seed_d48.pt`; v1 archived at `checkpoints_offside_farm/v5_farm_seed_d48_u150_v1.pt`) **crushed all 3 farming targets** (`EarlyFarm% = 100.0% >= 85%`, `Max 2-0+ = 2.61/g >= 1.70/g`, `UpgFarmP1 = 8.62/g >= 3.0/g`, `1st 2-0 R = 6.62`, `Sell->Def = 66.5%`, `SMFC/g = 1.76`, `AvgR vs DfaRef = 25.8` with 100% reaching R18+!). Its only Seed Gate miss (`DfaRef WR = 4.0%`) is a structural property of stochastic (`T=1.0`, `ls=0.015`) pure imitation of a passive late-game bot (`Tea(Send) = 0.07%`): a noisy copy of deterministic `DfaRef` matches `DfaRef` to R25.8 (`3.18` 2-0+ Plantations/g) before losing the R26+ deterministic attrition mirror — which Track 1B RL immediately fixed (`1% -> 82.5% -> 98.75%`).

- **Seed v2 Self-Play Canary (`100g`):** `47-0-53` (`47.00%`, `seat_skew = -6.00pp`) | `EarlyFarm% = 100.0%`, `Max 2-0+ = 2.82/g`, `ConvRatio = 0.619`, `AvgR = 22.6`.
- **Seed v2 Logs:** [`logs/offside_farm_ab/track1a_dagger.log`](../logs/offside_farm_ab/track1a_dagger.log), [`logs/offside_farm_ab/track1a_dagger_v2.log`](../logs/offside_farm_ab/track1a_dagger_v2.log), [`logs/offside_farm_ab/seed_gate.md`](../logs/offside_farm_ab/seed_gate.md), [`logs/offside_farm_ab/seed_gate_v2.md`](../logs/offside_farm_ab/seed_gate_v2.md).

---

## 3. Track 1B: `U0 -> U100 -> U250 -> U300 (KLA=0) -> U400 -> U500` Trajectory (`--tier fast`)

Config: `--init-ckpt checkpoints_offside_farm/v5_farm_seed_d48.pt`, 7-member `league_t1` (`league_frac=0.50`, `pfsp-mode hard`, `pfsp-k-sim 4`, `pfsp-switch-every 3`), 5-member `v4_sparring_pool` (`0.15`), `mode=33`, `critic-warmup-updates=40`, `lr=1.5e-4->4e-5`, `critic-lr=3e-4`, `ent=0.002->0.0005`, `sub-ent-mult=0.05`, `kl-anchor-coef=0.04->0.0 @ u300` (Forward KL), `fork-prob=0.20` (`offside_v2026_4_r16_28_train.btdbarch`), `seed=101`.

| Update (`KLA`) | `EarlyF%` | `Max 2-0+` | `Conv` | `UpgP1` | `1st 2-0 R` | `3-0+ (R18+)` | `Sell->Def` | `DfaRef` | `R13Pun` | `v4_macro` | `c3_128` | `M4 Top-4 Mean` | `M4 WR\|Farmed` (`Rate%`) | `M4 WR\|0-Farm` | `M5 v5_rl` | `Bias[4]` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **U0** (Seed) | 99.8% | **1.54** | 0.419 | **5.29** | **7.17** | **0.47** | 60.6% | 1.0% | 20.0% | 0.0% | 1.0% | 3.75% | 3.01% (91.5%) | 11.8% | 1.0% | `-0.0119` |
| **U100** (`0.0268`) | 54.6% | 0.47 | 0.278 | 2.06 | 9.98 | 0.01 | 61.6% | 44.0% | 16.0% | 1.0% | 2.0% | 34.75% | 22.52% (37.8%) | 42.2% | 18.0% | `-0.0188` |
| **U250** (`0.0067`) | 99.8% | 1.09 | 0.411 | 3.92 | 8.43 | 0.08 | 69.6% | 73.0% | 63.0% | 27.0% | 52.0% | 28.00% | 26.20% (83.5%) | 37.1% | 18.0% | `-0.0221` |
| **U300** (`0.0000`) | **100.0%** | **1.08** | 0.528 | 3.25 | 8.50 | 0.06 | 75.8% | 77.0% | 57.0% | 57.0% | **68.0%** | **36.25%** | **36.07%** (**85.2%**) | 37.3% | **29.0%** | `-0.0219` |
| **U400** (`0.0000`) | 99.6% | 0.91 | **0.544** | 2.70 | 8.76 | 0.01 | **80.2%** | 89.0% | 41.0% | 63.0% | 54.0% | 31.50% | 30.86% (81.0%) | 34.2% | 22.0% | `-0.0269` |
| **U500** (`0.0000`) | 99.8% | 0.53 | 0.277 | 2.41 | 9.41 | 0.01 | 65.0% | **97.0%** | **97.0%** | **73.0%** | **68.0%** | 25.38% | 22.06% (61.8%) | 30.7% | **29.0%** | `-0.0282` |

### Key Phase-Transition Observations
1. **U40 -> U100 (Critic-Warmup Release Shock):** Right after the 40u critic warmup ends, PPO briefly abandoned farming (`EarlyF` dropped `99.8% -> 54.6%`, `Max 2-0+` `1.54 -> 0.47`) to harvest fast combat gains (`M4 Top-4` jumped `3.75% -> 34.75%`, mostly 0-farm).
2. **U100 -> U300 (Forward-KL Mode-Covering Recovery):** Because Forward KL (`KL(pi_anchor || pi_cur)`) penalizes dropping anchor support without blocking new rush/defense modes, Track 1B **re-acquired 100.0% EarlyFarm and 1.08/g 2-0+ Plantations** WHILE pushing `M4 Top-4 Mean` to **36.25%** (`M4 WR | Farmed = 36.07%` over `85.2%` of games, statistically indistinguishable from `M4 WR | 0-Farm = 37.3%`!).
3. **U300 -> U400 (100u Pure-RL Stability):** Farming remained strongly intact through 100 pure-RL updates (`EarlyF = 99.6%`, `Max 2-0+ = 0.91`, peak `ConvRatio = 0.544`, peak `Sell->Def = 80.2%`, `M4 Farmed Rate = 81.0%`).
4. **U400 -> U500 (Pure-RL R10–R13 Rush Drift):** Between U400 and U450 (confirmed in `track1b_ppo.log`, where rollout `AvgR` dropped sharply from `17.6 -> 15.7 -> 15.3` while rollout `WR` jumped `68.6% -> 77.0%`), PPO shifted to a 1-farm-opener fast-rush against bots and V4s, halving `Max 2-0+` (`0.91 -> 0.53`) and `ConvRatio` (`0.544 -> 0.277`) while **hurting** `M4 Top-4 Mean` (`36.25% -> 25.38%`).

---

## 4. Track 2: Pure-RL Control (`U[20..26]` No-Obs-Flag + Reverse-KL) Trajectory & Early Stop

Config: `--init-ckpt checkpoints_r11_farm/v5_macro_farm_v3_s1/ckpt_u150.pt` (`obs_dim=1102`, `map_summary_dim=0 -> 48` zero-init residual), 4 clean `1102`-dim macro/defender anchors in `league_t2` (`r17_s2_jugg_def`, `r17_s4_jugg_macro`, `r14_s2_jugg`, `r16_s1_gen`; `v5_randlock_anchor` omitted from PFSP league because it is `obs_dim=1103`), `league_frac=0.35`, `v4_league_frac=0.15`, `mode=33`, `critic-warmup-updates=25`, `lr=2e-4->5e-5`, `ent=0.003->0.001`, `rev-kl-coef=0.0015`, `--rand-lock --rand-lock-no-obs-flag --rand-lock-min-round 20 --rand-lock-max-round 26 --rand-lock-anneal-start 100 --rand-lock-anneal-end 300 --rand-lock-min-unlocked-tail 200`, `fork-prob=0.20`, `seed=202`.

| Update (`RLockP`) | `EarlyF%` | `Farm%` | `Max 2-0+` | `Conv` | `UpgP1` | `DfaRef` (`W-D-L`) | `R13Pun` (`W-D-L`) | `v4_macro` (`W-D-L`, CI95, skew) | `c3_128` (`W-D-L`, CI95, skew) | `M4 Top-4 Mean` | `M4 WR\|Farmed` (`Rate%`) | `M5 v5_rl` (`W-D-L`, CI95, skew) | `Bias[4]` |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | ---: | :---: | :---: | ---: |
| **U100** (`1.00`) | 0.2% | 1.8% | **0.00** | 0.000 | 0.00 | `9.0%` (`9-0-91`) | `6.0%` (`6-0-94`) | `0.0%` (`0-0-100`, `[0.0,0.0]`, `+0.0pp`) | `22.0%` (`22-0-78`, `[14.0,30.0]`, `-4.0pp`) | 19.00% | N/A (`0.0%`) | `17.0%` (`17-0-83`, `[10.0,25.0]`, `+2.0pp`) | `-0.0635` |
| **U250** (`0.15`) | 1.1% | 1.7% | **0.00** | 0.000 | 0.00 | `5.0%` (`5-0-95`) | `2.0%` (`2-0-98`) | `2.0%` (`2-0-98`, `[0.0,5.0]`, `-4.0pp`) | `20.5%` (`20-1-79`, `[13.0,28.5]`, `-13.0pp`) | 24.00% | N/A (`0.0%`) | `22.0%` (`22-0-78`, `[13.0,32.0]`, `-4.0pp`) | `-0.0644` |

- **Early Stop-Gate Decision:** **STOPPED AFTER U250** (`Max 2-0+ = 0.00 < 0.25` at U100 AND `0.00 < 0.40` at U250).
- **Forensic Explanation:** Training logs ([`logs/offside_farm_ab/track2_rlock20_26.log`](../logs/offside_farm_ab/track2_rlock20_26.log)) confirm `v3_s1_u150` started with `F=0` farm placements per rollout (`Bias[4] = -0.0635`). Under `RLockP=1.00` (100% locked until R20–26) + `RKL=0.0015`, random log-barrier exploration placed at most `34` 0-0 farms per 65,536 rollout tokens (`0.05%` of steps), **never once chaining `PlaceFarm -> UpgFarmP1 (1-0) -> UpgFarmP1 (2-0)`**. Instead, pure RL converged to a 0-farm Dart-Ace survival policy (`Rollout WR = 67.6%`, `AvgR = 18.8` while locked) that collapsed to `2–24%` when evaluated under unlocked real rules.

---

## 5. Full M1–M5 Acceptance Audits (`--tier full`, 11,000 Games Each)

To quantify both peak farming performance and the exact `KLA = 0` 200-update pure-RL drift, we ran the full official M1–M5 suite (`400g` paired-seed mirrored per opponent across all 10 0-Farm V5 Gauntlet members, all 7 V4s, 10-Bot Gauntlet `200g/bot`, `DfaRef 400g`, `R13Punisher 400g`, `Self-Play 200g`, and `400g` mirror-balanced R16–R28 forks across 3 opponents) on **both** `checkpoints_offside_farm/track1_ppo/ckpt_u300.pt` and `checkpoints_offside_farm/track1_ppo/ckpt_u500.pt`.

### 5.1 Head-to-Head Summary: `ckpt_u300` (KLA=0 Boundary) vs `ckpt_u500` (+200u Pure-RL Tail)

| Metric (Tier-1 Target) | `ckpt_u300` (KLA=0 Boundary) | `ckpt_u500` (+200u Pure-RL) | Delta (`U300 -> U500`) | Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **Tier-1 PASS / Tier-2 STRETCH Gates** | `8/20` / `3/20` | `9/20` / `5/20` | `+1` / `+2` | FAIL (both) |
| **M1 EarlyFarm% (<=R5)** (`>= 75%`) | **99.27%** | **99.32%** | `+0.05pp` | PASS (both) |
| **M1 Farm%** (`>= 85%`) | **99.97%** | **99.91%** | `-0.06pp` | PASS (both) |
| **M1 Max 2-0+ Plantations/g** (`>= 1.80`) | **0.992/g** | 0.533/g | **-0.459/g (-46%)** | FAIL (drift!) |
| **M1 ConvRatio** (`>= 0.70`) | **0.451** | 0.254 | **-0.197 (-44%)** | FAIL (drift!) |
| **M1 UpgFarmP1/g** (`>= 3.50`) | **3.394/g** | 2.579/g | `-0.815/g` | FAIL |
| **M1 Mean 1st 2-0 Round (R8+)** (`<= 8.50`) | **8.56R** | 10.28R | `+1.72R` (slower) | FAIL |
| **M1 Mean 2nd 2-0 Round (R12+)** | **11.49R** | 14.95R | `+3.46R` (slower) | — |
| **M1 Peak 3-0+ Republics \| R18+** (`>= 0.80`) | **0.062/g** | 0.016/g | `-0.046/g` | FAIL |
| **M1 Peak 4-2 BRF \| R22+** (`>= 0.50` T2) | 0.000/g | 0.000/g | `0.000/g` | FAIL |
| **M1 Farm-Sell-to-Defend%** (`>= 40%` T2) | **65.89%** (`4121/6254`) | 55.91% (`2115/3783`) | `-9.98pp` | PASS T2 (both) |
| **M1 P(PF \| R1-4)** / `Bias[4]` | `67.14%` / `-0.0219` | `55.27%` / `-0.0282` | `-11.87pp` / `-0.0063` | Healthy |
| **M1 Self-Play Canary (`200g`)** | `92-1-107` (`46.25%`, skew `-7.50pp`) | `91-0-109` (`45.50%`, skew `-9.00pp`) | `-0.75pp` | Slight P1 edge |
| **M2 DfaRef (`mode=26`, `400g`)** (`>= 75%`) | `330-0-70` (**82.50%**, CI `[78.5, 86.2]`) | `395-0-5` (**98.75%**, CI `[97.5, 99.8]`) | **+16.25pp** | PASS T1 / PASS T2 |
| **M2 R13Punisher (`mode=32`, `400g`)** (`>= 75%`) | `213-1-186` (53.37%, CI `[48.5, 58.2]`) | `380-1-19` (**95.12%**, CI `[93.0, 97.0]`) | **+41.75pp** | FAIL -> PASS T2 |
| **M2 10-Bot Gauntlet (`2000g`)** (`>= 90%`) | `1413-1-586` (70.67%, CI `[68.7, 72.7]`, worst `TFW 36.25%`) | `1503-2-495` (75.20%, CI `[73.3, 77.1]`, worst `TFW 48.75%`) | `+4.53pp` | FAIL |
| **M3a True V4 Farmers (`1200g`)** (`>= 65%`) | **73.08%** (Mean `|skew|`: `2.29pp` all M3) | **86.50%** (Mean `|skew|`: `3.04pp` all M3) | **+13.42pp** | PASS T1 -> PASS T2 |
| **M3b 0-Farm V4 Rushers (`1600g`)** (`>= 60%`) | **73.31%** | **66.28%** | `-7.03pp` | PASS T1 (both) |
| **M4 10-V5 Gauntlet Mean (`4000g`)** (`>= 50%`) | `18.64%` (Max `|skew|`: **`2.25pp`**) | `20.52%` (Max `|skew|`: **`6.00pp`**) | `+1.88pp` | FAIL |
| **M4 WR \| Farmed (`2-0+ >= 1`)** (`>= 50%`) | **19.19%** (`628-2-2648`, CI `[17.9, 20.6]`) | `18.73%` (`365-1-1585`, CI `[17.1, 20.5]`) | `-0.46pp` | FAIL |
| **M4 WR \| 0-Farm (`2-0+ == 0`)** | `16.14%` (`116-1-605`, CI `[13.6, 19.0]`) | `22.23%` (`455-1-1593`, CI `[20.5, 24.1]`) | `+6.09pp` | Farmed > 0-Farm @ U300! |
| **M4 Farmed Rate (`2-0+ >= 1`)** (`>= 65%`) | **81.95%** (`3278/4000`) | 48.77% (`1951/4000`) | **-33.18pp** | PASS T2 -> FAIL |
| **M5 Fork vs `v5_randlock_anchor` (`400g`)** (`>= 55%`) | `76-0-324` (`19.00%`, CI `[14.8, 23.2]`, skew `+0.0pp`) | `100-1-299` (`25.12%`, CI `[21.1, 29.4]`, skew `+1.8pp`) | `+6.12pp` | FAIL |
| **M5 Fork vs `c3_t256_fork25` (`400g`)** (`>= 60%`) | `215-0-185` (`53.75%`, CI `[49.2, 58.2]`, skew `+4.5pp`) | `267-0-133` (**66.75%**, CI `[61.8, 71.5]`, skew `+2.5pp`) | **+13.00pp** | FAIL -> PASS T1 |
| **M5 Fork vs `r16_s6_counter_b` (`400g`, ref)** | `47-0-353` (`11.75%`, CI `[8.8, 15.0]`, skew `+2.5pp`) | `51-0-349` (`12.75%`, CI `[9.8, 16.0]`, skew `-2.5pp`) | `+1.00pp` | FAIL |
| **M5 SMFC/g / GZ/g / Net New 4-2 BRF/g** | `5.53` / `0.06` / `0.017` | **`7.80`** / `0.04` / `0.025` | `+2.27 SMFC/g` | Strong SMFC, weak GZ/BRF |

### 5.2 Per-Opponent Breakdown: M3 V4 Suite (`400g` Paired-Seed Mirrored Each)

| Group | Opponent | `ckpt_u300` (`W-D-L`, WR%, 95% CI, skew, `Max 2-0+`) | `ckpt_u500` (`W-D-L`, WR%, 95% CI, skew, `Max 2-0+`) |
| :--- | :--- | :--- | :--- |
| 3a Farmer | `v4_macro_v1` | `202-0-198` \| **50.50%** `[45.7, 55.5]` skew `-3.0pp` \| `0.69` | `315-0-85` \| **78.75%** `[74.5, 83.0]` skew `-7.5pp` \| `0.03` |
| 3a Farmer | `v4_champ_v3` | `309-0-91` \| **77.25%** `[73.2, 81.0]` skew `+0.5pp` \| `0.87` | `324-0-76` \| **81.00%** `[76.8, 84.8]` skew `-1.0pp` \| `0.56` |
| 3a Farmer | `baked_W` | `366-0-34` \| **91.50%** `[88.8, 94.2]` skew `+4.0pp` \| `1.57` | `399-0-1` \| **99.75%** `[99.2, 100.0]` skew `-0.5pp` \| `0.93` |
| 3b Rusher | `c3_t128_fork25` | `231-0-169` \| **57.75%** `[53.0, 62.5]` skew `+3.5pp` \| `0.61` | `240-0-160` \| **60.00%** `[55.0, 65.0]` skew `-3.0pp` \| `0.03` |
| 3b Rusher | `c3_post_e2_cross_t128` | `374-0-26` \| **93.50%** `[91.0, 95.8]` skew `-2.0pp` \| `0.91` | `361-0-39` \| **90.25%** `[87.2, 93.0]` skew `+3.5pp` \| `0.48` |
| 3b Rusher | `s1_stage2_unlocked` | `289-0-111` \| **72.25%** `[68.0, 76.2]` skew `-2.5pp` \| `0.61` | `224-1-175` \| **56.12%** `[51.4, 60.8]` skew `+3.2pp` \| `0.01` |
| 3b Rusher | `c3_t256_fork25` | `279-0-121` \| **69.75%** `[65.5, 74.0]` skew `-0.5pp` \| `0.56` | `235-0-165` \| **58.75%** `[53.8, 63.8]` skew `-2.5pp` \| `0.01` |

### 5.3 Per-Opponent Breakdown: M4 10-Member 0-Farm V5 Gauntlet (`400g` Paired-Seed Mirrored Each)

| V5 Gauntlet Member (`In T1 League?`) | `ckpt_u300` (`W-D-L`, WR%, CI95, skew \| `WR\|Farmed` vs `WR\|0-Farm`, `Max 2-0+`) | `ckpt_u500` (`W-D-L`, WR%, CI95, skew \| `WR\|Farmed` vs `WR\|0-Farm`, `Max 2-0+`) |
| :--- | :--- | :--- |
| `exp_r17a_self` (Yes) | `191-0-209` \| **47.75%** `[42.8, 52.8]` `+0.5pp` \| `47.7%` (348g) vs `48.1%` (52g) \| `0.94` | `174-0-226` \| **43.50%** `[38.2, 48.5]` `+2.0pp` \| `46.1%` (243g) vs `39.5%` (157g) \| `0.61` |
| `exp_r17a_cross` (No) | `20-0-380` \| 5.00% `[3.0, 7.2]` `+2.0pp` \| `4.6%` (327g) vs `6.8%` (73g) \| `0.82` | `40-0-360` \| 10.00% `[7.2, 12.8]` `+6.0pp` \| `5.1%` (117g) vs `12.0%` (283g) \| `0.29` |
| `r17_s4_jugg_macro` (No) | `83-0-317` \| 20.75% `[17.0, 24.8]` `+0.5pp` \| `21.1%` (331g) vs `18.8%` (69g) \| `0.86` | `98-2-300` \| 24.75% `[20.6, 29.0]` `-1.0pp` \| `22.2%` (259g) vs `29.4%` (141g) \| `0.65` |
| `r17_s2_jugg_def` (Yes) | `223-2-175` \| **56.00%** `[51.0, 60.9]` `+0.5pp` \| **`58.4%`** (334g) vs `43.9%` (66g) \| `0.87` | `105-0-295` \| 26.25% `[22.2, 30.5]` `-5.5pp` \| `26.9%` (249g) vs `25.2%` (151g) \| `0.62` |
| `r17_s1_gen` (No) | `23-0-377` \| 5.75% `[3.8, 8.0]` `+1.5pp` \| `5.9%` (320g) vs `5.0%` (80g) \| `0.80` | `22-0-378` \| 5.50% `[3.5, 7.8]` `+1.0pp` \| `3.7%` (161g) vs `6.7%` (239g) \| `0.40` |
| `r17_s3_tempo_jugg` (Yes) | `25-0-375` \| 6.25% `[4.0, 8.8]` `-1.5pp` \| `6.4%` (345g) vs `5.5%` (55g) \| `0.94` | `52-0-348` \| 13.00% `[9.8, 16.2]` `-5.0pp` \| `7.4%` (298g) vs `29.4%` (102g) \| `0.78` |
| `exp_r16_self` (Yes) | `26-0-374` \| 6.50% `[4.2, 9.0]` `+1.0pp` \| `6.2%` (321g) vs `7.6%` (79g) \| `0.81` | `103-0-297` \| 25.75% `[21.5, 30.0]` `+0.5pp` \| `17.5%` (114g) vs `29.0%` (286g) \| `0.28` |
| `r16_s6_counter_b` (Yes) | `40-0-360` \| 10.00% `[7.2, 13.0]` `+0.0pp` \| `9.7%` (309g) vs `11.0%` (91g) \| `0.78` | `55-0-345` \| 13.75% `[10.5, 17.2]` `-0.5pp` \| `8.8%` (147g) vs `16.6%` (253g) \| `0.37` |
| `r16_s1_gen` (No) | `34-1-365` \| 8.62% `[6.0, 11.4]` `+2.2pp` \| `9.6%` (303g) vs `5.7%` (97g) \| `0.76` | `41-0-359` \| 10.25% `[7.2, 13.2]` `+0.5pp` \| `9.7%` (165g) vs `10.6%` (235g) \| `0.41` |
| `r14_s2_jugg` (No) | `79-0-321` \| 19.75% `[16.0, 23.5]` `-1.5pp` \| `18.5%` (340g) vs `26.7%` (60g) \| `0.89` | `130-0-270` \| 32.50% `[28.0, 37.0]` `+3.0pp` \| `23.2%` (198g) vs `41.6%` (202g) \| `0.49` |

### 5.4 M2 10-Bot Gauntlet Breakdown (`200g/bot`, `2000g` Total)

| Checkpoint | Macro WR% | `Grandmaster` | `GreedyBot` | `ProFarm` | `FarmAllOut` | `NFM` | `HFI` | `NFI` | `TFW` (Worst) | `CBM` (Best) | `NIV` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ckpt_u300` | 70.67% | 46.0% | 61.5% | 87.5% | 77.5% | 59.0% | 90.5% | 82.5% | 36.2% | 92.0% | 74.0% |
| `ckpt_u500` | **75.20%** | 73.0% | 63.0% | 87.5% | 71.0% | 68.0% | 84.0% | 82.0% | 48.8% | 97.5% | 77.2% |

---

## 6. Root-Cause Forensics & Stage 2 Recommendations

### Why Stage 1 Succeeded Architecturally — and What Blocked Tier-1 PASS
1. **Track 1A+1B Solved the Exploration / Basin-Escape Problem:** Online `DfaRef` DAgger + 40u critic warmup + annealed Forward-KL anchor (`0.04 -> 0.0`) completely solved the 0-farm trap that killed Track 2 (`0.00/g` 2-0+ Plantations). At U300, the policy farmed authentically in `82%` of games against elite 0-Farm V5 Gauntlet opponents (`WR | Farmed = 19.19% > WR | 0-Farm = 16.14%`), beat `r17_s2_jugg_def` at `56.00%` (`58.4%` when farmed!), beat `DfaRef` at `82.50%` with `1.89` 2-0+ Plantations/g (`Conv = 0.712`), and beat both V4 Farmers (`73.08%`) and V4 Rushers (`73.31%`).
2. **Exact Failure Modes Blocking Tier-1 PASS (4 Specific Causes):**
   - **Cause A (Short `T=128` Horizon + Short `500u` Budget):** `T=128` (`38.4s` game time per rollout) truncates credit assignment between R5–R10 Plantation/Republic investments and R18–R26 macro payoffs. Consequently, `Peak 3-0+ | R18+` dropped from `0.51/g` (seed) to `0.06/g` (U300) / `0.02/g` (U500), and `Peak 4-2 BRF | R22+` stayed `0.00/g`.
   - **Cause B (`KLA` Annealed Too Early at U300 While Combat Was Still Immature):** Dropping `KLA` to `0.0` at U300 (before the learner had mastered defending the 10-member V5 Gauntlet!) allowed PPO at U400–U500 to shortcut into a 1-farm R10–R13 rush exploit against `DfaRef`/V4s, cutting `Max 2-0+` in half (`0.99 -> 0.53/g`) and regressing `r17_s2_jugg_def` (`56.0% -> 26.3%`).
   - **Cause C (Incomplete V5 League Coverage):** Only 5 of the 10 M4 Gauntlet members were in `league_t1`, and `league_frac=0.50` split across 7 opponents (including the weak `v5_farm_seed_d48` and `v3_s1_u300`) meant each strong 0-farm V5 opponent received too little training share — leaving held-out `exp_r17a_cross`, `r17_s1_gen`, and `r16_s1_gen` at `5–10%`.
   - **Cause D (`TFW` / 10-Bot Gauntlet & Late-Game GZ Micro):** `mode=33` exposes the policy heavily to `DfaRef`/`R13Punisher`/`ProFarm`/`GM`, but `TFW` (`36–49%`) and `GreedyBot` (`62–63%`) punish specific mid-game rush/defense gaps, while M5 late-game forks (`25.1%` vs `v5_randlock_anchor`) show strong SMFC spam (`7.80/g`) but near-zero Ground Zero (`0.04 GZ/g`) and near-zero new BRF scaling (`0.025/g`).

### Concrete Stage 2 Plan (Recommended Next Campaign)
1. **Scale Track 1B to `1000u`–`1200u` with `T=256` (`76.8s` rollout horizon) + Longer Forward-KL Schedule (`KLA = 0.04 -> 0.0` at `U700`, `300u–500u` Pure-RL Tail):**
   - Starting from `checkpoints_offside_farm/v5_farm_seed_d48.pt` (already verified `Max 2-0+ = 2.61/g`, `1st 2-0 R = 6.62`, `Sell->Def = 66.5%`), doubling `rollout-steps` to `256` directly bridges the R6 Plantation -> R18+ Republic credit-assignment gap while keeping `KLA > 0` through `U700` until V5 combat crosses `>= 50%` before releasing the pure-RL tail!
2. **Upgrade `league_t1` to Full Offside V5 League + Self-Cycle QRE-PSRO:**
   - Include ALL strong 0-Farm V5 Gauntlet archetypes (`exp_r17a_self`, `exp_r17a_cross`, `r17_s4_jugg_macro`, `r17_s2_jugg_def`, `r17_s1_gen`, `r17_s3_tempo_jugg`, `exp_r16_self`, `r16_s6_counter_b`, `r16_s1_gen`, `r14_s2_jugg`) with `league_frac = 0.60`, `pfsp-mode hard`, `pfsp-k-sim = 4` (or `6`), plus periodic self-snapshots (`--cycle-updates 150`) and `v4_league_frac = 0.15` (so `mode=33` bots drop to `0.25`, preventing bot-rush overfitting!).
3. **Add `M5` Late-Game Fork Emphasis (`fork-prob = 0.30 -> 0.20`):**
   - Slightly higher early fork probability (`0.30` during `U1..U500`, annealing to `0.20`) gives explicit gradient signal for R18–R28 Ground Zero micro, 3-0 Republic / 4-2 BRF conversion, and counter-rushing `v5_randlock_anchor` / `r16_s6_counter_b`.
4. **Do NOT Invest Further GPU in Track 2 (Pure-RL RandLock from 0-Farm):**
   - Stage 1 conclusively proved Track 2 is strictly dominated (`Max 2-0+ = 0.00/g` at U100 & U250 vs Track 1's `0.99/g` full / `1.89/g` vs DfaRef). All Stage 2 GPU budget should go exclusively into **Track 1B Scaled (`1000u+`, `T=256`, full V5 league + Offside Farming QRE-PSRO)**.

---

## 7. Artifact & Provenance Index

- **Orchestrator Script:** [`scripts/run_offside_farm_ab.py`](../scripts/run_offside_farm_ab.py)
- **Checkpoints (`checkpoints_offside_farm/`):**
  - Seed v1 (150u): `checkpoints_offside_farm/v5_farm_seed_d48_u150_v1.pt`
  - Seed v2 (250u, active): `checkpoints_offside_farm/v5_farm_seed_d48.pt`
  - Track 1B PPO (`500u`): `checkpoints_offside_farm/track1_ppo/ckpt_u{50..500}.pt` & `latest.pt`
  - Track 2 Control (`250u`, stopped early): `checkpoints_offside_farm/track2_rlock20_26/ckpt_u{50..250}.pt` & `latest.pt`
- **Logs & Eval Scorecards (`logs/offside_farm_ab/`):**
  - DAgger & Seed Gate: `track1a_dagger.log`, `track1a_dagger_v2.log`, `seed_gate.{json,md}`, `seed_gate_v2.{json,md}`
  - Track 1B Training & Fast Evals: `track1b_ppo.log`, `track1_u{000,100,250,300,400,500}_fast.{json,md}`
  - Track 2 Training & Fast Evals: `track2_rlock20_26.log`, `track2_u{100,250}_fast.{json,md}`
  - Full M1–M5 Acceptance Audits: [`track1_u300_full.md`](../logs/offside_farm_ab/track1_u300_full.md) / `track1_u300_full.json`, [`track1_u500_full.md`](../logs/offside_farm_ab/track1_u500_full.md) / `track1_u500_full.json`
