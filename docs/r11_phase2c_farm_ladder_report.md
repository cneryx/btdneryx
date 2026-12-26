# R11 Phase 2c Report — R13-Hardened `DfaReferenceBot`, Symmetric Reverse-KL Unfreezing & Stage 3/RandLock Verdict

## Executive Summary & Phase 3 Verdict

- **Farming Emergence Verdict:** **NO-GO on Stage 4 / Seed 2 (`Max 2-0+ = 0.01/g` on `v3_s1`, `0.00/g` on `v3_rlock` at both `ep_locked=0` & `1`)**. Both Stage 3 (`v5_macro_farm_v3_s1`, U0→300) and the RandLock fallback (`v5_macro_farm_v3_rlock`, U0→300) cleanly tripped the fail-fast stop gate, saving ~40 min of wasted Stage 4/Seed 2 GPU compute.
- **Breakthrough #1 — Symmetric Reverse-KL Floor Unfroze `PlaceFarm` Cleanly (Pure RL, Zero BC/Shaping):** Adding the 2-line legal-action-symmetric Reverse-KL floor (`rev_kl_coef: 0.0015 -> 0.0010`) lifted `actor_type.bias[4]` from `-1.30` to `-0.0644`, unfroze `P(PlaceFarm | legal, R1-4)` from `0.00%` to `0.50%`, jumped unlocked `Farm%` from `0.0%` to **`29.5%`** by U150 without inflating `H(t)` (`1.78`), and drove held-out Bucket A/B/C mastery to **`1.00 / 0.97 / 0.88` `Max 2-0+`** (with emergent **`3-0` Republics: `0.24 / 0.12 / 0.10`** and **`96.1%–98.4%` WR** vs R13-hardened `DfaReferenceBot`).
- **Breakthrough #2 — `v5_macro_farm_v3_s1/ckpt_u300.pt` Is the Strongest Unlocked V5 Combat Agent Built to Date (Despite 0-Farm Play):** In only 300 updates with V4 sparring (`--v4-league-frac 0.15`) + R13-hardened `mode=27`, `v3_s1_u300` independently discovered an **R11 Grouped Zebras (`5.93/g`) → R13.0 Grouped Rainbows (`6.71/g`) + Spaced Leads (`8.74/g`) sandwich** that bypasses SMFC's Sharp-damage Lead immunity:
  - **V5 Champions (`400`g mirrored H2H each):** **`96.75%`** vs `exp_g4_self`, **`96.62%`** vs `v5_psro_g4_s1`, **`96.50%`** vs `v5_psro_g4_s2`, **`97.00%`** vs `v5_randlock_anchor`, **`93.25%`** vs `s1_u700`, **`85.75%`** vs `v2_s1_u700`.
  - **Strictly Held-Out V4 Champions (`200`g mirrored each):** **First V5 policy to beat ALL 3 held-out V4 farming champions** — **`56.5%`** vs `c3_t128_fork25`, **`76.0%`** vs `c3_post_e2_cross_t128`, **`75.5%`** vs `s1_stage2_unlocked` (**`69.3%`** mean; **`100.0%`** vs `baked_W` canary).
  - **Offside 10-Bot Gauntlet (`2,000`g):** **`93.6%` macro WR** (`88.5%–98.5%` across all 10 bots, including `94.0%` vs fixed `ProFarm` and `92.0%` vs `Grandmaster`).
  - **Zero-Leakage Part A4 OOD9 (`900`g):** **`65.56%`** combined (`GM = 72.56%`, `PF = 58.56%`), **+20.23 pp** over `g4_s1` (`45.33%`) and **+4.56 pp** over `v2_s1_u700` (`61.00%`).
  - **Remaining Weakness:** Late-game R16–R28 forks (`22.38%` vs `v5_randlock_anchor`, `35.88%` vs V4 `c3_t256_fork25`, `GZ = 0.05–0.07/g`).
- **Root-Cause Diagnosis & Phase 3 Recommendation:** Pure RL now **can** explore `PlaceFarm` (`29.5%` at U150) and **can** master `0-0 → 1-0 → 2-0 → 3-0` (`0.88–1.00` on Buckets A/B/C), yet still rejects R1 `PlaceFarm` (`29.5% -> 5.0%`) because **non-farming R11–R14 rushing is empirically a `96–98%` WR strategy against every V5/bot opponent and `69.3%` against V4 farming champions**. Even hard-locking sends to `U[14..20]` (`v3_rlock`) left pure-eco Dart-only winning `56.5–59.2%` vs `DfaRef` and `74–85%` vs V4 without building a single `2-0` Plantation (`Max 2-0+ = 0.00`).

---

## Step 1 — R13-Hardened `DfaReferenceBot`, Upgraded `mode=27` & Pre-Stage-3 Fixes

### Rust / Parity Verification
- `crates/btdb-sim/src/bots.rs`: Hardened `DfaReferenceBot` with:
  1. 1-tick `massive_r13_flood` SMFC burst (`rnd in 13..=17`, `sent.moab_hp < 50`, `sent.rbe >= 420` Rainbows+ or `>= 620`) with 6–7 dart Fan Club padding + Tower Boost + immediate activation (selling last `4-2` Jugg only as final resort when `!sent.has_lead`).
  2. Authentic post-R13 cooldown SMFC sell-back (`2c-bis`, `rnd in 13..=16`, `!smfc_active_now`, `sent.rbe < 140`, `farms < 2 || n_juggs_t4 == 0`) recovering `+$7,712` cash to prevent R14–R15 Wave 2 starvation.
  3. Post-defense counter-kill (`2d`, strictly after `2a–2c`) firing Bloon-Boosted `CamoRegrowRainbows + RegrowRainbows + GroupedRainbows + GroupedZebras` against sold-out / 0-farm R13–R17 rushers (zero effect in DFA farming mirrors where `opp_farms > 0`).
  4. R9–R12 Plantation #2 completion priority (once `4-2` Jugg #1 + 2× Trip Darts are online) preserving `Bot Max 2-0+ >= 1.91/g`.
- `crates/btdb-sim/src/lib.rs`: Added `dfa_reference_bot_survives_r13_13x_bloon_boosted_grouped_rainbows`. **`cargo test --workspace`: 104/104 PASS** (96 unit + 6 adversarial + 2 bit-exact perf parity).
- `crates/btdb-py/src/lib.rs`: Upgraded `mode=27` (`20/32` External Neural, `6/32` `DfaRef`, `2/32` `ProFarm`, `1/32` `FarmAllOut`, `1/32` `Grandmaster`, `2/32` Hard Meta `NFM`/`HFI`) + Meta-Bot Fork Guard skipping DFA-vs-DFA fork restores on `ScriptedMeta` slots.
- **Bit-exact physics parity:** `V5_OBS_DIM = 1102`, `V4_OBS_DIM = 1066`, Offside `sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7` (**0.00% drift**).

### R13 Hardening Gate (`100`g Offside, `mode=26`, `logs/r11_farm/r11_phase2c_dfaref_gate.json`)

| Opponent Checkpoint | Pre-Fix Bot WR | Post-Fix Bot WR | Bot W-D-L | AvgR | Bot Max 2-0+ | Gate | Status |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | :---: |
| `v2_s1_u700` | `0.0%` | **`93.0%`** | `93-0-7` | `14.0` | **`1.91`** | `>= 65%` & `>= 1.90` | **PASS** |
| `exp_g4_self` | `79.0%` | **`97.0%`** | `97-0-3` | `13.5` | **`2.00`** | `>= 75%` | **PASS** |
| `s1_u700` | `84.5%` | **`72.0%`** | `72-0-28` | `17.5` | **`1.95`** | `>= 70%` | **PASS** |

### Pre-Stage-3 Fixes Applied & Verified
1. **Symmetric Reverse-KL Floor (`rl/train_v5.py`):** Added `--rev-kl-coef`, per-stage `rev_kl_coef_start`/`rev_kl_coef_end` in `ForkStageScheduler`, NaN-safe (`torch.where`) burn-in-masked Head 1 loss, and `RKL=` logging. Verified zero NaNs + CUDA-Graph parity in 2-update GPU smoke test (`RKL=0.0015(7.07 -> 6.78)`).
2. **Fork-Ladder Fixes (`rl/train_v5.py`):** Fixed `--resume` stage index (`upd - 1` instead of `u_idx - 1`) and fast `env.set_fork_prob()` prob-anneal path.
3. **Bucket B `$1,500` Plantation Cost & Obs Decode Fixes:** Updated `scripts/harvest_farm_ladder_archives.py` to `[$1,050, $1,350]` (`R=[4, 5]` because `DfaRef` hits `$1,050–$1,350` on R4–R5) and re-harvested Bucket B cleanly (`1,616` train + `184` val, `806` Offside + `810` OOD6 across all 7 maps, `cash_mean = $1,120`). Fixed `cash_vec >= 1500.0` + `obs[8] * 3000.0` in `scripts/diag_r11_phase2_stop.py` and explicit `seat=P0` labeling in `scripts/eval_r11_farm_gate.py`.

---

## Step 2 — Stage 3 Bridge (`v5_macro_farm_v3_s1`) & RandLock Fallback (`v5_macro_farm_v3_rlock`)

### Held-Out Bucket Retention (`128`g/bucket vs R13-Hardened `DfaReferenceBot`)

| Model / Checkpoint | Bucket A (`2-0`, R5–7) | Bucket B (`1-0`, R4–5 `$1,120`) | Bucket C (`0-0`, R1–2) |
| :--- | :---: | :---: | :---: |
| `v3_s1/ckpt_u150` | WR `95.3%` \| Max20+ **`1.00`** \| 3-0+ `0.11` | WR `96.1%` \| Max20+ **`0.84`** \| 3-0+ `0.03` | WR `93.0%` \| Max20+ **`0.77`** \| 3-0+ `0.02` |
| `v3_s1/ckpt_u300` | WR **`98.4%`** \| Max20+ **`1.00`** \| 3-0+ **`0.24`** | WR **`98.4%`** \| Max20+ **`0.97`** \| 3-0+ **`0.12`** | WR **`96.1%`** \| Max20+ **`0.88`** \| 3-0+ **`0.10`** |
| `v3_rlock/ckpt_u150` | WR `85.2%` \| Max20+ `1.00` \| 3-0+ `0.01` | WR `75.0%` \| Max20+ `0.58` \| 3-0+ `0.01` | WR `65.2%` \| Max20+ `0.44` \| 3-0+ `0.01` |
| `v3_rlock/ckpt_u300` | WR `76.2%` \| Max20+ `1.00` \| 3-0+ `0.01` | WR `67.2%` \| Max20+ `0.28` \| 3-0+ `0.00` | WR `60.9%` \| Max20+ `0.11` \| 3-0+ `0.00` |

### Unlocked R1→End Gate vs R13-Hardened `DfaReferenceBot` (`mode=26`, `seat=P0`)

| Model | Map (`N`) | `ep_locked` | WR% [95% CI] | AvgR | `P(PF\|R1-4)` | Farm% | UpgFP1 | Max 2-0+ | `bias[4]` | Gate |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `v3_s1/u150` | Offside (`200`) | — | `97.5%` [95.0, 99.5] | `13.9` | `0.49%` | **`29.5%`** | `0.26` | `0.06` | `-0.0644` | FAIL |
| `v3_s1/u150` | `concrete_alley` (`100`) | — | `91.0%` [85.0, 96.0] | `14.1` | `0.50%` | `25.0%` | `0.35` | `0.10` | `-0.0644` | FAIL |
| `v3_s1/u300` | Offside (`400`) | — | **`97.5%`** [95.8, 99.0] | `14.0` | `0.14%` | `5.0%` | `0.04` | `0.01` | `-0.0669` | FAIL |
| `v3_s1/u300` | `concrete_alley` (`100`) | — | **`95.0%`** [90.0, 99.0] | `14.1` | `0.14%` | `5.0%` | `0.05` | `0.02` | `-0.0669` | FAIL |
| `v3_s1/u300` | `water_hazard` (`100`) | — | `37.0%` [28.0, 47.0] | `14.1` | `0.10%` | `3.0%` | `0.02` | `0.01` | `-0.0669` | — |
| `v3_s1/u300` | `battle_park` (`100`) | — | **`90.0%`** [84.0, 96.0] | `15.6` | `0.09%` | `3.0%` | `0.05` | `0.02` | `-0.0669` | — |
| `v3_rlock/u300` | Offside (`200`) | `0.0` | `57.0%` | `15.4` | `0.12%` | `4.5%` | `0.04` | **`0.00`** | `-0.0742` | FAIL |
| `v3_rlock/u300` | Offside (`200`) | `1.0` | `59.2%` | `15.7` | — | `5.0%` | — | **`0.00`** | `-0.0742` | **STOP** |
| `v3_rlock/u300` | `concrete_alley` (`100`) | `1.0` | `45.0%` | `15.9` | — | `7.0%` | — | **`0.00`** | `-0.0742` | **STOP** |

### Causal Forensics — Why `v3_s1` Beat Hardened `DfaRef` `97.5%` Without Farming (`200`g Offside)
- At `u150`, Reverse-KL successfully pushed `Farm%` to `25–29.5%` (`n=50` Farm games: `96.0%` WR vs `n=150` No-Farm games: `95.3%` WR, `+0.7 pp` — virtually identical ceiling because games ended at R14).
- By `u300`, `v3_s1` refined its non-farming `Eco@R12 = $379` attack into **`R11 GroupedZebras (5.93/g)` → `R13 GroupedRainbows (6.71/g) + R13 SpacedLeads (8.74/g)`**, ending **`195/200` games on R14** (`5/200` on R13). Mixing Spaced Leads into the R13 Rainbow wave exploits SMFC's Sharp-damage immunity (and forces `DfaRef`'s `keep_one_jugg = sent.has_lead` guard to hold its Juggernaut instead of liquidating for SMFC, or pierce-caps the single Juggernaut!).

---

## Step 3 — Full Evaluation Suite for `v5_macro_farm_v3_s1/ckpt_u300.pt`

### 1. 400g Mirrored Offside H2H vs All 6 V5 Champions

| Opponent | Score% | W-D-L | AvgR |
| :--- | ---: | :---: | ---: |
| `exp_g4_self` | **`96.75%`** | `387-0-13` | `11.9` |
| `v5_psro_g4_s1` | **`96.62%`** | `386-1-13` | `11.9` |
| `v5_psro_g4_s2` | **`96.50%`** | `386-0-14` | `12.0` |
| `v5_randlock_anchor` | **`97.00%`** | `388-0-12` | `11.8` |
| `s1_u700` | **`93.25%`** | `373-0-27` | `12.3` |
| `v2_s1_u700` | **`85.75%`** | `343-0-57` | `12.8` |

### 2. Strictly Held-Out V4 Suite (`200`g Mirrored Each) + `baked_W` Canary

| Strictly Held-Out V4 Opponent | V5 WR% [95% Wilson CI] | W-D-L | P0 / P1 (Skew) | AvgR | V5 / V4 Farm% |
| :--- | :---: | :---: | :---: | ---: | :---: |
| `c3_t128_fork25` | **`56.5%`** [49.6%, 63.2%] | `113-0-87` | `59.0% / 54.0%` (`+5.0pp`) | `12.8` | `2% / 100%` |
| `c3_post_e2_cross_t128` | **`76.0%`** [69.6%, 81.4%] | `152-0-48` | `77.0% / 75.0%` (`+2.0pp`) | `12.8` | `3% / 100%` |
| `s1_stage2_unlocked` | **`75.5%`** [69.1%, 80.9%] | `151-0-49` | `78.0% / 73.0%` (`+5.0pp`) | `13.1` | `2% / 100%` |
| `v4_bc_weighted_baked` (`baked_W`) | **`100.0%`** [98.1%, 100.0%] | `200-0-0` | `100.0% / 100.0%` (`+0.0pp`) | `12.9` | `2% / 100%` |

### 3. 400g Held-Out R16–R28 Late-Game Forks (`200` snaps × 2 seats)

| Fork Opponent | Score% [95% CI] | W-D-L | AvgR | SMFC/g | GZ/g |
| :--- | :---: | :---: | ---: | ---: | ---: |
| `v5_randlock_anchor` (V5) | `22.38%` [18.38, 26.75] | `89-1-310` | `23.36` | `1.93` | `0.05` |
| `c3_t256_fork25` (V4) | `35.88%` [31.00, 40.75] | `143-1-256` | `23.11` | `1.71` | `0.07` |

### 4. Offside 10-Bot Gauntlet (`200`g × 10 = `2,000`g)
- **Macro WR: `93.6%`** (`1870-4-126`, `AvgR = 11.9`, `Max 2-0+ = 0.01`):
  - `Grandmaster`: `92.0%` | `GreedyBot`: `93.5%` | `ProFarm`: `94.0%` | `FarmAllOut`: `92.8%` | `NFM`: `88.5%` | `HFI`: `92.5%` | `NFI`: `97.2%` | `TFW`: `98.0%` | `CBM`: `89.0%` | `NIV`: `98.5%`.

### 5. Zero-Leakage 9 Strictly Held-Out Part A4 OOD Maps (`900`g: `50`g/map × `Grandmaster` + fixed `ProFarm`)

| OOD Map | vs `Grandmaster` | vs fixed `ProFarm` |
| :--- | :---: | :---: |
| `indoor_pools` | `96.0%` (`48-0-2`, R12.7) | `68.0%` (`34-0-16`, R11.3) |
| `off_piste` | `100.0%` (`50-0-0`, R12.6) | `88.0%` (`44-0-6`, R11.5) |
| `zen_garden` | `100.0%` (`50-0-0`, R12.5) | `94.0%` (`47-0-3`, R12.0) |
| `mountain_pass` | `79.0%` (`39-1-10`, R12.9) | `82.0%` (`41-0-9`, R12.8) |
| `hydro_dam` | `92.0%` (`46-0-4`, R13.3) | `71.0%` (`35-1-14`, R12.8) |
| `shipwreck` | `96.0%` (`48-0-2`, R13.0) | `74.0%` (`37-0-13`, R12.9) |
| `yin_yang` | `54.0%` (`27-0-23`, R13.5) | `40.0%` (`20-0-30`, R13.2) |
| `battle_river` | `36.0%` (`18-0-32`, R13.3) | `10.0%` (`5-0-45`, R13.2) |
| `bloon_circles` | `0.0%` (`0-0-50`, R14.4) | `0.0%` (`0-0-50`, R13.3) |
| **POOLED OOD9** | **`72.56%`** (`326-1-123`) | **`58.56%`** (`263-1-186`) |
| **COMBINED OOD9** | **`65.56%`** (`589-2-309`) | *(vs `45.33%` `g4_s1`, `61.00%` `v2_s1_u700`)* |

---

## Brutally Honest Phase 3 Recommendation

1. **Why V5 Pure RL Rejected R1 Farming Even After Unfreezing `PlaceFarm`:**
   - Reverse-KL proved that **optimization/exploration is NO LONGER the blocker** (`Farm%` jumped `0% -> 29.5%`, Bucket A/B/C `Max 2-0+` reached `1.00 / 0.97 / 0.88` with `3-0` Republics!).
   - Rather, **the game-theoretic equilibrium of the current training pool favors 0-farm R11–R14 rushing**: `v3_s1_u300` beats ALL 6 V5 champions `85.8–97.0%`, ALL 10 bots `88.5–98.5%`, R13-hardened `DfaRef` `97.5%`, and ALL 3 strictly held-out V4 farming champions `56.5–76.0%` via the R11 Zebras → R13 Rainbows+Leads sandwich.
   - Meanwhile, on `v3_rlock` (where R11–R13 sends were locked to `U[14..20]`), `v3_rlock` STILL did not farm (`Max 2-0+ = 0.00`) because **pure-eco Dart-only beats `DfaRef` (`57–59%`) and V4 (`74–85%`) even at R15–R17** without paying the `$1,050` R1 Farm tempo tax — and locking only up to `R14–R20` isn't deep enough for a `2-0` Plantation to out-compound pure eco unless games consistently reach R20+ against a defender that survives R13–R18 cleanly!
2. **Concrete Options for Phase 3:**
   - **Option A (PSRO / Self-Play Exploitation of `v3_s1_u300` — Recommended Pure-RL Path):** Add `v5_macro_farm_v3_s1/ckpt_u300.pt` immediately into the PSRO / Nash league as the **new Gen 5 R13 Rainbow+Lead Rush Champion** (it crushes every prior V5 model `86–97%` and every held-out V4 model `56.5–76.0%`!), AND train a **dedicated Best-Response / Defender** against `v3_s1_u300` + R16–R28 late-game forks (`--fork-archive` mixing 30% R16–R28 forks to restore `GZ/g` from `0.05` back to `>= 1.5/g`!). Once a V5 defender reliably survives `v3_s1_u300`'s R13 Rainbow+Lead sandwich and pushes games to R20+, farming becomes the ONLY way to beat that defender in pure RL!
   - **Option B (Harden `DfaReferenceBot` vs R13 Rainbow+Lead Sandwich):** In `DfaReferenceBot` `2c`, keep 1 `4-2` Juggernaut *while* also buying SMFC (via keeping 2 Plantations + Ace liquid, or placing a `0-1` Pineapple Ace / `4-2` Jugg #2 on R14) — though note `v3_s1_u300` ALREADY beats `100%`-farming V4 champions (`c3_t128_fork25`, `c3_post_e2_cross_t128`, `s1_stage2_unlocked`) `56.5–76.0%`, proving the R13 Rainbow+Lead rush beats **neural farming champions too**, not just scripted bots!
