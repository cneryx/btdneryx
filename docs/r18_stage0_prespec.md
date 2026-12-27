# R18 Stage-0 Engineering Pre-Spec & Multi-Map Fork Readiness Audit

**Date:** 2026-12-27  
**Baseline Commit Audited:** `417f28e` (`SIM_PHYSICS_VERSION = "btdb-sim-v2026.5-parity"`, Offside `sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`)  
**Scope:** Implementation-ready engineering pre-spec for R18 Reviewers & Stage-0 Engineers covering:
1. Exact R18 Rust `bots.rs` patch spec (`DfaReferenceBot` + `R13AllOutPunisherBot` + unit tests, **zero `sim_hash` drift**).
2. Multi-map `--fork-archive` readiness audit (`VecOffsideEnv` + `rl/train_v5.py`) & clean R18 long-map R19–R22 fork architecture.
3. Progression dashboard refresh checklist (`scripts/viz_progression_dashboard.py`) for one-pass **R8 → R17 (Gen 8)** regeneration.

---

## 1. Exact R18 Rust `bots.rs` Patch Spec (Zero `sim_hash` Drift)

> **Zero `sim_hash` Drift Guarantee:** `GameConfig::sim_hash` (`crates/btdb-sim/src/config.rs:1206-1245`) hashes only `SIM_PHYSICS_VERSION`, `TICK_HZ`, `DT`, bloons/towers/sends/rounds configs, and `BattleMap` geometry/terrain. Changes confined strictly to `crates/btdb-sim/src/bots.rs` keep `sim_hash` **100% bit-identical** (`1978f5d7...`) and preserve full checkpoint & archive compatibility. All `DfaReferenceBot` changes below are gated on `rnd >= self.close_round` (`rnd >= 20`), keeping **R1–R19 100% bit-identical** on every map.

### 1.1 4-Point `DfaReferenceBot` (`mode=26`) BRF / BFB / R26-GZ / Eco Fix

**Why R17 (`417f28e`) Missed Its Targets (`docs/r17_stage0a_bots_verification.md`):**
R17 succeeded in R25 farm preservation (`90.6%–100.0%` entered R26 with farms intact) and proved the ZOMG concept in `G13`, but failed `4-2` BRF rate (`0.029/g` vs `>=0.80/g`), `Sent ZOMG%` (`5%–10%` vs `>=50%`), `Sent BFB%` (`0.0%`), and regressed R26+ Never-GZ AI deaths (`0% -> 16%–19%`) and `$4k+` idle streaks (`0s -> 16.8s–22.5s`). Every failure maps to four localized sites in `crates/btdb-sim/src/bots.rs`:

#### Fix 1 — Unstarve R20–R25 `calm_farm_rebuild` from Priority 3 Darts/ODS & `smfc_exact_buf`
- **Problem:** After R18–R19 SMFC liquidation leaves `0` farms (`f20=0`), `smfc_reserve_buf` (`bots.rs:7402`), 5th–7th non-Jugg Darts (`bots.rs:7728`), non-emergency `1-3` ODS (`bots.rs:7865`, `7914`), and `7× 2-0` support dart upgrades (`bots.rs:7926`) drain `250`-eco cash every round before Priority 4c (`bots.rs:8123`) can place `2× 2-0` Plantations.
- **Exact Edits (`crates/btdb-sim/src/bots.rs`):**
  1. **Lines `7399-7407` (right above `smfc_reserve_buf`):** Define a strictly R20–R25 calm farm-rebuild flag (leaves R1–R19 and existing `smfc_exact_buf` R13–R19 unit test at `bots.rs:9798-9835` 100% untouched):
     ```rust
     let r20_calm_farm_rebuild_prio = rnd >= self.close_round
         && rnd <= 25
         && n_plant_plus < 2
         && n_smfcs >= 1
         && total_towers < 20
         && !extreme_rush
         && !heavy_rush
         && total_moab_hp < 400.0
         && sent.rbe < 140.0;
     let smfc_reserve_buf = if keep_smfc_resell_buf
         && n_trips >= 1
         && !(r20_calm_farm_rebuild_prio && sent.rbe < 90.0 && total_moab_hp < 50.0)
     {
         smfc_exact_buf
     } else {
         0.0
     };
     ```
  2. **Line `7728` (populate up to 7 non-Jugg Darts):** Add `&& !(r20_calm_farm_rebuild_prio && n_non_jugg_darts >= 4)`:
     ```rust
     if n_smfcs >= 1
         && n_non_jugg_darts < 7
         && total_towers < 21
         && !(r20_calm_farm_rebuild_prio && n_non_jugg_darts >= 4)
     ```
  3. **Line `7867` (`need_ods`):** Defer non-emergency R20–R25 `1-3` ODS until `2× 2-0` Plantations are online (preserves R11–R19 ODS & `severe_r13_ods_rush`):
     ```rust
     || (n_smfcs >= 1 && rnd >= 18 && !r20_calm_farm_rebuild_prio)
     ```
  4. **Lines `7914` and `7926` (ODS `1-3` crosspath & R20+ support dart `2-0` upgrades):**
     - Line `7914`: `if a.p1 < 1 && (rnd <= 16 || (n_smfcs >= 1 && !r20_calm_farm_rebuild_prio))`
     - Line `7926`: `if (rnd >= 20 && !r20_calm_farm_rebuild_prio) || n_brf >= 1 || sent.has_camo || ai.has_camo` (live camo bloons still upgrade immediately).
  5. **Lines `5894-5904` (`r20_25_smfc_manageable_wave`):** Extend R25–R26 farm-preserving SMFC deferral to R27 *only* when `2× 3-0` Republics or `1× 4-0+` BRF are on board so R27 doesn't liquidate `2×` Republics `$2k` short of BRF #1:
     ```rust
     let r20_25_smfc_manageable_wave = rnd >= self.close_round
         && (rnd <= 26 || (rnd == 27 && (n_brf >= 1 || n_rep >= 2)))
         && (n_brf >= 1 || n_rep >= 1)
         ...
     ```

#### Fix 2 — Break the `first_farm_30` Single-Republic Lock (`bots.rs:8021-8039`)
- **Problem:** At `bots.rs:8029-8038`, as soon as Farm #1 reaches `3-0`, `if rnd >= self.close_round && n_brf == 0 && need_first_brf ... { return; }` short-circuits Priority 4c/4d before Farm #2 can be placed or upgraded `2-0 -> 3-0`. Peak `>=2` Republics collapsed from `20%–28%` to **`0.0%`**, doubling BRF #1 save time from `~3` rounds to `~6` rounds.
- **Exact Edit (`crates/btdb-sim/src/bots.rs:8021-8039`):**
  Gate the save-hold `return;` so `DfaRef` builds `target_brfs` Republics (`2× 3-0` when `sent_rbs >= 22.0`, `1× 3-0` on shorter tracks) *before* holding `$12,500` for BRF #1:
  ```rust
  let ready_to_save_brf1 = n_rep >= target_brfs
      || (first_farm_20.is_none() && (farms.len() >= target_brfs || rnd >= 24));
  if rnd >= self.close_round
      && n_brf == 0
      && need_first_brf
      && ready_to_save_brf1
      && best_farm_40.is_none()
      && first_farm_00.is_none()
      && first_farm_10.is_none()
  {
      return;
  }
  ```
  - **Trace on `battle_park` (`target_brfs = 2`):**
    - `1× 3-0` + `1× 2-0` → `ready_to_save_brf1 == false` → falls through to Priority 4d (`bots.rs:8151`), upgrades 2nd Plantation `2-0 -> 3-0` (`$3,000`).
    - `1× 3-0` alone on R20–R23 → `ready_to_save_brf1 == false` → falls through to Priority 4c (`bots.rs:8123`), places Farm #2 and upgrades `0-0 -> 2-0 -> 3-0`.
    - `2× 3-0` online → `ready_to_save_brf1 == true` → banks `~$4,000/round` (`2× 3-0` + eco) and upgrades BRF #1 (`$12,500`) in ~3 rounds (R24–R25), then Priority 4a immediately crosspaths `4-0 -> 4-2` Valuable Bananas.
    - Short maps (`sent_rbs < 22.0`, `target_brfs = 1`) → `n_rep >= 1` satisfies `ready_to_save_brf1 == true` immediately (unchanged).

#### Fix 3 — Cap `need_first_brf_base` at `rnd <= 25`, Unblock Priority 5 BFBs, Restore R26+ `target_gz = 1`
- **Problem:** Extending `need_first_brf_base` to `rnd <= 28` (`bots.rs:8003`) simultaneously (a) locked out Priority 5 through R28 (`bots.rs:8225`, causing `Sent BFB% = 0.0%` across `100/100` `battle_park` games), (b) forced `target_gz = 0` through R28 (`bots.rs:8044`, causing `16%–19%` never-GZ R26–R28 AI deaths), and (c) held `$4k–$9k` cash idle for `16.8s–22.5s`.
- **Exact Edits (`crates/btdb-sim/src/bots.rs`):**
  1. **Lines `8002-8009` (`need_first_brf_base`):** Cap strictly at `rnd <= 25` (matching `need_brf_scale` at `bots.rs:7979`):
     ```rust
     let need_first_brf_base = rnd >= self.close_round
         && rnd <= 25
         && n_smfcs >= 1
         && opp_has_moab_def
         && can_grow_farms
         && (n_brf == 0 || best_farm_40.is_some());
     ```
     - **Immediate Consequences:** On R26+, `need_first_brf_base` is ALWAYS `false`, so:
       - `target_gz` (`bots.rs:8044-8050`) is ALWAYS `1` on R26+ (except the single tick `zomg_priority_now` fires a ZOMG) → restores `0%` R26+ never-GZ deaths and `0.00s` `$4k+` idle freeze.
       - Priority 5 (`bots.rs:8225`) is ALWAYS unlocked on R26+, and unlocks early on R24–R25 as soon as `n_brf >= 1` (`4-2` BRF complete!).
       - Existing test `dfa_reference_bot_r26_calm_farm_recovery_and_zomg_priority_over_target_gz` Case 2 (`bots.rs:11111-11119`: R26, `$2,500`, `0` farms, `1× 1-3` ODS) STILL passes because line `8051` tries `$14,000` GZ upgrade → `None`, `total_moab_hp < 550` does NOT return, and execution falls straight through to Priority 4c (`bots.rs:8123`), placing `BananaFarm`!
  2. **Line `8280` (`bfb_eco_safe`):** In R26+ zero-farm endurance vs SMFC defender (`opp_has_moab_def == true`), allow safe `[BB] fc_bfb` sends (`-140` eco) without dropping below `60` eco once cash is healthy (`>= $5,000`):
     ```rust
     (n_rep >= 1 || n_plant_plus >= 2 || (rnd >= 26 && cash >= 5000.0))
         && p.eco >= 200.0
         && next_eco >= 60.0
     ```

#### Fix 4 — Protect `eco >= 250` on Unfunded ZOMG Sends (`bots.rs:8011-8019`, `8304-8338`)
- **Problem:** In `data/sends.toml:283-305`, `Zomg` (`$9,000`) has **`eco_delta = -600.0`** and `FastCooldownZomg` (`$10,000`) has **`eco_delta = -900.0`**. Currently `bots.rs:8017` and `bots.rs:8304-8307` allow `r26_calm_zomg_spike` / `zomg_funded` on `rnd >= 24 && cash >= 9000.0` even with `n_brf == 0 && n_rep == 0 && p.eco == 250.0`, wiping `p.eco` straight to `0.0` (`5%–10%` of R17 games) with zero farm crate income to recover.
- **Exact Edits (`crates/btdb-sim/src/bots.rs`):**
  1. **Lines `8011-8019` (`r26_calm_zomg_spike` & `zomg_priority_now`):** Require BRF/2×Republic backing OR `eco` headroom above `250` post-send (`p.eco >= 850.0` for `Zomg`, or explicit `$16k+` double-bank spike):
     ```rust
     let zomg_eco_backed = n_brf >= 1 || n_rep >= 2 || p.eco >= 850.0;
     let r26_calm_zomg_spike = rnd >= 24
         && !in_pregame
         && !extreme_rush
         && !heavy_rush
         && total_moab_hp < 400.0
         && zomg_off_cd
         && opp.incoming_sends.len() < crate::state::MAX_SEND_QUEUE
         && ((zomg_eco_backed && cash_eps >= 9000.0) || (rnd >= 26 && cash_eps >= 16000.0));
     ```
  2. **Lines `8304-8336` (Priority 5 ZOMG send selector):** Add `zomg_eco_safe` symmetric to `bfb_eco_safe`:
     ```rust
     let zomg_eco_safe = |idx: usize| -> bool {
         let next_eco = p.eco + cfg.sends[idx].eco_delta;
         n_brf >= 1 || n_rep >= 2 || next_eco >= 250.0 || (rnd >= 26 && cash >= 16000.0)
     };
     let can_send_zomg_safe = |opt: Option<usize>, min_avail: f32| -> Option<usize> {
         let idx = can_send(opt, min_avail)?;
         if zomg_eco_safe(idx) { Some(idx) } else { None }
     };
     let zomg_funded = n_brf >= 1
         || n_rep >= 2
         || p.eco >= 850.0
         || (!opp_has_moab_def && p.eco >= 850.0)
         || (rnd >= 26 && cash >= 16000.0);
     ```
     Replace `can_send(bs.zomg, 9000.0).or_else(|| can_send(bs.fc_zomg, 10000.0))` (`bots.rs:8330`) with `can_send_zomg_safe(bs.zomg, 9000.0).or_else(|| can_send_zomg_safe(bs.fc_zomg, 10000.0))`.
  - **Existing Unit Test Compatibility Note:** Retaining `|| (rnd >= 26 && cash >= 16000.0)` keeps existing test `bots.rs:11099-11109` (Case 1: R26, `$18,000`, `250` eco, `0` farms → ZOMG) green while blocking all `$9k–$15.9k` unfunded zero-eco ZOMG suicides! *(Alternatively, if R18 reviewers want a strict `no 0-farm ZOMG ever below eco 850` rule, remove `|| (rnd >= 26 && cash >= 16000.0)` and add `1× 4-2` BRF to Case 1's fixture at `bots.rs:11085`.)*

---

### 1.2 Minimal Short-Map Hardening Spec for `R13AllOutPunisherBot` (`mode=32`)

**Why Needed (`docs/r17_stage0a_bots_verification.md` Part 2):**
On `battle_park`, `mode=32` already cleanly separates `J=0` / unspent-TB policies (`r16_s3_tempo` `95.0%` & `r16_s1_gen` `87.5%` vs `r16_s4_early` `72.5%` & `r14_s2_jugg` `67.5%`, `0/11` vs `V2`). On `offside` (`sent_rbs = 14.32 < 18.0`), however, `BuildUp` stops at `1× 4-2 Jugg + 2× 2-3 Trips`, and `R13AllOut` immediately stops `inner` (`DfaRef`) defense — letting RL R13.0 `[BB] GroupedRainbows` counter-all-outs kill the bot `40-0` before `V1` (`R13.6–R14.0`) or `V2` (`R14.0`) even fire (`42` pre-trigger kills across `400` games).

**Minimal Patch (`crates/btdb-sim/src/bots.rs:8471-9085`, Zero Long-Map Change, 100% Offensive Punch Preserved):**
1. **Add 1 `u8` field (`r13_def_defer_ticks: u8`) to `R13AllOutPunisherBot` (`bots.rs:8486`)**, reset to `0` in `roll_episode_plan` (`bots.rs:8545`).
2. **Compute `short_map` in `decide_into_with_oracle` (`bots.rs:8990`):**
   ```rust
   let sent_rbs = state.map.sent_rbs(cfg.bloons.red_speed_px_per_s);
   let short_map = sent_rbs < 18.0;
   ```
3. **Short-Map `BuildUp` Floor (`bots.rs:9035-9075`):** On `short_map`, require `n_trips >= 3` (1 extra `0-3` Trip Dart, `~$1,100`) before floating cash in `BuildUp` when `self.variant != 0` (delayed `V1`/`V2` triggers). `2× 2-0` Plantations still deliver `~$6.5k–$7.5k` by R13.6/R14.0, and `plan_safe_sells` (`bots.rs:8880-8955`) remains unchanged (`0%` Jugg sells, `>= 1× 4-2 Jugg + 2× 2-3 Trips` floor intact; the 3rd Trip is even sellable on `R13AllOut` once calm so `V1`/`V2` keeps 100% of its send volume!).
4. **Short-Map Pre-Trigger Counter-Rush Deferral (`bots.rs:8998-9005`):** Before transitioning `BuildUp -> R13AllOut`, check whether the opponent has launched an active R13.0 counter-all-out on a short map:
   ```rust
   let (ai_pre, sent_pre) = if short_map && self.phase == R13PunisherPhase::BuildUp && rnd >= 13 && rnd <= 15 {
       Self::scan_threats(state, player_idx)
   } else {
       (DfaRefBloonStats::empty(), DfaRefBloonStats::empty())
   };
   let smfc_active_pre = p.towers.iter().any(|t| t.kind == TowerKind::DartMonkey && t.smfc_remaining_s > 0.0);
   let opp_r13_counter_rush = short_map
       && rnd >= 13
       && rnd <= 15
       && !smfc_active_pre
       && ((opp.bloon_boost_active_s > 0.0 && sent_pre.rbe >= 90.0)
           || (sent_pre.max_layer >= 9 && sent_pre.rbe >= 120.0)
           || sent_pre.rbe_45 >= 120.0);
   let defer_r13_for_def = opp_r13_counter_rush && self.r13_def_defer_ticks < 10;
   if defer_r13_for_def {
       self.r13_def_defer_ticks = self.r13_def_defer_ticks.saturating_add(1);
   }
   ```
   Gate `BuildUp -> R13AllOut` (`bots.rs:8999`) with `&& !defer_r13_for_def`. During those `<= 10` macro frames (`<= 3.0s`), `BuildUp` sees `!calm` and delegates directly to `self.inner.decide_into_with_oracle(...)` (`DfaReferenceBot` Priority 2b: atomic TB + Emergency SMFC / Jugg #2), surviving the RL R13.0 rush — and as soon as `smfc_active_pre` is true or the wave clears, `R13AllOut` triggers immediately and counter-kills the RL agent's post-liquidation `J=0` board!
   - **Long-Map Invariance:** Whenever `sent_rbs >= 18.0` (`battle_park = 27.82`), `short_map == false` → **0% behavioral change on medium/long maps**.

---

### 1.3 Exact Unit Tests to Add in `crates/btdb-sim/src/bots.rs` (`#[cfg(test)] mod tests`)

Add 5 fast, deterministic CPU tests at the end of `crates/btdb-sim/src/bots.rs` (after line `11339`), verified via `$env:CUDA_VISIBLE_DEVICES=""; cargo test -p btdb-sim --lib`:

| # | Test Function Name | Fixture & Assertions |
|---:|:---|:---|
| 1 | `dfa_reference_bot_r20_calm_farm_rebuild_precedes_support_darts_and_ods` | R20 `battle_park`, post-R19 SMFC board (`2× 4-2 Jugg`, `1× 2-4` SMFC on CD, `1× 2-3` Trip, `2× 0-0` fan darts [`n_non_jugg_darts=4`], `0` Aces, `0` Farms), `$1,100` cash, `250` eco, calm track. Assert first action is `Action::Place { kind: BananaFarm, .. }` (NOT Dart/Ace/upgrade), and running R20→R22 reaches `>= 2` `2-0+` Plantations. |
| 2 | `dfa_reference_bot_scales_two_republics_before_saving_for_brf1` | (a) Single-tick R21 `battle_park`: `1× 3-0` Republic + `1× 2-0` Plantation, `$3,500` cash, SMFC defender → assert `Action::Upgrade { tower_id: f20_id, path: 0 }` (2nd Republic, NOT idle hold!). (b) Full R18→R31 `battle_park` sim starting with **`0` farms** (harder than existing `1× 2-0` test at `bots.rs:10847`) vs SMFC defender + periodic pokes → assert `max_republics >= 2`, `max_brfs >= 1`, `saw_brf_42 == true`, `zomg_sends >= 1`, `bfb_sends >= 1`. |
| 3 | `dfa_reference_bot_r26_never_deadlocks_target_gz_or_priority5_bfb` | R26 `battle_park`, `0` BRFs, `0` GZ, `1× 1-3` ODS, SMFC defender on P1: (a) `$5,500` cash, `250` eco, `fc_bfb` ready → assert `Action::SendBloon { send_idx: fc_bfb_idx }` (Priority 5 unlocked, `eco` stays `>= 110`); (b) `$15,000` cash, `250` eco, `fc_bfb` on CD → assert `Action::Upgrade { tower_id: ods_id, path: 1 }` (`target_gz == 1`, zero idle freeze!). |
| 4 | `dfa_reference_bot_zomg_never_zero_ecos_without_brf_or_two_republics` | R26 `battle_park`, `0` Farms (`n_brf=0, n_rep=0`), `$9,500` cash, `250` eco, SMFC defender on P1 → assert `DfaRef` does **NOT** send `Zomg`/`FastCooldownZomg` (eco never drops to `0.0`). Then add `1× 4-2` BRF (same `$9,500` cash) → assert `Action::SendBloon { send_idx: zomg_idx }` fires immediately. |
| 5 | `r13_all_out_punisher_bot_survives_offside_r13_counter_rush_and_fires_v2` | `offside` (`sent_rbs = 14.32`), deterministic `V2` seed (`trigger_round = 14`), scripted P1 fires R13.0 `BloonBoost + 8× GroupedRainbows` counter-all-out → assert punisher survives R13 (`lives > 0`), never sells Juggernaut (`min_juggs >= 1`), and STILL fires `V2` `BloonBoost + CamoRegrowRainbows` on R14. |

---

## 2. Multi-Map Fork Archive Readiness Audit (`VecOffsideEnv` & `rl/train_v5.py`)

### 2.1 Exact Current Behavior Under 32 Mixed Maps (`8× offside + 24 peers` / `6× offside + 26 peers`)

Traced end-to-end across `crates/btdb-py/src/lib.rs` (`893-925`, `1032-1055`, `2651-2685`, `6425-6485`, `7824-7835`, `8084-8096`) and `rl/train_v5.py` (`1160-1190`, `2657-2735`, `4746-4773`, `5495-5520`):

1. **Map Resolution at Load (`set_fork_archive`, `lib.rs:2651-2684`):**
   - For each `EnvSnapshot`, Rust looks up `self.map_pool.iter().position(|e| e.map.slug == snap.map_slug)` and stores `(snap.state.clone(), target_map_idx)` in flat vectors `self.fork_archive` / `self.fork_archive_maps`.
   - Because `offside` is present in `map_pool` (indices `0..8`), all 2,800 snapshots in `offside_v2026_4_r16_28_train.btdbarch` resolve to `target_map_idx = 0` (`offside`).
2. **Episode Reset & Fork Execution (`step_slot_v5`, `lib.rs:8084-8094`; `restore_from_fork_state`, `lib.rs:1032-1055`):**
   - On **every** episode termination (`done == true`) of a fork-eligible slot (`is_external || (fork_include_bots && !ScriptedMeta)`), with probability `fork_prob`, Rust draws a uniform random index `fi` from `fork_archive` and calls `restore_from_fork_state(&fork_archive[fi], fork_archive_maps[fi], ...)`.
   - `restore_from_fork_state` updates `self.map_idx = target_map_idx` AND `self.state.map = map_pool[target_map_idx].map.clone()`, then `step_v5_into_bf16` writes `map_idx: slot.map_idx as i64` (`lib.rs:6449`) and recomputes masks/obs from `map_pool[slot.map_idx]` & `v5_oracles[slot.map_idx]` (`lib.rs:6463-6484`).
   - `env_v4` (`rl/train_v5.py:4746-4773`, `5495-5520`) mirrors this cleanly via `env_v4.restore_env(ei_i, fork_snaps_list[fi])` followed by `env_v4.extract_obs_v5_into_bf16(..., map_ids=mids_v4_np, indices=...)`.
3. **Verdict on Geometry Safety in R17:**
   - **NO cross-map corruption occurs today in R17** because `offside` is in `map_pool` and `map_idx` / `state.map` / `v5_oracles[map_idx]` / GPU `map_summaries[map_ids]` all switch atomically to `offside`.

### 2.2 Three Real Bugs & Distortions Found Right Now

| # | Severity | Exact Location | Bug / Distortion | Exact Impact |
|---:|:---:|:---|:---|:---|
| **1** | **HIGH** | `lib.rs:7826-7828`, `lib.rs:8086-8088`, `train_v5.py:4746, 5495` | **No `slot.map_idx` / per-map matching — universal hijack to `offside`** | Every fork-eligible reset on ANY of the 24–26 peer maps has probability `fork_prob` of being hijacked onto `offside`! Effective `offside` episode share inflates from $w_{\text{off}}$ to $p + (1-p)\,w_{\text{off}}$: **at `8× offside + 24 peers` (`25.0%`) & `fork_prob=0.22` (`r17_s1_gen`), `offside` jumps to `41.5%` (`+16.5 pp`) and peer-map episodes shrink from `75.0% -> 58.5%` (`-22.0%` relative cut)!** At `6× offside + 26 peers` (`18.75%`), `fork_prob=0.22` inflates `offside` to **`36.6%` (`1.95×` intended)**. |
| **2** | **CRITICAL (Latent)** | `lib.rs:901-902`, `lib.rs:2662-2663`, `lib.rs:2748-2749` | **Silent wrong-map fallback: `else if snap.map_idx < self.map_pool.len() { snap.map_idx }`** | If `snap.map_slug` is NOT in `map_pool` (e.g., loading a multi-map archive containing `race_track` into `R17_POOL_GEN_24`, or an `offside` archive into a peer-only pool), **Rust silently loads the snapshot's tower coordinates and bloon path distances onto whatever unrelated map sits at `map_pool[snap.map_idx]` (`offside`) with ZERO error!** |
| **3** | **MEDIUM** | `lib.rs:2403-2405`, `train_v5.py:2529, 2711-2721`, `run_r17_gen8.py:1870` | **Pool-wide `sim_hash` mismatch forces `--allow-hash-mismatch`** | `env.sim_hash()` hashes all 32 maps in `map_pool`, which never matches a 1-map or 4-map archive header `sim_hash`, forcing `--allow-hash-mismatch` on every multi-map run and disabling physics-version verification! |

### 2.3 Minimal Clean R18 Architecture for Long-Map R19–R22 MOAB/BFB Fork Snapshots

**Motivation (`docs/btdb_live_r17_audit.md` + `docs/map_geometry_ood25_coverage.md`):**
`53.1%` of `r16_s1_gen`'s remaining worst-6 `OOD25` losses are R20–R22 `SMFC=0` collapses (`25.0%` pure cash hoarding `$1.1k–$6.4k`) on ultra-long tracks (`bloon_circles`, `battle_park`, `battle_river`, `mayan_temple`). `r16_s2_moab` slashed R20–R23 losses on `bloon_circles` by `-43.5%` and cash hoarding by `-90.9%` via stronger MOAB/BFB mid-game exposure.

#### Strictly Non-`OOD25` Long-Map Fork Targets (`0%` `OOD25` Overlap)
All 4 primary maps belong to `TRAIN_R14` (top 4 longest non-`OOD25` tracks, `assert_zero_leakage` verified):
1. **`vortex`** (`2,472.2 px`, `28.27` sent RBS, `27.17` ai RBS) — #1 longest non-`OOD25` map.
2. **`mondrian`** (`2,323.5 px`, `25.36` sent RBS, `25.79` ai RBS) — #2 longest non-`OOD25` map.
3. **`race_track`** (`2,117.1 px`, `21.97` sent RBS, `22.01` ai RBS) — #3 longest non-`OOD25` map (tight farms `36`, mirrors `battle_river`/`mayan_temple`).
4. **`marsh`** (`2,109.7 px`, `28.42` sent RBS, `23.90` ai RBS) — #4 longest & #2 highest non-`OOD25` `sent_rbs`.
*(Optional 5th `sp==ap=Y` anchor: `circuit_board` `1,797.9 px`, #1 longest non-`OOD25` shared-path map, also in `TRAIN_R14`.)*

#### Minimal Rust Changes (`crates/btdb-py/src/lib.rs`, ~35 LOC, Zero `sim_hash` Drift)
1. **Kill the Silent Wrong-Map Fallback (`lib.rs:899-909`, `2660-2671`, `2746-2757`):**
   - Replace `else if snap.map_idx < self.map_pool.len()` with strict `snap.map_slug` matching whenever `!snap.map_slug.is_empty()`! Only fall back to `snap.map_idx` if `snap.map_slug.is_empty()` (legacy pre-slug snapshots).
   - Add `drop_unmatched: bool = false` to `set_fork_archive` so a single shared multi-map archive (`offside + vortex + mondrian + race_track + marsh`) can safely load into any subset pool (dropping unmatched slugs cleanly with a count log instead of failing or corrupting!).
2. **Add Per-Map Index & `match_map: bool = false` (`VecOffsideEnv`, `lib.rs:1810-1814`, `2651-2685`, `7824-7835`, `8084-8096`):**
   - Add fields:
     ```rust
     fork_archive_by_map: Vec<Vec<usize>>, // indexed by map_pool idx (0..map_pool.len())
     fork_match_map: bool,                 // default false (100% backward-compatible)
     ```
   - In `set_fork_archive(snaps, fork_prob, include_bots=false, match_map=false, drop_unmatched=false)`:
     - Populate `fork_archive_by_map` for **every** `map_pool` index whose `e.map.slug == snap.map_slug` (note: duplicate `offside` slots `0..8` all point to the same `offside` snapshot indices!).
   - On episode termination in `step_slot_v5` (`lib.rs:8084-8094`) and `step_slot_spatial` (`lib.rs:7824-7834`):
     ```rust
     if fork_match_map {
         // 1. Sample next map FIRST -> preserves EXACT map_pool weights (zero Offside hijack!)
         let next_m = self.next_rand_map(map_pool.len());
         let bucket = &fork_archive_by_map[next_m];
         if allow_fork_slot && !bucket.is_empty() && fork_prob > 0.0 && self.next_rand_f32() < fork_prob {
             let fi = bucket[(self.next_rand_u64() as usize) % bucket.len()];
             self.restore_from_fork_state(&fork_archive[fi], next_m, map_pool, mode, fork_include_bots);
             is_forked = 1;
             work = (self.state.players[0].bloons.len() + self.state.players[1].bloons.len()).min(u16::MAX as usize) as u16;
         } else {
             self.map_idx = next_m;
             self.state.reset_with_map(map_pool[next_m].map.clone(), self.start_round);
             self.episode_ticks = 0;
             self.invalidate_caches_and_v5();
             self.reset_opponent(mode);
             self.prev_round = self.state.round;
             work = if self.start_round >= 17 { 32 } else if self.start_round >= 11 { 16 } else { 0 };
         }
     } else {
         // Existing behavior unchanged for single-map / legacy runs
     }
     ```
   - **Exact Effect Under `R18_GEN_A` (`6× offside + 26 peers`, incl. `3× vortex, 2× mondrian, 2× race_track, 2× marsh` = `9/32` long-map slots):**
     - `offside` stays at **exact `6/32 = 18.75%`** (with `fork_prob` of `offside` episodes starting from R16–R28 `offside` forks).
     - `vortex`/`mondrian`/`race_track`/`marsh` stay at **exact `9/32 = 28.1%`** (with `fork_prob` — e.g., `0.35` — of their episodes starting from R19–R22 MOAB/BFB forks!).
     - The remaining `17/32` short/medium peers reset cleanly to R1 on their own map with **0% Offside hijacking**!

#### Minimal Python Changes (`rl/train_v5.py` & `scripts/build_fork_archive.py`)
1. **`scripts/build_fork_archive.py`:**
   - Call `assert_zero_leakage(map_paths)` in harvest CLI so `OOD25` maps can never enter a training archive.
   - Store `sim_physics_version` + `map_sim_hashes: {slug: single_map_hash}` in the `BTDBARCHv1` JSON header (`build_fork_archive.py:125-136`) and validate per-map hashes on load (eliminating the need for `--allow-hash-mismatch` on multi-map runs!).
   - Harvest `data/fork_archives/r18_long4_r19_22_train.btdbarch`: episode-split-before-mirror (`P0`/`P1` symmetric), `~400` base pairs × 4 maps (`vortex`, `mondrian`, `race_track`, `marsh`) = `3,200` snapshots spanning `R19-R22` (`r16_s1_gen`, `r16_s2_moab`, `DfaReferenceBot`, `Grandmaster`, `ProFarm` matchups with live MOAB/BFB pressure & mixed cash/farm states).
2. **`rl/train_v5.py`:**
   - Accept `--fork-archive` as `nargs="+"` (or comma-separated) to merge `offside_v2026_4_r16_28_train.btdbarch` + `r18_long4_r19_22_train.btdbarch` cleanly in RAM, plus `--fork-match-map` flag passed through `_set_env_fork_archive_compat(..., match_map=True, drop_unmatched=True)`.
   - Mirror `match_map` on `env_v4` (`train_v5.py:4746, 5495`) by indexing `fork_snaps_by_slug: Dict[str, List[EnvSnapshot]]` and matching `env_v4`'s post-reset map slug (`mids_v4_np[ei_i]` → `map_slugs[mid]`).

---

## 3. Progression Dashboard Refresh Checklist (`scripts/viz_progression_dashboard.py`)

### 3.1 Current State of `scripts/viz_progression_dashboard.py` (2,166 Lines)
Currently plots **R8 (Gen 2) → R9 (Gen 4) → R11 (Gen 2) → R12 (Gen 3) → R13 (Gen 4)** across 4 charts, with a partial `--r14-dir` flag that **silently breaks on R14–R17** for Charts 2 and 4 because R14+ replaced `audit/audit_summary.json` with per-model `audit/audit_<model>.json` (`schema = "v5_r14_multimap_acceptance_v1"`).

#### Committed Data Already On Disk (`R14–R16`) + Pending (`R17`)
| Gen | Log Dir | `stage2_summary.json` (`post_main`) | `stage3_summary.json` (`end` & `exploiters`) | Audit Schema |
|:---|:---|:---|:---|:---|
| **R14 (Gen 5)** | `logs/r14_gen5` | `53.06%` (`eff=2.81`) | `63.56%` (`eff=2.87`), exps `95.86% / 86.35%` | `audit/audit_*.json` (`v5_r14_multimap_acceptance_v1`) |
| **R15 (Gen 6)** | `logs/r15_gen6` | exact + basin-floored (`57.51%`, `eff=2.31`) | `77.26%` (`eff=2.29`), exps `98.22% / 97.27%` | `audit/audit_*.json` (`v5_r14_multimap_acceptance_v1`) |
| **R16 (Gen 7)** | `logs/r16_gen7` | exact `51.18%` (`eff=2.87`) / basin-floored `56.18%` (`eff=3.83`) | `72.39%` (`eff=2.21`), exps `97.30% / 95.71%` | `audit/audit_*.json` (`v5_r14_multimap_acceptance_v1`) |
| **R17 (Gen 8)** | `logs/r17_gen8` | *(pending R17 completion)* | *(pending R17 completion)* | `audit/audit_*.json` (`v5_r14_multimap_acceptance_v1`) |

### 3.2 Exact Small Edits Needed for One-Pass R8 → R17 (Gen 8) Refresh

1. **CLI & Multi-Gen Milestone Loader (`lines 428-603`, `2090-2165`):**
   - Replace single `--r14-dir` with `--r14-dir`, `--r15-dir`, `--r16-dir`, `--r17-dir` (defaulting automatically when `logs/r14_gen5`, `logs/r15_gen6`, `logs/r16_gen7`, `logs/r17_gen8` contain both `stage2_summary.json` and `stage3_summary.json`, or passable explicitly).
   - Generalize `_try_load_r14_milestone` → `_try_load_stage_milestone(gen_dir, label, sublabel)`:
     - Read `deploy_minimax_post_main_exact` first (falling back to `deploy_minimax_post_main`) so the Post-Main blue curve stays apples-to-apples **unconstrained exact LP** across R8→R17 (optionally annotate basin-floored value in `sublabel` for R15–R17).
     - Read `deploy_minimax_end` (`minimax_attacker_wr_pct`, `eff_support`) and `exploiters[*].mixture_wr_pct` from `stage3_summary.json`.
   - **Chart 1 Layout Tweaks (`lines 1118-1356`):**
     - Widen canvas `W = 1620 -> 1920` (and `pad_x = 95 -> 72`) so 9 milestones (`R8, R9, R11, R12, R13, R14, R15, R16, R17`) have clean spacing and non-overlapping bar/marker labels.
     - Update footer source text (`line 1353`) to list `R8..R17`.

2. **Add `v5_r14_multimap_acceptance_v1` Adapter (`lines 605-685`, `771-830`):**
   - Add helper `_load_v5_r14_audit_dir(gen_dir: Path) -> Dict[str, Dict[str, Any]]` scanning `gen_dir / "audit" / "audit_*.json"` (skipping `*_rebaseline*`, `*_deploy_minimax*`, `*_exp_*`) and normalizing each `subjects[0]` into the exact dict format Charts 2 and 4 expect:
     - `label = s0["meta"]["label"]`
     - **OOD9:** `ood9.combined_ood9_pct` ← `s0["ood_splits_summary"]["OOD9"]["wr_pct"]`; `combined_ci95` ← `["wilson_ci95_pct"]`; `per_map[mp].gm_score` ← `s0["suites"]["ood9"]["per_map"][mp]["gm"]["wr_pct"]`; `pf_score` ← `["pf"]["wr_pct"]`. *(Bonus: also extract `s0["ood_splits_summary"]["OOD25"]["wr_pct"]` + `wilson_ci95_pct` so Chart 2 can show an `OOD25 (2,500g)` column beside `OOD9 (900g)` for R14–R17!)*
     - **4-Map DfaRef (`dfa_ref_p0`):** `score_pct` ← `s0["suites"]["dfa_ref"]["per_map"][mp]["wr_pct"]`; `ci95` ← `["wilson_ci95_pct"]`.
     - **R16–R28 Forks (`forks_r16_28`):** `score_pct` ← `s0["suites"]["forks"]["opponents"][op]["score_pct"]`; `ci95` ← `["paired_ci95_pct"]`.
     - **3-HO V4 (`v4_suite`):** `ho3_mean_pct` ← `s0["suites"]["v4_heldout"]["ho3_mean_score_pct"]`. **Important schema difference:** `s0["suites"]["v4_heldout"]["matches"]` is a **`dict`** (`{opp_name: {wins, draws, games, is_canary, ...}}`), NOT a list! Iterate `for k, x in v4s["matches"].items()` filtering `not x.get("is_canary", False) and "baked" not in k.lower()`, using `x["wins"]` and `x["games"]` for exact pooled Wilson 95% CI.
     - **10-Bot Gauntlet (`gauntlet_10bot`):** `macro_wr_pct` ← `s0["suites"]["gauntlet"]["macro_wr_pct"]`; `ci95` ← `["wilson_ci95_pct"]`.

3. **Curate Chart 2 & Chart 4 Apex-Per-Gen Comparison Roster (`lines 66-116`, `1400-1505`, `1950-2025`):**
   - Plotting all ~25 mains from R11–R17 would crush Chart 4's grouped bars (`bar_w < 8px`). Add a `--models` / curated default apex progression roster:
     `["r11_g1_s2", "r12_s2", "r13_s1_gen", "r14_s1_gen", "r15_s1_gen", "r16_s1_gen", "r17_s1_gen"]` (7 clean apex generalists, optionally `+ r17_s2_moab`), extending `MODEL_PALETTE` and `MODEL_SHORT_TAGS` (`R14 Gen`, `R15 Gen`, `R16 Gen`, `R17 Gen`).
   - Replace hardcoded `r13_s1_gen` bolding/highlight checks (`lines 1421, 1453, 1480, 1877, 1951`) with `latest_apex = data.models[-1]`.
   - Replace stale hardcoded R13 callout/subtitle strings (`lines 1480-1500`, `1978`, `1998`, `2013`) with dynamically formatted values from `data` (and add a 1-line DfaRef parity-version footnote on Panel A noting R14 `v2026.4` vs R15/R16 `v2026.5` vs R17 `417f28e`).

4. **Parameterize Chart 3 (`r13_portfolio_matrix.png` → Latest-Gen Portfolio Matrix, `lines 688-768`, `1590-1790`):**
   - Replace hardcoded `load_r13_portfolio_data` / `render_r13_portfolio_matrix` with `load_portfolio_matrix_data(gen_dir, gen_label)` reading `payoff_post_main_deploy_minimax.json`, `payoff_end_deploy_minimax.json`, `stage2_summary.json`, and `stage3_summary.json`.
   - Dynamically order rows/cols as: `(active deploy_minimax mains sorted by End weight desc) -> (other mains) -> (current-gen exploiters from stage3_summary["exploiters"]) -> (prior exploiters)`.
   - Replace hardcoded 3-node R13 RPS triangle (`r13_s1_gen`/`r12_s1`/`r13_s2_jugg`) with either top-3 active Post-Main support triangle (if `>=3` active) or top-N active defender payoff summary, and dynamically format the 3 dual-basin exploiter bullets from `stage3_summary["exploiters"]` + `exp_h2h_self_vs_cross`.
   - Output `r17_portfolio_matrix.png` when `--portfolio-dir logs/r17_gen8` is passed (retaining `r13_portfolio_matrix.png` when pointed at `logs/r13_orthogonal`).

5. **Post-R17 One-Command Regeneration (PowerShell 5.1, Strictly CPU-Only):**
   ```powershell
   $env:CUDA_VISIBLE_DEVICES=""; $env:OMP_NUM_THREADS="2"; $env:MKL_NUM_THREADS="2"
   .\.venv\Scripts\python.exe scripts/viz_progression_dashboard.py `
     --r14-dir logs/r14_gen5 `
     --r15-dir logs/r15_gen6 `
     --r16-dir logs/r16_gen7 `
     --r17-dir logs/r17_gen8 `
     --portfolio-dir logs/r17_gen8 `
     --out-dir docs/charts
   ```
