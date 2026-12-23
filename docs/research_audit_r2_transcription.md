# btdneryx Round-2 Research Audit & Multi-Model Synthesis

*Transcribed from `6450.jpg`–`6456.jpg` in logical document order by the Gemini Helium (Medium) subagent.*

> *Note: Section 1 (and any document header preceding Section 2) is not included in `6450.jpg`–`6456.jpg`.*

---

## 2. What Step 0–2 Actually Proved vs. Did NOT Prove

- **Proved:**
  1. The critic bundle was the Step 0 collapse wall: Same BC start, same `59.0M` steps, same opponent — `detlin/mse` collapsed (`0.0% / 2.0%`), `sepgru/bce` hit `98.2% / 98.8%` vs ProFarm in 3.5 min and `cell_c` (`λ=0.95`) generalized zero-shot on unseen DFA bots (`6.2 → 37.1%` GM, `3.8 → 40.8%` Greedy, `15.1 → 56.2%` FAO).
  2. `λ = 0.95` beat `λ = 0.995` on robustness: `cell_d` (`λ=0.995`) gained `+0.6 pp` (noise) on ProFarm but dropped `40.8 → 9.8%` on Greedy and `56.2 → 1.2%` on FAO (over-farming to `8.09` MaxFarms with `0.2` sends). V5 defaulted to `λ=0.995` anyway.
  3. Live sandbox calibration caught massive physics drift: `circle_radius` was off `2.23×` (`88 → 196.25 px`), `figure_radius` `65 → 114.5-138.1 px`, `dart_speed` `620 → 363.6 px/s`, plus flipped CCW Circle.
  4. At equal tiny budget (240 upds), `oracle_ptr` crushed `resunet_micro`: `14.5%` vs `0.8%`, `398-0-2` H2H (`99.5%`), `3.20×` faster (`523.6 s` vs `1,675.8 s`).
  5. Scripted DFA bots & self-play are strongly non-transitive: `v3_latest` (`0%` DFA-4) beat `v2_c16` (`95.6%` DFA-4) `94.25%` H2H.
- **Did NOT prove:**
  - **Not R25+ late-game macro:** `cell_c` learned a farm-funded R18 timing attack (`33.5` sends/game vs BC's `5.2`; avgR fell `20.4 → 18.6`; R25+ vs ProFarm fell `9.8% → 0.0%`), while `entC` exploded `1.04 → 4.67` (~107 effective cells) and `entF` `0.15 → 2.86` (proving ProFarm doesn't test placement).
  - **Not `sepgru` vs `bce` individually:** Both changed together on `n=1` seed with `sim2real=False` (no `sepgru/mse` or `detlin/bce` cell).
  - **Not a valid critic audit:** `run_critic_audit.py:1127,1167` computes `ΔA_GAE` on the same `R=20` rollouts as `ΔP(win)`, leaking terminal outcomes (`Disatt. r = 2.153 > 1.0!`). It is also statistically underpowered (`|ΔP| = 0.1116` vs `SE = 0.1342` in `audit_cell_c_sp` → needs `~900` rollouts/arm, not `20`), skewed `96%` to R1–R8 (`0` states in R10–R12), pads terminated arms with `0.0`, and decouples scripted-bot seeds between arms.
  - **Not a valid test of V5 or Farm-vs-Rush:** Step 2 v2 ran only `46.6 min` total (`1,200` upds, `~79M–128M` steps vs `1.26B` for `v2_c16`) from scratch at `~7×` lower SPS (`37.9k` vs `282.3k`), with `farm_exploiter` farming `0.3%`, `rush_exploiter` leaking untrained Farm logits at eval (`95.8–97.0%` vs GM/Greedy), and `main_agent` `z`-conditioning producing `0.5% / 1.0% / 0.8%` Farm%.
  - **Not a real Nash equilibrium:** `latest:rush` vs `main_agent` is `53.5%` `[48.6–58.3]` (spans 50%, with an `11 pp / ~2.2σ` P0 `48.0%` vs P1 `59.0%` seat skew), yet point-estimate LP put `100%` weight on `rush`.

---

## 3. What Each Model Thought (Key Split & Keep/Fix/Scrap)

### Sharpest Disagreement: Primary Codebase (`v4` vs `V5`)

- **Pro Next + Neon Next Swarm (7/7) & Carbon 1Q:** Make BC → fixed V5 `oracle_ptr` (`sepgru/bce`, `sim2real=True`) primary — keep 24-slot pointer, add V5 BC labeler, recover `38k → 150–250k` SPS — and keep fixed `v4` `sepgru/bce` as a fast control baseline.
- **Claude Fable 5.2 (High) & Claude Opus 5.6 (High) (2/2):** Keep `v4` `train_spatial.py` (`sepgru/bce`, `282k` SPS) as PRIMARY and treat V5 as a gated challenger branch. Rationale: `v4` is the *only* recipe that has improved a DFA policy; settle Farm-vs-Rush on `v4` first (1.5–6 GPU-hrs), then prove V5 can clone `cell_c` with zero RL (Opus Gate 1) or match `≥95%` ProFarm at `≤3×` v4 wall-clock (Fable Gate 4) before investing more PPO or throughput work into V5.

### Unique High-Value Contributions by Model

- **Pro Next Swarm:** `V5-1` static `payoff_json` permanently shadowing live PFSP WR (`train_v5.py:1569`), `v4` `S-1` `has_league` omitting `or cycle_updates > 0` (`train_spatial.py:2312`), 27-item sim checklist (`3 FIXED / 10 PARTIAL / 14 OPEN`), `effective_red_speed` outliers (`interchange 0.457×`, `roadblock 0.473× / 40.09 s sent_rbs`), `main_distilled:uncond` binding (`distill_v5.py:645` faithfully cloning `base_oracle`, never evaluating `:farm`/`:rush`), `scoreboard_v0` Sent-blinding (`802→994`), and scoping Neon's F1 & `v5_mdp.rs:548`.
- **Gemini Neon Next (High) (swarmed):** `89 / 3,697` unique inner `MatchStateSnapshot` collapse (`97.6%` dupes) in `offside_r1_35_v2.btdbarch` (after stripping `rng_state` from the 33-byte header), F3 `new_sent_spawned` waking `Wait` on every popped sent child ID (`bloon.rs:562–569`), F2 `inc_grew` unspawned-queue timing leak (`v5_mdp.rs:1028`), F8 `ace_ods` single-phase `402`-pt 8 px cliff (`(288,326)=695.5` vs `#1 (288,334)=1,097.5`), F1 `restore_env` missing `reset_opponent`, F13 `>24` tower overflow mismatch, same-sample `ΔA_GAE` leakage, and missing Gumbel MuZero `v_mix` + argmax `pl_loss` self-reinforcement. (Also split with Pro Next on Semi-MDP GAE: Neon pushed `γ<1 + λ^{dt}` and detaching `fork_burnin` BPTT; Pro Next kept `γ=1.0` + per-decision `λ`.)
- **Gemini 4 Carbon (1Q) (unswarmed):** Compiled and ran `calibrate_sandbox_parity --oracle --diag` out-of-tree on `v2026.2`, showing 0-3 Triple Dart hit `Spearman ρ = +1.000`, `Pearson r = +0.999` vs live (`user_dart (238.6,335.0)` jumped from pre-`0.45` `#216/2,883` to `#35/2,883`, 98.9th pct; `trip_oracle_1` dropped `#1 → #1863/2,883`), AND exposed the new off-screen Ace muting regression (`state.rs:5579–5587` crashing `ace_under_w` Circle `-25.2%` from Live `737 →` Sim `551`, inverting `Circle > Fig8` into `Fig8 > Circle`, plus Spectre shots killed 1 tick later), confirmed 4-2 Jugg is `151/358` (`0.422×`) inverting `(336,454) < (432,558)`, and caught `eval_v5_scoreboard.py` defaulting `strategy_z="" → OOD z=(0,0,0,0)`.
- **Claude Opus 5.6 (High):** DFA-4 table (`58.1%` vs `8.9%` vs `23.2%` BC), showed `cell_c` is an R18 timing attack (not R25+ macro), proved `run_critic_audit.py` needs `~900` rollouts/arm, quantified `ReservePlaceFarm` conversion (`81,643 → 22 = ≤0.027%`), flagged `x-3 → x-4` BIA double-payout exploit (`state.rs:653–656`), and proposed Gate 1: zero-RL `cell_c →` V5 DAgger clone + `cell_c` vs `v2_c16` / `v3_latest` H2H.
- **Claude Fable 5.2 (High):** Noted Round 1's "6 s GAE horizon wall" was really the critic (`λ=0.95` beat `λ=0.995`!), noticed arm A (`v2026.1`: 334 farms/upd) vs `base_oracle` (`v2026.2`: 11) hinting calibration may have shifted balance further toward rush (with Jugg `2×` nerf), derived `R=2` search SNR (`>90%` noise; needs `R ≈ 60` CRN or `~600` unpaired), flagged the `11 pp` (`2.2σ`) P0/P1 seat skew, and proposed a 1.5-hour 24-run `{detlin,sepgru} × {mse,bce} × {sim2real F,T}` 3-seed replication.

### Keep / Fix / Scrap Consensus Matrix

| Component | Consensus (5/5 unless noted) | Action |
|---|---|---|
| 24-slot stable Tower Pointer | Keep (5/5) | Best V5 addition; fix `>24` `u8::MAX` overflow (`tower_by_slot` vs `obs.rs`). |
| `oracle_ptr` (K=128 interface) | Keep interface, fix generator (5/5) | Average `≥8–12` Ace phases, keep 3 explicit Dart role channels (no `max`-pool), enforce `min_dist_px`, add diversity + human spots + disk cache. |
| `resunet_micro` | Scrap / shelve (5/5) | `0.8%` WR, `3.2×` slower, lacks path/bloon/footprint/4 px inputs; revisit only if `oracle_ptr` hits a verified ceiling. |
| `Reserve*` Purchase Intents | Scrap / disable now (5/5) | `83.4–96.0%` cancelled (`81,643 → 22` `PlaceFarm`), free `Wait1` entropy sink. *(Opus/Fable: if ever restored, pick target+site once, escrow, auto-buy, cancel only on interrupt.)* |
| `Wait(1/4/12)` | Fix (5/5) | Remove `inc_grew` wake under `sim2real`; track spawned-send groups instead of `max_sent_id` (popped children currently wake `Wait`). |
| `counterfactual_search.py` | Freeze / pause as loss (5/5) | Keep fork infra as offline diagnostic (`R ≥ 64` paired); fix opponent/CRN/`v_mix`/fixed-tick horizon before ever using as a loss. |
| `distill_v5.py` | Pause league merge (5/5) | Nothing strong to merge yet; repurpose for BC/DAgger cloning only (fix `forbid_farm`, save `strategy_z`, eval `:farm`/`:rush`). |
| `z`-conditioning | Scrap for now (5/5) | Constant run label with no target; revisit only once two distinct strong strategies exist. |
| Fork archive v2 data | Scrap data, keep format (5/5) | Only `89 / 3,697` unique inner states, `0` neural, `0` R29–35, `17.6%` NIV/HFI cross-loadout contamination. |
| `v4` vs `V5` primary | Split (3 vs 2) | Gemini (Pro Next + Neon + Carbon): BC → fixed V5; Claude (Fable + Opus): `v4` `sepgru/bce` primary, V5 gated challenger. |

---

## 4. Round-1 Checklist & Top New P0 Bugs in `b57c551`

### Top P0 Bugs Blocking Valid Results Right Now

1. **`--forbid-farm` train-only leak (`rl/train_v5.py:1676,1808,1929`):** Masks `(4, 21)` only during training (leaving untrained logits near `0.0`), never saved or enforced in `eval_v5_scoreboard.py`, PFSP opponents, search (`force_macro_probe=True`), or `distill_v5.py`. Explains why `rush_exploiter` had `0` train farms yet placed `4,566` Farms in eval (`95.8%` GM / `97.0%` Greedy, `0%` WR). Also default eval/search `z` to checkpoint's `strategy_z` instead of OOD `(0,0,0,0)`.
2. **Fork-archive collapse & cross-loadout contamination (`scripts/build_fork_archive.py`, `crates/btdb-py/src/lib.rs:919-934,6659`):** `offside_r1_35_v2.btdbarch` has `3,464` unique raw `EnvSnapshot`s (different `rng_state`) but only `89 / 3,697` unique inner `MatchStateSnapshot`s (`97.6%` dupes), `0` neural, `0` in R29–35 (`max_tick = 11,070`), `15/35` missing rounds, and `652` (`17.6%`) NIV/HFI boards injected into DFA self-play slots. *(Note: `max_ticks` should also count elapsed ticks since fork rather than absolute `state.tick`, and `EnvSnapshot` should serialize `v5_mdp`, `opponent`, and `sim_hash`.)*
3. **Purchase Intents `Reserve` → `Cancel` entropy sink (`crates/btdb-sim/src/v5_mdp.rs:509,547-592,670,829-873,924-935`):** Both `Reserve*` and `CancelReserve` emit `Noop` with `wait_rem = 1` and zero cooldown; `saving_active` masks all 23 sends while leaving `PlaceDart`/`PlaceAce` and their upgrades legal; `ReservePlace` wakes instead of auto-buying. Result: `222,831 / 238,188` (`93.6%`) cancelled (`main_agent`).
4. **New `v2026.2` off-screen Ace muting regression & `4-2` Jugg `2×` gap (`crates/btdb-sim/src/state.rs:1437-1440,2186-2189,5469-5587`, `calibrate_sandbox_parity.rs:966`):** `fire_monkey_ace` returns 0 darts when `plane_x/y ∉ [0,480]×[0,640]` (incl. Neva-Miss), crashing `ace_under_w` Circle `-25.2%` from Live `737 →` Sim `551`, inverting `Circle > Fig8` into `Fig8 > Circle`; Spectre still fires off-pitch then gets deleted 1 tick later. `4-2` Jugg remains `~0.42×` live pops (`151/358`, inverting Live `#1` `(336,454)`) and `TARGET_BLOON_RADIUS_SCALE = 0.45` is applied only in `select_target` (swept hits stay `1.0×`, extrapolated to MOABs from one `n=1` Dart pair).
5. **Static `payoff_json` freeze + `run_critic_audit.py` leakage:** `train_v5.py:1569` permanently overrides live `league_wins`/`league_games` with frozen `payoff_json` (unmatched `*_latest.pt → 0.05`; nash solves once at startup; `~94%` vs `rush` once `rush=100%`). `run_critic_audit.py` reuses the same `R=20` rollouts for `ΔA_GAE` and `ΔP(win)`.
6. **Semi-MDP wake & obs contract defects:** `inc_grew` (`v5_mdp.rs:1028`) wakes on unspawned queued sends (leaking hidden info under `sim2real`); `new_sent_spawned` (`L1031`) triggers on popped sent child IDs; `sim2real` zeroes opponent Ace `plane_y` (`+10`, overloaded with `bank_norm`); `capability_tags()` collapses 5/7 bits to `count_ones() * 0.2`; cross-boundary sleep drops terminal `±10` in self-play and discards `v5_mdp[1].pending_rew`; `dual_sp=False` slices `z_learner[:n_sp]` (`train_v5.py:1932`); `restore_env` omits `reset_opponent` (`lib.rs:2274-2318`); `train_spatial.py:2312` `has_league` omits `or cycle_updates > 0`.

### Round-1 Sim/Bot Checklist Summary (27 Items: 3 Fixed, 10 Partial, 14 Open)

- **Fixed cleanly:** `r = 8.0` clearance & OOB bounds (`map.rs:2139`); eco floor `0.0` + BIA `+80`/rd (`state.rs:762,2766` — verify `80` vs live v6.24 HUD, and fix `x-3 → x-4` same-round payout at `L653-656`); stable 24-slot `slot_to_vec_idx` (`state.rs:207-236`).
- **Partial (still need small follow-ups):** `PlaceSpikes` moved to `sent_path` (flipped the bug — `0.94` now lands at AI entrance with no AI-exit action!); Sharp-vs-Lead break (added, but bitmask order not ray-`t` order); MOAB soak fixed (`bloon.rs:516`), `ceramic_bonus` (`+4` Jugg) still cascades; AI/Sent split (`V4=994`, `V5=1030`), 14 non-DFA opponent towers still `(0,0,0)`; `effective_red_speed` fixed Offside (`0.907×`), distorts truncated maps (`0.457×–0.473×`); V4 `ToggleDartTarget` now traps `4-2` Jugg in `Strong ↔ First` (never back to `Last`).
- **Still open (untouched):** `either_cleared` unilateral anti-stall (`state.rs:2732`); GM v8 Lead `SetTarget(Strong)` fallthrough wiped by `actions.clear()` (`bots.rs:2976 → 3239 → 600`); stateless `expert_greedy_spatial_actions` (`lib.rs:4976`); drill `total_invested` (`1050 / 2720`); `max_ticks` truncation mapped to `done=1`; R44 freeplay cliff; missing sends; `run_spatial_offside.py` (still FIFO-6 / subprocess restarts).

---

## 5. Recommended Next Sprint (Gated — Stop at First Failed Gate)

1. **Gate 0 — Freeze Physics & Fix Small Contracts (≤1 day):**
   - Run `n ≥ 3–5` live Sandbox checks on `4-2` Jugg cooldown/speed (`2×` gap), off-pitch Ace inward firing, GZ vs MOAB soak, and 1 blimp range check. Remove the off-pitch `fire_monkey_ace` mute (`state.rs:5581`) and clamp `ceramic_bonus` leftover (`bloon.rs:516`). Fix `x-3 → x-4` BIA (`state.rs:653`), add `PlaceSpikesAiExit`, fix GM v8 `return;` (`bots.rs:2981`), fix `either_cleared` (verify against live), hash `towers.extra` in `sim_hash`, and hard-reject hash mismatches on load.
   - Fix `--forbid-farm` & `strategy_z` checkpoint persistence (enforce in eval/PFSP/distill), `sim2real` opp-Ace `plane_y`, `train_spatial.py:2312` `has_league`, `payoff_json` live-WR override, `inc_grew` / `new_sent_spawned`, `restore_env` `reset_opponent`, and `run_critic_audit.py` split-half `R` + R10–R12 stratification + `v_at_h` pad. Disable `Reserve*` (`18–23`), `counterfactual_search`, `z`, and `fork_prob=0`.
   - Always save full CLI + stdout `.log`, seed `VecOffsideEnv`, use bootstrapped Nash CIs, and check the `11 pp` P0/P1 seat skew.
2. **Gate 1 — Replicate Step 0 & Unbundle Critic on Frozen `v2026.2` (~1.5 GPU-hrs):**
   - Run `{detlin, sepgru} × {mse, bce} × {sim2real F, T}` at `λ=0.95`, 3 seeds (`24 × 3.5 min`). Pass: `sepgru/bce/sim2real=T` hits `≥90%` vs ProFarm in `3/3` seeds and `DFA-4 ≥ 50%`. Also run `cell_c` vs `v2_c16` and `v3_latest` H2H directly.
3. **Gate 2 — Settle Farm-vs-Rush on Fast `v4` (2–6 GPU-hrs):**
   - Same `sepgru/bce/sim2real=T` recipe against `{4 DFA bots + frozen v2_c16 + frozen C31}` using online PFSP (never frozen `payoff_json`). Pass: `≥85–90%` vs *every* DFA bot, `≥55–60%` H2H vs both frozen rushers, `Farm% ≥ 85%`, `N=400`, 3 seeds. If a farming policy cannot clear this, rush dominates this sim and defense calibration (not RL) is the blocker.
4. **Gate 3 — Promote V5 Only After Zero-RL Cloning & Fair A/B:**
   - Build stateful V5 BC/DAgger labeling (cloning Gate 2 `v4` policy or fixed stateful bots into `V5-min`: 24-slot pointer + fixed `oracle_ptr`, `Wait1` first, no `Reserve*` / `z` / search / forks). Pass: `≥90–95%` vs ProFarm at zero RL, then `V5+BC` beats `v4+BC` on DFA-4 across 3 seeds on equal steps/wall-clock (`≤3×` v4 wall-clock via porting `build_awake_packed_plan` to Rust). Only after this, rebuild a deduplicated `R1–R35` DFA-only archive (`≥2,000–5,000` unique inner states, `≥15%` neural) and anchored exploiter loop (no FIFO-6, adding `counterfactual_search` only if plain PPO plateaus).

**Stop doing:** 166k-line multi-variable commits; scratch-RL V5 runs without BC; reporting 10-bot pooled WR as DFA progress; comparing across `sim_hash` epochs; running `n=1` seed / `46 min` league experiments without stdout logs; optimizing V5 throughput before Gate 3 proves V5 wins.

---

## 6. All-Maps & `btdb_live` Readiness (~15%)

- Hold both until Gate 2 passes (zero deployable checkpoints exist today: `cell_c` used `sim2real=False`, and V5 has no live runner).
- Two quick `btdb_live` fixes worth doing now: `btdb_live/bloon_tracker.py:94` still uses `94.77 px/s` vs sim's `85.99` (`10.2% / ~8.8 px/s` drift), and `btdb_live/config.py:155-159` still has `15` `BLOON_NAMES` (incl. `"Ddt"`) vs Rust's `14`. After Gate 2, replay the agent's R1–R12 opening against natural rounds in live Sandbox as the cheapest sim-to-real check.
- Deferred multi-map blockers: inspect the truncated-polyline `effective_red_speed` outliers (`interchange 0.457×`, `roadblock 0.473× / 40.09 s sent_rbs`); replace `(0,0,0)` non-DFA tower encodings and collapsed `capability_tags()` popcount; add water masks/candidates (`55/66` maps have water) and disk-cached oracle tables; remove hardcoded `480×640` / raw `(x_norm, y_norm)` features.

### Underlying Round-2 Reports

- Neutral delta dossier (267 lines): `factual_dossier_r2.md`
- Pro Next + Neon Next joint synthesis & debate: `08_swarm_synthesis_r2.md`
- Swarm specialist reports: `01_history_r2.md`, `02_sim_r2.md`, `03_neon_v5_mdp_oracle.md`, `04_rl_trainer_r2.md`, `05_neon_rl_search.md`, `06_neon_experiments_eval.md`, `07_bots_league_r2.md` [cut off]
