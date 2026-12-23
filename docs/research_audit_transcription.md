# btdneryx Research Audit & Future Direction (Multi-Model Synthesis)

*Transcribed from `6436.jpg`–`6443.jpg` in logical document order by the Gemini Helium (Medium) subagent.*

Independent review of `cneryx/btdneryx` (commit `9e26aab`) across four model groups, weighted ~80% on cracking superhuman DFA on Offside and ~20% on future-proofing all 66 maps:

- **Gemini Pro Next Swarm (6 specialists + fact-checker/verifier + debate):** full forensic audit across project history, `rl/train_spatial.py`, `crates/btdb-sim`, bots/league, multi-map, and `btdb_live`.
- **Gemini 4 Carbon (1Q) (3 unswarmed cold-start analysts):** Offside RL trainer audit, all-maps architecture, and BTDB1 domain/sim2real fidelity.
- **Claude Fable 5.2 (High) (unswarmed):** independent critique from verified neutral dossier + targeted code reads.
- **Claude Opus 5.6 (High) (unswarmed):** independent critique from verified neutral dossier + targeted code reads.

---

## 1. Executive Verdict

The systems engineering is frontier-grade; compute is not your bottleneck. Running a calibrated Rust simulator at `620k–1.4M` SPS on a single RTX 5070 yields ~500–575 game-years/day (same order of magnitude as OpenAI Five).

Why checkpoints still plateau on positioning, upgrade efficiency, and R20–R35+: All four model groups unanimously conclude that terminal-reward recurrent PPO over 76,800 2px actions at 3.33 Hz will not reach superhuman R1–R35 DFA even if every code bug is fixed. You are fighting four stacked walls at once:

1. **Credit assignment is blind past ~6 seconds:** `γ = 0.9997, λ = 0.95` gives a GAE horizon of `1 / (1 - γλ) ≈ 20` steps (`6.0 s`, half-life `4.0 s`), while a `2-0` Plantation pays back in `~110 s` (`~380` steps, `(γλ)^380 ≈ 10⁻⁹`). All long-range credit must flow through `V(s)`, which in v3 is a 385-parameter linear layer on a detached BC-only trunk (`--vf-detach-trunk`) seeing tower positions only as raw BF16 `(x/W, y/H)` floats.
2. **The MDP cannot express saving or per-tower micro:** Holding `$450 → $1,100` for Farm #1 takes ~60 consecutive Noops (`0.9^60 ≈ 0.2%`, matching v3's logged `69/30,705 = 0.22%` Farm affordability), softmax PG cannot revive an absorbing dead logit (`PlFarm = -8.50`), and `pick_upgrade_target` / cheapest-first `SellFarm` / `ToggleDartTarget` (`path1 < 4`) make exact tower crosspathing and Juggernaut targeting literally unexpressible.
3. **2px placement via RL is mathematically SNR-starved:** `fine_head` receives zero sub-pixel geometry or neighbor footprints, BF16 coords already quantize to `~1.9–2.5 px`, and a `0.05–0.5 pp` WR shift needs `~10⁵–10⁷` samples per decision context. Across every v4 lineage, `entF` drifted *up* (`0.62 → 1.98` in v3; `2.54–3.14` in v2).
4. **R10–R18 farmless aggro dominates the current sim & bot pool:** Every scripted bot dies by R9–R18 to 0-Farm aggro (`v2 C16: 240/240`), v3 averages R11.8 (`0%` vs Greedy/ProFarm/FAO), and the training map (`data/maps/offside.toml`) is 11.3% shorter (`1,231 px`, reversed `sent_path`) than `data/offside.toml` (`1,387 px`, same path), breaking spikes, bloon histograms, and rush balance simultaneously.

---

## 2. What Each Model Thinks (Agreements & Sharpest Disagreements)

### Cross-Model Comparison Matrix

| Question | Pro Next Swarm (6 agents) | Gemini 4 Carbon (1Q) (3 agents) | Claude Fable 5.2 (High) | Claude Opus 5.6 (High) |
|---|---|---|---|---|
| **Will fixing code/sim bugs alone unlock superhuman R1–R35 PPO?** | No (5/5). Falsified by Canary 512 (bug-free `train_ppo.py`, still locked at R11 / 0 Farms across 90 cycles). | No. Structural obs, action, horizon, and opponent walls remain. | No. Estimator SNR, absorbing dead logits, state coverage, and non-transitivity cap pure PPO. | No (~5% chance). Rises to ~35–45% with MDP/critic overhaul, ~60–70% with sim counterfactuals. |
| **Placement paradigm (replacing blind 64-way 2px `fine_head`)** | Dynamic `40×30` ResUNet + geometry-aware `4×4` (4px) head (split on deterministic Farm packer). | Dynamic `30×40` U-Net + geometry-aware `8×8` micro-patch conv (for flush Farm packing). | Offline brute-force placement oracle (~30s on 12 threads) → pointer over 64–128 candidate sites + local sim snap. Drop `fine_head` from RL. | Offline geometry oracle (~1 min/role) → features + placement prior; RL picks from top ~16–32 diverse [occluded]...re/drop `fine_head`. |
| **Use `#[derive(Clone)]` `MatchState` for search / counterfactuals?** | No (stay pure model-free PPO). Online MCTS hurts throughput and fails before `V(s)` is accurate. | Yes (15s Gumbel counterfactual rollouts) on 2–5% of macro/placement decisions via Rust batch clones. | Yes (macro-only Gumbel top-k forked rollouts) on ~40 key decisions/game (1–3 rounds + critic, ~12M searched decisions/day). | Yes (paired common-seed counterfactual Q) at purchases/sells/sends/abilities (~30k decisions/GPU-hr). Explicitly skip MuZero. |
| **How to fix saving / Farm macro (0.22% affordability)** | `λ=0.985–0.99`, separate privileged critic, multi-teacher DAgger-KL → decaying reverse KL, Macro-Defend exploiter. | Interruptible `Wait(1, 4, 12)` (`γ^{Δt}`), HL-Gauss distributional critic, paired Go-Explore forks, Rush+Macro exploiters. | Purchase-intent actions ("next buy = X"), event-driven time + `Wait(k)`, strategy conditioning (AlphaStar-style), roll-in archive. | Purchase-intent actions ("reserve for X", cancellable), `γ = 1.0` BCE win-prob critic, `λ = 0.995`, strategy conditioning; test if Farms are even optimal in sim! |
| **Sync PPO `log_mu` bug (`--no-async-ppo` + `explore_eps`)** | P0 bug (corrupts `old_logp`, attenuates rare hits, clips losses to 0). | P0 bug (one-way positive ratchet on bad actions like `SellF`). | Downgraded (`π/μ` is valid first-order IS; real damage is `eps=0.005` randomly selling Farms ~10×/game and taxing critic). | Downgraded (mild optimism bias; behavioural tax on long games is the bigger cost). |
| **First diagnostic to run before changing architecture** | Phase 0 hard sim gate (`offside.toml`, Lead pierce, GZ cascade, `PlaceSpikes`, AI/Sent split) + Phase 1 trainer fixes. | Fix Tier-1 bugs (Sync IS, split bloon hist, `pick_upgrade_target` BRF tie-break, `bc_kl` `hx_bc`, persistent loop). | Critic Audit: fork `10⁴` Dart placements with common seeds; correlate true `ΔP(win)` vs critic `ΔV` and GAE advantage. | ProFarm 2×2 Diagnostic (5 GPU-hrs): start from 56.2% BC vs ProFarm only (`λ ∈ {0.95, 0.995} × critic {detached, separate}`): must stay >50% and pass 80%. |

*(Note: In `6437.jpg`, a hover tooltip occluded a few characters in Opus's cell of row 2.)*

### Distinct Takeaways From Each Model

- **Pro Next Swarm** contributed the deepest historical falsification and sharpest low-level trainer forensics: proved `Canary 512` refutes "just fix `train_spatial.py` bugs", found the `50×–250×` `ent_c_opt` rare-tower entropy blowup (`rl/train_spatial.py:2850-2856`), dead `sp_ent` decay (`scripts/run_spatial_offside.py:58,126`), GM v8's Lead `SetTarget(Strong)` fallthrough wipe (`bots.rs:2971-2978 -> 3234`), Sharp-dart Lead pierce-through (`state.rs:1650,1785`), unbounded MOAB/GZ leftover damage cascade (`bloon.rs:503-513,628-660`), and `btdb_live` R12+ send mis-indexing.
- **Gemini 4 Carbon (1Q)** nailed three concrete domain & sim-mechanics landmines nobody else caught: `either_cleared` unilateral anti-stall (`state.rs:2526-2549`), missing BIA `+$45–50` end-of-round eco + indestructible `250.0` eco floor (`state.rs:641`), `pick_upgrade_target`'s last-element tie-break locking out `4-0 -> 4-2` BRF whenever newer `2-0` Farms exist (`btdb-py/src/lib.rs:170-192`), the phase-locked 6-update cohort oscillation caused by 200-update subprocess restarts (`logs/current_run.json` win: `93% -> 21%`), and Offside's `btdb_live` bloon tracker dropping 86% of sent rushes.
- **Claude Fable 5.2 (High)** delivered the cleanest quantitative SNR/estimator critique: showed `vf` RMSE `1.06–1.47` (`±10` scale) = `5–7 pp` win-prob surprise every 6 s vs `0.2` units for a `1 pp` placement (`SNR ≤ 0.19`), derived `~10⁷` samples per decision context for 2px fine RL, spotted BF16 coordinate quantization (`~1.9–2.5 px`), proposed the 30-second brute-force placement oracle + `10⁴`-fork Critic Audit, and called out the process problem (judging 40-minute / 20-cycle runs on `n=24` evals with `±20%` CI while changing sim, model, and loss together).
- **Claude Opus 5.6 (High)** brought the sharpest MDP, game-theory, and experimental-design insights: showed `γ = 0.9997` mathematically biases toward rushing (certain R30 win = `85.4%` R12 win → use `γ = 1.0`), decoded `|pg| ≤ 0.0004` as an artifact of advantage centering (and earlier `|pg|=0.39` as `3.9σ` critic miscalibration around placements), proposed Purchase Intents ("reserve for X"), designed the 5 GPU-hour ProFarm 2×2 diagnostic gate, and challenged the premise itself: *don't assume Farms are optimal in the current sim — settle it with a Farm-committed exploiter + search after fixing Offside's length.*

---

## 3. Verified Code, Math & Simulator Bugs (Ranked by Damage)

All citations directly verified against `scratch/btdneryx` HEAD:

### P0 — Actively Corrupting Training, Evaluation, or Strategy Right Now

1. **Two contradictory Offside map files (`data/offside.toml` vs `data/maps/offside.toml`):** Rust tests load `data/offside.toml` (`1,387.1 px`, `14.64 s` RBS, `same_paths = true`), whereas v4 training loads `data/maps/offside.toml` (`1,231.4 px`, `12.99 s` RBS despite `target_rbs = 14.32`, `sent_path = reverse(ai_path)`). Training bloons cross 11.3% faster (buffing rushes) and reverse `sent_path` breaks three systems downstream:
   - **Bloon histogram aliasing (`crates/btdb-sim/src/obs.rs:124-150`):** `write_player_bloon_hist` buckets natural AI and sent bloons into the *same* 16 progress buckets with no `is_sent` channel — bucket `k` simultaneously means AI at `k` and Sent at `15 - k` (~300 px apart on opposite halves of Offside).
   - **Inverted spikes (`crates/btdb-sim/src/state.rs:713-714`):** `Action::PlaceSpikes(0.94)` samples `ai_path` only, placing "exit spikes" at `sent_frac = 0.06` (the sent-rush spawn entrance).
   - **Blind spatial grid (`crates/btdb-sim/src/map.rs:1805`):** `compute_spatial_grid` computes coverage/distance on `ai_paths` only.
2. **Detached 385-param linear critic (`rl/train_spatial.py:234, 2863-2871, 1642`):** `--vf-detach-trunk` restricts value learning to `Linear(384 -> 1)` on actor/BC-only features (and BC warmup discards `vf_loss` completely), with unclipped MSE on `±10` targets.
3. **Mid-episode PFSP opponent lobotomy (`rl/train_spatial.py:2638-2641, 3240`; `scripts/run_spatial_offside.py:35-43`):** `--pfsp-switch-every 1` hot-swaps frozen opponent weights and zeroes `h_pfsp` every `128` steps (`38.4 s`) mid-match, credits the entire game to whichever snapshot held the last tick, resets stats every 200-update subprocess, and FIFO-deletes league history beyond 6 files (~12–18 min memory).
4. **Destructive uniform `type_explore_eps = 0.005` + Sync PPO `log_mu` mismatch (`rl/train_spatial.py:454-482, 2031-2055, 3144-3145`):** Over a 2,000-step R30 game, `ε = 0.005` injects ~10 uniformly random legal type actions (randomly executing `SellFarm`, `SellDart`, boosts, spikes — taxing long-horizon Farm lines in the critic!). Under `--no-async-ppo`, `do_vtrace_ref=False` while `old_logp` stores `log_mu` instead of `log_pi`.
5. **Corrupted `bc_ref_model` hidden state + `50×–250×` `ent_c_opt` blowup (`rl/train_spatial.py:2850-2856, 2876-2888`):** `bc_ref_model` receives the *learner's* drifted `h_in` instead of its own `hx_bc` (type head only, non-annealing forward KL). Meanwhile `ent_c_opt` gives rare Farm/Ace towers `1/3` entropy weight while `pg_raw_c.mean()` dilutes their PG by `N_k / N_place`, flattening learned placement distributions (`entC 2.42 -> 3.78`). Also `sp_ent` decay is overridden by constant `--spatial-ent-coef 0.00008` (`run_spatial_offside.py:58,126`), `--target-kl` is dead code at `--ppo-epochs 1` (L2905), and 200-update subprocess restarts create a phase-locked 6-update cohort wave (`logs/current_run.json`) and censor R25+ games.
6. **Untargeted tower actions & `swap_remove` slot shuffling (`crates/btdb-py/src/lib.rs:194-217, 373-391`; `state.rs:540`):**
   - `pick_upgrade_target` uses `.max_by_key(tier)` (last-element tie-break), locking a `4-0` BRF out of `4-2` Valuable Bananas whenever any newer `2-0` Farm exists, and inverting Dart crosspaths.
   - `ToggleDartTarget` filters `path1 < 4` (permanently banning `4-0` Juggernauts from `Strong` vs Leads, and hiding Dart #2); `SellFarm` always sells cheapest-first.
   - `p.towers.swap_remove(t_idx)` shuffles unordered tower slots across `enc`'s flat `Linear(802, 512)`.

### P1 — Simulator, Bot Teacher, Drill & Sim2Real Distortions

- **Physics distortions to validate against live captures:** Sharp darts pierce through Leads losing 1 pierce instead of breaking (`state.rs:1650,1785`); unbounded MOAB/Ceramic-bonus leftover damage cascades through child layers (`bloon.rs:503-513,628-660` — 1 GZ deletes a MOAB + all 4 Ceramics); `either_cleared` unilateral anti-stall (`state.rs:2526-2549`); missing BIA `+$45–50` eco/round + `250.0` eco floor (`state.rs:641`); `map.rs:2063` empirical clearance uses `footprint_radius = 12.0` vs Dart `r=8.0` (`4 px` overhang error for Farm/Ace); R44 freeplay cliff (`config.rs:903`: 41 ZOMGs + 42 BFBs); missing R15 Ceramics / cheap Camo sends (`data/sends.toml`).
- **Broken BC teacher & synthetic drills:** `expert_greedy_spatial_actions` (`lib.rs:4196-4203`) re-instantiates stateless bots every step; GM v8's Lead `SetTarget(Strong)` (`bots.rs:2971-2978`) is wiped by fallthrough `actions.clear()`; `reset_at_round` drills (`state.rs:301-408`) have wrong `total_invested` (`1050` vs `1235`, `2720` vs `3160`), `0` Lead pop on R11, `0` GZ/SMFC/BRFs on R21 (`$24.4k` sell-out cash), `time_s = 0`, and seed DFA boards onto non-DFA Meta bots.
- **Omniscient v4 training & `btdb_live` parity:** v4 trains with `"sim2real": False` (`train_spatial.py:2199` — exposes `opp.cash/eco/banks/ability_ready`) at `3.33 Hz` (`fs=6`) vs live `4.0 Hz` (`fs=5`), all 14 non-DFA opponent towers encode as `[0,0,0]` (`obs.rs:185-190`; `capability_tags()` unused), and `btdb_live` has no v4 loader, broken R12+ send buttons (`executor.py:425-445`), and drops Offside reversed sent rushes (`bloon_tracker.py:375`).

---

## 4. Prioritized Roadmap to Superhuman Offside DFA (~80% Focus)

### Step 0 — Truth, Measurement & Sim Gate (1–2 Days; Zero New Architectures Yet)

1. **Reconcile Offside & freeze a sim hash:** Verify live capture length/direction (`1,387` vs `1,231 px`, same vs reversed `sent_path`), keep *one* canonical `offside.toml` used by both tests and training, and verify Sharp-vs-Lead, MOAB overkill soak, `either_cleared` stall, BIA eco, `0` eco floor, `PlaceSpikes` on sent exit, and `r = 8.0` clearance. Hash the sim; never compare checkpoints across hashes.
2. **Fix the scoreboard:** Replace `n=24` (`±20%` CI) with `n ≥ 400–1,000` evals (takes seconds at `650k` SPS), Wilson CIs, a frozen population payoff matrix, and an exploitability probe (fixed-budget fresh exploiter against each candidate).
3. **Run two decisive diagnostics (before any big rewrite):**
   - **ProFarm 2×2 Gate (Opus, ~5 GPU-hrs):** Start from the `56.2%` BC checkpoint vs ProFarm only, testing `λ ∈ {0.95, 0.995} × {detached linear critic, separate privileged GRU critic}` (`γ = 1.0`, BCE win-prob, bugs fixed). Must never dip below `50%` and must exceed `80%` (today RL collapses it to `0.0%` in 1 cycle).
   - **Forked Critic Audit (Fable, ~1 hr):** Add snapshot/restore to `btdb-py` (`MatchState` is already `Clone`), fork `10⁴` Dart placement states with common seeds, and correlate true `ΔP(win)` against critic `ΔV` and GAE advantage.
4. **Build the Offline Placement Oracle (Fable/Opus, ~30–60 s/role on 12 threads):** Exhaustively score all legal `(x, y)` spots per tower/upgrade role against natural rounds + standard rushes to measure how far checkpoints are from optimal geometry and produce features + candidate priors.

### Step 1 — Fix the Trainer & Reformulate the Offside MDP (Highest Expected Leverage)

1. **Separate Privileged Critic + Long Horizon:**
   - Dedicated critic network seeing full ground-truth state (`opp.cash/eco/timers/queue`, tower coverage features), trained with BCE or HL-Gauss categorical win-probability loss on `±1` terminal reward, `γ = 1.0` (or `0.9999`), `λ = 0.99–0.995`, plus auxiliary targets (lives lost next 30 s, round reached, future income), pretrained during BC. Keep Actor on `--sim2real` observable inputs.
2. **Fix Action Expressiveness (Kills `pick_upgrade_target`, `0.22%` Affordability, and `2.1 s` GZ Lag):**
   - Entity Encoder + 24-slot Tower Pointer Head for `UpgradeP1/P2`, `Sell`, `SetTarget(First/Last/Strong/Close)` (including `4-0` Juggs & Dart #2), `SetAcePath`, `Ability`, `CollectBank` — removes `swap_remove` scrambling and all upgrade/sell lockouts.
   - **Purchase Intents ("reserve for X", cancellable):** Allow choosing an unaffordable macro buy (Farm, Republic, BRF, ODS, SMFC, GZ) as a committed reserve while keeping defensive actions legal — collapses ~60 fragile Noops into one decision.
   - **Event-Driven / Interruptible `Wait(k)` (`γ^{Δt}`):** Step `1 / 4 / 12` ticks with instant wake on rush, leak, round change, or affordability threshold, shrinking R35 games from ~3,000 steps to ~300–500 decisions while allowing `4–5 Hz` (or factored `(tower, send/boost)` / multi-action micro bursts) during combat.
3. **Fix Observation & Spatial Representation:**
   - Split AI vs. Sent bloon histograms (adding Lead, `boosted`, `incoming_sends` queue, continuous boost/SMFC/ability timers, Ace velocity `(dx, dy)`, `capability_tags()` for opponent towers).
   - Drop the blind 64-way 2px `fine_head` from RL. Two strong options to A/B cheaply:
     - *(Option A — Fable/Opus):* Pointer over 64–128 oracle-generated candidate sites per role with dynamic residual coverage + neighbor-overlap features + deterministic local sim snap.
     - *(Option B — Pro Next/Carbon):* Dynamic `40×30` 2D ResUNet (static terrain + AI/Sent paths + live tower footprints & bloon density) + geometry-aware `4×4` (`4px`) sub-pixel head (or deterministic tightest-pack snapper for Farms).
4. **Fix Trainer Mechanics:** Remove uniform `type_explore_eps` on sells/boosts/spikes; fix per-env whole-episode PFSP (zero mid-game `hp.zero_()` ); fix `bc_ref_model` dedicated `hx_bc` + annealing reverse KL `→ 0`; run persistent multi-cycle process (no 200-upd env resets or LR sawtooth); `AdamW` + cosine LR + minibatch KL stop.

### Step 2 — Exploit the Cloneable Rust Sim as Teacher (Breaks the 0-Farm & Credit Walls)

1. **Replace Synthetic Drills with a Roll-In / Replay-Forked State Archive:** Sample 25–40% of starts from real self-play/bot/exploiter `MatchState` snapshots stratified across R1–R35 (rebuilding GRU state via ~3–10 s pre-roll burn-in), favoring states with critic win-prob in `20–80%`.
2. **Paired Counterfactual Rollout Search (Macro Decisions Only):** On the ~30–50 consequential macro/placement/send/ability decisions per game, sample `K = 8–16` candidates (Gumbel top-k), clone `MatchState` in Rust, roll out 1–3 rounds with common opponent seeds + critic leaf bootstrap, and train the policy via cross-entropy toward the improved target. Directly cures both dead absorbing logits (`π(a)·A(a) = 0`) and high terminal variance without needing MuZero.
3. **Real AlphaStar-Style League + Distillation Merge:**
   - Maintain Main Agent + Rush/Tempo Exploiter + Farm/Macro-Defend Exploiter + permanent payoff-matrix Hall of Fame (kill FIFO-6).
   - Add AlphaStar strategy conditioning (rush / Farm-heavy / late-game z-code) so Farm lines stay alive without manual logit hacks, and merge specialists via `rl/distill_teachers.py` (already proven to merge specialists in 2.5 min).
   - **Settle the Farm question scientifically:** Pit a search-backed Farm-committed exploiter against the strongest rusher on the *verified* Offside map.

### Stop Doing (Unanimous Across Models)

- Hand-editing action logits (`PlFarm +3.0`, `UpA0 +4.5`, `PlAce -1.8`), row neutralization, and surgical resets.
- Learning `2px` sub-pixel offsets from terminal-reward RL (`76,800` spots).
- `--vf-detach-trunk` with a linear critic; current foreign-`h_in` constant forward BC-KL.
- Uniform `type_explore_eps` on sells/boosts/spikes; mid-episode PFSP opponent swaps; FIFO-6 league pruning.
- Judging 40-minute runs on `n=24` evals (`±20%` CI) or treating `240/240` bot sweeps / `|pg| ≈ 0` as progress.
- Writing `GrandmasterDfaBot v9` as an Offside coordinate teacher, or optimizing raw SPS further (a 2× slower, better-formulated learner wins easily).

---

## 5. Concise All-Maps Future Direction (~20% Focus)

The good news: almost zero throwaway work is needed if you build Offside DFA with map-agnostic interfaces now.

- **Carries straight from Offside to all 66 maps:** Entity Transformer + Tower Pointer, Purchase Intents, event-driven `Wait(k)`, AI/Sent split observations, offline Placement Oracle / dynamic `40×30` spatial features, Replay-Forked state archive, Paired Counterfactual Rollouts, Privileged Critic + `--sim2real` Actor, Payoff-Matrix League + Distillation.
- **Offside-only traps to avoid baking in:**
  1. Hard-coded Offside coordinates in teachers/drills and high-frequency absolute `(x, y)` Fourier features.
  2. Hard-wired 3-tower flags (`is_dart/is_farm/is_ace`) and 45 enumerated DFA verbs (use tower-stat embeddings + `capability_tags()` + generic `verb × entity × path` heads so 17–22 towers drop right in).
  3. `ai_path`-only spatial coverage & spikes (50/66 maps have distinct/reversed/split `sent_paths`).
  4. Land-only `SpatialGrid` (Offside has the *highest* land fraction at `62.2%`; 55/66 maps have water, and maps like `shipwreck` / `in_ruins` have `6.4%` land / `1.0%` Farm area).
- **Clean staging:** Pass the Offside exploiter + live human benchmark first → widen to ~8 topologically diverse DFA maps (holding out 2–3 unseen maps to verify zero-shot generalization) → all 66 maps (fixing the 4 truncated tunnel maps & `TERRAIN_BLOCKED` LoS) → multi-loadout drafting.

### Underlying Detailed Reports (Scratch Archive)

- Neutral fact-checked dossier: `factual_dossier.md`
- Pro Next Swarm consensus & debate: `06_pronext_swarm_synthesis.md`
- Pro Next specialist deep dives: `01_history_and_experiments.md`, `02_rl_trainer_and_arch.md`, `03_sim_obs_action.md`, `04_bots_curriculum_league.md`, `05_multimap_and_sim2real.md`
- Claude Fable 5.2 (High) full report: `btdneryx_critique_fable.md`
