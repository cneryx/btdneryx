Call: Do not launch another long training run until the 5 blocking bugs below are fixed. Phase 3C proved V5 can beat a fixed mature V4 pool (`96.94%`), so keep V5 as the main track (with V4 sparring and exploiters) unless you want faster iteration on V4 for the rush-basin probe (see Open Call). Keep BC/DAgger, `bc_kl`, residual-RL wrappers, and `baked_W` (benchmark-only) out of training.

## Status (`4454785 -> 26ad295`)

Internal scorecard arithmetic, `sim_hash` (`f2720781...`), 79 SHA-256 paths, `0` NaN/Inf, and `py_compile` (`35/35` unique changed `.py` files) all check out. Core Rust Semi-MDP and neural-only fork-guard plumbing is sound (`Wait12` does wake on round change, life loss, opp Bloon Boost, and new sent groups). What changed:

| Stage | Proven | Still Broken / Missing |
| --- | --- | --- |
| Phase 0 (778138f) | 125/125 R18 draws were same-tick Sent:Moab double-KOs (66/125 had a ready TB). Step 2a incumbents were 96.9-100% exploitable at R11-R14. | build_phase0_summary.py:64-76 hardcodes v2026.3 and "chip-drain" prose; 311/311 fresh R13-14 wins sent both Zebra and Regrow Rainbow. |
| Phase 2 (d74de6d..084965e) | V4 beat the old pool 99%+ and held-out R16-R28 forks 77-87% vs non-forked baselines. | Every converged exploiter still won 87.3-100% at R11-R13 (0-0-400 and 45% cross-exploiters were failed/right-censored v2026.3-init runs). UpgFarmP1 = 0.00/g, R20+ = 0.0%. Pivot fired on 1 forked cycle (n=1, 5-way confounded C3). |
| Phase 3A/3B (0c481a1, d0d729b) | v5_3b hit 94.78% 10-bot (79% of the jump was 4 in-pool farm bots flipping at U440-U500) after PlaceFarm peaked 4,538 (U340) then collapsed to 70 (U765). | Lost 92.8-99.3% at R1 vs V4 (33.0% forks). 3A was wall-clock only (+52% ticks, -21% decisions, n=1). 3B bundled 7 changes with no ablation. |
| Phase 3C (26ad295) | Adding 6 frozen V4s flipped V5 to 96.94% vs 4 mature V4s (95.5% vs baked_W, 97.65% 10-bot, 51.62% forks vs c3_t256_fork25). | All 4 V4s were in-pool (AvgR = 10.92, UpgFP1 = 0.00/g). One half-budget (42.6M) fresh V4 exploiter swept v5_3c 400-0-0 by R10-R12 (97.9% by U125) via SpacedLeads (11.45/g) + GroupedZebras (3.12/g). |

## 1. Blocking Fixes (Do Before Any More Training)

1. Fix `GroupedRainbows` parity (`data/sends.toml:309-320`, `crates/btdb-sim/src/lib.rs:3572-3573`): Verify live BTDB1 v6.24 `GroupedRainbows` count (3 vs 4), `GroupedZebras` R11 unlock, and SMFC 15s (v6.22). Current `count=4, eco_delta=0.0` contradicts sibling `RegrowRainbows`/`CamoRegrowRainbows` (`count=3, eco=3.0, +33% RBE/send: 0.342 vs 0.256 RBE/$`). Align to live values and bump `SIM_PHYSICS_VERSION` / `sim_hash` if changed. *(Note: does not explain 3C's R11 400-0-0 loss.)*
2. Mask action 45 on frozen legacy `v2026.3` checkpoints (`rl/train_spatial.py:1960-1977`): Zero-padding `45 -> 46` sets logit `0.0` (not `-inf`), so frozen legacy models fire untrained `SendGroupedRainbows` (up to `60.25%` of games). Mask `type_mask[:, orig_num_types:] = False` (or set padded bias `-1e4`) for all frozen league/eval checkpoints; init trainable warm-starts strongly negative (e.g., `-6.0`).
3. Add V5 toggle cooldowns (`crates/btdb-sim/src/v5_mdp.rs:640,657`, `crates/btdb-py/src/lib.rs:6810,6828`): SIM-06 zeroed `SetTarget` CD without adding a V5 RL-wrapper gate, so `Mic=` ate `63.5%` (`83k/131k`) of P0 awake tokens in `v5_wait1` and 22-39% in `v5_multiwait`/3B/3C. Apply the same `1.5s` target / `2.0s` Ace-path RL mask cooldowns as V4, split `SetTarget*` vs `SetAce*` logging, and move `apply_rl_toggle_cooldowns` *after* `step_with_scratch` in `step_mixed_v4_v5_into_bf16` (fixes 5-vs-6 macro-step f32 drift).
4. Add `force_wake` to `env_v4` (`crates/btdb-py/src/lib.rs`, `rl/train_v5.py:327-385,2760-2774`): `step_mixed_v4_v5_into_bf16` lacks `force_wake=is_last_step`, so sleeping `env_v4` slots bootstrap `next_val` mid-sleep and drop terminal `+/-10` / `done=1` if they end during residual sleep in the next rollout. Add `force_wake: bool` and pass `is_last_step`.
5. Disable inline Gumbel search (`--search-every 0`) until fixed (`rl/counterfactual_search.py:544,698-703,799-825`, `rl/train_v5.py:3218`): Currently (a) forward KL over 52 types with `K=8` truncated targets crushes unvisited logits, (b) hard one-hot `pl_loss` on greedy `argmax` collapsed `H(pl)` `2.33 -> 0.16`, (c) `68.75%` of `env_v5` roots run against `pol_inf` instead of the real bot/PFSP opponent (feeding foreign GRU hidden states), and (d) `R=2` noise + step-indexed (not tick-indexed) `H=64` breaks CRN. Do not re-enable without completed-Q full-mask targets, no `argmax` `pl_loss`, matched/SP-only roots, tick-indexed CRN, `R >= 8`, fixed post-reset `rnd_np`, and a separate distill optimizer.

## 2. Harness, Eval and Speed Fixes (Before Phase 3D)

1. PFSP (`rl/train_v5.py:1614-1618,1885-1886`): Lower the `0.05` floor (it froze 3C V4-PFSP at uniform `1/6` for `U190..U463`) and mix uniform post-norm. Fail closed if `--pfsp-mode nash` lacks `--payoff-json` (currently silently runs non-EMA `hard`). Stratify PFSP stats by R1 vs fork, and log per-source awake-token shares (`env_v4` got `~19%` of tokens vs `31.4%` of `L` because it steps 1 frame/iter).
2. Speed and schedule (`rl/train_v5.py:2822-2828`): Extract only forked `env_v4` indices instead of all 384 (fixes part of 3C's `2.06x` slowdown, `3.14 -> 6.49 s/upd`). Align `--updates` with `--max-wall-seconds` (3A/3B/3C all exited early with unannealed LR/entropy). Export `learners=L` and `target_steps=T*L` in run JSONs.
3. Fail-closed guards and send indices: Scope `allow_hash_mismatch=True` per checkpoint and assert `ck.get("sim2real", False)` in `run_phase3{a,b,c}_*.py` (`:794`, `:1121`, `:1216`). Verify `v4_mask_version` on load. Forward `allow_retired` in `scripts/eval_r4_metrics.py:946-948`. Fix `18..=41` -> include `45` (not `41`) in `scripts/build_v2026_4_episode_split_archive.py:559`, derive send indices from action-name lists in legacy `eval_*.py`/`btdb_live`, and fix `scripts/overnight_boosts_768.py:53`.
4. Honest evals and reproducibility: Hold out `>= 2` V4 models (`c3_t128_fork25`, `c3_post_e2_cross_t128`) and report in-pool vs held-out separately. For self-play, use 400 distinct seeds (or report `N=200`; currently runs 200 identical games twice). Keep a single disjoint seed registry (C3 and 3A overlapped 100 seeds). Lock one 200-snap fork eval manifest with episode-clustered bootstrap CIs and report net-gained `max(0, peak - init)` farms (`Max 2-0+ = 2.12/2.23` in 3B/3C is inherited snapshot state). Commit `games.jsonl.gz` and both `.btdbarch` archives; preserve `raw_harvest` on `--verify-only`.
5. Exploiter hygiene: Standardize exploiters to `85.2M` transitions, 2 inits (self + same-sim cross-basin). Discard exploiters with `< 5%` WR at U100 or `avgR < 10`; extend if still climbing sharply in the last 50 updates. Also sync `v2026.4` costs, R11 Zebra gates, and liquidity-checked farm sells into `scripts/test_dfa_feasibility.py` and re-test vs a `v2026.4` exploiter.

## 3. Diagnostic First (No Training)

- Forced-action probe on `v5_3c`: From R4-R10 states with enough cash (passing the real `opp_model`), force `UpgFarmP1`, `PlaceFarm`, an R8-R10 lead-defense buy, or the policy's own action. Roll out to terminal on paired seeds and compare true WR delta vs critic delta.
  - True delta `> 0`, critic delta `~0`: credit-assignment bottleneck (fix critic/horizon before scaling).
  - True delta `<= 0`: missing follow-up play (run the rush-lock / R5-R15 bridge below).

## 4. Phase 3D: Next V5 Cycle (`>= 2` Seeds, Search Off)

- Spars and pool: Init from `v5_3c` (or fresh after a sim-hash bump). Keep `mode=23` + `env_v4` sparring with `exp_v4_vs_v5_3c` added and `c3_t128_fork25` / `c3_post_e2_cross_t128` held out; `disable_reserve=True` or ablate `enable_reserve` for cash-arrival wakes. Disclose that the current fork archive is `83.8%` scripted-source states (`4.4%` pure neural-vs-neural).
- Bridge the R13 -> R16 gap: Test rush-lock (mask `SpacedLeads`, `GroupedZebras`, and all `Rainbows` until R18, then anneal off; score only under full rules) or backward R5-R15 100%-neural forks harvested from rush-locked runs.
- Metrics and gates (native `T=1.0`, `N=400` mirrored, `>= 2` seeds):
  - Cycling: Track updates to reach 90% WR for each new fresh exploiter (must rise across cycles; 3C was `~105-120` upd).
  - Robustness: Worst fresh valid exploiter `<= 75%` (or calibrate on the population Nash mixture, not one checkpoint); held-out V4 `>= 55%`; in-pool min `>= 45%`.
  - Late game: R1-start `R20+ >= 25%` vs prior self, `UpgFarmP1 >= 1.0/g` (or net-gained `2-0+ >= 0.5/g`), draws `<= 10%`, Mic toggles capped.
- Only after the above stabilizes: Re-enable fixed inline Gumbel search in a matched search-off vs search-on A/B (with an A/A null check on `Q_spread`) and run a second-seed V5 vs V4 comparison.

## 5. Do Not Re-Try and Open Call

- Do not re-try: BC/DAgger, `bc_kl`, residual-RL wrappers, shaped rewards, `baked_W` in PFSP/warm-start, `offside_dfa_brf_r14_35_v4.btdbarch`, judging strength by 10-bot WR or in-pool V4 alone or `DecWR`, `n=1` A/Bs, maximin `T*`, cold-start exploiters (`0%` WR), `mode=24`, or `--strategy-z` mix without a role objective.
- Open call: Keep V5 as main track (3C proved `96.9%` in-pool vs V4; `2.5-3x` slower sps, requires Fixes 3-5) or run the rush-lock / R5-R15 probe on V4 first (faster, avoids V5 overhead while testing the R11-R13 basin).
