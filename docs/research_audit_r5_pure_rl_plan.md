# Offside DFA: Consolidated Pure-RL Plan

Revision: `4454785` | Scope: Offside DFA, `sim2real=True` | Track: Pure RL (replaces `dcb6a7f` plan)

Call: Do not launch Step 2b as written (3 cycles x 2 seeds from `lam095_s302` alone). Stay on V4 for now, and keep BC/DAgger, `bc_kl`, residual-RL wrappers, and `baked_W` (benchmark-only) out of training. Run three cheap probes plus the harness fixes below, decide whether to bundle a `v2026.4` sim-parity bump before scaling, then run a 1-cycle, 2-lineage V4 pilot gated on exploitability and late-game reach.

## Where Things Stand (`dcb6a7f` -> `4454785`)

Internal table/JSON math (0 diffs across 4,800 Exp A, 72 Exp B, 358 Step 0, and 12,800 Step 2a cells), `sim_hash` (`c582b611...`), SHA-256 chain, and `py_compile` (11/11 changed `.py` files) all check out. What changed:

| Stage | Settled | Still Blocking |
| :--- | :--- | :--- |
| Step 0 (`4eae332`) | `W_baked` matches W @ `t0.5/g` (-0.33 pp mean) but loses 398-0-2 and 400-0-0 to fresh exploiters (`entF` pinned 0.00-0.07). Keep W benchmark-only. | V5 trigger (13/96 cells) fired solely vs W (0/72 PPO-vs-PPO, max +14.50 pp). Maximin `T*` overfit near-0% counters (`v4_macro_v1` fell -31.12 pp). |
| Step 1 + R13 (`e3072ce`, `6098c5a`) | `exp_vs_dfa_ref` swept `DFAReferenceController` 400-0-0 at R13 due to 4 scripted bugs (60/60 spikes R4, 59/60 TBs R6-R12, $5,772 unsold farms). | 20/20 replay injected a synthetic 4th TB, wiped cooldowns (20/20 cooling, 2/20 active), and froze the attacker. 17/20 `FullFixedDFA` is uncommitted; SIM-01..07 remain deferred. |
| Step 2a (`4454785`) | All 4 runs (`lam095/099 x s301/302`, 111.82M trans each) beat the 3-PPO trio (86.58-96.25%). Carry `lam095_s302` and `lam099_s301` as candidate incumbents. | lambda flips sign across the 2 seeds (+6.17 vs -9.67 pp, paired SE 7.92 pp, p=0.86). 4/5 eval opps were in the training pool; no fresh exploiter; 2/4 seeds sit below init (39.62%) vs `baked_W` (30.00%, 35.50%). `lam095_s302`'s 96.75% vs `baked_W` is 97.4% pre-R18 rushes (35.0% at R19-R20). |
| Late-game wall | Upgrades beat 0-0 Farm per dollar (10.9% -> 15.0% -> 17.1% yield/rd; 20% sell-loss payback 1.83 / 1.33 / 1.17 rd; 0-0 -> 2-0 payback 6.0 rd). | 0/12,800 games reach R21+ (2/11,200 PPO-vs-PPO reach R19). All 1,648/1,648 draws are R18 same-tick double-KOs inherited from init (86-241-73 already in Step 0); `UpgFarmP1 > 0` in 149/12,800 (1.16%), `SMFC = 0`, `avgR` fell in 4/4 runs. |

## Phase 0: Cheap Probes (Before Any Multi-Cycle Training)

1. R18 draw forensics (~5 min): Log per-seat sends, lives, fatal leak ID, and terminal tick before auto-reset on ~50 draws of `lam095_s301` / `lam099_s302` vs `v4_macro_v1`. Confirm whether R18 `Moab` / `FastCooldownCeramic` (`data/sends.toml:217-241`) simultaneous KOs cause the wall (`1,108/1,648` draws also left 1-3 TBs unspent), and compare mirrored +/-1-step timing.
2. Fresh exploitability baseline (~30 min): Train 2 fresh 650-upd exploiters per target against frozen `lam095_s302` and `lam099_s301` (4 runs total: E1 self-seeded, E2 cross-basin from `exp_g3` or `exp_macro`; `--mode 0 --league-frac 1.0 --num-envs 1024 --rollout-steps 128`, 85.20M transitions, mirrored seats, `--lr 2e-4 -> 3e-5`, `--ent-coef 0.004 -> 0.0005`). Also evaluate `v4_macro_v1` init on `97001..97200` and measure the two untested pool members (`pool_exp_g2`, `pool_v4_champ_v3`). Always report `W-D-L` and `(W+0.5D)/N`, not `DecWR`.
3. Close R13 parity proof (~15 min): Patch the 4 defense bugs directly in `DFAReferenceController` (`scripts/test_dfa_feasibility.py:563,572,665`). Replay R1 -> terminal with zero state edits against both live `exp_vs_dfa_ref` and 1 fresh adaptive exploiter (>= 200 new seed pairs, both seats, WDL + terminal logs). Keep it benchmark-only unless a Phase 2 fallback triggers.
4. Decide `v2026.4` sim-parity bump (one-time gate before Phase 2): Either keep `btdb-sim-v2026.3-gate0-frozen` or bundle `SIM-01..07` into `v2026.4` and rebaseline exploiters before multi-hour league runs. Items: `SIM-01` SMFC `11s -> 15s` (`data/towers.toml:74`, 26.7% short while keeping 7-target cap); `SIM-02` Plantation `$1,400 -> $1,500`, Long Life `$500 -> $250`, Bank `+$30/r`; `SIM-03` `4s` global power/spikes CD; `SIM-04` Grouped Zebras `R13 -> R11` and plain `$550` Rainbows; `SIM-05` `RoadSpikePile` bonus cascade; `SIM-06` `Action::SetTarget` `4.0s` CD (`crates/btdb-sim/src/state.rs:739`); `SIM-07` `3-x` Spike-o-pult missing `+1/+3` path-2 pierce crosspath (`crates/btdb-sim/src/state.rs:5497`).

## Phase 1: Required Harness Fixes (Before Step 2b)

1. League isolation and PFSP (`rl/train_spatial.py`): Copy the seed pool into a per-run `--league-dir` (`--cycle-updates > 0` writes `<league-dir>/spatial_c{n}.pt` at `:4407-4409` and globs it at `:3083-3100`, which cross-contaminates shared dirs). Turn zero matches on `--pfsp-newest-prefix` (default `newest_`, `:4567`) into a hard error instead of a warning (`:2620-2627`), and rename last cycle's exploiters to `old_*`. Print `[PFSP-STATS]` (plus per-opponent steps, games, and switches) unconditionally every `N` updates instead of gating on `cycle_updates > 0` (`:4404-4454`). Lower `--pfsp-ema-alpha` to `0.002-0.005` (or use cohort means) to curb finish-order bias toward slow tail games; note 2-slot drain (`:3643-3674`) flattens `newest_frac 0.5 -> ~0.385`.
2. Fail-closed loading and caching: Reject missing/mismatched actor keys in `_load_state_dict_inplace` (`:848-853`). Error on empty `--league-dir` (`:2629-2632`) instead of silently shifting PFSP to self-play. Guard NaN in `compute_pfsp_probs` (`:2344`). Default `sim2real` checks to `False` (including `load_spatial_model` at `:1942` and the `eval_*.py` scripts). Key resume markers and `eval_cells_cache.jsonl` on checkpoint SHA-256 + config + seeds (not `sim_hash` or label alone). Save per-game JSONLs in every eval script, and write `audit_report.{json,md}` directly from Python (fixes shell-stripped `$` values).
3. Eval and decoding hygiene: Filter `opps` to `PPO_NAMES` in `scripts/eval_step0_calibration.py:871-896`. Evaluate PPO at native `T=1.0` and drop maximin `T*` selection (use mean or Nash-weighted score). In `scripts/run_step2a_credit_ab.py`, sweep `{0.5/g, 0.5/s, 0.75/s}` instead of fixed `0.5/g`, and report both max positive gap and worst per-cell signed drop. Fix shared `gen_opp` in `scripts/eval_r20_crossover.py:531` if re-running Exp A.
4. Rate-limit `CycleAcePath`: `path_switch_cooldown_s = 0.20` (`data/towers.toml:114`) is shorter than the `0.30s` step, making it a free `Noop` alias (up to `279.4/g` vs `baked_W`). Enforce a cooldown strictly `> 0.30s` (e.g., `2-3s`) in the action mask and log the mask version in provenance.
5. Fork guards (required before enabling any forks): Move the retired-archive check from `scripts/eval_r4_metrics.py:859-884` into `scripts/build_fork_archive.py:130` (`load_fork_archive`, resolving paths/hashes) so `rl/train_spatial.py:2531-2548` enforces it too. Add a neural-only slot guard in `crates/btdb-py/src/lib.rs:964-980,7231-7233,7467-7469` so bot slots never fork.

## Phase 2: Step 2b 1-Cycle V4 Pilot

- Lineages (2, not 1): Carry A = `lam095_s302` (`--gae-lambda 0.95`, rush basin) and B = `lam099_s301` (`--gae-lambda 0.99`, 54.8% R20+ vs `baked_W`). Start with 1 seed each; expand to `>= 2` seeds (and `>= 5-6` paired seeds for any A/B claim) only after the pilot passes. *(Note: `v4_macro_v1` also started from `checkpoints_gate1/bc_s2rT.pt`; add a from-scratch control matched to ~436M PPO transitions only if strict zero-BC lineage is required.)*
- Config (`rl/train_spatial.py`): `--mode 23`, `--league-frac 0.5`, `800` upd/cycle (`137.6M` learner transitions at `L=1344`), `--no-async-ppo`, `--gamma 1.0`, `--shaping 0.0`, `--bc-kl-coef 0.0`, `--vf-loss bce`, `--critic-arch separate_gru`, `--lr 1e-4 -> 2e-5`, explicit `--critic-lr` (e.g., `1e-4`; overrides the silent `max(lr, 5e-4)` default at `:2717`), `--target-kl 0.02`, `--type-explore-eps 0.01`, `--cycle-updates 400`. Entropy: A `0.002 -> 0.0004`, B `0.001 -> 0.0003`.
- Pool (`<= 8`, per-run dir): Pinned `v4_macro_v1`, `exp_macro`, `exp_g3`, `v4_psro_g3`; 2 `newest_c1_*` exploiters from Phase 0.2 (`--pfsp-newest-frac 0.5`); `<= 2` `old_*` from the prior cycle (drop at EMA `>= 90%`); 1 prior self snapshot. Keep `baked_W` out of the pool (R20+ canary only).
- Pass gates (native `T=1.0`, `N=400` mirrored, per lineage):
  - `G1`: Worst fresh 650-upd exploiter `<= 75%` score (or median win round `>= R18`).
  - `G2`: `>= 55%` mean vs legacy trio, `>= 45%` min over pool, no `> 5 pp` drop vs Phase 0.2 on `v4_macro_v1` / `v4_psro_g3`.
  - `G3`: `best-T minus T=1.0 < 10 pp` per opponent (not just pooled mean).
  - `G4`: Main vs prior main reaches `R20+ >= 25%` (`R22+ > 5%`), and `UpgFarmP1 >= 1.0/g` (or `Max20+ >= 0.5/g`).
  - `G5`: Draws `<= 10%` per cell; `CycleAcePath <= 30/g` pooled.
- Branch triggers (after pilot or cycle 2):
  - Draws `> 30%`: pause and fix the R18 double-KO cause from Phase 0.1 (e.g., test scoring double-KO as a loss for both sides or add R17 neural-only forks).
  - `G1-G3` pass but `UpgFarmP1 < 0.2/g` and self-play `R20+ < 5%`: stop running R1-only cycles. Pull Step 2c forward (15-25% neural-only, episode-split R17-R20 forks) and run a matched-transition horizon test (`T=128, N=1024` vs `T=256/512, N=512/256`, `>= 5-6` paired seeds). If still `~0`, add the fixed `DFAReferenceController` as `<= 15%` black-box sparring (still pure RL).
  - Same-lineage seeds diverge `> 20 pp` on any gate: add seeds instead of picking a winner.

## Phase 3: V5 Pivot (Conditional, Not Now)

- Triggers: After 2-3 V4 cycles (with forks), worst fresh exploiter remains `> 75%` (median `<= R13`), `best-T minus T=1.0 > 10 pp` on PPO-vs-PPO, or `UpgFarmP1` / late-game defense stays stuck due to slot, targeting, or wait-length limits.
- Before launching V5: Fix the 3 Rust bugs in `crates/btdb-py/src/lib.rs` (`step_mixed_v4_v5_into_bf16`, `step_slot_v5`, `build_awake_packed_gru_plan_into`). Note `rl/train_v5.py` counts sleeping frames inside `rollout_steps` (same `38.4s` cutoff at `T=128`) and defaults `--wait1-only` to `True`; resolve that cutoff and ablate `Wait1` vs multi-wait before enabling Gumbel search, matching ticks and wall time against V4.

## Do Not Re-Try

BC/DAgger training loops, `bc_kl`, residual-RL wrappers, or shaped net-worth/lives rewards. Warm-starting from or adding `W_baked` to PFSP. Judging PPO strength by 10-bot WR, `DecWR` (dropping draws), or in-pool opponents without a fresh exploiter. `offside_dfa_brf_r14_35_v4.btdbarch` (leaked twin shuffle), maximin `T*` over `~0%` counters, sampling-only `T != 1.0` rollouts without matching log-probs, cold-start exploiters (`0.0%` WR), jumping straight to `mode=24`, or `--strategy-z` mix without a role objective.
