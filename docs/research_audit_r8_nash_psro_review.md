## 1. Priority #3 (`V4=1066` / `V5=1102` `lead_frac` + screen-legal econ obs): Clean & Ready

- Rust implementation (`obs.rs`, `state.rs`, `tower.rs`, `v5_mdp.rs`, `btdb-py/src/lib.rs`), GPU compact P1 swap (`36` for V4, `46` for V5), legacy checkpoint zero-padding (`994 -> 1066` and `1030 -> 1102` before `z_dim`), and `btdb_live/state_tracker.py` all verify clean with zero sim2real leaks (`visible_sell_value` excludes opponent bank balance; send history logs on first visible spawn).
- Rebuild `btdb_env` (`maturin develop --release`) before running any Python script on `e85728d`.

## 2. Priority #1 (`v5_reserve_ab` A/B on `991438a`): Right Call to Keep `--disable-reserve`, Important Caveat

- Why `enable_reserve` failed: `Reserve*` / `CancelReserve` have 0s cooldown (unlike `SetTarget 1.5s` / `SetAcePath 2.0s`). Under `ent_coef=0.004`, `res_on` spent `11.4-24.0%` of awake steps issuing `18-28` Reserves/game and immediately cancelling `90-96%` (`comp = 4-10%`, `-7.4pp vs 10-bot, -13.9pp all-pairs H2H`).
- Important confound in the A/B: All 4 fresh-init 250-update runs (`res_on` AND `res_off`) collapsed into a zero-farm R10 eco-rush (`MaxFarms = 0.00-0.02`, `AvgR = 10.0-11.6`, `91.2% / 64.2%` self-play draws at R10, `0.1-11.25%` 10-bot WR, while beating all 6 V4 models `95-100%` at R10). `ReserveUpgradeP1` on a farm was barely ever legal (`0.003-0.005/g`). Keep `--disable-reserve`, and do not judge farming from short 250-update fresh-init runs.

## 3. Priority #2 (`scripts/run_nash_psro.py` + `rl/nash_psro.py`): 4 Real Bugs Before Running Live GPU

`--dry-run` mocked subprocesses and missed these live failures:

1. Guaranteed CLI crash (`scripts/run_nash_psro.py:378`): `_build_pair_eval_cmd` passes `--map-paths` (plural) to `eval_v5_scoreboard.py` and `eval_spatial_scoreboard.py`, which both require `--map-path` (singular).
2. Missing `--skip-bots` (`scripts/run_nash_psro.py:370-382`): Without `--skip-bots`, every pairwise H2H cell and exploiter-vs-member eval runs the full 10-bot gauntlet (`8,000` wasted bot games per pair). Also add `--allow-hash-mismatch` if seeding legacy 1030-dim checkpoints.
3. V5 exploiter hygiene parser always returns `empty_log` (`rl/nash_psro.py:1055`, `scripts/run_nash_psro.py:893`): `pat_v5` expects `U 10 | ... WR=17.6% avgR=10.6`, whereas `train_v5.py` logs `[U  10/250] WR= 17.6% (n=500) R=10.6 | ...`. Because `run_nash_psro.py` passes `exp_log` (`.log`) instead of `exp_save_dir / "train_metrics.jsonl"`, every V5 exploiter gets `healthy=False` (`flags=["empty_log"]`) and will never be admitted. Pass `train_metrics.jsonl` for V5 and fix `pat_v5`.
4. Step 3 exploiters attack the stale pre-main population (`scripts/run_nash_psro.py:725-918`): Step 3 trains and evaluates Gen `g`'s exploiters against `gen_league_dir / population` *before* `trained_mains` are added (and initializes `exp_g{g}_self` from `trained_mains[0]`, which was just trained as a BR to that same old population). Add `trained_mains`, recompute the incremental payoff matrix + Nash weights first, then run Step 3 exploiters against the updated Nash mixture.

- Also note: `--arch v4` in `run_nash_psro.py` silently uses standard PFSP (`--pfsp-ema-alpha 0.02`) and `--pfsp-uniform` instead of Nash weights (`--arch v5` uses true `--pfsp-mode nash --payoff-json`).

## 4. Priority #4 (`rl/rand_lock.py`): Clean Module, Not Yet Wired

- `rl/rand_lock.py` and its unit tests are clean, but it is not imported by `train_v5.py`, `train_spatial.py`, or `run_nash_psro.py` yet, and `ep_locked_feature` does not yet have an allocated slot in `obs.rs`.

## Recommended Immediate Order

1. Fix the 4 bugs above in `scripts/run_nash_psro.py` + `rl/nash_psro.py` (15-min patch) and rebuild `btdb_env` (`V5_OBS_DIM=1102`).
2. Wire `RandLockController` into `rl/train_v5.py` (using Rust's existing `set_rush_lock_filter` + exposing `ep_locked_feature`) if you want Gen 1 of Nash-PSRO to break out of the R10 zero-farm basin on the new `1102`-dim obs.
3. Launch `--arch v5` Nash-PSRO with `--disable-reserve --enable-multi-wait --rollout-steps 256 --gae-lambda 0.998 --search-every 0` (`>= 1000` updates/gen, warm-starting from a non-R10-collapsed V5 checkpoint like `v5_3c` zero-padded `1030 -> 1102` or using `RandLock` from scratch).
