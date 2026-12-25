## 2 Bugs to Fix Before Launching Gen 3-4

1. Main initializer bug (`scripts/run_nash_psro.py:725`, critical for Gen 3): `main_init_ckpt = population[argmax(nash_res.weights)]` will initialize Gen 3 mains from brittle `exp_g2_cross` (`5.33%` held-out V4, `44.2%` 10-bot) instead of `v5_psro_g2_s1` (`98.79%` held-out V4, `99.35%` 10-bot). Filter `main_init_ckpt` to prefer `role == "main"` (highest Nash weight among mains, breaking ties by highest mean WR vs the pool) while still training *against* the full Gen 2 End Nash mix.
2. Mask-version provenance bug (`scripts/run_nash_psro.py:66`): `_get_sim_provenance` reads `V4_MASK_VERSION` even for `--arch v5`, stamping `v4-mask-2026.5-ace2s-24sends` into `scorecard.json` and `payoff_matrix.json` keys. Fix it to read `V5_MASK_VERSION` for `--arch v5` (if reusing `logs/v5_nash_psro_r8/payoff_matrix.json`, migrate the existing keys in place so you don't lose the 45 cached H2H cells).

- Minor note: `exp_g1_self` hit `extend_sharp_climb_+22.7pp` at U650 (logged as a flag, not auto-extended), and `--pfsp-switch-every 1` caused final-update training-WR noise (`99.6% -> 35.8%` on `exp_g2_cross` when a `0.05` floor opponent rolled on U650).

## Highest-ROI Next Run

1. Patch the `main_init_ckpt` selection bug (and optionally migrate `mask_version`), then continue `checkpoints_v5_nash_psro_r8` for Gen 3-4 (`init` from `v5_psro_g2_s1` against the 3-member Gen 2 End Nash + `v4_league_frac=0.15` + `fork_prob=0.15`) to get the first real test of whether a multi-policy Nash mixture pushes fresh 85.2M exploiter WR <= 75%.
2. In parallel or immediately after Gen 3-4, run one `--rand-lock` branch (`U[14..26]`, `>= 400` unlocked tail, initialized from `v5_psro_g2_s1`) and inject its final unlocked checkpoint as a new anchor into the PSRO population, so upgraded `2-0+` farming actually enters the RL Nash equilibrium instead of staying locked in the 0-farm R10-R13 basin.
