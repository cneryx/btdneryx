# btdneryx Round-3 Research Audit (Partial — `6460.jpg`)

*Transcribed verbatim from `6460.jpg`.*

> *Note: Only 1 screenshot (`6460.jpg`) was provided; anything preceding the first bullet and the second bullet under `First move & minor ordering split:` are cut off.*

---

- **Great engineering discipline, real Gate 0 & Gate 1 discoveries:** The 7 atomic commits, frozen `sim_hash`, and live Sandbox checks genuinely paid off — `0-4` GZ really does wipe a MOAB + 4 Ceramics, `4-2` Jugg's `2×` gap turned out to be a live BTDB1 HUD pop-counter bug plus `1.94×` faster ball speed (`360 → 700 px/s`), and Gate 1's 24-run matrix overturned Round 2's MSE theory (`separate_gru` prevented collapse, `+91.9/+95.3 pp`; `bce` alone was `+0.2 pp` under `sim2real=T`, though Gate 1 technically missed its `≥50%` DFA-4 bar at `45.6%`).
- **Exploiter `3.0% → 0.0%` and `critic_audit` `r = +0.807` are both invalid:** No exploiter was ever trained against `v4_champ_v3` — `0.0%` re-evaluated the old collapsed `exploiter_vs_v2` (`0/4,000` vs bots; `vf = 0.000` after 200 updates of `0%` WR from weak `bc_s2rT`) *after* `v3` trained `1,894` PFSP games against it (while `v3` beat `v2` `81.5%`, refuting `3%` exploitability). In `critic_audit_champ_v2`, `14 / 120` states are bit-identical copies of `(R=1, tick=0)` — dropping them drops `r(ΔV₁)` from `+0.5746` to `+0.0700`, and `v2`'s own R1 argmax Dart `(459, 315)` loses `12 / 14` (`37.4%` vs `59.2%`).
- **`v4_champ_v3` is an R14–R18 finisher with `0-0` Farm/Ace churn, not late-game DFA:** Across `4,000` bot games it places `17.46` / sells `15.51` Farms with only `24` `UpgFarmP1` (`0.006/g`, `1,075×` below `bc_s2rT`), places `9.66` / sells `8.10` Aces (`0.068` `UAP1`), fires `0` SMFC/GZ abilities, and hits `0.0%` `R25+` (`MaxR = 20`). On `lategame_probe_v3` (`R20–R30`), `v3` scores `48.25%` vs `v2` with a `+41.5 pp` P0 archive skew (`80.1%` P0-rich bot boards, `0 / 2,750` BRFs/BIAs) and `100%` inherited GZ/SMFC towers (`4.8%` GZ pressed). Gate 2's `99.3% / 98.7%` "vs rushers" still used legacy missing-hash `802 → 994` Sent-bloon-blind checkpoints (`v2_c16 / v3_latest`).
- **Critical new code bugs to patch right away:** `bloon.rs:517-521` regressed `moab_bonus` (Mauler/Ballistic/SHREDR/Apache bonus now cascades into Ceramics); `clone_v4_to_v5.py:265-268, 474-482` has an unconditional P0 single pinned-buffer `non_blocking=True` DMA race (P1 conditional in `train_v5.py`); BIA `x-3 → x-4` `round_elapsed_s > 0.5` forfeits a mature Bank's full round payout; `btdb_live/bloon_tracker.py:54` `85.99` is dead code overwritten at line `94` by `94.77` (and `btdb_live` still cannot load `v4` checkpoints).
- **Mainline verdict (5/5):** Stick with `v4` (`295k` SPS at `N=2048`) and shelve `V5-min` for now (without calling V5's architecture refuted — Gate 3B was confounded by `2.73×` fewer steps, a broken `clone_s101` PFSP seed, and `sum/n_vg` vs `mean` loss scaling).

### First move & minor ordering split

- **Opus + Fable + Carbon #2:** Run a 5-minute `attack_timer` (`tower.rs:155` is `0.0`) + min-hold-time + `--greedy` ablation on `v3` vs `v2` first to test whether `v3`'s `81.5%` edge relies on `0-0` Ace buy-fire-sell (Farm bunch `.ceil()` clamping in `state.rs:631-643` is confirmed *not* a glitch).
- **Pro Next + Neon Next:** Fix `0-0` churn / stop chaining from `[cut off]`
