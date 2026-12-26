# Research Audit R11 Phase 2b Review (`6512.jpg` & `6513.jpg`)

## 4 Concrete Bugs & Risks to Fix Before Running R11 Phase 2b

1. **Plantation `1-0 -> 2-0` costs `$1,500`, not `$1,200` (affects both Bucket B harvest and forensics)**
   - In `towers.toml`, `banana_farm.path1_costs = [400.0, 1500.0, 3200.0, 12500.0]`.
   - `harvest_farm_ladder_archives.py` filtered Bucket B (`bucket_b_r3_4_10`) to cash in `[$650, $950]` (harvested mean `$709`, range `[$675, $853]`) assuming a 5-8s runway to `$1,200`. Against the real `$1,500` cost, `$709` is `$791` short (`~15-18s` / `~150-180` awake steps), 2-3x longer than intended. Re-harvesting Bucket B around `[$1,050, $1,350]` restores the true 5-8s runway right after `--fork-burnin 4`.
   - `diag_r11_phase2_stop.py` checks `cash_vec >= 1200.0 & tm[:, 6]` (`tm[:, 6]` is true whenever *any* tower like a `$90` Dart can upgrade Path 1), inflating `legal_upg_20_steps` with illegal `$1,200-$1,499` states. Change it to `cash_vec >= 1500.0` AND check the specific `1-0` farm slot bit in `pm`.
   - Same file `diag_r11_phase2_stop.py` decodes `obs[8]` with `expm1(x * 9.0)` instead of linear `x * 3000.0` (`obs.rs`), which is why `r11_phase2_stop_diagnostics.json` logged `eco_at_r10 = 1.9 / eco_at_r15 = 4.0` (true eco was `~355` at R10 and `~523-568` at R15).

2. **High algorithmic risk in `fork_stages_r11_v2.json`: slashing `ent_coef` to `0.003-0.004` may freeze `PlaceFarm` dead again (the exact R10 B2 failure)**
   - In `train_v5.py`, `_masked_logp_and_ent` computes PPO's log-prob on the mixture $q_\theta = (1-\varepsilon)\pi_\theta + \varepsilon/K$. When `PlaceFarm` is buried at $\pi_\theta \approx 10^{-5}$ (as at U0-U400) and $\varepsilon/K \approx 2 \times 10^{-3}$, the PPO logit gradient $\nabla_z \log q_\theta$ is attenuated by $\frac{(1-\varepsilon)\pi_\theta}{(1-\varepsilon)\pi_\theta + \varepsilon/K} \approx 0.005$ (~200x attenuation).
   - That is why R10 Phase B2 (`eps=0.03`, moderate entropy) AND Phase 2 Stage 2 (`eps=0.01`, `ent_coef=0.020`) left `P(PlaceFarm | R1-4)` stuck at `0.008%` (`bias[4]` rank 51/52), and `PlaceFarm` only woke up in Stage 3a once `ent_coef=0.025` flattened all logits (`H(t)=2.37`).
   - **Clean pure-RL fix (2 lines, zero BC, zero shaping, symmetric across all legal actions):** keep `fork_stages_r11_v2.json`'s low Shannon `ent_coef = 0.003-0.004` (to prevent churn), and add a tiny **reverse-KL (log-barrier)** penalty over legal action types in Stages 1-3 (`beta = 0.001-0.002`, annealed to `0` in Stage 4):
     `rev_kl = -log_probs_raw.masked_fill(~mask, 0.0).sum(-1) / mask.sum(-1).clamp_min(1.0)`
     Its logit gradient is $\frac{1}{K} - \pi_a$: **~600x stronger than Shannon entropy on buried actions (`+0.067` at $\pi = 10^{-5}$ vs `+0.0001`)**, lifting any dead legal action to `~1%` so PPO gets $O(1)$ credit without inflating `H(t)` or causing tower buy/sell churn.

3. **`eval_r11_farm_gate.py` is P0-only despite claiming mirrored games**
   - `eval_r11_farm_gate.py` defines `v5_seat=1` and `paired_bootstrap_ci`, but `eval_vs_dfa_ref()` only calls `_run_half_vs_dfa_ref(v5_seat=0, n_games=n_games)` and never runs seat 1 or paired bootstrap. (`eval_v5_scoreboard.py --dfa-ref-only` is also P0-only while its adjacent-game pairing comment assumes mirrored halves.) Offside is symmetric so Offside WR isn't skewed, but wire the P1 half before relying on mirrored CIs across multi-map evals.

4. **Wiring & Phase 3 QRE-PSRO gotchas**
   - `dfa_ref` QRE weight isn't applied to opponent sampling in `train_v5.py`: `run_nash_psro.py` excludes `dfa_ref` from `league_dir/*.pt`, and `train_v5.py` renormalizes `payoff_json` weights strictly over the `.pt` files. That means `DfaReferenceBot` is always fixed at `mode=27`'s `6/32` (`18.75%`) regardless of its solved QRE weight (fine as a fixed floor, just don't expect QRE weight changes on `dfa_ref` to shift its training share).
   - **Three minor fork-ladder quirks in `train_v5.py`:**
     - `train_v5.py` resolves stages with `u_idx - 1` instead of `upd - 1`, so `--resume` mid-ladder resets to Stage 0 (`stage1_r5_7_20`).
     - Lines 3832-3836 re-pass the full 1,800-snap archive into `set_fork_archive()` every update during linear `prob` annealing instead of calling the new `env.set_fork_prob(cur_fork_prob)` fast path.
     - Passing `--fork-include-bots` with `mode=27` also forks DFA-vs-DFA snapshots into the `3/32` Hard Meta (`NFM/HFI/TFW`) slots, giving P1 a hybrid 4-tower board (pre-existing Dart + Meta towers) on those `9.4%` of forked envs.

## Recommended Pre-Launch Checklist for R11 Phase 2b

1. **30s sanity eval:** Run `eval_r11_farm_gate.py` on `s1_u700` against the newly rebuilt hardened `DfaReferenceBot` (`4078943`) to confirm its `94.5%` R18 MOAB exploit actually collapsed, and add `s1_u700` to the Phase 2b sparring pool (otherwise the learner can still farm `96-100%` R9-R11 eco-spam wins against Gen 4 V5 champs).
2. **Fix Bucket B cash window (`[$1,050, $1,350]`)** in `harvest_farm_ladder_archives.py` (real `$1,500` Plantation cost) and fix the `$1,500 + obs[8]` bugs in `diag_r11_phase2_stop.py`.
3. **Add the 2-line symmetric reverse-KL floor (`beta = 0.001-0.002` in Stages 1-3, `0.0` in Stage 4)** alongside `fork_stages_r11_v2.json`'s `ent_coef = 0.003-0.004`.
4. **Gate both failure modes early:** keep the U200/U400 Bucket B retention gate (`Max 2-0+ >= 0.70`) AND add a U550 gate (`P(PlaceFarm | legal, R1-4) >= 2.0%`) before spending Stage 4 compute.
