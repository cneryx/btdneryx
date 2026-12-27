"""
CPU-Only Unit & Integration Tests for:
  - Priority #2: `rl/nash_psro.py` + `scripts/run_nash_psro.py`
  - Priority #4: `rl/rand_lock.py` (`RandLock U[14..26] (+Blimps)`)

Run strictly on CPU with `CUDA_VISIBLE_DEVICES=""`.
"""

from __future__ import annotations

import json
import os
import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.nash_psro import (
    DFA_REF_MEMBER_NAME,
    REQUIRED_CACHE_FIELDS,
    PayoffMatrixCache,
    check_exploiter_hygiene,
    evaluate_exploiter_vs_nash_mixture,
    export_v5_payoff_json,
    is_fixed_bot_member,
    make_dfa_ref_entry,
    prune_population,
    solve_dual_view_equilibrium,
    solve_qre_equilibrium,
    solve_restricted_minimax_deploy,
    solve_symmetric_nash,
)
from rl.rand_lock import (
    MIN_FINAL_UNLOCKED_UPDATES,
    RAND_LOCK_SEND_NAMES,
    RandLockController,
    resolve_rand_lock_action_indices,
)
from rl.train_v5 import (
    ForkStageScheduler,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5DFAGruPolicy,
    _masked_logp_and_ent,
    _masked_mixed_log_probs,
    _masked_sample,
    _set_env_fork_archive_compat,
    _v5_oracle_step_static,
    compute_fork_prob,
    compute_pfsp_probs_with_mix,
    compute_type_explore_eps,
    parse_args as v5_parse_args,
    run_v5_training,
    save_v5_checkpoint,
    select_startup_pfsp_slots,
)
from scripts.run_nash_psro import (
    _get_sim_provenance,
    _select_cross_basin_init,
    parse_args as psro_parse_args,
    run_orchestrator,
    select_main_init_member,
    select_primary_main,
    select_seed_init_members,
)


# =============================================================================
# 1. Exact Symmetric Nash Equilibrium Tests
# =============================================================================


def test_exact_nash_rps_dominant_cyclic_and_step3() -> None:
    # 1a. Rock-Paper-Scissors: exact [1/3, 1/3, 1/3]
    rps = np.array(
        [
            [0.5, 0.0, 1.0],
            [1.0, 0.5, 0.0],
            [0.0, 1.0, 0.5],
        ],
        dtype=np.float64,
    )
    res_rps = solve_symmetric_nash(rps, n_boot=0)
    assert np.allclose(res_rps.weights, np.full(3, 1.0 / 3.0), atol=1e-9), res_rps
    assert np.allclose(res_rps.ev_vs_nash, np.full(3, 0.5), atol=1e-9), res_rps
    assert res_rps.exploitability < 1e-9, res_rps
    assert abs(res_rps.game_value - 0.5) < 1e-9

    # Also verify Multiplicative-Weights fallback directly on RPS
    res_rps_mw = solve_symmetric_nash(rps, n_boot=0, allow_scipy=False, allow_simplex=False)
    assert res_rps_mw.solver == "multiplicative_weights"
    assert np.allclose(res_rps_mw.weights, np.full(3, 1.0 / 3.0), atol=1e-3), res_rps_mw
    assert res_rps_mw.exploitability < 1e-3

    # 1b. Strictly dominant strategy: [1, 0]
    dom = np.array([[0.5, 0.85], [0.15, 0.5]], dtype=np.float64)
    res_dom = solve_symmetric_nash(dom, n_boot=0)
    assert np.allclose(res_dom.weights, np.array([1.0, 0.0]), atol=1e-9), res_dom
    assert res_dom.exploitability < 1e-9
    assert abs(res_dom.ev_vs_nash[0] - 0.5) < 1e-9
    assert abs(res_dom.ev_vs_nash[1] - 0.15) < 1e-9

    # 1c. Asymmetric cyclic 4x4 (weighted 3-cycle + dominated 4th strategy)
    # A = [[0, a, -b, d0], [-a, 0, c, d1], [b, -c, 0, d2], [-d0, -d1, -d2, 0]]
    # Exact Nash on 3-cycle: p proportional to [c, b, a] = [0.6, 0.3, 0.1] -> [0.6, 0.3, 0.1, 0.0]
    a, b, c = 0.1, 0.3, 0.6
    A4 = np.array(
        [
            [0.0, a, -b, 0.4],
            [-a, 0.0, c, 0.5],
            [b, -c, 0.0, 0.2],
            [-0.4, -0.5, -0.2, 0.0],
        ],
        dtype=np.float64,
    )
    M4 = 0.5 * (A4 + 1.0)
    res_c4 = solve_symmetric_nash(M4, n_boot=0)
    expected_c4 = np.array([0.6, 0.3, 0.1, 0.0], dtype=np.float64)
    assert np.allclose(res_c4.weights, expected_c4, atol=1e-8), f"got {res_c4.weights}, expected {expected_c4}"
    assert res_c4.exploitability < 1e-8
    assert np.allclose(res_c4.ev_vs_nash[:3], 0.5, atol=1e-8)
    assert res_c4.ev_vs_nash[3] < 0.5

    # 1d. Real Step 3 8x8 Championship Matrix (`logs/step3_psro/psro_championship_h2h.json`)
    step3_path = REPO_ROOT / "logs" / "step3_psro" / "psro_championship_h2h.json"
    assert step3_path.exists(), f"Missing Step 3 championship matrix: {step3_path}"
    step3 = json.loads(step3_path.read_text(encoding="utf-8"))
    h2h = step3["h2h"]
    mat_dict = h2h["matrix"]
    labels = list(mat_dict.keys())
    k = len(labels)
    assert k == 8, f"Expected 8x8 Step 3 matrix, got {k}x{k}"

    M8 = np.full((k, k), 0.5, dtype=np.float64)
    pair_wdl = {}
    for i in range(k):
        for j in range(i + 1, k):
            cell = mat_dict[labels[i]][labels[j]]
            sc = float(cell["wr_pct"]) / 100.0
            M8[i, j] = sc
            M8[j, i] = 1.0 - sc
            pair_wdl[(i, j)] = (int(cell["a_wins"]), int(cell["draws"]), int(cell["b_wins"]))

    res_s3 = solve_symmetric_nash(M8, n_boot=1000, seed=2026, pair_wdl=pair_wdl)
    assert abs(float(res_s3.weights.sum()) - 1.0) < 1e-9
    assert np.all(res_s3.weights >= 0.0)
    assert res_s3.exploitability < 1e-6, f"Step 3 exploitability too high: {res_s3.exploitability}"

    ref_weights = h2h["nash"]["weights"]
    for i, lb in enumerate(labels):
        assert abs(float(res_s3.weights[i]) - float(ref_weights[lb])) < 5e-4, (
            f"Step 3 Nash weight mismatch on {lb}: got {res_s3.weights[i]:.6f}, ref {ref_weights[lb]:.6f}"
        )

    assert res_s3.n_boot == 1000
    assert res_s3.weights_ci_lo is not None and res_s3.weights_ci_hi is not None
    assert np.all(res_s3.weights_ci_lo <= res_s3.weights + 1e-6)
    assert np.all(res_s3.weights <= res_s3.weights_ci_hi + 1e-6)
    # Active 3-strategy support (v4_macro_v1, exploiter_vs_macro_v1, exp_g3) must have positive CIs
    active_idxs = [i for i, lb in enumerate(labels) if ref_weights[lb] > 0.05]
    assert len(active_idxs) == 3
    for i in active_idxs:
        assert res_s3.weights_ci_lo[i] > 0.15 and res_s3.weights_ci_hi[i] < 0.55


# =============================================================================
# 2. Schema Compatibility with `rl/train_v5.py --pfsp-mode nash --payoff-json`
# =============================================================================


def test_v5_payoff_json_schema_compat_and_fail_closed() -> None:
    sim_h = str(btdb_env.sim_hash("data", ["data/maps/offside.toml"]))
    names = ["mem_alpha", "mem_beta", "mem_gamma"]
    M = np.array(
        [
            [0.50, 0.20, 0.75],
            [0.80, 0.50, 0.35],
            [0.25, 0.65, 0.50],
        ],
        dtype=np.float64,
    )
    nash = solve_symmetric_nash(M, n_boot=0)
    expected_probs = compute_pfsp_probs_with_mix(nash.weights, floor=0.005, uniform_mix=0.05)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        league_dir = td_p / "league"
        league_dir.mkdir()
        init_ckpt = td_p / "init.pt"

        # Build mini CPU V5 checkpoints matching `league_dir`
        m_mini = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM,
            num_types=V5_NUM_TYPES,
            spatial_arch="oracle_ptr",
            z_dim=4,
            hidden=64,
            gru_dim=32,
            ptr_dim=16,
        )
        opt_a = torch.optim.AdamW(m_mini.parameters(), lr=1e-3)
        opt_c = torch.optim.AdamW(m_mini.parameters(), lr=1e-3)
        extra_meta = {
            "sim2real": True,
            "disable_reserve": True,
            "wait1_only": True,
            "strategy_z": "zero",
            "forbid_farm": False,
        }
        save_v5_checkpoint(str(init_ckpt), m_mini, opt_a, opt_c, 1, 0, sim_h, extra=extra_meta)
        paths_map = {}
        for nm in names:
            p_ck = league_dir / f"{nm}.pt"
            save_v5_checkpoint(str(p_ck), m_mini, opt_a, opt_c, 1, 0, sim_h, extra=extra_meta)
            paths_map[nm] = str(p_ck)

        payoff_path = td_p / "payoff_gen1.json"
        export_v5_payoff_json(
            payoff_path,
            names,
            nash.weights,
            M,
            meta={"sim_hash": sim_h, "paths": paths_map, "solver": nash.solver},
        )

        # Run `rl/train_v5.py`'s actual trainer on CPU with `--pfsp-mode nash --payoff-json`
        # chdir to td_p so dashboard side-files (`logs/current_run.json`) stay isolated in temp dir!
        save_dir_ok = td_p / "run_ok"
        jsonl_ok = save_dir_ok / "metrics.jsonl"
        data_abs = str(REPO_ROOT / "data")
        map_abs = str(REPO_ROOT / "data" / "maps" / "offside.toml")
        args_ok = v5_parse_args(
            [
                "--device", "cpu",
                "--data-dir", data_abs,
                "--map-paths", map_abs,
                "--spatial-arch", "oracle_ptr",
                "--init-ckpt", str(init_ckpt),
                "--save-dir", str(save_dir_ok),
                "--log-jsonl", str(jsonl_ok),
                "--league-dir", str(league_dir),
                "--league-frac", "0.5",
                "--pfsp-mode", "nash",
                "--payoff-json", str(payoff_path),
                "--num-envs", "8",
                "--rollout-steps", "4",
                "--updates", "1",
                "--minibatches", "2",
                "--ppo-epochs", "1",
                "--hidden", "64",
                "--gru-dim", "32",
                "--ptr-dim", "16",
                "--mode", "23",
                "--sim2real",
                "--search-every", "0",
                "--log-every", "1",
                "--save-every", "1",
                "--seed", "101",
            ]
        )
        prev_cwd = os.getcwd()
        try:
            os.chdir(td_p)
            run_v5_training(args_ok)
        finally:
            os.chdir(prev_cwd)
        rows = [json.loads(ln) for ln in jsonl_ok.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 1 and "v5_pfsp" in rows[0]
        v5_pfsp = rows[0]["v5_pfsp"]
        for nm, exp_p in zip(names, expected_probs.tolist()):
            got_pct = float(v5_pfsp[nm]["prob_pct"])
            assert abs(got_pct - 100.0 * exp_p) < 0.05, f"Nash prob mismatch for {nm}: got {got_pct}%, exp {100.0*exp_p:.2f}%"

        # Fail-closed check: add an unmatched opponent to `--league-dir` -> MUST raise ValueError!
        save_v5_checkpoint(str(league_dir / "unmatched_stranger.pt"), m_mini, opt_a, opt_c, 1, 0, sim_h, extra=extra_meta)
        args_bad = v5_parse_args(
            [
                "--device", "cpu",
                "--data-dir", data_abs,
                "--map-paths", map_abs,
                "--spatial-arch", "oracle_ptr",
                "--init-ckpt", str(init_ckpt),
                "--save-dir", str(td_p / "run_bad"),
                "--league-dir", str(league_dir),
                "--league-frac", "0.5",
                "--pfsp-mode", "nash",
                "--payoff-json", str(payoff_path),
                "--num-envs", "8",
                "--rollout-steps", "4",
                "--updates", "1",
                "--minibatches", "2",
                "--ppo-epochs", "1",
                "--hidden", "64",
                "--gru-dim", "32",
                "--ptr-dim", "16",
                "--mode", "23",
                "--sim2real",
                "--search-every", "0",
                "--seed", "102",
            ]
        )
        raised = False
        try:
            os.chdir(td_p)
            run_v5_training(args_bad)
        except ValueError as exc:
            raised = "unmatched" in str(exc).lower()
        finally:
            os.chdir(prev_cwd)
        assert raised, "train_v5.py --pfsp-mode nash must fail closed on unmatched league opponent!"


# =============================================================================
# 3. Incremental PayoffMatrixCache, Pruning, Mixture Evaluator & Hygiene Tests
# =============================================================================


def test_payoff_cache_pruning_mixture_eval_and_hygiene() -> None:
    with tempfile.TemporaryDirectory() as td:
        cache_path = Path(td) / "payoff_matrix.json"
        cache = PayoffMatrixCache(cache_path)

        shas = ["sha_a", "sha_b", "sha_c"]
        sim_h = "simhash_v1"
        mask_v = "mask_v1"
        assert cache.missing_pairs(shas, sim_h, mask_v, 400, 1001, 1200) == [(0, 1), (0, 2), (1, 2)]

        # Put (0, 1) and (0, 2) symmetrically
        cache.put_symmetric_pair(
            "sha_a", "sha_b", sim_h, mask_v, 400, 1001, 1200,
            {"w": 240, "d": 20, "l": 140, "avg_r": 18.4, "r20_pct": 35.0, "upg_farm_p1": 9.5, "net_max_20": 4.1},
        )
        cache.put_symmetric_pair(
            "sha_a", "sha_c", sim_h, mask_v, 400, 1001, 1200,
            {"w": 120, "d": 0, "l": 280, "avg_r": 16.2, "r20_pct": 12.0, "upg_farm_p1": 6.0, "net_max_20": 3.0},
        )
        cache.save()

        # Reload from disk and verify incremental hit/miss
        cache2 = PayoffMatrixCache(cache_path)
        assert cache2.missing_pairs(shas, sim_h, mask_v, 400, 1001, 1200) == [(1, 2)]
        rec_ab = cache2.get("sha_a", "sha_b", sim_h, mask_v, 400, 1001, 1200)
        assert rec_ab is not None
        for fld in REQUIRED_CACHE_FIELDS:
            assert fld in rec_ab, f"Missing required field {fld}"
        assert abs(rec_ab["score"] - (240 + 10) / 400.0) < 1e-6

        # Invalidation checks: changing sim_hash, mask_version, or checkpoint SHA must miss cleanly!
        assert len(cache2.missing_pairs(shas, "simhash_v2", mask_v, 400, 1001, 1200)) == 3
        assert len(cache2.missing_pairs(shas, sim_h, "mask_v2", 400, 1001, 1200)) == 3
        assert len(cache2.missing_pairs(["sha_a_NEW", "sha_b", "sha_c"], sim_h, mask_v, 400, 1001, 1200)) == 3

        # Fill last pair and verify matrix assembly
        cache2.put_symmetric_pair(
            "sha_b", "sha_c", sim_h, mask_v, 400, 1001, 1200,
            {"w": 300, "d": 0, "l": 100, "avg_r": 19.0, "r20_pct": 50.0, "upg_farm_p1": 11.0, "net_max_20": 5.0},
        )
        assert cache2.missing_pairs(shas, sim_h, mask_v, 400, 1001, 1200) == []
        M, wdl, _ = cache2.build_matrix(shas, sim_h, mask_v, 400, 1001, 1200)
        assert M.shape == (3, 3)
        assert np.allclose(M + M.T, 1.0, atol=1e-9)
        assert abs(M[0, 1] - (240 + 10) / 400.0) < 1e-6, M
        assert abs(M[0, 2] - 120 / 400.0) < 1e-6, M
        assert abs(M[1, 2] - 300 / 400.0) < 1e-6, M
        assert wdl[(0, 1)] == (240, 20, 140)

        dropped = cache2.invalidate_mismatched_sim_hash("simhash_v2")
        assert dropped == 6 and len(cache2.entries) == 0

    # Population pruning test: 15 members -> max_size=12, preserves ALL Nash support, anchors, and latest gen!
    entries = []
    weights = {}
    for i in range(15):
        nm = f"strat_{i:02d}"
        entries.append(
            {
                "name": nm,
                "generation": i // 3,  # gen 0..4; latest gen == 4 (indices 12, 13, 14)
                "is_anchor": (i in (0, 1)),
                "role": "anchor" if i in (0, 1) else "main",
            }
        )
        # Old gen-0 strategy #2 has huge Nash weight -> MUST NEVER be FIFO-deleted!
        if i == 2:
            weights[nm] = 0.45
        elif i == 5:
            weights[nm] = 0.35
        elif i == 8:
            weights[nm] = 0.20
        else:
            weights[nm] = 0.0

    kept, pruned = prune_population(entries, weights, max_size=12, min_nash=0.01)
    kept_names = {e["name"] for e in kept}
    assert len(kept) == 12 and len(pruned) == 3
    # Protected invariants
    for req in ("strat_00", "strat_01", "strat_02", "strat_05", "strat_08", "strat_12", "strat_13", "strat_14"):
        assert req in kept_names, f"Protected strategy {req} was wrongly pruned!"

    # Exploiter vs Nash Mixture exact weighted score + paired bootstrap 95% CI
    rng = np.random.default_rng(7)
    s0 = rng.choice([0.0, 1.0], size=100, p=[0.2, 0.8])
    s1 = rng.choice([0.0, 1.0], size=100, p=[0.6, 0.4])
    s2 = rng.choice([0.0, 1.0], size=100, p=[0.1, 0.9])
    per_mem = {"m0": float(s0.mean()), "m1": float(s1.mean()), "m2": float(s2.mean())}
    nw = {"m0": 0.5, "m1": 0.4, "m2": 0.1}
    ev_mix = evaluate_exploiter_vs_nash_mixture(
        per_mem, nw, seed_scores_by_member={"m0": s0, "m1": s1, "m2": s2}, n_boot=2000, seed=42
    )
    expected_mix = 0.5 * per_mem["m0"] + 0.4 * per_mem["m1"] + 0.1 * per_mem["m2"]
    assert abs(ev_mix["mixture_score"] - expected_mix) < 1e-6
    assert ev_mix["ci_lo"] < ev_mix["mixture_score"] < ev_mix["ci_hi"]
    assert ev_mix["worst_member_score"] == round(max(per_mem.values()), 6)
    assert ev_mix["n_seeds_paired"] == 100
    assert ev_mix["passes_gate"] == (expected_mix <= 0.75)

    # Exploiter Hygiene checks
    # Case A: < 5% WR at U100 -> discard flag
    h_bad_u100 = check_exploiter_hygiene(
        [
            {"upd": 50, "wr_pct": 1.0, "avg_r": 12.0, "ep": 100},
            {"upd": 100, "wr_pct": 3.2, "avg_r": 12.5, "ep": 100},
            {"upd": 300, "wr_pct": 20.0, "avg_r": 13.0, "ep": 100},
        ]
    )
    assert h_bad_u100["u100_discard"] is True and h_bad_u100["healthy"] is False

    # Case B: avgR < 10 -> low_avg_r_flag
    h_low_r = check_exploiter_hygiene(
        [
            {"upd": 100, "wr_pct": 40.0, "avg_r": 9.2, "ep": 100},
            {"upd": 200, "wr_pct": 85.0, "avg_r": 8.5, "ep": 100},
        ]
    )
    assert h_low_r["low_avg_r_flag"] is True and h_low_r["healthy"] is False

    # Case C: sharp climb in last 50 updates + not yet saturated -> extend flag
    h_climb = check_exploiter_hygiene(
        [
            {"upd": 100, "wr_pct": 25.0, "avg_r": 14.0, "ep": 100},
            {"upd": 600, "wr_pct": 52.0, "avg_r": 15.0, "ep": 100},
            {"upd": 650, "wr_pct": 74.0, "avg_r": 15.5, "ep": 100},
        ]
    )
    assert h_climb["sharp_climb_extend"] is True and h_climb["healthy"] is True

    # Case D: exact upd_to_90% extraction from raw log text
    with tempfile.TemporaryDirectory() as td:
        lf = Path(td) / "exp.log"
        lf.write_text(
            "\n".join(
                [
                    "upd= 100 | ep= 150 WR= 48.0% avgR= 14.2 | pg=0.01",
                    "upd= 220 | ep= 180 WR= 91.5% avgR= 13.8 | pg=0.01",
                    "upd= 230 | ep= 180 WR= 93.0% avgR= 13.7 | pg=0.01",
                ]
            ),
            encoding="utf-8",
        )
        h_log = check_exploiter_hygiene(lf)
        assert h_log["upd_to_90_pct"] == 220
        assert h_log["sustained2_upd_to_90_pct"] == 230
        assert h_log["healthy"] is True


# =============================================================================
# 4. `RandLockController` Tests for BOTH V4 (46-type) and V5 (52-type)
# =============================================================================


def test_rand_lock_controller_v4_and_v5() -> None:
    expected_9 = set(RAND_LOCK_SEND_NAMES)
    assert len(expected_9) == 9
    assert {"Moab", "FastCooldownCeramic", "Bfb"}.issubset(expected_9)

    for arch, num_types in (("v4", 46), ("v5", 52)):
        act_idx, send_idx, resolved = resolve_rand_lock_action_indices(arch, data_dir="data")
        assert len(resolved) == 9, f"{arch}: expected 9 sends, got {len(resolved)}"
        assert {nm for nm, _, _ in resolved} == expected_9
        assert len(set(act_idx.tolist())) == 9
        assert len(set(send_idx)) == 9
        assert np.all((act_idx >= 0) & (act_idx < num_types))

        # Cross-check V5 indices directly against btdb_env.V5_ACTION_NAMES
        if arch == "v5":
            for bare, a_i, _ in resolved:
                assert btdb_env.V5_ACTION_NAMES[a_i] == f"Send{bare}"

        # Hard enforcement of >= 400 final unlocked full-rules updates
        rejected = False
        try:
            RandLockController(16, arch=arch, total_updates=800, anneal_end=450)
        except ValueError:
            rejected = True
        assert rejected, f"{arch}: must reject total_updates - anneal_end < {MIN_FINAL_UNLOCKED_UPDATES}"

        ctrl = RandLockController(
            num_envs=32,
            arch=arch,
            total_updates=1000,
            anneal_start=0,
            anneal_end=600,
            prob_start=1.0,
            prob_end=0.0,
            min_round=14,
            max_round=26,
            schedule="cosine",
            seed=1234,
        )

        # Schedule checks: starts at 1.0, monotonically non-increasing, strictly 0.0 for final 400 updates (600..999)
        assert abs(ctrl.prob(0) - 1.0) < 1e-9
        prev_p = 1.0
        for u in range(1, 600):
            cur_p = ctrl.prob(u)
            assert 0.0 <= cur_p <= prev_p + 1e-12
            prev_p = cur_p
        for u in range(600, 1000):
            assert ctrl.prob(u) == 0.0, f"Expected 0.0 at unlocked update {u}, got {ctrl.prob(u)}"

        # Uniformity check over U[14..26] (13 values -> 13,000 samples -> ~1,000/bin)
        ctrl_u = RandLockController(13000, arch=arch, total_updates=1000, anneal_end=600, seed=99)
        ctrl_u.reset_episodes(upd=0)
        assert np.all(ctrl_u.ep_locked)
        r_samples = ctrl_u.unlock_round
        assert int(r_samples.min()) == 14 and int(r_samples.max()) == 26
        counts = np.bincount(r_samples, minlength=27)[14:27]
        assert np.all(counts > 850) and np.all(counts < 1150), f"Non-uniform U[14..26] counts: {counts.tolist()}"
        assert abs(float(r_samples.mean()) - 20.0) < 0.15

        # Strict masking below unlock_round, clean unlock at >= unlock_round, and ep_locked_feature transitions
        ctrl.reset_episodes(upd=0)  # all locked with unlock_round in [14..26]
        non_locked_cols = np.setdiff1d(np.arange(num_types, dtype=np.int64), act_idx)

        # Below unlock_round (unlock_round - 1): all 9 sends MUST be False, feature == 1.0
        r_below = ctrl.unlock_round - 1
        tm_np = np.ones((32, num_types), dtype=np.bool_)
        tm_p1_np = np.ones((16, num_types), dtype=np.bool_)
        ext_idx = np.arange(16, dtype=np.int64)
        n_lk = ctrl.apply_mask_inplace(tm_np, r_below, type_mask_p1=tm_p1_np, ext_indices=ext_idx)
        assert n_lk == 32
        assert not np.any(tm_np[:, act_idx])
        assert not np.any(tm_p1_np[:, act_idx])
        assert np.all(tm_np[:, non_locked_cols])
        assert np.all(tm_p1_np[:, non_locked_cols])
        feat_below = ctrl.ep_locked_feature(r_below)
        assert feat_below.dtype == np.float32 and np.all(feat_below == 1.0)

        # At unlock_round: all 9 sends MUST remain True, feature == 0.0 (test on PyTorch CPU tensors!)
        r_at = torch.from_numpy(ctrl.unlock_round.copy())
        tm_t = torch.ones((32, num_types), dtype=torch.bool)
        n_lk_at = ctrl.apply_mask_inplace(tm_t, r_at)
        assert n_lk_at == 0
        assert bool(tm_t.all().item())
        feat_at = ctrl.ep_locked_feature(r_at)
        assert isinstance(feat_at, torch.Tensor) and feat_at.dtype == torch.float32
        assert bool((feat_at == 0.0).all().item())

        # After anneal_end (upd=600): all episodes reset unlocked, feature == 0.0 even at round 1
        ctrl.reset_episodes(upd=600)
        assert not np.any(ctrl.ep_locked)
        r_early = np.ones((32,), dtype=np.int32)
        tm_post = np.ones((32, num_types), dtype=np.bool_)
        assert ctrl.apply_mask_inplace(tm_post, r_early) == 0
        assert np.all(tm_post)
        assert np.all(ctrl.ep_locked_feature(r_early) == 0.0)


# =============================================================================
# 5. `scripts/run_nash_psro.py --dry-run` Smoke Test + `py_compile`
# =============================================================================


def test_run_nash_psro_dry_run_and_py_compile() -> None:
    # py_compile all 4 newly created files
    for rel in (
        "rl/nash_psro.py",
        "rl/rand_lock.py",
        "scripts/run_nash_psro.py",
        "tests/test_nash_psro_and_randlock.py",
    ):
        py_compile.compile(str(REPO_ROOT / rel), doraise=True)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        v4_sparring = td_p / "v4_sparring_clean"
        v4_sparring.mkdir()
        (v4_sparring / "v4_macro_v1.pt").write_bytes(b"stub_v4_ckpt")

        # Reject --search-every != 0
        bad_search_rejected = False
        try:
            run_orchestrator(
                psro_parse_args(
                    [
                        "--arch", "v5",
                        "--generations", "1",
                        "--seeds", "701", "702",
                        "--search-every", "5",
                        "--dry-run",
                        "--work-dir", str(td_p / "w_bad1"),
                        "--log-dir", str(td_p / "l_bad1"),
                    ]
                )
            )
        except ValueError:
            bad_search_rejected = True
        assert bad_search_rejected, "Orchestrator must reject --search-every != 0"

        # Reject baked_W inside --v4-sparring-dir
        bad_sparring = td_p / "v4_sparring_baked"
        bad_sparring.mkdir()
        (bad_sparring / "v4_bc_weighted_baked.pt").write_bytes(b"forbidden")
        baked_rejected = False
        try:
            run_orchestrator(
                psro_parse_args(
                    [
                        "--arch", "v5",
                        "--generations", "1",
                        "--seeds", "701", "702",
                        "--v4-sparring-dir", str(bad_sparring),
                        "--dry-run",
                        "--work-dir", str(td_p / "w_bad2"),
                        "--log-dir", str(td_p / "l_bad2"),
                    ]
                )
            )
        except ValueError:
            baked_rejected = True
        assert baked_rejected, "Orchestrator must forbid baked_W in --v4-sparring-dir"

        # Full CLI subprocess --dry-run for V5 with all flags
        v5_log = td_p / "logs_v5"
        v5_work = td_p / "work_v5"
        proc_v5 = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "run_nash_psro.py"),
                "--arch", "v5",
                "--generations", "2",
                "--updates-per-gen", "1000",
                "--seeds", "701", "702",
                "--enable-reserve",
                "--enable-multi-wait",
                "--rollout-steps", "256",
                "--gae-lambda", "0.998",
                "--v4-sparring-dir", str(v4_sparring),
                "--search-every", "0",
                "--work-dir", str(v5_work),
                "--log-dir", str(v5_log),
                "--dry-run",
            ],
            cwd=str(REPO_ROOT),
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_v5.returncode == 0, f"V5 dry-run failed:\nSTDOUT:\n{proc_v5.stdout}\nSTDERR:\n{proc_v5.stderr}"
        assert (v5_log / "payoff_gen1.json").exists()
        assert (v5_log / "payoff_gen2.json").exists()
        assert (v5_log / "scorecard.md").exists()
        assert (v5_log / "scorecard.json").exists()
        assert (v5_log / "payoff_matrix.json").exists()

        sc_v5 = json.loads((v5_log / "scorecard.json").read_text(encoding="utf-8"))
        assert len(sc_v5["generations"]) == 2
        assert sc_v5["config"]["search_every"] == 0
        assert sc_v5["config"]["exploiter_target_transitions"] == 85_196_800
        # Verify every train_v5.py command enforces --search-every 0, --shaping 0.0, zero --max-wall-seconds!
        train_cmds = [c["cmd"] for c in sc_v5["commands"] if "rl/train_v5.py" in c["cmd"]]
        assert len(train_cmds) == 2 * (2 + 2)  # 2 gens * (2 main seeds + 2 exploiters)
        for cmd in train_cmds:
            assert "--max-wall-seconds" not in cmd
            se_i = cmd.index("--search-every")
            assert cmd[se_i + 1] == "0"
            sh_i = cmd.index("--shaping")
            assert cmd[sh_i + 1] == "0.0"
            assert "--pfsp-mode" in cmd and cmd[cmd.index("--pfsp-mode") + 1] == "nash"
            assert "--enable-reserve" in cmd and "--enable-multi-wait" in cmd
            assert cmd[cmd.index("--rollout-steps") + 1] == "256"
            assert cmd[cmd.index("--gae-lambda") + 1] == "0.998"
        main_cmds = [c for c in train_cmds if c[c.index("--mode") + 1] == "23"]
        assert len(main_cmds) == 4  # 2 gens * 2 seeds

        # Full CLI subprocess --dry-run for V4
        v4_log = td_p / "logs_v4"
        v4_work = td_p / "work_v4"
        proc_v4 = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "run_nash_psro.py"),
                "--arch", "v4",
                "--generations", "2",
                "--updates-per-gen", "1000",
                "--seeds", "701", "702",
                "--rollout-steps", "256",
                "--gae-lambda", "0.998",
                "--work-dir", str(v4_work),
                "--log-dir", str(v4_log),
                "--dry-run",
            ],
            cwd=str(REPO_ROOT),
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_v4.returncode == 0, f"V4 dry-run failed:\nSTDOUT:\n{proc_v4.stdout}\nSTDERR:\n{proc_v4.stderr}"
        assert (v4_log / "scorecard.md").exists() and (v4_log / "scorecard.json").exists()


# =============================================================================
# 6. R8 Regression Tests: Bugs 1-4 + Rust Per-Env RandLock + 1103->1102 Eval
# =============================================================================


def test_r8_bug1_bug2_pair_eval_cmd_flags() -> None:
    from scripts.run_nash_psro import _build_pair_eval_cmd

    for arch, expected_script in (
        ("v5", "scripts/eval_v5_scoreboard.py"),
        ("v4", "scripts/eval_spatial_scoreboard.py"),
    ):
        cmd = _build_pair_eval_cmd(
            sys.executable,
            arch=arch,
            ckpt_a=Path("a.pt"),
            ckpt_b=Path("b.pt"),
            out_json=Path("out.json"),
            out_md=Path("out.md"),
            games=400,
            seed=12345,
            data_dir="data",
            map_path="data/maps/offside.toml",
        )
        assert expected_script in cmd
        assert "--map-path" in cmd and "--map-paths" not in cmd
        assert cmd[cmd.index("--map-path") + 1] == "data/maps/offside.toml"
        assert "--skip-bots" in cmd
        assert "--h2h" in cmd
        assert "--allow-hash-mismatch" in cmd


def test_r8_bug3_hygiene_parser_real_v5_stdout_and_jsonl() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)

        # 1. Real train_v5.py stdout format: `[U   10/250] WR= 17.6% (n=500) R=10.6 | ...`
        v5_log = td_p / "v5_real.log"
        v5_log.write_text(
            "\n".join(
                [
                    "[CLI] rl/train_v5.py ...",
                    "[U    1/250] WR= 12.0% (n=200) R= 8.4 | pg=-0.01 vf=0.65 kl=0.002",
                    "[U   10/250] WR= 17.6% (n=500) R=10.6 | pg=+0.0002 vf=0.44 kl=0.0017 | F=19 Res=0",
                    "[U  100/250] WR= 54.2% (n=500) R=12.3 | pg=-0.001 vf=0.38 kl=0.0014",
                    "[U  180/250] WR= 91.0% (n=500) R=13.5 | pg=-0.001 vf=0.22 kl=0.0011",
                    "[U  190/250] WR= 93.4% (n=500) R=13.8 | pg=-0.001 vf=0.20 kl=0.0010",
                ]
            ),
            encoding="utf-8",
        )
        h_stdout = check_exploiter_hygiene(v5_log)
        assert h_stdout["num_points"] == 5, h_stdout
        assert h_stdout["healthy"] is True, h_stdout
        assert h_stdout["u100_wr_pct"] == 54.2
        assert h_stdout["upd_to_90_pct"] == 180
        assert h_stdout["sustained2_upd_to_90_pct"] == 190
        assert abs(h_stdout["final_avg_r"] - 13.8) < 1e-6

        # 2. Real train_v5.py train_metrics.jsonl schema
        v5_jsonl = td_p / "train_metrics.jsonl"
        rows = [
            {"update": 1, "wr_pct": 12.0, "avg_round": 8.4, "ep_window": 200},
            {"update": 10, "wr_pct": 17.6, "avg_round": 10.6, "ep_window": 500},
            {"update": 100, "wr_pct": 54.2, "avg_round": 12.3, "ep_window": 500},
            {"update": 180, "wr_pct": 91.0, "avg_round": 13.5, "ep_window": 500},
            {"update": 190, "wr_pct": 93.4, "avg_round": 13.8, "ep_window": 500},
        ]
        v5_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        h_jsonl = check_exploiter_hygiene(v5_jsonl)
        assert h_jsonl["num_points"] == 5, h_jsonl
        assert h_jsonl["healthy"] is True, h_jsonl
        assert h_jsonl["u100_wr_pct"] == 54.2
        assert h_jsonl["upd_to_90_pct"] == 180
        assert h_jsonl["sustained2_upd_to_90_pct"] == 190

        # 3. Legacy V5 format still parses cleanly
        v5_legacy = td_p / "v5_legacy.log"
        v5_legacy.write_text(
            "U 100 | pg=0.01 WR=42.5% avgR=13.1\nU 200 | pg=0.01 WR=90.5% avgR=14.0\n",
            encoding="utf-8",
        )
        h_leg = check_exploiter_hygiene(v5_legacy)
        assert h_leg["num_points"] == 2 and h_leg["healthy"] is True and h_leg["upd_to_90_pct"] == 200


def test_r8_bug4_step3_ordering_includes_trained_mains_before_exploiters() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        wdir = td_p / "work"
        ldir = td_p / "logs"
        rep = run_orchestrator(
            psro_parse_args(
                [
                    "--arch", "v5",
                    "--generations", "1",
                    "--updates-per-gen", "1000",
                    "--seeds", "701", "702",
                    "--enable-multi-wait",
                    "--rollout-steps", "256",
                    "--gae-lambda", "0.998",
                    "--search-every", "0",
                    "--work-dir", str(wdir),
                    "--log-dir", str(ldir),
                    "--dry-run",
                ]
            )
        )
        stages = [c["stage"] for c in rep["commands"]]
        # Every pair eval command must use --map-path (singular), --skip-bots, --allow-hash-mismatch
        eval_cmds = [c["cmd"] for c in rep["commands"] if "scripts/eval_v5_scoreboard.py" in c["cmd"]]
        assert len(eval_cmds) > 0
        for ec in eval_cmds:
            assert "--map-path" in ec and "--map-paths" not in ec
            assert "--skip-bots" in ec
            assert "--allow-hash-mismatch" in ec

        # Step 2 main training must finish BEFORE Step 2b post-main H2H evals,
        # which MUST finish BEFORE Step 3 exploiter training!
        idx_main_s2 = stages.index("g1_train_v5_psro_g1_s2")
        pm_eval_indices = [i for i, st in enumerate(stages) if st.startswith("g1_post_main_eval_")]
        idx_exp_self = stages.index("g1_train_exp_g1_self")
        idx_exp_cross = stages.index("g1_train_exp_g1_cross")
        assert len(pm_eval_indices) > 0, f"Missing post_main incremental evals in {stages}"
        assert idx_main_s2 < min(pm_eval_indices) < max(pm_eval_indices) < idx_exp_self < idx_exp_cross

        # Exploiters MUST train against post_main league & payoff_gen1_post_main.json!
        exp_self_cmd = rep["commands"][idx_exp_self]["cmd"]
        exp_cross_cmd = rep["commands"][idx_exp_cross]["cmd"]
        for cmd in (exp_self_cmd, exp_cross_cmd):
            pj = cmd[cmd.index("--payoff-json") + 1]
            ld = cmd[cmd.index("--league-dir") + 1]
            assert pj.endswith("payoff_gen1_post_main.json"), f"Exploiter used stale payoff json: {pj}"
            assert ld.endswith("gen1_post_main_league"), f"Exploiter used stale league dir: {ld}"

        # payoff_gen1_post_main.json MUST contain both anchors AND trained_mains!
        pm_payoff = json.loads((ldir / "payoff_gen1_post_main.json").read_text(encoding="utf-8"))
        pm_labels = set(pm_payoff["h2h"]["nash"]["weights"].keys())
        assert {"v5_psro_g1_s1", "v5_psro_g1_s2"}.issubset(pm_labels), pm_labels

        # Step 3 exploiter mixture eval MUST include trained_mains!
        g1 = rep["generations"][0]
        for ex in g1["exploiters"]:
            ev_members = set(ex["mixture_eval"]["per_member"].keys())
            assert {"v5_psro_g1_s1", "v5_psro_g1_s2"}.issubset(ev_members), ev_members


def test_r8_rand_lock_rust_per_env_and_1103_ckpt_eval_compat() -> None:
    from rl.train_v5 import load_v5_model
    from scripts.eval_v5_scoreboard import _load_v5_for_eval

    # 1. Rust VecOffsideEnv per-env unlock_rounds via set_rush_lock_filter + set_rush_lock_per_env
    data_abs = str(REPO_ROOT / "data")
    map_abs = str(REPO_ROOT / "data" / "maps" / "offside.toml")
    sim_h = str(btdb_env.sim_hash(data_abs, [map_abs]))
    assert int(btdb_env.V5_OBS_DIM) == 1102
    assert int(btdb_env.V4_OBS_DIM) == 1066

    env = btdb_env.VecOffsideEnv(data_abs, 8, 6, 20000, 23, 0.0, False, [map_abs], 0, True, False, 42)
    ctrl = RandLockController(num_envs=8, arch="v5", total_updates=1000, anneal_end=600, seed=55)
    ctrl.reset_episodes(upd=0)
    env.set_rush_lock_filter(
        26,
        locked_send_indices=list(ctrl.send_indices),
        ep_locked=ctrl.ep_locked,
        unlock_rounds=ctrl.unlock_round.astype(np.uint32),
    )
    got_rounds = env.get_bot_rush_lock_until_rounds()
    assert got_rounds == ctrl.unlock_round.tolist(), f"Mismatch: {got_rounds} vs {ctrl.unlock_round.tolist()}"
    assert len(set(got_rounds)) >= 2, f"Expected distinct per-env unlock rounds, got {got_rounds}"

    # Update half the envs to unlocked and distinct new rounds via set_rush_lock_per_env
    ep_l2 = np.array([True, False, True, False, True, False, True, True], dtype=np.bool_)
    ur2 = np.array([14, 20, 26, 18, 19, 22, 15, 25], dtype=np.uint32)
    env.set_rush_lock_per_env(ep_l2, ur2)
    got_rounds2 = env.get_bot_rush_lock_until_rounds()
    assert got_rounds2 == [14, 0, 26, 0, 19, 0, 15, 25], got_rounds2

    # 2. Train 1 CPU update with --rand-lock (1103-dim ckpt), verify ep_locked_feature metadata,
    #    reload via load_v5_model & eval_v5_scoreboard._load_v5_for_eval, and verify exact 0.00e+00
    #    logit parity between 1102-dim auto-pad and explicit [obs_1102, 0.0]!
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        save_dir = td_p / "rlock_run"
        jsonl_p = save_dir / "train_metrics.jsonl"
        args_rl = v5_parse_args(
            [
                "--device", "cpu",
                "--data-dir", data_abs,
                "--map-paths", map_abs,
                "--spatial-arch", "oracle_ptr",
                "--save-dir", str(save_dir),
                "--log-jsonl", str(jsonl_p),
                "--num-envs", "8",
                "--rollout-steps", "4",
                "--updates", "1",
                "--minibatches", "2",
                "--ppo-epochs", "1",
                "--hidden", "64",
                "--gru-dim", "32",
                "--ptr-dim", "16",
                "--mode", "23",
                "--sim2real",
                "--search-every", "0",
                "--log-every", "1",
                "--save-every", "1",
                "--rand-lock",
                "--rand-lock-total-updates", "1000",
                "--rand-lock-anneal-end", "600",
                "--seed", "321",
            ]
        )
        prev_cwd = os.getcwd()
        try:
            os.chdir(td_p)
            run_v5_training(args_rl)
        finally:
            os.chdir(prev_cwd)

        ckpt_p = save_dir / "latest.pt"
        assert ckpt_p.exists()
        raw = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
        assert int(raw["obs_dim"]) == V5_OBS_DIM + 1 == 1103
        assert raw["has_ep_locked_feature"] is True
        rows = [json.loads(ln) for ln in jsonl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 1 and "rand_lock_prob" in rows[0] and rows[0]["rand_lock_prob"] == 1.0
        assert rows[0]["rand_lock_active_frac"] > 0.5

        # Reload with eval_v5_scoreboard._load_v5_for_eval and verify seamless 1102-dim inference
        dev_cpu = torch.device("cpu")
        m_eval, meta_eval = _load_v5_for_eval(
            ckpt_p, dev_cpu, torch.float32, expected_sim_hash=sim_h, allow_hash_mismatch=False
        )
        assert m_eval.obs_dim == 1103 and m_eval.has_ep_locked_feature is True
        assert meta_eval["has_ep_locked_feature"] is True

        torch.manual_seed(99)
        obs_1102 = torch.randn(4, V5_OBS_DIM, dtype=torch.float32)
        obs_1103_zero = torch.cat((obs_1102, torch.zeros(4, 1, dtype=torch.float32)), dim=1)
        h0 = m_eval.init_hidden(4, dev_cpu, dtype=torch.float32)
        hc0 = m_eval.init_critic_hidden(4, dev_cpu, dtype=torch.float32)
        with torch.no_grad():
            tl_pad, _, hn_pad = m_eval.forward_actor_step(obs_1102, h0)
            tl_exp, _, hn_exp = m_eval.forward_actor_step(obs_1103_zero, h0)
            v_pad, _ = m_eval.forward_critic_step(obs_1102, hc0)
            v_exp, _ = m_eval.forward_critic_step(obs_1103_zero, hc0)
        assert (tl_pad - tl_exp).abs().max().item() == 0.0
        assert (hn_pad - hn_exp).abs().max().item() == 0.0
        assert (v_pad - v_exp).abs().max().item() == 0.0

        # Also verify dropping ep_locked_feature when warm-starting an unlocked 1102-dim run has 0.00e+00 drift!
        m_drop, _ = load_v5_model(
            str(ckpt_p), dev_cpu, target_obs_dim=V5_OBS_DIM, expected_sim_hash=sim_h, drop_ep_locked=True
        )
        m_drop.eval()
        assert m_drop.obs_dim == 1102 and m_drop.has_ep_locked_feature is False
        with torch.no_grad():
            tl_drop, _, _ = m_drop.forward_actor_step(obs_1102, h0)
            v_drop, _ = m_drop.forward_critic_step(obs_1102, hc0)
        assert (tl_drop - tl_exp).abs().max().item() == 0.0
        assert (v_drop - v_exp).abs().max().item() == 0.0


# =============================================================================
# 7. R9 Regression Tests: Main Initializer, V5 Mask Provenance & Gen 3-4 Resume
# =============================================================================


def test_r9_select_main_init_member_and_mask_provenance() -> None:
    # 1. _get_sim_provenance returns arch-specific mask version
    data_abs = str(REPO_ROOT / "data")
    map_abs = str(REPO_ROOT / "data" / "maps" / "offside.toml")
    sim_v5, mask_v5 = _get_sim_provenance(data_abs, map_abs, arch="v5")
    sim_v4, mask_v4 = _get_sim_provenance(data_abs, map_abs, arch="v4")
    assert sim_v5 == sim_v4 == str(btdb_env.sim_hash(data_abs, [map_abs]))
    assert mask_v5 == str(btdb_env.V5_MASK_VERSION)
    assert mask_v4 == str(btdb_env.V4_MASK_VERSION)
    assert mask_v5 != mask_v4

    # 2. Gen-2-like payoff where brittle exp_g2_cross dominates Nash (0.57) and mains have 0.0
    #    -> prefers role == "main" and breaks all-0.0 tie by highest mean WR vs pool -> v5_psro_g2_s1
    pop = [
        {"name": "v5_3b_search", "path": "p/3b.pt", "role": "anchor", "is_anchor": True, "generation": 0},
        {"name": "exp_g1_self", "path": "p/e1.pt", "role": "exploiter_self", "is_anchor": False, "generation": 1},
        {"name": "v5_psro_g2_s1", "path": "p/g2_s1.pt", "role": "main", "is_anchor": False, "generation": 2},
        {"name": "v5_psro_g2_s2", "path": "p/g2_s2.pt", "role": "main", "is_anchor": False, "generation": 2},
        {"name": "exp_g2_self", "path": "p/e2s.pt", "role": "exploiter_self", "is_anchor": False, "generation": 2},
        {"name": "exp_g2_cross", "path": "p/e2c.pt", "role": "exploiter_cross", "is_anchor": False, "generation": 2},
    ]
    # Construct antisymmetric H2H matrix where g2_s1 has higher mean WR than g2_s2
    M = np.full((6, 6), 0.5, dtype=np.float64)
    pairs = {
        (0, 1): 0.10, (0, 2): 0.05, (0, 3): 0.12, (0, 4): 0.08, (0, 5): 0.65,
        (1, 2): 0.06, (1, 3): 0.08, (1, 4): 0.12, (1, 5): 0.68,
        (2, 3): 0.56, (2, 4): 0.45, (2, 5): 0.05,
        (3, 4): 0.40, (3, 5): 0.04,
        (4, 5): 0.39,
    }
    for (i, j), v in pairs.items():
        M[i, j] = v
        M[j, i] = 1.0 - v
    w_gen2 = np.array([0.0, 0.16, 0.0, 0.0, 0.27, 0.57], dtype=np.float64)
    chosen, info = select_main_init_member(pop, w_gen2, M)
    assert chosen["name"] == "v5_psro_g2_s1", info
    assert info["role"] == "main" and info["candidate_pool"] == "main"
    assert info["nash_weight"] == 0.0
    assert abs(info["mean_wr_vs_pool"] - 0.59) < 1e-6, info

    # 3. Positive Nash weight among mains beats higher mean WR main with 0.0 Nash weight
    w_main_pos = np.array([0.0, 0.0, 0.0, 0.25, 0.25, 0.50], dtype=np.float64)
    chosen_pos, info_pos = select_main_init_member(pop, w_main_pos, M)
    assert chosen_pos["name"] == "v5_psro_g2_s2", info_pos
    assert abs(info_pos["nash_weight"] - 0.25) < 1e-6

    # 4. Fallback to anchor when no mains exist; fallback to all when no anchors/mains exist
    anchors_only = [
        {"name": "anc_a", "path": "a.pt", "role": "anchor", "is_anchor": True, "generation": 0},
        {"name": "anc_b", "path": "b.pt", "role": "anchor", "is_anchor": True, "generation": 0},
        {"name": "exp_0", "path": "e.pt", "role": "exploiter_self", "is_anchor": False, "generation": 1},
    ]
    M3 = np.array([[0.5, 0.3, 0.2], [0.7, 0.5, 0.4], [0.8, 0.6, 0.5]], dtype=np.float64)
    chosen_anc, info_anc = select_main_init_member(anchors_only, np.array([0.0, 0.0, 1.0]), M3)
    assert chosen_anc["name"] == "anc_b" and info_anc["candidate_pool"] == "anchor", info_anc

    exps_only = [
        {"name": "exp_a", "path": "a.pt", "role": "exploiter_self", "generation": 1},
        {"name": "exp_b", "path": "b.pt", "role": "exploiter_cross", "generation": 2},
    ]
    M2 = np.array([[0.5, 0.4], [0.6, 0.5]], dtype=np.float64)
    chosen_exp, info_exp = select_main_init_member(exps_only, np.array([0.3, 0.7]), M2)
    assert chosen_exp["name"] == "exp_b" and info_exp["candidate_pool"] == "all", info_exp

    # 5. Deterministic tie-break on exact equal Nash weight and mean WR: newest generation, then label
    tie_pop = [
        {"name": "m_g1_a", "path": "a.pt", "role": "main", "generation": 1},
        {"name": "m_g2_b", "path": "b.pt", "role": "main", "generation": 2},
        {"name": "m_g2_a", "path": "c.pt", "role": "main", "generation": 2},
    ]
    M_tie = np.full((3, 3), 0.5, dtype=np.float64)
    chosen_tie, _ = select_main_init_member(tie_pop, np.array([0.0, 0.0, 0.0]), M_tie)
    assert chosen_tie["name"] == "m_g2_a"

    # 6. Verify against actual migrated logs/v5_nash_psro_r8/payoff_gen2_end.json if present
    p2_path = REPO_ROOT / "logs" / "v5_nash_psro_r8" / "payoff_gen2_end.json"
    sc_path = REPO_ROOT / "logs" / "v5_nash_psro_r8" / "scorecard.json"
    if p2_path.exists() and sc_path.exists():
        p2 = json.loads(p2_path.read_text(encoding="utf-8"))
        sc = json.loads(sc_path.read_text(encoding="utf-8"))
        assert p2["env"]["mask_version"] == str(btdb_env.V5_MASK_VERSION)
        assert sc["env"]["mask_version"] == str(btdb_env.V5_MASK_VERSION)
        # Use Gen 2 end population matching payoff_gen2_end.json even after Gen 3-4+ complete
        if len(sc.get("generations", [])) >= 3:
            real_pop = sc["generations"][2]["population_start"]
        else:
            real_pop = sc["final_population"]
        names_r = [e["name"] for e in real_pop]
        k_r = len(names_r)
        M_r = np.full((k_r, k_r), 0.5, dtype=np.float64)
        for i in range(k_r):
            for j in range(k_r):
                if i != j:
                    M_r[i, j] = float(p2["h2h"]["matrix"][names_r[i]][names_r[j]]["wr_pct"]) / 100.0
        w_r = np.array([float(p2["h2h"]["nash"]["weights"][nm]) for nm in names_r], dtype=np.float64)
        chosen_r, info_r = select_main_init_member(real_pop, w_r, M_r)
        assert chosen_r["role"] == "main" and chosen_r["name"] != "exp_g2_cross", info_r
        # Exact off-diagonal mean WR in real Gen 2 End: g2_s2 (75.99%) > g2_s1 (71.58%)
        assert chosen_r["name"] == "v5_psro_g2_s2", info_r
        assert abs(info_r["mean_wr_vs_pool"] - 0.759861) < 1e-4, info_r


def test_r9_resume_gen3_4_cache_migration_and_45_hits() -> None:
    from rl.nash_psro import sha256_file

    data_abs = str(REPO_ROOT / "data")
    map_abs = str(REPO_ROOT / "data" / "maps" / "offside.toml")
    sim_h, mask_v5 = _get_sim_provenance(data_abs, map_abs, arch="v5")
    mask_v4 = str(btdb_env.V4_MASK_VERSION)
    assert mask_v5 == str(btdb_env.V5_MASK_VERSION)

    # Check tail5_mean_wr_pct in check_exploiter_hygiene
    h_tail = check_exploiter_hygiene(
        [
            {"upd": 100, "wr_pct": 50.0, "avg_r": 12.0, "ep": 200},
            {"upd": 610, "wr_pct": 98.0, "avg_r": 12.0, "ep": 200},
            {"upd": 620, "wr_pct": 99.0, "avg_r": 12.0, "ep": 200},
            {"upd": 630, "wr_pct": 99.0, "avg_r": 12.0, "ep": 200},
            {"upd": 640, "wr_pct": 98.0, "avg_r": 12.0, "ep": 200},
            {"upd": 650, "wr_pct": 36.0, "avg_r": 12.0, "ep": 200},
        ]
    )
    assert abs(h_tail["tail5_mean_wr_pct"] - 86.0) < 1e-6 and h_tail["final_wr_pct"] == 36.0

    # Build a synthetic 2-gen 10-member completed PSRO run in a temp dir,
    # populate its 45-pair cache with legacy V4_MASK_VERSION, migrate it in place to V5_MASK_VERSION,
    # and resume with `--generations 4 --dry-run` -> verify 45/45 cache hits (0 misses for Gen 1-2 & Gen 3 pre)
    # and Gen 3 `main_init_ckpt == v5_psro_g2_s1`!
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        work_dir = td_p / "work"
        log_dir = td_p / "logs"
        seed_dir = work_dir / "seed_v5_pool"
        seed_dir.mkdir(parents=True)
        markers_dir = log_dir / "markers"
        markers_dir.mkdir(parents=True)
        exp_evals_dir = log_dir / "exp_evals"
        exp_evals_dir.mkdir(parents=True)

        # Create the 10 population checkpoint files + exp_g1_cross (not admitted)
        member_specs = [
            ("v5_3b_search", seed_dir / "v5_3b_search.pt"),
            ("v5_3c_sparring", seed_dir / "v5_3c_sparring.pt"),
            ("v5_multiwait", seed_dir / "v5_multiwait.pt"),
            ("v5_psro_g1_s1", work_dir / "v5_psro_g1_s1" / "latest.pt"),
            ("v5_psro_g1_s2", work_dir / "v5_psro_g1_s2" / "latest.pt"),
            ("exp_g1_self", work_dir / "exp_g1_self" / "latest.pt"),
            ("v5_psro_g2_s1", work_dir / "v5_psro_g2_s1" / "latest.pt"),
            ("v5_psro_g2_s2", work_dir / "v5_psro_g2_s2" / "latest.pt"),
            ("exp_g2_self", work_dir / "exp_g2_self" / "latest.pt"),
            ("exp_g2_cross", work_dir / "exp_g2_cross" / "latest.pt"),
        ]
        shas_by_name = {}
        for idx, (nm, fp) in enumerate(member_specs):
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_bytes(f"ckpt_bytes_{idx}_{nm}".encode("utf-8"))
            shas_by_name[nm] = sha256_file(fp)
        exp_g1_cross_ckpt = work_dir / "exp_g1_cross" / "latest.pt"
        exp_g1_cross_ckpt.parent.mkdir(parents=True, exist_ok=True)
        exp_g1_cross_ckpt.write_bytes(b"ckpt_bytes_exp_g1_cross")

        # Write clean train_metrics.jsonl for all 4 Gen 1-2 exploiters
        for ex_nm in ("exp_g1_self", "exp_g1_cross", "exp_g2_self", "exp_g2_cross"):
            (work_dir / ex_nm / "train_metrics.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"update": 100, "wr_pct": 55.0, "avg_round": 13.0, "ep_window": 200}),
                        json.dumps({"update": 650, "wr_pct": 85.0, "avg_round": 13.2, "ep_window": 200}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

        # Build a 10x10 payoff matrix where:
        #   - Gen 1 post-main Nash = 100% g1_s1; exp_g1_self beats g1_s1 (90%), exp_g1_cross loses (40%)
        #   - Gen 2 post-main Nash = 100% g2_s1; exp_g2_self beats g2_s1 (78%), exp_g2_cross beats g2_s1 (98%)
        #   - Gen 2 End Nash has RPS cycle among exp_g1_self / exp_g2_self / exp_g2_cross (~0.57 on exp_g2_cross)
        #   - Among mains (all 0.0 Nash weight), v5_psro_g2_s1 has the HIGHEST mean WR vs the 10-member pool!
        names10 = [nm for nm, _ in member_specs]
        idx_of = {nm: i for i, nm in enumerate(names10)}
        M10 = np.full((10, 10), 0.5, dtype=np.float64)

        def _set_wr(a: str, b: str, wr_ab: float) -> None:
            ia, ib = idx_of[a], idx_of[b]
            M10[ia, ib] = wr_ab
            M10[ib, ia] = 1.0 - wr_ab

        # Anchors
        _set_wr("v5_3c_sparring", "v5_3b_search", 0.67)
        _set_wr("v5_3c_sparring", "v5_multiwait", 0.69)
        _set_wr("v5_3b_search", "v5_multiwait", 0.57)
        # Gen 1 mains beat anchors; g1_s1 > g1_s2
        for anc in ("v5_3b_search", "v5_3c_sparring", "v5_multiwait"):
            _set_wr("v5_psro_g1_s1", anc, 0.75)
            _set_wr("v5_psro_g1_s2", anc, 0.65)
        _set_wr("v5_psro_g1_s1", "v5_psro_g1_s2", 0.63)
        # exp_g1_self beats all 5 prior members
        for prev in names10[:5]:
            _set_wr("exp_g1_self", prev, 0.90)
        # Gen 2 mains beat all 6 prior members; g2_s1 beats g2_s2 (0.58)
        for prev in names10[:6]:
            _set_wr("v5_psro_g2_s1", prev, 0.95)
            _set_wr("v5_psro_g2_s2", prev, 0.90)
        _set_wr("v5_psro_g2_s1", "v5_psro_g2_s2", 0.58)
        # exp_g2_self beats all 8 prior members (stronger vs g2_s2 so g2_s1 keeps higher mean WR!)
        for prev in names10[:6]:
            _set_wr("exp_g2_self", prev, 0.88)
        _set_wr("exp_g2_self", "v5_psro_g2_s1", 0.62)
        _set_wr("exp_g2_self", "v5_psro_g2_s2", 0.85)
        # exp_g2_cross creates RPS cycle: beats g2_s1/g2_s2/exp_g2_self, loses to exp_g1_self/3b/multiwait
        _set_wr("exp_g2_cross", "v5_3b_search", 0.36)
        _set_wr("exp_g2_cross", "v5_3c_sparring", 0.75)
        _set_wr("exp_g2_cross", "v5_multiwait", 0.24)
        _set_wr("exp_g2_cross", "v5_psro_g1_s1", 0.86)
        _set_wr("exp_g2_cross", "v5_psro_g1_s2", 0.63)
        _set_wr("exp_g2_cross", "exp_g1_self", 0.32)
        _set_wr("exp_g2_cross", "v5_psro_g2_s1", 0.98)
        _set_wr("exp_g2_cross", "v5_psro_g2_s2", 0.95)
        _set_wr("exp_g2_cross", "exp_g2_self", 0.61)

        # Populate all 45 pairs into cache under LEGACY mask_v4, then migrate to mask_v5!
        cache_p = log_dir / "payoff_matrix.json"
        cache = PayoffMatrixCache(cache_p)
        games = 400
        seed_start, seed_end = 110001, 110200
        for i in range(10):
            for j in range(i + 1, 10):
                wr = float(M10[i, j])
                w = int(round(wr * games))
                cache.put_symmetric_pair(
                    shas_by_name[names10[i]],
                    shas_by_name[names10[j]],
                    sim_h,
                    mask_v4,
                    games,
                    seed_start,
                    seed_end,
                    {"w": w, "d": 0, "l": games - w, "avg_r": 13.0, "r20_pct": 0.0, "upg_farm_p1": 0.0, "net_max_20": 0.0},
                )
        cache.save()

        shas10 = [shas_by_name[nm] for nm in names10]
        assert len(cache.missing_pairs(shas10, sim_h, mask_v5, games, seed_start, seed_end)) == 45
        migrated = cache.migrate_mask_version(mask_v4, mask_v5, auto_save=True)
        assert migrated == 90
        cache_check = PayoffMatrixCache(cache_p)
        assert len(cache_check.missing_pairs(shas10, sim_h, mask_v5, games, seed_start, seed_end)) == 0
        assert mask_v4 not in cache_p.read_text(encoding="utf-8")

        # Helper to write a .done_ marker and exp_eval JSON
        def _mark(stage: str) -> None:
            (markers_dir / f".done_{stage}.json").write_text(json.dumps({"stage": stage}), encoding="utf-8")

        def _write_exp_eval(stage: str, wr_pct: float) -> None:
            _mark(stage)
            aw = int(round((wr_pct / 100.0) * games))
            payload = {
                "h2h": {
                    "pairs": [
                        {
                            "a_wins": aw,
                            "draws": 0,
                            "b_wins": games - aw,
                            "wr_pct": wr_pct,
                            "ci_lo_pct": max(0.0, wr_pct - 4.0),
                            "ci_hi_pct": min(100.0, wr_pct + 4.0),
                            "avg_round": 12.5,
                        }
                    ]
                }
            }
            (exp_evals_dir / f"{stage}.json").write_text(json.dumps(payload), encoding="utf-8")

        # Mark all Gen 1 and Gen 2 training/canary/exp_eval stages as completed
        for st in (
            "g1_train_v5_psro_g1_s1", "g1_train_v5_psro_g1_s2",
            "g1_train_exp_g1_self", "g1_train_exp_g1_cross", "g1_canary_baked_w",
            "g2_train_v5_psro_g2_s1", "g2_train_v5_psro_g2_s2",
            "g2_train_exp_g2_self", "g2_train_exp_g2_cross", "g2_canary_baked_w",
        ):
            _mark(st)
        for mem in names10[:5]:
            _write_exp_eval(f"g1_exp_eval_exp_g1_self_vs_{mem}", 100.0 * float(M10[idx_of["exp_g1_self"], idx_of[mem]]))
            _write_exp_eval(f"g1_exp_eval_exp_g1_cross_vs_{mem}", 40.0)
        for mem in names10[:8]:
            _write_exp_eval(f"g2_exp_eval_exp_g2_self_vs_{mem}", 100.0 * float(M10[idx_of["exp_g2_self"], idx_of[mem]]))
            _write_exp_eval(f"g2_exp_eval_exp_g2_cross_vs_{mem}", 100.0 * float(M10[idx_of["exp_g2_cross"], idx_of[mem]]))

        # Resume with --generations 4 --dry-run!
        rep = run_orchestrator(
            psro_parse_args(
                [
                    "--arch", "v5",
                    "--generations", "4",
                    "--updates-per-gen", "1000",
                    "--seeds", "101", "202",
                    "--enable-multi-wait",
                    "--rollout-steps", "256",
                    "--gae-lambda", "0.998",
                    "--seed-pool-dir", str(seed_dir),
                    "--eval-games", "400",
                    "--search-every", "0",
                    "--work-dir", str(work_dir),
                    "--log-dir", str(log_dir),
                    "--dry-run",
                ]
            )
        )
        assert rep["env"]["mask_version"] == mask_v5
        g1, g2, g3, _ = rep["generations"]
        # Zero re-runs & zero cache misses for Gen 1, Gen 2, and Gen 3 pre-main (45/45 hits!)
        g1_g2_cmds = [c for c in rep["commands"] if c["stage"].startswith("g1_") or c["stage"].startswith("g2_")]
        assert all(c["skipped"] for c in g1_g2_cmds), [c["stage"] for c in g1_g2_cmds if not c["skipped"]]
        assert g1["cache_misses"] == 0 and g2["cache_misses"] == 0
        assert g3["pre_cache_hits"] == 45 and g3["pre_cache_misses"] == 0
        assert [e["name"] for e in g3["population_start"]] == names10
        assert g3["nash"]["weights"]["exp_g2_cross"] > 0.45
        assert g3["nash"]["weights"]["v5_psro_g2_s1"] == 0.0
        # Gen 3 main initializer MUST be v5_psro_g2_s1 (NOT exp_g2_cross!)
        assert g3["main_init"]["name"] == "v5_psro_g2_s1", g3["main_init"]
        g3_s1_cmd = next(c["cmd"] for c in rep["commands"] if c["stage"] == "g3_train_v5_psro_g3_s1")
        assert Path(g3_s1_cmd[g3_s1_cmd.index("--init-ckpt") + 1]) == work_dir / "v5_psro_g2_s1" / "latest.pt"
        assert g3_s1_cmd[g3_s1_cmd.index("--payoff-json") + 1].endswith("payoff_gen3.json")


# =============================================================================
# 8. R10 Tests: QRE Equilibrium, Cross-Basin Fix, Distinct Seed Inits & Pure-RL Eps
# =============================================================================


def _load_payoff_matrix_from_json(path: Path):
    raw = json.loads(path.read_text(encoding="utf-8"))
    names = [c["meta"]["label"] for c in raw["checkpoints"]]
    mat = raw["h2h"]["matrix"]
    k = len(names)
    W = np.full((k, k), 0.5, dtype=np.float64)
    for i in range(k):
        for j in range(k):
            if i != j:
                W[i, j] = float(mat[names[i]][names[j]]["wr_pct"]) / 100.0
    return names, W, raw


def test_r10_qre_equilibrium_convergence_symmetry_monotonicity_and_export() -> None:
    # 1. RPS symmetry: exact [1/3, 1/3, 1/3] for every tau > 0
    rps = np.array(
        [
            [0.5, 0.0, 1.0],
            [1.0, 0.5, 0.0],
            [0.0, 1.0, 0.5],
        ],
        dtype=np.float64,
    )
    for tau in (0.005, 0.05, 0.25, 1.0):
        q = solve_qre_equilibrium(rps, tau=tau)
        assert np.allclose(q.weights, np.full(3, 1.0 / 3.0), atol=1e-10), q
        assert q.fixed_point_residual is not None and q.fixed_point_residual < 1e-8
        assert q.eff_support is not None and abs(q.eff_support - 3.0) < 1e-9
        assert q.exploitability < 1e-10

    # 2. Permutation equivariance on asymmetric 4x4 cyclic matrix
    a, b, c = 0.1, 0.3, 0.6
    A4 = np.array(
        [
            [0.0, a, -b, 0.4],
            [-a, 0.0, c, 0.5],
            [b, -c, 0.0, 0.2],
            [-0.4, -0.5, -0.2, 0.0],
        ],
        dtype=np.float64,
    )
    W4 = 0.5 * (A4 + 1.0)
    q4 = solve_qre_equilibrium(W4, tau=0.05)
    perm = [2, 0, 3, 1]
    W4_perm = W4[np.ix_(perm, perm)]
    q4_perm = solve_qre_equilibrium(W4_perm, tau=0.05)
    assert np.allclose(q4_perm.weights, q4.weights[perm], atol=1e-9)
    assert q4.fixed_point_residual is not None and q4.fixed_point_residual < 1e-8

    # 3. Verify on real Gen 4 payoff JSONs (`payoff_gen4_post_main.json` & `payoff_gen4_end.json`)
    p_pm = REPO_ROOT / "logs" / "v5_nash_psro_r8" / "payoff_gen4_post_main.json"
    p_end = REPO_ROOT / "logs" / "v5_nash_psro_r8" / "payoff_gen4_end.json"
    assert p_pm.exists() and p_end.exists(), "Missing Gen 4 payoff JSONs for QRE verification"

    names_pm, W_pm, _ = _load_payoff_matrix_from_json(p_pm)
    q_pm = solve_qre_equilibrium(W_pm, tau=0.05)
    assert q_pm.fixed_point_residual is not None and q_pm.fixed_point_residual < 1e-8
    assert q_pm.eff_support is not None and q_pm.eff_support > 2.0, q_pm.eff_support
    w_pm = dict(zip(names_pm, q_pm.weights.tolist()))
    assert abs(100.0 * w_pm["v5_psro_g4_s2"] - 48.18) < 0.25, w_pm
    assert abs(100.0 * w_pm["v5_psro_g4_s1"] - 36.87) < 0.25, w_pm
    assert abs(100.0 * w_pm["v5_psro_g3_s1"] - 8.31) < 0.25, w_pm
    assert abs(100.0 * w_pm["v5_psro_g3_s2"] - 3.89) < 0.25, w_pm

    names_end, W_end, _ = _load_payoff_matrix_from_json(p_end)
    q_end = solve_qre_equilibrium(W_end, tau=0.05)
    assert q_end.fixed_point_residual is not None and q_end.fixed_point_residual < 1e-8
    w_end = dict(zip(names_end, q_end.weights.tolist()))
    assert abs(100.0 * w_end["exp_g4_self"] - 69.86) < 0.25, w_end
    assert abs(100.0 * w_end["exp_g4_cross"] - 16.24) < 0.25, w_end
    # Exact Nash LP collapses to eff_support == 1.0 on Gen 4 end, while QRE restores multi-strategy support
    lp_end = solve_symmetric_nash(W_end, n_boot=0)
    assert lp_end.eff_support is not None and lp_end.eff_support < 1.01
    assert q_end.eff_support is not None and q_end.eff_support > 1.9
    q_end_06 = solve_qre_equilibrium(W_end, tau=0.06)
    assert q_end_06.eff_support is not None and q_end_06.eff_support > 2.0

    # 4. Monotonicity of eff_support as tau varies on BOTH Gen 4 matrices
    taus = (0.01, 0.03, 0.05, 0.06, 0.10, 0.25, 1.0)
    for tag, W_mat in (("post_main", W_pm), ("end", W_end)):
        effs = []
        for tau in taus:
            qr = solve_qre_equilibrium(W_mat, tau=tau)
            assert qr.fixed_point_residual is not None and qr.fixed_point_residual < 1e-8
            assert abs(float(qr.weights.sum()) - 1.0) < 1e-10
            assert np.all(qr.weights >= 0.0)
            assert np.allclose(qr.ev_vs_nash, W_mat @ qr.weights, atol=1e-10)
            effs.append(float(qr.eff_support))
        for a_e, b_e in zip(effs[:-1], effs[1:]):
            assert b_e >= a_e - 1e-9, f"Non-monotonic eff_support on {tag}: {effs}"
        assert effs[-1] > effs[0] + 5.0, f"Expected broad support at large tau on {tag}: {effs}"

    # 5. export_v5_payoff_json with meta_solver="qre" writes QRE weights to h2h.nash.weights
    #    and preserves exact Nash LP in meta.exact_nash_lp
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "payoff_qre.json"
        payload = export_v5_payoff_json(
            out_p,
            names_end,
            q_end.weights,
            W_end,
            meta={"solver": q_end.solver},
            meta_solver="qre",
            qre_tau=0.05,
            exact_nash_lp=lp_end.to_dict(names_end),
        )
        assert payload["meta"]["meta_solver"] == "qre"
        assert payload["meta"]["qre_tau"] == 0.05
        assert "exact_nash_lp" in payload["meta"]
        assert abs(payload["meta"]["exact_nash_lp"]["weights"]["exp_g4_self"] - 1.0) < 1e-6
        assert abs(payload["h2h"]["nash"]["weights"]["exp_g4_self"] - q_end.weights[names_end.index("exp_g4_self")]) < 1e-6
        assert abs(payload["h2h"]["nash"]["weights"]["exp_g4_cross"] - q_end.weights[names_end.index("exp_g4_cross")]) < 1e-6


def test_r10_cross_basin_init_fix_and_distinct_seed_inits_and_psro_flags() -> None:
    # 1. _select_cross_basin_init strictly enforces generation < current_gen (never returns g4_s2 when gen == 4!)
    p_pm = REPO_ROOT / "logs" / "v5_nash_psro_r8" / "payoff_gen4_post_main.json"
    names_pm, W_pm, _ = _load_payoff_matrix_from_json(p_pm)
    q_pm = solve_qre_equilibrium(W_pm, tau=0.05)

    def _infer_gen(nm: str) -> int:
        for g_i in (4, 3, 2, 1):
            if f"_g{g_i}_" in nm or f"_g{g_i}" in nm:
                return g_i
        return 0

    pop_g4_pm = [
        {
            "name": nm,
            "path": f"ckpt/{nm}.pt",
            "generation": _infer_gen(nm),
            "is_anchor": (_infer_gen(nm) == 0),
            "role": "anchor" if _infer_gen(nm) == 0 else ("exploiter_self" if nm.startswith("exp_") else "main"),
        }
        for nm in names_pm
    ]
    # Explicit current_gen=4 -> MUST skip v5_psro_g4_s2 (gen 4, 48.2% QRE!) and pick v5_psro_g3_s1 (gen 3, 8.3% QRE!)
    cross_qre = _select_cross_basin_init(pop_g4_pm, q_pm.weights, exclude_name="v5_psro_g4_s1", current_gen=4)
    assert cross_qre["name"] != "v5_psro_g4_s2", cross_qre
    assert int(cross_qre["generation"]) < 4, cross_qre
    assert cross_qre["name"] == "v5_psro_g3_s1", cross_qre

    # Also verify inferred current_gen (current_gen=None) still forbids twin seed g4_s2
    cross_inf = _select_cross_basin_init(pop_g4_pm, q_pm.weights, exclude_name="v5_psro_g4_s1")
    assert cross_inf["name"] == "v5_psro_g3_s1" and int(cross_inf["generation"]) < 4

    # Even when exact Nash LP puts 100% weight on g4_s2 and 0% on all earlier gens -> MUST NOT pick g4_s2!
    w_only_g4_s2 = np.zeros(len(pop_g4_pm), dtype=np.float64)
    w_only_g4_s2[names_pm.index("v5_psro_g4_s2")] = 1.0
    cross_lp = _select_cross_basin_init(pop_g4_pm, w_only_g4_s2, exclude_name="v5_psro_g4_s1", current_gen=4)
    assert cross_lp["name"] != "v5_psro_g4_s2" and int(cross_lp["generation"]) < 4, cross_lp

    # 2. select_seed_init_members with --distinct-seed-inits on real Gen 4 end:
    #    R12 Bug C: strictly forbids role.startswith("exploiter") -> picks top-2 mains (g4_s1, g3_s2), NOT exp_g4_self!
    p_end = REPO_ROOT / "logs" / "v5_nash_psro_r8" / "payoff_gen4_end.json"
    names_end, W_end, _ = _load_payoff_matrix_from_json(p_end)
    q_end = solve_qre_equilibrium(W_end, tau=0.05)
    pop_g4_end = [
        {
            "name": nm,
            "path": f"ckpt/{nm}.pt",
            "generation": _infer_gen(nm),
            "is_anchor": (_infer_gen(nm) == 0),
            "role": "anchor" if _infer_gen(nm) == 0 else ("exploiter_self" if nm.startswith("exp_") else "main"),
        }
        for nm in names_end
    ]
    same_inits = select_seed_init_members(pop_g4_end, q_end, W_end, num_seeds=2, distinct_seed_inits=False)
    assert same_inits[0][0]["name"] == same_inits[1][0]["name"] == "v5_psro_g4_s1"

    dist_inits = select_seed_init_members(pop_g4_end, q_end, W_end, num_seeds=2, distinct_seed_inits=True)
    assert dist_inits[0][0]["name"] == "v5_psro_g4_s1", dist_inits[0][1]
    assert dist_inits[1][0]["name"] == "v5_psro_g3_s2", dist_inits[1][1]
    assert all(not m["role"].startswith("exploiter") for m, _ in dist_inits), dist_inits

    # 3. End-to-end dry-run with --meta-solver qre, --league-frac 0.75, --no-dual-selfplay, --distinct-seed-inits
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        rep = run_orchestrator(
            psro_parse_args(
                [
                    "--arch", "v5",
                    "--generations", "2",
                    "--updates-per-gen", "100",
                    "--seeds", "701", "702",
                    "--meta-solver", "qre",
                    "--qre-tau", "0.05",
                    "--league-frac", "0.75",
                    "--no-dual-selfplay",
                    "--distinct-seed-inits",
                    "--type-explore-eps", "0.03",
                    "--type-explore-eps-end", "0.0",
                    "--work-dir", str(td_p / "w"),
                    "--log-dir", str(td_p / "l"),
                    "--dry-run",
                ]
            )
        )
        assert rep["config"]["meta_solver"] == "qre"
        assert rep["config"]["qre_tau"] == 0.05
        assert rep["config"]["league_frac"] == 0.75
        assert rep["config"]["no_dual_selfplay"] is True
        assert rep["config"]["distinct_seed_inits"] is True

        pj1 = json.loads((td_p / "l" / "payoff_gen1.json").read_text(encoding="utf-8"))
        assert pj1["meta"]["meta_solver"] == "qre"
        assert "exact_nash_lp" in pj1["meta"]
        assert pj1["h2h"]["nash"]["solver"] == "qre_tau0.05"

        main_cmds = [c["cmd"] for c in rep["commands"] if c["stage"].startswith("g1_train_v5_psro_")]
        assert len(main_cmds) == 2
        for mc in main_cmds:
            assert mc[mc.index("--league-frac") + 1] == "0.75"
            assert "--no-dual-selfplay" in mc
            assert mc[mc.index("--type-explore-eps") + 1] == "0.03"
            assert mc[mc.index("--type-explore-eps-end") + 1] == "0"
        # Distinct seed inits on Gen 1 anchors -> s1 and s2 initialize from distinct checkpoints!
        assert main_cmds[0][main_cmds[0].index("--init-ckpt") + 1] != main_cmds[1][main_cmds[1].index("--init-ckpt") + 1]

        # Cross-basin exploiter in Gen 1 & Gen 2 MUST initialize from strictly earlier generation!
        g2_exp_cross = next(ex for ex in rep["generations"][1]["exploiters"] if ex["basin"] == "cross")
        assert not g2_exp_cross["init_from"].startswith("v5_psro_g2_"), g2_exp_cross


def test_r10_v5_type_explore_eps_math_and_cpu_training() -> None:
    # 1. Schedule helper tests
    assert compute_type_explore_eps(0, 0.03, -1.0, 0, 0, 1000) == 0.03
    assert compute_type_explore_eps(999, 0.03, -1.0, 0, 0, 1000) == 0.03
    assert abs(compute_type_explore_eps(0, 0.03, 0.0, 0, 0, 1000) - 0.03) < 1e-12
    assert abs(compute_type_explore_eps(500, 0.03, 0.0, 0, 0, 1000) - 0.015) < 1e-12
    assert abs(compute_type_explore_eps(1000, 0.03, 0.0, 0, 0, 1000) - 0.0) < 1e-12
    assert abs(compute_type_explore_eps(100, 0.04, 0.01, 200, 500, 1000) - 0.04) < 1e-12
    assert abs(compute_type_explore_eps(350, 0.04, 0.01, 200, 500, 1000) - 0.025) < 1e-12
    assert abs(compute_type_explore_eps(600, 0.04, 0.01, 200, 500, 1000) - 0.01) < 1e-12

    # 2. Exact 0.00e+00 parity when cur_eps == 0.0 (None, float 0.0, and 0-D tensor 0.0)
    torch.manual_seed(777)
    B = 16
    logits = torch.randn(B, V5_NUM_TYPES, dtype=torch.float32)
    mask = torch.zeros(B, V5_NUM_TYPES, dtype=torch.bool)
    mask[:, 0] = True   # Wait1
    mask[:, 3] = True   # PlaceDart
    mask[:, 4] = True   # PlaceFarm
    mask[:, 5] = True   # PlaceAce
    mask[:, 28:36] = True  # 8 sends -> total 12 legal actions
    num_legal = 12
    # Dead PlaceFarm logit (-12.85 nats below Wait1=0.0)
    logits[:, 0] = 0.0
    logits[:, 4] = -12.85

    lp_none, lp_raw_none, sl_none = _masked_mixed_log_probs(logits, mask, explore_eps=None)
    lp_f0, lp_raw_f0, sl_f0 = _masked_mixed_log_probs(logits, mask, explore_eps=0.0)
    lp_t0, lp_raw_t0, sl_t0 = _masked_mixed_log_probs(logits, mask, explore_eps=torch.zeros((), dtype=torch.float32))
    assert (lp_none - lp_f0).abs().max().item() == 0.0
    assert (lp_none - lp_t0).abs().max().item() == 0.0
    assert (lp_raw_none - lp_raw_t0).abs().max().item() == 0.0
    assert (sl_none - sl_t0).abs().max().item() == 0.0

    act_check = torch.full((B,), 4, dtype=torch.int64)
    old_lp0, ent0 = _masked_logp_and_ent(logits, mask, act_check, explore_eps=None)
    new_lp0_f, ent0_f = _masked_logp_and_ent(logits, mask, act_check, explore_eps=0.0)
    new_lp0_t, ent0_t = _masked_logp_and_ent(logits, mask, act_check, explore_eps=torch.tensor(0.0))
    assert (old_lp0 - new_lp0_f).abs().max().item() == 0.0
    assert (old_lp0 - new_lp0_t).abs().max().item() == 0.0
    assert (ent0 - ent0_t).abs().max().item() == 0.0

    # 3. cur_eps = 0.03 lifts -12.85-nat dead PlaceFarm logit to P(PlaceFarm | legal) >= 0.03 / num_legal
    #    with strictly 0 probability on illegal actions and exact PPO new_logp - old_logp == 0.0 on epoch 0!
    eps = 0.03
    eps_t = torch.tensor(eps, dtype=torch.float32)
    lp_mix_f, _, _ = _masked_mixed_log_probs(logits, mask, explore_eps=eps)
    lp_mix_t, _, _ = _masked_mixed_log_probs(logits, mask, explore_eps=eps_t)
    assert (lp_mix_f - lp_mix_t).abs().max().item() == 0.0

    probs_mix = lp_mix_t.exp()
    probs_raw = lp_raw_none.exp()
    # Dead PlaceFarm raw prob is tiny (~2e-6), mixed prob must be >= eps / num_legal
    assert float(probs_raw[:, 4].max().item()) < 1e-4
    min_floor = eps / float(num_legal)
    expected_farm_p = (1.0 - eps) * probs_raw[:, 4] + min_floor
    assert torch.all(probs_mix[:, 4] >= min_floor - 1e-7)
    assert (probs_mix[:, 4] - expected_farm_p).abs().max().item() < 1e-6
    # Illegal actions strictly 0 probability, legal probs sum to 1.0
    assert probs_mix[~mask].abs().max().item() == 0.0
    assert (probs_mix.sum(dim=-1) - 1.0).abs().max().item() < 1e-5

    # Sample via _masked_sample (both float and 0-D tensor) and verify epoch-0 PPO new_logp - old_logp == 0.0!
    torch.manual_seed(123)
    act_s, old_lp_s = _masked_sample(logits, mask, greedy=False, explore_eps=eps_t)
    assert bool(mask.gather(1, act_s.unsqueeze(1)).all().item())
    new_lp_s, _ = _masked_logp_and_ent(logits, mask, act_s, explore_eps=eps)
    diff_lp = (new_lp_s - old_lp_s).abs().max().item()
    assert diff_lp == 0.0, f"Expected exact 0.0 epoch-0 logp diff, got {diff_lp}"

    # Verify _v5_oracle_step_static (CUDA-Graph static-shape path) on CPU with 0-D tensor eps_t!
    m_mini = V5DFAGruPolicy(
        obs_dim=V5_OBS_DIM,
        num_types=V5_NUM_TYPES,
        spatial_arch="oracle_ptr",
        z_dim=0,
        hidden=64,
        gru_dim=32,
        ptr_dim=16,
    )
    m_mini.eval()
    obs_cpu = torch.randn(B, V5_OBS_DIM, dtype=torch.float32)
    pmask_cpu = torch.zeros(B, 14, dtype=torch.int32)
    pbits_cpu = torch.ones(B, 3, 2, dtype=torch.int64)
    mids_cpu = torch.zeros(B, dtype=torch.int64)
    aw_cpu = torch.ones(B, dtype=torch.bool)
    h_cpu = m_mini.init_hidden(B, torch.device("cpu"), dtype=torch.float32)
    hc_cpu = m_mini.init_critic_hidden(B, torch.device("cpu"), dtype=torch.float32)
    static_keys = torch.randn(1, 3, 128, 16, dtype=torch.float32)
    cand_xy = torch.zeros(1, 3, 128, 2, dtype=torch.float32)
    bm64 = (torch.ones(64, dtype=torch.int64) << torch.arange(64, dtype=torch.int64))
    bm24 = (torch.ones(24, dtype=torch.int32) << torch.arange(24, dtype=torch.int32))
    at_st, _, lpt_st, _, _, _, _, _, _, tlog_st = _v5_oracle_step_static(
        m_mini, obs_cpu, obs_cpu, mask, pmask_cpu, pbits_cpu, mids_cpu, aw_cpu,
        h_cpu, hc_cpu, None, static_keys, cand_xy, bm64, bm24,
        compute_logp=True, amp_dtype=torch.float32, type_explore_eps=eps_t,
    )
    assert lpt_st is not None
    new_lp_st, _ = _masked_logp_and_ent(tlog_st, mask, at_st, explore_eps=eps)
    assert (new_lp_st - lpt_st).abs().max().item() == 0.0

    # 4. End-to-end 2-update CPU training smoke test with annealing --type-explore-eps
    data_abs = str(REPO_ROOT / "data")
    map_abs = str(REPO_ROOT / "data" / "maps" / "offside.toml")
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        save_dir = td_p / "eps_run"
        jsonl_p = save_dir / "train_metrics.jsonl"
        args_eps = v5_parse_args(
            [
                "--device", "cpu",
                "--data-dir", data_abs,
                "--map-paths", map_abs,
                "--spatial-arch", "oracle_ptr",
                "--save-dir", str(save_dir),
                "--log-jsonl", str(jsonl_p),
                "--num-envs", "8",
                "--rollout-steps", "4",
                "--updates", "2",
                "--minibatches", "2",
                "--ppo-epochs", "1",
                "--hidden", "64",
                "--gru-dim", "32",
                "--ptr-dim", "16",
                "--mode", "23",
                "--sim2real",
                "--search-every", "0",
                "--log-every", "1",
                "--save-every", "2",
                "--type-explore-eps", "0.03",
                "--type-explore-eps-end", "0.01",
                "--type-explore-eps-anneal-start", "0",
                "--type-explore-eps-anneal-end", "2",
                "--seed", "404",
            ]
        )
        prev_cwd = os.getcwd()
        try:
            os.chdir(td_p)
            run_v5_training(args_eps)
        finally:
            os.chdir(prev_cwd)
        rows = [json.loads(ln) for ln in jsonl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 2
        assert abs(rows[0]["type_explore_eps"] - 0.03) < 1e-6
        assert abs(rows[1]["type_explore_eps"] - 0.02) < 1e-6
        assert all(np.isfinite(r["pg_loss"]) and np.isfinite(r["kl"]) for r in rows)


# =============================================================================
# 9. Phase 1 Tests: Dual-View DFARef Anchor, Fork Ladder, Actor Eps & Multi-Map
# =============================================================================


def test_phase1_dual_view_dfa_ref_anchor_equilibrium() -> None:
    p_end = REPO_ROOT / "logs" / "v5_nash_psro_r8" / "payoff_gen4_end.json"
    assert p_end.exists(), "Missing Gen 4 end payoff JSON"
    names_neural, W_neural, _ = _load_payoff_matrix_from_json(p_end)
    k_n = len(names_neural)

    # Confirm baseline neural-only LP collapses 100% onto exp_g4_self (and QRE ~69.9%)
    lp_base = solve_symmetric_nash(W_neural, n_boot=0)
    qre_base = solve_qre_equilibrium(W_neural, tau=0.05)
    idx_self = names_neural.index("exp_g4_self")
    assert lp_base.weights[idx_self] > 0.99, lp_base.weights
    assert qre_base.weights[idx_self] > 0.65, qre_base.weights

    # Augment population with native Rust DfaReferenceBot anchor (`dfa_ref`)
    pop_full = [
        {
            "name": nm,
            "path": f"ckpt/{nm}.pt",
            "sha256": f"sha_{nm}",
            "generation": 4 if "g4" in nm else (3 if "g3" in nm else 0),
            "is_anchor": ("g" not in nm),
            "role": "exploiter_self" if nm.startswith("exp_") else ("main" if "psro_g" in nm else "anchor"),
        }
        for nm in names_neural
    ]
    dfa_entry = make_dfa_ref_entry("simhash_test_123")
    assert dfa_entry["name"] == DFA_REF_MEMBER_NAME
    assert dfa_entry["role"] == "fixed_bot_anchor"
    assert dfa_entry["is_anchor"] is True
    assert dfa_entry["sha256"] == "rust_bot:dfa_ref_v1:simhash_test_123"
    assert is_fixed_bot_member(dfa_entry) is True
    pop_full.append(dfa_entry)

    # Build (k_n + 1) x (k_n + 1) matrix where dfa_ref crushes pure rusher exp_g4_self (neural WR=18%)
    # while more macro/balanced policies fare better vs dfa_ref (neural WR=30-45%)
    W_full = np.full((k_n + 1, k_n + 1), 0.5, dtype=np.float64)
    W_full[:k_n, :k_n] = W_neural
    for i, nm in enumerate(names_neural):
        if nm == "exp_g4_self":
            wr_vs_bot = 0.18
        elif nm == "exp_g4_cross":
            wr_vs_bot = 0.32
        elif nm.startswith("v5_psro_g4_"):
            wr_vs_bot = 0.42
        else:
            wr_vs_bot = 0.28
        W_full[i, k_n] = wr_vs_bot
        W_full[k_n, i] = 1.0 - wr_vs_bot

    dual = solve_dual_view_equilibrium(pop_full, W_full, meta_solver="qre", qre_tau=0.05)
    assert dual["has_fixed_bot"] is True
    assert DFA_REF_MEMBER_NAME in dual["train_meta_weights"]
    assert dual["train_meta_weights"][DFA_REF_MEMBER_NAME] > 0.40, dual["train_meta_weights"]
    # Single-rusher exp_g4_self dominance MUST drop sharply (from 100% LP / 70% QRE -> <= 25%)!
    assert dual["train_meta_weights"]["exp_g4_self"] < 0.25, dual["train_meta_weights"]

    # Deployable neural-only QRE view MUST completely exclude dfa_ref and match exact neural-only QRE!
    assert DFA_REF_MEMBER_NAME not in dual["deploy_qre_weights"]
    assert dual["deploy_qre_names"] == names_neural
    assert abs(sum(dual["deploy_qre_weights"].values()) - 1.0) < 1e-9
    for i, nm in enumerate(names_neural):
        assert abs(dual["deploy_qre_weights"][nm] - float(qre_base.weights[i])) < 1e-8

    # Initializer selectors MUST NEVER return dfa_ref even when dfa_ref has highest weight!
    chosen_main, _ = select_main_init_member(pop_full, dual["train_meta"], W_full)
    assert not is_fixed_bot_member(chosen_main)
    chosen_seeds = select_seed_init_members(pop_full, dual["train_meta"], W_full, num_seeds=2, distinct_seed_inits=True)
    assert all(not is_fixed_bot_member(m) for m, _ in chosen_seeds)
    chosen_cross = _select_cross_basin_init(pop_full, dual["train_meta"].weights, exclude_name="v5_psro_g4_s1", current_gen=4)
    assert not is_fixed_bot_member(chosen_cross)


def test_phase1_fork_stage_scheduler_and_actor_adam_eps() -> None:
    # 1. compute_fork_prob linear & cosine schedules
    assert compute_fork_prob(0, 0.75, -1.0, 0, 100, 200, "linear") == 0.75
    assert compute_fork_prob(150, 0.75, -1.0, 0, 100, 200, "linear") == 0.75
    assert abs(compute_fork_prob(0, 0.8, 0.0, 0, 100, 200, "linear") - 0.8) < 1e-12
    assert abs(compute_fork_prob(50, 0.8, 0.0, 0, 100, 200, "linear") - 0.4) < 1e-12
    assert abs(compute_fork_prob(100, 0.8, 0.0, 0, 100, 200, "linear") - 0.0) < 1e-12
    assert abs(compute_fork_prob(50, 0.8, 0.0, 0, 100, 200, "cosine") - 0.4) < 1e-12
    assert abs(compute_fork_prob(25, 0.8, 0.0, 0, 100, 200, "cosine") - 0.8 * (0.5 * (1.0 + np.cos(np.pi * 0.25)))) < 1e-9

    # 2. _set_env_fork_archive_compat handles both include_bots-capable & legacy envs + clear_fork_archive
    class _NewEnv:
        def __init__(self):
            self.calls = []
        def set_fork_archive(self, snaps, prob, include_bots=False):
            self.calls.append(("set", len(snaps), prob, include_bots))
        def clear_fork_archive(self):
            self.calls.append(("clear",))

    class _LegacyEnv:
        def __init__(self):
            self.calls = []
        def set_fork_archive(self, snaps, prob):
            self.calls.append(("set_legacy", len(snaps), prob))
        def clear_fork_archive(self):
            self.calls.append(("clear",))

    ne = _NewEnv()
    _set_env_fork_archive_compat(ne, [1, 2, 3], 0.75, include_bots=True)
    _set_env_fork_archive_compat(ne, [1, 2, 3], 0.0, include_bots=True)
    assert ne.calls == [("set", 3, 0.75, True), ("clear",)], ne.calls

    le = _LegacyEnv()
    _set_env_fork_archive_compat(le, [1, 2], 0.5, include_bots=True)
    _set_env_fork_archive_compat(le, [], 0.5, include_bots=True)
    assert le.calls == [("set_legacy", 2, 0.5), ("clear",)], le.calls

    # 3. ForkStageScheduler unit tests + weighted archive preloading
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        a_path = td_p / "a.btdbarch"
        b_path = td_p / "b.btdbarch"
        stages_path = td_p / "stages.json"
        stages_cfg = [
            {
                "name": "bucket_a",
                "start_upd": 0,
                "end_upd": 200,
                "archives": [{"path": str(a_path), "weight": 1.0}],
                "prob_start": 0.75,
                "prob_end": 0.75,
                "type_explore_eps_start": 0.02,
                "type_explore_eps_end": 0.01,
                "ent_coef_start": 0.020,
                "ent_coef_end": 0.010,
                "lr_mult": 1.5,
            },
            {
                "name": "mix_ab",
                "start_upd": 200,
                "end_upd": 400,
                "archives": [{"path": str(a_path), "weight": 0.7}, {"path": str(b_path), "weight": 0.3}],
                "prob_start": 0.75,
                "prob_end": 0.0,
                "type_explore_eps_start": 0.01,
                "type_explore_eps_end": 0.0,
                "ent_coef_start": 0.010,
                "ent_coef_end": 0.005,
                "lr_mult": 1.0,
            },
        ]
        stages_path.write_text(json.dumps(stages_cfg), encoding="utf-8")
        sched = ForkStageScheduler.from_json(stages_path)
        assert sched.any_type_explore_eps() is True

        load_calls = []

        def _fake_loader(p: str):
            load_calls.append(Path(p).name)
            tag = Path(p).stem
            return [f"{tag}_{i}" for i in range(100)]

        counts = sched.preload_archives(_fake_loader, rng_seed=7)
        # Each unique file loaded strictly ONCE!
        assert sorted(load_calls) == ["a.btdbarch", "b.btdbarch"], load_calls
        assert counts[0] == 100
        # Stage 1 mixes 70% A / 30% B
        s1_snaps = sched.get_stage_snaps(1)
        a_share = sum(1 for x in s1_snaps if x.startswith("a_")) / float(len(s1_snaps))
        assert abs(a_share - 0.70) < 0.02, f"Expected ~70% A share, got {a_share:.3f}"

        r0 = sched.resolve(0)
        assert r0["stage_idx"] == 0 and abs(r0["fork_prob"] - 0.75) < 1e-9
        assert abs(r0["type_explore_eps"] - 0.02) < 1e-9
        assert abs(r0["ent_coef"] - 0.020) < 1e-9
        assert abs(r0["lr_mult"] - 1.5) < 1e-9

        r100 = sched.resolve(100)
        assert r100["stage_idx"] == 0 and abs(r100["type_explore_eps"] - 0.015) < 1e-9
        assert abs(r100["ent_coef"] - 0.015) < 1e-9

        r300 = sched.resolve(300)
        assert r300["stage_idx"] == 1 and abs(r300["fork_prob"] - 0.375) < 1e-9
        assert abs(r300["lr_mult"] - 1.0) < 1e-9

        r450 = sched.resolve(450)
        assert r450["stage_idx"] == 1 and abs(r450["fork_prob"] - 0.0) < 1e-9

        # 4. End-to-end 2-update CPU smoke test with --actor-adam-eps 1e-7 & --fork-stages-json
        from scripts.build_fork_archive import save_fork_archive

        data_abs = str(REPO_ROOT / "data")
        map_abs = str(REPO_ROOT / "data" / "maps" / "offside.toml")
        sim_h = str(btdb_env.sim_hash(data_abs, [map_abs]))
        env_tmp = btdb_env.VecOffsideEnv(data_abs, 4, 6, 20000, 21, 0.0, False, [map_abs], 0, True, False, 17)
        snap_bytes = bytes(env_tmp.snapshot_env(0).to_bytes())
        arch_real = td_p / "mini.btdbarch"
        save_fork_archive(arch_real, [(snap_bytes, 1, "test_snap")] * 4, sim_h, V5_OBS_DIM, [map_abs])

        st_cpu = td_p / "stages_cpu.json"
        st_cpu.write_text(
            json.dumps(
                [
                    {
                        "name": "s0_fork_on",
                        "start_upd": 0,
                        "end_upd": 1,
                        "archives": [{"path": str(arch_real), "weight": 1.0}],
                        "prob_start": 0.75,
                        "prob_end": 0.75,
                        "ent_coef_start": 0.02,
                        "ent_coef_end": 0.02,
                    },
                    {
                        "name": "s1_fork_off",
                        "start_upd": 1,
                        "end_upd": 2,
                        "archives": [{"path": str(arch_real), "weight": 1.0}],
                        "prob_start": 0.0,
                        "prob_end": 0.0,
                        "ent_coef_start": 0.01,
                        "ent_coef_end": 0.01,
                    },
                ]
            ),
            encoding="utf-8",
        )
        save_dir = td_p / "ladder_run"
        jsonl_p = save_dir / "train_metrics.jsonl"
        args_lad = v5_parse_args(
            [
                "--device", "cpu",
                "--data-dir", data_abs,
                "--map-paths", map_abs,
                "--spatial-arch", "oracle_ptr",
                "--save-dir", str(save_dir),
                "--log-jsonl", str(jsonl_p),
                "--num-envs", "8",
                "--rollout-steps", "4",
                "--updates", "2",
                "--minibatches", "2",
                "--ppo-epochs", "1",
                "--hidden", "64",
                "--gru-dim", "32",
                "--ptr-dim", "16",
                "--mode", "23",
                "--sim2real",
                "--search-every", "0",
                "--log-every", "1",
                "--save-every", "2",
                "--actor-adam-eps", "1e-7",
                "--fork-stages-json", str(st_cpu),
                "--fork-burnin", "2",
                "--fork-include-bots",
                "--seed", "515",
            ]
        )
        prev_cwd = os.getcwd()
        try:
            os.chdir(td_p)
            run_v5_training(args_lad)
        finally:
            os.chdir(prev_cwd)

        rows = [json.loads(ln) for ln in jsonl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 2
        assert abs(rows[0]["fork_prob"] - 0.75) < 1e-6 and rows[0]["fork_stage"] == 0
        assert abs(rows[1]["fork_prob"] - 0.0) < 1e-6 and rows[1]["fork_stage"] == 1

        ck = torch.load(str(save_dir / "latest.pt"), map_location="cpu", weights_only=False)
        assert abs(float(ck["opt_actor"]["param_groups"][0]["eps"]) - 1e-7) < 1e-12
        assert abs(float(ck["opt_critic"]["param_groups"][0]["eps"]) - 1e-5) < 1e-12


def test_phase1_run_nash_psro_multimap_mode27_dfa_ref_anchor_and_harvester() -> None:
    from scripts.eval_v5_scoreboard import parse_args as eval_parse_args
    from scripts.harvest_farm_ladder_archives import (
        ALL_TRAIN_MAPS,
        FORBIDDEN_OOD_EVAL_MAPS,
        assert_zero_leakage_maps,
        classify_farm_ladder_bucket,
        episode_split_records,
    )

    # 1. Zero-leakage map pool guard & Farm Ladder bucket classifier checks
    assert_zero_leakage_maps(ALL_TRAIN_MAPS)
    assert len(ALL_TRAIN_MAPS) == 7
    rejected_leak = False
    try:
        assert_zero_leakage_maps(["data/maps/offside.toml", "data/maps/indoor_pools.toml"])
    except ValueError:
        rejected_leak = True
    assert rejected_leak, "Must reject Part A4 OOD eval map leakage!"

    # Verify bucket predicates with synthetic obs rows
    def _make_obs(round_i: int, cash: float, farms_p1: list) -> np.ndarray:
        obs = np.zeros((V5_OBS_DIM,), dtype=np.float32)
        obs[0] = float(round_i) / 40.0
        obs[7] = float(np.log(cash + 1.0)) / 12.0
        for s_i, p1 in enumerate(farms_p1):
            base = 220 + s_i * 12
            obs[base + 0] = 1.0  # present
            obs[base + 2] = 1.0  # Farm one-hot
            obs[base + 6] = float(p1) / 4.0
        return obs

    assert classify_farm_ladder_bucket(_make_obs(6, 800.0, [2]))[0] == "bucket_a_r5_7_20"
    assert classify_farm_ladder_bucket(_make_obs(3, 1200.0, [1]))[0] == "bucket_b_r3_4_10"
    assert classify_farm_ladder_bucket(_make_obs(4, 1200.0, [1, 2]))[0] is None  # has 2-0 already
    assert classify_farm_ladder_bucket(_make_obs(1, 180.0, [0]))[0] == "bucket_c_r1_2_00"
    assert classify_farm_ladder_bucket(_make_obs(2, 350.0, [0]))[0] is None  # cash outside [100, 250]

    # Episode-split disjointness check
    fake_recs = {
        "bucket_a_r5_7_20": [{"episode_id": e, "bytes": b"x"} for e in range(1, 21)],
        "bucket_b_r3_4_10": [{"episode_id": e, "bytes": b"x"} for e in range(1, 21)],
        "bucket_c_r1_2_00": [{"episode_id": e, "bytes": b"x"} for e in range(1, 21)],
    }
    tr_s, va_s = episode_split_records(fake_recs, val_frac=0.2, seed=42)
    tr_ids = {r["episode_id"] for v in tr_s.values() for r in v}
    va_ids = {r["episode_id"] for v in va_s.values() for r in v}
    assert tr_ids.isdisjoint(va_ids) and len(va_ids) == 4 and len(tr_ids) == 16

    # 2. eval_v5_scoreboard CLI flags --include-dfa-ref & --dfa-ref-only
    ev_a = eval_parse_args(["--ckpts", "a.pt", "--dfa-ref-only", "--games", "400"])
    assert ev_a.dfa_ref_only is True and ev_a.include_dfa_ref is False
    ev_b = eval_parse_args(["--ckpts", "a.pt", "--include-dfa-ref"])
    assert ev_b.include_dfa_ref is True and ev_b.dfa_ref_only is False

    # 3. Full scripts/run_nash_psro.py --dry-run with --map-paths, --mode 27, --dfa-ref-anchor, --actor-adam-eps 1e-7
    train_maps = list(ALL_TRAIN_MAPS)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        wdir = td_p / "work_dfa"
        ldir = td_p / "logs_dfa"
        rep = run_orchestrator(
            psro_parse_args(
                [
                    "--arch", "v5",
                    "--generations", "1",
                    "--updates-per-gen", "200",
                    "--seeds", "701", "702",
                    "--meta-solver", "qre",
                    "--qre-tau", "0.05",
                    "--map-paths", *train_maps,
                    "--mode", "27",
                    "--actor-adam-eps", "1e-7",
                    "--dfa-ref-anchor",
                    "--work-dir", str(wdir),
                    "--log-dir", str(ldir),
                    "--dry-run",
                ]
            )
        )
        assert rep["config"]["dfa_ref_anchor"] is True
        assert rep["config"]["mode"] == 27
        assert abs(rep["config"]["actor_adam_eps"] - 1e-7) < 1e-12
        assert rep["config"]["map_paths"] == train_maps
        assert rep["config"]["eval_map_paths"] == [train_maps[0]]

        # payoff_gen1.json has dfa_ref in h2h.nash.weights AND neural_only_qre without dfa_ref in meta!
        p_g1 = json.loads((ldir / "payoff_gen1.json").read_text(encoding="utf-8"))
        assert DFA_REF_MEMBER_NAME in p_g1["h2h"]["nash"]["weights"]
        assert "neural_only_qre" in p_g1["meta"]
        assert DFA_REF_MEMBER_NAME not in p_g1["meta"]["neural_only_qre"]["weights"]

        # payoff_gen1_post_main_neural.json MUST exist and strictly exclude dfa_ref!
        p_pm_n_path = ldir / "payoff_gen1_post_main_neural.json"
        assert p_pm_n_path.exists()
        p_pm_n = json.loads(p_pm_n_path.read_text(encoding="utf-8"))
        assert DFA_REF_MEMBER_NAME not in p_pm_n["h2h"]["nash"]["weights"]
        assert {"v5_psro_g1_s1", "v5_psro_g1_s2"}.issubset(set(p_pm_n["h2h"]["nash"]["weights"].keys()))

        # Main train commands MUST pass all 7 --map-paths, --mode 27, --actor-adam-eps 1e-07
        main_cmds = [c["cmd"] for c in rep["commands"] if c["stage"].startswith("g1_train_v5_psro_")]
        assert len(main_cmds) == 2
        for mc in main_cmds:
            mp_i = mc.index("--map-paths")
            assert mc[mp_i + 1 : mp_i + 1 + len(train_maps)] == train_maps
            assert mc[mc.index("--mode") + 1] == "27"
            assert abs(float(mc[mc.index("--actor-adam-eps") + 1]) - 1e-7) < 1e-12
            assert mc[mc.index("--payoff-json") + 1].endswith("payoff_gen1.json")

        # Exploiter train commands MUST target payoff_gen1_post_main_neural.json (NO dfa_ref!)
        exp_cmds = [c["cmd"] for c in rep["commands"] if c["stage"].startswith("g1_train_exp_")]
        assert len(exp_cmds) == 2
        for ec in exp_cmds:
            assert ec[ec.index("--payoff-json") + 1].endswith("payoff_gen1_post_main_neural.json")

        # Exploiter H2H evals MUST NEVER evaluate against dfa_ref!
        exp_eval_stages = [c["stage"] for c in rep["commands"] if c["stage"].startswith("g1_exp_eval_")]
        assert len(exp_eval_stages) > 0
        assert all(DFA_REF_MEMBER_NAME not in st for st in exp_eval_stages), exp_eval_stages
        for ex in rep["generations"][0]["exploiters"]:
            assert DFA_REF_MEMBER_NAME not in ex["mixture_eval"]["per_member"]

        # Population evals against dfa_ref MUST invoke eval_v5_scoreboard.py --dfa-ref-only on Offside!
        dfa_eval_cmds = [
            c["cmd"] for c in rep["commands"] if "_vs_dfa_ref" in c["stage"]
        ]
        assert len(dfa_eval_cmds) >= 5  # 3 anchors + 2 mains
        for dc in dfa_eval_cmds:
            assert "scripts/eval_v5_scoreboard.py" in dc
            assert "--dfa-ref-only" in dc
            assert dc[dc.index("--map-path") + 1] == train_maps[0]

        # py_compile all Phase 1 files
        for rel in (
            "rl/train_v5.py",
            "rl/nash_psro.py",
            "scripts/run_nash_psro.py",
            "scripts/eval_v5_scoreboard.py",
            "scripts/harvest_farm_ladder_archives.py",
            "tests/test_nash_psro_and_randlock.py",
        ):
            py_compile.compile(str(REPO_ROOT / rel), doraise=True)


# =============================================================================
# 10. R12 Stage 0 Tests: Asymmetric `deploy_minimax` + 4 Orchestrator Fixes
# =============================================================================


def _build_r11_pop_from_labels(labels: list) -> list:
    pop = []
    for nm in labels:
        if nm == DFA_REF_MEMBER_NAME:
            pop.append(make_dfa_ref_entry("r11_test_simhash"))
        elif nm in ("v5_psro_g1_s1", "v5_psro_g1_s2"):
            pop.append({"name": nm, "path": f"ckpt/{nm}.pt", "sha256": f"sha_{nm}", "generation": 1, "is_anchor": False, "role": "main"})
        elif nm in ("v5_psro_g2_s1", "v5_psro_g2_s2"):
            pop.append({"name": nm, "path": f"ckpt/{nm}.pt", "sha256": f"sha_{nm}", "generation": 2, "is_anchor": False, "role": "main"})
        elif nm in ("exp_g1_self", "exp_g1_cross"):
            role = "exploiter_self" if nm.endswith("_self") else "exploiter_cross"
            pop.append({"name": nm, "path": f"ckpt/{nm}.pt", "sha256": f"sha_{nm}", "generation": 1, "is_anchor": False, "role": role})
        elif nm in ("exp_g2_self", "exp_g2_cross"):
            role = "exploiter_self" if nm.endswith("_self") else "exploiter_cross"
            pop.append({"name": nm, "path": f"ckpt/{nm}.pt", "sha256": f"sha_{nm}", "generation": 2, "is_anchor": False, "role": role})
        else:
            pop.append({"name": nm, "path": f"ckpt/{nm}.pt", "sha256": f"sha_{nm}", "generation": 0, "is_anchor": True, "role": "anchor"})
    return pop


def test_r12_restricted_minimax_deploy_on_r11_gen2_end() -> None:
    p_g2_end = REPO_ROOT / "logs" / "r11_qre_psro" / "payoff_gen2_end.json"
    assert p_g2_end.exists(), f"Missing R11 gen2_end payoff JSON: {p_g2_end}"
    labels, M, _ = _load_payoff_matrix_from_json(p_g2_end)
    pop = _build_r11_pop_from_labels(labels)

    mains_idx = [i for i, e in enumerate(pop) if e["role"] == "main"]
    neural_idx = [i for i, e in enumerate(pop) if not is_fixed_bot_member(e)]
    assert len(mains_idx) == 4 and len(neural_idx) == 13

    dm = solve_restricted_minimax_deploy(
        M,
        eligible_indices=mains_idx,
        attacker_indices=neural_idx,
        names=labels,
    )
    assert dm["solver"] == "simplex_lp"
    assert dm["weights"].shape == (len(labels),)
    assert abs(float(np.sum(dm["weights"])) - 1.0) < 1e-10
    assert np.all(dm["weights"] >= 0.0)

    # Exact verification on logs/r11_qre_psro/payoff_gen2_end.json:
    #   ~51.4% v5_psro_g1_s1 + ~48.6% v5_psro_g2_s2, eff_support ≈ 2.00, minimax_attacker_wr ≈ 69.51%
    w_by_name = dm["weights_by_name"]
    assert abs(w_by_name["v5_psro_g1_s1"] - 0.51354839) < 5e-4, w_by_name
    assert abs(w_by_name["v5_psro_g2_s2"] - 0.48645161) < 5e-4, w_by_name
    assert w_by_name["v5_psro_g1_s2"] < 1e-9, w_by_name
    assert w_by_name["v5_psro_g2_s1"] < 1e-9, w_by_name
    assert w_by_name[DFA_REF_MEMBER_NAME] == 0.0

    # Strictly 0.0% weight on ALL 4 brittle exploiters and all non-eligible members!
    for exp_nm in ("exp_g1_self", "exp_g1_cross", "exp_g2_self", "exp_g2_cross"):
        assert w_by_name[exp_nm] == 0.0, f"Exploiter {exp_nm} must have 0.0% deploy_minimax weight!"
    for i in range(len(labels)):
        if i not in mains_idx:
            assert dm["weights"][i] == 0.0

    assert abs(dm["eff_support"] - 1.998533) < 1e-3, dm["eff_support"]
    assert abs(dm["minimax_attacker_wr"] - 0.695148) < 5e-4, dm["minimax_attacker_wr"]
    assert dm["worst_attacker_idx"] in neural_idx
    assert abs(dm["attacker_wr_by_idx"][dm["worst_attacker_idx"]] - dm["minimax_attacker_wr"]) < 1e-10
    assert np.all(dm["attacker_wrs"] <= dm["minimax_attacker_wr"] + 1e-9)

    # Verify export_v5_payoff_json wires meta.deploy_minimax cleanly
    with tempfile.TemporaryDirectory() as td:
        out_p = Path(td) / "payoff_dm.json"
        payload = export_v5_payoff_json(
            out_p,
            labels,
            dm["weights"],
            M,
            meta={"solver": "deploy_minimax_test"},
            deploy_minimax=dm,
        )
        reloaded = json.loads(out_p.read_text(encoding="utf-8"))
        assert "deploy_minimax" in reloaded["meta"]
        mdm = reloaded["meta"]["deploy_minimax"]
        assert abs(mdm["weights"]["v5_psro_g1_s1"] - 0.51354839) < 5e-4
        assert abs(mdm["weights"]["v5_psro_g2_s2"] - 0.48645161) < 5e-4
        assert abs(mdm["eff_support"] - 1.998533) < 1e-3
        assert abs(mdm["minimax_attacker_wr"] - 0.695148) < 5e-4
        assert "exp_g2_cross" in mdm["attacker_wr_vs_deploy"]
        assert payload["meta"]["deploy_minimax"] == mdm

    # Verify edge cases: single eligible defender -> trivial; all neural eligible -> recovers exact 0.5 LP Nash
    dm_1 = solve_restricted_minimax_deploy(M, eligible_indices=[labels.index("v5_psro_g2_s2")], attacker_indices=neural_idx)
    assert dm_1["solver"] == "trivial" and dm_1["eff_support"] == 1.0
    dm_all = solve_restricted_minimax_deploy(M, eligible_indices=neural_idx, attacker_indices=neural_idx)
    assert abs(dm_all["minimax_attacker_wr"] - 0.5) < 1e-6


def test_r12_orchestrator_four_bug_fixes() -> None:
    p_g2_end = REPO_ROOT / "logs" / "r11_qre_psro" / "payoff_gen2_end.json"
    p_g2_pm = REPO_ROOT / "logs" / "r11_qre_psro" / "payoff_gen2_post_main.json"
    assert p_g2_end.exists() and p_g2_pm.exists()

    # ------------------------------------------------------------------
    # Bug A: select_primary_main picks highest post-main weight g2_s2 (NOT g2_s1!)
    # ------------------------------------------------------------------
    labels_pm, M_pm, _ = _load_payoff_matrix_from_json(p_g2_pm)
    pop_pm = _build_r11_pop_from_labels(labels_pm)
    qre_pm = solve_qre_equilibrium(M_pm, tau=0.05)
    trained_g2 = [e for e in pop_pm if e["name"] in ("v5_psro_g2_s1", "v5_psro_g2_s2")]
    # Put weaker g2_s1 FIRST to prove it does NOT blindly take trained_mains[0]!
    trained_g2.sort(key=lambda e: e["name"])
    assert trained_g2[0]["name"] == "v5_psro_g2_s1" and trained_g2[1]["name"] == "v5_psro_g2_s2"
    prim_pm, prim_info = select_primary_main(trained_g2, pop_pm, qre_pm, M_pm)
    assert prim_pm["name"] == "v5_psro_g2_s2", prim_info
    assert prim_info["post_main_weight"] > 0.90, prim_info

    # Tie-break test on equal post-main weights -> picks higher mean WR vs pool (g2_s2!)
    equal_w = np.full((len(pop_pm),), 1.0 / len(pop_pm), dtype=np.float64)
    prim_tie, prim_tie_info = select_primary_main(trained_g2, pop_pm, equal_w, M_pm)
    assert prim_tie["name"] == "v5_psro_g2_s2", prim_tie_info

    # ------------------------------------------------------------------
    # Bug C: select_seed_init_members forbids exploiters & picks g2_s2 + g1_s1 for Gen 3
    # ------------------------------------------------------------------
    labels_end, M_end, _ = _load_payoff_matrix_from_json(p_g2_end)
    pop_end = _build_r11_pop_from_labels(labels_end)
    qre_end = solve_qre_equilibrium(M_end, tau=0.05)
    mains_end_idx = [i for i, e in enumerate(pop_end) if e["role"] == "main"]
    neural_end_idx = [i for i, e in enumerate(pop_end) if not is_fixed_bot_member(e)]
    dm_end = solve_restricted_minimax_deploy(M_end, mains_end_idx, neural_end_idx, names=labels_end)

    # With deploy_minimax weights (as wired into run_nash_psro.py): picks exact {g1_s1, g2_s2}!
    inits_dm = select_seed_init_members(
        pop_end, qre_end, M_end, num_seeds=2, distinct_seed_inits=True, deploy_minimax=dm_end
    )
    chosen_names_dm = {m["name"] for m, _ in inits_dm}
    assert chosen_names_dm == {"v5_psro_g1_s1", "v5_psro_g2_s2"}, inits_dm
    assert all(not m["role"].startswith("exploiter") for m, _ in inits_dm)

    # Even with raw QRE weights (where exp_g2_cross has 43.6%!), MUST NEVER pick any exploiter!
    inits_qre = select_seed_init_members(pop_end, qre_end, M_end, num_seeds=2, distinct_seed_inits=True)
    assert all(not m["role"].startswith("exploiter") for m, _ in inits_qre), inits_qre
    assert all(m["role"] == "main" for m, _ in inits_qre), inits_qre

    # Edge case: only 1 main + 2 dominant exploiters (no anchors) -> s2 reuses main, NEVER exploiter!
    pop_1m = [
        {"name": "main_only", "path": "m.pt", "role": "main", "generation": 1},
        {"name": "exp_dom1", "path": "e1.pt", "role": "exploiter_self", "generation": 1},
        {"name": "exp_dom2", "path": "e2.pt", "role": "exploiter_cross", "generation": 1},
    ]
    M_1m = np.array([[0.5, 0.2, 0.2], [0.8, 0.5, 0.5], [0.8, 0.5, 0.5]], dtype=np.float64)
    inits_1m = select_seed_init_members(pop_1m, np.array([0.0, 0.5, 0.5]), M_1m, num_seeds=2, distinct_seed_inits=True)
    assert [m["name"] for m, _ in inits_1m] == ["main_only", "main_only"], inits_1m

    # ------------------------------------------------------------------
    # Bug D1: Dead Gen-0 anchors prune cleanly while keeping dfa_ref permanently pinned
    # ------------------------------------------------------------------
    qre_w_map = {nm: float(w) for nm, w in zip(labels_end, qre_end.weights.tolist())}
    kept_unpin, pruned_unpin = prune_population(
        pop_end,
        qre_w_map,
        max_size=12,
        min_nash=0.01,
        payoff_matrix=M_end,
        unpin_dead_anchors=True,
    )
    kept_names = {e["name"] for e in kept_unpin}
    pruned_names = {e["name"] for e in pruned_unpin}
    assert len(kept_unpin) == 12 and len(pruned_unpin) == 2, (len(kept_unpin), pruned_names)
    # dfa_ref MUST remain permanently pinned despite low weight & low WR vs latest gen!
    assert DFA_REF_MEMBER_NAME in kept_names
    # Only dead non-dfa_ref Gen-0 anchors were pruned!
    for p_e in pruned_unpin:
        assert p_e["generation"] == 0 and p_e["is_anchor"] is True and p_e["name"] != DFA_REF_MEMBER_NAME

    # Live Gen-0 anchor (mean WR vs latest >= 0.35) MUST NOT be unpinned!
    M_live = M_end.copy()
    v3_i = labels_end.index("v3_s1_u300")
    for j, e in enumerate(pop_end):
        if e["generation"] == 2:
            M_live[v3_i, j] = 0.60
            M_live[j, v3_i] = 0.40
    kept_live, pruned_live = prune_population(
        pop_end,
        qre_w_map,
        max_size=10,
        min_nash=0.01,
        payoff_matrix=M_live,
        unpin_dead_anchors=True,
    )
    kept_live_names = {e["name"] for e in kept_live}
    assert "v3_s1_u300" in kept_live_names, "Live Gen-0 anchor (>=35% WR vs latest gen) must stay pinned!"
    assert DFA_REF_MEMBER_NAME in kept_live_names, "dfa_ref must stay permanently pinned!"
    assert len(kept_live) == 10 and len(pruned_live) == 4

    # ------------------------------------------------------------------
    # Bug B + Bug D2 + Bug D3: End-to-end orchestrator dry-run verification
    # ------------------------------------------------------------------
    from scripts.harvest_farm_ladder_archives import ALL_TRAIN_MAPS

    train_maps = list(ALL_TRAIN_MAPS)
    assert len(train_maps) == 7 and train_maps[0] == "data/maps/offside.toml"
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        rep = run_orchestrator(
            psro_parse_args(
                [
                    "--arch", "v5",
                    "--generations", "2",
                    "--updates-per-gen", "100",
                    "--seeds", "701", "702",
                    "--meta-solver", "qre",
                    "--qre-tau", "0.05",
                    "--map-paths", *train_maps,
                    "--eval-map-paths", "data/maps/offside.toml",
                    "--mode", "27",
                    "--dfa-ref-anchor",
                    "--distinct-seed-inits",
                    "--fork-archive", "data/forks/dummy.btdbarch",
                    "--fork-prob", "0.25",
                    "--fork-include-bots",
                    "--unpin-dead-anchors",
                    "--attack-deploy-minimax",
                    "--deploy-minimax-min-eff-support", "1.0",
                    "--work-dir", str(td_p / "w_r12"),
                    "--log-dir", str(td_p / "l_r12"),
                    "--dry-run",
                ]
            )
        )
        l_dir = td_p / "l_r12"
        assert rep["config"]["fork_include_bots"] is True
        assert rep["config"]["unpin_dead_anchors"] is True
        assert rep["config"]["attack_deploy_minimax"] is True

        # Bug D2: main train commands pass all 7 multi-map --map-paths AND --fork-include-bots!
        main_cmds = [c["cmd"] for c in rep["commands"] if "_train_v5_psro_" in c["stage"]]
        assert len(main_cmds) == 4
        for mc in main_cmds:
            mp_i = mc.index("--map-paths")
            assert mc[mp_i + 1 : mp_i + 1 + len(train_maps)] == train_maps
            assert "--fork-include-bots" in mc

        # Bug B: Step 3 --mode 0 exploiters MUST train ONLY on eval_map_paths (pure Offside), NOT 7-map train_map_paths!
        exp_cmds = [c["cmd"] for c in rep["commands"] if "_train_exp_" in c["stage"]]
        assert len(exp_cmds) == 4
        for ec in exp_cmds:
            mp_i = ec.index("--map-paths")
            # Next token after --map-paths is data/maps/offside.toml, followed immediately by next flag (--spatial-arch)
            assert ec[mp_i + 1] == "data/maps/offside.toml"
            assert ec[mp_i + 2].startswith("--"), f"Exploiter leaked multi-map train_map_paths: {ec[mp_i:mp_i+5]}"
            # Bug D3: --attack-deploy-minimax targets payoff_gen{g}_post_main_deploy_minimax.json!
            assert ec[ec.index("--payoff-json") + 1].endswith("_post_main_deploy_minimax.json")

        # Bug D3: payoff_gen{g}_post_main_deploy_minimax.json AND meta.deploy_minimax in payoff_gen{g}_end.json exist!
        for g_i in (1, 2):
            dm_p = l_dir / f"payoff_gen{g_i}_post_main_deploy_minimax.json"
            assert dm_p.exists(), f"Missing {dm_p}"
            dm_j = json.loads(dm_p.read_text(encoding="utf-8"))
            assert dm_j["meta"]["view"] == "deploy_minimax"
            assert "deploy_minimax" in dm_j["meta"]
            assert DFA_REF_MEMBER_NAME not in dm_j["h2h"]["nash"]["weights"]
            assert rep["generations"][g_i - 1]["exploiter_target_mode"] == "deploy_minimax"

            end_p = l_dir / f"payoff_gen{g_i}_end.json"
            if end_p.exists():
                end_j = json.loads(end_p.read_text(encoding="utf-8"))
                assert "deploy_minimax" in end_j["meta"]

            # Bug A: canary_baked_w and exp_g{g}_self both use the chosen primary_main!
            prim_name = rep["generations"][g_i - 1]["primary_main"]["name"]
            canary_cmd = next(c["cmd"] for c in rep["commands"] if c["stage"] == f"g{g_i}_canary_baked_w")
            assert prim_name in canary_cmd[canary_cmd.index("--v5-ckpt") + 1]
            exp_self = next(ex for ex in rep["generations"][g_i - 1]["exploiters"] if ex["basin"] == "self")
            assert exp_self["init_from"] == prim_name

        # Verify eff_support threshold gating: when threshold > eff_support, stays on deploy_qre!
        rep_gated = run_orchestrator(
            psro_parse_args(
                [
                    "--arch", "v5",
                    "--generations", "1",
                    "--updates-per-gen", "100",
                    "--seeds", "701", "702",
                    "--meta-solver", "qre",
                    "--dfa-ref-anchor",
                    "--attack-deploy-minimax",
                    "--deploy-minimax-min-eff-support", "9.9",
                    "--work-dir", str(td_p / "w_r12_gated"),
                    "--log-dir", str(td_p / "l_r12_gated"),
                    "--dry-run",
                ]
            )
        )
        assert rep_gated["generations"][0]["exploiter_target_mode"] == "deploy_qre"
        exp_cmds_g = [c["cmd"] for c in rep_gated["commands"] if "_train_exp_" in c["stage"]]
        assert all(ec[ec.index("--payoff-json") + 1].endswith("payoff_gen1_post_main_neural.json") for ec in exp_cmds_g)


# =============================================================================
# 11. R13 Stage 0 Regression Tests: 3 Critical Pipeline Bug Fixes
# =============================================================================


def test_r13_startup_pfsp_slot_sampling_avoids_dead_last_ckpt() -> None:
    import contextlib
    import io

    # 1. Direct helper test: target_a (55%), target_b (45%), v3_s1_u300 (0.00%, sorted LAST)
    raw_w = np.array([0.55, 0.45, 0.0], dtype=np.float64)
    probs = compute_pfsp_probs_with_mix(raw_w, floor=0.005, uniform_mix=0.05)
    for sd in range(10):
        s0, s1 = select_startup_pfsp_slots(probs, rng=np.random.default_rng(sd))
        assert (s0, s1) == (0, 1), f"Expected top-2 (0, 1) avoiding dead idx 2, got ({s0}, {s1})"

    # Uniform tie-break test: distinct slots across seeds
    uni = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
    seen_pairs = set()
    for sd in range(20):
        s0, s1 = select_startup_pfsp_slots(uni, rng=np.random.default_rng(sd))
        assert s0 != s1 and 0 <= s0 < 4 and 0 <= s1 < 4
        seen_pairs.add((s0, s1))
    assert len(seen_pairs) > 1, "Uniform startup slot tie-breaking should vary across seeds"

    # 2. End-to-end CPU run_v5_training test: v3_s1_u300 sorts LAST with 0.00% Nash weight,
    #    target_a=55% / target_b=45% -> Update 1 MUST NOT play v3_s1_u300!
    sim_h = str(btdb_env.sim_hash("data", ["data/maps/offside.toml"]))
    names = ["target_a", "target_b", "v3_s1_u300"]
    M = np.array(
        [
            [0.50, 0.52, 0.99],
            [0.48, 0.50, 0.99],
            [0.01, 0.01, 0.50],
        ],
        dtype=np.float64,
    )
    nash_w = np.array([0.55, 0.45, 0.0], dtype=np.float64)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        league_dir = td_p / "league"
        league_dir.mkdir()
        init_ckpt = td_p / "init.pt"

        m_mini = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM,
            num_types=V5_NUM_TYPES,
            spatial_arch="oracle_ptr",
            z_dim=4,
            hidden=64,
            gru_dim=32,
            ptr_dim=16,
        )
        opt_a = torch.optim.AdamW(m_mini.parameters(), lr=1e-3)
        opt_c = torch.optim.AdamW(m_mini.parameters(), lr=1e-3)
        extra_meta = {
            "sim2real": True,
            "disable_reserve": True,
            "wait1_only": True,
            "strategy_z": "zero",
            "forbid_farm": False,
        }
        save_v5_checkpoint(str(init_ckpt), m_mini, opt_a, opt_c, 1, 0, sim_h, extra=extra_meta)
        paths_map = {}
        for nm in names:
            p_ck = league_dir / f"{nm}.pt"
            save_v5_checkpoint(str(p_ck), m_mini, opt_a, opt_c, 1, 0, sim_h, extra=extra_meta)
            paths_map[nm] = str(p_ck)

        payoff_path = td_p / "payoff_r13.json"
        export_v5_payoff_json(
            payoff_path,
            names,
            nash_w,
            M,
            meta={"sim_hash": sim_h, "paths": paths_map, "solver": "test_r13"},
        )

        save_dir_r13 = td_p / "run_r13"
        jsonl_r13 = save_dir_r13 / "metrics.jsonl"
        data_abs = str(REPO_ROOT / "data")
        map_abs = str(REPO_ROOT / "data" / "maps" / "offside.toml")
        args_r13 = v5_parse_args(
            [
                "--device", "cpu",
                "--data-dir", data_abs,
                "--map-paths", map_abs,
                "--spatial-arch", "oracle_ptr",
                "--init-ckpt", str(init_ckpt),
                "--save-dir", str(save_dir_r13),
                "--log-jsonl", str(jsonl_r13),
                "--league-dir", str(league_dir),
                "--league-frac", "1.0",
                "--pfsp-mode", "nash",
                "--payoff-json", str(payoff_path),
                "--num-envs", "8",
                "--rollout-steps", "48",
                "--max-ticks", "240",
                "--frame-skip", "6",
                "--updates", "1",
                "--minibatches", "2",
                "--ppo-epochs", "1",
                "--hidden", "64",
                "--gru-dim", "32",
                "--ptr-dim", "16",
                "--mode", "0",
                "--sim2real",
                "--search-every", "0",
                "--log-every", "1",
                "--save-every", "1",
                "--seed", "303",
            ]
        )
        stdout_buf = io.StringIO()
        prev_cwd = os.getcwd()
        try:
            os.chdir(td_p)
            with contextlib.redirect_stdout(stdout_buf):
                run_v5_training(args_r13)
        finally:
            os.chdir(prev_cwd)

        out_txt = stdout_buf.getvalue()
        assert "[V5-PFSP] Startup K_sim=" in out_txt and "slots: slot0=target_a(" in out_txt, out_txt
        assert "slot1=target_b(" in out_txt, out_txt
        assert "slot0=v3_s1_u300" not in out_txt and "slot1=v3_s1_u300" not in out_txt, out_txt

        rows = [json.loads(ln) for ln in jsonl_r13.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 1 and "v5_pfsp" in rows[0]
        pf = rows[0]["v5_pfsp"]
        assert int(pf["v3_s1_u300"]["games"]) == 0, f"Update 1 must NOT play dead v3_s1_u300: {pf}"
        assert int(pf["target_a"]["games"]) > 0 and int(pf["target_b"]["games"]) > 0, (
            f"Update 1 must play BOTH target_a and target_b from 50/50 split: {pf}"
        )


def test_r13_exploiter_hygiene_ignores_warmup_updates() -> None:
    # 1. Warmup spike U1=98% followed by U20=40% -> U100=60% must report upd_to_90_pct=None!
    h_warm = check_exploiter_hygiene(
        [
            {"upd": 1, "wr_pct": 98.0, "avg_r": 14.0, "ep": 100},
            {"upd": 10, "wr_pct": 94.0, "avg_r": 14.5, "ep": 100},
            {"upd": 20, "wr_pct": 40.0, "avg_r": 15.0, "ep": 100},
            {"upd": 60, "wr_pct": 52.0, "avg_r": 15.2, "ep": 100},
            {"upd": 80, "wr_pct": 56.0, "avg_r": 15.4, "ep": 100},
            {"upd": 90, "wr_pct": 58.0, "avg_r": 15.5, "ep": 100},
            {"upd": 100, "wr_pct": 60.0, "avg_r": 15.6, "ep": 100},
        ]
    )
    assert h_warm["upd_to_90_pct"] is None, h_warm
    assert h_warm["sustained2_upd_to_90_pct"] is None, h_warm
    assert h_warm["peak_wr_upd"] == 100, h_warm
    assert abs(h_warm["peak_wr_pct"] - 60.0) < 1e-6, h_warm
    # Final 5 points: 40, 52, 56, 58, 60 -> mean = 53.2
    assert abs(h_warm["tail5_mean_wr_pct"] - 53.2) < 1e-6, h_warm

    # 2. Genuine post-warmup 90%+ breakthrough still reported accurately
    h_post = check_exploiter_hygiene(
        [
            {"upd": 1, "wr_pct": 98.0, "avg_r": 14.0, "ep": 100},
            {"upd": 20, "wr_pct": 40.0, "avg_r": 15.0, "ep": 100},
            {"upd": 100, "wr_pct": 60.0, "avg_r": 15.5, "ep": 100},
            {"upd": 200, "wr_pct": 91.0, "avg_r": 16.0, "ep": 100},
            {"upd": 210, "wr_pct": 93.5, "avg_r": 16.2, "ep": 100},
        ]
    )
    assert h_post["upd_to_90_pct"] == 200, h_post
    assert h_post["sustained2_upd_to_90_pct"] == 210, h_post
    assert h_post["peak_wr_upd"] == 210, h_post
    assert abs(h_post["peak_wr_pct"] - 93.5) < 1e-6, h_post

    # 3. Safe fallback when ALL logged points are <= skip_warmup_updates (tiny unit tests)
    h_tiny = check_exploiter_hygiene(
        [
            {"upd": 1, "wr_pct": 95.0, "avg_r": 14.0, "ep": 100},
            {"upd": 5, "wr_pct": 96.0, "avg_r": 14.2, "ep": 100},
        ]
    )
    assert h_tiny["upd_to_90_pct"] == 1, h_tiny
    assert h_tiny["sustained2_upd_to_90_pct"] == 5, h_tiny
    assert h_tiny["peak_wr_upd"] == 5, h_tiny


def test_r13_prune_population_deploy_minimax_and_exploiter_cap_and_pfsp_switch_every() -> None:
    # 1. R12 failure-mode reproduction:
    #    r11_v5_psro_g2_s2 has 43.8% in deploy_minimax but only 0.007% in nash_end,
    #    while 8 exploiters all have nash_end >= 0.05!
    entries = [
        make_dfa_ref_entry("r13_sim"),
        {"name": "v3_s1_u300", "generation": 0, "is_anchor": True, "role": "anchor", "mean_wr_vs_latest_gen": 0.12},
        {"name": "r11_v5_psro_g1_s1", "generation": 1, "is_anchor": False, "role": "main", "mean_wr_vs_latest_gen": 0.45},
        {"name": "r11_v5_psro_g2_s2", "generation": 2, "is_anchor": False, "role": "main", "mean_wr_vs_latest_gen": 0.48},
        {"name": "v5_psro_g3_s1", "generation": 3, "is_anchor": False, "role": "main", "mean_wr_vs_latest_gen": 0.52},
        {"name": "v5_psro_g3_s2", "generation": 3, "is_anchor": False, "role": "main", "mean_wr_vs_latest_gen": 0.50},
        {"name": "exp_g1_self", "generation": 1, "is_anchor": False, "role": "exploiter_self"},
        {"name": "exp_g1_cross", "generation": 1, "is_anchor": False, "role": "exploiter_cross"},
        {"name": "exp_g2_self", "generation": 2, "is_anchor": False, "role": "exploiter_self"},
        {"name": "exp_g2_cross", "generation": 2, "is_anchor": False, "role": "exploiter_cross"},
        {"name": "exp_g2_extra1", "generation": 2, "is_anchor": False, "role": "exploiter_self"},
        {"name": "exp_g2_extra2", "generation": 2, "is_anchor": False, "role": "exploiter_cross"},
        {"name": "exp_g3_self", "generation": 3, "is_anchor": False, "role": "exploiter_self"},
        {"name": "exp_g3_cross", "generation": 3, "is_anchor": False, "role": "exploiter_cross"},
    ]
    nash_end_w = {
        DFA_REF_MEMBER_NAME: 0.0,
        "v3_s1_u300": 0.0,
        "r11_v5_psro_g1_s1": 0.0001,
        "r11_v5_psro_g2_s2": 0.00007,
        "v5_psro_g3_s1": 0.02,
        "v5_psro_g3_s2": 0.02,
        "exp_g1_self": 0.06,
        "exp_g1_cross": 0.07,
        "exp_g2_self": 0.11,
        "exp_g2_cross": 0.12,
        "exp_g2_extra1": 0.13,
        "exp_g2_extra2": 0.14,
        "exp_g3_self": 0.16,
        "exp_g3_cross": 0.17,
    }
    deploy_minimax_w = {
        "r11_v5_psro_g2_s2": 0.438,
        "v5_psro_g3_s1": 0.562,
    }

    kept, pruned = prune_population(
        entries,
        nash_end_w,
        max_size=12,
        min_nash=0.01,
        unpin_dead_anchors=True,
        deploy_minimax_weights=deploy_minimax_w,
        min_mains=6,
        max_exploiters=6,
    )
    kept_names = {e["name"] for e in kept}
    pruned_names = {e["name"] for e in pruned}
    kept_exploiters = [e for e in kept if str(e.get("role", "")).startswith("exploiter")]
    kept_mains = [e for e in kept if e.get("role") == "main"]

    assert len(kept) == 12 and len(pruned) == 2, (len(kept), pruned_names)
    assert "r11_v5_psro_g2_s2" in kept_names, f"deploy_minimax co-defender wrongly evicted! pruned={pruned_names}"
    assert "r11_v5_psro_g1_s1" in kept_names, f"vetted main wrongly evicted! pruned={pruned_names}"
    assert len(kept_mains) == 4, kept_mains
    assert len(kept_exploiters) <= 6, f"Exploiter cap violated: {len(kept_exploiters)}"
    assert {"exp_g1_self", "exp_g1_cross"} == pruned_names, f"Expected 2 weakest older exploiters evicted, got {pruned_names}"
    assert DFA_REF_MEMBER_NAME in kept_names

    # 2. Vetted mains floor test: 6 mains + 6 exploiters (all with high nash_w) + dfa_ref + 1 live anchor = 14 -> max_size=12
    #    Exploiters MUST be demoted so all 6 vetted mains are retained!
    entries_6m = [
        make_dfa_ref_entry("r13_sim"),
        {"name": "live_anchor", "generation": 0, "is_anchor": True, "role": "anchor", "mean_wr_vs_latest_gen": 0.50},
        {"name": "main_g1_s1", "generation": 1, "is_anchor": False, "role": "main"},
        {"name": "main_g1_s2", "generation": 1, "is_anchor": False, "role": "main"},
        {"name": "main_g2_s1", "generation": 2, "is_anchor": False, "role": "main"},
        {"name": "main_g2_s2", "generation": 2, "is_anchor": False, "role": "main"},
        {"name": "main_g3_s1", "generation": 3, "is_anchor": False, "role": "main"},
        {"name": "main_g3_s2", "generation": 3, "is_anchor": False, "role": "main"},
        {"name": "exp_g1_a", "generation": 1, "is_anchor": False, "role": "exploiter_self"},
        {"name": "exp_g1_b", "generation": 1, "is_anchor": False, "role": "exploiter_cross"},
        {"name": "exp_g2_a", "generation": 2, "is_anchor": False, "role": "exploiter_self"},
        {"name": "exp_g2_b", "generation": 2, "is_anchor": False, "role": "exploiter_cross"},
        {"name": "exp_g3_a", "generation": 3, "is_anchor": False, "role": "exploiter_self"},
        {"name": "exp_g3_b", "generation": 3, "is_anchor": False, "role": "exploiter_cross"},
    ]
    w_6m = {e["name"]: (0.15 if str(e.get("role", "")).startswith("exploiter") else 0.0) for e in entries_6m}
    kept_6m, pruned_6m = prune_population(
        entries_6m,
        w_6m,
        max_size=12,
        min_nash=0.01,
        unpin_dead_anchors=True,
        min_mains=6,
        max_exploiters=6,
    )
    assert len(kept_6m) == 12 and len(pruned_6m) == 2
    assert sum(1 for e in kept_6m if e.get("role") == "main") == 6, kept_6m
    assert sum(1 for e in kept_6m if str(e.get("role", "")).startswith("exploiter")) == 4, kept_6m
    assert all(str(e.get("role", "")).startswith("exploiter") for e in pruned_6m), pruned_6m

    # 3. Verify run_nash_psro.py passes --pfsp-switch-every (default 1 and custom) into main trainers
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        rep_def = run_orchestrator(
            psro_parse_args(
                [
                    "--arch", "v5",
                    "--generations", "1",
                    "--updates-per-gen", "100",
                    "--seeds", "701", "702",
                    "--work-dir", str(td_p / "w_def"),
                    "--log-dir", str(td_p / "l_def"),
                    "--dry-run",
                ]
            )
        )
        assert rep_def["config"]["pfsp_switch_every"] == 1
        main_cmds_def = [c["cmd"] for c in rep_def["commands"] if "_train_v5_psro_" in c["stage"]]
        assert len(main_cmds_def) == 2
        for mc in main_cmds_def:
            assert "--pfsp-switch-every" in mc and mc[mc.index("--pfsp-switch-every") + 1] == "1"

        rep_cus = run_orchestrator(
            psro_parse_args(
                [
                    "--arch", "v5",
                    "--generations", "1",
                    "--updates-per-gen", "100",
                    "--seeds", "701", "702",
                    "--pfsp-switch-every", "3",
                    "--work-dir", str(td_p / "w_cus"),
                    "--log-dir", str(td_p / "l_cus"),
                    "--dry-run",
                ]
            )
        )
        assert rep_cus["config"]["pfsp_switch_every"] == 3
        main_cmds_cus = [c["cmd"] for c in rep_cus["commands"] if "_train_v5_psro_" in c["stage"]]
        for mc in main_cmds_cus:
            assert mc[mc.index("--pfsp-switch-every") + 1] == "3"


if __name__ == "__main__":
    test_exact_nash_rps_dominant_cyclic_and_step3()
    print("[PASS] test_exact_nash_rps_dominant_cyclic_and_step3")
    test_v5_payoff_json_schema_compat_and_fail_closed()
    print("[PASS] test_v5_payoff_json_schema_compat_and_fail_closed")
    test_payoff_cache_pruning_mixture_eval_and_hygiene()
    print("[PASS] test_payoff_cache_pruning_mixture_eval_and_hygiene")
    test_rand_lock_controller_v4_and_v5()
    print("[PASS] test_rand_lock_controller_v4_and_v5")
    test_run_nash_psro_dry_run_and_py_compile()
    print("[PASS] test_run_nash_psro_dry_run_and_py_compile")
    test_r8_bug1_bug2_pair_eval_cmd_flags()
    print("[PASS] test_r8_bug1_bug2_pair_eval_cmd_flags")
    test_r8_bug3_hygiene_parser_real_v5_stdout_and_jsonl()
    print("[PASS] test_r8_bug3_hygiene_parser_real_v5_stdout_and_jsonl")
    test_r8_bug4_step3_ordering_includes_trained_mains_before_exploiters()
    print("[PASS] test_r8_bug4_step3_ordering_includes_trained_mains_before_exploiters")
    test_r8_rand_lock_rust_per_env_and_1103_ckpt_eval_compat()
    print("[PASS] test_r8_rand_lock_rust_per_env_and_1103_ckpt_eval_compat")
    test_r9_select_main_init_member_and_mask_provenance()
    print("[PASS] test_r9_select_main_init_member_and_mask_provenance")
    test_r9_resume_gen3_4_cache_migration_and_45_hits()
    print("[PASS] test_r9_resume_gen3_4_cache_migration_and_45_hits")
    test_r10_qre_equilibrium_convergence_symmetry_monotonicity_and_export()
    print("[PASS] test_r10_qre_equilibrium_convergence_symmetry_monotonicity_and_export")
    test_r10_cross_basin_init_fix_and_distinct_seed_inits_and_psro_flags()
    print("[PASS] test_r10_cross_basin_init_fix_and_distinct_seed_inits_and_psro_flags")
    test_r10_v5_type_explore_eps_math_and_cpu_training()
    print("[PASS] test_r10_v5_type_explore_eps_math_and_cpu_training")
    test_phase1_dual_view_dfa_ref_anchor_equilibrium()
    print("[PASS] test_phase1_dual_view_dfa_ref_anchor_equilibrium")
    test_phase1_fork_stage_scheduler_and_actor_adam_eps()
    print("[PASS] test_phase1_fork_stage_scheduler_and_actor_adam_eps")
    test_phase1_run_nash_psro_multimap_mode27_dfa_ref_anchor_and_harvester()
    print("[PASS] test_phase1_run_nash_psro_multimap_mode27_dfa_ref_anchor_and_harvester")
    test_r12_restricted_minimax_deploy_on_r11_gen2_end()
    print("[PASS] test_r12_restricted_minimax_deploy_on_r11_gen2_end")
    test_r12_orchestrator_four_bug_fixes()
    print("[PASS] test_r12_orchestrator_four_bug_fixes")
    test_r13_startup_pfsp_slot_sampling_avoids_dead_last_ckpt()
    print("[PASS] test_r13_startup_pfsp_slot_sampling_avoids_dead_last_ckpt")
    test_r13_exploiter_hygiene_ignores_warmup_updates()
    print("[PASS] test_r13_exploiter_hygiene_ignores_warmup_updates")
    test_r13_prune_population_deploy_minimax_and_exploiter_cap_and_pfsp_switch_every()
    print("[PASS] test_r13_prune_population_deploy_minimax_and_exploiter_cap_and_pfsp_switch_every")
    print("ALL NASH-PSRO & RANDLOCK CPU TESTS PASSED.")
