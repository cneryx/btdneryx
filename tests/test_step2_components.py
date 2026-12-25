"""
Comprehensive Unit & Integration Tests for Step 2A Components:
  1. `set_fork_archive` + `is_forked_out` + hard `sim_hash` check + GRU burn-in zero-grad masking
     + `train_v5.py` Step 2 hooks (`--fork-archive`, `--strategy-z`, `--forbid-farm`, `--payoff-json`,
     `--pfsp-mode nash`, `--search-every`).
  2. `restore_groups_from_snapshots` + `rl/counterfactual_search.py` end-to-end search & distill.
  3. `rl/distill_v5.py` multi-teacher strategy-conditioned merge smoke test.
  4. `scripts/eval_v5_scoreboard.py` Exact Zero-Sum Maximin Nash solver & `path:z` within-weights H2H.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.counterfactual_search import (
    distill_search_targets,
    harvest_roots_from_policy,
    run_counterfactual_search,
)
from rl.distill_v5 import parse_args as distill_parse_args, run_v5_distill
from rl.train_v5 import (
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    V5DFAGruPolicy,
    compute_semimdp_gae_bce_masked_jit,
    load_v5_model,
    make_strategy_z_tensor,
    parse_args as v5_parse_args,
    run_v5_training,
    save_v5_checkpoint,
)
from scripts.build_fork_archive import load_fork_archive, save_fork_archive
from scripts.eval_v5_scoreboard import (
    main as eval_main,
    parse_ckpt_z_spec,
    solve_zero_sum_nash,
)

EXPECTED_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"
ARM_A_CKPT = REPO_ROOT / "checkpoints_step1_ab" / "arm_a_oracle_ptr" / "latest.pt"


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_1_fork_archive_is_forked_and_burnin_zero_grad() -> None:
    dev = _device()
    N = 8
    # Neural-only slots (mode=0) MUST fork cleanly when fork_prob=1.0
    env = btdb_env.VecOffsideEnv("data", N, 6, 300, 0, 0.0, False, ["data/maps/offside.toml"], 0, True, False)
    sim_hash = env.sim_hash()
    assert sim_hash == EXPECTED_SIM_HASH, f"sim_hash drifted: {sim_hash}"

    obs = np.empty((N, V5_OBS_DIM), dtype=np.uint16)
    tm = np.empty((N, V5_NUM_TYPES), dtype=np.bool_)
    pm = np.empty((N, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand = np.empty((N, 3, 2), dtype=np.uint64)
    obs1 = np.empty((N, V5_OBS_DIM), dtype=np.uint16)
    tm1 = np.empty((N, V5_NUM_TYPES), dtype=np.bool_)
    pm1 = np.empty((N, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand1 = np.empty((N, 3, 2), dtype=np.uint64)
    rew = np.empty((N,), dtype=np.float32)
    done = np.empty((N,), dtype=np.float32)
    rnd = np.empty((N,), dtype=np.int32)
    win = np.empty((N,), dtype=np.int32)
    aw = np.ones((N,), dtype=np.uint8)
    dt = np.ones((N,), dtype=np.uint8)
    aw1 = np.ones((N,), dtype=np.uint8)
    dt1 = np.ones((N,), dtype=np.uint8)
    is_forked = np.zeros((N,), dtype=np.uint8)

    # Harvest real mid-game snapshots from a drill_mix env (R11, R17, R21)
    src_env = btdb_env.VecOffsideEnv("data", 20, 6, 4000, 5, 0.0, True, ["data/maps/offside.toml"], 0, True, False)
    src_snaps = [src_env.snapshot_env(i) for i in (17, 18, 19)]
    assert all(s.round >= 11 for s in src_snaps), f"Expected R11+ snaps, got {[s.round for s in src_snaps]}"

    # Test save/load archive + hard sim_hash verification
    with tempfile.TemporaryDirectory() as tmpdir:
        arch_path = Path(tmpdir) / "test.btdbarch"
        recs = [(bytes(s.to_bytes()), int(s.round), "test") for s in src_snaps]
        save_fork_archive(arch_path, recs, sim_hash, V5_OBS_DIM, ["data/maps/offside.toml"])
        loaded_snaps, hdr = load_fork_archive(arch_path, expected_sim_hash=sim_hash)
        assert len(loaded_snaps) == 3
        assert hdr["magic"] == "BTDBARCHv1"

        # Mismatched sim_hash MUST fail hard!
        failed_hash = False
        try:
            load_fork_archive(arch_path, expected_sim_hash="0" * 64)
        except ValueError:
            failed_hash = True
        assert failed_hash, "load_fork_archive must reject mismatched sim_hash"

        # Set fork_prob = 1.0 on short max_ticks=300 neural-only env (mode=0) so episodes terminate quickly and fork!
        env.set_fork_archive(loaded_snaps, 1.0)
        assert env.fork_archive_len == 3
        env.reset_v5_into_bf16(
            obs, tm, pm, place_mode="oracle_ptr", cand_bits_p0=cand,
            obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1,
        )

        z = np.zeros((N,), dtype=np.int64)
        forked_hits = 0
        for _ in range(80):
            env.step_v5_into_bf16(
                z, z, z, z, z, z,
                obs, tm, pm, rew, done, rnd, win, aw, dt,
                place_mode="oracle_ptr", cand_bits_p0=cand,
                obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1,
                awake_p1=aw1, dt_p1=dt1, is_forked_out=is_forked,
            )
            if (done > 0.5).any():
                d_idx = np.flatnonzero(done > 0.5)
                assert np.all(is_forked[d_idx] == 1), f"fork_prob=1.0 must set is_forked=1 on done for neural slots, got {is_forked[d_idx]}"
                # Every forked slot must now be at an archive round >= 11
                for i in d_idx:
                    assert env.snapshot_env_round(int(i)) >= 11
                forked_hits += int(d_idx.size)
                break
            else:
                assert np.all(is_forked == 0), "is_forked must be 0 when done == 0"
        assert forked_hits > 0, "Expected at least one episode termination + fork"

        # Neural-only slot guard: scripted bot env (mode=5) MUST NEVER fork even with fork_prob=1.0!
        bot_env = btdb_env.VecOffsideEnv("data", N, 6, 300, 5, 0.0, False, ["data/maps/offside.toml"], 0, True, False)
        bot_env.set_fork_archive(loaded_snaps, 1.0)
        bot_env.reset_v5_into_bf16(obs, tm, pm, place_mode="oracle_ptr", cand_bits_p0=cand)
        bot_done_seen = False
        for _ in range(80):
            bot_env.step_v5_into_bf16(
                z, z, z, None, None, None,
                obs, tm, pm, rew, done, rnd, win, aw, dt,
                place_mode="oracle_ptr", cand_bits_p0=cand, is_forked_out=is_forked,
            )
            assert np.all(is_forked == 0), f"Scripted bot slot must NEVER fork, got {is_forked}"
            if (done > 0.5).any():
                bot_done_seen = True
                for i in np.flatnonzero(done > 0.5):
                    assert bot_env.snapshot_env_round(int(i)) == 1
                break
        assert bot_done_seen, "Expected scripted bot episode to terminate and reset to R1"

        # Clear fork archive and confirm is_forked == 0 on next done
        env.clear_fork_archive()
        assert env.fork_archive_len == 0
        env.reset_v5_into_bf16(
            obs, tm, pm, place_mode="oracle_ptr", cand_bits_p0=cand,
            obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1,
        )
        for _ in range(80):
            env.step_v5_into_bf16(
                z, z, z, z, z, z,
                obs, tm, pm, rew, done, rnd, win, aw, dt,
                place_mode="oracle_ptr", cand_bits_p0=cand,
                obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1,
                awake_p1=aw1, dt_p1=dt1, is_forked_out=is_forked,
            )
            assert np.all(is_forked == 0)
            if (done > 0.5).any():
                break

        # Verify GRU burn-in zero-masking on GAE advantages & zero-grad loss!
        T_b, L_b = 6, 2
        rew_b = torch.zeros((T_b, L_b), device=dev)
        rew_b[5, 0] = 10.0
        rew_b[5, 1] = -10.0
        done_b = torch.zeros((T_b, L_b), device=dev)
        done_b[5, :] = 1.0
        aw_b = torch.ones((T_b, L_b), device=dev)
        dt_b = torch.ones((T_b, L_b), device=dev)
        val_b = torch.full((T_b, L_b), 0.5, device=dev)
        nv_b = torch.full((L_b,), 0.5, device=dev)
        # First 3 steps are burn-in (valid_grad = 0.0), last 3 steps are active (1.0)
        vg_b = torch.ones((T_b, L_b), device=dev)
        vg_b[:3, :] = 0.0
        ret_m, adv_m = compute_semimdp_gae_bce_masked_jit(rew_b, done_b, aw_b, dt_b, val_b, nv_b, vg_b, 1.0, 0.99)
        assert torch.all(adv_m[:3, :] == 0.0), "Burn-in steps must have exact zero advantage"
        eff_adv = adv_m[3:, :]
        assert abs(float(eff_adv.mean().item())) < 1e-5, "Active advantages must normalize to mean ~ 0"
        assert abs(float(eff_adv.std(unbiased=False).item()) - 1.0) < 1e-3

        # All-burnin batch must yield exact zero adv and zero grad when masked
        vg_zero = torch.zeros((T_b, L_b), device=dev)
        _, adv_z = compute_semimdp_gae_bce_masked_jit(rew_b, done_b, aw_b, dt_b, val_b, nv_b, vg_zero, 1.0, 0.99)
        assert torch.all(adv_z == 0.0)

        # End-to-end train_v5.py smoke test with fork-archive + burnin + strategy-z mix + forbid-farm + payoff-json + search-every!
        sdir = Path(tmpdir) / "train_step2"
        ldir = Path(tmpdir) / "league_step2"
        ldir.mkdir(parents=True, exist_ok=True)
        # Seed 2 league ckpts + a payoff JSON to exercise --payoff-json + --pfsp-mode nash
        m_tmp = V5DFAGruPolicy(spatial_arch="oracle_ptr", z_dim=4).to(dev)
        save_v5_checkpoint(str(ldir / "opp_a.pt"), m_tmp, None, None, 1, 0, sim_hash)
        save_v5_checkpoint(str(ldir / "opp_b.pt"), m_tmp, None, None, 2, 0, sim_hash)
        payoff_p = Path(tmpdir) / "payoff.json"
        payoff_p.write_text(json.dumps({
            "h2h": {
                "matrix": {
                    "opp_a": {"opp_b": {"wr_pct": 65.0}},
                    "opp_b": {"opp_a": {"wr_pct": 35.0}},
                },
                "nash": {"weights": {"opp_a": 1.0, "opp_b": 0.0}},
            }
        }), encoding="utf-8")

        args = v5_parse_args([
            "--spatial-arch", "oracle_ptr",
            "--save-dir", str(sdir),
            "--league-dir", str(ldir),
            "--payoff-json", str(payoff_p),
            "--pfsp-mode", "nash",
            "--fork-archive", str(arch_path),
            "--fork-prob", "0.50",
            "--fork-burnin", "4",
            "--strategy-z", "mix",
            "--forbid-farm",
            "--search-every", "2",
            "--allow-broken-search",
            "--search-roots", "4",
            "--search-k", "4",
            "--search-r", "2",
            "--search-h", "12",
            "--search-distill-steps", "1",
            "--num-envs", "16",
            "--rollout-steps", "16",
            "--max-ticks", "400",
            "--updates", "2",
            "--minibatches", "4",
            "--ppo-epochs", "1",
            "--mode", "22",
            "--sim2real",
            "--log-every", "1",
            "--save-every", "2",
        ])
        run_v5_training(args)
        assert (sdir / "latest.pt").exists()
        # Verify --forbid-farm produced strictly 0 Farm placements in metrics JSONL!
        metrics = [json.loads(line) for line in (sdir / "train_metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        assert all(m["farm_places_upd"] == 0 for m in metrics), f"--forbid-farm leaked farm placements: {metrics}"

    print("[PASS] test_1_fork_archive_is_forked_and_burnin_zero_grad")


def test_2_restore_groups_and_counterfactual_search() -> None:
    dev = _device()
    amp_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32

    # 1. Verify restore_groups_from_snapshots clones B distinct roots into B * G slots identically
    src_env = btdb_env.VecOffsideEnv("data", 20, 6, 4000, 5, 0.0, True, ["data/maps/offside.toml"], 0, True, False)
    snaps = [src_env.snapshot_env(0), src_env.snapshot_env(17), src_env.snapshot_env(18), src_env.snapshot_env(19)]
    B_g, G_sz = 4, 6
    grp_env = btdb_env.VecOffsideEnv("data", B_g * G_sz, 6, 4000, 0, 0.0, False, ["data/maps/offside.toml"], 0, True, False)
    grp_env.restore_groups_from_snapshots(snaps, G_sz)

    obs0 = np.empty((B_g * G_sz, V5_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((B_g * G_sz, V5_NUM_TYPES), dtype=np.bool_)
    pm0 = np.empty((B_g * G_sz, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand0 = np.empty((B_g * G_sz, 3, 2), dtype=np.uint64)
    grp_env.extract_obs_v5_into_bf16(obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0)

    for b in range(B_g):
        base = b * G_sz
        exp_r = snaps[b].round
        for g in range(G_sz):
            slot = base + g
            assert grp_env.snapshot_env_round(slot) == exp_r
            assert np.array_equal(obs0[slot], obs0[base]), f"Group {b} slot {g} obs diverged from slot 0"
            assert np.array_equal(tm0[slot], tm0[base])

    # 2. End-to-end Gumbel Counterfactual Search + Distill on Arm A oracle_ptr checkpoint (or fresh if missing / old feat dim)
    model = None
    if ARM_A_CKPT.exists():
        cand_m, _ = load_v5_model(str(ARM_A_CKPT), dev, allow_hash_mismatch=True)
        if cand_m.oracle_feat_dim == int(btdb_env.V5_ORACLE_FEAT_DIM):
            model = cand_m
    if model is None:
        torch.manual_seed(17)
        model = V5DFAGruPolicy(spatial_arch="oracle_ptr", z_dim=4).to(dev)
        with torch.no_grad():
            model.critic_head[2].weight.mul_(50.0)
    model.eval()

    roots = harvest_roots_from_policy(
        model, n_roots=8, opp_mode=0, n_envs=16, sim2real=True, device=dev, amp_dtype=amp_dtype,
    )
    assert len(roots) == 8

    ds = run_counterfactual_search(
        roots, model, opp_mode=0, K=8, R=2, H=32,
        force_macro_probe=True, sim2real=True, device=dev, amp_dtype=amp_dtype, seed=11,
    )
    st = ds["stats"]
    assert st["B"] == 8 and st["K"] == 8 and st["R"] == 2 and st["H"] == 32
    assert st["q_spread_max"] > 0.0, f"Expected non-trivial Q spread, got {st}"

    pi_s = ds["pi_search_type"]
    assert pi_s.shape == (8, V5_NUM_TYPES)
    assert torch.allclose(pi_s.sum(dim=-1), torch.ones(8, device=pi_s.device), atol=1e-4)
    assert torch.all(pi_s[~ds["type_mask"]] == 0.0), "pi_search_type placed mass on illegal action"
    assert torch.all((ds["v_target"] >= 0.0) & (ds["v_target"] <= 1.0))

    # 1 distill step MUST strictly reduce KL!
    actor_p = [p for n, p in model.named_parameters() if not n.startswith("critic_")]
    critic_p = [p for n, p in model.named_parameters() if n.startswith("critic_")]
    opt_a = torch.optim.AdamW(actor_p, lr=5e-4, eps=1e-5)
    opt_c = torch.optim.AdamW(critic_p, lr=5e-4, eps=1e-5)
    cf_np, cxy_np = grp_env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    dres = distill_search_targets(
        model, opt_a, opt_c, ds, steps=2,
        oracle_cand_feats=torch.from_numpy(cf_np).to(dev),
        oracle_cand_xy=torch.from_numpy(cxy_np).to(dev),
    )
    assert dres["kl_after"] < dres["kl_before"], f"Expected KL to decrease: {dres}"
    print(
        f"[PASS] test_2_restore_groups_and_counterfactual_search "
        f"(Q_spread={st['q_spread_mean']:.4f}/{st['q_spread_max']:.4f}, KL {dres['kl_before']:.4f}->{dres['kl_after']:.4f})"
    )


def test_3_distill_v5_multi_teacher_merge() -> None:
    dev = _device()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        sim_hash = btdb_env.sim_hash("data", ["data/maps/offside.toml"])
        t_paths = {}
        for idx, role in enumerate(("main", "rush", "farm")):
            torch.manual_seed(100 + idx)
            m = V5DFAGruPolicy(spatial_arch="oracle_ptr", z_dim=4).to(dev)
            p = tmp / f"teacher_{role}.pt"
            save_v5_checkpoint(str(p), m, None, None, 10 + idx, 0, sim_hash, extra={"tag": role})
            t_paths[role] = p

        out_ckpt = tmp / "student_merged.pt"
        d_args = distill_parse_args([
            "--main-teacher", str(t_paths["main"]),
            "--rush-teacher", str(t_paths["rush"]),
            "--farm-teacher", str(t_paths["farm"]),
            "--out", str(out_ckpt),
            "--opp-modes", "5",
            "--envs-per-slot", "4",
            "--rollout-steps", "12",
            "--iters", "3",
            "--epochs", "2",
            "--minibatches", "2",
            "--lr", "5e-4",
            "--log-every", "1",
        ])
        res = run_v5_distill(d_args)
        assert out_ckpt.exists()
        hist = res["history"]
        assert len(hist) == 3
        for rec in hist:
            assert np.isfinite(rec["kl_type"]) and np.isfinite(rec["vf_bce"])

        # Verify loaded student responds distinctly to z=rush vs z=farm vs z=uncond
        stu, ck = load_v5_model(str(out_ckpt), dev)
        stu.eval()
        assert ck["sim_hash"] == EXPECTED_SIM_HASH
        obs_t = torch.randn(2, V5_OBS_DIM, device=dev)
        h0 = stu.init_hidden(2, dev)
        z_r = make_strategy_z_tensor("rush", 2, 4, dev)
        z_f = make_strategy_z_tensor("farm", 2, 4, dev)
        z_u = make_strategy_z_tensor("uncond", 2, 4, dev)
        with torch.no_grad():
            lr, _, _ = stu.forward_actor_step(obs_t, h0, z=z_r)
            lf, _, _ = stu.forward_actor_step(obs_t, h0, z=z_f)
            lu, _, _ = stu.forward_actor_step(obs_t, h0, z=z_u)
        assert not torch.allclose(lr, lf), "Student logits must vary across z=rush vs z=farm"
        assert not torch.allclose(lr, lu), "Student logits must vary across z=rush vs z=uncond"
    print(f"[PASS] test_3_distill_v5_multi_teacher_merge (KL_type {hist[0]['kl_type']:.4f} -> {hist[-1]['kl_type']:.4f})")


def test_4_nash_solver_and_path_z_scoreboard_h2h() -> None:
    # 1. Exact analytical checks of Zero-Sum Maximin Nash solver
    # Case A: 2-player dominated game
    A2 = np.array([[0.0, 0.4], [-0.4, 0.0]], dtype=np.float64)
    w2, v2, e2, _ = solve_zero_sum_nash(A2)
    assert np.allclose(w2, [1.0, 0.0], atol=1e-6), f"2p Nash mismatch: {w2}"
    assert e2 < 1e-6

    # Case B: Skewed 3-player Rock-Paper-Scissors: exact Nash = [0.25, 0.25, 0.50]
    A3 = np.array([
        [0.0,  0.4, -0.2],
        [-0.4, 0.0,  0.2],
        [0.2, -0.2,  0.0],
    ], dtype=np.float64)
    w3, v3, e3, s3 = solve_zero_sum_nash(A3)
    assert np.allclose(w3, [0.25, 0.25, 0.50], atol=1e-5), f"3p skewed RPS mismatch: {w3} ({s3})"
    assert abs(v3) < 1e-5 and e3 < 1e-5

    # Case C: 4-player game with 1 strictly dominated strategy (idx 0) + skewed 3-cycle
    A4 = np.array([
        [0.0, -0.5, -0.5, -0.5],
        [0.5,  0.0,  0.4, -0.2],
        [0.5, -0.4,  0.0,  0.2],
        [0.5,  0.2, -0.2,  0.0],
    ], dtype=np.float64)
    w4, v4, e4, s4 = solve_zero_sum_nash(A4)
    assert np.allclose(w4, [0.0, 0.25, 0.25, 0.50], atol=1e-5), f"4p Nash mismatch: {w4} ({s4})"
    assert e4 < 1e-5

    # 2. Windows-safe `path:z` parser check
    p1, z1 = parse_ckpt_z_spec(r"C:\Users\Chris\main.pt:farm")
    assert str(p1).endswith("main.pt") and z1 == "farm"
    p2, z2 = parse_ckpt_z_spec(r"C:\Users\Chris\main.pt", default_z="rush")
    assert str(p2).endswith("main.pt") and z2 == "rush"
    p3, z3 = parse_ckpt_z_spec("checkpoints/main.pt:uncond")
    assert z3 == "uncond"

    # 3. Within-weights `path:z` H2H + automatic Nash table in eval_v5_scoreboard.py
    dev = _device()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ckpt_p = tmp / "main.pt"
        m = V5DFAGruPolicy(spatial_arch="oracle_ptr", z_dim=4).to(dev)
        save_v5_checkpoint(str(ckpt_p), m, None, None, 1, 0, EXPECTED_SIM_HASH)

        out_md = tmp / "z_ablation.md"
        out_json = tmp / "z_ablation.json"
        rc = eval_main([
            "--ckpts", f"{ckpt_p}:farm", f"{ckpt_p}:rush",
            "--skip-bots",
            "--h2h",
            "--h2h-games", "6",
            "--batch-size", "6",
            "--max-ticks", "1200",
            "--sim2real",
            "--out-md", str(out_md),
            "--out-json", str(out_json),
        ])
        assert rc == 0
        md_txt = out_md.read_text(encoding="utf-8")
        rep = json.loads(out_json.read_text(encoding="utf-8"))
        assert "Exact Zero-Sum Maximin Nash Equilibrium" in md_txt
        assert ":farm" in md_txt and ":rush" in md_txt
        nash = rep["h2h"]["nash"]
        assert abs(sum(nash["weights"].values()) - 1.0) < 1e-4
        assert nash["max_exploitability"] < 1e-4
        assert "bootstrap_ci" in nash and "weights_ci95" in nash["bootstrap_ci"]
        assert "seat_skew" in rep["h2h"]
    print(f"[PASS] test_4_nash_solver_and_path_z_scoreboard_h2h (solver={s4}, 4p_expl={e4:.2e})")


def test_5_gate0_contracts() -> None:
    from rl.train_spatial import (
        SpatialDFAGruPolicy,
        apply_sim2real_obs_mask,
        build_sim2real_obs_mask,
        load_spatial_model,
        parse_args as spatial_parse_args,
        run_ppo_training,
        save_spatial_checkpoint,
    )
    from scripts.eval_spatial_scoreboard import (
        bootstrap_nash_ci,
        main as spatial_eval_main,
    )
    from scripts.run_critic_audit import run_paired_forks
    from btdb_live.bloon_tracker import _DEFAULT_RED_SPEED_PX_S, _DEFAULT_SPEED_MULTS
    from btdb_live.config import BLOON_IS_MOAB, BLOON_MOAB_HP, BLOON_NAMES, BLOON_RBE

    dev = _device()

    # 1. btdb_live 14-bloon parity & 85.99 px/s red speed
    assert abs(_DEFAULT_RED_SPEED_PX_S - 85.99) < 1e-6
    assert len(_DEFAULT_SPEED_MULTS) == 14
    assert len(BLOON_NAMES) == 14 and "Ddt" not in BLOON_NAMES
    assert len(BLOON_RBE) == 14 and len(BLOON_IS_MOAB) == 14 and len(BLOON_MOAB_HP) == 14

    # 2. apply_sim2real_obs_mask preserves opponent Ace plane_y (+10) while masking Farm bank_norm (+10)
    mask = build_sim2real_obs_mask(V5_OBS_DIM, dev, torch.float32)
    obs = torch.zeros((2, V5_OBS_DIM), dtype=torch.float32, device=dev)
    # Slot 0: opponent Monkey Ace (is_ace at +3 = 1.0, plane_x=+9, plane_y=+10)
    obs[:, 508 + 0] = 1.0
    obs[:, 508 + 3] = 1.0
    obs[:, 508 + 8] = 1.0
    obs[:, 508 + 9] = 0.42
    obs[:, 508 + 10] = 0.77
    obs[:, 508 + 11] = 0.5
    # Slot 1: opponent Banana Farm (is_farm at +2 = 1.0, is_ace at +3 = 0.0, bank_norm=+10)
    obs[:, 508 + 12 + 0] = 1.0
    obs[:, 508 + 12 + 2] = 1.0
    obs[:, 508 + 12 + 10] = 0.88
    out_buf = torch.empty_like(obs)
    masked = apply_sim2real_obs_mask(obs, mask, out=out_buf)
    assert masked is out_buf
    assert torch.allclose(masked[:, 508 + 9], torch.full((2,), 0.42, device=dev))
    assert torch.allclose(masked[:, 508 + 10], torch.full((2,), 0.77, device=dev)), "opp Ace plane_y must be preserved!"
    assert torch.all(masked[:, 508 + 8] == 0.0) and torch.all(masked[:, 508 + 11] == 0.0)
    assert torch.all(masked[:, 508 + 12 + 10] == 0.0), "opp Farm bank_norm must stay zeroed!"

    # 3. sim_hash mismatch hard rejection & --allow-hash-mismatch override (both spatial and V5)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        sp_m = SpatialDFAGruPolicy().to(dev)
        sp_p = tmp / "sp_bad.pt"
        save_spatial_checkpoint(str(sp_p), sp_m, torch.optim.SGD(sp_m.parameters(), lr=1e-3), 1, sim_hash="0" * 64)
        rejected = False
        try:
            load_spatial_model(str(sp_p), dev, expected_sim_hash=EXPECTED_SIM_HASH, allow_hash_mismatch=False)
        except ValueError:
            rejected = True
        assert rejected, "load_spatial_model must reject mismatched sim_hash"
        load_spatial_model(str(sp_p), dev, expected_sim_hash=EXPECTED_SIM_HASH, allow_hash_mismatch=True)

        v5_m = V5DFAGruPolicy(spatial_arch="oracle_ptr", z_dim=4).to(dev)
        v5_p = tmp / "v5_bad.pt"
        save_v5_checkpoint(str(v5_p), v5_m, None, None, 1, 0, "0" * 64)
        rejected_v5 = False
        try:
            load_v5_model(str(v5_p), dev, expected_sim_hash=EXPECTED_SIM_HASH, allow_hash_mismatch=False)
        except ValueError:
            rejected_v5 = True
        assert rejected_v5, "load_v5_model must reject mismatched sim_hash"
        load_v5_model(str(v5_p), dev, expected_sim_hash=EXPECTED_SIM_HASH, allow_hash_mismatch=True)

        # 4. eval_spatial_scoreboard.py Nash bootstrap CI + seat skew
        sp_a = tmp / "sp_a.pt"
        sp_b = tmp / "sp_b.pt"
        save_spatial_checkpoint(str(sp_a), sp_m, torch.optim.SGD(sp_m.parameters(), lr=1e-3), 1, sim_hash=EXPECTED_SIM_HASH)
        save_spatial_checkpoint(str(sp_b), sp_m, torch.optim.SGD(sp_m.parameters(), lr=1e-3), 2, sim_hash=EXPECTED_SIM_HASH)
        sp_json = tmp / "sp_sb.json"
        sp_md = tmp / "sp_sb.md"
        rc_sp = spatial_eval_main([
            "--ckpts", str(sp_a), str(sp_b),
            "--skip-bots", "--h2h", "--h2h-games", "4", "--batch-size", "4",
            "--max-ticks", "800", "--sim2real", "--seed", "7",
            "--out-json", str(sp_json), "--out-md", str(sp_md),
        ])
        assert rc_sp == 0
        sp_rep = json.loads(sp_json.read_text(encoding="utf-8"))
        assert "seat_skew" in sp_rep["h2h"] and "seat_skew_pp" in sp_rep["h2h"]["pairs"][0]
        assert "bootstrap_ci" in sp_rep["h2h"]["nash"]
        bci = bootstrap_nash_ci(sp_rep["h2h"]["matrix"], [c["meta"]["label"] for c in sp_rep["checkpoints"]], n_boot=100, seed=0)
        assert len(bci["weights_ci95"]) == 2 and len(bci["game_value_ci95"]) == 2

        # 5. train_spatial.py has_league with empty league_dir & cycle_updates > 0
        s_args = spatial_parse_args([
            "--save-dir", str(tmp / "sp_cyc"),
            "--league-dir", str(tmp / "sp_cyc_league"),
            "--cycle-updates", "1",
            "--updates", "2",
            "--num-envs", "16",
            "--rollout-steps", "8",
            "--max-ticks", "400",
            "--minibatches", "2",
            "--ppo-epochs", "1",
            "--mode", "22",
            "--eval-games", "0",
            "--no-cuda-graph",
            "--sim2real",
        ])
        run_ppo_training(s_args)
        assert (tmp / "sp_cyc_league" / "spatial_c1.pt").exists()
        assert (tmp / "sp_cyc_league" / "spatial_c2.pt").exists()

    # 6. run_critic_audit.py rejects odd R for split-half separation
    odd_rejected = False
    try:
        run_paired_forks([], None, "data", ["data/maps/offside.toml"], 5, 3, 1, [1], 0.9997, 0.95, 6, 400, False, None, dev, torch.float32, 0)
    except ValueError:
        odd_rejected = True
    assert odd_rejected, "run_paired_forks must reject odd R for split-half separation"

    # 7. VecOffsideEnv set_disable_reserve masks V5 types 18..=23 and ptr_masks[12..=13]
    env_r = btdb_env.VecOffsideEnv("data", 4, 6, 400, 5, 0.0, False, ["data/maps/offside.toml"], 0, True, False, 123)
    env_r.set_disable_reserve(True)
    obs_r = np.empty((4, V5_OBS_DIM), dtype=np.uint16)
    tm_r = np.empty((4, V5_NUM_TYPES), dtype=np.bool_)
    pm_r = np.empty((4, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cb_r = np.empty((4, 3, 2), dtype=np.uint64)
    env_r.reset_v5_into_bf16(obs_r, tm_r, pm_r, place_mode="oracle_ptr", cand_bits_p0=cb_r)
    assert not tm_r[:, 18:24].any(), "set_disable_reserve(True) must mask out types 18..=23"
    assert (pm_r[:, 12:14] == 0).all(), "set_disable_reserve(True) must zero ptr_masks[12..=13]"

    print("[PASS] test_5_gate0_contracts")


if __name__ == "__main__":
    test_1_fork_archive_is_forked_and_burnin_zero_grad()
    test_2_restore_groups_and_counterfactual_search()
    test_3_distill_v5_multi_teacher_merge()
    test_4_nash_solver_and_path_z_scoreboard_h2h()
    test_5_gate0_contracts()
    print("\nALL STEP 2A + GATE 0 COMPONENT TESTS PASSED!")
