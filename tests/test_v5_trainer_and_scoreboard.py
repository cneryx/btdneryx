"""
Comprehensive Unit & Smoke Tests for Step 1B V5 Trainer (`rl/train_v5.py`)
and V5 Scoreboard (`scripts/eval_v5_scoreboard.py`).
"""

from __future__ import annotations

import os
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
from rl.train_v5 import (
    SPATIAL_WORDS,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    V5_P1_COMPACT_DIM,
    V5DFAGruPolicy,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    _make_v5_swap_cols,
    act_v5_batch,
    build_awake_packed_plan,
    build_sim2real_obs_mask,
    compute_semimdp_gae_bce_jit,
    load_v5_model,
    parse_args as v5_parse_args,
    reconstruct_v5_p1_from_compact,
    run_v5_training,
    save_v5_checkpoint,
)
from scripts.eval_v5_scoreboard import (
    evaluate_v5_h2h_pair,
    evaluate_v5_vs_bot,
    main as eval_main,
)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_forward_backward_both_arches_and_z_code() -> None:
    dev = _device()
    env = btdb_env.VecOffsideEnv("data", 8, 6, 2000, 5, 0.0, False, ["data/maps/offside.toml"], 0, True, False)
    cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    sp_np = env.map_spatial_table()

    cand_feats = torch.from_numpy(cf_np).to(dev)
    cand_xy = torch.from_numpy(cxy_np).to(dev)
    sp_table = torch.from_numpy(sp_np).to(dev)

    B = 6
    obs = torch.randn(B, V5_OBS_DIM, device=dev)
    # Populate valid own towers at slots 0, 1, 2
    obs[:, 220:508] = 0.0
    for s, k_off in ((0, 1), (1, 2), (2, 3)):
        base = 220 + s * 12
        obs[:, base] = 1.0
        obs[:, base + k_off] = 1.0
        obs[:, base + 4] = 0.3 + 0.1 * s
        obs[:, base + 5] = 0.4 + 0.1 * s
        obs[:, base + 6] = 0.5

    for arch in ("oracle_ptr", "resunet_micro"):
        model = V5DFAGruPolicy(spatial_arch=arch, z_dim=4).to(dev)
        h = model.init_hidden(B, dev)
        hc = model.init_critic_hidden(B, dev)
        z0 = None
        z1 = torch.ones(B, 4, device=dev)

        tl0, h_out, _ = model.forward_actor_step(obs, h, z=z0)
        tl1, _, _ = model.forward_actor_step(obs, h, z=z1)
        assert tl0.shape == (B, V5_NUM_TYPES)
        assert not torch.allclose(tl0, tl1), f"{arch}: non-zero z must affect actor logits"

        rv0, _ = model.forward_critic_step(obs, hc, z=z0)
        rv1, _ = model.forward_critic_step(obs, hc, z=z1)
        assert rv0.shape == (B,)
        assert not torch.allclose(rv0, rv1), f"{arch}: non-zero z must affect critic values"
        v = model.value_from_raw(rv0)
        assert torch.all((v > 0.0) & (v < 1.0))

        # Pointer head
        verbs = torch.tensor([0, 1, 2, 3, 7, 12], dtype=torch.long, device=dev)
        ptr_logits = model.tower_ptr_logits(h_out, obs, verbs)
        assert ptr_logits.shape == (B, 24)

        slots = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long, device=dev)
        mids = torch.zeros(B, dtype=torch.long, device=dev)
        if arch == "oracle_ptr":
            ok = model.encode_oracle_static_keys(cand_feats)
            pl_logits = model.oracle_place_logits(h_out, obs, slots, mids, ok, cand_xy)
            assert pl_logits.shape == (B, 128)
            loss = tl0.pow(2).mean() + rv0.pow(2).mean() + ptr_logits.pow(2).mean() + pl_logits.pow(2).mean()
        else:
            sgrid = model.build_static_map_grid(sp_table)
            cmask = torch.ones(B, 1200, dtype=torch.bool, device=dev)
            c_logits, u0, t_emb = model.resunet_coarse_forward(h_out, obs, slots, mids, sgrid, cmask)
            assert c_logits.shape == (B, 1200) and u0.shape == (B, 48, 40, 30)
            cc = torch.tensor([10, 50, 100, 300, 600, 900], dtype=torch.long, device=dev)
            m_logits = model.resunet_micro_logits(u0, h_out, t_emb, cc)
            assert m_logits.shape == (B, 16)
            loss = (
                tl0.pow(2).mean()
                + rv0.pow(2).mean()
                + ptr_logits.pow(2).mean()
                + c_logits.pow(2).mean()
                + m_logits.pow(2).mean()
            )

        model.zero_grad()
        loss.backward()
        missing_grad = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing_grad, f"{arch}: missing grads on {missing_grad}"
        non_finite = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not non_finite, f"{arch}: non-finite grads on {non_finite}"
    print("[PASS] test_forward_backward_both_arches_and_z_code")


def test_semimdp_awake_dt_gae_and_gru_freeze() -> None:
    dev = _device()
    # 1. Exact analytical check of compute_semimdp_gae_bce_jit with sleeping steps!
    # Trajectory (T=5, N=1):
    #   t=0: awake=1, val=0.4, enters sleep for 3 steps (emitted at t=2 with dt=4, done=0, rew=0)
    #   t=1: awake=0 (sleeping)
    #   t=2: awake=0 (sleep finishes, dt=4 emitted)
    #   t=3: awake=1, val=0.7, enters sleep -> terminal WIN (+10.0) emitted at t=4 with dt=6, done=1!
    #   t=4: awake=0 (episode terminates with +10, dt=6, done=1)
    gamma = 0.99
    lam = 0.95
    rew = torch.tensor([[0.0], [0.0], [0.0], [0.0], [10.0]], device=dev)
    done = torch.tensor([[0.0], [0.0], [0.0], [0.0], [1.0]], device=dev)
    awake_in = torch.tensor([[1.0], [0.0], [0.0], [1.0], [0.0]], device=dev)
    dt = torch.tensor([[0.0], [0.0], [4.0], [0.0], [6.0]], device=dev)
    val = torch.tensor([[0.4], [0.99], [0.99], [0.7], [0.99]], device=dev)
    next_val = torch.tensor([0.5], device=dev)

    ret, adv = compute_semimdp_gae_bce_jit(rew, done, awake_in, dt, val, next_val, gamma, lam)
    # Sleeping steps MUST have adv == 0
    for s_t in (1, 2, 4):
        assert abs(float(adv[s_t, 0])) < 1e-7, f"Sleeping step t={s_t} has non-zero adv={adv[s_t,0]}"
    # Expected raw GAE at t=3 (terminal win y_term=1.0, done=1): delta_3 = 1.0 - 0.7 = 0.3 -> ret_3 = 1.0!
    assert abs(float(ret[3, 0]) - 1.0) < 1e-5, f"Expected ret[3]=1.0, got {ret[3,0]}"
    # Expected raw GAE at t=0 (nonterm, dt=4, nv=val[3]=0.7):
    nv_eff_0 = 0.5 + (gamma ** 4) * (0.7 - 0.5)
    delta_0 = nv_eff_0 - 0.4
    gae_0 = delta_0 + (gamma ** 4) * lam * 0.3
    expected_ret_0 = min(1.0, max(0.0, gae_0 + 0.4))
    assert abs(float(ret[0, 0]) - expected_ret_0) < 1e-5, f"Expected ret[0]={expected_ret_0}, got {ret[0,0]}"
    # Normalized adv over the 2 awake steps should have mean ~ 0
    assert abs(float(adv[0, 0] + adv[3, 0])) < 1e-5

    # 2. Verify build_awake_packed_plan matches step-by-step GRU with sleeping freeze & done reset BIT-FOR-BIT!
    T, L = 8, 4
    rng = np.random.default_rng(7)
    done_cpu = np.zeros((T, L), dtype=np.bool_)
    awake_cpu = np.ones((T, L), dtype=np.bool_)
    # Env 0: sleeps at t=1,2; done at t=4; sleeps at t=6
    awake_cpu[[1, 2, 6], 0] = False
    done_cpu[4, 0] = True
    # Env 1: done at t=2 during sleep
    awake_cpu[[1, 2], 1] = False
    done_cpu[2, 1] = True
    # Env 2: all awake, no done
    # Env 3: sleeps at t=0 (carried over), wakes at t=1, done at t=5
    awake_cpu[0, 3] = False
    done_cpu[5, 3] = True

    model = V5DFAGruPolicy(spatial_arch="oracle_ptr").to(dev).eval()
    obs_seq = torch.randn(T, L, V5_OBS_DIM, device=dev)
    h0_init = torch.randn(1, L, model.gru_dim, device=dev)

    # Step-by-step reference with GRU freeze on sleeping & reset on done (disable TF32 for exact FP32 parity check)
    prev_mm_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        h_ref = h0_init.clone()
        ref_h_outs = torch.zeros(T, L, model.gru_dim, device=dev)
        with torch.no_grad():
            for t in range(T):
                _, h_out_t, h_cand = model.forward_actor_step(obs_seq[t], h_ref)
                aw_t = torch.from_numpy(awake_cpu[t]).to(dev)
                h_ref = torch.where(aw_t.view(1, L, 1), h_cand, h_ref)
                ref_h_outs[t] = h_ref.squeeze(0)
                d_t = torch.from_numpy(done_cpu[t]).to(dev)
                h_ref[:, d_t, :] = 0.0

            # Packed awake-only forward
            mb_idx = np.arange(L, dtype=np.int64)
            n_seg, flat_src, bs_np, isrc_np, idst_np = build_awake_packed_plan(done_cpu, awake_cpu, mb_idx)
            f_idx = torch.from_numpy(flat_src).to(dev)
            h_in = torch.zeros(1, n_seg, model.gru_dim, device=dev)
            if isrc_np.size > 0:
                h_in[0].index_copy_(0, torch.from_numpy(idst_np).to(dev), h0_init[0].index_select(0, torch.from_numpy(isrc_np).to(dev)))
            _, packed_h_out = model.forward_actor_packed(
                obs_seq.view(T * L, V5_OBS_DIM).index_select(0, f_idx),
                torch.from_numpy(bs_np),
                h_in,
                use_bf16=False,
            )
            ref_flat = ref_h_outs.view(T * L, model.gru_dim).index_select(0, f_idx)
            max_err = (packed_h_out - ref_flat).abs().max().item()
            assert max_err < 1e-5, f"Awake-only packed GRU mismatch: max_err={max_err}"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_mm_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
    print(f"[PASS] test_semimdp_awake_dt_gae_and_gru_freeze (max_err={max_err:.2e})")


def test_sim2real_mask_and_p0_p1_swap_symmetry() -> None:
    dev = _device()
    mask = build_sim2real_obs_mask(V5_OBS_DIM, dev, torch.float32)
    # Check privileged indices zeroed & private intent preserved
    for idx in (3, 4, 16, 17, 27, 1004, 1005, 1006, 1007, 1008, 1025):
        assert mask[idx].item() == 0.0, f"sim2real must zero idx {idx}"
    for idx in range(994, 1004):
        assert mask[idx].item() == 1.0, f"sim2real must preserve own intent idx {idx}"
    for s in range(24):
        base = 508 + s * 12
        for off in (8, 10, 11):
            assert mask[base + off].item() == 0.0

    # P0 <-> P1 compact obs reconstruction matches full obs_p1 bit-for-bit!
    N = 16
    env = btdb_env.VecOffsideEnv("data", N, 6, 4000, 0, 0.0, False, ["data/maps/offside.toml"], 0, True, False)
    obs0 = np.empty((N, V5_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((N, V5_NUM_TYPES), dtype=np.bool_)
    pm0 = np.empty((N, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand0 = np.empty((N, 3, 2), dtype=np.uint64)
    obs1_full = np.empty((N, V5_OBS_DIM), dtype=np.uint16)
    obs1_comp = np.empty((N, V5_P1_COMPACT_DIM), dtype=np.uint16)
    tm1 = np.empty((N, V5_NUM_TYPES), dtype=np.bool_)
    pm1 = np.empty((N, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand1 = np.empty((N, 3, 2), dtype=np.uint64)
    rew = np.empty((N,), dtype=np.float32)
    done = np.empty((N,), dtype=np.float32)
    rnd = np.empty((N,), dtype=np.int32)
    win = np.empty((N,), dtype=np.int32)
    aw0 = np.ones((N,), dtype=np.uint8)
    dt0 = np.ones((N,), dtype=np.uint8)
    aw1 = np.ones((N,), dtype=np.uint8)
    dt1 = np.ones((N,), dtype=np.uint8)

    env.reset_v5_into_bf16(
        obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0,
        obs_p1=obs1_full, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1,
    )
    # Step 15 random legal steps to create asymmetric towers, intents, sends, bloons!
    rng = np.random.default_rng(123)
    for _ in range(15):
        a0 = np.array([int(rng.choice(np.flatnonzero(tm0[i]))) for i in range(N)], dtype=np.int64)
        a1 = np.array([int(rng.choice(np.flatnonzero(tm1[i]))) for i in range(N)], dtype=np.int64)
        z = np.zeros(N, dtype=np.int64)
        env.step_v5_into_bf16(
            a0, z, z, a1, z, z,
            obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
            place_mode="oracle_ptr", cand_bits_p0=cand0,
            obs_p1=obs1_full, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1,
            awake_p1=aw1, dt_p1=dt1,
        )
    env.extract_obs_v5_into_bf16(
        obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0,
        obs_p1=obs1_comp, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1,
    )
    v4_sw, tail_sw = _make_v5_swap_cols(dev)
    o0_g = torch.from_numpy(obs0).view(torch.bfloat16).to(dev)
    o1_comp_g = torch.from_numpy(obs1_comp).view(torch.bfloat16).to(dev)
    o1_full_g = torch.from_numpy(obs1_full).view(torch.bfloat16).to(dev)
    o1_rec = reconstruct_v5_p1_from_compact(o0_g, o1_comp_g, v4_sw, tail_sw)
    diff = (o1_rec.float() - o1_full_g.float()).abs().max().item()
    assert diff == 0.0, f"P0<->P1 V5 swap reconstruction mismatch: max_diff={diff}"
    print("[PASS] test_sim2real_mask_and_p0_p1_swap_symmetry")


def test_end_to_end_train_ckpt_and_mixed_arch_h2h() -> None:
    dev = _device()
    amp_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ckpts = {}
        for arch in ("oracle_ptr", "resunet_micro"):
            sdir = tmp / f"ckpt_{arch}"
            ldir = tmp / f"league_{arch}"
            args = v5_parse_args([
                "--spatial-arch", arch,
                "--save-dir", str(sdir),
                "--league-dir", str(ldir),
                "--cycle-updates", "1",
                "--num-envs", "32",
                "--rollout-steps", "16",
                "--updates", "2",
                "--minibatches", "4",
                "--ppo-epochs", "2",
                "--target-kl", "0.02",
                "--mode", "22",
                "--sim2real",
                "--log-every", "1",
                "--save-every", "2",
                "--seed", "7",
            ])
            run_v5_training(args)
            lp = sdir / "latest.pt"
            assert lp.exists(), f"{arch}: latest.pt not saved"
            m, ck = load_v5_model(str(lp), dev)
            assert ck["spatial_arch"] == arch
            assert ck["obs_dim"] == V5_OBS_DIM
            assert len(ck["sim_hash"]) == 64
            ckpts[arch] = lp

        # Run V5 scoreboard CLI across BOTH checkpoints (oracle_ptr vs resunet_micro H2H!)
        out_md = tmp / "sb.md"
        out_json = tmp / "sb.json"
        rc = eval_main([
            "--ckpts", str(ckpts["oracle_ptr"]), str(ckpts["resunet_micro"]),
            "--bots", "ProFarm,Grandmaster",
            "--games", "8",
            "--batch-size", "8",
            "--h2h",
            "--h2h-games", "8",
            "--sim2real",
            "--out-md", str(out_md),
            "--out-json", str(out_json),
        ])
        assert rc == 0
        assert out_md.exists() and out_json.exists()
        md_txt = out_md.read_text(encoding="utf-8")
        assert "oracle_ptr" in md_txt and "resunet_micro" in md_txt
        assert "Mirror-Balanced H2H Payoff Matrix" in md_txt
    print("[PASS] test_end_to_end_train_ckpt_and_mixed_arch_h2h")


def test_gate3a_wait1_only_oracle_v2_and_v4_to_v5_labels() -> None:
    assert int(btdb_env.V5_ORACLE_FEAT_DIM) == 17
    N = 16
    env = btdb_env.VecOffsideEnv("data", N, 6, 4000, 5, 0.0, True, ["data/maps/offside.toml"], 0, True, False, 42)
    env.set_disable_reserve(True)
    env.set_wait1_only(True)
    assert env.wait1_only is True

    cf, cxy = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    assert cf.shape == (1, 3, 128, 17)
    assert cxy.shape == (1, 3, 128, 2)

    obs0 = np.empty((N, V5_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((N, V5_NUM_TYPES), dtype=np.bool_)
    pm0 = np.empty((N, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand0 = np.empty((N, 3, 2), dtype=np.uint64)
    rew = np.empty((N,), dtype=np.float32)
    done = np.empty((N,), dtype=np.float32)
    rnd = np.empty((N,), dtype=np.int32)
    win = np.empty((N,), dtype=np.int32)
    aw0 = np.ones((N,), dtype=np.uint8)
    dt0 = np.ones((N,), dtype=np.uint8)

    env.reset_v5_into_bf16(obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0)
    assert not tm0[:, 1:3].any(), "set_wait1_only(True) must mask Wait4 and Wait12!"
    assert not tm0[:, 18:24].any(), "set_disable_reserve(True) must mask Reserve actions!"

    # Test get_spatial_type_masks_into + v4_actions_to_v5_labels_into 100% V5 legality over 40 random steps!
    v4_tm = np.empty((N, int(btdb_env.SPATIAL_NUM_TYPES)), dtype=np.bool_)
    at_v4 = np.zeros((N,), dtype=np.int64)
    ac_v4 = np.zeros((N,), dtype=np.int64)
    af_v4 = np.zeros((N,), dtype=np.int64)
    at_v5 = np.zeros((N,), dtype=np.int64)
    a1_v5 = np.zeros((N,), dtype=np.int64)
    a2_v5 = np.zeros((N,), dtype=np.int64)
    rng = np.random.default_rng(77)

    total_non_wait = 0
    for _ in range(40):
        env.get_spatial_type_masks_into(0, v4_tm)
        for i in range(N):
            legal = np.flatnonzero(v4_tm[i])
            non_zero = legal[legal > 0]
            a = int(rng.choice(non_zero)) if non_zero.size > 0 else 0
            at_v4[i] = a
            if 1 <= a <= 3:
                cb = np.empty((1, int(btdb_env.SPATIAL_WORDS)), dtype=np.int64)
                env.get_spatial_coarse_bits_into(0, np.array([i], dtype=np.int64), np.array([a - 1], dtype=np.int64), cb)
                words = cb[0].view(np.uint64)
                nz = np.flatnonzero(words)
                w = int(nz[rng.integers(len(nz))])
                b = (int(words[w]) & -int(words[w])).bit_length() - 1
                c_cell = w * 64 + b
                fb = env.get_spatial_fine_bits(0, np.array([i], dtype=np.int64), np.array([a - 1], dtype=np.int64), np.array([c_cell], dtype=np.int64))
                f_val = int(fb[0])
                f_sub = (f_val & -f_val).bit_length() - 1
                ac_v4[i] = c_cell
                af_v4[i] = f_sub
            else:
                ac_v4[i] = 0
                af_v4[i] = 0

        env.v4_actions_to_v5_labels_into(0, at_v4, ac_v4, af_v4, at_v5, a1_v5)
        for i in range(N):
            t5 = int(at_v5[i])
            a1 = int(a1_v5[i])
            assert 0 <= t5 < V5_NUM_TYPES and tm0[i, t5], f"Illegal V5 type {t5} emitted!"
            if 3 <= t5 <= 5:
                k = t5 - 3
                assert 0 <= a1 < 128
                assert ((int(cand0[i, k, a1 >> 6]) >> (a1 & 63)) & 1) == 1, f"Illegal cand_idx {a1} for kind {k}!"
            elif 6 <= t5 < 20:
                assert 0 <= a1 < 24
                assert ((int(pm0[i, t5 - 6]) >> a1) & 1) == 1, f"Illegal ptr slot {a1} for type {t5}!"
            if t5 > 0:
                total_non_wait += 1

        env.step_v5_into_bf16(
            at_v5, a1_v5, a2_v5, None, None, None,
            obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
            place_mode="oracle_ptr", cand_bits_p0=cand0,
        )
        assert not tm0[:, 1:3].any()

    assert total_non_wait > 50, f"Expected substantial mapped non-wait actions, got {total_non_wait}"

    # Verify Rust build_awake_packed_gru_plan_into matches build_packed_gru_plan_into when all awake!
    T_t, L_t = 16, 8
    done_t = rng.random((T_t, L_t)) < 0.12
    prev_done_t = np.zeros_like(done_t)
    prev_done_t[1:] = done_t[:-1]
    aw_all = np.ones_like(done_t)
    mb = np.array([5, 1, 7, 2], dtype=np.int64)
    f1 = np.empty(T_t * 4, dtype=np.int64); bs1 = np.empty(T_t, dtype=np.int64); is1 = np.empty(4, dtype=np.int64); id1 = np.empty(4, dtype=np.int64)
    f2 = np.empty(T_t * 4, dtype=np.int64); bs2 = np.empty(T_t, dtype=np.int64); is2 = np.empty(4, dtype=np.int64); id2 = np.empty(4, dtype=np.int64)
    ns1, ni1, ml1 = btdb_env.build_packed_gru_plan_into(prev_done_t, mb, f1, bs1, is1, id1)
    ns2, ni2, ml2, nt2 = btdb_env.build_awake_packed_gru_plan_into(done_t, aw_all, mb, f2, bs2, is2, id2)
    assert (ns1, ni1, ml1, T_t * 4) == (ns2, ni2, ml2, nt2)
    assert np.array_equal(bs1[:ml1], bs2[:ml2])
    print(f"[PASS] test_gate3a_wait1_only_oracle_v2_and_v4_to_v5_labels (mapped {total_non_wait} non-wait actions 100% legal)")


if __name__ == "__main__":
    test_forward_backward_both_arches_and_z_code()
    test_semimdp_awake_dt_gae_and_gru_freeze()
    test_sim2real_mask_and_p0_p1_swap_symmetry()
    test_end_to_end_train_ckpt_and_mixed_arch_h2h()
    test_gate3a_wait1_only_oracle_v2_and_v4_to_v5_labels()
    print("\nALL V5 UNIT & SMOKE TESTS PASSED!")
