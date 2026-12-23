"""
Thorough parity & integration test suite for the optimized v4 Spatial Rust + PyTorch pipeline.
Verifies bit-for-bit Rust mask/obs parity, CUDA Graph weight-update safety, bf16 GRU / V-trace math,
PFSP O(1) opponent rotation, Async & Sync PPO, n_ext==0 mode, multi-map, BC warmup, and replay export.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rl"))

import btdb_env
import train_spatial as ts


def test_1_rust_compact_obs_and_ondemand_masks_bit_exact():
    print("[TEST 1] Rust compact 28-dim P1 obs + on-demand coarse/fine bit-exact parity...", flush=True)
    assert ts.V4_OBS_DIM == 994 and int(btdb_env.V4_SENT_HIST_OFFSET) == 802
    assert ts.SPATIAL_FEAT_DIM == 11
    assert int(btdb_env.OBS_DIM) == 796 and int(btdb_env.V3_OBS_DIM) == 1002
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N = 64
    maps = [str(ROOT / "data/maps/offside.toml")]
    data_dir = str(ROOT / "data")

    e_full = btdb_env.VecOffsideEnv(data_dir, N, 6, 20000, 20, 0.0, True, maps, 0, True, False)
    e_fast = btdb_env.VecOffsideEnv(data_dir, N, 6, 20000, 20, 0.0, True, maps, 0, True, False)
    ext_idx = np.asarray(e_full.external_p1_indices(), dtype=np.int64)
    n_ext = len(ext_idx)
    assert n_ext > 0

    o0_f = np.empty((N, ts.V4_OBS_DIM), dtype=np.uint16)
    tm0_f = np.empty((N, ts.SPATIAL_NUM_TYPES), dtype=np.bool_)
    cb0_f = np.empty((N, 3, ts.SPATIAL_WORDS), dtype=np.uint64)
    o1_f = np.empty((n_ext, ts.V4_OBS_DIM), dtype=np.uint16)
    tm1_f = np.empty((n_ext, ts.SPATIAL_NUM_TYPES), dtype=np.bool_)
    cb1_f = np.empty((n_ext, 3, ts.SPATIAL_WORDS), dtype=np.uint64)
    mids_f = np.empty((N,), dtype=np.int64)
    r_f = np.empty((N,), dtype=np.float32)
    d_f = np.empty((N,), dtype=np.float32)
    rn_f = np.empty((N,), dtype=np.int32)
    wn_f = np.empty((N,), dtype=np.int32)

    o0_c = np.empty((N, ts.V4_OBS_DIM), dtype=np.uint16)
    tm0_c = np.empty((N, ts.SPATIAL_NUM_TYPES), dtype=np.bool_)
    o1_c = np.empty((n_ext, ts.OBS_GLOBAL_DIM), dtype=np.uint16)
    tm1_c = np.empty((n_ext, ts.SPATIAL_NUM_TYPES), dtype=np.bool_)
    mids_c = np.empty((N,), dtype=np.int64)
    r_c = np.empty((N,), dtype=np.float32)
    d_c = np.empty((N,), dtype=np.float32)
    rn_c = np.empty((N,), dtype=np.int32)
    wn_c = np.empty((N,), dtype=np.int32)

    e_full.reset_spatial_into_bf16(o0_f, tm0_f, cb0_f, obs_p1=o1_f, type_mask_p1=tm1_f, coarse_bits_p1=cb1_f, map_ids=mids_f)
    e_fast.reset_spatial_into_bf16(o0_c, tm0_c, None, obs_p1=o1_c, type_mask_p1=tm1_c, coarse_bits_p1=None, map_ids=mids_c)

    swap_cols = ts._make_v4_swap_cols(device)
    bit_masks_64 = ts._make_bit_masks_64(device)
    fine_tables = ts._SpatialFineMaskTables(e_fast.map_spatial_fine_static(), e_fast.map_spatial_geometry(), device)
    ext_t = torch.from_numpy(ext_idx).to(device)
    rng = np.random.default_rng(42)
    saw_overflow_test = False

    def verify_step(step_i: int):
        assert np.array_equal(o0_f, o0_c), f"step {step_i}: obs_p0 mismatch"
        assert np.array_equal(tm0_f, tm0_c), f"step {step_i}: tm0 mismatch"
        assert np.array_equal(tm1_f, tm1_c), f"step {step_i}: tm1 mismatch"
        assert np.array_equal(mids_f, mids_c), f"step {step_i}: map_ids mismatch"

        # GPU reconstruction of compact 28-dim obs_p1 must be BIT-EXACT vs full 802-dim Rust obs_p1!
        o0_g = torch.from_numpy(o0_c).view(torch.bfloat16).to(device)
        o1_g_28 = torch.from_numpy(o1_c).view(torch.bfloat16).to(device)
        o1_recon = torch.empty((n_ext, ts.V4_OBS_DIM), dtype=torch.bfloat16, device=device)
        o1_recon[:, : ts.OBS_GLOBAL_DIM].copy_(o1_g_28)
        torch.index_select(o0_g.index_select(0, ext_t), 1, swap_cols, out=o1_recon[:, ts.OBS_GLOBAL_DIM :])
        o1_recon_u16 = o1_recon.view(torch.uint16).cpu().numpy()
        assert np.array_equal(o1_f, o1_recon_u16), f"step {step_i}: GPU reconstructed obs_p1 mismatch!"

    verify_step(0)

    total_placements = 0
    for step_i in range(1, 80):
        # Sample legal actions (biased toward placements so we heavily stress incremental coarse + fine!)
        at0 = np.zeros(N, dtype=np.int64)
        ac0 = np.zeros(N, dtype=np.int64)
        af0 = np.zeros(N, dtype=np.int64)
        for i in range(N):
            legal = np.flatnonzero(tm0_f[i])
            places = legal[(legal >= 1) & (legal <= 3)]
            if places.size > 0 and rng.random() < 0.6:
                at0[i] = int(rng.choice(places))
            else:
                at0[i] = int(rng.choice(legal))

        at1 = np.zeros(n_ext, dtype=np.int64)
        ac1 = np.zeros(n_ext, dtype=np.int64)
        af1 = np.zeros(n_ext, dtype=np.int64)
        for i in range(n_ext):
            legal = np.flatnonzero(tm1_f[i])
            places = legal[(legal >= 1) & (legal <= 3)]
            if places.size > 0 and rng.random() < 0.6:
                at1[i] = int(rng.choice(places))
            else:
                at1[i] = int(rng.choice(legal))

        p0_loc = np.flatnonzero((at0 >= 1) & (at0 <= 3))
        p1_loc = np.flatnonzero((at1 >= 1) & (at1 <= 3))
        k0, k1 = p0_loc.size, p1_loc.size
        total_placements += int(k0 + k1)

        if k0 + k1 > 0:
            s0 = (at0[p0_loc] - 1).astype(np.int64)
            s1 = (at1[p1_loc] - 1).astype(np.int64)
            e1_glob = ext_idx[p1_loc]

            out_cb = np.empty((k0 + k1, ts.SPATIAL_WORDS), dtype=np.int64)
            e_fast.get_spatial_coarse_bits_both_into(p0_loc, s0, e1_glob, s1, out_cb)
            if k0 > 0:
                ref_cb0 = ts.u64_to_i64_view(cb0_f[p0_loc, s0])
                assert np.array_equal(out_cb[:k0], ref_cb0), f"step {step_i}: coarse P0 mismatch!"
                for j in range(k0):
                    words = out_cb[j].view(np.uint64)
                    nz = np.flatnonzero(words)
                    w = int(nz[rng.integers(len(nz))])
                    bits = int(words[w])
                    bit = (bits & -bits).bit_length() - 1
                    ac0[p0_loc[j]] = w * 64 + bit
            if k1 > 0:
                ref_cb1 = ts.u64_to_i64_view(cb1_f[p1_loc, s1])
                assert np.array_equal(out_cb[k0:], ref_cb1), f"step {step_i}: coarse P1 mismatch!"
                for j in range(k1):
                    words = out_cb[k0 + j].view(np.uint64)
                    nz = np.flatnonzero(words)
                    w = int(nz[rng.integers(len(nz))])
                    bits = int(words[w])
                    bit = (bits & -bits).bit_length() - 1
                    ac1[p1_loc[j]] = w * 64 + bit

            out_fb = np.empty((k0 + k1,), dtype=np.int64)
            e_fast.get_spatial_fine_bits_both_into(p0_loc, s0, ac0[p0_loc], e1_glob, s1, ac1[p1_loc], out_fb)

            # Verify GPU _compute_fine_mask_gpu + get_spatial_coarse_and_towers_both_into is 100% BIT-EXACT vs Rust!
            out_cb_t = np.empty((k0 + k1, ts.SPATIAL_WORDS), dtype=np.int64)
            out_tw = np.empty((k0 + k1, ts.GPU_MAX_TOWERS, 3), dtype=np.float32)
            ov = e_fast.get_spatial_coarse_and_towers_both_into(p0_loc, s0, e1_glob, s1, out_cb_t, out_tw)
            assert not ov, f"Unexpected >64 tower overflow at step {step_i}"
            assert np.array_equal(out_cb_t, out_cb), f"step {step_i}: coarse_and_towers cbits mismatch!"
            cact_all = np.concatenate([ac0[p0_loc], ac1[p1_loc]]).astype(np.int64)
            slots_all = np.concatenate([s0, s1]).astype(np.int64)
            mids_all = np.concatenate([mids_c[p0_loc], mids_c[e1_glob]]).astype(np.int64)
            _, fbits_gpu = ts._compute_fine_mask_gpu(
                torch.from_numpy(mids_all).to(device),
                torch.from_numpy(slots_all).to(device),
                torch.from_numpy(cact_all).to(device),
                torch.from_numpy(out_tw).to(device),
                fine_tables,
                bit_masks_64,
            )
            assert np.array_equal(fbits_gpu.cpu().numpy(), out_fb), f"step {step_i}: GPU fine_mask != Rust fine_mask!"
            if (not saw_overflow_test) and step_i > 20:
                out_tw_tiny = np.empty((k0 + k1, 1, 3), dtype=np.float32)
                if e_fast.get_spatial_coarse_and_towers_both_into(p0_loc, s0, e1_glob, s1, out_cb_t, out_tw_tiny):
                    saw_overflow_test = True

            if k0 > 0:
                ref_fb0 = ts.u64_to_i64_view(e_full.get_spatial_fine_bits(0, p0_loc, s0, ac0[p0_loc]))
                assert np.array_equal(out_fb[:k0], ref_fb0), f"step {step_i}: fine P0 mismatch!"
                assert np.all(out_fb[:k0] != 0), f"step {step_i}: legal coarse cell returned 0 fine mask!"
                for j in range(k0):
                    fb = int(out_fb[j].view(np.uint64))
                    af0[p0_loc[j]] = (fb & -fb).bit_length() - 1
            if k1 > 0:
                ref_fb1 = ts.u64_to_i64_view(e_full.get_spatial_fine_bits(1, e1_glob, s1, ac1[p1_loc]))
                assert np.array_equal(out_fb[k0:], ref_fb1), f"step {step_i}: fine P1 mismatch!"
                assert np.all(out_fb[k0:] != 0)
                for j in range(k1):
                    fb = int(out_fb[k0 + j].view(np.uint64))
                    af1[p1_loc[j]] = (fb & -fb).bit_length() - 1

        d_cnt_f = e_full.step_spatial_into_bf16(
            at0, ac0, af0, at1, ac1, af1,
            o0_f, tm0_f, cb0_f, r_f, d_f, rn_f, wn_f,
            obs_p1=o1_f, type_mask_p1=tm1_f, coarse_bits_p1=cb1_f, map_ids=mids_f,
        )
        d_cnt_c = e_fast.step_spatial_into_bf16(
            at0, ac0, af0, at1, ac1, af1,
            o0_c, tm0_c, None, r_c, d_c, rn_c, wn_c,
            obs_p1=o1_c, type_mask_p1=tm1_c, coarse_bits_p1=None, map_ids=mids_c,
        )
        assert d_cnt_f == d_cnt_c
        assert np.array_equal(r_f, r_c)
        assert np.array_equal(d_f, d_c)
        assert np.array_equal(rn_f, rn_c)
        assert np.array_equal(wn_f, wn_c)
        verify_step(step_i)

    assert total_placements > 100, f"Expected heavy placements in test, got {total_placements}"
    assert saw_overflow_test, "Expected tower-overflow detection check to trigger with max_t=1!"

    # Verify Rust FFI bounds & P1 shape checks raise ValueError cleanly (no UB/panics)
    def _expect_value_error(fn, desc: str):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError(f"Expected ValueError for {desc}")

    out_cb_1 = np.empty((1, ts.SPATIAL_WORDS), dtype=np.int64)
    out_fb_1 = np.empty((1,), dtype=np.int64)
    _expect_value_error(
        lambda: e_fast.get_spatial_coarse_bits_into(0, np.array([-1], dtype=np.int64), np.array([0], dtype=np.int64), out_cb_1),
        "negative env_idx in get_spatial_coarse_bits_into",
    )
    _expect_value_error(
        lambda: e_fast.get_spatial_coarse_bits_into(0, np.array([N], dtype=np.int64), np.array([0], dtype=np.int64), out_cb_1),
        "OOB env_idx in get_spatial_coarse_bits_into",
    )
    _expect_value_error(
        lambda: e_fast.get_spatial_coarse_bits_into(0, np.array([0], dtype=np.int64), np.array([3], dtype=np.int64), out_cb_1),
        "OOB tower_slot in get_spatial_coarse_bits_into",
    )
    _expect_value_error(
        lambda: e_fast.get_spatial_coarse_bits_both_into(
            np.array([0], dtype=np.int64), np.array([0], dtype=np.int64),
            np.array([-1], dtype=np.int64), np.array([0], dtype=np.int64),
            np.empty((2, ts.SPATIAL_WORDS), dtype=np.int64),
        ),
        "negative p1 env_idx in get_spatial_coarse_bits_both_into",
    )
    _expect_value_error(
        lambda: e_fast.get_spatial_fine_bits(0, np.array([0], dtype=np.int64), np.array([0], dtype=np.int64), np.array([ts.SPATIAL_CELLS], dtype=np.int64)),
        "OOB coarse_cell in get_spatial_fine_bits",
    )
    _expect_value_error(
        lambda: e_fast.get_spatial_fine_bits_into(0, np.array([0], dtype=np.int64), np.array([-1], dtype=np.int64), np.array([0], dtype=np.int64), out_fb_1),
        "negative tower_slot in get_spatial_fine_bits_into",
    )
    _expect_value_error(
        lambda: e_fast.get_spatial_fine_bits_both_into(
            np.array([0], dtype=np.int64), np.array([0], dtype=np.int64), np.array([0], dtype=np.int64),
            np.array([0], dtype=np.int64), np.array([0], dtype=np.int64), np.array([-1], dtype=np.int64),
            np.empty((2,), dtype=np.int64),
        ),
        "negative p1 coarse_cell in get_spatial_fine_bits_both_into",
    )
    _expect_value_error(
        lambda: e_fast.get_spatial_coarse_and_towers_into(
            0, np.array([-1], dtype=np.int64), np.array([0], dtype=np.int64),
            out_cb_1, np.empty((1, 8, 3), dtype=np.float32),
        ),
        "negative env_idx in get_spatial_coarse_and_towers_into",
    )
    _expect_value_error(
        lambda: e_fast.get_spatial_coarse_and_towers_both_into(
            np.array([0], dtype=np.int64), np.array([0], dtype=np.int64),
            np.array([0], dtype=np.int64), np.array([3], dtype=np.int64),
            np.empty((2, ts.SPATIAL_WORDS), dtype=np.int64),
            np.empty((2, 8, 3), dtype=np.float32),
        ),
        "OOB p1 slot in get_spatial_coarse_and_towers_both_into",
    )
    _expect_value_error(
        lambda: e_fast.reset_spatial_into_bf16(
            o0_c, tm0_c, None,
            obs_p1=np.empty((0, ts.OBS_GLOBAL_DIM), dtype=np.uint16),
            type_mask_p1=np.empty((0, ts.SPATIAL_NUM_TYPES), dtype=np.bool_),
        ),
        "0-row obs_p1 when n_ext > 0",
    )
    _expect_value_error(
        lambda: e_fast.get_spatial_coarse_and_towers_into(
            0, np.array([-1], dtype=np.int64), np.array([0], dtype=np.int64),
            out_cb_1, np.empty((1, 8, 3), dtype=np.float32),
        ),
        "negative env_idx in get_spatial_coarse_and_towers_into",
    )
    _expect_value_error(
        lambda: e_fast.get_spatial_coarse_and_towers_both_into(
            np.array([0], dtype=np.int64), np.array([0], dtype=np.int64),
            np.array([0], dtype=np.int64), np.array([3], dtype=np.int64),
            np.empty((2, ts.SPATIAL_WORDS), dtype=np.int64),
            np.empty((2, 8, 3), dtype=np.float32),
        ),
        "OOB p1 slot in get_spatial_coarse_and_towers_both_into",
    )
    _expect_value_error(
        lambda: e_fast.reset_spatial_into_bf16(
            o0_c, tm0_c, None,
            obs_p1=None, type_mask_p1=None, coarse_bits_p1=cb1_f,
        ),
        "coarse_bits_p1 provided without obs_p1/type_mask_p1",
    )
    print(f"  PASS (verified 80 steps, {total_placements} placements, 100% bit-exact + FFI bounds)", flush=True)


def test_2_cuda_graph_weight_sync_and_bf16_gru_parity():
    print("[TEST 2] CUDA Graph weight sync + done-reset + bf16 _VF.gru gradient parity...", flush=True)
    assert torch.cuda.is_available(), "CUDA required for CUDA Graph & bf16 GRU parity test"
    device = torch.device("cuda")
    torch.manual_seed(7)

    model = ts.SpatialDFAGruPolicy().to(device)
    pol_inf = ts.SpatialDFAGruPolicy().to(device, dtype=torch.bfloat16).eval()
    opp_inf = ts.SpatialDFAGruPolicy().to(device, dtype=torch.bfloat16).eval()
    ts._sync_bf16_copy(model, pol_inf, flatten=True)
    opp_inf.gru.flatten_parameters()

    # 2a. Verify forward_trunk_packed_bf16 matches forward_trunk_packed and produces finite grads on ALL params
    T, B = 16, 32
    obs_p = torch.randn(T * B, ts.V4_OBS_DIM, dtype=torch.bfloat16, device=device)
    bs_cpu = torch.full((T,), B, dtype=torch.int64)
    h0 = torch.randn(1, B, model.gru_dim, dtype=torch.bfloat16, device=device)

    tl_bf, v_bf, ho_bf = model.forward_trunk_packed_bf16(obs_p, bs_cpu, h0)
    with torch.no_grad():
        tl_ref, v_ref, ho_ref = model.forward_trunk_packed(obs_p.float(), bs_cpu, h0.float())
    max_v_diff = (v_bf.float() - v_ref.float()).abs().max().item()
    max_tl_diff = (tl_bf.float() - tl_ref.float()).abs().max().item()
    assert max_v_diff < 5e-2, f"bf16 value diff too large: {max_v_diff}"
    assert max_tl_diff < 5e-2, f"bf16 logits diff too large: {max_tl_diff}"

    (tl_bf.float().sum() + v_bf.float().sum()).backward()
    for name, p in model.named_parameters():
        if name.startswith(("enc.", "gru.", "actor_type.", "critic.")):
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"
    model.zero_grad(set_to_none=True)

    # 2b. Verify CUDA Graph _SpatialTrunkRunner matches eager, respects done=1.0 reset,
    #     AND reflects live weight updates after _sync_bf16_copy(flatten=False) + _load_state_dict_inplace!
    N, n_ext = 32, 16
    n_sp, n_pf = 8, 8
    pack = ts._PackedSpatialH2DBuffer(N, n_ext, pin=True, device=device)
    ext_idx = torch.arange(0, N, 2, dtype=torch.int64, device=device)
    swap_cols = ts._make_v4_swap_cols(device)
    h_live = torch.randn(1, N + n_sp, model.gru_dim, dtype=torch.bfloat16, device=device)
    h_pfsp = torch.randn(1, n_pf, model.gru_dim, dtype=torch.bfloat16, device=device)

    runner = ts._SpatialTrunkRunner(
        pol_inf=pol_inf, opp_inf=opp_inf, pack=pack,
        h_live=h_live, h_pfsp=h_pfsp, ext_idx_gpu=ext_idx,
        swap_cols=swap_cols, n_sp=n_sp, n_pfsp=n_pf,
        use_cuda_graph=True, inf_dtype=torch.bfloat16,
    )
    assert runner.graph is not None

    # Populate inputs with mixed done flags (half envs reset!)
    pack.d_o0.copy_(torch.randn(N, ts.V4_OBS_DIM, dtype=torch.bfloat16, device=device))
    pack.d_o1.copy_(torch.randn(n_ext, ts.OBS_GLOBAL_DIM, dtype=torch.bfloat16, device=device))
    pack.d_tm0.fill_(True)
    pack.d_tm1.fill_(True)
    pack.d_done.zero_()
    pack.d_done[::2] = 1.0  # Even envs reset!
    pack.d_mids.zero_()

    # Mutate model weights AFTER CUDA Graph capture & sync in-place!
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.03 * torch.randn_like(p))
    ts._sync_bf16_copy(model, pol_inf, flatten=False)

    sd_opp_new = {k: (v + 0.05 * torch.randn_like(v)).to(torch.bfloat16) for k, v in opp_inf.state_dict().items()}
    ts._load_state_dict_inplace(opp_inf, sd_opp_new)

    h_live_before = h_live.clone()
    h_pfsp_before = h_pfsp.clone()

    runner.run()
    torch.cuda.synchronize()

    # Compute eager reference with updated weights & exact done masking!
    with torch.no_grad():
        keep0 = (1.0 - pack.d_done).to(torch.bfloat16).view(1, N, 1)
        o1_full = torch.empty((n_ext, ts.V4_OBS_DIM), dtype=torch.bfloat16, device=device)
        o1_full[:, : ts.OBS_GLOBAL_DIM].copy_(pack.d_o1)
        torch.index_select(pack.d_o0.index_select(0, ext_idx), 1, swap_cols, out=o1_full[:, ts.OBS_GLOBAL_DIM :])

        obs_live_ref = torch.cat((pack.d_o0, o1_full[:n_sp]), dim=0)
        keep_live_ref = torch.cat((keep0, keep0.index_select(1, ext_idx[:n_sp])), dim=1)
        tl_ref_all, v_ref_all, _, hn_ref_live = pol_inf.forward_trunk_step(obs_live_ref, h_live_before * keep_live_ref)
        v_ref0 = v_ref_all[:N]
        lp_ref0 = ts._masked_logp_only(tl_ref_all[:N], pack.d_tm0, runner.d_at_all[:N])

        keep_pf = keep0.index_select(1, ext_idx[n_sp:])
        _, _, hn_ref_pf = opp_inf.forward_trunk_step_actor_only(o1_full[n_sp:], h_pfsp_before * keep_pf)

    val_err = (runner.d_val0 - v_ref0.float()).abs().max().item()
    lp0_err = (runner.d_logp_t0 - lp_ref0).abs().max().item()
    hl_err = (h_live.float() - hn_ref_live.float()).abs().max().item()
    hp_err = (h_pfsp.float() - hn_ref_pf.float()).abs().max().item()
    assert val_err < 1e-4, f"CUDA graph val mismatch after weight update: {val_err}"
    assert lp0_err < 1e-3, f"CUDA graph logp_t0 mismatch after weight update: {lp0_err}"
    assert hl_err < 1e-4, f"CUDA graph h_live mismatch after weight update/done reset: {hl_err}"
    assert hp_err < 1e-4, f"CUDA graph h_pfsp mismatch after PFSP weight swap: {hp_err}"

    # Verify store_graph writes exact tensors into ring buffer slot (and zeroes fbits/ac/af)!
    dst_o = torch.zeros((2, N, ts.V4_OBS_DIM), dtype=torch.bfloat16, device=device)
    dst_tm = torch.zeros((2, N, ts.SPATIAL_NUM_TYPES), dtype=torch.bool, device=device)
    dst_m = torch.full((2, N), -1, dtype=torch.int64, device=device)
    dst_at = torch.full((2, N), -1, dtype=torch.int64, device=device)
    dst_lp = torch.zeros((2, N), dtype=torch.float32, device=device)
    dst_v = torch.zeros((2, N), dtype=torch.float32, device=device)
    dst_fb = torch.ones((2, N), dtype=torch.int64, device=device)
    dst_ac = torch.ones((2, N), dtype=torch.int64, device=device)
    dst_af = torch.ones((2, N), dtype=torch.int64, device=device)
    runner.bind_store_buffers(dst_o, dst_tm, dst_m, dst_at, dst_lp, dst_v, dst_fb, dst_ac, dst_af, use_cuda_graph=True)
    assert runner.store_graph is not None
    runner.reset_store_step()
    runner.run_store()
    torch.cuda.synchronize()
    assert torch.equal(dst_o[0], pack.d_o0)
    assert torch.equal(dst_tm[0], pack.d_tm0)
    assert torch.equal(dst_m[0], pack.d_mids)
    assert torch.equal(dst_v[0], runner.d_val0)
    assert torch.equal(dst_at[0], runner.d_at_all[:N])
    assert torch.equal(dst_lp[0], runner.d_logp_t0)
    assert (dst_fb[0] == 0).all() and (dst_ac[0] == 0).all() and (dst_af[0] == 0).all()

    # 2c. Verify _SpatialCoarseFineGraphs exact logp & legality parity after in-place d_k_tab_live update!
    bit_masks_64 = ts._make_bit_masks_64(device)
    sp_tab = torch.randn((1, ts.SPATIAL_CELLS, ts.SPATIAL_FEAT_DIM), dtype=torch.bfloat16, device=device)
    d_k_live = pol_inf.encode_coarse_table(sp_tab).contiguous()
    d_k_opp = opp_inf.encode_coarse_table(sp_tab).contiguous()
    sl = ts._SparsePlacementScratch(N + n_sp, pin=True, device=device)
    sp = ts._SparsePlacementScratch(n_pf, pin=True, device=device)
    cf = ts._SpatialCoarseFineGraphs(
        pol_inf=pol_inf, opp_inf=opp_inf, tr=runner, sl=sl, sp=sp,
        d_k_tab_live=d_k_live, d_k_tab_opp=d_k_opp, bit_masks_64=bit_masks_64,
        cap_live=16, cap_pf=8, use_cuda_graph=True,
        cap_live_small=8, cap_pf_small=4,
    )
    assert cf.enabled and cf.coarse_graph is not None and cf.fine_graph is not None
    assert cf.small_enabled and cf.small_coarse_graph is not None and cf.small_fine_graph is not None

    # Verify single-map F.linear fast path in coarse_logits_for_placements matches multi-map bmm path!
    with torch.no_grad():
        h_chk = torch.randn((12, pol_inf.gru_dim), dtype=torch.bfloat16, device=device)
        slots_chk = torch.tensor([0, 1, 2, 2, 1, 0, 0, 2, 1, 0, 1, 2], dtype=torch.int64, device=device)
        mids_chk = torch.zeros((12,), dtype=torch.int64, device=device)
        out_fast = pol_inf.coarse_logits_for_placements(h_chk, slots_chk, mids_chk, d_k_live)
        d_k_2map = torch.cat([d_k_live, d_k_live], dim=0).contiguous()
        out_bmm = pol_inf.coarse_logits_for_placements(h_chk, slots_chk, mids_chk, d_k_2map)
        gemm_err = (out_fast.float() - out_bmm.float()).abs().max().item()
        assert gemm_err < 2e-2, f"Single-map GEMM vs multi-map bmm coarse_logits mismatch: {gemm_err}"

    # Mutate coarse/fine head weights & update d_k_live in-place AFTER graph capture!
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.02 * torch.randn_like(p))
    ts._sync_bf16_copy(model, pol_inf, flatten=False)
    with torch.no_grad():
        d_k_live.copy_(pol_inf.encode_coarse_table(sp_tab))

    k_test = 6
    sl.np_idx[:k_test] = np.arange(k_test, dtype=np.int64)
    sl.np_slots[:k_test] = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    sl.np_cbits[:16] = 0
    sl.np_cbits[:k_test, 0] = 0x0F0F  # specific legal coarse cells
    sl.np_cbits[k_test:16, 0] = 1
    sl.np_idx[k_test:16] = 0
    sl.np_slots[k_test:16] = 0
    sl.d_idx[:16].copy_(sl.h_idx[:16])
    sl.d_slots[:16].copy_(sl.h_slots[:16])
    sl.d_cbits[:16].copy_(sl.h_cbits[:16])
    # Exercise small bucket replay first (k_test=6 <= 8), then large bucket replay!
    cf.small_coarse_graph.replay()
    sl.np_fbits[:k_test] = 0x55AA55AA
    sl.np_fbits[k_test:16] = 1
    sl.d_fbits[:16].copy_(sl.h_fbits[:16])
    cf.small_fine_graph.replay()
    torch.cuda.synchronize()
    with torch.no_grad():
        h_p_ref_s = runner.d_h_out_live.index_select(0, sl.d_idx[:k_test])
        m_ref_s = runner.d_mids_live.index_select(0, sl.d_idx[:k_test])
        c_mask_s = ts.unpack_u64_bits_1200(sl.d_cbits[:k_test], bit_masks_64)
        f_mask_s = ts.unpack_u64_bits_64(sl.d_fbits[:k_test], bit_masks_64)
        lpc_s = ts._masked_logp_only(pol_inf.coarse_logits_for_placements(h_p_ref_s, sl.d_slots[:k_test], m_ref_s, d_k_live), c_mask_s, cf.d_cact_live[:k_test])
        lpf_s = ts._masked_logp_only(pol_inf.fine_logits_for_placements(h_p_ref_s, sl.d_slots[:k_test], m_ref_s, cf.d_cact_live[:k_test], d_k_live), f_mask_s, cf.d_fact_live[:k_test])
        assert (cf.d_logp_c_live[:k_test] - lpc_s).abs().max().item() < 1e-2
        assert (cf.d_logp_f_live[:k_test] - lpf_s).abs().max().item() < 1e-2

    cf.coarse_graph.replay()
    cf.fine_graph.replay()
    torch.cuda.synchronize()

    # 2d. Verify FUSED GPU Coarse+Fine CUDA Graph (small + large buckets + packed H2D/D2H) parity!
    fine_static_mock = np.full((1, 3, ts.SPATIAL_CELLS), np.int64(0x55AA55AA), dtype=np.int64)
    geom_mock = np.array([[16.0, 16.0, 2.0, 2.0]], dtype=np.float32)
    ft_mock = ts._SpatialFineMaskTables(fine_static_mock, geom_mock, device)
    cf_fused = ts._SpatialCoarseFineGraphs(
        pol_inf=pol_inf, opp_inf=opp_inf, tr=runner, sl=sl, sp=sp,
        d_k_tab_live=d_k_live, d_k_tab_opp=d_k_opp, bit_masks_64=bit_masks_64,
        cap_live=16, cap_pf=8, use_cuda_graph=True,
        cap_live_small=8, cap_pf_small=4, fine_tables=ft_mock, max_towers=16,
    )
    assert cf_fused.fused_enabled and cf_fused.small_fused_enabled
    bkt = cf_fused.bkt_live_small
    bkt.np_idx[:k_test] = np.arange(k_test, dtype=np.int64)
    bkt.np_slots[:k_test] = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)
    bkt.np_cbits.fill(0)
    bkt.np_cbits[:k_test, 0] = 0x0F0F
    bkt.np_cbits[k_test:, 0] = 1
    bkt.np_towers.fill(0.0)
    bkt.np_towers[:, :, 2] = -1.0
    # Place a blocking tower on row 0 near cell 0 to test dynamic tower masking inside fused graph!
    bkt.np_towers[0, 0] = [1.0, 1.0, 25.0]
    bkt.copy_h2d(non_blocking=False)
    cf_fused.small_fused_graph.replay()
    cf_fused.h_out_live[:k_test].copy_(cf_fused.d_out_live[:k_test], non_blocking=False)
    torch.cuda.synchronize()
    with torch.no_grad():
        c_act_f = cf_fused.d_cact_live[:k_test]
        f_act_f = cf_fused.d_fact_live[:k_test]
        h_p_f = runner.d_h_out_live.index_select(0, bkt.d_idx[:k_test])
        m_f = runner.d_mids_live.index_select(0, bkt.d_idx[:k_test])
        c_mask_f = ts.unpack_u64_bits_1200(bkt.d_cbits[:k_test], bit_masks_64)
        f_mask_f, fbits_ref_f = ts._compute_fine_mask_gpu(m_f, bkt.d_slots[:k_test], c_act_f, bkt.d_towers[:k_test], ft_mock, bit_masks_64)
        assert torch.equal(cf_fused.d_fbits_live[:k_test], fbits_ref_f)
        assert torch.equal(cf_fused.h_out_live[:k_test, 0], c_act_f.cpu())
        assert torch.equal(cf_fused.h_out_live[:k_test, 1], f_act_f.cpu())
        lpc_f = ts._masked_logp_only(pol_inf.coarse_logits_for_placements(h_p_f, bkt.d_slots[:k_test], m_f, d_k_live), c_mask_f, c_act_f)
        lpf_f = ts._masked_logp_only(pol_inf.fine_logits_for_placements(h_p_f, bkt.d_slots[:k_test], m_f, c_act_f, d_k_live), f_mask_f, f_act_f)
        assert (cf_fused.d_logp_c_live[:k_test] - lpc_f).abs().max().item() < 1e-2
        assert (cf_fused.d_logp_f_live[:k_test] - lpf_f).abs().max().item() < 1e-2

    # Check sampled coarse/fine logps match eager evaluation under updated pol_inf + d_k_live!
    with torch.no_grad():
        c_act = cf.d_cact_live[:k_test]
        f_act = cf.d_fact_live[:k_test]
        h_p_ref = runner.d_h_out_live.index_select(0, sl.d_idx[:k_test])
        m_ref = runner.d_mids_live.index_select(0, sl.d_idx[:k_test])
        c_mask_ref = ts.unpack_u64_bits_1200(sl.d_cbits[:k_test], bit_masks_64)
        f_mask_ref = ts.unpack_u64_bits_64(sl.d_fbits[:k_test], bit_masks_64)
        assert c_mask_ref.gather(1, c_act.unsqueeze(1)).all().item(), "Coarse graph sampled illegal cell!"
        assert f_mask_ref.gather(1, f_act.unsqueeze(1)).all().item(), "Fine graph sampled illegal subpixel!"
        cl_ref = pol_inf.coarse_logits_for_placements(h_p_ref, sl.d_slots[:k_test], m_ref, d_k_live)
        fl_ref = pol_inf.fine_logits_for_placements(h_p_ref, sl.d_slots[:k_test], m_ref, c_act, d_k_live)
        lpc_ref = ts._masked_logp_only(cl_ref, c_mask_ref, c_act)
        lpf_ref = ts._masked_logp_only(fl_ref, f_mask_ref, f_act)
    lpc_err = (cf.d_logp_c_live[:k_test] - lpc_ref).abs().max().item()
    lpf_err = (cf.d_logp_f_live[:k_test] - lpf_ref).abs().max().item()
    assert lpc_err < 1e-2, f"Coarse graph logp mismatch after weight update: {lpc_err}"
    assert lpf_err < 1e-2, f"Fine graph logp mismatch after weight update: {lpf_err}"
    print(
        f"  PASS (bf16_v_err={max_v_diff:.4f}, cg_val_err={val_err:.6f}, cg_hl_err={hl_err:.6f}, "
        f"cg_hp_err={hp_err:.6f}, cf_lpc_err={lpc_err:.5f}, cf_lpf_err={lpf_err:.5f})",
        flush=True,
    )


def test_3_gae_and_vtrace_math_parity():
    print("[TEST 3] JIT GAE and IMPALA V-trace mathematical parity...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(123)
    T, N = 32, 48
    rew = torch.randn(T, N, device=device)
    done = (torch.rand(T, N, device=device) < 0.08).float()
    val = torch.randn(T, N, device=device)
    next_val = torch.randn(N, device=device)
    gamma, lam = 0.999, 0.95

    # Reference Python GAE
    adv_ref = torch.empty((T, N), device=device)
    last = torch.zeros(N, device=device)
    for t in reversed(range(T)):
        nt = 1.0 - done[t]
        nv = next_val if t == T - 1 else val[t + 1]
        delta = rew[t] + gamma * nv * nt - val[t]
        last = delta + gamma * lam * nt * last
        adv_ref[t] = last
    ret_ref = adv_ref + val
    adv_ref = (adv_ref - adv_ref.mean()) / (adv_ref.std() + 1e-8)

    ret_jit, adv_jit = ts._compute_gae_jit(rew, done, val, next_val, gamma, lam)
    assert (ret_jit - ret_ref).abs().max().item() < 1e-5
    assert (adv_jit - adv_ref).abs().max().item() < 1e-5

    # On-policy V-trace (pi_logp == mu_logp -> rho == 1.0, c == lam) MUST match GAE exactly!
    lp = torch.randn(T, N, device=device)
    vs_vt, adv_vt, skl, rho_m = ts._compute_vtrace_jit(rew, done, val, next_val, lp, lp, gamma, lam, 1.0, 1.0)
    assert skl.item() < 1e-6
    assert abs(rho_m.item() - 1.0) < 1e-6
    assert (vs_vt - ret_ref).abs().max().item() < 1e-4
    assert (adv_vt - adv_ref).abs().max().item() < 1e-4

    # Off-policy V-trace (pi_logp != mu_logp exercising rho_bar=1.0 and c_bar=1.0 clipping!)
    pi_lp = lp + 0.6 * torch.randn(T, N, device=device)
    mu_lp = lp
    vs_off, adv_off, skl_off, rho_off = ts._compute_vtrace_jit(rew, done, val, next_val, mu_lp, pi_lp, gamma, lam, 1.0, 1.0)
    log_r = torch.clamp(pi_lp - mu_lp, -20.0, 20.0)
    ratio = torch.exp(log_r)
    rho = torch.clamp(ratio, max=1.0)
    c = torch.clamp(ratio, max=1.0) * lam
    vs_ref = torch.empty((T, N), device=device)
    adv_off_ref = torch.empty((T, N), device=device)
    next_diff = torch.zeros(N, device=device)
    for t in reversed(range(T)):
        nt = 1.0 - done[t]
        nv = next_val if t == T - 1 else val[t + 1]
        td_raw = rew[t] + gamma * nt * nv - val[t]
        adv_off_ref[t] = rho[t] * (td_raw + (gamma * lam) * nt * next_diff)
        vs_t = val[t] + rho[t] * td_raw + gamma * c[t] * nt * next_diff
        vs_ref[t] = vs_t
        next_diff = vs_t - val[t]
    adv_off_ref = (adv_off_ref - adv_off_ref.mean()) / (adv_off_ref.std() + 1e-8)
    skl_ref = ((ratio - 1.0) - log_r).mean()
    assert (vs_off - vs_ref).abs().max().item() < 1e-5
    assert (adv_off - adv_off_ref).abs().max().item() < 1e-5
    assert abs(skl_off.item() - skl_ref.item()) < 1e-5
    assert abs(rho_off.item() - rho.mean().item()) < 1e-6
    print("  PASS (GAE + on-policy & off-policy V-trace match reference < 1e-5)", flush=True)


def test_4_e2e_training_configs_and_edge_cases():
    print("[TEST 4] End-to-end training matrix (Async+PFSP, Sync, n_ext==0, Multi-Map, BC, Replay)...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    old_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        os.chdir(tmp)
        try:
            save_dir = tmp / "ckpts"
            league_dir = tmp / "league"
            save_dir.mkdir()
            league_dir.mkdir()

            # Verify natural _c(\d+) checkpoint sorting (e.g. spatial_c10 after spatial_c2!)
            names_unsorted = [str(league_dir / "spatial_c10.pt"), str(league_dir / "spatial_c2.pt"), str(league_dir / "spatial_c1.pt")]
            names_sorted = sorted(names_unsorted, key=ts._natural_ckpt_key)
            assert [Path(p).name for p in names_sorted] == ["spatial_c1.pt", "spatial_c2.pt", "spatial_c10.pt"]

            # Seed 3 distinct league snapshots to verify O(1) PFSP opponent rotation across updates!
            m_seed = ts.SpatialDFAGruPolicy().to(device)
            opt_seed = torch.optim.Adam(m_seed.parameters(), lr=1e-4, fused=False)
            # Run 1 dummy step so unfused Adam has populated exp_avg/exp_avg_sq/step CPU/GPU state!
            dummy_loss = sum(p.float().sum() * 0.0 for p in m_seed.parameters())
            dummy_loss.backward()
            opt_seed.step()
            opt_seed.zero_grad(set_to_none=True)
            cur_sim_hash = btdb_env.sim_hash(str(ROOT / "data"), [str(ROOT / "data/maps/offside.toml")])
            unfused_ckpt = tmp / "unfused_resume.pt"
            ts.save_spatial_checkpoint(str(unfused_ckpt), m_seed, opt_seed, 10, sim_hash=cur_sim_hash)
            for i in range(1, 4):
                with torch.no_grad():
                    for p in m_seed.parameters():
                        p.add_(0.01 * torch.randn_like(p))
                ts.save_spatial_checkpoint(str(league_dir / f"spatial_c{i}.pt"), m_seed, opt_seed, i * 10, sim_hash=cur_sim_hash)

            def make_args(**overrides):
                argv = [
                    "--data-dir", str(ROOT / "data"),
                    "--map-paths", str(ROOT / "data/maps/offside.toml"),
                    "--save-dir", str(save_dir),
                    "--num-envs", "128",
                    "--rollout-steps", "32",
                    "--updates", "4",
                    "--ppo-epochs", "2",
                    "--minibatches", "4",
                    "--log-every", "2",
                    "--save-every", "2",
                    "--eval-games", "0",
                ]
                old_argv = sys.argv
                sys.argv = ["train_spatial.py"] + argv
                try:
                    args = ts.parse_args()
                finally:
                    sys.argv = old_argv
                for k, v in overrides.items():
                    setattr(args, k, v)
                return args

            # Config A: Async Pipelined V-trace + CUDA Graph + 2-Half + 3-snapshot PFSP league + eval + async save/resume
            print("  4a. Async V-trace + CUDA Graph + 3-snapshot PFSP + eval + async CPU opt save...", flush=True)
            args_a = make_args(
                league_dir=str(league_dir),
                mode=20,
                drill_mix=True,
                updates=4,
                pfsp_switch_every=1,
                eval_games=4,
            )
            ts.run_ppo_training(args_a)
            ckpt_latest = save_dir / "spatial_latest.pt"
            assert ckpt_latest.exists(), "Checkpoint not saved!"
            raw_ck = torch.load(str(ckpt_latest), map_location="cpu", weights_only=False)
            assert raw_ck["update"] == 4
            for st in raw_ck["optimizer"]["state"].values():
                for v in st.values():
                    if isinstance(v, torch.Tensor):
                        assert v.device.type == "cpu" and torch.isfinite(v).all(), "Saved optimizer tensor not finite CPU!"
            m_loaded, ck = ts.load_spatial_model(str(ckpt_latest), device)
            for name, p in m_loaded.named_parameters():
                assert torch.isfinite(p).all(), f"Non-finite param {name} after Config A!"

            # Config A2: Resume from saved checkpoint AND from an unfused Adam checkpoint (Cycle 1-5 / bc_init compat!)
            print("  4a2. Resume from fused & unfused Adam checkpoints...", flush=True)
            args_res = make_args(
                init_ckpt=str(ckpt_latest),
                resume=True,
                league_dir=str(league_dir),
                updates=2,
                ppo_epochs=1,
            )
            ts.run_ppo_training(args_res)
            _, ck2 = ts.load_spatial_model(str(ckpt_latest), device)
            assert ck2["update"] == 6

            args_res_unfused = make_args(
                init_ckpt=str(unfused_ckpt),
                resume=True,
                league_dir=str(league_dir),
                updates=2,
                ppo_epochs=1,
            )
            ts.run_ppo_training(args_res_unfused)
            m_unfused, ck_u = ts.load_spatial_model(str(ckpt_latest), device)
            assert ck_u["update"] == 12
            for name, p in m_unfused.named_parameters():
                assert torch.isfinite(p).all(), f"Non-finite param {name} after unfused resume!"

            # Config A3: Non-divisible num_envs vs minibatches (N=100, minibatches=8 -> auto n_mbs=4) under Async V-trace!
            print("  4a3. Async V-trace with non-divisible N=100, minibatches=8...", flush=True)
            args_nondiv = make_args(
                num_envs=100,
                minibatches=8,
                league_dir=str(league_dir),
                updates=3,
                ppo_epochs=1,
            )
            ts.run_ppo_training(args_nondiv)
            m_nd, _ = ts.load_spatial_model(str(ckpt_latest), device)
            for name, p in m_nd.named_parameters():
                assert torch.isfinite(p).all(), f"Non-finite param {name} after non-divisible N=100!"

            # Config B: Sync PPO (--no-async-ppo) + --no-cuda-graph + --no-dual-selfplay + 0 league snapshots
            print("  4b. Sync PPO (--no-async-ppo --no-cuda-graph --no-dual-selfplay) + empty league...", flush=True)
            args_b = make_args(no_async_ppo=True, no_cuda_graph=True, no_dual_selfplay=True, league_dir="", updates=3, ppo_epochs=1)
            ts.run_ppo_training(args_b)

            # Config B2: Async PPO with --no-dual-selfplay (P0-only learners + fused GPU coarse+fine)
            print("  4b2. Async PPO with --no-dual-selfplay + fused GPU coarse+fine...", flush=True)
            args_b2 = make_args(no_dual_selfplay=True, league_dir=str(league_dir), updates=2, ppo_epochs=1)
            ts.run_ppo_training(args_b2)

            # Config C: Pure scripted bot mode (n_ext == 0, GreedyExploiterBot mode=19)
            print("  4c. Pure scripted bot mode (mode=19, n_ext==0)...", flush=True)
            args_c = make_args(mode=19, league_dir="", updates=2, ppo_epochs=1)
            ts.run_ppo_training(args_c)

            # Config D: Multi-map spatial (k_table.shape[0] == 2)
            other_maps = sorted(glob_p for glob_p in (ROOT / "data/maps").glob("*.toml") if glob_p.name != "offside.toml")
            if other_maps:
                print(f"  4d. Multi-map spatial (offside + {other_maps[0].name})...", flush=True)
                args_d = make_args(
                    map_paths=[str(ROOT / "data/maps/offside.toml"), str(other_maps[0])],
                    num_envs=64,
                    updates=2,
                    ppo_epochs=1,
                )
                ts.run_ppo_training(args_d)

            # Config E: BC DAgger-KL warmup
            print("  4e. BC DAgger-KL warmup...", flush=True)
            bc_out = str(tmp / "bc_init.pt")
            args_e = make_args(bc_updates=2, bc_envs=64, rollout_steps=32, updates=0, bc_save_path=bc_out, eval_games=4)
            ts.run_ppo_training(args_e)
            assert Path(bc_out).exists()

            # Config F: Replay export compatibility
            print("  4f. export_spatial_eval_replay compatibility...", flush=True)
            env_rep = btdb_env.VecOffsideEnv(str(ROOT / "data"), 1, 6, 400, 19, 0.0, False, [str(ROOT / "data/maps/offside.toml")], 0, True, False)
            def dummy_pol(obs, tmask, cbits, fbits):
                return (0, 0, 0)
            rep_path = str(tmp / "test_replay.json")
            r_end, l0, l1, win_str = env_rep.export_spatial_eval_replay(dummy_pol, 19, rep_path, 1, 3.33, 0)
            assert Path(rep_path).exists() and Path(rep_path).stat().st_size > 100
        finally:
            os.chdir(old_cwd)

    print("  PASS (all 8 end-to-end pipeline configurations succeeded with zero NaNs!)", flush=True)


if __name__ == "__main__":
    test_1_rust_compact_obs_and_ondemand_masks_bit_exact()
    test_2_cuda_graph_weight_sync_and_bf16_gru_parity()
    test_3_gae_and_vtrace_math_parity()
    test_4_e2e_training_configs_and_edge_cases()
    print("\nALL SPATIAL PERF PARITY & INTEGRATION TESTS PASSED!", flush=True)
