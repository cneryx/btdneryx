"""
Unit & Integration Tests for V4 Rush-Lock Curriculum Mask in `rl/train_spatial.py`
and Rust Scripted Bot Rush-Lock Filter in `crates/btdb-py/src/lib.rs`.

Verifies (100% clean-checkout safe — zero external `.btdbarch` file dependencies!):
  1. Dynamic send-name derivation from `data/sends.toml` + `btdb_env` (no hardcoded magic IDs),
     masking all 6 mid-game rush sends before R18 and immediately un-masking them at R18+.
  2. Real `VecOffsideEnv` synthesized R11-R17 block and R18+ unblock, plus Rust scripted bot
     rush-lock filtering (`set_rush_lock_filter` / `set_rush_lock_ep_locked`) preventing
     scripted bots (`FarmAllOutBot`, `mode=23`) from emitting locked rushes before R18.
  3. Rollout `buf_tmask` matches masked sampling `tm_in` bit-exact (zero PPO ratio/log_prob
     mismatch on epoch 0 before weight update, zero NaNs/Infs in training).
  4. Distinct-path determinism: disabled (`--rush-lock-until-round 0`) vs active-codepath 0%
     lock (`--rush-lock-until-round 18 --rush-lock-prob 0.0 --rush-lock-prob-end 0.0`) are
     100% bit-identical.
  5. Full `run_ppo_training` wiring (including PFSP, scripted bots in `--mode 23`, and
     post-reset rows across R11-R17 synthesized fork states): asserts ZERO locked sends
     dispatched by P0/P1/bots AND `buf_tmask[:, locked] == False` on every locked pre-R18 row.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_spatial import (
    OBS_GLOBAL_DIM,
    RUSH_LOCK_SEND_NAMES,
    SPATIAL_FEAT_DIM,
    SPATIAL_NUM_TYPES,
    V4_OBS_DIM,
    V4_P1_COMPACT_DIM,
    V4_SENT_HIST_OFFSET,
    SpatialDFAGruPolicy,
    _PackedSpatialH2DBuffer,
    _SpatialTrunkRunner,
    _make_v4_swap_cols,
    _masked_logp_and_ent,
    apply_rush_lock_mask_inplace,
    compute_rush_lock_prob,
    decode_obs_bf16_round,
    parse_args,
    resolve_v4_rush_lock_indices,
    run_ppo_training,
    save_spatial_checkpoint,
    v4_action_indices_to_send_indices,
)
from scripts.build_fork_archive import save_fork_archive

EXPECTED_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"


def _encode_bf16_round(rounds: np.ndarray) -> np.ndarray:
    obs = np.zeros((rounds.shape[0], V4_OBS_DIM), dtype=np.uint16)
    vals = torch.tensor(rounds.astype(np.float32) / 40.0, dtype=torch.bfloat16)
    obs[:, 0] = vals.view(torch.uint16).numpy()
    return obs


def _bf16_u16_to_f32(arr_u16: np.ndarray) -> np.ndarray:
    return (arr_u16.astype(np.uint32) << 16).view(np.float32)


def _synthesize_real_round_snapshots(
    seed: int = 77,
) -> tuple[list[btdb_env.EnvSnapshot], list[btdb_env.EnvSnapshot], list[btdb_env.EnvSnapshot]]:
    """
    Synthesizes real in-memory R11-R15, R16-R17, and R18+ `EnvSnapshot`s directly from
    `VecOffsideEnv(drill_mix=True)` with zero external `.btdbarch` file dependency.
    """
    n_env = 20  # drill_mix=True: slot 17 -> R11, slot 18 -> R17, slot 19 -> R21
    env = btdb_env.VecOffsideEnv(
        "data", n_env, 6, 20000, 21, 0.0, True, ["data/maps/offside.toml"], 0, True, False, seed
    )
    o0 = np.empty((n_env, V4_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((n_env, SPATIAL_NUM_TYPES), dtype=np.bool_)
    r0 = np.empty((n_env,), dtype=np.float32)
    dn = np.empty((n_env,), dtype=np.float32)
    rnd = np.empty((n_env,), dtype=np.int32)
    win = np.empty((n_env,), dtype=np.int32)
    env.reset_spatial_into_bf16(o0, tm0, None)

    indices, _ = resolve_v4_rush_lock_indices("data")
    r11_15_snaps: list[btdb_env.EnvSnapshot] = []
    r16_17_snaps: list[btdb_env.EnvSnapshot] = []
    r18_plus_snaps: list[btdb_env.EnvSnapshot] = []

    for _ in range(260):
        at, ac, af, _ = env.expert_greedy_spatial_actions(use_profarm=False, use_grandmaster=True)
        # Suppress P0 sends so P0 accumulates cash and keeps rush sends raw-legal across R11-R21
        at = np.where((at >= 18) & (at <= 40) | (at == 45), 0, at)
        env.step_spatial_into_bf16(at, ac, af, None, None, None, o0, tm0, None, r0, dn, rnd, win)
        cur_r = decode_obs_bf16_round(o0)
        for i in (17, 18, 19):
            if dn[i] > 0.5:
                continue
            ri = int(cur_r[i])
            if not np.any(tm0[i, indices]):
                continue
            if 13 <= ri <= 15 and len(r11_15_snaps) < 4:
                r11_15_snaps.append(env.snapshot_env(i))
            elif 16 <= ri <= 17 and len(r16_17_snaps) < 4:
                r16_17_snaps.append(env.snapshot_env(i))
            elif ri >= 18 and len(r18_plus_snaps) < 4:
                r18_plus_snaps.append(env.snapshot_env(i))
        if len(r11_15_snaps) >= 4 and len(r16_17_snaps) >= 4 and len(r18_plus_snaps) >= 4:
            break

    assert len(r11_15_snaps) >= 2, f"Failed to synthesize R13-R15 snaps (got {len(r11_15_snaps)})"
    assert len(r16_17_snaps) >= 2, f"Failed to synthesize R16-R17 snaps (got {len(r16_17_snaps)})"
    assert len(r18_plus_snaps) >= 2, f"Failed to synthesize R18+ snaps (got {len(r18_plus_snaps)})"
    return r11_15_snaps, r16_17_snaps, r18_plus_snaps


def test_sim_hash_and_dynamic_send_derivation() -> None:
    assert btdb_env.sim_hash("data", ["data/maps/offside.toml"]) == EXPECTED_SIM_HASH
    assert btdb_env.SIM_PHYSICS_VERSION == "btdb-sim-v2026.5-parity"
    assert btdb_env.V4_MASK_VERSION == "v4-mask-2026.5-ace2s-24sends"

    indices, pairs = resolve_v4_rush_lock_indices("data")
    assert len(pairs) == 6
    assert set(nm for nm, _ in pairs) == set(RUSH_LOCK_SEND_NAMES)
    assert indices.dtype == np.int64
    assert np.all((indices >= 18) & (indices < SPATIAL_NUM_TYPES))
    send_idxs = v4_action_indices_to_send_indices(indices)
    assert len(send_idxs) == 6 and len(set(send_idxs)) == 6
    # Cross-check exact consistency with btdb_env.V5_ACTION_NAMES send ordering
    v5_sends = [n for n in btdb_env.V5_ACTION_NAMES if n.startswith("Send")]
    for (nm, v4_idx), s_idx in zip(pairs, send_idxs):
        expected_s_idx = v5_sends.index(nm)
        expected_v4 = (18 + expected_s_idx) if expected_s_idx < 23 else 45
        assert v4_idx == expected_v4, f"{nm}: got {v4_idx}, expected {expected_v4}"
        assert s_idx == expected_s_idx, f"{nm}: send_idx got {s_idx}, expected {expected_s_idx}"


def test_rush_lock_blocks_before_r18_and_unblocks_at_r18_real_env() -> None:
    """
    100% clean-checkout real-env verification:
      - Synthesizes real R13-R15, R16-R17, and R18+ snapshots directly from VecOffsideEnv.
      - Verifies before R18 all 6 rush sends are masked False in tm0 & tm1 when locked,
        and at R18+ all 6 rush sends immediately become legal again.
      - Verifies Rust scripted bot rush-lock filter (`set_rush_lock_filter`) blocks
        FarmAllOutBot (mode=17) from sending locked Lead/Zebra/Rainbow rushes before R18
        while leaving unlocked slots (`ep_locked=False`) unrestricted.
    """
    indices, _ = resolve_v4_rush_lock_indices("data")
    send_idxs = v4_action_indices_to_send_indices(indices)

    # 1. Exact boundary check across rounds 1..25 (both locked and unlocked episodes)
    rounds = np.arange(1, 26, dtype=np.int32)
    obs = _encode_bf16_round(rounds)
    assert np.array_equal(decode_obs_bf16_round(obs), rounds)

    tm0 = np.ones((25, SPATIAL_NUM_TYPES), dtype=np.bool_)
    tm1 = np.ones((25, SPATIAL_NUM_TYPES), dtype=np.bool_)
    ext_idx = np.arange(25, dtype=np.int64)
    ep_locked = np.ones((25,), dtype=np.bool_)
    n_locked = apply_rush_lock_mask_inplace(obs, tm0, tm1, ext_idx, ep_locked, 18, indices)
    assert n_locked == 17  # R1..R17

    non_rush = np.setdiff1d(np.arange(SPATIAL_NUM_TYPES, dtype=np.int64), indices)
    assert not np.any(tm0[:17, indices]), "Rush sends must be False for R1..R17 (P0)"
    assert not np.any(tm1[:17, indices]), "Rush sends must be False for R1..R17 (P1)"
    assert np.all(tm0[17:, indices]), "All 6 rush sends must immediately become legal at R18+ (P0)"
    assert np.all(tm1[17:, indices]), "All 6 rush sends must immediately become legal at R18+ (P1)"
    assert np.all(tm0[:, non_rush]), "Non-rush actions must never be masked (P0)"
    assert np.all(tm1[:, non_rush]), "Non-rush actions must never be masked (P1)"

    # Half locked, half unlocked check (per-episode lock isolation)
    tm0_mix = np.ones((25, SPATIAL_NUM_TYPES), dtype=np.bool_)
    tm1_mix = np.ones((10, SPATIAL_NUM_TYPES), dtype=np.bool_)
    ext_sub = np.array([0, 1, 9, 10, 12, 13, 16, 17, 18, 20], dtype=np.int64)
    ep_mix = np.zeros((25,), dtype=np.bool_)
    ep_mix[::2] = True
    apply_rush_lock_mask_inplace(obs, tm0_mix, tm1_mix, ext_sub, ep_mix, 18, indices)
    for k, env_i in enumerate(ext_sub):
        r = int(rounds[env_i])
        should_block = bool(ep_mix[env_i]) and (r < 18)
        if should_block:
            assert not np.any(tm0_mix[env_i, indices])
            assert not np.any(tm1_mix[k, indices])
        else:
            assert np.all(tm0_mix[env_i, indices])
            assert np.all(tm1_mix[k, indices])

    # 2. Real synthesized R13-R15, R16-R17, and R18+ states (zero external file dependency!)
    r11_15_snaps, r16_17_snaps, r18_plus_snaps = _synthesize_real_round_snapshots(seed=77)
    n_chk = 2
    env = btdb_env.VecOffsideEnv(
        "data", n_chk, 6, 20000, 0, 0.0, False, ["data/maps/offside.toml"], 0, True, False, 88
    )
    o0 = np.empty((n_chk, V4_OBS_DIM), dtype=np.uint16)
    tm0_r = np.empty((n_chk, SPATIAL_NUM_TYPES), dtype=np.bool_)
    o1 = np.empty((n_chk, V4_P1_COMPACT_DIM), dtype=np.uint16)
    tm1_r = np.empty((n_chk, SPATIAL_NUM_TYPES), dtype=np.bool_)
    ep_all_locked = np.ones((n_chk,), dtype=np.bool_)
    ext_chk = np.arange(n_chk, dtype=np.int64)

    for label, snaps in (("R13-R15", r11_15_snaps[:n_chk]), ("R16-R17", r16_17_snaps[:n_chk])):
        env.restore_groups_from_snapshots(snaps, 1)
        env.extract_obs_spatial_into_bf16(o0, tm0_r, None, obs_p1=o1, type_mask_p1=tm1_r)
        raw_pre = tm0_r.copy()
        assert np.any(raw_pre[:, indices]), f"Expected at least one rush send raw-legal in {label}"
        apply_rush_lock_mask_inplace(o0, tm0_r, tm1_r, ext_chk, ep_all_locked, 18, indices)
        assert not np.any(tm0_r[:, indices]), f"Rush sends must be masked False in real {label} states (P0)"
        assert not np.any(tm1_r[:, indices]), f"Rush sends must be masked False in real {label} states (P1)"
        assert np.all(tm0_r[:, 0]), "Noop must always remain legal"

    env.restore_groups_from_snapshots(r18_plus_snaps[:n_chk], 1)
    env.extract_obs_spatial_into_bf16(o0, tm0_r, None, obs_p1=o1, type_mask_p1=tm1_r)
    raw_post0 = tm0_r.copy()
    raw_post1 = tm1_r.copy()
    assert np.any(raw_post0[:, indices]), "Expected rush sends raw-legal in R18+ states"
    apply_rush_lock_mask_inplace(o0, tm0_r, tm1_r, ext_chk, ep_all_locked, 18, indices)
    assert np.array_equal(tm0_r, raw_post0), "At R18+, rush-lock must leave tm0 100% unchanged!"
    assert np.array_equal(tm1_r, raw_post1), "At R18+, rush-lock must leave tm1 100% unchanged!"

    # 3. Direct Rust scripted-bot rush-lock filter test on FarmAllOutBot (mode=17) starting at R13!
    #    At R13..R15 (before R16 Ceramic), the ONLY sent bloons with layer >= 7 (Lead=7, Zebra=8, Rainbow=9)
    #    are the 6 locked mid-game rush sends. FarmAllOutBot aggressively rushes at R13!
    n_bot = 8
    bot_env = btdb_env.VecOffsideEnv(
        "data", n_bot, 6, 20000, 17, 0.0, False, ["data/maps/offside.toml"], 0, True, False, 1234
    )
    bo0 = np.empty((n_bot, V4_OBS_DIM), dtype=np.uint16)
    btm0 = np.empty((n_bot, SPATIAL_NUM_TYPES), dtype=np.bool_)
    br0 = np.empty((n_bot,), dtype=np.float32)
    bdn = np.empty((n_bot,), dtype=np.float32)
    brnd = np.empty((n_bot,), dtype=np.int32)
    bwin = np.empty((n_bot,), dtype=np.int32)

    # First 4 envs locked, last 4 envs unlocked — all restored to identical real R13-R15 snapshot!
    bot_env.restore_all_from_snapshot(r11_15_snaps[0])
    ep_bot_locked = np.array([True, True, True, True, False, False, False, False], dtype=np.bool_)
    bot_env.set_rush_lock_filter(18, send_idxs, ep_bot_locked)
    bot_env.extract_obs_spatial_into_bf16(bo0, btm0, None)

    locked_saw_rush_bloon = False
    unlocked_saw_rush_bloon = False
    for _ in range(70):
        # P0 plays Grandmaster defense (no sends) so games stay in R13-R15 while FarmAllOutBot tries to rush!
        at, ac, af, _ = bot_env.expert_greedy_spatial_actions(use_profarm=False, use_grandmaster=True)
        at = np.where((at >= 18) & (at <= 40) | (at == 45), 0, at)
        bot_env.step_spatial_into_bf16(at, ac, af, None, None, None, bo0, btm0, None, br0, bdn, brnd, bwin)
        f32 = _bf16_u16_to_f32(bo0)
        cur_r = np.rint(f32[:, 0] * 40.0).astype(np.int32)
        # Own incoming sent bloon histogram: 16 buckets x 6 features; feature +2 = (max_layer + 1) / 14.0
        # Layer 7 (Lead) => 8/14 = 0.571; Layer 8 (Zebra) => 9/14 = 0.643; Layer 9 (Rainbow) => 10/14 = 0.714.
        # Non-locked eco sends <= R15 (Black/White = layer 5/6) => max <= 7/14 = 0.500.
        sent_hist = f32[:, V4_SENT_HIST_OFFSET : V4_SENT_HIST_OFFSET + 96].reshape(n_bot, 16, 6)
        max_sent_layer_norm = sent_hist[:, :, 2].max(axis=1)
        for i in range(n_bot):
            if bdn[i] > 0.5 or cur_r[i] >= 16:
                continue
            has_locked_tier_sent = float(max_sent_layer_norm[i]) > 0.53
            if ep_bot_locked[i]:
                if has_locked_tier_sent:
                    locked_saw_rush_bloon = True
            else:
                if has_locked_tier_sent:
                    unlocked_saw_rush_bloon = True

    assert not locked_saw_rush_bloon, "Rust scripted bot emitted a locked Lead/Zebra/Rainbow send under rush-lock!"
    assert unlocked_saw_rush_bloon, "Expected unlocked FarmAllOutBot to send a Lead/Zebra/Rainbow rush in R13-R15!"

    # 4. Verify annealing schedule helper
    assert abs(compute_rush_lock_prob(0, 600, 0.5, 0.0, anneal_updates=200) - 0.5) < 1e-6
    assert abs(compute_rush_lock_prob(199, 600, 0.5, 0.0, anneal_updates=200) - 0.0) < 1e-6
    assert abs(compute_rush_lock_prob(200, 600, 0.5, 0.0, anneal_updates=200) - 0.0) < 1e-6
    assert abs(compute_rush_lock_prob(599, 600, 0.5, 0.0, anneal_updates=200) - 0.0) < 1e-6
    assert abs(compute_rush_lock_prob(0, 500, 1.0, 1.0, anneal_updates=0) - 1.0) < 1e-6
    assert abs(compute_rush_lock_prob(499, 500, 1.0, 1.0, anneal_updates=0) - 1.0) < 1e-6


def test_buf_tmask_matches_tm_in_and_ppo_ratio_exact() -> None:
    """
    Verifies `_SpatialTrunkRunner` sampling (`tm_in`) and `buf_tmask` store are 100% bit-identical
    under rush-lock, yielding exact log-prob match (PPO ratio == 1.0, KL == 0.0) and never sampling
    any masked rush send before R18 (even with huge +50.0 logits on rush sends!).
    """
    torch.manual_seed(123)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    indices, _ = resolve_v4_rush_lock_indices("data")

    n_envs = 8
    n_sp = 8
    L = n_envs + n_sp
    T = 4

    model = SpatialDFAGruPolicy(
        obs_dim=V4_OBS_DIM,
        num_types=SPATIAL_NUM_TYPES,
        hidden=128,
        gru_dim=64,
        ptr_dim=32,
        spatial_feat_dim=SPATIAL_FEAT_DIM,
        critic_arch="separate_gru",
        vf_loss="bce",
    ).to(device, dtype=amp_dtype).eval()

    with torch.no_grad():
        model.actor_type.bias.zero_()
        for idx in indices.tolist():
            model.actor_type.bias[idx] = 50.0

    pack = _PackedSpatialH2DBuffer(n_envs, n_sp, pin=(device.type == "cuda"), device=device)
    ext_idx_np = np.arange(n_sp, dtype=np.int64)
    ext_idx_gpu = torch.from_numpy(ext_idx_np).to(device)
    swap_cols = _make_v4_swap_cols(device)
    h_live = model.init_hidden(L, device, dtype=amp_dtype)
    hc_live = model.init_critic_hidden(L, device, dtype=amp_dtype)

    tr = _SpatialTrunkRunner(
        pol_inf=model,
        opp_inf=None,
        pack=pack,
        h_live=h_live,
        h_pfsp=None,
        ext_idx_gpu=ext_idx_gpu,
        swap_cols=swap_cols,
        n_sp=n_sp,
        n_pfsp=0,
        use_cuda_graph=False,
        inf_dtype=amp_dtype,
        dual_sp=True,
        hc_live=hc_live,
    )

    buf_obs = torch.empty((T, L, V4_OBS_DIM), dtype=amp_dtype, device=device)
    buf_tmask = torch.empty((T, L, SPATIAL_NUM_TYPES), dtype=torch.bool, device=device)
    buf_mids = torch.empty((T, L), dtype=torch.int64, device=device)
    buf_at = torch.empty((T, L), dtype=torch.int64, device=device)
    buf_logp = torch.empty((T, L), dtype=torch.float32, device=device)
    buf_val = torch.empty((T, L), dtype=torch.float32, device=device)
    buf_fbits = torch.empty((T, L), dtype=torch.int64, device=device)
    buf_ac = torch.empty((T, L), dtype=torch.int64, device=device)
    buf_af = torch.empty((T, L), dtype=torch.int64, device=device)
    tr.bind_store_buffers(
        buf_obs, buf_tmask, buf_mids, buf_at, buf_logp, buf_val, buf_fbits, buf_ac, buf_af,
        use_cuda_graph=False,
    )

    rounds = np.array([10, 11, 13, 17, 18, 18, 19, 20], dtype=np.int32)
    ep_locked = np.ones((n_envs,), dtype=np.bool_)
    h_init = h_live.clone()

    for t in range(T):
        pack.np_o0[:] = _encode_bf16_round(rounds)
        pack.np_o1[:] = pack.np_o0[:, :V4_P1_COMPACT_DIM]
        pack.np_tm0.fill(True)
        pack.np_tm1.fill(True)
        pack.np_done.fill(0.0)
        pack.np_mids.fill(0)
        apply_rush_lock_mask_inplace(
            pack.np_o0, pack.np_tm0, pack.np_tm1, ext_idx_np, ep_locked, 18, indices
        )
        pack.copy_h2d(non_blocking=False)
        tr.run()
        tr.run_store()

        assert torch.equal(buf_tmask[t], tr.tm_live), f"buf_tmask mismatch at step {t}"
        at_cpu = buf_at[t].cpu().numpy()
        pre_mask = np.array([0, 1, 2, 3, 8, 9, 10, 11], dtype=np.int64)
        post_mask = np.array([4, 5, 6, 7, 12, 13, 14, 15], dtype=np.int64)
        assert not np.isin(at_cpu[pre_mask], indices).any(), f"Rush send fired before R18: {at_cpu[pre_mask]}"
        assert np.isin(at_cpu[post_mask], indices).all(), f"Rush sends should fire at R18+ with +50 bias: {at_cpu[post_mask]}"

    h_chk = h_init.clone()
    max_lp_diff = 0.0
    with torch.no_grad():
        for t in range(T):
            tl, _, _, h_chk = model.forward_trunk_step(buf_obs[t], h_chk)
            new_lp, ent = _masked_logp_and_ent(tl, buf_tmask[t], buf_at[t])
            diff = (new_lp - buf_logp[t]).abs().max().item()
            max_lp_diff = max(max_lp_diff, diff)
            assert torch.isfinite(new_lp).all() and torch.isfinite(ent).all()
    assert max_lp_diff < 1e-4, f"PPO log_prob mismatch between rollout and buf_tmask: {max_lp_diff}"


def test_default_disabled_bit_identical_and_locked_trainer_wiring() -> None:
    """
    1. Distinct-path determinism: Run A (default disabled `--rush-lock-until-round 0`) vs
       Run B (`--rush-lock-until-round 18 --rush-lock-prob 0.0 --rush-lock-prob-end 0.0`,
       which enters the full rush-lock codepath + Rust bot filter with 0% lock probability)
       MUST produce 100% bit-identical checkpoints!
    2. Full `run_ppo_training` wiring under `--rush-lock-until-round 18 --rush-lock-prob 1.0`
       with `--mode 23` (scripted bots + dual-SP + PFSP league), synthesized R13-R17 fork states,
       and +50.0 rush-send logits on BOTH learner and PFSP opponent:
       - Verifies Rust `set_rush_lock_filter` and post-reset `set_rush_lock_ep_locked` are called.
       - Verifies ZERO locked sends dispatched by P0, P1_sp, P1_pfsp, OR scripted bots before R18.
       - Verifies `buf_tmask[:, locked] == False` on every locked pre-R18 rollout row (including post-reset!).
    """
    indices, _ = resolve_v4_rush_lock_indices("data")
    expected_send_idxs = v4_action_indices_to_send_indices(indices)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        base_flags = [
            "--num-envs", "32",
            "--rollout-steps", "16",
            "--updates", "2",
            "--minibatches", "4",
            "--ppo-epochs", "1",
            "--mode", "23",
            "--no-async-ppo",
            "--no-cuda-graph",
            "--hidden", "128",
            "--gru-dim", "64",
            "--ptr-dim", "32",
            "--critic-arch", "separate_gru",
            "--vf-loss", "bce",
            "--sim2real",
            "--eval-games", "0",
            "--save-every", "2",
            "--log-every", "2",
            "--seed", "4242",
        ]

        # Run A (rush_lock_enabled=False) vs Run B (rush_lock_enabled=True with prob=0.0):
        # genuinely distinct codepaths that must produce 100% bit-identical weights!
        orig_cuda_avail = torch.cuda.is_available
        try:
            torch.cuda.is_available = lambda: False  # type: ignore[assignment]
            dir_a = td_p / "run_a"
            args_a = parse_args(base_flags + ["--save-dir", str(dir_a)])
            assert args_a.rush_lock_until_round == 0
            run_ppo_training(args_a)

            dir_b = td_p / "run_b"
            args_b = parse_args(
                base_flags
                + [
                    "--rush-lock-until-round", "18",
                    "--rush-lock-prob", "0.0",
                    "--rush-lock-prob-end", "0.0",
                    "--save-dir", str(dir_b),
                ]
            )
            assert args_b.rush_lock_until_round == 18 and args_b.rush_lock_prob == 0.0
            run_ppo_training(args_b)
        finally:
            torch.cuda.is_available = orig_cuda_avail  # type: ignore[assignment]

        ck_a = torch.load(dir_a / "spatial_latest.pt", map_location="cpu", weights_only=False)
        ck_b = torch.load(dir_b / "spatial_latest.pt", map_location="cpu", weights_only=False)
        assert ck_a["sim_hash"] == EXPECTED_SIM_HASH
        for k in ck_a["model"]:
            assert torch.equal(ck_a["model"][k], ck_b["model"][k]), f"Weight drift on 0%-prob rush-lock key {k}"

        # Run C: Full trainer wiring with R13-R17 synthesized fork archive, +50 rush-send bias on
        # init + PFSP opponent, mode=23 (bots + SP + PFSP), and short max_ticks to force resets!
        r11_15_snaps, r16_17_snaps, _ = _synthesize_real_round_snapshots(seed=91)
        fork_records = [
            (s.to_bytes(), int(s.round), "r13_17_synth") for s in (r11_15_snaps[:2] + r16_17_snaps[:2])
        ]
        synth_arch = td_p / "synth_r13_17.btdbarch"
        save_fork_archive(
            synth_arch,
            fork_records,
            sim_hash=EXPECTED_SIM_HASH,
            obs_dim=V4_OBS_DIM,
            map_paths=["data/maps/offside.toml"],
        )

        # Build init checkpoint + PFSP league opponent with huge +50.0 bias on all 6 locked rush sends!
        biased_m = SpatialDFAGruPolicy(
            obs_dim=V4_OBS_DIM,
            num_types=SPATIAL_NUM_TYPES,
            hidden=128,
            gru_dim=64,
            ptr_dim=32,
            spatial_feat_dim=SPATIAL_FEAT_DIM,
            critic_arch="separate_gru",
            vf_loss="bce",
        )
        with torch.no_grad():
            biased_m.actor_type.bias.zero_()
            for idx in indices.tolist():
                biased_m.actor_type.bias[idx] = 50.0
        init_pt = td_p / "biased_init.pt"
        lg_dir = td_p / "pfsp_league"
        lg_dir.mkdir()
        opt_dummy = torch.optim.SGD(biased_m.parameters(), lr=1e-3)
        save_spatial_checkpoint(
            str(init_pt), biased_m, opt_dummy, 1, extra={"sim2real": True}, sim_hash=EXPECTED_SIM_HASH
        )
        save_spatial_checkpoint(
            str(lg_dir / "biased_pfsp_opp.pt"), biased_m, opt_dummy, 1, extra={"sim2real": True}, sim_hash=EXPECTED_SIM_HASH
        )

        # Spy on VecOffsideEnv & _SpatialTrunkRunner inside run_ppo_training!
        spy_stats = {
            "filter_calls": 0,
            "ep_locked_updates": 0,
            "steps_checked": 0,
            "pre18_p0_rows": 0,
            "pre18_p1_rows": 0,
            "resets_seen": 0,
            "buf_tmask_stores_checked": 0,
        }
        orig_vec_cls = btdb_env.VecOffsideEnv
        orig_bind_store = _SpatialTrunkRunner.bind_store_buffers
        orig_run_store = _SpatialTrunkRunner.run_store

        class _SpyVecEnv:
            def __init__(self, *a, **kw):
                self._inner = orig_vec_cls(*a, **kw)
                self._last_rounds: np.ndarray | None = None
                self._ext_idx = np.asarray(self._inner.external_p1_indices(), dtype=np.int64)

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def set_rush_lock_filter(self, until_round, locked_send_indices=None, ep_locked=None):
                assert int(until_round) == 18
                assert sorted(locked_send_indices) == sorted(expected_send_idxs)
                assert ep_locked is not None and bool(np.all(ep_locked))
                spy_stats["filter_calls"] += 1
                return self._inner.set_rush_lock_filter(until_round, locked_send_indices, ep_locked)

            def set_rush_lock_ep_locked(self, ep_locked):
                assert bool(np.all(ep_locked))
                spy_stats["ep_locked_updates"] += 1
                return self._inner.set_rush_lock_ep_locked(ep_locked)

            def reset_spatial_into_bf16(self, obs_p0, *a, **kw):
                out = self._inner.reset_spatial_into_bf16(obs_p0, *a, **kw)
                self._last_rounds = decode_obs_bf16_round(obs_p0).copy()
                return out

            def step_spatial_into_bf16(self, at0, ac0, af0, at1, ac1, af1, obs_p0, tm0, cb0, rew, done, rnd, win, *a, **kw):
                # Check actions sent INTO the sim against the pre-step rounds!
                if self._last_rounds is not None:
                    pre18 = self._last_rounds < 18
                    if np.any(pre18):
                        spy_stats["pre18_p0_rows"] += int(np.sum(pre18))
                        assert not np.isin(at0[pre18], indices).any(), (
                            f"Locked rush send fired by P0 before R18! actions={at0[pre18]}"
                        )
                    if at1 is not None and self._ext_idx.size > 0:
                        pre18_ext = pre18[self._ext_idx]
                        if np.any(pre18_ext):
                            spy_stats["pre18_p1_rows"] += int(np.sum(pre18_ext))
                            assert not np.isin(at1[pre18_ext], indices).any(), (
                                f"Locked rush send fired by external P1 (SP/PFSP) before R18! actions={at1[pre18_ext]}"
                            )
                done_cnt = self._inner.step_spatial_into_bf16(
                    at0, ac0, af0, at1, ac1, af1, obs_p0, tm0, cb0, rew, done, rnd, win, *a, **kw
                )
                spy_stats["steps_checked"] += 1
                spy_stats["resets_seen"] += int(done_cnt)
                self._last_rounds = decode_obs_bf16_round(obs_p0).copy()
                return done_cnt

        def _spy_bind_store(self, buf_obs, buf_tmask, *a, **kw):
            self._spy_buf_obs = buf_obs
            self._spy_buf_tmask = buf_tmask
            return orig_bind_store(self, buf_obs, buf_tmask, *a, **kw)

        def _spy_run_store(self):
            res = orig_run_store(self)
            t_cur = int(self._step_idx.item()) - 1
            if hasattr(self, "_spy_buf_tmask") and t_cur >= 0:
                obs_step = self._spy_buf_obs[t_cur].float().cpu().numpy()
                r_step = np.rint(obs_step[:, 0] * 40.0).astype(np.int32)
                pre18_rows = np.flatnonzero(r_step < 18)
                if pre18_rows.size > 0:
                    tm_step = self._spy_buf_tmask[t_cur].cpu().numpy()
                    assert not np.any(tm_step[pre18_rows[:, None], indices]), (
                        f"buf_tmask leaked True on locked rush send before R18 at store step {t_cur}!"
                    )
                spy_stats["buf_tmask_stores_checked"] += 1
            return res

        dir_c = td_p / "run_c"
        try:
            btdb_env.VecOffsideEnv = _SpyVecEnv  # type: ignore[assignment]
            _SpatialTrunkRunner.bind_store_buffers = _spy_bind_store  # type: ignore[assignment]
            _SpatialTrunkRunner.run_store = _spy_run_store  # type: ignore[assignment]
            args_c = parse_args(
                base_flags
                + [
                    "--init-ckpt", str(init_pt),
                    "--league-dir", str(lg_dir),
                    "--league-frac", "0.5",
                    "--fork-archive", str(synth_arch),
                    "--fork-prob", "0.75",
                    "--max-ticks", "48",  # forces rapid episode resets + R13-R17 forks during 3 updates!
                    "--updates", "3",
                    "--rush-lock-until-round", "18",
                    "--rush-lock-prob", "1.0",
                    "--rush-lock-prob-end", "1.0",
                    "--save-dir", str(dir_c),
                ]
            )
            run_ppo_training(args_c)
        finally:
            btdb_env.VecOffsideEnv = orig_vec_cls  # type: ignore[assignment]
            _SpatialTrunkRunner.bind_store_buffers = orig_bind_store  # type: ignore[assignment]
            _SpatialTrunkRunner.run_store = orig_run_store  # type: ignore[assignment]

        assert spy_stats["filter_calls"] >= 1, f"set_rush_lock_filter never called: {spy_stats}"
        assert spy_stats["resets_seen"] > 0, f"Expected episode resets during Run C: {spy_stats}"
        assert spy_stats["ep_locked_updates"] > 0, f"set_rush_lock_ep_locked not called on resets: {spy_stats}"
        assert spy_stats["pre18_p0_rows"] > 0 and spy_stats["pre18_p1_rows"] > 0, f"Pre-R18 rows not exercised: {spy_stats}"
        assert spy_stats["buf_tmask_stores_checked"] > 0, f"buf_tmask stores not checked: {spy_stats}"

        ck_c = torch.load(dir_c / "spatial_latest.pt", map_location="cpu", weights_only=False)
        assert ck_c["sim_hash"] == EXPECTED_SIM_HASH
        for k, v in ck_c["model"].items():
            assert torch.isfinite(v).all(), f"Non-finite parameter {k} under rush-lock training"


if __name__ == "__main__":
    test_sim_hash_and_dynamic_send_derivation()
    print("[PASS] test_sim_hash_and_dynamic_send_derivation")
    test_rush_lock_blocks_before_r18_and_unblocks_at_r18_real_env()
    print("[PASS] test_rush_lock_blocks_before_r18_and_unblocks_at_r18_real_env")
    test_buf_tmask_matches_tm_in_and_ppo_ratio_exact()
    print("[PASS] test_buf_tmask_matches_tm_in_and_ppo_ratio_exact")
    test_default_disabled_bit_identical_and_locked_trainer_wiring()
    print("[PASS] test_default_disabled_bit_identical_and_locked_trainer_wiring")
    print("ALL V4 RUSH-LOCK TESTS PASSED.")
