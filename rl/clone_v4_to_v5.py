"""
Gate 3A — Zero-RL Stateful Online DAgger Cloning (`v4 Spatial -> V5-min oracle_ptr`).

Trains a fresh `V5-min` `V5DFAGruPolicy` (`oracle_ptr`, `wait1_only=True`, `disable_reserve=True`,
`sim2real=True`, `strategy_z="zero"`, separate privileged GRU BCE critic) purely via supervised
online stateful DAgger from a frozen Gate 2 `v4` `SpatialDFAGruPolicy` teacher:
  - Feeds `obs_v5[:, :994]` directly to the frozen BF16 `v4` teacher (bit-exact v4 obs prefix).
  - Maps pre-step `v4` actions `(at, ac, af)` to strictly legal V5 `(at5, arg1_5)` labels via Rust
    `v4_actions_to_v5_labels_into`.
  - Mixes execution between teacher and student with schedule `beta: 1.0 -> 0.15`.
  - Pure supervised loss (ZERO RL updates!):
      L = CE_type + 0.5 * CE_ptr + 0.5 * CE_cand + 0.5 * BCE(V_stu_priv, V_tea_priv)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

import numpy as np
import torch
import torch.nn.functional as F

import btdb_env
from rl.train_spatial import (
    SPATIAL_NUM_TYPES,
    V4_OBS_DIM,
    act_spatial_batch,
    apply_sim2real_obs_mask as apply_v4_sim2real,
    build_sim2real_obs_mask as build_v4_sim2real_mask,
    load_spatial_model,
)
from rl.train_v5 import (
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    V5_P1_COMPACT_DIM,
    V5_PTR_TYPE_START,
    V5DFAGruPolicy,
    _make_adamw_groups,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    _make_v5_swap_cols,
    _sync_bf16_copy,
    act_v5_batch,
    apply_sim2real_obs_mask as apply_v5_sim2real,
    build_sim2real_obs_mask as build_v5_sim2real_mask,
    reconstruct_v5_p1_from_compact,
    save_v5_checkpoint,
    unpack_u32_bits_24,
    unpack_u64_bits_128,
    v5_obs_to_v4_obs,
)


def _pin_np(shape, torch_dtype: torch.dtype, use_cuda: bool, np_view_dtype=None):
    alloc_dtype = torch.int16 if torch_dtype == torch.bfloat16 else torch_dtype
    t_raw = torch.empty(shape, dtype=alloc_dtype, pin_memory=use_cuda)
    arr = t_raw.numpy()
    if np_view_dtype is not None:
        arr = arr.view(np_view_dtype)
    t_out = t_raw.view(torch.bfloat16) if torch_dtype == torch.bfloat16 else t_raw
    return t_out, arr


def _masked_ce_and_acc(
    logits: torch.Tensor,
    mask: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    masked = logits.float().masked_fill(~mask, -1e9)
    loss = F.cross_entropy(masked, targets)
    acc = (masked.argmax(dim=-1) == targets).float().mean()
    return loss, acc


def run_dagger_clone(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    use_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_cuda else torch.float32

    N = int(args.num_envs)
    T = int(args.rollout_steps)
    map_paths = list(args.map_paths)

    env = btdb_env.VecOffsideEnv(
        args.data_dir,
        N,
        int(args.frame_skip),
        int(args.max_ticks),
        int(args.mode),
        0.0,
        bool(args.drill_mix),
        map_paths,
        0,
        True,
        False,
        int(args.seed),
    )
    env.set_disable_reserve(True)
    env.set_wait1_only(True)
    sim_hash_val = str(env.sim_hash())
    ext_p1_idx = np.asarray(env.external_p1_indices(), dtype=np.int64)
    n_ext = int(ext_p1_idx.size)

    # Load frozen BF16 v4 teacher
    teacher, tea_ckpt = load_spatial_model(
        args.teacher_ckpt,
        device,
        expected_sim_hash=sim_hash_val,
        allow_hash_mismatch=bool(args.allow_hash_mismatch),
    )
    teacher = teacher.to(device=device, dtype=amp_dtype).eval()
    if use_cuda:
        teacher.gru.flatten_parameters()
        if getattr(teacher, "critic_gru", None) is not None:
            teacher.critic_gru.flatten_parameters()
    for p in teacher.parameters():
        p.requires_grad_(False)
    tea_has_sep_critic = getattr(teacher, "critic_arch", "") == "separate_gru"

    # Map tables on GPU
    cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    cand_feats_gpu = torch.from_numpy(cf_np).to(device=device, dtype=amp_dtype)
    cand_xy_gpu = torch.from_numpy(cxy_np).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        sp_table_gpu = torch.from_numpy(env.map_spatial_table()).to(device=device, dtype=amp_dtype)
        tea_k_table = teacher.encode_coarse_table(sp_table_gpu)

    # Fresh V5-min student (FP32 train + BF16 rollout mirror)
    student = V5DFAGruPolicy(
        obs_dim=V5_OBS_DIM,
        num_types=V5_NUM_TYPES,
        spatial_arch="oracle_ptr",
        z_dim=int(args.z_dim),
        hidden=int(args.hidden),
        gru_dim=int(args.gru_dim),
        ptr_dim=int(args.ptr_dim),
    ).to(device)
    stu_inf = V5DFAGruPolicy(
        obs_dim=V5_OBS_DIM,
        num_types=V5_NUM_TYPES,
        spatial_arch="oracle_ptr",
        z_dim=int(args.z_dim),
        hidden=int(args.hidden),
        gru_dim=int(args.gru_dim),
        ptr_dim=int(args.ptr_dim),
    ).to(device=device, dtype=amp_dtype).eval()
    _sync_bf16_copy(student, stu_inf)
    if use_cuda:
        stu_inf.gru.flatten_parameters()
        stu_inf.critic_gru.flatten_parameters()

    # Optimizers
    actor_groups, actor_params = _make_adamw_groups(student, select_critic=False, lr=float(args.lr), weight_decay=float(args.weight_decay))
    critic_groups, critic_params = _make_adamw_groups(student, select_critic=True, lr=float(args.lr), weight_decay=float(args.weight_decay))
    adam_kwargs = {"eps": 1e-5}
    if use_cuda:
        adam_kwargs["fused"] = True
    opt_actor = torch.optim.AdamW(actor_groups, **adam_kwargs)
    opt_critic = torch.optim.AdamW(critic_groups, **adam_kwargs)

    # Masks & swap helpers
    bit_masks_64 = _make_bit_masks_64(device)
    bit_masks_24 = _make_bit_masks_24(device)
    bit_masks_16 = _make_bit_masks_16(device)
    v4_swap_cols, tail_swap_cols = _make_v5_swap_cols(device)
    v4_s2r_mask = build_v4_sim2real_mask(V4_OBS_DIM, device, amp_dtype) if args.sim2real else None
    v5_s2r_mask = build_v5_sim2real_mask(V5_OBS_DIM, device, amp_dtype) if args.sim2real else None
    v5_s2r_mask_f32 = build_v5_sim2real_mask(V5_OBS_DIM, device, torch.float32) if args.sim2real else None
    ext_p1_idx_gpu = torch.from_numpy(ext_p1_idx).to(device) if n_ext > 0 else None

    # Pinned CPU env buffers
    obs0_pin, obs0_np = _pin_np((N, V5_OBS_DIM), torch.bfloat16, use_cuda, np.uint16)
    tm0_pin, tm0_np = _pin_np((N, V5_NUM_TYPES), torch.bool, use_cuda)
    pm0_pin, pm0_np = _pin_np((N, V5_NUM_PTR_TYPES), torch.int32, use_cuda, np.uint32)
    cand0_pin, cand0_np = _pin_np((N, 3, 2), torch.int64, use_cuda, np.uint64)
    v4_tm0_pin, v4_tm0_np = _pin_np((N, SPATIAL_NUM_TYPES), torch.bool, use_cuda)
    rew_np = np.empty((N,), dtype=np.float32)
    done_np = np.empty((N,), dtype=np.float32)
    rnd_np = np.empty((N,), dtype=np.int32)
    win_np = np.empty((N,), dtype=np.int32)
    aw0_np = np.ones((N,), dtype=np.uint8)
    dt0_np = np.ones((N,), dtype=np.uint8)
    mids_pin, mids_np = _pin_np((N,), torch.int64, use_cuda)

    tea_at5_np = np.empty((N,), dtype=np.int64)
    tea_a15_np = np.empty((N,), dtype=np.int64)
    zeros_n = np.zeros((N,), dtype=np.int64)

    if n_ext > 0:
        obs1_pin, obs1_np = _pin_np((n_ext, V5_P1_COMPACT_DIM), torch.bfloat16, use_cuda, np.uint16)
        tm1_pin, tm1_np = _pin_np((n_ext, V5_NUM_TYPES), torch.bool, use_cuda)
        pm1_pin, pm1_np = _pin_np((n_ext, V5_NUM_PTR_TYPES), torch.int32, use_cuda, np.uint32)
        cand1_pin, cand1_np = _pin_np((n_ext, 3, 2), torch.int64, use_cuda, np.uint64)
        v4_tm1_pin, v4_tm1_np = _pin_np((n_ext, SPATIAL_NUM_TYPES), torch.bool, use_cuda)
        aw1_np = np.ones((n_ext,), dtype=np.uint8)
        dt1_np = np.ones((n_ext,), dtype=np.uint8)
        p1_at5_np = np.empty((n_ext,), dtype=np.int64)
        p1_a15_np = np.empty((n_ext,), dtype=np.int64)
        zeros_ext = np.zeros((n_ext,), dtype=np.int64)
    else:
        obs1_pin = tm1_pin = pm1_pin = cand1_pin = v4_tm1_pin = None
        obs1_np = tm1_np = pm1_np = cand1_np = v4_tm1_np = aw1_np = dt1_np = None
        p1_at5_np = p1_a15_np = zeros_ext = None

    env.reset_v5_into_bf16(
        obs0_np, tm0_np, pm0_np,
        place_mode="oracle_ptr",
        cand_bits_p0=cand0_np,
        obs_p1=obs1_np,
        type_mask_p1=tm1_np,
        ptr_mask_p1=pm1_np,
        cand_bits_p1=cand1_np,
        map_ids=mids_np,
    )

    h_tea0 = teacher.init_hidden(N, device, dtype=amp_dtype)
    hc_tea0 = teacher.init_critic_hidden(N, device, dtype=amp_dtype) if tea_has_sep_critic else None
    h_tea1 = teacher.init_hidden(n_ext, device, dtype=amp_dtype) if n_ext > 0 else None

    h_stu = stu_inf.init_hidden(N, device, dtype=amp_dtype)
    hc_stu = stu_inf.init_critic_hidden(N, device, dtype=amp_dtype)

    # Rollout buffers on GPU (T, N, ...)
    buf_obs = torch.empty((T, N, V5_OBS_DIM), dtype=amp_dtype, device=device)
    buf_tmask = torch.empty((T, N, V5_NUM_TYPES), dtype=torch.bool, device=device)
    buf_pmask = torch.empty((T, N, V5_NUM_PTR_TYPES), dtype=torch.int32, device=device)
    buf_cand = torch.empty((T, N, 3, 2), dtype=torch.int64, device=device)
    buf_mids = torch.empty((T, N), dtype=torch.int64, device=device)
    buf_tea_at = torch.empty((T, N), dtype=torch.int64, device=device)
    buf_tea_a1 = torch.empty((T, N), dtype=torch.int64, device=device)
    buf_tea_val = torch.empty((T, N), dtype=torch.float32, device=device)

    buf_tea_at_cpu = np.empty((T, N), dtype=np.int64)
    buf_done_cpu = np.zeros((T, N), dtype=np.bool_)
    buf_prev_done_cpu = np.zeros((T, N), dtype=np.bool_)

    # Minibatch & Rust planner buffers
    n_mbs = max(1, min(int(args.minibatches), N))
    while n_mbs > 1 and (N % n_mbs) != 0:
        n_mbs -= 1
    mb_envs = N // n_mbs
    plan_flat_pin, plan_flat_np = _pin_np((T * mb_envs,), torch.int64, use_cuda)
    plan_bs_np = np.empty((T,), dtype=np.int64)
    plan_isrc_pin, plan_isrc_np = _pin_np((mb_envs,), torch.int64, use_cuda)
    plan_idst_pin, plan_idst_np = _pin_np((mb_envs,), torch.int64, use_cuda)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(args.seed) + 999)

    print(
        f"[V4->V5 DAGGER] teacher={args.teacher_ckpt} (upd={tea_ckpt.get('update', -1)}, critic={getattr(teacher, 'critic_arch', '?')}/{getattr(teacher, 'vf_loss', '?')}) "
        f"| N={N} (ext={n_ext}) T={T} updates={args.updates} epochs={args.epochs} mbs={n_mbs}x{mb_envs} "
        f"| mode={args.mode} beta={args.beta_start:.2f}->{args.beta_end:.2f} lr={args.lr:.1e}->{args.lr_end:.1e} "
        f"| sim2real={args.sim2real} wait1_only=True disable_reserve=True | sim_hash={sim_hash_val[:12]} | device={device}",
        flush=True,
    )

    t0 = time.perf_counter()
    ep_wins_w: deque = deque(maxlen=400)
    ep_rnds_w: deque = deque(maxlen=400)
    total_steps = 0

    for upd in range(1, int(args.updates) + 1):
        t_u0 = time.perf_counter()
        prog = float(upd - 1) / float(max(1, int(args.updates) - 1))
        beta = float(args.beta_start) + (float(args.beta_end) - float(args.beta_start)) * prog
        cur_lr = float(args.lr_end) + (float(args.lr) - float(args.lr_end)) * 0.5 * (1.0 + math.cos(math.pi * prog))

        _sync_bf16_copy(student, stu_inf)
        with torch.no_grad():
            stu_oracle_keys = stu_inf.encode_oracle_static_keys(cand_feats_gpu)

        h_stu_init = h_stu.clone()
        hc_stu_init = hc_stu.clone()

        # ---- Rollout Phase (T steps, ZERO RL!) ----
        with torch.no_grad():
            for t in range(T):
                obs0_priv_g = obs0_pin.to(device, dtype=amp_dtype, non_blocking=use_cuda)
                obs0_v5_act = apply_v5_sim2real(obs0_priv_g, v5_s2r_mask)
                obs0_v4_priv = v5_obs_to_v4_obs(obs0_priv_g)
                obs0_v4_act = apply_v4_sim2real(obs0_v4_priv, v4_s2r_mask)

                tm0_g = tm0_pin.to(device, non_blocking=use_cuda)
                pm0_g = pm0_pin.to(device, non_blocking=use_cuda)
                cand0_g = cand0_pin.to(device, non_blocking=use_cuda)
                mi0_g = mids_pin.to(device, non_blocking=use_cuda)

                # 1. Frozen v4 teacher action + privileged value on pre-step state
                env.get_spatial_type_masks_into(0, v4_tm0_np)
                v4_tm0_g = v4_tm0_pin.to(device, non_blocking=use_cuda)
                at4, ac4, af4, _, _, _, _, val_t_raw, h_tea0, _, _ = act_spatial_batch(
                    teacher, env, 0, None, obs0_v4_act, v4_tm0_g, None, mi0_g,
                    tea_k_table, h_tea0, bit_masks_64, greedy=bool(args.teacher_greedy), amp_dtype=amp_dtype,
                )
                if tea_has_sep_critic and hc_tea0 is not None:
                    raw_v_tea, hc_tea0 = teacher.forward_critic_step(obs0_v4_priv, hc_tea0)
                    v_tea_prob = teacher.value_from_raw(raw_v_tea)
                else:
                    v_tea_prob = teacher.value_from_raw(val_t_raw)
                if getattr(teacher, "vf_loss", "bce") != "bce":
                    v_tea_prob = ((v_tea_prob * 0.1) + 1.0).mul(0.5).clamp(0.0, 1.0)

                # Bit-exact pre-step v4 -> V5 strictly legal teacher labels
                env.v4_actions_to_v5_labels_into(0, at4, ac4, af4, tea_at5_np, tea_a15_np)

                # 2. V5-min student step (synchronizes h_stu/hc_stu along the live trajectory!)
                out_stu = act_v5_batch(
                    model=stu_inf,
                    env=env,
                    player_idx=0,
                    env_indices_np=None,
                    obs_actor_gpu=obs0_v5_act,
                    obs_priv_gpu=obs0_priv_g,
                    tmask_gpu=tm0_g,
                    pmask_gpu=pm0_g,
                    place_bits_gpu=cand0_g,
                    map_ids_gpu=mi0_g,
                    awake_mask_gpu=None,
                    h=h_stu,
                    hc=hc_stu,
                    bit_masks_64=bit_masks_64,
                    bit_masks_24=bit_masks_24,
                    bit_masks_16=bit_masks_16,
                    oracle_static_keys=stu_oracle_keys,
                    oracle_cand_xy=cand_xy_gpu,
                    z_gpu=None,
                    greedy=False,
                    compute_logp=False,
                    amp_dtype=amp_dtype,
                )
                h_stu = out_stu["h"]
                hc_stu = out_stu["hc"]

                # Store supervised training targets
                buf_obs[t].copy_(obs0_priv_g)
                buf_tmask[t].copy_(tm0_g)
                buf_pmask[t].copy_(pm0_g)
                buf_cand[t].copy_(cand0_g)
                buf_mids[t].copy_(mi0_g)
                buf_tea_at[t].copy_(torch.from_numpy(tea_at5_np).to(device, non_blocking=use_cuda))
                buf_tea_a1[t].copy_(torch.from_numpy(tea_a15_np).to(device, non_blocking=use_cuda))
                buf_tea_val[t].copy_(v_tea_prob.clamp(0.0, 1.0))
                buf_tea_at_cpu[t] = tea_at5_np

                # DAgger execution mix: teacher with prob `beta`, student with prob `1 - beta`
                if beta >= 0.999:
                    exec_at0 = tea_at5_np
                    exec_a10 = tea_a15_np
                elif beta <= 0.001:
                    exec_at0 = out_stu["at_np"]
                    exec_a10 = out_stu["arg1_np"]
                else:
                    use_tea = rng.random(N) < beta
                    exec_at0 = np.where(use_tea, tea_at5_np, out_stu["at_np"])
                    exec_a10 = np.where(use_tea, tea_a15_np, out_stu["arg1_np"])

                # External P1 slots: play frozen v4 teacher mapped to V5 so student sees authentic neural mirror!
                if n_ext > 0:
                    obs1_comp_g = obs1_pin.to(device, dtype=amp_dtype, non_blocking=use_cuda)
                    obs1_priv = reconstruct_v5_p1_from_compact(
                        obs0_priv_g.index_select(0, ext_p1_idx_gpu),
                        obs1_comp_g,
                        v4_swap_cols,
                        tail_swap_cols,
                    )
                    obs1_v4_act = apply_v4_sim2real(v5_obs_to_v4_obs(obs1_priv), v4_s2r_mask)
                    env.get_spatial_type_masks_into(1, v4_tm1_np)
                    v4_tm1_g = v4_tm1_pin.to(device, non_blocking=use_cuda)
                    mi1_g = mi0_g.index_select(0, ext_p1_idx_gpu)
                    at4_1, ac4_1, af4_1, _, _, _, _, _, h_tea1, _, _ = act_spatial_batch(
                        teacher, env, 1, ext_p1_idx, obs1_v4_act, v4_tm1_g, None, mi1_g,
                        tea_k_table, h_tea1, bit_masks_64, greedy=False, amp_dtype=amp_dtype,
                    )
                    env.v4_actions_to_v5_labels_into(1, at4_1, ac4_1, af4_1, p1_at5_np, p1_a15_np)

                if use_cuda:
                    # Ensure all async H2D DMAs from pinned obs/mask buffers complete before Rust overwrites them.
                    torch.cuda.current_stream().synchronize()

                env.step_v5_into_bf16(
                    exec_at0, exec_a10, zeros_n,
                    p1_at5_np, p1_a15_np, zeros_ext,
                    obs0_np, tm0_np, pm0_np,
                    rew_np, done_np, rnd_np, win_np, aw0_np, dt0_np,
                    place_mode="oracle_ptr",
                    cand_bits_p0=cand0_np,
                    obs_p1=obs1_np,
                    type_mask_p1=tm1_np,
                    ptr_mask_p1=pm1_np,
                    cand_bits_p1=cand1_np,
                    awake_p1=aw1_np,
                    dt_p1=dt1_np,
                    map_ids=mids_np,
                    force_wake=(t == T - 1),
                )

                d0_bool = done_np > 0.5
                buf_done_cpu[t] = d0_bool
                if d0_bool.any():
                    d0_g = torch.from_numpy(d0_bool).to(device, non_blocking=use_cuda)
                    h_tea0[:, d0_g, :] = 0.0
                    if hc_tea0 is not None:
                        hc_tea0[:, d0_g, :] = 0.0
                    h_stu[:, d0_g, :] = 0.0
                    hc_stu[:, d0_g, :] = 0.0
                    if n_ext > 0:
                        d_ext = d0_bool[ext_p1_idx]
                        if d_ext.any():
                            h_tea1[:, torch.from_numpy(d_ext).to(device, non_blocking=use_cuda), :] = 0.0
                    for ei in np.flatnonzero(d0_bool):
                        ep_rnds_w.append(int(rnd_np[ei]))
                        wc = int(win_np[ei])
                        ep_wins_w.append(1.0 if wc > 0 else (0.5 if wc == 0 else 0.0))

        # ---- Pure Supervised DAgger Update (ZERO RL!) ----
        for pg in opt_actor.param_groups:
            pg["lr"] = cur_lr
        for pg in opt_critic.param_groups:
            pg["lr"] = cur_lr

        buf_prev_done_cpu[0, :] = False
        if T > 1:
            buf_prev_done_cpu[1:, :] = buf_done_cpu[:-1, :]

        obs_flat = buf_obs.view(-1, V5_OBS_DIM)
        tm_flat = buf_tmask.view(-1, V5_NUM_TYPES)
        pm_flat = buf_pmask.view(-1, V5_NUM_PTR_TYPES)
        cand_flat = buf_cand.view(-1, 3, 2)
        mi_flat = buf_mids.view(-1)
        tat_flat = buf_tea_at.view(-1)
        ta1_flat = buf_tea_a1.view(-1)
        tval_flat = buf_tea_val.view(-1)
        tat_cpu_flat = buf_tea_at_cpu.reshape(-1)

        student.train()
        m_ce_t = torch.zeros((), dtype=torch.float32, device=device)
        m_ce_ptr = torch.zeros((), dtype=torch.float32, device=device)
        m_ce_cand = torch.zeros((), dtype=torch.float32, device=device)
        m_bce_vf = torch.zeros((), dtype=torch.float32, device=device)
        m_acc_t = torch.zeros((), dtype=torch.float32, device=device)
        m_acc_nw = torch.zeros((), dtype=torch.float32, device=device)
        m_acc_ptr = torch.zeros((), dtype=torch.float32, device=device)
        m_acc_cand = torch.zeros((), dtype=torch.float32, device=device)
        n_mb_ran = 0
        n_ptr_mbs = 0
        n_cand_mbs = 0
        n_nw_mbs = 0

        for _ep in range(int(args.epochs)):
            perm = np.random.permutation(N)
            for mb in range(n_mbs):
                mb_idx = perm[mb * mb_envs : (mb + 1) * mb_envs].astype(np.int64)
                n_seg, n_init, max_len = btdb_env.build_packed_gru_plan_into(
                    buf_prev_done_cpu, mb_idx, plan_flat_np, plan_bs_np, plan_isrc_np, plan_idst_np
                )
                total_tok = T * mb_envs
                f_src_np = plan_flat_np[:total_tok]
                f_idx = plan_flat_pin[:total_tok].to(device)
                bs_cpu = torch.from_numpy(plan_bs_np[:max_len].copy())
                isrc_t = plan_isrc_pin[:n_init].to(device) if n_init > 0 else None
                idst_t = plan_idst_pin[:n_init].to(device) if n_init > 0 else None

                at_mb_cpu = tat_cpu_flat[f_src_np]
                ptr_loc_np = np.flatnonzero(
                    (at_mb_cpu >= V5_PTR_TYPE_START) & (at_mb_cpu < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES)
                )
                pl_loc_np = np.flatnonzero((at_mb_cpu >= 3) & (at_mb_cpu <= 5))
                nw_loc_np = np.flatnonzero(at_mb_cpu > 0)

                obs_priv = obs_flat.index_select(0, f_idx)
                obs_act = apply_v5_sim2real(obs_priv, v5_s2r_mask if use_cuda else v5_s2r_mask_f32)
                tm_p = tm_flat.index_select(0, f_idx)
                tat_p = tat_flat.index_select(0, f_idx)
                tval_p = tval_flat.index_select(0, f_idx)

                h_in = torch.zeros((1, n_seg, student.gru_dim), dtype=amp_dtype, device=device)
                hc_in = torch.zeros((1, n_seg, student.gru_dim), dtype=amp_dtype, device=device)
                if isrc_t is not None and idst_t is not None:
                    h_in[0].index_copy_(0, idst_t, h_stu_init[0].index_select(0, isrc_t))
                    hc_in[0].index_copy_(0, idst_t, hc_stu_init[0].index_select(0, isrc_t))

                opt_actor.zero_grad(set_to_none=True)
                opt_critic.zero_grad(set_to_none=True)

                t_logits, h_out = student.forward_actor_packed(
                    obs_act if use_cuda else obs_act.float(),
                    bs_cpu,
                    h_in if use_cuda else h_in.float(),
                    z_packed=None,
                    use_bf16=use_cuda,
                )
                ce_type, acc_type = _masked_ce_and_acc(t_logits, tm_p, tat_p)
                total_loss = ce_type

                if nw_loc_np.size > 0:
                    nw_loc = torch.from_numpy(nw_loc_np).to(device, non_blocking=use_cuda)
                    nw_masked = t_logits.index_select(0, nw_loc).float().masked_fill(~tm_p.index_select(0, nw_loc), -1e9)
                    m_acc_nw = m_acc_nw + (nw_masked.argmax(dim=-1) == tat_p.index_select(0, nw_loc)).float().mean().detach()
                    n_nw_mbs += 1

                if ptr_loc_np.size > 0:
                    ptr_loc = torch.from_numpy(ptr_loc_np).to(device, non_blocking=use_cuda)
                    f_ptr = f_idx.index_select(0, ptr_loc)
                    verbs = tat_p.index_select(0, ptr_loc) - V5_PTR_TYPE_START
                    ta1_ptr = ta1_flat.index_select(0, f_ptr)
                    p_bits = pm_flat.index_select(0, f_ptr).gather(1, verbs.unsqueeze(1)).squeeze(1)
                    p_mask = unpack_u32_bits_24(p_bits, bit_masks_24)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                        p_logits = student.tower_ptr_logits(
                            h_out.index_select(0, ptr_loc),
                            obs_act.index_select(0, ptr_loc),
                            verbs,
                        )
                    ce_ptr, acc_ptr = _masked_ce_and_acc(p_logits, p_mask, ta1_ptr)
                    total_loss = total_loss + 0.5 * ce_ptr
                    m_ce_ptr = m_ce_ptr + ce_ptr.detach()
                    m_acc_ptr = m_acc_ptr + acc_ptr.detach()
                    n_ptr_mbs += 1

                if pl_loc_np.size > 0:
                    pl_loc = torch.from_numpy(pl_loc_np).to(device, non_blocking=use_cuda)
                    f_pl = f_idx.index_select(0, pl_loc)
                    slots = tat_p.index_select(0, pl_loc) - 3
                    ta1_pl = ta1_flat.index_select(0, f_pl)
                    mids_pl = mi_flat.index_select(0, f_pl)
                    pb_all = cand_flat.index_select(0, f_pl)
                    pb_sel = pb_all.gather(1, slots.view(-1, 1, 1).expand(-1, 1, 2)).squeeze(1)
                    cmask = unpack_u64_bits_128(pb_sel, bit_masks_64)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                        o_static = student.encode_oracle_static_keys(cand_feats_gpu)
                        o_logits = student.oracle_place_logits(
                            h_out.index_select(0, pl_loc),
                            obs_act.index_select(0, pl_loc),
                            slots,
                            mids_pl,
                            o_static,
                            cand_xy_gpu,
                        )
                    ce_cand, acc_cand = _masked_ce_and_acc(o_logits, cmask, ta1_pl)
                    total_loss = total_loss + 0.5 * ce_cand
                    m_ce_cand = m_ce_cand + ce_cand.detach()
                    m_acc_cand = m_acc_cand + acc_cand.detach()
                    n_cand_mbs += 1

                # Privileged critic distillation: BCE(V_stu_priv, V_tea_priv)
                raw_val_stu = student.forward_critic_packed(
                    obs_priv if use_cuda else obs_priv.float(),
                    bs_cpu,
                    hc_in if use_cuda else hc_in.float(),
                    z_packed=None,
                    use_bf16=use_cuda,
                )
                bce_vf = F.binary_cross_entropy_with_logits(
                    raw_val_stu.float(),
                    tval_p.clamp(1e-4, 1.0 - 1e-4),
                )
                total_loss = total_loss + 0.5 * bce_vf

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(actor_params, float(args.max_grad_norm))
                torch.nn.utils.clip_grad_norm_(critic_params, float(args.max_grad_norm))
                opt_actor.step()
                opt_critic.step()

                m_ce_t = m_ce_t + ce_type.detach()
                m_bce_vf = m_bce_vf + bce_vf.detach()
                m_acc_t = m_acc_t + acc_type.detach()
                n_mb_ran += 1

        total_steps += T * N
        dt_u = time.perf_counter() - t_u0

        if upd == 1 or upd % int(args.log_every) == 0 or upd == int(args.updates):
            inv = 1.0 / max(n_mb_ran, 1)
            ce_t_v = float(m_ce_t.item()) * inv
            ce_ptr_v = float(m_ce_ptr.item()) / max(n_ptr_mbs, 1)
            ce_cand_v = float(m_ce_cand.item()) / max(n_cand_mbs, 1)
            bce_vf_v = float(m_bce_vf.item()) * inv
            acc_t_v = 100.0 * float(m_acc_t.item()) * inv
            acc_nw_v = 100.0 * float(m_acc_nw.item()) / max(n_nw_mbs, 1)
            acc_ptr_v = 100.0 * float(m_acc_ptr.item()) / max(n_ptr_mbs, 1)
            acc_cand_v = 100.0 * float(m_acc_cand.item()) / max(n_cand_mbs, 1)
            wr_w = 100.0 * (sum(ep_wins_w) / len(ep_wins_w)) if ep_wins_w else 0.0
            avgr_w = (sum(ep_rnds_w) / len(ep_rnds_w)) if ep_rnds_w else 0.0
            el = time.perf_counter() - t0
            print(
                f"[DAGGER {upd:3d}/{args.updates}] beta={beta:.2f} lr={cur_lr:.1e} "
                f"| CE(t/ptr/cand)={ce_t_v:.4f}/{ce_ptr_v:.4f}/{ce_cand_v:.4f} VF_BCE={bce_vf_v:.4f} "
                f"| Acc(all/nw/ptr/cand)={acc_t_v:5.1f}/{acc_nw_v:5.1f}/{acc_ptr_v:5.1f}/{acc_cand_v:5.1f}% "
                f"| RollWR={wr_w:5.1f}% (n={len(ep_wins_w)}) R={avgr_w:4.1f} | dt={dt_u:.2f}s tot={el:.1f}s",
                flush=True,
            )

        if (args.save_every > 0 and upd % int(args.save_every) == 0) or upd == int(args.updates):
            save_v5_checkpoint(
                str(out_path),
                student,
                opt_actor,
                opt_critic,
                upd,
                total_steps,
                sim_hash_val,
                extra={
                    "tag": args.tag,
                    "strategy_z": "zero",
                    "forbid_farm": False,
                    "disable_reserve": True,
                    "wait1_only": True,
                    "sim2real": bool(args.sim2real),
                    "mode": int(args.mode),
                    "seed": int(args.seed),
                    "teacher_ckpt": str(args.teacher_ckpt),
                    "clone_zero_rl": True,
                    "elapsed_s": round(time.perf_counter() - t0, 2),
                },
            )

    print(
        f"[V4->V5 DAGGER DONE] updates={args.updates} | wall={time.perf_counter() - t0:.1f}s | saved={out_path}",
        flush=True,
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Zero-RL Online Stateful DAgger Cloning: v4 Spatial -> V5-min oracle_ptr")
    p.add_argument("--teacher-ckpt", default="checkpoints_gate2_m22/s303/spatial_latest.pt")
    p.add_argument("--out", default="checkpoints_gate3/v5min_clone_s303.pt")
    p.add_argument("--tag", default="v5min_clone_s303")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-paths", nargs="+", default=["data/maps/offside.toml"])
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--mode", type=int, default=22)
    p.add_argument("--drill-mix", action="store_true")
    p.add_argument("--updates", type=int, default=240)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--beta-start", type=float, default=1.0)
    p.add_argument("--beta-end", type=float, default=0.15)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr-end", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--z-dim", type=int, default=4)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--gru-dim", type=int, default=384)
    p.add_argument("--ptr-dim", type=int, default=64)
    p.add_argument("--sim2real", action="store_true", default=True)
    p.add_argument("--no-sim2real", action="store_false", dest="sim2real")
    p.add_argument("--teacher-greedy", action="store_true")
    p.add_argument("--allow-hash-mismatch", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=60)
    p.add_argument("--log-file", default="", help="Optional path to tee full CLI command, sim_hash, and stdout/stderr")
    return p.parse_args(argv)


class _TeeStream:
    def __init__(self, orig, fh):
        self._orig = orig
        self._fh = fh

    def write(self, data: str) -> int:
        self._orig.write(data)
        self._fh.write(data)
        self._fh.flush()
        return len(data)

    def flush(self) -> None:
        self._orig.flush()
        self._fh.flush()

    def isatty(self) -> bool:
        return bool(getattr(self._orig, "isatty", lambda: False)())


def _main() -> None:
    args = parse_args()
    log_path = str(getattr(args, "log_file", "") or "").strip()
    if not log_path:
        run_dagger_clone(args)
        return
    lp = Path(log_path)
    lp.parent.mkdir(parents=True, exist_ok=True)
    orig_out, orig_err = sys.stdout, sys.stderr
    with open(lp, "a", encoding="utf-8") as fh:
        sys.stdout = _TeeStream(orig_out, fh)
        sys.stderr = _TeeStream(orig_err, fh)
        try:
            sim_h = str(btdb_env.sim_hash(args.data_dir, args.map_paths)) if hasattr(btdb_env, "sim_hash") else ""
            print(f"[CLI] {' '.join(sys.argv)}", flush=True)
            print(f"[PROVENANCE] sim_hash={sim_h} SIM_PHYSICS_VERSION={getattr(btdb_env, 'SIM_PHYSICS_VERSION', 'unknown')}", flush=True)
            run_dagger_clone(args)
        finally:
            sys.stdout = orig_out
            sys.stderr = orig_err


if __name__ == "__main__":
    _main()
