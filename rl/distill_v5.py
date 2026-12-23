"""
Step 2A — Online Multi-Teacher Strategy-Conditioned DAgger-KL Distillation for V5 (`rl/distill_v5.py`).

Merges specialist V5 `oracle_ptr` teachers — Rush Exploiter (`z=rush`), Farm Exploiter (`z=farm`),
Main (`z=uncond`), and optionally Macro (`z=macro`) — into a single strategy-conditioned `V5DFAGruPolicy`
student across ALL factored heads:
    L = KL_type + 0.35 * KL_ptr + 0.35 * KL_cand + vf_coef * BCE(V_student, V_teacher)

Each teacher's trajectories are conditioned on its exact 4-way one-hot `z` vector in BOTH
the actor and the unmasked privileged GRU critic, using exact awake-only Semi-MDP PackedSequence
updates (`build_awake_packed_plan`) to preserve bit-exact GRU state alignment.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_v5 import (
    STRATEGY_Z_MAP,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    V5_PTR_TYPE_START,
    V5DFAGruPolicy,
    _make_adamw_groups,
    _make_bit_masks_24,
    _make_bit_masks_64,
    _sync_bf16_copy,
    apply_sim2real_obs_mask,
    build_awake_packed_plan,
    build_sim2real_obs_mask,
    load_v5_model,
    make_strategy_z_tensor,
    save_v5_checkpoint,
    unpack_u32_bits_24,
    unpack_u64_bits_128,
)


def _masked_kl_forward(
    student_logits: torch.Tensor,  # (N, C)
    teacher_probs: torch.Tensor,   # (N, C) already zeroed outside mask and normalized
    mask: torch.Tensor,            # (N, C) bool
) -> torch.Tensor:
    """Exact masked forward KL(pi_teacher || pi_student) per row -> `(N,)`."""
    l_s = student_logits.float().masked_fill(~mask, -1e9)
    logp_s = F.log_softmax(l_s, dim=-1)
    zeros = torch.zeros_like(logp_s)
    tp = torch.where(mask, teacher_probs.float(), zeros)
    tp = tp / tp.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    logp_t = torch.where(tp > 0.0, tp.clamp_min(1e-8).log(), zeros)
    logp_s_safe = torch.where(mask, logp_s, zeros)
    return (tp * (logp_t - logp_s_safe)).sum(dim=-1)


def _sample_from_probs(probs: torch.Tensor) -> torch.Tensor:
    """Fast sync-free categorical sampling from normalized probabilities `(B, C)`."""
    p = probs.float().clamp_min(0.0)
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    cdf = p.cumsum(dim=-1)
    u = torch.rand((p.shape[0], 1), device=p.device, dtype=torch.float32)
    return (cdf < u).sum(dim=-1).clamp(0, p.shape[-1] - 1)


@torch.no_grad()
def _teacher_step_full_targets(
    teacher: V5DFAGruPolicy,
    obs_act: torch.Tensor,          # (B, 1030)
    obs_priv: torch.Tensor,         # (B, 1030)
    tmask: torch.Tensor,            # (B, 51) bool
    pmask: torch.Tensor,            # (B, 14) int32
    cand_bits: torch.Tensor,        # (B, 3, 2) int64
    map_ids: torch.Tensor,          # (B,) int64
    awake_mask: torch.Tensor,       # (B,) bool
    h: torch.Tensor,                # (1, B, gru_dim)
    hc: torch.Tensor,               # (1, B, gru_dim)
    z_gpu: Optional[torch.Tensor],  # (B, z_dim)
    oracle_keys: torch.Tensor,      # (M, 3, 128, 64)
    cand_xy: torch.Tensor,          # (M, 3, 128, 2)
    bit_masks_64: torch.Tensor,
    bit_masks_24: torch.Tensor,
    temp: float,
    amp_dtype: torch.dtype,
    exec_at_override: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """
    Runs one teacher step and computes exact target distributions across ALL factored heads:
      - `t_probs_type (B, 51)`
      - `t_val (B,)` in `(0, 1)` from unmasked privileged teacher critic
      - `t_probs_ptr (B, 24)` for pointer actions (evaluated on `exec_at` if provided, else teacher's sampled `at`)
      - `t_probs_cand (B, 128)` for placement actions
    """
    B = obs_act.shape[0]
    dev = obs_act.device
    use_cuda = dev.type == "cuda"

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
        t_logits, _, h_cand = teacher.forward_actor_step(obs_act, h, z=z_gpu)
        raw_v, hc_cand = teacher.forward_critic_step(obs_priv, hc, z=z_gpu)
        t_val = teacher.value_from_raw(raw_v)

    aw3 = awake_mask.view(1, B, 1)
    h_new = torch.where(aw3, h_cand, h)
    hc_new = torch.where(aw3, hc_cand, hc)
    h_use = h_new.squeeze(0)

    t_l = (t_logits.float() / max(float(temp), 1e-4)).masked_fill(~tmask, -1e9)
    t_probs_type = F.softmax(t_l, dim=-1)
    at_t = _sample_from_probs(t_probs_type)
    at_for_sub = exec_at_override if exec_at_override is not None else at_t

    arg1_t = torch.zeros((B,), dtype=torch.int64, device=dev)
    ptr_bits_sel = torch.zeros((B,), dtype=torch.int32, device=dev)
    cand_bits_sel = torch.zeros((B, 2), dtype=torch.int64, device=dev)
    t_probs_ptr = torch.zeros((B, 24), dtype=torch.float32, device=dev)
    t_probs_cand = torch.zeros((B, 128), dtype=torch.float32, device=dev)

    # Pointer head targets (types 6..=19)
    is_ptr = awake_mask & (at_for_sub >= V5_PTR_TYPE_START) & (at_for_sub < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES)
    ptr_idx = torch.nonzero(is_ptr, as_tuple=False).squeeze(-1)
    if ptr_idx.numel() > 0:
        verbs = at_for_sub.index_select(0, ptr_idx) - V5_PTR_TYPE_START
        p_bits = pmask.index_select(0, ptr_idx).gather(1, verbs.unsqueeze(1)).squeeze(1)
        p_mask = unpack_u32_bits_24(p_bits, bit_masks_24)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
            p_logits = teacher.tower_ptr_logits(
                h_use.index_select(0, ptr_idx),
                obs_act.index_select(0, ptr_idx),
                verbs,
            )
        pp = F.softmax((p_logits.float() / max(float(temp), 1e-4)).masked_fill(~p_mask, -1e9), dim=-1)
        t_probs_ptr.index_copy_(0, ptr_idx, pp)
        ptr_bits_sel.index_copy_(0, ptr_idx, p_bits)
        arg1_t.index_copy_(0, ptr_idx, _sample_from_probs(pp))

    # Placement head targets (types 3..=5)
    is_pl = awake_mask & (at_for_sub >= 3) & (at_for_sub <= 5)
    pl_idx = torch.nonzero(is_pl, as_tuple=False).squeeze(-1)
    if pl_idx.numel() > 0:
        slots = at_for_sub.index_select(0, pl_idx) - 3
        mids_p = map_ids.index_select(0, pl_idx)
        cb_sel = cand_bits.index_select(0, pl_idx).gather(
            1, slots.view(-1, 1, 1).expand(-1, 1, 2)
        ).squeeze(1)
        cmask = unpack_u64_bits_128(cb_sel, bit_masks_64)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
            o_logits = teacher.oracle_place_logits(
                h_use.index_select(0, pl_idx),
                obs_act.index_select(0, pl_idx),
                slots,
                mids_p,
                oracle_keys,
                cand_xy,
            )
        cp = F.softmax((o_logits.float() / max(float(temp), 1e-4)).masked_fill(~cmask, -1e9), dim=-1)
        t_probs_cand.index_copy_(0, pl_idx, cp)
        cand_bits_sel.index_copy_(0, pl_idx, cb_sel)
        arg1_t.index_copy_(0, pl_idx, _sample_from_probs(cp))

    return {
        "at": at_t,
        "arg1": arg1_t,
        "t_probs_type": t_probs_type,
        "t_probs_ptr": t_probs_ptr,
        "t_probs_cand": t_probs_cand,
        "t_val": t_val,
        "ptr_bits_sel": ptr_bits_sel,
        "cand_bits_sel": cand_bits_sel,
        "h": h_new,
        "hc": hc_new,
    }


def _resolve_teacher_specs(args: argparse.Namespace) -> List[Tuple[str, Path]]:
    """Collects `(role, ckpt_path)` pairs from explicit flags and repeatable `--teacher role=path`."""
    specs: List[Tuple[str, Path]] = []
    for role, attr in (
        ("uncond", "main_teacher"),
        ("rush", "rush_teacher"),
        ("farm", "farm_teacher"),
        ("macro", "macro_teacher"),
    ):
        val = getattr(args, attr, "")
        if val:
            specs.append((role, Path(val)))
    for raw in getattr(args, "teacher", []) or []:
        if "=" not in raw:
            raise ValueError(f"--teacher must be 'role=path', got '{raw}'")
        role, path_s = raw.split("=", 1)
        r_key = role.strip().lower()
        if r_key not in STRATEGY_Z_MAP:
            raise ValueError(f"Unknown teacher role '{role}'; valid: {tuple(STRATEGY_Z_MAP.keys())}")
        specs.append((r_key, Path(path_s.strip())))
    if not specs:
        raise ValueError("Provide at least one teacher via --main-teacher, --rush-teacher, --farm-teacher, or --teacher role=path")
    for role, p in specs:
        if not p.exists():
            raise FileNotFoundError(f"Teacher checkpoint for role '{role}' not found: {p}")
    return specs


def run_v5_distill(args: argparse.Namespace) -> Dict[str, Any]:
    """Runs online multi-teacher strategy-conditioned DAgger-KL distillation for V5 `oracle_ptr`."""
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    device = torch.device("cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    use_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_cuda else torch.float32
    map_paths = list(args.map_paths)

    teacher_specs = _resolve_teacher_specs(args)
    expected_sim_hash = str(btdb_env.sim_hash(args.data_dir, map_paths))
    allow_hash_mismatch = bool(getattr(args, "allow_hash_mismatch", False))
    disable_reserve = bool(getattr(args, "disable_reserve", True)) and (not bool(getattr(args, "enable_reserve", False)))
    forbid_farm = bool(getattr(args, "forbid_farm", False))

    # Load teachers (all must be V5 oracle_ptr)
    teachers: List[Tuple[str, V5DFAGruPolicy, dict, str]] = []
    max_upd = 0
    for role, path in teacher_specs:
        tm, ck = load_v5_model(
            str(path),
            device,
            expected_sim_hash=expected_sim_hash,
            allow_hash_mismatch=allow_hash_mismatch,
        )
        if tm.spatial_arch != "oracle_ptr":
            raise ValueError(f"distill_v5 targets oracle_ptr; teacher {path} has {tm.spatial_arch}")
        tm = tm.to(device=device, dtype=amp_dtype).eval()
        for p in tm.parameters():
            p.requires_grad_(False)
        if use_cuda:
            tm.gru.flatten_parameters()
            tm.critic_gru.flatten_parameters()
        max_upd = max(max_upd, int(ck.get("update", 0)))
        teachers.append((role, tm, ck, path.stem))

    # Build FP32 student + BF16 rollout mirror
    init_path = Path(args.init_from) if args.init_from else teacher_specs[0][1]
    student, init_ck = load_v5_model(
        str(init_path),
        device,
        expected_sim_hash=expected_sim_hash,
        allow_hash_mismatch=allow_hash_mismatch,
    )
    if student.spatial_arch != "oracle_ptr":
        raise ValueError(f"Student init {init_path} must be oracle_ptr, got {student.spatial_arch}")
    student = student.to(device=device, dtype=torch.float32)

    stu_inf = V5DFAGruPolicy(
        obs_dim=student.obs_dim,
        num_types=student.num_types,
        spatial_arch="oracle_ptr",
        z_dim=student.z_dim,
        hidden=student.hidden,
        gru_dim=student.gru_dim,
        ptr_dim=student.ptr_dim,
    ).to(device=device, dtype=amp_dtype).eval()
    _sync_bf16_copy(student, stu_inf)
    if use_cuda:
        stu_inf.gru.flatten_parameters()
        stu_inf.critic_gru.flatten_parameters()

    # Build diverse opponent slots per teacher (ProFarm=5, FarmAllOut=17, Grandmaster=21, NFM=9, NIV=14)
    opp_modes = [int(x) for x in str(args.opp_modes).split(",") if x.strip()]
    if not opp_modes:
        opp_modes = [5, 17, 21]

    # Assign balanced slots across teachers x opponent modes
    slot_specs: List[Tuple[int, str, int]] = []  # (teacher_idx, role, opp_mode)
    for t_i, (role, _, _, _) in enumerate(teachers):
        for om in opp_modes:
            slot_specs.append((t_i, role, om))

    n_slots = len(slot_specs)
    ne = int(args.envs_per_slot)
    N_tot = n_slots * ne
    T = int(args.rollout_steps)

    envs = []
    for s_idx, (t_i, _, om) in enumerate(slot_specs):
        e = btdb_env.VecOffsideEnv(
            args.data_dir, ne, int(args.frame_skip), int(args.max_ticks), om,
            0.0, False, map_paths, 0, True, False, int(args.seed) + s_idx * 1009,
        )
        t_dr = bool(teachers[t_i][2].get("disable_reserve", disable_reserve))
        e.set_disable_reserve(disable_reserve or t_dr)
        envs.append(e)
    sim_hash_val = str(envs[0].sim_hash())

    bit_masks_64 = _make_bit_masks_64(device)
    bit_masks_24 = _make_bit_masks_24(device)
    s2r_inf = build_sim2real_obs_mask(V5_OBS_DIM, device, amp_dtype) if args.sim2real else None
    s2r_f32 = build_sim2real_obs_mask(V5_OBS_DIM, device, torch.float32) if args.sim2real else None

    cf_np, cxy_np = envs[0].v5_oracle_table(V5_ORACLE_K_DEFAULT)
    cand_feats_inf = torch.from_numpy(cf_np).to(device, dtype=amp_dtype)
    cand_feats_f32 = torch.from_numpy(cf_np).to(device, dtype=torch.float32)
    cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)

    with torch.no_grad():
        teacher_ok = [tm.encode_oracle_static_keys(cand_feats_inf) for (_, tm, _, _) in teachers]

    # Persistent rollout state across iterations
    obs_list, tm_list, pm_list, cb_list, aw_list, dt_list, mid_list = [], [], [], [], [], [], []
    ht_list, hct_list, hs_list, hcs_list = [], [], [], []
    z_stu_slot: List[Optional[torch.Tensor]] = []
    z_tea_slot: List[Optional[torch.Tensor]] = []

    for s_i, (t_i, role, _om) in enumerate(slot_specs):
        o = np.empty((ne, V5_OBS_DIM), dtype=np.uint16)
        tm_a = np.empty((ne, V5_NUM_TYPES), dtype=np.bool_)
        pm_a = np.empty((ne, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cb_a = np.empty((ne, 3, 2), dtype=np.uint64)
        aw_a = np.ones((ne,), dtype=np.uint8)
        dt_a = np.ones((ne,), dtype=np.uint8)
        mi_a = np.empty((ne,), dtype=np.int64)
        envs[s_i].reset_v5_into_bf16(
            o, tm_a, pm_a, place_mode="oracle_ptr", cand_bits_p0=cb_a, map_ids=mi_a
        )
        obs_list.append(o)
        tm_list.append(tm_a)
        pm_list.append(pm_a)
        cb_list.append(cb_a)
        aw_list.append(aw_a)
        dt_list.append(dt_a)
        mid_list.append(mi_a)

        tm_pol = teachers[t_i][1]
        ht_list.append(tm_pol.init_hidden(ne, device, dtype=amp_dtype))
        hct_list.append(tm_pol.init_critic_hidden(ne, device, dtype=amp_dtype))
        hs_list.append(stu_inf.init_hidden(ne, device, dtype=amp_dtype))
        hcs_list.append(stu_inf.init_critic_hidden(ne, device, dtype=amp_dtype))

        z_stu_slot.append(make_strategy_z_tensor(role, ne, student.z_dim, device, dtype=amp_dtype))
        t_z_role = "zero" if args.teacher_z_mode == "zero" else role
        z_tea_slot.append(make_strategy_z_tensor(t_z_role, ne, tm_pol.z_dim, device, dtype=amp_dtype))

    # Separate actor/critic AdamW optimizers
    critic_lr = float(args.critic_lr) if float(args.critic_lr) > 0.0 else max(float(args.lr), 5e-4)
    actor_groups, actor_params = _make_adamw_groups(student, select_critic=False, lr=float(args.lr), weight_decay=1e-4)
    critic_groups, critic_params = _make_adamw_groups(student, select_critic=True, lr=critic_lr, weight_decay=1e-4)
    opt_actor = torch.optim.AdamW(actor_groups, eps=1e-5)
    opt_critic = torch.optim.AdamW(critic_groups, eps=1e-5)

    # GPU rollout buffers (T, N_tot, ...)
    buf_obs = torch.empty((T, N_tot, V5_OBS_DIM), dtype=amp_dtype, device=device)
    buf_z = torch.zeros((T, N_tot, student.z_dim), dtype=amp_dtype, device=device) if student.z_dim > 0 else None
    buf_tmask = torch.empty((T, N_tot, V5_NUM_TYPES), dtype=torch.bool, device=device)
    buf_ptr_bits = torch.zeros((T, N_tot), dtype=torch.int32, device=device)
    buf_cand_bits = torch.zeros((T, N_tot, 2), dtype=torch.int64, device=device)
    buf_mids = torch.empty((T, N_tot), dtype=torch.int64, device=device)
    buf_at = torch.empty((T, N_tot), dtype=torch.int64, device=device)
    buf_tp_type = torch.empty((T, N_tot, V5_NUM_TYPES), dtype=amp_dtype, device=device)
    buf_tp_ptr = torch.zeros((T, N_tot, 24), dtype=amp_dtype, device=device)
    buf_tp_cand = torch.zeros((T, N_tot, 128), dtype=amp_dtype, device=device)
    buf_tval = torch.empty((T, N_tot), dtype=torch.float32, device=device)
    buf_done_cpu = np.zeros((T, N_tot), dtype=np.bool_)
    buf_awake_cpu = np.ones((T, N_tot), dtype=np.bool_)

    rew_tmp = np.empty((ne,), dtype=np.float32)
    done_tmp = np.empty((ne,), dtype=np.float32)
    rnd_tmp = np.empty((ne,), dtype=np.int32)
    win_tmp = np.empty((ne,), dtype=np.int32)

    n_mbs = max(1, min(int(args.minibatches), N_tot))
    while n_mbs > 1 and (N_tot % n_mbs) != 0:
        n_mbs -= 1
    mb_envs = N_tot // n_mbs

    t0 = time.perf_counter()
    print(
        f"[V5-DISTILL] teachers={[f'{r}:{nm}' for (r, _, _, nm) in teachers]} | "
        f"slots={n_slots}x{ne}={N_tot} envs | T={T} | iters={args.iters} | "
        f"ptr_coef={args.ptr_coef} cand_coef={args.cand_coef} vf_coef={args.vf_coef} | out={args.out}",
        flush=True,
    )

    history: List[Dict[str, float]] = []

    for it in range(1, int(args.iters) + 1):
        stu_prob = min(
            float(args.stu_prob_max),
            max(0.0, float(it - 1) / float(max(1, int(args.iters) - 1))) * float(args.stu_prob_max),
        )
        _sync_bf16_copy(student, stu_inf)
        with torch.no_grad():
            stu_ok = stu_inf.encode_oracle_static_keys(cand_feats_inf)

        # Snapshot initial student hidden states for this rollout
        hs_init = torch.cat(hs_list, dim=1).clone()
        hcs_init = torch.cat(hcs_list, dim=1).clone()

        # ---- Online DAgger Rollout ----
        with torch.no_grad():
            for step in range(T):
                for s_i, (t_i, _role, _om) in enumerate(slot_specs):
                    sl = slice(s_i * ne, (s_i + 1) * ne)
                    tm_pol = teachers[t_i][1]
                    o_priv = torch.from_numpy(obs_list[s_i]).view(torch.bfloat16).to(device, dtype=amp_dtype)
                    o_act = apply_sim2real_obs_mask(o_priv, s2r_inf)
                    tmask_g = torch.from_numpy(tm_list[s_i]).to(device)
                    if forbid_farm or bool(teachers[t_i][2].get("forbid_farm", False)):
                        tmask_g[:, 4] = False
                        tmask_g[:, 21] = False
                    pmask_g = torch.from_numpy(pm_list[s_i].view(np.int32)).to(device)
                    cb_g = torch.from_numpy(cb_list[s_i].view(np.int64)).to(device)
                    mi_g = torch.from_numpy(mid_list[s_i]).to(device)
                    aw_bool = aw_list[s_i] > 0
                    aw_g = torch.from_numpy(aw_bool).to(device)

                    # Student step (keeps student GRU hidden state synchronized + proposes DAgger actions)
                    stu_out = _teacher_step_full_targets(
                        stu_inf, o_act, o_priv, tmask_g, pmask_g, cb_g, mi_g, aw_g,
                        hs_list[s_i], hcs_list[s_i], z_stu_slot[s_i], stu_ok, cand_xy_g,
                        bit_masks_64, bit_masks_24, temp=1.0, amp_dtype=amp_dtype,
                    )
                    hs_list[s_i].copy_(stu_out["h"])
                    hcs_list[s_i].copy_(stu_out["hc"])

                    # Teacher step (exact target distributions across type, ptr, cand, and BCE value!)
                    use_s_mask = (torch.rand((ne,), device=device) < stu_prob) if stu_prob > 0.0 else None
                    tea_out = _teacher_step_full_targets(
                        tm_pol, o_act, o_priv, tmask_g, pmask_g, cb_g, mi_g, aw_g,
                        ht_list[s_i], hct_list[s_i], z_tea_slot[s_i], teacher_ok[t_i], cand_xy_g,
                        bit_masks_64, bit_masks_24, temp=float(args.temp), amp_dtype=amp_dtype,
                    )
                    ht_list[s_i].copy_(tea_out["h"])
                    hct_list[s_i].copy_(tea_out["hc"])

                    if use_s_mask is not None:
                        exec_at = torch.where(use_s_mask, stu_out["at"], tea_out["at"])
                        exec_a1 = torch.where(use_s_mask, stu_out["arg1"], tea_out["arg1"])
                    else:
                        exec_at = tea_out["at"]
                        exec_a1 = tea_out["arg1"]

                    # Store training tuple (teacher's action type determines sub-head distillation target!)
                    buf_obs[step, sl].copy_(o_priv)
                    if buf_z is not None and z_stu_slot[s_i] is not None:
                        buf_z[step, sl].copy_(z_stu_slot[s_i])
                    buf_tmask[step, sl].copy_(tmask_g)
                    buf_ptr_bits[step, sl].copy_(tea_out["ptr_bits_sel"])
                    buf_cand_bits[step, sl].copy_(tea_out["cand_bits_sel"])
                    buf_mids[step, sl].copy_(mi_g)
                    buf_at[step, sl].copy_(tea_out["at"])
                    buf_tp_type[step, sl].copy_(tea_out["t_probs_type"].to(amp_dtype))
                    buf_tp_ptr[step, sl].copy_(tea_out["t_probs_ptr"].to(amp_dtype))
                    buf_tp_cand[step, sl].copy_(tea_out["t_probs_cand"].to(amp_dtype))
                    buf_tval[step, sl].copy_(tea_out["t_val"])
                    buf_awake_cpu[step, sl] = aw_bool

                    at_np = np.ascontiguousarray(exec_at.cpu().numpy(), dtype=np.int64)
                    a1_np = np.ascontiguousarray(exec_a1.cpu().numpy(), dtype=np.int64)
                    a2_np = np.zeros((ne,), dtype=np.int64)
                    envs[s_i].step_v5_into_bf16(
                        at_np, a1_np, a2_np, None, None, None,
                        obs_list[s_i], tm_list[s_i], pm_list[s_i],
                        rew_tmp, done_tmp, rnd_tmp, win_tmp, aw_list[s_i], dt_list[s_i],
                        place_mode="oracle_ptr", cand_bits_p0=cb_list[s_i], map_ids=mid_list[s_i],
                    )
                    d_m = done_tmp > 0.5
                    buf_done_cpu[step, sl] = d_m
                    if d_m.any():
                        d_g = torch.from_numpy(d_m).to(device)
                        ht_list[s_i][:, d_g, :] = 0.0
                        hct_list[s_i][:, d_g, :] = 0.0
                        hs_list[s_i][:, d_g, :] = 0.0
                        hcs_list[s_i][:, d_g, :] = 0.0

        # ---- Exact Awake-Only PackedSequence Factored KL + BCE Update ----
        obs_flat = buf_obs.view(-1, V5_OBS_DIM)
        z_flat = buf_z.view(-1, student.z_dim) if buf_z is not None else None
        tm_flat = buf_tmask.view(-1, V5_NUM_TYPES)
        ptrb_flat = buf_ptr_bits.view(-1)
        candb_flat = buf_cand_bits.view(-1, 2)
        mi_flat = buf_mids.view(-1)
        at_flat = buf_at.view(-1)
        tpt_flat = buf_tp_type.view(-1, V5_NUM_TYPES)
        tpp_flat = buf_tp_ptr.view(-1, 24)
        tpc_flat = buf_tp_cand.view(-1, 128)
        tval_flat = buf_tval.view(-1)

        student.train()
        kl_t_sum = kl_p_sum = kl_c_sum = vf_sum = 0.0
        n_mb_ran = 0
        n_ptr_mbs = n_pl_mbs = 0

        for _ep in range(int(args.epochs)):
            perm = np.random.permutation(N_tot)
            for mb in range(n_mbs):
                mb_idx = perm[mb * mb_envs : (mb + 1) * mb_envs].astype(np.int64)
                n_seg, f_src_np, bs_np, isrc_np, idst_np = build_awake_packed_plan(
                    buf_done_cpu, buf_awake_cpu, mb_idx
                )
                if n_seg == 0 or f_src_np.size == 0:
                    continue

                f_idx = torch.from_numpy(f_src_np).to(device)
                bs_cpu = torch.from_numpy(bs_np)
                isrc_t = torch.from_numpy(isrc_np).to(device) if isrc_np.size > 0 else None
                idst_t = torch.from_numpy(idst_np).to(device) if idst_np.size > 0 else None

                obs_p_priv = obs_flat.index_select(0, f_idx)
                z_p = z_flat.index_select(0, f_idx) if z_flat is not None else None
                if use_cuda:
                    obs_p_act = apply_sim2real_obs_mask(obs_p_priv, s2r_inf)
                    z_p_in = z_p
                else:
                    obs_f = obs_p_priv.float()
                    obs_p_act = apply_sim2real_obs_mask(obs_f, s2r_f32)
                    z_p_in = z_p.float() if z_p is not None else None

                h_in = torch.zeros((1, n_seg, student.gru_dim), dtype=amp_dtype, device=device)
                hc_in = torch.zeros((1, n_seg, student.gru_dim), dtype=amp_dtype, device=device)
                if isrc_t is not None and idst_t is not None:
                    h_in[0].index_copy_(0, idst_t, hs_init[0].index_select(0, isrc_t))
                    hc_in[0].index_copy_(0, idst_t, hcs_init[0].index_select(0, isrc_t))

                opt_actor.zero_grad(set_to_none=True)
                opt_critic.zero_grad(set_to_none=True)

                t_logits, h_out = student.forward_actor_packed(
                    obs_p_act, bs_cpu, h_in if use_cuda else h_in.float(), z_packed=z_p_in, use_bf16=use_cuda
                )
                tm_p = tm_flat.index_select(0, f_idx)
                tpt_p = tpt_flat.index_select(0, f_idx)
                kl_type = _masked_kl_forward(t_logits, tpt_p, tm_p).mean()

                at_p = at_flat.index_select(0, f_idx)

                # Pointer head KL (0.35 * KL_ptr)
                kl_ptr = torch.zeros((), dtype=torch.float32, device=device)
                ptr_loc = torch.nonzero(
                    (at_p >= V5_PTR_TYPE_START) & (at_p < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES),
                    as_tuple=False,
                ).squeeze(-1)
                if ptr_loc.numel() > 0:
                    f_ptr = f_idx.index_select(0, ptr_loc)
                    verbs = at_p.index_select(0, ptr_loc) - V5_PTR_TYPE_START
                    p_mask = unpack_u32_bits_24(ptrb_flat.index_select(0, f_ptr), bit_masks_24)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                        p_logits = student.tower_ptr_logits(
                            h_out.index_select(0, ptr_loc),
                            obs_p_act.index_select(0, ptr_loc),
                            verbs,
                        )
                    kl_ptr = _masked_kl_forward(p_logits, tpp_flat.index_select(0, f_ptr), p_mask).mean()
                    kl_p_sum += float(kl_ptr.item())
                    n_ptr_mbs += 1

                # Placement candidate head KL (0.35 * KL_cand)
                kl_cand = torch.zeros((), dtype=torch.float32, device=device)
                pl_loc = torch.nonzero((at_p >= 3) & (at_p <= 5), as_tuple=False).squeeze(-1)
                if pl_loc.numel() > 0:
                    f_pl = f_idx.index_select(0, pl_loc)
                    slots = at_p.index_select(0, pl_loc) - 3
                    mids_s = mi_flat.index_select(0, f_pl)
                    cmask = unpack_u64_bits_128(candb_flat.index_select(0, f_pl), bit_masks_64)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                        o_static = student.encode_oracle_static_keys(cand_feats_inf if use_cuda else cand_feats_f32)
                        o_logits = student.oracle_place_logits(
                            h_out.index_select(0, pl_loc),
                            obs_p_act.index_select(0, pl_loc),
                            slots,
                            mids_s,
                            o_static,
                            cand_xy_g,
                        )
                    kl_cand = _masked_kl_forward(o_logits, tpc_flat.index_select(0, f_pl), cmask).mean()
                    kl_c_sum += float(kl_cand.item())
                    n_pl_mbs += 1

                # Privileged BCE value distillation: BCE(V_student, V_teacher)
                raw_v = student.forward_critic_packed(
                    obs_p_priv if use_cuda else obs_p_priv.float(),
                    bs_cpu,
                    hc_in if use_cuda else hc_in.float(),
                    z_packed=z_p_in,
                    use_bf16=use_cuda,
                )
                tv_p = tval_flat.index_select(0, f_idx).clamp(0.0, 1.0)
                vf_bce = F.binary_cross_entropy_with_logits(raw_v.float(), tv_p)

                loss = (
                    kl_type
                    + float(args.ptr_coef) * kl_ptr
                    + float(args.cand_coef) * kl_cand
                    + float(args.vf_coef) * vf_bce
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor_params, float(args.max_grad_norm))
                torch.nn.utils.clip_grad_norm_(critic_params, float(args.max_grad_norm))
                opt_actor.step()
                opt_critic.step()

                kl_t_sum += float(kl_type.item())
                vf_sum += float(vf_bce.item())
                n_mb_ran += 1

        inv_mb = 1.0 / max(n_mb_ran, 1)
        rec = {
            "iter": it,
            "stu_prob": round(stu_prob, 3),
            "kl_type": kl_t_sum * inv_mb,
            "kl_ptr": (kl_p_sum / n_ptr_mbs) if n_ptr_mbs > 0 else 0.0,
            "kl_cand": (kl_c_sum / n_pl_mbs) if n_pl_mbs > 0 else 0.0,
            "vf_bce": vf_sum * inv_mb,
            "total_loss": (
                kl_t_sum * inv_mb
                + float(args.ptr_coef) * ((kl_p_sum / n_ptr_mbs) if n_ptr_mbs > 0 else 0.0)
                + float(args.cand_coef) * ((kl_c_sum / n_pl_mbs) if n_pl_mbs > 0 else 0.0)
                + float(args.vf_coef) * (vf_sum * inv_mb)
            ),
        }
        history.append(rec)
        if it == 1 or it % max(1, int(args.log_every)) == 0 or it == int(args.iters):
            el = time.perf_counter() - t0
            print(
                f"[V5-DISTILL {it:3d}/{args.iters}] ({el:5.1f}s) stu_p={stu_prob:.2f} | "
                f"KL_type={rec['kl_type']:.4f} KL_ptr={rec['kl_ptr']:.4f} KL_cand={rec['kl_cand']:.4f} | "
                f"VF_bce={rec['vf_bce']:.4f}",
                flush=True,
            )

    save_v5_checkpoint(
        str(args.out),
        student,
        opt_actor,
        opt_critic,
        max_upd,
        int(init_ck.get("total_steps", 0)),
        sim_hash_val,
        extra={
            "tag": args.tag or "v5_distilled_main",
            "sim2real": bool(args.sim2real),
            "forbid_farm": forbid_farm,
            "disable_reserve": disable_reserve,
            "strategy_z": "mix" if len(teacher_specs) > 1 else teacher_specs[0][0],
            "distill_teachers": {role: str(p) for (role, p) in teacher_specs},
            "distill_iters": int(args.iters),
        },
    )
    print(f"[V5-DISTILL DONE] Saved -> {args.out} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return {"out": str(args.out), "history": history, "sim_hash": sim_hash_val}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Online Multi-Teacher Strategy-Conditioned V5 DAgger-KL Distillation")
    p.add_argument("--main-teacher", default="", help="Main teacher checkpoint (conditioned on z=uncond)")
    p.add_argument("--rush-teacher", default="", help="Rush Exploiter teacher checkpoint (conditioned on z=rush)")
    p.add_argument("--farm-teacher", default="", help="Farm Exploiter teacher checkpoint (conditioned on z=farm)")
    p.add_argument("--macro-teacher", default="", help="Optional Macro teacher checkpoint (conditioned on z=macro)")
    p.add_argument("--teacher", action="append", default=[], help="Repeatable role=path spec (e.g. rush=a.pt)")
    p.add_argument("--init-from", default="", help="Student init checkpoint (defaults to first teacher)")
    p.add_argument("--out", required=True, help="Output distilled V5 student checkpoint path")
    p.add_argument("--tag", default="v5_distilled_main")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-paths", nargs="+", default=["data/maps/offside.toml"])
    p.add_argument("--opp-modes", default="5,17,21", help="Comma-separated scripted opponent modes per teacher")
    p.add_argument("--envs-per-slot", type=int, default=16)
    p.add_argument("--rollout-steps", type=int, default=64)
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--critic-lr", type=float, default=-1.0)
    p.add_argument("--ptr-coef", type=float, default=0.35)
    p.add_argument("--cand-coef", type=float, default=0.35)
    p.add_argument("--vf-coef", type=float, default=0.50)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--stu-prob-max", type=float, default=0.50)
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--teacher-z-mode", choices=("role", "zero"), default="role")
    p.add_argument("--sim2real", action="store_true", default=True)
    p.add_argument("--forbid-farm", action="store_true")
    p.add_argument("--disable-reserve", action="store_true", default=True)
    p.add_argument("--enable-reserve", action="store_true")
    p.add_argument("--allow-hash-mismatch", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--log-every", type=int, default=5)
    return p.parse_args(argv)


if __name__ == "__main__":
    run_v5_distill(parse_args())
