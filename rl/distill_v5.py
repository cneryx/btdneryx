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
from rl.map_partitions import resolve_map_paths
from rl.rand_lock import resolve_rand_lock_action_indices
from rl.train_v5 import (
    CAND_MAP_SUMMARY_DIM,
    NUM_TOWER_SLOTS,
    OWN_TOWERS_END,
    OWN_TOWERS_START,
    STRATEGY_Z_MAP,
    TOWER_FEAT_DIM,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    V5_PTR_TYPE_START,
    VALID_TOWER_ENCODER_MODES,
    V5DFAGruPolicy,
    _make_adamw_groups,
    _make_bit_masks_24,
    _make_bit_masks_64,
    _sync_bf16_copy,
    apply_sim2real_obs_mask,
    build_awake_packed_plan,
    build_cand_map_summary,
    build_sim2real_obs_mask,
    load_decoupled_from_flat_strict_compat,
    load_v5_model,
    make_strategy_z_tensor,
    save_v5_checkpoint,
    unpack_u32_bits_24,
    unpack_u64_bits_128,
)

# Non-Wait1 macro actions boosted in --dfa-ref-teacher mode:
# PlaceFarm(4), PlaceAce(5), UpgradeP1(6), UpgradeP2(7), Ability(16)
MACRO_BOOST_ACTION_TYPES: Tuple[int, ...] = (4, 5, 6, 7, 16)

READY_BANK_CATS: Tuple[Tuple[str, float], ...] = (
    ("brf_30_40", 0.28),
    ("brf_4x_42", 0.16),
    ("gz_03_04", 0.28),
    ("gz_abil", 0.10),
    ("ace_0x_03", 0.10),
    ("place_ace", 0.08),
)


def _build_ready_transition_bank(
    data_dir: str,
    macro_maps: Sequence[str],
    fork_snaps: Sequence[Any],
    *,
    disable_reserve: bool,
    wait1_only: bool,
    roll_steps: int = 25,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Dict[str, Any]:
    """
    Rolls cash-ready `fork_snaps` forward `roll_steps` ticks under native `DfaReferenceBot`
    to harvest a balanced bank of exact late-game BRF/Ace/GZ transitions across all macro maps.
    """
    slug_to_mid = {Path(mp).stem: idx for idx, mp in enumerate(macro_maps)}
    by_slug: Dict[str, List[Any]] = {}
    for sn in fork_snaps:
        sl = str(sn.map_slug)
        if sl in slug_to_mid:
            by_slug.setdefault(sl, []).append(sn)

    obs_l: List[np.ndarray] = []
    tm_l: List[np.ndarray] = []
    pb_l: List[int] = []
    p12_l: List[np.ndarray] = []
    cb_l: List[np.ndarray] = []
    mid_l: List[int] = []
    at_l: List[int] = []
    a1_l: List[int] = []
    cat_l: List[int] = []
    cat_names = [c for (c, _) in READY_BANK_CATS]
    cat_to_id = {c: i for i, c in enumerate(cat_names)}

    for slug, slist in sorted(by_slug.items()):
        mid = int(slug_to_mid[slug])
        n = len(slist)
        if n == 0:
            continue
        mp = macro_maps[mid]
        env = btdb_env.VecOffsideEnv(
            data_dir, n, 6, 30000, 26, 0.0, False, [mp], 0, True, False, 7701 + mid * 37
        )
        env.set_disable_reserve(disable_reserve)
        if hasattr(env, "set_wait1_only"):
            env.set_wait1_only(wait1_only)

        obs_u16 = np.empty((n, int(V5_OBS_DIM)), dtype=np.uint16)
        tm_np = np.empty((n, int(V5_NUM_TYPES)), dtype=np.bool_)
        pm_np = np.empty((n, int(V5_NUM_PTR_TYPES)), dtype=np.uint32)
        cb_np = np.empty((n, 3, 2), dtype=np.uint64)
        mids_np = np.empty((n,), dtype=np.int64)
        rew = np.empty((n,), dtype=np.float32)
        done = np.empty((n,), dtype=np.float32)
        rnd = np.empty((n,), dtype=np.int32)
        win = np.empty((n,), dtype=np.int32)
        aw = np.ones((n,), dtype=np.uint8)
        dt = np.ones((n,), dtype=np.uint8)
        at_np = np.zeros((n,), dtype=np.int64)
        a1_np = np.zeros((n,), dtype=np.int64)
        a2_np = np.zeros((n,), dtype=np.int64)

        env.reset_v5_into_bf16(obs_u16, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=cb_np, map_ids=mids_np)
        for i, sn in enumerate(slist):
            env.restore_env(i, sn)
        env.extract_obs_v5_into_bf16(obs_u16, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=cb_np, map_ids=mids_np)

        for _stp in range(int(roll_steps)):
            env.expert_dfa_ref_v5_labels_into(0, at_np, a1_np)
            o32 = (obs_u16.astype(np.uint32) << 16).view(np.float32)
            tw = o32[:, OWN_TOWERS_START:OWN_TOWERS_END].reshape(n, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
            for i in range(n):
                if aw[i] == 0:
                    continue
                t, p = int(at_np[i]), int(a1_np[i])
                if not (0 <= t < int(V5_NUM_TYPES) and tm_np[i, t]):
                    continue
                cat_name = ""
                if t == 0:
                    # Surgical cash-saving Wait1 ONLY while saving for a not-yet-affordable BRF or GZ
                    pres_i = tw[i, :, 0] > 0.5
                    is_f_i = pres_i & (tw[i, :, 2] > 0.5)
                    is_a_i = pres_i & (tw[i, :, 3] > 0.5)
                    p1_i = np.rint(tw[i, :, 6] * 4.0)
                    p2_i = np.rint(tw[i, :, 7] * 4.0)
                    has_30 = bool(np.any(is_f_i & (p1_i == 3.0)))
                    has_03 = bool(np.any(is_a_i & (p2_i == 3.0)))
                    c_obs = float(o32[i, 7])
                    # ln(1+2500)/12=0.652, ln(1+3500)/12=0.680, ln(1+13800)/12=0.794
                    pm1 = int(pm_np[i, 0])
                    pm2 = int(pm_np[i, 1])
                    brf_leg = any(bool(is_f_i[k] and p1_i[k] == 3.0 and ((pm1 >> k) & 1)) for k in range(24))
                    gz_leg = any(bool(is_a_i[k] and p2_i[k] == 3.0 and ((pm2 >> k) & 1)) for k in range(24))
                    own_moab = float(o32[i, 28:124].reshape(16, 6)[:, 5].sum() + o32[i, 802:898].reshape(16, 6)[:, 5].sum())
                    if own_moab < 0.35 and (
                        (has_30 and not brf_leg and 0.620 <= c_obs < 0.796)
                        or (has_03 and not gz_leg and 0.660 <= c_obs < 0.805)
                    ):
                        cat_name = "save_wait"
                elif t == 5:
                    n_aces = int(np.sum((tw[i, :, 0] > 0.5) & (tw[i, :, 3] > 0.5)))
                    if n_aces < 2 and 0 <= p < 128:
                        w_idx, b_idx = p // 64, p % 64
                        if (int(cb_np[i, 2, w_idx]) >> b_idx) & 1:
                            cat_name = "place_ace"
                elif t in (6, 7, 16) and 0 <= p < 24:
                    verb = t - V5_PTR_TYPE_START
                    if ((int(pm_np[i, verb]) >> p) & 1) == 0:
                        continue
                    is_f = tw[i, p, 2] > 0.5
                    is_a = tw[i, p, 3] > 0.5
                    p1 = int(round(float(tw[i, p, 6]) * 4.0))
                    p2 = int(round(float(tw[i, p, 7]) * 4.0))
                    if t == 6 and is_f and p1 == 3:
                        cat_name = "brf_30_40"
                    elif t == 7 and is_f and p1 == 4 and p2 < 2:
                        cat_name = "brf_4x_42"
                    elif t == 7 and is_a and p2 == 3:
                        cat_name = "gz_03_04"
                    elif t == 7 and is_a and p2 < 3:
                        cat_name = "ace_0x_03"
                    elif t == 16 and is_a and p2 == 4:
                        cat_name = "gz_abil"
                if not cat_name or cat_name not in cat_to_id:
                    continue
                obs_l.append(obs_u16[i].copy())
                tm_l.append(tm_np[i].copy())
                pb_l.append(int(pm_np[i, t - V5_PTR_TYPE_START]) if (V5_PTR_TYPE_START <= t < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES) else 0)
                p12_l.append(pm_np[i, :2].copy())
                cb_l.append(cb_np[i, t - 3].copy() if (3 <= t <= 5) else np.zeros((2,), dtype=np.uint64))
                mid_l.append(mid)
                at_l.append(t)
                a1_l.append(p)
                cat_l.append(cat_to_id[cat_name])
            env.step_v5_into_bf16(
                at_np, a1_np, a2_np, None, None, None,
                obs_u16, tm_np, pm_np, rew, done, rnd, win, aw, dt,
                place_mode="oracle_ptr", cand_bits_p0=cb_np, map_ids=mids_np,
            )

    if not obs_l:
        return {}
    cat_arr = np.array(cat_l, dtype=np.int64)
    cat_indices = {c: np.flatnonzero(cat_arr == i) for i, c in enumerate(cat_names)}
    return {
        "obs": torch.from_numpy(np.stack(obs_l, axis=0)).view(torch.bfloat16).to(device, dtype=amp_dtype),
        "tmask": torch.from_numpy(np.stack(tm_l, axis=0)).to(device),
        "ptr_bits": torch.from_numpy(np.array(pb_l, dtype=np.uint32).view(np.int32)).to(device),
        "p12_bits": torch.from_numpy(np.stack(p12_l, axis=0).view(np.int32)).to(device),
        "cand_bits": torch.from_numpy(np.stack(cb_l, axis=0).view(np.int64)).to(device),
        "mids": torch.from_numpy(np.array(mid_l, dtype=np.int64)).to(device),
        "at": torch.from_numpy(np.array(at_l, dtype=np.int64)).to(device),
        "a1": torch.from_numpy(np.array(a1_l, dtype=np.int64)).to(device),
        "cat_indices": cat_indices,
        "counts": {c: int(cat_indices[c].size) for c in cat_names},
    }


def _resolve_map_list(raw_paths: Sequence[str], data_dir: str) -> List[str]:
    """Resolves a mix of `.toml` paths and bare map slugs into valid `.toml` paths."""
    maps_dir = str(Path(data_dir) / "maps")
    out: List[str] = []
    for raw in raw_paths:
        s = str(raw).strip()
        if not s:
            continue
        if s.endswith(".toml") or Path(s).is_file() or (REPO_ROOT / s).is_file():
            out.append(s)
        else:
            out.extend(resolve_map_paths([s], maps_dir=maps_dir))
    return out


def _masked_ce_per_row(
    student_logits: torch.Tensor,  # (N, C)
    targets: torch.Tensor,         # (N,) int64
    mask: torch.Tensor,            # (N, C) bool
) -> torch.Tensor:
    """Exact masked cross-entropy `-log p_student(target)` per row -> `(N,)`."""
    l_s = student_logits.float().masked_fill(~mask, -1e9)
    logp_s = F.log_softmax(l_s, dim=-1)
    return -logp_s.gather(1, targets.unsqueeze(1)).squeeze(1)


def _build_policy_mirror(
    student: V5DFAGruPolicy,
    device: torch.device,
    dtype: torch.dtype,
) -> V5DFAGruPolicy:
    """Builds a rollout/reference mirror preserving `tower_encoder_mode` and `map_summary_dim`."""
    mirror = V5DFAGruPolicy(
        obs_dim=student.obs_dim,
        num_types=student.num_types,
        spatial_arch=student.spatial_arch,
        z_dim=student.z_dim,
        hidden=student.hidden,
        gru_dim=student.gru_dim,
        ptr_dim=student.ptr_dim,
        oracle_feat_dim=student.oracle_feat_dim,
        spatial_feat_dim=student.spatial_feat_dim,
        has_ep_locked_feature=student.has_ep_locked_feature,
        map_summary_dim=student.map_summary_dim,
        tower_encoder_mode=student.tower_encoder_mode,
        decoupled_ptr_query=bool(getattr(student, "decoupled_ptr_query", False)),
        legal_target_cond=bool(getattr(student, "legal_target_cond", False)),
    ).to(device=device, dtype=dtype).eval()
    _sync_bf16_copy(student, mirror)
    for p in mirror.parameters():
        p.requires_grad_(False)
    if device.type == "cuda":
        mirror.gru.flatten_parameters()
        mirror.critic_gru.flatten_parameters()
    return mirror


def _load_student_with_overrides(
    init_path: Path,
    args: argparse.Namespace,
    device: torch.device,
    expected_sim_hash: str,
    allow_hash_mismatch: bool,
) -> Tuple[V5DFAGruPolicy, dict]:
    """Loads V5 student checkpoint honoring optional `--map-summary-dim`, `--tower-encoder-mode`, `--decoupled-ptr-query`, & `--legal-target-cond`."""
    req_msd_raw = int(getattr(args, "map_summary_dim", -1))
    req_msd = None if req_msd_raw < 0 else req_msd_raw
    req_dpq = bool(getattr(args, "decoupled_ptr_query", False))
    req_ltc = bool(getattr(args, "legal_target_cond", False))
    student, init_ck = load_v5_model(
        str(init_path),
        device,
        expected_sim_hash=expected_sim_hash,
        allow_hash_mismatch=allow_hash_mismatch,
        map_summary_dim=req_msd,
        decoupled_ptr_query=(True if req_dpq else None),
        legal_target_cond=(True if req_ltc else None),
    )
    if student.spatial_arch != "oracle_ptr":
        raise ValueError(f"Student init {init_path} must be oracle_ptr, got {student.spatial_arch}")
    req_mode = str(getattr(args, "tower_encoder_mode", "") or "").strip()
    if req_mode:
        if req_mode not in VALID_TOWER_ENCODER_MODES:
            raise ValueError(f"Invalid --tower-encoder-mode={req_mode!r}; valid={VALID_TOWER_ENCODER_MODES}")
        if req_mode != student.tower_encoder_mode:
            if student.tower_encoder_mode == "flat" and req_mode == "decoupled_v1":
                expanded = V5DFAGruPolicy(
                    obs_dim=student.obs_dim,
                    num_types=student.num_types,
                    spatial_arch=student.spatial_arch,
                    z_dim=student.z_dim,
                    hidden=student.hidden,
                    gru_dim=student.gru_dim,
                    ptr_dim=student.ptr_dim,
                    oracle_feat_dim=student.oracle_feat_dim,
                    spatial_feat_dim=student.spatial_feat_dim,
                    has_ep_locked_feature=student.has_ep_locked_feature,
                    map_summary_dim=student.map_summary_dim,
                    tower_encoder_mode="decoupled_v1",
                    decoupled_ptr_query=bool(getattr(student, "decoupled_ptr_query", False)),
                    legal_target_cond=bool(getattr(student, "legal_target_cond", False)),
                ).to(device)
                load_decoupled_from_flat_strict_compat(
                    expanded, student.state_dict(), zero_critic_farm_p2_init=False
                )
                student = expanded
            else:
                raise ValueError(
                    f"--tower-encoder-mode={req_mode!r} incompatible with checkpoint mode "
                    f"{student.tower_encoder_mode!r}"
                )
    return student.to(device=device, dtype=torch.float32), init_ck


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
    map_summary: Optional[torch.Tensor] = None,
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
    ms_in = map_summary if (teacher.map_summary_dim > 0 and map_summary is not None) else None

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
        t_logits, _, h_cand = teacher.forward_actor_step(obs_act, h, z=z_gpu, map_summary=ms_in, ptr_mask=pmask)
        raw_v, hc_cand = teacher.forward_critic_step(obs_priv, hc, z=z_gpu, map_summary=ms_in)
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


def _run_dfa_ref_distill(args: argparse.Namespace) -> Dict[str, Any]:
    """
    Stage-1 Dual-Regime R18+ Macro Warm-Seed (`--dfa-ref-teacher`):
      - Macro slots (round >= macro_min_round): masked cross-entropy against native Rust
        `DfaReferenceBot` across Head-1 + Head-2 + Placement with `macro_nonwait_boost`
        weighting on macro actions (`PlaceFarm`, `PlaceAce`, `UpgradeP1`, `UpgradeP2`, `Ability`).
      - Preservation slots (all rounds) + macro slots (round < macro_min_round): forward KL
        preservation `KL(pi_init || pi_student)` against the frozen initial checkpoint across
        Head-1 + Head-2 + Placement so R1-R17 farming, R13 rush defense, and 24-map combat stay intact.
      - Critic is NOT updated (`vf_coef = 0.0`) so scripted bot returns never corrupt value calibration.
    """
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    device = torch.device("cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    use_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_cuda else torch.float32

    init_raw = str(getattr(args, "init_from", "") or getattr(args, "main_teacher", "")).strip()
    if not init_raw:
        raise ValueError("--dfa-ref-teacher requires --init-from (student checkpoint to warm-seed)")
    init_path = Path(init_raw)
    if not init_path.is_file():
        raise FileNotFoundError(f"Student init checkpoint not found: {init_path}")

    macro_maps = _resolve_map_list(
        args.macro_map_paths if getattr(args, "macro_map_paths", None) else args.map_paths,
        args.data_dir,
    )
    preserve_maps = _resolve_map_list(getattr(args, "preserve_map_paths", []) or [], args.data_dir)
    if not macro_maps:
        raise ValueError("No macro maps resolved for --dfa-ref-teacher")

    expected_sim_hash = str(btdb_env.sim_hash(args.data_dir, macro_maps))
    allow_hash_mismatch = bool(getattr(args, "allow_hash_mismatch", False))
    disable_reserve = bool(getattr(args, "disable_reserve", True)) and (not bool(getattr(args, "enable_reserve", False)))
    wait1_only = bool(getattr(args, "wait1_only", True)) and (not bool(getattr(args, "enable_multi_wait", False)))
    forbid_farm = bool(getattr(args, "forbid_farm", False))

    student, init_ck = _load_student_with_overrides(
        init_path, args, device, expected_sim_hash, allow_hash_mismatch
    )
    init_inf = _build_policy_mirror(student, device, amp_dtype)
    stu_inf = _build_policy_mirror(student, device, amp_dtype)

    opp_modes = [int(x) for x in str(args.opp_modes).split(",") if x.strip()] or [5, 17, 21]
    slot_specs: List[Tuple[bool, int]] = [(True, om) for om in opp_modes]
    if preserve_maps:
        slot_specs.extend([(False, om) for om in opp_modes])

    n_slots = len(slot_specs)
    ne = int(args.envs_per_slot)
    N_tot = n_slots * ne
    T = int(args.rollout_steps)
    rush_lock_round = int(getattr(args, "rush_lock_round", 25))
    rl_send_indices: List[int] = []
    if rush_lock_round > 0:
        _, rl_send_indices, _ = resolve_rand_lock_action_indices("v5", data_dir=args.data_dir)

    fork_snaps: List[Any] = []
    fork_archive_path = str(getattr(args, "fork_archive", "") or "").strip()
    if fork_archive_path:
        from scripts.build_fork_archive import load_fork_archive
        fork_snaps, _hdr = load_fork_archive(
            fork_archive_path,
            expected_sim_hash=(None if allow_hash_mismatch else expected_sim_hash),
        )

    envs = []
    for s_idx, (is_macro, om) in enumerate(slot_specs):
        s_maps = macro_maps if is_macro else preserve_maps
        e = btdb_env.VecOffsideEnv(
            args.data_dir, ne, int(args.frame_skip), int(args.max_ticks), om,
            0.0, False, s_maps, 0, True, False, int(args.seed) + s_idx * 1009,
        )
        e.set_disable_reserve(disable_reserve)
        if hasattr(e, "set_wait1_only"):
            e.set_wait1_only(wait1_only)
        if is_macro and rush_lock_round > 0 and rl_send_indices:
            e.set_rush_lock_filter(rush_lock_round, locked_send_indices=list(rl_send_indices))
        if is_macro and fork_snaps and float(args.fork_prob) > 0.0:
            e.set_fork_archive(
                fork_snaps,
                float(args.fork_prob),
                include_bots=True,
                match_map=bool(getattr(args, "fork_match_map", False)),
            )
        envs.append(e)
    sim_hash_val = str(envs[0].sim_hash())

    # Unified oracle table + static map summaries across macro (+ optional preserve) map pools
    cf_macro, cxy_macro = envs[0].v5_oracle_table(V5_ORACLE_K_DEFAULT)
    pres_map_offset = int(cf_macro.shape[0])
    if preserve_maps:
        first_pres_idx = next(i for i, (is_m, _) in enumerate(slot_specs) if not is_m)
        cf_pres, cxy_pres = envs[first_pres_idx].v5_oracle_table(V5_ORACLE_K_DEFAULT)
        cf_np = np.concatenate([cf_macro, cf_pres], axis=0)
        cxy_np = np.concatenate([cxy_macro, cxy_pres], axis=0)
    else:
        cf_np, cxy_np = cf_macro, cxy_macro
    slot_map_offset = [0 if is_m else pres_map_offset for (is_m, _) in slot_specs]

    bit_masks_64 = _make_bit_masks_64(device)
    bit_masks_24 = _make_bit_masks_24(device)
    s2r_inf = build_sim2real_obs_mask(V5_OBS_DIM, device, amp_dtype) if args.sim2real else None
    s2r_f32 = build_sim2real_obs_mask(V5_OBS_DIM, device, torch.float32) if args.sim2real else None

    cand_feats_inf = torch.from_numpy(cf_np).to(device, dtype=amp_dtype)
    cand_feats_f32 = torch.from_numpy(cf_np).to(device, dtype=torch.float32)
    cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)
    map_summaries_f32 = (
        build_cand_map_summary(cand_feats_f32).to(device, dtype=torch.float32)
        if student.map_summary_dim > 0
        else None
    )
    map_summaries_inf = map_summaries_f32.to(dtype=amp_dtype) if map_summaries_f32 is not None else None

    with torch.no_grad():
        init_ok = init_inf.encode_oracle_static_keys(cand_feats_inf)

    obs_list, tm_list, pm_list, cb_list, aw_list, dt_list, mid_list, rnd_list = [], [], [], [], [], [], [], []
    hi_list, hci_list, hs_list, hcs_list = [], [], [], []
    z_role = str(getattr(args, "strategy_z", "zero") or "zero")
    z_slot = make_strategy_z_tensor(z_role, ne, student.z_dim, device, dtype=amp_dtype)

    for s_i in range(n_slots):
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
        # Seed initial macro envs from fork_archive right away so iter 1 sees R19-R28 transitions immediately
        if slot_specs[s_i][0] and fork_snaps and float(args.fork_prob) > 0.0:
            n_seed_fork = int(round(ne * float(args.fork_prob)))
            if n_seed_fork > 0:
                snaps_by_slug: Dict[str, List[Any]] = {}
                for sn in fork_snaps:
                    snaps_by_slug.setdefault(str(sn.map_slug), []).append(sn)
                rng_init = np.random.default_rng(int(args.seed) + s_i * 313 + 7)
                restored_any = False
                for j in range(min(n_seed_fork, ne)):
                    m_slug = Path(macro_maps[int(mi_a[j]) % len(macro_maps)]).stem
                    pool_j = snaps_by_slug.get(m_slug) if bool(getattr(args, "fork_match_map", False)) else fork_snaps
                    if pool_j:
                        envs[s_i].restore_env(j, pool_j[int(rng_init.integers(0, len(pool_j)))])
                        restored_any = True
                if restored_any:
                    envs[s_i].extract_obs_v5_into_bf16(
                        o, tm_a, pm_a, place_mode="oracle_ptr", cand_bits_p0=cb_a, map_ids=mi_a
                    )
        r_a = np.array([envs[s_i].snapshot_env_round(j) for j in range(ne)], dtype=np.int32)
        obs_list.append(o)
        tm_list.append(tm_a)
        pm_list.append(pm_a)
        cb_list.append(cb_a)
        aw_list.append(aw_a)
        dt_list.append(dt_a)
        mid_list.append(mi_a)
        rnd_list.append(r_a)
        hi_list.append(init_inf.init_hidden(ne, device, dtype=amp_dtype))
        hci_list.append(init_inf.init_critic_hidden(ne, device, dtype=amp_dtype))
        hs_list.append(stu_inf.init_hidden(ne, device, dtype=amp_dtype))
        hcs_list.append(stu_inf.init_critic_hidden(ne, device, dtype=amp_dtype))

    # Actor-only optimizer (vf_coef=0.0 in --dfa-ref-teacher mode)
    actor_groups, actor_params = _make_adamw_groups(student, select_critic=False, lr=float(args.lr), weight_decay=1e-4)
    opt_actor = torch.optim.AdamW(actor_groups, eps=1e-5)

    buf_obs = torch.empty((T, N_tot, V5_OBS_DIM), dtype=amp_dtype, device=device)
    buf_z = torch.zeros((T, N_tot, student.z_dim), dtype=amp_dtype, device=device) if student.z_dim > 0 else None
    buf_tmask = torch.empty((T, N_tot, V5_NUM_TYPES), dtype=torch.bool, device=device)
    buf_ptr_bits = torch.zeros((T, N_tot), dtype=torch.int32, device=device)
    buf_p12_bits = (
        torch.zeros((T, N_tot, 2), dtype=torch.int32, device=device)
        if bool(getattr(student, "legal_target_cond", False))
        else None
    )
    buf_cand_bits = torch.zeros((T, N_tot, 2), dtype=torch.int64, device=device)
    buf_mids = torch.empty((T, N_tot), dtype=torch.int64, device=device)
    buf_at = torch.empty((T, N_tot), dtype=torch.int64, device=device)
    buf_a1 = torch.zeros((T, N_tot), dtype=torch.int64, device=device)
    buf_is_macro = torch.zeros((T, N_tot), dtype=torch.bool, device=device)
    buf_macro_w = torch.ones((T, N_tot), dtype=torch.float32, device=device)
    buf_pres_w = torch.ones((T, N_tot), dtype=torch.float32, device=device)
    buf_tp_type = torch.zeros((T, N_tot, V5_NUM_TYPES), dtype=amp_dtype, device=device)
    buf_tp_ptr = torch.zeros((T, N_tot, 24), dtype=amp_dtype, device=device)
    buf_tp_cand = torch.zeros((T, N_tot, 128), dtype=amp_dtype, device=device)
    buf_done_cpu = np.zeros((T, N_tot), dtype=np.bool_)
    buf_awake_cpu = np.ones((T, N_tot), dtype=np.bool_)

    rew_tmp = np.empty((ne,), dtype=np.float32)
    done_tmp = np.empty((ne,), dtype=np.float32)
    rnd_tmp = np.empty((ne,), dtype=np.int32)
    win_tmp = np.empty((ne,), dtype=np.int32)
    ref_at_np = np.empty((ne,), dtype=np.int64)
    ref_a1_np = np.empty((ne,), dtype=np.int64)

    n_mbs = max(1, min(int(args.minibatches), N_tot))
    while n_mbs > 1 and (N_tot % n_mbs) != 0:
        n_mbs -= 1
    mb_envs = N_tot // n_mbs

    macro_min_round = int(getattr(args, "macro_min_round", 18))
    macro_max_round = int(getattr(args, "macro_max_round", 99))
    macro_active_only = bool(getattr(args, "macro_active_only", False))
    use_ready_bank = bool(getattr(args, "use_ready_bank", False)) or macro_active_only
    save_every_iters = int(getattr(args, "save_every_iters", 0))
    macro_boost = float(getattr(args, "macro_nonwait_boost", 3.0))
    preserve_kl_coef = float(getattr(args, "preserve_kl_coef", 1.0))
    stu_prob_start = float(getattr(args, "stu_prob_start", 0.0))
    stu_prob_end = float(getattr(args, "stu_prob_end", -1.0))
    if stu_prob_end < 0.0:
        stu_prob_end = float(args.stu_prob_max)
    boost_types_g = torch.tensor(MACRO_BOOST_ACTION_TYPES, dtype=torch.int64, device=device)

    ready_bank: Dict[str, Any] = {}
    if use_ready_bank and fork_snaps:
        tb0 = time.perf_counter()
        ready_bank = _build_ready_transition_bank(
            args.data_dir, macro_maps, fork_snaps,
            disable_reserve=disable_reserve, wait1_only=wait1_only,
            roll_steps=25, device=device, amp_dtype=amp_dtype,
        )
        print(
            f"[V5-DISTILL-DFAREF] Ready transition bank built in {time.perf_counter() - tb0:.1f}s | "
            f"counts={ready_bank.get('counts', {})}",
            flush=True,
        )
    bank_rng = np.random.default_rng(int(args.seed) + 99991)
    bank_batch_size = 64
    pres_long4_mid_set = {
        idx for idx, mp in enumerate(preserve_maps)
        if Path(mp).stem in ("vortex", "mondrian", "race_track", "marsh")
    }
    pres_long4_mids_g = (
        torch.tensor(sorted(pres_long4_mid_set), dtype=torch.int64, device=device)
        if pres_long4_mid_set
        else None
    )

    t0 = time.perf_counter()
    print(
        f"[V5-DISTILL-DFAREF] init={init_path.name} mode={student.tower_encoder_mode} msd={student.map_summary_dim} | "
        f"macro_maps={len(macro_maps)} preserve_maps={len(preserve_maps)} slots={n_slots}x{ne}={N_tot} | "
        f"macro_r>={macro_min_round} active_only={macro_active_only} rush_lock={rush_lock_round} boost={macro_boost} "
        f"pres_kl={preserve_kl_coef} ptr={args.ptr_coef} | stu_p={stu_prob_start:.2f}->{stu_prob_end:.2f} vf_coef=0.0 | out={args.out}",
        flush=True,
    )

    history: List[Dict[str, float]] = []

    for it in range(1, int(args.iters) + 1):
        frac = float(it - 1) / float(max(1, int(args.iters) - 1)) if int(args.iters) > 1 else 0.0
        stu_prob = stu_prob_start + frac * (stu_prob_end - stu_prob_start)
        _sync_bf16_copy(student, stu_inf)
        with torch.no_grad():
            stu_ok = stu_inf.encode_oracle_static_keys(cand_feats_inf)

        hs_init = torch.cat(hs_list, dim=1).clone()
        n_macro_steps = 0
        n_brf_labels = 0
        n_gz_labels = 0
        n_gz_upg_labels = 0
        n_ace_labels = 0
        rnd_sum = 0.0
        rnd_cnt = 0

        # ---- Dual-Regime Online DAgger Rollout ----
        with torch.no_grad():
            for step in range(T):
                for s_i, (is_macro_slot, _om) in enumerate(slot_specs):
                    sl = slice(s_i * ne, (s_i + 1) * ne)
                    o_priv = torch.from_numpy(obs_list[s_i]).view(torch.bfloat16).to(device, dtype=amp_dtype)
                    o_act = apply_sim2real_obs_mask(o_priv, s2r_inf)
                    tmask_g = torch.from_numpy(tm_list[s_i]).to(device)
                    if forbid_farm:
                        tmask_g[:, 4] = False
                        tmask_g[:, 21] = False
                    pmask_g = torch.from_numpy(pm_list[s_i].view(np.int32)).to(device)
                    cb_g = torch.from_numpy(cb_list[s_i].view(np.int64)).to(device)
                    mi_g = torch.from_numpy(mid_list[s_i]).to(device) + slot_map_offset[s_i]
                    ms_g = map_summaries_inf.index_select(0, mi_g) if map_summaries_inf is not None else None
                    aw_bool = aw_list[s_i] > 0
                    aw_g = torch.from_numpy(aw_bool).to(device)

                    if aw_bool.any():
                        rnd_sum += float(rnd_list[s_i][aw_bool].sum())
                        rnd_cnt += int(aw_bool.sum())

                    stu_out = _teacher_step_full_targets(
                        stu_inf, o_act, o_priv, tmask_g, pmask_g, cb_g, mi_g, aw_g,
                        hs_list[s_i], hcs_list[s_i], z_slot, stu_ok, cand_xy_g,
                        bit_masks_64, bit_masks_24, temp=1.0, amp_dtype=amp_dtype, map_summary=ms_g,
                    )
                    hs_list[s_i].copy_(stu_out["h"])
                    hcs_list[s_i].copy_(stu_out["hc"])

                    init_out = _teacher_step_full_targets(
                        init_inf, o_act, o_priv, tmask_g, pmask_g, cb_g, mi_g, aw_g,
                        hi_list[s_i], hci_list[s_i], z_slot, init_ok, cand_xy_g,
                        bit_masks_64, bit_masks_24, temp=float(args.temp), amp_dtype=amp_dtype, map_summary=ms_g,
                    )
                    hi_list[s_i].copy_(init_out["h"])
                    hci_list[s_i].copy_(init_out["hc"])

                    use_s = (torch.rand((ne,), device=device) < stu_prob) if stu_prob > 0.0 else None

                    if is_macro_slot:
                        envs[s_i].expert_dfa_ref_v5_labels_into(0, ref_at_np, ref_a1_np)
                        ref_at_g = torch.from_numpy(ref_at_np).to(device=device, dtype=torch.int64)
                        ref_a1_g = torch.from_numpy(ref_a1_np).to(device=device, dtype=torch.int64)
                        in_range = (ref_at_g >= 0) & (ref_at_g < V5_NUM_TYPES)
                        safe_at = ref_at_g.clamp(0, V5_NUM_TYPES - 1)
                        legal_t = in_range & tmask_g.gather(1, safe_at.unsqueeze(1)).squeeze(1)

                        is_ptr_r = (safe_at >= V5_PTR_TYPE_START) & (safe_at < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES)
                        verbs_r = (safe_at - V5_PTR_TYPE_START).clamp(0, V5_NUM_PTR_TYPES - 1)
                        pbits_r = pmask_g.gather(1, verbs_r.unsqueeze(1)).squeeze(1)
                        pmask_r = unpack_u32_bits_24(pbits_r, bit_masks_24)
                        safe_a1_p = ref_a1_g.clamp(0, 23)
                        legal_p = (~is_ptr_r) | ((ref_a1_g >= 0) & (ref_a1_g < 24) & pmask_r.gather(1, safe_a1_p.unsqueeze(1)).squeeze(1))

                        is_pl_r = (safe_at >= 3) & (safe_at <= 5)
                        slots_r = (safe_at - 3).clamp(0, 2)
                        cb_r = cb_g.gather(1, slots_r.view(-1, 1, 1).expand(-1, 1, 2)).squeeze(1)
                        cmask_r = unpack_u64_bits_128(cb_r, bit_masks_64)
                        safe_a1_c = ref_a1_g.clamp(0, 127)
                        legal_c = (~is_pl_r) | ((ref_a1_g >= 0) & (ref_a1_g < 128) & cmask_r.gather(1, safe_a1_c.unsqueeze(1)).squeeze(1))

                        is_r_macro = torch.from_numpy(
                            (rnd_list[s_i] >= macro_min_round) & (rnd_list[s_i] <= macro_max_round) & aw_bool
                        ).to(device)
                        macro_valid = is_r_macro & legal_t & legal_p & legal_c
                        macro_loss_mask = macro_valid & (safe_at != 8)
                        macro_row_w = torch.ones((ne,), dtype=torch.float32, device=device)
                        is_r19_all = torch.from_numpy(
                            (rnd_list[s_i] >= 19) & (rnd_list[s_i] <= macro_max_round) & aw_bool
                        ).to(device)
                        pres_row_w = torch.where(
                            is_r19_all,
                            torch.full((ne,), 0.25 if macro_active_only else 1.0, dtype=torch.float32, device=device),
                            torch.ones((ne,), dtype=torch.float32, device=device),
                        )

                        if macro_valid.any():
                            tw = o_priv[:, OWN_TOWERS_START:OWN_TOWERS_END].float().view(ne, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
                            tw_sel = tw.gather(1, safe_a1_p.view(ne, 1, 1).expand(ne, 1, TOWER_FEAT_DIM)).squeeze(1)
                            is_farm_t = tw_sel[:, 2] > 0.5
                            is_ace_t = tw_sel[:, 3] > 0.5
                            p1_t = torch.round(tw_sel[:, 6] * 4.0)
                            p2_t = torch.round(tw_sel[:, 7] * 4.0)
                            brf_m = macro_valid & (
                                ((safe_at == 6) & is_farm_t & (p1_t == 3.0))
                                | ((safe_at == 7) & is_farm_t & (p1_t == 4.0) & (p2_t < 2.0))
                            )
                            gz_upg_m = macro_valid & (safe_at == 7) & is_ace_t & (p2_t == 3.0)
                            gz_ab_m = macro_valid & (safe_at == 16) & is_ace_t & (p2_t == 4.0)
                            gz_m = gz_upg_m | gz_ab_m
                            tw_pres = tw[:, :, 0] > 0.5
                            n_own_farms = (tw_pres & (tw[:, :, 2] > 0.5)).sum(dim=1)
                            n_own_aces = (tw_pres & (tw[:, :, 3] > 0.5)).sum(dim=1)
                            is_r19 = torch.from_numpy((rnd_list[s_i] >= 19) & aw_bool).to(device)
                            is_r20 = torch.from_numpy((rnd_list[s_i] >= 20) & aw_bool).to(device)
                            is_le24 = torch.from_numpy((rnd_list[s_i] <= 24) & aw_bool).to(device)
                            ace_m = macro_valid & (safe_at == 5) & is_r20 & (n_own_aces < 2)
                            ace_prep_m = ace_m | (
                                macro_valid
                                & (((safe_at == 7) & is_ace_t & (p2_t < 3.0)) | ((safe_at == 6) & is_ace_t & (p1_t == 0.0)))
                            )
                            # Build up to 4 Republics (0-0 -> 1-0 -> 2-0 -> 3-0) during R18-R24 so income crosses $14k rapidly
                            farm_rep_m = macro_valid & (
                                ((safe_at == 6) & is_farm_t & (p1_t < 3.0))
                                | ((safe_at == 4) & is_le24 & (n_own_farms < 4))
                            )

                            # Surgical cash-saving Wait1 ONLY when R19+ calm (own_moab < 0.35) & saving for BRF/GZ
                            tw_f20 = tw_pres & (tw[:, :, 2] > 0.5) & (torch.round(tw[:, :, 6] * 4.0) == 2.0)
                            tw_f30 = tw_pres & (tw[:, :, 2] > 0.5) & (torch.round(tw[:, :, 6] * 4.0) == 3.0)
                            tw_a03 = tw_pres & (tw[:, :, 3] > 0.5) & (torch.round(tw[:, :, 7] * 4.0) == 3.0)
                            pm_upg1 = unpack_u32_bits_24(pmask_g[:, 0], bit_masks_24)
                            pm_upg2 = unpack_u32_bits_24(pmask_g[:, 1], bit_masks_24)
                            brf_leg_now = tmask_g[:, 6] & (tw_f30 & pm_upg1).any(dim=1)
                            gz_leg_now = tmask_g[:, 7] & (tw_a03 & pm_upg2).any(dim=1)
                            c_own = o_priv[:, 7].float()
                            own_moab = (
                                o_priv[:, 28:124].float().view(ne, 16, 6)[:, :, 5].sum(dim=1)
                                + o_priv[:, 802:898].float().view(ne, 16, 6)[:, :, 5].sum(dim=1)
                            )
                            save_wait_m = (
                                macro_valid
                                & is_r19
                                & (safe_at == 0)
                                & (own_moab < 0.35)
                                & (
                                    (tw_f30.any(dim=1) & (~brf_leg_now) & (c_own >= 0.620) & (c_own < 0.796))
                                    | (tw_a03.any(dim=1) & (~gz_leg_now) & (c_own >= 0.660) & (c_own < 0.805))
                                    | (tw_f20.any(dim=1) & (c_own >= 0.580) & (c_own < 0.675))
                                )
                            )

                            if macro_active_only:
                                macro_loss_mask = brf_m | gz_m | ace_prep_m | farm_rep_m | save_wait_m
                                macro_row_w = torch.where(
                                    brf_m | gz_upg_m,
                                    torch.full((ne,), macro_boost, dtype=torch.float32, device=device),
                                    torch.where(
                                        save_wait_m,
                                        torch.full((ne,), 1.5, dtype=torch.float32, device=device),
                                        torch.ones((ne,), dtype=torch.float32, device=device),
                                    ),
                                )
                            else:
                                is_b_row = (safe_at.unsqueeze(1) == boost_types_g.unsqueeze(0)).any(dim=1)
                                macro_row_w = torch.where(
                                    is_b_row,
                                    torch.full((ne,), macro_boost, dtype=torch.float32, device=device),
                                    torch.ones((ne,), dtype=torch.float32, device=device),
                                )

                            n_macro_steps += int(macro_loss_mask.sum().item())
                            n_brf_labels += int(brf_m.sum().item())
                            n_gz_labels += int(gz_m.sum().item())
                            n_gz_upg_labels += int(gz_upg_m.sum().item())
                            n_ace_labels += int(ace_m.sum().item())

                        # Pilot rollout with full DfaRef on R18+ macro slots so games reach BRF/ODS/GZ;
                        # store training labels using macro_loss_mask so Wait1/Dart/Send stay KL-preserved!
                        rollout_tea_at = torch.where(macro_valid, safe_at, init_out["at"])
                        rollout_tea_a1 = torch.where(macro_valid, ref_a1_g, init_out["arg1"])
                        tea_at = torch.where(macro_loss_mask, safe_at, init_out["at"])
                        tea_a1 = torch.where(macro_loss_mask, ref_a1_g, init_out["arg1"])
                        ptr_bits_store = torch.where(
                            macro_loss_mask,
                            torch.where(is_ptr_r, pbits_r, torch.zeros_like(pbits_r)),
                            init_out["ptr_bits_sel"],
                        )
                        cand_bits_store = torch.where(
                            macro_loss_mask.unsqueeze(1),
                            torch.where(is_pl_r.unsqueeze(1), cb_r, torch.zeros_like(cb_r)),
                            init_out["cand_bits_sel"],
                        )
                    else:
                        macro_loss_mask = torch.zeros((ne,), dtype=torch.bool, device=device)
                        macro_row_w = torch.ones((ne,), dtype=torch.float32, device=device)
                        if pres_long4_mids_g is not None and macro_max_round < 99:
                            # Remove R18-R25 KL tug-of-war on the 4 long endurance maps ONLY;
                            # keep 100% KL on Offside, all 19 short/mid maps, R1-R17, and R26+ ZOMG combat!
                            local_mid_g = torch.from_numpy(mid_list[s_i]).to(device)
                            is_long4_p = (local_mid_g.unsqueeze(1) == pres_long4_mids_g.unsqueeze(0)).any(dim=1)
                            is_win_p = torch.from_numpy(
                                (rnd_list[s_i] >= macro_min_round) & (rnd_list[s_i] <= macro_max_round) & aw_bool
                            ).to(device)
                            pres_row_w = torch.where(
                                is_long4_p & is_win_p,
                                torch.zeros((ne,), dtype=torch.float32, device=device),
                                torch.ones((ne,), dtype=torch.float32, device=device),
                            )
                        elif macro_active_only:
                            is_r19_p = torch.from_numpy((rnd_list[s_i] >= 19) & aw_bool).to(device)
                            pres_row_w = torch.where(
                                is_r19_p,
                                torch.full((ne,), 0.35, dtype=torch.float32, device=device),
                                torch.ones((ne,), dtype=torch.float32, device=device),
                            )
                        else:
                            pres_row_w = torch.ones((ne,), dtype=torch.float32, device=device)
                        rollout_tea_at = init_out["at"]
                        rollout_tea_a1 = init_out["arg1"]
                        tea_at = init_out["at"]
                        tea_a1 = init_out["arg1"]
                        ptr_bits_store = init_out["ptr_bits_sel"]
                        cand_bits_store = init_out["cand_bits_sel"]

                    if use_s is not None:
                        exec_at = torch.where(use_s, stu_out["at"], rollout_tea_at)
                        exec_a1 = torch.where(use_s, stu_out["arg1"], rollout_tea_a1)
                    else:
                        exec_at = rollout_tea_at
                        exec_a1 = rollout_tea_a1

                    buf_obs[step, sl].copy_(o_priv)
                    if buf_z is not None and z_slot is not None:
                        buf_z[step, sl].copy_(z_slot)
                    buf_tmask[step, sl].copy_(tmask_g)
                    buf_ptr_bits[step, sl].copy_(ptr_bits_store)
                    if buf_p12_bits is not None:
                        buf_p12_bits[step, sl].copy_(pmask_g[:, :2])
                    buf_cand_bits[step, sl].copy_(cand_bits_store)
                    buf_mids[step, sl].copy_(mi_g)
                    buf_at[step, sl].copy_(tea_at)
                    buf_a1[step, sl].copy_(tea_a1)
                    buf_is_macro[step, sl].copy_(macro_loss_mask)
                    buf_macro_w[step, sl].copy_(macro_row_w)
                    buf_pres_w[step, sl].copy_(pres_row_w)
                    buf_tp_type[step, sl].copy_(init_out["t_probs_type"].to(amp_dtype))
                    buf_tp_ptr[step, sl].copy_(init_out["t_probs_ptr"].to(amp_dtype))
                    buf_tp_cand[step, sl].copy_(init_out["t_probs_cand"].to(amp_dtype))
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
                    rnd_list[s_i][:] = rnd_tmp
                    d_m = done_tmp > 0.5
                    buf_done_cpu[step, sl] = d_m
                    if d_m.any():
                        d_g = torch.from_numpy(d_m).to(device)
                        hi_list[s_i][:, d_g, :] = 0.0
                        hci_list[s_i][:, d_g, :] = 0.0
                        hs_list[s_i][:, d_g, :] = 0.0
                        hcs_list[s_i][:, d_g, :] = 0.0
                        for di in np.flatnonzero(d_m):
                            rnd_list[s_i][di] = envs[s_i].snapshot_env_round(int(di))

        # ---- Dual-Regime Awake-Only PackedSequence Update (Macro CE + Init KL Preservation, vf_coef=0) ----
        obs_flat = buf_obs.view(-1, V5_OBS_DIM)
        z_flat = buf_z.view(-1, student.z_dim) if buf_z is not None else None
        tm_flat = buf_tmask.view(-1, V5_NUM_TYPES)
        ptrb_flat = buf_ptr_bits.view(-1)
        p12_flat = buf_p12_bits.view(-1, 2) if buf_p12_bits is not None else None
        candb_flat = buf_cand_bits.view(-1, 2)
        mi_flat = buf_mids.view(-1)
        at_flat = buf_at.view(-1)
        a1_flat = buf_a1.view(-1)
        is_m_flat = buf_is_macro.view(-1)
        mw_flat = buf_macro_w.view(-1)
        pw_flat = buf_pres_w.view(-1)
        tpt_flat = buf_tp_type.view(-1, V5_NUM_TYPES)
        tpp_flat = buf_tp_ptr.view(-1, 24)
        tpc_flat = buf_tp_cand.view(-1, 128)

        student.train()
        ce_m_sum = kl_p_sum = 0.0
        n_ce_mbs = n_kl_mbs = 0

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
                    obs_p_act = apply_sim2real_obs_mask(obs_p_priv.float(), s2r_f32)
                    z_p_in = z_p.float() if z_p is not None else None

                ms_p = (
                    (map_summaries_inf if use_cuda else map_summaries_f32).index_select(0, mi_flat.index_select(0, f_idx))
                    if student.map_summary_dim > 0
                    else None
                )
                h_in = torch.zeros((1, n_seg, student.gru_dim), dtype=amp_dtype, device=device)
                if isrc_t is not None and idst_t is not None:
                    h_in[0].index_copy_(0, idst_t, hs_init[0].index_select(0, isrc_t))

                opt_actor.zero_grad(set_to_none=True)
                p12_p = p12_flat.index_select(0, f_idx) if p12_flat is not None else None
                t_logits, h_out = student.forward_actor_packed(
                    obs_p_act, bs_cpu, h_in if use_cuda else h_in.float(),
                    z_packed=z_p_in, use_bf16=use_cuda, map_summary=ms_p, ptr_mask=p12_p,
                )

                tm_p = tm_flat.index_select(0, f_idx)
                at_p = at_flat.index_select(0, f_idx)
                a1_p = a1_flat.index_select(0, f_idx)
                is_m = is_m_flat.index_select(0, f_idx)
                m_loc = torch.nonzero(is_m, as_tuple=False).squeeze(-1)
                p_loc = torch.nonzero(~is_m, as_tuple=False).squeeze(-1)

                need_pl = bool(((at_p >= 3) & (at_p <= 5)).any().item())
                o_static = None
                if need_pl:
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                        o_static = student.encode_oracle_static_keys(cand_feats_inf if use_cuda else cand_feats_f32)

                ce_macro = torch.zeros((), dtype=torch.float32, device=device)
                if m_loc.numel() > 0:
                    at_m = at_p.index_select(0, m_loc)
                    ce_tok = _masked_ce_per_row(
                        t_logits.index_select(0, m_loc), at_m, tm_p.index_select(0, m_loc)
                    )
                    # Macro pointer CE
                    mp_sub = torch.nonzero(
                        (at_m >= V5_PTR_TYPE_START) & (at_m < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES),
                        as_tuple=False,
                    ).squeeze(-1)
                    if mp_sub.numel() > 0:
                        mp_loc = m_loc.index_select(0, mp_sub)
                        f_mp = f_idx.index_select(0, mp_loc)
                        verbs = at_p.index_select(0, mp_loc) - V5_PTR_TYPE_START
                        p_mask = unpack_u32_bits_24(ptrb_flat.index_select(0, f_mp), bit_masks_24)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                            p_logits = student.tower_ptr_logits(
                                h_out.index_select(0, mp_loc), obs_p_act.index_select(0, mp_loc), verbs
                            )
                        ce_p = _masked_ce_per_row(p_logits, a1_p.index_select(0, mp_loc), p_mask)
                        ce_tok = ce_tok.index_add(0, mp_sub, float(args.ptr_coef) * ce_p)
                    # Macro placement CE
                    ml_sub = torch.nonzero((at_m >= 3) & (at_m <= 5), as_tuple=False).squeeze(-1)
                    if ml_sub.numel() > 0 and o_static is not None:
                        ml_loc = m_loc.index_select(0, ml_sub)
                        f_ml = f_idx.index_select(0, ml_loc)
                        slots = at_p.index_select(0, ml_loc) - 3
                        mids_s = mi_flat.index_select(0, f_ml)
                        cmask = unpack_u64_bits_128(candb_flat.index_select(0, f_ml), bit_masks_64)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                            o_logits = student.oracle_place_logits(
                                h_out.index_select(0, ml_loc), obs_p_act.index_select(0, ml_loc),
                                slots, mids_s, o_static, cand_xy_g,
                            )
                        ce_c = _masked_ce_per_row(o_logits, a1_p.index_select(0, ml_loc), cmask)
                        ce_tok = ce_tok.index_add(0, ml_sub, float(args.cand_coef) * ce_c)

                    w_m = mw_flat.index_select(0, f_idx.index_select(0, m_loc))
                    ce_macro = (ce_tok * w_m).sum() / w_m.sum().clamp_min(1.0)
                    ce_m_sum += float(ce_macro.item())
                    n_ce_mbs += 1

                kl_preserve = torch.zeros((), dtype=torch.float32, device=device)
                if p_loc.numel() > 0 and preserve_kl_coef > 0.0:
                    f_pr = f_idx.index_select(0, p_loc)
                    w_pr = pw_flat.index_select(0, f_pr)
                    kl_t_vec = _masked_kl_forward(
                        t_logits.index_select(0, p_loc),
                        tpt_flat.index_select(0, f_pr),
                        tm_p.index_select(0, p_loc),
                    )
                    kl_t = (kl_t_vec * w_pr).sum() / w_pr.sum().clamp_min(1.0)
                    at_pr = at_p.index_select(0, p_loc)
                    kl_ptr = torch.zeros((), dtype=torch.float32, device=device)
                    pp_sub = torch.nonzero(
                        (at_pr >= V5_PTR_TYPE_START) & (at_pr < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES),
                        as_tuple=False,
                    ).squeeze(-1)
                    if pp_sub.numel() > 0:
                        pp_loc = p_loc.index_select(0, pp_sub)
                        f_pp = f_idx.index_select(0, pp_loc)
                        verbs = at_p.index_select(0, pp_loc) - V5_PTR_TYPE_START
                        p_mask = unpack_u32_bits_24(ptrb_flat.index_select(0, f_pp), bit_masks_24)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                            p_logits = student.tower_ptr_logits(
                                h_out.index_select(0, pp_loc), obs_p_act.index_select(0, pp_loc), verbs
                            )
                        kl_ptr = _masked_kl_forward(p_logits, tpp_flat.index_select(0, f_pp), p_mask).mean()
                    kl_cand = torch.zeros((), dtype=torch.float32, device=device)
                    pl_sub = torch.nonzero((at_pr >= 3) & (at_pr <= 5), as_tuple=False).squeeze(-1)
                    if pl_sub.numel() > 0 and o_static is not None:
                        pl_loc = p_loc.index_select(0, pl_sub)
                        f_pl = f_idx.index_select(0, pl_loc)
                        slots = at_p.index_select(0, pl_loc) - 3
                        mids_s = mi_flat.index_select(0, f_pl)
                        cmask = unpack_u64_bits_128(candb_flat.index_select(0, f_pl), bit_masks_64)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                            o_logits = student.oracle_place_logits(
                                h_out.index_select(0, pl_loc), obs_p_act.index_select(0, pl_loc),
                                slots, mids_s, o_static, cand_xy_g,
                            )
                        kl_cand = _masked_kl_forward(o_logits, tpc_flat.index_select(0, f_pl), cmask).mean()
                    kl_preserve = kl_t + float(args.ptr_coef) * kl_ptr + float(args.cand_coef) * kl_cand
                    kl_p_sum += float(kl_preserve.item())
                    n_kl_mbs += 1

                ce_bank = torch.zeros((), dtype=torch.float32, device=device)
                if ready_bank:
                    b_idxs: List[np.ndarray] = []
                    for c_nm, c_frac in READY_BANK_CATS:
                        pool_c = ready_bank["cat_indices"].get(c_nm)
                        if pool_c is not None and pool_c.size > 0:
                            k_c = max(2, int(round(bank_batch_size * c_frac)))
                            b_idxs.append(pool_c[bank_rng.integers(0, pool_c.size, size=k_c)])
                    if b_idxs:
                        bi_t = torch.from_numpy(np.concatenate(b_idxs, axis=0)).to(device)
                        nb = int(bi_t.numel())
                        b_priv = ready_bank["obs"].index_select(0, bi_t)
                        b_act = apply_sim2real_obs_mask(b_priv, s2r_inf) if use_cuda else apply_sim2real_obs_mask(b_priv.float(), s2r_f32)
                        b_tm = ready_bank["tmask"].index_select(0, bi_t)
                        b_at = ready_bank["at"].index_select(0, bi_t)
                        b_a1 = ready_bank["a1"].index_select(0, bi_t)
                        b_mids = ready_bank["mids"].index_select(0, bi_t)
                        b_ms = (
                            (map_summaries_inf if use_cuda else map_summaries_f32).index_select(0, b_mids)
                            if student.map_summary_dim > 0
                            else None
                        )
                        b_z = (
                            make_strategy_z_tensor(z_role, nb, student.z_dim, device, dtype=(amp_dtype if use_cuda else torch.float32))
                            if student.z_dim > 0
                            else None
                        )
                        b_h0 = student.init_hidden(nb, device, dtype=(amp_dtype if use_cuda else torch.float32))
                        b_p12 = (
                            ready_bank["p12_bits"].index_select(0, bi_t)
                            if (bool(getattr(student, "legal_target_cond", False)) and "p12_bits" in ready_bank)
                            else None
                        )
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                            bt_logits, _, bh_new = student.forward_actor_step(
                                b_act, b_h0, z=b_z, map_summary=b_ms, ptr_mask=b_p12
                            )
                        bh_use = bh_new.squeeze(0)
                        b_ce = _masked_ce_per_row(bt_logits, b_at, b_tm)
                        bp_sub = torch.nonzero(
                            (b_at >= V5_PTR_TYPE_START) & (b_at < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES),
                            as_tuple=False,
                        ).squeeze(-1)
                        if bp_sub.numel() > 0:
                            b_verbs = b_at.index_select(0, bp_sub) - V5_PTR_TYPE_START
                            b_pmask = unpack_u32_bits_24(ready_bank["ptr_bits"].index_select(0, bi_t.index_select(0, bp_sub)), bit_masks_24)
                            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                                bp_logits = student.tower_ptr_logits(bh_use.index_select(0, bp_sub), b_act.index_select(0, bp_sub), b_verbs)
                            b_ce = b_ce.index_add(0, bp_sub, float(args.ptr_coef) * _masked_ce_per_row(bp_logits, b_a1.index_select(0, bp_sub), b_pmask))
                        bl_sub = torch.nonzero((b_at >= 3) & (b_at <= 5), as_tuple=False).squeeze(-1)
                        if bl_sub.numel() > 0:
                            if o_static is None:
                                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                                    o_static = student.encode_oracle_static_keys(cand_feats_inf if use_cuda else cand_feats_f32)
                            b_slots = b_at.index_select(0, bl_sub) - 3
                            b_cmask = unpack_u64_bits_128(ready_bank["cand_bits"].index_select(0, bi_t.index_select(0, bl_sub)), bit_masks_64)
                            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                                bo_logits = student.oracle_place_logits(
                                    bh_use.index_select(0, bl_sub), b_act.index_select(0, bl_sub),
                                    b_slots, b_mids.index_select(0, bl_sub), o_static, cand_xy_g,
                                )
                            b_ce = b_ce.index_add(0, bl_sub, float(args.cand_coef) * _masked_ce_per_row(bo_logits, b_a1.index_select(0, bl_sub), b_cmask))
                        ce_bank = b_ce.mean()
                        if m_loc.numel() == 0:
                            ce_m_sum += float(ce_bank.item())
                            n_ce_mbs += 1

                if ready_bank and m_loc.numel() > 0:
                    if macro_active_only:
                        loss = 0.5 * ce_macro + 0.5 * ce_bank + preserve_kl_coef * kl_preserve
                    else:
                        loss = ce_macro + 0.40 * ce_bank + preserve_kl_coef * kl_preserve
                elif ready_bank:
                    loss = ce_bank + preserve_kl_coef * kl_preserve
                else:
                    loss = ce_macro + preserve_kl_coef * kl_preserve
                if loss.requires_grad:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor_params, float(args.max_grad_norm))
                    opt_actor.step()

        ce_avg = (ce_m_sum / n_ce_mbs) if n_ce_mbs > 0 else 0.0
        kl_avg = (kl_p_sum / n_kl_mbs) if n_kl_mbs > 0 else 0.0
        avg_rnd = (rnd_sum / max(rnd_cnt, 1))
        rec = {
            "iter": it,
            "stu_prob": round(stu_prob, 3),
            "ce_macro": ce_avg,
            "kl_preserve": kl_avg,
            "total_loss": ce_avg + preserve_kl_coef * kl_avg,
            "n_macro_steps": int(n_macro_steps),
            "n_brf_labels": int(n_brf_labels),
            "n_gz_labels": int(n_gz_labels),
            "n_gz_upg_labels": int(n_gz_upg_labels),
            "n_ace_labels": int(n_ace_labels),
            "avg_round": round(avg_rnd, 2),
        }
        history.append(rec)
        if it == 1 or it % max(1, int(args.log_every)) == 0 or it == int(args.iters):
            el = time.perf_counter() - t0
            print(
                f"[V5-DISTILL-DFAREF {it:3d}/{args.iters}] ({el:5.1f}s) stu_p={stu_prob:.2f} | "
                f"ce_macro={ce_avg:.4f} kl_preserve={kl_avg:.4f} | "
                f"macro_steps={n_macro_steps} brf={n_brf_labels} gz={n_gz_labels}(upg={n_gz_upg_labels}) ace={n_ace_labels} | "
                f"avg_round={avg_rnd:.2f}",
                flush=True,
            )
        if save_every_iters > 0 and (it % save_every_iters == 0) and it < int(args.iters):
            out_p = Path(args.out)
            snap_out = out_p.with_name(f"{out_p.stem}_it{it}{out_p.suffix}")
            save_v5_checkpoint(
                str(snap_out), student, opt_actor, None,
                int(init_ck.get("update", 0)), int(init_ck.get("total_steps", 0)), sim_hash_val,
                extra={
                    "tag": f"{args.tag or 'v5_dfa_ref_macro_seed'}_it{it}",
                    "sim2real": bool(args.sim2real), "forbid_farm": forbid_farm,
                    "disable_reserve": disable_reserve, "wait1_only": wait1_only,
                    "strategy_z": z_role, "dfa_ref_teacher": True,
                    "macro_min_round": macro_min_round, "macro_max_round": macro_max_round,
                    "macro_map_paths": macro_maps, "preserve_map_paths": preserve_maps,
                    "distill_iters": int(it),
                },
            )

    save_v5_checkpoint(
        str(args.out),
        student,
        opt_actor,
        None,
        int(init_ck.get("update", 0)),
        int(init_ck.get("total_steps", 0)),
        sim_hash_val,
        extra={
            "tag": args.tag or "v5_dfa_ref_macro_seed",
            "sim2real": bool(args.sim2real),
            "forbid_farm": forbid_farm,
            "disable_reserve": disable_reserve,
            "wait1_only": wait1_only,
            "strategy_z": z_role,
            "dfa_ref_teacher": True,
            "macro_min_round": macro_min_round,
            "macro_map_paths": macro_maps,
            "preserve_map_paths": preserve_maps,
            "distill_iters": int(args.iters),
        },
    )
    print(f"[V5-DISTILL-DFAREF DONE] Saved -> {args.out} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return {"out": str(args.out), "history": history, "sim_hash": sim_hash_val}


def run_v5_distill(args: argparse.Namespace) -> Dict[str, Any]:
    """Runs online multi-teacher strategy-conditioned DAgger-KL distillation for V5 `oracle_ptr`."""
    if bool(getattr(args, "dfa_ref_teacher", False)):
        return _run_dfa_ref_distill(args)

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    device = torch.device("cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    use_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_cuda else torch.float32
    map_paths = _resolve_map_list(args.map_paths, args.data_dir)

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

    # Build FP32 student + BF16 rollout mirror (preserving decoupled_v1 + map_summary_dim)
    init_path = Path(args.init_from) if args.init_from else teacher_specs[0][1]
    student, init_ck = _load_student_with_overrides(
        init_path, args, device, expected_sim_hash, allow_hash_mismatch
    )
    stu_inf = _build_policy_mirror(student, device, amp_dtype)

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

    wait1_only = bool(getattr(args, "wait1_only", True)) and (not bool(getattr(args, "enable_multi_wait", False)))
    envs = []
    for s_idx, (t_i, _, om) in enumerate(slot_specs):
        e = btdb_env.VecOffsideEnv(
            args.data_dir, ne, int(args.frame_skip), int(args.max_ticks), om,
            0.0, False, map_paths, 0, True, False, int(args.seed) + s_idx * 1009,
        )
        t_dr = bool(teachers[t_i][2].get("disable_reserve", disable_reserve))
        e.set_disable_reserve(disable_reserve or t_dr)
        if hasattr(e, "set_wait1_only"):
            e.set_wait1_only(wait1_only)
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
    need_ms = (student.map_summary_dim > 0) or any(tm.map_summary_dim > 0 for (_, tm, _, _) in teachers)
    map_summaries_f32 = (
        build_cand_map_summary(cand_feats_f32).to(device, dtype=torch.float32) if need_ms else None
    )
    map_summaries_inf = map_summaries_f32.to(dtype=amp_dtype) if map_summaries_f32 is not None else None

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
    buf_p12_bits = (
        torch.zeros((T, N_tot, 2), dtype=torch.int32, device=device)
        if bool(getattr(student, "legal_target_cond", False))
        else None
    )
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
                    ms_g = map_summaries_inf.index_select(0, mi_g) if map_summaries_inf is not None else None
                    aw_bool = aw_list[s_i] > 0
                    aw_g = torch.from_numpy(aw_bool).to(device)

                    # Student step (keeps student GRU hidden state synchronized + proposes DAgger actions)
                    stu_out = _teacher_step_full_targets(
                        stu_inf, o_act, o_priv, tmask_g, pmask_g, cb_g, mi_g, aw_g,
                        hs_list[s_i], hcs_list[s_i], z_stu_slot[s_i], stu_ok, cand_xy_g,
                        bit_masks_64, bit_masks_24, temp=1.0, amp_dtype=amp_dtype, map_summary=ms_g,
                    )
                    hs_list[s_i].copy_(stu_out["h"])
                    hcs_list[s_i].copy_(stu_out["hc"])

                    # Teacher step (exact target distributions across type, ptr, cand, and BCE value!)
                    use_s_mask = (torch.rand((ne,), device=device) < stu_prob) if stu_prob > 0.0 else None
                    tea_out = _teacher_step_full_targets(
                        tm_pol, o_act, o_priv, tmask_g, pmask_g, cb_g, mi_g, aw_g,
                        ht_list[s_i], hct_list[s_i], z_tea_slot[s_i], teacher_ok[t_i], cand_xy_g,
                        bit_masks_64, bit_masks_24, temp=float(args.temp), amp_dtype=amp_dtype, map_summary=ms_g,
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
                    if buf_p12_bits is not None:
                        buf_p12_bits[step, sl].copy_(pmask_g[:, :2])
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
        p12_flat = buf_p12_bits.view(-1, 2) if buf_p12_bits is not None else None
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
                ms_p = (
                    (map_summaries_inf if use_cuda else map_summaries_f32).index_select(0, mi_flat.index_select(0, f_idx))
                    if student.map_summary_dim > 0
                    else None
                )

                p12_p = p12_flat.index_select(0, f_idx) if p12_flat is not None else None
                t_logits, h_out = student.forward_actor_packed(
                    obs_p_act, bs_cpu, h_in if use_cuda else h_in.float(),
                    z_packed=z_p_in, use_bf16=use_cuda, map_summary=ms_p, ptr_mask=p12_p,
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
                    map_summary=ms_p,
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
    p.add_argument("--stu-prob-start", type=float, default=0.0)
    p.add_argument("--stu-prob-end", type=float, default=-1.0)
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--teacher-z-mode", choices=("role", "zero"), default="role")
    p.add_argument("--strategy-z", choices=("uncond", "rush", "farm", "macro", "zero"), default="zero")
    p.add_argument("--tower-encoder-mode", default="", help="Optional override ('' = infer from student checkpoint)")
    p.add_argument("--decoupled-ptr-query", action="store_true", default=False, help="Enable Cycle-7 decoupled per-tower-type pointer queries")
    p.add_argument("--legal-target-cond", action="store_true", default=False, help="Enable Cycle-7 Head-1 legal-target-type conditioning residual")
    p.add_argument("--map-summary-dim", type=int, default=-1, help="Optional override (-1 = infer from student checkpoint)")
    # Dual-Regime R18+ Macro Warm-Seed (--dfa-ref-teacher)
    p.add_argument("--dfa-ref-teacher", action="store_true", default=False, help="Enable dual-regime R18+ DfaReferenceBot macro warm-seed")
    p.add_argument("--macro-map-paths", nargs="+", default=[], help="Macro map slugs/paths for --dfa-ref-teacher")
    p.add_argument("--preserve-map-paths", nargs="+", default=[], help="Optional 24-map preservation slots (50/50 split)")
    p.add_argument("--macro-min-round", type=int, default=18, help="Min round inclusive to apply DfaReferenceBot CE loss")
    p.add_argument("--macro-max-round", type=int, default=99, help="Max round inclusive to apply DfaReferenceBot CE loss (R>max uses KL preservation)")
    p.add_argument("--macro-active-only", action="store_true", default=False, help="Apply DfaRef CE ONLY on genuine BRF/Ace/GZ macro transitions; KL-preserve Wait1/Dart/Send")
    p.add_argument("--use-ready-bank", action="store_true", default=False, help="Augment macro CE with a balanced cash-ready BRF/GZ transition bank from --fork-archive")
    p.add_argument("--save-every-iters", type=int, default=0, help="Optional intermediate checkpoint interval in iters")
    p.add_argument("--macro-nonwait-boost", type=float, default=3.0, help="Upweight PlaceFarm/PlaceAce/UpgradeP1/UpgradeP2/Ability CE")
    p.add_argument("--rush-lock-round", type=int, default=25, help="Bot rush-lock unlock round on macro envs (0=off)")
    p.add_argument("--fork-archive", default="", help="Optional .btdbarch replay-fork archive for macro envs")
    p.add_argument("--fork-prob", type=float, default=0.50, help="Fork probability on macro envs when --fork-archive is set")
    p.add_argument("--fork-match-map", action="store_true", default=False, help="Enforce strict map_slug matching on macro forks")
    p.add_argument("--preserve-kl-coef", type=float, default=1.0, help="Forward KL(pi_init || pi_student) preservation weight")
    p.add_argument("--sim2real", action="store_true", default=True)
    p.add_argument("--forbid-farm", action="store_true")
    p.add_argument("--wait1-only", action="store_true", default=True)
    p.add_argument("--enable-multi-wait", action="store_true")
    p.add_argument("--disable-reserve", action="store_true", default=True)
    p.add_argument("--enable-reserve", action="store_true")
    p.add_argument("--allow-hash-mismatch", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--log-every", type=int, default=5)
    return p.parse_args(argv)


if __name__ == "__main__":
    run_v5_distill(parse_args())
