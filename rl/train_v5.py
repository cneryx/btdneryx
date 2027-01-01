"""
Step 1B — V5 Pure-RL Semi-MDP Trainer (`rl/train_v5.py`).

Targets the btdb_env V5 Semi-MDP API:
  - 1030-dim V5 observation (`994` V4 + `10` private Purchase Intent + `26` symmetric combat tail)
  - Optional `z_dim=4` strategy latent code concatenated to actor & critic inputs (zeros in Step 1)
  - 51 factorized action types:
      0..=2   : Interruptible Wait(1, 4, 12) (`gamma^{dt}` Semi-MDP)
      3..=5   : PlaceDart / PlaceFarm / PlaceAce
      6..=19  : 14 Pointer-Targeted Verbs across stable 24-slot tower table
      20..=23 : ReservePlace(Dart/Farm/Ace) + CancelReserve
      24..=27 : TowerBoost, BloonBoost, Spikes(Goal/Mid)
      28..=50 : 23 Bloon Sends
  - Separate Privileged GRU Critic (unmasked `obs_priv`, BCE win-prob with neutral-baseline `gamma^{dt}`)
  - Dual Placement Heads (`--spatial-arch {oracle_ptr, resunet_micro}`):
      * `oracle_ptr`    (Option A): 128 micro-aware oracle candidates + Fourier + live GPU tower proximity
      * `resunet_micro` (Option B): 3-scale 40x30 ResUNet (32ch: 11 map + 16 Fourier + 4 live towers + 1 legality)
                                    with FiLM(h, tower_emb) + 4x4 micro head (`get_v5_micro_bits_into`)
  - Simultaneous K_sim-slot PFSP (default K_sim=4) + persistent `--cycle-updates` league support, sync PPO with per-MB KL early stop.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import time
import warnings
from collections import deque
from pathlib import Path
from typing import Any, Collection, Dict, List, Mapping, Optional, Sequence, Tuple, Union

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import PackedSequence

import btdb_env
from rl.cand_map_summary import (
    CAND_MAP_SUMMARY_DIM,
    CandMapSummaryResidual,
    adapt_state_dict_for_cand_map_summary,
    build_cand_map_summary,
    load_cand_map_summary_state_strict_compat,
)
from rl.decoupled_tower_encoder import (
    DecoupledTowerKeyHead,
    FarmEconLutBuffers,
    FarmIncomeResidual,
    PerTypeTowerPoolResidual,
    TOWERS_TOTAL_DIM,
    VALID_TOWER_ENCODER_MODES,
    copy_decoupled_tower_features_into,
    expand_flat_to_decoupled_v1_state_dict,
    extract_decoupled_tower_features,
    extract_decoupled_tower_features_dual,
    fused_decoupled_trunk_forward,
    index_select_own_tower_features,
    infer_tower_encoder_mode,
    lift_ace_p2_ptr_crater_init,
    load_decoupled_from_flat_strict_compat,
    reset_critic_farm_inc_res_only,
    reset_critic_farm_residuals_init,
    slice_decoupled_tower_features,
)
from rl.map_partitions import assert_zero_leakage

V5_BASE_OBS_DIM = int(getattr(btdb_env, "V5_BASE_OBS_DIM", 1030))
V5_OBS_DIM = int(btdb_env.V5_OBS_DIM)                             # 1102
V5_EXTRA_LEAD_FRAC_START = int(getattr(btdb_env, "V5_EXTRA_LEAD_FRAC_START", 1030))
V5_EXTRA_ECON_START = int(getattr(btdb_env, "V5_EXTRA_ECON_START", 1094))
OBS_EXTRA_LEAD_FRAC_DIM = int(getattr(btdb_env, "OBS_EXTRA_LEAD_FRAC_DIM", 64))
OBS_EXTRA_ECON_DIM = int(getattr(btdb_env, "OBS_EXTRA_ECON_DIM", 8))
OBS_EXTRA_DIM = int(getattr(btdb_env, "OBS_EXTRA_DIM", 72))
V5_NUM_TYPES = int(btdb_env.V5_NUM_TYPES)                         # 51
V5_PTR_TYPE_START = int(btdb_env.V5_PTR_TYPE_START)               # 6
V5_NUM_PTR_TYPES = int(btdb_env.V5_NUM_PTR_TYPES)                 # 14
V5_PLACE_TYPES = tuple(int(x) for x in btdb_env.V5_PLACE_TYPES)   # (3, 4, 5)
V5_ORACLE_FEAT_DIM = int(btdb_env.V5_ORACLE_FEAT_DIM)             # 17
V5_ORACLE_K_DEFAULT = int(btdb_env.V5_ORACLE_K_DEFAULT)           # 128
V5_MICRO_CELLS = int(btdb_env.V5_MICRO_CELLS)                     # 16
V5_PRIV_INTENT_OFFSET = int(btdb_env.V5_PRIV_INTENT_OFFSET)       # 994
V5_PRIV_INTENT_DIM = int(btdb_env.V5_PRIV_INTENT_DIM)             # 10
V5_COMBAT_TAIL_OFFSET = int(btdb_env.V5_COMBAT_TAIL_OFFSET)       # 1004
V5_COMBAT_PLAYER_DIM = int(btdb_env.V5_COMBAT_PLAYER_DIM)         # 13
V5_P1_COMPACT_DIM = int(btdb_env.V5_P1_COMPACT_DIM)               # 46
V5_ACTION_NAMES: Tuple[str, ...] = tuple(str(x) for x in btdb_env.V5_ACTION_NAMES)
V5_MASK_VERSION: str = str(getattr(btdb_env, "V5_MASK_VERSION", "unknown"))

OBS_GLOBAL_DIM = int(getattr(btdb_env, "GLOBAL_FEAT_DIM", 28))
BLOON_HIST_DIM = int(getattr(btdb_env, "BLOON_HIST_DIM", 96))
PLAYER_TOWERS_DIM = int(getattr(btdb_env, "PLAYER_TOWERS_DIM", 288))
V4_BASE_OBS_DIM = int(getattr(btdb_env, "V4_BASE_OBS_DIM", 994))
V4_OBS_DIM = int(btdb_env.V4_OBS_DIM)                             # 1066
V4_SENT_HIST_OFFSET = int(getattr(btdb_env, "V4_SENT_HIST_OFFSET", 802))

SPATIAL_CELLS = int(btdb_env.SPATIAL_CELLS)                       # 1200
SPATIAL_W = int(getattr(btdb_env, "SPATIAL_W", 30))
SPATIAL_H = int(getattr(btdb_env, "SPATIAL_H", 40))
SPATIAL_WORDS = int(btdb_env.SPATIAL_WORDS)                       # 19
SPATIAL_FEAT_DIM = int(btdb_env.SPATIAL_FEAT_DIM)                 # 11

MAP_W_PX = 480.0
MAP_H_PX = 640.0
OWN_TOWERS_START = 220
OWN_TOWERS_END = 508
NUM_TOWER_SLOTS = 24
TOWER_FEAT_DIM = 12

# Canonical 4-way one-hot strategy latent codes (`z_dim = 4`)
STRATEGY_Z_ROLES: Tuple[str, ...] = ("uncond", "rush", "farm", "macro")
STRATEGY_Z_MAP: Dict[str, Tuple[float, float, float, float]] = {
    "uncond": (1.0, 0.0, 0.0, 0.0),
    "rush":   (0.0, 1.0, 0.0, 0.0),
    "farm":   (0.0, 0.0, 1.0, 0.0),
    "macro":  (0.0, 0.0, 0.0, 1.0),
    "zero":   (0.0, 0.0, 0.0, 0.0),
}

# Exact Banana Farm action indices in V5_ACTION_NAMES for clean --forbid-farm masking
V5_FARM_ACTION_INDICES: Tuple[int, ...] = (4, 21)


def make_strategy_z_tensor(
    role: str,
    batch_size: int,
    z_dim: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Optional[torch.Tensor]:
    """Builds `(batch_size, z_dim)` exact 4-way one-hot strategy conditioning tensor."""
    if z_dim <= 0 or not role:
        return None
    key = role.strip().lower()
    if key not in STRATEGY_Z_MAP:
        raise ValueError(f"Unknown strategy z '{role}'. Expected one of {tuple(STRATEGY_Z_MAP.keys())}")
    vec = STRATEGY_Z_MAP[key]
    out = torch.zeros((batch_size, z_dim), dtype=dtype, device=device)
    for j in range(min(z_dim, len(vec))):
        if vec[j] != 0.0:
            out[:, j] = vec[j]
    return out


def sample_strategy_z_mix(
    batch_size: int,
    z_dim: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Optional[torch.Tensor]:
    """Samples per-episode strategy roles uniformly across `(uncond, rush, farm, macro)`."""
    if z_dim <= 0:
        return None
    n_roles = min(len(STRATEGY_Z_ROLES), z_dim)
    idx = torch.randint(0, n_roles, (batch_size,), device=device)
    return F.one_hot(idx, num_classes=z_dim).to(dtype=dtype)


def build_sim2real_obs_mask(obs_dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """
    Exact real-BTDB1 partial-observability mask for V5 (`1102`-dim):
      - round_all_spawned (3), stall_timer_s (4)
      - opp.cash (16), opp.eco (17), opp.spikes_left (27)
      - opp_towers[0..23] private slots: ability_ready (+8), bank_norm (+10), target_mode (+11)
      - V5 privileged tail indices: own queued unspawned incoming_sends (1004..1008) & opp min_ability_cd (1025)
      - Keeps ALL 72 screen-legal Priority #3 tail dims `[1030..1102)` (`64 lead_frac + 8 econ`) UNMASKED (1.0)!
    """
    m = torch.ones((obs_dim,), dtype=dtype, device=device)
    for idx in (3, 4, 16, 17, 27):
        if idx < obs_dim:
            m[idx] = 0.0
    for s in range(NUM_TOWER_SLOTS):
        base = OWN_TOWERS_END + s * TOWER_FEAT_DIM
        for off in (8, 10, 11):
            if base + off < obs_dim:
                m[base + off] = 0.0
    if obs_dim >= V5_BASE_OBS_DIM:
        for idx in getattr(btdb_env, "V5_SIM2REAL_PRIVILEGED_TAIL_INDICES", (1004, 1005, 1006, 1007, 1008, 1025)):
            if idx < obs_dim:
                m[idx] = 0.0
    return m


def apply_sim2real_obs_mask(
    obs: torch.Tensor,
    mask: Optional[torch.Tensor],
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    CUDA-graph-safe partial-observability mask: multiplies `obs` by `mask` while preserving
    opponent Monkey Ace `plane_y` (`508 + s*12 + 10`) whenever `obs[..., 508 + s*12 + 3] > 0.5`.
    """
    if mask is None:
        if out is not None:
            out.copy_(obs)
            return out
        return obs
    res = torch.mul(obs, mask, out=out) if out is not None else (obs * mask)
    if obs.shape[-1] >= 796:
        opp_tw = obs[..., 508:796].view(*obs.shape[:-1], NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
        res_tw = res[..., 508:796].view(*res.shape[:-1], NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
        is_ace = opp_tw[..., 3] > 0.5
        res_tw[..., 10] = torch.where(is_ace, opp_tw[..., 10], res_tw[..., 10])
    return res


def _make_bit_masks_64(device: torch.device) -> torch.Tensor:
    vals = [(1 << i) for i in range(63)] + [-(1 << 63)]
    return torch.tensor(vals, dtype=torch.int64, device=device)


def _make_bit_masks_24(device: torch.device) -> torch.Tensor:
    return torch.tensor([1 << i for i in range(24)], dtype=torch.int32, device=device)


def _make_bit_masks_16(device: torch.device) -> torch.Tensor:
    return torch.tensor([1 << i for i in range(16)], dtype=torch.int32, device=device)


def _make_v5_swap_cols(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Column permutations for GPU reconstruction of full V5 P1 obs (`1102`) from P0 obs + compact P1 (`46`):
      - `v4_swap`: permutes `[28..994)` swapping AI bloons, towers, and Sent bloons (keeping 6 map scalars)
      - `tail_swap`: permutes `[1004..1094)` swapping own/opp 13-dim combat tails (`[1004..1030)`) AND
        own/opp 32-dim per-bucket `lead_frac` blocks (`[1030..1062) <-> [1062..1094)`)
    """
    b0 = OBS_GLOBAL_DIM
    b1 = b0 + BLOON_HIST_DIM
    t0 = b1 + BLOON_HIST_DIM
    t1 = t0 + PLAYER_TOWERS_DIM
    m0 = t1 + PLAYER_TOWERS_DIM
    s0 = V4_SENT_HIST_OFFSET
    s1 = s0 + BLOON_HIST_DIM
    s2 = s1 + BLOON_HIST_DIM
    assert s2 == V4_BASE_OBS_DIM, f"Expected V4_BASE_OBS_DIM={s2}, got {V4_BASE_OBS_DIM}"
    v4_cols = (
        list(range(b1, t0))
        + list(range(b0, b1))
        + list(range(t1, m0))
        + list(range(t0, t1))
        + list(range(m0, s0))
        + list(range(s1, s2))
        + list(range(s0, s1))
    )
    c0 = V5_COMBAT_TAIL_OFFSET
    c1 = c0 + V5_COMBAT_PLAYER_DIM
    c2 = c1 + V5_COMBAT_PLAYER_DIM
    assert c2 == V5_EXTRA_LEAD_FRAC_START
    lf0 = V5_EXTRA_LEAD_FRAC_START
    lf_half = OBS_EXTRA_LEAD_FRAC_DIM // 2
    lf1 = lf0 + lf_half
    lf2 = lf1 + lf_half
    assert lf2 == V5_EXTRA_ECON_START
    tail_cols = (
        list(range(c1, c2))
        + list(range(c0, c1))
        + list(range(lf1, lf2))
        + list(range(lf0, lf1))
    )
    return (
        torch.tensor(v4_cols, dtype=torch.int64, device=device),
        torch.tensor(tail_cols, dtype=torch.int64, device=device),
    )


def reconstruct_v5_p1_from_compact(
    obs_p0: torch.Tensor,
    obs_p1_compact: torch.Tensor,
    v4_swap_cols: torch.Tensor,
    tail_swap_cols: torch.Tensor,
) -> torch.Tensor:
    """Reconstructs exact `(B, 1102)` P1 V5 obs from `(B, 1102)` P0 obs and `(B, 46)` compact P1 obs."""
    out = torch.empty_like(obs_p0)
    intent_end = OBS_GLOBAL_DIM + V5_PRIV_INTENT_DIM
    out[:, :OBS_GLOBAL_DIM] = obs_p1_compact[:, :OBS_GLOBAL_DIM]
    out[:, OBS_GLOBAL_DIM:V4_BASE_OBS_DIM] = obs_p0.index_select(1, v4_swap_cols)
    out[:, V5_PRIV_INTENT_OFFSET:V5_COMBAT_TAIL_OFFSET] = obs_p1_compact[:, OBS_GLOBAL_DIM:intent_end]
    out[:, V5_COMBAT_TAIL_OFFSET:V5_EXTRA_ECON_START] = obs_p0.index_select(1, tail_swap_cols)
    out[:, V5_EXTRA_ECON_START:V5_OBS_DIM] = obs_p1_compact[:, intent_end:V5_P1_COMPACT_DIM]
    return out


def v5_obs_to_v4_obs(obs_v5):
    """
    Extracts exact bit-identical `(..., V4_OBS_DIM=1066)` V4 obs from `(..., V5_OBS_DIM=1102)` V5 obs:
    concatenates `[0..994)` (`V4_BASE_OBS_DIM`) with `[1030..1102)` (`72` screen-legal extra tail),
    skipping V5-only `[994..1030)` (`10` private intent + `26` combat tail).
    Supports both `torch.Tensor` and `np.ndarray`.
    """
    if isinstance(obs_v5, torch.Tensor):
        return torch.cat(
            (obs_v5[..., :V4_BASE_OBS_DIM], obs_v5[..., V5_EXTRA_LEAD_FRAC_START:V5_OBS_DIM]),
            dim=-1,
        )
    return np.concatenate(
        (obs_v5[..., :V4_BASE_OBS_DIM], obs_v5[..., V5_EXTRA_LEAD_FRAC_START:V5_OBS_DIM]),
        axis=-1,
    )


def unpack_u64_bits_128(bits_i64: torch.Tensor, bit_masks_64: torch.Tensor) -> torch.Tensor:
    """Unpacks `(..., 2)` int64 view of u64 oracle candidate bitmasks into `(..., 128)` bool."""
    return ((bits_i64.unsqueeze(-1) & bit_masks_64) != 0).reshape(*bits_i64.shape[:-1], 128)


def unpack_u64_bits_1200(bits_i64: torch.Tensor, bit_masks_64: torch.Tensor) -> torch.Tensor:
    """Unpacks `(..., 19)` int64 view of u64 coarse bitmasks into `(..., 1200)` bool."""
    unpacked = (bits_i64.unsqueeze(-1) & bit_masks_64) != 0
    return unpacked.reshape(*bits_i64.shape[:-1], SPATIAL_WORDS * 64)[..., :SPATIAL_CELLS]


def unpack_u32_bits_24(bits_i32: torch.Tensor, bit_masks_24: torch.Tensor) -> torch.Tensor:
    """Unpacks `(...,)` int32 view of u32 24-slot pointer bitmasks into `(..., 24)` bool."""
    return (bits_i32.unsqueeze(-1) & bit_masks_24) != 0


def unpack_u16_bits_16(bits_i32: torch.Tensor, bit_masks_16: torch.Tensor) -> torch.Tensor:
    """Unpacks `(...,)` int32 view of u16 4x4 micro bitmasks into `(..., 16)` bool."""
    return (bits_i32.unsqueeze(-1) & bit_masks_16) != 0


@torch.jit.script
def compute_semimdp_gae_bce_jit(
    rew: torch.Tensor,       # (T, N) f32  (terminal +10 / 0 / -10, non-terminal 0)
    done: torch.Tensor,      # (T, N) f32  (1.0 on episode end)
    awake_in: torch.Tensor,  # (T, N) f32  (1.0 iff player decided at start of step t)
    dt: torch.Tensor,        # (T, N) f32  (macro frames elapsed on wake/done; 0 while sleeping)
    val: torch.Tensor,       # (T, N) f32  V_t = sigmoid(z_t) in (0, 1)
    next_val: torch.Tensor,  # (N,) f32    V_T = sigmoid(z_T) in (0, 1)
    gamma: float,
    gae_lambda: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Exact Semi-MDP probability-space GAE(lambda) for BCE critic with neutral-baseline `gamma^{dt}` discounting.

    Handles sleeping steps (`awake_in[t] == 0`) seamlessly:
      - Accumulates `(rew, done, dt)` emitted at the end of a sleep block backward to the initiating
        awake decision step `t_0`.
      - Carries `(nv, last_gae)` backward unchanged across sleeping steps.
      - Zeroes `adv` on sleeping steps and normalizes `adv` strictly across awake tokens.
    """
    T = rew.shape[0]
    adv = torch.zeros_like(rew)
    ret = torch.full_like(rew, 0.5)
    last_gae = torch.zeros_like(next_val)
    nv = next_val
    pend_rew = torch.zeros_like(next_val)
    pend_done = torch.zeros_like(next_val)
    pend_dt = torch.zeros_like(next_val)

    for t in range(T - 1, -1, -1):
        pend_rew = pend_rew + rew[t]
        pend_done = torch.maximum(pend_done, done[t])
        pend_dt = pend_dt + dt[t]

        aw = awake_in[t]
        aw_b = aw > 0.5
        dt_eff = pend_dt.clamp_min(1.0)
        g_dt = torch.pow(torch.full_like(dt_eff, gamma), dt_eff) if gamma < 1.0 else torch.ones_like(dt_eff)
        y_term = ((pend_rew * 0.1) + 1.0).mul_(0.5).clamp(0.0, 1.0)
        d_t = pend_done
        nonterm = 1.0 - d_t
        nv_eff = 0.5 + g_dt * (nv - 0.5)
        delta = d_t * y_term + nonterm * nv_eff - val[t]
        new_gae = delta + g_dt * gae_lambda * nonterm * last_gae
        new_ret = (new_gae + val[t]).clamp(0.0, 1.0)

        adv[t] = torch.where(aw_b, new_gae, torch.zeros_like(new_gae))
        ret[t] = torch.where(aw_b, new_ret, ret[t])

        last_gae = torch.where(aw_b, new_gae, last_gae)
        nv = torch.where(aw_b, val[t], nv)
        z = torch.zeros_like(pend_rew)
        pend_rew = torch.where(aw_b, z, pend_rew)
        pend_done = torch.where(aw_b, z, pend_done)
        pend_dt = torch.where(aw_b, z, pend_dt)

    aw_mask = awake_in > 0.5
    n_aw = aw_mask.float().sum().clamp_min(1.0)
    mean_adv = (adv * aw_mask.float()).sum() / n_aw
    var_adv = (((adv - mean_adv) * aw_mask.float()).pow(2).sum() / n_aw).clamp_min(1e-12)
    adv = torch.where(aw_mask, (adv - mean_adv) / (var_adv.sqrt() + 1e-8), torch.zeros_like(adv))
    return ret, adv


@torch.jit.script
def compute_semimdp_gae_bce_masked_jit(
    rew: torch.Tensor,         # (T, N) f32
    done: torch.Tensor,        # (T, N) f32
    awake_in: torch.Tensor,    # (T, N) f32
    dt: torch.Tensor,          # (T, N) f32
    val: torch.Tensor,         # (T, N) f32
    next_val: torch.Tensor,    # (N,) f32
    valid_grad: torch.Tensor,  # (T, N) f32 (0.0 on GRU burn-in steps, 1.0 otherwise)
    gamma: float,
    gae_lambda: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Burn-in-aware Semi-MDP GAE(lambda) for BCE critic:
      - Propagates returns/GAE backward along all awake steps so post-burn-in targets stay exact.
      - Zeroes `adv` on burn-in (`valid_grad <= 0.5`) AND sleeping steps.
      - Normalizes `adv` strictly across `(awake_in > 0.5) & (valid_grad > 0.5)` tokens!
    """
    T = rew.shape[0]
    adv = torch.zeros_like(rew)
    ret = torch.full_like(rew, 0.5)
    last_gae = torch.zeros_like(next_val)
    nv = next_val
    pend_rew = torch.zeros_like(next_val)
    pend_done = torch.zeros_like(next_val)
    pend_dt = torch.zeros_like(next_val)

    for t in range(T - 1, -1, -1):
        pend_rew = pend_rew + rew[t]
        pend_done = torch.maximum(pend_done, done[t])
        pend_dt = pend_dt + dt[t]

        aw = awake_in[t]
        aw_b = aw > 0.5
        dt_eff = pend_dt.clamp_min(1.0)
        g_dt = torch.pow(torch.full_like(dt_eff, gamma), dt_eff) if gamma < 1.0 else torch.ones_like(dt_eff)
        y_term = ((pend_rew * 0.1) + 1.0).mul_(0.5).clamp(0.0, 1.0)
        d_t = pend_done
        nonterm = 1.0 - d_t
        nv_eff = 0.5 + g_dt * (nv - 0.5)
        delta = d_t * y_term + nonterm * nv_eff - val[t]
        new_gae = delta + g_dt * gae_lambda * nonterm * last_gae
        new_ret = (new_gae + val[t]).clamp(0.0, 1.0)

        adv[t] = torch.where(aw_b, new_gae, torch.zeros_like(new_gae))
        ret[t] = torch.where(aw_b, new_ret, ret[t])

        last_gae = torch.where(aw_b, new_gae, last_gae)
        nv = torch.where(aw_b, val[t], nv)
        z = torch.zeros_like(pend_rew)
        pend_rew = torch.where(aw_b, z, pend_rew)
        pend_done = torch.where(aw_b, z, pend_done)
        pend_dt = torch.where(aw_b, z, pend_dt)

    eff_mask = (awake_in > 0.5) & (valid_grad > 0.5)
    eff_f = eff_mask.float()
    n_eff = eff_f.sum()
    if n_eff.item() < 0.5:
        return ret, torch.zeros_like(adv)
    mean_adv = (adv * eff_f).sum() / n_eff
    var_adv = (((adv - mean_adv) * eff_f).pow(2).sum() / n_eff).clamp_min(1e-12)
    adv = torch.where(eff_mask, (adv - mean_adv) / (var_adv.sqrt() + 1e-8), torch.zeros_like(adv))
    return ret, adv


def compute_semimdp_gae_bce_np(
    rew: np.ndarray,                 # (T, L) f32
    done: np.ndarray,                # (T, L) f32
    awake_in: np.ndarray,            # (T, L) bool
    dt_arr: np.ndarray,              # (T, L) f32
    val: np.ndarray,                 # (T, L) f32
    next_val: np.ndarray,            # (L,) f32
    valid_grad: Optional[np.ndarray],# (T, L) bool or None
    gamma: float,
    gae_lambda: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact float32 CPU Semi-MDP GAE(lambda) for BCE critic (bit-equivalent to the TorchScript GPU
    versions, ~20-100x faster by avoiding ~6,600 sequential GPU kernel launches).
    """
    T_n, N_n = rew.shape
    adv = np.zeros((T_n, N_n), dtype=np.float32)
    ret = np.full((T_n, N_n), 0.5, dtype=np.float32)
    last_gae = np.zeros((N_n,), dtype=np.float32)
    nv = np.array(next_val, dtype=np.float32, copy=True)
    pend_rew = np.zeros((N_n,), dtype=np.float32)
    pend_done = np.zeros((N_n,), dtype=np.float32)
    pend_dt = np.zeros((N_n,), dtype=np.float32)
    use_g = gamma < 1.0
    g_f = np.float32(gamma)
    lam_f = np.float32(gae_lambda)

    for t in range(T_n - 1, -1, -1):
        pend_rew += rew[t]
        np.maximum(pend_done, done[t], out=pend_done)
        pend_dt += dt_arr[t]
        aw_b = awake_in[t]
        if not aw_b.any():
            continue
        dt_eff = np.maximum(pend_dt[aw_b], np.float32(1.0))
        g_dt = np.power(g_f, dt_eff) if use_g else np.float32(1.0)
        y_term = np.clip((pend_rew[aw_b] * np.float32(0.1) + np.float32(1.0)) * np.float32(0.5), np.float32(0.0), np.float32(1.0))
        d_t = pend_done[aw_b]
        nonterm = np.float32(1.0) - d_t
        nv_eff = np.float32(0.5) + g_dt * (nv[aw_b] - np.float32(0.5))
        vt = val[t, aw_b]
        delta = d_t * y_term + nonterm * nv_eff - vt
        new_gae = delta + g_dt * lam_f * nonterm * last_gae[aw_b]
        adv[t, aw_b] = new_gae
        ret[t, aw_b] = np.clip(new_gae + vt, np.float32(0.0), np.float32(1.0))
        last_gae[aw_b] = new_gae
        nv[aw_b] = vt
        pend_rew[aw_b] = 0.0
        pend_done[aw_b] = 0.0
        pend_dt[aw_b] = 0.0

    eff_mask = (awake_in & valid_grad) if valid_grad is not None else awake_in
    n_eff = int(eff_mask.sum())
    if n_eff == 0:
        return ret, np.zeros_like(adv)
    vals = adv[eff_mask]
    mean_adv = np.float32(vals.mean(dtype=np.float64))
    diff = vals - mean_adv
    var_adv = np.float32(max(float((diff * diff).mean(dtype=np.float64)), 1e-12))
    adv_out = np.zeros_like(adv)
    adv_out[eff_mask] = diff / (np.sqrt(var_adv) + np.float32(1e-8))
    return ret, adv_out


_FUSED_GRU_CELL = getattr(torch.ops.aten, "_thnn_fused_gru_cell", None)


def _gru_step_fast(gru: nn.GRU, feat_2d: torch.Tensor, hx_2d: torch.Tensor) -> torch.Tensor:
    if _FUSED_GRU_CELL is not None and feat_2d.is_cuda:
        gi = F.linear(feat_2d, gru.weight_ih_l0, gru.bias_ih_l0)
        gh = F.linear(hx_2d, gru.weight_hh_l0, gru.bias_hh_l0)
        return _FUSED_GRU_CELL(gi, gh, hx_2d)[0]
    out, _ = gru(feat_2d.unsqueeze(0), hx_2d.unsqueeze(0))
    return out.squeeze(0)


def _gru_cast_weights(gru: nn.GRU, dtype: torch.dtype) -> List[torch.Tensor]:
    params = gru._flat_weights
    flat = torch.cat([p.reshape(-1) for p in params]).to(dtype)
    out: List[torch.Tensor] = []
    off = 0
    for p in params:
        n = p.numel()
        out.append(flat[off : off + n].view(p.shape))
        off += n
    return out


class _ResBlock2d(nn.Module):
    def __init__(self, ch: int, groups: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(groups, ch)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(groups, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(x + h)


class V5DFAGruPolicy(nn.Module):
    """
    V5 Pure-RL Semi-MDP Policy with:
      - Optional strategy latent code `z` (`z_dim = 4`, default zeros)
      - Sim2real-masked Actor GRU + 51-way Action Type Head + 24-Slot Tower Pointer Head
      - Separate Privileged GRU Critic (unmasked `obs_priv`, BCE win-probability)
      - Dual Placement Head: `oracle_ptr` (Option A) OR `resunet_micro` (Option B)
    """

    def __init__(
        self,
        obs_dim: int = V5_OBS_DIM,
        num_types: int = V5_NUM_TYPES,
        spatial_arch: str = "oracle_ptr",
        z_dim: int = 4,
        hidden: int = 512,
        gru_dim: int = 384,
        ptr_dim: int = 64,
        oracle_feat_dim: int = V5_ORACLE_FEAT_DIM,
        spatial_feat_dim: int = SPATIAL_FEAT_DIM,
        has_ep_locked_feature: bool = False,
        map_summary_dim: int = 0,
        tower_encoder_mode: str = "flat",
        decoupled_ptr_query: bool = False,
        legal_target_cond: bool = False,
    ):
        super().__init__()
        if spatial_arch not in ("oracle_ptr", "resunet_micro"):
            raise ValueError(f"Unknown spatial_arch: {spatial_arch}")
        if int(map_summary_dim) < 0:
            raise ValueError(f"map_summary_dim must be >= 0, got {map_summary_dim}")
        if str(tower_encoder_mode) not in VALID_TOWER_ENCODER_MODES:
            raise ValueError(
                f"Unknown tower_encoder_mode: {tower_encoder_mode!r} "
                f"(expected one of {VALID_TOWER_ENCODER_MODES})"
            )
        self.obs_dim = int(obs_dim)
        self.has_ep_locked_feature = bool(has_ep_locked_feature) or (self.obs_dim == V5_OBS_DIM + 1)
        self.num_types = int(num_types)
        self.spatial_arch = str(spatial_arch)
        self.z_dim = int(z_dim)
        self.hidden = int(hidden)
        self.gru_dim = int(gru_dim)
        self.ptr_dim = int(ptr_dim)
        self.oracle_feat_dim = int(oracle_feat_dim)
        self.spatial_feat_dim = int(spatial_feat_dim)
        self.map_summary_dim = int(map_summary_dim)
        self.tower_encoder_mode = str(tower_encoder_mode)
        self.decoupled_ptr_query = bool(decoupled_ptr_query)
        self.legal_target_cond = bool(legal_target_cond)
        self.vf_loss = "bce"
        self.ptr_scale = ptr_dim ** -0.5
        self.register_buffer(
            "_bit_masks_24",
            (1 << torch.arange(NUM_TOWER_SLOTS, dtype=torch.int32)).view(1, NUM_TOWER_SLOTS),
            persistent=False,
        )

        in_dim = self.obs_dim + self.z_dim

        # Actor Trunk
        if self.tower_encoder_mode == "decoupled_v1":
            nt_in_dim = (self.obs_dim - TOWERS_TOTAL_DIM) + self.z_dim
            self.farm_econ_luts = FarmEconLutBuffers()
            self.enc_nontower = nn.Linear(nt_in_dim, hidden, bias=True)
            self.enc_dart = nn.Linear(TOWERS_TOTAL_DIM, hidden, bias=False)
            self.enc_farm = nn.Linear(TOWERS_TOTAL_DIM, hidden, bias=False)
            self.enc_ace = nn.Linear(TOWERS_TOTAL_DIM, hidden, bias=False)
            self.enc_ln = nn.LayerNorm(hidden)
            self.actor_farm_inc_res = FarmIncomeResidual(hidden=hidden)
            self.actor_tower_pool_res = PerTypeTowerPoolResidual(hidden=hidden)
        else:
            self.enc = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
            )
        self.actor_map_res: Optional[CandMapSummaryResidual] = (
            CandMapSummaryResidual(
                hidden_dim=hidden,
                in_dim=self.map_summary_dim,
                bottleneck_dim=None,
                use_layernorm=False,
            )
            if self.map_summary_dim > 0
            else None
        )
        self.gru = nn.GRU(hidden, gru_dim, batch_first=False)
        self.actor_type = nn.Linear(gru_dim, num_types)
        self.actor_legal_target_res: Optional[nn.Linear] = (
            nn.Linear(12, num_types) if self.legal_target_cond else None
        )

        # 24-Slot Tower Pointer Head (types 6..=19)
        if self.tower_encoder_mode == "decoupled_v1":
            self.actor_tower_key = DecoupledTowerKeyHead(ptr_dim=ptr_dim)
        else:
            self.tower_key_mlp = nn.Sequential(
                nn.Linear(TOWER_FEAT_DIM, ptr_dim),
                nn.SiLU(),
                nn.Linear(ptr_dim, ptr_dim),
            )
        self.ptr_verb_emb = nn.Embedding(V5_NUM_PTR_TYPES, 32)
        if self.decoupled_ptr_query:
            self.ptr_query_dart = nn.Linear(gru_dim + 32, ptr_dim)
            self.ptr_query_farm = nn.Linear(gru_dim + 32, ptr_dim)
            self.ptr_query_ace = nn.Linear(gru_dim + 32, ptr_dim)
        else:
            self.ptr_query = nn.Linear(gru_dim + 32, ptr_dim)

        # Separate Privileged GRU Critic (BCE win-prob; ALL params prefixed "critic_"!)
        if self.tower_encoder_mode == "decoupled_v1":
            nt_in_dim = (self.obs_dim - TOWERS_TOTAL_DIM) + self.z_dim
            self.critic_enc_nontower = nn.Linear(nt_in_dim, hidden, bias=True)
            self.critic_enc_dart = nn.Linear(TOWERS_TOTAL_DIM, hidden, bias=False)
            self.critic_enc_farm = nn.Linear(TOWERS_TOTAL_DIM, hidden, bias=False)
            self.critic_enc_ace = nn.Linear(TOWERS_TOTAL_DIM, hidden, bias=False)
            self.critic_enc_ln = nn.LayerNorm(hidden)
            self.critic_farm_inc_res = FarmIncomeResidual(hidden=hidden)
            self.critic_tower_pool_res = PerTypeTowerPoolResidual(hidden=hidden)
        else:
            self.critic_enc = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
            )
        self.critic_map_res: Optional[CandMapSummaryResidual] = (
            CandMapSummaryResidual(
                hidden_dim=hidden,
                in_dim=self.map_summary_dim,
                bottleneck_dim=None,
                use_layernorm=False,
            )
            if self.map_summary_dim > 0
            else None
        )
        self.critic_gru = nn.GRU(hidden, gru_dim, batch_first=False)
        self.critic_head = nn.Sequential(
            nn.Linear(gru_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )

        # Shared 2D Fourier frequencies for placement heads
        self.register_buffer(
            "fourier_freqs",
            torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float32) * math.pi,
            persistent=False,
        )

        if self.spatial_arch == "oracle_ptr":
            # Option A: 128-candidate Oracle Pointer + live GPU tower proximity residual
            self.oracle_static_mlp = nn.Sequential(
                nn.Linear(oracle_feat_dim + 16, ptr_dim),
                nn.LayerNorm(ptr_dim),
                nn.SiLU(),
                nn.Linear(ptr_dim, ptr_dim),
                nn.LayerNorm(ptr_dim),
            )
            self.oracle_dyn_mlp = nn.Sequential(
                nn.Linear(3, 32),
                nn.SiLU(),
                nn.Linear(32, ptr_dim),
            )
            self.place_q = nn.Linear(gru_dim, 3 * ptr_dim)
        else:
            # Option B: 3-scale ResUNet (40x30 -> 20x15 -> 10x8 -> 20x15 -> 40x30) + 4x4 Micro Head
            # Input channels: 11 map_spatial_table + 16 Fourier + 4 live own towers + 1 live coarse legality = 32
            self.resunet_in_ch = spatial_feat_dim + 16 + 4 + 1
            self.tower_emb = nn.Embedding(3, 16)

            self.u_stem = nn.Sequential(
                nn.Conv2d(self.resunet_in_ch, 48, kernel_size=3, padding=1),
                nn.GroupNorm(8, 48),
                nn.SiLU(),
            )
            self.u_enc0 = _ResBlock2d(48, groups=8)

            self.u_down1 = nn.Sequential(
                nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 64),
                nn.SiLU(),
            )
            self.u_enc1 = _ResBlock2d(64, groups=8)

            self.u_down2 = nn.Sequential(
                nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 96),
                nn.SiLU(),
            )
            self.u_bot0 = _ResBlock2d(96, groups=8)
            self.u_film = nn.Linear(gru_dim + 16, 2 * 96)
            self.u_bot1 = _ResBlock2d(96, groups=8)

            self.u_fuse1 = nn.Sequential(
                nn.Conv2d(96 + 64, 64, kernel_size=1),
                nn.GroupNorm(8, 64),
                nn.SiLU(),
            )
            self.u_dec1 = _ResBlock2d(64, groups=8)

            self.u_fuse0 = nn.Sequential(
                nn.Conv2d(64 + 48, 48, kernel_size=1),
                nn.GroupNorm(8, 48),
                nn.SiLU(),
            )
            self.u_dec0 = _ResBlock2d(48, groups=8)

            self.u_coarse_head = nn.Conv2d(48, 3, kernel_size=1)
            self.u_micro_head = nn.Sequential(
                nn.Linear(48 + gru_dim + 16, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Linear(128, V5_MICRO_CELLS),
            )

        self._init_weights()

    def _init_weights(self) -> None:
        # Actor trunk
        if self.tower_encoder_mode == "decoupled_v1":
            nn.init.orthogonal_(self.enc_nontower.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(self.enc_nontower.bias)
            for mod in (self.enc_dart, self.enc_farm, self.enc_ace):
                nn.init.orthogonal_(mod.weight, gain=math.sqrt(2.0))
            self.actor_farm_inc_res.reset_zero_init()
            self.actor_tower_pool_res.reset_zero_init()
        else:
            for m in self.enc:
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                    nn.init.zeros_(m.bias)
        if self.actor_map_res is not None:
            self.actor_map_res.reset_zero_init()
        for name, p in self.gru.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                nn.init.zeros_(p)
        nn.init.orthogonal_(self.actor_type.weight, gain=0.05)
        nn.init.zeros_(self.actor_type.bias)
        if self.actor_legal_target_res is not None:
            nn.init.zeros_(self.actor_legal_target_res.weight)
            nn.init.zeros_(self.actor_legal_target_res.bias)

        # Tower pointer head
        if self.tower_encoder_mode == "decoupled_v1":
            self.actor_tower_key.reset_weights()
        else:
            for m in self.tower_key_mlp:
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.ptr_verb_emb.weight, mean=0.0, std=0.1)
        if self.decoupled_ptr_query:
            for pq in (self.ptr_query_dart, self.ptr_query_farm, self.ptr_query_ace):
                nn.init.orthogonal_(pq.weight, gain=0.5)
                nn.init.zeros_(pq.bias)
        else:
            nn.init.orthogonal_(self.ptr_query.weight, gain=0.5)
            nn.init.zeros_(self.ptr_query.bias)

        # Separate privileged critic (BCE)
        if self.tower_encoder_mode == "decoupled_v1":
            nn.init.orthogonal_(self.critic_enc_nontower.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(self.critic_enc_nontower.bias)
            for mod in (self.critic_enc_dart, self.critic_enc_farm, self.critic_enc_ace):
                nn.init.orthogonal_(mod.weight, gain=math.sqrt(2.0))
            self.critic_farm_inc_res.reset_zero_init()
            self.critic_tower_pool_res.reset_zero_init()
        else:
            for m in self.critic_enc:
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                    nn.init.zeros_(m.bias)
        if self.critic_map_res is not None:
            self.critic_map_res.reset_zero_init()
        for name, p in self.critic_gru.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                nn.init.zeros_(p)
        nn.init.orthogonal_(self.critic_head[0].weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.critic_head[0].bias)
        nn.init.orthogonal_(self.critic_head[2].weight, gain=0.01)
        nn.init.zeros_(self.critic_head[2].bias)

        # Placement heads
        if self.spatial_arch == "oracle_ptr":
            for m in self.oracle_static_mlp:
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                    nn.init.zeros_(m.bias)
            for m in self.oracle_dyn_mlp:
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=0.5)
                    nn.init.zeros_(m.bias)
            nn.init.orthogonal_(self.place_q.weight, gain=0.5)
            nn.init.zeros_(self.place_q.bias)
        else:
            nn.init.normal_(self.tower_emb.weight, mean=0.0, std=0.1)
            for mod in (
                self.u_stem, self.u_enc0, self.u_down1, self.u_enc1,
                self.u_down2, self.u_bot0, self.u_bot1,
                self.u_fuse1, self.u_dec1, self.u_fuse0, self.u_dec0,
            ):
                for m in mod.modules():
                    if isinstance(m, nn.Conv2d):
                        nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                        if m.bias is not None:
                            nn.init.zeros_(m.bias)
            nn.init.zeros_(self.u_film.weight)
            nn.init.zeros_(self.u_film.bias)
            nn.init.orthogonal_(self.u_coarse_head.weight, gain=0.1)
            nn.init.zeros_(self.u_coarse_head.bias)
            nn.init.orthogonal_(self.u_micro_head[0].weight, gain=math.sqrt(2.0))
            nn.init.zeros_(self.u_micro_head[0].bias)
            nn.init.orthogonal_(self.u_micro_head[3].weight, gain=0.1)
            nn.init.zeros_(self.u_micro_head[3].bias)

    def _prepare_obs(self, x: torch.Tensor) -> torch.Tensor:
        obs_c = int(x.shape[-1])
        if obs_c == self.obs_dim:
            return x
        if self.has_ep_locked_feature and obs_c == self.obs_dim - 1:
            # Unlocked eval / opponent inference on standard V5_OBS_DIM (1102) -> ep_locked_feature = 0.0
            return F.pad(x, (0, 1))
        raise ValueError(
            f"V5DFAGruPolicy obs dim mismatch: got {obs_c}, expected {self.obs_dim}"
            + (f" (or {self.obs_dim - 1} with has_ep_locked_feature=True)" if self.has_ep_locked_feature else "")
        )

    def _concat_z(self, x: torch.Tensor, z: Optional[torch.Tensor]) -> torch.Tensor:
        x = self._prepare_obs(x)
        if self.z_dim <= 0:
            return x
        if z is None:
            return F.pad(x, (0, self.z_dim))
        return torch.cat((x, z.to(dtype=x.dtype, device=x.device)), dim=-1)

    def init_hidden(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.gru_dim, device=device, dtype=dtype)

    def init_critic_hidden(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.gru_dim, device=device, dtype=dtype)

    def value_from_raw(self, raw_val: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(raw_val.float())

    # ---- Actor & Critic Trunk ----

    def _encode_actor_trunk(
        self,
        obs: torch.Tensor,
        z: Optional[torch.Tensor],
        *,
        preextracted: Optional[Mapping[str, torch.Tensor]] = None,
        sparse: bool = False,
    ) -> torch.Tensor:
        if self.tower_encoder_mode == "decoupled_v1":
            return fused_decoupled_trunk_forward(
                self._prepare_obs(obs),
                z,
                self.z_dim,
                self.enc_nontower,
                self.enc_dart,
                self.enc_farm,
                self.enc_ace,
                self.enc_ln,
                self.actor_farm_inc_res,
                self.actor_tower_pool_res,
                self.farm_econ_luts,
                preextracted=preextracted,
                sparse=sparse,
            )
        return self.enc(self._concat_z(obs, z))

    def _encode_critic_trunk(
        self,
        obs_priv: torch.Tensor,
        z: Optional[torch.Tensor],
        *,
        preextracted: Optional[Mapping[str, torch.Tensor]] = None,
        sparse: bool = False,
    ) -> torch.Tensor:
        if self.tower_encoder_mode == "decoupled_v1":
            return fused_decoupled_trunk_forward(
                self._prepare_obs(obs_priv),
                z,
                self.z_dim,
                self.critic_enc_nontower,
                self.critic_enc_dart,
                self.critic_enc_farm,
                self.critic_enc_ace,
                self.critic_enc_ln,
                self.critic_farm_inc_res,
                self.critic_tower_pool_res,
                self.farm_econ_luts,
                preextracted=preextracted,
                sparse=sparse,
            )
        return self.critic_enc(self._concat_z(obs_priv, z))

    def compute_legal_target_type_feats(
        self,
        obs_actor: torch.Tensor,
        ptr_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Pure-RL Head-1 legal-target-type conditioning (12 dims in `[0, 1]`):
        Strictly derives legal UpgradeP1 (verb 0) and UpgradeP2 (verb 1) target-tower type flags
        from ALREADY-LEGAL `ptr_mask` + own tower slots in `obs_actor` (zero extra info, zero
        `sim_hash` change, CUDA-Graph safe with zero Python data-dependent branching).
        Supports `ptr_mask` as:
          - `None` -> zero tensor `(B, 12)`
          - `(B, V>=2)` int32/int64 packed 24-bit bitmasks (verbs 0=UpgradeP1, 1=UpgradeP2)
          - `(B, V>=2, 24)` bool/float unpacked masks (verbs 0=UpgradeP1, 1=UpgradeP2)
        """
        B = int(obs_actor.shape[0])
        if ptr_mask is None:
            return obs_actor.new_zeros((B, 12))
        if ptr_mask.ndim == 2:
            bm24 = self._bit_masks_24
            pm_p1 = (ptr_mask[:, 0].to(torch.int32).unsqueeze(-1) & bm24) != 0
            pm_p2 = (ptr_mask[:, 1].to(torch.int32).unsqueeze(-1) & bm24) != 0
        elif ptr_mask.ndim == 3:
            if ptr_mask.dtype == torch.bool:
                pm_p1 = ptr_mask[:, 0]
                pm_p2 = ptr_mask[:, 1]
            else:
                pm_p1 = ptr_mask[:, 0] > 0.5
                pm_p2 = ptr_mask[:, 1] > 0.5
        else:
            raise ValueError(f"Unsupported ptr_mask shape {tuple(ptr_mask.shape)}; expected (B, V) or (B, V, 24)")

        tw = obs_actor[:, OWN_TOWERS_START:OWN_TOWERS_END].float().reshape(B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
        is_dart = tw[..., 1] > 0.5
        is_farm = tw[..., 2] > 0.5
        is_ace = tw[..., 3] > 0.5
        p1 = torch.round(tw[..., 6] * 4.0)
        p2 = torch.round(tw[..., 7] * 4.0)

        inv8 = 1.0 / 8.0
        feats = torch.stack(
            (
                (pm_p1 & is_dart).any(dim=-1).float(),
                (pm_p1 & is_farm & (p1 < 3.0)).any(dim=-1).float(),
                (pm_p1 & is_farm & (p1 >= 3.0)).any(dim=-1).float(),
                (pm_p1 & is_ace).any(dim=-1).float(),
                (pm_p1.float().sum(dim=-1) * inv8).clamp(0.0, 1.0),
                (pm_p2 & is_dart & (p2 < 3.0)).any(dim=-1).float(),
                (pm_p2 & is_dart & (p2 >= 3.0)).any(dim=-1).float(),
                (pm_p2 & is_farm & (p1 < 4.0)).any(dim=-1).float(),
                (pm_p2 & is_farm & (p1 >= 4.0)).any(dim=-1).float(),
                (pm_p2 & is_ace & (p2 < 3.0)).any(dim=-1).float(),
                (pm_p2 & is_ace & (p2 >= 3.0)).any(dim=-1).float(),
                (pm_p2.float().sum(dim=-1) * inv8).clamp(0.0, 1.0),
            ),
            dim=-1,
        )
        return feats.to(dtype=obs_actor.dtype)

    def forward_actor_step(
        self,
        obs: torch.Tensor,
        h: torch.Tensor,
        z: Optional[torch.Tensor] = None,
        map_summary: Optional[torch.Tensor] = None,
        *,
        preextracted: Optional[Mapping[str, torch.Tensor]] = None,
        ptr_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step actor forward: `(type_logits, h_out, h_new)` (static dense CUDA-Graph safe)."""
        if self.map_summary_dim > 0 and map_summary is None:
            raise ValueError("map_summary is required when map_summary_dim > 0")
        x = self._encode_actor_trunk(obs, z, preextracted=preextracted, sparse=False)
        if self.actor_map_res is not None:
            assert map_summary is not None
            x = self.actor_map_res(map_summary, base=x)
        h_out = _gru_step_fast(self.gru, x, h.squeeze(0))
        type_logits = self.actor_type(h_out)
        if self.actor_legal_target_res is not None:
            lt_feats = self.compute_legal_target_type_feats(obs, ptr_mask).to(dtype=h_out.dtype)
            type_logits = type_logits + self.actor_legal_target_res(lt_feats)
        return type_logits, h_out, h_out.unsqueeze(0)

    def forward_critic_step(
        self,
        obs_priv: torch.Tensor,
        hc: torch.Tensor,
        z: Optional[torch.Tensor] = None,
        map_summary: Optional[torch.Tensor] = None,
        *,
        preextracted: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-step privileged critic forward: `(raw_val, hc_new)` (static dense CUDA-Graph safe)."""
        if self.map_summary_dim > 0 and map_summary is None:
            raise ValueError("map_summary is required when map_summary_dim > 0")
        xc = self._encode_critic_trunk(obs_priv, z, preextracted=preextracted, sparse=False)
        if self.critic_map_res is not None:
            assert map_summary is not None
            xc = self.critic_map_res(map_summary, base=xc)
        hc_out = _gru_step_fast(self.critic_gru, xc, hc.squeeze(0))
        raw_val = self.critic_head(hc_out).squeeze(-1)
        return raw_val, hc_out.unsqueeze(0)

    def forward_actor_packed(
        self,
        obs_packed: torch.Tensor,
        batch_sizes_cpu: torch.Tensor,
        h_init: torch.Tensor,
        z_packed: Optional[torch.Tensor] = None,
        use_bf16: bool = False,
        map_summary: Optional[torch.Tensor] = None,
        *,
        preextracted: Optional[Mapping[str, torch.Tensor]] = None,
        sparse: bool = True,
        ptr_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """PackedSequence actor forward -> `(type_logits, h_out)` (Opt #1 sparse pooling by default)."""
        if self.map_summary_dim > 0 and map_summary is None:
            raise ValueError("map_summary is required when map_summary_dim > 0")
        if use_bf16 and obs_packed.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x = self._encode_actor_trunk(obs_packed, z_packed, preextracted=preextracted, sparse=sparse)
                if self.actor_map_res is not None:
                    assert map_summary is not None
                    x = self.actor_map_res(map_summary, base=x)
            if x.dtype != torch.bfloat16:
                x = x.to(torch.bfloat16)
            w_bf = _gru_cast_weights(self.gru, torch.bfloat16)
            h_out, _ = torch._VF.gru(
                x,
                batch_sizes_cpu,
                h_init.to(torch.bfloat16),
                w_bf,
                self.gru.bias,
                self.gru.num_layers,
                self.gru.dropout,
                self.training,
                self.gru.bidirectional,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                type_logits = self.actor_type(h_out)
                if self.actor_legal_target_res is not None:
                    lt_feats = self.compute_legal_target_type_feats(obs_packed, ptr_mask).to(dtype=h_out.dtype)
                    type_logits = type_logits + self.actor_legal_target_res(lt_feats)
            return type_logits, h_out
        x = self._encode_actor_trunk(obs_packed, z_packed, preextracted=preextracted, sparse=sparse)
        if self.actor_map_res is not None:
            assert map_summary is not None
            x = self.actor_map_res(map_summary, base=x)
        packed_out, _ = self.gru(PackedSequence(x, batch_sizes_cpu, None, None), h_init)
        h_out = packed_out.data
        type_logits = self.actor_type(h_out)
        if self.actor_legal_target_res is not None:
            lt_feats = self.compute_legal_target_type_feats(obs_packed, ptr_mask).to(dtype=h_out.dtype)
            type_logits = type_logits + self.actor_legal_target_res(lt_feats)
        return type_logits, h_out

    def forward_critic_packed(
        self,
        obs_priv_packed: torch.Tensor,
        batch_sizes_cpu: torch.Tensor,
        hc_init: torch.Tensor,
        z_packed: Optional[torch.Tensor] = None,
        use_bf16: bool = False,
        map_summary: Optional[torch.Tensor] = None,
        *,
        preextracted: Optional[Mapping[str, torch.Tensor]] = None,
        sparse: bool = True,
    ) -> torch.Tensor:
        """PackedSequence privileged critic forward -> `raw_val (N_tok,)` (Opt #1 sparse pooling by default)."""
        if self.map_summary_dim > 0 and map_summary is None:
            raise ValueError("map_summary is required when map_summary_dim > 0")
        if use_bf16 and obs_priv_packed.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xc = self._encode_critic_trunk(obs_priv_packed, z_packed, preextracted=preextracted, sparse=sparse)
                if self.critic_map_res is not None:
                    assert map_summary is not None
                    xc = self.critic_map_res(map_summary, base=xc)
            if xc.dtype != torch.bfloat16:
                xc = xc.to(torch.bfloat16)
            wc_bf = _gru_cast_weights(self.critic_gru, torch.bfloat16)
            hc_out, _ = torch._VF.gru(
                xc,
                batch_sizes_cpu,
                hc_init.to(torch.bfloat16),
                wc_bf,
                self.critic_gru.bias,
                self.critic_gru.num_layers,
                self.critic_gru.dropout,
                self.training,
                self.critic_gru.bidirectional,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return self.critic_head(hc_out).squeeze(-1)
        xc = self._encode_critic_trunk(obs_priv_packed, z_packed, preextracted=preextracted, sparse=sparse)
        if self.critic_map_res is not None:
            assert map_summary is not None
            xc = self.critic_map_res(map_summary, base=xc)
        packed_out, _ = self.critic_gru(PackedSequence(xc, batch_sizes_cpu, None, None), hc_init)
        return self.critic_head(packed_out.data).squeeze(-1)

    # ---- 24-Slot Tower Pointer Head ----

    def tower_ptr_logits(
        self,
        h_ptr: torch.Tensor,     # (K, gru_dim)
        obs_ptr: torch.Tensor,   # (K, obs_dim)
        verb_idx: torch.Tensor,  # (K,) int64 in 0..13
        *,
        preextracted: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Computes `(K, 24)` tower-slot pointer logits for pointer verbs `a_type in 6..19`."""
        K = h_ptr.shape[0]
        towers = obs_ptr[:, OWN_TOWERS_START:OWN_TOWERS_END].reshape(K, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
        if self.tower_encoder_mode == "decoupled_v1":
            keys = self.actor_tower_key(towers, preextracted=preextracted)  # (K, 24, 64)
        else:
            keys = self.tower_key_mlp(towers)  # (K, 24, 64)
        v_emb = self.ptr_verb_emb(verb_idx)
        hv = torch.cat((h_ptr, v_emb), dim=-1)  # (K, gru_dim + 32)
        if self.decoupled_ptr_query:
            q_dart = self.ptr_query_dart(hv)  # (K, 64)
            q_farm = self.ptr_query_farm(hv)  # (K, 64)
            q_ace = self.ptr_query_ace(hv)    # (K, 64)
            s_dart = torch.bmm(keys, q_dart.unsqueeze(-1)).squeeze(-1)
            s_farm = torch.bmm(keys, q_farm.unsqueeze(-1)).squeeze(-1)
            s_ace = torch.bmm(keys, q_ace.unsqueeze(-1)).squeeze(-1)
            is_farm = towers[..., 2] > 0.5
            is_ace = towers[..., 3] > 0.5
            scores = torch.where(is_farm, s_farm, torch.where(is_ace, s_ace, s_dart))
            return scores * self.ptr_scale
        q = self.ptr_query(hv)  # (K, 64)
        return torch.bmm(keys, q.unsqueeze(-1)).squeeze(-1) * self.ptr_scale

    # ---- Option A: Oracle Pointer Placement Head ----

    def encode_oracle_static_keys(self, cand_feats: torch.Tensor) -> torch.Tensor:
        """Encodes `(M, 3, 128, F)` (F=17 in v2) -> `(M, 3, 128, 64)` static oracle candidate keys."""
        dt = cand_feats.dtype
        x_ang = cand_feats[..., 1:2].float() * self.fourier_freqs.float()
        y_ang = cand_feats[..., 2:3].float() * self.fourier_freqs.float()
        fourier = torch.cat((x_ang.sin(), x_ang.cos(), y_ang.sin(), y_ang.cos()), dim=-1).to(dt)
        inp = torch.cat((cand_feats, fourier), dim=-1)  # (M, 3, 128, F+16)
        return self.oracle_static_mlp(inp)

    def oracle_place_logits(
        self,
        h_place: torch.Tensor,           # (K, gru_dim)
        obs_place: torch.Tensor,         # (K, obs_dim)
        tower_slots: torch.Tensor,       # (K,) int64 in 0..2
        map_ids: torch.Tensor,           # (K,) int64
        oracle_static_keys: torch.Tensor,# (M, 3, 128, 64)
        cand_xy: torch.Tensor,           # (M, 3, 128, 2) float32/bf16 pixel coords
    ) -> torch.Tensor:
        """Computes `(K, 128)` oracle candidate logits with dynamic GPU live tower proximity features."""
        K = h_place.shape[0]
        dt = h_place.dtype
        static_k = oracle_static_keys[map_ids, tower_slots]        # (K, 128, 64)
        c_xy = cand_xy[map_ids, tower_slots].float()               # (K, 128, 2)

        # Compute dynamic per-candidate live tower proximity on GPU
        towers = obs_place[:, OWN_TOWERS_START:OWN_TOWERS_END].reshape(K, NUM_TOWER_SLOTS, TOWER_FEAT_DIM).float()
        present = towers[..., 0] > 0.5                             # (K, 24)
        t_kinds = towers[..., 1:4]                                 # (K, 24, 3)
        t_x = towers[..., 4] * MAP_W_PX
        t_y = towers[..., 5] * MAP_H_PX
        t_xy = torch.stack((t_x, t_y), dim=-1)                     # (K, 24, 2)

        diff = c_xy.unsqueeze(2) - t_xy.unsqueeze(1)               # (K, 128, 24, 2)
        dist_px = torch.sqrt((diff * diff).sum(dim=-1) + 1e-6)     # (K, 128, 24)

        min_any = dist_px.masked_fill(~present.unsqueeze(1), 400.0).min(dim=-1).values
        min_any_norm = (min_any * (1.0 / 200.0)).clamp(0.0, 2.0)

        same_kind = t_kinds.gather(2, tower_slots.view(K, 1, 1).expand(K, NUM_TOWER_SLOTS, 1)).squeeze(2) > 0.5
        same_mask = present & same_kind
        min_same = dist_px.masked_fill(~same_mask.unsqueeze(1), 400.0).min(dim=-1).values
        min_same_norm = (min_same * (1.0 / 200.0)).clamp(0.0, 2.0)

        dart_mask = present & (t_kinds[..., 0] > 0.5)
        nearby_darts = ((dist_px < 130.0) & dart_mask.unsqueeze(1)).float().sum(dim=-1)
        nearby_darts_norm = (nearby_darts * (1.0 / 6.0)).clamp(0.0, 1.0)

        dyn_feats = torch.stack((min_any_norm, min_same_norm, nearby_darts_norm), dim=-1).to(dt)
        keys = static_k + self.oracle_dyn_mlp(dyn_feats)           # (K, 128, 64)

        q_all = self.place_q(h_place).view(K, 3, self.ptr_dim)
        idx_t = tower_slots.view(K, 1, 1).expand(K, 1, self.ptr_dim)
        q = q_all.gather(1, idx_t).squeeze(1)                      # (K, 64)
        return torch.bmm(keys, q.unsqueeze(-1)).squeeze(-1) * self.ptr_scale

    # ---- Option B: 3-Scale ResUNet + 4x4 Micro Placement Head ----

    def build_static_map_grid(self, map_spatial_table: torch.Tensor) -> torch.Tensor:
        """Precomputes `(M, 27, 40, 30)` static map tensor (11 spatial features + 16 Fourier features)."""
        M = map_spatial_table.shape[0]
        dt = map_spatial_table.dtype
        x_ang = map_spatial_table[..., 1:2].float() * self.fourier_freqs.float()
        y_ang = map_spatial_table[..., 2:3].float() * self.fourier_freqs.float()
        fourier = torch.cat((x_ang.sin(), x_ang.cos(), y_ang.sin(), y_ang.cos()), dim=-1).to(dt)
        grid = torch.cat((map_spatial_table, fourier), dim=-1)     # (M, 1200, 27)
        return grid.view(M, SPATIAL_H, SPATIAL_W, SPATIAL_FEAT_DIM + 16).permute(0, 3, 1, 2).contiguous()

    def _rasterize_live_towers(self, obs_place: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """Rasterizes own live towers from `obs[:, 220:508]` into `(K, 4, 40, 30)` `(dart, farm, ace, tier_heat)`."""
        K = obs_place.shape[0]
        dev = obs_place.device
        towers = obs_place[:, OWN_TOWERS_START:OWN_TOWERS_END].reshape(K, NUM_TOWER_SLOTS, TOWER_FEAT_DIM).float()
        present = (towers[..., 0] > 0.5).float()                   # (K, 24)
        cx = (towers[..., 4] * SPATIAL_W).floor().clamp(0, SPATIAL_W - 1).long()
        cy = (towers[..., 5] * SPATIAL_H).floor().clamp(0, SPATIAL_H - 1).long()
        cell = cy * SPATIAL_W + cx                                 # (K, 24)

        dart_v = towers[..., 1] * present
        farm_v = towers[..., 2] * present
        ace_v = towers[..., 3] * present
        tier_v = (towers[..., 6] + towers[..., 7]) * present       # in [0, 1.5]
        vals = torch.stack((dart_v, farm_v, ace_v, tier_v), dim=1) # (K, 4, 24)

        canvas = torch.zeros((K, 4, SPATIAL_CELLS), dtype=torch.float32, device=dev)
        canvas.scatter_add_(2, cell.unsqueeze(1).expand(K, 4, NUM_TOWER_SLOTS), vals)
        return canvas.view(K, 4, SPATIAL_H, SPATIAL_W).to(dtype)

    def resunet_coarse_forward(
        self,
        h_place: torch.Tensor,          # (K, gru_dim)
        obs_place: torch.Tensor,        # (K, obs_dim)
        tower_slots: torch.Tensor,      # (K,) int64 in 0..2
        map_ids: torch.Tensor,          # (K,) int64
        static_map_grid: torch.Tensor,  # (M, 27, 40, 30)
        coarse_mask_bool: torch.Tensor, # (K, 1200) bool live coarse legality for chosen tower_slot
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Runs 3-scale ResUNet ONLY for the `K` placements.
        Returns `(coarse_logits (K, 1200), u0_feat (K, 48, 40, 30), t_emb (K, 16))`.
        """
        K = h_place.shape[0]
        dt = h_place.dtype
        static_k = static_map_grid[map_ids].to(dt)                 # (K, 27, 40, 30)
        live_t = self._rasterize_live_towers(obs_place, dt)        # (K, 4, 40, 30)
        leg_ch = coarse_mask_bool.view(K, 1, SPATIAL_H, SPATIAL_W).to(dt)
        x = torch.cat((static_k, live_t, leg_ch), dim=1)           # (K, 32, 40, 30)

        t_emb = self.tower_emb(tower_slots)                        # (K, 16)
        e0 = self.u_enc0(self.u_stem(x))                           # (K, 48, 40, 30)
        e1 = self.u_enc1(self.u_down1(e0))                         # (K, 64, 20, 15)
        b = self.u_bot0(self.u_down2(e1))                          # (K, 96, 10, 8)

        gb = self.u_film(torch.cat((h_place, t_emb), dim=-1))      # (K, 192)
        gamma, beta = gb.chunk(2, dim=-1)
        b = b * (1.0 + gamma.view(K, 96, 1, 1)) + beta.view(K, 96, 1, 1)
        b = self.u_bot1(b)                                         # (K, 96, 10, 8)

        u1 = F.interpolate(b, size=(20, 15), mode="bilinear", align_corners=False)
        u1 = self.u_dec1(self.u_fuse1(torch.cat((u1, e1), dim=1))) # (K, 64, 20, 15)

        u0 = F.interpolate(u1, size=(SPATIAL_H, SPATIAL_W), mode="bilinear", align_corners=False)
        u0 = self.u_dec0(self.u_fuse0(torch.cat((u0, e0), dim=1))) # (K, 48, 40, 30)

        c_all = self.u_coarse_head(u0).view(K, 3, SPATIAL_CELLS)
        idx_t = tower_slots.view(K, 1, 1).expand(K, 1, SPATIAL_CELLS)
        coarse_logits = c_all.gather(1, idx_t).squeeze(1)          # (K, 1200)
        return coarse_logits, u0, t_emb

    def resunet_micro_logits(
        self,
        u0: torch.Tensor,            # (K, 48, 40, 30)
        h_place: torch.Tensor,       # (K, gru_dim)
        t_emb: torch.Tensor,         # (K, 16)
        coarse_cells: torch.Tensor,  # (K,) int64 in 0..1199
    ) -> torch.Tensor:
        """Computes `(K, 16)` 4x4 micro logits conditioned on `(u0[cy, cx], h_place, tower_emb)`."""
        K = u0.shape[0]
        u0_flat = u0.view(K, 48, SPATIAL_CELLS)
        cell_feat = u0_flat.gather(2, coarse_cells.view(K, 1, 1).expand(K, 48, 1)).squeeze(2)
        return self.u_micro_head(torch.cat((cell_feat, h_place, t_emb), dim=-1))


# ---- Masked Categorical Helpers ----


def compute_kl_anchor_coef(
    u_idx: int,
    coef_start: float,
    coef_end: float,
    anneal_end: int,
    total_updates: int,
) -> float:
    """
    Linear schedule for KL-to-Anchor regularization coefficient:
      - `u_idx == 1`       -> `coef_start`
      - `1 <= u_idx <= E`  -> linear decay from `coef_start` to `coef_end` (with `E = anneal_end` if > 0 else `total_updates`)
      - `u_idx > E`        -> flat `coef_end` (strict `0.0` for pure unregularized RL tail when `coef_end == 0.0`)
    """
    c0 = max(0.0, float(coef_start))
    c1 = max(0.0, float(coef_end))
    if c0 <= 0.0 and c1 <= 0.0:
        return 0.0
    eff_end = int(anneal_end) if int(anneal_end) > 0 else max(1, int(total_updates))
    u = int(u_idx)
    if u <= 1:
        return c0
    if u > eff_end:
        return c1
    if eff_end <= 1:
        return c0
    frac = float(u - 1) / float(eff_end - 1)
    return max(0.0, c0 + (c1 - c0) * frac)


# Exact BTDB1 v6.24 Path-2 upgrade costs from data/towers.toml (for KL-anchor sub-BRF Farm P2 masking only)
_DART_P2_COSTS: Tuple[float, float, float, float] = (140.0, 170.0, 475.0, 8000.0)
_FARM_P2_COSTS: Tuple[float, float, float, float] = (250.0, 3500.0, 2800.0, 5700.0)
_ACE_P2_COSTS: Tuple[float, float, float, float] = (200.0, 350.0, 3300.0, 17000.0)
_P2_COSTS_CACHE: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_p2_cost_tables(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cached = _P2_COSTS_CACHE.get(device)
    if cached is not None:
        return cached
    tabs = (
        torch.tensor(_DART_P2_COSTS, dtype=torch.float32, device=device),
        torch.tensor(_ACE_P2_COSTS, dtype=torch.float32, device=device),
        torch.tensor(_FARM_P2_COSTS, dtype=torch.float32, device=device),
    )
    _P2_COSTS_CACHE[device] = tabs
    return tabs


def compute_subbrf_p2_beta(
    u_idx: int,
    beta_init: float,
    critic_warmup_updates: int,
    anneal_end: int,
    total_updates: int,
    hold_frac: float = 0.60,
) -> float:
    """
    Hold-then-linear-decay schedule for `--kl-anchor-subbrf-p2-beta`:
      - `u_idx <= critic_warmup_updates` or `u_idx >= eff_end` or `beta_init <= 0.0` -> `0.0`
      - `hold_end = max(critic_warmup_updates + 1, int(round(hold_frac * eff_end)))`
      - `critic_warmup_updates < u_idx <= hold_end` -> `beta_init`
      - `hold_end < u_idx < eff_end` -> linear decay from `beta_init` to `0.0` (exact `0.0` at `u_idx >= eff_end`)
    """
    b0 = max(0.0, float(beta_init))
    if b0 <= 0.0:
        return 0.0
    eff_end = int(anneal_end) if int(anneal_end) > 0 else max(1, int(total_updates))
    wu = max(0, int(critic_warmup_updates))
    u = int(u_idx)
    if u <= wu or u >= eff_end or eff_end <= wu:
        return 0.0
    hf = max(0.0, min(0.95, float(hold_frac)))
    hold_end = max(wu + 1, int(round(hf * float(eff_end))))
    if hold_end >= eff_end:
        hold_end = max(wu + 1, eff_end - 1)
    if u <= hold_end:
        return b0
    denom = max(1, eff_end - hold_end)
    return max(0.0, b0 * float(eff_end - u) / float(denom))


def detect_sub_brf_farm_slots(obs: torch.Tensor) -> torch.Tensor:
    """
    Returns `(..., 24)` bool mask of own BananaFarm slots strictly below BRF (`path1 < 4`).
    Reads own tower block `[OWN_TOWERS_START : OWN_TOWERS_END]` (`+2` Farm one-hot, `+6` path1/4).
    """
    tw = obs[..., OWN_TOWERS_START:OWN_TOWERS_END].float().view(*obs.shape[:-1], NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
    is_farm = tw[..., 2] > 0.5
    p1 = torch.round(tw[..., 6] * 4.0)
    return is_farm & (p1 < 4.0)


DEAD_LL_UNCONV_CASH_THRESHOLD: float = 3750.0


def detect_dead_ll_unconv_farm_slots(
    obs: torch.Tensor,
    cash_threshold: float = DEAD_LL_UNCONV_CASH_THRESHOLD,
) -> torch.Tensor:
    """
    Stage-11.0 surgical mask (`--kl-anchor-dead-ll-only`):
    Returns `(..., 24)` bool mask of own BananaFarm slots that would take an un-convertible
    dead Long-Life upgrade (`x-0 -> x-1` without cash to immediately convert to Valuable Bananas):
        `is_farm & (p1 < 4) & (p2 == 0) & (own_cash < 3750.0)`
    Decodes `own_cash = expm1(obs[..., 7] * 12.0)` matching `crates/btdb-sim/src/obs.rs` (`out[7]`).
    Leaves `x-1->x-2` VB, `x-2->x-3` Bank, `x-3->x-4` BIA, `CollectBank`, `4-0/4-1->4-2` BRF,
    AND `x-0->x-1` whenever `own_cash >= $3750` 100% untouched.
    """
    tw = obs[..., OWN_TOWERS_START:OWN_TOWERS_END].float().view(*obs.shape[:-1], NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
    is_farm = tw[..., 2] > 0.5
    p1 = torch.round(tw[..., 6] * 4.0)
    p2 = torch.round(tw[..., 7] * 4.0)
    own_cash = torch.expm1(obs[..., 7].float() * 12.0).clamp_min(0.0)
    # 1e-2 margin prevents FP32 log/expm1 rounding of exact $3750.0 (3749.9985) from misclassifying
    low_cash = (own_cash < (float(cash_threshold) - 1e-2)).unsqueeze(-1)
    return is_farm & (p1 < 4.0) & (p2 < 0.5) & low_cash


def detect_farm_conv_defer_mask(
    obs: torch.Tensor,
    cash_gate: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns `(defer_new_farm, has_sub30_farm)` bool tensors of shape `obs.shape[:-1]`:
      - `round = round(obs[..., 0] * 40.0)`
      - `n_sub20_farms = (is_farm & (p1 < 2)).sum(dim=-1)`
      - `n_20_farms    = (is_farm & (p1 == 2)).sum(dim=-1)`
      - `n_30_farms    = (is_farm & (p1 >= 3)).sum(dim=-1)`
      - `defer_new_farm = (round <= 18) & ((n_sub20_farms >= 1) | ((round >= 13) & (n_20_farms >= 1) & (n_30_farms == 0)))`
      - Legacy (`cash_gate=False`):
        `has_sub30_farm = (n_sub20_farms + n_20_farms) >= 1`
      - Stage-17.0B (`cash_gate=True`, `--kl-anchor-conv-steer-cash-gate`):
        Gates `has_sub30_farm` by exact BTDB1 v6.24 Banana Farm Path-1 upgrade affordability
        (`data/towers.toml`: `$400` `0-x->1-x`, `$1,500` `1-x->2-x`, `$3,200` `2-0/2-1/2-2->3-x`,
        excluding locked `2-3`/`2-4` Banks with `p2 >= 3`), using `own_cash = expm1(obs[..., 7] * 12.0)`:
        `((n_00_farms >= 1) & (own_cash >= 399.99)) | ((n_10_farms >= 1) & (own_cash >= 1499.99)) | ((round >= 13) & (n_30_farms == 0) & (n_20_farms_upg >= 1) & (own_cash >= 3199.99))`
        while keeping `defer_new_farm` unchanged so `pen_place_farm` still prevents horizontal
        3-Plantation cash drain while saving for a Republic.
    When `n_farms == 0` (e.g. R1-R4 opening), `defer_new_farm` is ALWAYS False.
    Pure static-shape tensor ops (100% CUDA-Graph-safe, zero host syncs).
    """
    rnd = torch.round(obs[..., 0].float() * 40.0)
    tw = obs[..., OWN_TOWERS_START:OWN_TOWERS_END].float().view(*obs.shape[:-1], NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
    is_farm = tw[..., 2] > 0.5
    p1 = torch.round(tw[..., 6] * 4.0)
    n_sub20_farms = (is_farm & (p1 < 2.0)).sum(dim=-1)
    n_20_farms = (is_farm & (p1 == 2.0)).sum(dim=-1)
    n_30_farms = (is_farm & (p1 >= 3.0)).sum(dim=-1)
    defer_new_farm = (rnd <= 18.0) & (
        (n_sub20_farms >= 1) | ((rnd >= 13.0) & (n_20_farms >= 1) & (n_30_farms == 0))
    )
    if not cash_gate:
        has_sub30_farm = (n_sub20_farms + n_20_farms) >= 1
        return defer_new_farm, has_sub30_farm
    p2 = torch.round(tw[..., 7] * 4.0)
    own_cash = torch.expm1(obs[..., 7].float() * 12.0).clamp_min(0.0)
    n_00_farms = (is_farm & (p1 < 0.5)).sum(dim=-1)
    n_10_farms = (is_farm & (p1 > 0.5) & (p1 < 1.5)).sum(dim=-1)
    n_20_farms_upg = (is_farm & (p1 > 1.5) & (p1 < 2.5) & (p2 < 2.5)).sum(dim=-1)
    has_sub30_farm = (
        ((n_00_farms >= 1) & (own_cash >= 399.99))
        | ((n_10_farms >= 1) & (own_cash >= 1499.99))
        | ((rnd >= 13.0) & (n_30_farms == 0) & (n_20_farms_upg >= 1) & (own_cash >= 3199.99))
    )
    return defer_new_farm, has_sub30_farm


def project_anchor_subbrf_p2_logits(
    anc_tlogits: torch.Tensor,
    anc_p2_plogits: torch.Tensor,
    t_mask: torch.Tensor,
    p2_mask: torch.Tensor,
    subbrf_farm: torch.Tensor,
) -> torch.Tensor:
    """
    Exact Head-1 marginal projection removing `(UpgradeP2, sub-BRF Farm)` joint mass from `anc_tlogits`:
      - On rows where `t_mask[..., 7]` is True and `(p2_mask & subbrf_farm).any(dim=-1)` is True:
        `q_non = sum_{s in p2_mask & ~subbrf} softmax(anc_p2_plogits masked by p2_mask)_s`
        - If `q_non > 1e-6`: `anc_tlogits[..., 7] += log(q_non)`
        - Else if `t_mask.sum(dim=-1) >= 2`: `anc_tlogits[..., 7] = -1e9`
    Pure static-shape tensor ops (100% CUDA-Graph-safe, zero host syncs).
    """
    out = anc_tlogits.float().clone()
    if out.shape[-1] <= 7:
        return out.to(anc_tlogits.dtype)
    has_sub = t_mask[..., 7] & (p2_mask & subbrf_farm).any(dim=-1)
    p2_probs = F.softmax(anc_p2_plogits.float().masked_fill(~p2_mask, -1e9), dim=-1)
    q_non = (p2_probs * (p2_mask & (~subbrf_farm)).float()).sum(dim=-1)
    can_suppress = t_mask.sum(dim=-1) >= 2
    shifted = out[..., 7] + torch.log(q_non.clamp_min(1e-6))
    suppressed = torch.where(
        can_suppress,
        torch.full_like(out[..., 7], -1e9),
        out[..., 7],
    )
    new_col7 = torch.where(q_non > 1e-6, shifted, suppressed)
    out[..., 7] = torch.where(has_sub, new_col7, out[..., 7])
    return out.to(anc_tlogits.dtype)


def _project_eager_anchor_subbrf_p2(
    anchor_model: V5DFAGruPolicy,
    anc_tl: torch.Tensor,
    anc_ho: torch.Tensor,
    obs_act: torch.Tensor,
    obs_priv: torch.Tensor,
    tm: torch.Tensor,
    pm_p2_bits: torch.Tensor,
    bit_masks_24: torch.Tensor,
    *,
    use_cuda_amp: bool,
    amp_dtype: torch.dtype,
    dead_ll_only: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes unmodified `p_anc_raw(Wait1)` BEFORE projection, then applies exact Head-1 marginal
    projection removing `(UpgradeP2, sub-BRF Farm)` (or un-convertible dead-LL only when
    `dead_ll_only=True`) mass on active rows only (eager path).
    Returns `(anc_tl_proj, raw_w1)`.
    """
    raw_w1 = F.softmax(anc_tl.float().masked_fill(~tm, -1e9), dim=-1)[:, 0]
    p2_mask = unpack_u32_bits_24(pm_p2_bits, bit_masks_24)
    subbrf = (
        detect_dead_ll_unconv_farm_slots(obs_priv)
        if dead_ll_only
        else detect_sub_brf_farm_slots(obs_priv)
    )
    has_sub = tm[:, 7] & (p2_mask & subbrf).any(dim=-1)
    if not bool(has_sub.any()):
        return anc_tl, raw_w1
    idx_sub = has_sub.nonzero(as_tuple=False).squeeze(-1)
    ones_verb = torch.ones((int(idx_sub.shape[0]),), dtype=torch.int64, device=anc_tl.device)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda_amp):
        anc_p2_pl = anchor_model.tower_ptr_logits(
            anc_ho.index_select(0, idx_sub),
            obs_act.index_select(0, idx_sub),
            ones_verb,
        )
    proj_sub = project_anchor_subbrf_p2_logits(
        anc_tl.index_select(0, idx_sub),
        anc_p2_pl,
        tm.index_select(0, idx_sub),
        p2_mask.index_select(0, idx_sub),
        subbrf.index_select(0, idx_sub),
    )
    anc_out = anc_tl.clone()
    anc_out.index_copy_(0, idx_sub, proj_sub.to(anc_out.dtype))
    return anc_out, raw_w1


def compute_subbrf_p2_complementary_nll(
    model: V5DFAGruPolicy,
    cur_tlogits: torch.Tensor,
    h_out: torch.Tensor,
    obs_act: torch.Tensor,
    obs_priv: torch.Tensor,
    t_mask: torch.Tensor,
    p2_mask: torch.Tensor,
    *,
    valid_grad: Optional[torch.Tensor] = None,
    use_cuda_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    dead_ll_only: bool = False,
    preextracted_act: Optional[Mapping[str, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    """
    Self-normalized complementary NLL suppressing `(UpgradeP2, target_farm)` across ALL rounds:
      - Default (`dead_ll_only=False`): all sub-BRF Farm slots (`is_farm & (p1 < 4)`).
      - Stage-11.0 (`dead_ll_only=True`): strictly un-convertible dead Long-Life slots
        (`is_farm & (p1 < 4) & (p2 == 0) & (own_cash < 3750.0)`), leaving VB/Bank/BIA/BRF/high-cash
        100% untouched with exact `0.0` loss and `0.0` gradient!
      `P_sub = p_cur(UpgradeP2) * sum_{s in p2_mask & target_farm} p_cur(s | UpgradeP2)`
      `loss  = (-log(1.0 - P_sub.clamp(0, 1 - 1e-6) + 1e-6)).mean()` over ONLY active rows `M`.
    Gradients flow through BOTH `cur_tlogits` (Head 1) and `model.tower_ptr_logits` (Head 2).
    Returns `(loss_subbrf, mean_p_sub_detached, has_active)`. When `M == 0`, returns `(0.0, 0.0, False)`.
    """
    subbrf_mb = (
        detect_dead_ll_unconv_farm_slots(obs_priv)
        if dead_ll_only
        else detect_sub_brf_farm_slots(obs_priv)
    )
    has_sub = t_mask[:, 7] & (p2_mask & subbrf_mb).any(dim=-1) & (t_mask.sum(dim=-1) >= 2)
    if valid_grad is not None:
        has_sub = has_sub & (valid_grad > 0.5)
    if not bool(has_sub.any()):
        zero = cur_tlogits.new_zeros((), dtype=torch.float32)
        return zero, zero, False
    idx_sub = has_sub.nonzero(as_tuple=False).squeeze(-1)
    p_cur_7 = F.softmax(
        cur_tlogits.index_select(0, idx_sub).float().masked_fill(~t_mask.index_select(0, idx_sub), -1e9),
        dim=-1,
    )[:, 7]
    m_rows = int(idx_sub.shape[0])
    verb_p2 = torch.ones((m_rows,), dtype=torch.int64, device=cur_tlogits.device)
    pre_sub = (
        index_select_own_tower_features(preextracted_act, idx_sub)
        if (preextracted_act is not None and model.tower_encoder_mode == "decoupled_v1")
        else None
    )
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda_amp):
        if pre_sub is not None:
            cur_p2_pl = model.tower_ptr_logits(
                h_out.index_select(0, idx_sub),
                obs_act.index_select(0, idx_sub),
                verb_p2,
                preextracted=pre_sub,
            )
        else:
            cur_p2_pl = model.tower_ptr_logits(
                h_out.index_select(0, idx_sub),
                obs_act.index_select(0, idx_sub),
                verb_p2,
            )
    p2_m_sub = p2_mask.index_select(0, idx_sub)
    sub_m_sub = subbrf_mb.index_select(0, idx_sub)
    p_sub_given_7 = (
        F.softmax(cur_p2_pl.float().masked_fill(~p2_m_sub, -1e9), dim=-1)
        * (p2_m_sub & sub_m_sub).float()
    ).sum(dim=-1)
    p_sub = (p_cur_7 * p_sub_given_7).clamp(0.0, 1.0 - 1e-6)
    loss_subbrf = (-torch.log(1.0 - p_sub + 1e-6)).mean()
    return loss_subbrf, p_sub.detach().mean(), True


def has_affordable_non_subbrf_p2_upgrade(
    obs: torch.Tensor,
    *,
    dead_ll_only: bool = False,
) -> torch.Tensor:
    """
    Returns `(...,)` bool mask: True iff at least one own non-target tower can legally and affordably
    take `UpgradeP2` (action type 7) using exact `data/towers.toml` Path-2 costs and BTDB1's 2-path
    4-tier rule (`(p2 < 2) | ((p2 < 4) & (p1 <= 2))`):
      - DartMonkey (`+1 > 0.5`): `p2 < 2` or `(p2 < 4 and p1 <= 2)` with `cash >= _DART_P2_COSTS[p2]`
      - MonkeyAce  (`+3 > 0.5`): `p2 < 2` or `(p2 < 4 and p1 <= 2)` with `cash >= _ACE_P2_COSTS[p2]`
      - BRF Farm   (`+2 > 0.5` and `p1 == 4`): `p2 < 2` with `cash >= _FARM_P2_COSTS[p2]`
      - When `dead_ll_only=True`: also treats sub-BRF Farm P2 upgrades that are NOT un-convertible
        dead-LL (`(p2 >= 1) | (cash >= 3750.0)`) as valid non-target P2 upgrades!
    Decodes `cash = expm1(obs[..., 7] * 12.0)` matching `crates/btdb-sim/src/obs.rs`.
    """
    cash = torch.expm1(obs[..., 7].float() * 12.0).clamp_min(0.0)
    # Conservative BF16 quantization margin (1/2 ULP on obs[..., 7] * 12 <= ~2.4%); FP32 stays penny-exact.
    eff_cash = (cash * 1.025 + 0.5) if obs.dtype == torch.bfloat16 else (cash + 1e-3)
    tw = obs[..., OWN_TOWERS_START:OWN_TOWERS_END].float().view(*obs.shape[:-1], NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
    is_dart = tw[..., 1] > 0.5
    is_farm = tw[..., 2] > 0.5
    is_ace = tw[..., 3] > 0.5
    p1 = torch.round(tw[..., 6] * 4.0).long().clamp(0, 4)
    p2 = torch.round(tw[..., 7] * 4.0).long().clamp(0, 4)

    can_p2_general = (p2 < 2) | ((p2 < 4) & (p1 <= 2))
    can_p2_brf = is_farm & (p1 == 4) & (p2 < 2)

    p2_idx = p2.clamp(0, 3)
    dart_tab, ace_tab, farm_tab = _get_p2_cost_tables(obs.device)
    dart_costs = dart_tab[p2_idx]
    ace_costs = ace_tab[p2_idx]
    farm_costs = farm_tab[p2_idx]

    eff_cash_s = eff_cash.unsqueeze(-1)
    dart_ok = is_dart & can_p2_general & (eff_cash_s >= dart_costs)
    ace_ok = is_ace & can_p2_general & (eff_cash_s >= ace_costs)
    brf_ok = can_p2_brf & (eff_cash_s >= farm_costs)
    if dead_ll_only:
        non_dead_subbrf_farm = (
            is_farm
            & (p1 < 4)
            & can_p2_general
            & ((p2 >= 1) | (cash.unsqueeze(-1) >= (DEAD_LL_UNCONV_CASH_THRESHOLD - 1e-2)))
            & (eff_cash_s >= farm_costs)
        )
        return (dart_ok | ace_ok | brf_ok | non_dead_subbrf_farm).any(dim=-1)
    return (dart_ok | ace_ok | brf_ok).any(dim=-1)


def configure_env_wait1_only(
    env: Any,
    wait1_only: bool,
    league_wait1_only: Sequence[bool],
    *,
    n_pfsp: int = 0,
) -> Tuple[bool, bool]:
    """
    Configures P0/P1 `wait1_only` mode on `env` and returns `(wait1_only_p0, wait1_only_p1)`.
    When `wait1_only` is True, `n_pfsp > 0`, at least one loaded league opponent has
    `wait1_only=False`, and `env` supports `set_wait1_only_split`, calls
    `env.set_wait1_only_split(True, False)` so `wait1_only=False` PFSP opponents retain
    `Wait4`/`Wait12` while P0 and SelfPlay P1 remain strictly `wait1_only=True`.
    """
    w1_p0 = bool(wait1_only)
    n_w1_true = sum(1 for f in league_wait1_only if bool(f))
    n_w1_false = sum(1 for f in league_wait1_only if not bool(f))
    if w1_p0 and int(n_pfsp) > 0 and n_w1_false > 0 and hasattr(env, "set_wait1_only_split"):
        env.set_wait1_only_split(True, False)
        print(
            f"[wait1_only] split=(p0=True, p1=False) active: "
            f"{n_w1_true} wait1_only=True opps, {n_w1_false} wait1_only=False opps "
            f"(SelfPlay P1 masked to wait1_only=True)",
            flush=True,
        )
        return True, False
    env.set_wait1_only(w1_p0)
    return w1_p0, w1_p0


_BIT_MASKS_24_CACHE: Dict[torch.device, torch.Tensor] = {}


def _get_bit_masks_24_cached(device: torch.device) -> torch.Tensor:
    cached = _BIT_MASKS_24_CACHE.get(device)
    if cached is not None:
        return cached
    bm = _make_bit_masks_24(device)
    _BIT_MASKS_24_CACHE[device] = bm
    return bm


def configure_env_forbid_subbrf_farm_p2(
    env: Any,
    learner_forbid: bool,
    league_forbid_list: Sequence[bool],
    n_pfsp: int = 0,
) -> Tuple[bool, bool]:
    """
    Configures P0/P1 `forbid_subbrf_farm_p2` mode on `env` and returns
    `(forbid_subbrf_p0, forbid_subbrf_p1_rust)`.
      - If `learner_forbid` is True:
        - When `n_pfsp > 0`, at least one loaded league opponent has `forbid=False`,
          and `env` supports `set_forbid_subbrf_farm_p2_split`, calls
          `env.set_forbid_subbrf_farm_p2_split(True, False)` and returns `(True, False)`
          so `forbid=False` PFSP opponents keep full Path-2 legality while P0, SelfPlay P1,
          and `forbid=True` PFSP slots are strictly masked.
        - Otherwise calls `env.set_forbid_subbrf_farm_p2(True)` (if supported) and returns
          `(True, True)`.
      - If `learner_forbid` is False:
        - Keeps Rust `(p0=False, p1=False)` and returns `(False, False)` so Python applies
          per-slot GPU masking ONLY for `forbid=True` PFSP opponents (e.g., exploiters
          running freely against `forbid_subbrf_farm_p2=True` farming defenders).
    """
    f_p0 = bool(learner_forbid)
    n_f_true = sum(1 for f in league_forbid_list if bool(f))
    n_f_false = sum(1 for f in league_forbid_list if not bool(f))
    if f_p0:
        if int(n_pfsp) > 0 and n_f_false > 0 and hasattr(env, "set_forbid_subbrf_farm_p2_split"):
            env.set_forbid_subbrf_farm_p2_split(True, False)
            print(
                f"[forbid_subbrf_farm_p2] split=(p0=True, p1=False) active: "
                f"{n_f_true} forbid=True opps, {n_f_false} forbid=False opps "
                f"(SelfPlay P1 & forbid=True PFSP slots masked on GPU)",
                flush=True,
            )
            return True, False
        if hasattr(env, "set_forbid_subbrf_farm_p2"):
            env.set_forbid_subbrf_farm_p2(True)
            return True, True
        if hasattr(env, "set_forbid_subbrf_farm_p2_split"):
            env.set_forbid_subbrf_farm_p2_split(True, True)
            return True, True
        return True, False
    if hasattr(env, "set_forbid_subbrf_farm_p2"):
        env.set_forbid_subbrf_farm_p2(False)
    elif hasattr(env, "set_forbid_subbrf_farm_p2_split"):
        env.set_forbid_subbrf_farm_p2_split(False, False)
    if int(n_pfsp) > 0 and n_f_true > 0:
        print(
            f"[forbid_subbrf_farm_p2] learner=False, p1_rust=False: "
            f"{n_f_true} forbid=True opps, {n_f_false} forbid=False opps "
            f"(forbid=True PFSP slots masked on GPU)",
            flush=True,
        )
    return False, False


def apply_subbrf_farm_p2_mask_gpu(
    tm: torch.Tensor,
    pm_p2_bits: torch.Tensor,
    pm_res_p2_bits: torch.Tensor,
    obs_priv: torch.Tensor,
    row_enable_mask: Optional[torch.Tensor] = None,
    *,
    bit_masks_24: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Static-shape, CUDA-Graph-safe GPU mask removing `UpgradeP2` (type 7 / ptr col 1) and
    `ReserveUpgradeP2` (type 19 / ptr col 13) legality for own BananaFarm slots strictly
    below BRF (`path1 < 4`), while preserving `4-0`/`4-1` BRFs, Dart/Ace towers, and all
    rows where `row_enable_mask` is False.

    Returns `(tm_out, new_pm_p2_bits, new_pm_res_p2_bits)`.
    """
    subbrf = detect_sub_brf_farm_slots(obs_priv)  # (B, 24) bool
    bm24 = bit_masks_24 if bit_masks_24 is not None else _get_bit_masks_24_cached(tm.device)
    subbrf_bits = (subbrf.to(torch.int32) * bm24.view(1, NUM_TOWER_SLOTS)).sum(dim=-1, dtype=torch.int32)
    keep_mask = ~subbrf_bits

    cleared_p2 = pm_p2_bits & keep_mask
    cleared_res_p2 = pm_res_p2_bits & keep_mask
    tm_out = tm.clone()

    if row_enable_mask is None:
        new_p2 = cleared_p2
        new_res_p2 = cleared_res_p2
        tm_out[:, 7] = tm_out[:, 7] & (new_p2 != 0)
        tm_out[:, 19] = tm_out[:, 19] & (new_res_p2 != 0)
    else:
        en = row_enable_mask.to(dtype=torch.bool, device=tm.device)
        if en.ndim == 0:
            en = en.expand(tm.shape[0])
        new_p2 = torch.where(en, cleared_p2, pm_p2_bits)
        new_res_p2 = torch.where(en, cleared_res_p2, pm_res_p2_bits)
        tm_out[:, 7] = torch.where(en, tm_out[:, 7] & (new_p2 != 0), tm_out[:, 7])
        tm_out[:, 19] = torch.where(en, tm_out[:, 19] & (new_res_p2 != 0), tm_out[:, 19])

    return tm_out, new_p2, new_res_p2


def _replace_pm_p2_cols(
    pm: torch.Tensor,
    new_p2: torch.Tensor,
    new_res_p2: torch.Tensor,
) -> torch.Tensor:
    """Returns a cloned `(B, V5_NUM_PTR_TYPES)` int32 ptr-mask tensor with cols 1 & 13 replaced."""
    pm_out = pm.clone()
    pm_out[:, 1] = new_p2
    pm_out[:, 13] = new_res_p2
    return pm_out


def build_pfsp_slot_tmask_and(
    *,
    forbid_farm: bool,
    disable_reserve: bool,
    wait1_only: bool,
    device: torch.device,
    num_types: int = V5_NUM_TYPES,
) -> torch.Tensor:
    """Builds the `(num_types,)` boolean AND-mask applied to a PFSP P1 opponent slot's `tm1`."""
    tm_row = torch.ones((int(num_types),), dtype=torch.bool, device=device)
    if forbid_farm:
        tm_row[4] = False
        tm_row[21] = False
    if disable_reserve:
        tm_row[18:24] = False
    if wait1_only:
        tm_row[1:3] = False
    return tm_row


def mask_selfplay_p1_tmask(
    tm1_sp: torch.Tensor,
    *,
    forbid_farm: bool,
    wait1_only: bool,
    inplace: bool = False,
) -> torch.Tensor:
    """Applies learner-side `forbid_farm` and `wait1_only` masks to SelfPlay P1 `tm1`."""
    out = tm1_sp if inplace else tm1_sp.clone()
    if forbid_farm:
        out[:, 4] = False
        out[:, 21] = False
    if wait1_only:
        out[:, 1:3] = False
    return out


def compute_masked_kl_anchor(
    cur_logits: torch.Tensor,
    anchor_logits: torch.Tensor,
    t_mask: torch.Tensor,
    *,
    reverse: bool = False,
    valid_grad: Optional[torch.Tensor] = None,
    n_vg: Optional[float] = None,
    nonwait_mult: float = 1.0,
    obs: Optional[torch.Tensor] = None,
    mask_subbrf_farm_p2: bool = False,
    dead_ll_only: bool = False,
    farm_conv_steer: float = 0.0,
    conv_steer_cash_gate: bool = False,
    p_anc_wait1_raw: Optional[torch.Tensor] = None,
    anc_p2_preprojected: bool = False,
) -> torch.Tensor:
    """
    NaN-safe masked KL divergence over legal Head-1 action types (`t_mask`).
      - Default (`reverse=False`): Forward KL `KL(pi_anchor || pi_cur)` (mode-covering).
      - Reverse (`reverse=True`):  Reverse KL `KL(pi_cur || pi_anchor)` (mode-seeking).
    Supports optional burn-in / round-cap masking (`valid_grad`, `n_vg`), optional
    non-Wait1 anchor up-weighting (`nonwait_mult > 1.0`) computed strictly from UNMODIFIED
    pre-mask `anchor_logits` (or `p_anc_wait1_raw` when `anchor_logits` was pre-projected at
    rollout time):
      `w = 1.0 + (nonwait_mult - 1.0) * (1.0 - p_anc_raw(Wait1)).clamp(0.0, 1.0)`
    optional `--kl-anchor-mask-subbrf-farm-p2` (and `--kl-anchor-dead-ll-only`), and optional
    `--kl-anchor-farm-conv-steer` (`R <= 18` anchor-only `PlaceFarm` -> `UpgradeP1` shift).
    """
    neg_inf = -1e9
    c_masked = cur_logits.float().masked_fill(~t_mask, neg_inf)
    a_raw = anchor_logits.float().masked_fill(~t_mask, neg_inf)
    need_nw = float(nonwait_mult) > 1.0
    if need_nw:
        if p_anc_wait1_raw is not None:
            p_anc_w1 = p_anc_wait1_raw.float().detach().clamp(0.0, 1.0)
        else:
            p_anc_w1 = F.softmax(a_raw, dim=-1)[..., 0].detach()
    else:
        p_anc_w1 = None

    steer_val = max(0.0, float(farm_conv_steer))
    do_obs_p2_mask = bool(mask_subbrf_farm_p2) and (not bool(anc_p2_preprojected))
    if do_obs_p2_mask or steer_val > 0.0:
        a_masked = a_raw.clone()
    else:
        a_masked = a_raw

    if do_obs_p2_mask:
        if obs is None:
            raise ValueError("obs is required when mask_subbrf_farm_p2=True in compute_masked_kl_anchor")
        if a_masked.shape[-1] > 7:
            has_non_subbrf_p2 = has_affordable_non_subbrf_p2_upgrade(obs, dead_ll_only=dead_ll_only)
            # Only suppress anchor UpgradeP2 (idx 7) when >=1 other legal action exists (e.g. Wait1)
            # so no row ever becomes all -1e9.
            suppress_p2 = t_mask[..., 7] & (~has_non_subbrf_p2) & (t_mask.sum(dim=-1) >= 2)
            a_masked[..., 7] = torch.where(
                suppress_p2,
                torch.full_like(a_masked[..., 7], neg_inf),
                a_masked[..., 7],
            )

    if steer_val > 0.0:
        if obs is None:
            raise ValueError("obs is required when farm_conv_steer > 0.0 in compute_masked_kl_anchor")
        if a_masked.shape[-1] > 6:
            defer_new_farm, has_sub30_farm = detect_farm_conv_defer_mask(
                obs,
                cash_gate=bool(conv_steer_cash_gate),
            )
            pen_place_farm = defer_new_farm & t_mask[..., 4] & (t_mask.sum(dim=-1) >= 2)
            a_masked[..., 4] = torch.where(
                pen_place_farm,
                a_masked[..., 4] - steer_val,
                a_masked[..., 4],
            )
            boost_upg_p1 = defer_new_farm & has_sub30_farm & t_mask[..., 6]
            a_masked[..., 6] = torch.where(
                boost_upg_p1,
                a_masked[..., 6] + steer_val,
                a_masked[..., 6],
            )

    log_p_cur = F.log_softmax(c_masked, dim=-1)
    log_p_anc = F.log_softmax(a_masked, dim=-1)
    if reverse:
        p_cur = log_p_cur.exp()
        kl_elem = torch.where(t_mask, p_cur * (log_p_cur - log_p_anc), torch.zeros_like(log_p_cur))
    else:
        p_anc = log_p_anc.exp()
        kl_elem = torch.where(t_mask, p_anc * (log_p_anc - log_p_cur), torch.zeros_like(log_p_anc))
    kl_per = kl_elem.sum(dim=-1).clamp_min(0.0)
    if need_nw and p_anc_w1 is not None:
        w = 1.0 + (float(nonwait_mult) - 1.0) * (1.0 - p_anc_w1).clamp(0.0, 1.0)
        eff_w = (valid_grad.float() * w) if valid_grad is not None else w
        return (kl_per * eff_w).sum() / eff_w.sum().clamp_min(1.0)
    if valid_grad is not None:
        vg_f = valid_grad.float()
        if n_vg is not None and n_vg > 0.0:
            return (kl_per * vg_f).sum() / max(float(n_vg), 1.0)
        return (kl_per * vg_f).sum() / vg_f.sum().clamp_min(1.0)
    return kl_per.mean()


def build_kl_anchor_valid_mask(
    obs: torch.Tensor,
    max_round: int,
    valid_grad: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """
    Combines optional GRU burn-in mask `valid_grad` with a per-token round cap (`round <= max_round`).
    Zero overhead when `max_round <= 0` (returns `valid_grad` unchanged).
    Uses exact `round = round(obs[:, 0] * 40.0)` matching `crates/btdb-sim/src/obs.rs` (`out[0] = round / 40.0`).
    """
    if int(max_round) <= 0:
        return valid_grad
    round_mask = (torch.round(obs[:, 0].float() * 40.0) <= float(max_round)).float()
    return round_mask if valid_grad is None else (valid_grad * round_mask)


def check_kl_anchor_conv_steer_r13_dead_code(
    *,
    kl_anchor_max_round: int,
    kl_anchor_farm_conv_steer: float,
    kl_anchor_conv_steer_cash_gate: bool,
    kl_anchor_enabled: bool = True,
) -> Tuple[bool, Optional[str]]:
    """
    External Council Audit Defect #3 hygiene guard:
    Detects when `--kl-anchor-conv-steer-cash-gate` or `--kl-anchor-farm-conv-steer > 0`
    is enabled while `0 < --kl-anchor-max-round < 13`. Because `build_kl_anchor_valid_mask`
    zeroes out the entire KL-to-anchor loss past `kl_anchor_max_round`, the R13..R18 Republic
    (`2-0 -> 3-0`, $3,200) conversion boost inside `compute_masked_kl_anchor` is silent dead code.

    Returns `(is_dead_code, warning_message_or_None)`. Pure metadata/warning helper with zero
    impact on forward/loss math or `sim_hash`.
    """
    max_r = int(kl_anchor_max_round)
    steer = float(kl_anchor_farm_conv_steer)
    cash_gate = bool(kl_anchor_conv_steer_cash_gate)
    if bool(kl_anchor_enabled) and (0 < max_r < 13) and (cash_gate or steer > 0.0):
        msg = (
            f"[V5-KL-ANCHOR][WARN] R13+ Republic conv-steer dead code: "
            f"kl_anchor_max_round={max_r} (< 13) disables the entire KL-to-anchor loss past R{max_r}, "
            f"so R13..R18 Republic (2-0->3-0, $3,200) cash-gate/conv-steer boost is 100% inactive "
            f"(kl_anchor_farm_conv_steer={steer:g}, kl_anchor_conv_steer_cash_gate={cash_gate}). "
            f"Set --kl-anchor-max-round 0 or >= 18 if R13+ Republic steering is intended."
        )
        return True, msg
    return False, None


def compute_masked_ptr_kl_anchor(
    cur_ptr_logits: torch.Tensor,
    anc_ptr_logits: torch.Tensor,
    ptr_mask: torch.Tensor,
    action_types: torch.Tensor,
    *,
    reverse: bool = False,
    valid_grad: Optional[torch.Tensor] = None,
    return_has_active: bool = False,
    obs: Optional[torch.Tensor] = None,
    mask_subbrf_farm_p2: bool = False,
    dead_ll_only: bool = False,
    farm_p1_bonus: float = 0.0,
    max_round: int = 0,
):
    """
    NaN-safe, zero-host-sync masked KL divergence on Head-2 24-slot tower pointer logits strictly for
    UpgradeP1 (6) and UpgradeP2 (7) tokens with `>= 2` legal slots (and `valid_grad > 0.5`).
    Optional anchor-only transforms (never alter real env masks or PPO rewards):
      - `mask_subbrf_farm_p2`: on `at == 7` (`UpgradeP2`), masks `anc_ptr_logits` at sub-BRF Farm
        slots (`is_farm & p1 < 4`, or un-convertible dead-LL only when `dead_ll_only=True`) to
        `-1e9` whenever `ptr_mask & (~target_farm)` has `>= 1` legal slot.
      - `farm_p1_bonus > 0.0`: on `at == 6` (`UpgradeP1`) and `round <= (max_round if >0 else 18)`,
        adds `+farm_p1_bonus` to `anc_ptr_logits` on legal Farm slots with `p1 in {0, 1, 2}`.
    Returns exact `0.0` (and zero gradient) when no tokens are active.
    """
    active = ((action_types == 6) | (action_types == 7)) & (ptr_mask.sum(dim=-1) >= 2)
    if valid_grad is not None:
        active = active & (valid_grad > 0.5)
    active_f = active.float()
    anc_eff = anc_ptr_logits.float()
    bonus_val = float(farm_p1_bonus)
    if mask_subbrf_farm_p2 or bonus_val > 0.0:
        if obs is None:
            raise ValueError(
                "obs is required when mask_subbrf_farm_p2=True or farm_p1_bonus > 0.0 in compute_masked_ptr_kl_anchor"
            )
        tw = obs[:, OWN_TOWERS_START:OWN_TOWERS_END].float().view(-1, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
        is_farm = tw[..., 2] > 0.5
        p1 = torch.round(tw[..., 6] * 4.0)
        if mask_subbrf_farm_p2:
            subbrf_farm = (
                detect_dead_ll_unconv_farm_slots(obs)
                if dead_ll_only
                else (is_farm & (p1 < 4.0))
            )
            has_non_subbrf_slot = (ptr_mask & (~subbrf_farm)).any(dim=-1)
            slot_suppress = (action_types == 7).unsqueeze(1) & has_non_subbrf_slot.unsqueeze(1) & subbrf_farm
            anc_eff = anc_eff.masked_fill(slot_suppress, -1e9)
        if bonus_val > 0.0:
            eff_max_round = int(max_round) if int(max_round) > 0 else 18
            round_ok = torch.round(obs[:, 0].float() * 40.0) <= float(eff_max_round)
            farm_p1_012 = is_farm & (p1 >= 0.0) & (p1 <= 2.0)
            bonus_mask = (action_types == 6).unsqueeze(1) & round_ok.unsqueeze(1) & ptr_mask & farm_p1_012
            anc_eff = anc_eff + bonus_mask.to(anc_eff.dtype) * bonus_val
    kl_val = compute_masked_kl_anchor(
        cur_ptr_logits,
        anc_eff,
        ptr_mask,
        reverse=reverse,
        valid_grad=active_f,
        n_vg=None,
        nonwait_mult=1.0,
    )
    if return_has_active:
        return kl_val, (active_f.sum() > 0.5).float()
    return kl_val


def compute_type_explore_eps(
    upd_step: int,
    eps_start: float,
    eps_end: float,
    anneal_start: int,
    anneal_end: int,
    total_updates: int,
) -> float:
    """Linear schedule for pure-RL uniform-legal action-type exploration epsilon."""
    es = max(0.0, min(1.0, float(eps_start)))
    if float(eps_end) < 0.0:
        return es
    ee = max(0.0, min(1.0, float(eps_end)))
    a_start = max(0, int(anneal_start))
    a_end = int(total_updates) if int(anneal_end) <= 0 else int(anneal_end)
    if upd_step <= a_start:
        return es
    if upd_step >= a_end:
        return ee
    frac = float(upd_step - a_start) / float(max(1, a_end - a_start))
    return max(0.0, min(1.0, es + (ee - es) * frac))


def compute_fork_prob(
    upd_step: int,
    prob_start: float,
    prob_end: float,
    anneal_start: int,
    anneal_end: int,
    total_updates: int,
    schedule: str = "linear",
) -> float:
    """Smooth linear/cosine annealing schedule for replay-fork probability."""
    ps = max(0.0, min(1.0, float(prob_start)))
    if float(prob_end) < 0.0:
        return ps
    pe = max(0.0, min(1.0, float(prob_end)))
    a_start = max(0, int(anneal_start))
    a_end = int(total_updates) if int(anneal_end) <= 0 else int(anneal_end)
    if upd_step <= a_start:
        return ps
    if upd_step >= a_end:
        return pe
    frac = float(upd_step - a_start) / float(max(1, a_end - a_start))
    sched = str(schedule).strip().lower()
    t = (0.5 * (1.0 - math.cos(math.pi * frac))) if sched == "cosine" else frac
    return max(0.0, min(1.0, ps + (pe - ps) * t))


_FORK_INCLUDE_BOTS_WARNED = False
_FORK_MATCH_MAP_WARNED = False


def _build_fork_snaps_by_slug(snaps: Sequence[Any]) -> Dict[str, List[Any]]:
    by_slug: Dict[str, List[Any]] = {}
    for sn in snaps:
        slug = str(getattr(sn, "map_slug", "") or "")
        if slug:
            by_slug.setdefault(slug, []).append(sn)
    return by_slug


def _set_env_fork_archive_compat(
    env: Any,
    snaps: Sequence[Any],
    prob: float,
    *,
    include_bots: bool = False,
    match_map: bool = False,
) -> None:
    """
    Sets or clears `env`'s replay-fork archive safely across both pre- and post-rebuild
    Rust `btdb_env` signatures (`include_bots` and `match_map` kwarg fallbacks).
    """
    global _FORK_INCLUDE_BOTS_WARNED, _FORK_MATCH_MAP_WARNED
    p_val = max(0.0, min(1.0, float(prob)))
    if p_val <= 0.0 or len(snaps) == 0:
        if hasattr(env, "clear_fork_archive"):
            env.clear_fork_archive()
        else:
            env.set_fork_archive([], 0.0)
        return
    snaps_list = list(snaps)
    if match_map:
        try:
            env.set_fork_archive(
                snaps_list,
                p_val,
                include_bots=bool(include_bots),
                match_map=True,
                drop_unmatched=True,
            )
            return
        except TypeError:
            if not _FORK_MATCH_MAP_WARNED:
                _FORK_MATCH_MAP_WARNED = True
                print(
                    "[WARN][V5-FORK] btdb_env.VecOffsideEnv.set_fork_archive does not yet accept "
                    "match_map=True; falling back without match_map.",
                    file=sys.stderr,
                    flush=True,
                )
    if include_bots:
        try:
            env.set_fork_archive(snaps_list, p_val, include_bots=True)
            return
        except TypeError:
            if not _FORK_INCLUDE_BOTS_WARNED:
                _FORK_INCLUDE_BOTS_WARNED = True
                print(
                    "[WARN][V5-FORK] btdb_env.VecOffsideEnv.set_fork_archive does not yet accept "
                    "include_bots=True; falling back to default set_fork_archive(snaps, prob).",
                    file=sys.stderr,
                    flush=True,
                )
    env.set_fork_archive(snaps_list, p_val)


def _interp_stage_val(v_start: float, v_end: float, frac: float, schedule: str = "linear") -> float:
    f = max(0.0, min(1.0, float(frac)))
    t = (0.5 * (1.0 - math.cos(math.pi * f))) if str(schedule).strip().lower() == "cosine" else f
    return float(v_start) + (float(v_end) - float(v_start)) * t


class ForkStageScheduler:
    """
    Hot-swappable multi-stage Reverse-Curriculum fork scheduler (`--fork-stages-json`).
    Pre-caches all archive snapshots at startup so per-update stage transitions run in < 1 ms
    with zero AdamW/Critic reset and zero CUDA-Graph re-capture.
    """

    def __init__(
        self,
        stages_cfg: Sequence[Mapping[str, Any]],
        *,
        default_schedule: str = "linear",
    ) -> None:
        if not stages_cfg:
            raise ValueError("ForkStageScheduler requires a non-empty list of stages")
        self.default_schedule = str(default_schedule).strip().lower() or "linear"
        self.stages: List[Dict[str, Any]] = []
        for idx, raw in enumerate(stages_cfg):
            st_u = int(raw["start_upd"])
            en_u = int(raw["end_upd"])
            if en_u < st_u:
                raise ValueError(f"Stage {idx} has end_upd={en_u} < start_upd={st_u}")
            prob_s = max(0.0, min(1.0, float(raw.get("prob_start", raw.get("prob", 0.0)))))
            prob_e = max(0.0, min(1.0, float(raw.get("prob_end", prob_s))))
            arch_specs: List[Dict[str, Any]] = []
            for a in raw.get("archives") or []:
                if isinstance(a, str):
                    arch_specs.append({"path": a, "weight": 1.0})
                else:
                    w_val = float(a.get("weight", 1.0))
                    if w_val > 0.0:
                        arch_specs.append({"path": str(a["path"]), "weight": w_val})
            eps_s = raw.get("type_explore_eps_start", raw.get("type_explore_eps"))
            eps_e = raw.get("type_explore_eps_end", eps_s)
            ent_s = raw.get("ent_coef_start", raw.get("ent_coef"))
            ent_e = raw.get("ent_coef_end", ent_s)
            rkl_s = raw.get("rev_kl_coef_start", raw.get("rev_kl_coef"))
            rkl_e = raw.get("rev_kl_coef_end", rkl_s)
            lrm_s = raw.get("lr_mult_start", raw.get("lr_mult"))
            lrm_e = raw.get("lr_mult_end", lrm_s)
            self.stages.append(
                {
                    "stage_idx": idx,
                    "name": str(raw.get("name", f"stage_{idx}")),
                    "start_upd": st_u,
                    "end_upd": en_u,
                    "schedule": str(raw.get("schedule", self.default_schedule)).strip().lower(),
                    "archives": arch_specs,
                    "prob_start": prob_s,
                    "prob_end": prob_e,
                    "type_explore_eps_start": (None if eps_s is None else max(0.0, min(1.0, float(eps_s)))),
                    "type_explore_eps_end": (None if eps_e is None else max(0.0, min(1.0, float(eps_e)))),
                    "ent_coef_start": (None if ent_s is None else float(ent_s)),
                    "ent_coef_end": (None if ent_e is None else float(ent_e)),
                    "rev_kl_coef_start": (None if rkl_s is None else max(0.0, float(rkl_s))),
                    "rev_kl_coef_end": (None if rkl_e is None else max(0.0, float(rkl_e))),
                    "lr_mult_start": (None if lrm_s is None else float(lrm_s)),
                    "lr_mult_end": (None if lrm_e is None else float(lrm_e)),
                }
            )
        self.stages.sort(key=lambda s: (s["start_upd"], s["end_upd"]))
        for idx, s in enumerate(self.stages):
            s["stage_idx"] = idx
        self.archive_cache: Dict[str, List[Any]] = {}
        self.stage_snaps: Dict[int, List[Any]] = {i: [] for i in range(len(self.stages))}

    @classmethod
    def from_json(cls, path: Union[str, Path], *, default_schedule: str = "linear") -> "ForkStageScheduler":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "stages" in raw:
            raw = raw["stages"]
        if not isinstance(raw, list):
            raise ValueError(f"Expected JSON list (or dict with 'stages' list) in {path}")
        return cls(raw, default_schedule=default_schedule)

    def any_type_explore_eps(self) -> bool:
        for s in self.stages:
            if (s["type_explore_eps_start"] is not None and s["type_explore_eps_start"] > 0.0) or (
                s["type_explore_eps_end"] is not None and s["type_explore_eps_end"] > 0.0
            ):
                return True
        return False

    def preload_archives(self, loader_fn: Any, *, rng_seed: int = 0) -> Dict[int, int]:
        """Loads each unique archive path once and builds weighted per-stage snapshot pools."""
        rng = np.random.default_rng(int(rng_seed))
        for s in self.stages:
            for a in s["archives"]:
                p_key = str(Path(a["path"]).resolve())
                if p_key not in self.archive_cache:
                    snaps = list(loader_fn(a["path"]))
                    self.archive_cache[p_key] = snaps

        counts: Dict[int, int] = {}
        for s in self.stages:
            st_idx = int(s["stage_idx"])
            specs = [a for a in s["archives"] if float(a["weight"]) > 0.0]
            if not specs:
                self.stage_snaps[st_idx] = []
                counts[st_idx] = 0
                continue
            if len(specs) == 1:
                p_key = str(Path(specs[0]["path"]).resolve())
                self.stage_snaps[st_idx] = list(self.archive_cache[p_key])
                counts[st_idx] = len(self.stage_snaps[st_idx])
                continue

            weights = np.array([float(a["weight"]) for a in specs], dtype=np.float64)
            probs = weights / float(weights.sum())
            pools = [self.archive_cache[str(Path(a["path"]).resolve())] for a in specs]
            non_empty = [(p, pl) for p, pl in zip(probs.tolist(), pools) if len(pl) > 0]
            if not non_empty:
                self.stage_snaps[st_idx] = []
                counts[st_idx] = 0
                continue
            p_vec = np.array([x[0] for x in non_empty], dtype=np.float64)
            p_vec /= float(p_vec.sum())
            pl_list = [x[1] for x in non_empty]
            raw_tot = max(int(math.ceil(len(pl) / max(pv, 1e-6))) for pv, pl in zip(p_vec.tolist(), pl_list))
            target_tot = min(max(sum(len(pl) for pl in pl_list), 1024), min(raw_tot, 8192))
            combined: List[Any] = []
            for pv, pl in zip(p_vec.tolist(), pl_list):
                cnt = max(1, int(round(target_tot * pv)))
                n_pl = len(pl)
                full_reps = cnt // n_pl
                rem = cnt % n_pl
                for _ in range(full_reps):
                    combined.extend(pl)
                if rem > 0:
                    idx_sel = rng.choice(n_pl, size=rem, replace=False)
                    combined.extend(pl[int(i)] for i in idx_sel)
            perm = rng.permutation(len(combined))
            self.stage_snaps[st_idx] = [combined[int(i)] for i in perm]
            counts[st_idx] = len(self.stage_snaps[st_idx])
        return counts

    def get_stage_snaps(self, stage_idx: int) -> List[Any]:
        return self.stage_snaps.get(int(stage_idx), [])

    def resolve(self, upd_step: int) -> Dict[str, Any]:
        u = int(upd_step)
        chosen: Optional[Dict[str, Any]] = None
        frac = 0.0
        for s in self.stages:
            if s["start_upd"] <= u < s["end_upd"]:
                chosen = s
                span = max(1, s["end_upd"] - s["start_upd"])
                frac = float(u - s["start_upd"]) / float(span)
                break
        if chosen is None:
            if u < self.stages[0]["start_upd"]:
                chosen = self.stages[0]
                frac = 0.0
            else:
                earlier = [s for s in self.stages if s["start_upd"] <= u]
                chosen = earlier[-1] if earlier else self.stages[-1]
                frac = 1.0

        sched = chosen["schedule"]
        fork_p = max(0.0, min(1.0, _interp_stage_val(chosen["prob_start"], chosen["prob_end"], frac, sched)))
        eps_val = (
            None
            if chosen["type_explore_eps_start"] is None
            else max(
                0.0,
                min(
                    1.0,
                    _interp_stage_val(
                        chosen["type_explore_eps_start"],
                        chosen["type_explore_eps_end"],
                        frac,
                        sched,
                    ),
                ),
            )
        )
        ent_val = (
            None
            if chosen["ent_coef_start"] is None
            else _interp_stage_val(chosen["ent_coef_start"], chosen["ent_coef_end"], frac, sched)
        )
        rkl_val = (
            None
            if chosen["rev_kl_coef_start"] is None
            else max(0.0, _interp_stage_val(chosen["rev_kl_coef_start"], chosen["rev_kl_coef_end"], frac, sched))
        )
        lrm_val = (
            None
            if chosen["lr_mult_start"] is None
            else _interp_stage_val(chosen["lr_mult_start"], chosen["lr_mult_end"], frac, sched)
        )
        return {
            "stage_idx": int(chosen["stage_idx"]),
            "stage_name": str(chosen["name"]),
            "frac": float(frac),
            "fork_prob": float(fork_p),
            "type_explore_eps": eps_val,
            "ent_coef": ent_val,
            "rev_kl_coef": rkl_val,
            "lr_mult": lrm_val,
            "archives": list(chosen["archives"]),
        }


def _masked_mixed_log_probs(
    logits: torch.Tensor,
    mask: torch.Tensor,
    explore_eps: Optional[Union[float, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Pure-RL legal-masked mixture distribution:
      `probs_mixed = (1 - eps) * softmax(masked_logits) + eps * unif(mask)`
    Returns `(log_probs_mixed, log_probs_raw, sample_logits)`.
    Exact bit-for-bit identity to `log_softmax(masked_logits)` when `explore_eps` is None or 0.0,
    and 100% CUDA-Graph-safe (zero host syncs) when `explore_eps` is a 0-D GPU tensor.
    """
    l = logits.float().masked_fill(~mask, -1e9)
    log_probs_raw = F.log_softmax(l, dim=-1)
    if explore_eps is None:
        return log_probs_raw, log_probs_raw, l
    if isinstance(explore_eps, (int, float)):
        eps_f = float(explore_eps)
        if eps_f <= 0.0:
            return log_probs_raw, log_probs_raw, l
        eps_f = min(1.0, eps_f)
        m_f = mask.float()
        unif = m_f / m_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        probs_mixed = (1.0 - eps_f) * log_probs_raw.exp() + eps_f * unif
        safe_probs = torch.where(mask, probs_mixed.clamp_min(1e-30), torch.ones_like(probs_mixed))
        log_probs_mix = safe_probs.log().masked_fill(~mask, -1e9)
        return log_probs_mix, log_probs_raw, log_probs_mix
    # 0-D tensor path (CUDA-Graph safe: no Python branch on tensor value)
    eps_t = explore_eps.to(dtype=torch.float32).clamp(0.0, 1.0)
    m_f = mask.float()
    unif = m_f / m_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    probs_mixed = (1.0 - eps_t) * log_probs_raw.exp() + eps_t * unif
    safe_probs = torch.where(mask, probs_mixed.clamp_min(1e-30), torch.ones_like(probs_mixed))
    log_probs_mix_raw = safe_probs.log().masked_fill(~mask, -1e9)
    is_active = eps_t > 0.0
    log_probs_mix = torch.where(is_active, log_probs_mix_raw, log_probs_raw)
    sample_logits = torch.where(is_active, log_probs_mix_raw, l)
    return log_probs_mix, log_probs_raw, sample_logits


def _masked_sample(
    logits: torch.Tensor,
    mask: torch.Tensor,
    greedy: bool = False,
    explore_eps: Optional[Union[float, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast sync-free Gumbel-max masked sampling -> `(action, logp)`."""
    if greedy:
        l = logits.float().masked_fill(~mask, -1e9)
        log_probs = F.log_softmax(l, dim=-1)
        act = l.argmax(dim=-1)
        logp = log_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1)
        return act, logp
    log_probs_mix, _, sample_logits = _masked_mixed_log_probs(logits, mask, explore_eps=explore_eps)
    noise = torch.empty_like(sample_logits).exponential_(1.0).clamp_min_(1e-9)
    act = (sample_logits - noise.log()).argmax(dim=-1)
    logp = log_probs_mix.gather(-1, act.unsqueeze(-1)).squeeze(-1)
    return act, logp


def _masked_sample_only(
    logits: torch.Tensor,
    mask: torch.Tensor,
    greedy: bool = False,
) -> torch.Tensor:
    l = logits.float().masked_fill(~mask, -1e9)
    if greedy:
        return l.argmax(dim=-1)
    noise = torch.empty_like(l).exponential_(1.0).clamp_min_(1e-9)
    return (l - noise.log()).argmax(dim=-1)


def _masked_logp_and_ent(
    logits: torch.Tensor,
    mask: torch.Tensor,
    actions: torch.Tensor,
    explore_eps: Optional[Union[float, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    log_probs_mix, log_probs_raw, _ = _masked_mixed_log_probs(logits, mask, explore_eps=explore_eps)
    probs_raw = log_probs_raw.exp()
    logp = log_probs_mix.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    ent = -(probs_raw * log_probs_raw.clamp_min(-1e6)).sum(dim=-1)
    return logp, ent


# ---- Batched V5 Action Selection (used by trainer & eval scoreboard) ----


def _select_map_summary(
    map_summaries: Optional[torch.Tensor],
    map_ids: Optional[torch.Tensor],
    batch_size: int,
) -> Optional[torch.Tensor]:
    if map_summaries is None:
        return None
    if map_summaries.ndim == 1:
        return map_summaries.unsqueeze(0).expand(batch_size, -1)
    if map_ids is not None:
        return map_summaries.index_select(0, map_ids)
    return map_summaries[0:1].expand(batch_size, -1)


@torch.no_grad()
def act_v5_batch(
    model: V5DFAGruPolicy,
    env: btdb_env.VecOffsideEnv,
    player_idx: int,
    env_indices_np: Optional[np.ndarray],
    obs_actor_gpu: torch.Tensor,         # (B, 1030) already sim2real-masked if enabled
    obs_priv_gpu: Optional[torch.Tensor],# (B, 1030) unmasked for critic (None -> skip critic)
    tmask_gpu: torch.Tensor,             # (B, 51) bool
    pmask_gpu: torch.Tensor,             # (B, 14) int32
    place_bits_gpu: torch.Tensor,        # oracle_ptr: (B, 3, 2) int64 | resunet_micro: (B, 3, 19) int64
    map_ids_gpu: torch.Tensor,           # (B,) int64
    awake_mask_gpu: Optional[torch.Tensor],  # (B,) bool; None => all awake
    h: torch.Tensor,                     # (1, B, gru_dim)
    hc: Optional[torch.Tensor],          # (1, B, gru_dim) or None
    bit_masks_64: torch.Tensor,
    bit_masks_24: torch.Tensor,
    bit_masks_16: torch.Tensor,
    oracle_static_keys: Optional[torch.Tensor] = None,
    oracle_cand_xy: Optional[torch.Tensor] = None,
    static_map_grid: Optional[torch.Tensor] = None,
    z_gpu: Optional[torch.Tensor] = None,
    greedy: bool = False,
    compute_logp: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    awake_mask_cpu: Optional[np.ndarray] = None,
    type_explore_eps: Optional[Union[float, torch.Tensor]] = None,
    map_summaries: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    """
    Batched V5 policy inference supporting BOTH `oracle_ptr` and `resunet_micro`, with exact
    Semi-MDP GRU freezing (`where(awake, h_new, h_in)`) on sleeping envs.
    Uses a single tiny D2H transfer of `at` + CPU `np.flatnonzero` to eliminate `torch.nonzero` syncs.
    """
    B = obs_actor_gpu.shape[0]
    dev = obs_actor_gpu.device
    use_cuda = dev.type == "cuda"

    ms_gpu = _select_map_summary(map_summaries, map_ids_gpu, B) if model.map_summary_dim > 0 else None
    if model.map_summary_dim > 0 and ms_gpu is None:
        raise ValueError("map_summary is required when map_summary_dim > 0")

    feats_act_e = None
    feats_priv_e = None
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
        if model.tower_encoder_mode == "decoupled_v1":
            if obs_priv_gpu is not None and hc is not None:
                feats_priv_e, feats_act_e = extract_decoupled_tower_features_dual(
                    obs_priv_gpu,
                    obs_actor_gpu,
                    model.farm_econ_luts,
                    sim2real=False,
                )
            else:
                feats_act_e = extract_decoupled_tower_features(obs_actor_gpu, model.farm_econ_luts)
        t_logits, h_out, h_cand = model.forward_actor_step(
            obs_actor_gpu, h, z=z_gpu, map_summary=ms_gpu, preextracted=feats_act_e, ptr_mask=pmask_gpu
        )
        if obs_priv_gpu is not None and hc is not None:
            raw_val, hc_cand = model.forward_critic_step(
                obs_priv_gpu, hc, z=z_gpu, map_summary=ms_gpu, preextracted=feats_priv_e
            )
            val = model.value_from_raw(raw_val)
        else:
            val = None
            hc_cand = hc

    if awake_mask_gpu is not None:
        aw3 = awake_mask_gpu.view(1, B, 1)
        h_new = torch.where(aw3, h_cand, h)
        hc_new = torch.where(aw3, hc_cand, hc) if (hc is not None and hc_cand is not None) else hc
        h_use = h_new.squeeze(0)
    else:
        h_new = h_cand
        hc_new = hc_cand
        h_use = h_out

    if compute_logp:
        at_g, lp_t = _masked_sample(t_logits, tmask_gpu, greedy=greedy, explore_eps=type_explore_eps)
    else:
        at_g = _masked_sample_only(t_logits, tmask_gpu, greedy=greedy)
        lp_t = None

    arg1_g = torch.zeros((B,), dtype=torch.int64, device=dev)
    arg2_g = torch.zeros((B,), dtype=torch.int64, device=dev)
    lp_ptr = torch.zeros((B,), dtype=torch.float32, device=dev) if compute_logp else None
    lp_p1 = torch.zeros((B,), dtype=torch.float32, device=dev) if compute_logp else None
    lp_p2 = torch.zeros((B,), dtype=torch.float32, device=dev) if compute_logp else None
    ptr_bits_sel = torch.zeros((B,), dtype=torch.int32, device=dev)
    place_bits_sel_w = 2 if model.spatial_arch == "oracle_ptr" else SPATIAL_WORDS
    place_bits_sel = torch.zeros((B, place_bits_sel_w), dtype=torch.int64, device=dev)
    micro_bits_sel = torch.zeros((B,), dtype=torch.int32, device=dev) if model.spatial_arch == "resunet_micro" else None

    # Single tiny D2H of at_g -> zero torch.nonzero GPU syncs!
    at_np = np.ascontiguousarray(at_g.cpu().numpy(), dtype=np.int64)
    arg1_np = np.zeros((B,), dtype=np.int64)
    arg2_np = np.zeros((B,), dtype=np.int64)

    if awake_mask_cpu is not None:
        aw_cpu = awake_mask_cpu
    elif awake_mask_gpu is not None:
        aw_cpu = awake_mask_gpu.cpu().numpy()
    else:
        aw_cpu = None

    if aw_cpu is not None:
        ptr_idx_np = np.flatnonzero(aw_cpu & (at_np >= V5_PTR_TYPE_START) & (at_np < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES))
        pl_idx_np = np.flatnonzero(aw_cpu & (at_np >= 3) & (at_np <= 5))
    else:
        ptr_idx_np = np.flatnonzero((at_np >= V5_PTR_TYPE_START) & (at_np < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES))
        pl_idx_np = np.flatnonzero((at_np >= 3) & (at_np <= 5))

    # 1. Pointer-targeted verbs (6..=19)
    slot_act_g = None
    if ptr_idx_np.size > 0:
        ptr_idx = torch.from_numpy(ptr_idx_np).to(dev, non_blocking=use_cuda)
        verbs = at_g.index_select(0, ptr_idx) - V5_PTR_TYPE_START
        p_bits = pmask_gpu.index_select(0, ptr_idx).gather(1, verbs.unsqueeze(1)).squeeze(1)
        p_mask = unpack_u32_bits_24(p_bits, bit_masks_24)
        pre_ptr_e = (
            index_select_own_tower_features(feats_act_e, ptr_idx)
            if (feats_act_e is not None and model.tower_encoder_mode == "decoupled_v1")
            else None
        )
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
            p_logits = model.tower_ptr_logits(
                h_use.index_select(0, ptr_idx),
                obs_actor_gpu.index_select(0, ptr_idx),
                verbs,
                preextracted=pre_ptr_e,
            )
        if compute_logp:
            slot_act_g, lp_s = _masked_sample(p_logits, p_mask, greedy=greedy)
            lp_ptr.index_copy_(0, ptr_idx, lp_s)
        else:
            slot_act_g = _masked_sample_only(p_logits, p_mask, greedy=greedy)
        arg1_g.index_copy_(0, ptr_idx, slot_act_g)
        ptr_bits_sel.index_copy_(0, ptr_idx, p_bits)

    # 2. Placement actions (3..=5)
    c_act_g = None
    m_act_g = None
    if pl_idx_np.size > 0:
        pl_idx = torch.from_numpy(pl_idx_np).to(dev, non_blocking=use_cuda)
        slots = at_g.index_select(0, pl_idx) - 3
        mids_p = map_ids_gpu.index_select(0, pl_idx)
        h_p = h_use.index_select(0, pl_idx)
        obs_p = obs_actor_gpu.index_select(0, pl_idx)
        pb_all = place_bits_gpu.index_select(0, pl_idx)  # (K, 3, W)
        pb_sel = pb_all.gather(1, slots.view(-1, 1, 1).expand(-1, 1, place_bits_sel_w)).squeeze(1)
        place_bits_sel.index_copy_(0, pl_idx, pb_sel)

        if model.spatial_arch == "oracle_ptr":
            assert oracle_static_keys is not None and oracle_cand_xy is not None
            cmask = unpack_u64_bits_128(pb_sel, bit_masks_64)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                o_logits = model.oracle_place_logits(h_p, obs_p, slots, mids_p, oracle_static_keys, oracle_cand_xy)
            if compute_logp:
                c_act_g, lp1 = _masked_sample(o_logits, cmask, greedy=greedy)
                lp_p1.index_copy_(0, pl_idx, lp1)
            else:
                c_act_g = _masked_sample_only(o_logits, cmask, greedy=greedy)
            arg1_g.index_copy_(0, pl_idx, c_act_g)
        else:
            assert static_map_grid is not None
            cmask = unpack_u64_bits_1200(pb_sel, bit_masks_64)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                c_logits, u0, t_emb = model.resunet_coarse_forward(
                    h_p, obs_p, slots, mids_p, static_map_grid, cmask
                )
            if compute_logp:
                c_act_g, lp1 = _masked_sample(c_logits, cmask, greedy=greedy)
                lp_p1.index_copy_(0, pl_idx, lp1)
            else:
                c_act_g = _masked_sample_only(c_logits, cmask, greedy=greedy)
            arg1_g.index_copy_(0, pl_idx, c_act_g)

            # Query exact 16-bit 4x4 micro mask on demand from Rust ONLY for the K placements
            e_idx_cpu = env_indices_np[pl_idx_np] if env_indices_np is not None else pl_idx_np.astype(np.int64)
            slots_cpu = (at_np[pl_idx_np] - 3).astype(np.int64)
            c_act_cpu = c_act_g.cpu().numpy().astype(np.int64)
            arg1_np[pl_idx_np] = c_act_cpu
            micro_u16 = np.empty((pl_idx_np.shape[0],), dtype=np.uint16)
            env.get_v5_micro_bits_into(player_idx, e_idx_cpu, slots_cpu, c_act_cpu, micro_u16)
            micro_i32 = torch.from_numpy(micro_u16.astype(np.int32)).to(dev, non_blocking=use_cuda)
            micro_mask = unpack_u16_bits_16(micro_i32, bit_masks_16)
            micro_bits_sel.index_copy_(0, pl_idx, micro_i32)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                m_logits = model.resunet_micro_logits(u0, h_p, t_emb, c_act_g)
            if compute_logp:
                m_act_g, lp2 = _masked_sample(m_logits, micro_mask, greedy=greedy)
                lp_p2.index_copy_(0, pl_idx, lp2)
            else:
                m_act_g = _masked_sample_only(m_logits, micro_mask, greedy=greedy)
            arg2_g.index_copy_(0, pl_idx, m_act_g)

    # Single tiny D2H of only the K sampled sub-head outputs (zero D2H when K == 0!)
    if slot_act_g is not None and c_act_g is not None and model.spatial_arch == "oracle_ptr":
        sub_cpu = torch.cat((slot_act_g, c_act_g), dim=0).cpu().numpy()
        n_ptr = ptr_idx_np.size
        arg1_np[ptr_idx_np] = sub_cpu[:n_ptr]
        arg1_np[pl_idx_np] = sub_cpu[n_ptr:]
    else:
        if slot_act_g is not None:
            arg1_np[ptr_idx_np] = slot_act_g.cpu().numpy()
        if c_act_g is not None and model.spatial_arch == "oracle_ptr":
            arg1_np[pl_idx_np] = c_act_g.cpu().numpy()
        if m_act_g is not None:
            arg2_np[pl_idx_np] = m_act_g.cpu().numpy()

    return {
        "at": at_g,
        "arg1": arg1_g,
        "arg2": arg2_g,
        "at_np": at_np,
        "arg1_np": arg1_np,
        "arg2_np": arg2_np,
        "lp_t": lp_t,
        "lp_ptr": lp_ptr,
        "lp_p1": lp_p1,
        "lp_p2": lp_p2,
        "val": val,
        "h": h_new,
        "hc": hc_new,
        "ptr_bits_sel": ptr_bits_sel,
        "place_bits_sel": place_bits_sel,
        "micro_bits_sel": micro_bits_sel,
        "t_logits": t_logits,
    }


# ---- Awake-Only Semi-MDP PackedSequence Plan Builder ----


def build_awake_packed_plan(
    done_cpu: np.ndarray,       # (T, L) bool  (episode ended AFTER step t)
    awake_in_cpu: np.ndarray,   # (T, L) bool  (player was awake AT step t)
    mb_idx: np.ndarray,         # (B_mb,) int64 env columns
) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast Rust-backed Semi-MDP PackedSequence plan builder over ONLY `awake_in == True` tokens
    in `mb_idx`, breaking segments whenever an episode ended (`done == True`) between consecutive
    awake steps.
    """
    T, _ = done_cpu.shape
    B = int(mb_idx.shape[0])
    if T == 0 or B == 0:
        return (
            0,
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
        )
    flat_src = np.empty((T * B,), dtype=np.int64)
    bs_arr = np.empty((T,), dtype=np.int64)
    isrc = np.empty((B,), dtype=np.int64)
    idst = np.empty((B,), dtype=np.int64)
    n_seg, n_init, max_len, total_tok = btdb_env.build_awake_packed_gru_plan_into(
        np.ascontiguousarray(done_cpu, dtype=np.bool_),
        np.ascontiguousarray(awake_in_cpu, dtype=np.bool_),
        np.ascontiguousarray(mb_idx, dtype=np.int64),
        flat_src,
        bs_arr,
        isrc,
        idst,
    )
    return (
        int(n_seg),
        flat_src[:total_tok].copy(),
        bs_arr[:max_len].copy(),
        isrc[:n_init].copy(),
        idst[:n_init].copy(),
    )


# ---- Optimizer & Checkpoint Helpers ----


def _is_critic_param(name: str) -> bool:
    return name.startswith("critic_")


def _make_adamw_groups(
    model: nn.Module,
    select_critic: bool,
    lr: float,
    weight_decay: float,
) -> Tuple[List[dict], List[nn.Parameter]]:
    decay, no_decay, all_p = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if _is_critic_param(name) != select_critic:
            continue
        all_p.append(p)
        if p.ndim >= 2 and weight_decay > 0.0:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "lr": lr, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
    return groups, all_p


def _sync_bf16_copy(src: V5DFAGruPolicy, dst: V5DFAGruPolicy) -> None:
    with torch.no_grad():
        for ps, pd in zip(src.parameters(), dst.parameters()):
            pd.data.copy_(ps.data)


def infer_ckpt_decoupled_ptr_query(
    ckpt: Optional[Mapping[str, Any]] = None,
    state_dict: Optional[Mapping[str, torch.Tensor]] = None,
) -> bool:
    if ckpt is not None and "decoupled_ptr_query" in ckpt and ckpt["decoupled_ptr_query"] is not None:
        return bool(ckpt["decoupled_ptr_query"])
    sd = state_dict if state_dict is not None else (ckpt.get("model") if ckpt is not None else None)
    if isinstance(sd, Mapping):
        return "ptr_query_dart.weight" in sd
    return False


def infer_ckpt_legal_target_cond(
    ckpt: Optional[Mapping[str, Any]] = None,
    state_dict: Optional[Mapping[str, torch.Tensor]] = None,
) -> bool:
    if ckpt is not None and "legal_target_cond" in ckpt and ckpt["legal_target_cond"] is not None:
        return bool(ckpt["legal_target_cond"])
    sd = state_dict if state_dict is not None else (ckpt.get("model") if ckpt is not None else None)
    if isinstance(sd, Mapping):
        return "actor_legal_target_res.weight" in sd
    return False


def adapt_v5_upgrade_state_dict(
    dst: V5DFAGruPolicy,
    sd: Mapping[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """
    Weight-preserving state_dict adapter for Cycle-7 Pure-RL upgrades:
      1. `decoupled_ptr_query`: copies legacy `ptr_query.{weight,bias}` identically into
         `ptr_query_dart`, `ptr_query_farm`, and `ptr_query_ace` (step-0 bit-exact parity).
      2. `legal_target_cond`: zero-initializes `actor_legal_target_res.{weight,bias}` when
         warm-starting from a legacy checkpoint without it (step-0 exact `0.0` drift).
    """
    out: Dict[str, torch.Tensor] = dict(sd)
    dst_sd = dst.state_dict()
    if bool(getattr(dst, "decoupled_ptr_query", False)):
        if "ptr_query.weight" in out and "ptr_query_dart.weight" not in out:
            pq_w = out.pop("ptr_query.weight")
            pq_b = out.pop("ptr_query.bias")
            for br in ("ptr_query_dart", "ptr_query_farm", "ptr_query_ace"):
                out[f"{br}.weight"] = pq_w.clone().to(dtype=dst_sd[f"{br}.weight"].dtype, device=pq_w.device)
                out[f"{br}.bias"] = pq_b.clone().to(dtype=dst_sd[f"{br}.bias"].dtype, device=pq_b.device)
    if bool(getattr(dst, "legal_target_cond", False)):
        if "actor_legal_target_res.weight" not in out:
            ref_t = next(iter(out.values()), dst_sd["actor_legal_target_res.weight"])
            out["actor_legal_target_res.weight"] = torch.zeros_like(
                dst_sd["actor_legal_target_res.weight"], device=ref_t.device
            )
            out["actor_legal_target_res.bias"] = torch.zeros_like(
                dst_sd["actor_legal_target_res.bias"], device=ref_t.device
            )
    return out


def _load_sd_inplace(dst: V5DFAGruPolicy, sd: Mapping[str, torch.Tensor]) -> None:
    sd_eff = adapt_state_dict_for_cand_map_summary(dst, adapt_v5_upgrade_state_dict(dst, sd))
    with torch.no_grad():
        for name, p in dst.named_parameters():
            if name in sd_eff:
                p.data.copy_(sd_eff[name], non_blocking=True)


def _infer_ckpt_map_summary_dim(ckpt: Mapping[str, Any]) -> int:
    if "map_summary_dim" in ckpt and ckpt["map_summary_dim"] is not None:
        return int(ckpt["map_summary_dim"])
    sd = ckpt.get("model") or {}
    for key in (
        "actor_map_res.fc1.weight",
        "actor_map_res.fc2.weight",
        "actor_map_proj.weight",
        "critic_map_res.fc1.weight",
        "critic_map_res.fc2.weight",
        "critic_map_proj.weight",
    ):
        t = sd.get(key)
        if t is not None and hasattr(t, "shape") and len(t.shape) == 2:
            return int(t.shape[1])
    return 0


def _infer_ckpt_tower_encoder_mode(ckpt: Mapping[str, Any]) -> str:
    return infer_tower_encoder_mode(ckpt=ckpt)


def save_v5_checkpoint(
    path: str,
    model: V5DFAGruPolicy,
    opt_actor: Optional[torch.optim.Optimizer],
    opt_critic: Optional[torch.optim.Optimizer],
    update: int,
    total_steps: int,
    sim_hash: str,
    extra: Optional[dict] = None,
    search_distill_opt: Optional[torch.optim.Optimizer] = None,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "arch": "v5_dfa_gru",
        "spatial_arch": model.spatial_arch,
        "tower_encoder_mode": str(getattr(model, "tower_encoder_mode", "flat")),
        "decoupled_ptr_query": bool(getattr(model, "decoupled_ptr_query", False)),
        "legal_target_cond": bool(getattr(model, "legal_target_cond", False)),
        "obs_dim": model.obs_dim,
        "has_ep_locked_feature": bool(getattr(model, "has_ep_locked_feature", False)),
        "num_types": model.num_types,
        "z_dim": model.z_dim,
        "hidden": model.hidden,
        "gru_dim": model.gru_dim,
        "ptr_dim": model.ptr_dim,
        "oracle_feat_dim": model.oracle_feat_dim,
        "spatial_feat_dim": model.spatial_feat_dim,
        "map_summary_dim": int(model.map_summary_dim),
        "map_summary_bottleneck": 0,
        "map_summary_layernorm": False,
        "vf_loss": model.vf_loss,
        "sim_hash": sim_hash,
        "sim_physics_version": str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown")),
        "v5_mask_version": V5_MASK_VERSION,
        "forbid_subbrf_farm_p2": False,
        "update": int(update),
        "total_steps": int(total_steps),
    }
    if opt_actor is not None:
        payload["opt_actor"] = opt_actor.state_dict()
    if opt_critic is not None:
        payload["opt_critic"] = opt_critic.state_dict()
    if search_distill_opt is not None:
        payload["search_distill_opt"] = search_distill_opt.state_dict()
    if extra:
        payload.update(extra)
    payload["forbid_subbrf_farm_p2"] = bool(payload.get("forbid_subbrf_farm_p2", False))
    tmp = str(p) + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, str(p))


def restore_search_distill_opt_from_ckpt(
    search_distill_opt: Optional[torch.optim.Optimizer],
    ckpt: Optional[Mapping[str, Any]],
    *,
    dims_matched: bool = True,
) -> bool:
    """
    Safely restores `search_distill_opt` state_dict from a checkpoint on `--resume`.
    Returns True if restored, False if skipped (legacy checkpoint missing key, dims changed,
    or param-group mismatch).
    """
    if search_distill_opt is None or ckpt is None or (not dims_matched):
        return False
    sd = ckpt.get("search_distill_opt")
    if not isinstance(sd, Mapping):
        return False
    try:
        saved_groups = sd.get("param_groups")
        if not isinstance(saved_groups, list) or len(saved_groups) != len(search_distill_opt.param_groups):
            print(
                "[V5-SEARCH][WARN] Skipping search_distill_opt restore: param_groups count mismatch "
                f"(ckpt={len(saved_groups) if isinstance(saved_groups, list) else 'invalid'} vs "
                f"cur={len(search_distill_opt.param_groups)}).",
                flush=True,
            )
            return False
        for gi, (sg, cg) in enumerate(zip(saved_groups, search_distill_opt.param_groups)):
            if not isinstance(sg, Mapping) or len(sg.get("params", ())) != len(cg.get("params", ())):
                print(
                    f"[V5-SEARCH][WARN] Skipping search_distill_opt restore: param_group[{gi}] length mismatch.",
                    flush=True,
                )
                return False
        cur_lr = [pg.get("lr") for pg in search_distill_opt.param_groups]
        cur_eps = [pg.get("eps") for pg in search_distill_opt.param_groups]
        search_distill_opt.load_state_dict(dict(sd))
        for pg, lr_v, eps_v in zip(search_distill_opt.param_groups, cur_lr, cur_eps):
            if lr_v is not None:
                pg["lr"] = lr_v
            if eps_v is not None:
                pg["eps"] = eps_v
        return True
    except Exception as exc:
        print(
            f"[V5-SEARCH][WARN] Failed to restore search_distill_opt from checkpoint ({exc}); "
            "starting fresh distill moments.",
            flush=True,
        )
        return False


def _adapt_v5_state_dict(
    sd: Dict[str, torch.Tensor],
    target_obs_dim: int = V5_OBS_DIM,
    z_dim: int = 4,
    allow_drop_ep_locked: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Zero-pad compatibility adapter for V5 checkpoints (e.g. `1030 -> 1102` or `1102 <-> 1103`):
    inserts zero columns for the new obs tail `[old_obs_dim..target_obs_dim)` BEFORE the
    trailing `z_dim` columns of `enc.0.weight` / `critic_enc.0.weight` (for `"flat"`) OR
    `enc_nontower.weight` / `critic_enc_nontower.weight` (for `"decoupled_v1"`, where
    `target_in = (target_obs_dim - 576) + z_dim`) so both unconditioned (`z=None`) and
    strategy-conditioned (`z!=0`) forward passes have exact `0.00e+00` logit drift!
    When `allow_drop_ep_locked=True` and `old_obs == target_obs_dim + 1`, cleanly drops the single
    `ep_locked_feature` column (which is identically `0.0` during unlocked play -> exact `0.00e+00` drift).
    """
    out = dict(sd)
    is_decoupled = ("enc_nontower.weight" in out) or ("enc_farm.weight" in out)
    if is_decoupled:
        target_eff_obs = int(target_obs_dim) - TOWERS_TOTAL_DIM
        keys = ("enc_nontower.weight", "critic_enc_nontower.weight")
    else:
        target_eff_obs = int(target_obs_dim)
        keys = ("enc.0.weight", "critic_enc.0.weight")
    target_in = target_eff_obs + int(z_dim)
    for key in keys:
        w = out.get(key)
        if w is None:
            continue
        old_in = int(w.shape[1])
        old_obs = old_in - int(z_dim)
        if old_obs < 0:
            raise ValueError(
                f"Cannot adapt {key}: shape={tuple(w.shape)} incompatible with z_dim={z_dim}"
            )
        if old_in < target_in:
            pad = torch.zeros((w.shape[0], target_in - old_in), dtype=w.dtype, device=w.device)
            if z_dim > 0:
                out[key] = torch.cat((w[:, :old_obs], pad, w[:, old_obs:]), dim=1).contiguous()
            else:
                out[key] = torch.cat((w, pad), dim=1).contiguous()
        elif allow_drop_ep_locked and old_obs == target_eff_obs + 1:
            if z_dim > 0:
                out[key] = torch.cat((w[:, :target_eff_obs], w[:, old_obs:]), dim=1).contiguous()
            else:
                out[key] = w[:, :target_eff_obs].contiguous()
    return out


def load_v5_model(
    path: str,
    device: torch.device,
    target_obs_dim: int = V5_OBS_DIM,
    expected_sim_hash: str = "",
    allow_hash_mismatch: bool = False,
    drop_ep_locked: bool = False,
    map_summary_dim: Optional[int] = None,
    decoupled_ptr_query: Optional[bool] = None,
    legal_target_cond: Optional[bool] = None,
) -> Tuple[V5DFAGruPolicy, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if expected_sim_hash:
        ckpt_hash = str(ckpt.get("sim_hash", ""))
        if ckpt_hash != expected_sim_hash:
            msg = (
                f"sim_hash mismatch for {path}: ckpt='{ckpt_hash or '<missing>'}' != "
                f"env='{expected_sim_hash}'"
            )
            if allow_hash_mismatch:
                print(f"[WARN] {msg} (--allow-hash-mismatch enabled)", file=sys.stderr, flush=True)
            else:
                raise ValueError(f"{msg} (pass --allow-hash-mismatch to override)")
    ckpt_mask_ver = str(ckpt.get("v5_mask_version", "") or "")
    if ckpt_mask_ver != V5_MASK_VERSION:
        msg = (
            f"v5_mask_version mismatch for {path}: ckpt='{ckpt_mask_ver or '<missing>'}' != "
            f"env='{V5_MASK_VERSION}'"
        )
        if allow_hash_mismatch:
            print(f"[WARN] {msg} (--allow-hash-mismatch enabled)", file=sys.stderr, flush=True)
        else:
            raise ValueError(f"{msg} (pass --allow-hash-mismatch to override)")
    ckpt_obs_dim = int(ckpt.get("obs_dim", target_obs_dim))
    ckpt_has_ep_locked = bool(ckpt.get("has_ep_locked_feature", False)) or (ckpt_obs_dim == V5_OBS_DIM + 1)
    z_dim = int(ckpt.get("z_dim", 4))
    ckpt_map_summary_dim = _infer_ckpt_map_summary_dim(ckpt)
    ckpt_tower_mode = _infer_ckpt_tower_encoder_mode(ckpt)
    ckpt_decoupled_pq = infer_ckpt_decoupled_ptr_query(ckpt=ckpt)
    ckpt_legal_tc = infer_ckpt_legal_target_cond(ckpt=ckpt)
    eff_decoupled_pq = ckpt_decoupled_pq if decoupled_ptr_query is None else (ckpt_decoupled_pq or bool(decoupled_ptr_query))
    eff_legal_tc = ckpt_legal_tc if legal_target_cond is None else (ckpt_legal_tc or bool(legal_target_cond))
    eff_map_summary_dim = (
        ckpt_map_summary_dim
        if map_summary_dim is None
        else max(int(map_summary_dim), ckpt_map_summary_dim)
    )
    if drop_ep_locked and ckpt_has_ep_locked and int(target_obs_dim) == V5_OBS_DIM:
        obs_dim = int(target_obs_dim)
        has_ep_locked = False
    else:
        obs_dim = max(ckpt_obs_dim, int(target_obs_dim))
        has_ep_locked = ckpt_has_ep_locked or (obs_dim == V5_OBS_DIM + 1)
    model = V5DFAGruPolicy(
        obs_dim=obs_dim,
        num_types=int(ckpt.get("num_types", V5_NUM_TYPES)),
        spatial_arch=str(ckpt.get("spatial_arch", "oracle_ptr")),
        z_dim=z_dim,
        hidden=int(ckpt.get("hidden", 512)),
        gru_dim=int(ckpt.get("gru_dim", 384)),
        ptr_dim=int(ckpt.get("ptr_dim", 64)),
        oracle_feat_dim=int(ckpt.get("oracle_feat_dim", V5_ORACLE_FEAT_DIM)),
        spatial_feat_dim=int(ckpt.get("spatial_feat_dim", SPATIAL_FEAT_DIM)),
        has_ep_locked_feature=has_ep_locked,
        map_summary_dim=eff_map_summary_dim,
        tower_encoder_mode=ckpt_tower_mode,
        decoupled_ptr_query=eff_decoupled_pq,
        legal_target_cond=eff_legal_tc,
    ).to(device)
    sd_adapted = _adapt_v5_state_dict(
        ckpt["model"],
        target_obs_dim=obs_dim,
        z_dim=z_dim,
        allow_drop_ep_locked=bool(drop_ep_locked and ckpt_has_ep_locked and obs_dim == V5_OBS_DIM),
    )
    sd_adapted = adapt_v5_upgrade_state_dict(model, sd_adapted)
    load_cand_map_summary_state_strict_compat(model, sd_adapted)
    return model, ckpt


@torch.no_grad()
def compute_rollout_farm_upgrade_breakdown(
    buf_obs: torch.Tensor,         # (T_act, N, obs_dim)
    buf_at: torch.Tensor,          # (T_act, N) int64
    buf_arg1: torch.Tensor,        # (T_act, N) int64
    aw_mask_cpu: np.ndarray,       # (T_act, N) bool
) -> Dict[str, Any]:
    """
    Exact transition-level Banana Farm upgrade & bank-collection breakdown computed in ONE vectorized
    GPU pass at the end of each rollout (zero per-step syncs).
    """
    aw_g = torch.from_numpy(np.ascontiguousarray(aw_mask_cpu)).to(device=buf_at.device, dtype=torch.bool)
    sel_mask = aw_g & ((buf_at == 6) | (buf_at == 7) | (buf_at == 17))
    idx_t, idx_n = torch.nonzero(sel_mask, as_tuple=True)
    if idx_t.numel() == 0:
        return {
            "upg_f_00_10": 0,
            "upg_f_10_20": 0,
            "upg_f_20_30": 0,
            "upg_f_30_40": 0,
            "upg_f_wasted_01_11": 0,
            "upg_f_wasted_21_31": 0,
            "upg_f_vb_x2": 0,
            "upg_f_bank_x3": 0,
            "upg_f_bia_x4": 0,
            "collect_bank_cnt": 0,
            "collect_bank_mean_fill": None,
            "upg_f_brf_41": 0,
            "upg_f_brf_42": 0,
        }
    obs_sel = buf_obs[idx_t, idx_n, OWN_TOWERS_START:OWN_TOWERS_END].reshape(-1, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
    sl = buf_arg1[idx_t, idx_n].clamp(0, NUM_TOWER_SLOTS - 1)
    ar = torch.arange(sl.numel(), device=sl.device)
    tw = obs_sel[ar, sl].float()
    is_f = (tw[:, 0] > 0.5) & (tw[:, 2] > 0.5)
    p1 = torch.round(tw[:, 6] * 4.0).long().clamp(0, 4)
    p2 = torch.round(tw[:, 7] * 4.0).long().clamp(0, 4)
    at_s = buf_at[idx_t, idx_n]

    is_u1 = (at_s == 6) & is_f
    is_u2 = (at_s == 7) & is_f
    is_cb = (at_s == 17) & is_f & (p2 >= 3)
    cb_fill_sum = torch.where(is_cb, tw[:, 10].clamp(0.0, 1.0), torch.zeros_like(tw[:, 10])).sum()

    packed = torch.stack(
        (
            (is_u1 & (p1 == 0)).sum().float(),
            (is_u1 & (p1 == 1)).sum().float(),
            (is_u1 & (p1 == 2)).sum().float(),
            (is_u1 & (p1 == 3)).sum().float(),
            (is_u2 & (p2 == 0) & (p1 <= 1)).sum().float(),
            (is_u2 & (p2 == 0) & ((p1 == 2) | (p1 == 3))).sum().float(),
            (is_u2 & (p2 == 1) & (p1 <= 3)).sum().float(),
            (is_u2 & (p2 == 2) & (p1 <= 2)).sum().float(),
            (is_u2 & (p2 == 3) & (p1 <= 2)).sum().float(),
            is_cb.sum().float(),
            cb_fill_sum.float(),
            (is_u2 & (p2 == 0) & (p1 == 4)).sum().float(),
            (is_u2 & (p2 == 1) & (p1 == 4)).sum().float(),
        )
    ).cpu().tolist()
    cb_cnt = int(round(packed[9]))
    return {
        "upg_f_00_10": int(round(packed[0])),
        "upg_f_10_20": int(round(packed[1])),
        "upg_f_20_30": int(round(packed[2])),
        "upg_f_30_40": int(round(packed[3])),
        "upg_f_wasted_01_11": int(round(packed[4])),
        "upg_f_wasted_21_31": int(round(packed[5])),
        "upg_f_vb_x2": int(round(packed[6])),
        "upg_f_bank_x3": int(round(packed[7])),
        "upg_f_bia_x4": int(round(packed[8])),
        "collect_bank_cnt": cb_cnt,
        "collect_bank_mean_fill": (round(float(packed[10]) / float(cb_cnt), 4) if cb_cnt > 0 else None),
        "upg_f_brf_41": int(round(packed[11])),
        "upg_f_brf_42": int(round(packed[12])),
    }


def compute_pfsp_probs_with_mix(
    raw_weights: np.ndarray,
    floor: float = 0.005,
    uniform_mix: float = 0.05,
) -> np.ndarray:
    """
    Converts raw PFSP weights to sampling probabilities with a low pre-norm floor (`0.005`,
    preventing premature uniform collapse at >=78% WR) followed by post-norm uniform mixing
    (`(1 - u) * p + u / K`, preserving anti-forgetting coverage without drowning hard opponents).
    """
    w = np.asarray(raw_weights, dtype=np.float64)
    k = int(w.size)
    if k == 0:
        return np.empty((0,), dtype=np.float64)
    fl = float(max(floor, 1e-12))
    w = np.maximum(fl, np.nan_to_num(w, nan=fl, posinf=1.0, neginf=fl))
    p = w / float(w.sum())
    u = float(np.clip(uniform_mix, 0.0, 1.0))
    p = (1.0 - u) * p + u * (1.0 / float(k))
    return p / float(p.sum())


PFSP_INIT_WEIGHTS_ALLOWED_KEYS = frozenset((
    "schema",
    "created_utc",
    "notes",
    "description",
    "meta",
    "pool_count",
    "pool_size",
    "pool_names",
    "active_counts",
    "regime_scoped",
    "single_cap_off",
    "single_cap_l4",
    "single_cap_long4",
    "single_cap_mm",
    "weights",
    "pooled_weights",
    "off_weights",
    "weights_off",
    "offside_weights",
    "mm_weights",
    "weights_mm",
    "multimap_weights",
    "long4_weights",
    "weights_l4",
    "l4_weights",
))


def _validate_single_cap_value(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Invalid {name}={val!r}: expected float in (0.0, 1.0].")
    f = float(val)
    if (not math.isfinite(f)) or f <= 0.0 or f > 1.0:
        raise ValueError(f"Invalid {name}={val!r}: must satisfy 0.0 < cap <= 1.0.")
    return f


def validate_pfsp_mode_regime_scoped(pfsp_mode: str, pfsp_regime_scoped: bool) -> None:
    """Reject incompatible `--pfsp-mode nash` + `pfsp_regime_scoped=True` combinations fast."""
    if str(pfsp_mode) == "nash" and bool(pfsp_regime_scoped):
        raise ValueError(
            "--pfsp-mode nash is incompatible with pfsp_regime_scoped=True "
            "(regime-scoped sub-simplex projection is implemented for --pfsp-mode nash_adapt, "
            "not static nash; failing fast instead of silently ignoring)."
        )


def load_and_validate_pfsp_init_weights(
    iw_data: Mapping[str, Any],
    *,
    league_names: Sequence[str],
    default_single_cap: float = 0.28,
    default_regime_scoped: bool = False,
    allow_unknown_keys: bool = False,
    pfsp_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Validates `--pfsp-init-weights-json` payloads strictly against `PFSP_INIT_WEIGHTS_ALLOWED_KEYS`,
    checks per-regime `single_cap` bounds (`0.0 < cap <= 1.0`), rejects unknown/typo'd opponent
    keys inside weight dicts (unless `allow_unknown_keys=True`), and rejects all-zero regime dicts
    when `regime_scoped=True`.
    """
    if not isinstance(iw_data, Mapping):
        raise ValueError(f"pfsp_init_weights_json root must be a JSON object, got {type(iw_data).__name__}.")

    unknown_top = sorted(set(str(k) for k in iw_data.keys()) - PFSP_INIT_WEIGHTS_ALLOWED_KEYS)
    if unknown_top:
        raise ValueError(
            f"Unknown/typo'd top-level key(s) in --pfsp-init-weights-json: {unknown_top}. "
            f"Allowed keys: {sorted(PFSP_INIT_WEIGHTS_ALLOWED_KEYS)}"
        )

    cap_def = _validate_single_cap_value(default_single_cap, "pfsp_nash_single_cap")
    cap_off = cap_def
    cap_l4 = cap_def
    cap_mm = cap_def

    if iw_data.get("single_cap_off") is not None:
        cap_off = _validate_single_cap_value(iw_data["single_cap_off"], "single_cap_off")
    has_l4 = iw_data.get("single_cap_l4") is not None
    has_long4 = iw_data.get("single_cap_long4") is not None
    if has_l4 and has_long4:
        c1 = _validate_single_cap_value(iw_data["single_cap_l4"], "single_cap_l4")
        c2 = _validate_single_cap_value(iw_data["single_cap_long4"], "single_cap_long4")
        if abs(c1 - c2) > 1e-9:
            raise ValueError(
                f"Conflicting single_cap_l4={c1} and single_cap_long4={c2} in --pfsp-init-weights-json."
            )
        cap_l4 = c1
    elif has_l4:
        cap_l4 = _validate_single_cap_value(iw_data["single_cap_l4"], "single_cap_l4")
    elif has_long4:
        cap_l4 = _validate_single_cap_value(iw_data["single_cap_long4"], "single_cap_long4")
    if iw_data.get("single_cap_mm") is not None:
        cap_mm = _validate_single_cap_value(iw_data["single_cap_mm"], "single_cap_mm")

    regime_scoped = bool(default_regime_scoped) or bool(iw_data.get("regime_scoped", False))
    if pfsp_mode is not None:
        validate_pfsp_mode_regime_scoped(pfsp_mode, regime_scoped)
    league_set = set(str(nm) for nm in league_names)

    parsed: Dict[str, Dict[str, float]] = {
        "weights": {},
        "off_weights": {},
        "mm_weights": {},
        "long4_weights": {},
    }
    for dst_key, key_list in (
        ("weights", ("weights", "pooled_weights")),
        ("off_weights", ("off_weights", "weights_off", "offside_weights")),
        ("mm_weights", ("mm_weights", "weights_mm", "multimap_weights")),
        ("long4_weights", ("long4_weights", "weights_l4", "l4_weights")),
    ):
        for k_w in key_list:
            if k_w not in iw_data or iw_data[k_w] is None:
                continue
            blk = iw_data[k_w]
            if not isinstance(blk, Mapping):
                raise ValueError(
                    f"--pfsp-init-weights-json key {k_w!r} must be a dict mapping opponent->weight, "
                    f"got {type(blk).__name__}."
                )
            if league_set and (not allow_unknown_keys):
                unknown_opps = sorted(str(lb) for lb in blk.keys() if str(lb) not in league_set)
                if unknown_opps:
                    raise ValueError(
                        f"Unknown/typo'd opponent name(s) in --pfsp-init-weights-json[{k_w!r}]: {unknown_opps}. "
                        f"Pass --pfsp-allow-unknown-keys to bypass strict validation."
                    )
            for lb, w in blk.items():
                if isinstance(w, bool) or not isinstance(w, (int, float)):
                    raise ValueError(f"Non-numeric weight in {k_w}[{lb!r}]: {w!r}")
                wf = float(w)
                if (not math.isfinite(wf)) or wf < 0.0:
                    raise ValueError(f"Invalid weight in {k_w}[{lb!r}]: {w!r} (must be finite and >= 0.0)")
                parsed[dst_key][str(lb)] = wf
            if regime_scoped:
                active_sum = sum(
                    w for lb, w in parsed[dst_key].items() if (not league_set or lb in league_set)
                )
                if active_sum <= 0.0:
                    raise ValueError(
                        f"--pfsp-init-weights-json[{k_w!r}] sums to {active_sum} <= 0.0 "
                        f"under pfsp_regime_scoped=True (all-zero regime dict); "
                        "refusing to silently fall back to uniform."
                    )
            break

    return {
        "regime_scoped": regime_scoped,
        "single_cap_default": cap_def,
        "single_cap_off": cap_off,
        "single_cap_l4": cap_l4,
        "single_cap_mm": cap_mm,
        **parsed,
    }


def update_pfsp_episode_stats(
    l_idx: int,
    sc_pf: float,
    *,
    ep_map_id: int,
    ep_was_forked: bool,
    is_l4_slot: bool,
    offside_map_ids: Collection[int],
    long4_map_ids: Collection[int],
    pfsp_offside_track: bool,
    pfsp_offside_slots: int,
    pfsp_long4_slots: int,
    league_games: List[float],
    league_wins: List[float],
    league_ema_wr: List[float],
    league_games_r1: List[float],
    league_wins_r1: List[float],
    league_games_fork: List[float],
    league_wins_fork: List[float],
    league_offside_games: List[float],
    league_offside_ema_wr: List[float],
    league_long4_games: List[float],
    league_long4_ema_wr: List[float],
    league_non_offside_games: List[float],
    league_non_offside_ema_wr: List[float],
    league_long4_fork_skipped: Optional[List[int]] = None,
    league_non_offside_fork_skipped: Optional[List[int]] = None,
) -> bool:
    """
    Updates per-opponent PFSP episode statistics on episode completion.
    Gates `league_offside_{games,ema_wr}`, `league_long4_{games,ema_wr}`, AND
    `league_non_offside_{games,ema_wr}` strictly on pure-R1 episodes (`not ep_was_forked`) so
    fork wins never bias pure-R1 Offside / Long-4 / Multi-Map EMAs. Returns True if a forked
    Long-4 episode EMA update was skipped.
    """
    league_games[l_idx] += 1.0
    league_wins[l_idx] += sc_pf
    eff_a_v5 = max(0.02, 1.0 / float(league_games[l_idx]))
    league_ema_wr[l_idx] = (1.0 - eff_a_v5) * league_ema_wr[l_idx] + eff_a_v5 * sc_pf

    skipped_l4_fork = False
    if ep_was_forked:
        league_games_fork[l_idx] += 1.0
        league_wins_fork[l_idx] += sc_pf
        if pfsp_long4_slots > 0 and ep_map_id in long4_map_ids:
            skipped_l4_fork = True
            if league_long4_fork_skipped is not None and l_idx < len(league_long4_fork_skipped):
                league_long4_fork_skipped[l_idx] += 1
        if (ep_map_id not in offside_map_ids) and (not is_l4_slot):
            if league_non_offside_fork_skipped is not None and l_idx < len(league_non_offside_fork_skipped):
                league_non_offside_fork_skipped[l_idx] += 1
    else:
        league_games_r1[l_idx] += 1.0
        league_wins_r1[l_idx] += sc_pf
        if (pfsp_offside_track or pfsp_offside_slots > 0) and ep_map_id in offside_map_ids:
            league_offside_games[l_idx] += 1.0
            eff_a_off = max(0.04, 1.0 / float(league_offside_games[l_idx]))
            league_offside_ema_wr[l_idx] = (
                (1.0 - eff_a_off) * league_offside_ema_wr[l_idx]
                + eff_a_off * sc_pf
            )
        if pfsp_long4_slots > 0 and ep_map_id in long4_map_ids:
            league_long4_games[l_idx] += 1.0
            eff_a_l4 = max(0.03, 1.0 / float(league_long4_games[l_idx]))
            league_long4_ema_wr[l_idx] = (
                (1.0 - eff_a_l4) * league_long4_ema_wr[l_idx]
                + eff_a_l4 * sc_pf
            )
        if (ep_map_id not in offside_map_ids) and (not is_l4_slot):
            league_non_offside_games[l_idx] += 1.0
            eff_a_mm = max(0.02, 1.0 / float(league_non_offside_games[l_idx]))
            league_non_offside_ema_wr[l_idx] = (
                (1.0 - eff_a_mm) * league_non_offside_ema_wr[l_idx]
                + eff_a_mm * sc_pf
            )
    return skipped_l4_fork


def compute_nash_adapt_probs(
    base_probs: np.ndarray,
    ema_wrs: np.ndarray,
    games: np.ndarray,
    solved_wr: float = 0.88,
    solved_min_games: int = 40,
    solved_cap: float = 0.08,
    hard_wr: float = 0.65,
    hard_min_games: int = 20,
    hard_boost: float = 2.0,
    single_cap: float = 0.28,
    min_floor: float = 0.01,
    ema_offside_wrs: Optional[np.ndarray] = None,
    games_offside: Optional[np.ndarray] = None,
    offside_min_games: int = 10,
    min_games_explore: int = 0,
    continuous_severity: bool = False,
    active_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Adaptive Nash PFSP (`--pfsp-mode nash_adapt`):
      - Starts from `p = base_probs.copy()` (exact `payoff_json` Nash weights).
      - Optionally merges Offside-specific R1 EMA win rates via worst-case
        `eff_ema = min(ema, ema_offside)` whenever `games_offside >= offside_min_games`.
      - For each opponent `i`:
          * Solved (`games[i] >= solved_min_games` and `eff_ema[i] > solved_wr`):
              caps `p[i] <= solved_cap` (stops wasting GPU on already-solved threats).
          * Hard/collapsing (`games[i] >= hard_min_games` and `eff_ema[i] < hard_wr`):
              boosts `p[i]` to `min(eff_cap, max(p[i] * hard_boost, solved_cap))` so forgotten/collapsing
              threats immediately recover mass up to `single_cap`.
          * Under-explored (`min_games_explore > 0` and `games[i] < min_games_explore`):
              boosts `p[i]` to at least `min(eff_cap, 1.5 / K)` so no opponent starves at `n=0`.
      - Proportionally shrinks lower-bound excess above `eff_floor` when `sum(lo) > 1.0`
        (never wiping hard-opponent lower bounds back to `eff_floor`) and projects onto the
        bounded simplex via multiplicative scaling `clip(p_pos * exp(log_s), lo, hi)` so
        `sum(p) == 1.0` exact with zero NaNs and exact cold-start parity.
    """
    cap_val = _validate_single_cap_value(single_cap, "single_cap")
    p_raw = np.asarray(base_probs, dtype=np.float64).reshape(-1)
    k = int(p_raw.size)
    if k == 0:
        return np.empty((0,), dtype=np.float64)
    if active_mask is not None:
        am_check = np.asarray(active_mask, dtype=np.bool_).reshape(-1)
        if int(am_check.size) != k:
            raise ValueError(
                f"compute_nash_adapt_probs active_mask length mismatch: base_probs={k}, active_mask={am_check.size}"
            )
        if not bool(am_check.any()):
            raise ValueError(
                "compute_nash_adapt_probs: active_mask is all-False (0 active opponents); "
                "refusing to silently ignore active_mask."
            )
    if k == 1:
        if cap_val < 1.0 - 1e-12:
            warn_msg = (
                f"[PFSP-WARN] compute_nash_adapt_probs: single_cap={cap_val:.4f} < 1/K_act=1.0000 "
                "(K_act=1) -> UNIFORM COLLAPSE (clamping safely to 1.0000)."
            )
            print(warn_msg, flush=True)
            warnings.warn(warn_msg, RuntimeWarning, stacklevel=2)
        return np.array([1.0], dtype=np.float64)

    ema = np.asarray(ema_wrs, dtype=np.float64).reshape(-1)
    g = np.asarray(games, dtype=np.float64).reshape(-1)
    if int(ema.size) != k or int(g.size) != k:
        raise ValueError(
            f"compute_nash_adapt_probs length mismatch: base_probs={k}, ema_wrs={ema.size}, games={g.size}"
        )

    if active_mask is not None:
        am = am_check
        if not bool(am.all()):
            eo_sub = None
            go_sub = None
            if ema_offside_wrs is not None and games_offside is not None:
                eo_arr = np.asarray(ema_offside_wrs, dtype=np.float64).reshape(-1)
                go_arr = np.asarray(games_offside, dtype=np.float64).reshape(-1)
                if int(eo_arr.size) != k or int(go_arr.size) != k:
                    raise ValueError(
                        f"compute_nash_adapt_probs offside length mismatch: base_probs={k}, "
                        f"ema_offside_wrs={eo_arr.size}, games_offside={go_arr.size}"
                    )
                eo_sub = eo_arr[am]
                go_sub = go_arr[am]
            sub_out = compute_nash_adapt_probs(
                p_raw[am],
                ema[am],
                g[am],
                solved_wr=solved_wr,
                solved_min_games=solved_min_games,
                solved_cap=solved_cap,
                hard_wr=hard_wr,
                hard_min_games=hard_min_games,
                hard_boost=hard_boost,
                single_cap=single_cap,
                min_floor=min_floor,
                ema_offside_wrs=eo_sub,
                games_offside=go_sub,
                offside_min_games=offside_min_games,
                min_games_explore=min_games_explore,
                continuous_severity=continuous_severity,
                active_mask=None,
            )
            out_full = np.zeros((k,), dtype=np.float64)
            out_full[am] = sub_out
            return out_full

    p = np.maximum(0.0, np.nan_to_num(p_raw, nan=0.0, posinf=1.0, neginf=0.0)).copy()
    p_sum = float(p.sum())
    if p_sum > 0.0:
        p /= p_sum
    else:
        p.fill(1.0 / float(k))

    ema = np.clip(np.nan_to_num(ema, nan=0.5, posinf=1.0, neginf=0.0), 0.0, 1.0)
    g = np.maximum(0.0, np.nan_to_num(g, nan=0.0, posinf=1e9, neginf=0.0))

    eff_ema = ema.copy()
    if ema_offside_wrs is not None and games_offside is not None:
        eo = np.clip(
            np.nan_to_num(np.asarray(ema_offside_wrs, dtype=np.float64).reshape(-1), nan=0.5, posinf=1.0, neginf=0.0),
            0.0,
            1.0,
        )
        go = np.maximum(
            0.0,
            np.nan_to_num(np.asarray(games_offside, dtype=np.float64).reshape(-1), nan=0.0, posinf=1e9, neginf=0.0),
        )
        if int(eo.size) != k or int(go.size) != k:
            raise ValueError(
                f"compute_nash_adapt_probs offside length mismatch: base_probs={k}, "
                f"ema_offside_wrs={eo.size}, games_offside={go.size}"
            )
        mask_o = go >= float(offside_min_games)
        eff_ema[mask_o] = np.minimum(eff_ema[mask_o], eo[mask_o])

    eff_floor = float(min(max(float(min_floor), 0.0), 0.5 / float(k)))
    min_feasible_cap = 1.0 / float(k)
    if cap_val < min_feasible_cap - 1e-12:
        warn_msg = (
            f"[PFSP-WARN] compute_nash_adapt_probs: single_cap={cap_val:.4f} < 1/K_act={min_feasible_cap:.4f} "
            f"(K_act={k}) -> UNIFORM COLLAPSE across all {k} active opponents "
            f"(clamping safely to {min_feasible_cap:.4f})."
        )
        print(warn_msg, flush=True)
        warnings.warn(warn_msg, RuntimeWarning, stacklevel=2)
    eff_cap = float(min(1.0, max(cap_val, min_feasible_cap + 1e-6)))
    eff_solved_cap = float(min(eff_cap, max(eff_floor, float(solved_cap))))

    lo = np.full((k,), eff_floor, dtype=np.float64)
    hi = np.full((k,), eff_cap, dtype=np.float64)
    is_solved = (g >= float(solved_min_games)) & (eff_ema > float(solved_wr))
    is_hard = (~is_solved) & (g >= float(hard_min_games)) & (eff_ema < float(hard_wr))
    explore_min = max(0, int(min_games_explore))

    if continuous_severity:
        # Smooth continuous severity (Cycle-7 fix for binary `is_hard` lo-crowding wall):
        # Never forces `lo[i] >= 0.08` on 16 opponents at once; allocates mass quadratically
        # with `(0.72 - eff_ema) / 0.52` while keeping `[eff_floor, eff_cap]` & exploration floor.
        vis_min = float(min(max(1, int(hard_min_games)), max(1, int(offside_min_games))))
        visited = g >= vis_min
        sev = np.where(
            visited,
            np.clip((0.72 - eff_ema) / 0.52, 0.0, 1.0) ** 2,
            0.0,
        )
        sev_sum = float(sev.sum())
        if sev_sum > 1e-12:
            p = 0.35 * p + 0.65 * (sev / sev_sum)
        for i in range(k):
            if bool(is_solved[i]):
                p[i] = min(float(p[i]), eff_solved_cap)
                hi[i] = eff_solved_cap
            if explore_min > 0 and float(g[i]) < float(explore_min):
                p[i] = max(float(p[i]), min(eff_cap, 1.5 / float(k)))
                lo[i] = min(hi[i], max(lo[i], min(eff_cap, 0.75 / float(k))))
    else:
        for i in range(k):
            if bool(is_solved[i]):
                p[i] = min(float(p[i]), eff_solved_cap)
                hi[i] = eff_solved_cap
            elif bool(is_hard[i]):
                boosted = min(eff_cap, max(float(p[i]) * float(hard_boost), eff_solved_cap))
                p[i] = boosted
                lo[i] = max(eff_floor, boosted)
            if explore_min > 0 and float(g[i]) < float(explore_min):
                p[i] = max(float(p[i]), min(eff_cap, 1.5 / float(k)))
                lo[i] = min(hi[i], max(lo[i], min(eff_cap, 0.75 / float(k))))

    # Ensure simplex feasibility `sum(lo) <= 1.0 <= sum(hi)` in edge cases (e.g. all solved / many hard / K=2)
    if float(hi.sum()) < 1.0 + 1e-12:
        if bool(is_solved.any()):
            need = (1.0 - float(hi.sum())) + 1e-9
            hi[is_solved] = np.minimum(eff_cap, hi[is_solved] + need / float(is_solved.sum()))
        if float(hi.sum()) < 1.0 + 1e-12:
            hi[:] = eff_cap
    if float(lo.sum()) > 1.0 - 1e-12:
        excess = np.maximum(0.0, lo - eff_floor)
        avail = max(0.0, 1.0 - eff_floor * float(k))
        if float(excess.sum()) > 1e-12:
            lo = eff_floor + excess * (avail / float(excess.sum()))
        else:
            lo = np.full((k,), eff_floor, dtype=np.float64)
    lo = np.minimum(lo, hi)

    # Multiplicative bounded simplex projection: out = clip(p_pos * exp(log_s), lo, hi), sum(out) == 1.0
    p_pos = np.maximum(p, 1e-12)
    log_lo = -30.0
    log_hi = 30.0
    while float(np.clip(p_pos * math.exp(log_lo), lo, hi).sum()) > 1.0 + 1e-12 and log_lo > -60.0:
        log_lo -= 30.0
    while float(np.clip(p_pos * math.exp(log_hi), lo, hi).sum()) < 1.0 - 1e-12 and log_hi < 60.0:
        log_hi += 30.0
    for _ in range(80):
        log_mid = 0.5 * (log_lo + log_hi)
        s_mid = float(np.clip(p_pos * math.exp(log_mid), lo, hi).sum())
        if s_mid < 1.0:
            log_lo = log_mid
        else:
            log_hi = log_mid
    out = np.clip(p_pos * math.exp(0.5 * (log_lo + log_hi)), lo, hi)
    err = 1.0 - float(out.sum())
    if abs(err) > 1e-15:
        if err > 0.0:
            room = np.maximum(0.0, hi - out)
            rsum = float(room.sum())
            if rsum > 1e-15:
                out = np.clip(out + err * (room / rsum), lo, hi)
        else:
            room = np.maximum(0.0, out - lo)
            rsum = float(room.sum())
            if rsum > 1e-15:
                out = np.clip(out + err * (room / rsum), lo, hi)
    s_out = float(out.sum())
    if s_out > 0.0 and abs(s_out - 1.0) > 1e-14:
        out = out / s_out
    return out


def select_startup_pfsp_slots(
    probs: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[int, int]:
    """
    Select initial `(slot0, slot1)` league opponent indices directly from target PFSP/Nash
    probabilities so Update 1 immediately plays the true target mixture instead of a
    hardcoded `league_sds[-1]` checkpoint.

    Picks the top-2 highest-probability opponents, breaking exact probability ties via `rng`
    so uniform / equal-weight distributions remain unbiased across seeds.
    """
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    m = int(p.size)
    if m <= 0:
        raise ValueError("probs must be non-empty")
    if m == 1:
        return 0, 0
    gen = rng if rng is not None else np.random.default_rng(0)
    tie_jitter = gen.random(m)
    order = sorted(range(m), key=lambda i: (round(float(p[i]), 9), float(tie_jitter[i])), reverse=True)
    return int(order[0]), int(order[1])


def resolve_pfsp_k_sim(req_k_sim: int, n_pfsp: int) -> int:
    """
    Resolve effective simultaneous PFSP opponent slot count `K_sim`:
    - Returns 0 when `n_pfsp <= 0`.
    - Raises ValueError if `req_k_sim < 1`.
    - Preserves `2` when `req_k_sim == 2` and `n_pfsp >= 2` for backward compatibility.
    - Otherwise clamps cleanly to `1 <= k_sim <= min(req_k_sim, max(1, n_pfsp // 4))` (and `<= n_pfsp`).
    """
    if n_pfsp <= 0:
        return 0
    req = int(req_k_sim)
    if req < 1:
        raise ValueError(f"--pfsp-k-sim must be >= 1, got {req}")
    if req == 2:
        return min(2, n_pfsp)
    max_k = max(1, n_pfsp // 4)
    return max(1, min(req, max_k, n_pfsp))


def partition_pfsp_slices(n_pfsp: int, k_sim: int) -> List[Tuple[int, int]]:
    """
    Partition `n_pfsp` PFSP envs into `k_sim` contiguous non-empty slices `[(lo, hi), ...]`
    covering `[0, n_pfsp)`.

    When `n_pfsp` is even and `n_pfsp >= 2 * k_sim`, distributes pairs of envs evenly so every
    slice has even length (preserving exact 50/50 even/odd env index / seat balance per slot)
    with max slice-length difference <= 2 (0 whenever `n_pfsp % (2 * k_sim) == 0`).
    Otherwise distributes single envs evenly with max slice-length difference <= 1.
    """
    if n_pfsp <= 0 or k_sim <= 0:
        return []
    if k_sim > n_pfsp:
        raise ValueError(f"k_sim={k_sim} cannot exceed n_pfsp={n_pfsp}")
    if (n_pfsp % 2 == 0) and (n_pfsp >= 2 * k_sim):
        n_pairs = n_pfsp // 2
        base_p, rem_p = divmod(n_pairs, k_sim)
        sizes = [2 * (base_p + (1 if s < rem_p else 0)) for s in range(k_sim)]
    else:
        base, rem = divmod(n_pfsp, k_sim)
        sizes = [base + (1 if s < rem else 0) for s in range(k_sim)]
    slices: List[Tuple[int, int]] = []
    cur = 0
    for sz in sizes:
        slices.append((cur, cur + sz))
        cur += sz
    assert cur == n_pfsp
    return slices


def select_startup_pfsp_k_slots(
    probs: np.ndarray,
    k_sim: int,
    rng: Optional[np.random.Generator] = None,
) -> List[int]:
    """
    Select initial `k_sim` league opponent indices directly from target PFSP/Nash probabilities
    so Update 1 immediately plays up to `k_sim` simultaneous distinct threats.

    - When `M >= k_sim`: picks deterministic top-`k_sim` opponents by `probs` (breaking exact
      probability ties via `rng` so uniform distributions remain unbiased across seeds).
    - When `1 <= M < k_sim`: covers all `M` distinct opponents first, then allocates remaining
      slots proportionally to `probs` via deterministic D'Hondt quotients `p[i] / (count[i] + 1)`.
    """
    if k_sim <= 0:
        return []
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    m = int(p.size)
    if m <= 0:
        raise ValueError("probs must be non-empty")
    gen = rng if rng is not None else np.random.default_rng(0)
    tie_jitter = gen.random(m)
    pos = np.flatnonzero(p > 0.0)
    cand = [int(i) for i in pos.tolist()] if pos.size > 0 else list(range(m))
    order = sorted(cand, key=lambda i: (round(float(p[i]), 9), float(tie_jitter[i])), reverse=True)
    m_eff = len(order)
    if m_eff >= k_sim:
        return [int(order[s]) for s in range(k_sim)]
    selected = [int(order[i]) for i in range(m_eff)]
    counts = {int(i): 1 for i in order}
    p_sum = float(sum(float(p[i]) for i in order))
    p_norm = {int(i): (float(p[i]) / p_sum if p_sum > 0.0 else 1.0 / float(m_eff)) for i in order}
    while len(selected) < k_sim:
        best = max(
            order,
            key=lambda i: (round(p_norm[i] / float(counts[i] + 1), 12), float(tie_jitter[i])),
        )
        selected.append(int(best))
        counts[best] += 1
    return selected


def rotate_pfsp_slot_round_robin(
    slot_active_idx: Sequence[int],
    slot_next_rotate: int,
    probs: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[int, int, int, bool]:
    """
    Round-robin unbiased PFSP rotation step across `K_sim = len(slot_active_idx)` simultaneous slots.

    Selects `slot_idx = slot_next_rotate % K_sim`, advances `slot_next_rotate + 1`, and samples
    `new_league_idx ~ Categorical(probs)` directly with replacement so every slot's stationary
    opponent distribution equals `probs` with 0.00% bias.

    Returns `(slot_idx, new_league_idx, next_rotate_counter, changed)`.
    """
    k_sim = len(slot_active_idx)
    if k_sim <= 0:
        raise ValueError("slot_active_idx must be non-empty")
    p = np.asarray(probs, dtype=np.float64).reshape(-1)
    m = int(p.size)
    if m <= 0:
        raise ValueError("probs must be non-empty")
    s = int(slot_next_rotate) % k_sim
    next_rot = int(slot_next_rotate) + 1
    new_idx = int(rng.choice(m, p=p))
    changed = (new_idx != int(slot_active_idx[s]))
    return s, new_idx, next_rot, changed


def _natural_ckpt_key(path_str: str) -> Tuple[int, str]:
    m = re.search(r"(\d+)(?!.*\d)", Path(path_str).stem)
    return (int(m.group(1)) if m else -1, path_str)


@torch.no_grad()
def _act_v4_pool_batch(
    v4_models: List[nn.Module],
    v4_k_tables: List[torch.Tensor],
    v4_sim2real_flags: List[bool],
    v4_env_opp: np.ndarray,
    env_v4: btdb_env.VecOffsideEnv,
    obs1_v4_priv_gpu: torch.Tensor,
    v4_tm1_gpu: torch.Tensor,
    mids_v4_gpu: torch.Tensor,
    h_v4_p1: torch.Tensor,
    v4_s2r_mask: torch.Tensor,
    bit_masks_64: torch.Tensor,
    c_bits_scratch: np.ndarray,
    f_bits_scratch: np.ndarray,
    apply_v4_s2r_fn,
    unpack_v4_fine_fn,
    amp_dtype: torch.dtype,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast batched frozen-V4 opponent inference across `M_v4` GPU-resident V4 models
    with per-env whole-episode opponent assignment and per-checkpoint `sim2real` masking.
    Uses 1 D2H sync on non-placement steps and at most 3 tiny syncs on placement steps.
    """
    B = obs1_v4_priv_gpu.shape[0]
    dev = obs1_v4_priv_gpu.device
    use_cuda = dev.type == "cuda"

    o4_priv = v5_obs_to_v4_obs(obs1_v4_priv_gpu)
    o4_masked = apply_v4_s2r_fn(o4_priv, v4_s2r_mask) if any(v4_sim2real_flags) else o4_priv

    at_all = torch.zeros((B,), dtype=torch.int64, device=dev)
    h_out_all = torch.zeros((B, h_v4_p1.shape[2]), dtype=amp_dtype, device=dev)

    for m_idx, m_v4 in enumerate(v4_models):
        loc = np.flatnonzero(v4_env_opp == m_idx)
        if loc.size == 0:
            continue
        loc_t = torch.from_numpy(loc).to(dev, non_blocking=use_cuda)
        obs_in = (o4_masked if v4_sim2real_flags[m_idx] else o4_priv).index_select(0, loc_t)
        gd = int(m_v4.gru_dim)
        h_in = h_v4_p1[:, :, :gd].index_select(1, loc_t)
        tm_in = v4_tm1_gpu.index_select(0, loc_t)
        if hasattr(m_v4, "mask_legacy_action_types"):
            tm_in = m_v4.mask_legacy_action_types(tm_in)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
            t_logits, h_out, h_new = m_v4.forward_trunk_step_actor_only(obs_in, h_in)
        a_t = _masked_sample_only(t_logits, tm_in, greedy=False)
        at_all.index_copy_(0, loc_t, a_t)
        h_out_all[:, :gd].index_copy_(0, loc_t, h_out.to(amp_dtype))
        h_v4_p1[:, :, :gd].index_copy_(1, loc_t, h_new.to(amp_dtype))

    at_np = np.ascontiguousarray(at_all.cpu().numpy(), dtype=np.int64)
    ac_np = np.zeros((B,), dtype=np.int64)
    af_np = np.zeros((B,), dtype=np.int64)

    pl_loc = np.flatnonzero((at_np >= 1) & (at_np <= 3))
    k_pl = int(pl_loc.size)
    if k_pl > 0:
        slots_np = (at_np[pl_loc] - 1).astype(np.int64, copy=False)
        env_v4.get_spatial_coarse_bits_into(1, pl_loc, slots_np, c_bits_scratch[:k_pl])
        cb_g = torch.from_numpy(c_bits_scratch[:k_pl]).to(dev, non_blocking=use_cuda)
        c_mask_all = unpack_u64_bits_1200(cb_g, bit_masks_64)
        pl_loc_t = torch.from_numpy(pl_loc).to(dev, non_blocking=use_cuda)
        slots_all_g = torch.from_numpy(slots_np).to(dev, non_blocking=use_cuda)
        mids_pl_g = mids_v4_gpu.index_select(0, pl_loc_t)
        c_act_all = torch.zeros((k_pl,), dtype=torch.int64, device=dev)
        pl_opps = v4_env_opp[pl_loc]

        for m_idx, m_v4 in enumerate(v4_models):
            sub = np.flatnonzero(pl_opps == m_idx)
            if sub.size == 0:
                continue
            sub_t = torch.from_numpy(sub).to(dev, non_blocking=use_cuda)
            h_p = h_out_all.index_select(0, pl_loc_t.index_select(0, sub_t))[:, : int(m_v4.gru_dim)]
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                c_logits = m_v4.coarse_logits_for_placements(
                    h_p,
                    slots_all_g.index_select(0, sub_t),
                    mids_pl_g.index_select(0, sub_t),
                    v4_k_tables[m_idx],
                )
            c_act_all.index_copy_(0, sub_t, _masked_sample_only(c_logits, c_mask_all.index_select(0, sub_t), greedy=False))

        c_act_np = np.ascontiguousarray(c_act_all.cpu().numpy(), dtype=np.int64)
        ac_np[pl_loc] = c_act_np

        env_v4.get_spatial_fine_bits_into(1, pl_loc, slots_np, c_act_np, f_bits_scratch[:k_pl])
        fb_g = torch.from_numpy(f_bits_scratch[:k_pl]).to(dev, non_blocking=use_cuda)
        f_mask_all = unpack_v4_fine_fn(fb_g, bit_masks_64)
        f_act_all = torch.zeros((k_pl,), dtype=torch.int64, device=dev)

        for m_idx, m_v4 in enumerate(v4_models):
            sub = np.flatnonzero(pl_opps == m_idx)
            if sub.size == 0:
                continue
            sub_t = torch.from_numpy(sub).to(dev, non_blocking=use_cuda)
            h_p = h_out_all.index_select(0, pl_loc_t.index_select(0, sub_t))[:, : int(m_v4.gru_dim)]
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                f_logits = m_v4.fine_logits_for_placements(
                    h_p,
                    slots_all_g.index_select(0, sub_t),
                    mids_pl_g.index_select(0, sub_t),
                    c_act_all.index_select(0, sub_t),
                    v4_k_tables[m_idx],
                )
            f_act_all.index_copy_(0, sub_t, _masked_sample_only(f_logits, f_mask_all.index_select(0, sub_t), greedy=False))

        af_np[pl_loc] = f_act_all.cpu().numpy()

    return at_np, ac_np, af_np


@torch.no_grad()
def _v5_oracle_step_static(
    model: V5DFAGruPolicy,
    obs_act: torch.Tensor,            # (B, obs_dim) amp_dtype (already sim2real-masked if enabled)
    obs_priv: Optional[torch.Tensor], # (B, obs_dim) amp_dtype or None (skip critic)
    tmask: torch.Tensor,              # (B, V5_NUM_TYPES) bool
    pmask: torch.Tensor,              # (B, 14) int32
    place_bits: torch.Tensor,         # (B, 3, 2) int64
    map_ids: torch.Tensor,            # (B,) int64
    awake_mask: torch.Tensor,         # (B,) bool
    h: torch.Tensor,                  # (1, B, gru_dim) amp_dtype (updated IN-PLACE)
    hc: Optional[torch.Tensor],       # (1, B, gru_dim) amp_dtype or None (updated IN-PLACE)
    z: Optional[torch.Tensor],        # (B, z_dim) amp_dtype or None
    oracle_static_keys: torch.Tensor, # (M, 3, 128, ptr_dim) amp_dtype
    oracle_cand_xy: torch.Tensor,     # (M, 3, 128, 2) f32
    bit_masks_64: torch.Tensor,
    bit_masks_24: torch.Tensor,
    compute_logp: bool,
    amp_dtype: torch.dtype,
    update_hidden_inplace: bool = True,
    type_explore_eps: Optional[Union[float, torch.Tensor]] = None,
    map_summaries: Optional[torch.Tensor] = None,
    *,
    preextracted_act: Optional[Mapping[str, torch.Tensor]] = None,
    preextracted_priv: Optional[Mapping[str, torch.Tensor]] = None,
    sim2real: bool = False,
) -> Tuple[
    torch.Tensor,           # at_g (B,) i64
    torch.Tensor,           # arg1_g (B,) i64
    Optional[torch.Tensor], # lp_t (B,) f32
    Optional[torch.Tensor], # lp_ptr (B,) f32
    Optional[torch.Tensor], # lp_p1 (B,) f32
    Optional[torch.Tensor], # val (B,) f32
    Optional[torch.Tensor], # ptr_bits_sel (B,) i32
    Optional[torch.Tensor], # place_bits_sel (B, 2) i64
    torch.Tensor,           # h_new (1, B, gru_dim)
    torch.Tensor,           # t_logits (B, V5_NUM_TYPES)
]:
    """
    100% static-shape, sync-free, CUDA-Graph-safe V5 `oracle_ptr` step with exact mathematical
    parity to `act_v5_batch` (including Semi-MDP GRU freezing and masked sampling).
    Exploits Opt #3/#4/#5 shared tower feature extraction when `tower_encoder_mode == 'decoupled_v1'`.
    """
    B = obs_act.shape[0]
    use_cuda = obs_act.is_cuda
    ms_step = (
        _select_map_summary(map_summaries, map_ids, B)
        if model.map_summary_dim > 0
        else None
    )
    if model.map_summary_dim > 0 and ms_step is None:
        raise ValueError("map_summary is required when map_summary_dim > 0")

    feats_act = preextracted_act
    feats_priv = preextracted_priv
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
        if model.tower_encoder_mode == "decoupled_v1":
            if obs_priv is not None and hc is not None:
                if feats_act is None and feats_priv is None:
                    feats_priv, feats_act = extract_decoupled_tower_features_dual(
                        obs_priv,
                        obs_act,
                        model.farm_econ_luts,
                        sim2real=sim2real,
                    )
            elif feats_act is None:
                feats_act = extract_decoupled_tower_features(obs_act, model.farm_econ_luts)

        t_logits, _, h_cand = model.forward_actor_step(
            obs_act, h, z=z, map_summary=ms_step, preextracted=feats_act, ptr_mask=pmask
        )
        if obs_priv is not None and hc is not None:
            raw_val, hc_cand = model.forward_critic_step(
                obs_priv, hc, z=z, map_summary=ms_step, preextracted=feats_priv
            )
            val = model.value_from_raw(raw_val)
        else:
            val = None
            hc_cand = None

    aw3 = awake_mask.view(1, B, 1)
    h_new = torch.where(aw3, h_cand, h)
    if update_hidden_inplace:
        h.copy_(h_new)
    if hc is not None and hc_cand is not None:
        hc_new = torch.where(aw3, hc_cand, hc)
        if update_hidden_inplace:
            hc.copy_(hc_new)
    h_use = h_new.squeeze(0)

    if compute_logp:
        at_g, lp_t = _masked_sample(t_logits, tmask, greedy=False, explore_eps=type_explore_eps)
    else:
        at_g = _masked_sample_only(t_logits, tmask, greedy=False)
        lp_t = None

    # Pointer-targeted verbs (6..=19)
    is_ptr = awake_mask & (at_g >= V5_PTR_TYPE_START) & (at_g < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES)
    verbs = (at_g - V5_PTR_TYPE_START).clamp(0, V5_NUM_PTR_TYPES - 1)
    p_bits = pmask.gather(1, verbs.unsqueeze(1)).squeeze(1)
    p_mask = unpack_u32_bits_24(p_bits, bit_masks_24)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
        p_logits = model.tower_ptr_logits(h_use, obs_act, verbs, preextracted=feats_act)
    if compute_logp:
        slot_act, lp_s = _masked_sample(p_logits, p_mask, greedy=False)
    else:
        slot_act = _masked_sample_only(p_logits, p_mask, greedy=False)
        lp_s = None

    # Oracle placement actions (3..=5)
    is_pl = awake_mask & (at_g >= 3) & (at_g <= 5)
    slots = (at_g - 3).clamp(0, 2)
    pb_sel = place_bits.gather(1, slots.view(B, 1, 1).expand(B, 1, 2)).squeeze(1)
    cmask = unpack_u64_bits_128(pb_sel, bit_masks_64)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
        o_logits = model.oracle_place_logits(h_use, obs_act, slots, map_ids, oracle_static_keys, oracle_cand_xy)
    if compute_logp:
        c_act, lp1 = _masked_sample(o_logits, cmask, greedy=False)
    else:
        c_act = _masked_sample_only(o_logits, cmask, greedy=False)
        lp1 = None

    z_i64 = torch.zeros_like(at_g)
    arg1_g = torch.where(is_ptr, slot_act, torch.where(is_pl, c_act, z_i64))
    if compute_logp:
        assert lp_s is not None and lp1 is not None
        z_f32 = torch.zeros_like(lp_s)
        lp_ptr = torch.where(is_ptr, lp_s, z_f32)
        lp_p1 = torch.where(is_pl, lp1, z_f32)
        ptr_bits_sel = torch.where(is_ptr, p_bits, torch.zeros_like(p_bits))
        place_bits_sel = torch.where(is_pl.unsqueeze(1), pb_sel, torch.zeros_like(pb_sel))
    else:
        lp_ptr = lp_p1 = ptr_bits_sel = place_bits_sel = None

    return at_g, arg1_g, lp_t, lp_ptr, lp_p1, val, ptr_bits_sel, place_bits_sel, h_new, t_logits


class _V4FineHeadBatcher:
    """
    Stacks homogeneous frozen V4 `fine_head` / `tower_emb` / `k_tables` weights so V4 fine
    placement runs in ONE batched GPU pass instead of a Python loop over M_v4 models.
    Automatically falls back to exact per-model loop if V4 models have heterogeneous shapes.
    """

    def __init__(self, v4_models: List[nn.Module], v4_k_tables: List[torch.Tensor], amp_dtype: torch.dtype):
        self.v4_models = v4_models
        self.v4_k_tables = v4_k_tables
        self.amp_dtype = amp_dtype
        self.can_batch = False
        if not v4_models:
            return
        gds = {int(m.gru_dim) for m in v4_models}
        ptrs = {int(m.ptr_dim) for m in v4_models}
        kshapes = {tuple(kt.shape) for kt in v4_k_tables}
        if len(gds) != 1 or len(ptrs) != 1 or len(kshapes) != 1:
            return
        fhs = [getattr(m, "fine_head", None) for m in v4_models]
        tembs = [getattr(m, "tower_emb", None) for m in v4_models]
        if any(fh is None or te is None for fh, te in zip(fhs, tembs)):
            return
        for fh in fhs:
            if not (
                isinstance(fh, nn.Sequential)
                and len(fh) == 4
                and isinstance(fh[0], nn.Linear)
                and isinstance(fh[1], nn.LayerNorm)
                and isinstance(fh[2], nn.GELU)
                and isinstance(fh[3], nn.Linear)
            ):
                return
        h_dims = {int(fh[0].out_features) for fh in fhs}
        in_dims = {int(fh[0].in_features) for fh in fhs}
        out_dims = {int(fh[3].out_features) for fh in fhs}
        if len(h_dims) != 1 or len(in_dims) != 1 or len(out_dims) != 1:
            return
        self.gd = next(iter(gds))
        self.fine_h = next(iter(h_dims))
        self.k_stack = torch.stack(v4_k_tables, dim=0).to(dtype=amp_dtype).contiguous()
        self.temb_stack = torch.stack([te.weight for te in tembs], dim=0).to(dtype=amp_dtype).contiguous()
        self.w0_t = torch.stack([fh[0].weight.transpose(0, 1) for fh in fhs], dim=0).to(dtype=amp_dtype).contiguous()
        self.b0 = torch.stack([fh[0].bias for fh in fhs], dim=0).to(dtype=amp_dtype).contiguous()
        self.ln_w = torch.stack([fh[1].weight for fh in fhs], dim=0).to(dtype=amp_dtype).contiguous()
        self.ln_b = torch.stack([fh[1].bias for fh in fhs], dim=0).to(dtype=amp_dtype).contiguous()
        self.ln_eps = float(fhs[0][1].eps)
        self.w3_t = torch.stack([fh[3].weight.transpose(0, 1) for fh in fhs], dim=0).to(dtype=amp_dtype).contiguous()
        self.b3 = torch.stack([fh[3].bias for fh in fhs], dim=0).to(dtype=amp_dtype).contiguous()
        self.can_batch = True

    @torch.no_grad()
    def fine_logits(
        self,
        h_pl: torch.Tensor,     # (K, max_gd)
        m_pl: torch.Tensor,     # (K,) int64 model indices
        mids_pl: torch.Tensor,  # (K,) int64 map ids
        slots_pl: torch.Tensor, # (K,) int64 tower slots 0..2
        c_act_pl: torch.Tensor, # (K,) int64 coarse cells
        m_pl_np: np.ndarray,
    ) -> torch.Tensor:
        if self.can_batch:
            k_ch = self.k_stack[m_pl, mids_pl, slots_pl, c_act_pl]
            t_e = self.temb_stack[m_pl, slots_pl]
            inp = torch.cat((h_pl[:, : self.gd], k_ch, t_e), dim=-1).to(self.amp_dtype)
            h1 = torch.bmm(inp.unsqueeze(1), self.w0_t.index_select(0, m_pl)).squeeze(1) + self.b0.index_select(0, m_pl)
            h1 = F.layer_norm(h1, (self.fine_h,), eps=self.ln_eps) * self.ln_w.index_select(0, m_pl) + self.ln_b.index_select(0, m_pl)
            h1 = F.gelu(h1)
            return torch.bmm(h1.unsqueeze(1), self.w3_t.index_select(0, m_pl)).squeeze(1) + self.b3.index_select(0, m_pl)

        K = h_pl.shape[0]
        dev = h_pl.device
        out = torch.zeros((K, 64), dtype=self.amp_dtype, device=dev)
        use_cuda = dev.type == "cuda"
        for m_idx, m_v4 in enumerate(self.v4_models):
            sub = np.flatnonzero(m_pl_np == m_idx)
            if sub.size == 0:
                continue
            sub_t = torch.from_numpy(sub).to(dev)
            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=use_cuda):
                fl = m_v4.fine_logits_for_placements(
                    h_pl.index_select(0, sub_t)[:, : int(m_v4.gru_dim)],
                    slots_pl.index_select(0, sub_t),
                    mids_pl.index_select(0, sub_t),
                    c_act_pl.index_select(0, sub_t),
                    self.v4_k_tables[m_idx],
                )
            out.index_copy_(0, sub_t, fl.to(self.amp_dtype))
        return out


# ---- Fail-Fast Early Stopping for Runaway Exploiters (Efficiency Pass Item #5) ----

EXPLOITER_EARLY_STOP_MIN_SAFE_WR: float = 0.88
EXPLOITER_EARLY_STOP_MIN_EPISODES: int = 100


def validate_exploiter_early_stop_config(
    wr_threshold: float,
    min_upd: int = 250,
    streak_required: int = 50,
    min_episodes: int = EXPLOITER_EARLY_STOP_MIN_EPISODES,
) -> None:
    """
    Validates fail-fast runaway exploiter early-stopping parameters.

    Strict Graduation Integrity Safeguard:
      - `wr_threshold <= 0.0` disables early stopping (default; 100% unchanged).
      - `0.0 < wr_threshold < 0.88` raises `ValueError`: early-stopping is strictly
        reserved for clearly runaway / failing exploiters (`>= 0.88`, typically
        `0.90-0.95` WR sustained for `50u+` post-U250) and Round-1.5 mini-exploiters.
        Any exploiter at `<= 85%` WR MUST ALWAYS run the full 650u schedule so passing
        graduation audits remain 100% strict.
    """
    wr = float(wr_threshold)
    if not math.isfinite(wr):
        raise ValueError(f"--exploiter-early-stop-wr must be finite, got {wr_threshold!r}")
    if wr <= 0.0:
        return
    if wr < EXPLOITER_EARLY_STOP_MIN_SAFE_WR:
        raise ValueError(
            f"Unsafe --exploiter-early-stop-wr={wr:.4f} (< {EXPLOITER_EARLY_STOP_MIN_SAFE_WR:.2f}). "
            f"Graduation Integrity Safeguard: early stopping is strictly restricted to runaway "
            f"exploiters (>= {EXPLOITER_EARLY_STOP_MIN_SAFE_WR:.2f} WR) so passing graduation audits "
            f"(<= 0.85 WR) always run the full update budget."
        )
    if wr > 1.0:
        raise ValueError(f"--exploiter-early-stop-wr must be in [0.88, 1.0] (or <=0 to disable), got {wr:.4f}")
    if int(min_upd) < 1:
        raise ValueError(f"--exploiter-early-stop-min-upd must be >= 1, got {min_upd}")
    if int(streak_required) < 1:
        raise ValueError(f"--exploiter-early-stop-streak must be >= 1, got {streak_required}")
    if int(min_episodes) < 1:
        raise ValueError(f"min_episodes must be >= 1, got {min_episodes}")


class ExploiterEarlyStopTracker:
    """
    Tracks consecutive post-warmup updates where a rolling exploiter win rate stays
    at or above `wr_threshold` with at least `min_episodes` completed episodes in window.
    """

    def __init__(
        self,
        wr_threshold: float = 0.0,
        min_upd: int = 250,
        streak_required: int = 50,
        min_episodes: int = EXPLOITER_EARLY_STOP_MIN_EPISODES,
    ) -> None:
        validate_exploiter_early_stop_config(
            wr_threshold,
            min_upd=min_upd,
            streak_required=streak_required,
            min_episodes=min_episodes,
        )
        self.wr_threshold: float = float(wr_threshold)
        self.enabled: bool = self.wr_threshold > 0.0
        self.min_upd: int = int(min_upd)
        self.streak_required: int = int(streak_required)
        self.min_episodes: int = int(min_episodes)
        self.streak: int = 0
        self.triggered: bool = False
        self.trigger_upd: Optional[int] = None
        self.trigger_wr: Optional[float] = None
        self.trigger_episodes: int = 0

    def update(self, upd: int, wr_frac: float, n_episodes: int) -> bool:
        """
        Records one completed training update.
        Returns `True` iff early stopping is triggered on (or prior to) this update.
        """
        if not self.enabled:
            return False
        if self.triggered:
            return True
        upd_i = int(upd)
        n_ep = int(n_episodes)
        wr_f = float(wr_frac)
        if upd_i < self.min_upd:
            self.streak = 0
            return False
        if n_ep >= self.min_episodes and math.isfinite(wr_f) and wr_f >= self.wr_threshold:
            self.streak += 1
        else:
            self.streak = 0
        if self.streak >= self.streak_required:
            self.triggered = True
            self.trigger_upd = upd_i
            self.trigger_wr = wr_f
            self.trigger_episodes = n_ep
            return True
        return False


# ---- Main Pure-RL V5 PPO Trainer ----


def run_v5_training(args: argparse.Namespace) -> None:
    early_stop_tracker = ExploiterEarlyStopTracker(
        wr_threshold=float(getattr(args, "exploiter_early_stop_wr", 0.0)),
        min_upd=int(getattr(args, "exploiter_early_stop_min_upd", 250)),
        streak_required=int(getattr(args, "exploiter_early_stop_streak", 50)),
    )
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    use_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_cuda else torch.float32
    place_mode = args.spatial_arch
    assert place_mode in ("oracle_ptr", "resunet_micro")

    N_total = int(args.num_envs)
    T = int(args.rollout_steps)
    map_paths = list(args.map_paths)
    assert_zero_leakage(map_paths, allow_held_out=bool(getattr(args, "allow_held_out_maps", False)))
    req_map_summary_dim = int(getattr(args, "map_summary_dim", 0))
    if req_map_summary_dim not in (0, CAND_MAP_SUMMARY_DIM):
        raise ValueError(f"--map-summary-dim must be 0 or {CAND_MAP_SUMMARY_DIM}, got {req_map_summary_dim}")

    v4_league_dir_str = str(getattr(args, "v4_league_dir", "") or "").strip()
    v4_league_frac = float(getattr(args, "v4_league_frac", 0.0))
    v4_allow_hash_mismatch = bool(getattr(args, "v4_allow_hash_mismatch", False))
    v4_pfsp_ema_alpha = float(getattr(args, "v4_pfsp_ema_alpha", 0.005))
    if v4_league_frac < 0.0 or v4_league_frac >= 1.0:
        raise ValueError(f"--v4-league-frac must be in [0.0, 1.0), got {v4_league_frac}")
    if v4_league_frac > 0.0 and not v4_league_dir_str:
        raise ValueError("--v4-league-frac > 0 requires --v4-league-dir to be set")
    if not (0.0 < v4_pfsp_ema_alpha <= 1.0):
        raise ValueError(f"--v4-pfsp-ema-alpha must be in (0.0, 1.0], got {v4_pfsp_ema_alpha}")

    use_v4_sparring = (v4_league_frac > 0.0) and bool(v4_league_dir_str)
    if use_v4_sparring:
        N_v4 = int(round(N_total * v4_league_frac))
        if N_v4 <= 0 or N_v4 >= N_total:
            raise ValueError(
                f"Invalid V4 sparring partition: num_envs={N_total}, v4_league_frac={v4_league_frac} -> N_v4={N_v4}"
            )
        N_v5 = N_total - N_v4
    else:
        N_v4 = 0
        N_v5 = N_total
    N = N_total

    env = btdb_env.VecOffsideEnv(
        args.data_dir,
        N_v5,
        int(args.frame_skip),
        int(args.max_ticks),
        int(args.mode),
        float(args.shaping),
        bool(args.drill_mix),
        map_paths,
        0,
        True,
        False,
        int(args.seed),
    )
    disable_reserve = bool(getattr(args, "disable_reserve", True)) and (not bool(getattr(args, "enable_reserve", False)))
    wait1_only = bool(getattr(args, "wait1_only", True)) and (not bool(getattr(args, "enable_multi_wait", False)))
    forbid_subbrf_farm_p2 = bool(getattr(args, "forbid_subbrf_farm_p2", False))
    env.set_disable_reserve(disable_reserve)
    sim_hash_val = str(env.sim_hash())
    allow_hash_mismatch = bool(getattr(args, "allow_hash_mismatch", False))
    ext_p1_idx = np.asarray(env.external_p1_indices(), dtype=np.int64)
    n_ext = int(ext_p1_idx.size)

    env_v4 = None
    v4_models: List[nn.Module] = []
    v4_k_tables: List[torch.Tensor] = []
    v4_names: List[str] = []
    v4_sim2real_flags: List[bool] = []
    v4_s2r_mask = None
    apply_v4_s2r_fn = None
    unpack_v4_fine_fn = None
    v4_spatial_num_types = 0
    v4_games = np.empty((0,), dtype=np.int64)
    v4_wins = np.empty((0,), dtype=np.float64)
    v4_ema_wr = np.empty((0,), dtype=np.float64)
    v4_env_opp = np.empty((0,), dtype=np.int64)
    v4_pfsp_rng = np.random.default_rng(int(args.seed) + 55551)
    v4_fork_rng = np.random.default_rng(int(args.seed) + 77773)
    h_v4_p1 = None

    if use_v4_sparring:
        from rl.train_spatial import (
            SPATIAL_NUM_TYPES as V4_SPATIAL_NUM_TYPES,
            apply_sim2real_obs_mask as apply_v4_sim2real_obs_mask,
            build_sim2real_obs_mask as build_v4_sim2real_obs_mask,
            load_spatial_model,
            unpack_u64_bits_64 as unpack_v4_fine_bits_64,
        )

        v4_dir = Path(v4_league_dir_str)
        if not v4_dir.exists() or not v4_dir.is_dir():
            raise FileNotFoundError(f"--v4-league-dir does not exist or is not a directory: {v4_dir}")
        v4_paths = sorted(glob.glob(str(v4_dir / "*.pt")), key=_natural_ckpt_key)
        if not v4_paths:
            raise FileNotFoundError(f"--v4-league-dir contains zero .pt checkpoints: {v4_dir}")

        env_v4 = btdb_env.VecOffsideEnv(
            args.data_dir,
            N_v4,
            int(args.frame_skip),
            int(args.max_ticks),
            0,
            float(args.shaping),
            False,
            map_paths,
            0,
            True,
            False,
            int(args.seed) + 99991,
        )
        env_v4.set_disable_reserve(disable_reserve)
        env_v4.set_wait1_only(wait1_only)
        if forbid_subbrf_farm_p2 and hasattr(env_v4, "set_forbid_subbrf_farm_p2"):
            env_v4.set_forbid_subbrf_farm_p2(True)
        if str(env_v4.sim_hash()) != sim_hash_val:
            raise RuntimeError(f"env_v4 sim_hash mismatch: {env_v4.sim_hash()} != {sim_hash_val}")

        v4_spatial_num_types = int(V4_SPATIAL_NUM_TYPES)
        apply_v4_s2r_fn = apply_v4_sim2real_obs_mask
        unpack_v4_fine_fn = unpack_v4_fine_bits_64
        v4_s2r_mask = build_v4_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype)
        v4_sp_table_gpu = torch.from_numpy(env_v4.map_spatial_table()).to(device=device, dtype=amp_dtype)

        v4_gru_dims: List[int] = []
        v4_load_notes: List[str] = []
        for fp in v4_paths:
            # Strict fail-closed V4 checkpoint loading
            m_v4, ck_v4 = load_spatial_model(
                fp,
                device,
                expected_sim_hash=sim_hash_val,
                allow_hash_mismatch=v4_allow_hash_mismatch,
            )
            if str(ck_v4.get("arch", "")) == "v5_dfa_gru":
                raise ValueError(f"Found V5 checkpoint inside --v4-league-dir (strict V4-only): {fp}")
            if "sim2real" not in ck_v4:
                raise ValueError(f"V4 sparring checkpoint missing required 'sim2real' metadata: {fp}")
            s2r_flag = bool(ck_v4["sim2real"])
            if bool(args.sim2real) and not s2r_flag:
                raise ValueError(
                    f"V4 sparring checkpoint {fp} has sim2real=False while --sim2real is enabled "
                    "(refusing asymmetric privileged V4 opponent)."
                )
            m_v4 = m_v4.to(device=device, dtype=amp_dtype).eval()
            for p_param in m_v4.parameters():
                p_param.requires_grad_(False)
            if use_cuda:
                m_v4.gru.flatten_parameters()
            with torch.no_grad():
                k_tab = m_v4.encode_coarse_table(v4_sp_table_gpu)
            v4_models.append(m_v4)
            v4_k_tables.append(k_tab)
            v4_names.append(Path(fp).stem)
            v4_sim2real_flags.append(s2r_flag)
            v4_gru_dims.append(int(m_v4.gru_dim))
            v4_load_notes.append(
                f"{Path(fp).stem}(s2r={s2r_flag},nt={int(ck_v4.get('num_types', v4_spatial_num_types))},h={str(ck_v4.get('sim_hash', ''))[:8]})"
            )

        M_v4 = len(v4_models)
        v4_games = np.zeros((M_v4,), dtype=np.int64)
        v4_wins = np.zeros((M_v4,), dtype=np.float64)
        v4_games_r1 = np.zeros((M_v4,), dtype=np.int64)
        v4_wins_r1 = np.zeros((M_v4,), dtype=np.float64)
        v4_games_fork = np.zeros((M_v4,), dtype=np.int64)
        v4_wins_fork = np.zeros((M_v4,), dtype=np.float64)
        v4_ema_wr = np.full((M_v4,), 0.5, dtype=np.float64)
        v4_env_opp = (np.arange(N_v4, dtype=np.int64) % M_v4).copy()
        v4_ep_is_forked = np.zeros((N_v4,), dtype=np.bool_)
        h_v4_p1 = torch.zeros((1, N_v4, max(v4_gru_dims)), dtype=amp_dtype, device=device)
        print(
            f"[V4-SPARRING] Loaded {M_v4} frozen V4 models (N_v5={N_v5}, N_v4={N_v4}, alpha={v4_pfsp_ema_alpha}): "
            + ", ".join(v4_load_notes),
            flush=True,
        )
    else:
        v4_games_r1 = np.empty((0,), dtype=np.int64)
        v4_wins_r1 = np.empty((0,), dtype=np.float64)
        v4_games_fork = np.empty((0,), dtype=np.int64)
        v4_wins_fork = np.empty((0,), dtype=np.float64)
        v4_ep_is_forked = np.empty((0,), dtype=np.bool_)

    def _compute_v4_pfsp_probs() -> np.ndarray:
        if v4_ema_wr.size == 0:
            return np.empty((0,), dtype=np.float64)
        return compute_pfsp_probs_with_mix((1.0 - v4_ema_wr) ** 2, floor=0.005, uniform_mix=0.05)

    # Optional stratified replay-fork archive & hot-swappable multi-stage fork ladder
    fork_stages_json = str(getattr(args, "fork_stages_json", "") or "").strip()
    fork_schedule = str(getattr(args, "fork_schedule", "linear")).strip().lower()
    fork_include_bots = bool(getattr(args, "fork_include_bots", False))
    fork_match_map = bool(getattr(args, "fork_match_map", False))
    fork_prob_start = max(0.0, min(1.0, float(args.fork_prob)))
    fork_prob_end = float(getattr(args, "fork_prob_end", -1.0))
    fork_anneal_start = int(getattr(args, "fork_anneal_start", 0))
    fork_anneal_end = int(getattr(args, "fork_anneal_end", 0))
    fork_stages_sched: Optional[ForkStageScheduler] = (
        ForkStageScheduler.from_json(fork_stages_json, default_schedule=fork_schedule)
        if fork_stages_json
        else None
    )
    fork_enabled = bool(args.fork_archive) or (fork_stages_sched is not None)
    fork_burnin = int(args.fork_burnin) if fork_enabled else 0
    fork_snaps_list: List[object] = []
    fork_snaps_by_slug: Dict[str, List[Any]] = {}
    env_v4_map_slugs: List[str] = (
        list(env_v4.map_slugs()) if (env_v4 is not None and hasattr(env_v4, "map_slugs")) else []
    )
    cur_fork_prob = 0.0
    cur_v4_fork_prob = 0.0
    last_applied_fork_stage_idx = -1
    last_applied_fork_prob = -1.0
    if fork_stages_sched is not None:
        from scripts.build_fork_archive import load_fork_archive

        def _load_stage_archive(arch_p: str) -> List[Any]:
            snaps_s, hdr_s = load_fork_archive(
                arch_p,
                expected_sim_hash=(None if allow_hash_mismatch else sim_hash_val),
            )
            if allow_hash_mismatch and str(hdr_s.get("sim_hash", "")) != str(sim_hash_val):
                print(
                    f"[WARN] Fork archive sim_hash mismatch for {arch_p}: "
                    f"archive='{hdr_s.get('sim_hash', '')}' != env='{sim_hash_val}' (--allow-hash-mismatch enabled)",
                    file=sys.stderr,
                    flush=True,
                )
            return list(snaps_s)

        stage_counts = fork_stages_sched.preload_archives(_load_stage_archive, rng_seed=int(args.seed) + 919)
        st0 = fork_stages_sched.resolve(0)
        cur_fork_prob = float(st0["fork_prob"])
        cur_v4_fork_prob = cur_fork_prob
        last_applied_fork_stage_idx = int(st0["stage_idx"])
        last_applied_fork_prob = cur_fork_prob
        fork_snaps_list = fork_stages_sched.get_stage_snaps(last_applied_fork_stage_idx)
        fork_snaps_by_slug = _build_fork_snaps_by_slug(fork_snaps_list) if fork_match_map else {}
        _set_env_fork_archive_compat(
            env,
            fork_snaps_list,
            cur_fork_prob,
            include_bots=fork_include_bots,
            match_map=fork_match_map,
        )
        print(
            f"[V5-FORK-LADDER] Loaded {len(fork_stages_sched.stages)} stages from {fork_stages_json} "
            f"(cached_files={len(fork_stages_sched.archive_cache)}, stage_snaps={stage_counts}, "
            f"init_stage={last_applied_fork_stage_idx}, init_prob={cur_fork_prob:.2f}, "
            f"burnin={fork_burnin}, include_bots={fork_include_bots}, match_map={fork_match_map})",
            flush=True,
        )
    elif args.fork_archive:
        from scripts.build_fork_archive import load_fork_archive

        fork_snaps, fork_hdr = load_fork_archive(
            args.fork_archive,
            expected_sim_hash=(None if allow_hash_mismatch else sim_hash_val),
        )
        if allow_hash_mismatch and str(fork_hdr.get("sim_hash", "")) != str(sim_hash_val):
            print(
                f"[WARN] Fork archive sim_hash mismatch for {args.fork_archive}: "
                f"archive='{fork_hdr.get('sim_hash', '')}' != env='{sim_hash_val}' (--allow-hash-mismatch enabled)",
                file=sys.stderr,
                flush=True,
            )
        fork_snaps_list = list(fork_snaps)
        fork_snaps_by_slug = _build_fork_snaps_by_slug(fork_snaps_list) if fork_match_map else {}
        cur_fork_prob = compute_fork_prob(
            0, fork_prob_start, fork_prob_end, fork_anneal_start, fork_anneal_end, int(args.updates), fork_schedule
        )
        cur_v4_fork_prob = cur_fork_prob
        last_applied_fork_prob = cur_fork_prob
        _set_env_fork_archive_compat(
            env,
            fork_snaps_list,
            cur_fork_prob,
            include_bots=fork_include_bots,
            match_map=fork_match_map,
        )
        print(
            f"[V5-FORK] Loaded {len(fork_snaps)} snaps from {args.fork_archive} "
            f"(prob={cur_fork_prob:.2f}->{fork_prob_end if fork_prob_end >= 0.0 else cur_fork_prob:.2f}, "
            f"sched={fork_schedule}, include_bots={fork_include_bots}, match_map={fork_match_map}, "
            f"burnin={fork_burnin}, v4_forks={use_v4_sparring}, buckets={fork_hdr.get('buckets', {})})",
            flush=True,
        )

    # Precompute map tables on GPU (always precompute static 48-dim map summaries for oracle_ptr so
    # both 48-dim learners AND mixed-PFSP 48-dim opponents share one fixed GPU address!)
    if place_mode == "oracle_ptr":
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        cand_feats_f32_gpu = torch.from_numpy(cf_np).to(device=device, dtype=torch.float32)
        cand_feats_gpu = cand_feats_f32_gpu.to(dtype=amp_dtype)
        cand_xy_gpu = torch.from_numpy(cxy_np).to(device=device, dtype=torch.float32)
        map_summaries_gpu = build_cand_map_summary(cand_feats_f32_gpu).to(device=device, dtype=amp_dtype).contiguous()
        del cand_feats_f32_gpu
        sp_table_gpu = None
    else:
        cand_feats_gpu = None
        cand_xy_gpu = None
        map_summaries_gpu = None
        sp_table_gpu = torch.from_numpy(env.map_spatial_table()).to(device=device, dtype=amp_dtype)

    # Optional Priority #4 RandLock U[14..26] (+Blimps) curriculum
    use_rand_lock = bool(getattr(args, "rand_lock", False))
    use_rand_lock_obs_flag = use_rand_lock and (not bool(getattr(args, "rand_lock_no_obs_flag", False)))
    model_obs_dim = (V5_OBS_DIM + 1) if use_rand_lock_obs_flag else V5_OBS_DIM

    start_upd = 0
    total_steps = 0
    init_ckpt_dict = None
    loaded_init_model: Optional[V5DFAGruPolicy] = None
    loaded_ckpt_map_summary_dim = 0
    loaded_ckpt_tower_mode = "flat"
    loaded_ckpt_decoupled_pq = False
    loaded_ckpt_legal_tc = False
    if args.init_ckpt:
        loaded_init_model, init_ckpt_dict = load_v5_model(
            args.init_ckpt,
            device,
            target_obs_dim=model_obs_dim,
            expected_sim_hash=sim_hash_val,
            allow_hash_mismatch=allow_hash_mismatch,
            drop_ep_locked=(not use_rand_lock_obs_flag),
        )
        if loaded_init_model.spatial_arch != place_mode:
            raise ValueError(f"init_ckpt spatial_arch={loaded_init_model.spatial_arch} != {place_mode}")
        loaded_ckpt_map_summary_dim = int(loaded_init_model.map_summary_dim)
        loaded_ckpt_tower_mode = str(getattr(loaded_init_model, "tower_encoder_mode", "flat"))
        loaded_ckpt_decoupled_pq = bool(getattr(loaded_init_model, "decoupled_ptr_query", False))
        loaded_ckpt_legal_tc = bool(getattr(loaded_init_model, "legal_target_cond", False))
        if args.resume:
            start_upd = int(init_ckpt_dict.get("update", 0))
            total_steps = int(init_ckpt_dict.get("total_steps", 0))

    model_map_summary_dim = max(req_map_summary_dim, loaded_ckpt_map_summary_dim)
    if model_map_summary_dim > 0 and place_mode != "oracle_ptr":
        raise ValueError(f"map_summary_dim={model_map_summary_dim} requires --spatial-arch oracle_ptr (got {place_mode})")

    req_tower_mode = str(getattr(args, "tower_encoder_mode", "flat"))
    if loaded_init_model is not None and loaded_ckpt_tower_mode == "decoupled_v1" and req_tower_mode == "flat":
        if args.resume:
            req_tower_mode = "decoupled_v1"
        else:
            raise ValueError(
                f"init_ckpt has tower_encoder_mode='decoupled_v1', cannot downgrade to --tower-encoder-mode flat"
            )
    model_tower_mode = req_tower_mode
    model_decoupled_pq = bool(getattr(args, "decoupled_ptr_query", False)) or loaded_ckpt_decoupled_pq
    model_legal_tc = bool(getattr(args, "legal_target_cond", False)) or loaded_ckpt_legal_tc

    # Build FP32 training model + BF16 inference mirror
    model = V5DFAGruPolicy(
        obs_dim=model_obs_dim,
        num_types=V5_NUM_TYPES,
        spatial_arch=place_mode,
        z_dim=int(args.z_dim),
        hidden=int(args.hidden),
        gru_dim=int(args.gru_dim),
        ptr_dim=int(args.ptr_dim),
        has_ep_locked_feature=use_rand_lock_obs_flag,
        map_summary_dim=model_map_summary_dim,
        tower_encoder_mode=model_tower_mode,
        decoupled_ptr_query=model_decoupled_pq,
        legal_target_cond=model_legal_tc,
    ).to(device)

    if loaded_init_model is not None:
        if model_tower_mode == "decoupled_v1" and loaded_ckpt_tower_mode == "flat":
            zero_c_p2 = bool(getattr(args, "zero_critic_farm_p2_init", True))
            zero_a_p2 = bool(getattr(args, "zero_actor_farm_p2_init", False))
            exp_rep = load_decoupled_from_flat_strict_compat(
                model,
                loaded_init_model.state_dict(),
                zero_critic_farm_p2_init=zero_c_p2,
                zero_actor_farm_p2_init=zero_a_p2,
            )
            print(
                f"[V5-TOWER-ENC] Expanded flat -> decoupled_v1 "
                f"(zero_critic_farm_p2_init={exp_rep.zero_critic_farm_p2_init}, "
                f"zero_actor_farm_p2_init={exp_rep.zero_actor_farm_p2_init}, "
                f"copied_keys={exp_rep.copied_keys}, zero_init={list(exp_rep.zero_init_modules)})",
                flush=True,
            )
        else:
            init_sd_adapted = adapt_v5_upgrade_state_dict(model, loaded_init_model.state_dict())
            ws_report = load_cand_map_summary_state_strict_compat(model, init_sd_adapted)
            if ws_report.zero_initialized_modules:
                print(
                    f"[V5-MAP-SUMMARY] Warm-started legacy map_summary_dim={loaded_ckpt_map_summary_dim} -> "
                    f"{model_map_summary_dim} (mode={ws_report.mode}, zero_init={list(ws_report.zero_initialized_modules)})",
                    flush=True,
                )
            if (model_decoupled_pq and not loaded_ckpt_decoupled_pq) or (model_legal_tc and not loaded_ckpt_legal_tc):
                print(
                    f"[V5-ARCH-UPGRADE] Weight-preserving warm-start: "
                    f"decoupled_ptr_query={loaded_ckpt_decoupled_pq}->{model_decoupled_pq}, "
                    f"legal_target_cond={loaded_ckpt_legal_tc}->{model_legal_tc}",
                    flush=True,
                )
            if (
                model_tower_mode == "decoupled_v1"
                and loaded_ckpt_tower_mode == "decoupled_v1"
                and bool(getattr(args, "reset_critic_farm_residuals_init", False))
                and (not bool(args.resume))
            ):
                reset_critic_farm_residuals_init(model)
                print(
                    "[V5-TOWER-ENC] Reset critic farm residuals & critic_enc_farm p2 cols on warm-start",
                    flush=True,
                )
            if (
                model_tower_mode == "decoupled_v1"
                and loaded_ckpt_tower_mode == "decoupled_v1"
                and bool(getattr(args, "reset_critic_farm_inc_res_only", False))
                and (not bool(args.resume))
            ):
                reset_critic_farm_inc_res_only(model)
                print(
                    "[V5-TOWER-ENC] Reset critic_farm_inc_res ONLY on warm-start "
                    "(preserved critic_tower_pool_res, critic_enc_farm, and all actor weights)",
                    flush=True,
                )
            ace_p2_crater_lift = float(getattr(args, "reset_ace_p2_crater_lift", 0.0))
            if ace_p2_crater_lift > 0.0 and (not bool(args.resume)):
                lift_diag = lift_ace_p2_ptr_crater_init(model, delta_logits=ace_p2_crater_lift)
                print(
                    f"[V5-ACE-LIFT] Applied Ace UpgradeP2 pointer crater lift: "
                    f"delta={lift_diag['delta_logits']:.2f} | k_ref_norm={lift_diag['k_ref_norm']:.4f} "
                    f"| u1_norm={lift_diag['u1_norm']:.4f} | max_off_verb_leak={lift_diag['max_off_verb_leak']:.2e}",
                    flush=True,
                )
        del loaded_init_model

    pol_inf = V5DFAGruPolicy(
        obs_dim=model_obs_dim,
        num_types=V5_NUM_TYPES,
        spatial_arch=place_mode,
        z_dim=int(args.z_dim),
        hidden=int(args.hidden),
        gru_dim=int(args.gru_dim),
        ptr_dim=int(args.ptr_dim),
        has_ep_locked_feature=use_rand_lock_obs_flag,
        map_summary_dim=model_map_summary_dim,
        tower_encoder_mode=model_tower_mode,
        decoupled_ptr_query=model_decoupled_pq,
        legal_target_cond=model_legal_tc,
    ).to(device=device, dtype=amp_dtype).eval()
    _sync_bf16_copy(model, pol_inf)
    if use_cuda:
        pol_inf.gru.flatten_parameters()
        pol_inf.critic_gru.flatten_parameters()

    # Optional Annealed KL-to-Anchor frozen reference policy (BF16 on CUDA, zero PPO-MB anchor forward!)
    kl_anchor_ckpt = str(getattr(args, "kl_anchor_ckpt", "") or "").strip()
    kl_anchor_coef_start = max(0.0, float(getattr(args, "kl_anchor_coef", 0.0)))
    kl_anchor_coef_end = max(0.0, float(getattr(args, "kl_anchor_coef_end", 0.0)))
    kl_anchor_anneal_end = int(getattr(args, "kl_anchor_anneal_end", 0))
    kl_anchor_reverse = bool(getattr(args, "kl_anchor_reverse", False))
    kl_anchor_max_round = max(0, int(getattr(args, "kl_anchor_max_round", 0)))
    kl_anchor_nonwait_mult = max(1.0, float(getattr(args, "kl_anchor_nonwait_mult", 1.0)))
    kl_anchor_ptr_coef = max(0.0, float(getattr(args, "kl_anchor_ptr_coef", 0.0)))
    kl_anchor_mask_subbrf_farm_p2 = bool(getattr(args, "kl_anchor_mask_subbrf_farm_p2", False))
    kl_anchor_dead_ll_only = bool(getattr(args, "kl_anchor_dead_ll_only", False))
    kl_anchor_farm_p1_bonus = max(0.0, float(getattr(args, "kl_anchor_farm_p1_bonus", 0.0)))
    kl_anchor_subbrf_p2_beta = max(0.0, float(getattr(args, "kl_anchor_subbrf_p2_beta", 0.0)))
    kl_anchor_subbrf_p2_hold_frac = max(0.0, min(0.95, float(getattr(args, "kl_anchor_subbrf_p2_hold_frac", 0.60))))
    kl_anchor_farm_conv_steer = max(0.0, float(getattr(args, "kl_anchor_farm_conv_steer", 0.0)))
    kl_anchor_conv_steer_cash_gate = bool(getattr(args, "kl_anchor_conv_steer_cash_gate", False))
    if (kl_anchor_coef_start > 0.0 or kl_anchor_coef_end > 0.0) and not kl_anchor_ckpt:
        raise ValueError("--kl-anchor-coef / --kl-anchor-coef-end > 0 requires --kl-anchor-ckpt")
    kl_anchor_enabled = bool(kl_anchor_ckpt) and (kl_anchor_coef_start > 0.0 or kl_anchor_coef_end > 0.0)
    kl_anchor_ptr_enabled = kl_anchor_enabled and (kl_anchor_ptr_coef > 0.0)
    kl_anchor_conv_steer_r13_dead_code, kl_anchor_r13_dead_warn = check_kl_anchor_conv_steer_r13_dead_code(
        kl_anchor_max_round=kl_anchor_max_round,
        kl_anchor_farm_conv_steer=kl_anchor_farm_conv_steer,
        kl_anchor_conv_steer_cash_gate=kl_anchor_conv_steer_cash_gate,
        kl_anchor_enabled=kl_anchor_enabled,
    )
    anchor_model: Optional[V5DFAGruPolicy] = None
    if kl_anchor_enabled:
        anchor_model, anchor_ckpt_meta = load_v5_model(
            kl_anchor_ckpt,
            device,
            target_obs_dim=model_obs_dim,
            expected_sim_hash=sim_hash_val,
            allow_hash_mismatch=allow_hash_mismatch,
            drop_ep_locked=(not use_rand_lock_obs_flag),
        )
        if anchor_model.map_summary_dim > 0 and map_summaries_gpu is None:
            raise ValueError(
                f"kl_anchor_ckpt has map_summary_dim={anchor_model.map_summary_dim}, "
                f"which requires --spatial-arch oracle_ptr (got {place_mode})"
            )
        anchor_model = anchor_model.to(device=device, dtype=amp_dtype).eval()
        for p_anc in anchor_model.parameters():
            p_anc.requires_grad_(False)
        if use_cuda:
            anchor_model.gru.flatten_parameters()
        max_r_str = f" max_r={kl_anchor_max_round}" if kl_anchor_max_round > 0 else ""
        nw_mult_str = f" nw_mult={kl_anchor_nonwait_mult:g}" if kl_anchor_nonwait_mult > 1.0 else ""
        ptr_c_str = f" ptr_c={kl_anchor_ptr_coef:g}" if kl_anchor_ptr_coef > 0.0 else ""
        subbrf_str = " mask_subbrf_p2=1" if kl_anchor_mask_subbrf_farm_p2 else ""
        dead_ll_str = " dead_ll_only=1" if kl_anchor_dead_ll_only else ""
        fp1_str = f" farm_p1_bonus={kl_anchor_farm_p1_bonus:g}" if kl_anchor_farm_p1_bonus > 0.0 else ""
        sub_beta_str = f" subbrf_beta={kl_anchor_subbrf_p2_beta:g}(hold={kl_anchor_subbrf_p2_hold_frac:.2f})" if kl_anchor_subbrf_p2_beta > 0.0 else ""
        conv_str = f" conv_steer={kl_anchor_farm_conv_steer:g}" if kl_anchor_farm_conv_steer > 0.0 else ""
        conv_cg_str = " conv_cash_gate=1" if kl_anchor_conv_steer_cash_gate else ""
        r13_dead_str = " r13_dead_code=1" if kl_anchor_conv_steer_r13_dead_code else ""
        print(
            f"[V5-KL-ANCHOR] Loaded frozen anchor={kl_anchor_ckpt} "
            f"(obs_dim={anchor_model.obs_dim}, map_sum={anchor_model.map_summary_dim}, "
            f"upd={anchor_ckpt_meta.get('update', -1)}) | "
            f"coef={kl_anchor_coef_start:.4f}->{kl_anchor_coef_end:.4f} "
            f"anneal_end={kl_anchor_anneal_end if kl_anchor_anneal_end > 0 else int(args.updates)} "
            f"mode={'reverse_kl' if kl_anchor_reverse else 'forward_kl'}{max_r_str}{nw_mult_str}{ptr_c_str}{subbrf_str}{dead_ll_str}{fp1_str}{sub_beta_str}{conv_str}{conv_cg_str}{r13_dead_str}",
            flush=True,
        )
        if kl_anchor_conv_steer_r13_dead_code and kl_anchor_r13_dead_warn:
            print(kl_anchor_r13_dead_warn, flush=True)
    elif kl_anchor_subbrf_p2_beta > 0.0:
        dead_ll_str = " dead_ll_only=1" if kl_anchor_dead_ll_only else ""
        print(
            f"[V5-SUBBRF-P2] Enabled standalone complementary NLL beta={kl_anchor_subbrf_p2_beta:g}{dead_ll_str} "
            f"anneal_end={kl_anchor_anneal_end if kl_anchor_anneal_end > 0 else int(args.updates)}",
            flush=True,
        )

    # Separate Actor & Critic AdamW optimizers
    critic_lr_init = float(args.critic_lr) if args.critic_lr > 0.0 else max(float(args.lr), 5e-4)
    actor_adam_eps = float(getattr(args, "actor_adam_eps", 1e-5))
    actor_groups, actor_params = _make_adamw_groups(model, select_critic=False, lr=float(args.lr), weight_decay=float(args.weight_decay))
    critic_groups, critic_params = _make_adamw_groups(model, select_critic=True, lr=critic_lr_init, weight_decay=float(args.weight_decay))
    actor_adam_kwargs: Dict[str, Any] = {"eps": actor_adam_eps}
    critic_adam_kwargs: Dict[str, Any] = {"eps": 1e-5}
    if use_cuda:
        actor_adam_kwargs["fused"] = True
        critic_adam_kwargs["fused"] = True
    opt_actor = torch.optim.AdamW(actor_groups, **actor_adam_kwargs)
    opt_critic = torch.optim.AdamW(critic_groups, **critic_adam_kwargs)

    resume_dims_matched = False
    if args.resume and init_ckpt_dict is not None:
        ckpt_msd = _infer_ckpt_map_summary_dim(init_ckpt_dict)
        ckpt_tm = _infer_ckpt_tower_encoder_mode(init_ckpt_dict)
        ckpt_dpq = infer_ckpt_decoupled_ptr_query(ckpt=init_ckpt_dict)
        ckpt_ltc = infer_ckpt_legal_target_cond(ckpt=init_ckpt_dict)
        if (
            int(init_ckpt_dict.get("obs_dim", model_obs_dim)) == model_obs_dim
            and int(ckpt_msd) == model.map_summary_dim
            and str(ckpt_tm) == str(model.tower_encoder_mode)
            and bool(ckpt_dpq) == bool(model.decoupled_ptr_query)
            and bool(ckpt_ltc) == bool(model.legal_target_cond)
        ):
            resume_dims_matched = True
            if "opt_actor" in init_ckpt_dict:
                opt_actor.load_state_dict(init_ckpt_dict["opt_actor"])
                for pg in opt_actor.param_groups:
                    pg["eps"] = actor_adam_eps
            if "opt_critic" in init_ckpt_dict:
                opt_critic.load_state_dict(init_ckpt_dict["opt_critic"])
        else:
            print(
                f"[V5] Checkpoint dims/arch changed (obs_dim: {init_ckpt_dict.get('obs_dim')} -> {model_obs_dim}, "
                f"map_summary_dim: {ckpt_msd} -> {model.map_summary_dim}, "
                f"tower_encoder_mode: {ckpt_tm} -> {model.tower_encoder_mode}, "
                f"decoupled_ptr_query: {ckpt_dpq} -> {model.decoupled_ptr_query}, "
                f"legal_target_cond: {ckpt_ltc} -> {model.legal_target_cond}); "
                "starting fresh AdamW optimizer moments for adapted checkpoint.",
                flush=True,
            )

    # PFSP League & Self-Play partitioning of external P1 slots
    league_sds: List[Dict[str, torch.Tensor]] = []
    league_names: List[str] = []
    league_tower_modes: List[str] = []
    league_z_roles: List[str] = []
    league_forbid_farm: List[bool] = []
    league_forbid_subbrf_farm_p2: List[bool] = []
    league_disable_reserve: List[bool] = []
    league_wait1_only: List[bool] = []
    league_wins: List[float] = []
    league_games: List[float] = []
    league_ema_wr: List[float] = []
    league_offside_games: List[float] = []
    league_offside_ema_wr: List[float] = []
    league_long4_games: List[float] = []
    league_long4_ema_wr: List[float] = []
    league_long4_fork_skipped: List[int] = []
    league_non_offside_games: List[float] = []
    league_non_offside_ema_wr: List[float] = []
    league_non_offside_fork_skipped: List[int] = []
    league_wins_r1: List[float] = []
    league_games_r1: List[float] = []
    league_wins_fork: List[float] = []
    league_games_fork: List[float] = []
    pfsp_offside_track = bool(getattr(args, "pfsp_offside_track", False))
    pfsp_continuous_severity = bool(getattr(args, "pfsp_continuous_severity", False))
    offside_map_ids_list = [i for i, mp in enumerate(map_paths) if Path(mp).stem.lower() == "offside"]
    offside_map_ids = set(offside_map_ids_list)
    _LONG4_MAP_SLUGS = frozenset(("vortex", "mondrian", "race_track", "marsh"))
    long4_map_ids_list = [i for i, mp in enumerate(map_paths) if Path(mp).stem.lower() in _LONG4_MAP_SLUGS]
    long4_map_ids = set(long4_map_ids_list)
    env_v5_ep_is_forked = np.zeros((N_v5,), dtype=np.bool_)
    opp_obs_dim = model_obs_dim
    opp_map_summary_dim = int(model.map_summary_dim)
    opp_decoupled_pq = bool(int(args.cycle_updates) > 0 and model.decoupled_ptr_query)
    opp_legal_tc = bool(int(args.cycle_updates) > 0 and model.legal_target_cond)
    league_dir = Path(args.league_dir) if args.league_dir else (Path(args.save_dir) / "league")
    if args.league_dir and league_dir.exists():
        loaded_league_models: List[Tuple[V5DFAGruPolicy, dict, str]] = []
        for fp in sorted(glob.glob(str(league_dir / "*.pt")), key=_natural_ckpt_key):
            m_lg, ck = load_v5_model(
                fp,
                torch.device("cpu"),
                target_obs_dim=model_obs_dim,
                expected_sim_hash=sim_hash_val,
                allow_hash_mismatch=allow_hash_mismatch,
            )
            if str(ck.get("arch", "")) != "v5_dfa_gru":
                raise ValueError(f"Non-V5 checkpoint in --league-dir {fp}: arch={ck.get('arch')!r}")
            if m_lg.spatial_arch != place_mode:
                raise ValueError(
                    f"spatial_arch mismatch in --league-dir {fp}: {m_lg.spatial_arch} != {place_mode}"
                )
            if (
                m_lg.z_dim != model.z_dim
                or m_lg.hidden != model.hidden
                or m_lg.gru_dim != model.gru_dim
                or m_lg.ptr_dim != model.ptr_dim
            ):
                raise ValueError(
                    f"Architecture mismatch in --league-dir {fp}: "
                    f"(z={m_lg.z_dim}, h={m_lg.hidden}, g={m_lg.gru_dim}, ptr={m_lg.ptr_dim}) != "
                    f"(z={model.z_dim}, h={model.hidden}, g={model.gru_dim}, ptr={model.ptr_dim})"
                )
            opp_obs_dim = max(opp_obs_dim, int(m_lg.obs_dim))
            opp_map_summary_dim = max(opp_map_summary_dim, int(m_lg.map_summary_dim))
            opp_decoupled_pq = opp_decoupled_pq or bool(getattr(m_lg, "decoupled_ptr_query", False))
            opp_legal_tc = opp_legal_tc or bool(getattr(m_lg, "legal_target_cond", False))
            loaded_league_models.append((m_lg, ck, fp))

        if opp_map_summary_dim > 0 and place_mode != "oracle_ptr":
            raise ValueError(
                f"League contains map_summary_dim={opp_map_summary_dim} checkpoint(s), "
                f"which requires --spatial-arch oracle_ptr (got {place_mode})"
            )

        opp_slot_templates: Dict[str, V5DFAGruPolicy] = {}
        for m_lg, ck, fp in loaded_league_models:
            lg_tmode = str(getattr(m_lg, "tower_encoder_mode", "flat"))
            if lg_tmode not in opp_slot_templates:
                opp_slot_templates[lg_tmode] = V5DFAGruPolicy(
                    obs_dim=opp_obs_dim,
                    num_types=V5_NUM_TYPES,
                    spatial_arch=place_mode,
                    z_dim=int(args.z_dim),
                    hidden=int(args.hidden),
                    gru_dim=int(args.gru_dim),
                    ptr_dim=int(args.ptr_dim),
                    has_ep_locked_feature=(opp_obs_dim == V5_OBS_DIM + 1),
                    map_summary_dim=opp_map_summary_dim,
                    tower_encoder_mode=lg_tmode,
                    decoupled_ptr_query=opp_decoupled_pq,
                    legal_target_cond=opp_legal_tc,
                )
            sd_lg = _adapt_v5_state_dict(m_lg.state_dict(), target_obs_dim=opp_obs_dim, z_dim=m_lg.z_dim)
            sd_lg = adapt_v5_upgrade_state_dict(opp_slot_templates[lg_tmode], sd_lg)
            sd_lg = adapt_state_dict_for_cand_map_summary(opp_slot_templates[lg_tmode], sd_lg)
            league_sds.append({k: v.to(dtype=amp_dtype) for k, v in sd_lg.items()})
            league_names.append(Path(fp).stem)
            league_tower_modes.append(lg_tmode)
            ck_z = str(ck.get("strategy_z", "")).strip().lower()
            if ck_z == "mix":
                ck_z = "uncond"
            elif ck_z not in STRATEGY_Z_MAP:
                ck_z = ""
            league_z_roles.append(ck_z)
            league_forbid_farm.append(bool(ck.get("forbid_farm", False)))
            league_forbid_subbrf_farm_p2.append(bool(ck.get("forbid_subbrf_farm_p2", False)))
            league_disable_reserve.append(bool(ck.get("disable_reserve", False)))
            league_wait1_only.append(bool(ck.get("wait1_only", False)))
            league_wins.append(0.0)
            league_games.append(0.0)
            league_ema_wr.append(0.5)
            league_offside_games.append(0.0)
            league_offside_ema_wr.append(0.5)
            league_long4_games.append(0.0)
            league_long4_ema_wr.append(0.5)
            league_long4_fork_skipped.append(0)
            league_non_offside_games.append(0.0)
            league_non_offside_ema_wr.append(0.5)
            league_non_offside_fork_skipped.append(0)
            league_wins_r1.append(0.0)
            league_games_r1.append(0.0)
            league_wins_fork.append(0.0)
            league_games_fork.append(0.0)

    has_league_slots = (n_ext > 0) and (args.league_frac > 0.0) and (len(league_sds) > 0 or args.cycle_updates > 0)
    n_pfsp = int(round(n_ext * float(args.league_frac))) if has_league_slots else 0
    n_sp = n_ext - n_pfsp
    dual_sp = bool(args.dual_selfplay) and (not args.no_dual_selfplay) and (args.shaping == 0.0) and (n_sp > 0)
    L = N + (n_sp if dual_sp else 0)
    wait1_only, wait1_only_p1 = configure_env_wait1_only(env, wait1_only, league_wait1_only, n_pfsp=n_pfsp)
    forbid_subbrf_farm_p2, forbid_subbrf_p1_rust = configure_env_forbid_subbrf_farm_p2(
        env, forbid_subbrf_farm_p2, league_forbid_subbrf_farm_p2, n_pfsp=n_pfsp
    )

    # Simultaneous K_sim-slot PFSP opponent models (supports uniform OR mixed flat+decoupled_v1 leagues!)
    k_sim = resolve_pfsp_k_sim(int(getattr(args, "pfsp_k_sim", 4)), n_pfsp)
    pfsp_slot_slices: List[Tuple[int, int]] = partition_pfsp_slices(n_pfsp, k_sim)
    req_offside_slots = max(0, int(getattr(args, "pfsp_offside_slots", 0)))
    pfsp_offside_slots = (
        req_offside_slots
        if (req_offside_slots > 0 and len(offside_map_ids) > 0 and k_sim > 1 and req_offside_slots < k_sim)
        else 0
    )
    req_long4_slots = max(0, int(getattr(args, "pfsp_long4_slots", 0)))
    pfsp_long4_slots = (
        req_long4_slots
        if (
            req_long4_slots > 0
            and len(long4_map_ids_list) > 0
            and k_sim > pfsp_offside_slots
            and (pfsp_offside_slots + req_long4_slots) <= k_sim
        )
        else 0
    )
    if pfsp_offside_slots > 0:
        off_envs_by_mid: Dict[int, List[int]] = {mid: [] for mid in offside_map_ids_list}
        off_tot_envs = 0
        for s_i in range(pfsp_offside_slots):
            lo_s, hi_s = pfsp_slot_slices[s_i]
            for idx_in_slot, k_e in enumerate(range(lo_s, hi_s)):
                mid_off = int(offside_map_ids_list[idx_in_slot % len(offside_map_ids_list)])
                off_envs_by_mid[mid_off].append(int(ext_p1_idx[n_sp + k_e]))
                off_tot_envs += 1
        if off_tot_envs > 0 and hasattr(env, "set_env_map_locks"):
            for mid_off, e_list in off_envs_by_mid.items():
                if e_list:
                    env.set_env_map_locks(e_list, int(mid_off), forbid_fork=True)
            off_names_str = ",".join(
                f"map_id={mid_off}({len(e_list)})"
                for mid_off, e_list in off_envs_by_mid.items()
                if e_list
            )
            print(
                f"[V5-PFSP-OFFSIDE-LOCK] Locked {off_tot_envs} envs across "
                f"slots 0..{pfsp_offside_slots - 1} round-robin to [{off_names_str}] (forbid_fork=True)",
                flush=True,
            )
    if pfsp_long4_slots > 0:
        l4_envs_by_mid: Dict[int, List[int]] = {mid: [] for mid in long4_map_ids_list}
        l4_tot_envs = 0
        for s_i in range(pfsp_offside_slots, pfsp_offside_slots + pfsp_long4_slots):
            lo_s, hi_s = pfsp_slot_slices[s_i]
            for idx_in_slot, k_e in enumerate(range(lo_s, hi_s)):
                mid_l4 = int(long4_map_ids_list[idx_in_slot % len(long4_map_ids_list)])
                l4_envs_by_mid[mid_l4].append(int(ext_p1_idx[n_sp + k_e]))
                l4_tot_envs += 1
        if l4_tot_envs > 0 and hasattr(env, "set_env_map_locks"):
            for mid_l4, e_list in l4_envs_by_mid.items():
                if e_list:
                    env.set_env_map_locks(e_list, int(mid_l4), forbid_fork=False)
            l4_names_str = ",".join(
                f"{Path(map_paths[mid_l4]).stem}({len(e_list)})"
                for mid_l4, e_list in l4_envs_by_mid.items()
                if e_list
            )
            print(
                f"[V5-PFSP-LONG4-LOCK] Locked {l4_tot_envs} envs across "
                f"slots {pfsp_offside_slots}..{pfsp_offside_slots + pfsp_long4_slots - 1} "
                f"round-robin to [{l4_names_str}] (forbid_fork=False)",
                flush=True,
            )
    opp_slots_by_mode: Dict[str, List[Optional[V5DFAGruPolicy]]] = {
        tm: [None] * k_sim for tm in VALID_TOWER_ENCODER_MODES
    }
    opp_static_keys_by_mode: Dict[str, List[Optional[torch.Tensor]]] = {
        tm: [None] * k_sim for tm in VALID_TOWER_ENCODER_MODES
    }
    slot_active_mode: List[str] = [str(model.tower_encoder_mode)] * k_sim
    pfsp_slot_tmask_and = torch.ones((max(1, k_sim), V5_NUM_TYPES), dtype=torch.bool, device=device)
    pfsp_slot_forbid_subbrf = torch.zeros((max(1, k_sim),), dtype=torch.bool, device=device)
    pfsp_slot_z = (
        torch.zeros((max(1, k_sim), model.z_dim), dtype=amp_dtype, device=device)
        if model.z_dim > 0
        else None
    )
    slot_active_idx: List[int] = [-1] * k_sim
    slot_next_rotate = 0
    pfsp_env_slot = np.zeros((max(1, n_ext),), dtype=np.int64)
    for s_i, (lo_s, hi_s) in enumerate(pfsp_slot_slices):
        pfsp_env_slot[n_sp + lo_s : n_sp + hi_s] = s_i

    def _ensure_opp_slots_allocated(tmode: str) -> None:
        slots_m = opp_slots_by_mode[tmode]
        keys_m = opp_static_keys_by_mode[tmode]
        for s_i in range(k_sim):
            if slots_m[s_i] is None:
                m_opp = V5DFAGruPolicy(
                    obs_dim=opp_obs_dim,
                    num_types=V5_NUM_TYPES,
                    spatial_arch=place_mode,
                    z_dim=int(args.z_dim),
                    hidden=int(args.hidden),
                    gru_dim=int(args.gru_dim),
                    ptr_dim=int(args.ptr_dim),
                    has_ep_locked_feature=(opp_obs_dim == V5_OBS_DIM + 1),
                    map_summary_dim=opp_map_summary_dim,
                    tower_encoder_mode=tmode,
                    decoupled_ptr_query=opp_decoupled_pq,
                    legal_target_cond=opp_legal_tc,
                ).to(device=device, dtype=amp_dtype).eval()
                if use_cuda:
                    m_opp.gru.flatten_parameters()
                    m_opp.critic_gru.flatten_parameters()
                slots_m[s_i] = m_opp
                if place_mode == "oracle_ptr":
                    with torch.no_grad():
                        keys_m[s_i] = m_opp.encode_oracle_static_keys(cand_feats_gpu)

    def _load_pfsp_into_slot(slot_i: int, league_idx: int) -> None:
        opp_tmode = (
            league_tower_modes[league_idx]
            if (0 <= league_idx < len(league_tower_modes))
            else "flat"
        )
        _ensure_opp_slots_allocated(opp_tmode)
        m_opp = opp_slots_by_mode[opp_tmode][slot_i]
        assert m_opp is not None
        _load_sd_inplace(m_opp, league_sds[league_idx])
        slot_active_idx[slot_i] = league_idx
        slot_active_mode[slot_i] = opp_tmode
        if place_mode == "oracle_ptr":
            with torch.no_grad():
                k_new = m_opp.encode_oracle_static_keys(cand_feats_gpu)
                keys_m = opp_static_keys_by_mode[opp_tmode]
                if keys_m[slot_i] is None:
                    keys_m[slot_i] = k_new
                else:
                    keys_m[slot_i].copy_(k_new)
        # Update static per-slot mask & z in-place (fixed GPU addresses for CUDA Graphs!)
        opp_ff = league_forbid_farm[league_idx] if (0 <= league_idx < len(league_forbid_farm)) else False
        opp_fsb = (
            league_forbid_subbrf_farm_p2[league_idx]
            if (0 <= league_idx < len(league_forbid_subbrf_farm_p2))
            else False
        )
        opp_dr = league_disable_reserve[league_idx] if (0 <= league_idx < len(league_disable_reserve)) else False
        opp_w1 = league_wait1_only[league_idx] if (0 <= league_idx < len(league_wait1_only)) else False
        tm_row = build_pfsp_slot_tmask_and(
            forbid_farm=opp_ff,
            disable_reserve=opp_dr,
            wait1_only=opp_w1,
            device=device,
        )
        pfsp_slot_tmask_and[slot_i].copy_(tm_row)
        pfsp_slot_forbid_subbrf[slot_i].fill_(bool(opp_fsb))
        if pfsp_slot_z is not None:
            opp_z_role = league_z_roles[league_idx] if (0 <= league_idx < len(league_z_roles)) else ""
            if opp_z_role and opp_z_role in STRATEGY_Z_MAP:
                vec = STRATEGY_Z_MAP[opp_z_role]
                z_row = torch.zeros((model.z_dim,), dtype=amp_dtype, device=device)
                for j in range(min(model.z_dim, len(vec))):
                    if vec[j] != 0.0:
                        z_row[j] = vec[j]
                pfsp_slot_z[slot_i].copy_(z_row)
            else:
                pfsp_slot_z[slot_i].zero_()

    # Optional payoff-matrix JSON (from eval_v5_scoreboard.py --h2h --out-json ...) for PFSP weighting
    payoff_wr_by_name: Dict[str, float] = {}
    payoff_nash_by_name: Dict[str, float] = {}
    payoff_nash_off_by_name: Dict[str, float] = {}
    payoff_nash_l4_by_name: Dict[str, float] = {}
    payoff_nash_mm_by_name: Dict[str, float] = {}
    if args.payoff_json:
        p_json = json.loads(Path(args.payoff_json).read_text(encoding="utf-8"))
        h2h_data = p_json.get("h2h") or {}
        mat_dict = h2h_data.get("matrix") or {}
        # Build aliases per label using checkpoint metadata paths (handles .../latest.pt cleanly)
        label_aliases: Dict[str, List[str]] = {}
        for ck_ent in p_json.get("checkpoints") or []:
            meta_c = ck_ent.get("meta") or {}
            lb_c = str(meta_c.get("label", ""))
            if not lb_c:
                continue
            al = [lb_c]
            p_str = str(meta_c.get("path", ""))
            if p_str:
                pp = Path(p_str)
                if pp.parent.name and pp.parent.name not in (".", "checkpoints_step2", "checkpoints_step1_ab"):
                    al.append(pp.parent.name)
                if pp.stem and pp.stem != "latest":
                    al.append(pp.stem)
            base_lb = lb_c.split(":")[0].split("/")[-1]
            if base_lb and base_lb != "latest":
                al.append(base_lb)
            label_aliases[lb_c] = al
        if mat_dict:
            labels_m = list(mat_dict.keys())
            m_sz = len(labels_m)
            # Identify learner row (matches run_name / init_ckpt parent or stem, or last/first row)
            self_lbl = None
            cand_names = [
                args.run_name,
                Path(args.init_ckpt).parent.name if args.init_ckpt else "",
                Path(args.init_ckpt).stem if args.init_ckpt else "",
                "latest",
            ]
            for cn in cand_names:
                if not cn:
                    continue
                for lb_c in labels_m:
                    if cn == lb_c or cn in label_aliases.get(lb_c, []):
                        self_lbl = lb_c
                        break
                if self_lbl is not None:
                    break
            if self_lbl is None and labels_m:
                self_lbl = labels_m[0]
            if self_lbl is not None:
                for col_lb, cell in mat_dict.get(self_lbl, {}).items():
                    wr_v = float(cell["wr_pct"]) / 100.0
                    for ak in label_aliases.get(col_lb, [col_lb, col_lb.split(":")[0].split("/")[-1]]):
                        payoff_wr_by_name[ak] = wr_v
            # Extract or solve Zero-Sum Maximin Nash weights over the payoff matrix
            nash_block = h2h_data.get("nash")
            if nash_block and isinstance(nash_block.get("weights"), dict):
                for lb, w in nash_block["weights"].items():
                    for ak in label_aliases.get(lb, [lb, lb.split(":")[0].split("/")[-1]]):
                        payoff_nash_by_name[ak] = float(w)
                if isinstance(nash_block.get("weights_off"), dict):
                    for lb, w in nash_block["weights_off"].items():
                        for ak in label_aliases.get(lb, [lb, lb.split(":")[0].split("/")[-1]]):
                            payoff_nash_off_by_name[ak] = float(w)
                if isinstance(nash_block.get("weights_mm"), dict):
                    for lb, w in nash_block["weights_mm"].items():
                        for ak in label_aliases.get(lb, [lb, lb.split(":")[0].split("/")[-1]]):
                            payoff_nash_mm_by_name[ak] = float(w)
                l4_src_block = nash_block.get("weights_l4") or nash_block.get("long4_weights")
                if isinstance(l4_src_block, dict):
                    for lb, w in l4_src_block.items():
                        for ak in label_aliases.get(lb, [lb, lb.split(":")[0].split("/")[-1]]):
                            payoff_nash_l4_by_name[ak] = float(w)
            elif m_sz >= 2:
                from scripts.eval_v5_scoreboard import solve_zero_sum_nash

                A = np.zeros((m_sz, m_sz), dtype=np.float64)
                for i_m, r_lb in enumerate(labels_m):
                    for j_m, c_lb in enumerate(labels_m):
                        if i_m != j_m and c_lb in mat_dict.get(r_lb, {}):
                            A[i_m, j_m] = (float(mat_dict[r_lb][c_lb]["wr_pct"]) - 50.0) / 50.0
                nash_w, _, _, _ = solve_zero_sum_nash(A)
                for lb, w in zip(labels_m, nash_w.tolist()):
                    for ak in label_aliases.get(lb, [lb, lb.split(":")[0].split("/")[-1]]):
                        payoff_nash_by_name[ak] = float(w)

    pfsp_regime_scoped = bool(getattr(args, "pfsp_regime_scoped", False))
    pfsp_single_cap_default = _validate_single_cap_value(
        float(getattr(args, "pfsp_nash_single_cap", 0.28)), "pfsp_nash_single_cap"
    )
    pfsp_single_cap_off = pfsp_single_cap_default
    pfsp_single_cap_l4 = pfsp_single_cap_default
    pfsp_single_cap_mm = pfsp_single_cap_default

    pfsp_init_weights_json = str(getattr(args, "pfsp_init_weights_json", "") or "").strip()
    if pfsp_init_weights_json:
        iw_data = json.loads(Path(pfsp_init_weights_json).read_text(encoding="utf-8"))
        iw_parsed = load_and_validate_pfsp_init_weights(
            iw_data,
            league_names=league_names,
            default_single_cap=pfsp_single_cap_default,
            default_regime_scoped=pfsp_regime_scoped,
            allow_unknown_keys=bool(getattr(args, "pfsp_allow_unknown_keys", False)),
        )
        pfsp_regime_scoped = bool(iw_parsed["regime_scoped"])
        pfsp_single_cap_off = float(iw_parsed["single_cap_off"])
        pfsp_single_cap_l4 = float(iw_parsed["single_cap_l4"])
        pfsp_single_cap_mm = float(iw_parsed["single_cap_mm"])
        payoff_nash_by_name.update(iw_parsed["weights"])
        payoff_nash_off_by_name.update(iw_parsed["off_weights"])
        payoff_nash_mm_by_name.update(iw_parsed["mm_weights"])
        payoff_nash_l4_by_name.update(iw_parsed["long4_weights"])

    pfsp_mode = str(args.pfsp_mode)
    validate_pfsp_mode_regime_scoped(pfsp_mode, pfsp_regime_scoped)
    if pfsp_mode in ("nash", "nash_adapt"):
        if (not args.payoff_json and not pfsp_init_weights_json) or not payoff_nash_by_name:
            raise ValueError(
                f"--pfsp-mode {pfsp_mode} requires --payoff-json or --pfsp-init-weights-json with valid Nash weights "
                "(refusing to silently fall back to non-EMA 'hard')."
            )
        missing_nash = [nm for nm in league_names if nm not in payoff_nash_by_name]
        if missing_nash:
            raise ValueError(
                f"--pfsp-mode {pfsp_mode}: unmatched league opponent(s) missing from Nash weights: "
                f"{missing_nash} (available: {sorted(payoff_nash_by_name.keys())})"
            )

    def _build_base_p(
        w_map: Mapping[str, float],
        fallback_map: Optional[Mapping[str, float]],
        label: str = "regime",
    ) -> Optional[np.ndarray]:
        if len(league_names) == 0:
            return None
        if fallback_map is None:
            raw_nw = np.array(
                [max(0.0, float(w_map.get(nm, 0.0))) for nm in league_names],
                dtype=np.float64,
            )
        else:
            raw_nw = np.array(
                [max(0.0, float(w_map.get(nm, fallback_map.get(nm, 0.0)))) for nm in league_names],
                dtype=np.float64,
            )
        nw_sum = float(raw_nw.sum())
        if nw_sum <= 0.0:
            if pfsp_regime_scoped:
                raise ValueError(
                    f"_build_base_p({label}): regime weights sum to {nw_sum} <= 0.0 across league_names "
                    "under pfsp_regime_scoped=True; refusing to silently collapse to uniform."
                )
            return np.full((len(league_names),), 1.0 / float(len(league_names)), dtype=np.float64)
        return raw_nw / nw_sum

    nash_base_probs: Optional[np.ndarray] = (
        _build_base_p(payoff_nash_by_name, None if pfsp_regime_scoped else payoff_nash_by_name, label="pooled")
        if pfsp_mode == "nash_adapt" and len(league_names) > 0
        else None
    )
    nash_base_probs_off: Optional[np.ndarray] = (
        _build_base_p(
            payoff_nash_off_by_name or payoff_nash_by_name,
            None if (pfsp_regime_scoped and bool(payoff_nash_off_by_name)) else payoff_nash_by_name,
            label="offside",
        )
        if pfsp_mode == "nash_adapt" and len(league_names) > 0
        else None
    )
    nash_base_probs_mm: Optional[np.ndarray] = (
        _build_base_p(
            payoff_nash_mm_by_name or payoff_nash_by_name,
            None if (pfsp_regime_scoped and bool(payoff_nash_mm_by_name)) else payoff_nash_by_name,
            label="multimap",
        )
        if pfsp_mode == "nash_adapt" and len(league_names) > 0
        else None
    )
    nash_base_probs_l4: Optional[np.ndarray] = (
        _build_base_p(
            payoff_nash_l4_by_name or payoff_nash_mm_by_name or payoff_nash_by_name,
            None
            if (pfsp_regime_scoped and bool(payoff_nash_l4_by_name))
            else (payoff_nash_mm_by_name or payoff_nash_by_name),
            label="long4",
        )
        if pfsp_mode == "nash_adapt" and len(league_names) > 0
        else None
    )

    def _guard_regime_single_cap(cap: float, base_p: Optional[np.ndarray], label: str) -> float:
        if base_p is None or int(base_p.size) == 0:
            return cap
        k_act = int(np.count_nonzero(base_p > 0.0)) if pfsp_regime_scoped else int(base_p.size)
        if k_act > 0:
            min_feas = 1.0 / float(k_act)
            if cap < min_feas - 1e-12:
                clamped = float(min(1.0, min_feas))
                warn_msg = (
                    f"[PFSP-WARN] {label}: single_cap={cap:.4f} < 1/K_act={min_feas:.4f} "
                    f"(K_act={k_act}) -> UNIFORM COLLAPSE across all {k_act} active opponents "
                    f"(clamping safely to {clamped:.4f})."
                )
                print(warn_msg, flush=True)
                warnings.warn(warn_msg, RuntimeWarning, stacklevel=2)
                return clamped
        return cap

    if pfsp_mode == "nash_adapt" and len(league_names) > 0:
        pfsp_single_cap_default = _guard_regime_single_cap(pfsp_single_cap_default, nash_base_probs, "PFSP-POOLED")
        if pfsp_offside_slots > 0:
            pfsp_single_cap_off = _guard_regime_single_cap(pfsp_single_cap_off, nash_base_probs_off, "PFSP-OFF")
        if pfsp_long4_slots > 0:
            pfsp_single_cap_l4 = _guard_regime_single_cap(pfsp_single_cap_l4, nash_base_probs_l4, "PFSP-L4")
        if pfsp_offside_slots > 0 or pfsp_long4_slots > 0:
            pfsp_single_cap_mm = _guard_regime_single_cap(pfsp_single_cap_mm, nash_base_probs_mm, "PFSP-MM")

    def _pfsp_slot_regime(s_i: int) -> str:
        if pfsp_offside_slots > 0 and s_i < pfsp_offside_slots:
            return "offside"
        if pfsp_long4_slots > 0 and s_i < pfsp_offside_slots + pfsp_long4_slots:
            return "long4"
        return "multimap" if (pfsp_offside_slots > 0 or pfsp_long4_slots > 0) else "pooled"

    def _compute_pfsp_probs(regime: str = "pooled") -> np.ndarray:
        M = len(league_sds)
        if M == 0:
            return np.empty((0,), dtype=np.float64)
        if pfsp_mode == "uniform":
            return np.full((M,), 1.0 / M, dtype=np.float64)
        if pfsp_mode == "nash":
            missing_now = [nm for nm in league_names if nm not in payoff_nash_by_name]
            if missing_now:
                raise ValueError(
                    f"--pfsp-mode nash: unmatched league opponent(s) missing from Nash weights: "
                    f"{missing_now} (available: {sorted(payoff_nash_by_name.keys())})"
                )
            if regime == "offside":
                src_map = payoff_nash_off_by_name or payoff_nash_by_name
            elif regime == "long4":
                src_map = payoff_nash_l4_by_name or payoff_nash_mm_by_name or payoff_nash_by_name
            elif regime == "multimap":
                src_map = payoff_nash_mm_by_name or payoff_nash_by_name
            else:
                src_map = payoff_nash_by_name
            weights = np.array([float(src_map.get(nm, payoff_nash_by_name[nm])) for nm in league_names], dtype=np.float64)
            return compute_pfsp_probs_with_mix(weights, floor=0.005, uniform_mix=0.05)
        if pfsp_mode == "nash_adapt":
            missing_now = [nm for nm in league_names if nm not in payoff_nash_by_name]
            if missing_now:
                raise ValueError(
                    f"--pfsp-mode nash_adapt: unmatched league opponent(s) missing from Nash weights: "
                    f"{missing_now} (available: {sorted(payoff_nash_by_name.keys())})"
                )
            if regime == "offside":
                base_p = (
                    nash_base_probs_off
                    if (nash_base_probs_off is not None and int(nash_base_probs_off.size) == M)
                    else _build_base_p(
                        payoff_nash_off_by_name or payoff_nash_by_name,
                        None if (pfsp_regime_scoped and bool(payoff_nash_off_by_name)) else payoff_nash_by_name,
                    )
                )
                return compute_nash_adapt_probs(
                    base_p,
                    np.asarray(league_offside_ema_wr, dtype=np.float64),
                    np.asarray(league_offside_games, dtype=np.float64),
                    single_cap=pfsp_single_cap_off,
                    min_floor=float(getattr(args, "pfsp_nash_min_floor", 0.01)),
                    min_games_explore=int(getattr(args, "pfsp_nash_min_explore", 0)),
                    continuous_severity=pfsp_continuous_severity,
                    active_mask=(base_p > 0.0) if pfsp_regime_scoped else None,
                )
            if regime == "long4":
                base_p = (
                    nash_base_probs_l4
                    if (nash_base_probs_l4 is not None and int(nash_base_probs_l4.size) == M)
                    else _build_base_p(
                        payoff_nash_l4_by_name or payoff_nash_mm_by_name or payoff_nash_by_name,
                        None
                        if (pfsp_regime_scoped and bool(payoff_nash_l4_by_name))
                        else (payoff_nash_mm_by_name or payoff_nash_by_name),
                    )
                )
                return compute_nash_adapt_probs(
                    base_p,
                    np.asarray(league_long4_ema_wr, dtype=np.float64),
                    np.asarray(league_long4_games, dtype=np.float64),
                    single_cap=pfsp_single_cap_l4,
                    min_floor=float(getattr(args, "pfsp_nash_min_floor", 0.01)),
                    min_games_explore=int(getattr(args, "pfsp_nash_min_explore", 0)),
                    continuous_severity=pfsp_continuous_severity,
                    active_mask=(base_p > 0.0) if pfsp_regime_scoped else None,
                )
            if regime == "multimap":
                base_p = (
                    nash_base_probs_mm
                    if (nash_base_probs_mm is not None and int(nash_base_probs_mm.size) == M)
                    else _build_base_p(
                        payoff_nash_mm_by_name or payoff_nash_by_name,
                        None if (pfsp_regime_scoped and bool(payoff_nash_mm_by_name)) else payoff_nash_by_name,
                    )
                )
                return compute_nash_adapt_probs(
                    base_p,
                    np.asarray(league_non_offside_ema_wr, dtype=np.float64),
                    np.asarray(league_non_offside_games, dtype=np.float64),
                    single_cap=pfsp_single_cap_mm,
                    min_floor=float(getattr(args, "pfsp_nash_min_floor", 0.01)),
                    min_games_explore=int(getattr(args, "pfsp_nash_min_explore", 0)),
                    continuous_severity=pfsp_continuous_severity,
                    active_mask=(base_p > 0.0) if pfsp_regime_scoped else None,
                )
            if nash_base_probs is not None and int(nash_base_probs.size) == M:
                base_p = nash_base_probs
            else:
                base_p = _build_base_p(payoff_nash_by_name, None if pfsp_regime_scoped else payoff_nash_by_name)
            return compute_nash_adapt_probs(
                base_p,
                np.asarray(league_ema_wr, dtype=np.float64),
                np.asarray(league_games, dtype=np.float64),
                single_cap=pfsp_single_cap_default,
                min_floor=float(getattr(args, "pfsp_nash_min_floor", 0.01)),
                ema_offside_wrs=(np.asarray(league_offside_ema_wr, dtype=np.float64) if pfsp_offside_track else None),
                games_offside=(np.asarray(league_offside_games, dtype=np.float64) if pfsp_offside_track else None),
                min_games_explore=int(getattr(args, "pfsp_nash_min_explore", 0)),
                continuous_severity=pfsp_continuous_severity,
                active_mask=(base_p > 0.0) if pfsp_regime_scoped else None,
            )
        weights = np.empty((M,), dtype=np.float64)
        for i, name in enumerate(league_names):
            if regime == "offside" and float(league_offside_games[i]) >= 5.0:
                wr = float(league_offside_ema_wr[i])
            elif regime == "long4" and float(league_long4_games[i]) >= 5.0:
                wr = float(league_long4_ema_wr[i])
            elif regime == "multimap" and float(league_non_offside_games[i]) >= 5.0:
                wr = float(league_non_offside_ema_wr[i])
            else:
                n_live = float(league_games[i])
                if n_live >= 10.0:
                    wr = float(league_wins[i]) / n_live
                elif name in payoff_wr_by_name:
                    prior_w = 10.0 - n_live
                    wr = (prior_w * payoff_wr_by_name[name] + float(league_wins[i])) / 10.0
                elif n_live > 0.0:
                    wr = (5.0 + float(league_wins[i])) / (10.0 + n_live)
                else:
                    wr = 0.5
            if pfsp_mode == "var":
                weights[i] = wr * (1.0 - wr)
            else:
                weights[i] = (1.0 - wr) ** 2
        return compute_pfsp_probs_with_mix(weights, floor=0.005, uniform_mix=0.05)

    pfsp_rng = np.random.default_rng(int(args.seed) + 31337)
    if n_pfsp > 0 and k_sim > 0 and len(league_sds) > 0:
        if pfsp_offside_slots > 0 or pfsp_long4_slots > 0:
            p_off_start = _compute_pfsp_probs("offside")
            p_l4_start = _compute_pfsp_probs("long4")
            p_mm_start = _compute_pfsp_probs("multimap")
            start_off = (
                select_startup_pfsp_k_slots(p_off_start, k_sim=pfsp_offside_slots, rng=pfsp_rng)
                if pfsp_offside_slots > 0
                else []
            )
            start_l4 = (
                select_startup_pfsp_k_slots(p_l4_start, k_sim=pfsp_long4_slots, rng=pfsp_rng)
                if pfsp_long4_slots > 0
                else []
            )
            n_mm_slots = k_sim - pfsp_offside_slots - pfsp_long4_slots
            start_mm = (
                select_startup_pfsp_k_slots(p_mm_start, k_sim=n_mm_slots, rng=pfsp_rng)
                if n_mm_slots > 0
                else []
            )
            start_indices = start_off + start_l4 + start_mm
            for s_i, l_idx in enumerate(start_indices):
                _load_pfsp_into_slot(s_i, l_idx)

            def _reg_tag_and_p(s_i: int, l_idx: int) -> Tuple[str, float]:
                reg = _pfsp_slot_regime(s_i)
                if reg == "offside":
                    return "OFF", float(p_off_start[l_idx])
                if reg == "long4":
                    return "L4", float(p_l4_start[l_idx])
                return "MM", float(p_mm_start[l_idx])

            slot_desc = ", ".join(
                f"slot{s_i}[{_reg_tag_and_p(s_i, l_idx)[0]}]={league_names[l_idx]}"
                f"({100.0 * _reg_tag_and_p(s_i, l_idx)[1]:.1f}%, envs={hi_s - lo_s})"
                for s_i, (l_idx, (lo_s, hi_s)) in enumerate(zip(start_indices, pfsp_slot_slices))
            )
            print(
                f"[V5-PFSP] Startup K_sim={k_sim} slots "
                f"(offside_slots={pfsp_offside_slots}, long4_slots={pfsp_long4_slots}): {slot_desc}",
                flush=True,
            )
        else:
            p_start = _compute_pfsp_probs("pooled")
            start_indices = select_startup_pfsp_k_slots(p_start, k_sim=k_sim, rng=pfsp_rng)
            for s_i, l_idx in enumerate(start_indices):
                _load_pfsp_into_slot(s_i, l_idx)
            slot_desc = ", ".join(
                f"slot{s_i}={league_names[l_idx]}({100.0 * float(p_start[l_idx]):.1f}%, envs={hi_s - lo_s})"
                for s_i, (l_idx, (lo_s, hi_s)) in enumerate(zip(start_indices, pfsp_slot_slices))
            )
            print(f"[V5-PFSP] Startup K_sim={k_sim} slots: {slot_desc}", flush=True)

    def _reset_pfsp_slot_hidden(slot_i: int) -> None:
        if not (0 <= slot_i < len(pfsp_slot_slices)):
            return
        lo_s, hi_s = pfsp_slot_slices[slot_i]
        if use_cuda_graphs and cg_state is not None and cg_state["h_pfsp"] is not None:
            cg_state["h_pfsp"][:, lo_s:hi_s, :].zero_()
        elif h_p1 is not None:
            h_p1[:, n_sp + lo_s : n_sp + hi_s, :].zero_()

    def _maybe_rotate_pfsp(upd: int = 0) -> None:
        nonlocal slot_next_rotate
        if n_pfsp <= 0 or k_sim <= 0 or len(league_sds) <= 1:
            return
        target_slot = int(slot_next_rotate) % k_sim
        if pfsp_offside_slots > 0 or pfsp_long4_slots > 0:
            regime_s = _pfsp_slot_regime(target_slot)
            probs = _compute_pfsp_probs(regime_s)
            reg_tag = "[OFF]" if regime_s == "offside" else ("[L4]" if regime_s == "long4" else "[MM]")
        else:
            probs = _compute_pfsp_probs("pooled")
            reg_tag = ""
        s_rot, new_idx, slot_next_rotate, changed = rotate_pfsp_slot_round_robin(
            slot_active_idx, slot_next_rotate, probs, pfsp_rng
        )
        old_idx = slot_active_idx[s_rot]
        old_name = league_names[old_idx] if (0 <= old_idx < len(league_names)) else "none"
        new_name = league_names[new_idx]
        lo_s, hi_s = pfsp_slot_slices[s_rot]
        if changed:
            _load_pfsp_into_slot(s_rot, new_idx)
            _reset_pfsp_slot_hidden(s_rot)
        print(
            f"[V5-PFSP] Rotate@U{upd}: slot{s_rot}{reg_tag} {old_name}->{new_name} "
            f"({'swapped' if changed else 'noop'}, p={100.0 * float(probs[new_idx]):.1f}%, envs={hi_s - lo_s})",
            flush=True,
        )

    # Bitmasks, P1 compact swap cols & sim2real mask
    bit_masks_64 = _make_bit_masks_64(device)
    bit_masks_24 = _make_bit_masks_24(device)
    bit_masks_16 = _make_bit_masks_16(device)
    v4_swap_cols, tail_swap_cols = _make_v5_swap_cols(device)
    sim2real_mask = build_sim2real_obs_mask(model_obs_dim, device, amp_dtype) if args.sim2real else None
    sim2real_mask_f32 = build_sim2real_obs_mask(model_obs_dim, device, torch.float32) if args.sim2real else None

    # Pre-upload constant index tensors once before the training loop
    ext_p1_idx_gpu = torch.from_numpy(ext_p1_idx).to(device) if n_ext > 0 else None
    sp_env_t = torch.from_numpy(ext_p1_idx[:n_sp]).to(device) if n_sp > 0 else None
    pfsp_idx_np = np.arange(n_sp, n_ext, dtype=np.int64) if n_pfsp > 0 else None
    pfsp_idx_t = torch.from_numpy(pfsp_idx_np).to(device) if n_pfsp > 0 else None

    # Static map features for ResUNet
    static_map_grid_inf = pol_inf.build_static_map_grid(sp_table_gpu) if place_mode == "resunet_micro" else None
    static_map_grid_tr = model.build_static_map_grid(sp_table_gpu.float()) if place_mode == "resunet_micro" else None

    # Pre-allocated pinned CPU buffers for fast DMA H2D transfers
    def _pin_np(shape: Tuple[int, ...], torch_dtype: torch.dtype, np_view_dtype=None) -> Tuple[torch.Tensor, np.ndarray]:
        alloc_dtype = torch.int16 if torch_dtype == torch.bfloat16 else torch_dtype
        t_raw = torch.empty(shape, dtype=alloc_dtype, pin_memory=use_cuda)
        arr = t_raw.numpy()
        if np_view_dtype is not None:
            arr = arr.view(np_view_dtype)
        t_out = t_raw.view(torch.bfloat16) if torch_dtype == torch.bfloat16 else t_raw
        return t_out, arr

    obs0_pin, obs0_np = _pin_np((N_v5, V5_OBS_DIM), torch.bfloat16, np.uint16)
    tm0_pin, tm0_np = _pin_np((N_v5, V5_NUM_TYPES), torch.bool)
    pm0_pin, pm0_np = _pin_np((N_v5, V5_NUM_PTR_TYPES), torch.int32, np.uint32)
    if place_mode == "oracle_ptr":
        pb0_pin, cand0_np = _pin_np((N_v5, 3, 2), torch.int64, np.uint64)
        cb0_np = None
    else:
        pb0_pin, cb0_np = _pin_np((N_v5, 3, SPATIAL_WORDS), torch.int64, np.uint64)
        cand0_np = None
    rew_pin, rew_np = _pin_np((N_v5,), torch.float32)
    done_pin, done_np = _pin_np((N_v5,), torch.float32)
    rnd_np = np.ones((N_v5,), dtype=np.int32)
    win_np = np.empty((N_v5,), dtype=np.int32)
    aw0_pin, aw0_np = _pin_np((N_v5,), torch.uint8)
    aw0_np.fill(1)
    dt0_pin, dt0_np = _pin_np((N_v5,), torch.uint8)
    dt0_np.fill(1)
    mids_pin, mids_np = _pin_np((N_v5,), torch.int64)
    is_forked_np = np.zeros((N_v5,), dtype=np.uint8)

    if use_v4_sparring:
        obs0_v4_pin, obs0_v4_np = _pin_np((N_v4, V5_OBS_DIM), torch.bfloat16, np.uint16)
        tm0_v4_pin, tm0_v4_np = _pin_np((N_v4, V5_NUM_TYPES), torch.bool)
        pm0_v4_pin, pm0_v4_np = _pin_np((N_v4, V5_NUM_PTR_TYPES), torch.int32, np.uint32)
        obs1_v4_pin, obs1_v4_np = _pin_np((N_v4, V5_OBS_DIM), torch.bfloat16, np.uint16)
        tm1_v4_np = np.empty((N_v4, V5_NUM_TYPES), dtype=np.bool_)
        pm1_v4_np = np.empty((N_v4, V5_NUM_PTR_TYPES), dtype=np.uint32)
        v4_tm1_pin, v4_tm1_np = _pin_np((N_v4, v4_spatial_num_types), torch.bool)
        if place_mode == "oracle_ptr":
            pb0_v4_pin, cand0_v4_np = _pin_np((N_v4, 3, 2), torch.int64, np.uint64)
            cand1_v4_np = np.empty((N_v4, 3, 2), dtype=np.uint64)
            cb0_v4_np = cb1_v4_np = None
        else:
            pb0_v4_pin, cb0_v4_np = _pin_np((N_v4, 3, SPATIAL_WORDS), torch.int64, np.uint64)
            cb1_v4_np = np.empty((N_v4, 3, SPATIAL_WORDS), dtype=np.uint64)
            cand0_v4_np = cand1_v4_np = None
        rew_v4_pin, rew_v4_np = _pin_np((N_v4,), torch.float32)
        done_v4_pin, done_v4_np = _pin_np((N_v4,), torch.float32)
        rnd_v4_np = np.ones((N_v4,), dtype=np.int32)
        win_v4_np = np.empty((N_v4,), dtype=np.int32)
        aw0_v4_pin, aw0_v4_np = _pin_np((N_v4,), torch.uint8)
        aw0_v4_np.fill(1)
        aw1_v4_np = np.ones((N_v4,), dtype=np.uint8)
        mids_v4_pin, mids_v4_np = _pin_np((N_v4,), torch.int64)
        is_forked_v4_np = np.zeros((N_v4,), dtype=np.uint8)
        v4_c_bits_scratch = np.empty((N_v4, SPATIAL_WORDS), dtype=np.int64)
        v4_f_bits_scratch = np.empty((N_v4,), dtype=np.int64)
    else:
        obs0_v4_pin = obs0_v4_np = tm0_v4_pin = tm0_v4_np = pm0_v4_pin = pm0_v4_np = None
        obs1_v4_pin = obs1_v4_np = tm1_v4_np = pm1_v4_np = v4_tm1_pin = v4_tm1_np = None
        pb0_v4_pin = cand0_v4_np = cand1_v4_np = cb0_v4_np = cb1_v4_np = None
        rew_v4_pin = rew_v4_np = done_v4_pin = done_v4_np = rnd_v4_np = win_v4_np = None
        aw0_v4_pin = aw0_v4_np = aw1_v4_np = mids_v4_pin = mids_v4_np = is_forked_v4_np = None
        v4_c_bits_scratch = v4_f_bits_scratch = None

    if n_ext > 0:
        # Compact 38-dim P1 H2D (27x smaller DMA than 1030-dim; reconstructed bit-exact on GPU!)
        obs1_pin, obs1_np = _pin_np((n_ext, V5_P1_COMPACT_DIM), torch.bfloat16, np.uint16)
        tm1_pin, tm1_np = _pin_np((n_ext, V5_NUM_TYPES), torch.bool)
        pm1_pin, pm1_np = _pin_np((n_ext, V5_NUM_PTR_TYPES), torch.int32, np.uint32)
        if place_mode == "oracle_ptr":
            pb1_pin, cand1_np = _pin_np((n_ext, 3, 2), torch.int64, np.uint64)
            cb1_np = None
        else:
            pb1_pin, cb1_np = _pin_np((n_ext, 3, SPATIAL_WORDS), torch.int64, np.uint64)
            cand1_np = None
        aw1_pin, aw1_np = _pin_np((n_ext,), torch.uint8)
        aw1_np.fill(1)
        dt1_pin, dt1_np = _pin_np((n_ext,), torch.uint8)
        dt1_np.fill(1)
        rew1_pin, rew1_np = _pin_np((n_ext,), torch.float32)
        rew1_np.fill(0.0)
    else:
        obs1_pin = tm1_pin = pm1_pin = pb1_pin = aw1_pin = dt1_pin = rew1_pin = None
        obs1_np = tm1_np = pm1_np = cand1_np = cb1_np = aw1_np = dt1_np = rew1_np = None

    # Reset env (and optional V4 sparring env)
    env.reset_v5_into_bf16(
        obs0_np, tm0_np, pm0_np,
        place_mode=place_mode,
        cand_bits_p0=cand0_np,
        coarse_bits_p0=cb0_np,
        obs_p1=obs1_np,
        type_mask_p1=tm1_np,
        ptr_mask_p1=pm1_np,
        cand_bits_p1=cand1_np,
        coarse_bits_p1=cb1_np,
        map_ids=mids_np,
    )
    env_v5_ep_map_id = mids_np.copy()
    if fork_enabled:
        r0_init = np.rint(((obs0_np[:, 0].astype(np.uint32) << 16).view(np.float32)) * 40.0).astype(np.int32)
        env_v5_ep_is_forked[:] = (r0_init > 1)
    else:
        env_v5_ep_is_forked[:] = False
    if use_v4_sparring:
        assert env_v4 is not None
        env_v4.reset_v5_into_bf16(
            obs0_v4_np, tm0_v4_np, pm0_v4_np,
            place_mode=place_mode,
            cand_bits_p0=cand0_v4_np,
            coarse_bits_p0=cb0_v4_np,
            obs_p1=obs1_v4_np,
            type_mask_p1=tm1_v4_np,
            ptr_mask_p1=pm1_v4_np,
            cand_bits_p1=cand1_v4_np,
            coarse_bits_p1=cb1_v4_np,
            map_ids=mids_v4_np,
        )

    # Instantiate optional Priority #4 RandLockController & sync Rust scripted-bot filter
    def _decode_v5_bf16_round(obs_u16: np.ndarray) -> np.ndarray:
        r_f32 = (obs_u16[:, 0].astype(np.uint32) << 16).view(np.float32)
        return np.rint(r_f32 * 40.0).astype(np.int32)

    rand_lock_v5 = None
    rand_lock_v4 = None
    v4_rlock_act_idx = np.empty((0,), dtype=np.int64)
    if use_rand_lock:
        from rl.rand_lock import (
            MIN_FINAL_UNLOCKED_UPDATES,
            RandLockController,
            resolve_rand_lock_action_indices,
        )

        rl_total_cfg = int(getattr(args, "rand_lock_total_updates", 0))
        eff_rl_total = rl_total_cfg if rl_total_cfg > 0 else int(start_upd + int(args.updates))
        rl_start = int(getattr(args, "rand_lock_anneal_start", 0))
        rl_min_tail = int(getattr(args, "rand_lock_min_unlocked_tail", MIN_FINAL_UNLOCKED_UPDATES))
        rl_end_cfg = int(getattr(args, "rand_lock_anneal_end", -1))
        eff_rl_end = rl_end_cfg if rl_end_cfg >= 0 else max(0, eff_rl_total - rl_min_tail)
        rl_min_r = int(getattr(args, "rand_lock_min_round", 14))
        rl_max_r = int(getattr(args, "rand_lock_max_round", 26))
        rl_sched = str(getattr(args, "rand_lock_schedule", "cosine"))

        rand_lock_v5 = RandLockController(
            num_envs=N_v5,
            arch="v5",
            total_updates=eff_rl_total,
            anneal_start=rl_start,
            anneal_end=eff_rl_end,
            min_round=rl_min_r,
            max_round=rl_max_r,
            schedule=rl_sched,
            min_final_unlocked_updates=rl_min_tail,
            data_dir=args.data_dir,
            seed=int(args.seed) + 777,
        )
        rand_lock_v5.reset_episodes(env_indices=None, upd=start_upd)
        if hasattr(env, "set_rush_lock_per_env"):
            env.set_rush_lock_filter(
                rl_max_r,
                locked_send_indices=list(rand_lock_v5.send_indices),
                ep_locked=rand_lock_v5.ep_locked,
                unlock_rounds=rand_lock_v5.unlock_round.astype(np.uint32),
            )
        else:
            env.set_rush_lock_filter(
                rl_max_r,
                locked_send_indices=list(rand_lock_v5.send_indices),
                ep_locked=rand_lock_v5.ep_locked,
            )
        if use_v4_sparring:
            rand_lock_v4 = RandLockController(
                num_envs=N_v4,
                arch="v5",
                total_updates=eff_rl_total,
                anneal_start=rl_start,
                anneal_end=eff_rl_end,
                min_round=rl_min_r,
                max_round=rl_max_r,
                schedule=rl_sched,
                min_final_unlocked_updates=rl_min_tail,
                data_dir=args.data_dir,
                seed=int(args.seed) + 1777,
            )
            rand_lock_v4.reset_episodes(env_indices=None, upd=start_upd)
            v4_rlock_act_idx, _, _ = resolve_rand_lock_action_indices("v4", data_dir=args.data_dir)
        print(
            f"[V5-RANDLOCK] enabled U[{rl_min_r}..{rl_max_r}] sched={rl_sched} "
            f"anneal=[{rl_start}..{eff_rl_end}]/{eff_rl_total} (unlocked_tail={eff_rl_total - eff_rl_end}, min_tail={rl_min_tail}) "
            f"obs_dim={model_obs_dim} (ep_locked_feature={'ON' if use_rand_lock_obs_flag else 'OFF'}) "
            f"sends={','.join(nm for nm, _, _ in rand_lock_v5.resolved_sends)}",
            flush=True,
        )

    h_p0 = pol_inf.init_hidden(N, device, dtype=amp_dtype)
    hc_p0 = pol_inf.init_critic_hidden(N, device, dtype=amp_dtype)
    h_p1 = pol_inf.init_hidden(n_ext, device, dtype=amp_dtype) if n_ext > 0 else None
    hc_p1_sp = pol_inf.init_critic_hidden(n_sp, device, dtype=amp_dtype) if (dual_sp and n_sp > 0) else None
    h_anchor_eager = anchor_model.init_hidden(L, device, dtype=amp_dtype) if anchor_model is not None else None

    # Strategy latent conditioning `z` per learner slot (L = N_v5 + N_v4 + n_sp_dual)
    strat_z_mode = str(args.strategy_z)
    forbid_farm = bool(args.forbid_farm)
    if model.z_dim > 0:
        if strat_z_mode == "mix":
            z_learner = sample_strategy_z_mix(L, model.z_dim, device, dtype=amp_dtype)
        else:
            z_learner = make_strategy_z_tensor(strat_z_mode, L, model.z_dim, device, dtype=amp_dtype)
    else:
        z_learner = None

    # Per-learner GRU burn-in counter for forked mid-game episodes
    burnin_rem = np.zeros((L,), dtype=np.int32)

    # Optional periodic Gumbel Counterfactual Search state (stratified full-window SP + PFSP harvesting)
    search_every = int(args.search_every)
    search_enabled = (search_every > 0) and (place_mode == "oracle_ptr")
    search_sp_target = max(0, int(args.search_roots))
    search_pfsp_target = (
        max(0, int(getattr(args, "search_pfsp_roots", 0)))
        if (n_pfsp > 0 and len(league_sds) > 0)
        else 0
    )
    search_max_per_map = max(1, int(getattr(args, "search_max_per_map", 2)))
    search_c_scale = float(getattr(args, "search_c_scale", 0.1))
    search_ptr_c_scale = float(getattr(args, "search_ptr_c_scale", -1.0))
    search_ptr_kl_weight = float(getattr(args, "search_ptr_kl_weight", 1.0))
    search_probe_ptr = bool(getattr(args, "search_probe_ptr", False))
    search_distill_actor_lr = float(getattr(args, "search_distill_actor_lr", -1.0))
    search_distill_critic_lr = float(getattr(args, "search_distill_critic_lr", -1.0))
    search_trigger = None
    search_pfsp_trigger = None
    search_sp_mask = np.zeros((N_v5,), dtype=np.bool_)
    if n_sp > 0:
        search_sp_mask[ext_p1_idx[:n_sp]] = True
    search_pfsp_mask = np.zeros((N_v5,), dtype=np.bool_)
    if n_pfsp > 0:
        search_pfsp_mask[ext_p1_idx[n_sp : n_sp + n_pfsp]] = True
    search_pfsp_off_mask = np.zeros((N_v5,), dtype=np.bool_)
    search_pfsp_l4_mask = np.zeros((N_v5,), dtype=np.bool_)
    search_pfsp_mm_mask = np.zeros((N_v5,), dtype=np.bool_)
    if n_pfsp > 0:
        for s_i, (lo_s, hi_s) in enumerate(pfsp_slot_slices):
            e_slice = ext_p1_idx[n_sp + lo_s : n_sp + hi_s]
            if pfsp_offside_slots > 0 and s_i < pfsp_offside_slots:
                search_pfsp_off_mask[e_slice] = True
            elif pfsp_long4_slots > 0 and s_i < pfsp_offside_slots + pfsp_long4_slots:
                search_pfsp_l4_mask[e_slice] = True
            else:
                search_pfsp_mm_mask[e_slice] = True
    search_pfsp_off_q = (
        min(max(0, int(getattr(args, "search_pfsp_offside_roots", 0))), search_pfsp_target)
        if pfsp_offside_slots > 0
        else 0
    )
    search_pfsp_l4_q = (
        min(
            max(0, int(getattr(args, "search_pfsp_long4_roots", 0))),
            max(0, search_pfsp_target - search_pfsp_off_q),
        )
        if pfsp_long4_slots > 0
        else 0
    )
    search_pfsp_other_q = max(0, search_pfsp_target - search_pfsp_off_q - search_pfsp_l4_q)
    search_pfsp_use_regime_quotas = (search_pfsp_off_q > 0) or (search_pfsp_l4_q > 0)
    search_distill_opt = None
    search_sp_buf: List[Any] = []
    search_pfsp_buf: List[Any] = []
    search_sp_map_counts: Dict[int, int] = {}
    search_pfsp_map_counts: Dict[int, int] = {}
    pfsp_off_cnt = 0
    pfsp_l4_cnt = 0
    pfsp_other_cnt = 0
    search_sp_last_step = -999999
    search_pfsp_last_step = -999999
    search_global_step = 0
    env_ticks_v5 = np.zeros((N_v5,), dtype=np.int64)
    search_env = None
    search_pfsp_envs_by_size: Dict[int, Any] = {}
    search_pfsp_scratch_opp: Dict[str, V5DFAGruPolicy] = {}
    if search_enabled:
        from rl.counterfactual_search import ConsequentialTrigger, build_distill_optimizer

        search_trigger = ConsequentialTrigger(
            N_v5,
            entropy_thresh=0.30,
            cooldown_steps=15,
            default_selfplay_mask=search_sp_mask,
        )
        if search_pfsp_target > 0:
            search_pfsp_trigger = ConsequentialTrigger(
                N_v5,
                entropy_thresh=0.30,
                cooldown_steps=15,
                default_selfplay_mask=search_pfsp_mask,
            )
        search_distill_opt = build_distill_optimizer(
            model,
            actor_lr=(search_distill_actor_lr if search_distill_actor_lr > 0.0 else float(args.lr) * 0.5),
            critic_lr=(search_distill_critic_lr if search_distill_critic_lr > 0.0 else float(critic_lr_init) * 0.5),
            eps=1e-5,
            actor_eps=(5e-3 if search_distill_actor_lr > 0.0 else 1e-5),
        )
        if args.resume and init_ckpt_dict is not None:
            if restore_search_distill_opt_from_ckpt(
                search_distill_opt, init_ckpt_dict, dims_matched=resume_dims_matched
            ):
                print("[V5-SEARCH] Restored search_distill_opt state from resume checkpoint.", flush=True)

    # Rollout storage on GPU (shape (T_cap, L, ...))
    # Under --enable-multi-wait, sleeping frames do NOT cut off the rollout at T*0.30s:
    # we collect steps up to T_cap until learners accumulate ~T awake decisions each!
    rollout_cap_mult = max(1.0, float(getattr(args, "rollout_cap_mult", 4.0)))
    T_cap = T if wait1_only else max(T, int(math.ceil(T * rollout_cap_mult)))
    place_bits_w = 2 if place_mode == "oracle_ptr" else SPATIAL_WORDS
    buf_obs = torch.empty((T_cap, L, model_obs_dim), dtype=amp_dtype, device=device)
    buf_z = torch.zeros((T_cap, L, model.z_dim), dtype=amp_dtype, device=device) if model.z_dim > 0 else None
    if buf_z is not None and z_learner is not None and strat_z_mode != "mix":
        buf_z.copy_(z_learner.unsqueeze(0))
    buf_tmask = torch.empty((T_cap, L, V5_NUM_TYPES), dtype=torch.bool, device=device)
    buf_ptr_bits = torch.zeros((T_cap, L), dtype=torch.int32, device=device)
    buf_p12_ptr_bits = (
        torch.zeros((T_cap, L, 2), dtype=torch.int32, device=device)
        if bool(model.legal_target_cond)
        else None
    )
    buf_p2_ptr_bits = (
        torch.zeros((T_cap, L), dtype=torch.int32, device=device)
        if (kl_anchor_subbrf_p2_beta > 0.0 or (kl_anchor_enabled and kl_anchor_mask_subbrf_farm_p2))
        else None
    )
    buf_place_bits = torch.zeros((T_cap, L, place_bits_w), dtype=torch.int64, device=device)
    buf_micro_bits = torch.zeros((T_cap, L), dtype=torch.int32, device=device) if place_mode == "resunet_micro" else None
    buf_mids = torch.empty((T_cap, L), dtype=torch.int64, device=device)
    buf_at = torch.empty((T_cap, L), dtype=torch.int64, device=device)
    buf_arg1 = torch.zeros((T_cap, L), dtype=torch.int64, device=device)
    buf_arg2 = torch.zeros((T_cap, L), dtype=torch.int64, device=device)
    buf_lp_t = torch.empty((T_cap, L), dtype=torch.float32, device=device)
    buf_lp_ptr = torch.zeros((T_cap, L), dtype=torch.float32, device=device)
    buf_lp_p1 = torch.zeros((T_cap, L), dtype=torch.float32, device=device)
    buf_lp_p2 = torch.zeros((T_cap, L), dtype=torch.float32, device=device)
    buf_val = torch.empty((T_cap, L), dtype=torch.float32, device=device)
    buf_valid_grad = torch.ones((T_cap, L), dtype=torch.float32, device=device)
    buf_anchor_tlogits = (
        torch.empty((T_cap, L, V5_NUM_TYPES), dtype=amp_dtype, device=device)
        if kl_anchor_enabled
        else None
    )
    buf_anchor_raw_w1 = (
        torch.empty((T_cap, L), dtype=amp_dtype, device=device)
        if (kl_anchor_enabled and kl_anchor_mask_subbrf_farm_p2)
        else None
    )
    buf_anchor_plogits = (
        torch.empty((T_cap, L, NUM_TOWER_SLOTS), dtype=amp_dtype, device=device)
        if kl_anchor_ptr_enabled
        else None
    )

    # Scalar rollout trajectories stay on CPU (used strictly by fast NumPy GAE & Rust GRU planner!)
    buf_rew_cpu = np.zeros((T_cap, L), dtype=np.float32)
    buf_done_f32_cpu = np.zeros((T_cap, L), dtype=np.float32)
    buf_dt_cpu = np.ones((T_cap, L), dtype=np.float32)
    buf_done_cpu = np.zeros((T_cap, L), dtype=np.bool_)
    buf_prev_done_cpu = np.zeros((T_cap, L), dtype=np.bool_)
    buf_awake_in_cpu = np.ones((T_cap, L), dtype=np.bool_)
    buf_at_cpu = np.zeros((T_cap, L), dtype=np.int64)
    buf_vg_cpu = np.ones((T_cap, L), dtype=np.bool_)

    # Pinned transfer buffers for fast CPU NumPy GAE <-> GPU PPO
    val_d2h_pin, val_d2h_np = _pin_np((T_cap, L), torch.float32)
    nv_d2h_pin, nv_d2h_np = _pin_np((L,), torch.float32)
    ret_h2d_pin, ret_h2d_np = _pin_np((T_cap, L), torch.float32)
    adv_h2d_pin, adv_h2d_np = _pin_np((T_cap, L), torch.float32)
    vg_h2d_pin, vg_h2d_np = _pin_np((T_cap, L), torch.float32)
    ret_gpu_buf = torch.empty((T_cap, L), dtype=torch.float32, device=device)
    adv_gpu_buf = torch.empty((T_cap, L), dtype=torch.float32, device=device)

    # Minibatch geometry + preallocated pinned CPU buffers for Rust packed GRU planner & PPO sub-heads
    n_mbs = max(1, min(int(args.minibatches), L))
    while n_mbs > 1 and (L % n_mbs) != 0:
        n_mbs -= 1
    mb_envs = L // n_mbs
    plan_flat_pin, plan_flat_np = _pin_np((T_cap * mb_envs,), torch.int64)
    plan_bs_np = np.empty((T_cap,), dtype=np.int64)
    plan_isrc_pin, plan_isrc_np = _pin_np((mb_envs,), torch.int64)
    plan_idst_pin, plan_idst_np = _pin_np((mb_envs,), torch.int64)
    ppo_ptr_loc_pin, ppo_ptr_loc_np = _pin_np((T_cap * mb_envs,), torch.int64)
    ppo_pl_loc_pin, ppo_pl_loc_np = _pin_np((T_cap * mb_envs,), torch.int64)

    # ---- Pre-allocate pol_oracle_keys in-place & Optional CUDA-Graph Rollout Engine (`oracle_ptr`) ----
    pol_oracle_keys = (
        pol_inf.encode_oracle_static_keys(cand_feats_gpu).detach()
        if place_mode == "oracle_ptr"
        else None
    )

    # Pure-RL action-type epsilon-uniform exploration (static 0-D GPU tensor for zero-recapture CUDA Graphs)
    type_explore_eps_start = max(0.0, min(1.0, float(getattr(args, "type_explore_eps", 0.0))))
    type_explore_eps_end = float(getattr(args, "type_explore_eps_end", -1.0))
    type_explore_eps_anneal_start = int(getattr(args, "type_explore_eps_anneal_start", 0))
    type_explore_eps_anneal_end = int(getattr(args, "type_explore_eps_anneal_end", 0))
    type_explore_eps_enabled = (
        (type_explore_eps_start > 0.0)
        or (type_explore_eps_end > 0.0)
        or (fork_stages_sched is not None and fork_stages_sched.any_type_explore_eps())
    )
    cur_type_explore_eps_t = torch.zeros((), dtype=torch.float32, device=device)

    use_cuda_graphs = use_cuda and (place_mode == "oracle_ptr")
    cg_state: Optional[dict] = None
    if use_cuda_graphs:
        assert pol_oracle_keys is not None
        B_learn = L if dual_sp else N
        has_sp_only = (n_sp > 0) and (not dual_sp)
        h_learn = torch.zeros((1, B_learn, model.gru_dim), dtype=amp_dtype, device=device)
        hc_learn = torch.zeros((1, B_learn, model.gru_dim), dtype=amp_dtype, device=device)
        h_sp_only = torch.zeros((1, n_sp, model.gru_dim), dtype=amp_dtype, device=device) if has_sp_only else None
        h_pfsp = torch.zeros((1, n_pfsp, model.gru_dim), dtype=amp_dtype, device=device) if n_pfsp > 0 else None

        # Static GPU input buffers (copied async from pinned Rust outputs every step)
        g_obs0_raw = torch.zeros((N_v5, V5_OBS_DIM), dtype=amp_dtype, device=device)
        g_tm0 = torch.ones((N_v5, V5_NUM_TYPES), dtype=torch.bool, device=device)
        g_pm0 = torch.zeros((N_v5, V5_NUM_PTR_TYPES), dtype=torch.int32, device=device)
        g_pb0 = torch.zeros((N_v5, 3, 2), dtype=torch.int64, device=device)
        g_mi0 = torch.zeros((N_v5,), dtype=torch.int64, device=device)
        g_aw0_u8 = torch.ones((N_v5,), dtype=torch.uint8, device=device)
        g_eplk_v5 = torch.zeros((N_v5, 1), dtype=amp_dtype, device=device) if use_rand_lock_obs_flag else None
        eplk_v5_pin, eplk_v5_np = _pin_np((N_v5, 1), torch.float32) if use_rand_lock_obs_flag else (None, None)

        if use_v4_sparring:
            g_obs0_v4_raw = torch.zeros((N_v4, V5_OBS_DIM), dtype=amp_dtype, device=device)
            g_tm0_v4 = torch.ones((N_v4, V5_NUM_TYPES), dtype=torch.bool, device=device)
            g_pm0_v4 = torch.zeros((N_v4, V5_NUM_PTR_TYPES), dtype=torch.int32, device=device)
            g_pb0_v4 = torch.zeros((N_v4, 3, 2), dtype=torch.int64, device=device)
            g_mi0_v4 = torch.zeros((N_v4,), dtype=torch.int64, device=device)
            g_aw0_v4_u8 = torch.ones((N_v4,), dtype=torch.uint8, device=device)
            g_obs1_v4_raw = torch.zeros((N_v4, V5_OBS_DIM), dtype=amp_dtype, device=device)
            g_v4_tm1 = torch.ones((N_v4, v4_spatial_num_types), dtype=torch.bool, device=device)
            v4_opp_pin, v4_opp_pin_np = _pin_np((N_v4,), torch.int64)
            v4_opp_pin_np[:] = v4_env_opp
            g_v4_opp = v4_opp_pin.to(device)
            g_eplk_v4 = torch.zeros((N_v4, 1), dtype=amp_dtype, device=device) if use_rand_lock_obs_flag else None
            eplk_v4_pin, eplk_v4_np = _pin_np((N_v4, 1), torch.float32) if use_rand_lock_obs_flag else (None, None)
            v4_fine_batcher = _V4FineHeadBatcher(v4_models, v4_k_tables, amp_dtype)
            v4_pl_loc_pin, v4_pl_loc_np = _pin_np((N_v4,), torch.int64)
            v4_slots_pin, v4_slots_np = _pin_np((N_v4,), torch.int64)
            v4_cb_pin, v4_cb_pin_np = _pin_np((N_v4, SPATIAL_WORDS), torch.int64)
            v4_cact_pin, v4_cact_pin_np = _pin_np((N_v4,), torch.int64)
            v4_fb_pin, v4_fb_pin_np = _pin_np((N_v4,), torch.int64)
            v4_fact_pin, v4_fact_pin_np = _pin_np((N_v4,), torch.int64)
        else:
            g_obs0_v4_raw = g_tm0_v4 = g_pm0_v4 = g_pb0_v4 = g_mi0_v4 = g_aw0_v4_u8 = None
            g_obs1_v4_raw = g_v4_tm1 = g_v4_opp = v4_opp_pin = v4_opp_pin_np = None
            g_eplk_v4 = eplk_v4_pin = eplk_v4_np = v4_fine_batcher = None
            v4_pl_loc_pin = v4_pl_loc_np = v4_slots_pin = v4_slots_np = None
            v4_cb_pin = v4_cb_pin_np = v4_cact_pin = v4_cact_pin_np = None
            v4_fb_pin = v4_fb_pin_np = v4_fact_pin = v4_fact_pin_np = None

        if n_ext > 0:
            g_obs1_comp = torch.zeros((n_ext, V5_P1_COMPACT_DIM), dtype=amp_dtype, device=device)
            g_tm1 = torch.ones((n_ext, V5_NUM_TYPES), dtype=torch.bool, device=device)
            g_pm1 = torch.zeros((n_ext, V5_NUM_PTR_TYPES), dtype=torch.int32, device=device)
            g_pb1 = torch.zeros((n_ext, 3, 2), dtype=torch.int64, device=device)
            g_aw1_u8 = torch.ones((n_ext,), dtype=torch.uint8, device=device)
        else:
            g_obs1_comp = g_tm1 = g_pm1 = g_pb1 = g_aw1_u8 = None

        # Packed action output buffer: [at_learn, a1_learn, (at_sp, a1_sp), (at_pfsp, a1_pfsp), (at_v4)]
        off_a1_learn = B_learn
        off_at_sp_only = 2 * B_learn
        off_a1_sp_only = off_at_sp_only + (n_sp if has_sp_only else 0)
        off_at_pfsp = off_a1_sp_only + (n_sp if has_sp_only else 0)
        off_a1_pfsp = off_at_pfsp + n_pfsp
        off_at_v4 = off_a1_pfsp + n_pfsp
        pack_len = off_at_v4 + N_v4
        g_act_pack = torch.zeros((pack_len,), dtype=torch.int64, device=device)
        act_d2h_pin, act_d2h_np = _pin_np((pack_len,), torch.int64)
        d2h_event = torch.cuda.Event()

        # Pinned done-reset masks (zero torch.nonzero syncs on episode done!)
        rst_learn_pin, rst_learn_np = _pin_np((B_learn,), torch.bool)
        g_rst_learn = torch.zeros((B_learn,), dtype=torch.bool, device=device)
        rst_sp_pin, rst_sp_np = _pin_np((n_sp,), torch.bool) if has_sp_only else (None, None)
        g_rst_sp = torch.zeros((n_sp,), dtype=torch.bool, device=device) if has_sp_only else None
        rst_pfsp_pin, rst_pfsp_np = _pin_np((n_pfsp,), torch.bool) if n_pfsp > 0 else (None, None)
        g_rst_pfsp = torch.zeros((n_pfsp,), dtype=torch.bool, device=device) if n_pfsp > 0 else None
        rst_v4_pin, rst_v4_np = _pin_np((N_v4,), torch.bool) if use_v4_sparring else (None, None)
        g_rst_v4 = torch.zeros((N_v4,), dtype=torch.bool, device=device) if use_v4_sparring else None

        # Pre-allocated static outputs shared between main graph and PFSP graphs
        g_obs1_priv_all = torch.zeros((n_ext, model_obs_dim), dtype=amp_dtype, device=device) if n_ext > 0 else None
        g_obs1_act_all = torch.zeros((n_ext, model_obs_dim), dtype=amp_dtype, device=device) if n_ext > 0 else None
        g_mi1_all = torch.zeros((n_ext,), dtype=torch.int64, device=device) if n_ext > 0 else None
        g_aw1_all = torch.ones((n_ext,), dtype=torch.bool, device=device) if n_ext > 0 else None
        g_learn_obs_priv = torch.zeros((B_learn, model_obs_dim), dtype=amp_dtype, device=device)
        g_learn_obs_act = torch.zeros((B_learn, model_obs_dim), dtype=amp_dtype, device=device)
        g_learn_tm = torch.ones((B_learn, V5_NUM_TYPES), dtype=torch.bool, device=device)
        g_learn_mi = torch.zeros((B_learn,), dtype=torch.int64, device=device)
        g_learn_aw = torch.ones((B_learn,), dtype=torch.bool, device=device)
        g_learn_t_logits = torch.zeros((B_learn, V5_NUM_TYPES), dtype=amp_dtype, device=device)
        h_anchor_cg = (
            anchor_model.init_hidden(B_learn, device, dtype=amp_dtype)
            if anchor_model is not None
            else None
        )
        g_anchor_t_logits = (
            torch.zeros((B_learn, V5_NUM_TYPES), dtype=amp_dtype, device=device)
            if anchor_model is not None
            else None
        )
        g_anchor_raw_w1 = (
            torch.zeros((B_learn,), dtype=amp_dtype, device=device)
            if (anchor_model is not None and kl_anchor_mask_subbrf_farm_p2)
            else None
        )
        g_anchor_p_logits = (
            torch.zeros((B_learn, NUM_TOWER_SLOTS), dtype=amp_dtype, device=device)
            if (anchor_model is not None and kl_anchor_ptr_enabled)
            else None
        )
        g_learn_lp_t = torch.zeros((B_learn,), dtype=torch.float32, device=device)
        g_learn_lp_ptr = torch.zeros((B_learn,), dtype=torch.float32, device=device)
        g_learn_lp_p1 = torch.zeros((B_learn,), dtype=torch.float32, device=device)
        g_learn_val = torch.zeros((B_learn,), dtype=torch.float32, device=device)
        g_learn_ptr_bits = torch.zeros((B_learn,), dtype=torch.int32, device=device)
        g_learn_p12_bits = torch.zeros((B_learn, 2), dtype=torch.int32, device=device)
        g_learn_p2_bits = torch.zeros((B_learn,), dtype=torch.int32, device=device)
        g_learn_place_bits = torch.zeros((B_learn, 2), dtype=torch.int64, device=device)
        g_v4_h_out = torch.zeros((N_v4, h_v4_p1.shape[2]), dtype=amp_dtype, device=device) if (use_v4_sparring and h_v4_p1 is not None) else None
        g_v4_c_logits = torch.zeros((N_v4, SPATIAL_CELLS), dtype=amp_dtype, device=device) if use_v4_sparring else None

        z_pfsp_fb = (
            make_strategy_z_tensor(strat_z_mode, n_pfsp, pol_inf.z_dim, device, amp_dtype)
            if (n_pfsp > 0 and strat_z_mode and strat_z_mode != "mix" and pol_inf.z_dim > 0)
            else None
        )
        z_sp_only = (
            z_learner.index_select(0, sp_env_t)
            if (has_sp_only and z_learner is not None and sp_env_t is not None)
            else None
        )
        z_learn_in = z_learner[:B_learn] if z_learner is not None else None
        v4_any_s2r = any(v4_sim2real_flags) if use_v4_sparring else False
        v4_orig_nt_masks = [
            int(getattr(m_v4, "orig_num_types", m_v4.num_types)) < int(m_v4.num_types)
            for m_v4 in v4_models
        ]
        v4_orig_nt_vals = [int(getattr(m_v4, "orig_num_types", m_v4.num_types)) for m_v4 in v4_models]

        graph_pool = torch.cuda.graph_pool_handle()

        @torch.no_grad()
        def _cg_run_main() -> None:
            # 1. Reconstruct P1 compact obs on GPU if n_ext > 0
            obs0_p = torch.cat((g_obs0_raw, g_eplk_v5), dim=1) if g_eplk_v5 is not None else g_obs0_raw
            if n_ext > 0:
                assert g_obs1_comp is not None and ext_p1_idx_gpu is not None
                obs1_base = reconstruct_v5_p1_from_compact(
                    g_obs0_raw.index_select(0, ext_p1_idx_gpu),
                    g_obs1_comp,
                    v4_swap_cols,
                    tail_swap_cols,
                )
                obs1_priv = (
                    torch.cat((obs1_base, g_eplk_v5.index_select(0, ext_p1_idx_gpu)), dim=1)
                    if g_eplk_v5 is not None
                    else obs1_base
                )
                g_obs1_priv_all.copy_(obs1_priv)
                g_obs1_act_all.copy_(apply_sim2real_obs_mask(obs1_priv, sim2real_mask))
                g_mi1_all.copy_(g_mi0.index_select(0, ext_p1_idx_gpu))
                if not wait1_only_p1:
                    g_aw1_all.copy_(g_aw1_u8 > 0)
            else:
                obs1_priv = None

            # 2. Assemble unified learner batch (B_learn = N_v5 [+ N_v4] [+ n_sp if dual_sp])
            g_learn_obs_priv[:N_v5].copy_(obs0_p)
            g_learn_tm[:N_v5].copy_(g_tm0)
            g_learn_mi[:N_v5].copy_(g_mi0)
            pm_parts = [g_pm0]
            pb_parts = [g_pb0]
            aw_parts = [g_aw0_u8 > 0]
            if use_v4_sparring:
                obs0_v4_p = torch.cat((g_obs0_v4_raw, g_eplk_v4), dim=1) if g_eplk_v4 is not None else g_obs0_v4_raw
                g_learn_obs_priv[N_v5:N].copy_(obs0_v4_p)
                g_learn_tm[N_v5:N].copy_(g_tm0_v4)
                g_learn_mi[N_v5:N].copy_(g_mi0_v4)
                pm_parts.append(g_pm0_v4)
                pb_parts.append(g_pb0_v4)
                aw_parts.append(g_aw0_v4_u8 > 0)
            if dual_sp and n_sp > 0:
                assert obs1_priv is not None
                g_learn_obs_priv[N:L].copy_(obs1_priv[:n_sp])
                g_learn_tm[N:L].copy_(g_tm1[:n_sp])
                if wait1_only:
                    g_learn_tm[N:L, 1:3] = False
                g_learn_mi[N:L].copy_(g_mi1_all[:n_sp])
                pm1_sp = g_pm1[:n_sp]
                if forbid_subbrf_farm_p2 and (not forbid_subbrf_p1_rust):
                    tm_sp_m, p2_sp_m, rp2_sp_m = apply_subbrf_farm_p2_mask_gpu(
                        g_learn_tm[N:L],
                        pm1_sp[:, 1],
                        pm1_sp[:, 13],
                        obs1_priv[:n_sp],
                        bit_masks_24=bit_masks_24,
                    )
                    g_learn_tm[N:L].copy_(tm_sp_m)
                    pm1_sp = _replace_pm_p2_cols(pm1_sp, p2_sp_m, rp2_sp_m)
                pm_parts.append(pm1_sp)
                pb_parts.append(g_pb1[:n_sp])
                aw_parts.append(g_aw1_all[:n_sp])
            if forbid_farm:
                g_learn_tm[:, 4] = False
                g_learn_tm[:, 21] = False
            pm_all_l = pm_parts[0] if len(pm_parts) == 1 else torch.cat(pm_parts, dim=0)
            pb_all_l = pb_parts[0] if len(pb_parts) == 1 else torch.cat(pb_parts, dim=0)
            aw_all_l = aw_parts[0] if len(aw_parts) == 1 else torch.cat(aw_parts, dim=0)
            g_learn_aw.copy_(aw_all_l)
            g_learn_obs_act.copy_(apply_sim2real_obs_mask(g_learn_obs_priv, sim2real_mask))

            # 3. Single batched Learner pol_inf forward + sample
            at_l, a1_l, lpt_l, lpptr_l, lpp1_l, val_l, ptrb_l, plb_l, _, tlog_l = _v5_oracle_step_static(
                pol_inf,
                (g_learn_obs_act if sim2real_mask is not None else g_learn_obs_priv),
                g_learn_obs_priv,
                g_learn_tm,
                pm_all_l,
                pb_all_l,
                g_learn_mi,
                aw_all_l,
                h_learn,
                hc_learn,
                z_learn_in,
                pol_oracle_keys,
                cand_xy_gpu,
                bit_masks_64,
                bit_masks_24,
                compute_logp=True,
                amp_dtype=amp_dtype,
                type_explore_eps=(cur_type_explore_eps_t if type_explore_eps_enabled else None),
                map_summaries=map_summaries_gpu,
                sim2real=(sim2real_mask is not None),
            )
            g_act_pack[:B_learn].copy_(at_l)
            g_act_pack[off_a1_learn : off_a1_learn + B_learn].copy_(a1_l)
            g_learn_lp_t.copy_(lpt_l)
            g_learn_lp_ptr.copy_(lpptr_l)
            g_learn_lp_p1.copy_(lpp1_l)
            g_learn_val.copy_(val_l)
            g_learn_ptr_bits.copy_(ptrb_l)
            g_learn_p12_bits.copy_(pm_all_l[:, :2])
            g_learn_p2_bits.copy_(pm_all_l[:, 1])
            g_learn_place_bits.copy_(plb_l)
            g_learn_t_logits.copy_(tlog_l.to(amp_dtype))

            # 4. Non-dual SP P1 (if n_sp > 0 and not dual_sp)
            if has_sp_only:
                assert h_sp_only is not None
                tm_sp_in = (
                    mask_selfplay_p1_tmask(g_tm1[:n_sp], forbid_farm=forbid_farm, wait1_only=wait1_only)
                    if (forbid_farm or wait1_only)
                    else g_tm1[:n_sp]
                )
                pm_sp_in = g_pm1[:n_sp]
                if forbid_subbrf_farm_p2 and (not forbid_subbrf_p1_rust):
                    assert obs1_priv is not None
                    tm_sp_in, p2_sp_in, rp2_sp_in = apply_subbrf_farm_p2_mask_gpu(
                        tm_sp_in,
                        pm_sp_in[:, 1],
                        pm_sp_in[:, 13],
                        obs1_priv[:n_sp],
                        bit_masks_24=bit_masks_24,
                    )
                    pm_sp_in = _replace_pm_p2_cols(pm_sp_in, p2_sp_in, rp2_sp_in)
                at_s, a1_s, _, _, _, _, _, _, _, _ = _v5_oracle_step_static(
                    pol_inf,
                    g_obs1_act_all[:n_sp],
                    None,
                    tm_sp_in,
                    pm_sp_in,
                    g_pb1[:n_sp],
                    g_mi1_all[:n_sp],
                    g_aw1_all[:n_sp],
                    h_sp_only,
                    None,
                    z_sp_only,
                    pol_oracle_keys,
                    cand_xy_gpu,
                    bit_masks_64,
                    bit_masks_24,
                    compute_logp=False,
                    amp_dtype=amp_dtype,
                    map_summaries=map_summaries_gpu,
                )
                g_act_pack[off_at_sp_only : off_at_sp_only + n_sp].copy_(at_s)
                g_act_pack[off_a1_sp_only : off_a1_sp_only + n_sp].copy_(a1_s)

            # 5. Frozen V4 Sparring Pool (all M_v4 models in static CUDA Graph + precomputed coarse logits!)
            if use_v4_sparring:
                assert h_v4_p1 is not None and g_v4_h_out is not None and g_v4_c_logits is not None
                o4_priv = v5_obs_to_v4_obs(g_obs1_v4_raw)
                o4_masked = apply_v4_s2r_fn(o4_priv, v4_s2r_mask) if v4_any_s2r else o4_priv
                max_gd_v4 = int(h_v4_p1.shape[2])
                logits_v4 = torch.zeros((N_v4, v4_spatial_num_types), dtype=amp_dtype, device=device)
                h_out_v4 = torch.zeros((N_v4, max_gd_v4), dtype=amp_dtype, device=device)
                h_new_v4 = torch.zeros((1, N_v4, max_gd_v4), dtype=amp_dtype, device=device)
                tm_v4_eff = g_v4_tm1.clone()
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
                    for mi_v4, m_v4 in enumerate(v4_models):
                        gd_v4 = int(m_v4.gru_dim)
                        obs_m = o4_masked if v4_sim2real_flags[mi_v4] else o4_priv
                        tl_v4, ho_v4, hn_v4 = m_v4.forward_trunk_step_actor_only(obs_m, h_v4_p1[:, :, :gd_v4])
                        sel_v4 = g_v4_opp == mi_v4
                        sel_2d = sel_v4.unsqueeze(1)
                        logits_v4 = torch.where(sel_2d, tl_v4.to(amp_dtype), logits_v4)
                        h_out_v4[:, :gd_v4] = torch.where(sel_2d, ho_v4.to(amp_dtype), h_out_v4[:, :gd_v4])
                        h_new_v4[:, :, :gd_v4] = torch.where(sel_v4.view(1, N_v4, 1), hn_v4.to(amp_dtype), h_new_v4[:, :, :gd_v4])
                        if v4_orig_nt_masks[mi_v4]:
                            ont = v4_orig_nt_vals[mi_v4]
                            tm_v4_eff[:, ont:] = torch.where(sel_2d, torch.zeros_like(tm_v4_eff[:, ont:]), tm_v4_eff[:, ont:])
                h_v4_p1.copy_(h_new_v4)
                g_v4_h_out.copy_(h_out_v4)
                a_t_v4 = _masked_sample_only(logits_v4, tm_v4_eff, greedy=False)
                g_act_pack[off_at_v4 : off_at_v4 + N_v4].copy_(a_t_v4)

                # Precompute coarse logits inside graph so placement steps need zero model loops!
                slots_v4 = (a_t_v4 - 1).clamp(0, 2)
                c_logits_v4 = torch.zeros((N_v4, SPATIAL_CELLS), dtype=amp_dtype, device=device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
                    for mi_v4, m_v4 in enumerate(v4_models):
                        gd_v4 = int(m_v4.gru_dim)
                        cl_v4 = m_v4.coarse_logits_for_placements(
                            h_out_v4[:, :gd_v4], slots_v4, g_mi0_v4, v4_k_tables[mi_v4]
                        )
                        c_logits_v4 = torch.where((g_v4_opp == mi_v4).unsqueeze(1), cl_v4.to(amp_dtype), c_logits_v4)
                g_v4_c_logits.copy_(c_logits_v4)

        def _capture_graph(fn, save_tensors: List[torch.Tensor]) -> torch.cuda.CUDAGraph:
            saved = [t.clone() for t in save_tensors]
            cap_s = torch.cuda.Stream()
            cap_s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(cap_s):
                for _ in range(3):
                    fn()
            torch.cuda.current_stream().wait_stream(cap_s)
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr, pool=graph_pool):
                fn()
            torch.cuda.current_stream().synchronize()
            for t, s_val in zip(save_tensors, saved):
                t.copy_(s_val)
            return gr

        main_save = [h_learn, hc_learn]
        if h_sp_only is not None:
            main_save.append(h_sp_only)
        if h_v4_p1 is not None:
            main_save.append(h_v4_p1)
        g_step_main = _capture_graph(_cg_run_main, main_save)

        g_step_anchor: Optional[torch.cuda.CUDAGraph] = None
        if anchor_model is not None and h_anchor_cg is not None and g_anchor_t_logits is not None:
            if anchor_model.z_dim == model.z_dim:
                z_anchor_cg = z_learn_in
            elif anchor_model.z_dim > 0:
                z_anchor_cg = torch.zeros((B_learn, anchor_model.z_dim), dtype=amp_dtype, device=device)
            else:
                z_anchor_cg = None

            g_ones_verb_cg = (
                torch.ones((B_learn,), dtype=torch.int64, device=device)
                if kl_anchor_mask_subbrf_farm_p2
                else None
            )

            @torch.no_grad()
            def _cg_run_anchor() -> None:
                anc_ms = (
                    map_summaries_gpu.index_select(0, g_learn_mi)
                    if (anchor_model.map_summary_dim > 0 and map_summaries_gpu is not None)
                    else None
                )
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
                    anc_pre = (
                        extract_decoupled_tower_features(g_learn_obs_act, anchor_model.farm_econ_luts)
                        if anchor_model.tower_encoder_mode == "decoupled_v1"
                        else None
                    )
                    anc_tl, anc_ho, anc_hn = anchor_model.forward_actor_step(
                        g_learn_obs_act,
                        h_anchor_cg,
                        z=z_anchor_cg,
                        map_summary=anc_ms,
                        preextracted=anc_pre,
                        ptr_mask=g_learn_p12_bits,
                    )
                    if g_anchor_p_logits is not None:
                        anc_verb = (g_act_pack[:B_learn] - V5_PTR_TYPE_START).clamp(0, 1)
                        anc_pl = anchor_model.tower_ptr_logits(anc_ho, g_learn_obs_act, anc_verb, preextracted=anc_pre)
                        g_anchor_p_logits.copy_(anc_pl.to(amp_dtype))
                    if kl_anchor_mask_subbrf_farm_p2 and g_ones_verb_cg is not None:
                        if g_anchor_raw_w1 is not None:
                            raw_w1_cg = F.softmax(anc_tl.float().masked_fill(~g_learn_tm, -1e9), dim=-1)[:, 0]
                            g_anchor_raw_w1.copy_(raw_w1_cg.to(amp_dtype))
                        anc_p2_pl_cg = anchor_model.tower_ptr_logits(
                            anc_ho, g_learn_obs_act, g_ones_verb_cg, preextracted=anc_pre
                        )
                        p2_mask_cg = unpack_u32_bits_24(g_learn_p2_bits, bit_masks_24)
                        subbrf_cg = (
                            detect_dead_ll_unconv_farm_slots(g_learn_obs_priv)
                            if kl_anchor_dead_ll_only
                            else detect_sub_brf_farm_slots(g_learn_obs_priv)
                        )
                        anc_tl = project_anchor_subbrf_p2_logits(
                            anc_tl, anc_p2_pl_cg, g_learn_tm, p2_mask_cg, subbrf_cg
                        )
                if wait1_only:
                    h_anchor_cg.copy_(anc_hn)
                else:
                    h_anchor_cg.copy_(torch.where(g_learn_aw.view(1, B_learn, 1), anc_hn, h_anchor_cg))
                g_anchor_t_logits.copy_(anc_tl.to(amp_dtype))

            g_step_anchor = _capture_graph(_cg_run_anchor, [h_anchor_cg])

        g_v4_c_sample: Optional[torch.cuda.CUDAGraph] = None
        g_v4_f_sample: Optional[torch.cuda.CUDAGraph] = None
        g_v4_pl_loc: Optional[torch.Tensor] = None
        g_v4_slots: Optional[torch.Tensor] = None
        g_v4_cb: Optional[torch.Tensor] = None
        g_v4_cact: Optional[torch.Tensor] = None
        g_v4_fb: Optional[torch.Tensor] = None
        g_v4_fact: Optional[torch.Tensor] = None
        if use_v4_sparring and v4_fine_batcher is not None and v4_fine_batcher.can_batch:
            g_v4_pl_loc = torch.zeros((N_v4,), dtype=torch.int64, device=device)
            g_v4_slots = torch.zeros((N_v4,), dtype=torch.int64, device=device)
            g_v4_cb = torch.ones((N_v4, SPATIAL_WORDS), dtype=torch.int64, device=device)
            g_v4_cact = torch.zeros((N_v4,), dtype=torch.int64, device=device)
            g_v4_fb = torch.ones((N_v4,), dtype=torch.int64, device=device)
            g_v4_fact = torch.zeros((N_v4,), dtype=torch.int64, device=device)

            @torch.no_grad()
            def _cg_v4_c_sample() -> None:
                cm_v4 = unpack_u64_bits_1200(g_v4_cb, bit_masks_64)
                ca_v4 = _masked_sample_only(g_v4_c_logits.index_select(0, g_v4_pl_loc), cm_v4, greedy=False)
                g_v4_cact.copy_(ca_v4)

            @torch.no_grad()
            def _cg_v4_f_sample() -> None:
                fm_v4 = unpack_v4_fine_fn(g_v4_fb, bit_masks_64)
                m_pl_v4 = g_v4_opp.index_select(0, g_v4_pl_loc)
                mi_pl_v4 = g_mi0_v4.index_select(0, g_v4_pl_loc)
                h_pl_v4 = g_v4_h_out.index_select(0, g_v4_pl_loc)
                fl_v4 = v4_fine_batcher.fine_logits(h_pl_v4, m_pl_v4, mi_pl_v4, g_v4_slots, g_v4_cact, v4_env_opp)
                fa_v4 = _masked_sample_only(fl_v4, fm_v4, greedy=False)
                g_v4_fact.copy_(fa_v4)

            g_v4_c_sample = _capture_graph(_cg_v4_c_sample, [])
            g_v4_f_sample = _capture_graph(_cg_v4_f_sample, [])

        g_pfsp_all: Optional[torch.cuda.CUDAGraph] = None
        g_pfsp_all_mode: Optional[str] = None
        g_pfsp_slot: List[Dict[str, torch.cuda.CUDAGraph]] = [{} for _ in range(k_sim)]
        g_pfsp_slot_batched: List[Optional[torch.cuda.CUDAGraph]] = [None] * k_sim
        g_pfsp_dec_extract: Optional[torch.cuda.CUDAGraph] = None
        g_pfsp_feats_all: Optional[Dict[str, torch.Tensor]] = None
        g_pfsp_fb: Optional[torch.cuda.CUDAGraph] = None

        def _ensure_pfsp_graphs_captured() -> None:
            nonlocal g_pfsp_all, g_pfsp_all_mode, g_pfsp_fb, g_pfsp_dec_extract, g_pfsp_feats_all
            if n_pfsp <= 0:
                return
            assert h_pfsp is not None
            if len(league_sds) == 0:
                if g_pfsp_fb is None:
                    @torch.no_grad()
                    def _cg_pfsp_fb() -> None:
                        tm_fb = (
                            mask_selfplay_p1_tmask(g_tm1[n_sp:n_ext], forbid_farm=forbid_farm, wait1_only=wait1_only)
                            if (forbid_farm or wait1_only)
                            else g_tm1[n_sp:n_ext]
                        )
                        pm_fb = g_pm1[n_sp:n_ext]
                        if forbid_subbrf_farm_p2 and (not forbid_subbrf_p1_rust):
                            assert g_obs1_priv_all is not None
                            tm_fb, p2_fb, rp2_fb = apply_subbrf_farm_p2_mask_gpu(
                                tm_fb,
                                pm_fb[:, 1],
                                pm_fb[:, 13],
                                g_obs1_priv_all[n_sp:n_ext],
                                bit_masks_24=bit_masks_24,
                            )
                            pm_fb = _replace_pm_p2_cols(pm_fb, p2_fb, rp2_fb)
                        at_p, a1_p, _, _, _, _, _, _, _, _ = _v5_oracle_step_static(
                            pol_inf,
                            g_obs1_act_all[n_sp:n_ext],
                            None,
                            tm_fb,
                            pm_fb,
                            g_pb1[n_sp:n_ext],
                            g_mi1_all[n_sp:n_ext],
                            g_aw1_all[n_sp:n_ext],
                            h_pfsp,
                            None,
                            z_pfsp_fb,
                            pol_oracle_keys,
                            cand_xy_gpu,
                            bit_masks_64,
                            bit_masks_24,
                            compute_logp=False,
                            amp_dtype=amp_dtype,
                            map_summaries=map_summaries_gpu,
                        )
                        g_act_pack[off_at_pfsp : off_at_pfsp + n_pfsp].copy_(at_p)
                        g_act_pack[off_a1_pfsp : off_a1_pfsp + n_pfsp].copy_(a1_p)

                    g_pfsp_fb = _capture_graph(_cg_pfsp_fb, [h_pfsp])
                return

            present_modes = sorted(set(league_tower_modes)) if league_tower_modes else [str(model.tower_encoder_mode)]
            is_uniform_league = (len(present_modes) == 1) and (
                int(args.cycle_updates) <= 0 or present_modes[0] == str(model.tower_encoder_mode)
            )

            if is_uniform_league:
                u_mode = present_modes[0]
                if g_pfsp_all is not None and g_pfsp_all_mode == u_mode:
                    return
                _ensure_opp_slots_allocated(u_mode)
                slots_u = opp_slots_by_mode[u_mode]
                keys_u = opp_static_keys_by_mode[u_mode]
                for s_i in range(k_sim):
                    assert slots_u[s_i] is not None and keys_u[s_i] is not None

                @torch.no_grad()
                def _cg_pfsp_all() -> None:
                    # Opt #5: Extract decoupled tower features ONCE for all PFSP decoupled_v1 slots!
                    pfsp_feats_batched = (
                        extract_decoupled_tower_features(
                            g_obs1_act_all[n_sp:n_ext], slots_u[0].farm_econ_luts
                        )
                        if (u_mode == "decoupled_v1" and k_sim >= 2)
                        else None
                    )
                    for s_i, (lo_s, hi_s) in enumerate(pfsp_slot_slices):
                        m_opp = slots_u[s_i]
                        ok_opp = keys_u[s_i]
                        assert m_opp is not None and ok_opp is not None
                        g_lo = n_sp + lo_s
                        g_hi = n_sp + hi_s
                        n_s = hi_s - lo_s
                        tm_s = g_tm1[g_lo:g_hi] & pfsp_slot_tmask_and[s_i]
                        pm_s = g_pm1[g_lo:g_hi]
                        if not forbid_subbrf_p1_rust:
                            assert g_obs1_priv_all is not None
                            tm_s, p2_s, rp2_s = apply_subbrf_farm_p2_mask_gpu(
                                tm_s,
                                pm_s[:, 1],
                                pm_s[:, 13],
                                g_obs1_priv_all[g_lo:g_hi],
                                pfsp_slot_forbid_subbrf[s_i],
                                bit_masks_24=bit_masks_24,
                            )
                            pm_s = _replace_pm_p2_cols(pm_s, p2_s, rp2_s)
                        z_s = pfsp_slot_z[s_i].unsqueeze(0).expand(n_s, -1) if pfsp_slot_z is not None else None
                        pre_s = (
                            slice_decoupled_tower_features(pfsp_feats_batched, lo_s, hi_s)
                            if pfsp_feats_batched is not None
                            else None
                        )
                        at_p, a1_p, _, _, _, _, _, _, _, _ = _v5_oracle_step_static(
                            m_opp,
                            g_obs1_act_all[g_lo:g_hi],
                            None,
                            tm_s,
                            pm_s,
                            g_pb1[g_lo:g_hi],
                            g_mi1_all[g_lo:g_hi],
                            g_aw1_all[g_lo:g_hi],
                            h_pfsp[:, lo_s:hi_s, :],
                            None,
                            z_s,
                            ok_opp,
                            cand_xy_gpu,
                            bit_masks_64,
                            bit_masks_24,
                            compute_logp=False,
                            amp_dtype=amp_dtype,
                            update_hidden_inplace=True,
                            map_summaries=map_summaries_gpu,
                            preextracted_act=pre_s,
                        )
                        g_act_pack[off_at_pfsp + lo_s : off_at_pfsp + hi_s].copy_(at_p)
                        g_act_pack[off_a1_pfsp + lo_s : off_a1_pfsp + hi_s].copy_(a1_p)

                g_pfsp_all = _capture_graph(_cg_pfsp_all, [h_pfsp])
                g_pfsp_all_mode = u_mode
                return

            # Mixed-architecture league (flat + decoupled_v1): capture per-slot per-mode static graphs
            # plus a single batched decoupled_v1 extractor graph (Opt #5) used whenever >=2 slots are decoupled_v1!
            if "decoupled_v1" in present_modes and k_sim >= 2 and g_pfsp_dec_extract is None:
                _ensure_opp_slots_allocated("decoupled_v1")
                dec_luts = opp_slots_by_mode["decoupled_v1"][0].farm_econ_luts
                with torch.no_grad():
                    init_feats = extract_decoupled_tower_features(g_obs1_act_all[n_sp:n_ext], dec_luts)
                    g_pfsp_feats_all = {k: v.clone() for k, v in init_feats.items()}

                @torch.no_grad()
                def _cg_pfsp_dec_extract() -> None:
                    assert g_pfsp_feats_all is not None
                    feats_cur = extract_decoupled_tower_features(g_obs1_act_all[n_sp:n_ext], dec_luts)
                    copy_decoupled_tower_features_into(g_pfsp_feats_all, feats_cur)

                g_pfsp_dec_extract = _capture_graph(_cg_pfsp_dec_extract, [])

            for tmode in present_modes:
                _ensure_opp_slots_allocated(tmode)
                slots_m = opp_slots_by_mode[tmode]
                keys_m = opp_static_keys_by_mode[tmode]
                for s_i, (lo_s, hi_s) in enumerate(pfsp_slot_slices):
                    m_opp = slots_m[s_i]
                    ok_opp = keys_m[s_i]
                    assert m_opp is not None and ok_opp is not None

                    def _make_slot_fn(
                        _s_i: int,
                        _lo: int,
                        _hi: int,
                        _m_opp: V5DFAGruPolicy,
                        _ok_opp: torch.Tensor,
                        _pre_feats: Optional[Mapping[str, torch.Tensor]],
                    ):
                        @torch.no_grad()
                        def _cg_pfsp_one_slot() -> None:
                            g_lo = n_sp + _lo
                            g_hi = n_sp + _hi
                            n_s = _hi - _lo
                            tm_s = g_tm1[g_lo:g_hi] & pfsp_slot_tmask_and[_s_i]
                            pm_s = g_pm1[g_lo:g_hi]
                            if not forbid_subbrf_p1_rust:
                                assert g_obs1_priv_all is not None
                                tm_s, p2_s, rp2_s = apply_subbrf_farm_p2_mask_gpu(
                                    tm_s,
                                    pm_s[:, 1],
                                    pm_s[:, 13],
                                    g_obs1_priv_all[g_lo:g_hi],
                                    pfsp_slot_forbid_subbrf[_s_i],
                                    bit_masks_24=bit_masks_24,
                                )
                                pm_s = _replace_pm_p2_cols(pm_s, p2_s, rp2_s)
                            z_s = pfsp_slot_z[_s_i].unsqueeze(0).expand(n_s, -1) if pfsp_slot_z is not None else None
                            at_p, a1_p, _, _, _, _, _, _, _, _ = _v5_oracle_step_static(
                                _m_opp,
                                g_obs1_act_all[g_lo:g_hi],
                                None,
                                tm_s,
                                pm_s,
                                g_pb1[g_lo:g_hi],
                                g_mi1_all[g_lo:g_hi],
                                g_aw1_all[g_lo:g_hi],
                                h_pfsp[:, _lo:_hi, :],
                                None,
                                z_s,
                                _ok_opp,
                                cand_xy_gpu,
                                bit_masks_64,
                                bit_masks_24,
                                compute_logp=False,
                                amp_dtype=amp_dtype,
                                update_hidden_inplace=True,
                                map_summaries=map_summaries_gpu,
                                preextracted_act=_pre_feats,
                            )
                            g_act_pack[off_at_pfsp + _lo : off_at_pfsp + _hi].copy_(at_p)
                            g_act_pack[off_a1_pfsp + _lo : off_a1_pfsp + _hi].copy_(a1_p)

                        return _cg_pfsp_one_slot

                    if tmode not in g_pfsp_slot[s_i]:
                        g_pfsp_slot[s_i][tmode] = _capture_graph(
                            _make_slot_fn(s_i, lo_s, hi_s, m_opp, ok_opp, None),
                            [h_pfsp],
                        )
                    if (
                        tmode == "decoupled_v1"
                        and g_pfsp_feats_all is not None
                        and g_pfsp_slot_batched[s_i] is None
                    ):
                        pre_s_view = slice_decoupled_tower_features(g_pfsp_feats_all, lo_s, hi_s)
                        g_pfsp_slot_batched[s_i] = _capture_graph(
                            _make_slot_fn(s_i, lo_s, hi_s, m_opp, ok_opp, pre_s_view),
                            [h_pfsp],
                        )

        if n_pfsp > 0:
            _ensure_pfsp_graphs_captured()

        zeros_a2_v5_p0 = np.zeros((N_v5,), dtype=np.int64)
        zeros_a2_v5_p1 = np.zeros((n_ext,), dtype=np.int64) if n_ext > 0 else None
        zeros_a2_v4_p0 = np.zeros((N_v4,), dtype=np.int64) if use_v4_sparring else None
        at1_step_np = np.empty((n_ext,), dtype=np.int64) if n_ext > 0 else None
        arg11_step_np = np.empty((n_ext,), dtype=np.int64) if n_ext > 0 else None
        ac1_v4_step_np = np.zeros((N_v4,), dtype=np.int64) if use_v4_sparring else None
        af1_v4_step_np = np.zeros((N_v4,), dtype=np.int64) if use_v4_sparring else None

        cg_state = {
            "B_learn": B_learn,
            "has_sp_only": has_sp_only,
            "h_learn": h_learn,
            "hc_learn": hc_learn,
            "h_sp_only": h_sp_only,
            "h_pfsp": h_pfsp,
            "g_obs0_raw": g_obs0_raw,
            "g_tm0": g_tm0,
            "g_pm0": g_pm0,
            "g_pb0": g_pb0,
            "g_mi0": g_mi0,
            "g_aw0_u8": g_aw0_u8,
            "g_eplk_v5": g_eplk_v5,
            "eplk_v5_pin": eplk_v5_pin,
            "eplk_v5_np": eplk_v5_np,
            "g_obs0_v4_raw": g_obs0_v4_raw,
            "g_tm0_v4": g_tm0_v4,
            "g_pm0_v4": g_pm0_v4,
            "g_pb0_v4": g_pb0_v4,
            "g_mi0_v4": g_mi0_v4,
            "g_aw0_v4_u8": g_aw0_v4_u8,
            "g_obs1_v4_raw": g_obs1_v4_raw,
            "g_v4_tm1": g_v4_tm1,
            "g_v4_opp": g_v4_opp,
            "v4_opp_pin": v4_opp_pin,
            "v4_opp_pin_np": v4_opp_pin_np,
            "g_eplk_v4": g_eplk_v4,
            "eplk_v4_pin": eplk_v4_pin,
            "eplk_v4_np": eplk_v4_np,
            "v4_fine_batcher": v4_fine_batcher,
            "v4_pl_loc_pin": v4_pl_loc_pin,
            "v4_pl_loc_np": v4_pl_loc_np,
            "v4_slots_pin": v4_slots_pin,
            "v4_slots_np": v4_slots_np,
            "v4_cb_pin": v4_cb_pin,
            "v4_cb_pin_np": v4_cb_pin_np,
            "v4_cact_pin": v4_cact_pin,
            "v4_cact_pin_np": v4_cact_pin_np,
            "v4_fb_pin": v4_fb_pin,
            "v4_fb_pin_np": v4_fb_pin_np,
            "v4_fact_pin": v4_fact_pin,
            "v4_fact_pin_np": v4_fact_pin_np,
            "g_obs1_comp": g_obs1_comp,
            "g_tm1": g_tm1,
            "g_pm1": g_pm1,
            "g_pb1": g_pb1,
            "g_aw1_u8": g_aw1_u8,
            "off_a1_learn": off_a1_learn,
            "off_at_sp_only": off_at_sp_only,
            "off_a1_sp_only": off_a1_sp_only,
            "off_at_pfsp": off_at_pfsp,
            "off_a1_pfsp": off_a1_pfsp,
            "off_at_v4": off_at_v4,
            "g_act_pack": g_act_pack,
            "act_d2h_pin": act_d2h_pin,
            "act_d2h_np": act_d2h_np,
            "d2h_event": d2h_event,
            "rst_learn_pin": rst_learn_pin,
            "rst_learn_np": rst_learn_np,
            "g_rst_learn": g_rst_learn,
            "rst_sp_pin": rst_sp_pin,
            "rst_sp_np": rst_sp_np,
            "g_rst_sp": g_rst_sp,
            "rst_pfsp_pin": rst_pfsp_pin,
            "rst_pfsp_np": rst_pfsp_np,
            "g_rst_pfsp": g_rst_pfsp,
            "rst_v4_pin": rst_v4_pin,
            "rst_v4_np": rst_v4_np,
            "g_rst_v4": g_rst_v4,
            "g_learn_obs_priv": g_learn_obs_priv,
            "g_learn_obs_act": g_learn_obs_act,
            "g_learn_tm": g_learn_tm,
            "g_learn_mi": g_learn_mi,
            "g_learn_t_logits": g_learn_t_logits,
            "h_anchor_cg": h_anchor_cg,
            "g_anchor_t_logits": g_anchor_t_logits,
            "g_anchor_raw_w1": g_anchor_raw_w1,
            "g_anchor_p_logits": g_anchor_p_logits,
            "g_step_anchor": g_step_anchor,
            "g_learn_lp_t": g_learn_lp_t,
            "g_learn_lp_ptr": g_learn_lp_ptr,
            "g_learn_lp_p1": g_learn_lp_p1,
            "g_learn_val": g_learn_val,
            "g_learn_ptr_bits": g_learn_ptr_bits,
            "g_learn_p12_bits": g_learn_p12_bits,
            "g_learn_p2_bits": g_learn_p2_bits,
            "g_learn_place_bits": g_learn_place_bits,
            "g_v4_h_out": g_v4_h_out,
            "g_v4_c_logits": g_v4_c_logits,
            "g_v4_c_sample": g_v4_c_sample,
            "g_v4_f_sample": g_v4_f_sample,
            "g_v4_pl_loc": g_v4_pl_loc,
            "g_v4_slots": g_v4_slots,
            "g_v4_cb": g_v4_cb,
            "g_v4_cact": g_v4_cact,
            "g_v4_fb": g_v4_fb,
            "g_v4_fact": g_v4_fact,
            "g_step_main": g_step_main,
            "zeros_a2_v5_p0": zeros_a2_v5_p0,
            "zeros_a2_v5_p1": zeros_a2_v5_p1,
            "zeros_a2_v4_p0": zeros_a2_v4_p0,
            "at1_step_np": at1_step_np,
            "arg11_step_np": arg11_step_np,
            "ac1_v4_step_np": ac1_v4_step_np,
            "af1_v4_step_np": af1_v4_step_np,
        }

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    log_jsonl = Path(args.log_jsonl) if args.log_jsonl else (save_dir / "train_metrics.jsonl")
    log_jsonl.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"[V5-PPO] arch={place_mode} tower_enc={model.tower_encoder_mode} dpq={int(model.decoupled_ptr_query)} ltc={int(model.legal_target_cond)} map_sum={model.map_summary_dim}(opp={opp_map_summary_dim}) | N={N} (v5={N_v5}, v4={N_v4}, ext={n_ext}, sp={n_sp}, pfsp={n_pfsp}(k={k_sim},off={pfsp_offside_slots},l4={pfsp_long4_slots},csev={int(pfsp_continuous_severity)}), L={L}) "
        f"| T={T} (T_cap={T_cap}) | mbs={n_mbs}x{mb_envs} | mode={args.mode} | sim2real={args.sim2real} "
        f"| z={strat_z_mode} forbid_farm={forbid_farm} forbid_subbrf_farm_p2={forbid_subbrf_farm_p2} disable_reserve={disable_reserve} wait1_only={wait1_only} | pfsp={pfsp_mode} (seeded={len(league_sds)}) "
        f"| gamma={args.gamma} lam={args.gae_lambda} | epochs={args.ppo_epochs} target_kl={args.target_kl} "
        f"| sim_hash={sim_hash_val[:12]} | device={device}",
        flush=True,
    )
    if len(league_sds) > 0:
        if pfsp_offside_slots > 0 or pfsp_long4_slots > 0:
            p_init_off = _compute_pfsp_probs("offside")
            p_init_l4 = _compute_pfsp_probs("long4") if pfsp_long4_slots > 0 else None
            p_init_mm = _compute_pfsp_probs("multimap")
            if p_init_l4 is not None:
                lg_str = ", ".join(
                    f"{nm}(z={zr or 'none'}):off={100.0*po:.1f}%,l4={100.0*pl4:.1f}%,mm={100.0*pm:.1f}%"
                    for nm, zr, po, pl4, pm in zip(
                        league_names, league_z_roles, p_init_off.tolist(), p_init_l4.tolist(), p_init_mm.tolist()
                    )
                )
            else:
                lg_str = ", ".join(
                    f"{nm}(z={zr or 'none'}):off={100.0*po:.1f}%,mm={100.0*pm:.1f}%"
                    for nm, zr, po, pm in zip(league_names, league_z_roles, p_init_off.tolist(), p_init_mm.tolist())
                )
            k_tot = len(league_names)
            k_off = int(np.count_nonzero(p_init_off > 0.0))
            k_mm = int(np.count_nonzero(p_init_mm > 0.0))
            k_l4 = int(np.count_nonzero(p_init_l4 > 0.0)) if p_init_l4 is not None else 0
            print(
                f"[V5-PFSP] Initial split league probs ({pfsp_mode}, regime_scoped={int(pfsp_regime_scoped)}, "
                f"off_slots={pfsp_offside_slots}, l4_slots={pfsp_long4_slots}): {lg_str}",
                flush=True,
            )
            if pfsp_offside_slots > 0:
                print(
                    f"[PFSP-OFF] active={k_off}/{k_tot} single_cap={pfsp_single_cap_off:.3f} regime_scoped={int(pfsp_regime_scoped)}",
                    flush=True,
                )
            if pfsp_long4_slots > 0 and p_init_l4 is not None:
                print(
                    f"[PFSP-L4] active={k_l4}/{k_tot} single_cap={pfsp_single_cap_l4:.3f} regime_scoped={int(pfsp_regime_scoped)}",
                    flush=True,
                )
            print(
                f"[PFSP-MM] active={k_mm}/{k_tot} single_cap={pfsp_single_cap_mm:.3f} regime_scoped={int(pfsp_regime_scoped)}",
                flush=True,
            )
        else:
            p_init = _compute_pfsp_probs("pooled")
            lg_str = ", ".join(
                f"{nm}(z={zr or 'none'}):{100.0*pw:.1f}%"
                for nm, zr, pw in zip(league_names, league_z_roles, p_init.tolist())
            )
            print(f"[V5-PFSP] Initial league probs ({pfsp_mode}): {lg_str}", flush=True)

    t_train_start = time.perf_counter()
    wall_start = time.time()
    dash_runs_dir = Path("logs") / "runs"
    dash_runs_dir.mkdir(parents=True, exist_ok=True)
    dash_status_path = Path("logs") / "current_run.json"
    v5_title = args.run_name.strip() if args.run_name else f"v5_{place_mode}_{save_dir.name}"
    v5_slug = "".join(c if (c.isalnum() or c in "-_") else "_" for c in v5_title).strip("_") or "v5"
    v5_run_id = f"{v5_slug}_{int(wall_start)}_{os.getpid()}"
    v5_status_path = dash_runs_dir / f"{v5_run_id}.json"
    v5_history: List[dict] = []
    tick_hz_v5 = float(getattr(btdb_env, "TICK_HZ", 20.0))
    ep_wins_w: deque = deque(maxlen=500)
    ep_rnds_w: deque = deque(maxlen=500)
    total_ep_wins = 0
    total_ep_losses = 0
    total_ep_draws = 0
    total_macro_frames = 0
    total_env_game_ticks = 0
    max_game_ticks_budget = int(getattr(args, "max_game_ticks", 0))
    max_wall_seconds_budget = float(getattr(args, "max_wall_seconds", 0.0))
    updates_completed = 0

    def _sched_factor(prog: float) -> float:
        p = max(0.0, min(1.0, prog))
        if args.lr_schedule == "linear":
            return 1.0 - p
        return 0.5 * (1.0 + math.cos(math.pi * p))

    n_updates = int(args.updates)
    warmup_upds = int(args.critic_warmup_updates)
    eff_actor_upds = max(1, n_updates - warmup_upds)

    for u_idx in range(1, n_updates + 1):
        upd = start_upd + u_idx
        t_u0 = time.perf_counter()
        critic_only = (u_idx <= warmup_upds)

        # Schedule LRs and entropy
        if critic_only:
            cur_lr = float(args.lr)
            cur_critic_lr = critic_lr_init
            cur_ent = float(args.ent_coef)
        else:
            prog = float(u_idx - warmup_upds - 1) / float(max(1, eff_actor_upds - 1))
            f_sched = _sched_factor(prog)
            cur_lr = float(args.lr_end) + (float(args.lr) - float(args.lr_end)) * f_sched
            critic_lr_end = critic_lr_init * (float(args.lr_end) / max(float(args.lr), 1e-9))
            cur_critic_lr = critic_lr_end + (critic_lr_init - critic_lr_end) * f_sched
            cur_ent = float(args.ent_coef_end) + (float(args.ent_coef) - float(args.ent_coef_end)) * (1.0 - prog)

        cur_type_explore_eps = (
            compute_type_explore_eps(
                u_idx - 1,
                type_explore_eps_start,
                type_explore_eps_end,
                type_explore_eps_anneal_start,
                type_explore_eps_anneal_end,
                n_updates,
            )
            if type_explore_eps_enabled
            else 0.0
        )

        cur_rev_kl_coef = max(0.0, float(getattr(args, "rev_kl_coef", 0.0)))
        cur_kl_anchor_coef = (
            compute_kl_anchor_coef(
                u_idx,
                kl_anchor_coef_start,
                kl_anchor_coef_end,
                kl_anchor_anneal_end,
                n_updates,
            )
            if kl_anchor_enabled
            else 0.0
        )
        cur_subbrf_beta = (
            compute_subbrf_p2_beta(
                u_idx,
                kl_anchor_subbrf_p2_beta,
                warmup_upds,
                kl_anchor_anneal_end,
                n_updates,
                hold_frac=kl_anchor_subbrf_p2_hold_frac,
            )
            if kl_anchor_subbrf_p2_beta > 0.0
            else 0.0
        )
        cur_farm_conv_steer = (
            compute_kl_anchor_coef(
                u_idx,
                kl_anchor_farm_conv_steer,
                0.0,
                kl_anchor_anneal_end,
                n_updates,
            )
            if (kl_anchor_enabled and kl_anchor_farm_conv_steer > 0.0 and cur_kl_anchor_coef > 0.0)
            else 0.0
        )

        # Hot-swappable Multi-Stage Fork Ladder / Smooth Fork Annealing (zero AdamW/Critic reset, zero CG re-capture!)
        if fork_stages_sched is not None:
            st_now = fork_stages_sched.resolve(upd - 1)
            cur_fork_prob = float(st_now["fork_prob"])
            st_idx_now = int(st_now["stage_idx"])
            if st_idx_now != last_applied_fork_stage_idx:
                active_snaps = fork_stages_sched.get_stage_snaps(st_idx_now)
                fork_snaps_list = active_snaps
                fork_snaps_by_slug = _build_fork_snaps_by_slug(active_snaps) if fork_match_map else {}
                _set_env_fork_archive_compat(
                    env,
                    active_snaps,
                    cur_fork_prob,
                    include_bots=fork_include_bots,
                    match_map=fork_match_map,
                )
                cur_v4_fork_prob = cur_fork_prob
                print(
                    f"[V5-FORK-STAGE] U{upd} -> stage {st_idx_now} ({st_now['stage_name']}) "
                    f"snaps={len(active_snaps)} prob={cur_fork_prob:.3f}",
                    flush=True,
                )
                last_applied_fork_stage_idx = st_idx_now
                last_applied_fork_prob = cur_fork_prob
            elif abs(cur_fork_prob - last_applied_fork_prob) > 1e-6:
                if hasattr(env, "set_fork_prob"):
                    env.set_fork_prob(float(cur_fork_prob))
                else:
                    _set_env_fork_archive_compat(
                        env,
                        fork_snaps_list,
                        cur_fork_prob,
                        include_bots=fork_include_bots,
                        match_map=fork_match_map,
                    )
                cur_v4_fork_prob = cur_fork_prob
                last_applied_fork_prob = cur_fork_prob
            if st_now["type_explore_eps"] is not None:
                cur_type_explore_eps = float(st_now["type_explore_eps"])
            if st_now["ent_coef"] is not None:
                cur_ent = float(st_now["ent_coef"])
            if st_now.get("rev_kl_coef") is not None:
                cur_rev_kl_coef = max(0.0, float(st_now["rev_kl_coef"]))
            if st_now["lr_mult"] is not None:
                cur_lr *= float(st_now["lr_mult"])
                cur_critic_lr *= float(st_now["lr_mult"])
        elif fork_enabled:
            cur_fork_prob = compute_fork_prob(
                upd - 1,
                fork_prob_start,
                fork_prob_end,
                fork_anneal_start,
                fork_anneal_end,
                start_upd + n_updates,
                fork_schedule,
            )
            if abs(cur_fork_prob - last_applied_fork_prob) > 1e-6:
                if hasattr(env, "set_fork_prob"):
                    env.set_fork_prob(float(cur_fork_prob))
                else:
                    _set_env_fork_archive_compat(
                        env,
                        fork_snaps_list,
                        cur_fork_prob,
                        include_bots=fork_include_bots,
                        match_map=fork_match_map,
                    )
                cur_v4_fork_prob = cur_fork_prob
                last_applied_fork_prob = cur_fork_prob

        if type_explore_eps_enabled:
            cur_type_explore_eps_t.fill_(cur_type_explore_eps)

        # Sync FP32 -> BF16 inference mirror & static oracle keys (IN-PLACE for CUDA Graph stability!)
        _sync_bf16_copy(model, pol_inf)
        with torch.no_grad():
            if place_mode == "oracle_ptr":
                k_pol_new = pol_inf.encode_oracle_static_keys(cand_feats_gpu)
                if pol_oracle_keys is None:
                    pol_oracle_keys = k_pol_new
                else:
                    pol_oracle_keys.copy_(k_pol_new)

        # Snapshot initial GRU hidden states for this rollout
        if use_cuda_graphs:
            assert cg_state is not None
            h0_init = cg_state["h_learn"].clone()
            hc0_init = cg_state["hc_learn"].clone()
            if n_pfsp > 0:
                _ensure_pfsp_graphs_captured()
        else:
            h0_init = torch.cat((h_p0, h_p1[:, :n_sp, :]), dim=1).clone() if (dual_sp and h_p1 is not None) else h_p0.clone()
            hc0_init = torch.cat((hc_p0, hc_p1_sp), dim=1).clone() if (dual_sp and hc_p1_sp is not None) else hc_p0.clone()

        # Per-update action telemetry
        upd_act_hist = np.zeros((V5_NUM_TYPES,), dtype=np.int64)
        upd_aw_tokens = 0
        upd_aw_v5_tokens = 0
        upd_aw_v4_tokens = 0
        upd_aw_sp_tokens = 0
        upd_rlock_locked_sum = 0
        upd_rlock_total_sum = 0
        T_act = 0
        awake_tok_learner = 0
        target_awake_learner = T * L
        is_search_upd = search_enabled and (upd % search_every == 0)
        if search_enabled:
            _pos_in_win = ((upd - 1) % search_every) + 1
            search_sp_win_cap = int(math.ceil(float(search_sp_target * _pos_in_win) / float(search_every))) if search_sp_target > 0 else 0
            search_pfsp_win_cap = int(math.ceil(float(search_pfsp_target * _pos_in_win) / float(search_every))) if search_pfsp_target > 0 else 0
        else:
            search_sp_win_cap = 0
            search_pfsp_win_cap = 0

        def _search_need_flags(step_t: int) -> Tuple[bool, bool]:
            if not search_enabled:
                return False, False
            min_stride = (8 if (is_search_upd and step_t >= T // 2) else 32)
            need_sp = (
                search_trigger is not None
                and search_sp_target > 0
                and len(search_sp_buf) < (search_sp_target if is_search_upd else search_sp_win_cap)
                and (search_global_step - search_sp_last_step) >= min_stride
            )
            need_pf = (
                search_pfsp_trigger is not None
                and search_pfsp_target > 0
                and len(search_pfsp_buf) < (search_pfsp_target if is_search_upd else search_pfsp_win_cap)
                and (search_global_step - search_pfsp_last_step) >= min_stride
            )
            return need_sp, need_pf

        def _harvest_roots_after_step(
            *,
            step_t: int,
            need_sp: bool,
            need_pf: bool,
            obs_act_v5: torch.Tensor,
            t_logits_v5: torch.Tensor,
            tm_v5: torch.Tensor,
            aw0_trig: np.ndarray,
            h_p0_pre: torch.Tensor,
            hc_p0_pre: torch.Tensor,
            h_p1_sp_pre_t: Optional[torch.Tensor],
            h_p1_pfsp_pre_t: Optional[torch.Tensor],
            z_p0_v5: Optional[torch.Tensor],
        ) -> None:
            nonlocal search_sp_last_step, search_pfsp_last_step
            nonlocal pfsp_off_cnt, pfsp_l4_cnt, pfsp_other_cnt
            from rl.counterfactual_search import SearchRoot

            if is_search_upd:
                off_cap_now = search_pfsp_off_q
                l4_cap_now = search_pfsp_l4_q
                other_cap_now = search_pfsp_other_q
            else:
                off_cap_now = (
                    int(math.ceil(float(search_pfsp_off_q * _pos_in_win) / float(search_every)))
                    if search_pfsp_off_q > 0
                    else 0
                )
                l4_cap_now = (
                    int(math.ceil(float(search_pfsp_l4_q * _pos_in_win) / float(search_every)))
                    if search_pfsp_l4_q > 0
                    else 0
                )
                other_cap_now = (
                    int(math.ceil(float(search_pfsp_other_q * _pos_in_win) / float(search_every)))
                    if search_pfsp_other_q > 0
                    else 0
                )
            relax_pfsp_quotas = (not search_pfsp_use_regime_quotas) or (
                is_search_upd and step_t >= (T * 3) // 4
            )

            def _pfsp_regime_allows(ei: int) -> bool:
                if relax_pfsp_quotas:
                    return True
                if search_pfsp_off_mask[ei]:
                    return pfsp_off_cnt < off_cap_now
                if search_pfsp_l4_mask[ei]:
                    return pfsp_l4_cnt < l4_cap_now
                return pfsp_other_cnt < other_cap_now

            def _try_collect(
                *,
                trig: Any,
                mask_np: np.ndarray,
                dst_buf: List[Any],
                map_counts: Dict[int, int],
                cap_now: int,
                is_sp_kind: bool,
            ) -> bool:
                rem = cap_now - len(dst_buf)
                if rem <= 0 or (not mask_np.any()):
                    return False
                hits = trig.select_indices(
                    obs_act_v5,
                    t_logits_v5,
                    tm_v5,
                    rnd_np,
                    aw0_trig,
                    max_triggers=min(8, max(2, rem * 3)),
                    is_selfplay_mask=mask_np,
                )
                if not hits:
                    return False
                accepted_any = False
                deferred: List[Tuple[int, str, int]] = []
                for ei, reason in hits:
                    if len(dst_buf) >= cap_now:
                        break
                    if burnin_rem[ei] > 0:
                        continue
                    if (not is_sp_kind) and (not _pfsp_regime_allows(ei)):
                        continue
                    mid_i = int(mids_np[ei])
                    if map_counts.get(mid_i, 0) >= search_max_per_map:
                        if is_search_upd:
                            deferred.append((ei, reason, mid_i))
                        continue
                    if _append_one_root(ei, reason, mid_i, dst_buf, map_counts, is_sp_kind):
                        accepted_any = True
                if is_search_upd and len(dst_buf) < cap_now and deferred:
                    deferred.sort(key=lambda x: map_counts.get(x[2], 0))
                    for ei, reason, mid_i in deferred:
                        if len(dst_buf) >= cap_now:
                            break
                        if (not is_sp_kind) and (not _pfsp_regime_allows(ei)):
                            continue
                        if _append_one_root(ei, reason, mid_i, dst_buf, map_counts, is_sp_kind):
                            accepted_any = True
                return accepted_any

            def _append_one_root(
                ei: int,
                reason: str,
                mid_i: int,
                dst_buf: List[Any],
                map_counts: Dict[int, int],
                is_sp_kind: bool,
            ) -> bool:
                nonlocal pfsp_off_cnt, pfsp_l4_cnt, pfsp_other_cnt
                ext_pos_i = int(np.searchsorted(ext_p1_idx, ei)) if n_ext > 0 else -1
                has_ext_i = (0 <= ext_pos_i < n_ext) and (int(ext_p1_idx[ext_pos_i]) == ei)
                h_p1_root = None
                z_p1_root = None
                opp_lg_i = -1
                opp_sl_i = -1
                if is_sp_kind:
                    if has_ext_i and ext_pos_i < n_sp:
                        if h_p1_sp_pre_t is not None:
                            h_p1_root = h_p1_sp_pre_t[0, ext_pos_i].detach().float().cpu().clone()
                        if z_learner is not None:
                            z_p1_root = (
                                z_learner[N + ext_pos_i].detach().float().cpu().clone()
                                if dual_sp
                                else z_learner[ei].detach().float().cpu().clone()
                            )
                else:
                    if not (has_ext_i and n_sp <= ext_pos_i < n_ext):
                        return False
                    opp_sl_i = int(pfsp_env_slot[ext_pos_i])
                    opp_lg_i = int(slot_active_idx[opp_sl_i]) if 0 <= opp_sl_i < len(slot_active_idx) else -1
                    if not (0 <= opp_lg_i < len(league_sds)):
                        return False
                    if h_p1_pfsp_pre_t is not None:
                        h_p1_root = h_p1_pfsp_pre_t[0, ext_pos_i - n_sp].detach().float().cpu().clone()
                    if pfsp_slot_z is not None:
                        z_p1_root = pfsp_slot_z[opp_sl_i].detach().float().cpu().clone()

                dst_buf.append(
                    SearchRoot(
                        snapshot=env.snapshot_env(ei),
                        h_p0=h_p0_pre[0, ei].detach().float().cpu().clone(),
                        hc_p0=hc_p0_pre[0, ei].detach().float().cpu().clone(),
                        h_p1=h_p1_root,
                        z_p0=(z_p0_v5[ei].detach().float().cpu().clone() if z_p0_v5 is not None else None),
                        round=int(env.snapshot_env_round(ei)),
                        map_id=mid_i,
                        trigger_reason=reason,
                        is_selfplay=is_sp_kind,
                        tick=int(env_ticks_v5[ei]),
                        z_p1=z_p1_root,
                        map_summary=(
                            map_summaries_gpu[mid_i].detach().float().cpu().clone()
                            if map_summaries_gpu is not None
                            else None
                        ),
                        opp_league_idx=opp_lg_i,
                        opp_slot_idx=opp_sl_i,
                    )
                )
                map_counts[mid_i] = map_counts.get(mid_i, 0) + 1
                if not is_sp_kind:
                    if search_pfsp_off_mask[ei]:
                        pfsp_off_cnt += 1
                    elif search_pfsp_l4_mask[ei]:
                        pfsp_l4_cnt += 1
                    else:
                        pfsp_other_cnt += 1
                return True

            if need_sp and search_trigger is not None:
                cap_sp = search_sp_target if is_search_upd else search_sp_win_cap
                if _try_collect(
                    trig=search_trigger,
                    mask_np=search_sp_mask,
                    dst_buf=search_sp_buf,
                    map_counts=search_sp_map_counts,
                    cap_now=cap_sp,
                    is_sp_kind=True,
                ):
                    search_sp_last_step = search_global_step
            if need_pf and search_pfsp_trigger is not None:
                cap_pf = search_pfsp_target if is_search_upd else search_pfsp_win_cap
                if relax_pfsp_quotas:
                    eff_pfsp_mask = search_pfsp_mask
                else:
                    eff_pfsp_mask = np.zeros((N_v5,), dtype=np.bool_)
                    if pfsp_off_cnt < off_cap_now:
                        eff_pfsp_mask |= search_pfsp_off_mask
                    if pfsp_l4_cnt < l4_cap_now:
                        eff_pfsp_mask |= search_pfsp_l4_mask
                    if pfsp_other_cnt < other_cap_now:
                        eff_pfsp_mask |= search_pfsp_mm_mask
                if _try_collect(
                    trig=search_pfsp_trigger,
                    mask_np=eff_pfsp_mask,
                    dst_buf=search_pfsp_buf,
                    map_counts=search_pfsp_map_counts,
                    cap_now=cap_pf,
                    is_sp_kind=False,
                ):
                    search_pfsp_last_step = search_global_step

        # ---- Rollout Phase (collect T awake decisions per learner; T_cap upper bound) ----
        with torch.no_grad():
            if use_cuda_graphs:
                assert cg_state is not None
                _B_learn = cg_state["B_learn"]
                _has_sp_only = cg_state["has_sp_only"]
                _h_learn = cg_state["h_learn"]
                _hc_learn = cg_state["hc_learn"]
                _h_sp_only = cg_state["h_sp_only"]
                _h_pfsp = cg_state["h_pfsp"]
                _g_obs0_raw = cg_state["g_obs0_raw"]
                _g_tm0 = cg_state["g_tm0"]
                _g_pm0 = cg_state["g_pm0"]
                _g_pb0 = cg_state["g_pb0"]
                _g_mi0 = cg_state["g_mi0"]
                _g_aw0_u8 = cg_state["g_aw0_u8"]
                _g_eplk_v5 = cg_state["g_eplk_v5"]
                _eplk_v5_pin = cg_state["eplk_v5_pin"]
                _eplk_v5_np = cg_state["eplk_v5_np"]
                _g_obs0_v4_raw = cg_state["g_obs0_v4_raw"]
                _g_tm0_v4 = cg_state["g_tm0_v4"]
                _g_pm0_v4 = cg_state["g_pm0_v4"]
                _g_pb0_v4 = cg_state["g_pb0_v4"]
                _g_mi0_v4 = cg_state["g_mi0_v4"]
                _g_aw0_v4_u8 = cg_state["g_aw0_v4_u8"]
                _g_obs1_v4_raw = cg_state["g_obs1_v4_raw"]
                _g_v4_tm1 = cg_state["g_v4_tm1"]
                _g_v4_opp = cg_state["g_v4_opp"]
                _v4_opp_pin = cg_state["v4_opp_pin"]
                _v4_opp_pin_np = cg_state["v4_opp_pin_np"]
                _g_eplk_v4 = cg_state["g_eplk_v4"]
                _eplk_v4_pin = cg_state["eplk_v4_pin"]
                _eplk_v4_np = cg_state["eplk_v4_np"]
                _v4_fine_batcher = cg_state["v4_fine_batcher"]
                _v4_pl_loc_pin = cg_state["v4_pl_loc_pin"]
                _v4_pl_loc_np = cg_state["v4_pl_loc_np"]
                _v4_slots_pin = cg_state["v4_slots_pin"]
                _v4_slots_np = cg_state["v4_slots_np"]
                _v4_cb_pin = cg_state["v4_cb_pin"]
                _v4_cb_pin_np = cg_state["v4_cb_pin_np"]
                _v4_cact_pin = cg_state["v4_cact_pin"]
                _v4_cact_pin_np = cg_state["v4_cact_pin_np"]
                _v4_fb_pin = cg_state["v4_fb_pin"]
                _v4_fb_pin_np = cg_state["v4_fb_pin_np"]
                _v4_fact_pin = cg_state["v4_fact_pin"]
                _v4_fact_pin_np = cg_state["v4_fact_pin_np"]
                _g_obs1_comp = cg_state["g_obs1_comp"]
                _g_tm1 = cg_state["g_tm1"]
                _g_pm1 = cg_state["g_pm1"]
                _g_pb1 = cg_state["g_pb1"]
                _g_aw1_u8 = cg_state["g_aw1_u8"]
                _off_a1_learn = cg_state["off_a1_learn"]
                _off_at_sp_only = cg_state["off_at_sp_only"]
                _off_a1_sp_only = cg_state["off_a1_sp_only"]
                _off_at_pfsp = cg_state["off_at_pfsp"]
                _off_a1_pfsp = cg_state["off_a1_pfsp"]
                _off_at_v4 = cg_state["off_at_v4"]
                _g_act_pack = cg_state["g_act_pack"]
                _act_d2h_pin = cg_state["act_d2h_pin"]
                _act_d2h_np = cg_state["act_d2h_np"]
                _d2h_event = cg_state["d2h_event"]
                _rst_learn_pin = cg_state["rst_learn_pin"]
                _rst_learn_np = cg_state["rst_learn_np"]
                _g_rst_learn = cg_state["g_rst_learn"]
                _rst_sp_pin = cg_state["rst_sp_pin"]
                _rst_sp_np = cg_state["rst_sp_np"]
                _g_rst_sp = cg_state["g_rst_sp"]
                _rst_pfsp_pin = cg_state["rst_pfsp_pin"]
                _rst_pfsp_np = cg_state["rst_pfsp_np"]
                _g_rst_pfsp = cg_state["g_rst_pfsp"]
                _rst_v4_pin = cg_state["rst_v4_pin"]
                _rst_v4_np = cg_state["rst_v4_np"]
                _g_rst_v4 = cg_state["g_rst_v4"]
                _g_learn_obs_priv = cg_state["g_learn_obs_priv"]
                _g_learn_obs_act = cg_state["g_learn_obs_act"]
                _g_learn_tm = cg_state["g_learn_tm"]
                _g_learn_mi = cg_state["g_learn_mi"]
                _g_learn_t_logits = cg_state["g_learn_t_logits"]
                _h_anchor_cg = cg_state["h_anchor_cg"]
                _g_anchor_t_logits = cg_state["g_anchor_t_logits"]
                _g_anchor_raw_w1 = cg_state["g_anchor_raw_w1"]
                _g_anchor_p_logits = cg_state["g_anchor_p_logits"]
                _g_step_anchor = cg_state["g_step_anchor"]
                _g_learn_lp_t = cg_state["g_learn_lp_t"]
                _g_learn_lp_ptr = cg_state["g_learn_lp_ptr"]
                _g_learn_lp_p1 = cg_state["g_learn_lp_p1"]
                _g_learn_val = cg_state["g_learn_val"]
                _g_learn_ptr_bits = cg_state["g_learn_ptr_bits"]
                _g_learn_p12_bits = cg_state["g_learn_p12_bits"]
                _g_learn_p2_bits = cg_state["g_learn_p2_bits"]
                _g_learn_place_bits = cg_state["g_learn_place_bits"]
                _g_v4_h_out = cg_state["g_v4_h_out"]
                _g_v4_c_logits = cg_state["g_v4_c_logits"]
                _g_v4_c_sample = cg_state["g_v4_c_sample"]
                _g_v4_f_sample = cg_state["g_v4_f_sample"]
                _g_v4_pl_loc = cg_state["g_v4_pl_loc"]
                _g_v4_slots = cg_state["g_v4_slots"]
                _g_v4_cb = cg_state["g_v4_cb"]
                _g_v4_cact = cg_state["g_v4_cact"]
                _g_v4_fb = cg_state["g_v4_fb"]
                _g_v4_fact = cg_state["g_v4_fact"]
                _g_step_main = cg_state["g_step_main"]
                _zeros_a2_v5_p0 = cg_state["zeros_a2_v5_p0"]
                _zeros_a2_v5_p1 = cg_state["zeros_a2_v5_p1"]
                _zeros_a2_v4_p0 = cg_state["zeros_a2_v4_p0"]
                _at1_step_np = cg_state["at1_step_np"]
                _arg11_step_np = cg_state["arg11_step_np"]
                _ac1_v4_step_np = cg_state["ac1_v4_step_np"]
                _af1_v4_step_np = cg_state["af1_v4_step_np"]

                for t in range(T_cap):
                    # 1. CPU pre-step masks (RandLock + V4 spatial type masks) & async H2D from pinned buffers
                    if rand_lock_v5 is not None:
                        cur_r_v5 = _decode_v5_bf16_round(obs0_np)
                        n_lk_v5 = rand_lock_v5.apply_mask_inplace(
                            tm0_np,
                            cur_r_v5,
                            type_mask_p1=tm1_np if n_ext > 0 else None,
                            ext_indices=ext_p1_idx if n_ext > 0 else None,
                        )
                        upd_rlock_locked_sum += int(n_lk_v5)
                        upd_rlock_total_sum += int(N_v5)
                        if _g_eplk_v5 is not None and _eplk_v5_np is not None and _eplk_v5_pin is not None:
                            _eplk_v5_np[:, 0] = rand_lock_v5.ep_locked_feature(cur_r_v5)
                            _g_eplk_v5.copy_(_eplk_v5_pin, non_blocking=True)

                    _g_obs0_raw.copy_(obs0_pin, non_blocking=True)
                    _g_tm0.copy_(tm0_pin, non_blocking=True)
                    _g_pm0.copy_(pm0_pin, non_blocking=True)
                    _g_pb0.copy_(pb0_pin, non_blocking=True)
                    _g_mi0.copy_(mids_pin, non_blocking=True)
                    if not wait1_only:
                        _g_aw0_u8.copy_(aw0_pin, non_blocking=True)

                    if use_v4_sparring:
                        assert env_v4 is not None
                        lock_now_v4 = None
                        if rand_lock_v4 is not None:
                            cur_r_v4 = _decode_v5_bf16_round(obs0_v4_np)
                            lock_now_v4 = rand_lock_v4.is_locked_now(cur_r_v4)
                            n_lk_v4 = rand_lock_v4.apply_mask_inplace(tm0_v4_np, cur_r_v4)
                            upd_rlock_locked_sum += int(n_lk_v4)
                            upd_rlock_total_sum += int(N_v4)
                            if _g_eplk_v4 is not None and _eplk_v4_np is not None and _eplk_v4_pin is not None:
                                _eplk_v4_np[:, 0] = lock_now_v4.astype(np.float32)
                                _g_eplk_v4.copy_(_eplk_v4_pin, non_blocking=True)
                        env_v4.get_spatial_type_masks_into(1, v4_tm1_np)
                        if lock_now_v4 is not None and v4_rlock_act_idx.size > 0:
                            rows_v4_lk = np.flatnonzero(lock_now_v4)
                            if rows_v4_lk.size > 0:
                                v4_tm1_np[rows_v4_lk[:, None], v4_rlock_act_idx[None, :]] = False
                        _g_obs0_v4_raw.copy_(obs0_v4_pin, non_blocking=True)
                        _g_tm0_v4.copy_(tm0_v4_pin, non_blocking=True)
                        _g_pm0_v4.copy_(pm0_v4_pin, non_blocking=True)
                        _g_pb0_v4.copy_(pb0_v4_pin, non_blocking=True)
                        _g_mi0_v4.copy_(mids_v4_pin, non_blocking=True)
                        if not wait1_only:
                            _g_aw0_v4_u8.copy_(aw0_v4_pin, non_blocking=True)
                        _g_obs1_v4_raw.copy_(obs1_v4_pin, non_blocking=True)
                        _g_v4_tm1.copy_(v4_tm1_pin, non_blocking=True)

                    if n_ext > 0:
                        _g_obs1_comp.copy_(obs1_pin, non_blocking=True)
                        _g_tm1.copy_(tm1_pin, non_blocking=True)
                        _g_pm1.copy_(pm1_pin, non_blocking=True)
                        _g_pb1.copy_(pb1_pin, non_blocking=True)
                        if not wait1_only_p1:
                            _g_aw1_u8.copy_(aw1_pin, non_blocking=True)

                    need_search_sp_pre, need_search_pfsp_pre = _search_need_flags(t)
                    need_search_pre = need_search_sp_pre or need_search_pfsp_pre
                    if need_search_pre:
                        h_p0_v5_pre = _h_learn[:, :N_v5, :].clone()
                        hc_p0_v5_pre = _hc_learn[:, :N_v5, :].clone()
                        h_p1_sp_pre = (
                            (_h_learn[:, N:L, :] if dual_sp else _h_sp_only).clone()
                            if (need_search_sp_pre and n_sp > 0)
                            else None
                        )
                        h_p1_pfsp_pre = (
                            _h_pfsp.clone()
                            if (need_search_pfsp_pre and _h_pfsp is not None)
                            else None
                        )

                    # 2. Replay static CUDA Graphs (ALL learners + V4 pool + K_sim PFSP opponents, ZERO intermediate syncs!)
                    _g_step_main.replay()
                    if n_pfsp > 0:
                        if len(league_sds) == 0:
                            assert g_pfsp_fb is not None
                            g_pfsp_fb.replay()
                        elif g_pfsp_all is not None and all(m == g_pfsp_all_mode for m in slot_active_mode):
                            g_pfsp_all.replay()
                        else:
                            n_dec_pfsp = sum(1 for m in slot_active_mode if m == "decoupled_v1")
                            if n_dec_pfsp >= 2 and g_pfsp_dec_extract is not None:
                                g_pfsp_dec_extract.replay()
                                for s_i in range(k_sim):
                                    sm = slot_active_mode[s_i]
                                    if sm == "decoupled_v1" and g_pfsp_slot_batched[s_i] is not None:
                                        g_pfsp_slot_batched[s_i].replay()
                                    else:
                                        g_pfsp_slot[s_i][sm].replay()
                            else:
                                for s_i in range(k_sim):
                                    g_pfsp_slot[s_i][slot_active_mode[s_i]].replay()

                    # 3. Single async D2H of all actions + record event BEFORE GPU rollout buffer copies
                    #    so GPU buffer copies execute IN PARALLEL while CPU steps Rust!
                    _act_d2h_pin.copy_(_g_act_pack, non_blocking=True)
                    _d2h_event.record()

                    buf_obs[t].copy_(_g_learn_obs_priv)
                    if buf_z is not None and z_learner is not None and strat_z_mode == "mix":
                        buf_z[t].copy_(z_learner)
                    buf_tmask[t].copy_(_g_learn_tm)
                    buf_ptr_bits[t].copy_(_g_learn_ptr_bits)
                    if buf_p12_ptr_bits is not None:
                        buf_p12_ptr_bits[t].copy_(_g_learn_p12_bits)
                    if buf_p2_ptr_bits is not None:
                        buf_p2_ptr_bits[t].copy_(_g_learn_p2_bits)
                    buf_place_bits[t].copy_(_g_learn_place_bits)
                    buf_mids[t].copy_(_g_learn_mi)
                    buf_at[t].copy_(_g_act_pack[:L])
                    buf_arg1[t].copy_(_g_act_pack[_off_a1_learn : _off_a1_learn + L])
                    buf_lp_t[t].copy_(_g_learn_lp_t)
                    buf_lp_ptr[t].copy_(_g_learn_lp_ptr)
                    buf_lp_p1[t].copy_(_g_learn_lp_p1)
                    buf_val[t].copy_(_g_learn_val)
                    if cur_kl_anchor_coef > 0.0 and _g_step_anchor is not None and _g_anchor_t_logits is not None and buf_anchor_tlogits is not None:
                        _g_step_anchor.replay()
                        buf_anchor_tlogits[t].copy_(_g_anchor_t_logits)
                        if buf_anchor_raw_w1 is not None and _g_anchor_raw_w1 is not None:
                            buf_anchor_raw_w1[t].copy_(_g_anchor_raw_w1)
                        if buf_anchor_plogits is not None and _g_anchor_p_logits is not None:
                            buf_anchor_plogits[t].copy_(_g_anchor_p_logits)

                    # CPU bookkeeping while GPU finishes _d2h_event
                    if wait1_only:
                        buf_awake_in_cpu[t, :] = True
                        awake_tok_learner += L
                        is_last_step = (t == T - 1)
                        aw0_in_bool = None
                        aw0_v4_in_bool = None
                        aw1_in_sp_bool = None
                    else:
                        aw0_in_bool = aw0_np > 0
                        buf_awake_in_cpu[t, :N_v5] = aw0_in_bool
                        aw_t_cnt = int(aw0_in_bool.sum())
                        if use_v4_sparring:
                            aw0_v4_in_bool = aw0_v4_np > 0
                            buf_awake_in_cpu[t, N_v5:N] = aw0_v4_in_bool
                            aw_t_cnt += int(aw0_v4_in_bool.sum())
                        else:
                            aw0_v4_in_bool = None
                        if dual_sp and n_sp > 0:
                            aw1_in_sp_bool = aw1_np[:n_sp] > 0
                            buf_awake_in_cpu[t, N:L] = aw1_in_sp_bool
                            aw_t_cnt += int(aw1_in_sp_bool.sum())
                        else:
                            aw1_in_sp_bool = None
                        awake_tok_learner += aw_t_cnt
                        is_last_step = (awake_tok_learner >= target_awake_learner) or (t == T_cap - 1)

                    if fork_burnin > 0:
                        vg_all_b = burnin_rem <= 0
                        buf_vg_cpu[t] = vg_all_b
                        if wait1_only:
                            dec_all = burnin_rem > 0
                        else:
                            dec_all = buf_awake_in_cpu[t] & (burnin_rem > 0)
                        if dec_all.any():
                            burnin_rem[dec_all] -= 1

                    # Wait ONLY for the tiny action D2H (also guarantees Step 1's H2D DMAs completed!)
                    _d2h_event.synchronize()

                    if need_search_pre:
                        aw0_trig = aw0_in_bool if aw0_in_bool is not None else np.ones((N_v5,), dtype=np.bool_)
                        _harvest_roots_after_step(
                            step_t=t,
                            need_sp=need_search_sp_pre,
                            need_pf=need_search_pfsp_pre,
                            obs_act_v5=_g_learn_obs_act[:N_v5],
                            t_logits_v5=_g_learn_t_logits[:N_v5],
                            tm_v5=_g_learn_tm[:N_v5],
                            aw0_trig=aw0_trig,
                            h_p0_pre=h_p0_v5_pre,
                            hc_p0_pre=hc_p0_v5_pre,
                            h_p1_sp_pre_t=h_p1_sp_pre,
                            h_p1_pfsp_pre_t=h_p1_pfsp_pre,
                            z_p0_v5=z_learner,
                        )
                    search_global_step += 1

                    buf_at_cpu[t] = _act_d2h_np[:L]
                    at0_v5_np = _act_d2h_np[:N_v5]
                    arg10_v5_np = _act_d2h_np[_off_a1_learn : _off_a1_learn + N_v5]

                    if n_ext > 0:
                        if n_sp > 0:
                            if dual_sp:
                                _at1_step_np[:n_sp] = _act_d2h_np[N:L]
                                _arg11_step_np[:n_sp] = _act_d2h_np[_off_a1_learn + N : _off_a1_learn + L]
                            else:
                                _at1_step_np[:n_sp] = _act_d2h_np[_off_at_sp_only : _off_at_sp_only + n_sp]
                                _arg11_step_np[:n_sp] = _act_d2h_np[_off_a1_sp_only : _off_a1_sp_only + n_sp]
                        if n_pfsp > 0:
                            _at1_step_np[n_sp:n_ext] = _act_d2h_np[_off_at_pfsp : _off_at_pfsp + n_pfsp]
                            _arg11_step_np[n_sp:n_ext] = _act_d2h_np[_off_a1_pfsp : _off_a1_pfsp + n_pfsp]

                    # 4. Step V5 Rust environment IMMEDIATELY (100% overlapped with GPU rollout buffer copies!)
                    env.step_v5_into_bf16(
                        at0_v5_np, arg10_v5_np, _zeros_a2_v5_p0,
                        _at1_step_np, _arg11_step_np, _zeros_a2_v5_p1,
                        obs0_np, tm0_np, pm0_np,
                        rew_np, done_np, rnd_np, win_np, aw0_np, dt0_np,
                        place_mode=place_mode,
                        cand_bits_p0=cand0_np,
                        coarse_bits_p0=cb0_np,
                        obs_p1=obs1_np,
                        type_mask_p1=tm1_np,
                        ptr_mask_p1=pm1_np,
                        cand_bits_p1=cand1_np,
                        coarse_bits_p1=cb1_np,
                        awake_p1=aw1_np,
                        dt_p1=dt1_np,
                        map_ids=mids_np,
                        is_forked_out=is_forked_np if fork_enabled else None,
                        rew_p1=rew1_np,
                        force_wake=is_last_step,
                    )

                    buf_rew_cpu[t, :N_v5] = rew_np
                    buf_done_f32_cpu[t, :N_v5] = done_np
                    buf_dt_cpu[t, :N_v5] = dt0_np
                    env_ticks_v5 += dt0_np.astype(np.int64) * int(args.frame_skip)
                    d0_bool = done_np > 0.5
                    buf_done_cpu[t, :N_v5] = d0_bool
                    if dual_sp and n_sp > 0:
                        sp_e = ext_p1_idx[:n_sp]
                        d_sp = done_np[sp_e]
                        buf_rew_cpu[t, N:L] = rew1_np[:n_sp]
                        buf_done_f32_cpu[t, N:L] = d_sp
                        buf_dt_cpu[t, N:L] = dt1_np[:n_sp]
                        buf_done_cpu[t, N:L] = d_sp > 0.5

                    # 5. Fast CUDA-Graph V4 coarse & fine placement ONLY on active V4 placement envs + step env_v4
                    d_v4_bool = None
                    if use_v4_sparring:
                        at1_v4_np = _act_d2h_np[_off_at_v4 : _off_at_v4 + N_v4]
                        pl_loc = np.flatnonzero((at1_v4_np >= 1) & (at1_v4_np <= 3))
                        k_pl = int(pl_loc.size)
                        if k_pl > 0:
                            _ac1_v4_step_np.fill(0)
                            _af1_v4_step_np.fill(0)
                            _v4_pl_loc_np[:k_pl] = pl_loc
                            _v4_slots_np[:k_pl] = at1_v4_np[pl_loc] - 1
                            env_v4.get_spatial_coarse_bits_into(1, pl_loc, _v4_slots_np[:k_pl], _v4_cb_pin_np[:k_pl])
                            if _g_v4_c_sample is not None and _g_v4_f_sample is not None:
                                _g_v4_pl_loc[:k_pl].copy_(_v4_pl_loc_pin[:k_pl], non_blocking=True)
                                _g_v4_slots[:k_pl].copy_(_v4_slots_pin[:k_pl], non_blocking=True)
                                _g_v4_cb[:k_pl].copy_(_v4_cb_pin[:k_pl], non_blocking=True)
                                _g_v4_c_sample.replay()
                                _v4_cact_pin[:k_pl].copy_(_g_v4_cact[:k_pl], non_blocking=True)
                                torch.cuda.current_stream().synchronize()
                                c_act_np = _v4_cact_pin_np[:k_pl]
                                _ac1_v4_step_np[pl_loc] = c_act_np

                                env_v4.get_spatial_fine_bits_into(1, pl_loc, _v4_slots_np[:k_pl], c_act_np, _v4_fb_pin_np[:k_pl])
                                _g_v4_fb[:k_pl].copy_(_v4_fb_pin[:k_pl], non_blocking=True)
                                _g_v4_f_sample.replay()
                                _v4_fact_pin[:k_pl].copy_(_g_v4_fact[:k_pl], non_blocking=True)
                                torch.cuda.current_stream().synchronize()
                                _af1_v4_step_np[pl_loc] = _v4_fact_pin_np[:k_pl]
                            else:
                                pl_idx_g = _v4_pl_loc_pin[:k_pl].to(device, non_blocking=True)
                                slots_pl_g = _v4_slots_pin[:k_pl].to(device, non_blocking=True)
                                cb_g = _v4_cb_pin[:k_pl].to(device, non_blocking=True)
                                c_mask_pl = unpack_u64_bits_1200(cb_g, bit_masks_64)
                                c_act_g = _masked_sample_only(_g_v4_c_logits.index_select(0, pl_idx_g), c_mask_pl, greedy=False)
                                _v4_cact_pin[:k_pl].copy_(c_act_g, non_blocking=True)
                                torch.cuda.current_stream().synchronize()
                                c_act_np = _v4_cact_pin_np[:k_pl]
                                _ac1_v4_step_np[pl_loc] = c_act_np

                                env_v4.get_spatial_fine_bits_into(1, pl_loc, _v4_slots_np[:k_pl], c_act_np, _v4_fb_pin_np[:k_pl])
                                fb_g = _v4_fb_pin[:k_pl].to(device, non_blocking=True)
                                f_mask_pl = unpack_v4_fine_fn(fb_g, bit_masks_64)
                                m_pl_g = _g_v4_opp.index_select(0, pl_idx_g)
                                mids_pl_g = _g_mi0_v4.index_select(0, pl_idx_g)
                                h_pl_g = _g_v4_h_out.index_select(0, pl_idx_g)
                                f_logits_pl = _v4_fine_batcher.fine_logits(
                                    h_pl_g, m_pl_g, mids_pl_g, slots_pl_g, c_act_g, v4_env_opp[pl_loc]
                                )
                                f_act_g = _masked_sample_only(f_logits_pl, f_mask_pl, greedy=False)
                                _v4_fact_pin[:k_pl].copy_(f_act_g, non_blocking=True)
                                torch.cuda.current_stream().synchronize()
                                _af1_v4_step_np[pl_loc] = _v4_fact_pin_np[:k_pl]

                        at0_v4_np = _act_d2h_np[N_v5:N]
                        arg10_v4_np = _act_d2h_np[_off_a1_learn + N_v5 : _off_a1_learn + N]
                        env_v4.step_mixed_v4_v5_into_bf16(
                            True, False,
                            at0_v4_np, arg10_v4_np, _zeros_a2_v4_p0,
                            at1_v4_np, _ac1_v4_step_np, _af1_v4_step_np,
                            obs0_v4_np, tm0_v4_np, pm0_v4_np,
                            obs1_v4_np, tm1_v4_np, pm1_v4_np,
                            rew_v4_np, done_v4_np, rnd_v4_np, win_v4_np,
                            aw0_v4_np, aw1_v4_np,
                            place_mode=place_mode,
                            cand_bits_p0=cand0_v4_np,
                            cand_bits_p1=cand1_v4_np,
                            coarse_bits_p0=cb0_v4_np,
                            coarse_bits_p1=cb1_v4_np,
                            map_ids=mids_v4_np,
                            force_wake=is_last_step,
                        )
                        buf_rew_cpu[t, N_v5:N] = rew_v4_np
                        buf_done_f32_cpu[t, N_v5:N] = done_v4_np
                        buf_dt_cpu[t, N_v5:N] = 1.0
                        d_v4_bool = done_v4_np > 0.5
                        buf_done_cpu[t, N_v5:N] = d_v4_bool

                    # 6. Sync-free episode-done hidden state resets & stats
                    any_d0 = bool(d0_bool.any())
                    any_dv4 = bool(d_v4_bool.any()) if d_v4_bool is not None else False
                    if any_d0 or any_dv4:
                        _rst_learn_np.fill(False)
                        if any_d0:
                            _rst_learn_np[:N_v5] = d0_bool
                            if dual_sp and n_sp > 0:
                                _rst_learn_np[N:L] = d0_bool[ext_p1_idx[:n_sp]]
                        if any_dv4:
                            _rst_learn_np[N_v5:N] = d_v4_bool
                        _g_rst_learn.copy_(_rst_learn_pin, non_blocking=True)
                        _rst_l3 = _g_rst_learn.view(1, _B_learn, 1)
                        _h_learn.masked_fill_(_rst_l3, 0.0)
                        _hc_learn.masked_fill_(_rst_l3, 0.0)
                        if cur_kl_anchor_coef > 0.0 and _h_anchor_cg is not None:
                            _h_anchor_cg.masked_fill_(_rst_l3, 0.0)

                    if any_d0:
                        env_ticks_v5[d0_bool] = 0
                        if search_trigger is not None:
                            search_trigger.reset_done(d0_bool)
                        if search_pfsp_trigger is not None:
                            search_pfsp_trigger.reset_done(d0_bool)
                        if fork_burnin > 0:
                            fk_d = d0_bool & (is_forked_np > 0)
                            nf_d = d0_bool & (is_forked_np == 0)
                            burnin_rem[:N_v5][fk_d] = fork_burnin
                            burnin_rem[:N_v5][nf_d] = 0
                        if strat_z_mode == "mix" and z_learner is not None:
                            d_idx_np = np.flatnonzero(d0_bool)
                            d_idx_g = torch.from_numpy(d_idx_np).to(device)
                            z_learner.index_copy_(0, d_idx_g, sample_strategy_z_mix(int(d_idx_np.size), model.z_dim, device, amp_dtype))
                        for ei in np.flatnonzero(d0_bool):
                            wc = int(win_np[ei])
                            ep_rnds_w.append(int(rnd_np[ei]))
                            if wc > 0:
                                ep_wins_w.append(1.0)
                                total_ep_wins += 1
                            elif wc < 0:
                                ep_wins_w.append(0.0)
                                total_ep_losses += 1
                            else:
                                ep_wins_w.append(0.5)
                                total_ep_draws += 1
                        rnd_np[d0_bool] = 1

                        if n_ext > 0:
                            d_ext = d0_bool[ext_p1_idx]
                            if d_ext.any():
                                if _has_sp_only and d_ext[:n_sp].any():
                                    _rst_sp_np[:] = d_ext[:n_sp]
                                    _g_rst_sp.copy_(_rst_sp_pin, non_blocking=True)
                                    _h_sp_only.masked_fill_(_g_rst_sp.view(1, n_sp, 1), 0.0)
                                if dual_sp and n_sp > 0:
                                    d_sp_b = d_ext[:n_sp]
                                    if fork_burnin > 0 and d_sp_b.any():
                                        sp_fk = d_sp_b & (is_forked_np[ext_p1_idx[:n_sp]] > 0)
                                        sp_nf = d_sp_b & (is_forked_np[ext_p1_idx[:n_sp]] == 0)
                                        burnin_rem[N:L][sp_fk] = fork_burnin
                                        burnin_rem[N:L][sp_nf] = 0
                                    if strat_z_mode == "mix" and z_learner is not None and d_sp_b.any():
                                        dsp_idx = N + np.flatnonzero(d_sp_b)
                                        dsp_g = torch.from_numpy(dsp_idx).to(device)
                                        z_learner.index_copy_(0, dsp_g, sample_strategy_z_mix(int(dsp_idx.size), model.z_dim, device, amp_dtype))
                                if n_pfsp > 0:
                                    d_pf_b = d_ext[n_sp : n_sp + n_pfsp]
                                    if d_pf_b.any():
                                        _rst_pfsp_np[:] = d_pf_b
                                        _g_rst_pfsp.copy_(_rst_pfsp_pin, non_blocking=True)
                                        _h_pfsp.masked_fill_(_g_rst_pfsp.view(1, n_pfsp, 1), 0.0)
                                        for loc_i in np.flatnonzero(d_pf_b):
                                            ext_pos = n_sp + int(loc_i)
                                            ei = int(ext_p1_idx[ext_pos])
                                            sl = int(pfsp_env_slot[ext_pos])
                                            l_idx = slot_active_idx[sl]
                                            if 0 <= l_idx < len(league_games):
                                                wc = int(win_np[ei])
                                                sc_pf = 1.0 if wc > 0 else (0.5 if wc == 0 else 0.0)
                                                ep_mid = int(env_v5_ep_map_id[ei])
                                                is_l4_slot = (pfsp_long4_slots > 0) and (
                                                    pfsp_offside_slots <= sl < pfsp_offside_slots + pfsp_long4_slots
                                                )
                                                update_pfsp_episode_stats(
                                                    l_idx,
                                                    sc_pf,
                                                    ep_map_id=ep_mid,
                                                    ep_was_forked=bool(env_v5_ep_is_forked[ei]),
                                                    is_l4_slot=is_l4_slot,
                                                    offside_map_ids=offside_map_ids,
                                                    long4_map_ids=long4_map_ids,
                                                    pfsp_offside_track=pfsp_offside_track,
                                                    pfsp_offside_slots=pfsp_offside_slots,
                                                    pfsp_long4_slots=pfsp_long4_slots,
                                                    league_games=league_games,
                                                    league_wins=league_wins,
                                                    league_ema_wr=league_ema_wr,
                                                    league_games_r1=league_games_r1,
                                                    league_wins_r1=league_wins_r1,
                                                    league_games_fork=league_games_fork,
                                                    league_wins_fork=league_wins_fork,
                                                    league_offside_games=league_offside_games,
                                                    league_offside_ema_wr=league_offside_ema_wr,
                                                    league_long4_games=league_long4_games,
                                                    league_long4_ema_wr=league_long4_ema_wr,
                                                    league_non_offside_games=league_non_offside_games,
                                                    league_non_offside_ema_wr=league_non_offside_ema_wr,
                                                    league_long4_fork_skipped=league_long4_fork_skipped,
                                                    league_non_offside_fork_skipped=league_non_offside_fork_skipped,
                                                )
                        if fork_enabled:
                            env_v5_ep_is_forked[d0_bool] = (is_forked_np[d0_bool] > 0)
                        else:
                            env_v5_ep_is_forked[d0_bool] = False
                        env_v5_ep_map_id[d0_bool] = mids_np[d0_bool]
                        if rand_lock_v5 is not None:
                            rand_lock_v5.reset_episodes(np.flatnonzero(d0_bool), upd=upd - 1)
                            if hasattr(env, "set_rush_lock_per_env"):
                                env.set_rush_lock_per_env(
                                    rand_lock_v5.ep_locked,
                                    rand_lock_v5.unlock_round.astype(np.uint32),
                                )
                            else:
                                env.set_rush_lock_ep_locked(rand_lock_v5.ep_locked)

                    if any_dv4:
                        _rst_v4_np[:] = d_v4_bool
                        _g_rst_v4.copy_(_rst_v4_pin, non_blocking=True)
                        h_v4_p1.masked_fill_(_g_rst_v4.view(1, N_v4, 1), 0.0)

                        is_forked_v4_np.fill(0)
                        forked_v4_indices = []
                        M_v4 = len(v4_models)
                        done_v4_idx = np.flatnonzero(d_v4_bool)
                        for ei in done_v4_idx:
                            ei_i = int(ei)
                            wc = int(win_v4_np[ei_i])
                            ep_rnds_w.append(int(rnd_v4_np[ei_i]))
                            sc = 1.0 if wc > 0 else (0.5 if wc == 0 else 0.0)
                            ep_wins_w.append(sc)
                            if wc > 0:
                                total_ep_wins += 1
                            elif wc < 0:
                                total_ep_losses += 1
                            else:
                                total_ep_draws += 1
                            oi = int(v4_env_opp[ei_i])
                            v4_games[oi] += 1
                            v4_wins[oi] += sc
                            if v4_ep_is_forked[ei_i]:
                                v4_games_fork[oi] += 1
                                v4_wins_fork[oi] += sc
                            else:
                                v4_games_r1[oi] += 1
                                v4_wins_r1[oi] += sc
                            eff_a = max(v4_pfsp_ema_alpha, 1.0 / (float(v4_games[oi]) + 10.0))
                            v4_ema_wr[oi] = (1.0 - eff_a) * v4_ema_wr[oi] + eff_a * sc
                            probs_v4 = _compute_v4_pfsp_probs()
                            v4_env_opp[ei_i] = int(v4_pfsp_rng.choice(M_v4, p=probs_v4))

                            if fork_match_map and env_v4_map_slugs:
                                mid_v4_i = int(mids_v4_np[ei_i])
                                slug_v4_i = (
                                    env_v4_map_slugs[mid_v4_i]
                                    if 0 <= mid_v4_i < len(env_v4_map_slugs)
                                    else ""
                                )
                                v4_cand_snaps = fork_snaps_by_slug.get(slug_v4_i, [])
                            else:
                                v4_cand_snaps = fork_snaps_list
                            if fork_enabled and cur_v4_fork_prob > 0.0 and v4_cand_snaps and (v4_fork_rng.random() < cur_v4_fork_prob):
                                fi = int(v4_fork_rng.integers(0, len(v4_cand_snaps)))
                                env_v4.restore_env(ei_i, v4_cand_snaps[fi])
                                is_forked_v4_np[ei_i] = 1
                                v4_ep_is_forked[ei_i] = True
                                aw0_v4_np[ei_i] = 1
                                aw1_v4_np[ei_i] = 1
                                forked_v4_indices.append(ei_i)
                            else:
                                v4_ep_is_forked[ei_i] = False

                        _v4_opp_pin_np[:] = v4_env_opp
                        _g_v4_opp.copy_(_v4_opp_pin, non_blocking=True)

                        if forked_v4_indices:
                            env_v4.extract_obs_v5_into_bf16(
                                obs0_v4_np, tm0_v4_np, pm0_v4_np,
                                place_mode=place_mode,
                                cand_bits_p0=cand0_v4_np,
                                coarse_bits_p0=cb0_v4_np,
                                obs_p1=obs1_v4_np,
                                type_mask_p1=tm1_v4_np,
                                ptr_mask_p1=pm1_v4_np,
                                cand_bits_p1=cand1_v4_np,
                                coarse_bits_p1=cb1_v4_np,
                                map_ids=mids_v4_np,
                                indices=np.asarray(forked_v4_indices, dtype=np.int64),
                            )

                        if fork_burnin > 0:
                            fk_v4 = d_v4_bool & (is_forked_v4_np > 0)
                            nf_v4 = d_v4_bool & (is_forked_v4_np == 0)
                            burnin_rem[N_v5:N][fk_v4] = fork_burnin
                            burnin_rem[N_v5:N][nf_v4] = 0

                        if strat_z_mode == "mix" and z_learner is not None:
                            dv4_g = torch.from_numpy(N_v5 + done_v4_idx).to(device)
                            z_learner.index_copy_(0, dv4_g, sample_strategy_z_mix(int(done_v4_idx.size), model.z_dim, device, amp_dtype))
                        if rand_lock_v4 is not None:
                            rand_lock_v4.reset_episodes(done_v4_idx, upd=upd - 1)

                    T_act = t + 1
                    if is_last_step:
                        break

                # Compute per-update action telemetry ONCE at end of rollout (exact parity with eager path!)
                aw_v5_m = buf_awake_in_cpu[:T_act, :N_v5]
                upd_aw_v5_tokens = int(aw_v5_m.sum())
                if use_v4_sparring:
                    aw_v4_m = buf_awake_in_cpu[:T_act, N_v5:N]
                    upd_aw_v4_tokens = int(aw_v4_m.sum())
                if dual_sp and n_sp > 0:
                    upd_aw_sp_tokens = int(buf_awake_in_cpu[:T_act, N:L].sum())
                aw_p0_all = buf_awake_in_cpu[:T_act, :N]
                upd_aw_tokens = upd_aw_v5_tokens + upd_aw_v4_tokens
                if upd_aw_tokens > 0:
                    upd_act_hist = np.bincount(buf_at_cpu[:T_act, :N][aw_p0_all], minlength=V5_NUM_TYPES)
            else:
                for t in range(T_cap):
                    if wait1_only:
                        aw0_in_bool = None
                        aw0_in_gpu = None
                    else:
                        aw0_in_bool = aw0_np > 0
                        aw0_in_gpu = aw0_pin.to(device, non_blocking=use_cuda) > 0
                    ep_lk_v5_g = None
                    if rand_lock_v5 is not None:
                        cur_r_v5 = _decode_v5_bf16_round(obs0_np)
                        n_lk_v5 = rand_lock_v5.apply_mask_inplace(
                            tm0_np,
                            cur_r_v5,
                            type_mask_p1=tm1_np if n_ext > 0 else None,
                            ext_indices=ext_p1_idx if n_ext > 0 else None,
                        )
                        upd_rlock_locked_sum += int(n_lk_v5)
                        upd_rlock_total_sum += int(N_v5)
                        if use_rand_lock_obs_flag:
                            ep_lk_v5_g = torch.from_numpy(rand_lock_v5.ep_locked_feature(cur_r_v5)).to(
                                device=device, dtype=amp_dtype, non_blocking=use_cuda
                            ).unsqueeze(1)
                    obs0_priv_raw_g = obs0_pin.to(device, dtype=amp_dtype, non_blocking=use_cuda)
                    obs0_priv_g = (
                        torch.cat((obs0_priv_raw_g, ep_lk_v5_g), dim=1)
                        if ep_lk_v5_g is not None
                        else obs0_priv_raw_g
                    )
                    obs0_act_g = apply_sim2real_obs_mask(obs0_priv_g, sim2real_mask)
                    tm0_g = tm0_pin.to(device, non_blocking=use_cuda)
                    if forbid_farm:
                        tm0_g[:, 4] = False
                        tm0_g[:, 21] = False
                    pm0_g = pm0_pin.to(device, non_blocking=use_cuda)
                    pb0_g = pb0_pin.to(device, non_blocking=use_cuda)
                    mi0_g = mids_pin.to(device, non_blocking=use_cuda)
                    z_p0_v5_g = z_learner[:N_v5] if z_learner is not None else None

                    # Snapshot pre-step hidden states if search root capture is active on this step
                    need_search_sp_pre, need_search_pfsp_pre = _search_need_flags(t)
                    need_search_pre = need_search_sp_pre or need_search_pfsp_pre
                    h_p0_v5_pre = h_p0[:, :N_v5, :].clone() if need_search_pre else h_p0[:, :N_v5, :]
                    hc_p0_v5_pre = hc_p0[:, :N_v5, :].clone() if need_search_pre else hc_p0[:, :N_v5, :]
                    h_p1_sp_pre_e = (
                        h_p1[:, :n_sp, :].clone()
                        if (need_search_sp_pre and n_sp > 0 and h_p1 is not None)
                        else None
                    )
                    h_p1_pfsp_pre_e = (
                        h_p1[:, n_sp : n_sp + n_pfsp, :].clone()
                        if (need_search_pfsp_pre and n_pfsp > 0 and h_p1 is not None)
                        else None
                    )

                    out0 = act_v5_batch(
                        model=pol_inf,
                        env=env,
                        player_idx=0,
                        env_indices_np=None,
                        obs_actor_gpu=obs0_act_g,
                        obs_priv_gpu=obs0_priv_g,
                        tmask_gpu=tm0_g,
                        pmask_gpu=pm0_g,
                        place_bits_gpu=pb0_g,
                        map_ids_gpu=mi0_g,
                        awake_mask_gpu=aw0_in_gpu,
                        awake_mask_cpu=aw0_in_bool,
                        h=h_p0_v5_pre,
                        hc=hc_p0_v5_pre,
                        bit_masks_64=bit_masks_64,
                        bit_masks_24=bit_masks_24,
                        bit_masks_16=bit_masks_16,
                        oracle_static_keys=pol_oracle_keys,
                        oracle_cand_xy=cand_xy_gpu,
                        static_map_grid=static_map_grid_inf,
                        z_gpu=z_p0_v5_g,
                        greedy=False,
                        compute_logp=True,
                        amp_dtype=amp_dtype,
                        type_explore_eps=(cur_type_explore_eps if type_explore_eps_enabled else None),
                        map_summaries=map_summaries_gpu,
                    )
                    h_p0[:, :N_v5, :].copy_(out0["h"])
                    hc_p0[:, :N_v5, :].copy_(out0["hc"])
                    if cur_kl_anchor_coef > 0.0 and anchor_model is not None and h_anchor_eager is not None and buf_anchor_tlogits is not None:
                        anc_ms_v5 = (
                            map_summaries_gpu.index_select(0, mi0_g)
                            if (anchor_model.map_summary_dim > 0 and map_summaries_gpu is not None)
                            else None
                        )
                        z_anc_v5 = (
                            z_p0_v5_g
                            if (anchor_model.z_dim == model.z_dim)
                            else (torch.zeros((N_v5, anchor_model.z_dim), dtype=amp_dtype, device=device) if anchor_model.z_dim > 0 else None)
                        )
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                            anc_tl_v5, anc_ho_v5, anc_hn_v5 = anchor_model.forward_actor_step(
                                obs0_act_g, h_anchor_eager[:, :N_v5, :], z=z_anc_v5, map_summary=anc_ms_v5, ptr_mask=pm0_g
                            )
                            if buf_anchor_plogits is not None:
                                anc_verb_v5 = (out0["at"] - V5_PTR_TYPE_START).clamp(0, 1)
                                anc_pl_v5 = anchor_model.tower_ptr_logits(anc_ho_v5, obs0_act_g, anc_verb_v5)
                                buf_anchor_plogits[t, :N_v5].copy_(anc_pl_v5.to(amp_dtype))
                        if aw0_in_gpu is None:
                            h_anchor_eager[:, :N_v5, :].copy_(anc_hn_v5)
                        else:
                            h_anchor_eager[:, :N_v5, :].copy_(
                                torch.where(aw0_in_gpu.view(1, N_v5, 1), anc_hn_v5, h_anchor_eager[:, :N_v5, :])
                            )
                        if kl_anchor_mask_subbrf_farm_p2:
                            anc_tl_v5, raw_w1_v5 = _project_eager_anchor_subbrf_p2(
                                anchor_model,
                                anc_tl_v5,
                                anc_ho_v5,
                                obs0_act_g,
                                obs0_priv_g,
                                tm0_g,
                                pm0_g[:, 1],
                                bit_masks_24,
                                use_cuda_amp=use_cuda,
                                amp_dtype=amp_dtype,
                                dead_ll_only=kl_anchor_dead_ll_only,
                            )
                            if buf_anchor_raw_w1 is not None:
                                buf_anchor_raw_w1[t, :N_v5].copy_(raw_w1_v5.to(amp_dtype))
                        buf_anchor_tlogits[t, :N_v5].copy_(anc_tl_v5.to(amp_dtype))

                    # Periodic search root collection on consequential ticks (from env_v5)
                    if need_search_pre:
                        aw0_trig = aw0_in_bool if aw0_in_bool is not None else np.ones((N_v5,), dtype=np.bool_)
                        _harvest_roots_after_step(
                            step_t=t,
                            need_sp=need_search_sp_pre,
                            need_pf=need_search_pfsp_pre,
                            obs_act_v5=obs0_act_g,
                            t_logits_v5=out0["t_logits"],
                            tm_v5=tm0_g,
                            aw0_trig=aw0_trig,
                            h_p0_pre=h_p0_v5_pre,
                            hc_p0_pre=hc_p0_v5_pre,
                            h_p1_sp_pre_t=h_p1_sp_pre_e,
                            h_p1_pfsp_pre_t=h_p1_pfsp_pre_e,
                            z_p0_v5=z_p0_v5_g,
                        )
                    search_global_step += 1

                    # Record burn-in validity BEFORE decrementing (env_v5 P0)
                    if fork_burnin > 0:
                        vg0_b = burnin_rem[:N_v5] <= 0
                        buf_vg_cpu[t, :N_v5] = vg0_b
                        dec0 = (burnin_rem[:N_v5] > 0) if aw0_in_bool is None else (aw0_in_bool & (burnin_rem[:N_v5] > 0))
                        if dec0.any():
                            burnin_rem[:N_v5][dec0] -= 1

                    # Store env_v5 P0 transitions in [0:N_v5]
                    buf_obs[t, :N_v5].copy_(obs0_priv_g)
                    if buf_z is not None and z_p0_v5_g is not None:
                        buf_z[t, :N_v5].copy_(z_p0_v5_g)
                    buf_tmask[t, :N_v5].copy_(tm0_g)
                    buf_ptr_bits[t, :N_v5].copy_(out0["ptr_bits_sel"])
                    if buf_p12_ptr_bits is not None:
                        buf_p12_ptr_bits[t, :N_v5].copy_(pm0_g[:, :2])
                    if buf_p2_ptr_bits is not None:
                        buf_p2_ptr_bits[t, :N_v5].copy_(pm0_g[:, 1])
                    buf_place_bits[t, :N_v5].copy_(out0["place_bits_sel"])
                    if buf_micro_bits is not None:
                        buf_micro_bits[t, :N_v5].copy_(out0["micro_bits_sel"])
                    buf_mids[t, :N_v5].copy_(mi0_g)
                    buf_at[t, :N_v5].copy_(out0["at"])
                    buf_at_cpu[t, :N_v5] = out0["at_np"]
                    buf_arg1[t, :N_v5].copy_(out0["arg1"])
                    buf_arg2[t, :N_v5].copy_(out0["arg2"])
                    buf_lp_t[t, :N_v5].copy_(out0["lp_t"])
                    buf_lp_ptr[t, :N_v5].copy_(out0["lp_ptr"])
                    buf_lp_p1[t, :N_v5].copy_(out0["lp_p1"])
                    buf_lp_p2[t, :N_v5].copy_(out0["lp_p2"])
                    buf_val[t, :N_v5].copy_(out0["val"])
                    if wait1_only:
                        buf_awake_in_cpu[t, :N_v5] = True
                        a_aw = out0["at_np"]
                        upd_act_hist += np.bincount(a_aw, minlength=V5_NUM_TYPES)
                        upd_aw_tokens += int(a_aw.size)
                        upd_aw_v5_tokens += int(a_aw.size)
                    else:
                        buf_awake_in_cpu[t, :N_v5] = aw0_in_bool
                        if aw0_in_bool.any():
                            a_aw = out0["at_np"][aw0_in_bool]
                            upd_act_hist += np.bincount(a_aw, minlength=V5_NUM_TYPES)
                            upd_aw_tokens += int(a_aw.size)
                            upd_aw_v5_tokens += int(a_aw.size)

                    # Optional Mixed V5-vs-V4 Sparring Env (P0 = V5 learner in [N_v5:N], P1 = frozen V4 pool)
                    out0_v4 = None
                    at1_v4_np = ac1_v4_np = af1_v4_np = None
                    aw0_v4_in_bool = None
                    if use_v4_sparring:
                        assert env_v4 is not None and h_v4_p1 is not None
                        if wait1_only:
                            aw0_v4_in_bool = None
                            aw0_v4_in_gpu = None
                        else:
                            aw0_v4_in_bool = aw0_v4_np > 0
                            aw0_v4_in_gpu = aw0_v4_pin.to(device, non_blocking=use_cuda) > 0
                        ep_lk_v4_g = None
                        lock_now_v4 = None
                        if rand_lock_v4 is not None:
                            cur_r_v4 = _decode_v5_bf16_round(obs0_v4_np)
                            lock_now_v4 = rand_lock_v4.is_locked_now(cur_r_v4)
                            n_lk_v4 = rand_lock_v4.apply_mask_inplace(tm0_v4_np, cur_r_v4)
                            upd_rlock_locked_sum += int(n_lk_v4)
                            upd_rlock_total_sum += int(N_v4)
                            if use_rand_lock_obs_flag:
                                ep_lk_v4_g = torch.from_numpy(lock_now_v4.astype(np.float32)).to(
                                    device=device, dtype=amp_dtype, non_blocking=use_cuda
                                ).unsqueeze(1)
                        obs0_v4_priv_raw_g = obs0_v4_pin.to(device, dtype=amp_dtype, non_blocking=use_cuda)
                        obs0_v4_priv_g = (
                            torch.cat((obs0_v4_priv_raw_g, ep_lk_v4_g), dim=1)
                            if ep_lk_v4_g is not None
                            else obs0_v4_priv_raw_g
                        )
                        obs0_v4_act_g = apply_sim2real_obs_mask(obs0_v4_priv_g, sim2real_mask)
                        tm0_v4_g = tm0_v4_pin.to(device, non_blocking=use_cuda)
                        if forbid_farm:
                            tm0_v4_g[:, 4] = False
                            tm0_v4_g[:, 21] = False
                        pm0_v4_g = pm0_v4_pin.to(device, non_blocking=use_cuda)
                        pb0_v4_g = pb0_v4_pin.to(device, non_blocking=use_cuda)
                        mi0_v4_g = mids_v4_pin.to(device, non_blocking=use_cuda)
                        z_p0_v4_g = z_learner[N_v5:N] if z_learner is not None else None

                        out0_v4 = act_v5_batch(
                            model=pol_inf,
                            env=env_v4,
                            player_idx=0,
                            env_indices_np=None,
                            obs_actor_gpu=obs0_v4_act_g,
                            obs_priv_gpu=obs0_v4_priv_g,
                            tmask_gpu=tm0_v4_g,
                            pmask_gpu=pm0_v4_g,
                            place_bits_gpu=pb0_v4_g,
                            map_ids_gpu=mi0_v4_g,
                            awake_mask_gpu=aw0_v4_in_gpu,
                            awake_mask_cpu=aw0_v4_in_bool,
                            h=h_p0[:, N_v5:N, :],
                            hc=hc_p0[:, N_v5:N, :],
                            bit_masks_64=bit_masks_64,
                            bit_masks_24=bit_masks_24,
                            bit_masks_16=bit_masks_16,
                            oracle_static_keys=pol_oracle_keys,
                            oracle_cand_xy=cand_xy_gpu,
                            static_map_grid=static_map_grid_inf,
                            z_gpu=z_p0_v4_g,
                            greedy=False,
                            compute_logp=True,
                            amp_dtype=amp_dtype,
                            type_explore_eps=(cur_type_explore_eps if type_explore_eps_enabled else None),
                            map_summaries=map_summaries_gpu,
                        )
                        h_p0[:, N_v5:N, :].copy_(out0_v4["h"])
                        hc_p0[:, N_v5:N, :].copy_(out0_v4["hc"])
                        if cur_kl_anchor_coef > 0.0 and anchor_model is not None and h_anchor_eager is not None and buf_anchor_tlogits is not None:
                            anc_ms_v4 = (
                                map_summaries_gpu.index_select(0, mi0_v4_g)
                                if (anchor_model.map_summary_dim > 0 and map_summaries_gpu is not None)
                                else None
                            )
                            z_anc_v4 = (
                                z_p0_v4_g
                                if (anchor_model.z_dim == model.z_dim)
                                else (torch.zeros((N_v4, anchor_model.z_dim), dtype=amp_dtype, device=device) if anchor_model.z_dim > 0 else None)
                            )
                            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                                anc_tl_v4, anc_ho_v4, anc_hn_v4 = anchor_model.forward_actor_step(
                                    obs0_v4_act_g, h_anchor_eager[:, N_v5:N, :], z=z_anc_v4, map_summary=anc_ms_v4, ptr_mask=pm0_v4_g
                                )
                                if buf_anchor_plogits is not None:
                                    anc_verb_v4 = (out0_v4["at"] - V5_PTR_TYPE_START).clamp(0, 1)
                                    anc_pl_v4 = anchor_model.tower_ptr_logits(anc_ho_v4, obs0_v4_act_g, anc_verb_v4)
                                    buf_anchor_plogits[t, N_v5:N].copy_(anc_pl_v4.to(amp_dtype))
                            if aw0_v4_in_gpu is None:
                                h_anchor_eager[:, N_v5:N, :].copy_(anc_hn_v4)
                            else:
                                h_anchor_eager[:, N_v5:N, :].copy_(
                                    torch.where(aw0_v4_in_gpu.view(1, N_v4, 1), anc_hn_v4, h_anchor_eager[:, N_v5:N, :])
                                )
                            if kl_anchor_mask_subbrf_farm_p2:
                                anc_tl_v4, raw_w1_v4 = _project_eager_anchor_subbrf_p2(
                                    anchor_model,
                                    anc_tl_v4,
                                    anc_ho_v4,
                                    obs0_v4_act_g,
                                    obs0_v4_priv_g,
                                    tm0_v4_g,
                                    pm0_v4_g[:, 1],
                                    bit_masks_24,
                                    use_cuda_amp=use_cuda,
                                    amp_dtype=amp_dtype,
                                    dead_ll_only=kl_anchor_dead_ll_only,
                                )
                                if buf_anchor_raw_w1 is not None:
                                    buf_anchor_raw_w1[t, N_v5:N].copy_(raw_w1_v4.to(amp_dtype))
                            buf_anchor_tlogits[t, N_v5:N].copy_(anc_tl_v4.to(amp_dtype))

                        if fork_burnin > 0:
                            vg_v4_b = burnin_rem[N_v5:N] <= 0
                            buf_vg_cpu[t, N_v5:N] = vg_v4_b
                            dec_v4 = (burnin_rem[N_v5:N] > 0) if aw0_v4_in_bool is None else (aw0_v4_in_bool & (burnin_rem[N_v5:N] > 0))
                            if dec_v4.any():
                                burnin_rem[N_v5:N][dec_v4] -= 1

                        buf_obs[t, N_v5:N].copy_(obs0_v4_priv_g)
                        if buf_z is not None and z_p0_v4_g is not None:
                            buf_z[t, N_v5:N].copy_(z_p0_v4_g)
                        buf_tmask[t, N_v5:N].copy_(tm0_v4_g)
                        buf_ptr_bits[t, N_v5:N].copy_(out0_v4["ptr_bits_sel"])
                        if buf_p12_ptr_bits is not None:
                            buf_p12_ptr_bits[t, N_v5:N].copy_(pm0_v4_g[:, :2])
                        if buf_p2_ptr_bits is not None:
                            buf_p2_ptr_bits[t, N_v5:N].copy_(pm0_v4_g[:, 1])
                        buf_place_bits[t, N_v5:N].copy_(out0_v4["place_bits_sel"])
                        if buf_micro_bits is not None:
                            buf_micro_bits[t, N_v5:N].copy_(out0_v4["micro_bits_sel"])
                        buf_mids[t, N_v5:N].copy_(mi0_v4_g)
                        buf_at[t, N_v5:N].copy_(out0_v4["at"])
                        buf_at_cpu[t, N_v5:N] = out0_v4["at_np"]
                        buf_arg1[t, N_v5:N].copy_(out0_v4["arg1"])
                        buf_arg2[t, N_v5:N].copy_(out0_v4["arg2"])
                        buf_lp_t[t, N_v5:N].copy_(out0_v4["lp_t"])
                        buf_lp_ptr[t, N_v5:N].copy_(out0_v4["lp_ptr"])
                        buf_lp_p1[t, N_v5:N].copy_(out0_v4["lp_p1"])
                        buf_lp_p2[t, N_v5:N].copy_(out0_v4["lp_p2"])
                        buf_val[t, N_v5:N].copy_(out0_v4["val"])
                        if wait1_only:
                            buf_awake_in_cpu[t, N_v5:N] = True
                            a_aw_v4 = out0_v4["at_np"]
                            upd_act_hist += np.bincount(a_aw_v4, minlength=V5_NUM_TYPES)
                            upd_aw_tokens += int(a_aw_v4.size)
                            upd_aw_v4_tokens += int(a_aw_v4.size)
                        else:
                            buf_awake_in_cpu[t, N_v5:N] = aw0_v4_in_bool
                            if aw0_v4_in_bool.any():
                                a_aw_v4 = out0_v4["at_np"][aw0_v4_in_bool]
                                upd_act_hist += np.bincount(a_aw_v4, minlength=V5_NUM_TYPES)
                                upd_aw_tokens += int(a_aw_v4.size)
                                upd_aw_v4_tokens += int(a_aw_v4.size)

                        # Frozen V4 P1 actions across the V4 sparring pool
                        env_v4.get_spatial_type_masks_into(1, v4_tm1_np)
                        if lock_now_v4 is not None and v4_rlock_act_idx.size > 0:
                            rows_v4_lk = np.flatnonzero(lock_now_v4)
                            if rows_v4_lk.size > 0:
                                v4_tm1_np[rows_v4_lk[:, None], v4_rlock_act_idx[None, :]] = False
                        obs1_v4_priv_g = obs1_v4_pin.to(device, dtype=amp_dtype, non_blocking=use_cuda)
                        v4_tm1_g = v4_tm1_pin.to(device, non_blocking=use_cuda)
                        at1_v4_np, ac1_v4_np, af1_v4_np = _act_v4_pool_batch(
                            v4_models=v4_models,
                            v4_k_tables=v4_k_tables,
                            v4_sim2real_flags=v4_sim2real_flags,
                            v4_env_opp=v4_env_opp,
                            env_v4=env_v4,
                            obs1_v4_priv_gpu=obs1_v4_priv_g,
                            v4_tm1_gpu=v4_tm1_g,
                            mids_v4_gpu=mi0_v4_g,
                            h_v4_p1=h_v4_p1,
                            v4_s2r_mask=v4_s2r_mask,
                            bit_masks_64=bit_masks_64,
                            c_bits_scratch=v4_c_bits_scratch,
                            f_bits_scratch=v4_f_bits_scratch,
                            apply_v4_s2r_fn=apply_v4_s2r_fn,
                            unpack_v4_fine_fn=unpack_v4_fine_fn,
                            amp_dtype=amp_dtype,
                        )

                    # External P1 actions (Live Self-Play + 2-slot PFSP)
                    at1_np = arg11_np = arg21_np = None
                    aw1_in_sp_bool = None
                    if n_ext > 0:
                        at1_np = np.zeros((n_ext,), dtype=np.int64)
                        arg11_np = np.zeros((n_ext,), dtype=np.int64)
                        arg21_np = np.zeros((n_ext,), dtype=np.int64)

                        obs1_comp_g = obs1_pin.to(device, dtype=amp_dtype, non_blocking=use_cuda)
                        obs1_priv_base = reconstruct_v5_p1_from_compact(
                            obs0_priv_raw_g.index_select(0, ext_p1_idx_gpu),
                            obs1_comp_g,
                            v4_swap_cols,
                            tail_swap_cols,
                        )
                        obs1_priv_all = (
                            torch.cat((obs1_priv_base, ep_lk_v5_g.index_select(0, ext_p1_idx_gpu)), dim=1)
                            if ep_lk_v5_g is not None
                            else obs1_priv_base
                        )
                        obs1_act_all = apply_sim2real_obs_mask(obs1_priv_all, sim2real_mask)
                        tm1_all = tm1_pin.to(device, non_blocking=use_cuda)
                        pm1_all = pm1_pin.to(device, non_blocking=use_cuda)
                        pb1_all = pb1_pin.to(device, non_blocking=use_cuda)
                        mi1_all = mi0_g.index_select(0, ext_p1_idx_gpu)
                        if wait1_only_p1:
                            aw1_in_all_bool = None
                            aw1_in_all_gpu = None
                        else:
                            aw1_in_all_bool = aw1_np > 0
                            aw1_in_all_gpu = aw1_pin.to(device, non_blocking=use_cuda) > 0

                        # Self-play slice [0..n_sp)
                        if n_sp > 0:
                            aw1_in_sp_bool = None if wait1_only else aw1_in_all_bool[:n_sp]
                            tm1_sp = (
                                mask_selfplay_p1_tmask(tm1_all[:n_sp], forbid_farm=forbid_farm, wait1_only=wait1_only)
                                if (forbid_farm or wait1_only)
                                else tm1_all[:n_sp]
                            )
                            pm1_sp = pm1_all[:n_sp]
                            if forbid_subbrf_farm_p2 and (not forbid_subbrf_p1_rust):
                                tm1_sp, p2_sp_e, rp2_sp_e = apply_subbrf_farm_p2_mask_gpu(
                                    tm1_sp,
                                    pm1_sp[:, 1],
                                    pm1_sp[:, 13],
                                    obs1_priv_all[:n_sp],
                                    bit_masks_24=bit_masks_24,
                                )
                                pm1_sp = _replace_pm_p2_cols(pm1_sp, p2_sp_e, rp2_sp_e)
                            if dual_sp and z_learner is not None:
                                z_p1_sp = z_learner[N:L]
                            elif z_learner is not None:
                                z_p1_sp = z_learner.index_select(0, sp_env_t)
                            else:
                                z_p1_sp = None
                            out1_sp = act_v5_batch(
                                model=pol_inf,
                                env=env,
                                player_idx=1,
                                env_indices_np=ext_p1_idx[:n_sp],
                                obs_actor_gpu=obs1_act_all[:n_sp],
                                obs_priv_gpu=obs1_priv_all[:n_sp] if dual_sp else None,
                                tmask_gpu=tm1_sp,
                                pmask_gpu=pm1_sp,
                                place_bits_gpu=pb1_all[:n_sp],
                                map_ids_gpu=mi1_all[:n_sp],
                                awake_mask_gpu=None if wait1_only else aw1_in_all_gpu[:n_sp],
                                awake_mask_cpu=aw1_in_sp_bool,
                                h=h_p1[:, :n_sp, :],
                                hc=hc_p1_sp,
                                bit_masks_64=bit_masks_64,
                                bit_masks_24=bit_masks_24,
                                bit_masks_16=bit_masks_16,
                                oracle_static_keys=pol_oracle_keys,
                                oracle_cand_xy=cand_xy_gpu,
                                static_map_grid=static_map_grid_inf,
                                z_gpu=z_p1_sp,
                                greedy=False,
                                compute_logp=dual_sp,
                                amp_dtype=amp_dtype,
                                type_explore_eps=(cur_type_explore_eps if (dual_sp and type_explore_eps_enabled) else None),
                                map_summaries=map_summaries_gpu,
                            )
                            h_p1[:, :n_sp, :].copy_(out1_sp["h"])
                            if dual_sp:
                                if cur_kl_anchor_coef > 0.0 and anchor_model is not None and h_anchor_eager is not None and buf_anchor_tlogits is not None:
                                    anc_ms_sp = (
                                        map_summaries_gpu.index_select(0, mi1_all[:n_sp])
                                        if (anchor_model.map_summary_dim > 0 and map_summaries_gpu is not None)
                                        else None
                                    )
                                    z_anc_sp = (
                                        z_p1_sp
                                        if (anchor_model.z_dim == model.z_dim)
                                        else (torch.zeros((n_sp, anchor_model.z_dim), dtype=amp_dtype, device=device) if anchor_model.z_dim > 0 else None)
                                    )
                                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                                        anc_tl_sp, anc_ho_sp, anc_hn_sp = anchor_model.forward_actor_step(
                                            obs1_act_all[:n_sp], h_anchor_eager[:, N:L, :], z=z_anc_sp, map_summary=anc_ms_sp, ptr_mask=pm1_sp
                                        )
                                        if buf_anchor_plogits is not None:
                                            anc_verb_sp = (out1_sp["at"] - V5_PTR_TYPE_START).clamp(0, 1)
                                            anc_pl_sp = anchor_model.tower_ptr_logits(anc_ho_sp, obs1_act_all[:n_sp], anc_verb_sp)
                                            buf_anchor_plogits[t, N:L].copy_(anc_pl_sp.to(amp_dtype))
                                    aw1_sp_g = None if wait1_only else aw1_in_all_gpu[:n_sp]
                                    if aw1_sp_g is None:
                                        h_anchor_eager[:, N:L, :].copy_(anc_hn_sp)
                                    else:
                                        h_anchor_eager[:, N:L, :].copy_(
                                            torch.where(aw1_sp_g.view(1, n_sp, 1), anc_hn_sp, h_anchor_eager[:, N:L, :])
                                        )
                                    if kl_anchor_mask_subbrf_farm_p2:
                                        anc_tl_sp, raw_w1_sp = _project_eager_anchor_subbrf_p2(
                                            anchor_model,
                                            anc_tl_sp,
                                            anc_ho_sp,
                                            obs1_act_all[:n_sp],
                                            obs1_priv_all[:n_sp],
                                            tm1_sp,
                                            pm1_sp[:, 1],
                                            bit_masks_24,
                                            use_cuda_amp=use_cuda,
                                            amp_dtype=amp_dtype,
                                            dead_ll_only=kl_anchor_dead_ll_only,
                                        )
                                        if buf_anchor_raw_w1 is not None:
                                            buf_anchor_raw_w1[t, N:L].copy_(raw_w1_sp.to(amp_dtype))
                                    buf_anchor_tlogits[t, N:L].copy_(anc_tl_sp.to(amp_dtype))
                                hc_p1_sp = out1_sp["hc"]
                                if fork_burnin > 0:
                                    vg1_b = burnin_rem[N:L] <= 0
                                    buf_vg_cpu[t, N:L] = vg1_b
                                    dec1 = (burnin_rem[N:L] > 0) if aw1_in_sp_bool is None else (aw1_in_sp_bool & (burnin_rem[N:L] > 0))
                                    if dec1.any():
                                        burnin_rem[N:L][dec1] -= 1
                                buf_obs[t, N:L].copy_(obs1_priv_all[:n_sp])
                                if buf_z is not None and z_p1_sp is not None:
                                    buf_z[t, N:L].copy_(z_p1_sp)
                                buf_tmask[t, N:L].copy_(tm1_sp)
                                buf_ptr_bits[t, N:L].copy_(out1_sp["ptr_bits_sel"])
                                if buf_p12_ptr_bits is not None:
                                    buf_p12_ptr_bits[t, N:L].copy_(pm1_sp[:, :2])
                                if buf_p2_ptr_bits is not None:
                                    buf_p2_ptr_bits[t, N:L].copy_(pm1_sp[:, 1])
                                buf_place_bits[t, N:L].copy_(out1_sp["place_bits_sel"])
                                if buf_micro_bits is not None:
                                    buf_micro_bits[t, N:L].copy_(out1_sp["micro_bits_sel"])
                                buf_mids[t, N:L].copy_(mi1_all[:n_sp])
                                buf_at[t, N:L].copy_(out1_sp["at"])
                                buf_at_cpu[t, N:L] = out1_sp["at_np"]
                                buf_arg1[t, N:L].copy_(out1_sp["arg1"])
                                buf_arg2[t, N:L].copy_(out1_sp["arg2"])
                                buf_lp_t[t, N:L].copy_(out1_sp["lp_t"])
                                buf_lp_ptr[t, N:L].copy_(out1_sp["lp_ptr"])
                                buf_lp_p1[t, N:L].copy_(out1_sp["lp_p1"])
                                buf_lp_p2[t, N:L].copy_(out1_sp["lp_p2"])
                                buf_val[t, N:L].copy_(out1_sp["val"])
                                if wait1_only:
                                    buf_awake_in_cpu[t, N:L] = True
                                    upd_aw_sp_tokens += int(n_sp)
                                else:
                                    buf_awake_in_cpu[t, N:L] = aw1_in_sp_bool
                                    upd_aw_sp_tokens += int(aw1_in_sp_bool.sum())

                            at1_np[:n_sp] = out1_sp["at_np"]
                            arg11_np[:n_sp] = out1_sp["arg1_np"]
                            arg21_np[:n_sp] = out1_sp["arg2_np"]

                        # PFSP slice [n_sp..n_ext) — falls back to live pol_inf before first cycle snapshot exists
                        if n_pfsp > 0:
                            if len(league_sds) == 0:
                                tm_pf_fb = mask_selfplay_p1_tmask(
                                    tm1_all.index_select(0, pfsp_idx_t),
                                    forbid_farm=forbid_farm,
                                    wait1_only=wait1_only,
                                    inplace=True,
                                )
                                pm_pf_fb = pm1_all.index_select(0, pfsp_idx_t)
                                if forbid_subbrf_farm_p2 and (not forbid_subbrf_p1_rust):
                                    tm_pf_fb, p2_fb_e, rp2_fb_e = apply_subbrf_farm_p2_mask_gpu(
                                        tm_pf_fb,
                                        pm_pf_fb[:, 1],
                                        pm_pf_fb[:, 13],
                                        obs1_priv_all.index_select(0, pfsp_idx_t),
                                        bit_masks_24=bit_masks_24,
                                    )
                                    pm_pf_fb = _replace_pm_p2_cols(pm_pf_fb, p2_fb_e, rp2_fb_e)
                                out_opp = act_v5_batch(
                                    model=pol_inf,
                                    env=env,
                                    player_idx=1,
                                    env_indices_np=ext_p1_idx[pfsp_idx_np],
                                    obs_actor_gpu=obs1_act_all.index_select(0, pfsp_idx_t),
                                    obs_priv_gpu=None,
                                    tmask_gpu=tm_pf_fb,
                                    pmask_gpu=pm_pf_fb,
                                    place_bits_gpu=pb1_all.index_select(0, pfsp_idx_t),
                                    map_ids_gpu=mi1_all.index_select(0, pfsp_idx_t),
                                    awake_mask_gpu=None if wait1_only_p1 else aw1_in_all_gpu.index_select(0, pfsp_idx_t),
                                    awake_mask_cpu=None if wait1_only_p1 else aw1_in_all_bool[pfsp_idx_np],
                                    h=h_p1.index_select(1, pfsp_idx_t),
                                    hc=None,
                                    bit_masks_64=bit_masks_64,
                                    bit_masks_24=bit_masks_24,
                                    bit_masks_16=bit_masks_16,
                                    oracle_static_keys=pol_oracle_keys,
                                    oracle_cand_xy=cand_xy_gpu,
                                    static_map_grid=static_map_grid_inf,
                                    z_gpu=(make_strategy_z_tensor(strat_z_mode, int(pfsp_idx_np.size), pol_inf.z_dim, device, amp_dtype) if (strat_z_mode and strat_z_mode != "mix" and pol_inf.z_dim > 0) else None),
                                    greedy=False,
                                    compute_logp=False,
                                    amp_dtype=amp_dtype,
                                    map_summaries=map_summaries_gpu,
                                )
                                h_p1.index_copy_(1, pfsp_idx_t, out_opp["h"])
                                at1_np[pfsp_idx_np] = out_opp["at_np"]
                                arg11_np[pfsp_idx_np] = out_opp["arg1_np"]
                                arg21_np[pfsp_idx_np] = out_opp["arg2_np"]
                            else:
                                for s_i, (lo_s, hi_s) in enumerate(pfsp_slot_slices):
                                    s_mode = slot_active_mode[s_i]
                                    opp_m = opp_slots_by_mode[s_mode][s_i]
                                    if opp_m is None:
                                        continue
                                    g_lo = n_sp + lo_s
                                    g_hi = n_sp + hi_s
                                    n_s = hi_s - lo_s
                                    opp_li = slot_active_idx[s_i]
                                    opp_z_role = league_z_roles[opp_li] if (0 <= opp_li < len(league_z_roles)) else ""
                                    opp_ff = league_forbid_farm[opp_li] if (0 <= opp_li < len(league_forbid_farm)) else False
                                    opp_fsb = (
                                        league_forbid_subbrf_farm_p2[opp_li]
                                        if (0 <= opp_li < len(league_forbid_subbrf_farm_p2))
                                        else False
                                    )
                                    opp_dr = league_disable_reserve[opp_li] if (0 <= opp_li < len(league_disable_reserve)) else False
                                    opp_w1 = league_wait1_only[opp_li] if (0 <= opp_li < len(league_wait1_only)) else False
                                    tm_opp_sel = tm1_all[g_lo:g_hi].clone()
                                    if opp_ff:
                                        tm_opp_sel[:, 4] = False
                                        tm_opp_sel[:, 21] = False
                                    if opp_dr:
                                        tm_opp_sel[:, 18:24] = False
                                    if opp_w1:
                                        tm_opp_sel[:, 1:3] = False
                                    pm_opp_sel = pm1_all[g_lo:g_hi]
                                    if opp_fsb and (not forbid_subbrf_p1_rust):
                                        tm_opp_sel, p2_opp_e, rp2_opp_e = apply_subbrf_farm_p2_mask_gpu(
                                            tm_opp_sel,
                                            pm_opp_sel[:, 1],
                                            pm_opp_sel[:, 13],
                                            obs1_priv_all[g_lo:g_hi],
                                            bit_masks_24=bit_masks_24,
                                        )
                                        pm_opp_sel = _replace_pm_p2_cols(pm_opp_sel, p2_opp_e, rp2_opp_e)
                                    opp_z_g = (
                                        make_strategy_z_tensor(opp_z_role, n_s, opp_m.z_dim, device, amp_dtype)
                                        if (opp_z_role and opp_m.z_dim > 0)
                                        else None
                                    )
                                    out_opp = act_v5_batch(
                                        model=opp_m,
                                        env=env,
                                        player_idx=1,
                                        env_indices_np=ext_p1_idx[g_lo:g_hi],
                                        obs_actor_gpu=obs1_act_all[g_lo:g_hi],
                                        obs_priv_gpu=None,
                                        tmask_gpu=tm_opp_sel,
                                        pmask_gpu=pm_opp_sel,
                                        place_bits_gpu=pb1_all[g_lo:g_hi],
                                        map_ids_gpu=mi1_all[g_lo:g_hi],
                                        awake_mask_gpu=None if wait1_only_p1 else aw1_in_all_gpu[g_lo:g_hi],
                                        awake_mask_cpu=None if wait1_only_p1 else aw1_in_all_bool[g_lo:g_hi],
                                        h=h_p1[:, g_lo:g_hi, :],
                                        hc=None,
                                        bit_masks_64=bit_masks_64,
                                        bit_masks_24=bit_masks_24,
                                        bit_masks_16=bit_masks_16,
                                        oracle_static_keys=opp_static_keys_by_mode[s_mode][s_i],
                                        oracle_cand_xy=cand_xy_gpu,
                                        static_map_grid=static_map_grid_inf,
                                        z_gpu=opp_z_g,
                                        greedy=False,
                                        compute_logp=False,
                                        amp_dtype=amp_dtype,
                                        map_summaries=map_summaries_gpu,
                                    )
                                    h_p1[:, g_lo:g_hi, :].copy_(out_opp["h"])
                                    at1_np[g_lo:g_hi] = out_opp["at_np"]
                                    arg11_np[g_lo:g_hi] = out_opp["arg1_np"]
                                    arg21_np[g_lo:g_hi] = out_opp["arg2_np"]

                    # Determine whether this step closes the rollout (force_wake flushes any cross-boundary sleep!)
                    if wait1_only:
                        awake_tok_learner += L
                        is_last_step = (t == T - 1)
                    else:
                        aw_t_cnt = int(aw0_in_bool.sum()) if aw0_in_bool is not None else N_v5
                        if use_v4_sparring:
                            aw_t_cnt += int(aw0_v4_in_bool.sum()) if aw0_v4_in_bool is not None else N_v4
                        if dual_sp and n_sp > 0:
                            aw_t_cnt += int(aw1_in_sp_bool.sum()) if aw1_in_sp_bool is not None else n_sp
                        awake_tok_learner += aw_t_cnt
                        is_last_step = (awake_tok_learner >= target_awake_learner) or (t == T_cap - 1)

                    # Step V5 environment (force_wake on final rollout step flushes any cross-boundary sleep!)
                    if use_cuda:
                        # Ensure all async H2D DMAs from pinned P0/P1 obs/mask/rew buffers complete before Rust overwrites them.
                        torch.cuda.current_stream().synchronize()
                    env.step_v5_into_bf16(
                        out0["at_np"], out0["arg1_np"], out0["arg2_np"],
                        at1_np, arg11_np, arg21_np,
                        obs0_np, tm0_np, pm0_np,
                        rew_np, done_np, rnd_np, win_np, aw0_np, dt0_np,
                        place_mode=place_mode,
                        cand_bits_p0=cand0_np,
                        coarse_bits_p0=cb0_np,
                        obs_p1=obs1_np,
                        type_mask_p1=tm1_np,
                        ptr_mask_p1=pm1_np,
                        cand_bits_p1=cand1_np,
                        coarse_bits_p1=cb1_np,
                        awake_p1=aw1_np,
                        dt_p1=dt1_np,
                        map_ids=mids_np,
                        is_forked_out=is_forked_np if fork_enabled else None,
                        rew_p1=rew1_np,
                        force_wake=is_last_step,
                    )

                    # Store env_v5 P0 outcomes in [0:N_v5]
                    buf_rew_cpu[t, :N_v5] = rew_np
                    buf_done_f32_cpu[t, :N_v5] = done_np
                    buf_dt_cpu[t, :N_v5] = dt0_np
                    env_ticks_v5 += dt0_np.astype(np.int64) * int(args.frame_skip)
                    d0_bool = done_np > 0.5
                    buf_done_cpu[t, :N_v5] = d0_bool

                    if dual_sp and n_sp > 0:
                        sp_e = ext_p1_idx[:n_sp]
                        d_sp = done_np[sp_e]
                        buf_rew_cpu[t, N:L] = rew1_np[:n_sp]
                        buf_done_f32_cpu[t, N:L] = d_sp
                        buf_dt_cpu[t, N:L] = dt1_np[:n_sp]
                        buf_done_cpu[t, N:L] = d_sp > 0.5

                    # Reset env_v5 GRU states on done & track episode stats + burn-in + mix-z + PFSP whole-episode drain
                    if d0_bool.any():
                        env_ticks_v5[d0_bool] = 0
                        if search_trigger is not None:
                            search_trigger.reset_done(d0_bool)
                        if search_pfsp_trigger is not None:
                            search_pfsp_trigger.reset_done(d0_bool)
                        d0_gpu = torch.from_numpy(d0_bool).to(device, non_blocking=use_cuda)
                        h_p0[:, :N_v5, :][:, d0_gpu, :] = 0.0
                        hc_p0[:, :N_v5, :][:, d0_gpu, :] = 0.0
                        if cur_kl_anchor_coef > 0.0 and h_anchor_eager is not None:
                            h_anchor_eager[:, :N_v5, :][:, d0_gpu, :] = 0.0

                        # Set/clear burn-in counter for forked vs standard R1 resets
                        if fork_burnin > 0:
                            fk_d = d0_bool & (is_forked_np > 0)
                            nf_d = d0_bool & (is_forked_np == 0)
                            burnin_rem[:N_v5][fk_d] = fork_burnin
                            burnin_rem[:N_v5][nf_d] = 0

                        # Resample strategy z on episode reset when --strategy-z mix
                        if strat_z_mode == "mix" and z_learner is not None:
                            d_idx_np = np.flatnonzero(d0_bool)
                            d_idx_g = torch.from_numpy(d_idx_np).to(device, non_blocking=use_cuda)
                            z_learner.index_copy_(0, d_idx_g, sample_strategy_z_mix(int(d_idx_np.size), model.z_dim, device, amp_dtype))

                        for ei in np.flatnonzero(d0_bool):
                            wc = int(win_np[ei])
                            ep_rnds_w.append(int(rnd_np[ei]))
                            if wc > 0:
                                ep_wins_w.append(1.0)
                                total_ep_wins += 1
                            elif wc < 0:
                                ep_wins_w.append(0.0)
                                total_ep_losses += 1
                            else:
                                ep_wins_w.append(0.5)
                                total_ep_draws += 1
                        rnd_np[d0_bool] = 1

                        if n_ext > 0:
                            d_ext = d0_bool[ext_p1_idx]
                            if d_ext.any():
                                d_ext_g = torch.from_numpy(d_ext).to(device, non_blocking=use_cuda)
                                h_p1[:, d_ext_g, :] = 0.0
                                if dual_sp and hc_p1_sp is not None:
                                    d_sp_b = d_ext[:n_sp]
                                    d_sp_g = torch.from_numpy(d_sp_b).to(device, non_blocking=use_cuda)
                                    hc_p1_sp[:, d_sp_g, :] = 0.0
                                    if cur_kl_anchor_coef > 0.0 and h_anchor_eager is not None:
                                        h_anchor_eager[:, N:L, :][:, d_sp_g, :] = 0.0
                                    if fork_burnin > 0 and d_sp_b.any():
                                        sp_fk = d_sp_b & (is_forked_np[ext_p1_idx[:n_sp]] > 0)
                                        sp_nf = d_sp_b & (is_forked_np[ext_p1_idx[:n_sp]] == 0)
                                        burnin_rem[N:L][sp_fk] = fork_burnin
                                        burnin_rem[N:L][sp_nf] = 0
                                    if strat_z_mode == "mix" and z_learner is not None and d_sp_b.any():
                                        dsp_idx = N + np.flatnonzero(d_sp_b)
                                        dsp_g = torch.from_numpy(dsp_idx).to(device, non_blocking=use_cuda)
                                        z_learner.index_copy_(0, dsp_g, sample_strategy_z_mix(int(dsp_idx.size), model.z_dim, device, amp_dtype))
                                if n_pfsp > 0:
                                    for loc_i in np.flatnonzero(d_ext[n_sp : n_sp + n_pfsp]):
                                        ext_pos = n_sp + int(loc_i)
                                        ei = int(ext_p1_idx[ext_pos])
                                        sl = int(pfsp_env_slot[ext_pos])
                                        l_idx = slot_active_idx[sl]
                                        if 0 <= l_idx < len(league_games):
                                            wc = int(win_np[ei])
                                            sc_pf = 1.0 if wc > 0 else (0.5 if wc == 0 else 0.0)
                                            ep_mid = int(env_v5_ep_map_id[ei])
                                            is_l4_slot = (pfsp_long4_slots > 0) and (
                                                pfsp_offside_slots <= sl < pfsp_offside_slots + pfsp_long4_slots
                                            )
                                            update_pfsp_episode_stats(
                                                l_idx,
                                                sc_pf,
                                                ep_map_id=ep_mid,
                                                ep_was_forked=bool(env_v5_ep_is_forked[ei]),
                                                is_l4_slot=is_l4_slot,
                                                offside_map_ids=offside_map_ids,
                                                long4_map_ids=long4_map_ids,
                                                pfsp_offside_track=pfsp_offside_track,
                                                pfsp_offside_slots=pfsp_offside_slots,
                                                pfsp_long4_slots=pfsp_long4_slots,
                                                league_games=league_games,
                                                league_wins=league_wins,
                                                league_ema_wr=league_ema_wr,
                                                league_games_r1=league_games_r1,
                                                league_wins_r1=league_wins_r1,
                                                league_games_fork=league_games_fork,
                                                league_wins_fork=league_wins_fork,
                                                league_offside_games=league_offside_games,
                                                league_offside_ema_wr=league_offside_ema_wr,
                                                league_long4_games=league_long4_games,
                                                league_long4_ema_wr=league_long4_ema_wr,
                                                league_non_offside_games=league_non_offside_games,
                                                league_non_offside_ema_wr=league_non_offside_ema_wr,
                                                league_long4_fork_skipped=league_long4_fork_skipped,
                                                league_non_offside_fork_skipped=league_non_offside_fork_skipped,
                                            )
                        # Record whether the newly reset env_v5 episode started from a fork snapshot
                        if fork_enabled:
                            env_v5_ep_is_forked[d0_bool] = (is_forked_np[d0_bool] > 0)
                        else:
                            env_v5_ep_is_forked[d0_bool] = False
                        env_v5_ep_map_id[d0_bool] = mids_np[d0_bool]
                        # Resample RandLock per-episode state and sync Rust scripted-bot filter
                        if rand_lock_v5 is not None:
                            rand_lock_v5.reset_episodes(np.flatnonzero(d0_bool), upd=upd - 1)
                            if hasattr(env, "set_rush_lock_per_env"):
                                env.set_rush_lock_per_env(
                                    rand_lock_v5.ep_locked,
                                    rand_lock_v5.unlock_round.astype(np.uint32),
                                )
                            else:
                                env.set_rush_lock_ep_locked(rand_lock_v5.ep_locked)

                    # Step optional mixed V5-vs-V4 sparring env (1 macro frame per step -> exact dt=1.0 accumulated across sleep!)
                    if use_v4_sparring:
                        assert env_v4 is not None and out0_v4 is not None and h_v4_p1 is not None
                        env_v4.step_mixed_v4_v5_into_bf16(
                            True, False,
                            out0_v4["at_np"], out0_v4["arg1_np"], out0_v4["arg2_np"],
                            at1_v4_np, ac1_v4_np, af1_v4_np,
                            obs0_v4_np, tm0_v4_np, pm0_v4_np,
                            obs1_v4_np, tm1_v4_np, pm1_v4_np,
                            rew_v4_np, done_v4_np, rnd_v4_np, win_v4_np,
                            aw0_v4_np, aw1_v4_np,
                            place_mode=place_mode,
                            cand_bits_p0=cand0_v4_np,
                            cand_bits_p1=cand1_v4_np,
                            coarse_bits_p0=cb0_v4_np,
                            coarse_bits_p1=cb1_v4_np,
                            map_ids=mids_v4_np,
                            force_wake=is_last_step,
                        )
                        buf_rew_cpu[t, N_v5:N] = rew_v4_np
                        buf_done_f32_cpu[t, N_v5:N] = done_v4_np
                        buf_dt_cpu[t, N_v5:N] = 1.0
                        d_v4_bool = done_v4_np > 0.5
                        buf_done_cpu[t, N_v5:N] = d_v4_bool

                        if d_v4_bool.any():
                            d_v4_gpu = torch.from_numpy(d_v4_bool).to(device, non_blocking=use_cuda)
                            h_p0[:, N_v5:N, :][:, d_v4_gpu, :] = 0.0
                            hc_p0[:, N_v5:N, :][:, d_v4_gpu, :] = 0.0
                            h_v4_p1[:, d_v4_gpu, :] = 0.0
                            if cur_kl_anchor_coef > 0.0 and h_anchor_eager is not None:
                                h_anchor_eager[:, N_v5:N, :][:, d_v4_gpu, :] = 0.0

                            is_forked_v4_np.fill(0)
                            forked_v4_indices: List[int] = []
                            M_v4 = len(v4_models)
                            done_v4_idx = np.flatnonzero(d_v4_bool)
                            for ei in done_v4_idx:
                                ei_i = int(ei)
                                wc = int(win_v4_np[ei_i])
                                ep_rnds_w.append(int(rnd_v4_np[ei_i]))
                                sc = 1.0 if wc > 0 else (0.5 if wc == 0 else 0.0)
                                ep_wins_w.append(sc)
                                if wc > 0:
                                    total_ep_wins += 1
                                elif wc < 0:
                                    total_ep_losses += 1
                                else:
                                    total_ep_draws += 1

                                # EMA PFSP update (with R1 vs fork stratification) + whole-episode opponent resample
                                oi = int(v4_env_opp[ei_i])
                                v4_games[oi] += 1
                                v4_wins[oi] += sc
                                if v4_ep_is_forked[ei_i]:
                                    v4_games_fork[oi] += 1
                                    v4_wins_fork[oi] += sc
                                else:
                                    v4_games_r1[oi] += 1
                                    v4_wins_r1[oi] += sc
                                eff_a = max(v4_pfsp_ema_alpha, 1.0 / (float(v4_games[oi]) + 10.0))
                                v4_ema_wr[oi] = (1.0 - eff_a) * v4_ema_wr[oi] + eff_a * sc
                                probs_v4 = _compute_v4_pfsp_probs()
                                v4_env_opp[ei_i] = int(v4_pfsp_rng.choice(M_v4, p=probs_v4))

                                # Apply neural-only fork_prob cleanly on env_v4 episode resets
                                if fork_match_map and env_v4_map_slugs:
                                    mid_v4_i = int(mids_v4_np[ei_i])
                                    slug_v4_i = (
                                        env_v4_map_slugs[mid_v4_i]
                                        if 0 <= mid_v4_i < len(env_v4_map_slugs)
                                        else ""
                                    )
                                    v4_cand_snaps = fork_snaps_by_slug.get(slug_v4_i, [])
                                else:
                                    v4_cand_snaps = fork_snaps_list
                                if fork_enabled and cur_v4_fork_prob > 0.0 and v4_cand_snaps and (v4_fork_rng.random() < cur_v4_fork_prob):
                                    fi = int(v4_fork_rng.integers(0, len(v4_cand_snaps)))
                                    env_v4.restore_env(ei_i, v4_cand_snaps[fi])
                                    is_forked_v4_np[ei_i] = 1
                                    v4_ep_is_forked[ei_i] = True
                                    aw0_v4_np[ei_i] = 1
                                    aw1_v4_np[ei_i] = 1
                                    forked_v4_indices.append(ei_i)
                                else:
                                    v4_ep_is_forked[ei_i] = False

                            if forked_v4_indices:
                                env_v4.extract_obs_v5_into_bf16(
                                    obs0_v4_np, tm0_v4_np, pm0_v4_np,
                                    place_mode=place_mode,
                                    cand_bits_p0=cand0_v4_np,
                                    coarse_bits_p0=cb0_v4_np,
                                    obs_p1=obs1_v4_np,
                                    type_mask_p1=tm1_v4_np,
                                    ptr_mask_p1=pm1_v4_np,
                                    cand_bits_p1=cand1_v4_np,
                                    coarse_bits_p1=cb1_v4_np,
                                    map_ids=mids_v4_np,
                                    indices=np.asarray(forked_v4_indices, dtype=np.int64),
                                )

                            if fork_burnin > 0:
                                fk_v4 = d_v4_bool & (is_forked_v4_np > 0)
                                nf_v4 = d_v4_bool & (is_forked_v4_np == 0)
                                burnin_rem[N_v5:N][fk_v4] = fork_burnin
                                burnin_rem[N_v5:N][nf_v4] = 0

                            if strat_z_mode == "mix" and z_learner is not None:
                                dv4_g = torch.from_numpy(N_v5 + done_v4_idx).to(device, non_blocking=use_cuda)
                                z_learner.index_copy_(0, dv4_g, sample_strategy_z_mix(int(done_v4_idx.size), model.z_dim, device, amp_dtype))
                            if rand_lock_v4 is not None:
                                rand_lock_v4.reset_episodes(done_v4_idx, upd=upd - 1)

                    T_act = t + 1
                    if is_last_step:
                        break

            # Full Farm Upgrade Breakdown (exact transition-level counts on GPU, zero per-step overhead)
            upd_farm_upg = compute_rollout_farm_upgrade_breakdown(
                buf_obs[:T_act, :N],
                buf_at[:T_act, :N],
                buf_arg1[:T_act, :N],
                buf_awake_in_cpu[:T_act, :N],
            )

            # Bootstrap next_val at s_{T_act} using unmasked privileged critic (compact P1 recon!)
            hc_boot = cg_state["hc_learn"] if use_cuda_graphs else None
            obs0_T_raw = obs0_pin.to(device, dtype=amp_dtype, non_blocking=use_cuda)
            ms_T_v5 = (
                map_summaries_gpu.index_select(0, mids_pin.to(device, non_blocking=use_cuda))
                if (pol_inf.map_summary_dim > 0 and map_summaries_gpu is not None)
                else None
            )
            ep_lk_T_v5 = (
                torch.from_numpy(rand_lock_v5.ep_locked_feature(_decode_v5_bf16_round(obs0_np))).to(
                    device=device, dtype=amp_dtype, non_blocking=use_cuda
                ).unsqueeze(1)
                if (rand_lock_v5 is not None and use_rand_lock_obs_flag)
                else None
            )
            obs0_T = torch.cat((obs0_T_raw, ep_lk_T_v5), dim=1) if ep_lk_T_v5 is not None else obs0_T_raw
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                raw_nv0_v5, _ = pol_inf.forward_critic_step(
                    obs0_T,
                    (hc_boot[:, :N_v5, :] if hc_boot is not None else hc_p0[:, :N_v5, :]),
                    z=(z_learner[:N_v5] if z_learner is not None else None),
                    map_summary=ms_T_v5,
                )
                nv0_v5 = pol_inf.value_from_raw(raw_nv0_v5)
                if use_v4_sparring:
                    obs0_v4_T_raw = obs0_v4_pin.to(device, dtype=amp_dtype, non_blocking=use_cuda)
                    ms_T_v4 = (
                        map_summaries_gpu.index_select(0, mids_v4_pin.to(device, non_blocking=use_cuda))
                        if (pol_inf.map_summary_dim > 0 and map_summaries_gpu is not None)
                        else None
                    )
                    if rand_lock_v4 is not None and use_rand_lock_obs_flag:
                        ep_lk_T_v4 = torch.from_numpy(
                            rand_lock_v4.ep_locked_feature(_decode_v5_bf16_round(obs0_v4_np))
                        ).to(device=device, dtype=amp_dtype, non_blocking=use_cuda).unsqueeze(1)
                        obs0_v4_T = torch.cat((obs0_v4_T_raw, ep_lk_T_v4), dim=1)
                    else:
                        obs0_v4_T = obs0_v4_T_raw
                    raw_nv0_v4, _ = pol_inf.forward_critic_step(
                        obs0_v4_T,
                        (hc_boot[:, N_v5:N, :] if hc_boot is not None else hc_p0[:, N_v5:N, :]),
                        z=(z_learner[N_v5:N] if z_learner is not None else None),
                        map_summary=ms_T_v4,
                    )
                    nv0_v4 = pol_inf.value_from_raw(raw_nv0_v4)
                    nv0 = torch.cat((nv0_v5, nv0_v4), dim=0)
                else:
                    nv0 = nv0_v5
                if dual_sp and n_sp > 0 and (hc_boot is not None or hc_p1_sp is not None):
                    obs1_comp_T = obs1_pin[:n_sp].to(device, dtype=amp_dtype, non_blocking=use_cuda)
                    obs1_T_base = reconstruct_v5_p1_from_compact(
                        obs0_T_raw.index_select(0, sp_env_t),
                        obs1_comp_T,
                        v4_swap_cols,
                        tail_swap_cols,
                    )
                    obs1_T = (
                        torch.cat((obs1_T_base, ep_lk_T_v5.index_select(0, sp_env_t)), dim=1)
                        if ep_lk_T_v5 is not None
                        else obs1_T_base
                    )
                    ms_T_sp = ms_T_v5.index_select(0, sp_env_t) if ms_T_v5 is not None else None
                    raw_nv1, _ = pol_inf.forward_critic_step(
                        obs1_T,
                        (hc_boot[:, N:L, :] if hc_boot is not None else hc_p1_sp),
                        z=(z_learner[N:L] if z_learner is not None else None),
                        map_summary=ms_T_sp,
                    )
                    nv1 = pol_inf.value_from_raw(raw_nv1)
                    next_val = torch.cat((nv0, nv1), dim=0)
                else:
                    next_val = nv0

            # Fast exact float32 CPU Semi-MDP GAE (avoids ~6,600 sequential GPU kernel launches!)
            val_d2h_pin[:T_act].copy_(buf_val[:T_act], non_blocking=use_cuda)
            nv_d2h_pin.copy_(next_val, non_blocking=use_cuda)
            if use_cuda:
                torch.cuda.current_stream().synchronize()
            ret_np, adv_np = compute_semimdp_gae_bce_np(
                buf_rew_cpu[:T_act],
                buf_done_f32_cpu[:T_act],
                buf_awake_in_cpu[:T_act],
                buf_dt_cpu[:T_act],
                val_d2h_np[:T_act],
                nv_d2h_np,
                (buf_vg_cpu[:T_act] if fork_burnin > 0 else None),
                float(args.gamma),
                float(args.gae_lambda),
            )
            ret_h2d_np[:T_act] = ret_np
            adv_h2d_np[:T_act] = adv_np
            ret = ret_gpu_buf[:T_act]
            adv = adv_gpu_buf[:T_act]
            ret.copy_(ret_h2d_pin[:T_act], non_blocking=use_cuda)
            adv.copy_(adv_h2d_pin[:T_act], non_blocking=use_cuda)
            if fork_burnin > 0:
                vg_h2d_np[:T_act] = buf_vg_cpu[:T_act]
                buf_valid_grad[:T_act].copy_(vg_h2d_pin[:T_act], non_blocking=use_cuda)

            upd_awake_learner = int(buf_awake_in_cpu[:T_act].sum())
            upd_macro_frames = int(buf_dt_cpu[:T_act].sum(dtype=np.float64))
            upd_env_macro_frames = int(buf_dt_cpu[:T_act, :N].sum(dtype=np.float64))
            mean_rollout_game_s = (float(upd_macro_frames) / float(max(L, 1))) * (float(args.frame_skip) / tick_hz_v5)
            mean_dt_per_dec = float(upd_macro_frames) / float(max(upd_awake_learner, 1))

        # ---- Sync PPO Update Phase ----
        for pg in opt_actor.param_groups:
            pg["lr"] = cur_lr
        for pg in opt_critic.param_groups:
            pg["lr"] = cur_critic_lr

        obs_flat = buf_obs[:T_act].reshape(-1, model_obs_dim)
        z_flat = buf_z[:T_act].reshape(-1, model.z_dim) if buf_z is not None else None
        vg_flat = buf_valid_grad[:T_act].reshape(-1)
        tm_flat = buf_tmask[:T_act].reshape(-1, V5_NUM_TYPES)
        ptrb_flat = buf_ptr_bits[:T_act].reshape(-1)
        p12_flat = (
            buf_p12_ptr_bits[:T_act].reshape(-1, 2)
            if buf_p12_ptr_bits is not None
            else None
        )
        p2b_flat = (
            buf_p2_ptr_bits[:T_act].reshape(-1)
            if (cur_subbrf_beta > 0.0 and buf_p2_ptr_bits is not None)
            else None
        )
        plb_flat = buf_place_bits[:T_act].reshape(-1, place_bits_w)
        micb_flat = buf_micro_bits[:T_act].reshape(-1) if buf_micro_bits is not None else None
        mi_flat = buf_mids[:T_act].reshape(-1)
        at_flat = buf_at[:T_act].reshape(-1)
        a1_flat = buf_arg1[:T_act].reshape(-1)
        a2_flat = buf_arg2[:T_act].reshape(-1)
        lpt_flat = buf_lp_t[:T_act].reshape(-1)
        lpptr_flat = buf_lp_ptr[:T_act].reshape(-1)
        lpp1_flat = buf_lp_p1[:T_act].reshape(-1)
        lpp2_flat = buf_lp_p2[:T_act].reshape(-1)
        ret_flat = ret.reshape(-1)
        adv_flat = adv.reshape(-1)
        anc_tl_flat = (
            buf_anchor_tlogits[:T_act].reshape(-1, V5_NUM_TYPES)
            if (cur_kl_anchor_coef > 0.0 and buf_anchor_tlogits is not None)
            else None
        )
        anc_raw_w1_flat = (
            buf_anchor_raw_w1[:T_act].reshape(-1)
            if (cur_kl_anchor_coef > 0.0 and buf_anchor_raw_w1 is not None)
            else None
        )
        anc_pl_flat = (
            buf_anchor_plogits[:T_act].reshape(-1, NUM_TOWER_SLOTS)
            if (cur_kl_anchor_coef > 0.0 and kl_anchor_ptr_coef > 0.0 and buf_anchor_plogits is not None)
            else None
        )
        at_cpu_flat = buf_at_cpu[:T_act].reshape(-1)
        vg_cpu_flat = buf_vg_cpu[:T_act].reshape(-1)
        if wait1_only:
            buf_prev_done_cpu[0, :] = False
            if T_act > 1:
                buf_prev_done_cpu[1:T_act, :] = buf_done_cpu[: T_act - 1, :]

        model.train()
        m_pg_t = torch.zeros((), dtype=torch.float32, device=device)
        m_vf_t = torch.zeros((), dtype=torch.float32, device=device)
        m_ent_t_t = torch.zeros((), dtype=torch.float32, device=device)
        m_ent_ptr_t = torch.zeros((), dtype=torch.float32, device=device)
        m_ent_p1_t = torch.zeros((), dtype=torch.float32, device=device)
        m_ent_p2_t = torch.zeros((), dtype=torch.float32, device=device)
        m_kl_t = torch.zeros((), dtype=torch.float32, device=device)
        m_rkl_t = torch.zeros((), dtype=torch.float32, device=device)
        m_kla_t = torch.zeros((), dtype=torch.float32, device=device)
        m_kla_ptr_t = torch.zeros((), dtype=torch.float32, device=device)
        m_kla_ptr_mbs_t = torch.zeros((), dtype=torch.float32, device=device)
        m_subp2_t = torch.zeros((), dtype=torch.float32, device=device)
        m_subp2_mbs_t = torch.zeros((), dtype=torch.float32, device=device)
        n_mb_ran = 0
        stop_kl = False
        plan_h2d_ev = torch.cuda.Event() if use_cuda else None
        plan_h2d_pending = False

        for ep in range(int(args.ppo_epochs)):
            if stop_kl:
                break
            perm = np.random.permutation(L)
            ep_kl_sum = 0.0
            ep_kl_cnt = 0
            for mb in range(n_mbs):
                if plan_h2d_pending and plan_h2d_ev is not None:
                    plan_h2d_ev.synchronize()
                    plan_h2d_pending = False
                mb_idx = perm[mb * mb_envs : (mb + 1) * mb_envs].astype(np.int64)
                if wait1_only:
                    n_seg, n_init, max_len = btdb_env.build_packed_gru_plan_into(
                        buf_prev_done_cpu[:T_act], mb_idx, plan_flat_np, plan_bs_np, plan_isrc_np, plan_idst_np
                    )
                    total_tok = T_act * mb_envs
                else:
                    n_seg, n_init, max_len, total_tok = btdb_env.build_awake_packed_gru_plan_into(
                        buf_done_cpu[:T_act], buf_awake_in_cpu[:T_act], mb_idx, plan_flat_np, plan_bs_np, plan_isrc_np, plan_idst_np
                    )
                if n_seg == 0 or total_tok == 0:
                    continue

                f_src_np = plan_flat_np[:total_tok]
                f_idx = plan_flat_pin[:total_tok].to(device, non_blocking=use_cuda)
                bs_cpu = torch.from_numpy(plan_bs_np[:max_len].copy())
                isrc_t = plan_isrc_pin[:n_init].to(device, non_blocking=use_cuda) if n_init > 0 else None
                idst_t = plan_idst_pin[:n_init].to(device, non_blocking=use_cuda) if n_init > 0 else None
                if plan_h2d_ev is not None:
                    plan_h2d_ev.record()
                    plan_h2d_pending = True

                # Precompute pointer & placement token indices on CPU (ZERO torch.nonzero GPU syncs!)
                at_mb_cpu = at_cpu_flat[f_src_np]
                if fork_burnin > 0:
                    vg_mb_cpu = vg_cpu_flat[f_src_np]
                    n_vg = float(vg_mb_cpu.sum())
                    if n_vg < 0.5:
                        continue
                    ptr_loc_np = np.flatnonzero(
                        vg_mb_cpu & (at_mb_cpu >= V5_PTR_TYPE_START) & (at_mb_cpu < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES)
                    )
                    pl_loc_np = np.flatnonzero(vg_mb_cpu & (at_mb_cpu >= 3) & (at_mb_cpu <= 5))
                else:
                    n_vg = float(total_tok)
                    ptr_loc_np = np.flatnonzero(
                        (at_mb_cpu >= V5_PTR_TYPE_START) & (at_mb_cpu < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES)
                    )
                    pl_loc_np = np.flatnonzero((at_mb_cpu >= 3) & (at_mb_cpu <= 5))

                obs_p_priv = obs_flat.index_select(0, f_idx)
                z_p = z_flat.index_select(0, f_idx) if z_flat is not None else None
                ms_p = (
                    map_summaries_gpu.index_select(0, mi_flat.index_select(0, f_idx))
                    if (model.map_summary_dim > 0 and map_summaries_gpu is not None)
                    else None
                )
                vg_p = vg_flat.index_select(0, f_idx) if fork_burnin > 0 else None
                ret_p = ret_flat.index_select(0, f_idx)

                hc_in = torch.zeros((1, n_seg, model.gru_dim), dtype=amp_dtype, device=device)
                if isrc_t is not None and idst_t is not None:
                    hc_in[0].index_copy_(0, idst_t, hc0_init[0].index_select(0, isrc_t))

                if critic_only:
                    opt_critic.zero_grad(set_to_none=True)
                    raw_val = model.forward_critic_packed(
                        obs_p_priv if use_cuda else obs_p_priv.float(),
                        bs_cpu,
                        hc_in if use_cuda else hc_in.float(),
                        z_packed=(z_p if use_cuda else z_p.float()) if z_p is not None else None,
                        use_bf16=use_cuda,
                        map_summary=ms_p,
                    )
                    if vg_p is not None:
                        vf_per = F.binary_cross_entropy_with_logits(raw_val.float(), ret_p.clamp(0.0, 1.0), reduction="none")
                        vf_loss = (vf_per * vg_p).sum() / n_vg
                    else:
                        vf_loss = F.binary_cross_entropy_with_logits(raw_val.float(), ret_p.clamp(0.0, 1.0))
                    (float(args.vf_coef) * vf_loss).backward()
                    torch.nn.utils.clip_grad_norm_(critic_params, float(args.max_grad_norm))
                    opt_critic.step()
                    m_vf_t = m_vf_t + vf_loss.detach()
                    n_mb_ran += 1
                    continue

                h_in = torch.zeros((1, n_seg, model.gru_dim), dtype=amp_dtype, device=device)
                if isrc_t is not None and idst_t is not None:
                    h_in[0].index_copy_(0, idst_t, h0_init[0].index_select(0, isrc_t))

                if use_cuda:
                    obs_p_priv_in = obs_p_priv
                    obs_p_act = apply_sim2real_obs_mask(obs_p_priv_in, sim2real_mask)
                else:
                    obs_p_priv_in = obs_p_priv.float()
                    obs_p_act = apply_sim2real_obs_mask(obs_p_priv_in, sim2real_mask_f32)

                tm_p = tm_flat.index_select(0, f_idx)
                at_p = at_flat.index_select(0, f_idx)
                old_lpt_p = lpt_flat.index_select(0, f_idx)
                adv_p = adv_flat.index_select(0, f_idx)

                opt_actor.zero_grad(set_to_none=True)
                opt_critic.zero_grad(set_to_none=True)

                z_p_in = (z_p if use_cuda else z_p.float()) if z_p is not None else None
                # Opt #3: Shared single-pass dual actor+critic tower extraction per minibatch!
                if model.tower_encoder_mode == "decoupled_v1":
                    feats_priv_mb, feats_act_mb = extract_decoupled_tower_features_dual(
                        obs_p_priv_in,
                        obs_p_act,
                        model.farm_econ_luts,
                        sim2real=(sim2real_mask is not None),
                        precompute_sparse=True,
                    )
                else:
                    feats_priv_mb = None
                    feats_act_mb = None

                p12_p = p12_flat.index_select(0, f_idx) if p12_flat is not None else None
                t_logits, h_out = model.forward_actor_packed(
                    obs_p_act,
                    bs_cpu,
                    h_in if use_cuda else h_in.float(),
                    z_packed=z_p_in,
                    use_bf16=use_cuda,
                    map_summary=ms_p,
                    preextracted=feats_act_mb,
                    sparse=True,
                    ptr_mask=p12_p,
                )

                # Head 1: Action Type (51) — masked strictly by burn-in `vg_p` when enabled
                new_lp_t, ent_t = _masked_logp_and_ent(
                    t_logits,
                    tm_p,
                    at_p,
                    explore_eps=(cur_type_explore_eps if type_explore_eps_enabled else None),
                )
                log_r_t = (new_lp_t - old_lpt_p).clamp(-20.0, 20.0)
                ratio_t = log_r_t.exp()
                pg_t_per = torch.maximum(
                    -adv_p * ratio_t,
                    -adv_p * ratio_t.clamp(1.0 - float(args.clip_coef), 1.0 + float(args.clip_coef)),
                )
                if vg_p is not None:
                    approx_kl = (((ratio_t - 1.0) - log_r_t) * vg_p).sum() / n_vg
                    pg_t = (pg_t_per * vg_p).sum() / n_vg
                    ent_t_mean = (ent_t * vg_p).sum() / n_vg
                else:
                    approx_kl = ((ratio_t - 1.0) - log_r_t).mean()
                    pg_t = pg_t_per.mean()
                    ent_t_mean = ent_t.mean()

                pg_loss = pg_t
                ent_bonus = ent_t_mean

                # Optional symmetric Reverse-KL (log-barrier) floor over ALL legal action types (zero NaN via torch.where!)
                rev_kl_t_mean = None
                if cur_rev_kl_coef > 0.0:
                    lp_raw_t = F.log_softmax(t_logits.float().masked_fill(~tm_p, -1e9), dim=-1)
                    safe_lp_t = torch.where(tm_p, lp_raw_t, torch.zeros_like(lp_raw_t))
                    rev_kl_per = -(safe_lp_t.sum(dim=-1) / tm_p.sum(dim=-1).clamp_min(1.0))
                    if vg_p is not None:
                        rev_kl_t_mean = (rev_kl_per * vg_p).sum() / n_vg
                    else:
                        rev_kl_t_mean = rev_kl_per.mean()

                # Head 2: 24-Slot Tower Pointer (types 6..=19)
                kl_ptr_loss = None
                kl_ptr_has_act = None
                if ptr_loc_np.size > 0:
                    n_ptr_mb = int(ptr_loc_np.size)
                    ppo_ptr_loc_np[:n_ptr_mb] = ptr_loc_np
                    ptr_loc = ppo_ptr_loc_pin[:n_ptr_mb].to(device, non_blocking=use_cuda)
                    f_ptr = f_idx.index_select(0, ptr_loc)
                    at_ptr = at_p.index_select(0, ptr_loc)
                    verbs = at_ptr - V5_PTR_TYPE_START
                    a1_ptr = a1_flat.index_select(0, f_ptr)
                    old_lp_ptr = lpptr_flat.index_select(0, f_ptr)
                    adv_ptr = adv_p.index_select(0, ptr_loc)
                    p_mask = unpack_u32_bits_24(ptrb_flat.index_select(0, f_ptr), bit_masks_24)
                    pre_ptr_mb = (
                        index_select_own_tower_features(feats_act_mb, ptr_loc)
                        if feats_act_mb is not None
                        else None
                    )
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                        p_logits = model.tower_ptr_logits(
                            h_out.index_select(0, ptr_loc),
                            obs_p_act.index_select(0, ptr_loc),
                            verbs,
                            preextracted=pre_ptr_mb,
                        )
                    lp_ptr, ent_ptr = _masked_logp_and_ent(p_logits, p_mask, a1_ptr)
                    r_ptr = (lp_ptr - old_lp_ptr).clamp(-20.0, 20.0).exp()
                    pg_ptr = torch.maximum(
                        -adv_ptr * r_ptr,
                        -adv_ptr * r_ptr.clamp(1.0 - float(args.clip_coef), 1.0 + float(args.clip_coef)),
                    ).sum() / n_vg
                    pg_loss = pg_loss + pg_ptr
                    ent_bonus = ent_bonus + float(args.sub_ent_mult) * (ent_ptr.sum() / n_vg)
                    m_ent_ptr_t = m_ent_ptr_t + ent_ptr.detach().mean()
                    if cur_kl_anchor_coef > 0.0 and kl_anchor_ptr_coef > 0.0 and anc_pl_flat is not None:
                        anc_pl_ptr = anc_pl_flat.index_select(0, f_ptr)
                        obs_ptr_priv = obs_p_priv.index_select(0, ptr_loc)
                        vg_ptr = vg_p.index_select(0, ptr_loc) if vg_p is not None else None
                        kla_vg_ptr = build_kl_anchor_valid_mask(
                            obs_ptr_priv,
                            kl_anchor_max_round,
                            vg_ptr,
                        )
                        kl_ptr_loss, kl_ptr_has_act = compute_masked_ptr_kl_anchor(
                            p_logits,
                            anc_pl_ptr,
                            p_mask,
                            at_ptr,
                            reverse=kl_anchor_reverse,
                            valid_grad=kla_vg_ptr,
                            return_has_active=True,
                            obs=obs_ptr_priv,
                            mask_subbrf_farm_p2=kl_anchor_mask_subbrf_farm_p2,
                            dead_ll_only=kl_anchor_dead_ll_only,
                            farm_p1_bonus=kl_anchor_farm_p1_bonus,
                            max_round=kl_anchor_max_round,
                        )

                # Head 3 (+ Head 4): Placement (`oracle_ptr` OR `resunet_micro`)
                if pl_loc_np.size > 0:
                    n_pl_mb = int(pl_loc_np.size)
                    ppo_pl_loc_np[:n_pl_mb] = pl_loc_np
                    pl_loc = ppo_pl_loc_pin[:n_pl_mb].to(device, non_blocking=use_cuda)
                    f_pl = f_idx.index_select(0, pl_loc)
                    slots = at_p.index_select(0, pl_loc) - 3
                    mids_s = mi_flat.index_select(0, f_pl)
                    a1_pl = a1_flat.index_select(0, f_pl)
                    old_lpp1 = lpp1_flat.index_select(0, f_pl)
                    adv_pl = adv_p.index_select(0, pl_loc)
                    pb_s = plb_flat.index_select(0, f_pl)
                    h_pl = h_out.index_select(0, pl_loc)
                    obs_pl = obs_p_act.index_select(0, pl_loc)

                    # Per-tower conditional advantage baseline (compares spots against spots!)
                    oh_s = F.one_hot(slots.clamp(0, 2), num_classes=3).float()
                    cnt_s = oh_s.sum(dim=0)
                    mean_s = (adv_pl.unsqueeze(1) * oh_s).sum(dim=0) / cnt_s.clamp_min(1.0)
                    has_m = (cnt_s >= 2.0).float()
                    adv_pl_c = adv_pl - (mean_s * has_m)[slots.clamp(0, 2)]

                    if place_mode == "oracle_ptr":
                        cmask = unpack_u64_bits_128(pb_s, bit_masks_64)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                            o_static = model.encode_oracle_static_keys(cand_feats_gpu)
                            o_logits = model.oracle_place_logits(h_pl, obs_pl, slots, mids_s, o_static, cand_xy_gpu)
                        lp1, ent1 = _masked_logp_and_ent(o_logits, cmask, a1_pl)
                        r1 = (lp1 - old_lpp1).clamp(-20.0, 20.0).exp()
                        pg_p1 = torch.maximum(
                            -adv_pl_c * r1,
                            -adv_pl_c * r1.clamp(1.0 - float(args.clip_coef), 1.0 + float(args.clip_coef)),
                        ).sum() / n_vg
                        pg_loss = pg_loss + pg_p1
                        ent_bonus = ent_bonus + float(args.sub_ent_mult) * (ent1.sum() / n_vg)
                        m_ent_p1_t = m_ent_p1_t + ent1.detach().mean()
                    else:
                        a2_pl = a2_flat.index_select(0, f_pl)
                        old_lpp2 = lpp2_flat.index_select(0, f_pl)
                        cmask = unpack_u64_bits_1200(pb_s, bit_masks_64)
                        mmask = unpack_u16_bits_16(micb_flat.index_select(0, f_pl), bit_masks_16)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                            c_logits, u0, t_emb = model.resunet_coarse_forward(
                                h_pl, obs_pl, slots, mids_s,
                                static_map_grid_tr if use_cuda else static_map_grid_tr.float(),
                                cmask,
                            )
                            m_logits = model.resunet_micro_logits(u0, h_pl, t_emb, a1_pl)
                        lp1, ent1 = _masked_logp_and_ent(c_logits, cmask, a1_pl)
                        lp2, ent2 = _masked_logp_and_ent(m_logits, mmask, a2_pl)
                        r1 = (lp1 - old_lpp1).clamp(-20.0, 20.0).exp()
                        r2 = (lp2 - old_lpp2).clamp(-20.0, 20.0).exp()
                        pg_p1 = torch.maximum(
                            -adv_pl_c * r1,
                            -adv_pl_c * r1.clamp(1.0 - float(args.clip_coef), 1.0 + float(args.clip_coef)),
                        ).sum() / n_vg
                        pg_p2 = torch.maximum(
                            -adv_pl_c * r2,
                            -adv_pl_c * r2.clamp(1.0 - float(args.clip_coef), 1.0 + float(args.clip_coef)),
                        ).sum() / n_vg
                        pg_loss = pg_loss + pg_p1 + pg_p2
                        ent_bonus = ent_bonus + float(args.sub_ent_mult) * ((ent1.sum() + ent2.sum()) / n_vg)
                        m_ent_p1_t = m_ent_p1_t + ent1.detach().mean()
                        m_ent_p2_t = m_ent_p2_t + ent2.detach().mean()

                # Separate Privileged Critic Forward (unmasked obs_priv, BCE, burn-in masked)
                raw_val = model.forward_critic_packed(
                    obs_p_priv_in,
                    bs_cpu,
                    hc_in if use_cuda else hc_in.float(),
                    z_packed=z_p_in,
                    use_bf16=use_cuda,
                    map_summary=ms_p,
                    preextracted=feats_priv_mb,
                    sparse=True,
                )
                if vg_p is not None:
                    vf_per = F.binary_cross_entropy_with_logits(raw_val.float(), ret_p.clamp(0.0, 1.0), reduction="none")
                    vf_loss = (vf_per * vg_p).sum() / n_vg
                else:
                    vf_loss = F.binary_cross_entropy_with_logits(raw_val.float(), ret_p.clamp(0.0, 1.0))

                # Optional Annealed KL-to-Anchor over legal Head-1 action types (zero extra anchor forward in PPO MB!)
                kl_anchor_loss = None
                if cur_kl_anchor_coef > 0.0 and anc_tl_flat is not None:
                    anc_tl_p = anc_tl_flat.index_select(0, f_idx)
                    anc_raw_w1_p = anc_raw_w1_flat.index_select(0, f_idx) if anc_raw_w1_flat is not None else None
                    kla_vg_p = build_kl_anchor_valid_mask(obs_p_priv, kl_anchor_max_round, vg_p)
                    kl_anchor_loss = compute_masked_kl_anchor(
                        t_logits,
                        anc_tl_p,
                        tm_p,
                        reverse=kl_anchor_reverse,
                        valid_grad=kla_vg_p,
                        n_vg=(None if kl_anchor_max_round > 0 else n_vg),
                        nonwait_mult=kl_anchor_nonwait_mult,
                        obs=obs_p_priv,
                        mask_subbrf_farm_p2=kl_anchor_mask_subbrf_farm_p2,
                        dead_ll_only=kl_anchor_dead_ll_only,
                        farm_conv_steer=cur_farm_conv_steer,
                        conv_steer_cash_gate=kl_anchor_conv_steer_cash_gate,
                        p_anc_wait1_raw=anc_raw_w1_p,
                        anc_p2_preprojected=(anc_raw_w1_flat is not None),
                    )

                # Optional Self-Normalized Complementary NLL suppressing (UpgradeP2, sub-BRF Farm / dead-LL) across ALL rounds
                subbrf_nll_loss = None
                if cur_subbrf_beta > 0.0 and p2b_flat is not None:
                    p2_mask_mb = unpack_u32_bits_24(p2b_flat.index_select(0, f_idx), bit_masks_24)
                    subbrf_loss_mb, subbrf_p_mean_mb, subbrf_has_act = compute_subbrf_p2_complementary_nll(
                        model,
                        t_logits,
                        h_out,
                        obs_p_act,
                        obs_p_priv,
                        tm_p,
                        p2_mask_mb,
                        valid_grad=vg_p,
                        use_cuda_amp=use_cuda,
                        amp_dtype=amp_dtype,
                        dead_ll_only=kl_anchor_dead_ll_only,
                        preextracted_act=feats_act_mb,
                    )
                    if subbrf_has_act:
                        subbrf_nll_loss = subbrf_loss_mb
                        m_subp2_t = m_subp2_t + subbrf_p_mean_mb
                        m_subp2_mbs_t = m_subp2_mbs_t + 1.0

                actor_loss = pg_loss - cur_ent * ent_bonus
                if rev_kl_t_mean is not None:
                    actor_loss = actor_loss + cur_rev_kl_coef * rev_kl_t_mean
                    m_rkl_t = m_rkl_t + rev_kl_t_mean.detach()
                if kl_anchor_loss is not None:
                    actor_loss = actor_loss + cur_kl_anchor_coef * kl_anchor_loss
                    m_kla_t = m_kla_t + kl_anchor_loss.detach()
                if kl_ptr_loss is not None:
                    actor_loss = actor_loss + (cur_kl_anchor_coef * kl_anchor_ptr_coef) * kl_ptr_loss
                    m_kla_ptr_t = m_kla_ptr_t + kl_ptr_loss.detach()
                    if kl_ptr_has_act is not None:
                        m_kla_ptr_mbs_t = m_kla_ptr_mbs_t + kl_ptr_has_act.detach()
                if subbrf_nll_loss is not None:
                    actor_loss = actor_loss + cur_subbrf_beta * subbrf_nll_loss
                (actor_loss + float(args.vf_coef) * vf_loss).backward()
                torch.nn.utils.clip_grad_norm_(actor_params, float(args.max_grad_norm))
                torch.nn.utils.clip_grad_norm_(critic_params, float(args.max_grad_norm))
                opt_actor.step()
                opt_critic.step()

                m_pg_t = m_pg_t + pg_loss.detach()
                m_vf_t = m_vf_t + vf_loss.detach()
                m_ent_t_t = m_ent_t_t + ent_t_mean.detach()
                m_kl_t = m_kl_t + approx_kl.detach()
                n_mb_ran += 1

                # Per-MB KL early stop (only sync when target_kl active and multi-epoch)
                if float(args.target_kl) > 0.0 and int(args.ppo_epochs) >= 2:
                    kl_val = float(approx_kl.item())
                    ep_kl_sum += kl_val
                    ep_kl_cnt += 1
                    if kl_val > 1.5 * float(args.target_kl):
                        stop_kl = True
                        break

            if float(args.target_kl) > 0.0 and (ep + 1) < int(args.ppo_epochs) and (not critic_only) and ep_kl_cnt > 0:
                if (ep_kl_sum / ep_kl_cnt) > float(args.target_kl):
                    stop_kl = True
                    break

        m_pg = float(m_pg_t.item())
        m_vf = float(m_vf_t.item())
        m_ent_t = float(m_ent_t_t.item())
        m_ent_ptr = float(m_ent_ptr_t.item())
        m_ent_p1 = float(m_ent_p1_t.item())
        m_ent_p2 = float(m_ent_p2_t.item())
        m_kl = float(m_kl_t.item())

        total_steps += upd_awake_learner
        total_macro_frames += upd_macro_frames
        total_env_game_ticks += upd_env_macro_frames * int(args.frame_skip)
        updates_completed = u_idx
        elapsed_now = time.perf_counter() - t_train_start
        budget_reached = (
            (max_game_ticks_budget > 0 and total_env_game_ticks >= max_game_ticks_budget)
            or (max_wall_seconds_budget > 0.0 and elapsed_now >= max_wall_seconds_budget)
        )
        ep_n_now = len(ep_wins_w)
        wr_frac_now = (sum(ep_wins_w) / ep_n_now) if ep_n_now > 0 else 0.0
        early_stopped_now = early_stop_tracker.update(upd, wr_frac_now, ep_n_now)
        is_final_upd = (u_idx == n_updates) or budget_reached or early_stopped_now
        if early_stopped_now:
            print(
                f"[V5-EARLY-STOP] Triggered at upd={upd} | WR={100.0 * wr_frac_now:.2f}% "
                f"(threshold={100.0 * early_stop_tracker.wr_threshold:.2f}%, n={ep_n_now}) | "
                f"streak={early_stop_tracker.streak}/{early_stop_tracker.streak_required} "
                f"(min_upd={early_stop_tracker.min_upd}) | saving latest.pt and exiting cleanly.",
                flush=True,
            )

        # Optional periodic Gumbel Counterfactual Search + Distill round (unified SP + PFSP)
        if (
            search_enabled
            and (not critic_only)
            and (upd % search_every == 0)
            and (len(search_sp_buf) > 0 or len(search_pfsp_buf) > 0)
        ):
            from rl.counterfactual_search import (
                concat_search_datasets,
                distill_search_targets,
                run_counterfactual_search,
            )

            sp_roots_batch = list(search_sp_buf)
            pfsp_roots_batch = list(search_pfsp_buf)
            pfsp_off_batch_cnt = int(pfsp_off_cnt)
            pfsp_l4_batch_cnt = int(pfsp_l4_cnt)
            pfsp_mm_batch_cnt = int(pfsp_other_cnt)
            search_sp_buf.clear()
            search_pfsp_buf.clear()
            search_sp_map_counts.clear()
            search_pfsp_map_counts.clear()
            pfsp_off_cnt = 0
            pfsp_l4_cnt = 0
            pfsp_other_cnt = 0

            _sync_bf16_copy(model, pol_inf)
            datasets_all: List[Dict[str, Any]] = []
            eff_ptr_c_scale = search_ptr_c_scale if search_ptr_c_scale > 0.0 else None

            if sp_roots_batch:
                s_slots = len(sp_roots_batch) * int(args.search_k) * int(args.search_r)
                if search_env is None or search_env.num_envs != s_slots:
                    search_env = btdb_env.VecOffsideEnv(
                        args.data_dir, s_slots, int(args.frame_skip), int(args.max_ticks),
                        0, 0.0, False, map_paths, 0, True, False, int(args.seed) + upd,
                    )
                search_env.set_disable_reserve(disable_reserve)
                search_env.set_wait1_only(wait1_only)
                if hasattr(search_env, "set_forbid_subbrf_farm_p2"):
                    search_env.set_forbid_subbrf_farm_p2(bool(forbid_subbrf_farm_p2))
                ds_sp = run_counterfactual_search(
                    sp_roots_batch, pol_inf,
                    data_dir=args.data_dir, map_paths=map_paths, opp_model=None, opp_mode=0,
                    K=int(args.search_k), R=int(args.search_r), H=int(args.search_h),
                    frame_skip=int(args.frame_skip), max_ticks=int(args.max_ticks),
                    gamma=float(args.gamma), force_macro_probe=bool(args.force_macro_probe),
                    sim2real=bool(args.sim2real), device=device, amp_dtype=amp_dtype,
                    seed=int(args.seed) + upd, search_env=search_env,
                    forbid_farm=forbid_farm, disable_reserve=disable_reserve,
                    wait1_only=wait1_only,
                    c_scale=search_c_scale,
                    require_selfplay_roots=True,
                    map_summaries=map_summaries_gpu,
                    forbid_subbrf_farm_p2=forbid_subbrf_farm_p2,
                    probe_ptr_alternatives=search_probe_ptr,
                    c_scale_ptr=eff_ptr_c_scale,
                )
                datasets_all.append(ds_sp)

            if pfsp_roots_batch:
                pfsp_by_lg: Dict[int, List[Any]] = {}
                for rt_pf in pfsp_roots_batch:
                    lg_k = int(getattr(rt_pf, "opp_league_idx", -1))
                    if 0 <= lg_k < len(league_sds):
                        pfsp_by_lg.setdefault(lg_k, []).append(rt_pf)
                for grp_i, lg_idx in enumerate(sorted(pfsp_by_lg.keys())):
                    grp_roots = pfsp_by_lg[lg_idx]
                    opp_m: Optional[V5DFAGruPolicy] = None
                    for s_i, active_lg in enumerate(slot_active_idx):
                        if active_lg == lg_idx:
                            cand_m = opp_slots_by_mode[slot_active_mode[s_i]][s_i]
                            if cand_m is not None:
                                opp_m = cand_m
                                break
                    if opp_m is None:
                        opp_tmode = (
                            league_tower_modes[lg_idx]
                            if (0 <= lg_idx < len(league_tower_modes))
                            else "flat"
                        )
                        opp_m = search_pfsp_scratch_opp.get(opp_tmode)
                        if opp_m is None:
                            opp_m = V5DFAGruPolicy(
                                obs_dim=opp_obs_dim,
                                num_types=V5_NUM_TYPES,
                                spatial_arch=place_mode,
                                z_dim=int(args.z_dim),
                                hidden=int(args.hidden),
                                gru_dim=int(args.gru_dim),
                                ptr_dim=int(args.ptr_dim),
                                has_ep_locked_feature=(opp_obs_dim == V5_OBS_DIM + 1),
                                map_summary_dim=opp_map_summary_dim,
                                tower_encoder_mode=opp_tmode,
                                decoupled_ptr_query=opp_decoupled_pq,
                                legal_target_cond=opp_legal_tc,
                            ).to(device=device, dtype=amp_dtype).eval()
                            if use_cuda:
                                opp_m.gru.flatten_parameters()
                                opp_m.critic_gru.flatten_parameters()
                            search_pfsp_scratch_opp[opp_tmode] = opp_m
                        _load_sd_inplace(opp_m, league_sds[lg_idx])

                    opp_tm_and = build_pfsp_slot_tmask_and(
                        forbid_farm=(league_forbid_farm[lg_idx] if lg_idx < len(league_forbid_farm) else False),
                        disable_reserve=(league_disable_reserve[lg_idx] if lg_idx < len(league_disable_reserve) else False),
                        wait1_only=(league_wait1_only[lg_idx] if lg_idx < len(league_wait1_only) else False),
                        device=device,
                    )
                    opp_fsb = bool(
                        league_forbid_subbrf_farm_p2[lg_idx]
                        if lg_idx < len(league_forbid_subbrf_farm_p2)
                        else False
                    )
                    g_slots = len(grp_roots) * int(args.search_k) * int(args.search_r)
                    pf_env = search_pfsp_envs_by_size.get(g_slots)
                    if pf_env is None:
                        pf_env = btdb_env.VecOffsideEnv(
                            args.data_dir, g_slots, int(args.frame_skip), int(args.max_ticks),
                            0, 0.0, False, map_paths, 0, True, False, int(args.seed) + upd + 1000 + grp_i,
                        )
                        search_pfsp_envs_by_size[g_slots] = pf_env
                    pf_env.set_disable_reserve(disable_reserve)
                    pf_env.set_wait1_only(wait1_only)
                    if hasattr(pf_env, "set_forbid_subbrf_farm_p2"):
                        pf_env.set_forbid_subbrf_farm_p2(bool(forbid_subbrf_farm_p2 and opp_fsb))
                    ds_pf = run_counterfactual_search(
                        grp_roots, pol_inf,
                        data_dir=args.data_dir, map_paths=map_paths, opp_model=opp_m, opp_mode=0,
                        K=int(args.search_k), R=int(args.search_r), H=int(args.search_h),
                        frame_skip=int(args.frame_skip), max_ticks=int(args.max_ticks),
                        gamma=float(args.gamma), force_macro_probe=bool(args.force_macro_probe),
                        sim2real=bool(args.sim2real), device=device, amp_dtype=amp_dtype,
                        seed=int(args.seed) + upd + 1000 + grp_i, search_env=pf_env,
                        forbid_farm=forbid_farm, disable_reserve=disable_reserve,
                        wait1_only=wait1_only,
                        c_scale=search_c_scale,
                        require_selfplay_roots=False,
                        map_summaries=map_summaries_gpu,
                        forbid_subbrf_farm_p2=forbid_subbrf_farm_p2,
                        probe_ptr_alternatives=search_probe_ptr,
                        c_scale_ptr=eff_ptr_c_scale,
                        opp_tmask_and=opp_tm_and,
                        opp_forbid_subbrf_farm_p2=opp_fsb,
                    )
                    datasets_all.append(ds_pf)

            if datasets_all:
                ds_search = concat_search_datasets(datasets_all)
                eff_d_actor_lr = search_distill_actor_lr if search_distill_actor_lr > 0.0 else (0.5 * float(cur_lr))
                eff_d_critic_lr = search_distill_critic_lr if search_distill_critic_lr > 0.0 else (0.5 * float(cur_critic_lr))
                if search_distill_opt is not None:
                    if len(search_distill_opt.param_groups) >= 1:
                        search_distill_opt.param_groups[0]["lr"] = eff_d_actor_lr
                    if len(search_distill_opt.param_groups) >= 2:
                        search_distill_opt.param_groups[1]["lr"] = eff_d_critic_lr
                d_res = distill_search_targets(
                    model,
                    dataset=ds_search,
                    steps=int(args.search_distill_steps),
                    vf_coef=float(args.vf_coef),
                    max_grad_norm=float(args.max_grad_norm),
                    distill_optimizer=search_distill_opt,
                    map_summaries=map_summaries_gpu,
                    ptr_kl_weight=search_ptr_kl_weight,
                )
                st_s = ds_search["stats"]
                unique_maps = len({int(m) for m in ds_search["map_ids"].detach().cpu().tolist()})
                n_ptr_t = int(d_res.get("n_ptr_targets", st_s.get("n_ptr_targets", 0)))
                print(
                    f"  [SEARCH U{upd}] B={st_s['B']} (sp_roots={len(sp_roots_batch)}, "
                    f"pfsp_roots={len(pfsp_roots_batch)} [off={pfsp_off_batch_cnt}, l4={pfsp_l4_batch_cnt}, mm={pfsp_mm_batch_cnt}], "
                    f"unique_maps={unique_maps}) "
                    f"K={st_s['K']} R={st_s['R']} H={st_s['H']} "
                    f"| Q_spread={st_s['q_spread_mean']:.4f} (max {st_s['q_spread_max']:.4f}) "
                    f"| n_ptr_targets={n_ptr_t} "
                    f"| KL {d_res['kl_before']:.4f}->{d_res['kl_after']:.4f} "
                    f"| PtrKL {d_res.get('ptr_kl_before', 0.0):.4f}->{d_res.get('ptr_kl_after', 0.0):.4f} "
                    f"| VF {d_res['vf_before']:.4f}->{d_res['vf_after']:.4f} ({st_s['elapsed_s']:.2f}s)",
                    flush=True,
                )

        # PFSP opponent rotation (smooth round-robin across K_sim simultaneous slots)
        if n_pfsp > 0 and args.pfsp_switch_every > 0 and (upd % int(args.pfsp_switch_every) == 0):
            _maybe_rotate_pfsp(upd=upd)

        # Persistent cycle snapshot to league_dir
        if args.cycle_updates > 0 and (upd % int(args.cycle_updates) == 0):
            league_dir.mkdir(parents=True, exist_ok=True)
            cyc_idx = upd // int(args.cycle_updates)
            cyc_path = league_dir / f"{place_mode}_c{cyc_idx}_u{upd}.pt"
            save_v5_checkpoint(
                str(cyc_path), model, None, None, upd, total_steps, sim_hash_val,
                extra={
                    "tag": f"cycle_{cyc_idx}",
                    "strategy_z": strat_z_mode,
                    "forbid_farm": forbid_farm,
                    "forbid_subbrf_farm_p2": bool(forbid_subbrf_farm_p2),
                    "disable_reserve": disable_reserve,
                    "wait1_only": wait1_only,
                },
            )
            cyc_sd = _adapt_v5_state_dict(
                {k: v.detach().cpu() for k, v in model.state_dict().items()},
                target_obs_dim=opp_obs_dim,
                z_dim=model.z_dim,
            )
            cyc_tmode = str(model.tower_encoder_mode)
            if (
                (opp_map_summary_dim > 0 and int(model.map_summary_dim) < opp_map_summary_dim)
                or (opp_decoupled_pq and not bool(model.decoupled_ptr_query))
                or (opp_legal_tc and not bool(model.legal_target_cond))
            ):
                opp_tmpl = opp_slots_by_mode[cyc_tmode][0] if opp_slots_by_mode[cyc_tmode] else None
                if opp_tmpl is None:
                    opp_tmpl = V5DFAGruPolicy(
                        obs_dim=opp_obs_dim,
                        num_types=V5_NUM_TYPES,
                        spatial_arch=place_mode,
                        z_dim=int(args.z_dim),
                        hidden=int(args.hidden),
                        gru_dim=int(args.gru_dim),
                        ptr_dim=int(args.ptr_dim),
                        has_ep_locked_feature=(opp_obs_dim == V5_OBS_DIM + 1),
                        map_summary_dim=opp_map_summary_dim,
                        tower_encoder_mode=cyc_tmode,
                        decoupled_ptr_query=opp_decoupled_pq,
                        legal_target_cond=opp_legal_tc,
                    )
                cyc_sd = adapt_v5_upgrade_state_dict(opp_tmpl, cyc_sd)
                cyc_sd = adapt_state_dict_for_cand_map_summary(opp_tmpl, cyc_sd)
            league_sds.append({k: v.detach().cpu().to(dtype=amp_dtype) for k, v in cyc_sd.items()})
            league_names.append(cyc_path.stem)
            league_tower_modes.append(cyc_tmode)
            league_z_roles.append("uncond" if strat_z_mode == "mix" else strat_z_mode)
            league_forbid_farm.append(forbid_farm)
            league_forbid_subbrf_farm_p2.append(bool(forbid_subbrf_farm_p2))
            league_disable_reserve.append(disable_reserve)
            league_wait1_only.append(wait1_only)
            league_wins.append(0.0)
            league_games.append(0.0)
            league_ema_wr.append(0.5)
            league_offside_games.append(0.0)
            league_offside_ema_wr.append(0.5)
            league_long4_games.append(0.0)
            league_long4_ema_wr.append(0.5)
            league_long4_fork_skipped.append(0)
            league_non_offside_games.append(0.0)
            league_non_offside_ema_wr.append(0.5)
            league_non_offside_fork_skipped.append(0)
            league_wins_r1.append(0.0)
            league_games_r1.append(0.0)
            league_wins_fork.append(0.0)
            league_games_fork.append(0.0)
            if n_pfsp > 0 and k_sim > 0 and len(league_sds) == 1:
                for s_i in range(k_sim):
                    _load_pfsp_into_slot(s_i, 0)
                    _reset_pfsp_slot_hidden(s_i)
            elif n_pfsp > 0 and k_sim > 0 and 1 < len(league_sds) <= k_sim:
                s_new = len(league_sds) - 1
                if slot_active_idx[s_new] == 0:
                    _load_pfsp_into_slot(s_new, s_new)
                    _reset_pfsp_slot_hidden(s_new)
            pfsp_summary = " | ".join(
                f"{nm}:{100.0*w/max(g,1.0):.1f}%({int(g)};r1={100.0*wr1/max(gr1,1.0):.0f}%/{int(gr1)},fk={100.0*wfk/max(gfk,1.0):.0f}%/{int(gfk)})"
                for nm, w, g, wr1, gr1, wfk, gfk in zip(
                    league_names, league_wins, league_games,
                    league_wins_r1, league_games_r1, league_wins_fork, league_games_fork,
                )
            )
            print(f"[CYCLE] Saved persistent cycle snapshot -> {cyc_path}", flush=True)
            print(f"[PFSP-STATS@upd={upd}] {pfsp_summary}", flush=True)

        # Logging
        dt_upd = time.perf_counter() - t_u0
        if (u_idx == 1) or (u_idx % int(args.log_every) == 0) or is_final_upd:
            inv_mb = 1.0 / max(n_mb_ran, 1)
            wr_w = 100.0 * (sum(ep_wins_w) / len(ep_wins_w)) if ep_wins_w else 0.0
            avgr_w = (sum(ep_rnds_w) / len(ep_rnds_w)) if ep_rnds_w else 0.0
            tot_aw = max(upd_aw_tokens, 1)
            tot_aw_all_src = max(upd_aw_v5_tokens + upd_aw_v4_tokens + upd_aw_sp_tokens, 1)
            aw_v5_share = 100.0 * float(upd_aw_v5_tokens) / float(tot_aw_all_src)
            aw_v4_share = 100.0 * float(upd_aw_v4_tokens) / float(tot_aw_all_src)
            aw_sp_share = 100.0 * float(upd_aw_sp_tokens) / float(tot_aw_all_src)
            w1_pct = 100.0 * float(upd_act_hist[0]) / tot_aw
            w4_pct = 100.0 * float(upd_act_hist[1]) / tot_aw
            w12_pct = 100.0 * float(upd_act_hist[2]) / tot_aw
            farm_cnt = int(upd_act_hist[4])
            res_cnt = int(upd_act_hist[18:23].sum())
            tgt_cnt = int(upd_act_hist[9:13].sum())
            ace_cnt = int(upd_act_hist[13:16].sum())
            micro_cnt = tgt_cnt + ace_cnt
            elapsed = time.perf_counter() - t_train_start
            src_str = f" awSrc(v5/v4/sp)={aw_v5_share:.0f}/{aw_v4_share:.0f}/{aw_sp_share:.0f}%" if use_v4_sparring else ""
            cur_rlock_p = rand_lock_v5.prob(upd - 1) if rand_lock_v5 is not None else 0.0
            rlock_act_frac = (
                float(upd_rlock_locked_sum) / float(max(upd_rlock_total_sum, 1))
                if rand_lock_v5 is not None
                else 0.0
            )
            rlock_str = f" RLockP={cur_rlock_p:.2f}({100.0*rlock_act_frac:.0f}%)" if rand_lock_v5 is not None else ""
            fk_str = f" FkP={cur_fork_prob:.2f}" if fork_enabled else ""
            eps_str = f" Eps={cur_type_explore_eps:.4f}" if type_explore_eps_enabled else ""
            rkl_str = f" RKL={cur_rev_kl_coef:.4f}({float(m_rkl_t.item())*inv_mb:.2f})" if cur_rev_kl_coef > 0.0 else ""
            kla_val_avg = float(m_kla_t.item()) * inv_mb
            kla_ptr_mbs = float(m_kla_ptr_mbs_t.item()) if kl_anchor_ptr_enabled else 0.0
            kla_ptr_avg = (float(m_kla_ptr_t.item()) / kla_ptr_mbs) if kla_ptr_mbs > 0.5 else 0.0
            kla_str = (
                f" KLA={cur_kl_anchor_coef:.4f}({kla_val_avg:.4f},ptr={kla_ptr_avg:.4f})"
                if kl_anchor_ptr_enabled
                else (f" KLA={cur_kl_anchor_coef:.4f}({kla_val_avg:.4f})" if kl_anchor_enabled else "")
            )
            subp2_mbs = float(m_subp2_mbs_t.item()) if cur_subbrf_beta > 0.0 else 0.0
            subp2_avg = (float(m_subp2_t.item()) / subp2_mbs) if subp2_mbs > 0.5 else 0.0
            subp2_str = f" subP2={subp2_avg:.4f}" if cur_subbrf_beta > 0.0 else ""
            fp1_str = (
                f" FP1(10/20/30/40)={upd_farm_upg['upg_f_00_10']}/{upd_farm_upg['upg_f_10_20']}/"
                f"{upd_farm_upg['upg_f_20_30']}/{upd_farm_upg['upg_f_30_40']}"
            )
            fp2_str = (
                f" FP2(w01={upd_farm_upg['upg_f_wasted_01_11']},w21={upd_farm_upg['upg_f_wasted_21_31']},"
                f"vb={upd_farm_upg['upg_f_vb_x2']},bk={upd_farm_upg['upg_f_bank_x3']},"
                f"bia={upd_farm_upg['upg_f_bia_x4']},cb={upd_farm_upg['collect_bank_cnt']},"
                f"41={upd_farm_upg['upg_f_brf_41']},42={upd_farm_upg['upg_f_brf_42']})"
            )
            print(
                f"[U {upd:4d}/{start_upd + n_updates}] "
                f"WR={wr_w:5.1f}% (n={len(ep_wins_w)}) R={avgr_w:4.1f} | "
                f"pg={m_pg*inv_mb:+.4f} vf={m_vf*inv_mb:.4f} kl={m_kl*inv_mb:.4f} | "
                f"H(t/ptr/p1/p2)={m_ent_t*inv_mb:.2f}/{m_ent_ptr*inv_mb:.2f}/{m_ent_p1*inv_mb:.2f}/{m_ent_p2*inv_mb:.2f} | "
                f"W(1/4/12)={w1_pct:.0f}/{w4_pct:.0f}/{w12_pct:.0f}% T={T_act} gs={mean_rollout_game_s:.1f}s dt_m={mean_dt_per_dec:.2f}{src_str}{rlock_str}{fk_str}{eps_str}{rkl_str}{kla_str}{subp2_str} | "
                f"F={farm_cnt} Res={res_cnt} Tgt={tgt_cnt} Ace={ace_cnt}{fp1_str}{fp2_str} | "
                f"mb={n_mb_ran} dt={dt_upd:.2f}s tot={elapsed:.1f}s",
                flush=True,
            )
            v4_pfsp_rec = None
            if use_v4_sparring:
                probs_v4 = _compute_v4_pfsp_probs()
                v4_parts = []
                v4_pfsp_rec = {}
                for nm, ema, w, g, wr1, gr1, wfk, gfk, pr in zip(
                    v4_names, v4_ema_wr.tolist(), v4_wins.tolist(), v4_games.tolist(),
                    v4_wins_r1.tolist(), v4_games_r1.tolist(), v4_wins_fork.tolist(), v4_games_fork.tolist(),
                    probs_v4.tolist(),
                ):
                    cum_pct = 100.0 * w / max(g, 1)
                    r1_pct = 100.0 * wr1 / max(gr1, 1) if gr1 > 0 else 0.0
                    fk_pct = 100.0 * wfk / max(gfk, 1) if gfk > 0 else 0.0
                    v4_parts.append(
                        f"{nm}:ema={100.0*ema:.1f}%,cum={cum_pct:.1f}%(n={int(g)},r1={r1_pct:.0f}%/{int(gr1)},fk={fk_pct:.0f}%/{int(gfk)},p={100.0*pr:.0f}%)"
                    )
                    v4_pfsp_rec[nm] = {
                        "games": int(g),
                        "ema_wr_pct": round(100.0 * ema, 2),
                        "cum_wr_pct": round(cum_pct, 2),
                        "r1_games": int(gr1),
                        "r1_wr_pct": round(r1_pct, 2),
                        "fork_games": int(gfk),
                        "fork_wr_pct": round(fk_pct, 2),
                        "prob_pct": round(100.0 * pr, 2),
                    }
                print(f"[V4-PFSP@upd={upd}] " + " | ".join(v4_parts), flush=True)
            v5_pfsp_rec = None
            if n_pfsp > 0 and len(league_names) > 0:
                probs_v5 = _compute_pfsp_probs("pooled")
                has_regime_split = (pfsp_offside_slots > 0 or pfsp_long4_slots > 0)
                probs_v5_off = _compute_pfsp_probs("offside") if has_regime_split else None
                probs_v5_l4 = _compute_pfsp_probs("long4") if pfsp_long4_slots > 0 else None
                probs_v5_mm = _compute_pfsp_probs("multimap") if has_regime_split else None
                v5_pfsp_rec = {}
                v5_parts = []
                off_parts: List[str] = []
                l4_parts: List[str] = []
                mm_parts: List[str] = []
                for i_lg, (nm, ema, w, g, wr1, gr1, wfk, gfk, off_ema, off_g, l4_ema, l4_g, mm_ema, mm_g, pr) in enumerate(zip(
                    league_names, league_ema_wr, league_wins, league_games,
                    league_wins_r1, league_games_r1, league_wins_fork, league_games_fork,
                    league_offside_ema_wr, league_offside_games,
                    league_long4_ema_wr, league_long4_games,
                    league_non_offside_ema_wr, league_non_offside_games,
                    probs_v5.tolist(),
                )):
                    cum_pct = 100.0 * w / max(g, 1.0)
                    if has_regime_split and probs_v5_off is not None and probs_v5_mm is not None:
                        po_i = float(probs_v5_off[i_lg])
                        pm_i = float(probs_v5_mm[i_lg])
                        if probs_v5_l4 is not None:
                            pl4_i = float(probs_v5_l4[i_lg])
                            off_str = (
                                f",off={100.0*off_ema:.1f}%/{int(off_g)},"
                                f"l4={100.0*l4_ema:.1f}%/{int(l4_g)},"
                                f"mm={100.0*mm_ema:.1f}%/{int(mm_g)}"
                            )
                            p_str = f"p_off={100.0*po_i:.1f}%,p_l4={100.0*pl4_i:.1f}%,p_mm={100.0*pm_i:.1f}%"
                            l4_parts.append(f"{nm}:{100.0*l4_ema:.1f}%/{int(l4_g)}(p={100.0*pl4_i:.1f}%)")
                        else:
                            off_str = f",off={100.0*off_ema:.1f}%/{int(off_g)},mm={100.0*mm_ema:.1f}%/{int(mm_g)}"
                            p_str = f"p_off={100.0*po_i:.1f}%,p_mm={100.0*pm_i:.1f}%"
                        off_parts.append(f"{nm}:{100.0*off_ema:.1f}%/{int(off_g)}(p={100.0*po_i:.1f}%)")
                        mm_parts.append(f"{nm}:{100.0*mm_ema:.1f}%/{int(mm_g)}(p={100.0*pm_i:.1f}%)")
                    else:
                        off_str = f",off={100.0*off_ema:.1f}%/{int(off_g)}" if (pfsp_offside_track and off_g > 0.0) else ""
                        p_str = f"p={100.0*pr:.1f}%"
                    v5_parts.append(
                        f"{nm}:ema={100.0*ema:.1f}%,cum={cum_pct:.1f}%(n={int(g)}{off_str},{p_str})"
                    )
                    rec_i = {
                        "games": int(g),
                        "ema_wr_pct": round(100.0 * ema, 2),
                        "cum_wr_pct": round(cum_pct, 2),
                        "r1_games": int(gr1),
                        "r1_wr_pct": round(100.0 * wr1 / max(gr1, 1.0), 2) if gr1 > 0 else 0.0,
                        "fork_games": int(gfk),
                        "fork_wr_pct": round(100.0 * wfk / max(gfk, 1.0), 2) if gfk > 0 else 0.0,
                        "prob_pct": round(100.0 * pr, 2),
                    }
                    if pfsp_offside_track or pfsp_offside_slots > 0:
                        rec_i["offside_games"] = int(off_g)
                        rec_i["offside_ema_wr_pct"] = round(100.0 * off_ema, 2)
                    if pfsp_long4_slots > 0 and probs_v5_l4 is not None:
                        rec_i["long4_games"] = int(l4_g)
                        rec_i["long4_ema_wr_pct"] = round(100.0 * l4_ema, 2)
                        rec_i["long4_fork_skipped"] = int(league_long4_fork_skipped[i_lg]) if i_lg < len(league_long4_fork_skipped) else 0
                        rec_i["prob_l4_pct"] = round(100.0 * float(probs_v5_l4[i_lg]), 2)
                    if has_regime_split and probs_v5_off is not None and probs_v5_mm is not None:
                        rec_i["non_offside_games"] = int(mm_g)
                        rec_i["non_offside_ema_wr_pct"] = round(100.0 * mm_ema, 2)
                        rec_i["non_offside_fork_skipped"] = int(league_non_offside_fork_skipped[i_lg]) if i_lg < len(league_non_offside_fork_skipped) else 0
                        rec_i["prob_off_pct"] = round(100.0 * float(probs_v5_off[i_lg]), 2)
                        rec_i["prob_mm_pct"] = round(100.0 * float(probs_v5_mm[i_lg]), 2)
                    v5_pfsp_rec[nm] = rec_i
                print(f"[V5-PFSP@upd={upd}] " + " | ".join(v5_parts), flush=True)
                if pfsp_offside_slots > 0:
                    print(f"[PFSP-OFF@upd={upd}] " + " | ".join(off_parts), flush=True)
                if pfsp_long4_slots > 0:
                    l4_fork_skip_tot = int(sum(league_long4_fork_skipped))
                    print(
                        f"[PFSP-L4@upd={upd}] (fork_skipped={l4_fork_skip_tot}) " + " | ".join(l4_parts),
                        flush=True,
                    )
                if has_regime_split:
                    mm_fork_skip_tot = int(sum(league_non_offside_fork_skipped))
                    print(
                        f"[PFSP-MM@upd={upd}] (fork_skipped={mm_fork_skip_tot}) " + " | ".join(mm_parts),
                        flush=True,
                    )
            rec = {
                "update": upd,
                "elapsed_s": round(elapsed, 2),
                "upd_s": round(dt_upd, 3),
                "wr_pct": round(wr_w, 2),
                "avg_round": round(avgr_w, 2),
                "ep_window": len(ep_wins_w),
                "pg_loss": round(m_pg * inv_mb, 5),
                "vf_loss": round(m_vf * inv_mb, 5),
                "kl": round(m_kl * inv_mb, 5),
                "ent_t": round(m_ent_t * inv_mb, 4),
                "ent_ptr": round(m_ent_ptr * inv_mb, 4),
                "ent_p1": round(m_ent_p1 * inv_mb, 4),
                "ent_p2": round(m_ent_p2 * inv_mb, 4),
                "wait1_pct": round(w1_pct, 2),
                "wait4_pct": round(w4_pct, 2),
                "wait12_pct": round(w12_pct, 2),
                "rollout_t_act": int(T_act),
                "rollout_game_s": round(mean_rollout_game_s, 3),
                "mean_dt": round(mean_dt_per_dec, 4),
                "awake_decisions_upd": int(upd_awake_learner),
                "awake_tokens_v5": int(upd_aw_v5_tokens),
                "awake_tokens_v4": int(upd_aw_v4_tokens),
                "awake_tokens_sp": int(upd_aw_sp_tokens),
                "awake_share_v5_pct": round(aw_v5_share, 2),
                "awake_share_v4_pct": round(aw_v4_share, 2),
                "awake_share_sp_pct": round(aw_sp_share, 2),
                "macro_frames_upd": int(upd_macro_frames),
                "total_awake_decisions": int(total_steps),
                "total_macro_frames": int(total_macro_frames),
                "total_env_game_ticks": int(total_env_game_ticks),
                "farm_places_upd": farm_cnt,
                "upg_f_00_10": int(upd_farm_upg["upg_f_00_10"]),
                "upg_f_10_20": int(upd_farm_upg["upg_f_10_20"]),
                "upg_f_20_30": int(upd_farm_upg["upg_f_20_30"]),
                "upg_f_30_40": int(upd_farm_upg["upg_f_30_40"]),
                "upg_f_wasted_01_11": int(upd_farm_upg["upg_f_wasted_01_11"]),
                "upg_f_wasted_21_31": int(upd_farm_upg["upg_f_wasted_21_31"]),
                "upg_f_vb_x2": int(upd_farm_upg["upg_f_vb_x2"]),
                "upg_f_bank_x3": int(upd_farm_upg["upg_f_bank_x3"]),
                "upg_f_bia_x4": int(upd_farm_upg["upg_f_bia_x4"]),
                "collect_bank_cnt": int(upd_farm_upg["collect_bank_cnt"]),
                "collect_bank_mean_fill": upd_farm_upg["collect_bank_mean_fill"],
                "upg_f_brf_41": int(upd_farm_upg["upg_f_brf_41"]),
                "upg_f_brf_42": int(upd_farm_upg["upg_f_brf_42"]),
                "tower_encoder_mode": str(model.tower_encoder_mode),
                "reserve_upd": res_cnt,
                "set_target_upd": tgt_cnt,
                "set_ace_upd": ace_cnt,
                "micro_upd": micro_cnt,
                "n_mb_ran": n_mb_ran,
                "lr": cur_lr,
                "critic_lr": cur_critic_lr,
            }
            if v4_pfsp_rec is not None:
                rec["v4_pfsp"] = v4_pfsp_rec
            if v5_pfsp_rec is not None:
                rec["v5_pfsp"] = v5_pfsp_rec
            if rand_lock_v5 is not None:
                rec["rand_lock_prob"] = round(float(cur_rlock_p), 4)
                rec["rand_lock_active_frac"] = round(float(rlock_act_frac), 4)
            if fork_enabled:
                rec["fork_prob"] = round(float(cur_fork_prob), 4)
                if fork_stages_sched is not None:
                    rec["fork_stage"] = int(last_applied_fork_stage_idx)
            if type_explore_eps_enabled:
                rec["type_explore_eps"] = round(float(cur_type_explore_eps), 6)
            if kl_anchor_enabled:
                rec["kl_anchor_coef"] = round(float(cur_kl_anchor_coef), 6)
                rec["kl_anchor"] = round(float(kla_val_avg), 6)
                if kl_anchor_ptr_enabled:
                    rec["kl_anchor_ptr"] = round(float(kla_ptr_avg), 6)
                if kl_anchor_farm_conv_steer > 0.0:
                    rec["kl_anchor_farm_conv_steer"] = round(float(cur_farm_conv_steer), 6)
                    if kl_anchor_conv_steer_cash_gate:
                        rec["kl_anchor_conv_steer_cash_gate"] = True
                if kl_anchor_conv_steer_r13_dead_code:
                    rec["kl_anchor_conv_steer_r13_dead_code"] = True
            if cur_subbrf_beta > 0.0:
                rec["subbrf_p2_beta"] = round(float(cur_subbrf_beta), 6)
                rec["subbrf_p2_prob"] = round(float(subp2_avg), 6)
            if early_stopped_now:
                rec["early_stopped"] = True
                rec["early_stop_upd"] = int(upd)
                rec["early_stop_wr_pct"] = round(100.0 * wr_frac_now, 2)
                rec["early_stop_streak"] = int(early_stop_tracker.streak)
                rec["early_stop_ep_window"] = int(ep_n_now)
            with open(log_jsonl, "a", encoding="utf-8") as fj:
                fj.write(json.dumps(rec) + "\n")
            try:
                done_flag = is_final_upd
                sps_now = total_steps / max(elapsed, 1e-6)
                target_steps_v5 = max(1, n_updates * T * L)
                eta_v5 = 0.0 if done_flag else max(0.0, target_steps_v5 - total_steps) / max(1.0, sps_now)
                v5_pt = {
                    "upd": int(upd),
                    "steps": int(total_steps),
                    "sps": round(float(sps_now), 1),
                    "x_rt": round(float(sps_now * float(args.frame_skip) / tick_hz_v5), 1),
                    "win": round(float(wr_w), 2),
                    "avgR": round(float(avgr_w), 2),
                    "pg": round(float(m_pg * inv_mb), 5),
                    "vf": round(float(m_vf * inv_mb), 4),
                    "ent": round(float(m_ent_t * inv_mb), 3),
                    "kl": round(float(m_kl * inv_mb), 4),
                    "entPtr": round(float(m_ent_ptr * inv_mb), 3),
                    "entC": round(float(m_ent_p1 * inv_mb), 2),
                    "entF": round(float(m_ent_p2 * inv_mb), 2),
                    "wait1": round(float(w1_pct), 1),
                    "wait4": round(float(w4_pct), 1),
                    "wait12": round(float(w12_pct), 1),
                    "farm": int(farm_cnt),
                    "reserve": int(res_cnt),
                    "set_target": int(tgt_cnt),
                    "set_ace": int(ace_cnt),
                    "micro": int(micro_cnt),
                    "ep": int(len(ep_wins_w)),
                }
                if v5_history and v5_history[-1]["upd"] == v5_pt["upd"]:
                    v5_history[-1] = v5_pt
                else:
                    v5_history.append(v5_pt)
                v5_payload = {
                    "id": v5_run_id,
                    "title": v5_title,
                    "pid": os.getpid(),
                    "status": "COMPLETED" if done_flag else "RUNNING",
                    "updated_at": time.time(),
                    "started_at": wall_start,
                    "elapsed_s": round(elapsed, 1),
                    "eta_s": round(eta_v5, 1),
                    "phase": "V5",
                    "spatial_arch": place_mode,
                    "strategy_z": strat_z_mode,
                    "mode": int(args.mode),
                    "league_snapshots": int(len(league_sds)),
                    "data_dir": args.data_dir,
                    "ckpt_dir": str(save_dir),
                    "resume": args.init_ckpt,
                    "exploiter_target": "",
                    "exploiter_out": "",
                    "arch": f"{model.hidden}/{model.gru_dim}",
                    "num_envs": int(N),
                    "learners": int(L),
                    "steps_per_update": int(T * L),
                    "sim2real": bool(args.sim2real),
                    "drill_mix": False,
                    "start_update": int(start_upd + 1),
                    "update": int(upd),
                    "total_updates": int(start_upd + n_updates),
                    "progress_pct": round(100.0 * min(1.0, u_idx / max(1, n_updates)), 2),
                    "steps": int(total_steps),
                    "target_steps": int(target_steps_v5),
                    "latest": v5_pt,
                    "history": v5_history[-800:],
                }
                if kl_anchor_conv_steer_r13_dead_code:
                    v5_payload["kl_anchor_conv_steer_r13_dead_code"] = True
                encoded_v5 = json.dumps(v5_payload)
                tmp_v5 = v5_status_path.with_suffix(f".{os.getpid()}.tmp")
                tmp_v5.write_text(encoded_v5, encoding="utf-8")
                os.replace(tmp_v5, v5_status_path)
                tmp_cur = dash_status_path.with_suffix(f".{os.getpid()}.tmp")
                tmp_cur.write_text(encoded_v5, encoding="utf-8")
                os.replace(tmp_cur, dash_status_path)
            except Exception:
                pass

        # Periodic & final checkpoint save
        if (args.save_every > 0 and upd % int(args.save_every) == 0) or is_final_upd:
            ckpt_meta = {
                "tag": args.run_name or place_mode,
                "strategy_z": strat_z_mode,
                "forbid_farm": forbid_farm,
                "forbid_subbrf_farm_p2": bool(forbid_subbrf_farm_p2),
                "disable_reserve": disable_reserve,
                "wait1_only": wait1_only,
                "has_ep_locked_feature": bool(model.has_ep_locked_feature),
                "rand_lock": bool(use_rand_lock),
                "sim2real": bool(args.sim2real),
                "mode": int(args.mode),
                "seed": int(args.seed),
                "gamma": float(args.gamma),
                "gae_lambda": float(args.gae_lambda),
                "total_awake_decisions": int(total_steps),
                "total_macro_frames": int(total_macro_frames),
                "total_env_game_ticks": int(total_env_game_ticks),
                "last_rollout_game_s": round(mean_rollout_game_s, 3),
                "last_mean_dt": round(mean_dt_per_dec, 4),
                "elapsed_s": round(time.perf_counter() - t_train_start, 2),
            }
            if kl_anchor_conv_steer_cash_gate:
                ckpt_meta["kl_anchor_conv_steer_cash_gate"] = True
            if kl_anchor_conv_steer_r13_dead_code:
                ckpt_meta["kl_anchor_conv_steer_r13_dead_code"] = True
            if early_stopped_now:
                ckpt_meta["early_stopped"] = True
                ckpt_meta["early_stop_upd"] = int(upd)
                ckpt_meta["early_stop_wr_pct"] = round(100.0 * wr_frac_now, 2)
                ckpt_meta["early_stop_streak"] = int(early_stop_tracker.streak)
                ckpt_meta["early_stop_ep_window"] = int(ep_n_now)
            save_v5_checkpoint(
                str(save_dir / f"ckpt_u{upd}.pt"),
                model, opt_actor, opt_critic, upd, total_steps, sim_hash_val, extra=ckpt_meta,
                search_distill_opt=search_distill_opt,
            )
            save_v5_checkpoint(
                str(save_dir / "latest.pt"),
                model, opt_actor, opt_critic, upd, total_steps, sim_hash_val, extra=ckpt_meta,
                search_distill_opt=search_distill_opt,
            )

        if budget_reached or early_stopped_now:
            break

    total_wall = time.perf_counter() - t_train_start
    es_done_str = f" | early_stopped=True(u={early_stop_tracker.trigger_upd})" if early_stop_tracker.triggered else ""
    print(
        f"[V5-PPO DONE] arch={place_mode} | updates={updates_completed} | "
        f"env_ticks={total_env_game_ticks} | awake_dec={total_steps} | "
        f"W/D/L={total_ep_wins}/{total_ep_draws}/{total_ep_losses} | wall={total_wall:.1f}s{es_done_str} | saved={save_dir / 'latest.pt'}",
        flush=True,
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="V5 Pure-RL Semi-MDP DFA Trainer (Option A oracle_ptr vs Option B resunet_micro)")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-paths", nargs="+", default=["data/maps/offside.toml"])
    p.add_argument(
        "--allow-held-out-maps",
        action="store_true",
        default=False,
        help="Explicit diagnostic override allowing OOD25 held-out maps in --map-paths (blocked by default).",
    )
    p.add_argument("--save-dir", default="checkpoints_v5")
    p.add_argument("--log-jsonl", default="")
    p.add_argument("--run-name", default="")
    p.add_argument("--spatial-arch", choices=("oracle_ptr", "resunet_micro"), default="oracle_ptr")
    p.add_argument(
        "--tower-encoder-mode",
        choices=VALID_TOWER_ENCODER_MODES,
        default="flat",
        help="Tower feature encoder architecture: 'flat' (legacy) or 'decoupled_v1' (Stage-10 per-type decoupled + live farm income).",
    )
    p.add_argument(
        "--decoupled-ptr-query",
        action="store_true",
        default=False,
        help="Cycle-7 Pure-RL Upgrade 1A: decouple 24-slot pointer query into per-tower-type modules (ptr_query_{dart,farm,ace}) with weight-preserving warm-start.",
    )
    p.add_argument(
        "--legal-target-cond",
        action="store_true",
        default=False,
        help="Cycle-7 Pure-RL Upgrade 1B: add zero-initialized 12-dim legal UpgradeP1/UpgradeP2 target-type residual directly to Head-1 action type logits.",
    )
    p.add_argument(
        "--zero-critic-farm-p2-init",
        action="store_true",
        default=True,
        help="When expanding flat -> decoupled_v1, surgically zero critic_enc_farm.weight[:, 7::12] at step 0 (default: True).",
    )
    p.add_argument(
        "--no-zero-critic-farm-p2-init",
        action="store_false",
        dest="zero_critic_farm_p2_init",
        help="Disable surgical zeroing of critic_enc_farm.weight[:, 7::12] during flat -> decoupled_v1 expansion.",
    )
    p.add_argument(
        "--zero-actor-farm-p2-init",
        action="store_true",
        default=False,
        help="Optional: also zero actor enc_farm.weight[:, 7::12] during flat -> decoupled_v1 expansion (default: False for exact 0.00e+00 step-0 parity).",
    )
    p.add_argument(
        "--reset-critic-farm-residuals-init",
        action="store_true",
        default=False,
        help="On decoupled_v1 -> decoupled_v1 warm-start (NOT on --resume), cleanly re-zero critic_farm_inc_res, critic_tower_pool_res, and critic_enc_farm.weight[:, 7::12] while keeping actor weights bit-identical.",
    )
    p.add_argument(
        "--reset-critic-farm-inc-res-only",
        action="store_true",
        default=False,
        help="Search-v5 surgical warm-start reset (NOT on --resume): re-zero ONLY critic_farm_inc_res while preserving critic_tower_pool_res, critic_enc_farm, and all actor weights bit-identically.",
    )
    p.add_argument(
        "--reset-ace-p2-crater-lift",
        type=float,
        default=0.0,
        help="Search-v5 surgical warm-start rank-1 lift (NOT on --resume): lifts Ace UpgradeP2 pointer query by delta_logits (>0 enabled) with zero leak into other verbs or non-Ace towers (default: 0.0).",
    )
    p.add_argument("--init-ckpt", "--warm-start", dest="init_ckpt", default="")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--league-dir", default="")
    p.add_argument("--league-frac", type=float, default=0.5)
    p.add_argument("--v4-league-dir", default="", help="Directory of frozen V4 (SpatialDFAGruPolicy) sparring checkpoints")
    p.add_argument("--v4-league-frac", type=float, default=0.0, help="Fraction of num_envs allocated to dedicated V5-vs-V4 sparring VecOffsideEnv")
    p.add_argument("--v4-allow-hash-mismatch", action="store_true", help="Allow loading legacy v2026.3 V4 checkpoints (45->46 zero-pad adapter) alongside native v2026.4 V4 checkpoints")
    p.add_argument("--v4-pfsp-ema-alpha", type=float, default=0.005, help="EMA alpha for frozen V4 sparring PFSP win-rate tracking")
    p.add_argument("--cycle-updates", type=int, default=0)
    p.add_argument("--pfsp-switch-every", type=int, default=2)
    p.add_argument(
        "--pfsp-k-sim",
        type=int,
        default=4,
        help="Number of simultaneous active PFSP opponent slots partitioned across PFSP envs (default: 4).",
    )
    p.add_argument("--z-dim", type=int, default=4)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--gru-dim", type=int, default=384)
    p.add_argument("--ptr-dim", type=int, default=64)
    p.add_argument(
        "--map-summary-dim",
        type=int,
        choices=(0, CAND_MAP_SUMMARY_DIM),
        default=0,
        help="Static cand_feats map-summary residual dimension (0=disabled, 48=R14 single-linear residual).",
    )
    p.add_argument("--sim2real", action="store_true")
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--mode", type=int, default=22)
    p.add_argument("--drill-mix", action="store_true")
    p.add_argument("--shaping", type=float, default=0.0)
    p.add_argument("--updates", type=int, default=400)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-end", type=float, default=1e-4)
    p.add_argument("--critic-lr", type=float, default=-1.0)
    p.add_argument("--actor-adam-eps", type=float, default=1e-5, help="AdamW epsilon for actor optimizer only (critic stays 1e-5)")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--lr-schedule", choices=("cosine", "linear"), default="cosine")
    p.add_argument("--critic-warmup-updates", type=int, default=0)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--gae-lambda", type=float, default=0.995)
    p.add_argument("--clip-coef", type=float, default=0.15)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.015)
    p.add_argument("--ent-coef-end", type=float, default=0.005)
    p.add_argument("--sub-ent-mult", type=float, default=0.25)
    p.add_argument(
        "--type-explore-eps",
        type=float,
        default=0.0,
        help="Pure-RL uniform legal action-type exploration mixture epsilon (default: 0.0)",
    )
    p.add_argument(
        "--type-explore-eps-end",
        type=float,
        default=-1.0,
        help="Final action-type exploration epsilon (<0 keeps constant at --type-explore-eps)",
    )
    p.add_argument(
        "--type-explore-eps-anneal-start",
        type=int,
        default=0,
        help="Update index where --type-explore-eps linear anneal starts (default: 0)",
    )
    p.add_argument(
        "--type-explore-eps-anneal-end",
        type=int,
        default=0,
        help="Update index where --type-explore-eps linear anneal reaches end (<=0 means --updates)",
    )
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.02)
    p.add_argument("--dual-selfplay", action="store_true", default=True)
    p.add_argument("--no-dual-selfplay", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=50)
    # Step 2 hooks: Fork Archive + Burn-in, Strategy-Z + Forbid-Farm, Payoff-Matrix PFSP, Periodic Search
    p.add_argument("--fork-archive", default="", help="Path to stratified .btdbarch replay-fork archive")
    p.add_argument("--fork-prob", type=float, default=0.0, help="Probability of forking from archive on episode end (default: 0.0)")
    p.add_argument("--fork-prob-end", type=float, default=-1.0, help="Final fork probability when annealing (<0 keeps constant at --fork-prob)")
    p.add_argument("--fork-anneal-start", type=int, default=0, help="Update index where --fork-prob annealing starts (default: 0)")
    p.add_argument("--fork-anneal-end", type=int, default=0, help="Update index where --fork-prob reaches end (<=0 means --updates)")
    p.add_argument("--fork-schedule", choices=("linear", "cosine"), default="linear", help="Fork annealing schedule (default: linear)")
    p.add_argument("--fork-include-bots", action="store_true", help="Pass include_bots=True to env.set_fork_archive so bot-mode slots fork too")
    p.add_argument(
        "--fork-match-map",
        action="store_true",
        default=False,
        help="Pass match_map=True (drop_unmatched=True) to env.set_fork_archive so each map only forks from its own map_slug snapshots without hijacking map-pool weights",
    )
    p.add_argument("--fork-stages-json", default="", help="Optional JSON file specifying hot-swappable multi-stage reverse-curriculum fork stages")
    p.add_argument("--fork-burnin", type=int, default=12, help="GRU burn-in awake steps with zero loss/grad after fork")
    p.add_argument("--rev-kl-coef", type=float, default=0.0, help="Symmetric Reverse-KL (log-barrier) floor coefficient on Head 1 legal action types (default: 0.0)")
    # Annealed KL-to-Anchor regularization (default: Forward KL KL(pi_anchor || pi_cur) over legal Head-1 types)
    p.add_argument("--kl-anchor-ckpt", default="", help="Path to frozen V5 anchor checkpoint for annealed KL-to-anchor regularization")
    p.add_argument("--kl-anchor-coef", type=float, default=0.0, help="Initial KL-to-anchor coefficient at update 1 (default: 0.0)")
    p.add_argument("--kl-anchor-coef-end", type=float, default=0.0, help="Final KL-to-anchor coefficient at and after --kl-anchor-anneal-end (default: 0.0)")
    p.add_argument("--kl-anchor-anneal-end", type=int, default=0, help="Update index where KL-to-anchor reaches --kl-anchor-coef-end (<=0 defaults to --updates)")
    p.add_argument("--kl-anchor-reverse", action="store_true", default=False, help="Use Reverse KL KL(pi_cur || pi_anchor) instead of default mode-covering Forward KL KL(pi_anchor || pi_cur)")
    p.add_argument("--kl-anchor-max-round", type=int, default=0, help="Optional max round (inclusive) to apply KL-to-anchor penalty; tokens with round > max_round get 0.0 KL-anchor loss (0 = all rounds)")
    p.add_argument(
        "--kl-anchor-nonwait-mult",
        type=float,
        default=1.0,
        help="Per-token weight multiplier for non-Wait1 anchor ticks in KL-to-anchor loss: w = 1 + (mult - 1) * (1 - p_anc(Wait1)) (default: 1.0; Stage 3: 6.0-8.0)",
    )
    p.add_argument(
        "--kl-anchor-ptr-coef",
        type=float,
        default=0.0,
        help="Head-2 24-slot pointer KL-to-anchor multiplier on UpgradeP1(6)/UpgradeP2(7) tokens with >=2 legal slots (multiplied by cur_kl_anchor_coef so it anneals to 0.0; default: 0.0; Stage 5: 0.5)",
    )
    p.add_argument(
        "--kl-anchor-mask-subbrf-farm-p2",
        action="store_true",
        default=False,
        help="Inside KL-to-anchor loss only: mask anchor UpgradeP2 (Head-1 when only sub-BRF farms can afford P2; Head-2 sub-BRF farm slots when >=1 non-sub-BRF slot is legal). Automatically 0 when KLA=0.",
    )
    p.add_argument(
        "--kl-anchor-dead-ll-only",
        action="store_true",
        default=False,
        help="Stage-11.0 surgical refinement: restricts --kl-anchor-mask-subbrf-farm-p2 and --kl-anchor-subbrf-p2-beta strictly to un-convertible dead Long-Life (is_farm & p1<4 & p2==0 & own_cash<3750), leaving VB/Bank/BIA/BRF and >=$3750 x-0->x-1 100% untouched.",
    )
    p.add_argument(
        "--kl-anchor-farm-p1-bonus",
        type=float,
        default=0.0,
        help="Inside Head-2 pointer KL-to-anchor loss only: additive logit bonus to anchor UpgradeP1(6) on legal Farm slots with p1 in {0,1,2} (0-0/1-0/2-0) for round <= kl_anchor_max_round (or <=18). Automatically 0 when KLA=0.",
    )
    p.add_argument(
        "--kl-anchor-subbrf-p2-beta",
        type=float,
        default=0.0,
        help="Self-normalized complementary NLL coefficient suppressing (UpgradeP2, sub-BRF Farm) across ALL rounds (holds through hold_frac*kl_anchor_anneal_end, linearly decays to exact 0.0 at kl_anchor_anneal_end; default: 0.0).",
    )
    p.add_argument(
        "--kl-anchor-subbrf-p2-hold-frac",
        type=float,
        default=0.60,
        help="Flat hold fraction of kl_anchor_anneal_end for --kl-anchor-subbrf-p2-beta before linear decay to 0.0 (default: 0.60; clamped to [0.0, 0.95]).",
    )
    p.add_argument(
        "--kl-anchor-farm-conv-steer",
        type=float,
        default=0.0,
        help="Anchor-only R<=18 Farm conversion/Republic steering logit shift inside compute_masked_kl_anchor (PlaceFarm -= steer, UpgradeP1 += steer when defer_new_farm; linearly decays to exact 0.0 at kl_anchor_anneal_end; default: 0.0).",
    )
    p.add_argument(
        "--kl-anchor-conv-steer-cash-gate",
        action="store_true",
        default=False,
        help="Stage-17.0B cash gate for --kl-anchor-farm-conv-steer: gates UpgradeP1 boost strictly on exact BTDB1 Farm Path-1 upgrade affordability ($400 0-x->1-x, $1,500 1-x->2-x, $3,200 2-0/2-1/2-2->3-x in R13..18 with 0 Republics, excluding locked 2-3/2-4 Banks), eliminating Dart/Ace Path-1 leakage while keeping PlaceFarm deferral active (default: False).",
    )
    p.add_argument("--strategy-z", choices=("uncond", "rush", "farm", "macro", "mix", "zero"), default="zero", help="Strategy latent conditioning (default: zero/disabled)")
    p.add_argument("--forbid-farm", action="store_true", help="Clean action-mask ablation forbidding PlaceFarm & ReservePlaceFarm")
    p.add_argument(
        "--forbid-subbrf-farm-p2",
        action="store_true",
        default=False,
        help="Hard action mask forbidding UpgradeP2 & ReserveUpgradeP2 on own BananaFarm slots strictly below BRF (path1 < 4); preserves 4-0 -> 4-1 -> 4-2 BRF.",
    )
    p.add_argument("--disable-reserve", action="store_true", default=True, help="Mask out V5 Reserve actions 18..=23 (default: True)")
    p.add_argument("--enable-reserve", action="store_true", help="Re-enable V5 Reserve actions 18..=23")
    p.add_argument("--wait1-only", action="store_true", default=True, help="Mask out Wait4/Wait12 types 1..=2 for V5-min (default: True)")
    p.add_argument("--enable-multi-wait", action="store_true", help="Re-enable Wait4/Wait12 Semi-MDP macro waits")
    p.add_argument("--rollout-cap-mult", type=float, default=4.0, help="Max rollout buffer multiplier when collecting T awake decisions under --enable-multi-wait (default: 4.0)")
    p.add_argument("--max-game-ticks", type=int, default=0, help="Optional hard cap on simulated env game ticks (0=unlimited)")
    p.add_argument("--max-wall-seconds", type=float, default=0.0, help="Optional wall-clock budget in seconds (0=unlimited)")
    # Fail-fast early stopping for runaway exploiters (Efficiency Pass Item #5; disabled by default)
    p.add_argument(
        "--exploiter-early-stop-wr",
        type=float,
        default=0.0,
        help="Optional fail-fast early-stop WR threshold in [0.88, 1.0] for runaway exploiters (<=0.0 disables; <0.88 raises ValueError for graduation audit integrity).",
    )
    p.add_argument(
        "--exploiter-early-stop-min-upd",
        type=int,
        default=250,
        help="Minimum update index before --exploiter-early-stop-wr streak begins counting (default: 250).",
    )
    p.add_argument(
        "--exploiter-early-stop-streak",
        type=int,
        default=50,
        help="Consecutive post-min-upd updates with WR >= threshold and >=100 completed episodes required to early-stop (default: 50).",
    )
    p.add_argument("--allow-hash-mismatch", action="store_true", help="Warn instead of erroring when checkpoint sim_hash differs from current simulator")
    p.add_argument("--payoff-json", default="", help="Path to eval_v5_scoreboard.py --h2h --out-json payoff matrix")
    p.add_argument(
        "--pfsp-init-weights-json",
        default="",
        help="Optional JSON seeding PFSP regime prior weights (weights, off_weights, mm_weights, long4_weights) and optional regime_scoped / single_cap_{off,l4,mm}.",
    )
    p.add_argument(
        "--pfsp-allow-unknown-keys",
        action="store_true",
        default=False,
        help="Allow unknown/extra opponent names inside --pfsp-init-weights-json weight dicts instead of raising ValueError (default: False, strict).",
    )
    p.add_argument(
        "--pfsp-regime-scoped",
        action="store_true",
        default=False,
        help="Scope nash_adapt PFSP per regime (OFF/L4/MM) via active_mask=(base_p > 0.0) so 0-weight opponents stay strictly at 0.0 probability (default: False).",
    )
    p.add_argument("--pfsp-mode", choices=("uniform", "hard", "var", "nash", "nash_adapt"), default="hard")
    p.add_argument(
        "--pfsp-nash-min-floor",
        type=float,
        default=0.01,
        help="Minimum per-opponent sampling floor for --pfsp-mode nash_adapt (default: 0.01)",
    )
    p.add_argument(
        "--pfsp-nash-single-cap",
        type=float,
        default=0.28,
        help="Maximum single-opponent sampling cap for --pfsp-mode nash_adapt (default: 0.28)",
    )
    p.add_argument(
        "--pfsp-nash-min-explore",
        type=int,
        default=0,
        help="Minimum completed games per opponent before exploration boost stops in --pfsp-mode nash_adapt (0=off, default: 0)",
    )
    p.add_argument(
        "--pfsp-offside-track",
        action="store_true",
        default=False,
        help="Track Offside-specific R1 EMA win rates and feed min(ema_pooled, ema_offside) into nash_adapt PFSP",
    )
    p.add_argument(
        "--pfsp-continuous-severity",
        action="store_true",
        default=False,
        help="Use smooth continuous quadratic severity in nash_adapt PFSP instead of binary is_hard lo>=0.08 crowding wall (default: False).",
    )
    p.add_argument(
        "--pfsp-offside-slots",
        type=int,
        default=0,
        help="Number of PFSP slots (0..K-1) locked to Offside R1-only (forbid_fork=True) with independent Offside vs Multi-Map EMA & Nash sampling (default: 0).",
    )
    p.add_argument(
        "--pfsp-long4-slots",
        type=int,
        default=0,
        help="Number of PFSP slots after offside slots locked round-robin across Long-4 maps (vortex, mondrian, race_track, marsh) with forbid_fork=False and independent Long-4 EMA & Nash sampling (default: 0).",
    )
    p.add_argument("--search-every", type=int, default=0, help="Run Gumbel counterfactual search + distill every N updates (0=off)")
    p.add_argument("--allow-broken-search", action="store_true", help="Deprecated no-op flag retained for backward compatibility")
    p.add_argument("--search-roots", type=int, default=16)
    p.add_argument("--search-pfsp-roots", type=int, default=0, help="Number of PFSP opponent-matched search roots harvested per search window (default: 0)")
    p.add_argument("--search-pfsp-offside-roots", type=int, default=0, help="Guaranteed Offside PFSP root quota out of --search-pfsp-roots per search window (default: 0)")
    p.add_argument("--search-pfsp-long4-roots", type=int, default=0, help="Guaranteed Long-4 PFSP root quota out of --search-pfsp-roots per search window (default: 0)")
    p.add_argument("--search-max-per-map", type=int, default=2, help="Maximum search roots per map within a search window before final-update relaxation (default: 2)")
    p.add_argument("--search-k", type=int, default=8)
    p.add_argument("--search-r", type=int, default=8)
    p.add_argument("--search-h", type=int, default=48)
    p.add_argument("--search-c-scale", type=float, default=0.1, help="Completed-Q sigma c_scale for Head-1 search policy improvement (default: 0.1)")
    p.add_argument("--search-ptr-c-scale", type=float, default=-1.0, help="Completed-Q sigma c_scale for Head-2 pointer search improvement (<=0 inherits --search-c-scale; default: -1.0)")
    p.add_argument("--search-ptr-kl-weight", type=float, default=1.0, help="Soft-KL weight for Head-2 pointer search distillation (default: 1.0)")
    p.add_argument("--search-probe-ptr", action="store_true", default=False, help="Enable Search-v5 Head-2 pointer-alternative probing & Two-Level Completed-Q (default: False)")
    p.add_argument("--search-distill-actor-lr", type=float, default=-1.0, help="Decoupled actor LR for search distillation (<=0 falls back to 0.5*cur_lr; default: -1.0)")
    p.add_argument("--search-distill-critic-lr", type=float, default=-1.0, help="Decoupled critic LR for search distillation (<=0 falls back to 0.5*cur_critic_lr; default: -1.0)")
    p.add_argument("--search-distill-steps", type=int, default=2)
    p.add_argument("--force-macro-probe", action="store_true", default=True)
    # Priority #4 optional RandLock U[14..26] (+Blimps) curriculum
    p.add_argument("--rand-lock", action="store_true", help="Enable optional RandLock U[14..26] (+Blimps) curriculum with ep_locked_feature (1103-dim ckpt, auto-padded to 0.0 on unlocked eval)")
    p.add_argument("--rand-lock-anneal-start", type=int, default=0, help="Update index where RandLock probability begins annealing (default: 0)")
    p.add_argument("--rand-lock-anneal-end", type=int, default=-1, help="Update index where RandLock reaches 0.0 (-1 = auto total_updates - 400; hard >=400 unlocked tail)")
    p.add_argument("--rand-lock-total-updates", type=int, default=0, help="Optional schedule horizon for RandLock (0 = use start_upd + updates)")
    p.add_argument("--rand-lock-min-round", type=int, default=14, help="Minimum per-episode unlock round inclusive (default: 14)")
    p.add_argument("--rand-lock-max-round", type=int, default=26, help="Maximum per-episode unlock round inclusive (default: 26)")
    p.add_argument("--rand-lock-schedule", choices=("cosine", "linear"), default="cosine", help="RandLock annealing schedule (default: cosine)")
    p.add_argument("--rand-lock-min-unlocked-tail", type=int, default=400, help="Minimum final unlocked full-rules updates required at end of RandLock schedule (default: 400)")
    p.add_argument("--rand-lock-no-obs-flag", action="store_true", default=False, help="Keep obs_dim=1102 (do NOT append ep_locked_feature bit) when --rand-lock is enabled")
    p.add_argument("--log-file", default="", help="Optional path to tee full CLI command, sim_hash, and stdout/stderr")
    ns = p.parse_args(argv)
    validate_exploiter_early_stop_config(
        ns.exploiter_early_stop_wr,
        min_upd=ns.exploiter_early_stop_min_upd,
        streak_required=ns.exploiter_early_stop_streak,
    )
    return ns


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
        run_v5_training(args)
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
            run_v5_training(args)
        finally:
            sys.stdout = orig_out
            sys.stderr = orig_err


if __name__ == "__main__":
    _main()
