"""
v4 Unrestricted Coarse-to-Fine Spatial Boosts-Only DFA Policy & Trainer.

Action Space (100% unrestricted legal 2px placement across full 480x640 = 240x320 pitch):
  - Head 1 (`action_type`, 46 actions):
      0=Noop, 1=PlaceDart, 2=PlaceFarm, 3=PlaceAce,
      4..9=Upgrades (Dart P1/P2, Farm P1/P2, Ace P1/P2),
      10=SellFarm, 11=SellDart, 12=CollectBank, 13=CycleAcePath (2.0s RL mask CD),
      14=SMFC, 15=GZ, 16=TowerBoost, 17=BloonBoost,
      18..40=Sends 0..22, 41=Spikes(0.94), 42=Spikes(0.65),
      43=SellAce, 44=ToggleDartTarget, 45=SendGroupedRainbows (send 23).
  - Head 2 (`coarse_cell`, 30x40 = 1,200 16x16px blocks):
      Tower-conditioned geometric pointer dot-product over neutral map cell features,
      masked by exact 19x u64 live legality bitmasks (zero heuristic pruning).
  - Head 3 (`fine_sub`, 8x8 = 64 exact 2x2px sub-pixels inside chosen coarse block):
      Conditioned on (h, chosen_coarse_key, tower_slot), masked by exact 64-bit u64 live mask.

High-Throughput Engine:
  - 2-Half Double-Buffered CPU/GPU Rollout (`_FastStepWorker` overlapping Rayon sim with GPU inference).
  - Single `_PackedSpatialH2DBuffer` memcpy with compact 28-dim P1 globals + GPU obs swap (28x smaller P1 H2D).
  - On-demand sparse `get_spatial_coarse_bits_*_into` + `get_spatial_fine_bits_*_into` (eliminates 1.4 MB/step copy).
  - Fused `P0 + P1_sp` CUDA Graph trunk + O(1) PFSP single-active-opponent snapshot rotation (zero O(L) cliff).
  - Explicit bf16 `torch._VF.gru` + `Adam(fused=True)` + CPU-indexed sparse placement gather (zero PPO syncs).
  - Optional Async Pipelined IMPALA V-trace PPO (`rollout_stream || ppo_stream`, disable via `--no-async-ppo`).
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import glob
import json
import math
import os
import random
import re
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import PackedSequence

import btdb_env

V4_BASE_OBS_DIM = int(getattr(btdb_env, "V4_BASE_OBS_DIM", 994))
V4_OBS_DIM = int(btdb_env.V4_OBS_DIM)                 # 1066
V4_EXTRA_LEAD_FRAC_START = int(getattr(btdb_env, "V4_EXTRA_LEAD_FRAC_START", 994))
V4_EXTRA_ECON_START = int(getattr(btdb_env, "V4_EXTRA_ECON_START", 1058))
V4_P1_COMPACT_DIM = int(getattr(btdb_env, "V4_P1_COMPACT_DIM", 36))
OBS_EXTRA_LEAD_FRAC_DIM = int(getattr(btdb_env, "OBS_EXTRA_LEAD_FRAC_DIM", 64))
OBS_EXTRA_ECON_DIM = int(getattr(btdb_env, "OBS_EXTRA_ECON_DIM", 8))
OBS_EXTRA_DIM = int(getattr(btdb_env, "OBS_EXTRA_DIM", 72))
OBS_GLOBAL_DIM = int(getattr(btdb_env, "GLOBAL_FEAT_DIM", 28))
BLOON_HIST_DIM = int(getattr(btdb_env, "BLOON_HIST_DIM", 96))
PLAYER_TOWERS_DIM = int(getattr(btdb_env, "PLAYER_TOWERS_DIM", 288))
V4_SENT_HIST_OFFSET = int(getattr(btdb_env, "V4_SENT_HIST_OFFSET", 802))
SPATIAL_NUM_TYPES = int(btdb_env.SPATIAL_NUM_TYPES)   # 46
V4_MASK_VERSION = str(getattr(btdb_env, "V4_MASK_VERSION", "unknown"))
SPATIAL_CELLS = int(btdb_env.SPATIAL_CELLS)           # 1200
SPATIAL_W = 30
SPATIAL_H = 40
SPATIAL_WORDS = int(btdb_env.SPATIAL_WORDS)           # 19
SPATIAL_FINE_CELLS = int(btdb_env.SPATIAL_FINE_CELLS) # 64
SPATIAL_FEAT_DIM = int(btdb_env.SPATIAL_FEAT_DIM)     # 11
GPU_MAX_TOWERS = 64                                   # Exact GPU fine-mask cap (>64 falls back to Rust)

_NEG_INF = -1e4
SAFE_TYPE_EXPLORE_EXCLUDED = (10, 11, 16, 17, 41, 42, 43)

RUSH_LOCK_SEND_NAMES: Tuple[str, ...] = (
    "SendSpacedLeads",
    "SendCamoLeads",
    "SendGroupedZebras",
    "SendRegrowRainbows",
    "SendCamoRegrowRainbows",
    "SendGroupedRainbows",
)


def _parse_send_names_from_toml(sends_toml_path: Path) -> List[str]:
    """Parses `[[sends]]` block names in exact send_idx order from `data/sends.toml`."""
    if not sends_toml_path.exists():
        raise FileNotFoundError(f"Missing sends config: {sends_toml_path}")
    raw_names: List[str] = []
    in_send = False
    for raw_line in sends_toml_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line == "[[sends]]":
            in_send = True
            continue
        if line.startswith("["):
            in_send = False
            continue
        if in_send:
            m = re.match(r'^name\s*=\s*"([^"]+)"\s*$', line)
            if m:
                raw_names.append(m.group(1))
                in_send = False
    if not raw_names:
        raise ValueError(f"No [[sends]] entries parsed from {sends_toml_path}")
    return [f"Send{nm}" for nm in raw_names]


def resolve_v4_rush_lock_indices(
    data_dir: str = "data",
    send_names: Tuple[str, ...] = RUSH_LOCK_SEND_NAMES,
) -> Tuple[np.ndarray, List[Tuple[str, int]]]:
    """
    Derives V4 action-type indices for `send_names` from `data/sends.toml` (and cross-checks
    against `btdb_env.V5_ACTION_NAMES` send ordering). Never hardcodes magic action IDs.
    """
    toml_sends = _parse_send_names_from_toml(Path(data_dir) / "sends.toml")
    if hasattr(btdb_env, "V5_ACTION_NAMES"):
        env_sends = [str(n) for n in btdb_env.V5_ACTION_NAMES if str(n).startswith("Send")]
        if env_sends != toml_sends:
            raise RuntimeError(
                f"Send ordering mismatch between {Path(data_dir) / 'sends.toml'} and btdb_env.V5_ACTION_NAMES: "
                f"toml={toml_sends} vs env={env_sends}"
            )
    # V4 send mapping (crates/btdb-py/src/lib.rs): send_idx 0..22 -> action 18..40; send_idx 23 -> action 45.
    name_to_v4_idx: Dict[str, int] = {}
    for send_idx, sname in enumerate(toml_sends):
        if send_idx < 23:
            v4_idx = 18 + send_idx
        elif send_idx == 23:
            v4_idx = 45
        else:
            raise ValueError(f"Unsupported send_idx={send_idx} ({sname}) for V4 spatial action space")
        if not (0 <= v4_idx < SPATIAL_NUM_TYPES):
            raise ValueError(f"Derived V4 action index {v4_idx} out of range [0, {SPATIAL_NUM_TYPES}) for {sname}")
        name_to_v4_idx[sname] = v4_idx

    pairs: List[Tuple[str, int]] = []
    for req_name in send_names:
        if req_name not in name_to_v4_idx:
            raise KeyError(f"Rush-lock send '{req_name}' not found in {Path(data_dir) / 'sends.toml'}: {sorted(name_to_v4_idx)}")
        pairs.append((req_name, name_to_v4_idx[req_name]))
    pairs.sort(key=lambda kv: kv[1])
    indices = np.asarray([idx for _, idx in pairs], dtype=np.int64)
    return indices, pairs


def v4_action_indices_to_send_indices(v4_indices: np.ndarray) -> List[int]:
    """Converts V4 spatial action indices (`18..40`, `45`) into `data/sends.toml` `send_idx` (`0..23`)."""
    out: List[int] = []
    for raw in np.asarray(v4_indices, dtype=np.int64).tolist():
        if 18 <= raw <= 40:
            out.append(int(raw - 18))
        elif raw == 45:
            out.append(23)
        else:
            raise ValueError(f"V4 action index {raw} is not a bloon send action")
    return out


def decode_obs_bf16_round(obs0_u16: np.ndarray) -> np.ndarray:
    """Decodes exact integer `cur_round` from bf16 `obs0[:, 0] = round / 40.0` (exact for R0..R80)."""
    r_f32 = (obs0_u16[:, 0].astype(np.uint32) << 16).view(np.float32)
    return np.rint(r_f32 * 40.0).astype(np.int32)


def compute_rush_lock_prob(
    upd_rel: int,
    total_updates: int,
    prob_start: float,
    prob_end: float,
    anneal_updates: int = 0,
) -> float:
    """Linear rush-lock probability schedule over `anneal_updates` (or `total_updates` when 0)."""
    if anneal_updates > 0:
        if upd_rel >= anneal_updates - 1:
            prog = 1.0
        else:
            prog = float(upd_rel) / float(max(anneal_updates - 1, 1))
    else:
        prog = min(1.0, float(upd_rel) / float(max(total_updates - 1, 1)))
    return float(max(0.0, min(1.0, prob_start + (prob_end - prob_start) * prog)))


def apply_rush_lock_mask_inplace(
    obs0_u16: np.ndarray,
    tm0: np.ndarray,
    tm1: Optional[np.ndarray],
    ext_idx: Optional[np.ndarray],
    ep_locked: np.ndarray,
    until_round: int,
    rush_lock_indices: np.ndarray,
) -> int:
    """
    Masks `rush_lock_indices` to `False` in `tm0` (and matching external `tm1` rows) for every
    episode currently marked locked (`ep_locked[i] == True`) while `cur_round[i] < until_round`.
    Because `tm0`/`tm1` feed `pack.d_tm0`/`pack.d_tm1` -> `tm_in` -> `buf_tmask`, rollout sampling
    and PPO `log_prob`/entropy/KL see the exact same bit-identical masked distribution.
    """
    if until_round <= 0 or rush_lock_indices.size == 0:
        return 0
    cur_round = decode_obs_bf16_round(obs0_u16)
    lock_now = ep_locked & (cur_round < until_round)
    if not np.any(lock_now):
        return 0
    rows0 = np.flatnonzero(lock_now)
    tm0[rows0[:, None], rush_lock_indices] = False
    if tm1 is not None and ext_idx is not None and ext_idx.size > 0:
        lock_ext = lock_now[ext_idx]
        if np.any(lock_ext):
            rows1 = np.flatnonzero(lock_ext)
            tm1[rows1[:, None], rush_lock_indices] = False
    return int(rows0.size)


def build_sim2real_obs_mask(obs_dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """
    Exact real-BTDB1 partial-observability mask for V4 (`1066`-dim):
      - round_all_spawned (3), stall_timer_s (4)
      - opp.cash (16), opp.eco (17), opp.spikes_left (27)
      - opp_towers[0..23] private slots: ability_ready (+8), bank_norm (+10), target_mode (+11)
      - Keeps ALL 72 screen-legal Priority #3 tail dims `[994..1066)` (`64 lead_frac + 8 econ`) UNMASKED (1.0)!
    """
    m = torch.ones((obs_dim,), dtype=dtype, device=device)
    for idx in (3, 4, 16, 17, 27):
        if idx < obs_dim:
            m[idx] = 0.0
    for s in range(24):
        base = 508 + s * 12
        for off in (8, 10, 11):
            if base + off < obs_dim:
                m[base + off] = 0.0
    return m


def apply_sim2real_obs_mask(
    obs: torch.Tensor,
    mask: Optional[torch.Tensor],
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    CUDA-graph-safe partial-observability mask: multiplies `obs` by `mask` while preserving
    opponent Monkey Ace `plane_y` (`508 + s*12 + 10`) whenever `obs[..., 508 + s*12 + 3] > 0.5`
    (Ace plane coordinates are visually observable; only Farm `bank_norm` at `+10` is private).
    """
    if mask is None:
        if out is not None:
            out.copy_(obs)
            return out
        return obs
    res = torch.mul(obs, mask, out=out) if out is not None else (obs * mask)
    if obs.shape[-1] >= 796:
        opp_tw = obs[..., 508:796].view(*obs.shape[:-1], 24, 12)
        res_tw = res[..., 508:796].view(*res.shape[:-1], 24, 12)
        is_ace = opp_tw[..., 3] > 0.5
        res_tw[..., 10] = torch.where(is_ace, opp_tw[..., 10], res_tw[..., 10])
    return res


def _make_safe_type_explore_mask(device: torch.device) -> torch.Tensor:
    """Boolean mask excluding destructive/boost/spike actions from uniform type exploration."""
    m = torch.ones((SPATIAL_NUM_TYPES,), dtype=torch.bool, device=device)
    for idx in SAFE_TYPE_EXPLORE_EXCLUDED:
        if idx < SPATIAL_NUM_TYPES:
            m[idx] = False
    return m


def _make_bit_masks_64(device: torch.device) -> torch.Tensor:
    """Exact int64 bit test masks for bits 0..63 (bit 63 uses signed -2^63 to avoid arithmetic shift UB)."""
    vals = [(1 << i) for i in range(63)] + [-(1 << 63)]
    return torch.tensor(vals, dtype=torch.int64, device=device)


def _make_v4_swap_cols(device: torch.device) -> torch.Tensor:
    """
    Column permutation `[OBS_GLOBAL_DIM..V4_EXTRA_ECON_START)` swapping BOTH P0/P1 AI bloon hists,
    P0/P1 towers, P0/P1 Sent bloon hists, and P0/P1 32+32 `lead_frac` blocks while keeping the
    6 identical map scalars:
      - [28..124):   P0 AI bloons (96)    <->  [124..220):  P1 AI bloons (96)
      - [220..508):  P0 towers (288)      <->  [508..796):  P1 towers (288)
      - [796..802):  6 map geometry scalars (identical)
      - [802..898):  P0 Sent bloons (96)  <->  [898..994):  P1 Sent bloons (96)
      - [994..1026): P0 lead_frac (32)    <->  [1026..1058): P1 lead_frac (32)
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
    lf0 = V4_EXTRA_LEAD_FRAC_START
    lf_half = OBS_EXTRA_LEAD_FRAC_DIM // 2
    lf1 = lf0 + lf_half
    lf2 = lf1 + lf_half
    assert lf2 == V4_EXTRA_ECON_START, f"Expected V4_EXTRA_ECON_START={lf2}, got {V4_EXTRA_ECON_START}"
    cols = (
        list(range(b1, t0))    # P1 AI bloons -> self AI bloons (96)
        + list(range(b0, b1))  # P0 AI bloons -> opp AI bloons (96)
        + list(range(t1, m0))  # P1 towers -> self towers (288)
        + list(range(t0, t1))  # P0 towers -> opp towers (288)
        + list(range(m0, s0))  # 6 map scalars (identical)
        + list(range(s1, s2))  # P1 Sent bloons -> self Sent bloons (96)
        + list(range(s0, s1))  # P0 Sent bloons -> opp Sent bloons (96)
        + list(range(lf1, lf2))  # P1 lead_frac (32) -> self lead_frac (32)
        + list(range(lf0, lf1))  # P0 lead_frac (32) -> opp lead_frac (32)
    )
    assert len(cols) == V4_EXTRA_ECON_START - OBS_GLOBAL_DIM
    return torch.tensor(cols, dtype=torch.int64, device=device)


def reconstruct_v4_p1_from_compact(
    obs_p0: torch.Tensor,
    obs_p1_compact: torch.Tensor,
    swap_cols: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    CUDA-graph-safe GPU reconstruction of exact `(B, 1066)` P1 V4 obs from `(B, 1066)` P0 obs
    and `(B, 36)` compact P1 obs (`28 globals + 8 screen-legal econ scalars`).
    """
    if out is None:
        out = torch.empty_like(obs_p0)
    out[:, :OBS_GLOBAL_DIM].copy_(obs_p1_compact[:, :OBS_GLOBAL_DIM])
    torch.index_select(obs_p0, 1, swap_cols, out=out[:, OBS_GLOBAL_DIM:V4_EXTRA_ECON_START])
    out[:, V4_EXTRA_ECON_START:V4_OBS_DIM].copy_(obs_p1_compact[:, OBS_GLOBAL_DIM:V4_P1_COMPACT_DIM])
    return out


def unpack_u64_bits_1200(bits_i64: torch.Tensor, bit_masks_64: torch.Tensor) -> torch.Tensor:
    """Unpacks `(..., 19)` int64 view of u64 coarse bitmasks into `(..., 1200)` bool tensor on GPU."""
    unpacked = (bits_i64.unsqueeze(-1) & bit_masks_64) != 0
    return unpacked.reshape(*bits_i64.shape[:-1], SPATIAL_WORDS * 64)[..., :SPATIAL_CELLS]


def unpack_u64_bits_64(bits_i64: torch.Tensor, bit_masks_64: torch.Tensor) -> torch.Tensor:
    """Unpacks `(...,)` int64 view of u64 fine bitmask into `(..., 64)` bool tensor on GPU."""
    return (bits_i64.unsqueeze(-1) & bit_masks_64) != 0


def u64_to_i64_view(arr_u64: np.ndarray) -> np.ndarray:
    """Zero-copy numpy view from uint64 to int64 (for PyTorch tensor compatibility)."""
    return arr_u64.view(np.int64)


@torch.jit.script
def _compute_gae_jit(
    rew: torch.Tensor,       # (T, N) f32
    done: torch.Tensor,      # (T, N) f32
    val: torch.Tensor,       # (T, N) f32
    next_val: torch.Tensor,  # (N,) f32
    gamma: float,
    gae_lambda: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    T = rew.shape[0]
    adv = torch.empty_like(rew)
    last_gae = torch.zeros_like(next_val)
    nv = next_val
    for t in range(T - 1, -1, -1):
        nonterm = 1.0 - done[t]
        delta = rew[t] + gamma * nv * nonterm - val[t]
        last_gae = delta + gamma * gae_lambda * nonterm * last_gae
        adv[t] = last_gae
        nv = val[t]
    ret = adv + val
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    return ret, adv


@torch.jit.script
def _compute_gae_masked_jit(
    rew: torch.Tensor,         # (T, N) f32
    done: torch.Tensor,        # (T, N) f32
    val: torch.Tensor,         # (T, N) f32
    next_val: torch.Tensor,    # (N,) f32
    valid_grad: torch.Tensor,  # (T, N) f32 (0.0 on GRU burn-in steps, 1.0 otherwise)
    gamma: float,
    gae_lambda: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    T = rew.shape[0]
    adv = torch.empty_like(rew)
    last_gae = torch.zeros_like(next_val)
    nv = next_val
    for t in range(T - 1, -1, -1):
        nonterm = 1.0 - done[t]
        delta = rew[t] + gamma * nv * nonterm - val[t]
        last_gae = delta + gamma * gae_lambda * nonterm * last_gae
        adv[t] = last_gae
        nv = val[t]
    ret = adv + val
    vg_b = valid_grad > 0.5
    vg_sum = valid_grad.sum()
    if vg_sum > 1.5:
        mean = (adv * valid_grad).sum() / vg_sum
        var = (((adv - mean) * valid_grad).pow(2)).sum() / vg_sum
        adv = torch.where(vg_b, (adv - mean) / (var.sqrt() + 1e-8), torch.zeros_like(adv))
    else:
        adv = torch.zeros_like(adv)
    return ret, adv


@torch.jit.script
def _compute_gae_bce_masked_jit(
    rew: torch.Tensor,         # (T, N) f32
    done: torch.Tensor,        # (T, N) f32
    val: torch.Tensor,         # (T, N) f32
    next_val: torch.Tensor,    # (N,) f32
    valid_grad: torch.Tensor,  # (T, N) f32 (0.0 on GRU burn-in steps, 1.0 otherwise)
    gamma: float,
    gae_lambda: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Burn-in-aware probability-space GAE(lambda) for BCE critic: zeroes adv & excludes burn-in from normalization."""
    T = rew.shape[0]
    y_term = ((rew * 0.1) + 1.0).mul_(0.5).clamp(0.0, 1.0)
    adv = torch.empty_like(rew)
    last_gae = torch.zeros_like(next_val)
    nv = next_val
    for t in range(T - 1, -1, -1):
        d_t = done[t]
        nonterm = 1.0 - d_t
        nv_eff = 0.5 + gamma * (nv - 0.5)
        delta = d_t * y_term[t] + nonterm * nv_eff - val[t]
        last_gae = delta + gamma * gae_lambda * nonterm * last_gae
        adv[t] = last_gae
        nv = val[t]
    ret = (adv + val).clamp(0.0, 1.0)
    vg_b = valid_grad > 0.5
    vg_sum = valid_grad.sum()
    if vg_sum > 1.5:
        mean = (adv * valid_grad).sum() / vg_sum
        var = (((adv - mean) * valid_grad).pow(2)).sum() / vg_sum
        adv = torch.where(vg_b, (adv - mean) / (var.sqrt() + 1e-8), torch.zeros_like(adv))
    else:
        adv = torch.zeros_like(adv)
    return ret, adv


@torch.jit.script
def _compute_vtrace_jit(
    rew: torch.Tensor,       # (T, N) f32
    done: torch.Tensor,      # (T, N) f32
    val: torch.Tensor,       # (T, N) f32  V_t(s)
    next_val: torch.Tensor,  # (N,) f32    V_t(s_T)
    mu_logp: torch.Tensor,   # (T, N) f32  log mu(a|s)
    pi_logp: torch.Tensor,   # (T, N) f32  log pi_t(a|s)
    gamma: float,
    gae_lambda: float,
    rho_bar: float,
    c_bar: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact IMPALA V-trace with GAE-lambda attenuation (reduces identically to GAE(lambda) when pi_t == mu)."""
    T = rew.shape[0]
    log_r = (pi_logp - mu_logp).clamp(-20.0, 20.0)
    ratio = log_r.exp()
    stale_kl = ((ratio - 1.0) - log_r).mean()
    rho = ratio.clamp(max=rho_bar)
    c = ratio.clamp(max=c_bar) * gae_lambda

    non_term = 1.0 - done
    next_vals = torch.empty_like(val)
    if T > 1:
        next_vals[:-1].copy_(val[1:])
    next_vals[-1].copy_(next_val)

    td_raw = rew + gamma * next_vals * non_term - val
    deltas = rho * td_raw
    v_minus_V = torch.empty_like(val)
    acc = torch.zeros_like(next_val)
    for t in range(T - 1, -1, -1):
        acc = deltas[t] + (gamma * non_term[t] * c[t]) * acc
        v_minus_V[t] = acc
    vs = val + v_minus_V

    next_v_minus_V = torch.zeros_like(val)
    if T > 1:
        next_v_minus_V[:-1].copy_(v_minus_V[1:])
    adv = rho * (td_raw + (gamma * gae_lambda) * non_term * next_v_minus_V)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    return vs, adv, stale_kl, rho.mean()


@torch.jit.script
def _compute_gae_bce_jit(
    rew: torch.Tensor,       # (T, N) f32  (terminal +10 / 0 / -10, non-terminal 0)
    done: torch.Tensor,      # (T, N) f32
    val: torch.Tensor,       # (T, N) f32  V_t = sigmoid(z_t) in (0, 1)
    next_val: torch.Tensor,  # (N,) f32    V_T = sigmoid(z_T) in (0, 1)
    gamma: float,
    gae_lambda: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact probability-space GAE(lambda) for BCE critic with neutral-baseline discounting (0.5)."""
    T = rew.shape[0]
    y_term = ((rew * 0.1) + 1.0).mul_(0.5).clamp(0.0, 1.0)
    adv = torch.empty_like(rew)
    last_gae = torch.zeros_like(next_val)
    nv = next_val
    for t in range(T - 1, -1, -1):
        d_t = done[t]
        nonterm = 1.0 - d_t
        nv_eff = 0.5 + gamma * (nv - 0.5)
        delta = d_t * y_term[t] + nonterm * nv_eff - val[t]
        last_gae = delta + gamma * gae_lambda * nonterm * last_gae
        adv[t] = last_gae
        nv = val[t]
    ret = (adv + val).clamp(0.0, 1.0)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    return ret, adv


@torch.jit.script
def _compute_vtrace_bce_jit(
    rew: torch.Tensor,       # (T, N) f32
    done: torch.Tensor,      # (T, N) f32
    val: torch.Tensor,       # (T, N) f32  V_t = sigmoid(z_t) in (0, 1)
    next_val: torch.Tensor,  # (N,) f32
    mu_logp: torch.Tensor,   # (T, N) f32
    pi_logp: torch.Tensor,   # (T, N) f32
    gamma: float,
    gae_lambda: float,
    rho_bar: float,
    c_bar: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact probability-space IMPALA V-trace for BCE critic with neutral-baseline discounting (0.5)."""
    T = rew.shape[0]
    y_term = ((rew * 0.1) + 1.0).mul_(0.5).clamp(0.0, 1.0)
    log_r = (pi_logp - mu_logp).clamp(-20.0, 20.0)
    ratio = log_r.exp()
    stale_kl = ((ratio - 1.0) - log_r).mean()
    rho = ratio.clamp(max=rho_bar)
    c = ratio.clamp(max=c_bar) * gae_lambda

    non_term = 1.0 - done
    next_vals = torch.empty_like(val)
    if T > 1:
        next_vals[:-1].copy_(val[1:])
    next_vals[-1].copy_(next_val)

    nv_eff = 0.5 + gamma * (next_vals - 0.5)
    td_raw = done * y_term + non_term * nv_eff - val
    deltas = rho * td_raw
    v_minus_V = torch.empty_like(val)
    acc = torch.zeros_like(next_val)
    for t in range(T - 1, -1, -1):
        acc = deltas[t] + (gamma * non_term[t] * c[t]) * acc
        v_minus_V[t] = acc
    vs = (val + v_minus_V).clamp(0.0, 1.0)

    next_v_minus_V = torch.zeros_like(val)
    if T > 1:
        next_v_minus_V[:-1].copy_(v_minus_V[1:])
    adv = rho * (td_raw + (gamma * gae_lambda) * non_term * next_v_minus_V)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    return vs, adv, stale_kl, rho.mean()


_FUSED_GRU_CELL = getattr(torch.ops.aten, "_thnn_fused_gru_cell", None)


def _gru_step_fast(gru: nn.GRU, feat_2d: torch.Tensor, hx_2d: torch.Tensor) -> torch.Tensor:
    """Single-timestep GRU via ATen fused cell (faster than cuDNN GRU for T=1 and CUDA-graph-clean)."""
    if _FUSED_GRU_CELL is not None and feat_2d.is_cuda:
        gi = F.linear(feat_2d, gru.weight_ih_l0, gru.bias_ih_l0)
        gh = F.linear(hx_2d, gru.weight_hh_l0, gru.bias_hh_l0)
        return _FUSED_GRU_CELL(gi, gh, hx_2d)[0]
    out, _ = gru(feat_2d.unsqueeze(0), hx_2d.unsqueeze(0))
    return out.squeeze(0)


def _gru_cast_weights(gru: nn.GRU, dtype: torch.dtype) -> List[torch.Tensor]:
    """Pack FP32 master GRU weights into ONE contiguous `dtype` buffer (zero cuDNN compaction copy, true BF16!)."""
    params = gru._flat_weights
    flat = torch.cat([p.reshape(-1) for p in params]).to(dtype)
    out: List[torch.Tensor] = []
    off = 0
    for p in params:
        n = p.numel()
        out.append(flat[off : off + n].view(p.shape))
        off += n
    return out


class SpatialDFAGruPolicy(nn.Module):
    """
    v4 Unrestricted Coarse-to-Fine Spatial Policy (240x320 = 76,800 exact 2px placements).
    """

    def __init__(
        self,
        obs_dim: int = V4_OBS_DIM,
        num_types: int = SPATIAL_NUM_TYPES,
        hidden: int = 512,
        gru_dim: int = 384,
        ptr_dim: int = 64,
        spatial_feat_dim: int = SPATIAL_FEAT_DIM,
        critic_arch: str = "detached_linear",
        vf_loss: str = "mse",
    ):
        super().__init__()
        if critic_arch not in ("detached_linear", "separate_gru"):
            raise ValueError(f"Unknown critic_arch: {critic_arch}")
        if vf_loss not in ("mse", "bce"):
            raise ValueError(f"Unknown vf_loss: {vf_loss}")
        self.obs_dim = obs_dim
        self.num_types = num_types
        self.orig_num_types = int(num_types)
        self.hidden = hidden
        self.gru_dim = gru_dim
        self.ptr_dim = ptr_dim
        self.spatial_feat_dim = spatial_feat_dim
        self.critic_arch = critic_arch
        self.vf_loss = vf_loss
        self.spatial_in_ch = (spatial_feat_dim - 2) + 16
        self.ptr_scale = ptr_dim ** -0.5

        # Trunk (encoder + recurrent GRU + action_type + critic)
        self.enc = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.gru = nn.GRU(hidden, gru_dim, batch_first=False)
        self.actor_type = nn.Linear(gru_dim, num_types)
        if critic_arch == "separate_gru":
            self.critic = None
            self.critic_enc = nn.Sequential(
                nn.Linear(obs_dim, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
            )
            self.critic_gru = nn.GRU(hidden, gru_dim, batch_first=False)
            self.critic_head = nn.Sequential(
                nn.Linear(gru_dim, 256),
                nn.SiLU(),
                nn.Linear(256, 1),
            )
        else:
            self.critic = nn.Linear(gru_dim, 1)
            self.critic_enc = None
            self.critic_gru = None
            self.critic_head = None

        # Stage 2: Per-tower 2D Multi-Frequency Fourier + Residual 2D ConvNet Spatial Encoder (40x30 grid)
        # Replaces flat MLP over raw linear (x, y) — eliminates monotonic boundary-wall extrapolation
        # while giving every tower [Dart, Farm, Ace] a localized 2D track-topology receptive field (~112px).
        self.register_buffer(
            "fourier_freqs",
            torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float32) * math.pi,
            persistent=False,
        )
        # Input channels: (spatial_feat_dim - 2) local geometric features
        #                 [valid, dist, cov55, cov132, straight, bend, ai_mean_frac, farm_clear, sent_mean_frac]
        #               + 16 bounded 2D Fourier features [sin/cos(2^k * pi * x), sin/cos(2^k * pi * y), k=0..3]
        self.spatial_stem = nn.Sequential(
            nn.Conv2d(self.spatial_in_ch, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.spatial_res = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
        )
        self.coarse_keys = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(64, 64, kernel_size=3, padding=1),
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.Conv2d(64, ptr_dim, kernel_size=1),
            )
            for _ in range(3)
        ])
        self.coarse_query = nn.Linear(gru_dim, 3 * ptr_dim)  # [Dart, Farm, Ace]
        self.coarse_gain = nn.Parameter(torch.tensor(0.5))

        # Stage 3: Fine 8x8 (64 exact 2x2px sub-pixels inside chosen coarse block)
        self.tower_emb = nn.Embedding(3, 16)
        self.fine_head = nn.Sequential(
            nn.Linear(gru_dim + ptr_dim + 16, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, SPATIAL_FINE_CELLS),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.enc:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        for name, param in self.gru.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
        nn.init.orthogonal_(self.actor_type.weight, gain=0.05)
        nn.init.zeros_(self.actor_type.bias)
        self.actor_type.bias.data[0] = 2.0  # Healthy initial Noop cadence (~1 act/s)
        self._init_critic_weights()
        for m in self.spatial_stem.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for m in self.spatial_res.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.orthogonal_(m.weight, gain=0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for ck in self.coarse_keys:
            for m in ck.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.orthogonal_(m.weight, gain=0.5)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
        for m in (self.coarse_query, self.fine_head[0], self.fine_head[3]):
            nn.init.orthogonal_(m.weight, gain=0.5)
            nn.init.zeros_(m.bias)

    def _init_critic_weights(self) -> None:
        if self.critic_arch == "separate_gru":
            assert self.critic_enc is not None and self.critic_gru is not None and self.critic_head is not None
            for m in self.critic_enc:
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                    nn.init.zeros_(m.bias)
            for name, param in self.critic_gru.named_parameters():
                if "weight" in name:
                    nn.init.orthogonal_(param)
                elif "bias" in name:
                    nn.init.zeros_(param)
            nn.init.orthogonal_(self.critic_head[0].weight, gain=math.sqrt(2.0))
            nn.init.zeros_(self.critic_head[0].bias)
            out_gain = 0.01 if self.vf_loss == "bce" else 1.0
            nn.init.orthogonal_(self.critic_head[2].weight, gain=out_gain)
            nn.init.zeros_(self.critic_head[2].bias)
        elif self.critic is not None:
            out_gain = 0.01 if self.vf_loss == "bce" else 1.0
            nn.init.orthogonal_(self.critic.weight, gain=out_gain)
            nn.init.zeros_(self.critic.bias)

    @property
    def has_separate_critic(self) -> bool:
        return self.critic_arch == "separate_gru"

    def init_hidden(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.gru_dim, device=device, dtype=dtype)

    def init_critic_hidden(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> Optional[torch.Tensor]:
        if self.critic_arch != "separate_gru":
            return None
        return torch.zeros(1, batch_size, self.gru_dim, device=device, dtype=dtype)

    def value_from_raw(self, raw_val: torch.Tensor) -> torch.Tensor:
        if self.vf_loss == "bce":
            return torch.sigmoid(raw_val.float())
        return raw_val.float()

    def encode_coarse_table(self, map_spatial_table: torch.Tensor) -> torch.Tensor:
        """
        Encodes `(M_maps, 1200, 10)` -> `(M_maps, 3, 1200, ptr_dim)` per-tower normalized 2D ConvNet keys
        using bounded 2D Fourier coordinates + local track geometry (zero linear ramp extrapolation!).
        """
        M = map_spatial_table.shape[0]
        dt = map_spatial_table.dtype
        # Extract x_norm (col 1) and y_norm (col 2), build 16 bounded periodic Fourier features
        x_ang = map_spatial_table[..., 1:2].float() * self.fourier_freqs.float()  # (M, 1200, 4)
        y_ang = map_spatial_table[..., 2:3].float() * self.fourier_freqs.float()  # (M, 1200, 4)
        fourier = torch.cat((x_ang.sin(), x_ang.cos(), y_ang.sin(), y_ang.cos()), dim=-1).to(dt)  # (M, 1200, 16)
        local_geom = torch.cat((map_spatial_table[..., 0:1], map_spatial_table[..., 3:]), dim=-1)  # (M, 1200, F-2)
        feat_2d = torch.cat((local_geom, fourier), dim=-1).view(M, 40, 30, self.spatial_in_ch).permute(0, 3, 1, 2).contiguous()
        h = self.spatial_stem(feat_2d)
        h = F.gelu(h + self.spatial_res(h))
        ks = []
        for ck in self.coarse_keys:
            k_2d = ck(h)  # (M, ptr_dim, 40, 30)
            k_flat = k_2d.permute(0, 2, 3, 1).reshape(M, SPATIAL_CELLS, self.ptr_dim)
            ks.append(F.layer_norm(k_flat, (self.ptr_dim,), eps=1e-5))
        return torch.stack(ks, dim=1)

    def mask_legacy_action_types(self, tmask: torch.Tensor) -> torch.Tensor:
        """Masks out padded action types `[orig_num_types..num_types)` on frozen legacy checkpoints."""
        orig = int(getattr(self, "orig_num_types", self.num_types))
        if orig < self.num_types and not self.training:
            out = tmask.clone()
            out[..., orig:] = False
            return out
        return tmask

    def forward_trunk_step(self, obs: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step rollout forward: `obs (N, obs_dim)`, `h (1, N, gru_dim)` -> `(type_logits, raw_values, h_out, h_new)`."""
        x = self.enc(obs)
        h_out = _gru_step_fast(self.gru, x, h.squeeze(0))
        h_new = h_out.unsqueeze(0)
        type_logits = self.actor_type(h_out)
        if self.critic is not None:
            val = self.critic(h_out).squeeze(-1)
        else:
            val = torch.zeros(obs.shape[0], dtype=h_out.dtype, device=obs.device)
        return type_logits, val, h_out, h_new

    def forward_trunk_step_actor_only(self, obs: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step actor-only rollout forward skipping critic head."""
        x = self.enc(obs)
        h_out = _gru_step_fast(self.gru, x, h.squeeze(0))
        h_new = h_out.unsqueeze(0)
        type_logits = self.actor_type(h_out)
        return type_logits, h_out, h_new

    def forward_critic_step(self, obs_priv: torch.Tensor, hc: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-step dedicated `separate_gru` critic forward -> `(raw_val, hc_new)`."""
        assert self.critic_enc is not None and self.critic_gru is not None and self.critic_head is not None
        xc = self.critic_enc(obs_priv)
        hc_out = _gru_step_fast(self.critic_gru, xc, hc.squeeze(0))
        raw_val = self.critic_head(hc_out).squeeze(-1)
        return raw_val, hc_out.unsqueeze(0)

    def forward_trunk_packed(
        self,
        obs_packed: torch.Tensor,
        batch_sizes_cpu: torch.Tensor,
        h_init: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """PackedSequence PPO forward: `obs_packed (N_tok, obs_dim)` -> `(type_logits, raw_values, h_out)`."""
        x = self.enc(obs_packed)
        packed_in = PackedSequence(x, batch_sizes_cpu, None, None)
        packed_out, _ = self.gru(packed_in, h_init)
        h_out = packed_out.data
        type_logits = self.actor_type(h_out)
        if self.critic is not None:
            val = self.critic(h_out).squeeze(-1)
        else:
            val = torch.zeros(h_out.shape[0], dtype=h_out.dtype, device=h_out.device)
        return type_logits, val, h_out

    def forward_trunk_packed_bf16(
        self,
        obs_packed: torch.Tensor,
        batch_sizes_cpu: torch.Tensor,
        h_init_bf16: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Fast native bf16 PackedSequence forward bypassing PyTorch autocast's fp16 GRU fallback
        (3.1x faster on RTX 5070: 118 ms vs 364 ms for 8 minibatches!).
        """
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x = self.enc(obs_packed)
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        w_bf = _gru_cast_weights(self.gru, torch.bfloat16)
        h_out, _ = torch._VF.gru(
            x,
            batch_sizes_cpu,
            h_init_bf16,
            w_bf,
            self.gru.bias,
            self.gru.num_layers,
            self.gru.dropout,
            self.training,
            self.gru.bidirectional,
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            type_logits = self.actor_type(h_out)
            if self.critic is not None:
                val = self.critic(h_out).squeeze(-1)
            else:
                val = torch.zeros(h_out.shape[0], dtype=h_out.dtype, device=h_out.device)
        return type_logits, val, h_out

    def forward_critic_packed(
        self,
        obs_priv_packed: torch.Tensor,
        batch_sizes_cpu: torch.Tensor,
        hc_init: torch.Tensor,
    ) -> torch.Tensor:
        """PackedSequence dedicated `separate_gru` critic forward -> `raw_val (N_tok,)`."""
        assert self.critic_enc is not None and self.critic_gru is not None and self.critic_head is not None
        xc = self.critic_enc(obs_priv_packed)
        packed_in = PackedSequence(xc, batch_sizes_cpu, None, None)
        packed_out, _ = self.critic_gru(packed_in, hc_init)
        return self.critic_head(packed_out.data).squeeze(-1)

    def forward_critic_packed_bf16(
        self,
        obs_priv_packed: torch.Tensor,
        batch_sizes_cpu: torch.Tensor,
        hc_init_bf16: torch.Tensor,
    ) -> torch.Tensor:
        """Fast native bf16 PackedSequence dedicated `separate_gru` critic forward -> `raw_val (N_tok,)`."""
        assert self.critic_enc is not None and self.critic_gru is not None and self.critic_head is not None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            xc = self.critic_enc(obs_priv_packed)
        if xc.dtype != torch.bfloat16:
            xc = xc.to(torch.bfloat16)
        wc_bf = _gru_cast_weights(self.critic_gru, torch.bfloat16)
        hc_out, _ = torch._VF.gru(
            xc,
            batch_sizes_cpu,
            hc_init_bf16,
            wc_bf,
            self.critic_gru.bias,
            self.critic_gru.num_layers,
            self.critic_gru.dropout,
            self.training,
            self.critic_gru.bidirectional,
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return self.critic_head(hc_out).squeeze(-1)

    def coarse_logits_for_placements(
        self,
        h_place: torch.Tensor,         # (K, gru_dim)
        tower_slots: torch.Tensor,     # (K,) int64 in 0..2
        map_ids: torch.Tensor,         # (K,) int64
        k_table: torch.Tensor,         # (M_maps, 3, 1200, ptr_dim)
    ) -> torch.Tensor:
        """Computes `(K, 1200)` coarse logits ONLY for the `K` placement tokens using tower-specific keys!"""
        q_all = self.coarse_query(h_place).view(-1, 3, self.ptr_dim)
        idx_t = tower_slots.view(-1, 1, 1).expand(-1, 1, self.ptr_dim)
        q = q_all.gather(1, idx_t).squeeze(1)
        q = F.layer_norm(q, (self.ptr_dim,), eps=1e-5)
        scale = self.ptr_scale * self.coarse_gain.clamp(0.05, 4.0)
        if k_table.shape[0] == 1:
            # Zero-copy TensorCore GEMM against L2-resident (3*1200, ptr_dim) keys, then gather tower_slot!
            # Avoids materializing a (K, 1200, ptr_dim) ~40-78 MB gathered tensor + memory-bound bmm per step.
            logits_3 = F.linear(q, k_table[0].reshape(3 * SPATIAL_CELLS, self.ptr_dim)).view(-1, 3, SPATIAL_CELLS)
            idx_c = tower_slots.view(-1, 1, 1).expand(-1, 1, SPATIAL_CELLS)
            return logits_3.gather(1, idx_c).squeeze(1) * scale
        k_sel = k_table[map_ids, tower_slots]
        return torch.bmm(k_sel, q.unsqueeze(-1)).squeeze(-1) * scale

    def fine_logits_for_placements(
        self,
        h_place: torch.Tensor,         # (K, gru_dim)
        tower_slots: torch.Tensor,     # (K,) int64 in 0..2
        map_ids: torch.Tensor,         # (K,) int64
        coarse_cells: torch.Tensor,    # (K,) int64 in 0..1199
        k_table: torch.Tensor,         # (M_maps, 3, 1200, ptr_dim)
    ) -> torch.Tensor:
        """Computes `(K, 64)` exact 2x2px sub-pixel logits conditioned on `(h, tower_coarse_key, tower_slot)`."""
        k_chosen = k_table[map_ids, tower_slots, coarse_cells]
        t_emb = self.tower_emb(tower_slots)
        inp = torch.cat((h_place, k_chosen, t_emb), dim=-1)
        return self.fine_head(inp)


def _masked_sample_only(
    logits: torch.Tensor,
    mask: torch.Tensor,
    greedy: bool = False,
) -> torch.Tensor:
    """Fast sync-free Gumbel-max categorical sampling skipping `log_softmax` (for P1 opponents)."""
    l = logits.float().masked_fill(~mask, -1e9)
    if greedy:
        return l.argmax(dim=-1)
    noise = torch.empty_like(l).exponential_(1.0).clamp_min_(1e-9)
    return (l - noise.log()).argmax(dim=-1)


def _masked_log_softmax_and_sample(
    logits: torch.Tensor,
    mask: torch.Tensor,
    greedy: bool = False,
    explore_eps: float = 0.0,
    explore_allow_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast sync-free masked categorical sampling (Gumbel-max via exponential_) -> `(action, log_mu, log_pi)`.
    When `explore_eps > 0` (and not greedy), samples from the exact off-policy uniform legal-action
    mixture `mu = (1 - eps) * pi + eps / |safe_legal|` and returns BOTH exact `log_mu(a)` (for
    IMPALA V-trace behavior policy) AND exact `log_pi(a)` (for PPO `old_lp` and V-trace target policy).
    """
    l = logits.float().masked_fill(~mask, -1e9)
    log_probs = F.log_softmax(l, dim=-1)
    if greedy:
        act = l.argmax(dim=-1)
        logp = log_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1)
        return act, logp, logp
    if explore_eps > 0.0:
        if explore_allow_mask is not None:
            safe_mask = mask & explore_allow_mask
            has_safe = safe_mask.any(dim=-1, keepdim=True)
            e_mask = torch.where(has_safe, safe_mask, mask)
        else:
            e_mask = mask
        m_f = e_mask.float()
        n_legal = m_f.sum(dim=-1, keepdim=True).clamp_min_(1.0)
        probs_mu = (1.0 - explore_eps) * log_probs.exp() + (explore_eps / n_legal) * m_f
        log_mu_all = probs_mu.clamp_min_(1e-12).log().masked_fill(~mask, -1e9)
        noise = torch.empty_like(log_mu_all).exponential_(1.0).clamp_min_(1e-9)
        act = (log_mu_all - noise.log()).argmax(dim=-1)
        log_mu = log_mu_all.gather(-1, act.unsqueeze(-1)).squeeze(-1)
        log_pi = log_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1)
        return act, log_mu, log_pi
    noise = torch.empty_like(l).exponential_(1.0).clamp_min_(1e-9)
    act = (l - noise.log()).argmax(dim=-1)
    logp = log_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1)
    return act, logp, logp


def _sync_bf16_copy(src: SpatialDFAGruPolicy, dst: SpatialDFAGruPolicy, flatten: bool = False) -> None:
    """
    Fast in-place fp32 -> native bf16 inference weight sync (~0.05 ms).
    NOTE: `flatten=False` by default so CUDA Graph captured pointers into `dst.gru._flat_weights`
    (and `dst.critic_gru._flat_weights`) remain 100% valid across updates! Call with `flatten=True`
    ONCE before graph capture.
    """
    with torch.no_grad():
        for ps, pd in zip(src.parameters(), dst.parameters()):
            pd.data.copy_(ps.data)
        if flatten:
            dst.gru.flatten_parameters()
            if dst.critic_gru is not None:
                dst.critic_gru.flatten_parameters()


def _load_state_dict_inplace(dst: SpatialDFAGruPolicy, state_dict_bf16: Dict[str, torch.Tensor]) -> None:
    """Fail-closed in-place weight copy for PFSP opponent swaps without invalidating CUDA Graph parameter addresses."""
    dst_actor_params = [(n, p) for n, p in dst.named_parameters() if not _is_critic_param(n)]
    expected_keys = {n for n, _ in dst_actor_params}
    provided_actor_keys = {k for k in state_dict_bf16.keys() if not _is_critic_param(k)}
    missing = sorted(expected_keys - provided_actor_keys)
    unexpected = sorted(provided_actor_keys - expected_keys)
    if missing or unexpected:
        raise ValueError(
            f"_load_state_dict_inplace actor key mismatch: missing={missing}, unexpected={unexpected}"
        )
    for name, p in dst_actor_params:
        src = state_dict_bf16[name]
        if tuple(src.shape) != tuple(p.shape):
            raise ValueError(
                f"_load_state_dict_inplace shape mismatch for '{name}': "
                f"src={tuple(src.shape)} != dst={tuple(p.shape)}"
            )
    with torch.no_grad():
        for name, p in dst_actor_params:
            p.data.copy_(state_dict_bf16[name], non_blocking=True)


def _masked_logp_and_ent(
    logits: torch.Tensor,
    mask: torch.Tensor,
    actions: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    l = logits.float().masked_fill(~mask, -1e9)
    log_probs = F.log_softmax(l, dim=-1)
    probs = log_probs.exp()
    logp = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    ent = -(probs * log_probs.clamp_min(-1e6)).sum(dim=-1)
    return logp, ent


def _masked_logp_only(
    logits: torch.Tensor,
    mask: torch.Tensor,
    actions: torch.Tensor,
) -> torch.Tensor:
    l = logits.float().masked_fill(~mask, -1e9)
    log_probs = F.log_softmax(l, dim=-1)
    return log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def act_spatial_batch(
    model: SpatialDFAGruPolicy,
    env: btdb_env.VecOffsideEnv,
    player_idx: int,
    env_indices_map: Optional[np.ndarray],
    obs_gpu: torch.Tensor,
    tmask_gpu: torch.Tensor,
    cbits_cpu_u64: Optional[np.ndarray],
    map_ids_gpu: torch.Tensor,
    k_table: torch.Tensor,
    h: torch.Tensor,
    bit_masks_64: torch.Tensor,
    greedy: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Reference batched inference for `SpatialDFAGruPolicy` (used by `evaluate_spatial`, `run_bc_warmup`, and tests).
    Works both with pre-fetched `cbits_cpu_u64` and with `cbits_cpu_u64=None` (using on-demand Rust lookup).
    """
    B = obs_gpu.shape[0]
    device = obs_gpu.device
    t_logits, val, h_out, h_new = model.forward_trunk_step(obs_gpu, h)

    tmask_eff = model.mask_legacy_action_types(tmask_gpu)
    a_type, logp_t, _ = _masked_log_softmax_and_sample(t_logits, tmask_eff, greedy=greedy)
    at_np = a_type.cpu().numpy()
    ac_np = np.zeros(B, dtype=np.int64)
    af_np = np.zeros(B, dtype=np.int64)
    a_coarse = torch.zeros(B, dtype=torch.int64, device=device)
    a_fine = torch.zeros(B, dtype=torch.int64, device=device)
    chosen_cbits = torch.zeros((B, SPATIAL_WORDS), dtype=torch.int64, device=device)
    chosen_fbits = torch.zeros(B, dtype=torch.int64, device=device)
    joint_logp = logp_t

    local_idx_np = np.flatnonzero((at_np >= 1) & (at_np <= 3))
    if local_idx_np.size > 0:
        slots_np = at_np[local_idx_np] - 1
        place_idx = torch.from_numpy(local_idx_np).to(device, non_blocking=True)
        slots = torch.from_numpy(slots_np).to(device, non_blocking=True)
        mids = map_ids_gpu[place_idx]
        h_p = h_out[place_idx]
        glob_idx_np = local_idx_np if env_indices_map is None else env_indices_map[local_idx_np]

        if cbits_cpu_u64 is not None:
            c_bits_sel_np = np.ascontiguousarray(u64_to_i64_view(cbits_cpu_u64[local_idx_np, slots_np]))
        else:
            c_bits_sel_np = np.empty((local_idx_np.size, SPATIAL_WORDS), dtype=np.int64)
            env.get_spatial_coarse_bits_into(player_idx, glob_idx_np, slots_np, c_bits_sel_np)
        c_bits_sel = torch.from_numpy(c_bits_sel_np).to(device, non_blocking=True)
        c_mask = unpack_u64_bits_1200(c_bits_sel, bit_masks_64)

        c_logits = model.coarse_logits_for_placements(h_p, slots, mids, k_table)
        c_act, logp_c, _ = _masked_log_softmax_and_sample(c_logits, c_mask, greedy=greedy)
        c_act_np = c_act.cpu().numpy()

        f_bits_u64 = env.get_spatial_fine_bits(player_idx, glob_idx_np, slots_np, c_act_np)
        f_bits_gpu = torch.from_numpy(u64_to_i64_view(f_bits_u64)).to(device, non_blocking=True)
        f_mask = unpack_u64_bits_64(f_bits_gpu, bit_masks_64)

        f_logits = model.fine_logits_for_placements(h_p, slots, mids, c_act, k_table)
        f_act, logp_f, _ = _masked_log_softmax_and_sample(f_logits, f_mask, greedy=greedy)
        f_act_np = f_act.cpu().numpy()

        ac_np[local_idx_np] = c_act_np
        af_np[local_idx_np] = f_act_np
        a_coarse[place_idx] = c_act
        a_fine[place_idx] = f_act
        chosen_cbits[place_idx] = c_bits_sel
        chosen_fbits[place_idx] = f_bits_gpu
        joint_logp = logp_t.clone()
        joint_logp[place_idx] = logp_t[place_idx] + logp_c + logp_f

    return at_np, ac_np, af_np, a_type, a_coarse, a_fine, joint_logp, val.float(), h_new, chosen_cbits, chosen_fbits


class _PackedSpatialH2DBuffer:
    """Single contiguous pinned CPU <-> GPU byte buffer for 1-memcpy v4 Spatial step H2D with 28-dim compact P1 globals."""

    def __init__(
        self,
        n_envs: int,
        n_ext: int,
        pin: bool,
        device: torch.device,
    ):
        self.n_envs = n_envs
        self.n_ext = n_ext

        def align16(x: int) -> int:
            return (x + 15) & ~15

        off = 0
        o0_off, o0_sz = off, n_envs * V4_OBS_DIM * 2
        off = align16(off + o0_sz)
        tm0_off, tm0_sz = off, n_envs * SPATIAL_NUM_TYPES
        off = align16(off + tm0_sz)
        dn_off, dn_sz = off, n_envs * 4
        off = align16(off + dn_sz)
        mid_off, mid_sz = off, n_envs * 8
        off = align16(off + mid_sz)
        if n_ext > 0:
            o1_off, o1_sz = off, n_ext * V4_P1_COMPACT_DIM * 2
            off = align16(off + o1_sz)
            tm1_off, tm1_sz = off, n_ext * SPATIAL_NUM_TYPES
            off = align16(off + tm1_sz)
        else:
            o1_off = o1_sz = tm1_off = tm1_sz = 0

        self.h_pack = torch.zeros((off,), dtype=torch.uint8, pin_memory=pin)
        self.d_pack = torch.zeros((off,), dtype=torch.uint8, device=device)

        self.h_o0 = self.h_pack[o0_off : o0_off + o0_sz].view(torch.uint16).view(n_envs, V4_OBS_DIM)
        self.d_o0 = self.d_pack[o0_off : o0_off + o0_sz].view(torch.bfloat16).view(n_envs, V4_OBS_DIM)
        self.np_o0 = self.h_o0.numpy()

        self.h_tm0 = self.h_pack[tm0_off : tm0_off + tm0_sz].view(torch.bool).view(n_envs, SPATIAL_NUM_TYPES)
        self.d_tm0 = self.d_pack[tm0_off : tm0_off + tm0_sz].view(torch.bool).view(n_envs, SPATIAL_NUM_TYPES)
        self.np_tm0 = self.h_tm0.numpy()
        self.d_tm0.fill_(True)

        self.h_done = self.h_pack[dn_off : dn_off + dn_sz].view(torch.float32).view(n_envs)
        self.d_done = self.d_pack[dn_off : dn_off + dn_sz].view(torch.float32).view(n_envs)
        self.np_done = self.h_done.numpy()

        self.h_mids = self.h_pack[mid_off : mid_off + mid_sz].view(torch.int64).view(n_envs)
        self.d_mids = self.d_pack[mid_off : mid_off + mid_sz].view(torch.int64).view(n_envs)
        self.np_mids = self.h_mids.numpy()

        if n_ext > 0:
            self.h_o1 = self.h_pack[o1_off : o1_off + o1_sz].view(torch.uint16).view(n_ext, V4_P1_COMPACT_DIM)
            self.d_o1 = self.d_pack[o1_off : o1_off + o1_sz].view(torch.bfloat16).view(n_ext, V4_P1_COMPACT_DIM)
            self.np_o1 = self.h_o1.numpy()

            self.h_tm1 = self.h_pack[tm1_off : tm1_off + tm1_sz].view(torch.bool).view(n_ext, SPATIAL_NUM_TYPES)
            self.d_tm1 = self.d_pack[tm1_off : tm1_off + tm1_sz].view(torch.bool).view(n_ext, SPATIAL_NUM_TYPES)
            self.np_tm1 = self.h_tm1.numpy()
            self.d_tm1.fill_(True)
        else:
            self.h_o1 = self.d_o1 = self.np_o1 = None
            self.h_tm1 = self.d_tm1 = self.np_tm1 = None

        self.np_r0 = np.zeros((n_envs,), dtype=np.float32)
        self.np_rounds = np.zeros((n_envs,), dtype=np.int32)
        self.np_winners = np.zeros((n_envs,), dtype=np.int32)

    def copy_h2d(self, non_blocking: bool = True) -> None:
        self.d_pack.copy_(self.h_pack, non_blocking=non_blocking)


class _SpatialTrunkRunner:
    """
    Captures (or runs eagerly on CPU/--no-cuda-graph) the fixed-shape Stage-1 spatial rollout step:
      1. GPU-side 28-dim -> 802-dim P1 obs reconstruction (zero CPU P1 bloon/tower copy!)
      2. In-graph `h *= (1 - done)` hidden-state reset (zero per-step `done_idx` H2D syncs!)
      3. Fused `P0 + P1_sp` live forward pass through `pol_inf` + Gumbel-max `a_type` + `logp_t[:N]` + `val[:N]`
      4. Single-active-opponent `P1_pfsp` forward pass through `opp_inf` + Gumbel-max `a_type` (skipping critic & log_softmax!)
      5. Copies all `a_type` into a single contiguous `(N + n_ext,)` GPU tensor for ONE D2H sync!
    """

    def __init__(
        self,
        pol_inf: SpatialDFAGruPolicy,
        opp_inf: Optional[SpatialDFAGruPolicy],
        pack: _PackedSpatialH2DBuffer,
        h_live: torch.Tensor,                 # (1, N_h + n_sp_h, G) inf_dtype
        h_pfsp: Optional[torch.Tensor],       # (1, n_pfsp_h, G) inf_dtype or None
        ext_idx_gpu: Optional[torch.Tensor],  # (n_ext_h,) int64
        swap_cols: torch.Tensor,              # (774,) int64
        n_sp: int,
        n_pfsp: int,
        use_cuda_graph: bool,
        inf_dtype: torch.dtype,
        dual_sp: bool = False,
        type_explore_eps: float = 0.0,
        hc_live: Optional[torch.Tensor] = None,
        sim2real_mask: Optional[torch.Tensor] = None,
        bc_ref_model: Optional[SpatialDFAGruPolicy] = None,
        h_bc: Optional[torch.Tensor] = None,
        opp_inf_alt: Optional[SpatialDFAGruPolicy] = None,
        d_pfsp_slot_is_alt: Optional[torch.Tensor] = None,
        safe_type_explore_mask: Optional[torch.Tensor] = None,
        pfsp_sim2real_mask: Optional[torch.Tensor] = None,
        d_opp_use_s2r: Optional[torch.Tensor] = None,
        d_opp_alt_use_s2r: Optional[torch.Tensor] = None,
    ):
        self.pol_inf = pol_inf
        self.opp_inf = opp_inf
        self.opp_inf_alt = opp_inf_alt
        self.d_pfsp_slot_is_alt = d_pfsp_slot_is_alt
        self.pack = pack
        self.h_live = h_live
        self.hc_live = hc_live
        self.h_pfsp = h_pfsp
        self.bc_ref_model = bc_ref_model
        self.h_bc = h_bc
        self.sim2real_mask = sim2real_mask
        self.pfsp_sim2real_mask = pfsp_sim2real_mask if pfsp_sim2real_mask is not None else sim2real_mask
        self.d_opp_use_s2r = d_opp_use_s2r
        self.d_opp_alt_use_s2r = d_opp_alt_use_s2r
        self.safe_type_explore_mask = safe_type_explore_mask
        self.ext_idx_gpu = ext_idx_gpu
        self.swap_cols = swap_cols
        self.n_p0 = pack.n_envs
        self.n_ext = pack.n_ext
        self.type_explore_eps = float(type_explore_eps)
        self.n_sp = n_sp
        self.n_pfsp = n_pfsp
        self.n_live = self.n_p0 + n_sp
        self.dual_sp = bool(dual_sp) and (n_sp > 0)
        self.n_learn = self.n_live if self.dual_sp else self.n_p0
        self.inf_dtype = inf_dtype
        device = pack.d_pack.device

        self.sp_env_idx_gpu = ext_idx_gpu[:n_sp].contiguous() if (ext_idx_gpu is not None and n_sp > 0) else None
        self.pf_env_idx_gpu = ext_idx_gpu[n_sp:].contiguous() if (ext_idx_gpu is not None and n_pfsp > 0) else None

        # Static workspace tensors (CUDA-graph-safe)
        self.obs1_full = torch.empty((self.n_ext, V4_OBS_DIM), dtype=inf_dtype, device=device) if self.n_ext > 0 else None
        self.obs_live = torch.empty((self.n_live, V4_OBS_DIM), dtype=inf_dtype, device=device) if n_sp > 0 else None
        self.obs_actor_live = torch.empty((self.n_live, V4_OBS_DIM), dtype=inf_dtype, device=device) if sim2real_mask is not None else None
        self.obs_actor_pfsp = torch.empty((n_pfsp, V4_OBS_DIM), dtype=inf_dtype, device=device) if (self.pfsp_sim2real_mask is not None and n_pfsp > 0) else None
        self.tm_live = torch.empty((self.n_live, SPATIAL_NUM_TYPES), dtype=torch.bool, device=device) if n_sp > 0 else None
        self.keep_live = torch.empty((1, self.n_live, 1), dtype=inf_dtype, device=device)
        self.keep_pfsp = torch.empty((1, n_pfsp, 1), dtype=inf_dtype, device=device) if n_pfsp > 0 else None

        # Outputs read by sparse Stage-2/3 and rollout buffer writer
        self.d_at_all = torch.empty((self.n_p0 + self.n_ext,), dtype=torch.int64, device=device)
        self.d_logp_t0 = torch.empty((self.n_learn,), dtype=torch.float32, device=device)
        self.d_logp_pi_t0 = torch.empty((self.n_learn,), dtype=torch.float32, device=device)
        self.d_val0 = torch.empty((self.n_learn,), dtype=torch.float32, device=device)
        self.d_h_out_live = torch.empty((self.n_live, pol_inf.gru_dim), dtype=inf_dtype, device=device)
        self.d_h_out_pfsp = torch.empty((n_pfsp, opp_inf.gru_dim), dtype=inf_dtype, device=device) if (n_pfsp > 0 and opp_inf is not None) else None
        self.d_mids_live = torch.empty((self.n_live,), dtype=torch.int64, device=device)
        self.d_mids_pfsp = torch.empty((n_pfsp,), dtype=torch.int64, device=device) if n_pfsp > 0 else None

        self.graph: Optional[torch.cuda.CUDAGraph] = None
        self.store_graph: Optional[torch.cuda.CUDAGraph] = None
        self._step_idx: Optional[torch.Tensor] = None
        self._store_fn = None
        if use_cuda_graph and device.type == "cuda":
            saved_hl = h_live.clone()
            saved_hc = hc_live.clone() if hc_live is not None else None
            saved_hp = h_pfsp.clone() if h_pfsp is not None else None
            saved_hbc = h_bc.clone() if h_bc is not None else None
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(3):
                    self._body()
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.empty_cache()

            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph), torch.no_grad():
                self._body()

            h_live.copy_(saved_hl)
            if hc_live is not None and saved_hc is not None:
                hc_live.copy_(saved_hc)
            if h_pfsp is not None and saved_hp is not None:
                h_pfsp.copy_(saved_hp)
            if h_bc is not None and saved_hbc is not None:
                h_bc.copy_(saved_hbc)

    def bind_store_buffers(
        self,
        buf_obs_h: torch.Tensor,
        buf_tmask_h: torch.Tensor,
        buf_mids_h: torch.Tensor,
        buf_at_h: torch.Tensor,
        buf_logp_h: torch.Tensor,
        buf_val_h: torch.Tensor,
        buf_fbits_h: torch.Tensor,
        buf_ac_h: torch.Tensor,
        buf_af_h: torch.Tensor,
        use_cuda_graph: bool,
        buf_logp_c_h: Optional[torch.Tensor] = None,
        buf_logp_f_h: Optional[torch.Tensor] = None,
        buf_pi_logp_h: Optional[torch.Tensor] = None,
        buf_pi_logp_c_h: Optional[torch.Tensor] = None,
    ) -> None:
        """Captures all Stage-1 rollout buffer writes into ONE CUDA Graph (sharing act graph pool)."""
        device = self.pack.d_pack.device
        n_learn = self.n_learn
        self._step_idx = torch.zeros((1,), dtype=torch.int64, device=device)
        zero_row = torch.zeros((1, n_learn), dtype=torch.int64, device=device)
        zero_f32_row = torch.zeros((1, n_learn), dtype=torch.float32, device=device)
        step_idx = self._step_idx
        pack = self.pack
        src_obs = self.obs_live if (self.dual_sp and self.obs_live is not None) else pack.d_o0
        src_tm = self.tm_live if (self.dual_sp and self.tm_live is not None) else pack.d_tm0
        src_mids = self.d_mids_live if self.dual_sp else pack.d_mids

        def _store_body() -> None:
            o_src = src_obs if src_obs.dtype == buf_obs_h.dtype else src_obs.to(buf_obs_h.dtype)
            buf_obs_h.index_copy_(0, step_idx, o_src.unsqueeze(0))
            buf_tmask_h.index_copy_(0, step_idx, src_tm.unsqueeze(0))
            buf_mids_h.index_copy_(0, step_idx, src_mids.unsqueeze(0))
            buf_at_h.index_copy_(0, step_idx, self.d_at_all[:n_learn].unsqueeze(0))
            buf_logp_h.index_copy_(0, step_idx, self.d_logp_t0.unsqueeze(0))
            buf_val_h.index_copy_(0, step_idx, self.d_val0.unsqueeze(0))
            buf_fbits_h.index_copy_(0, step_idx, zero_row)
            buf_ac_h.index_copy_(0, step_idx, zero_row)
            buf_af_h.index_copy_(0, step_idx, zero_row)
            if buf_logp_c_h is not None:
                buf_logp_c_h.index_copy_(0, step_idx, zero_f32_row)
            if buf_logp_f_h is not None:
                buf_logp_f_h.index_copy_(0, step_idx, zero_f32_row)
            if buf_pi_logp_h is not None:
                buf_pi_logp_h.index_copy_(0, step_idx, self.d_logp_pi_t0.unsqueeze(0))
            if buf_pi_logp_c_h is not None:
                buf_pi_logp_c_h.index_copy_(0, step_idx, zero_f32_row)
            step_idx.add_(1)

        self._store_fn = _store_body
        if use_cuda_graph and device.type == "cuda" and self.graph is not None:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(2):
                    step_idx.zero_()
                    _store_body()
            torch.cuda.current_stream().wait_stream(s)
            step_idx.zero_()
            self.store_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.store_graph, pool=self.graph.pool()), torch.no_grad():
                _store_body()
            step_idx.zero_()

    def reset_store_step(self) -> None:
        if self._step_idx is not None:
            self._step_idx.zero_()

    @torch.no_grad()
    def run_store(self) -> None:
        if self.store_graph is not None:
            self.store_graph.replay()
        elif self._store_fn is not None:
            self._store_fn()

    def _body(self) -> None:
        pack = self.pack
        n_p0 = self.n_p0
        n_sp = self.n_sp
        n_pfsp = self.n_pfsp
        o0 = pack.d_o0 if pack.d_o0.dtype == self.inf_dtype else pack.d_o0.to(self.inf_dtype)

        keep0 = (1.0 - pack.d_done).to(self.inf_dtype).view(1, n_p0, 1)
        self.keep_live[:, :n_p0, :].copy_(keep0)
        self.d_mids_live[:n_p0].copy_(pack.d_mids)

        if self.n_ext > 0:
            o1_c = pack.d_o1 if pack.d_o1.dtype == self.inf_dtype else pack.d_o1.to(self.inf_dtype)
            p0_ext = o0 if self.n_ext == n_p0 else o0.index_select(0, self.ext_idx_gpu)
            reconstruct_v4_p1_from_compact(p0_ext, o1_c, self.swap_cols, out=self.obs1_full)

        if n_sp > 0:
            self.obs_live[:n_p0].copy_(o0)
            self.obs_live[n_p0:].copy_(self.obs1_full[:n_sp])
            self.tm_live[:n_p0].copy_(pack.d_tm0)
            self.tm_live[n_p0:].copy_(pack.d_tm1[:n_sp])
            self.keep_live[:, n_p0:, :].copy_(keep0.index_select(1, self.sp_env_idx_gpu))
            self.d_mids_live[n_p0:].copy_(pack.d_mids.index_select(0, self.sp_env_idx_gpu))
            obs_in_priv = self.obs_live
            tm_in = self.tm_live
        else:
            obs_in_priv = o0
            tm_in = pack.d_tm0

        if self.sim2real_mask is not None and self.obs_actor_live is not None:
            apply_sim2real_obs_mask(obs_in_priv, self.sim2real_mask, out=self.obs_actor_live)
            obs_in_actor = self.obs_actor_live
        else:
            obs_in_actor = obs_in_priv

        n_learn = self.n_learn
        h_in_live = self.h_live * self.keep_live
        if self.pol_inf.has_separate_critic and self.hc_live is not None:
            t_logits_live, h_out_live, h_new_live = self.pol_inf.forward_trunk_step_actor_only(obs_in_actor, h_in_live)
            hc_in_live = self.hc_live * self.keep_live[:, :n_learn, :]
            raw_val_learn, hc_new_live = self.pol_inf.forward_critic_step(obs_in_priv[:n_learn], hc_in_live)
            self.hc_live.copy_(hc_new_live)
            val_learn = self.pol_inf.value_from_raw(raw_val_learn)
        else:
            t_logits_live, raw_val_live, h_out_live, h_new_live = self.pol_inf.forward_trunk_step(obs_in_actor, h_in_live)
            val_learn = self.pol_inf.value_from_raw(raw_val_live[:n_learn])
        self.h_live.copy_(h_new_live)
        self.d_h_out_live.copy_(h_out_live)
        self.d_val0.copy_(val_learn.float())

        if self.bc_ref_model is not None and self.h_bc is not None:
            h_bc_in = self.h_bc * self.keep_live[:, :n_learn, :]
            _, _, h_bc_new = self.bc_ref_model.forward_trunk_step_actor_only(obs_in_actor[:n_learn], h_bc_in)
            self.h_bc.copy_(h_bc_new)

        if self.dual_sp:
            # Dual-learner self-play: single fused log_softmax + sample for ALL (P0 + P1_sp) learners!
            at_l, lp_mu_l, lp_pi_l = _masked_log_softmax_and_sample(
                t_logits_live,
                tm_in,
                greedy=False,
                explore_eps=self.type_explore_eps,
                explore_allow_mask=self.safe_type_explore_mask,
            )
            self.d_at_all[:n_learn].copy_(at_l)
            self.d_logp_t0.copy_(lp_mu_l)
            self.d_logp_pi_t0.copy_(lp_pi_l)
        else:
            # Compute log_softmax ONLY for P0 learners ([:n_p0]), sample-only for P1_sp ([n_p0:])!
            at0, lp_mu0, lp_pi0 = _masked_log_softmax_and_sample(
                t_logits_live[:n_p0],
                tm_in[:n_p0],
                greedy=False,
                explore_eps=self.type_explore_eps,
                explore_allow_mask=self.safe_type_explore_mask,
            )
            self.d_at_all[:n_p0].copy_(at0)
            self.d_logp_t0.copy_(lp_mu0)
            self.d_logp_pi_t0.copy_(lp_pi0)
            if n_sp > 0:
                at_sp = _masked_sample_only(t_logits_live[n_p0:], tm_in[n_p0:], greedy=False)
                self.d_at_all[n_p0 : n_p0 + n_sp].copy_(at_sp)

        if n_pfsp > 0 and self.opp_inf is not None:
            self.keep_pfsp.copy_(keep0.index_select(1, self.pf_env_idx_gpu))
            self.d_mids_pfsp.copy_(pack.d_mids.index_select(0, self.pf_env_idx_gpu))
            h_in_pf = self.h_pfsp * self.keep_pfsp
            obs_pf_raw = self.obs1_full[n_sp:]
            if self.pfsp_sim2real_mask is not None and self.obs_actor_pfsp is not None:
                apply_sim2real_obs_mask(obs_pf_raw, self.pfsp_sim2real_mask, out=self.obs_actor_pfsp)
                obs_pf_0 = (
                    torch.where(self.d_opp_use_s2r, self.obs_actor_pfsp, obs_pf_raw)
                    if self.d_opp_use_s2r is not None
                    else self.obs_actor_pfsp
                )
                obs_pf_1 = (
                    torch.where(self.d_opp_alt_use_s2r, self.obs_actor_pfsp, obs_pf_raw)
                    if self.d_opp_alt_use_s2r is not None
                    else obs_pf_0
                )
            else:
                obs_pf_0 = obs_pf_raw
                obs_pf_1 = obs_pf_raw
            if self.opp_inf_alt is not None and self.d_pfsp_slot_is_alt is not None:
                tl_0, ho_0, hn_0 = self.opp_inf.forward_trunk_step_actor_only(obs_pf_0, h_in_pf)
                tl_1, ho_1, hn_1 = self.opp_inf_alt.forward_trunk_step_actor_only(obs_pf_1, h_in_pf)
                m2 = self.d_pfsp_slot_is_alt.unsqueeze(-1)
                t_logits_pf = torch.where(m2, tl_1, tl_0)
                h_out_pf = torch.where(m2, ho_1, ho_0)
                h_new_pf = torch.where(m2.unsqueeze(0), hn_1, hn_0)
            else:
                t_logits_pf, h_out_pf, h_new_pf = self.opp_inf.forward_trunk_step_actor_only(obs_pf_0, h_in_pf)
            self.h_pfsp.copy_(h_new_pf)
            self.d_h_out_pfsp.copy_(h_out_pf)
            at_pf = _masked_sample_only(t_logits_pf, pack.d_tm1[n_sp:], greedy=False)
            self.d_at_all[n_p0 + n_sp :].copy_(at_pf)

    @torch.no_grad()
    def run(self) -> None:
        if self.graph is not None:
            self.graph.replay()
        else:
            self._body()


class _SpatialFineMaskTables:
    """Static GPU tables for 100% bit-exact GPU `fine_mask_for_cell` computation inside fused CUDA Graphs."""

    def __init__(self, fine_static_i64: np.ndarray, geom_f32: np.ndarray, device: torch.device):
        self.fine_static = torch.from_numpy(np.ascontiguousarray(fine_static_i64)).to(device=device, dtype=torch.int64)
        M = int(geom_f32.shape[0])
        self.num_maps = M
        gx = (np.arange(SPATIAL_CELLS, dtype=np.int64) % SPATIAL_W).astype(np.float32)
        gy = (np.arange(SPATIAL_CELLS, dtype=np.int64) // SPATIAL_W).astype(np.float32)
        sx = ((np.arange(SPATIAL_FINE_CELLS, dtype=np.int64) % 8).astype(np.float32)) + 0.5
        sy = ((np.arange(SPATIAL_FINE_CELLS, dtype=np.int64) // 8).astype(np.float32)) + 0.5
        cell_xy0 = np.empty((M, SPATIAL_CELLS, 2), dtype=np.float32)
        sub_off = np.empty((M, SPATIAL_FINE_CELLS, 2), dtype=np.float32)
        for m in range(M):
            cw, ch, sw, sh = float(geom_f32[m, 0]), float(geom_f32[m, 1]), float(geom_f32[m, 2]), float(geom_f32[m, 3])
            cell_xy0[m, :, 0] = gx * cw
            cell_xy0[m, :, 1] = gy * ch
            sub_off[m, :, 0] = sx * sw
            sub_off[m, :, 1] = sy * sh
        self.cell_xy0 = torch.from_numpy(cell_xy0).to(device=device)
        self.sub_off = torch.from_numpy(sub_off).to(device=device)


def _compute_fine_mask_gpu(
    mids: torch.Tensor,            # (K,) int64
    slots: torch.Tensor,           # (K,) int64 in 0..2
    cact: torch.Tensor,            # (K,) int64 in 0..1199
    towers: torch.Tensor,          # (K, MAX_T, 3) float32 [tx, ty, min_d2] (min_d2=-1.0 for empty)
    tables: _SpatialFineMaskTables,
    bit_masks_64: torch.Tensor,    # (64,) int64
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact vectorized GPU replica of Rust `SpatialGrid::fine_mask_for_cell` (zero CPU round-trip!)."""
    if tables.num_maps == 1:
        static_bits = tables.fine_static[0, slots, cact]
        c0 = tables.cell_xy0[0].index_select(0, cact)
        soff = tables.sub_off[0].unsqueeze(0)
    else:
        static_bits = tables.fine_static[mids, slots, cact]
        c0 = tables.cell_xy0[mids, cact]
        soff = tables.sub_off.index_select(0, mids)
    static_mask = unpack_u64_bits_64(static_bits, bit_masks_64)
    px = c0[:, 0:1] + soff[:, :, 0]
    py = c0[:, 1:2] + soff[:, :, 1]
    dx = px.unsqueeze(2) - towers[:, :, 0].unsqueeze(1)
    dy = py.unsqueeze(2) - towers[:, :, 1].unsqueeze(1)
    blocked = ((dx * dx + dy * dy) < towers[:, :, 2].unsqueeze(1)).any(dim=2)
    f_mask = static_mask & (~blocked)
    fbits = (f_mask.to(torch.int64) * bit_masks_64).sum(dim=-1)
    return f_mask, fbits


class _PackedStage2Buffer:
    """Packs `(idx, slots, cbits, towers)` into ONE contiguous pinned+GPU uint8 buffer (1 single H2D memcpy!)."""

    def __init__(self, cap: int, max_t: int, pin: bool, device: torch.device):
        self.cap = int(cap)
        self.max_t = int(max_t)
        b_idx = self.cap * 8
        b_slots = self.cap * 8
        b_cbits = self.cap * SPATIAL_WORDS * 8
        b_towers = self.cap * self.max_t * 3 * 4
        total_b = b_idx + b_slots + b_cbits + b_towers

        self.h_raw = torch.empty((total_b,), dtype=torch.uint8, pin_memory=pin)
        self.d_raw = torch.empty((total_b,), dtype=torch.uint8, device=device)

        off0 = 0
        off1 = off0 + b_idx
        off2 = off1 + b_slots
        off3 = off2 + b_cbits
        off4 = off3 + b_towers

        self.h_idx = self.h_raw[off0:off1].view(torch.int64).view(self.cap)
        self.h_slots = self.h_raw[off1:off2].view(torch.int64).view(self.cap)
        self.h_cbits = self.h_raw[off2:off3].view(torch.int64).view(self.cap, SPATIAL_WORDS)
        self.h_towers = self.h_raw[off3:off4].view(torch.float32).view(self.cap, self.max_t, 3)

        self.d_idx = self.d_raw[off0:off1].view(torch.int64).view(self.cap)
        self.d_slots = self.d_raw[off1:off2].view(torch.int64).view(self.cap)
        self.d_cbits = self.d_raw[off2:off3].view(torch.int64).view(self.cap, SPATIAL_WORDS)
        self.d_towers = self.d_raw[off3:off4].view(torch.float32).view(self.cap, self.max_t, 3)

        self.np_idx = self.h_idx.numpy()
        self.np_slots = self.h_slots.numpy()
        self.np_cbits = self.h_cbits.numpy()
        self.np_towers = self.h_towers.numpy()

        # Seed valid dummy values
        self.np_idx.fill(0)
        self.np_slots.fill(0)
        self.np_cbits.fill(0)
        self.np_cbits[:, 0] = 1
        self.np_towers.fill(0.0)
        self.np_towers[:, :, 2] = -1.0
        self.copy_h2d(non_blocking=False)

    def copy_h2d(self, non_blocking: bool = True) -> None:
        self.d_raw.copy_(self.h_raw, non_blocking=non_blocking)


class _SparsePlacementScratch:
    """Pre-allocated pinned CPU + GPU scratch buffers for zero-allocation sparse Stage-2/3 placement sampling."""

    def __init__(self, max_k: int, pin: bool, device: torch.device):
        self.max_k = max(max_k, 1)
        self.h_idx = torch.empty((self.max_k,), dtype=torch.int64, pin_memory=pin)
        self.h_slots = torch.empty((self.max_k,), dtype=torch.int64, pin_memory=pin)
        self.h_cbits = torch.empty((self.max_k, SPATIAL_WORDS), dtype=torch.int64, pin_memory=pin)
        self.h_fbits = torch.empty((self.max_k,), dtype=torch.int64, pin_memory=pin)
        self.h_cact = torch.empty((self.max_k,), dtype=torch.int64, pin_memory=pin)
        self.h_fact = torch.empty((self.max_k,), dtype=torch.int64, pin_memory=pin)

        self.np_idx = self.h_idx.numpy()
        self.np_slots = self.h_slots.numpy()
        self.np_cbits = self.h_cbits.numpy()
        self.np_fbits = self.h_fbits.numpy()
        self.np_cact = self.h_cact.numpy()
        self.np_fact = self.h_fact.numpy()

        self.d_idx = torch.empty((self.max_k,), dtype=torch.int64, device=device)
        self.d_slots = torch.empty((self.max_k,), dtype=torch.int64, device=device)
        self.d_cbits = torch.empty((self.max_k, SPATIAL_WORDS), dtype=torch.int64, device=device)
        self.d_fbits = torch.empty((self.max_k,), dtype=torch.int64, device=device)


class _SpatialCoarseFineGraphs:
    """
    Captures fixed-capacity padded Stage-2 (Coarse) and Stage-3 (Fine) spatial placement sampling
    for BOTH `pol_inf` (P0 + P1_sp) and `opp_inf` (P1_pfsp) into CUDA Graphs!
    When `fine_tables` is provided, fuses Stage-2 + exact GPU `fine_mask_for_cell` + Stage-3 into
    ONE SINGLE CUDA Graph per bucket (small + large) with 1 packed H2D and 1 packed D2H, completely
    eliminating the Stage-3 GPU<->CPU sync round-trip (256 fewer WDDM syncs per update)!
    """

    def __init__(
        self,
        pol_inf: SpatialDFAGruPolicy,
        opp_inf: Optional[SpatialDFAGruPolicy],
        tr: _SpatialTrunkRunner,
        sl: _SparsePlacementScratch,
        sp: Optional[_SparsePlacementScratch],
        d_k_tab_live: torch.Tensor,
        d_k_tab_opp: Optional[torch.Tensor],
        bit_masks_64: torch.Tensor,
        cap_live: int,
        cap_pf: int,
        use_cuda_graph: bool,
        cap_live_small: int = 0,
        cap_pf_small: int = 0,
        fine_tables: Optional[_SpatialFineMaskTables] = None,
        max_towers: int = GPU_MAX_TOWERS,
        coarse_explore_eps: float = 0.0,
        opp_inf_alt: Optional[SpatialDFAGruPolicy] = None,
        d_k_tab_opp_alt: Optional[torch.Tensor] = None,
        d_pfsp_slot_is_alt: Optional[torch.Tensor] = None,
    ):
        self.cap_live = int(cap_live)
        self.cap_pf = int(cap_pf) if (sp is not None and opp_inf is not None and d_k_tab_opp is not None) else 0
        self.cap_live_small = int(cap_live_small) if (0 < int(cap_live_small) < self.cap_live) else 0
        self.cap_pf_small = min(int(cap_pf_small), self.cap_pf) if (self.cap_live_small > 0 and self.cap_pf > 0 and int(cap_pf_small) > 0) else 0
        self.max_towers = int(max_towers)
        self.coarse_explore_eps = float(coarse_explore_eps)
        self.enabled = False
        self.small_enabled = False
        self.fused_enabled = False
        self.small_fused_enabled = False
        self.coarse_graph: Optional[torch.cuda.CUDAGraph] = None
        self.fine_graph: Optional[torch.cuda.CUDAGraph] = None
        self.small_coarse_graph: Optional[torch.cuda.CUDAGraph] = None
        self.small_fine_graph: Optional[torch.cuda.CUDAGraph] = None
        self.fused_graph: Optional[torch.cuda.CUDAGraph] = None
        self.small_fused_graph: Optional[torch.cuda.CUDAGraph] = None
        self.bkt_live_large: Optional[_PackedStage2Buffer] = None
        self.bkt_pf_large: Optional[_PackedStage2Buffer] = None
        self.bkt_live_small: Optional[_PackedStage2Buffer] = None
        self.bkt_pf_small: Optional[_PackedStage2Buffer] = None
        if (not use_cuda_graph) or (tr.graph is None) or (self.cap_live <= 0):
            return

        device = d_k_tab_live.device
        inf_dt = d_k_tab_live.dtype
        cl = self.cap_live
        cp = self.cap_pf

        # Static intermediate & output tensors for CUDA Graph capture (shared by small + large buckets!)
        self.d_h_p_live = torch.empty((cl, pol_inf.gru_dim), dtype=inf_dt, device=device)
        self.d_mids_p_live = torch.empty((cl,), dtype=torch.int64, device=device)
        self.d_cact_live = torch.empty((cl,), dtype=torch.int64, device=device)
        self.d_logp_c_live = torch.empty((cl,), dtype=torch.float32, device=device)
        self.d_logp_pi_c_live = torch.empty((cl,), dtype=torch.float32, device=device)
        self.d_fact_live = torch.empty((cl,), dtype=torch.int64, device=device)
        self.d_logp_f_live = torch.empty((cl,), dtype=torch.float32, device=device)
        self.d_fbits_live = torch.empty((cl,), dtype=torch.int64, device=device)
        # Packed contiguous D2H output: (cl, 3) -> [c_act, f_act, fb_valid] in ONE single memcpy!
        self.d_out_live = torch.empty((cl, 3), dtype=torch.int64, device=device)
        self.h_out_live = torch.empty((cl, 3), dtype=torch.int64, pin_memory=True)
        self.np_out_live = self.h_out_live.numpy()

        if cp > 0 and opp_inf is not None:
            self.d_h_p_pf = torch.empty((cp, opp_inf.gru_dim), dtype=inf_dt, device=device)
            self.d_mids_p_pf = torch.empty((cp,), dtype=torch.int64, device=device)
            self.d_cact_pf = torch.empty((cp,), dtype=torch.int64, device=device)
            self.d_fact_pf = torch.empty((cp,), dtype=torch.int64, device=device)
            self.d_out_pf = torch.empty((cp, 2), dtype=torch.int64, device=device)
            self.h_out_pf = torch.empty((cp, 2), dtype=torch.int64, pin_memory=True)
            self.np_out_pf = self.h_out_pf.numpy()
        else:
            self.d_h_p_pf = self.d_mids_p_pf = self.d_cact_pf = self.d_fact_pf = None
            self.d_out_pf = self.h_out_pf = self.np_out_pf = None

        pool = tr.graph.pool()

        if fine_tables is not None:
            # Capture ONE fused Coarse + GPU-fine-mask + Fine CUDA Graph per bucket!
            def _capture_fused(
                bkt_l: _PackedStage2Buffer,
                bkt_p: Optional[_PackedStage2Buffer],
            ) -> torch.cuda.CUDAGraph:
                b_l = bkt_l.cap
                b_p = bkt_p.cap if bkt_p is not None else 0
                idx_l_v = bkt_l.d_idx
                slots_l_v = bkt_l.d_slots
                cbits_l_v = bkt_l.d_cbits
                towers_l_v = bkt_l.d_towers
                h_p_l_v = self.d_h_p_live[:b_l]
                mids_l_v = self.d_mids_p_live[:b_l]
                cact_l_v = self.d_cact_live[:b_l]
                lpc_l_v = self.d_logp_c_live[:b_l]
                lpc_pi_l_v = self.d_logp_pi_c_live[:b_l]
                fact_l_v = self.d_fact_live[:b_l]
                lpf_l_v = self.d_logp_f_live[:b_l]
                fbits_l_v = self.d_fbits_live[:b_l]
                out_l_v = self.d_out_live[:b_l]

                if b_p > 0 and bkt_p is not None and self.d_h_p_pf is not None and self.d_out_pf is not None:
                    idx_p_v = bkt_p.d_idx
                    slots_p_v = bkt_p.d_slots
                    cbits_p_v = bkt_p.d_cbits
                    towers_p_v = bkt_p.d_towers
                    h_p_p_v = self.d_h_p_pf[:b_p]
                    mids_p_v = self.d_mids_p_pf[:b_p]
                    out_p_v = self.d_out_pf[:b_p]
                else:
                    idx_p_v = slots_p_v = cbits_p_v = towers_p_v = None
                    h_p_p_v = mids_p_v = out_p_v = None

                def _fused_body() -> None:
                    torch.index_select(tr.d_h_out_live, 0, idx_l_v, out=h_p_l_v)
                    torch.index_select(tr.d_mids_live, 0, idx_l_v, out=mids_l_v)
                    c_mask_l = unpack_u64_bits_1200(cbits_l_v, bit_masks_64)
                    c_logits_l = pol_inf.coarse_logits_for_placements(h_p_l_v, slots_l_v, mids_l_v, d_k_tab_live)
                    c_act_l, lp_c_l, lp_pi_c_l = _masked_log_softmax_and_sample(
                        c_logits_l, c_mask_l, greedy=False, explore_eps=self.coarse_explore_eps
                    )
                    f_mask_l, fbits_l = _compute_fine_mask_gpu(
                        mids_l_v, slots_l_v, c_act_l, towers_l_v, fine_tables, bit_masks_64
                    )
                    f_logits_l = pol_inf.fine_logits_for_placements(
                        h_p_l_v, slots_l_v, mids_l_v, c_act_l, d_k_tab_live
                    )
                    f_act_l, lp_f_l, _ = _masked_log_softmax_and_sample(f_logits_l, f_mask_l, greedy=False)
                    cact_l_v.copy_(c_act_l)
                    lpc_l_v.copy_(lp_c_l)
                    lpc_pi_l_v.copy_(lp_pi_c_l)
                    fact_l_v.copy_(f_act_l)
                    lpf_l_v.copy_(lp_f_l)
                    fbits_l_v.copy_(fbits_l)
                    out_l_v[:, 0].copy_(c_act_l)
                    out_l_v[:, 1].copy_(f_act_l)
                    out_l_v[:, 2].copy_((fbits_l != 0).to(torch.int64))

                    if b_p > 0 and opp_inf is not None and d_k_tab_opp is not None:
                        torch.index_select(tr.d_h_out_pfsp, 0, idx_p_v, out=h_p_p_v)
                        torch.index_select(tr.d_mids_pfsp, 0, idx_p_v, out=mids_p_v)
                        c_mask_p = unpack_u64_bits_1200(cbits_p_v, bit_masks_64)
                        c_logits_p = opp_inf.coarse_logits_for_placements(h_p_p_v, slots_p_v, mids_p_v, d_k_tab_opp)
                        if opp_inf_alt is not None and d_k_tab_opp_alt is not None and d_pfsp_slot_is_alt is not None:
                            is_alt_p = d_pfsp_slot_is_alt.index_select(0, idx_p_v).unsqueeze(-1)
                            c_logits_p_alt = opp_inf_alt.coarse_logits_for_placements(h_p_p_v, slots_p_v, mids_p_v, d_k_tab_opp_alt)
                            c_logits_p = torch.where(is_alt_p, c_logits_p_alt, c_logits_p)
                        c_act_p = _masked_sample_only(c_logits_p, c_mask_p, greedy=False)
                        f_mask_p, _ = _compute_fine_mask_gpu(
                            mids_p_v, slots_p_v, c_act_p, towers_p_v, fine_tables, bit_masks_64
                        )
                        f_logits_p = opp_inf.fine_logits_for_placements(
                            h_p_p_v, slots_p_v, mids_p_v, c_act_p, d_k_tab_opp
                        )
                        if opp_inf_alt is not None and d_k_tab_opp_alt is not None and d_pfsp_slot_is_alt is not None:
                            f_logits_p_alt = opp_inf_alt.fine_logits_for_placements(
                                h_p_p_v, slots_p_v, mids_p_v, c_act_p, d_k_tab_opp_alt
                            )
                            f_logits_p = torch.where(is_alt_p, f_logits_p_alt, f_logits_p)
                        f_act_p = _masked_sample_only(f_logits_p, f_mask_p, greedy=False)
                        out_p_v[:, 0].copy_(c_act_p)
                        out_p_v[:, 1].copy_(f_act_p)

                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s), torch.no_grad():
                    for _ in range(3):
                        _fused_body()
                torch.cuda.current_stream().wait_stream(s)

                fg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(fg, pool=pool), torch.no_grad():
                    _fused_body()
                return fg

            self.bkt_live_large = _PackedStage2Buffer(cl, self.max_towers, pin=True, device=device)
            self.bkt_pf_large = _PackedStage2Buffer(cp, self.max_towers, pin=True, device=device) if cp > 0 else None
            self.fused_graph = _capture_fused(self.bkt_live_large, self.bkt_pf_large)
            self.fused_enabled = True
            self.enabled = True
            if self.cap_live_small > 0:
                self.bkt_live_small = _PackedStage2Buffer(self.cap_live_small, self.max_towers, pin=True, device=device)
                self.bkt_pf_small = _PackedStage2Buffer(self.cap_pf_small, self.max_towers, pin=True, device=device) if self.cap_pf_small > 0 else None
                self.small_fused_graph = _capture_fused(self.bkt_live_small, self.bkt_pf_small)
                self.small_fused_enabled = True
                self.small_enabled = True
            return

        # Legacy 2-graph fallback when `fine_tables` is None (preserves compatibility with older callers/tests)
        sl.d_idx[:cl].zero_()
        sl.d_slots[:cl].zero_()
        sl.d_cbits[:cl].zero_()
        sl.d_cbits[:cl, 0].fill_(1)
        sl.d_fbits[:cl].fill_(1)
        if cp > 0 and sp is not None:
            sp.d_idx[:cp].zero_()
            sp.d_slots[:cp].zero_()
            sp.d_cbits[:cp].zero_()
            sp.d_cbits[:cp, 0].fill_(1)
            sp.d_fbits[:cp].fill_(1)

        def _capture_pair(b_l: int, b_p: int) -> Tuple[torch.cuda.CUDAGraph, torch.cuda.CUDAGraph]:
            idx_l_v = sl.d_idx[:b_l]
            slots_l_v = sl.d_slots[:b_l]
            cbits_l_v = sl.d_cbits[:b_l]
            fbits_l_v = sl.d_fbits[:b_l]
            h_p_l_v = self.d_h_p_live[:b_l]
            mids_l_v = self.d_mids_p_live[:b_l]
            cact_l_v = self.d_cact_live[:b_l]
            lpc_l_v = self.d_logp_c_live[:b_l]
            lpc_pi_l_v = self.d_logp_pi_c_live[:b_l]
            fact_l_v = self.d_fact_live[:b_l]
            lpf_l_v = self.d_logp_f_live[:b_l]

            if b_p > 0 and sp is not None and self.d_h_p_pf is not None:
                idx_p_v = sp.d_idx[:b_p]
                slots_p_v = sp.d_slots[:b_p]
                cbits_p_v = sp.d_cbits[:b_p]
                fbits_p_v = sp.d_fbits[:b_p]
                h_p_p_v = self.d_h_p_pf[:b_p]
                mids_p_v = self.d_mids_p_pf[:b_p]
                cact_p_v = self.d_cact_pf[:b_p]
                fact_p_v = self.d_fact_pf[:b_p]
            else:
                idx_p_v = slots_p_v = cbits_p_v = fbits_p_v = None
                h_p_p_v = mids_p_v = cact_p_v = fact_p_v = None

            def _coarse_body() -> None:
                torch.index_select(tr.d_h_out_live, 0, idx_l_v, out=h_p_l_v)
                torch.index_select(tr.d_mids_live, 0, idx_l_v, out=mids_l_v)
                c_mask_l = unpack_u64_bits_1200(cbits_l_v, bit_masks_64)
                c_logits_l = pol_inf.coarse_logits_for_placements(h_p_l_v, slots_l_v, mids_l_v, d_k_tab_live)
                c_act_l, lp_c_l, lp_pi_c_l = _masked_log_softmax_and_sample(
                    c_logits_l, c_mask_l, greedy=False, explore_eps=self.coarse_explore_eps
                )
                cact_l_v.copy_(c_act_l)
                lpc_l_v.copy_(lp_c_l)
                lpc_pi_l_v.copy_(lp_pi_c_l)
                if b_p > 0 and opp_inf is not None and d_k_tab_opp is not None:
                    torch.index_select(tr.d_h_out_pfsp, 0, idx_p_v, out=h_p_p_v)
                    torch.index_select(tr.d_mids_pfsp, 0, idx_p_v, out=mids_p_v)
                    c_mask_p = unpack_u64_bits_1200(cbits_p_v, bit_masks_64)
                    c_logits_p = opp_inf.coarse_logits_for_placements(h_p_p_v, slots_p_v, mids_p_v, d_k_tab_opp)
                    if opp_inf_alt is not None and d_k_tab_opp_alt is not None and d_pfsp_slot_is_alt is not None:
                        is_alt_p = d_pfsp_slot_is_alt.index_select(0, idx_p_v).unsqueeze(-1)
                        c_logits_p_alt = opp_inf_alt.coarse_logits_for_placements(h_p_p_v, slots_p_v, mids_p_v, d_k_tab_opp_alt)
                        c_logits_p = torch.where(is_alt_p, c_logits_p_alt, c_logits_p)
                    c_act_p = _masked_sample_only(c_logits_p, c_mask_p, greedy=False)
                    cact_p_v.copy_(c_act_p)

            def _fine_body() -> None:
                f_mask_l = unpack_u64_bits_64(fbits_l_v, bit_masks_64)
                f_logits_l = pol_inf.fine_logits_for_placements(
                    h_p_l_v, slots_l_v, mids_l_v, cact_l_v, d_k_tab_live
                )
                f_act_l, lp_f_l, _ = _masked_log_softmax_and_sample(f_logits_l, f_mask_l, greedy=False)
                fact_l_v.copy_(f_act_l)
                lpf_l_v.copy_(lp_f_l)
                if b_p > 0 and opp_inf is not None and d_k_tab_opp is not None:
                    f_mask_p = unpack_u64_bits_64(fbits_p_v, bit_masks_64)
                    f_logits_p = opp_inf.fine_logits_for_placements(
                        h_p_p_v, slots_p_v, mids_p_v, cact_p_v, d_k_tab_opp
                    )
                    if opp_inf_alt is not None and d_k_tab_opp_alt is not None and d_pfsp_slot_is_alt is not None:
                        is_alt_p = d_pfsp_slot_is_alt.index_select(0, idx_p_v).unsqueeze(-1)
                        f_logits_p_alt = opp_inf_alt.fine_logits_for_placements(
                            h_p_p_v, slots_p_v, mids_p_v, cact_p_v, d_k_tab_opp_alt
                        )
                        f_logits_p = torch.where(is_alt_p, f_logits_p_alt, f_logits_p)
                    f_act_p = _masked_sample_only(f_logits_p, f_mask_p, greedy=False)
                    fact_p_v.copy_(f_act_p)

            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(3):
                    _coarse_body()
                    _fine_body()
            torch.cuda.current_stream().wait_stream(s)

            cg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cg, pool=pool), torch.no_grad():
                _coarse_body()
            fg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(fg, pool=pool), torch.no_grad():
                _fine_body()
            return cg, fg

        self.coarse_graph, self.fine_graph = _capture_pair(cl, cp)
        self.enabled = True
        if self.cap_live_small > 0:
            self.small_coarse_graph, self.small_fine_graph = _capture_pair(self.cap_live_small, self.cap_pf_small)
            self.small_enabled = True


class _FastStepWorker:
    """Lightweight persistent worker thread for 2-half double-buffered CPU Rust env stepping."""

    def __init__(self, fn):
        self._fn = fn
        self._go = threading.Event()
        self._done = threading.Event()
        self._args = None
        self._res = 0
        self._err: Optional[BaseException] = None
        self._stop = False
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self) -> None:
        while True:
            self._go.wait()
            if self._stop:
                return
            self._go.clear()
            try:
                self._res = self._fn(*self._args)
                self._err = None
            except BaseException as e:
                self._err = e
            self._done.set()

    def submit(self, *args) -> None:
        self._args = args
        self._done.clear()
        self._go.set()

    def wait(self) -> int:
        self._done.wait()
        if self._err is not None:
            raise self._err
        return self._res

    def close(self) -> None:
        self._stop = True
        self._go.set()
        self._t.join(timeout=2.0)


def _clone_opt_state_to_cpu(opt: torch.optim.Optimizer) -> dict:
    """Deep-copy optimizer state_dict onto CPU so background checkpoint saves never race with live CUDA Adam."""
    sd = opt.state_dict()
    state_cpu = {}
    for k, v in sd["state"].items():
        if isinstance(v, dict):
            state_cpu[k] = {
                sk: (sv.detach().cpu().clone() if isinstance(sv, torch.Tensor) else sv)
                for sk, sv in v.items()
            }
        elif isinstance(v, torch.Tensor):
            state_cpu[k] = v.detach().cpu().clone()
        else:
            state_cpu[k] = v
    pg_copy = [dict(pg) for pg in sd["param_groups"]]
    return {"state": state_cpu, "param_groups": pg_copy}


def _natural_ckpt_key(path_str: str) -> Tuple[int, str]:
    m = re.search(r"_c(\d+)(?:\D|$)", Path(path_str).stem)
    return (int(m.group(1)) if m else -1, path_str)


def _is_critic_param(name: str) -> bool:
    return name.startswith(("critic.", "critic_enc.", "critic_gru.", "critic_head."))


def _make_adamw_param_groups(
    named_params: List[Tuple[str, nn.Parameter]],
    lr: float,
    weight_decay: float,
) -> List[dict]:
    """2-group AdamW parameter split excluding 1D tensors, biases, LayerNorm/GroupNorm, and coarse_gain from weight decay."""
    decay: List[nn.Parameter] = []
    no_decay: List[nn.Parameter] = []
    for name, p in named_params:
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias") or ("norm" in name.lower()) or (name == "coarse_gain"):
            no_decay.append(p)
        else:
            decay.append(p)
    groups: List[dict] = []
    if decay:
        groups.append({"params": decay, "lr": lr, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
    return groups


def save_spatial_checkpoint(
    path: str,
    model: SpatialDFAGruPolicy,
    optimizer: torch.optim.Optimizer,
    update: int,
    extra: Optional[dict] = None,
    optimizer_critic: Optional[torch.optim.Optimizer] = None,
    sim_hash: str = "",
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": "v4_spatial",
        "obs_dim": model.obs_dim,
        "spatial_feat_dim": model.spatial_feat_dim,
        "num_types": model.num_types,
        "hidden": model.hidden,
        "gru_dim": model.gru_dim,
        "ptr_dim": model.ptr_dim,
        "critic_arch": model.critic_arch,
        "vf_loss": model.vf_loss,
        "v4_mask_version": V4_MASK_VERSION,
        "sim_hash": sim_hash,
        "update": update,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    if optimizer_critic is not None:
        payload["optimizer_critic"] = optimizer_critic.state_dict()
    if extra:
        payload.update(extra)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _adapt_spatial_state_dict(
    sd: Dict[str, torch.Tensor],
    target_obs_dim: int = V4_OBS_DIM,
    target_spatial_feat_dim: int = SPATIAL_FEAT_DIM,
    target_num_types: int = SPATIAL_NUM_TYPES,
    padded_type_bias: float = -1e4,
) -> Dict[str, torch.Tensor]:
    """
    Compatibility adapter for legacy checkpoints:
      - Pads `enc.0.weight` (and `critic_enc.0.weight` if present) columns `[old_obs..target_obs_dim)` with zeros.
      - Inserts zero channel(s) into `spatial_stem.0.weight` between old local_geom channels and the 16 Fourier
        channels so new spatial channels (e.g. col 10 `sent_mean_frac`) start with exact zero weight.
      - Zero-pads `actor_type.weight` rows `[old_types..target_num_types)` and initializes padded
        `actor_type.bias[old_types..target_num_types)` to `padded_type_bias` (`-1e4` for frozen eval/league
        checkpoints so untrained action 45 has exact 0.0 probability; `-6.0` for trainable warm-starts so
        the policy starts near-zero while still receiving smooth gradients).
    """
    out = dict(sd)
    for key in ("enc.0.weight", "critic_enc.0.weight"):
        w_enc = out.get(key)
        if w_enc is not None and w_enc.shape[1] < target_obs_dim:
            pad = torch.zeros(
                (w_enc.shape[0], target_obs_dim - w_enc.shape[1]),
                dtype=w_enc.dtype,
                device=w_enc.device,
            )
            out[key] = torch.cat((w_enc, pad), dim=1).contiguous()

    target_in_ch = (target_spatial_feat_dim - 2) + 16
    w_stem = out.get("spatial_stem.0.weight")
    if w_stem is not None and w_stem.shape[1] < target_in_ch:
        old_in_ch = w_stem.shape[1]
        n_fourier = 16
        old_local = old_in_ch - n_fourier
        new_local = target_in_ch - n_fourier
        if old_local >= 0 and new_local > old_local:
            pad_ch = torch.zeros(
                (w_stem.shape[0], new_local - old_local, w_stem.shape[2], w_stem.shape[3]),
                dtype=w_stem.dtype,
                device=w_stem.device,
            )
            out["spatial_stem.0.weight"] = torch.cat(
                (w_stem[:, :old_local], pad_ch, w_stem[:, old_local:]), dim=1
            ).contiguous()

    w_type = out.get("actor_type.weight")
    if w_type is not None and w_type.shape[0] < target_num_types:
        pad_w = torch.zeros(
            (target_num_types - w_type.shape[0], w_type.shape[1]),
            dtype=w_type.dtype,
            device=w_type.device,
        )
        out["actor_type.weight"] = torch.cat((w_type, pad_w), dim=0).contiguous()

    b_type = out.get("actor_type.bias")
    if b_type is not None and b_type.shape[0] < target_num_types:
        pad_b = torch.full(
            (target_num_types - b_type.shape[0],),
            float(padded_type_bias),
            dtype=b_type.dtype,
            device=b_type.device,
        )
        out["actor_type.bias"] = torch.cat((b_type, pad_b), dim=0).contiguous()
    return out


def load_spatial_model(
    path: str,
    device: torch.device,
    target_obs_dim: int = V4_OBS_DIM,
    target_spatial_feat_dim: int = SPATIAL_FEAT_DIM,
    target_num_types: int = SPATIAL_NUM_TYPES,
    critic_arch: Optional[str] = None,
    vf_loss: Optional[str] = None,
    expected_sim_hash: str = "",
    allow_hash_mismatch: bool = False,
    for_training: bool = False,
) -> Tuple[SpatialDFAGruPolicy, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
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
    ckpt_mask_ver = str(ckpt.get("v4_mask_version", "") or "")
    if ckpt_mask_ver != V4_MASK_VERSION:
        msg = (
            f"v4_mask_version mismatch for {path}: ckpt='{ckpt_mask_ver or '<missing>'}' != "
            f"env='{V4_MASK_VERSION}'"
        )
        if allow_hash_mismatch:
            print(f"[WARN] {msg} (--allow-hash-mismatch enabled)", file=sys.stderr, flush=True)
        else:
            raise ValueError(f"{msg} (pass --allow-hash-mismatch to override)")
    ckpt_obs_dim = int(ckpt.get("obs_dim", target_obs_dim))
    sd_raw = ckpt["model"]
    ckpt_sp_dim = int(ckpt.get("spatial_feat_dim", 0))
    if ckpt_sp_dim <= 0 and "spatial_stem.0.weight" in sd_raw:
        ckpt_sp_dim = int(sd_raw["spatial_stem.0.weight"].shape[1]) - 16 + 2
    w_type_raw = sd_raw.get("actor_type.weight")
    orig_num_types = (
        int(w_type_raw.shape[0])
        if w_type_raw is not None
        else int(ckpt.get("num_types", target_num_types))
    )
    ckpt_num_types = int(ckpt.get("num_types", orig_num_types))
    obs_dim = max(ckpt_obs_dim, target_obs_dim)
    sp_dim = max(ckpt_sp_dim, target_spatial_feat_dim)
    num_types = max(ckpt_num_types, target_num_types)

    ckpt_critic_arch = str(
        ckpt.get("critic_arch")
        or ("separate_gru" if any(k.startswith("critic_gru.") for k in sd_raw) else "detached_linear")
    )
    ckpt_vf_loss = str(ckpt.get("vf_loss", "mse"))
    use_critic_arch = critic_arch if critic_arch is not None else ckpt_critic_arch
    use_vf_loss = vf_loss if vf_loss is not None else ckpt_vf_loss

    model = SpatialDFAGruPolicy(
        obs_dim=obs_dim,
        num_types=num_types,
        hidden=int(ckpt.get("hidden", 512)),
        gru_dim=int(ckpt.get("gru_dim", 384)),
        ptr_dim=int(ckpt.get("ptr_dim", 64)),
        spatial_feat_dim=sp_dim,
        critic_arch=use_critic_arch,
        vf_loss=use_vf_loss,
    ).to(device)
    sd_adapted = _adapt_spatial_state_dict(
        sd_raw,
        target_obs_dim=obs_dim,
        target_spatial_feat_dim=sp_dim,
        target_num_types=num_types,
        padded_type_bias=(-6.0 if for_training else -1e4),
    )
    if use_critic_arch != ckpt_critic_arch:
        sd_actor_only = {k: v for k, v in sd_adapted.items() if not _is_critic_param(k)}
        incompatible = model.load_state_dict(sd_actor_only, strict=False)
        non_critic_missing = [k for k in incompatible.missing_keys if not _is_critic_param(k)]
        if non_critic_missing or incompatible.unexpected_keys:
            raise RuntimeError(
                f"Actor weight mismatch when loading {path} into critic_arch={use_critic_arch}: "
                f"missing={non_critic_missing}, unexpected={incompatible.unexpected_keys}"
            )
    else:
        model.load_state_dict(sd_adapted)
        if use_vf_loss != ckpt_vf_loss:
            model._init_critic_weights()
    model.orig_num_types = num_types if for_training else orig_num_types
    return model, ckpt


@torch.no_grad()
def evaluate_spatial(
    model: SpatialDFAGruPolicy,
    data_dir: str,
    map_paths: List[str],
    device: torch.device,
    eval_modes: List[Tuple[str, int, int]],
    n_games: int = 24,
    frame_skip: int = 6,
    max_ticks: int = 20000,
    greedy: bool = False,
    sim2real: bool = False,
) -> Dict[str, Tuple[float, float, int]]:
    """Fast batched GPU evaluation across scripted bots + drills -> `{label: (wr%, avg_round, completed)}`."""
    model.eval()
    bit_masks_64 = _make_bit_masks_64(device)
    results: Dict[str, Tuple[float, float, int]] = {}
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    sim2real_mask = build_sim2real_obs_mask(model.obs_dim, device, amp_dtype) if sim2real else None
    eval_inf = SpatialDFAGruPolicy(
        model.obs_dim, model.num_types, model.hidden, model.gru_dim, model.ptr_dim, model.spatial_feat_dim,
        critic_arch=model.critic_arch, vf_loss=model.vf_loss,
    ).to(device, dtype=amp_dtype).eval()
    _sync_bf16_copy(model, eval_inf, flatten=True)

    for label, mode, start_round in eval_modes:
        env = btdb_env.VecOffsideEnv(
            data_dir, n_games, frame_skip, max_ticks, mode, 0.0, False, map_paths, 0, True, False
        )
        sp_table = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
        k_table = eval_inf.encode_coarse_table(sp_table)

        obs_np = np.empty((n_games, V4_OBS_DIM), dtype=np.uint16)
        tmask_np = np.empty((n_games, SPATIAL_NUM_TYPES), dtype=np.bool_)
        mids_np = np.empty((n_games,), dtype=np.int64)
        rew_np = np.empty((n_games,), dtype=np.float32)
        done_np = np.empty((n_games,), dtype=np.float32)
        rnd_np = np.empty((n_games,), dtype=np.int32)
        win_np = np.empty((n_games,), dtype=np.int32)

        env.reset_spatial_into_bf16(obs_np, tmask_np, None, map_ids=mids_np)
        h = eval_inf.init_hidden(n_games, device, dtype=amp_dtype)

        finished = np.zeros(n_games, dtype=bool)
        wins = 0
        draws = 0
        rnd_sum = 0.0
        max_steps = (max_ticks // frame_skip) + 5

        for _ in range(max_steps):
            obs_g = torch.from_numpy(obs_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            if sim2real_mask is not None:
                obs_g = apply_sim2real_obs_mask(obs_g, sim2real_mask)
            tm_g = torch.from_numpy(tmask_np).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)

            at_np, ac_np, af_np, _, _, _, _, _, h, _, _ = act_spatial_batch(
                eval_inf, env, 0, None, obs_g, tm_g, None, mi_g, k_table, h, bit_masks_64,
                greedy=greedy, amp_dtype=amp_dtype,
            )
            env.step_spatial_into_bf16(
                at_np, ac_np, af_np,
                None, None, None,
                obs_np, tmask_np, None, rew_np, done_np, rnd_np, win_np,
                map_ids=mids_np,
            )
            just_done = (done_np > 0.5) & (~finished)
            if just_done.any():
                for i in np.where(just_done)[0]:
                    finished[i] = True
                    rnd_sum += float(rnd_np[i])
                    if win_np[i] > 0:
                        wins += 1
                    elif win_np[i] == 0:
                        draws += 1
                h[:, torch.from_numpy(done_np > 0.5).to(device), :] = 0.0
            if finished.all():
                break

        comp = int(finished.sum())
        wr = 100.0 * (wins + 0.5 * draws) / max(comp, 1)
        avg_r = rnd_sum / max(comp, 1)
        results[label] = (wr, avg_r, comp)

    model.train()
    return results


def run_bc_warmup(
    model: SpatialDFAGruPolicy,
    args: argparse.Namespace,
    device: torch.device,
) -> None:
    """Fast DAgger-KL Behavioral Cloning warmup from GreedyExploiterBot + ProFarmBot (exact 2px spatial!)."""
    bc_seed = int(getattr(args, "seed", 0))
    print(
        f"[BC-SPATIAL] Starting {args.bc_updates} DAgger updates "
        f"(envs={args.bc_envs}, T={args.rollout_steps}, lr={args.bc_lr}, mode={args.bc_env_mode}, "
        f"teacher={getattr(args, 'bc_teacher', 'legacy')}, sim2real={bool(getattr(args, 'sim2real', False))}, seed={bc_seed})...",
        flush=True,
    )
    env = btdb_env.VecOffsideEnv(
        args.data_dir, args.bc_envs, args.frame_skip, args.max_ticks,
        args.bc_env_mode, 0.0, args.drill_mix, args.map_paths, 0, True, False,
        (bc_seed & 0xFFFFFFFFFFFFFFFF),
    )
    N = args.bc_envs
    T = args.rollout_steps
    use_cuda = (device.type == "cuda")
    sp_table = torch.from_numpy(env.map_spatial_table()).to(device)
    bit_masks_64 = _make_bit_masks_64(device)
    amp_dtype = torch.bfloat16 if use_cuda else torch.float32
    sp_table_inf = sp_table.to(amp_dtype)
    pol_inf = SpatialDFAGruPolicy(
        model.obs_dim, model.num_types, model.hidden, model.gru_dim, model.ptr_dim, model.spatial_feat_dim,
        critic_arch=model.critic_arch, vf_loss=model.vf_loss,
    ).to(device, dtype=amp_dtype).eval()
    pol_inf.gru.flatten_parameters()
    if pol_inf.critic_gru is not None:
        pol_inf.critic_gru.flatten_parameters()
    sim2real_mask_bc = build_sim2real_obs_mask(model.obs_dim, device, amp_dtype) if bool(getattr(args, "sim2real", False)) else None
    opt = torch.optim.AdamW(model.parameters(), lr=args.bc_lr, weight_decay=1e-4, fused=use_cuda)

    obs_np = np.empty((N, V4_OBS_DIM), dtype=np.uint16)
    tmask_np = np.empty((N, SPATIAL_NUM_TYPES), dtype=np.bool_)
    cbits_np = np.empty((N, 3, SPATIAL_WORDS), dtype=np.uint64)
    mids_np = np.empty((N,), dtype=np.int64)
    rew_np = np.empty((N,), dtype=np.float32)
    done_np = np.empty((N,), dtype=np.float32)
    rnd_np = np.empty((N,), dtype=np.int32)
    win_np = np.empty((N,), dtype=np.int32)

    env.reset_spatial_into_bf16(obs_np, tmask_np, cbits_np, map_ids=mids_np)
    h = pol_inf.init_hidden(N, device, dtype=amp_dtype)

    buf_obs = torch.empty((T, N, V4_OBS_DIM), dtype=torch.bfloat16, device=device)
    buf_tmask = torch.empty((T, N, SPATIAL_NUM_TYPES), dtype=torch.bool, device=device)
    buf_cbits = torch.empty((T, N, SPATIAL_WORDS), dtype=torch.int64, device=device)
    buf_fbits = torch.empty((T, N), dtype=torch.int64, device=device)
    buf_mids = torch.empty((T, N), dtype=torch.int64, device=device)
    buf_done = np.empty((T, N), dtype=np.bool_)
    buf_et = torch.empty((T, N), dtype=torch.int64, device=device)
    buf_ec = torch.empty((T, N), dtype=torch.int64, device=device)
    buf_ef = torch.empty((T, N), dtype=torch.int64, device=device)

    flat_src = np.empty(T * N, dtype=np.int64)
    bs_arr = np.empty(T, dtype=np.int64)
    isrc = np.empty(N, dtype=np.int64)
    idst = np.empty(N, dtype=np.int64)

    t0 = time.perf_counter()
    for upd in range(1, args.bc_updates + 1):
        beta = max(0.25, 1.0 - 0.75 * (upd - 1) / max(args.bc_updates - 1, 1))
        h_init_roll = h.detach().clone()
        _sync_bf16_copy(model, pol_inf)
        with torch.no_grad():
            k_table = pol_inf.encode_coarse_table(sp_table_inf)
        prev_done = np.zeros(N, dtype=np.bool_)

        for t in range(T):
            obs_g = torch.from_numpy(obs_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            if sim2real_mask_bc is not None:
                obs_g = apply_sim2real_obs_mask(obs_g, sim2real_mask_bc)
            tm_g = torch.from_numpy(tmask_np).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)

            bc_teacher = getattr(args, "bc_teacher", "legacy")
            if bc_teacher == "grandmaster":
                use_gm = True
                use_pf = False
            elif bc_teacher == "mix":
                use_gm = (upd % 4 != 0)
                use_pf = False
            else:
                use_gm = False
                use_pf = (upd % 4 == 0)
            et_np, ec_np, ef_np, fm_u64 = env.expert_greedy_spatial_actions(
                use_profarm=use_pf, use_grandmaster=use_gm
            )

            at_s_np, ac_s_np, af_s_np, _, _, _, _, _, h, _, _ = act_spatial_batch(
                pol_inf, env, 0, None, obs_g, tm_g, cbits_np, mi_g, k_table, h, bit_masks_64,
                greedy=False, amp_dtype=amp_dtype,
            )

            buf_obs[t].copy_(obs_g)
            buf_tmask[t].copy_(tm_g)
            buf_mids[t].copy_(mi_g)
            buf_done[t] = prev_done
            buf_et[t].copy_(torch.from_numpy(et_np).to(device, non_blocking=True))
            buf_ec[t].copy_(torch.from_numpy(ec_np).to(device, non_blocking=True))
            buf_ef[t].copy_(torch.from_numpy(ef_np).to(device, non_blocking=True))
            buf_fbits[t].copy_(torch.from_numpy(u64_to_i64_view(fm_u64)).to(device, non_blocking=True))
            slot_clamped = np.clip(et_np - 1, 0, 2)
            cb_sel_np = u64_to_i64_view(cbits_np[np.arange(N), slot_clamped])
            buf_cbits[t].copy_(torch.from_numpy(np.ascontiguousarray(cb_sel_np)).to(device, non_blocking=True))

            use_t = np.random.rand(N) < beta
            step_t = np.where(use_t, et_np, at_s_np)
            step_c = np.where(use_t, ec_np, ac_s_np)
            step_f = np.where(use_t, ef_np, af_s_np)

            env.step_spatial_into_bf16(
                step_t, step_c, step_f, None, None, None,
                obs_np, tmask_np, cbits_np, rew_np, done_np, rnd_np, win_np,
                map_ids=mids_np,
            )
            prev_done = done_np > 0.5
            if prev_done.any():
                h[:, torch.from_numpy(prev_done).to(device), :] = 0.0

        model.train()
        n_mbs = min(4, N)
        while n_mbs > 1 and (N % n_mbs) != 0:
            n_mbs -= 1
        mb_size = N // n_mbs
        perm = np.random.permutation(N)
        loss_t_acc = 0.0
        loss_c_acc = 0.0
        loss_f_acc = 0.0
        n_place_acc = 0

        for _ep in range(2):
            for mb in range(n_mbs):
                mb_idx = perm[mb * mb_size : (mb + 1) * mb_size].astype(np.int64)
                n_seg, n_init, max_len = btdb_env.build_packed_gru_plan_into(
                    buf_done, mb_idx, flat_src, bs_arr, isrc, idst
                )
                n_tok = T * mb_size
                f_idx = torch.from_numpy(flat_src[:n_tok]).to(device, non_blocking=True)
                bs_cpu = torch.from_numpy(bs_arr[:max_len].copy())

                h0 = torch.zeros((1, n_seg, model.gru_dim), dtype=amp_dtype, device=device)
                if n_init > 0:
                    h0[:, torch.from_numpy(idst[:n_init]).to(device)] = h_init_roll[:, torch.from_numpy(isrc[:n_init]).to(device)].to(amp_dtype)

                obs_p = buf_obs.view(-1, V4_OBS_DIM).index_select(0, f_idx)
                tm_p = buf_tmask.view(-1, SPATIAL_NUM_TYPES).index_select(0, f_idx)
                et_p = buf_et.view(-1).index_select(0, f_idx)
                ec_p = buf_ec.view(-1).index_select(0, f_idx)
                ef_p = buf_ef.view(-1).index_select(0, f_idx)
                cb_p = buf_cbits.view(-1, SPATIAL_WORDS).index_select(0, f_idx)
                fb_p = buf_fbits.view(-1).index_select(0, f_idx)
                mi_p = buf_mids.view(-1).index_select(0, f_idx)

                opt.zero_grad(set_to_none=True)
                if use_cuda:
                    t_logits, _, h_out = model.forward_trunk_packed_bf16(obs_p, bs_cpu, h0)
                else:
                    t_logits, _, h_out = model.forward_trunk_packed(obs_p.float(), bs_cpu, h0.float())

                t_logits_m = t_logits.float().masked_fill(~tm_p, -1e9)
                loss_type = F.cross_entropy(t_logits_m, et_p)

                pm = (et_p >= 1) & (et_p <= 3) & (fb_p != 0)
                p_idx = pm.nonzero(as_tuple=False).squeeze(-1)
                if p_idx.numel() > 0:
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                        k_tab = model.encode_coarse_table(sp_table)
                        slots = et_p[p_idx] - 1
                        mids_s = mi_p[p_idx]
                        h_p = h_out[p_idx]
                        c_logits = model.coarse_logits_for_placements(h_p, slots, mids_s, k_tab)
                        f_logits = model.fine_logits_for_placements(h_p, slots, mids_s, ec_p[p_idx], k_tab)
                    c_mask = unpack_u64_bits_1200(cb_p[p_idx], bit_masks_64)
                    f_mask = unpack_u64_bits_64(fb_p[p_idx], bit_masks_64)
                    loss_coarse = F.cross_entropy(c_logits.float().masked_fill(~c_mask, -1e9), ec_p[p_idx])
                    loss_fine = F.cross_entropy(f_logits.float().masked_fill(~f_mask, -1e9), ef_p[p_idx])
                    n_place_acc += int(p_idx.numel())
                else:
                    loss_coarse = torch.zeros((), device=device)
                    loss_fine = torch.zeros((), device=device)

                loss = loss_type + 0.6 * loss_coarse + 0.3 * loss_fine
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                loss_t_acc += float(loss_type.item())
                loss_c_acc += float(loss_coarse.item())
                loss_f_acc += float(loss_fine.item())

        if upd % 10 == 0 or upd == 1 or upd == args.bc_updates:
            el = time.perf_counter() - t0
            denom = max(2 * n_mbs, 1)
            print(
                f"[BC-SPATIAL] upd={upd:3d}/{args.bc_updates} beta={beta:.2f} "
                f"L_type={loss_t_acc/denom:.3f} L_coarse={loss_c_acc/denom:.3f} L_fine={loss_f_acc/denom:.3f} "
                f"n_place={n_place_acc} ({el:.1f}s)",
                flush=True,
            )


def parse_pfsp_newest_prefixes(raw: Any) -> Tuple[str, ...]:
    """Parses comma-separated or iterable filename-stem prefixes for --pfsp-newest-frac."""
    if raw is None:
        return ()
    if isinstance(raw, str):
        items = raw.split(",")
    else:
        items = list(raw)
    return tuple(str(x).strip() for x in items if str(x).strip())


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
    if not np.all(np.isfinite(w)):
        raise ValueError(f"Non-finite raw PFSP weights: {w}")
    fl = float(max(floor, 1e-12))
    w = np.maximum(fl, w)
    p = w / float(w.sum())
    u = float(np.clip(uniform_mix, 0.0, 1.0))
    p = (1.0 - u) * p + u * (1.0 / float(k))
    return p / float(p.sum())


def compute_pfsp_probs(
    league_names: Sequence[str],
    league_wins: np.ndarray,
    league_games: np.ndarray,
    league_wr_ema: Optional[np.ndarray] = None,
    pfsp_ema_alpha: float = 0.0,
    pfsp_newest_frac: float = 0.0,
    pfsp_newest_prefixes: Sequence[str] = ("newest_",),
    floor: float = 0.005,
    uniform_mix: float = 0.05,
    newest_solved_wr: float = 0.85,
    newest_solved_min_games: float = 100.0,
    pfsp_uniform: bool = False,
) -> np.ndarray:
    """
    Computes PFSP sampling probabilities over league opponents using `compute_pfsp_probs_with_mix`
    (`floor=0.005, uniform_mix=0.05`).
    - When `pfsp_uniform=True`, bypasses PFSP weighting and returns exact uniform `1/K` probabilities.
    - When `pfsp_ema_alpha > 0.0`, uses `league_wr_ema` (initialized at 0.5) once `games >= 10`
      so PFSP reacts quickly when an opponent is solved or regresses.
    - When `pfsp_newest_frac > 0.0`, reserves `pfsp_newest_frac` total mass for snapshots whose
      stem matches any prefix in `pfsp_newest_prefixes`, UNLESS every newest snapshot is already
      solved (`games >= newest_solved_min_games` and `eff_wr >= newest_solved_wr`), in which case
      the reserve is cleanly released back to full-pool PFSP so solved exploiters never starve
      harder opponents.
    """
    n = len(league_names)
    if n <= 0:
        return np.zeros((0,), dtype=np.float64)
    if pfsp_uniform:
        return np.full(n, 1.0 / float(n), dtype=np.float64)
    alpha_f = float(pfsp_ema_alpha)
    newest_f = float(pfsp_newest_frac)
    if not (math.isfinite(alpha_f) and 0.0 <= alpha_f <= 1.0):
        raise ValueError(f"--pfsp-ema-alpha must be finite in [0.0, 1.0], got {pfsp_ema_alpha}")
    if not (math.isfinite(newest_f) and 0.0 <= newest_f <= 1.0):
        raise ValueError(f"--pfsp-newest-frac must be finite in [0.0, 1.0], got {pfsp_newest_frac}")

    raw_weights = np.empty(n, dtype=np.float64)
    eff_wrs = np.empty(n, dtype=np.float64)
    eff_games = np.empty(n, dtype=np.float64)
    use_ema = (alpha_f > 0.0) and (league_wr_ema is not None)
    for i in range(n):
        g_i = float(league_games[i])
        w_i = float(league_wins[i])
        if (not math.isfinite(g_i)) or g_i < 0.0 or (not math.isfinite(w_i)):
            raise ValueError(
                f"Non-finite or invalid PFSP stats for '{league_names[i]}': wins={w_i}, games={g_i}"
            )
        eff_games[i] = g_i
        if g_i < 10.0:
            eff_wrs[i] = 0.5
            raw_weights[i] = 1.0
        else:
            wr = float(league_wr_ema[i]) if use_ema else (w_i / g_i)
            if not math.isfinite(wr):
                raise ValueError(
                    f"Non-finite PFSP win rate for '{league_names[i]}': wr={wr} (use_ema={use_ema})"
                )
            wr = min(1.0, max(0.0, wr))
            eff_wrs[i] = wr
            raw_weights[i] = (1.0 - wr) ** 2

    newest_frac = newest_f
    prefixes = parse_pfsp_newest_prefixes(pfsp_newest_prefixes)
    if newest_frac > 0.0 and prefixes:
        newest_mask = np.array(
            [any(str(name).startswith(pref) for pref in prefixes) for name in league_names],
            dtype=bool,
        )
        rest_mask = ~newest_mask
        if newest_mask.any() and rest_mask.any():
            all_newest_solved = bool(
                np.all(eff_games[newest_mask] >= float(newest_solved_min_games))
                and np.all(eff_wrs[newest_mask] >= float(newest_solved_wr))
            )
            if not all_newest_solved:
                probs = np.zeros(n, dtype=np.float64)
                p_new = compute_pfsp_probs_with_mix(
                    raw_weights[newest_mask], floor=floor, uniform_mix=uniform_mix
                )
                p_rest = compute_pfsp_probs_with_mix(
                    raw_weights[rest_mask], floor=floor, uniform_mix=uniform_mix
                )
                probs[newest_mask] = newest_frac * p_new
                probs[rest_mask] = (1.0 - newest_frac) * p_rest
                if not np.all(np.isfinite(probs)) or float(probs.sum()) <= 0.0:
                    raise ValueError(f"Non-finite PFSP probabilities produced: {probs}")
                return probs

    probs = compute_pfsp_probs_with_mix(raw_weights, floor=floor, uniform_mix=uniform_mix)
    if not np.all(np.isfinite(probs)) or float(probs.sum()) <= 0.0:
        raise ValueError(f"Non-finite PFSP probabilities produced: {probs}")
    return probs


def load_league_snapshots(
    league_dir: str,
    model: SpatialDFAGruPolicy,
    amp_dtype: torch.dtype,
    sim_hash_val: str = "",
    allow_league_hash_mismatch: bool = False,
) -> Tuple[List[Dict[str, torch.Tensor]], List[str], List[bool]]:
    """
    Fail-closed loader for frozen PFSP opponent checkpoints in `league_dir`.
    Raises on any corrupt checkpoint, missing 'model' key, architecture mismatch,
    or sim_hash mismatch (unless `allow_league_hash_mismatch=True`).
    """
    league_sds: List[Dict[str, torch.Tensor]] = []
    league_names: List[str] = []
    league_sim2real: List[bool] = []
    lg_path = Path(league_dir)
    if not lg_path.exists():
        return league_sds, league_names, league_sim2real
    for p in sorted(glob.glob(str(lg_path / "*.pt")), key=_natural_ckpt_key):
        try:
            ckpt_opp = torch.load(p, map_location="cpu", weights_only=False)
        except Exception as e:
            raise RuntimeError(f"Failed to load league checkpoint {p}: {e}") from e
        if not isinstance(ckpt_opp, dict) or "model" not in ckpt_opp:
            raise ValueError(f"Invalid league checkpoint {p}: expected dict with 'model' state_dict")
        if sim_hash_val:
            opp_hash = str(ckpt_opp.get("sim_hash", ""))
            if opp_hash != sim_hash_val:
                msg = (
                    f"sim_hash mismatch for league ckpt {p}: "
                    f"ckpt='{opp_hash or '<missing>'}' != env='{sim_hash_val}'"
                )
                if allow_league_hash_mismatch:
                    print(f"[LEAGUE][WARN] {msg} (--league-allow-hash-mismatch enabled)", flush=True)
                else:
                    raise ValueError(f"{msg} (pass --league-allow-hash-mismatch to override)")
        opp_mask_ver = str(ckpt_opp.get("v4_mask_version", "") or "")
        if opp_mask_ver != V4_MASK_VERSION:
            msg = (
                f"v4_mask_version mismatch for league ckpt {p}: "
                f"ckpt='{opp_mask_ver or '<missing>'}' != env='{V4_MASK_VERSION}'"
            )
            if allow_league_hash_mismatch:
                print(f"[LEAGUE][WARN] {msg} (--league-allow-hash-mismatch enabled)", flush=True)
            else:
                raise ValueError(f"{msg} (pass --league-allow-hash-mismatch to override)")
        sd_raw = ckpt_opp["model"]
        ckpt_obs = int(ckpt_opp.get("obs_dim", V4_OBS_DIM))
        ckpt_num_types = int(ckpt_opp.get("num_types", SPATIAL_NUM_TYPES))
        ckpt_hidden = int(ckpt_opp.get("hidden", 512))
        ckpt_gru = int(ckpt_opp.get("gru_dim", 384))
        ckpt_ptr = int(ckpt_opp.get("ptr_dim", 64))
        if not (
            ckpt_obs <= model.obs_dim
            and ckpt_num_types <= model.num_types
            and ckpt_hidden == model.hidden
            and ckpt_gru == model.gru_dim
            and ckpt_ptr == model.ptr_dim
        ):
            raise ValueError(
                f"Architecture mismatch for league ckpt {p}: "
                f"ckpt=(obs={ckpt_obs}, types={ckpt_num_types}, hidden={ckpt_hidden}, gru={ckpt_gru}, ptr={ckpt_ptr}) vs "
                f"model=(obs={model.obs_dim}, types={model.num_types}, hidden={model.hidden}, gru={model.gru_dim}, ptr={model.ptr_dim})"
            )
        sd_adapted = _adapt_spatial_state_dict(
            sd_raw,
            target_obs_dim=model.obs_dim,
            target_spatial_feat_dim=model.spatial_feat_dim,
            target_num_types=model.num_types,
            padded_type_bias=-1e4,
        )
        sd_bf = {
            k: v.to(dtype=amp_dtype).contiguous()
            for k, v in sd_adapted.items()
            if not _is_critic_param(k)
        }
        # Fail-closed actor key & shape verification against live model
        expected_actor = {n: tuple(prm.shape) for n, prm in model.named_parameters() if not _is_critic_param(n)}
        missing_k = sorted(set(expected_actor.keys()) - set(sd_bf.keys()))
        unexpected_k = sorted(set(sd_bf.keys()) - set(expected_actor.keys()))
        if missing_k or unexpected_k:
            raise ValueError(
                f"Actor key mismatch for league ckpt {p}: missing={missing_k}, unexpected={unexpected_k}"
            )
        for k, exp_shape in expected_actor.items():
            if tuple(sd_bf[k].shape) != exp_shape:
                raise ValueError(
                    f"Actor shape mismatch for league ckpt {p} key '{k}': "
                    f"got {tuple(sd_bf[k].shape)} != expected {exp_shape}"
                )
        league_sds.append(sd_bf)
        league_names.append(Path(p).stem)
        league_sim2real.append(bool(ckpt_opp.get("sim2real", False)))
    return league_sds, league_names, league_sim2real


def run_ppo_training(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = (device.type == "cuda")
    amp_dtype = torch.bfloat16 if use_cuda else torch.float32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    critic_arch = str(getattr(args, "critic_arch", "detached_linear"))
    vf_loss_mode = str(getattr(args, "vf_loss", "mse"))
    use_sim2real = bool(getattr(args, "sim2real", False))
    run_seed = int(getattr(args, "seed", 0))
    if run_seed != 0:
        random.seed(run_seed)
        np.random.seed(run_seed)
        torch.manual_seed(run_seed)
        if use_cuda:
            torch.cuda.manual_seed_all(run_seed)
    sim_hash_val = str(btdb_env.sim_hash(args.data_dir, args.map_paths)) if hasattr(btdb_env, "sim_hash") else ""

    allow_hash_mismatch = bool(getattr(args, "allow_hash_mismatch", False))
    loaded_ckpt: Optional[dict] = None
    init_ckpt_str = str(getattr(args, "init_ckpt", "") or "").strip()
    if init_ckpt_str:
        init_ckpt_path = Path(init_ckpt_str)
        if not init_ckpt_path.exists():
            raise FileNotFoundError(f"--init-ckpt checkpoint not found: {init_ckpt_path}")
        model, loaded_ckpt = load_spatial_model(
            str(init_ckpt_path),
            device,
            critic_arch=critic_arch,
            vf_loss=vf_loss_mode,
            expected_sim_hash=sim_hash_val,
            allow_hash_mismatch=allow_hash_mismatch,
            for_training=True,
        )
        start_upd = int(loaded_ckpt.get("update", 0)) if args.resume else 0
        print(
            f"[SPATIAL-PPO] Loaded {init_ckpt_path} "
            f"(start_upd={start_upd}, hidden={model.hidden}/{model.gru_dim}, ptr={model.ptr_dim}, "
            f"critic={model.critic_arch}, vf={model.vf_loss})",
            flush=True,
        )
    else:
        model = SpatialDFAGruPolicy(
            obs_dim=V4_OBS_DIM,
            num_types=SPATIAL_NUM_TYPES,
            hidden=args.hidden,
            gru_dim=args.gru_dim,
            ptr_dim=args.ptr_dim,
            spatial_feat_dim=SPATIAL_FEAT_DIM,
            critic_arch=critic_arch,
            vf_loss=vf_loss_mode,
        ).to(device)
        start_upd = 0
        print(
            f"[SPATIAL-PPO] Fresh SpatialDFAGruPolicy (obs={V4_OBS_DIM}, types={SPATIAL_NUM_TYPES}, "
            f"30x40x8x8=76,800 2px spots, hidden={args.hidden}/{args.gru_dim}, ptr={args.ptr_dim}, "
            f"critic={model.critic_arch}, vf={model.vf_loss})",
            flush=True,
        )

    # Optional DAgger-KL warmup before PPO (or standalone BC!)
    if args.bc_updates > 0:
        run_bc_warmup(model, args, device)
        if args.bc_save_path:
            tmp_opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            save_spatial_checkpoint(
                args.bc_save_path, model, tmp_opt, 0,
                {"tag": "bc_warmup", "sim2real": use_sim2real, "seed": run_seed},
                sim_hash=sim_hash_val,
            )
            print(f"[BC-SPATIAL] Saved warmup checkpoint -> {args.bc_save_path}", flush=True)
        if args.updates <= 0:
            if args.eval_games > 0:
                res = evaluate_spatial(
                    model, args.data_dir, args.map_paths, device,
                    [("Grandmaster", 21, 1), ("GreedyBot", 19, 1), ("ProFarm", 5, 1), ("FarmAllOut", 17, 1), ("NFM", 9, 1), ("HFI", 12, 1)],
                    n_games=args.eval_games, frame_skip=args.frame_skip, max_ticks=args.max_ticks,
                    sim2real=use_sim2real,
                )
                print("[BC-EVAL]", " | ".join(f"{k}={v[0]:.1f}% (R{v[1]:.1f})" for k, v in res.items()), flush=True)
            return

    # Main Factored Spatial PPO setup (2-half double-buffered CPU/GPU pipelining!)
    N = int(args.num_envs)
    T = int(args.rollout_steps)
    H_halves = 2 if (use_cuda and N >= 64 and (N % 2 == 0)) else 1
    N_h = N // H_halves

    envs = [
        btdb_env.VecOffsideEnv(
            args.data_dir, N_h, args.frame_skip, args.max_ticks,
            args.mode, args.shaping, args.drill_mix, args.map_paths,
            0, True, False,
            (((run_seed * 1000003 + h_i * 97 + 1) & 0xFFFFFFFFFFFFFFFF) if run_seed != 0 else 0),
        )
        for h_i in range(H_halves)
    ]
    fork_archive_path = str(getattr(args, "fork_archive", "") or "").strip()
    fork_prob = max(0.0, min(1.0, float(getattr(args, "fork_prob", 0.0))))
    fork_enabled = bool(fork_archive_path) and fork_prob > 0.0
    fork_burnin = max(0, int(getattr(args, "fork_burnin", 12))) if fork_enabled else 0
    if fork_enabled:
        _repo_root = str(Path(__file__).resolve().parent.parent)
        if _repo_root not in sys.path:
            sys.path.insert(0, _repo_root)
        from scripts.build_fork_archive import load_fork_archive

        fork_snaps, fork_hdr = load_fork_archive(
            fork_archive_path,
            expected_sim_hash=(None if allow_hash_mismatch else sim_hash_val),
        )
        if not fork_snaps:
            raise ValueError(f"Fork archive {fork_archive_path} is empty!")
        for e in envs:
            e.set_fork_archive(fork_snaps, fork_prob)
        print(
            f"[FORK-ARCHIVE] Loaded {len(fork_snaps)} snaps from {fork_archive_path} "
            f"(prob={fork_prob:.2f}, burnin={fork_burnin}, strata={fork_hdr.get('strata', fork_hdr.get('buckets', {}))})",
            flush=True,
        )
    ext_idx_list = [np.asarray(e.external_p1_indices(), dtype=np.int64) for e in envs]
    n_ext_list = [int(len(x)) for x in ext_idx_list]
    n_ext_total = sum(n_ext_list)

    sp_table = torch.from_numpy(envs[0].map_spatial_table()).to(device)
    sp_table_inf = sp_table.to(amp_dtype)
    bit_masks_64 = _make_bit_masks_64(device)
    swap_cols_v4 = _make_v4_swap_cols(device)

    # Optional frozen AlphaStar BC KL-anchor model (prevents BC->RL collapse while preserving Farms/Aces/spots!)
    bc_ref_model: Optional[SpatialDFAGruPolicy] = None
    bc_kl_coef = float(getattr(args, "bc_kl_coef", 0.0))
    bc_kl_coef_end = float(getattr(args, "bc_kl_coef_end", 0.0))
    bc_kl_reverse = bool(getattr(args, "bc_kl_reverse", True)) and (not bool(getattr(args, "no_bc_kl_reverse", False)))
    bc_kl_ckpt = str(getattr(args, "bc_kl_ckpt", "") or "")
    if bc_kl_coef > 0.0 and bc_kl_ckpt:
        bc_ref_model, _ = load_spatial_model(
            bc_kl_ckpt,
            device,
            expected_sim_hash=sim_hash_val,
            allow_hash_mismatch=allow_hash_mismatch,
        )
        bc_ref_model = bc_ref_model.to(device, dtype=amp_dtype).eval()
        bc_ref_model.gru.flatten_parameters()
        for p_ref in bc_ref_model.parameters():
            p_ref.requires_grad_(False)
        print(
            f"[SPATIAL-PPO] AlphaStar BC-KL anchor active: coef={bc_kl_coef:.4f}->{bc_kl_coef_end:.4f} "
            f"reverse={bc_kl_reverse} ckpt={bc_kl_ckpt}",
            flush=True,
        )

    sim2real_mask_inf = build_sim2real_obs_mask(model.obs_dim, device, amp_dtype) if use_sim2real else None
    sim2real_mask_f32 = build_sim2real_obs_mask(model.obs_dim, device, torch.float32) if use_sim2real else None
    safe_type_explore_mask = _make_safe_type_explore_mask(device)

    # Load PFSP frozen opponent snapshots into CPU bf16 cache (O(1) VRAM & O(1) step cost for ANY number of snapshots!)
    cycle_updates = int(getattr(args, "cycle_updates", 0))
    allow_league_hash_mismatch = bool(getattr(args, "league_allow_hash_mismatch", False)) or allow_hash_mismatch
    pfsp_ema_alpha = float(getattr(args, "pfsp_ema_alpha", 0.0))
    pfsp_newest_frac = float(getattr(args, "pfsp_newest_frac", 0.0))
    pfsp_newest_prefixes = parse_pfsp_newest_prefixes(getattr(args, "pfsp_newest_prefix", "newest_"))
    pfsp_uniform = bool(getattr(args, "pfsp_uniform", False))
    if not (0.0 <= pfsp_ema_alpha <= 1.0):
        raise ValueError(f"--pfsp-ema-alpha must be in [0.0, 1.0], got {pfsp_ema_alpha}")
    if not (0.0 <= pfsp_newest_frac <= 1.0):
        raise ValueError(f"--pfsp-newest-frac must be in [0.0, 1.0], got {pfsp_newest_frac}")

    lg_frac = min(1.0, max(0.0, float(getattr(args, "league_frac", 0.5))))
    league_sds: List[Dict[str, torch.Tensor]] = []
    league_names: List[str] = []
    league_sim2real: List[bool] = []
    league_dir_str = str(getattr(args, "league_dir", "") or "").strip()
    if league_dir_str:
        if not Path(league_dir_str).exists():
            if cycle_updates <= 0:
                raise FileNotFoundError(f"--league-dir not found: {league_dir_str}")
        else:
            league_sds, league_names, league_sim2real = load_league_snapshots(
                league_dir_str,
                model,
                amp_dtype,
                sim_hash_val=sim_hash_val,
                allow_league_hash_mismatch=allow_league_hash_mismatch,
            )
            if not league_sds and lg_frac > 0.0 and cycle_updates <= 0:
                raise ValueError(
                    f"--league-dir '{league_dir_str}' contains 0 .pt snapshots "
                    f"(league_frac={lg_frac:.2f}, cycle_updates={cycle_updates}); "
                    f"refusing to silently fall back to pure self-play."
                )
            if league_names:
                desc = ", ".join(f"{n}(s2r={int(s)})" for n, s in zip(league_names, league_sim2real))
                print(f"[LEAGUE] Loaded {len(league_sds)} snapshots: {desc}", flush=True)
            if pfsp_newest_frac > 0.0 and league_names and (
                not pfsp_newest_prefixes
                or not any(any(nm.startswith(pref) for pref in pfsp_newest_prefixes) for nm in league_names)
            ):
                raise ValueError(
                    f"--pfsp-newest-frac={pfsp_newest_frac:.2f} set, but 0 snapshots in "
                    f"'{league_dir_str}' match --pfsp-newest-prefix={pfsp_newest_prefixes} "
                    f"(loaded={league_names})."
                )

    has_league = ((len(league_sds) > 0) or (cycle_updates > 0)) and any(nx > 0 for nx in n_ext_list)
    n_pfsp_list = [0 if not has_league else int(round(nx * lg_frac)) for nx in n_ext_list]
    n_sp_list = [nx - npf for nx, npf in zip(n_ext_list, n_pfsp_list)]
    n_sp_total = sum(n_sp_list)
    dual_sp = (
        bool(getattr(args, "dual_selfplay", True))
        and (not bool(getattr(args, "no_dual_selfplay", False)))
        and (float(args.shaping) == 0.0)
        and all(ns > 0 for ns in n_sp_list)
        and (len(set(n_sp_list)) == 1)
    )
    L_h = (N_h + n_sp_list[0]) if dual_sp else N_h
    L = L_h * H_halves

    # Persistent native bf16 inference mirrors (flatten_parameters ONCE before CUDA Graph capture!)
    pol_inf = SpatialDFAGruPolicy(
        model.obs_dim, model.num_types, model.hidden, model.gru_dim, model.ptr_dim, model.spatial_feat_dim,
        critic_arch=model.critic_arch, vf_loss=model.vf_loss,
    ).to(device, dtype=amp_dtype).eval()
    _sync_bf16_copy(model, pol_inf, flatten=True)

    # Whole-episode 2-slot drain PFSP opponents (never hot-swap weights or zero hidden states mid-episode!)
    opp_inf: Optional[SpatialDFAGruPolicy] = None
    opp_inf_alt: Optional[SpatialDFAGruPolicy] = None
    active_opp_idx = -1
    active_pfsp_slot = 0
    slot_opp_idx = [-1, -1]
    if has_league:
        opp_inf = SpatialDFAGruPolicy(
            model.obs_dim, model.num_types, model.hidden, model.gru_dim, model.ptr_dim, model.spatial_feat_dim,
            critic_arch="detached_linear", vf_loss="mse",
        ).to(device, dtype=amp_dtype).eval()
        opp_inf.gru.flatten_parameters()
        for prm in opp_inf.parameters():
            prm.requires_grad_(False)
        if len(league_sds) > 0:
            active_opp_idx = int(np.random.randint(len(league_sds))) if pfsp_uniform else (len(league_sds) - 1)
            slot_opp_idx[0] = active_opp_idx
            slot_opp_idx[1] = active_opp_idx
            init_opp_sd = league_sds[active_opp_idx]
        else:
            # Cold-start cycle_updates > 0 before cycle 1 populates league_sds: mirror live actor weights!
            init_opp_sd = {
                k: v.detach().to(dtype=amp_dtype).contiguous()
                for k, v in model.state_dict().items()
                if not _is_critic_param(k)
            }
        _load_state_dict_inplace(opp_inf, init_opp_sd)
        if len(league_sds) > 1 or cycle_updates > 0:
            opp_inf_alt = SpatialDFAGruPolicy(
                model.obs_dim, model.num_types, model.hidden, model.gru_dim, model.ptr_dim, model.spatial_feat_dim,
                critic_arch="detached_linear", vf_loss="mse",
            ).to(device, dtype=amp_dtype).eval()
            opp_inf_alt.gru.flatten_parameters()
            for prm in opp_inf_alt.parameters():
                prm.requires_grad_(False)
            _load_state_dict_inplace(opp_inf_alt, init_opp_sd)
    opp_inf_slots = [opp_inf, opp_inf_alt]
    pfsp_sim2real_mask_inf = (
        sim2real_mask_inf
        if sim2real_mask_inf is not None
        else (build_sim2real_obs_mask(model.obs_dim, device, amp_dtype) if has_league else None)
    )
    init_opp_s2r = bool(league_sim2real[active_opp_idx]) if (has_league and active_opp_idx >= 0) else bool(use_sim2real)
    d_opp_use_s2r = (
        torch.full((1, 1), init_opp_s2r, dtype=torch.bool, device=device)
        if has_league
        else None
    )
    d_opp_alt_use_s2r = (
        torch.full((1, 1), init_opp_s2r, dtype=torch.bool, device=device)
        if (has_league and opp_inf_alt is not None)
        else None
    )
    d_opp_use_s2r_slots = [d_opp_use_s2r, d_opp_alt_use_s2r]

    league_wins = np.zeros(len(league_sds), dtype=np.float64)
    league_games = np.zeros(len(league_sds), dtype=np.float64)
    league_wr_ema = np.full(len(league_sds), 0.5, dtype=np.float64)
    league_steps = np.zeros(len(league_sds), dtype=np.int64)
    league_switches = np.zeros(len(league_sds), dtype=np.int64)
    if len(league_switches) > 0 and active_opp_idx >= 0:
        league_switches[active_opp_idx] = 1

    # Separate Actor & Critic AdamW optimizers with 2-group weight decay (excluding 1D/LN/biases)
    actor_named = [(n, p) for n, p in model.named_parameters() if not _is_critic_param(n)]
    critic_named = [(n, p) for n, p in model.named_parameters() if _is_critic_param(n)]
    actor_params = [p for _, p in actor_named if p.requires_grad]
    critic_params = [p for _, p in critic_named if p.requires_grad]
    weight_decay = float(getattr(args, "weight_decay", 1e-4))
    critic_lr_arg = float(getattr(args, "critic_lr", -1.0))
    critic_lr_start = critic_lr_arg if critic_lr_arg > 0.0 else max(float(args.lr), 5e-4)
    lr_end_ratio = float(args.lr_end) / max(float(args.lr), 1e-12)
    critic_lr_end = critic_lr_start * lr_end_ratio

    opt_actor = torch.optim.AdamW(
        _make_adamw_param_groups(actor_named, args.lr, weight_decay),
        lr=args.lr, eps=1e-5, fused=use_cuda,
    )
    opt_critic = torch.optim.AdamW(
        _make_adamw_param_groups(critic_named, critic_lr_start, weight_decay),
        lr=critic_lr_start, eps=1e-5, fused=use_cuda,
    )

    def _restore_opt_state(opt_obj: torch.optim.Optimizer, state_dict: dict, lr_val: float) -> None:
        opt_obj.load_state_dict(state_dict)
        for pg in opt_obj.param_groups:
            pg["lr"] = lr_val
            pg["fused"] = use_cuda
        for st in opt_obj.state.values():
            if isinstance(st, dict):
                for sk, sv in list(st.items()):
                    if isinstance(sv, torch.Tensor) and sv.device != device:
                        st[sk] = sv.to(device=device)

    if args.resume and loaded_ckpt is not None and "optimizer" in loaded_ckpt:
        try:
            _restore_opt_state(opt_actor, loaded_ckpt["optimizer"], args.lr)
            if "optimizer_critic" in loaded_ckpt:
                _restore_opt_state(opt_critic, loaded_ckpt["optimizer_critic"], critic_lr_start)
        except Exception as e:
            print(f"[SPATIAL-PPO] Warning: failed to restore optimizer state ({e}); using fresh AdamW.", flush=True)

    # Async Pipelined V-trace PPO configuration (matches train_ppo.py memory guard)
    use_async_ppo = use_cuda and bool(args.async_ppo) and (not bool(args.no_async_ppo)) and (args.updates >= 2)
    if use_async_ppo:
        free_b, _ = torch.cuda.mem_get_info(device)
        # Double-buffered rollout + packed PPO activation headroom
        est_need_b = int(T * L * (V4_OBS_DIM * 2 + SPATIAL_NUM_TYPES + (SPATIAL_WORDS + 5) * 8 + 16) * 2.1 + 1.2e9)
        if free_b < est_need_b:
            print(
                f"[SPATIAL-PPO] Async PPO needs ~{est_need_b/1e9:.2f}GB (free={free_b/1e9:.2f}GB); "
                f"falling back to sync pipelined PPO.",
                flush=True,
            )
            use_async_ppo = False
    dual_clip_coef = float(args.dual_clip) if args.dual_clip >= 0.0 else (3.0 if use_async_ppo else 0.0)
    use_cuda_graph = use_cuda and (not bool(args.no_cuda_graph))
    fine_tables: Optional[_SpatialFineMaskTables] = None
    if use_cuda_graph and hasattr(envs[0], "map_spatial_fine_static") and hasattr(envs[0], "get_spatial_coarse_and_towers_both_into"):
        fine_tables = _SpatialFineMaskTables(
            envs[0].map_spatial_fine_static(),
            envs[0].map_spatial_geometry(),
            device,
        )

    print(
        f"[SPATIAL-PPO] envs={N} (halves={H_halves}x{N_h}, ext_p1={n_ext_total}, learners={L}"
        f"{' DUAL-SP' if dual_sp else ''}), mode={args.mode}, drills={args.drill_mix}, "
        f"critic={model.critic_arch}/{model.vf_loss}, sim2real={use_sim2real}, mask={V4_MASK_VERSION}, seed={run_seed}, "
        f"league={len(league_sds)} (2-slot drain {'UNIFORM' if pfsp_uniform else 'PFSP'}), cuda_graph={use_cuda_graph}"
        f"{'+fused_cf' if fine_tables is not None else ''}, async_vtrace={use_async_ppo}",
        flush=True,
    )

    pin = use_cuda
    packs = [_PackedSpatialH2DBuffer(N_h, n_ext_list[h_i], pin, device) for h_i in range(H_halves)]
    ext_idx_gpu_list = [
        torch.from_numpy(ext_idx_list[h_i]).to(device) if n_ext_list[h_i] > 0 else None
        for h_i in range(H_halves)
    ]
    # Per-half PFSP 2-slot episode ownership & exact snapshot win attribution
    env_to_pfsp_local = []
    pfsp_env_slot_cpu = []
    pfsp_env_opp_idx = []
    d_pfsp_slot_is_alt_list: List[Optional[torch.Tensor]] = []
    pfsp_slot_dirty = [False] * H_halves
    for h_i in range(H_halves):
        e2p = np.full(N_h, -1, dtype=np.int64)
        npf_h = n_pfsp_list[h_i]
        if npf_h > 0:
            pf_globals = ext_idx_list[h_i][n_sp_list[h_i] :]
            e2p[pf_globals] = np.arange(npf_h, dtype=np.int64)
        env_to_pfsp_local.append(e2p)
        pfsp_env_slot_cpu.append(np.zeros(npf_h, dtype=np.int64))
        pfsp_env_opp_idx.append(np.full(npf_h, active_opp_idx, dtype=np.int64))
        d_pfsp_slot_is_alt_list.append(
            torch.zeros(npf_h, dtype=torch.bool, device=device) if (npf_h > 0 and opp_inf_alt is not None) else None
        )

    # Optional Stage-1 Rush-Lock curriculum mask (per-episode lock until `rush_lock_until_round`, anneals cleanly to 0%)
    rush_lock_until_round = max(0, int(getattr(args, "rush_lock_until_round", 0)))
    rush_lock_prob_start = float(getattr(args, "rush_lock_prob", 1.0))
    rush_lock_prob_end = float(getattr(args, "rush_lock_prob_end", 1.0))
    rush_lock_anneal_updates = max(0, int(getattr(args, "rush_lock_anneal_updates", 0)))
    rush_lock_enabled = rush_lock_until_round > 0
    if rush_lock_enabled:
        if not (0.0 <= rush_lock_prob_start <= 1.0 and 0.0 <= rush_lock_prob_end <= 1.0):
            raise ValueError(
                f"--rush-lock-prob ({rush_lock_prob_start}) and --rush-lock-prob-end ({rush_lock_prob_end}) "
                f"must be in [0.0, 1.0]"
            )
        rush_lock_indices, rush_lock_pairs = resolve_v4_rush_lock_indices(args.data_dir)
        rush_lock_send_indices = v4_action_indices_to_send_indices(rush_lock_indices)
        rush_lock_rng = np.random.default_rng((run_seed ^ 0x52555348) if run_seed != 0 else None)
        cur_rush_lock_prob = rush_lock_prob_start
        rush_lock_ep_active = []
        for _ in range(H_halves):
            if cur_rush_lock_prob >= 1.0:
                rush_lock_ep_active.append(np.ones(N_h, dtype=np.bool_))
            elif cur_rush_lock_prob <= 0.0:
                rush_lock_ep_active.append(np.zeros(N_h, dtype=np.bool_))
            else:
                rush_lock_ep_active.append(rush_lock_rng.random(N_h) < cur_rush_lock_prob)
        print(
            f"[RUSH-LOCK] until_round={rush_lock_until_round} prob={rush_lock_prob_start:.2f}->{rush_lock_prob_end:.2f} "
            f"anneal_updates={rush_lock_anneal_updates or args.updates} "
            f"bot_filter=ON masked={', '.join(f'{nm}({idx})' for nm, idx in rush_lock_pairs)}",
            flush=True,
        )
    else:
        rush_lock_indices = np.empty((0,), dtype=np.int64)
        rush_lock_send_indices = []
        rush_lock_rng = None
        cur_rush_lock_prob = 0.0
        rush_lock_ep_active = []

    # Reset envs into packed pinned buffers (on-demand coarse masks -> pass None!)
    for h_i in range(H_halves):
        pk = packs[h_i]
        envs[h_i].reset_spatial_into_bf16(
            pk.np_o0, pk.np_tm0, None,
            obs_p1=pk.np_o1, type_mask_p1=pk.np_tm1, coarse_bits_p1=None,
            map_ids=pk.np_mids,
        )
        pk.np_done.fill(0.0)
        if rush_lock_enabled:
            envs[h_i].set_rush_lock_filter(
                rush_lock_until_round, rush_lock_send_indices, rush_lock_ep_active[h_i]
            )
            apply_rush_lock_mask_inplace(
                pk.np_o0, pk.np_tm0, pk.np_tm1, ext_idx_list[h_i],
                rush_lock_ep_active[h_i], rush_lock_until_round, rush_lock_indices,
            )

    h_live_list = [
        pol_inf.init_hidden(N_h + n_sp_list[h_i], device, dtype=amp_dtype)
        for h_i in range(H_halves)
    ]
    hc_live_list = [
        pol_inf.init_critic_hidden(L_h, device, dtype=amp_dtype)
        for _ in range(H_halves)
    ]
    h_bc_list = [
        bc_ref_model.init_hidden(L_h, device, dtype=amp_dtype) if bc_ref_model is not None else None
        for _ in range(H_halves)
    ]
    h_pfsp_list = [
        opp_inf.init_hidden(n_pfsp_list[h_i], device, dtype=amp_dtype) if (opp_inf is not None and n_pfsp_list[h_i] > 0) else None
        for h_i in range(H_halves)
    ]

    type_explore_eps = max(0.0, min(0.2, float(getattr(args, "type_explore_eps", 0.0))))
    coarse_explore_eps = max(0.0, min(0.5, float(getattr(args, "coarse_explore_eps", 0.0))))
    has_explore_eps = (type_explore_eps > 0.0) or (coarse_explore_eps > 0.0)

    # CUDA-graphable Stage-1 trunk runners (one per half)
    trunk_runners = [
        _SpatialTrunkRunner(
            pol_inf=pol_inf,
            opp_inf=opp_inf,
            pack=packs[h_i],
            h_live=h_live_list[h_i],
            h_pfsp=h_pfsp_list[h_i],
            ext_idx_gpu=ext_idx_gpu_list[h_i],
            swap_cols=swap_cols_v4,
            n_sp=n_sp_list[h_i],
            n_pfsp=n_pfsp_list[h_i],
            use_cuda_graph=use_cuda_graph,
            inf_dtype=amp_dtype,
            dual_sp=dual_sp,
            type_explore_eps=type_explore_eps,
            hc_live=hc_live_list[h_i],
            sim2real_mask=sim2real_mask_inf,
            bc_ref_model=bc_ref_model,
            h_bc=h_bc_list[h_i],
            opp_inf_alt=opp_inf_alt,
            d_pfsp_slot_is_alt=d_pfsp_slot_is_alt_list[h_i],
            safe_type_explore_mask=safe_type_explore_mask,
            pfsp_sim2real_mask=pfsp_sim2real_mask_inf,
            d_opp_use_s2r=d_opp_use_s2r,
            d_opp_alt_use_s2r=d_opp_alt_use_s2r,
        )
        for h_i in range(H_halves)
    ]

    # Pre-allocated pinned CPU action buffers + sparse Stage-2/3 scratch per half
    h_at_all_list = [torch.empty((N_h + n_ext_list[h_i],), dtype=torch.int64, pin_memory=pin) for h_i in range(H_halves)]
    np_at_all_list = [t.numpy() for t in h_at_all_list]
    np_ac0_list = [np.zeros((N_h,), dtype=np.int64) for _ in range(H_halves)]
    np_af0_list = [np.zeros((N_h,), dtype=np.int64) for _ in range(H_halves)]
    np_ac1_list = [np.zeros((n_ext_list[h_i],), dtype=np.int64) if n_ext_list[h_i] > 0 else None for h_i in range(H_halves)]
    np_af1_list = [np.zeros((n_ext_list[h_i],), dtype=np.int64) if n_ext_list[h_i] > 0 else None for h_i in range(H_halves)]
    sp_env_idx_np_list = [
        ext_idx_list[h_i][: n_sp_list[h_i]].copy() if n_sp_list[h_i] > 0 else np.empty((0,), dtype=np.int64)
        for h_i in range(H_halves)
    ]
    sp_rew_tmp = [np.empty((n_sp_list[h_i],), dtype=np.float32) if dual_sp else None for h_i in range(H_halves)]
    sparse_live = [_SparsePlacementScratch(N_h + n_sp_list[h_i], pin, device) for h_i in range(H_halves)]
    sparse_pfsp = [
        _SparsePlacementScratch(n_pfsp_list[h_i], pin, device) if n_pfsp_list[h_i] > 0 else None
        for h_i in range(H_halves)
    ]

    # GPU rollout storage: (T, H_halves, L_h, ...) is memory-identical to (T, L, ...) for PPO!
    # NOTE: `buf_obs` always stores UNMASKED `obs_priv` (sim2real masking is applied at actor/bc_ref inputs only!).
    buf_obs = torch.empty((T, H_halves, L_h, V4_OBS_DIM), dtype=torch.bfloat16, device=device)
    buf_tmask = torch.empty((T, H_halves, L_h, SPATIAL_NUM_TYPES), dtype=torch.bool, device=device)
    buf_cbits = torch.empty((T, H_halves, L_h, SPATIAL_WORDS), dtype=torch.int64, device=device)
    buf_fbits = torch.empty((T, H_halves, L_h), dtype=torch.int64, device=device)
    buf_mids = torch.empty((T, H_halves, L_h), dtype=torch.int64, device=device)
    buf_at = torch.empty((T, H_halves, L_h), dtype=torch.int64, device=device)
    buf_ac = torch.empty((T, H_halves, L_h), dtype=torch.int64, device=device)
    buf_af = torch.empty((T, H_halves, L_h), dtype=torch.int64, device=device)
    buf_logp = torch.empty((T, H_halves, L_h), dtype=torch.float32, device=device)
    buf_logp_c = torch.zeros((T, H_halves, L_h), dtype=torch.float32, device=device)
    buf_logp_f = torch.zeros((T, H_halves, L_h), dtype=torch.float32, device=device)
    buf_pi_logp = torch.empty((T, H_halves, L_h), dtype=torch.float32, device=device) if has_explore_eps else None
    buf_pi_logp_c = torch.zeros((T, H_halves, L_h), dtype=torch.float32, device=device) if has_explore_eps else None
    buf_val = torch.empty((T, H_halves, L_h), dtype=torch.float32, device=device)
    buf_rew_cpu = torch.empty((T, H_halves, L_h), dtype=torch.float32, pin_memory=pin)
    buf_done_t_cpu = torch.empty((T, H_halves, L_h), dtype=torch.float32, pin_memory=pin)
    np_buf_rew = buf_rew_cpu.numpy()
    np_buf_done_t = buf_done_t_cpu.numpy()
    buf_rew = torch.empty((T, H_halves, L_h), dtype=torch.float32, device=device)
    buf_done_t = torch.empty((T, H_halves, L_h), dtype=torch.float32, device=device)
    buf_done_cpu = np.zeros((T, H_halves, L_h), dtype=np.bool_)
    buf_is_place_cpu = np.zeros((T, H_halves, L_h), dtype=np.bool_)
    is_forked_np_list = [np.zeros((N_h,), dtype=np.uint8) for _ in range(H_halves)]
    burnin_rem_list = [np.zeros((L_h,), dtype=np.int32) for _ in range(H_halves)]
    buf_vg_cpu = np.ones((T, H_halves, L_h), dtype=np.bool_)
    buf_vg_pin = torch.ones((T, H_halves, L_h), dtype=torch.float32, pin_memory=pin) if fork_burnin > 0 else None
    np_buf_vg = buf_vg_pin.numpy() if buf_vg_pin is not None else None
    buf_vg = torch.ones((T, H_halves, L_h), dtype=torch.float32, device=device) if fork_burnin > 0 else None
    buf_h0_init = torch.empty((1, H_halves, L_h, model.gru_dim), dtype=amp_dtype, device=device)
    buf_hc0_init = (
        torch.empty((1, H_halves, L_h, model.gru_dim), dtype=amp_dtype, device=device)
        if model.has_separate_critic
        else None
    )
    buf_h_bc0_init = (
        torch.empty((1, H_halves, L_h, bc_ref_model.gru_dim), dtype=amp_dtype, device=device)
        if bc_ref_model is not None
        else None
    )

    # Static GPU k_tables updated in-place so Stage-2/3 CUDA Graphs always see live weights!
    with torch.no_grad():
        d_k_tab_live = pol_inf.encode_coarse_table(sp_table_inf).contiguous()
        d_k_tab_opp = opp_inf.encode_coarse_table(sp_table_inf).contiguous() if opp_inf is not None else None
        d_k_tab_opp_alt = opp_inf_alt.encode_coarse_table(sp_table_inf).contiguous() if opp_inf_alt is not None else None
    d_k_tab_opp_slots = [d_k_tab_opp, d_k_tab_opp_alt]

    spatial_ent_coef = float(getattr(args, "spatial_ent_coef", -1.0))
    spatial_ent_coef_end = float(getattr(args, "spatial_ent_coef_end", -1.0))

    # Bind Stage-1 store CUDA Graphs + Stage-2/3 padded Coarse/Fine CUDA Graphs per half!
    cf_graphs: List[_SpatialCoarseFineGraphs] = []
    for h_i in range(H_halves):
        trunk_runners[h_i].bind_store_buffers(
            buf_obs[:, h_i], buf_tmask[:, h_i], buf_mids[:, h_i],
            buf_at[:, h_i], buf_logp[:, h_i], buf_val[:, h_i],
            buf_fbits[:, h_i], buf_ac[:, h_i], buf_af[:, h_i],
            use_cuda_graph=use_cuda_graph,
            buf_logp_c_h=buf_logp_c[:, h_i],
            buf_logp_f_h=buf_logp_f[:, h_i],
            buf_pi_logp_h=(buf_pi_logp[:, h_i] if buf_pi_logp is not None else None),
            buf_pi_logp_c_h=(buf_pi_logp_c[:, h_i] if buf_pi_logp_c is not None else None),
        )
        n_l_h = N_h + n_sp_list[h_i]
        cap_l = min(n_l_h, max(256, ((n_l_h // 4 + 63) & ~63)))
        cap_p = min(n_pfsp_list[h_i], max(128, ((n_pfsp_list[h_i] // 3 + 63) & ~63))) if n_pfsp_list[h_i] > 0 else 0
        cap_l_small = min(128, cap_l) if cap_l > 128 else 0
        cap_p_small = min(64, cap_p) if (cap_l_small > 0 and cap_p > 0) else 0
        cf_graphs.append(
            _SpatialCoarseFineGraphs(
                pol_inf=pol_inf,
                opp_inf=opp_inf,
                tr=trunk_runners[h_i],
                sl=sparse_live[h_i],
                sp=sparse_pfsp[h_i],
                d_k_tab_live=d_k_tab_live,
                d_k_tab_opp=d_k_tab_opp,
                bit_masks_64=bit_masks_64,
                cap_live=cap_l,
                cap_pf=cap_p,
                use_cuda_graph=use_cuda_graph,
                cap_live_small=cap_l_small,
                cap_pf_small=cap_p_small,
                fine_tables=fine_tables,
                coarse_explore_eps=coarse_explore_eps,
                opp_inf_alt=opp_inf_alt,
                d_k_tab_opp_alt=d_k_tab_opp_alt,
                d_pfsp_slot_is_alt=d_pfsp_slot_is_alt_list[h_i],
            )
        )

    # Double-buffered PPO storage (aliased to buf_* when sync PPO; copied when async PPO)
    if use_async_ppo:
        ppo_obs = torch.empty_like(buf_obs)
        ppo_tmask = torch.empty_like(buf_tmask)
        ppo_cbits = torch.empty_like(buf_cbits)
        ppo_fbits = torch.empty_like(buf_fbits)
        ppo_mids = torch.empty_like(buf_mids)
        ppo_at = torch.empty_like(buf_at)
        ppo_ac = torch.empty_like(buf_ac)
        ppo_af = torch.empty_like(buf_af)
        ppo_logp = torch.empty_like(buf_logp)
        ppo_logp_c = torch.empty_like(buf_logp_c)
        ppo_logp_f = torch.empty_like(buf_logp_f)
        ppo_val = torch.empty_like(buf_val)
        ppo_rew = torch.empty_like(buf_rew)
        ppo_done_t = torch.empty_like(buf_done_t)
        ppo_next_val = torch.empty((L,), dtype=torch.float32, device=device)
        ppo_ref_logp = torch.empty((T, L), dtype=torch.float32, device=device)
        ppo_ref_logp_c = torch.zeros((T, L), dtype=torch.float32, device=device)
        ppo_ref_logp_f = torch.zeros((T, L), dtype=torch.float32, device=device)
        ppo_h0_init = torch.empty_like(buf_h0_init)
        ppo_hc0_init = torch.empty_like(buf_hc0_init) if buf_hc0_init is not None else None
        ppo_h_bc0_init = torch.empty_like(buf_h_bc0_init) if buf_h_bc0_init is not None else None
        ppo_done_cpu = np.zeros((T, L), dtype=np.bool_)
        ppo_is_place_cpu = np.zeros((T, L), dtype=np.bool_)
        ppo_vg = torch.empty_like(buf_vg) if buf_vg is not None else None
        ppo_vg_cpu = np.ones((T, L), dtype=np.bool_)
    else:
        ppo_obs = buf_obs
        ppo_tmask = buf_tmask
        ppo_cbits = buf_cbits
        ppo_fbits = buf_fbits
        ppo_mids = buf_mids
        ppo_at = buf_at
        ppo_ac = buf_ac
        ppo_af = buf_af
        ppo_logp = buf_logp
        ppo_logp_c = buf_logp_c
        ppo_logp_f = buf_logp_f
        ppo_val = buf_val
        ppo_rew = buf_rew
        ppo_done_t = buf_done_t
        ppo_next_val = torch.empty((L,), dtype=torch.float32, device=device)
        ppo_ref_logp = None
        ppo_ref_logp_c = None
        ppo_ref_logp_f = None
        ppo_h0_init = buf_h0_init
        ppo_hc0_init = buf_hc0_init
        ppo_h_bc0_init = buf_h_bc0_init
        ppo_done_cpu = buf_done_cpu.reshape(T, L)
        ppo_is_place_cpu = buf_is_place_cpu.reshape(T, L)
        ppo_vg = buf_vg
        ppo_vg_cpu = buf_vg_cpu.reshape(T, L)

    # Pinned ring buffer for build_packed_gru_plan_into + CPU-precomputed placement indices (ZERO PPO GPU syncs!)
    # Guarantee exact divisibility (L % n_mbs == 0) so every learner is covered by V-trace ref & PPO epochs!
    n_mbs = max(1, min(int(args.minibatches), L))
    while n_mbs > 1 and (L % n_mbs) != 0:
        n_mbs -= 1
    if n_mbs != int(args.minibatches):
        print(f"[SPATIAL-PPO] Adjusted minibatches {args.minibatches} -> {n_mbs} to divide learners={L} evenly.", flush=True)
    mb_envs = L // n_mbs
    n_tok_mb = T * mb_envs
    pack_slots = max(16, n_mbs * (args.ppo_epochs + 2)) if use_async_ppo else 4
    h_pack_flat = torch.empty((pack_slots, n_tok_mb), dtype=torch.int64, pin_memory=pin)
    h_pack_bs = torch.empty((pack_slots, T), dtype=torch.int64, pin_memory=pin)
    h_pack_isrc = torch.empty((pack_slots, mb_envs), dtype=torch.int64, pin_memory=pin)
    h_pack_idst = torch.empty((pack_slots, mb_envs), dtype=torch.int64, pin_memory=pin)
    h_pack_pidx = torch.empty((pack_slots, n_tok_mb), dtype=torch.int64, pin_memory=pin)
    np_pack_flat = h_pack_flat.numpy()
    np_pack_bs = h_pack_bs.numpy()
    np_pack_isrc = h_pack_isrc.numpy()
    np_pack_idst = h_pack_idst.numpy()
    np_pack_pidx = h_pack_pidx.numpy()
    pack_events = [torch.cuda.Event() if use_cuda else None for _ in range(pack_slots)]
    pack_used = [False] * pack_slots
    pack_ring_idx = 0

    # Streams & events for Async Pipelined PPO
    rollout_stream = torch.cuda.Stream(priority=-1) if use_async_ppo else None
    ppo_stream = torch.cuda.Stream(priority=0) if use_async_ppo else None
    rollout_ready_event = torch.cuda.Event() if use_async_ppo else None
    ppo_done_event = torch.cuda.Event() if use_async_ppo else None
    # Pinned scalar telemetry buffer for async PPO metrics (1 sync at end of update, 0 inside MB loop!)
    h_metrics = torch.zeros((7,), dtype=torch.float32, pin_memory=pin)
    d_metrics = torch.zeros((7,), dtype=torch.float32, device=device)

    prev_done_list = [np.zeros(N_h, dtype=np.bool_) for _ in range(H_halves)]
    t_start = time.perf_counter()
    wall_start = time.time()
    ep_wins = 0
    ep_losses = 0
    ep_draws = 0
    ep_rnd_sum = 0.0
    total_steps = 0
    opp_ep_wins = 0.0
    opp_ep_games = 0.0

    # Live dashboard status JSON writer (matches rl/train_ppo.py schema for SSE dashboard)
    status_path = Path("logs") / "current_run.json"
    runs_dir = Path("logs") / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    save_slug = Path(args.save_dir).name if args.save_dir else "spatial"
    if save_slug.startswith("checkpoints_"):
        save_slug = save_slug[len("checkpoints_"):]
    cycle_num = int(args.cycle) if getattr(args, "cycle", 0) > 0 else 0
    if cycle_num <= 0 and args.init_ckpt:
        m_c = re.search(r"_c(\d+)(?:\D|$)", Path(args.init_ckpt).stem)
        if m_c:
            cycle_num = int(m_c.group(1)) + 1
    if cycle_num <= 0:
        cand_dirs = [Path(args.league_dir)] if args.league_dir else []
        if args.save_dir:
            cand_dirs.append(Path(args.save_dir) / "league")
            cand_dirs.append(Path(args.save_dir))
        found_c = []
        for cd in cand_dirs:
            if cd.exists():
                for fp in cd.glob("*.pt"):
                    m_c = re.search(r"_c(\d+)(?:\D|$)", fp.stem)
                    if m_c:
                        found_c.append(int(m_c.group(1)))
        cycle_num = (max(found_c) + 1) if found_c else 1
    run_title = args.run_name.strip() if args.run_name else f"{save_slug}_{model.hidden}_c{cycle_num}"
    safe_slug = "".join(c if (c.isalnum() or c in "-_") else "_" for c in run_title).strip("_") or "spatial"
    run_status_path = runs_dir / f"{safe_slug}_{int(wall_start)}_{os.getpid()}.json"
    dash_wins: deque = deque(maxlen=1000)
    dash_rnds: deque = deque(maxlen=1000)
    run_history: list[dict] = []
    last_status_t = 0.0
    steps_per_update = T * L
    first_upd = start_upd + 1
    end_upd = start_upd + args.updates
    target_steps = args.updates * steps_per_update
    tick_hz = float(getattr(btdb_env, "TICK_HZ", 20.0))

    save_executor = ThreadPoolExecutor(max_workers=1)
    pending_saves = []

    def _write_live_status(
        upd_i: int, sps_val: float, wr_val: float, avgr_val: float,
        pg_val: float, vf_val: float, kl_val: float,
        ent_t_val: float, ent_c_val: float, ent_f_val: float,
        ep_cnt: int, done_flag: bool = False,
    ):
        try:
            now_s = time.perf_counter()
            elapsed_s = now_s - t_start
            done_u = max(0, upd_i - first_upd + 1)
            prog_pct = 100.0 * min(1.0, done_u / max(1, args.updates))
            rem_steps = max(0, target_steps - total_steps)
            eta_s = 0.0 if done_flag else (rem_steps / max(1.0, sps_val))
            pt = {
                "upd": int(upd_i),
                "steps": int(total_steps),
                "sps": round(float(sps_val), 1),
                "x_rt": round(float(sps_val * args.frame_skip / tick_hz), 1),
                "win": round(float(wr_val), 2),
                "avgR": round(float(avgr_val), 2),
                "pg": round(float(pg_val), 5),
                "vf": round(float(vf_val), 4),
                "ent": round(float(ent_t_val), 3),
                "kl": round(float(kl_val), 4),
                "entC": round(float(ent_c_val), 2),
                "entF": round(float(ent_f_val), 2),
                "ep": int(ep_cnt),
            }
            if run_history and run_history[-1]["upd"] == pt["upd"]:
                run_history[-1] = pt
            else:
                run_history.append(pt)
            payload = {
                "id": f"{safe_slug}_{int(wall_start)}_{os.getpid()}",
                "title": run_title,
                "pid": os.getpid(),
                "status": "COMPLETED" if done_flag else "RUNNING",
                "updated_at": time.time(),
                "started_at": wall_start,
                "elapsed_s": round(elapsed_s, 1),
                "eta_s": round(eta_s, 1),
                "phase": "SPATIAL",
                "cycle": int(cycle_num),
                "mode": int(args.mode),
                "league_snapshots": int(len(league_sds)),
                "data_dir": args.data_dir,
                "ckpt_dir": args.save_dir,
                "resume": args.init_ckpt,
                "exploiter_target": "",
                "exploiter_out": "",
                "arch": f"{model.hidden}/{model.gru_dim}",
                "num_envs": int(N),
                "learners": int(L),
                "steps_per_update": int(steps_per_update),
                "sim2real": bool(use_sim2real),
                "drill_mix": bool(args.drill_mix),
                "start_update": int(first_upd),
                "update": int(upd_i),
                "total_updates": int(end_upd),
                "progress_pct": round(prog_pct, 2),
                "steps": int(total_steps),
                "target_steps": int(target_steps),
                "latest": pt,
                "history": run_history[-800:],
            }
            encoded = json.dumps(payload)
            run_tmp = run_status_path.with_suffix(f".{os.getpid()}.tmp")
            run_tmp.write_text(encoded, encoding="utf-8")
            os.replace(run_tmp, run_status_path)
            cur_tmp = status_path.with_suffix(f".{os.getpid()}.tmp")
            cur_tmp.write_text(encoded, encoding="utf-8")
            os.replace(cur_tmp, status_path)
        except Exception:
            pass

    def _step_env_half(h_i: int) -> int:
        pk = packs[h_i]
        at_all = np_at_all_list[h_i]
        at0 = at_all[:N_h]
        ac0 = np_ac0_list[h_i]
        af0 = np_af0_list[h_i]
        if n_ext_list[h_i] > 0:
            at1 = at_all[N_h:]
            ac1 = np_ac1_list[h_i]
            af1 = np_af1_list[h_i]
        else:
            at1 = ac1 = af1 = None
        return envs[h_i].step_spatial_into_bf16(
            at0, ac0, af0,
            at1, ac1, af1,
            pk.np_o0, pk.np_tm0, None,
            pk.np_r0, pk.np_done, pk.np_rounds, pk.np_winners,
            obs_p1=pk.np_o1, type_mask_p1=pk.np_tm1, coarse_bits_p1=None,
            map_ids=pk.np_mids,
            is_forked_out=(is_forked_np_list[h_i] if fork_enabled else None),
        )

    def _finish_half_step(h_i: int, step_t: int, done_count: int) -> None:
        nonlocal ep_wins, ep_losses, ep_draws, ep_rnd_sum
        pk = packs[h_i]
        np_buf_rew[step_t, h_i, :N_h] = pk.np_r0
        np_buf_done_t[step_t, h_i, :N_h] = pk.np_done
        if dual_sp:
            sp_eidx = sp_env_idx_np_list[h_i]
            np.take(pk.np_r0, sp_eidx, out=sp_rew_tmp[h_i])
            np.negative(sp_rew_tmp[h_i], out=np_buf_rew[step_t, h_i, N_h:L_h])
            np.take(pk.np_done, sp_eidx, out=np_buf_done_t[step_t, h_i, N_h:L_h])
        if has_league and n_pfsp_list[h_i] > 0 and len(league_steps) > 0:
            opps_step = pfsp_env_opp_idx[h_i]
            valid_opps = opps_step[(opps_step >= 0) & (opps_step < len(league_steps))]
            if valid_opps.size > 0:
                league_steps[: len(league_steps)] += np.bincount(valid_opps, minlength=len(league_steps))
        if done_count:
            np.greater(pk.np_done, 0.5, out=prev_done_list[h_i])
            done_indices = np.flatnonzero(prev_done_list[h_i])
            e2p = env_to_pfsp_local[h_i]
            slots_arr = pfsp_env_slot_cpu[h_i]
            opps_arr = pfsp_env_opp_idx[h_i]
            for di in done_indices:
                rnd_f = float(pk.np_rounds[di])
                ep_rnd_sum += rnd_f
                dash_rnds.append(rnd_f)
                w = int(pk.np_winners[di])
                if w > 0:
                    ep_wins += 1
                    score = 1.0
                elif w < 0:
                    ep_losses += 1
                    score = 0.0
                else:
                    ep_draws += 1
                    score = 0.5
                dash_wins.append(score)
                j_pf = int(e2p[di])
                if j_pf >= 0 and has_league:
                    played_opp = int(opps_arr[j_pf])
                    if 0 <= played_opp < len(league_wins):
                        league_wins[played_opp] += score
                        league_games[played_opp] += 1.0
                        if pfsp_ema_alpha > 0.0:
                            league_wr_ema[played_opp] = (
                                (1.0 - pfsp_ema_alpha) * league_wr_ema[played_opp]
                                + pfsp_ema_alpha * score
                            )
                    # Whole-episode drain PFSP: flip env to active_pfsp_slot ONLY on done == 1!
                    if slots_arr[j_pf] != active_pfsp_slot or opps_arr[j_pf] != slot_opp_idx[active_pfsp_slot]:
                        slots_arr[j_pf] = active_pfsp_slot
                        opps_arr[j_pf] = slot_opp_idx[active_pfsp_slot]
                        pfsp_slot_dirty[h_i] = True
            if fork_burnin > 0:
                fk = is_forked_np_list[h_i] > 0
                d_b = prev_done_list[h_i]
                brem = burnin_rem_list[h_i]
                brem[:N_h][d_b & fk] = fork_burnin
                brem[:N_h][d_b & (~fk)] = 0
                if dual_sp:
                    sp_eidx = sp_env_idx_np_list[h_i]
                    d_sp = d_b[sp_eidx]
                    fk_sp = fk[sp_eidx]
                    brem[N_h:L_h][d_sp & fk_sp] = fork_burnin
                    brem[N_h:L_h][d_sp & (~fk_sp)] = 0
            if rush_lock_enabled and rush_lock_rng is not None:
                if cur_rush_lock_prob >= 1.0:
                    rush_lock_ep_active[h_i][done_indices] = True
                elif cur_rush_lock_prob <= 0.0:
                    rush_lock_ep_active[h_i][done_indices] = False
                else:
                    rush_lock_ep_active[h_i][done_indices] = (
                        rush_lock_rng.random(done_indices.size) < cur_rush_lock_prob
                    )
                envs[h_i].set_rush_lock_ep_locked(rush_lock_ep_active[h_i])
        else:
            prev_done_list[h_i].fill(False)
        if rush_lock_enabled:
            apply_rush_lock_mask_inplace(
                pk.np_o0, pk.np_tm0, pk.np_tm1, ext_idx_list[h_i],
                rush_lock_ep_active[h_i], rush_lock_until_round, rush_lock_indices,
            )

    ev_at_d2h = torch.cuda.Event() if use_cuda else None
    ev_fine_d2h = torch.cuda.Event() if use_cuda else None

    @torch.no_grad()
    def _act_half_step(h_i: int, step_t: int) -> None:
        pk = packs[h_i]
        tr = trunk_runners[h_i]
        cf = cf_graphs[h_i]
        n_sp_h = n_sp_list[h_i]
        n_pf_h = n_pfsp_list[h_i]

        # 1. Single packed H2D + CUDA-graphed Stage-1 trunk + action_type sampling;
        #    record event after D2H so tr.run_store() overlaps with CPU coarse-mask lookup!
        if pfsp_slot_dirty[h_i] and d_pfsp_slot_is_alt_list[h_i] is not None:
            d_pfsp_slot_is_alt_list[h_i].copy_(
                torch.from_numpy(pfsp_env_slot_cpu[h_i] == 1).to(device, non_blocking=use_cuda),
                non_blocking=use_cuda,
            )
            pfsp_slot_dirty[h_i] = False
        pk.copy_h2d(non_blocking=use_cuda)
        tr.run()
        h_at_all_list[h_i].copy_(tr.d_at_all, non_blocking=use_cuda)
        if ev_at_d2h is not None:
            ev_at_d2h.record(torch.cuda.current_stream())
        tr.run_store()
        buf_done_cpu[step_t, h_i, :N_h] = prev_done_list[h_i]
        if dual_sp:
            buf_done_cpu[step_t, h_i, N_h:L_h] = prev_done_list[h_i][sp_env_idx_np_list[h_i]]
        if fork_burnin > 0:
            brem = burnin_rem_list[h_i]
            vg_now = brem <= 0
            buf_vg_cpu[step_t, h_i] = vg_now
            if np_buf_vg is not None:
                np_buf_vg[step_t, h_i] = vg_now
            brem[brem > 0] -= 1
        buf_is_place_cpu[step_t, h_i].fill(False)

        if ev_at_d2h is not None:
            ev_at_d2h.synchronize()

        at_all = np_at_all_list[h_i]
        at0_np = at_all[:N_h]
        p0_loc = np.flatnonzero((at0_np >= 1) & (at0_np <= 3))
        k0 = int(p0_loc.size)

        if n_sp_h > 0:
            at_sp_np = at_all[N_h : N_h + n_sp_h]
            sp_loc = np.flatnonzero((at_sp_np >= 1) & (at_sp_np <= 3))
            k1 = int(sp_loc.size)
        else:
            sp_loc = np.empty((0,), dtype=np.int64)
            k1 = 0

        if n_pf_h > 0:
            at_pf_np = at_all[N_h + n_sp_h :]
            pf_loc = np.flatnonzero((at_pf_np >= 1) & (at_pf_np <= 3))
            k2 = int(pf_loc.size)
        else:
            pf_loc = np.empty((0,), dtype=np.int64)
            k2 = 0

        k_live = k0 + k1
        if k_live == 0 and k2 == 0:
            return
        k_learn = k_live if dual_sp else k0

        env_h = envs[h_i]
        ext_h = ext_idx_list[h_i]
        sl = sparse_live[h_i]
        sp = sparse_pfsp[h_i]

        slots0 = (at0_np[p0_loc] - 1).astype(np.int64, copy=False) if k0 > 0 else np.empty((0,), dtype=np.int64)
        slots1 = (at_all[N_h + sp_loc] - 1).astype(np.int64, copy=False) if k1 > 0 else np.empty((0,), dtype=np.int64)
        ext_sp_glob = ext_h[sp_loc] if k1 > 0 else np.empty((0,), dtype=np.int64)
        slots2 = (at_all[N_h + n_sp_h + pf_loc] - 1).astype(np.int64, copy=False) if k2 > 0 else np.empty((0,), dtype=np.int64)
        ext_pf_glob = ext_h[n_sp_h + pf_loc] if k2 > 0 else np.empty((0,), dtype=np.int64)

        # Ultra-fast Fused GPU Coarse+Fine CUDA Graph path (ONLY 2 syncs/half-step total, 1 packed H2D, 1 packed D2H!)
        if cf.fused_enabled and k_live <= cf.cap_live and k2 <= cf.cap_pf:
            if cf.small_fused_enabled and k_live <= cf.cap_live_small and k2 <= cf.cap_pf_small:
                bkt_l, bkt_p, fg_fused = cf.bkt_live_small, cf.bkt_pf_small, cf.small_fused_graph
            else:
                bkt_l, bkt_p, fg_fused = cf.bkt_live_large, cf.bkt_pf_large, cf.fused_graph

            ov_l = False
            ov_p = False
            if k_live > 0:
                ov_l = bool(env_h.get_spatial_coarse_and_towers_both_into(
                    p0_loc, slots0, ext_sp_glob, slots1,
                    bkt_l.np_cbits[:k_live], bkt_l.np_towers[:k_live],
                ))
            if k2 > 0 and bkt_p is not None:
                ov_p = bool(env_h.get_spatial_coarse_and_towers_into(
                    1, ext_pf_glob, slots2,
                    bkt_p.np_cbits[:k2], bkt_p.np_towers[:k2],
                ))

            if not (ov_l or ov_p):
                cl = bkt_l.cap
                if k0 > 0:
                    bkt_l.np_idx[:k0] = p0_loc
                    bkt_l.np_slots[:k0] = slots0
                if k1 > 0:
                    bkt_l.np_idx[k0:k_live] = N_h + sp_loc
                    bkt_l.np_slots[k0:k_live] = slots1
                if k_live < cl:
                    bkt_l.np_idx[k_live:cl] = 0
                    bkt_l.np_slots[k_live:cl] = 0
                    bkt_l.np_cbits[k_live:cl, 0] = 1
                    bkt_l.np_towers[k_live:cl, :, 2] = -1.0
                bkt_l.copy_h2d(non_blocking=True)

                if bkt_p is not None:
                    cp = bkt_p.cap
                    if k2 > 0:
                        bkt_p.np_idx[:k2] = pf_loc
                        bkt_p.np_slots[:k2] = slots2
                    if k2 < cp:
                        bkt_p.np_idx[k2:cp] = 0
                        bkt_p.np_slots[k2:cp] = 0
                        bkt_p.np_cbits[k2:cp, 0] = 1
                        bkt_p.np_towers[k2:cp, :, 2] = -1.0
                    bkt_p.copy_h2d(non_blocking=True)

                fg_fused.replay()
                if k_live > 0:
                    cf.h_out_live[:k_live].copy_(cf.d_out_live[:k_live], non_blocking=True)
                if k2 > 0 and cf.h_out_pf is not None and cf.d_out_pf is not None:
                    cf.h_out_pf[:k2].copy_(cf.d_out_pf[:k2], non_blocking=True)
                if ev_fine_d2h is not None:
                    ev_fine_d2h.record(torch.cuda.current_stream())

                # Scatter learner (P0 + optional P1_sp) placement labels, masks, and decoupled logps asynchronously!
                if k_learn > 0:
                    lrn_idx_g = bkt_l.d_idx[:k_learn]
                    buf_ac[step_t, h_i].index_copy_(0, lrn_idx_g, cf.d_cact_live[:k_learn])
                    buf_af[step_t, h_i].index_copy_(0, lrn_idx_g, cf.d_fact_live[:k_learn])
                    buf_cbits[step_t, h_i].index_copy_(0, lrn_idx_g, bkt_l.d_cbits[:k_learn])
                    buf_fbits[step_t, h_i].index_copy_(0, lrn_idx_g, cf.d_fbits_live[:k_learn])
                    fb_valid = (cf.d_fbits_live[:k_learn] != 0).float()
                    buf_logp_c[step_t, h_i].index_copy_(0, lrn_idx_g, cf.d_logp_c_live[:k_learn] * fb_valid)
                    buf_logp_f[step_t, h_i].index_copy_(0, lrn_idx_g, cf.d_logp_f_live[:k_learn] * fb_valid)
                    if buf_pi_logp_c is not None:
                        buf_pi_logp_c[step_t, h_i].index_copy_(0, lrn_idx_g, cf.d_logp_pi_c_live[:k_learn] * fb_valid)

                if ev_fine_d2h is not None:
                    ev_fine_d2h.synchronize()
                else:
                    torch.cuda.current_stream().synchronize()

                if k_learn > 0:
                    buf_is_place_cpu[step_t, h_i, bkt_l.np_idx[:k_learn]] = (cf.np_out_live[:k_learn, 2] != 0)
                if k0 > 0:
                    np_ac0_list[h_i][p0_loc] = cf.np_out_live[:k0, 0]
                    np_af0_list[h_i][p0_loc] = cf.np_out_live[:k0, 1]
                if k1 > 0:
                    np_ac1_list[h_i][sp_loc] = cf.np_out_live[k0:k_live, 0]
                    np_af1_list[h_i][sp_loc] = cf.np_out_live[k0:k_live, 1]
                if k2 > 0 and cf.np_out_pf is not None:
                    np_ac1_list[h_i][n_sp_h + pf_loc] = cf.np_out_pf[:k2, 0]
                    np_af1_list[h_i][n_sp_h + pf_loc] = cf.np_out_pf[:k2, 1]
                return
            else:
                # Rare >64 towers overflow: reuse already-fetched coarse bitmasks and fall through to exact Rust fine!
                if k_live > 0:
                    sl.np_cbits[:k_live] = bkt_l.np_cbits[:k_live]
                if k2 > 0 and sp is not None and bkt_p is not None:
                    sp.np_cbits[:k2] = bkt_p.np_cbits[:k2]
                cbits_prefetched = True
        else:
            cbits_prefetched = False

        # Populate sparse scratch inputs (for legacy 2-graph, burst k > cap, >64-tower overflow, or eager CPU/GPU)
        if k_live > 0:
            if not cbits_prefetched:
                env_h.get_spatial_coarse_bits_both_into(p0_loc, slots0, ext_sp_glob, slots1, sl.np_cbits[:k_live])
            if k0 > 0:
                sl.np_idx[:k0] = p0_loc
                sl.np_slots[:k0] = slots0
            if k1 > 0:
                sl.np_idx[k0:k_live] = N_h + sp_loc
                sl.np_slots[k0:k_live] = slots1

        if k2 > 0 and sp is not None:
            if not cbits_prefetched:
                env_h.get_spatial_coarse_bits_into(1, ext_pf_glob, slots2, sp.np_cbits[:k2])
            sp.np_idx[:k2] = pf_loc
            sp.np_slots[:k2] = slots2

        # Legacy 2-graph CUDA path (when fine_tables is unavailable) or exact eager fallback
        if cf.enabled and (not cf.fused_enabled) and k_live <= cf.cap_live and k2 <= cf.cap_pf:
            if cf.small_enabled and k_live <= cf.cap_live_small and k2 <= cf.cap_pf_small:
                cl, cp = cf.cap_live_small, cf.cap_pf_small
                cg, fg = cf.small_coarse_graph, cf.small_fine_graph
            else:
                cl, cp = cf.cap_live, cf.cap_pf
                cg, fg = cf.coarse_graph, cf.fine_graph
            if k_live < cl:
                sl.np_idx[k_live:cl] = 0
                sl.np_slots[k_live:cl] = 0
                sl.np_cbits[k_live:cl, 0] = 1
            sl.d_idx[:cl].copy_(sl.h_idx[:cl], non_blocking=True)
            sl.d_slots[:cl].copy_(sl.h_slots[:cl], non_blocking=True)
            sl.d_cbits[:cl].copy_(sl.h_cbits[:cl], non_blocking=True)
            if cp > 0 and sp is not None:
                if k2 < cp:
                    sp.np_idx[k2:cp] = 0
                    sp.np_slots[k2:cp] = 0
                    sp.np_cbits[k2:cp, 0] = 1
                sp.d_idx[:cp].copy_(sp.h_idx[:cp], non_blocking=True)
                sp.d_slots[:cp].copy_(sp.h_slots[:cp], non_blocking=True)
                sp.d_cbits[:cp].copy_(sp.h_cbits[:cp], non_blocking=True)

            cg.replay()
            if k_live > 0:
                sl.h_cact[:k_live].copy_(cf.d_cact_live[:k_live], non_blocking=True)
            if k2 > 0 and sp is not None:
                sp.h_cact[:k2].copy_(cf.d_cact_pf[:k2], non_blocking=True)
            torch.cuda.current_stream().synchronize()

            if k_live > 0:
                env_h.get_spatial_fine_bits_both_into(
                    p0_loc, slots0, sl.np_cact[:k0],
                    ext_sp_glob, slots1, sl.np_cact[k0:k_live],
                    sl.np_fbits[:k_live],
                )
            if k_live < cl:
                sl.np_fbits[k_live:cl] = 1
            sl.d_fbits[:cl].copy_(sl.h_fbits[:cl], non_blocking=True)
            if cp > 0 and sp is not None:
                if k2 > 0:
                    env_h.get_spatial_fine_bits_into(1, ext_pf_glob, slots2, sp.np_cact[:k2], sp.np_fbits[:k2])
                if k2 < cp:
                    sp.np_fbits[k2:cp] = 1
                sp.d_fbits[:cp].copy_(sp.h_fbits[:cp], non_blocking=True)

            fg.replay()
            if k_live > 0:
                sl.h_fact[:k_live].copy_(cf.d_fact_live[:k_live], non_blocking=True)
            if k2 > 0 and sp is not None:
                sp.h_fact[:k2].copy_(cf.d_fact_pf[:k2], non_blocking=True)
            if ev_fine_d2h is not None:
                ev_fine_d2h.record(torch.cuda.current_stream())

            if k_learn > 0:
                lrn_idx_g = sl.d_idx[:k_learn]
                buf_ac[step_t, h_i].index_copy_(0, lrn_idx_g, cf.d_cact_live[:k_learn])
                buf_af[step_t, h_i].index_copy_(0, lrn_idx_g, cf.d_fact_live[:k_learn])
                buf_cbits[step_t, h_i].index_copy_(0, lrn_idx_g, sl.d_cbits[:k_learn])
                buf_fbits[step_t, h_i].index_copy_(0, lrn_idx_g, sl.d_fbits[:k_learn])
                fb_valid = (sl.d_fbits[:k_learn] != 0).float()
                buf_logp_c[step_t, h_i].index_copy_(0, lrn_idx_g, cf.d_logp_c_live[:k_learn] * fb_valid)
                buf_logp_f[step_t, h_i].index_copy_(0, lrn_idx_g, cf.d_logp_f_live[:k_learn] * fb_valid)
                if buf_pi_logp_c is not None:
                    buf_pi_logp_c[step_t, h_i].index_copy_(0, lrn_idx_g, cf.d_logp_pi_c_live[:k_learn] * fb_valid)
                buf_is_place_cpu[step_t, h_i, sl.np_idx[:k_learn]] = (sl.np_fbits[:k_learn] != 0)

            if ev_fine_d2h is not None:
                ev_fine_d2h.synchronize()
            else:
                torch.cuda.current_stream().synchronize()
        else:
            # Exact eager fallback for CPU, --no-cuda-graph, >64-tower overflow, or burst step where k > cap
            if k_live > 0:
                sl.d_idx[:k_live].copy_(sl.h_idx[:k_live], non_blocking=use_cuda)
                sl.d_slots[:k_live].copy_(sl.h_slots[:k_live], non_blocking=use_cuda)
                sl.d_cbits[:k_live].copy_(sl.h_cbits[:k_live], non_blocking=use_cuda)
                idx_l = sl.d_idx[:k_live]
                slots_l = sl.d_slots[:k_live]
                cbits_l = sl.d_cbits[:k_live]
                h_p_l = tr.d_h_out_live.index_select(0, idx_l)
                mids_l = tr.d_mids_live.index_select(0, idx_l)
                c_mask_l = unpack_u64_bits_1200(cbits_l, bit_masks_64)
                c_logits_l = pol_inf.coarse_logits_for_placements(h_p_l, slots_l, mids_l, d_k_tab_live)
                if k_learn > 0:
                    c_act_lrn, logp_c_lrn, logp_pi_c_lrn = _masked_log_softmax_and_sample(
                        c_logits_l[:k_learn], c_mask_l[:k_learn], greedy=False, explore_eps=coarse_explore_eps
                    )
                    if k_learn < k_live:
                        c_act_rest = _masked_sample_only(c_logits_l[k_learn:], c_mask_l[k_learn:], greedy=False)
                        c_act_l = torch.cat((c_act_lrn, c_act_rest), dim=0)
                    else:
                        c_act_l = c_act_lrn
                else:
                    c_act_l = _masked_sample_only(c_logits_l, c_mask_l, greedy=False)
                    logp_c_lrn = None
                    logp_pi_c_lrn = None
                sl.h_cact[:k_live].copy_(c_act_l, non_blocking=use_cuda)

            if k2 > 0 and sp is not None and opp_inf is not None and d_k_tab_opp is not None:
                sp.d_idx[:k2].copy_(sp.h_idx[:k2], non_blocking=use_cuda)
                sp.d_slots[:k2].copy_(sp.h_slots[:k2], non_blocking=use_cuda)
                sp.d_cbits[:k2].copy_(sp.h_cbits[:k2], non_blocking=use_cuda)
                idx_p = sp.d_idx[:k2]
                slots_p = sp.d_slots[:k2]
                h_p_pf = tr.d_h_out_pfsp.index_select(0, idx_p)
                mids_pf = tr.d_mids_pfsp.index_select(0, idx_p)
                c_mask_pf = unpack_u64_bits_1200(sp.d_cbits[:k2], bit_masks_64)
                c_logits_pf = opp_inf.coarse_logits_for_placements(h_p_pf, slots_p, mids_pf, d_k_tab_opp)
                if opp_inf_alt is not None and d_k_tab_opp_alt is not None and d_pfsp_slot_is_alt_list[h_i] is not None:
                    is_alt_p = d_pfsp_slot_is_alt_list[h_i].index_select(0, idx_p).unsqueeze(-1)
                    c_logits_pf_alt = opp_inf_alt.coarse_logits_for_placements(h_p_pf, slots_p, mids_pf, d_k_tab_opp_alt)
                    c_logits_pf = torch.where(is_alt_p, c_logits_pf_alt, c_logits_pf)
                c_act_pf = _masked_sample_only(c_logits_pf, c_mask_pf, greedy=False)
                sp.h_cact[:k2].copy_(c_act_pf, non_blocking=use_cuda)

            if use_cuda:
                torch.cuda.current_stream().synchronize()

            if k_live > 0:
                env_h.get_spatial_fine_bits_both_into(
                    p0_loc, slots0, sl.np_cact[:k0],
                    ext_sp_glob, slots1, sl.np_cact[k0:k_live],
                    sl.np_fbits[:k_live],
                )
                sl.d_fbits[:k_live].copy_(sl.h_fbits[:k_live], non_blocking=use_cuda)
                f_mask_l = unpack_u64_bits_64(sl.d_fbits[:k_live], bit_masks_64)
                f_logits_l = pol_inf.fine_logits_for_placements(h_p_l, slots_l, mids_l, c_act_l, d_k_tab_live)
                if k_learn > 0:
                    f_act_lrn, logp_f_lrn, _ = _masked_log_softmax_and_sample(
                        f_logits_l[:k_learn], f_mask_l[:k_learn], greedy=False
                    )
                    if k_learn < k_live:
                        f_act_rest = _masked_sample_only(f_logits_l[k_learn:], f_mask_l[k_learn:], greedy=False)
                        f_act_l = torch.cat((f_act_lrn, f_act_rest), dim=0)
                    else:
                        f_act_l = f_act_lrn
                    lrn_idx_g = idx_l[:k_learn]
                    buf_ac[step_t, h_i].index_copy_(0, lrn_idx_g, c_act_lrn)
                    buf_af[step_t, h_i].index_copy_(0, lrn_idx_g, f_act_lrn)
                    buf_cbits[step_t, h_i].index_copy_(0, lrn_idx_g, cbits_l[:k_learn])
                    buf_fbits[step_t, h_i].index_copy_(0, lrn_idx_g, sl.d_fbits[:k_learn])
                    fb_valid = (sl.d_fbits[:k_learn] != 0).float()
                    buf_logp_c[step_t, h_i].index_copy_(0, lrn_idx_g, logp_c_lrn * fb_valid)
                    buf_logp_f[step_t, h_i].index_copy_(0, lrn_idx_g, logp_f_lrn * fb_valid)
                    if buf_pi_logp_c is not None and logp_pi_c_lrn is not None:
                        buf_pi_logp_c[step_t, h_i].index_copy_(0, lrn_idx_g, logp_pi_c_lrn * fb_valid)
                    buf_is_place_cpu[step_t, h_i, sl.np_idx[:k_learn]] = (sl.np_fbits[:k_learn] != 0)
                else:
                    f_act_l = _masked_sample_only(f_logits_l, f_mask_l, greedy=False)
                sl.h_fact[:k_live].copy_(f_act_l, non_blocking=use_cuda)

            if k2 > 0 and sp is not None and opp_inf is not None and d_k_tab_opp is not None:
                env_h.get_spatial_fine_bits_into(1, ext_pf_glob, slots2, sp.np_cact[:k2], sp.np_fbits[:k2])
                sp.d_fbits[:k2].copy_(sp.h_fbits[:k2], non_blocking=use_cuda)
                f_mask_pf = unpack_u64_bits_64(sp.d_fbits[:k2], bit_masks_64)
                f_logits_pf = opp_inf.fine_logits_for_placements(h_p_pf, slots_p, mids_pf, c_act_pf, d_k_tab_opp)
                if opp_inf_alt is not None and d_k_tab_opp_alt is not None and d_pfsp_slot_is_alt_list[h_i] is not None:
                    is_alt_p = d_pfsp_slot_is_alt_list[h_i].index_select(0, idx_p).unsqueeze(-1)
                    f_logits_pf_alt = opp_inf_alt.fine_logits_for_placements(h_p_pf, slots_p, mids_pf, c_act_pf, d_k_tab_opp_alt)
                    f_logits_pf = torch.where(is_alt_p, f_logits_pf_alt, f_logits_pf)
                f_act_pf = _masked_sample_only(f_logits_pf, f_mask_pf, greedy=False)
                sp.h_fact[:k2].copy_(f_act_pf, non_blocking=use_cuda)

            if use_cuda:
                torch.cuda.current_stream().synchronize()

        if k0 > 0:
            np_ac0_list[h_i][p0_loc] = sl.np_cact[:k0]
            np_af0_list[h_i][p0_loc] = sl.np_fact[:k0]
        if k1 > 0:
            np_ac1_list[h_i][sp_loc] = sl.np_cact[k0:k_live]
            np_af1_list[h_i][sp_loc] = sl.np_fact[k0:k_live]
        if k2 > 0:
            np_ac1_list[h_i][n_sp_h + pf_loc] = sp.np_cact[:k2]
            np_af1_list[h_i][n_sp_h + pf_loc] = sp.np_fact[:k2]

    def _select_next_pfsp_opp() -> None:
        nonlocal active_opp_idx, active_pfsp_slot
        if not has_league or opp_inf_alt is None or len(league_sds) <= 1:
            return
        # Whole-episode 2-slot drain PFSP: only load next opponent into inactive slot once 100% drained!
        inactive_slot = 1 - active_pfsp_slot
        if any(np.any(pfsp_env_slot_cpu[h_i] == inactive_slot) for h_i in range(H_halves)):
            return
        probs = compute_pfsp_probs(
            league_names,
            league_wins,
            league_games,
            league_wr_ema=league_wr_ema,
            pfsp_ema_alpha=pfsp_ema_alpha,
            pfsp_newest_frac=pfsp_newest_frac,
            pfsp_newest_prefixes=pfsp_newest_prefixes,
            pfsp_uniform=pfsp_uniform,
        )
        nxt = int(np.random.choice(len(league_sds), p=probs))
        if nxt != slot_opp_idx[active_pfsp_slot]:
            target_opp = opp_inf_slots[inactive_slot]
            target_k = d_k_tab_opp_slots[inactive_slot]
            if target_opp is not None:
                _load_state_dict_inplace(target_opp, league_sds[nxt])
                if target_k is not None:
                    with torch.no_grad():
                        target_k.copy_(target_opp.encode_coarse_table(sp_table_inf))
                if d_opp_use_s2r_slots[inactive_slot] is not None:
                    d_opp_use_s2r_slots[inactive_slot].fill_(bool(league_sim2real[nxt]))
                slot_opp_idx[inactive_slot] = nxt
                active_pfsp_slot = inactive_slot
                active_opp_idx = nxt
                if 0 <= nxt < len(league_switches):
                    league_switches[nxt] += 1

    def _prepare_pack_slot(done_2d: np.ndarray, is_place_flat: np.ndarray, mb_idx: np.ndarray):
        nonlocal pack_ring_idx
        ps = pack_ring_idx
        pack_ring_idx = (ps + 1) % pack_slots
        if use_cuda and pack_used[ps]:
            pack_events[ps].synchronize()
        n_seg, n_init, max_len = btdb_env.build_packed_gru_plan_into(
            done_2d, mb_idx, np_pack_flat[ps], np_pack_bs[ps], np_pack_isrc[ps], np_pack_idst[ps]
        )
        p_idx_np = np.flatnonzero(is_place_flat[np_pack_flat[ps]])
        n_place = int(p_idx_np.size)
        if n_place > 0:
            np_pack_pidx[ps, :n_place] = p_idx_np

        f_idx = h_pack_flat[ps].to(device, non_blocking=use_cuda)
        bs_cpu = h_pack_bs[ps, :max_len]
        isrc_t = h_pack_isrc[ps, :n_init].to(device, non_blocking=use_cuda) if n_init > 0 else None
        idst_t = h_pack_idst[ps, :n_init].to(device, non_blocking=use_cuda) if n_init > 0 else None
        p_idx_t = h_pack_pidx[ps, :n_place].to(device, non_blocking=use_cuda) if n_place > 0 else None
        if use_cuda:
            pack_events[ps].record()
            pack_used[ps] = True
        return n_seg, n_init, f_idx, bs_cpu, isrc_t, idst_t, p_idx_t, n_place

    def _compute_vf_loss(
        raw_val: torch.Tensor,
        ret_p: torch.Tensor,
        vg_p: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if model.vf_loss == "bce":
            per = F.binary_cross_entropy_with_logits(raw_val.float(), ret_p.clamp(0.0, 1.0), reduction="none")
        else:
            per = 0.5 * (raw_val.float() - ret_p).pow(2)
        if vg_p is not None:
            return (per * vg_p).sum() / vg_p.sum().clamp_min(1.0)
        return per.mean()

    def _run_ppo_update_on_current_stream(
        cur_lr: float,
        cur_critic_lr: float,
        cur_ent: float,
        cur_sp_ent: float,
        cur_bc_kl: float,
        do_vtrace_ref: bool,
        critic_only: bool = False,
    ) -> Tuple[int, Optional[torch.Tensor]]:
        """Executes GAE/V-trace + packed bf16 GRU PPO with separate actor/critic AdamW and ZERO per-MB syncs in async mode!"""
        for pg in opt_actor.param_groups:
            pg["lr"] = cur_lr
        for pg in opt_critic.param_groups:
            pg["lr"] = cur_critic_lr

        ppo_obs_flat = ppo_obs.view(-1, V4_OBS_DIM)
        ppo_tm_flat = ppo_tmask.view(-1, SPATIAL_NUM_TYPES)
        ppo_at_flat = ppo_at.view(-1)
        ppo_ac_flat = ppo_ac.view(-1)
        ppo_af_flat = ppo_af.view(-1)
        ppo_cb_flat = ppo_cbits.view(-1, SPATIAL_WORDS)
        ppo_fb_flat = ppo_fbits.view(-1)
        ppo_mi_flat = ppo_mids.view(-1)
        ppo_lp_flat = ppo_logp.view(-1)
        ppo_lpc_flat = ppo_logp_c.view(-1)
        ppo_lpf_flat = ppo_logp_f.view(-1)
        ppo_val_flat = ppo_val.view(-1)
        ppo_h0_2d = ppo_h0_init.view(1, L, model.gru_dim)
        ppo_hc0_2d = ppo_hc0_init.view(1, L, model.gru_dim) if ppo_hc0_init is not None else None
        ppo_h_bc0_2d = ppo_h_bc0_init.view(1, L, bc_ref_model.gru_dim) if (ppo_h_bc0_init is not None and bc_ref_model is not None) else None
        is_place_flat = (ppo_is_place_cpu & ppo_vg_cpu).reshape(-1) if fork_burnin > 0 else ppo_is_place_cpu.reshape(-1)
        ppo_vg_flat = ppo_vg.view(-1) if (fork_burnin > 0 and ppo_vg is not None) else None
        is_bce = (model.vf_loss == "bce")

        def _mask_obs_for_actor(obs_priv_t: torch.Tensor) -> torch.Tensor:
            if use_cuda:
                return apply_sim2real_obs_mask(obs_priv_t, sim2real_mask_inf)
            obs_f = obs_priv_t.float()
            return apply_sim2real_obs_mask(obs_f, sim2real_mask_f32)

        if do_vtrace_ref and ppo_ref_logp is not None and ppo_ref_logp_c is not None and ppo_ref_logp_f is not None:
            # Re-evaluate exact per-head logps & V under current pi_t for 1-step-lag IMPALA V-trace!
            model.eval()
            ref_lp_flat = ppo_ref_logp.view(-1)
            ppo_ref_logp_c.zero_()
            ppo_ref_logp_f.zero_()
            ref_lpc_flat = ppo_ref_logp_c.view(-1)
            ref_lpf_flat = ppo_ref_logp_f.view(-1)
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                    k_tab_ref = model.encode_coarse_table(sp_table)
                for mb in range(n_mbs):
                    mb_idx = np.arange(mb * mb_envs, (mb + 1) * mb_envs, dtype=np.int64)
                    n_seg, n_init, f_idx, bs_cpu, isrc_t, idst_t, p_idx, n_place = _prepare_pack_slot(
                        ppo_done_cpu, is_place_flat, mb_idx
                    )
                    h_in = torch.zeros((1, n_seg, model.gru_dim), dtype=amp_dtype, device=device)
                    if n_init > 0:
                        h_in[0].index_copy_(0, idst_t, ppo_h0_2d[0].index_select(0, isrc_t))
                    obs_p_priv = ppo_obs_flat.index_select(0, f_idx)
                    obs_p_act = _mask_obs_for_actor(obs_p_priv)
                    tm_p = ppo_tm_flat.index_select(0, f_idx)
                    at_p = ppo_at_flat.index_select(0, f_idx)
                    if use_cuda:
                        t_logits, v_ref_raw, h_out = model.forward_trunk_packed_bf16(obs_p_act, bs_cpu, h_in)
                    else:
                        t_logits, v_ref_raw, h_out = model.forward_trunk_packed(obs_p_act, bs_cpu, h_in.float())
                    if model.has_separate_critic and ppo_hc0_2d is not None:
                        hc_in = torch.zeros((1, n_seg, model.gru_dim), dtype=amp_dtype, device=device)
                        if n_init > 0:
                            hc_in[0].index_copy_(0, idst_t, ppo_hc0_2d[0].index_select(0, isrc_t))
                        if use_cuda:
                            v_ref_raw = model.forward_critic_packed_bf16(obs_p_priv, bs_cpu, hc_in)
                        else:
                            v_ref_raw = model.forward_critic_packed(obs_p_priv.float(), bs_cpu, hc_in.float())
                    v_ref = model.value_from_raw(v_ref_raw)
                    lp_ref_t = _masked_logp_only(t_logits, tm_p, at_p)
                    ref_lp_flat.index_copy_(0, f_idx, lp_ref_t)
                    if n_place > 0:
                        f_place = f_idx.index_select(0, p_idx)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                            slots = at_p.index_select(0, p_idx) - 1
                            mids_s = ppo_mi_flat.index_select(0, f_place)
                            ac_s = ppo_ac_flat.index_select(0, f_place)
                            af_s = ppo_af_flat.index_select(0, f_place)
                            cb_s = ppo_cb_flat.index_select(0, f_place)
                            fb_s = ppo_fb_flat.index_select(0, f_place)
                            h_p = h_out.index_select(0, p_idx)
                            c_logits = model.coarse_logits_for_placements(h_p, slots, mids_s, k_tab_ref)
                            f_logits = model.fine_logits_for_placements(h_p, slots, mids_s, ac_s, k_tab_ref)
                        lp_c = _masked_logp_only(c_logits, unpack_u64_bits_1200(cb_s, bit_masks_64), ac_s)
                        lp_f = _masked_logp_only(f_logits, unpack_u64_bits_64(fb_s, bit_masks_64), af_s)
                        ref_lpc_flat.index_copy_(0, f_place, lp_c)
                        ref_lpf_flat.index_copy_(0, f_place, lp_f)
                    ppo_val_flat.index_copy_(0, f_idx, v_ref.float())

                mu_joint = ppo_logp.view(T, L) + ppo_logp_c.view(T, L) + ppo_logp_f.view(T, L)
                pi_joint = ppo_ref_logp + ppo_ref_logp_c + ppo_ref_logp_f
                vtrace_fn = _compute_vtrace_bce_jit if is_bce else _compute_vtrace_jit
                ret, adv, _stale_kl, _rho_m = vtrace_fn(
                    ppo_rew.view(T, L),
                    ppo_done_t.view(T, L),
                    ppo_val.view(T, L),
                    ppo_next_val,
                    mu_joint,
                    pi_joint,
                    args.gamma,
                    args.gae_lambda,
                    args.vtrace_rho_bar,
                    args.vtrace_c_bar,
                )
                ppo_logp.view(T, L).copy_(ppo_ref_logp)
                ppo_logp_c.view(T, L).copy_(ppo_ref_logp_c)
                ppo_logp_f.view(T, L).copy_(ppo_ref_logp_f)
        elif has_explore_eps and buf_pi_logp is not None and buf_pi_logp_c is not None:
            # Sync PPO with off-policy exploration mixture: exact V-trace IS + exact log_pi for old_lp!
            with torch.no_grad():
                mu_joint = ppo_logp.view(T, L) + ppo_logp_c.view(T, L) + ppo_logp_f.view(T, L)
                pi_joint = buf_pi_logp.view(T, L) + buf_pi_logp_c.view(T, L) + ppo_logp_f.view(T, L)
                vtrace_fn = _compute_vtrace_bce_jit if is_bce else _compute_vtrace_jit
                ret, adv, _stale_kl, _rho_m = vtrace_fn(
                    ppo_rew.view(T, L),
                    ppo_done_t.view(T, L),
                    ppo_val.view(T, L),
                    ppo_next_val,
                    mu_joint,
                    pi_joint,
                    args.gamma,
                    args.gae_lambda,
                    args.vtrace_rho_bar,
                    args.vtrace_c_bar,
                )
                ppo_logp.copy_(buf_pi_logp)
                ppo_logp_c.copy_(buf_pi_logp_c)
        else:
            with torch.no_grad():
                if fork_burnin > 0 and ppo_vg is not None:
                    gae_m_fn = _compute_gae_bce_masked_jit if is_bce else _compute_gae_masked_jit
                    ret, adv = gae_m_fn(
                        ppo_rew.view(T, L),
                        ppo_done_t.view(T, L),
                        ppo_val.view(T, L),
                        ppo_next_val,
                        ppo_vg.view(T, L),
                        args.gamma,
                        args.gae_lambda,
                    )
                else:
                    gae_fn = _compute_gae_bce_jit if is_bce else _compute_gae_jit
                    ret, adv = gae_fn(
                        ppo_rew.view(T, L),
                        ppo_done_t.view(T, L),
                        ppo_val.view(T, L),
                        ppo_next_val,
                        args.gamma,
                        args.gae_lambda,
                    )
        if fork_burnin > 0 and ppo_vg is not None and (do_vtrace_ref or has_explore_eps):
            with torch.no_grad():
                vg_2d = ppo_vg.view(T, L)
                vg_b = vg_2d > 0.5
                vg_sum = vg_2d.sum()
                if vg_sum > 1.5:
                    mean_a = (adv * vg_2d).sum() / vg_sum
                    var_a = (((adv - mean_a) * vg_2d).pow(2)).sum() / vg_sum
                    adv = torch.where(vg_b, (adv - mean_a) / (var_a.sqrt() + 1e-8), torch.zeros_like(adv))
                else:
                    adv = torch.zeros_like(adv)

        adv_flat = adv.view(-1)
        ret_flat = ret.view(-1)

        model.train()
        d_metrics.zero_()
        n_mb_ran = 0
        stop_kl = False

        for ep in range(args.ppo_epochs):
            if stop_kl:
                break
            perm = np.random.permutation(L)
            ep_kl_acc = torch.zeros((), dtype=torch.float32, device=device)
            for mb in range(n_mbs):
                mb_idx = perm[mb * mb_envs : (mb + 1) * mb_envs].astype(np.int64)
                n_seg, n_init, f_idx, bs_cpu, isrc_t, idst_t, p_idx, n_place = _prepare_pack_slot(
                    ppo_done_cpu, is_place_flat, mb_idx
                )
                obs_p_priv = ppo_obs_flat.index_select(0, f_idx)
                ret_p = ret_flat.index_select(0, f_idx)
                vg_p = ppo_vg_flat.index_select(0, f_idx) if ppo_vg_flat is not None else None

                if critic_only:
                    # Critic warmup: NEVER step opt_actor (zero actor weight movement guaranteed!).
                    # For separate_gru, skip actor & spatial forward completely!
                    opt_critic.zero_grad(set_to_none=True)
                    if model.has_separate_critic and ppo_hc0_2d is not None:
                        hc_in = torch.zeros((1, n_seg, model.gru_dim), dtype=amp_dtype, device=device)
                        if n_init > 0:
                            hc_in[0].index_copy_(0, idst_t, ppo_hc0_2d[0].index_select(0, isrc_t))
                        if use_cuda:
                            raw_val = model.forward_critic_packed_bf16(obs_p_priv, bs_cpu, hc_in)
                        else:
                            raw_val = model.forward_critic_packed(obs_p_priv.float(), bs_cpu, hc_in.float())
                    else:
                        h_in = torch.zeros((1, n_seg, model.gru_dim), dtype=amp_dtype, device=device)
                        if n_init > 0:
                            h_in[0].index_copy_(0, idst_t, ppo_h0_2d[0].index_select(0, isrc_t))
                        obs_p_act = _mask_obs_for_actor(obs_p_priv)
                        with torch.no_grad():
                            if use_cuda:
                                _, _, h_out = model.forward_trunk_packed_bf16(obs_p_act, bs_cpu, h_in)
                            else:
                                _, _, h_out = model.forward_trunk_packed(obs_p_act, bs_cpu, h_in.float())
                        assert model.critic is not None
                        raw_val = model.critic(h_out.detach().float()).squeeze(-1)

                    vf_loss = _compute_vf_loss(raw_val, ret_p, vg_p)
                    (args.vf_coef * vf_loss).backward()
                    torch.nn.utils.clip_grad_norm_(critic_params, args.max_grad_norm)
                    opt_critic.step()

                    with torch.no_grad():
                        d_metrics[1].add_(vf_loss)
                        d_metrics[6].add_(1.0)
                    n_mb_ran += 1
                    continue

                h_in = torch.zeros((1, n_seg, model.gru_dim), dtype=amp_dtype, device=device)
                if n_init > 0:
                    h_in[0].index_copy_(0, idst_t, ppo_h0_2d[0].index_select(0, isrc_t))
                obs_p_act = _mask_obs_for_actor(obs_p_priv)
                tm_p = ppo_tm_flat.index_select(0, f_idx)
                at_p = ppo_at_flat.index_select(0, f_idx)
                old_lp_p = ppo_lp_flat.index_select(0, f_idx)
                adv_p = adv_flat.index_select(0, f_idx)

                opt_actor.zero_grad(set_to_none=True)
                opt_critic.zero_grad(set_to_none=True)
                if use_cuda:
                    t_logits, _, h_out = model.forward_trunk_packed_bf16(obs_p_act, bs_cpu, h_in)
                else:
                    t_logits, _, h_out = model.forward_trunk_packed(obs_p_act, bs_cpu, h_in.float())

                # Decoupled Factored PPO Head 1: Action Type (clean, uncorrupted by 1,200-way spatial variance!)
                new_lp_t, ent_t = _masked_logp_and_ent(t_logits, tm_p, at_p)
                log_ratio_t = (new_lp_t - old_lp_p).clamp(-20.0, 20.0)
                ratio_t = log_ratio_t.exp()
                pg1_t = -adv_p * ratio_t
                pg2_t = -adv_p * ratio_t.clamp(1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_raw_t = torch.maximum(pg1_t, pg2_t)
                if dual_clip_coef > 1.0:
                    pg_raw_t = torch.where(adv_p < 0.0, torch.minimum(pg_raw_t, -adv_p * dual_clip_coef), pg_raw_t)
                if vg_p is not None:
                    vg_denom = vg_p.sum().clamp_min(1.0)
                    approx_kl = (((ratio_t - 1.0) - log_ratio_t) * vg_p).sum() / vg_denom
                    pg_type = (pg_raw_t * vg_p).sum() / vg_denom
                else:
                    approx_kl = ((ratio_t - 1.0) - log_ratio_t).mean()
                    pg_type = pg_raw_t.mean()

                # Decoupled Factored PPO Heads 2 & 3: Coarse 30x40 + Fine 8x8 ONLY on placement tokens!
                if n_place > 0:
                    f_place = f_idx.index_select(0, p_idx)
                    ac_s = ppo_ac_flat.index_select(0, f_place)
                    af_s = ppo_af_flat.index_select(0, f_place)
                    cb_s = ppo_cb_flat.index_select(0, f_place)
                    fb_s = ppo_fb_flat.index_select(0, f_place)
                    mids_s = ppo_mi_flat.index_select(0, f_place)
                    old_lpc_s = ppo_lpc_flat.index_select(0, f_place)
                    old_lpf_s = ppo_lpf_flat.index_select(0, f_place)
                    adv_sp = adv_p.index_select(0, p_idx)
                    slots = at_p.index_select(0, p_idx) - 1
                    # Per-tower conditional baseline for Heads 2 & 3 (pi(c,f | s, type)):
                    # removes global action-type bias (e.g. R1 step-0 TD jump) so spatial heads
                    # strictly compare spots against other spots instead of pushing all spots down!
                    one_hot_s = F.one_hot(slots.clamp(0, 2), num_classes=3).float()
                    cnt_s = one_hot_s.sum(dim=0)
                    adv_sum_s = (adv_sp.unsqueeze(1) * one_hot_s).sum(dim=0)
                    adv_mean_s = adv_sum_s / cnt_s.clamp_min(1.0)
                    has_multi_s = (cnt_s >= 2.0).float()
                    adv_sp_c = adv_sp - (adv_mean_s * has_multi_s)[slots.clamp(0, 2)]
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                        k_tab = model.encode_coarse_table(sp_table)
                        h_p = h_out.index_select(0, p_idx)
                        c_logits = model.coarse_logits_for_placements(h_p, slots, mids_s, k_tab)
                        f_logits = model.fine_logits_for_placements(h_p, slots, mids_s, ac_s, k_tab)
                    lp_c, ent_c = _masked_logp_and_ent(c_logits, unpack_u64_bits_1200(cb_s, bit_masks_64), ac_s)
                    lp_f, ent_f = _masked_logp_and_ent(f_logits, unpack_u64_bits_64(fb_s, bit_masks_64), af_s)
                    ratio_c = (lp_c - old_lpc_s).clamp(-20.0, 20.0).exp()
                    pg_raw_c = torch.maximum(-adv_sp_c * ratio_c, -adv_sp_c * ratio_c.clamp(1.0 - args.clip_coef, 1.0 + args.clip_coef))
                    if dual_clip_coef > 1.0:
                        pg_raw_c = torch.where(adv_sp_c < 0.0, torch.minimum(pg_raw_c, -adv_sp_c * dual_clip_coef), pg_raw_c)
                    ratio_f = (lp_f - old_lpf_s).clamp(-20.0, 20.0).exp()
                    pg_raw_f = torch.maximum(-adv_sp_c * ratio_f, -adv_sp_c * ratio_f.clamp(1.0 - args.clip_coef, 1.0 + args.clip_coef))
                    if dual_clip_coef > 1.0:
                        pg_raw_f = torch.where(adv_sp_c < 0.0, torch.minimum(pg_raw_f, -adv_sp_c * dual_clip_coef), pg_raw_f)
                    pg_loss = pg_type + 0.06 * pg_raw_c.mean() + 0.04 * pg_raw_f.mean()
                    ent_c_mean = ent_c.mean()
                    # Token-weighted coarse entropy (replaces equal-tower 1/3 averaging)
                    ent_c_opt = ent_c_mean
                    ent_f_mean = ent_f.mean()
                else:
                    pg_loss = pg_type
                    ent_c_mean = torch.zeros((), device=device)
                    ent_c_opt = torch.zeros((), device=device)
                    ent_f_mean = torch.zeros((), device=device)

                # Critic forward: completely disjoint for separate_gru (with unmasked obs_priv), detached for detached_linear!
                if model.has_separate_critic and ppo_hc0_2d is not None:
                    hc_in = torch.zeros((1, n_seg, model.gru_dim), dtype=amp_dtype, device=device)
                    if n_init > 0:
                        hc_in[0].index_copy_(0, idst_t, ppo_hc0_2d[0].index_select(0, isrc_t))
                    if use_cuda:
                        raw_val = model.forward_critic_packed_bf16(obs_p_priv, bs_cpu, hc_in)
                    else:
                        raw_val = model.forward_critic_packed(obs_p_priv.float(), bs_cpu, hc_in.float())
                else:
                    assert model.critic is not None
                    raw_val = model.critic(h_out.detach().float()).squeeze(-1)

                vf_loss = _compute_vf_loss(raw_val, ret_p, vg_p)
                if vg_p is not None:
                    ent_t_mean = (ent_t * vg_p).sum() / vg_p.sum().clamp_min(1.0)
                else:
                    ent_t_mean = ent_t.mean()
                actor_loss = pg_loss - cur_ent * ent_t_mean - cur_sp_ent * (ent_c_opt + 0.5 * ent_f_mean)

                if bc_ref_model is not None and cur_bc_kl > 0.0 and ppo_h_bc0_2d is not None:
                    h_bc_in = torch.zeros((1, n_seg, bc_ref_model.gru_dim), dtype=amp_dtype, device=device)
                    if n_init > 0:
                        h_bc_in[0].index_copy_(0, idst_t, ppo_h_bc0_2d[0].index_select(0, isrc_t))
                    with torch.no_grad():
                        if use_cuda:
                            bc_tl = bc_ref_model.forward_trunk_packed_bf16(obs_p_act, bs_cpu, h_bc_in)[0].float()
                        else:
                            bc_tl = bc_ref_model.forward_trunk_packed(obs_p_act, bs_cpu, h_bc_in.float())[0].float()
                        bc_tl = bc_tl.masked_fill(~tm_p, -1e9)
                        bc_logp = F.log_softmax(bc_tl, dim=-1)
                    cur_tl = t_logits.float().masked_fill(~tm_p, -1e9)
                    cur_logp = F.log_softmax(cur_tl, dim=-1)
                    tm_f = tm_p.float()
                    if bc_kl_reverse:
                        cur_p = cur_logp.exp() * tm_f
                        bc_kl_per = (cur_p * (cur_logp - bc_logp)).sum(dim=-1)
                    else:
                        bc_p = bc_logp.exp() * tm_f
                        bc_kl_per = (bc_p * (bc_logp - cur_logp)).sum(dim=-1)
                    if vg_p is not None:
                        bc_kl = (bc_kl_per * vg_p).sum() / vg_p.sum().clamp_min(1.0)
                    else:
                        bc_kl = bc_kl_per.mean()
                    actor_loss = actor_loss + cur_bc_kl * bc_kl

                (actor_loss + args.vf_coef * vf_loss).backward()
                torch.nn.utils.clip_grad_norm_(actor_params, args.max_grad_norm)
                torch.nn.utils.clip_grad_norm_(critic_params, args.max_grad_norm)
                opt_actor.step()
                opt_critic.step()

                with torch.no_grad():
                    d_metrics[0].add_(pg_loss)
                    d_metrics[1].add_(vf_loss)
                    d_metrics[2].add_(ent_t_mean)
                    d_metrics[3].add_(ent_c_mean)
                    d_metrics[4].add_(ent_f_mean)
                    d_metrics[5].add_(approx_kl)
                    d_metrics[6].add_(1.0)
                    ep_kl_acc.add_(approx_kl)
                n_mb_ran += 1

                # Per-minibatch KL early stop in sync mode when --ppo-epochs >= 2
                if (not use_async_ppo) and args.target_kl > 0.0 and args.ppo_epochs >= 2:
                    if float(approx_kl.item()) > 1.5 * args.target_kl:
                        stop_kl = True
                        break

            if args.target_kl > 0.0 and (ep + 1) < args.ppo_epochs and (not critic_only):
                if float((ep_kl_acc / max(n_mbs, 1)).item()) > args.target_kl:
                    stop_kl = True
                    break

        h_metrics.copy_(d_metrics, non_blocking=use_cuda)
        return n_mb_ran, d_metrics

    step_worker = _FastStepWorker(_step_env_half) if H_halves == 2 else None
    ppo_pending = False
    pending_upd = 0
    pending_wr = 0.0
    pending_avgr = 0.0
    pending_ep_tot = 0
    pending_steps = 0

    def _collect_pending_metrics_and_log(force_log: bool = False, done_flag: bool = False) -> None:
        nonlocal ppo_pending, last_status_t
        if not ppo_pending:
            return
        if use_async_ppo and ppo_done_event is not None:
            ppo_done_event.synchronize()
        elif use_cuda:
            torch.cuda.synchronize()
        ppo_pending = False

        vals = h_metrics.tolist()
        d = max(vals[6], 1.0)
        pg_m, vf_m, ent_t_m, ent_c_m, ent_f_m, kl_m = (
            vals[0] / d, vals[1] / d, vals[2] / d, vals[3] / d, vals[4] / d, vals[5] / d
        )
        now_perf = time.perf_counter()
        upd_i = pending_upd
        should_log = force_log or (upd_i % args.log_every == 0) or (upd_i == first_upd) or (upd_i == end_upd)
        should_status = should_log or ((now_perf - last_status_t) >= 0.5)
        if should_status:
            el = now_perf - t_start
            sps = pending_steps / max(el, 1e-6)
            roll_wr = 100.0 * (sum(dash_wins) / len(dash_wins)) if dash_wins else 0.0
            roll_r = (sum(dash_rnds) / len(dash_rnds)) if dash_rnds else 0.0
            if should_log:
                print(
                    f"upd={upd_i:5d} | sps={sps/1e3:6.1f}k | ep={pending_ep_tot:4d} WR={pending_wr:5.1f}% avgR={pending_avgr:4.1f} | "
                    f"pg={pg_m:+.4f} vf={vf_m:.3f} kl={kl_m:.4f} | "
                    f"entT={ent_t_m:.3f} entC={ent_c_m:.2f} entF={ent_f_m:.2f}",
                    flush=True,
                )
            _write_live_status(
                upd_i, sps, roll_wr, roll_r,
                pg_m, vf_m, kl_m, ent_t_m, ent_c_m, ent_f_m,
                len(dash_wins), done_flag=done_flag,
            )
            last_status_t = now_perf

    warmup_updates = max(0, int(getattr(args, "critic_warmup_updates", 0)))
    lr_schedule = str(getattr(args, "lr_schedule", "cosine"))
    eval_every = int(getattr(args, "eval_every", 0))
    eval_every_games = int(getattr(args, "eval_every_games", 64))

    def _sched_factor(prog: float) -> float:
        p_c = max(0.0, min(1.0, prog))
        if lr_schedule == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * p_c))
        return 1.0 - p_c

    def _enqueue_async_save(ckpt_path_str: str, upd_i: int, extra_meta: Optional[dict] = None) -> None:
        sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        opt_a_cpu = _clone_opt_state_to_cpu(opt_actor)
        opt_c_cpu = _clone_opt_state_to_cpu(opt_critic)
        payload = {
            "arch": "v4_spatial",
            "obs_dim": model.obs_dim,
            "spatial_feat_dim": model.spatial_feat_dim,
            "num_types": model.num_types,
            "hidden": model.hidden,
            "gru_dim": model.gru_dim,
            "ptr_dim": model.ptr_dim,
            "critic_arch": model.critic_arch,
            "vf_loss": model.vf_loss,
            "v4_mask_version": V4_MASK_VERSION,
            "sim2real": use_sim2real,
            "seed": run_seed,
            "sim_hash": sim_hash_val,
            "update": upd_i,
            "model": sd_cpu,
            "optimizer": opt_a_cpu,
            "optimizer_critic": opt_c_cpu,
        }
        if extra_meta:
            payload.update(extra_meta)

        def _save_job(p=ckpt_path_str, pl=payload):
            Path(p).parent.mkdir(parents=True, exist_ok=True)
            tmp = p + ".tmp"
            torch.save(pl, tmp)
            os.replace(tmp, p)

        pending_saves.append(save_executor.submit(_save_job))

    def _format_pfsp_stats() -> str:
        parts = []
        for nm, s2r, w, g, ema, stp, sw in zip(
            league_names, league_sim2real, league_wins, league_games, league_wr_ema, league_steps, league_switches
        ):
            cum_pct = 100.0 * w / max(g, 1.0)
            if pfsp_ema_alpha > 0.0:
                parts.append(
                    f"{nm}(s2r={int(s2r)}):ema={100.0*ema:.1f}%/cum={cum_pct:.1f}%(g={int(g)},st={int(stp)},sw={int(sw)})"
                )
            else:
                parts.append(
                    f"{nm}(s2r={int(s2r)}):cum={cum_pct:.1f}%(g={int(g)},st={int(stp)},sw={int(sw)})"
                )
        return " | ".join(parts)

    pfsp_stats_every = (
        max(1, min(cycle_updates, max(50, int(args.log_every) * 5)))
        if cycle_updates > 0
        else max(50, int(args.log_every) * 5)
    )

    try:
        for upd in range(first_upd, end_upd + 1):
            upd_rel = upd - first_upd
            if rush_lock_enabled:
                cur_rush_lock_prob = compute_rush_lock_prob(
                    upd_rel, args.updates, rush_lock_prob_start, rush_lock_prob_end, rush_lock_anneal_updates
                )
            critic_only_now = upd_rel < warmup_updates
            actor_total = max(1, args.updates - warmup_updates)
            actor_prog = 0.0 if critic_only_now else min(1.0, (upd_rel - warmup_updates) / max(actor_total - 1, 1))
            lr_mult = _sched_factor(actor_prog)
            cur_lr = args.lr_end + (args.lr - args.lr_end) * lr_mult
            cur_critic_lr = critic_lr_start if critic_only_now else (critic_lr_end + (critic_lr_start - critic_lr_end) * lr_mult)
            cur_ent = args.ent_coef + (args.ent_coef_end - args.ent_coef) * actor_prog
            if spatial_ent_coef >= 0.0:
                sp_end = spatial_ent_coef_end if spatial_ent_coef_end >= 0.0 else spatial_ent_coef
                cur_sp_ent = spatial_ent_coef + (sp_end - spatial_ent_coef) * actor_prog
            else:
                cur_sp_ent = cur_ent * args.spatial_ent_mult
            cur_bc_kl = bc_kl_coef + (bc_kl_coef_end - bc_kl_coef) * actor_prog

            # Rotate PFSP opponent on schedule (2-slot drain: only loads inactive slot when 100% drained!)
            if has_league and args.pfsp_switch_every > 0 and (upd_rel % args.pfsp_switch_every == 0) and upd > first_upd:
                if use_async_ppo and rollout_stream is not None:
                    with torch.cuda.stream(rollout_stream):
                        _select_next_pfsp_opp()
                else:
                    _select_next_pfsp_opp()

            # Snapshot initial learner hidden states for PackedSequence GRU before rollout starts
            def _run_rollout_body() -> None:
                for h_i in range(H_halves):
                    buf_h0_init[:, h_i, :, :].copy_(h_live_list[h_i][:, :L_h, :])
                    if buf_hc0_init is not None and hc_live_list[h_i] is not None:
                        buf_hc0_init[:, h_i, :, :].copy_(hc_live_list[h_i])
                    if buf_h_bc0_init is not None and h_bc_list[h_i] is not None:
                        buf_h_bc0_init[:, h_i, :, :].copy_(h_bc_list[h_i])
                    trunk_runners[h_i].reset_store_step()

                if H_halves == 2 and step_worker is not None:
                    # 2-Half Double-Buffered Pipelined Rollout: GPU Half h overlaps CPU Rust Half (1 - h)!
                    _act_half_step(0, 0)
                    step_worker.submit(0)
                    _act_half_step(1, 0)

                    for t in range(1, T):
                        d0 = step_worker.wait()
                        _finish_half_step(0, t - 1, d0)
                        step_worker.submit(1)
                        _act_half_step(0, t)

                        d1 = step_worker.wait()
                        _finish_half_step(1, t - 1, d1)
                        step_worker.submit(0)
                        _act_half_step(1, t)

                    d0 = step_worker.wait()
                    _finish_half_step(0, T - 1, d0)
                    step_worker.submit(1)
                    d1 = step_worker.wait()
                    _finish_half_step(1, T - 1, d1)
                else:
                    for t in range(T):
                        _act_half_step(0, t)
                        d0 = _step_env_half(0)
                        _finish_half_step(0, t, d0)

                # Copy rew/done to GPU once per rollout (2 MB async memcpy) + compute bootstrap next_val
                buf_rew.copy_(buf_rew_cpu, non_blocking=use_cuda)
                buf_done_t.copy_(buf_done_t_cpu, non_blocking=use_cuda)
                if fork_burnin > 0 and buf_vg is not None and buf_vg_pin is not None:
                    buf_vg.copy_(buf_vg_pin, non_blocking=use_cuda)

            def _compute_bootstrap_next_val(non_blocking: bool) -> None:
                with torch.no_grad():
                    nv_parts = []
                    for h_i in range(H_halves):
                        pk = packs[h_i]
                        tr = trunk_runners[h_i]
                        pk.copy_h2d(non_blocking=non_blocking)
                        o0 = pk.d_o0 if pk.d_o0.dtype == amp_dtype else pk.d_o0.to(amp_dtype)
                        keep0 = (1.0 - pk.d_done).to(amp_dtype).view(1, N_h, 1)
                        if dual_sp and tr.n_sp > 0 and tr.sp_env_idx_gpu is not None:
                            o1_c = pk.d_o1[:tr.n_sp] if pk.d_o1.dtype == amp_dtype else pk.d_o1[:tr.n_sp].to(amp_dtype)
                            o1_sp = reconstruct_v4_p1_from_compact(
                                o0.index_select(0, tr.sp_env_idx_gpu), o1_c, swap_cols_v4
                            )
                            obs_boot = torch.cat((o0, o1_sp), dim=0)
                            keep_boot = torch.cat((keep0, keep0.index_select(1, tr.sp_env_idx_gpu)), dim=1)
                            h_boot = h_live_list[h_i] * keep_boot
                        else:
                            obs_boot = o0
                            keep_boot = keep0
                            h_boot = h_live_list[h_i][:, :N_h, :] * keep_boot
                        if pol_inf.has_separate_critic and hc_live_list[h_i] is not None:
                            hc_boot = hc_live_list[h_i] * keep_boot
                            nv_raw, _ = pol_inf.forward_critic_step(obs_boot, hc_boot)
                        else:
                            obs_boot_a = apply_sim2real_obs_mask(obs_boot, sim2real_mask_inf)
                            _, nv_raw, _, _ = pol_inf.forward_trunk_step(obs_boot_a, h_boot)
                        nv_parts.append(pol_inf.value_from_raw(nv_raw).float())
                    ppo_next_val.copy_(torch.cat(nv_parts, dim=0))

            if use_async_ppo and rollout_stream is not None:
                with torch.cuda.stream(rollout_stream):
                    _run_rollout_body()
            else:
                _run_rollout_body()
                _compute_bootstrap_next_val(non_blocking=use_cuda)

            total_steps += steps_per_update
            ep_tot_now = ep_wins + ep_losses + ep_draws
            wr_now = 100.0 * (ep_wins + 0.5 * ep_draws) / max(ep_tot_now, 1)
            avgr_now = ep_rnd_sum / max(ep_tot_now, 1)
            if (upd % args.log_every == 0) or (upd == first_upd) or (upd == end_upd):
                ep_wins = ep_losses = ep_draws = 0
                ep_rnd_sum = 0.0

            if use_async_ppo and rollout_stream is not None and ppo_stream is not None:
                # 1. Wait for previous update's async PPO to finish BEFORE touching model/ppo_* buffers!
                if ppo_pending:
                    _collect_pending_metrics_and_log(done_flag=False)
                with torch.cuda.stream(rollout_stream):
                    # Sync fresh trained weights (theta_{u-1}) into pol_inf BEFORE computing bootstrap V(s_T)
                    # so V(s_T) matches the exact theta_{u-1} value head used by do_vtrace_ref!
                    if upd > first_upd:
                        _sync_bf16_copy(model, pol_inf, flatten=False)
                        with torch.no_grad():
                            d_k_tab_live.copy_(pol_inf.encode_coarse_table(sp_table_inf))
                    _compute_bootstrap_next_val(non_blocking=True)
                    # Copy rollout -> ppo double buffers
                    ppo_obs.copy_(buf_obs)
                    ppo_tmask.copy_(buf_tmask)
                    ppo_cbits.copy_(buf_cbits)
                    ppo_fbits.copy_(buf_fbits)
                    ppo_mids.copy_(buf_mids)
                    ppo_at.copy_(buf_at)
                    ppo_ac.copy_(buf_ac)
                    ppo_af.copy_(buf_af)
                    ppo_logp.copy_(buf_logp)
                    ppo_logp_c.copy_(buf_logp_c)
                    ppo_logp_f.copy_(buf_logp_f)
                    ppo_val.copy_(buf_val)
                    ppo_rew.copy_(buf_rew)
                    ppo_done_t.copy_(buf_done_t)
                    if ppo_vg is not None and buf_vg is not None:
                        ppo_vg.copy_(buf_vg)
                    ppo_h0_init.copy_(buf_h0_init)
                    if ppo_hc0_init is not None and buf_hc0_init is not None:
                        ppo_hc0_init.copy_(buf_hc0_init)
                    if ppo_h_bc0_init is not None and buf_h_bc0_init is not None:
                        ppo_h_bc0_init.copy_(buf_h_bc0_init)
                    rollout_ready_event.record(rollout_stream)

                np.copyto(ppo_done_cpu, buf_done_cpu.reshape(T, L))
                np.copyto(ppo_is_place_cpu, buf_is_place_cpu.reshape(T, L))
                if fork_burnin > 0:
                    np.copyto(ppo_vg_cpu, buf_vg_cpu.reshape(T, L))

                # 2. Launch PPO asynchronously on ppo_stream (overlaps with upd+1 rollout!)
                with torch.cuda.stream(ppo_stream):
                    ppo_stream.wait_event(rollout_ready_event)
                    _run_ppo_update_on_current_stream(
                        cur_lr,
                        cur_critic_lr,
                        cur_ent,
                        cur_sp_ent,
                        cur_bc_kl,
                        do_vtrace_ref=(upd > first_upd) or has_explore_eps,
                        critic_only=critic_only_now,
                    )
                    ppo_done_event.record(ppo_stream)

                ppo_pending = True
                pending_upd = upd
                pending_wr = wr_now
                pending_avgr = avgr_now
                pending_ep_tot = ep_tot_now
                pending_steps = total_steps

                if args.save_every > 0 and (upd % args.save_every == 0 or upd == end_upd):
                    _collect_pending_metrics_and_log(done_flag=(upd == end_upd))
                    with torch.cuda.stream(rollout_stream):
                        _sync_bf16_copy(model, pol_inf, flatten=False)
                        with torch.no_grad():
                            d_k_tab_live.copy_(pol_inf.encode_coarse_table(sp_table_inf))
                    ckpt_path = str(Path(args.save_dir) / "spatial_latest.pt")
                    _enqueue_async_save(ckpt_path, upd)
            else:
                # Sync PPO path (zero double-buffer overhead, 100% on-policy!)
                _run_ppo_update_on_current_stream(
                    cur_lr,
                    cur_critic_lr,
                    cur_ent,
                    cur_sp_ent,
                    cur_bc_kl,
                    do_vtrace_ref=False,
                    critic_only=critic_only_now,
                )
                _sync_bf16_copy(model, pol_inf, flatten=False)
                with torch.no_grad():
                    d_k_tab_live.copy_(pol_inf.encode_coarse_table(sp_table_inf))

                ppo_pending = True
                pending_upd = upd
                pending_wr = wr_now
                pending_avgr = avgr_now
                pending_ep_tot = ep_tot_now
                pending_steps = total_steps
                _collect_pending_metrics_and_log(done_flag=(upd == end_upd))

                if args.save_every > 0 and (upd % args.save_every == 0 or upd == end_upd):
                    ckpt_path = str(Path(args.save_dir) / "spatial_latest.pt")
                    save_spatial_checkpoint(
                        ckpt_path, model, opt_actor, upd,
                        extra={"sim2real": use_sim2real, "seed": run_seed},
                        optimizer_critic=opt_critic, sim_hash=sim_hash_val,
                    )

            # Persistent multi-cycle checkpointing into --league-dir without subprocess restart!
            printed_pfsp_this_upd = False
            if cycle_updates > 0 and ((upd_rel + 1) % cycle_updates == 0):
                if ppo_pending:
                    _collect_pending_metrics_and_log(done_flag=False)
                lg_dir = Path(args.league_dir) if args.league_dir else (Path(args.save_dir) / "league")
                lg_dir.mkdir(parents=True, exist_ok=True)
                cyc_path = str(lg_dir / f"spatial_c{cycle_num}.pt")
                save_spatial_checkpoint(
                    cyc_path, model, opt_actor, upd,
                    extra={"tag": f"cycle_{cycle_num}", "cycle": cycle_num, "sim2real": use_sim2real, "seed": run_seed},
                    optimizer_critic=opt_critic, sim_hash=sim_hash_val,
                )
                print(f"[CYCLE] Saved persistent cycle snapshot -> {cyc_path}", flush=True)
                if has_league:
                    sd_new = {
                        k: v.detach().cpu().to(dtype=amp_dtype).contiguous()
                        for k, v in model.state_dict().items()
                        if not _is_critic_param(k)
                    }
                    league_sds.append(sd_new)
                    league_names.append(f"spatial_c{cycle_num}")
                    league_sim2real.append(bool(use_sim2real))
                    league_wins = np.append(league_wins, 0.0)
                    league_games = np.append(league_games, 0.0)
                    league_wr_ema = np.append(league_wr_ema, 0.5)
                    league_steps = np.append(league_steps, 0)
                    league_switches = np.append(league_switches, 0)
                    if len(league_sds) == 1 and opp_inf is not None:
                        _load_state_dict_inplace(opp_inf, sd_new)
                        if opp_inf_alt is not None:
                            _load_state_dict_inplace(opp_inf_alt, sd_new)
                        with torch.no_grad():
                            for k_opp in d_k_tab_opp_slots:
                                if k_opp is not None:
                                    k_opp.copy_(opp_inf.encode_coarse_table(sp_table_inf))
                        for d_flag in d_opp_use_s2r_slots:
                            if d_flag is not None:
                                d_flag.fill_(bool(use_sim2real))
                        slot_opp_idx[0] = 0
                        slot_opp_idx[1] = 0
                        active_opp_idx = 0
                        league_switches[0] = 1
                    print(f"[PFSP-STATS@upd={upd}] {_format_pfsp_stats()}", flush=True)
                    printed_pfsp_this_upd = True
                cycle_num += 1

            # Unconditional periodic [PFSP-STATS] logging (not gated on cycle_updates > 0!)
            if (
                has_league
                and len(league_names) > 0
                and (not printed_pfsp_this_upd)
                and (((upd_rel + 1) % pfsp_stats_every == 0) or (upd == end_upd))
            ):
                print(f"[PFSP-STATS@upd={upd}] {_format_pfsp_stats()}", flush=True)

            # Optional periodic quick evaluation
            if eval_every > 0 and ((upd_rel + 1) % eval_every == 0) and upd < end_upd:
                if ppo_pending:
                    _collect_pending_metrics_and_log(done_flag=False)
                if args.mode == 5:
                    quick_modes = [("ProFarm", 5, 1)]
                else:
                    quick_modes = [("ProFarm", 5, 1), ("Grandmaster", 21, 1), ("GreedyBot", 19, 1)]
                q_res = evaluate_spatial(
                    model, args.data_dir, args.map_paths, device, quick_modes,
                    n_games=eval_every_games, frame_skip=args.frame_skip, max_ticks=args.max_ticks,
                    sim2real=use_sim2real,
                )
                print(
                    f"[EVAL@upd={upd}] " + " | ".join(f"{k}={v[0]:.1f}% (R{v[1]:.1f})" for k, v in q_res.items()),
                    flush=True,
                )

        # Drain final async PPO update & pending checkpoint saves
        if ppo_pending:
            _collect_pending_metrics_and_log(force_log=True, done_flag=True)
        for fut in pending_saves:
            fut.result()
    finally:
        if step_worker is not None:
            step_worker.close()
        save_executor.shutdown(wait=True)

    # End-of-cycle evaluation suite
    if args.eval_games > 0:
        eval_modes = [
            ("Grandmaster", 21, 1),
            ("GreedyBot", 19, 1),
            ("ProFarm", 5, 1),
            ("FarmAllOut", 17, 1),
            ("NFM", 9, 1),
            ("HFI", 12, 1),
            ("NFI", 6, 1),
            ("TFW", 7, 1),
            ("CBM", 11, 1),
            ("NIV", 14, 1),
        ]
        res = evaluate_spatial(
            model, args.data_dir, args.map_paths, device, eval_modes,
            n_games=args.eval_games, frame_skip=args.frame_skip, max_ticks=args.max_ticks,
            sim2real=use_sim2real,
        )
        print("[EVAL]", " | ".join(f"{k}={v[0]:.1f}% (R{v[1]:.1f})" for k, v in res.items()), flush=True)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v4 Unrestricted Coarse-to-Fine Spatial DFA Trainer")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-paths", nargs="+", default=["data/maps/offside.toml"])
    p.add_argument("--save-dir", default="checkpoints_spatial_offside")
    p.add_argument("--run-name", default="", help="Optional label for the live dashboard")
    p.add_argument("--cycle", type=int, default=0, help="Optional cycle number label for dashboard")
    p.add_argument("--cycle-updates", type=int, default=0, help="Save persistent cycle snapshot to --league-dir every N updates (0=disabled)")
    p.add_argument("--init-ckpt", default="")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--league-dir", default="")
    p.add_argument("--league-frac", type=float, default=0.5, help="Fraction of external P1 slots assigned to frozen league snapshots (0.5=50/50 SP+PFSP, 1.0=100%% frozen league exploiter)")
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--gru-dim", type=int, default=384)
    p.add_argument("--ptr-dim", type=int, default=64)
    p.add_argument("--critic-arch", choices=("detached_linear", "separate_gru"), default="detached_linear", help="Critic architecture (detached_linear for back-compat, separate_gru for privileged asymmetric critic)")
    p.add_argument("--vf-loss", choices=("mse", "bce"), default="mse", help="Value function loss (mse or probability-space bce)")
    p.add_argument("--sim2real", action="store_true", help="Apply partial-observability mask to actor/bc_ref inputs while keeping unmasked obs_priv for separate_gru critic")
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--mode", type=int, default=20)
    p.add_argument("--drill-mix", action="store_true")
    p.add_argument("--shaping", type=float, default=0.0)
    p.add_argument("--updates", type=int, default=200)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--minibatches", type=int, default=8)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--lr-end", type=float, default=1.5e-4)
    p.add_argument("--critic-lr", type=float, default=-1.0, help="Separate critic AdamW LR (<=0 defaults to max(lr, 5e-4))")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW decoupled weight decay (2D+ weights only)")
    p.add_argument("--lr-schedule", choices=("cosine", "linear"), default="cosine", help="Actor/critic LR schedule after critic warmup")
    p.add_argument("--gamma", type=float, default=0.9997)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.15)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.012)
    p.add_argument("--ent-coef-end", type=float, default=0.006)
    p.add_argument("--spatial-ent-mult", type=float, default=0.15)
    p.add_argument("--spatial-ent-coef", type=float, default=-1.0, help="Decoupled absolute spatial entropy coef (>=0 overrides ent_coef*spatial_ent_mult)")
    p.add_argument("--spatial-ent-coef-end", type=float, default=-1.0, help="Final spatial entropy coef when --spatial-ent-coef >= 0 (<0 keeps constant)")
    p.add_argument("--coarse-explore-eps", type=float, default=0.0, help="Off-policy uniform legal-cell coarse exploration mix (exact V-trace mu_logp)")
    p.add_argument("--type-explore-eps", type=float, default=0.0, help="Off-policy uniform legal action-type exploration mix (exact V-trace mu_logp)")
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.025)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--eval-games", type=int, default=24)
    p.add_argument("--eval-every", type=int, default=0, help="Optional periodic quick evaluation every N updates (0=disabled)")
    p.add_argument("--eval-every-games", type=int, default=64, help="Games per bot for periodic --eval-every")
    # High-throughput pipelining & PFSP flags
    p.add_argument("--async-ppo", action="store_true", default=True, help="Enable Async Pipelined V-trace PPO (default on)")
    p.add_argument("--no-async-ppo", action="store_true", help="Disable Async PPO (run strict on-policy sync PPO)")
    p.add_argument("--dual-selfplay", action="store_true", default=True, help="Train on zero-sum P1 self-play mirrors (+25% free learner SPS, default on)")
    p.add_argument("--no-dual-selfplay", action="store_true", help="Disable dual-learner self-play (train on P0 only)")
    p.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph for trunk rollout")
    p.add_argument("--pfsp-switch-every", type=int, default=1, help="Rotate active PFSP opponent snapshot every N updates")
    p.add_argument("--pfsp-ema-alpha", type=float, default=0.0, help="Per-opponent PFSP win-rate EMA alpha (0.0=legacy cumulative mean; >0 e.g. 0.02 tracks wr_ema initialized at 0.5)")
    p.add_argument("--pfsp-newest-frac", type=float, default=0.0, help="Probability mass reserved for newest exploiter snapshots matching --pfsp-newest-prefix (0.0=legacy full-pool PFSP)")
    p.add_argument("--pfsp-newest-prefix", type=str, default="newest_", help="Comma-separated filename-stem prefixes for --pfsp-newest-frac (e.g. 'newest_,exp_')")
    p.add_argument("--pfsp-uniform", action="store_true", help="Sample league opponents uniformly (1/K) on every switch/drain instead of PFSP (1-wr)^2 weighting")
    p.add_argument("--vtrace-rho-bar", type=float, default=1.0)
    p.add_argument("--vtrace-c-bar", type=float, default=1.0)
    p.add_argument("--dual-clip", type=float, default=-1.0)
    # DAgger-KL warmup flags
    p.add_argument("--bc-updates", type=int, default=0)
    p.add_argument("--bc-envs", type=int, default=512)
    p.add_argument("--bc-env-mode", type=int, default=19)
    p.add_argument("--bc-lr", type=float, default=6e-4)
    p.add_argument("--bc-teacher", choices=("legacy", "grandmaster", "mix"), default="legacy")
    p.add_argument("--bc-save-path", default="")
    p.add_argument("--critic-warmup-updates", type=int, default=0, help="Freeze actor/trunk for first N updates to calibrate critic from BC")
    p.add_argument("--vf-detach-trunk", action="store_true", default=False, help="Detach GRU trunk from vf_loss (always detached in detached_linear)")
    p.add_argument("--bc-kl-ckpt", default="", help="Frozen BC anchor checkpoint path for AlphaStar KL regularization")
    p.add_argument("--bc-kl-coef", type=float, default=0.0, help="BC KL anchor coefficient (0=disabled)")
    p.add_argument("--bc-kl-coef-end", type=float, default=0.0, help="Final annealed BC KL anchor coefficient (default 0.0)")
    p.add_argument("--bc-kl-reverse", action="store_true", default=True, help="Use reverse KL(pi || pi_BC) (default on when --bc-kl-coef > 0)")
    p.add_argument("--no-bc-kl-reverse", action="store_true", help="Use forward KL(pi_BC || pi) instead of reverse KL")
    p.add_argument("--allow-hash-mismatch", action="store_true", help="Warn instead of erroring when checkpoint sim_hash differs from current simulator")
    p.add_argument("--league-allow-hash-mismatch", action="store_true", help="Allow sim_hash mismatch ONLY for historical --league-dir snapshots while still strictly enforcing sim_hash on --init-ckpt")
    p.add_argument("--seed", type=int, default=0, help="Random seed for Python/NumPy/PyTorch/VecOffsideEnv (0=default)")
    p.add_argument("--fork-archive", default="", help="Optional .btdbarch replay-fork state archive path")
    p.add_argument("--fork-prob", type=float, default=0.0, help="Probability of restoring from --fork-archive on episode reset")
    p.add_argument("--fork-burnin", type=int, default=12, help="GRU burn-in steps after fork restore with zero loss/grad/adv")
    p.add_argument("--rush-lock-until-round", type=int, default=0, help="Mask lethal mid-game rush sends before this round (0=disabled, e.g. 18)")
    p.add_argument("--rush-lock-prob", type=float, default=1.0, help="Initial per-episode probability of applying --rush-lock-until-round (default 1.0 when active)")
    p.add_argument("--rush-lock-prob-end", type=float, default=1.0, help="Final annealed per-episode probability of applying --rush-lock-until-round (default 1.0)")
    p.add_argument("--rush-lock-anneal-updates", type=int, default=0, help="Anneal --rush-lock-prob to --rush-lock-prob-end over first N updates (0=all updates)")
    p.add_argument("--log-file", default="", help="Optional path to tee full CLI command, sim_hash, and all training/eval output")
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
        run_ppo_training(args)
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
            print(
                f"[PROVENANCE] sim_hash={sim_h} SIM_PHYSICS_VERSION={getattr(btdb_env, 'SIM_PHYSICS_VERSION', 'unknown')} "
                f"V4_MASK_VERSION={V4_MASK_VERSION}",
                flush=True,
            )
            run_ppo_training(args)
        finally:
            sys.stdout = orig_out
            sys.stderr = orig_err


if __name__ == "__main__":
    _main()
