"""
Recurrent GRU-PPO + League Self-Play + Mid-Game Drill Trainer for BTDB1 Boosts-Only Offside DFA (RTX 5070 / CUDA).

Features:
- GRU recurrent memory (`OffsideDFAGruPolicy`) so the agent tracks opponent cash/boosts and executes
  multi-step micro sequences (e.g., Sell Farm -> Buy 0-4 Ace -> Ground Zero).
- Mid-game scenario drills (75% R1 full matches, 10% R11/R13 Rainbow, 10% R17/R18-20 MOAB/BFB, 5% R21/R22 ZOMG).
- Mixed League Self-Play (`mode=4`: 68.75% Main/Historical League opponents + 31.25% scripted Macro/Agro/ProFarm safeguards).
- High-throughput CUDA-Graphed BF16 rollout + 2-half CPU/GPU pipelining + 1-call B+K shifted exact done-aware GRU PPO.

Usage:
  # Quick verification run (~15s):
  .venv/Scripts/python.exe rl/train_ppo.py --total-updates 80 --curriculum-updates 40 --num-envs 64

  # Full multi-hour competitive Offside DFA run on RTX 5070:
  .venv/Scripts/python.exe rl/train_ppo.py --total-updates 5000 --curriculum-updates 300 --num-envs 128
"""

import argparse
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import math
import os
import random
import threading
import time
from pathlib import Path

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import PackedSequence

import btdb_env


OBS_GLOBAL_DIM = getattr(btdb_env, "GLOBAL_FEAT_DIM", 28)
V2_OBS_DIM = getattr(btdb_env, "OBS_DIM", 796)
V3_OBS_DIM = getattr(btdb_env, "V3_OBS_DIM", 1002)
V3_MAP_SCALAR_DIM = getattr(btdb_env, "V3_MAP_SCALAR_DIM", 6)
V3_ZONE_COUNT = getattr(btdb_env, "V3_ZONE_COUNT", 20)
V3_ZONE_FEAT_DIM = getattr(btdb_env, "V3_ZONE_FEAT_DIM", 10)
V3_ZONES_DIM = getattr(btdb_env, "V3_ZONES_DIM", 200)
V3_P1_COMPACT_DIM = getattr(btdb_env, "V3_P1_COMPACT_DIM", OBS_GLOBAL_DIM + V3_ZONE_COUNT)
V3_ZONE_START = V2_OBS_DIM + V3_MAP_SCALAR_DIM
V3_PTR_CHUNK_TOK = 8192
V3_TABLE_PTR_CHUNK_TOK = 16384
V3_TABLE_MM_MAX_MAPS = 64
LEAGUE_CACHE_MAX = 48
_FUSED_GRU_CELL = getattr(torch.ops.aten, "_thnn_fused_gru_cell", None)


def _get_process_rss_mb() -> float:
    """Return current process resident set size (WorkingSetSize) in MiB with zero external deps."""
    if os.name == "nt":
        try:
            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]
            pmc = _PMC()
            pmc.cb = ctypes.sizeof(pmc)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi = ctypes.windll.psapi
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_PMC), ctypes.c_ulong]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int
            h_proc = k32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(h_proc, ctypes.byref(pmc), pmc.cb):
                return pmc.WorkingSetSize / (1024.0 * 1024.0)
        except Exception:
            return 0.0
    return 0.0


def build_sim2real_obs_mask(obs_dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """
    Exact real-BTDB1 partial-observability mask (zeros every feature NOT visible on screen):
      - round_all_spawned (3), stall_timer_s (4)
      - opp.cash (16), opp.eco (17), opp.spikes_left (27)
      - opp_towers[0..23] private slots: ability_ready (+8), bank_norm (+10), target_mode (+11)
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


def _build_packed_gru_plan(done_np: np.ndarray):
    """Build exact contiguous episode segments across (T, B) on CPU for single-call cuDNN GRU."""
    T, B = done_np.shape
    segs = []
    for b in range(B):
        resets = np.flatnonzero(done_np[1:, b]) + 1
        prev = 0
        for r in resets:
            r_int = int(r)
            segs.append((r_int - prev, b, prev, prev == 0 and not done_np[0, b]))
            prev = r_int
        segs.append((T - prev, b, prev, prev == 0 and not done_np[0, b]))
    segs.sort(key=lambda s: s[0], reverse=True)
    num_segs = len(segs)

    lens = np.fromiter((s[0] for s in segs), dtype=np.int64, count=num_segs)
    envs = np.fromiter((s[1] for s in segs), dtype=np.int64, count=num_segs)
    starts = np.fromiter((s[2] for s in segs), dtype=np.int64, count=num_segs)
    init_mask = np.fromiter((s[3] for s in segs), dtype=np.bool_, count=num_segs)

    max_len = int(lens[0])
    counts = np.bincount(lens, minlength=max_len + 1)
    batch_sizes = np.cumsum(counts[:0:-1])[::-1].copy()

    l_rep = np.repeat(np.arange(max_len, dtype=np.int64), batch_sizes)
    offsets = np.cumsum(np.concatenate(([0], batch_sizes[:-1])))
    s_rep = np.arange(T * B, dtype=np.int64) - np.repeat(offsets, batch_sizes)
    flat_src = (starts[s_rep] + l_rep) * B + envs[s_rep]

    init_dst = np.flatnonzero(init_mask)
    init_src = envs[init_dst]
    return flat_src, batch_sizes, init_src, init_dst, num_segs


def _gru_step_fast(gru: nn.GRU, feat_2d: torch.Tensor, hx_2d: torch.Tensor) -> torch.Tensor:
    """Single-timestep GRU using ATen fused cell when available (faster than cuDNN GRU for T=1)."""
    if _FUSED_GRU_CELL is not None and feat_2d.is_cuda:
        gi = F.linear(feat_2d, gru.weight_ih_l0, gru.bias_ih_l0)
        gh = F.linear(hx_2d, gru.weight_hh_l0, gru.bias_hh_l0)
        return _FUSED_GRU_CELL(gi, gh, hx_2d)[0]
    out, _ = gru(feat_2d.unsqueeze(0), hx_2d.unsqueeze(0))
    return out.squeeze(0)


@torch.jit.script
def _v3_ref_logp_jit(
    base_logits: torch.Tensor,  # (N, 63) bf16 or fp32
    dart_l: torch.Tensor,       # (N, 16) bf16 or fp32
    ace_l: torch.Tensor,        # (N, 4) bf16 or fp32
    mask: torch.Tensor,         # (N, 63) bool
    act: torch.Tensor,          # (N,) int64
) -> torch.Tensor:
    logits_f = torch.cat(
        (base_logits[:, :1], dart_l, base_logits[:, 17:18], ace_l, base_logits[:, 22:]), dim=-1
    ).float().masked_fill(~mask, -1e9)
    return F.log_softmax(logits_f, dim=-1).gather(-1, act.unsqueeze(-1)).squeeze(-1)


@torch.jit.script
def _compute_vtrace_jit(
    rew_2d: torch.Tensor,       # (T, L) fp32
    done_2d: torch.Tensor,      # (T, L) fp32
    val_2d: torch.Tensor,       # (T, L) fp32  V_{pi_t}(s_t)
    next_val: torch.Tensor,     # (L,)   fp32  bootstrap V(s_T)
    mu_logp_2d: torch.Tensor,   # (T, L) fp32  log mu(a_t | s_t)
    ref_logp_2d: torch.Tensor,  # (T, L) fp32  log pi_t(a_t | s_t)
    gamma: float,
    gae_lambda: float,
    rho_bar: float,
    c_bar: float,
):
    T = rew_2d.shape[0]
    log_r = (ref_logp_2d - mu_logp_2d).clamp(-20.0, 20.0)
    r_stale = log_r.exp()
    stale_kl = ((r_stale - 1.0) - log_r).mean()
    rho = r_stale.clamp(max=rho_bar)
    c = r_stale.clamp(max=c_bar) * gae_lambda

    non_term = 1.0 - done_2d
    next_vals = torch.empty_like(val_2d)
    if T > 1:
        next_vals[:-1].copy_(val_2d[1:])
    next_vals[-1].copy_(next_val)

    # Exact IMPALA V-trace with GAE-lambda attenuation:
    #   td_raw_t = r_t + gamma * (1 - d_t) * V(s_{t+1}) - V(s_t)
    #   delta_t  = rho_t * td_raw_t
    #   v_minus_V_t = delta_t + gamma * (1 - d_t) * c_t * v_minus_V_{t+1}
    #   vs_t = V(s_t) + v_minus_V_t
    #   A_t  = rho_t * (td_raw_t + gamma * lambda * (1 - d_t) * v_minus_V_{t+1})
    # Reduces identically to GAE(lambda) when pi_t == mu, and to IMPALA Eq.(1)-(2) when lambda == 1.
    td_raw = rew_2d + gamma * next_vals * non_term - val_2d
    deltas = rho * td_raw
    v_minus_V = torch.empty_like(val_2d)
    acc = torch.zeros_like(next_val)
    for t in range(T - 1, -1, -1):
        acc = deltas[t] + (gamma * non_term[t] * c[t]) * acc
        v_minus_V[t] = acc
    vs = val_2d + v_minus_V

    next_v_minus_V = torch.zeros_like(val_2d)
    if T > 1:
        next_v_minus_V[:-1].copy_(v_minus_V[1:])
    adv = rho * (td_raw + (gamma * gae_lambda) * non_term * next_v_minus_V)
    adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)
    return vs, adv_norm, stale_kl, rho.mean()


@torch.jit.script
def _ppo_loss_v3_jit(
    base_logits: torch.Tensor,  # (N, 63) bf16
    dart_l: torch.Tensor,       # (N, 16) bf16
    ace_l: torch.Tensor,        # (N, 4) bf16
    values_f: torch.Tensor,     # (N,) fp32
    mask: torch.Tensor,         # (N, 63) bool
    act: torch.Tensor,          # (N,) int64
    old_logp: torch.Tensor,     # (N,) fp32
    adv: torch.Tensor,          # (N,) fp32
    ret: torch.Tensor,          # (N,) fp32
    old_val: torch.Tensor,      # (N,) fp32
    clip_coef: float,
    clip_vloss: bool,
    vf_coef: float,
    ent_coef: torch.Tensor,
    dual_clip_coef: float = 0.0,
):
    logits_f = torch.cat(
        (base_logits[:, :1], dart_l, base_logits[:, 17:18], ace_l, base_logits[:, 22:]), dim=-1
    ).float().masked_fill(~mask, -1e9)
    log_probs = F.log_softmax(logits_f, dim=-1)
    probs = log_probs.exp()
    ent = -(probs * log_probs).sum(dim=-1)
    new_logp = log_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1)

    log_ratio = (new_logp - old_logp).clamp(-20.0, 20.0)
    ratio = log_ratio.exp()
    # NOTE: Use torch.where(a >= b, a, b) instead of torch.max(a, b) inside @torch.jit.script!
    # TorchScript's fused autodiff (call 1+) uses strict `>` for torch.max backward, which zeroes
    # BOTH branches whenever pg1 == pg2 (all unclipped on-policy samples!) or v1 == v2!
    pg1 = -adv * ratio
    pg2 = -adv * ratio.clamp(1.0 - clip_coef, 1.0 + clip_coef)
    pg_clip = torch.where(pg1 >= pg2, pg1, pg2)
    if dual_clip_coef > 1.0:
        pg_dual = -adv * dual_clip_coef
        pg_clip = torch.where(adv < 0.0, torch.where(pg_clip <= pg_dual, pg_clip, pg_dual), pg_clip)
    pg_loss = pg_clip.mean()
    if clip_vloss:
        v_clipped = old_val + (values_f - old_val).clamp(-clip_coef, clip_coef)
        v1 = (values_f - ret) ** 2
        v2 = (v_clipped - ret) ** 2
        v_loss = 0.5 * torch.where(v1 >= v2, v1, v2).mean()
    else:
        v_loss = 0.5 * ((values_f - ret) ** 2).mean()
    ent_mean = ent.mean()
    loss = pg_loss + vf_coef * v_loss - ent_coef * ent_mean
    kl = ((ratio.detach() - 1.0) - log_ratio.detach()).mean()
    return loss, pg_loss.detach(), v_loss.detach(), ent_mean.detach(), kl


@torch.jit.script
def _ppo_loss_v3_bc_jit(
    base_logits: torch.Tensor,  # (N, 63) bf16
    dart_l: torch.Tensor,       # (N, 16) bf16
    ace_l: torch.Tensor,        # (N, 4) bf16
    values_f: torch.Tensor,     # (N,) fp32
    mask: torch.Tensor,         # (N, 63) bool
    act: torch.Tensor,          # (N,) int64
    old_logp: torch.Tensor,     # (N,) fp32
    adv: torch.Tensor,          # (N,) fp32
    ret: torch.Tensor,          # (N,) fp32
    old_val: torch.Tensor,      # (N,) fp32
    bc_logp_bf: torch.Tensor,   # (N, 63) bf16
    clip_coef: float,
    clip_vloss: bool,
    vf_coef: float,
    ent_coef: torch.Tensor,
    bc_kl_coef: torch.Tensor,
    dual_clip_coef: float = 0.0,
):
    logits_f = torch.cat(
        (base_logits[:, :1], dart_l, base_logits[:, 17:18], ace_l, base_logits[:, 22:]), dim=-1
    ).float().masked_fill(~mask, -1e9)
    log_probs = F.log_softmax(logits_f, dim=-1)
    probs = log_probs.exp()
    ent = -(probs * log_probs).sum(dim=-1)
    new_logp = log_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1)

    log_ratio = (new_logp - old_logp).clamp(-20.0, 20.0)
    ratio = log_ratio.exp()
    pg1 = -adv * ratio
    pg2 = -adv * ratio.clamp(1.0 - clip_coef, 1.0 + clip_coef)
    pg_clip = torch.where(pg1 >= pg2, pg1, pg2)
    if dual_clip_coef > 1.0:
        pg_dual = -adv * dual_clip_coef
        pg_clip = torch.where(adv < 0.0, torch.where(pg_clip <= pg_dual, pg_clip, pg_dual), pg_clip)
    pg_loss = pg_clip.mean()
    if clip_vloss:
        v_clipped = old_val + (values_f - old_val).clamp(-clip_coef, clip_coef)
        v1 = (values_f - ret) ** 2
        v2 = (v_clipped - ret) ** 2
        v_loss = 0.5 * torch.where(v1 >= v2, v1, v2).mean()
    else:
        v_loss = 0.5 * ((values_f - ret) ** 2).mean()
    ent_mean = ent.mean()
    # Exact masked reverse KL: sum_{a in legal} pi_theta(a) * (log pi_theta(a) - log pi_bc(a))
    # Zero both operands on illegal actions via torch.where so 0*inf/NaN is impossible in fwd & bwd!
    zeros = torch.zeros_like(log_probs)
    lp_safe = torch.where(mask, log_probs, zeros)
    bc_lp_safe = torch.where(mask, bc_logp_bf.float().clamp(-30.0, 0.0), zeros)
    kl_bc = (probs * (lp_safe - bc_lp_safe)).sum(dim=-1).mean()
    loss = pg_loss + vf_coef * v_loss - ent_coef * ent_mean + bc_kl_coef * kl_bc
    kl = ((ratio.detach() - 1.0) - log_ratio.detach()).mean()
    return loss, pg_loss.detach(), v_loss.detach(), ent_mean.detach(), kl, kl_bc.detach()


@torch.jit.script
def _ppo_loss_v2_jit(
    logits_bf: torch.Tensor,    # (N, 63) bf16 or fp32
    values_f: torch.Tensor,     # (N,) fp32
    mask: torch.Tensor,         # (N, 63) bool
    act: torch.Tensor,          # (N,) int64
    old_logp: torch.Tensor,     # (N,) fp32
    adv: torch.Tensor,          # (N,) fp32
    ret: torch.Tensor,          # (N,) fp32
    old_val: torch.Tensor,      # (N,) fp32
    clip_coef: float,
    clip_vloss: bool,
    vf_coef: float,
    ent_coef: torch.Tensor,
    dual_clip_coef: float = 0.0,
):
    logits_f = logits_bf.float().masked_fill(~mask, -1e9)
    log_probs = F.log_softmax(logits_f, dim=-1)
    probs = log_probs.exp()
    ent = -(probs * log_probs).sum(dim=-1)
    new_logp = log_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1)

    log_ratio = (new_logp - old_logp).clamp(-20.0, 20.0)
    ratio = log_ratio.exp()
    # NOTE: Use torch.where(a >= b, a, b) instead of torch.max(a, b) inside @torch.jit.script!
    # TorchScript's fused autodiff (call 1+) uses strict `>` for torch.max backward, which zeroes
    # BOTH branches whenever pg1 == pg2 (all unclipped on-policy samples!) or v1 == v2!
    pg1 = -adv * ratio
    pg2 = -adv * ratio.clamp(1.0 - clip_coef, 1.0 + clip_coef)
    pg_clip = torch.where(pg1 >= pg2, pg1, pg2)
    if dual_clip_coef > 1.0:
        pg_dual = -adv * dual_clip_coef
        pg_clip = torch.where(adv < 0.0, torch.where(pg_clip <= pg_dual, pg_clip, pg_dual), pg_clip)
    pg_loss = pg_clip.mean()
    if clip_vloss:
        v_clipped = old_val + (values_f - old_val).clamp(-clip_coef, clip_coef)
        v1 = (values_f - ret) ** 2
        v2 = (v_clipped - ret) ** 2
        v_loss = 0.5 * torch.where(v1 >= v2, v1, v2).mean()
    else:
        v_loss = 0.5 * ((values_f - ret) ** 2).mean()
    ent_mean = ent.mean()
    loss = pg_loss + vf_coef * v_loss - ent_coef * ent_mean
    kl = ((ratio.detach() - 1.0) - log_ratio.detach()).mean()
    return loss, pg_loss.detach(), v_loss.detach(), ent_mean.detach(), kl


def _gru_cast_weights(gru: nn.GRU, dt: torch.dtype) -> list[torch.Tensor]:
    """Pack FP32 master GRU weights into one contiguous `dt` buffer (zero cuDNN compaction copy, true BF16!)."""
    params = gru._flat_weights
    flat = torch.cat([p.reshape(-1) for p in params]).to(dt)
    out = []
    off = 0
    for p in params:
        n = p.numel()
        out.append(flat[off : off + n].view(p.shape))
        off += n
    return out


def _gru_batched_shifted_exact(
    gru: nn.GRU,
    feats: torch.Tensor,        # (T, B, H)
    done_seq: torch.Tensor,     # (T, B)
    init_hx: torch.Tensor,      # (1, B, G)
    r_env_idx: torch.Tensor,    # (K,) unique local indices in 0..B-1
    r_pos: torch.Tensor,        # (K,) reset step in 1..T-1, or T for dummy clean slots
    t_grid: torch.Tensor,       # (T, 1) arange(T)
    r_zero_hx: torch.Tensor,    # (1, K, G) zeros
    use_bf16_weights: bool = False,
) -> torch.Tensor:
    """
    100% exact forward & backward done-aware GRU for chunks with <= 1 mid-chunk reset.
    Runs the main (T, B) cuDNN GRU directly on `feats` (zero 138 MB cat/copy!) and corrects
    only the K reset suffixes in a separate small (T, K) GRU launch.
    """
    T, B, H = feats.shape
    K = r_env_idx.shape[0]
    r_pos_row = r_pos.unsqueeze(0)  # (1, K)
    r_gather_t = (t_grid + r_pos_row).clamp_max(T - 1)   # (T, K)
    r_scatter_t = (t_grid - r_pos_row).clamp_min(0)      # (T, K)
    r_post_mask = (t_grid >= r_pos_row).unsqueeze(-1)    # (T, K, 1)

    hx_in = init_hx if init_hx.dtype == feats.dtype else init_hx.to(feats.dtype)
    hx0 = hx_in * (1.0 - done_seq[0]).view(1, B, 1).to(feats.dtype)
    r_feats_raw = feats.index_select(1, r_env_idx)  # (T, K, H)
    r_feats_shifted = r_feats_raw.gather(0, r_gather_t.unsqueeze(-1).expand(T, K, H))
    zhx = r_zero_hx if r_zero_hx.dtype == feats.dtype else r_zero_hx.to(feats.dtype)

    if use_bf16_weights and feats.is_cuda:
        w = _gru_cast_weights(gru, feats.dtype)
        out_all, _ = torch._VF.gru(feats, hx0, w, gru.bias, gru.num_layers, gru.dropout, gru.training, gru.bidirectional, gru.batch_first)
        r_out_shifted, _ = torch._VF.gru(r_feats_shifted, zhx, w, gru.bias, gru.num_layers, gru.dropout, gru.training, gru.bidirectional, gru.batch_first)
    else:
        out_all, _ = gru(feats, hx0)
        r_out_shifted, _ = gru(r_feats_shifted, zhx)

    r_out_aligned = r_out_shifted.gather(0, r_scatter_t.unsqueeze(-1).expand(T, K, r_out_shifted.shape[-1]))
    orig_r = out_all.index_select(1, r_env_idx)
    delta = torch.where(r_post_mask, r_out_aligned - orig_r, torch.zeros_like(orig_r))
    return out_all.index_add(1, r_env_idx, delta)


class OffsideDFAGruPolicy(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int, hidden: int = 384, gru_dim: int = 256):
        super().__init__()
        self.obs_dim = obs_dim
        self.gru_dim = gru_dim
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.gru = nn.GRU(hidden, gru_dim, batch_first=False)
        self.head_norm = nn.LayerNorm(gru_dim)
        self.actor = nn.Linear(gru_dim, num_actions)
        self.critic = nn.Linear(gru_dim, 1)

        for name, param in self.named_parameters():
            if "weight" in name and param.ndim >= 2:
                nn.init.orthogonal_(param, gain=np.sqrt(2.0))
            elif "bias" in name:
                nn.init.zeros_(param)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        # Real-time RTS Noop prior: encourages saving cash across multi-step horizons (e.g. $1,100 Banana Farm!)
        with torch.no_grad():
            self.actor.bias[0] = 1.5

    def init_hidden(
        self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        return torch.zeros((1, batch_size, self.gru_dim), dtype=dtype, device=device)

    def encode_cast(self, obs: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        """Run encoder with weights cast to `dt` (keeps LayerNorm+GELU in `dt` without fp32 roundtrips)."""
        e = self.encoder
        h_dim = e[0].out_features
        x = obs.to(dt) if obs.dtype != dt else obs
        x = F.linear(x, e[0].weight.to(dt), e[0].bias.to(dt))
        x = F.layer_norm(x, (h_dim,), e[1].weight.to(dt), e[1].bias.to(dt), e[1].eps)
        x = F.gelu(x)
        x = F.linear(x, e[3].weight.to(dt), e[3].bias.to(dt))
        x = F.layer_norm(x, (h_dim,), e[4].weight.to(dt), e[4].bias.to(dt), e[4].eps)
        return F.gelu(x)

    def refresh_zone_key_cache(self, map_zone_table: torch.Tensor | None):
        """No-op for v2 policy; overridden by v3 UniversalDFAGruPolicy to cache static map zone keys."""
        return

    def compute_logits(
        self,
        h: torch.Tensor,
        obs: torch.Tensor,
        map_ids: torch.Tensor | None = None,
        map_zone_table: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.actor(h)

    def compute_logits_cast(
        self,
        h: torch.Tensor,
        obs: torch.Tensor,
        dt: torch.dtype,
        map_ids: torch.Tensor | None = None,
        map_zone_table: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return F.linear(h, self.actor.weight.to(dt), self.actor.bias.to(dt))

    def compute_head_packed_cast(
        self,
        h_flat: torch.Tensor,
        obs_flat: torch.Tensor,
        dt: torch.dtype,
        map_ids_flat: torch.Tensor | None = None,
        map_zone_table: torch.Tensor | None = None,
    ):
        """Fused aligned (64, gru_dim) actor+critic projection for v2 packed PPO."""
        w_ac = torch.cat((self.actor.weight, self.critic.weight), dim=0).to(dt)
        b_ac = torch.cat((self.actor.bias, self.critic.bias), dim=0).to(dt)
        out = F.linear(h_flat, w_ac, b_ac)
        logits_bf = out[:, :-1]
        values_f = out[:, -1].float()
        return logits_bf, None, None, values_f

    def forward_step(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        hx: torch.Tensor,
        map_ids: torch.Tensor | None = None,
    ):
        # obs: (B, obs_dim), hx: (1, B, gru_dim)
        feat = self.encoder(obs).unsqueeze(0)  # (1, B, hidden)
        out, next_hx = self.gru(feat, hx)
        h = self.head_norm(out.squeeze(0))
        logits = self.compute_logits(h, obs, map_ids=map_ids).masked_fill(~mask, -1e9)
        value = self.critic(h).squeeze(-1)
        return logits, value, next_hx

    @torch.no_grad()
    def value_step(self, obs: torch.Tensor, hx: torch.Tensor, prev_done: torch.Tensor) -> torch.Tensor:
        dt = self.actor.weight.dtype
        hx_dt = hx if hx.dtype == dt else hx.to(dt)
        hx_in = hx_dt * (1.0 - prev_done).view(1, -1, 1).to(dt)
        obs_in = obs if obs.dtype == dt else obs.to(dt)
        feat = self.encoder(obs_in)
        next_h = _gru_step_fast(self.gru, feat, hx_in.squeeze(0))
        h = self.head_norm(next_h)
        return self.critic(h).squeeze(-1).float()

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        hx: torch.Tensor,
        deterministic: bool = False,
        map_ids: torch.Tensor | None = None,
    ):
        logits, value, next_hx = self.forward_step(obs, mask, hx, map_ids=map_ids)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        if deterministic:
            action = logits.argmax(dim=-1)
        else:
            # Gumbel-max trick: exact Categorical sampling, no validation sync, CUDA-graph-safe
            gumbel = torch.empty_like(log_probs).exponential_().clamp_min_(1e-30).log()
            action = (log_probs - gumbel).masked_fill(~mask, -1e30).argmax(dim=-1)
        log_prob = log_probs.gather(-1, action.unsqueeze(-1)).squeeze(-1)
        return action, log_prob, value, next_hx

    @torch.no_grad()
    def act_step(self, obs: torch.Tensor, mask: torch.Tensor, hx: torch.Tensor, prev_done: torch.Tensor):
        hx = hx * (1.0 - prev_done).view(1, -1, 1)
        return self.act(obs, mask, hx, deterministic=False)

    @torch.no_grad()
    def act_only_step(self, obs: torch.Tensor, mask: torch.Tensor, hx: torch.Tensor, prev_done: torch.Tensor):
        # Fast opponent path: skips critic head, log_softmax, and gather
        if obs.shape[-1] > self.obs_dim:
            obs = obs[..., : self.obs_dim]
        hx = hx * (1.0 - prev_done).view(1, -1, 1)
        feat = self.encoder(obs).unsqueeze(0)
        out, next_hx = self.gru(feat, hx)
        h = self.head_norm(out.squeeze(0))
        logits = self.compute_logits(h, obs).masked_fill(~mask, -1e9)
        gumbel = torch.empty_like(logits).exponential_().clamp_min_(1e-30).log()
        action = (logits - gumbel).masked_fill(~mask, -1e30).argmax(dim=-1)
        return action, next_hx

    @torch.no_grad()
    def act_step_inf(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        hx: torch.Tensor,
        prev_done: torch.Tensor,
        map_ids: torch.Tensor | None = None,
    ):
        """Fast T=1 critical-path action sampling on pre-cast mirror (defers critic/logp to store graph)."""
        dt = self.actor.weight.dtype
        hx_dt = hx.squeeze(0) if hx.dtype == dt else hx.squeeze(0).to(dt)
        hx_in = hx_dt * (1.0 - prev_done).to(dt).unsqueeze(-1)
        obs_in = obs if obs.dtype == dt else obs.to(dt)
        feat = self.encoder(obs_in)
        next_h = _gru_step_fast(self.gru, feat, hx_in)
        h = self.head_norm(next_h)
        logits = self.compute_logits(h, obs_in, map_ids=map_ids).float().masked_fill(~mask, -1e9)
        gumbel = torch.empty_like(logits).exponential_().clamp_min_(1e-30).log()
        action = (logits - gumbel).masked_fill(~mask, -1e30).argmax(dim=-1)
        return action, h, logits, next_h.unsqueeze(0)

    @torch.no_grad()
    def act_only_step_inf(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        hx: torch.Tensor,
        prev_done: torch.Tensor,
        map_ids: torch.Tensor | None = None,
    ):
        """Fast T=1 opponent-only inference on a pre-cast mirror policy."""
        if obs.shape[-1] > self.obs_dim:
            obs = obs[..., : self.obs_dim]
        dt = self.actor.weight.dtype
        hx_dt = hx.squeeze(0) if hx.dtype == dt else hx.squeeze(0).to(dt)
        hx_in = hx_dt * (1.0 - prev_done).to(dt).unsqueeze(-1)
        obs_in = obs if obs.dtype == dt else obs.to(dt)
        feat = self.encoder(obs_in)
        next_h = _gru_step_fast(self.gru, feat, hx_in)
        h = self.head_norm(next_h)
        logits = self.compute_logits(h, obs_in, map_ids=map_ids).float()
        gumbel = torch.empty_like(logits).exponential_().clamp_min_(1e-30).log()
        action = (logits - gumbel).masked_fill(~mask, -1e30).argmax(dim=-1)
        return action, next_h.unsqueeze(0)

    @torch.no_grad()
    def logp_step_inf(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        hx: torch.Tensor,
        prev_done: torch.Tensor,
        map_ids: torch.Tensor | None = None,
    ):
        """Fast T=1 frozen BC-anchor masked log-probabilities (returns bf16 logp, next_hx)."""
        dt = self.actor.weight.dtype
        hx_dt = hx.squeeze(0) if hx.dtype == dt else hx.squeeze(0).to(dt)
        hx_in = hx_dt * (1.0 - prev_done).to(dt).unsqueeze(-1)
        obs_in = obs if obs.dtype == dt else obs.to(dt)
        feat = self.encoder(obs_in)
        next_h = _gru_step_fast(self.gru, feat, hx_in)
        h = self.head_norm(next_h)
        logits = self.compute_logits(h, obs_in, map_ids=map_ids).float().masked_fill(~mask, -1e9)
        logp_bf = F.log_softmax(logits, dim=-1).clamp(-30.0, 0.0).to(dt)
        return logp_bf, next_h.unsqueeze(0)

    @torch.no_grad()
    def act_selfplay_fused_inf(
        self,
        obs0: torch.Tensor,
        mask0: torch.Tensor,
        hx0: torch.Tensor,
        done0: torch.Tensor,
        obs1: torch.Tensor,
        mask1: torch.Tensor,
        hx1: torch.Tensor,
        done1: torch.Tensor,
        map_ids0: torch.Tensor | None = None,
        map_ids1: torch.Tensor | None = None,
    ):
        """Fused single-pass P0 + P1 critical-path inference when opponent weights == current policy weights."""
        dt = self.actor.weight.dtype
        n0 = obs0.shape[0]
        obs_both = torch.cat((obs0, obs1), dim=0)
        if obs_both.dtype != dt:
            obs_both = obs_both.to(dt)
        dn_both = torch.cat((done0, done1), dim=0).to(dt)
        hx0_dt = hx0.squeeze(0) if hx0.dtype == dt else hx0.squeeze(0).to(dt)
        hx1_dt = hx1.squeeze(0) if hx1.dtype == dt else hx1.squeeze(0).to(dt)
        hx_in = torch.cat((hx0_dt, hx1_dt), dim=0) * (1.0 - dn_both).unsqueeze(-1)
        feat_both = self.encoder(obs_both)
        next_h_both = _gru_step_fast(self.gru, feat_both, hx_in)
        h_both = self.head_norm(next_h_both)
        mask_both = torch.cat((mask0, mask1), dim=0)
        map_both = torch.cat((map_ids0, map_ids1), dim=0) if (map_ids0 is not None and map_ids1 is not None) else None
        logits_both = self.compute_logits(h_both, obs_both, map_ids=map_both).float().masked_fill(~mask_both, -1e9)
        gumbel_both = torch.empty_like(logits_both).exponential_().clamp_min_(1e-30).log()
        acts_both = (logits_both - gumbel_both).masked_fill(~mask_both, -1e30).argmax(dim=-1)
        next_h = next_h_both.unsqueeze(0)
        return acts_both, h_both[:n0], logits_both[:n0], next_h[:, :n0], next_h[:, n0:]

    def _run_gru_done_aware(
        self,
        feats: torch.Tensor,
        done_seq: torch.Tensor,
        init_hx: torch.Tensor,
        done_cpu: np.ndarray | None = None,
        use_bf16_weights: bool = False,
    ) -> torch.Tensor:
        T, B, H = feats.shape
        if done_cpu is None:
            done_np = done_seq.detach().ne(0).cpu().numpy()
        else:
            done_np = done_cpu

        w_bf = _gru_cast_weights(self.gru, feats.dtype) if (use_bf16_weights and feats.is_cuda) else None

        # Fast path: no mid-sequence resets (t > 0) -> single contiguous cuDNN GRU launch
        if T <= 1 or not done_np[1:].any():
            hx = init_hx * (1.0 - done_seq[0]).view(1, B, 1) if done_np[0].any() else init_hx
            hx_in = hx.to(feats.dtype)
            if w_bf is not None:
                out, _ = torch._VF.gru(
                    feats, hx_in, w_bf, self.gru.bias, self.gru.num_layers,
                    self.gru.dropout, self.gru.training, self.gru.bidirectional, self.gru.batch_first,
                )
            else:
                out, _ = self.gru(feats, hx_in)
            return out

        # Exact done-aware packed execution: splits each env at resets into independent segments
        # and runs all segments in one fused cuDNN GRU kernel call (forward + backward exact!).
        flat_src, batch_sizes, init_src, init_dst, num_segs = _build_packed_gru_plan(done_np)
        n_init = len(init_dst)
        if feats.is_cuda:
            n_total = T * B
            ring = getattr(self, "_pack_ring", None)
            if ring is None or ring["flat"].shape[1] < n_total or ring["init"].shape[1] < 2 * B:
                slots = 8
                ring = {
                    "flat": torch.empty((slots, n_total), dtype=torch.int64, pin_memory=True),
                    "init": torch.empty((slots, max(2 * B, 2 * n_init)), dtype=torch.int64, pin_memory=True),
                    "events": [torch.cuda.Event() for _ in range(slots)],
                    "used": [False] * slots,
                    "idx": 0,
                }
                self._pack_ring = ring
            slot = ring["idx"]
            ring["idx"] = (slot + 1) % len(ring["events"])
            if ring["used"][slot]:
                ring["events"][slot].synchronize()
            fview = ring["flat"][slot, :n_total]
            fview.numpy()[:] = flat_src
            flat_src_t = fview.to(feats.device, non_blocking=True)
            if n_init > 0:
                iview = ring["init"][slot, : 2 * n_init]
                inp = iview.numpy()
                inp[:n_init] = init_dst
                inp[n_init:] = init_src
                i_gpu = iview.to(feats.device, non_blocking=True)
                init_dst_t = i_gpu[:n_init]
                init_src_t = i_gpu[n_init:]
            ring["events"][slot].record()
            ring["used"][slot] = True
        else:
            flat_src_t = torch.from_numpy(flat_src)
            if n_init > 0:
                init_dst_t = torch.from_numpy(init_dst)
                init_src_t = torch.from_numpy(init_src)
        batch_sizes_t = torch.from_numpy(batch_sizes)

        packed_data = feats.reshape(T * B, H).index_select(0, flat_src_t)
        packed_in = PackedSequence(packed_data, batch_sizes_t, None, None)

        hx_seg = init_hx.new_zeros((1, num_segs, self.gru_dim), dtype=feats.dtype)
        if n_init > 0:
            hx_seg[0].index_copy_(0, init_dst_t, init_hx[0].to(feats.dtype).index_select(0, init_src_t))

        if w_bf is not None:
            packed_data_out, _ = torch._VF.gru(
                packed_in.data, packed_in.batch_sizes, hx_seg, w_bf, self.gru.bias,
                self.gru.num_layers, self.gru.dropout, self.gru.training, self.gru.bidirectional,
            )
            out = packed_data_out.new_empty((T * B, self.gru_dim))
            out.index_copy_(0, flat_src_t, packed_data_out)
        else:
            packed_out, _ = self.gru(packed_in, hx_seg)
            out = packed_out.data.new_empty((T * B, self.gru_dim))
            out.index_copy_(0, flat_src_t, packed_out.data)
        return out.view(T, B, self.gru_dim)

    def evaluate_sequence(
        self,
        obs_seq: torch.Tensor,   # (T, B, obs_dim)
        mask_seq: torch.Tensor,  # (T, B, num_actions)
        act_seq: torch.Tensor,   # (T, B)
        done_seq: torch.Tensor,  # (T, B) done BEFORE step t (resets hx)
        init_hx: torch.Tensor,   # (1, B, gru_dim)
        done_cpu: np.ndarray | None = None,
        use_bf16: bool = False,
        map_ids_seq: torch.Tensor | None = None,
        map_zone_table: torch.Tensor | None = None,
    ):
        T, B, _ = obs_seq.shape
        if use_bf16 and obs_seq.is_cuda:
            feats = self.encode_cast(obs_seq.reshape(T * B, -1), torch.bfloat16).reshape(T, B, -1)
            gru_out = self._run_gru_done_aware(
                feats, done_seq, init_hx, done_cpu=done_cpu, use_bf16_weights=True
            )
            gdt = gru_out.dtype
            h_seq = F.layer_norm(
                gru_out,
                (self.gru_dim,),
                self.head_norm.weight.to(gdt),
                self.head_norm.bias.to(gdt),
                self.head_norm.eps,
            )
            logits = (
                self.compute_logits_cast(
                    h_seq, obs_seq, gdt, map_ids=map_ids_seq, map_zone_table=map_zone_table
                )
                .float()
                .masked_fill(~mask_seq, -1e9)
            )
            values = F.linear(h_seq, self.critic.weight.to(gdt), self.critic.bias.to(gdt)).squeeze(-1).float()
        else:
            obs_f = obs_seq.float() if obs_seq.dtype != torch.float32 else obs_seq
            feats = self.encoder(obs_f.reshape(T * B, -1)).reshape(T, B, -1)
            gru_out = self._run_gru_done_aware(feats, done_seq, init_hx, done_cpu=done_cpu)
            h_seq = self.head_norm(gru_out)  # (T, B, gru_dim)
            logits = self.compute_logits(
                h_seq, obs_f, map_ids=map_ids_seq, map_zone_table=map_zone_table
            ).masked_fill(~mask_seq, -1e9)
            values = self.critic(h_seq).squeeze(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        entropy = -(probs * log_probs).sum(dim=-1)
        act_logp = log_probs.gather(-1, act_seq.unsqueeze(-1)).squeeze(-1)
        return act_logp, entropy, values


def _pointer_slice_core(
    h_s: torch.Tensor,
    obs_s: torch.Tensor,
    zk0_w: torch.Tensor,
    zk0_b: torch.Tensor,
    zk1_w: torch.Tensor,
    zk1_b: torch.Tensor,
    zk3_w: torch.Tensor,
    zk3_b: torch.Tensor,
    zq_w: torch.Tensor,
    zq_b: torch.Tensor,
    gain: torch.Tensor,
    zk1_eps: float,
    ptr_dim: int,
    ptr_scale: float,
) -> torch.Tensor:
    work_dt = h_s.dtype
    z_raw = obs_s[:, V3_ZONE_START : V3_ZONE_START + V3_ZONES_DIM].reshape(-1, V3_ZONE_COUNT, V3_ZONE_FEAT_DIM)
    z_in = z_raw if z_raw.dtype == work_dt else z_raw.to(work_dt)
    k = F.linear(z_in, zk0_w, zk0_b)
    k = F.layer_norm(k, (ptr_dim,), zk1_w, zk1_b, zk1_eps)
    k = F.gelu(k)
    k = F.linear(k, zk3_w, zk3_b)
    q = F.linear(h_s, zq_w, zq_b)
    # QK-Norm: strictly bounds bilinear dot-product variance & prevents quadratic logit/KL blowup in BF16 PPO!
    q = F.layer_norm(q, (ptr_dim,), eps=1e-5)
    k = F.layer_norm(k, (ptr_dim,), eps=1e-5)
    # bmm uses Tensor Cores and avoids materializing the (B_s, 20, ptr_dim) elementwise product tensor!
    return torch.bmm(k, q.unsqueeze(-1)).squeeze(-1) * (ptr_scale * gain.clamp(0.05, 3.0))


class _ChunkedPointerLogits(torch.autograd.Function):
    """
    Memory-efficient exact zone pointer attention over flattened sequences (N_tok = T_c * mb_size).
    Processes `chunk_tok` tokens at a time in forward (saving ZERO (N_tok, 20, ptr_dim) activations)
    and recomputes each chunk during backward — cutting v3 pointer VRAM from ~3.6 GB to ~0.24 GB
    with 100% exact forward/gradient values and full CUDA Graph compatibility.
    """

    @staticmethod
    def forward(
        ctx,
        h_flat: torch.Tensor,
        obs_flat: torch.Tensor,
        zk0_w: torch.Tensor,
        zk0_b: torch.Tensor,
        zk1_w: torch.Tensor,
        zk1_b: torch.Tensor,
        zk3_w: torch.Tensor,
        zk3_b: torch.Tensor,
        zq_w: torch.Tensor,
        zq_b: torch.Tensor,
        gain: torch.Tensor,
        zk1_eps: float,
        ptr_dim: int,
        ptr_scale: float,
        chunk_tok: int,
    ) -> torch.Tensor:
        work_dt = h_flat.dtype
        n_tok = h_flat.shape[0]
        zk0_wc = zk0_w if zk0_w.dtype == work_dt else zk0_w.to(work_dt)
        zk0_bc = zk0_b if zk0_b.dtype == work_dt else zk0_b.to(work_dt)
        zk1_wc = zk1_w if zk1_w.dtype == work_dt else zk1_w.to(work_dt)
        zk1_bc = zk1_b if zk1_b.dtype == work_dt else zk1_b.to(work_dt)
        zk3_wc = zk3_w if zk3_w.dtype == work_dt else zk3_w.to(work_dt)
        zk3_bc = zk3_b if zk3_b.dtype == work_dt else zk3_b.to(work_dt)
        zq_wc = zq_w if zq_w.dtype == work_dt else zq_w.to(work_dt)
        zq_bc = zq_b if zq_b.dtype == work_dt else zq_b.to(work_dt)
        gain_c = gain if gain.dtype == work_dt else gain.to(work_dt)

        out = torch.empty((n_tok, V3_ZONE_COUNT), dtype=work_dt, device=h_flat.device)
        for s in range(0, n_tok, chunk_tok):
            e = min(s + chunk_tok, n_tok)
            out[s:e] = _pointer_slice_core(
                h_flat[s:e],
                obs_flat[s:e],
                zk0_wc, zk0_bc, zk1_wc, zk1_bc, zk3_wc, zk3_bc, zq_wc, zq_bc,
                gain_c, zk1_eps, ptr_dim, ptr_scale,
            )

        ctx.save_for_backward(
            h_flat, obs_flat,
            zk0_w, zk0_b, zk1_w, zk1_b, zk3_w, zk3_b, zq_w, zq_b, gain,
        )
        ctx.zk1_eps = zk1_eps
        ctx.ptr_dim = ptr_dim
        ctx.ptr_scale = ptr_scale
        ctx.chunk_tok = chunk_tok
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (
            h_flat, obs_flat,
            zk0_w, zk0_b, zk1_w, zk1_b, zk3_w, zk3_b, zq_w, zq_b, gain,
        ) = ctx.saved_tensors
        work_dt = h_flat.dtype
        n_tok = h_flat.shape[0]
        chunk_tok = ctx.chunk_tok
        zk1_eps = ctx.zk1_eps
        ptr_dim = ctx.ptr_dim
        ptr_scale = ctx.ptr_scale

        need_h = ctx.needs_input_grad[0]
        grad_h = torch.empty_like(h_flat) if need_h else None
        raw_params = (zk0_w, zk0_b, zk1_w, zk1_b, zk3_w, zk3_b, zq_w, zq_b, gain)
        param_needs = ctx.needs_input_grad[2:11]
        grad_params = [
            torch.zeros_like(p, dtype=torch.float32) if need else None
            for p, need in zip(raw_params, param_needs)
        ]

        with torch.enable_grad():
            p_leaves = [
                (p.detach() if p.dtype == work_dt else p.detach().to(work_dt)).requires_grad_(need)
                for p, need in zip(raw_params, param_needs)
            ]
            active_p_idx = [i for i, need in enumerate(param_needs) if need]
            active_p_leaves = [p_leaves[i] for i in active_p_idx]

            for s in range(0, n_tok, chunk_tok):
                e = min(s + chunk_tok, n_tok)
                h_s = h_flat[s:e].detach().requires_grad_(need_h)
                ptr_s = _pointer_slice_core(
                    h_s,
                    obs_flat[s:e],
                    p_leaves[0], p_leaves[1], p_leaves[2], p_leaves[3],
                    p_leaves[4], p_leaves[5], p_leaves[6], p_leaves[7],
                    p_leaves[8], zk1_eps, ptr_dim, ptr_scale,
                )
                go_s = grad_out[s:e]
                if go_s.dtype != work_dt:
                    go_s = go_s.to(work_dt)
                diff_inputs = ([h_s] if need_h else []) + active_p_leaves
                if diff_inputs:
                    grads = torch.autograd.grad(ptr_s, diff_inputs, go_s)
                    offset = 0
                    if need_h:
                        grad_h[s:e] = grads[0]
                        offset = 1
                    for j, pi in enumerate(active_p_idx):
                        grad_params[pi].add_(grads[offset + j].float())

        out_p_grads = [
            (gp.to(p.dtype) if (gp is not None and gp.dtype != p.dtype) else gp)
            for gp, p in zip(grad_params, raw_params)
        ]
        return (grad_h, None, *out_p_grads, None, None, None, None)


class _TablePointerDot(torch.autograd.Function):
    """
    Exact, memory-efficient bilinear dot product between per-token queries `q (N, D)` and
    static per-map zone keys `k_table (M_maps, 20, D)` indexed by `map_idx (N,)`.
    Because every legal placement action (`mask[a] == True`) has `occupied == 0.0`,
    computing `k_table` ONCE on `(M_maps, 20, 10)` (~660 rows) instead of `(N_tok, 20, 10)`
    (~1.8M rows) cuts Pointer-Head compute by ~20x with 100% exact forward logits & gradients
    and full CUDA Graph compatibility.
    """

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,          # (N, D)
        k_table: torch.Tensor,    # (M, 20, D)
        map_idx: torch.Tensor,    # (N,) int64
        chunk_tok: int,
    ) -> torch.Tensor:
        N, D = q.shape
        M = k_table.shape[0]
        dt = q.dtype
        out = torch.empty((N, V3_ZONE_COUNT), dtype=dt, device=q.device)
        use_mm = M <= V3_TABLE_MM_MAX_MAPS
        if use_mm:
            eff_chunk = max(chunk_tok, 65536)
        else:
            eff_chunk = chunk_tok
        if use_mm:
            k_flat = k_table.reshape(M * V3_ZONE_COUNT, D)
            for s in range(0, N, eff_chunk):
                e = min(s + eff_chunk, N)
                scores = F.linear(q[s:e], k_flat).view(e - s, M, V3_ZONE_COUNT)
                idx = map_idx[s:e].view(-1, 1, 1).expand(-1, 1, V3_ZONE_COUNT)
                out[s:e] = scores.gather(1, idx).squeeze(1)
        else:
            for s in range(0, N, eff_chunk):
                e = min(s + eff_chunk, N)
                k_s = k_table.index_select(0, map_idx[s:e])
                out[s:e] = torch.bmm(k_s, q[s:e].unsqueeze(-1)).squeeze(-1)
        ctx.save_for_backward(q, k_table, map_idx)
        ctx.chunk_tok = eff_chunk
        ctx.use_mm = use_mm
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k_table, map_idx = ctx.saved_tensors
        chunk_tok = ctx.chunk_tok
        use_mm = ctx.use_mm
        N, D = q.shape
        M = k_table.shape[0]
        dt = q.dtype
        go = grad_out if grad_out.dtype == dt else grad_out.to(dt)
        need_q = ctx.needs_input_grad[0]
        need_k = ctx.needs_input_grad[1]
        grad_q = torch.empty_like(q) if need_q else None

        if use_mm:
            k_flat = k_table.reshape(M * V3_ZONE_COUNT, D)
            grad_k_flat = torch.zeros((M * V3_ZONE_COUNT, D), dtype=torch.float32, device=q.device) if need_k else None
            go_buf = torch.empty((min(chunk_tok, N), M, V3_ZONE_COUNT), dtype=dt, device=q.device)
            for s in range(0, N, chunk_tok):
                e = min(s + chunk_tok, N)
                c = e - s
                buf = go_buf[:c]
                buf.zero_()
                idx = map_idx[s:e].view(-1, 1, 1).expand(-1, 1, V3_ZONE_COUNT)
                buf.scatter_(1, idx, go[s:e].unsqueeze(1))
                buf_2d = buf.view(c, M * V3_ZONE_COUNT)
                if need_q:
                    grad_q[s:e] = torch.mm(buf_2d, k_flat)
                if need_k:
                    grad_k_flat.add_(torch.mm(buf_2d.T, q[s:e]).float())
            grad_k = grad_k_flat.view(M, V3_ZONE_COUNT, D).to(k_table.dtype) if need_k else None
        else:
            grad_k_f32 = torch.zeros((M, V3_ZONE_COUNT, D), dtype=torch.float32, device=q.device) if need_k else None
            for s in range(0, N, chunk_tok):
                e = min(s + chunk_tok, N)
                m_s = map_idx[s:e]
                if need_q:
                    k_s = k_table.index_select(0, m_s)
                    grad_q[s:e] = torch.bmm(go[s:e].unsqueeze(1), k_s).squeeze(1)
                if need_k:
                    gk_s = torch.bmm(go[s:e].unsqueeze(-1), q[s:e].unsqueeze(1)).float()
                    grad_k_f32.index_add_(0, m_s, gk_s)
            grad_k = grad_k_f32.to(k_table.dtype) if need_k else None

        return grad_q, grad_k, None, None


class UniversalDFAGruPolicy(OffsideDFAGruPolicy):
    """
    v3 Universal Multi-Map Boosts-Only DFA Policy with a geometry-driven Zone Pointer Head.
    Produces exact 63-action logits where:
      - Actions 1..16 (Place Dart) and 18..21 (Place Ace) are scored purely via dot-product
        attention between the GRU tactical query and each candidate zone's 10-dim geometric
        descriptor (permutation-invariant across ANY BTDB1 map!).
      - All 43 non-placement actions (Noop, Farm, Upgrades, Sells, Boosts, Spikes, Abilities,
        23 Sends, ToggleTarget) come from the standard actor projection.
    """

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        hidden: int = 768,
        gru_dim: int = 512,
        ptr_dim: int = 128,
    ):
        super().__init__(obs_dim, num_actions, hidden=hidden, gru_dim=gru_dim)
        self.ptr_dim = ptr_dim
        self.ptr_scale = ptr_dim ** -0.5
        self.zone_key = nn.Sequential(
            nn.Linear(V3_ZONE_FEAT_DIM, ptr_dim),
            nn.LayerNorm(ptr_dim),
            nn.GELU(),
            nn.Linear(ptr_dim, ptr_dim),
        )
        self.zone_query = nn.Linear(gru_dim, ptr_dim)
        self.zone_type_bias = nn.Parameter(torch.zeros(2))  # [dart_bias, ace_bias]
        self.ptr_gain = nn.Parameter(torch.tensor(0.25))
        # Non-persistent rollout caches (plain Python attrs -> zero impact on state_dict!)
        self._cached_k_table: torch.Tensor | None = None
        self._cached_k_flat: torch.Tensor | None = None
        self._cached_zone_bias: torch.Tensor | None = None
        self._cached_head_w: torch.Tensor | None = None
        self._cached_head_b: torch.Tensor | None = None

        for m in (self.zone_key[0], self.zone_key[3], self.zone_query):
            nn.init.orthogonal_(m.weight, gain=0.5)
            nn.init.zeros_(m.bias)

    def apply_balanced_init(self) -> None:
        """
        Pure-RL balanced action-category prior (only for from-scratch training):
          - Equalizes 16 Dart zones & 4 Ace zones 1:1 with single-logit PlaceFarm,
          - Sets Noop prior bias=+2.5 (~1 action/s instead of 4/s) so early random exploration
            naturally lets cash float past $1,100 to discover Farms / Juggernauts / Aces,
          - Sets ptr_gain=0.5 for healthy initial geometric differentiation.
        """
        with torch.no_grad():
            self.zone_type_bias.data[0] = -math.log(16.0)
            self.zone_type_bias.data[1] = -math.log(4.0)
            self.actor.bias.data[0] = 2.5
            self.ptr_gain.data.fill_(0.5)

    def _encode_zone_table(self, z_table: torch.Tensor, work_dt: torch.dtype) -> torch.Tensor:
        zk = self.zone_key
        z_in = z_table if z_table.dtype == work_dt else z_table.to(work_dt)
        zk0_w = zk[0].weight if zk[0].weight.dtype == work_dt else zk[0].weight.to(work_dt)
        zk0_b = zk[0].bias if zk[0].bias.dtype == work_dt else zk[0].bias.to(work_dt)
        zk1_w = zk[1].weight if zk[1].weight.dtype == work_dt else zk[1].weight.to(work_dt)
        zk1_b = zk[1].bias if zk[1].bias.dtype == work_dt else zk[1].bias.to(work_dt)
        zk3_w = zk[3].weight if zk[3].weight.dtype == work_dt else zk[3].weight.to(work_dt)
        zk3_b = zk[3].bias if zk[3].bias.dtype == work_dt else zk[3].bias.to(work_dt)
        k = F.linear(z_in, zk0_w, zk0_b)
        k = F.layer_norm(k, (self.ptr_dim,), zk1_w, zk1_b, zk[1].eps)
        k = F.gelu(k)
        k = F.linear(k, zk3_w, zk3_b)
        return F.layer_norm(k, (self.ptr_dim,), eps=1e-5)

    @torch.no_grad()
    def refresh_zone_key_cache(self, map_zone_table: torch.Tensor | None):
        """Recompute L2-resident `(M_maps, 20, ptr_dim)` scaled zone keys & fused `(192, gru_dim)` head IN-PLACE (CUDA Graph address-safe!)."""
        if map_zone_table is None:
            self._cached_k_table = None
            self._cached_k_flat = None
            self._cached_zone_bias = None
            self._cached_head_w = None
            self._cached_head_b = None
            return
        dt = self.actor.weight.dtype
        gain = self.ptr_gain if self.ptr_gain.dtype == dt else self.ptr_gain.to(dt)
        scale = self.ptr_scale * gain.clamp(0.05, 3.0)
        k_new = self._encode_zone_table(map_zone_table, dt) * scale
        if (
            self._cached_k_table is None
            or self._cached_k_table.shape != k_new.shape
            or self._cached_k_table.dtype != k_new.dtype
            or self._cached_k_table.device != k_new.device
        ):
            self._cached_k_table = k_new.contiguous()
            self._cached_k_flat = self._cached_k_table.view(-1, self.ptr_dim)
        else:
            self._cached_k_table.copy_(k_new)

        bias = self.zone_type_bias if self.zone_type_bias.dtype == dt else self.zone_type_bias.to(dt)
        zb_new = torch.cat((bias[0].expand(16), bias[1].expand(4)), dim=0)
        if (
            self._cached_zone_bias is None
            or self._cached_zone_bias.dtype != dt
            or self._cached_zone_bias.device != k_new.device
        ):
            self._cached_zone_bias = zb_new.contiguous()
        else:
            self._cached_zone_bias.copy_(zb_new)

        hw_new = torch.cat((self.actor.weight, self.zone_query.weight, self.critic.weight), dim=0)
        hb_new = torch.cat((self.actor.bias, self.zone_query.bias, self.critic.bias), dim=0)
        if hw_new.dtype != dt:
            hw_new = hw_new.to(dt)
            hb_new = hb_new.to(dt)
        if (
            self._cached_head_w is None
            or self._cached_head_w.shape != hw_new.shape
            or self._cached_head_w.dtype != dt
            or self._cached_head_w.device != hw_new.device
        ):
            self._cached_head_w = hw_new.contiguous()
            self._cached_head_b = hb_new.contiguous()
        else:
            self._cached_head_w.copy_(hw_new)
            self._cached_head_b.copy_(hb_new)

    def _pointer_logits(
        self,
        h: torch.Tensor,
        obs: torch.Tensor,
        dt: torch.dtype | None = None,
        map_ids: torch.Tensor | None = None,
        map_zone_table: torch.Tensor | None = None,
    ):
        lead = obs.shape[:-1]
        work_dt = h.dtype if dt is None else dt
        h_in = h if h.dtype == work_dt else h.to(work_dt)
        h_flat = h_in.reshape(-1, self.gru_dim)
        bias = self.zone_type_bias if self.zone_type_bias.dtype == work_dt else self.zone_type_bias.to(work_dt)
        gain = self.ptr_gain if self.ptr_gain.dtype == work_dt else self.ptr_gain.to(work_dt)

        # Ultra-fast Map-Table path (rollout inference with cached K_table OR PPO training with differentiable K_table)
        if map_ids is not None:
            map_flat = map_ids.reshape(-1)
            zq_w = self.zone_query.weight if self.zone_query.weight.dtype == work_dt else self.zone_query.weight.to(work_dt)
            zq_b = self.zone_query.bias if self.zone_query.bias.dtype == work_dt else self.zone_query.bias.to(work_dt)
            q = F.layer_norm(F.linear(h_flat, zq_w, zq_b), (self.ptr_dim,), eps=1e-5)

            if (not torch.is_grad_enabled()) and self._cached_k_table is not None:
                k_tab = self._cached_k_table if self._cached_k_table.dtype == work_dt else self._cached_k_table.to(work_dt)
                M = k_tab.shape[0]
                if M <= V3_TABLE_MM_MAX_MAPS:
                    k_flat = self._cached_k_flat if k_tab.data_ptr() == self._cached_k_table.data_ptr() else k_tab.reshape(M * V3_ZONE_COUNT, self.ptr_dim)
                    scores = F.linear(q, k_flat).view(q.shape[0], M, V3_ZONE_COUNT)
                    idx = map_flat.view(-1, 1, 1).expand(-1, 1, V3_ZONE_COUNT)
                    raw_ptr = scores.gather(1, idx).squeeze(1)
                else:
                    k_s = k_tab.index_select(0, map_flat)
                    raw_ptr = torch.bmm(k_s, q.unsqueeze(-1)).squeeze(-1)
                # `_cached_k_table` already has `ptr_scale * gain.clamp(0.05, 3.0)` baked in!
                if self._cached_zone_bias is not None and self._cached_zone_bias.dtype == work_dt:
                    ptr = (raw_ptr + self._cached_zone_bias).reshape(*lead, V3_ZONE_COUNT)
                    return ptr[..., :16], ptr[..., 16:20]
                ptr = raw_ptr.reshape(*lead, V3_ZONE_COUNT)
                return ptr[..., :16] + bias[0], ptr[..., 16:20] + bias[1]

            if map_zone_table is not None:
                k_tab = self._encode_zone_table(map_zone_table, work_dt)
                raw_ptr = _TablePointerDot.apply(q, k_tab, map_flat, V3_TABLE_PTR_CHUNK_TOK)
                ptr = (raw_ptr * (self.ptr_scale * gain.clamp(0.05, 3.0))).reshape(*lead, V3_ZONE_COUNT)
                return ptr[..., :16] + bias[0], ptr[..., 16:20] + bias[1]

        # Generic obs-driven fallback (standalone eval scripts, live bridge, unknown maps)
        obs_flat = obs.reshape(-1, obs.shape[-1])
        zk = self.zone_key
        n_tok = h_flat.shape[0]

        if torch.is_grad_enabled() and n_tok > V3_PTR_CHUNK_TOK:
            ptr = _ChunkedPointerLogits.apply(
                h_flat,
                obs_flat,
                zk[0].weight,
                zk[0].bias,
                zk[1].weight,
                zk[1].bias,
                zk[3].weight,
                zk[3].bias,
                self.zone_query.weight,
                self.zone_query.bias,
                self.ptr_gain,
                zk[1].eps,
                self.ptr_dim,
                self.ptr_scale,
                V3_PTR_CHUNK_TOK,
            ).reshape(*lead, V3_ZONE_COUNT)
        else:
            zk0_w = zk[0].weight if zk[0].weight.dtype == work_dt else zk[0].weight.to(work_dt)
            zk0_b = zk[0].bias if zk[0].bias.dtype == work_dt else zk[0].bias.to(work_dt)
            zk1_w = zk[1].weight if zk[1].weight.dtype == work_dt else zk[1].weight.to(work_dt)
            zk1_b = zk[1].bias if zk[1].bias.dtype == work_dt else zk[1].bias.to(work_dt)
            zk3_w = zk[3].weight if zk[3].weight.dtype == work_dt else zk[3].weight.to(work_dt)
            zk3_b = zk[3].bias if zk[3].bias.dtype == work_dt else zk[3].bias.to(work_dt)
            zq_w = self.zone_query.weight if self.zone_query.weight.dtype == work_dt else self.zone_query.weight.to(work_dt)
            zq_b = self.zone_query.bias if self.zone_query.bias.dtype == work_dt else self.zone_query.bias.to(work_dt)
            ptr = _pointer_slice_core(
                h_flat,
                obs_flat,
                zk0_w, zk0_b, zk1_w, zk1_b, zk3_w, zk3_b, zq_w, zq_b,
                gain, zk[1].eps, self.ptr_dim, self.ptr_scale,
            ).reshape(*lead, V3_ZONE_COUNT)

        dart_l = ptr[..., :16] + bias[0]
        ace_l = ptr[..., 16:20] + bias[1]
        return dart_l, ace_l

    def compute_logits(
        self,
        h: torch.Tensor,
        obs: torch.Tensor,
        map_ids: torch.Tensor | None = None,
        map_zone_table: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Ultra-fast Rollout inference path: ONE aligned (192, gru_dim) GEMM + pre-scaled L2 zone keys!
        if (
            (not torch.is_grad_enabled())
            and map_ids is not None
            and self._cached_head_w is not None
            and self._cached_k_table is not None
            and h.dtype == self._cached_head_w.dtype
        ):
            lead = obs.shape[:-1]
            h_flat = h.reshape(-1, self.gru_dim)
            map_flat = map_ids.reshape(-1)
            head_out = F.linear(h_flat, self._cached_head_w, self._cached_head_b)
            n_act = self.actor.out_features
            base = head_out[:, :n_act]
            q = F.layer_norm(head_out[:, n_act : n_act + self.ptr_dim], (self.ptr_dim,), eps=1e-5)
            M = self._cached_k_table.shape[0]
            if M <= V3_TABLE_MM_MAX_MAPS:
                scores = F.linear(q, self._cached_k_flat).view(q.shape[0], M, V3_ZONE_COUNT)
                idx = map_flat.view(-1, 1, 1).expand(-1, 1, V3_ZONE_COUNT)
                ptr = scores.gather(1, idx).squeeze(1) + self._cached_zone_bias
            else:
                k_s = self._cached_k_table.index_select(0, map_flat)
                ptr = torch.bmm(k_s, q.unsqueeze(-1)).squeeze(-1) + self._cached_zone_bias
            out = torch.cat((base[:, :1], ptr[:, :16], base[:, 17:18], ptr[:, 16:20], base[:, 22:]), dim=-1)
            return out.reshape(*lead, n_act)
        base = self.actor(h)
        dart_l, ace_l = self._pointer_logits(h, obs, dt=None, map_ids=map_ids, map_zone_table=map_zone_table)
        return torch.cat((base[..., :1], dart_l, base[..., 17:18], ace_l, base[..., 22:]), dim=-1)

    def compute_logits_cast(
        self,
        h: torch.Tensor,
        obs: torch.Tensor,
        dt: torch.dtype,
        map_ids: torch.Tensor | None = None,
        map_zone_table: torch.Tensor | None = None,
    ) -> torch.Tensor:
        base = F.linear(h, self.actor.weight.to(dt), self.actor.bias.to(dt))
        dart_l, ace_l = self._pointer_logits(h, obs, dt=dt, map_ids=map_ids, map_zone_table=map_zone_table)
        return torch.cat((base[..., :1], dart_l, base[..., 17:18], ace_l, base[..., 22:]), dim=-1)

    def compute_head_packed_cast(
        self,
        h_flat: torch.Tensor,
        obs_flat: torch.Tensor,
        dt: torch.dtype,
        map_ids_flat: torch.Tensor | None = None,
        map_zone_table: torch.Tensor | None = None,
    ):
        """
        Fused 64-aligned `(63+128+1 = 192, gru_dim)` projection for actor + zone_query + critic (2.7x faster
        than 3 separate linears, zero checkpoint format changes!).
        Returns `(base_logits, dart_l, ace_l, values_f)`.
        """
        w_head = torch.cat((self.actor.weight, self.zone_query.weight, self.critic.weight), dim=0).to(dt)
        b_head = torch.cat((self.actor.bias, self.zone_query.bias, self.critic.bias), dim=0).to(dt)
        head_out = F.linear(h_flat, w_head, b_head)
        n_act = self.actor.out_features
        base, q_raw, val_bf = head_out.split((n_act, self.ptr_dim, 1), dim=-1)
        values_f = val_bf.squeeze(-1).float()

        bias = self.zone_type_bias.to(dt)
        gain = self.ptr_gain.to(dt)
        if map_ids_flat is not None and map_zone_table is not None:
            q = F.layer_norm(q_raw, (self.ptr_dim,), eps=1e-5)
            k_tab = self._encode_zone_table(map_zone_table, dt)
            raw_ptr = _TablePointerDot.apply(q, k_tab, map_ids_flat, V3_TABLE_PTR_CHUNK_TOK)
            ptr = raw_ptr * (self.ptr_scale * gain.clamp(0.05, 3.0))
            return base, ptr[:, :16] + bias[0], ptr[:, 16:20] + bias[1], values_f

        dart_l, ace_l = self._pointer_logits(h_flat, obs_flat, dt=dt, map_ids=map_ids_flat, map_zone_table=map_zone_table)
        return base, dart_l, ace_l, values_f


def build_policy(
    obs_dim: int,
    num_actions: int,
    hidden: int = 768,
    gru_dim: int = 512,
    use_v3: bool = False,
) -> OffsideDFAGruPolicy:
    if use_v3 or obs_dim >= V3_OBS_DIM:
        return UniversalDFAGruPolicy(obs_dim, num_actions, hidden=hidden, gru_dim=gru_dim)
    return OffsideDFAGruPolicy(obs_dim, num_actions, hidden=hidden, gru_dim=gru_dim)


def _resolve_map_paths(maps_arg: str) -> list[str] | None:
    if not maps_arg:
        return None
    out: list[str] = []
    for raw in maps_arg.split(","):
        tok = raw.strip()
        if not tok:
            continue
        p = Path(tok)
        if p.is_dir():
            out.extend(str(f) for f in sorted(p.glob("*.toml")))
        elif p.exists():
            out.append(str(p))
        else:
            cand = Path("data/maps") / (tok if tok.endswith(".toml") else f"{tok}.toml")
            if cand.exists():
                out.append(str(cand))
            else:
                raise FileNotFoundError(f"Map config not found: {tok}")
    return out or None


class _PackedH2DBuffer:
    """Single contiguous pinned CPU <-> GPU byte buffer for 1-memcpy step H2D."""

    def __init__(
        self,
        n_envs: int,
        n_ext: int,
        obs_dim: int,
        num_actions: int,
        use_bf16_env: bool,
        pin: bool,
        device: torch.device,
        track_map_ids: bool = False,
    ):
        self.n_envs = n_envs
        self.n_ext = n_ext
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.use_bf16_env = use_bf16_env
        self.track_map_ids = track_map_ids
        # Fast compact P1 swap for BOTH v2 (28 globals) AND v3 (28 globals + 20 zone occ flags = 48)!
        self.p1_compact_v2 = use_bf16_env and (obs_dim == V2_OBS_DIM)
        self.p1_compact_v3 = use_bf16_env and (obs_dim == V3_OBS_DIM) and hasattr(btdb_env, "V3_P1_COMPACT_DIM")
        self.p1_compact_global = self.p1_compact_v2 or self.p1_compact_v3

        def align16(x: int) -> int:
            return (x + 15) & ~15

        obs_elem_bytes = 2 if use_bf16_env else 4
        if self.p1_compact_v2:
            p1_cols = OBS_GLOBAL_DIM
        elif self.p1_compact_v3:
            p1_cols = V3_P1_COMPACT_DIM
        else:
            p1_cols = obs_dim

        off = 0
        o0_off, o0_sz = off, n_envs * obs_dim * obs_elem_bytes
        off = align16(off + o0_sz)
        m0_off, m0_sz = off, n_envs * num_actions
        off = align16(off + m0_sz)
        dn_off, dn_sz = off, n_envs * 4
        off = align16(off + dn_sz)
        if track_map_ids:
            mid_off, mid_sz = off, n_envs * 8
            off = align16(off + mid_sz)
        else:
            mid_off = mid_sz = 0
        if n_ext > 0:
            o1_off, o1_sz = off, n_ext * p1_cols * obs_elem_bytes
            off = align16(off + o1_sz)
            m1_off, m1_sz = off, n_ext * num_actions
            off = align16(off + m1_sz)
        else:
            o1_off = o1_sz = m1_off = m1_sz = 0

        self.h_pack = torch.zeros((off,), dtype=torch.uint8, pin_memory=pin)
        self.d_pack = torch.zeros((off,), dtype=torch.uint8, device=device)

        obs_torch_dt = torch.bfloat16 if use_bf16_env else torch.float32
        obs_np_dt = torch.uint16 if use_bf16_env else torch.float32

        self.h_o0 = self.h_pack[o0_off : o0_off + o0_sz].view(obs_np_dt).view(n_envs, obs_dim)
        self.d_o0 = self.d_pack[o0_off : o0_off + o0_sz].view(obs_torch_dt).view(n_envs, obs_dim)
        self.np_o0 = self.h_o0.numpy()

        self.h_m0 = self.h_pack[m0_off : m0_off + m0_sz].view(torch.bool).view(n_envs, num_actions)
        self.d_m0 = self.d_pack[m0_off : m0_off + m0_sz].view(torch.bool).view(n_envs, num_actions)
        self.np_m0 = self.h_m0.numpy()
        self.d_m0.fill_(True)

        self.h_done = self.h_pack[dn_off : dn_off + dn_sz].view(torch.float32).view(n_envs)
        self.d_done = self.d_pack[dn_off : dn_off + dn_sz].view(torch.float32).view(n_envs)
        self.np_done = self.h_done.numpy()

        if track_map_ids:
            self.h_map_ids = self.h_pack[mid_off : mid_off + mid_sz].view(torch.int64).view(n_envs)
            self.d_map_ids = self.d_pack[mid_off : mid_off + mid_sz].view(torch.int64).view(n_envs)
            self.np_map_ids = self.h_map_ids.numpy()
        else:
            self.h_map_ids = self.d_map_ids = self.np_map_ids = None

        if n_ext > 0:
            self.h_o1 = self.h_pack[o1_off : o1_off + o1_sz].view(obs_np_dt).view(n_ext, p1_cols)
            self.d_o1 = self.d_pack[o1_off : o1_off + o1_sz].view(obs_torch_dt).view(n_ext, p1_cols)
            self.np_o1 = self.h_o1.numpy()

            self.h_m1 = self.h_pack[m1_off : m1_off + m1_sz].view(torch.bool).view(n_ext, num_actions)
            self.d_m1 = self.d_pack[m1_off : m1_off + m1_sz].view(torch.bool).view(n_ext, num_actions)
            self.np_m1 = self.h_m1.numpy()
            self.d_m1.fill_(True)
        else:
            self.h_o1 = self.d_o1 = self.np_o1 = None
            self.h_m1 = self.d_m1 = self.np_m1 = None

        # Rewards, rounds, winners stay on CPU during rollout (rew copied once before GAE)
        self.np_r0 = np.zeros((n_envs,), dtype=np.float32)
        self.np_rounds = np.zeros((n_envs,), dtype=np.int32)
        self.np_winners = np.zeros((n_envs,), dtype=np.int32)

    def copy_h2d(self, non_blocking: bool = True):
        self.d_pack.copy_(self.h_pack, non_blocking=non_blocking)


class _CUDARolloutGraph:
    """
    Captures P0 (+ optional P1) rollout inference, P1 obs reconstruction, action packing,
    and rollout buffer writes into ONE single CUDA Graph launch!
    """

    def __init__(
        self,
        pol_inf: OffsideDFAGruPolicy,
        opp_inf: OffsideDFAGruPolicy | None,
        pack: _PackedH2DBuffer,
        hx0: torch.Tensor,          # (1, L_h, G) inf_dt
        hx1: torch.Tensor | None,   # (1, n_opp, G_opp) inf_dt
        ext_idx_t: torch.Tensor | None,
        swap_cols_t: torch.Tensor | None,
        step_idx: torch.Tensor,     # (1,) int64
        buf_obs_h: torch.Tensor,    # (T, L_h, obs_dim) bf16 or fp32
        buf_mask_h: torch.Tensor,   # (T, L_h, num_actions) bool
        buf_prev_done_h: torch.Tensor,  # (T, L_h) fp32
        buf_act_h: torch.Tensor,    # (T, L_h) int64
        buf_logp_h: torch.Tensor,   # (T, L_h) fp32
        buf_val_h: torch.Tensor,    # (T, L_h) fp32
        selfplay_fused: bool,
        n_sp: int = 0,
        sp_ext_pos_t: torch.Tensor | None = None,
        pfsp_ext_pos_t: torch.Tensor | None = None,
        sp_env_idx_t: torch.Tensor | None = None,
        pfsp_env_idx_t: torch.Tensor | None = None,
        sim2real_mask: torch.Tensor | None = None,
        sim2real_bloon_noise: float = 0.0,
        step_slot_table: torch.Tensor | None = None,
        buf_map_ids_h: torch.Tensor | None = None,
        bc_anchor_pol: OffsideDFAGruPolicy | None = None,
        hx_bc: torch.Tensor | None = None,
        buf_bc_logp_h: torch.Tensor | None = None,
        ban_early_ace_thresh: float = 0.0,
    ):
        n_p0 = pack.n_envs
        n_ext = pack.n_ext
        n_learn = n_p0 + n_sp
        n_pfsp = n_ext - n_sp
        device = pack.d_pack.device
        inf_dt = pol_inf.actor.weight.dtype
        use_map_ids = pack.d_map_ids is not None
        self.d_acts = torch.empty((n_p0 + n_ext,), dtype=torch.int64, device=device)
        self.opp_obs_buf = (
            torch.empty((n_ext, pack.obs_dim), dtype=inf_dt, device=device)
            if (n_ext > 0 and pack.p1_compact_global)
            else None
        )
        opp_obs_buf = self.opp_obs_buf
        # Static staging buffers between act graph (critical path to D2H) and store graph (overlapped with env.step!)
        self._h0 = torch.empty((n_learn, pol_inf.gru_dim), dtype=inf_dt, device=device)
        self._logits0 = torch.empty((n_learn, pack.num_actions), dtype=torch.float32, device=device)
        self._act_learn = torch.empty((n_learn,), dtype=torch.int64, device=device) if n_sp > 0 else None
        if n_sp > 0:
            self._obs_learn = torch.empty((n_learn, pack.obs_dim), dtype=inf_dt, device=device)
            self._mask_learn = torch.empty((n_learn, pack.num_actions), dtype=torch.bool, device=device)
            self._done_learn = torch.empty((n_learn,), dtype=torch.float32, device=device)
            self._map_learn = torch.empty((n_learn,), dtype=torch.int64, device=device) if use_map_ids else None
        else:
            self._obs_learn = (
                torch.empty((n_p0, pack.obs_dim), dtype=inf_dt, device=device)
                if sim2real_mask is not None
                else None
            )
            self._mask_learn = None
            self._done_learn = None
            self._map_learn = None
        obs_learn = self._obs_learn
        mask_learn = self._mask_learn
        done_learn = self._done_learn
        map_learn = self._map_learn
        act_learn_buf = self._act_learn

        def _reconstruct_obs1(obs0_cast: torch.Tensor) -> torch.Tensor:
            if pack.p1_compact_global:
                d_o1_c = pack.d_o1 if pack.d_o1.dtype == inf_dt else pack.d_o1.to(inf_dt)
                opp_obs_buf[:, :OBS_GLOBAL_DIM].copy_(d_o1_c[:, :OBS_GLOBAL_DIM])
                p0_ext = obs0_cast if n_ext == n_p0 else obs0_cast.index_select(0, ext_idx_t)
                torch.index_select(p0_ext, 1, swap_cols_t, out=opp_obs_buf[:, OBS_GLOBAL_DIM:])
                if pack.p1_compact_v3:
                    opp_obs_buf[:, V3_ZONE_START + 9 : V3_ZONE_START + V3_ZONES_DIM : V3_ZONE_FEAT_DIM].copy_(
                        d_o1_c[:, OBS_GLOBAL_DIM:]
                    )
                return opp_obs_buf
            return pack.d_o1 if pack.d_o1.dtype == inf_dt else pack.d_o1.to(inf_dt)

        def _act_body():
            obs0_cast = pack.d_o0 if pack.d_o0.dtype == inf_dt else pack.d_o0.to(inf_dt)
            if n_sp > 0:
                # Dual-player on-policy self-play (mode=0 Pure OR mode=4/10 Hybrid Mixed League!):
                # P0[0..n_p0] + P1[sp_ext_pos_t] run in ONE fused pol_inf forward pass!
                obs1_in = _reconstruct_obs1(obs0_cast)

                obs_learn[:n_p0].copy_(obs0_cast)
                torch.index_select(obs1_in, 0, sp_ext_pos_t, out=obs_learn[n_p0:])
                if sim2real_mask is not None:
                    obs_learn.mul_(sim2real_mask)
                    if sim2real_bloon_noise > 0.0:
                        j = torch.empty((n_learn, 192), dtype=inf_dt, device=device).uniform_(
                            1.0 - sim2real_bloon_noise, 1.0 + sim2real_bloon_noise
                        )
                        obs_learn[:, 28:220].mul_(j)
                mask_learn[:n_p0].copy_(pack.d_m0)
                torch.index_select(pack.d_m1, 0, sp_ext_pos_t, out=mask_learn[n_p0:])
                done_learn[:n_p0].copy_(pack.d_done)
                torch.index_select(pack.d_done, 0, sp_env_idx_t, out=done_learn[n_p0:])
                if use_map_ids:
                    map_learn[:n_p0].copy_(pack.d_map_ids)
                    torch.index_select(pack.d_map_ids, 0, sp_env_idx_t, out=map_learn[n_p0:])

                act_learn, h0, logits0, next_hx0 = pol_inf.act_step_inf(
                    obs_learn, mask_learn, hx0, done_learn, map_ids=map_learn
                )
                hx0.copy_(next_hx0)
                act_learn_buf.copy_(act_learn)
                self.d_acts[:n_p0].copy_(act_learn[:n_p0])
                self.d_acts[n_p0:].index_copy_(0, sp_ext_pos_t, act_learn[n_p0:])
                if n_pfsp > 0:
                    obs_pfsp = obs1_in.index_select(0, pfsp_ext_pos_t)
                    if sim2real_mask is not None:
                        obs_pfsp.mul_(sim2real_mask)
                        if sim2real_bloon_noise > 0.0:
                            j_pfsp = torch.empty((n_pfsp, 192), dtype=inf_dt, device=device).uniform_(
                                1.0 - sim2real_bloon_noise, 1.0 + sim2real_bloon_noise
                            )
                            obs_pfsp[:, 28:220].mul_(j_pfsp)
                    mask_pfsp = pack.d_m1.index_select(0, pfsp_ext_pos_t)
                    done_pfsp = pack.d_done.index_select(0, pfsp_env_idx_t)
                    map_pfsp = pack.d_map_ids.index_select(0, pfsp_env_idx_t) if use_map_ids else None
                    act_pfsp, next_hx1 = opp_inf.act_only_step_inf(
                        obs_pfsp, mask_pfsp, hx1, done_pfsp, map_ids=map_pfsp
                    )
                    hx1.copy_(next_hx1)
                    self.d_acts[n_p0:].index_copy_(0, pfsp_ext_pos_t, act_pfsp)
            elif n_ext > 0:
                obs1_in = _reconstruct_obs1(obs0_cast)
                done1 = pack.d_done if n_ext == n_p0 else pack.d_done.index_select(0, ext_idx_t)
                map1 = (
                    (pack.d_map_ids if n_ext == n_p0 else pack.d_map_ids.index_select(0, ext_idx_t))
                    if use_map_ids
                    else None
                )

                if sim2real_mask is not None:
                    obs_learn.copy_(obs0_cast)
                    obs_learn.mul_(sim2real_mask)
                    if sim2real_bloon_noise > 0.0:
                        j = torch.empty((n_p0, 192), dtype=inf_dt, device=device).uniform_(
                            1.0 - sim2real_bloon_noise, 1.0 + sim2real_bloon_noise
                        )
                        obs_learn[:, 28:220].mul_(j)
                    obs0_in = obs_learn
                    if pack.p1_compact_global:
                        obs1_in.mul_(sim2real_mask)
                    else:
                        obs1_in = obs1_in * sim2real_mask
                    if sim2real_bloon_noise > 0.0:
                        j1 = torch.empty((n_ext, 192), dtype=inf_dt, device=device).uniform_(
                            1.0 - sim2real_bloon_noise, 1.0 + sim2real_bloon_noise
                        )
                        obs1_in[:, 28:220].mul_(j1)
                else:
                    obs0_in = obs0_cast

                if selfplay_fused:
                    acts_both, h0, logits0, next_hx0, next_hx1 = pol_inf.act_selfplay_fused_inf(
                        obs0_in, pack.d_m0, hx0, pack.d_done,
                        obs1_in, pack.d_m1, hx1, done1,
                        map_ids0=pack.d_map_ids,
                        map_ids1=map1,
                    )
                    hx0.copy_(next_hx0)
                    hx1.copy_(next_hx1)
                    self.d_acts.copy_(acts_both)
                else:
                    if ban_early_ace_thresh > 0.0:
                        pack.d_m0[:, 18:22].masked_fill_(obs0_in[:, 0:1] < ban_early_ace_thresh, False)
                    act0, h0, logits0, next_hx0 = pol_inf.act_step_inf(
                        obs0_in, pack.d_m0, hx0, pack.d_done, map_ids=pack.d_map_ids
                    )
                    hx0.copy_(next_hx0)
                    act1, next_hx1 = opp_inf.act_only_step_inf(
                        obs1_in, pack.d_m1, hx1, done1, map_ids=map1
                    )
                    hx1.copy_(next_hx1)
                    self.d_acts[:n_p0].copy_(act0)
                    self.d_acts[n_p0:].copy_(act1)
            else:
                if sim2real_mask is not None:
                    obs_learn.copy_(obs0_cast)
                    obs_learn.mul_(sim2real_mask)
                    if sim2real_bloon_noise > 0.0:
                        j = torch.empty((n_p0, 192), dtype=inf_dt, device=device).uniform_(
                            1.0 - sim2real_bloon_noise, 1.0 + sim2real_bloon_noise
                        )
                        obs_learn[:, 28:220].mul_(j)
                    obs0_in = obs_learn
                else:
                    obs0_in = obs0_cast
                act0, h0, logits0, next_hx0 = pol_inf.act_step_inf(
                    obs0_in, pack.d_m0, hx0, pack.d_done, map_ids=pack.d_map_ids
                )
                hx0.copy_(next_hx0)
                self.d_acts.copy_(act0)

            self._h0.copy_(h0)
            self._logits0.copy_(logits0)

        def _store_body():
            # Runs on GPU AFTER d2h_event.record(), 100% overlapped with CPU env.step_into!
            if n_sp > 0:
                act_s = act_learn_buf
                obs_store = obs_learn if buf_obs_h.dtype == obs_learn.dtype else obs_learn.to(buf_obs_h.dtype)
                mask_store = mask_learn
                done_store = done_learn
                map_store = map_learn
            else:
                act_s = self.d_acts[:n_p0]
                src_obs = obs_learn if obs_learn is not None else pack.d_o0
                obs_store = src_obs if buf_obs_h.dtype == src_obs.dtype else src_obs.to(buf_obs_h.dtype)
                mask_store = pack.d_m0
                done_store = pack.d_done
                map_store = pack.d_map_ids
            val_s = pol_inf.critic(self._h0).squeeze(-1).float()
            logp_s = F.log_softmax(self._logits0, dim=-1).gather(-1, act_s.unsqueeze(-1)).squeeze(-1)
            dst_idx = step_slot_table.index_select(0, step_idx) if step_slot_table is not None else step_idx
            buf_obs_h.index_copy_(0, dst_idx, obs_store.unsqueeze(0))
            buf_mask_h.index_copy_(0, dst_idx, mask_store.unsqueeze(0))
            buf_prev_done_h.index_copy_(0, dst_idx, done_store.unsqueeze(0))
            buf_act_h.index_copy_(0, dst_idx, act_s.unsqueeze(0))
            buf_logp_h.index_copy_(0, dst_idx, logp_s.unsqueeze(0))
            if buf_map_ids_h is not None and map_store is not None:
                buf_map_ids_h.index_copy_(0, dst_idx, map_store.unsqueeze(0))
            if bc_anchor_pol is not None and hx_bc is not None and buf_bc_logp_h is not None:
                bc_lp_s, next_hx_bc = bc_anchor_pol.logp_step_inf(
                    obs_store, mask_store, hx_bc, done_store, map_ids=map_store
                )
                hx_bc.copy_(next_hx_bc)
                buf_bc_logp_h.index_copy_(0, dst_idx, bc_lp_s.unsqueeze(0))
            buf_val_h.index_copy_(0, step_idx, val_s.unsqueeze(0))
            step_idx.add_(1)

        saved_hx0 = hx0.clone()
        saved_hx1 = hx1.clone() if hx1 is not None else None
        saved_hx_bc = hx_bc.clone() if hx_bc is not None else None
        saved_step = step_idx.clone()

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(3):
                step_idx.zero_()
                _act_body()
                _store_body()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.empty_cache()

        step_idx.zero_()
        self.act_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.act_graph), torch.no_grad():
            _act_body()

        self.store_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.store_graph, pool=self.act_graph.pool()), torch.no_grad():
            _store_body()

        hx0.copy_(saved_hx0)
        if hx1 is not None:
            hx1.copy_(saved_hx1)
        if hx_bc is not None:
            hx_bc.copy_(saved_hx_bc)
        step_idx.copy_(saved_step)

    def replay_act(self):
        self.act_graph.replay()

    def replay_store(self):
        self.store_graph.replay()

    def replay(self):
        self.act_graph.replay()
        self.store_graph.replay()


class _CUDAGAEAndReshapeGraph:
    """
    Captures bootstrap value_step + T-step GAE reverse scan + (T, N) -> (T_c, M) chunk layout
    into ONE single CUDA Graph launch (~0.5 ms total).
    """

    def __init__(
        self,
        pol_inf: OffsideDFAGruPolicy,
        packs: list[_PackedH2DBuffer],
        hx0_list: list[torch.Tensor],
        buf_obs: torch.Tensor,          # (T, H_halves, N_h, obs_dim)
        buf_mask: torch.Tensor,         # (T, H_halves, N_h, num_actions)
        buf_act: torch.Tensor,          # (T, H_halves, N_h)
        buf_logp: torch.Tensor,         # (T, H_halves, N_h)
        buf_prev_done: torch.Tensor,    # (T, H_halves, N_h)
        buf_rew: torch.Tensor,          # (T, H_halves, N_h)
        buf_val: torch.Tensor,          # (T, H_halves, N_h)
        buf_done: torch.Tensor,         # (T, H_halves, N_h)
        buf_chunk_hx: torch.Tensor,     # (C, H_halves, N_h, G)
        ppo_obs: torch.Tensor,          # (T_c, M, obs_dim)
        ppo_mask: torch.Tensor,         # (T_c, M, num_actions)
        ppo_act: torch.Tensor,          # (T_c, M)
        ppo_logp: torch.Tensor,         # (T_c, M)
        ppo_prev_done: torch.Tensor,    # (T_c, M)
        ppo_val: torch.Tensor,          # (T_c, M)
        ppo_ret: torch.Tensor,          # (T_c, M)
        ppo_adv: torch.Tensor,          # (T_c, M)
        ppo_hx: torch.Tensor,           # (1, M, G)
        gamma: float,
        gae_lambda: float,
        n_sp: int = 0,
        swap_cols_t: torch.Tensor | None = None,
        sp_ext_pos_t_list: list[torch.Tensor | None] | None = None,
        sp_env_idx_t_list: list[torch.Tensor | None] | None = None,
        sim2real_mask: torch.Tensor | None = None,
        buf_map_ids: torch.Tensor | None = None,
        ppo_map_ids: torch.Tensor | None = None,
        buf_is_chunked: bool = False,
        buf_bc_logp: torch.Tensor | None = None,
        ppo_bc_logp: torch.Tensor | None = None,
        ppo_rew: torch.Tensor | None = None,
        ppo_done: torch.Tensor | None = None,
        ppo_next_val: torch.Tensor | None = None,
    ):
        T, H_halves, L_h = buf_rew.shape
        N = H_halves * L_h
        T_c, M = ppo_act.shape
        C = T // T_c
        device = buf_rew.device
        inf_dt = pol_inf.actor.weight.dtype
        self._sp1_obs_bufs = (
            [torch.empty((n_sp, buf_obs.shape[-1]), dtype=inf_dt, device=device) for _ in range(H_halves)]
            if n_sp > 0
            else None
        )
        sp1_obs_bufs = self._sp1_obs_bufs

        def _to_chunks(x: torch.Tensor, dst: torch.Tensor, already_chunked: bool = False):
            if x.data_ptr() == dst.data_ptr():
                return
            if already_chunked:
                dst.copy_(x.view_as(dst))
            elif C == 1:
                dst.copy_(x.view(T, N, *x.shape[3:]))
            else:
                # Zero-allocation strided copy directly into dst (avoids 689 MB temp copy in CUDAGraph pool!)
                dst.view(T_c, C, N, *x.shape[3:]).copy_(x.view(C, T_c, N, *x.shape[3:]).transpose(0, 1))

        def _bootstrap_half(h: int) -> torch.Tensor:
            pack = packs[h]
            if n_sp == 0:
                o0_in = pack.d_o0 if sim2real_mask is None else (pack.d_o0 * sim2real_mask.to(pack.d_o0.dtype))
                return pol_inf.value_step(o0_in, hx0_list[h], pack.d_done)
            sp_ext_pos = sp_ext_pos_t_list[h]
            sp_env_idx = sp_env_idx_t_list[h]
            o0_c = pack.d_o0 if pack.d_o0.dtype == inf_dt else pack.d_o0.to(inf_dt)
            if pack.p1_compact_global:
                sb = sp1_obs_bufs[h]
                d_o1_sp = pack.d_o1.index_select(0, sp_ext_pos)
                d_o1_c = d_o1_sp if d_o1_sp.dtype == inf_dt else d_o1_sp.to(inf_dt)
                sb[:, :OBS_GLOBAL_DIM].copy_(d_o1_c[:, :OBS_GLOBAL_DIM])
                o0_sp = o0_c.index_select(0, sp_env_idx)
                torch.index_select(o0_sp, 1, swap_cols_t, out=sb[:, OBS_GLOBAL_DIM:])
                if pack.p1_compact_v3:
                    sb[:, V3_ZONE_START + 9 : V3_ZONE_START + V3_ZONES_DIM : V3_ZONE_FEAT_DIM].copy_(
                        d_o1_c[:, OBS_GLOBAL_DIM:]
                    )
                o1_c = sb
            else:
                d_o1_sp = pack.d_o1.index_select(0, sp_ext_pos)
                o1_c = d_o1_sp if d_o1_sp.dtype == inf_dt else d_o1_sp.to(inf_dt)
            o_learn = torch.cat((o0_c, o1_c), dim=0)
            if sim2real_mask is not None:
                o_learn = o_learn * sim2real_mask
            dn_learn = torch.cat((pack.d_done, pack.d_done.index_select(0, sp_env_idx)), dim=0)
            return pol_inf.value_step(o_learn, hx0_list[h], dn_learn)

        def _compute():
            if H_halves == 1:
                next_val = _bootstrap_half(0)
            else:
                nv_parts = [_bootstrap_half(h) for h in range(H_halves)]
                next_val = torch.cat(nv_parts, dim=0)

            rew_2d = buf_rew.view(T, N)
            val_2d = buf_val.view(T, N)
            done_2d = buf_done.view(T, N)
            adv = torch.empty_like(rew_2d)
            non_term = 1.0 - done_2d
            next_vals = torch.empty_like(val_2d)
            if T > 1:
                next_vals[:-1].copy_(val_2d[1:])
            next_vals[-1].copy_(next_val)
            deltas = rew_2d + gamma * next_vals * non_term - val_2d
            discounts = (gamma * gae_lambda) * non_term
            last_gae = torch.zeros((N,), dtype=torch.float32, device=device)
            for t in range(T - 1, -1, -1):
                last_gae = deltas[t] + discounts[t] * last_gae
                adv[t] = last_gae
            returns = adv + val_2d
            adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)

            _to_chunks(buf_obs, ppo_obs, already_chunked=buf_is_chunked)
            _to_chunks(buf_mask, ppo_mask, already_chunked=buf_is_chunked)
            _to_chunks(buf_act, ppo_act, already_chunked=buf_is_chunked)
            _to_chunks(buf_logp, ppo_logp, already_chunked=buf_is_chunked)
            _to_chunks(buf_prev_done, ppo_prev_done, already_chunked=buf_is_chunked)
            if buf_map_ids is not None and ppo_map_ids is not None:
                _to_chunks(buf_map_ids, ppo_map_ids, already_chunked=buf_is_chunked)
            if buf_bc_logp is not None and ppo_bc_logp is not None:
                _to_chunks(buf_bc_logp, ppo_bc_logp, already_chunked=buf_is_chunked)
            _to_chunks(buf_val, ppo_val)
            _to_chunks(returns.view(T, H_halves, L_h), ppo_ret)
            _to_chunks(adv_norm.view(T, H_halves, L_h), ppo_adv)
            if ppo_rew is not None:
                ppo_rew.copy_(rew_2d)
            if ppo_done is not None:
                ppo_done.copy_(done_2d)
            if ppo_next_val is not None:
                ppo_next_val.copy_(next_val)
            ppo_hx[0].copy_(buf_chunk_hx.view(M, -1))

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(3):
                _compute()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.empty_cache()

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.no_grad():
            _compute()

    def replay(self):
        self.graph.replay()


class _CUDAPPOGraph:
    """
    Captures an entire PPO minibatch update (gather + encoder + 1-call B+K shifted exact done-aware GRU
    + head + fp32 PPO loss + backward + clip_grad_norm_ + fused AdamW + GPU accumulators) into ONE CUDA Graph!
    Preserves exact initial policy weights & optimizer state across capture warmup.
    """

    def __init__(
        self,
        policy: OffsideDFAGruPolicy,
        policy_params: list[nn.Parameter],
        optimizer: torch.optim.Optimizer,
        ppo_obs: torch.Tensor,
        ppo_mask: torch.Tensor,
        ppo_act: torch.Tensor,
        ppo_logp: torch.Tensor,
        ppo_prev_done: torch.Tensor,
        ppo_val: torch.Tensor,
        ppo_ret: torch.Tensor,
        ppo_adv: torch.Tensor,
        ppo_hx: torch.Tensor,      # (1, M, G)
        mb_size: int,
        k_reset: int,
        clip_coef: float,
        clip_vloss: bool,
        vf_coef: float,
        ent_coef_t: torch.Tensor,
        pg_loss_acc: torch.Tensor,
        v_loss_acc: torch.Tensor,
        ent_acc: torch.Tensor,
        epoch_kl_acc: torch.Tensor,
        track_kl: bool,
        use_bf16: bool,
        ppo_map_ids: torch.Tensor | None = None,
        map_zone_table: torch.Tensor | None = None,
    ):
        T_c, M = ppo_act.shape
        device = ppo_act.device
        self.mb_size = mb_size
        self.k_reset = k_reset
        self.T_c = T_c

        # Single packed metadata tensor: [mb_idx (B), r_env_idx (K), r_pos (K)]
        self.d_meta = torch.empty((mb_size + 2 * k_reset,), dtype=torch.int64, device=device)
        self.d_meta[:mb_size].copy_(torch.arange(mb_size, dtype=torch.int64, device=device))
        self.d_meta[mb_size : mb_size + k_reset].copy_(torch.arange(k_reset, dtype=torch.int64, device=device))
        self.d_meta[mb_size + k_reset :].fill_(T_c)

        self.t_grid = torch.arange(T_c, dtype=torch.int64, device=device).unsqueeze(1)
        self.r_zero_hx = torch.zeros(
            (1, k_reset, policy.gru_dim),
            dtype=(torch.bfloat16 if use_bf16 else torch.float32),
            device=device,
        )
        t_grid = self.t_grid
        r_zero_hx = self.r_zero_hx

        # Save real weights & optimizer state on CPU before warmup/capture so VRAM stays minimal & resume state is untouched!
        saved_params = [p.detach().to("cpu", copy=True) for p in policy_params]
        had_opt_state = len(optimizer.state) > 0
        saved_opt_state = {}
        if had_opt_state:
            for p, st in optimizer.state.items():
                saved_opt_state[p] = {
                    k: (v.detach().to("cpu", copy=True) if torch.is_tensor(v) else v)
                    for k, v in st.items()
                }

        def _mb_step():
            optimizer.zero_grad(set_to_none=False)
            mb_idx = self.d_meta[:mb_size]
            r_env_idx = self.d_meta[mb_size : mb_size + k_reset]
            r_pos = self.d_meta[mb_size + k_reset :]

            obs = ppo_obs.index_select(1, mb_idx)
            mask = ppo_mask.index_select(1, mb_idx)
            act = ppo_act.index_select(1, mb_idx)
            done = ppo_prev_done.index_select(1, mb_idx)
            init_hx = ppo_hx.index_select(1, mb_idx)
            old_logp = ppo_logp.index_select(1, mb_idx)
            mb_adv = ppo_adv.index_select(1, mb_idx)
            mb_ret = ppo_ret.index_select(1, mb_idx)
            mb_map_ids = ppo_map_ids.index_select(1, mb_idx) if ppo_map_ids is not None else None

            if use_bf16:
                feats = policy.encode_cast(obs.reshape(T_c * mb_size, -1), torch.bfloat16).reshape(T_c, mb_size, -1)
                gru_out = _gru_batched_shifted_exact(
                    policy.gru, feats, done, init_hx, r_env_idx, r_pos, t_grid, r_zero_hx, use_bf16_weights=True
                )
                gdt = gru_out.dtype
                h_seq = F.layer_norm(
                    gru_out,
                    (policy.gru_dim,),
                    policy.head_norm.weight.to(gdt),
                    policy.head_norm.bias.to(gdt),
                    policy.head_norm.eps,
                )
                logits_f = (
                    policy.compute_logits_cast(
                        h_seq, obs, gdt, map_ids=mb_map_ids, map_zone_table=map_zone_table
                    )
                    .float()
                    .masked_fill(~mask, -1e9)
                )
                values_f = F.linear(h_seq, policy.critic.weight.to(gdt), policy.critic.bias.to(gdt)).squeeze(-1).float()
            else:
                obs_f = obs.float() if obs.dtype != torch.float32 else obs
                feats = policy.encoder(obs_f.reshape(T_c * mb_size, -1)).reshape(T_c, mb_size, -1)
                gru_out = _gru_batched_shifted_exact(
                    policy.gru, feats, done, init_hx, r_env_idx, r_pos, t_grid, r_zero_hx
                )
                h_seq = policy.head_norm(gru_out)
                logits_f = policy.compute_logits(
                    h_seq, obs_f, map_ids=mb_map_ids, map_zone_table=map_zone_table
                ).masked_fill(~mask, -1e9)
                values_f = policy.critic(h_seq).squeeze(-1)

            log_probs = F.log_softmax(logits_f, dim=-1)
            probs = log_probs.exp()
            ent = -(probs * log_probs).sum(dim=-1)
            new_logp = log_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1)

            log_ratio = (new_logp - old_logp).clamp(-20.0, 20.0)
            ratio = log_ratio.exp()
            pg1 = -mb_adv * ratio
            pg2 = -mb_adv * ratio.clamp(1.0 - clip_coef, 1.0 + clip_coef)
            pg_loss = torch.max(pg1, pg2).mean()
            if clip_vloss:
                mb_old_val = ppo_val.index_select(1, mb_idx)
                v_clipped = mb_old_val + (values_f - mb_old_val).clamp(-clip_coef, clip_coef)
                v_loss = 0.5 * torch.max((values_f - mb_ret) ** 2, (v_clipped - mb_ret) ** 2).mean()
            else:
                v_loss = 0.5 * ((values_f - mb_ret) ** 2).mean()
            ent_mean = ent.mean()

            loss = pg_loss + vf_coef * v_loss - ent_coef_t * ent_mean
            loss.backward()
            nn.utils.clip_grad_norm_(policy_params, 0.5)
            optimizer.step()

            pg_loss_acc.add_(pg_loss.detach())
            v_loss_acc.add_(v_loss.detach())
            ent_acc.add_(ent_mean.detach())
            if track_kl:
                epoch_kl_acc.add_(((ratio.detach() - 1.0) - log_ratio.detach()).mean())

        policy.train()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                _mb_step()
        torch.cuda.current_stream().wait_stream(s)
        # Flush default caching allocator pool BEFORE private CUDAGraph pool allocation (avoids 2x activation VRAM!)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            _mb_step()

        # Restore exact pre-capture weights, optimizer state, and accumulators IN-PLACE (keeps graph addresses valid!)
        with torch.no_grad():
            for p, sp in zip(policy_params, saved_params):
                p.copy_(sp)
                if p.grad is not None:
                    p.grad.zero_()
            if had_opt_state:
                for p, st in optimizer.state.items():
                    sst = saved_opt_state[p]
                    for k, v in st.items():
                        if torch.is_tensor(v):
                            v.copy_(sst[k])
            else:
                for st in optimizer.state.values():
                    for v in st.values():
                        if torch.is_tensor(v):
                            v.zero_()
            pg_loss_acc.zero_()
            v_loss_acc.zero_()
            ent_acc.zero_()
            epoch_kl_acc.zero_()
        del saved_params, saved_opt_state
        torch.cuda.empty_cache()

    def replay(self):
        self.graph.replay()


def _copy_state_inplace(dst_module: nn.Module, src_tensors: list[torch.Tensor], non_blocking: bool = True):
    """Copy state_dict tensors in-place (casting dtype automatically) so CUDA Graph parameter addresses stay valid."""
    with torch.no_grad():
        for dst_t, src_t in zip(dst_module.state_dict().values(), src_tensors):
            dst_t.copy_(src_t, non_blocking=non_blocking)


def _snapshot_cpu_tensors(module: nn.Module, pin: bool) -> list[torch.Tensor]:
    out = []
    with torch.no_grad():
        for t in module.state_dict().values():
            cpu_t = t.detach().to("cpu", copy=True)
            if pin:
                cpu_t = cpu_t.pin_memory()
            out.append(cpu_t)
    return out


def _snapshot_cpu_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    with torch.no_grad():
        return {k: v.detach().to("cpu", copy=True) for k, v in module.state_dict().items()}


def _snapshot_cpu_optimizer_dict(optimizer: torch.optim.Optimizer) -> dict:
    """CPU copy of optimizer state_dict with standard float lr & capturable=False for full checkpoint portability."""
    sd = optimizer.state_dict()
    cpu_state = {}
    for k, st in sd["state"].items():
        cpu_state[k] = {
            sk: (sv.detach().to("cpu", copy=True) if torch.is_tensor(sv) else sv)
            for sk, sv in st.items()
        }
    cpu_groups = []
    for pg in sd["param_groups"]:
        cpg = dict(pg)
        if torch.is_tensor(cpg.get("lr")):
            cpg["lr"] = float(cpg["lr"].detach().cpu().item())
        cpg["capturable"] = False
        cpu_groups.append(cpg)
    return {"state": cpu_state, "param_groups": cpu_groups}


def _compute_gae_eager(
    buf_rew: torch.Tensor,
    buf_val: torch.Tensor,
    buf_done: torch.Tensor,
    next_val: torch.Tensor,
    gamma: float,
    gae_lambda: float,
):
    T, N = buf_rew.shape
    adv = torch.empty_like(buf_rew)
    non_term = 1.0 - buf_done
    next_vals = torch.empty_like(buf_val)
    if T > 1:
        next_vals[:-1].copy_(buf_val[1:])
    next_vals[-1].copy_(next_val)
    deltas = buf_rew + gamma * next_vals * non_term - buf_val
    discounts = (gamma * gae_lambda) * non_term
    last_gae = torch.zeros(N, dtype=torch.float32, device=buf_rew.device)
    for t in range(T - 1, -1, -1):
        last_gae = deltas[t] + discounts[t] * last_gae
        adv[t] = last_gae
    returns = adv + buf_val
    adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)
    return returns, adv_norm


def _fill_shifted_reset_plan(
    done_mb_cpu: np.ndarray,  # (T_c, B) bool
    k_reset: int,
    out_r_env: np.ndarray,    # (K,) int64
    out_r_pos: np.ndarray,    # (K,) int64
) -> bool:
    """
    Populate exact reset slot plan for _CUDAPPOGraph.
    Returns True if valid for static shifted graph (<=1 reset per chunk and <=K reset chunks), False to use packed fallback.
    """
    T_c, B = done_mb_cpu.shape
    if T_c <= 1:
        out_r_env[:] = np.arange(k_reset, dtype=np.int64)
        out_r_pos.fill(T_c)
        return True
    mid = done_mb_cpu[1:]  # (T_c - 1, B)
    counts = mid.sum(axis=0)
    if int(counts.max()) > 1:
        return False
    resets = np.flatnonzero(counts)
    n_r = len(resets)
    if n_r > k_reset:
        return False
    if n_r > 0:
        out_r_env[:n_r] = resets
        out_r_pos[:n_r] = np.argmax(mid[:, resets], axis=0) + 1
    rem = k_reset - n_r
    if rem > 0:
        clean = np.flatnonzero(counts == 0)
        out_r_env[n_r:] = clean[:rem]
        out_r_pos[n_r:] = T_c
    return True


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_cuda = device.type == "cuda"
    use_bf16 = use_cuda and (not args.no_bf16) and torch.cuda.is_bf16_supported()
    if use_cuda:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(
        f"Training Recurrent GRU-PPO Offside DFA on {device} "
        f"({torch.cuda.get_device_name(0) if use_cuda else 'CPU'}, bf16={use_bf16})"
    )

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    exploiter_mode = bool(args.exploiter_target)
    fixed_bot_mode = (not exploiter_mode) and (args.bot_mode >= 0)
    league_mode = (
        0
        if args.pure_selfplay
        else (18 if args.dfa_macro_lab else (16 if args.hard_bot_stage1 else (10 if args.multi_loadout else 4)))
    )
    if exploiter_mode:
        init_mode = 0  # 100% pure head-to-head vs frozen target checkpoint!
    elif fixed_bot_mode:
        init_mode = int(args.bot_mode)
    else:
        init_mode = 3 if args.curriculum_updates > 0 else league_mode

    N = args.num_envs
    T = args.rollout_steps
    T_c = args.bptt_chunk
    if T_c <= 0 or T_c > T or (T % T_c != 0):
        print(f"Warning: --bptt-chunk {T_c} does not divide rollout_steps {T}; using {T}")
        T_c = T
    C = T // T_c

    # Optional double-buffered 2-half CPU/GPU pipelining (opt-in via --pipeline)
    want_pipeline = use_cuda and args.pipeline and (not args.no_pipeline) and (N >= 32) and (N % 2 == 0)
    H_halves = 2 if want_pipeline else 1
    N_h = N // H_halves

    map_paths = _resolve_map_paths(args.maps)
    use_v3 = bool(args.v3 or map_paths is not None or args.synthetic_maps > 0)

    envs = [
        btdb_env.VecOffsideEnv(
            data_dir=args.data_dir,
            num_envs=N_h,
            frame_skip=args.frame_skip,
            max_ticks=args.max_ticks,
            mode=init_mode,
            shaping_weight=args.shaping_start,
            drill_mix=not args.no_drills,
            map_paths=map_paths,
            num_synthetic_maps=args.synthetic_maps,
            use_v3_obs=use_v3,
            use_legacy_offside_zones=(not use_v3),
        )
        for _ in range(H_halves)
    ]
    env0 = envs[0]
    obs_dim = env0.obs_dim
    num_actions = env0.num_actions
    use_step_into = (
        hasattr(env0, "step_into")
        and hasattr(env0, "reset_into")
        and hasattr(env0, "external_p1_indices")
    )
    use_bf16_env = (
        use_bf16
        and use_step_into
        and hasattr(env0, "step_into_bf16")
        and hasattr(env0, "reset_into_bf16")
    )
    if not use_step_into and H_halves > 1:
        # Fallback cleanly to single env if legacy wheel without step_into
        H_halves = 1
        N_h = N
        envs = [
            btdb_env.VecOffsideEnv(
                data_dir=args.data_dir,
                num_envs=N,
                frame_skip=args.frame_skip,
                max_ticks=args.max_ticks,
                mode=init_mode,
                shaping_weight=args.shaping_start,
                drill_mix=not args.no_drills,
                map_paths=map_paths,
                num_synthetic_maps=args.synthetic_maps,
                use_v3_obs=use_v3,
                use_legacy_offside_zones=(not use_v3),
            )
        ]
        env0 = envs[0]

    # Dual-player symmetric on-policy self-play (mode=0 Pure OR mode=4 Hybrid Mixed League!):
    # Both P0 and P1 learn on N_sp_h self-play envs (zero extra CPU sim!)
    dual_sp = use_cuda and args.dual_selfplay and (not exploiter_mode) and (not fixed_bot_mode) and (args.curriculum_updates == 0)
    sp_frac = args.selfplay_frac
    if sp_frac is None:
        if args.pure_selfplay:
            sp_frac = 0.60
        elif args.hard_bot_stage1 or args.dfa_macro_lab:
            sp_frac = 0.25
        else:
            sp_frac = 0.375
    n_ext_init = int(env0.num_external_p1) if hasattr(env0, "num_external_p1") else N_h
    N_sp_h = max(1, min(n_ext_init, int(round(N_h * sp_frac)))) if (dual_sp and n_ext_init > 0) else 0
    if N_sp_h == 0:
        dual_sp = False
    L_h = N_h + N_sp_h
    L = H_halves * L_h
    M = L * C

    map_summary = f"maps={env0.num_maps}" if hasattr(env0, "num_maps") else "maps=1"
    print(
        f"VecOffsideEnv ready: num_envs={N} (halves={H_halves}x{N_h}, learners={L}), obs_dim={obs_dim} ({'v3-ptr' if use_v3 else 'v2'}), "
        f"{map_summary}, num_actions={num_actions}, frame_skip={args.frame_skip}, drill_mix={not args.no_drills}, "
        f"bptt_chunk={T_c}, bf16_env={use_bf16_env}"
    )

    policy = build_policy(obs_dim, num_actions, hidden=args.hidden, gru_dim=args.gru_dim, use_v3=use_v3).to(device)
    if args.balanced_init and (not args.resume) and isinstance(policy, UniversalDFAGruPolicy):
        policy.apply_balanced_init()
        print(
            f"BALANCED-INIT active (from-scratch pure RL): "
            f"dart_bias={policy.zone_type_bias[0].item():.3f}, ace_bias={policy.zone_type_bias[1].item():.3f}, "
            f"noop_bias={policy.actor.bias[0].item():.2f}, ptr_gain={policy.ptr_gain.item():.2f}"
        )
    inf_dt = torch.bfloat16 if use_bf16 else torch.float32
    pol_inf = (
        build_policy(obs_dim, num_actions, hidden=args.hidden, gru_dim=args.gru_dim, use_v3=use_v3)
        .to(device=device, dtype=inf_dt)
        .eval()
        if use_cuda
        else policy
    )

    opp_hidden, opp_gru_dim, opp_obs_dim, opp_use_v3 = args.hidden, args.gru_dim, obs_dim, use_v3
    if exploiter_mode:
        t_ckpt = torch.load(args.exploiter_target, map_location="cpu", weights_only=False)
        t_sd = t_ckpt["model"]
        opp_hidden = t_sd["encoder.0.weight"].shape[0]
        opp_obs_dim = t_sd["encoder.0.weight"].shape[1]
        opp_gru_dim = t_sd["actor.weight"].shape[1]
        opp_use_v3 = ("zone_query.weight" in t_sd) or (opp_obs_dim >= V3_OBS_DIM)
    opp_inf = (
        build_policy(opp_obs_dim, num_actions, hidden=opp_hidden, gru_dim=opp_gru_dim, use_v3=opp_use_v3)
        .to(device=device, dtype=(inf_dt if use_cuda else torch.float32))
        .eval()
    )
    if use_cuda:
        policy.gru.flatten_parameters()
        pol_inf.gru.flatten_parameters()
        opp_inf.gru.flatten_parameters()
    if exploiter_mode:
        _copy_state_inplace(opp_inf, [t_sd[k] for k in opp_inf.state_dict().keys()], non_blocking=use_cuda)
        del t_ckpt, t_sd
        print(
            f"EXPLOITER MODE: frozen target = {args.exploiter_target} "
            f"(obs_dim={opp_obs_dim}, v3={opp_use_v3}, hidden={opp_hidden}, gru={opp_gru_dim})"
        )

    use_bc_kl = bool(args.bc_kl_ckpt) and (args.bc_kl_coef > 0.0 or args.bc_kl_coef_end > 0.0)
    bc_anchor_pol = None
    if use_bc_kl:
        bc_ckpt = torch.load(args.bc_kl_ckpt, map_location="cpu", weights_only=False)
        bc_sd = bc_ckpt["model"]
        bc_anchor_pol = (
            build_policy(obs_dim, num_actions, hidden=args.hidden, gru_dim=args.gru_dim, use_v3=use_v3)
            .to(device=device, dtype=(inf_dt if use_cuda else torch.float32))
            .eval()
        )
        for p_bc in bc_anchor_pol.parameters():
            p_bc.requires_grad_(False)
        if use_cuda:
            bc_anchor_pol.gru.flatten_parameters()
        _copy_state_inplace(bc_anchor_pol, [bc_sd[k] for k in bc_anchor_pol.state_dict().keys()], non_blocking=use_cuda)
        del bc_ckpt, bc_sd
        print(
            f"ALPHA-STAR BC-KL ANCHOR ACTIVE: {args.bc_kl_ckpt} | "
            f"coef={args.bc_kl_coef:.4f} -> {args.bc_kl_coef_end:.4f} (linear anneal)"
        )

    policy_params = list(policy.parameters())
    critic_param_ids = {id(p) for p in policy.critic.parameters()}
    non_critic_params = [p for p in policy_params if id(p) not in critic_param_ids]
    policy_sd_keys = list(policy.state_dict().keys())

    init_lr = float(args.lr * 0.05) if args.lr_warmup_updates > 0 else float(args.lr)
    lr_t = torch.tensor(init_lr, dtype=torch.float32, device=device)
    ent_coef_t = torch.tensor(args.ent_coef, dtype=torch.float32, device=device)
    bc_kl_coef_t = torch.tensor(args.bc_kl_coef, dtype=torch.float32, device=device)
    if use_cuda:
        optimizer = torch.optim.AdamW(
            policy_params, lr=lr_t, eps=1e-5, weight_decay=1e-4, fused=True, capturable=True
        )
    else:
        optimizer = torch.optim.AdamW(policy_params, lr=args.lr, eps=1e-5, weight_decay=1e-4)

    start_update = 1
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        policy.load_state_dict(ckpt["model"])
        if not args.fresh_schedule and "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
            if use_cuda:
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_t
                    pg["fused"] = True
                    pg["capturable"] = True
                for st in optimizer.state.values():
                    for sk, sv in list(st.items()):
                        if torch.is_tensor(sv):
                            st[sk] = sv.to(device)
        start_update = ckpt.get("update", 0) + 1
        del ckpt
        if use_cuda:
            torch.cuda.empty_cache()
        print(f"Resumed from {args.resume} at update {start_update} (fresh_schedule={args.fresh_schedule})")

    if use_cuda:
        _copy_state_inplace(pol_inf, list(policy.state_dict().values()), non_blocking=True)

    # Static per-map v3 zone geometric table `(M_maps, 20, 10)` on GPU for 20x faster Map-Table Pointer Head!
    use_map_table = use_v3 and use_cuda and use_step_into and hasattr(env0, "map_zone_table")
    map_zone_table_dt = (
        torch.from_numpy(np.asarray(env0.map_zone_table(), dtype=np.float32)).to(device=device, dtype=inf_dt)
        if use_map_table
        else None
    )
    if use_map_table:
        pol_inf.refresh_zone_key_cache(map_zone_table_dt)
        if exploiter_mode:
            opp_inf.refresh_zone_key_cache(map_zone_table_dt)
        if bc_anchor_pol is not None:
            bc_anchor_pol.refresh_zone_key_cache(map_zone_table_dt)

    # Load all compatible league checkpoints (main snapshots + frozen Exploiters!)
    # Bounded bf16 pinned LRU cache prevents multi-GB non-pageable host RAM growth across long runs!
    league_paths: list[Path] = []
    league_cache: OrderedDict[Path, list[torch.Tensor]] = OrderedDict()
    league_wr: dict[Path, float] = {}
    opp_cache_dt = inf_dt if use_cuda else torch.float32

    def _put_league_cache(path: Path, sd: dict[str, torch.Tensor]) -> list[torch.Tensor]:
        tensors = []
        for k in policy_sd_keys:
            t = sd[k].detach()
            if t.is_floating_point() and t.dtype != opp_cache_dt:
                t = t.to(dtype=opp_cache_dt)
            if t.device.type != "cpu":
                t = t.to("cpu", copy=True)
            elif not t.is_contiguous():
                t = t.contiguous()
            if use_cuda:
                t = t.pin_memory()
            tensors.append(t)
        league_cache[path] = tensors
        league_cache.move_to_end(path)
        while len(league_cache) > LEAGUE_CACHE_MAX:
            league_cache.popitem(last=False)
        return tensors

    if not exploiter_mode:
        n_anchors = n_exps = n_snaps = 0
        for pat in ("league_anchor_*.pt", "league_gru_*.pt", "league_exploiter_*.pt"):
            for p in sorted(ckpt_dir.glob(pat)):
                try:
                    sd = torch.load(p, map_location="cpu", weights_only=False)["model"]
                    if (
                        sd["encoder.0.weight"].shape == policy.encoder[0].weight.shape
                        and sd["actor.weight"].shape == policy.actor.weight.shape
                    ):
                        league_paths.append(p)
                        if "exploiter" in p.name:
                            league_wr[p] = 0.35
                            n_exps += 1
                        elif "anchor" in p.name:
                            league_wr[p] = 0.45
                            n_anchors += 1
                        else:
                            league_wr[p] = 0.50
                            n_snaps += 1
                    del sd
                except Exception:
                    pass
        print(
            f"PFSP pool loaded: total={len(league_paths)} "
            f"(anchors={n_anchors}, exploiters={n_exps}, snapshots={n_snaps})"
        )

    in_self_play = (not fixed_bot_mode) and (exploiter_mode or (args.curriculum_updates == 0) or (start_update > args.curriculum_updates))
    if in_self_play and not exploiter_mode and init_mode != 4:
        for e in envs:
            e.set_mode(league_mode)
    if in_self_play and not exploiter_mode:
        _copy_state_inplace(opp_inf, list(policy.state_dict().values()), non_blocking=use_cuda)
        if use_map_table:
            opp_inf.refresh_zone_key_cache(map_zone_table_dt)
    active_opp_path: Path | None = None
    opp_is_self = (not exploiter_mode) and in_self_play and (not dual_sp)
    opp_ep_wins = 0.0
    opp_ep_count = 0

    pin = use_cuda
    obs_buf_dt = torch.bfloat16 if use_bf16 else torch.float32

    # Compute PPO minibatch & async flags BEFORE allocating rollout/PPO buffers so non-async mode can alias them!
    seqs_per_mb = max(1, M // args.num_minibatches)
    num_mbs_per_epoch = (M + seqs_per_mb - 1) // seqs_per_mb
    even_mbs = (M % seqs_per_mb == 0)
    use_packed_e2e_ppo = use_cuda and hasattr(btdb_env, "build_packed_gru_plan_into")
    use_async_ppo = (
        use_cuda
        and args.async_ppo
        and (not args.no_async_ppo)
        and (use_packed_e2e_ppo or (even_mbs and (seqs_per_mb >= 4) and (not use_bc_kl)))
    )
    if use_async_ppo:
        # Guard against OOM when double-buffering giant rollouts on 12 GB GPUs alongside desktop apps
        obs_b = 2 if use_bf16 else 4
        extra_async_bytes = T * L * (
            obs_dim * obs_b
            + num_actions
            + 8  # act
            + 4  # logp
            + 4  # prev_done
            + (8 if use_map_table else 0)
            + (num_actions * obs_b if use_bc_kl else 0)
        )
        # Estimate total needed VRAM: 2x rollout buffers + activations (~1.4 GB per 65k tokens/mb) + 1.0 GB margin
        mb_tok_est = T_c * seqs_per_mb
        est_total_bytes = int(2.0 * extra_async_bytes + (mb_tok_est / 65536.0) * 1.45e9 + 1.0e9)
        free_b, _total_b = torch.cuda.mem_get_info(device)
        if free_b < est_total_bytes:
            print(
                f"Warning: --async-ppo needs ~{est_total_bytes/1e9:.2f}GB VRAM (free={free_b/1e9:.2f}GB at "
                f"num_envs={N}, learners={L}); falling back to shared-buffer sync PPO. "
                f"Use --num-envs 3072 or 4096 to enable Async Packed-E2E PPO.",
                flush=True,
            )
            use_async_ppo = False
    use_ppo_graph = use_cuda and even_mbs and (seqs_per_mb >= 4) and (not use_packed_e2e_ppo) and (not use_bc_kl)
    use_async_vtrace = use_async_ppo and use_packed_e2e_ppo and (not args.no_vtrace)
    dual_clip_coef = float(args.dual_clip) if args.dual_clip >= 0.0 else (3.0 if use_async_ppo else 0.0)
    reset_frac = max(0.08, (T_c / 32.0) * 0.22)
    k_reset = min(seqs_per_mb, max(24, int(round(seqs_per_mb * reset_frac)))) if use_ppo_graph else 0
    share_rollout_ppo_bufs = use_cuda and (not use_async_ppo)
    buf_is_chunked = use_cuda

    # Rollout & PPO GPU buffers: rollout always writes directly into chunk-contiguous
    # (T_c, C, H_halves, L_h, ...) storage (aliased as ppo_* when non-async for -716 MB VRAM,
    # or contiguous linear memcpy into ppo_* when async!).
    if buf_is_chunked:
        buf_obs = torch.zeros((T_c, C, H_halves, L_h, obs_dim), dtype=obs_buf_dt, device=device)
        buf_mask = torch.ones((T_c, C, H_halves, L_h, num_actions), dtype=torch.bool, device=device)
        buf_act = torch.zeros((T_c, C, H_halves, L_h), dtype=torch.int64, device=device)
        buf_logp = torch.zeros((T_c, C, H_halves, L_h), dtype=torch.float32, device=device)
        buf_prev_done = torch.zeros((T_c, C, H_halves, L_h), dtype=torch.float32, device=device)
        buf_map_ids = torch.zeros((T_c, C, H_halves, L_h), dtype=torch.int64, device=device) if use_map_table else None
        buf_bc_logp = torch.zeros((T_c, C, H_halves, L_h, num_actions), dtype=obs_buf_dt, device=device) if use_bc_kl else None
        if share_rollout_ppo_bufs:
            ppo_obs = buf_obs.view(T_c, M, obs_dim)
            ppo_mask = buf_mask.view(T_c, M, num_actions)
            ppo_act = buf_act.view(T_c, M)
            ppo_logp = buf_logp.view(T_c, M)
            ppo_prev_done = buf_prev_done.view(T_c, M)
            ppo_map_ids = buf_map_ids.view(T_c, M) if use_map_table else None
            ppo_bc_logp = buf_bc_logp.view(T_c, M, num_actions) if use_bc_kl else None
        else:
            ppo_obs = torch.zeros((T_c, M, obs_dim), dtype=obs_buf_dt, device=device)
            ppo_mask = torch.ones((T_c, M, num_actions), dtype=torch.bool, device=device)
            ppo_act = torch.zeros((T_c, M), dtype=torch.int64, device=device)
            ppo_logp = torch.zeros((T_c, M), dtype=torch.float32, device=device)
            ppo_prev_done = torch.zeros((T_c, M), dtype=torch.float32, device=device)
            ppo_map_ids = torch.zeros((T_c, M), dtype=torch.int64, device=device) if use_map_table else None
            ppo_bc_logp = torch.zeros((T_c, M, num_actions), dtype=obs_buf_dt, device=device) if use_bc_kl else None
        step_slot_tables = [
            torch.tensor(
                [((t % T_c) * C + (t // T_c)) * H_halves + h for t in range(T)],
                dtype=torch.int64,
                device=device,
            )
            for h in range(H_halves)
        ]
    else:
        buf_obs = torch.zeros((T, H_halves, L_h, obs_dim), dtype=obs_buf_dt, device=device)
        buf_mask = torch.zeros((T, H_halves, L_h, num_actions), dtype=torch.bool, device=device)
        buf_act = torch.zeros((T, H_halves, L_h), dtype=torch.int64, device=device)
        buf_logp = torch.zeros((T, H_halves, L_h), dtype=torch.float32, device=device)
        buf_prev_done = torch.zeros((T, H_halves, L_h), dtype=torch.float32, device=device)
        buf_map_ids = None
        buf_bc_logp = None
        ppo_obs = torch.zeros((T_c, M, obs_dim), dtype=obs_buf_dt, device=device)
        ppo_mask = torch.ones((T_c, M, num_actions), dtype=torch.bool, device=device)
        ppo_act = torch.zeros((T_c, M), dtype=torch.int64, device=device)
        ppo_logp = torch.zeros((T_c, M), dtype=torch.float32, device=device)
        ppo_prev_done = torch.zeros((T_c, M), dtype=torch.float32, device=device)
        ppo_map_ids = None
        ppo_bc_logp = None
        step_slot_tables = [None] * H_halves

    buf_rew = torch.zeros((T, H_halves, L_h), dtype=torch.float32, device=device)
    buf_done = torch.zeros((T, H_halves, L_h), dtype=torch.float32, device=device)
    buf_val = torch.zeros((T, H_halves, L_h), dtype=torch.float32, device=device)

    # Chunk-boundary hidden states: native inf_dt (bf16 on CUDA) cuts bandwidth in half & avoids per-step casts!
    hx_dt = inf_dt if use_cuda else torch.float32
    buf_chunk_hx = torch.zeros((C, H_halves, L_h, args.gru_dim), dtype=hx_dt, device=device)
    ppo_hx = torch.zeros((1, M, args.gru_dim), dtype=hx_dt, device=device)

    # Pinned host buffers for rewards/dones (copied ONCE per rollout before GAE!) & CPU done flags
    h_buf_rew = torch.zeros((T, H_halves, L_h), dtype=torch.float32, pin_memory=pin)
    h_buf_done = torch.zeros((T, H_halves, L_h), dtype=torch.float32, pin_memory=pin)
    np_buf_rew = h_buf_rew.numpy()
    np_buf_done = h_buf_done.numpy()
    buf_prev_done_cpu = np.zeros((T, H_halves, L_h), dtype=np.bool_)

    ppo_val = torch.zeros((T_c, M), dtype=torch.float32, device=device)
    ppo_ret = torch.zeros((T_c, M), dtype=torch.float32, device=device)
    ppo_adv = torch.zeros((T_c, M), dtype=torch.float32, device=device)
    ppo_rew = torch.zeros((T, L), dtype=torch.float32, device=device) if use_async_vtrace else None
    ppo_done = torch.zeros((T, L), dtype=torch.float32, device=device) if use_async_vtrace else None
    ppo_next_val = torch.zeros((L,), dtype=torch.float32, device=device) if use_async_vtrace else None
    ppo_ref_logp = torch.zeros((T_c, M), dtype=torch.float32, device=device) if use_async_vtrace else None

    # Column swap permutation for reconstructing obs_p1[28..] from obs_p0 on GPU:
    # obs_p0 = [g0(0..28), b0(28..124), b1(124..220), t0(220..508), t1(508..796), (v3 tail 796..1002)]
    if use_cuda:
        _swap_parts = [
            torch.arange(124, 220),
            torch.arange(28, 124),
            torch.arange(508, 796),
            torch.arange(220, 508),
        ]
        if obs_dim > V2_OBS_DIM:
            _swap_parts.append(torch.arange(V2_OBS_DIM, obs_dim))
        swap_cols_t = torch.cat(_swap_parts).to(device=device, dtype=torch.int64)
    else:
        swap_cols_t = None

    # Per-half state (hx0 holds all L_h learners; hx1 holds opp_inf slots)
    hx0_list = [policy.init_hidden(L_h, device, dtype=hx_dt) for _ in range(H_halves)]
    hx_bc_list: list[torch.Tensor | None] = [
        bc_anchor_pol.init_hidden(L_h, device, dtype=hx_dt) if bc_anchor_pol is not None else None
        for _ in range(H_halves)
    ]
    hx1_list: list[torch.Tensor | None] = [None] * H_halves
    step_idx_list = [torch.zeros((1,), dtype=torch.int64, device=device) for _ in range(H_halves)]
    d2h_events = [torch.cuda.Event() if use_cuda else None for _ in range(H_halves)]
    h_acts_list = [torch.empty((2 * N_h,), dtype=torch.int64, pin_memory=pin) for _ in range(H_halves)]
    np_acts_list = [t.numpy() for t in h_acts_list]
    prev_done_cpu_list = [np.zeros((N_h,), dtype=np.bool_) for _ in range(H_halves)]
    sp_rew_tmp = [np.empty((N_sp_h,), dtype=np.float32) for _ in range(H_halves)] if dual_sp else None
    sp_done_tmp = [np.empty((N_sp_h,), dtype=np.float32) for _ in range(H_halves)] if dual_sp else None
    sp_prev_done_tmp = [np.empty((N_sp_h,), dtype=np.bool_) for _ in range(H_halves)] if dual_sp else None
    packs: list[_PackedH2DBuffer | None] = [None] * H_halves
    ext_idx_t_list: list[torch.Tensor | None] = [None] * H_halves
    sp_ext_pos_t_list: list[torch.Tensor | None] = [None] * H_halves
    pfsp_ext_pos_t_list: list[torch.Tensor | None] = [None] * H_halves
    sp_env_idx_t_list: list[torch.Tensor | None] = [None] * H_halves
    pfsp_env_idx_t_list: list[torch.Tensor | None] = [None] * H_halves
    sp_env_idx_np_list: list[np.ndarray | None] = [None] * H_halves
    pfsp_env_mask_list: list[np.ndarray] = [np.zeros((N_h,), dtype=np.bool_) for _ in range(H_halves)]
    r1_env_mask_list: list[np.ndarray] = [
        (np.asarray(envs[h].start_rounds(), dtype=np.int32) == 1)
        if hasattr(envs[h], "start_rounds")
        else np.ones((N_h,), dtype=np.bool_)
        for h in range(H_halves)
    ]
    n_ext_list = [0] * H_halves
    g_rollout_diff: list[_CUDARolloutGraph | None] = [None] * H_halves
    g_rollout_same: list[_CUDARolloutGraph | None] = [None] * H_halves
    g_gae: _CUDAGAEAndReshapeGraph | None = None

    sim2real_mask = (
        build_sim2real_obs_mask(obs_dim, device, inf_dt) if args.sim2real else None
    )
    sim2real_bloon_noise = float(args.sim2real_bloon_noise) if args.sim2real else 0.0
    if args.sim2real:
        print(
            f"SIM-TO-REAL PARTIAL OBSERVABILITY ACTIVE: hiding opp.cash/eco/spikes/private-tower-fields "
            f"+ round_all_spawned/stall_timer, bloon_noise=+/-{sim2real_bloon_noise*100:.0f}%"
        )

    def _rollout_buf_view(buf: torch.Tensor | None, h: int) -> torch.Tensor | None:
        if buf is None:
            return None
        if buf_is_chunked:
            return buf.view(T_c * C * H_halves, L_h, *buf.shape[4:])
        return buf[:, h]

    def setup_p1_and_reset():
        nonlocal g_gae
        if use_cuda:
            torch.cuda.synchronize()
            for h_old in range(H_halves):
                g_rollout_diff[h_old] = None
                g_rollout_same[h_old] = None
            g_gae = None
            torch.cuda.empty_cache()

        for h in range(H_halves):
            e = envs[h]
            if in_self_play:
                if use_step_into:
                    ext_np = np.asarray(e.external_p1_indices(), dtype=np.int64)
                else:
                    ext_np = np.arange(N_h, dtype=np.int64)
                n_ext_h = int(len(ext_np))
                ext_t = torch.from_numpy(ext_np).to(device) if n_ext_h > 0 else None
            else:
                ext_np = np.empty((0,), dtype=np.int64)
                n_ext_h = 0
                ext_t = None

            n_ext_list[h] = n_ext_h
            ext_idx_t_list[h] = ext_t
            pfsp_mask_h = np.zeros((N_h,), dtype=np.bool_)
            if dual_sp and n_ext_h > 0:
                # Bresenham evenly-spaced selection across 0..n_ext_h so BOTH Dual-SP & PFSP get identical R1/drill mix!
                j = np.arange(n_ext_h, dtype=np.int64)
                sp_sel = ((j * N_sp_h) // n_ext_h) != (((j + 1) * N_sp_h) // n_ext_h)
                sp_ext_pos_np = j[sp_sel]
                pfsp_ext_pos_np = j[~sp_sel]
                sp_env_np = ext_np[sp_ext_pos_np]
                pfsp_env_np = ext_np[pfsp_ext_pos_np]
                sp_ext_pos_t_list[h] = torch.from_numpy(sp_ext_pos_np).to(device)
                pfsp_ext_pos_t_list[h] = torch.from_numpy(pfsp_ext_pos_np).to(device)
                sp_env_idx_t_list[h] = torch.from_numpy(sp_env_np).to(device)
                pfsp_env_idx_t_list[h] = torch.from_numpy(pfsp_env_np).to(device)
                sp_env_idx_np_list[h] = sp_env_np
                if len(pfsp_env_np) > 0:
                    pfsp_mask_h[pfsp_env_np] = True
            else:
                sp_ext_pos_t_list[h] = None
                pfsp_ext_pos_t_list[h] = None
                sp_env_idx_t_list[h] = None
                pfsp_env_idx_t_list[h] = None
                sp_env_idx_np_list[h] = None
                if n_ext_h > 0:
                    pfsp_mask_h[ext_np] = True
            pfsp_env_mask_list[h] = pfsp_mask_h

            pack = _PackedH2DBuffer(
                N_h, n_ext_h, obs_dim, num_actions, use_bf16_env, pin, device, track_map_ids=use_map_table
            )
            packs[h] = pack
            hx0_list[h].zero_()
            if hx_bc_list[h] is not None:
                hx_bc_list[h].zero_()
            n_opp_hx = (n_ext_h - N_sp_h) if dual_sp else n_ext_h
            hx1_list[h] = opp_inf.init_hidden(n_opp_hx, device, dtype=hx_dt) if n_opp_hx > 0 else None
            prev_done_cpu_list[h].fill(False)
            pack.np_done.fill(0.0)

            if use_bf16_env:
                if n_ext_h > 0:
                    if use_map_table:
                        e.reset_into_bf16(pack.np_o0, pack.np_m0, pack.np_o1, pack.np_m1, pack.np_map_ids)
                    else:
                        e.reset_into_bf16(pack.np_o0, pack.np_m0, pack.np_o1, pack.np_m1)
                else:
                    if use_map_table:
                        e.reset_into_bf16(pack.np_o0, pack.np_m0, None, None, pack.np_map_ids)
                    else:
                        e.reset_into_bf16(pack.np_o0, pack.np_m0, None, None)
            elif use_step_into:
                if n_ext_h > 0:
                    if use_map_table:
                        e.reset_into(pack.np_o0, pack.np_m0, pack.np_o1, pack.np_m1, pack.np_map_ids)
                    else:
                        e.reset_into(pack.np_o0, pack.np_m0, pack.np_o1, pack.np_m1)
                else:
                    if use_map_table:
                        e.reset_into(pack.np_o0, pack.np_m0, None, None, pack.np_map_ids)
                    else:
                        e.reset_into(pack.np_o0, pack.np_m0, None, None)
            else:
                o0, m0, o1, m1 = e.reset()
                pack.np_o0[:] = o0
                pack.np_m0[:] = m0
                if n_ext_h > 0:
                    pack.np_o1[:] = o1
                    pack.np_m1[:] = m1
            pack.copy_h2d(non_blocking=use_cuda)

            if use_cuda:
                g_rollout_diff[h] = _CUDARolloutGraph(
                    pol_inf=pol_inf,
                    opp_inf=(opp_inf if (n_opp_hx > 0) else None),
                    pack=pack,
                    hx0=hx0_list[h],
                    hx1=hx1_list[h],
                    ext_idx_t=ext_t,
                    swap_cols_t=swap_cols_t,
                    step_idx=step_idx_list[h],
                    buf_obs_h=_rollout_buf_view(buf_obs, h),
                    buf_mask_h=_rollout_buf_view(buf_mask, h),
                    buf_prev_done_h=_rollout_buf_view(buf_prev_done, h),
                    buf_act_h=_rollout_buf_view(buf_act, h),
                    buf_logp_h=_rollout_buf_view(buf_logp, h),
                    buf_val_h=buf_val[:, h],
                    selfplay_fused=False,
                    n_sp=N_sp_h,
                    sp_ext_pos_t=sp_ext_pos_t_list[h],
                    pfsp_ext_pos_t=pfsp_ext_pos_t_list[h],
                    sp_env_idx_t=sp_env_idx_t_list[h],
                    pfsp_env_idx_t=pfsp_env_idx_t_list[h],
                    sim2real_mask=sim2real_mask,
                    sim2real_bloon_noise=sim2real_bloon_noise,
                    step_slot_table=step_slot_tables[h],
                    buf_map_ids_h=_rollout_buf_view(buf_map_ids, h),
                    bc_anchor_pol=bc_anchor_pol,
                    hx_bc=hx_bc_list[h],
                    buf_bc_logp_h=_rollout_buf_view(buf_bc_logp, h),
                    ban_early_ace_thresh=float(args.ban_early_ace_round) / 40.0 if args.ban_early_ace_round > 0 else 0.0,
                )
                if (not dual_sp) and n_ext_h > 0 and not exploiter_mode:
                    g_rollout_same[h] = _CUDARolloutGraph(
                        pol_inf=pol_inf,
                        opp_inf=None,
                        pack=pack,
                        hx0=hx0_list[h],
                        hx1=hx1_list[h],
                        ext_idx_t=ext_t,
                        swap_cols_t=swap_cols_t,
                        step_idx=step_idx_list[h],
                        buf_obs_h=_rollout_buf_view(buf_obs, h),
                        buf_mask_h=_rollout_buf_view(buf_mask, h),
                        buf_prev_done_h=_rollout_buf_view(buf_prev_done, h),
                        buf_act_h=_rollout_buf_view(buf_act, h),
                        buf_logp_h=_rollout_buf_view(buf_logp, h),
                        buf_val_h=buf_val[:, h],
                        selfplay_fused=True,
                        n_sp=0,
                        sim2real_mask=sim2real_mask,
                        sim2real_bloon_noise=sim2real_bloon_noise,
                        step_slot_table=step_slot_tables[h],
                        buf_map_ids_h=_rollout_buf_view(buf_map_ids, h),
                        bc_anchor_pol=bc_anchor_pol,
                        hx_bc=hx_bc_list[h],
                        buf_bc_logp_h=_rollout_buf_view(buf_bc_logp, h),
                        ban_early_ace_thresh=float(args.ban_early_ace_round) / 40.0 if args.ban_early_ace_round > 0 else 0.0,
                    )
                else:
                    g_rollout_same[h] = None

        if use_cuda:
            g_gae = _CUDAGAEAndReshapeGraph(
                pol_inf=pol_inf,
                packs=packs,
                hx0_list=hx0_list,
                buf_obs=buf_obs,
                buf_mask=buf_mask,
                buf_act=buf_act,
                buf_logp=buf_logp,
                buf_prev_done=buf_prev_done,
                buf_rew=buf_rew,
                buf_val=buf_val,
                buf_done=buf_done,
                buf_chunk_hx=buf_chunk_hx,
                ppo_obs=ppo_obs,
                ppo_mask=ppo_mask,
                ppo_act=ppo_act,
                ppo_logp=ppo_logp,
                ppo_prev_done=ppo_prev_done,
                ppo_val=ppo_val,
                ppo_ret=ppo_ret,
                ppo_adv=ppo_adv,
                ppo_hx=ppo_hx,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
                n_sp=N_sp_h,
                swap_cols_t=swap_cols_t,
                sp_ext_pos_t_list=sp_ext_pos_t_list,
                sp_env_idx_t_list=sp_env_idx_t_list,
                sim2real_mask=sim2real_mask,
                buf_map_ids=buf_map_ids,
                ppo_map_ids=ppo_map_ids,
                buf_is_chunked=buf_is_chunked,
                buf_bc_logp=buf_bc_logp,
                ppo_bc_logp=ppo_bc_logp,
                ppo_rew=ppo_rew,
                ppo_done=ppo_done,
                ppo_next_val=ppo_next_val,
            )

    setup_p1_and_reset()

    pg_loss_acc = torch.zeros((), dtype=torch.float32, device=device)
    v_loss_acc = torch.zeros((), dtype=torch.float32, device=device)
    ent_acc = torch.zeros((), dtype=torch.float32, device=device)
    bc_kl_acc = torch.zeros((), dtype=torch.float32, device=device)
    epoch_kl_acc = torch.zeros((), dtype=torch.float32, device=device)
    stale_kl_acc = torch.zeros((), dtype=torch.float32, device=device)
    vtrace_rho_acc = torch.ones((), dtype=torch.float32, device=device)

    rollout_stream = torch.cuda.Stream(priority=-1) if use_async_ppo else None
    ppo_stream = torch.cuda.Stream(priority=0) if use_async_ppo else None
    gae_done_event = torch.cuda.Event() if use_async_ppo else None
    ppo_done_event = torch.cuda.Event() if use_async_ppo else None
    kl_events = [torch.cuda.Event() for _ in range(max(1, args.ppo_epochs))] if use_async_ppo else []
    h_epoch_kl = torch.zeros((max(1, args.ppo_epochs),), dtype=torch.float32, pin_memory=pin) if use_async_ppo else None
    g_ppo = (
        _CUDAPPOGraph(
            policy=policy,
            policy_params=policy_params,
            optimizer=optimizer,
            ppo_obs=ppo_obs,
            ppo_mask=ppo_mask,
            ppo_act=ppo_act,
            ppo_logp=ppo_logp,
            ppo_prev_done=ppo_prev_done,
            ppo_val=ppo_val,
            ppo_ret=ppo_ret,
            ppo_adv=ppo_adv,
            ppo_hx=ppo_hx,
            mb_size=seqs_per_mb,
            k_reset=k_reset,
            clip_coef=args.clip_coef,
            clip_vloss=args.clip_vloss,
            vf_coef=args.vf_coef,
            ent_coef_t=ent_coef_t,
            pg_loss_acc=pg_loss_acc,
            v_loss_acc=v_loss_acc,
            ent_acc=ent_acc,
            epoch_kl_acc=epoch_kl_acc,
            track_kl=(args.target_kl > 0.0),
            use_bf16=use_bf16,
            ppo_map_ids=ppo_map_ids,
            map_zone_table=map_zone_table_dt,
        )
        if use_ppo_graph
        else None
    )

    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        vram_alloc_mb = torch.cuda.memory_allocated(device) / (1024.0 * 1024.0)
        vram_rsvd_mb = torch.cuda.memory_reserved(device) / (1024.0 * 1024.0)
        vram_peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        free_b, total_b = torch.cuda.mem_get_info(device)
        vram_drv_mb = (total_b - free_b) / (1024.0 * 1024.0)
        vram_tot_mb = total_b / (1024.0 * 1024.0)
        rss_mb = _get_process_rss_mb()
        ppo_mode_str = (
            ("async_vtrace_e2e" if use_async_vtrace else "async_packed_e2e")
            if (use_async_ppo and use_packed_e2e_ppo)
            else ("packed_e2e" if use_packed_e2e_ppo else ("graph" if use_ppo_graph else "eager"))
        )
        print(
            f"Memory ready: VRAM alloc={vram_alloc_mb:.0f}MB rsvd={vram_rsvd_mb:.0f}MB "
            f"peak={vram_peak_mb:.0f}MB driver={vram_drv_mb:.0f}/{vram_tot_mb:.0f}MB | "
            f"Host RSS={rss_mb:.0f}MB | mb={seqs_per_mb}x{num_mbs_per_epoch} ep={args.ppo_epochs} "
            f"buf_share={share_rollout_ppo_bufs} ppo_mode={ppo_mode_str} "
            f"ptr_mode={'map_table' if use_map_table else (f'chunk{V3_PTR_CHUNK_TOK}' if use_v3 else 'v2')} "
            f"p1_compact={packs[0].p1_compact_global} k_reset={k_reset} league_lru={LEAGUE_CACHE_MAX}",
            flush=True,
        )
    else:
        rss_mb = _get_process_rss_mb()
        print(f"Memory ready: CPU mode | Host RSS={rss_mb:.0f}MB | mb={seqs_per_mb}x{num_mbs_per_epoch}", flush=True)

    # Preallocated per-minibatch pinned metadata rows (zero CPU/GPU write hazard across an update!)
    total_mbs_cap = max(1, args.ppo_epochs * num_mbs_per_epoch)
    if use_ppo_graph:
        h_meta_all = torch.empty((total_mbs_cap, seqs_per_mb + 2 * k_reset), dtype=torch.int64, pin_memory=True)
        np_meta_all = h_meta_all.numpy()
    if use_packed_e2e_ppo:
        pack_slots = 8 if use_async_ppo else 4
        h_pack_flat = torch.empty((pack_slots, T_c * seqs_per_mb), dtype=torch.int64, pin_memory=True)
        h_pack_bs = torch.empty((pack_slots, T_c), dtype=torch.int64)
        h_pack_isrc = torch.empty((pack_slots, seqs_per_mb), dtype=torch.int64, pin_memory=True)
        h_pack_idst = torch.empty((pack_slots, seqs_per_mb), dtype=torch.int64, pin_memory=True)
        np_pack_flat = h_pack_flat.numpy()
        np_pack_bs = h_pack_bs.numpy()
        np_pack_isrc = h_pack_isrc.numpy()
        np_pack_idst = h_pack_idst.numpy()
        pack_events = [torch.cuda.Event() for _ in range(pack_slots)]
        pack_used = [False] * pack_slots
        pack_ring_idx = 0
        # Flat views for single-gather Packed-Order End-to-End PPO
        ppo_obs_flat = ppo_obs.view(T_c * M, obs_dim)
        ppo_mask_flat = ppo_mask.view(T_c * M, num_actions)
        ppo_act_flat = ppo_act.view(T_c * M)
        ppo_logp_flat = ppo_logp.view(T_c * M)
        ppo_val_flat = ppo_val.view(T_c * M)
        ppo_ret_flat = ppo_ret.view(T_c * M)
        ppo_adv_flat = ppo_adv.view(T_c * M)
        ppo_map_flat = ppo_map_ids.view(T_c * M) if ppo_map_ids is not None else None
        ppo_bc_logp_flat = ppo_bc_logp.view(T_c * M, num_actions) if ppo_bc_logp is not None else None
        ppo_ref_logp_flat = ppo_ref_logp.view(T_c * M) if ppo_ref_logp is not None else None
        is_v3_policy = isinstance(policy, UniversalDFAGruPolicy)
        mb_kl_events = [torch.cuda.Event() for _ in range(total_mbs_cap)] if args.target_kl > 0.0 else []
        h_mb_kl = torch.zeros((total_mbs_cap,), dtype=torch.float32, pin_memory=pin) if args.target_kl > 0.0 else None
    h_perm = torch.empty((max(1, args.ppo_epochs), M), dtype=torch.int64, pin_memory=pin)
    np_perm = h_perm.numpy()
    seq_perm_gpu = torch.empty((M,), dtype=torch.int64, device=device)

    # Lightweight persistent worker thread for 2-half CPU env stepping (zero Future/Queue allocs per step!)
    class _FastStepWorker:
        def __init__(self, step_fn):
            self._step_fn = step_fn
            self._go = threading.Event()
            self._done = threading.Event()
            self._half = 0
            self._result = 0
            self._err = None
            self._stop = False
            self._t = threading.Thread(target=self._loop, daemon=True)
            self._t.start()

        def _loop(self):
            while True:
                self._go.wait()
                self._go.clear()
                if self._stop:
                    return
                try:
                    self._result = self._step_fn(self._half)
                    self._err = None
                except BaseException as exc:
                    self._err = exc
                self._done.set()

        def start(self, half: int):
            self._done.clear()
            self._half = half
            self._go.set()

        def join(self) -> int:
            self._done.wait()
            if self._err is not None:
                raise self._err
            return self._result

        def close(self):
            self._stop = True
            self._go.set()
            self._t.join(timeout=2.0)

    save_executor = ThreadPoolExecutor(max_workers=1)
    pending_saves = []

    def async_save_ckpt(payload: dict, path: Path):
        def _write():
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, path)
        # Reap completed futures and bound queued payloads so host RAM cannot grow if disk lags
        pending_saves[:] = [f for f in pending_saves if not f.done()]
        while len(pending_saves) >= 2:
            pending_saves.pop(0).result()
        pending_saves.append(save_executor.submit(_write))

    recent_wins = deque(maxlen=2000)
    recent_rounds = deque(maxlen=2000)
    best_exploit_wr = -1.0
    exploit_stop_streak = 0
    total_env_steps = 0
    dummy_p1 = np.zeros(N_h, dtype=np.int64)
    t_start = time.perf_counter()
    wall_start = time.time()
    status_path = Path("logs") / "current_run.json"
    runs_dir = Path("logs") / "runs"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    if args.run_name:
        run_title = args.run_name
    elif exploiter_mode and args.exploiter_out:
        run_title = Path(args.exploiter_out).stem
    else:
        run_title = f"{args.hidden}/{args.gru_dim} {ckpt_dir.name} ({'EXPLOIT' if exploiter_mode else 'LEAGUE'})"
    safe_slug = "".join(c if (c.isalnum() or c in "-_") else "_" for c in run_title).strip("_") or "run"
    run_id = f"{safe_slug}_{int(wall_start)}_{os.getpid()}"
    run_status_path = runs_dir / f"{run_id}.json"
    run_history: list[dict] = []
    last_status_t = 0.0

    def _write_live_status(upd: int, sps_val: float, wr_val: float, avgr_val: float,
                           pg_val: float, vf_val: float, ent_val: float, phase_str: str,
                           done_flag: bool = False):
        try:
            run_upds_done = max(0, upd - start_update + 1)
            run_upds_total = max(1, args.total_updates - start_update + 1)
            total_target_steps = run_upds_total * T * L
            rem_steps = max(0, total_target_steps - total_env_steps)
            eta_s = (rem_steps / sps_val) if sps_val > 1.0 else 0.0
            pt = {
                "upd": int(upd),
                "steps": int(total_env_steps),
                "sps": round(float(sps_val), 1),
                "x_rt": round(float(sps_val * args.frame_skip / getattr(btdb_env, "TICK_HZ", 20.0)), 1),
                "win": round(float(wr_val), 2),
                "avgR": round(float(avgr_val), 2),
                "pg": round(float(pg_val), 5),
                "vf": round(float(vf_val), 4),
                "ent": round(float(ent_val), 3),
            }
            if not run_history or run_history[-1]["upd"] != pt["upd"]:
                run_history.append(pt)
            payload = {
                "id": run_id,
                "title": run_title,
                "pid": os.getpid(),
                "status": "COMPLETED" if done_flag else "RUNNING",
                "updated_at": time.time(),
                "started_at": wall_start,
                "elapsed_s": round(time.perf_counter() - t_start, 1),
                "eta_s": 0.0 if done_flag else round(eta_s, 1),
                "phase": phase_str,
                "data_dir": args.data_dir,
                "ckpt_dir": str(ckpt_dir),
                "resume": args.resume,
                "exploiter_target": args.exploiter_target,
                "exploiter_out": args.exploiter_out,
                "arch": f"{args.hidden}/{args.gru_dim}",
                "num_envs": N,
                "learners": L,
                "steps_per_update": T * L,
                "sim2real": bool(args.sim2real),
                "bloon_noise": float(args.sim2real_bloon_noise) if args.sim2real else 0.0,
                "drill_mix": bool(not args.no_drills),
                "start_update": int(start_update),
                "update": int(upd),
                "total_updates": int(args.total_updates),
                "progress_pct": round(100.0 * min(1.0, run_upds_done / run_upds_total), 2),
                "steps": int(total_env_steps),
                "target_steps": int(total_target_steps),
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

    def _step_env_half(h: int) -> int:
        pack = packs[h]
        n_ext_h = n_ext_list[h]
        a0_np = np_acts_list[h][:N_h]
        a1_np = np_acts_list[h][N_h : N_h + n_ext_h] if n_ext_h > 0 else None
        if use_bf16_env:
            if use_map_table:
                return envs[h].step_into_bf16(
                    a0_np,
                    a1_np,
                    pack.np_o0,
                    pack.np_m0,
                    pack.np_r0,
                    pack.np_done,
                    pack.np_rounds,
                    pack.np_winners,
                    pack.np_o1 if n_ext_h > 0 else None,
                    pack.np_m1 if n_ext_h > 0 else None,
                    pack.np_map_ids,
                )
            return envs[h].step_into_bf16(
                a0_np,
                a1_np,
                pack.np_o0,
                pack.np_m0,
                pack.np_r0,
                pack.np_done,
                pack.np_rounds,
                pack.np_winners,
                pack.np_o1 if n_ext_h > 0 else None,
                pack.np_m1 if n_ext_h > 0 else None,
            )
        if use_step_into:
            if use_map_table:
                return envs[h].step_into(
                    a0_np,
                    a1_np,
                    pack.np_o0,
                    pack.np_m0,
                    pack.np_r0,
                    pack.np_done,
                    pack.np_rounds,
                    pack.np_winners,
                    pack.np_o1 if n_ext_h > 0 else None,
                    pack.np_m1 if n_ext_h > 0 else None,
                    pack.np_map_ids,
                )
            return envs[h].step_into(
                a0_np,
                a1_np,
                pack.np_o0,
                pack.np_m0,
                pack.np_r0,
                pack.np_done,
                pack.np_rounds,
                pack.np_winners,
                pack.np_o1 if n_ext_h > 0 else None,
                pack.np_m1 if n_ext_h > 0 else None,
            )
        p1_in = a1_np if n_ext_h > 0 else dummy_p1
        o0, m0, o1, m1, r0, _r1, dones, rounds, winners = envs[h].step(a0_np, p1_in)
        pack.np_o0[:] = o0
        pack.np_m0[:] = m0
        pack.np_r0[:] = r0
        pack.np_done[:] = dones
        pack.np_rounds[:] = rounds
        pack.np_winners[:] = winners
        if n_ext_h > 0:
            pack.np_o1[:] = o1
            pack.np_m1[:] = m1
        return int(dones.sum())

    def _finish_half_step(h: int, step: int, done_count: int):
        nonlocal opp_ep_wins, opp_ep_count
        pack = packs[h]
        pack.copy_h2d(non_blocking=use_cuda)
        np_buf_rew[step, h, :N_h] = pack.np_r0
        np_buf_done[step, h, :N_h] = pack.np_done
        if dual_sp:
            # Exact zero-sum P1 mirror rewards & dones for the N_sp_h dual self-play envs!
            sp_idx = sp_env_idx_np_list[h]
            np.take(pack.np_r0, sp_idx, out=sp_rew_tmp[h])
            np.negative(sp_rew_tmp[h], out=np_buf_rew[step, h, N_h:L_h])
            np.take(pack.np_done, sp_idx, out=sp_done_tmp[h])
            np_buf_done[step, h, N_h:L_h] = sp_done_tmp[h]
        if done_count:
            np.not_equal(pack.np_done, 0.0, out=prev_done_cpu_list[h])
            pfsp_mask_h = pfsp_env_mask_list[h]
            for idx in np.flatnonzero(prev_done_cpu_list[h]):
                recent_rounds.append(int(pack.np_rounds[idx]))
                w = int(pack.np_winners[idx])
                score = 1.0 if w == 1 else (0.5 if w == 0 else 0.0)
                recent_wins.append(score)
                if active_opp_path is not None and pfsp_mask_h[idx] and r1_env_mask_list[h][idx]:
                    opp_ep_wins += score
                    opp_ep_count += 1
        else:
            prev_done_cpu_list[h].fill(False)

    def _launch_gpu_half(h: int, step: int, use_same_graph: bool):
        buf_prev_done_cpu[step, h, :N_h] = prev_done_cpu_list[h]
        if dual_sp:
            np.take(prev_done_cpu_list[h], sp_env_idx_np_list[h], out=sp_prev_done_tmp[h])
            buf_prev_done_cpu[step, h, N_h:L_h] = sp_prev_done_tmp[h]
        if (step % T_c) == 0:
            buf_chunk_hx[step // T_c, h].copy_(hx0_list[h][0])
        g = g_rollout_same[h] if (use_same_graph and g_rollout_same[h] is not None) else g_rollout_diff[h]
        g.replay_act()
        n_acts = N_h + n_ext_list[h]
        h_acts_list[h][:n_acts].copy_(g.d_acts, non_blocking=True)
        d2h_events[h].record()
        g.replay_store()

    step_worker = _FastStepWorker(_step_env_half) if H_halves == 2 else None

    if use_async_ppo:
        vt_str = (
            f"vtrace(rho={args.vtrace_rho_bar:.2f},c={args.vtrace_c_bar:.2f},dual={dual_clip_coef:.1f})"
            if use_async_vtrace
            else f"no-vtrace(dual={dual_clip_coef:.1f})"
        )
        print(
            f"Async Pipelined PPO active: rollout_stream(hi) || ppo_stream(lo) "
            f"({'packed_e2e ' + vt_str if use_packed_e2e_ppo else f'graph k_reset={k_reset}'}), "
            f"ep={args.ppo_epochs}, mb_kl={'on' if args.target_kl > 0.0 else 'off'}({args.target_kl:.4f}), "
            f"league_mode={league_mode} "
            f"({'DUAL-SP ' + str(L) + ' learners/' + str(N) + ' envs' if dual_sp else ('PURE-SP' if args.pure_selfplay else 'MIXED')})",
            flush=True,
        )

    def _run_vtrace_ref_slice(mb_np: np.ndarray, done_cpu_src: np.ndarray):
        nonlocal pack_ring_idx
        b_cur = int(len(mb_np))
        n_tok_cur = T_c * b_cur

        ps = pack_ring_idx
        pack_ring_idx = (ps + 1) % pack_slots
        if pack_used[ps]:
            pack_events[ps].synchronize()

        num_segs, n_init, max_len = btdb_env.build_packed_gru_plan_into(
            done_cpu_src,
            mb_np,
            np_pack_flat[ps, :n_tok_cur],
            np_pack_bs[ps, :T_c],
            np_pack_isrc[ps, :b_cur],
            np_pack_idst[ps, :b_cur],
        )
        flat_src_t = h_pack_flat[ps, :n_tok_cur].to(device, non_blocking=True)
        bs_t = h_pack_bs[ps, :max_len]
        if n_init > 0:
            init_src_t = h_pack_isrc[ps, :n_init].to(device, non_blocking=True)
            init_dst_t = h_pack_idst[ps, :n_init].to(device, non_blocking=True)
        pack_events[ps].record()
        pack_used[ps] = True

        with torch.no_grad():
            obs_p = ppo_obs_flat.index_select(0, flat_src_t)
            mask_p = ppo_mask_flat.index_select(0, flat_src_t)
            act_p = ppo_act_flat.index_select(0, flat_src_t)
            map_p = ppo_map_flat.index_select(0, flat_src_t) if ppo_map_flat is not None else None

            if use_bf16:
                feats_p = policy.encode_cast(obs_p, torch.bfloat16)
                w_bf = _gru_cast_weights(policy.gru, torch.bfloat16)
                hx_seg = ppo_hx.new_zeros((1, num_segs, policy.gru_dim), dtype=torch.bfloat16)
                if n_init > 0:
                    hx_seg[0].index_copy_(0, init_dst_t, ppo_hx[0].index_select(0, init_src_t))
                gru_out_p, _ = torch._VF.gru(
                    feats_p, bs_t, hx_seg, w_bf, policy.gru.bias,
                    policy.gru.num_layers, policy.gru.dropout, False, policy.gru.bidirectional,
                )
                gdt = gru_out_p.dtype
                h_p = F.layer_norm(
                    gru_out_p,
                    (policy.gru_dim,),
                    policy.head_norm.weight.to(gdt),
                    policy.head_norm.bias.to(gdt),
                    policy.head_norm.eps,
                )
                base_l, dart_l, ace_l, values_f = policy.compute_head_packed_cast(
                    h_p, obs_p, gdt, map_ids_flat=map_p, map_zone_table=map_zone_table_dt
                )
            else:
                obs_pf = obs_p.float() if obs_p.dtype != torch.float32 else obs_p
                feats_p = policy.encoder(obs_pf)
                hx_seg = ppo_hx.new_zeros((1, num_segs, policy.gru_dim), dtype=torch.float32)
                if n_init > 0:
                    hx_seg[0].index_copy_(0, init_dst_t, ppo_hx[0].float().index_select(0, init_src_t))
                packed_in = PackedSequence(feats_p, bs_t, None, None)
                packed_out, _ = policy.gru(packed_in, hx_seg)
                h_p = policy.head_norm(packed_out.data)
                base_l, dart_l, ace_l, values_f = policy.compute_head_packed_cast(
                    h_p, obs_pf, torch.float32, map_ids_flat=map_p, map_zone_table=map_zone_table_dt
                )

            if is_v3_policy:
                ref_lp = _v3_ref_logp_jit(base_l, dart_l, ace_l, mask_p, act_p)
            else:
                logits_f = base_l.float().masked_fill(~mask_p, -1e9)
                ref_lp = F.log_softmax(logits_f, dim=-1).gather(-1, act_p.unsqueeze(-1)).squeeze(-1)

            ppo_ref_logp_flat.index_copy_(0, flat_src_t, ref_lp)
            ppo_val_flat.index_copy_(0, flat_src_t, values_f)

    def _finalize_vtrace_targets():
        # Convert (T_c, M) == (T_c, C, L) -> (T, L), compute full-horizon V-trace, scatter back to (T_c, M),
        # and anchor PPO proximal ratios at pi_t (ppo_logp <- ppo_ref_logp) so minibatch 0 starts at ratio == 1.0!
        with torch.no_grad():
            if C == 1:
                val_tl = ppo_val.view(T, L)
                mu_lp_tl = ppo_logp.view(T, L)
                ref_lp_tl = ppo_ref_logp.view(T, L)
            else:
                val_tl = ppo_val.view(T_c, C, L).transpose(0, 1).reshape(T, L)
                mu_lp_tl = ppo_logp.view(T_c, C, L).transpose(0, 1).reshape(T, L)
                ref_lp_tl = ppo_ref_logp.view(T_c, C, L).transpose(0, 1).reshape(T, L)
            vs_tl, adv_tl, s_kl, r_mean = _compute_vtrace_jit(
                ppo_rew,
                ppo_done,
                val_tl,
                ppo_next_val,
                mu_lp_tl,
                ref_lp_tl,
                args.gamma,
                args.gae_lambda,
                args.vtrace_rho_bar,
                args.vtrace_c_bar,
            )
            if C == 1:
                ppo_ret.copy_(vs_tl)
                ppo_adv.copy_(adv_tl)
            else:
                ppo_ret.view(T_c, C, L).copy_(vs_tl.view(C, T_c, L).transpose(0, 1))
                ppo_adv.view(T_c, C, L).copy_(adv_tl.view(C, T_c, L).transpose(0, 1))
            ppo_logp.copy_(ppo_ref_logp)
            stale_kl_acc.copy_(s_kl)
            vtrace_rho_acc.copy_(r_mean)

    def _run_packed_e2e_mb(mb_np: np.ndarray, done_cpu_src: np.ndarray, critic_warmup_flag: bool) -> torch.Tensor:
        nonlocal pack_ring_idx
        b_cur = int(len(mb_np))
        n_tok_cur = T_c * b_cur

        ps = pack_ring_idx
        pack_ring_idx = (ps + 1) % pack_slots
        if pack_used[ps]:
            pack_events[ps].synchronize()

        num_segs, n_init, max_len = btdb_env.build_packed_gru_plan_into(
            done_cpu_src,
            mb_np,
            np_pack_flat[ps, :n_tok_cur],
            np_pack_bs[ps, :T_c],
            np_pack_isrc[ps, :b_cur],
            np_pack_idst[ps, :b_cur],
        )
        flat_src_t = h_pack_flat[ps, :n_tok_cur].to(device, non_blocking=True)
        bs_t = h_pack_bs[ps, :max_len]
        if n_init > 0:
            init_src_t = h_pack_isrc[ps, :n_init].to(device, non_blocking=True)
            init_dst_t = h_pack_idst[ps, :n_init].to(device, non_blocking=True)
        pack_events[ps].record()
        pack_used[ps] = True

        optimizer.zero_grad(set_to_none=True)
        obs_p = ppo_obs_flat.index_select(0, flat_src_t)
        mask_p = ppo_mask_flat.index_select(0, flat_src_t)
        act_p = ppo_act_flat.index_select(0, flat_src_t)
        old_logp_p = ppo_logp_flat.index_select(0, flat_src_t)
        adv_p = ppo_adv_flat.index_select(0, flat_src_t)
        ret_p = ppo_ret_flat.index_select(0, flat_src_t)
        old_val_p = ppo_val_flat.index_select(0, flat_src_t)
        map_p = ppo_map_flat.index_select(0, flat_src_t) if ppo_map_flat is not None else None

        if use_bf16:
            feats_p = policy.encode_cast(obs_p, torch.bfloat16)
            w_bf = _gru_cast_weights(policy.gru, torch.bfloat16)
            hx_seg = ppo_hx.new_zeros((1, num_segs, policy.gru_dim), dtype=torch.bfloat16)
            if n_init > 0:
                hx_seg[0].index_copy_(0, init_dst_t, ppo_hx[0].index_select(0, init_src_t))
            gru_out_p, _ = torch._VF.gru(
                feats_p, bs_t, hx_seg, w_bf, policy.gru.bias,
                policy.gru.num_layers, policy.gru.dropout, policy.gru.training, policy.gru.bidirectional,
            )
            gdt = gru_out_p.dtype
            h_p = F.layer_norm(
                gru_out_p,
                (policy.gru_dim,),
                policy.head_norm.weight.to(gdt),
                policy.head_norm.bias.to(gdt),
                policy.head_norm.eps,
            )
            base_l, dart_l, ace_l, values_f = policy.compute_head_packed_cast(
                h_p, obs_p, gdt, map_ids_flat=map_p, map_zone_table=map_zone_table_dt
            )
        else:
            obs_pf = obs_p.float() if obs_p.dtype != torch.float32 else obs_p
            feats_p = policy.encoder(obs_pf)
            hx_seg = ppo_hx.new_zeros((1, num_segs, policy.gru_dim), dtype=torch.float32)
            if n_init > 0:
                hx_seg[0].index_copy_(0, init_dst_t, ppo_hx[0].float().index_select(0, init_src_t))
            packed_in = PackedSequence(feats_p, bs_t, None, None)
            packed_out, _ = policy.gru(packed_in, hx_seg)
            h_p = policy.head_norm(packed_out.data)
            base_l, dart_l, ace_l, values_f = policy.compute_head_packed_cast(
                h_p, obs_pf, torch.float32, map_ids_flat=map_p, map_zone_table=map_zone_table_dt
            )

        if is_v3_policy and use_bc_kl and ppo_bc_logp_flat is not None:
            bc_logp_p = ppo_bc_logp_flat.index_select(0, flat_src_t)
            loss, pg_d, vl_d, ent_d, kl_d, kl_bc_d = _ppo_loss_v3_bc_jit(
                base_l, dart_l, ace_l, values_f, mask_p, act_p, old_logp_p,
                adv_p, ret_p, old_val_p, bc_logp_p, args.clip_coef, args.clip_vloss,
                args.vf_coef, ent_coef_t, bc_kl_coef_t, dual_clip_coef,
            )
            bc_kl_acc.add_(kl_bc_d)
        elif is_v3_policy:
            loss, pg_d, vl_d, ent_d, kl_d = _ppo_loss_v3_jit(
                base_l, dart_l, ace_l, values_f, mask_p, act_p, old_logp_p,
                adv_p, ret_p, old_val_p, args.clip_coef, args.clip_vloss,
                args.vf_coef, ent_coef_t, dual_clip_coef,
            )
        else:
            loss, pg_d, vl_d, ent_d, kl_d = _ppo_loss_v2_jit(
                base_l, values_f, mask_p, act_p, old_logp_p,
                adv_p, ret_p, old_val_p, args.clip_coef, args.clip_vloss,
                args.vf_coef, ent_coef_t, dual_clip_coef,
            )

        loss.backward()
        if critic_warmup_flag:
            for p_nc in non_critic_params:
                p_nc.grad = None
            nn.utils.clip_grad_norm_(list(policy.critic.parameters()), 0.5)
        else:
            nn.utils.clip_grad_norm_(policy_params, 0.5)
        optimizer.step()

        pg_loss_acc.add_(pg_d)
        v_loss_acc.add_(vl_d)
        ent_acc.add_(ent_d)
        if args.target_kl > 0.0:
            epoch_kl_acc.add_(kl_d)
        return kl_d

    def _run_ppo_fallback_mb(mb_np: np.ndarray, slot: int):
        seq_perm_gpu[:seqs_per_mb].copy_(h_meta_all[slot, :seqs_per_mb], non_blocking=True)
        mb_seqs = seq_perm_gpu[:seqs_per_mb]
        mb_done_cpu = pending_ppo_done_cpu[:, mb_np] if use_async_ppo else ppo_prev_done_cpu[:, mb_np]
        new_logp, ent, new_val = policy.evaluate_sequence(
            ppo_obs.index_select(1, mb_seqs),
            ppo_mask.index_select(1, mb_seqs),
            ppo_act.index_select(1, mb_seqs),
            ppo_prev_done.index_select(1, mb_seqs),
            ppo_hx.index_select(1, mb_seqs),
            done_cpu=mb_done_cpu,
            use_bf16=use_bf16,
            map_ids_seq=(ppo_map_ids.index_select(1, mb_seqs) if ppo_map_ids is not None else None),
            map_zone_table=map_zone_table_dt,
        )
        log_ratio = (new_logp - ppo_logp.index_select(1, mb_seqs)).clamp(-20.0, 20.0)
        ratio = log_ratio.exp()
        mb_adv = ppo_adv.index_select(1, mb_seqs)
        mb_ret = ppo_ret.index_select(1, mb_seqs)
        pg_loss = torch.max(
            -mb_adv * ratio,
            -mb_adv * ratio.clamp(1.0 - args.clip_coef, 1.0 + args.clip_coef),
        ).mean()
        if args.clip_vloss:
            mb_old_val = ppo_val.index_select(1, mb_seqs)
            v_clipped = mb_old_val + (new_val - mb_old_val).clamp(-args.clip_coef, args.clip_coef)
            v_loss = 0.5 * torch.max((new_val - mb_ret) ** 2, (v_clipped - mb_ret) ** 2).mean()
        else:
            v_loss = 0.5 * ((new_val - mb_ret) ** 2).mean()
        ent_mean = ent.mean()
        loss = pg_loss + args.vf_coef * v_loss - ent_coef_t * ent_mean
        optimizer.zero_grad(set_to_none=False)
        loss.backward()
        nn.utils.clip_grad_norm_(policy_params, 0.5)
        optimizer.step()
        pg_loss_acc.add_(pg_loss.detach())
        v_loss_acc.add_(v_loss.detach())
        ent_acc.add_(ent_mean.detach())
        if args.target_kl > 0.0:
            epoch_kl_acc.add_(((ratio.detach() - 1.0) - log_ratio.detach()).mean())
        if use_cuda and use_ppo_graph:
            # Release rare eager-fallback default-pool buffers so they never sit alongside the CUDA Graph pool
            del new_logp, ent, new_val, log_ratio, ratio, mb_adv, mb_ret, pg_loss, v_loss, ent_mean, loss
            torch.cuda.empty_cache()

    has_pending_ppo = False
    pending_in_critic_warmup = False
    pending_ppo_done_cpu = np.zeros((T_c, M), dtype=np.bool_)
    vtrace_seq_arange = np.arange(M, dtype=np.int64) if use_async_vtrace else None
    vtrace_slices: list[np.ndarray] = (
        [vtrace_seq_arange[start : start + seqs_per_mb] for start in range(0, M, seqs_per_mb)]
        if use_async_vtrace
        else []
    )
    vtrace_sched_steps: list[int] = []
    vtrace_cursor = 0
    vtrace_active = False
    vtrace_finalized = True
    async_ppo_updates_done = 0
    ppo_plan: list[tuple[int, int, int, bool, np.ndarray]] = []
    ppo_sched_steps: list[int] = []
    ppo_cursor = 0
    ppo_mbs_done_async = 0
    ppo_kl_stopped = False
    mb_kl_checked_async = 0

    def _begin_async_ppo_from_pending():
        nonlocal ppo_plan, ppo_sched_steps, ppo_cursor, ppo_mbs_done_async, ppo_kl_stopped, mb_kl_checked_async
        nonlocal vtrace_sched_steps, vtrace_cursor, vtrace_active, vtrace_finalized
        ppo_plan = []
        slot = 0
        for ep_i in range(args.ppo_epochs):
            np_perm[ep_i] = np.random.permutation(M)
            for mb_i, start in enumerate(range(0, M, seqs_per_mb)):
                mb_np = np_perm[ep_i, start : start + seqs_per_mb]
                if use_packed_e2e_ppo:
                    ppo_plan.append((ep_i, mb_i, slot, True, mb_np))
                else:
                    row = np_meta_all[slot]
                    row[:seqs_per_mb] = mb_np
                    ok = _fill_shifted_reset_plan(
                        pending_ppo_done_cpu[:, mb_np],
                        k_reset,
                        row[seqs_per_mb : seqs_per_mb + k_reset],
                        row[seqs_per_mb + k_reset :],
                    )
                    ppo_plan.append((ep_i, mb_i, slot, ok, mb_np))
                slot += 1
        # First async PPO pass trains on rollout 1 collected by identical policy (0-step lag);
        # all subsequent passes have 1-update lag -> run V-trace pre-pass across rollout steps 0..vt_span!
        vtrace_active = use_async_vtrace and (async_ppo_updates_done > 0)
        vtrace_cursor = 0
        vtrace_finalized = not vtrace_active
        total_p = max(1, len(ppo_plan))
        if vtrace_active:
            n_vt = max(1, len(vtrace_slices))
            vt_span = max(1, T // 5)
            vtrace_sched_steps = [(k * vt_span) // n_vt for k in range(len(vtrace_slices))]
            ppo_start_step = vt_span + 1
            ppo_span = max(1, (T - 2) - ppo_start_step)
            ppo_sched_steps = [ppo_start_step + (k * ppo_span) // total_p for k in range(len(ppo_plan))]
        else:
            vtrace_sched_steps = []
            ppo_sched_steps = [(k * max(1, T - 2)) // total_p for k in range(len(ppo_plan))]
        ppo_cursor = 0
        ppo_mbs_done_async = 0
        ppo_kl_stopped = False
        mb_kl_checked_async = 0
        policy.train()
        with torch.cuda.stream(ppo_stream):
            ppo_stream.wait_event(gae_done_event)
            pg_loss_acc.zero_()
            v_loss_acc.zero_()
            ent_acc.zero_()
            bc_kl_acc.zero_()
            if not vtrace_active:
                stale_kl_acc.zero_()
                vtrace_rho_acc.fill_(1.0)

    def _pump_async_ppo(cur_step: int, drain: bool = False):
        nonlocal ppo_cursor, ppo_mbs_done_async, ppo_kl_stopped, mb_kl_checked_async
        nonlocal vtrace_cursor, vtrace_finalized
        if (not has_pending_ppo) or ppo_kl_stopped:
            return
        with torch.cuda.stream(ppo_stream):
            # Stage 1: Incremental no-grad V-trace reference pass on pi_t (spread across early rollout steps)
            if vtrace_active and not vtrace_finalized:
                while vtrace_cursor < len(vtrace_slices) and (drain or vtrace_sched_steps[vtrace_cursor] <= cur_step):
                    _run_vtrace_ref_slice(vtrace_slices[vtrace_cursor], pending_ppo_done_cpu)
                    vtrace_cursor += 1
                if vtrace_cursor >= len(vtrace_slices):
                    _finalize_vtrace_targets()
                    vtrace_finalized = True
                else:
                    return

            # Stage 2: PPO minibatches with zero-stall minibatch-level KL early stopping (works even at ep=1!)
            while ppo_cursor < len(ppo_plan) and (drain or ppo_sched_steps[ppo_cursor] <= cur_step):
                ep_i, mb_i, slot, ok, mb_np = ppo_plan[ppo_cursor]
                if use_packed_e2e_ppo and args.target_kl > 0.0:
                    while mb_kl_checked_async < ppo_mbs_done_async:
                        if not mb_kl_events[mb_kl_checked_async].query():
                            break
                        if h_mb_kl[mb_kl_checked_async].item() > args.target_kl:
                            ppo_kl_stopped = True
                            ppo_cursor = len(ppo_plan)
                            break
                        mb_kl_checked_async += 1
                    if ppo_kl_stopped:
                        break
                if mb_i == 0 and ep_i > 0 and args.target_kl > 0.0:
                    if kl_events[ep_i - 1].query():
                        if (h_epoch_kl[ep_i - 1].item() / num_mbs_per_epoch) > args.target_kl:
                            ppo_kl_stopped = True
                            ppo_cursor = len(ppo_plan)
                            break
                if mb_i == 0:
                    epoch_kl_acc.zero_()
                if use_packed_e2e_ppo:
                    kl_d = _run_packed_e2e_mb(mb_np, pending_ppo_done_cpu, pending_in_critic_warmup)
                    if args.target_kl > 0.0:
                        h_mb_kl[slot].copy_(kl_d, non_blocking=True)
                        mb_kl_events[slot].record(ppo_stream)
                elif ok:
                    g_ppo.d_meta.copy_(h_meta_all[slot], non_blocking=True)
                    g_ppo.replay()
                else:
                    _run_ppo_fallback_mb(mb_np, slot)
                ppo_mbs_done_async += 1
                if args.target_kl > 0.0 and mb_i == num_mbs_per_epoch - 1:
                    h_epoch_kl[ep_i].copy_(epoch_kl_acc, non_blocking=True)
                    kl_events[ep_i].record(ppo_stream)
                ppo_cursor += 1

    try:
        if use_async_ppo:
            torch.cuda.synchronize()
        for update in range(start_update, args.total_updates + 1):
            if not exploiter_mode and not fixed_bot_mode and not in_self_play and update > args.curriculum_updates:
                if use_async_ppo and has_pending_ppo:
                    _pump_async_ppo(T, drain=True)
                    ppo_stream.synchronize()
                    has_pending_ppo = False
                    async_ppo_updates_done = 0
                in_self_play = True
                snap_path = ckpt_dir / f"league_gru_u{update:05d}.pt"
                snap_sd = _snapshot_cpu_state_dict(policy)
                async_save_ckpt({"model": snap_sd, "update": update}, snap_path)
                league_paths.append(snap_path)
                league_wr[snap_path] = 0.50
                _put_league_cache(snap_path, snap_sd)
                _copy_state_inplace(opp_inf, list(policy.state_dict().values()), non_blocking=use_cuda)
                if use_map_table:
                    opp_inf.refresh_zone_key_cache(map_zone_table_dt)
                active_opp_path = None
                opp_is_self = True
                for e in envs:
                    e.set_mode(league_mode)
                setup_p1_and_reset()
                print(
                    f"\n>>> Switching to PFSP {'PURE NEURAL' if args.pure_selfplay else 'MIXED LEAGUE'} SELF-PLAY at update {update} <<<\n"
                )

            if not exploiter_mode and in_self_play and update % args.league_save_every == 0:
                if use_async_ppo and has_pending_ppo:
                    _pump_async_ppo(T, drain=True)
                    ppo_stream.synchronize()
                snap_path = ckpt_dir / f"league_gru_u{update:05d}.pt"
                snap_sd = _snapshot_cpu_state_dict(policy)
                async_save_ckpt({"model": snap_sd, "update": update}, snap_path)
                if snap_path not in league_wr:
                    league_paths.append(snap_path)
                    league_wr[snap_path] = 0.50
                _put_league_cache(snap_path, snap_sd)

            if not exploiter_mode and in_self_play and update % 8 == 0 and league_paths:
                # Record EMA win rate against previous sampled league opponent (AlphaStar PFSP!)
                if active_opp_path is not None and opp_ep_count >= 4:
                    batch_wr = opp_ep_wins / opp_ep_count
                    old_wr = league_wr.get(active_opp_path, 0.50)
                    league_wr[active_opp_path] = 0.75 * old_wr + 0.25 * batch_wr
                opp_ep_wins = 0.0
                opp_ep_count = 0

                if (not dual_sp) and random.random() < 0.45:
                    active_opp_path = None
                    opp_is_self = True
                    if use_async_ppo:
                        with torch.cuda.stream(rollout_stream):
                            _copy_state_inplace(opp_inf, list(pol_inf.state_dict().values()), non_blocking=True)
                            if use_map_table:
                                opp_inf.refresh_zone_key_cache(map_zone_table_dt)
                    else:
                        _copy_state_inplace(opp_inf, list(policy.state_dict().values()), non_blocking=use_cuda)
                        if use_map_table:
                            opp_inf.refresh_zone_key_cache(map_zone_table_dt)
                else:
                    # PFSP weighting: (1 - win_rate)^2 + 0.05 focuses training on toughest opponents & exploiters
                    weights = [((1.0 - league_wr.get(p, 0.50)) ** 2) + 0.05 for p in league_paths]
                    pick = random.choices(league_paths, weights=weights, k=1)[0]
                    active_opp_path = pick
                    opp_is_self = False
                    cached = league_cache.get(pick)
                    if cached is None:
                        sd = torch.load(pick, map_location="cpu", weights_only=False)["model"]
                        cached = _put_league_cache(pick, sd)
                        del sd
                    else:
                        league_cache.move_to_end(pick)
                    if use_async_ppo:
                        with torch.cuda.stream(rollout_stream):
                            _copy_state_inplace(opp_inf, cached, non_blocking=True)
                            if use_map_table:
                                opp_inf.refresh_zone_key_cache(map_zone_table_dt)
                    else:
                        _copy_state_inplace(opp_inf, cached, non_blocking=use_cuda)
                        if use_map_table:
                            opp_inf.refresh_zone_key_cache(map_zone_table_dt)

            if args.fresh_schedule:
                progress = min(1.0, (update - start_update + 1) / max(1, args.total_updates - start_update + 1))
            else:
                progress = min(1.0, update / max(1, args.total_updates))
            shaping_w = max(args.shaping_end, args.shaping_start - (args.shaping_start - args.shaping_end) * progress)
            for e in envs:
                e.set_shaping_weight(shaping_w)

            # Optional critic-only warmup (freezes trunk+actor for first N updates on BC->PPO handoff)
            # followed by linear LR warmup (0.05*lr -> lr) before cosine decay!
            u_done = update - start_update + 1
            in_critic_warmup = (args.critic_warmup_updates > 0) and (u_done <= args.critic_warmup_updates)
            if in_critic_warmup:
                lr_now = float(max(args.lr * 3.0, 3.0e-4))
            else:
                u_eff = u_done - max(0, args.critic_warmup_updates)
                if args.lr_warmup_updates > 0 and u_eff <= args.lr_warmup_updates:
                    warm_frac = (u_eff - 1) / max(1, args.lr_warmup_updates - 1) if args.lr_warmup_updates > 1 else 1.0
                    lr_now = float(args.lr * (0.05 + 0.95 * warm_frac))
                else:
                    if args.fresh_schedule and (args.lr_warmup_updates > 0 or args.critic_warmup_updates > 0):
                        decay_den = max(1, (args.total_updates - start_update + 1) - args.critic_warmup_updates - args.lr_warmup_updates)
                        decay_prog = min(1.0, max(0, u_eff - args.lr_warmup_updates) / decay_den)
                    else:
                        decay_prog = progress
                    cos_mult = 0.5 * (1.0 + np.cos(np.pi * decay_prog))
                    lr_now = float(args.lr * (0.12 + 0.88 * cos_mult))
            ent_coef_now = float(args.ent_coef_end + (args.ent_coef - args.ent_coef_end) * (1.0 - progress))
            bc_kl_coef_now = (
                float(args.bc_kl_coef_end + (args.bc_kl_coef - args.bc_kl_coef_end) * (1.0 - progress))
                if use_bc_kl
                else 0.0
            )

            if use_async_ppo:
                # Start PPO for previous rollout on ppo_stream CONCURRENTLY with current rollout on CPU + rollout_stream!
                if has_pending_ppo:
                    _begin_async_ppo_from_pending()
                else:
                    with torch.cuda.stream(rollout_stream):
                        _copy_state_inplace(pol_inf, list(policy.state_dict().values()), non_blocking=True)
                        if use_map_table:
                            pol_inf.refresh_zone_key_cache(map_zone_table_dt)

                with torch.cuda.stream(rollout_stream):
                    for h in range(H_halves):
                        step_idx_list[h].zero_()

                use_same_graph = opp_is_self and (not exploiter_mode)
                if H_halves == 2:
                    with torch.cuda.stream(rollout_stream):
                        _launch_gpu_half(0, 0, use_same_graph)
                    d2h_events[0].synchronize()
                    step_worker.start(0)
                    _pump_async_ppo(0)

                    for step in range(T):
                        with torch.cuda.stream(rollout_stream):
                            _launch_gpu_half(1, step, use_same_graph)
                        # Join CPU worker BEFORE syncing d2h_events so the main thread sleeps cleanly on OS futex
                        # instead of 100%-CPU busy-spinning inside WDDM cudaEventSynchronize!
                        dc0 = step_worker.join()
                        d2h_events[1].synchronize()
                        step_worker.start(1)
                        with torch.cuda.stream(rollout_stream):
                            _finish_half_step(0, step, dc0)
                        if step + 1 < T:
                            with torch.cuda.stream(rollout_stream):
                                _launch_gpu_half(0, step + 1, use_same_graph)
                            # Queue scheduled PPO minibatch on lower-priority ppo_stream while CPU steps Half 1!
                            _pump_async_ppo(step + 1)
                            dc1 = step_worker.join()
                            d2h_events[0].synchronize()
                            step_worker.start(0)
                            with torch.cuda.stream(rollout_stream):
                                _finish_half_step(1, step, dc1)
                        else:
                            _pump_async_ppo(T, drain=False)
                            dc1 = step_worker.join()
                            with torch.cuda.stream(rollout_stream):
                                _finish_half_step(1, step, dc1)
                else:
                    for step in range(T):
                        with torch.cuda.stream(rollout_stream):
                            _launch_gpu_half(0, step, use_same_graph)
                        d2h_events[0].synchronize()
                        # Launch scheduled PPO minibatch on ppo_stream right before CPU env step so GPU & CPU overlap 100%!
                        _pump_async_ppo(step)
                        dc0 = _step_env_half(0)
                        with torch.cuda.stream(rollout_stream):
                            _finish_half_step(0, step, dc0)

                total_env_steps += T * L

                # Drain any remaining minibatches from previous rollout's PPO before overwriting ppo_* buffers
                if has_pending_ppo:
                    _pump_async_ppo(T, drain=True)
                    ppo_done_event.record(ppo_stream)
                    rollout_stream.wait_event(ppo_done_event)
                    mbs_done = ppo_mbs_done_async
                    async_ppo_updates_done += 1
                else:
                    mbs_done = 0

                with torch.cuda.stream(rollout_stream):
                    # Copy rollout -> ppo_* & compute bootstrap next_val while pol_inf STILL matches behavior hx0!
                    buf_rew.copy_(h_buf_rew, non_blocking=True)
                    buf_done.copy_(h_buf_done, non_blocking=True)
                    g_gae.replay()
                    # Now sync updated weights to BF16 rollout mirror + set LR/entropy/BC-KL for the upcoming PPO pass
                    _copy_state_inplace(pol_inf, list(policy.state_dict().values()), non_blocking=True)
                    if use_map_table:
                        pol_inf.refresh_zone_key_cache(map_zone_table_dt)
                    lr_t.fill_(lr_now)
                    ent_coef_t.fill_(ent_coef_now)
                    if use_bc_kl:
                        bc_kl_coef_t.fill_(bc_kl_coef_now)
                    gae_done_event.record(rollout_stream)

                if C == 1:
                    np.copyto(pending_ppo_done_cpu, buf_prev_done_cpu.reshape(T, L))
                else:
                    np.copyto(
                        pending_ppo_done_cpu,
                        buf_prev_done_cpu.reshape(C, T_c, L).transpose(1, 0, 2).reshape(T_c, M),
                    )
                pending_in_critic_warmup = in_critic_warmup
                has_pending_ppo = True

                # On the final update, drain the last rollout's PPO synchronously so latest_gru.pt has all updates!
                if update == args.total_updates:
                    _begin_async_ppo_from_pending()
                    _pump_async_ppo(T, drain=True)
                    ppo_done_event.record(ppo_stream)
                    ppo_stream.synchronize()
                    mbs_done = ppo_mbs_done_async
                    async_ppo_updates_done += 1
                    has_pending_ppo = False
            else:
                if use_cuda:
                    lr_t.fill_(lr_now)
                    ent_coef_t.fill_(ent_coef_now)
                    if use_bc_kl:
                        bc_kl_coef_t.fill_(bc_kl_coef_now)
                else:
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr_now

                # Sync pre-cast rollout mirror once per update (~0.03 ms)
                if use_cuda:
                    _copy_state_inplace(pol_inf, list(policy.state_dict().values()), non_blocking=True)
                    if use_map_table:
                        pol_inf.refresh_zone_key_cache(map_zone_table_dt)
                    for h in range(H_halves):
                        step_idx_list[h].zero_()

                # 1. Collect recurrent rollout
                policy.eval()
                use_same_graph = opp_is_self and (not exploiter_mode)
                if use_cuda and H_halves == 2:
                    # Double-buffered 2-half CPU/GPU pipeline: CPU steps half A while GPU runs half B!
                    _launch_gpu_half(0, 0, use_same_graph)
                    d2h_events[0].synchronize()
                    step_worker.start(0)

                    for step in range(T):
                        _launch_gpu_half(1, step, use_same_graph)
                        # Join CPU worker BEFORE syncing d2h_events so the main thread sleeps cleanly on OS futex
                        # instead of 100%-CPU busy-spinning inside WDDM cudaEventSynchronize and stealing a core from Rayon!
                        dc0 = step_worker.join()
                        d2h_events[1].synchronize()
                        step_worker.start(1)
                        _finish_half_step(0, step, dc0)
                        if step + 1 < T:
                            _launch_gpu_half(0, step + 1, use_same_graph)
                            dc1 = step_worker.join()
                            d2h_events[0].synchronize()
                            step_worker.start(0)
                            _finish_half_step(1, step, dc1)
                        else:
                            dc1 = step_worker.join()
                            _finish_half_step(1, step, dc1)
                elif use_cuda:
                    for step in range(T):
                        _launch_gpu_half(0, step, use_same_graph)
                        d2h_events[0].synchronize()
                        dc0 = _step_env_half(0)
                        _finish_half_step(0, step, dc0)
                else:
                    pack = packs[0]
                    n_ext_0 = n_ext_list[0]
                    for step in range(T):
                        buf_prev_done_cpu[step, 0] = prev_done_cpu_list[0]
                        if (step % T_c) == 0:
                            buf_chunk_hx[step // T_c, 0].copy_(hx0_list[0][0])
                        buf_obs[step, 0].copy_(pack.d_o0)
                        buf_mask[step, 0].copy_(pack.d_m0)
                        buf_prev_done[step, 0].copy_(pack.d_done)
                        with torch.no_grad():
                            act0, logp0, val0, next_hx0 = policy.act_step(pack.d_o0, pack.d_m0, hx0_list[0], pack.d_done)
                            hx0_list[0].copy_(next_hx0)
                            buf_act[step, 0].copy_(act0)
                            buf_logp[step, 0].copy_(logp0)
                            buf_val[step, 0].copy_(val0)
                            np_acts_list[0][:N_h] = act0.numpy()
                            if n_ext_0 > 0:
                                opp_dn = pack.d_done.index_select(0, ext_idx_t_list[0])
                                act1, next_hx1 = opp_inf.act_only_step(pack.d_o1, pack.d_m1, hx1_list[0], opp_dn)
                                hx1_list[0].copy_(next_hx1)
                                np_acts_list[0][N_h : N_h + n_ext_0] = act1.numpy()
                        dc0 = _step_env_half(0)
                        _finish_half_step(0, step, dc0)

                total_env_steps += T * L

                # Copy all T rewards & dones to GPU in 2 single transfers (instead of 2*T per-step copies!)
                buf_rew.copy_(h_buf_rew, non_blocking=use_cuda)
                buf_done.copy_(h_buf_done, non_blocking=use_cuda)

                # 2. Compute GAE + reshape (T, N) -> (T_c, M)
                if use_cuda:
                    g_gae.replay()
                else:
                    with torch.no_grad():
                        next_val = policy.value_step(packs[0].d_o0, hx0_list[0], packs[0].d_done)
                        returns_2d, adv_2d = _compute_gae_eager(
                            buf_rew.view(T, N), buf_val.view(T, N), buf_done.view(T, N), next_val, args.gamma, args.gae_lambda
                        )
                        ppo_hx[0].copy_(buf_chunk_hx.view(M, -1))
                        if C == 1:
                            ppo_obs.copy_(buf_obs.view(T, N, obs_dim))
                            ppo_mask.copy_(buf_mask.view(T, N, num_actions))
                            ppo_act.copy_(buf_act.view(T, N))
                            ppo_logp.copy_(buf_logp.view(T, N))
                            ppo_prev_done.copy_(buf_prev_done.view(T, N))
                            ppo_val.copy_(buf_val.view(T, N))
                            ppo_ret.copy_(returns_2d)
                            ppo_adv.copy_(adv_2d)
                        else:
                            ppo_obs.view(T_c, C, N, obs_dim).copy_(buf_obs.view(C, T_c, N, obs_dim).transpose(0, 1))
                            ppo_mask.view(T_c, C, N, num_actions).copy_(buf_mask.view(C, T_c, N, num_actions).transpose(0, 1))
                            ppo_act.view(T_c, C, N).copy_(buf_act.view(C, T_c, N).transpose(0, 1))
                            ppo_logp.view(T_c, C, N).copy_(buf_logp.view(C, T_c, N).transpose(0, 1))
                            ppo_prev_done.view(T_c, C, N).copy_(buf_prev_done.view(C, T_c, N).transpose(0, 1))
                            ppo_val.view(T_c, C, N).copy_(buf_val.view(C, T_c, N).transpose(0, 1))
                            ppo_ret.view(T_c, C, N).copy_(returns_2d.view(C, T_c, N).transpose(0, 1))
                            ppo_adv.view(T_c, C, N).copy_(adv_2d.view(C, T_c, N).transpose(0, 1))

                if C == 1:
                    ppo_prev_done_cpu = np.ascontiguousarray(buf_prev_done_cpu.reshape(T, L))
                else:
                    ppo_prev_done_cpu = np.ascontiguousarray(
                        buf_prev_done_cpu.reshape(C, T_c, L).transpose(1, 0, 2).reshape(T_c, M)
                    )

                # 3. Sequence-chunked Recurrent PPO update over sequence minibatches
                policy.train()
                pg_loss_acc.zero_()
                v_loss_acc.zero_()
                ent_acc.zero_()
                bc_kl_acc.zero_()
                kl_exceeded = False
                mbs_done = 0
                meta_slot = 0
                mb_kl_checked_sync = 0

                for epoch_idx in range(args.ppo_epochs):
                    if kl_exceeded:
                        break
                    np_perm[epoch_idx] = np.random.permutation(M)
                    epoch_kl_acc.zero_()

                    if use_packed_e2e_ppo:
                        for start in range(0, M, seqs_per_mb):
                            if args.target_kl > 0.0:
                                while mb_kl_checked_sync < mbs_done:
                                    if not mb_kl_events[mb_kl_checked_sync].query():
                                        break
                                    if h_mb_kl[mb_kl_checked_sync].item() > args.target_kl:
                                        kl_exceeded = True
                                        break
                                    mb_kl_checked_sync += 1
                                if kl_exceeded:
                                    break
                            mb_np = np_perm[epoch_idx, start : start + seqs_per_mb]
                            kl_d = _run_packed_e2e_mb(mb_np, ppo_prev_done_cpu, in_critic_warmup)
                            if args.target_kl > 0.0:
                                h_mb_kl[mbs_done].copy_(kl_d, non_blocking=True)
                                mb_kl_events[mbs_done].record()
                            mbs_done += 1
                    elif use_ppo_graph:
                        for mb_i, start in enumerate(range(0, M, seqs_per_mb)):
                            mb_np = np_perm[epoch_idx, start : start + seqs_per_mb]
                            mb_done_cpu = ppo_prev_done_cpu[:, mb_np]
                            row = np_meta_all[meta_slot]
                            row[:seqs_per_mb] = mb_np
                            ok = _fill_shifted_reset_plan(
                                mb_done_cpu,
                                k_reset,
                                row[seqs_per_mb : seqs_per_mb + k_reset],
                                row[seqs_per_mb + k_reset :],
                            )
                            if ok:
                                g_ppo.d_meta.copy_(h_meta_all[meta_slot], non_blocking=True)
                                g_ppo.replay()
                            else:
                                _run_ppo_fallback_mb(mb_np, meta_slot)
                            meta_slot += 1
                            mbs_done += 1
                    else:
                        seq_perm_gpu.copy_(h_perm[epoch_idx], non_blocking=use_cuda)
                        for start in range(0, M, seqs_per_mb):
                            mb_seqs = seq_perm_gpu[start : start + seqs_per_mb]
                            mb_np = np_perm[epoch_idx, start : start + seqs_per_mb]
                            new_logp, ent, new_val = policy.evaluate_sequence(
                                ppo_obs.index_select(1, mb_seqs),
                                ppo_mask.index_select(1, mb_seqs),
                                ppo_act.index_select(1, mb_seqs),
                                ppo_prev_done.index_select(1, mb_seqs),
                                ppo_hx.index_select(1, mb_seqs),
                                done_cpu=ppo_prev_done_cpu[:, mb_np],
                                use_bf16=use_bf16,
                                map_ids_seq=(ppo_map_ids.index_select(1, mb_seqs) if ppo_map_ids is not None else None),
                                map_zone_table=map_zone_table_dt,
                            )
                            log_ratio = new_logp - ppo_logp.index_select(1, mb_seqs)
                            ratio = log_ratio.exp()
                            mb_adv = ppo_adv.index_select(1, mb_seqs)
                            mb_ret = ppo_ret.index_select(1, mb_seqs)
                            pg1 = -mb_adv * ratio
                            pg2 = -mb_adv * ratio.clamp(1.0 - args.clip_coef, 1.0 + args.clip_coef)
                            pg_loss = torch.max(pg1, pg2).mean()
                            if args.clip_vloss:
                                mb_old_val = ppo_val.index_select(1, mb_seqs)
                                v_clipped = mb_old_val + (new_val - mb_old_val).clamp(-args.clip_coef, args.clip_coef)
                                v_loss = 0.5 * torch.max((new_val - mb_ret) ** 2, (v_clipped - mb_ret) ** 2).mean()
                            else:
                                v_loss = 0.5 * ((new_val - mb_ret) ** 2).mean()
                            ent_mean = ent.mean()
                            loss = pg_loss + args.vf_coef * v_loss - ent_coef_now * ent_mean
                            optimizer.zero_grad(set_to_none=True)
                            loss.backward()
                            if in_critic_warmup:
                                for p_nc in non_critic_params:
                                    p_nc.grad = None
                                nn.utils.clip_grad_norm_(list(policy.critic.parameters()), 0.5)
                            else:
                                nn.utils.clip_grad_norm_(policy_params, 0.5)
                            optimizer.step()
                            pg_loss_acc.add_(pg_loss.detach())
                            v_loss_acc.add_(v_loss.detach())
                            ent_acc.add_(ent_mean.detach())
                            mbs_done += 1
                            if args.target_kl > 0.0:
                                epoch_kl_acc.add_(((ratio.detach() - 1.0) - log_ratio.detach()).mean())

                    if args.target_kl > 0.0 and (epoch_idx + 1 < args.ppo_epochs):
                        if (epoch_kl_acc.item() / num_mbs_per_epoch) > args.target_kl:
                            kl_exceeded = True

            should_log = (update % args.log_every == 0) or (update == args.total_updates)
            now_perf = time.perf_counter()
            status_interval = 2.0 if use_async_ppo else 0.5
            should_status = should_log or ((now_perf - last_status_t) >= status_interval)
            if should_status:
                if use_async_ppo:
                    ppo_done_event.synchronize()
                elapsed = now_perf - t_start
                sps = total_env_steps / max(1e-6, elapsed)
                win_rate = 100.0 * (sum(recent_wins) / len(recent_wins)) if recent_wins else 0.0
                avg_rnd = (sum(recent_rounds) / len(recent_rounds)) if recent_rounds else 0.0
                phase = "EXPLOIT" if exploiter_mode else ("LEAGUE" if in_self_play else "CURRIC")
                pg_m, vf_m, ent_m, bc_kl_m = (
                    torch.stack((pg_loss_acc, v_loss_acc, ent_acc, bc_kl_acc)).div_(max(1, mbs_done)).cpu().tolist()
                )
                if should_log:
                    pgain_str = f" | pgain={policy.ptr_gain.item():.2f}" if isinstance(policy, UniversalDFAGruPolicy) else ""
                    bckl_str = f" | kl_bc={bc_kl_m:.3f}(c={bc_kl_coef_now:.4f})" if use_bc_kl else ""
                    vt_str = ""
                    if use_async_vtrace:
                        vt_kl_m, vt_rho_m = torch.stack((stale_kl_acc, vtrace_rho_acc)).cpu().tolist()
                        vt_str = f" | vt_kl={vt_kl_m:.4f} rho={vt_rho_m:.3f} mb={mbs_done}/{total_mbs_cap}"
                    print(
                        f"[{phase}] upd={update:04d}/{args.total_updates} | steps={total_env_steps:8d} | "
                        f"SPS={sps:6.0f} ({sps*args.frame_skip/getattr(btdb_env, 'TICK_HZ', 20.0):5.0f}x RT) | "
                        f"win={win_rate:5.1f}% | avgR={avg_rnd:4.1f} | "
                        f"pg={pg_m:+.4f} vf={vf_m:.3f} ent={ent_m:.2f} | "
                        f"shape={shaping_w:.2f}{pgain_str}{bckl_str}{vt_str}",
                        flush=True,
                    )
                _write_live_status(
                    update, sps, win_rate, avg_rnd, pg_m, vf_m, ent_m, phase,
                    done_flag=(update == args.total_updates),
                )
                last_status_t = now_perf

            if (
                exploiter_mode
                and args.exploiter_out
                and len(recent_wins) >= 50
                and ((update - start_update + 1) >= 100 or update == args.total_updates)
                and (update % 50 == 0 or update == args.total_updates)
            ):
                cur_wr = 100.0 * (sum(recent_wins) / len(recent_wins))
                if cur_wr >= best_exploit_wr:
                    best_exploit_wr = cur_wr
                    if use_async_ppo:
                        ppo_done_event.synchronize()
                    async_save_ckpt(
                        {
                            "model": _snapshot_cpu_state_dict(policy),
                            "optimizer": _snapshot_cpu_optimizer_dict(optimizer),
                            "update": update,
                            "win_rate": cur_wr,
                        },
                        Path(args.exploiter_out),
                    )
                if (
                    args.exploiter_stop_wr > 0.0
                    and (update - start_update + 1) >= 200
                    and len(recent_wins) >= 150
                    and cur_wr >= args.exploiter_stop_wr
                ):
                    exploit_stop_streak += 1
                    if exploit_stop_streak >= max(1, args.exploiter_stop_streak):
                        if use_async_ppo:
                            ppo_done_event.synchronize()
                        elapsed = time.perf_counter() - t_start
                        sps = total_env_steps / max(1e-6, elapsed)
                        avg_rnd = (sum(recent_rounds) / len(recent_rounds)) if recent_rounds else 0.0
                        pg_m, vf_m, ent_m = (
                            torch.stack((pg_loss_acc, v_loss_acc, ent_acc)).div_(max(1, mbs_done)).cpu().tolist()
                        )
                        print(
                            f"[EXPLOIT] EARLY-STOP upd={update:04d}/{args.total_updates} | steps={total_env_steps:8d} | "
                            f"SPS={sps:6.0f} | win={cur_wr:5.1f}% (>={args.exploiter_stop_wr:.1f}% x{exploit_stop_streak}) | "
                            f"avgR={avg_rnd:4.1f} ent={ent_m:.2f}",
                            flush=True,
                        )
                        _write_live_status(
                            update, sps, cur_wr, avg_rnd, pg_m, vf_m, ent_m, "EXPLOIT", done_flag=True,
                        )
                        break
                elif args.exploiter_stop_wr > 0.0 and (update - start_update + 1) >= 200:
                    exploit_stop_streak = 0
                if (
                    args.exploiter_fail_wr > 0.0
                    and (update - start_update + 1) >= max(250, int(0.40 * (args.total_updates - start_update + 1)))
                    and len(recent_wins) >= 150
                    and cur_wr < args.exploiter_fail_wr
                    and best_exploit_wr < (args.exploiter_fail_wr + 10.0)
                ):
                    if use_async_ppo:
                        ppo_done_event.synchronize()
                    elapsed = time.perf_counter() - t_start
                    sps = total_env_steps / max(1e-6, elapsed)
                    avg_rnd = (sum(recent_rounds) / len(recent_rounds)) if recent_rounds else 0.0
                    pg_m, vf_m, ent_m = (
                        torch.stack((pg_loss_acc, v_loss_acc, ent_acc)).div_(max(1, mbs_done)).cpu().tolist()
                    )
                    print(
                        f"[EXPLOIT] FAST-FAIL upd={update:04d}/{args.total_updates} | steps={total_env_steps:8d} | "
                        f"SPS={sps:6.0f} | win={cur_wr:5.1f}% (<{args.exploiter_fail_wr:.1f}%, peak={best_exploit_wr:.1f}%) | "
                        f"avgR={avg_rnd:4.1f} ent={ent_m:.2f}",
                        flush=True,
                    )
                    _write_live_status(
                        update, sps, cur_wr, avg_rnd, pg_m, vf_m, ent_m, "EXPLOIT", done_flag=True,
                    )
                    break
            elif not exploiter_mode and (update % args.save_every == 0 or update == args.total_updates):
                if use_async_ppo:
                    ppo_done_event.synchronize()
                async_save_ckpt(
                    {
                        "model": _snapshot_cpu_state_dict(policy),
                        "optimizer": _snapshot_cpu_optimizer_dict(optimizer),
                        "update": update,
                    },
                    ckpt_dir / "latest_gru.pt",
                )
    finally:
        if use_cuda:
            torch.cuda.synchronize()
        for f in pending_saves:
            f.result()
        if step_worker is not None:
            step_worker.close()
        save_executor.shutdown(wait=True)

    # Export a viewer-ready full Round-1 evaluation replay against AgroBot!
    policy.eval()
    eval_hx = [policy.init_hidden(1, device)]

    def eval_policy(obs_np, mask_np):
        o = torch.from_numpy(obs_np).unsqueeze(0).to(device)
        m = torch.from_numpy(mask_np).unsqueeze(0).to(device)
        a, _, _, next_h = policy.act(o, m, eval_hx[0], deterministic=True)
        eval_hx[0] = next_h
        return int(a.item())

    eval_path = Path(args.eval_replay)
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    rnd, lives, winner = env0.export_eval_replay(eval_policy, 2, args.eval_replay)
    print(f"\nExported GRU-AI eval replay vs AgroBot -> {args.eval_replay} (Round {rnd}, AI lives={lives}, winner={winner})")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default="data")
    p.add_argument("--ckpt-dir", type=str, default="checkpoints")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--eval-replay", type=str, default="replays/ai_eval_offside.json")
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--frame-skip", type=int, default=5)
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--bptt-chunk", type=int, default=32)
    p.add_argument("--total-updates", type=int, default=80)
    p.add_argument("--curriculum-updates", type=int, default=40)
    p.add_argument("--league-save-every", type=int, default=20)
    p.add_argument("--hidden", type=int, default=384)
    p.add_argument("--gru-dim", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-warmup-updates", type=int, default=0, help="Linearly ramp LR from 0.05*lr -> lr over first N updates before cosine decay")
    p.add_argument("--critic-warmup-updates", type=int, default=0, help="Freeze trunk+actor and train ONLY critic head for first N updates (BC->PPO handoff)")
    p.add_argument("--gamma", type=float, default=0.997)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--target-kl", type=float, default=0.025)
    p.add_argument("--clip-vloss", action="store_true", default=True)
    p.add_argument("--ent-coef", type=float, default=0.003)
    p.add_argument("--ent-coef-end", type=float, default=0.0003)
    p.add_argument("--shaping-start", type=float, default=0.0)
    p.add_argument("--shaping-end", type=float, default=0.0)
    p.add_argument("--fresh-schedule", action="store_true")
    p.add_argument("--pure-selfplay", action="store_true")
    p.add_argument("--dual-selfplay", action="store_true")
    p.add_argument("--selfplay-frac", type=float, default=None)
    p.add_argument("--async-ppo", action="store_true")
    p.add_argument("--no-async-ppo", action="store_true")
    p.add_argument("--no-vtrace", action="store_true", help="Disable IMPALA V-trace off-policy correction under --async-ppo")
    p.add_argument("--vtrace-rho-bar", type=float, default=1.0, help="V-trace truncated importance weight cap rho_bar (default 1.0)")
    p.add_argument("--vtrace-c-bar", type=float, default=1.0, help="V-trace trace-cutting cap c_bar (default 1.0)")
    p.add_argument("--dual-clip", type=float, default=-1.0, help="Dual-clip PPO cap for negative advantages (-1=auto: 3.0 async, 0.0 sync; 0=off)")
    p.add_argument("--exploiter-target", type=str, default="")
    p.add_argument("--exploiter-out", type=str, default="")
    p.add_argument("--exploiter-stop-wr", type=float, default=0.0, help="Early-stop exploiter once sustained WR >= threshold (0 = off)")
    p.add_argument("--exploiter-stop-streak", type=int, default=2, help="Consecutive 50-update checks >= exploiter-stop-wr before early-stopping")
    p.add_argument("--exploiter-fail-wr", type=float, default=0.0, help="Fast-fail abort exploiter if WR stays below threshold past 40% budget (0 = off)")
    p.add_argument("--ban-early-ace-round", type=int, default=0, help="If >0, mask PlaceAce (18..21) for learner while round < N (for discovering Juggernaut-mirror exploiters)")
    p.add_argument("--run-name", type=str, default="", help="Optional display name for multi-run training dashboard")
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--num-minibatches", type=int, default=4)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--no-drills", action="store_true")
    p.add_argument("--pipeline", action="store_true")
    p.add_argument("--no-pipeline", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--v3", action="store_true", help="Enable v3 Universal Multi-Map obs (1002-dim) + Zone Pointer Head")
    p.add_argument("--balanced-init", action="store_true", help="From-scratch pure-RL balanced prior (zone_type_bias=[-log16,-log4], noop_bias=+2.5, ptr_gain=0.5)")
    p.add_argument("--bot-mode", type=int, default=-1, help="Fixed opponent bot mode (e.g. 5=ProFarmBot, 3=Curriculum mix) without switching to self-play")
    p.add_argument("--maps", type=str, default="", help="Comma-separated map .toml paths or directory (e.g. data/maps)")
    p.add_argument("--synthetic-maps", type=int, default=0, help="Number of procedural synthetic maps to add to the training pool")
    p.add_argument("--multi-loadout", action="store_true", help="Phase-2 asymmetric league mode: include Ninja/Wiz/Tack/Boat/Mortar/Ice meta bots in P1 pool")
    p.add_argument("--hard-bot-stage1", action="store_true", help="Stage-1 Hard-Bot League mode (mode=16): 50% Hard Bots (ProFarm+FarmAllOut+NFI+NFM+NIV) + 25% Dual-SP + 25% PFSP")
    p.add_argument("--dfa-macro-lab", action="store_true", help="DFA Macro & All-Out Lab mode (mode=18): 25% ProFarmBot + 25% FarmAllOutBot + 25% Dual-SP + 25% PFSP")
    p.add_argument("--bc-kl-ckpt", type=str, default="", help="Optional frozen BC anchor checkpoint for AlphaStar-style decaying reverse-KL penalty (empty = off)")
    p.add_argument("--bc-kl-coef", type=float, default=0.0, help="Starting reverse-KL penalty weight to --bc-kl-ckpt (e.g. 0.015)")
    p.add_argument("--bc-kl-coef-end", type=float, default=0.0, help="Ending reverse-KL penalty weight (linearly annealed over run)")
    p.add_argument("--sim2real", action="store_true", help="Mask hidden opponent features & add bloon vision noise for real BTDB1 deployment")
    p.add_argument("--sim2real-bloon-noise", type=float, default=0.15)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
