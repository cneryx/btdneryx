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
from concurrent.futures import ThreadPoolExecutor
import json
import os
import random
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import PackedSequence

import btdb_env


OBS_GLOBAL_DIM = getattr(btdb_env, "GLOBAL_FEAT_DIM", 28)
_FUSED_GRU_CELL = getattr(torch.ops.aten, "_thnn_fused_gru_cell", None)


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


def _gru_batched_shifted_exact(
    gru: nn.GRU,
    feats: torch.Tensor,        # (T, B, H)
    done_seq: torch.Tensor,     # (T, B)
    init_hx: torch.Tensor,      # (1, B, G)
    r_env_idx: torch.Tensor,    # (K,) unique local indices in 0..B-1
    r_pos: torch.Tensor,        # (K,) reset step in 1..T-1, or T for dummy clean slots
    t_grid: torch.Tensor,       # (T, 1) arange(T)
    r_zero_hx: torch.Tensor,    # (1, K, G) zeros
) -> torch.Tensor:
    """
    100% exact forward & backward done-aware GRU for chunks with <= 1 mid-chunk reset.
    Runs the main (T, B) cuDNN GRU with zero copy, then corrects only the K reset suffixes via index_add.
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

    # Single fused cuDNN GRU launch over (T, B + K) avoids launching a tiny serialized K-only GRU!
    both_out, _ = gru(torch.cat((feats, r_feats_shifted), dim=1), torch.cat((hx0, zhx), dim=1))
    out_all = both_out[:, :B]
    r_out_shifted = both_out[:, B:]

    r_out_aligned = r_out_shifted.gather(0, r_scatter_t.unsqueeze(-1).expand(T, K, r_out_shifted.shape[-1]))
    orig_r = out_all.index_select(1, r_env_idx)
    delta = torch.where(r_post_mask, r_out_aligned - orig_r, torch.zeros_like(orig_r))
    return out_all.index_add(1, r_env_idx, delta)


class OffsideDFAGruPolicy(nn.Module):
    def __init__(self, obs_dim: int, num_actions: int, hidden: int = 384, gru_dim: int = 256):
        super().__init__()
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

    def forward_step(self, obs: torch.Tensor, mask: torch.Tensor, hx: torch.Tensor):
        # obs: (B, obs_dim), hx: (1, B, gru_dim)
        feat = self.encoder(obs).unsqueeze(0)  # (1, B, hidden)
        out, next_hx = self.gru(feat, hx)
        h = self.head_norm(out.squeeze(0))
        logits = self.actor(h).masked_fill(~mask, -1e9)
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
    def act(self, obs: torch.Tensor, mask: torch.Tensor, hx: torch.Tensor, deterministic: bool = False):
        logits, value, next_hx = self.forward_step(obs, mask, hx)
        log_probs = F.log_softmax(logits, dim=-1)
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
        hx = hx * (1.0 - prev_done).view(1, -1, 1)
        feat = self.encoder(obs).unsqueeze(0)
        out, next_hx = self.gru(feat, hx)
        h = self.head_norm(out.squeeze(0))
        logits = self.actor(h).masked_fill(~mask, -1e9)
        gumbel = torch.empty_like(logits).exponential_().clamp_min_(1e-30).log()
        action = (logits - gumbel).masked_fill(~mask, -1e30).argmax(dim=-1)
        return action, next_hx

    @torch.no_grad()
    def act_step_inf(self, obs: torch.Tensor, mask: torch.Tensor, hx: torch.Tensor, prev_done: torch.Tensor):
        """Fast T=1 critical-path action sampling on pre-cast mirror (defers critic/logp to store graph)."""
        dt = self.actor.weight.dtype
        hx_dt = hx.squeeze(0) if hx.dtype == dt else hx.squeeze(0).to(dt)
        hx_in = hx_dt * (1.0 - prev_done).to(dt).unsqueeze(-1)
        obs_in = obs if obs.dtype == dt else obs.to(dt)
        feat = self.encoder(obs_in)
        next_h = _gru_step_fast(self.gru, feat, hx_in)
        h = self.head_norm(next_h)
        logits = self.actor(h).float().masked_fill(~mask, -1e9)
        gumbel = torch.empty_like(logits).exponential_().clamp_min_(1e-30).log()
        action = (logits - gumbel).masked_fill(~mask, -1e30).argmax(dim=-1)
        return action, h, logits, next_h.unsqueeze(0)

    @torch.no_grad()
    def act_only_step_inf(self, obs: torch.Tensor, mask: torch.Tensor, hx: torch.Tensor, prev_done: torch.Tensor):
        """Fast T=1 opponent-only inference on a pre-cast mirror policy."""
        dt = self.actor.weight.dtype
        hx_dt = hx.squeeze(0) if hx.dtype == dt else hx.squeeze(0).to(dt)
        hx_in = hx_dt * (1.0 - prev_done).to(dt).unsqueeze(-1)
        obs_in = obs if obs.dtype == dt else obs.to(dt)
        feat = self.encoder(obs_in)
        next_h = _gru_step_fast(self.gru, feat, hx_in)
        h = self.head_norm(next_h)
        logits = self.actor(h).float()
        gumbel = torch.empty_like(logits).exponential_().clamp_min_(1e-30).log()
        action = (logits - gumbel).masked_fill(~mask, -1e30).argmax(dim=-1)
        return action, next_h.unsqueeze(0)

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
        logits_both = self.actor(h_both).float().masked_fill(~mask_both, -1e9)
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
    ) -> torch.Tensor:
        T, B, H = feats.shape
        if done_cpu is None:
            done_np = done_seq.detach().ne(0).cpu().numpy()
        else:
            done_np = done_cpu

        # Fast path: no mid-sequence resets (t > 0) -> single contiguous cuDNN GRU launch
        if T <= 1 or not done_np[1:].any():
            hx = init_hx * (1.0 - done_seq[0]).view(1, B, 1) if done_np[0].any() else init_hx
            out, _ = self.gru(feats, hx.to(feats.dtype))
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
    ):
        T, B, _ = obs_seq.shape
        if use_bf16 and obs_seq.is_cuda:
            feats = self.encode_cast(obs_seq.reshape(T * B, -1), torch.bfloat16).reshape(T, B, -1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gru_out = self._run_gru_done_aware(feats, done_seq, init_hx, done_cpu=done_cpu)
            gdt = gru_out.dtype
            h_seq = F.layer_norm(
                gru_out,
                (self.gru_dim,),
                self.head_norm.weight.to(gdt),
                self.head_norm.bias.to(gdt),
                self.head_norm.eps,
            )
            logits = F.linear(h_seq, self.actor.weight.to(gdt), self.actor.bias.to(gdt)).float().masked_fill(~mask_seq, -1e9)
            values = F.linear(h_seq, self.critic.weight.to(gdt), self.critic.bias.to(gdt)).squeeze(-1).float()
        else:
            obs_f = obs_seq.float() if obs_seq.dtype != torch.float32 else obs_seq
            feats = self.encoder(obs_f.reshape(T * B, -1)).reshape(T, B, -1)
            gru_out = self._run_gru_done_aware(feats, done_seq, init_hx, done_cpu=done_cpu)
            h_seq = self.head_norm(gru_out)  # (T, B, gru_dim)
            logits = self.actor(h_seq).masked_fill(~mask_seq, -1e9)
            values = self.critic(h_seq).squeeze(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        entropy = -(probs * log_probs).sum(dim=-1)
        act_logp = log_probs.gather(-1, act_seq.unsqueeze(-1)).squeeze(-1)
        return act_logp, entropy, values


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
    ):
        self.n_envs = n_envs
        self.n_ext = n_ext
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.use_bf16_env = use_bf16_env
        self.p1_compact_global = use_bf16_env

        def align16(x: int) -> int:
            return (x + 15) & ~15

        obs_elem_bytes = 2 if use_bf16_env else 4
        p1_cols = OBS_GLOBAL_DIM if self.p1_compact_global else obs_dim

        off = 0
        o0_off, o0_sz = off, n_envs * obs_dim * obs_elem_bytes
        off = align16(off + o0_sz)
        m0_off, m0_sz = off, n_envs * num_actions
        off = align16(off + m0_sz)
        dn_off, dn_sz = off, n_envs * 4
        off = align16(off + dn_sz)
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
    ):
        n_p0 = pack.n_envs
        n_ext = pack.n_ext
        n_learn = n_p0 + n_sp
        n_pfsp = n_ext - n_sp
        device = pack.d_pack.device
        inf_dt = pol_inf.actor.weight.dtype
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
        if n_sp > 0:
            self._obs_learn = torch.empty((n_learn, pack.obs_dim), dtype=inf_dt, device=device)
            self._mask_learn = torch.empty((n_learn, pack.num_actions), dtype=torch.bool, device=device)
            self._done_learn = torch.empty((n_learn,), dtype=torch.float32, device=device)
        else:
            self._obs_learn = (
                torch.empty((n_p0, pack.obs_dim), dtype=inf_dt, device=device)
                if sim2real_mask is not None
                else None
            )
            self._mask_learn = None
            self._done_learn = None
        obs_learn = self._obs_learn
        mask_learn = self._mask_learn
        done_learn = self._done_learn

        def _act_body():
            obs0_cast = pack.d_o0 if pack.d_o0.dtype == inf_dt else pack.d_o0.to(inf_dt)
            if n_sp > 0:
                # Dual-player on-policy self-play (mode=0 Pure OR mode=4 Hybrid Mixed League!):
                # P0[0..n_p0] + P1[sp_ext_pos_t] run in ONE fused pol_inf forward pass!
                if pack.p1_compact_global:
                    opp_obs_buf[:, :OBS_GLOBAL_DIM].copy_(
                        pack.d_o1 if pack.d_o1.dtype == inf_dt else pack.d_o1.to(inf_dt)
                    )
                    p0_ext = obs0_cast if n_ext == n_p0 else obs0_cast.index_select(0, ext_idx_t)
                    torch.index_select(p0_ext, 1, swap_cols_t, out=opp_obs_buf[:, OBS_GLOBAL_DIM:])
                    obs1_in = opp_obs_buf
                else:
                    obs1_in = pack.d_o1 if pack.d_o1.dtype == inf_dt else pack.d_o1.to(inf_dt)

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

                act_learn, h0, logits0, next_hx0 = pol_inf.act_step_inf(obs_learn, mask_learn, hx0, done_learn)
                hx0.copy_(next_hx0)
                self.d_acts[:n_p0].copy_(act_learn[:n_p0])
                self.d_acts[n_p0:].index_copy_(0, sp_ext_pos_t, act_learn[n_p0:])
                if n_pfsp > 0:
                    obs_pfsp = obs1_in.index_select(0, pfsp_ext_pos_t)
                    if sim2real_mask is not None:
                        obs_pfsp = obs_pfsp * sim2real_mask
                    mask_pfsp = pack.d_m1.index_select(0, pfsp_ext_pos_t)
                    done_pfsp = pack.d_done.index_select(0, pfsp_env_idx_t)
                    act_pfsp, next_hx1 = opp_inf.act_only_step_inf(obs_pfsp, mask_pfsp, hx1, done_pfsp)
                    hx1.copy_(next_hx1)
                    self.d_acts[n_p0:].index_copy_(0, pfsp_ext_pos_t, act_pfsp)
            elif n_ext > 0:
                if pack.p1_compact_global:
                    opp_obs_buf[:, :OBS_GLOBAL_DIM].copy_(
                        pack.d_o1 if pack.d_o1.dtype == inf_dt else pack.d_o1.to(inf_dt)
                    )
                    p0_ext = obs0_cast if n_ext == n_p0 else obs0_cast.index_select(0, ext_idx_t)
                    torch.index_select(p0_ext, 1, swap_cols_t, out=opp_obs_buf[:, OBS_GLOBAL_DIM:])
                    obs1_in = opp_obs_buf
                else:
                    obs1_in = pack.d_o1 if pack.d_o1.dtype == inf_dt else pack.d_o1.to(inf_dt)
                done1 = pack.d_done if n_ext == n_p0 else pack.d_done.index_select(0, ext_idx_t)

                if sim2real_mask is not None:
                    obs_learn.copy_(obs0_cast)
                    obs_learn.mul_(sim2real_mask)
                    if sim2real_bloon_noise > 0.0:
                        j = torch.empty((n_p0, 192), dtype=inf_dt, device=device).uniform_(
                            1.0 - sim2real_bloon_noise, 1.0 + sim2real_bloon_noise
                        )
                        obs_learn[:, 28:220].mul_(j)
                    obs0_in = obs_learn
                    obs1_in = obs1_in * sim2real_mask
                else:
                    obs0_in = obs0_cast

                if selfplay_fused:
                    acts_both, h0, logits0, next_hx0, next_hx1 = pol_inf.act_selfplay_fused_inf(
                        obs0_in, pack.d_m0, hx0, pack.d_done,
                        obs1_in, pack.d_m1, hx1, done1,
                    )
                    hx0.copy_(next_hx0)
                    hx1.copy_(next_hx1)
                    self.d_acts.copy_(acts_both)
                else:
                    act0, h0, logits0, next_hx0 = pol_inf.act_step_inf(obs0_in, pack.d_m0, hx0, pack.d_done)
                    hx0.copy_(next_hx0)
                    act1, next_hx1 = opp_inf.act_only_step_inf(obs1_in, pack.d_m1, hx1, done1)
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
                act0, h0, logits0, next_hx0 = pol_inf.act_step_inf(obs0_in, pack.d_m0, hx0, pack.d_done)
                hx0.copy_(next_hx0)
                self.d_acts.copy_(act0)

            self._h0.copy_(h0)
            self._logits0.copy_(logits0)

        def _store_body():
            # Runs on GPU AFTER d2h_event.record(), 100% overlapped with CPU env.step_into!
            if n_sp > 0:
                act_s = torch.cat((self.d_acts[:n_p0], self.d_acts[n_p0:].index_select(0, sp_ext_pos_t)), dim=0)
                obs_store = obs_learn if buf_obs_h.dtype == obs_learn.dtype else obs_learn.to(buf_obs_h.dtype)
                mask_store = mask_learn
                done_store = done_learn
            else:
                act_s = self.d_acts[:n_p0]
                src_obs = obs_learn if obs_learn is not None else pack.d_o0
                obs_store = src_obs if buf_obs_h.dtype == src_obs.dtype else src_obs.to(buf_obs_h.dtype)
                mask_store = pack.d_m0
                done_store = pack.d_done
            val_s = pol_inf.critic(self._h0).squeeze(-1).float()
            logp_s = F.log_softmax(self._logits0, dim=-1).gather(-1, act_s.unsqueeze(-1)).squeeze(-1)
            buf_obs_h.index_copy_(0, step_idx, obs_store.unsqueeze(0))
            buf_mask_h.index_copy_(0, step_idx, mask_store.unsqueeze(0))
            buf_prev_done_h.index_copy_(0, step_idx, done_store.unsqueeze(0))
            buf_act_h.index_copy_(0, step_idx, act_s.unsqueeze(0))
            buf_logp_h.index_copy_(0, step_idx, logp_s.unsqueeze(0))
            buf_val_h.index_copy_(0, step_idx, val_s.unsqueeze(0))
            step_idx.add_(1)

        saved_hx0 = hx0.clone()
        saved_hx1 = hx1.clone() if hx1 is not None else None
        saved_step = step_idx.clone()

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(3):
                step_idx.zero_()
                _act_body()
                _store_body()
        torch.cuda.current_stream().wait_stream(s)

        step_idx.zero_()
        self.act_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.act_graph), torch.no_grad():
            _act_body()

        self.store_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.store_graph), torch.no_grad():
            _store_body()

        hx0.copy_(saved_hx0)
        if hx1 is not None:
            hx1.copy_(saved_hx1)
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
    ):
        T, H_halves, L_h = buf_rew.shape
        N = H_halves * L_h
        T_c, M = ppo_act.shape
        C = T // T_c
        device = buf_rew.device
        inf_dt = pol_inf.actor.weight.dtype
        sp1_obs_bufs = (
            [torch.empty((n_sp, buf_obs.shape[-1]), dtype=inf_dt, device=device) for _ in range(H_halves)]
            if n_sp > 0
            else None
        )

        def _to_chunks(x: torch.Tensor, dst: torch.Tensor):
            if C == 1:
                dst.copy_(x.view(T, N, *x.shape[3:]))
            else:
                dst.copy_(x.view(C, T_c, N, *x.shape[3:]).transpose(0, 1).reshape(T_c, M, *x.shape[3:]))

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
                sb[:, :OBS_GLOBAL_DIM].copy_(d_o1_sp if d_o1_sp.dtype == inf_dt else d_o1_sp.to(inf_dt))
                o0_sp = o0_c.index_select(0, sp_env_idx)
                torch.index_select(o0_sp, 1, swap_cols_t, out=sb[:, OBS_GLOBAL_DIM:])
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

            _to_chunks(buf_obs, ppo_obs)
            _to_chunks(buf_mask, ppo_mask)
            _to_chunks(buf_act, ppo_act)
            _to_chunks(buf_logp, ppo_logp)
            _to_chunks(buf_prev_done, ppo_prev_done)
            _to_chunks(buf_val, ppo_val)
            _to_chunks(returns.view(T, H_halves, L_h), ppo_ret)
            _to_chunks(adv_norm.view(T, H_halves, L_h), ppo_adv)
            ppo_hx[0].copy_(buf_chunk_hx.view(M, -1))

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(3):
                _compute()
        torch.cuda.current_stream().wait_stream(s)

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

        # Save real weights & optimizer state before warmup/capture so resume checkpoints are untouched!
        saved_params = [p.detach().clone() for p in policy_params]
        had_opt_state = len(optimizer.state) > 0
        saved_opt_state = {}
        if had_opt_state:
            for p, st in optimizer.state.items():
                saved_opt_state[p] = {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in st.items()}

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

            if use_bf16:
                feats = policy.encode_cast(obs.reshape(T_c * mb_size, -1), torch.bfloat16).reshape(T_c, mb_size, -1)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    gru_out = _gru_batched_shifted_exact(
                        policy.gru, feats, done, init_hx, r_env_idx, r_pos, t_grid, r_zero_hx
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
                    F.linear(h_seq, policy.actor.weight.to(gdt), policy.actor.bias.to(gdt))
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
                logits_f = policy.actor(h_seq).masked_fill(~mask, -1e9)
                values_f = policy.critic(h_seq).squeeze(-1)

            log_probs = F.log_softmax(logits_f, dim=-1)
            probs = log_probs.exp()
            ent = -(probs * log_probs).sum(dim=-1)
            new_logp = log_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1)

            log_ratio = new_logp - old_logp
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
    league_mode = 0 if args.pure_selfplay else 4
    if exploiter_mode:
        init_mode = 0  # 100% pure head-to-head vs frozen target checkpoint!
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

    envs = [
        btdb_env.VecOffsideEnv(
            data_dir=args.data_dir,
            num_envs=N_h,
            frame_skip=args.frame_skip,
            max_ticks=args.max_ticks,
            mode=init_mode,
            shaping_weight=args.shaping_start,
            drill_mix=not args.no_drills,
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
            )
        ]
        env0 = envs[0]

    # Dual-player symmetric on-policy self-play (mode=0 Pure OR mode=4 Hybrid Mixed League!):
    # Both P0 and P1 learn on N_sp_h self-play envs (zero extra CPU sim!)
    dual_sp = use_cuda and args.dual_selfplay and (not exploiter_mode) and (args.curriculum_updates == 0)
    sp_frac = args.selfplay_frac
    if sp_frac is None:
        sp_frac = 0.60 if args.pure_selfplay else 0.375
    n_ext_init = int(env0.num_external_p1) if hasattr(env0, "num_external_p1") else N_h
    N_sp_h = max(1, min(n_ext_init, int(round(N_h * sp_frac)))) if (dual_sp and n_ext_init > 0) else 0
    if N_sp_h == 0:
        dual_sp = False
    L_h = N_h + N_sp_h
    L = H_halves * L_h
    M = L * C

    print(
        f"VecOffsideEnv ready: num_envs={N} (halves={H_halves}x{N_h}, learners={L}), obs_dim={obs_dim}, num_actions={num_actions}, "
        f"frame_skip={args.frame_skip}, drill_mix={not args.no_drills}, bptt_chunk={T_c}, bf16_env={use_bf16_env}"
    )

    policy = OffsideDFAGruPolicy(obs_dim, num_actions, hidden=args.hidden, gru_dim=args.gru_dim).to(device)
    inf_dt = torch.bfloat16 if use_bf16 else torch.float32
    pol_inf = (
        OffsideDFAGruPolicy(obs_dim, num_actions, hidden=args.hidden, gru_dim=args.gru_dim)
        .to(device=device, dtype=inf_dt)
        .eval()
        if use_cuda
        else policy
    )

    opp_hidden, opp_gru_dim = args.hidden, args.gru_dim
    if exploiter_mode:
        t_ckpt = torch.load(args.exploiter_target, map_location="cpu", weights_only=False)
        t_sd = t_ckpt["model"]
        opp_hidden = t_sd["encoder.0.weight"].shape[0]
        opp_gru_dim = t_sd["actor.weight"].shape[1]
    opp_inf = (
        OffsideDFAGruPolicy(obs_dim, num_actions, hidden=opp_hidden, gru_dim=opp_gru_dim)
        .to(device=device, dtype=(inf_dt if use_cuda else torch.float32))
        .eval()
    )
    if use_cuda:
        policy.gru.flatten_parameters()
        pol_inf.gru.flatten_parameters()
        opp_inf.gru.flatten_parameters()
    if exploiter_mode:
        _copy_state_inplace(opp_inf, [t_sd[k] for k in opp_inf.state_dict().keys()], non_blocking=use_cuda)
        print(f"EXPLOITER MODE: frozen target = {args.exploiter_target} (hidden={opp_hidden}, gru={opp_gru_dim})")

    policy_params = list(policy.parameters())
    policy_sd_keys = list(policy.state_dict().keys())

    lr_t = torch.tensor(args.lr, dtype=torch.float32, device=device)
    ent_coef_t = torch.tensor(args.ent_coef, dtype=torch.float32, device=device)
    if use_cuda:
        optimizer = torch.optim.AdamW(
            policy_params, lr=lr_t, eps=1e-5, weight_decay=1e-4, fused=True, capturable=True
        )
    else:
        optimizer = torch.optim.AdamW(policy_params, lr=args.lr, eps=1e-5, weight_decay=1e-4)

    start_update = 1
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        policy.load_state_dict(ckpt["model"])
        if not args.fresh_schedule and "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
            if use_cuda:
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_t
                    pg["fused"] = True
                    pg["capturable"] = True
                for st in optimizer.state.values():
                    if "step" in st and torch.is_tensor(st["step"]):
                        st["step"] = st["step"].to(device)
        start_update = ckpt.get("update", 0) + 1
        print(f"Resumed from {args.resume} at update {start_update} (fresh_schedule={args.fresh_schedule})")

    if use_cuda:
        _copy_state_inplace(pol_inf, list(policy.state_dict().values()), non_blocking=True)

    # Load all compatible league checkpoints (main snapshots + frozen Exploiters!)
    league_paths: list[Path] = []
    league_cache: dict[Path, list[torch.Tensor]] = {}
    league_wr: dict[Path, float] = {}
    if not exploiter_mode:
        for pat in ("league_gru_*.pt", "league_exploiter_*.pt"):
            for p in sorted(ckpt_dir.glob(pat)):
                try:
                    sd = torch.load(p, map_location="cpu", weights_only=False)["model"]
                    if (
                        sd["encoder.0.weight"].shape == policy.encoder[0].weight.shape
                        and sd["actor.weight"].shape == policy.actor.weight.shape
                    ):
                        league_paths.append(p)
                        league_wr[p] = 0.35 if "exploiter" in p.name else 0.50
                except Exception:
                    pass

    in_self_play = exploiter_mode or (args.curriculum_updates == 0) or (start_update > args.curriculum_updates)
    if in_self_play and not exploiter_mode and init_mode != 4:
        for e in envs:
            e.set_mode(league_mode)
    if in_self_play and not exploiter_mode:
        _copy_state_inplace(opp_inf, list(policy.state_dict().values()), non_blocking=use_cuda)
    active_opp_path: Path | None = None
    opp_is_self = (not exploiter_mode) and in_self_play and (not dual_sp)
    opp_ep_wins = 0.0
    opp_ep_count = 0

    pin = use_cuda
    obs_buf_dt = torch.bfloat16 if use_bf16 else torch.float32

    # Rollout GPU buffers: (T, H_halves, L_h, ...) where L_h = N_h (+ N_sp_h in dual self-play)
    buf_obs = torch.zeros((T, H_halves, L_h, obs_dim), dtype=obs_buf_dt, device=device)
    buf_mask = torch.zeros((T, H_halves, L_h, num_actions), dtype=torch.bool, device=device)
    buf_act = torch.zeros((T, H_halves, L_h), dtype=torch.int64, device=device)
    buf_logp = torch.zeros((T, H_halves, L_h), dtype=torch.float32, device=device)
    buf_prev_done = torch.zeros((T, H_halves, L_h), dtype=torch.float32, device=device)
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

    # Contiguous PPO chunk buffers: (T_c, M, ...)
    ppo_obs = torch.zeros((T_c, M, obs_dim), dtype=obs_buf_dt, device=device)
    ppo_mask = torch.ones((T_c, M, num_actions), dtype=torch.bool, device=device)
    ppo_act = torch.zeros((T_c, M), dtype=torch.int64, device=device)
    ppo_logp = torch.zeros((T_c, M), dtype=torch.float32, device=device)
    ppo_prev_done = torch.zeros((T_c, M), dtype=torch.float32, device=device)
    ppo_val = torch.zeros((T_c, M), dtype=torch.float32, device=device)
    ppo_ret = torch.zeros((T_c, M), dtype=torch.float32, device=device)
    ppo_adv = torch.zeros((T_c, M), dtype=torch.float32, device=device)

    # Column swap permutation for reconstructing obs_p1[28..796] from obs_p0 on GPU:
    # obs_p0 = [g0(0..28), b0(28..124), b1(124..220), t0(220..508), t1(508..796)]
    swap_cols_t = (
        torch.cat(
            (
                torch.arange(124, 220),
                torch.arange(28, 124),
                torch.arange(508, 796),
                torch.arange(220, 508),
            )
        ).to(device=device, dtype=torch.int64)
        if use_cuda
        else None
    )

    # Per-half state (hx0 holds all L_h learners; hx1 holds opp_inf slots)
    hx0_list = [policy.init_hidden(L_h, device, dtype=hx_dt) for _ in range(H_halves)]
    hx1_list: list[torch.Tensor | None] = [None] * H_halves
    step_idx_list = [torch.zeros((1,), dtype=torch.int64, device=device) for _ in range(H_halves)]
    d2h_events = [torch.cuda.Event() if use_cuda else None for _ in range(H_halves)]
    h_acts_list = [torch.empty((2 * N_h,), dtype=torch.int64, pin_memory=pin) for _ in range(H_halves)]
    np_acts_list = [t.numpy() for t in h_acts_list]
    prev_done_cpu_list = [np.zeros((N_h,), dtype=np.bool_) for _ in range(H_halves)]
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

    def setup_p1_and_reset():
        nonlocal g_gae
        if use_cuda:
            torch.cuda.synchronize()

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

            pack = _PackedH2DBuffer(N_h, n_ext_h, obs_dim, num_actions, use_bf16_env, pin, device)
            packs[h] = pack
            hx0_list[h].zero_()
            n_opp_hx = (n_ext_h - N_sp_h) if dual_sp else n_ext_h
            hx1_list[h] = opp_inf.init_hidden(n_opp_hx, device, dtype=hx_dt) if n_opp_hx > 0 else None
            prev_done_cpu_list[h].fill(False)
            pack.np_done.fill(0.0)

            if use_bf16_env:
                if n_ext_h > 0:
                    e.reset_into_bf16(pack.np_o0, pack.np_m0, pack.np_o1, pack.np_m1)
                else:
                    e.reset_into_bf16(pack.np_o0, pack.np_m0, None, None)
            elif use_step_into:
                if n_ext_h > 0:
                    e.reset_into(pack.np_o0, pack.np_m0, pack.np_o1, pack.np_m1)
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
                    buf_obs_h=buf_obs[:, h],
                    buf_mask_h=buf_mask[:, h],
                    buf_prev_done_h=buf_prev_done[:, h],
                    buf_act_h=buf_act[:, h],
                    buf_logp_h=buf_logp[:, h],
                    buf_val_h=buf_val[:, h],
                    selfplay_fused=False,
                    n_sp=N_sp_h,
                    sp_ext_pos_t=sp_ext_pos_t_list[h],
                    pfsp_ext_pos_t=pfsp_ext_pos_t_list[h],
                    sp_env_idx_t=sp_env_idx_t_list[h],
                    pfsp_env_idx_t=pfsp_env_idx_t_list[h],
                    sim2real_mask=sim2real_mask,
                    sim2real_bloon_noise=sim2real_bloon_noise,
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
                        buf_obs_h=buf_obs[:, h],
                        buf_mask_h=buf_mask[:, h],
                        buf_prev_done_h=buf_prev_done[:, h],
                        buf_act_h=buf_act[:, h],
                        buf_logp_h=buf_logp[:, h],
                        buf_val_h=buf_val[:, h],
                        selfplay_fused=True,
                        n_sp=0,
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
            )

    setup_p1_and_reset()

    # PPO minibatch sizing over M = N * C sequences
    seqs_per_mb = max(1, M // args.num_minibatches)
    num_mbs_per_epoch = (M + seqs_per_mb - 1) // seqs_per_mb
    even_mbs = (M % seqs_per_mb == 0)

    pg_loss_acc = torch.zeros((), dtype=torch.float32, device=device)
    v_loss_acc = torch.zeros((), dtype=torch.float32, device=device)
    ent_acc = torch.zeros((), dtype=torch.float32, device=device)
    epoch_kl_acc = torch.zeros((), dtype=torch.float32, device=device)

    use_ppo_graph = use_cuda and even_mbs and (seqs_per_mb >= 4)
    # Episode resets scale linearly with chunk length T_c; keep generous headroom to avoid eager-Python fallback stalls
    reset_frac = max(0.065, (T_c / 32.0) * 0.11)
    k_reset = min(seqs_per_mb, max(24, int(round(seqs_per_mb * reset_frac)))) if use_ppo_graph else 0
    use_async_ppo = use_ppo_graph and args.async_ppo and (not args.no_async_ppo)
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
        )
        if use_ppo_graph
        else None
    )

    # Preallocated per-minibatch pinned metadata rows (zero CPU/GPU write hazard across an update!)
    total_mbs_cap = max(1, args.ppo_epochs * num_mbs_per_epoch)
    if use_ppo_graph:
        h_meta_all = torch.empty((total_mbs_cap, seqs_per_mb + 2 * k_reset), dtype=torch.int64, pin_memory=True)
        np_meta_all = h_meta_all.numpy()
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
        # Reap completed futures so list stays tiny
        pending_saves[:] = [f for f in pending_saves if not f.done()]
        pending_saves.append(save_executor.submit(_write))

    recent_wins = deque(maxlen=200)
    recent_rounds = deque(maxlen=200)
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
        np_buf_rew[step, h, :N_h] = pack.np_r0
        np_buf_done[step, h, :N_h] = pack.np_done
        if dual_sp:
            # Exact zero-sum P1 mirror rewards & dones for the N_sp_h dual self-play envs!
            sp_idx = sp_env_idx_np_list[h]
            np.negative(pack.np_r0[sp_idx], out=np_buf_rew[step, h, N_h:L_h])
            np_buf_done[step, h, N_h:L_h] = pack.np_done[sp_idx]
        pack.copy_h2d(non_blocking=use_cuda)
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
            buf_prev_done_cpu[step, h, N_h:L_h] = prev_done_cpu_list[h][sp_env_idx_np_list[h]]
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
        print(
            f"Async Pipelined PPO active: rollout_stream(hi) || ppo_stream(lo), "
            f"k_reset={k_reset}, league_mode={league_mode} "
            f"({'DUAL-SP ' + str(L) + ' learners/' + str(N) + ' envs' if dual_sp else ('PURE-SP' if args.pure_selfplay else 'MIXED')})",
            flush=True,
        )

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
        )
        log_ratio = new_logp - ppo_logp.index_select(1, mb_seqs)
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

    has_pending_ppo = False
    pending_ppo_done_cpu = np.zeros((T_c, M), dtype=np.bool_)
    ppo_plan: list[tuple[int, int, int, bool, np.ndarray]] = []
    ppo_sched_steps: list[int] = []
    ppo_cursor = 0
    ppo_mbs_done_async = 0
    ppo_kl_stopped = False

    def _begin_async_ppo_from_pending():
        nonlocal ppo_plan, ppo_sched_steps, ppo_cursor, ppo_mbs_done_async, ppo_kl_stopped
        ppo_plan = []
        slot = 0
        for ep_i in range(args.ppo_epochs):
            np_perm[ep_i] = np.random.permutation(M)
            for mb_i, start in enumerate(range(0, M, seqs_per_mb)):
                mb_np = np_perm[ep_i, start : start + seqs_per_mb]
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
        total_p = max(1, len(ppo_plan))
        ppo_sched_steps = [(k * max(1, T - 2)) // total_p for k in range(len(ppo_plan))]
        ppo_cursor = 0
        ppo_mbs_done_async = 0
        ppo_kl_stopped = False
        policy.train()
        with torch.cuda.stream(ppo_stream):
            ppo_stream.wait_event(gae_done_event)
            pg_loss_acc.zero_()
            v_loss_acc.zero_()
            ent_acc.zero_()

    def _pump_async_ppo(cur_step: int, drain: bool = False):
        nonlocal ppo_cursor, ppo_mbs_done_async, ppo_kl_stopped
        if (not has_pending_ppo) or ppo_kl_stopped or ppo_cursor >= len(ppo_plan):
            return
        with torch.cuda.stream(ppo_stream):
            while ppo_cursor < len(ppo_plan) and (drain or ppo_sched_steps[ppo_cursor] <= cur_step):
                ep_i, mb_i, slot, ok, mb_np = ppo_plan[ppo_cursor]
                if mb_i == 0 and ep_i > 0 and args.target_kl > 0.0:
                    if kl_events[ep_i - 1].query():
                        if (h_epoch_kl[ep_i - 1].item() / num_mbs_per_epoch) > args.target_kl:
                            ppo_kl_stopped = True
                            ppo_cursor = len(ppo_plan)
                            break
                if mb_i == 0:
                    epoch_kl_acc.zero_()
                if ok:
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
            if not exploiter_mode and not in_self_play and update > args.curriculum_updates:
                if use_async_ppo and has_pending_ppo:
                    _pump_async_ppo(T, drain=True)
                    ppo_stream.synchronize()
                    has_pending_ppo = False
                in_self_play = True
                snap_path = ckpt_dir / f"league_gru_u{update:05d}.pt"
                snap_sd = _snapshot_cpu_state_dict(policy)
                async_save_ckpt({"model": snap_sd, "update": update}, snap_path)
                league_paths.append(snap_path)
                league_wr[snap_path] = 0.50
                league_cache[snap_path] = [snap_sd[k].pin_memory() if pin else snap_sd[k] for k in policy_sd_keys]
                _copy_state_inplace(opp_inf, list(policy.state_dict().values()), non_blocking=use_cuda)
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
                league_cache[snap_path] = [snap_sd[k].pin_memory() if pin else snap_sd[k] for k in policy_sd_keys]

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
                    else:
                        _copy_state_inplace(opp_inf, list(policy.state_dict().values()), non_blocking=use_cuda)
                else:
                    # PFSP weighting: (1 - win_rate)^2 + 0.05 focuses training on toughest opponents & exploiters
                    weights = [((1.0 - league_wr.get(p, 0.50)) ** 2) + 0.05 for p in league_paths]
                    pick = random.choices(league_paths, weights=weights, k=1)[0]
                    active_opp_path = pick
                    opp_is_self = False
                    cached = league_cache.get(pick)
                    if cached is None:
                        sd = torch.load(pick, map_location="cpu", weights_only=False)["model"]
                        cached = [sd[k].pin_memory() if pin else sd[k] for k in policy_sd_keys]
                        league_cache[pick] = cached
                    if use_async_ppo:
                        with torch.cuda.stream(rollout_stream):
                            _copy_state_inplace(opp_inf, cached, non_blocking=True)
                    else:
                        _copy_state_inplace(opp_inf, cached, non_blocking=use_cuda)

            if args.fresh_schedule:
                progress = min(1.0, (update - start_update + 1) / max(1, args.total_updates - start_update + 1))
            else:
                progress = min(1.0, update / max(1, args.total_updates))
            shaping_w = max(args.shaping_end, args.shaping_start - (args.shaping_start - args.shaping_end) * progress)
            for e in envs:
                e.set_shaping_weight(shaping_w)

            # Smooth cosine LR & linear entropy annealing
            cos_mult = 0.5 * (1.0 + np.cos(np.pi * progress))
            lr_now = float(args.lr * (0.12 + 0.88 * cos_mult))
            ent_coef_now = float(args.ent_coef_end + (args.ent_coef - args.ent_coef_end) * (1.0 - progress))

            if use_async_ppo:
                # Start PPO for previous rollout on ppo_stream CONCURRENTLY with current rollout on CPU + rollout_stream!
                if has_pending_ppo:
                    _begin_async_ppo_from_pending()
                else:
                    with torch.cuda.stream(rollout_stream):
                        _copy_state_inplace(pol_inf, list(policy.state_dict().values()), non_blocking=True)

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
                        d2h_events[1].synchronize()
                        dc0 = step_worker.join()
                        step_worker.start(1)
                        with torch.cuda.stream(rollout_stream):
                            _finish_half_step(0, step, dc0)
                        if step + 1 < T:
                            with torch.cuda.stream(rollout_stream):
                                _launch_gpu_half(0, step + 1, use_same_graph)
                            d2h_events[0].synchronize()
                            # Launch PPO minibatch AFTER d2h_events[0] sync so WDDM never stalls Half-0 D2H!
                            _pump_async_ppo(step)
                            dc1 = step_worker.join()
                            step_worker.start(0)
                            with torch.cuda.stream(rollout_stream):
                                _finish_half_step(1, step, dc1)
                        else:
                            _pump_async_ppo(step)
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
                else:
                    mbs_done = 0

                with torch.cuda.stream(rollout_stream):
                    # Sync updated weights to BF16 rollout mirror + set LR/entropy for the upcoming PPO pass
                    _copy_state_inplace(pol_inf, list(policy.state_dict().values()), non_blocking=True)
                    lr_t.fill_(lr_now)
                    ent_coef_t.fill_(ent_coef_now)
                    buf_rew.copy_(h_buf_rew, non_blocking=True)
                    buf_done.copy_(h_buf_done, non_blocking=True)
                    g_gae.replay()
                    gae_done_event.record(rollout_stream)

                if C == 1:
                    np.copyto(pending_ppo_done_cpu, buf_prev_done_cpu.reshape(T, L))
                else:
                    np.copyto(
                        pending_ppo_done_cpu,
                        buf_prev_done_cpu.reshape(C, T_c, L).transpose(1, 0, 2).reshape(T_c, M),
                    )
                has_pending_ppo = True

                # On the final update, drain the last rollout's PPO synchronously so latest_gru.pt has all updates!
                if update == args.total_updates:
                    _begin_async_ppo_from_pending()
                    _pump_async_ppo(T, drain=True)
                    ppo_stream.synchronize()
                    mbs_done = ppo_mbs_done_async
                    has_pending_ppo = False
            else:
                if use_cuda:
                    lr_t.fill_(lr_now)
                    ent_coef_t.fill_(ent_coef_now)
                else:
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr_now

                # Sync pre-cast rollout mirror once per update (~0.03 ms)
                if use_cuda:
                    _copy_state_inplace(pol_inf, list(policy.state_dict().values()), non_blocking=True)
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
                        d2h_events[1].synchronize()
                        dc0 = step_worker.join()
                        step_worker.start(1)
                        _finish_half_step(0, step, dc0)
                        if step + 1 < T:
                            _launch_gpu_half(0, step + 1, use_same_graph)
                            d2h_events[0].synchronize()
                            dc1 = step_worker.join()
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
                            ppo_obs.copy_(buf_obs.view(C, T_c, N, obs_dim).transpose(0, 1).reshape(T_c, M, obs_dim))
                            ppo_mask.copy_(buf_mask.view(C, T_c, N, num_actions).transpose(0, 1).reshape(T_c, M, num_actions))
                            ppo_act.copy_(buf_act.view(C, T_c, N).transpose(0, 1).reshape(T_c, M))
                            ppo_logp.copy_(buf_logp.view(C, T_c, N).transpose(0, 1).reshape(T_c, M))
                            ppo_prev_done.copy_(buf_prev_done.view(C, T_c, N).transpose(0, 1).reshape(T_c, M))
                            ppo_val.copy_(buf_val.view(C, T_c, N).transpose(0, 1).reshape(T_c, M))
                            ppo_ret.copy_(returns_2d.view(C, T_c, N).transpose(0, 1).reshape(T_c, M))
                            ppo_adv.copy_(adv_2d.view(C, T_c, N).transpose(0, 1).reshape(T_c, M))

                if C == 1:
                    ppo_prev_done_cpu = buf_prev_done_cpu.reshape(T, L)
                else:
                    ppo_prev_done_cpu = buf_prev_done_cpu.reshape(C, T_c, L).transpose(1, 0, 2).reshape(T_c, M)

                # 3. Sequence-chunked Recurrent PPO update over sequence minibatches
                policy.train()
                pg_loss_acc.zero_()
                v_loss_acc.zero_()
                ent_acc.zero_()
                kl_exceeded = False
                mbs_done = 0
                meta_slot = 0

                for epoch_idx in range(args.ppo_epochs):
                    if kl_exceeded:
                        break
                    np_perm[epoch_idx] = np.random.permutation(M)
                    epoch_kl_acc.zero_()

                    if use_ppo_graph:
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
            should_status = should_log or ((now_perf - last_status_t) >= 2.0)
            if should_status:
                if use_async_ppo:
                    ppo_done_event.synchronize()
                elapsed = now_perf - t_start
                sps = total_env_steps / max(1e-6, elapsed)
                win_rate = 100.0 * (sum(recent_wins) / len(recent_wins)) if recent_wins else 0.0
                avg_rnd = (sum(recent_rounds) / len(recent_rounds)) if recent_rounds else 0.0
                phase = "EXPLOIT" if exploiter_mode else ("LEAGUE" if in_self_play else "CURRIC")
                pg_m, vf_m, ent_m = (
                    torch.stack((pg_loss_acc, v_loss_acc, ent_acc)).div_(max(1, mbs_done)).cpu().tolist()
                )
                if should_log:
                    print(
                        f"[{phase}] upd={update:04d}/{args.total_updates} | steps={total_env_steps:8d} | "
                        f"SPS={sps:6.0f} ({sps*args.frame_skip/getattr(btdb_env, 'TICK_HZ', 20.0):5.0f}x RT) | "
                        f"win={win_rate:5.1f}% | avgR={avg_rnd:4.1f} | "
                        f"pg={pg_m:+.4f} vf={vf_m:.3f} ent={ent_m:.2f} | "
                        f"shape={shaping_w:.2f}",
                        flush=True,
                    )
                _write_live_status(
                    update, sps, win_rate, avg_rnd, pg_m, vf_m, ent_m, phase,
                    done_flag=(update == args.total_updates),
                )
                last_status_t = now_perf

            if exploiter_mode and args.exploiter_out and len(recent_wins) >= 50 and (update % 50 == 0 or update == args.total_updates):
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
                    and (update - start_update + 1) >= 400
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
                elif args.exploiter_stop_wr > 0.0 and (update - start_update + 1) >= 400:
                    exploit_stop_streak = 0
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
    p.add_argument("--exploiter-target", type=str, default="")
    p.add_argument("--exploiter-out", type=str, default="")
    p.add_argument("--exploiter-stop-wr", type=float, default=0.0, help="Early-stop exploiter once sustained WR >= threshold (0 = off)")
    p.add_argument("--exploiter-stop-streak", type=int, default=2, help="Consecutive 50-update checks >= exploiter-stop-wr before early-stopping")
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
    p.add_argument("--sim2real", action="store_true", help="Mask hidden opponent features & add bloon vision noise for real BTDB1 deployment")
    p.add_argument("--sim2real-bloon-noise", type=float, default=0.15)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
