"""
v4 Unrestricted Coarse-to-Fine Spatial Boosts-Only DFA Policy & Trainer.

Action Space (100% unrestricted legal 2px placement across full 480x640 = 240x320 pitch):
  - Head 1 (`action_type`, 45 actions):
      0=Noop, 1=PlaceDart, 2=PlaceFarm, 3=PlaceAce,
      4..9=Upgrades (Dart P1/P2, Farm P1/P2, Ace P1/P2),
      10=SellFarm, 11=SellDart, 12=CollectBank, 13=CycleAcePath,
      14=SMFC, 15=GZ, 16=TowerBoost, 17=BloonBoost,
      18..40=23 Bloon Sends, 41=Spikes(0.94), 42=Spikes(0.65),
      43=SellAce, 44=ToggleDartTarget.
  - Head 2 (`coarse_cell`, 30x40 = 1,200 16x16px blocks):
      Tower-conditioned geometric pointer dot-product over neutral map cell features,
      masked by exact 19x u64 live legality bitmasks (zero heuristic pruning).
  - Head 3 (`fine_sub`, 8x8 = 64 exact 2x2px sub-pixels inside chosen coarse block):
      Conditioned on (h, chosen_coarse_key, tower_slot), masked by exact 64-bit u64 live mask.

Supports:
  1. Fast DAgger-KL warmup (`--bc-updates`) from `GreedyExploiterBot` + `ProFarmBot`
     so a fresh from-scratch v4 Spatial model starts with clean 2x 0-3 + Farm + Jugg + SMFC/GZ priors.
  2. High-throughput PackedSequence GRU Factored PPO (`--updates`) with Dual-SP + PFSP League,
     scripted GreedyExploiter / ProFarm / FarmAllOut / 9 Meta Bots, and live eval suite.
"""

from __future__ import annotations

import argparse
from collections import deque
import glob
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("RAYON_NUM_THREADS", "11")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import PackedSequence

import btdb_env

V4_OBS_DIM = int(btdb_env.V4_OBS_DIM)                 # 802
SPATIAL_NUM_TYPES = int(btdb_env.SPATIAL_NUM_TYPES)   # 45
SPATIAL_CELLS = int(btdb_env.SPATIAL_CELLS)           # 1200
SPATIAL_WORDS = int(btdb_env.SPATIAL_WORDS)           # 19
SPATIAL_FINE_CELLS = int(btdb_env.SPATIAL_FINE_CELLS) # 64
SPATIAL_FEAT_DIM = int(btdb_env.SPATIAL_FEAT_DIM)     # 10

_NEG_INF = -1e4


def _make_bit_masks_64(device: torch.device) -> torch.Tensor:
    """Exact int64 bit test masks for bits 0..63 (bit 63 uses signed -2^63 to avoid arithmetic shift UB)."""
    vals = [(1 << i) for i in range(63)] + [-(1 << 63)]
    return torch.tensor(vals, dtype=torch.int64, device=device)


def unpack_u64_bits_1200(bits_i64: torch.Tensor, bit_masks_64: torch.Tensor) -> torch.Tensor:
    """Unpacks `(..., 19)` int64 view of u64 coarse bitmasks into `(..., 1200)` bool tensor on GPU."""
    # (..., 19, 1) & (64,) -> (..., 19, 64) -> (..., 1216)[..., :1200]
    unpacked = (bits_i64.unsqueeze(-1) & bit_masks_64) != 0
    return unpacked.reshape(*bits_i64.shape[:-1], SPATIAL_WORDS * 64)[..., :SPATIAL_CELLS]


def unpack_u64_bits_64(bits_i64: torch.Tensor, bit_masks_64: torch.Tensor) -> torch.Tensor:
    """Unpacks `(...,)` int64 view of u64 fine bitmask into `(..., 64)` bool tensor on GPU."""
    return (bits_i64.unsqueeze(-1) & bit_masks_64) != 0


def u64_to_i64_view(arr_u64: np.ndarray) -> np.ndarray:
    """Zero-copy numpy view from uint64 to int64 (for PyTorch tensor compatibility)."""
    return arr_u64.view(np.int64)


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
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_types = num_types
        self.hidden = hidden
        self.gru_dim = gru_dim
        self.ptr_dim = ptr_dim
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
        self.critic = nn.Linear(gru_dim, 1)

        # Stage 2: Coarse 30x40 (1,200 blocks) tower-conditioned geometric pointer head
        self.coarse_key = nn.Sequential(
            nn.Linear(SPATIAL_FEAT_DIM, ptr_dim),
            nn.LayerNorm(ptr_dim),
            nn.GELU(),
            nn.Linear(ptr_dim, ptr_dim),
        )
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
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.critic.bias)
        for m in (self.coarse_key[0], self.coarse_key[3], self.coarse_query, self.fine_head[0], self.fine_head[3]):
            nn.init.orthogonal_(m.weight, gain=0.5)
            nn.init.zeros_(m.bias)

    def init_hidden(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.gru_dim, device=device, dtype=dtype)

    def encode_coarse_table(self, map_spatial_table: torch.Tensor) -> torch.Tensor:
        """Encodes `(M_maps, 1200, 10)` -> `(M_maps, 1200, ptr_dim)` normalized keys ONCE per step/update."""
        k = self.coarse_key(map_spatial_table)
        return F.layer_norm(k, (self.ptr_dim,), eps=1e-5)

    def forward_trunk_step(self, obs: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step rollout forward: `obs (N, 802)`, `h (1, N, gru_dim)` -> `(type_logits, values, h_out, h_new)`."""
        x = self.enc(obs)
        h_seq, h_new = self.gru(x.unsqueeze(0), h)
        h_out = h_seq.squeeze(0)
        type_logits = self.actor_type(h_out)
        val = self.critic(h_out).squeeze(-1)
        return type_logits, val, h_out, h_new

    def forward_trunk_packed(
        self,
        obs_packed: torch.Tensor,
        batch_sizes_cpu: torch.Tensor,
        h_init: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """PackedSequence PPO forward: `obs_packed (N_tok, 802)` -> `(type_logits, values, h_out)`."""
        x = self.enc(obs_packed)
        packed_in = PackedSequence(x, batch_sizes_cpu, None, None)
        packed_out, _ = self.gru(packed_in, h_init)
        h_out = packed_out.data
        type_logits = self.actor_type(h_out)
        val = self.critic(h_out).squeeze(-1)
        return type_logits, val, h_out

    def coarse_logits_for_placements(
        self,
        h_place: torch.Tensor,         # (K, gru_dim)
        tower_slots: torch.Tensor,     # (K,) int64 in 0..2
        map_ids: torch.Tensor,         # (K,) int64
        k_table: torch.Tensor,         # (M_maps, 1200, ptr_dim)
    ) -> torch.Tensor:
        """Computes `(K, 1200)` coarse logits ONLY for the `K` placement tokens!"""
        q_all = self.coarse_query(h_place).view(-1, 3, self.ptr_dim)
        idx_t = tower_slots.view(-1, 1, 1).expand(-1, 1, self.ptr_dim)
        q = q_all.gather(1, idx_t).squeeze(1)
        q = F.layer_norm(q, (self.ptr_dim,), eps=1e-5)
        scale = self.ptr_scale * self.coarse_gain.clamp(0.05, 4.0)
        if k_table.shape[0] == 1:
            # Fast single-map matmul (Offside lab!)
            return F.linear(q, k_table[0]) * scale
        k_sel = k_table.index_select(0, map_ids)  # (K, 1200, ptr_dim)
        return torch.bmm(k_sel, q.unsqueeze(-1)).squeeze(-1) * scale

    def fine_logits_for_placements(
        self,
        h_place: torch.Tensor,         # (K, gru_dim)
        tower_slots: torch.Tensor,     # (K,) int64 in 0..2
        map_ids: torch.Tensor,         # (K,) int64
        coarse_cells: torch.Tensor,    # (K,) int64 in 0..1199
        k_table: torch.Tensor,         # (M_maps, 1200, ptr_dim)
    ) -> torch.Tensor:
        """Computes `(K, 64)` exact 2x2px sub-pixel logits conditioned on `(h, coarse_key, tower_slot)`."""
        k_chosen = k_table[map_ids, coarse_cells]  # (K, ptr_dim)
        t_emb = self.tower_emb(tower_slots)        # (K, 16)
        inp = torch.cat((h_place, k_chosen, t_emb), dim=-1)
        return self.fine_head(inp)


def _masked_log_softmax_and_sample(
    logits: torch.Tensor,
    mask: torch.Tensor,
    greedy: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fast sync-free masked categorical sampling (Gumbel-max via exponential_) -> `(action, logp, entropy)`."""
    l = logits.float().masked_fill(~mask, -1e9)
    log_probs = F.log_softmax(l, dim=-1)
    if greedy:
        act = l.argmax(dim=-1)
    else:
        noise = torch.empty_like(l).exponential_(1.0).clamp_min_(1e-9)
        act = (l - noise.log()).argmax(dim=-1)
    logp = log_probs.gather(-1, act.unsqueeze(-1)).squeeze(-1)
    return act, logp, logp


def _sync_bf16_copy(src: SpatialDFAGruPolicy, dst: SpatialDFAGruPolicy) -> None:
    """Fast in-place fp32 -> native bf16 inference weight sync (~0.05 ms, avoids autocast fp16 GRU fallback!)."""
    with torch.no_grad():
        for ps, pd in zip(src.parameters(), dst.parameters()):
            pd.data.copy_(ps.data)
        dst.gru.flatten_parameters()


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


@torch.no_grad()
def act_spatial_batch(
    model: SpatialDFAGruPolicy,
    env: btdb_env.VecOffsideEnv,
    player_idx: int,
    env_indices_map: Optional[np.ndarray],  # None if full [0..N), else compact->global env idx
    obs_gpu: torch.Tensor,                  # (B, 802) bf16/f32
    tmask_gpu: torch.Tensor,                # (B, 45) bool
    cbits_cpu_u64: np.ndarray,              # (B, 3, 19) uint64 on CPU (indexed sparsely ONLY for K placements!)
    map_ids_gpu: torch.Tensor,              # (B,) int64
    k_table: torch.Tensor,                  # (M, 1200, ptr_dim)
    h: torch.Tensor,                        # (1, B, gru_dim)
    bit_masks_64: torch.Tensor,
    greedy: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Batched inference for `SpatialDFAGruPolicy` with sparse CPU->GPU coarse/fine mask transfer (~180x less H2D!).
    Returns:
      `(at_np, ac_np, af_np, a_type, a_coarse, a_fine, joint_logp, val, h_new, chosen_cbits_19, chosen_fbits_1)`.
    """
    B = obs_gpu.shape[0]
    device = obs_gpu.device
    t_logits, val, h_out, h_new = model.forward_trunk_step(obs_gpu, h)

    a_type, logp_t, _ = _masked_log_softmax_and_sample(t_logits, tmask_gpu, greedy=greedy)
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
        slots_np = at_np[local_idx_np] - 1  # 0=Dart, 1=Farm, 2=Ace
        place_idx = torch.from_numpy(local_idx_np).to(device, non_blocking=True)
        slots = torch.from_numpy(slots_np).to(device, non_blocking=True)
        mids = map_ids_gpu[place_idx]
        h_p = h_out[place_idx]

        # Sparse H2D: only copy K (~50) rows of coarse bitmasks instead of all 2,048*3 rows!
        c_bits_sel_np = u64_to_i64_view(cbits_cpu_u64[local_idx_np, slots_np])
        c_bits_sel = torch.from_numpy(np.ascontiguousarray(c_bits_sel_np)).to(device, non_blocking=True)
        c_mask = unpack_u64_bits_1200(c_bits_sel, bit_masks_64)  # (K, 1200) bool

        c_logits = model.coarse_logits_for_placements(h_p, slots, mids, k_table)
        c_act, logp_c, _ = _masked_log_softmax_and_sample(c_logits, c_mask, greedy=greedy)
        c_act_np = c_act.cpu().numpy()

        # Look up exact 64-bit fine masks in Rust ONLY for these K placements (<5 us!)
        glob_idx_np = local_idx_np if env_indices_map is None else env_indices_map[local_idx_np]
        f_bits_u64 = env.get_spatial_fine_bits(player_idx, glob_idx_np, slots_np, c_act_np)
        f_bits_gpu = torch.from_numpy(u64_to_i64_view(f_bits_u64)).to(device, non_blocking=True)
        f_mask = unpack_u64_bits_64(f_bits_gpu, bit_masks_64)  # (K, 64) bool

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


def save_spatial_checkpoint(path: str, model: SpatialDFAGruPolicy, optimizer: torch.optim.Optimizer, update: int, extra: Optional[dict] = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "arch": "v4_spatial",
        "obs_dim": model.obs_dim,
        "num_types": model.num_types,
        "hidden": model.hidden,
        "gru_dim": model.gru_dim,
        "ptr_dim": model.ptr_dim,
        "update": update,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    if extra:
        payload.update(extra)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_spatial_model(path: str, device: torch.device) -> Tuple[SpatialDFAGruPolicy, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = SpatialDFAGruPolicy(
        obs_dim=int(ckpt.get("obs_dim", V4_OBS_DIM)),
        num_types=int(ckpt.get("num_types", SPATIAL_NUM_TYPES)),
        hidden=int(ckpt.get("hidden", 512)),
        gru_dim=int(ckpt.get("gru_dim", 384)),
        ptr_dim=int(ckpt.get("ptr_dim", 64)),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    return model, ckpt


@torch.no_grad()
def evaluate_spatial(
    model: SpatialDFAGruPolicy,
    data_dir: str,
    map_paths: List[str],
    device: torch.device,
    eval_modes: List[Tuple[str, int, int]],  # (label, mode, start_round)
    n_games: int = 24,
    frame_skip: int = 6,
    max_ticks: int = 20000,
    greedy: bool = False,
) -> Dict[str, Tuple[float, float, int]]:
    """Fast batched GPU evaluation across scripted bots + drills -> `{label: (wr%, avg_round, completed)}`."""
    model.eval()
    bit_masks_64 = _make_bit_masks_64(device)
    results: Dict[str, Tuple[float, float, int]] = {}
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    eval_inf = SpatialDFAGruPolicy(
        model.obs_dim, model.num_types, model.hidden, model.gru_dim, model.ptr_dim
    ).to(device, dtype=amp_dtype).eval()
    _sync_bf16_copy(model, eval_inf)

    for label, mode, start_round in eval_modes:
        env = btdb_env.VecOffsideEnv(
            data_dir, n_games, frame_skip, max_ticks, mode, 0.0, False, map_paths, 0, True, False
        )
        sp_table = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
        k_table = eval_inf.encode_coarse_table(sp_table)

        obs_np = np.empty((n_games, V4_OBS_DIM), dtype=np.uint16)
        tmask_np = np.empty((n_games, SPATIAL_NUM_TYPES), dtype=np.bool_)
        cbits_np = np.empty((n_games, 3, SPATIAL_WORDS), dtype=np.uint64)
        mids_np = np.empty((n_games,), dtype=np.int64)
        rew_np = np.empty((n_games,), dtype=np.float32)
        done_np = np.empty((n_games,), dtype=np.float32)
        rnd_np = np.empty((n_games,), dtype=np.int32)
        win_np = np.empty((n_games,), dtype=np.int32)

        env.reset_spatial_into_bf16(obs_np, tmask_np, cbits_np, map_ids=mids_np)
        h = eval_inf.init_hidden(n_games, device, dtype=amp_dtype)

        finished = np.zeros(n_games, dtype=bool)
        wins = 0
        draws = 0
        rnd_sum = 0.0
        max_steps = (max_ticks // frame_skip) + 5

        for _ in range(max_steps):
            obs_g = torch.from_numpy(obs_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            tm_g = torch.from_numpy(tmask_np).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)

            at_np, ac_np, af_np, _, _, _, _, _, h, _, _ = act_spatial_batch(
                eval_inf, env, 0, None, obs_g, tm_g, cbits_np, mi_g, k_table, h, bit_masks_64,
                greedy=greedy, amp_dtype=amp_dtype,
            )
            env.step_spatial_into_bf16(
                at_np, ac_np, af_np,
                None, None, None,
                obs_np, tmask_np, cbits_np, rew_np, done_np, rnd_np, win_np,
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
    print(
        f"[BC-SPATIAL] Starting {args.bc_updates} DAgger updates "
        f"(envs={args.bc_envs}, T={args.rollout_steps}, lr={args.bc_lr}, mode={args.bc_env_mode})...",
        flush=True,
    )
    env = btdb_env.VecOffsideEnv(
        args.data_dir, args.bc_envs, args.frame_skip, args.max_ticks,
        args.bc_env_mode, 0.0, args.drill_mix, args.map_paths, 0, True, False,
    )
    N = args.bc_envs
    T = args.rollout_steps
    sp_table = torch.from_numpy(env.map_spatial_table()).to(device)
    bit_masks_64 = _make_bit_masks_64(device)
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    sp_table_inf = sp_table.to(amp_dtype)
    pol_inf = SpatialDFAGruPolicy(
        model.obs_dim, model.num_types, model.hidden, model.gru_dim, model.ptr_dim
    ).to(device, dtype=amp_dtype).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=args.bc_lr, weight_decay=1e-4)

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

    # Pre-allocated trajectory buffers on GPU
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
        # Anneal DAgger beta: 1.0 (pure teacher) -> 0.35 (mostly student rollouts with expert labels!)
        beta = max(0.25, 1.0 - 0.75 * (upd - 1) / max(args.bc_updates - 1, 1))
        h_init_roll = h.detach().clone()
        _sync_bf16_copy(model, pol_inf)
        with torch.no_grad():
            k_table = pol_inf.encode_coarse_table(sp_table_inf)
        prev_done = np.zeros(N, dtype=np.bool_)

        for t in range(T):
            obs_g = torch.from_numpy(obs_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            tm_g = torch.from_numpy(tmask_np).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)

            # Query GreedyExploiterBot (75%) / ProFarmBot (25% alternation) for exact 2px teacher labels!
            use_pf = (upd % 4 == 0)
            et_np, ec_np, ef_np, fm_u64 = env.expert_greedy_spatial_actions(use_profarm=use_pf)

            at_s_np, ac_s_np, af_s_np, _, _, _, _, _, h, _, _ = act_spatial_batch(
                pol_inf, env, 0, None, obs_g, tm_g, cbits_np, mi_g, k_table, h, bit_masks_64,
                greedy=False, amp_dtype=amp_dtype,
            )

            buf_obs[t].copy_(obs_g)
            buf_tmask[t].copy_(tm_g)
            buf_mids[t].copy_(mi_g)
            buf_done[t] = prev_done
            et_g = torch.from_numpy(et_np).to(device, non_blocking=True)
            ec_g = torch.from_numpy(ec_np).to(device, non_blocking=True)
            ef_g = torch.from_numpy(ef_np).to(device, non_blocking=True)
            buf_et[t].copy_(et_g)
            buf_ec[t].copy_(ec_g)
            buf_ef[t].copy_(ef_g)
            buf_fbits[t].copy_(torch.from_numpy(u64_to_i64_view(fm_u64)).to(device, non_blocking=True))
            # Store teacher's tower-slot coarse mask for placement steps
            slot_clamped = np.clip(et_np - 1, 0, 2)
            cb_sel_np = u64_to_i64_view(cbits_np[np.arange(N), slot_clamped])
            buf_cbits[t].copy_(torch.from_numpy(np.ascontiguousarray(cb_sel_np)).to(device, non_blocking=True))

            # Mix teacher & student actions (DAgger!)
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

        # Train 2 epochs over T*N packed trajectories
        model.train()
        mb_size = N // 4
        perm = np.random.permutation(N)
        loss_t_acc = 0.0
        loss_c_acc = 0.0
        loss_f_acc = 0.0
        n_place_acc = 0

        for _ep in range(2):
            for mb in range(4):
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
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    t_logits, _, h_out = model.forward_trunk_packed(obs_p, bs_cpu, h0)
                    t_logits_m = t_logits.float().masked_fill(~tm_p, -1e9)
                    # Unbiased 1.0x CE so Noop vs action cadence matches teacher 1:1 (no action-spam distortion!)
                    loss_type = F.cross_entropy(t_logits_m, et_p)

                    pm = (et_p >= 1) & (et_p <= 3) & (fb_p != 0)
                    p_idx = pm.nonzero(as_tuple=False).squeeze(-1)
                    if p_idx.numel() > 0:
                        k_tab = model.encode_coarse_table(sp_table)
                        slots = et_p[p_idx] - 1
                        mids_s = mi_p[p_idx]
                        h_p = h_out[p_idx]
                        c_logits = model.coarse_logits_for_placements(h_p, slots, mids_s, k_tab)
                        c_mask = unpack_u64_bits_1200(cb_p[p_idx], bit_masks_64)
                        c_logits_m = c_logits.float().masked_fill(~c_mask, -1e9)
                        loss_coarse = F.cross_entropy(c_logits_m, ec_p[p_idx])

                        f_logits = model.fine_logits_for_placements(h_p, slots, mids_s, ec_p[p_idx], k_tab)
                        f_mask = unpack_u64_bits_64(fb_p[p_idx], bit_masks_64)
                        f_logits_m = f_logits.float().masked_fill(~f_mask, -1e9)
                        loss_fine = F.cross_entropy(f_logits_m, ef_p[p_idx])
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
            print(
                f"[BC-SPATIAL] upd={upd:3d}/{args.bc_updates} beta={beta:.2f} "
                f"L_type={loss_t_acc/8:.3f} L_coarse={loss_c_acc/8:.3f} L_fine={loss_f_acc/8:.3f} "
                f"n_place={n_place_acc} ({el:.1f}s)",
                flush=True,
            )


def run_ppo_training(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if args.init_ckpt and Path(args.init_ckpt).exists():
        model, ckpt = load_spatial_model(args.init_ckpt, device)
        start_upd = int(ckpt.get("update", 0)) if args.resume else 0
        print(f"[SPATIAL-PPO] Loaded {args.init_ckpt} (start_upd={start_upd}, hidden={model.hidden}/{model.gru_dim}, ptr={model.ptr_dim})", flush=True)
    else:
        model = SpatialDFAGruPolicy(
            obs_dim=V4_OBS_DIM,
            num_types=SPATIAL_NUM_TYPES,
            hidden=args.hidden,
            gru_dim=args.gru_dim,
            ptr_dim=args.ptr_dim,
        ).to(device)
        start_upd = 0
        print(f"[SPATIAL-PPO] Fresh SpatialDFAGruPolicy (obs={V4_OBS_DIM}, types={SPATIAL_NUM_TYPES}, 30x40x8x8=76,800 2px spots, hidden={args.hidden}/{args.gru_dim}, ptr={args.ptr_dim})", flush=True)

    # Optional DAgger-KL warmup before PPO (or standalone BC!)
    if args.bc_updates > 0:
        run_bc_warmup(model, args, device)
        if args.bc_save_path:
            tmp_opt = torch.optim.Adam(model.parameters(), lr=args.lr)
            save_spatial_checkpoint(args.bc_save_path, model, tmp_opt, 0, {"tag": "bc_warmup"})
            print(f"[BC-SPATIAL] Saved warmup checkpoint -> {args.bc_save_path}", flush=True)
        if args.updates <= 0:
            res = evaluate_spatial(
                model, args.data_dir, args.map_paths, device,
                [("GreedyBot", 19, 1), ("ProFarm", 5, 1), ("FarmAllOut", 17, 1), ("NFM", 9, 1), ("HFI", 12, 1)],
                n_games=args.eval_games, frame_skip=args.frame_skip, max_ticks=args.max_ticks,
            )
            print("[BC-EVAL]", " | ".join(f"{k}={v[0]:.1f}% (R{v[1]:.1f})" for k, v in res.items()), flush=True)
            return

    # Main Factored Spatial PPO setup
    N = args.num_envs
    T = args.rollout_steps
    env = btdb_env.VecOffsideEnv(
        args.data_dir, N, args.frame_skip, args.max_ticks,
        args.mode, args.shaping, args.drill_mix, args.map_paths, 0, True, False,
    )
    ext_idx = np.asarray(env.external_p1_indices(), dtype=np.int64)
    n_ext = len(ext_idx)
    sp_table = torch.from_numpy(env.map_spatial_table()).to(device)
    bit_masks_64 = _make_bit_masks_64(device)

    # Load optional PFSP frozen opponent snapshots in NATIVE bf16 (26x faster trunk!)
    league_models: List[SpatialDFAGruPolicy] = []
    league_names: List[str] = []
    if args.league_dir and Path(args.league_dir).exists():
        for p in sorted(glob.glob(str(Path(args.league_dir) / "*.pt"))):
            try:
                m_opp, _ = load_spatial_model(p, device)
                m_opp = m_opp.to(dtype=amp_dtype).eval()
                m_opp.gru.flatten_parameters()
                for prm in m_opp.parameters():
                    prm.requires_grad_(False)
                league_models.append(m_opp)
                league_names.append(Path(p).stem)
            except Exception as e:
                print(f"[LEAGUE] Skipping {p}: {e}", flush=True)
    print(f"[SPATIAL-PPO] envs={N} (ext_p1={n_ext}), mode={args.mode}, drills={args.drill_mix}, league={len(league_models)} snapshots", flush=True)

    # Native bf16 inference mirror of `model` (eliminates 14.5ms->0.55ms autocast GRU fallback!)
    pol_inf = SpatialDFAGruPolicy(
        model.obs_dim, model.num_types, model.hidden, model.gru_dim, model.ptr_dim
    ).to(device, dtype=amp_dtype).eval()
    sp_table_inf = sp_table.to(amp_dtype)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    if args.resume and args.init_ckpt and Path(args.init_ckpt).exists():
        try:
            ckpt = torch.load(args.init_ckpt, map_location=device, weights_only=False)
            if "optimizer" in ckpt:
                opt.load_state_dict(ckpt["optimizer"])
                for pg in opt.param_groups:
                    pg["lr"] = args.lr
        except Exception:
            pass

    # Pre-allocated PINNED CPU step buffers for fast async H2D transfers!
    pin = (device.type == "cuda")
    obs0_pin = torch.empty((N, V4_OBS_DIM), dtype=torch.bfloat16, pin_memory=pin)
    tm0_pin = torch.empty((N, SPATIAL_NUM_TYPES), dtype=torch.bool, pin_memory=pin)
    mids_pin = torch.empty((N,), dtype=torch.int64, pin_memory=pin)
    rew_pin = torch.empty((N,), dtype=torch.float32, pin_memory=pin)
    done_pin = torch.empty((N,), dtype=torch.float32, pin_memory=pin)

    obs0_np = obs0_pin.view(torch.uint16).numpy()
    tm0_np = tm0_pin.numpy()
    cb0_np = np.empty((N, 3, SPATIAL_WORDS), dtype=np.uint64)
    mids_np = mids_pin.numpy()
    rew_np = rew_pin.numpy()
    done_np = done_pin.numpy()
    rnd_np = np.empty((N,), dtype=np.int32)
    win_np = np.empty((N,), dtype=np.int32)

    if n_ext > 0:
        obs1_pin = torch.empty((n_ext, V4_OBS_DIM), dtype=torch.bfloat16, pin_memory=pin)
        tm1_pin = torch.empty((n_ext, SPATIAL_NUM_TYPES), dtype=torch.bool, pin_memory=pin)
        obs1_np = obs1_pin.view(torch.uint16).numpy()
        tm1_np = tm1_pin.numpy()
        cb1_np = np.empty((n_ext, 3, SPATIAL_WORDS), dtype=np.uint64)
    else:
        obs1_pin = tm1_pin = obs1_np = tm1_np = cb1_np = None

    obs0_g = torch.empty((N, V4_OBS_DIM), dtype=torch.bfloat16, device=device)
    tm0_g = torch.empty((N, SPATIAL_NUM_TYPES), dtype=torch.bool, device=device)
    mi_g = torch.empty((N,), dtype=torch.int64, device=device)
    obs1_g = torch.empty((n_ext, V4_OBS_DIM), dtype=torch.bfloat16, device=device) if n_ext > 0 else None
    tm1_g = torch.empty((n_ext, SPATIAL_NUM_TYPES), dtype=torch.bool, device=device) if n_ext > 0 else None
    ext_idx_gpu = torch.from_numpy(ext_idx).to(device) if n_ext > 0 else None

    env.reset_spatial_into_bf16(
        obs0_np, tm0_np, cb0_np,
        obs_p1=obs1_np, type_mask_p1=tm1_np, coarse_bits_p1=cb1_np,
        map_ids=mids_np,
    )
    h0 = pol_inf.init_hidden(N, device, dtype=amp_dtype)
    h1_sp = pol_inf.init_hidden(n_ext, device, dtype=amp_dtype) if n_ext > 0 else None
    # Split external P1: first half live self-play mirror, second half league snapshots (if any)
    n_sp = n_ext if not league_models else (n_ext // 2)
    opp_assign = np.array([i % max(len(league_models), 1) for i in range(max(n_ext - n_sp, 0))], dtype=np.int64)
    opp_k_tables = [m.encode_coarse_table(sp_table_inf) for m in league_models]

    # GPU rollout storage (packed masks: 19 + 1 = 20 int64s per step = ~61 MB for 3072x128!)
    buf_obs = torch.empty((T, N, V4_OBS_DIM), dtype=torch.bfloat16, device=device)
    buf_tmask = torch.empty((T, N, SPATIAL_NUM_TYPES), dtype=torch.bool, device=device)
    buf_cbits = torch.empty((T, N, SPATIAL_WORDS), dtype=torch.int64, device=device)
    buf_fbits = torch.empty((T, N), dtype=torch.int64, device=device)
    buf_mids = torch.empty((T, N), dtype=torch.int64, device=device)
    buf_at = torch.empty((T, N), dtype=torch.int64, device=device)
    buf_ac = torch.empty((T, N), dtype=torch.int64, device=device)
    buf_af = torch.empty((T, N), dtype=torch.int64, device=device)
    buf_logp = torch.empty((T, N), dtype=torch.float32, device=device)
    buf_val = torch.empty((T, N), dtype=torch.float32, device=device)
    buf_rew = torch.empty((T, N), dtype=torch.float32, device=device)
    buf_done_t = torch.empty((T, N), dtype=torch.float32, device=device)
    buf_done_cpu = np.zeros((T, N), dtype=np.bool_)

    mb_envs = N // args.minibatches
    flat_src = np.empty(T * mb_envs, dtype=np.int64)
    bs_arr = np.empty(T, dtype=np.int64)
    isrc = np.empty(mb_envs, dtype=np.int64)
    idst = np.empty(mb_envs, dtype=np.int64)

    prev_done_np = np.zeros(N, dtype=np.bool_)
    t_start = time.perf_counter()
    wall_start = time.time()
    ep_wins = 0
    ep_losses = 0
    ep_draws = 0
    ep_rnd_sum = 0.0
    total_steps = 0

    # Live dashboard status JSON writer (matches rl/train_ppo.py schema for SSE dashboard)
    status_path = Path("logs") / "current_run.json"
    runs_dir = Path("logs") / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    save_slug = Path(args.save_dir).name if args.save_dir else "spatial"
    if save_slug.startswith("checkpoints_"):
        save_slug = save_slug[len("checkpoints_"):]
    cycle_num = int(args.cycle) if getattr(args, "cycle", 0) > 0 else 0
    if cycle_num <= 0 and args.init_ckpt:
        import re as _re
        m_c = _re.search(r"_c(\d+)(?:\D|$)", Path(args.init_ckpt).stem)
        if m_c:
            cycle_num = int(m_c.group(1)) + 1
    if cycle_num <= 0:
        import re as _re
        cand_dirs = [Path(args.league_dir)] if args.league_dir else []
        if args.save_dir:
            cand_dirs.append(Path(args.save_dir) / "league")
            cand_dirs.append(Path(args.save_dir))
        found_c = []
        for cd in cand_dirs:
            if cd.exists():
                for fp in cd.glob("*.pt"):
                    m_c = _re.search(r"_c(\d+)(?:\D|$)", fp.stem)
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
    steps_per_update = T * N
    first_upd = start_upd + 1
    end_upd = start_upd + args.updates
    target_steps = args.updates * steps_per_update
    tick_hz = float(getattr(btdb_env, "TICK_HZ", 20.0))

    def _write_live_status(upd_i: int, sps_val: float, wr_val: float, avgr_val: float,
                           pg_val: float, vf_val: float, kl_val: float,
                           ent_t_val: float, ent_c_val: float, ent_f_val: float,
                           ep_cnt: int, done_flag: bool = False):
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
                "league_snapshots": int(len(league_models)),
                "data_dir": args.data_dir,
                "ckpt_dir": args.save_dir,
                "resume": args.init_ckpt,
                "exploiter_target": "",
                "exploiter_out": "",
                "arch": f"{model.hidden}/{model.gru_dim}",
                "num_envs": int(N),
                "learners": int(N),
                "steps_per_update": int(steps_per_update),
                "sim2real": False,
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

    for upd in range(start_upd + 1, start_upd + args.updates + 1):
        frac_prog = (upd - start_upd - 1) / max(args.updates - 1, 1)
        cur_ent = args.ent_coef + (args.ent_coef_end - args.ent_coef) * frac_prog
        cur_lr = args.lr + (args.lr_end - args.lr) * frac_prog
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        h0_roll_init = h0.detach().clone()
        _sync_bf16_copy(model, pol_inf)
        with torch.no_grad():
            k_tab_live = pol_inf.encode_coarse_table(sp_table_inf)

        for t in range(T):
            obs0_g.copy_(obs0_pin, non_blocking=True)
            tm0_g.copy_(tm0_pin, non_blocking=True)
            mi_g.copy_(mids_pin, non_blocking=True)

            at0_np, ac0_np, af0_np, at0, ac0, af0, logp0, val0, h0, cbits_sel, fbits_sel = act_spatial_batch(
                pol_inf, env, 0, None, obs0_g, tm0_g, cb0_np, mi_g, k_tab_live, h0, bit_masks_64,
                greedy=False, amp_dtype=amp_dtype,
            )

            buf_obs[t].copy_(obs0_g)
            buf_tmask[t].copy_(tm0_g)
            buf_cbits[t].copy_(cbits_sel)
            buf_fbits[t].copy_(fbits_sel)
            buf_mids[t].copy_(mi_g)
            buf_at[t].copy_(at0)
            buf_ac[t].copy_(ac0)
            buf_af[t].copy_(af0)
            buf_logp[t].copy_(logp0)
            buf_val[t].copy_(val0)
            buf_done_cpu[t] = prev_done_np

            # External P1 actions (live Dual-SP + optional frozen league snapshots)
            if n_ext > 0:
                obs1_g.copy_(obs1_pin, non_blocking=True)
                tm1_g.copy_(tm1_pin, non_blocking=True)
                mi1_g = mi_g.index_select(0, ext_idx_gpu)

                at1_full = np.zeros(n_ext, dtype=np.int64)
                ac1_full = np.zeros(n_ext, dtype=np.int64)
                af1_full = np.zeros(n_ext, dtype=np.int64)

                if n_sp > 0:
                    at1_np, ac1_np, af1_np, _, _, _, _, _, h_sp_new, _, _ = act_spatial_batch(
                        pol_inf, env, 1, ext_idx[:n_sp],
                        obs1_g[:n_sp], tm1_g[:n_sp], cb1_np[:n_sp], mi1_g[:n_sp],
                        k_tab_live, h1_sp[:, :n_sp, :], bit_masks_64,
                        greedy=False, amp_dtype=amp_dtype,
                    )
                    h1_sp[:, :n_sp, :] = h_sp_new.to(h1_sp.dtype)
                    at1_full[:n_sp] = at1_np
                    ac1_full[:n_sp] = ac1_np
                    af1_full[:n_sp] = af1_np

                if league_models and n_sp < n_ext:
                    for li, lm in enumerate(league_models):
                        sub = np.where(opp_assign == li)[0]
                        if sub.size == 0:
                            continue
                        loc = sub + n_sp
                        loc_t = torch.from_numpy(loc).to(device)
                        at1_np, ac1_np, af1_np, _, _, _, _, _, h_o_new, _, _ = act_spatial_batch(
                            lm, env, 1, ext_idx[loc],
                            obs1_g[loc_t], tm1_g[loc_t], cb1_np[loc], mi1_g[loc_t],
                            opp_k_tables[li], h1_sp[:, loc_t, :], bit_masks_64,
                            greedy=False, amp_dtype=amp_dtype,
                        )
                        h1_sp[:, loc_t, :] = h_o_new.to(h1_sp.dtype)
                        at1_full[loc] = at1_np
                        ac1_full[loc] = ac1_np
                        af1_full[loc] = af1_np
            else:
                at1_full = ac1_full = af1_full = None

            env.step_spatial_into_bf16(
                at0_np, ac0_np, af0_np,
                at1_full, ac1_full, af1_full,
                obs0_np, tm0_np, cb0_np, rew_np, done_np, rnd_np, win_np,
                obs_p1=obs1_np, type_mask_p1=tm1_np, coarse_bits_p1=cb1_np,
                map_ids=mids_np,
            )
            buf_rew[t].copy_(rew_pin, non_blocking=True)
            buf_done_t[t].copy_(done_pin, non_blocking=True)

            prev_done_np = done_np > 0.5
            if prev_done_np.any():
                done_idx = np.where(prev_done_np)[0]
                h0[:, torch.from_numpy(done_idx).to(device), :] = 0.0
                if n_ext > 0:
                    d_ext = prev_done_np[ext_idx]
                    if d_ext.any():
                        h1_sp[:, torch.from_numpy(np.where(d_ext)[0]).to(device), :] = 0.0
                for di in done_idx:
                    rnd_f = float(rnd_np[di])
                    ep_rnd_sum += rnd_f
                    dash_rnds.append(rnd_f)
                    if win_np[di] > 0:
                        ep_wins += 1
                        dash_wins.append(1.0)
                    elif win_np[di] < 0:
                        ep_losses += 1
                        dash_wins.append(0.0)
                    else:
                        ep_draws += 1
                        dash_wins.append(0.5)

        total_steps += T * N

        # Bootstrap value & GAE
        with torch.no_grad():
            obs0_g.copy_(obs0_pin, non_blocking=True)
            _, next_val, _, _ = pol_inf.forward_trunk_step(obs0_g, h0)
            next_val = next_val.float()
            adv = torch.empty((T, N), dtype=torch.float32, device=device)
            last_gae = torch.zeros(N, dtype=torch.float32, device=device)
            for t in reversed(range(T)):
                nonterm = 1.0 - buf_done_t[t]
                nv = next_val if t == T - 1 else buf_val[t + 1]
                delta = buf_rew[t] + args.gamma * nv * nonterm - buf_val[t]
                last_gae = delta + args.gamma * args.gae_lambda * nonterm * last_gae
                adv[t] = last_gae
            ret = adv + buf_val
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # Factored Spatial PPO update (PackedSequence GRU + sparse placement spatial backward!)
        model.train()
        pg_sum = 0.0
        vf_sum = 0.0
        ent_t_sum = 0.0
        ent_c_sum = 0.0
        ent_f_sum = 0.0
        kl_sum = 0.0
        n_mb_ran = 0
        stop_kl = False

        for _ep in range(args.ppo_epochs):
            if stop_kl:
                break
            perm = np.random.permutation(N)
            for mb in range(args.minibatches):
                mb_idx = perm[mb * mb_envs : (mb + 1) * mb_envs].astype(np.int64)
                n_seg, n_init, max_len = btdb_env.build_packed_gru_plan_into(
                    buf_done_cpu, mb_idx, flat_src, bs_arr, isrc, idst
                )
                n_tok = T * mb_envs
                f_idx = torch.from_numpy(flat_src[:n_tok]).to(device, non_blocking=True)
                bs_cpu = torch.from_numpy(bs_arr[:max_len].copy())

                h_in = torch.zeros((1, n_seg, model.gru_dim), dtype=amp_dtype, device=device)
                if n_init > 0:
                    h_in[:, torch.from_numpy(idst[:n_init]).to(device)] = h0_roll_init[:, torch.from_numpy(isrc[:n_init]).to(device)].to(amp_dtype)

                obs_p = buf_obs.view(-1, V4_OBS_DIM).index_select(0, f_idx)
                tm_p = buf_tmask.view(-1, SPATIAL_NUM_TYPES).index_select(0, f_idx)
                at_p = buf_at.view(-1).index_select(0, f_idx)
                ac_p = buf_ac.view(-1).index_select(0, f_idx)
                af_p = buf_af.view(-1).index_select(0, f_idx)
                cb_p = buf_cbits.view(-1, SPATIAL_WORDS).index_select(0, f_idx)
                fb_p = buf_fbits.view(-1).index_select(0, f_idx)
                mi_p = buf_mids.view(-1).index_select(0, f_idx)
                old_lp_p = buf_logp.view(-1).index_select(0, f_idx)
                adv_p = adv.view(-1).index_select(0, f_idx)
                ret_p = ret.view(-1).index_select(0, f_idx)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    t_logits, new_val, h_out = model.forward_trunk_packed(obs_p, bs_cpu, h_in)

                new_lp_t, ent_t = _masked_logp_and_ent(t_logits, tm_p, at_p)
                new_lp = new_lp_t

                # Sparse spatial backward ONLY on placement steps (~2% of tokens -> <0.5 ms!)
                pm = (at_p >= 1) & (at_p <= 3) & (fb_p != 0)
                p_idx = pm.nonzero(as_tuple=False).squeeze(-1)
                if p_idx.numel() > 0:
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                        k_tab = model.encode_coarse_table(sp_table)
                        slots = at_p[p_idx] - 1
                        mids_s = mi_p[p_idx]
                        h_p = h_out[p_idx]
                        c_logits = model.coarse_logits_for_placements(h_p, slots, mids_s, k_tab)
                        f_logits = model.fine_logits_for_placements(h_p, slots, mids_s, ac_p[p_idx], k_tab)
                    c_mask = unpack_u64_bits_1200(cb_p[p_idx], bit_masks_64)
                    f_mask = unpack_u64_bits_64(fb_p[p_idx], bit_masks_64)
                    lp_c, ent_c = _masked_logp_and_ent(c_logits, c_mask, ac_p[p_idx])
                    lp_f, ent_f = _masked_logp_and_ent(f_logits, f_mask, af_p[p_idx])
                    new_lp = new_lp_t.clone()
                    new_lp[p_idx] = new_lp_t[p_idx] + lp_c + lp_f
                    ent_c_mean = ent_c.mean()
                    ent_f_mean = ent_f.mean()
                else:
                    ent_c_mean = torch.zeros((), device=device)
                    ent_f_mean = torch.zeros((), device=device)

                log_ratio = (new_lp - old_lp_p).clamp(-20.0, 20.0)
                ratio = log_ratio.exp()
                approx_kl = ((ratio - 1.0) - log_ratio).mean()

                pg1 = -adv_p * ratio
                pg2 = -adv_p * ratio.clamp(1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = torch.maximum(pg1, pg2).mean()
                vf_loss = 0.5 * F.mse_loss(new_val.float(), ret_p)
                ent_loss = ent_t.mean() + args.spatial_ent_mult * (ent_c_mean + 0.5 * ent_f_mean)

                loss = pg_loss + args.vf_coef * vf_loss - cur_ent * ent_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                opt.step()

                pg_sum += float(pg_loss.item())
                vf_sum += float(vf_loss.item())
                ent_t_sum += float(ent_t.mean().item())
                ent_c_sum += float(ent_c_mean.item())
                ent_f_sum += float(ent_f_mean.item())
                kl_sum += float(approx_kl.item())
                n_mb_ran += 1
                if args.target_kl > 0.0 and approx_kl.item() > args.target_kl:
                    stop_kl = True
                    break

        now_perf = time.perf_counter()
        should_log = (upd % args.log_every == 0) or (upd == start_upd + 1) or (upd == start_upd + args.updates)
        should_status = should_log or ((now_perf - last_status_t) >= 0.5)
        if should_status:
            el = now_perf - t_start
            sps = total_steps / max(el, 1e-6)
            d = max(n_mb_ran, 1)
            pg_m, vf_m, kl_m = pg_sum / d, vf_sum / d, kl_sum / d
            ent_t_m, ent_c_m, ent_f_m = ent_t_sum / d, ent_c_sum / d, ent_f_sum / d
            roll_wr = 100.0 * (sum(dash_wins) / len(dash_wins)) if dash_wins else 0.0
            roll_r = (sum(dash_rnds) / len(dash_rnds)) if dash_rnds else 0.0
            if should_log:
                ep_tot = ep_wins + ep_losses + ep_draws
                wr = 100.0 * (ep_wins + 0.5 * ep_draws) / max(ep_tot, 1)
                avg_r = ep_rnd_sum / max(ep_tot, 1)
                print(
                    f"upd={upd:5d} | sps={sps/1e3:6.1f}k | ep={ep_tot:4d} WR={wr:5.1f}% avgR={avg_r:4.1f} | "
                    f"pg={pg_m:+.4f} vf={vf_m:.3f} kl={kl_m:.4f} | "
                    f"entT={ent_t_m:.3f} entC={ent_c_m:.2f} entF={ent_f_m:.2f}",
                    flush=True,
                )
                ep_wins = ep_losses = ep_draws = 0
                ep_rnd_sum = 0.0
            _write_live_status(
                upd, sps, roll_wr, roll_r,
                pg_m, vf_m, kl_m, ent_t_m, ent_c_m, ent_f_m,
                len(dash_wins), done_flag=(upd == end_upd),
            )
            last_status_t = now_perf

        if args.save_every > 0 and (upd % args.save_every == 0 or upd == start_upd + args.updates):
            ckpt_path = str(Path(args.save_dir) / f"spatial_latest.pt")
            save_spatial_checkpoint(ckpt_path, model, opt, upd)

    # End-of-cycle evaluation suite
    if args.eval_games > 0:
        eval_modes = [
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
        )
        print("[EVAL]", " | ".join(f"{k}={v[0]:.1f}% (R{v[1]:.1f})" for k, v in res.items()), flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="v4 Unrestricted Coarse-to-Fine Spatial DFA Trainer")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-paths", nargs="+", default=["data/maps/offside.toml"])
    p.add_argument("--save-dir", default="checkpoints_spatial_offside")
    p.add_argument("--run-name", default="", help="Optional label for the live dashboard")
    p.add_argument("--cycle", type=int, default=0, help="Optional cycle number label for dashboard")
    p.add_argument("--init-ckpt", default="")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--league-dir", default="")
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--gru-dim", type=int, default=384)
    p.add_argument("--ptr-dim", type=int, default=64)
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
    p.add_argument("--gamma", type=float, default=0.999)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.15)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.012)
    p.add_argument("--ent-coef-end", type=float, default=0.006)
    p.add_argument("--spatial-ent-mult", type=float, default=0.15)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.025)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--eval-games", type=int, default=24)
    # DAgger-KL warmup flags
    p.add_argument("--bc-updates", type=int, default=0)
    p.add_argument("--bc-envs", type=int, default=512)
    p.add_argument("--bc-env-mode", type=int, default=19)
    p.add_argument("--bc-lr", type=float, default=6e-4)
    p.add_argument("--bc-save-path", default="")
    return p.parse_args()


if __name__ == "__main__":
    run_ppo_training(parse_args())
