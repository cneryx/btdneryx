"""
Phase-2 — Macro-Only Gumbel Paired Counterfactual Search & Soft-KL Search-Target Distillation
(`rl/counterfactual_search.py`).

Implements:
  1. `ConsequentialTrigger`: filters high-leverage V5 decision ticks (policy entropy,
     key economic/rush round transitions, or active incoming rush threats) with per-env
     cooldown and a strict **self-play-only** root capture guard (`is_selfplay_mask`).
  2. `tick_indexed_crn_uniform` / `tick_indexed_crn_gumbel`: deterministic counter-based
     tick-indexed Common Random Numbers (CRN) keyed by `(seed, root_id, replica_id, tick, stream_id)`
     so candidate actions evaluated from the same root share bit-identical RNG streams at
     matching simulation ticks regardless of Multi-Wait / action-duration divergence.
  3. `compute_completed_q_policy_target`: exact Gumbel MuZero Completed-Q policy improvement
     transform — uses empirical `Q_hat(a)` for visited actions, imputes prior-weighted mixed
     value `v_mix` for unvisited legal actions, scales via `sigma(Q) = (c_visit + max_n) * c_scale * Q_completed`,
     and computes `pi_improved = softmax(logits + sigma(Q_completed))` strictly over legal actions
     (zero mass on illegal actions, zero A/A systematic bias when all Q are identical).
  4. `run_counterfactual_search(...)`: Rayon-batched `restore_groups_from_snapshots` rollouts
     for `B` self-play roots × `K` Gumbel-Top-K macro candidates × `R` (`R >= 8` default/floor)
     tick-indexed CRN replicas over `H` macro steps, forwarding `map_summary` (`map_summary_dim=48`)
     for multi-map `decoupled_v1` policies and `forbid_subbrf_farm_p2`.
  5. `compute_soft_kl_distill_loss`, `compute_search_distill_loss`, `build_distill_optimizer`,
     `build_distill_optimizers`, and `distill_search_targets`: soft forward-KL distillation
     `KL(pi_improved || pi_theta)` + privileged BCE value distillation with a dedicated
     distillation optimizer (zero PPO Adam contamination, and argmax `pl_loss` permanently removed).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.cand_map_summary import build_cand_map_summary
from rl.train_v5 import (
    OWN_TOWERS_END,
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V4_SENT_HIST_OFFSET,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    V5_PTR_TYPE_START,
    V5DFAGruPolicy,
    _is_critic_param,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    apply_sim2real_obs_mask,
    apply_subbrf_farm_p2_mask_gpu,
    build_sim2real_obs_mask,
    load_v5_model,
    unpack_u32_bits_24,
    unpack_u64_bits_128,
)

# High-leverage BTDB1 transition rounds (early defense, eco/farm breaks, R13-R16 Offside kill window, R18-R24+ post-MOAB re-farm & late-game)
HIGH_LEVERAGE_ROUNDS = frozenset((1, 3, 5, 8, 11, 13, 14, 15, 16, 18, 19, 20, 21, 22, 23))

# Cash threshold (>= $250): obs[:, 7] = ln(cash + 1) / 12.0
CASH_250_NORM = math.log(251.0) / 12.0

# Production rollout floor & Gumbel MuZero completed-Q defaults
MIN_SEARCH_ROLLOUTS: int = 8
DEFAULT_SEARCH_ROLLOUTS: int = 8
DEFAULT_C_VISIT: float = 50.0
DEFAULT_C_SCALE: float = 0.1

# 32-bit bijective hash constants (< 2^30 so products with 0xFFFFFFFF stay strictly < 2^62 in int64)
_M32: int = 0xFFFFFFFF
_HASH_C1: int = 0x45D9F3B
_HASH_C2: int = 0x27D4EB2D
_HASH_C3: int = 0x165667B1
_HASH_C4: int = 0x3243F6A9
_HASH_C5: int = 0x1B873593

# Distinct tick-indexed CRN stream IDs per player & action head
_CRN_STREAM_P0_TYPE: int = 1
_CRN_STREAM_P0_PTR: int = 2
_CRN_STREAM_P0_CAND: int = 3
_CRN_STREAM_P1_TYPE: int = 4
_CRN_STREAM_P1_PTR: int = 5
_CRN_STREAM_P1_CAND: int = 6

# Macro action type indices in the V5 action space (52 types in v2026.4):
#   3..=5   : PlaceDart / PlaceFarm / PlaceAce
#   6..=8   : UpgradeP1 / UpgradeP2 / Sell
#   16..=22 : Ability / CollectBank / ReserveUpgrade / ReservePlace(Dart/Farm/Ace)
#   24..=25 : TowerBoost / BloonBoost
#   28..V5_NUM_TYPES : Bloon Sends (including SendGroupedRainbows = 51)
MACRO_ACTION_TYPES: Tuple[int, ...] = (
    3, 4, 5,
    6, 7, 8,
    16, 17, 18, 19, 20, 21, 22,
    24, 25,
    *tuple(range(28, V5_NUM_TYPES)),
)

# Farm / Reserve / Macro probe priority orders (revives dead macro logits under --force-macro-probe)
FARM_RESERVE_PROBE_PRIORITY: Tuple[int, ...] = (4, 6, 7, 5, 21, 19, 20, 22, 18)
MACRO_PROBE_EARLY_PRIORITY: Tuple[int, ...] = (4, 6, 5, 7, 21, 19, 20, 22, 18)
MACRO_PROBE_MID_PRIORITY: Tuple[int, ...] = (6, 7, 5, 4)
MACRO_PROBE_LATE_GROUP1: Tuple[int, ...] = (6, 4)
MACRO_PROBE_LATE_GROUP2: Tuple[int, ...] = (7, 5)


@dataclass
class SearchRoot:
    """Single root state + live recurrent hidden states captured at a consequential decision tick."""

    snapshot: Any
    h_p0: torch.Tensor                        # (gru_dim,) float32 on CPU
    hc_p0: torch.Tensor                       # (gru_dim,) float32 on CPU
    h_p1: Optional[torch.Tensor]              # (gru_dim,) float32 on CPU or None
    z_p0: Optional[torch.Tensor]              # (z_dim,) float32 on CPU or None
    round: int
    map_id: int = 0
    trigger_reason: str = "entropy"
    is_selfplay: bool = True
    tick: int = 0
    z_p1: Optional[torch.Tensor] = None       # (z_dim,) float32 on CPU or None
    map_summary: Optional[torch.Tensor] = None  # (map_summary_dim,) float32 on CPU or None
    opp_league_idx: int = -1
    opp_slot_idx: int = -1


def filter_selfplay_roots(roots: Sequence[SearchRoot]) -> List[SearchRoot]:
    """Returns only roots explicitly marked as self-play (`is_selfplay=True`)."""
    return [rt for rt in roots if bool(getattr(rt, "is_selfplay", True))]


def _normalize_bool_mask(
    mask: Optional[Union[np.ndarray, torch.Tensor, Sequence[bool]]],
    expected_len: int,
    name: str,
) -> Optional[np.ndarray]:
    if mask is None:
        return None
    if isinstance(mask, torch.Tensor):
        arr = mask.detach().to(dtype=torch.bool).cpu().numpy().reshape(-1)
    else:
        arr = np.asarray(mask, dtype=np.bool_).reshape(-1)
    if arr.shape[0] != expected_len:
        raise ValueError(f"{name} length mismatch: got {arr.shape[0]}, expected {expected_len}")
    return arr


def _resolve_map_summary(
    model: nn.Module,
    map_summaries: Optional[torch.Tensor],
    map_ids: Optional[torch.Tensor],
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    per_root_summaries: Optional[Sequence[Optional[torch.Tensor]]] = None,
) -> Optional[torch.Tensor]:
    """
    Resolves `(batch_size, map_summary_dim)` tensor for `model` when `model.map_summary_dim > 0`,
    and returns `None` when `model.map_summary_dim == 0` (100% backward compatible with single-map models).
    """
    ms_dim = int(getattr(model, "map_summary_dim", 0))
    if ms_dim <= 0:
        return None

    if map_summaries is not None:
        ms = map_summaries.to(device=device, dtype=dtype)
        if ms.ndim == 1:
            if ms.shape[0] != ms_dim:
                raise ValueError(f"map_summary dim mismatch: got {ms.shape[0]}, expected {ms_dim}")
            return ms.unsqueeze(0).expand(batch_size, -1).contiguous()
        if ms.ndim == 2:
            if ms.shape[1] != ms_dim:
                raise ValueError(f"map_summary dim mismatch: got {ms.shape[1]}, expected {ms_dim}")
            if map_ids is not None:
                mi = map_ids.to(device=device, dtype=torch.long)
                if ms.shape[0] == batch_size and int(mi.max().item()) >= ms.shape[0]:
                    return ms
                return ms.index_select(0, mi)
            if ms.shape[0] == batch_size:
                return ms
            if ms.shape[0] == 1:
                return ms.expand(batch_size, -1).contiguous()
            raise ValueError(
                f"Ambiguous map_summaries shape {tuple(ms.shape)} for batch_size={batch_size} without map_ids"
            )
        raise ValueError(f"map_summaries must be 1D or 2D, got shape {tuple(ms.shape)}")

    if per_root_summaries is not None and len(per_root_summaries) == batch_size:
        if all(t is not None for t in per_root_summaries):
            stacked = torch.stack([t.reshape(-1) for t in per_root_summaries if t is not None], dim=0)
            if stacked.shape != (batch_size, ms_dim):
                raise ValueError(
                    f"Stacked per-root map_summary shape mismatch: got {tuple(stacked.shape)}, "
                    f"expected {(batch_size, ms_dim)}"
                )
            return stacked.to(device=device, dtype=dtype)

    raise ValueError(
        f"map_summary is required when model.map_summary_dim={ms_dim} > 0, "
        "but neither map_summaries nor per-root SearchRoot.map_summary was provided."
    )


def _forward_actor_step_compat(
    model: nn.Module,
    obs: torch.Tensor,
    h: torch.Tensor,
    z: Optional[torch.Tensor] = None,
    map_summary: Optional[torch.Tensor] = None,
    ptr_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    use_ptr = (ptr_mask is not None) and bool(getattr(model, "legal_target_cond", False))
    if map_summary is not None:
        if use_ptr:
            return model.forward_actor_step(obs, h, z=z, map_summary=map_summary, ptr_mask=ptr_mask)
        return model.forward_actor_step(obs, h, z=z, map_summary=map_summary)
    if use_ptr:
        return model.forward_actor_step(obs, h, z=z, ptr_mask=ptr_mask)
    return model.forward_actor_step(obs, h, z=z)


def _forward_critic_step_compat(
    model: nn.Module,
    obs_priv: torch.Tensor,
    hc: torch.Tensor,
    z: Optional[torch.Tensor] = None,
    map_summary: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if map_summary is not None:
        return model.forward_critic_step(obs_priv, hc, z=z, map_summary=map_summary)
    return model.forward_critic_step(obs_priv, hc, z=z)


class ConsequentialTrigger:
    """
    Triggers root-snapshot collection only on consequential V5 decision ticks:
      - Policy entropy H(pi_type) > `entropy_thresh` (default 0.30) with at least one macro action legal, OR
      - Round transitions into R1,3,5,8,11,13,18,20,22,24+ with cash >= $250, OR
      - Active incoming sent-bloon rush threat on own track (`obs[:, 802:898].sum() > rush_thresh`),
    subject to a per-env cooldown (`cooldown_steps`, default 15 macro steps) AND an optional
    self-play-only guard (`is_selfplay_mask` / `default_selfplay_mask`) so foreign bot/PFSP
    opponent slots are never captured into self-play search roots.
    """

    def __init__(
        self,
        num_envs: int,
        entropy_thresh: float = 0.30,
        rush_thresh: float = 0.35,
        cooldown_steps: int = 15,
        default_selfplay_mask: Optional[Union[np.ndarray, torch.Tensor, Sequence[bool]]] = None,
    ):
        self.num_envs = int(num_envs)
        self.entropy_thresh = float(entropy_thresh)
        self.rush_thresh = float(rush_thresh)
        self.cooldown_steps = int(cooldown_steps)
        self.cooldown = np.zeros((self.num_envs,), dtype=np.int32)
        self.prev_round = np.zeros((self.num_envs,), dtype=np.int32)
        self._cursor = 0
        self._macro_idx_cache: Dict[torch.device, torch.Tensor] = {}
        self.default_selfplay_mask = _normalize_bool_mask(
            default_selfplay_mask, self.num_envs, "default_selfplay_mask"
        )

    def reset_done(self, done_mask: np.ndarray) -> None:
        if done_mask.any():
            self.cooldown[done_mask] = 0
            self.prev_round[done_mask] = 0

    def _macro_idx(self, device: torch.device) -> torch.Tensor:
        t = self._macro_idx_cache.get(device)
        if t is None:
            t = torch.tensor(MACRO_ACTION_TYPES, dtype=torch.long, device=device)
            self._macro_idx_cache[device] = t
        return t

    @torch.no_grad()
    def select_indices(
        self,
        obs_actor_gpu: torch.Tensor,      # (N, obs_dim)
        type_logits_gpu: torch.Tensor,    # (N, A)
        type_mask_gpu: torch.Tensor,      # (N, A) bool
        rounds_np: np.ndarray,            # (N,) int32
        awake_np: np.ndarray,             # (N,) bool/uint8
        max_triggers: int = 8,
        is_selfplay_mask: Optional[Union[np.ndarray, torch.Tensor, Sequence[bool]]] = None,
    ) -> List[Tuple[int, str]]:
        N = obs_actor_gpu.shape[0]
        if N != self.num_envs:
            self.num_envs = N
            self.cooldown = np.zeros((N,), dtype=np.int32)
            self.prev_round = np.zeros((N,), dtype=np.int32)
            if self.default_selfplay_mask is not None and self.default_selfplay_mask.shape[0] != N:
                self.default_selfplay_mask = None

        sp_mask = (
            _normalize_bool_mask(is_selfplay_mask, N, "is_selfplay_mask")
            if is_selfplay_mask is not None
            else self.default_selfplay_mask
        )

        self.cooldown = np.maximum(0, self.cooldown - 1)

        dev = obs_actor_gpu.device
        num_types = int(type_mask_gpu.shape[-1])
        macro_idx = self._macro_idx(dev)
        if num_types != V5_NUM_TYPES:
            macro_idx = macro_idx[macro_idx < num_types]
        has_macro = (
            type_mask_gpu.index_select(1, macro_idx).any(dim=1)
            if macro_idx.numel() > 0
            else torch.zeros((N,), dtype=torch.bool, device=dev)
        )

        # Masked policy entropy H(pi_type)
        l = type_logits_gpu.float().masked_fill(~type_mask_gpu, float("-inf"))
        lp = F.log_softmax(l, dim=-1)
        p = lp.exp()
        ent = -torch.where(type_mask_gpu, p * lp.clamp_min(-1e6), torch.zeros_like(lp)).sum(dim=-1)

        cash_ok = obs_actor_gpu[:, 7].float() >= CASH_250_NORM
        if obs_actor_gpu.shape[1] >= V4_SENT_HIST_OFFSET + 96:
            sent_pressure = obs_actor_gpu[:, V4_SENT_HIST_OFFSET : V4_SENT_HIST_OFFSET + 96].float().sum(dim=-1)
        else:
            sent_pressure = torch.zeros((N,), dtype=torch.float32, device=dev)

        ent_cpu = (ent > self.entropy_thresh).cpu().numpy()
        macro_cpu = has_macro.cpu().numpy()
        cash_cpu = cash_ok.cpu().numpy()
        rush_cpu = (sent_pressure > self.rush_thresh).cpu().numpy()
        aw_cpu = np.asarray(awake_np, dtype=bool)

        hits: List[Tuple[int, str]] = []
        r_arr = np.asarray(rounds_np, dtype=np.int32)
        r_changed_arr = r_arr != self.prev_round
        self.prev_round[:] = r_arr

        if max_triggers <= 0 or N == 0:
            return hits

        start = self._cursor % max(N, 1)
        for off in range(N):
            i = (start + off) % N
            if sp_mask is not None and not sp_mask[i]:
                continue
            if not aw_cpu[i] or self.cooldown[i] > 0:
                continue

            r = int(r_arr[i])
            reason: Optional[str] = None
            if rush_cpu[i] and macro_cpu[i]:
                reason = "rush_threat"
            elif r_changed_arr[i] and (r in HIGH_LEVERAGE_ROUNDS or r >= 24) and cash_cpu[i]:
                reason = f"round_R{r}"
            elif ent_cpu[i] and macro_cpu[i]:
                reason = "entropy"

            if reason is not None:
                hits.append((i, reason))
                self.cooldown[i] = self.cooldown_steps
                self._cursor = (i + 1) % N
                if len(hits) >= max_triggers:
                    break
        return hits


def _gumbel_noise_like(t: torch.Tensor, generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Standard Gumbel(0, 1) noise: -log(-log(U))."""
    u = torch.empty_like(t, dtype=torch.float32)
    if generator is not None:
        u.uniform_(1e-6, 1.0 - 1e-6, generator=generator)
    else:
        u.uniform_(1e-6, 1.0 - 1e-6)
    return -torch.log(-torch.log(u))


def _mix32(x: torch.Tensor) -> torch.Tensor:
    """
    Vectorized 32-bit bijective hash (Mueller / Prospector style) computed strictly inside
    non-negative int64 (`[0, 2^62)`) so CPU & CUDA produce bit-identical results with zero overflow.
    """
    x = x & _M32
    x = ((x ^ (x >> 16)) * _HASH_C1) & _M32
    x = ((x ^ (x >> 13)) * _HASH_C2) & _M32
    x = (x ^ (x >> 16)) & _M32
    return x


@torch.no_grad()
def tick_indexed_crn_uniform(
    base_seed: int,
    root_ids: torch.Tensor,      # (S,) int64
    replica_ids: torch.Tensor,   # (S,) int64
    ticks: torch.Tensor,         # (S,) int64
    dim: int,
    stream_id: int = 0,
) -> torch.Tensor:
    """
    Deterministic counter-based Tick-Indexed Common Random Numbers (CRN) in `(1e-6, 1 - 1e-6)`.

    Output shape: `(S, dim)` float32 on `root_ids.device`.
    Invariants:
      - Depends ONLY on `(base_seed, root_id, replica_id, tick, stream_id, elem_idx)` — NEVER on
        candidate index `k` or rollout loop step `step`.
      - Two candidate actions `k1 != k2` from the same `(root_id, replica_id)` arriving at the
        same game `tick` receive the EXACT bit-identical uniform stream.
      - Different ticks, roots, replicas, or stream IDs receive independent streams.
    """
    dev = root_ids.device
    r_id = root_ids.to(dtype=torch.int64).reshape(-1)
    rep_id = replica_ids.to(dtype=torch.int64).reshape(-1)
    tk = ticks.to(dtype=torch.int64).reshape(-1)
    if not (r_id.shape == rep_id.shape == tk.shape):
        raise ValueError(
            f"root_ids, replica_ids, ticks must share shape, got {r_id.shape}, {rep_id.shape}, {tk.shape}"
        )

    seed_v = int(base_seed) & _M32
    stream_v = (int(stream_id) & _M32) * _HASH_C5
    h = _mix32(torch.full_like(r_id, (seed_v ^ stream_v) & _M32))
    h = _mix32(h ^ ((r_id & _M32) * _HASH_C3))
    h = _mix32(h ^ ((rep_id & _M32) * _HASH_C4))
    h = _mix32(h ^ ((tk & _M32) * _HASH_C2))
    # Also mix upper 32 bits of tick if ever > 2^32
    h = _mix32(h ^ (((tk >> 32) & _M32) * _HASH_C1))

    elem = torch.arange(int(dim), device=dev, dtype=torch.int64).unsqueeze(0)  # (1, dim)
    u32 = _mix32(h.unsqueeze(1) ^ ((elem + 1) * _HASH_C5))
    u = (u32.to(torch.float32) + 0.5) * (1.0 / 4294967296.0)
    return u.clamp(1e-6, 1.0 - 1e-6)


@torch.no_grad()
def tick_indexed_crn_gumbel(
    base_seed: int,
    root_ids: torch.Tensor,      # (S,) int64
    replica_ids: torch.Tensor,   # (S,) int64
    ticks: torch.Tensor,         # (S,) int64
    dim: int,
    stream_id: int = 0,
) -> torch.Tensor:
    """Tick-indexed CRN standard Gumbel(0, 1) noise: `-log(-log(U))` of shape `(S, dim)` float32."""
    u = tick_indexed_crn_uniform(base_seed, root_ids, replica_ids, ticks, dim, stream_id=stream_id)
    return -torch.log(-torch.log(u))


@torch.no_grad()
def compute_completed_q_policy_target(
    type_logits: torch.Tensor,            # (B, A) float
    type_mask: torch.Tensor,              # (B, A) bool
    cand_types: torch.Tensor,             # (B, K) int64
    cand_valid: torch.Tensor,             # (B, K) bool
    q_hat: torch.Tensor,                  # (B, K) float
    root_val: torch.Tensor,               # (B,) float
    visit_counts: Optional[Union[torch.Tensor, float, int]] = None,
    c_visit: float = DEFAULT_C_VISIT,
    c_scale: float = DEFAULT_C_SCALE,
) -> Dict[str, torch.Tensor]:
    """
    Gumbel MuZero Completed-Q Policy Improvement Transform (Danihelka et al., ICLR 2022).

    For each root `b`:
      1. `pi_prior = softmax(type_logits)` strictly over legal actions `type_mask[b]`.
      2. Visited legal actions `a in V_b` receive empirical rollout value `Q_hat(a)` and visit count `N(a)`.
      3. Mixed value estimate (Gumbel MuZero Eq. 33):
           `v_mix = (V(s) + N_total * Q_vis_prior_mean) / (1 + N_total)`
         where `Q_vis_prior_mean = sum_{a in V_b} pi_prior(a) * Q_hat(a) / sum_{a in V_b} pi_prior(a)`
         (falling back to visit-weighted mean if `sum pi_prior(V_b) <= 1e-8`, or `V(s)` if `N_total == 0`).
      4. Completed Q-values over ALL actions:
           `Q_completed(a) = Q_hat(a)` if `a in V_b` else `v_mix`.
      5. Monotonic value transform:
           `sigma(Q_completed) = (c_visit + max_n) * c_scale * Q_completed`.
      6. Improved policy strictly over legal actions:
           `pi_improved = softmax(logits + sigma(Q_completed))` over `type_mask` (strictly `0.0` on illegal).
      7. Value target: `v_target = sum_a pi_improved(a) * Q_completed(a)` clamped to `[0, 1]`.

    Invariants:
      - Unvisited legal actions receive `v_mix` (never 0 or -inf), preventing unvisited-logit collapse.
      - Illegal actions receive strictly `0.0` probability mass.
      - A/A null property: when all visited `Q_hat` equal `v_mix` (e.g., constant value `q0` with
        `V(s) == q0`, or all legal actions visited with identical `Q_hat`), `sigma(Q_completed)` is
        constant across legal actions and `pi_improved == pi_prior` to machine precision (`< 1e-6`).
    """
    logits = type_logits.float()
    mask = type_mask.to(dtype=torch.bool)
    B, A = logits.shape
    dev = logits.device

    neg_inf = torch.full_like(logits, float("-inf"))
    any_legal = mask.any(dim=-1, keepdim=True)
    safe_mask = torch.where(any_legal, mask, torch.ones_like(mask))

    prior_logits = torch.where(safe_mask, logits, neg_inf)
    pi_prior = F.softmax(prior_logits, dim=-1)
    pi_prior = torch.where(mask, pi_prior, torch.zeros_like(pi_prior))

    ct = cand_types.to(device=dev, dtype=torch.long)
    cv = cand_valid.to(device=dev, dtype=torch.bool)
    qh = q_hat.to(device=dev, dtype=torch.float32)
    rv = root_val.to(device=dev, dtype=torch.float32).reshape(B)

    # Filter candidates to strictly valid AND legal actions
    cand_in_range = (ct >= 0) & (ct < A)
    ct_safe = ct.clamp(0, A - 1)
    cand_legal = mask.gather(1, ct_safe)
    eff_valid = cv & cand_in_range & cand_legal

    if visit_counts is None:
        vc_k = torch.ones_like(qh, dtype=torch.float32)
    elif isinstance(visit_counts, (int, float)):
        vc_k = torch.full_like(qh, float(visit_counts), dtype=torch.float32)
    else:
        vc_k = visit_counts.to(device=dev, dtype=torch.float32).expand_as(qh)
    vc_k = torch.where(eff_valid, vc_k.clamp_min(0.0), torch.zeros_like(qh))

    # Aggregate visit counts and visit-weighted Q onto full (B, A) support (safe even if duplicates occur)
    visit_counts_full = torch.zeros((B, A), dtype=torch.float32, device=dev)
    q_weighted_sum_full = torch.zeros((B, A), dtype=torch.float32, device=dev)
    visit_counts_full.scatter_add_(1, ct_safe, vc_k)
    q_weighted_sum_full.scatter_add_(1, ct_safe, vc_k * qh)

    visited_mask = (visit_counts_full > 0.0) & mask
    q_visited_full = torch.where(
        visited_mask,
        q_weighted_sum_full / visit_counts_full.clamp_min(1e-8),
        torch.zeros_like(q_weighted_sum_full),
    )

    # Prior-weighted empirical mean over visited actions -> v_mix (Gumbel MuZero Eq. 33)
    n_total = visit_counts_full.sum(dim=-1)  # (B,)
    p_vis = (pi_prior * visited_mask.float()).sum(dim=-1)  # (B,)
    q_vis_prior_num = (pi_prior * q_visited_full * visited_mask.float()).sum(dim=-1)
    q_vis_visit_mean = q_weighted_sum_full.sum(dim=-1) / n_total.clamp_min(1e-8)

    q_vis_mean = torch.where(
        p_vis > 1e-8,
        q_vis_prior_num / p_vis.clamp_min(1e-8),
        torch.where(n_total > 0.0, q_vis_visit_mean, rv),
    )
    v_mix = torch.where(
        n_total > 0.0,
        (rv + n_total * q_vis_mean) / (1.0 + n_total),
        rv,
    )

    # Completed Q-values over ALL actions: Q_hat(a) if visited else v_mix
    q_completed = torch.where(visited_mask, q_visited_full, v_mix.unsqueeze(-1))

    # Gumbel MuZero sigma(Q) = (c_visit + max_n) * c_scale * Q_completed
    max_n = visit_counts_full.max(dim=-1, keepdim=True).values  # (B, 1)
    sigma_scale = (float(c_visit) + max_n) * float(c_scale)
    sigma_q = sigma_scale * q_completed

    # Shift by v_mix before softmax (mathematically invariant, improves fp32 conditioning)
    sigma_centered = sigma_scale * (q_completed - v_mix.unsqueeze(-1))
    imp_logits = torch.where(safe_mask, logits + sigma_centered, neg_inf)
    pi_improved = F.softmax(imp_logits, dim=-1)
    pi_improved = torch.where(mask, pi_improved, torch.zeros_like(pi_improved))

    v_target = (pi_improved * q_completed).sum(dim=-1).clamp(0.0, 1.0)

    return {
        "pi_improved": pi_improved,
        "pi_prior": pi_prior,
        "q_completed": q_completed,
        "v_mix": v_mix,
        "v_target": v_target,
        "sigma_q": sigma_q,
        "visited_mask": visited_mask,
        "visit_counts": visit_counts_full,
    }


def compute_soft_kl_distill_loss(
    type_logits: torch.Tensor,          # (B, A) float
    pi_improved: torch.Tensor,          # (B, A) float target distribution
    type_mask: torch.Tensor,            # (B, A) bool legal actions
    temperature: float = 1.0,
    kl_weight: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Soft forward-KL policy distillation `KL(pi_improved || pi_theta)` strictly over legal actions.

    Replaces hard argmax `pl_loss` / truncated-support targets:
      - Strictly masks both `pi_improved` and `pi_theta` to `type_mask` (zero illegal gradient, zero NaN).
      - Equals `0.0` when `pi_theta == pi_improved`.
      - Supports optional `temperature > 0` (applied consistently to target and student distributions)
        and `kl_weight >= 0`.
    """
    T = float(temperature)
    if T <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    w = float(kl_weight)
    if w < 0.0:
        raise ValueError(f"kl_weight must be >= 0, got {kl_weight}")

    logits = type_logits.float()
    mask = type_mask.to(dtype=torch.bool)
    any_legal = mask.any(dim=-1, keepdim=True)
    safe_mask = torch.where(any_legal, mask, torch.ones_like(mask))
    neg_inf = torch.full_like(logits, float("-inf"))

    # Sanitize and renormalize target distribution strictly over legal actions
    pi_raw = torch.where(mask, pi_improved.float().clamp_min(0.0), torch.zeros_like(logits))
    pi_sum = pi_raw.sum(dim=-1, keepdim=True)
    uniform_legal = mask.float() / mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
    pi_tgt = torch.where(pi_sum > 1e-12, pi_raw / pi_sum.clamp_min(1e-12), uniform_legal)

    # Apply temperature consistently to student and target if T != 1.0
    if abs(T - 1.0) > 1e-7:
        pos_raw = mask & (pi_tgt > 0.0)
        safe_pi_raw = torch.where(pos_raw, pi_tgt, torch.ones_like(pi_tgt))
        tgt_logits_t = torch.where(pos_raw, safe_pi_raw.log() / T, neg_inf)
        pi_tgt = F.softmax(tgt_logits_t, dim=-1)
        pi_tgt = torch.where(pos_raw, pi_tgt, torch.zeros_like(pi_tgt))
        student_logits = logits / T
    else:
        student_logits = logits

    # Compute masked log_softmax without NaN gradients on illegal actions
    masked_student = torch.where(safe_mask, student_logits, neg_inf)
    log_p_theta = F.log_softmax(masked_student, dim=-1)

    pos = mask & (pi_tgt > 0.0)
    pi_pos = torch.where(pos, pi_tgt, torch.zeros_like(pi_tgt))
    log_pi_tgt = torch.where(pos, torch.where(pos, pi_tgt, torch.ones_like(pi_tgt)).log(), torch.zeros_like(pi_tgt))
    # Replace -inf on non-positive / illegal slots with 0 BEFORE multiplication so backward is 100% NaN-free
    safe_log_p_pos = torch.where(pos, log_p_theta, torch.zeros_like(log_p_theta))

    kl_per_row = (pi_pos * (log_pi_tgt - safe_log_p_pos)).sum(dim=-1).clamp_min(0.0)
    kl_raw = kl_per_row.mean()
    loss = w * kl_raw

    with torch.no_grad():
        p_theta = torch.where(mask, log_p_theta.exp(), torch.zeros_like(log_p_theta))
        safe_log_p_legal = torch.where(mask, log_p_theta.clamp_min(-1e6), torch.zeros_like(log_p_theta))
        policy_entropy = -(p_theta * safe_log_p_legal).sum(dim=-1).mean()
        target_entropy = -(pi_pos * log_pi_tgt).sum(dim=-1).mean()

    return loss, {
        "kl_raw": float(kl_raw.detach().item()),
        "kl_loss": float(loss.detach().item()),
        "policy_entropy": float(policy_entropy.item()),
        "target_entropy": float(target_entropy.item()),
    }


def build_distill_optimizer(
    model: nn.Module,
    actor_lr: float = 1e-4,
    critic_lr: float = 2e-4,
    weight_decay: float = 0.0,
    eps: float = 1e-5,
    actor_eps: Optional[float] = None,
) -> torch.optim.AdamW:
    """
    Creates a dedicated AdamW optimizer for search-target distillation with separate
    actor/critic learning-rate parameter groups, keeping PPO's Adam momentum/variance
    buffers completely uncontaminated.
    """
    actor_params = [p for n, p in model.named_parameters() if p.requires_grad and not _is_critic_param(n)]
    critic_params = [p for n, p in model.named_parameters() if p.requires_grad and _is_critic_param(n)]
    groups: List[Dict[str, Any]] = []
    if actor_params:
        ag: Dict[str, Any] = {"params": actor_params, "lr": float(actor_lr), "weight_decay": float(weight_decay)}
        if actor_eps is not None:
            ag["eps"] = float(actor_eps)
        groups.append(ag)
    if critic_params:
        groups.append({"params": critic_params, "lr": float(critic_lr), "weight_decay": float(weight_decay)})
    if not groups:
        raise ValueError("build_distill_optimizer found no trainable parameters on model")
    return torch.optim.AdamW(groups, eps=float(eps))


def build_distill_optimizers(
    model: nn.Module,
    actor_lr: float = 1e-4,
    critic_lr: float = 2e-4,
    weight_decay: float = 0.0,
    eps: float = 1e-5,
) -> Tuple[torch.optim.AdamW, torch.optim.AdamW]:
    """
    Creates separate `(opt_distill_actor, opt_distill_critic)` AdamW optimizers dedicated to
    counterfactual search distillation (zero PPO Adam buffer contamination).
    """
    actor_params = [p for n, p in model.named_parameters() if p.requires_grad and not _is_critic_param(n)]
    critic_params = [p for n, p in model.named_parameters() if p.requires_grad and _is_critic_param(n)]
    if not actor_params or not critic_params:
        raise ValueError(
            f"build_distill_optimizers requires both actor and critic trainable params "
            f"(got {len(actor_params)} actor, {len(critic_params)} critic)"
        )
    opt_a = torch.optim.AdamW(actor_params, lr=float(actor_lr), weight_decay=float(weight_decay), eps=float(eps))
    opt_c = torch.optim.AdamW(critic_params, lr=float(critic_lr), weight_decay=float(weight_decay), eps=float(eps))
    return opt_a, opt_c


@torch.no_grad()
def _select_gumbel_topk_candidates_impl(
    type_logits: torch.Tensor,          # (B, A) float
    type_mask: torch.Tensor,            # (B, A) bool
    K: int = 8,
    force_macro_probe: bool = True,
    generator: Optional[torch.Generator] = None,
    rounds: Optional[Sequence[int]] = None,
    n_farms: Optional[Union[Sequence[int], torch.Tensor]] = None,
    n_aces: Optional[Union[Sequence[int], torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Internal implementation of round-aware Gumbel-Top-K sampling without replacement over legal
    V5 action types, returning `(cand_types, cand_valid, macro_probed_mask)`.
    """
    B, A = type_logits.shape
    dev = type_logits.device
    K_eff = min(int(K), A)

    l = type_logits.float()
    g = _gumbel_noise_like(l, generator=generator)
    scores = (l + g).masked_fill(~type_mask, -1e9)
    top_vals, top_idx = torch.topk(scores, k=K_eff, dim=-1, largest=True, sorted=True)
    valid = top_vals > -5e8

    # Pad unused slots (when fewer than K legal actions exist) with top_idx[:, 0] (always legal)
    fallback = top_idx[:, :1].expand(B, K_eff)
    cand_types = torch.where(valid, top_idx, fallback)
    probed_cpu = np.zeros((B, K_eff), dtype=np.bool_)

    if force_macro_probe and K_eff >= 2:
        if rounds is not None and len(rounds) != B:
            raise ValueError(f"rounds length mismatch: got {len(rounds)}, expected {B}")
        n_farms_cpu: Optional[np.ndarray] = None
        if n_farms is not None:
            n_farms_cpu = (
                n_farms.detach().to(dtype=torch.int64).cpu().numpy().reshape(-1)
                if isinstance(n_farms, torch.Tensor)
                else np.asarray(n_farms, dtype=np.int64).reshape(-1)
            )
            if n_farms_cpu.shape[0] != B:
                raise ValueError(f"n_farms length mismatch: got {n_farms_cpu.shape[0]}, expected {B}")
        n_aces_cpu: Optional[np.ndarray] = None
        if n_aces is not None:
            n_aces_cpu = (
                n_aces.detach().to(dtype=torch.int64).cpu().numpy().reshape(-1)
                if isinstance(n_aces, torch.Tensor)
                else np.asarray(n_aces, dtype=np.int64).reshape(-1)
            )
            if n_aces_cpu.shape[0] != B:
                raise ValueError(f"n_aces length mismatch: got {n_aces_cpu.shape[0]}, expected {B}")
        tm_cpu = type_mask.cpu().numpy()
        ct_cpu = cand_types.cpu().numpy()
        cv_cpu = valid.cpu().numpy()

        for b in range(B):
            chosen = {int(ct_cpu[b, k]) for k in range(K_eff) if cv_cpu[b, k]}
            protected = {0}

            def _inject_one(candidates: Sequence[int]) -> bool:
                pick: Optional[int] = None
                for a in candidates:
                    if a < A and tm_cpu[b, a] and (a not in chosen):
                        pick = int(a)
                        break
                if pick is None:
                    return False
                # Place into first invalid unprotected slot, else lowest-ranked unprotected non-top-1 slot
                slot: Optional[int] = None
                for k in range(K_eff):
                    if (not cv_cpu[b, k]) and (k not in protected):
                        slot = k
                        break
                if slot is None:
                    for k in range(K_eff - 1, 0, -1):
                        if k not in protected:
                            slot = k
                            break
                if slot is None:
                    return False
                if cv_cpu[b, slot]:
                    old_a = int(ct_cpu[b, slot])
                    chosen.discard(old_a)
                ct_cpu[b, slot] = pick
                cv_cpu[b, slot] = True
                probed_cpu[b, slot] = True
                chosen.add(pick)
                protected.add(slot)
                return True

            if rounds is None:
                _inject_one(FARM_RESERVE_PROBE_PRIORITY)
            else:
                r = int(rounds[b])
                if r <= 15:
                    _inject_one(MACRO_PROBE_EARLY_PRIORITY)
                elif r <= 23:
                    both_6_7_missing = (
                        K_eff >= 6
                        and 6 < A and tm_cpu[b, 6] and (6 not in chosen)
                        and 7 < A and tm_cpu[b, 7] and (7 not in chosen)
                    )
                    if both_6_7_missing:
                        _inject_one((6,))
                        _inject_one((7,))
                    else:
                        _inject_one(MACRO_PROBE_MID_PRIORITY)
                else:
                    if K_eff >= 6:
                        _inject_one(MACRO_PROBE_LATE_GROUP1)
                        _inject_one(MACRO_PROBE_LATE_GROUP2)
                    else:
                        _inject_one(MACRO_PROBE_MID_PRIORITY)

                # Search v6 unshadowed R20+ PlaceFarm(4) & PlaceAce(5) probing (strictly gated to r >= 20)
                if r >= 20 and K_eff >= 6:
                    def _ensure_macro_present(act_id: int) -> None:
                        if not (act_id < A and tm_cpu[b, act_id]):
                            return
                        if act_id in chosen:
                            for k in range(K_eff):
                                if cv_cpu[b, k] and int(ct_cpu[b, k]) == act_id:
                                    protected.add(k)
                                    probed_cpu[b, k] = True
                                    break
                        else:
                            _inject_one((act_id,))

                    if n_farms_cpu is not None and int(n_farms_cpu[b]) < 4:
                        _ensure_macro_present(4)
                    if n_aces_cpu is not None and int(n_aces_cpu[b]) == 0:
                        _ensure_macro_present(5)

        cand_types = torch.from_numpy(ct_cpu).to(dev)
        valid = torch.from_numpy(cv_cpu).to(dev)

    macro_probed_mask = torch.from_numpy(probed_cpu).to(dev)
    return cand_types, valid, macro_probed_mask


@torch.no_grad()
def select_gumbel_topk_candidates(
    type_logits: torch.Tensor,          # (B, A) float
    type_mask: torch.Tensor,            # (B, A) bool
    K: int = 8,
    force_macro_probe: bool = True,
    generator: Optional[torch.Generator] = None,
    rounds: Optional[Sequence[int]] = None,
    n_farms: Optional[Union[Sequence[int], torch.Tensor]] = None,
    n_aces: Optional[Union[Sequence[int], torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Round-aware Gumbel-Top-K sampling without replacement over legal V5 action types.
    When `force_macro_probe=True`, injects missing high-leverage legal macro verbs into the
    lowest-ranked unprotected non-top-1 slot(s) based on round regime:
      - `rounds is None`: priority `(4, 6, 7, 5, 21, 19, 20, 22, 18)` (1 probe)
      - `r <= 15`: priority `(4, 6, 5, 7, 21, 19, 20, 22, 18)` (1 probe)
      - `16 <= r <= 23`: priority `(6, 7, 5, 4)` (1 probe, or both 6 & 7 when `K >= 6` and both legal & absent)
      - `r >= 24`: up to 2 probes when `K >= 6` — first from `(6, 4)`, second from `(7, 5)`; else 1 from `(6, 7, 5, 4)`
      - `r >= 20` and `K >= 6`: additionally ensures unshadowed `PlaceFarm (4)` when `n_farms < 4`
        and `PlaceAce (5)` when `n_aces == 0` (when legal and absent), without overwriting rank-0
        or already-protected probed slots.

    Returns:
      - `cand_types`: `(B, K)` int64 legal action types
      - `cand_valid`: `(B, K)` bool (False only if root had `< K` distinct legal actions)
    """
    cand_types, valid, _ = _select_gumbel_topk_candidates_impl(
        type_logits=type_logits,
        type_mask=type_mask,
        K=K,
        force_macro_probe=force_macro_probe,
        generator=generator,
        rounds=rounds,
        n_farms=n_farms,
        n_aces=n_aces,
    )
    return cand_types, valid


@torch.no_grad()
def _act_v5_crn_batch(
    model: V5DFAGruPolicy,
    obs_actor_gpu: torch.Tensor,          # (S, obs_dim)
    obs_priv_gpu: Optional[torch.Tensor], # (S, obs_dim) or None
    tmask_gpu: torch.Tensor,              # (S, A) bool
    pmask_gpu: torch.Tensor,              # (S, 14) int32
    cand_bits_gpu: torch.Tensor,          # (S, 3, 2) int64
    map_ids_gpu: torch.Tensor,            # (S,) int64
    awake_mask_gpu: torch.Tensor,         # (S,) bool
    h: torch.Tensor,                      # (1, S, gru_dim)
    hc: Optional[torch.Tensor],           # (1, S, gru_dim) or None
    z_gpu: Optional[torch.Tensor],        # (S, z_dim) or None
    oracle_static_keys: torch.Tensor,     # (M, 3, 128, 64)
    oracle_cand_xy: torch.Tensor,         # (M, 3, 128, 2)
    bit_masks_64: torch.Tensor,
    bit_masks_24: torch.Tensor,
    gumbel_type_crn: torch.Tensor,        # (S, A) tick-indexed CRN Gumbel noise
    gumbel_ptr_crn: torch.Tensor,         # (S, 24)
    gumbel_cand_crn: torch.Tensor,        # (S, 128)
    amp_dtype: torch.dtype,
    forced_at: Optional[torch.Tensor] = None,
    forced_arg1: Optional[torch.Tensor] = None,
    map_summary_gpu: Optional[torch.Tensor] = None,  # (S, map_summary_dim) or None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, Optional[torch.Tensor]]:
    """
    Fast tick-indexed CRN-synchronized V5 `oracle_ptr` step for paired counterfactual rollouts.
    Supports both legacy (`map_summary_dim=0`) and multi-map `decoupled_v1` (`map_summary_dim=48`)
    policies seamlessly.
    """
    S = obs_actor_gpu.shape[0]
    dev = obs_actor_gpu.device
    use_cuda = dev.type == "cuda"

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
        t_logits, _, h_cand = _forward_actor_step_compat(
            model, obs_actor_gpu, h, z=z_gpu, map_summary=map_summary_gpu, ptr_mask=pmask_gpu
        )
        if obs_priv_gpu is not None and hc is not None:
            _, hc_cand = _forward_critic_step_compat(
                model, obs_priv_gpu, hc, z=z_gpu, map_summary=map_summary_gpu
            )
        else:
            hc_cand = hc

    aw3 = awake_mask_gpu.view(1, S, 1)
    h_new = torch.where(aw3, h_cand, h)
    hc_new = torch.where(aw3, hc_cand, hc) if (hc is not None and hc_cand is not None) else hc
    h_use = h_new.squeeze(0)

    if forced_at is not None:
        at_g = forced_at
    else:
        l_t = t_logits.float().masked_fill(~tmask_gpu, -1e9)
        at_g = (l_t + gumbel_type_crn).argmax(dim=-1)

    arg1_g = forced_arg1.clone() if forced_arg1 is not None else torch.zeros((S,), dtype=torch.int64, device=dev)
    arg2_g = torch.zeros((S,), dtype=torch.int64, device=dev)

    if forced_arg1 is None:
        # Pointer verbs (6..=19)
        is_ptr = awake_mask_gpu & (at_g >= V5_PTR_TYPE_START) & (at_g < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES)
        ptr_idx = torch.nonzero(is_ptr, as_tuple=False).squeeze(-1)
        if ptr_idx.numel() > 0:
            verbs = at_g.index_select(0, ptr_idx) - V5_PTR_TYPE_START
            p_bits = pmask_gpu.index_select(0, ptr_idx).gather(1, verbs.unsqueeze(1)).squeeze(1)
            p_mask = unpack_u32_bits_24(p_bits, bit_masks_24)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                p_logits = model.tower_ptr_logits(
                    h_use.index_select(0, ptr_idx),
                    obs_actor_gpu.index_select(0, ptr_idx),
                    verbs,
                )
            p_scores = p_logits.float().masked_fill(~p_mask, -1e9) + gumbel_ptr_crn.index_select(0, ptr_idx)
            arg1_g.index_copy_(0, ptr_idx, p_scores.argmax(dim=-1))

        # Oracle placement (3..=5)
        is_place = awake_mask_gpu & (at_g >= 3) & (at_g <= 5)
        pl_idx = torch.nonzero(is_place, as_tuple=False).squeeze(-1)
        if pl_idx.numel() > 0:
            slots = at_g.index_select(0, pl_idx) - 3
            mids_p = map_ids_gpu.index_select(0, pl_idx)
            pb_sel = cand_bits_gpu.index_select(0, pl_idx).gather(
                1, slots.view(-1, 1, 1).expand(-1, 1, 2)
            ).squeeze(1)
            cmask = unpack_u64_bits_128(pb_sel, bit_masks_64)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                o_logits = model.oracle_place_logits(
                    h_use.index_select(0, pl_idx),
                    obs_actor_gpu.index_select(0, pl_idx),
                    slots,
                    mids_p,
                    oracle_static_keys,
                    oracle_cand_xy,
                )
            o_scores = o_logits.float().masked_fill(~cmask, -1e9) + gumbel_cand_crn.index_select(0, pl_idx)
            arg1_g.index_copy_(0, pl_idx, o_scores.argmax(dim=-1))

    act_cpu = torch.stack((at_g, arg1_g, arg2_g), dim=0).cpu().numpy()
    return (
        np.ascontiguousarray(act_cpu[0], dtype=np.int64),
        np.ascontiguousarray(act_cpu[1], dtype=np.int64),
        np.ascontiguousarray(act_cpu[2], dtype=np.int64),
        h_new,
        hc_new,
    )


@torch.no_grad()
def run_counterfactual_search(
    roots: Sequence[SearchRoot],
    model: V5DFAGruPolicy,
    data_dir: str = "data",
    map_paths: Sequence[str] = ("data/maps/offside.toml",),
    opp_model: Optional[V5DFAGruPolicy] = None,
    opp_mode: int = 0,
    K: int = 8,
    R: int = DEFAULT_SEARCH_ROLLOUTS,
    H: int = 48,
    frame_skip: int = 6,
    max_ticks: int = 24000,
    gamma: float = 1.0,
    c_visit: float = DEFAULT_C_VISIT,
    force_macro_probe: bool = True,
    sim2real: bool = True,
    device: Optional[torch.device] = None,
    amp_dtype: Optional[torch.dtype] = None,
    seed: int = 0,
    search_env: Optional[Any] = None,
    forbid_farm: bool = False,
    disable_reserve: bool = True,
    wait1_only: bool = False,
    *,
    c_scale: float = DEFAULT_C_SCALE,
    min_rollouts: int = MIN_SEARCH_ROLLOUTS,
    require_selfplay_roots: bool = True,
    map_summaries: Optional[torch.Tensor] = None,
    forbid_subbrf_farm_p2: bool = False,
    probe_ptr_alternatives: bool = False,
    c_scale_ptr: Optional[float] = None,
    opp_tmask_and: Optional[torch.Tensor] = None,
    opp_forbid_subbrf_farm_p2: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Batched Tick-Indexed CRN Gumbel Completed-Q Counterfactual Search over `B = len(roots)` roots.

    Fixes all 6 R6 audit issues:
      1. Completed-Q Gumbel transform (`v_mix` for unvisited legal actions, `sigma(Q) = (c_visit + max_n) * c_scale * Q`).
      2. Full-support `pi_search_type` ready for soft KL distillation (no hard-argmax `pl_loss`).
      3. Self-play-only root guard (`require_selfplay_roots=True` filters out any `is_selfplay=False` roots
         when running self-play `opp_mode == 0 and opp_model is None`).
      4. Tick-indexed CRN Gumbel streams keyed by `(seed, root_id, replica_id, tick, stream_id)` and
         enforced minimum rollout floor `R >= min_rollouts` (defaults to `R=8, min_rollouts=8`; pass
         `min_rollouts=R` explicitly only for fast unit tests).
      5. Returns pure dataset dict (`obs_actor`, `obs_priv`, `pi_search_type`, `v_target`, `map_summary`, ...)
         compatible with dedicated-optimizer distillation (`build_distill_optimizer` / `distill_search_targets`).
      6. Threads `map_summary` (`map_summary_dim=48`) and `forbid_subbrf_farm_p2` cleanly through root
         evaluation, rollout stepping, leaf critic bootstrap, and distillation dataset output for
         multi-map `decoupled_v1` policies (100% backward compatible when `map_summary_dim == 0`).
    """
    t0 = time.perf_counter()
    if len(roots) == 0:
        raise ValueError("run_counterfactual_search requires at least 1 root")

    eff_min_r = max(1, int(min_rollouts))
    if int(R) < eff_min_r:
        raise ValueError(
            f"run_counterfactual_search requires R >= {eff_min_r} paired rollouts (got R={R}); "
            f"pass min_rollouts={R} explicitly only for fast unit tests."
        )
    if int(K) < 1:
        raise ValueError(f"K must be >= 1, got {K}")
    if int(H) < 1:
        raise ValueError(f"H must be >= 1, got {H}")

    if model.spatial_arch != "oracle_ptr":
        raise ValueError(f"Counterfactual search targets oracle_ptr, got {model.spatial_arch}")

    is_ext_p1 = (int(opp_mode) == 0)
    if require_selfplay_roots and is_ext_p1 and opp_model is None:
        roots_use: List[SearchRoot] = filter_selfplay_roots(roots)
        if len(roots_use) == 0:
            raise ValueError(
                "No self-play roots remain after filtering non-self-play roots "
                "(all provided SearchRoot entries had is_selfplay=False)."
            )
    else:
        roots_use = list(roots)

    B = len(roots_use)
    dev = device if device is not None else next(model.parameters()).device
    use_cuda = dev.type == "cuda"
    dt_amp = amp_dtype if amp_dtype is not None else (torch.bfloat16 if use_cuda else torch.float32)

    K_i = int(K)
    R_i = int(R)
    G = K_i * R_i
    S = B * G

    if search_env is not None and search_env.num_envs == S:
        env = search_env
    else:
        env = btdb_env.VecOffsideEnv(
            data_dir, S, int(frame_skip), int(max_ticks), int(opp_mode),
            0.0, False, list(map_paths), 0, True, False, int(seed),
        )
    if hasattr(env, "set_disable_reserve"):
        env.set_disable_reserve(bool(disable_reserve))
    if hasattr(env, "set_wait1_only"):
        env.set_wait1_only(bool(wait1_only))
    eff_opp_forbid_subbrf = (
        bool(opp_forbid_subbrf_farm_p2)
        if (opp_forbid_subbrf_farm_p2 is not None)
        else bool(forbid_subbrf_farm_p2)
    )
    if hasattr(env, "set_forbid_subbrf_farm_p2"):
        env.set_forbid_subbrf_farm_p2(bool(forbid_subbrf_farm_p2 and (not is_ext_p1 or eff_opp_forbid_subbrf)))

    opp_tmask_and_dev = (
        opp_tmask_and.to(device=dev, dtype=torch.bool)
        if opp_tmask_and is not None
        else None
    )

    bit_masks_64 = _make_bit_masks_64(dev)
    bit_masks_24 = _make_bit_masks_24(dev)
    s2r_mask = build_sim2real_obs_mask(V5_OBS_DIM, dev, dt_amp) if sim2real else None

    cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    cand_feats_f32 = torch.from_numpy(cf_np).to(dev, dtype=torch.float32)
    cand_feats_g = cand_feats_f32.to(dtype=dt_amp)
    cand_xy_g = torch.from_numpy(cxy_np).to(dev, dtype=torch.float32)

    # Use eval weights on device
    pol = model
    pol_was_train = pol.training
    pol.eval()
    opp = opp_model if opp_model is not None else pol
    opp_was_train = opp.training
    opp.eval()

    # Resolve or auto-compute static map summaries when either policy has map_summary_dim > 0
    need_ms = (int(getattr(pol, "map_summary_dim", 0)) > 0) or (
        is_ext_p1 and int(getattr(opp, "map_summary_dim", 0)) > 0
    )
    if map_summaries is not None:
        ms_table = map_summaries.to(device=dev, dtype=dt_amp).contiguous()
    elif need_ms:
        ms_table = build_cand_map_summary(cand_feats_f32).to(device=dev, dtype=dt_amp).contiguous()
    else:
        ms_table = None
    del cand_feats_f32

    with torch.amp.autocast("cuda", dtype=dt_amp, enabled=use_cuda):
        oracle_keys = pol.encode_oracle_static_keys(cand_feats_g)
        opp_oracle_keys = opp.encode_oracle_static_keys(cand_feats_g) if opp is not pol else oracle_keys

    # 1. Rayon-parallel clone of B roots into B * (R * K) slots (layout: b * (R*K) + r * K + k)
    env.restore_groups_from_snapshots([rt.snapshot for rt in roots_use], G)

    obs0_np = np.empty((S, V5_OBS_DIM), dtype=np.uint16)
    tm0_np = np.empty((S, V5_NUM_TYPES), dtype=np.bool_)
    pm0_np = np.empty((S, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand0_np = np.empty((S, 3, 2), dtype=np.uint64)
    obs1_np = np.empty((S, V5_OBS_DIM), dtype=np.uint16) if is_ext_p1 else None
    tm1_np = np.empty((S, V5_NUM_TYPES), dtype=np.bool_) if is_ext_p1 else None
    pm1_np = np.empty((S, V5_NUM_PTR_TYPES), dtype=np.uint32) if is_ext_p1 else None
    cand1_np = np.empty((S, 3, 2), dtype=np.uint64) if is_ext_p1 else None
    rew_np = np.empty((S,), dtype=np.float32)
    done_np = np.empty((S,), dtype=np.float32)
    rnd_np = np.empty((S,), dtype=np.int32)
    win_np = np.empty((S,), dtype=np.int32)
    aw0_np = np.ones((S,), dtype=np.uint8)
    dt0_np = np.ones((S,), dtype=np.uint8)
    aw1_np = np.ones((S,), dtype=np.uint8) if is_ext_p1 else None
    dt1_np = np.ones((S,), dtype=np.uint8) if is_ext_p1 else None
    mids_np = np.empty((S,), dtype=np.int64)

    env.extract_obs_v5_into_bf16(
        obs0_np, tm0_np, pm0_np,
        place_mode="oracle_ptr",
        cand_bits_p0=cand0_np,
        obs_p1=obs1_np,
        type_mask_p1=tm1_np,
        ptr_mask_p1=pm1_np,
        cand_bits_p1=cand1_np,
        map_ids=mids_np,
    )

    # Assemble root tensors (shape B)
    root_slots = np.arange(0, S, G, dtype=np.int64)
    obs_priv_root = torch.from_numpy(obs0_np[root_slots]).view(torch.bfloat16).to(dev, dtype=dt_amp)
    obs_act_root = apply_sim2real_obs_mask(obs_priv_root, s2r_mask)
    tm_root = torch.from_numpy(tm0_np[root_slots]).to(dev)
    if forbid_farm:
        tm_root[:, 4] = False
        tm_root[:, 21] = False
    pm_root = torch.from_numpy(pm0_np[root_slots].view(np.int32)).to(dev).clone()
    if forbid_subbrf_farm_p2:
        tm_root, new_p2, new_rp2 = apply_subbrf_farm_p2_mask_gpu(
            tm_root, pm_root[:, 1], pm_root[:, 13], obs_priv_root, bit_masks_24=bit_masks_24
        )
        pm_root[:, 1] = new_p2
        pm_root[:, 13] = new_rp2
    cb_root = torch.from_numpy(cand0_np[root_slots].view(np.int64)).to(dev)  # (B, 3, 2)
    mids_root = torch.from_numpy(mids_np[root_slots]).to(dev)

    ms_root = _resolve_map_summary(
        pol,
        ms_table,
        mids_root,
        B,
        dev,
        dt_amp,
        per_root_summaries=[rt.map_summary for rt in roots_use],
    )

    h_root = torch.stack([rt.h_p0 for rt in roots_use], dim=0).unsqueeze(0).to(dev, dtype=dt_amp)
    hc_root = torch.stack([rt.hc_p0 for rt in roots_use], dim=0).unsqueeze(0).to(dev, dtype=dt_amp)
    if pol.z_dim > 0:
        z_root = torch.stack(
            [rt.z_p0 if rt.z_p0 is not None else torch.zeros(pol.z_dim) for rt in roots_use], dim=0
        ).to(dev, dtype=dt_amp)
    else:
        z_root = None

    with torch.amp.autocast("cuda", dtype=dt_amp, enabled=use_cuda):
        root_type_logits, root_h_out, _ = _forward_actor_step_compat(
            pol, obs_act_root, h_root, z=z_root, map_summary=ms_root, ptr_mask=pm_root
        )
        root_raw_v, _ = _forward_critic_step_compat(
            pol, obs_priv_root, hc_root, z=z_root, map_summary=ms_root
        )
        root_val = pol.value_from_raw(root_raw_v)

    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed) + 1337)

    # 2. Select K distinct legal candidates per root via round-aware Gumbel-Top-K (+ forced macro probe)
    root_rounds = [int(rt.round) for rt in roots_use]
    tw_own_root = obs_act_root[:, OWN_TOWERS_START:OWN_TOWERS_END].reshape(B, 24, TOWER_FEAT_DIM).float()
    tw_present_root = tw_own_root[..., 0] > 0.5
    root_n_farms = (tw_present_root & (tw_own_root[..., 2] > 0.5)).sum(dim=-1)
    root_n_aces = (tw_present_root & (tw_own_root[..., 3] > 0.5)).sum(dim=-1)
    cand_types, cand_valid, macro_probed_mask = _select_gumbel_topk_candidates_impl(
        root_type_logits,
        tm_root,
        K=K_i,
        force_macro_probe=force_macro_probe,
        generator=gen,
        rounds=root_rounds,
        n_farms=root_n_farms,
        n_aces=root_n_aces,
    )  # (B, K)

    # Resolve arg1 (pointer slot or oracle candidate) once per (b, k) using policy argmax
    cand_arg1 = torch.zeros((B, K_i), dtype=torch.int64, device=dev)
    bk_at = cand_types.reshape(-1)
    bk_b = torch.arange(B, device=dev).repeat_interleave(K_i)
    bk_h = root_h_out.index_select(0, bk_b)
    bk_obs = obs_act_root.index_select(0, bk_b)

    # Pointer candidates (6..=19)
    is_ptr_bk = (bk_at >= V5_PTR_TYPE_START) & (bk_at < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES)
    ptr_bk = torch.nonzero(is_ptr_bk, as_tuple=False).squeeze(-1)
    if ptr_bk.numel() > 0:
        verbs = bk_at.index_select(0, ptr_bk) - V5_PTR_TYPE_START
        b_sel = bk_b.index_select(0, ptr_bk)
        p_bits = pm_root.index_select(0, b_sel).gather(1, verbs.unsqueeze(1)).squeeze(1)
        p_mask = unpack_u32_bits_24(p_bits, bit_masks_24)
        with torch.amp.autocast("cuda", dtype=dt_amp, enabled=use_cuda):
            p_logits = pol.tower_ptr_logits(bk_h.index_select(0, ptr_bk), bk_obs.index_select(0, ptr_bk), verbs)
        cand_arg1.view(-1).index_copy_(0, ptr_bk, p_logits.float().masked_fill(~p_mask, -1e9).argmax(dim=-1))

    # Placement candidates (3..=5)
    is_pl_bk = (bk_at >= 3) & (bk_at <= 5)
    pl_bk = torch.nonzero(is_pl_bk, as_tuple=False).squeeze(-1)
    if pl_bk.numel() > 0:
        slots = bk_at.index_select(0, pl_bk) - 3
        b_sel = bk_b.index_select(0, pl_bk)
        mids_sel = mids_root.index_select(0, b_sel)
        pb_sel = cb_root.index_select(0, b_sel).gather(1, slots.view(-1, 1, 1).expand(-1, 1, 2)).squeeze(1)
        cmask = unpack_u64_bits_128(pb_sel, bit_masks_64)
        with torch.amp.autocast("cuda", dtype=dt_amp, enabled=use_cuda):
            o_logits = pol.oracle_place_logits(
                bk_h.index_select(0, pl_bk), bk_obs.index_select(0, pl_bk),
                slots, mids_sel, oracle_keys, cand_xy_g,
            )
        cand_arg1.view(-1).index_copy_(0, pl_bk, o_logits.float().masked_fill(~cmask, -1e9).argmax(dim=-1))

    # Optional Search-v5 Pointer-Alternative Probing for UpgradeP2 (7) and UpgradeP1 (6)
    p_logits_p1: Optional[torch.Tensor] = None
    p_logits_p2: Optional[torch.Tensor] = None
    p_mask_p1: Optional[torch.Tensor] = None
    p_mask_p2: Optional[torch.Tensor] = None
    if probe_ptr_alternatives and K_i >= 4:
        v0_b = torch.zeros((B,), dtype=torch.int64, device=dev)
        v1_b = torch.ones((B,), dtype=torch.int64, device=dev)
        with torch.amp.autocast("cuda", dtype=dt_amp, enabled=use_cuda):
            p_logits_p1 = pol.tower_ptr_logits(root_h_out, obs_act_root, v0_b).float()  # (B, 24)
            p_logits_p2 = pol.tower_ptr_logits(root_h_out, obs_act_root, v1_b).float()  # (B, 24)
        p_mask_p1 = unpack_u32_bits_24(pm_root[:, 0], bit_masks_24)  # (B, 24) bool
        p_mask_p2 = unpack_u32_bits_24(pm_root[:, 1], bit_masks_24)  # (B, 24) bool

        tw_own = obs_act_root[:, OWN_TOWERS_START:OWN_TOWERS_END].reshape(B, 24, TOWER_FEAT_DIM).float()
        tw_present = (tw_own[..., 0] > 0.5).cpu().numpy()
        tw_is_farm = tw_present & ((tw_own[..., 2] > 0.5).cpu().numpy())
        tw_is_ace = tw_present & ((tw_own[..., 3] > 0.5).cpu().numpy())
        tw_p1 = torch.round(tw_own[..., 6] * 4.0).long().clamp(0, 4).cpu().numpy()
        tw_p2 = torch.round(tw_own[..., 7] * 4.0).long().clamp(0, 4).cpu().numpy()

        tm_cpu = tm_root.cpu().numpy()
        pm1_cpu = p_mask_p1.cpu().numpy()
        pm2_cpu = p_mask_p2.cpu().numpy()
        pl1_cpu = p_logits_p1.cpu().numpy()
        pl2_cpu = p_logits_p2.cpu().numpy()
        ct_cpu = cand_types.cpu().numpy()
        cv_cpu = cand_valid.cpu().numpy()
        ca1_cpu = cand_arg1.cpu().numpy()
        mp_cpu = macro_probed_mask.cpu().numpy()

        for b in range(B):
            protected = {0} | {k for k in range(K_i) if mp_cpu[b, k]}
            r_b = int(root_rounds[b])

            def _avail_slots_count() -> int:
                return sum(1 for k in range(K_i) if ((not cv_cpu[b, k]) and (k not in protected)) or (k >= 1 and k not in protected))

            def _take_inject_slot() -> Optional[int]:
                for k in range(K_i):
                    if (not cv_cpu[b, k]) and (k not in protected):
                        return k
                for k in range(K_i - 1, 0, -1):
                    if k not in protected:
                        return k
                return None

            # 1) UpgradeP2 (verb_type=7, verb_idx=1)
            legal_p2 = [s for s in range(24) if pm2_cpu[b, s]]
            if tm_cpu[b, 7] and len(legal_p2) >= 2:
                prim_p2 = max(legal_p2, key=lambda s: float(pl2_cpu[b, s]))
                alt_pool_p2 = [s for s in legal_p2 if s != prim_p2]
                ace_03 = [s for s in alt_pool_p2 if tw_is_ace[b, s] and int(tw_p2[b, s]) == 3]
                farm_brf = [s for s in alt_pool_p2 if tw_is_farm[b, s] and int(tw_p1[b, s]) >= 4]
                bia_23 = (
                    [s for s in alt_pool_p2 if tw_is_farm[b, s] and int(tw_p1[b, s]) == 2 and int(tw_p2[b, s]) == 3]
                    if r_b >= 12
                    else []
                )
                bank_22 = (
                    [s for s in alt_pool_p2 if tw_is_farm[b, s] and int(tw_p1[b, s]) == 2 and int(tw_p2[b, s]) == 2]
                    if r_b >= 12
                    else []
                )
                ace_other = [s for s in alt_pool_p2 if tw_is_ace[b, s] and int(tw_p2[b, s]) != 3] if r_b >= 18 else []
                vb_21 = (
                    [s for s in alt_pool_p2 if tw_is_farm[b, s] and int(tw_p1[b, s]) == 2 and int(tw_p2[b, s]) == 1]
                    if r_b >= 12
                    else []
                )
                if ace_03:
                    alt_p2 = max(ace_03, key=lambda s: float(pl2_cpu[b, s]))
                elif farm_brf:
                    alt_p2 = max(farm_brf, key=lambda s: float(pl2_cpu[b, s]))
                elif bia_23:
                    alt_p2 = max(bia_23, key=lambda s: float(pl2_cpu[b, s]))
                elif bank_22:
                    alt_p2 = max(bank_22, key=lambda s: float(pl2_cpu[b, s]))
                elif ace_other:
                    alt_p2 = max(ace_other, key=lambda s: float(pl2_cpu[b, s]))
                elif vb_21:
                    alt_p2 = max(vb_21, key=lambda s: float(pl2_cpu[b, s]))
                else:
                    alt_p2 = max(alt_pool_p2, key=lambda s: float(pl2_cpu[b, s]))

                existing_7 = [k for k in range(K_i) if cv_cpu[b, k] and int(ct_cpu[b, k]) == 7]
                if existing_7:
                    k_prim = existing_7[0]
                    protected.add(k_prim)
                    ca1_cpu[b, k_prim] = prim_p2
                    k_alt = _take_inject_slot()
                    if k_alt is not None:
                        ct_cpu[b, k_alt] = 7
                        cv_cpu[b, k_alt] = True
                        ca1_cpu[b, k_alt] = alt_p2
                        protected.add(k_alt)
                elif _avail_slots_count() >= 2:
                    k_prim = _take_inject_slot()
                    if k_prim is not None:
                        ct_cpu[b, k_prim] = 7
                        cv_cpu[b, k_prim] = True
                        ca1_cpu[b, k_prim] = prim_p2
                        protected.add(k_prim)
                        k_alt = _take_inject_slot()
                        if k_alt is not None:
                            ct_cpu[b, k_alt] = 7
                            cv_cpu[b, k_alt] = True
                            ca1_cpu[b, k_alt] = alt_p2
                            protected.add(k_alt)

            # 2) UpgradeP1 (verb_type=6, verb_idx=0)
            legal_p1 = [s for s in range(24) if pm1_cpu[b, s]]
            if tm_cpu[b, 6] and len(legal_p1) >= 2:
                prim_p1 = max(legal_p1, key=lambda s: float(pl1_cpu[b, s]))
                alt_pool_p1 = [s for s in legal_p1 if s != prim_p1]
                farm_30 = [s for s in alt_pool_p1 if tw_is_farm[b, s] and int(tw_p1[b, s]) == 3]
                farm_lt3 = [s for s in alt_pool_p1 if tw_is_farm[b, s] and int(tw_p1[b, s]) < 3]
                if farm_30:
                    alt_p1 = max(farm_30, key=lambda s: float(pl1_cpu[b, s]))
                elif farm_lt3:
                    alt_p1 = max(farm_lt3, key=lambda s: float(pl1_cpu[b, s]))
                else:
                    alt_p1 = max(alt_pool_p1, key=lambda s: float(pl1_cpu[b, s]))

                existing_6 = [k for k in range(K_i) if cv_cpu[b, k] and int(ct_cpu[b, k]) == 6]
                if existing_6:
                    k_prim = existing_6[0]
                    protected.add(k_prim)
                    ca1_cpu[b, k_prim] = prim_p1
                    k_alt = _take_inject_slot()
                    if k_alt is not None:
                        ct_cpu[b, k_alt] = 6
                        cv_cpu[b, k_alt] = True
                        ca1_cpu[b, k_alt] = alt_p1
                        protected.add(k_alt)
                elif _avail_slots_count() >= 2:
                    k_prim = _take_inject_slot()
                    if k_prim is not None:
                        ct_cpu[b, k_prim] = 6
                        cv_cpu[b, k_prim] = True
                        ca1_cpu[b, k_prim] = prim_p1
                        protected.add(k_prim)
                        k_alt = _take_inject_slot()
                        if k_alt is not None:
                            ct_cpu[b, k_alt] = 6
                            cv_cpu[b, k_alt] = True
                            ca1_cpu[b, k_alt] = alt_p1
                            protected.add(k_alt)

        cand_types = torch.from_numpy(ct_cpu).to(dev)
        cand_valid = torch.from_numpy(cv_cpu).to(dev)
        cand_arg1 = torch.from_numpy(ca1_cpu).to(dev)

    # Tile (B, K) -> (B, R, K) -> (S,) forced step-0 actions
    forced_at_0 = cand_types.unsqueeze(1).expand(B, R_i, K_i).reshape(S)
    forced_a1_0 = cand_arg1.unsqueeze(1).expand(B, R_i, K_i).reshape(S)

    # Tile hidden states across (B, G) -> (S,)
    h_p0 = h_root.repeat_interleave(G, dim=1)
    hc_p0 = hc_root.repeat_interleave(G, dim=1)
    z_all = z_root.repeat_interleave(G, dim=0) if z_root is not None else None
    if is_ext_p1:
        h_p1_list = [
            rt.h_p1 if rt.h_p1 is not None else torch.zeros(opp.gru_dim) for rt in roots_use
        ]
        h_p1 = torch.stack(h_p1_list, dim=0).unsqueeze(0).to(dev, dtype=dt_amp).repeat_interleave(G, dim=1)
        if opp.z_dim > 0:
            z_p1_root = torch.stack(
                [rt.z_p1 if rt.z_p1 is not None else torch.zeros(opp.z_dim) for rt in roots_use], dim=0
            ).to(dev, dtype=dt_amp)
            z_p1_all: Optional[torch.Tensor] = z_p1_root.repeat_interleave(G, dim=0)
        else:
            z_p1_all = None
    else:
        h_p1 = None
        z_p1_all = None

    # Tick-indexed CRN coordinates per slot (layout: b * (R*K) + r * K + k)
    slot_root_ids = torch.arange(B, device=dev, dtype=torch.int64).repeat_interleave(G)
    slot_rep_ids = (
        torch.arange(R_i, device=dev, dtype=torch.int64)
        .view(1, R_i, 1)
        .expand(B, R_i, K_i)
        .reshape(S)
    )
    init_ticks = torch.tensor(
        [int(getattr(rt, "tick", 0)) for rt in roots_use], device=dev, dtype=torch.int64
    ).repeat_interleave(G)
    slot_ticks_p0 = init_ticks.clone()
    slot_ticks_p1 = init_ticks.clone()

    ep_done = torch.zeros((S,), dtype=torch.bool, device=dev)
    term_val = torch.full((S,), 0.5, dtype=torch.float32, device=dev)
    total_dt = torch.zeros((S,), dtype=torch.float32, device=dev)

    # 3. Roll out H macro steps with exact Tick-Indexed CRN Gumbel noise across K!
    for step in range(int(H)):
        if ep_done.all():
            break

        obs0_priv_g = torch.from_numpy(obs0_np).view(torch.bfloat16).to(dev, dtype=dt_amp)
        obs0_act_g = apply_sim2real_obs_mask(obs0_priv_g, s2r_mask)
        tm0_g = torch.from_numpy(tm0_np).to(dev)
        if forbid_farm:
            tm0_g[:, 4] = False
            tm0_g[:, 21] = False
        pm0_g = torch.from_numpy(pm0_np.view(np.int32)).to(dev).clone()
        if forbid_subbrf_farm_p2:
            tm0_g, np2_0, nrp2_0 = apply_subbrf_farm_p2_mask_gpu(
                tm0_g, pm0_g[:, 1], pm0_g[:, 13], obs0_priv_g, bit_masks_24=bit_masks_24
            )
            pm0_g[:, 1] = np2_0
            pm0_g[:, 13] = nrp2_0
        cb0_g = torch.from_numpy(cand0_np.view(np.int64)).to(dev)
        mi_g = torch.from_numpy(mids_np).to(dev)
        aw0_g = torch.from_numpy(aw0_np > 0).to(dev)

        ms_step_p0 = _resolve_map_summary(pol, ms_table, mi_g, S, dev, dt_amp)

        # Tick-indexed CRN Gumbel noise: bit-identical for candidates k1, k2 at the same (b, r, tick)!
        g0_t = tick_indexed_crn_gumbel(
            seed, slot_root_ids, slot_rep_ids, slot_ticks_p0, V5_NUM_TYPES, stream_id=_CRN_STREAM_P0_TYPE
        )
        g0_p = tick_indexed_crn_gumbel(
            seed, slot_root_ids, slot_rep_ids, slot_ticks_p0, 24, stream_id=_CRN_STREAM_P0_PTR
        )
        g0_c = tick_indexed_crn_gumbel(
            seed, slot_root_ids, slot_rep_ids, slot_ticks_p0, 128, stream_id=_CRN_STREAM_P0_CAND
        )

        at0_np, a10_np, a20_np, h_p0, hc_p0 = _act_v5_crn_batch(
            model=pol,
            obs_actor_gpu=obs0_act_g,
            obs_priv_gpu=obs0_priv_g,
            tmask_gpu=tm0_g,
            pmask_gpu=pm0_g,
            cand_bits_gpu=cb0_g,
            map_ids_gpu=mi_g,
            awake_mask_gpu=aw0_g,
            h=h_p0,
            hc=hc_p0,
            z_gpu=z_all,
            oracle_static_keys=oracle_keys,
            oracle_cand_xy=cand_xy_g,
            bit_masks_64=bit_masks_64,
            bit_masks_24=bit_masks_24,
            gumbel_type_crn=g0_t,
            gumbel_ptr_crn=g0_p,
            gumbel_cand_crn=g0_c,
            amp_dtype=dt_amp,
            forced_at=forced_at_0 if step == 0 else None,
            forced_arg1=forced_a1_0 if step == 0 else None,
            map_summary_gpu=ms_step_p0,
        )

        at1_np = a11_np = a21_np = None
        if is_ext_p1:
            obs1_priv_g = torch.from_numpy(obs1_np).view(torch.bfloat16).to(dev, dtype=dt_amp)
            obs1_act_g = apply_sim2real_obs_mask(obs1_priv_g, s2r_mask)
            if int(opp.obs_dim) > int(obs1_act_g.shape[-1]):
                pad_cols = int(opp.obs_dim) - int(obs1_act_g.shape[-1])
                obs1_act_g = torch.cat(
                    (obs1_act_g, torch.zeros((S, pad_cols), dtype=obs1_act_g.dtype, device=dev)),
                    dim=-1,
                )
            tm1_g = torch.from_numpy(tm1_np).to(dev)
            if opp_tmask_and_dev is not None:
                tm1_g = tm1_g & opp_tmask_and_dev
            elif forbid_farm:
                tm1_g[:, 4] = False
                tm1_g[:, 21] = False
            pm1_g = torch.from_numpy(pm1_np.view(np.int32)).to(dev).clone()
            if eff_opp_forbid_subbrf:
                tm1_g, np2_1, nrp2_1 = apply_subbrf_farm_p2_mask_gpu(
                    tm1_g, pm1_g[:, 1], pm1_g[:, 13], obs1_priv_g, bit_masks_24=bit_masks_24
                )
                pm1_g[:, 1] = np2_1
                pm1_g[:, 13] = nrp2_1
            cb1_g = torch.from_numpy(cand1_np.view(np.int64)).to(dev)
            aw1_g = torch.from_numpy(aw1_np > 0).to(dev)

            ms_step_p1 = _resolve_map_summary(opp, ms_table, mi_g, S, dev, dt_amp)

            g1_t = tick_indexed_crn_gumbel(
                seed, slot_root_ids, slot_rep_ids, slot_ticks_p1, V5_NUM_TYPES, stream_id=_CRN_STREAM_P1_TYPE
            )
            g1_p = tick_indexed_crn_gumbel(
                seed, slot_root_ids, slot_rep_ids, slot_ticks_p1, 24, stream_id=_CRN_STREAM_P1_PTR
            )
            g1_c = tick_indexed_crn_gumbel(
                seed, slot_root_ids, slot_rep_ids, slot_ticks_p1, 128, stream_id=_CRN_STREAM_P1_CAND
            )

            at1_np, a11_np, a21_np, h_p1, _ = _act_v5_crn_batch(
                model=opp,
                obs_actor_gpu=obs1_act_g,
                obs_priv_gpu=None,
                tmask_gpu=tm1_g,
                pmask_gpu=pm1_g,
                cand_bits_gpu=cb1_g,
                map_ids_gpu=mi_g,
                awake_mask_gpu=aw1_g,
                h=h_p1,
                hc=None,
                z_gpu=z_p1_all,
                oracle_static_keys=opp_oracle_keys,
                oracle_cand_xy=cand_xy_g,
                bit_masks_64=bit_masks_64,
                bit_masks_24=bit_masks_24,
                gumbel_type_crn=g1_t,
                gumbel_ptr_crn=g1_p,
                gumbel_cand_crn=g1_c,
                amp_dtype=dt_amp,
                map_summary_gpu=ms_step_p1,
            )

        env.step_v5_into_bf16(
            at0_np, a10_np, a20_np,
            at1_np, a11_np, a21_np,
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
        )

        # Advance per-slot simulation ticks (dt * frame_skip) for tick-indexed CRN
        dt0_i64 = torch.from_numpy(dt0_np.astype(np.int64)).to(dev)
        slot_ticks_p0 = torch.where(ep_done, slot_ticks_p0, slot_ticks_p0 + dt0_i64 * int(frame_skip))
        if is_ext_p1 and dt1_np is not None:
            dt1_i64 = torch.from_numpy(dt1_np.astype(np.int64)).to(dev)
            slot_ticks_p1 = torch.where(ep_done, slot_ticks_p1, slot_ticks_p1 + dt1_i64 * int(frame_skip))

        # Accumulate dt & record first-termination win/loss/draw outcome
        dt_step_g = dt0_i64.to(torch.float32)
        total_dt = torch.where(ep_done, total_dt, total_dt + dt_step_g)

        just_done = (~ep_done) & (torch.from_numpy(done_np > 0.5).to(dev))
        if just_done.any():
            win_g = torch.from_numpy(win_np.astype(np.float32)).to(dev)
            y_term = torch.where(
                win_g > 0.5,
                torch.ones_like(win_g),
                torch.where(win_g < -0.5, torch.zeros_like(win_g), torch.full_like(win_g, 0.5)),
            )
            term_val = torch.where(just_done, y_term, term_val)
            ep_done = ep_done | just_done

    # 4. Bootstrap non-terminal leaves with unmasked privileged BCE critic V_c(s_H)
    obs_leaf_priv = torch.from_numpy(obs0_np).view(torch.bfloat16).to(dev, dtype=dt_amp)
    mi_leaf_g = torch.from_numpy(mids_np).to(dev)
    ms_leaf = _resolve_map_summary(pol, ms_table, mi_leaf_g, S, dev, dt_amp)
    with torch.amp.autocast("cuda", dtype=dt_amp, enabled=use_cuda):
        raw_leaf_v, _ = _forward_critic_step_compat(
            pol, obs_leaf_priv, hc_p0, z=z_all, map_summary=ms_leaf
        )
        leaf_boot_v = pol.value_from_raw(raw_leaf_v)

    if gamma < 1.0:
        g_pow = torch.pow(torch.full_like(total_dt, float(gamma)), total_dt.clamp_min(1.0))
        leaf_boot_v = 0.5 + g_pow * (leaf_boot_v - 0.5)

    leaf_v = torch.where(ep_done, term_val, leaf_boot_v)              # (S,)
    q_hat = leaf_v.view(B, R_i, K_i).mean(dim=1)                      # (B, K) in [0, 1]

    # 5. Two-Level Completed-Q Policy Improvement:
    #    Level-2 (Head-2 Pointer): for each (b, v in {0, 1}) with >=2 distinct legal slots,
    #    compute Completed-Q target `pi_search_ptr[b, v]` and collapse duplicates into ONE
    #    Head-1 entry with `q_verb_eff = cq_ptr["v_target"][0]` (single visit weight `R_i`,
    #    exact A/A null property for BOTH Head-1 and Head-2!).
    eff_c_scale_ptr = (
        float(c_scale) if (c_scale_ptr is None or float(c_scale_ptr) <= 0.0) else float(c_scale_ptr)
    )
    ptr_has_target = torch.zeros((B, 2), dtype=torch.bool, device=dev)
    ptr_masks_p12 = torch.zeros((B, 2, 24), dtype=torch.bool, device=dev)
    pi_search_ptr = torch.zeros((B, 2, 24), dtype=torch.float32, device=dev)

    cand_types_h1 = cand_types.clone()
    cand_valid_h1 = cand_valid.clone()
    q_hat_h1 = q_hat.clone()

    if p_logits_p1 is not None and p_logits_p2 is not None and p_mask_p1 is not None and p_mask_p2 is not None:
        ct_l2 = cand_types.cpu().numpy()
        cv_l2 = cand_valid.cpu().numpy()
        ca1_l2 = cand_arg1.cpu().numpy()
        pm_l2 = (p_mask_p1, p_mask_p2)
        pl_l2 = (p_logits_p1, p_logits_p2)
        for b in range(B):
            for v in (0, 1):
                verb_type = 6 + v
                idx_bv = [k for k in range(K_i) if cv_l2[b, k] and int(ct_l2[b, k]) == verb_type]
                if len(idx_bv) < 2:
                    continue
                pm_bv = pm_l2[v][b]  # (24,) bool
                pl_bv = pl_l2[v][b]  # (24,) float32
                legal_slots_bv = {
                    int(ca1_l2[b, k])
                    for k in idx_bv
                    if 0 <= int(ca1_l2[b, k]) < 24 and bool(pm_bv[int(ca1_l2[b, k])].item())
                }
                if len(legal_slots_bv) < 2:
                    continue
                idx_t = torch.tensor(idx_bv, dtype=torch.long, device=dev)
                slots_bv = cand_arg1[b, idx_t].unsqueeze(0)                              # (1, m)
                valid_bv = torch.ones((1, len(idx_bv)), dtype=torch.bool, device=dev)    # (1, m)
                q_hat_bv = q_hat[b, idx_t].unsqueeze(0)                                  # (1, m)
                cq_ptr = compute_completed_q_policy_target(
                    type_logits=pl_bv.unsqueeze(0),
                    type_mask=pm_bv.unsqueeze(0),
                    cand_types=slots_bv,
                    cand_valid=valid_bv,
                    q_hat=q_hat_bv,
                    root_val=root_val[b : b + 1],
                    visit_counts=float(R_i),
                    c_visit=float(c_visit),
                    c_scale=eff_c_scale_ptr,
                )
                ptr_has_target[b, v] = True
                ptr_masks_p12[b, v] = pm_bv
                pi_search_ptr[b, v] = cq_ptr["pi_improved"][0]
                q_verb_eff = float(cq_ptr["v_target"][0].item())
                k_keep = idx_bv[0]
                q_hat_h1[b, k_keep] = q_verb_eff
                cand_valid_h1[b, k_keep] = True
                for k_drop in idx_bv[1:]:
                    cand_valid_h1[b, k_drop] = False

    # Level-1 (Head-1 Action Type) Completed-Q over FULL legal action support (deduplicated)
    cq = compute_completed_q_policy_target(
        type_logits=root_type_logits,
        type_mask=tm_root,
        cand_types=cand_types_h1,
        cand_valid=cand_valid_h1,
        q_hat=q_hat_h1,
        root_val=root_val,
        visit_counts=float(R_i),
        c_visit=float(c_visit),
        c_scale=float(c_scale),
    )
    pi_search_type = cq["pi_improved"]                                # (B, A)
    v_mix = cq["v_mix"]                                               # (B,)
    v_target = cq["v_target"]                                         # (B,)
    q_completed = cq["q_completed"]                                   # (B, A)

    # Extract best placement candidate metadata (for diagnostics only; argmax pl_loss is removed!)
    pi_on_cands = pi_search_type.gather(1, cand_types).masked_fill(~cand_valid, -1.0)
    best_k = pi_on_cands.argmax(dim=-1)                               # (B,)
    best_at = cand_types.gather(1, best_k.unsqueeze(1)).squeeze(1)    # (B,)
    best_a1 = cand_arg1.gather(1, best_k.unsqueeze(1)).squeeze(1)     # (B,)
    is_best_place = (best_at >= 3) & (best_at <= 5)
    best_place_slot = torch.where(is_best_place, best_at - 3, torch.full_like(best_at, -1))
    best_cand_idx = torch.where(is_best_place, best_a1, torch.full_like(best_a1, -1))
    safe_slot = best_place_slot.clamp(0, 2)
    place_mask = cb_root.gather(1, safe_slot.view(B, 1, 1).expand(B, 1, 2)).squeeze(1)  # (B, 2) int64

    # Diagnostics
    q_masked_hi = q_hat.masked_fill(~cand_valid, -1e9).max(dim=-1).values
    q_masked_lo = q_hat.masked_fill(~cand_valid, 1e9).min(dim=-1).values
    q_spread = (q_masked_hi - q_masked_lo).clamp_min(0.0)
    n_ptr_targets = int(ptr_has_target.sum().item())

    _, kl_prior_metrics = compute_soft_kl_distill_loss(
        root_type_logits, pi_search_type, tm_root, temperature=1.0, kl_weight=1.0
    )

    if pol_was_train:
        pol.train()
    if opp_was_train:
        opp.train()

    return {
        "obs_actor": obs_act_root.detach(),
        "obs_priv": obs_priv_root.detach(),
        "z": z_root.detach() if z_root is not None else None,
        "h_init": h_root.detach(),
        "hc_init": hc_root.detach(),
        "type_mask": tm_root.detach(),
        "ptr_mask_p12": pm_root[:, :2].detach(),
        "pi_search_type": pi_search_type.detach(),
        "pi_prior_type": cq["pi_prior"].detach(),
        "q_completed": q_completed.detach(),
        "v_mix": v_mix.detach(),
        "v_target": v_target.detach(),
        "best_cand_idx": best_cand_idx.detach(),
        "best_place_slot": best_place_slot.detach(),
        "place_mask": place_mask.detach(),
        "map_ids": mids_root.detach(),
        "map_summary": ms_root.detach() if ms_root is not None else None,
        "cand_types": cand_types.detach(),
        "cand_valid": cand_valid.detach(),
        "cand_arg1": cand_arg1.detach(),
        "q_hat": q_hat.detach(),
        "root_val": root_val.detach(),
        "ptr_has_target": ptr_has_target.detach(),
        "ptr_masks_p12": ptr_masks_p12.detach(),
        "pi_search_ptr": pi_search_ptr.detach(),
        "stats": {
            "B": B,
            "K": K_i,
            "R": R_i,
            "H": int(H),
            "q_spread_mean": float(q_spread.mean().item()),
            "q_spread_max": float(q_spread.max().item()),
            "term_frac": float(ep_done.float().mean().item()),
            "kl_prior_to_search": float(kl_prior_metrics["kl_raw"]),
            "v_mix_mean": float(v_mix.mean().item()),
            "v_target_mean": float(v_target.mean().item()),
            "target_entropy": float(kl_prior_metrics["target_entropy"]),
            "n_ptr_targets": n_ptr_targets,
            "elapsed_s": float(time.perf_counter() - t0),
        },
    }


def concat_search_datasets(datasets: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Concatenates one or more `run_counterfactual_search` dataset dicts (e.g. SP + grouped PFSP
    batches) into ONE unified distillation dataset, concatenating batch-0 tensors along `dim=0`,
    recurrent hidden states (`h_init`, `hc_init`) along `dim=1`, handling optional fields cleanly,
    and merging summary stats.
    """
    if len(datasets) == 0:
        raise ValueError("concat_search_datasets requires at least 1 dataset")
    if len(datasets) == 1:
        ds0 = datasets[0]
        out_single = dict(ds0)
        if "stats" in ds0 and isinstance(ds0["stats"], dict):
            out_single["stats"] = dict(ds0["stats"])
        return out_single

    dev = datasets[0]["obs_actor"].device
    dim1_keys = {"h_init", "hc_init"}
    optional_keys = {"z", "map_summary", "ptr_mask", "ptr_has_target", "ptr_masks_p12", "pi_search_ptr", "cand_arg1"}

    all_keys: List[str] = []
    for ds in datasets:
        for k in ds.keys():
            if k != "stats" and k not in all_keys:
                all_keys.append(k)

    merged: Dict[str, Any] = {}
    for k in all_keys:
        vals = [ds.get(k, None) for ds in datasets]
        if all(v is None for v in vals):
            merged[k] = None
            continue
        if any(v is None for v in vals):
            if k in optional_keys:
                # Synthesize zero defaults for optional pointer fields if mixed with legacy dicts
                if k == "ptr_has_target":
                    vals = [
                        (
                            v.to(dev)
                            if v is not None
                            else torch.zeros((int(ds["obs_actor"].shape[0]), 2), dtype=torch.bool, device=dev)
                        )
                        for ds, v in zip(datasets, vals)
                    ]
                elif k == "ptr_masks_p12":
                    vals = [
                        (
                            v.to(dev)
                            if v is not None
                            else torch.zeros((int(ds["obs_actor"].shape[0]), 2, 24), dtype=torch.bool, device=dev)
                        )
                        for ds, v in zip(datasets, vals)
                    ]
                elif k == "pi_search_ptr":
                    vals = [
                        (
                            v.to(dev)
                            if v is not None
                            else torch.zeros((int(ds["obs_actor"].shape[0]), 2, 24), dtype=torch.float32, device=dev)
                        )
                        for ds, v in zip(datasets, vals)
                    ]
                else:
                    raise ValueError(f"concat_search_datasets received mixed None/Tensor for key {k!r}")
            else:
                raise ValueError(f"concat_search_datasets missing required key {k!r} in one of the datasets")
        cat_dim = 1 if k in dim1_keys else 0
        merged[k] = torch.cat([v.to(dev) for v in vals], dim=cat_dim)

    # Merge summary stats
    bs = [int(ds["stats"]["B"]) if "stats" in ds else int(ds["obs_actor"].shape[0]) for ds in datasets]
    tot_b = max(1, sum(bs))

    def _wmean(key: str, default: float = 0.0) -> float:
        return float(
            sum(float(ds.get("stats", {}).get(key, default)) * b for ds, b in zip(datasets, bs)) / float(tot_b)
        )

    st0 = datasets[0].get("stats", {})
    n_ptr_tot = (
        int(merged["ptr_has_target"].sum().item())
        if merged.get("ptr_has_target") is not None
        else int(sum(int(ds.get("stats", {}).get("n_ptr_targets", 0)) for ds in datasets))
    )
    merged["stats"] = {
        "B": int(sum(bs)),
        "K": int(st0.get("K", merged["cand_types"].shape[1] if merged.get("cand_types") is not None else 0)),
        "R": int(st0.get("R", 0)),
        "H": int(st0.get("H", 0)),
        "q_spread_mean": _wmean("q_spread_mean"),
        "q_spread_max": float(max(float(ds.get("stats", {}).get("q_spread_max", 0.0)) for ds in datasets)),
        "term_frac": _wmean("term_frac"),
        "kl_prior_to_search": _wmean("kl_prior_to_search"),
        "v_mix_mean": _wmean("v_mix_mean"),
        "v_target_mean": _wmean("v_target_mean"),
        "target_entropy": _wmean("target_entropy"),
        "n_ptr_targets": n_ptr_tot,
        "elapsed_s": float(sum(float(ds.get("stats", {}).get("elapsed_s", 0.0)) for ds in datasets)),
    }
    return merged


def compute_search_distill_loss(
    model: V5DFAGruPolicy,
    dataset: Dict[str, Any],
    vf_coef: float = 0.5,
    kl_weight: float = 1.0,
    temperature: float = 1.0,
    map_summaries: Optional[torch.Tensor] = None,
    ptr_kl_weight: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Pure search-target distillation loss without mutating any optimizer state.

    Computes ONLY:
      - Head-1 soft forward-KL distillation `KL(pi_improved || pi_theta)` strictly over legal actions
        (NO hard-argmax `pl_loss`!).
      - Optional Head-2 pointer soft forward-KL distillation on `(b, v)` entries where
        `dataset["ptr_has_target"][b, v]` is True (`UpgradeP1`/`UpgradeP2`).
      - Privileged BCE critic loss against `v_target`.
      - Threads `map_summary` (`dataset["map_summary"]` or `map_summaries[map_ids]`) cleanly for
        multi-map `decoupled_v1` models while remaining 100% compatible with `map_summary_dim=0`.
    """
    dev = next(model.parameters()).device
    obs_act = dataset["obs_actor"].to(dev, dtype=torch.float32)
    obs_priv = dataset["obs_priv"].to(dev, dtype=torch.float32)
    z = dataset["z"].to(dev, dtype=torch.float32) if dataset.get("z") is not None else None
    h_init = dataset["h_init"].to(dev, dtype=torch.float32)
    hc_init = dataset["hc_init"].to(dev, dtype=torch.float32)
    tmask = dataset["type_mask"].to(dev)
    pi_target = dataset["pi_search_type"].to(dev, dtype=torch.float32)
    v_target = dataset["v_target"].to(dev, dtype=torch.float32).clamp(0.0, 1.0)
    map_ids = dataset["map_ids"].to(dev) if dataset.get("map_ids") is not None else None

    B = int(obs_act.shape[0])
    ds_ms = dataset.get("map_summary")
    if ds_ms is not None:
        ms_in = _resolve_map_summary(model, ds_ms, None, B, dev, torch.float32)
    else:
        ms_in = _resolve_map_summary(model, map_summaries, map_ids, B, dev, torch.float32)

    ds_pm = dataset.get("ptr_mask_p12", dataset.get("ptr_mask"))
    pm_in = ds_pm.to(dev) if ds_pm is not None else None
    t_logits, h_out, _ = _forward_actor_step_compat(model, obs_act, h_init, z=z, map_summary=ms_in, ptr_mask=pm_in)
    kl_loss, kl_metrics = compute_soft_kl_distill_loss(
        t_logits,
        pi_target,
        tmask,
        temperature=temperature,
        kl_weight=kl_weight,
    )

    ptr_kl_loss_val = 0.0
    ptr_kl_mean_val = 0.0
    n_ptr_targets = 0
    ptr_has = dataset.get("ptr_has_target")
    if ptr_has is not None:
        ptr_has_t = ptr_has.to(device=dev, dtype=torch.bool)
        if ptr_has_t.any():
            b_idx, v_idx = torch.nonzero(ptr_has_t, as_tuple=True)
            n_ptr_targets = int(b_idx.numel())
            ptr_masks_all = dataset["ptr_masks_p12"].to(device=dev, dtype=torch.bool)
            pi_ptr_all = dataset["pi_search_ptr"].to(device=dev, dtype=torch.float32)
            p_logits = model.tower_ptr_logits(h_out[b_idx], obs_act[b_idx], v_idx)
            ptr_kl_loss, ptr_m = compute_soft_kl_distill_loss(
                p_logits,
                pi_ptr_all[b_idx, v_idx],
                ptr_masks_all[b_idx, v_idx],
                temperature=temperature,
                kl_weight=ptr_kl_weight,
            )
            ptr_kl_loss_val = float(ptr_m["kl_loss"])
            ptr_kl_mean_val = float(ptr_m["kl_raw"])
            if float(ptr_kl_weight) > 0.0:
                kl_loss = kl_loss + ptr_kl_loss

    raw_v, _ = _forward_critic_step_compat(model, obs_priv, hc_init, z=z, map_summary=ms_in)
    vf_loss = F.binary_cross_entropy_with_logits(raw_v.float(), v_target)
    total_loss = kl_loss + float(vf_coef) * vf_loss

    metrics = {
        "kl_loss": float(kl_metrics["kl_loss"]),
        "kl_raw": float(kl_metrics["kl_raw"]),
        "ptr_kl_loss": ptr_kl_loss_val,
        "ptr_kl_mean": ptr_kl_mean_val,
        "n_ptr_targets": float(n_ptr_targets),
        "vf_loss": float(vf_loss.detach().item()),
        "pl_loss": 0.0,
        "total_loss": float(total_loss.detach().item()),
        "policy_entropy": float(kl_metrics["policy_entropy"]),
        "target_entropy": float(kl_metrics["target_entropy"]),
    }
    return total_loss, metrics


def distill_search_targets(
    model: V5DFAGruPolicy,
    opt_actor: Optional[torch.optim.Optimizer] = None,
    opt_critic: Optional[torch.optim.Optimizer] = None,
    dataset: Optional[Dict[str, Any]] = None,
    steps: int = 1,
    vf_coef: float = 0.5,
    place_coef: float = 0.0,
    max_grad_norm: float = 0.5,
    oracle_cand_feats: Optional[torch.Tensor] = None,
    oracle_cand_xy: Optional[torch.Tensor] = None,
    *,
    distill_optimizer: Optional[torch.optim.Optimizer] = None,
    kl_weight: float = 1.0,
    ptr_kl_weight: float = 1.0,
    temperature: float = 1.0,
    map_summaries: Optional[torch.Tensor] = None,
    step_optimizers: bool = True,
) -> Dict[str, float]:
    """
    Performs `steps` soft-KL (Head-1 + optional Head-2 pointer) + BCE search-target distillation
    steps on `model`.

    R6 audit fixes:
      - Argmax `pl_loss` is permanently removed (`place_coef`, `oracle_cand_feats`, `oracle_cand_xy`
        are retained as unused compatibility kwargs so existing callers never break).
      - Accepts a dedicated `distill_optimizer` (preferred: zero PPO Adam state contamination!).
        When `distill_optimizer` is passed, `opt_actor` and `opt_critic` are NEVER touched.
      - When `step_optimizers=False` (or no optimizer is provided), evaluates and returns metrics
        purely without stepping or mutating any optimizer.
      - Forwards `map_summary` cleanly for `decoupled_v1` multi-map policies.
    """
    del place_coef, oracle_cand_feats, oracle_cand_xy  # Argmax pl_loss permanently removed (R6)
    if dataset is None:
        raise ValueError("distill_search_targets requires `dataset`")

    actor_params = [p for n, p in model.named_parameters() if p.requires_grad and not _is_critic_param(n)]
    critic_params = [p for n, p in model.named_parameters() if p.requires_grad and _is_critic_param(n)]

    if distill_optimizer is not None:
        active_opts: List[torch.optim.Optimizer] = [distill_optimizer]
    else:
        active_opts = [o for o in (opt_actor, opt_critic) if o is not None]

    was_train = model.training
    if step_optimizers and active_opts:
        model.train()

    kl_before = vf_before = ent_before = ptr_kl_before = 0.0
    kl_after = vf_after = ent_after = ptr_kl_after = 0.0
    tgt_ent = 0.0
    n_ptr_targets = 0

    if not step_optimizers or not active_opts:
        with torch.no_grad():
            _, m0 = compute_search_distill_loss(
                model,
                dataset,
                vf_coef=vf_coef,
                kl_weight=kl_weight,
                ptr_kl_weight=ptr_kl_weight,
                temperature=temperature,
                map_summaries=map_summaries,
            )
        if not was_train:
            model.eval()
        return {
            "kl_before": m0["kl_loss"],
            "kl_after": m0["kl_loss"],
            "ptr_kl_before": m0["ptr_kl_mean"],
            "ptr_kl_after": m0["ptr_kl_mean"],
            "n_ptr_targets": int(m0["n_ptr_targets"]),
            "vf_before": m0["vf_loss"],
            "vf_after": m0["vf_loss"],
            "pl_loss": 0.0,
            "policy_entropy_before": m0["policy_entropy"],
            "policy_entropy_after": m0["policy_entropy"],
            "target_entropy": m0["target_entropy"],
        }

    for st in range(max(1, int(steps))):
        for opt in active_opts:
            opt.zero_grad(set_to_none=True)
        total_loss, m_st = compute_search_distill_loss(
            model,
            dataset,
            vf_coef=vf_coef,
            kl_weight=kl_weight,
            ptr_kl_weight=ptr_kl_weight,
            temperature=temperature,
            map_summaries=map_summaries,
        )
        if st == 0:
            kl_before = m_st["kl_loss"]
            ptr_kl_before = m_st["ptr_kl_mean"]
            n_ptr_targets = int(m_st["n_ptr_targets"])
            vf_before = m_st["vf_loss"]
            ent_before = m_st["policy_entropy"]
            tgt_ent = m_st["target_entropy"]
        total_loss.backward()
        if actor_params:
            torch.nn.utils.clip_grad_norm_(actor_params, float(max_grad_norm))
        if critic_params:
            torch.nn.utils.clip_grad_norm_(critic_params, float(max_grad_norm))
        for opt in active_opts:
            opt.step()

    with torch.no_grad():
        _, m_end = compute_search_distill_loss(
            model,
            dataset,
            vf_coef=vf_coef,
            kl_weight=kl_weight,
            ptr_kl_weight=ptr_kl_weight,
            temperature=temperature,
            map_summaries=map_summaries,
        )
        kl_after = m_end["kl_loss"]
        ptr_kl_after = m_end["ptr_kl_mean"]
        vf_after = m_end["vf_loss"]
        ent_after = m_end["policy_entropy"]

    if not was_train:
        model.eval()
    return {
        "kl_before": kl_before,
        "kl_after": kl_after,
        "ptr_kl_before": ptr_kl_before,
        "ptr_kl_after": ptr_kl_after,
        "n_ptr_targets": n_ptr_targets,
        "vf_before": vf_before,
        "vf_after": vf_after,
        "pl_loss": 0.0,
        "policy_entropy_before": ent_before,
        "policy_entropy_after": ent_after,
        "target_entropy": tgt_ent,
    }


@torch.no_grad()
def harvest_roots_from_policy(
    model: V5DFAGruPolicy,
    n_roots: int = 8,
    data_dir: str = "data",
    map_paths: Sequence[str] = ("data/maps/offside.toml",),
    opp_mode: int = 0,
    n_envs: int = 32,
    frame_skip: int = 6,
    max_ticks: int = 20000,
    sim2real: bool = True,
    device: Optional[torch.device] = None,
    amp_dtype: Optional[torch.dtype] = None,
    max_collect_steps: int = 240,
    forbid_subbrf_farm_p2: bool = False,
) -> List[SearchRoot]:
    """Quick helper to collect `n_roots` live `SearchRoot`s via `ConsequentialTrigger`."""
    from rl.train_v5 import act_v5_batch

    dev = device if device is not None else next(model.parameters()).device
    use_cuda = dev.type == "cuda"
    dt_amp = amp_dtype if amp_dtype is not None else (torch.bfloat16 if use_cuda else torch.float32)

    env = btdb_env.VecOffsideEnv(
        data_dir, int(n_envs), int(frame_skip), int(max_ticks), int(opp_mode),
        0.0, False, list(map_paths), 0, True, False,
    )
    if forbid_subbrf_farm_p2 and hasattr(env, "set_forbid_subbrf_farm_p2"):
        env.set_forbid_subbrf_farm_p2(True)
    is_sp = (int(opp_mode) == 0)

    bit_masks_64 = _make_bit_masks_64(dev)
    bit_masks_24 = _make_bit_masks_24(dev)
    bit_masks_16 = _make_bit_masks_16(dev)
    s2r_mask = build_sim2real_obs_mask(V5_OBS_DIM, dev, dt_amp) if sim2real else None

    cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    cf_f32 = torch.from_numpy(cf_np).to(dev, dtype=torch.float32)
    with torch.amp.autocast("cuda", dtype=dt_amp, enabled=use_cuda):
        ok = model.encode_oracle_static_keys(cf_f32.to(dtype=dt_amp))
    cxy_g = torch.from_numpy(cxy_np).to(dev, dtype=torch.float32)
    ms_table = (
        build_cand_map_summary(cf_f32).to(device=dev, dtype=dt_amp).contiguous()
        if int(getattr(model, "map_summary_dim", 0)) > 0
        else None
    )
    del cf_f32

    obs0 = np.empty((n_envs, V5_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((n_envs, V5_NUM_TYPES), dtype=np.bool_)
    pm0 = np.empty((n_envs, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand0 = np.empty((n_envs, 3, 2), dtype=np.uint64)
    obs1 = np.empty((n_envs, V5_OBS_DIM), dtype=np.uint16) if is_sp else None
    tm1 = np.empty((n_envs, V5_NUM_TYPES), dtype=np.bool_) if is_sp else None
    pm1 = np.empty((n_envs, V5_NUM_PTR_TYPES), dtype=np.uint32) if is_sp else None
    cand1 = np.empty((n_envs, 3, 2), dtype=np.uint64) if is_sp else None
    rew = np.empty((n_envs,), dtype=np.float32)
    done = np.empty((n_envs,), dtype=np.float32)
    rnd = np.ones((n_envs,), dtype=np.int32)
    win = np.empty((n_envs,), dtype=np.int32)
    aw0 = np.ones((n_envs,), dtype=np.uint8)
    dt0 = np.ones((n_envs,), dtype=np.uint8)
    aw1 = np.ones((n_envs,), dtype=np.uint8) if is_sp else None
    dt1 = np.ones((n_envs,), dtype=np.uint8) if is_sp else None
    mids = np.empty((n_envs,), dtype=np.int64)
    ticks_np = np.zeros((n_envs,), dtype=np.int64)

    env.reset_v5_into_bf16(
        obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0,
        obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1, map_ids=mids,
    )

    h0 = model.init_hidden(n_envs, dev, dtype=dt_amp)
    hc0 = model.init_critic_hidden(n_envs, dev, dtype=dt_amp)
    h1 = model.init_hidden(n_envs, dev, dtype=dt_amp) if is_sp else None

    sp_mask_np = np.full((n_envs,), is_sp, dtype=np.bool_)
    trig = ConsequentialTrigger(n_envs, entropy_thresh=0.30, cooldown_steps=15)
    roots: List[SearchRoot] = []

    for step in range(max_collect_steps):
        o0_priv = torch.from_numpy(obs0).view(torch.bfloat16).to(dev, dtype=dt_amp)
        o0_act = apply_sim2real_obs_mask(o0_priv, s2r_mask)
        tm0_g = torch.from_numpy(tm0).to(dev)
        pm0_g = torch.from_numpy(pm0.view(np.int32)).to(dev)
        cb0_g = torch.from_numpy(cand0.view(np.int64)).to(dev)
        mi_g = torch.from_numpy(mids).to(dev)
        aw0_g = torch.from_numpy(aw0 > 0).to(dev)
        ms_step = _resolve_map_summary(model, ms_table, mi_g, n_envs, dev, dt_amp)

        # Check trigger BEFORE stepping so captured snapshot & (h0, hc0, h1) match exact pre-action state!
        if step >= 8:
            with torch.amp.autocast("cuda", dtype=dt_amp, enabled=use_cuda):
                t_logits, _, _ = _forward_actor_step_compat(
                    model, o0_act, h0, map_summary=ms_step, ptr_mask=pm0_g
                )
            hits = trig.select_indices(
                o0_act, t_logits, tm0_g, rnd, aw0 > 0,
                max_triggers=n_roots - len(roots),
                is_selfplay_mask=sp_mask_np if is_sp else None,
            )
            for idx, reason in hits:
                roots.append(
                    SearchRoot(
                        snapshot=env.snapshot_env(idx),
                        h_p0=h0[0, idx].detach().float().cpu().clone(),
                        hc_p0=hc0[0, idx].detach().float().cpu().clone(),
                        h_p1=h1[0, idx].detach().float().cpu().clone() if h1 is not None else None,
                        z_p0=torch.zeros(model.z_dim) if model.z_dim > 0 else None,
                        round=int(env.snapshot_env_round(idx)),
                        map_id=int(mids[idx]),
                        trigger_reason=reason,
                        is_selfplay=is_sp,
                        tick=int(ticks_np[idx]),
                        map_summary=ms_step[idx].detach().float().cpu().clone() if ms_step is not None else None,
                    )
                )
                if len(roots) >= n_roots:
                    return roots

        out0 = act_v5_batch(
            model=model, env=env, player_idx=0, env_indices_np=None,
            obs_actor_gpu=o0_act, obs_priv_gpu=o0_priv,
            tmask_gpu=tm0_g, pmask_gpu=pm0_g, place_bits_gpu=cb0_g, map_ids_gpu=mi_g,
            awake_mask_gpu=aw0_g, h=h0, hc=hc0,
            bit_masks_64=bit_masks_64, bit_masks_24=bit_masks_24, bit_masks_16=bit_masks_16,
            oracle_static_keys=ok, oracle_cand_xy=cxy_g,
            greedy=False, compute_logp=False, amp_dtype=dt_amp,
            map_summaries=ms_table,
        )
        h0, hc0 = out0["h"], out0["hc"]

        at1 = a11 = a21 = None
        if is_sp:
            o1_priv = torch.from_numpy(obs1).view(torch.bfloat16).to(dev, dtype=dt_amp)
            o1_act = apply_sim2real_obs_mask(o1_priv, s2r_mask)
            out1 = act_v5_batch(
                model=model, env=env, player_idx=1, env_indices_np=None,
                obs_actor_gpu=o1_act, obs_priv_gpu=None,
                tmask_gpu=torch.from_numpy(tm1).to(dev),
                pmask_gpu=torch.from_numpy(pm1.view(np.int32)).to(dev),
                place_bits_gpu=torch.from_numpy(cand1.view(np.int64)).to(dev),
                map_ids_gpu=mi_g,
                awake_mask_gpu=torch.from_numpy(aw1 > 0).to(dev),
                h=h1, hc=None,
                bit_masks_64=bit_masks_64, bit_masks_24=bit_masks_24, bit_masks_16=bit_masks_16,
                oracle_static_keys=ok, oracle_cand_xy=cxy_g,
                greedy=False, compute_logp=False, amp_dtype=dt_amp,
                map_summaries=ms_table,
            )
            h1 = out1["h"]
            at1, a11, a21 = out1["at_np"], out1["arg1_np"], out1["arg2_np"]

        env.step_v5_into_bf16(
            out0["at_np"], out0["arg1_np"], out0["arg2_np"],
            at1, a11, a21,
            obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
            place_mode="oracle_ptr", cand_bits_p0=cand0,
            obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1,
            awake_p1=aw1, dt_p1=dt1, map_ids=mids,
        )
        ticks_np += dt0.astype(np.int64) * int(frame_skip)
        d_m = done > 0.5
        if d_m.any():
            trig.reset_done(d_m)
            rnd[d_m] = 1
            ticks_np[d_m] = 0
            d_g = torch.from_numpy(d_m).to(dev)
            h0[:, d_g, :] = 0.0
            hc0[:, d_g, :] = 0.0
            if h1 is not None:
                h1[:, d_g, :] = 0.0

    # Fallback if fewer than n_roots triggered
    mi_g = torch.from_numpy(mids).to(dev)
    ms_fb = _resolve_map_summary(model, ms_table, mi_g, n_envs, dev, dt_amp)
    for i in range(n_envs):
        if len(roots) >= n_roots:
            break
        roots.append(
            SearchRoot(
                snapshot=env.snapshot_env(i),
                h_p0=h0[0, i].detach().float().cpu().clone(),
                hc_p0=hc0[0, i].detach().float().cpu().clone(),
                h_p1=h1[0, i].detach().float().cpu().clone() if h1 is not None else None,
                z_p0=torch.zeros(model.z_dim) if model.z_dim > 0 else None,
                round=int(env.snapshot_env_round(i)),
                map_id=int(mids[i]),
                trigger_reason="fallback",
                is_selfplay=is_sp,
                tick=int(ticks_np[i]),
                map_summary=ms_fb[i].detach().float().cpu().clone() if ms_fb is not None else None,
            )
        )
    return roots


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Smoke-test Macro-Only Gumbel Paired Counterfactual Search")
    p.add_argument("--ckpt", default="checkpoints_step1_ab/arm_a_oracle_ptr/latest.pt")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-paths", nargs="+", default=["data/maps/offside.toml"])
    p.add_argument("--opp-mode", type=int, default=0)
    p.add_argument("--B", type=int, default=8)
    p.add_argument("--K", type=int, default=8)
    p.add_argument("--R", type=int, default=DEFAULT_SEARCH_ROLLOUTS)
    p.add_argument("--H", type=int, default=32)
    p.add_argument("--c-visit", type=float, default=DEFAULT_C_VISIT)
    p.add_argument("--c-scale", type=float, default=DEFAULT_C_SCALE)
    p.add_argument("--distill-steps", type=int, default=1)
    p.add_argument("--force-macro-probe", action="store_true", default=True)
    p.add_argument("--sim2real", action="store_true", default=True)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32

    model, ckpt = load_v5_model(args.ckpt, dev)
    model_inf = model.eval()

    roots = harvest_roots_from_policy(
        model_inf, n_roots=args.B, data_dir=args.data_dir, map_paths=args.map_paths,
        opp_mode=args.opp_mode, sim2real=args.sim2real, device=dev, amp_dtype=amp_dtype,
    )
    reasons = [f"R{r.round}:{r.trigger_reason}" for r in roots]

    ds = run_counterfactual_search(
        roots, model_inf, data_dir=args.data_dir, map_paths=args.map_paths,
        opp_mode=args.opp_mode, K=args.K, R=args.R, H=args.H,
        c_visit=args.c_visit, c_scale=args.c_scale,
        force_macro_probe=args.force_macro_probe,
        sim2real=args.sim2real, device=dev, amp_dtype=amp_dtype, seed=args.seed,
    )

    # Dedicated distillation optimizer (zero PPO Adam contamination)
    opt_distill = build_distill_optimizer(model, actor_lr=3e-4, critic_lr=5e-4, eps=1e-5)
    dres = distill_search_targets(
        model,
        dataset=ds,
        steps=args.distill_steps,
        distill_optimizer=opt_distill,
    )

    st = ds["stats"]
    print(
        f"[SEARCH SMOKE] ckpt={Path(args.ckpt).name} (upd={ckpt.get('update', -1)}) | "
        f"B={st['B']} K={st['K']} R={st['R']} H={st['H']} ({st['B']*st['K']*st['R']} slots) | "
        f"search_s={st['elapsed_s']:.2f}s | term={st['term_frac']*100:.1f}% | "
        f"Q_spread mean={st['q_spread_mean']:.4f} max={st['q_spread_max']:.4f} | "
        f"KL_prior={st['kl_prior_to_search']:.4f} | "
        f"distill({args.distill_steps}st): KL {dres['kl_before']:.4f} -> {dres['kl_after']:.4f}, "
        f"VF {dres['vf_before']:.4f} -> {dres['vf_after']:.4f}, "
        f"H(pi) {dres['policy_entropy_before']:.3f} -> {dres['policy_entropy_after']:.3f}"
    )
    print(f"  Roots: {reasons}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
