"""
Step 2A — Macro-Only Gumbel Paired Counterfactual Search & Search-Target Distillation
(`rl/counterfactual_search.py`).

Implements:
  1. `ConsequentialTrigger`: filters high-leverage V5 decision ticks (policy entropy,
     key economic/rush round transitions, or active incoming rush threats) with per-env cooldown.
  2. `run_counterfactual_search(...)`: Rayon-batched `restore_groups_from_snapshots` rollouts
     for `B` roots × `K` Gumbel-Top-K macro candidates × `R` paired Common-Random-Number (CRN)
     opponent seeds over `H` macro steps, bootstrapped with the unmasked privileged BCE critic.
  3. `distill_search_targets(...)`: supervised KL + BCE distillation of Gumbel-improved
     `pi_search_type` and `v_target` (plus optional best placement candidate supervision).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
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
    V4_SENT_HIST_OFFSET,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    V5_PTR_TYPE_START,
    V5DFAGruPolicy,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
    load_v5_model,
    unpack_u32_bits_24,
    unpack_u64_bits_128,
)

# High-leverage BTDB1 Offside transition rounds (early defense, eco/farm breaks, R13/R18/R20/R22/R24+)
HIGH_LEVERAGE_ROUNDS = frozenset((1, 3, 5, 8, 11, 13, 18, 20, 22))

# Cash threshold (>= $250): obs[:, 7] = ln(cash + 1) / 12.0
CASH_250_NORM = math.log(251.0) / 12.0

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

# Farm / Reserve probe priority order (revives dead macro logits under --force-macro-probe)
FARM_RESERVE_PROBE_PRIORITY: Tuple[int, ...] = (4, 21, 19, 20, 22, 18)


@dataclass
class SearchRoot:
    """Single root state + live recurrent hidden states captured at a consequential decision tick."""

    snapshot: Any
    h_p0: torch.Tensor                  # (gru_dim,) float32 on CPU
    hc_p0: torch.Tensor                 # (gru_dim,) float32 on CPU
    h_p1: Optional[torch.Tensor]        # (gru_dim,) float32 on CPU or None
    z_p0: Optional[torch.Tensor]        # (z_dim,) float32 on CPU or None
    round: int
    map_id: int = 0
    trigger_reason: str = "entropy"


class ConsequentialTrigger:
    """
    Triggers root-snapshot collection only on consequential V5 decision ticks:
      - Policy entropy H(pi_type) > `entropy_thresh` (default 0.30) with at least one macro action legal, OR
      - Round transitions into R1,3,5,8,11,13,18,20,22,24+ with cash >= $250, OR
      - Active incoming sent-bloon rush threat on own track (`obs[:, 802:898].sum() > rush_thresh`),
    subject to a per-env cooldown (`cooldown_steps`, default 15 macro steps).
    """

    def __init__(
        self,
        num_envs: int,
        entropy_thresh: float = 0.30,
        rush_thresh: float = 0.35,
        cooldown_steps: int = 15,
    ):
        self.num_envs = int(num_envs)
        self.entropy_thresh = float(entropy_thresh)
        self.rush_thresh = float(rush_thresh)
        self.cooldown_steps = int(cooldown_steps)
        self.cooldown = np.zeros((self.num_envs,), dtype=np.int32)
        self.prev_round = np.zeros((self.num_envs,), dtype=np.int32)
        self._cursor = 0
        self._macro_idx_cache: Dict[torch.device, torch.Tensor] = {}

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
        obs_actor_gpu: torch.Tensor,      # (N, 1030)
        type_logits_gpu: torch.Tensor,    # (N, 51)
        type_mask_gpu: torch.Tensor,      # (N, 51) bool
        rounds_np: np.ndarray,            # (N,) int32
        awake_np: np.ndarray,             # (N,) bool/uint8
        max_triggers: int = 8,
    ) -> List[Tuple[int, str]]:
        N = obs_actor_gpu.shape[0]
        if N != self.num_envs:
            self.num_envs = N
            self.cooldown = np.zeros((N,), dtype=np.int32)
            self.prev_round = np.zeros((N,), dtype=np.int32)

        self.cooldown = np.maximum(0, self.cooldown - 1)

        dev = obs_actor_gpu.device
        macro_idx = self._macro_idx(dev)
        has_macro = type_mask_gpu.index_select(1, macro_idx).any(dim=1)

        # Masked policy entropy H(pi_type)
        l = type_logits_gpu.float().masked_fill(~type_mask_gpu, -1e9)
        lp = F.log_softmax(l, dim=-1)
        ent = -(lp.exp() * lp.clamp_min(-1e6)).sum(dim=-1)

        cash_ok = obs_actor_gpu[:, 7].float() >= CASH_250_NORM
        sent_pressure = obs_actor_gpu[:, V4_SENT_HIST_OFFSET : V4_SENT_HIST_OFFSET + 96].float().sum(dim=-1)

        ent_cpu = (ent > self.entropy_thresh).cpu().numpy()
        macro_cpu = has_macro.cpu().numpy()
        cash_cpu = cash_ok.cpu().numpy()
        rush_cpu = (sent_pressure > self.rush_thresh).cpu().numpy()
        aw_cpu = np.asarray(awake_np, dtype=bool)

        hits: List[Tuple[int, str]] = []
        r_arr = np.asarray(rounds_np, dtype=np.int32)
        r_changed_arr = r_arr != self.prev_round
        self.prev_round[:] = r_arr

        start = self._cursor % max(N, 1)
        for off in range(N):
            i = (start + off) % N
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


@torch.no_grad()
def select_gumbel_topk_candidates(
    type_logits: torch.Tensor,          # (B, 51) float
    type_mask: torch.Tensor,            # (B, 51) bool
    K: int = 8,
    force_macro_probe: bool = True,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Gumbel-Top-K sampling without replacement over legal V5 action types.
    If `force_macro_probe=True` and any Farm/Reserve action is legal on root `b` yet absent
    from its top-K set, swaps the lowest-ranked candidate with the highest-logit legal
    Farm/Reserve action so dead macro logits get counterfactual credit.

    Returns:
      - `cand_types`: `(B, K)` int64 legal action types
      - `cand_valid`: `(B, K)` bool (False only if root had `< K` distinct legal actions)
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

    if force_macro_probe and K_eff >= 2:
        tm_cpu = type_mask.cpu().numpy()
        ct_cpu = cand_types.cpu().numpy()
        cv_cpu = valid.cpu().numpy()
        lg_cpu = l.cpu().numpy()
        probe_set = set(FARM_RESERVE_PROBE_PRIORITY)
        for b in range(B):
            legal_probes = [a for a in FARM_RESERVE_PROBE_PRIORITY if tm_cpu[b, a]]
            if not legal_probes:
                continue
            chosen = {int(ct_cpu[b, k]) for k in range(K_eff) if cv_cpu[b, k]}
            if chosen & probe_set:
                continue
            # Prefer PlaceFarm(4) / ReservePlaceFarm(21) if legal, else highest-logit legal probe
            if 4 in legal_probes:
                pick = 4
            elif 21 in legal_probes:
                pick = 21
            else:
                pick = max(legal_probes, key=lambda a: float(lg_cpu[b, a]))
            # Place into first invalid slot if <K legal, else replace lowest-ranked slot K_eff - 1
            inv = np.flatnonzero(~cv_cpu[b])
            slot = int(inv[0]) if inv.size > 0 else (K_eff - 1)
            ct_cpu[b, slot] = pick
            cv_cpu[b, slot] = True
        cand_types = torch.from_numpy(ct_cpu).to(dev)
        valid = torch.from_numpy(cv_cpu).to(dev)

    return cand_types, valid


@torch.no_grad()
def _act_v5_crn_batch(
    model: V5DFAGruPolicy,
    obs_actor_gpu: torch.Tensor,          # (S, 1030)
    obs_priv_gpu: Optional[torch.Tensor], # (S, 1030) or None
    tmask_gpu: torch.Tensor,              # (S, 51) bool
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
    gumbel_type_crn: torch.Tensor,        # (S, 51) CRN Gumbel noise shared across K
    gumbel_ptr_crn: torch.Tensor,         # (S, 24)
    gumbel_cand_crn: torch.Tensor,        # (S, 128)
    amp_dtype: torch.dtype,
    forced_at: Optional[torch.Tensor] = None,
    forced_arg1: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, Optional[torch.Tensor]]:
    """
    Fast CRN-synchronized V5 `oracle_ptr` step for paired counterfactual rollouts.
    Shares exact Gumbel noise across all `K` candidates of each `(b, r)` pair!
    """
    S = obs_actor_gpu.shape[0]
    dev = obs_actor_gpu.device
    use_cuda = dev.type == "cuda"

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
        t_logits, _, h_cand = model.forward_actor_step(obs_actor_gpu, h, z=z_gpu)
        if obs_priv_gpu is not None and hc is not None:
            _, hc_cand = model.forward_critic_step(obs_priv_gpu, hc, z=z_gpu)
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
    R: int = 2,
    H: int = 48,
    frame_skip: int = 6,
    max_ticks: int = 24000,
    gamma: float = 1.0,
    c_visit: float = 2.0,
    force_macro_probe: bool = True,
    sim2real: bool = True,
    device: Optional[torch.device] = None,
    amp_dtype: Optional[torch.dtype] = None,
    seed: int = 0,
    search_env: Optional[btdb_env.VecOffsideEnv] = None,
    forbid_farm: bool = False,
    disable_reserve: bool = True,
    wait1_only: bool = False,
) -> Dict[str, Any]:
    """
    Batched Common-Seed Gumbel Counterfactual Search over `B = len(roots)` roots.
    Clones all `B` roots into `B * K * R` slots via `restore_groups_from_snapshots`,
    steps `H` macro steps with shared CRN Gumbel noise across all `K` candidates of `(b, r)`,
    bootstraps non-terminal leaves with the unmasked privileged BCE critic `V_c(s_H)`,
    and returns the Gumbel policy-improvement + value dataset ready for `distill_search_targets`.
    """
    t0 = time.perf_counter()
    B = len(roots)
    if B == 0:
        raise ValueError("run_counterfactual_search requires at least 1 root")
    if model.spatial_arch != "oracle_ptr":
        raise ValueError(f"Counterfactual search targets oracle_ptr, got {model.spatial_arch}")

    dev = device if device is not None else next(model.parameters()).device
    use_cuda = dev.type == "cuda"
    dt_amp = amp_dtype if amp_dtype is not None else (torch.bfloat16 if use_cuda else torch.float32)

    G = int(K) * int(R)
    S = B * G
    is_ext_p1 = (int(opp_mode) == 0)

    if search_env is not None and search_env.num_envs == S:
        env = search_env
    else:
        env = btdb_env.VecOffsideEnv(
            data_dir, S, int(frame_skip), int(max_ticks), int(opp_mode),
            0.0, False, list(map_paths), 0, True, False, int(seed),
        )
    env.set_disable_reserve(bool(disable_reserve))
    env.set_wait1_only(bool(wait1_only))

    bit_masks_64 = _make_bit_masks_64(dev)
    bit_masks_24 = _make_bit_masks_24(dev)
    s2r_mask = build_sim2real_obs_mask(V5_OBS_DIM, dev, dt_amp) if sim2real else None

    cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    cand_feats_g = torch.from_numpy(cf_np).to(dev, dtype=dt_amp)
    cand_xy_g = torch.from_numpy(cxy_np).to(dev, dtype=torch.float32)

    # Use eval bf16 weights on device
    pol = model
    pol_was_train = pol.training
    pol.eval()
    opp = opp_model if opp_model is not None else pol
    opp_was_train = opp.training
    opp.eval()

    with torch.amp.autocast("cuda", dtype=dt_amp, enabled=use_cuda):
        oracle_keys = pol.encode_oracle_static_keys(cand_feats_g)
        opp_oracle_keys = opp.encode_oracle_static_keys(cand_feats_g) if opp is not pol else oracle_keys

    # 1. Rayon-parallel clone of B roots into B * (R * K) slots (layout: b * (R*K) + r * K + k)
    env.restore_groups_from_snapshots([rt.snapshot for rt in roots], G)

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
    pm_root = torch.from_numpy(pm0_np[root_slots].view(np.int32)).to(dev)
    cb_root = torch.from_numpy(cand0_np[root_slots].view(np.int64)).to(dev)  # (B, 3, 2)
    mids_root = torch.from_numpy(mids_np[root_slots]).to(dev)

    h_root = torch.stack([rt.h_p0 for rt in roots], dim=0).unsqueeze(0).to(dev, dtype=dt_amp)
    hc_root = torch.stack([rt.hc_p0 for rt in roots], dim=0).unsqueeze(0).to(dev, dtype=dt_amp)
    if pol.z_dim > 0:
        z_root = torch.stack(
            [rt.z_p0 if rt.z_p0 is not None else torch.zeros(pol.z_dim) for rt in roots], dim=0
        ).to(dev, dtype=dt_amp)
    else:
        z_root = None

    with torch.amp.autocast("cuda", dtype=dt_amp, enabled=use_cuda):
        root_type_logits, root_h_out, _ = pol.forward_actor_step(obs_act_root, h_root, z=z_root)
        root_raw_v, _ = pol.forward_critic_step(obs_priv_root, hc_root, z=z_root)
        root_val = pol.value_from_raw(root_raw_v)

    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed) + 1337)

    # 2. Select K distinct legal candidates per root via Gumbel-Top-K (+ forced Farm/Reserve probe)
    cand_types, cand_valid = select_gumbel_topk_candidates(
        root_type_logits, tm_root, K=K, force_macro_probe=force_macro_probe, generator=gen
    )  # (B, K)

    # Resolve arg1 (pointer slot or oracle candidate) once per (b, k) using policy argmax
    cand_arg1 = torch.zeros((B, K), dtype=torch.int64, device=dev)
    bk_at = cand_types.reshape(-1)
    bk_b = torch.arange(B, device=dev).repeat_interleave(K)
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

    # Tile (B, K) -> (B, R, K) -> (S,) forced step-0 actions
    forced_at_0 = cand_types.unsqueeze(1).expand(B, R, K).reshape(S)
    forced_a1_0 = cand_arg1.unsqueeze(1).expand(B, R, K).reshape(S)

    # Tile hidden states across (B, G) -> (S,)
    h_p0 = h_root.repeat_interleave(G, dim=1)
    hc_p0 = hc_root.repeat_interleave(G, dim=1)
    z_all = z_root.repeat_interleave(G, dim=0) if z_root is not None else None
    if is_ext_p1:
        h_p1_list = [
            rt.h_p1 if rt.h_p1 is not None else torch.zeros(opp.gru_dim) for rt in roots
        ]
        h_p1 = torch.stack(h_p1_list, dim=0).unsqueeze(0).to(dev, dtype=dt_amp).repeat_interleave(G, dim=1)
    else:
        h_p1 = None

    ep_done = torch.zeros((S,), dtype=torch.bool, device=dev)
    term_val = torch.full((S,), 0.5, dtype=torch.float32, device=dev)
    total_dt = torch.zeros((S,), dtype=torch.float32, device=dev)

    # 3. Roll out H macro steps with exact Common Random Number (CRN) Gumbel noise across K!
    for step in range(int(H)):
        if ep_done.all():
            break

        obs0_priv_g = torch.from_numpy(obs0_np).view(torch.bfloat16).to(dev, dtype=dt_amp)
        obs0_act_g = apply_sim2real_obs_mask(obs0_priv_g, s2r_mask)
        tm0_g = torch.from_numpy(tm0_np).to(dev)
        if forbid_farm:
            tm0_g[:, 4] = False
            tm0_g[:, 21] = False
        pm0_g = torch.from_numpy(pm0_np.view(np.int32)).to(dev)
        cb0_g = torch.from_numpy(cand0_np.view(np.int64)).to(dev)
        mi_g = torch.from_numpy(mids_np).to(dev)
        aw0_g = torch.from_numpy(aw0_np > 0).to(dev)

        # Shared CRN Gumbel noise per (b, r), broadcast identically across all K candidates!
        g0_t = _gumbel_noise_like(torch.empty((B, R, 1, V5_NUM_TYPES), device=dev), generator=gen).expand(B, R, K, V5_NUM_TYPES).reshape(S, V5_NUM_TYPES)
        g0_p = _gumbel_noise_like(torch.empty((B, R, 1, 24), device=dev), generator=gen).expand(B, R, K, 24).reshape(S, 24)
        g0_c = _gumbel_noise_like(torch.empty((B, R, 1, 128), device=dev), generator=gen).expand(B, R, K, 128).reshape(S, 128)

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
        )

        at1_np = a11_np = a21_np = None
        if is_ext_p1:
            obs1_priv_g = torch.from_numpy(obs1_np).view(torch.bfloat16).to(dev, dtype=dt_amp)
            obs1_act_g = apply_sim2real_obs_mask(obs1_priv_g, s2r_mask)
            tm1_g = torch.from_numpy(tm1_np).to(dev)
            if forbid_farm:
                tm1_g[:, 4] = False
                tm1_g[:, 21] = False
            pm1_g = torch.from_numpy(pm1_np.view(np.int32)).to(dev)
            cb1_g = torch.from_numpy(cand1_np.view(np.int64)).to(dev)
            aw1_g = torch.from_numpy(aw1_np > 0).to(dev)

            g1_t = _gumbel_noise_like(torch.empty((B, R, 1, V5_NUM_TYPES), device=dev), generator=gen).expand(B, R, K, V5_NUM_TYPES).reshape(S, V5_NUM_TYPES)
            g1_p = _gumbel_noise_like(torch.empty((B, R, 1, 24), device=dev), generator=gen).expand(B, R, K, 24).reshape(S, 24)
            g1_c = _gumbel_noise_like(torch.empty((B, R, 1, 128), device=dev), generator=gen).expand(B, R, K, 128).reshape(S, 128)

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
                z_gpu=None,
                oracle_static_keys=opp_oracle_keys,
                oracle_cand_xy=cand_xy_g,
                bit_masks_64=bit_masks_64,
                bit_masks_24=bit_masks_24,
                gumbel_type_crn=g1_t,
                gumbel_ptr_crn=g1_p,
                gumbel_cand_crn=g1_c,
                amp_dtype=dt_amp,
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

        # Accumulate dt & record first-termination win/loss/draw outcome
        dt_step_g = torch.from_numpy(dt0_np.astype(np.float32)).to(dev)
        total_dt = torch.where(ep_done, total_dt, total_dt + dt_step_g)

        just_done = (~ep_done) & (torch.from_numpy(done_np > 0.5).to(dev))
        if just_done.any():
            win_g = torch.from_numpy(win_np.astype(np.float32)).to(dev)
            y_term = torch.where(win_g > 0.5, torch.ones_like(win_g), torch.where(win_g < -0.5, torch.zeros_like(win_g), torch.full_like(win_g, 0.5)))
            term_val = torch.where(just_done, y_term, term_val)
            ep_done = ep_done | just_done

    # 4. Bootstrap non-terminal leaves with unmasked privileged BCE critic V_c(s_H)
    obs_leaf_priv = torch.from_numpy(obs0_np).view(torch.bfloat16).to(dev, dtype=dt_amp)
    with torch.amp.autocast("cuda", dtype=dt_amp, enabled=use_cuda):
        raw_leaf_v, _ = pol.forward_critic_step(obs_leaf_priv, hc_p0, z=z_all)
        leaf_boot_v = pol.value_from_raw(raw_leaf_v)

    if gamma < 1.0:
        g_pow = torch.pow(torch.full_like(total_dt, float(gamma)), total_dt.clamp_min(1.0))
        leaf_boot_v = 0.5 + g_pow * (leaf_boot_v - 0.5)

    leaf_v = torch.where(ep_done, term_val, leaf_boot_v)              # (S,)
    q_hat = leaf_v.view(B, R, K).mean(dim=1)                          # (B, K) in [0, 1]

    # 5. Gumbel Policy Improvement Target over visited top-K support
    v_f = cand_valid.float()
    n_v = v_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    q_mean = (q_hat * v_f).sum(dim=-1, keepdim=True) / n_v
    q_var = (((q_hat - q_mean) * v_f).pow(2).sum(dim=-1, keepdim=True) / n_v).clamp_min(0.0)
    q_std = q_var.sqrt()
    q_bar = (q_hat - q_mean) / (q_std + 0.05)

    prior_logits_k = root_type_logits.float().gather(1, cand_types)   # (B, K)
    imp_logits_k = (prior_logits_k + float(c_visit) * q_bar).masked_fill(~cand_valid, -1e9)
    pi_k = F.softmax(imp_logits_k, dim=-1)                            # (B, K)

    pi_search_type = torch.zeros((B, V5_NUM_TYPES), dtype=torch.float32, device=dev)
    pi_search_type.scatter_add_(1, cand_types, pi_k)
    pi_search_type = pi_search_type / pi_search_type.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    v_target = (pi_k * q_hat).sum(dim=-1).clamp(0.0, 1.0)             # (B,)

    # Extract best placement candidate metadata for optional placement-head supervision
    best_k = pi_k.argmax(dim=-1)                                      # (B,)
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

    log_prior_all = F.log_softmax(root_type_logits.float().masked_fill(~tm_root, -1e9), dim=-1)
    log_pi = pi_search_type.clamp_min(1e-8).log()
    kl_prior = (pi_search_type * (log_pi - log_prior_all)).sum(dim=-1).mean()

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
        "pi_search_type": pi_search_type.detach(),
        "v_target": v_target.detach(),
        "best_cand_idx": best_cand_idx.detach(),
        "best_place_slot": best_place_slot.detach(),
        "place_mask": place_mask.detach(),
        "map_ids": mids_root.detach(),
        "cand_types": cand_types.detach(),
        "q_hat": q_hat.detach(),
        "root_val": root_val.detach(),
        "stats": {
            "B": B,
            "K": int(K),
            "R": int(R),
            "H": int(H),
            "q_spread_mean": float(q_spread.mean().item()),
            "q_spread_max": float(q_spread.max().item()),
            "term_frac": float(ep_done.float().mean().item()),
            "kl_prior_to_search": float(kl_prior.item()),
            "v_target_mean": float(v_target.mean().item()),
            "elapsed_s": float(time.perf_counter() - t0),
        },
    }


def distill_search_targets(
    model: V5DFAGruPolicy,
    opt_actor: torch.optim.Optimizer,
    opt_critic: torch.optim.Optimizer,
    dataset: Dict[str, Any],
    steps: int = 1,
    vf_coef: float = 0.5,
    place_coef: float = 0.25,
    max_grad_norm: float = 0.5,
    oracle_cand_feats: Optional[torch.Tensor] = None,
    oracle_cand_xy: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """
    Performs `steps` supervised KL + BCE distillation steps from `run_counterfactual_search`
    targets into `(model, opt_actor, opt_critic)`.
    """
    dev = next(model.parameters()).device
    use_cuda = dev.type == "cuda"
    bit_masks_64 = _make_bit_masks_64(dev)

    obs_act = dataset["obs_actor"].to(dev, dtype=torch.float32)
    obs_priv = dataset["obs_priv"].to(dev, dtype=torch.float32)
    z = dataset["z"].to(dev, dtype=torch.float32) if dataset.get("z") is not None else None
    h_init = dataset["h_init"].to(dev, dtype=torch.float32)
    hc_init = dataset["hc_init"].to(dev, dtype=torch.float32)
    tmask = dataset["type_mask"].to(dev)
    pi_target = dataset["pi_search_type"].to(dev, dtype=torch.float32)
    v_target = dataset["v_target"].to(dev, dtype=torch.float32).clamp(0.0, 1.0)
    best_cand = dataset["best_cand_idx"].to(dev)
    best_slot = dataset["best_place_slot"].to(dev)
    place_mask_bits = dataset["place_mask"].to(dev)
    map_ids = dataset["map_ids"].to(dev)

    actor_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("critic_")]
    critic_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("critic_")]

    def _eval_losses() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t_logits, h_out, _ = model.forward_actor_step(obs_act, h_init, z=z)
        log_p_s = F.log_softmax(t_logits.float().masked_fill(~tmask, -1e9), dim=-1)
        pos = pi_target > 0.0
        log_pi = torch.where(pos, pi_target.clamp_min(1e-8).log(), torch.zeros_like(pi_target))
        kl_loss = (torch.where(pos, pi_target, torch.zeros_like(pi_target)) * (log_pi - log_p_s)).sum(dim=-1).mean()

        pl_loss = torch.zeros((), dtype=torch.float32, device=dev)
        if (
            place_coef > 0.0
            and model.spatial_arch == "oracle_ptr"
            and oracle_cand_feats is not None
            and oracle_cand_xy is not None
        ):
            pl_idx = torch.nonzero(best_cand >= 0, as_tuple=False).squeeze(-1)
            if pl_idx.numel() > 0:
                o_static = model.encode_oracle_static_keys(oracle_cand_feats.to(dev, dtype=torch.float32))
                o_logits = model.oracle_place_logits(
                    h_out.index_select(0, pl_idx),
                    obs_act.index_select(0, pl_idx),
                    best_slot.index_select(0, pl_idx),
                    map_ids.index_select(0, pl_idx),
                    o_static,
                    oracle_cand_xy.to(dev, dtype=torch.float32),
                )
                cmask = unpack_u64_bits_128(place_mask_bits.index_select(0, pl_idx), bit_masks_64)
                o_lp = F.log_softmax(o_logits.float().masked_fill(~cmask, -1e9), dim=-1)
                pl_loss = -o_lp.gather(1, best_cand.index_select(0, pl_idx).unsqueeze(1)).mean()

        raw_v, _ = model.forward_critic_step(obs_priv, hc_init, z=z)
        vf_loss = F.binary_cross_entropy_with_logits(raw_v.float(), v_target)
        return kl_loss, pl_loss, vf_loss

    was_train = model.training
    model.train()

    kl_before = vf_before = 0.0
    kl_after = vf_after = 0.0
    for st in range(max(1, int(steps))):
        opt_actor.zero_grad(set_to_none=True)
        opt_critic.zero_grad(set_to_none=True)
        kl_l, pl_l, vf_l = _eval_losses()
        if st == 0:
            kl_before = float(kl_l.item())
            vf_before = float(vf_l.item())
        total_loss = kl_l + float(place_coef) * pl_l + float(vf_coef) * vf_l
        total_loss.backward()
        if actor_params:
            torch.nn.utils.clip_grad_norm_(actor_params, float(max_grad_norm))
        if critic_params:
            torch.nn.utils.clip_grad_norm_(critic_params, float(max_grad_norm))
        opt_actor.step()
        opt_critic.step()

    with torch.no_grad():
        kl_end, _, vf_end = _eval_losses()
        kl_after = float(kl_end.item())
        vf_after = float(vf_end.item())

    if not was_train:
        model.eval()
    return {
        "kl_before": kl_before,
        "kl_after": kl_after,
        "vf_before": vf_before,
        "vf_after": vf_after,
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
    is_sp = (int(opp_mode) == 0)

    bit_masks_64 = _make_bit_masks_64(dev)
    bit_masks_24 = _make_bit_masks_24(dev)
    bit_masks_16 = _make_bit_masks_16(dev)
    s2r_mask = build_sim2real_obs_mask(V5_OBS_DIM, dev, dt_amp) if sim2real else None

    cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    with torch.amp.autocast("cuda", dtype=dt_amp, enabled=use_cuda):
        ok = model.encode_oracle_static_keys(torch.from_numpy(cf_np).to(dev, dtype=dt_amp))
    cxy_g = torch.from_numpy(cxy_np).to(dev, dtype=torch.float32)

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

    env.reset_v5_into_bf16(
        obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=cand0,
        obs_p1=obs1, type_mask_p1=tm1, ptr_mask_p1=pm1, cand_bits_p1=cand1, map_ids=mids,
    )

    h0 = model.init_hidden(n_envs, dev, dtype=dt_amp)
    hc0 = model.init_critic_hidden(n_envs, dev, dtype=dt_amp)
    h1 = model.init_hidden(n_envs, dev, dtype=dt_amp) if is_sp else None

    trig = ConsequentialTrigger(n_envs, entropy_thresh=0.30, cooldown_steps=15)
    roots: List[SearchRoot] = []

    for step in range(max_collect_steps):
        o0_priv = torch.from_numpy(obs0).view(torch.bfloat16).to(dev, dtype=dt_amp)
        o0_act = (o0_priv * s2r_mask) if s2r_mask is not None else o0_priv
        tm0_g = torch.from_numpy(tm0).to(dev)
        pm0_g = torch.from_numpy(pm0.view(np.int32)).to(dev)
        cb0_g = torch.from_numpy(cand0.view(np.int64)).to(dev)
        mi_g = torch.from_numpy(mids).to(dev)
        aw0_g = torch.from_numpy(aw0 > 0).to(dev)

        # Check trigger BEFORE stepping so captured snapshot & (h0, hc0, h1) match exact pre-action state!
        if step >= 8:
            with torch.amp.autocast("cuda", dtype=dt_amp, enabled=use_cuda):
                t_logits, _, _ = model.forward_actor_step(o0_act, h0)
            hits = trig.select_indices(o0_act, t_logits, tm0_g, rnd, aw0 > 0, max_triggers=n_roots - len(roots))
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
        )
        h0, hc0 = out0["h"], out0["hc"]

        at1 = a11 = a21 = None
        if is_sp:
            o1_priv = torch.from_numpy(obs1).view(torch.bfloat16).to(dev, dtype=dt_amp)
            o1_act = (o1_priv * s2r_mask) if s2r_mask is not None else o1_priv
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
        d_m = done > 0.5
        if d_m.any():
            trig.reset_done(d_m)
            d_g = torch.from_numpy(d_m).to(dev)
            h0[:, d_g, :] = 0.0
            hc0[:, d_g, :] = 0.0
            if h1 is not None:
                h1[:, d_g, :] = 0.0

    # Fallback if fewer than n_roots triggered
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
    p.add_argument("--R", type=int, default=2)
    p.add_argument("--H", type=int, default=32)
    p.add_argument("--c-visit", type=float, default=2.0)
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
        c_visit=args.c_visit, force_macro_probe=args.force_macro_probe,
        sim2real=args.sim2real, device=dev, amp_dtype=amp_dtype, seed=args.seed,
    )

    # 1+ supervised distill step on FP32 copy
    actor_p = [p for n, p in model.named_parameters() if not n.startswith("critic_")]
    critic_p = [p for n, p in model.named_parameters() if n.startswith("critic_")]
    opt_a = torch.optim.AdamW(actor_p, lr=3e-4, eps=1e-5)
    opt_c = torch.optim.AdamW(critic_p, lr=5e-4, eps=1e-5)

    tmp_env = btdb_env.VecOffsideEnv(args.data_dir, 1, 6, 2000, 0, 0.0, False, list(args.map_paths), 0, True, False)
    cf_np, cxy_np = tmp_env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    dres = distill_search_targets(
        model, opt_a, opt_c, ds, steps=args.distill_steps,
        oracle_cand_feats=torch.from_numpy(cf_np).to(dev),
        oracle_cand_xy=torch.from_numpy(cxy_np).to(dev),
    )

    st = ds["stats"]
    print(
        f"[SEARCH SMOKE] ckpt={Path(args.ckpt).name} (upd={ckpt.get('update', -1)}) | "
        f"B={st['B']} K={st['K']} R={st['R']} H={st['H']} ({st['B']*st['K']*st['R']} slots) | "
        f"search_s={st['elapsed_s']:.2f}s | term={st['term_frac']*100:.1f}% | "
        f"Q_spread mean={st['q_spread_mean']:.4f} max={st['q_spread_max']:.4f} | "
        f"KL_prior={st['kl_prior_to_search']:.4f} | "
        f"distill({args.distill_steps}st): KL {dres['kl_before']:.4f} -> {dres['kl_after']:.4f}, "
        f"VF {dres['vf_before']:.4f} -> {dres['vf_after']:.4f}"
    )
    print(f"  Roots: {reasons}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
