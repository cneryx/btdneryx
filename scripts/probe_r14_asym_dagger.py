"""
Lightweight Bounded R14 Asymmetric DAgger & `z_dim=4` Specialist Probe Harness (`scripts/probe_r14_asym_dagger.py`).

Two bounded A/B probe modes built cleanly on top of V5 `oracle_ptr` (`V5_OBS_DIM = 1102`, `V5_NUM_TYPES = 52`):
  1. `--mode asym_dagger`:
       Privileged-Actor Teacher (trained with `--no-sim2real`, evaluated on UNMASKED `obs_priv`)
       -> `--sim2real` Partial-Obs Online DAgger-KL Student (`build_sim2real_obs_mask`).
  2. `--mode z_specialist_dagger`:
       Orthogonal Specialist Teachers (`--z-teachers "1=s1.pt,2=s2.pt,3=s3.pt"`, strictly 1 specialist
       per `z` code in `{0,1,2,3}`, optional `--z-weights` e.g. `deploy_minimax`)
       -> Single Unified `z_dim=4` Online DAgger-KL Student (`--sim2real`).

Both modes:
  - Maintain synchronized per-trajectory GRU hidden states for both student and frozen teacher(s).
  - Distill ALL 4 factored heads: exact masked forward-KL on `type`, `ptr`, `place_oracle`, plus
    optional `value` MSE (or BCE) on the privileged critic.
  - Support online student-rollout DAgger with `--beta-teacher-mix` annealing (e.g. `0.5 -> 0.0` or
    pure student rollout `0.0`), sliding online DAgger `--replay-window`, and optional frozen league
    opponents via `--league-dir` + `--payoff-json`.
  - Save standard `V5DFAGruPolicy` checkpoints (`latest.pt`) 100% loadable by `eval_v5_scoreboard.py`,
    `rl/train_v5.py`, and `scripts/run_nash_psro.py`.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_v5 import (
    STRATEGY_Z_MAP,
    STRATEGY_Z_ROLES,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    V5_PTR_TYPE_START,
    V5DFAGruPolicy,
    _adapt_v5_state_dict,
    _load_sd_inplace,
    _make_adamw_groups,
    _make_bit_masks_24,
    _make_bit_masks_64,
    _natural_ckpt_key,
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

Z_ID_TO_ROLE: Dict[int, str] = {i: r for i, r in enumerate(STRATEGY_Z_ROLES)}  # 0=uncond, 1=rush, 2=farm, 3=macro
ROLE_TO_Z_ID: Dict[str, int] = {r: i for i, r in enumerate(STRATEGY_Z_ROLES)}


# =============================================================================
# Core Masked Forward-KL & Factored Step Helpers
# =============================================================================


def masked_kl_forward(
    student_logits: torch.Tensor,  # (K, C)
    teacher_probs: torch.Tensor,   # (K, C)
    mask: torch.Tensor,            # (K, C) bool
) -> torch.Tensor:
    """Exact masked forward KL(pi_teacher || pi_student) per row -> `(K,)` (>= 0, finite)."""
    has_legal = mask.any(dim=-1)
    safe_mask = mask.clone()
    if not bool(has_legal.all()):
        safe_mask[~has_legal, 0] = True
    l_s = student_logits.float().masked_fill(~safe_mask, -1e9)
    logp_s = F.log_softmax(l_s, dim=-1)
    zeros = torch.zeros_like(logp_s)
    tp = torch.where(safe_mask, teacher_probs.float().clamp_min(0.0), zeros)
    tp = tp / tp.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    logp_t = torch.where(tp > 0.0, tp.clamp_min(1e-8).log(), zeros)
    logp_s_safe = torch.where(safe_mask, logp_s, zeros)
    kl = (tp * (logp_t - logp_s_safe)).sum(dim=-1).clamp_min(0.0)
    return torch.where(has_legal, kl, torch.zeros_like(kl))


def sample_from_probs(probs: torch.Tensor) -> torch.Tensor:
    """Sync-free categorical sampling from normalized probabilities `(B, C)`."""
    p = probs.float().clamp_min(0.0)
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    cdf = p.cumsum(dim=-1)
    u = torch.rand((p.shape[0], 1), device=p.device, dtype=torch.float32)
    return (cdf < u).sum(dim=-1).clamp(0, p.shape[-1] - 1)


def compute_beta_teacher_mix(
    upd: int,
    total_updates: int,
    beta_start: float,
    beta_end: float,
) -> float:
    """Linearly anneals teacher rollout takeover probability from `beta_start` -> `beta_end`."""
    bs = max(0.0, min(1.0, float(beta_start)))
    be = max(0.0, min(1.0, float(beta_end)))
    if total_updates <= 1 or abs(bs - be) < 1e-12:
        return bs
    frac = float(upd - 1) / float(max(1, total_updates - 1))
    return max(0.0, min(1.0, bs + (be - bs) * frac))


@torch.no_grad()
def eval_policy_factored_step(
    policy: V5DFAGruPolicy,
    obs_actor: torch.Tensor,         # (B, obs_dim)
    obs_critic: torch.Tensor,        # (B, obs_dim)
    tmask: torch.Tensor,             # (B, V5_NUM_TYPES) bool
    pmask: torch.Tensor,             # (B, V5_NUM_PTR_TYPES) int32
    cand_bits: torch.Tensor,         # (B, 3, 2) int64
    map_ids: torch.Tensor,           # (B,) int64
    awake_mask: torch.Tensor,        # (B,) bool
    h: torch.Tensor,                 # (1, B, gru_dim)
    hc: Optional[torch.Tensor],      # (1, B, gru_dim) or None
    z_in: Optional[torch.Tensor],    # (B, z_dim) or None
    oracle_keys: torch.Tensor,       # (M, 3, 128, ptr_dim)
    cand_xy: torch.Tensor,           # (M, 3, 128, 2)
    bit_masks_64: torch.Tensor,
    bit_masks_24: torch.Tensor,
    temp: float = 1.0,
    amp_dtype: torch.dtype = torch.float32,
    compute_value: bool = True,
) -> Dict[str, Any]:
    """
    Runs one synchronized policy step and returns exact masked target distributions across ALL 4
    factored heads (`type`, `ptr`, `place_oracle`, `value`), freezing hidden states on sleeping envs.
    """
    B = int(obs_actor.shape[0])
    dev = obs_actor.device
    use_cuda = dev.type == "cuda"
    inv_temp = 1.0 / max(float(temp), 1e-4)

    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
        t_logits, _, h_cand = policy.forward_actor_step(obs_actor, h, z=z_in)
        if compute_value and hc is not None:
            raw_v, hc_cand = policy.forward_critic_step(obs_critic, hc, z=z_in)
            val = policy.value_from_raw(raw_v)
        else:
            val = torch.full((B,), 0.5, dtype=torch.float32, device=dev)
            hc_cand = hc

    aw3 = awake_mask.view(1, B, 1)
    h_new = torch.where(aw3, h_cand, h)
    hc_new = torch.where(aw3, hc_cand, hc) if (hc is not None and hc_cand is not None) else hc
    h_use = h_new.squeeze(0)

    t_l = (t_logits.float() * inv_temp).masked_fill(~tmask, -1e9)
    probs_type = F.softmax(t_l, dim=-1)
    at = sample_from_probs(probs_type)

    arg1 = torch.zeros((B,), dtype=torch.int64, device=dev)
    ptr_bits_sel = torch.zeros((B,), dtype=torch.int32, device=dev)
    cand_bits_sel = torch.zeros((B, 2), dtype=torch.int64, device=dev)
    probs_ptr = torch.zeros((B, 24), dtype=torch.float32, device=dev)
    probs_cand = torch.zeros((B, 128), dtype=torch.float32, device=dev)

    # Pointer head (types 6..=19)
    is_ptr = awake_mask & (at >= V5_PTR_TYPE_START) & (at < V5_PTR_TYPE_START + V5_NUM_PTR_TYPES)
    ptr_idx = torch.nonzero(is_ptr, as_tuple=False).squeeze(-1)
    if ptr_idx.numel() > 0:
        verbs = at.index_select(0, ptr_idx) - V5_PTR_TYPE_START
        p_bits = pmask.index_select(0, ptr_idx).gather(1, verbs.unsqueeze(1)).squeeze(1)
        p_mask = unpack_u32_bits_24(p_bits, bit_masks_24)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
            p_logits = policy.tower_ptr_logits(
                h_use.index_select(0, ptr_idx),
                obs_actor.index_select(0, ptr_idx),
                verbs,
            )
        pp = F.softmax((p_logits.float() * inv_temp).masked_fill(~p_mask, -1e9), dim=-1)
        probs_ptr.index_copy_(0, ptr_idx, pp)
        ptr_bits_sel.index_copy_(0, ptr_idx, p_bits)
        arg1.index_copy_(0, ptr_idx, sample_from_probs(pp))

    # Oracle placement head (types 3..=5)
    is_pl = awake_mask & (at >= 3) & (at <= 5)
    pl_idx = torch.nonzero(is_pl, as_tuple=False).squeeze(-1)
    if pl_idx.numel() > 0:
        slots = at.index_select(0, pl_idx) - 3
        mids_p = map_ids.index_select(0, pl_idx)
        cb_sel = cand_bits.index_select(0, pl_idx).gather(
            1, slots.view(-1, 1, 1).expand(-1, 1, 2)
        ).squeeze(1)
        cmask = unpack_u64_bits_128(cb_sel, bit_masks_64)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
            o_logits = policy.oracle_place_logits(
                h_use.index_select(0, pl_idx),
                obs_actor.index_select(0, pl_idx),
                slots,
                mids_p,
                oracle_keys,
                cand_xy,
            )
        cp = F.softmax((o_logits.float() * inv_temp).masked_fill(~cmask, -1e9), dim=-1)
        probs_cand.index_copy_(0, pl_idx, cp)
        cand_bits_sel.index_copy_(0, pl_idx, cb_sel)
        arg1.index_copy_(0, pl_idx, sample_from_probs(cp))

    return {
        "at": at,
        "arg1": arg1,
        "probs_type": probs_type,
        "probs_ptr": probs_ptr,
        "probs_cand": probs_cand,
        "val": val,
        "ptr_bits_sel": ptr_bits_sel,
        "cand_bits_sel": cand_bits_sel,
        "h": h_new,
        "hc": hc_new,
    }


# =============================================================================
# Parsing Helpers: `--z-teachers`, `--z-weights`, `--payoff-json`
# =============================================================================


def _parse_z_key(raw_key: str) -> int:
    k = raw_key.strip().lower()
    if k in ROLE_TO_Z_ID:
        return ROLE_TO_Z_ID[k]
    try:
        z_id = int(k)
    except ValueError as exc:
        raise ValueError(
            f"Invalid z key '{raw_key}'. Expected integer in {{0,1,2,3}} or role in {STRATEGY_Z_ROLES}."
        ) from exc
    if z_id < 0 or z_id > 3:
        raise ValueError(f"z key must be in {{0,1,2,3}} for z_dim=4, got {z_id}")
    return z_id


def parse_z_teachers_spec(spec: str) -> List[Tuple[int, Path]]:
    """
    Parses `--z-teachers "1=path_s1.pt,2=path_s2.pt,3=path_s3.pt"` (also accepts role names
    `uncond/rush/farm/macro`). Enforces strictly 1 specialist per `z` code in `{0,1,2,3}`.
    """
    out: List[Tuple[int, Path]] = []
    seen: set[int] = set()
    for part in str(spec or "").split(","):
        item = part.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Each entry in --z-teachers must be 'z_id=path', got '{item}'")
        k_s, p_s = item.split("=", 1)
        z_id = _parse_z_key(k_s)
        if z_id in seen:
            raise ValueError(
                f"Duplicate specialist mapping for z={z_id} ({Z_ID_TO_ROLE[z_id]}). "
                "Mode z_specialist_dagger requires strictly 1 specialist per z code."
            )
        p = Path(p_s.strip())
        if not p.exists():
            raise FileNotFoundError(f"Specialist teacher for z={z_id} not found: {p}")
        seen.add(z_id)
        out.append((z_id, p))
    if not out:
        raise ValueError("--z-teachers must specify at least one 'z_id=path' specialist mapping.")
    return out


def extract_weights_from_payoff_json(payoff_json_path: str) -> Dict[str, float]:
    """
    Extracts strategy weights from a payoff JSON file, preferring `deploy_minimax.weights`
    (under top-level or `meta.deploy_minimax`), falling back to `h2h.nash.weights` / `nash.weights`,
    and indexing aliases by label, parent directory name, and stem.
    """
    if not payoff_json_path:
        return {}
    p = Path(payoff_json_path)
    if not p.exists():
        raise FileNotFoundError(f"--payoff-json not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))

    label_aliases: Dict[str, List[str]] = {}
    for ck_ent in data.get("checkpoints") or []:
        meta_c = ck_ent.get("meta") or {}
        lb = str(meta_c.get("label", ""))
        if not lb:
            continue
        al = [lb]
        p_str = str(meta_c.get("path", ""))
        if p_str:
            pp = Path(p_str)
            if pp.parent.name and pp.parent.name not in (".", "checkpoints_step2", "checkpoints_step1_ab"):
                al.append(pp.parent.name)
            if pp.stem and pp.stem != "latest":
                al.append(pp.stem)
        base_lb = lb.split(":")[0].split("/")[-1]
        if base_lb and base_lb != "latest":
            al.append(base_lb)
        label_aliases[lb] = al

    meta_blk = data.get("meta") if isinstance(data.get("meta"), Mapping) else {}
    h2h_blk = data.get("h2h") if isinstance(data.get("h2h"), Mapping) else {}
    raw_weights: Optional[Mapping[str, Any]] = None
    for cand in (
        (meta_blk.get("deploy_minimax") or {}).get("weights") if isinstance(meta_blk.get("deploy_minimax"), Mapping) else None,
        (data.get("deploy_minimax") or {}).get("weights") if isinstance(data.get("deploy_minimax"), Mapping) else None,
        (h2h_blk.get("deploy_minimax") or {}).get("weights") if isinstance(h2h_blk.get("deploy_minimax"), Mapping) else None,
        (h2h_blk.get("nash") or {}).get("weights") if isinstance(h2h_blk.get("nash"), Mapping) else None,
        (data.get("nash") or {}).get("weights") if isinstance(data.get("nash"), Mapping) else None,
        data.get("weights"),
    ):
        if isinstance(cand, Mapping) and len(cand) > 0:
            raw_weights = cand
            break

    weights_by_alias: Dict[str, float] = {}
    if raw_weights is not None:
        for lb, w in raw_weights.items():
            wf = max(0.0, float(w))
            aliases = list(label_aliases.get(str(lb), [])) + [str(lb), str(lb).split(":")[0].split("/")[-1]]
            for ak in aliases:
                if ak:
                    weights_by_alias[ak] = wf
    return weights_by_alias


def resolve_z_weights(
    z_specs: Sequence[Tuple[int, Path]],
    z_weights_arg: str,
    payoff_weights: Mapping[str, float],
) -> np.ndarray:
    """Resolves normalized per-episode sampling probabilities matching `z_specs` order."""
    n = len(z_specs)
    active_ids = [z_id for z_id, _ in z_specs]
    raw = str(z_weights_arg or "").strip()

    if not raw:
        return np.full((n,), 1.0 / float(n), dtype=np.float64)

    if raw.lower() in ("deploy_minimax", "payoff_json", "nash"):
        w = np.zeros((n,), dtype=np.float64)
        for i, (z_id, path) in enumerate(z_specs):
            candidates = [
                path.stem,
                path.parent.name,
                str(z_id),
                Z_ID_TO_ROLE[z_id],
            ]
            for ck in candidates:
                if ck in payoff_weights and payoff_weights[ck] > 0.0:
                    w[i] = float(payoff_weights[ck])
                    break
        if float(w.sum()) <= 0.0:
            return np.full((n,), 1.0 / float(n), dtype=np.float64)
        return w / float(w.sum())

    parts = [x.strip() for x in raw.split(",") if x.strip()]
    if all("=" in x for x in parts):
        by_id: Dict[int, float] = {}
        for item in parts:
            k_s, v_s = item.split("=", 1)
            z_id = _parse_z_key(k_s)
            val = float(v_s.strip())
            if val < 0.0:
                raise ValueError(f"--z-weights must be non-negative, got {item}")
            by_id[z_id] = val
        w = np.array([by_id.get(z_id, 0.0) for z_id in active_ids], dtype=np.float64)
    else:
        if len(parts) != n:
            raise ValueError(
                f"Positional --z-weights length ({len(parts)}) must match --z-teachers count ({n})."
            )
        w = np.array([float(x) for x in parts], dtype=np.float64)
        if np.any(w < 0.0):
            raise ValueError(f"--z-weights must be non-negative, got {raw}")

    s = float(w.sum())
    if s <= 0.0 or not math.isfinite(s):
        raise ValueError(f"--z-weights must sum to a positive finite value, got '{raw}'")
    return w / s


def _resolve_teacher_z_tensor(
    teacher_z_mode: str,
    role_z_id: Optional[int],
    ckpt: Mapping[str, Any],
    batch_size: int,
    z_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    if z_dim <= 0:
        return None
    mode = str(teacher_z_mode).strip().lower()
    if mode == "zero":
        return None
    if mode == "role":
        if role_z_id is None:
            return None
        return make_strategy_z_tensor(Z_ID_TO_ROLE[role_z_id], batch_size, z_dim, device, dtype=dtype)
    # mode == "ckpt"
    ck_z = str(ckpt.get("strategy_z", "")).strip().lower()
    if ck_z in STRATEGY_Z_MAP and ck_z != "zero":
        return make_strategy_z_tensor(ck_z, batch_size, z_dim, device, dtype=dtype)
    return None


# =============================================================================
# Lightweight Frozen League Opponent Manager (Optional `--league-dir` + `--payoff-json`)
# =============================================================================


class _LeagueOpponentPool:
    """Manages optional frozen V5 `oracle_ptr` opponents for neural P1 slots (`mode=0`)."""

    def __init__(
        self,
        league_dir: str,
        payoff_weights: Mapping[str, float],
        device: torch.device,
        amp_dtype: torch.dtype,
        cand_feats_inf: torch.Tensor,
        expected_sim_hash: str,
        allow_hash_mismatch: bool,
        fallback_policy: Optional[V5DFAGruPolicy] = None,
        fallback_ckpt: Optional[dict] = None,
    ) -> None:
        self.device = device
        self.amp_dtype = amp_dtype
        self.cand_feats_inf = cand_feats_inf
        self.entries: List[Dict[str, Any]] = []
        self.probs: np.ndarray = np.empty((0,), dtype=np.float64)
        self.active_model: Optional[V5DFAGruPolicy] = None
        self.active_ok: Optional[torch.Tensor] = None
        self.active_entry: Optional[Dict[str, Any]] = None

        if league_dir and Path(league_dir).exists():
            paths = sorted(glob.glob(str(Path(league_dir) / "*.pt")), key=_natural_ckpt_key)
            raw_w: List[float] = []
            for fp in paths:
                m_lg, ck = load_v5_model(
                    fp,
                    torch.device("cpu"),
                    target_obs_dim=V5_OBS_DIM,
                    expected_sim_hash=expected_sim_hash,
                    allow_hash_mismatch=allow_hash_mismatch,
                    drop_ep_locked=True,
                )
                if m_lg.spatial_arch != "oracle_ptr":
                    raise ValueError(f"League checkpoint {fp} must be oracle_ptr, got {m_lg.spatial_arch}")
                sd_lg = _adapt_v5_state_dict(
                    m_lg.state_dict(), target_obs_dim=V5_OBS_DIM, z_dim=m_lg.z_dim, allow_drop_ep_locked=True
                )
                stem = Path(fp).stem
                ck_z = str(ck.get("strategy_z", "")).strip().lower()
                if ck_z not in STRATEGY_Z_MAP:
                    ck_z = ""
                self.entries.append(
                    {
                        "name": stem,
                        "path": fp,
                        "sd": {k: v.to(dtype=amp_dtype) for k, v in sd_lg.items()},
                        "z_dim": int(m_lg.z_dim),
                        "hidden": int(m_lg.hidden),
                        "gru_dim": int(m_lg.gru_dim),
                        "ptr_dim": int(m_lg.ptr_dim),
                        "oracle_feat_dim": int(m_lg.oracle_feat_dim),
                        "sim2real": bool(ck.get("sim2real", True)),
                        "strategy_z": ck_z,
                        "forbid_farm": bool(ck.get("forbid_farm", False)),
                        "disable_reserve": bool(ck.get("disable_reserve", False)),
                        "wait1_only": bool(ck.get("wait1_only", False)),
                    }
                )
                w_val = payoff_weights.get(stem, payoff_weights.get(Path(fp).parent.name, 0.0))
                raw_w.append(float(w_val))

            if self.entries:
                arr = np.asarray(raw_w, dtype=np.float64)
                if float(arr.sum()) > 0.0:
                    self.probs = arr / float(arr.sum())
                else:
                    self.probs = np.full((len(self.entries),), 1.0 / len(self.entries), dtype=np.float64)

        if not self.entries and fallback_policy is not None:
            ck = fallback_ckpt or {}
            ck_z = str(ck.get("strategy_z", "")).strip().lower()
            if ck_z not in STRATEGY_Z_MAP:
                ck_z = ""
            self.entries.append(
                {
                    "name": "fallback_p1",
                    "path": "",
                    "sd": {k: v.detach().cpu().to(dtype=amp_dtype) for k, v in fallback_policy.state_dict().items()},
                    "z_dim": int(fallback_policy.z_dim),
                    "hidden": int(fallback_policy.hidden),
                    "gru_dim": int(fallback_policy.gru_dim),
                    "ptr_dim": int(fallback_policy.ptr_dim),
                    "oracle_feat_dim": int(fallback_policy.oracle_feat_dim),
                    "sim2real": bool(ck.get("sim2real", True)),
                    "strategy_z": ck_z,
                    "forbid_farm": bool(ck.get("forbid_farm", False)),
                    "disable_reserve": bool(ck.get("disable_reserve", False)),
                    "wait1_only": bool(ck.get("wait1_only", False)),
                }
            )
            self.probs = np.ones((1,), dtype=np.float64)

    def sample_and_load(self, rng: np.random.Generator) -> Dict[str, Any]:
        idx = int(rng.choice(len(self.entries), p=self.probs))
        ent = self.entries[idx]
        need_alloc = (
            self.active_model is None
            or self.active_model.z_dim != ent["z_dim"]
            or self.active_model.hidden != ent["hidden"]
            or self.active_model.gru_dim != ent["gru_dim"]
            or self.active_model.ptr_dim != ent["ptr_dim"]
        )
        if need_alloc:
            m = V5DFAGruPolicy(
                obs_dim=V5_OBS_DIM,
                num_types=V5_NUM_TYPES,
                spatial_arch="oracle_ptr",
                z_dim=ent["z_dim"],
                hidden=ent["hidden"],
                gru_dim=ent["gru_dim"],
                ptr_dim=ent["ptr_dim"],
                oracle_feat_dim=ent["oracle_feat_dim"],
            ).to(device=self.device, dtype=self.amp_dtype).eval()
            for p in m.parameters():
                p.requires_grad_(False)
            if self.device.type == "cuda":
                m.gru.flatten_parameters()
                m.critic_gru.flatten_parameters()
            self.active_model = m
        assert self.active_model is not None
        _load_sd_inplace(self.active_model, ent["sd"])
        with torch.no_grad():
            self.active_ok = self.active_model.encode_oracle_static_keys(self.cand_feats_inf)
        self.active_entry = ent
        return ent


# =============================================================================
# Core Probe Runner (Both `asym_dagger` and `z_specialist_dagger`)
# =============================================================================


def run_probe(
    args: argparse.Namespace,
    *,
    step_observer: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """
    Executes bounded online DAgger-KL distillation in either:
      - `asym_dagger`: privileged teacher (`obs_priv`) -> sim2real student (`obs_act`)
      - `z_specialist_dagger`: 1-specialist-per-`z` teachers -> unified `z_dim=4` sim2real student

    Optional `step_observer(info_dict)` is invoked on every rollout step for zero-overhead
    unit-test auditing of exact obs masking and per-`z` teacher routing.
    """
    mode = str(args.mode).strip().lower()
    if mode not in ("asym_dagger", "z_specialist_dagger"):
        raise ValueError(f"Unknown --mode '{args.mode}'. Expected 'asym_dagger' or 'z_specialist_dagger'.")

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    rng = np.random.default_rng(int(args.seed))
    if torch.cuda.is_available() and str(args.device) != "cpu":
        torch.cuda.manual_seed_all(int(args.seed))

    device = torch.device("cuda" if (str(args.device) != "cpu" and torch.cuda.is_available()) else "cpu")
    use_cuda = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_cuda else torch.float32
    map_paths = list(args.map_paths)
    expected_sim_hash = str(btdb_env.sim_hash(args.data_dir, map_paths))
    allow_hash_mismatch = bool(getattr(args, "allow_hash_mismatch", False))
    disable_reserve = bool(getattr(args, "disable_reserve", True)) and (not bool(getattr(args, "enable_reserve", False)))
    forbid_farm = bool(getattr(args, "forbid_farm", False))
    wait1_only = bool(getattr(args, "wait1_only", False))
    student_sim2real = True  # Both probe modes strictly train --sim2real partial-obs students!

    payoff_weights = extract_weights_from_payoff_json(str(getattr(args, "payoff_json", "") or ""))

    # ---- Load Teacher(s) ----
    # teacher_entries: list of dicts with keys:
    #   z_id (Optional[int]), role (str), path (Path), model, ckpt, use_priv_obs (bool),
    #   forbid_farm (bool), disable_reserve (bool), wait1_only (bool)
    teacher_entries: List[Dict[str, Any]] = []
    z_probs: Optional[np.ndarray] = None
    active_z_ids: List[int] = []

    if mode == "asym_dagger":
        t_obs_mode = str(getattr(args, "teacher_obs_mode", "auto")).strip().lower()
        if t_obs_mode == "sim2real":
            raise ValueError(
                "Mode 'asym_dagger' requires privileged (unmasked obs_priv) teacher evaluation; "
                "refusing --teacher-obs-mode sim2real."
            )
        t_path_s = str(getattr(args, "teacher_ckpt", "") or "").strip()
        if not t_path_s:
            raise ValueError("--mode asym_dagger requires --teacher-ckpt.")
        t_path = Path(t_path_s)
        if not t_path.exists():
            raise FileNotFoundError(f"Privileged teacher checkpoint not found: {t_path}")
        tm, t_ck = load_v5_model(
            str(t_path),
            device,
            target_obs_dim=V5_OBS_DIM,
            expected_sim_hash=expected_sim_hash,
            allow_hash_mismatch=allow_hash_mismatch,
            drop_ep_locked=True,
        )
        if tm.spatial_arch != "oracle_ptr":
            raise ValueError(f"asym_dagger requires oracle_ptr teacher; got {tm.spatial_arch}")
        tm = tm.to(device=device, dtype=amp_dtype).eval()
        for p in tm.parameters():
            p.requires_grad_(False)
        if use_cuda:
            tm.gru.flatten_parameters()
            tm.critic_gru.flatten_parameters()
        teacher_entries.append(
            {
                "z_id": None,
                "role": str(t_ck.get("strategy_z", "")).strip().lower(),
                "path": t_path,
                "model": tm,
                "ckpt": t_ck,
                "use_priv_obs": True,  # Strictly unmasked obs_priv!
                "forbid_farm": bool(t_ck.get("forbid_farm", False)),
                "disable_reserve": bool(t_ck.get("disable_reserve", False)),
                "wait1_only": bool(t_ck.get("wait1_only", False)),
            }
        )
    else:
        z_specs = parse_z_teachers_spec(str(getattr(args, "z_teachers", "") or ""))
        z_probs = resolve_z_weights(z_specs, str(getattr(args, "z_weights", "") or ""), payoff_weights)
        active_z_ids = [z_id for z_id, _ in z_specs]
        t_obs_mode = str(getattr(args, "teacher_obs_mode", "auto")).strip().lower()
        for z_id, t_path in z_specs:
            tm, t_ck = load_v5_model(
                str(t_path),
                device,
                target_obs_dim=V5_OBS_DIM,
                expected_sim_hash=expected_sim_hash,
                allow_hash_mismatch=allow_hash_mismatch,
                drop_ep_locked=True,
            )
            if tm.spatial_arch != "oracle_ptr":
                raise ValueError(f"Specialist teacher {t_path} must be oracle_ptr; got {tm.spatial_arch}")
            tm = tm.to(device=device, dtype=amp_dtype).eval()
            for p in tm.parameters():
                p.requires_grad_(False)
            if use_cuda:
                tm.gru.flatten_parameters()
                tm.critic_gru.flatten_parameters()
            if t_obs_mode == "privileged":
                use_priv = True
            elif t_obs_mode == "sim2real":
                use_priv = False
            else:
                use_priv = not bool(t_ck.get("sim2real", True))
            teacher_entries.append(
                {
                    "z_id": z_id,
                    "role": Z_ID_TO_ROLE[z_id],
                    "path": t_path,
                    "model": tm,
                    "ckpt": t_ck,
                    "use_priv_obs": use_priv,
                    "forbid_farm": bool(t_ck.get("forbid_farm", False)),
                    "disable_reserve": bool(t_ck.get("disable_reserve", False)),
                    "wait1_only": bool(t_ck.get("wait1_only", False)),
                }
            )

    ref_teacher: V5DFAGruPolicy = teacher_entries[0]["model"]
    max_teacher_upd = max(int(e["ckpt"].get("update", 0)) for e in teacher_entries)
    z_id_to_entry: Dict[int, Dict[str, Any]] = {
        int(e["z_id"]): e for e in teacher_entries if e["z_id"] is not None
    }

    # ---- Build FP32 Student + Inference Copy ----
    stu_init_s = str(getattr(args, "student_init_ckpt", "") or "").strip()
    init_total_steps = 0
    if stu_init_s:
        init_p = Path(stu_init_s)
        if not init_p.exists():
            raise FileNotFoundError(f"--student-init-ckpt not found: {init_p}")
        student, init_ck = load_v5_model(
            str(init_p),
            device,
            target_obs_dim=V5_OBS_DIM,
            expected_sim_hash=expected_sim_hash,
            allow_hash_mismatch=allow_hash_mismatch,
            drop_ep_locked=True,
        )
        if student.spatial_arch != "oracle_ptr":
            raise ValueError(f"--student-init-ckpt must be oracle_ptr, got {student.spatial_arch}")
        if mode == "z_specialist_dagger" and student.z_dim != 4:
            raise ValueError(f"z_specialist_dagger requires student z_dim=4, got {student.z_dim}")
        init_total_steps = int(init_ck.get("total_steps", 0))
    else:
        stu_z_dim = 4 if mode == "z_specialist_dagger" else (ref_teacher.z_dim if ref_teacher.z_dim > 0 else int(args.z_dim))
        student = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM,
            num_types=V5_NUM_TYPES,
            spatial_arch="oracle_ptr",
            z_dim=stu_z_dim,
            hidden=ref_teacher.hidden,
            gru_dim=ref_teacher.gru_dim,
            ptr_dim=ref_teacher.ptr_dim,
            oracle_feat_dim=ref_teacher.oracle_feat_dim,
            has_ep_locked_feature=False,
        )
    student = student.to(device=device, dtype=torch.float32)

    stu_inf = V5DFAGruPolicy(
        obs_dim=student.obs_dim,
        num_types=student.num_types,
        spatial_arch="oracle_ptr",
        z_dim=student.z_dim,
        hidden=student.hidden,
        gru_dim=student.gru_dim,
        ptr_dim=student.ptr_dim,
        oracle_feat_dim=student.oracle_feat_dim,
        has_ep_locked_feature=False,
    ).to(device=device, dtype=amp_dtype).eval()
    for p in stu_inf.parameters():
        p.requires_grad_(False)
    _sync_bf16_copy(student, stu_inf)
    if use_cuda:
        stu_inf.gru.flatten_parameters()
        stu_inf.critic_gru.flatten_parameters()

    # ---- Environments: Unified Support for Mixed (mode=22), Pure Neural (mode=0), & Pure Scripted + League ----
    N = int(args.num_envs)
    T = int(args.rollout_steps)
    opp_mode = int(args.opp_mode)
    league_dir = str(getattr(args, "league_dir", "") or "").strip()
    has_league_dir = bool(league_dir) and Path(league_dir).exists()

    all_disable_reserve = disable_reserve or all(e["disable_reserve"] for e in teacher_entries)
    all_wait1_only = wait1_only or all(e["wait1_only"] for e in teacher_entries)

    def _make_env(n_e: int, m_id: int, env_seed: int) -> btdb_env.VecOffsideEnv:
        e = btdb_env.VecOffsideEnv(
            args.data_dir, n_e, int(args.frame_skip), int(args.max_ticks), m_id,
            0.0, False, map_paths, 0, True, False, env_seed,
        )
        if all_disable_reserve:
            e.set_disable_reserve(True)
        if all_wait1_only:
            e.set_wait1_only(True)
        return e

    env_primary = _make_env(N, opp_mode, int(args.seed) + 17)
    primary_ext = np.asarray(env_primary.external_p1_indices(), dtype=np.int64)

    env_league: Optional[btdb_env.VecOffsideEnv] = None
    env_bot: Optional[btdb_env.VecOffsideEnv] = None
    split_two_envs = False

    if primary_ext.size > 0:
        # Native neural-only (mode=0) or native mixed neural+bot (e.g. mode=22): single VecOffsideEnv!
        env_league = env_primary
        ext_p1_idx = primary_ext
        n_ext = int(ext_p1_idx.size)
        n_league_env = N
        n_league_slots = n_ext
        n_bot_slots = N - n_ext
    elif has_league_dir and float(args.league_frac) > 0.0:
        # Pure scripted opp_mode (e.g. 21=Grandmaster) + explicit --league-dir: split into mode=0 + mode=opp_mode
        l_frac = max(0.0, min(1.0, float(args.league_frac)))
        n_lg = max(1, min(N, int(round(N * l_frac))))
        n_bt = N - n_lg
        split_two_envs = n_bt > 0
        env_league = _make_env(n_lg, 0, int(args.seed) + 17)
        env_bot = _make_env(n_bt, opp_mode, int(args.seed) + 1009) if n_bt > 0 else None
        ext_p1_idx = np.asarray(env_league.external_p1_indices(), dtype=np.int64)
        n_ext = int(ext_p1_idx.size)
        n_league_env = n_lg
        n_league_slots = n_ext
        n_bot_slots = n_bt
    else:
        # Pure scripted opp_mode without league
        env_bot = env_primary
        ext_p1_idx = np.empty((0,), dtype=np.int64)
        n_ext = 0
        n_league_env = 0
        n_league_slots = 0
        n_bot_slots = N

    ref_env = env_league if env_league is not None else env_bot
    assert ref_env is not None
    sim_hash_val = str(ref_env.sim_hash())

    bit_masks_64 = _make_bit_masks_64(device)
    bit_masks_24 = _make_bit_masks_24(device)
    s2r_inf = build_sim2real_obs_mask(V5_OBS_DIM, device, amp_dtype)
    s2r_f32 = build_sim2real_obs_mask(V5_OBS_DIM, device, torch.float32)

    cf_np, cxy_np = ref_env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
    cand_feats_inf = torch.from_numpy(cf_np).to(device, dtype=amp_dtype)
    cand_feats_f32 = torch.from_numpy(cf_np).to(device, dtype=torch.float32)
    cand_xy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)

    with torch.no_grad():
        for e in teacher_entries:
            e["oracle_keys"] = e["model"].encode_oracle_static_keys(cand_feats_inf)

    league_pool: Optional[_LeagueOpponentPool] = None
    h_opp: Optional[torch.Tensor] = None
    if n_ext > 0:
        league_pool = _LeagueOpponentPool(
            league_dir=league_dir,
            payoff_weights=payoff_weights,
            device=device,
            amp_dtype=amp_dtype,
            cand_feats_inf=cand_feats_inf,
            expected_sim_hash=sim_hash_val,
            allow_hash_mismatch=allow_hash_mismatch,
            fallback_policy=ref_teacher,
            fallback_ckpt=teacher_entries[0]["ckpt"],
        )
        league_pool.sample_and_load(rng)
        assert league_pool.active_model is not None
        h_opp = league_pool.active_model.init_hidden(n_ext, device, dtype=amp_dtype)

    # ---- Persistent Rollout Arrays (C-contiguous slices for league & bot envs) ----
    obs_np = np.empty((N, V5_OBS_DIM), dtype=np.uint16)
    tm_np = np.empty((N, V5_NUM_TYPES), dtype=np.bool_)
    pm_np = np.empty((N, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cb_np = np.empty((N, 3, 2), dtype=np.uint64)
    aw_np = np.ones((N,), dtype=np.uint8)
    dt_np = np.ones((N,), dtype=np.uint8)
    mids_np = np.empty((N,), dtype=np.int64)
    rew_np = np.empty((N,), dtype=np.float32)
    done_np = np.empty((N,), dtype=np.float32)
    rnd_np = np.empty((N,), dtype=np.int32)
    win_np = np.empty((N,), dtype=np.int32)

    obs1_np = np.empty((n_ext, V5_OBS_DIM), dtype=np.uint16) if n_ext > 0 else None
    tm1_np = np.empty((n_ext, V5_NUM_TYPES), dtype=np.bool_) if n_ext > 0 else None
    pm1_np = np.empty((n_ext, V5_NUM_PTR_TYPES), dtype=np.uint32) if n_ext > 0 else None
    cb1_np = np.empty((n_ext, 3, 2), dtype=np.uint64) if n_ext > 0 else None
    aw1_np = np.ones((n_ext,), dtype=np.uint8) if n_ext > 0 else None
    dt1_np = np.ones((n_ext,), dtype=np.uint8) if n_ext > 0 else None

    if env_league is not None:
        env_league.reset_v5_into_bf16(
            obs_np[:n_league_env], tm_np[:n_league_env], pm_np[:n_league_env],
            place_mode="oracle_ptr", cand_bits_p0=cb_np[:n_league_env],
            obs_p1=obs1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=cb1_np,
            map_ids=mids_np[:n_league_env],
        )
    if env_bot is not None:
        env_bot.reset_v5_into_bf16(
            obs_np[n_league_env:], tm_np[n_league_env:], pm_np[n_league_env:],
            place_mode="oracle_ptr", cand_bits_p0=cb_np[n_league_env:],
            map_ids=mids_np[n_league_env:],
        )

    # Synchronized GRU hidden states for student and teacher(s)
    h_stu = stu_inf.init_hidden(N, device, dtype=amp_dtype)
    hc_stu = stu_inf.init_critic_hidden(N, device, dtype=amp_dtype)
    h_tea = torch.zeros((1, N, ref_teacher.gru_dim), dtype=amp_dtype, device=device)
    hc_tea = torch.zeros((1, N, ref_teacher.gru_dim), dtype=amp_dtype, device=device)
    if mode == "z_specialist_dagger":
        if any(e["model"].gru_dim != ref_teacher.gru_dim for e in teacher_entries):
            raise ValueError("All specialist teachers in z_specialist_dagger must share the same gru_dim.")

    # Per-episode z assignment for z_specialist_dagger
    env_z_id: Optional[np.ndarray] = None
    z_stu_asym: Optional[torch.Tensor] = None
    z_tea_asym: Optional[torch.Tensor] = None
    if mode == "z_specialist_dagger":
        assert z_probs is not None
        env_z_id = rng.choice(np.asarray(active_z_ids, dtype=np.int64), size=N, p=z_probs)
    else:
        asym_role = teacher_entries[0]["role"]
        if asym_role in STRATEGY_Z_MAP and asym_role != "zero" and student.z_dim > 0:
            z_stu_asym = make_strategy_z_tensor(asym_role, N, student.z_dim, device, dtype=amp_dtype)
        z_tea_asym = _resolve_teacher_z_tensor(
            str(args.teacher_z_mode), None, teacher_entries[0]["ckpt"], N, ref_teacher.z_dim, device, amp_dtype
        )

    # ---- Optimizers ----
    base_lr = float(args.lr)
    lr_end = float(args.lr_end) if float(args.lr_end) >= 0.0 else base_lr
    critic_lr = float(args.critic_lr) if float(args.critic_lr) > 0.0 else max(base_lr, 5e-4)
    actor_groups, actor_params = _make_adamw_groups(
        student, select_critic=False, lr=base_lr, weight_decay=float(args.weight_decay)
    )
    critic_groups, critic_params = _make_adamw_groups(
        student, select_critic=True, lr=critic_lr, weight_decay=float(args.weight_decay)
    )
    opt_actor = torch.optim.AdamW(actor_groups, eps=1e-5)
    opt_critic = torch.optim.AdamW(critic_groups, eps=1e-5)

    # ---- Online DAgger Replay Window ----
    replay_window = max(1, int(args.replay_window))
    replay_chunks: Deque[Dict[str, Any]] = deque(maxlen=replay_window)

    n_mbs = max(1, min(int(args.minibatches), N))
    while n_mbs > 1 and (N % n_mbs) != 0:
        n_mbs -= 1
    mb_envs = N // n_mbs

    updates = int(args.updates)
    t0 = time.perf_counter()
    total_env_steps = init_total_steps
    ep_wins = ep_draws = ep_losses = 0
    history: List[Dict[str, Any]] = []

    teacher_desc = (
        f"priv:{teacher_entries[0]['path'].stem}"
        if mode == "asym_dagger"
        else ",".join(f"z{e['z_id']}({e['role']}):{e['path'].stem}" for e in teacher_entries)
    )
    print(
        f"[R14-PROBE:{mode}] teachers=[{teacher_desc}] | N={N} (league={n_league_slots}, bot={n_bot_slots}, opp_mode={opp_mode}) | "
        f"T={T} | updates={updates} | epochs={args.epochs} | replay_win={replay_window} | "
        f"beta={args.beta_teacher_mix:.2f}->{args.beta_teacher_mix_end:.2f} | "
        f"vf_loss={args.vf_loss}(c={args.vf_coef}) | dev={device}",
        flush=True,
    )

    for upd in range(1, updates + 1):
        # Optional cosine LR anneal
        if lr_end != base_lr and updates > 1:
            frac_lr = float(upd - 1) / float(updates - 1)
            cur_lr = lr_end + 0.5 * (base_lr - lr_end) * (1.0 + math.cos(math.pi * frac_lr))
            for pg in opt_actor.param_groups:
                pg["lr"] = cur_lr
        else:
            cur_lr = base_lr

        # Optional league opponent refresh
        if league_pool is not None and upd > 1 and int(args.opp_switch_every) > 0:
            if (upd - 1) % int(args.opp_switch_every) == 0:
                league_pool.sample_and_load(rng)
                assert league_pool.active_model is not None
                if h_opp is None or h_opp.shape[-1] != league_pool.active_model.gru_dim:
                    h_opp = league_pool.active_model.init_hidden(n_ext, device, dtype=amp_dtype)
                else:
                    h_opp.zero_()

        beta_mix = compute_beta_teacher_mix(
            upd, updates, float(args.beta_teacher_mix), float(args.beta_teacher_mix_end)
        )
        _sync_bf16_copy(student, stu_inf)
        with torch.no_grad():
            stu_ok = stu_inf.encode_oracle_static_keys(cand_feats_inf)

        # Allocate rollout chunk buffers
        buf_obs = torch.empty((T, N, V5_OBS_DIM), dtype=amp_dtype, device=device)
        buf_z = (
            torch.zeros((T, N, student.z_dim), dtype=amp_dtype, device=device)
            if student.z_dim > 0
            else None
        )
        buf_tmask = torch.empty((T, N, V5_NUM_TYPES), dtype=torch.bool, device=device)
        buf_ptr_bits = torch.zeros((T, N), dtype=torch.int32, device=device)
        buf_cand_bits = torch.zeros((T, N, 2), dtype=torch.int64, device=device)
        buf_mids = torch.empty((T, N), dtype=torch.int64, device=device)
        buf_at = torch.empty((T, N), dtype=torch.int64, device=device)
        buf_tp_type = torch.empty((T, N, V5_NUM_TYPES), dtype=amp_dtype, device=device)
        buf_tp_ptr = torch.zeros((T, N, 24), dtype=amp_dtype, device=device)
        buf_tp_cand = torch.zeros((T, N, 128), dtype=amp_dtype, device=device)
        buf_tval = torch.empty((T, N), dtype=torch.float32, device=device)
        buf_done_cpu = np.zeros((T, N), dtype=np.bool_)
        buf_awake_cpu = np.ones((T, N), dtype=np.bool_)

        hs_init = h_stu.clone()
        hcs_init = hc_stu.clone()

        # ---- Online Rollout + Synchronized Teacher Labeling ----
        with torch.no_grad():
            for step in range(T):
                o_priv = torch.from_numpy(obs_np).view(torch.bfloat16).to(device, dtype=amp_dtype)
                o_act = apply_sim2real_obs_mask(o_priv, s2r_inf)  # Strictly --sim2real masked for student!

                tmask_g = torch.from_numpy(tm_np).to(device)
                if forbid_farm:
                    tmask_g[:, 4] = False
                    tmask_g[:, 21] = False
                if disable_reserve:
                    tmask_g[:, 18:24] = False
                if wait1_only:
                    tmask_g[:, 1:3] = False

                pmask_g = torch.from_numpy(pm_np.view(np.int32)).to(device)
                cb_g = torch.from_numpy(cb_np.view(np.int64)).to(device)
                mi_g = torch.from_numpy(mids_np).to(device)
                aw_bool = aw_np > 0
                aw_g = torch.from_numpy(aw_bool).to(device)

                # Build student z tensor
                if mode == "z_specialist_dagger":
                    assert env_z_id is not None
                    z_id_g = torch.from_numpy(env_z_id).to(device)
                    z_stu_step = F.one_hot(z_id_g, num_classes=student.z_dim).to(dtype=amp_dtype)
                else:
                    z_stu_step = z_stu_asym

                # Apply per-teacher legality constraints to tmask_g so teacher & student match identically
                if mode == "asym_dagger":
                    te0 = teacher_entries[0]
                    if te0["forbid_farm"]:
                        tmask_g[:, 4] = False
                        tmask_g[:, 21] = False
                    if te0["disable_reserve"]:
                        tmask_g[:, 18:24] = False
                    if te0["wait1_only"]:
                        tmask_g[:, 1:3] = False
                else:
                    assert env_z_id is not None
                    for z_id in active_z_ids:
                        te = z_id_to_entry[z_id]
                        if te["forbid_farm"] or te["disable_reserve"] or te["wait1_only"]:
                            idx_np = np.flatnonzero(env_z_id == z_id)
                            if idx_np.size > 0:
                                idx_g = torch.from_numpy(idx_np).to(device)
                                if te["forbid_farm"]:
                                    tmask_g[idx_g, 4] = False
                                    tmask_g[idx_g, 21] = False
                                if te["disable_reserve"]:
                                    tmask_g[idx_g, 18:24] = False
                                if te["wait1_only"]:
                                    tmask_g[idx_g, 1:3] = False

                # 1. Student step on STRICTLY masked o_act
                stu_out = eval_policy_factored_step(
                    stu_inf,
                    obs_actor=o_act,
                    obs_critic=o_priv,
                    tmask=tmask_g,
                    pmask=pmask_g,
                    cand_bits=cb_g,
                    map_ids=mi_g,
                    awake_mask=aw_g,
                    h=h_stu,
                    hc=hc_stu,
                    z_in=z_stu_step,
                    oracle_keys=stu_ok,
                    cand_xy=cand_xy_g,
                    bit_masks_64=bit_masks_64,
                    bit_masks_24=bit_masks_24,
                    temp=1.0,
                    amp_dtype=amp_dtype,
                    compute_value=True,
                )
                h_stu.copy_(stu_out["h"])
                hc_stu.copy_(stu_out["hc"])

                # 2. Teacher step(s) with synchronized GRU hidden states
                routed_indices: Dict[int, np.ndarray] = {}
                if mode == "asym_dagger":
                    te0 = teacher_entries[0]
                    # Strictly UNMASKED obs_priv for privileged teacher!
                    tea_out = eval_policy_factored_step(
                        te0["model"],
                        obs_actor=o_priv,
                        obs_critic=o_priv,
                        tmask=tmask_g,
                        pmask=pmask_g,
                        cand_bits=cb_g,
                        map_ids=mi_g,
                        awake_mask=aw_g,
                        h=h_tea,
                        hc=hc_tea,
                        z_in=z_tea_asym,
                        oracle_keys=te0["oracle_keys"],
                        cand_xy=cand_xy_g,
                        bit_masks_64=bit_masks_64,
                        bit_masks_24=bit_masks_24,
                        temp=float(args.temp),
                        amp_dtype=amp_dtype,
                        compute_value=(float(args.vf_coef) > 0.0),
                    )
                    h_tea.copy_(tea_out["h"])
                    if tea_out["hc"] is not None:
                        hc_tea.copy_(tea_out["hc"])
                    tea_at = tea_out["at"]
                    tea_arg1 = tea_out["arg1"]
                    tea_probs_type = tea_out["probs_type"]
                    tea_probs_ptr = tea_out["probs_ptr"]
                    tea_probs_cand = tea_out["probs_cand"]
                    tea_val = tea_out["val"]
                    tea_ptr_bits = tea_out["ptr_bits_sel"]
                    tea_cand_bits = tea_out["cand_bits_sel"]
                    tea_obs_seen = o_priv
                else:
                    assert env_z_id is not None
                    tea_at = torch.zeros((N,), dtype=torch.int64, device=device)
                    tea_arg1 = torch.zeros((N,), dtype=torch.int64, device=device)
                    tea_probs_type = torch.zeros((N, V5_NUM_TYPES), dtype=torch.float32, device=device)
                    tea_probs_ptr = torch.zeros((N, 24), dtype=torch.float32, device=device)
                    tea_probs_cand = torch.zeros((N, 128), dtype=torch.float32, device=device)
                    tea_val = torch.full((N,), 0.5, dtype=torch.float32, device=device)
                    tea_ptr_bits = torch.zeros((N,), dtype=torch.int32, device=device)
                    tea_cand_bits = torch.zeros((N, 2), dtype=torch.int64, device=device)
                    tea_obs_seen = None

                    for z_id in active_z_ids:
                        idx_np = np.flatnonzero(env_z_id == z_id)
                        routed_indices[z_id] = idx_np
                        if idx_np.size == 0:
                            continue
                        idx_g = torch.from_numpy(idx_np).to(device)
                        te = z_id_to_entry[z_id]
                        o_t_in = o_priv.index_select(0, idx_g) if te["use_priv_obs"] else o_act.index_select(0, idx_g)
                        o_t_priv = o_priv.index_select(0, idx_g)
                        z_t_in = _resolve_teacher_z_tensor(
                            str(args.teacher_z_mode),
                            z_id,
                            te["ckpt"],
                            int(idx_np.size),
                            te["model"].z_dim,
                            device,
                            amp_dtype,
                        )
                        sub_out = eval_policy_factored_step(
                            te["model"],
                            obs_actor=o_t_in,
                            obs_critic=o_t_priv,
                            tmask=tmask_g.index_select(0, idx_g),
                            pmask=pmask_g.index_select(0, idx_g),
                            cand_bits=cb_g.index_select(0, idx_g),
                            map_ids=mi_g.index_select(0, idx_g),
                            awake_mask=aw_g.index_select(0, idx_g),
                            h=h_tea.index_select(1, idx_g),
                            hc=hc_tea.index_select(1, idx_g),
                            z_in=z_t_in,
                            oracle_keys=te["oracle_keys"],
                            cand_xy=cand_xy_g,
                            bit_masks_64=bit_masks_64,
                            bit_masks_24=bit_masks_24,
                            temp=float(args.temp),
                            amp_dtype=amp_dtype,
                            compute_value=(float(args.vf_coef) > 0.0),
                        )
                        h_tea.index_copy_(1, idx_g, sub_out["h"])
                        if sub_out["hc"] is not None:
                            hc_tea.index_copy_(1, idx_g, sub_out["hc"])
                        tea_at.index_copy_(0, idx_g, sub_out["at"])
                        tea_arg1.index_copy_(0, idx_g, sub_out["arg1"])
                        tea_probs_type.index_copy_(0, idx_g, sub_out["probs_type"])
                        tea_probs_ptr.index_copy_(0, idx_g, sub_out["probs_ptr"])
                        tea_probs_cand.index_copy_(0, idx_g, sub_out["probs_cand"])
                        tea_val.index_copy_(0, idx_g, sub_out["val"])
                        tea_ptr_bits.index_copy_(0, idx_g, sub_out["ptr_bits_sel"])
                        tea_cand_bits.index_copy_(0, idx_g, sub_out["cand_bits_sel"])

                if step_observer is not None:
                    step_observer(
                        {
                            "upd": upd,
                            "step": step,
                            "mode": mode,
                            "o_priv": o_priv.detach(),
                            "o_act": o_act.detach(),
                            "tea_obs_seen": tea_obs_seen.detach() if tea_obs_seen is not None else None,
                            "env_z_id": env_z_id.copy() if env_z_id is not None else None,
                            "routed_indices": {k: v.copy() for k, v in routed_indices.items()},
                            "tea_probs_type": tea_probs_type.detach(),
                            "awake_mask": aw_bool.copy(),
                        }
                    )

                # 3. Online DAgger action selection: beta_mix teacher takeover vs (1 - beta_mix) student rollout
                if beta_mix > 0.0:
                    use_tea = torch.rand((N,), device=device) < beta_mix
                    exec_at = torch.where(use_tea, tea_at, stu_out["at"])
                    exec_a1 = torch.where(use_tea, tea_arg1, stu_out["arg1"])
                else:
                    exec_at = stu_out["at"]
                    exec_a1 = stu_out["arg1"]

                # 4. Store rollout tuple (teacher labels exact factored targets!)
                buf_obs[step].copy_(o_priv)
                if buf_z is not None and z_stu_step is not None:
                    buf_z[step].copy_(z_stu_step)
                buf_tmask[step].copy_(tmask_g)
                buf_ptr_bits[step].copy_(tea_ptr_bits)
                buf_cand_bits[step].copy_(tea_cand_bits)
                buf_mids[step].copy_(mi_g)
                buf_at[step].copy_(tea_at)
                buf_tp_type[step].copy_(tea_probs_type.to(amp_dtype))
                buf_tp_ptr[step].copy_(tea_probs_ptr.to(amp_dtype))
                buf_tp_cand[step].copy_(tea_probs_cand.to(amp_dtype))
                buf_tval[step].copy_(tea_val)
                buf_awake_cpu[step] = aw_bool

                # 5. Step environment(s)
                at_np = np.ascontiguousarray(exec_at.cpu().numpy(), dtype=np.int64)
                a1_np = np.ascontiguousarray(exec_a1.cpu().numpy(), dtype=np.int64)
                a2_np = np.zeros((N,), dtype=np.int64)

                if env_league is not None:
                    assert league_pool is not None and league_pool.active_model is not None
                    assert league_pool.active_ok is not None and league_pool.active_entry is not None
                    assert h_opp is not None
                    assert obs1_np is not None and tm1_np is not None and pm1_np is not None
                    assert cb1_np is not None and aw1_np is not None and dt1_np is not None
                    ent_o = league_pool.active_entry
                    o1_priv = torch.from_numpy(obs1_np).view(torch.bfloat16).to(device, dtype=amp_dtype)
                    o1_act = apply_sim2real_obs_mask(o1_priv, s2r_inf) if ent_o["sim2real"] else o1_priv
                    tm1_g = torch.from_numpy(tm1_np).to(device)
                    if ent_o["forbid_farm"]:
                        tm1_g[:, 4] = False
                        tm1_g[:, 21] = False
                    if ent_o["disable_reserve"]:
                        tm1_g[:, 18:24] = False
                    if ent_o["wait1_only"]:
                        tm1_g[:, 1:3] = False
                    pm1_g = torch.from_numpy(pm1_np.view(np.int32)).to(device)
                    cb1_g = torch.from_numpy(cb1_np.view(np.int64)).to(device)
                    mi1_g = torch.from_numpy(mids_np[ext_p1_idx]).to(device)
                    aw1_g = torch.from_numpy(aw1_np > 0).to(device)
                    z1_g = (
                        make_strategy_z_tensor(ent_o["strategy_z"], n_ext, ent_o["z_dim"], device, dtype=amp_dtype)
                        if ent_o["strategy_z"]
                        else None
                    )
                    opp_out = eval_policy_factored_step(
                        league_pool.active_model,
                        obs_actor=o1_act,
                        obs_critic=o1_priv,
                        tmask=tm1_g,
                        pmask=pm1_g,
                        cand_bits=cb1_g,
                        map_ids=mi1_g,
                        awake_mask=aw1_g,
                        h=h_opp,
                        hc=None,
                        z_in=z1_g,
                        oracle_keys=league_pool.active_ok,
                        cand_xy=cand_xy_g,
                        bit_masks_64=bit_masks_64,
                        bit_masks_24=bit_masks_24,
                        temp=1.0,
                        amp_dtype=amp_dtype,
                        compute_value=False,
                    )
                    h_opp.copy_(opp_out["h"])
                    opp_at_np = np.ascontiguousarray(opp_out["at"].cpu().numpy(), dtype=np.int64)
                    opp_a1_np = np.ascontiguousarray(opp_out["arg1"].cpu().numpy(), dtype=np.int64)
                    opp_a2_np = np.zeros((n_ext,), dtype=np.int64)

                    env_league.step_v5_into_bf16(
                        at_np[:n_league_env], a1_np[:n_league_env], a2_np[:n_league_env],
                        opp_at_np, opp_a1_np, opp_a2_np,
                        obs_np[:n_league_env], tm_np[:n_league_env], pm_np[:n_league_env],
                        rew_np[:n_league_env], done_np[:n_league_env], rnd_np[:n_league_env], win_np[:n_league_env],
                        aw_np[:n_league_env], dt_np[:n_league_env],
                        place_mode="oracle_ptr", cand_bits_p0=cb_np[:n_league_env],
                        obs_p1=obs1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=cb1_np,
                        awake_p1=aw1_np, dt_p1=dt1_np, map_ids=mids_np[:n_league_env],
                    )

                if env_bot is not None:
                    env_bot.step_v5_into_bf16(
                        at_np[n_league_env:], a1_np[n_league_env:], a2_np[n_league_env:],
                        None, None, None,
                        obs_np[n_league_env:], tm_np[n_league_env:], pm_np[n_league_env:],
                        rew_np[n_league_env:], done_np[n_league_env:], rnd_np[n_league_env:], win_np[n_league_env:],
                        aw_np[n_league_env:], dt_np[n_league_env:],
                        place_mode="oracle_ptr", cand_bits_p0=cb_np[n_league_env:],
                        map_ids=mids_np[n_league_env:],
                    )

                total_env_steps += N
                d_m = done_np > 0.5
                buf_done_cpu[step] = d_m
                if d_m.any():
                    d_idx = np.flatnonzero(d_m)
                    for i_d in d_idx:
                        wc = int(win_np[i_d])
                        if wc > 0:
                            ep_wins += 1
                        elif wc < 0:
                            ep_losses += 1
                        else:
                            ep_draws += 1
                    d_g = torch.from_numpy(d_m).to(device)
                    h_stu[:, d_g, :] = 0.0
                    hc_stu[:, d_g, :] = 0.0
                    h_tea[:, d_g, :] = 0.0
                    hc_tea[:, d_g, :] = 0.0
                    if h_opp is not None and n_ext > 0:
                        d_ext = d_m[ext_p1_idx]
                        if d_ext.any():
                            h_opp[:, torch.from_numpy(d_ext).to(device), :] = 0.0
                    # Resample z_id strictly on episode reset for z_specialist_dagger!
                    if mode == "z_specialist_dagger":
                        assert env_z_id is not None and z_probs is not None
                        env_z_id[d_idx] = rng.choice(
                            np.asarray(active_z_ids, dtype=np.int64), size=d_idx.size, p=z_probs
                        )

        replay_chunks.append(
            {
                "obs": buf_obs,
                "z": buf_z,
                "tmask": buf_tmask,
                "ptr_bits": buf_ptr_bits,
                "cand_bits": buf_cand_bits,
                "mids": buf_mids,
                "at": buf_at,
                "tp_type": buf_tp_type,
                "tp_ptr": buf_tp_ptr,
                "tp_cand": buf_tp_cand,
                "tval": buf_tval,
                "done_cpu": buf_done_cpu,
                "awake_cpu": buf_awake_cpu,
                "hs_init": hs_init,
                "hcs_init": hcs_init,
            }
        )

        # ---- Exact Awake-Only PackedSequence Masked Forward-KL + Value Update ----
        student.train()
        kl_t_sum = kl_p_sum = kl_c_sum = vf_sum = 0.0
        n_mb_ran = n_ptr_mbs = n_pl_mbs = 0
        vf_coef = float(args.vf_coef)
        ptr_coef = float(args.ptr_coef)
        cand_coef = float(args.cand_coef)
        vf_loss_mode = str(args.vf_loss).strip().lower()

        chunk_list = list(replay_chunks)
        for _ep in range(int(args.epochs)):
            c_order = rng.permutation(len(chunk_list))
            for c_i in c_order:
                ch = chunk_list[int(c_i)]
                obs_flat = ch["obs"].view(-1, V5_OBS_DIM)
                z_flat = ch["z"].view(-1, student.z_dim) if ch["z"] is not None else None
                tm_flat = ch["tmask"].view(-1, V5_NUM_TYPES)
                ptrb_flat = ch["ptr_bits"].view(-1)
                candb_flat = ch["cand_bits"].view(-1, 2)
                mi_flat = ch["mids"].view(-1)
                at_flat = ch["at"].view(-1)
                tpt_flat = ch["tp_type"].view(-1, V5_NUM_TYPES)
                tpp_flat = ch["tp_ptr"].view(-1, 24)
                tpc_flat = ch["tp_cand"].view(-1, 128)
                tval_flat = ch["tval"].view(-1)
                c_hs_init = ch["hs_init"]
                c_hcs_init = ch["hcs_init"]

                perm = rng.permutation(N)
                for mb in range(n_mbs):
                    mb_idx = perm[mb * mb_envs : (mb + 1) * mb_envs].astype(np.int64)
                    n_seg, f_src_np, bs_np, isrc_np, idst_np = build_awake_packed_plan(
                        ch["done_cpu"], ch["awake_cpu"], mb_idx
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
                        h_in[0].index_copy_(0, idst_t, c_hs_init[0].index_select(0, isrc_t))
                        hc_in[0].index_copy_(0, idst_t, c_hcs_init[0].index_select(0, isrc_t))

                    opt_actor.zero_grad(set_to_none=True)
                    if vf_coef > 0.0:
                        opt_critic.zero_grad(set_to_none=True)

                    t_logits, h_out = student.forward_actor_packed(
                        obs_p_act,
                        bs_cpu,
                        h_in if use_cuda else h_in.float(),
                        z_packed=z_p_in,
                        use_bf16=use_cuda,
                    )
                    tm_p = tm_flat.index_select(0, f_idx)
                    tpt_p = tpt_flat.index_select(0, f_idx)
                    kl_type = masked_kl_forward(t_logits, tpt_p, tm_p).mean()

                    at_p = at_flat.index_select(0, f_idx)

                    # Pointer head forward KL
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
                        kl_ptr = masked_kl_forward(p_logits, tpp_flat.index_select(0, f_ptr), p_mask).mean()
                        kl_p_sum += float(kl_ptr.item())
                        n_ptr_mbs += 1

                    # Oracle placement head forward KL
                    kl_cand = torch.zeros((), dtype=torch.float32, device=device)
                    pl_loc = torch.nonzero((at_p >= 3) & (at_p <= 5), as_tuple=False).squeeze(-1)
                    if pl_loc.numel() > 0:
                        f_pl = f_idx.index_select(0, pl_loc)
                        slots = at_p.index_select(0, pl_loc) - 3
                        mids_s = mi_flat.index_select(0, f_pl)
                        cmask = unpack_u64_bits_128(candb_flat.index_select(0, f_pl), bit_masks_64)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                            o_static = student.encode_oracle_static_keys(
                                cand_feats_inf if use_cuda else cand_feats_f32
                            )
                            o_logits = student.oracle_place_logits(
                                h_out.index_select(0, pl_loc),
                                obs_p_act.index_select(0, pl_loc),
                                slots,
                                mids_s,
                                o_static,
                                cand_xy_g,
                            )
                        kl_cand = masked_kl_forward(o_logits, tpc_flat.index_select(0, f_pl), cmask).mean()
                        kl_c_sum += float(kl_cand.item())
                        n_pl_mbs += 1

                    # Optional privileged critic value target (MSE or BCE)
                    if vf_coef > 0.0:
                        raw_v = student.forward_critic_packed(
                            obs_p_priv if use_cuda else obs_p_priv.float(),
                            bs_cpu,
                            hc_in if use_cuda else hc_in.float(),
                            z_packed=z_p_in,
                            use_bf16=use_cuda,
                        )
                        tv_p = tval_flat.index_select(0, f_idx).clamp(0.0, 1.0)
                        if vf_loss_mode == "bce":
                            vf_loss_t = F.binary_cross_entropy_with_logits(raw_v.float(), tv_p)
                        else:
                            vf_loss_t = F.mse_loss(student.value_from_raw(raw_v), tv_p)
                    else:
                        vf_loss_t = torch.zeros((), dtype=torch.float32, device=device)

                    loss = kl_type + ptr_coef * kl_ptr + cand_coef * kl_cand + vf_coef * vf_loss_t
                    if not torch.isfinite(loss):
                        raise FloatingPointError(
                            f"Non-finite loss at upd={upd}: kl_type={kl_type.item()} "
                            f"kl_ptr={kl_ptr.item()} kl_cand={kl_cand.item()} vf={vf_loss_t.item()}"
                        )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(actor_params, float(args.max_grad_norm))
                    opt_actor.step()
                    if vf_coef > 0.0:
                        torch.nn.utils.clip_grad_norm_(critic_params, float(args.max_grad_norm))
                        opt_critic.step()

                    kl_t_sum += float(kl_type.item())
                    vf_sum += float(vf_loss_t.item())
                    n_mb_ran += 1

        inv_mb = 1.0 / max(n_mb_ran, 1)
        kl_t_avg = kl_t_sum * inv_mb
        kl_p_avg = (kl_p_sum / n_ptr_mbs) if n_ptr_mbs > 0 else 0.0
        kl_c_avg = (kl_c_sum / n_pl_mbs) if n_pl_mbs > 0 else 0.0
        vf_avg = vf_sum * inv_mb
        kl_total = kl_t_avg + ptr_coef * kl_p_avg + cand_coef * kl_c_avg
        rec = {
            "update": upd,
            "beta_teacher_mix": round(beta_mix, 4),
            "lr": round(cur_lr, 7),
            "kl_type": kl_t_avg,
            "kl_ptr": kl_p_avg,
            "kl_cand": kl_c_avg,
            "kl_total": kl_total,
            "vf_loss": vf_avg,
            "total_loss": kl_total + vf_coef * vf_avg,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        history.append(rec)

        if upd == 1 or upd % max(1, int(args.log_every)) == 0 or upd == updates:
            print(
                f"[R14-PROBE:{mode} {upd:3d}/{updates}] ({rec['elapsed_s']:5.1f}s) beta={beta_mix:.2f} | "
                f"KL_type={kl_t_avg:.4f} KL_ptr={kl_p_avg:.4f} KL_cand={kl_c_avg:.4f} | "
                f"VF({vf_loss_mode})={vf_avg:.4f}",
                flush=True,
            )

    # ---- Save Standard V5DFAGruPolicy Checkpoint ----
    out_path = Path(args.out) if str(getattr(args, "out", "") or "").strip() else (Path(args.save_dir) / "latest.pt")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    strategy_z_meta = (
        ("mix" if len(teacher_entries) > 1 else teacher_entries[0]["role"])
        if mode == "z_specialist_dagger"
        else teacher_entries[0]["role"]
    )
    extra_meta: Dict[str, Any] = {
        "tag": str(args.tag or f"r14_{mode}"),
        "probe_mode": mode,
        "sim2real": bool(student_sim2real),
        "forbid_farm": bool(forbid_farm),
        "disable_reserve": bool(all_disable_reserve),
        "wait1_only": bool(all_wait1_only),
        "strategy_z": strategy_z_meta,
        "beta_teacher_mix_start": float(args.beta_teacher_mix),
        "beta_teacher_mix_end": float(args.beta_teacher_mix_end),
        "probe_updates": updates,
        "vf_loss_distill": str(args.vf_loss),
    }
    if mode == "asym_dagger":
        extra_meta["teacher_ckpt"] = str(teacher_entries[0]["path"])
    else:
        assert z_probs is not None
        extra_meta["z_teachers"] = {str(e["z_id"]): str(e["path"]) for e in teacher_entries}
        extra_meta["z_weights"] = {
            str(e["z_id"]): round(float(w), 6) for e, w in zip(teacher_entries, z_probs.tolist())
        }

    save_v5_checkpoint(
        str(out_path),
        student,
        opt_actor,
        opt_critic,
        max_teacher_upd + updates,
        total_env_steps,
        sim_hash_val,
        extra=extra_meta,
    )

    summary = {
        "mode": mode,
        "out_ckpt": str(out_path),
        "sim_hash": sim_hash_val,
        "obs_dim": int(student.obs_dim),
        "num_types": int(student.num_types),
        "z_dim": int(student.z_dim),
        "num_envs": N,
        "n_league": n_league_slots,
        "n_bot": n_bot_slots,
        "rollout_steps": T,
        "updates": updates,
        "episodes": {"wins": ep_wins, "draws": ep_draws, "losses": ep_losses},
        "extra": extra_meta,
        "history": history,
    }
    summary_path = out_path.parent / "probe_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[R14-PROBE:{mode} DONE] Saved -> {out_path} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return summary


# =============================================================================
# CLI
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Lightweight Bounded R14 Asymmetric DAgger & z_dim=4 Specialist Probe Harness"
    )
    p.add_argument("--mode", choices=("asym_dagger", "z_specialist_dagger"), required=True)
    p.add_argument("--teacher-ckpt", default="", help="Privileged teacher checkpoint (Mode 1: asym_dagger)")
    p.add_argument("--student-init-ckpt", default="", help="Optional student warm-start checkpoint (else fresh init)")
    p.add_argument(
        "--z-teachers",
        default="",
        help="Specialist mapping for Mode 2: '1=path_s1.pt,2=path_s2.pt,3=path_s3.pt' (z in {0,1,2,3})",
    )
    p.add_argument(
        "--z-weights",
        default="",
        help="Per-episode z weights for Mode 2: '1=0.5,2=0.3,3=0.2', '0.5,0.3,0.2', or 'deploy_minimax'",
    )
    p.add_argument("--save-dir", default="checkpoints_r14_probe", help="Output directory (writes latest.pt)")
    p.add_argument("--out", default="", help="Optional explicit output checkpoint path (overrides <save-dir>/latest.pt)")
    p.add_argument("--tag", default="")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-paths", nargs="+", default=["data/maps/offside.toml"])
    p.add_argument(
        "--opp-mode", "--env-mode", dest="opp_mode", type=int, default=22,
        help="VecOffsideEnv opponent mode (>0 scripted bot e.g. 22=Mixed, 21=GM, 5=ProFarm; 0=external neural P1)",
    )
    p.add_argument("--league-dir", default="", help="Optional directory of frozen V5 opponent checkpoints")
    p.add_argument("--payoff-json", default="", help="Optional payoff JSON for league weights / deploy_minimax z-weights")
    p.add_argument("--league-frac", type=float, default=0.5, help="Fraction of envs vs --league-dir when set")
    p.add_argument("--opp-switch-every", type=int, default=1, help="Resample league opponent every K updates")
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--rollout-steps", type=int, default=64)
    p.add_argument("--frame-skip", type=int, default=6)
    p.add_argument("--max-ticks", type=int, default=20000)
    p.add_argument("--updates", type=int, default=40)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--minibatches", type=int, default=4)
    p.add_argument("--replay-window", type=int, default=1, help="Number of online DAgger rollouts retained in window")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-end", type=float, default=-1.0)
    p.add_argument("--critic-lr", type=float, default=-1.0)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--ptr-coef", type=float, default=0.35)
    p.add_argument("--cand-coef", type=float, default=0.35)
    p.add_argument("--vf-coef", type=float, default=0.50)
    p.add_argument("--vf-loss", choices=("mse", "bce"), default="mse")
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument(
        "--beta-teacher-mix",
        type=float,
        default=0.0,
        help="Initial teacher rollout takeover probability (e.g. 0.5 anneals -> --beta-teacher-mix-end; 0.0 = pure student)",
    )
    p.add_argument("--beta-teacher-mix-end", type=float, default=0.0)
    p.add_argument("--teacher-obs-mode", choices=("auto", "privileged", "sim2real"), default="auto")
    p.add_argument("--teacher-z-mode", choices=("ckpt", "zero", "role"), default="ckpt")
    p.add_argument("--z-dim", type=int, default=4)
    p.add_argument("--forbid-farm", action="store_true")
    p.add_argument("--disable-reserve", action="store_true", default=True)
    p.add_argument("--enable-reserve", action="store_true")
    p.add_argument("--wait1-only", action="store_true")
    p.add_argument("--allow-hash-mismatch", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--log-every", type=int, default=5)
    return p.parse_args(argv)


if __name__ == "__main__":
    run_probe(parse_args())
