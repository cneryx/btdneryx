"""
Production R14 `cand_feats` Map-Summary Extractor & Zero-Init Residual Module (`F-02`).

Implements the exact specification in `docs/r14_cand_map_summary_spec.md`:
  1. Static 48-dim map-geometry summary extractor `build_cand_map_summary(cand_feats)`
     pooling the 17-feature oracle candidate table `(3, K, 17)` or `(M, 3, K, 17)`
     across Dart (`kind=0`), Farm (`kind=1`), and Monkey Ace (`kind=2`) pools into a
     compact, finite, TensorCore-aligned `float32` summary vector (`D_map = 48`).
  2. Zero-initialized residual projection block `CandMapSummaryResidual(nn.Module)`
     with exact `0.00e+00` warm-start output drift at step 0, immediate non-zero
     step-1 gradients into the output projection (and step-2 flow into the bottleneck
     and LayerNorm), static-shape CUDA-Graph safety, BF16/FP32 autocast safety, and
     TorchScript / `torch.compile` friendliness.
  3. Strict-compat warm-start loader `load_cand_map_summary_state_strict_compat(...)`
     and state-dict adapter `adapt_state_dict_for_cand_map_summary(...)` enforcing
     exact `0.00e+00` drift when warm-starting from legacy checkpoints (`map_summary_dim=0`)
     or rotating mixed-PFSP opponent slots in-place.

Design invariants:
  - Pure tensor ops, zero Python loops over `M` or `K`, zero `.item()` calls, zero
    host-device synchronization in forward paths.
  - Zero NaN/Inf outputs even on 0-valid masks, `K < top_k`, `K == 0`, `NaN`/`Inf`
    inputs, or extreme finite values (`±1e30`).
  - Integrates seamlessly with `rl/train_v5.py` optimizer partitioning: naming
    submodules `actor_map_res` / `actor_map_proj` routes to `opt_actor`, and
    `critic_map_res` / `critic_map_proj` routes to `opt_critic` (`_is_critic_param`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# 1. Public Constants & Feature Telemetry Schema
# ---------------------------------------------------------------------------

CAND_MAP_SUMMARY_VERSION: str = "v1"
CAND_MAP_SUMMARY_DIM: int = 48
V5_MAP_SUMMARY_DIM: int = CAND_MAP_SUMMARY_DIM  # Alias matching docs/r14_cand_map_summary_spec.md
CAND_MAP_SUMMARY_NUM_KINDS: int = 3
CAND_MAP_SUMMARY_MIN_FEAT_DIM: int = 17
CAND_MAP_SUMMARY_TOP_K: int = 8
CAND_MAP_SUMMARY_CLAMP: float = 2.0

CAND_MAP_SUMMARY_FEAT_NAMES: List[str] = [
    # Block A: Dart Combat & Track Geometry (kind=0, dims 0..22, 23 dims)
    "dart_valid_frac",
    "dart_cov55_mean",
    "dart_cov55_max",
    "dart_cov55_top8",
    "dart_cov132_mean",
    "dart_cov132_max",
    "dart_cov132_top8",
    "dart_straight_mean",
    "dart_straight_max",
    "dart_straight_top8",
    "dart_bend_mean",
    "dart_bend_max",
    "dart_bend_top8",
    "dart_cov132_high_mean",
    "dart_dist_track_mean",
    "dart_clearance_mean",
    "dart_trip_mean",
    "dart_jugg_mean",
    "dart_smfc_mean",
    "dart_score_ai_mean",
    "dart_score_ai_top8",
    "dart_score_sent_mean",
    "dart_score_sent_top8",
    # Block B: AI / Sent Path Alignment & Topology (kind=0, dims 23..28, 6 dims)
    "path_same_dir_err_mean",
    "path_rev_dir_err_mean",
    "path_same_dir_prox_mean",
    "path_rev_dir_prox_mean",
    "path_score_asym_abs_mean",
    "path_score_asym_signed_mean",
    # Block C: Farm Real Estate & Economy Geometry (kind=1, dims 29..38, 10 dims)
    "farm_valid_frac",
    "farm_total_mean",
    "farm_non_interf_mean",
    "farm_non_interf_top8",
    "farm_pack_mean",
    "farm_pack_max",
    "farm_pack_top8",
    "farm_dist_track_mean",
    "farm_clearance_mean",
    "farm_cov132_mean",
    # Block D: Monkey Ace Flight & Micro Geometry (kind=2, dims 39..47, 9 dims)
    "ace_valid_frac",
    "ace_micro_mean",
    "ace_passive_mean",
    "ace_passive_max",
    "ace_passive_top8",
    "ace_micro_gain_mean",
    "ace_micro_gain_max",
    "ace_micro_gain_top8",
    "ace_cov132_mean",
]

assert len(CAND_MAP_SUMMARY_FEAT_NAMES) == CAND_MAP_SUMMARY_DIM

# Legacy single-linear projection attribute names from docs/r14_cand_map_summary_spec.md
_LEGACY_MAP_PROJ_PREFIXES: Tuple[str, ...] = ("actor_map_proj", "critic_map_proj")


# ---------------------------------------------------------------------------
# 2. Pure-Tensor Masked Pooling & Map-Summary Extractor
# ---------------------------------------------------------------------------


def _masked_pool_stats(
    x: torch.Tensor,
    valid: torch.Tensor,
    top_k: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    NaN/Inf-safe masked `(mean, max, top_k_mean)` over valid candidate slots (`dim=-1`).

    Handles maps with `< top_k` valid slots (e.g. `in_ruins` with 5 Farm spots),
    `K < top_k`, `K == 0`, degenerate 0-valid masks, and extreme/non-finite inputs
    with zero NaNs and zero padding dilution.
    """
    zeros = torch.zeros(x.shape[:-1], dtype=torch.float32, device=x.device)
    k_dim = x.shape[-1]
    if k_dim == 0:
        return zeros, zeros, zeros

    x_safe = torch.nan_to_num(x, nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
    vf = valid.to(dtype=torch.float32)
    cnt = vf.sum(dim=-1).clamp_min(1.0)
    x_masked = torch.where(valid, x_safe, torch.zeros_like(x_safe))
    mean = x_masked.sum(dim=-1) / cnt

    has_any = valid.any(dim=-1)
    neg_sentinel = torch.full_like(x_safe, -1e9)
    x_neg = torch.where(valid, x_safe, neg_sentinel)
    mx = torch.where(has_any, x_neg.max(dim=-1).values, zeros)

    k_eff = top_k if top_k < k_dim else k_dim
    if k_eff <= 0:
        top_mean = zeros
    else:
        top_vals, top_idx = x_neg.topk(k_eff, dim=-1)
        top_valid = valid.gather(-1, top_idx)
        top_denom = top_valid.to(dtype=torch.float32).sum(dim=-1).clamp_min(1.0)
        top_mean = (
            torch.where(top_valid, top_vals, torch.zeros_like(top_vals)).sum(dim=-1)
            / top_denom
        )
    return mean, mx, top_mean


def build_cand_map_summary(
    cand_feats: torch.Tensor,
    top_k: int = 8,
) -> torch.Tensor:
    """
    Pools static oracle candidate features into a compact, finite `float32` map summary.

    Accepted input shapes (float32 / bfloat16 / float16 / float64):
      - Single unbatched map: `(3, K, F)` with `F >= 17` -> returns `(48,)` float32.
      - Batched multi-map:    `(M, 3, K, F)` with `F >= 17` -> returns `(M, 48)` float32.

    17-feature `cand_feats` layout (`crates/btdb-sim/src/placement_oracle.rs`):
      `[0: valid, 1: x_norm, 2: y_norm, 3: role_0, 4: role_1, 5: role_2,
        6: score_ai, 7: score_sent, 8: pct, 9: dist_track, 10: cov55, 11: cov132,
        12: straight, 13: bend, 14: ai_frac, 15: sent_frac, 16: clearance]`

    Pure tensor operations, zero Python loops over `M` or `K`, deterministic across
    CPU/CUDA, TorchScript-compatible, and strictly clamped/finite-guarded.
    """
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    ndim = cand_feats.ndim
    if ndim == 3:
        if cand_feats.shape[0] != 3 or cand_feats.shape[2] < 17:
            raise ValueError("Expected unbatched cand_feats shape (3, K, >=17)")
        unbatched = True
        cf_in = cand_feats.unsqueeze(0)
    elif ndim == 4:
        if cand_feats.shape[1] != 3 or cand_feats.shape[3] < 17:
            raise ValueError("Expected batched cand_feats shape (M, 3, K, >=17)")
        unbatched = False
        cf_in = cand_feats
    else:
        raise ValueError("Expected cand_feats shape (3, K, >=17) or (M, 3, K, >=17)")

    cf_raw = cf_in.detach().to(dtype=torch.float32)
    num_maps = cf_raw.shape[0]
    k_dim = cf_raw.shape[2]

    if num_maps == 0 or k_dim == 0:
        out_empty = torch.zeros(
            (num_maps, 48),
            dtype=torch.float32,
            device=cf_raw.device,
        )
        return out_empty.squeeze(0) if unbatched else out_empty

    # Check finiteness on validity flag BEFORE nan_to_num so NaN/+Inf flags are invalid.
    valid = torch.isfinite(cf_raw[..., 0]) & (cf_raw[..., 0] > 0.5)  # (M, 3, K)
    cf = torch.nan_to_num(cf_raw, nan=0.0, posinf=1e4, neginf=-1e4).clamp(-1e4, 1e4)
    valid_frac = valid.to(dtype=torch.float32).mean(dim=-1)          # (M, 3)

    feats: List[torch.Tensor] = []

    # ---- Block A: Dart Combat & Track Geometry (kind=0, 23 dims) ----
    d = cf[:, 0]
    dv = valid[:, 0]
    feats.append(valid_frac[:, 0])
    for fi in (10, 11, 12, 13):  # cov55, cov132, straight, bend
        m, mx, tm = _masked_pool_stats(d[..., fi], dv, top_k=top_k)
        feats.append(m)
        feats.append(mx)
        feats.append(tm)
    cov132_high = ((d[..., 11] - 0.80) / 0.40).clamp(0.0, 1.0)
    feats.append(_masked_pool_stats(cov132_high, dv, top_k=top_k)[0])
    for fi in (9, 16, 3, 4, 5):  # dist_track, clearance, trip, jugg, smfc
        feats.append(_masked_pool_stats(d[..., fi], dv, top_k=top_k)[0])
    for fi in (6, 7):            # score_ai, score_sent
        m, _, tm = _masked_pool_stats(d[..., fi], dv, top_k=top_k)
        feats.append(m)
        feats.append(tm)

    # ---- Block B: AI / Sent Path Alignment & Topology (kind=0, 6 dims) ----
    same_err = (d[..., 14] - d[..., 15]).abs()
    rev_err = (d[..., 14] + d[..., 15] - 1.0).abs()
    feats.append(_masked_pool_stats(same_err, dv, top_k=top_k)[0])
    feats.append(_masked_pool_stats(rev_err, dv, top_k=top_k)[0])
    feats.append(_masked_pool_stats((1.0 - same_err / 0.25).clamp(0.0, 1.0), dv, top_k=top_k)[0])
    feats.append(_masked_pool_stats((1.0 - rev_err / 0.25).clamp(0.0, 1.0), dv, top_k=top_k)[0])
    feats.append(_masked_pool_stats((d[..., 6] - d[..., 7]).abs(), dv, top_k=top_k)[0])
    feats.append(_masked_pool_stats(d[..., 7] - d[..., 6], dv, top_k=top_k)[0])

    # ---- Block C: Farm Real Estate & Economy Geometry (kind=1, 10 dims) ----
    fm = cf[:, 1]
    fmv = valid[:, 1]
    feats.append(valid_frac[:, 1])
    feats.append(_masked_pool_stats(fm[..., 3], fmv, top_k=top_k)[0])   # farm_total
    m_ni, _, tm_ni = _masked_pool_stats(fm[..., 4], fmv, top_k=top_k)   # non_interference
    feats.append(m_ni)
    feats.append(tm_ni)
    m_pk, mx_pk, tm_pk = _masked_pool_stats(fm[..., 5], fmv, top_k=top_k)  # pack_density
    feats.append(m_pk)
    feats.append(mx_pk)
    feats.append(tm_pk)
    for fi in (9, 16, 11):  # dist_track, clearance, cov132
        feats.append(_masked_pool_stats(fm[..., fi], fmv, top_k=top_k)[0])

    # ---- Block D: Monkey Ace Flight & Micro Geometry (kind=2, 9 dims) ----
    ac = cf[:, 2]
    acv = valid[:, 2]
    feats.append(valid_frac[:, 2])
    feats.append(_masked_pool_stats(ac[..., 3], acv, top_k=top_k)[0])   # ace_micro
    for fi in (4, 5):       # ace_passive, ace_micro_gain
        m, mx, tm = _masked_pool_stats(ac[..., fi], acv, top_k=top_k)
        feats.append(m)
        feats.append(mx)
        feats.append(tm)
    feats.append(_masked_pool_stats(ac[..., 11], acv, top_k=top_k)[0])  # cov132

    out = torch.stack(feats, dim=-1)
    out = torch.nan_to_num(out, nan=0.0, posinf=2.0, neginf=-2.0).clamp(-2.0, 2.0).contiguous()
    return out.squeeze(0) if unbatched else out


# ---------------------------------------------------------------------------
# 3. Zero-Initialized Residual Module (CUDA-Graph / Autocast / TorchScript Safe)
# ---------------------------------------------------------------------------


class CandMapSummaryResidual(nn.Module):
    """
    Zero-initialized map-summary residual block for V5 Actor & Critic trunks.

    Default architecture (`bottleneck_dim=128, use_layernorm=True`):
      `LayerNorm(48) -> Linear(48, 128) -> SiLU -> Linear(128, hidden_dim)`
      with `fc2.weight = 0` and `fc2.bias = 0` (exact `0.00e+00` residual at step 0).

    Optional single-linear spec mode (`bottleneck_dim=None` or `0`, `use_layernorm=False`):
      `Linear(48, hidden_dim)` with `weight = 0` and `bias = 0`
      (exact `48 * hidden_dim + hidden_dim` parameter footprint per trunk).

    Properties:
      - Supports `(48,)`, `(B, 48)`, `(T, B, 48)`, or any `(*, 48)` tensor.
      - Zero `.item()` calls, zero dynamic allocation or shape-dependent control flow
        in `forward` -> 100% CUDA-Graph safe, TorchScript & `torch.compile` friendly.
      - Safe under FP32, pure BF16 (e.g. `pol_inf.to(torch.bfloat16)`), and mixed
        `torch.amp.autocast(..., dtype=torch.bfloat16)`.
      - Step-1 backward pass produces non-zero gradients into `fc2.{weight,bias}`
        (and after step 1 updates `fc2.weight`, step-2 flows into `fc1` and `norm`).
    """

    def __init__(
        self,
        hidden_dim: int = 512,
        in_dim: int = CAND_MAP_SUMMARY_DIM,
        bottleneck_dim: Optional[int] = 128,
        use_layernorm: bool = True,
    ) -> None:
        super().__init__()
        if int(hidden_dim) <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        if int(in_dim) <= 0:
            raise ValueError(f"in_dim must be positive, got {in_dim}")
        if bottleneck_dim is not None and int(bottleneck_dim) < 0:
            raise ValueError(f"bottleneck_dim must be >= 0 or None, got {bottleneck_dim}")

        self.in_dim: int = int(in_dim)
        self.hidden_dim: int = int(hidden_dim)
        self.bottleneck_dim: int = 0 if bottleneck_dim is None else int(bottleneck_dim)
        self.use_layernorm: bool = bool(use_layernorm)

        self.norm: nn.Module = nn.LayerNorm(self.in_dim) if self.use_layernorm else nn.Identity()
        if self.bottleneck_dim > 0:
            self.fc1: Optional[nn.Linear] = nn.Linear(self.in_dim, self.bottleneck_dim)
            self.act: nn.Module = nn.SiLU()
            self.fc2: nn.Linear = nn.Linear(self.bottleneck_dim, self.hidden_dim)
        else:
            self.fc1 = None
            self.act = nn.Identity()
            self.fc2 = nn.Linear(self.in_dim, self.hidden_dim)

        self.reset_zero_init()

    @torch.no_grad()
    def reset_zero_init(self) -> None:
        """
        Resets parameters so the residual output is strictly `0.00e+00` while keeping
        first-layer activations well-conditioned for immediate step-1 output gradients.
        """
        if isinstance(self.norm, nn.LayerNorm):
            nn.init.ones_(self.norm.weight)
            nn.init.zeros_(self.norm.bias)
        if self.fc1 is not None:
            nn.init.orthogonal_(self.fc1.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    @torch.no_grad()
    def zero_output_projection_(self) -> None:
        """Zeros only the final output projection (`fc2.weight` and `fc2.bias`)."""
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(
        self,
        map_summary: torch.Tensor,
        base: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Computes the residual delta (or `base + delta` when `base` is provided).

        Args:
            map_summary: Tensor of shape `(*, in_dim)` (e.g. `(B, 48)` or `(T, B, 48)`).
            base: Optional trunk activation of shape `(*, hidden_dim)` to add the
                residual onto directly.
        """
        x = map_summary.to(dtype=self.fc2.weight.dtype)
        x = self.norm(x)
        if self.fc1 is not None:
            x = self.act(self.fc1(x))
        delta = self.fc2(x)
        if base is not None:
            return base + delta.to(dtype=base.dtype)
        return delta


# ---------------------------------------------------------------------------
# 4. Strict-Compat Warm-Start & Mixed-PFSP Slot Reload Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WarmStartLoadReport:
    """Structured telemetry returned by `load_cand_map_summary_state_strict_compat`."""

    mode: str  # "resume_exact" | "warm_start_legacy"
    loaded_key_count: int
    zero_initialized_modules: Tuple[str, ...]
    preserved_map_summary_modules: Tuple[str, ...]
    missing_keys: Tuple[str, ...]


def _discover_map_summary_submodules(
    module: nn.Module,
    extra_prefixes: Sequence[str] = _LEGACY_MAP_PROJ_PREFIXES,
) -> Dict[str, nn.Module]:
    """
    Finds all `CandMapSummaryResidual` submodules (at any depth, including `module`
    itself under prefix `""`) as well as any legacy `actor_map_proj` / `critic_map_proj`
    linear projections attached to `module`.
    """
    found: Dict[str, nn.Module] = {}
    extra_set = {p.strip(".") for p in extra_prefixes if p}
    for name, submod in module.named_modules():
        if isinstance(submod, CandMapSummaryResidual):
            found[name] = submod
        elif name in extra_set and isinstance(submod, nn.Linear):
            found[name] = submod
    return found


def _module_state_keys(prefix: str, submod: nn.Module) -> List[str]:
    sub_keys = list(submod.state_dict().keys())
    if not prefix:
        return sub_keys
    return [f"{prefix}.{k}" for k in sub_keys]


@torch.no_grad()
def _zero_map_summary_submodule(submod: nn.Module) -> None:
    if isinstance(submod, CandMapSummaryResidual):
        submod.reset_zero_init()
    elif isinstance(submod, nn.Linear):
        nn.init.zeros_(submod.weight)
        if submod.bias is not None:
            nn.init.zeros_(submod.bias)
    else:  # pragma: no cover
        raise TypeError(f"Unsupported map-summary submodule type: {type(submod).__name__}")


def adapt_state_dict_for_cand_map_summary(
    module: nn.Module,
    ckpt_state_dict: Mapping[str, torch.Tensor],
    *,
    extra_map_summary_prefixes: Sequence[str] = _LEGACY_MAP_PROJ_PREFIXES,
) -> Dict[str, torch.Tensor]:
    """
    Returns a new state dict compatible with `module.load_state_dict(..., strict=True)`
    (and in-place PFSP slot reloads `_load_sd_inplace`) by validating all non-map-summary
    keys strictly and inserting exact zero-initialized tensors for any absent
    `CandMapSummaryResidual` (or `actor_map_proj` / `critic_map_proj`) submodules.

    Guarantees:
      - If a legacy checkpoint (`map_summary_dim=0`) is adapted for a model containing
        `CandMapSummaryResidual`, every output projection (`fc2.{weight,bias}`) in the
        returned dict is strictly `0.0`, preserving `0.00e+00` logit & value drift.
      - Any unexpected key, shape mismatch, non-map-summary missing key, or partial
        map-summary state raises `RuntimeError` immediately.
    """
    target_sd = module.state_dict()
    ckpt_keys = set(ckpt_state_dict.keys())
    target_keys = set(target_sd.keys())

    unexpected = sorted(ckpt_keys - target_keys)
    if unexpected:
        raise RuntimeError(
            f"Unexpected key(s) in checkpoint state_dict (strict compat violation): {unexpected}"
        )

    map_submods = _discover_map_summary_submodules(module, extra_prefixes=extra_map_summary_prefixes)
    key_to_submod: Dict[str, str] = {}
    submod_keys_map: Dict[str, List[str]] = {}
    for prefix, submod in map_submods.items():
        skeys = _module_state_keys(prefix, submod)
        submod_keys_map[prefix] = skeys
        for k in skeys:
            key_to_submod[k] = prefix

    missing = sorted(target_keys - ckpt_keys)
    disallowed_missing = [k for k in missing if k not in key_to_submod]
    if disallowed_missing:
        raise RuntimeError(
            f"Missing non-map-summary key(s) in checkpoint state_dict: {disallowed_missing}"
        )

    # Enforce all-or-nothing presence per map-summary submodule (no half-loaded blocks)
    missing_set = set(missing)
    missing_prefixes: List[str] = []
    for prefix, skeys in submod_keys_map.items():
        n_miss = sum(1 for k in skeys if k in missing_set)
        if 0 < n_miss < len(skeys):
            present_k = [k for k in skeys if k not in missing_set]
            absent_k = [k for k in skeys if k in missing_set]
            raise RuntimeError(
                f"Partially missing map-summary submodule '{prefix or '<root>'}': "
                f"present={present_k}, missing={absent_k}"
            )
        if n_miss == len(skeys):
            missing_prefixes.append(prefix)

    # Validate exact shapes for every key present in ckpt_state_dict
    for k, src_t in ckpt_state_dict.items():
        dst_t = target_sd[k]
        if tuple(src_t.shape) != tuple(dst_t.shape):
            raise RuntimeError(
                f"Shape mismatch for key '{k}': checkpoint has {tuple(src_t.shape)}, "
                f"module expects {tuple(dst_t.shape)}"
            )

    out: Dict[str, torch.Tensor] = {k: v for k, v in ckpt_state_dict.items()}
    # Synthesize clean zero-init tensors for each absent map-summary submodule
    for prefix in missing_prefixes:
        submod = map_submods[prefix]
        for local_k, dst_t in submod.state_dict().items():
            full_k = f"{prefix}.{local_k}" if prefix else local_k
            if isinstance(submod, CandMapSummaryResidual):
                if local_k == "norm.weight":
                    out[full_k] = torch.ones_like(dst_t)
                elif local_k == "norm.bias":
                    out[full_k] = torch.zeros_like(dst_t)
                elif local_k == "fc1.weight":
                    w = torch.empty_like(dst_t)
                    nn.init.orthogonal_(w, gain=math.sqrt(2.0))
                    out[full_k] = w
                elif local_k in ("fc1.bias", "fc2.weight", "fc2.bias"):
                    out[full_k] = torch.zeros_like(dst_t)
                else:
                    out[full_k] = torch.zeros_like(dst_t)
            else:
                out[full_k] = torch.zeros_like(dst_t)
    return out


def load_cand_map_summary_state_strict_compat(
    module: nn.Module,
    ckpt_state_dict: Mapping[str, torch.Tensor],
    *,
    extra_map_summary_prefixes: Sequence[str] = _LEGACY_MAP_PROJ_PREFIXES,
    zero_init_missing: bool = True,
) -> WarmStartLoadReport:
    """
    Strict-compatibility warm-start loader for checkpoints into a module containing
    `CandMapSummaryResidual` (or legacy `actor_map_proj` / `critic_map_proj`) blocks.

    Contract (`strict=False` with strict non-map-summary validation):
      1. Every non-map-summary parameter/buffer in `module` MUST exist in
         `ckpt_state_dict` with an exact shape match; any extra/unexpected key or
         shape mismatch raises `RuntimeError`.
      2. Each map-summary submodule must be either 100% present (R14 resume) or
         100% absent (legacy R12/R13 warm-start); partial state raises `RuntimeError`.
      3. Uses `module.load_state_dict(ckpt_state_dict, strict=False)` to load all
         present tensors, then explicitly calls `reset_zero_init()` on every absent
         map-summary submodule (`zero_init_missing=True`).
      4. Explicitly zeroing absent submodules guarantees **exact `0.00e+00` logit &
         value drift at step 0** even when reloading a legacy checkpoint into an
         already-trained PFSP opponent slot whose map-summary weights were non-zero!
    """
    # Step 1 & 2: Run full strict validation first (before mutating module weights).
    target_sd = module.state_dict()
    ckpt_keys = set(ckpt_state_dict.keys())
    target_keys = set(target_sd.keys())

    unexpected = sorted(ckpt_keys - target_keys)
    if unexpected:
        raise RuntimeError(
            f"Unexpected key(s) in checkpoint state_dict (strict compat violation): {unexpected}"
        )

    map_submods = _discover_map_summary_submodules(module, extra_prefixes=extra_map_summary_prefixes)
    key_to_submod: Dict[str, str] = {}
    submod_keys_map: Dict[str, List[str]] = {}
    for prefix, submod in map_submods.items():
        skeys = _module_state_keys(prefix, submod)
        submod_keys_map[prefix] = skeys
        for k in skeys:
            key_to_submod[k] = prefix

    missing = sorted(target_keys - ckpt_keys)
    disallowed_missing = [k for k in missing if k not in key_to_submod]
    if disallowed_missing:
        raise RuntimeError(
            f"Missing non-map-summary key(s) in checkpoint state_dict: {disallowed_missing}"
        )

    missing_set = set(missing)
    zero_init_prefixes: List[str] = []
    preserved_prefixes: List[str] = []
    for prefix, skeys in submod_keys_map.items():
        n_miss = sum(1 for k in skeys if k in missing_set)
        if 0 < n_miss < len(skeys):
            present_k = [k for k in skeys if k not in missing_set]
            absent_k = [k for k in skeys if k in missing_set]
            raise RuntimeError(
                f"Partially missing map-summary submodule '{prefix or '<root>'}': "
                f"present={present_k}, missing={absent_k}"
            )
        if n_miss == len(skeys):
            zero_init_prefixes.append(prefix)
        else:
            preserved_prefixes.append(prefix)

    for k, src_t in ckpt_state_dict.items():
        dst_t = target_sd[k]
        if tuple(src_t.shape) != tuple(dst_t.shape):
            raise RuntimeError(
                f"Shape mismatch for key '{k}': checkpoint has {tuple(src_t.shape)}, "
                f"module expects {tuple(dst_t.shape)}"
            )

    # Step 3: Load all validated checkpoint weights via strict=False.
    incompat = module.load_state_dict(ckpt_state_dict, strict=False)
    if incompat.unexpected_keys:  # pragma: no cover
        raise RuntimeError(f"Unexpected keys after load_state_dict: {incompat.unexpected_keys}")

    # Step 4: Explicitly zero-init absent map-summary submodules to guarantee 0.00e+00 drift
    # even when reusing a previously-trained slot (e.g., mixed-PFSP opponent rotation).
    if zero_init_missing:
        for prefix in zero_init_prefixes:
            _zero_map_summary_submodule(map_submods[prefix])

    mode = "warm_start_legacy" if zero_init_prefixes else "resume_exact"
    return WarmStartLoadReport(
        mode=mode,
        loaded_key_count=len(ckpt_state_dict),
        zero_initialized_modules=tuple(p or "<root>" for p in zero_init_prefixes),
        preserved_map_summary_modules=tuple(p or "<root>" for p in preserved_prefixes),
        missing_keys=tuple(missing),
    )


__all__ = [
    "CAND_MAP_SUMMARY_VERSION",
    "CAND_MAP_SUMMARY_DIM",
    "V5_MAP_SUMMARY_DIM",
    "CAND_MAP_SUMMARY_NUM_KINDS",
    "CAND_MAP_SUMMARY_MIN_FEAT_DIM",
    "CAND_MAP_SUMMARY_TOP_K",
    "CAND_MAP_SUMMARY_CLAMP",
    "CAND_MAP_SUMMARY_FEAT_NAMES",
    "build_cand_map_summary",
    "CandMapSummaryResidual",
    "WarmStartLoadReport",
    "adapt_state_dict_for_cand_map_summary",
    "load_cand_map_summary_state_strict_compat",
]
