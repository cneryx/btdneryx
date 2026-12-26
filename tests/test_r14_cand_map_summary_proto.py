"""
CPU-Only Prototype & Verification Suite for R14 F-02:
Zero-Init GPU `cand_feats` Map-Summary Residual (`D_map = 48`).

Verifies:
  1. `build_cand_map_summary(cand_feats)` across ALL 66 active cached maps in
     `data/oracle_cache/`: exact `(66, 48)` float32 output, zero NaNs/Infs,
     clean `[-2, 2]` value range, zero near-constant features, edge-case safety
     (`in_ruins` 5-farm-spot pool, `K < 8`, 0-valid fallback, BF16 inputs), and
     strong pairwise separation (`bloon_circles` vs `offside`, `battle_park`,
     `battle_river`, `marsh`, `vortex`, `inlets`, `area_52`, and all 2,145 pairs).
  2. Exact `0.00e+00` logit & value parity when warm-starting from the real
     `checkpoints_r12_qre_psro/psro/v5_psro_g1_s2/latest.pt` (`1102`-dim,
     `map_summary_dim=0`) into a `map_summary_dim=48` policy across single-step
     AND packed-sequence actor/critic paths + mixed-PFSP in-place slot reload.
  3. Immediate non-zero gradient flow into `actor_map_proj.{weight,bias}` and
     `critic_map_proj.{weight,bias}` on update 1, clean actor/critic AdamW
     partitioning (`_is_critic_param`), and post-step sensitivity to `map_ids`
     (`bloon_circles` vs `offside` under identical `obs`).

Run (CPU-only):
  CUDA_VISIBLE_DEVICES="" .venv/Scripts/python.exe tests/test_r14_cand_map_summary_proto.py
"""

from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Enforce strict CPU-only execution before importing torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import PackedSequence

import btdb_env
from rl.train_v5 import (
    SPATIAL_FEAT_DIM,
    V5DFAGruPolicy,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_FEAT_DIM,
    _adapt_v5_state_dict,
    _gru_cast_weights,
    _gru_step_fast,
    _is_critic_param,
    _load_sd_inplace,
    _make_adamw_groups,
)

# ---------------------------------------------------------------------------
# 1. Exact Static Map-Summary Extractor (D_map = 48)
# ---------------------------------------------------------------------------

V5_MAP_SUMMARY_DIM: int = 48

MAP_SUMMARY_FEATURE_NAMES: Tuple[str, ...] = (
    # Block A: Dart Combat & Track Geometry (kind=0, 23 dims)
    "dart_valid_frac",
    "dart_cov55_mean", "dart_cov55_max", "dart_cov55_top8",
    "dart_cov132_mean", "dart_cov132_max", "dart_cov132_top8",
    "dart_straight_mean", "dart_straight_max", "dart_straight_top8",
    "dart_bend_mean", "dart_bend_max", "dart_bend_top8",
    "dart_cov132_high_mean",
    "dart_dist_track_mean",
    "dart_clearance_mean",
    "dart_trip_mean",
    "dart_jugg_mean",
    "dart_smfc_mean",
    "dart_score_ai_mean", "dart_score_ai_top8",
    "dart_score_sent_mean", "dart_score_sent_top8",
    # Block B: AI / Sent Path Alignment & Topology (kind=0, 6 dims)
    "path_same_dir_err_mean",
    "path_rev_dir_err_mean",
    "path_same_dir_prox_mean",
    "path_rev_dir_prox_mean",
    "path_score_asym_abs_mean",
    "path_score_asym_signed_mean",
    # Block C: Farm Real Estate & Economy Geometry (kind=1, 10 dims)
    "farm_valid_frac",
    "farm_total_mean",
    "farm_non_interf_mean", "farm_non_interf_top8",
    "farm_pack_mean", "farm_pack_max", "farm_pack_top8",
    "farm_dist_track_mean",
    "farm_clearance_mean",
    "farm_cov132_mean",
    # Block D: Monkey Ace Flight & Micro Geometry (kind=2, 9 dims)
    "ace_valid_frac",
    "ace_micro_mean",
    "ace_passive_mean", "ace_passive_max", "ace_passive_top8",
    "ace_micro_gain_mean", "ace_micro_gain_max", "ace_micro_gain_top8",
    "ace_cov132_mean",
)
assert len(MAP_SUMMARY_FEATURE_NAMES) == V5_MAP_SUMMARY_DIM


def _masked_pool_stats(
    x: torch.Tensor,      # (M, K) float32
    valid: torch.Tensor,  # (M, K) bool
    top_k: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    NaN-safe masked `(mean, max, top_k_mean)` over valid candidate slots.
    Handles maps with `< top_k` valid slots (e.g. `in_ruins` with 5 Farm spots),
    `K < top_k`, and degenerate 0-valid inputs without NaNs or padding dilution.
    """
    vf = valid.float()
    cnt = vf.sum(dim=-1).clamp_min(1.0)
    mean = (x * vf).sum(dim=-1) / cnt

    has_any = valid.any(dim=-1)
    x_neg = x.masked_fill(~valid, -1e9)
    mx = torch.where(has_any, x_neg.max(dim=-1).values, torch.zeros_like(mean))

    k_eff = min(int(top_k), int(x.shape[-1]))
    top_vals, top_idx = x_neg.topk(k_eff, dim=-1)
    top_valid = valid.gather(-1, top_idx)
    top_denom = top_valid.float().sum(dim=-1).clamp_min(1.0)
    top_mean = torch.where(top_valid, top_vals, torch.zeros_like(top_vals)).sum(dim=-1) / top_denom
    return mean, mx, top_mean


@torch.no_grad()
def build_cand_map_summary(cand_feats: torch.Tensor, top_k: int = 8) -> torch.Tensor:
    """
    Pools static GPU oracle candidate features `cand_feats (M, 3, K, 17)` into a compact,
    finite `(M, 48)` float32 map-geometry summary capturing loop/crossing coverage,
    AI-vs-Sent path alignment (resolving `obs[801]` `same_paths` aliasing), unsaturating
    Farm real-estate capacity (resolving `obs[800]` saturation), and Ace micro geometry.

    17-feature `cand_feats` layout (`crates/btdb-sim/src/placement_oracle.rs`):
      [0: valid, 1: x_norm, 2: y_norm, 3: role_0, 4: role_1, 5: role_2,
       6: score_ai, 7: score_sent, 8: pct, 9: dist_track, 10: cov55, 11: cov132,
       12: straight, 13: bend, 14: ai_frac, 15: sent_frac, 16: clearance]
    """
    if cand_feats.ndim != 4 or cand_feats.shape[1] != 3 or cand_feats.shape[3] < 17:
        raise ValueError(f"Expected cand_feats shape (M, 3, K, >=17), got {tuple(cand_feats.shape)}")

    cf = cand_feats.float()
    valid = cf[..., 0] > 0.5                     # (M, 3, K)
    valid_frac = valid.float().mean(dim=-1)      # (M, 3)

    feats: List[torch.Tensor] = []

    # ---- Block A: Dart Combat & Track Geometry (kind=0, 23 dims) ----
    d, dv = cf[:, 0], valid[:, 0]
    feats.append(valid_frac[:, 0])
    for fi in (10, 11, 12, 13):  # cov55, cov132, straight, bend
        m, mx, tm = _masked_pool_stats(d[..., fi], dv, top_k=top_k)
        feats.extend((m, mx, tm))
    feats.append(_masked_pool_stats(((d[..., 11] - 0.80) / 0.40).clamp(0.0, 1.0), dv, top_k=top_k)[0])
    for fi in (9, 16, 3, 4, 5):  # dist_track, clearance, trip, jugg, smfc
        feats.append(_masked_pool_stats(d[..., fi], dv, top_k=top_k)[0])
    for fi in (6, 7):            # score_ai, score_sent
        m, _, tm = _masked_pool_stats(d[..., fi], dv, top_k=top_k)
        feats.extend((m, tm))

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
    fm, fmv = cf[:, 1], valid[:, 1]
    feats.append(valid_frac[:, 1])
    feats.append(_masked_pool_stats(fm[..., 3], fmv, top_k=top_k)[0])   # farm_total
    m_ni, _, tm_ni = _masked_pool_stats(fm[..., 4], fmv, top_k=top_k)   # non_interference
    feats.extend((m_ni, tm_ni))
    m_pk, mx_pk, tm_pk = _masked_pool_stats(fm[..., 5], fmv, top_k=top_k)  # pack_density
    feats.extend((m_pk, mx_pk, tm_pk))
    for fi in (9, 16, 11):  # dist_track, clearance, cov132
        feats.append(_masked_pool_stats(fm[..., fi], fmv, top_k=top_k)[0])

    # ---- Block D: Monkey Ace Flight & Micro Geometry (kind=2, 9 dims) ----
    ac, acv = cf[:, 2], valid[:, 2]
    feats.append(valid_frac[:, 2])
    feats.append(_masked_pool_stats(ac[..., 3], acv, top_k=top_k)[0])   # ace_micro
    for fi in (4, 5):       # ace_passive, ace_micro_gain
        m, mx, tm = _masked_pool_stats(ac[..., fi], acv, top_k=top_k)
        feats.extend((m, mx, tm))
    feats.append(_masked_pool_stats(ac[..., 11], acv, top_k=top_k)[0])  # cov132

    out = torch.stack(feats, dim=-1).contiguous()
    assert out.shape == (cf.shape[0], V5_MAP_SUMMARY_DIM)
    return out


# ---------------------------------------------------------------------------
# 2. Zero-Init Residual Injection Prototype (mirrors exact train_v5.py patch)
# ---------------------------------------------------------------------------


class V5DFAGruPolicyProto(V5DFAGruPolicy):
    """
    Standalone prototype of `V5DFAGruPolicy` with optional zero-init `map_summary_dim`.
    Default `map_summary_dim=0` is 100% backwards-compatible (creates no extra parameters).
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
    ):
        self.map_summary_dim = int(map_summary_dim)
        super().__init__(
            obs_dim=obs_dim,
            num_types=num_types,
            spatial_arch=spatial_arch,
            z_dim=z_dim,
            hidden=hidden,
            gru_dim=gru_dim,
            ptr_dim=ptr_dim,
            oracle_feat_dim=oracle_feat_dim,
            spatial_feat_dim=spatial_feat_dim,
            has_ep_locked_feature=has_ep_locked_feature,
        )
        if self.map_summary_dim > 0:
            self.actor_map_proj: Optional[nn.Linear] = nn.Linear(self.map_summary_dim, self.hidden)
            self.critic_map_proj: Optional[nn.Linear] = nn.Linear(self.map_summary_dim, self.hidden)
            nn.init.zeros_(self.actor_map_proj.weight)
            nn.init.zeros_(self.actor_map_proj.bias)
            nn.init.zeros_(self.critic_map_proj.weight)
            nn.init.zeros_(self.critic_map_proj.bias)
        else:
            self.actor_map_proj = None
            self.critic_map_proj = None

    def forward_actor_step(
        self,
        obs: torch.Tensor,
        h: torch.Tensor,
        z: Optional[torch.Tensor] = None,
        map_summary: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.enc(self._concat_z(obs, z))
        if self.actor_map_proj is not None and map_summary is not None:
            x = x + self.actor_map_proj(map_summary.to(dtype=x.dtype))
        h_out = _gru_step_fast(self.gru, x, h.squeeze(0))
        return self.actor_type(h_out), h_out, h_out.unsqueeze(0)

    def forward_critic_step(
        self,
        obs_priv: torch.Tensor,
        hc: torch.Tensor,
        z: Optional[torch.Tensor] = None,
        map_summary: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        xc = self.critic_enc(self._concat_z(obs_priv, z))
        if self.critic_map_proj is not None and map_summary is not None:
            xc = xc + self.critic_map_proj(map_summary.to(dtype=xc.dtype))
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
        map_summary_packed: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        inp = self._concat_z(obs_packed, z_packed)
        if use_bf16 and obs_packed.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                x = self.enc(inp)
                if self.actor_map_proj is not None and map_summary_packed is not None:
                    x = x + self.actor_map_proj(map_summary_packed.to(dtype=x.dtype))
            if x.dtype != torch.bfloat16:
                x = x.to(torch.bfloat16)
            w_bf = _gru_cast_weights(self.gru, torch.bfloat16)
            h_out, _ = torch._VF.gru(
                x, batch_sizes_cpu, h_init.to(torch.bfloat16), w_bf,
                self.gru.bias, self.gru.num_layers, self.gru.dropout,
                self.training, self.gru.bidirectional,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                type_logits = self.actor_type(h_out)
            return type_logits, h_out
        x = self.enc(inp)
        if self.actor_map_proj is not None and map_summary_packed is not None:
            x = x + self.actor_map_proj(map_summary_packed.to(dtype=x.dtype))
        packed_out, _ = self.gru(PackedSequence(x, batch_sizes_cpu, None, None), h_init)
        h_out = packed_out.data
        return self.actor_type(h_out), h_out

    def forward_critic_packed(
        self,
        obs_priv_packed: torch.Tensor,
        batch_sizes_cpu: torch.Tensor,
        hc_init: torch.Tensor,
        z_packed: Optional[torch.Tensor] = None,
        use_bf16: bool = False,
        map_summary_packed: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        inp = self._concat_z(obs_priv_packed, z_packed)
        if use_bf16 and obs_priv_packed.is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                xc = self.critic_enc(inp)
                if self.critic_map_proj is not None and map_summary_packed is not None:
                    xc = xc + self.critic_map_proj(map_summary_packed.to(dtype=xc.dtype))
            if xc.dtype != torch.bfloat16:
                xc = xc.to(torch.bfloat16)
            wc_bf = _gru_cast_weights(self.critic_gru, torch.bfloat16)
            hc_out, _ = torch._VF.gru(
                xc, batch_sizes_cpu, hc_init.to(torch.bfloat16), wc_bf,
                self.critic_gru.bias, self.critic_gru.num_layers, self.critic_gru.dropout,
                self.training, self.critic_gru.bidirectional,
            )
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return self.critic_head(hc_out).squeeze(-1)
        xc = self.critic_enc(inp)
        if self.critic_map_proj is not None and map_summary_packed is not None:
            xc = xc + self.critic_map_proj(map_summary_packed.to(dtype=xc.dtype))
        packed_out, _ = self.critic_gru(PackedSequence(xc, batch_sizes_cpu, None, None), hc_init)
        return self.critic_head(packed_out.data).squeeze(-1)


def adapt_v5_state_dict_with_map_summary(
    sd: Dict[str, torch.Tensor],
    target_obs_dim: int = V5_OBS_DIM,
    z_dim: int = 4,
    allow_drop_ep_locked: bool = False,
    target_map_summary_dim: int = 0,
) -> Dict[str, torch.Tensor]:
    """
    Extends `_adapt_v5_state_dict` to zero-initialize missing `actor_map_proj` &
    `critic_map_proj` weights/biases when warm-starting a `map_summary_dim=0`
    checkpoint into a `map_summary_dim > 0` model (or PFSP opponent slot).
    """
    out = _adapt_v5_state_dict(
        sd,
        target_obs_dim=target_obs_dim,
        z_dim=z_dim,
        allow_drop_ep_locked=allow_drop_ep_locked,
    )
    d_map = int(target_map_summary_dim)
    if d_map <= 0:
        return out
    enc_w = out["enc.0.weight"]
    hidden = int(enc_w.shape[0])
    dt, dev = enc_w.dtype, enc_w.device
    for prefix in ("actor_map_proj", "critic_map_proj"):
        wk = f"{prefix}.weight"
        bk = f"{prefix}.bias"
        if wk in out:
            if tuple(out[wk].shape) != (hidden, d_map):
                raise ValueError(
                    f"Incompatible {wk} shape {tuple(out[wk].shape)} != ({hidden}, {d_map})"
                )
        else:
            out[wk] = torch.zeros((hidden, d_map), dtype=dt, device=dev)
        if bk in out:
            if tuple(out[bk].shape) != (hidden,):
                raise ValueError(
                    f"Incompatible {bk} shape {tuple(out[bk].shape)} != ({hidden},)"
                )
        else:
            out[bk] = torch.zeros((hidden,), dtype=dt, device=dev)
    return out


# ---------------------------------------------------------------------------
# 3. Helper: Load All 66 Active Cached Maps from `data/oracle_cache/`
# ---------------------------------------------------------------------------


def load_all_66_cached_maps() -> Tuple[List[str], torch.Tensor, torch.Tensor]:
    active_offside_hash = btdb_env.sim_hash(
        str(ROOT / "data"), [str(ROOT / "data" / "maps" / "offside.toml")]
    )[:12]
    cache_glob = str(ROOT / "data" / "oracle_cache" / "*_k128_f17_v2.json")
    by_slug: Dict[str, dict] = {}
    for fp in sorted(glob.glob(cache_glob)):
        with open(fp, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        slug = str(d["map_slug"])
        if slug == "offside" and str(d["sim_hash_12"]) != active_offside_hash:
            continue
        by_slug[slug] = d
    slugs = sorted(by_slug.keys())
    cf = torch.tensor(
        np.stack([by_slug[s]["cand_feats"] for s in slugs], axis=0),
        dtype=torch.float32,
    )
    cxy = torch.tensor(
        np.stack([by_slug[s]["cand_xy"] for s in slugs], axis=0),
        dtype=torch.float32,
    )
    return slugs, cf, cxy


# ---------------------------------------------------------------------------
# 4. Verification Tests
# ---------------------------------------------------------------------------


def test_1_all_66_maps_summary_and_discriminability() -> Tuple[List[str], torch.Tensor, torch.Tensor, torch.Tensor]:
    print("[TEST 1] Loading all 66 active cached maps from data/oracle_cache/ ...")
    slugs, cf, cxy = load_all_66_cached_maps()
    assert len(slugs) == 66, f"Expected 66 cached maps, got {len(slugs)}"
    assert cf.shape == (66, 3, 128, 17), f"Unexpected cand_feats shape: {tuple(cf.shape)}"
    assert torch.isfinite(cf).all(), "Non-finite entries in cached cand_feats"

    summaries = build_cand_map_summary(cf)
    assert summaries.shape == (66, V5_MAP_SUMMARY_DIM)
    assert summaries.dtype == torch.float32
    assert torch.isfinite(summaries).all(), "Non-finite entries in build_cand_map_summary output"

    s_min = float(summaries.min().item())
    s_max = float(summaries.max().item())
    assert -2.0 <= s_min and s_max <= 2.0, f"Summary out of [-2, 2]: [{s_min}, {s_max}]"

    # Zero dead/near-constant features across all 66 maps
    stds = summaries.std(dim=0)
    min_std = float(stds.min().item())
    assert min_std >= 0.03, f"Found near-constant feature with std={min_std:.5f}"

    # Verify edge-case robustness: BF16 input (strict <0.008 sim2real parity), single map (M=1), small K (<8), 0-valid map
    summaries_bf16 = build_cand_map_summary(cf.to(torch.bfloat16))
    assert summaries_bf16.dtype == torch.float32 and torch.isfinite(summaries_bf16).all()
    bf16_max_diff = float((summaries_bf16 - summaries).abs().max().item())
    assert bf16_max_diff < 0.008, f"BF16 vs FP32 map summary drift too large: {bf16_max_diff:.5f}"

    s_single = build_cand_map_summary(cf[0:1])
    assert torch.allclose(s_single[0], summaries[0], atol=1e-6)

    s_small_k = build_cand_map_summary(cf[:2, :, :4, :])
    assert s_small_k.shape == (2, V5_MAP_SUMMARY_DIM) and torch.isfinite(s_small_k).all()

    s_empty = build_cand_map_summary(torch.zeros((2, 3, 128, 17), dtype=torch.float32))
    assert s_empty.shape == (2, V5_MAP_SUMMARY_DIM) and torch.isfinite(s_empty).all()
    assert float(s_empty.abs().max().item()) == 0.0

    # Specifically verify tiny-farm-pool map `in_ruins` (only 5 valid Farm spots < top_k=8)
    in_ruins_i = slugs.index("in_ruins")
    assert torch.isfinite(summaries[in_ruins_i]).all()
    farm_valid_idx = MAP_SUMMARY_FEATURE_NAMES.index("farm_valid_frac")
    assert abs(float(summaries[in_ruins_i, farm_valid_idx].item()) - (5.0 / 128.0)) < 1e-5

    # Pairwise separation across ALL 66 maps (2,145 pairs)
    dist_mat = torch.cdist(summaries, summaries)
    dist_off = dist_mat + torch.eye(len(slugs)) * 1e9
    min_idx = int(torch.argmin(dist_off).item())
    r_min, c_min = min_idx // len(slugs), min_idx % len(slugs)
    min_pair_l2 = float(dist_off[r_min, c_min].item())
    assert min_pair_l2 > 0.50, (
        f"Closest map pair too close: {slugs[r_min]} <-> {slugs[c_min]} L2={min_pair_l2:.4f}"
    )

    # Core benchmark map separation checks
    bc = slugs.index("bloon_circles")
    targets = ["offside", "battle_park", "battle_river", "marsh", "vortex", "inlets", "area_52"]
    print(f"  OK: 66 maps -> shape={tuple(summaries.shape)}, range=[{s_min:.4f}, {s_max:.4f}], min_feat_std={min_std:.4f}")
    print(f"  OK: min pairwise L2 across all 2,145 map pairs = {min_pair_l2:.4f} ({slugs[r_min]} <-> {slugs[c_min]})")
    for t in targets:
        ti = slugs.index(t)
        d_val = float(dist_mat[bc, ti].item())
        assert d_val > 1.25, f"bloon_circles <-> {t} separation too small: L2={d_val:.4f}"
        print(f"  OK: bloon_circles <-> {t:14s}: L2 = {d_val:.4f}")

    # Verify F-02 physical invariants:
    # 1) bloon_circles has far higher cov132 loop coverage than offside
    cov132_top8_i = MAP_SUMMARY_FEATURE_NAMES.index("dart_cov132_top8")
    cov132_high_i = MAP_SUMMARY_FEATURE_NAMES.index("dart_cov132_high_mean")
    off = slugs.index("offside")
    assert summaries[bc, cov132_top8_i] > summaries[off, cov132_top8_i] + 0.5
    assert summaries[bc, cov132_high_i] > summaries[off, cov132_high_i] + 0.25
    # 2) Path-aliasing resolution: offside (reversed) vs bloon_circles (same-dir) vs marsh (split)
    same_p_i = MAP_SUMMARY_FEATURE_NAMES.index("path_same_dir_prox_mean")
    rev_p_i = MAP_SUMMARY_FEATURE_NAMES.index("path_rev_dir_prox_mean")
    marsh = slugs.index("marsh")
    assert summaries[bc, same_p_i] > 0.95 and summaries[bc, rev_p_i] < 0.20
    assert summaries[off, rev_p_i] > 0.95 and summaries[off, same_p_i] < 0.35
    assert summaries[marsh, rev_p_i] < 0.45
    # 3) Unsaturating farm_valid_frac (obs[800] saturates at 1.0 on offside, battle_park, bloon_circles)
    bp = slugs.index("battle_park")
    br = slugs.index("battle_river")
    assert (
        summaries[br, farm_valid_idx]
        < summaries[bp, farm_valid_idx]
        < summaries[bc, farm_valid_idx]
        < summaries[off, farm_valid_idx]
    )
    print("  OK: F-02 physical invariants (loop cov132, same/rev/split path disambiguation, unsaturating farm_valid_frac) verified!")
    return slugs, cf, cxy, summaries


def test_2_warm_start_exact_zero_drift_and_step1_grads(
    slugs: List[str],
    cf: torch.Tensor,
    cxy: torch.Tensor,
    summaries: torch.Tensor,
) -> None:
    ckpt_path = ROOT / "checkpoints_r12_qre_psro" / "psro" / "v5_psro_g1_s2" / "latest.pt"
    assert ckpt_path.exists(), f"Missing real checkpoint: {ckpt_path}"
    print(f"[TEST 2] Warm-starting from real checkpoint: {ckpt_path.relative_to(ROOT)} ...")

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd_orig = ckpt["model"]
    obs_dim = int(ckpt["obs_dim"])
    num_types = int(ckpt["num_types"])
    z_dim = int(ckpt["z_dim"])
    hidden = int(ckpt["hidden"])
    gru_dim = int(ckpt["gru_dim"])
    ptr_dim = int(ckpt["ptr_dim"])
    oracle_feat_dim = int(ckpt["oracle_feat_dim"])

    # Baseline unmodified V5DFAGruPolicy (map_summary_dim=0)
    base_model = V5DFAGruPolicy(
        obs_dim=obs_dim,
        num_types=num_types,
        spatial_arch="oracle_ptr",
        z_dim=z_dim,
        hidden=hidden,
        gru_dim=gru_dim,
        ptr_dim=ptr_dim,
        oracle_feat_dim=oracle_feat_dim,
    ).eval()
    base_model.load_state_dict(sd_orig, strict=True)

    # Default backwards-compatible prototype (map_summary_dim=0)
    proto_off = V5DFAGruPolicyProto(
        obs_dim=obs_dim,
        num_types=num_types,
        spatial_arch="oracle_ptr",
        z_dim=z_dim,
        hidden=hidden,
        gru_dim=gru_dim,
        ptr_dim=ptr_dim,
        oracle_feat_dim=oracle_feat_dim,
        map_summary_dim=0,
    ).eval()
    proto_off.load_state_dict(sd_orig, strict=True)
    assert proto_off.actor_map_proj is None and proto_off.critic_map_proj is None

    # Zero-init residual prototype (map_summary_dim=48) warm-started from 1102-dim ckpt
    proto_on = V5DFAGruPolicyProto(
        obs_dim=obs_dim,
        num_types=num_types,
        spatial_arch="oracle_ptr",
        z_dim=z_dim,
        hidden=hidden,
        gru_dim=gru_dim,
        ptr_dim=ptr_dim,
        oracle_feat_dim=oracle_feat_dim,
        map_summary_dim=V5_MAP_SUMMARY_DIM,
    ).eval()
    sd_adapted = adapt_v5_state_dict_with_map_summary(
        sd_orig,
        target_obs_dim=obs_dim,
        z_dim=z_dim,
        target_map_summary_dim=V5_MAP_SUMMARY_DIM,
    )
    proto_on.load_state_dict(sd_adapted, strict=True)
    assert proto_on.actor_map_proj is not None and proto_on.critic_map_proj is not None
    assert float(proto_on.actor_map_proj.weight.abs().max().item()) == 0.0
    assert float(proto_on.actor_map_proj.bias.abs().max().item()) == 0.0
    assert float(proto_on.critic_map_proj.weight.abs().max().item()) == 0.0
    assert float(proto_on.critic_map_proj.bias.abs().max().item()) == 0.0

    # Build deterministic multi-map batch covering bloon_circles, offside, battle_park, battle_river, marsh, vortex, inlets, area_52
    torch.manual_seed(2026)
    test_slugs = ["bloon_circles", "offside", "battle_park", "battle_river", "marsh", "vortex", "inlets", "area_52"]
    map_ids = torch.tensor([slugs.index(s) for s in test_slugs], dtype=torch.long)
    B = len(test_slugs)
    obs_act = torch.randn((B, obs_dim), dtype=torch.float32) * 0.5
    obs_priv = torch.randn((B, obs_dim), dtype=torch.float32) * 0.5
    z = torch.randn((B, z_dim), dtype=torch.float32) * 0.25
    h0 = torch.randn((1, B, gru_dim), dtype=torch.float32) * 0.1
    hc0 = torch.randn((1, B, gru_dim), dtype=torch.float32) * 0.1
    ms_batch = summaries.index_select(0, map_ids)  # (B, 48)

    # --- 2a. Single-step exact 0.00e+00 parity ---
    with torch.no_grad():
        tl_base, ho_base, hn_base = base_model.forward_actor_step(obs_act, h0, z=z)
        rv_base, hcn_base = base_model.forward_critic_step(obs_priv, hc0, z=z)
        ok_base = base_model.encode_oracle_static_keys(cf)
        slots = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], dtype=torch.long)
        verbs = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long)
        pl_base = base_model.oracle_place_logits(ho_base, obs_act, slots, map_ids, ok_base, cxy)
        ptr_base = base_model.tower_ptr_logits(ho_base, obs_act, verbs)

        tl_on, ho_on, hn_on = proto_on.forward_actor_step(obs_act, h0, z=z, map_summary=ms_batch)
        rv_on, hcn_on = proto_on.forward_critic_step(obs_priv, hc0, z=z, map_summary=ms_batch)
        ok_on = proto_on.encode_oracle_static_keys(cf)
        pl_on = proto_on.oracle_place_logits(ho_on, obs_act, slots, map_ids, ok_on, cxy)
        ptr_on = proto_on.tower_ptr_logits(ho_on, obs_act, verbs)

    drift_tl = float((tl_on - tl_base).abs().max().item())
    drift_ho = float((ho_on - ho_base).abs().max().item())
    drift_hn = float((hn_on - hn_base).abs().max().item())
    drift_rv = float((rv_on - rv_base).abs().max().item())
    drift_hcn = float((hcn_on - hcn_base).abs().max().item())
    drift_pl = float((pl_on - pl_base).abs().max().item())
    drift_ptr = float((ptr_on - ptr_base).abs().max().item())
    max_step_drift = max(drift_tl, drift_ho, drift_hn, drift_rv, drift_hcn, drift_pl, drift_ptr)
    assert max_step_drift == 0.0, f"Expected exact 0.00e+00 single-step drift, got {max_step_drift:.3e}"
    print(f"  OK: Single-step warm-start max abs drift = {max_step_drift:.2e} (logits={drift_tl:.2e}, val={drift_rv:.2e}, place={drift_pl:.2e}, ptr={drift_ptr:.2e})")

    # --- 2b. PackedSequence exact 0.00e+00 parity ---
    T_seq = 4
    N_tok = T_seq * B
    bs_cpu = torch.full((T_seq,), B, dtype=torch.long)
    obs_act_p = torch.randn((N_tok, obs_dim), dtype=torch.float32) * 0.5
    obs_priv_p = torch.randn((N_tok, obs_dim), dtype=torch.float32) * 0.5
    z_p = torch.randn((N_tok, z_dim), dtype=torch.float32) * 0.25
    mi_p = map_ids.repeat(T_seq)
    ms_p = summaries.index_select(0, mi_p)

    with torch.no_grad():
        tl_p_base, ho_p_base = base_model.forward_actor_packed(obs_act_p, bs_cpu, h0, z_packed=z_p, use_bf16=False)
        rv_p_base = base_model.forward_critic_packed(obs_priv_p, bs_cpu, hc0, z_packed=z_p, use_bf16=False)
        tl_p_on, ho_p_on = proto_on.forward_actor_packed(
            obs_act_p, bs_cpu, h0, z_packed=z_p, use_bf16=False, map_summary_packed=ms_p
        )
        rv_p_on = proto_on.forward_critic_packed(
            obs_priv_p, bs_cpu, hc0, z_packed=z_p, use_bf16=False, map_summary_packed=ms_p
        )

    drift_p_tl = float((tl_p_on - tl_p_base).abs().max().item())
    drift_p_ho = float((ho_p_on - ho_p_base).abs().max().item())
    drift_p_rv = float((rv_p_on - rv_p_base).abs().max().item())
    max_packed_drift = max(drift_p_tl, drift_p_ho, drift_p_rv)
    assert max_packed_drift == 0.0, f"Expected exact 0.00e+00 packed drift, got {max_packed_drift:.3e}"
    print(f"  OK: PackedSequence warm-start max abs drift = {max_packed_drift:.2e} (logits={drift_p_tl:.2e}, val={drift_p_rv:.2e})")

    # --- 2c. Optimizer partitioning & Step-1 non-zero gradient flow ---
    assert not _is_critic_param("actor_map_proj.weight") and not _is_critic_param("actor_map_proj.bias")
    assert _is_critic_param("critic_map_proj.weight") and _is_critic_param("critic_map_proj.bias")

    proto_on.train()
    actor_groups, actor_params = _make_adamw_groups(proto_on, select_critic=False, lr=3e-4, weight_decay=1e-4)
    critic_groups, critic_params = _make_adamw_groups(proto_on, select_critic=True, lr=5e-4, weight_decay=1e-4)
    actor_param_ids = {id(p) for p in actor_params}
    critic_param_ids = {id(p) for p in critic_params}
    assert id(proto_on.actor_map_proj.weight) in actor_param_ids
    assert id(proto_on.actor_map_proj.bias) in actor_param_ids
    assert id(proto_on.critic_map_proj.weight) in critic_param_ids
    assert id(proto_on.critic_map_proj.bias) in critic_param_ids
    assert actor_param_ids.isdisjoint(critic_param_ids)

    opt_actor = torch.optim.AdamW(actor_groups, eps=1e-5)
    opt_critic = torch.optim.AdamW(critic_groups, eps=1e-5)
    opt_actor.zero_grad(set_to_none=True)
    opt_critic.zero_grad(set_to_none=True)

    tl_tr, _ = proto_on.forward_actor_packed(
        obs_act_p, bs_cpu, h0, z_packed=z_p, use_bf16=False, map_summary_packed=ms_p
    )
    rv_tr = proto_on.forward_critic_packed(
        obs_priv_p, bs_cpu, hc0, z_packed=z_p, use_bf16=False, map_summary_packed=ms_p
    )
    # Realistic PPO-like actor + BCE critic loss
    actions = torch.randint(0, num_types, (N_tok,))
    adv = torch.randn((N_tok,))
    lp = F.log_softmax(tl_tr.float(), dim=-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    actor_loss = -(adv * lp).mean()
    returns = torch.rand((N_tok,))
    vf_loss = F.binary_cross_entropy_with_logits(rv_tr.float(), returns)
    (actor_loss + 0.5 * vf_loss).backward()

    g_aw = proto_on.actor_map_proj.weight.grad
    g_ab = proto_on.actor_map_proj.bias.grad
    g_cw = proto_on.critic_map_proj.weight.grad
    g_cb = proto_on.critic_map_proj.bias.grad
    for gname, g in (("actor_map_proj.weight", g_aw), ("actor_map_proj.bias", g_ab),
                     ("critic_map_proj.weight", g_cw), ("critic_map_proj.bias", g_cb)):
        assert g is not None and torch.isfinite(g).all(), f"Invalid grad for {gname}"
        gnorm = float(g.norm().item())
        assert gnorm > 0.0, f"Zero gradient on step 1 for {gname}!"

    print(
        f"  OK: Step-1 gradient norms -> "
        f"actor_map_proj(W={g_aw.norm().item():.4e}, b={g_ab.norm().item():.4e}), "
        f"critic_map_proj(W={g_cw.norm().item():.4e}, b={g_cb.norm().item():.4e})"
    )

    opt_actor.step()
    opt_critic.step()

    # Verify post-step map-geometry sensitivity under IDENTICAL obs (bloon_circles vs offside)
    proto_on.eval()
    obs_same = obs_act[0:2].clone()
    obs_same[1].copy_(obs_same[0])
    h_same = torch.zeros((1, 2, gru_dim), dtype=torch.float32)
    pair_ids = torch.tensor([slugs.index("bloon_circles"), slugs.index("offside")], dtype=torch.long)
    ms_pair = summaries.index_select(0, pair_ids)
    with torch.no_grad():
        tl_pair, _, _ = proto_on.forward_actor_step(obs_same, h_same, map_summary=ms_pair)
        rv_pair, _ = proto_on.forward_critic_step(obs_same, h_same, map_summary=ms_pair)
    diff_tl_maps = float((tl_pair[0] - tl_pair[1]).abs().max().item())
    diff_rv_maps = float((rv_pair[0] - rv_pair[1]).abs().max().item())
    assert diff_tl_maps > 0.0 and diff_rv_maps > 0.0, (
        f"Post-step model did not differentiate bloon_circles vs offside: "
        f"diff_tl={diff_tl_maps:.3e}, diff_rv={diff_rv_maps:.3e}"
    )
    print(
        f"  OK: Post-step-1 bloon_circles vs offside sensitivity (identical obs): "
        f"max|d_logits|={diff_tl_maps:.4e}, |d_val|={diff_rv_maps:.4e}"
    )

    # --- 2d. Mixed-PFSP in-place slot reload safety ---
    # Loading a legacy map_summary_dim=0 adapted sd into proto_on (which now has non-zero map_proj weights)
    # MUST zero out actor_map_proj & critic_map_proj and restore exact 0.00e+00 parity!
    _load_sd_inplace(proto_on, sd_adapted)
    with torch.no_grad():
        tl_reloaded, _, _ = proto_on.forward_actor_step(obs_act, h0, z=z, map_summary=ms_batch)
        rv_reloaded, _ = proto_on.forward_critic_step(obs_priv, hc0, z=z, map_summary=ms_batch)
    reload_drift = max(
        float((tl_reloaded - tl_base).abs().max().item()),
        float((rv_reloaded - rv_base).abs().max().item()),
    )
    assert reload_drift == 0.0, f"Mixed-PFSP in-place reload left stale drift: {reload_drift:.3e}"
    print(f"  OK: Mixed-PFSP in-place slot reload drift = {reload_drift:.2e}")


def main() -> None:
    # Strictly CPU-only: never probe or initialize CUDA driver; assert all tensors stay on CPU.
    slugs, cf, cxy, summaries = test_1_all_66_maps_summary_and_discriminability()
    assert cf.device.type == "cpu" and summaries.device.type == "cpu"
    test_2_warm_start_exact_zero_drift_and_step1_grads(slugs, cf, cxy, summaries)
    print("\nALL R14 F-02 CAND_FEATS MAP-SUMMARY PROTOTYPE TESTS PASSED (100% CPU)!")


if __name__ == "__main__":
    main()
