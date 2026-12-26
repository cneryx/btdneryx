"""
CPU-only unit & integration test suite for `rl/cand_map_summary.py`.

Compatible with `unittest`, standalone execution, and `pytest` (zero external test deps).

Covers:
  1. Exported constants & exact 48-feature schema parity with prototype.
  2. `build_cand_map_summary`: shape, dtype, determinism, batched `(M, 3, K, F)` ==
     unbatched `(3, K, F)` parity to `<= 1e-6`, BF16/FP16/FP64 inputs, invalid-shape
     rejection.
  3. Edge cases & numerical safety: zero-valid masks, `K < top_k`, `K == 0`, `M == 0`,
     NaN / ±Inf in invalid slots (zero contamination), NaN / ±Inf in validity flag,
     NaN / ±Inf / ±1e30 extreme values in valid slots (bounded & finite).
  4. `CandMapSummaryResidual`: exact `0.00e+00` step-0 output across `(48,)`, `(B, 48)`,
     `(T, B, 48)` shapes; MLP mode (`LayerNorm -> Linear(48, 128) -> SiLU -> Linear(128, H)`)
     and spec linear mode (`Linear(48, H)`); FP32, pure BF16, mixed dtypes, and CPU
     `torch.autocast(..., dtype=torch.bfloat16)` safety; TorchScript compilation parity.
  5. Step-1 & Step-2 gradient flow: proves zero-init on `fc2` does NOT kill step-1
     gradients into `fc2.{weight,bias}` and step-2 flows non-zero gradients into
     `fc1.{weight,bias}` and `norm.{weight,bias}` (both standalone and attached to a
     dummy GRU policy).
  6. `load_cand_map_summary_state_strict_compat` & `adapt_state_dict_for_cand_map_summary`:
     exact `0.00e+00` warm-start drift from legacy checkpoints (dummy GRU & real R12
     checkpoint if present), mixed-PFSP in-place slot reload re-zeroing, R14 resume
     preservation, and strict rejection of unexpected / missing / partial / mismatched keys.
  7. Full 66-map verification across ALL cached maps in
     `data/oracle_cache/*_k128_f17_v2.json` (read-only): finiteness, bounds, feature spread,
     BF16 parity, strong `bloon_circles` separation, F-02 physical invariants, and exact
     parity with `tests/test_r14_cand_map_summary_proto.py`.

Run (strictly CPU-only):
  $env:CUDA_VISIBLE_DEVICES=""; .\\.venv\\Scripts\\python.exe -m unittest tests/test_cand_map_summary.py -v
"""

from __future__ import annotations

import glob
import json
import os
import sys
import unittest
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

from rl.cand_map_summary import (
    CAND_MAP_SUMMARY_CLAMP,
    CAND_MAP_SUMMARY_DIM,
    CAND_MAP_SUMMARY_FEAT_NAMES,
    CAND_MAP_SUMMARY_VERSION,
    V5_MAP_SUMMARY_DIM,
    CandMapSummaryResidual,
    WarmStartLoadReport,
    adapt_state_dict_for_cand_map_summary,
    build_cand_map_summary,
    load_cand_map_summary_state_strict_compat,
)


# ---------------------------------------------------------------------------
# Helpers & Dummy GRU Policy Fixtures
# ---------------------------------------------------------------------------


def _make_synthetic_cand_feats(
    num_maps: int = 5,
    k: int = 128,
    feat_dim: int = 17,
    seed: int = 1234,
) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    cf = torch.rand((num_maps, 3, k, feat_dim), generator=g, dtype=torch.float32)
    cf[..., 3:8] *= 2.0
    cf[..., 10:12] *= 1.8
    valid_mask = torch.rand((num_maps, 3, k), generator=g) > 0.25
    # Ensure map 0 has fewer than 8 valid farm spots to exercise partial top-k
    valid_mask[0, 1, :] = False
    valid_mask[0, 1, :5] = True
    cf[..., 0] = valid_mask.float()
    return cf


class _DummyLegacyGruPolicy(nn.Module):
    """Minimal legacy actor/critic GRU trunk without map-summary residuals."""

    def __init__(self, obs_dim: int = 64, hidden: int = 128, gru_dim: int = 96, num_types: int = 16):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.gru = nn.GRU(hidden, gru_dim, batch_first=False)
        self.actor_type = nn.Linear(gru_dim, num_types)

        self.critic_enc = nn.Sequential(nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.critic_gru = nn.GRU(hidden, gru_dim, batch_first=False)
        self.critic_head = nn.Sequential(nn.Linear(gru_dim, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(
        self,
        obs: torch.Tensor,
        h: torch.Tensor,
        hc: torch.Tensor,
        map_summary: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        is_2d = obs.ndim == 2
        inp = obs.unsqueeze(0) if is_2d else obs
        x = self.enc(inp)
        xc = self.critic_enc(inp)
        ho, hn = self.gru(x, h)
        hco, hcn = self.critic_gru(xc, hc)
        logits = self.actor_type(ho)
        val = self.critic_head(hco).squeeze(-1)
        if is_2d:
            logits = logits.squeeze(0)
            val = val.squeeze(0)
        return logits, val, hn, hcn


class _DummyR14GruPolicy(_DummyLegacyGruPolicy):
    """Same GRU policy augmented with zero-initialized `CandMapSummaryResidual` blocks."""

    def __init__(
        self,
        obs_dim: int = 64,
        hidden: int = 128,
        gru_dim: int = 96,
        num_types: int = 16,
        bottleneck_dim: Optional[int] = 128,
        use_layernorm: bool = True,
    ):
        super().__init__(obs_dim=obs_dim, hidden=hidden, gru_dim=gru_dim, num_types=num_types)
        self.actor_map_res = CandMapSummaryResidual(
            hidden_dim=hidden,
            in_dim=CAND_MAP_SUMMARY_DIM,
            bottleneck_dim=bottleneck_dim,
            use_layernorm=use_layernorm,
        )
        self.critic_map_res = CandMapSummaryResidual(
            hidden_dim=hidden,
            in_dim=CAND_MAP_SUMMARY_DIM,
            bottleneck_dim=bottleneck_dim,
            use_layernorm=use_layernorm,
        )

    def forward(
        self,
        obs: torch.Tensor,
        h: torch.Tensor,
        hc: torch.Tensor,
        map_summary: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        is_2d = obs.ndim == 2
        inp = obs.unsqueeze(0) if is_2d else obs
        x = self.enc(inp)
        xc = self.critic_enc(inp)
        if map_summary is not None:
            ms = map_summary.unsqueeze(0) if is_2d else map_summary
            x = self.actor_map_res(ms, base=x)
            xc = self.critic_map_res(ms, base=xc)
        ho, hn = self.gru(x, h)
        hco, hcn = self.critic_gru(xc, hc)
        logits = self.actor_type(ho)
        val = self.critic_head(hco).squeeze(-1)
        if is_2d:
            logits = logits.squeeze(0)
            val = val.squeeze(0)
        return logits, val, hn, hcn


def _load_all_66_active_cached_maps() -> Tuple[List[str], torch.Tensor]:
    import btdb_env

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
    return slugs, cf


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------


class TestCandMapSummary(unittest.TestCase):
    def test_01_exports_and_feature_names_schema(self) -> None:
        self.assertIsInstance(CAND_MAP_SUMMARY_VERSION, str)
        self.assertTrue(len(CAND_MAP_SUMMARY_VERSION) > 0)
        self.assertEqual(CAND_MAP_SUMMARY_DIM, 48)
        self.assertEqual(V5_MAP_SUMMARY_DIM, 48)
        self.assertIsInstance(CAND_MAP_SUMMARY_FEAT_NAMES, list)
        self.assertEqual(len(CAND_MAP_SUMMARY_FEAT_NAMES), 48)
        self.assertEqual(len(set(CAND_MAP_SUMMARY_FEAT_NAMES)), 48)
        self.assertTrue(all(isinstance(n, str) and len(n) > 0 for n in CAND_MAP_SUMMARY_FEAT_NAMES))

        from tests.test_r14_cand_map_summary_proto import MAP_SUMMARY_FEATURE_NAMES

        self.assertEqual(tuple(CAND_MAP_SUMMARY_FEAT_NAMES), MAP_SUMMARY_FEATURE_NAMES)

    def test_02_build_summary_shapes_dtypes_determinism_and_unbatched_parity(self) -> None:
        cf = _make_synthetic_cand_feats(num_maps=6, k=128, feat_dim=17, seed=42)

        batched_a = build_cand_map_summary(cf)
        batched_b = build_cand_map_summary(cf)
        self.assertEqual(batched_a.device.type, "cpu")
        self.assertEqual(tuple(batched_a.shape), (6, CAND_MAP_SUMMARY_DIM))
        self.assertEqual(batched_a.dtype, torch.float32)
        self.assertTrue(batched_a.is_contiguous())
        self.assertTrue(bool(torch.isfinite(batched_a).all().item()))
        self.assertTrue(bool(torch.equal(batched_a, batched_b)))

        # Unbatched (3, K, F) -> (48,) matches batched (M, 3, K, F) -> (M, 48) within <= 1e-6
        for i in range(cf.shape[0]):
            single = build_cand_map_summary(cf[i])
            self.assertEqual(tuple(single.shape), (CAND_MAP_SUMMARY_DIM,))
            self.assertEqual(single.dtype, torch.float32)
            self.assertTrue(single.is_contiguous())
            max_diff = float((single - batched_a[i]).abs().max().item())
            self.assertLessEqual(max_diff, 1e-6, f"Map {i} unbatched vs batched diff={max_diff:.3e}")

        # BF16, FP16, FP64 input dtypes all output float32 finite tensors
        for dt in (torch.bfloat16, torch.float16, torch.float64):
            out_dt = build_cand_map_summary(cf.to(dt))
            self.assertEqual(tuple(out_dt.shape), (6, CAND_MAP_SUMMARY_DIM))
            self.assertEqual(out_dt.dtype, torch.float32)
            self.assertTrue(bool(torch.isfinite(out_dt).all().item()))
            if dt == torch.float64:
                self.assertLess(float((out_dt - batched_a).abs().max().item()), 1e-6)
            elif dt == torch.bfloat16:
                self.assertLess(float((out_dt - batched_a).abs().max().item()), 0.02)

        # Extra feature columns F > 17 are tolerated cleanly (first 17 used)
        cf_extra = torch.cat([cf, torch.randn((6, 3, 128, 3))], dim=-1)
        self.assertTrue(bool(torch.equal(build_cand_map_summary(cf_extra), batched_a)))

        # Invalid shapes & invalid top_k raise ValueError
        for bad_shape in ((128, 17), (4, 128, 17), (2, 4, 128, 17), (2, 3, 128, 16)):
            with self.assertRaises(ValueError):
                build_cand_map_summary(torch.zeros(bad_shape))
        with self.assertRaises(ValueError):
            build_cand_map_summary(cf, top_k=0)

    def test_03_build_summary_zero_valid_nan_inf_and_extreme_value_safety(self) -> None:
        # 1. All-zero / 0-valid masks (batched & unbatched) -> exact all-zero finite output
        z_batch = build_cand_map_summary(torch.zeros((3, 3, 128, 17), dtype=torch.float32))
        self.assertEqual(tuple(z_batch.shape), (3, CAND_MAP_SUMMARY_DIM))
        self.assertTrue(bool(torch.isfinite(z_batch).all().item()))
        self.assertEqual(float(z_batch.abs().max().item()), 0.0)

        z_single = build_cand_map_summary(torch.zeros((3, 128, 17), dtype=torch.float32))
        self.assertEqual(tuple(z_single.shape), (CAND_MAP_SUMMARY_DIM,))
        self.assertTrue(bool(torch.isfinite(z_single).all().item()))
        self.assertEqual(float(z_single.abs().max().item()), 0.0)

        # 2. K < top_k, K == 0, M == 0
        cf_small = _make_synthetic_cand_feats(num_maps=2, k=3, seed=7)
        out_small = build_cand_map_summary(cf_small, top_k=8)
        self.assertEqual(tuple(out_small.shape), (2, CAND_MAP_SUMMARY_DIM))
        self.assertTrue(bool(torch.isfinite(out_small).all().item()))

        out_k0 = build_cand_map_summary(torch.zeros((2, 3, 0, 17)))
        self.assertEqual(tuple(out_k0.shape), (2, CAND_MAP_SUMMARY_DIM))
        self.assertEqual(float(out_k0.abs().max().item()), 0.0)

        out_k0_single = build_cand_map_summary(torch.zeros((3, 0, 17)))
        self.assertEqual(tuple(out_k0_single.shape), (CAND_MAP_SUMMARY_DIM,))
        self.assertEqual(float(out_k0_single.abs().max().item()), 0.0)

        out_m0 = build_cand_map_summary(torch.zeros((0, 3, 128, 17)))
        self.assertEqual(tuple(out_m0.shape), (0, CAND_MAP_SUMMARY_DIM))

        # 3. NaN / +Inf / -Inf in INVALID slots must NOT contaminate valid statistics
        cf_clean = _make_synthetic_cand_feats(num_maps=2, k=32, seed=99)
        ref = build_cand_map_summary(cf_clean)

        cf_poisoned_invalid = cf_clean.clone()
        inv_mask = cf_poisoned_invalid[..., 0] <= 0.5
        self.assertTrue(bool(inv_mask.any().item()))
        cf_poisoned_invalid[..., 1:][inv_mask] = float("nan")
        cf_poisoned_invalid[..., 6][inv_mask] = float("inf")
        cf_poisoned_invalid[..., 11][inv_mask] = float("-inf")
        out_poisoned_invalid = build_cand_map_summary(cf_poisoned_invalid)
        self.assertTrue(bool(torch.isfinite(out_poisoned_invalid).all().item()))
        self.assertTrue(bool(torch.equal(out_poisoned_invalid, ref)))

        # 4. NaN / +Inf / -Inf in validity flag itself -> treated as invalid, zero NaNs
        cf_bad_flag = cf_clean.clone()
        cf_bad_flag[0, 0, 0, 0] = float("nan")
        cf_bad_flag[0, 0, 1, 0] = float("inf")
        cf_bad_flag[0, 0, 2, 0] = float("-inf")
        out_bad_flag = build_cand_map_summary(cf_bad_flag)
        self.assertTrue(bool(torch.isfinite(out_bad_flag).all().item()))

        # 5. NaN / ±Inf / ±1e30 in VALID feature slots -> finite & bounded in [-2, 2]
        cf_extreme = torch.ones((2, 3, 16, 17), dtype=torch.float32)
        cf_extreme[0, :, :, 1:] = 1e30
        cf_extreme[1, :, :, 1:] = -1e30
        cf_extreme[0, 0, 0, 10] = float("nan")
        cf_extreme[0, 0, 1, 11] = float("inf")
        cf_extreme[1, 1, 2, 5] = float("-inf")
        cf_extreme[0, 0, 3, 14] = float("inf")
        cf_extreme[0, 0, 3, 15] = float("inf")
        out_extreme = build_cand_map_summary(cf_extreme)
        self.assertTrue(bool(torch.isfinite(out_extreme).all().item()))
        self.assertGreaterEqual(float(out_extreme.min().item()), -CAND_MAP_SUMMARY_CLAMP)
        self.assertLessEqual(float(out_extreme.max().item()), CAND_MAP_SUMMARY_CLAMP)

    def test_04_residual_zero_init_shapes_dtypes_autocast_and_torchscript(self) -> None:
        torch.manual_seed(77)
        hidden = 512
        configs = [
            (128, True),    # Default LayerNorm(48)->Linear(48,128)->SiLU->Linear(128,H)
            (None, False),  # Spec linear Linear(48,H) zero-init mode
        ]
        for bottleneck_dim, use_layernorm in configs:
            with self.subTest(bottleneck_dim=bottleneck_dim, use_layernorm=use_layernorm):
                mod = CandMapSummaryResidual(
                    hidden_dim=hidden,
                    in_dim=CAND_MAP_SUMMARY_DIM,
                    bottleneck_dim=bottleneck_dim,
                    use_layernorm=use_layernorm,
                )

                if bottleneck_dim is None and not use_layernorm:
                    self.assertEqual(sum(p.numel() for p in mod.parameters()), 48 * hidden + hidden)

                # Exact zero output at step 0 for (48,), (B, 48), and (T, B, 48)
                for shape in ((48,), (8, 48), (4, 8, 48)):
                    ms = torch.randn(shape, dtype=torch.float32)
                    base = torch.randn(shape[:-1] + (hidden,), dtype=torch.float32)
                    delta = mod(ms)
                    combined = mod(ms, base=base)
                    self.assertEqual(tuple(delta.shape), tuple(base.shape))
                    self.assertEqual(float(delta.abs().max().item()), 0.0)
                    self.assertEqual(float((combined - base).abs().max().item()), 0.0)

                # Mixed input dtypes (FP32 weights + BF16 input)
                ms_bf16 = torch.randn((4, 8, 48), dtype=torch.bfloat16)
                out_mixed = mod(ms_bf16)
                self.assertEqual(tuple(out_mixed.shape), (4, 8, hidden))
                self.assertEqual(float(out_mixed.abs().max().item()), 0.0)

                # CPU BF16 autocast safety (exact 0.00e+00 drift at step 0)
                ms_fp32 = torch.randn((4, 8, 48), dtype=torch.float32)
                base_bf16 = torch.randn((4, 8, hidden), dtype=torch.bfloat16)
                with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                    out_ac = mod(ms_fp32, base=base_bf16)
                self.assertEqual(out_ac.dtype, torch.bfloat16)
                self.assertEqual(float((out_ac - base_bf16).abs().max().item()), 0.0)

                # Pure BF16 weights (mirrors `pol_inf.to(torch.bfloat16)`) with FP32 map_summary
                mod_bf16 = CandMapSummaryResidual(
                    hidden_dim=hidden,
                    in_dim=CAND_MAP_SUMMARY_DIM,
                    bottleneck_dim=bottleneck_dim,
                    use_layernorm=use_layernorm,
                ).to(torch.bfloat16)
                out_pure_bf16 = mod_bf16(ms_fp32, base=base_bf16)
                self.assertEqual(out_pure_bf16.dtype, torch.bfloat16)
                self.assertEqual(float((out_pure_bf16 - base_bf16).abs().max().item()), 0.0)

                # TorchScript compilation & parity check
                scripted = torch.jit.script(mod)
                out_script = scripted(ms_fp32, base_bf16.float())
                self.assertEqual(float((out_script - base_bf16.float()).abs().max().item()), 0.0)

                # torch.export static-graph check (proves zero dynamic control flow / host sync)
                exported = torch.export.export(mod.eval(), (ms_fp32, base_bf16.float()))
                out_exp = exported.module()(ms_fp32, base_bf16.float())
                self.assertEqual(float((out_exp - base_bf16.float()).abs().max().item()), 0.0)

    def test_05_build_summary_torchscript_parity(self) -> None:
        cf = _make_synthetic_cand_feats(num_maps=4, k=32, seed=101)
        eager = build_cand_map_summary(cf)
        scripted_fn = torch.jit.script(build_cand_map_summary)
        ts_batch = scripted_fn(cf)
        ts_single = scripted_fn(cf[0])
        self.assertTrue(bool(torch.allclose(ts_batch, eager, atol=1e-6)))
        self.assertTrue(bool(torch.allclose(ts_single, eager[0], atol=1e-6)))

    def test_06_residual_step1_and_step2_gradient_flow(self) -> None:
        """
        Proves zero-init does NOT kill gradients:
          - Step 1: non-zero gradients into `fc2.weight` and `fc2.bias` (output linear).
          - Step 2 (after step 1 updates `fc2.weight`): non-zero gradients flow into
            `fc1.weight`, `fc1.bias`, `norm.weight`, and `norm.bias` (layer 1 & norm).
        """
        torch.manual_seed(2026)
        mod = CandMapSummaryResidual(
            hidden_dim=256,
            in_dim=CAND_MAP_SUMMARY_DIM,
            bottleneck_dim=128,
            use_layernorm=True,
        )
        opt = torch.optim.AdamW(mod.parameters(), lr=1e-2)

        ms = torch.randn((3, 8, CAND_MAP_SUMMARY_DIM), dtype=torch.float32)
        base = torch.randn((3, 8, 256), dtype=torch.float32)
        target = torch.randn((3, 8, 256), dtype=torch.float32)

        # --- Step 1 ---
        opt.zero_grad(set_to_none=True)
        out1 = mod(ms, base=base)
        self.assertEqual(float((out1 - base).abs().max().item()), 0.0)
        F.mse_loss(out1, target).backward()

        self.assertIsNotNone(mod.fc2.weight.grad)
        self.assertIsNotNone(mod.fc2.bias.grad)
        self.assertGreater(float(mod.fc2.weight.grad.norm().item()), 0.0)
        self.assertGreater(float(mod.fc2.bias.grad.norm().item()), 0.0)
        self.assertTrue(bool(torch.isfinite(mod.fc2.weight.grad).all().item()))
        self.assertTrue(bool(torch.isfinite(mod.fc2.bias.grad).all().item()))
        # On step 1, fc2.weight == 0 so upstream layer-1 grad is mathematically 0
        self.assertIsNotNone(mod.fc1)
        self.assertIsNotNone(mod.fc1.weight.grad)
        self.assertEqual(float(mod.fc1.weight.grad.abs().max().item()), 0.0)

        opt.step()
        self.assertGreater(float(mod.fc2.weight.norm().item()), 0.0)

        # --- Step 2 ---
        opt.zero_grad(set_to_none=True)
        out2 = mod(ms, base=base)
        self.assertGreater(float((out2 - base).abs().max().item()), 0.0)
        F.mse_loss(out2, target).backward()

        self.assertGreater(float(mod.fc1.weight.grad.norm().item()), 0.0)
        self.assertGreater(float(mod.fc1.bias.grad.norm().item()), 0.0)
        self.assertIsInstance(mod.norm, nn.LayerNorm)
        self.assertGreater(float(mod.norm.weight.grad.norm().item()), 0.0)
        self.assertGreater(float(mod.norm.bias.grad.norm().item()), 0.0)
        self.assertGreater(float(mod.fc2.weight.grad.norm().item()), 0.0)
        self.assertGreater(float(mod.fc2.bias.grad.norm().item()), 0.0)

        # Spec linear mode gets immediate step-1 non-zero gradients
        lin_mod = CandMapSummaryResidual(
            hidden_dim=256,
            in_dim=CAND_MAP_SUMMARY_DIM,
            bottleneck_dim=None,
            use_layernorm=False,
        )
        F.mse_loss(lin_mod(ms, base=base), target).backward()
        self.assertGreater(float(lin_mod.fc2.weight.grad.norm().item()), 0.0)
        self.assertGreater(float(lin_mod.fc2.bias.grad.norm().item()), 0.0)

    def test_07_warm_start_exact_zero_drift_pfsp_reload_and_strict_checks(self) -> None:
        torch.manual_seed(31415)
        legacy = _DummyLegacyGruPolicy(obs_dim=64, hidden=128, gru_dim=96, num_types=16).eval()
        legacy_sd = {k: v.clone() for k, v in legacy.state_dict().items()}

        r14 = _DummyR14GruPolicy(obs_dim=64, hidden=128, gru_dim=96, num_types=16).eval()
        report = load_cand_map_summary_state_strict_compat(r14, legacy_sd)
        self.assertIsInstance(report, WarmStartLoadReport)
        self.assertEqual(report.mode, "warm_start_legacy")
        self.assertEqual(set(report.zero_initialized_modules), {"actor_map_res", "critic_map_res"})
        self.assertEqual(report.preserved_map_summary_modules, ())

        # Test both single-step (B, 48) and sequence (T, B, 48) exact 0.00e+00 drift
        B, T = 6, 4
        obs_2d = torch.randn((B, 64))
        ms_2d = torch.randn((B, CAND_MAP_SUMMARY_DIM))
        obs_3d = torch.randn((T, B, 64))
        ms_3d = torch.randn((T, B, CAND_MAP_SUMMARY_DIM))
        h0 = torch.randn((1, B, 96)) * 0.1
        hc0 = torch.randn((1, B, 96)) * 0.1

        with torch.no_grad():
            l0, v0, hn0, hcn0 = legacy(obs_2d, h0, hc0)
            l1, v1, hn1, hcn1 = r14(obs_2d, h0, hc0, map_summary=ms_2d)
            self.assertEqual(
                max(
                    float((l1 - l0).abs().max().item()),
                    float((v1 - v0).abs().max().item()),
                    float((hn1 - hn0).abs().max().item()),
                    float((hcn1 - hcn0).abs().max().item()),
                ),
                0.0,
            )

            sl0, sv0, shn0, shcn0 = legacy(obs_3d, h0, hc0)
            sl1, sv1, shn1, shcn1 = r14(obs_3d, h0, hc0, map_summary=ms_3d)
            self.assertEqual(
                max(
                    float((sl1 - sl0).abs().max().item()),
                    float((sv1 - sv0).abs().max().item()),
                    float((shn1 - shn0).abs().max().item()),
                    float((shcn1 - shcn0).abs().max().item()),
                ),
                0.0,
            )

        # Train 2 steps so BOTH fc2 (step 1) and fc1/norm (step 2) learn non-zero weights
        r14.train()
        opt = torch.optim.AdamW(r14.parameters(), lr=3e-3)
        actions = torch.randint(0, 16, (T, B))
        returns = torch.rand((T, B))
        for step in (1, 2):
            opt.zero_grad(set_to_none=True)
            sl, sv, _, _ = r14(obs_3d, h0, hc0, map_summary=ms_3d)
            loss = (
                F.cross_entropy(sl.reshape(-1, 16), actions.reshape(-1))
                + F.binary_cross_entropy_with_logits(sv, returns)
            )
            loss.backward()
            self.assertGreater(float(r14.actor_map_res.fc2.weight.grad.norm().item()), 0.0)
            self.assertGreater(float(r14.critic_map_res.fc2.weight.grad.norm().item()), 0.0)
            if step == 2:
                self.assertGreater(float(r14.actor_map_res.fc1.weight.grad.norm().item()), 0.0)
                self.assertGreater(float(r14.critic_map_res.fc1.weight.grad.norm().item()), 0.0)
            opt.step()

        trained_r14_sd = {k: v.clone() for k, v in r14.state_dict().items()}

        # Mixed-PFSP in-place reload: loading legacy_sd into ALREADY-TRAINED r14 MUST re-zero
        # actor_map_res & critic_map_res and restore exact 0.00e+00 parity with legacy
        r14.eval()
        reload_report = load_cand_map_summary_state_strict_compat(r14, legacy_sd)
        self.assertEqual(reload_report.mode, "warm_start_legacy")
        with torch.no_grad():
            l_re, v_re, _, _ = r14(obs_2d, h0, hc0, map_summary=ms_2d)
            self.assertEqual(float((l_re - l0).abs().max().item()), 0.0)
            self.assertEqual(float((v_re - v0).abs().max().item()), 0.0)

        # Exact R14 resume preserves trained map-summary weights
        resume_report = load_cand_map_summary_state_strict_compat(r14, trained_r14_sd)
        self.assertEqual(resume_report.mode, "resume_exact")
        self.assertEqual(set(resume_report.preserved_map_summary_modules), {"actor_map_res", "critic_map_res"})
        self.assertEqual(resume_report.zero_initialized_modules, ())

        # `adapt_state_dict_for_cand_map_summary` produces a strict=True-loadable state dict
        adapted = adapt_state_dict_for_cand_map_summary(r14, legacy_sd)
        r14.load_state_dict(adapted, strict=True)
        with torch.no_grad():
            l_ad, v_ad, _, _ = r14(obs_2d, h0, hc0, map_summary=ms_2d)
            self.assertEqual(float((l_ad - l0).abs().max().item()), 0.0)
            self.assertEqual(float((v_ad - v0).abs().max().item()), 0.0)

        # Strict validation error checks
        bad_unexpected = dict(legacy_sd)
        bad_unexpected["bogus.weight"] = torch.zeros(1)
        with self.assertRaisesRegex(RuntimeError, "Unexpected"):
            load_cand_map_summary_state_strict_compat(r14, bad_unexpected)

        bad_missing = {k: v for k, v in legacy_sd.items() if k != "actor_type.weight"}
        with self.assertRaisesRegex(RuntimeError, "Missing non-map-summary"):
            load_cand_map_summary_state_strict_compat(r14, bad_missing)

        bad_partial = dict(trained_r14_sd)
        del bad_partial["actor_map_res.fc2.weight"]
        with self.assertRaisesRegex(RuntimeError, "Partially missing"):
            load_cand_map_summary_state_strict_compat(r14, bad_partial)

        bad_shape = dict(legacy_sd)
        bad_shape["actor_type.bias"] = torch.zeros(999)
        with self.assertRaisesRegex(RuntimeError, "Shape mismatch"):
            load_cand_map_summary_state_strict_compat(r14, bad_shape)

        # Standalone CandMapSummaryResidual warm-start from empty dict
        standalone = CandMapSummaryResidual(hidden_dim=64)
        with torch.no_grad():
            standalone.fc2.weight.fill_(1.0)
            standalone.fc2.bias.fill_(1.0)
        st_rep = load_cand_map_summary_state_strict_compat(standalone, {})
        self.assertEqual(st_rep.mode, "warm_start_legacy")
        self.assertEqual(st_rep.zero_initialized_modules, ("<root>",))
        self.assertEqual(float(standalone(torch.randn((2, 48))).abs().max().item()), 0.0)

        # Legacy linear-spec prefix support (`actor_map_proj` / `critic_map_proj`)
        class _LinearSpecGru(_DummyLegacyGruPolicy):
            def __init__(self):
                super().__init__(obs_dim=64, hidden=128, gru_dim=96, num_types=16)
                self.actor_map_proj = nn.Linear(CAND_MAP_SUMMARY_DIM, 128)
                self.critic_map_proj = nn.Linear(CAND_MAP_SUMMARY_DIM, 128)

        lin_pol = _LinearSpecGru().eval()
        lin_rep = load_cand_map_summary_state_strict_compat(lin_pol, legacy_sd)
        self.assertEqual(lin_rep.mode, "warm_start_legacy")
        self.assertEqual(set(lin_rep.zero_initialized_modules), {"actor_map_proj", "critic_map_proj"})
        self.assertEqual(float(lin_pol.actor_map_proj.weight.abs().max().item()), 0.0)
        self.assertEqual(float(lin_pol.critic_map_proj.weight.abs().max().item()), 0.0)

    def test_08_real_r12_checkpoint_warm_start_exact_zero_drift_and_param_routing(self) -> None:
        ckpt_path = ROOT / "checkpoints_r12_qre_psro" / "psro" / "v5_psro_g1_s2" / "latest.pt"
        if not ckpt_path.exists():
            self.skipTest(f"Optional checkpoint not present: {ckpt_path}")

        from rl.train_v5 import V5DFAGruPolicy, _is_critic_param

        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd_orig = ckpt["model"]

        class _V5WithCandMapRes(V5DFAGruPolicy):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.actor_map_res = CandMapSummaryResidual(hidden_dim=self.hidden)
                self.critic_map_res = CandMapSummaryResidual(hidden_dim=self.hidden)

            def forward_actor_with_map(self, obs, h, z, map_summary):
                x = self.enc(self._concat_z(obs, z))
                x = self.actor_map_res(map_summary, base=x)
                ho, hn = self.gru(x.unsqueeze(0), h)
                ho = ho.squeeze(0)
                return self.actor_type(ho), ho, hn

            def forward_critic_with_map(self, obs_priv, hc, z, map_summary):
                xc = self.critic_enc(self._concat_z(obs_priv, z))
                xc = self.critic_map_res(map_summary, base=xc)
                hco, hcn = self.critic_gru(xc.unsqueeze(0), hc)
                return self.critic_head(hco.squeeze(0)).squeeze(-1), hcn

        kwargs = dict(
            obs_dim=int(ckpt["obs_dim"]),
            num_types=int(ckpt["num_types"]),
            spatial_arch="oracle_ptr",
            z_dim=int(ckpt["z_dim"]),
            hidden=int(ckpt["hidden"]),
            gru_dim=int(ckpt["gru_dim"]),
            ptr_dim=int(ckpt["ptr_dim"]),
            oracle_feat_dim=int(ckpt["oracle_feat_dim"]),
        )
        base = V5DFAGruPolicy(**kwargs).eval()
        base.load_state_dict(sd_orig, strict=True)

        aug = _V5WithCandMapRes(**kwargs).eval()
        rep = load_cand_map_summary_state_strict_compat(aug, sd_orig)
        self.assertEqual(rep.mode, "warm_start_legacy")
        self.assertEqual(set(rep.zero_initialized_modules), {"actor_map_res", "critic_map_res"})

        for pname, _ in aug.named_parameters():
            if pname.startswith("actor_map_res."):
                self.assertFalse(_is_critic_param(pname))
            elif pname.startswith("critic_map_res."):
                self.assertTrue(_is_critic_param(pname))

        torch.manual_seed(99)
        B = 4
        obs = torch.randn((B, kwargs["obs_dim"])) * 0.5
        z = torch.randn((B, kwargs["z_dim"])) * 0.25
        h0 = torch.randn((1, B, kwargs["gru_dim"])) * 0.1
        hc0 = torch.randn((1, B, kwargs["gru_dim"])) * 0.1
        ms = torch.randn((B, CAND_MAP_SUMMARY_DIM))

        with torch.no_grad():
            x_b = base.enc(base._concat_z(obs, z))
            ho_b, hn_b = base.gru(x_b.unsqueeze(0), h0)
            tl_b = base.actor_type(ho_b.squeeze(0))
            xc_b = base.critic_enc(base._concat_z(obs, z))
            hco_b, hcn_b = base.critic_gru(xc_b.unsqueeze(0), hc0)
            rv_b = base.critic_head(hco_b.squeeze(0)).squeeze(-1)

            tl_a, _, hn_a = aug.forward_actor_with_map(obs, h0, z, ms)
            rv_a, hcn_a = aug.forward_critic_with_map(obs, hc0, z, ms)

        self.assertEqual(float((tl_a - tl_b).abs().max().item()), 0.0)
        self.assertEqual(float((hn_a - hn_b).abs().max().item()), 0.0)
        self.assertEqual(float((rv_a - rv_b).abs().max().item()), 0.0)
        self.assertEqual(float((hcn_a - hcn_b).abs().max().item()), 0.0)

    def test_09_all_66_cached_maps_parity_bloon_circles_separation_and_invariants(self) -> None:
        slugs, cf = _load_all_66_active_cached_maps()
        self.assertEqual(len(slugs), 66)
        self.assertEqual(tuple(cf.shape), (66, 3, 128, 17))
        self.assertEqual(cf.device.type, "cpu")

        summaries = build_cand_map_summary(cf)
        self.assertEqual(tuple(summaries.shape), (66, CAND_MAP_SUMMARY_DIM))
        self.assertEqual(summaries.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(summaries).all().item()))

        s_min = float(summaries.min().item())
        s_max = float(summaries.max().item())
        self.assertGreaterEqual(s_min, -2.0)
        self.assertLessEqual(s_max, 2.0)

        # Zero dead/constant features across all 66 maps
        min_std = float(summaries.std(dim=0).min().item())
        self.assertGreaterEqual(min_std, 0.03)

        # Strict BF16-vs-FP32 sim2real parity (< 0.008)
        summaries_bf16 = build_cand_map_summary(cf.to(torch.bfloat16))
        self.assertLess(float((summaries_bf16 - summaries).abs().max().item()), 0.008)

        # Exact 0.00e+00 parity against prototype `tests/test_r14_cand_map_summary_proto.py`
        from tests.test_r14_cand_map_summary_proto import build_cand_map_summary as proto_build

        proto_summaries = proto_build(cf)
        self.assertEqual(float((summaries - proto_summaries).abs().max().item()), 0.0)

        # Every single map unbatched (3, 128, 17) == batched row within <= 1e-6
        for i in range(len(slugs)):
            single_i = build_cand_map_summary(cf[i])
            self.assertEqual(tuple(single_i.shape), (CAND_MAP_SUMMARY_DIM,))
            self.assertLessEqual(float((single_i - summaries[i]).abs().max().item()), 1e-6)

        # Tiny-farm-pool map `in_ruins` (5 valid Farm spots < top_k=8)
        in_ruins_i = slugs.index("in_ruins")
        farm_valid_i = CAND_MAP_SUMMARY_FEAT_NAMES.index("farm_valid_frac")
        self.assertAlmostEqual(
            float(summaries[in_ruins_i, farm_valid_i].item()),
            5.0 / 128.0,
            places=5,
        )

        # Global 66-map pairwise separation (all 2,145 pairs)
        dist_mat = torch.cdist(summaries, summaries)
        dist_off = dist_mat + torch.eye(len(slugs)) * 1e9
        min_pair_l2 = float(dist_off.min().item())
        self.assertGreater(min_pair_l2, 0.50)

        # Strong `bloon_circles` separation vs core benchmark maps
        bc = slugs.index("bloon_circles")
        for target in ("offside", "battle_park", "battle_river", "marsh", "vortex", "inlets", "area_52"):
            ti = slugs.index(target)
            self.assertGreater(
                float(dist_mat[bc, ti].item()),
                1.25,
                f"bloon_circles <-> {target} separation too small",
            )

        # F-02 physical invariants
        off = slugs.index("offside")
        marsh = slugs.index("marsh")
        bp = slugs.index("battle_park")
        br = slugs.index("battle_river")

        cov132_top8_i = CAND_MAP_SUMMARY_FEAT_NAMES.index("dart_cov132_top8")
        cov132_high_i = CAND_MAP_SUMMARY_FEAT_NAMES.index("dart_cov132_high_mean")
        self.assertGreater(
            float(summaries[bc, cov132_top8_i].item()),
            float(summaries[off, cov132_top8_i].item()) + 0.5,
        )
        self.assertGreater(
            float(summaries[bc, cov132_high_i].item()),
            float(summaries[off, cov132_high_i].item()) + 0.25,
        )

        same_p_i = CAND_MAP_SUMMARY_FEAT_NAMES.index("path_same_dir_prox_mean")
        rev_p_i = CAND_MAP_SUMMARY_FEAT_NAMES.index("path_rev_dir_prox_mean")
        self.assertGreater(float(summaries[bc, same_p_i].item()), 0.95)
        self.assertLess(float(summaries[bc, rev_p_i].item()), 0.20)
        self.assertGreater(float(summaries[off, rev_p_i].item()), 0.95)
        self.assertLess(float(summaries[off, same_p_i].item()), 0.35)
        self.assertLess(float(summaries[marsh, rev_p_i].item()), 0.45)

        self.assertLess(
            float(summaries[br, farm_valid_i].item()),
            float(summaries[bp, farm_valid_i].item()),
        )
        self.assertLess(
            float(summaries[bp, farm_valid_i].item()),
            float(summaries[bc, farm_valid_i].item()),
        )
        self.assertLess(
            float(summaries[bc, farm_valid_i].item()),
            float(summaries[off, farm_valid_i].item()),
        )

        # Also verify every raw *_k128_f17_v2.json file in oracle_cache (including any historical hashes)
        all_files = sorted(glob.glob(str(ROOT / "data" / "oracle_cache" / "*_k128_f17_v2.json")))
        self.assertGreaterEqual(len(all_files), 66)
        for fp in all_files:
            with open(fp, "r", encoding="utf-8") as fh:
                raw_cf = torch.tensor(json.load(fh)["cand_feats"], dtype=torch.float32)
            s_raw = build_cand_map_summary(raw_cf)
            self.assertEqual(tuple(s_raw.shape), (CAND_MAP_SUMMARY_DIM,))
            self.assertTrue(bool(torch.isfinite(s_raw).all().item()))
            self.assertGreaterEqual(float(s_raw.min().item()), -2.0)
            self.assertLessEqual(float(s_raw.max().item()), 2.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
