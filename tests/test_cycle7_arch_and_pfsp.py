"""
Pure-PyTorch/NumPy CPU unit tests for Cycle-7 Pure-RL Architecture Upgrades,
Continuous-Severity + Offside-Split PFSP, and the Cycle-7 Multi-Map League Orchestrator.

ZERO `btdb_env` `.pyd` imports (uses a pure-Python constant stub when `btdb_env` is not
already loaded, safe for concurrent Rust `maturin develop --release` builds).
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _install_btdb_env_stub_if_absent() -> None:
    """Install a pure-Python `btdb_env` stub without ever touching `btdb_env.pyd`."""
    if "btdb_env" in sys.modules:
        return
    stub = types.ModuleType("btdb_env")
    stub.V5_BASE_OBS_DIM = 1030
    stub.V5_OBS_DIM = 1102
    stub.V5_EXTRA_LEAD_FRAC_START = 1030
    stub.V5_EXTRA_ECON_START = 1094
    stub.OBS_EXTRA_LEAD_FRAC_DIM = 64
    stub.OBS_EXTRA_ECON_DIM = 8
    stub.OBS_EXTRA_DIM = 72
    stub.V5_NUM_TYPES = 52
    stub.V5_PTR_TYPE_START = 6
    stub.V5_NUM_PTR_TYPES = 14
    stub.V5_PLACE_TYPES = (3, 4, 5)
    stub.V5_ORACLE_FEAT_DIM = 17
    stub.V5_ORACLE_K_DEFAULT = 128
    stub.V5_MICRO_CELLS = 16
    stub.V5_PRIV_INTENT_OFFSET = 994
    stub.V5_PRIV_INTENT_DIM = 10
    stub.V5_COMBAT_TAIL_OFFSET = 1004
    stub.V5_COMBAT_PLAYER_DIM = 13
    stub.V5_P1_COMPACT_DIM = 46
    stub.V5_ACTION_NAMES = tuple(f"Act{i}" for i in range(52))
    stub.V5_MASK_VERSION = "v5-mask-2026.5-tgt1.5s-ace2s-24sends"
    stub.SIM_PHYSICS_VERSION = "stub"
    stub.GLOBAL_FEAT_DIM = 28
    stub.BLOON_HIST_DIM = 96
    stub.PLAYER_TOWERS_DIM = 288
    stub.V4_BASE_OBS_DIM = 994
    stub.V4_OBS_DIM = 1066
    stub.V4_EXTRA_LEAD_FRAC_START = 994
    stub.V4_EXTRA_ECON_START = 1058
    stub.V4_P1_COMPACT_DIM = 36
    stub.V4_SENT_HIST_OFFSET = 802
    stub.V4_MASK_VERSION = "v4_stub"
    stub.SPATIAL_NUM_TYPES = 46
    stub.SPATIAL_CELLS = 1200
    stub.SPATIAL_W = 30
    stub.SPATIAL_H = 40
    stub.SPATIAL_WORDS = 19
    stub.SPATIAL_FINE_CELLS = 64
    stub.SPATIAL_FEAT_DIM = 11
    stub.TICK_HZ = 20.0
    stub.VecOffsideEnv = object
    sys.modules["btdb_env"] = stub


_install_btdb_env_stub_if_absent()

from rl.train_v5 import (
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5DFAGruPolicy,
    _masked_logp_and_ent,
    compute_nash_adapt_probs,
    load_v5_model,
    parse_args,
    save_v5_checkpoint,
)


def _set_own_tower(
    obs: torch.Tensor,
    row: int,
    slot: int,
    *,
    kind: str,
    p1: int,
    p2: int,
    x: float = 0.4,
    y: float = 0.5,
) -> None:
    base = OWN_TOWERS_START + slot * TOWER_FEAT_DIM
    obs[row, base : base + TOWER_FEAT_DIM] = 0.0
    obs[row, base + 0] = 1.0
    if kind == "dart":
        obs[row, base + 1] = 1.0
    elif kind == "farm":
        obs[row, base + 2] = 1.0
    elif kind == "ace":
        obs[row, base + 3] = 1.0
    else:
        raise ValueError(f"Unknown tower kind: {kind}")
    obs[row, base + 4] = float(x)
    obs[row, base + 5] = float(y)
    obs[row, base + 6] = float(p1) / 4.0
    obs[row, base + 7] = float(p2) / 4.0


def _pack_bits(slots: list[int]) -> int:
    v = 0
    for s in slots:
        v |= 1 << int(s)
    return v


class TestCycle7ArchAndPfsp(unittest.TestCase):
    def test_warmstart_main_c6_step0_exact_parity(self) -> None:
        """Warm-starting actual `main_c6.pt` into `decoupled_ptr_query=True, legal_target_cond=True` gives exact step-0 parity."""
        ckpt_path = REPO_ROOT / "checkpoints_multimap_league" / "main_c6.pt"
        self.assertTrue(ckpt_path.is_file(), f"Expected checkpoint at {ckpt_path}")

        cpu = torch.device("cpu")
        base_m, base_ck = load_v5_model(str(ckpt_path), cpu, allow_hash_mismatch=True)
        base_m.eval()
        self.assertFalse(base_m.decoupled_ptr_query)
        self.assertFalse(base_m.legal_target_cond)

        upg_m, _ = load_v5_model(
            str(ckpt_path),
            cpu,
            allow_hash_mismatch=True,
            decoupled_ptr_query=True,
            legal_target_cond=True,
        )
        upg_m.eval()
        self.assertTrue(upg_m.decoupled_ptr_query)
        self.assertTrue(upg_m.legal_target_cond)

        # Verify ptr_query weights copied identically into all 3 type-specific queries
        for br in (upg_m.ptr_query_dart, upg_m.ptr_query_farm, upg_m.ptr_query_ace):
            self.assertEqual(float((br.weight - base_m.ptr_query.weight).abs().max().item()), 0.0)
            self.assertEqual(float((br.bias - base_m.ptr_query.bias).abs().max().item()), 0.0)
        self.assertEqual(float(upg_m.actor_legal_target_res.weight.abs().max().item()), 0.0)
        self.assertEqual(float(upg_m.actor_legal_target_res.bias.abs().max().item()), 0.0)

        torch.manual_seed(202607)
        B = 4
        obs = torch.zeros((B, base_m.obs_dim), dtype=torch.float32)
        obs[:, 0] = 0.50  # R20
        obs[:, 7] = float(np.log1p(2000.0) / 12.0)
        for b in range(B):
            _set_own_tower(obs, b, 0, kind="dart", p1=2, p2=3)
            _set_own_tower(obs, b, 1, kind="farm", p1=2, p2=0)
            _set_own_tower(obs, b, 2, kind="farm", p1=4, p2=0)
            _set_own_tower(obs, b, 3, kind="ace", p1=0, p2=3)
        z = torch.zeros((B, base_m.z_dim), dtype=torch.float32)
        ms = torch.randn((B, base_m.map_summary_dim), dtype=torch.float32) if base_m.map_summary_dim > 0 else None
        h = base_m.init_hidden(B, cpu)
        hc = base_m.init_critic_hidden(B, cpu)

        pm_packed = torch.zeros((B, V5_NUM_PTR_TYPES), dtype=torch.int32)
        pm_packed[:, 0] = _pack_bits([0, 1])
        pm_packed[:, 1] = _pack_bits([0, 1, 2, 3])
        verbs = torch.tensor([0, 1, 1, 0], dtype=torch.int64)

        with torch.no_grad():
            tl_base, ho_base, hn_base = base_m.forward_actor_step(obs, h, z=z, map_summary=ms)
            tl_upg, ho_upg, hn_upg = upg_m.forward_actor_step(obs, h, z=z, map_summary=ms, ptr_mask=pm_packed)
            tl_upg_none, _, _ = upg_m.forward_actor_step(obs, h, z=z, map_summary=ms, ptr_mask=None)
            rv_base, hcn_base = base_m.forward_critic_step(obs, hc, z=z, map_summary=ms)
            rv_upg, hcn_upg = upg_m.forward_critic_step(obs, hc, z=z, map_summary=ms)
            pl_base = base_m.tower_ptr_logits(ho_base, obs, verbs)
            pl_upg = upg_m.tower_ptr_logits(ho_upg, obs, verbs)

            bs_cpu = torch.tensor([B], dtype=torch.int64)
            tl_p_base, ho_p_base = base_m.forward_actor_packed(obs, bs_cpu, h, z_packed=z, map_summary=ms)
            tl_p_upg, ho_p_upg = upg_m.forward_actor_packed(obs, bs_cpu, h, z_packed=z, map_summary=ms, ptr_mask=pm_packed)

        self.assertEqual(float((tl_upg - tl_base).abs().max().item()), 0.0)
        self.assertEqual(float((tl_upg_none - tl_base).abs().max().item()), 0.0)
        self.assertEqual(float((ho_upg - ho_base).abs().max().item()), 0.0)
        self.assertEqual(float((hn_upg - hn_base).abs().max().item()), 0.0)
        self.assertEqual(float((rv_upg - rv_base).abs().max().item()), 0.0)
        self.assertEqual(float((hcn_upg - hcn_base).abs().max().item()), 0.0)
        self.assertLess(float((pl_upg - pl_base).abs().max().item()), 1e-6)
        self.assertLess(float((tl_p_upg - tl_p_base).abs().max().item()), 1e-6)
        self.assertLess(float((ho_p_upg - ho_p_base).abs().max().item()), 1e-6)

    def test_decoupled_ptr_query_gradient_isolation(self) -> None:
        """Backprop through a Dart-only UpgradeP2 loss yields exact 0.0 gradient on ptr_query_farm and ptr_query_ace."""
        torch.manual_seed(7)
        cpu = torch.device("cpu")
        m = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM,
            tower_encoder_mode="decoupled_v1",
            map_summary_dim=48,
            decoupled_ptr_query=True,
            legal_target_cond=True,
        ).to(cpu)
        B = 4
        obs = torch.zeros((B, V5_OBS_DIM), dtype=torch.float32)
        for b in range(B):
            _set_own_tower(obs, b, 0, kind="dart", p1=0, p2=2)
            _set_own_tower(obs, b, 1, kind="dart", p1=0, p2=1)
            _set_own_tower(obs, b, 2, kind="farm", p1=2, p2=0)
            _set_own_tower(obs, b, 3, kind="ace", p1=0, p2=3)
        h_ptr = torch.randn((B, m.gru_dim), dtype=torch.float32)
        verbs = torch.ones((B,), dtype=torch.int64)  # UpgradeP2

        # Case 1: Only Dart slots (0, 1) are legal
        m.zero_grad(set_to_none=True)
        p_logits = m.tower_ptr_logits(h_ptr, obs, verbs)
        dart_mask = torch.zeros((B, 24), dtype=torch.bool)
        dart_mask[:, 0] = True
        dart_mask[:, 1] = True
        lp, _ = _masked_logp_and_ent(p_logits, dart_mask, torch.zeros((B,), dtype=torch.int64))
        (-lp.mean()).backward()

        self.assertIsNotNone(m.ptr_query_dart.weight.grad)
        self.assertGreater(float(m.ptr_query_dart.weight.grad.abs().sum().item()), 0.0)
        farm_g = 0.0 if m.ptr_query_farm.weight.grad is None else float(m.ptr_query_farm.weight.grad.abs().max().item())
        ace_g = 0.0 if m.ptr_query_ace.weight.grad is None else float(m.ptr_query_ace.weight.grad.abs().max().item())
        self.assertEqual(farm_g, 0.0)
        self.assertEqual(ace_g, 0.0)

        # Case 2: Only Ace slots (3, 4) are legal (0-3 -> 0-4 GZ isolation)
        for b in range(B):
            _set_own_tower(obs, b, 4, kind="ace", p1=2, p2=3)
        m.zero_grad(set_to_none=True)
        p_logits2 = m.tower_ptr_logits(h_ptr, obs, verbs)
        ace_mask = torch.zeros((B, 24), dtype=torch.bool)
        ace_mask[:, 3] = True
        ace_mask[:, 4] = True
        lp2, _ = _masked_logp_and_ent(p_logits2, ace_mask, torch.full((B,), 3, dtype=torch.int64))
        (-lp2.mean()).backward()

        self.assertIsNotNone(m.ptr_query_ace.weight.grad)
        self.assertGreater(float(m.ptr_query_ace.weight.grad.abs().sum().item()), 0.0)
        dart_g2 = 0.0 if m.ptr_query_dart.weight.grad is None else float(m.ptr_query_dart.weight.grad.abs().max().item())
        farm_g2 = 0.0 if m.ptr_query_farm.weight.grad is None else float(m.ptr_query_farm.weight.grad.abs().max().item())
        self.assertEqual(dart_g2, 0.0)
        self.assertEqual(farm_g2, 0.0)

    def test_legal_target_type_feats_exact_and_grad(self) -> None:
        """`compute_legal_target_type_feats` cleanly separates Case 1 (farm-only), Case 2 (dart+farm), BRF 4-x, and 0-3 Ace, and passes gradient."""
        torch.manual_seed(11)
        cpu = torch.device("cpu")
        m = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM,
            tower_encoder_mode="decoupled_v1",
            map_summary_dim=48,
            decoupled_ptr_query=True,
            legal_target_cond=True,
        ).to(cpu)
        B = 3
        obs = torch.zeros((B, V5_OBS_DIM), dtype=torch.float32)
        # Row 0 (Case 1): ONLY sub-BRF 2-0 Farm legal for P2 (waiting for Triple Darts!)
        _set_own_tower(obs, 0, 0, kind="dart", p1=0, p2=2)
        _set_own_tower(obs, 0, 1, kind="farm", p1=2, p2=0)
        # Row 1 (Case 2): BOTH sub-3 Dart (0-2) AND sub-BRF Farm (2-0) legal for P2
        _set_own_tower(obs, 1, 0, kind="dart", p1=0, p2=2)
        _set_own_tower(obs, 1, 1, kind="farm", p1=2, p2=0)
        # Row 2 (Case 3): BRF 4-0 Farm + 0-3 Ace + 0-3 Dart legal for P2; 3-0 Farm + Ace legal for P1
        _set_own_tower(obs, 2, 0, kind="farm", p1=4, p2=0)
        _set_own_tower(obs, 2, 1, kind="ace", p1=0, p2=3)
        _set_own_tower(obs, 2, 2, kind="dart", p1=0, p2=3)
        _set_own_tower(obs, 2, 3, kind="farm", p1=3, p2=0)

        pm_packed = torch.zeros((B, V5_NUM_PTR_TYPES), dtype=torch.int32)
        pm_packed[0, 0] = _pack_bits([0])
        pm_packed[0, 1] = _pack_bits([1])
        pm_packed[1, 0] = _pack_bits([0, 1])
        pm_packed[1, 1] = _pack_bits([0, 1])
        pm_packed[2, 0] = _pack_bits([1, 3])
        pm_packed[2, 1] = _pack_bits([0, 1, 2])

        pm_bool = torch.zeros((B, 2, 24), dtype=torch.bool)
        pm_bool[0, 0, 0] = True
        pm_bool[0, 1, 1] = True
        pm_bool[1, 0, [0, 1]] = True
        pm_bool[1, 1, [0, 1]] = True
        pm_bool[2, 0, [1, 3]] = True
        pm_bool[2, 1, [0, 1, 2]] = True

        f_packed = m.compute_legal_target_type_feats(obs, pm_packed)
        f_bool = m.compute_legal_target_type_feats(obs, pm_bool)
        self.assertEqual(tuple(f_packed.shape), (B, 12))
        self.assertEqual(float((f_packed - f_bool).abs().max().item()), 0.0)

        # Row 0 (Case 1: farm-only P2)
        expected_r0 = [1.0, 0.0, 0.0, 0.0, 1.0 / 8.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0 / 8.0]
        # Row 1 (Case 2: dart + sub-BRF farm P2)
        expected_r1 = [1.0, 1.0, 0.0, 0.0, 2.0 / 8.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0 / 8.0]
        # Row 2 (Case 3: BRF 4-0 + 0-3 Ace + 0-3 Dart P2; 3-0 Farm + Ace P1)
        expected_r2 = [0.0, 0.0, 1.0, 1.0, 2.0 / 8.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 3.0 / 8.0]
        expected = torch.tensor([expected_r0, expected_r1, expected_r2], dtype=torch.float32)
        self.assertLess(float((f_packed - expected).abs().max().item()), 1e-6)

        # Verify non-zero gradient flows into actor_legal_target_res distinguishing Case 1 (Wait1=0) vs Case 2 (UpgradeP2=7)
        h = m.init_hidden(B, cpu)
        z = torch.zeros((B, m.z_dim), dtype=torch.float32)
        ms = torch.zeros((B, 48), dtype=torch.float32)
        m.zero_grad(set_to_none=True)
        tl, _, _ = m.forward_actor_step(obs, h, z=z, map_summary=ms, ptr_mask=pm_packed)
        tmask = torch.zeros((B, V5_NUM_TYPES), dtype=torch.bool)
        tmask[:, 0] = True
        tmask[:, 7] = True
        targets = torch.tensor([0, 7, 7], dtype=torch.int64)
        loss = F.cross_entropy(tl.masked_fill(~tmask, -1e9), targets)
        loss.backward()
        self.assertIsNotNone(m.actor_legal_target_res.weight.grad)
        self.assertGreater(float(m.actor_legal_target_res.weight.grad.abs().sum().item()), 0.0)

        # Verify step vs packed parity after non-zero actor_legal_target_res weights
        with torch.no_grad():
            m.actor_legal_target_res.weight.normal_(0.0, 0.25)
            m.actor_legal_target_res.bias.normal_(0.0, 0.1)
            tl_step, _, _ = m.forward_actor_step(obs, h, z=z, map_summary=ms, ptr_mask=pm_packed)
            tl_pack, _ = m.forward_actor_packed(
                obs, torch.tensor([B], dtype=torch.int64), h, z_packed=z, map_summary=ms, ptr_mask=pm_packed[:, :2]
            )
            self.assertLess(float((tl_step - tl_pack).abs().max().item()), 1e-6)

    def test_save_reload_roundtrip_and_cli_flags(self) -> None:
        """Save + reload roundtrip preserves `decoupled_ptr_query=True` & `legal_target_cond=True` with exact parity."""
        torch.manual_seed(19)
        cpu = torch.device("cpu")
        m = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM,
            tower_encoder_mode="decoupled_v1",
            map_summary_dim=48,
            decoupled_ptr_query=True,
            legal_target_cond=True,
        ).to(cpu)
        with torch.no_grad():
            m.actor_legal_target_res.weight.normal_(0.0, 0.3)
            m.actor_legal_target_res.bias.normal_(0.0, 0.1)
            m.ptr_query_farm.weight.add_(0.2)
            m.ptr_query_ace.weight.sub_(0.15)
        m.eval()

        with tempfile.TemporaryDirectory() as td:
            ck_p = Path(td) / "roundtrip.pt"
            save_v5_checkpoint(str(ck_p), m, None, None, update=7, total_steps=100, sim_hash="test_hash")
            reloaded, ck_meta = load_v5_model(str(ck_p), cpu, allow_hash_mismatch=True)
            reloaded.eval()

        self.assertTrue(bool(ck_meta["decoupled_ptr_query"]))
        self.assertTrue(bool(ck_meta["legal_target_cond"]))
        self.assertTrue(reloaded.decoupled_ptr_query)
        self.assertTrue(reloaded.legal_target_cond)

        obs = torch.zeros((2, V5_OBS_DIM), dtype=torch.float32)
        _set_own_tower(obs, 0, 0, kind="farm", p1=2, p2=0)
        _set_own_tower(obs, 1, 0, kind="ace", p1=0, p2=3)
        pm = torch.zeros((2, V5_NUM_PTR_TYPES), dtype=torch.int32)
        pm[:, 1] = _pack_bits([0])
        h = m.init_hidden(2, cpu)
        z = torch.zeros((2, m.z_dim), dtype=torch.float32)
        ms = torch.randn((2, 48), dtype=torch.float32)
        verbs = torch.tensor([1, 1], dtype=torch.int64)
        with torch.no_grad():
            tl1, ho1, _ = m.forward_actor_step(obs, h, z=z, map_summary=ms, ptr_mask=pm)
            tl2, ho2, _ = reloaded.forward_actor_step(obs, h, z=z, map_summary=ms, ptr_mask=pm)
            pl1 = m.tower_ptr_logits(ho1, obs, verbs)
            pl2 = reloaded.tower_ptr_logits(ho2, obs, verbs)
        self.assertEqual(float((tl1 - tl2).abs().max().item()), 0.0)
        self.assertEqual(float((pl1 - pl2).abs().max().item()), 0.0)

        # CLI defaults & explicit flags
        ns_def = parse_args([])
        self.assertFalse(ns_def.decoupled_ptr_query)
        self.assertFalse(ns_def.legal_target_cond)
        self.assertFalse(ns_def.pfsp_continuous_severity)
        self.assertEqual(ns_def.pfsp_offside_slots, 0)

        ns_c7 = parse_args(
            ["--decoupled-ptr-query", "--legal-target-cond", "--pfsp-continuous-severity", "--pfsp-offside-slots", "2"]
        )
        self.assertTrue(ns_c7.decoupled_ptr_query)
        self.assertTrue(ns_c7.legal_target_cond)
        self.assertTrue(ns_c7.pfsp_continuous_severity)
        self.assertEqual(ns_c7.pfsp_offside_slots, 2)

    def test_continuous_severity_pfsp_cycle6_16_hard_scenario(self) -> None:
        """
        Under the Cycle-6 16-hard-opponents scenario (`k=24`, `min_floor=0.01`, `single_cap=0.22`),
        `continuous_severity=True` gives a 78% attacker (`eff_ema=0.22`) >= 3.5x more mass than
        a 50% attacker (`eff_ema=0.50`) and >= 10x more mass than a solved 26% anchor (`eff_ema=0.74`).
        """
        # 24 opponents: 16 hard (eff_ema < 0.65) + 8 solved/mild (eff_ema >= 0.72)
        # idx 0: 78% attacker (eff_ema = 0.22)
        # idx 1..15: 15 other hard attackers (idx 1..3 strong ~65-72%, idx 4..15 moderate ~50% -> eff_ema=0.50)
        # idx 16..23: 8 solved anchors (26% attacker -> eff_ema = 0.74..0.80)
        ema = np.array(
            [0.22, 0.28, 0.30, 0.34] + [0.50] * 12 + [0.74, 0.75, 0.76, 0.78, 0.80, 0.82, 0.85, 0.90],
            dtype=np.float64,
        )
        # Realistic threat-weighted prior (Cycle-7 [0.01, 0.22] feasible prior matching attacker WRs)
        atk_wrs = 100.0 * (1.0 - ema)
        raw_prior = np.maximum(0.0, (atk_wrs - 35.0) / 65.0) ** 2
        q_prior = 0.85 * (raw_prior / raw_prior.sum()) + 0.15 / 24.0
        base_p = compute_nash_adapt_probs(
            q_prior, np.full(24, 0.5), np.zeros(24), single_cap=0.22, min_floor=0.01, continuous_severity=False
        )
        games = np.full((24,), 80.0, dtype=np.float64)

        p_cont = compute_nash_adapt_probs(
            base_p,
            ema,
            games,
            single_cap=0.22,
            min_floor=0.01,
            min_games_explore=30,
            continuous_severity=True,
        )
        self.assertTrue(np.isfinite(p_cont).all())
        self.assertAlmostEqual(float(p_cont.sum()), 1.0, places=12)
        self.assertGreaterEqual(float(p_cont.min()), 0.01 - 1e-12)
        self.assertLessEqual(float(p_cont.max()), 0.22 + 1e-12)

        p_78 = float(p_cont[0])
        p_50 = float(p_cont[4])
        p_26 = float(p_cont[16])
        self.assertGreaterEqual(
            p_78 / p_50,
            3.5,
            f"Expected 78% atk ({p_78:.4f}) >= 3.5x 50% atk ({p_50:.4f}), ratio={p_78 / p_50:.2f}x",
        )
        self.assertGreaterEqual(
            p_78 / p_26,
            10.0,
            f"Expected 78% atk ({p_78:.4f}) >= 10x solved 26% anchor ({p_26:.4f}), ratio={p_78 / p_26:.2f}x",
        )

        # Unvisited exploration check under continuous_severity=True
        g_unvis = games.copy()
        g_unvis[-1] = 0.0
        p_unvis = compute_nash_adapt_probs(
            base_p,
            ema,
            g_unvis,
            single_cap=0.22,
            min_floor=0.01,
            min_games_explore=30,
            continuous_severity=True,
        )
        self.assertAlmostEqual(float(p_unvis.sum()), 1.0, places=12)
        self.assertGreater(float(p_unvis[-1]), 0.03)

        # Cold-start preservation (g=0 for all, min_games_explore=0)
        p_cold = compute_nash_adapt_probs(
            base_p, np.full(24, 0.5), np.zeros(24), single_cap=0.22, min_floor=0.01, continuous_severity=True
        )
        self.assertTrue(np.allclose(p_cold, base_p, atol=1e-10))

    def test_run_multimap_league_c7_dry_run_and_fork_stages(self) -> None:
        """Verify `< 800` lines, fork_stages_c7 JSON, and `--dry-run` with zero `btdb_env` import."""
        orch_p = REPO_ROOT / "scripts" / "run_multimap_league.py"
        n_lines = len(orch_p.read_text(encoding="utf-8").splitlines())
        self.assertLess(n_lines, 800, f"run_multimap_league.py must be < 800 lines, got {n_lines}")

        fs_p = REPO_ROOT / "logs" / "multimap_league" / "fork_stages_multimap_brf_gz_c7.json"
        self.assertTrue(fs_p.is_file(), f"Missing {fs_p}")
        fs = json.loads(fs_p.read_text(encoding="utf-8"))
        self.assertEqual(len(fs["stages"]), 2)
        self.assertEqual((fs["stages"][0]["start_upd"], fs["stages"][0]["end_upd"]), (0, 300))
        self.assertAlmostEqual(float(fs["stages"][0]["prob_start"]), 0.30)
        self.assertAlmostEqual(float(fs["stages"][0]["prob_end"]), 0.30)
        self.assertEqual((fs["stages"][1]["start_upd"], fs["stages"][1]["end_upd"]), (300, 600))
        self.assertAlmostEqual(float(fs["stages"][1]["prob_start"]), 0.30)
        self.assertAlmostEqual(float(fs["stages"][1]["prob_end"]), 0.10)

        # Hermetic Cycle-7 dry-run check (isolated synthetic C6 state in temp log-root)
        with tempfile.TemporaryDirectory() as td:
            c6_state = {
                "schema": "v5_multimap_league_state_v1",
                "completed_cycle": 6,
                "main_latest": str(REPO_ROOT / "checkpoints_multimap_league" / "main_c6.pt"),
                "anchors": {},
                "main_snaps": [{"name": "main_c6_snap", "path": str(REPO_ROOT / "checkpoints_multimap_league" / "main_c6.pt"), "cycle": 6}],
                "promoted_exploiters": [
                    {"name": "exp_league_c3", "path": "x.pt", "cycle": 3, "role": "exp_league", "threat_wr": 32.0, "threat_multimap_wr": 21.67, "avg_round": 23.4},
                    {"name": "audit_s3_rush_c6", "path": "r6.pt", "cycle": 6, "role": "audit_rush", "threat_wr": 62.5, "threat_multimap_wr": 62.5, "avg_round": 15.9, "offside_avg_round": 14.39},
                    {"name": "audit_s3_rush_c3", "path": "r3.pt", "cycle": 3, "role": "audit_rush", "threat_wr": 47.0, "threat_multimap_wr": 25.0, "avg_round": 14.2, "offside_avg_round": 13.8},
                ],
                "known_offside_wrs": {"offside_s14_jugg_defender": 78.0, "exp_farm18_cross": 26.5, "audit_s3_rush_c6": 59.0, "audit_s3_rush_c3": 47.0},
                "known_multimap_wrs": {"offside_s14_jugg_defender": 23.33, "exp_farm18_cross": 17.0},
                "cycles": {},
            }
            (Path(td) / "state.json").write_text(json.dumps(c6_state), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(orch_p), "--dry-run", "--log-root", td, "--fork-stages-json", str(fs_p)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            out = json.loads(proc.stdout)
            self.assertEqual(out["dry_run"], "PASS")
            self.assertFalse(out["btdb_env_imported"])
            self.assertEqual(out["next_cycle"], 7)
            self.assertEqual(out["mode"], 30)
            self.assertEqual(out["max_ticks"], 28000)
            self.assertEqual(out["pfsp_offside_slots"], 2)
            self.assertTrue(out["decoupled_ptr_query"])
            self.assertTrue(out["legal_target_cond"])
            self.assertIn("cycle7_weights_off", out)
            self.assertIn("cycle7_weights_mm", out)
            w_off = out["cycle7_weights_off"]
            w_mm = out["cycle7_weights_mm"]
            self.assertAlmostEqual(sum(w_off.values()), 1.0, places=5)
            self.assertAlmostEqual(sum(w_mm.values()), 1.0, places=5)
            self.assertGreater(w_off["offside_s14_jugg_defender"], w_off["exp_farm18_cross"])
            self.assertIn("exp_league_c3", out["evicted_on_sync"])
            # Top-2 R13 rushers permanently protected even when beaten < 50%
            self.assertNotIn("audit_s3_rush_c3", out["evicted_on_sync"])
            self.assertNotIn("audit_s3_rush_c6", out["evicted_on_sync"])
            self.assertEqual(out["ood25_leakage_count"], 0)

        # Cycle-10+ hermetic dry-run check: mode=31, switch=1, floor=0.02, no --fork-include-bots, permanent rush floors
        fs10_p = REPO_ROOT / "logs" / "multimap_league" / "fork_stages_multimap_brf_gz_c10.json"
        self.assertTrue(fs10_p.is_file(), f"Missing {fs10_p}")
        with tempfile.TemporaryDirectory() as td10:
            c9_state = {
                "schema": "v5_multimap_league_state_v1",
                "completed_cycle": 9,
                "main_latest": str(REPO_ROOT / "checkpoints_multimap_league" / "main_c9.pt"),
                "anchors": {},
                "main_snaps": [
                    {"name": "main_c8_snap", "path": "s8.pt", "cycle": 8},
                    {"name": "main_c9_snap", "path": "s9.pt", "cycle": 9},
                ],
                "promoted_exploiters": [
                    {"name": "audit_s3_rush_c9", "path": "r9.pt", "cycle": 9, "role": "audit_rush", "threat_wr": 95.0, "threat_multimap_wr": 57.0, "avg_round": 17.66, "offside_avg_round": 13.9},
                    {"name": "audit_s3_rush_c6", "path": "r6.pt", "cycle": 6, "role": "audit_rush", "threat_wr": 32.0, "threat_multimap_wr": 19.17, "avg_round": 15.9, "offside_avg_round": 14.39},
                ],
                "known_offside_wrs": {
                    "audit_s3_rush_c9": 95.0, "offside_s18_rush_defender": 71.0, "audit_s3_rush_c6": 32.0,
                    "offside_s14_jugg_defender": 51.0, "exp_farm18_self": 65.0, "exp_farm18_cross": 33.0,
                    "farm_s13_flagship": 12.0, "farm_s16_wB": 7.0, "farm_s17_wB": 15.0, "farm_s18_counter": 24.0,
                    "main_c8_snap": 47.0, "main_c9_snap": 50.5,
                },
                "known_multimap_wrs": {"audit_s3_rush_c9": 57.0, "audit_s3_rush_c6": 19.17, "offside_s18_rush_defender": 17.5},
                "cycles": {},
            }
            (Path(td10) / "state.json").write_text(json.dumps(c9_state), encoding="utf-8")
            proc10 = subprocess.run(
                [sys.executable, str(orch_p), "--dry-run", "--log-root", td10, "--fork-stages-json", str(fs10_p)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            out10 = json.loads(proc10.stdout)
            self.assertEqual(out10["dry_run"], "PASS")
            self.assertEqual(out10["next_cycle"], 10)
            self.assertEqual(out10["mode"], 31)
            self.assertEqual(out10["pfsp_offside_slots"], 2)
            self.assertEqual(out10["pfsp_switch_every"], 1)
            self.assertAlmostEqual(out10["pfsp_nash_min_floor"], 0.02)
            self.assertFalse(out10["fork_include_bots"])
            self.assertEqual(out10["evicted_on_sync"], [])
            w10_off = out10["cycle10_weights_off"]
            self.assertAlmostEqual(sum(w10_off.values()), 1.0, places=5)
            self.assertGreaterEqual(w10_off["audit_s3_rush_c9"], 0.20)
            self.assertGreaterEqual(w10_off["offside_s18_rush_defender"], 0.20)
            self.assertGreaterEqual(w10_off["audit_s3_rush_c6"], 0.08 - 1e-6)
            self.assertGreaterEqual(w10_off["offside_s14_jugg_defender"], 0.06 - 1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
