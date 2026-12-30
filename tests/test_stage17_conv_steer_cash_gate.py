"""
Stage-17.0B Unit & CUDA-Graph Verification Suite (`tests/test_stage17_conv_steer_cash_gate.py`):
  Verifies `--kl-anchor-conv-steer-cash-gate` (`detect_farm_conv_defer_mask` & `compute_masked_kl_anchor`)
  in `rl/train_v5.py`:
    1. `cash_gate=False` (default) bit-exact legacy behavior & CLI default `False` / opt-in `True`.
    2. `cash_gate=True` with `2-0` Plantation at `R15` and `cash = $1,800` (Dart P1 legal):
       `defer_new_farm == True`, `has_sub30_farm == False`, `PlaceFarm` penalized, `UpgradeP1` delta == `0.0`
       (zero Dart-P1 / Ace-P1 leakage!).
    3. `cash_gate=True` with `2-0` Plantation at `R15` and `cash = $3,250`:
       `defer_new_farm == True`, `has_sub30_farm == True`, `PlaceFarm` penalized and `UpgradeP1` boosted.
    4. `cash_gate=True` with locked `2-3` Bank (and `2-4` BIA) at `R15` and `cash = $3,500`:
       `has_sub30_farm == False` and zero `UpgradeP1` boost (while `2-2` VB and `1-3` Bank remain upgradeable).
    5. `cash_gate=True` with `0-0` farm at `$350` vs `$410` (and exact `$400.0`) and `1-0` farm at `$1,200`
       vs `$1,550` (and exact `$1,500.0`).
    6. Pure-RL tail (`kl_anchor_coef == 0.0`, `u201..u750`) yields exact `0.0` loss regardless of `cash_gate`.
    7. CUDA Graph capture/replay exact parity with eager CUDA & CPU parity (when CUDA is available).
"""

from __future__ import annotations

import math
import py_compile
import sys
import types
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _ensure_btdb_env() -> None:
    """Import `btdb_env` if available; otherwise install a lightweight constant stub."""
    if "btdb_env" in sys.modules:
        return
    try:
        import btdb_env  # noqa: F401
        return
    except Exception:
        pass
    stub = types.ModuleType("btdb_env")
    stub.V5_BASE_OBS_DIM = 1030
    stub.V5_OBS_DIM = 1102
    stub.V5_EXTRA_LEAD_FRAC_START = 1030
    stub.V5_EXTRA_ECON_START = 1094
    stub.OBS_EXTRA_LEAD_FRAC_DIM = 64
    stub.OBS_EXTRA_ECON_DIM = 8
    stub.OBS_EXTRA_DIM = 72
    stub.V5_NUM_TYPES = 51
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
    stub.V5_ACTION_NAMES = tuple(f"Act{i}" for i in range(51))
    stub.V5_MASK_VERSION = "stub"
    stub.GLOBAL_FEAT_DIM = 28
    stub.BLOON_HIST_DIM = 96
    stub.PLAYER_TOWERS_DIM = 288
    stub.V4_BASE_OBS_DIM = 994
    stub.V4_OBS_DIM = 1066
    stub.V4_SENT_HIST_OFFSET = 802
    stub.SPATIAL_CELLS = 1200
    stub.SPATIAL_W = 30
    stub.SPATIAL_H = 40
    stub.SPATIAL_WORDS = 19
    stub.SPATIAL_FEAT_DIM = 11
    stub.TICK_HZ = 20.0
    stub.VecOffsideEnv = object
    sys.modules["btdb_env"] = stub


_ensure_btdb_env()

import torch

from rl.train_v5 import (
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    compute_kl_anchor_coef,
    compute_masked_kl_anchor,
    detect_farm_conv_defer_mask,
    parse_args,
)


def _encode_cash(cash: float) -> float:
    """Matches `crates/btdb-sim/src/obs.rs` `out[7] = ln(cash.max(0) + 1) / 12`."""
    return math.log(max(0.0, float(cash)) + 1.0) / 12.0


def _make_obs(
    batch_size: int,
    *,
    rnd: int = 15,
    cash: float = 0.0,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    obs = torch.zeros((batch_size, V5_OBS_DIM), dtype=torch.float32)
    obs[:, 0] = float(rnd) / 40.0
    obs[:, 7] = _encode_cash(cash)
    return obs.to(device=device, dtype=dtype)


def _set_own_tower(
    obs: torch.Tensor,
    row: int,
    slot: int,
    kind: str,
    p1: int,
    p2: int,
) -> None:
    """Encodes an own tower matching `crates/btdb-sim/src/obs.rs`."""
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
    obs[row, base + 6] = float(p1) * 0.25
    obs[row, base + 7] = float(p2) * 0.25


class TestStage17ConvSteerCashGate(unittest.TestCase):
    def test_py_compile_and_cli_flags(self) -> None:
        py_compile.compile(str(REPO_ROOT / "rl" / "train_v5.py"), doraise=True)

        a_def = parse_args([])
        self.assertFalse(bool(a_def.kl_anchor_conv_steer_cash_gate))
        self.assertEqual(float(a_def.kl_anchor_farm_conv_steer), 0.0)

        a_on = parse_args(["--kl-anchor-farm-conv-steer", "1.5", "--kl-anchor-conv-steer-cash-gate"])
        self.assertTrue(bool(a_on.kl_anchor_conv_steer_cash_gate))
        self.assertAlmostEqual(float(a_on.kl_anchor_farm_conv_steer), 1.5, places=6)

    def test_legacy_cash_gate_false_bit_exact(self) -> None:
        """
        With `cash_gate=False` (default), `detect_farm_conv_defer_mask` and `compute_masked_kl_anchor`
        must be bit-exact with pre-Stage-17.0B behavior (cash-agnostic `has_sub30_farm`).
        """
        obs = _make_obs(6, rnd=15, cash=0.0)
        obs[0, 0] = 8.0 / 40.0
        obs[0, 7] = _encode_cash(100.0)   # 0-0 farm @ $100
        _set_own_tower(obs, 0, slot=0, kind="farm", p1=0, p2=0)

        obs[1, 0] = 10.0 / 40.0
        obs[1, 7] = _encode_cash(500.0)   # 1-0 farm @ $500
        _set_own_tower(obs, 1, slot=0, kind="farm", p1=1, p2=0)

        obs[2, 0] = 15.0 / 40.0
        obs[2, 7] = _encode_cash(1800.0)  # 2-0 farm @ $1800
        _set_own_tower(obs, 2, slot=0, kind="farm", p1=2, p2=0)

        obs[3, 0] = 15.0 / 40.0
        obs[3, 7] = _encode_cash(3500.0)  # 2-3 Bank @ $3500
        _set_own_tower(obs, 3, slot=0, kind="farm", p1=2, p2=3)

        obs[4, 0] = 12.0 / 40.0
        obs[4, 7] = _encode_cash(4000.0)  # 2-0 farm @ R12
        _set_own_tower(obs, 4, slot=0, kind="farm", p1=2, p2=0)

        obs[5, 0] = 3.0 / 40.0
        obs[5, 7] = _encode_cash(1100.0)  # 0 farms @ R3
        _set_own_tower(obs, 5, slot=0, kind="dart", p1=0, p2=0)

        defer_def, sub30_def = detect_farm_conv_defer_mask(obs)
        defer_off, sub30_off = detect_farm_conv_defer_mask(obs, cash_gate=False)
        self.assertTrue(torch.equal(defer_def, defer_off))
        self.assertTrue(torch.equal(sub30_def, sub30_off))
        self.assertEqual(defer_off.tolist(), [True, True, True, True, False, False])
        self.assertEqual(sub30_off.tolist(), [True, True, True, True, True, False])

        # Verify compute_masked_kl_anchor default == explicit conv_steer_cash_gate=False
        tm = torch.zeros((6, V5_NUM_TYPES), dtype=torch.bool)
        tm[:, [0, 4, 6]] = True
        anc_tl = torch.zeros((6, V5_NUM_TYPES), dtype=torch.float32)
        anc_tl[:, 4] = 2.0
        anc_tl[:, 6] = 1.0
        cur_tl = torch.randn((6, V5_NUM_TYPES), dtype=torch.float32)

        kl_def = compute_masked_kl_anchor(cur_tl, anc_tl, tm, obs=obs, farm_conv_steer=1.5)
        kl_off = compute_masked_kl_anchor(
            cur_tl, anc_tl, tm, obs=obs, farm_conv_steer=1.5, conv_steer_cash_gate=False
        )
        self.assertTrue(torch.equal(kl_def, kl_off))

    def test_r15_20_farm_1800_vs_3250_zero_dart_p1_leakage(self) -> None:
        """
        Core `104:1` bug fix check:
          - `2-0` Plantation + `0-0` Dart at `R15` and `cash = $1,800` (`t_mask[..., [0, 4, 6]] = True`):
            * `defer_new_farm == True`, `has_sub30_farm == False`
            * `PlaceFarm` (idx 4) is penalized by `-steer`
            * `UpgradeP1` (idx 6) receives EXACT `0.0` shift (zero Dart-P1 leakage!)
          - `2-0` Plantation + `0-0` Dart at `R15` and `cash = $3,250`:
            * `defer_new_farm == True`, `has_sub30_farm == True`
            * `PlaceFarm` (idx 4) penalized by `-steer` AND `UpgradeP1` (idx 6) boosted by `+steer`.
        """
        steer = 1.5
        tm = torch.zeros((1, V5_NUM_TYPES), dtype=torch.bool)
        tm[0, [0, 4, 6]] = True  # Wait1(0), PlaceFarm(4), UpgradeP1(6)

        anc_tl = torch.zeros((1, V5_NUM_TYPES), dtype=torch.float32)
        anc_tl[0, 0] = 0.5
        anc_tl[0, 4] = 2.0
        anc_tl[0, 6] = 1.0

        # Case A: R15, 2-0 farm + 0-0 Dart, cash = $1,800 (< $3,200)
        obs_1800 = _make_obs(1, rnd=15, cash=1800.0)
        _set_own_tower(obs_1800, 0, slot=0, kind="farm", p1=2, p2=0)
        _set_own_tower(obs_1800, 0, slot=1, kind="dart", p1=0, p2=0)

        defer_1800, sub30_1800 = detect_farm_conv_defer_mask(obs_1800, cash_gate=True)
        self.assertEqual(defer_1800.tolist(), [True])
        self.assertEqual(sub30_1800.tolist(), [False])

        cur_1800 = torch.zeros((1, V5_NUM_TYPES), dtype=torch.float32, requires_grad=True)
        kl_1800 = compute_masked_kl_anchor(
            cur_1800, anc_tl, tm, obs=obs_1800, farm_conv_steer=steer, conv_steer_cash_gate=True
        )
        # Exact reference: ONLY PlaceFarm(4) -= steer; UpgradeP1(6) delta == 0.0!
        anc_ref_1800 = anc_tl.clone()
        anc_ref_1800[0, 4] -= steer
        kl_ref_1800 = compute_masked_kl_anchor(cur_1800.detach(), anc_ref_1800, tm)
        self.assertAlmostEqual(float(kl_1800.item()), float(kl_ref_1800.item()), places=6)

        # Confirm exact anchor target probability matches (no boost on UpgradeP1)
        kl_1800.backward()
        grad_1800 = cur_1800.grad[0]
        p_cur = torch.softmax(torch.zeros(3), dim=0)  # uniform 1/3 over [0, 4, 6]
        p_ref_1800 = torch.softmax(torch.tensor([0.5, 2.0 - steer, 1.0]), dim=0)
        # d KL(p_ref || p_cur) / d cur_logit = p_cur - p_ref
        self.assertAlmostEqual(float(grad_1800[0].item()), float((p_cur[0] - p_ref_1800[0]).item()), places=6)
        self.assertAlmostEqual(float(grad_1800[4].item()), float((p_cur[1] - p_ref_1800[1]).item()), places=6)
        self.assertAlmostEqual(float(grad_1800[6].item()), float((p_cur[2] - p_ref_1800[2]).item()), places=6)

        # Contrast with legacy cash_gate=False (which erroneously boosts Dart P1 at $1,800)
        kl_legacy_1800 = compute_masked_kl_anchor(
            cur_1800.detach(), anc_tl, tm, obs=obs_1800, farm_conv_steer=steer, conv_steer_cash_gate=False
        )
        self.assertGreater(abs(float(kl_legacy_1800.item()) - float(kl_1800.item())), 0.1)

        # Case B: R15, 2-0 farm + 0-0 Dart, cash = $3,250 (>= $3,200)
        obs_3250 = _make_obs(1, rnd=15, cash=3250.0)
        _set_own_tower(obs_3250, 0, slot=0, kind="farm", p1=2, p2=0)
        _set_own_tower(obs_3250, 0, slot=1, kind="dart", p1=0, p2=0)

        defer_3250, sub30_3250 = detect_farm_conv_defer_mask(obs_3250, cash_gate=True)
        self.assertEqual(defer_3250.tolist(), [True])
        self.assertEqual(sub30_3250.tolist(), [True])

        cur_3250 = torch.zeros((1, V5_NUM_TYPES), dtype=torch.float32, requires_grad=True)
        kl_3250 = compute_masked_kl_anchor(
            cur_3250, anc_tl, tm, obs=obs_3250, farm_conv_steer=steer, conv_steer_cash_gate=True
        )
        anc_ref_3250 = anc_tl.clone()
        anc_ref_3250[0, 4] -= steer
        anc_ref_3250[0, 6] += steer
        kl_ref_3250 = compute_masked_kl_anchor(cur_3250.detach(), anc_ref_3250, tm)
        self.assertAlmostEqual(float(kl_3250.item()), float(kl_ref_3250.item()), places=6)

        kl_3250.backward()
        grad_3250 = cur_3250.grad[0]
        p_ref_3250 = torch.softmax(torch.tensor([0.5, 2.0 - steer, 1.0 + steer]), dim=0)
        self.assertAlmostEqual(float(grad_3250[6].item()), float((p_cur[2] - p_ref_3250[2]).item()), places=6)
        self.assertLess(float(grad_3250[6].item()), -0.3)

    def test_locked_23_bank_and_24_bia_excluded_while_22_and_13_allowed(self) -> None:
        """
        Verifies BTDB1 2-path lock rule inside `cash_gate=True`:
          - Row 0: `2-3` Bank at `R15`, `cash = $3,500` -> `has_sub30_farm == False` (locked P1!).
          - Row 1: `2-4` BIA  at `R15`, `cash = $3,500` -> `has_sub30_farm == False` (locked P1!).
          - Row 2: `2-2` VB   at `R15`, `cash = $3,500` -> `has_sub30_farm == True` (can upgrade to `3-2`!).
          - Row 3: `1-3` Bank at `R15`, `cash = $1,550` -> `has_sub30_farm == True` (can upgrade to `2-3`!).
          - Row 4: `2-0` Plantation + `3-0` Republic at `R15`, `cash = $3,500` -> `defer == False`, `has_sub30_farm == False`.
          - Row 5: `2-0` Plantation at `R12`, `cash = $3,500` -> `defer == False`, `has_sub30_farm == False` (`rnd < 13`).
        """
        obs = _make_obs(6, rnd=15, cash=3500.0)
        _set_own_tower(obs, 0, slot=0, kind="farm", p1=2, p2=3)
        _set_own_tower(obs, 1, slot=0, kind="farm", p1=2, p2=4)
        _set_own_tower(obs, 2, slot=0, kind="farm", p1=2, p2=2)
        obs[3, 7] = _encode_cash(1550.0)
        _set_own_tower(obs, 3, slot=0, kind="farm", p1=1, p2=3)
        _set_own_tower(obs, 4, slot=0, kind="farm", p1=2, p2=0)
        _set_own_tower(obs, 4, slot=1, kind="farm", p1=3, p2=0)
        obs[5, 0] = 12.0 / 40.0
        _set_own_tower(obs, 5, slot=0, kind="farm", p1=2, p2=0)

        defer, has_sub30 = detect_farm_conv_defer_mask(obs, cash_gate=True)
        self.assertEqual(has_sub30.tolist(), [False, False, True, True, False, False])
        self.assertEqual(defer[4].item(), False)
        self.assertEqual(defer[5].item(), False)

        # Verify zero UpgradeP1 boost for locked 2-3 Bank in compute_masked_kl_anchor
        tm = torch.zeros((1, V5_NUM_TYPES), dtype=torch.bool)
        tm[0, [0, 4, 6]] = True
        anc_tl = torch.zeros((1, V5_NUM_TYPES), dtype=torch.float32)
        anc_tl[0, 4] = 2.0
        anc_tl[0, 6] = 1.0
        cur_tl = torch.zeros((1, V5_NUM_TYPES), dtype=torch.float32)
        steer = 1.5

        kl_bank = compute_masked_kl_anchor(
            cur_tl, anc_tl, tm, obs=obs[0:1], farm_conv_steer=steer, conv_steer_cash_gate=True
        )
        anc_ref = anc_tl.clone()
        if bool(defer[0].item()):
            anc_ref[0, 4] -= steer
        kl_ref = compute_masked_kl_anchor(cur_tl, anc_ref, tm)
        self.assertAlmostEqual(float(kl_bank.item()), float(kl_ref.item()), places=6)

    def test_00_and_10_farm_exact_cash_thresholds(self) -> None:
        """
        Verifies exact BTDB1 `path1_costs` thresholds (`$400`, `$1,500`, `$3,200`) under `cash_gate=True`:
          - `0-0` farm @ `$350` -> `defer=True, has_sub30=False`
          - `0-0` farm @ `$400` -> `defer=True, has_sub30=True`
          - `0-0` farm @ `$410` -> `defer=True, has_sub30=True`
          - `1-0` farm @ `$1,200` -> `defer=True, has_sub30=False`
          - `1-0` farm @ `$1,500` -> `defer=True, has_sub30=True`
          - `1-0` farm @ `$1,550` -> `defer=True, has_sub30=True`
          - `2-0` farm @ R15, `$3,199` -> `defer=True, has_sub30=False`
          - `2-0` farm @ R15, `$3,200` -> `defer=True, has_sub30=True`
          - Mixed (`0-0` + `2-0`) @ R15, `$410` -> `defer=True, has_sub30=True` (`0-0 -> 1-0` is affordable!)
        """
        cases = [
            # (rnd, cash, [(p1, p2), ...], exp_defer, exp_sub30)
            (6, 350.0, [(0, 0)], True, False),
            (6, 400.0, [(0, 0)], True, True),
            (6, 410.0, [(0, 0)], True, True),
            (9, 1200.0, [(1, 0)], True, False),
            (9, 1500.0, [(1, 0)], True, True),
            (9, 1550.0, [(1, 0)], True, True),
            (15, 3199.0, [(2, 0)], True, False),
            (15, 3200.0, [(2, 0)], True, True),
            (15, 410.0, [(0, 0), (2, 0)], True, True),
        ]
        obs = _make_obs(len(cases), rnd=1, cash=0.0)
        for i, (rnd, cash, farms, _, _) in enumerate(cases):
            obs[i, 0] = float(rnd) / 40.0
            obs[i, 7] = _encode_cash(cash)
            for s, (p1, p2) in enumerate(farms):
                _set_own_tower(obs, i, slot=s, kind="farm", p1=p1, p2=p2)

        defer, has_sub30 = detect_farm_conv_defer_mask(obs, cash_gate=True)
        self.assertEqual(defer.tolist(), [c[3] for c in cases])
        self.assertEqual(has_sub30.tolist(), [c[4] for c in cases])

        # Verify compute_masked_kl_anchor per-row exact match
        tm = torch.zeros((1, V5_NUM_TYPES), dtype=torch.bool)
        tm[0, [0, 4, 6]] = True
        anc_tl = torch.zeros((1, V5_NUM_TYPES), dtype=torch.float32)
        anc_tl[0, 4] = 1.8
        anc_tl[0, 6] = 0.7
        cur_tl = torch.zeros((1, V5_NUM_TYPES), dtype=torch.float32)
        steer = 1.25

        for i, (_, _, _, exp_d, exp_s) in enumerate(cases):
            kl = compute_masked_kl_anchor(
                cur_tl, anc_tl, tm, obs=obs[i : i + 1], farm_conv_steer=steer, conv_steer_cash_gate=True
            )
            anc_ref = anc_tl.clone()
            if exp_d:
                anc_ref[0, 4] -= steer
            if exp_d and exp_s:
                anc_ref[0, 6] += steer
            kl_ref = compute_masked_kl_anchor(cur_tl, anc_ref, tm)
            self.assertAlmostEqual(float(kl.item()), float(kl_ref.item()), places=6)

    def test_pure_rl_tail_exact_zero_loss_regardless_of_cash_gate(self) -> None:
        """
        Verifies pure-RL tail (`u201..u750`, `kl_anchor_anneal_end = 200`):
          - `cur_kl_anchor_coef == 0.0` and `cur_farm_conv_steer == 0.0` across `u200..u750`.
          - Weighted anchor contribution `cur_kl_anchor_coef * kl_anchor_loss == 0.0` regardless of `cash_gate`.
          - When `farm_conv_steer == 0.0`, `conv_steer_cash_gate=True` and `False` are bit-identical.
        """
        obs = _make_obs(2, rnd=15, cash=1800.0)
        obs[1, 7] = _encode_cash(3500.0)
        _set_own_tower(obs, 0, slot=0, kind="farm", p1=2, p2=0)
        _set_own_tower(obs, 1, slot=0, kind="farm", p1=2, p2=0)
        tm = torch.zeros((2, V5_NUM_TYPES), dtype=torch.bool)
        tm[:, [0, 4, 6]] = True
        anc_tl = torch.randn((2, V5_NUM_TYPES), dtype=torch.float32)
        cur_tl = torch.randn((2, V5_NUM_TYPES), dtype=torch.float32, requires_grad=True)

        for u_idx in (200, 201, 350, 750):
            cur_kl_coef = compute_kl_anchor_coef(u_idx, 0.05, 0.0, 200, 750)
            self.assertEqual(cur_kl_coef, 0.0)
            cur_steer = (
                compute_kl_anchor_coef(u_idx, 1.5, 0.0, 200, 750)
                if (cur_kl_coef > 0.0)
                else 0.0
            )
            self.assertEqual(cur_steer, 0.0)
            for cg in (False, True):
                kl = compute_masked_kl_anchor(
                    cur_tl, anc_tl, tm, obs=obs, farm_conv_steer=cur_steer, conv_steer_cash_gate=cg
                )
                contrib = cur_kl_coef * kl
                self.assertEqual(float(contrib.item()), 0.0)
            kl_f = compute_masked_kl_anchor(
                cur_tl, anc_tl, tm, obs=obs, farm_conv_steer=0.0, conv_steer_cash_gate=False
            )
            kl_t = compute_masked_kl_anchor(
                cur_tl, anc_tl, tm, obs=obs, farm_conv_steer=0.0, conv_steer_cash_gate=True
            )
            self.assertTrue(torch.equal(kl_f, kl_t))

    def test_cuda_graph_capture_replay_and_cpu_cuda_parity(self) -> None:
        """
        Verifies 100% CUDA-Graph safety (zero host syncs, zero dynamic tensor branches) and
        exact CPU/CUDA & eager/graph parity across multiple replayed batches.
        """
        torch.manual_seed(1702)
        B = 8

        def _make_batch(seed_offset: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            g = torch.Generator().manual_seed(1702 + seed_offset)
            obs = _make_obs(B, rnd=15, cash=0.0)
            rounds = [6, 6, 9, 9, 15, 15, 15, 19]
            cashes = [350.0, 410.0, 1200.0, 1550.0, 1800.0, 3250.0, 3500.0, 4000.0]
            if seed_offset % 2 == 1:
                cashes = [410.0, 350.0, 1550.0, 1200.0, 3250.0, 1800.0, 3500.0, 500.0]
            for i in range(B):
                obs[i, 0] = float(rounds[i]) / 40.0
                obs[i, 7] = _encode_cash(cashes[i])
            _set_own_tower(obs, 0, slot=0, kind="farm", p1=0, p2=0)
            _set_own_tower(obs, 1, slot=0, kind="farm", p1=0, p2=0)
            _set_own_tower(obs, 2, slot=0, kind="farm", p1=1, p2=0)
            _set_own_tower(obs, 3, slot=0, kind="farm", p1=1, p2=0)
            _set_own_tower(obs, 4, slot=0, kind="farm", p1=2, p2=0)
            _set_own_tower(obs, 5, slot=0, kind="farm", p1=2, p2=0)
            _set_own_tower(obs, 6, slot=0, kind="farm", p1=2, p2=3)  # locked 2-3 Bank
            _set_own_tower(obs, 7, slot=0, kind="farm", p1=2, p2=0)

            tm = torch.zeros((B, V5_NUM_TYPES), dtype=torch.bool)
            tm[:, [0, 4, 6]] = True
            cur_tl = torch.randn((B, V5_NUM_TYPES), generator=g, dtype=torch.float32)
            anc_tl = torch.randn((B, V5_NUM_TYPES), generator=g, dtype=torch.float32)
            return obs, tm, cur_tl, anc_tl

        obs0_cpu, tm0_cpu, cur0_cpu, anc0_cpu = _make_batch(0)
        d0_cpu, s0_cpu = detect_farm_conv_defer_mask(obs0_cpu, cash_gate=True)
        kl0_cpu = compute_masked_kl_anchor(
            cur0_cpu, anc0_cpu, tm0_cpu, obs=obs0_cpu, farm_conv_steer=1.5, conv_steer_cash_gate=True
        )
        self.assertEqual(d0_cpu.tolist(), [True, True, True, True, True, True, True, False])
        self.assertEqual(s0_cpu.tolist(), [False, True, False, True, False, True, False, True])
        self.assertEqual((d0_cpu & s0_cpu).tolist(), [False, True, False, True, False, True, False, False])

        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable; CPU checks passed")

        dev = torch.device("cuda")
        s_obs = obs0_cpu.to(dev)
        s_tm = tm0_cpu.to(dev)
        s_cur = cur0_cpu.to(dev)
        s_anc = anc0_cpu.to(dev)

        # Warmup on side stream before CUDA Graph capture
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(stream):
            for _ in range(3):
                _d, _s = detect_farm_conv_defer_mask(s_obs, cash_gate=True)
                _kl = compute_masked_kl_anchor(
                    s_cur, s_anc, s_tm, obs=s_obs, farm_conv_steer=1.5, conv_steer_cash_gate=True
                )
        torch.cuda.current_stream(dev).wait_stream(stream)

        g_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_graph):
            g_defer, g_sub30 = detect_farm_conv_defer_mask(s_obs, cash_gate=True)
            g_kl = compute_masked_kl_anchor(
                s_cur, s_anc, s_tm, obs=s_obs, farm_conv_steer=1.5, conv_steer_cash_gate=True
            )

        # Replay on multiple distinct batches (including flipped cash levels!)
        for seed_offset in (0, 1, 2):
            o_cpu, t_cpu, c_cpu, a_cpu = _make_batch(seed_offset)
            d_ref_cpu, s_ref_cpu = detect_farm_conv_defer_mask(o_cpu, cash_gate=True)
            kl_ref_cpu = compute_masked_kl_anchor(
                c_cpu, a_cpu, t_cpu, obs=o_cpu, farm_conv_steer=1.5, conv_steer_cash_gate=True
            )

            s_obs.copy_(o_cpu)
            s_tm.copy_(t_cpu)
            s_cur.copy_(c_cpu)
            s_anc.copy_(a_cpu)
            g_graph.replay()
            torch.cuda.synchronize(dev)

            d_eager_cuda, s_eager_cuda = detect_farm_conv_defer_mask(s_obs, cash_gate=True)
            kl_eager_cuda = compute_masked_kl_anchor(
                s_cur, s_anc, s_tm, obs=s_obs, farm_conv_steer=1.5, conv_steer_cash_gate=True
            )

            self.assertTrue(torch.equal(g_defer.cpu(), d_ref_cpu))
            self.assertTrue(torch.equal(g_sub30.cpu(), s_ref_cpu))
            self.assertTrue(torch.equal(g_defer, d_eager_cuda))
            self.assertTrue(torch.equal(g_sub30, s_eager_cuda))
            self.assertAlmostEqual(float(g_kl.item()), float(kl_eager_cuda.item()), places=6)
            self.assertAlmostEqual(float(g_kl.item()), float(kl_ref_cpu.item()), places=5)


if __name__ == "__main__":
    unittest.main()
