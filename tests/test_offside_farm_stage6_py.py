"""
Pure-PyTorch CPU-Only Unit Tests for Offside-Farm Stage 6.0B (`rl/train_v5.py`):
  1. `wait1_only` P1 split wiring (`configure_env_wait1_only`, `mask_selfplay_p1_tmask`,
     `build_pfsp_slot_tmask_and`, and `_v5_oracle_step_static` sleeping-P1 GRU freeze).
  2. `--kl-anchor-mask-subbrf-farm-p2` in Head-1 (`compute_masked_kl_anchor`) and Head-2
     (`compute_masked_ptr_kl_anchor`), including exact `data/towers.toml` Path-2 costs,
     sub-BRF farm suppression, Dart/Ace/BRF preservation, and BF16 cash quantization safety.
  3. `--kl-anchor-farm-p1-bonus` in Head-2 (`compute_masked_ptr_kl_anchor`) on legal
     `p1 in {0, 1, 2}` Farm slots for `at == 6` and `round <= kl_anchor_max_round` (or `<= 18`).

CRITICAL: Never imports `btdb_sim` or loads `btdb_env.pyd` on Windows when run standalone
(injects a lightweight pure-Python `btdb_env` constant stub if not already in `sys.modules`),
and always runs on CPU with `CUDA_VISIBLE_DEVICES=""`.
"""

from __future__ import annotations

import contextlib
import io
import math
import os
import py_compile
import sys
import types
import unittest
from pathlib import Path
from typing import List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _install_btdb_env_stub_if_absent() -> None:
    """Prevents loading `btdb_env.pyd` during pure-Python unit tests (safe during parallel maturin builds)."""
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


_install_btdb_env_stub_if_absent()

import torch
import torch.nn.functional as F

from rl.train_v5 import (
    NUM_TOWER_SLOTS,
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5DFAGruPolicy,
    _make_bit_masks_24,
    _make_bit_masks_64,
    _v5_oracle_step_static,
    build_pfsp_slot_tmask_and,
    compute_masked_kl_anchor,
    compute_masked_ptr_kl_anchor,
    configure_env_wait1_only,
    detect_sub_brf_farm_slots,
    has_affordable_non_subbrf_p2_upgrade,
    mask_selfplay_p1_tmask,
    parse_args,
)


def _make_obs(
    batch_size: int,
    *,
    rnd: int = 10,
    cash: float = 500.0,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    obs = torch.zeros((batch_size, V5_OBS_DIM), dtype=torch.float32)
    obs[:, 0] = float(rnd) / 40.0
    obs[:, 7] = math.log(max(0.0, float(cash)) + 1.0) / 12.0
    return obs.to(dtype=dtype)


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


class _DummyEnvWithSplit:
    def __init__(self) -> None:
        self.calls: List[Tuple[str, Tuple[bool, ...]]] = []

    def set_wait1_only(self, v: bool) -> None:
        self.calls.append(("set_wait1_only", (bool(v),)))

    def set_wait1_only_split(self, p0: bool, p1: bool) -> None:
        self.calls.append(("set_wait1_only_split", (bool(p0), bool(p1))))


class _DummyEnvLegacy:
    def __init__(self) -> None:
        self.calls: List[Tuple[str, Tuple[bool, ...]]] = []

    def set_wait1_only(self, v: bool) -> None:
        self.calls.append(("set_wait1_only", (bool(v),)))


class TestStage6PythonTrainer(unittest.TestCase):
    def test_py_compile_train_v5(self) -> None:
        py_compile.compile(str(REPO_ROOT / "rl" / "train_v5.py"), doraise=True)

    def test_cli_flags_defaults_and_parsing(self) -> None:
        a_def = parse_args([])
        self.assertFalse(a_def.kl_anchor_mask_subbrf_farm_p2)
        self.assertEqual(float(a_def.kl_anchor_farm_p1_bonus), 0.0)

        a_set = parse_args(["--kl-anchor-mask-subbrf-farm-p2", "--kl-anchor-farm-p1-bonus", "1.75"])
        self.assertTrue(a_set.kl_anchor_mask_subbrf_farm_p2)
        self.assertAlmostEqual(float(a_set.kl_anchor_farm_p1_bonus), 1.75, places=6)

    # =========================================================================
    # Task 1: wait1_only P1 split wiring & P1 masking
    # =========================================================================

    def test_configure_env_wait1_only_split_and_logging(self) -> None:
        # 1. Mixed league with wait1_only=False opps -> split=(True, False) + exact startup log
        env_split = _DummyEnvWithSplit()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            w0, w1 = configure_env_wait1_only(
                env_split,
                wait1_only=True,
                league_wait1_only=[True, False, False, False],
                n_pfsp=64,
            )
        self.assertEqual((w0, w1), (True, False))
        self.assertEqual(env_split.calls, [("set_wait1_only_split", (True, False))])
        log_out = buf.getvalue()
        self.assertIn(
            "[wait1_only] split=(p0=True, p1=False) active: "
            "1 wait1_only=True opps, 3 wait1_only=False opps (SelfPlay P1 masked to wait1_only=True)",
            log_out,
        )

        # 2. All opps are wait1_only=True -> plain set_wait1_only(True)
        env_all_true = _DummyEnvWithSplit()
        w0, w1 = configure_env_wait1_only(
            env_all_true,
            wait1_only=True,
            league_wait1_only=[True, True],
            n_pfsp=64,
        )
        self.assertEqual((w0, w1), (True, True))
        self.assertEqual(env_all_true.calls, [("set_wait1_only", (True,))])

        # 3. Legacy env without set_wait1_only_split -> falls back cleanly to set_wait1_only(True)
        env_legacy = _DummyEnvLegacy()
        w0, w1 = configure_env_wait1_only(
            env_legacy,
            wait1_only=True,
            league_wait1_only=[False, False],
            n_pfsp=64,
        )
        self.assertEqual((w0, w1), (True, True))
        self.assertEqual(env_legacy.calls, [("set_wait1_only", (True,))])

        # 4. wait1_only=False -> plain set_wait1_only(False)
        env_multi = _DummyEnvWithSplit()
        w0, w1 = configure_env_wait1_only(
            env_multi,
            wait1_only=False,
            league_wait1_only=[True, False],
            n_pfsp=64,
        )
        self.assertEqual((w0, w1), (False, False))
        self.assertEqual(env_multi.calls, [("set_wait1_only", (False,))])

    def test_p1_masks_selfplay_vs_pfsp_wait1_only_true_vs_false(self) -> None:
        dev = torch.device("cpu")
        # Rust split=(p0=True, p1=False) emits Wait1(0), Wait4(1), Wait12(2) all True in tm1!
        tm1_rust = torch.zeros((4, V5_NUM_TYPES), dtype=torch.bool, device=dev)
        tm1_rust[:, [0, 1, 2, 3, 4, 6, 7, 28]] = True

        # (a) SelfPlay P1 (learner is wait1_only=True) MUST mask indices 1, 2 to False
        tm1_sp = mask_selfplay_p1_tmask(tm1_rust, forbid_farm=False, wait1_only=True)
        self.assertTrue(bool(tm1_sp[:, 0].all()))
        self.assertFalse(bool(tm1_sp[:, 1].any()))
        self.assertFalse(bool(tm1_sp[:, 2].any()))
        self.assertTrue(bool(tm1_sp[:, [3, 4, 6, 7, 28]].all()))
        # Original input was not mutated when inplace=False
        self.assertTrue(bool(tm1_rust[:, 1:3].all()))

        # (b) PFSP opponent with wait1_only=True gets indices 1, 2 masked to False
        and_opp_w1_true = build_pfsp_slot_tmask_and(
            forbid_farm=False, disable_reserve=True, wait1_only=True, device=dev
        )
        tm1_opp_true = tm1_rust & and_opp_w1_true
        self.assertTrue(bool(tm1_opp_true[:, 0].all()))
        self.assertFalse(bool(tm1_opp_true[:, 1].any()))
        self.assertFalse(bool(tm1_opp_true[:, 2].any()))
        self.assertTrue(bool(tm1_opp_true[:, [3, 4, 6, 7, 28]].all()))

        # (c) PFSP opponent with wait1_only=False KEEPS Wait4(1) and Wait12(2) True!
        and_opp_w1_false = build_pfsp_slot_tmask_and(
            forbid_farm=False, disable_reserve=True, wait1_only=False, device=dev
        )
        tm1_opp_false = tm1_rust & and_opp_w1_false
        self.assertTrue(bool(tm1_opp_false[:, 0].all()))
        self.assertTrue(bool(tm1_opp_false[:, 1].all()))
        self.assertTrue(bool(tm1_opp_false[:, 2].all()))
        self.assertTrue(bool(tm1_opp_false[:, [3, 4, 6, 7, 28]].all()))

    def test_v5_oracle_step_static_freezes_sleeping_p1_hidden(self) -> None:
        """Verifies that passing aw1 (`awake_mask`) freezes sleeping wait1_only=False P1 GRU state."""
        torch.manual_seed(7)
        dev = torch.device("cpu")
        B = 4
        m = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM,
            num_types=V5_NUM_TYPES,
            spatial_arch="oracle_ptr",
            z_dim=4,
            hidden=32,
            gru_dim=16,
            ptr_dim=8,
            map_summary_dim=0,
        ).eval()
        cand_feats = torch.randn((1, 3, 128, 17), dtype=torch.float32)
        cand_xy = torch.rand((1, 3, 128, 2), dtype=torch.float32)
        static_keys = m.encode_oracle_static_keys(cand_feats)
        obs = torch.randn((B, V5_OBS_DIM), dtype=torch.float32)
        tm = torch.zeros((B, V5_NUM_TYPES), dtype=torch.bool)
        tm[:, [0, 1, 2]] = True
        pm = torch.zeros((B, 14), dtype=torch.int32)
        pb = torch.ones((B, 3, 2), dtype=torch.int64)
        mids = torch.zeros((B,), dtype=torch.int64)
        aw = torch.tensor([True, False, True, False], dtype=torch.bool)
        h = torch.randn((1, B, 16), dtype=torch.float32)
        h_before = h.clone()
        z = torch.zeros((B, 4), dtype=torch.float32)

        _v5_oracle_step_static(
            m,
            obs,
            None,
            tm,
            pm,
            pb,
            mids,
            aw,
            h,
            None,
            z,
            static_keys,
            cand_xy,
            _make_bit_masks_64(dev),
            _make_bit_masks_24(dev),
            compute_logp=False,
            amp_dtype=torch.float32,
            update_hidden_inplace=True,
        )
        # Sleeping envs (1, 3) MUST have bit-exact frozen hidden states; awake envs (0, 2) update!
        self.assertTrue(torch.equal(h[:, 1, :], h_before[:, 1, :]))
        self.assertTrue(torch.equal(h[:, 3, :], h_before[:, 3, :]))
        self.assertFalse(torch.equal(h[:, 0, :], h_before[:, 0, :]))
        self.assertFalse(torch.equal(h[:, 2, :], h_before[:, 2, :]))

    # =========================================================================
    # Task 2a: --kl-anchor-mask-subbrf-farm-p2 (Head-1 & Head-2)
    # =========================================================================

    def test_mask_subbrf_farm_p2_case_a_farm_only_board(self) -> None:
        """(a) Farm-ONLY 0-0/1-0/2-0/3-0 board + cash=$500 -> anc_tl[:, 7] IS masked out."""
        obs = _make_obs(4, rnd=10, cash=500.0)
        for row, p1_tier in enumerate((0, 1, 2, 3)):
            _set_own_tower(obs, row, slot=0, kind="farm", p1=p1_tier, p2=0)

        self.assertFalse(bool(has_affordable_non_subbrf_p2_upgrade(obs).any()))
        self.assertTrue(bool(detect_sub_brf_farm_slots(obs)[:, 0].all()))

        t_mask = torch.zeros((4, V5_NUM_TYPES), dtype=torch.bool)
        t_mask[:, [0, 4, 6, 7]] = True  # Wait1, PlaceFarm, UpgradeP1, UpgradeP2 all legal

        # Anchor strongly favors UpgradeP2 (7); learner currently also puts high mass on UpgradeP2 (7)
        anc_logits = torch.zeros((4, V5_NUM_TYPES), dtype=torch.float32)
        anc_logits[:, 7] = 5.0
        anc_logits[:, 0] = 1.0

        cur_logits = torch.zeros((4, V5_NUM_TYPES), dtype=torch.float32, requires_grad=True)
        with torch.no_grad():
            cur_logits[:, 7] = 3.0
            cur_logits[:, 0] = 0.0

        kl_masked = compute_masked_kl_anchor(
            cur_logits,
            anc_logits,
            t_mask,
            reverse=False,
            obs=obs,
            mask_subbrf_farm_p2=True,
        )
        # Exact reference: anc_logits with col 7 set to -1e9
        anc_ref = anc_logits.clone()
        anc_ref[:, 7] = -1e9
        kl_ref = compute_masked_kl_anchor(cur_logits.detach(), anc_ref, t_mask, reverse=False)
        self.assertTrue(torch.isfinite(kl_masked))
        self.assertAlmostEqual(float(kl_masked.item()), float(kl_ref.item()), places=5)

        # Backprop: d(KL)/d(cur_logits[:, 7]) MUST be > 0 so SGD pushes learner AWAY from UpgradeP2!
        kl_masked.backward()
        self.assertIsNotNone(cur_logits.grad)
        self.assertTrue(torch.isfinite(cur_logits.grad).all())
        self.assertTrue(bool((cur_logits.grad[:, 7] > 0.05).all()))

        # Compare against unmasked flag: unmasked pushes learner TOWARD UpgradeP2 (grad[:, 7] < 0)
        cur_unmasked = cur_logits.detach().clone().requires_grad_(True)
        kl_unmasked = compute_masked_kl_anchor(
            cur_unmasked,
            anc_logits,
            t_mask,
            reverse=False,
            obs=obs,
            mask_subbrf_farm_p2=False,
        )
        kl_unmasked.backward()
        self.assertTrue(bool((cur_unmasked.grad[:, 7] < 0.0).all()))

    def test_mask_subbrf_farm_p2_case_b_mixed_dart_and_farm(self) -> None:
        """
        (b) Mixed board with affordable 0-0 Dart ($140 P2) + 0-0 Farm ($250 P2) + cash=$500:
          - Head-1 `anc_tl[:, 7]` is NOT masked out (Dart P2 still allowed).
          - Head-2 `compute_masked_ptr_kl_anchor` masks Farm slot to -1e9 and keeps Dart slot!
        """
        obs = _make_obs(2, rnd=10, cash=500.0)
        # Row 0: 0-0 Dart in slot 0 + 0-0 Farm in slot 1
        _set_own_tower(obs, 0, slot=0, kind="dart", p1=0, p2=0)
        _set_own_tower(obs, 0, slot=1, kind="farm", p1=0, p2=0)
        # Row 1: 0-0 Ace ($200 P2) in slot 2 + 2-0 Farm in slot 3
        _set_own_tower(obs, 1, slot=2, kind="ace", p1=0, p2=0)
        _set_own_tower(obs, 1, slot=3, kind="farm", p1=2, p2=0)

        self.assertTrue(bool(has_affordable_non_subbrf_p2_upgrade(obs).all()))

        # Head-1: must be bit-identical to mask_subbrf_farm_p2=False
        t_mask = torch.zeros((2, V5_NUM_TYPES), dtype=torch.bool)
        t_mask[:, [0, 7]] = True
        anc_tl = torch.zeros((2, V5_NUM_TYPES), dtype=torch.float32)
        anc_tl[:, 7] = 4.0
        cur_tl = torch.zeros((2, V5_NUM_TYPES), dtype=torch.float32)
        cur_tl[:, 0] = 1.0
        kl_h1_on = compute_masked_kl_anchor(cur_tl, anc_tl, t_mask, obs=obs, mask_subbrf_farm_p2=True)
        kl_h1_off = compute_masked_kl_anchor(cur_tl, anc_tl, t_mask, obs=obs, mask_subbrf_farm_p2=False)
        self.assertAlmostEqual(float(kl_h1_on.item()), float(kl_h1_off.item()), places=6)

        # Head-2: on UpgradeP2 (at == 7), Farm slots (1, 3) masked to -1e9, Dart/Ace slots (0, 2) kept!
        ptr_mask = torch.zeros((2, NUM_TOWER_SLOTS), dtype=torch.bool)
        ptr_mask[0, [0, 1]] = True
        ptr_mask[1, [2, 3]] = True
        at = torch.tensor([7, 7], dtype=torch.int64)

        anc_pl = torch.zeros((2, NUM_TOWER_SLOTS), dtype=torch.float32)
        anc_pl[0, 1] = 5.0  # Anchor prefers Farm slot 1
        anc_pl[1, 3] = 5.0  # Anchor prefers Farm slot 3

        cur_pl = torch.zeros((2, NUM_TOWER_SLOTS), dtype=torch.float32, requires_grad=True)
        kl_ptr = compute_masked_ptr_kl_anchor(
            cur_pl,
            anc_pl,
            ptr_mask,
            at,
            obs=obs,
            mask_subbrf_farm_p2=True,
        )
        # Reference: uniform cur_pl over 2 legal slots vs deterministic target on Dart(0)/Ace(2) -> KL = ln(2)
        self.assertAlmostEqual(float(kl_ptr.item()), math.log(2.0), places=5)
        kl_ptr.backward()
        self.assertIsNotNone(cur_pl.grad)
        # Gradient pushes learner TOWARD Dart(0)/Ace(2) (grad < 0) and AWAY from Farm(1)/Farm(3) (grad > 0)!
        self.assertLess(float(cur_pl.grad[0, 0].item()), -0.1)
        self.assertGreater(float(cur_pl.grad[0, 1].item()), 0.1)
        self.assertLess(float(cur_pl.grad[1, 2].item()), -0.1)
        self.assertGreater(float(cur_pl.grad[1, 3].item()), 0.1)

    def test_mask_subbrf_farm_p2_case_c_brf_40_preserved_and_cost_edges(self) -> None:
        """(c) 4-0 BRF board + cash=$500 -> 4-0->4-1 BRF P2 is NOT masked in Head-1 or Head-2."""
        obs = _make_obs(4, rnd=20, cash=500.0)
        # Row 0: 4-0 BRF ($250 P2 affordable at $500)
        _set_own_tower(obs, 0, slot=0, kind="farm", p1=4, p2=0)
        _set_own_tower(obs, 0, slot=1, kind="farm", p1=4, p2=0)
        # Row 1: 4-1 BRF ($3500 P2 unaffordable at $500) + 2-0 sub-BRF Farm -> NOT affordable!
        _set_own_tower(obs, 1, slot=0, kind="farm", p1=4, p2=1)
        _set_own_tower(obs, 1, slot=1, kind="farm", p1=2, p2=0)
        # Row 2: 2-2 Dart ($475 P2 affordable at $500) + 0-0 Farm -> affordable!
        _set_own_tower(obs, 2, slot=0, kind="dart", p1=2, p2=2)
        _set_own_tower(obs, 2, slot=1, kind="farm", p1=0, p2=0)
        # Row 3: 3-2 Dart (maxed P2!) + 0-0 Farm -> NOT affordable non-sub-BRF!
        _set_own_tower(obs, 3, slot=0, kind="dart", p1=3, p2=2)
        _set_own_tower(obs, 3, slot=1, kind="farm", p1=0, p2=0)

        aff = has_affordable_non_subbrf_p2_upgrade(obs)
        self.assertEqual(aff.tolist(), [True, False, True, False])

        # Verify Head-1 on Row 0 (4-0 BRF) is untouched
        t_mask_brf = torch.zeros((1, V5_NUM_TYPES), dtype=torch.bool)
        t_mask_brf[0, [0, 7]] = True
        anc_tl = torch.zeros((1, V5_NUM_TYPES), dtype=torch.float32)
        anc_tl[0, 7] = 4.0
        cur_tl = torch.zeros((1, V5_NUM_TYPES), dtype=torch.float32)
        kl_h1_on = compute_masked_kl_anchor(cur_tl, anc_tl, t_mask_brf, obs=obs[:1], mask_subbrf_farm_p2=True)
        kl_h1_off = compute_masked_kl_anchor(cur_tl, anc_tl, t_mask_brf, obs=obs[:1], mask_subbrf_farm_p2=False)
        self.assertAlmostEqual(float(kl_h1_on.item()), float(kl_h1_off.item()), places=6)

        # Verify Head-2 on Row 0 (two 4-0 BRFs) is untouched
        ptr_mask_brf = torch.zeros((1, NUM_TOWER_SLOTS), dtype=torch.bool)
        ptr_mask_brf[0, [0, 1]] = True
        anc_pl = torch.zeros((1, NUM_TOWER_SLOTS), dtype=torch.float32)
        anc_pl[0, 0] = 3.0
        cur_pl = torch.zeros((1, NUM_TOWER_SLOTS), dtype=torch.float32)
        at = torch.tensor([7], dtype=torch.int64)
        kl_p_on = compute_masked_ptr_kl_anchor(cur_pl, anc_pl, ptr_mask_brf, at, obs=obs[:1], mask_subbrf_farm_p2=True)
        kl_p_off = compute_masked_ptr_kl_anchor(cur_pl, anc_pl, ptr_mask_brf, at, obs=obs[:1], mask_subbrf_farm_p2=False)
        self.assertAlmostEqual(float(kl_p_on.item()), float(kl_p_off.item()), places=6)

        # Verify 4-1 BRF becomes affordable at cash=$4000
        obs_rich = _make_obs(1, rnd=25, cash=4000.0)
        _set_own_tower(obs_rich, 0, slot=0, kind="farm", p1=4, p2=1)
        self.assertTrue(bool(has_affordable_non_subbrf_p2_upgrade(obs_rich)[0]))

        # Verify BF16 cash quantization tolerance at exact upgrade cost ($140 Dart, $250 BRF)
        obs_bf16 = _make_obs(2, rnd=10, cash=140.0, dtype=torch.bfloat16)
        obs_bf16[1, 7] = torch.tensor(math.log(250.0 + 1.0) / 12.0, dtype=torch.bfloat16)
        _set_own_tower(obs_bf16, 0, slot=0, kind="dart", p1=0, p2=0)
        _set_own_tower(obs_bf16, 1, slot=0, kind="farm", p1=4, p2=0)
        self.assertEqual(has_affordable_non_subbrf_p2_upgrade(obs_bf16).tolist(), [True, True])

    def test_mask_subbrf_farm_p2_degenerate_all_subbrf_no_nan(self) -> None:
        """Guards against all--1e9 rows when only UpgradeP2 is legal or only sub-BRF slots exist."""
        obs = _make_obs(1, rnd=10, cash=500.0)
        _set_own_tower(obs, 0, slot=0, kind="farm", p1=0, p2=0)
        _set_own_tower(obs, 0, slot=1, kind="farm", p1=1, p2=0)

        # Head-1 degenerate: ONLY index 7 legal -> must NOT become all -1e9 / NaN
        tm_deg = torch.zeros((1, V5_NUM_TYPES), dtype=torch.bool)
        tm_deg[0, 7] = True
        anc_tl = torch.zeros((1, V5_NUM_TYPES), dtype=torch.float32)
        cur_tl = torch.zeros((1, V5_NUM_TYPES), dtype=torch.float32, requires_grad=True)
        kl_h1 = compute_masked_kl_anchor(cur_tl, anc_tl, tm_deg, obs=obs, mask_subbrf_farm_p2=True)
        self.assertTrue(torch.isfinite(kl_h1))
        kl_h1.backward()
        self.assertTrue(torch.isfinite(cur_tl.grad).all())

        # Head-2: ONLY sub-BRF farms in ptr_mask -> has_non_subbrf_slot is False -> NOT masked to all -1e9
        pm_only_sub = torch.zeros((1, NUM_TOWER_SLOTS), dtype=torch.bool)
        pm_only_sub[0, [0, 1]] = True
        anc_pl = torch.zeros((1, NUM_TOWER_SLOTS), dtype=torch.float32)
        anc_pl[0, 0] = 2.0
        cur_pl = torch.zeros((1, NUM_TOWER_SLOTS), dtype=torch.float32, requires_grad=True)
        kl_h2 = compute_masked_ptr_kl_anchor(
            cur_pl, anc_pl, pm_only_sub, torch.tensor([7], dtype=torch.int64), obs=obs, mask_subbrf_farm_p2=True
        )
        kl_h2_off = compute_masked_ptr_kl_anchor(
            cur_pl.detach(), anc_pl, pm_only_sub, torch.tensor([7], dtype=torch.int64), obs=obs, mask_subbrf_farm_p2=False
        )
        self.assertTrue(torch.isfinite(kl_h2))
        self.assertAlmostEqual(float(kl_h2.item()), float(kl_h2_off.item()), places=6)

    # =========================================================================
    # Task 2b: --kl-anchor-farm-p1-bonus (Head-2 UpgradeP1 on p1 in {0, 1, 2})
    # =========================================================================

    def test_farm_p1_bonus_on_p1_012_and_guards(self) -> None:
        # 5 tokens:
        #   Row 0: R12, at=6, 0-0 Farm (slot 0) vs 0-0 Dart (slot 1) -> BONUS applied to slot 0!
        #   Row 1: R14, at=6, 1-0 Farm (slot 0) vs 0-0 Dart (slot 1) -> BONUS applied to slot 0!
        #   Row 2: R18, at=6, 2-0 Farm (slot 0) vs 0-0 Dart (slot 1) -> BONUS applied to slot 0!
        #   Row 3: R14, at=6, 3-0 Farm (slot 0) vs 0-0 Dart (slot 1) -> NO bonus (p1 == 3)!
        #   Row 4: R19, at=6, 2-0 Farm (slot 0) vs 0-0 Dart (slot 1) -> NO bonus (round 19 > 18)!
        obs = torch.zeros((5, V5_OBS_DIM), dtype=torch.float32)
        for row, (rnd, p1_tier) in enumerate([(12, 0), (14, 1), (18, 2), (14, 3), (19, 2)]):
            obs[row, 0] = float(rnd) / 40.0
            _set_own_tower(obs, row, slot=0, kind="farm", p1=p1_tier, p2=0)
            _set_own_tower(obs, row, slot=1, kind="dart", p1=0, p2=0)

        ptr_mask = torch.zeros((5, NUM_TOWER_SLOTS), dtype=torch.bool)
        ptr_mask[:, [0, 1]] = True
        at = torch.full((5,), 6, dtype=torch.int64)
        anc_pl = torch.zeros((5, NUM_TOWER_SLOTS), dtype=torch.float32)
        bonus = 3.0

        # Check each row individually against exact expected anchor logits
        for row in range(5):
            cur_pl = torch.zeros((1, NUM_TOWER_SLOTS), dtype=torch.float32, requires_grad=True)
            kl_val = compute_masked_ptr_kl_anchor(
                cur_pl,
                anc_pl[row : row + 1],
                ptr_mask[row : row + 1],
                at[row : row + 1],
                obs=obs[row : row + 1],
                farm_p1_bonus=bonus,
                max_round=0,  # defaults to <= 18
            )
            kl_val.backward()
            if row in (0, 1, 2):
                # Anchor gets +3.0 on Farm slot 0 -> p_anc(0) = sigmoid(3.0) >> 0.5
                # With uniform cur_pl, grad[0, 0] < 0 (pulls learner toward Farm P1!) and grad[0, 1] > 0
                anc_exp = anc_pl[row : row + 1].clone()
                anc_exp[0, 0] += bonus
                kl_exp = compute_masked_ptr_kl_anchor(
                    cur_pl.detach(), anc_exp, ptr_mask[row : row + 1], at[row : row + 1]
                )
                self.assertAlmostEqual(float(kl_val.item()), float(kl_exp.item()), places=6)
                self.assertLess(float(cur_pl.grad[0, 0].item()), -0.2)
                self.assertGreater(float(cur_pl.grad[0, 1].item()), 0.2)
            else:
                # Rows 3 (p1==3) and 4 (R19 > 18): NO bonus -> anc == cur == 0 -> exact KL = 0.0!
                self.assertAlmostEqual(float(kl_val.item()), 0.0, places=6)

        # Verify explicit max_round=20 enables Row 4 (R19 <= 20)
        cur_r19 = torch.zeros((1, NUM_TOWER_SLOTS), dtype=torch.float32, requires_grad=True)
        kl_r19 = compute_masked_ptr_kl_anchor(
            cur_r19,
            anc_pl[4:5],
            ptr_mask[4:5],
            at[4:5],
            obs=obs[4:5],
            farm_p1_bonus=bonus,
            max_round=20,
        )
        kl_r19.backward()
        self.assertLess(float(cur_r19.grad[0, 0].item()), -0.2)

        # Verify at == 7 (UpgradeP2) NEVER receives farm_p1_bonus
        cur_p2 = torch.zeros((1, NUM_TOWER_SLOTS), dtype=torch.float32)
        kl_p2 = compute_masked_ptr_kl_anchor(
            cur_p2,
            anc_pl[0:1],
            ptr_mask[0:1],
            torch.tensor([7], dtype=torch.int64),
            obs=obs[0:1],
            farm_p1_bonus=bonus,
            max_round=18,
        )
        self.assertAlmostEqual(float(kl_p2.item()), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
