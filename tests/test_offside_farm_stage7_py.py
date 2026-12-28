"""
Pure-PyTorch CPU-Only Unit Tests for Offside-Farm Stage 7.0A (`rl/train_v5.py`):
  1. Exact Joint Marginal Projection (`project_anchor_subbrf_p2_logits` &
     `_project_eager_anchor_subbrf_p2`) + Pre-Mask `nonwait_mult` preservation in
     `compute_masked_kl_anchor`.
  2. Self-Normalized Complementary NLL (`--kl-anchor-subbrf-p2-beta`,
     `compute_subbrf_p2_complementary_nll`, `compute_subbrf_p2_beta`) across ALL rounds,
     preserving `4-0`/`4-1` BRFs, handling `M = 0`, and annealing to exact `0.0` at
     `kl_anchor_anneal_end`.
  3. Anchor-Only Conversion & Republic Steering (`--kl-anchor-farm-conv-steer`,
     `detect_farm_conv_defer_mask`, `compute_masked_kl_anchor`) for `R <= 18` while
     keeping `n_farms == 0` (R1-R4 `EarlyFarm%`) strictly untouched.

CRITICAL: Never imports `btdb_sim` or loads `btdb_env.pyd` on Windows when run standalone
(injects a lightweight pure-Python `btdb_env` constant stub if not already in `sys.modules`),
and always runs on CPU with `CUDA_VISIBLE_DEVICES=""`.
"""

from __future__ import annotations

import math
import os
import py_compile
import sys
import types
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _install_btdb_env_stub_if_absent() -> None:
    """Prevents loading `btdb_env.pyd` during pure-Python unit tests."""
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
    _project_eager_anchor_subbrf_p2,
    compute_kl_anchor_coef,
    compute_masked_kl_anchor,
    compute_subbrf_p2_beta,
    compute_subbrf_p2_complementary_nll,
    detect_farm_conv_defer_mask,
    detect_sub_brf_farm_slots,
    parse_args,
    project_anchor_subbrf_p2_logits,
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


def _pack_slots_to_i32(slots_per_row: list[list[int]]) -> torch.Tensor:
    vals = []
    for slots in slots_per_row:
        bits = 0
        for s in slots:
            bits |= 1 << int(s)
        vals.append(bits)
    return torch.tensor(vals, dtype=torch.int32)


class TestStage7PythonTrainer(unittest.TestCase):
    def test_py_compile_and_cli_flags(self) -> None:
        py_compile.compile(str(REPO_ROOT / "rl" / "train_v5.py"), doraise=True)

        a_def = parse_args([])
        self.assertEqual(float(a_def.kl_anchor_subbrf_p2_beta), 0.0)
        self.assertEqual(float(a_def.kl_anchor_farm_conv_steer), 0.0)

        a_set = parse_args(
            [
                "--kl-anchor-mask-subbrf-farm-p2",
                "--kl-anchor-subbrf-p2-beta",
                "0.05",
                "--kl-anchor-farm-conv-steer",
                "1.5",
            ]
        )
        self.assertTrue(a_set.kl_anchor_mask_subbrf_farm_p2)
        self.assertAlmostEqual(float(a_set.kl_anchor_subbrf_p2_beta), 0.05, places=6)
        self.assertAlmostEqual(float(a_set.kl_anchor_farm_conv_steer), 1.5, places=6)

    # =========================================================================
    # Feature 1: Exact Joint Marginal Projection & Pre-Mask nonwait_mult
    # =========================================================================

    def test_exact_joint_marginal_projection_q_non_zero_and_mixed(self) -> None:
        """
        Verifies exact Head-1 marginal identity `p_anc_clean(t)`:
          - Row 0 (`q_non == 0.0`, Farm-only P2): `anc_tl[0, 7] == -1e9` -> `p_anc_clean(7) == 0.0`.
          - Row 1 (`q_non == 0.35`, legal Dart slot 0 + legal sub-BRF Farm slot 1):
            `anc_tl_proj[1, 7] == anc_tl_raw[1, 7] + log(0.35)` -> exact marginal:
              `p_clean(7) = p_raw(7) * 0.35 / (1 - p_raw(7) * 0.65)`
              `p_clean(0) = p_raw(0) / (1 - p_raw(7) * 0.65)`
          - Row 2 (only 4-0 BRF in `p2_mask`): untouched!
          - Row 3 (degenerate single-legal-action `tm[:, 7]` only): untouched (no NaN)!
        """
        obs = _make_obs(4, rnd=12, cash=500.0)
        _set_own_tower(obs, 0, slot=0, kind="farm", p1=1, p2=0)
        _set_own_tower(obs, 1, slot=0, kind="dart", p1=0, p2=0)
        _set_own_tower(obs, 1, slot=1, kind="farm", p1=2, p2=0)
        _set_own_tower(obs, 2, slot=0, kind="farm", p1=4, p2=0)  # 4-0 BRF!
        _set_own_tower(obs, 3, slot=0, kind="farm", p1=0, p2=0)

        subbrf = detect_sub_brf_farm_slots(obs)
        self.assertEqual(subbrf[2, 0].item(), False)  # BRF excluded

        tm = torch.zeros((4, V5_NUM_TYPES), dtype=torch.bool)
        tm[0, [0, 6, 7]] = True
        tm[1, [0, 4, 7]] = True
        tm[2, [0, 7]] = True
        tm[3, [7]] = True  # degenerate only-UpgP2 row

        p2_mask = torch.zeros((4, NUM_TOWER_SLOTS), dtype=torch.bool)
        p2_mask[0, [0]] = True      # only sub-BRF farm
        p2_mask[1, [0, 1]] = True   # Dart (0) + sub-BRF farm (1)
        p2_mask[2, [0]] = True      # only 4-0 BRF
        p2_mask[3, [0]] = True      # only sub-BRF farm, but only action 7 legal

        anc_tl = torch.zeros((4, V5_NUM_TYPES), dtype=torch.float32)
        anc_tl[0, 0] = 0.5
        anc_tl[0, 6] = 1.0
        anc_tl[0, 7] = 3.0
        # Row 1: raw p(0)=0.15, p(4)=0.05, p(7)=0.80 -> exact log-ratios
        anc_tl[1, 0] = math.log(0.15)
        anc_tl[1, 4] = math.log(0.05)
        anc_tl[1, 7] = math.log(0.80)
        anc_tl[2, 7] = 2.5
        anc_tl[3, 7] = 1.25

        # Row 1 Head-2 logits set so softmax([l_0, l_1]) = [0.35, 0.65] -> q_non = 0.35!
        anc_p2_pl = torch.zeros((4, NUM_TOWER_SLOTS), dtype=torch.float32)
        anc_p2_pl[1, 0] = math.log(0.35)
        anc_p2_pl[1, 1] = math.log(0.65)

        proj = project_anchor_subbrf_p2_logits(anc_tl, anc_p2_pl, tm, p2_mask, subbrf)

        # Row 0: q_non == 0.0 -> col 7 masked to -1e9
        self.assertAlmostEqual(float(proj[0, 7].item()), -1e9, places=1)
        p_clean_0 = F.softmax(proj[0].masked_fill(~tm[0], -1e9), dim=-1)
        self.assertAlmostEqual(float(p_clean_0[7].item()), 0.0, places=6)

        # Row 1: q_non == 0.35 -> exact marginal identity!
        self.assertAlmostEqual(
            float(proj[1, 7].item()),
            float(anc_tl[1, 7].item()) + math.log(0.35),
            places=6,
        )
        p_clean_1 = F.softmax(proj[1].masked_fill(~tm[1], -1e9), dim=-1)
        denom = 1.0 - 0.80 * 0.65  # 0.48
        self.assertAlmostEqual(float(p_clean_1[7].item()), (0.80 * 0.35) / denom, places=6)
        self.assertAlmostEqual(float(p_clean_1[0].item()), 0.15 / denom, places=6)
        self.assertAlmostEqual(float(p_clean_1[4].item()), 0.05 / denom, places=6)

        # Row 2 (4-0 BRF): completely untouched
        self.assertTrue(torch.equal(proj[2], anc_tl[2]))

        # Row 3 (degenerate single-action): untouched, finite
        self.assertTrue(torch.equal(proj[3], anc_tl[3]))

    def test_eager_anchor_projection_helper_matches_exact_projection(self) -> None:
        torch.manual_seed(17)
        dev = torch.device("cpu")
        bm24 = _make_bit_masks_24(dev)
        anc_model = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM,
            num_types=V5_NUM_TYPES,
            spatial_arch="oracle_ptr",
            z_dim=4,
            hidden=32,
            gru_dim=16,
            ptr_dim=8,
            map_summary_dim=0,
        ).eval()

        obs = _make_obs(3, rnd=11, cash=500.0)
        _set_own_tower(obs, 0, slot=0, kind="farm", p1=0, p2=0)
        _set_own_tower(obs, 1, slot=0, kind="dart", p1=0, p2=0)
        _set_own_tower(obs, 1, slot=1, kind="farm", p1=1, p2=0)
        _set_own_tower(obs, 2, slot=0, kind="dart", p1=0, p2=0)

        tm = torch.zeros((3, V5_NUM_TYPES), dtype=torch.bool)
        tm[:, [0, 7]] = True
        pm_p2_bits = _pack_slots_to_i32([[0], [0, 1], [0]])

        anc_ho = torch.randn((3, 16), dtype=torch.float32)
        anc_tl = torch.zeros((3, V5_NUM_TYPES), dtype=torch.float32)
        anc_tl[0, 0] = 0.0
        anc_tl[0, 7] = math.log(3.0)  # raw p_anc(Wait1) = 0.25, raw p_anc(UpgP2) = 0.75
        anc_tl[1, 0] = 0.0
        anc_tl[1, 7] = 1.0
        anc_tl[2, 0] = 0.0
        anc_tl[2, 7] = 2.0

        proj, raw_w1 = _project_eager_anchor_subbrf_p2(
            anc_model,
            anc_tl,
            anc_ho,
            obs,
            obs,
            tm,
            pm_p2_bits,
            bm24,
            use_cuda_amp=False,
            amp_dtype=torch.float32,
        )
        # raw_w1 is computed BEFORE masking col 7!
        self.assertAlmostEqual(float(raw_w1[0].item()), 0.25, places=6)
        # Row 0 (only sub-BRF farm): masked to -1e9
        self.assertAlmostEqual(float(proj[0, 7].item()), -1e9, places=1)
        # Row 1 (Dart + sub-BRF farm): exact log(q_non) shift
        with torch.no_grad():
            pl1 = anc_model.tower_ptr_logits(anc_ho[1:2], obs[1:2], torch.ones((1,), dtype=torch.int64))
            p2m1 = torch.zeros((1, NUM_TOWER_SLOTS), dtype=torch.bool)
            p2m1[0, [0, 1]] = True
            q_non_1 = float(F.softmax(pl1.masked_fill(~p2m1, -1e9), dim=-1)[0, 0].item())
        self.assertAlmostEqual(float(proj[1, 7].item()), 1.0 + math.log(max(q_non_1, 1e-6)), places=5)
        # Row 2 (Dart only): untouched
        self.assertTrue(torch.equal(proj[2], anc_tl[2]))

    def test_premask_nonwait_mult_preservation_standalone_and_preprojected(self) -> None:
        """
        Verifies that masking `UpgradeP2` NEVER deflates `nonwait_mult`!
        Constructs a 2-row batch:
          - Row 0: Pure Wait1 tick (`p_anc_raw(Wait1) = 1.0`, `w_0 = 1.0`), `KL_0 = k0`.
          - Row 1: Farm-P2 tick (`p_anc_raw(Wait1) = 0.20, p_anc_raw(UpgP2) = 0.80`),
            so pre-mask `w_1 = 1 + (6 - 1) * (1 - 0.20) = 5.0` (vs deflated `1.0` if computed post-mask!).
        """
        obs = _make_obs(2, rnd=10, cash=500.0)
        _set_own_tower(obs, 1, slot=0, kind="farm", p1=1, p2=0)

        tm = torch.zeros((2, V5_NUM_TYPES), dtype=torch.bool)
        tm[0, [0, 6]] = True
        tm[1, [0, 7]] = True

        anc_raw = torch.zeros((2, V5_NUM_TYPES), dtype=torch.float32)
        anc_raw[0, 0] = 20.0   # p_anc_raw(Wait1) ~= 1.0 -> w_0 = 1.0
        anc_raw[0, 6] = 0.0
        anc_raw[1, 0] = math.log(0.20)
        anc_raw[1, 7] = math.log(0.80)  # p_anc_raw(Wait1) = 0.20 -> expected w_1 = 5.0!

        cur_tl = torch.zeros((2, V5_NUM_TYPES), dtype=torch.float32)
        cur_tl[0, 0] = 0.0
        cur_tl[0, 6] = 0.0   # KL_0 = ln(2)
        cur_tl[1, 0] = 0.0
        cur_tl[1, 7] = 3.0   # After masking row 1 col 7 -> anc puts 1.0 on col 0 -> KL_1 = log(1 + exp(3))

        k0 = math.log(2.0)
        k1 = math.log(1.0 + math.exp(3.0))
        expected_premask = (1.0 * k0 + 5.0 * k1) / (1.0 + 5.0)
        deflated_postmask = (1.0 * k0 + 1.0 * k1) / (1.0 + 1.0)
        self.assertGreater(expected_premask - deflated_postmask, 0.5)

        # (a) Standalone compute_masked_kl_anchor (raw anc_logits + mask_subbrf_farm_p2=True)
        kl_standalone = compute_masked_kl_anchor(
            cur_tl,
            anc_raw,
            tm,
            nonwait_mult=6.0,
            obs=obs,
            mask_subbrf_farm_p2=True,
        )
        self.assertAlmostEqual(float(kl_standalone.item()), expected_premask, places=5)

        # (b) Pre-projected rollout path (anc_logits already masked + p_anc_wait1_raw passed in)
        raw_w1 = F.softmax(anc_raw.masked_fill(~tm, -1e9), dim=-1)[:, 0]
        anc_preproj = anc_raw.clone()
        anc_preproj[1, 7] = -1e9
        kl_preproj = compute_masked_kl_anchor(
            cur_tl,
            anc_preproj,
            tm,
            nonwait_mult=6.0,
            obs=obs,
            mask_subbrf_farm_p2=True,
            p_anc_wait1_raw=raw_w1,
            anc_p2_preprojected=True,
        )
        self.assertAlmostEqual(float(kl_preproj.item()), expected_premask, places=5)

    # =========================================================================
    # Feature 2: Self-Normalized Complementary NLL (`--kl-anchor-subbrf-p2-beta`)
    # =========================================================================

    def test_subbrf_p2_beta_schedule_exact_zero_tail(self) -> None:
        # critic_warmup=20, anneal_end=250, total_updates=750, beta_init=0.05
        # hold_end = max(21, round(0.60 * 250)) = 150
        self.assertEqual(compute_subbrf_p2_beta(1, 0.05, 20, 250, 750), 0.0)
        self.assertEqual(compute_subbrf_p2_beta(20, 0.05, 20, 250, 750), 0.0)
        self.assertAlmostEqual(compute_subbrf_p2_beta(21, 0.05, 20, 250, 750), 0.05, places=7)
        self.assertAlmostEqual(compute_subbrf_p2_beta(150, 0.05, 20, 250, 750), 0.05, places=7)
        self.assertAlmostEqual(compute_subbrf_p2_beta(200, 0.05, 20, 250, 750), 0.025, places=7)
        self.assertAlmostEqual(compute_subbrf_p2_beta(249, 0.05, 20, 250, 750), 0.0005, places=7)
        # Exact 0.0 at anneal_end and across the entire 500u pure-RL tail (251..750)!
        self.assertEqual(compute_subbrf_p2_beta(250, 0.05, 20, 250, 750), 0.0)
        self.assertEqual(compute_subbrf_p2_beta(251, 0.05, 20, 250, 750), 0.0)
        self.assertEqual(compute_subbrf_p2_beta(500, 0.05, 20, 250, 750), 0.0)
        self.assertEqual(compute_subbrf_p2_beta(750, 0.05, 20, 250, 750), 0.0)
        # Disabled when beta_init <= 0
        self.assertEqual(compute_subbrf_p2_beta(100, 0.0, 20, 250, 750), 0.0)

    def test_subbrf_p2_complementary_nll_gradients_and_brf_safety(self) -> None:
        torch.manual_seed(23)
        model = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM,
            num_types=V5_NUM_TYPES,
            spatial_arch="oracle_ptr",
            z_dim=4,
            hidden=32,
            gru_dim=16,
            ptr_dim=8,
            map_summary_dim=0,
        ).train()

        # Case 1: Saturated p_cur(7) = 0.85 across ALL rounds (including R22!)
        # Row 0 (R12): Farm 1-0 (slot 0) + Dart 0-0 (slot 1), both legal in p2_mask
        # Row 1 (R22): Farm 2-1 (slot 0) only (R18+ $3,500 2-2 leak -> MUST still be active!)
        # Row 2 (R24): 4-0 BRF (slot 0) + 4-1 BRF (slot 1) -> MUST be excluded (untouched)!
        obs = _make_obs(3, rnd=12, cash=4000.0)
        obs[1, 0] = 22.0 / 40.0
        obs[2, 0] = 24.0 / 40.0
        _set_own_tower(obs, 0, slot=0, kind="farm", p1=1, p2=0)
        _set_own_tower(obs, 0, slot=1, kind="dart", p1=0, p2=0)
        _set_own_tower(obs, 1, slot=0, kind="farm", p1=2, p2=1)
        _set_own_tower(obs, 2, slot=0, kind="farm", p1=4, p2=0)
        _set_own_tower(obs, 2, slot=1, kind="farm", p1=4, p2=1)

        tm = torch.zeros((3, V5_NUM_TYPES), dtype=torch.bool)
        tm[:, [0, 7]] = True

        p2_mask = torch.zeros((3, NUM_TOWER_SLOTS), dtype=torch.bool)
        p2_mask[0, [0, 1]] = True
        p2_mask[1, [0]] = True
        p2_mask[2, [0, 1]] = True

        # Set Head-1 logits so p_cur(7) == 0.85 on all rows
        z7 = math.log(0.85 / 0.15)
        cur_tl = torch.zeros((3, V5_NUM_TYPES), dtype=torch.float32, requires_grad=True)
        with torch.no_grad():
            cur_tl[:, 7] = z7
        h_out = torch.randn((3, 16), dtype=torch.float32, requires_grad=True)

        # Capture pointer logits before backward to check directional effect on Farm vs Dart slot
        ptr_logits_hook = {}

        def _orig_ptr(h_ptr, obs_ptr, verb_idx):
            out = V5DFAGruPolicy.tower_ptr_logits(model, h_ptr, obs_ptr, verb_idx)
            out.retain_grad()
            ptr_logits_hook["pl"] = out
            return out

        model.tower_ptr_logits = _orig_ptr  # type: ignore[method-assign]
        loss, mean_p, has_act = compute_subbrf_p2_complementary_nll(
            model, cur_tl, h_out, obs, obs, tm, p2_mask
        )
        self.assertTrue(has_act)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss.item()), 0.5)
        self.assertGreater(float(mean_p.item()), 0.4)

        loss.backward()
        self.assertIsNotNone(cur_tl.grad)
        # Non-vanishing positive gradient on z_7 for Row 0 (R12) and Row 1 (R22) -> SGD pushes z_7 DOWN!
        self.assertGreater(float(cur_tl.grad[0, 7].item()), 0.05)
        self.assertGreater(float(cur_tl.grad[1, 7].item()), 0.25)
        # Row 2 (4-0/4-1 BRFs ONLY): ZERO gradient -> completely untouched!
        self.assertEqual(float(cur_tl.grad[2].abs().sum().item()), 0.0)

        # Pointer head gradients on Row 0 (mixed Farm slot 0 + Dart slot 1):
        # dL/d(pl_farm) > 0 (pushes sub-BRF Farm DOWN), dL/d(pl_dart) < 0 (pushes Dart UP)!
        pl_grad = ptr_logits_hook["pl"].grad
        self.assertIsNotNone(pl_grad)
        self.assertEqual(int(pl_grad.shape[0]), 2)  # ONLY active rows 0 and 1!
        self.assertGreater(float(pl_grad[0, 0].item()), 0.01)
        self.assertLess(float(pl_grad[0, 1].item()), -0.01)
        # Gradients also flow into model Head-2 parameters!
        self.assertIsNotNone(model.ptr_query.weight.grad)
        self.assertGreater(float(model.ptr_query.weight.grad.abs().sum().item()), 0.0)

    def test_subbrf_p2_complementary_nll_zero_active_rows_no_nan(self) -> None:
        model = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM,
            num_types=V5_NUM_TYPES,
            spatial_arch="oracle_ptr",
            z_dim=4,
            hidden=32,
            gru_dim=16,
            ptr_dim=8,
            map_summary_dim=0,
        ).train()
        # Only 4-0 BRF & Dart present -> M == 0 active rows
        obs = _make_obs(2, rnd=20, cash=4000.0)
        _set_own_tower(obs, 0, slot=0, kind="farm", p1=4, p2=0)
        _set_own_tower(obs, 1, slot=0, kind="dart", p1=0, p2=0)
        tm = torch.zeros((2, V5_NUM_TYPES), dtype=torch.bool)
        tm[:, [0, 7]] = True
        p2_mask = torch.zeros((2, NUM_TOWER_SLOTS), dtype=torch.bool)
        p2_mask[:, [0]] = True
        cur_tl = torch.zeros((2, V5_NUM_TYPES), dtype=torch.float32, requires_grad=True)
        h_out = torch.zeros((2, 16), dtype=torch.float32, requires_grad=True)

        loss, mean_p, has_act = compute_subbrf_p2_complementary_nll(
            model, cur_tl, h_out, obs, obs, tm, p2_mask
        )
        self.assertFalse(has_act)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(loss.item()), 0.0)
        self.assertEqual(float(mean_p.item()), 0.0)

        # Also check burn-in valid_grad=0 excludes active sub-BRF row cleanly
        obs_bi = _make_obs(1, rnd=10, cash=500.0)
        _set_own_tower(obs_bi, 0, slot=0, kind="farm", p1=1, p2=0)
        loss_bi, mean_p_bi, has_act_bi = compute_subbrf_p2_complementary_nll(
            model,
            cur_tl[:1],
            h_out[:1],
            obs_bi,
            obs_bi,
            tm[:1],
            p2_mask[:1],
            valid_grad=torch.zeros((1,), dtype=torch.float32),
        )
        self.assertFalse(has_act_bi)
        self.assertEqual(float(loss_bi.item()), 0.0)
        self.assertEqual(float(mean_p_bi.item()), 0.0)

    # =========================================================================
    # Feature 3: Anchor-Only Conversion & Republic Steering (`farm_conv_steer`)
    # =========================================================================

    def test_farm_conv_defer_mask_cases(self) -> None:
        """
        Tests `detect_farm_conv_defer_mask`:
          - Row 0: R2, 0 farms -> False (EarlyFarm% NEVER suppressed!)
          - Row 1: R4, 0 farms + 1 Dart -> False (EarlyFarm% NEVER suppressed!)
          - Row 2: R8, one 1-0 farm -> True (convert 1-0 -> 2-0 before buying new farm!)
          - Row 3: R12, one 2-0 farm, 0 Republics -> False (R12 < 13)
          - Row 4: R14, one 2-0 farm, 0 Republics -> True (Republic push R13..18!)
          - Row 5: R14, one 2-0 farm + one 3-0 Republic -> False (already has Republic!)
          - Row 6: R19, one 1-0 farm -> False (R19 > 18!)
          - Row 7: R18, one 2-0 farm, 0 Republics -> True (boundary R18 inclusive!)
        """
        obs = torch.zeros((8, V5_OBS_DIM), dtype=torch.float32)
        rounds = [2, 4, 8, 12, 14, 14, 19, 18]
        for i, r in enumerate(rounds):
            obs[i, 0] = float(r) / 40.0

        _set_own_tower(obs, 1, slot=0, kind="dart", p1=0, p2=0)
        _set_own_tower(obs, 2, slot=0, kind="farm", p1=1, p2=0)
        _set_own_tower(obs, 3, slot=0, kind="farm", p1=2, p2=0)
        _set_own_tower(obs, 4, slot=0, kind="farm", p1=2, p2=0)
        _set_own_tower(obs, 5, slot=0, kind="farm", p1=2, p2=0)
        _set_own_tower(obs, 5, slot=1, kind="farm", p1=3, p2=0)
        _set_own_tower(obs, 6, slot=0, kind="farm", p1=1, p2=0)
        _set_own_tower(obs, 7, slot=0, kind="farm", p1=2, p2=0)

        defer, has_sub30 = detect_farm_conv_defer_mask(obs)
        self.assertEqual(defer.tolist(), [False, False, True, False, True, False, False, True])
        self.assertEqual(has_sub30.tolist(), [False, False, True, True, True, True, True, True])

    def test_farm_conv_steer_in_compute_masked_kl_anchor(self) -> None:
        obs = _make_obs(3, rnd=3, cash=1050.0)
        obs[1, 0] = 8.0 / 40.0   # R8 with 1-0 farm -> steer active!
        obs[2, 0] = 19.0 / 40.0  # R19 with 1-0 farm -> steer OFF (> 18)!
        _set_own_tower(obs, 1, slot=0, kind="farm", p1=1, p2=0)
        _set_own_tower(obs, 2, slot=0, kind="farm", p1=1, p2=0)

        tm = torch.zeros((3, V5_NUM_TYPES), dtype=torch.bool)
        tm[:, [0, 4, 6]] = True  # Wait1(0), PlaceFarm(4), UpgradeP1(6)

        anc_tl = torch.zeros((3, V5_NUM_TYPES), dtype=torch.float32)
        anc_tl[:, 4] = 2.0  # Anchor prefers PlaceFarm
        anc_tl[:, 6] = 1.0  # UpgradeP1 secondary

        steer = 1.5
        # Row 0 (R3, 0 farms) & Row 2 (R19 > 18): exact same KL as farm_conv_steer=0.0
        for row in (0, 2):
            cur = torch.zeros((1, V5_NUM_TYPES), dtype=torch.float32)
            kl_on = compute_masked_kl_anchor(
                cur, anc_tl[row : row + 1], tm[row : row + 1], obs=obs[row : row + 1], farm_conv_steer=steer
            )
            kl_off = compute_masked_kl_anchor(
                cur, anc_tl[row : row + 1], tm[row : row + 1], obs=obs[row : row + 1], farm_conv_steer=0.0
            )
            self.assertAlmostEqual(float(kl_on.item()), float(kl_off.item()), places=6)

        # Row 1 (R8, 1-0 farm): anchor PlaceFarm(4) -= 1.5 (-> 0.5), UpgradeP1(6) += 1.5 (-> 2.5)!
        cur_1 = torch.zeros((1, V5_NUM_TYPES), dtype=torch.float32, requires_grad=True)
        kl_1 = compute_masked_kl_anchor(
            cur_1, anc_tl[1:2], tm[1:2], obs=obs[1:2], farm_conv_steer=steer
        )
        anc_ref = anc_tl[1:2].clone()
        anc_ref[0, 4] -= steer
        anc_ref[0, 6] += steer
        kl_ref = compute_masked_kl_anchor(cur_1.detach(), anc_ref, tm[1:2])
        self.assertAlmostEqual(float(kl_1.item()), float(kl_ref.item()), places=6)

        # Gradient pulls uniform learner strongly TOWARD UpgradeP1(6) (grad < 0) vs PlaceFarm(4)!
        kl_1.backward()
        self.assertIsNotNone(cur_1.grad)
        self.assertLess(float(cur_1.grad[0, 6].item()), -0.3)
        self.assertGreater(float(cur_1.grad[0, 4].item()), float(cur_1.grad[0, 6].item()) + 0.5)

        # Schedule check: linear decay from steer to exact 0.0 at kl_anchor_anneal_end
        self.assertAlmostEqual(compute_kl_anchor_coef(1, 1.5, 0.0, 250, 750), 1.5, places=6)
        self.assertEqual(compute_kl_anchor_coef(250, 1.5, 0.0, 250, 750), 0.0)
        self.assertEqual(compute_kl_anchor_coef(251, 1.5, 0.0, 250, 750), 0.0)
        self.assertEqual(compute_kl_anchor_coef(750, 1.5, 0.0, 250, 750), 0.0)


if __name__ == "__main__":
    unittest.main()
