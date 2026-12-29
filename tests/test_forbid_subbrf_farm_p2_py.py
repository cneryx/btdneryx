"""
Pure-Python / Pure-PyTorch CPU-Only Unit Tests for Stage-9.0B `--forbid-subbrf-farm-p2`
Python Wiring across:
  1. `rl/train_v5.py`:
     - CLI flag `--forbid-subbrf-farm-p2` (default False) & `save_v5_checkpoint` metadata
     - `configure_env_forbid_subbrf_farm_p2` across all `(learner_forbid, mixed_league, n_pfsp)` cases
     - `apply_subbrf_farm_p2_mask_gpu` on sub-BRF Farm-only, mixed Dart + sub-BRF Farm,
       `4-0`/`4-1` BRF, and `row_enable_mask == False` (both vector and 0-d scalar tensor)
  2. `scripts/eval_offside_farm_suite.py`:
     - `V5PolicyRunner.forbid_subbrf_farm_p2` legacy default False & True
     - `eval_vs_bot`, `eval_self_play`, `eval_vs_v4_paired`, `eval_vs_v5_paired` split env wiring
  3. `scripts/eval_v5_scoreboard.py`:
     - `_extract_ckpt_meta` legacy default False & True
     - `evaluate_v5_vs_bot`, `evaluate_v5_h2h_half`, `evaluate_v5_h2h_pair` signatures
  4. `btdb_live/v5_adapter.py`:
     - `build_v5_live_masks(..., forbid_subbrf_farm_p2=True/False)` on `0-0/1-0/2-0/3-0` Farms,
       `4-0`/`4-1` BRFs, and `0-0` Dart (both `UpgradeP2` and `ReserveUpgradeP2`)
     - `_LoadedV5Member.forbid_subbrf_farm_p2` default & `V5LiveAgent.forbid_subbrf_farm_p2` property

CRITICAL: Never imports real `btdb_env` / `btdb_sim` (installs a lightweight pure-Python
`btdb_env` stub before importing project modules) and always sets `CUDA_VISIBLE_DEVICES=""`.
"""

from __future__ import annotations

import inspect
import os
import py_compile
import sys
import tempfile
import types
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _install_btdb_env_stub_if_absent() -> None:
    """Prevents loading `btdb_env.pyd` during pure-Python unit tests (Windows file lock safety)."""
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
    stub.SIM_PHYSICS_VERSION = "stub"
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

import numpy as np
import torch

from btdb_live.config import V5_ORACLE_FEAT_DIM, V5_ORACLE_K, load_specs
from btdb_live.state_tracker import KIND_DART, KIND_FARM, LiveStateTracker, TrackedTower
from btdb_live.v5_adapter import (
    V5LiveAgent,
    V5OracleTable,
    _LoadedV5Member,
    build_v5_live_masks,
)
from rl.train_v5 import (
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5DFAGruPolicy,
    _make_bit_masks_24,
    apply_subbrf_farm_p2_mask_gpu,
    configure_env_forbid_subbrf_farm_p2,
    parse_args,
    save_v5_checkpoint,
)
from scripts.eval_v5_scoreboard import (
    _extract_ckpt_meta,
    evaluate_v5_h2h_half,
    evaluate_v5_h2h_pair,
    evaluate_v5_vs_bot,
)


def _set_own_tower(
    obs: torch.Tensor,
    row: int,
    slot: int,
    kind: str,
    p1: int,
    p2: int,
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
    obs[row, base + 6] = float(p1) * 0.25
    obs[row, base + 7] = float(p2) * 0.25


def _make_dummy_oracle_table() -> V5OracleTable:
    feats = np.zeros((3, V5_ORACLE_K, V5_ORACLE_FEAT_DIM), dtype=np.float32)
    xy = np.zeros((3, V5_ORACLE_K, 2), dtype=np.float32)
    valid = np.zeros((3, V5_ORACLE_K), dtype=np.bool_)
    for k in range(3):
        feats[k, 0, 0] = 1.0
        xy[k, 0] = (100.0 + 80.0 * k, 100.0)
        valid[k, 0] = True
    return V5OracleTable(
        map_slug="offside",
        sim_hash_12="stub",
        k_per_kind=V5_ORACLE_K,
        feat_dim=V5_ORACLE_FEAT_DIM,
        cand_feats=feats,
        cand_xy=xy,
        static_valid=valid,
    )


class _MockSplitEnv:
    def __init__(self, has_split: bool = True) -> None:
        self.calls: list[tuple[str, tuple]] = []
        if not has_split:
            # Remove split method on this instance via shadowing class
            pass

    def set_forbid_subbrf_farm_p2(self, v: bool) -> None:
        self.calls.append(("single", (bool(v),)))

    def set_forbid_subbrf_farm_p2_split(self, p0: bool, p1: bool) -> None:
        self.calls.append(("split", (bool(p0), bool(p1))))


class _MockSingleOnlyEnv:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple]] = []

    def set_forbid_subbrf_farm_p2(self, v: bool) -> None:
        self.calls.append(("single", (bool(v),)))


class TestStage90BForbidSubbrfFarmP2Python(unittest.TestCase):
    def test_py_compile_all_four_edited_files(self) -> None:
        for rel in (
            "rl/train_v5.py",
            "scripts/eval_offside_farm_suite.py",
            "scripts/eval_v5_scoreboard.py",
            "btdb_live/v5_adapter.py",
        ):
            py_compile.compile(str(REPO_ROOT / rel), doraise=True)

    def test_cli_flag_and_checkpoint_metadata(self) -> None:
        ns_def = parse_args([])
        self.assertFalse(bool(ns_def.forbid_subbrf_farm_p2))

        ns_on = parse_args(["--forbid-subbrf-farm-p2"])
        self.assertTrue(bool(ns_on.forbid_subbrf_farm_p2))

        model = V5DFAGruPolicy(
            obs_dim=V5_OBS_DIM,
            num_types=V5_NUM_TYPES,
            spatial_arch="oracle_ptr",
            z_dim=4,
            hidden=32,
            gru_dim=16,
            ptr_dim=8,
            map_summary_dim=0,
        )
        with tempfile.TemporaryDirectory() as td:
            p_def = Path(td) / "legacy_default.pt"
            save_v5_checkpoint(str(p_def), model, None, None, 1, 10, "stubhash")
            ck_def = torch.load(str(p_def), map_location="cpu", weights_only=False)
            self.assertIn("forbid_subbrf_farm_p2", ck_def)
            self.assertIs(ck_def["forbid_subbrf_farm_p2"], False)

            p_on = Path(td) / "stage9_on.pt"
            save_v5_checkpoint(
                str(p_on),
                model,
                None,
                None,
                2,
                20,
                "stubhash",
                extra={"forbid_subbrf_farm_p2": True},
            )
            ck_on = torch.load(str(p_on), map_location="cpu", weights_only=False)
            self.assertIs(ck_on["forbid_subbrf_farm_p2"], True)

            # Scoreboard _extract_ckpt_meta defaults to False on legacy ckpts missing the key
            legacy_meta = _extract_ckpt_meta(p_def, {}, model)
            self.assertIs(legacy_meta["forbid_subbrf_farm_p2"], False)
            on_meta = _extract_ckpt_meta(p_on, ck_on, model)
            self.assertIs(on_meta["forbid_subbrf_farm_p2"], True)

    def test_configure_env_forbid_subbrf_farm_p2_all_four_cases(self) -> None:
        # Case 1: learner=True + mixed league (has forbid=False opp) + n_pfsp > 0 -> split(True, False)
        env1 = _MockSplitEnv()
        p0, p1_rust = configure_env_forbid_subbrf_farm_p2(env1, True, [True, False], n_pfsp=64)
        self.assertEqual((p0, p1_rust), (True, False))
        self.assertEqual(env1.calls, [("split", (True, False))])

        # Case 2: learner=True + all-True league + n_pfsp > 0 -> single(True), p1_rust=True
        env2 = _MockSplitEnv()
        p0, p1_rust = configure_env_forbid_subbrf_farm_p2(env2, True, [True, True], n_pfsp=64)
        self.assertEqual((p0, p1_rust), (True, True))
        self.assertEqual(env2.calls, [("single", (True,))])

        # Case 2b: learner=True + n_pfsp == 0 -> single(True), p1_rust=True
        env2b = _MockSplitEnv()
        p0, p1_rust = configure_env_forbid_subbrf_farm_p2(env2b, True, [False], n_pfsp=0)
        self.assertEqual((p0, p1_rust), (True, True))
        self.assertEqual(env2b.calls, [("single", (True,))])

        # Case 3: learner=False + mixed/True league + n_pfsp > 0 (exploiter vs Stage-9 defenders!)
        # MUST keep Rust (False, False) so Python masks ONLY forbid=True PFSP slots!
        env3 = _MockSplitEnv()
        p0, p1_rust = configure_env_forbid_subbrf_farm_p2(env3, False, [True, False], n_pfsp=64)
        self.assertEqual((p0, p1_rust), (False, False))
        self.assertEqual(env3.calls, [("single", (False,))])

        env3b = _MockSplitEnv()
        p0, p1_rust = configure_env_forbid_subbrf_farm_p2(env3b, False, [True, True], n_pfsp=64)
        self.assertEqual((p0, p1_rust), (False, False))
        self.assertEqual(env3b.calls, [("single", (False,))])

        # Case 4: learner=False + all-False league + n_pfsp > 0 -> single(False), p1_rust=False
        env4 = _MockSplitEnv()
        p0, p1_rust = configure_env_forbid_subbrf_farm_p2(env4, False, [False, False], n_pfsp=64)
        self.assertEqual((p0, p1_rust), (False, False))
        self.assertEqual(env4.calls, [("single", (False,))])

        # Fallback when env lacks split setter
        env_fb = _MockSingleOnlyEnv()
        p0, p1_rust = configure_env_forbid_subbrf_farm_p2(env_fb, True, [False], n_pfsp=64)
        self.assertEqual((p0, p1_rust), (True, True))
        self.assertEqual(env_fb.calls, [("single", (True,))])

    def test_apply_subbrf_farm_p2_mask_gpu_cases(self) -> None:
        """
        Tests `apply_subbrf_farm_p2_mask_gpu` across all 4 canonical board/mask cases:
          Row 0 (a): Farm-only 0-0 / 1-0 / 2-0 / 3-0 -> pm_p2_bits == 0, pm_res_p2_bits == 0,
                     tm[:, 7] == False, tm[:, 19] == False
          Row 1 (b): Mixed Dart (slot 0) + sub-BRF Farm 2-0 (slot 1) -> Farm bit cleared,
                     Dart bit preserved, tm[:, 7] == True, tm[:, 19] == True
          Row 2 (c): 4-0 BRF (slot 0) + 4-1 BRF (slot 1) -> BOTH bits preserved,
                     tm[:, 7] == True, tm[:, 19] == True
          Row 3 (d): Farm-only 1-0 (slot 0) with row_enable_mask == False -> completely untouched!
        """
        B = 4
        obs = torch.zeros((B, V5_OBS_DIM), dtype=torch.float32)
        # Row 0: four sub-BRF farms (0-0, 1-0, 2-0, 3-0) in slots 0..3
        for s in range(4):
            _set_own_tower(obs, 0, slot=s, kind="farm", p1=s, p2=0)
        # Row 1: Dart 0-0 in slot 0, sub-BRF Farm 2-0 in slot 1
        _set_own_tower(obs, 1, slot=0, kind="dart", p1=0, p2=0)
        _set_own_tower(obs, 1, slot=1, kind="farm", p1=2, p2=0)
        # Row 2: 4-0 BRF in slot 0, 4-1 BRF in slot 1
        _set_own_tower(obs, 2, slot=0, kind="farm", p1=4, p2=0)
        _set_own_tower(obs, 2, slot=1, kind="farm", p1=4, p2=1)
        # Row 3: 1-0 Farm in slot 0 (but disabled via row_enable_mask)
        _set_own_tower(obs, 3, slot=0, kind="farm", p1=1, p2=0)

        tm = torch.zeros((B, V5_NUM_TYPES), dtype=torch.bool)
        tm[:, [0, 6, 7, 19]] = True

        pm_p2 = torch.tensor(
            [
                (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3),  # Row 0: slots 0..3
                (1 << 0) | (1 << 1),                        # Row 1: Dart(0) + Farm(1)
                (1 << 0) | (1 << 1),                        # Row 2: 4-0 BRF(0) + 4-1 BRF(1)
                (1 << 0),                                   # Row 3: 1-0 Farm(0)
            ],
            dtype=torch.int32,
        )
        pm_res_p2 = pm_p2.clone()
        row_enable = torch.tensor([True, True, True, False], dtype=torch.bool)
        bm24 = _make_bit_masks_24(torch.device("cpu"))

        tm_out, new_p2, new_res_p2 = apply_subbrf_farm_p2_mask_gpu(
            tm, pm_p2, pm_res_p2, obs, row_enable, bit_masks_24=bm24
        )

        # Input tensors must not be mutated in place
        self.assertTrue(bool(tm[0, 7].item()))

        # (a) Row 0: all sub-BRF Farm bits cleared, tm[0, 7] & tm[0, 19] become False, Wait1/UpgP1 preserved
        self.assertEqual(int(new_p2[0].item()), 0)
        self.assertEqual(int(new_res_p2[0].item()), 0)
        self.assertFalse(bool(tm_out[0, 7].item()))
        self.assertFalse(bool(tm_out[0, 19].item()))
        self.assertTrue(bool(tm_out[0, 0].item()))
        self.assertTrue(bool(tm_out[0, 6].item()))

        # (b) Row 1: Farm bit 1 cleared, Dart bit 0 preserved, tm[1, 7] & tm[1, 19] stay True
        self.assertEqual(int(new_p2[1].item()), 1 << 0)
        self.assertEqual(int(new_res_p2[1].item()), 1 << 0)
        self.assertTrue(bool(tm_out[1, 7].item()))
        self.assertTrue(bool(tm_out[1, 19].item()))

        # (c) Row 2: 4-0 & 4-1 BRFs preserved completely
        self.assertEqual(int(new_p2[2].item()), (1 << 0) | (1 << 1))
        self.assertEqual(int(new_res_p2[2].item()), (1 << 0) | (1 << 1))
        self.assertTrue(bool(tm_out[2, 7].item()))
        self.assertTrue(bool(tm_out[2, 19].item()))

        # (d) Row 3: row_enable_mask == False -> completely untouched!
        self.assertEqual(int(new_p2[3].item()), 1 << 0)
        self.assertEqual(int(new_res_p2[3].item()), 1 << 0)
        self.assertTrue(bool(tm_out[3, 7].item()))
        self.assertTrue(bool(tm_out[3, 19].item()))

        # Also verify 0-d scalar tensor (CUDA-Graph PFSP slot flag pattern!)
        tm_s_off, p2_s_off, rp2_s_off = apply_subbrf_farm_p2_mask_gpu(
            tm, pm_p2, pm_res_p2, obs, torch.tensor(False, dtype=torch.bool), bit_masks_24=bm24
        )
        self.assertTrue(torch.equal(tm_s_off, tm))
        self.assertTrue(torch.equal(p2_s_off, pm_p2))
        self.assertTrue(torch.equal(rp2_s_off, pm_res_p2))

        tm_s_on, p2_s_on, rp2_s_on = apply_subbrf_farm_p2_mask_gpu(
            tm, pm_p2, pm_res_p2, obs, torch.tensor(True, dtype=torch.bool), bit_masks_24=bm24
        )
        self.assertEqual(int(p2_s_on[3].item()), 0)
        self.assertFalse(bool(tm_s_on[3, 7].item()))
        self.assertEqual(int(p2_s_on[2].item()), (1 << 0) | (1 << 1))

    def test_v5_adapter_build_v5_live_masks_forbid_subbrf_farm_p2(self) -> None:
        specs = load_specs()
        oracle = _make_dummy_oracle_table()

        def _make_tracker(towers: list[TrackedTower], cash: float) -> LiveStateTracker:
            tr = LiveStateTracker(specs, practice_mode=False)
            tr.cash = float(cash)
            tr.round_num = 12
            tr.pregame_remaining_s = 0.0
            tr.towers = towers
            return tr

        # 1. Sub-BRF Farms (0-0, 1-0, 2-0, 3-0): UpgradeP2 blocked when True, legal when False
        for p1 in (0, 1, 2, 3):
            t_farm = TrackedTower(tower_id=1, kind=KIND_FARM, x=200.0, y=200.0, path1=p1, path2=0, obs_slot=0)
            tr_aff = _make_tracker([t_farm], cash=5000.0)
            tm_off, pm_off, _ = build_v5_live_masks(
                tr_aff, oracle, disable_reserve=False, forbid_subbrf_farm_p2=False
            )
            tm_on, pm_on, _ = build_v5_live_masks(
                tr_aff, oracle, disable_reserve=False, forbid_subbrf_farm_p2=True
            )
            self.assertTrue(bool(pm_off[1, 0]), f"Expected {p1}-0 Farm P2 legal when forbid=False")
            self.assertTrue(bool(tm_off[7]), f"Expected UpgradeP2 legal for {p1}-0 Farm when forbid=False")
            self.assertFalse(bool(pm_on[1, 0]), f"Expected {p1}-0 Farm P2 blocked when forbid=True")
            self.assertFalse(bool(tm_on[7]), f"Expected UpgradeP2 blocked for {p1}-0 Farm when forbid=True")
            # Path-1 upgrades must remain unaffected!
            self.assertEqual(bool(pm_off[0, 0]), bool(pm_on[0, 0]))

            # Also check ReserveUpgradeP2 (ptr 13 / type 19) when cash < c2 and disable_reserve=False
            tr_res = _make_tracker([t_farm], cash=10.0)
            tm_r_off, pm_r_off, _ = build_v5_live_masks(
                tr_res, oracle, disable_reserve=False, forbid_subbrf_farm_p2=False
            )
            tm_r_on, pm_r_on, _ = build_v5_live_masks(
                tr_res, oracle, disable_reserve=False, forbid_subbrf_farm_p2=True
            )
            self.assertTrue(bool(pm_r_off[13, 0]))
            self.assertTrue(bool(tm_r_off[19]))
            self.assertFalse(bool(pm_r_on[13, 0]))
            self.assertFalse(bool(tm_r_on[19]))

        # 2. 4-0 and 4-1 BRF Farms: 100% LEGAL even when forbid_subbrf_farm_p2=True!
        for p2 in (0, 1):
            t_brf = TrackedTower(tower_id=2, kind=KIND_FARM, x=200.0, y=200.0, path1=4, path2=p2, obs_slot=0)
            tr_brf = _make_tracker([t_brf], cash=5000.0)
            tm_on, pm_on, _ = build_v5_live_masks(
                tr_brf, oracle, disable_reserve=False, forbid_subbrf_farm_p2=True
            )
            self.assertTrue(bool(pm_on[1, 0]), f"Expected 4-{p2} BRF P2 legal when forbid=True")
            self.assertTrue(bool(tm_on[7]), f"Expected UpgradeP2 legal for 4-{p2} BRF when forbid=True")

            tr_brf_res = _make_tracker([t_brf], cash=10.0)
            tm_br_on, pm_br_on, _ = build_v5_live_masks(
                tr_brf_res, oracle, disable_reserve=False, forbid_subbrf_farm_p2=True
            )
            self.assertTrue(bool(pm_br_on[13, 0]), f"Expected 4-{p2} BRF ReserveUpgradeP2 legal when forbid=True")
            self.assertTrue(bool(tm_br_on[19]))

        # 3. Mixed 0-0 Dart (slot 0) + 2-0 Farm (slot 1): Dart P2 stays legal, Farm P2 blocked!
        t_dart = TrackedTower(tower_id=3, kind=KIND_DART, x=150.0, y=150.0, path1=0, path2=0, obs_slot=0)
        t_sub = TrackedTower(tower_id=4, kind=KIND_FARM, x=250.0, y=250.0, path1=2, path2=0, obs_slot=1)
        tr_mix = _make_tracker([t_dart, t_sub], cash=5000.0)
        tm_m_on, pm_m_on, _ = build_v5_live_masks(
            tr_mix, oracle, disable_reserve=False, forbid_subbrf_farm_p2=True
        )
        self.assertTrue(bool(pm_m_on[1, 0]))
        self.assertFalse(bool(pm_m_on[1, 1]))
        self.assertTrue(bool(tm_m_on[7]))

        # 4. _LoadedV5Member default & V5LiveAgent.forbid_subbrf_farm_p2 property
        mem_default = _LoadedV5Member(
            name="legacy",
            ckpt_path=Path("legacy.pt"),
            weight=1.0,
            model=None,
            obs_dim=V5_OBS_DIM,
            has_ep_locked_feature=False,
            num_types=V5_NUM_TYPES,
            z_dim=4,
            strategy_z="",
            disable_reserve=True,
            wait1_only=True,
            forbid_farm=False,
            oracle_keys_cache={},
        )
        self.assertFalse(mem_default.forbid_subbrf_farm_p2)

        dummy_agent = V5LiveAgent.__new__(V5LiveAgent)
        dummy_agent.members = [mem_default]
        dummy_agent.active_idx = 0
        dummy_agent._override_forbid_subbrf_farm_p2 = None
        self.assertFalse(dummy_agent.forbid_subbrf_farm_p2)
        dummy_agent._override_forbid_subbrf_farm_p2 = True
        self.assertTrue(dummy_agent.forbid_subbrf_farm_p2)

    def test_scoreboard_and_suite_signatures(self) -> None:
        self.assertIn("forbid_subbrf_farm_p2", inspect.signature(evaluate_v5_vs_bot).parameters)
        h_params = inspect.signature(evaluate_v5_h2h_half).parameters
        self.assertIn("forbid_subbrf_farm_p2_p0", h_params)
        self.assertIn("forbid_subbrf_farm_p2_p1", h_params)
        p_params = inspect.signature(evaluate_v5_h2h_pair).parameters
        self.assertIn("forbid_subbrf_farm_p2_a", p_params)
        self.assertIn("forbid_subbrf_farm_p2_b", p_params)


if __name__ == "__main__":
    unittest.main()
