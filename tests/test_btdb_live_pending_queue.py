"""
CPU-only unit tests for FIFO Pending Expectation Queue with Cascade Rollback
(regression fix for offside_right ticks 440-449 imaginary 4-1 Juggernaut bug)
and strict confirmed-Farm Monkey Farmer gate (tick 410 fix).

Run (STRICTLY CPU-ONLY):
    $env:CUDA_VISIBLE_DEVICES="-1"; $env:RAYON_NUM_THREADS="2"
    .\\.venv\\Scripts\\python.exe -m unittest -v tests/test_btdb_live_pending_queue.py
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

# Enforce strict CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("RAYON_NUM_THREADS", "2")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from btdb_live import run_live as run_live_mod
from btdb_live.capture import ClientRect
from btdb_live.config import MAP_HEIGHT, MAP_WIDTH, load_specs
from btdb_live.map_loader import load_map_profile
from btdb_live.state_tracker import (
    KIND_DART,
    KIND_FARM,
    LiveStateTracker,
    PendingExpectation,
    TrackedTower,
)
from btdb_live.v5_adapter import (
    V5DecodedAction,
    V5LiveAgent,
    load_v5_oracle_table,
)
from btdb_live.vision import HudReading


def _make_dummy_v5_agent(specs) -> V5LiveAgent:
    """Create a lightweight V5LiveAgent shell for testing `apply_decoded_action` without loading weights."""
    agent = object.__new__(V5LiveAgent)
    agent.specs = specs
    agent._override_disable_reserve = True
    agent.reserved_intent = None
    return agent


class TestPendingQueueCascadeRollback(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.specs = load_specs()
        cls.mprof = load_map_profile("offside", legacy_offside=False)
        cls.oracle = load_v5_oracle_table("offside")

    def _valid_cand(self, kind: int, skip: int = 0) -> tuple[int, tuple[float, float]]:
        valid = np.flatnonzero(self.oracle.static_valid[kind])
        self.assertGreater(valid.size, skip)
        c_idx = int(valid[skip])
        xy = (float(self.oracle.cand_xy[kind, c_idx, 0]), float(self.oracle.cand_xy[kind, c_idx, 1]))
        return c_idx, xy

    # ------------------------------------------------------------------
    # 1. Exact regression test for offside_right ticks 440-449
    # ------------------------------------------------------------------
    def test_1_offside_right_ticks_440_449_place_fail_with_4_rapid_upgrades_cascade_rollbacks(self) -> None:
        """
        Reproduces `offside_right` ticks 440-449:
          - PlaceDart[c4] ($200) fails in real BTDB1 (HUD cash stays $2,341).
          - 4 rapid UpgradeP1/P2[s4] clicks fire every 0.30s before cash verification clears.
          - All 5 entries remain queued (never overwritten!) and at t + 0.90s ALL cascade-rollback:
            s4 is completely purged from tracker.towers, cash stays $2,341, _pending_queue is empty,
            and (KIND_DART, cand_idx) records a placement miss.
        """
        tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.mprof)
        agent = _make_dummy_v5_agent(self.specs)
        tracker.time_s = 191.50
        tracker.cash = 2341.0

        # Pre-populate 4 existing towers in slots s0..s3 so the new Dart takes exact slot s4
        for s_idx in range(4):
            cx, cy = self.mprof.dart_zones[s_idx]
            tracker.towers.append(
                TrackedTower(
                    tower_id=tracker._next_tower_id,
                    kind=KIND_DART if s_idx < 3 else KIND_FARM,
                    x=cx,
                    y=cy,
                    total_invested=200.0 if s_idx < 3 else 1000.0,
                    obs_slot=s_idx,
                    cash_confirmed=True,
                )
            )
            tracker._next_tower_id += 1

        c_idx = 4 if bool(self.oracle.static_valid[KIND_DART, 4]) else self._valid_cand(KIND_DART, 0)[0]
        xy = (float(self.oracle.cand_xy[KIND_DART, c_idx, 0]), float(self.oracle.cand_xy[KIND_DART, c_idx, 1]))

        # Tick 440: PlaceDart[c4] ($200) fails on screen -> s4 added optimistically, pending #1 queued
        p_place = agent.apply_decoded_action(
            V5DecodedAction(act_type=3, act_name="PlaceDart", oracle_cand_idx=c_idx, tower_xy=xy, tower_kind=KIND_DART),
            tracker,
            map_profile=self.mprof,
        )
        self.assertEqual(p_place["type"], "place")
        self.assertEqual(p_place["obs_slot"], 4)
        s4_id = int(p_place["tower_id"])
        self.assertEqual(len(tracker.towers), 5)
        self.assertEqual(len(tracker._pending_queue), 1)

        # Ticks 441, 442, 443, 445: 4 rapid upgrades on s4 (P1 0->1, P1 1->2, P1 2->3, P2 0->1)
        # spaced 0.30s apart while OCR cash stays absent/unchanged before verification settles.
        # Every single entry MUST append to `_pending_queue` rather than overwriting PlaceDart!
        upgrade_seq = [
            (6, "UpgradeP1", 0),
            (6, "UpgradeP1", 0),
            (6, "UpgradeP1", 0),
            (7, "UpgradeP2", 1),
        ]
        for act_type, act_name, upg_path in upgrade_seq:
            tracker.advance_timers(0.30)
            plan_u = agent.apply_decoded_action(
                V5DecodedAction(act_type=act_type, act_name=act_name, ptr_slot=4, upgrade_path=upg_path),
                tracker,
                map_profile=self.mprof,
            )
            self.assertEqual(plan_u["type"], "upgrade")
            self.assertEqual(plan_u["tower_id"], s4_id)

        self.assertEqual(len(tracker._pending_queue), 5, "Place + 4 upgrades must ALL be retained in FIFO queue")
        self.assertEqual(tracker._pending_queue[0].kind, "place")
        self.assertEqual(tracker._pending_queue[0].tower_id, s4_id)

        # HUD cash is STILL $2,341 (>= 0.90s after PlaceDart) -> PlaceDart rolls back AND cascades all 4 upgrades!
        note = tracker.update_from_hud(HudReading(cash=2341.0))
        self.assertIsNotNone(note)
        self.assertIn("rollback", note.lower())
        self.assertEqual(tracker._pending_queue, [], "Cascade rollback must clear PlaceDart + all 4 queued upgrades")
        self.assertIsNone(tracker._pending)
        self.assertEqual(len(tracker.towers), 4, "Phantom s4 must be completely purged from tracker.towers")
        self.assertFalse(any(t.tower_id == s4_id for t in tracker.towers))
        self.assertEqual(tracker.cash, 2341.0)
        self.assertEqual(tracker._v5_cand_miss_counts.get((KIND_DART, c_idx)), 1)

    def test_1b_place_fail_with_hud_checks_every_0_30s_cascades_at_exact_0_90s(self) -> None:
        """
        Same regression when HUD cash=$2,341 IS polled every 0.30s (t+0.30, t+0.60, t+0.90):
        even with upgrades firing at +0.30s and +0.60s (resetting tracker.cash to $2,341 each tick),
        PlaceDart MUST remain at queue head and cascade-rollback everything at exact t + 0.90s!
        """
        tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.mprof)
        agent = _make_dummy_v5_agent(self.specs)
        tracker.time_s = 1.0
        tracker.cash = 2341.0

        c_idx, xy = self._valid_cand(KIND_DART, 1)
        p_place = agent.apply_decoded_action(
            V5DecodedAction(act_type=3, act_name="PlaceDart", oracle_cand_idx=c_idx, tower_xy=xy, tower_kind=KIND_DART),
            tracker,
            map_profile=self.mprof,
        )
        s0_id = int(p_place["tower_id"])

        # +0.30s: HUD cash unchanged ($2,341), UpgradeP1 fires
        tracker.advance_timers(0.30)
        self.assertIsNone(tracker.update_from_hud(HudReading(cash=2341.0)))
        agent.apply_decoded_action(
            V5DecodedAction(act_type=6, act_name="UpgradeP1", ptr_slot=0, upgrade_path=0),
            tracker,
            map_profile=self.mprof,
        )
        self.assertEqual(len(tracker._pending_queue), 2)

        # +0.60s: HUD cash unchanged ($2,341), UpgradeP1 fires again
        tracker.advance_timers(0.30)
        self.assertIsNone(tracker.update_from_hud(HudReading(cash=2341.0)))
        agent.apply_decoded_action(
            V5DecodedAction(act_type=6, act_name="UpgradeP1", ptr_slot=0, upgrade_path=0),
            tracker,
            map_profile=self.mprof,
        )
        self.assertEqual(len(tracker._pending_queue), 3)

        # +0.90s (exact 3 x 0.30s float sum): HUD cash still $2,341 -> PlaceDart times out & cascades ALL!
        tracker.advance_timers(0.30)
        note = tracker.update_from_hud(HudReading(cash=2341.0))
        self.assertIsNotNone(note)
        self.assertIn("rollback", note.lower())
        self.assertEqual(tracker._pending_queue, [])
        self.assertEqual(tracker.towers, [])
        self.assertFalse(any(t.tower_id == s0_id for t in tracker.towers))
        self.assertEqual(tracker.cash, 2341.0)
        self.assertEqual(tracker._v5_cand_miss_counts.get((KIND_DART, c_idx)), 1)

    # ------------------------------------------------------------------
    # 2. Real rapid burst test: PlaceDart + UpgradeP1 + UpgradeP1 ALL confirm
    # ------------------------------------------------------------------
    def test_2_real_rapid_burst_confirms_all_three_stepwise_and_batched(self) -> None:
        # 2a. Stepwise real HUD cash drop: $2,341 -> $2,141 -> $2,051 -> $1,891
        tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.mprof)
        agent = _make_dummy_v5_agent(self.specs)
        tracker.time_s = 1.0
        tracker.cash = 2341.0

        c_idx, xy = self._valid_cand(KIND_DART, 2)
        agent.apply_decoded_action(
            V5DecodedAction(act_type=3, act_name="PlaceDart", oracle_cand_idx=c_idx, tower_xy=xy, tower_kind=KIND_DART),
            tracker,
            map_profile=self.mprof,
        )
        tracker.advance_timers(0.30)
        self.assertIsNone(tracker.update_from_hud(HudReading(cash=2141.0)))
        self.assertEqual(tracker._pending_queue, [])
        self.assertTrue(tracker.towers[0].cash_confirmed)

        agent.apply_decoded_action(
            V5DecodedAction(act_type=6, act_name="UpgradeP1", ptr_slot=0, upgrade_path=0),
            tracker,
            map_profile=self.mprof,
        )
        tracker.advance_timers(0.30)
        self.assertIsNone(tracker.update_from_hud(HudReading(cash=2051.0)))
        self.assertEqual(tracker._pending_queue, [])

        agent.apply_decoded_action(
            V5DecodedAction(act_type=6, act_name="UpgradeP1", ptr_slot=0, upgrade_path=0),
            tracker,
            map_profile=self.mprof,
        )
        tracker.advance_timers(0.30)
        self.assertIsNone(tracker.update_from_hud(HudReading(cash=1891.0)))
        self.assertEqual(tracker._pending_queue, [])
        self.assertEqual(len(tracker.towers), 1)
        self.assertTrue(tracker.towers[0].cash_confirmed)
        self.assertEqual((tracker.towers[0].path1, tracker.towers[0].path2), (2, 0))
        self.assertEqual(tracker.cash, 1891.0)

        # 2b. Batched rapid burst (all 3 queued BEFORE HUD cash drops $2,341 -> $1,891)
        tracker2 = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.mprof)
        tracker2.time_s = 1.0
        tracker2.cash = 2341.0
        agent.apply_decoded_action(
            V5DecodedAction(act_type=3, act_name="PlaceDart", oracle_cand_idx=c_idx, tower_xy=xy, tower_kind=KIND_DART),
            tracker2,
            map_profile=self.mprof,
        )
        tracker2.advance_timers(0.15)
        agent.apply_decoded_action(
            V5DecodedAction(act_type=6, act_name="UpgradeP1", ptr_slot=0, upgrade_path=0),
            tracker2,
            map_profile=self.mprof,
        )
        tracker2.advance_timers(0.15)
        agent.apply_decoded_action(
            V5DecodedAction(act_type=6, act_name="UpgradeP1", ptr_slot=0, upgrade_path=0),
            tracker2,
            map_profile=self.mprof,
        )
        self.assertEqual(len(tracker2._pending_queue), 3)

        # Single HUD update shows full drop to $1,891 -> FIFO loop confirms ALL 3!
        tracker2.advance_timers(0.15)
        self.assertIsNone(tracker2.update_from_hud(HudReading(cash=1891.0)))
        self.assertEqual(tracker2._pending_queue, [])
        self.assertEqual(len(tracker2.towers), 1)
        self.assertTrue(tracker2.towers[0].cash_confirmed)
        self.assertEqual((tracker2.towers[0].path1, tracker2.towers[0].path2), (2, 0))
        self.assertEqual(tracker2.cash, 1891.0)

    # ------------------------------------------------------------------
    # 3. Partial success: PlaceDart succeeds (-$200), UpgradeP1 fails
    # ------------------------------------------------------------------
    def test_3_partial_success_place_confirms_and_only_upgrade_rolls_back(self) -> None:
        # 3a. Both queued simultaneously (HUD lags at $2,341 at +0.30s, then drops to $2,141 at +0.60s)
        tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.mprof)
        agent = _make_dummy_v5_agent(self.specs)
        tracker.time_s = 1.0
        tracker.cash = 2341.0

        c_idx, xy = self._valid_cand(KIND_DART, 3)
        agent.apply_decoded_action(
            V5DecodedAction(act_type=3, act_name="PlaceDart", oracle_cand_idx=c_idx, tower_xy=xy, tower_kind=KIND_DART),
            tracker,
            map_profile=self.mprof,
        )

        # +0.30s: HUD still lagging at $2,341; UpgradeP1 ($90) fires
        tracker.advance_timers(0.30)
        self.assertIsNone(tracker.update_from_hud(HudReading(cash=2341.0)))
        agent.apply_decoded_action(
            V5DecodedAction(act_type=6, act_name="UpgradeP1", ptr_slot=0, upgrade_path=0),
            tracker,
            map_profile=self.mprof,
        )
        self.assertEqual(len(tracker._pending_queue), 2)
        self.assertEqual(tracker.towers[0].path1, 1)

        # +0.60s: HUD drops $200 to $2,141 -> PlaceDart CONFIRMS, UpgradeP1 MUST STAY PENDING (not falsely confirmed!)
        tracker.advance_timers(0.30)
        self.assertIsNone(tracker.update_from_hud(HudReading(cash=2141.0)))
        self.assertEqual(len(tracker._pending_queue), 1)
        self.assertEqual(tracker._pending_queue[0].kind, "upgrade")
        self.assertTrue(tracker.towers[0].cash_confirmed)

        # +1.20s (0.90s after UpgradeP1 at t=1.30): HUD still $2,141 -> ONLY UpgradeP1 rolls back!
        tracker.advance_timers(0.60)
        note = tracker.update_from_hud(HudReading(cash=2141.0))
        self.assertIsNotNone(note)
        self.assertIn("rollback", note.lower())
        self.assertEqual(tracker._pending_queue, [])
        self.assertEqual(len(tracker.towers), 1, "Confirmed PlaceDart tower must remain in tracker.towers")
        self.assertTrue(tracker.towers[0].cash_confirmed)
        self.assertEqual((tracker.towers[0].path1, tracker.towers[0].path2), (0, 0))
        self.assertAlmostEqual(tracker.towers[0].total_invested, 200.0, places=3)
        self.assertEqual(tracker.cash, 2141.0)

        # 3b. Immediate $200 drop at +0.30s followed by failing UpgradeP1
        tracker2 = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.mprof)
        tracker2.time_s = 1.0
        tracker2.cash = 2341.0
        agent.apply_decoded_action(
            V5DecodedAction(act_type=3, act_name="PlaceDart", oracle_cand_idx=c_idx, tower_xy=xy, tower_kind=KIND_DART),
            tracker2,
            map_profile=self.mprof,
        )
        tracker2.advance_timers(0.30)
        self.assertIsNone(tracker2.update_from_hud(HudReading(cash=2141.0)))
        self.assertTrue(tracker2.towers[0].cash_confirmed)
        self.assertEqual(tracker2._pending_queue, [])

        agent.apply_decoded_action(
            V5DecodedAction(act_type=6, act_name="UpgradeP1", ptr_slot=0, upgrade_path=0),
            tracker2,
            map_profile=self.mprof,
        )
        tracker2.advance_timers(0.90)
        note2 = tracker2.update_from_hud(HudReading(cash=2141.0))
        self.assertIsNotNone(note2)
        self.assertIn("rollback", note2.lower())
        self.assertEqual(len(tracker2.towers), 1)
        self.assertEqual((tracker2.towers[0].path1, tracker2.towers[0].path2), (0, 0))
        self.assertEqual(tracker2._pending_queue, [])

    # ------------------------------------------------------------------
    # 4. Fast visual rollback & rollback_failed_plan cascade + isolation
    # ------------------------------------------------------------------
    def test_4_visual_rollback_and_rollback_failed_plan_cascade_and_preserve_other_towers(self) -> None:
        tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.mprof)
        agent = _make_dummy_v5_agent(self.specs)
        tracker.time_s = 1.0
        tracker.cash = 2000.0

        c1, xy1 = self._valid_cand(KIND_DART, 4)
        c2, xy2 = self._valid_cand(KIND_DART, 5)
        p1 = agent.apply_decoded_action(
            V5DecodedAction(act_type=3, act_name="PlaceDart", oracle_cand_idx=c1, tower_xy=xy1, tower_kind=KIND_DART),
            tracker,
            map_profile=self.mprof,
        )
        t1_id = int(p1["tower_id"])
        # Queue an upgrade on t1 AND a placement for a second tower t2
        agent.apply_decoded_action(
            V5DecodedAction(act_type=6, act_name="UpgradeP1", ptr_slot=0, upgrade_path=0),
            tracker,
            map_profile=self.mprof,
        )
        p2 = agent.apply_decoded_action(
            V5DecodedAction(act_type=3, act_name="PlaceDart", oracle_cand_idx=c2, tower_xy=xy2, tower_kind=KIND_DART),
            tracker,
            map_profile=self.mprof,
        )
        t2_id = int(p2["tower_id"])
        self.assertEqual(len(tracker._pending_queue), 3)

        # `rollback_failed_plan(p2)` pops ONLY t2's entry, leaving t1's place+upgrade intact!
        self.assertTrue(tracker.rollback_failed_plan(p2))
        self.assertEqual(len(tracker._pending_queue), 2)
        self.assertTrue(all(e.tower_id == t1_id for e in tracker._pending_queue))
        self.assertEqual([t.tower_id for t in tracker.towers], [t1_id])

        # Fast visual rollback on empty grass at +0.40s rolls back t1's place AND cascades t1's queued upgrade!
        tracker.advance_timers(0.40)
        empty_pitch = np.full((int(MAP_HEIGHT), int(MAP_WIDTH), 3), 50, dtype=np.uint8)
        ref_f32 = empty_pitch.astype(np.float32)
        vis_note = tracker.confirm_pending_placement_visual(
            empty_pitch, ref_f32, bg_calibrated_live=True, current_cash=2000.0
        )
        self.assertIsNotNone(vis_note)
        self.assertIn("rollback", vis_note.lower())
        self.assertEqual(tracker._pending_queue, [])
        self.assertEqual(tracker.towers, [])
        self.assertEqual(tracker._v5_cand_miss_counts.get((KIND_DART, c1)), 1)

        # Backward-compatible `_pending` property: setter appends non-None, clears on None
        tracker._pending = PendingExpectation("place", 10, 200.0, 1000.0, 2.0)
        tracker._pending = PendingExpectation("upgrade", 10, 90.0, 800.0, 2.3)
        self.assertEqual(len(tracker._pending_queue), 2)
        self.assertEqual(tracker._pending.kind, "upgrade")
        tracker._pending = None
        self.assertEqual(tracker._pending_queue, [])
        self.assertIsNone(tracker._pending)

    # ------------------------------------------------------------------
    # 5. Farmer gate test: never place Farmer on unconfirmed Farm with live HUD cash
    # ------------------------------------------------------------------
    def test_5_farmer_gate_blocks_unconfirmed_farm_with_live_hud_and_places_once_confirmed(self) -> None:
        fake_frame = np.zeros((120, 200, 3), dtype=np.uint8)
        fg_rect = ClientRect(0, 0, 0, 200, 120, True)

        class _FakeCapture:
            def __init__(self) -> None:
                self._sct = object()

            def grab(self):
                return fake_frame, fg_rect

            def close(self) -> None:
                pass

        # Ticks 0..2: live HUD cash is present ($1,000), Farm s0 is > 3.0s old with empty _pending_queue,
        #             BUT cash_confirmed=False -> MUST NEVER place Farmer!
        # Tick 3: Farm s0 becomes cash_confirmed=True -> Farmer places cleanly!
        hud_seq = [
            HudReading(cash=1000.0, eco=250.0, lives_p0=150, lives_p1=150, round_num=5, timer_s=10.0, is_practice_mode=True),
            HudReading(cash=1000.0, eco=250.0, lives_p0=150, lives_p1=150, round_num=5, timer_s=12.0, is_practice_mode=True),
            HudReading(cash=1000.0, eco=250.0, lives_p0=150, lives_p1=150, round_num=5, timer_s=15.0, is_practice_mode=True),
            HudReading(cash=1000.0, eco=250.0, lives_p0=150, lives_p1=150, round_num=5, timer_s=16.0, is_practice_mode=True),
        ]

        class _FakeVision:
            def __init__(self, specs, enable_ocr=True) -> None:
                self.player_side = "left"
                self.ref_bgr = np.zeros((int(MAP_HEIGHT), int(MAP_WIDTH), 3), dtype=np.uint8)
                self.ref_f32 = self.ref_bgr.astype(np.float32)
                self.track_mask = np.zeros((int(MAP_HEIGHT), int(MAP_WIDTH)), dtype=np.uint8)
                self._bg_calibrated_live = True
                self._idx = 0

            def set_map_profile(self, map_profile, player_side="left") -> None:
                self.player_side = player_side

            def read_hud(self, frame, check_practice=False) -> HudReading:
                i = min(self._idx, len(hud_seq) - 1)
                self._idx += 1
                return hud_seq[i]

            def warp_pitch(self, frame, right_side=False) -> np.ndarray:
                return self.ref_bgr

            def extract_bloons(self, *args, **kwargs):
                return np.zeros((16 * 6,), dtype=np.float32), []

            def extract_opp_towers(self, *args, **kwargs):
                return []

        @dataclass
        class _FakeMember:
            name: str = "test_member"

        @dataclass
        class _FakeDecoded:
            act_type: int = 0
            value_est: float = 0.0
            sleeping: bool = False
            active_member: str = "test_member"

            def format_short(self) -> str:
                return "Wait"

        class _FakeV5Agent:
            def __init__(self, *args, **kwargs) -> None:
                self.is_router = False
                self.active_route_label = ""
                self.active_member = _FakeMember()
                self.tick = 0

            def set_map(self, slug: str) -> None:
                pass

            def step_live(self, tracker: LiveStateTracker, **kwargs):
                t = self.tick
                self.tick += 1
                if t == 0:
                    # Unconfirmed farm already 5s old with empty _pending_queue!
                    tracker.towers.append(
                        TrackedTower(
                            1,
                            KIND_FARM,
                            144.0,
                            82.0,
                            path1=0,
                            path2=0,
                            total_invested=1000.0,
                            placed_time=5.0,
                            obs_slot=0,
                            cash_confirmed=False,
                        )
                    )
                elif t == 3:
                    # Now cash confirms the Farm!
                    tracker.towers[0].cash_confirmed = True
                return _FakeDecoded(), None, None

        farmer_ticks: list[tuple[int, float, float]] = []
        tick_counter = {"n": 0}

        class _FakeExecutor:
            def __init__(self, *args, **kwargs) -> None:
                self.player_side = "left"

            def set_map_context(self, *args, **kwargs) -> None:
                pass

            def check_kill_switch(self) -> bool:
                return False

            def execute_plan(self, plan, rect, cap_sct=None) -> bool:
                return True

            def place_farmer(self, rect, fx: float, fy: float, cap_sct=None) -> bool:
                farmer_ticks.append((tick_counter["n"], fx, fy))
                return True

            def maybe_sweep_bananas(self, *args, **kwargs) -> bool:
                tick_counter["n"] += 1
                return False

        with (
            mock.patch.object(run_live_mod, "WindowCapture", _FakeCapture),
            mock.patch.object(run_live_mod, "OffsideVision", _FakeVision),
            mock.patch.object(run_live_mod, "V5LiveAgent", _FakeV5Agent),
            mock.patch.object(run_live_mod, "LiveExecutor", _FakeExecutor),
            mock.patch.object(run_live_mod.time, "sleep", return_value=None),
        ):
            run_live_mod.main(
                argv=[
                    "--map", "offside",
                    "--mode", "practice",
                    "--live",
                    "--use-farmer",
                    "--max-farmers", "2",
                    "--cpu",
                    "--track-hz", "0",
                    "--max-steps", "4",
                    "--log-match-dir", "none",
                    "--snapshot-every-s", "0",
                ]
            )

        self.assertEqual(len(farmer_ticks), 1, f"Expected exactly 1 farmer placement after confirmation, got {farmer_ticks}")
        self.assertEqual(
            farmer_ticks[0][0],
            3,
            f"Farmer must NOT place on ticks 0-2 while cash_confirmed=False; placed at tick {farmer_ticks[0][0]}",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
