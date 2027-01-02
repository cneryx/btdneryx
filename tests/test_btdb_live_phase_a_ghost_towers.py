"""
CPU-Only Unit Test Suite for Phase-A Track A3:
  1. Ghost-Tower Elimination (`confirm_pending_placement_visual` calibration & OCR-cash gates +
     Ghost-Tower Auto-Purge safety net after >=2 consecutive zero-spend upgrade rollbacks).
  2. Per-Candidate `(tower_kind, cand_idx)` Blacklisting in `LiveStateTracker` & `build_v5_live_masks`
     (after >=2 confirmed placement misses via cash rollback, `rollback_failed_plan`, or ghost purge),
     with 100% bit-exact parity when `blocked_v5_cands` is empty.

Run (STRICTLY CPU-ONLY):
    $env:CUDA_VISIBLE_DEVICES="-1"
    .\\.venv\\Scripts\\python.exe -m unittest -v tests/test_btdb_live_phase_a_ghost_towers.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

# Enforce strict CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from btdb_live.config import load_specs
from btdb_live.map_loader import load_map_profile
from btdb_live.state_tracker import (
    KIND_ACE,
    KIND_DART,
    KIND_FARM,
    LiveStateTracker,
)
from btdb_live.v5_adapter import (
    V5DecodedAction,
    V5LiveAgent,
    build_v5_live_masks,
    load_v5_oracle_table,
)
from btdb_live.vision import HudReading


def _make_dummy_v5_agent(specs) -> V5LiveAgent:
    """Create a lightweight V5LiveAgent shell for testing `apply_decoded_action` on CPU without loading weights."""
    agent = object.__new__(V5LiveAgent)
    agent.specs = specs
    agent._override_disable_reserve = True
    agent.reserved_intent = None
    return agent


def _make_noisy_pitch_and_ref(x: float, y: float, diff_mag: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """Build synthetic 640x480 BGR pitch & reference float32 where a 29x29 patch around (x, y) has changed_frac=1.0."""
    ref_f32 = np.full((640, 480, 3), 50.0, dtype=np.float32)
    pitch_bgr = np.full((640, 480, 3), 50, dtype=np.uint8)
    cx, cy = int(round(x)), int(round(y))
    x0, x1 = max(0, cx - 14), min(480, cx + 15)
    y0, y1 = max(0, cy - 14), min(640, cy + 15)
    pitch_bgr[y0:y1, x0:x1] = np.clip(50 + diff_mag, 0, 255)
    return pitch_bgr, ref_f32


class TestPhaseAGhostTowersAndCandBlacklisting(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.specs = load_specs()
        cls.mprof = load_map_profile("offside", legacy_offside=False)
        cls.oracle = load_v5_oracle_table("offside")

    def _first_valid_cand(self, kind: int, skip: int = 0) -> tuple[int, tuple[float, float]]:
        valid = np.flatnonzero(self.oracle.static_valid[kind])
        self.assertGreater(valid.size, skip)
        c_idx = int(valid[skip])
        xy = (float(self.oracle.cand_xy[kind, c_idx, 0]), float(self.oracle.cand_xy[kind, c_idx, 1]))
        return c_idx, xy

    # ------------------------------------------------------------------
    # 1. Failed placement + visual noise with bg_calibrated_live=False
    # ------------------------------------------------------------------
    def test_1_uncalibrated_bg_visual_noise_never_early_confirms_and_rolls_back(self) -> None:
        tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.mprof)
        agent = _make_dummy_v5_agent(self.specs)
        tracker.time_s = 1.0
        tracker.cash = 650.0

        c_idx, xy = self._first_valid_cand(KIND_DART, 0)
        dec = V5DecodedAction(act_type=3, act_name="PlaceDart", oracle_cand_idx=c_idx, tower_xy=xy, tower_kind=KIND_DART)
        plan = agent.apply_decoded_action(dec, tracker, map_profile=self.mprof)
        self.assertEqual(plan["type"], "place")
        self.assertEqual(plan["oracle_cand_idx"], c_idx)
        self.assertEqual(plan["tower_kind"], KIND_DART)
        self.assertEqual(len(tracker.towers), 1)
        self.assertIsNotNone(tracker._pending)

        # At +0.30s: huge visual noise (0.50 scalar AND noisy image), bg_calibrated_live=False -> MUST NOT early-confirm!
        tracker.advance_timers(0.30)
        res_scalar = tracker.confirm_pending_placement_visual(0.50, bg_calibrated_live=False, current_cash=650)
        self.assertFalse(res_scalar)
        self.assertIsNotNone(tracker._pending, "Uncalibrated visual noise must NEVER clear _pending!")

        pitch_bgr, ref_f32 = _make_noisy_pitch_and_ref(*xy)
        res_img = tracker.confirm_pending_placement_visual(
            pitch_bgr, ref_f32, bg_calibrated_live=False, current_cash=650
        )
        self.assertIsNone(res_img)
        self.assertIsNotNone(tracker._pending, "Uncalibrated image diff must NEVER clear _pending!")

        # At +0.95s: OCR cash is still $650 -> rolls back cleanly -> ZERO ghost tower!
        tracker.advance_timers(0.65)
        note = tracker.update_from_hud(HudReading(cash=650.0))
        self.assertIsNotNone(note)
        self.assertIn("rollback", note.lower())
        self.assertIsNone(tracker._pending)
        self.assertEqual(len(tracker.towers), 0, "Failed placement must leave ZERO ghost tower!")
        self.assertEqual(tracker._v5_cand_miss_counts.get((KIND_DART, c_idx)), 1)

    # ------------------------------------------------------------------
    # 2. Failed placement + visual noise with bg_calibrated_live=True & unchanged OCR cash
    # ------------------------------------------------------------------
    def test_2_calibrated_bg_visual_noise_with_unchanged_cash_never_early_confirms(self) -> None:
        tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.mprof)
        agent = _make_dummy_v5_agent(self.specs)
        tracker.time_s = 1.0
        tracker.cash = 650.0

        c_idx, xy = self._first_valid_cand(KIND_DART, 1)
        dec = V5DecodedAction(act_type=3, act_name="PlaceDart", oracle_cand_idx=c_idx, tower_xy=xy, tower_kind=KIND_DART)
        agent.apply_decoded_action(dec, tracker, map_profile=self.mprof)
        self.assertEqual(len(tracker.towers), 1)

        # At +0.30s: HUD cash is still $650 (unchanged!), visual diff is 0.50 with bg_calibrated_live=True
        tracker.advance_timers(0.30)
        note_early = tracker.update_from_hud(HudReading(cash=650.0))
        self.assertIsNone(note_early)
        self.assertIsNotNone(tracker._pending)

        # Scalar mode with explicit unchanged current_cash=650 -> refuses early confirm!
        self.assertFalse(tracker.confirm_pending_placement_visual(0.50, bg_calibrated_live=True, current_cash=650))
        self.assertIsNotNone(tracker._pending)

        # Image mode even when current_cash is omitted (uses post-placement HUD cash recorded in update_from_hud!)
        pitch_bgr, ref_f32 = _make_noisy_pitch_and_ref(*xy)
        self.assertIsNone(tracker.confirm_pending_placement_visual(pitch_bgr, ref_f32, bg_calibrated_live=True))
        self.assertIsNotNone(tracker._pending, "Unchanged OCR cash must NEVER allow visual early-confirm!")

        # At +0.95s: 0.90s cash verification rolls it back cleanly -> ZERO ghost tower!
        tracker.advance_timers(0.65)
        note_rb = tracker.update_from_hud(HudReading(cash=650.0))
        self.assertIsNotNone(note_rb)
        self.assertIn("rollback", note_rb.lower())
        self.assertEqual(len(tracker.towers), 0, "Failed placement must leave ZERO ghost tower!")
        self.assertIsNone(tracker._pending)

    # ------------------------------------------------------------------
    # 3. Failed placement followed by immediate next-tick upgrade attempt
    # ------------------------------------------------------------------
    def test_3_failed_placement_followed_by_next_tick_upgrade_never_leaves_ghost(self) -> None:
        tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.mprof)
        agent = _make_dummy_v5_agent(self.specs)
        tracker.time_s = 1.0
        tracker.cash = 1000.0

        c_idx, xy = self._first_valid_cand(KIND_DART, 2)
        dec = V5DecodedAction(act_type=3, act_name="PlaceDart", oracle_cand_idx=c_idx, tower_xy=xy, tower_kind=KIND_DART)
        agent.apply_decoded_action(dec, tracker, map_profile=self.mprof)

        # Next tick (+0.30s): OCR cash unchanged ($1000) + visual noise (0.60)
        tracker.advance_timers(0.30)
        tracker.update_from_hud(HudReading(cash=1000.0))
        self.assertFalse(tracker.confirm_pending_placement_visual(0.60, bg_calibrated_live=True, current_cash=1000))

        # Pending lock stays active -> upgrade masks on that unconfirmed tower are strictly blocked!
        tmask, pmask, _ = build_v5_live_masks(tracker, self.oracle)
        self.assertFalse(bool(tmask[6]), "UpgradeP1 must be masked while placement is unconfirmed")
        self.assertFalse(bool(tmask[7]), "UpgradeP2 must be masked while placement is unconfirmed")
        self.assertFalse(bool(pmask[0].any()))
        self.assertFalse(bool(pmask[1].any()))

        # Cash verification at +0.95s removes the phantom tower cleanly -> zero ghost tower!
        tracker.advance_timers(0.65)
        note = tracker.update_from_hud(HudReading(cash=1000.0))
        self.assertIsNotNone(note)
        self.assertEqual(len(tracker.towers), 0)

    # ------------------------------------------------------------------
    # 4. Ghost-tower auto-purge after 2 consecutive zero-spend upgrade rollbacks
    # ------------------------------------------------------------------
    def test_4_ghost_tower_auto_purge_after_two_zero_spend_upgrade_rollbacks(self) -> None:
        tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.mprof)
        agent = _make_dummy_v5_agent(self.specs)
        tracker.time_s = 1.0
        tracker.cash = 1000.0

        c_idx, xy = self._first_valid_cand(KIND_DART, 3)
        dec_place = V5DecodedAction(
            act_type=3, act_name="PlaceDart", oracle_cand_idx=c_idx, tower_xy=xy, tower_kind=KIND_DART
        )
        agent.apply_decoded_action(dec_place, tracker, map_profile=self.mprof)

        # Synthetic visual-only confirm with current_cash=None -> clears _pending BUT keeps cash_confirmed=False!
        self.assertTrue(tracker.confirm_pending_placement_visual(0.50, bg_calibrated_live=True, current_cash=None))
        self.assertIsNone(tracker._pending)
        self.assertEqual(len(tracker.towers), 1)
        ghost = tracker.towers[0]
        self.assertFalse(ghost.cash_confirmed)
        self.assertEqual(ghost.cand_idx, c_idx)
        self.assertEqual(ghost.unconfirmed_upgrade_rollbacks, 0)

        # Simulate ghost tower: clicking it and upgrading spends ZERO cash (OCR cash stays $1000)!
        # Upgrade rollback #1 (P1 Long Range Darts = $90)
        tracker.cash = 1000.0
        dec_u1 = V5DecodedAction(act_type=6, act_name="UpgradeP1", ptr_slot=0, upgrade_path=0)
        agent.apply_decoded_action(dec_u1, tracker, map_profile=self.mprof)
        tracker.advance_timers(0.95)
        note1 = tracker.update_from_hud(HudReading(cash=1000.0))
        self.assertIsNotNone(note1)
        self.assertIn("rollback", note1.lower())
        self.assertEqual(len(tracker.towers), 1, "Single upgrade rollback should keep tower until 2nd zero-spend rollback")
        self.assertEqual(tracker.towers[0].unconfirmed_upgrade_rollbacks, 1)
        self.assertEqual((tracker.towers[0].path1, tracker.towers[0].path2), (0, 0))

        # Upgrade rollback #2 (P2 Quick Shots = $100) -> AUTO-PURGE ghost tower + record placement miss!
        dec_u2 = V5DecodedAction(act_type=7, act_name="UpgradeP2", ptr_slot=0, upgrade_path=1)
        agent.apply_decoded_action(dec_u2, tracker, map_profile=self.mprof)
        tracker.advance_timers(0.95)
        note2 = tracker.update_from_hud(HudReading(cash=1000.0))
        self.assertIsNotNone(note2)
        self.assertIn("ghost", note2.lower())
        self.assertIn("rollback", note2.lower())
        self.assertEqual(len(tracker.towers), 0, "Ghost tower MUST be purged after 2 consecutive zero-spend upgrade rollbacks!")
        self.assertEqual(tracker._v5_cand_miss_counts.get((KIND_DART, c_idx)), 1)

        # Contrast: a CASH-CONFIRMED real tower must NOT be purged after 2 upgrade rollbacks!
        tracker.cash = 1000.0
        c_real, xy_real = self._first_valid_cand(KIND_DART, 4)
        agent.apply_decoded_action(
            V5DecodedAction(act_type=3, act_name="PlaceDart", oracle_cand_idx=c_real, tower_xy=xy_real, tower_kind=KIND_DART),
            tracker,
            map_profile=self.mprof,
        )
        # Confirm placement with actual cash drop ($1000 -> $800)
        tracker.advance_timers(0.30)
        self.assertTrue(tracker.confirm_pending_placement_visual(0.50, bg_calibrated_live=True, current_cash=800))
        self.assertTrue(tracker.towers[0].cash_confirmed)
        tracker.cash = 800.0
        for _ in range(2):
            agent.apply_decoded_action(V5DecodedAction(act_type=6, act_name="UpgradeP1", ptr_slot=0, upgrade_path=0), tracker)
            tracker.advance_timers(0.95)
            tracker.update_from_hud(HudReading(cash=800.0))
        self.assertEqual(len(tracker.towers), 1, "Cash-confirmed real tower must NOT be purged by ghost safety net!")

    # ------------------------------------------------------------------
    # 5. Per-candidate (tower_kind, cand_idx) blacklisting in masks
    # ------------------------------------------------------------------
    def test_5_per_candidate_blacklisting_in_v5_masks_and_reset(self) -> None:
        tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.mprof)
        agent = _make_dummy_v5_agent(self.specs)
        tracker.time_s = 1.0
        tracker.cash = 2000.0

        # Pick spot 34 if valid for BOTH Dart & Farm on offside, else pick a shared valid spot (and also test explicit 34)
        dart_valid = set(int(i) for i in np.flatnonzero(self.oracle.static_valid[KIND_DART]))
        farm_valid = set(int(i) for i in np.flatnonzero(self.oracle.static_valid[KIND_FARM]))
        shared = sorted(dart_valid & farm_valid)
        self.assertGreaterEqual(len(shared), 2)
        c_bad = 34 if (34 in dart_valid and 35 in dart_valid and 34 in farm_valid) else shared[0]
        c_other = 35 if (c_bad == 34 and 35 in dart_valid) else shared[1]

        xy_bad = (float(self.oracle.cand_xy[KIND_DART, c_bad, 0]), float(self.oracle.cand_xy[KIND_DART, c_bad, 1]))

        # Baseline masks (empty blocked_v5_cands) -> exact match against raw oracle_table.compute_live_cand_masks
        raw_cands = self.oracle.compute_live_cand_masks(tracker.towers, self.specs)
        tm0, _, cm0 = build_v5_live_masks(tracker, self.oracle)
        self.assertTrue(bool(np.array_equal(cm0, raw_cands)), "Empty blocked_v5_cands must be 100% bit-exact!")
        self.assertTrue(bool(cm0[KIND_DART, c_bad]))
        self.assertTrue(bool(cm0[KIND_DART, c_other]))
        self.assertTrue(bool(cm0[KIND_FARM, c_bad]))

        # Miss #1 via rollback_failed_plan (e.g. hover_verify rejected placement) -> not blacklisted yet (1 < 2)
        dec_bad = V5DecodedAction(
            act_type=3, act_name="PlaceDart", oracle_cand_idx=c_bad, tower_xy=xy_bad, tower_kind=KIND_DART
        )
        plan1 = agent.apply_decoded_action(dec_bad, tracker, map_profile=self.mprof)
        self.assertTrue(tracker.rollback_failed_plan(plan1))
        self.assertEqual(tracker._v5_cand_miss_counts[(KIND_DART, c_bad)], 1)
        self.assertNotIn(c_bad, tracker.blocked_v5_cands[KIND_DART])
        _, _, cm1 = build_v5_live_masks(tracker, self.oracle)
        self.assertTrue(bool(cm1[KIND_DART, c_bad]), "1 miss must NOT blacklist yet")

        # Miss #2 via 0.90s cash-verification rollback -> BLACKLISTED for (KIND_DART, c_bad) ONLY!
        agent.apply_decoded_action(dec_bad, tracker, map_profile=self.mprof)
        tracker.advance_timers(0.95)
        note = tracker.update_from_hud(HudReading(cash=2000.0))
        self.assertIsNotNone(note)
        self.assertIn("blacklisted", note.lower())
        self.assertIn(c_bad, tracker.blocked_v5_cands[KIND_DART])
        self.assertNotIn(c_bad, tracker.blocked_v5_cands[KIND_FARM])

        tm2, _, cm2 = build_v5_live_masks(tracker, self.oracle)
        self.assertFalse(bool(cm2[KIND_DART, c_bad]), f"(KIND_DART, {c_bad}) must be masked False after 2 misses!")
        self.assertTrue(bool(cm2[KIND_DART, c_other]), f"(KIND_DART, {c_other}) must remain True!")
        self.assertTrue(bool(cm2[KIND_FARM, c_bad]), f"(KIND_FARM, {c_bad}) must remain True!")
        self.assertTrue(bool(tm2[3]), "PlaceDart must remain legal while other candidates are open")

        # Verify explicit (KIND_DART, 34) check directly via record_v5_placement_miss
        tracker2 = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.mprof)
        tracker2.cash = 2000.0
        self.assertFalse(tracker2.record_v5_placement_miss(KIND_DART, 34))
        self.assertTrue(tracker2.record_v5_placement_miss(KIND_DART, 34))
        _, _, cm_34 = build_v5_live_masks(tracker2, self.oracle)
        self.assertFalse(bool(cm_34[KIND_DART, 34]))
        if bool(self.oracle.static_valid[KIND_DART, 35]):
            self.assertTrue(bool(cm_34[KIND_DART, 35]))
        if bool(self.oracle.static_valid[KIND_FARM, 34]):
            self.assertTrue(bool(cm_34[KIND_FARM, 34]))

        # If ALL legal Dart candidates are blocked, type_mask[3] MUST become False (never all-False cand_mask for legal Place*)!
        for c_all in range(self.oracle.k_per_kind):
            tracker2.blocked_v5_cands[KIND_DART].add(c_all)
        tm_all, _, cm_all = build_v5_live_masks(tracker2, self.oracle)
        self.assertFalse(bool(cm_all[KIND_DART].any()))
        self.assertFalse(bool(tm_all[3]), "PlaceDart type_mask[3] MUST be False when all Dart candidates are blocked!")
        self.assertTrue(bool(tm_all[4]), "PlaceFarm type_mask[4] must remain unaffected")

        # reset() cleanly clears blocked_v5_cands & miss counts
        tracker2.reset()
        self.assertEqual(tracker2.blocked_v5_cands, {0: set(), 1: set(), 2: set()})
        self.assertEqual(tracker2._v5_cand_miss_counts, {})

    # ------------------------------------------------------------------
    # 6. Genuine placement where BOTH visual change AND cash drop occur
    # ------------------------------------------------------------------
    def test_6_genuine_placement_visual_and_cash_drop_confirms_immediately(self) -> None:
        tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.mprof)
        agent = _make_dummy_v5_agent(self.specs)
        tracker.time_s = 1.0
        tracker.cash = 650.0

        c_idx, xy = self._first_valid_cand(KIND_DART, 5)
        dec = V5DecodedAction(act_type=3, act_name="PlaceDart", oracle_cand_idx=c_idx, tower_xy=xy, tower_kind=KIND_DART)
        agent.apply_decoded_action(dec, tracker, map_profile=self.mprof)
        self.assertEqual(len(tracker.towers), 1)
        self.assertIsNotNone(tracker._pending)

        # Scalar mode: BOTH changed_frac >= 0.24 AND cash dropped ($650 -> $450) -> confirms immediately!
        tracker.advance_timers(0.30)
        confirmed = tracker.confirm_pending_placement_visual(0.50, bg_calibrated_live=True, current_cash=450)
        self.assertTrue(confirmed)
        self.assertIsNone(tracker._pending, "Genuine placement with cash drop + visual change must unlock immediately!")
        self.assertEqual(len(tracker.towers), 1)
        self.assertTrue(tracker.towers[0].cash_confirmed)

        # Image mode: Place Farm ($1000) with cash drop ($1500 -> $500) + visible sprite -> confirms immediately!
        tracker.cash = 1500.0
        cf_idx, xy_f = self._first_valid_cand(KIND_FARM, 0)
        dec_f = V5DecodedAction(act_type=4, act_name="PlaceFarm", oracle_cand_idx=cf_idx, tower_xy=xy_f, tower_kind=KIND_FARM)
        agent.apply_decoded_action(dec_f, tracker, map_profile=self.mprof)
        self.assertEqual(len(tracker.towers), 2)
        self.assertIsNotNone(tracker._pending)

        tracker.advance_timers(0.30)
        pitch_bgr, ref_f32 = _make_noisy_pitch_and_ref(*xy_f)
        vis_note = tracker.confirm_pending_placement_visual(
            pitch_bgr, ref_f32, bg_calibrated_live=True, current_cash=500
        )
        self.assertIsNone(vis_note)
        self.assertIsNone(tracker._pending)
        self.assertEqual(len(tracker.towers), 2)
        self.assertTrue(tracker.towers[1].cash_confirmed)

        # Advance past 1.0s with $500 cash -> both towers stay intact!
        tracker.advance_timers(1.0)
        self.assertIsNone(tracker.update_from_hud(HudReading(cash=500.0)))
        self.assertEqual(len(tracker.towers), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
