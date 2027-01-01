"""
CPU-only unit tests verifying all 6 Track-E Category-1 `btdb_live/` live parity fixes:
  - C1-1: Zero V5 sell cooldown (no 1.5s sell lockout in `v5_adapter.py`)
  - C1-2: Inclusive `lock_round` in `SendSpec.is_available` (`btdb_live/config.py`)
  - C1-3: SMFC top-7 nearest `path1 < 3` Dart propagation + `rollback_failed_plan`
  - C1-4: Own Monkey Ace dead-reckoning (`step_ace_flight`) + `obs[220+s*12+9..11]` & `obs[1013..1014]`
  - C1-5: Camo Regrow Rainbow vs Plain Rainbow classification (`btdb_live/vision.py`)
  - C1-6: `path1`-aware Monkey Bank / BIA round-transition estimator with `math.floor` & capacity clamp
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import unittest

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np

from btdb_live.config import (
    BLOON_KIND_LEAD,
    MAP_HEIGHT,
    MAP_WIDTH,
    V5_SEND_TYPE_START,
    load_specs,
)
from btdb_live.map_loader import load_map_profile
from btdb_live.state_tracker import (
    KIND_ACE,
    KIND_DART,
    KIND_FARM,
    LiveStateTracker,
    PendingExpectation,
    TrackedTower,
)
from btdb_live.v5_adapter import (
    V5DecodedAction,
    V5LiveAgent,
    build_v5_live_masks,
    build_v5_live_obs,
    load_v5_oracle_table,
    sync_stable_tower_slots,
)
from btdb_live.vision import DetectedBloon, HudReading, OffsideVision, _classify_bloon_hsv


def _make_dummy_v5_agent(specs) -> V5LiveAgent:
    """Create a lightweight V5LiveAgent shell for testing `apply_decoded_action` without loading a checkpoint."""
    agent = object.__new__(V5LiveAgent)
    agent.specs = specs
    agent._override_disable_reserve = True
    agent.reserved_intent = None
    return agent


def _draw_rainbow_bloon(
    img_bgr: np.ndarray,
    cx: int,
    cy: int,
    rx: int = 16,
    ry: int = 20,
    camo_mode: str = "none",
) -> None:
    """
    Draw a synthetic BTDB1 Rainbow bloon on `img_bgr` at `(cx, cy)`:
      - `camo_mode="none"`: clean horizontal saturated rainbow stripes + 1px dark rim
      - `camo_mode="patches"`: rainbow stripes overlaid with dark/desaturated olive/grey camo blotches
      - `camo_mode="mottled"`: rainbow stripes with high-frequency luminance camo checkerboard/splotches
    """
    h, w = img_bgr.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    ell_norm = ((xx - cx) / float(rx)) ** 2 + ((yy - cy) / float(ry)) ** 2
    inside = ell_norm <= 1.0
    rim = (ell_norm > 0.86) & inside
    interior = inside & (~rim)

    # 6 bright saturated rainbow stripes (OpenCV HSV H in [0, 179])
    stripe_hues = [2, 16, 30, 62, 112, 146]  # Red, Orange, Yellow, Green, Blue, Violet
    patch_hsv = np.zeros((h, w, 3), dtype=np.uint8)
    y_coords = np.broadcast_to(yy, (h, w))
    x_coords = np.broadcast_to(xx, (h, w))
    band_idx = np.clip(((y_coords - (cy - ry)) * len(stripe_hues)) // max(1, 2 * ry), 0, len(stripe_hues) - 1)
    hue_lut = np.array(stripe_hues, dtype=np.uint8)
    patch_hsv[:, :, 0] = hue_lut[band_idx]
    patch_hsv[:, :, 1] = 235
    patch_hsv[:, :, 2] = 235

    if camo_mode == "patches":
        # Authentic BTDB1 camo blotches: jagged dark/desaturated olive-grey patches (~32% of interior)
        blotch = (((x_coords // 5 + y_coords // 4) % 3) == 0) & (((x_coords + y_coords) % 7) < 5)
        patch_hsv[:, :, 1] = np.where(blotch, 55, patch_hsv[:, :, 1])
        patch_hsv[:, :, 2] = np.where(blotch, 80, patch_hsv[:, :, 2])
    elif camo_mode == "mottled":
        # High-frequency luminance camo splotches with moderate saturation
        blotch = (((x_coords // 3) ^ (y_coords // 3)) & 1) == 0
        patch_hsv[:, :, 1] = np.where(blotch, 90, 235)
        patch_hsv[:, :, 2] = np.where(blotch, 115, 240)

    patch_bgr = cv2.cvtColor(patch_hsv, cv2.COLOR_HSV2BGR)
    img_bgr[interior] = patch_bgr[interior]
    img_bgr[rim] = (20, 20, 20)


class TestTrackEParityFixes(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.specs = load_specs()
        cls.mprof = load_map_profile("offside", legacy_offside=False)
        cls.oracle = load_v5_oracle_table("offside")

    # ------------------------------------------------------------------
    # C1-1: V5 Zero Sell Cooldown
    # ------------------------------------------------------------------
    def test_c1_1_v5_zero_sell_cooldown_rapid_liquidation(self) -> None:
        tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.mprof)
        tracker.cash = 500.0
        agent = _make_dummy_v5_agent(self.specs)

        # 3 Farms + 1 Ace -> emergency 3-Farm liquidation in 3 back-to-back steps (dt=0.0s!)
        f1 = TrackedTower(1, KIND_FARM, 74.0, 82.0, path1=2, path2=0, total_invested=3000.0, obs_slot=0)
        f2 = TrackedTower(2, KIND_FARM, 144.0, 82.0, path1=2, path2=0, total_invested=3000.0, obs_slot=1)
        f3 = TrackedTower(3, KIND_FARM, 214.0, 82.0, path1=2, path2=0, total_invested=3000.0, obs_slot=2)
        ace = TrackedTower(4, KIND_ACE, 150.0, 205.0, path1=0, path2=3, total_invested=4700.0, obs_slot=3)
        tracker.towers = [f1, f2, f3, ace]

        for slot_to_sell in (0, 1, 2):
            slots = sync_stable_tower_slots(tracker.towers)
            tmask, pmask, _ = build_v5_live_masks(tracker, self.oracle, slot_towers=slots)
            self.assertTrue(bool(tmask[8]), f"Sell type must be legal before selling slot {slot_to_sell}")
            self.assertTrue(bool(pmask[2, slot_to_sell]), f"Sell ptr must be legal for slot {slot_to_sell}")
            dec = V5DecodedAction(act_type=8, act_name="Sell", ptr_slot=slot_to_sell, sell=True)
            plan = agent.apply_decoded_action(dec, tracker, map_profile=self.mprof)
            self.assertEqual(plan["type"], "sell")
            self.assertEqual(tracker.sell_cd_s, 0.0, "V5 sell must NOT set tracker.sell_cd_s = 1.5!")

        # Cash reflects all 3 farms sold at 80% immediately: 500 + 3 * (3000 * 0.8) = 7700
        self.assertAlmostEqual(tracker.cash, 500.0 + 3.0 * 3000.0 * self.specs.sell_ratio, places=3)
        self.assertEqual(len(tracker.towers), 1)

        # Even if tracker.sell_cd_s is non-zero, V5 masks do NOT gate sell on sell_cd_s,
        # while pending_lock STILL gates sell safely.
        tracker.sell_cd_s = 1.5
        tmask_cd, pmask_cd, _ = build_v5_live_masks(tracker, self.oracle)
        self.assertTrue(bool(tmask_cd[8]) and bool(pmask_cd[2, 3]))

        tracker._pending = PendingExpectation("place", 99, 200.0, tracker.cash, tracker.time_s)
        tmask_pend, pmask_pend, _ = build_v5_live_masks(tracker, self.oracle)
        self.assertFalse(bool(tmask_pend[8]) or bool(pmask_pend[2, 3]))
        tracker._pending = None

        # Legacy V2/V3 state_tracker.compute_action_mask() still preserves its 1.5s sell_cd_s gate
        legacy_mask = tracker.compute_action_mask()
        self.assertFalse(bool(legacy_mask[61]), "Legacy V2/V3 SellAce must remain gated by sell_cd_s")

    # ------------------------------------------------------------------
    # C1-2: Inclusive SendSpec.is_available lock_round
    # ------------------------------------------------------------------
    def test_c1_2_send_spec_lock_round_inclusive(self) -> None:
        locked_sends = [sp for sp in self.specs.all_sends if sp.lock_round > 0]
        self.assertGreaterEqual(len(locked_sends), 8)
        for sp in locked_sends:
            self.assertFalse(sp.is_available(sp.unlock_round - 1), f"{sp.name} should be locked before unlock_round")
            self.assertTrue(sp.is_available(sp.unlock_round), f"{sp.name} should be available on unlock_round")
            self.assertTrue(
                sp.is_available(sp.lock_round),
                f"{sp.name} MUST be available on lock_round={sp.lock_round} (inclusive, matching Rust config.rs!)",
            )
            self.assertFalse(
                sp.is_available(sp.lock_round + 1),
                f"{sp.name} MUST lock on lock_round + 1={sp.lock_round + 1}",
            )

        # Verify specific eco-send boundaries in V5 action masks (GroupedReds lock_round=11, GroupedBlues lock_round=13)
        tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.mprof)
        tracker.cash = 5000.0
        tracker.round_num = 11
        tmask_r11, _, _ = build_v5_live_masks(tracker, self.oracle, allow_sends=True)
        self.assertTrue(bool(tmask_r11[V5_SEND_TYPE_START + 0]), "GroupedReds must be legal on R11")
        self.assertTrue(bool(tmask_r11[V5_SEND_TYPE_START + 1]), "SpacedBlues must be legal on R11")

        tracker.round_num = 12
        tmask_r12, _, _ = build_v5_live_masks(tracker, self.oracle, allow_sends=True)
        self.assertFalse(bool(tmask_r12[V5_SEND_TYPE_START + 0]), "GroupedReds must lock on R12")
        self.assertFalse(bool(tmask_r12[V5_SEND_TYPE_START + 1]), "SpacedBlues must lock on R12")

        tracker.round_num = 13
        tmask_r13, _, _ = build_v5_live_masks(tracker, self.oracle, allow_sends=True)
        self.assertTrue(bool(tmask_r13[V5_SEND_TYPE_START + 2]), "GroupedBlues must be legal on R13")
        self.assertTrue(bool(tmask_r13[V5_SEND_TYPE_START + 3]), "SpacedPinks must be legal on R13")

        tracker.round_num = 14
        tmask_r14, _, _ = build_v5_live_masks(tracker, self.oracle, allow_sends=True)
        self.assertFalse(bool(tmask_r14[V5_SEND_TYPE_START + 2]), "GroupedBlues must lock on R14")
        self.assertFalse(bool(tmask_r14[V5_SEND_TYPE_START + 3]), "SpacedPinks must lock on R14")

    # ------------------------------------------------------------------
    # C1-3: SMFC Top-7 Nearest path1 < 3 Dart Propagation + Rollback
    # ------------------------------------------------------------------
    def test_c1_3_smfc_propagates_top7_and_rolls_back(self) -> None:
        tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.mprof)
        agent = _make_dummy_v5_agent(self.specs)

        # Activated 2-4 SMFC Dart at (200, 200)
        smfc_dart = TrackedTower(1, KIND_DART, 200.0, 200.0, path1=2, path2=4, obs_slot=0)
        # 6 nearest eligible path1<3 Darts (including a tie at distance 50.0: id=6 vs id=7; id=6 wins!)
        d_near1 = TrackedTower(2, KIND_DART, 210.0, 200.0, path1=2, path2=3, smfc_rem=4.5, obs_slot=1)  # d=10
        d_near2 = TrackedTower(3, KIND_DART, 220.0, 200.0, path1=0, path2=0, obs_slot=2)                # d=20
        d_near3 = TrackedTower(4, KIND_DART, 230.0, 200.0, path1=1, path2=2, obs_slot=3)                # d=30
        d_near4 = TrackedTower(5, KIND_DART, 240.0, 200.0, path1=2, path2=2, obs_slot=4)                # d=40
        d_near5 = TrackedTower(6, KIND_DART, 250.0, 200.0, path1=0, path2=3, obs_slot=5)                # d=50 (tie, id=6)
        d_near6 = TrackedTower(7, KIND_DART, 150.0, 200.0, path1=0, path2=3, obs_slot=6)                # d=50 (tie, id=7)
        # 7th & 8th other eligible Darts (8th & 9th overall -> must NOT be transformed!)
        d_tie_loser = TrackedTower(8, KIND_DART, 200.0, 250.0, path1=2, path2=3, obs_slot=7)            # d=50 (tie, id=8 -> excluded!)
        d_far = TrackedTower(9, KIND_DART, 350.0, 450.0, path1=0, path2=0, obs_slot=8)                  # very far
        # Ineligible Darts (path1 >= 3) right next to the SMFC -> MUST be excluded!
        d_spult = TrackedTower(10, KIND_DART, 202.0, 200.0, path1=3, path2=2, obs_slot=9)
        d_jugg = TrackedTower(11, KIND_DART, 200.0, 202.0, path1=4, path2=2, obs_slot=10)
        # Non-Dart towers right next to the SMFC -> MUST be excluded!
        farm = TrackedTower(12, KIND_FARM, 201.0, 201.0, path1=2, path2=0, obs_slot=11)
        ace = TrackedTower(13, KIND_ACE, 199.0, 199.0, path1=2, path2=3, obs_slot=12)

        tracker.towers = [
            smfc_dart, d_near1, d_near2, d_near3, d_near4, d_near5, d_near6,
            d_tie_loser, d_far, d_spult, d_jugg, farm, ace,
        ]
        tracker.sync_ability_order()

        dec = V5DecodedAction(act_type=16, act_name="Ability", ptr_slot=0, ability="smfc")
        plan = agent.apply_decoded_action(dec, tracker, map_profile=self.mprof)
        self.assertEqual(plan["type"], "ability_smfc")
        self.assertAlmostEqual(smfc_dart.ability_cd, self.specs.smfc_cd, places=5)

        expected_active_ids = {1, 2, 3, 4, 5, 6, 7}
        actual_active_ids = {t.tower_id for t in tracker.towers if t.kind == KIND_DART and t.smfc_rem > 0.0}
        self.assertEqual(actual_active_ids, expected_active_ids)
        for t in tracker.towers:
            if t.tower_id in expected_active_ids:
                self.assertAlmostEqual(t.smfc_rem, self.specs.smfc_dur, places=5)
            else:
                self.assertEqual(t.smfc_rem, 0.0)

        # Verify V5 obs reflects SMFC active bit (+9) for all 7 transformed Darts and 0 for excluded Darts
        obs = build_v5_live_obs(tracker, map_profile=self.mprof)
        for slot in range(7):
            self.assertEqual(obs[220 + slot * 12 + 9], 1.0, f"Slot {slot} should show smfc_active=1.0")
        for slot in (7, 8, 9, 10):
            self.assertEqual(obs[220 + slot * 12 + 9], 0.0, f"Slot {slot} should show smfc_active=0.0")
        self.assertAlmostEqual(float(obs[1004 + 7]), 1.0, places=5)

        # Rollback failed SMFC click -> restores ability_cd AND exact prior smfc_rem on ALL 7 affected Darts!
        rolled = tracker.rollback_failed_plan(plan)
        self.assertTrue(rolled)
        self.assertEqual(smfc_dart.ability_cd, 0.0)
        self.assertEqual(smfc_dart.smfc_rem, 0.0)
        self.assertAlmostEqual(d_near1.smfc_rem, 4.5, places=5, msg="Prior partial smfc_rem must be restored!")
        for t in (d_near2, d_near3, d_near4, d_near5, d_near6):
            self.assertEqual(t.smfc_rem, 0.0)

    # ------------------------------------------------------------------
    # C1-4: Own Monkey Ace Dead-Reckoning & Rust Parity
    # ------------------------------------------------------------------
    def test_c1_4_ace_dead_reckoning_and_obs_wiring(self) -> None:
        tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.mprof)
        tracker.cash = 5000.0
        agent = _make_dummy_v5_agent(self.specs)

        # Place Ace via V5 apply_decoded_action
        pad_x, pad_y = 200.0, 260.0
        place_dec = V5DecodedAction(
            act_type=5, act_name="PlaceAce", oracle_cand_idx=0, tower_xy=(pad_x, pad_y), tower_kind=KIND_ACE
        )
        plan = agent.apply_decoded_action(place_dec, tracker, map_profile=self.mprof)
        self.assertEqual(plan["type"], "place")
        ace = tracker.towers[0]
        self.assertAlmostEqual(ace.plane_x, pad_x + self.specs.ace_circle_radius, places=4)
        self.assertAlmostEqual(ace.plane_y, pad_y, places=4)
        self.assertAlmostEqual(ace.ace_vel_x, 0.0, places=5)
        self.assertAlmostEqual(ace.ace_vel_y, -1.0, places=5)

        # Circle orbit for 3.0s (10 steps of 0.30s): stays on radius ~196 and moves continuously at 185 px/s
        prev_x, prev_y = ace.plane_x, ace.plane_y
        for _ in range(10):
            tracker.advance_timers(0.30)
            step_d = math.hypot(ace.plane_x - prev_x, ace.plane_y - prev_y)
            self.assertGreater(step_d, 45.0)
            self.assertLessEqual(step_d, 185.0 * 0.30 + 1.0)
            speed_norm = math.hypot(ace.ace_vel_x, ace.ace_vel_y)
            self.assertAlmostEqual(speed_norm, 1.0, places=3)
            rad = math.hypot(ace.plane_x - pad_x, ace.plane_y - pad_y)
            self.assertAlmostEqual(rad, self.specs.ace_circle_radius, delta=4.0)
            prev_x, prev_y = ace.plane_x, ace.plane_y

        # Check obs[220 + 0*12 + 9..11] and obs[1013..1014]
        obs = build_v5_live_obs(tracker, map_profile=self.mprof)
        self.assertAlmostEqual(float(obs[220 + 9]), max(-0.5, min(1.5, ace.plane_x / MAP_WIDTH)), places=5)
        self.assertAlmostEqual(float(obs[220 + 10]), max(-0.5, min(1.5, ace.plane_y / MAP_HEIGHT)), places=5)
        self.assertAlmostEqual(float(obs[220 + 11]), 0.0, places=5)  # Circle=0 * 0.5
        self.assertAlmostEqual(float(obs[1013]), ace.ace_vel_x, places=5)
        self.assertAlmostEqual(float(obs[1014]), ace.ace_vel_y, places=5)

        # Switch to FigInf (act_type=14) and Fig8 (act_type=15): no teleport, updates ace_path & heading
        before_switch = (ace.plane_x, ace.plane_y)
        agent.apply_decoded_action(V5DecodedAction(act_type=14, act_name="SetAceFigInf", ptr_slot=0), tracker)
        self.assertEqual(ace.ace_path, 1)
        self.assertEqual((ace.plane_x, ace.plane_y), before_switch, "Path switch must never teleport plane!")
        for _ in range(15):
            tracker.advance_timers(0.30)
        obs_inf = build_v5_live_obs(tracker, map_profile=self.mprof)
        self.assertAlmostEqual(float(obs_inf[220 + 11]), 0.5, places=5)
        self.assertAlmostEqual(float(obs_inf[1013]), ace.ace_vel_x, places=5)
        self.assertAlmostEqual(float(obs_inf[1014]), ace.ace_vel_y, places=5)

        agent.apply_decoded_action(V5DecodedAction(act_type=15, act_name="SetAceFig8", ptr_slot=0), tracker)
        self.assertEqual(ace.ace_path, 2)
        for _ in range(15):
            tracker.advance_timers(0.30)
        obs_f8 = build_v5_live_obs(tracker, map_profile=self.mprof)
        self.assertAlmostEqual(float(obs_f8[220 + 11]), 1.0, places=5)

        # Multi-Ace velocity mean check in obs[1013..1014]
        ace2 = TrackedTower(2, KIND_ACE, 320.0, 260.0, obs_slot=1, ace_vel_x=1.0, ace_vel_y=0.0)
        tracker.towers.append(ace2)
        obs_2 = build_v5_live_obs(tracker, map_profile=self.mprof)
        self.assertAlmostEqual(float(obs_2[1013]), 0.5 * (ace.ace_vel_x + 1.0), places=5)
        self.assertAlmostEqual(float(obs_2[1014]), 0.5 * (ace.ace_vel_y + 0.0), places=5)

    def test_c1_4_ace_flight_matches_rust_sim_exact(self) -> None:
        """Cross-check dead-reckoned Ace trajectory directly against live Rust `btdb_env` snapshot."""
        import json
        import btdb_env
        from btdb_live.config import DATA_DIR, V5_NUM_PTR_TYPES, V5_NUM_TYPES, V5_OBS_DIM

        env = btdb_env.VecOffsideEnv(
            str(DATA_DIR), 1, 6, 12000, 21, 0.0, False,
            [str(DATA_DIR / "maps" / "offside.toml")], 0, True, False, 12345
        )
        obs_u16 = np.empty((1, V5_OBS_DIM), np.uint16)
        tm_np = np.empty((1, V5_NUM_TYPES), np.bool_)
        pm_np = np.empty((1, V5_NUM_PTR_TYPES), np.uint32)
        cand_np = np.empty((1, 3, 2), np.uint64)
        rew_np = np.empty((1,), np.float32)
        done_np = np.empty((1,), np.float32)
        rnd_np = np.empty((1,), np.int32)
        win_np = np.empty((1,), np.int32)
        aw_np = np.ones((1,), np.uint8)
        dt_np = np.ones((1,), np.uint8)
        mids_np = np.empty((1,), np.int64)
        env.reset_v5_into_bf16(obs_u16, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np)

        # Wait until cash >= 850 to place an Ace (act_type=5)
        placed = False
        for _ in range(120):
            if tm_np[0, 5]:
                env.step_v5_into_bf16(
                    np.array([5], np.int64), np.array([0], np.int64), np.zeros(1, np.int64),
                    None, None, None, obs_u16, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
                    place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np,
                )
                placed = True
                break
            env.step_v5_into_bf16(
                np.array([0], np.int64), np.zeros(1, np.int64), np.zeros(1, np.int64),
                None, None, None, obs_u16, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
                place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np,
            )
        self.assertTrue(placed, "Could not place Monkey Ace in Rust env")

        def _snap_ace():
            raw = env.snapshot_env(0).to_bytes()
            d = json.loads(raw[raw.index(b"{"):].decode("utf-8"))
            aces = [t for t in d["players"][0]["towers"] if t["kind"] == "MonkeyAce"]
            return d["time_s"], aces[0]

        t0, a0 = _snap_ace()
        py_tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.mprof)
        py_ace = TrackedTower(
            1, KIND_ACE, float(a0["x"]), float(a0["y"]),
            plane_x=float(a0["plane_x"]), plane_y=float(a0["plane_y"]),
            ace_vel_x=float(a0["plane_dx"]), ace_vel_y=float(a0["plane_dy"]),
            ace_lobe=int(a0.get("ace_lobe", 0)),
            ace_lobe_armed=bool(a0.get("ace_lobe_armed", False)),
            obs_slot=0,
        )
        py_tracker.towers = [py_ace]

        # Step 10 macro frames (3.0s = 60 Rust physics ticks) in Circle
        for _ in range(10):
            env.step_v5_into_bf16(
                np.array([0], np.int64), np.zeros(1, np.int64), np.zeros(1, np.int64),
                None, None, None, obs_u16, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
                place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np,
            )
        t1, a1 = _snap_ace()
        py_tracker.advance_timers(float(t1 - t0))

        self.assertAlmostEqual(py_ace.plane_x, float(a1["plane_x"]), delta=0.25)
        self.assertAlmostEqual(py_ace.plane_y, float(a1["plane_y"]), delta=0.25)
        self.assertAlmostEqual(py_ace.ace_vel_x, float(a1["plane_dx"]), delta=1e-3)
        self.assertAlmostEqual(py_ace.ace_vel_y, float(a1["plane_dy"]), delta=1e-3)

    # ------------------------------------------------------------------
    # C1-5: Camo Regrow Rainbow Detection
    # ------------------------------------------------------------------
    def test_c1_5_camo_vs_plain_rainbow_detection(self) -> None:
        vision = OffsideVision(self.specs, enable_ocr=False)
        # Pick a clean point on the Offside track polyline
        tx, ty = self.specs.point_at_frac(0.35)
        cx, cy = int(round(tx)), int(round(ty))

        # 1. Plain Rainbow -> kind=9, camo=False, obs[1015]=0.0
        img_plain = vision.ref_bgr.copy()
        _draw_rainbow_bloon(img_plain, cx, cy, camo_mode="none")
        hist_plain, det_plain = vision.extract_bloons(img_plain, round_num=13)
        rainbows_plain = [b for b in det_plain if b.kind == 9]
        self.assertGreaterEqual(len(rainbows_plain), 1, f"Expected plain Rainbow detection, got {det_plain}")
        self.assertTrue(all(not b.camo for b in rainbows_plain), f"Plain Rainbow must have camo=False: {rainbows_plain}")
        bkt = rainbows_plain[0].bucket
        self.assertEqual(float(hist_plain[bkt * 6 + 3]), 0.0)

        tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.mprof)
        tracker.round_num = 13
        obs_plain = build_v5_live_obs(tracker, self_sent_bloons=rainbows_plain, map_profile=self.mprof)
        self.assertEqual(float(obs_plain[1015]), 0.0, "Plain Rainbow rush must NOT set sent_has_lead_or_camo!")

        # 2. Camo Regrow Rainbow (dark/desaturated blotches) -> kind=9, camo=True, camo_frac=1.0, obs[1015]=1.0
        img_camo = vision.ref_bgr.copy()
        _draw_rainbow_bloon(img_camo, cx, cy, camo_mode="patches")
        hist_camo, det_camo = vision.extract_bloons(img_camo, round_num=13)
        rainbows_camo = [b for b in det_camo if b.kind == 9]
        self.assertGreaterEqual(len(rainbows_camo), 1, f"Expected Camo Rainbow detection, got {det_camo}")
        self.assertTrue(any(b.camo for b in rainbows_camo), f"Camo Rainbow MUST have camo=True: {rainbows_camo}")
        bkt_c = rainbows_camo[0].bucket
        self.assertGreater(float(hist_camo[bkt_c * 6 + 3]), 0.5, "camo_frac must be populated for Camo Rainbows!")

        obs_camo = build_v5_live_obs(tracker, self_sent_bloons=rainbows_camo, map_profile=self.mprof)
        self.assertEqual(float(obs_camo[1015]), 1.0, "Camo Regrow Rainbow rush MUST set obs[1015] (sent_has_lead_or_camo)!")

        # 3. High-frequency mottled Camo Rainbow -> kind=9, camo=True
        img_mottled = vision.ref_bgr.copy()
        _draw_rainbow_bloon(img_mottled, cx, cy, camo_mode="mottled")
        _, det_mottled = vision.extract_bloons(img_mottled, round_num=13)
        rainbows_mottled = [b for b in det_mottled if b.kind == 9]
        self.assertGreaterEqual(len(rainbows_mottled), 1)
        self.assertTrue(any(b.camo for b in rainbows_mottled))

        # 4. Backward compatibility of direct _classify_bloon_hsv call without optional kwargs
        k_def, _, c_def = _classify_bloon_hsv(90.0, 200.0, 220.0, 950.0, 1.5, round_num=13)
        self.assertEqual((k_def, c_def), (9, False))
        k_cam, _, c_cam = _classify_bloon_hsv(90.0, 200.0, 220.0, 950.0, 1.5, round_num=13, camo_patch_frac=0.25, v_hf_std=28.0)
        self.assertEqual((k_cam, c_cam), (9, True))

    # ------------------------------------------------------------------
    # C1-6: path1-aware Bank / BIA Round-Transition Estimator
    # ------------------------------------------------------------------
    def test_c1_6_bank_and_bia_round_transition_parity(self) -> None:
        tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.mprof)
        tracker.round_num = 10

        b03 = TrackedTower(1, KIND_FARM, 74.0, 82.0, path1=0, path2=3, placed_round=9)
        b13 = TrackedTower(2, KIND_FARM, 144.0, 82.0, path1=1, path2=3, placed_round=9)
        b23 = TrackedTower(3, KIND_FARM, 214.0, 82.0, path1=2, path2=3, placed_round=9)
        bia04 = TrackedTower(4, KIND_FARM, 74.0, 148.0, path1=0, path2=4, placed_round=9)
        bia14 = TrackedTower(5, KIND_FARM, 144.0, 148.0, path1=1, path2=4, placed_round=9)
        bia24 = TrackedTower(6, KIND_FARM, 214.0, 148.0, path1=2, path2=4, placed_round=9)
        # Newly placed on R11 should NOT receive R11 transition deposit
        b_new = TrackedTower(7, KIND_FARM, 284.0, 82.0, path1=2, path2=3, placed_round=11)
        # Near-cap Bank and BIA to test capacity clamping
        b_cap = TrackedTower(8, KIND_FARM, 74.0, 214.0, path1=2, path2=3, placed_round=9, bank_balance=4500.0)
        bia_cap = TrackedTower(9, KIND_FARM, 144.0, 214.0, path1=2, path2=4, placed_round=9, bank_balance=18000.0)
        tracker.towers = [b03, b13, b23, bia04, bia14, bia24, b_new, b_cap, bia_cap]

        # Trigger debounced R10 -> R11 transition (2 matching frames)
        hud_r11 = HudReading(round_num=11, in_pregame=False)
        tracker.update_from_hud(hud_r11)
        tracker.update_from_hud(hud_r11)
        self.assertEqual(tracker.round_num, 11)

        # Verify exact floor((bal + deposit[p1]) * (1 + rate)) matching state.rs:2920-2936!
        self.assertEqual(b03.bank_balance, float(math.floor(675.0 * 1.10)))    # 742.0 (floored from 742.5)
        self.assertEqual(b13.bank_balance, float(math.floor(735.0 * 1.10)))    # 808.0 (floored from 808.5)
        self.assertEqual(b23.bank_balance, float(math.floor(945.0 * 1.10)))    # 1039.0 (floored from 1039.5)
        self.assertEqual(bia04.bank_balance, float(math.floor(1500.0 * 1.20))) # 1800.0
        self.assertEqual(bia14.bank_balance, float(math.floor(1560.0 * 1.20))) # 1872.0
        self.assertEqual(bia24.bank_balance, float(math.floor(1770.0 * 1.20))) # 2124.0
        self.assertEqual(b_new.bank_balance, 0.0)
        self.assertEqual(b_cap.bank_balance, 5000.0)
        self.assertEqual(bia_cap.bank_balance, 20000.0)

        # Second round transition R11 -> R12 verifies compounding + floor
        hud_r12 = HudReading(round_num=12, in_pregame=False)
        tracker.update_from_hud(hud_r12)
        tracker.update_from_hud(hud_r12)
        self.assertEqual(tracker.round_num, 12)
        self.assertEqual(b23.bank_balance, float(math.floor((1039.0 + 945.0) * 1.10)))   # 2182.0
        self.assertEqual(bia24.bank_balance, float(math.floor((2124.0 + 1770.0) * 1.20))) # 4672.0
        self.assertEqual(b_new.bank_balance, float(math.floor(945.0 * 1.10)))             # 1039.0


if __name__ == "__main__":
    unittest.main()
