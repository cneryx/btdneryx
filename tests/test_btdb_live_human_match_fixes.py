"""
CPU-Only Unit Test Suite for the 6 Real Human-Match Sim-to-Real Fixes in `btdb_live/`.

Verifies:
  1. AI vs Sent bloon split (`split_ai_vs_sent_bloons`) on split-path & shared-path maps,
     wiring of `self_sent_hist`/`opp_sent_hist`, `observe_self_sent_bloons -> record_opp_visible_send`
     (`obs[1098..1099]`), `own_queued_sends` (`obs[1017..1022)`), and map-switch `bloon_physics` refresh.
  2. Activated Abilities (`Ability=16`, SMFC vs GZ) exact tray-order tracking (`[smfc, gz]` vs
     `[gz, smfc]` vs sell-rebuy vs multi-tower sell), firing ONLY the exact single slot.
  3. All 24 Bloon Send Bar mappings (`send_idx=0..23`, V5 `act_type=28..51`) verifying exact
     `(page, slot, camo, regrow)` — including `CamoLeads -> (1, 1, camo=True)` and
     `CamoRegrowRainbows -> (1, 6, camo=True, regrow=True)`.
  4. `PlaceSpikesAiExit` (`0.94` on split-path maps like `offside`, `0.65` on shared-path maps
     like `battle_park` & `bloon_circles`), right-side mirrored `CollectBank`, non-blocking
     staggered banana sweep (`<=2` farms/tick, skip on urgent defense, `±34 px` BRF radius),
     and immediate `hover_verify` rollback (`tracker.rollback_failed_plan`).
  5. Opponent tower upgrade estimation (`3-0` Republic, `4-2` BRF, `x-3` Bank, `x-4` SMFC,
     `4-0` Juggernaut, `x-4` GZ Ace) populating non-zero `opp_cap_mask` (`obs[1029]`) with zero
     false positives on clean background.
  6. `btdb_live/run_live.py` default V5 release resolution (`deploy_router_s16_release.json`
     -> fallback `main_s16_search_v4.pt`) and `0.30s` V5 decision cadence (while keeping
     `--arch v3` and CLI overrides functional).

Run (CPU-only):
    $env:CUDA_VISIBLE_DEVICES=""; $env:RAYON_NUM_THREADS="4"
    .\\.venv\\Scripts\\python.exe -m unittest -v tests/test_btdb_live_human_match_fixes.py
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import sys
import unittest

# Enforce strict CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("RAYON_NUM_THREADS", "4")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from btdb_live import executor as executor_mod
from btdb_live.benchmark_readiness import RecordingExecutor
from btdb_live.bloon_tracker import load_bloon_physics
from btdb_live.capture import ClientRect
from btdb_live.config import (
    BLOON_KIND_LEAD,
    DECISION_DT,
    UI_UV,
    V5_DECISION_DT,
    V5_EXTRA_ECON_START,
    V5_NUM_SENDS,
    V5_SEND_TYPE_START,
    load_specs,
)
from btdb_live.executor import (
    CAMO_MOD_UV,
    PRIVATE_SEND_UI_UV,
    REGROW_MOD_UV,
    get_ability_uv,
    get_send_ui_uvs,
    resolve_send_ui_page_slot,
    resolve_send_ui_spec,
)
from btdb_live.map_loader import load_map_profile
from btdb_live.run_live import (
    DEFAULT_V5_RELEASE_CKPT,
    DEFAULT_V5_RELEASE_ROUTER,
    _default_checkpoint,
    resolve_live_launch_config,
)
from btdb_live.state_tracker import (
    KIND_ACE,
    KIND_DART,
    KIND_FARM,
    LiveStateTracker,
    TrackedTower,
)
from btdb_live.v5_adapter import (
    V5DecodedAction,
    V5LiveAgent,
    build_v5_live_masks,
    build_v5_live_obs,
    load_v5_oracle_table,
    sample_spike_xy,
    sync_stable_tower_slots,
)
from btdb_live.vision import (
    DetectedBloon,
    OffsideVision,
    build_bloon_hist,
    map_has_same_paths,
    split_ai_vs_sent_bloons,
)


class TestBtdbLiveHumanMatchFixes(unittest.TestCase):
    """Comprehensive CPU-only verification of all 6 real human-match sim-to-real fixes."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.specs = load_specs()
        cls.offside = load_map_profile("offside", legacy_offside=False)
        cls.battle_park = load_map_profile("battle_park", legacy_offside=False)
        cls.bloon_circles = load_map_profile("bloon_circles", legacy_offside=False)
        cls.a_game = load_map_profile("a_game", legacy_offside=False)

    # ------------------------------------------------------------------
    # Fix 1: AI vs Sent split, sent histograms, visible send spend,
    #        own_queued_sends, and map-switch bloon_physics refresh
    # ------------------------------------------------------------------

    def test_1_split_ai_vs_sent_bloons_hist_visible_send_and_queued_sends(self) -> None:
        self.assertFalse(map_has_same_paths(self.offside))
        self.assertFalse(map_has_same_paths(self.a_game))
        self.assertTrue(map_has_same_paths(self.battle_park))
        self.assertTrue(map_has_same_paths(self.bloon_circles))

        # 1a. Split-path map (a_game: lane 0 = AI, lane 1/2 = Sent): zero double-counting
        b_ai_r3 = DetectedBloon(100.0, 200.0, 0.25, 4, kind=1, count_est=3.0, area=2700.0, lane_idx=0, track_id=101)
        b_sent_r3 = DetectedBloon(150.0, 350.0, 0.15, 2, kind=1, count_est=4.0, area=3600.0, lane_idx=1, track_id=102)
        ai_list, sent_list = split_ai_vs_sent_bloons([b_ai_r3, b_sent_r3], self.a_game, round_num=3)
        self.assertEqual(ai_list, [b_ai_r3])
        self.assertEqual(sent_list, [b_sent_r3])
        self.assertEqual(len(ai_list) + len(sent_list), 2)

        # 1b. Shared-path map (battle_park, R13): natural Yellow Regrow stays AI; Camo Lead & Regrow Rainbow go Sent
        b_nat_y = DetectedBloon(120.0, 120.0, 0.20, 3, kind=3, count_est=2.0, area=1800.0, regrow=True, lane_idx=0, track_id=201)
        b_rush_cl = DetectedBloon(130.0, 200.0, 0.35, 5, kind=BLOON_KIND_LEAD, count_est=2.0, area=1800.0, camo=True, lane_idx=0, track_id=202)
        b_rush_rr = DetectedBloon(140.0, 260.0, 0.50, 8, kind=9, count_est=3.0, area=2700.0, camo=True, regrow=True, lane_idx=0, track_id=203)
        ai_bp, sent_bp = split_ai_vs_sent_bloons([b_nat_y, b_rush_cl, b_rush_rr], self.battle_park, round_num=13)
        self.assertEqual(ai_bp, [b_nat_y])
        self.assertEqual(sent_bp, [b_rush_cl, b_rush_rr])
        self.assertEqual(len(ai_bp) + len(sent_bp), 3)

        # 1c. Build histograms + trigger observe_self_sent_bloons + own_queued_sends -> V5 obs[802..994), [1017..1022), [1098..1099]
        tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.battle_park)
        tracker.round_num = 13
        tracker.time_s = 120.0
        tracker.cash = 3000.0

        # Observe incoming enemy rush (twice with same track_ids -> second call must NOT double-count!)
        n_rec1 = tracker.observe_self_sent_bloons(sent_bp)
        self.assertEqual(n_rec1, 2)
        spend_after_first = sum(cost for _, cost in tracker.opp_sent_groups_history)
        self.assertGreater(spend_after_first, 0.0)
        n_rec2 = tracker.observe_self_sent_bloons(sent_bp)
        self.assertEqual(n_rec2, 0, "Repeated frames with same track_id must not double-count enemy send spend")
        self.assertAlmostEqual(sum(cost for _, cost in tracker.opp_sent_groups_history), spend_after_first, places=4)

        # Queue our own CamoLead send (send_idx=12) into tracker
        spec_cl = self.specs.all_sends[12]
        tracker.enqueue_own_send(spec_cl, 12)
        self.assertEqual(len(tracker.own_queued_sends), 1)
        self.assertEqual(tracker.own_queued_sends[0].name, "CamoLeads")

        self_ai_hist = build_bloon_hist(ai_bp)
        self_sent_hist = build_bloon_hist(sent_bp)
        opp_ai_hist = build_bloon_hist([b_ai_r3])
        opp_sent_hist = build_bloon_hist([b_sent_r3])

        obs = build_v5_live_obs(
            tracker,
            self_ai_hist=self_ai_hist,
            self_sent_hist=self_sent_hist,
            opp_ai_hist=opp_ai_hist,
            opp_sent_hist=opp_sent_hist,
            self_ai_bloons=ai_bp,
            self_sent_bloons=sent_bp,
            opp_ai_bloons=[b_ai_r3],
            opp_sent_bloons=[b_sent_r3],
            map_profile=self.battle_park,
            own_queued_sends=tracker.own_queued_sends,
        )
        # Non-zero self_sent_hist [802..898) and opp_sent_hist [898..994)
        self.assertGreater(float(np.abs(obs[802:898]).sum()), 0.0)
        self.assertGreater(float(np.abs(obs[898:994]).sum()), 0.0)
        # Live own_queued_sends [1017..1022): count, log_rbe, moab=0, camo=1, lead=1
        self.assertGreater(obs[1017], 0.0)
        self.assertGreater(obs[1018], 0.0)
        self.assertEqual(obs[1019], 0.0)
        self.assertEqual(obs[1020], 1.0)
        self.assertEqual(obs[1021], 1.0)
        # Live opp_visible_send_spend_last_6s [1098] and opp_cum_visible_eco_gain [1099]
        self.assertGreater(obs[V5_EXTRA_ECON_START + 4], 0.0)
        self.assertGreater(obs[V5_EXTRA_ECON_START + 5], 0.0)

        # Drain send queue via advance_timers -> own_queued_sends clears cleanly
        tracker.advance_timers(5.0)
        self.assertEqual(len(tracker.own_queued_sends), 0)

        # 1d. Map-switch bloon_physics refresh produces distinct calibrated speed vs Offside
        phys_off = load_bloon_physics(map_path=self.offside.toml_path)
        phys_bp = load_bloon_physics(map_path=self.battle_park.toml_path)
        self.assertNotAlmostEqual(phys_off.red_speed_px_s, phys_bp.red_speed_px_s, places=1)

    # ------------------------------------------------------------------
    # Fix 2: Activated Abilities (SMFC vs GZ) tray-order tracking
    # ------------------------------------------------------------------

    def test_2_ability_tray_order_smfc_vs_gz_and_sell_rebuy(self) -> None:
        rect = ClientRect(0, 0, 0, 800, 600, True)
        orig_sleep = executor_mod.time.sleep
        executor_mod.time.sleep = lambda _s: None
        try:
            # Case A: Upgrade Dart x-4 FIRST, Ace x-4 SECOND -> ["smfc", "gz"]
            tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.offside)
            tracker.cash = 50000.0
            dart = TrackedTower(1, KIND_DART, 200.0, 200.0, path1=2, path2=3, total_invested=2000.0, obs_slot=0)
            ace = TrackedTower(2, KIND_ACE, 150.0, 205.0, path1=0, path2=3, total_invested=5000.0, obs_slot=1)
            tracker.towers = [dart, ace]

            tracker.apply_action_optimistic(23)  # Dart 2-3 -> 2-4 (SMFC)
            tracker._pending = None
            self.assertEqual(tracker.ability_order, ["smfc"])
            tracker.apply_action_optimistic(27)  # Ace 0-3 -> 0-4 (GZ)
            tracker._pending = None
            self.assertEqual(tracker.ability_order, ["smfc", "gz"])

            ex = RecordingExecutor(player_side="left")
            plan_smfc = tracker.apply_action_optimistic(32)
            plan_gz = tracker.apply_action_optimistic(33)
            self.assertEqual(plan_smfc["ability_slot"], 0)
            self.assertEqual(plan_gz["ability_slot"], 1)

            ex.clear_events()
            self.assertTrue(ex.execute_plan(plan_smfc, rect))
            self.assertEqual(len(ex.clicks), 1, "SMFC must fire ONLY 1 single click!")
            self.assertEqual(ex.clicks[0][:2], rect.uv_to_screen(*UI_UV["ability_0"]))

            ex.clear_events()
            self.assertTrue(ex.execute_plan(plan_gz, rect))
            self.assertEqual(len(ex.clicks), 1, "GZ must fire ONLY 1 single click (NEVER double-click ability_0)!")
            self.assertEqual(ex.clicks[0][:2], rect.uv_to_screen(*UI_UV["ability_1"]))

            # Case B: Sell ONLY x-4 Dart -> GZ slides to slot 0; rebuy new x-4 Dart -> ["gz", "smfc"]!
            tracker.sell_cd_s = 0.0
            tracker.apply_action_optimistic(29)  # Sell Dart
            self.assertEqual(tracker.ability_order, ["gz"])
            ace.ability_cd = 0.0
            plan_gz_solo = tracker.apply_action_optimistic(33)
            self.assertEqual(plan_gz_solo["ability_slot"], 0)
            ex.clear_events()
            self.assertTrue(ex.execute_plan(plan_gz_solo, rect))
            self.assertEqual(ex.clicks, [(*rect.uv_to_screen(*UI_UV["ability_0"]), False)])

            dart2 = TrackedTower(3, KIND_DART, 240.0, 220.0, path1=2, path2=3, total_invested=2000.0, obs_slot=2)
            tracker.towers.append(dart2)
            tracker.apply_action_optimistic(23)  # Upgrade dart2 -> 2-4 SMFC
            tracker._pending = None
            self.assertEqual(tracker.ability_order, ["gz", "smfc"])

            ace.ability_cd = 0.0
            plan_gz_first = tracker.apply_action_optimistic(33)
            plan_smfc_second = tracker.apply_action_optimistic(32)
            self.assertEqual(plan_gz_first["ability_slot"], 0)
            self.assertEqual(plan_smfc_second["ability_slot"], 1)

            ex.clear_events()
            ex.execute_plan(plan_gz_first, rect)
            self.assertEqual(ex.clicks, [(*rect.uv_to_screen(*UI_UV["ability_0"]), False)])

            ex.clear_events()
            ex.execute_plan(plan_smfc_second, rect)
            self.assertEqual(ex.clicks, [(*rect.uv_to_screen(*UI_UV["ability_1"]), False)])

            # Case C: Two x-4 Darts -> selling one keeps "smfc" in its existing slot
            dart3 = TrackedTower(4, KIND_DART, 260.0, 240.0, path1=2, path2=4, total_invested=8000.0, obs_slot=3)
            tracker.towers.append(dart3)
            tracker.sync_ability_order()
            self.assertEqual(tracker.ability_order, ["gz", "smfc"])
            tracker.sell_cd_s = 0.0
            tracker.apply_action_optimistic(29)
            self.assertEqual(tracker.ability_order, ["gz", "smfc"])

            # Case D: Clean single-click fallback to right-side ability_0 (translated, NOT mirrored!) when executor has no ability_order
            ex_fb = RecordingExecutor(player_side="right")
            ex_fb.execute_plan({"type": "ability_gz"}, rect)
            u_r, v_r = get_ability_uv(0, player_side="right", old_school=False, ability_name="gz")
            self.assertEqual(ex_fb.clicks, [(*rect.uv_to_screen(u_r, v_r), False)])
        finally:
            executor_mod.time.sleep = orig_sleep

    # ------------------------------------------------------------------
    # Fix 3: ALL 24 Bloon Send Bar Mappings (send_idx 0..23)
    # ------------------------------------------------------------------

    def test_3_all_24_send_bar_mappings_and_modifiers(self) -> None:
        expected_table = [
            # idx, name,                   page, slot, camo,  regrow
            (0,  "GroupedReds",             0, 0, False, False),
            (1,  "SpacedBlues",             0, 1, False, False),
            (2,  "GroupedBlues",            0, 2, False, False),
            (3,  "SpacedPinks",             0, 3, False, False),
            (4,  "GroupedGreens",           0, 4, False, False),
            (5,  "SpacedBlacks",            0, 5, False, False),
            (6,  "GroupedYellows",          0, 6, False, False),
            (7,  "SpacedWhites",            0, 7, False, False),
            (8,  "GroupedPinks",            1, 0, False, False),
            (9,  "SpacedLeads",             1, 1, False, False),
            (10, "GroupedWhites",           1, 2, False, False),
            (11, "GroupedBlacks",           1, 4, False, False),  # Page 1 Col 2 Top ($150)
            (12, "CamoLeads",               1, 1, True,  False),  # Leads button ($90) + Camo mod
            (13, "GroupedZebras",           1, 6, False, False),  # Page 1 Col 3 Top ($220)
            (14, "RegrowRainbows",          1, 7, False, True),   # Page 1 Col 3 Bot ($550) + Regrow
            (15, "CamoRegrowRainbows",      1, 7, True,  True),   # Page 1 Col 3 Bot ($550) + Camo + Regrow
            (16, "FastCooldownCeramic",     2, 0, False, False),
            (17, "Moab",                    2, 1, False, False),
            (18, "FastCooldownMoab",        2, 2, False, False),
            (19, "Bfb",                     2, 3, False, False),
            (20, "FastCooldownBfb",         2, 4, False, False),
            (21, "Zomg",                    2, 5, False, False),
            (22, "FastCooldownZomg",        2, 6, False, False),
            (23, "GroupedRainbows",         1, 7, False, False),  # Page 1 Col 3 Bot ($550, no mods)
        ]
        self.assertEqual(len(expected_table), V5_NUM_SENDS)
        self.assertEqual(len(self.specs.all_sends), V5_NUM_SENDS)

        rect = ClientRect(0, 0, 0, 800, 600, True)
        orig_sleep = executor_mod.time.sleep
        executor_mod.time.sleep = lambda _s: None
        try:
            for side in ("left", "right"):
                ex = RecordingExecutor(player_side=side)
                slots_uv, _prev_uv, _next_uv, camo_uv, regrow_uv = get_send_ui_uvs(side)

                def _click_for(uv):
                    return (*rect.uv_to_screen(*uv), False)

                for idx, exp_name, exp_page, exp_slot, exp_camo, exp_regrow in expected_table:
                    spec = self.specs.all_sends[idx]
                    self.assertEqual(spec.name, exp_name, f"sends.toml mismatch at idx={idx}")
                    self.assertEqual(resolve_send_ui_page_slot(idx), (exp_page, exp_slot))
                    self.assertEqual(
                        resolve_send_ui_spec(idx, self.specs),
                        (exp_page, exp_slot, exp_camo, exp_regrow),
                    )

                    ex._send_page = exp_page  # Check exact button + modifier sequence on target page
                    ex.clear_events()
                    ok = ex.execute_plan({"type": "send", "send_idx": idx, "spec": spec}, rect)
                    self.assertTrue(ok)

                    expected_clicks = []
                    if exp_camo:
                        expected_clicks.append(_click_for(camo_uv))
                    if exp_regrow:
                        expected_clicks.append(_click_for(regrow_uv))
                    expected_clicks.append(_click_for(slots_uv[exp_slot]))
                    if exp_camo:
                        expected_clicks.append(_click_for(camo_uv))
                    if exp_regrow:
                        expected_clicks.append(_click_for(regrow_uv))
                    self.assertEqual(
                        ex.clicks,
                        expected_clicks,
                        f"Click sequence mismatch for send_idx={idx} ({exp_name}) on side={side}",
                    )
        finally:
            executor_mod.time.sleep = orig_sleep

    # ------------------------------------------------------------------
    # Fix 4: PlaceSpikesAiExit, Right-Side CollectBank, Staggered Banana
    #        Sweep, & hover_verify Rollback
    # ------------------------------------------------------------------

    def test_4_spikes_ai_exit_right_bank_staggered_sweep_and_hover_rollback(self) -> None:
        # 4a. PlaceSpikesAiExit matches crates/btdb-sim/src/v5_mdp.rs:1043-1049
        sx_off, sy_off, frac_off = sample_spike_xy(27, self.offside, self.specs)
        self.assertAlmostEqual(frac_off, 0.94, places=6)
        exp_ox, exp_oy = self.offside.point_at_frac(0.94)
        self.assertAlmostEqual(sx_off, exp_ox, places=4)
        self.assertAlmostEqual(sy_off, exp_oy, places=4)

        sx_bp, sy_bp, frac_bp = sample_spike_xy(27, self.battle_park, self.specs)
        self.assertAlmostEqual(frac_bp, 0.65, places=6)
        exp_bx, exp_by = self.battle_park.point_at_frac(0.65)
        self.assertAlmostEqual(sx_bp, exp_bx, places=4)
        self.assertAlmostEqual(sy_bp, exp_by, places=4)

        sx_bc, sy_bc, frac_bc = sample_spike_xy(27, self.bloon_circles, self.specs)
        self.assertAlmostEqual(frac_bc, 0.65, places=6)
        exp_cx, exp_cy = self.bloon_circles.point_at_frac(0.65)
        self.assertAlmostEqual(sx_bc, exp_cx, places=4)
        self.assertAlmostEqual(sy_bc, exp_cy, places=4)

        rect = ClientRect(0, 0, 0, 800, 600, True)
        orig_sleep = executor_mod.time.sleep
        executor_mod.time.sleep = lambda _s: None
        try:
            # 4b. Selected-tower CollectBank button stays at UI_UV["panel_upg_p2"] (bottom-right) on BOTH sides,
            # while the tower click is on each player's own pitch and _deselect clicks the opponent's pitch.
            ex_l = RecordingExecutor(player_side="left")
            ex_r = RecordingExecutor(player_side="right")
            bank_plan = {"type": "collect_bank", "x": 144.0, "y": 82.0, "tower_id": 1}
            self.assertTrue(ex_l.execute_plan(bank_plan, rect))
            self.assertTrue(ex_r.execute_plan(bank_plan, rect))
            panel_btn = rect.uv_to_screen(*UI_UV["panel_upg_p2"])
            self.assertEqual(ex_l.clicks[1][:2], panel_btn)
            self.assertEqual(ex_r.clicks[1][:2], panel_btn)
            self.assertNotEqual(ex_l.clicks[0][:2], ex_r.clicks[0][:2])
            self.assertTrue(0 <= panel_btn[0] <= 800 and 0 <= panel_btn[1] <= 600)

            # 4c. Non-blocking staggered banana sweep: <=2 farms/tick, urgent_defense skip, ±34px BRF radius
            farms = [
                TrackedTower(i + 1, KIND_FARM, 80.0 + 40.0 * (i % 4), 82.0 + 70.0 * (i // 4), path1=(4 if i == 0 else 2), path2=(2 if i == 0 else 0))
                for i in range(8)
            ]
            ex_sw = RecordingExecutor(player_side="left")
            # Urgent defense tick -> skipped completely!
            self.assertFalse(ex_sw.maybe_sweep_bananas(rect, farms, now_s=10.0, interval_s=0.5, max_farms_per_tick=2, urgent_defense=True))
            self.assertEqual(len(ex_sw.moves), 0)

            # Idle tick 1 -> sweeps ONLY 2 farms (6 cursor moves), farm 0 is 4-2 BRF with ±34px reach!
            self.assertTrue(ex_sw.maybe_sweep_bananas(rect, farms, now_s=10.0, interval_s=0.5, max_farms_per_tick=2, urgent_defense=False))
            self.assertEqual(len(ex_sw.moves), 6)
            brf_left_pt = ex_sw._to_screen(rect, farms[0].x - 34.0, farms[0].y)
            brf_right_pt = ex_sw._to_screen(rect, farms[0].x + 34.0, farms[0].y - 14.0)
            self.assertEqual(ex_sw.moves[0], brf_left_pt)
            self.assertEqual(ex_sw.moves[2], brf_right_pt)

            # Next 3 idle ticks rotate cleanly through remaining 6 farms
            seen_first_moves = {ex_sw.moves[0]}
            for k in range(1, 4):
                ex_sw.clear_events()
                self.assertTrue(ex_sw.maybe_sweep_bananas(rect, farms, now_s=10.0 + k * 0.6, interval_s=0.5, max_farms_per_tick=2))
                self.assertEqual(len(ex_sw.moves), 6)
                seen_first_moves.add(ex_sw.moves[0])
            self.assertEqual(len(seen_first_moves), 4, "Staggered sweep should rotate through all 4 farm pairs")
        finally:
            executor_mod.time.sleep = orig_sleep

        # 4d. Failed execute_plan (hover_verify rejection) immediately rolls back towers, cash, & _pending
        tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.offside)
        tracker.cash = 1000.0
        oracle = load_v5_oracle_table("offside")
        plan = tracker.apply_action_optimistic(1)  # Place Dart at zone 0
        self.assertEqual(len(tracker.towers), 1)
        self.assertIsNotNone(tracker._pending)
        # While _pending is active, placements are locked out
        tmask_locked, _, _ = build_v5_live_masks(tracker, oracle)
        self.assertFalse(bool(tmask_locked[3]))

        # Simulate hover_verify rejection -> execute_plan returned False -> rollback_failed_plan
        rolled = tracker.rollback_failed_plan(plan)
        self.assertTrue(rolled)
        self.assertEqual(len(tracker.towers), 0)
        self.assertIsNone(tracker._pending)
        self.assertAlmostEqual(tracker.cash, 1000.0, places=4)
        # Immediately unlocked on the very next tick!
        tmask_open, _, _ = build_v5_live_masks(tracker, oracle)
        self.assertTrue(bool(tmask_open[3]))

    # ------------------------------------------------------------------
    # Fix 5: Opponent Tower Upgrade Estimation
    # ------------------------------------------------------------------

    def test_5_opp_tower_upgrade_estimation_and_opp_cap_mask(self) -> None:
        vision = OffsideVision(self.specs, enable_ocr=False)
        vision.set_map_profile(self.offside)
        clean_pitch = vision.ref_bgr.copy()

        # Empty clean background -> 0 false-positive opponent towers
        self.assertEqual(vision.extract_opp_towers(clean_pitch), [])

        # Helper to draw a synthetic non-track opponent tower patch at a guaranteed valid opp_tower_mask spot
        def _draw_hsv_box(img_bgr: np.ndarray, cx: int, cy: int, w: int, h: int, bgr_main, bgr_accent=None) -> None:
            x0, y0 = cx - w // 2, cy - h // 2
            x1, y1 = x0 + w, y0 + h
            img_bgr[y0:y1, x0:x1] = bgr_main
            if bgr_accent is not None:
                img_bgr[y0 : y0 + h // 2, x0 : x0 + w // 2] = bgr_accent

        # 5a. 4-2 BRF (cyan lab dome + neon green crate glow) at Farm slot (144, 82)
        p_brf = clean_pitch.copy()
        _draw_hsv_box(p_brf, 144, 82, 54, 54, bgr_main=(220, 200, 30), bgr_accent=(40, 235, 80))
        t_brf = vision.extract_opp_towers(p_brf)
        self.assertEqual(len(t_brf), 1)
        self.assertEqual((t_brf[0].kind, t_brf[0].path1, t_brf[0].path2), (KIND_FARM, 4, 2))

        # 5b. 3-0 Banana Republic (warm red roof + yellow banner)
        p_rep = clean_pitch.copy()
        _draw_hsv_box(p_rep, 144, 82, 52, 52, bgr_main=(30, 45, 220), bgr_accent=(20, 220, 235))
        t_rep = vision.extract_opp_towers(p_rep)
        self.assertEqual(len(t_rep), 1)
        self.assertEqual((t_rep[0].kind, t_rep[0].path1, t_rep[0].path2), (KIND_FARM, 3, 0))

        # 5c. Monkey Bank (marble white facade + gold trim)
        p_bank = clean_pitch.copy()
        _draw_hsv_box(p_bank, 144, 82, 48, 48, bgr_main=(235, 235, 235), bgr_accent=(20, 215, 235))
        t_bank = vision.extract_opp_towers(p_bank)
        self.assertEqual(len(t_bank), 1)
        self.assertEqual(t_bank[0].kind, KIND_FARM)
        self.assertGreaterEqual(t_bank[0].path2, 3)

        # 5d. Upgraded Dart (SMFC blue+red) + Upgraded Ace (GZ dark+yellow) -> opp_cap_mask (obs[1029]) > 0!
        p_def = clean_pitch.copy()
        # SMFC Dart (area ~ 625, bright blue + red) at (214, 82)
        _draw_hsv_box(p_def, 214, 82, 26, 26, bgr_main=(230, 80, 30), bgr_accent=(30, 30, 225))
        # GZ Ace (area ~ 1600, dark slate + hazard yellow) at (144, 214)
        _draw_hsv_box(p_def, 144, 214, 42, 42, bgr_main=(40, 40, 40), bgr_accent=(20, 225, 240))
        t_def = vision.extract_opp_towers(p_def)
        kinds_found = {(t.kind, t.path1, t.path2) for t in t_def}
        self.assertIn((KIND_DART, 2, 4), kinds_found)
        self.assertIn((KIND_ACE, 0, 4), kinds_found)

        tracker = LiveStateTracker(self.specs, practice_mode=False, map_profile=self.offside)
        obs = build_v5_live_obs(tracker, opp_towers=t_def, map_profile=self.offside)
        self.assertGreater(obs[1029], 0.0, "opp_cap_mask (obs[1029]) must reflect upgraded opponent defenses!")

    # ------------------------------------------------------------------
    # Fix 6: run_live.py default release router & 0.30s V5 cadence
    # ------------------------------------------------------------------

    def test_6_run_live_default_v5_release_and_cadence(self) -> None:
        self.assertAlmostEqual(V5_DECISION_DT, 0.30, places=6)
        self.assertAlmostEqual(DECISION_DT, 0.25, places=6)
        self.assertTrue(DEFAULT_V5_RELEASE_ROUTER.exists(), f"Missing release router: {DEFAULT_V5_RELEASE_ROUTER}")
        self.assertEqual(_default_checkpoint(arch="v5"), DEFAULT_V5_RELEASE_ROUTER)

        def _ns(**kw):
            base = dict(
                arch="auto",
                ckpt="",
                v5_ckpt="",
                v5_ensemble_json="",
                v5_router_json="",
                old_school=False,
                decision_dt=0.0,
            )
            base.update(kw)
            return argparse.Namespace(**base)

        # Default --arch auto prefers V5 release router & 0.30s cadence
        cfg_auto = resolve_live_launch_config(_ns())
        self.assertTrue(cfg_auto["use_v5"])
        self.assertEqual(Path(cfg_auto["v5_router_json"]), DEFAULT_V5_RELEASE_ROUTER)
        self.assertAlmostEqual(cfg_auto["decision_dt"], 0.30, places=6)

        # Explicit --arch v5 with missing router falls back cleanly to main_s16_search_v4.pt
        cfg_fb = resolve_live_launch_config(
            _ns(arch="v5"),
            release_router=ROOT / "logs" / "nonexistent_router.json",
            release_ckpt=DEFAULT_V5_RELEASE_CKPT,
        )
        self.assertTrue(cfg_fb["use_v5"])
        self.assertEqual(Path(cfg_fb["v5_ckpt"]), DEFAULT_V5_RELEASE_CKPT)
        self.assertAlmostEqual(cfg_fb["decision_dt"], 0.30, places=6)

        # Explicit --arch v3 stays legacy with 0.25s cadence
        cfg_v3 = resolve_live_launch_config(_ns(arch="v3"))
        self.assertFalse(cfg_v3["use_v5"])
        self.assertAlmostEqual(cfg_v3["decision_dt"], 0.25, places=6)

        # Explicit --decision-dt override is respected
        cfg_ov = resolve_live_launch_config(_ns(arch="v5", decision_dt=0.20))
        self.assertTrue(cfg_ov["use_v5"])
        self.assertAlmostEqual(cfg_ov["decision_dt"], 0.20, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
