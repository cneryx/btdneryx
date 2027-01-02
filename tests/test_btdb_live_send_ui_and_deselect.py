"""
CPU-Only Unit Test Suite for Track B1 (Non-Mirrored Send Bar UVs + Real `_deselect`) &
Track B2 Executor Interfaces (Side-Aware Ability/Farmer UVs, `place_farmer`, Farmer-Aware Banana Sweep).

Verifies:
  1. Left & Right Bloon Send Bar UVs (`get_send_ui_uvs`, `PRIVATE_SEND_UI_UV`, `PRIVATE_SEND_UI_UV_RIGHT`,
     `CAMO_MOD_UV[_RIGHT]`, `REGROW_MOD_UV[_RIGHT]`, `send_prev[_right]`, `send_next[_right]`):
       - Right side is rigidly translated left by ~-0.4336 preserving left-to-right column order
         (`send_prev < col0 < col1 < col2 < col3 < send_next < camo/regrow`).
       - Right side NEVER flips `send_prev`/`send_next` and NEVER clicks `Camo`/`Regen` when flipping pages!
       - Camo/Regen modifiers are always cleanly toggled OFF immediately after clicking the send button.
  2. Static Page 0/1/2 send-bar mapping (`resolve_send_ui_page_slot(send_idx, round_num=...)`):
       - Preserves exact fixed Page 0/1/2 slot layout across all rounds (R2, R10, R11, R13, R17, R18, R19,
         R20, R22, R24) matching live R22 BTDB1 Steam visual ground truth (`t0881_r22_0447s_round.jpg`).
  3. Real `_deselect(rect)` & Safe Tower-Panel Dismissal:
       - Targets opponent's half-pitch (`(0.80, 0.16)` on Left, `(0.20, 0.16)` on Right), strictly inside
         opponent pitch bounds, clear of lives HUD / center divider / emote bubble / Quit.
       - Never clicks `UI_UV["neutral_wall"]` for `_deselect`.
       - Tracks `self._tower_panel_open` and automatically calls `_deselect(rect)` before clicking the send
         bar (or abilities/farmer) if a tower panel was left open.
  4. Side-Aware Ability (`ability_smfc`, `ability_gz`) & `collect_bank` UVs:
       - Preserves strictly left-to-right order (`slot 0 < slot 1 < slot 2 < slot 3`) on BOTH Left & Right
         sides (4-tower & 3-tower Old School), never reversing with `1.0 - u`.
       - `collect_bank` clicks non-mirrored `UI_UV["panel_upg_p2"]` on BOTH Left & Right sides.
  5. Monkey Farmer UVs (`farmer_left`, `farmer_right`, `farmer_left_os`, `farmer_right_os`),
     `executor.place_farmer(...)` (including `dry_run`, foreground guard, hover-verify accept & reject),
     and `executor.maybe_sweep_bananas(..., farmers_xyr=...)` skipping farmer-covered farms.

Run (CPU-only):
    $env:CUDA_VISIBLE_DEVICES="-1"; $env:RAYON_NUM_THREADS="2"
    .\.venv\Scripts\python.exe -m unittest -v tests/test_btdb_live_send_ui_and_deselect.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("RAYON_NUM_THREADS", "2")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from btdb_live import executor as executor_mod
from btdb_live.benchmark_readiness import RecordingExecutor
from btdb_live.capture import ClientRect
from btdb_live.config import (
    LEFT_PITCH_UV,
    MAP_HEIGHT,
    MAP_WIDTH,
    RIGHT_PITCH_UV,
    UI_UV,
    V5_NUM_SENDS,
    load_specs,
)
from btdb_live.executor import (
    CAMO_MOD_UV,
    CAMO_MOD_UV_RIGHT,
    CANCEL_TRASH_UV,
    DESELECT_SETTLE_S,
    FARMER_SELECT_SETTLE_S,
    KEY_HOLD_S,
    KEY_POST_DELAY_S,
    PANEL_SELECT_SETTLE_S,
    PRIVATE_SEND_UI_UV,
    PRIVATE_SEND_UI_UV_RIGHT,
    REGROW_MOD_UV,
    REGROW_MOD_UV_RIGHT,
    get_ability_uv,
    get_deselect_uv,
    get_farmer_uv,
    get_send_ui_uvs,
    resolve_send_ui_page_slot,
    resolve_send_ui_spec,
)
from btdb_live.map_loader import load_map_profile
from btdb_live.state_tracker import KIND_FARM, TrackedTower


class _FakeMSS:
    """Minimal MSS grab stub returning a fixed synthetic BGRX patch."""

    def __init__(self, color_bgr: tuple[int, int, int]) -> None:
        self.color_bgr = color_bgr
        self.calls = 0

    def grab(self, mon: dict) -> np.ndarray:
        self.calls += 1
        w = int(mon["width"])
        h = int(mon["height"])
        arr = np.zeros((h, w, 4), dtype=np.uint8)
        arr[:, :, 0] = self.color_bgr[0]
        arr[:, :, 1] = self.color_bgr[1]
        arr[:, :, 2] = self.color_bgr[2]
        arr[:, :, 3] = 255
        return arr


class _SequenceMSS:
    """MSS grab stub returning a sequence of BGRX colors per grab call (clamping at the last color)."""

    def __init__(self, colors_bgr: list[tuple[int, int, int]]) -> None:
        self.colors_bgr = list(colors_bgr)
        self.calls = 0

    def grab(self, mon: dict) -> np.ndarray:
        c = self.colors_bgr[min(self.calls, len(self.colors_bgr) - 1)]
        self.calls += 1
        w = int(mon["width"])
        h = int(mon["height"])
        arr = np.zeros((h, w, 4), dtype=np.uint8)
        arr[:, :, 0] = c[0]
        arr[:, :, 1] = c[1]
        arr[:, :, 2] = c[2]
        arr[:, :, 3] = 255
        return arr


class TestBtdbLiveSendUIAndDeselect(unittest.TestCase):
    """Comprehensive CPU-only verification for Track B1 & Track B2 executor interfaces."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.specs = load_specs()
        cls.rect = ClientRect(0, 0, 0, 1600, 900, True)

    def setUp(self) -> None:
        self._orig_sleep = executor_mod.time.sleep
        executor_mod.time.sleep = lambda _s: None

    def tearDown(self) -> None:
        executor_mod.time.sleep = self._orig_sleep

    # ------------------------------------------------------------------
    # 1. Exact Left & Right Bloon Send Bar UVs (Zero Horizontal Mirroring!)
    # ------------------------------------------------------------------

    def test_1_send_bar_uvs_left_and_right_strict_left_to_right_translation(self) -> None:
        for side in ("left", "right"):
            slots, prev_uv, next_uv, camo_uv, regrow_uv = get_send_ui_uvs(side)
            self.assertEqual(len(slots), 8)
            col_u = [slots[2 * c][0] for c in range(4)]
            # Strictly left-to-right monotonic ordering on BOTH sides!
            self.assertLess(prev_uv[0], col_u[0], f"side={side}: send_prev must be LEFT of col 0")
            self.assertLess(col_u[0], col_u[1], f"side={side}: cols must increase left-to-right")
            self.assertLess(col_u[1], col_u[2], f"side={side}: cols must increase left-to-right")
            self.assertLess(col_u[2], col_u[3], f"side={side}: cols must increase left-to-right")
            self.assertLess(col_u[3], next_uv[0], f"side={side}: send_next must be RIGHT of col 3")
            self.assertLess(next_uv[0], camo_uv[0], f"side={side}: Camo must be RIGHT of send_next")
            self.assertAlmostEqual(camo_uv[0], regrow_uv[0], places=4)
            self.assertLess(camo_uv[1], regrow_uv[1], f"side={side}: Camo must be ABOVE Regen")
            for c in range(4):
                self.assertAlmostEqual(slots[2 * c][0], slots[2 * c + 1][0], places=4)
                self.assertLess(slots[2 * c][1], slots[2 * c + 1][1])

        # Verify Right side is translated left by ~-0.4336 from Left side (NOT mirrored 1.0 - u!)
        l_slots, l_prev, l_next, l_camo, l_reg = get_send_ui_uvs("left")
        r_slots, r_prev, r_next, r_camo, r_reg = get_send_ui_uvs("right")
        self.assertAlmostEqual(r_prev[0] - l_prev[0], -0.4336, delta=0.002)
        self.assertAlmostEqual(r_next[0] - l_next[0], -0.4333, delta=0.002)
        self.assertAlmostEqual(r_camo[0] - l_camo[0], -0.4303, delta=0.005)
        self.assertAlmostEqual(r_reg[0] - l_reg[0], -0.4303, delta=0.005)
        # Specifically verify Right send_prev NEVER lands near Camo (old 1.0 - 0.5797 = 0.4203 bug!)
        self.assertGreater(abs(r_prev[0] - r_camo[0]), 0.20)
        # Specifically verify Right send_next NEVER lands near Col 0 (old 1.0 - 0.7997 = 0.2003 bug!)
        self.assertGreater(abs(r_next[0] - r_slots[0][0]), 0.15)

    def test_2_right_side_page_navigation_never_hits_camo_or_reverses_columns(self) -> None:
        ex = RecordingExecutor(player_side="right")
        slots_r, prev_r, next_r, camo_r, regrow_r = get_send_ui_uvs("right")
        camo_px = self.rect.uv_to_screen(*camo_r)
        regrow_px = self.rect.uv_to_screen(*regrow_r)
        prev_px = self.rect.uv_to_screen(*prev_r)
        next_px = self.rect.uv_to_screen(*next_r)

        # Page 0 -> Page 2 (MOAB = send_idx 17 -> page 2, slot 1)
        spec_moab = self.specs.all_sends[17]
        ex.clear_events()
        self.assertTrue(ex.execute_plan({"type": "send", "send_idx": 17, "spec": spec_moab, "round_num": 18}, self.rect))
        self.assertEqual(ex._send_page, 2)
        self.assertEqual(
            ex.clicks,
            [
                (*next_px, False),
                (*next_px, False),
                (*self.rect.uv_to_screen(*slots_r[1]), False),
            ],
        )
        click_xy = [(x, y) for x, y, _ in ex.clicks]
        self.assertNotIn(camo_px, click_xy)
        self.assertNotIn(regrow_px, click_xy)

        # Page 2 -> Page 0 (GroupedReds = send_idx 0 -> page 0, slot 0): MUST click send_prev_right, NEVER Camo!
        spec_reds = self.specs.all_sends[0]
        ex.clear_events()
        self.assertTrue(ex.execute_plan({"type": "send", "send_idx": 0, "spec": spec_reds, "round_num": 22}, self.rect))
        self.assertEqual(ex._send_page, 0)
        self.assertEqual(
            ex.clicks,
            [
                (*prev_px, False),
                (*prev_px, False),
                (*self.rect.uv_to_screen(*slots_r[0]), False),
            ],
        )
        click_xy = [(x, y) for x, y, _ in ex.clicks]
        self.assertNotIn(camo_px, click_xy, "Right-side send_prev must NEVER accidentally click Camo!")
        self.assertNotIn(regrow_px, click_xy)

        # Camo + Regrow toggle symmetry on Right side (CamoRegrowRainbows = send_idx 15 -> Page 1 Slot 7)
        spec_crr = self.specs.all_sends[15]
        ex.clear_events()
        self.assertTrue(ex.execute_plan({"type": "send", "send_idx": 15, "spec": spec_crr, "round_num": 13}, self.rect))
        self.assertEqual(ex._send_page, 1)
        self.assertEqual(
            ex.clicks,
            [
                (*next_px, False),
                (*camo_px, False),
                (*regrow_px, False),
                (*self.rect.uv_to_screen(*slots_r[7]), False),
                (*camo_px, False),
                (*regrow_px, False),
            ],
        )
        # Camo & Regen each clicked an EVEN number of times (2x = ON then OFF)
        self.assertEqual(sum(1 for x, y, _ in ex.clicks if (x, y) == camo_px), 2)
        self.assertEqual(sum(1 for x, y, _ in ex.clicks if (x, y) == regrow_px), 2)

    # ------------------------------------------------------------------
    # 2. Static Page 0/1/2 Send Mapping Across All Rounds (Verified R22)
    # ------------------------------------------------------------------

    def test_3_resolve_send_ui_page_slot_static_across_rounds(self) -> None:
        # Verified on live R22 capture (`t0881_r22_0447s_round.jpg`): BTDB1 Steam keeps static
        # Page 0/1/2 positions across all rounds (no left column shifting on lock rounds).
        expected_base = {
            0: (0, 0),   # GroupedReds
            1: (0, 1),   # SpacedBlues
            2: (0, 2),   # GroupedBlues
            3: (0, 3),   # SpacedPinks
            4: (0, 4),   # GroupedGreens
            5: (0, 5),   # SpacedBlacks
            6: (0, 6),   # GroupedYellows
            7: (0, 7),   # SpacedWhites
            8: (1, 0),   # GroupedPinks
            9: (1, 1),   # SpacedLeads
            10: (1, 2),  # GroupedWhites
            11: (1, 4),  # GroupedBlacks ($150, Col 2 Top)
            12: (1, 1),  # CamoLeads -> Leads + Camo
            13: (1, 6),  # GroupedZebras ($220, Col 3 Top)
            14: (1, 7),  # RegrowRainbows -> Rainbows ($550, Col 3 Bot) + Regrow
            15: (1, 7),  # CamoRegrowRainbows -> Rainbows ($550, Col 3 Bot) + Camo + Regrow
            16: (2, 0),  # FastCooldownCeramic
            17: (2, 1),  # Moab
            18: (2, 2),  # FastCooldownMoab
            19: (2, 3),  # Bfb
            20: (2, 4),  # FastCooldownBfb
            21: (2, 5),  # Zomg
            22: (2, 6),  # FastCooldownZomg
            23: (1, 7),  # GroupedRainbows -> Rainbows ($550, Col 3 Bot, no mods)
        }
        self.assertEqual(len(expected_base), V5_NUM_SENDS)
        for rnd in (None, 2, 10, 11, 13, 17, 18, 19, 20, 22, 24):
            for idx, exp in expected_base.items():
                self.assertEqual(
                    resolve_send_ui_page_slot(idx, round_num=rnd),
                    exp,
                    f"send_idx={idx} round={rnd} should map to static {exp}",
                )
                page, slot, camo, regrow = resolve_send_ui_spec(idx, self.specs, round_num=rnd)
                self.assertEqual((page, slot), exp)
                self.assertEqual(camo, self.specs.all_sends[idx].camo)
                self.assertEqual(regrow, self.specs.all_sends[idx].regrow)

    # ------------------------------------------------------------------
    # 3. Real `_deselect(rect)` & Safe Tower-Panel Dismissal
    # ------------------------------------------------------------------

    def test_4_deselect_targets_opponent_half_pitch_and_auto_dismisses_before_send(self) -> None:
        neutral_px = self.rect.uv_to_screen(*UI_UV["neutral_wall"])

        # Left side: deselect inside RIGHT_PITCH_UV (opponent's pitch)
        du_l, dv_l = get_deselect_uv("left")
        self.assertEqual((du_l, dv_l), UI_UV["deselect_on_left"])
        self.assertTrue(RIGHT_PITCH_UV[0] < du_l < RIGHT_PITCH_UV[2])
        self.assertTrue(0.10 < dv_l < 0.35)
        ex_l = RecordingExecutor(player_side="left")
        ex_l._deselect(self.rect)
        self.assertEqual(ex_l.clicks, [(*self.rect.uv_to_screen(du_l, dv_l), False)])
        self.assertNotEqual(ex_l.clicks[0][:2], neutral_px)

        # Right side: deselect inside LEFT_PITCH_UV (opponent's pitch)
        du_r, dv_r = get_deselect_uv("right")
        self.assertEqual((du_r, dv_r), UI_UV["deselect_on_right"])
        self.assertTrue(LEFT_PITCH_UV[0] < du_r < LEFT_PITCH_UV[2])
        self.assertTrue(0.10 < dv_r < 0.35)
        ex_r = RecordingExecutor(player_side="right")
        ex_r._deselect(self.rect)
        self.assertEqual(ex_r.clicks, [(*self.rect.uv_to_screen(du_r, dv_r), False)])
        self.assertNotEqual(ex_r.clicks[0][:2], neutral_px)

        # Upgrade action ends by clicking opponent deselect spot & clears _tower_panel_open
        ex_r.clear_events()
        self.assertTrue(ex_r.execute_plan({"type": "upgrade", "x": 200.0, "y": 200.0, "path": 0}, self.rect))
        self.assertFalse(ex_r._tower_panel_open)
        self.assertEqual(ex_r.clicks[-1], (*self.rect.uv_to_screen(du_r, dv_r), False))

        # If _tower_panel_open is True before a send, execute_plan dismisses it FIRST before clicking send bar!
        ex_r._tower_panel_open = True
        ex_r.clear_events()
        spec_reds = self.specs.all_sends[0]
        self.assertTrue(ex_r.execute_plan({"type": "send", "send_idx": 0, "spec": spec_reds}, self.rect))
        self.assertFalse(ex_r._tower_panel_open)
        self.assertEqual(
            ex_r.clicks,
            [
                (*self.rect.uv_to_screen(du_r, dv_r), False),
                (*self.rect.uv_to_screen(*PRIVATE_SEND_UI_UV_RIGHT[0]), False),
            ],
        )

    # ------------------------------------------------------------------
    # 4. Side-Aware Ability (`ability_smfc`, `ability_gz`) & `collect_bank`
    # ------------------------------------------------------------------

    def test_5_side_aware_abilities_and_collect_bank_never_reverse_right_side(self) -> None:
        # 4-tower layout: strictly left-to-right on BOTH sides (0 < 1 < 2 < 3)
        for side in ("left", "right"):
            us = [get_ability_uv(s, player_side=side, old_school=False)[0] for s in range(4)]
            self.assertEqual(us, sorted(us), f"side={side}: 4-tower abilities must be left-to-right")
            self.assertEqual(len(set(us)), 4)
            if side == "right":
                self.assertGreater(us[0], 0.60)
                self.assertLess(us[3], 0.86)
            else:
                self.assertGreater(us[0], 0.18)
                self.assertLess(us[3], 0.42)

        # 3-tower Old School layout: SMFC (col 0) < Farmer (col 1) < GZ (col 2) on BOTH sides!
        for side in ("left", "right"):
            u_smfc = get_ability_uv(0, player_side=side, old_school=True, ability_name="smfc")[0]
            u_farmer = get_farmer_uv(player_side=side, old_school=True)[0]
            u_gz = get_ability_uv(2, player_side=side, old_school=True, ability_name="gz")[0]
            self.assertLess(u_smfc, u_farmer, f"side={side}: SMFC must be LEFT of Farmer")
            self.assertLess(u_farmer, u_gz, f"side={side}: Farmer must be LEFT of GZ")

        # Execute SMFC & GZ on Right side (both 4-tower and 3-tower Old School)
        ex_r4 = RecordingExecutor(player_side="right", old_school=False)
        ex_r4.execute_plan({"type": "ability_smfc", "ability_slot": 0}, self.rect)
        ex_r4.execute_plan({"type": "ability_gz", "ability_slot": 2}, self.rect)
        self.assertEqual(
            ex_r4.clicks,
            [
                (*self.rect.uv_to_screen(*UI_UV["ability_0_right"]), False),
                (*self.rect.uv_to_screen(*UI_UV["ability_2_right"]), False),
            ],
        )

        ex_r3 = RecordingExecutor(player_side="right", old_school=True)
        ex_r3.execute_plan({"type": "ability_smfc"}, self.rect)
        ex_r3.execute_plan({"type": "ability_gz"}, self.rect)
        self.assertEqual(
            ex_r3.clicks,
            [
                (*self.rect.uv_to_screen(*UI_UV["ability_smfc_os_right"]), False),
                (*self.rect.uv_to_screen(*UI_UV["ability_gz_os_right"]), False),
            ],
        )

        # collect_bank clicks UI_UV["panel_upg_p2"] (bottom-right) on BOTH Left & Right sides!
        for side in ("left", "right"):
            ex = RecordingExecutor(player_side=side)
            self.assertTrue(ex.execute_plan({"type": "collect_bank", "x": 144.0, "y": 82.0}, self.rect))
            self.assertEqual(len(ex.clicks), 3)
            self.assertEqual(ex.clicks[1], (*self.rect.uv_to_screen(*UI_UV["panel_upg_p2"]), False))
            self.assertEqual(ex.clicks[2], (*self.rect.uv_to_screen(*get_deselect_uv(side)), False))

    # ------------------------------------------------------------------
    # 5. Monkey Farmer UVs, `place_farmer(...)`, & Farmer-Aware Banana Sweep
    # ------------------------------------------------------------------

    def test_6_farmer_uvs_and_place_farmer_left_right_and_hover_verify(self) -> None:
        # 4-tower farmer sits directly under Farm (col 1) between Dart (col 0) and Ace (col 2)
        self.assertEqual(get_farmer_uv("left", old_school=False), UI_UV["farmer_left"])
        self.assertEqual(get_farmer_uv("right", old_school=False), UI_UV["farmer_right"])
        self.assertEqual(get_farmer_uv("left", num_towers=3), UI_UV["farmer_left_os"])
        self.assertEqual(get_farmer_uv("right", num_towers=3), UI_UV["farmer_right_os"])
        self.assertLess(UI_UV["ability_0"][0], UI_UV["farmer_left"][0])
        self.assertLess(UI_UV["farmer_left"][0], UI_UV["ability_2"][0])
        self.assertLess(UI_UV["ability_0_right"][0], UI_UV["farmer_right"][0])
        self.assertLess(UI_UV["farmer_right"][0], UI_UV["ability_2_right"][0])

        # Standard placement on Left and Right sides (always deselects first to uncover bottom tray)
        for side, exp_uv in (("left", UI_UV["farmer_left"]), ("right", UI_UV["farmer_right"])):
            ex = RecordingExecutor(player_side=side, old_school=False)
            ok = ex.place_farmer(self.rect, 180.0, 115.0)
            self.assertTrue(ok)
            target_px = ex._to_screen(self.rect, 180.0, 115.0)
            desel_px = self.rect.uv_to_screen(*get_deselect_uv(side))
            self.assertEqual(ex.moves, [target_px])
            self.assertEqual(
                ex.clicks,
                [
                    (*desel_px, False),
                    (*self.rect.uv_to_screen(*exp_uv), False),
                    (*target_px, False),
                    (*self.rect.uv_to_screen(*UI_UV["neutral_wall"]), True),
                    (*desel_px, False),
                ],
            )

        # dry_run or unfocused window returns False with zero clicks
        ex_dry = RecordingExecutor(player_side="right")
        ex_dry.dry_run = True
        self.assertFalse(ex_dry.place_farmer(self.rect, 180.0, 115.0))
        self.assertEqual(ex_dry.clicks, [])

        ex_bg = RecordingExecutor(player_side="right")
        bg_rect = ClientRect(0, 0, 0, 1600, 900, False)
        self.assertFalse(ex_bg.place_farmer(bg_rect, 180.0, 115.0))
        self.assertEqual(ex_bg.clicks, [])

        # Hover-verify REJECTS blocked (RED) farmer spot -> returns False, cancels with right-click + deselect, never left-clicks target!
        ex_hv = RecordingExecutor(player_side="right")
        ex_hv.hover_verify = True
        clean_bg = np.full((int(MAP_HEIGHT), int(MAP_WIDTH), 3), 120, dtype=np.uint8)
        ex_hv.set_map_context("offside", clean_bg_bgr=clean_bg, player_side="right")
        desel_r = self.rect.uv_to_screen(*get_deselect_uv("right"))
        # Bright red overlay in BGR = (20, 20, 220) -> classify_hover_ring returns "blocked"
        red_sct = _FakeMSS((20, 20, 220))
        ok_blocked = ex_hv.place_farmer(self.rect, 200.0, 200.0, cap_sct=red_sct)
        self.assertFalse(ok_blocked)
        self.assertGreater(red_sct.calls, 0)
        # Clicks: 1) pre-deselect, 2) farmer icon, 3) right-click neutral_wall, 4) green Trash Can cancel, 5) left-click deselect (NO left-click on pitch!)
        self.assertEqual(
            ex_hv.clicks,
            [
                (*desel_r, False),
                (*self.rect.uv_to_screen(*UI_UV["farmer_right"]), False),
                (*self.rect.uv_to_screen(*UI_UV["neutral_wall"]), True),
                (*self.rect.uv_to_screen(*CANCEL_TRASH_UV), False),
                (*desel_r, False),
            ],
        )

        # Hover-verify REJECTS unheld ("none") farmer even after click-and-drag fallback -> NEVER registers a ghost farmer!
        ex_hv.clear_events()
        # Same color as bg (120, 120, 120) -> classify_hover_ring returns "none" on both click pickup & drag fallback
        none_sct = _FakeMSS((120, 120, 120))
        ok_none = ex_hv.place_farmer(self.rect, 200.0, 200.0, cap_sct=none_sct)
        self.assertFalse(ok_none, "place_farmer MUST return False when hover_verify sees 'none' (no ghost farmer!)")
        self.assertGreaterEqual(none_sct.calls, 2, "Must probe both initial click-pickup and drag fallback")
        self.assertEqual(
            ex_hv.clicks,
            [
                (*desel_r, False),
                (*self.rect.uv_to_screen(*UI_UV["farmer_right"]), False),
                (*self.rect.uv_to_screen(*UI_UV["neutral_wall"]), True),
                (*self.rect.uv_to_screen(*CANCEL_TRASH_UV), False),
                (*desel_r, False),
            ],
        )

        # Hover-verify click-and-drag fallback SUCCEEDS when initial click sees "none" but drag sees "legal"!
        ex_hv.clear_events()
        drag_ok_sct = _SequenceMSS([(120, 120, 120), (60, 60, 60)])
        ok_drag = ex_hv.place_farmer(self.rect, 200.0, 200.0, cap_sct=drag_ok_sct)
        self.assertTrue(ok_drag)
        self.assertEqual(drag_ok_sct.calls, 2)

        # Hover-verify ACCEPTS legal (DARK-GRAY) farmer spot -> left-clicks target & returns True!
        ex_hv.clear_events()
        # Darkened gray overlay in BGR = (60, 60, 60) vs bg 120 -> rel_dark = -0.50 < -0.18 -> "legal"
        gray_sct = _FakeMSS((60, 60, 60))
        ok_legal = ex_hv.place_farmer(self.rect, 200.0, 200.0, cap_sct=gray_sct)
        self.assertTrue(ok_legal)
        self.assertGreater(gray_sct.calls, 0)
        target_px = ex_hv._to_screen(self.rect, 200.0, 200.0)
        self.assertEqual(ex_hv.clicks[2], (*target_px, False))

        # execute_plan also cleanly dispatches type="place_farmer"
        ex_plan = RecordingExecutor(player_side="left")
        self.assertTrue(ex_plan.execute_plan({"type": "place_farmer", "x": 144.0, "y": 115.0}, self.rect))
        self.assertEqual(ex_plan.clicks[0], (*self.rect.uv_to_screen(*get_deselect_uv("left")), False))
        self.assertEqual(ex_plan.clicks[1], (*self.rect.uv_to_screen(*UI_UV["farmer_left"]), False))

    def test_8_own_playfield_track_deselect_and_60fps_timing_floors(self) -> None:
        # 1. Verify 60 FPS frame-skip timing floors (BTDB1 Steam OpenGL/DirectInput safety: > 1 full 16.7ms frame)
        self.assertGreaterEqual(PANEL_SELECT_SETTLE_S, 0.045)
        self.assertGreaterEqual(KEY_HOLD_S, 0.018)
        self.assertGreaterEqual(KEY_POST_DELAY_S, 0.012)
        self.assertGreaterEqual(FARMER_SELECT_SETTLE_S, 0.050)
        self.assertGreaterEqual(DESELECT_SETTLE_S, 0.020)

        # 2. Verify `_deselect` clicks own-playfield `ai_paths[0]` midpoint on BOTH left and right sides!
        profile = load_map_profile("battle_sands", legacy_offside=False)
        exp_mid_x, exp_mid_y = profile.point_at_frac(0.50, lane_idx=0)
        exp_mid_x = float(np.clip(exp_mid_x, 30.0, 450.0))
        exp_mid_y = float(np.clip(exp_mid_y, 60.0, 580.0))

        for side, pitch_uv in (("left", LEFT_PITCH_UV), ("right", RIGHT_PITCH_UV)):
            ex = RecordingExecutor(player_side=side)
            ex.set_map_context(profile, player_side=side)
            self.assertIsNotNone(ex._own_deselect_xy)
            self.assertAlmostEqual(ex._own_deselect_xy[0], exp_mid_x, places=4)
            self.assertAlmostEqual(ex._own_deselect_xy[1], exp_mid_y, places=4)

            ex._tower_panel_open = True
            ex.clear_events()
            ex._deselect(self.rect)
            self.assertFalse(ex._tower_panel_open)
            expected_px = ex._to_screen(self.rect, exp_mid_x, exp_mid_y)
            self.assertEqual(ex.clicks, [(*expected_px, False)])

            # Confirm clicked screen coordinate lies strictly inside OWN half-pitch (NOT opponent's!)
            u_click = expected_px[0] / float(self.rect.width)
            v_click = expected_px[1] / float(self.rect.height)
            self.assertTrue(
                pitch_uv[0] < u_click < pitch_uv[2],
                f"side={side}: own track deselect u={u_click:.4f} outside own pitch {pitch_uv}",
            )
            self.assertTrue(
                pitch_uv[1] < v_click < pitch_uv[3],
                f"side={side}: own track deselect v={v_click:.4f} outside own pitch {pitch_uv}",
            )
            self.assertNotEqual(expected_px, self.rect.uv_to_screen(*get_deselect_uv(side)))

        # 3. Verify clamping on synthetic extreme-corner `ai_paths[0]`
        class _CornerProfile:
            slug = "synthetic_corner"
            ai_paths = [np.array([[5.0, 10.0], [10.0, 20.0]], dtype=np.float32)]

        ex_clamp = RecordingExecutor(player_side="left")
        ex_clamp.set_map_context(_CornerProfile(), player_side="left")
        self.assertEqual(ex_clamp._own_deselect_xy, (30.0, 60.0))

    def test_7_maybe_sweep_bananas_skips_farmer_covered_farms(self) -> None:
        farms = [
            TrackedTower(1, KIND_FARM, 100.0, 100.0, path1=2, path2=0),  # Covered by Farmer 1 at (120, 100, r=60)
            TrackedTower(2, KIND_FARM, 150.0, 100.0, path1=4, path2=2),  # Covered by Farmer 1 at (120, 100, r=60)
            TrackedTower(3, KIND_FARM, 400.0, 500.0, path1=2, path2=0),  # Uncovered (dist > 60)
        ]

        # 1. Partial coverage: ONLY uncovered farm #3 is swept!
        ex = RecordingExecutor(player_side="right")
        ok = ex.maybe_sweep_bananas(
            self.rect,
            farms,
            now_s=10.0,
            interval_s=0.5,
            max_farms_per_tick=3,
            farmers_xyr=[(120.0, 100.0, 60.0)],
        )
        self.assertTrue(ok)
        # 1 uncovered farm -> exactly 3 sweep points centered around (400, 500)
        self.assertEqual(len(ex.moves), 3)
        self.assertEqual(ex.moves[0], ex._to_screen(self.rect, 400.0 - 24.0, 500.0))
        self.assertEqual(ex.moves[1], ex._to_screen(self.rect, 400.0, 500.0 + 16.0))
        self.assertEqual(ex.moves[2], ex._to_screen(self.rect, 400.0 + 24.0, 500.0 - 10.0))

        # 2. Full coverage: ALL farms covered -> returns False with zero cursor moves!
        ex.clear_events()
        ok_all = ex.maybe_sweep_bananas(
            self.rect,
            farms,
            now_s=20.0,
            interval_s=0.5,
            max_farms_per_tick=3,
            farmers_xyr=[(120.0, 100.0, 60.0), (400.0, 500.0, 50.0)],
        )
        self.assertFalse(ok_all)
        self.assertEqual(ex.moves, [])

        # 3. Default farmers_xyr=None preserves exact legacy sweep behavior across all 3 farms
        ex2 = RecordingExecutor(player_side="left")
        ok_none = ex2.maybe_sweep_bananas(
            self.rect,
            farms,
            now_s=10.0,
            interval_s=0.5,
            max_farms_per_tick=3,
        )
        self.assertTrue(ok_none)
        self.assertEqual(len(ex2.moves), 9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
