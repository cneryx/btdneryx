"""
CPU-Only Unit Test Suite for Council Pre-Human-Match `btdb_live` Step-4 Polish.

Covers all 3 pre-human-match polish items strictly on CPU (`CUDA_VISIBLE_DEVICES=""`):
  1. `btdb_live/executor.py` blocking sleep budgets across every action type (`place`, `upgrade`,
     `sell`, `collect_bank`, `cycle_ace`, `toggle_target`, `ability_smfc`, `ability_gz`,
     `tower_boost`, `bloon_boost`, `spikes`, `send` w/ page flips + camo + regrow, `banana_sweep`,
     and `hover_verify` legal + worst-case blocked) against the 300ms `V5_DECISION_DT` tick budget
     (`>= 5ms` non-zero Win32 settle floor, `< 120ms` normal, `< 180ms` worst-case multi-modifier
     page-flip send).
  2. `hover_verify` / `_bg_pad` spatial, playfield-bounds, HUD-overlay, and side-aware cursor
     self-occlusion masking on both `left` and mirrored `right` playfields — verifying invariance
     to heavy HUD and cursor pixel corruption (zero false positives / false negatives).
  3. Complete 66-map `calibration/maps/*_left.png` orientation & `auto_detect_map` audit
     assertions (exact 66-map coverage, canonical left/right mirroring, HUD-corruption invariance,
     cross-map uniqueness margin, and 0 flipped track/HUD refs).

Run (CPU-only):
    $env:CUDA_VISIBLE_DEVICES=""; $env:RAYON_NUM_THREADS="4"
    .\\.venv\\Scripts\\python.exe -m unittest -v tests/test_btdb_live_step4_polish.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

# Strictly enforce CPU-only execution
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("RAYON_NUM_THREADS", "4")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from btdb_live import executor as executor_mod
from btdb_live.capture import ClientRect
from btdb_live.config import (
    CALIB_DIR,
    LEFT_PITCH_UV,
    MAP_HEIGHT,
    MAP_WIDTH,
    RIGHT_PITCH_UV,
    SendSpec,
    V5_DECISION_DT,
    load_specs,
)
from btdb_live.executor import (
    CANCEL_TRASH_UV,
    DEFAULT_CLICK_DELAY_S,
    DESELECT_SETTLE_S,
    FARMER_DRAG_HOLD_S,
    FARMER_DRAG_SETTLE_S,
    FARMER_SELECT_SETTLE_S,
    HOVER_CURSOR_MASK_H,
    HOVER_CURSOR_MASK_W,
    HOVER_FARM_PATCH_R,
    HOVER_FARM_RING_INNER_R,
    HOVER_FARM_RING_OUTER_R,
    HOVER_RING_INNER_R,
    HOVER_RING_OUTER_R,
    HOVER_VERIFY_MAX_PROBES,
    HOVER_VERIFY_SETTLE_S,
    KEY_HOLD_S,
    KEY_POST_DELAY_S,
    MIN_HOVER_MASK_PIXELS,
    MOUSE_CLICK_HOLD_S,
    MOUSE_MOVE_SETTLE_S,
    MOUSE_PRE_CLICK_SETTLE_S,
    PANEL_SELECT_SETTLE_S,
    PLACE_NO_VERIFY_SETTLE_S,
    PLACE_POST_KEY_SETTLE_S,
    PLACE_PRE_KEY_SETTLE_S,
    SEND_PAGE_FLIP_SETTLE_S,
    LiveExecutor,
    build_hover_bg_valid_mask,
    build_hover_ring_mask,
    classify_hover_ring,
)
from btdb_live.map_loader import (
    _load_masked_map_ref_bank,
    auto_detect_map,
    build_hud_free_mask,
    clear_map_ref_cache,
)
from btdb_live.state_tracker import KIND_DART, KIND_FARM, TrackedTower
from rl.map_partitions import ALL_ACTIVE_MAPS


class _DummyUser32:
    """Zero-side-effect stand-in for `user32` so real `LiveExecutor` code paths run safely in CI."""

    def GetAsyncKeyState(self, _vk: int) -> int:
        return 0

    def GetCursorPos(self, _pt_ref) -> int:
        return 0

    def MapVirtualKeyW(self, vk: int, _mode: int) -> int:
        return int(vk) & 0xFF

    def SendInput(self, n: int, _inputs, _size: int) -> int:
        return int(n)

    def SetCursorPos(self, _x: int, _y: int) -> int:
        return 1


class _FakeScreenCapture:
    """Synthetic screen grabber over a full client frame `(H, W, 4)` BGRA buffer."""

    def __init__(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        bgra = np.empty((h, w, 4), dtype=np.uint8)
        bgra[:, :, :3] = frame_bgr
        bgra[:, :, 3] = 255
        self.bgra = bgra

    def grab(self, mon: dict) -> np.ndarray:
        h, w = self.bgra.shape[:2]
        x0 = int(mon["left"])
        y0 = int(mon["top"])
        mw = int(mon["width"])
        mh = int(mon["height"])
        out = np.zeros((mh, mw, 4), dtype=np.uint8)
        out[:, :, 3] = 255
        sx0 = max(0, x0)
        sy0 = max(0, y0)
        sx1 = min(w, x0 + mw)
        sy1 = min(h, y0 + mh)
        if sx1 > sx0 and sy1 > sy0:
            out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = self.bgra[sy0:sy1, sx0:sx1]
        return out


def _render_pitch_into_client(
    pitch_canonical_bgr: np.ndarray,
    side: str,
    client_w: int = 1506,
    client_h: int = 850,
) -> np.ndarray:
    """Embed a canonical 480x640 pitch into a synthetic 16:9 client frame on `left` or `right`."""
    frame = np.full((client_h, client_w, 3), 24, dtype=np.uint8)
    u0, v0, u1, v1 = RIGHT_PITCH_UV if side == "right" else LEFT_PITCH_UV
    x0, y0 = int(round(u0 * client_w)), int(round(v0 * client_h))
    x1, y1 = int(round(u1 * client_w)), int(round(v1 * client_h))
    src = cv2.flip(pitch_canonical_bgr, 1) if side == "right" else pitch_canonical_bgr
    frame[y0:y1, x0:x1] = cv2.resize(src, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    return frame


def _paint_hover_circle(
    pitch_bgr: np.ndarray,
    cx: float,
    cy: float,
    mode: str,
    inner_r: int = 12,
    outer_r: int = 31,
) -> np.ndarray:
    """Paint BTDB1 OpenGL hover circle (`legal`=dark-gray alpha blend, `blocked`=red alpha blend)."""
    out = pitch_bgr.astype(np.float32).copy()
    h, w = out.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    d2 = (xx - cx) ** 2 + (yy - cy) ** 2
    ring = (d2 >= inner_r * inner_r) & (d2 <= outer_r * outer_r)
    if mode == "legal":
        # OpenGL translucent dark-gray preview (~45% darkening)
        out[ring] = out[ring] * 0.55
    elif mode == "blocked":
        # OpenGL translucent bright-red preview
        out[ring, 0] = out[ring, 0] * 0.45 + 10.0
        out[ring, 1] = out[ring, 1] * 0.45 + 10.0
        out[ring, 2] = np.clip(out[ring, 2] * 0.45 + 135.0, 0.0, 255.0)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _corrupt_hud_and_borders(pitch_canonical_bgr: np.ndarray, color_bgr: tuple[int, int, int]) -> np.ndarray:
    """Corrupt every HUD overlay region in canonical 480x640 coordinates with an extreme color."""
    out = pitch_canonical_bgr.copy()
    # Top lives / sandbox banner (y < 48)
    out[:48, :] = color_bgr
    # Top-right Tower Boost / Round / Pregame circles (y < 156, x >= 364)
    out[:156, 364:] = color_bgr
    # Top-left mirrored spectator widget (y < 100, x < 80)
    out[:100, :80] = color_bgr
    # Bottom-right timer capsule (y >= 560, x >= 396)
    out[560:, 396:] = color_bgr
    # Outer wall border seams
    out[:, :4] = color_bgr
    out[:, -4:] = color_bgr
    out[-8:, :] = color_bgr
    return out


class TestBtdbLiveStep4Polish(unittest.TestCase):
    """CPU-only verification of executor sleep budgets, hover_verify masking, and 66-map audit."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.specs = load_specs()
        cls.rect = ClientRect(0, 0, 0, 1506, 850, True)

    # ------------------------------------------------------------------
    # 1. Executor Blocking Sleep Budgets across ALL Action Types
    # ------------------------------------------------------------------

    def test_1_named_sleep_constants_and_all_action_sleep_budgets(self) -> None:
        # 1a. All named sleep constants preserve safe non-zero Win32 settle floors (>= 5ms)
        named_sleeps = {
            "DEFAULT_CLICK_DELAY_S": DEFAULT_CLICK_DELAY_S,
            "MOUSE_MOVE_SETTLE_S": MOUSE_MOVE_SETTLE_S,
            "MOUSE_PRE_CLICK_SETTLE_S": MOUSE_PRE_CLICK_SETTLE_S,
            "MOUSE_CLICK_HOLD_S": MOUSE_CLICK_HOLD_S,
            "KEY_HOLD_S": KEY_HOLD_S,
            "KEY_POST_DELAY_S": KEY_POST_DELAY_S,
            "PLACE_PRE_KEY_SETTLE_S": PLACE_PRE_KEY_SETTLE_S,
            "PLACE_POST_KEY_SETTLE_S": PLACE_POST_KEY_SETTLE_S,
            "PLACE_NO_VERIFY_SETTLE_S": PLACE_NO_VERIFY_SETTLE_S,
            "PANEL_SELECT_SETTLE_S": PANEL_SELECT_SETTLE_S,
            "DESELECT_SETTLE_S": DESELECT_SETTLE_S,
            "FARMER_SELECT_SETTLE_S": FARMER_SELECT_SETTLE_S,
            "FARMER_DRAG_HOLD_S": FARMER_DRAG_HOLD_S,
            "FARMER_DRAG_SETTLE_S": FARMER_DRAG_SETTLE_S,
            "SEND_PAGE_FLIP_SETTLE_S": SEND_PAGE_FLIP_SETTLE_S,
            "HOVER_VERIFY_SETTLE_S": HOVER_VERIFY_SETTLE_S,
        }
        for name, val in named_sleeps.items():
            self.assertGreaterEqual(val, 0.005, f"{name}={val}s fell below 5ms safe Win32 settle floor")
            self.assertLessEqual(val, 0.060, f"{name}={val}s is unexpectedly large")

        # 1b. Measure exact blocking sleep sum for EVERY action type via real LiveExecutor (mocked user32 & sleep)
        recorded: list[float] = []

        def _fake_sleep(s: float) -> None:
            recorded.append(float(s))

        def _measure(fn) -> tuple[float, list[float]]:
            recorded.clear()
            fn()
            return sum(recorded), list(recorded)

        with patch.object(executor_mod, "user32", _DummyUser32()), patch.object(
            executor_mod.time, "sleep", side_effect=_fake_sleep
        ):
            ex = LiveExecutor(dry_run=False, player_side="left", hover_verify=False)
            self.assertAlmostEqual(ex.click_delay_s, DEFAULT_CLICK_DELAY_S, places=6)

            # Normal single-step actions must stay well under 200ms (comfortably inside 300ms V5 cadence)
            normal_cases = [
                ("place_no_verify", lambda: ex.execute_plan({"type": "place", "kind": KIND_DART, "x": 240.0, "y": 320.0}, self.rect)),
                ("upgrade", lambda: ex.execute_plan({"type": "upgrade", "x": 240.0, "y": 320.0, "path": 0}, self.rect)),
                ("upgrade_auto_last", lambda: ex.execute_plan({"type": "upgrade", "x": 240.0, "y": 320.0, "path": 0, "auto_last": True}, self.rect)),
                ("sell", lambda: ex.execute_plan({"type": "sell", "x": 240.0, "y": 320.0}, self.rect)),
                ("collect_bank", lambda: ex.execute_plan({"type": "collect_bank", "x": 144.0, "y": 82.0}, self.rect)),
                ("cycle_ace_1tab", lambda: ex.execute_plan({"type": "cycle_ace", "x": 150.0, "y": 205.0, "tabs": 1}, self.rect)),
                ("ability_smfc", lambda: ex.execute_plan({"type": "ability_smfc", "ability_slot": 0}, self.rect)),
                ("ability_gz", lambda: ex.execute_plan({"type": "ability_gz", "ability_slot": 1}, self.rect)),
                ("tower_boost", lambda: ex.execute_plan({"type": "tower_boost"}, self.rect)),
                ("bloon_boost", lambda: ex.execute_plan({"type": "bloon_boost"}, self.rect)),
                ("spikes", lambda: ex.execute_plan({"type": "spikes", "x": 136.0, "y": 286.0}, self.rect)),
                (
                    "banana_sweep_2farms",
                    lambda: ex.maybe_sweep_bananas(
                        self.rect,
                        [
                            TrackedTower(1, KIND_FARM, 144.0, 82.0, path1=4, path2=2),
                            TrackedTower(2, KIND_FARM, 214.0, 82.0, path1=2, path2=0),
                            TrackedTower(3, KIND_FARM, 284.0, 82.0, path1=2, path2=0),
                        ],
                        now_s=100.0,
                        interval_s=0.5,
                        max_farms_per_tick=2,
                    ),
                ),
            ]
            for label, fn in normal_cases:
                total_s, calls = _measure(fn)
                self.assertGreater(len(calls), 0, f"{label} emitted zero sleeps")
                self.assertTrue(all(c >= 0.005 for c in calls), f"{label} had a sleep < 5ms: {calls}")
                self.assertLess(
                    total_s,
                    0.200,
                    f"{label} blocking sleep {total_s*1000:.1f}ms exceeded 200ms normal target",
                )

            # Multi-tab (3-key) toggles stay strictly under 230ms (comfortably inside 300ms V5_DECISION_DT)
            multi_tab_cases = [
                ("cycle_ace_3tabs", lambda: ex.execute_plan({"type": "cycle_ace", "x": 150.0, "y": 205.0, "tabs": 3}, self.rect)),
                ("toggle_target_3tabs", lambda: ex.execute_plan({"type": "toggle_target", "x": 240.0, "y": 320.0, "tabs": 3}, self.rect)),
            ]
            for label, fn in multi_tab_cases:
                total_s, calls = _measure(fn)
                self.assertGreater(len(calls), 0, f"{label} emitted zero sleeps")
                self.assertTrue(all(c >= 0.005 for c in calls), f"{label} had a sleep < 5ms: {calls}")
                self.assertLess(
                    total_s,
                    0.230,
                    f"{label} blocking sleep {total_s*1000:.1f}ms exceeded 230ms multi-tab target",
                )

            # Send actions: plain & page flips & multi-modifier worst cases
            spec_reds = self.specs.all_sends[0]    # Page 0, plain
            spec_moab = self.specs.all_sends[17]   # Page 2, plain
            spec_crr = self.specs.all_sends[15]    # Page 1, camo + regrow
            spec_synth_p2_cr = SendSpec(
                name="SynthP2CamoRegrow",
                bloon="Moab",
                camo=True,
                regrow=True,
                unlock_round=18,
                lock_round=0,
                cost=1000.0,
                eco_delta=0.0,
                count=1,
                spacing_s=0.5,
                cooldown_s=1.0,
            )

            # Same-page plain send (< 120ms)
            ex._send_page = 0
            t_s, calls = _measure(lambda: ex.execute_plan({"type": "send", "send_idx": 0, "spec": spec_reds}, self.rect))
            self.assertTrue(all(c >= 0.005 for c in calls))
            self.assertLess(t_s, 0.120, f"same-page send {t_s*1000:.1f}ms >= 120ms")

            # 2-page-flip plain send (Page 0 -> Page 2 MOAB, < 120ms)
            ex._send_page = 0
            t_s, calls = _measure(lambda: ex.execute_plan({"type": "send", "send_idx": 17, "spec": spec_moab}, self.rect))
            self.assertTrue(all(c >= 0.005 for c in calls))
            self.assertLess(t_s, 0.120, f"2-page-flip plain send {t_s*1000:.1f}ms >= 120ms")

            # Real worst-case multi-modifier page-flip send (Page 0 -> Page 1 CamoRegrowRainbows, < 180ms)
            ex._send_page = 0
            t_s, calls = _measure(lambda: ex.execute_plan({"type": "send", "send_idx": 15, "spec": spec_crr}, self.rect))
            self.assertTrue(all(c >= 0.005 for c in calls))
            self.assertLess(t_s, 0.180, f"1-page-flip camo+regrow send {t_s*1000:.1f}ms >= 180ms")

            # Hypothetical absolute worst-case (2 page flips + camo + regrow, < 180ms)
            ex._send_page = 0
            t_s, calls = _measure(lambda: ex.execute_plan({"type": "send", "send_idx": 17, "spec": spec_synth_p2_cr}, self.rect))
            self.assertTrue(all(c >= 0.005 for c in calls))
            self.assertLess(t_s, 0.180, f"2-page-flip camo+regrow send {t_s*1000:.1f}ms >= 180ms")

            # Hover-verify placement: legal on 1st probe (< 200ms) AND worst-case all-probes-blocked (< 300ms V5_DECISION_DT)
            bg = np.full((int(MAP_HEIGHT), int(MAP_WIDTH), 3), (60, 145, 70), dtype=np.uint8)
            ex_hv = LiveExecutor(dry_run=False, player_side="left", hover_verify=True)
            ex_hv.set_map_context("offside", clean_bg_bgr=bg, player_side="left")

            legal_pitch = _paint_hover_circle(bg, 240.0, 320.0, "legal")
            sct_legal = _FakeScreenCapture(_render_pitch_into_client(legal_pitch, "left"))
            t_hv_ok, calls = _measure(
                lambda: ex_hv.execute_plan({"type": "place", "kind": KIND_DART, "x": 240.0, "y": 320.0}, self.rect, cap_sct=sct_legal)
            )
            self.assertTrue(all(c >= 0.005 for c in calls))
            self.assertLess(t_hv_ok, 0.200, f"hover_verify legal place {t_hv_ok*1000:.1f}ms >= 200ms")

            blocked_pitch = np.full_like(bg, (10, 10, 210))
            sct_blk = _FakeScreenCapture(_render_pitch_into_client(blocked_pitch, "left"))
            t_hv_blk, calls = _measure(
                lambda: ex_hv.execute_plan({"type": "place", "kind": KIND_DART, "x": 240.0, "y": 320.0}, self.rect, cap_sct=sct_blk)
            )
            self.assertTrue(all(c >= 0.005 for c in calls))
            self.assertLess(
                t_hv_blk,
                V5_DECISION_DT,
                f"hover_verify worst-case blocked ({HOVER_VERIFY_MAX_PROBES} probes) {t_hv_blk*1000:.1f}ms exceeded {V5_DECISION_DT*1000:.0f}ms tick",
            )

    # ------------------------------------------------------------------
    # 2. `hover_verify` & `_bg_pad` Spatial / HUD / Cursor Masking
    # ------------------------------------------------------------------

    def test_2_hover_verify_bg_pad_masking_left_and_right_hud_invariance(self) -> None:
        r = 32
        valid_pad = build_hover_bg_valid_mask(r)
        self.assertEqual(valid_pad.shape, (int(MAP_HEIGHT) + 2 * r, int(MAP_WIDTH) + 2 * r))
        # Outer r-pixel padding must be strictly False on all 4 sides
        self.assertFalse(bool(valid_pad[:r, :].any()))
        self.assertFalse(bool(valid_pad[-r:, :].any()))
        self.assertFalse(bool(valid_pad[:, :r].any()))
        self.assertFalse(bool(valid_pad[:, -r:].any()))
        # Interior matches build_hud_free_mask exactly
        np.testing.assert_array_equal(
            valid_pad[r : r + int(MAP_HEIGHT), r : r + int(MAP_WIDTH)],
            build_hud_free_mask(int(MAP_WIDTH), int(MAP_HEIGHT)),
        )

        # Side-aware Windows cursor tail self-occlusion mask check
        ring_l = build_hover_ring_mask(r, "left")
        ring_r = build_hover_ring_mask(r, "right")
        # Down-right cursor tail (dx=+8, dy=+18) masked on left, unmasked on right
        self.assertFalse(bool(ring_l[r + 18, r + 8]))
        self.assertTrue(bool(ring_r[r + 18, r + 8]))
        # Down-left mirrored cursor tail (dx=-8, dy=+18) masked on right, unmasked on left
        self.assertFalse(bool(ring_r[r + 18, r - 8]))
        self.assertTrue(bool(ring_l[r + 18, r - 8]))
        # Center tower sprite (r < HOVER_RING_INNER_R) masked on both sides
        self.assertFalse(bool(ring_l[r, r]))
        self.assertFalse(bool(ring_r[r, r]))
        # Sanity: plenty of clean ring pixels remain (> 1400)
        self.assertGreater(int(ring_l.sum()), 1400)
        self.assertGreater(int(ring_r.sum()), 1400)
        self.assertEqual(int(ring_l.sum()), int(ring_r.sum()))

        # Empty / tiny valid mask in classify_hover_ring safely returns "none" (no NaN)
        dummy_patch = np.full((65, 65, 3), 100, dtype=np.uint8)
        empty_mask = np.zeros((65, 65), dtype=np.bool_)
        self.assertEqual(classify_hover_ring(dummy_patch, dummy_patch, empty_mask), "none")
        tiny_mask = np.zeros((65, 65), dtype=np.bool_)
        tiny_mask[:2, :2] = True
        self.assertLess(int(tiny_mask.sum()), MIN_HOVER_MASK_PIXELS)
        self.assertEqual(classify_hover_ring(dummy_patch, dummy_patch, tiny_mask), "none")

        # End-to-end `_hover_verify_and_nudge` on BOTH left and mirrored right playfields
        # under extreme HUD corruption on BOTH `clean_bg_bgr` (baked into `_bg_pad`) AND live frames!
        base_turf = np.full((int(MAP_HEIGHT), int(MAP_WIDTH), 3), (62, 148, 72), dtype=np.uint8)
        bg_with_baked_hud = _corrupt_hud_and_borders(base_turf, (0, 0, 255))  # bright RED baked HUD (like Sandbox banner)

        with patch.object(executor_mod, "user32", _DummyUser32()), patch.object(
            executor_mod.time, "sleep", side_effect=lambda _s: None
        ):
            for side in ("left", "right"):
                ex = LiveExecutor(dry_run=False, player_side=side, hover_verify=True)
                ex.set_map_context("offside", clean_bg_bgr=bg_with_baked_hud, player_side=side)
                self.assertIsNotNone(ex._bg_pad)
                # `_bg_pad` physically scrubbed of HUD & border pixels
                self.assertEqual(int(ex._bg_pad[~ex._bg_valid_pad].sum()), 0)

                # Spots adjacent to every HUD boundary:
                #   (144, 62) -> top banner edge (y<48)
                #   (74, 82)  -> top-left spectator widget (x<80, y<100)
                #   (420, 168)-> top-right boost/round circles (x>=364, y<156)
                #   (420, 552)-> bottom-right timer capsule (x>=396, y>=560)
                hud_adjacent_spots = [(144.0, 62.0), (74.0, 82.0), (420.0, 168.0), (420.0, 552.0)]

                for sx_can, sy_can in hud_adjacent_spots:
                    # A. Legal darkened ring + bright-RED HUD corruption + bright-RED cursor arrow corruption -> MUST stay LEGAL!
                    live_legal = _paint_hover_circle(base_turf, sx_can, sy_can, "legal")
                    live_legal = _corrupt_hud_and_borders(live_legal, (0, 0, 255))
                    # Paint bright-red Windows cursor arrow in screen down-right (canonical down-left when mirrored on right)
                    icx, icy = int(round(sx_can)), int(round(sy_can))
                    if side == "left":
                        live_legal[icy : icy + HOVER_CURSOR_MASK_H, icx : icx + HOVER_CURSOR_MASK_W] = (0, 0, 255)
                    else:
                        live_legal[icy : icy + HOVER_CURSOR_MASK_H, max(0, icx - HOVER_CURSOR_MASK_W) : icx + 1] = (0, 0, 255)
                    sct_l = _FakeScreenCapture(_render_pitch_into_client(live_legal, side))
                    res_l = ex._hover_verify_and_nudge(self.rect, sct_l, sx_can, sy_can, KIND_DART, max_probes=1)
                    self.assertEqual(
                        res_l,
                        (sx_can, sy_can),
                        f"False negative on side={side} spot=({sx_can},{sy_can}) under HUD+cursor corruption",
                    )

                    # B. Blocked red ring + pitch-BLACK HUD corruption + dark cursor -> MUST stay BLOCKED (returns None)!
                    live_blk = _paint_hover_circle(base_turf, sx_can, sy_can, "blocked")
                    live_blk = _corrupt_hud_and_borders(live_blk, (0, 0, 0))
                    if side == "left":
                        live_blk[icy : icy + HOVER_CURSOR_MASK_H, icx : icx + HOVER_CURSOR_MASK_W] = (0, 0, 0)
                    else:
                        live_blk[icy : icy + HOVER_CURSOR_MASK_H, max(0, icx - HOVER_CURSOR_MASK_W) : icx + 1] = (0, 0, 0)
                    sct_b = _FakeScreenCapture(_render_pitch_into_client(live_blk, side))
                    res_b = ex._hover_verify_and_nudge(self.rect, sct_b, sx_can, sy_can, KIND_DART, max_probes=1)
                    self.assertIsNone(
                        res_b,
                        f"False positive on side={side} spot=({sx_can},{sy_can}) under HUD+cursor corruption",
                    )

                # C. Fully HUD-occluded spot (426, 84) under top-right boost icon: returns fallback (426, 84) instead of false reject!
                eff_occluded = ex.build_hover_patch_mask(426.0, 84.0)
                self.assertLess(int(eff_occluded.sum()), MIN_HOVER_MASK_PIXELS)
                live_occ = _corrupt_hud_and_borders(base_turf, (0, 0, 255))
                sct_occ = _FakeScreenCapture(_render_pitch_into_client(live_occ, side))
                res_occ = ex._hover_verify_and_nudge(self.rect, sct_occ, 426.0, 84.0, KIND_FARM, max_probes=1)
                self.assertEqual(res_occ, (426.0, 84.0))

                # D. Spiral nudge finds legal neighbor (dx=+2, dy=0) when (0, 0) is blocked & caches it
                ex._nudge_cache.clear()
                # Make (240, 320) look blocked while (242, 320) looks legal via dynamic FakeSct
                class _DynamicNudgeSct:
                    def __init__(self, ex_ref: LiveExecutor, s_name: str) -> None:
                        self.ex_ref = ex_ref
                        self.s_name = s_name
                        self.target_sx, self.target_sy = ex_ref._to_screen(TestBtdbLiveStep4Polish.rect, 242.0, 320.0)
                        self.calls = 0

                    def grab(self, mon: dict) -> np.ndarray:
                        self.calls += 1
                        cx_s = mon["left"] + mon["width"] // 2
                        cy_s = mon["top"] + mon["height"] // 2
                        is_target = abs(cx_s - self.target_sx) <= 1 and abs(cy_s - self.target_sy) <= 1
                        pitch = _paint_hover_circle(base_turf, 242.0 if is_target else 240.0, 320.0, "legal" if is_target else "blocked")
                        return _FakeScreenCapture(_render_pitch_into_client(pitch, self.s_name)).grab(mon)

                dyn = _DynamicNudgeSct(ex, side)
                nudged = ex._hover_verify_and_nudge(self.rect, dyn, 240.0, 320.0, KIND_DART)
                self.assertEqual(nudged, (242.0, 320.0))
                self.assertEqual(ex._nudge_cache[("offside", KIND_DART, 240, 320)], (2.0, 0.0))
                # Second call hits cache on 1st probe!
                calls_before = dyn.calls
                nudged2 = ex._hover_verify_and_nudge(self.rect, dyn, 240.0, 320.0, KIND_DART)
                self.assertEqual(nudged2, (242.0, 320.0))
                self.assertEqual(dyn.calls - calls_before, 1)

                # E. Banana Farm (KIND_FARM) uses wider annulus r=[40..56] outside its ~60x60 brown crate:
                # painting a 60x60 warm-brown crate (R > G > B) inside an r=110 dark-gray legal circle
                # MUST classify as "legal" for KIND_FARM (whereas KIND_DART's r=[18..30] sees the crate as "blocked").
                farm_pitch = _paint_hover_circle(base_turf, 240.0, 320.0, "legal", inner_r=10, outer_r=110)
                farm_pitch[320 - 30 : 320 + 31, 240 - 30 : 240 + 31] = (45, 95, 165)  # brown wooden crate
                sct_farm = _FakeScreenCapture(_render_pitch_into_client(farm_pitch, side))
                self.assertEqual(ex._probe_hover_status(self.rect, sct_farm, 240.0, 320.0, kind=KIND_FARM), "legal")
                self.assertEqual(ex._probe_hover_status(self.rect, sct_farm, 240.0, 320.0, kind=KIND_DART), "blocked")

                # F. Rejected hover-verify placement clicks green Trash Can (`CANCEL_TRASH_UV`) to reliably drop held tower
                from btdb_live.benchmark_readiness import RecordingExecutor

                rec_ex = RecordingExecutor(player_side=side)
                rec_ex.hover_verify = True
                rec_ex.set_map_context("offside", clean_bg_bgr=base_turf, player_side=side)
                all_red = np.full_like(base_turf, (10, 10, 210))
                sct_red = _FakeScreenCapture(_render_pitch_into_client(all_red, side))
                ok_place = rec_ex.execute_plan(
                    {"type": "place", "kind": KIND_FARM, "x": 240.0, "y": 320.0},
                    self.rect,
                    cap_sct=sct_red,
                )
                self.assertFalse(ok_place)
                trash_px = (*self.rect.uv_to_screen(*CANCEL_TRASH_UV), False)
                self.assertIn(trash_px, rec_ex.clicks, "Rejected placement must click CANCEL_TRASH_UV!")

    # ------------------------------------------------------------------
    # 3. All 66 `calibration/maps/*_left.png` Orientation & Detection Audit
    # ------------------------------------------------------------------

    def test_3_all_66_calibration_map_refs_orientation_and_auto_detect_audit(self) -> None:
        maps_dir = CALIB_DIR / "maps"
        pngs = sorted(maps_dir.glob("*_left.png"))
        self.assertEqual(len(pngs), 66, f"Expected 66 *_left.png refs, found {len(pngs)}")
        slugs_on_disk = [p.stem[:-5] for p in pngs]
        self.assertEqual(slugs_on_disk, list(ALL_ACTIVE_MAPS))

        # 3a. Load all 66 refs and verify canonical dimensions (480x640), HUD orientation, and capture source breakdown
        imgs_480: dict[str, np.ndarray] = {}
        n_live_left = 0
        n_sandbox_r_flip = 0
        for p in pngs:
            slug = p.stem[:-5]
            im = cv2.imread(str(p))
            self.assertIsNotNone(im, f"Unreadable map reference: {p}")
            self.assertEqual(im.shape[:2], (int(MAP_HEIGHT), int(MAP_WIDTH)), f"Unexpected shape on {slug}: {im.shape}")
            imgs_480[slug] = im.astype(np.float32)
            # Classify capture source from top banner (y=6..28, strictly inside masked y<48 HUD region)
            mean_b, mean_g, mean_r = im[6:28, 80:360].mean(axis=(0, 1))
            if mean_r > mean_g + 45.0 and mean_r > mean_b + 45.0:
                n_sandbox_r_flip += 1
            else:
                n_live_left += 1

        self.assertEqual(n_live_left + n_sandbox_r_flip, 66)
        self.assertEqual(n_live_left, 12)
        self.assertEqual(n_sandbox_r_flip, 54)

        # 3b. Verify HUD-corner orientation is canonical (HUD_normal > HUD_flipped) on ALL 66 maps (0 flipped!)
        med_im = np.median(np.stack(list(imgs_480.values()), axis=0), axis=0)
        hud_focus = np.zeros((int(MAP_HEIGHT), int(MAP_WIDTH)), dtype=np.bool_)
        hud_focus[:156, 364:] = True   # top-right boosts/round/pregame
        hud_focus[:100, :80] = True    # top-left spectator
        hud_focus[560:, 396:] = True   # bottom-right timer
        hud_focus[560:, :84] = True    # bottom-left (playfield when canonical, timer if flipped)

        ref_hud_n = med_im[hud_focus].reshape(-1)
        ref_hud_n = (ref_hud_n - ref_hud_n.mean()) / max(float(np.linalg.norm(ref_hud_n - ref_hud_n.mean())), 1e-6)
        med_flip = cv2.flip(med_im, 1)
        ref_hud_f = med_flip[hud_focus].reshape(-1)
        ref_hud_f = (ref_hud_f - ref_hud_f.mean()) / max(float(np.linalg.norm(ref_hud_f - ref_hud_f.mean())), 1e-6)

        flipped_hud_slugs = []
        for slug, im in imgs_480.items():
            v = im[hud_focus].reshape(-1)
            v = (v - v.mean()) / max(float(np.linalg.norm(v - v.mean())), 1e-6)
            if float(v @ ref_hud_f) > float(v @ ref_hud_n):
                flipped_hud_slugs.append(slug)
        self.assertEqual(flipped_hud_slugs, [], f"Maps with flipped HUD orientation: {flipped_hud_slugs}")

        # 3c. Cross-map uniqueness check on masked ref bank (all 66 maps separable with >0.15 correlation margin)
        clear_map_ref_cache()
        bank_slugs, bank_mat = _load_masked_map_ref_bank()
        self.assertEqual(bank_slugs, list(ALL_ACTIVE_MAPS))
        sim = bank_mat @ bank_mat.T
        np.fill_diagonal(sim, -1.0)
        self.assertLess(float(sim.max()), 0.85, f"Two map refs too similar: max off-diag r={sim.max():.4f}")

        # 3d. All 66 maps pass `auto_detect_map` on BOTH left and mirrored-right sides even under neon HUD corruption
        for slug in ALL_ACTIVE_MAPS:
            ref_u8 = imgs_480[slug].astype(np.uint8)
            corrupted = _corrupt_hud_and_borders(ref_u8, (255, 0, 255))
            frame_l = _render_pitch_into_client(corrupted, "left")
            frame_r = _render_pitch_into_client(corrupted, "right")
            det_l = auto_detect_map(frame_l, side="left")
            det_r = auto_detect_map(frame_r, side="right")
            self.assertIsNotNone(det_l, f"Left auto_detect_map failed on {slug}")
            self.assertIsNotNone(det_r, f"Right auto_detect_map failed on {slug}")
            self.assertEqual(det_l[0], slug, f"Left auto_detect_map misidentified {slug} as {det_l[0]}")
            self.assertEqual(det_r[0], slug, f"Right auto_detect_map misidentified {slug} as {det_r[0]}")
            self.assertGreater(det_l[1], 0.99, f"Low left score on {slug}: {det_l[1]:.4f}")
            self.assertGreater(det_r[1], 0.99, f"Low right score on {slug}: {det_r[1]:.4f}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
