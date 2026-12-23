"""
Gate 0 Live BTDB1 v6.24 Sandbox Mode Physics Verification Harness (Offside).

Runs 4 targeted empirical physics checks strictly inside Sandbox Mode:
  1. 4-2 Juggernaut: Real damage, 2x pop-count HUD bug (1 Red / 1 Lead / 1 Ceramic, n=3),
     reload cooldown, ball speed, and max travel distance / lifespan.
  2. Off-pitch Monkey Ace (1-3 ODS at (254, 520) on O Path): Whether the plane still fires
     radial darts inward onto the pitch while outside y > 640 (and whether darts hit bloons).
  3. Ground Zero (0-4 Ace) vs 1 MOAB Soak: Whether 1 GZ (400 dmg) pops only the MOAB shell
     (leaving 4 Ceramics alive) or cascades leftover damage into children.
  4. 0-0 Dart Monkey vs 1 MOAB Targeting Range Threshold: Exact pixel distance R_moab where
     a 0-0 Dart (base_range = 129.0 px) begins targeting a MOAB (plus Red baseline control).

Safety:
  - STRICTLY Sandbox Mode ONLY (`_is_sandbox_ingame()` checked before every click).
  - Global F9 or top-left corner (x <= 8, y <= 8) kill switch active throughout.
  - Pure OS screen capture (mss) + Win32 SendInput. Never clicks Arena/Quit.
  - Always clears bloons and towers cleanly on exit.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2
import numpy as np

from btdb_live.capture import ClientRect, WindowCapture
from btdb_live.config import MAP_HEIGHT, MAP_WIDTH, PROJECT_ROOT, RIGHT_PITCH_UV, load_specs
from btdb_live.executor import KillSwitchTriggered, LiveExecutor
from scripts.calibrate_sandbox_maps import _is_sandbox_ingame, crop_right_pitch_flipped, rp_canonical_to_screen
from scripts.sandbox_verify_spots import (
    SB_BLOON_UV,
    SB_CTRL_UV,
    SB_PANEL_BOX_UV,
    SB_PANEL_CLICK_UV,
    SB_TOWER_UV,
    SandboxPanelReader,
    SandboxSpotVerifier,
    SpotCandidate,
    verify_offside_sandbox_screen,
)

OUT_DIR = PROJECT_ROOT / "logs" / "gate0_sandbox"


class Gate0Verifier(SandboxSpotVerifier):
    """Exact-placement Sandbox verifier supporting 0-0 Dart, 4-2 Jugg, 1-3 Ace, and 0-4/1-4 GZ."""

    EXPECTED_SELL = {
        ("dart", 0, 0): 160,
        ("dart", 0, 3): 788,
        ("dart", 4, 2): 2528,
        ("ace", 1, 3): 4160,
        ("ace", 0, 4): 17360,
        ("ace", 1, 4): 17760,
    }

    def _hover_verify_spot(self, rect: ClientRect, cx: float, cy: float) -> Tuple[float, float]:
        sx, sy = rp_canonical_to_screen(rect, cx, cy)
        self.executor._move(sx, sy)
        time.sleep(0.08)
        return cx, cy

    def place_and_upgrade_verified(
        self, spot: SpotCandidate
    ) -> Tuple[Tuple[float, float], ClientRect, Optional[int], Tuple[int, int]]:
        """Place tower at exact canonical spot, upgrade, and verify Sell price + green pips."""
        px, py = spot.x, spot.y
        exp_sell = self.EXPECTED_SELL.get((spot.tower_key, spot.path1, spot.path2))
        rc: Optional[ClientRect] = None

        for attempt in range(3):
            if attempt > 0:
                print(f"  [RETRY] Re-placing {spot.spot_id} (attempt {attempt + 1}/3)...", flush=True)
                self.clear_field()
                time.sleep(0.18)
            rc = self._ensure_towers_page1()
            self._cancel_held_and_deselect(rc)
            time.sleep(0.06)
            self._click_uv(rc, SB_TOWER_UV[spot.tower_key], settle_s=0.20)
            px, py = self._hover_verify_spot(rc, spot.x, spot.y)
            self._click_canonical(rc, px, py, settle_s=0.18)
            self._cancel_held_and_deselect(rc)

            selected = False
            fr = None
            for _ in range(4):
                self._click_canonical(rc, px, py, settle_s=0.16)
                fr, rc = self._grab_verified_sandbox()
                if self.reader.is_tower_selected(fr):
                    selected = True
                    break
                time.sleep(0.08)
            if not selected or fr is None:
                continue

            for _ in range(spot.path1):
                self._click_uv(rc, SB_PANEL_CLICK_UV["upg_p1"], settle_s=0.14)
            for _ in range(spot.path2):
                self._click_uv(rc, SB_PANEL_CLICK_UV["upg_p2"], settle_s=0.14)
            time.sleep(0.18)
            fr, rc = self._grab_verified_sandbox()
            got_sell = self.reader.read_sell_price(fr)
            p1_got = self.reader.count_green_pips(fr, 0)
            p2_got = self.reader.count_green_pips(fr, 1)

            if (exp_sell is None or got_sell == exp_sell) and p1_got == spot.path1 and p2_got == spot.path2:
                return (px, py), rc, got_sell, (p1_got, p2_got)

            # Top up any missed upgrade click without overshooting
            if p1_got < spot.path1 or p2_got < spot.path2:
                for _ in range(max(0, spot.path1 - p1_got)):
                    self._click_uv(rc, SB_PANEL_CLICK_UV["upg_p1"], settle_s=0.16)
                for _ in range(max(0, spot.path2 - p2_got)):
                    self._click_uv(rc, SB_PANEL_CLICK_UV["upg_p2"], settle_s=0.16)
                time.sleep(0.18)
                fr, rc = self._grab_verified_sandbox()
                got_sell = self.reader.read_sell_price(fr)
                p1_got = self.reader.count_green_pips(fr, 0)
                p2_got = self.reader.count_green_pips(fr, 1)
                if (exp_sell is None or got_sell == exp_sell) and p1_got == spot.path1 and p2_got == spot.path2:
                    return (px, py), rc, got_sell, (p1_got, p2_got)

            print(
                f"  [UPG-MISMATCH] {spot.spot_id}: sell=${got_sell} (exp ${exp_sell}), pips=({p1_got},{p2_got})",
                flush=True,
            )

        raise RuntimeError(f"Failed to place & verify {spot.spot_id} ({spot.tower_key} {spot.path1}-{spot.path2})")

    def read_pops_majority(self, px: float, py: float, n: int = 3) -> Tuple[Optional[int], str, float, np.ndarray]:
        fr, rc = self.ensure_selected(self._grab_verified_sandbox()[1], px, py)
        readings: List[Tuple[Optional[int], str, float, np.ndarray]] = []
        for _ in range(n):
            f_i, _ = self._grab_verified_sandbox()
            val, raw, conf = self.reader.read_pops(f_i)
            readings.append((val, raw, conf, f_i))
            time.sleep(0.06)
        valid = [r for r in readings if r[0] is not None]
        if not valid:
            return None, "", 0.0, readings[-1][3]
        max_p = max(r[0] for r in valid if r[0] is not None)
        best = max((r for r in valid if r[0] == max_p), key=lambda z: z[2])
        return best[0], best[1], best[2], best[3]


def compute_padded_roi(
    rect: ClientRect, pad_l: int, pad_r: int, pad_t: int, pad_b: int
) -> Tuple[dict, Tuple[int, int]]:
    """Compute mss monitor dict for padded right pitch (unflipped), resized to exact 1px = 1 canonical unit."""
    u0, v0, u1, v1 = RIGHT_PITCH_UV
    pw = (u1 - u0) * rect.width
    ph = (v1 - v0) * rect.height
    sx = pw / MAP_WIDTH
    sy = ph / MAP_HEIGHT
    work_w = int(MAP_WIDTH) + pad_l + pad_r
    work_h = int(MAP_HEIGHT) + pad_t + pad_b

    left = rect.left + int(round(u0 * rect.width - pad_l * sx))
    top = rect.top + int(round(v0 * rect.height - pad_t * sy))
    width = int(round(work_w * sx))
    height = int(round(work_h * sy))
    return {"left": left, "top": top, "width": width, "height": height}, (work_w, work_h)


def grab_canonical_padded(
    cap: WindowCapture, mon: dict, work_wh: Tuple[int, int], flip_x: bool = True
) -> np.ndarray:
    """Grab ROI and resize to exact canonical 1:1 scale. If flip_x=True, mirrors X into canonical left-pitch coords."""
    raw = cap._sct.grab(mon)
    bgr = np.asarray(raw, dtype=np.uint8)[:, :, :3]
    resized = cv2.resize(bgr, work_wh, interpolation=cv2.INTER_AREA)
    return cv2.flip(resized, 1) if flip_x else resized


def save_inspector_crop(reader: SandboxPanelReader, frame_bgr: np.ndarray, path: Path) -> str:
    insp = reader.crop_uv(frame_bgr, SB_PANEL_BOX_UV["inspector_left"])
    cv2.imwrite(str(path), insp)
    return str(path)


# =============================================================================
# CHECK 1: 4-2 Juggernaut Real Damage, 2x HUD Bug, Reload & Ball Speed
# =============================================================================

def run_check1_juggernaut(
    cap: WindowCapture, verifier: Gate0Verifier, reader: SandboxPanelReader
) -> Dict[str, object]:
    print("\n" + "=" * 72, flush=True)
    print("[CHECK 1] 4-2 Juggernaut: Real Damage, 2x Pop Bug, Reload & Ball Speed", flush=True)
    print("=" * 72, flush=True)
    out: Dict[str, object] = {}

    verifier.clear_field()
    time.sleep(0.20)
    _, rc = verifier._grab_verified_sandbox()
    # Canonical 480x640 pitch ROI with small margins (pad_l=20, pad_r=20, pad_t=20, pad_b=20)
    pad_l, pad_r, pad_t, pad_b = 20, 20, 20, 20
    mon, work_wh = compute_padded_roi(rc, pad_l, pad_r, pad_t, pad_b)
    bg_empty = np.median(
        np.stack([grab_canonical_padded(cap, mon, work_wh, flip_x=True) for _ in range(6)], axis=0), axis=0
    ).astype(np.uint8)

    spot = SpotCandidate("dart_jugg", "gate0_jugg", "Jugg (336,454)", 336.0, 454.0, "dart", 4, 2, False)
    (px, py), rc, sell_val, pips = verifier.place_and_upgrade_verified(spot)
    tgt_lbl = verifier.set_target_mode(px, py, "first", tower_key="dart")
    fr, rc = verifier.ensure_selected(rc, px, py)
    panel_crop = OUT_DIR / "check1_jugg_panel.png"
    cv2.imwrite(str(panel_crop), reader.crop_uv(fr, SB_PANEL_BOX_UV["panel_full"]))
    print(f"[CHECK 1] Placed 4-2 Jugg at ({px:.1f},{py:.1f}) | Sell=${sell_val} | pips={pips} | tgt={tgt_lbl!r}", flush=True)

    # Capture background WITH the Juggernaut tower placed (deselected or selected, pitch is unobstructed)
    bg_with_jugg = np.median(
        np.stack([grab_canonical_padded(cap, mon, work_wh, flip_x=True) for _ in range(6)], axis=0), axis=0
    ).astype(np.uint8)

    rc = verifier._ensure_tab("bloons")
    verifier.ensure_selected(rc, px, py)

    # --- Check 1a: Single Red (n=3), Single Lead (n=3), Single Ceramic (n=3) ---
    check1a: Dict[str, List[Dict[str, object]]] = {"red": [], "lead": [], "ceramic": []}

    # Helper to run single-bloon trial and optionally record high-FPS video around impact
    def run_single_bloon(
        bloon_key: str, rep: int, wait_max_s: float, record_fps: bool = False, record_dur_s: float = 4.5
    ) -> Tuple[Dict[str, object], Optional[List[np.ndarray]], Optional[List[float]]]:
        verifier._click_uv(rc, SB_CTRL_UV["clear_bloons"], settle_s=0.15)
        verifier.ensure_selected(rc, px, py)
        p_before, raw_b, conf_b, _ = verifier.read_pops_majority(px, py, n=2)
        if p_before is None:
            p_before = 0

        verifier._click_uv(rc, SB_BLOON_UV[bloon_key], settle_s=0.0)
        t_send = time.perf_counter()

        rec_frames: Optional[List[np.ndarray]] = [] if record_fps else None
        rec_ts: Optional[List[float]] = [] if record_fps else None

        if record_fps:
            # Record high-FPS frames for record_dur_s, then poll until pops settle
            while True:
                verifier.executor._guard()
                dt = time.perf_counter() - t_send
                if dt >= record_dur_s:
                    break
                rec_frames.append(grab_canonical_padded(cap, mon, work_wh, flip_x=True))
                rec_ts.append(dt)

        # Wait until pops increment and stay stable for >= 1.4s (or wait_max_s)
        last_p = p_before
        stable_t = time.perf_counter()
        popped_ever = False
        while (time.perf_counter() - t_send) < wait_max_s:
            verifier.executor._guard()
            fr_now, _ = verifier.ensure_selected(rc, px, py)
            cur_p, _, _ = reader.read_pops(fr_now)
            if cur_p is not None and cur_p != last_p:
                if cur_p > p_before:
                    popped_ever = True
                last_p = cur_p
                stable_t = time.perf_counter()
            if popped_ever and (time.perf_counter() - stable_t) >= 1.5:
                break
            time.sleep(0.18)

        p_after, raw_a, conf_a, final_fr = verifier.read_pops_majority(px, py, n=3)
        delta = (p_after - p_before) if (p_after is not None and p_before is not None) else None
        crop_p = OUT_DIR / f"check1a_{bloon_key}_r{rep}.png"
        save_inspector_crop(reader, final_fr, crop_p)
        print(
            f"  [1a-{bloon_key.upper():7s} r{rep}] before={p_before} after={p_after} delta={delta} "
            f"(raw={raw_a!r}, conf={conf_a:.2f})",
            flush=True,
        )
        entry = {
            "repeat": rep,
            "pops_before": p_before,
            "pops_after": p_after,
            "delta_pops": delta,
            "raw_ocr_after": raw_a,
            "conf_after": round(conf_a, 3),
            "crop": str(crop_p),
        }
        return entry, rec_frames, rec_ts

    # Red (n=3) — r0 starts on fresh Pops=0!
    for rep in range(3):
        entry, _, _ = run_single_bloon("red", rep, wait_max_s=8.0, record_fps=False)
        check1a["red"].append(entry)

    # Lead (n=3) — record r0 at high FPS to visually see Lead -> 2 Black / pop cascade!
    lead_r0_frames: List[np.ndarray] = []
    lead_r0_ts: List[float] = []
    for rep in range(3):
        entry, frs, tss = run_single_bloon("lead", rep, wait_max_s=10.0, record_fps=(rep == 0), record_dur_s=5.5)
        check1a["lead"].append(entry)
        if rep == 0 and frs is not None and tss is not None:
            lead_r0_frames, lead_r0_ts = frs, tss

    # Ceramic (n=3) — record r0 at high FPS to visually inspect Hit 1 (cracked Ceramic) & Hit 2 (2 Rainbows?)!
    ceram_r0_frames: List[np.ndarray] = []
    ceram_r0_ts: List[float] = []
    for rep in range(3):
        entry, frs, tss = run_single_bloon("ceramic", rep, wait_max_s=9.0, record_fps=(rep == 0), record_dur_s=4.5)
        check1a["ceramic"].append(entry)
        if rep == 0 and frs is not None and tss is not None:
            ceram_r0_frames, ceram_r0_ts = frs, tss

    # Save Check 1a Lead & Ceramic high-FPS caches for offline frame inspection + proof strips
    if lead_r0_frames:
        np.savez_compressed(
            str(OUT_DIR / "_cache_check1a_lead.npz"),
            bg=bg_with_jugg,
            frames=np.stack(lead_r0_frames, axis=0),
            ts=np.array(lead_r0_ts, dtype=np.float64),
        )
    if ceram_r0_frames:
        np.savez_compressed(
            str(OUT_DIR / "_cache_check1a_ceramic.npz"),
            bg=bg_with_jugg,
            frames=np.stack(ceram_r0_frames, axis=0),
            ts=np.array(ceram_r0_ts, dtype=np.float64),
        )

    # --- Check 1b: Reload Cooldown, Ball Speed & Max Travel Distance / Lifespan ---
    print("[CHECK 1b] Capturing 10 spaced Leads for Juggernaut cooldown & ball speed...", flush=True)
    verifier._click_uv(rc, SB_CTRL_UV["clear_bloons"], settle_s=0.18)
    verifier.ensure_selected(rc, px, py)

    # Send 10 Leads spaced 0.42s apart (~4.2s stream) while recording continuous ~50fps!
    # Start sending Leads, wait 2.2s until first Lead nears Jugg range, keep sending remaining Leads while capturing!
    kin_frames: List[np.ndarray] = []
    kin_ts: List[float] = []
    t_kin0 = time.perf_counter()
    n_leads = 12
    lead_interval = 0.42
    leads_sent = 0
    # Pre-send first 4 leads so first Lead is already approaching when we start recording
    for _ in range(4):
        verifier._click_uv(rc, SB_BLOON_UV["lead"], settle_s=0.0)
        leads_sent += 1
        time.sleep(lead_interval)
    # Wait ~0.8s so Lead #1 is ~2.5s in (just entering Jugg range!), then record 5.5s while sending 8 more Leads
    t_rec0 = time.perf_counter()
    next_send_t = t_rec0 + 0.10
    while True:
        verifier.executor._guard()
        now = time.perf_counter()
        if now - t_rec0 >= 5.5:
            break
        if leads_sent < n_leads and now >= next_send_t:
            verifier._click_uv(rc, SB_BLOON_UV["lead"], settle_s=0.0)
            leads_sent += 1
            next_send_t = now + lead_interval
        kin_frames.append(grab_canonical_padded(cap, mon, work_wh, flip_x=True))
        kin_ts.append(now - t_rec0)

    fps_1b = len(kin_frames) / max(kin_ts[-1] - kin_ts[0], 1e-6)
    print(f"[CHECK 1b] Captured {len(kin_frames)} frames in {kin_ts[-1]:.2f}s ({fps_1b:.1f} fps)", flush=True)
    np.savez_compressed(
        str(OUT_DIR / "_cache_check1b_jugg_kinematics.npz"),
        bg=bg_with_jugg,
        frames=np.stack(kin_frames, axis=0),
        ts=np.array(kin_ts, dtype=np.float64),
        tower_xy=np.array([px, py], dtype=np.float64),
        pad=np.array([pad_l, pad_r, pad_t, pad_b], dtype=np.int32),
    )

    # Bonus Check 1b-long: Place 4-2 Jugg at bottom-left (70, 560) aiming UP-RIGHT across 650px open diagonal
    # toward Leads on seg 16 (157, 487) -> guarantees we see open-air ball disappearance distance/lifetime!
    print("[CHECK 1b-long] Measuring open-air Juggernaut ball lifespan from (80, 580)...", flush=True)
    verifier.clear_field()
    spot_long = SpotCandidate("dart_jugg", "gate0_jugg_long", "Jugg Long (80,580)", 80.0, 580.0, "dart", 4, 2, False)
    (lpx, lpy), rc, lsell, lpips = verifier.place_and_upgrade_verified(spot_long)
    verifier.set_target_mode(lpx, lpy, "first", tower_key="dart")
    bg_long = np.median(
        np.stack([grab_canonical_padded(cap, mon, work_wh, flip_x=True) for _ in range(5)], axis=0), axis=0
    ).astype(np.uint8)
    rc = verifier._ensure_tab("bloons")
    # Send 3 Ceramics (fast 2.5x = 237 px/s -> reach seg 16 around (157,487) at frac=0.79 -> ~4.6s!)
    # Wait: Ceramic at 237 px/s reaches frac=0.79 (1095px) in 4.62s! Let's send 3 Ceramics 0.35s apart, wait 3.5s, capture 3.5s!
    for _ in range(3):
        verifier._click_uv(rc, SB_BLOON_UV["ceramic"], settle_s=0.0)
        time.sleep(0.35)
    time.sleep(2.6)
    long_frames: List[np.ndarray] = []
    long_ts: List[float] = []
    t_l0 = time.perf_counter()
    while True:
        verifier.executor._guard()
        now = time.perf_counter()
        if now - t_l0 >= 3.5:
            break
        long_frames.append(grab_canonical_padded(cap, mon, work_wh, flip_x=True))
        long_ts.append(now - t_l0)
    print(f"[CHECK 1b-long] Captured {len(long_frames)} frames in {long_ts[-1]:.2f}s", flush=True)
    np.savez_compressed(
        str(OUT_DIR / "_cache_check1b_jugg_long.npz"),
        bg=bg_long,
        frames=np.stack(long_frames, axis=0),
        ts=np.array(long_ts, dtype=np.float64),
        tower_xy=np.array([lpx, lpy], dtype=np.float64),
        pad=np.array([pad_l, pad_r, pad_t, pad_b], dtype=np.int32),
    )

    verifier.clear_field()

    out["tower"] = {"xy": [px, py], "sell": sell_val, "pips": list(pips), "target": tgt_lbl, "panel_crop": str(panel_crop)}
    out["check1a"] = check1a
    out["check1b_fps"] = round(fps_1b, 1)
    return out


# =============================================================================
# CHECK 2: Off-Pitch Monkey Ace Inward Firing
# =============================================================================

def run_check2_offpitch_ace(
    cap: WindowCapture, verifier: Gate0Verifier, reader: SandboxPanelReader
) -> Dict[str, object]:
    print("\n" + "=" * 72, flush=True)
    print("[CHECK 2] Off-Pitch 1-3 ODS Monkey Ace at (254, 520) on O Path", flush=True)
    print("=" * 72, flush=True)

    verifier.clear_field()
    time.sleep(0.20)
    _, rc = verifier._grab_verified_sandbox()
    # Extended bottom margin PAD_B=130 so we see plane flying all the way down to y_canon=770 (130px past y=640)!
    pad_l, pad_r, pad_t, pad_b = 60, 60, 12, 130
    mon, work_wh = compute_padded_roi(rc, pad_l, pad_r, pad_t, pad_b)

    spot = SpotCandidate("ace_ods", "gate0_ace_offpitch", "Ace OffPitch (254,520)", 254.0, 520.0, "ace", 1, 3, False)
    (px, py), rc, sell_val, pips = verifier.place_and_upgrade_verified(spot)
    path_lbl = verifier.set_target_mode(px, py, "circle", tower_key="ace")
    fr, rc = verifier.ensure_selected(rc, px, py)
    panel_crop = OUT_DIR / "check2_ace_panel.png"
    cv2.imwrite(str(panel_crop), reader.crop_uv(fr, SB_PANEL_BOX_UV["panel_full"]))
    print(f"[CHECK 2] Placed 1-3 Ace at ({px:.1f},{py:.1f}) | Sell=${sell_val} | pips={pips} | path={path_lbl!r}", flush=True)

    # Deselect Ace so bottom brick wall below y=640 is 100% unobstructed, capture clean bg with Ace pad!
    rc = verifier._ensure_tab("bloons")
    verifier._click_uv(rc, SB_CTRL_UV["neutral_wall"], settle_s=0.20)
    bg_with_pad = np.median(
        np.stack([grab_canonical_padded(cap, mon, work_wh, flip_x=True) for _ in range(6)], axis=0), axis=0
    ).astype(np.uint8)

    # Send 1 slow ZOMG (launches plane & keeps it firing for entire orbit) + 4 spaced Ceramics (so lower W has bloons!)
    verifier._click_uv(rc, SB_BLOON_UV["zomg"], settle_s=0.05)
    for _ in range(4):
        verifier._click_uv(rc, SB_BLOON_UV["ceramic"], settle_s=0.05)
        time.sleep(0.18)
    verifier._click_uv(rc, SB_CTRL_UV["neutral_wall"], settle_s=0.05)

    # Capture 7.8s at ~50fps (>1 full 6.66s O-Path orbit, guaranteed to cover entire y > 640 off-pitch arc!)
    frames: List[np.ndarray] = []
    ts: List[float] = []
    t0 = time.perf_counter()
    while True:
        verifier.executor._guard()
        now = time.perf_counter()
        if now - t0 >= 7.8:
            break
        frames.append(grab_canonical_padded(cap, mon, work_wh, flip_x=True))
        ts.append(now - t0)

    fps = len(frames) / max(ts[-1] - ts[0], 1e-6)
    print(f"[CHECK 2] Captured {len(frames)} frames in {ts[-1]:.2f}s ({fps:.1f} fps)", flush=True)
    np.savez_compressed(
        str(OUT_DIR / "_cache_check2_offpitch_ace.npz"),
        bg=bg_with_pad,
        frames=np.stack(frames, axis=0),
        ts=np.array(ts, dtype=np.float64),
        tower_xy=np.array([px, py], dtype=np.float64),
        pad=np.array([pad_l, pad_r, pad_t, pad_b], dtype=np.int32),
    )

    verifier.clear_field()
    return {
        "tower": {"xy": [px, py], "sell": sell_val, "pips": list(pips), "path": path_lbl, "panel_crop": str(panel_crop)},
        "n_frames": len(frames),
        "duration_s": round(ts[-1], 2),
        "fps": round(fps, 1),
    }


# =============================================================================
# CHECK 3: Ground Zero (0-4 Ace) vs 1 MOAB Soak
# =============================================================================

def run_check3_locate_gz(
    cap: WindowCapture, verifier: Gate0Verifier, reader: SandboxPanelReader
) -> Dict[str, object]:
    print("\n" + "=" * 72, flush=True)
    print("[CHECK 3-LOCATE] Placing 0-4 Ground Zero Ace to capture exact GZ ability icon UV", flush=True)
    print("=" * 72, flush=True)

    verifier.clear_field()
    spot = SpotCandidate("ace_gz", "gate0_gz_loc", "GZ (60,100)", 60.0, 100.0, "ace", 0, 4, False)
    (px, py), rc, sell_val, pips = verifier.place_and_upgrade_verified(spot)
    rc = verifier._ensure_tab("bloons")
    fr_sel, rc = verifier.ensure_selected(rc, px, py)
    p_sel = OUT_DIR / "check3_gz_ui_selected.png"
    cv2.imwrite(str(p_sel), fr_sel)

    # Also capture deselected view to see where ability bar sits when tower is deselected!
    verifier._click_uv(rc, SB_CTRL_UV["neutral_wall"], settle_s=0.20)
    fr_desel, _ = verifier._grab_verified_sandbox()
    p_desel = OUT_DIR / "check3_gz_ui_deselected.png"
    cv2.imwrite(str(p_desel), fr_desel)

    # Draw a fine UV grid on the deselected screenshot so we can read exact (u, v) to 0.005!
    vis = fr_desel.copy()
    h, w = vis.shape[:2]
    for u_i in range(1, 20):
        u = u_i * 0.05
        x = int(round(u * w))
        cv2.line(vis, (x, 0), (x, h), (180, 180, 0), 1)
        cv2.putText(vis, f"{u:.2f}", (x + 2, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    for v_i in range(1, 20):
        v = v_i * 0.05
        y = int(round(v * h))
        cv2.line(vis, (0, y), (w, y), (180, 180, 0), 1)
        cv2.putText(vis, f"{v:.2f}", (6, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    p_grid = OUT_DIR / "check3_gz_ui_grid.png"
    cv2.imwrite(str(p_grid), vis)

    print(f"[CHECK 3-LOCATE] 0-4 GZ Sell=${sell_val}, pips={pips} | Saved {p_sel}, {p_desel}, {p_grid}", flush=True)
    verifier.clear_field()
    return {"sell": sell_val, "pips": list(pips), "ui_selected": str(p_sel), "ui_deselected": str(p_desel), "ui_grid": str(p_grid)}


def run_check3_gz_moab(
    cap: WindowCapture,
    verifier: Gate0Verifier,
    reader: SandboxPanelReader,
    gz_uv: Tuple[float, float],
    repeats: int = 2,
) -> Dict[str, object]:
    print("\n" + "=" * 72, flush=True)
    print(f"[CHECK 3] Ground Zero (0-4 Ace) vs 1 MOAB Soak (gz_uv={gz_uv}, n={repeats})", flush=True)
    print("=" * 72, flush=True)

    verifier.clear_field()
    time.sleep(0.20)
    _, rc = verifier._grab_verified_sandbox()
    pad_l, pad_r, pad_t, pad_b = 12, 12, 12, 12
    mon, work_wh = compute_padded_roi(rc, pad_l, pad_r, pad_t, pad_b)

    spot = SpotCandidate("ace_gz", "gate0_gz", "GZ (60,100)", 60.0, 100.0, "ace", 0, 4, False)
    (px, py), rc, sell_val, pips = verifier.place_and_upgrade_verified(spot)
    # Use 8 Path or O Path at (60, 100) so Ace stays far top-left away from early MOAB on right!
    path_lbl = verifier.set_target_mode(px, py, "fig8", tower_key="ace")
    fr, rc = verifier.ensure_selected(rc, px, py)
    panel_crop = OUT_DIR / "check3_gz_panel.png"
    cv2.imwrite(str(panel_crop), reader.crop_uv(fr, SB_PANEL_BOX_UV["panel_full"]))
    print(f"[CHECK 3] Placed 0-4 GZ at ({px:.1f},{py:.1f}) | Sell=${sell_val} | pips={pips} | path={path_lbl!r}", flush=True)

    rc = verifier._ensure_tab("bloons")
    trials = []
    for rep in range(repeats):
        verifier._click_uv(rc, SB_CTRL_UV["clear_bloons"], settle_s=0.18)
        verifier._click_uv(rc, SB_CTRL_UV["reset_cooldowns"], settle_s=0.18)
        verifier.ensure_selected(rc, px, py)
        p_before, raw_b, conf_b, _ = verifier.read_pops_majority(px, py, n=2)
        if p_before is None:
            p_before = 0

        # Send 1 single MOAB on Bloons tab, then immediately switch to Towers tab where the GZ ability dock lives!
        rc = verifier._ensure_tab("bloons")
        verifier._click_uv(rc, SB_BLOON_UV["moab"], settle_s=0.05)
        t_send = time.perf_counter()
        rc = verifier._ensure_tab("towers")
        # Wait until 2.0s elapsed since MOAB send (MOAB cleanly on seg 1-3, far from (60,100) Ace!)
        rem = 2.0 - (time.perf_counter() - t_send)
        if rem > 0:
            time.sleep(rem)

        # Read pops right BEFORE clicking GZ (checks if stray darts hit the MOAB beforehand)
        fr_pre, rc = verifier.ensure_selected(rc, px, py)
        p_pre_gz, raw_pre, _ = reader.read_pops(fr_pre)
        pre_pitch = grab_canonical_padded(cap, mon, work_wh, flip_x=True)

        # Click Ground Zero ability button (yellow radiation icon on Towers tab ability dock)!
        verifier._click_uv(rc, gz_uv, settle_s=0.0)
        t_gz = time.perf_counter()

        # Capture 2.4s at ~30-50fps right after GZ click!
        gz_frames: List[np.ndarray] = [pre_pitch]
        gz_ts: List[float] = [-0.05]
        while True:
            verifier.executor._guard()
            now = time.perf_counter()
            if now - t_gz >= 2.4:
                break
            gz_frames.append(grab_canonical_padded(cap, mon, work_wh, flip_x=True))
            gz_ts.append(now - t_gz)

        # Read Ace pop count immediately after the 2.4s capture window (and also after 1.5s more!)
        p_after, raw_a, conf_a, fr_after = verifier.read_pops_majority(px, py, n=3)
        crop_p = OUT_DIR / f"check3_gz_moab_r{rep}_pops.png"
        save_inspector_crop(reader, fr_after, crop_p)
        # Switch back to bloons tab for next repeat cleanup
        rc = verifier._ensure_tab("bloons")
        delta_from_pre = (p_after - p_pre_gz) if (p_after is not None and p_pre_gz is not None) else None
        delta_from_start = (p_after - p_before) if (p_after is not None) else None

        print(
            f"  [3-GZ r{rep}] before={p_before} pre_gz={p_pre_gz} after={p_after} "
            f"delta_gz={delta_from_pre} delta_tot={delta_from_start} ({len(gz_frames)} frames)",
            flush=True,
        )
        if rep == 0:
            np.savez_compressed(
                str(OUT_DIR / "_cache_check3_gz_moab.npz"),
                frames=np.stack(gz_frames, axis=0),
                ts=np.array(gz_ts, dtype=np.float64),
                tower_xy=np.array([px, py], dtype=np.float64),
            )
        trials.append(
            {
                "repeat": rep,
                "pops_before": p_before,
                "pops_pre_gz": p_pre_gz,
                "pops_after": p_after,
                "delta_from_pre_gz": delta_from_pre,
                "delta_from_start": delta_from_start,
                "raw_ocr_after": raw_a,
                "conf_after": round(conf_a, 3),
                "crop": str(crop_p),
            }
        )

    verifier.clear_field()
    return {
        "tower": {"xy": [px, py], "sell": sell_val, "pips": list(pips), "path": path_lbl, "panel_crop": str(panel_crop)},
        "gz_uv": list(gz_uv),
        "trials": trials,
    }


# =============================================================================
# CHECK 4: 1 MOAB Targeting Range Threshold (0-0 Dart Monkey)
# =============================================================================

def run_check4_moab_range(
    cap: WindowCapture, verifier: Gate0Verifier, reader: SandboxPanelReader
) -> Dict[str, object]:
    print("\n" + "=" * 72, flush=True)
    print("[CHECK 4] 0-0 Dart Monkey vs 1 MOAB Targeting Range Threshold", flush=True)
    print("=" * 72, flush=True)

    specs = load_specs()
    verifier.clear_field()
    time.sleep(0.20)
    _, rc = verifier._grab_verified_sandbox()
    pad_l, pad_r, pad_t, pad_b = 12, 12, 12, 12
    mon, work_wh = compute_padded_roi(rc, pad_l, pad_r, pad_t, pad_b)
    bg_empty = np.median(
        np.stack([grab_canonical_padded(cap, mon, work_wh, flip_x=True) for _ in range(5)], axis=0), axis=0
    ).astype(np.uint8)

    # Helper to test ONE 0-0 Dart at (x, y) against 1 bloon ("moab" or "red")
    # All points on y=100 have closest ai_path point at (305.3, 169.4) (frac=0.210 -> ~3.1s travel time!).
    # We wait 5.2s for a MOAB (passes frac=0.35, well past closest point!) and record frames around t=2.0..4.5s!
    def test_single_dart(
        cx: float, cy: float, bloon_key: str, tag: str, capture_video: bool = True
    ) -> Dict[str, object]:
        verifier.clear_field()
        fracs, dists = specs.project_points(np.array([[cx, cy]], dtype=np.float32))
        toml_dist = float(dists[0])
        cpx, cpy = specs.point_at_frac(float(fracs[0]))

        spot = SpotCandidate("dart_00", f"d00_{tag}", f"0-0 ({cx:.0f},{cy:.0f})", cx, cy, "dart", 0, 0, False)
        (px, py), rc_now, sell_val, pips = verifier.place_and_upgrade_verified(spot)
        rc_now = verifier._ensure_tab("bloons")
        verifier.ensure_selected(rc_now, px, py)

        verifier._click_uv(rc_now, SB_BLOON_UV[bloon_key], settle_s=0.0)
        t0 = time.perf_counter()

        # Capture ~30fps frames during t=1.8s..4.8s when the MOAB/Red rounds (305.3, 169.4)
        frames: List[np.ndarray] = []
        ts: List[float] = []
        wait_end = 5.4
        while True:
            verifier.executor._guard()
            dt = time.perf_counter() - t0
            if dt >= wait_end:
                break
            if capture_video and 1.8 <= dt <= 4.8:
                frames.append(grab_canonical_padded(cap, mon, work_wh, flip_x=True))
                ts.append(dt)
                time.sleep(0.015)
            else:
                time.sleep(0.03)

        pops, raw, conf, fr_end = verifier.read_pops_majority(px, py, n=3)
        crop_p = OUT_DIR / f"check4_{tag}_{bloon_key}_pops.png"
        save_inspector_crop(reader, fr_end, crop_p)

        # Measure empirical min Euclidean distance from Dart (px, py) to blue MOAB hull in captured frames!
        emp_min_dist = None
        emp_closest_xy = None
        if frames and bloon_key == "moab":
            best_d = 1e9
            best_xy = None
            for fr_i in frames:
                diff = cv2.absdiff(fr_i, bg_empty).max(axis=2)
                b = fr_i[:, :, 0].astype(np.int16)
                g = fr_i[:, :, 1].astype(np.int16)
                r = fr_i[:, :, 2].astype(np.int16)
                # MOAB hull is vivid sky/royal blue: B > 155, B - R > 65
                blue = ((diff > 28) & (b > 155) & ((b - r) > 65)).astype(np.uint8) * 255
                nl, _, st, cen = cv2.connectedComponentsWithStats(blue, connectivity=8)
                for ci in range(1, nl):
                    if st[ci, cv2.CC_STAT_AREA] >= 400:
                        mx = float(cen[ci, 0]) - pad_l
                        my = float(cen[ci, 1]) - pad_t
                        d = math.hypot(mx - px, my - py)
                        if d < best_d:
                            best_d = d
                            best_xy = (round(mx, 1), round(my, 1))
            if best_d < 1e8:
                emp_min_dist = round(best_d, 2)
                emp_closest_xy = best_xy

        print(
            f"  [CHECK 4 {tag:10s} {bloon_key:4s}] dart=({px:.0f},{py:.0f}) toml_d={toml_dist:6.2f}px "
            f"emp_d={str(emp_min_dist):>6s}px | Sell=${sell_val} | pops={pops} (raw={raw!r})",
            flush=True,
        )
        return {
            "tag": tag,
            "bloon": bloon_key,
            "dart_xy": [px, py],
            "sell": sell_val,
            "toml_min_dist_px": round(toml_dist, 2),
            "toml_closest_pt": [round(cpx, 1), round(cpy, 1)],
            "emp_moab_min_dist_px": emp_min_dist,
            "emp_moab_closest_xy": list(emp_closest_xy) if emp_closest_xy else None,
            "pops": pops,
            "raw_ocr": raw,
            "conf": round(conf, 3),
            "crop": str(crop_p),
        }

    trials: List[Dict[str, object]] = []

    # 1. Baseline Red control at ~125 px vs ~135 px (verifies exact 129.0 px base range at this corner!)
    trials.append(test_single_dart(201.0, 100.0, "red", "red_125", capture_video=False))
    trials.append(test_single_dart(190.0, 100.0, "red", "red_135", capture_video=False))

    # 2. Primary 4 MOAB distances requested: ~135, ~150, ~165, ~180 px
    primary_pts = [
        (190.0, 100.0, "moab_135"),
        (172.0, 100.0, "moab_150"),
        (156.0, 100.0, "moab_165"),
        (140.0, 100.0, "moab_180"),
    ]
    moab_results: List[Dict[str, object]] = []
    for cx, cy, tag in primary_pts:
        res = test_single_dart(cx, cy, "moab", tag, capture_video=True)
        trials.append(res)
        moab_results.append(res)

    # 3. Automatic 2-step bracket refinement to pin R_moab to ~3-4 px!
    hits = [r for r in moab_results if (r["pops"] or 0) > 0]
    misses = [r for r in moab_results if (r["pops"] or 0) == 0]

    # If 180 STILL hit, probe 195 px! If 135 missed, probe 125 px!
    if not misses:
        res_far = test_single_dart(123.0, 100.0, "moab", "moab_195", capture_video=True)
        trials.append(res_far)
        moab_results.append(res_far)
        hits = [r for r in moab_results if (r["pops"] or 0) > 0]
        misses = [r for r in moab_results if (r["pops"] or 0) == 0]
    elif not hits:
        res_near = test_single_dart(201.0, 100.0, "moab", "moab_125", capture_video=True)
        trials.append(res_near)
        moab_results.append(res_near)
        hits = [r for r in moab_results if (r["pops"] or 0) > 0]
        misses = [r for r in moab_results if (r["pops"] or 0) == 0]

    # Bisect twice between furthest hit and nearest miss along y=100!
    for bstep in range(2):
        if not hits or not misses:
            break
        furthest_hit = max(hits, key=lambda r: float(r["toml_min_dist_px"]))
        nearest_miss = min(misses, key=lambda r: float(r["toml_min_dist_px"]))
        x_lo = float(nearest_miss["dart_xy"][0])
        x_hi = float(furthest_hit["dart_xy"][0])
        if abs(x_hi - x_lo) < 3.5:
            break
        x_mid = round(0.5 * (x_lo + x_hi))
        res_mid = test_single_dart(x_mid, 100.0, "moab", f"moab_bisect{bstep}", capture_video=True)
        trials.append(res_mid)
        moab_results.append(res_mid)
        hits = [r for r in moab_results if (r["pops"] or 0) > 0]
        misses = [r for r in moab_results if (r["pops"] or 0) == 0]

    verifier.clear_field()

    furthest_hit_d = max((float(r["toml_min_dist_px"]) for r in hits), default=None)
    nearest_miss_d = min((float(r["toml_min_dist_px"]) for r in misses), default=None)
    furthest_hit_emp = max((float(r["emp_moab_min_dist_px"]) for r in hits if r["emp_moab_min_dist_px"] is not None), default=None)
    nearest_miss_emp = min((float(r["emp_moab_min_dist_px"]) for r in misses if r["emp_moab_min_dist_px"] is not None), default=None)

    return {
        "trials": trials,
        "toml_bracket_px": [furthest_hit_d, nearest_miss_d],
        "emp_moab_bracket_px": [furthest_hit_emp, nearest_miss_emp],
    }


def run_check1a_audit(
    cap: WindowCapture, verifier: Gate0Verifier, reader: SandboxPanelReader
) -> Dict[str, object]:
    """
    Ultra-clean Check 1a audit: fresh 4-2 Juggernaut at (336, 454), recording video + HUD pops
    for 1 single Red (n=3, fresh Pops=0 on r0!), 1 single Blue (n=2), 1 single Lead (Hit 1 only),
    and 1 single Ceramic (reading HUD pops right after Hit 1 AND right after Hit 2!).
    """
    print("\n" + "=" * 72, flush=True)
    print("[CHECK 1a-AUDIT] 4-2 Juggernaut Exact Pop-Count Audit (1 Red / 1 Blue / 1 Lead / 1 Ceramic)", flush=True)
    print("=" * 72, flush=True)

    verifier.clear_field()
    time.sleep(0.18)
    _, rc = verifier._grab_verified_sandbox()
    pad_l, pad_r, pad_t, pad_b = 20, 20, 20, 20
    mon, work_wh = compute_padded_roi(rc, pad_l, pad_r, pad_t, pad_b)

    spot = SpotCandidate("dart_jugg", "gate0_jugg_audit", "Jugg (336,454)", 336.0, 454.0, "dart", 4, 2, False)
    (px, py), rc, sell_val, pips = verifier.place_and_upgrade_verified(spot)
    verifier.set_target_mode(px, py, "first", tower_key="dart")
    rc = verifier._ensure_tab("bloons")
    verifier.ensure_selected(rc, px, py)

    def send_and_watch(bloon_key: str, tag: str, watch_s: float, clear_after_s: Optional[float] = None) -> Dict[str, object]:
        verifier._click_uv(rc, SB_CTRL_UV["clear_bloons"], settle_s=0.22)
        verifier.ensure_selected(rc, px, py)
        p0, _, _, _ = verifier.read_pops_majority(px, py, n=2)
        if p0 is None:
            p0 = 0
        # Send 1 bloon using a clean single click (settle_s=0.10)
        verifier._click_uv(rc, SB_BLOON_UV[bloon_key], settle_s=0.05)
        t0 = time.perf_counter()
        timeline = []
        snap_frames = []
        snap_ts = []
        cleared = False
        while True:
            verifier.executor._guard()
            dt = time.perf_counter() - t0
            if dt >= watch_s:
                break
            if clear_after_s is not None and not cleared and dt >= clear_after_s:
                verifier._click_uv(rc, SB_CTRL_UV["clear_bloons"], settle_s=0.05)
                cleared = True
            fr_full, _ = verifier._grab_verified_sandbox()
            cur_p, raw_p, _ = reader.read_pops(fr_full)
            if not timeline or timeline[-1]["pops"] != cur_p:
                timeline.append({"t": round(dt, 2), "pops": cur_p, "raw": raw_p})
            if len(snap_frames) < 40:
                snap_frames.append(grab_canonical_padded(cap, mon, work_wh, flip_x=True))
                snap_ts.append(dt)
            time.sleep(0.10)
        p1, raw1, conf1, fr_end = verifier.read_pops_majority(px, py, n=3)
        crop_p = OUT_DIR / f"check1a_audit_{tag}.png"
        save_inspector_crop(reader, fr_end, crop_p)
        # Save a 6-frame strip of the bloon for visual verification of count!
        if snap_frames:
            picks = np.linspace(0, len(snap_frames) - 1, min(6, len(snap_frames)), dtype=int)
            tiles = []
            for fi in picks:
                c = snap_frames[fi][pad_t + 120 : pad_t + 500, pad_r + 240 : pad_r + 480].copy()
                cv2.putText(c, f"t={snap_ts[fi]:.2f}s", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                tiles.append(c)
            cv2.imwrite(str(OUT_DIR / f"check1a_audit_{tag}_strip.png"), np.hstack(tiles))
        delta = (p1 - p0) if (p1 is not None) else None
        print(f"  [AUDIT {tag:12s}] before={p0} after={p1} delta={delta} timeline={timeline}", flush=True)
        return {"tag": tag, "bloon": bloon_key, "before": p0, "after": p1, "delta": delta, "timeline": timeline, "crop": str(crop_p)}

    records = []
    # 3x Single Red (1 RBE)
    for r in range(3):
        records.append(send_and_watch("red", f"red_r{r}", watch_s=2.6))
    # 2x Single Blue (2 RBE)
    for r in range(2):
        records.append(send_and_watch("blue", f"blue_r{r}", watch_s=2.6))
    # 2x Single Lead (clear at 1.4s right after Hit #1 pops Lead -> 2 Blacks!)
    for r in range(2):
        records.append(send_and_watch("lead", f"lead_hit1_r{r}", watch_s=2.0, clear_after_s=1.3))
    # 2x Single Ceramic (watch 3.6s so timeline captures Hit #1 at ~0.55s AND Hit #2 at ~2.62s separately!)
    for r in range(2):
        records.append(send_and_watch("ceramic", f"ceram_r{r}", watch_s=3.4, clear_after_s=3.0))

    verifier.clear_field()
    return {"sell": sell_val, "pips": list(pips), "records": records}


def run_check3_filter_locate(
    cap: WindowCapture, verifier: Gate0Verifier, reader: SandboxPanelReader
) -> Dict[str, object]:
    """Place 0-4 GZ Ace and click FILTER: TRACK at (0.233, 0.565) to reveal the Ground Zero ability icon UV."""
    print("\n" + "=" * 72, flush=True)
    print("[CHECK 3-FILTER] Placing 0-4 GZ Ace & cycling Sandbox FILTER button to locate GZ icon", flush=True)
    print("=" * 72, flush=True)

    verifier.clear_field()
    spot = SpotCandidate("ace_gz", "gate0_gz_filt", "GZ (60,100)", 60.0, 100.0, "ace", 0, 4, False)
    (px, py), rc, sell_val, pips = verifier.place_and_upgrade_verified(spot)
    rc = verifier._ensure_tab("bloons")
    verifier._click_uv(rc, SB_CTRL_UV["neutral_wall"], settle_s=0.18)

    shots = []
    for k in range(3):
        verifier._click_uv(rc, (0.233, 0.565), settle_s=0.30)
        fr, rc = verifier._grab_verified_sandbox()
        # Draw fine UV grid on left panel (u=0.14..0.50, v=0.50..0.85)
        h, w = fr.shape[:2]
        crop = fr[int(0.50 * h) : int(0.85 * h), int(0.14 * w) : int(0.50 * w)].copy()
        ch, cw = crop.shape[:2]
        for u_i in range(15, 50, 2):
            u = u_i * 0.01
            x = int(round((u - 0.14) / 0.36 * cw))
            cv2.line(crop, (x, 0), (x, ch), (180, 180, 0), 1)
            if u_i % 4 == 0:
                cv2.putText(crop, f"{u:.2f}", (x + 2, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        for v_i in range(52, 85, 2):
            v = v_i * 0.01
            y = int(round((v - 0.50) / 0.35 * ch))
            cv2.line(crop, (0, y), (cw, y), (180, 180, 0), 1)
            if v_i % 4 == 0:
                cv2.putText(crop, f"{v:.2f}", (4, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        p = OUT_DIR / f"check3_filter_click{k + 1}.png"
        cv2.imwrite(str(p), crop)
        shots.append(str(p))
        print(f"  [3-FILTER] Saved {p}", flush=True)

    # Also check if Towers tab has the ability bar or if clicking right arrow on bar scrolls to GZ!
    verifier.clear_field()
    return {"sell": sell_val, "pips": list(pips), "filter_shots": shots}


def run_check4_moab_range_v2(
    cap: WindowCapture, verifier: Gate0Verifier, reader: SandboxPanelReader
) -> Dict[str, object]:
    """
    Refined Check 4: Test 0-0 Dart Monkey vs 1 MOAB from close (60px) to far (185px)
    along the clean ray away from (305.3, 169.4) AND save the exact closest-approach frame
    (with visible Dart + MOAB + range ring!) for every single distance!
    """
    print("\n" + "=" * 72, flush=True)
    print("[CHECK 4-V2] 0-0 Dart vs 1 MOAB Range Sweep (60 px -> 185 px) with visual frames", flush=True)
    print("=" * 72, flush=True)

    specs = load_specs()
    verifier.clear_field()
    time.sleep(0.18)
    _, rc = verifier._grab_verified_sandbox()
    pad_l, pad_r, pad_t, pad_b = 12, 12, 12, 12
    mon, work_wh = compute_padded_roi(rc, pad_l, pad_r, pad_t, pad_b)
    bg_empty = np.median(
        np.stack([grab_canonical_padded(cap, mon, work_wh, flip_x=True) for _ in range(5)], axis=0), axis=0
    ).astype(np.uint8)

    # Points along clean ray from (305.3, 169.4) toward top-left open grass:
    # unit dir (-0.84, -0.54) -> (x, y) from dist=65px out to 190px!
    test_pts = [
        (255.0, 136.0, "d060"),   # ~60 px (GUARANTEED inside 129px range!)
        (221.0, 115.0, "d100"),   # ~100 px
        (201.0, 100.0, "d125"),   # ~125 px
        (190.0, 100.0, "d135"),   # ~135 px
        (172.0, 100.0, "d150"),   # ~150 px
        (156.0, 100.0, "d165"),   # ~165 px
        (140.0, 100.0, "d180"),   # ~180 px
    ]

    trials = []
    for cx, cy, tag in test_pts:
        verifier.clear_field()
        fracs, dists = specs.project_points(np.array([[cx, cy]], dtype=np.float32))
        toml_d = float(dists[0])

        spot = SpotCandidate("dart_00", f"d00v2_{tag}", f"0-0 ({cx:.0f},{cy:.0f})", cx, cy, "dart", 0, 0, False)
        (px, py), rc_now, sell_val, _ = verifier.place_and_upgrade_verified(spot)
        rc_now = verifier._ensure_tab("bloons")
        verifier.ensure_selected(rc_now, px, py)

        # Send 1 MOAB and wait 7.5s (covers MOAB reaching frac=0.50 well past corner!)
        verifier._click_uv(rc_now, SB_BLOON_UV["moab"], settle_s=0.0)
        t0 = time.perf_counter()
        best_d = 1e9
        best_xy = None
        best_frame = None
        best_t = None
        first_pop_t = None
        first_pop_d = None
        first_pop_xy = None
        first_pop_frame = None

        while True:
            verifier.executor._guard()
            dt = time.perf_counter() - t0
            if dt >= 7.2:
                break
            if 1.0 <= dt <= 6.8:
                fr_p = grab_canonical_padded(cap, mon, work_wh, flip_x=True)
                # Detect MOAB blue hull strictly inside the track zone (x > 250, y > 100) so Dart selection circle can't false-trigger!
                diff = cv2.absdiff(fr_p, bg_empty).max(axis=2)
                b = fr_p[:, :, 0].astype(np.int16)
                r = fr_p[:, :, 2].astype(np.int16)
                blue = ((diff > 28) & (b > 160) & ((b - r) > 70)).astype(np.uint8) * 255
                blue[: pad_t + 100, :] = 0
                blue[:, : pad_r + 240] = 0
                nl, _, st, cen = cv2.connectedComponentsWithStats(blue, connectivity=8)
                cur_d = None
                cur_xy = None
                for ci in range(1, nl):
                    if st[ci, cv2.CC_STAT_AREA] >= 500:
                        mx = float(cen[ci, 0]) - pad_r
                        my = float(cen[ci, 1]) - pad_t
                        d = math.hypot(mx - px, my - py)
                        if cur_d is None or d < cur_d:
                            cur_d = d
                            cur_xy = (round(mx, 1), round(my, 1))
                if cur_d is not None and cur_d < best_d:
                    best_d = cur_d
                    best_xy = cur_xy
                    best_t = round(dt, 2)
                    best_frame = fr_p
                # Poll pop count occasionally to catch EXACT moment Dart first hits MOAB!
                if first_pop_t is None and int(dt * 10) % 2 == 0:
                    fr_full, _ = verifier._grab_verified_sandbox()
                    cp, _, _ = reader.read_pops(fr_full)
                    if cp is not None and cp > 0:
                        first_pop_t = round(dt, 2)
                        first_pop_d = round(cur_d, 2) if cur_d is not None else None
                        first_pop_xy = cur_xy
                        first_pop_frame = fr_p
            time.sleep(0.025)

        pops, raw, conf, fr_end = verifier.read_pops_majority(px, py, n=3)
        crop_p = OUT_DIR / f"check4v2_{tag}_pops.png"
        save_inspector_crop(reader, fr_end, crop_p)
        frame_p = ""
        if best_frame is not None:
            vis = best_frame.copy()
            cv2.circle(vis, (int(round(px + pad_r)), int(round(py + pad_t))), 129, (0, 255, 255), 1)
            cv2.drawMarker(vis, (int(round(px + pad_r)), int(round(py + pad_t))), (0, 0, 255), cv2.MARKER_CROSS, 12, 2)
            if best_xy is not None:
                cv2.drawMarker(vis, (int(round(best_xy[0] + pad_r)), int(round(best_xy[1] + pad_t))), (255, 255, 0), cv2.MARKER_DIAMOND, 14, 2)
            cv2.putText(
                vis,
                f"{tag} toml={toml_d:.1f} emp_min={best_d:.1f} pops={pops} first_hit_d={first_pop_d}",
                (16, 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (0, 255, 255),
                2,
            )
            frame_p = str(OUT_DIR / f"check4v2_{tag}_closest.png")
            cv2.imwrite(frame_p, vis)

        print(
            f"  [4-V2 {tag}] dart=({px:.0f},{py:.0f}) toml_d={toml_d:6.2f} emp_min_d={best_d if best_d<1e8 else -1:6.2f} "
            f"first_hit_d={first_pop_d} | pops={pops} (raw={raw!r})",
            flush=True,
        )
        trials.append(
            {
                "tag": tag,
                "dart_xy": [px, py],
                "toml_min_dist_px": round(toml_d, 2),
                "emp_min_dist_px": round(best_d, 2) if best_d < 1e8 else None,
                "emp_closest_xy": list(best_xy) if best_xy else None,
                "emp_closest_t_s": best_t,
                "first_pop_t_s": first_pop_t,
                "first_pop_dist_px": first_pop_d,
                "first_pop_xy": list(first_pop_xy) if first_pop_xy else None,
                "pops": pops,
                "raw_ocr": raw,
                "crop": str(crop_p),
                "closest_frame": frame_p,
            }
        )

    verifier.clear_field()
    return {"trials": trials}


def run_check3_active_locate(
    cap: WindowCapture, verifier: Gate0Verifier, reader: SandboxPanelReader
) -> Dict[str, object]:
    """Place 0-4 GZ Ace, check BOTH Towers-tab deselected AND active-MOAB deselected screens for GZ icon."""
    print("\n" + "=" * 72, flush=True)
    print("[CHECK 3-ACTIVE] Locating Ground Zero ability icon on Towers tab & during live MOAB", flush=True)
    print("=" * 72, flush=True)

    verifier.clear_field()
    spot = SpotCandidate("ace_gz", "gate0_gz_act", "GZ (60,100)", 60.0, 100.0, "ace", 0, 4, False)
    (px, py), rc, sell_val, pips = verifier.place_and_upgrade_verified(spot)

    # 1. Deselect while on Towers tab!
    rc = verifier._ensure_tab("towers")
    verifier._click_uv(rc, SB_CTRL_UV["neutral_wall"], settle_s=0.25)
    fr_tow, rc = verifier._grab_verified_sandbox()
    p_tow = OUT_DIR / "check3_gz_towers_desel.png"
    cv2.imwrite(str(p_tow), fr_tow)

    # 2. Switch to Bloons tab, send 1 MOAB so Pregame ends & bloon is active, deselect, wait 1.8s, capture full frame!
    rc = verifier._ensure_tab("bloons")
    verifier._click_uv(rc, SB_BLOON_UV["moab"], settle_s=0.05)
    verifier._click_uv(rc, SB_CTRL_UV["neutral_wall"], settle_s=0.05)
    time.sleep(1.8)
    fr_act, rc = verifier._grab_verified_sandbox()
    p_act = OUT_DIR / "check3_gz_active_moab.png"
    cv2.imwrite(str(p_act), fr_act)

    # 3. Also switch back to Towers tab while MOAB is active!
    rc = verifier._ensure_tab("towers")
    time.sleep(0.35)
    fr_act_tow, rc = verifier._grab_verified_sandbox()
    p_act_tow = OUT_DIR / "check3_gz_active_towers.png"
    cv2.imwrite(str(p_act_tow), fr_act_tow)

    # 4. Also check selecting the 0-4 Ace while MOAB is active!
    verifier._click_canonical(rc, px, py, settle_s=0.25)
    fr_act_sel, rc = verifier._grab_verified_sandbox()
    p_act_sel = OUT_DIR / "check3_gz_active_selected.png"
    cv2.imwrite(str(p_act_sel), fr_act_sel)

    print(f"[3-ACTIVE] Saved {p_tow}, {p_act}, {p_act_tow}, {p_act_sel}", flush=True)
    verifier.clear_field()
    return {
        "sell": sell_val,
        "pips": list(pips),
        "towers_desel": str(p_tow),
        "active_moab": str(p_act),
        "active_towers": str(p_act_tow),
        "active_selected": str(p_act_sel),
    }


def run_check4_multi_dart(
    cap: WindowCapture, verifier: Gate0Verifier, reader: SandboxPanelReader
) -> Dict[str, object]:
    """
    Place multiple 0-0 Dart Monkeys simultaneously across exact distances [135..235 px],
    send 1 single MOAB, and measure BOTH:
      (a) exact per-Dart rotation/shooting detection (pixel diff on 28x28 patch around each Dart
          before vs after MOAB passes — 100% immune to the BTDB1 unpopped-MOAB Pops:0 HUD quirk!), and
      (b) visually annotated before/during/after proof images!
    """
    print("\n" + "=" * 72, flush=True)
    print("[CHECK 4-MULTI] Exact 0-0 Dart vs 1 MOAB Targeting Range Threshold (Pass A Corner + Pass B Straight)", flush=True)
    print("=" * 72, flush=True)

    specs = load_specs()
    verifier.clear_field()
    time.sleep(0.18)
    _, rc = verifier._grab_verified_sandbox()
    pad_l, pad_r, pad_t, pad_b = 12, 12, 12, 12
    mon, work_wh = compute_padded_roi(rc, pad_l, pad_r, pad_t, pad_b)

    def run_pass(pass_name: str, pts: List[Tuple[float, float]], wait_s: float, rec_start_s: float) -> Dict[str, object]:
        verifier.clear_field()
        rc_now = verifier._ensure_towers_page1()
        placed = []
        for idx, (cx, cy) in enumerate(pts):
            verifier._cancel_held_and_deselect(rc_now)
            verifier._click_uv(rc_now, SB_TOWER_UV["dart"], settle_s=0.14)
            verifier._hover_verify_spot(rc_now, cx, cy)
            verifier._click_canonical(rc_now, cx, cy, settle_s=0.14)
            fr_d, toml_d = specs.project_points(np.array([[cx, cy]], dtype=np.float32))
            cp = specs.point_at_frac(float(fr_d[0]))
            placed.append(
                {
                    "id": f"{pass_name}{idx}",
                    "xy": [cx, cy],
                    "toml_d": round(float(toml_d[0]), 2),
                    "closest_pt": [round(float(cp[0]), 1), round(float(cp[1]), 1)],
                    "frac": round(float(fr_d[0]), 3),
                }
            )
        verifier._cancel_held_and_deselect(rc_now)
        rc_now = verifier._ensure_tab("bloons")
        verifier._click_uv(rc_now, SB_CTRL_UV["neutral_wall"], settle_s=0.20)

        # Capture clean pre-MOAB frame (every 0-0 Dart is in its untouched default spawn pose!)
        pre_fr = grab_canonical_padded(cap, mon, work_wh, flip_x=True)

        # Send 1 single MOAB and capture frames across the pass!
        verifier._click_uv(rc_now, SB_BLOON_UV["moab"], settle_s=0.0)
        t0 = time.perf_counter()
        frames: List[np.ndarray] = []
        ts: List[float] = []
        while True:
            verifier.executor._guard()
            dt = time.perf_counter() - t0
            if dt >= wait_s:
                break
            if dt >= rec_start_s:
                frames.append(grab_canonical_padded(cap, mon, work_wh, flip_x=True))
                ts.append(dt)
                time.sleep(0.02)
            else:
                time.sleep(0.04)

        # Clear bloons so MOAB is gone, then capture clean post-MOAB frame!
        # Any Dart that targeted & fired at the MOAB remains rotated toward the last angle it shot at,
        # whereas any Dart that NEVER targeted the MOAB remains 100% IDENTICAL to pre_fr!
        verifier._click_uv(rc_now, SB_CTRL_UV["clear_bloons"], settle_s=0.25)
        post_fr = grab_canonical_padded(cap, mon, work_wh, flip_x=True)

        # Quantify exact 26x26 patch diff around each Dart (pre_fr vs post_fr) + mid-pass firing check!
        vis_post = post_fr.copy()
        for item in placed:
            cx, cy = item["xy"]
            ix, iy = int(round(cx + pad_r)), int(round(cy + pad_t))
            p0 = pre_fr[iy - 14 : iy + 15, ix - 14 : ix + 15].astype(np.float32)
            p1 = post_fr[iy - 14 : iy + 15, ix - 14 : ix + 15].astype(np.float32)
            mean_diff = float(np.mean(np.abs(p1 - p0)))
            max_frac_changed = float(np.mean(np.max(np.abs(p1 - p0), axis=2) > 22.0))
            fired = bool(mean_diff > 6.0 or max_frac_changed > 0.08)
            item["patch_mean_diff"] = round(mean_diff, 2)
            item["patch_changed_frac"] = round(max_frac_changed, 3)
            item["targeted_moab"] = fired
            col = (0, 255, 0) if fired else (0, 0, 255)
            cv2.circle(vis_post, (ix, iy), 14, col, 2)
            tag_s = f"{item['id']} d={item['toml_d']:.0f} {'HIT' if fired else 'NO'}"
            cv2.putText(vis_post, tag_s, (max(4, ix - 34), iy - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 3)
            cv2.putText(vis_post, tag_s, (max(4, ix - 34), iy - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
            print(
                f"  [{item['id']}] xy=({cx:.0f},{cy:.0f}) toml_d={item['toml_d']:6.2f}px -> "
                f"{'TARGETED!' if fired else 'idle     '} (diff={mean_diff:5.2f}, chg={max_frac_changed:.3f})",
                flush=True,
            )

        # Also save a side-by-side PRE vs MID vs POST proof image!
        mid_fr = frames[len(frames) // 2] if frames else post_fr
        combo = np.hstack([pre_fr, mid_fr, vis_post])
        proof_p = OUT_DIR / f"check4_multi_{pass_name}_proof.png"
        cv2.imwrite(str(proof_p), combo)
        if frames:
            np.savez_compressed(
                str(OUT_DIR / f"_cache_check4_multi_{pass_name}.npz"),
                pre=pre_fr,
                post=post_fr,
                frames=np.stack(frames, axis=0),
                ts=np.array(ts, dtype=np.float64),
            )
        return {"pass": pass_name, "darts": placed, "proof_image": str(proof_p)}

    pass_a_pts = [
        (160.0, 115.0),  # 155.2 px
        (156.0,  80.0),  # 174.0 px
        (135.0, 115.0),  # 178.8 px
        (134.0,  80.0),  # 193.1 px
        (112.0, 115.0),  # 200.8 px
        (112.0,  80.0),  # 212.8 px
        ( 90.0,  80.0),  # 233.1 px
    ]
    res_a = run_pass("A", pass_a_pts, wait_s=6.5, rec_start_s=2.0)

    pass_b_pts = [
        (52.0, 185.0),  # 135.1 px
        (28.0, 175.0),  # 149.8 px
        (52.0, 158.0),  # 161.7 px
        (28.0, 148.0),  # 176.2 px
        (52.0, 132.0),  # 187.5 px
        (28.0, 120.0),  # 203.6 px
        (52.0, 102.0),  # 217.3 px
    ]
    res_b = run_pass("B", pass_b_pts, wait_s=16.5, rec_start_s=11.0)

    verifier.clear_field()
    return {"pass_a_corner": res_a, "pass_b_straight": res_b}


def run_check4_pin_threshold(
    cap: WindowCapture, verifier: Gate0Verifier, reader: SandboxPanelReader
) -> Dict[str, object]:
    """
    Pin the EXACT MOAB targeting threshold R_moab inside the visually established [179.3, 200.8] px bracket
    using strictly ONE isolated 0-0 Dart Monkey per trial, recording pre/post pose diff + closest MOAB frame!
    """
    print("\n" + "=" * 72, flush=True)
    print("[CHECK 4-PIN] Isolated Single 0-0 Dart MOAB Range Pinning (180..202 px + Straight seg18)", flush=True)
    print("=" * 72, flush=True)

    specs = load_specs()
    verifier.clear_field()
    time.sleep(0.18)
    _, rc = verifier._grab_verified_sandbox()
    pad_l, pad_r, pad_t, pad_b = 12, 12, 12, 12
    mon, work_wh = compute_padded_roi(rc, pad_l, pad_r, pad_t, pad_b)

    # 4 isolated points along y=100 spanning 185..200 px + 2 isolated points on clean straight seg 18 (185, 195 px)
    pin_pts = [
        (134.0, 100.0, "c_185", 6.2),   # toml_d = 184.8 px (corner)
        (128.0, 100.0, "c_190", 6.2),   # toml_d = 190.4 px (corner)
        (123.0, 100.0, "c_195", 6.2),   # toml_d = 195.1 px (corner)
        (118.0, 100.0, "c_200", 6.2),   # toml_d = 199.7 px (corner)
        ( 35.0, 138.0, "s_185", 16.0),  # toml_d = 184.5 px (straight seg 18)
        ( 35.0, 128.0, "s_194", 16.0),  # toml_d = 194.3 px (straight seg 18)
    ]

    results = []
    for cx, cy, tag, wait_s in pin_pts:
        verifier.clear_field()
        fr_d, toml_d = specs.project_points(np.array([[cx, cy]], dtype=np.float32))
        cp = specs.point_at_frac(float(fr_d[0]))

        spot = SpotCandidate("dart_00", f"pin_{tag}", f"0-0 {tag}", cx, cy, "dart", 0, 0, False)
        (px, py), rc_now, sell_val, _ = verifier.place_and_upgrade_verified(spot)
        rc_now = verifier._ensure_tab("bloons")
        verifier._click_uv(rc_now, SB_CTRL_UV["neutral_wall"], settle_s=0.18)

        pre_fr = grab_canonical_padded(cap, mon, work_wh, flip_x=True)
        verifier._click_uv(rc_now, SB_BLOON_UV["moab"], settle_s=0.0)
        t0 = time.perf_counter()
        # Capture mid-pass frames to catch exact moment Dart turns & fires!
        rec_start = 2.0 if wait_s < 10.0 else 11.5
        mid_frames = []
        mid_ts = []
        while True:
            verifier.executor._guard()
            dt = time.perf_counter() - t0
            if dt >= wait_s:
                break
            if dt >= rec_start:
                mid_frames.append(grab_canonical_padded(cap, mon, work_wh, flip_x=True))
                mid_ts.append(dt)
                time.sleep(0.025)
            else:
                time.sleep(0.04)

        verifier._click_uv(rc_now, SB_CTRL_UV["clear_bloons"], settle_s=0.22)
        post_fr = grab_canonical_padded(cap, mon, work_wh, flip_x=True)

        ix, iy = int(round(px + pad_r)), int(round(py + pad_t))
        p0 = pre_fr[iy - 15 : iy + 16, ix - 15 : ix + 16].astype(np.float32)
        p1 = post_fr[iy - 15 : iy + 16, ix - 15 : ix + 16].astype(np.float32)
        # Mask out red confetti (r > 150 and r - g > 60) before computing Dart rotation diff!
        confetti = (
            ((p0[:, :, 2] > 150) & ((p0[:, :, 2] - p0[:, :, 1]) > 60))
            | ((p1[:, :, 2] > 150) & ((p1[:, :, 2] - p1[:, :, 1]) > 60))
        )
        valid = ~confetti
        diff_pix = np.max(np.abs(p1 - p0), axis=2)
        mean_diff = float(np.mean(diff_pix[valid])) if valid.any() else 0.0
        chg_frac = float(np.mean(diff_pix[valid] > 24.0)) if valid.any() else 0.0
        fired = bool(mean_diff > 8.0 or chg_frac > 0.12)

        # Also find FIRST mid_frame where Dart rotated & measure MOAB center distance in that frame!
        first_turn_t = None
        first_turn_frame = None
        for mfr, mts in zip(mid_frames, mid_ts):
            pm = mfr[iy - 15 : iy + 16, ix - 15 : ix + 16].astype(np.float32)
            md = float(np.mean(np.max(np.abs(pm - p0), axis=2)[valid]))
            if md > 12.0:
                first_turn_t = round(mts, 2)
                first_turn_frame = mfr
                break

        # Save compact pre | first_turn/mid | post visual crop around Dart + MOAB!
        mid_show = first_turn_frame if first_turn_frame is not None else (mid_frames[len(mid_frames) // 2] if mid_frames else post_fr)
        # Draw 129px circle + label on mid_show
        vis_m = mid_show.copy()
        cv2.circle(vis_m, (ix, iy), 129, (0, 255, 255), 1)
        col = (0, 255, 0) if fired else (0, 0, 255)
        cv2.circle(vis_m, (ix, iy), 15, col, 2)
        cv2.putText(
            vis_m,
            f"{tag} d={float(toml_d[0]):.1f} {'FIRED' if fired else 'IDLE'} diff={mean_diff:.1f}",
            (14, 46),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            col,
            2,
        )
        # Pre vs Post 60x60 zoomed Dart portrait inset at bottom-left of vis_m
        z_pre = cv2.resize(pre_fr[iy - 22 : iy + 23, ix - 22 : ix + 23], (90, 90), interpolation=cv2.INTER_NEAREST)
        z_post = cv2.resize(post_fr[iy - 22 : iy + 23, ix - 22 : ix + 23], (90, 90), interpolation=cv2.INTER_NEAREST)
        vis_m[-96:-6, 10:100] = z_pre
        vis_m[-96:-6, 106:196] = z_post
        cv2.putText(vis_m, "PRE", (14, vis_m.shape[0] - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.putText(vis_m, "POST", (110, vis_m.shape[0] - 80), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        proof_p = str(OUT_DIR / f"check4_pin_{tag}.png")
        cv2.imwrite(proof_p, vis_m)

        print(
            f"  [4-PIN {tag:5s}] xy=({px:.0f},{py:.0f}) toml_d={float(toml_d[0]):6.2f}px | "
            f"{'FIRED!' if fired else 'IDLE  '} (diff={mean_diff:5.2f}, chg={chg_frac:.3f}, turn_t={first_turn_t})",
            flush=True,
        )
        results.append(
            {
                "tag": tag,
                "dart_xy": [px, py],
                "toml_min_dist_px": round(float(toml_d[0]), 2),
                "closest_pt": [round(float(cp[0]), 1), round(float(cp[1]), 1)],
                "targeted_moab": fired,
                "patch_mean_diff": round(mean_diff, 2),
                "patch_chg_frac": round(chg_frac, 3),
                "first_turn_t_s": first_turn_t,
                "proof_image": proof_p,
            }
        )

    verifier.clear_field()
    return {"trials": results}


def main() -> int:
    parser = argparse.ArgumentParser(description="Gate 0 Live BTDB1 Sandbox Physics Verification")
    parser.add_argument(
        "--checks",
        type=str,
        default="1,2,3_locate,4",
        help="Comma-separated checks to run: 1, 1a_audit, 2, 3_locate, 3_filter, 3, 4, 4_v2",
    )
    parser.add_argument(
        "--gz-uv",
        type=str,
        default="",
        help="Verified normalized (u,v) of Ground Zero ability icon for Check 3 (e.g. '0.285,0.675').",
    )
    parser.add_argument("--gz-repeats", type=int, default=2, help="Number of repeats for Check 3.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    checks = [c.strip() for c in args.checks.split(",") if c.strip()]

    cap = WindowCapture()
    reader = SandboxPanelReader()
    executor = LiveExecutor(dry_run=False, click_delay_s=0.025, player_side="right")
    verifier = Gate0Verifier(cap=cap, executor=executor, reader=reader, hover_verify=False, out_dir=OUT_DIR)

    results_path = OUT_DIR / "gate0_raw_runs.json"
    all_res: Dict[str, object] = {}
    if results_path.exists():
        try:
            all_res = json.loads(results_path.read_text(encoding="utf-8"))
        except Exception:
            all_res = {}

    try:
        fr, rc = verifier._grab_verified_sandbox()
        st = verify_offside_sandbox_screen(fr)
        print(f"[PREFLIGHT] Window {rc.width}x{rc.height}, state={st}", flush=True)
        if not st["is_offside_sandbox"]:
            print("[ABORT] Not in Offside Sandbox Mode!", flush=True)
            return 2

        if "1" in checks:
            all_res["check1"] = run_check1_juggernaut(cap, verifier, reader)
            results_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")

        if "1a_audit" in checks:
            all_res["check1a_audit"] = run_check1a_audit(cap, verifier, reader)
            results_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")

        if "2" in checks:
            all_res["check2"] = run_check2_offpitch_ace(cap, verifier, reader)
            results_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")

        if "3_locate" in checks:
            all_res["check3_locate"] = run_check3_locate_gz(cap, verifier, reader)
            results_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")

        if "3_filter" in checks:
            all_res["check3_filter"] = run_check3_filter_locate(cap, verifier, reader)
            results_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")

        if "3_active" in checks:
            all_res["check3_active"] = run_check3_active_locate(cap, verifier, reader)
            results_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")

        if "3" in checks:
            if not args.gz_uv:
                raise ValueError("--gz-uv U,V is required for Check 3!")
            u_s, v_s = args.gz_uv.split(",")
            gz_uv = (float(u_s), float(v_s))
            all_res["check3"] = run_check3_gz_moab(cap, verifier, reader, gz_uv=gz_uv, repeats=args.gz_repeats)
            results_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")

        if "4" in checks:
            all_res["check4"] = run_check4_moab_range(cap, verifier, reader)
            results_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")

        if "4_v2" in checks:
            all_res["check4_v2"] = run_check4_moab_range_v2(cap, verifier, reader)
            results_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")

        if "4_multi" in checks:
            all_res["check4_multi"] = run_check4_multi_dart(cap, verifier, reader)
            results_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")

        if "4_pin" in checks:
            all_res["check4_pin"] = run_check4_pin_threshold(cap, verifier, reader)
            results_path.write_text(json.dumps(all_res, indent=2), encoding="utf-8")

        print(f"\n[DONE] Saved raw results to {results_path}", flush=True)
        return 0
    except KillSwitchTriggered as exc:
        print(f"\n[KILL-SWITCH] {exc}", flush=True)
        return 1
    finally:
        try:
            verifier.clear_field()
        except Exception:
            pass
        cap.close()


if __name__ == "__main__":
    raise SystemExit(main())
