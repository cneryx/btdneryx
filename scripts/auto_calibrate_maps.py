"""
Autonomous Multi-Map Live BTDB1 Practice-Mode Batch Calibrator.

Navigates Practice Mode menus automatically, detects Dry vs Water maps from the Buccaneer red-X,
calibrates clean 480x640 background + empirical multi-lane AI track(s) + exact ground-truth
LAND / TRACK / WATER / BLOCKED terrain LUT + TOML + verification PNG, surrenders cleanly,
and moves on to the next map!

Usage:
  .venv/Scripts/python.exe -u scripts/auto_calibrate_maps.py --maps "Offside,Indoor Pools"
"""

from __future__ import annotations

import argparse
import ctypes
import difflib
import threading
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

from btdb_live.capture import WindowCapture
from btdb_live.executor import KillSwitchTriggered, LiveExecutor
from scripts.btdb_ui import click_uv
from scripts.calibrate_map import (
    MAPS_CALIB_DIR,
    MAPS_DATA_DIR,
    TERRAIN_LAND,
    TERRAIN_WATER,
    capture_clean_bg,
    clear_map_ckpt,
    compute_top_dart_spots,
    drop_free_exit_spikes,
    load_map_ckpt,
    rasterize_terrain_lut,
    rasterize_terrain_lut_4px,
    record_bloon_tracks,
    refine_spots_1px_live,
    render_verify_image,
    save_map_ckpt,
    slugify,
    sweep_placement_grid,
    sweep_quadtree_4px,
    write_map_toml,
)


# Known OCR normalization map for stylized BTDB1 Practice carousel font
OCR_ALIASES = {
    "a game": ["a game", "h game"],
    "ice flow": ["ice flow", "ice elow"],
    "offside": ["offside"],
    "snowy castle": ["snowy castle"],
    "interchange": ["interchange"],
    "concrete alley": ["concrete alley", "alley concrete"],
    "swan lake": ["swan lake"],
    "mondrian": ["mondrian"],
    "bloon circles": ["bloon circles"],
    "ink blot": ["ink blot", "blot", "blot."],
    "hot tub": ["hot tub", "loh tub"],
    "zen garden": ["zen garden", "zen garden 8", "zen 8"],
    "super monkey lane": ["super monkey lane"],
    "wattle resorts": ["wattle resorts"],
    "riverside": ["riverside"],
    "mountain pass": ["mountain pass"],
    "industrial zone": ["industrial zone"],
    "frozen river": ["frozen river"],
    "shallow river": ["shallow river", "molleus river"],
    "moon landing": ["moon landing", "moon landing la", "landing moon"],
    "t shapes": ["t shapes", "t shapes t"],
    "pinball wizard": ["pinball", "pinball wizard"],
    "treasure": ["treasure"],
    "glacier melt": ["glacier melt"],
    "shipwreck": ["shipwreck"],
    "farmyard": ["farmyard"],
    "marsh": ["marsh"],
    "in ruins": ["in ruins"],
    "dungeon": ["dungeon"],
    "celtic knot": ["celtic knot"],
    "bottomless pit": ["bottomless pit"],
    "off piste": ["off piste", "ho piste", "off"],
    "sprinkler": ["sprinkler"],
    "baggage claim": ["baggage claim"],
    "the rift": ["the rift"],
    "mayan temple": ["mayan temple"],
    "leaky pipes": ["leaky pipes"],
    "circuit board": ["circuit board", "circuit board."],
    "lily pads": ["lily pads"],
    "race track": ["race track", "race"],
    "temple": ["temple"],
    "yin yang": ["yin yang", "yin yanger", "yin yanget"],
    "hydro dam": ["hydro dam"],
    "battle park": ["battle park", "battle park."],
    "battle river": ["battle river"],
    "battle sands": ["battle sands"],
    "yellow brick road": ["yellow brick road", "yellow brick", "yellow road"],
    "swamp": ["swamp"],
    "patch": ["patch", "patch r."],
    "snowfall": ["snowfall"],
    "water hazard": ["water hazard"],
    "indoor pools": ["indoor pools", "indoor p ools"],
}


def ocr_text(ocr: RapidOCR, img: np.ndarray) -> str:
    res, _ = ocr(img)
    if not res:
        return ""
    return " ".join(r[1] for r in res).strip()


def read_full_menu_text(ocr: RapidOCR, frame: np.ndarray) -> str:
    h, w = frame.shape[:2]
    # Downscale slightly for fast menu-state classification
    small = cv2.resize(frame, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    return ocr_text(ocr, small).lower()


def navigate_to_practice_map_select(cap: WindowCapture, ocr: RapidOCR, executor: LiveExecutor) -> None:
    """Navigate from Main Menu / Promo Popup / Defeat / Submenu into Practice Mode map select."""
    for attempt in range(18):
        executor._guard()
        fr, rc = cap.grab()
        if fr is None:
            time.sleep(0.5)
            continue
        raw_txt = read_full_menu_text(ocr, fr)
        txt = raw_txt.replace(" ", "")
        if "selectmap" in txt or ("training" in txt and "confirm" in txt):
            return
        if "leavethegame" in txt or ("quitbloons" in txt and "no" in txt):
            print("[NAV] Dismissing Quit Game modal -> NO...", flush=True)
            click_uv(0.38, 0.68, 1.2)
        elif "defeat" in txt or ("home" in txt and "upgrades" in txt):
            print("[NAV] Defeat screen -> Home...", flush=True)
            click_uv(0.25, 0.90, 2.2)
        elif "enjoyingbloons" in txt or "getit" in txt or "moregames" in txt:
            print("[NAV] Dismissing Ninja Kiwi promo popup...", flush=True)
            click_uv(0.22, 0.91, 1.2)
        elif "quickplay" in txt or "socialplay" in txt or "battlestv" in txt:
            print("[NAV] Main Menu -> Quick Play...", flush=True)
            click_uv(0.50, 0.47, 1.4)
        elif "battleschool" in txt or "assaultmode" in txt or "battlearenas" in txt:
            print("[NAV] Quick Play -> Battle School...", flush=True)
            click_uv(0.49, 0.80, 1.4)
        elif "sandbox" in txt or ("practice" in txt and "tutorial" in txt):
            print("[NAV] Battle School -> Practice...", flush=True)
            click_uv(0.49, 0.675, 1.6)
        elif "choosetowers" in txt or "towersloadout" in txt:
            print("[NAV] Tower select -> Back to map select...", flush=True)
            click_uv(0.11, 0.90, 1.2)
        elif "quit?" in txt or "incomeboost" in txt:
            print("[NAV] In-game -> Surrender...", flush=True)
            click_uv(0.495, 0.960, 0.6)
            click_uv(0.620, 0.680, 2.2)
        elif "surrender" in txt and "yes" in txt:
            click_uv(0.620, 0.680, 2.2)
        elif "back" in txt and ("bloons" in txt or "towers" in txt or "powers" in txt):
            print(f"[NAV] Unexpected submenu ({raw_txt[:50]!r}) -> Back...", flush=True)
            click_uv(0.12, 0.90, 1.4)
        else:
            print(f"[NAV] Waiting (OCR={raw_txt[:70]!r})...", flush=True)
            time.sleep(0.8)
    raise RuntimeError("Failed to navigate to Practice Mode map select!")


def map_matches(ocr_label: str, target_name: str) -> bool:
    got = ocr_label.strip().lower()
    tgt = target_name.strip().lower()
    if not got:
        return False
    aliases = OCR_ALIASES.get(tgt, [tgt])
    for al in aliases:
        if got == al or al in got:
            return True
        if difflib.SequenceMatcher(None, got, al).ratio() >= 0.78:
            return True
    return False


def select_map_in_carousel(cap: WindowCapture, ocr: RapidOCR, executor: LiveExecutor, target_name: str) -> None:
    """Cycle Practice map carousel until OCR matches `target_name`."""
    for step in range(65):
        executor._guard()
        fr, _ = cap.grab()
        if fr is None:
            time.sleep(0.2)
            continue
        h, w = fr.shape[:2]
        crop = fr[int(h * 0.235) : int(h * 0.292), int(w * 0.405) : int(w * 0.595)]
        txt = ocr_text(ocr, crop)
        if map_matches(txt, target_name):
            print(f"[CAROUSEL] Matched '{target_name}' (OCR='{txt}') after {step} clicks", flush=True)
            return
        click_uv(0.573, 0.180, settle_s=0.18)
    raise RuntimeError(f"Could not find map '{target_name}' in 60 Practice carousel clicks!")


def check_map_has_water(frame: np.ndarray) -> bool:
    """Detect whether Buccaneer icon (Page 1, Row 1 Col 3) has a bright red X (dry map)."""
    h, w = frame.shape[:2]
    crop = frame[int(h * 0.655) : int(h * 0.745), int(w * 0.388) : int(w * 0.442)]
    b = crop[:, :, 0].astype(np.int16)
    g = crop[:, :, 1].astype(np.int16)
    r = crop[:, :, 2].astype(np.int16)
    red_x_frac = float(np.mean((r > 180) & ((r - g) > 120) & ((r - b) > 120)))
    has_water = red_x_frac < 0.055
    print(f"[TOWERS] Buccaneer red-X frac={red_x_frac:.3f} -> has_water={has_water}", flush=True)
    return has_water


def calibrate_single_map(
    cap: WindowCapture,
    ocr: RapidOCR,
    executor: LiveExecutor,
    map_name: str,
    track_seconds: float = 28.0,
    grid_step: int = 16,
    fresh: bool = False,
    max_attempts: int = 7,
    edges_only: bool = False,
) -> None:
    slug = slugify(map_name)
    if fresh:
        clear_map_ckpt(slug)

    MAPS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    MAPS_CALIB_DIR.mkdir(parents=True, exist_ok=True)
    bg_path = MAPS_CALIB_DIR / f"{slug}_left.png"

    clean_bg = None
    ai_lanes: List[np.ndarray] = []
    sent_lanes: List[np.ndarray] = []
    target_rbs = 15.0
    has_water = False
    land_4px = None
    water_4px = None
    top_spots: List[Tuple[float, float]] = []

    for attempt in range(1, max_attempts + 1):
        cache_dir, state = load_map_ckpt(slug)
        resuming = bool(state.get("track_done"))
        print(f"\n============================================================", flush=True)
        print(
            f"AUTO-CALIBRATING: {map_name} ({slug}) [attempt {attempt}/{max_attempts}"
            f"{' — RESUMING FROM CKPT' if resuming else ''}]",
            flush=True,
        )
        print(f"============================================================", flush=True)

        navigate_to_practice_map_select(cap, ocr, executor)
        select_map_in_carousel(cap, ocr, executor, map_name)

        # Confirm map -> wait for tower-select slide animation
        click_uv(0.880, 0.900, settle_s=1.6)
        fr_tow, _ = cap.grab()
        has_water = check_map_has_water(fr_tow) if fr_tow is not None else bool(state.get("has_water", False))

        # Slot 1 = Dart Monkey (land probe), Slot 2 = Buccaneer (water) or Tack (dry), Slot 3 = Wizard (invincible defender!)
        click_uv(0.232, 0.575, settle_s=0.22)  # Dart (Row 0, Col 0)
        if has_water:
            click_uv(0.415, 0.700, settle_s=0.22)  # Buccaneer (Row 1, Col 3)
        else:
            click_uv(0.232, 0.700, settle_s=0.22)  # Tack (Row 1, Col 0)
        click_uv(0.415, 0.575, settle_s=0.22)      # Wizard (Row 0, Col 3 — pops Leads + Camos + Groups!)

        # Hit READY! and dismiss Practice Mode popup
        click_uv(0.880, 0.900, settle_s=2.2)
        click_uv(0.620, 0.680, settle_s=0.3)

        # 1 & 2. Clean 480x640 background + R1 AI Red bloon track(s) (or load directly from checkpoint!)
        ckpt_bg_path = cache_dir / "bg.png"
        if state.get("track_done") and ckpt_bg_path.exists() and state.get("ai_lanes"):
            clean_bg = cv2.imread(str(ckpt_bg_path))
            ai_lanes = [np.array(wp, dtype=np.float32) for wp in state["ai_lanes"]]
            sent_lanes = [np.array(wp, dtype=np.float32) for wp in state.get("sent_lanes", state["ai_lanes"])]
            target_rbs = float(state.get("target_rbs", 15.0))
            cv2.imwrite(str(bg_path), clean_bg)
            print(
                f"[CKPT] Loaded clean BG + {len(ai_lanes)} lane(s) (RBS={target_rbs:.2f}s) from cache — skipping track recording!",
                flush=True,
            )
        else:
            clean_bg, _ = capture_clean_bg(cap, n_frames=5, delay_s=0.04)
            cv2.imwrite(str(bg_path), clean_bg)
            cache_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(ckpt_bg_path), clean_bg)
            print(f"[BG] Saved clean 480x640 background -> {bg_path}", flush=True)

            ai_lanes, target_rbs = record_bloon_tracks(
                cap, clean_bg, executor, duration_s=track_seconds, color="red"
            )
            if not ai_lanes:
                raise RuntimeError(f"No complete AI Red bloon track detected on {map_name}!")
            sent_lanes = [wp.copy() for wp in ai_lanes]
            state.update(
                {
                    "map_name": map_name,
                    "slug": slug,
                    "has_water": bool(has_water),
                    "track_done": True,
                    "target_rbs": float(target_rbs),
                    "ai_lanes": [wp.tolist() for wp in ai_lanes],
                    "sent_lanes": [wp.tolist() for wp in sent_lanes],
                }
            )
            save_map_ckpt(cache_dir, state)
            print(f"[CKPT] Saved BG + {len(ai_lanes)} lane(s) (RBS={target_rbs:.2f}s) -> {cache_dir}", flush=True)

        # 3. Drop Spike #1 at exit right away (Spikes #2 & #3 drop after L0 & L1 to respect the 5s spike cooldown!)
        drop_free_exit_spikes(cap, executor, ai_lanes, count=1)

        # 4. Adaptive 4px quadtree sweep for Land (Dart, slot 1) with checkpoint/resume
        land_was_done = (state.get("land_stage") == "done") and (not edges_only)
        land_4px, alive = sweep_quadtree_4px(
            cap,
            clean_bg,
            executor,
            slot_idx=1,
            lanes=ai_lanes,
            label="Dart (Land)",
            use_temp_defender=True,
            defender_slot=3,
            ckpt_dir=cache_dir,
            ckpt_key="land",
            edges_only=(edges_only and attempt == 1),
        )
        land_ran_this_match = not land_was_done

        # Refine top-24 Pareto Dart spots to exact 1px track-hugging pixels (with 2px safe margin & resume)!
        _, state = load_map_ckpt(slug)
        if state.get("land_stage") == "done":
            if state.get("top_spots_raw"):
                top_spots_raw = [(float(p[0]), float(p[1])) for p in state["top_spots_raw"]]
            else:
                top_spots_raw = compute_top_dart_spots(land_4px, ai_lanes, n_spots=24)
                state["top_spots_raw"] = [[float(p[0]), float(p[1])] for p in top_spots_raw]
                save_map_ckpt(cache_dir, state)
            if alive and top_spots_raw:
                top_spots, refine_ok = refine_spots_1px_live(
                    cap, clean_bg, executor, top_spots_raw, ai_lanes, slot_idx=1, land_4px=land_4px, ckpt_dir=cache_dir
                )
                if not refine_ok:
                    alive = False
            else:
                top_spots = top_spots_raw

        if has_water and alive and state.get("land_stage") == "done":
            # If Land ran this match, our relocated 2-2 Wizard is already defending on land;
            # if this match resumed specifically for Water, place a fresh temp Wizard on already-known land!
            water_4px, alive = sweep_quadtree_4px(
                cap,
                clean_bg,
                executor,
                slot_idx=2,
                lanes=ai_lanes,
                exclude_mask_4px=land_4px,
                label="Buccaneer (Water)",
                use_temp_defender=(not land_ran_this_match),
                defender_slot=3,
                land_mask_for_defender=land_4px,
                ckpt_dir=cache_dir,
                ckpt_key="water",
            )
        elif not has_water:
            water_4px = np.zeros_like(land_4px)

        _, state = load_map_ckpt(slug)
        land_done = state.get("land_stage") == "done"
        refine_done = bool(state.get("refine_done")) or (not top_spots)
        water_done = (not has_water) or (state.get("water_stage") == "done")
        if land_done and refine_done and water_done:
            break
        print(
            f"[RESUME] {map_name} checkpointed (land={state.get('land_stage')}, refine={refine_done}, "
            f"water={state.get('water_stage')}); starting fresh match to finish remaining cells!",
            flush=True,
        )

    assert clean_bg is not None and land_4px is not None
    if water_4px is None:
        water_4px = np.zeros_like(land_4px)

    # 5. Write terrain LUT, TOML, and verification PNG
    terrain_lut = rasterize_terrain_lut_4px(land_4px, water_4px, ai_lanes)
    terrain_path = MAPS_CALIB_DIR / f"{slug}_terrain.png"
    cv2.imwrite(str(terrain_path), terrain_lut)

    xs_4 = np.arange(2, 480, 4, dtype=np.int32)
    ys_4 = np.arange(2, 640, 4, dtype=np.int32)
    toml_path = MAPS_DATA_DIR / f"{slug}.toml"
    write_map_toml(
        toml_path,
        map_name,
        slug,
        ai_lanes,
        sent_lanes,
        target_rbs,
        xs_4,
        ys_4,
        land_4px,
        water_4px,
        f"calibration/maps/{slug}_terrain.png",
        priority_spots=top_spots,
    )

    verify_path = MAPS_CALIB_DIR / f"{slug}_verify.png"
    render_verify_image(
        clean_bg, terrain_lut, ai_lanes, sent_lanes, map_name, target_rbs, verify_path, priority_spots=top_spots
    )

    land_pct = 100.0 * float((terrain_lut == TERRAIN_LAND).mean())
    water_pct = 100.0 * float((terrain_lut == TERRAIN_WATER).mean())
    print(
        f"[OK] {map_name}: RBS={target_rbs:.2f}s | lanes={len(ai_lanes)} | "
        f"land={land_pct:.1f}% | water={water_pct:.1f}% -> {verify_path}",
        flush=True,
    )

    # 6. Surrender cleanly back to menu
    click_uv(0.495, 0.960, settle_s=0.6)  # Quit?
    click_uv(0.620, 0.680, settle_s=2.4)  # YES


def main() -> None:
    ap = argparse.ArgumentParser(description="Autonomous Batch BTDB1 Map Calibrator")
    ap.add_argument(
        "--maps",
        default="Offside,Indoor Pools",
        help="Comma-separated list of BTDB1 map names to calibrate",
    )
    ap.add_argument("--track-seconds", type=float, default=34.0)
    ap.add_argument("--grid-step", type=int, default=16)
    ap.add_argument("--skip-existing", action="store_true", help="Skip maps whose data/maps/<slug>.toml already exists")
    ap.add_argument("--fresh", action="store_true", help="Discard any cached checkpoint for target map(s) and start fresh")
    ap.add_argument("--edges-only", action="store_true", help="Preserve cached interior Land cells and re-sweep ONLY outer rims + curved HUD borders (~90s/map)")
    args = ap.parse_args()

    map_list = [m.strip() for m in args.maps.split(",") if m.strip()]
    ocr = RapidOCR()
    cap = WindowCapture()
    executor = LiveExecutor(dry_run=False)

    # Prevent Windows display sleep AND screensaver/idle lock during unattended calibration
    # (SetCursorPos alone does NOT reset Windows GetLastInputInfo(); a 0px MOUSEEVENTF_MOVE does!)
    ES_CONTINUOUS = 0x80000000
    ES_SYSTEM_REQUIRED = 0x00000001
    ES_DISPLAY_REQUIRED = 0x00000002
    _stop_awake = threading.Event()

    def _keep_awake_loop() -> None:
        while not _stop_awake.wait(20.0):
            ctypes.windll.kernel32.SetThreadExecutionState(
                ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED
            )
            ctypes.windll.user32.mouse_event(0x0001, 0, 0, 0, 0)

    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
    ctypes.windll.user32.mouse_event(0x0001, 0, 0, 0, 0)
    _awake_thr = threading.Thread(target=_keep_awake_loop, daemon=True)
    _awake_thr.start()

    try:
        for m in map_list:
            slug = slugify(m)
            if args.skip_existing and (MAPS_DATA_DIR / f"{slug}.toml").exists():
                print(f"[SKIP] {m} ({slug}.toml already exists)", flush=True)
                continue
            calibrate_single_map(
                cap,
                ocr,
                executor,
                m,
                track_seconds=args.track_seconds,
                grid_step=args.grid_step,
                fresh=args.fresh,
                edges_only=args.edges_only,
            )
    except KillSwitchTriggered as e:
        print(f"\n[ABORTED] {e}", flush=True)
    finally:
        _stop_awake.set()
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
        cap.close()


if __name__ == "__main__":
    main()
