import ctypes
from ctypes import wintypes
import math
import subprocess
import time
import cv2
import numpy as np
from scripts.btdb_ui import click_uv, get_btdb_client_rect, snap, SW_RESTORE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP

user32 = ctypes.windll.user32

# Verified from live Offside 480x640 template match inside 1506x851 rendered surface:
# left half-field bbox in rendered 1506x851 pixels: x=222, y=0, w=525, h=700
FIELD_X = 222.0
FIELD_Y = 0.0
FIELD_W = 525.0
FIELD_H = 700.0
RENDER_W = 1506.0
RENDER_H = 851.0


def canonical_to_uv(cx: float, cy: float):
    rx = FIELD_X + (cx / 480.0) * FIELD_W
    ry = FIELD_Y + (cy / 640.0) * FIELD_H
    return rx / RENDER_W, ry / RENDER_H


def move_uv(u: float, v: float):
    hwnd, cx, cy, cw, ch = get_btdb_client_rect()
    user32.ShowWindow(hwnd, SW_RESTORE)
    user32.SetForegroundWindow(hwnd)
    sx = int(cx + cw * u)
    sy = int(cy + ch * v)
    user32.SetCursorPos(sx, sy)
    time.sleep(0.06)


def grab_clean_render():
    raw_path = "calibration/_probe_raw.png"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "gdigrab", "-i", "title=Bloons TD Battles",
            "-frames:v", "1", "-update", "1", raw_path,
        ],
        check=False,
    )
    img = cv2.imread(raw_path, cv2.IMREAD_UNCHANGED)
    return img[:int(RENDER_H), :int(RENDER_W), :3].copy()


def is_preview_blocked(cx: float, cy: float, tower_uv) -> bool:
    """Picks up tower from shop, hovers at canonical (cx, cy), checks if placement circle is RED."""
    # Cancel any held tower first via right-click / clicking HUD corner
    u_shop, v_shop = tower_uv
    click_uv(u_shop, v_shop, settle_s=0.12)
    u, v = canonical_to_uv(cx, cy)
    move_uv(u, v)
    time.sleep(0.12)
    frame = grab_clean_render()

    # Inspect ring around (rx, ry) in rendered coords (radius ~20..50px)
    rx = int(FIELD_X + (cx / 480.0) * FIELD_W)
    ry = int(FIELD_Y + (cy / 640.0) * FIELD_H)
    patch = frame[max(0, ry - 45):min(int(RENDER_H), ry + 45), max(0, rx - 45):min(int(RENDER_W), rx + 45)]
    b = patch[:, :, 0].astype(np.float32)
    g = patch[:, :, 1].astype(np.float32)
    r = patch[:, :, 2].astype(np.float32)
    # Red blocked preview circle has strong red pixels (r > 155 and r - g > 55)
    red_frac = float(np.mean((r > 145) & ((r - g) > 50)))
    # Release without placing by right clicking
    user32.mouse_event(0x0008, 0, 0, 0, 0)  # RIGHTDOWN
    time.sleep(0.03)
    user32.mouse_event(0x0010, 0, 0, 0, 0)  # RIGHTUP
    time.sleep(0.08)
    return red_frac > 0.12


def enter_offside_practice():
    offside = cv2.imread("calibration/offside_left.png")
    offside_small = cv2.resize(offside, (110, 145))

    found = False
    for step in range(70):
        snap("calibration/_map_pick.png", with_grid=False)
        img = cv2.imread("calibration/_map_pick.png")
        h, w = img.shape[:2]
        roi = img[int(h * 0.08):int(h * 0.29), int(w * 0.40):int(w * 0.59)]
        roi_left = cv2.resize(roi[:, :roi.shape[1] // 2], (110, 145))
        score = float(cv2.matchTemplate(roi_left, offside_small, cv2.TM_CCOEFF_NORMED)[0, 0])
        b, g, r = roi_left.mean(axis=(0, 1))
        if score > 0.30 and g > r + 25 and g > b + 60:
            print(f"Found Offside at step {step} (score={score:.3f})", flush=True)
            found = True
            break
        click_uv(0.573, 0.175, settle_s=0.25)

    if not found:
        raise RuntimeError("Could not find Offside in Practice Mode map list")

    # Confirm map
    click_uv(0.88, 0.90, settle_s=1.2)
    # Select Dart Monkey, flip page, select Farm & Ace, hit Ready
    click_uv(0.23, 0.56, settle_s=0.4)
    click_uv(0.455, 0.64, settle_s=0.5)
    click_uv(0.41, 0.70, settle_s=0.4)
    click_uv(0.35, 0.70, settle_s=0.4)
    click_uv(0.88, 0.90, settle_s=2.2)
    # Dismiss Practice Mode OK popup
    click_uv(0.62, 0.68, settle_s=0.6)
    print("Entered live Offside Practice Mode!", flush=True)


def measure_range_circle(dart_cx: float, dart_cy: float):
    # Grab clean background before placing dart
    bg = grab_clean_render()
    # Place Dart Monkey at (dart_cx, dart_cy)
    click_uv(0.215, 0.875, settle_s=0.15)
    u, v = canonical_to_uv(dart_cx, dart_cy)
    click_uv(u, v, settle_s=0.25)
    # Click the placed Dart to show its range circle & upgrade bar
    click_uv(u, v, settle_s=0.35)
    sel = grab_clean_render()
    cv2.imwrite("calibration/dart_selected_range.png", sel)

    # Measure radial brightness increase around (rx, ry) in rendered pixels
    rx = FIELD_X + (dart_cx / 480.0) * FIELD_W
    ry = FIELD_Y + (dart_cy / 640.0) * FIELD_H
    diff = np.mean(sel.astype(np.float32) - bg.astype(np.float32), axis=2)

    # Sample radial profile at distances r_canon in [20..180]
    radii = np.arange(20, 175, 1.0)
    vals = []
    angles = np.linspace(0, 2 * math.pi, 72, endpoint=False)
    for rc in radii:
        rr = rc * (FIELD_W / 480.0)
        xs = np.clip((rx + rr * np.cos(angles)).astype(np.int32), 0, int(RENDER_W) - 1)
        ys = np.clip((ry + rr * np.sin(angles)).astype(np.int32), 45, int(FIELD_H) - 1)
        vals.append(float(np.median(diff[ys, xs])))
    vals = np.array(vals)
    # Sharpest negative gradient = outer edge of translucent white range circle!
    grad = np.diff(vals)
    edge_idx = int(np.argmin(grad[35:])) + 35
    measured_range = float(radii[edge_idx])
    print(f"Measured 0-0 Dart range radius: {measured_range:.1f} px (canonical 480x640)", flush=True)
    return measured_range


def binary_search_track_dist(tower_name: str, tower_uv):
    """Binary search perpendicular to straight track segment P2(282.1,171.0) -> P3(390.2,390.9)."""
    ax, ay = 282.1, 171.0
    bx, by = 390.2, 390.9
    # Midpoint on segment
    mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)  # (336.15, 280.95)
    dx, dy = bx - ax, by - ay
    seg_len = math.hypot(dx, dy)
    # Unit normal pointing down-left into open green grass (negative x, positive y)
    nx, ny = -dy / seg_len, dx / seg_len
    if nx > 0:
        nx, ny = -nx, -ny

    lo, hi = 12.0, 75.0
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        px = mx + nx * mid
        py = my + ny * mid
        blocked = is_preview_blocked(px, py, tower_uv)
        if blocked:
            lo = mid
        else:
            hi = mid
    dist = 0.5 * (lo + hi)
    print(f"[{tower_name}] Exact track-center clearance distance: {dist:.2f} px", flush=True)
    return dist


def binary_search_dart_to_dart(anchor_x: float, anchor_y: float):
    lo, hi = 10.0, 55.0
    for _ in range(8):
        mid = 0.5 * (lo + hi)
        blocked = is_preview_blocked(anchor_x + mid, anchor_y, (0.215, 0.875))
        if blocked:
            lo = mid
        else:
            hi = mid
    d = 0.5 * (lo + hi)
    print(f"[Dart-to-Dart] Exact center-to-center distance: {d:.2f} px -> r_dart = {d/2.0:.2f} px", flush=True)
    return d / 2.0


def main():
    enter_offside_practice()

    # 1. Place anchor Dart Monkey at open turf (195, 240) and measure its exact range circle
    r_range = measure_range_circle(195.0, 240.0)

    # Deselect dart by clicking empty spot far away
    u_desel, v_desel = canonical_to_uv(80.0, 120.0)
    click_uv(u_desel, v_desel, settle_s=0.15)

    # 2. Measure exact Dart-to-Dart footprint radius (2 * r_dart)
    r_dart = binary_search_dart_to_dart(195.0, 240.0)

    # 3. Measure exact Dart-to-Track clearance => solves track_collision_half_width!
    d_track_dart = binary_search_track_dist("DartMonkey", (0.215, 0.875))
    track_hw = d_track_dart - r_dart
    print(f"=> Solved track_collision_half_width = {track_hw:.2f} px", flush=True)

    # 4. Wait until we have >= $1,100 cash (starts $650 - $200 = $450, +$75/6s => ~52s, OR buy Ace first at $850!)
    # Wait ~32s for $850 -> probe Monkey Ace
    print("Waiting 32s for Monkey Ace ($850) cash...", flush=True)
    time.sleep(32.0)
    d_track_ace = binary_search_track_dist("MonkeyAce", (0.330, 0.875))
    r_ace = d_track_ace - track_hw
    print(f"=> Solved r_ace = {r_ace:.2f} px", flush=True)

    # Wait ~22s more for Banana Farm ($1,100) -> probe Banana Farm
    print("Waiting 22s for Banana Farm ($1,100) cash...", flush=True)
    time.sleep(22.0)
    d_track_farm = binary_search_track_dist("BananaFarm", (0.273, 0.875))
    r_farm = d_track_farm - track_hw
    print(f"=> Solved r_farm = {r_farm:.2f} px", flush=True)

    print("\n=== EMPIRICAL CALIBRATION SUMMARY (480x640 canonical) ===")
    print(f"dart_base_range            = {r_range:.2f}")
    print(f"track_collision_half_width = {track_hw:.2f}")
    print(f"dart_footprint_radius      = {r_dart:.2f}")
    print(f"ace_footprint_radius       = {r_ace:.2f}")
    print(f"farm_footprint_radius      = {r_farm:.2f}")


if __name__ == "__main__":
    main()
