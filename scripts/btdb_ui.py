import ctypes
from ctypes import wintypes
import subprocess
import sys
import time
import cv2
import numpy as np

ctypes.windll.user32.SetProcessDPIAware()
user32 = ctypes.windll.user32

SW_RESTORE = 9
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004


def get_btdb_client_rect():
    hwnd = user32.FindWindowW(None, "Bloons TD Battles")
    if not hwnd:
        raise RuntimeError("Bloons TD Battles window not found")
    crect = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(crect))
    pt = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(pt))
    left, top, w, h = int(pt.x), int(pt.y), int(crect.right), int(crect.bottom)
    target_aspect = 16.0 / 9.0
    cur_aspect = w / float(max(1, h))
    if cur_aspect > target_aspect + 0.002:
        eff_w = int(round(h * target_aspect))
        left += (w - eff_w) // 2
        w = eff_w
    elif cur_aspect < target_aspect - 0.002:
        eff_h = int(round(w / target_aspect))
        top += (h - eff_h) // 2
        h = eff_h
    return hwnd, left, top, w, h


def click_uv(u: float, v: float, settle_s: float = 0.8):
    hwnd, cx, cy, cw, ch = get_btdb_client_rect()
    if user32.IsIconic(hwnd):
        user32.ShowWindow(hwnd, SW_RESTORE)
    user32.SetForegroundWindow(hwnd)
    time.sleep(0.15)
    sx = int(cx + cw * u)
    sy = int(cy + ch * v)
    user32.SetCursorPos(sx, sy)
    time.sleep(0.05)
    user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
    time.sleep(0.04)
    user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
    time.sleep(settle_s)
    print(f"Clicked uv=({u:.3f},{v:.3f}) -> screen=({sx},{sy})")


def snap(out_path: str, with_grid: bool = True):
    raw_path = out_path + ".raw.png"
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "gdigrab", "-i", "title=Bloons TD Battles",
            "-frames:v", "1", "-update", "1", raw_path,
        ],
        check=False,
    )
    img = cv2.imread(raw_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError("Failed capturing window frame")
    if img.shape[2] == 4:
        # Game renders in top-left logical surface; ignore stray cursor pixels outside dense alpha region
        alpha = img[:, :, 3] > 0
        row_cov = np.mean(alpha, axis=1)
        col_cov = np.mean(alpha, axis=0)
        w = int(np.where(col_cov > 0.2)[0].max()) + 1
        h = int(np.where(row_cov > 0.2)[0].max()) + 1
        crop = img[:h, :w, :3].copy()
    else:
        crop = img.copy()
        h, w = crop.shape[:2]

    if with_grid:
        for i in range(1, 10):
            x = int(w * i / 10)
            y = int(h * i / 10)
            cv2.line(crop, (x, 0), (x, h), (0, 255, 255), 1)
            cv2.line(crop, (0, y), (w, y), (0, 255, 255), 1)
            cv2.putText(crop, f"0.{i}", (x + 3, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            cv2.putText(crop, f"0.{i}", (5, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    cv2.imwrite(out_path, crop)
    print(f"Saved {out_path} ({w}x{h})")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "click":
        u, v = float(sys.argv[2]), float(sys.argv[3])
        out = sys.argv[4] if len(sys.argv) > 4 else "calibration/btdb_step.png"
        settle = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
        click_uv(u, v, settle)
        snap(out, with_grid=True)
    elif cmd == "snap":
        out = sys.argv[2] if len(sys.argv) > 2 else "calibration/btdb_step.png"
        snap(out, with_grid=True)
