"""
Live BTDB1 RL Training Telemetry Dashboard (SSE Streaming + Multi-Run Console).

Auto-discovers active and recent training runs from:
  1. logs/runs/*.json (written per-process by rl/train_ppo.py — supports simultaneous parallel runs!)
  2. Multi-stage / sequential batch logs in logs/*.log or T3/Antigravity task logs
     (used only when no recent JSON run is active, or when a newer log block is actively RUNNING)
  3. logs/current_run.json (single-run fallback)

Usage:
  .venv\\Scripts\\python.exe tools/training_dashboard.py --render
  .venv\\Scripts\\python.exe tools/training_dashboard.py --serve --open
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import threading
import time
from urllib.parse import parse_qs, urlparse
import webbrowser

ROOT = Path(__file__).resolve().parent.parent
STATUS_JSON = ROOT / "logs" / "current_run.json"
RUNS_DIR = ROOT / "logs" / "runs"
DEFAULT_OUT = ROOT / "logs" / "training_dashboard.html"
ASSETS_DIR = ROOT / "tools" / "dashboard_assets"

PWA_MANIFEST = json.dumps({
    "id": "/",
    "name": "BTDB1 Training Telemetry",
    "short_name": "BTDB1",
    "description": "Live BTDB1 RL training telemetry and win-rate curves.",
    "start_url": "/",
    "scope": "/",
    "display": "standalone",
    "background_color": "#0c0e12",
    "theme_color": "#0c0e12",
    "icons": [
        {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any"},
        {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any"},
        {"src": "/icon-512-maskable.png", "sizes": "512x512", "type": "image/png", "purpose": "maskable"},
    ],
}).encode("utf-8")

PWA_SW_JS = r"""const CACHE = 'btdb1-dash-v1';
const SHELL = ['/', '/manifest.webmanifest', '/icon-192.png', '/icon-512.png', '/icon-512-maskable.png'];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE).then((c) => c.addAll(SHELL).catch(() => {})).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k)))
    ).then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const req = event.request;
  if (req.method !== 'GET') return;
  const url = new URL(req.url);
  if (url.origin !== self.location.origin) return;
  // Never intercept live SSE stream or API calls
  if (url.pathname.startsWith('/api/')) return;

  if (req.mode === 'navigate') {
    event.respondWith(
      fetch(req)
        .then((res) => {
          const copy = res.clone();
          caches.open(CACHE).then((c) => c.put('/', copy)).catch(() => {});
          return res;
        })
        .catch(() => caches.match('/'))
    );
    return;
  }

  event.respondWith(
    caches.match(req).then((cached) => cached || fetch(req).then((res) => {
      if (res.ok) {
        const copy = res.clone();
        caches.open(CACHE).then((c) => c.put(req, copy)).catch(() => {});
      }
      return res;
    }))
  );
});
""".encode("utf-8")

LINE_RE = re.compile(
    r"\[(LEAGUE|EXPLOIT|CURRIC)\]\s+upd=\s*(\d+)/(\d+)\s*\|\s*steps=\s*(\d+)\s*\|\s*"
    r"SPS=\s*([\d.]+)\s*\(\s*([\d.]+)x RT\)\s*\|\s*win=\s*([\d.]+)%\s*\|\s*"
    r"avgR=\s*([\d.]+)\s*\|\s*pg=\s*([+-]?[\d.]+)\s+vf=\s*([\d.]+)\s+ent=\s*([\d.]+)"
)
ENV_RE = re.compile(r"num_envs=(\d+).*?learners=(\d+).*?frame_skip=(\d+),\s*drill_mix=(\w+)")
RESUME_RE = re.compile(r"Resumed from (\S+) at update (\d+)")
TARGET_RE = re.compile(r"EXPLOITER MODE: frozen target = (\S+)\s*\([^)]*?hidden=(\d+),\s*gru=(\d+)")
HIDDEN_ARGS_RE = re.compile(r"--hidden\s+(\d+)\s+--gru-dim\s+(\d+)")
RUN_NAME_RE = re.compile(r"--run-name\s+(?:\"([^\"]+)\"|'([^']+)'|(\S+))")
BANNER_RE = re.compile(r"^===\s*(.+?)\s*===$", re.M)
EXPORT_RE = re.compile(r"Exported GRU-AI eval replay")
START_MARKER = "Training Recurrent GRU-PPO"

# v4 Spatial DFA trainer (rl/train_spatial.py) log patterns
SPATIAL_LINE_RE = re.compile(
    r"^upd=\s*(\d+)\s*\|\s*sps=\s*([\d.]+)k\s*\|\s*ep=\s*(\d+)\s+WR=\s*([\d.]+)%\s+avgR=\s*([\d.]+)\s*\|\s*"
    r"pg=\s*([+-]?[\d.]+)\s+vf=\s*([\d.]+)\s+kl=\s*([\d.]+)\s*\|\s*"
    r"entT=\s*([\d.]+)\s+entC=\s*([\d.]+)\s+entF=\s*([\d.]+)",
    re.M,
)
SPATIAL_START_RE = re.compile(r"\[SPATIAL-PPO\]\s+(?:Loaded|Fresh)\b")
SPATIAL_LOADED_RE = re.compile(r"\[SPATIAL-PPO\]\s+Loaded\s+(\S+)\s+\(start_upd=(\d+),\s*hidden=(\d+)/(\d+),\s*ptr=(\d+)\)")
SPATIAL_FRESH_RE = re.compile(r"\[SPATIAL-PPO\]\s+Fresh\s+\S+\s+\([^)]*?hidden=(\d+)/(\d+),\s*ptr=(\d+)\)")
SPATIAL_ENVS_RE = re.compile(r"\[SPATIAL-PPO\]\s+envs=(\d+)\s+\(ext_p1=(\d+)\),\s*mode=(\d+),\s*drills=(\w+),\s*league=(\d+)")
SPATIAL_EVAL_RE = re.compile(r"^\[EVAL\]", re.M)
SPATIAL_UPDATES_ARG_RE = re.compile(r"--updates\s+(\d+)")
SPATIAL_ROLLOUT_ARG_RE = re.compile(r"--rollout-steps\s+(\d+)")
SPATIAL_SKIP_ARG_RE = re.compile(r"--frame-skip\s+(\d+)")


def _find_candidate_logs(limit: int = 40) -> list[Path]:
    cands: list[Path] = []
    logs_dir = ROOT / "logs"
    if logs_dir.exists():
        cands.extend(logs_dir.glob("*.log"))
    t3_root = Path(os.environ.get("USERPROFILE", "")) / ".t3" / "userdata" / "providers" / "antigravity"
    if t3_root.exists():
        for p in t3_root.glob("*/antigravity-acp/brain/*/.system_generated/tasks/task-*.log"):
            cands.append(p)
    cands.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)
    return cands[:limit]


def _downsample(history: list[dict], max_points: int = 48) -> list[list[float]]:
    n = len(history)
    if n == 0:
        return []
    if n <= max_points:
        idxs = list(range(n))
    else:
        idxs = [round(i * (n - 1) / (max_points - 1)) for i in range(max_points)]
    out: list[list[float]] = []
    seen = -1
    for i in idxs:
        if i == seen:
            continue
        seen = i
        p = history[i]
        out.append([
            round(float(p.get("steps", 0)), 0),
            round(float(p.get("win", 0.0)), 2),
            round(float(p.get("avgR", 0.0)), 2),
            round(float(p.get("sps", 0.0)) / 1000.0, 1),
        ])
    return out


def _parse_block(path: Path, block: str, prefix_before: str, block_idx: int, is_last: bool, mtime: float) -> dict | None:
    matches = list(LINE_RE.finditer(block))
    if not matches:
        return None

    banners = BANNER_RE.findall(prefix_before)
    run_names = RUN_NAME_RE.findall(prefix_before)
    if banners:
        run_title = banners[-1]
    elif run_names:
        run_title = next((g for g in run_names[-1] if g), path.stem)
    else:
        run_title = f"{path.stem} #{block_idx + 1}" if block_idx > 0 else path.stem

    env_m = ENV_RE.search(block)
    num_envs = int(env_m.group(1)) if env_m else 2048
    learners = int(env_m.group(2)) if env_m else 2048
    drill_mix = (env_m.group(4) == "True") if env_m else True

    res_m = RESUME_RE.search(block)
    resume_from = res_m.group(1) if res_m else ""
    start_upd = int(res_m.group(2)) if res_m else 1

    tgt_m = TARGET_RE.search(block)
    args_m = HIDDEN_ARGS_RE.findall(prefix_before)
    if tgt_m:
        arch = f"{tgt_m.group(2)}/{tgt_m.group(3)}"
    elif args_m:
        arch = f"{args_m[-1][0]}/{args_m[-1][1]}"
    elif "768" in run_title or "768" in resume_from:
        arch = "768/512"
    else:
        arch = "512/384"

    low = (run_title + " " + resume_from).lower()
    if "oldschool" in low:
        data_dir = "data_oldschool"
    elif "v3" in low:
        data_dir = "data (v3 Multi-Map)"
    elif "boost" in low or "exp" in low:
        data_dir = "data (Boosts-Only)"
    else:
        data_dir = "data"

    history = [
        {
            "upd": int(m.group(2)),
            "steps": int(m.group(4)),
            "sps": float(m.group(5)),
            "x_rt": float(m.group(6)),
            "win": float(m.group(7)),
            "avgR": float(m.group(8)),
            "pg": float(m.group(9)),
            "vf": float(m.group(10)),
            "ent": float(m.group(11)),
        }
        for m in matches
    ]

    last_m = matches[-1]
    phase = last_m.group(1)
    cur_upd = int(last_m.group(2))
    tot_upd = int(last_m.group(3))
    latest = history[-1]
    steps_per_upd = learners * 64
    run_upds_done = max(1, cur_upd - start_upd + 1)
    run_upds_total = max(1, tot_upd - start_upd + 1)
    target_steps = run_upds_total * steps_per_upd
    elapsed_s = latest["steps"] / max(1.0, latest["sps"])
    rem_steps = max(0, target_steps - latest["steps"])

    completed = bool(EXPORT_RE.search(block)) or (cur_upd >= tot_upd) or (not is_last)
    stale = (not completed) and ((time.time() - mtime) > 180.0)
    status = "COMPLETED" if completed else ("IDLE" if stale else "RUNNING")
    eta_s = 0.0 if completed else (rem_steps / max(1.0, latest["sps"]))

    return {
        "id": f"log:{path.stem}:{block_idx}",
        "title": run_title,
        "source": str(path),
        "status": status,
        "updated_at": mtime if is_last else (mtime - 1.0 - (10 - min(10, block_idx)) * 0.01),
        "elapsed_s": round(elapsed_s, 1),
        "eta_s": round(eta_s, 1),
        "phase": phase,
        "data_dir": data_dir,
        "resume": resume_from,
        "exploiter_target": tgt_m.group(1) if tgt_m else "",
        "arch": arch,
        "num_envs": num_envs,
        "learners": learners,
        "sim2real": "SIM-TO-REAL" in block,
        "drill_mix": drill_mix,
        "start_update": start_upd,
        "update": cur_upd,
        "total_updates": tot_upd,
        "progress_pct": round(100.0 * min(1.0, run_upds_done / run_upds_total), 2),
        "steps": latest["steps"],
        "target_steps": target_steps,
        "latest": latest,
        "history": history[-400:],
    }


def _parse_spatial_block(path: Path, block: str, prefix_before: str, block_idx: int, is_last: bool, mtime: float) -> dict | None:
    matches = list(SPATIAL_LINE_RE.finditer(block))
    if not matches:
        return None

    loaded_m = SPATIAL_LOADED_RE.search(block)
    fresh_m = SPATIAL_FRESH_RE.search(block)
    envs_m = SPATIAL_ENVS_RE.search(block)
    run_names = RUN_NAME_RE.findall(prefix_before)

    resume_from = loaded_m.group(1) if loaded_m else ""
    start_upd = int(loaded_m.group(2)) if loaded_m else 0
    if loaded_m:
        arch = f"{loaded_m.group(3)}/{loaded_m.group(4)}"
    elif fresh_m:
        arch = f"{fresh_m.group(1)}/{fresh_m.group(2)}"
    else:
        arch = "512/384"

    num_envs = int(envs_m.group(1)) if envs_m else 2048
    drill_mix = (envs_m.group(4) == "True") if envs_m else False

    upd_arg_m = SPATIAL_UPDATES_ARG_RE.findall(prefix_before)
    roll_arg_m = SPATIAL_ROLLOUT_ARG_RE.findall(prefix_before)
    skip_arg_m = SPATIAL_SKIP_ARG_RE.findall(prefix_before)
    rollout_steps = int(roll_arg_m[-1]) if roll_arg_m else 128
    frame_skip = int(skip_arg_m[-1]) if skip_arg_m else 6
    steps_per_upd = num_envs * rollout_steps

    if run_names:
        run_title = next((g for g in run_names[-1] if g), path.stem)
    elif resume_from:
        parent_name = Path(resume_from).parent.name
        slug = parent_name[12:] if parent_name.startswith("checkpoints_") else parent_name
        run_title = f"{slug}_{arch.split('/')[0]}" if slug else f"spatial_{arch.split('/')[0]}"
    else:
        run_title = f"spatial_{arch.split('/')[0]}" + (f" #{block_idx + 1}" if block_idx > 0 else "")

    first_upd = start_upd + 1
    cur_upd = int(matches[-1].group(1))
    if upd_arg_m:
        tot_upd = start_upd + int(upd_arg_m[-1])
    else:
        tot_upd = max(cur_upd, start_upd + 150)

    history = []
    for m in matches:
        upd_i = int(m.group(1))
        sps = float(m.group(2)) * 1000.0
        steps_i = max(1, upd_i - start_upd) * steps_per_upd
        history.append({
            "upd": upd_i,
            "steps": steps_i,
            "sps": round(sps, 1),
            "x_rt": round(sps * frame_skip / 20.0, 1),
            "win": float(m.group(4)),
            "avgR": float(m.group(5)),
            "pg": float(m.group(6)),
            "vf": float(m.group(7)),
            "ent": float(m.group(9)),
            "kl": float(m.group(8)),
            "entC": float(m.group(10)),
            "entF": float(m.group(11)),
            "ep": int(m.group(3)),
        })

    latest = history[-1]
    run_upds_done = max(1, cur_upd - first_upd + 1)
    run_upds_total = max(1, tot_upd - first_upd + 1)
    target_steps = run_upds_total * steps_per_upd
    elapsed_s = latest["steps"] / max(1.0, latest["sps"])
    rem_steps = max(0, target_steps - latest["steps"])

    completed = bool(SPATIAL_EVAL_RE.search(block)) or (cur_upd >= tot_upd and bool(upd_arg_m)) or (not is_last)
    stale = (not completed) and ((time.time() - mtime) > 180.0)
    status = "COMPLETED" if completed else ("IDLE" if stale else "RUNNING")
    eta_s = 0.0 if completed else (rem_steps / max(1.0, latest["sps"]))

    return {
        "id": f"log:{path.stem}:sp:{block_idx}",
        "title": run_title,
        "source": str(path),
        "status": status,
        "updated_at": mtime if is_last else (mtime - 1.0 - (10 - min(10, block_idx)) * 0.01),
        "started_at": mtime - elapsed_s,
        "elapsed_s": round(elapsed_s, 1),
        "eta_s": round(eta_s, 1),
        "phase": "SPATIAL",
        "data_dir": "data (v4 Spatial)",
        "resume": resume_from,
        "exploiter_target": "",
        "arch": arch,
        "num_envs": num_envs,
        "learners": num_envs,
        "sim2real": False,
        "drill_mix": drill_mix,
        "start_update": first_upd,
        "update": cur_upd,
        "total_updates": tot_upd,
        "progress_pct": round(100.0 * min(1.0, run_upds_done / run_upds_total), 2),
        "steps": latest["steps"],
        "target_steps": target_steps,
        "latest": latest,
        "history": history[-400:],
    }


def _parse_log_blocks(path: Path) -> list[dict]:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
        mtime = path.stat().st_mtime
    except Exception:
        return []
    has_ppo = bool(LINE_RE.search(text))
    has_spatial = bool(SPATIAL_LINE_RE.search(text))
    if not has_ppo and not has_spatial:
        return []

    if has_spatial and not has_ppo:
        starts = [m.start() for m in SPATIAL_START_RE.finditer(text)]
        if not starts:
            single = _parse_spatial_block(path, text, text, 0, True, mtime)
            return [single] if single else []
        runs: list[dict] = []
        for idx, s in enumerate(starts):
            e = starts[idx + 1] if idx + 1 < len(starts) else len(text)
            prev_e = starts[idx - 1] if idx > 0 else 0
            parsed = _parse_spatial_block(path, text[s:e], text[prev_e:s], idx, idx == len(starts) - 1, mtime)
            if parsed is not None:
                runs.append(parsed)
        return runs

    starts = [m.start() for m in re.finditer(re.escape(START_MARKER), text)]
    if not starts:
        single = _parse_block(path, text, text, 0, True, mtime)
        return [single] if single else []

    runs: list[dict] = []
    for idx, s in enumerate(starts):
        e = starts[idx + 1] if idx + 1 < len(starts) else len(text)
        prev_e = starts[idx - 1] if idx > 0 else 0
        prefix = text[prev_e:s]
        block = text[s:e]
        parsed = _parse_block(path, block, prefix, idx, idx == len(starts) - 1, mtime)
        if parsed is not None:
            runs.append(parsed)
    return runs


def _normalize_json_run(j: dict, src: str, fallback_id: str) -> dict | None:
    if not j.get("history"):
        return None
    j = dict(j)
    j.setdefault("id", fallback_id)
    j.setdefault("title", f"{j.get('arch', '')} {j.get('data_dir', '')} ({j.get('phase', 'RL')})")
    j["source"] = src
    if j.get("status") == "RUNNING" and (time.time() - float(j.get("updated_at", 0))) > 180:
        j["status"] = "IDLE"
    return j


def load_all_runs(explicit_log: str | None = None, max_json_runs: int = 36) -> dict:
    now = time.time()
    runs: list[dict] = []

    if explicit_log:
        runs = _parse_log_blocks(Path(explicit_log))
    else:
        json_runs: list[dict] = []
        if RUNS_DIR.exists():
            files = sorted(RUNS_DIR.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)[:max_json_runs]
            for p in files:
                try:
                    j = _normalize_json_run(json.loads(p.read_text(encoding="utf-8")), str(p), f"run:{p.stem}")
                    if j is not None:
                        json_runs.append(j)
                except Exception:
                    pass

        log_runs: list[dict] = []
        for p in _find_candidate_logs(limit=12):
            parsed = _parse_log_blocks(p)
            if parsed:
                log_runs = parsed
                break

        best_json_ts = max((float(r.get("updated_at", 0)) for r in json_runs), default=0.0)
        best_log_ts = max((float(r.get("updated_at", 0)) for r in log_runs), default=0.0)
        known_json_titles = {r.get("title") for r in json_runs}
        # Include any log-only run (e.g., spatial runs started before JSON writer) that is RUNNING
        # or newer than the latest JSON run, without duplicating runs already tracked in logs/runs/*.json.
        extra_logs = [
            r for r in log_runs
            if r.get("title") not in known_json_titles
            and (r.get("status") == "RUNNING" or float(r.get("updated_at", 0)) > best_json_ts)
        ]
        if json_runs:
            combined = list(json_runs)
            if extra_logs and best_log_ts >= best_json_ts - 60.0:
                combined.extend(extra_logs)
            runs = sorted(
                combined,
                key=lambda r: (
                    0 if r.get("status") == "RUNNING" else 1,
                    float(r.get("started_at") or 0) if r.get("status") == "RUNNING" else -float(r.get("updated_at", 0)),
                    str(r.get("id", "")),
                ),
            )
        elif log_runs:
            runs = log_runs
        elif STATUS_JSON.exists():
            try:
                j = _normalize_json_run(json.loads(STATUS_JSON.read_text(encoding="utf-8")), str(STATUS_JSON), "current")
                if j:
                    runs = [j]
            except Exception:
                pass

    if not runs:
        runs = [
            {
                "id": "idle",
                "title": "No Active Training Run",
                "source": "",
                "status": "IDLE",
                "updated_at": now,
                "elapsed_s": 0.0,
                "eta_s": 0.0,
                "phase": "IDLE",
                "data_dir": "data",
                "resume": "",
                "exploiter_target": "",
                "arch": "-",
                "num_envs": 0,
                "learners": 0,
                "sim2real": False,
                "drill_mix": False,
                "start_update": 0,
                "update": 0,
                "total_updates": 1,
                "progress_pct": 0.0,
                "steps": 0,
                "target_steps": 1,
                "latest": {"upd": 0, "steps": 0, "sps": 0, "x_rt": 0, "win": 0, "avgR": 0, "pg": 0, "vf": 0, "ent": 0},
                "history": [],
            }
        ]

    running = [r for r in runs if r.get("status") == "RUNNING"]
    active_id = running[0]["id"] if running else runs[0]["id"]
    return {
        "runs": runs,
        "active_id": active_id,
        "updated_at": now,
        "server_now": now,
    }


def _build_stream_payload(full_payload: dict) -> dict:
    active_id = full_payload.get("active_id")
    slim_runs: list[dict] = []
    for r in full_payload.get("runs", []):
        hist = r.get("history") or []
        valid_win = [float(p.get("win", 0.0)) for i, p in enumerate(hist) if not (i < 6 and float(p.get("win", 0.0)) == 0.0)]
        valid_avg = [float(p.get("avgR", 0.0)) for p in hist if float(p.get("avgR", 0.0)) > 0.0]
        sps_vals = [float(p.get("sps", 0.0)) for p in hist]
        item = {k: v for k, v in r.items() if k != "history"}
        item["spark"] = _downsample(hist, 48)
        item["peak_win"] = round(max(valid_win), 2) if valid_win else 0.0
        item["min_win"] = round(min(valid_win), 2) if valid_win else 0.0
        item["min_avgR"] = round(min(valid_avg), 2) if valid_avg else 0.0
        item["max_avgR"] = round(max(valid_avg), 2) if valid_avg else 0.0
        item["peak_sps"] = round(max(sps_vals), 1) if sps_vals else 0.0
        item["hist_len"] = len(hist)
        if r.get("status") == "RUNNING" or r.get("id") == active_id:
            item["history"] = hist
        slim_runs.append(item)
    return {
        "runs": slim_runs,
        "active_id": active_id,
        "updated_at": full_payload.get("updated_at", time.time()),
        "server_now": time.time(),
        "mode": "stream",
    }


_LAST_TASK_LOG_CHECK = 0.0
_CACHED_TASK_LOGS: list[Path] = []


def _compute_source_signature(explicit_log: str | None) -> tuple:
    global _LAST_TASK_LOG_CHECK, _CACHED_TASK_LOGS
    entries: list[tuple] = []
    if explicit_log:
        p = Path(explicit_log)
        try:
            st = p.stat()
            entries.append(("exp", str(p), st.st_mtime_ns, st.st_size))
        except OSError:
            entries.append(("exp", str(p), 0, 0))
        return tuple(entries)

    if RUNS_DIR.exists():
        try:
            files = sorted(RUNS_DIR.glob("*.json"), key=lambda f: f.stat().st_mtime_ns, reverse=True)[:36]
            for f in files:
                try:
                    st = f.stat()
                    entries.append(("j", f.name, st.st_mtime_ns, st.st_size))
                except OSError:
                    pass
        except OSError:
            pass

    if STATUS_JSON.exists():
        try:
            st = STATUS_JSON.stat()
            entries.append(("cur", STATUS_JSON.name, st.st_mtime_ns, st.st_size))
        except OSError:
            pass

    logs_dir = ROOT / "logs"
    if logs_dir.exists():
        for f in sorted(logs_dir.glob("*.log"), key=lambda x: x.stat().st_mtime_ns if x.exists() else 0, reverse=True)[:2]:
            try:
                st = f.stat()
                entries.append(("l", f.name, st.st_mtime_ns, st.st_size))
            except OSError:
                pass

    now_m = time.monotonic()
    if (now_m - _LAST_TASK_LOG_CHECK) >= 3.0:
        t3_root = Path(os.environ.get("USERPROFILE", "")) / ".t3" / "userdata" / "providers" / "antigravity"
        tlogs: list[Path] = []
        if t3_root.exists():
            tlogs = sorted(
                t3_root.glob("*/antigravity-acp/brain/*/.system_generated/tasks/task-*.log"),
                key=lambda x: x.stat().st_mtime_ns if x.exists() else 0,
                reverse=True,
            )[:2]
        _CACHED_TASK_LOGS = tlogs
        _LAST_TASK_LOG_CHECK = now_m
    for f in _CACHED_TASK_LOGS:
        try:
            st = f.stat()
            entries.append(("t", f.name, st.st_mtime_ns, st.st_size))
        except OSError:
            pass
    return tuple(entries)


class LiveStore:
    def __init__(self, explicit_log: str | None):
        self.explicit_log = explicit_log
        self._cond = threading.Condition()
        self._version = 0
        self._sig: tuple = _compute_source_signature(explicit_log)
        self._full_payload: dict = load_all_runs(explicit_log)
        self._full_by_id: dict[str, dict] = {r["id"]: r for r in self._full_payload.get("runs", [])}
        self._stream_json: bytes = json.dumps(_build_stream_payload(self._full_payload)).encode("utf-8")
        self._full_json: bytes = json.dumps(self._full_payload).encode("utf-8")
        self._stop = False
        threading.Thread(target=self._watch_loop, daemon=True).start()

    def _watch_loop(self):
        last_forced = time.time()
        while not self._stop:
            time.sleep(0.25)
            try:
                sig = _compute_source_signature(self.explicit_log)
                now = time.time()
                if sig != self._sig or (now - last_forced) >= 10.0:
                    full = load_all_runs(self.explicit_log)
                    stream_bytes = json.dumps(_build_stream_payload(full)).encode("utf-8")
                    full_bytes = json.dumps(full).encode("utf-8")
                    with self._cond:
                        self._sig = sig
                        self._full_payload = full
                        self._full_by_id = {r["id"]: r for r in full.get("runs", [])}
                        self._stream_json = stream_bytes
                        self._full_json = full_bytes
                        self._version += 1
                        self._cond.notify_all()
                    last_forced = now
            except Exception:
                pass

    def snapshot(self) -> tuple[int, bytes]:
        with self._cond:
            return self._version, self._stream_json

    def wait_next(self, seen_version: int, timeout: float = 15.0) -> tuple[int, bytes] | None:
        with self._cond:
            if self._version == seen_version:
                self._cond.wait(timeout=timeout)
            if self._version == seen_version:
                return None
            return self._version, self._stream_json

    def full_json(self) -> bytes:
        with self._cond:
            return self._full_json

    def full_payload(self) -> dict:
        with self._cond:
            return self._full_payload

    def get_run_json(self, run_id: str) -> bytes | None:
        with self._cond:
            r = self._full_by_id.get(run_id)
            return json.dumps(r).encode("utf-8") if r is not None else None


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
<meta name="theme-color" content="#0c0e12" />
<meta name="mobile-web-app-capable" content="yes" />
<meta name="apple-mobile-web-app-capable" content="yes" />
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent" />
<meta name="apple-mobile-web-app-title" content="BTDB1" />
<link rel="manifest" href="/manifest.webmanifest" />
<link rel="icon" type="image/png" sizes="192x192" href="/icon-192.png" />
<link rel="apple-touch-icon" href="/icon-180.png" />
<title>BTDB1 Training</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap" rel="stylesheet" />
<style>
  :root {
    --bg: #0c0e12;
    --surface: #13171e;
    --hover: #181d26;
    --line: rgba(255, 255, 255, 0.08);
    --line-2: rgba(255, 255, 255, 0.14);
    --ink: #f0f3f7;
    --ink-2: #a8b3c2;
    --muted: #6e7b8b;
    --live: #10b981;
    --info: #3b82f6;
    --warn: #f59e0b;
    --bad: #f43f5e;
    --vf: #a78bfa;
    --sans: "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    --mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }

  *, *::before, *::after { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 13.5px;
    line-height: 1.4;
    -webkit-font-smoothing: antialiased;
  }
  .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }

  .shell {
    max-width: 1120px;
    margin: 0 auto;
    padding: 0 20px calc(48px + env(safe-area-inset-bottom, 0px));
  }
  @media (max-width: 640px) {
    .shell { padding: 0 14px calc(36px + env(safe-area-inset-bottom, 0px)); }
  }

  /* Slim sticky top bar */
  .topbar {
    position: sticky;
    top: 0;
    z-index: 40;
    min-height: 46px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin: 0 -20px;
    padding: env(safe-area-inset-top, 0px) 20px 0;
    background: rgba(12, 14, 18, 0.88);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border-bottom: 1px solid var(--line);
  }
  @media (max-width: 640px) {
    .topbar { margin: 0 -14px; padding: env(safe-area-inset-top, 0px) 14px 0; min-height: 42px; }
  }
  .brand {
    display: flex;
    align-items: baseline;
    gap: 7px;
    font-size: 14px;
    font-weight: 600;
    letter-spacing: -0.015em;
  }
  .brand span {
    font-weight: 400;
    color: var(--muted);
    font-size: 13px;
  }
  .conn {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 12px;
    font-weight: 500;
    color: var(--ink-2);
    white-space: nowrap;
  }
  .conn-dot {
    position: relative;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--muted);
  }
  .conn-dot.live { background: var(--live); }
  .conn-dot.warn { background: var(--warn); }
  .conn-dot.bad { background: var(--bad); }
  .conn-dot.info { background: var(--info); }
  @media (prefers-reduced-motion: reduce) {
    .prog-fill { transition: none !important; }
    .dial-reel { transition: none !important; }
  }

  /* Odometer / scrolling dial numbers */
  .dial {
    display: inline-flex;
    align-items: center;
    font-variant-numeric: tabular-nums;
    line-height: 1.12;
  }
  .dial-slot {
    display: inline-block;
    height: 1.12em;
    line-height: 1.12em;
    overflow: hidden;
    position: relative;
    mask-image: linear-gradient(to bottom, transparent 0%, #000 13%, #000 87%, transparent 100%);
    -webkit-mask-image: linear-gradient(to bottom, transparent 0%, #000 13%, #000 87%, transparent 100%);
  }
  .dial-reel {
    display: flex;
    flex-direction: column;
    will-change: transform;
    transition: transform 0.52s cubic-bezier(0.22, 1, 0.36, 1);
  }
  .dial-reel > span {
    display: block;
    height: 1.12em;
    line-height: 1.12em;
    text-align: center;
  }
  .dial-static {
    display: inline-block;
    height: 1.12em;
    line-height: 1.12em;
  }

  /* Compact switcher strip when multiple runs are RUNNING simultaneously */
  .live-strip {
    display: none;
    align-items: center;
    gap: 6px;
    padding: 10px 0 0;
    overflow-x: auto;
    scrollbar-width: none;
    -webkit-overflow-scrolling: touch;
  }
  .live-strip::-webkit-scrollbar { display: none; }
  .live-strip.visible { display: flex; }
  .ls-tab {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    flex-shrink: 0;
    border: 1px solid var(--line);
    background: transparent;
    color: var(--ink-2);
    font-family: var(--sans);
    font-size: 12px;
    font-weight: 500;
    padding: 5px 10px;
    border-radius: 999px;
    cursor: pointer;
    white-space: nowrap;
    transition: background 0.12s ease, border-color 0.12s ease, color 0.12s ease;
  }
  .ls-tab:hover { color: var(--ink); border-color: var(--line-2); }
  .ls-tab.active {
    background: var(--surface);
    border-color: rgba(16, 185, 129, 0.45);
    color: var(--ink);
  }
  .ls-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--live);
    flex-shrink: 0;
  }
  .ls-wr {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 11px;
    color: var(--muted);
  }
  .ls-tab.active .ls-wr { color: var(--live); }

  /* Compact run header — open on canvas, zero nested boxes */
  .run-head-section {
    padding: 16px 0 14px;
    border-bottom: 1px solid var(--line);
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  @media (max-width: 640px) {
    .run-head-section { padding: 12px 0 11px; gap: 6px; }
  }
  .rh-line1 {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 10px;
  }
  .rh-title {
    margin: 0;
    font-size: 21px;
    font-weight: 600;
    letter-spacing: -0.025em;
    line-height: 1.2;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  @media (max-width: 640px) {
    .rh-title { font-size: 17px; }
  }
  .rh-state {
    font-size: 12px;
    font-weight: 500;
    color: var(--muted);
    white-space: nowrap;
    flex-shrink: 0;
  }
  .rh-state.running { color: var(--live); }
  .rh-state.completed { color: var(--info); }
  .rh-state.stalled { color: var(--bad); }

  .rh-meta-btn {
    border: none;
    background: none;
    padding: 0;
    text-align: left;
    color: var(--muted);
    font-family: var(--mono);
    font-size: 11.5px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    cursor: pointer;
    width: 100%;
  }
  .rh-meta-btn:hover { color: var(--ink-2); }
  .rh-meta-detail {
    display: none;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--ink-2);
    background: var(--surface);
    padding: 7px 10px;
    border-radius: 7px;
    overflow-x: auto;
    white-space: nowrap;
  }
  .rh-meta-detail.open { display: block; }

  .prog-rail {
    margin-top: 2px;
    height: 3px;
    width: 100%;
    background: rgba(255, 255, 255, 0.08);
    border-radius: 999px;
    overflow: hidden;
  }
  .prog-fill {
    height: 100%;
    border-radius: 999px;
    background: var(--live);
    transition: width 0.35s ease;
  }
  .prog-fill.completed { background: var(--info); }
  .prog-fill.stalled { background: var(--bad); }
  .prog-caption {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 10px;
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--muted);
  }
  .prog-caption strong { color: var(--ink); font-weight: 500; }

  /* Focal win-rate hero + chart (ABOVE THE FOLD on phone!) */
  .focal {
    padding: 16px 0 14px;
    border-bottom: 1px solid var(--line);
    display: flex;
    flex-direction: column;
    gap: 10px;
  }
  @media (max-width: 640px) {
    .focal { padding: 12px 0 10px; gap: 8px; }
  }
  .focal-top {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 12px;
  }
  .focal-stat {
    display: flex;
    flex-direction: column;
    gap: 2px;
    min-width: 0;
    flex: 1;
  }
  .focal-num-row {
    display: flex;
    align-items: baseline;
    gap: 10px;
  }
  .focal-num {
    display: inline-flex;
    align-items: center;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 38px;
    font-weight: 600;
    letter-spacing: -0.04em;
    line-height: 1.12;
    height: 1.12em;
    color: var(--ink);
  }
  @media (max-width: 640px) {
    .focal-num { font-size: 33px; }
  }
  .delta {
    font-family: var(--mono);
    font-size: 12px;
    font-weight: 500;
    color: var(--muted);
  }
  .delta.pos { color: var(--live); }
  .delta.neg { color: var(--bad); }
  .focal-sub {
    font-size: 12px;
    color: var(--muted);
    font-family: var(--sans);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .focal-sub .mono { color: var(--ink-2); font-size: 11.5px; }

  .mode-tabs {
    display: inline-flex;
    align-items: center;
    gap: 2px;
    background: var(--surface);
    padding: 3px;
    border-radius: 8px;
    flex-shrink: 0;
  }
  .mode-tabs button {
    border: none;
    background: transparent;
    color: var(--muted);
    font-family: var(--sans);
    font-size: 11.5px;
    font-weight: 500;
    padding: 4px 9px;
    border-radius: 6px;
    cursor: pointer;
  }
  .mode-tabs button.active {
    background: rgba(255, 255, 255, 0.1);
    color: var(--ink);
  }

  /* Open borderless chart bay */
  .chart-bay {
    position: relative;
    width: 100%;
    height: 210px;
    touch-action: pan-y;
    user-select: none;
  }
  @media (max-width: 640px) {
    .chart-bay { height: 186px; }
  }
  .chart-bay.sm { height: 148px; }
  @media (max-width: 640px) {
    .chart-bay.sm { height: 136px; }
  }
  .chart-bay svg {
    width: 100%;
    height: 100%;
    display: block;
    overflow: visible;
  }
  .tooltip {
    position: absolute;
    pointer-events: none;
    background: rgba(19, 23, 30, 0.96);
    border: 1px solid var(--line-2);
    border-radius: 8px;
    padding: 6px 9px;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--ink);
    line-height: 1.45;
    white-space: nowrap;
    z-index: 20;
    opacity: 0;
    transition: opacity 0.08s ease;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.5);
  }
  .tooltip.show { opacity: 1; }
  .tt-dim { color: var(--muted); }

  /* 4-column secondary KPI strip — balanced on phone AND desktop, zero orphans */
  .kpi-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    border-bottom: 1px solid var(--line);
  }
  .kpi-cell {
    padding: 13px 14px 13px 0;
    display: flex;
    flex-direction: column;
    gap: 1px;
    min-width: 0;
  }
  .kpi-cell + .kpi-cell {
    padding-left: 14px;
    border-left: 1px solid var(--line);
  }
  @media (max-width: 640px) {
    .kpi-cell { padding: 11px 8px 11px 0; }
    .kpi-cell + .kpi-cell { padding-left: 8px; }
  }
  .kpi-label {
    font-size: 11px;
    color: var(--muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .kpi-val {
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    font-size: 19px;
    font-weight: 600;
    letter-spacing: -0.025em;
    line-height: 1.25;
  }
  @media (max-width: 640px) {
    .kpi-val { font-size: 15.5px; }
  }
  .kpi-sub {
    font-family: var(--mono);
    font-size: 10.5px;
    color: var(--muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  @media (max-width: 420px) {
    .kpi-sub { font-size: 9.5px; }
  }

  /* 3-column open secondary charts (desktop), stacked hairline sections (mobile) */
  .sec-charts {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    border-bottom: 1px solid var(--line);
  }
  .sec-chart {
    padding: 16px 18px 14px 0;
    display: flex;
    flex-direction: column;
    gap: 8px;
    min-width: 0;
  }
  .sec-chart + .sec-chart {
    padding-left: 18px;
    border-left: 1px solid var(--line);
  }
  @media (max-width: 860px) {
    .sec-charts { grid-template-columns: 1fr; }
    .sec-chart { padding: 14px 0 12px; }
    .sec-chart + .sec-chart {
      padding-left: 0;
      border-left: none;
      border-top: 1px solid var(--line);
    }
  }
  .sc-head {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
  }
  .sc-title {
    font-size: 12.5px;
    font-weight: 600;
    color: var(--ink);
  }
  .sc-right {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    display: inline-flex;
    align-items: center;
    gap: 8px;
  }
  .leg { display: inline-flex; align-items: center; gap: 4px; font-family: var(--sans); font-size: 11px; }
  .leg-bar { width: 10px; height: 2px; border-radius: 1px; }
  .leg-bar.dash { border-top: 2px dashed var(--bad); height: 0; background: none; }

  /* Recent runs ledger */
  .ledger { padding-top: 18px; }
  .ledger-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 10px;
  }
  .ledger-title {
    font-size: 13.5px;
    font-weight: 600;
    color: var(--ink);
  }
  .ledger-title span {
    font-family: var(--mono);
    font-weight: 400;
    font-size: 12px;
    color: var(--muted);
    margin-left: 5px;
  }
  .ledger-tools {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  @media (max-width: 580px) {
    .ledger-tools { width: 100%; justify-content: space-between; }
    .search-box { flex: 1; min-width: 110px; }
  }
  .filter-tabs {
    display: inline-flex;
    gap: 2px;
  }
  .filter-tabs button {
    border: none;
    background: transparent;
    color: var(--muted);
    font-family: var(--sans);
    font-size: 12px;
    font-weight: 500;
    padding: 4px 8px;
    border-radius: 6px;
    cursor: pointer;
  }
  .filter-tabs button:hover { color: var(--ink); }
  .filter-tabs button.active { background: var(--surface); color: var(--ink); }
  .search-box {
    background: var(--surface);
    border: 1px solid var(--line);
    border-radius: 7px;
    padding: 4px 9px;
    font-family: var(--sans);
    font-size: 12px;
    color: var(--ink);
    width: 150px;
  }
  .search-box::placeholder { color: var(--muted); }
  .search-box:focus { outline: none; border-color: var(--line-2); }

  .run-head, .run-row {
    display: grid;
    grid-template-columns: minmax(180px, 2.2fr) 72px 86px 68px 64px 66px 96px;
    align-items: center;
    gap: 10px;
    padding: 9px 8px;
  }
  .run-head {
    font-size: 11px;
    color: var(--muted);
    border-bottom: 1px solid var(--line);
  }
  .run-row {
    width: 100%;
    border: none;
    background: transparent;
    color: var(--ink);
    text-align: left;
    font-family: inherit;
    border-bottom: 1px solid var(--line);
    cursor: pointer;
    transition: background 0.1s ease;
  }
  .run-row:hover { background: var(--hover); }
  .run-row.selected { background: var(--surface); box-shadow: inset 2px 0 0 var(--live); }
  .right { text-align: right; }
  .rr-name { display: flex; align-items: center; gap: 8px; min-width: 0; }
  .rr-dot { width: 6px; height: 6px; border-radius: 50%; flex-shrink: 0; background: var(--muted); }
  .rr-dot.running { background: var(--live); }
  .rr-dot.completed { background: var(--info); }
  .rr-title { font-size: 13px; font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .rr-sub { font-family: var(--mono); font-size: 10.5px; color: var(--muted); margin-left: 14px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .rr-bar { height: 3px; background: rgba(255,255,255,0.08); border-radius: 999px; overflow: hidden; margin-top: 3px; }
  .rr-bar > div { height: 100%; background: var(--info); }
  .rr-bar.running > div { background: var(--live); }
  .rr-spark svg { width: 100%; height: 22px; display: block; }
  .empty { padding: 24px 0; text-align: center; color: var(--muted); font-size: 12.5px; }
  .loading-text { font-family: var(--mono); font-size: 11px; color: var(--info); }

  @media (max-width: 800px) {
    .run-head { display: none; }
    .run-row {
      grid-template-columns: 1fr auto 74px;
      gap: 4px 12px;
      padding: 10px 4px;
    }
    .col-d { display: none; }
    .rr-mob { display: block; font-family: var(--mono); font-size: 10.5px; color: var(--muted); margin-left: 14px; }
    .rr-sub { display: none; }
  }
  @media (min-width: 801px) {
    .rr-mob { display: none; }
  }

  button:focus-visible, input:focus-visible { outline: 2px solid var(--info); outline-offset: 2px; }
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand">BTDB1 <span>Training</span></div>
    <div class="conn" id="conn-wrap">
      <span class="conn-dot" id="conn-dot"></span>
      <span id="conn-text">Connecting</span>
    </div>
  </header>

  <nav class="live-strip" id="live-strip" aria-label="Active training runs"></nav>

  <section class="run-head-section" aria-label="Active run summary">
    <div class="rh-line1">
      <h1 class="rh-title" id="rh-title">Loading…</h1>
      <span class="rh-state" id="rh-state"></span>
    </div>
    <button type="button" class="rh-meta-btn" id="rh-meta-btn" onclick="toggleMeta()">—</button>
    <div class="rh-meta-detail" id="rh-meta-detail"></div>
    <div class="prog-rail"><div class="prog-fill" id="prog-fill" style="width:0%"></div></div>
    <div class="prog-caption">
      <span id="prog-left">—</span>
      <span id="prog-right">—</span>
    </div>
  </section>

  <section class="focal" aria-label="Win rate">
    <div class="focal-top">
      <div class="focal-stat">
        <div class="focal-num-row">
          <span class="focal-num" id="f-win">—</span>
          <span class="delta" id="f-delta"></span>
        </div>
        <div class="focal-sub" id="f-sub">Win rate <span class="loading-text" id="hero-loading" hidden>· loading trace…</span></div>
      </div>
      <div class="mode-tabs" role="group" aria-label="Win rate smoothing">
        <button type="button" data-mode="both" class="active" onclick="setWinMode('both')">Both</button>
        <button type="button" data-mode="smooth" onclick="setWinMode('smooth')">EMA</button>
        <button type="button" data-mode="raw" onclick="setWinMode('raw')">Raw</button>
      </div>
    </div>
    <div class="chart-bay" id="bay-win">
      <svg id="svg-win"></svg>
      <div class="tooltip" id="tt-win"></div>
    </div>
  </section>

  <section class="kpi-strip" aria-label="Key metrics">
    <div class="kpi-cell">
      <div class="kpi-label">Avg round</div>
      <div class="kpi-val" id="k-avgr" style="color:var(--warn)">—</div>
      <div class="kpi-sub" id="k-avgr-sub">—</div>
    </div>
    <div class="kpi-cell">
      <div class="kpi-label">Throughput</div>
      <div class="kpi-val" id="k-sps" style="color:var(--info)">—</div>
      <div class="kpi-sub" id="k-sps-sub">—</div>
    </div>
    <div class="kpi-cell">
      <div class="kpi-label">Value loss</div>
      <div class="kpi-val" id="k-vf" style="color:var(--vf)">—</div>
      <div class="kpi-sub" id="k-vf-sub">—</div>
    </div>
    <div class="kpi-cell">
      <div class="kpi-label">Entropy</div>
      <div class="kpi-val" id="k-ent" style="color:var(--bad)">—</div>
      <div class="kpi-sub" id="k-ent-sub">—</div>
    </div>
  </section>

  <section class="sec-charts" aria-label="Secondary curves">
    <div class="sec-chart">
      <div class="sc-head">
        <span class="sc-title">Match depth</span>
        <span class="sc-right" id="st-avgr">—</span>
      </div>
      <div class="chart-bay sm" id="bay-avgr">
        <svg id="svg-avgr"></svg>
        <div class="tooltip" id="tt-avgr"></div>
      </div>
    </div>
    <div class="sec-chart">
      <div class="sc-head">
        <span class="sc-title">Throughput (SPS)</span>
        <span class="sc-right" id="st-sps">—</span>
      </div>
      <div class="chart-bay sm" id="bay-sps">
        <svg id="svg-sps"></svg>
        <div class="tooltip" id="tt-sps"></div>
      </div>
    </div>
    <div class="sec-chart">
      <div class="sc-head">
        <span class="sc-title">Loss &amp; entropy</span>
        <span class="sc-right">
          <span class="leg"><span class="leg-bar" style="background:var(--vf)"></span>vf</span>
          <span class="leg"><span class="leg-bar dash"></span>ent</span>
        </span>
      </div>
      <div class="chart-bay sm" id="bay-loss">
        <svg id="svg-loss"></svg>
        <div class="tooltip" id="tt-loss"></div>
      </div>
    </div>
  </section>

  <section class="ledger" aria-label="Recent runs">
    <div class="ledger-top">
      <div class="ledger-title">Recent runs <span id="run-count">0</span></div>
      <div class="ledger-tools">
        <div class="filter-tabs" role="group" aria-label="Filter runs">
          <button type="button" class="active" data-filter="all" onclick="setFilter('all')">All</button>
          <button type="button" data-filter="running" onclick="setFilter('running')">Running</button>
          <button type="button" data-filter="league" onclick="setFilter('league')">League</button>
          <button type="button" data-filter="exploit" onclick="setFilter('exploit')">Exploit</button>
          <button type="button" data-filter="spatial" onclick="setFilter('spatial')">Spatial</button>
        </div>
        <input type="search" class="search-box" id="search-box" placeholder="Search…" oninput="setSearch(this.value)" />
      </div>
    </div>
    <div class="run-head">
      <div>Run</div>
      <div>Phase</div>
      <div>Progress</div>
      <div class="right">Win</div>
      <div class="right">Round</div>
      <div class="right">Speed</div>
      <div class="right">Trend</div>
    </div>
    <div id="run-list"></div>
  </section>
</div>

<script>
const LIVE_MODE = __LIVE_MODE__;
let STATE = __DATA_JSON__;
const FULL_CACHE = new Map();
let selectedId = STATE.active_id || (STATE.runs[0] && STATE.runs[0].id) || null;
let autoFollow = true;
let filterMode = 'all';
let searchQuery = '';
let winMode = 'both';
let streamConnected = false;
let serverOffsetSec = ((STATE.server_now || (Date.now() / 1000)) - Date.now() / 1000);
let lastListKey = '';
let lastStripKey = '';
let lastRenderedRunId = null;
const CHART_DATA = {};

(STATE.runs || []).forEach(r => {
  if (r.history && r.history.length) FULL_CACHE.set(r.id, r.history);
});

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function fmtDur(sec) {
  const s = Math.max(0, Math.round(sec || 0));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), r = s % 60;
  return h > 0 ? `${h}h ${String(m).padStart(2,'0')}m` : `${m}m ${String(r).padStart(2,'0')}s`;
}
function fmtSteps(n) {
  const v = Number(n || 0);
  if (v >= 1e9) return (v / 1e9).toFixed(2) + 'B';
  if (v >= 1e6) return (v / 1e6).toFixed(1) + 'M';
  if (v >= 1e3) return (v / 1e3).toFixed(0) + 'k';
  return String(Math.round(v));
}
function fmtAge(sec) {
  const s = Math.max(0, Math.floor(sec));
  if (s < 60) return `${s}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m`;
  return `${Math.floor(s / 3600)}h`;
}
function inferCycle(raw, run) {
  if (run && Number(run.cycle) > 0) return Number(run.cycle);
  const s = String(raw || '');
  const mc = s.match(/(?:^|_)c(\d+)(?:_|$)/i);
  if (mc) return Number(mc[1]);
  const res = run && run.resume ? String(run.resume).split(/[\\/]/).pop() : '';
  const mr = res.match(/_c(\d+)(?:\D|$)/i);
  if (mr) return Number(mr[1]) + 1;
  if (/bc_init/i.test(res)) return 1;
  return 0;
}

function prettyTitle(raw, run) {
  const s = String(raw || 'Training Run');
  const sp = s.match(/^(?:checkpoints_)?spatial_(.+?)_(\d+)(?:_c(\d+))?$/i);
  if (sp) {
    const cyc = sp[3] ? Number(sp[3]) : inferCycle(s, run);
    const name = `Spatial ${sp[1].replace(/_/g, ' ')} (${sp[2]})`;
    return cyc > 0 ? `Cycle ${cyc} · ${name}` : name;
  }
  const m = s.match(/c(\d+)_(main|exp(?:_(.+))?)$/i);
  if (m) {
    if (m[2].toLowerCase() === 'main') return `Cycle ${m[1]} · Main League`;
    const sub = (m[3] || '').replace(/_/g, ' ').trim();
    return sub ? `Cycle ${m[1]} · ${sub}` : `Cycle ${m[1]} · Exploiter`;
  }
  const tail = s.match(/^(.+?)_c(\d+)$/i);
  if (tail) {
    return `Cycle ${tail[2]} · ${tail[1].replace(/^checkpoints_/, '').replace(/_/g, ' ')}`;
  }
  return s;
}
function computeEma(vals, alpha = 0.16) {
  if (!vals.length) return [];
  const out = [vals[0]];
  for (let i = 1; i < vals.length; i++) out.push(alpha * vals[i] + (1 - alpha) * out[i - 1]);
  return out;
}
function niceTicks(lo, hi, count = 4) {
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [0, 1];
  if (Math.abs(hi - lo) < 1e-9) { lo -= 1; hi += 1; }
  const rawStep = (hi - lo) / Math.max(1, count - 1);
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  const step = (norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10) * mag;
  const start = Math.floor(lo / step) * step;
  const end = Math.ceil(hi / step) * step;
  const out = [];
  for (let v = start; v <= end + step * 1e-6; v += step) out.push(Number(v.toFixed(6)));
  return out;
}

function getRun() {
  const runs = STATE.runs || [];
  return runs.find(x => x.id === selectedId) || runs[0] || null;
}
function getRunAgeSec(r) {
  if (!r || !r.updated_at) return 0;
  const serverNow = Date.now() / 1000 + serverOffsetSec;
  return Math.max(0, serverNow - Number(r.updated_at));
}
function getRunHistory(r) {
  if (!r) return [];
  if (r.history && r.history.length) {
    FULL_CACHE.set(r.id, r.history);
    return r.history;
  }
  return FULL_CACHE.get(r.id) || [];
}

// Strip leading episode-warmup zeros before any game finishes so early charts & EMA stay honest
function trimWarmup(hist, field) {
  if (!hist.length) return [];
  let start = 0;
  if (field === 'win') {
    while (start < Math.min(6, hist.length - 1) && hist[start].win === 0) start++;
  } else if (field === 'avgR') {
    while (start < Math.min(6, hist.length - 1) && hist[start].avgR === 0) start++;
  }
  return hist.slice(start);
}

async function ensureFullHistory(runId) {
  const r = (STATE.runs || []).find(x => x.id === runId);
  if (!r || (r.history && r.history.length) || FULL_CACHE.has(runId) || !LIVE_MODE) return;
  const el = document.getElementById('hero-loading');
  el.hidden = false;
  try {
    const res = await fetch('/api/run?id=' + encodeURIComponent(runId), { cache: 'no-store' });
    if (res.ok) {
      const full = await res.json();
      if (full && full.history) {
        FULL_CACHE.set(runId, full.history);
        if (selectedId === runId) renderView();
      }
    }
  } catch (_) {}
  el.hidden = true;
}

function toggleMeta() {
  document.getElementById('rh-meta-detail').classList.toggle('open');
}

function setWinMode(m) {
  winMode = m;
  document.querySelectorAll('[data-mode]').forEach(b => b.classList.toggle('active', b.dataset.mode === m));
  renderView();
}
function setFilter(f) {
  filterMode = f;
  document.querySelectorAll('[data-filter]').forEach(b => b.classList.toggle('active', b.dataset.filter === f));
  lastListKey = '';
  renderLedger();
}
function setSearch(q) {
  searchQuery = String(q || '').trim().toLowerCase();
  lastListKey = '';
  renderLedger();
}
function renderLiveStrip() {
  const strip = document.getElementById('live-strip');
  if (!strip) return;
  const liveRuns = (STATE.runs || []).filter(r => r.status === 'RUNNING');
  if (liveRuns.length <= 1) {
    strip.classList.remove('visible');
    if (lastStripKey !== '') {
      strip.innerHTML = '';
      lastStripKey = '';
    }
    return;
  }
  strip.classList.add('visible');
  const key = liveRuns.map(r => `${r.id}:${r.latest && r.latest.win !== undefined ? r.latest.win.toFixed(1) : ''}:${r.id === selectedId ? 1 : 0}`).join('|');
  if (key === lastStripKey) return;
  lastStripKey = key;
  strip.innerHTML = liveRuns.map(r => {
    const active = r.id === selectedId ? 'active' : '';
    const wr = r.latest && r.latest.win !== undefined ? `${r.latest.win.toFixed(1)}%` : '—';
    const label = prettyTitle(r.title, r);
    return `<button type="button" class="ls-tab ${active}" data-id="${esc(r.id)}" onclick="selectRun(this.dataset.id)">` +
      `<span class="ls-dot"></span><span>${esc(label)}</span><span class="ls-wr">${wr}</span></button>`;
  }).join('');
}

function selectRun(id) {
  const prevId = selectedId;
  selectedId = id;
  const r = getRun();
  autoFollow = Boolean(r && r.status === 'RUNNING');
  if (prevId !== id) {
    const fWin = document.getElementById('f-win');
    if (fWin) { fWin._dialText = null; fWin._dialNum = undefined; clearTimeout(fWin._dialTimer); }
  }
  renderLiveStrip();
  renderView();
  ensureFullHistory(id);
  document.querySelectorAll('.run-row').forEach(el => el.classList.toggle('selected', el.dataset.id === selectedId));
  if (window.innerWidth <= 800) window.scrollTo({ top: 0, behavior: 'smooth' });
}

function updateConnBadge() {
  const dot = document.getElementById('conn-dot');
  const txt = document.getElementById('conn-text');
  if (!LIVE_MODE) {
    dot.className = 'conn-dot';
    txt.textContent = 'Snapshot';
    return;
  }
  const r = getRun();
  if (!streamConnected) {
    dot.className = 'conn-dot warn';
    txt.textContent = 'Reconnecting';
    return;
  }
  const st = r ? String(r.status || 'IDLE').toUpperCase() : 'IDLE';
  const age = getRunAgeSec(r);
  if (st === 'RUNNING') {
    if (age <= 18) {
      dot.className = 'conn-dot live';
      txt.textContent = age >= 4 ? `Live · ${fmtAge(age)}` : 'Live';
    } else if (age <= 60) {
      dot.className = 'conn-dot warn';
      txt.textContent = `Delayed ${fmtAge(age)}`;
    } else {
      dot.className = 'conn-dot bad';
      txt.textContent = `Stalled ${fmtAge(age)}`;
    }
  } else if (st === 'COMPLETED') {
    dot.className = 'conn-dot info';
    txt.textContent = 'Idle';
  } else {
    dot.className = 'conn-dot';
    txt.textContent = age > 5 ? `Idle · ${fmtAge(age)}` : 'Idle';
  }
}

function buildSpark(spark, color) {
  if (!spark || spark.length < 2) return '<svg viewBox="0 0 80 22"></svg>';
  const W = 80, H = 22, p = 2;
  const ys = spark.map(d => d[1]);
  const sx = i => p + (i / (spark.length - 1)) * (W - p * 2);
  const sy = y => p + (1 - Math.max(0, Math.min(1, y / 100))) * (H - p * 2);
  const pts = ys.map((y, i) => `${sx(i).toFixed(1)},${sy(y).toFixed(1)}`).join(' ');
  return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">
    <line x1="0" y1="${sy(50).toFixed(1)}" x2="${W}" y2="${sy(50).toFixed(1)}" stroke="rgba(255,255,255,0.08)" stroke-dasharray="2,2" />
    <polyline fill="none" stroke="${color}" stroke-width="1.5" stroke-linejoin="round" points="${pts}" />
  </svg>`;
}

function drawChart(key, cfg) {
  const bay = document.getElementById('bay-' + key);
  const svg = document.getElementById('svg-' + key);
  const W = Math.max(240, bay.clientWidth);
  const H = Math.max(120, bay.clientHeight);
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);

  const hist = cfg.hist || [];
  if (!hist.length) {
    CHART_DATA[key] = null;
    svg.innerHTML = `<text x="${W/2}" y="${H/2+4}" text-anchor="middle" fill="#6e7b8b" font-size="12" font-family="IBM Plex Sans, sans-serif">Waiting for data…</text>`;
    return;
  }

  const dual = Boolean(cfg.ys2);
  const padL = 38, padR = dual ? 34 : 8, padT = 8, padB = 20;
  const pw = W - padL - padR, ph = H - padT - padB;
  const xs = hist.map(p => p.steps);
  const ys = cfg.ys;
  const ysRaw = cfg.ysRaw || null;
  const ys2 = cfg.ys2 || null;

  let ticks = cfg.ticks;
  let lo, hi;
  if (ticks && ticks.length >= 2) {
    lo = ticks[0];
    hi = ticks[ticks.length - 1];
  } else {
    const allY = ysRaw ? ys.concat(ysRaw) : ys;
    let mn = Math.min(...allY), mx = Math.max(...allY);
    if (cfg.zeroFloor) mn = Math.min(0, mn);
    ticks = niceTicks(mn, mx, 4);
    lo = ticks[0];
    hi = ticks[ticks.length - 1];
    if (cfg.zeroFloor && lo < 0) { lo = 0; ticks = ticks.filter(t => t >= 0); if (ticks[0] !== 0) ticks.unshift(0); }
  }

  let lo2 = 0, hi2 = 1, ticks2 = [];
  if (dual && ys2.length) {
    ticks2 = niceTicks(Math.max(0, Math.min(...ys2)), Math.max(...ys2), 4);
    lo2 = ticks2[0];
    hi2 = ticks2[ticks2.length - 1];
  }

  const xLo = xs[0], xHi = xs[xs.length - 1] === xs[0] ? xs[0] + 1 : xs[xs.length - 1];
  const sx = x => padL + ((x - xLo) / (xHi - xLo)) * pw;
  const sy = y => padT + (1 - (y - lo) / (hi - lo)) * ph;
  const sy2 = y => padT + (1 - (y - lo2) / (hi2 - lo2)) * ph;

  let html = `<defs>
    <linearGradient id="g-${key}" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="${cfg.color}" stop-opacity="0.16" />
      <stop offset="100%" stop-color="${cfg.color}" stop-opacity="0" />
    </linearGradient>
  </defs>`;

  ticks.forEach(tv => {
    const yp = sy(tv);
    const isRef = cfg.refY !== undefined && Math.abs(tv - cfg.refY) < 1e-6;
    html += `<line x1="${padL}" y1="${yp.toFixed(1)}" x2="${W - padR}" y2="${yp.toFixed(1)}" stroke="${isRef ? 'rgba(255,255,255,0.16)' : 'rgba(255,255,255,0.06)'}" ${isRef ? 'stroke-dasharray="4,4"' : ''} />`;
    html += `<text x="${padL - 7}" y="${(yp + 3.5).toFixed(1)}" text-anchor="end" fill="#6e7b8b" font-size="10" font-family="IBM Plex Mono, monospace">${cfg.fmtY(tv)}</text>`;
  });
  if (dual) {
    ticks2.forEach(tv => {
      const yp = sy2(tv);
      html += `<text x="${W - padR + 6}" y="${(yp + 3.5).toFixed(1)}" text-anchor="start" fill="${cfg.color2}" font-size="10" font-family="IBM Plex Mono, monospace">${cfg.fmtY2(tv)}</text>`;
    });
  }
  if (cfg.refY !== undefined && !ticks.some(t => Math.abs(t - cfg.refY) < 1e-6) && cfg.refY >= lo && cfg.refY <= hi) {
    const ry = sy(cfg.refY);
    html += `<line x1="${padL}" y1="${ry.toFixed(1)}" x2="${W - padR}" y2="${ry.toFixed(1)}" stroke="rgba(255,255,255,0.16)" stroke-dasharray="4,4" />`;
  }

  // X ticks (clean start / end on mobile, start / mid / end on wide)
  const xIdxs = (W > 380 && xs.length > 2) ? [0, Math.floor((xs.length - 1) / 2), xs.length - 1] : (xs.length > 1 ? [0, xs.length - 1] : [0]);
  xIdxs.forEach((idx, ti) => {
    const anchor = ti === 0 ? 'start' : (ti === xIdxs.length - 1 ? 'end' : 'middle');
    html += `<text x="${sx(xs[idx]).toFixed(1)}" y="${H - 4}" text-anchor="${anchor}" fill="#6e7b8b" font-size="10" font-family="IBM Plex Mono, monospace">${fmtSteps(xs[idx])}</text>`;
  });

  if (xs.length >= 2) {
    const pts = ys.map((y, i) => `${sx(xs[i]).toFixed(1)},${sy(y).toFixed(1)}`).join(' ');
    html += `<polygon fill="url(#g-${key})" points="${sx(xs[0]).toFixed(1)},${(padT+ph).toFixed(1)} ${pts} ${sx(xs[xs.length-1]).toFixed(1)},${(padT+ph).toFixed(1)}" />`;
    if (ysRaw) {
      const rpts = ysRaw.map((y, i) => `${sx(xs[i]).toFixed(1)},${sy(y).toFixed(1)}`).join(' ');
      html += `<polyline fill="none" stroke="${cfg.color}" stroke-opacity="0.28" stroke-width="1.2" stroke-linejoin="round" points="${rpts}" />`;
    }
    html += `<polyline fill="none" stroke="${cfg.color}" stroke-width="${cfg.stroke || 2}" stroke-linejoin="round" stroke-linecap="round" points="${pts}" />`;
    if (dual) {
      const pts2 = ys2.map((y, i) => `${sx(xs[i]).toFixed(1)},${sy2(y).toFixed(1)}`).join(' ');
      html += `<polyline fill="none" stroke="${cfg.color2}" stroke-width="1.6" stroke-dasharray="4,3" stroke-linejoin="round" points="${pts2}" />`;
    }
  }

  const lx = sx(xs[xs.length - 1]), ly = sy(ys[ys.length - 1]);
  html += `<circle cx="${lx.toFixed(1)}" cy="${ly.toFixed(1)}" r="3.2" fill="${cfg.color}" stroke="#0c0e12" stroke-width="1.5" />`;
  html += `<g id="xh-${key}" style="display:none;">
    <line id="xhl-${key}" x1="0" y1="${padT}" x2="0" y2="${padT+ph}" stroke="rgba(255,255,255,0.32)" stroke-width="1" />
    <circle id="xhd-${key}" cx="0" cy="0" r="4" fill="${cfg.color}" stroke="#0c0e12" stroke-width="1.5" />
    ${dual ? `<circle id="xhd2-${key}" cx="0" cy="0" r="3.5" fill="${cfg.color2}" stroke="#0c0e12" stroke-width="1.5" />` : ''}
  </g>`;

  svg.innerHTML = html;
  CHART_DATA[key] = { W, padL, pw, hist, xs, ys, ys2, sx, sy, sy2, dual, tt: cfg.tooltip };
}

function bindHover(key) {
  const bay = document.getElementById('bay-' + key);
  const tt = document.getElementById('tt-' + key);
  function show(clientX) {
    const cd = CHART_DATA[key];
    if (!cd || !cd.xs.length) return;
    const rect = bay.getBoundingClientRect();
    const relX = ((clientX - rect.left) / rect.width) * cd.W;
    const frac = Math.max(0, Math.min(1, (relX - cd.padL) / cd.pw));
    const tx = cd.xs[0] + frac * (cd.xs[cd.xs.length - 1] - cd.xs[0]);
    let lo = 0, hi = cd.xs.length - 1;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (cd.xs[mid] < tx) lo = mid + 1; else hi = mid; }
    if (lo > 0 && Math.abs(cd.xs[lo - 1] - tx) < Math.abs(cd.xs[lo] - tx)) lo--;
    const x = cd.sx(cd.xs[lo]), y = cd.sy(cd.ys[lo]);
    const g = document.getElementById('xh-' + key);
    if (!g) return;
    g.style.display = 'inline';
    document.getElementById('xhl-' + key).setAttribute('x1', x.toFixed(1));
    document.getElementById('xhl-' + key).setAttribute('x2', x.toFixed(1));
    document.getElementById('xhd-' + key).setAttribute('cx', x.toFixed(1));
    document.getElementById('xhd-' + key).setAttribute('cy', y.toFixed(1));
    if (cd.dual) {
      const d2 = document.getElementById('xhd2-' + key);
      if (d2) { d2.setAttribute('cx', x.toFixed(1)); d2.setAttribute('cy', cd.sy2(cd.ys2[lo]).toFixed(1)); }
    }
    tt.innerHTML = cd.tt(cd.hist[lo], lo);
    tt.classList.add('show');
    const px = (x / cd.W) * rect.width;
    const tw = tt.offsetWidth || 120;
    tt.style.left = `${px + tw + 14 > rect.width ? Math.max(4, px - tw - 10) : px + 10}px`;
    tt.style.top = '6px';
  }
  function hide() {
    const g = document.getElementById('xh-' + key);
    if (g) g.style.display = 'none';
    tt.classList.remove('show');
  }
  bay.addEventListener('pointermove', e => show(e.clientX));
  bay.addEventListener('pointerdown', e => show(e.clientX));
  bay.addEventListener('pointerleave', hide);
}

const REDUCED_MOTION = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

function setDial(el, text, numVal) {
  if (!el) return;
  const prevText = el._dialText;
  const prevNum = el._dialNum;
  if (prevText === text) return;
  el.setAttribute('aria-label', text);
  clearTimeout(el._dialTimer);
  el._dialText = text;
  el._dialNum = numVal;

  if (!prevText || prevText === '—' || text === '—' || REDUCED_MOTION) {
    el.textContent = text;
    return;
  }

  const dir = (Number.isFinite(numVal) && Number.isFinite(prevNum)) ? (numVal >= prevNum ? 1 : -1) : 1;
  const newChars = Array.from(text);
  const oldChars = Array.from(prevText);
  const wrap = document.createElement('span');
  wrap.className = 'dial';
  const anims = [];

  for (let i = 0; i < newChars.length; i++) {
    const ch = newChars[i];
    const fromRight = newChars.length - 1 - i;
    const oldIdx = oldChars.length - 1 - fromRight;
    const oldCh = oldIdx >= 0 ? oldChars[oldIdx] : null;
    const isNewDigit = ch >= '0' && ch <= '9';
    const isOldDigit = oldCh !== null && oldCh >= '0' && oldCh <= '9';

    if (!isNewDigit || oldCh === ch) {
      const s = document.createElement('span');
      s.className = 'dial-static';
      s.textContent = ch;
      wrap.appendChild(s);
      continue;
    }

    const targetD = Number(ch);
    const startD = isOldDigit ? Number(oldCh) : 0;
    const seq = [];
    if (dir > 0) {
      let d = startD;
      seq.push(d);
      while (d !== targetD && seq.length <= 10) {
        d = (d + 1) % 10;
        seq.push(d);
      }
    } else {
      let d = startD;
      seq.push(d);
      while (d !== targetD && seq.length <= 10) {
        d = (d + 9) % 10;
        seq.push(d);
      }
      seq.reverse();
    }

    const slot = document.createElement('span');
    slot.className = 'dial-slot';
    const reel = document.createElement('span');
    reel.className = 'dial-reel';
    seq.forEach(d => {
      const cell = document.createElement('span');
      cell.textContent = String(d);
      reel.appendChild(cell);
    });

    const pctStep = 100 / seq.length;
    const startPct = dir > 0 ? 0 : -((seq.length - 1) * pctStep);
    const endPct = dir > 0 ? -((seq.length - 1) * pctStep) : 0;
    reel.style.transition = 'none';
    reel.style.transform = `translateY(${startPct}%)`;
    slot.appendChild(reel);
    wrap.appendChild(slot);
    anims.push({ reel, endPct, delay: Math.min(90, fromRight * 22) });
  }

  el.innerHTML = '';
  el.appendChild(wrap);
  void wrap.offsetWidth;
  requestAnimationFrame(() => {
    anims.forEach(({ reel, endPct, delay }) => {
      reel.style.transition = `transform 0.52s cubic-bezier(0.22, 1, 0.36, 1) ${delay}ms`;
      reel.style.transform = `translateY(${endPct}%)`;
    });
  });

  el._dialTimer = setTimeout(() => {
    if (el._dialText === text) el.textContent = text;
  }, 720);
}

function renderView() {
  const r = getRun();
  if (!r) return;
  const st = String(r.status || 'IDLE').toUpperCase();
  const age = getRunAgeSec(r);
  const stalled = (st === 'RUNNING' && age > 60);
  const hist = getRunHistory(r);
  const lat = r.latest || {};

  // Header
  document.getElementById('rh-title').textContent = prettyTitle(r.title, r);
  const stateEl = document.getElementById('rh-state');
  if (stalled) { stateEl.className = 'rh-state stalled'; stateEl.textContent = 'Stalled'; }
  else if (st === 'RUNNING') { stateEl.className = 'rh-state running'; stateEl.textContent = 'Running'; }
  else if (st === 'COMPLETED') { stateEl.className = 'rh-state completed'; stateEl.textContent = 'Completed'; }
  else { stateEl.className = 'rh-state'; stateEl.textContent = 'Idle'; }

  const tgt = r.exploiter_target ? r.exploiter_target.split(/[\\/]/).pop() : '';
  const metaParts = [r.phase, r.arch, `${Number(r.num_envs || 0).toLocaleString()} envs`, r.drill_mix ? 'Drill mix' : 'Pure R1'];
  if (r.mode !== undefined && r.mode !== null) metaParts.push(`mode ${r.mode}`);
  if (r.league_snapshots) metaParts.push(`league ${r.league_snapshots}`);
  if (r.sim2real) metaParts.push('Sim2Real');
  if (tgt) metaParts.push(`vs ${tgt}`);
  document.getElementById('rh-meta-btn').textContent = metaParts.filter(Boolean).join(' · ');
  document.getElementById('rh-meta-detail').textContent = `id: ${r.title}${tgt ? ` | target: ${r.exploiter_target}` : ''}${r.resume ? ` | resume: ${r.resume.split(/[\\/]/).pop()}` : ''}`;

  const pct = Math.min(100, Number(r.progress_pct || 0));
  const fill = document.getElementById('prog-fill');
  fill.style.width = `${pct}%`;
  fill.className = 'prog-fill ' + (stalled ? 'stalled' : (st === 'COMPLETED' ? 'completed' : ''));
  document.getElementById('prog-left').innerHTML = `<strong>${pct.toFixed(1)}%</strong>  ${Number(r.update || 0).toLocaleString()}/${Number(r.total_updates || 0).toLocaleString()} · ${fmtSteps(r.steps)}`;
  document.getElementById('prog-right').textContent = st === 'COMPLETED'
    ? `Done ${fmtDur(r.elapsed_s)}`
    : (st === 'RUNNING' ? `ETA ${fmtDur(r.eta_s)}` : `Elapsed ${fmtDur(r.elapsed_s)}`);

  // Trimmed histories for honest win rate & round stats
  const winHist = trimWarmup(hist, 'win');
  const avgHist = trimWarmup(hist, 'avgR');
  const wins = winHist.map(p => p.win);
  const winEma = computeEma(wins, 0.16);
  const avgRs = avgHist.map(p => p.avgR);
  const spsK = hist.map(p => p.sps / 1000);
  const vfs = hist.map(p => p.vf);
  const ents = hist.map(p => p.ent);

  const curWinText = lat.win !== undefined ? `${lat.win.toFixed(1)}%` : '—';
  const fWinEl = document.getElementById('f-win');
  if (lastRenderedRunId !== r.id) {
    fWinEl._dialText = null;
    fWinEl._dialNum = undefined;
    clearTimeout(fWinEl._dialTimer);
    lastRenderedRunId = r.id;
  }
  setDial(fWinEl, curWinText, lat.win);

  const deltaEl = document.getElementById('f-delta');
  if (winEma.length >= 6) {
    const d = winEma[winEma.length - 1] - winEma[Math.max(0, winEma.length - 10)];
    deltaEl.textContent = `${d >= 0 ? '+' : ''}${d.toFixed(1)}%`;
    deltaEl.className = 'delta ' + (d > 0.3 ? 'pos' : (d < -0.3 ? 'neg' : ''));
  } else {
    deltaEl.textContent = '';
  }

  const peakWin = wins.length ? Math.max(...wins) : (r.peak_win || 0);
  const curEma = winEma.length ? winEma[winEma.length - 1] : 0;
  document.getElementById('f-sub').innerHTML = wins.length
    ? `<span class="mono">EMA ${curEma.toFixed(1)}% · peak ${peakWin.toFixed(1)}%</span> <span class="loading-text" id="hero-loading" hidden>· loading…</span>`
    : `Win rate <span class="loading-text" id="hero-loading" hidden>· loading…</span>`;

  // 4-column secondary KPI strip
  document.getElementById('k-avgr').textContent = lat.avgR ? `R${lat.avgR.toFixed(1)}` : '—';
  document.getElementById('k-avgr-sub').textContent = avgRs.length ? `max R${Math.max(...avgRs).toFixed(1)}` : '—';
  document.getElementById('k-sps').textContent = lat.sps ? `${(lat.sps / 1000).toFixed(0)}k` : '—';
  document.getElementById('k-sps-sub').textContent = lat.x_rt ? `${(lat.x_rt / 1000).toFixed(0)}k× RT` : '—';
  document.getElementById('k-vf').textContent = lat.vf !== undefined ? lat.vf.toFixed(3) : '—';
  document.getElementById('k-vf-sub').textContent = lat.pg !== undefined ? `pg ${lat.pg >= 0 ? '+' : ''}${lat.pg.toFixed(4)}` : '—';
  document.getElementById('k-ent').textContent = lat.ent !== undefined ? lat.ent.toFixed(3) : '—';
  document.getElementById('k-ent-sub').textContent = `${hist.length || r.hist_len || 0} pts`;

  const meanSps = spsK.length ? spsK.reduce((a, b) => a + b, 0) / spsK.length : 0;
  document.getElementById('st-avgr').textContent = avgRs.length ? `R${Math.min(...avgRs).toFixed(1)}–R${Math.max(...avgRs).toFixed(1)}` : '—';
  document.getElementById('st-sps').textContent = meanSps ? `avg ${meanSps.toFixed(0)}k` : '—';

  // Primary chart (clean 0/25/50/75/100 round ticks!)
  drawChart('win', {
    hist: winHist,
    ys: winMode === 'raw' ? wins : winEma,
    ysRaw: winMode === 'both' ? wins : null,
    color: '#10b981',
    ticks: [0, 25, 50, 75, 100],
    refY: 50,
    fmtY: v => `${v.toFixed(0)}%`,
    tooltip: (p, i) => `<div><strong>${fmtSteps(p.steps)}</strong> <span class="tt-dim">upd ${p.upd}</span></div>` +
      `<div style="color:#10b981">WR ${p.win.toFixed(1)}% <span class="tt-dim">(EMA ${winEma[i].toFixed(1)}%)</span></div>` +
      `<div class="tt-dim">Round R${p.avgR.toFixed(1)}</div>`
  });

  // Secondary charts
  drawChart('avgr', {
    hist: avgHist, ys: avgRs, color: '#f59e0b', stroke: 1.75,
    fmtY: v => `R${Number.isInteger(v) ? v : v.toFixed(1)}`,
    tooltip: p => `<div><strong>${fmtSteps(p.steps)}</strong> <span class="tt-dim">upd ${p.upd}</span></div>` +
      `<div style="color:#f59e0b">Avg round R${p.avgR.toFixed(2)}</div>`
  });

  drawChart('sps', {
    hist, ys: spsK, color: '#3b82f6', stroke: 1.75,
    refY: meanSps || undefined,
    fmtY: v => `${v.toFixed(0)}k`,
    tooltip: p => `<div><strong>${fmtSteps(p.steps)}</strong> <span class="tt-dim">upd ${p.upd}</span></div>` +
      `<div style="color:#3b82f6">${(p.sps/1000).toFixed(1)}k SPS</div>` +
      `<div class="tt-dim">${(p.x_rt/1000).toFixed(0)}k× RT</div>`
  });

  drawChart('loss', {
    hist, ys: vfs, ys2: ents, color: '#a78bfa', color2: '#f43f5e', stroke: 1.75,
    fmtY: v => v >= 1 ? v.toFixed(1) : v.toFixed(2),
    fmtY2: v => v.toFixed(2),
    tooltip: p => {
      const sp = p.entC !== undefined
        ? `<div class="tt-dim">entC ${p.entC.toFixed(2)} · entF ${p.entF.toFixed(2)} · kl ${p.kl.toFixed(4)}</div>`
        : '';
      return `<div><strong>${fmtSteps(p.steps)}</strong> <span class="tt-dim">upd ${p.upd}</span></div>` +
        `<div style="color:#a78bfa">vf ${p.vf.toFixed(4)}</div>` +
        `<div style="color:#f43f5e">ent ${p.ent.toFixed(3)}</div>` +
        sp +
        `<div class="tt-dim">pg ${p.pg >= 0 ? '+' : ''}${p.pg.toFixed(5)}</div>`;
    }
  });

  updateConnBadge();
}

function filteredRuns() {
  return (STATE.runs || []).filter(r => {
    if (filterMode === 'running' && r.status !== 'RUNNING') return false;
    if (filterMode === 'league' && String(r.phase).toUpperCase() !== 'LEAGUE') return false;
    if (filterMode === 'exploit' && String(r.phase).toUpperCase() !== 'EXPLOIT') return false;
    if (filterMode === 'spatial' && String(r.phase).toUpperCase() !== 'SPATIAL') return false;
    if (searchQuery) {
      const hay = `${r.title} ${prettyTitle(r.title, r)} ${r.phase}`.toLowerCase();
      if (!hay.includes(searchQuery)) return false;
    }
    return true;
  });
}

function renderLedger() {
  const rows = filteredRuns();
  document.getElementById('run-count').textContent = String(rows.length);
  const key = rows.map(r => `${r.id}:${r.status}:${r.update}:${r.latest?.win}`).join('|');
  if (key === lastListKey) {
    document.querySelectorAll('.run-row').forEach(el => el.classList.toggle('selected', el.dataset.id === selectedId));
    return;
  }
  lastListKey = key;
  const list = document.getElementById('run-list');
  if (!rows.length) {
    list.innerHTML = `<div class="empty">No runs match this filter.</div>`;
    return;
  }
  list.innerHTML = rows.map(r => {
    const cls = r.status === 'RUNNING' ? 'running' : (r.status === 'COMPLETED' ? 'completed' : 'idle');
    const lat = r.latest || {};
    const pct = Math.min(100, Number(r.progress_pct || 0));
    const spark = r.spark || (r.history || []).slice(-48).map(p => [p.steps, p.win, p.avgR, p.sps / 1000]);
    const ph = String(r.phase || '').toUpperCase();
    const sel = r.id === selectedId ? 'selected' : '';
    const wr = lat.win !== undefined ? `${lat.win.toFixed(1)}%` : '—';
    const rnd = lat.avgR ? `R${lat.avgR.toFixed(1)}` : '—';
    const spd = lat.sps ? `${(lat.sps / 1000).toFixed(0)}k` : '—';
    return `<button type="button" class="run-row ${sel}" data-id="${esc(r.id)}" onclick="selectRun(this.dataset.id)">
      <div style="min-width:0">
        <div class="rr-name"><span class="rr-dot ${cls}"></span><span class="rr-title">${esc(prettyTitle(r.title, r))}</span></div>
        <div class="rr-sub">${esc(r.title)}</div>
        <div class="rr-mob">${esc(ph)} · ${pct.toFixed(0)}% · ${rnd}</div>
      </div>
      <div class="col-d mono" style="font-size:11px;color:${ph === 'LEAGUE' ? 'var(--info)' : (ph === 'SPATIAL' ? '#22d3ee' : 'var(--warn)')}">${esc(ph)}</div>
      <div class="col-d">
        <div class="mono" style="font-size:11px;color:var(--ink-2)">${pct.toFixed(0)}%</div>
        <div class="rr-bar ${cls}"><div style="width:${pct}%"></div></div>
      </div>
      <div class="right mono" style="font-size:13px;font-weight:600;color:${cls === 'running' ? 'var(--live)' : 'var(--ink)'}">${wr}</div>
      <div class="right mono col-d" style="font-size:12px;color:var(--warn)">${rnd}</div>
      <div class="right mono col-d" style="font-size:12px;color:var(--ink-2)">${spd}</div>
      <div class="rr-spark">${buildSpark(spark, cls === 'running' ? '#10b981' : '#3b82f6')}</div>
    </button>`;
  }).join('');
}

function applySnapshot(next) {
  if (next.server_now) serverOffsetSec = Number(next.server_now) - Date.now() / 1000;
  STATE = next;
  const runs = STATE.runs || [];
  const cur = runs.find(r => r.id === selectedId);
  if (!cur) {
    // Initial load or previously selected run disappeared
    selectedId = STATE.active_id || (runs[0] && runs[0].id) || null;
  } else if (autoFollow && cur.status !== 'RUNNING') {
    // Only follow another running job once the one we were watching stops running
    const nextRunning = runs.find(r => r.status === 'RUNNING');
    if (nextRunning) selectedId = nextRunning.id;
  }
  renderLiveStrip();
  renderView();
  renderLedger();
  updateConnBadge();
}

let rzT = null;
window.addEventListener('resize', () => { clearTimeout(rzT); rzT = setTimeout(renderView, 80); });
['win', 'avgr', 'sps', 'loss'].forEach(bindHover);
applySnapshot(STATE, false);

if (LIVE_MODE) {
  setInterval(() => updateConnBadge(false), 1000);
  let fallbackT = null;
  const startFallback = () => {
    if (fallbackT) return;
    fallbackT = setInterval(async () => {
      try {
        const res = await fetch('/api/status', { cache: 'no-store' });
        if (res.ok) { streamConnected = true; applySnapshot(await res.json(), true); }
      } catch (_) { streamConnected = false; updateConnBadge(false); }
    }, 2000);
  };
  const stopFallback = () => { if (fallbackT) { clearInterval(fallbackT); fallbackT = null; } };

  if (window.EventSource) {
    const es = new EventSource('/api/stream');
    es.addEventListener('open', () => { streamConnected = true; stopFallback(); updateConnBadge(false); });
    es.addEventListener('snapshot', e => {
      streamConnected = true;
      stopFallback();
      try { applySnapshot(JSON.parse(e.data), true); } catch (_) {}
    });
    es.addEventListener('error', () => { streamConnected = false; updateConnBadge(false); startFallback(); });
  } else {
    startFallback();
  }

  if ('serviceWorker' in navigator) {
    window.addEventListener('load', () => {
      navigator.serviceWorker.register('/sw.js', { scope: '/' }).catch(() => {});
    });
  }
}
</script>
</body>
</html>
"""


def build_html(payload: dict, live_poll: bool = False) -> str:
    stream_payload = _build_stream_payload(payload) if live_poll else payload
    safe_json = json.dumps(stream_payload).replace("</", "<\\/")
    return (
        HTML_TEMPLATE
        .replace("__LIVE_MODE__", "true" if live_poll else "false")
        .replace("__DATA_JSON__", safe_json)
    )


def serve_dashboard(port: int, explicit_log: str | None, open_browser: bool):
    store = LiveStore(explicit_log)
    icon_cache: dict[str, bytes] = {}
    for icon_name in ("icon-180.png", "icon-192.png", "icon-512.png", "icon-512-maskable.png"):
        icon_path = ASSETS_DIR / icon_name
        if icon_path.exists():
            icon_cache[f"/{icon_name}"] = icon_path.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send_bytes(
            self,
            body: bytes,
            content_type: str,
            status: int = 200,
            cache_control: str = "no-store",
            extra_headers: dict[str, str] | None = None,
        ):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache_control)
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            try:
                parsed = urlparse(self.path)
                if parsed.path == "/manifest.webmanifest":
                    self._send_bytes(PWA_MANIFEST, "application/manifest+json; charset=utf-8", cache_control="public, max-age=3600")
                elif parsed.path == "/sw.js":
                    self._send_bytes(
                        PWA_SW_JS,
                        "application/javascript; charset=utf-8",
                        cache_control="no-cache",
                        extra_headers={"Service-Worker-Allowed": "/"},
                    )
                elif parsed.path in icon_cache:
                    self._send_bytes(icon_cache[parsed.path], "image/png", cache_control="public, max-age=86400")
                elif parsed.path == "/api/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
                    self.send_header("Connection", "keep-alive")
                    self.send_header("X-Accel-Buffering", "no")
                    self.end_headers()
                    self.wfile.write(b"retry: 1500\n\n")
                    version, data = store.snapshot()
                    self.wfile.write(b"event: snapshot\ndata: " + data + b"\n\n")
                    self.wfile.flush()
                    while True:
                        nxt = store.wait_next(version, timeout=15.0)
                        if nxt is None:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                            continue
                        version, data = nxt
                        self.wfile.write(b"event: snapshot\ndata: " + data + b"\n\n")
                        self.wfile.flush()
                elif parsed.path == "/api/status":
                    self._send_bytes(store.full_json(), "application/json; charset=utf-8")
                elif parsed.path == "/api/run":
                    qs = parse_qs(parsed.query)
                    rid = (qs.get("id") or [""])[0]
                    body = store.get_run_json(rid) if rid else None
                    if body is None:
                        self._send_bytes(b'{"error":"not_found"}', "application/json; charset=utf-8", status=404)
                    else:
                        self._send_bytes(body, "application/json; charset=utf-8")
                else:
                    html = build_html(store.full_payload(), live_poll=True).encode("utf-8")
                    self._send_bytes(html, "text/html; charset=utf-8")
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError, OSError):
                pass

    class FastServer(ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

        def handle_error(self, request, client_address):
            import sys
            exc = sys.exc_info()[1]
            if isinstance(exc, (ConnectionAbortedError, ConnectionResetError, BrokenPipeError, TimeoutError)):
                return
            super().handle_error(request, client_address)

    url = f"http://127.0.0.1:{port}"
    print(f"Live BTDB1 Training Dashboard (SSE) running at {url} (Ctrl+C to stop)", flush=True)
    if open_browser:
        webbrowser.open(url)
    FastServer(("127.0.0.1", port), Handler).serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=str, default="", help="Optional explicit log path")
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    ap.add_argument("--render", action="store_true", help="Write standalone HTML snapshot")
    ap.add_argument("--serve", action="store_true", help="Serve live auto-refreshing SSE dashboard")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--open", action="store_true", help="Open browser when using --serve")
    args = ap.parse_args()

    explicit = args.log or None
    if args.serve:
        serve_dashboard(args.port, explicit, args.open)
        return

    payload = load_all_runs(explicit)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_html(payload, live_poll=False), encoding="utf-8")
    runs = payload["runs"]
    summary = ", ".join(f"{r['title']}:{r['status']}({r['progress_pct']:.0f}%)" for r in runs[:8])
    print(f"Wrote dashboard -> {out_path} ({len(runs)} run(s): {summary})")


if __name__ == "__main__":
    main()
