"""
Live BTDB1 RL Training Progress Dashboard (Single-Run & Multi-Run / Multi-Exploiter).

Auto-discovers active and recent training runs from:
  1. logs/runs/*.json (written per-process by rl/train_ppo.py — supports simultaneous parallel runs!)
  2. Multi-stage / sequential batch logs in logs/*.log or T3/Antigravity task logs
     (parses EVERY 'Training Recurrent GRU-PPO' block so sequential exploiter batches show all runs side-by-side!)
  3. logs/current_run.json (single-run fallback)

Usage:
  # Generate standalone HTML snapshot -> logs/training_dashboard.html
  .venv\\Scripts\\python.exe tools/training_dashboard.py --render

  # Start live auto-refreshing local dashboard (opens http://127.0.0.1:8765)
  .venv\\Scripts\\python.exe tools/training_dashboard.py --serve --open
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import time
import webbrowser

ROOT = Path(__file__).resolve().parent.parent
STATUS_JSON = ROOT / "logs" / "current_run.json"
RUNS_DIR = ROOT / "logs" / "runs"
DEFAULT_OUT = ROOT / "logs" / "training_dashboard.html"

LINE_RE = re.compile(
    r"\[(LEAGUE|EXPLOIT|CURRIC)\]\s+upd=\s*(\d+)/(\d+)\s*\|\s*steps=\s*(\d+)\s*\|\s*"
    r"SPS=\s*([\d.]+)\s*\(\s*([\d.]+)x RT\)\s*\|\s*win=\s*([\d.]+)%\s*\|\s*"
    r"avgR=\s*([\d.]+)\s*\|\s*pg=\s*([+-]?[\d.]+)\s+vf=\s*([\d.]+)\s+ent=\s*([\d.]+)"
)
ENV_RE = re.compile(r"num_envs=(\d+).*?learners=(\d+).*?frame_skip=(\d+),\s*drill_mix=(\w+)")
RESUME_RE = re.compile(r"Resumed from (\S+) at update (\d+)")
TARGET_RE = re.compile(r"EXPLOITER MODE: frozen target = (\S+)\s*\(hidden=(\d+),\s*gru=(\d+)\)")
BANNER_RE = re.compile(r"^===\s*(.+?)\s*===$", re.M)
EXPORT_RE = re.compile(r"Exported GRU-AI eval replay")
START_MARKER = "Training Recurrent GRU-PPO"


def _find_candidate_logs() -> list[Path]:
    cands: list[Path] = []
    logs_dir = ROOT / "logs"
    if logs_dir.exists():
        cands.extend(logs_dir.glob("*.log"))
    t3_root = Path(os.environ.get("USERPROFILE", "")) / ".t3" / "userdata" / "providers" / "antigravity"
    if t3_root.exists():
        for p in t3_root.glob("*/antigravity-acp/brain/*/.system_generated/tasks/task-*.log"):
            cands.append(p)
    cands.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)
    return cands[:40]


def _parse_block(path: Path, block: str, prefix_before: str, block_idx: int, is_last: bool, mtime: float) -> dict | None:
    matches = list(LINE_RE.finditer(block))
    if not matches:
        return None

    banners = BANNER_RE.findall(prefix_before)
    run_title = banners[-1] if banners else (f"{path.stem} #{block_idx + 1}" if block_idx > 0 else path.stem)

    env_m = ENV_RE.search(block)
    num_envs = int(env_m.group(1)) if env_m else 2048
    learners = int(env_m.group(2)) if env_m else 2048
    drill_mix = (env_m.group(4) == "True") if env_m else True

    res_m = RESUME_RE.search(block)
    resume_from = res_m.group(1) if res_m else ""
    start_upd = int(res_m.group(2)) if res_m else 1

    tgt_m = TARGET_RE.search(block)
    if tgt_m:
        arch = f"{tgt_m.group(2)}/{tgt_m.group(3)}"
    elif "768" in run_title or "768" in resume_from:
        arch = "768/512"
    else:
        arch = "512/384"

    low = (run_title + " " + resume_from).lower()
    if "oldschool" in low:
        data_dir = "data_oldschool"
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


def _parse_log_blocks(path: Path) -> list[dict]:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
        mtime = path.stat().st_mtime
    except Exception:
        return []
    if not LINE_RE.search(text):
        return []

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
    if j.get("status") == "RUNNING" and (time.time() - j.get("updated_at", 0)) > 180:
        j["status"] = "IDLE"
    return j


def load_all_runs(explicit_log: str | None = None) -> dict:
    now = time.time()
    runs: list[dict] = []

    if explicit_log:
        runs = _parse_log_blocks(Path(explicit_log))
    else:
        # 1. Per-run JSON files from logs/runs/*.json (covers simultaneous parallel runs!)
        json_runs: list[dict] = []
        if RUNS_DIR.exists():
            for p in sorted(RUNS_DIR.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)[:16]:
                try:
                    j = _normalize_json_run(json.loads(p.read_text(encoding="utf-8")), str(p), f"run:{p.stem}")
                    if j is None:
                        continue
                    age = now - float(j.get("updated_at", 0))
                    if j["status"] == "RUNNING" or age <= 3600.0:
                        json_runs.append(j)
                except Exception:
                    pass

        # 2. Active multi-stage/batch log (e.g. 3 sequential exploiters in one task log)
        log_runs: list[dict] = []
        for p in _find_candidate_logs():
            parsed = _parse_log_blocks(p)
            if parsed:
                log_runs = parsed
                break

        # Merge: keep all recent logs/runs/*.json runs (2s live cadence), and also retain
        # any earlier completed blocks from the active batch log that don't have a JSON file yet!
        def _sig(r: dict) -> tuple:
            return (int(r.get("start_update", 0)), int(r.get("total_updates", 0)), str(r.get("phase", "")))

        best_json_ts = max((r.get("updated_at", 0) for r in json_runs), default=0.0)
        best_log_ts = max((r.get("updated_at", 0) for r in log_runs), default=0.0)

        merged: list[dict] = []
        json_by_sig = {_sig(r): r for r in json_runs}

        # If the batch log is from the current session (within 15 min of latest JSON), use it to keep batch order + earlier blocks
        if log_runs and (best_json_ts == 0.0 or best_log_ts >= best_json_ts - 900.0):
            used_sigs: set[tuple] = set()
            for lr in log_runs:
                s = _sig(lr)
                if s in json_by_sig:
                    jr = dict(json_by_sig[s])
                    # Preserve rich banner title from the batch log (e.g. "[2/3] Exp6_E2 ...")
                    if lr.get("title") and "[" in lr["title"]:
                        jr["title"] = lr["title"]
                    merged.append(jr)
                    used_sigs.add(s)
                else:
                    merged.append(lr)
            for jr in sorted(json_runs, key=lambda r: r.get("started_at", r.get("updated_at", 0))):
                if _sig(jr) not in used_sigs:
                    merged.append(jr)
            runs = merged
        elif json_runs:
            runs = sorted(json_runs, key=lambda r: r.get("started_at", r.get("updated_at", 0)))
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
    active_id = running[-1]["id"] if running else runs[-1]["id"]
    return {
        "runs": runs,
        "active_id": active_id,
        "updated_at": now,
    }


def build_html(payload: dict, live_poll: bool = False) -> str:
    data_json = json.dumps(payload)
    standalone_css = (
        """
  :root {
    --background: #0d1117;
    --foreground: #e6edf3;
    --muted: #1c2128;
    --muted-foreground: #8b949e;
    --card: #161b22;
    --secondary: #1c2128;
    --border: rgba(240, 246, 252, 0.12);
    --primary: #58a6ff;
    --success: #3fb950;
    --warning: #d29922;
    --destructive: #f85149;
    --chart-1: #58a6ff;
    --chart-2: #3fb950;
    --chart-3: #d29922;
    --chart-4: #bc8cff;
    --chart-5: #f778ba;
    --radius: 10px;
    --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    --font-mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  }
  body { background: var(--background); padding: 18px; max-width: 1080px; margin: 0 auto; }
"""
        if live_poll
        else ""
    )
    poll_js = (
        """
async function pollStatus() {
  try {
    const r = await fetch('/api/status', { cache: 'no-store' });
    if (r.ok) {
      const d = await r.json();
      updateState(d);
    }
  } catch (_) {}
}
setInterval(pollStatus, 1500);
"""
        if live_poll
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>BTDB1 RL Training Dashboard</title>
<style>
{standalone_css}
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    font-family: var(--font-sans);
    color: var(--foreground);
    font-size: 13px;
    line-height: 1.4;
  }}
  .wrap {{
    display: flex;
    flex-direction: column;
    gap: 12px;
    width: 100%;
  }}
  .tabbar {{
    display: none;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    padding: 6px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
  }}
  .tabbar.visible {{ display: flex; }}
  .tab-btn {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 11px;
    border-radius: calc(var(--radius) - 3px);
    border: 1px solid transparent;
    background: transparent;
    color: var(--muted-foreground);
    font-family: var(--font-sans);
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.12s ease;
  }}
  .tab-btn:hover {{
    color: var(--foreground);
    background: color-mix(in srgb, var(--foreground) 6%, transparent);
  }}
  .tab-btn.active {{
    color: var(--foreground);
    background: color-mix(in srgb, var(--primary) 14%, transparent);
    border-color: color-mix(in srgb, var(--primary) 45%, transparent);
  }}
  .tab-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    flex-shrink: 0;
  }}
  .tab-dot.running {{ background: var(--success); }}
  .tab-dot.completed {{ background: var(--primary); }}
  .tab-dot.idle {{ background: var(--muted-foreground); }}
  .tab-wr {{
    font-family: var(--font-mono);
    font-size: 11px;
    color: var(--muted-foreground);
  }}
  .tab-btn.active .tab-wr {{ color: var(--foreground); }}

  /* Multi-run overview grid ("All Runs") */
  .overview-grid {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
  }}
  @media (max-width: 700px) {{
    .overview-grid {{ grid-template-columns: 1fr; }}
  }}
  .run-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 13px 15px;
    display: flex;
    flex-direction: column;
    gap: 9px;
    cursor: pointer;
    transition: border-color 0.15s ease;
  }}
  .run-card:hover {{
    border-color: color-mix(in srgb, var(--primary) 55%, transparent);
  }}
  .run-card.running {{
    border-color: color-mix(in srgb, var(--success) 45%, transparent);
  }}
  .rc-top {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }}
  .rc-title {{
    font-size: 13.5px;
    font-weight: 600;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .rc-metrics {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 6px;
  }}
  .rc-m {{
    background: color-mix(in srgb, var(--foreground) 4%, transparent);
    border-radius: 7px;
    padding: 6px 8px;
  }}
  .rc-ml {{
    font-size: 10px;
    text-transform: uppercase;
    color: var(--muted-foreground);
    letter-spacing: 0.04em;
  }}
  .rc-mv {{
    font-size: 14px;
    font-weight: 700;
    font-family: var(--font-mono);
  }}
  .rc-ms {{
    font-size: 10px;
    color: var(--muted-foreground);
    font-family: var(--font-mono);
  }}
  .spark-box {{
    width: 100%;
    height: 82px;
  }}
  .spark-box svg {{
    width: 100%;
    height: 82px;
    display: block;
    overflow: visible;
  }}

  /* Single-run detail view */
  .header {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    padding: 14px 16px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
  }}
  .title-block {{
    display: flex;
    flex-direction: column;
    gap: 3px;
    width: 100%;
    min-width: 0;
  }}
  .title-row {{
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }}
  .run-title {{
    font-size: 15px;
    font-weight: 600;
    letter-spacing: -0.01em;
  }}
  .badge {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    font-family: var(--font-mono);
    border: 1px solid var(--border);
    flex-shrink: 0;
  }}
  .badge.running {{ color: var(--success); border-color: color-mix(in srgb, var(--success) 45%, transparent); }}
  .badge.completed {{ color: var(--primary); border-color: color-mix(in srgb, var(--primary) 45%, transparent); }}
  .badge.idle {{ color: var(--muted-foreground); }}
  .dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: currentColor;
  }}
  .submeta {{
    font-size: 11.5px;
    color: var(--muted-foreground);
    font-family: var(--font-mono);
  }}
  .prog-wrap {{
    width: 100%;
    margin-top: 6px;
  }}
  .prog-labels {{
    display: flex;
    justify-content: space-between;
    font-size: 11.5px;
    font-family: var(--font-mono);
    color: var(--muted-foreground);
    margin-bottom: 4px;
  }}
  .prog-labels strong {{ color: var(--foreground); }}
  .prog-track {{
    width: 100%;
    height: 8px;
    background: color-mix(in srgb, var(--foreground) 10%, transparent);
    border-radius: 999px;
    overflow: hidden;
  }}
  .prog-fill {{
    height: 100%;
    background: linear-gradient(90deg, var(--chart-1), var(--chart-2));
    border-radius: 999px;
    transition: width 0.35s ease;
  }}
  .kpis {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
  }}
  @media (max-width: 560px) {{
    .kpis {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}
  .kpi {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 3px;
  }}
  .kpi-label {{
    font-size: 11px;
    color: var(--muted-foreground);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  .kpi-val {{
    font-size: 19px;
    font-weight: 700;
    font-family: var(--font-mono);
    letter-spacing: -0.02em;
  }}
  .kpi-sub {{
    font-size: 11px;
    color: var(--muted-foreground);
    font-family: var(--font-mono);
  }}
  .charts {{
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
  }}
  @media (max-width: 560px) {{
    .charts {{ grid-template-columns: 1fr; }}
  }}
  .chart-card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 12px 14px 10px;
    display: flex;
    flex-direction: column;
    gap: 6px;
  }}
  .chart-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
  }}
  .chart-title {{ font-size: 12px; font-weight: 600; }}
  .chart-stat {{ font-size: 11.5px; font-family: var(--font-mono); color: var(--muted-foreground); }}
  .chart-box {{ width: 100%; height: 128px; }}
  .chart-box svg {{ width: 100%; height: 128px; display: block; overflow: visible; }}
  .hidden {{ display: none !important; }}
</style>
</head>
<body>
<div class="wrap" id="app">
  <div class="tabbar" id="tabbar"></div>

  <div class="overview-grid hidden" id="overview-view"></div>

  <div class="wrap hidden" id="detail-view">
    <div class="header">
      <div class="title-block">
        <div class="title-row" style="justify-content:space-between;">
          <div class="title-row">
            <span class="run-title" id="run-title">Training Run</span>
            <span class="badge running" id="status-badge"><span class="dot"></span><span id="status-text">RUNNING</span></span>
          </div>
          <span class="submeta" id="eta-text">ETA --</span>
        </div>
        <div class="submeta" id="run-meta"></div>
        <div class="prog-wrap">
          <div class="prog-labels">
            <span id="prog-left">upd 0 / 0</span>
            <span id="prog-right"><strong>0.0%</strong></span>
          </div>
          <div class="prog-track"><div class="prog-fill" id="prog-fill" style="width:0%;"></div></div>
        </div>
      </div>
    </div>

    <div class="kpis">
      <div class="kpi">
        <div class="kpi-label">Throughput</div>
        <div class="kpi-val" id="kpi-sps" style="color:var(--chart-1)">--</div>
        <div class="kpi-sub" id="kpi-xrt">--</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Win Rate</div>
        <div class="kpi-val" id="kpi-win" style="color:var(--chart-2)">--</div>
        <div class="kpi-sub" id="kpi-win-sub">--</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Avg Round</div>
        <div class="kpi-val" id="kpi-avgr" style="color:var(--chart-3)">--</div>
        <div class="kpi-sub" id="kpi-avgr-sub">--</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Value / Entropy</div>
        <div class="kpi-val" id="kpi-vf" style="color:var(--chart-4)">--</div>
        <div class="kpi-sub" id="kpi-ent">--</div>
      </div>
    </div>

    <div class="charts">
      <div class="chart-card">
        <div class="chart-head">
          <span class="chart-title">Win Rate (%)</span>
          <span class="chart-stat" id="st-win">--</span>
        </div>
        <div class="chart-box" id="ch-win"></div>
      </div>
      <div class="chart-card">
        <div class="chart-head">
          <span class="chart-title">Avg Match Depth (Round)</span>
          <span class="chart-stat" id="st-avgr">--</span>
        </div>
        <div class="chart-box" id="ch-avgr"></div>
      </div>
      <div class="chart-card">
        <div class="chart-head">
          <span class="chart-title">Throughput (k SPS)</span>
          <span class="chart-stat" id="st-sps">--</span>
        </div>
        <div class="chart-box" id="ch-sps"></div>
      </div>
      <div class="chart-card">
        <div class="chart-head">
          <span class="chart-title">Value Loss (vf) &amp; Entropy (ent)</span>
          <span class="chart-stat" id="st-vf">--</span>
        </div>
        <div class="chart-box" id="ch-vf"></div>
      </div>
    </div>
  </div>
</div>

<script>
let STATE = {data_json};
let selectedTab = (STATE.runs && STATE.runs.length > 1) ? '__all__' : (STATE.active_id || null);

function fmtDur(sec) {{
  const s = Math.max(0, Math.round(sec || 0));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  return h > 0 ? `${{h}}h ${{String(m).padStart(2,'0')}}m` : `${{m}}m ${{String(r).padStart(2,'0')}}s`;
}}
function fmtSteps(n) {{
  if (n >= 1e9) return (n / 1e9).toFixed(2) + 'B';
  if (n >= 1e6) return (n / 1e6).toFixed(1) + 'M';
  if (n >= 1e3) return (n / 1e3).toFixed(1) + 'k';
  return String(n);
}}
function statusCls(st) {{
  const u = (st || 'IDLE').toUpperCase();
  return u === 'RUNNING' ? 'running' : (u === 'COMPLETED' ? 'completed' : 'idle');
}}

function buildSvgLine(gradId, xs, ys, color, opts = {{}}) {{
  const W = opts.W || 320, H = opts.H || 128;
  if (!xs.length) {{
    return `<svg viewBox="0 0 ${{W}} ${{H}}"><text x="${{W/2}}" y="${{H/2 + 4}}" text-anchor="middle" fill="var(--muted-foreground)" font-size="11">Waiting for log points...</text></svg>`;
  }}
  const padL = opts.padL ?? 34, padR = 8, padT = 8, padB = opts.padB ?? 20;
  const pw = W - padL - padR, ph = H - padT - padB;
  const ys2 = opts.ys2 || null;
  let yMin = opts.yMin !== undefined ? opts.yMin : Math.min(...ys);
  let yMax = opts.yMax !== undefined ? opts.yMax : Math.max(...ys);
  if (ys2 && ys2.length) {{
    yMin = Math.min(yMin, ...ys2);
    yMax = Math.max(yMax, ...ys2);
  }}
  if (Math.abs(yMax - yMin) < 1e-6) {{ yMin -= 1; yMax += 1; }}
  const yPad = (yMax - yMin) * 0.12;
  const lo = opts.yMin !== undefined ? opts.yMin : Math.max(0, yMin - yPad);
  const hi = opts.yMax !== undefined ? opts.yMax : (yMax + yPad);
  const xLo = xs[0], xHi = xs[xs.length - 1] === xs[0] ? xs[0] + 1 : xs[xs.length - 1];

  const sx = x => padL + ((x - xLo) / (xHi - xLo)) * pw;
  const sy = y => padT + (1 - (y - lo) / (hi - lo)) * ph;

  const pts = xs.map((x, i) => `${{sx(x).toFixed(1)}},${{sy(ys[i]).toFixed(1)}}`).join(' ');
  const area = `${{sx(xs[0]).toFixed(1)}},${{(padT + ph).toFixed(1)}} ${{pts}} ${{sx(xs[xs.length-1]).toFixed(1)}},${{(padT + ph).toFixed(1)}}`;

  const nGrid = opts.nGrid || 3;
  let grid = '';
  for (let i = 0; i <= nGrid; i++) {{
    const frac = i / nGrid;
    const yv = lo + (hi - lo) * (1 - frac);
    const yp = padT + ph * frac;
    const lbl = opts.fmtY ? opts.fmtY(yv) : yv.toFixed(1);
    grid += `<line x1="${{padL}}" y1="${{yp.toFixed(1)}}" x2="${{W - padR}}" y2="${{yp.toFixed(1)}}" stroke="var(--border)" stroke-dasharray="2,3" />`;
    grid += `<text x="${{padL - 5}}" y="${{(yp + 3.5).toFixed(1)}}" text-anchor="end" fill="var(--muted-foreground)" font-size="9.5" font-family="var(--font-mono)">${{lbl}}</text>`;
  }}
  const xTicks = [xs[0], xs[Math.floor(xs.length / 2)], xs[xs.length - 1]];
  let xAxis = '';
  xTicks.forEach((xv, idx) => {{
    const anchor = idx === 0 ? 'start' : (idx === 2 ? 'end' : 'middle');
    xAxis += `<text x="${{sx(xv).toFixed(1)}}" y="${{H - 4}}" text-anchor="${{anchor}}" fill="var(--muted-foreground)" font-size="9.5" font-family="var(--font-mono)">${{fmtSteps(xv)}}</text>`;
  }});

  let secondLine = '';
  if (ys2 && ys2.length) {{
    const pts2 = xs.map((x, i) => `${{sx(x).toFixed(1)}},${{sy(ys2[i]).toFixed(1)}}`).join(' ');
    secondLine = `<polyline fill="none" stroke="${{opts.color2}}" stroke-width="1.8" stroke-dasharray="4,2" points="${{pts2}}" />`;
  }}

  const lastX = sx(xs[xs.length - 1]).toFixed(1);
  const lastY = sy(ys[ys.length - 1]).toFixed(1);
  return `<svg viewBox="0 0 ${{W}} ${{H}}">
    <defs>
      <linearGradient id="${{gradId}}" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="${{color}}" stop-opacity="0.26" />
        <stop offset="100%" stop-color="${{color}}" stop-opacity="0.01" />
      </linearGradient>
    </defs>
    ${{grid}}
    <polygon fill="url(#${{gradId}})" points="${{area}}" />
    <polyline fill="none" stroke="${{color}}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="${{pts}}" />
    ${{secondLine}}
    <circle cx="${{lastX}}" cy="${{lastY}}" r="3.2" fill="${{color}}" />
    ${{xAxis}}
  </svg>`;
}}

function drawChart(containerId, xs, ys, color, opts = {{}}) {{
  document.getElementById(containerId).innerHTML = buildSvgLine('g-' + containerId, xs, ys, color, opts);
}}

function selectTab(id) {{
  selectedTab = id;
  renderAll();
}}

function renderTabs(runs) {{
  const bar = document.getElementById('tabbar');
  if (runs.length <= 1) {{
    bar.classList.remove('visible');
    return;
  }}
  bar.classList.add('visible');
  const runningCnt = runs.filter(r => r.status === 'RUNNING').length;
  let html = `<button class="tab-btn ${{selectedTab === '__all__' ? 'active' : ''}}" onclick="selectTab('__all__')">` +
    `<span class="tab-dot ${{runningCnt > 0 ? 'running' : 'completed'}}"></span>` +
    `<span>All Runs (${{runs.length}})</span></button>`;

  runs.forEach((r, idx) => {{
    const active = selectedTab === r.id ? 'active' : '';
    const wr = r.latest && r.latest.win !== undefined ? `${{r.latest.win.toFixed(0)}}%` : '--';
    const shortTitle = (r.title || `Run ${{idx+1}}`).replace(/\\s*\\([^)]*steps\\)/i, '');
    html += `<button class="tab-btn ${{active}}" onclick="selectTab('${{r.id.replace(/'/g, "\\\\'")}}')">` +
      `<span class="tab-dot ${{statusCls(r.status)}}"></span>` +
      `<span>${{shortTitle}}</span>` +
      `<span class="tab-wr">${{wr}}</span></button>`;
  }});
  bar.innerHTML = html;
}}

function renderOverview(runs) {{
  const grid = document.getElementById('overview-view');
  grid.innerHTML = runs.map((d, idx) => {{
    const st = (d.status || 'IDLE').toUpperCase();
    const cls = statusCls(st);
    const lat = d.latest || {{}};
    const hist = d.history || [];
    const xs = hist.map(p => p.steps);
    const wins = hist.map(p => p.win);
    const peakWin = wins.length ? Math.max(...wins) : 0;
    const spark = buildSvgLine(`sp-${{idx}}`, xs, wins, 'var(--chart-2)', {{
      W: 360, H: 82, nGrid: 2, yMin: 0, yMax: 100, padL: 32, padB: 16,
      fmtY: v => v.toFixed(0) + '%'
    }});
    const timeStr = st === 'COMPLETED' ? `Done ${{fmtDur(d.elapsed_s)}}` : `ETA ${{fmtDur(d.eta_s)}}`;
    return `
      <div class="run-card ${{cls}}" onclick="selectTab('${{d.id.replace(/'/g, "\\\\'")}}')">
        <div class="rc-top">
          <span class="rc-title" title="${{d.title}}">${{d.title}}</span>
          <span class="badge ${{cls}}"><span class="dot"></span>${{st}}</span>
        </div>
        <div class="prog-wrap" style="margin-top:0;">
          <div class="prog-labels">
            <span>upd ${{d.update.toLocaleString()}}/${{d.total_updates.toLocaleString()}} (${{fmtSteps(d.steps)}}/${{fmtSteps(d.target_steps)}})</span>
            <span><strong>${{d.progress_pct.toFixed(0)}}%</strong> · ${{timeStr}}</span>
          </div>
          <div class="prog-track"><div class="prog-fill" style="width:${{Math.min(100, d.progress_pct)}}%;"></div></div>
        </div>
        <div class="rc-metrics">
          <div class="rc-m">
            <div class="rc-ml">Win Rate</div>
            <div class="rc-mv" style="color:var(--chart-2)">${{lat.win !== undefined ? lat.win.toFixed(1) + '%' : '--'}}</div>
            <div class="rc-ms">peak ${{peakWin.toFixed(1)}}%</div>
          </div>
          <div class="rc-m">
            <div class="rc-ml">Speed</div>
            <div class="rc-mv" style="color:var(--chart-1)">${{lat.sps ? (lat.sps/1000).toFixed(0) + 'k' : '--'}}</div>
            <div class="rc-ms">${{lat.x_rt ? (lat.x_rt/1000).toFixed(0) + 'k× RT' : '--'}}</div>
          </div>
          <div class="rc-m">
            <div class="rc-ml">Avg Rnd</div>
            <div class="rc-mv" style="color:var(--chart-3)">${{lat.avgR ? 'R' + lat.avgR.toFixed(1) : '--'}}</div>
            <div class="rc-ms">${{d.phase}}</div>
          </div>
          <div class="rc-m">
            <div class="rc-ml">vf / ent</div>
            <div class="rc-mv" style="color:var(--chart-4)">${{lat.vf !== undefined ? lat.vf.toFixed(2) : '--'}}</div>
            <div class="rc-ms">ent ${{lat.ent !== undefined ? lat.ent.toFixed(2) : '--'}}</div>
          </div>
        </div>
        <div class="spark-box">${{spark}}</div>
      </div>`;
  }}).join('');
}}

function renderDetail(d) {{
  document.getElementById('run-title').textContent = d.title || 'BTDB1 RL Training';
  const st = (d.status || 'IDLE').toUpperCase();
  const badge = document.getElementById('status-badge');
  badge.className = 'badge ' + statusCls(st);
  document.getElementById('status-text').textContent = st;
  document.getElementById('eta-text').textContent = st === 'COMPLETED'
    ? `Done in ${{fmtDur(d.elapsed_s)}}`
    : `Elapsed ${{fmtDur(d.elapsed_s)}} · ETA ${{fmtDur(d.eta_s)}}`;

  document.getElementById('run-meta').textContent =
    `${{d.arch}} · ${{d.data_dir}} · ${{d.num_envs}} envs (${{d.learners}} learners) · ` +
    `${{d.sim2real ? 'Sim2Real ±15%' : 'FullObs'}} · ${{d.drill_mix ? 'DrillMix ON' : 'Pure R1'}}`;

  document.getElementById('prog-left').textContent =
    `upd ${{d.update.toLocaleString()}} / ${{d.total_updates.toLocaleString()}}  (${{fmtSteps(d.steps)}} / ${{fmtSteps(d.target_steps)}} steps)`;
  document.getElementById('prog-right').innerHTML = `<strong>${{d.progress_pct.toFixed(1)}}%</strong>`;
  document.getElementById('prog-fill').style.width = `${{Math.min(100, d.progress_pct)}}%`;

  const lat = d.latest || {{}};
  const hist = d.history || [];
  const xs = hist.map(p => p.steps);
  const wins = hist.map(p => p.win);
  const avgRs = hist.map(p => p.avgR);
  const spsK = hist.map(p => p.sps / 1000);
  const vfs = hist.map(p => p.vf);
  const ents = hist.map(p => p.ent);

  document.getElementById('kpi-sps').textContent = lat.sps ? `${{(lat.sps / 1000).toFixed(0)}}k` : '--';
  document.getElementById('kpi-xrt').textContent = lat.x_rt ? `${{(lat.x_rt / 1000).toFixed(0)}}k× RT · peak ${{Math.max(...spsK, 0).toFixed(0)}}k` : '--';
  document.getElementById('kpi-win').textContent = lat.win !== undefined ? `${{lat.win.toFixed(1)}}%` : '--';
  document.getElementById('kpi-win-sub').textContent = wins.length ? `peak ${{Math.max(...wins).toFixed(1)}}% · min ${{Math.min(...wins).toFixed(1)}}%` : '--';
  document.getElementById('kpi-avgr').textContent = lat.avgR ? `R${{lat.avgR.toFixed(1)}}` : '--';
  document.getElementById('kpi-avgr-sub').textContent = avgRs.length ? `range R${{Math.min(...avgRs).toFixed(1)}}–R${{Math.max(...avgRs).toFixed(1)}}` : '--';
  document.getElementById('kpi-vf').textContent = lat.vf !== undefined ? lat.vf.toFixed(3) : '--';
  document.getElementById('kpi-ent').textContent = lat.ent !== undefined ? `ent ${{lat.ent.toFixed(2)}} · pg ${{lat.pg >= 0 ? '+' : ''}}${{lat.pg.toFixed(4)}}` : '--';

  document.getElementById('st-win').textContent = wins.length ? `now ${{lat.win.toFixed(1)}}% · peak ${{Math.max(...wins).toFixed(1)}}%` : '--';
  document.getElementById('st-avgr').textContent = avgRs.length ? `now R${{lat.avgR.toFixed(1)}}` : '--';
  document.getElementById('st-sps').textContent = spsK.length ? `now ${{(lat.sps/1000).toFixed(0)}}k · peak ${{Math.max(...spsK).toFixed(0)}}k` : '--';
  document.getElementById('st-vf').textContent = vfs.length ? `vf ${{lat.vf.toFixed(2)}} (solid) · ent ${{lat.ent.toFixed(2)}} (dashed)` : '--';

  drawChart('ch-win', xs, wins, 'var(--chart-2)', {{ fmtY: v => v.toFixed(0) + '%' }});
  drawChart('ch-avgr', xs, avgRs, 'var(--chart-3)', {{ fmtY: v => 'R' + v.toFixed(0) }});
  drawChart('ch-sps', xs, spsK, 'var(--chart-1)', {{ fmtY: v => v.toFixed(0) + 'k' }});
  drawChart('ch-vf', xs, vfs, 'var(--chart-4)', {{ ys2: ents, color2: 'var(--chart-5)', yMin: 0, fmtY: v => v.toFixed(1) }});
}}

function renderAll() {{
  const runs = STATE.runs || [];
  const prevMulti = runs.length > 1;
  if (!prevMulti) {{
    selectedTab = runs[0] ? runs[0].id : null;
  }} else if (selectedTab !== '__all__' && !runs.some(r => r.id === selectedTab)) {{
    selectedTab = '__all__';
  }}

  renderTabs(runs);
  const ov = document.getElementById('overview-view');
  const dv = document.getElementById('detail-view');
  if (runs.length > 1 && selectedTab === '__all__') {{
    ov.classList.remove('hidden');
    dv.classList.add('hidden');
    renderOverview(runs);
  }} else {{
    ov.classList.add('hidden');
    dv.classList.remove('hidden');
    const target = runs.find(r => r.id === selectedTab) || runs[0];
    if (target) renderDetail(target);
  }}
}}

function updateState(next) {{
  const prevLen = (STATE.runs || []).length;
  const nextLen = (next.runs || []).length;
  STATE = next;
  // Auto-switch to "All Runs" when a second run dynamically appears
  if (prevLen <= 1 && nextLen > 1) {{
    selectedTab = '__all__';
  }}
  renderAll();
}}

renderAll();
{poll_js}
</script>
</body>
</html>
"""


def serve_dashboard(port: int, explicit_log: str | None, open_browser: bool):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            try:
                if self.path.startswith("/api/status"):
                    payload = json.dumps(load_all_runs(explicit_log)).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(payload)
                else:
                    html = build_html(load_all_runs(explicit_log), live_poll=True).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(html)
            except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
                pass

    url = f"http://127.0.0.1:{port}"
    print(f"Live BTDB1 Training Dashboard running at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=str, default="", help="Optional explicit log path")
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    ap.add_argument("--render", action="store_true", help="Write standalone HTML snapshot")
    ap.add_argument("--serve", action="store_true", help="Serve live auto-refreshing dashboard")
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
    summary = ", ".join(f"{r['title']}:{r['status']}({r['progress_pct']:.0f}%)" for r in runs)
    print(f"Wrote dashboard -> {out_path} ({len(runs)} run(s): {summary})")


if __name__ == "__main__":
    main()
