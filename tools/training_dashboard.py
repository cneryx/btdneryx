"""
Live BTDB1 RL Training Progress Dashboard.

Auto-discovers the active training run from:
  1. logs/current_run.json (written live by rl/train_ppo.py)
  2. Latest active log in logs/*.log or T3/Antigravity task logs

Usage:
  # Generate standalone HTML snapshot -> logs/training_dashboard.html
  .venv\\Scripts\\python.exe tools/training_dashboard.py --render

  # Start live auto-refreshing local dashboard (opens http://127.0.0.1:8765)
  .venv\\Scripts\\python.exe tools/training_dashboard.py --serve --open
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import time
import webbrowser

ROOT = Path(__file__).resolve().parent.parent
STATUS_JSON = ROOT / "logs" / "current_run.json"
DEFAULT_OUT = ROOT / "logs" / "training_dashboard.html"

LINE_RE = re.compile(
    r"\[(LEAGUE|EXPLOIT|CURRIC)\]\s+upd=\s*(\d+)/(\d+)\s*\|\s*steps=\s*(\d+)\s*\|\s*"
    r"SPS=\s*([\d.]+)\s*\(\s*([\d.]+)x RT\)\s*\|\s*win=\s*([\d.]+)%\s*\|\s*"
    r"avgR=\s*([\d.]+)\s*\|\s*pg=\s*([+-]?[\d.]+)\s+vf=\s*([\d.]+)\s+ent=\s*([\d.]+)"
)
ENV_RE = re.compile(r"num_envs=(\d+).*?learners=(\d+).*?frame_skip=(\d+),\s*drill_mix=(\w+)")
RESUME_RE = re.compile(r"Resumed from (\S+) at update (\d+)")
BANNER_RE = re.compile(r"^===\s*(.+?)\s*===$", re.M)
EXPORT_RE = re.compile(r"Exported GRU-AI eval replay")


def _find_candidate_logs() -> list[Path]:
    cands: list[Path] = []
    logs_dir = ROOT / "logs"
    if logs_dir.exists():
        cands.extend(logs_dir.glob("*.log"))
    # Also scan Antigravity/T3 task logs so background runs launched by the agent appear automatically
    t3_root = Path(os.environ.get("USERPROFILE", "")) / ".t3" / "userdata" / "providers" / "antigravity"
    if t3_root.exists():
        for p in t3_root.glob("*/antigravity-acp/brain/*/.system_generated/tasks/task-*.log"):
            cands.append(p)
    cands.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)
    return cands[:40]


def _parse_log_file(path: Path) -> dict | None:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None
    matches = list(LINE_RE.finditer(text))
    if not matches:
        return None

    # Use only the LAST training block in multi-stage logs (e.g., Stage 1 BC -> Cycle 1 RL)
    last_start = text.rfind("Training Recurrent GRU-PPO")
    block = text[last_start:] if last_start >= 0 else text
    matches = list(LINE_RE.finditer(block))
    if not matches:
        return None

    banners = BANNER_RE.findall(text[: last_start + 1] if last_start >= 0 else text)
    run_title = banners[-1] if banners else path.stem

    env_m = ENV_RE.search(block)
    num_envs = int(env_m.group(1)) if env_m else 2048
    learners = int(env_m.group(2)) if env_m else 2944
    drill_mix = (env_m.group(4) == "True") if env_m else True

    res_m = RESUME_RE.search(block)
    resume_from = res_m.group(1) if res_m else ""
    start_upd = int(res_m.group(2)) if res_m else 1

    arch = "768/512" if "768" in run_title or "768" in resume_from else ("512/384")
    if "oldschool" in (run_title + resume_from).lower():
        data_dir = "data_oldschool"
    elif "boost" in (run_title + resume_from).lower():
        data_dir = "data (Boosts-Only)"
    else:
        data_dir = "data"

    history = []
    for m in matches:
        history.append({
            "upd": int(m.group(2)),
            "steps": int(m.group(4)),
            "sps": float(m.group(5)),
            "x_rt": float(m.group(6)),
            "win": float(m.group(7)),
            "avgR": float(m.group(8)),
            "pg": float(m.group(9)),
            "vf": float(m.group(10)),
            "ent": float(m.group(11)),
        })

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
    mtime = path.stat().st_mtime
    completed = bool(EXPORT_RE.search(block)) or (cur_upd >= tot_upd)
    stale = (not completed) and ((time.time() - mtime) > 180.0)
    status = "COMPLETED" if completed else ("IDLE" if stale else "RUNNING")
    eta_s = 0.0 if completed else (rem_steps / max(1.0, latest["sps"]))

    return {
        "title": run_title,
        "source": str(path),
        "status": status,
        "updated_at": mtime,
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
        "history": history,
    }


def load_latest_run(explicit_log: str | None = None) -> dict:
    if explicit_log:
        parsed = _parse_log_file(Path(explicit_log))
        if parsed:
            return parsed

    best: dict | None = None
    if STATUS_JSON.exists():
        try:
            j = json.loads(STATUS_JSON.read_text(encoding="utf-8"))
            if j.get("history"):
                j.setdefault("title", f"{j.get('arch', '')} {j.get('data_dir', '')} ({j.get('phase', 'RL')})")
                j["source"] = str(STATUS_JSON)
                if j["status"] == "RUNNING" and (time.time() - j.get("updated_at", 0)) > 180:
                    j["status"] = "IDLE"
                best = j
        except Exception:
            pass

    for p in _find_candidate_logs():
        parsed = _parse_log_file(p)
        if parsed is None:
            continue
        if best is None or parsed["updated_at"] > best.get("updated_at", 0):
            best = parsed
        break

    if best is None:
        return {
            "title": "No Active Training Run",
            "source": "",
            "status": "IDLE",
            "updated_at": time.time(),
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
    return best


def _fmt_dur(sec: float) -> str:
    s = max(0, int(round(sec)))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h}h {m:02d}m {s:02d}s" if h else f"{m}m {s:02d}s"


def _fmt_steps(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    if n >= 1_000:
        return f"{n / 1e3:.1f}k"
    return str(n)


def build_html(data: dict, live_poll: bool = False) -> str:
    data_json = json.dumps(data)
    standalone_css = (
        """
  :root {
    --background: #0d1117;
    --foreground: #e6edf3;
    --muted: #1c2128;
    --muted-foreground: #8b949e;
    --card: #161b22;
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
  body { background: var(--background); padding: 18px; max-width: 980px; margin: 0 auto; }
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
      render(d);
    }
  } catch (_) {}
}
setInterval(pollStatus, 2000);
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
    margin-top: 8px;
  }}
  .prog-labels {{
    display: flex;
    justify-content: space-between;
    font-size: 11.5px;
    font-family: var(--font-mono);
    color: var(--muted-foreground);
    margin-bottom: 5px;
  }}
  .prog-labels strong {{ color: var(--foreground); }}
  .prog-track {{
    width: 100%;
    height: 9px;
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
  .chart-title {{
    font-size: 12px;
    font-weight: 600;
  }}
  .chart-stat {{
    font-size: 11.5px;
    font-family: var(--font-mono);
    color: var(--muted-foreground);
  }}
  .chart-box {{
    width: 100%;
    height: 128px;
  }}
  .chart-box svg {{
    width: 100%;
    height: 128px;
    display: block;
    overflow: visible;
  }}
</style>
</head>
<body>
<div class="wrap" id="app">
  <div class="header">
    <div class="title-block" style="width:100%;">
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

<script>
const INITIAL_DATA = {data_json};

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

function drawChart(containerId, xs, ys, color, opts = {{}}) {{
  const el = document.getElementById(containerId);
  if (!xs.length) {{
    el.innerHTML = '<svg viewBox="0 0 320 128"><text x="160" y="68" text-anchor="middle" fill="var(--muted-foreground)" font-size="11">Waiting for log points...</text></svg>';
    return;
  }}
  const W = 320, H = 128, padL = 34, padR = 8, padT = 10, padB = 20;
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

  let grid = '';
  for (let i = 0; i <= 3; i++) {{
    const frac = i / 3;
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
  el.innerHTML = `<svg viewBox="0 0 ${{W}} ${{H}}">
    <defs>
      <linearGradient id="g-${{containerId}}" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="${{color}}" stop-opacity="0.26" />
        <stop offset="100%" stop-color="${{color}}" stop-opacity="0.01" />
      </linearGradient>
    </defs>
    ${{grid}}
    <polygon fill="url(#g-${{containerId}})" points="${{area}}" />
    <polyline fill="none" stroke="${{color}}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="${{pts}}" />
    ${{secondLine}}
    <circle cx="${{lastX}}" cy="${{lastY}}" r="3.2" fill="${{color}}" />
    ${{xAxis}}
  </svg>`;
}}

function render(d) {{
  document.getElementById('run-title').textContent = d.title || 'BTDB1 RL Training';
  const st = (d.status || 'IDLE').toUpperCase();
  const badge = document.getElementById('status-badge');
  badge.className = 'badge ' + (st === 'RUNNING' ? 'running' : (st === 'COMPLETED' ? 'completed' : 'idle'));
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

render(INITIAL_DATA);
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
            if self.path.startswith("/api/status"):
                payload = json.dumps(load_latest_run(explicit_log)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)
            else:
                html = build_html(load_latest_run(explicit_log), live_poll=True).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(html)

    url = f"http://127.0.0.1:{port}"
    print(f"Live BTDB1 Training Dashboard running at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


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

    data = load_latest_run(explicit)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_html(data, live_poll=False), encoding="utf-8")
    print(f"Wrote dashboard -> {out_path} ({data['status']} | upd={data['update']}/{data['total_updates']} | {data['progress_pct']:.1f}%)")


if __name__ == "__main__":
    main()
