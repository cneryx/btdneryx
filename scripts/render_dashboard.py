"""
Parses a btdneryx PPO training log (e.g. logs/train_v624_1k.log) and builds a self-contained
interactive SVG training dashboard at viewer/training_dashboard.html.

Usage:
  .venv/Scripts/python.exe scripts/render_dashboard.py logs/train_v624_1k.log viewer/training_dashboard.html
"""

import json
import re
import sys
from pathlib import Path

LINE_RE = re.compile(
    r"\[(?P<phase>\w+)\]\s+upd=(?P<upd>\d+)/(?P<total>\d+)\s+\|\s+"
    r"steps=\s*(?P<steps>\d+)\s+\|\s+"
    r"SPS=\s*(?P<sps>\d+)\s+\(\s*(?P<rt>\d+)x RT\)\s+\|\s+"
    r"win=\s*(?P<win>[\d.]+)%\s+\|\s+"
    r"avgR=\s*(?P<avgr>[\d.]+)\s+\|\s+"
    r"pg=(?P<pg>[+\-\d.]+)\s+vf=(?P<vf>[\d.]+)\s+ent=(?P<ent>[\d.]+)\s+\|\s+"
    r"shape=(?P<shape>[\d.]+)"
)


def parse_log(log_path: Path):
    rows = []
    meta = {"device": "NVIDIA GeForce RTX 5070", "num_envs": 128, "obs_dim": 796, "num_actions": 61}
    if not log_path.exists():
        return meta, rows
    raw = log_path.read_bytes()
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff") or b"\x00" in raw[:64]:
        text = raw.decode("utf-16", errors="ignore")
    else:
        text = raw.decode("utf-8", errors="ignore")
    for line in text.splitlines():
        m_env = re.search(r"num_envs=(\d+), obs_dim=(\d+), num_actions=(\d+)", line)
        if m_env:
            meta["num_envs"] = int(m_env.group(1))
            meta["obs_dim"] = int(m_env.group(2))
            meta["num_actions"] = int(m_env.group(3))
        m = LINE_RE.search(line)
        if m:
            rows.append(
                {
                    "phase": m.group("phase"),
                    "upd": int(m.group("upd")),
                    "total": int(m.group("total")),
                    "steps": int(m.group("steps")),
                    "sps": int(m.group("sps")),
                    "rt": int(m.group("rt")),
                    "win": float(m.group("win")),
                    "avgr": float(m.group("avgr")),
                    "pg": float(m.group("pg")),
                    "vf": float(m.group("vf")),
                    "ent": float(m.group("ent")),
                    "shape": float(m.group("shape")),
                }
            )
    return meta, rows


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>btdneryx — Offside DFA Live Training Monitor</title>
<style>
  :root {
    --radius: 10px;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    font-family: var(--font-sans, system-ui, -apple-system, Segoe UI, Roboto, sans-serif);
    color: var(--foreground, #e6edf3);
  }
  .wrap {
    display: flex;
    flex-direction: column;
    gap: 12px;
    width: 100%;
  }
  .top-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }
  .title-group {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
  }
  .title-text {
    font-size: 15px;
    font-weight: 700;
    letter-spacing: -0.01em;
  }
  .pill {
    font-size: 11px;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    border: 1px solid var(--border, rgba(128,128,128,0.28));
    background: var(--secondary, rgba(128,128,128,0.14));
    color: var(--foreground, inherit);
    font-family: var(--font-mono, ui-monospace, monospace);
  }
  .pill-live {
    background: var(--accent-surface, rgba(56,189,248,0.15));
    color: var(--chart-1, #38bdf8);
    border-color: var(--chart-1, #38bdf8);
  }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
  }
  @media (max-width: 560px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  .card {
    background: var(--card, rgba(128,128,128,0.08));
    border: 1px solid var(--border, rgba(128,128,128,0.22));
    border-radius: var(--radius);
    padding: 12px 14px;
  }
  .kpi-label {
    font-size: 11px;
    color: var(--muted-foreground, #8b9bb0);
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 4px;
  }
  .kpi-val {
    font-size: 20px;
    font-weight: 700;
    font-family: var(--font-mono, ui-monospace, monospace);
    line-height: 1.15;
  }
  .kpi-sub {
    font-size: 11px;
    color: var(--muted-foreground, #8b9bb0);
    margin-top: 3px;
  }
  .prog-track {
    width: 100%;
    height: 8px;
    border-radius: 999px;
    background: var(--secondary, rgba(128,128,128,0.2));
    overflow: hidden;
    margin-top: 8px;
  }
  .prog-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, var(--chart-1, #38bdf8), var(--chart-2, #4ade80));
    transition: width 0.3s ease;
  }
  .charts-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
  }
  @media (max-width: 600px) {
    .charts-grid { grid-template-columns: 1fr; }
  }
  .chart-card {
    background: var(--card, rgba(128,128,128,0.08));
    border: 1px solid var(--border, rgba(128,128,128,0.22));
    border-radius: var(--radius);
    padding: 12px 14px;
  }
  .chart-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 8px;
    gap: 6px;
  }
  .chart-title {
    font-size: 12.5px;
    font-weight: 600;
  }
  .legend {
    display: flex;
    gap: 10px;
    font-size: 11px;
    color: var(--muted-foreground, #8b9bb0);
  }
  .dot {
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 4px;
    vertical-align: middle;
  }
  svg.plot {
    width: 100%;
    height: 165px;
    display: block;
    overflow: visible;
  }
  .grid-line {
    stroke: var(--border, rgba(128,128,128,0.22));
    stroke-width: 1;
    stroke-dasharray: 3 3;
  }
  .axis-lbl {
    fill: var(--muted-foreground, #8b9bb0);
    font-size: 10px;
    font-family: var(--font-mono, ui-monospace, monospace);
  }
  .file-bar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 11px;
    color: var(--muted-foreground, #8b9bb0);
    gap: 8px;
    flex-wrap: wrap;
  }
  label.reload-btn {
    cursor: pointer;
    padding: 4px 9px;
    border-radius: 6px;
    border: 1px solid var(--border, rgba(128,128,128,0.3));
    background: var(--secondary, rgba(128,128,128,0.12));
    color: var(--foreground, inherit);
    font-size: 11px;
  }
  input[type="file"] { display: none; }
</style>
</head>
<body>
<div class="wrap">
  <div class="top-row">
    <div class="title-group">
      <span class="title-text">BTDB1 Offside DFA — GRU-PPO Training Monitor</span>
      <span class="pill pill-live" id="phasePill">CURRICULUM</span>
      <span class="pill" id="metaPill">128 envs · obs=796 · act=61</span>
    </div>
    <label class="reload-btn" title="Drop or select logs/train_v624_1k.log to refresh in browser">
      Load Log File
      <input id="logPicker" type="file" accept=".log,.txt" />
    </label>
  </div>

  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:6px;">
      <div style="font-size:12px;font-weight:600;" id="progText">Update 0 / 1000 (0.0%)</div>
      <div style="font-size:11px;color:var(--muted-foreground,#8b9bb0);font-family:var(--font-mono,monospace);" id="etaText">Sim time: 0 hrs · ETA: --</div>
    </div>
    <div class="prog-track"><div class="prog-fill" id="progFill" style="width:0%"></div></div>
  </div>

  <div class="kpi-grid">
    <div class="card">
      <div class="kpi-label">Win Rate</div>
      <div class="kpi-val" style="color:var(--chart-2,#4ade80)" id="kpiWin">--%</div>
      <div class="kpi-sub" id="kpiWinSub">last 200 episodes</div>
    </div>
    <div class="card">
      <div class="kpi-label">Avg Round</div>
      <div class="kpi-val" style="color:var(--chart-1,#38bdf8)" id="kpiRound">--</div>
      <div class="kpi-sub">R1 + R11/17/21 drills</div>
    </div>
    <div class="card">
      <div class="kpi-label">Throughput</div>
      <div class="kpi-val" style="color:var(--chart-3,#facc15)" id="kpiSps">--</div>
      <div class="kpi-sub" id="kpiRt">--x real-time</div>
    </div>
    <div class="card">
      <div class="kpi-label">Entropy / VF Loss</div>
      <div class="kpi-val" style="color:var(--chart-4,#c084fc)" id="kpiEnt">--</div>
      <div class="kpi-sub" id="kpiVf">vf: -- · shape: --</div>
    </div>
  </div>

  <div class="charts-grid">
    <div class="chart-card">
      <div class="chart-head">
        <span class="chart-title">Win Rate (%)</span>
        <span class="legend"><span><i class="dot" style="background:var(--chart-2,#4ade80)"></i>Win %</span></span>
      </div>
      <svg class="plot" id="svgWin" viewBox="0 0 340 165"></svg>
    </div>

    <div class="chart-card">
      <div class="chart-head">
        <span class="chart-title">Average Round Reached</span>
        <span class="legend"><span><i class="dot" style="background:var(--chart-1,#38bdf8)"></i>Avg Round</span></span>
      </div>
      <svg class="plot" id="svgRound" viewBox="0 0 340 165"></svg>
    </div>

    <div class="chart-card">
      <div class="chart-head">
        <span class="chart-title">Exploration Entropy &amp; Critic Loss</span>
        <span class="legend">
          <span><i class="dot" style="background:var(--chart-4,#c084fc)"></i>Entropy</span>
          <span><i class="dot" style="background:var(--chart-5,#fb7185)"></i>VF Loss</span>
        </span>
      </div>
      <svg class="plot" id="svgLoss" viewBox="0 0 340 165"></svg>
    </div>

    <div class="chart-card">
      <div class="chart-head">
        <span class="chart-title">Speed (SPS) &amp; Reward Shaping</span>
        <span class="legend">
          <span><i class="dot" style="background:var(--chart-3,#facc15)"></i>SPS</span>
          <span><i class="dot" style="background:var(--chart-1,#38bdf8)"></i>Shape W</span>
        </span>
      </div>
      <svg class="plot" id="svgSpeed" viewBox="0 0 340 165"></svg>
    </div>
  </div>

  <div class="file-bar">
    <span id="footInfo">Source: __LOG_NAME__ · League checkpoints: __LEAGUE_COUNT__</span>
    <span>Curriculum → League transition marked at update 150</span>
  </div>
</div>

<script>
let META = __META_JSON__;
let ROWS = __ROWS_JSON__;

function parseLogText(text) {
  const re = /\[(\w+)\]\s+upd=(\d+)\/(\d+)\s+\|\s+steps=\s*(\d+)\s+\|\s+SPS=\s*(\d+)\s+\(\s*(\d+)x RT\)\s+\|\s+win=\s*([\d.]+)%\s+\|\s+avgR=\s*([\d.]+)\s+\|\s+pg=([+\-\d.]+)\s+vf=([\d.]+)\s+ent=([\d.]+)\s+\|\s+shape=([\d.]+)/;
  const out = [];
  for (const line of text.split(/\r?\n/)) {
    const m = line.match(re);
    if (m) {
      out.push({
        phase: m[1], upd: +m[2], total: +m[3], steps: +m[4], sps: +m[5], rt: +m[6],
        win: +m[7], avgr: +m[8], pg: +m[9], vf: +m[10], ent: +m[11], shape: +m[12]
      });
    }
  }
  return out;
}

function drawLineChart(svgId, seriesList, yMinFixed, yMaxFixed, fmtY) {
  const svg = document.getElementById(svgId);
  svg.innerHTML = '';
  if (!ROWS.length) return;

  const W = 340, H = 165;
  const padL = 38, padR = 10, padT = 10, padB = 22;
  const pw = W - padL - padR;
  const ph = H - padT - padB;

  const xs = ROWS.map(r => r.upd);
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs, xMin + 1);

  const sx = x => padL + ((x - xMin) / (xMax - xMin)) * pw;

  // Horizontal grid lines (using first series scale)
  const s0 = seriesList[0];
  const allVals0 = ROWS.map(s0.fn);
  const y0Min = yMinFixed !== null ? yMinFixed : Math.min(...allVals0) * 0.92;
  const y0Max = yMaxFixed !== null ? yMaxFixed : Math.max(...allVals0) * 1.08 + 1e-6;
  const sy0 = y => padT + ph - ((y - y0Min) / Math.max(1e-6, y0Max - y0Min)) * ph;

  const ns = 'http://www.w3.org/2000/svg';
  for (let i = 0; i <= 4; i++) {
    const frac = i / 4;
    const yv = y0Min + (y0Max - y0Min) * frac;
    const yp = padT + ph - frac * ph;
    const gl = document.createElementNS(ns, 'line');
    gl.setAttribute('x1', padL); gl.setAttribute('x2', W - padR);
    gl.setAttribute('y1', yp); gl.setAttribute('y2', yp);
    gl.setAttribute('class', 'grid-line');
    svg.appendChild(gl);

    const txt = document.createElementNS(ns, 'text');
    txt.setAttribute('x', padL - 5); txt.setAttribute('y', yp + 3);
    txt.setAttribute('text-anchor', 'end');
    txt.setAttribute('class', 'axis-lbl');
    txt.textContent = fmtY(yv);
    svg.appendChild(txt);
  }

  // X-axis labels
  const xTicks = [xMin, Math.round((xMin + xMax) / 2), xMax];
  for (const xv of xTicks) {
    const txt = document.createElementNS(ns, 'text');
    txt.setAttribute('x', sx(xv)); txt.setAttribute('y', H - 4);
    txt.setAttribute('text-anchor', 'middle');
    txt.setAttribute('class', 'axis-lbl');
    txt.textContent = `u${xv}`;
    svg.appendChild(txt);
  }

  // Mark League transition if in range
  const leagueRow = ROWS.find(r => r.phase === 'LEAGUE');
  if (leagueRow) {
    const lx = sx(leagueRow.upd);
    const vl = document.createElementNS(ns, 'line');
    vl.setAttribute('x1', lx); vl.setAttribute('x2', lx);
    vl.setAttribute('y1', padT); vl.setAttribute('y2', padT + ph);
    vl.setAttribute('stroke', 'var(--warning, #f59e0b)');
    vl.setAttribute('stroke-width', '1.2');
    vl.setAttribute('stroke-dasharray', '4 3');
    svg.appendChild(vl);
  }

  // Draw each series (independent Y scale if secondary)
  seriesList.forEach((ser, idx) => {
    const vals = ROWS.map(ser.fn);
    const yMin = idx === 0 ? y0Min : (ser.yMin ?? Math.min(...vals) * 0.9);
    const yMax = idx === 0 ? y0Max : (ser.yMax ?? Math.max(...vals) * 1.1 + 1e-6);
    const sy = y => padT + ph - ((y - yMin) / Math.max(1e-6, yMax - yMin)) * ph;

    const pts = ROWS.map((r, i) => `${sx(r.upd).toFixed(1)},${sy(vals[i]).toFixed(1)}`).join(' ');
    if (idx === 0) {
      const area = document.createElementNS(ns, 'polygon');
      area.setAttribute('points', `${sx(xMin).toFixed(1)},${(padT+ph).toFixed(1)} ${pts} ${sx(xMax).toFixed(1)},${(padT+ph).toFixed(1)}`);
      area.setAttribute('fill', ser.color);
      area.setAttribute('fill-opacity', '0.12');
      svg.appendChild(area);
    }
    const poly = document.createElementNS(ns, 'polyline');
    poly.setAttribute('points', pts);
    poly.setAttribute('fill', 'none');
    poly.setAttribute('stroke', ser.color);
    poly.setAttribute('stroke-width', idx === 0 ? '2.2' : '1.7');
    if (idx > 0) poly.setAttribute('stroke-dasharray', '4 2');
    svg.appendChild(poly);

    // Highlight latest point
    const lastR = ROWS[ROWS.length - 1];
    const lastV = vals[vals.length - 1];
    const dot = document.createElementNS(ns, 'circle');
    dot.setAttribute('cx', sx(lastR.upd));
    dot.setAttribute('cy', sy(lastV));
    dot.setAttribute('r', '3.2');
    dot.setAttribute('fill', ser.color);
    svg.appendChild(dot);
  });
}

function renderAll() {
  document.getElementById('metaPill').textContent = `${META.num_envs} envs · obs=${META.obs_dim} · act=${META.num_actions}`;
  if (!ROWS.length) return;
  const last = ROWS[ROWS.length - 1];
  const pct = (100 * last.upd / Math.max(1, last.total)).toFixed(1);
  const simHours = (last.steps * 15 / 60 / 3600).toFixed(1);
  const stepsPerUpd = last.steps / Math.max(1, last.upd);
  const remSteps = Math.max(0, (last.total - last.upd) * stepsPerUpd);
  const etaMin = (remSteps / Math.max(1, last.sps) / 60).toFixed(1);

  document.getElementById('phasePill').textContent = last.phase === 'LEAGUE' ? 'LEAGUE SELF-PLAY' : 'CURRICULUM';
  document.getElementById('progText').textContent = `Update ${last.upd} / ${last.total} (${pct}%) · ${(last.steps/1e6).toFixed(2)}M RL steps`;
  document.getElementById('etaText').textContent = `Simulated: ${simHours} hrs BTDB1 · ETA: ~${etaMin} min`;
  document.getElementById('progFill').style.width = `${pct}%`;

  document.getElementById('kpiWin').textContent = `${last.win.toFixed(1)}%`;
  document.getElementById('kpiRound').textContent = `R${last.avgr.toFixed(1)}`;
  document.getElementById('kpiSps').textContent = `${last.sps.toLocaleString()}`;
  document.getElementById('kpiRt').textContent = `${last.rt.toLocaleString()}x real-time`;
  document.getElementById('kpiEnt').textContent = `${last.ent.toFixed(2)}`;
  document.getElementById('kpiVf').textContent = `vf: ${last.vf.toFixed(3)} · shape: ${last.shape.toFixed(2)}`;

  drawLineChart('svgWin', [{ fn: r => r.win, color: 'var(--chart-2, #4ade80)' }], 0, 100, v => `${v.toFixed(0)}%`);
  drawLineChart('svgRound', [{ fn: r => r.avgr, color: 'var(--chart-1, #38bdf8)' }], 0, Math.max(20, ...ROWS.map(r => r.avgr + 2)), v => `R${v.toFixed(0)}`);
  drawLineChart('svgLoss', [
    { fn: r => r.ent, color: 'var(--chart-4, #c084fc)' },
    { fn: r => r.vf, color: 'var(--chart-5, #fb7185)', yMin: 0 },
  ], 0, Math.max(2.5, ...ROWS.map(r => r.ent + 0.3)), v => v.toFixed(1));
  drawLineChart('svgSpeed', [
    { fn: r => r.sps, color: 'var(--chart-3, #facc15)' },
    { fn: r => r.shape, color: 'var(--chart-1, #38bdf8)', yMin: 0, yMax: 1.05 },
  ], 0, Math.max(9000, ...ROWS.map(r => r.sps * 1.1)), v => `${(v/1000).toFixed(1)}k`);
}

document.getElementById('logPicker').addEventListener('change', e => {
  const f = e.target.files[0];
  if (!f) return;
  const rd = new FileReader();
  rd.onload = () => {
    const parsed = parseLogText(rd.result);
    if (parsed.length) { ROWS = parsed; renderAll(); }
  };
  rd.readAsText(f);
});

renderAll();
</script>
</body>
</html>
"""


def main():
    log_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("logs/train_v624_1k.log")
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("viewer/training_dashboard.html")
    meta, rows = parse_log(log_path)
    league_count = len(list(Path("checkpoints").glob("league_gru_*.pt")))

    html = (
        HTML_TEMPLATE
        .replace("__META_JSON__", json.dumps(meta))
        .replace("__ROWS_JSON__", json.dumps(rows))
        .replace("__LOG_NAME__", log_path.as_posix())
        .replace("__LEAGUE_COUNT__", str(league_count))
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"Wrote {out_path} with {len(rows)} log points (latest upd={rows[-1]['upd'] if rows else 0})")


if __name__ == "__main__":
    main()
