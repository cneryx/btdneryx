# BTDB1 Live Human-Match Launch Guide (`Portfolio v1` — Council Step 3)

This checklist walks through launching the certified **Portfolio v1** (`logs/portfolio_v1/deploy_router_portfolio_v1.json`) in `btdb_live` safely from offline verification -> read-only advisor mode -> live Practice Mode -> consenting Private Friend Battle.

---

## 0. Active Default Release Configuration

`btdb_live/run_live.py` defaults to **`logs/portfolio_v1/deploy_router_portfolio_v1.json`** (fallback: `checkpoints_phase2_v4/main_s16_search_v4.pt`):

| Map Route | Active Policy / Mixture | Notes |
|---|---|---|
| `offside` | `45% s16` + `25% s18` + `30% s19` | 3-model anti-rush minimax (`58.83%` max vs 47 attackers; `<= 57.24%` vs fresh `mode=0`) |
| `vortex`, `mondrian`, `race_track`, `marsh`, `bloon_circles` | `100% s19` | Certified Long-4 endurance champion (`67.00%` PASS vs `mode=0` @ 42k; `43.98` avg round mirror on `bloon_circles`) |
| `wizard_s_keep` | `100% s16` | `96.0%` OOD25 specialist |
| `indoor_pools` | `100% main_c11` | `86.0%` rescue route (vs `0–2%` on `s16..s19`) |
| `default` (all other 58 maps, incl. `battle_river`) | `63.89% s16` + `16.11% s17` + `20.00% s18` | 3-model Gate-3-feasible mixture (`98.50%` TRAIN_R14, `98.00%` OOD25, `64.85%` vs `mode=0`) |

- **Deduplicated RAM Footprint (CPU):** 5 unique models across 13 route slots (`+218.4 MB` RSS; `~697–712 MB` total process RSS; zero memory growth across map switches).
- **CPU Inference Latency (66 maps):** `p50 = 4.40 ms`, `p99 = 8.76 ms`, `max = 24.97 ms` (well inside the `300 ms` `0.30s` V5 cadence).
- **Bit-Exact Sim-to-Real Parity:** `max_live_obs_diff = 0.0`, `mask_mismatches = 0`, `spikes_cd_4s_ok = true`, `argmax_match_pct = 100.0%`.
- **Sampling Default:** Native `T = 1.0` stochastic sampling (`--stochastic`, default for V5) matches training/eval and prevents deterministic argmax loops. Pass `--deterministic` only for advisor debugging.

---

## 1. Pre-Flight Safety Controls (Memorize Before Enabling `--live`)

1. **Instant Hardware Kill Switch (`F9` or Mouse Corner Slam):**
   - Press **`F9`** at any instant (checked every decision step AND during every 20 Hz sub-step!) to halt immediately with `KillSwitchTriggered`.
   - Alternatively, slam the mouse cursor to the **top-left corner `(0, 0)`** (`pyautogui` fail-safe) or press **`Ctrl+C`** in the terminal.
2. **Foreground Window Lock (`FG` vs `PAUSED(bg)`):**
   - `btdb_live` NEVER clicks unless the BTDB1 window is the active foreground window (`rect.is_foreground == True`). Alt-Tabbing out immediately pauses all clicks (`PAUSED(bg)`).
3. **`--map auto` Zero-Click Safety Guard (`MapDetectionGuard`):**
   - Under `--map auto --live`, **ZERO clicks/hotkeys can fire** until pregame visual map auto-detection succeeds (`map_guard.map_confirmed == True`).
   - If visual auto-detection fails for `--max-map-detect-attempts` foreground frames (default `20`), live control **aborts cleanly** rather than silently using Offside coordinates on an unknown map!
   - When you already know the map (e.g., Private Battle map pick), passing `--map <slug>` (such as `--map offside` or `--map mondrian`) skips detection delay and locks exact coordinates immediately.
4. **Closed-Loop Hover-Verify-Nudge (`--hover-verify`, ON by default in `--live`):**
   - Verifies green placement footprint before clicking; if placement fails, immediately rolls back `LiveStateTracker` (`rollback_failed_plan`) so cash and tower slots stay synchronized.

---

## 2. Stage-by-Stage Launch Checklist (Windows PowerShell 5.1)

Run all commands from the repository root (`C:\Users\Chris\.t3\projects\btdneryx`).

### Stage A — Offline Sanity Check (No Game Window Needed, ~3s)
Verify the promoted default router loads, auto-detects Offside, and runs on CPU with zero errors:

```powershell
$env:CUDA_VISIBLE_DEVICES=""
.\.venv\Scripts\python.exe -m btdb_live.run_live `
  --offline calibration/offside_live_frame.png `
  --dry-run --cpu `
  --save-overlay logs/live_matches/preflight_overlay.png
```

**Expected output:**
- `Loading V5 oracle_ptr agent: ...\logs\portfolio_v1\deploy_router_portfolio_v1.json on cpu`
- `Auto-detected map='Offside' (corr=..., side=left)`
- `[step 0000 | FG] ... Act=... V=...` with exit code `0`.

### Stage B — Advisor Mode (`--dry-run`, Zero Clicks) on Live BTDB1 Window
Launch BTDB1 in windowed/borderless mode (standard 16:9/4:3 desktop, unoccluded game window, DFA loadout: **Dart Monkey / Banana Farm / Monkey Ace**). Start a **Practice Mode** or **Private Friend Battle** match and run **read-only advisor mode** first to verify OCR (`$cash`, `Eco`, `Lives`, `Round`), map/side detection (`left` vs `right`), and route selection:

```powershell
$env:CUDA_VISIBLE_DEVICES=""
.\.venv\Scripts\python.exe -m btdb_live.run_live `
  --mode practice --map auto --side auto `
  --dry-run --wait-for-match --cpu `
  --save-overlay logs/live_matches/advisor_overlay.png `
  --log-file logs/live_matches/advisor_practice.log
```

**Advisor Verification Checklist (verify all 5 before enabling `--live`):**
- [ ] `Auto-detected map='<slug>'` matches the actual arena and `Route=<route> | Member=<member>` matches the Portfolio v1 table above.
- [ ] `side=left` or `side=right` matches your actual arena side.
- [ ] HUD OCR reads `$cash`, `E=<eco>`, `R<round>`, and `L=<lives>` accurately on screen.
- [ ] `logs/live_matches/advisor_overlay.png` shows bloon detections aligned to the track and clean tower exclusions.
- [ ] Tick timing `(ocr+vis+nn ms)` stays well below `300 ms` total (`nn_ms < 25 ms` on CPU).

### Stage C — Live Practice Mode Control (`--mode practice --live`)
Once Stage B is clean, enable live control in **Practice Mode** first (sends are masked, right-side vision disabled, safe solo sandbox):

```powershell
$env:CUDA_VISIBLE_DEVICES=""
.\.venv\Scripts\python.exe -m btdb_live.run_live `
  --mode practice --map auto --side auto `
  --live --wait-for-match --cpu `
  --log-file logs/live_matches/live_practice_$(Get-Date -Format 'yyyyMMdd_HHmmss').log
```

> **Tip:** Keep one hand near **`F9`** during the first 30 seconds to verify the opening Dart/Farm placement lands cleanly via `--hover-verify`.

### Stage D — Consenting Private Friend Battle (`--mode private --live`)
Enables full 24-send bar (including `#24 GroupedRainbows`), AI vs Sent bloon splitting, opponent tower upgrade vision (`opp_cap_mask`), right-side mirroring, and full SMFC/GZ ability tray-order tracking.

**Option 1 — Zero-Click Auto-Detected Map (`--map auto`, safest for random map lobby):**
```powershell
$env:CUDA_VISIBLE_DEVICES=""
.\.venv\Scripts\python.exe -m btdb_live.run_live `
  --mode private --map auto --side auto `
  --live --wait-for-match --cpu `
  --log-file logs/live_matches/live_private_$(Get-Date -Format 'yyyyMMdd_HHmmss').log
```

**Option 2 — Explicit Known Map (e.g., `offside`, `mondrian`, `battle_park`, `indoor_pools`):**
```powershell
$env:CUDA_VISIBLE_DEVICES=""
.\.venv\Scripts\python.exe -m btdb_live.run_live `
  --mode private --map offside --side auto `
  --live --wait-for-match --cpu `
  --log-file logs/live_matches/live_private_offside_$(Get-Date -Format 'yyyyMMdd_HHmmss').log
```

*(Optional: omit `--cpu` if you prefer GPU inference on CUDA; CPU inference is already `4.4 ms` p50 / `25.0 ms` max and keeps GPU VRAM free for screen recording.)*

---

## 3. Post-Match Logging & Troubleshooting

- **Structured per-match telemetry (JSONL):** Every live and advisor match automatically saves one compact JSONL file to `logs/live_matches/match_<utc>_<map>_<side>.jsonl` (override via `--log-match-dir <dir>` or disable with `--log-match-dir none`; disabled automatically during `--offline` runs).
  - Each file contains a `header` (router, resolved map/confidence, side, sampling mode, sampled portfolio member), per-awake-tick telemetry (`round`, `cash`, `lives`, `eco`, bloon/tower counts, action, `value_est`, `nn_ms`, `exec_ms`, `rolled_back`, `hover_nudged`), and a `summary` footer (`total_ticks`, p50/p99 latency, rollback count, action histogram, final round/lives).
  - Quick inspection after 10–20 human games: `.\.venv\Scripts\python.exe -c "import glob,json; [print(p, json.loads(open(p).readlines()[-1])) for p in sorted(glob.glob('logs/live_matches/match_*.jsonl'))]"`
- **Every live match log** saved via `--log-file logs/live_matches/...log` records:
  - Router path, active route (`offside` / `<map>` / `multimap`), sampled ensemble member (`main_s16_search_v4` / `main_s17_search_v5` / `main_s18_search_v6` / `main_s19_search_v7` / `main_c11`), and sampling mode (`STOCHASTIC(T=1.0)`).
  - Step-by-step round, timer, `$cash`, `Eco`, `Lives`, tower counts, decoded action, critic `V` estimate, `[EXEC]` confirmation, and `(ocr+vis+nn ms)` breakdown.
- **If `--map auto` aborts before clicking:**
  - Verify the game window is unobstructed during pregame, or re-launch with `--map <slug>` (exact snake_case map name from `data/maps/*.toml`).
- **If you need to override the router explicitly:**
  - Pass `--v5-router-json logs/portfolio_v1/deploy_router_portfolio_v1.json` (or `--v5-ckpt checkpoints_phase2_v4/main_s16_search_v4.pt` for single-model fallback).
- **Pre-release regression re-check (CPU-only, ~22s):**
  ```powershell
  $env:CUDA_VISIBLE_DEVICES=""; $env:RAYON_NUM_THREADS="4"
  .\.venv\Scripts\python.exe scripts\verify_btdb_live_release.py `
    --v5-ensemble-json logs\portfolio_v1\deploy_router_portfolio_v1.json `
    --ticks-per-map 10
  ```
