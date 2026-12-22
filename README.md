<img src="assets/icon.svg" width="64" height="64" alt="">

# btdneryx

Empirically calibrated Rust headless simulator, PyO3 vectorized RL environment, and PyTorch Recurrent GRU-PPO + League Self-Play trainer for **Bloons TD Battles 1 — Boosts Only Dart–Farm–Ace (DFA)** on **Offside**.

## Layout
- `data/` — Empirically calibrated BTDB1 v6.24 parameters (`offside.toml`, `towers.toml`, `bloons.toml`, `sends.toml`, `rounds.toml`): `0.21 px` fitted Offside centerline, `14.64 RBS` (`94.77 px/s`), `80%` sellback, `$1,100` Farm, `$850` Ace, `+50%` Valuable Bananas, Assault Mode send pacing.
- `crates/btdb-sim/` — 60 Hz deterministic Rust simulator (`MatchState`, swept collisions, full 2-path × 4-tier DFA mechanics, stall/anti-stall round timing, mid-game R11/R17/R21 drills, canonical left-side observations, replay recorder).
- `crates/btdb-py/` — PyO3 + Rayon GIL-free vectorized Python extension (`btdb_env`, `792`-dim obs, `56` masked discrete DFA actions).
- `crates/btdb-cli/` — Calibration report, demo replay export, and multi-threaded throughput benchmark.
- `rl/train_ppo.py` — PyTorch CUDA Recurrent GRU-PPO + Mixed League Self-Play trainer.
- `scripts/` — Live BTDB1 60fps capture & calibration tools (`record_offside.ps1`, `btdb_ui.py`, `probe_hitboxes.py`).
- `viewer/index.html` — Zero-dependency interactive HTML5 Canvas Offside replay viewer.

## Quick Start
```powershell
# 1. Run Rust tests & calibration report
cargo test --release
cargo run --release -p btdb-cli -- calibrate

# 2. Rebuild PyO3 extension into .venv after any Rust sim edit
$env:VIRTUAL_ENV = (Resolve-Path ".venv").Path
.\.venv\Scripts\maturin.exe develop --release -m crates\btdb-py\Cargo.toml

# 3. Train Recurrent GRU-PPO + League Self-Play on RTX 5070 (resumable)
.\.venv\Scripts\python.exe rl\train_ppo.py --total-updates 5000 --curriculum-updates 300 --num-envs 128

# Resume from latest checkpoint:
.\.venv\Scripts\python.exe rl\train_ppo.py --resume checkpoints/latest_gru.pt --total-updates 10000 --curriculum-updates 0 --num-envs 128
```

Open `viewer/index.html` in a browser and drop `replays/ai_eval_offside.json` onto the page to watch your trained AI play.

## Project History & Experiments
See [docs/PROJECT_HISTORY.md](docs/PROJECT_HISTORY.md) for a full breakdown of every architecture, simulator calibration fix, throughput optimization, training cycle, and dead end across the entire build (with detailed chronological chapters in `docs/history/`).
