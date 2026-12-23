"""
Gate 3B — Fair 3-Seed Equal-Wall-Clock A/B Orchestrator (`V5-min + RL` vs `v4 + RL`).

Runs all 6 matched pure-RL training runs (`seeds = {101, 202, 303}`) on frozen
`btdb-sim-v2026.3-gate0-frozen` (`--shaping 0.0`, `--sim2real`, `separate_gru + bce`,
`gamma=1.0`, `gae_lambda=0.95`, online whole-episode 2-slot PFSP with zero FIFO deletion):
  1. `v4` Arm (3 seeds, default 800 updates @ N=512, T=128) seeded with `Gate 2 s303`,
     `Gate 2 s101`, `v2_c16`, and `v3_latest`.
  2. Exact wall-clock calibration probe on `V5-min` (`--critic-warmup-updates 2 --updates 14`)
     so `V5-min`'s update count dynamically matches `v4`'s exact measured wall-clock within +/-5%.
  3. `V5-min` Arm (3 seeds, matched exact wall-clock @ N=512, T=128) seeded with
     `v5min_clone_s303.pt` and `v5min_clone_s101.pt`.
  4. Rigorous N=400 evaluation:
     - `eval_spatial_scoreboard.py --games 400 --per-ckpt-sim2real --h2h` on all 3 `v4` seeds.
     - `eval_v5_scoreboard.py --games 400 --sim2real --h2h` on all 3 `V5-min` seeds.
     - `eval_v4_vs_v5_h2h.py --games 400 --sim2real --per-ckpt-v4-sim2real --allow-hash-mismatch`
       for paired seed-by-seed (`s101`, `s202`, `s303`) AND Best `V5-min` vs Best `v4` + baselines.
     - `eval_spatial_scoreboard.py --skip-bots --h2h --games 400 --per-ckpt-sim2real --allow-hash-mismatch`
       for Best `v4` vs baselines (`Gate 2 s101`, `Gate 2 s303`, `v2_c16`, `v3_latest`).
  5. Generates `logs/gate3b_ab/gate3b_summary.md` & `logs/gate3b_ab/gate3b_summary.json`.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_EXE = sys.executable

CKPT_ROOT = REPO_ROOT / "checkpoints_gate3b"
LOG_ROOT = REPO_ROOT / "logs" / "gate3b_ab"
TIMINGS_JSON = LOG_ROOT / "wall_clock_timings.json"

# Required baseline / initialization checkpoints
V4_INIT_S303 = REPO_ROOT / "checkpoints_gate2_m22" / "s303" / "spatial_latest.pt"
V4_GATE2_S101 = REPO_ROOT / "checkpoints_gate2_m22" / "s101" / "spatial_latest.pt"
FROZEN_V2_C16 = REPO_ROOT / "checkpoints_spatial_offside_v2" / "spatial_offside_v2_c16.pt"
FROZEN_V3_LATEST = REPO_ROOT / "checkpoints_spatial_offside_v3" / "spatial_latest.pt"

V5_INIT_S303 = REPO_ROOT / "checkpoints_gate3" / "v5min_clone_s303.pt"
V5_CLONE_S101 = CKPT_ROOT / "v5min_clone_s101.pt"

DFA4_BOTS = ("ProFarm", "Grandmaster", "GreedyBot", "FarmAllOut")


def _load_timings() -> Dict[str, Any]:
    if TIMINGS_JSON.exists():
        try:
            return json.loads(TIMINGS_JSON.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"v4": {}, "v5": {}, "calibration": {}}


def _save_timings(data: Dict[str, Any]) -> None:
    TIMINGS_JSON.parent.mkdir(parents=True, exist_ok=True)
    TIMINGS_JSON.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _run_cmd(cmd: List[str], label: str) -> float:
    print(f"\n[RUN:{label}] {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"[{label}] Command failed (exit {proc.returncode}) after {dt:.1f}s: {' '.join(cmd)}")
    print(f"[DONE:{label}] wall_clock={dt:.2f}s ({dt/60.0:.2f} min)", flush=True)
    return dt


def _seed_v4_league(league_dir: Path) -> None:
    if league_dir.exists():
        shutil.rmtree(league_dir)
    league_dir.mkdir(parents=True, exist_ok=True)
    sources = [
        (V4_INIT_S303, "seeded_gate2_s303.pt"),
        (V4_GATE2_S101, "seeded_gate2_s101.pt"),
        (FROZEN_V2_C16, "frozen_v2_c16.pt"),
        (FROZEN_V3_LATEST, "frozen_v3_latest.pt"),
    ]
    for src, dst_name in sources:
        if not src.exists():
            raise FileNotFoundError(f"Missing v4 league seed checkpoint: {src}")
        shutil.copy2(src, league_dir / dst_name)


def _seed_v5_league(league_dir: Path) -> None:
    if league_dir.exists():
        shutil.rmtree(league_dir)
    league_dir.mkdir(parents=True, exist_ok=True)
    sources = [
        (V5_INIT_S303, "seeded_v5min_clone_s303.pt"),
        (V5_CLONE_S101, "seeded_v5min_clone_s101.pt"),
    ]
    for src, dst_name in sources:
        if not src.exists():
            raise FileNotFoundError(f"Missing V5 league seed checkpoint: {src}")
        shutil.copy2(src, league_dir / dst_name)


def train_v4_arm(seeds: List[int], v4_updates: int, timings: Dict[str, Any], resume_existing: bool) -> Dict[int, float]:
    walls: Dict[int, float] = {}
    for seed in seeds:
        save_dir = CKPT_ROOT / f"v4_s{seed}"
        league_dir = CKPT_ROOT / f"v4_s{seed}_league"
        log_file = LOG_ROOT / f"v4_s{seed}.log"
        ckpt_out = save_dir / "spatial_latest.pt"

        if resume_existing and ckpt_out.exists() and str(seed) in timings.get("v4", {}):
            w = float(timings["v4"][str(seed)]["wall_s"])
            print(f"[SKIP] v4_s{seed} already exists (wall={w:.1f}s)", flush=True)
            walls[seed] = w
            continue

        if save_dir.exists():
            shutil.rmtree(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        _seed_v4_league(league_dir)
        if log_file.exists():
            log_file.unlink()

        cmd = [
            PYTHON_EXE,
            "rl/train_spatial.py",
            "--init-ckpt", str(V4_INIT_S303),
            "--save-dir", str(save_dir),
            "--run-name", f"gate3b_v4_s{seed}",
            "--critic-arch", "separate_gru",
            "--vf-loss", "bce",
            "--sim2real",
            "--num-envs", "512",
            "--rollout-steps", "128",
            "--mode", "22",
            "--league-dir", str(league_dir),
            "--league-allow-hash-mismatch",
            "--league-frac", "0.55",
            "--cycle-updates", "160",
            "--gamma", "1.0",
            "--gae-lambda", "0.95",
            "--shaping", "0.0",
            "--no-async-ppo",
            "--ppo-epochs", "2",
            "--target-kl", "0.02",
            "--critic-warmup-updates", "15",
            "--updates", str(v4_updates),
            "--lr", "1.2e-4",
            "--lr-end", "2e-5",
            "--lr-schedule", "cosine",
            "--ent-coef", "0.0025",
            "--ent-coef-end", "0.0005",
            "--spatial-ent-coef", "0.0001",
            "--spatial-ent-coef-end", "0.00001",
            "--bc-kl-coef", "0.0",
            "--type-explore-eps", "0.0",
            "--coarse-explore-eps", "0.0",
            "--eval-games", "0",
            "--seed", str(seed),
            "--log-file", str(log_file),
        ]
        dt = _run_cmd(cmd, f"v4_s{seed}")
        walls[seed] = dt
        timings.setdefault("v4", {})[str(seed)] = {
            "seed": seed,
            "updates": v4_updates,
            "wall_s": round(dt, 3),
            "sec_per_upd": round(dt / max(v4_updates, 1), 4),
            "ckpt": str(ckpt_out),
            "log": str(log_file),
        }
        _save_timings(timings)
    return walls


def calibrate_v5_updates(target_wall_s: float, timings: Dict[str, Any]) -> Tuple[int, int]:
    """Runs a 14-update probe on V5-min to measure exact warmup & full PPO update duration."""
    probe_dir = CKPT_ROOT / "_v5_calib_tmp"
    probe_league = CKPT_ROOT / "_v5_calib_league_tmp"
    if probe_dir.exists():
        shutil.rmtree(probe_dir)
    _seed_v5_league(probe_league)
    probe_jsonl = probe_dir / "train_metrics.jsonl"
    cmd = [
        PYTHON_EXE,
        "rl/train_v5.py",
        "--init-ckpt", str(V5_INIT_S303),
        "--save-dir", str(probe_dir),
        "--run-name", "gate3b_v5_calib",
        "--spatial-arch", "oracle_ptr",
        "--sim2real",
        "--wait1-only",
        "--disable-reserve",
        "--strategy-z", "zero",
        "--fork-prob", "0.0",
        "--search-every", "0",
        "--num-envs", "512",
        "--rollout-steps", "128",
        "--mode", "22",
        "--league-dir", str(probe_league),
        "--league-frac", "0.55",
        "--cycle-updates", "0",
        "--gamma", "1.0",
        "--gae-lambda", "0.95",
        "--shaping", "0.0",
        "--ppo-epochs", "2",
        "--target-kl", "0.02",
        "--minibatches", "8",
        "--critic-warmup-updates", "2",
        "--updates", "14",
        "--lr", "1.2e-4",
        "--lr-end", "2e-5",
        "--ent-coef", "0.0025",
        "--ent-coef-end", "0.0005",
        "--log-every", "1",
        "--save-every", "0",
        "--seed", "999",
    ]
    probe_wall = _run_cmd(cmd, "v5_wall_calibration_probe")
    rows = []
    if probe_jsonl.exists():
        for line in probe_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    # Cleanup temporary probe directories
    shutil.rmtree(probe_dir, ignore_errors=True)
    shutil.rmtree(probe_league, ignore_errors=True)

    if len(rows) >= 10:
        upd_times = [float(r["upd_s"]) for r in rows]
        warmup_times = upd_times[:2]
        full_times = upd_times[3:]  # skip first post-warmup transition update
        dt_warmup = statistics.median(warmup_times)
        dt_full = statistics.median(full_times)
        t_startup = max(0.0, probe_wall - sum(upd_times))
        # Account for periodic checkpoint saves (~0.25s per save)
        rem_wall = max(30.0, target_wall_s - t_startup - 15.0 * dt_warmup)
        matched_upds = 15 + int(round(rem_wall / max(dt_full, 0.1)))
    else:
        dt_warmup = probe_wall / 14.0
        dt_full = probe_wall / 14.0
        t_startup = 4.0
        matched_upds = int(round((target_wall_s - t_startup) / max(dt_full, 0.1)))

    matched_upds = max(100, matched_upds)
    # Use exact cycle_updates=80 when in expected 320..480 range (~5 cycle snapshots matching v4's 800/160=5)
    cycle_upds = 80 if (320 <= matched_upds <= 480) else max(40, int(round(matched_upds / 5.0)))

    timings["calibration"] = {
        "target_wall_s": round(target_wall_s, 3),
        "probe_wall_s": round(probe_wall, 3),
        "t_startup_s": round(t_startup, 3),
        "dt_warmup_s": round(dt_warmup, 4),
        "dt_full_s": round(dt_full, 4),
        "matched_v5_updates": matched_upds,
        "v5_cycle_updates": cycle_upds,
    }
    _save_timings(timings)
    print(
        f"[CALIB] target_wall={target_wall_s:.1f}s | V5 startup={t_startup:.1f}s "
        f"warmup={dt_warmup:.3f}s/upd full={dt_full:.3f}s/upd -> matched_upds={matched_upds}, cycle_updates={cycle_upds}",
        flush=True,
    )
    return matched_upds, cycle_upds


def train_v5_arm(
    seeds: List[int],
    v5_updates: int,
    cycle_updates: int,
    timings: Dict[str, Any],
    resume_existing: bool,
) -> Dict[int, float]:
    walls: Dict[int, float] = {}
    for seed in seeds:
        save_dir = CKPT_ROOT / f"v5_s{seed}"
        league_dir = CKPT_ROOT / f"v5_s{seed}_league"
        log_file = LOG_ROOT / f"v5_s{seed}.log"
        ckpt_out = save_dir / "latest.pt"

        if resume_existing and ckpt_out.exists() and str(seed) in timings.get("v5", {}):
            w = float(timings["v5"][str(seed)]["wall_s"])
            print(f"[SKIP] v5_s{seed} already exists (wall={w:.1f}s)", flush=True)
            walls[seed] = w
            continue

        if save_dir.exists():
            shutil.rmtree(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        _seed_v5_league(league_dir)
        if log_file.exists():
            log_file.unlink()

        cmd = [
            PYTHON_EXE,
            "rl/train_v5.py",
            "--init-ckpt", str(V5_INIT_S303),
            "--save-dir", str(save_dir),
            "--run-name", f"gate3b_v5_s{seed}",
            "--spatial-arch", "oracle_ptr",
            "--sim2real",
            "--wait1-only",
            "--disable-reserve",
            "--strategy-z", "zero",
            "--fork-prob", "0.0",
            "--search-every", "0",
            "--num-envs", "512",
            "--rollout-steps", "128",
            "--mode", "22",
            "--league-dir", str(league_dir),
            "--league-frac", "0.55",
            "--cycle-updates", str(cycle_updates),
            "--gamma", "1.0",
            "--gae-lambda", "0.95",
            "--shaping", "0.0",
            "--ppo-epochs", "2",
            "--target-kl", "0.02",
            "--minibatches", "8",
            "--critic-warmup-updates", "15",
            "--updates", str(v5_updates),
            "--lr", "1.2e-4",
            "--lr-end", "2e-5",
            "--ent-coef", "0.0025",
            "--ent-coef-end", "0.0005",
            "--seed", str(seed),
            "--log-file", str(log_file),
        ]
        dt = _run_cmd(cmd, f"v5_s{seed}")
        walls[seed] = dt
        timings.setdefault("v5", {})[str(seed)] = {
            "seed": seed,
            "updates": v5_updates,
            "cycle_updates": cycle_updates,
            "wall_s": round(dt, 3),
            "sec_per_upd": round(dt / max(v5_updates, 1), 4),
            "ckpt": str(ckpt_out),
            "log": str(log_file),
        }
        _save_timings(timings)
    return walls


def _dfa4_metrics(rep: Dict[str, Any]) -> Dict[str, float]:
    bots = rep.get("bots", {})
    wrs, farms, maxfs, rnds, r18s, r25s = [], [], [], [], [], []
    for b in DFA4_BOTS:
        if b in bots:
            r = bots[b]
            wrs.append(float(r["wr_pct"]))
            farms.append(float(r["pct_games_with_farm"]))
            maxfs.append(float(r["avg_max_farms"]))
            rnds.append(float(r["avg_round"]))
            r18s.append(float(r["r18_pct"]))
            r25s.append(float(r["r25_pct"]))
    if not wrs:
        return {"wr": 0.0, "farm": 0.0, "maxf": 0.0, "avg_r": 0.0, "r18": 0.0, "r25": 0.0}
    return {
        "wr": statistics.mean(wrs),
        "farm": statistics.mean(farms),
        "maxf": statistics.mean(maxfs),
        "avg_r": statistics.mean(rnds),
        "r18": statistics.mean(r18s),
        "r25": statistics.mean(r25s),
    }


def _select_best_seed(eval_json: Path, seeds: List[int]) -> Tuple[int, Dict[str, Any]]:
    """Selects best seed primarily by intra-arm H2H mean WR + DFA-4 + 10-bot pooled WR."""
    data = json.loads(eval_json.read_text(encoding="utf-8"))
    ckpts = data["checkpoints"]
    h2h_mat = (data.get("h2h") or {}).get("matrix") or {}
    best_idx = 0
    best_score = -1e9
    for idx, rep in enumerate(ckpts):
        lbl = rep["meta"]["label"]
        dfa = _dfa4_metrics(rep)["wr"]
        pool10 = float(rep["aggregate"]["pooled_wr_pct"])
        h2h_wrs = [float(cell["wr_pct"]) for cell in h2h_mat.get(lbl, {}).values()]
        h2h_avg = statistics.mean(h2h_wrs) if h2h_wrs else 50.0
        # Weighted composite emphasizing competitive strength (H2H + DFA-4 + 10-bot)
        score = 0.45 * h2h_avg + 0.35 * dfa + 0.20 * pool10
        if score > best_score:
            best_score = score
            best_idx = idx
    return seeds[best_idx], ckpts[best_idx]


def run_step3_evaluations(seeds: List[int], eval_games: int, timings: Dict[str, Any]) -> None:
    v4_ckpts = [CKPT_ROOT / f"v4_s{s}" / "spatial_latest.pt" for s in seeds]
    v5_ckpts = [CKPT_ROOT / f"v5_s{s}" / "latest.pt" for s in seeds]
    for p in v4_ckpts + v5_ckpts:
        if not p.exists():
            raise FileNotFoundError(f"Missing trained checkpoint for evaluation: {p}")

    # 3.1 Evaluate all 3 v4 seeds (10-bot + DFA-4 + intra-v4 H2H)
    v4_sb_json = LOG_ROOT / "eval_v4_scoreboard.json"
    v4_sb_md = LOG_ROOT / "eval_v4_scoreboard.md"
    _run_cmd(
        [
            PYTHON_EXE,
            "scripts/eval_spatial_scoreboard.py",
            "--ckpts", *[str(p) for p in v4_ckpts],
            "--games", str(eval_games),
            "--per-ckpt-sim2real",
            "--h2h",
            "--seed", "0",
            "--out-json", str(v4_sb_json),
            "--out-md", str(v4_sb_md),
        ],
        "eval_v4_scoreboard",
    )

    # 3.2 Evaluate all 3 V5-min seeds (10-bot + DFA-4 + intra-v5 H2H + micro counts)
    v5_sb_json = LOG_ROOT / "eval_v5_scoreboard.json"
    v5_sb_md = LOG_ROOT / "eval_v5_scoreboard.md"
    _run_cmd(
        [
            PYTHON_EXE,
            "scripts/eval_v5_scoreboard.py",
            "--ckpts", *[str(p) for p in v5_ckpts],
            "--games", str(eval_games),
            "--sim2real",
            "--h2h",
            "--seed", "0",
            "--out-json", str(v5_sb_json),
            "--out-md", str(v5_sb_md),
        ],
        "eval_v5_scoreboard",
    )

    # Determine best seed per architecture
    best_v4_seed, _ = _select_best_seed(v4_sb_json, seeds)
    best_v5_seed, _ = _select_best_seed(v5_sb_json, seeds)
    best_v4_ckpt = CKPT_ROOT / f"v4_s{best_v4_seed}" / "spatial_latest.pt"
    best_v5_ckpt = CKPT_ROOT / f"v5_s{best_v5_seed}" / "latest.pt"
    print(f"\n[BEST-SELECT] Best v4 = s{best_v4_seed} | Best V5-min = s{best_v5_seed}", flush=True)

    # 3.3 Paired seed-by-seed direct zero-snap-loss Cross-Arch H2H
    pair_jsons: Dict[int, Path] = {}
    for seed in seeds:
        oj = LOG_ROOT / f"h2h_pair_s{seed}.json"
        om = LOG_ROOT / f"h2h_pair_s{seed}.md"
        pair_jsons[seed] = oj
        _run_cmd(
            [
                PYTHON_EXE,
                "scripts/eval_v4_vs_v5_h2h.py",
                "--v5-ckpt", str(CKPT_ROOT / f"v5_s{seed}" / "latest.pt"),
                "--v4-ckpts", str(CKPT_ROOT / f"v4_s{seed}" / "spatial_latest.pt"),
                "--games", str(eval_games),
                "--sim2real",
                "--per-ckpt-v4-sim2real",
                "--seed", str(seed),
                "--out-json", str(oj),
                "--out-md", str(om),
            ],
            f"h2h_pair_v5_vs_v4_s{seed}",
        )

    # 3.4 Best V5-min seed vs Best v4 seed + Gate 2 s101 + Gate 2 s303 + v2_c16 + v3_latest
    best_v5_h2h_json = LOG_ROOT / "h2h_best_v5_vs_all.json"
    best_v5_h2h_md = LOG_ROOT / "h2h_best_v5_vs_all.md"
    _run_cmd(
        [
            PYTHON_EXE,
            "scripts/eval_v4_vs_v5_h2h.py",
            "--v5-ckpt", str(best_v5_ckpt),
            "--v4-ckpts",
            str(best_v4_ckpt),
            str(V4_GATE2_S101),
            str(V4_INIT_S303),
            str(FROZEN_V2_C16),
            str(FROZEN_V3_LATEST),
            "--games", str(eval_games),
            "--sim2real",
            "--per-ckpt-v4-sim2real",
            "--allow-hash-mismatch",
            "--seed", "42",
            "--out-json", str(best_v5_h2h_json),
            "--out-md", str(best_v5_h2h_md),
        ],
        f"h2h_best_v5_s{best_v5_seed}_vs_all",
    )

    # 3.5 Best v4 seed vs Gate 2 s101 + Gate 2 s303 + v2_c16 + v3_latest (skip-bots H2H)
    best_v4_base_json = LOG_ROOT / "h2h_best_v4_vs_baselines.json"
    best_v4_base_md = LOG_ROOT / "h2h_best_v4_vs_baselines.md"
    _run_cmd(
        [
            PYTHON_EXE,
            "scripts/eval_spatial_scoreboard.py",
            "--ckpts",
            str(best_v4_ckpt),
            str(V4_GATE2_S101),
            str(V4_INIT_S303),
            str(FROZEN_V2_C16),
            str(FROZEN_V3_LATEST),
            "--games", str(eval_games),
            "--skip-bots",
            "--h2h",
            "--per-ckpt-sim2real",
            "--allow-hash-mismatch",
            "--seed", "42",
            "--out-json", str(best_v4_base_json),
            "--out-md", str(best_v4_base_md),
        ],
        f"h2h_best_v4_s{best_v4_seed}_vs_baselines",
    )

    # 3.6 Generate comprehensive Gate 3B comparison summary (.md & .json)
    build_gate3b_summary(
        seeds=seeds,
        timings=timings,
        v4_sb_json=v4_sb_json,
        v5_sb_json=v5_sb_json,
        pair_jsons=pair_jsons,
        best_v4_seed=best_v4_seed,
        best_v5_seed=best_v5_seed,
        best_v5_h2h_json=best_v5_h2h_json,
        best_v4_base_json=best_v4_base_json,
    )


def _mean_std(vals: List[float]) -> Tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def build_gate3b_summary(
    seeds: List[int],
    timings: Dict[str, Any],
    v4_sb_json: Path,
    v5_sb_json: Path,
    pair_jsons: Dict[int, Path],
    best_v4_seed: int,
    best_v5_seed: int,
    best_v5_h2h_json: Path,
    best_v4_base_json: Path,
) -> None:
    v4_sb = json.loads(v4_sb_json.read_text(encoding="utf-8"))
    v5_sb = json.loads(v5_sb_json.read_text(encoding="utf-8"))
    best_v5_h2h = json.loads(best_v5_h2h_json.read_text(encoding="utf-8"))
    best_v4_base = json.loads(best_v4_base_json.read_text(encoding="utf-8"))

    sim_hash = v4_sb["env"]["sim_hash"]
    sim_ver = v4_sb["env"]["sim_physics_version"]

    v4_rows, v5_rows = [], []
    for idx, seed in enumerate(seeds):
        r4 = v4_sb["checkpoints"][idx]
        d4 = _dfa4_metrics(r4)
        a4 = r4["aggregate"]
        t4 = timings.get("v4", {}).get(str(seed), {})
        v4_rows.append({
            "seed": seed,
            "updates": t4.get("updates", r4["meta"]["update"]),
            "wall_s": float(t4.get("wall_s", 0.0)),
            "dfa4_wr": d4["wr"],
            "dfa4_farm": d4["farm"],
            "dfa4_maxf": d4["maxf"],
            "dfa4_r": d4["avg_r"],
            "dfa4_r18": d4["r18"],
            "dfa4_r25": d4["r25"],
            "pool10_wr": float(a4["pooled_wr_pct"]),
            "pool10_ci": [float(a4["pooled_ci_lo_pct"]), float(a4["pooled_ci_hi_pct"])],
            "pool10_farm": float(a4["macro_pct_games_with_farm"]),
            "pool10_maxf": float(a4["macro_avg_max_farms"]),
            "pool10_r": float(a4["macro_avg_round"]),
            "pool10_r18": float(a4["macro_r18_pct"]),
            "pool10_r25": float(a4["macro_r25_pct"]),
            "bots": {b: float(r4["bots"][b]["wr_pct"]) for b in DFA4_BOTS if b in r4["bots"]},
        })

        r5 = v5_sb["checkpoints"][idx]
        d5 = _dfa4_metrics(r5)
        a5 = r5["aggregate"]
        t5 = timings.get("v5", {}).get(str(seed), {})
        # Extract micro telemetry averages across 10 bots
        b5_list = list(r5["bots"].values())
        avg_tgt = statistics.mean([float(x.get("avg_set_target", 0.0)) for x in b5_list]) if b5_list else 0.0
        avg_ace_m = statistics.mean([float(x.get("avg_set_ace", 0.0)) for x in b5_list]) if b5_list else 0.0
        avg_darts = statistics.mean([float(x.get("avg_dart_places", 0.0)) for x in b5_list]) if b5_list else 0.0
        avg_aces = statistics.mean([float(x.get("avg_ace_places", 0.0)) for x in b5_list]) if b5_list else 0.0
        v5_rows.append({
            "seed": seed,
            "updates": t5.get("updates", r5["meta"]["update"]),
            "wall_s": float(t5.get("wall_s", 0.0)),
            "dfa4_wr": d5["wr"],
            "dfa4_farm": d5["farm"],
            "dfa4_maxf": d5["maxf"],
            "dfa4_r": d5["avg_r"],
            "dfa4_r18": d5["r18"],
            "dfa4_r25": d5["r25"],
            "pool10_wr": float(a5["pooled_wr_pct"]),
            "pool10_ci": [float(a5["pooled_ci_lo_pct"]), float(a5["pooled_ci_hi_pct"])],
            "pool10_farm": float(a5["macro_pct_games_with_farm"]),
            "pool10_maxf": float(a5["macro_avg_max_farms"]),
            "pool10_r": float(a5["macro_avg_round"]),
            "pool10_r18": float(a5["macro_r18_pct"]),
            "pool10_r25": float(a5["macro_r25_pct"]),
            "avg_set_target": round(avg_tgt, 2),
            "avg_set_ace": round(avg_ace_m, 2),
            "avg_dart_places": round(avg_darts, 2),
            "avg_ace_places": round(avg_aces, 2),
            "bots": {b: float(r5["bots"][b]["wr_pct"]) for b in DFA4_BOTS if b in r5["bots"]},
        })

    paired_h2h = []
    for seed in seeds:
        pj = json.loads(pair_jsons[seed].read_text(encoding="utf-8"))
        m = pj["matches"][0]
        paired_h2h.append({"seed": seed, **m})

    # Extract Best v4 vs baselines H2H cells
    b4_mat = (best_v4_base.get("h2h") or {}).get("matrix") or {}
    b4_lbl = best_v4_base["checkpoints"][0]["meta"]["label"]
    b4_vs_base = []
    for c_ent in best_v4_base["checkpoints"][1:]:
        opp_lbl = c_ent["meta"]["label"]
        cell = b4_mat.get(b4_lbl, {}).get(opp_lbl, {})
        b4_vs_base.append({"opp_label": opp_lbl, "opp_path": c_ent["meta"]["path"], **cell})

    # Aggregate 3-seed means & stds
    def _agg_arm(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        keys = ["wall_s", "dfa4_wr", "dfa4_farm", "dfa4_maxf", "dfa4_r", "dfa4_r18", "dfa4_r25",
                "pool10_wr", "pool10_farm", "pool10_maxf", "pool10_r", "pool10_r18", "pool10_r25"]
        out = {}
        for k in keys:
            m, s = _mean_std([float(r[k]) for r in rows])
            out[k] = {"mean": round(m, 2), "std": round(s, 2)}
        return out

    agg_v4 = _agg_arm(v4_rows)
    agg_v5 = _agg_arm(v5_rows)
    paired_v5_wrs = [float(p["v5_wr_pct"]) for p in paired_h2h]
    paired_v5_mean, paired_v5_std = _mean_std(paired_v5_wrs)

    wall_ratio_pct = 100.0 * (agg_v5["wall_s"]["mean"] - agg_v4["wall_s"]["mean"]) / max(agg_v4["wall_s"]["mean"], 1e-6)

    summary_json = {
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sim_physics_version": sim_ver,
        "sim_hash": sim_hash,
        "seeds": seeds,
        "timings": timings,
        "wall_clock_delta_pct": round(wall_ratio_pct, 2),
        "best_v4_seed": best_v4_seed,
        "best_v5_seed": best_v5_seed,
        "v4_seeds": v4_rows,
        "v5_seeds": v5_rows,
        "v4_agg": agg_v4,
        "v5_agg": agg_v5,
        "paired_h2h_v5_vs_v4": paired_h2h,
        "paired_h2h_v5_wr_mean_pct": round(paired_v5_mean, 2),
        "paired_h2h_v5_wr_std_pct": round(paired_v5_std, 2),
        "best_v5_vs_all": best_v5_h2h["matches"],
        "best_v4_vs_baselines": b4_vs_base,
    }
    out_json = LOG_ROOT / "gate3b_summary.json"
    out_json.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    # Render Markdown Report
    md_lines = [
        "# Gate 3B — Fair 3-Seed Equal-Wall-Clock A/B (`V5-min + RL` vs `v4 + RL`)",
        "",
        f"- **Timestamp (UTC):** `{summary_json['timestamp_utc']}`",
        f"- **Sim Provenance:** `{sim_ver}` | `sim_hash={sim_hash}`",
        f"- **Equal Wall-Clock Verification:** `v4` mean = `{agg_v4['wall_s']['mean']:.1f}s ± {agg_v4['wall_s']['std']:.1f}s` ({v4_rows[0]['updates']} upds) vs `V5-min` mean = `{agg_v5['wall_s']['mean']:.1f}s ± {agg_v5['wall_s']['std']:.1f}s` ({v5_rows[0]['updates']} upds) | delta = `{wall_ratio_pct:+.1f}%`",
        f"- **Best Seeds Selected:** `v4_s{best_v4_seed}` vs `v5_s{best_v5_seed}`",
        "",
        "## 1. Equal-Wall-Clock 3-Seed Head-to-Head Summary",
        "",
        "| Metric (3-Seed Mean ± Std, N=400/bot) | `v4 + RL` | `V5-min + RL` | Delta (`V5 - v4`) |",
        "| :--- | :---: | :---: | :---: |",
        f"| Wall-Clock / Seed (s) | `{agg_v4['wall_s']['mean']:.1f} ± {agg_v4['wall_s']['std']:.1f}s` | `{agg_v5['wall_s']['mean']:.1f} ± {agg_v5['wall_s']['std']:.1f}s` | `{wall_ratio_pct:+.1f}%` |",
        f"| **DFA-4 Pooled WR%** | **{agg_v4['dfa4_wr']['mean']:.1f}% ± {agg_v4['dfa4_wr']['std']:.1f}%** | **{agg_v5['dfa4_wr']['mean']:.1f}% ± {agg_v5['dfa4_wr']['std']:.1f}%** | `{agg_v5['dfa4_wr']['mean'] - agg_v4['dfa4_wr']['mean']:+.1f}pp` |",
        f"| **10-Bot Pooled WR%** | **{agg_v4['pool10_wr']['mean']:.1f}% ± {agg_v4['pool10_wr']['std']:.1f}%** | **{agg_v5['pool10_wr']['mean']:.1f}% ± {agg_v5['pool10_wr']['std']:.1f}%** | `{agg_v5['pool10_wr']['mean'] - agg_v4['pool10_wr']['mean']:+.1f}pp` |",
        f"| DFA-4 `Farm%` (`MaxFarms`) | `{agg_v4['dfa4_farm']['mean']:.1f}%` (`{agg_v4['dfa4_maxf']['mean']:.2f}`) | `{agg_v5['dfa4_farm']['mean']:.1f}%` (`{agg_v5['dfa4_maxf']['mean']:.2f}`) | `{agg_v5['dfa4_farm']['mean'] - agg_v4['dfa4_farm']['mean']:+.1f}pp` |",
        f"| 10-Bot `Farm%` (`MaxFarms`) | `{agg_v4['pool10_farm']['mean']:.1f}%` (`{agg_v4['pool10_maxf']['mean']:.2f}`) | `{agg_v5['pool10_farm']['mean']:.1f}%` (`{agg_v5['pool10_maxf']['mean']:.2f}`) | `{agg_v5['pool10_farm']['mean'] - agg_v4['pool10_farm']['mean']:+.1f}pp` |",
        f"| DFA-4 Avg R (`R18+%` / `R25+%`) | `{agg_v4['dfa4_r']['mean']:.1f}` (`{agg_v4['dfa4_r18']['mean']:.1f}%` / `{agg_v4['dfa4_r25']['mean']:.1f}%`) | `{agg_v5['dfa4_r']['mean']:.1f}` (`{agg_v5['dfa4_r18']['mean']:.1f}%` / `{agg_v5['dfa4_r25']['mean']:.1f}%`) | `{agg_v5['dfa4_r']['mean'] - agg_v4['dfa4_r']['mean']:+.1f}R` |",
        f"| 10-Bot Avg R (`R18+%` / `R25+%`) | `{agg_v4['pool10_r']['mean']:.1f}` (`{agg_v4['pool10_r18']['mean']:.1f}%` / `{agg_v4['pool10_r25']['mean']:.1f}%`) | `{agg_v5['pool10_r']['mean']:.1f}` (`{agg_v5['pool10_r18']['mean']:.1f}%` / `{agg_v5['pool10_r25']['mean']:.1f}%`) | `{agg_v5['pool10_r']['mean'] - agg_v4['pool10_r']['mean']:+.1f}R` |",
        f"| **Paired Direct H2H (`V5 vs v4`)** | `{100.0 - paired_v5_mean:.1f}% ± {paired_v5_std:.1f}%` | **{paired_v5_mean:.1f}% ± {paired_v5_std:.1f}%** | `{2.0 * paired_v5_mean - 100.0:+.1f}pp` |",
        "",
        "## 2. Per-Seed Bot Scoreboard Breakdown (`N = 400` / bot)",
        "",
        "| Arm & Seed | Upds | Wall (s) | DFA-4 WR | ProFarm | GM | Greedy | FAO | 10-Bot WR [95% CI] | DFA4 Farm% (MaxF) | 10-Bot Farm% (MaxF) | 10-Bot R (R18+/R25+) | V5 Micro (Tgt/AceM) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in v4_rows:
        md_lines.append(
            f"| `v4_s{r['seed']}` | {r['updates']} | {r['wall_s']:.1f} | **{r['dfa4_wr']:.1f}%** | "
            f"{r['bots'].get('ProFarm', 0):.1f}% | {r['bots'].get('Grandmaster', 0):.1f}% | {r['bots'].get('GreedyBot', 0):.1f}% | {r['bots'].get('FarmAllOut', 0):.1f}% | "
            f"**{r['pool10_wr']:.1f}%** [{r['pool10_ci'][0]:.1f}%, {r['pool10_ci'][1]:.1f}%] | "
            f"{r['dfa4_farm']:.1f}% ({r['dfa4_maxf']:.2f}) | {r['pool10_farm']:.1f}% ({r['pool10_maxf']:.2f}) | "
            f"{r['pool10_r']:.1f} ({r['pool10_r18']:.1f}%/{r['pool10_r25']:.1f}%) | — |"
        )
    for r in v5_rows:
        md_lines.append(
            f"| `v5_s{r['seed']}` | {r['updates']} | {r['wall_s']:.1f} | **{r['dfa4_wr']:.1f}%** | "
            f"{r['bots'].get('ProFarm', 0):.1f}% | {r['bots'].get('Grandmaster', 0):.1f}% | {r['bots'].get('GreedyBot', 0):.1f}% | {r['bots'].get('FarmAllOut', 0):.1f}% | "
            f"**{r['pool10_wr']:.1f}%** [{r['pool10_ci'][0]:.1f}%, {r['pool10_ci'][1]:.1f}%] | "
            f"{r['dfa4_farm']:.1f}% ({r['dfa4_maxf']:.2f}) | {r['pool10_farm']:.1f}% ({r['pool10_maxf']:.2f}) | "
            f"{r['pool10_r']:.1f} ({r['pool10_r18']:.1f}%/{r['pool10_r25']:.1f}%) | {r['avg_set_target']:.1f}/{r['avg_set_ace']:.1f} |"
        )

    md_lines.extend([
        "",
        "## 3. Direct Zero-Snap-Loss Cross-Arch H2H (`N = 400` Mirror-Balanced)",
        "",
        "### 3A. Paired Seed-by-Seed (`v5_s{seed}` vs `v4_s{seed}`)",
        "",
        "| Pair | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | R25+% | V5 Farm% | v4 Farm% |",
        "| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for p in paired_h2h:
        md_lines.append(
            f"| `v5_s{p['seed']}` vs `v4_s{p['seed']}` | {p['completed']} | **{p['v5_wr_pct']:.1f}%** [{p['ci_lo_pct']:.1f}%, {p['ci_hi_pct']:.1f}%] | "
            f"{p['v5_wins']}-{p['draws']}-{p['v4_wins']} | {p['v5_as_p0_wr_pct']:.1f}% | {p['v5_as_p1_wr_pct']:.1f}% | "
            f"{p['seat_skew_pp']:+.1f}pp | {p['avg_round']:.1f} | {p['r18_pct']:.1f}% | {p['r25_pct']:.1f}% | {p['v5_farm_pct']:.0f}% | {p['v4_farm_pct']:.0f}% |"
        )

    md_lines.extend([
        "",
        f"### 3B. Best `V5-min` (`v5_s{best_v5_seed}`) vs Best `v4` (`v4_s{best_v4_seed}`) & Frozen Baselines",
        "",
        "| v4 Opponent | N | V5 WR% [95% Wilson CI] | W-D-L | V5 as P0 | V5 as P1 | Skew | Avg R | R18+% | R25+% | V5 Farm% | v4 Farm% |",
        "| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for m in best_v5_h2h["matches"]:
        md_lines.append(
            f"| `{m['v4_label']}` | {m['completed']} | **{m['v5_wr_pct']:.1f}%** [{m['ci_lo_pct']:.1f}%, {m['ci_hi_pct']:.1f}%] | "
            f"{m['v5_wins']}-{m['draws']}-{m['v4_wins']} | {m['v5_as_p0_wr_pct']:.1f}% | {m['v5_as_p1_wr_pct']:.1f}% | "
            f"{m['seat_skew_pp']:+.1f}pp | {m['avg_round']:.1f} | {m['r18_pct']:.1f}% | {m['r25_pct']:.1f}% | {m['v5_farm_pct']:.0f}% | {m['v4_farm_pct']:.0f}% |"
        )

    md_lines.extend([
        "",
        f"### 3C. Best `v4` (`v4_s{best_v4_seed}`) vs Frozen Baselines (`N = 400` Mirror-Balanced)",
        "",
        "| v4 Baseline Opponent | N | Best v4 WR% [95% Wilson CI] | W-D-L | As P0 | As P1 | Skew | Avg R | R18+% | R25+% |",
        "| :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for cell in b4_vs_base:
        md_lines.append(
            f"| `{cell['opp_label']}` | {cell.get('completed', 0)} | **{cell.get('wr_pct', 0):.1f}%** [{cell.get('ci_lo_pct', 0):.1f}%, {cell.get('ci_hi_pct', 0):.1f}%] | "
            f"{cell.get('a_wins', 0)}-{cell.get('draws', 0)}-{cell.get('b_wins', 0)} | {cell.get('a_as_p0_wr_pct', 0):.1f}% | {cell.get('a_as_p1_wr_pct', 0):.1f}% | "
            f"{cell.get('seat_skew_pp', 0):+.1f}pp | {cell.get('avg_round', 0):.1f} | {cell.get('r18_pct', 0):.1f}% | {cell.get('r25_pct', 0):.1f}% |"
        )

    out_md = LOG_ROOT / "gate3b_summary.md"
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\n[SAVED] Gate 3B Summary -> {out_md} & {out_json}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate 3B Equal-Wall-Clock 3-Seed A/B Orchestrator (V5-min vs v4)")
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    p.add_argument("--v4-updates", type=int, default=800)
    p.add_argument("--v5-updates", type=int, default=0, help="0 = dynamically match v4 exact wall-clock via calibration probe")
    p.add_argument("--v5-cycle-updates", type=int, default=80)
    p.add_argument("--eval-games", type=int, default=400)
    p.add_argument("--only-v4", action="store_true")
    p.add_argument("--only-v5", action="store_true")
    p.add_argument("--only-eval", action="store_true")
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--resume-existing", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    timings = _load_timings()

    if not args.only_eval:
        if not args.only_v5:
            train_v4_arm(args.seeds, int(args.v4_updates), timings, bool(args.resume_existing))

        if not args.only_v4:
            if not V5_CLONE_S101.exists():
                raise FileNotFoundError(f"Missing Step 1 V5 clone of s101: {V5_CLONE_S101}")
            v5_upds = int(args.v5_updates)
            v5_cyc = int(args.v5_cycle_updates)
            if v5_upds <= 0:
                v4_walls = [float(timings["v4"][str(s)]["wall_s"]) for s in args.seeds if str(s) in timings.get("v4", {})]
                if not v4_walls:
                    raise RuntimeError("No measured v4 wall-clock timings found; run v4 arm first or pass --v5-updates.")
                target_wall = statistics.mean(v4_walls)
                v5_upds, v5_cyc = calibrate_v5_updates(target_wall, timings)
            train_v5_arm(args.seeds, v5_upds, v5_cyc, timings, bool(args.resume_existing))

    if not args.skip_eval:
        run_step3_evaluations(args.seeds, int(args.eval_games), timings)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
