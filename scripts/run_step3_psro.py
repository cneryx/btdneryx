"""
Step 3 — Continuous Adversarial Self-Play Loop (3 PSRO Generations: Gen 1 -> Gen 2 -> Gen 3).

Starts from `checkpoints_step2_skills/v4_skill_cf.pt` on frozen `btdb-sim-v2026.3-gate0-frozen`
(`sim_hash = c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228`).

Pure authentic mechanics:
  - zero logit hacks, zero artificial reward shaping (`--shaping 0.0`)
  - `--sim2real`, `separate_gru + bce`, `gamma = 1.0`, `gae_lambda = 0.95`
  - online whole-episode 2-slot PFSP, permanent HoF league (zero FIFO-6 deletion)

Saves all checkpoints under `checkpoints_psro/` and all logs/evaluations under `logs/step3_psro/`.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env

EXPECTED_SIM_HASH = "c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228"
DATA_DIR = "data"
MAP_PATH = "data/maps/offside.toml"
FORK_ARCHIVE = "data/fork_archives/offside_dfa_brf_r14_35_v4.btdbarch"

CKPT_ROOT = Path("checkpoints_psro")
HOF_DIR = CKPT_ROOT / "hof_league"
LOG_ROOT = Path("logs/step3_psro")

INITIAL_HOF_SEEDS: Dict[str, Path] = {
    "hof_v4_skill_cf.pt": Path("checkpoints_step2_skills/v4_skill_cf.pt"),
    "hof_v4_macro_v1.pt": Path("checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt"),
    "hof_exploiter_vs_macro_v1.pt": Path("checkpoints_macro_v1/exploiter_vs_macro_v1/spatial_latest.pt"),
    "hof_v4_champ_v3.pt": Path("checkpoints_gate4/v4_champ_v3/spatial_latest.pt"),
    "hof_exploiter_vs_r1.pt": Path("checkpoints_gate4/exploiter_vs_r1/spatial_latest.pt"),
}


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    line = f"[{_utc_now()}] {msg}"
    print(line, flush=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    with open(LOG_ROOT / "orchestrator.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _verify_sim_hash() -> str:
    cur_hash = str(btdb_env.sim_hash(DATA_DIR, [MAP_PATH]))
    if cur_hash != EXPECTED_SIM_HASH:
        raise RuntimeError(
            f"FATAL sim_hash mismatch! expected={EXPECTED_SIM_HASH}, got={cur_hash}. "
            "Do NOT modify crates/btdb-sim/, crates/btdb-py/, or data/*.toml!"
        )
    return cur_hash


def _copy_atomic(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Missing required checkpoint: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _prepare_single_target_league(target_dir: Path, target_ckpt: Path, target_name: str) -> Path:
    if not target_ckpt.exists():
        raise FileNotFoundError(f"Missing exploiter target checkpoint: {target_ckpt}")
    target_dir.mkdir(parents=True, exist_ok=True)
    for old_pt in target_dir.glob("*.pt"):
        old_pt.unlink()
    dst = target_dir / target_name
    _copy_atomic(target_ckpt, dst)
    return dst


def _done_marker(stage: str) -> Path:
    return LOG_ROOT / f".done_{stage}.json"


def _run_cmd(
    stage: str,
    cmd: List[str],
    *,
    tee_log: Optional[Path] = None,
    force: bool = False,
) -> None:
    marker = _done_marker(stage)
    if marker.exists() and not force:
        _log(f"[SKIP] Stage `{stage}` already completed ({marker}).")
        return

    cmd_str = " ".join(cmd)
    _log(f"[START] Stage `{stage}`")
    _log(f"[CMD]   {cmd_str}")
    t0 = time.perf_counter()

    if tee_log is not None:
        tee_log.parent.mkdir(parents=True, exist_ok=True)
        with open(tee_log, "w", encoding="utf-8") as log_fh:
            log_fh.write(f"[CLI] {cmd_str}\n")
            log_fh.write(f"[PROVENANCE] sim_hash={EXPECTED_SIM_HASH} started_utc={_utc_now()}\n")
            log_fh.flush()
            proc = subprocess.Popen(
                cmd,
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_fh.write(line)
                log_fh.flush()
            rc = proc.wait()
    else:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
        rc = proc.returncode

    elapsed = time.perf_counter() - t0
    if rc != 0:
        _log(f"[FAIL]  Stage `{stage}` exited with rc={rc} after {elapsed:.1f}s")
        raise RuntimeError(f"Stage `{stage}` failed with exit code {rc}")

    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(
        json.dumps(
            {
                "stage": stage,
                "completed_utc": _utc_now(),
                "elapsed_s": round(elapsed, 2),
                "sim_hash": EXPECTED_SIM_HASH,
                "cmd": cmd,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _log(f"[DONE]  Stage `{stage}` finished in {elapsed:.1f}s ({elapsed/60.0:.2f} min)")


def _build_exploiter_cmd(
    py: str,
    *,
    init_ckpt: Path,
    target_league_dir: Path,
    save_dir: Path,
    log_file: Path,
    run_name: str,
    seed: int,
    updates: int = 600,
) -> List[str]:
    return [
        py, "rl/train_spatial.py",
        "--init-ckpt", str(init_ckpt),
        "--critic-arch", "separate_gru",
        "--vf-loss", "bce",
        "--sim2real",
        "--mode", "0",
        "--league-frac", "1.0",
        "--league-dir", str(target_league_dir),
        "--num-envs", "1024",
        "--rollout-steps", "128",
        "--gamma", "1.0",
        "--gae-lambda", "0.95",
        "--shaping", "0.0",
        "--no-async-ppo",
        "--ppo-epochs", "2",
        "--target-kl", "0.02",
        "--lr", "2.0e-4",
        "--lr-end", "3e-5",
        "--lr-schedule", "cosine",
        "--ent-coef", "0.004",
        "--ent-coef-end", "0.0005",
        "--spatial-ent-coef", "0.00012",
        "--spatial-ent-coef-end", "0.000015",
        "--critic-warmup-updates", "15",
        "--bc-kl-coef", "0.0",
        "--type-explore-eps", "0.0",
        "--coarse-explore-eps", "0.0",
        "--eval-games", "0",
        "--updates", str(updates),
        "--seed", str(seed),
        "--run-name", run_name,
        "--save-dir", str(save_dir),
        "--log-file", str(log_file),
    ]


def _build_analyze_exploiter_cmd(
    py: str,
    *,
    exploiter_ckpt: Path,
    target_ckpt: Path,
    out_md: Path,
    out_json: Path,
    seed: int,
    games: int = 400,
) -> List[str]:
    return [
        py, "scripts/analyze_exploiter_h2h.py",
        "--exploiter", str(exploiter_ckpt),
        "--target", str(target_ckpt),
        "--games", str(games),
        "--seed", str(seed),
        "--out-md", str(out_md),
        "--out-json", str(out_json),
    ]


def _seed_initial_hof() -> None:
    HOF_DIR.mkdir(parents=True, exist_ok=True)
    for dst_name, src_path in INITIAL_HOF_SEEDS.items():
        if not src_path.exists():
            raise FileNotFoundError(f"Required initial HoF seed missing: {src_path}")
        dst_path = HOF_DIR / dst_name
        if not dst_path.exists():
            _copy_atomic(src_path, dst_path)
            _log(f"[HOF] Seeded {dst_path} <- {src_path}")
        else:
            _log(f"[HOF] Verified existing {dst_path}")
    if not Path(FORK_ARCHIVE).exists():
        raise FileNotFoundError(f"Required fork archive missing: {FORK_ARCHIVE}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Step 3: 3-Generation Continuous Adversarial PSRO Loop")
    parser.add_argument("--force", action="store_true", help="Re-run all stages even if .done markers exist")
    args = parser.parse_args(argv)

    t_all = time.perf_counter()
    py = sys.executable

    sim_h = _verify_sim_hash()
    _log(f"=== Step 3 Continuous Adversarial PSRO Loop (Gen 1 -> Gen 2 -> Gen 3) ===")
    _log(f"Python: {py}")
    _log(f"Verified sim_hash: {sim_h} (SIM_PHYSICS_VERSION={getattr(btdb_env, 'SIM_PHYSICS_VERSION', 'unknown')})")

    _seed_initial_hof()

    # =========================================================================
    # GENERATION 1: v4_psro_g1 (1,200 updates) + Fresh Self-Seeded exp_g1 (600)
    # =========================================================================
    g1_ckpt = CKPT_ROOT / "v4_psro_g1" / "spatial_latest.pt"
    exp_g1_ckpt = CKPT_ROOT / "exp_g1" / "spatial_latest.pt"

    _run_cmd(
        "gen1_v4_psro_g1",
        [
            py, "rl/train_spatial.py",
            "--init-ckpt", "checkpoints_step2_skills/v4_skill_cf.pt",
            "--critic-arch", "separate_gru",
            "--vf-loss", "bce",
            "--sim2real",
            "--bc-kl-ckpt", "checkpoints_step2_skills/v4_skill_cf.pt",
            "--bc-kl-coef", "0.03",
            "--bc-kl-coef-end", "0.0",
            "--bc-kl-reverse",
            "--spatial-ent-coef", "0.00008",
            "--spatial-ent-coef-end", "0.00001",
            "--ent-coef", "0.003",
            "--ent-coef-end", "0.0005",
            "--lr", "1.5e-4",
            "--lr-end", "2.5e-5",
            "--lr-schedule", "cosine",
            "--critic-warmup-updates", "20",
            "--mode", "22",
            "--league-dir", str(HOF_DIR),
            "--league-frac", "0.60",
            "--cycle-updates", "250",
            "--fork-archive", FORK_ARCHIVE,
            "--fork-prob", "0.25",
            "--fork-burnin", "12",
            "--num-envs", "1024",
            "--rollout-steps", "128",
            "--gamma", "1.0",
            "--gae-lambda", "0.95",
            "--shaping", "0.0",
            "--no-async-ppo",
            "--ppo-epochs", "2",
            "--target-kl", "0.02",
            "--type-explore-eps", "0.0",
            "--coarse-explore-eps", "0.0",
            "--eval-games", "0",
            "--updates", "1200",
            "--seed", "701",
            "--run-name", "v4_psro_g1",
            "--save-dir", str(CKPT_ROOT / "v4_psro_g1"),
            "--log-file", str(LOG_ROOT / "v4_psro_g1.log"),
        ],
        force=args.force,
    )

    exp_g1_target_dir = CKPT_ROOT / "exp_g1_target_league"
    if not _done_marker("gen1_exp_g1").exists() or args.force:
        _prepare_single_target_league(exp_g1_target_dir, g1_ckpt, "target_v4_psro_g1.pt")

    _run_cmd(
        "gen1_exp_g1",
        _build_exploiter_cmd(
            py,
            init_ckpt=g1_ckpt,
            target_league_dir=exp_g1_target_dir,
            save_dir=CKPT_ROOT / "exp_g1",
            log_file=LOG_ROOT / "exp_g1.log",
            run_name="exp_g1",
            seed=1701,
            updates=600,
        ),
        force=args.force,
    )

    _run_cmd(
        "gen1_exp_g1_diag",
        _build_analyze_exploiter_cmd(
            py,
            exploiter_ckpt=exp_g1_ckpt,
            target_ckpt=g1_ckpt,
            out_md=LOG_ROOT / "exp_g1_diag.md",
            out_json=LOG_ROOT / "exp_g1_diag.json",
            seed=1701,
            games=400,
        ),
        tee_log=LOG_ROOT / "exp_g1_diag.log",
        force=args.force,
    )

    _copy_atomic(g1_ckpt, HOF_DIR / "hof_v4_psro_g1.pt")
    _copy_atomic(exp_g1_ckpt, HOF_DIR / "hof_exp_g1.pt")
    _log(f"[HOF] Permanently added hof_v4_psro_g1.pt and hof_exp_g1.pt to {HOF_DIR}")

    # =========================================================================
    # GENERATION 2: v4_psro_g2 (1,000 updates) + Fresh Self-Seeded exp_g2 (600)
    # =========================================================================
    g2_ckpt = CKPT_ROOT / "v4_psro_g2" / "spatial_latest.pt"
    exp_g2_ckpt = CKPT_ROOT / "exp_g2" / "spatial_latest.pt"

    _run_cmd(
        "gen2_v4_psro_g2",
        [
            py, "rl/train_spatial.py",
            "--init-ckpt", str(g1_ckpt),
            "--resume",
            "--critic-arch", "separate_gru",
            "--vf-loss", "bce",
            "--sim2real",
            "--mode", "22",
            "--league-dir", str(HOF_DIR),
            "--league-frac", "0.65",
            "--cycle-updates", "250",
            "--fork-archive", FORK_ARCHIVE,
            "--fork-prob", "0.25",
            "--fork-burnin", "12",
            "--num-envs", "1024",
            "--rollout-steps", "128",
            "--gamma", "1.0",
            "--gae-lambda", "0.95",
            "--shaping", "0.0",
            "--no-async-ppo",
            "--ppo-epochs", "2",
            "--target-kl", "0.02",
            "--bc-kl-coef", "0.0",
            "--type-explore-eps", "0.0",
            "--coarse-explore-eps", "0.0",
            "--eval-games", "0",
            "--lr", "1.0e-4",
            "--lr-end", "1.5e-5",
            "--lr-schedule", "cosine",
            "--ent-coef", "0.0022",
            "--ent-coef-end", "0.0004",
            "--spatial-ent-coef", "0.00006",
            "--spatial-ent-coef-end", "0.00001",
            "--critic-warmup-updates", "10",
            "--updates", "1000",
            "--seed", "702",
            "--run-name", "v4_psro_g2",
            "--save-dir", str(CKPT_ROOT / "v4_psro_g2"),
            "--log-file", str(LOG_ROOT / "v4_psro_g2.log"),
        ],
        force=args.force,
    )

    exp_g2_target_dir = CKPT_ROOT / "exp_g2_target_league"
    if not _done_marker("gen2_exp_g2").exists() or args.force:
        _prepare_single_target_league(exp_g2_target_dir, g2_ckpt, "target_v4_psro_g2.pt")

    _run_cmd(
        "gen2_exp_g2",
        _build_exploiter_cmd(
            py,
            init_ckpt=g2_ckpt,
            target_league_dir=exp_g2_target_dir,
            save_dir=CKPT_ROOT / "exp_g2",
            log_file=LOG_ROOT / "exp_g2.log",
            run_name="exp_g2",
            seed=1702,
            updates=600,
        ),
        force=args.force,
    )

    _run_cmd(
        "gen2_exp_g2_diag",
        _build_analyze_exploiter_cmd(
            py,
            exploiter_ckpt=exp_g2_ckpt,
            target_ckpt=g2_ckpt,
            out_md=LOG_ROOT / "exp_g2_diag.md",
            out_json=LOG_ROOT / "exp_g2_diag.json",
            seed=1702,
            games=400,
        ),
        tee_log=LOG_ROOT / "exp_g2_diag.log",
        force=args.force,
    )

    _copy_atomic(g2_ckpt, HOF_DIR / "hof_v4_psro_g2.pt")
    _copy_atomic(exp_g2_ckpt, HOF_DIR / "hof_exp_g2.pt")
    _log(f"[HOF] Permanently added hof_v4_psro_g2.pt and hof_exp_g2.pt to {HOF_DIR}")

    # =========================================================================
    # GENERATION 3: v4_psro_g3 (1,000 updates) + Final Self-Seeded exp_g3 (600)
    # =========================================================================
    g3_ckpt = CKPT_ROOT / "v4_psro_g3" / "spatial_latest.pt"
    exp_g3_ckpt = CKPT_ROOT / "exp_g3" / "spatial_latest.pt"

    _run_cmd(
        "gen3_v4_psro_g3",
        [
            py, "rl/train_spatial.py",
            "--init-ckpt", str(g2_ckpt),
            "--resume",
            "--critic-arch", "separate_gru",
            "--vf-loss", "bce",
            "--sim2real",
            "--mode", "22",
            "--league-dir", str(HOF_DIR),
            "--league-frac", "0.65",
            "--cycle-updates", "250",
            "--fork-archive", FORK_ARCHIVE,
            "--fork-prob", "0.25",
            "--fork-burnin", "12",
            "--num-envs", "1024",
            "--rollout-steps", "128",
            "--gamma", "1.0",
            "--gae-lambda", "0.95",
            "--shaping", "0.0",
            "--no-async-ppo",
            "--ppo-epochs", "2",
            "--target-kl", "0.02",
            "--bc-kl-coef", "0.0",
            "--type-explore-eps", "0.0",
            "--coarse-explore-eps", "0.0",
            "--eval-games", "0",
            "--lr", "8e-5",
            "--lr-end", "1e-5",
            "--lr-schedule", "cosine",
            "--ent-coef", "0.0018",
            "--ent-coef-end", "0.0003",
            "--spatial-ent-coef", "0.00005",
            "--spatial-ent-coef-end", "0.00001",
            "--critic-warmup-updates", "10",
            "--updates", "1000",
            "--seed", "703",
            "--run-name", "v4_psro_g3",
            "--save-dir", str(CKPT_ROOT / "v4_psro_g3"),
            "--log-file", str(LOG_ROOT / "v4_psro_g3.log"),
        ],
        force=args.force,
    )

    exp_g3_target_dir = CKPT_ROOT / "exp_g3_target_league"
    if not _done_marker("gen3_exp_g3").exists() or args.force:
        _prepare_single_target_league(exp_g3_target_dir, g3_ckpt, "target_v4_psro_g3.pt")

    _run_cmd(
        "gen3_exp_g3",
        _build_exploiter_cmd(
            py,
            init_ckpt=g3_ckpt,
            target_league_dir=exp_g3_target_dir,
            save_dir=CKPT_ROOT / "exp_g3",
            log_file=LOG_ROOT / "exp_g3.log",
            run_name="exp_g3",
            seed=1703,
            updates=600,
        ),
        force=args.force,
    )

    _run_cmd(
        "gen3_exp_g3_diag",
        _build_analyze_exploiter_cmd(
            py,
            exploiter_ckpt=exp_g3_ckpt,
            target_ckpt=g3_ckpt,
            out_md=LOG_ROOT / "exp_g3_diag.md",
            out_json=LOG_ROOT / "exp_g3_diag.json",
            seed=1703,
            games=400,
        ),
        tee_log=LOG_ROOT / "exp_g3_diag.log",
        force=args.force,
    )

    _copy_atomic(g3_ckpt, HOF_DIR / "hof_v4_psro_g3.pt")
    _copy_atomic(exp_g3_ckpt, HOF_DIR / "hof_exp_g3.pt")
    _log(f"[HOF] Permanently added hof_v4_psro_g3.pt and hof_exp_g3.pt to {HOF_DIR}")

    # =========================================================================
    # FINAL EVALUATION 1: 5-Metric Honest Scoreboard (N=400, --sim2real)
    # =========================================================================
    _run_cmd(
        "eval_r4_metrics",
        [
            py, "scripts/eval_r4_metrics.py",
            "--ckpts",
            "v4_macro_v1=checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt",
            "v4_skill_cf=checkpoints_step2_skills/v4_skill_cf.pt",
            f"v4_psro_g1={g1_ckpt.as_posix()}",
            f"v4_psro_g2={g2_ckpt.as_posix()}",
            f"v4_psro_g3={g3_ckpt.as_posix()}",
            "--games", "400",
            "--sim2real",
            "--seed", "2026",
            "--out-md", str(LOG_ROOT / "psro_r4_metrics.md"),
            "--out-json", str(LOG_ROOT / "psro_r4_metrics.json"),
        ],
        tee_log=LOG_ROOT / "psro_r4_metrics.log",
        force=args.force,
    )

    # =========================================================================
    # FINAL EVALUATION 2: Championship H2H + Bootstrapped 95% Nash CIs
    # =========================================================================
    _run_cmd(
        "eval_championship_h2h",
        [
            py, "scripts/eval_spatial_scoreboard.py",
            "--ckpts",
            g3_ckpt.as_posix(),
            g2_ckpt.as_posix(),
            g1_ckpt.as_posix(),
            "checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt",
            "checkpoints_macro_v1/exploiter_vs_macro_v1/spatial_latest.pt",
            exp_g1_ckpt.as_posix(),
            exp_g2_ckpt.as_posix(),
            exp_g3_ckpt.as_posix(),
            "--games", "400",
            "--h2h",
            "--per-ckpt-sim2real",
            "--seed", "2026",
            "--out-md", str(LOG_ROOT / "psro_championship_h2h.md"),
            "--out-json", str(LOG_ROOT / "psro_championship_h2h.json"),
        ],
        tee_log=LOG_ROOT / "psro_championship_h2h.log",
        force=args.force,
    )

    final_hash = _verify_sim_hash()
    total_el = time.perf_counter() - t_all
    _log(
        f"=== Step 3 PSRO COMPLETE in {total_el:.1f}s ({total_el/60.0:.2f} min) | "
        f"sim_hash={final_hash} ==="
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
