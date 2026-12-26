"""
Priority #2 — Resumable Nash-Weighted Population PSRO Outer-Loop Orchestrator
(`scripts/run_nash_psro.py`).

Supports BOTH `--arch v5` and `--arch v4`, multi-seed (`>= 2` seeds), resumable
`.done_<stage>.json` markers, incremental `PayoffMatrixCache`, exact Nash solving,
`payoff_gen{g}.json` export matching `rl/train_v5.py --pfsp-mode nash`,
2 fresh `85.2M`-transition exploiters per generation (1 self-seeded, 1 cross-basin)
evaluated against the population Nash mixture, Nash-preserving pruning (`max_size=12`),
and strict isolation of `baked_W` as a held-out benchmark canary ONLY.

Hard Rules Enforced:
  - `--search-every 0` strictly enforced (rejects any non-zero value).
  - Pure RL (`--mode 23`, `--shaping 0.0`, aligned `--updates`, ZERO `--max-wall-seconds`).
  - `baked_W` NEVER enters any training league or `--v4-sparring-dir` pool!
  - Supports `--dry-run` for full CPU-only command generation & JSON wiring verification.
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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.nash_psro import (
    DFA_REF_MEMBER_NAME,
    PayoffMatrixCache,
    _serialize_deploy_minimax,
    check_exploiter_hygiene,
    evaluate_exploiter_vs_nash_mixture,
    export_v5_payoff_json,
    is_fixed_bot_member,
    make_dfa_ref_entry,
    prune_population,
    sha256_file,
    solve_dual_view_equilibrium,
    solve_qre_equilibrium,
    solve_restricted_minimax_deploy,
    solve_symmetric_nash,
)

# 85.2M transitions = 650 updates * 131,072 transitions/update (N=512,T=256 or N=1024,T=128)
EXPLOITER_TARGET_TRANSITIONS = 85_196_800
EXPLOITER_DEFAULT_UPDATES = 650
GATE_EXPLOITABILITY = 0.68
STRETCH_EXPLOITABILITY = 0.65
ADMIT_EXPLOITER_THRESHOLD = 0.55


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _get_sim_provenance(data_dir: str, map_path: Any, arch: str = "v5") -> Tuple[str, str]:
    arch_norm = str(arch).strip().lower()
    if arch_norm not in ("v5", "v4"):
        raise ValueError(f"Unsupported arch for _get_sim_provenance: {arch!r} (expected 'v5' or 'v4')")
    map_list = [map_path] if isinstance(map_path, (str, Path)) else [str(m) for m in map_path]
    try:
        import btdb_env  # type: ignore

        sim_h = str(btdb_env.sim_hash(data_dir, [str(m) for m in map_list]))
        if arch_norm == "v5":
            mask_v = str(getattr(btdb_env, "V5_MASK_VERSION", "v5-mask-default"))
        else:
            mask_v = str(getattr(btdb_env, "V4_MASK_VERSION", "v4-mask-default"))
        return sim_h, mask_v
    except Exception:
        return "dry-run-sim-hash", f"dry-run-{arch_norm}-mask-version"


def _assert_no_baked_in_training_pool(paths: Sequence[Path], context: str) -> None:
    for p in paths:
        s = str(p).replace("\\", "/").lower()
        if "baked" in p.name.lower() or "baked_w" in s or "v4_bc_weighted_baked" in s:
            raise ValueError(
                f"Hard rule violation in {context}: held-out canary `baked_W` ({p}) "
                "is strictly benchmark-only and forbidden in training/sparring pools!"
            )


def _assert_dir_no_baked(pool_dir: Optional[Path], context: str) -> None:
    if pool_dir is None or not pool_dir.exists():
        return
    pts = list(pool_dir.glob("*.pt"))
    _assert_no_baked_in_training_pool(pts, context)


def _copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _stage_marker(log_dir: Path, stage: str) -> Path:
    return log_dir / "markers" / f".done_{stage}.json"


def _write_marker(log_dir: Path, stage: str, payload: Dict[str, Any]) -> None:
    m = _stage_marker(log_dir, stage)
    m.parent.mkdir(parents=True, exist_ok=True)
    tmp = m.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, m)


def _log(log_dir: Path, msg: str) -> None:
    line = f"[{_utc_now()}][NashPSRO] {msg}"
    print(line, flush=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / "orchestrator.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _build_main_train_cmd(
    py: str,
    *,
    arch: str,
    init_ckpt: str,
    league_dir: Path,
    payoff_json: Path,
    save_dir: Path,
    log_file: Path,
    run_name: str,
    updates: int,
    seed: int,
    num_envs: int,
    rollout_steps: int,
    gae_lambda: float,
    enable_reserve: bool,
    enable_multi_wait: bool,
    v4_sparring_dir: str,
    v4_league_frac: float,
    fork_archive: str,
    fork_prob: float,
    data_dir: str,
    map_path: str = "",
    map_paths: Optional[Sequence[str]] = None,
    mode: int = 23,
    actor_adam_eps: float = 1e-5,
    allow_hash_mismatch: bool = True,
    fork_include_bots: bool = False,
    rand_lock: bool = False,
    rand_lock_anneal_start: int = 0,
    rand_lock_anneal_end: int = -1,
    rand_lock_min_round: int = 14,
    rand_lock_max_round: int = 26,
    rand_lock_schedule: str = "cosine",
    league_frac: float = 0.60,
    pfsp_switch_every: int = 1,
    no_dual_selfplay: bool = False,
    type_explore_eps: float = 0.0,
    type_explore_eps_end: float = -1.0,
    type_explore_eps_anneal_start: int = 0,
    type_explore_eps_anneal_end: int = 0,
) -> List[str]:
    """
    Constructs pure-RL Best-Response main training CLI command:
      - `--mode 23` (or `--mode 27` for DfaReferenceBot-backed league sparring), `--shaping 0.0`, `--sim2real`, `--gamma 1.0`
      - aligned `--updates` with ZERO `--max-wall-seconds` cutoff
      - `--search-every 0` strictly for V5
    """
    eff_maps = [str(m) for m in map_paths] if map_paths else [str(map_path)]
    if arch == "v5":
        cmd = [
            py, "rl/train_v5.py",
            "--data-dir", data_dir,
            "--map-paths", *eff_maps,
            "--spatial-arch", "oracle_ptr",
            "--save-dir", str(save_dir),
            "--league-dir", str(league_dir),
            "--log-jsonl", str(save_dir / "train_metrics.jsonl"),
            "--log-file", str(log_file),
            "--run-name", run_name,
            "--num-envs", str(num_envs),
            "--rollout-steps", str(rollout_steps),
            "--updates", str(updates),
            "--minibatches", "8",
            "--ppo-epochs", "2",
            "--mode", str(int(mode)),
            "--sim2real",
            "--gamma", "1.0",
            "--gae-lambda", f"{gae_lambda:.6g}",
            "--shaping", "0.0",
            "--pfsp-mode", "nash",
            "--payoff-json", str(payoff_json),
            "--league-frac", f"{float(league_frac):.2f}",
            "--pfsp-switch-every", str(int(pfsp_switch_every)),
            "--search-every", "0",
            "--ent-coef", "0.0025",
            "--ent-coef-end", "0.0004",
            "--sub-ent-mult", "0.05",
            "--lr", "2.0e-4",
            "--lr-end", "2.5e-5",
            "--critic-lr", "5e-4",
            "--actor-adam-eps", f"{float(actor_adam_eps):g}",
            "--target-kl", "0.02",
            "--log-every", "10",
            "--save-every", "100",
            "--seed", str(seed),
        ]
        if allow_hash_mismatch:
            cmd.append("--allow-hash-mismatch")
        if init_ckpt:
            cmd.extend(["--init-ckpt", init_ckpt])
        if enable_reserve:
            cmd.append("--enable-reserve")
        else:
            cmd.append("--disable-reserve")
        if enable_multi_wait:
            cmd.extend(["--enable-multi-wait", "--rollout-cap-mult", "4.0"])
        else:
            cmd.append("--wait1-only")
        if v4_sparring_dir and v4_league_frac > 0.0:
            cmd.extend([
                "--v4-league-dir", v4_sparring_dir,
                "--v4-league-frac", f"{v4_league_frac:.4f}",
                "--v4-allow-hash-mismatch",
            ])
        if fork_archive and fork_prob > 0.0:
            cmd.extend(["--fork-archive", fork_archive, "--fork-prob", f"{fork_prob:.3f}", "--fork-burnin", "12"])
        if fork_include_bots:
            cmd.append("--fork-include-bots")
        if rand_lock:
            cmd.extend([
                "--rand-lock",
                "--rand-lock-anneal-start", str(int(rand_lock_anneal_start)),
                "--rand-lock-anneal-end", str(int(rand_lock_anneal_end)),
                "--rand-lock-min-round", str(int(rand_lock_min_round)),
                "--rand-lock-max-round", str(int(rand_lock_max_round)),
                "--rand-lock-schedule", str(rand_lock_schedule),
            ])
        if no_dual_selfplay:
            cmd.append("--no-dual-selfplay")
        if float(type_explore_eps) > 0.0 or float(type_explore_eps_end) > 0.0:
            cmd.extend(["--type-explore-eps", f"{float(type_explore_eps):.6g}"])
            if float(type_explore_eps_end) >= 0.0:
                cmd.extend(["--type-explore-eps-end", f"{float(type_explore_eps_end):.6g}"])
            if int(type_explore_eps_anneal_start) > 0:
                cmd.extend(["--type-explore-eps-anneal-start", str(int(type_explore_eps_anneal_start))])
            if int(type_explore_eps_anneal_end) > 0:
                cmd.extend(["--type-explore-eps-anneal-end", str(int(type_explore_eps_anneal_end))])
        return cmd

    # V4 spatial trainer
    cmd = [
        py, "rl/train_spatial.py",
        "--data-dir", data_dir,
        "--map-paths", *eff_maps,
        "--critic-arch", "separate_gru",
        "--vf-loss", "bce",
        "--sim2real",
        "--mode", str(int(mode)),
        "--league-dir", str(league_dir),
        "--league-frac", f"{float(league_frac):.2f}",
        "--pfsp-switch-every", str(int(pfsp_switch_every)),
        "--pfsp-ema-alpha", "0.02",
        "--num-envs", str(num_envs),
        "--rollout-steps", str(rollout_steps),
        "--gamma", "1.0",
        "--gae-lambda", f"{gae_lambda:.6g}",
        "--shaping", "0.0",
        "--no-async-ppo",
        "--ppo-epochs", "2",
        "--target-kl", "0.02",
        "--lr", "1.5e-4",
        "--lr-end", "2.0e-5",
        "--lr-schedule", "cosine",
        "--ent-coef", "0.0025",
        "--ent-coef-end", "0.0004",
        "--spatial-ent-coef", "0.00006",
        "--spatial-ent-coef-end", "0.00001",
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
    if allow_hash_mismatch:
        cmd.append("--allow-hash-mismatch")
    if init_ckpt:
        cmd.extend(["--init-ckpt", init_ckpt])
    if fork_archive and fork_prob > 0.0:
        cmd.extend(["--fork-archive", fork_archive, "--fork-prob", f"{fork_prob:.3f}", "--fork-burnin", "12"])
    return cmd


def _build_exploiter_train_cmd(
    py: str,
    *,
    arch: str,
    init_ckpt: str,
    target_league_dir: Path,
    payoff_json: Path,
    save_dir: Path,
    log_file: Path,
    run_name: str,
    updates: int,
    seed: int,
    num_envs: int,
    rollout_steps: int,
    gae_lambda: float,
    enable_reserve: bool,
    enable_multi_wait: bool,
    data_dir: str,
    map_path: str = "",
    map_paths: Optional[Sequence[str]] = None,
    actor_adam_eps: float = 1e-5,
    allow_hash_mismatch: bool = True,
) -> List[str]:
    """
    Constructs a fresh 85.2M-transition exploiter trained against the population Nash mixture.
    """
    eff_maps = [str(m) for m in map_paths] if map_paths else [str(map_path)]
    if arch == "v5":
        cmd = [
            py, "rl/train_v5.py",
            "--data-dir", data_dir,
            "--map-paths", *eff_maps,
            "--spatial-arch", "oracle_ptr",
            "--save-dir", str(save_dir),
            "--league-dir", str(target_league_dir),
            "--log-jsonl", str(save_dir / "train_metrics.jsonl"),
            "--log-file", str(log_file),
            "--run-name", run_name,
            "--num-envs", str(num_envs),
            "--rollout-steps", str(rollout_steps),
            "--updates", str(updates),
            "--minibatches", "8",
            "--ppo-epochs", "2",
            "--mode", "0",
            "--sim2real",
            "--gamma", "1.0",
            "--gae-lambda", f"{gae_lambda:.6g}",
            "--shaping", "0.0",
            "--pfsp-mode", "nash",
            "--payoff-json", str(payoff_json),
            "--league-frac", "1.0",
            "--pfsp-switch-every", "1",
            "--search-every", "0",
            "--ent-coef", "0.004",
            "--ent-coef-end", "0.0005",
            "--sub-ent-mult", "0.05",
            "--lr", "2.0e-4",
            "--lr-end", "3.0e-5",
            "--critic-lr", "5e-4",
            "--actor-adam-eps", f"{float(actor_adam_eps):g}",
            "--critic-warmup-updates", "15",
            "--target-kl", "0.02",
            "--log-every", "10",
            "--save-every", "100",
            "--seed", str(seed),
        ]
        if allow_hash_mismatch:
            cmd.append("--allow-hash-mismatch")
        if init_ckpt:
            cmd.extend(["--init-ckpt", init_ckpt])
        if enable_reserve:
            cmd.append("--enable-reserve")
        else:
            cmd.append("--disable-reserve")
        if enable_multi_wait:
            cmd.extend(["--enable-multi-wait", "--rollout-cap-mult", "4.0"])
        else:
            cmd.append("--wait1-only")
        return cmd

    cmd = [
        py, "rl/train_spatial.py",
        "--data-dir", data_dir,
        "--map-paths", *eff_maps,
        "--critic-arch", "separate_gru",
        "--vf-loss", "bce",
        "--sim2real",
        "--mode", "0",
        "--league-dir", str(target_league_dir),
        "--league-frac", "1.0",
        "--pfsp-uniform",
        "--pfsp-switch-every", "1",
        "--num-envs", str(num_envs),
        "--rollout-steps", str(rollout_steps),
        "--gamma", "1.0",
        "--gae-lambda", f"{gae_lambda:.6g}",
        "--shaping", "0.0",
        "--no-async-ppo",
        "--ppo-epochs", "2",
        "--target-kl", "0.02",
        "--lr", "2.0e-4",
        "--lr-end", "3.0e-5",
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
    if allow_hash_mismatch:
        cmd.append("--allow-hash-mismatch")
    if init_ckpt:
        cmd.extend(["--init-ckpt", init_ckpt])
    return cmd


def _build_pair_eval_cmd(
    py: str,
    *,
    arch: str,
    ckpt_a: Path,
    ckpt_b: Path,
    out_json: Path,
    out_md: Path,
    games: int,
    seed: int,
    data_dir: str,
    map_path: str,
    allow_hash_mismatch: bool = True,
) -> List[str]:
    script = "scripts/eval_v5_scoreboard.py" if arch == "v5" else "scripts/eval_spatial_scoreboard.py"
    cmd = [
        py, script,
        "--ckpts", str(ckpt_a), str(ckpt_b),
        "--games", str(games),
        "--h2h",
        "--skip-bots",
        "--sim2real",
        "--seed", str(seed),
        "--data-dir", data_dir,
        "--map-path", map_path,
        "--out-json", str(out_json),
        "--out-md", str(out_md),
    ]
    if allow_hash_mismatch:
        cmd.append("--allow-hash-mismatch")
    return cmd


def _build_dfa_ref_eval_cmd(
    py: str,
    *,
    ckpt: Path,
    out_json: Path,
    out_md: Path,
    games: int,
    seed: int,
    data_dir: str,
    map_path: str,
    allow_hash_mismatch: bool = True,
) -> List[str]:
    """Evaluates a single V5 neural checkpoint against native Rust DfaReferenceBot (mode=26)."""
    cmd = [
        py, "scripts/eval_v5_scoreboard.py",
        "--ckpts", str(ckpt),
        "--dfa-ref-only",
        "--games", str(games),
        "--sim2real",
        "--seed", str(seed),
        "--data-dir", data_dir,
        "--map-path", map_path,
        "--out-json", str(out_json),
        "--out-md", str(out_md),
    ]
    if allow_hash_mismatch:
        cmd.append("--allow-hash-mismatch")
    return cmd


def _run_subprocess_stage(
    log_dir: Path,
    stage: str,
    cmd: List[str],
    *,
    sim_hash: str,
    dry_run: bool,
    force: bool,
    recorded_cmds: List[Dict[str, Any]],
) -> bool:
    """Runs a command stage unless already completed via `.done_<stage>.json` marker."""
    marker = _stage_marker(log_dir, stage)
    recorded_cmds.append({"stage": stage, "cmd": cmd, "skipped": bool(marker.exists() and not force)})
    if marker.exists() and not force:
        _log(log_dir, f"[SKIP] {stage} (marker exists: {marker.name})")
        return False
    if dry_run:
        _log(log_dir, f"[DRY-RUN] {stage}: {' '.join(cmd)}")
        return True
    _log(log_dir, f"[START] {stage}: {' '.join(cmd)}")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Stage '{stage}' failed with exit code {proc.returncode} after {elapsed:.1f}s")
    _write_marker(
        log_dir,
        stage,
        {
            "stage": stage,
            "completed_utc": _utc_now(),
            "elapsed_s": round(elapsed, 2),
            "sim_hash": sim_hash,
            "cmd": cmd,
        },
    )
    _log(log_dir, f"[DONE] {stage} ({elapsed:.1f}s)")
    return True


def _sync_league_dir(league_dir: Path, population: Sequence[Dict[str, Any]], *, dry_run: bool) -> Dict[str, str]:
    """
    Synchronizes `league_dir` so it contains ONLY active neural population checkpoints
    named `<entry['name']>.pt`, guaranteeing 100% exact stem matching with
    `payoff_gen{g}.json` (fixed Rust bot anchors like `dfa_ref` are excluded from `.pt` sync).
    """
    neural_pop = [e for e in population if not is_fixed_bot_member(e)]
    _assert_no_baked_in_training_pool([Path(e["path"]) for e in neural_pop], "population_league_dir")
    paths_map: Dict[str, str] = {}
    if dry_run:
        for e in neural_pop:
            paths_map[e["name"]] = str(league_dir / f"{e['name']}.pt")
        return paths_map

    league_dir.mkdir(parents=True, exist_ok=True)
    expected_files = {f"{e['name']}.pt" for e in neural_pop}
    for stray in league_dir.glob("*.pt"):
        if stray.name not in expected_files:
            stray.unlink()
    for e in neural_pop:
        src = Path(e["path"])
        dst = league_dir / f"{e['name']}.pt"
        if not dst.exists() or sha256_file(dst) != e["sha256"]:
            _copy_atomic(src, dst)
        paths_map[e["name"]] = str(dst)
    return paths_map


def _extract_weight_array(weights_or_res: Any) -> np.ndarray:
    if hasattr(weights_or_res, "weights"):
        raw = weights_or_res.weights
    elif isinstance(weights_or_res, Mapping) and "weights" in weights_or_res:
        raw = weights_or_res["weights"]
    else:
        raw = weights_or_res
    return np.asarray(raw, dtype=np.float64).reshape(-1)


def select_primary_main(
    trained_mains: Sequence[Dict[str, Any]],
    population: Sequence[Dict[str, Any]],
    nash_post_main: Any,
    h2h_post_main: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Selects the strongest main trained in the current generation (`trained_mains`)
    using post-main meta-game weights, breaking ties by highest off-diagonal mean WR
    vs the post-main population (then deterministic name).
    Used for both `exp_g{g}_self` initialization and `g{g}_canary_baked_w`.
    """
    if not trained_mains:
        raise ValueError("Cannot select primary_main from empty trained_mains")
    k = len(population)
    weights = _extract_weight_array(nash_post_main)
    if weights.shape[0] != k:
        raise ValueError(f"nash_post_main weights length {weights.shape[0]} != population size {k}")
    M = np.asarray(h2h_post_main, dtype=np.float64)
    if M.shape != (k, k):
        raise ValueError(f"h2h_post_main shape {M.shape} != ({k}, {k})")

    name_to_idx = {str(e.get("name", "")): i for i, e in enumerate(population)}
    scored: List[Tuple[Tuple[float, float, str], Dict[str, Any], Dict[str, Any]]] = []
    for m in trained_mains:
        nm = str(m.get("name", ""))
        if nm not in name_to_idx:
            raise KeyError(f"trained_main '{nm}' not found in post-main population")
        idx = name_to_idx[nm]
        w_val = float(weights[idx])
        mean_wr = float((float(np.sum(M[idx])) - float(M[idx, idx])) / float(k - 1)) if k > 1 else 0.5
        key = (-round(w_val, 9), -round(mean_wr, 9), nm)
        info = {
            "index": int(idx),
            "name": nm,
            "path": str(m.get("path", "")),
            "generation": int(m.get("generation", 0)),
            "post_main_weight": round(w_val, 6),
            "mean_wr_vs_pool": round(mean_wr, 6),
        }
        scored.append((key, m, info))

    scored.sort(key=lambda t: t[0])
    _, best_main, best_info = scored[0]
    return best_main, best_info


def select_main_init_member(
    population: Sequence[Dict[str, Any]],
    nash_res: Any,
    h2h_matrix: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Selects the best checkpoint to initialize the next generation's main policies:
      1. Prefer members with `role == "main"` (if any exist in `population`);
         otherwise fall back to `role == "anchor"` (or `is_anchor=True`);
         otherwise fall back to the full `population`.
      2. Among the preferred candidates, select the member with:
         - highest Nash weight (ties within 1e-9 broken below),
         - highest off-diagonal mean WR vs the current pool (`h2h_matrix`),
         - newest `generation`,
         - lexicographically first `name` (deterministic tie-break).

    Note: The selected initializer is ONLY for warm-starting the main network
    weights; training still runs *against* the full Gen `g` Nash mixture.
    """
    k = len(population)
    if k == 0:
        raise ValueError("Cannot select main initializer from an empty population")

    weights = _extract_weight_array(nash_res)
    if weights.shape[0] != k:
        raise ValueError(f"nash weights length {weights.shape[0]} != population size {k}")

    M = np.asarray(h2h_matrix, dtype=np.float64)
    if M.shape != (k, k):
        raise ValueError(f"h2h_matrix shape {M.shape} != ({k}, {k})")

    neural_indices = [i for i, e in enumerate(population) if not is_fixed_bot_member(e)]
    if not neural_indices:
        raise ValueError("Cannot select main initializer: population contains no neural checkpoints")

    main_indices = [i for i in neural_indices if str(population[i].get("role", "")).strip().lower() == "main"]
    if main_indices:
        cand_indices = main_indices
        cand_pool_tag = "main"
    else:
        anchor_indices = [
            i
            for i in neural_indices
            if str(population[i].get("role", "")).strip().lower() == "anchor" or bool(population[i].get("is_anchor", False))
        ]
        if anchor_indices:
            cand_indices = anchor_indices
            cand_pool_tag = "anchor"
        else:
            cand_indices = neural_indices
            cand_pool_tag = "all"

    mean_wrs: Dict[int, float] = {}
    for i in cand_indices:
        if k > 1:
            mean_wrs[i] = float((float(np.sum(M[i])) - float(M[i, i])) / float(k - 1))
        else:
            mean_wrs[i] = 0.5

    def _rank_key(idx: int) -> Tuple[float, float, int, str]:
        entry = population[idx]
        w_val = round(float(weights[idx]), 9)
        wr_val = round(float(mean_wrs[idx]), 9)
        gen_val = int(entry.get("generation", 0))
        name_val = str(entry.get("name", ""))
        return (-w_val, -wr_val, -gen_val, name_val)

    best_idx = min(cand_indices, key=_rank_key)
    chosen = population[best_idx]
    info: Dict[str, Any] = {
        "index": int(best_idx),
        "name": str(chosen.get("name", "")),
        "path": str(chosen.get("path", "")),
        "role": str(chosen.get("role", "member")),
        "generation": int(chosen.get("generation", 0)),
        "nash_weight": round(float(weights[best_idx]), 6),
        "mean_wr_vs_pool": round(float(mean_wrs[best_idx]), 6),
        "candidate_pool": cand_pool_tag,
        "num_candidates": len(cand_indices),
    }
    return chosen, info


def select_seed_init_members(
    population: Sequence[Dict[str, Any]],
    nash_res: Any,
    h2h_matrix: Any,
    num_seeds: int,
    *,
    distinct_seed_inits: bool = False,
    deploy_minimax: Optional[Mapping[str, Any]] = None,
    min_non_brittle_mean_wr: float = 0.50,
    min_non_brittle_worst_wr: float = 0.25,
) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """
    Selects initializer checkpoints for each main training seed:
      - STRICTLY FORBIDS initializing `role == "main"` seeds from `role.startswith("exploiter")`
        (whenever any non-exploiter neural member exists) so brittle `--mode 0` exploiters
        never contaminate main seeds' late-game / OOD generalization basins.
      - When `deploy_minimax` is supplied, ranks vetted non-exploiter members by
        `deploy_minimax["weights"]` (else `nash_res`), breaking ties by highest mean WR
        vs pool -> newest generation -> deterministic name.
      - When `distinct_seed_inits=False` (default): every seed uses `select_main_init_member`.
      - When `distinct_seed_inits=True`: picks top-K distinct vetted non-exploiter members
        (`role == "main"` first, falling back to non-bot anchors; never exploiters).
    """
    _ = (min_non_brittle_mean_wr, min_non_brittle_worst_wr)
    n_s = max(1, int(num_seeds))
    rank_source = deploy_minimax if (deploy_minimax is not None and "weights" in deploy_minimax) else nash_res
    s1_member, s1_info = select_main_init_member(population, rank_source, h2h_matrix)
    if not distinct_seed_inits or n_s == 1 or len(population) <= 1:
        return [(s1_member, dict(s1_info)) for _ in range(n_s)]

    k = len(population)
    weights = _extract_weight_array(rank_source)
    M = np.asarray(h2h_matrix, dtype=np.float64)

    mean_wrs: Dict[int, float] = {}
    min_wrs: Dict[int, float] = {}
    for i in range(k):
        off = [float(M[i, j]) for j in range(k) if j != i]
        mean_wrs[i] = float(np.mean(off)) if off else 0.5
        min_wrs[i] = float(np.min(off)) if off else 0.5

    def _rank_key(idx: int) -> Tuple[float, float, int, str]:
        entry = population[idx]
        return (
            -round(float(weights[idx]), 9),
            -round(float(mean_wrs[idx]), 9),
            -int(entry.get("generation", 0)),
            str(entry.get("name", "")),
        )

    chosen_list: List[Tuple[Dict[str, Any], Dict[str, Any]]] = [(s1_member, dict(s1_info))]
    used_indices = {int(s1_info["index"])}

    for _ in range(1, n_s):
        # Strictly exclude fixed bots AND all role.startswith("exploiter") members!
        remaining = [
            i
            for i in range(k)
            if i not in used_indices
            and (not is_fixed_bot_member(population[i]))
            and (not str(population[i].get("role", "")).strip().lower().startswith("exploiter"))
        ]
        if not remaining:
            chosen_list.append((s1_member, dict(s1_info)))
            continue

        mains_rem = [
            i for i in remaining if str(population[i].get("role", "")).strip().lower() == "main"
        ]
        if mains_rem:
            cand_pool = mains_rem
            pool_tag = "main"
        else:
            anchors_rem = [
                i
                for i in remaining
                if str(population[i].get("role", "")).strip().lower() == "anchor"
                or bool(population[i].get("is_anchor", False))
            ]
            if anchors_rem:
                cand_pool = anchors_rem
                pool_tag = "anchor_fallback"
            else:
                cand_pool = remaining
                pool_tag = "non_exploiter_fallback"

        best_i = min(cand_pool, key=_rank_key)
        used_indices.add(best_i)
        ch = population[best_i]
        ch_info: Dict[str, Any] = {
            "index": int(best_i),
            "name": str(ch.get("name", "")),
            "path": str(ch.get("path", "")),
            "role": str(ch.get("role", "member")),
            "generation": int(ch.get("generation", 0)),
            "nash_weight": round(float(weights[best_i]), 6),
            "mean_wr_vs_pool": round(float(mean_wrs[best_i]), 6),
            "min_wr_vs_pool": round(float(min_wrs[best_i]), 6),
            "candidate_pool": pool_tag,
            "num_candidates": len(cand_pool),
        }
        chosen_list.append((ch, ch_info))

    return chosen_list


def _select_cross_basin_init(
    population: Sequence[Dict[str, Any]],
    nash_weights: np.ndarray,
    exclude_name: str,
    current_gen: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Selects a distinct cross-basin initializer strictly from an earlier generation
    (`m.generation < current_gen`) so `exp_g{g}_cross` NEVER initializes from the
    current generation's twin seed (e.g., `g4_s2` when `current_gen == 4`).
    Falls back to any non-primary-main anchor/earlier member only if no member
    satisfies `generation < current_gen`.
    """
    if current_gen is None:
        excl_gens = [int(e.get("generation", 0)) for e in population if e.get("name") == exclude_name]
        eff_gen = excl_gens[0] if excl_gens else max((int(e.get("generation", 0)) for e in population), default=0)
    else:
        eff_gen = int(current_gen)

    w_list = np.asarray(nash_weights, dtype=np.float64).reshape(-1).tolist()
    earlier_cands = [
        (float(w), i, e)
        for i, (e, w) in enumerate(zip(population, w_list))
        if (not is_fixed_bot_member(e)) and e["name"] != exclude_name and int(e.get("generation", 0)) < eff_gen
    ]
    if earlier_cands:
        earlier_cands.sort(
            key=lambda t: (t[0], bool(t[2].get("is_anchor", False)), -int(t[2].get("generation", 0))),
            reverse=True,
        )
        return earlier_cands[0][2]

    # Fallback when all members share generation <= eff_gen (e.g., all gen-0 anchors)
    anchor_cands = [
        (float(w), i, e)
        for i, (e, w) in enumerate(zip(population, w_list))
        if (not is_fixed_bot_member(e))
        and e["name"] != exclude_name
        and (bool(e.get("is_anchor", False)) or str(e.get("role", "")).strip().lower() == "anchor")
    ]
    if anchor_cands:
        anchor_cands.sort(
            key=lambda t: (t[0], -int(t[2].get("generation", 0))),
            reverse=True,
        )
        return anchor_cands[0][2]

    any_cands = [
        (float(w), i, e)
        for i, (e, w) in enumerate(zip(population, w_list))
        if (not is_fixed_bot_member(e)) and e["name"] != exclude_name
    ]
    if any_cands:
        any_cands.sort(
            key=lambda t: (t[0], -int(t[2].get("generation", 0))),
            reverse=True,
        )
        return any_cands[0][2]
    neural_any = [e for e in population if not is_fixed_bot_member(e)]
    return neural_any[0] if neural_any else population[0]


def _render_scorecard_md(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Nash-Weighted Population PSRO Scorecard")
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** `{report['timestamp_utc']}`")
    lines.append(f"- **Arch:** `{report['config']['arch']}` | **Dry-Run:** `{report['config']['dry_run']}`")
    lines.append(f"- **sim_hash:** `{report['env']['sim_hash']}` | **mask_version:** `{report['env']['mask_version']}`")
    lines.append(
        f"- **Training Config:** `generations={report['config']['generations']}`, "
        f"`updates_per_gen={report['config']['updates_per_gen']}`, "
        f"`seeds={report['config']['seeds']}`, `rollout_steps={report['config']['rollout_steps']}`, "
        f"`gae_lambda={report['config']['gae_lambda']}`, `search_every=0` (strict), "
        f"`enable_reserve={report['config']['enable_reserve']}`, `enable_multi_wait={report['config']['enable_multi_wait']}`"
    )
    lines.append(
        f"- **Held-Out Canary (`baked_W`):** `{report['config']['baked_w_ckpt']}` (strictly benchmark-only, NEVER in training pools)"
    )
    lines.append("")

    for g_rec in report["generations"]:
        g = g_rec["generation"]
        lines.append(f"## Generation {g}")
        lines.append("")
        lines.append(
            f"- **Payoff Cache:** `{g_rec['cache_hits']} hits / {g_rec['cache_misses']} misses` | "
            f"**Nash Solver:** `{g_rec['nash']['solver']}` | "
            f"**Exploitability:** `{g_rec['nash']['exploitability']:.6f}` | "
            f"**Exported:** `{g_rec['payoff_json']}`"
        )
        lines.append("")
        lines.append("| Strategy | Role | Gen | Nash Weight | EV vs Nash |")
        lines.append("|---|---|---:|---:|---:|")
        for m in g_rec["population_start"]:
            nm = m["name"]
            w = float(g_rec["nash"]["weights"].get(nm, 0.0))
            ev = float(g_rec["nash"]["ev_vs_nash"].get(nm, 0.5))
            lines.append(f"| `{nm}` | {m.get('role', 'member')} | {m.get('generation', 0)} | {100.0 * w:.2f}% | {100.0 * ev:.2f}% |")
        lines.append("")

        if g_rec["exploiters"]:
            gate_pct = 100.0 * float(report.get("config", {}).get("gate_exploitability", GATE_EXPLOITABILITY))
            stretch_pct = 100.0 * float(report.get("config", {}).get("stretch_exploitability", STRETCH_EXPLOITABILITY))
            admit_pct = 100.0 * float(report.get("config", {}).get("admit_exploiter_threshold", ADMIT_EXPLOITER_THRESHOLD))
            lines.append("### Fresh 85.2M Exploiters vs Population Nash Mixture")
            lines.append("")
            lines.append(
                f"| Exploiter | Init Basin | Mix WR% | 95% CI | Worst Member WR% | upd_to_90% | "
                f"Gate (<={gate_pct:g}%) | Stretch (<={stretch_pct:g}%) | Admitted (>{admit_pct:g}%) |"
            )
            lines.append("|---|---|---:|---|---:|---:|:---:|:---:|:---:|")
            for ex in g_rec["exploiters"]:
                ev_m = ex["mixture_eval"]
                hyg = ex["hygiene"]
                ci_str = (
                    f"[{ev_m['ci_lo_pct']:.1f}%, {ev_m['ci_hi_pct']:.1f}%]"
                    if ev_m.get("ci_lo_pct") is not None
                    else "n/a"
                )
                lines.append(
                    f"| `{ex['name']}` | `{ex['init_from']}` | {ev_m['mixture_wr_pct']:.2f}% | {ci_str} | "
                    f"{ev_m['worst_member_wr_pct']:.2f}% (`{ev_m['worst_member']}`) | "
                    f"{hyg['upd_to_90_pct']} | {ev_m['passes_gate']} | {ev_m['passes_stretch']} | {ex['admitted']} |"
                )
            lines.append("")

        if g_rec["pruned"]:
            lines.append(f"- **Pruned (max_size={report['config']['max_pop_size']}):** `{[p['name'] for p in g_rec['pruned']]}`")
            lines.append("")

    lines.append("## Final Population")
    lines.append("")
    lines.append("| Strategy | Role | Anchor | Gen |")
    lines.append("|---|---|:---:|---:|")
    for e in report["final_population"]:
        lines.append(f"| `{e['name']}` | {e.get('role', 'member')} | {bool(e.get('is_anchor', False))} | {e.get('generation', 0)} |")
    lines.append("")
    return "\n".join(lines)


def _init_population(args: argparse.Namespace) -> List[Dict[str, Any]]:
    pop: List[Dict[str, Any]] = []
    if args.seed_pool_dir and Path(args.seed_pool_dir).exists():
        pool_dir = Path(args.seed_pool_dir)
        _assert_dir_no_baked(pool_dir, "--seed-pool-dir")
        manifest: Dict[str, Any] = {}
        manifest_path = pool_dir / "seed_manifest.json"
        if manifest_path.exists():
            raw_m = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(raw_m, Mapping):
                manifest = dict(raw_m.get("members", raw_m))
        for fp in sorted(pool_dir.glob("*.pt")):
            meta_ov = manifest.get(fp.stem, {})
            if not isinstance(meta_ov, Mapping):
                meta_ov = {}
            role = str(meta_ov.get("role", "anchor")).strip()
            is_anchor = bool(meta_ov.get("is_anchor", role.lower() == "anchor"))
            gen_val = int(meta_ov.get("generation", 0))
            pop.append(
                {
                    "name": fp.stem,
                    "path": str(fp),
                    "sha256": sha256_file(fp),
                    "generation": gen_val,
                    "is_anchor": is_anchor,
                    "role": role,
                }
            )
    if args.init_ckpt:
        ic = Path(args.init_ckpt)
        _assert_no_baked_in_training_pool([ic], "--init-ckpt")
        if ic.exists():
            nm = ic.parent.name if ic.stem in ("latest", "spatial_latest") else ic.stem
            ic_sha = sha256_file(ic)
            if all(e["name"] != nm and e["sha256"] != ic_sha for e in pop):
                pop.append(
                    {
                        "name": nm,
                        "path": str(ic),
                        "sha256": ic_sha,
                        "generation": 0,
                        "is_anchor": True,
                        "role": "anchor",
                    }
                )
    if not pop:
        if not args.dry_run:
            raise ValueError(
                "No seed checkpoints found. Supply --seed-pool-dir and/or --init-ckpt (or use --dry-run)."
            )
        # Deterministic synthetic anchors for dry-run CLI & JSON verification
        for idx, nm in enumerate(("anchor_macro", "anchor_rush", "anchor_eco")):
            pop.append(
                {
                    "name": nm,
                    "path": str(Path(args.work_dir) / "seed_anchors" / f"{nm}.pt"),
                    "sha256": f"dryrun_sha_{nm}_{idx:02d}",
                    "generation": 0,
                    "is_anchor": True,
                    "role": "anchor",
                }
            )
    return pop


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Priority #2: Nash-Weighted Population PSRO Outer-Loop Orchestrator")
    p.add_argument("--arch", choices=("v5", "v4"), default="v5")
    p.add_argument("--generations", type=int, default=4)
    p.add_argument("--updates-per-gen", type=int, default=1000)
    p.add_argument("--exploiter-updates", type=int, default=EXPLOITER_DEFAULT_UPDATES)
    p.add_argument("--seeds", nargs="+", type=int, default=[701, 702], help=">= 2 training seeds per generation")
    p.add_argument("--allow-single-seed", action="store_true", help="Explicitly permit len(--seeds) == 1")
    p.add_argument("--enable-reserve", action="store_true", help="Enable V5 Reserve actions 18..23")
    p.add_argument("--enable-multi-wait", action="store_true", help="Enable V5 Wait4/Wait12 Semi-MDP waits")
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--gae-lambda", type=float, default=0.998)
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--v4-sparring-dir", default="", help="Optional frozen V4 sparring directory (ZERO baked_W!)")
    p.add_argument("--v4-league-frac", type=float, default=0.25)
    p.add_argument("--search-every", type=int, default=0, help="MUST be 0 (strictly enforced)")
    p.add_argument("--init-ckpt", default="")
    p.add_argument("--seed-pool-dir", default="")
    p.add_argument("--fork-archive", default="")
    p.add_argument("--fork-prob", type=float, default=0.25)
    p.add_argument(
        "--fork-include-bots",
        action="store_true",
        help="Pass --fork-include-bots to V5 main trainers so bot-mode slots (e.g. DfaRef) participate in late-game forks",
    )
    p.add_argument("--baked-w-ckpt", default="checkpoints_step0/v4_bc_weighted_baked.pt", help="Held-out benchmark-only canary")
    p.add_argument("--eval-games", type=int, default=400)
    p.add_argument("--eval-seed-start", type=int, default=110001)
    p.add_argument("--max-pop-size", type=int, default=12)
    p.add_argument("--min-nash-weight", type=float, default=0.01)
    p.add_argument(
        "--unpin-dead-anchors",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Allow pruning non-dfa_ref Gen-0 anchors with nash_weight < 0.001 and mean_wr_vs_latest_gen < 0.35 when population > max_pop_size (default: True)",
    )
    p.add_argument(
        "--attack-deploy-minimax",
        "--deploy-minimax-attack",
        dest="attack_deploy_minimax",
        action="store_true",
        help="When deploy_minimax.eff_support >= 1.8, Step 3 exploiters attack deploy_minimax directly",
    )
    p.add_argument(
        "--deploy-minimax-min-eff-support",
        type=float,
        default=1.8,
        help="Minimum deploy_minimax eff_support required to switch Step 3 exploiters to deploy_minimax (default: 1.8)",
    )
    p.add_argument("--data-dir", default="data")
    p.add_argument("--map-path", default="data/maps/offside.toml")
    p.add_argument(
        "--map-paths",
        nargs="+",
        default=None,
        help="Optional multi-map training pool passed to train_v5.py --map-paths (overrides --map-path; evals default to map_paths[0])",
    )
    p.add_argument(
        "--eval-map-paths",
        nargs="+",
        default=None,
        help="Optional map path(s) for H2H matrix & canary evals (default: [map_paths[0]])",
    )
    p.add_argument(
        "--dfa-ref-anchor",
        action="store_true",
        help="Include native Rust DfaReferenceBot (name='dfa_ref', role='fixed_bot_anchor') in PSRO population with dual-view equilibria",
    )
    p.add_argument("--mode", type=int, default=23, help="Main training opponent mode passthrough (default: 23; 27 for DfaReferenceBot-backed league)")
    p.add_argument("--actor-adam-eps", type=float, default=1e-5, help="Optional --actor-adam-eps passthrough to V5 trainers (default: 1e-5)")
    p.add_argument("--work-dir", default="checkpoints_nash_psro")
    p.add_argument("--log-dir", default="logs/nash_psro")
    p.add_argument(
        "--no-allow-hash-mismatch",
        action="store_true",
        help="Strict sim_hash check (by default --allow-hash-mismatch is passed so legacy 1030/994-dim seed checkpoints evaluate cleanly)",
    )
    p.add_argument("--rand-lock", action="store_true", help="Enable optional RandLock U[14..26] (+Blimps) curriculum on V5 main trainers")
    p.add_argument("--rand-lock-anneal-start", type=int, default=0)
    p.add_argument("--rand-lock-anneal-end", type=int, default=-1)
    p.add_argument("--rand-lock-min-round", type=int, default=14)
    p.add_argument("--rand-lock-max-round", type=int, default=26)
    p.add_argument("--rand-lock-schedule", choices=("cosine", "linear"), default="cosine")
    p.add_argument(
        "--meta-solver",
        choices=("nash", "qre"),
        default="nash",
        help="Population meta-game solver for training & exploiter targeting (default: nash; qre logs exact LP in meta.exact_nash_lp)",
    )
    p.add_argument("--qre-tau", type=float, default=0.05, help="QRE temperature tau when --meta-solver qre (default: 0.05)")
    p.add_argument("--league-frac", type=float, default=0.60, help="Fraction of main training envs vs population league (default: 0.60)")
    p.add_argument("--pfsp-switch-every", type=int, default=1, help="PFSP opponent rotation interval in updates passed to main trainers (default: 1)")
    p.add_argument("--no-dual-selfplay", action="store_true", help="Pass --no-dual-selfplay to V5 main trainers")
    p.add_argument(
        "--distinct-seed-inits",
        action="store_true",
        help="Initialize s1..sK from top-K distinct vetted non-exploiter members (mains first, anchors fallback; forbids exploiters)",
    )
    p.add_argument("--type-explore-eps", type=float, default=0.0, help="Optional pure-RL --type-explore-eps passthrough to V5 main trainers")
    p.add_argument("--type-explore-eps-end", type=float, default=-1.0)
    p.add_argument("--type-explore-eps-anneal-start", type=int, default=0)
    p.add_argument("--type-explore-eps-anneal-end", type=int, default=0)
    p.add_argument(
        "--gate-exploitability",
        type=float,
        default=GATE_EXPLOITABILITY,
        help=f"Exploiter mixture WR release gate threshold in [0, 1] (default: {GATE_EXPLOITABILITY})",
    )
    p.add_argument("--dry-run", action="store_true", help="Verify full CLI generation, cache, Nash solve & JSON wiring on CPU")
    p.add_argument("--force", action="store_true", help="Ignore existing .done_ markers")
    return p.parse_args(argv)


def run_orchestrator(args: argparse.Namespace) -> Dict[str, Any]:
    # Strict hard-rule validation
    if int(args.search_every) != 0:
        raise ValueError(
            f"Hard rule violation: --search-every must be 0 in Nash PSRO orchestrator (got {args.search_every})."
        )
    if len(args.seeds) < 2 and not args.allow_single_seed:
        raise ValueError(
            f"Multi-seed protocol requires >= 2 --seeds (got {args.seeds}); pass --allow-single-seed to override."
        )
    if args.v4_sparring_dir:
        sp_path = Path(args.v4_sparring_dir)
        _assert_no_baked_in_training_pool([sp_path], "--v4-sparring-dir")
        _assert_dir_no_baked(sp_path, "--v4-sparring-dir")
    use_dfa_ref_anchor = bool(getattr(args, "dfa_ref_anchor", False))
    if use_dfa_ref_anchor and args.arch != "v5":
        raise ValueError("--dfa-ref-anchor requires --arch v5")

    py = sys.executable
    work_dir = Path(args.work_dir)
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    train_map_paths = [str(m) for m in args.map_paths] if getattr(args, "map_paths", None) else [str(args.map_path)]
    eval_map_paths = [str(m) for m in args.eval_map_paths] if getattr(args, "eval_map_paths", None) else [train_map_paths[0]]
    eval_map_path_str = ",".join(eval_map_paths)
    train_mode = int(getattr(args, "mode", 23))
    actor_adam_eps = float(getattr(args, "actor_adam_eps", 1e-5))
    gate_exploitability = float(getattr(args, "gate_exploitability", GATE_EXPLOITABILITY))
    sim_hash, mask_version = _get_sim_provenance(args.data_dir, eval_map_paths, arch=args.arch)
    allow_hash_mismatch = not bool(getattr(args, "no_allow_hash_mismatch", False))

    if args.arch == "v4":
        _log(
            log_dir,
            "[WARN] --arch v4: rl/train_spatial.py does not directly consume --payoff-json Nash weights "
            "(mains use EMA PFSP, exploiters use --pfsp-uniform); use --arch v5 for exact --pfsp-mode nash.",
        )

    cache = PayoffMatrixCache(log_dir / "payoff_matrix.json")
    population = _init_population(args)
    if use_dfa_ref_anchor and all(e["name"] != DFA_REF_MEMBER_NAME for e in population):
        population.append(make_dfa_ref_entry(sim_hash))
    recorded_cmds: List[Dict[str, Any]] = []
    gen_reports: List[Dict[str, Any]] = []

    eval_n_seeds = max(1, int(args.eval_games) // 2)
    seed_start = int(args.eval_seed_start)
    seed_end = seed_start + eval_n_seeds - 1

    # Exploiter N/T scaling to hit 85.2M transitions cleanly (N * T == 131,072 => 650 upd == 85.2M)
    exp_rollout_steps = int(args.rollout_steps)
    exp_num_envs = max(64, int(round(131_072 / max(exp_rollout_steps, 1))))

    dry_rng = np.random.default_rng(202604)

    def _eval_and_solve_population(
        pop_list: Sequence[Dict[str, Any]],
        *,
        g_num: int,
        phase_tag: str,
        league_dir_out: Path,
        payoff_json_out: Path,
        boot_seed_offset: int,
        neural_payoff_json_out: Optional[Path] = None,
        deploy_minimax_payoff_json_out: Optional[Path] = None,
    ) -> Tuple[Any, np.ndarray, int, int, List[str], Dict[str, Any]]:
        shas = [e["sha256"] for e in pop_list]
        names = [e["name"] for e in pop_list]
        missing = cache.missing_pairs(shas, sim_hash, mask_version, args.eval_games, seed_start, seed_end)
        tot_pairs = len(pop_list) * (len(pop_list) - 1) // 2
        hits = tot_pairs - len(missing)

        for i, j in missing:
            bot_i = is_fixed_bot_member(pop_list[i])
            bot_j = is_fixed_bot_member(pop_list[j])
            if bot_i and bot_j:
                cache.put_symmetric_pair(
                    shas[i], shas[j], sim_hash, mask_version, args.eval_games, seed_start, seed_end,
                    {"w": args.eval_games // 2, "d": 0, "l": args.eval_games - args.eval_games // 2, "avg_r": 20.0, "r20_pct": 50.0, "upg_farm_p1": 0.0, "net_max_20": 0.0},
                )
                continue
            if bot_i or bot_j:
                n_idx, b_idx = (j, i) if bot_i else (i, j)
                pair_stage = f"g{g_num}_{phase_tag}_eval_{names[n_idx]}_vs_{names[b_idx]}"
                pair_json = log_dir / "pair_evals" / f"{pair_stage}.json"
                pair_md = log_dir / "pair_evals" / f"{pair_stage}.md"
                cmd_eval = _build_dfa_ref_eval_cmd(
                    py,
                    ckpt=Path(pop_list[n_idx]["path"]),
                    out_json=pair_json,
                    out_md=pair_md,
                    games=args.eval_games,
                    seed=seed_start + boot_seed_offset + n_idx * 1009 + b_idx * 37,
                    data_dir=args.data_dir,
                    map_path=eval_map_path_str,
                    allow_hash_mismatch=allow_hash_mismatch,
                )
                _run_subprocess_stage(
                    log_dir, pair_stage, cmd_eval, sim_hash=sim_hash, dry_run=args.dry_run, force=args.force, recorded_cmds=recorded_cmds
                )
                if args.dry_run:
                    base = max(0.15, min(0.55, 0.34 + 0.08 * np.sin((n_idx + 1) * 1.3 + 0.25 * g_num)))
                    w = int(round(base * args.eval_games))
                    d = 0
                    l = int(args.eval_games) - w
                    cache.put_symmetric_pair(
                        shas[n_idx], shas[b_idx], sim_hash, mask_version, args.eval_games, seed_start, seed_end,
                        {"w": w, "d": d, "l": l, "avg_r": 16.0, "r20_pct": 25.0, "upg_farm_p1": 0.5, "net_max_20": 0.1},
                    )
                else:
                    res_j = json.loads(pair_json.read_text(encoding="utf-8"))
                    ck_list = res_j.get("checkpoints") or []
                    bot_cell = ((ck_list[0].get("bots") or {}).get("DfaReferenceBot")) if ck_list else None
                    if not bot_cell:
                        raise RuntimeError(f"Expected DfaReferenceBot result in {pair_json}")
                    cache.put_symmetric_pair(
                        shas[n_idx], shas[b_idx], sim_hash, mask_version, args.eval_games, seed_start, seed_end,
                        {
                            "w": int(bot_cell["wins"]),
                            "d": int(bot_cell["draws"]),
                            "l": int(bot_cell["losses"]),
                            "score": float(bot_cell["wr_pct"]) / 100.0,
                            "ci_lo": float(bot_cell.get("paired_ci_lo_pct", bot_cell["ci_lo_pct"])) / 100.0,
                            "ci_hi": float(bot_cell.get("paired_ci_hi_pct", bot_cell["ci_hi_pct"])) / 100.0,
                            "avg_r": float(bot_cell.get("avg_round", 0.0)),
                            "r20_pct": float(bot_cell.get("r20_pct", bot_cell.get("r18_pct", 0.0))),
                            "upg_farm_p1": float(bot_cell.get("upg_farm_p1", 0.0)),
                            "net_max_20": float(bot_cell.get("net_max_20", 0.0)),
                        },
                    )
                continue

            pair_stage = f"g{g_num}_{phase_tag}_eval_{names[i]}_vs_{names[j]}"
            pair_json = log_dir / "pair_evals" / f"{pair_stage}.json"
            pair_md = log_dir / "pair_evals" / f"{pair_stage}.md"
            cmd_eval = _build_pair_eval_cmd(
                py,
                arch=args.arch,
                ckpt_a=Path(pop_list[i]["path"]),
                ckpt_b=Path(pop_list[j]["path"]),
                out_json=pair_json,
                out_md=pair_md,
                games=args.eval_games,
                seed=seed_start + boot_seed_offset + i * 1009 + j * 37,
                data_dir=args.data_dir,
                map_path=eval_map_path_str,
                allow_hash_mismatch=allow_hash_mismatch,
            )
            _run_subprocess_stage(
                log_dir, pair_stage, cmd_eval, sim_hash=sim_hash, dry_run=args.dry_run, force=args.force, recorded_cmds=recorded_cmds
            )
            if args.dry_run:
                base = 0.5 + 0.22 * np.sin((i + 1) * 1.7 - (j + 1) * 1.1 + 0.13 * g_num)
                w = int(round(base * args.eval_games))
                d = 0
                l = int(args.eval_games) - w
                cache.put_symmetric_pair(
                    shas[i], shas[j], sim_hash, mask_version, args.eval_games, seed_start, seed_end,
                    {"w": w, "d": d, "l": l, "avg_r": 18.5, "r20_pct": 42.0, "upg_farm_p1": 12.0, "net_max_20": 4.2},
                )
            else:
                res_j = json.loads(pair_json.read_text(encoding="utf-8"))
                pairs_arr = (res_j.get("h2h") or {}).get("pairs") or []
                if not pairs_arr:
                    raise RuntimeError(f"Expected H2H pair result in {pair_json}")
                cell = pairs_arr[0]
                rec_ij: Dict[str, Any] = {
                    "w": int(cell["a_wins"]),
                    "d": int(cell["draws"]),
                    "l": int(cell["b_wins"]),
                    "score": float(cell["wr_pct"]) / 100.0,
                    "ci_lo": float(cell.get("paired_ci_lo_pct", cell["ci_lo_pct"])) / 100.0,
                    "ci_hi": float(cell.get("paired_ci_hi_pct", cell["ci_hi_pct"])) / 100.0,
                    "avg_r": float(cell.get("avg_round", 0.0)),
                    "r20_pct": float(cell.get("r20_pct", cell.get("r18_pct", 0.0))),
                    "upg_farm_p1": float(cell.get("upg_farm_p1", 0.0)),
                    "net_max_20": float(cell.get("net_max_20", 0.0)),
                }
                if cell.get("pair_scores") is not None:
                    rec_ij["seed_scores"] = list(cell["pair_scores"])
                for sk_k in ("a_as_p0_wr_pct", "a_as_p1_wr_pct", "seat_skew_pp", "seat_skew_z"):
                    if cell.get(sk_k) is not None:
                        rec_ij[sk_k] = float(cell[sk_k])
                cache.put_symmetric_pair(
                    shas[i], shas[j], sim_hash, mask_version, args.eval_games, seed_start, seed_end,
                    rec_ij,
                )
        cache.save()

        M_mat, pair_wdl, pair_seeds = cache.build_matrix(
            shas, sim_hash, mask_version, args.eval_games, seed_start, seed_end
        )
        full_cells = cache.build_cells_map(
            shas, sim_hash, mask_version, args.eval_games, seed_start, seed_end
        )
        meta_solver_mode = str(getattr(args, "meta_solver", "nash")).strip().lower()
        qre_tau_val = float(getattr(args, "qre_tau", 0.05))
        dual = solve_dual_view_equilibrium(
            pop_list,
            M_mat,
            meta_solver=meta_solver_mode,
            qre_tau=qre_tau_val,
            n_boot=200 if args.dry_run else 1000,
            seed=seed_start + g_num + boot_seed_offset,
            pair_wdl=pair_wdl,
            pair_seed_scores=pair_seeds if pair_seeds else None,
        )
        meta_sol = dual["train_meta"]
        exact_nash_sol = dual["exact_nash_lp"]
        exact_lp_dict = exact_nash_sol.to_dict(names) if meta_solver_mode == "qre" else None
        neural_only_qre_dict = (
            dual["deploy_qre"].to_dict(dual["deploy_qre_names"])
            if dual["has_fixed_bot"]
            else None
        )

        # Asymmetric Restricted-Support Minimax Deploy:
        #   eligible = vetted generalist mains (fallback to non-exploiter neural anchors pre-Gen-1)
        #   attackers = ALL neural policies (including all unrestricted --mode 0 exploiters)
        neural_indices = list(dual["neural_indices"])
        main_neural_indices = [
            i for i in neural_indices if str(pop_list[i].get("role", "")).strip().lower() == "main"
        ]
        non_exp_neural_indices = [
            i
            for i in neural_indices
            if not str(pop_list[i].get("role", "")).strip().lower().startswith("exploiter")
        ]
        eligible_dm_indices = (
            main_neural_indices
            if main_neural_indices
            else (non_exp_neural_indices if non_exp_neural_indices else neural_indices)
        )
        dm_full: Optional[Dict[str, Any]] = None
        if eligible_dm_indices and neural_indices:
            dm_full = solve_restricted_minimax_deploy(
                M_mat,
                eligible_indices=eligible_dm_indices,
                attacker_indices=neural_indices,
                names=names,
            )
        dual["deploy_minimax"] = dm_full
        dual["deploy_minimax_has_mains"] = bool(main_neural_indices)

        p_map = _sync_league_dir(league_dir_out, pop_list, dry_run=args.dry_run)
        neural_cells = {
            (ni, nj): full_cells[(oi, oj)]
            for ni, oi in enumerate(neural_indices)
            for nj, oj in enumerate(neural_indices)
            if ni != nj and (oi, oj) in full_cells
        }
        export_v5_payoff_json(
            payoff_json_out,
            names,
            meta_sol.weights,
            M_mat,
            meta={
                "generation": g_num,
                "phase": phase_tag,
                "sim_hash": sim_hash,
                "mask_version": mask_version,
                "games_per_pair": args.eval_games,
                "solver": meta_sol.solver,
                "paths": p_map,
                "cells": full_cells,
                "bootstrap_ci": exact_nash_sol.to_dict(names).get("bootstrap_ci"),
                "has_fixed_bot_anchor": bool(dual["has_fixed_bot"]),
            },
            meta_solver=meta_solver_mode,
            qre_tau=qre_tau_val if meta_solver_mode == "qre" else None,
            exact_nash_lp=exact_lp_dict,
            neural_only_qre=neural_only_qre_dict,
            deploy_minimax=dm_full,
        )
        if neural_payoff_json_out is not None:
            dep_sol = dual["deploy_qre"]
            dep_names = dual["deploy_qre_names"]
            dep_lp = dual["deploy_exact_nash_lp"]
            export_v5_payoff_json(
                neural_payoff_json_out,
                dep_names,
                dep_sol.weights,
                dual["neural_matrix"],
                meta={
                    "generation": g_num,
                    "phase": f"{phase_tag}_neural",
                    "sim_hash": sim_hash,
                    "mask_version": mask_version,
                    "games_per_pair": args.eval_games,
                    "solver": dep_sol.solver,
                    "paths": p_map,
                    "cells": neural_cells,
                    "bootstrap_ci": dep_lp.to_dict(dep_names).get("bootstrap_ci"),
                    "view": "neural_only_deploy",
                },
                meta_solver=meta_solver_mode,
                qre_tau=qre_tau_val if meta_solver_mode == "qre" else None,
                exact_nash_lp=(dep_lp.to_dict(dep_names) if meta_solver_mode == "qre" else None),
                deploy_minimax=dm_full,
            )
        if deploy_minimax_payoff_json_out is not None and dm_full is not None and neural_indices:
            dep_names = dual["deploy_qre_names"]
            M_n = dual["neural_matrix"]
            full_to_neural = {orig_i: ni for ni, orig_i in enumerate(neural_indices)}
            dm_neural_elig = [full_to_neural[i] for i in eligible_dm_indices if i in full_to_neural]
            dm_neural = solve_restricted_minimax_deploy(
                M_n,
                eligible_indices=dm_neural_elig,
                attacker_indices=list(range(len(dep_names))),
                names=dep_names,
            )
            dual["deploy_minimax_neural"] = dm_neural
            export_v5_payoff_json(
                deploy_minimax_payoff_json_out,
                dep_names,
                dm_neural["weights"],
                M_n,
                meta={
                    "generation": g_num,
                    "phase": f"{phase_tag}_deploy_minimax",
                    "sim_hash": sim_hash,
                    "mask_version": mask_version,
                    "games_per_pair": args.eval_games,
                    "solver": f"deploy_minimax_{dm_neural['solver']}",
                    "paths": p_map,
                    "cells": neural_cells,
                    "view": "deploy_minimax",
                },
                deploy_minimax=dm_neural,
            )
        return meta_sol, M_mat, hits, len(missing), names, dual

    for g in range(1, int(args.generations) + 1):
        _log(log_dir, f"=== Generation {g}/{args.generations} (pop={len(population)}) ===")
        pop_start_snapshot = [dict(e) for e in population]

        # ------------------------------------------------------------------
        # Step 1: Pre-Main Incremental Payoff Matrix -> Exact Nash -> Export
        # ------------------------------------------------------------------
        gen_league_dir = work_dir / f"gen{g}_league"
        payoff_json_path = log_dir / f"payoff_gen{g}.json"
        nash_res, M, cache_hits, cache_misses, member_names, dual_pre = _eval_and_solve_population(
            population,
            g_num=g,
            phase_tag="pre",
            league_dir_out=gen_league_dir,
            payoff_json_out=payoff_json_path,
            boot_seed_offset=0,
        )

        # ------------------------------------------------------------------
        # Step 2: Main Best-Response Training (multi-seed, mode=23, shaping=0)
        # ------------------------------------------------------------------
        use_dm_for_seed_init = (
            bool(dual_pre.get("deploy_minimax_has_mains"))
            and (
                bool(getattr(args, "distinct_seed_inits", False))
                or bool(getattr(args, "attack_deploy_minimax", False))
            )
        )
        seed_init_pairs = select_seed_init_members(
            population,
            nash_res,
            M,
            len(args.seeds),
            distinct_seed_inits=bool(getattr(args, "distinct_seed_inits", False)),
            deploy_minimax=(dual_pre.get("deploy_minimax") if use_dm_for_seed_init else None),
        )
        main_init_member, main_init_info = seed_init_pairs[0]
        seed_init_infos = [info for _, info in seed_init_pairs]
        _log(
            log_dir,
            f"[Gen {g}] Selected main_init_ckpt={main_init_info['name']} "
            f"(role={main_init_info['role']}, pool={main_init_info['candidate_pool']}, "
            f"nash_w={100.0 * main_init_info['nash_weight']:.2f}%, "
            f"mean_wr_vs_pool={100.0 * main_init_info['mean_wr_vs_pool']:.2f}%) "
            f"-> training against full Gen {g} {getattr(args, 'meta_solver', 'nash').upper()} mixture ({payoff_json_path.name})",
        )
        if bool(getattr(args, "distinct_seed_inits", False)) and len(seed_init_infos) > 1:
            _log(
                log_dir,
                f"[Gen {g}] Distinct seed inits: "
                + ", ".join(f"s{i + 1}={si['name']}({si['role']})" for i, si in enumerate(seed_init_infos)),
            )
        trained_mains: List[Dict[str, Any]] = []
        ckpt_fname = "latest.pt" if args.arch == "v5" else "spatial_latest.pt"

        for s_idx, tr_seed in enumerate(args.seeds):
            main_name = f"{args.arch}_psro_g{g}_s{s_idx + 1}"
            main_save_dir = work_dir / main_name
            main_ckpt = main_save_dir / ckpt_fname
            main_log = log_dir / f"{main_name}.log"
            seed_init_ckpt = seed_init_pairs[s_idx][0]["path"]
            cmd_main = _build_main_train_cmd(
                py,
                arch=args.arch,
                init_ckpt=seed_init_ckpt,
                league_dir=gen_league_dir,
                payoff_json=payoff_json_path,
                save_dir=main_save_dir,
                log_file=main_log,
                run_name=main_name,
                updates=int(args.updates_per_gen),
                seed=int(tr_seed) + g * 100,
                num_envs=int(args.num_envs),
                rollout_steps=int(args.rollout_steps),
                gae_lambda=float(args.gae_lambda),
                enable_reserve=bool(args.enable_reserve),
                enable_multi_wait=bool(args.enable_multi_wait),
                v4_sparring_dir=str(args.v4_sparring_dir),
                v4_league_frac=float(args.v4_league_frac),
                fork_archive=str(args.fork_archive),
                fork_prob=float(args.fork_prob),
                fork_include_bots=bool(getattr(args, "fork_include_bots", False)),
                data_dir=args.data_dir,
                map_paths=train_map_paths,
                mode=train_mode,
                actor_adam_eps=actor_adam_eps,
                allow_hash_mismatch=allow_hash_mismatch,
                rand_lock=bool(getattr(args, "rand_lock", False)),
                rand_lock_anneal_start=int(getattr(args, "rand_lock_anneal_start", 0)),
                rand_lock_anneal_end=int(getattr(args, "rand_lock_anneal_end", -1)),
                rand_lock_min_round=int(getattr(args, "rand_lock_min_round", 14)),
                rand_lock_max_round=int(getattr(args, "rand_lock_max_round", 26)),
                rand_lock_schedule=str(getattr(args, "rand_lock_schedule", "cosine")),
                league_frac=float(getattr(args, "league_frac", 0.60)),
                pfsp_switch_every=int(getattr(args, "pfsp_switch_every", 1)),
                no_dual_selfplay=bool(getattr(args, "no_dual_selfplay", False)),
                type_explore_eps=float(getattr(args, "type_explore_eps", 0.0)),
                type_explore_eps_end=float(getattr(args, "type_explore_eps_end", -1.0)),
                type_explore_eps_anneal_start=int(getattr(args, "type_explore_eps_anneal_start", 0)),
                type_explore_eps_anneal_end=int(getattr(args, "type_explore_eps_anneal_end", 0)),
            )
            _run_subprocess_stage(
                log_dir,
                f"g{g}_train_{main_name}",
                cmd_main,
                sim_hash=sim_hash,
                dry_run=args.dry_run,
                force=args.force,
                recorded_cmds=recorded_cmds,
            )
            trained_mains.append(
                {
                    "name": main_name,
                    "path": str(main_ckpt),
                    "sha256": sha256_file(main_ckpt) if (not args.dry_run or main_ckpt.exists()) else f"dryrun_sha_{main_name}",
                    "generation": g,
                    "is_anchor": False,
                    "role": "main",
                    "seed": int(tr_seed) + g * 100,
                }
            )

        # ------------------------------------------------------------------
        # Step 2b: Add trained_mains to Population & Recompute Nash BEFORE
        #          Step 3 Exploiters (so exploiters attack the NEW population!)
        # ------------------------------------------------------------------
        population.extend(trained_mains)
        post_main_league_dir = work_dir / f"gen{g}_post_main_league"
        post_main_payoff_json = log_dir / f"payoff_gen{g}_post_main.json"
        post_main_neural_payoff_json = (
            log_dir / f"payoff_gen{g}_post_main_neural.json" if use_dfa_ref_anchor else None
        )
        post_main_deploy_minimax_json = log_dir / f"payoff_gen{g}_post_main_deploy_minimax.json"
        nash_post_main, M_post_main, pm_hits, pm_misses, post_main_names, dual_post_main = _eval_and_solve_population(
            population,
            g_num=g,
            phase_tag="post_main",
            league_dir_out=post_main_league_dir,
            payoff_json_out=post_main_payoff_json,
            boot_seed_offset=10000,
            neural_payoff_json_out=post_main_neural_payoff_json,
            deploy_minimax_payoff_json_out=post_main_deploy_minimax_json,
        )
        exp_target_pop = [m for m in population if not is_fixed_bot_member(m)]
        dm_pm = dual_post_main.get("deploy_minimax")
        dm_min_eff = float(getattr(args, "deploy_minimax_min_eff_support", 1.8))
        use_dm_attack = (
            bool(getattr(args, "attack_deploy_minimax", False))
            and dm_pm is not None
            and float(dm_pm["eff_support"]) >= dm_min_eff
            and post_main_deploy_minimax_json.exists()
        )
        if use_dm_attack:
            exp_target_payoff_json = post_main_deploy_minimax_json
            exp_target_weights_map = {
                post_main_names[i]: float(dm_pm["weights"][i]) for i in dual_post_main["neural_indices"]
            }
            exp_target_mode = "deploy_minimax"
            _log(
                log_dir,
                f"[Gen {g}] Step 3 exploiters attacking deploy_minimax "
                f"(eff_support={float(dm_pm['eff_support']):.3f} >= {dm_min_eff:.2f}, "
                f"minimax_attacker_wr={100.0 * float(dm_pm['minimax_attacker_wr']):.2f}%) "
                f"-> {post_main_deploy_minimax_json.name}",
            )
        else:
            exp_target_payoff_json = (
                post_main_neural_payoff_json if post_main_neural_payoff_json is not None else post_main_payoff_json
            )
            exp_target_weights_map = dict(dual_post_main["deploy_qre_weights"])
            exp_target_mode = "deploy_qre"

        primary_main, primary_main_info = select_primary_main(
            trained_mains, population, nash_post_main, M_post_main
        )
        _log(
            log_dir,
            f"[Gen {g}] Selected primary_main={primary_main_info['name']} "
            f"(post_main_w={100.0 * primary_main_info['post_main_weight']:.2f}%, "
            f"mean_wr_vs_pool={100.0 * primary_main_info['mean_wr_vs_pool']:.2f}%) "
            f"for exp_g{g}_self & canary",
        )
        cross_init = _select_cross_basin_init(
            population,
            nash_post_main.weights,
            exclude_name=primary_main["name"],
            current_gen=g,
        )

        # ------------------------------------------------------------------
        # Step 3: 2 Fresh 85.2M Exploiters (1 self-seeded, 1 cross-basin)
        #         trained on pure eval_map_paths (Offside) & scored vs
        #         UPDATED Post-Main NEURAL-ONLY / deploy_minimax Mixture
        # ------------------------------------------------------------------
        exploiter_specs = [
            ("self", f"exp_g{g}_self", primary_main["path"], primary_main["name"], int(args.seeds[0]) + 10000 + g * 10),
            ("cross", f"exp_g{g}_cross", cross_init["path"], cross_init["name"], int(args.seeds[-1]) + 20000 + g * 10),
        ]
        exploiter_reports: List[Dict[str, Any]] = []
        admitted_exploiters: List[Dict[str, Any]] = []

        for basin_tag, exp_name, exp_init_path, exp_init_lbl, exp_seed in exploiter_specs:
            exp_save_dir = work_dir / exp_name
            exp_ckpt = exp_save_dir / ckpt_fname
            exp_log = log_dir / f"{exp_name}.log"
            cmd_exp = _build_exploiter_train_cmd(
                py,
                arch=args.arch,
                init_ckpt=exp_init_path,
                target_league_dir=post_main_league_dir,
                payoff_json=exp_target_payoff_json,
                save_dir=exp_save_dir,
                log_file=exp_log,
                run_name=exp_name,
                updates=int(args.exploiter_updates),
                seed=exp_seed,
                num_envs=exp_num_envs,
                rollout_steps=exp_rollout_steps,
                gae_lambda=float(args.gae_lambda),
                enable_reserve=bool(args.enable_reserve),
                enable_multi_wait=bool(args.enable_multi_wait),
                data_dir=args.data_dir,
                map_paths=eval_map_paths,
                actor_adam_eps=actor_adam_eps,
                allow_hash_mismatch=allow_hash_mismatch,
            )
            _run_subprocess_stage(
                log_dir,
                f"g{g}_train_{exp_name}",
                cmd_exp,
                sim_hash=sim_hash,
                dry_run=args.dry_run,
                force=args.force,
                recorded_cmds=recorded_cmds,
            )

            # Evaluate exploiter ONLY against strictly neural members (NEVER polluted by fixed_bot_anchor!)
            per_member_scores: Dict[str, float] = {}
            per_member_cells: Dict[str, Dict[str, Any]] = {}
            seed_scores_by_member: Dict[str, List[float]] = {}
            exp_sha_cur: Optional[str] = (
                sha256_file(exp_ckpt)
                if ((not args.dry_run) and exp_ckpt.exists())
                else (sha256_file(exp_ckpt) if exp_ckpt.exists() else f"dryrun_sha_{exp_name}")
            )
            for m_idx, mem in enumerate(exp_target_pop):
                ev_stage = f"g{g}_exp_eval_{exp_name}_vs_{mem['name']}"
                ev_json = log_dir / "exp_evals" / f"{ev_stage}.json"
                ev_md = log_dir / "exp_evals" / f"{ev_stage}.md"
                cmd_ev = _build_pair_eval_cmd(
                    py,
                    arch=args.arch,
                    ckpt_a=exp_ckpt,
                    ckpt_b=Path(mem["path"]),
                    out_json=ev_json,
                    out_md=ev_md,
                    games=args.eval_games,
                    seed=seed_start + 50000 + g * 1000 + m_idx * 17,
                    data_dir=args.data_dir,
                    map_path=eval_map_path_str,
                    allow_hash_mismatch=allow_hash_mismatch,
                )
                _run_subprocess_stage(
                    log_dir, ev_stage, cmd_ev, sim_hash=sim_hash, dry_run=args.dry_run, force=args.force, recorded_cmds=recorded_cmds
                )
                if args.dry_run and not ev_json.exists():
                    p_win = max(0.35, min(0.85, 0.66 - 0.04 * g + (0.03 if basin_tag == "cross" else 0.0)))
                    s_vec = dry_rng.choice([0.0, 0.5, 1.0], size=40, p=[1.0 - p_win, 0.0, p_win]).tolist()
                    sc_val = float(np.mean(s_vec))
                    per_member_scores[mem["name"]] = sc_val
                    seed_scores_by_member[mem["name"]] = s_vec
                    w_dry = int(round(sc_val * args.eval_games))
                    per_member_cells[mem["name"]] = {
                        "w": w_dry,
                        "d": 0,
                        "l": int(args.eval_games) - w_dry,
                        "avg_r": 16.5,
                        "r20_pct": 25.0,
                        "upg_farm_p1": 8.0,
                        "net_max_20": 3.0,
                        "seed_scores": s_vec,
                    }
                else:
                    res_e = json.loads(ev_json.read_text(encoding="utf-8"))
                    pairs_e = (res_e.get("h2h") or {}).get("pairs") or []
                    if not pairs_e:
                        raise RuntimeError(f"Expected H2H pair result in {ev_json}")
                    cell_e = pairs_e[0]
                    per_member_scores[mem["name"]] = float(cell_e["wr_pct"]) / 100.0
                    rec_e: Dict[str, Any] = {
                        "w": int(cell_e["a_wins"]),
                        "d": int(cell_e["draws"]),
                        "l": int(cell_e["b_wins"]),
                        "score": float(cell_e["wr_pct"]) / 100.0,
                        "ci_lo": float(cell_e.get("paired_ci_lo_pct", cell_e["ci_lo_pct"])) / 100.0,
                        "ci_hi": float(cell_e.get("paired_ci_hi_pct", cell_e["ci_hi_pct"])) / 100.0,
                        "avg_r": float(cell_e.get("avg_round", 0.0)),
                        "r20_pct": float(cell_e.get("r20_pct", cell_e.get("r18_pct", 0.0))),
                        "upg_farm_p1": float(cell_e.get("upg_farm_p1", 0.0)),
                        "net_max_20": float(cell_e.get("net_max_20", 0.0)),
                    }
                    for sk_k in ("a_as_p0_wr_pct", "a_as_p1_wr_pct", "seat_skew_pp", "seat_skew_z"):
                        if cell_e.get(sk_k) is not None:
                            rec_e[sk_k] = float(cell_e[sk_k])
                    ps_e = cell_e.get("pair_scores")
                    if ps_e is None and exp_sha_cur is not None:
                        cached_e = cache.get(
                            exp_sha_cur, mem["sha256"], sim_hash, mask_version, args.eval_games, seed_start, seed_end
                        )
                        if cached_e is not None and cached_e.get("seed_scores") is not None:
                            ps_e = cached_e["seed_scores"]
                    if ps_e is not None and len(ps_e) > 0:
                        ps_list = [float(x) for x in ps_e]
                        rec_e["seed_scores"] = ps_list
                        seed_scores_by_member[mem["name"]] = ps_list
                    per_member_cells[mem["name"]] = rec_e
                    if exp_sha_cur is not None and (not args.dry_run):
                        cache.put_symmetric_pair(
                            exp_sha_cur,
                            mem["sha256"],
                            sim_hash,
                            mask_version,
                            args.eval_games,
                            seed_start,
                            seed_end,
                            rec_e,
                        )

            if not args.dry_run and per_member_cells:
                cache.save()
                # Also hydrate seed_scores from PayoffMatrixCache for any member cached on an earlier run
                if exp_sha_cur is not None:
                    for mem in exp_target_pop:
                        if mem["name"] not in seed_scores_by_member:
                            cached_e = cache.get(
                                exp_sha_cur, mem["sha256"], sim_hash, mask_version, args.eval_games, seed_start, seed_end
                            )
                            if cached_e is not None and cached_e.get("seed_scores"):
                                seed_scores_by_member[mem["name"]] = [float(x) for x in cached_e["seed_scores"]]

            exp_metrics_jsonl = exp_save_dir / "train_metrics.jsonl"
            hygiene_src = exp_metrics_jsonl if (args.arch == "v5" and exp_metrics_jsonl.exists()) else exp_log
            if args.dry_run and not hygiene_src.exists():
                hygiene = check_exploiter_hygiene(
                    [
                        {"upd": 50, "wr_pct": 25.0, "avg_r": 14.0, "ep": 100},
                        {"upd": 100, "wr_pct": 42.0, "avg_r": 15.0, "ep": 100},
                        {"upd": 400, "wr_pct": 63.0, "avg_r": 16.2, "ep": 100},
                        {"upd": int(args.exploiter_updates), "wr_pct": 65.0, "avg_r": 16.5, "ep": 100},
                    ]
                )
            else:
                hygiene = check_exploiter_hygiene(hygiene_src)

            all_seed_lengths = {len(seed_scores_by_member[m["name"]]) for m in exp_target_pop if m["name"] in seed_scores_by_member}
            use_paired_seeds = (
                len(seed_scores_by_member) == len(exp_target_pop)
                and len(all_seed_lengths) == 1
                and next(iter(all_seed_lengths)) > 0
            )
            member_wdl_map = {
                nm: (int(c["w"]), int(c["d"]), int(c["l"]))
                for nm, c in per_member_cells.items()
            }
            mix_eval = evaluate_exploiter_vs_nash_mixture(
                per_member_scores,
                exp_target_weights_map,
                seed_scores_by_member=(seed_scores_by_member if use_paired_seeds else None),
                member_wdl=member_wdl_map,
                fallback_games_per_member=int(args.eval_games),
                n_boot=200 if args.dry_run else 5000,
                seed=exp_seed,
                gate_threshold=gate_exploitability,
                stretch_threshold=STRETCH_EXPLOITABILITY,
                admit_threshold=ADMIT_EXPLOITER_THRESHOLD,
            )

            admit = bool(mix_eval["should_admit"] and hygiene["healthy"])
            if admit:
                exp_sha = sha256_file(exp_ckpt) if (not args.dry_run or exp_ckpt.exists()) else f"dryrun_sha_{exp_name}"
                cache_dirty = False
                for mem in exp_target_pop:
                    if mem["name"] in per_member_cells:
                        already_cached = (
                            not args.force
                            and cache.has(exp_sha, mem["sha256"], sim_hash, mask_version, args.eval_games, seed_start, seed_end)
                            and cache.has(mem["sha256"], exp_sha, sim_hash, mask_version, args.eval_games, seed_start, seed_end)
                        )
                        if not already_cached:
                            cache.put_symmetric_pair(
                                exp_sha,
                                mem["sha256"],
                                sim_hash,
                                mask_version,
                                args.eval_games,
                                seed_start,
                                seed_end,
                                per_member_cells[mem["name"]],
                            )
                            cache_dirty = True
                if cache_dirty:
                    cache.save()
                admitted_exploiters.append(
                    {
                        "name": exp_name,
                        "path": str(exp_ckpt),
                        "sha256": exp_sha,
                        "generation": g,
                        "is_anchor": False,
                        "role": f"exploiter_{basin_tag}",
                    }
                )
            exploiter_reports.append(
                {
                    "name": exp_name,
                    "basin": basin_tag,
                    "init_from": exp_init_lbl,
                    "ckpt": str(exp_ckpt),
                    "admitted": admit,
                    "hygiene": hygiene,
                    "mixture_eval": mix_eval,
                }
            )

        # ------------------------------------------------------------------
        # Step 4: Held-Out Benchmark Canary (`baked_W`, NEVER in league!)
        # ------------------------------------------------------------------
        canary_stage = f"g{g}_canary_baked_w"
        canary_cmd = _build_pair_eval_cmd(
            py,
            arch="v4" if args.arch == "v4" else "v5",
            ckpt_a=Path(primary_main["path"]),
            ckpt_b=Path(args.baked_w_ckpt),
            out_json=log_dir / "canary" / f"{canary_stage}.json",
            out_md=log_dir / "canary" / f"{canary_stage}.md",
            games=args.eval_games,
            seed=seed_start + 90000 + g,
            data_dir=args.data_dir,
            map_path=eval_map_path_str,
            allow_hash_mismatch=allow_hash_mismatch,
        )
        if args.arch == "v5":
            canary_cmd = [
                py, "scripts/eval_v4_vs_v5_h2h.py",
                "--v5-ckpt", str(primary_main["path"]),
                "--v4-ckpts", str(args.baked_w_ckpt),
                "--games", str(args.eval_games),
                "--sim2real",
                "--allow-hash-mismatch",
                "--seed", str(seed_start + 90000 + g),
                "--data-dir", args.data_dir,
                "--map-path", eval_map_path_str,
                "--out-json", str(log_dir / "canary" / f"{canary_stage}.json"),
                "--out-md", str(log_dir / "canary" / f"{canary_stage}.md"),
            ]
        _run_subprocess_stage(
            log_dir, canary_stage, canary_cmd, sim_hash=sim_hash, dry_run=args.dry_run, force=args.force, recorded_cmds=recorded_cmds
        )

        # ------------------------------------------------------------------
        # Step 5: Admit Winning Exploiter(s), Recompute Nash & Prune if > 12
        # ------------------------------------------------------------------
        if admitted_exploiters:
            population.extend(admitted_exploiters)
            end_league_dir = work_dir / f"gen{g}_end_league"
            end_payoff_json = log_dir / f"payoff_gen{g}_end.json"
            nash_end, M_end, _, _, end_names, dual_end = _eval_and_solve_population(
                population,
                g_num=g,
                phase_tag="end",
                league_dir_out=end_league_dir,
                payoff_json_out=end_payoff_json,
                boot_seed_offset=20000,
            )
            weight_map_cur = {nm: float(w) for nm, w in zip(end_names, nash_end.weights.tolist())}
            nash_end_dict = nash_end.to_dict(end_names)
            M_end_cur = M_end
            end_names_cur = end_names
        else:
            weight_map_cur = {nm: float(w) for nm, w in zip(post_main_names, nash_post_main.weights.tolist())}
            nash_end_dict = nash_post_main.to_dict(post_main_names)
            dual_end = dual_post_main
            M_end_cur = M_post_main
            end_names_cur = post_main_names

        dm_pm_ser = (
            _serialize_deploy_minimax(dual_post_main["deploy_minimax"], post_main_names)
            if dual_post_main.get("deploy_minimax") is not None
            else None
        )
        dm_end_ser = (
            _serialize_deploy_minimax(dual_end["deploy_minimax"], end_names_cur)
            if dual_end.get("deploy_minimax") is not None
            else None
        )
        deploy_minimax_union: Dict[str, float] = {}
        for dm_ser in (dm_pm_ser, dm_end_ser):
            if dm_ser is not None and isinstance(dm_ser.get("weights"), Mapping):
                for nm_dm, w_dm in dm_ser["weights"].items():
                    w_f = float(w_dm)
                    if w_f > deploy_minimax_union.get(str(nm_dm), 0.0):
                        deploy_minimax_union[str(nm_dm)] = w_f

        max_pop_sz = int(args.max_pop_size)
        kept, pruned = prune_population(
            population,
            weight_map_cur,
            max_size=max_pop_sz,
            min_nash=float(args.min_nash_weight),
            payoff_matrix=M_end_cur,
            unpin_dead_anchors=bool(getattr(args, "unpin_dead_anchors", True)),
            deploy_minimax_weights=deploy_minimax_union,
            min_mains=min(6, max_pop_sz // 2),
            max_exploiters=max(4, max_pop_sz // 2),
        )
        population = kept

        gen_reports.append(
            {
                "generation": g,
                "cache_hits": int(cache_hits + pm_hits),
                "cache_misses": int(cache_misses + pm_misses),
                "pre_cache_hits": int(cache_hits),
                "pre_cache_misses": int(cache_misses),
                "main_init": main_init_info,
                "seed_inits": seed_init_infos,
                "primary_main": primary_main_info,
                "exploiter_target_mode": exp_target_mode,
                "payoff_json": str(payoff_json_path),
                "post_main_payoff_json": str(post_main_payoff_json),
                "post_main_neural_payoff_json": str(post_main_neural_payoff_json) if post_main_neural_payoff_json else "",
                "post_main_deploy_minimax_payoff_json": str(post_main_deploy_minimax_json),
                "population_start": pop_start_snapshot,
                "population_post_main": [dict(e) for e in (pop_start_snapshot + trained_mains)],
                "nash": nash_res.to_dict(member_names),
                "nash_post_main": nash_post_main.to_dict(post_main_names),
                "deploy_qre_post_main": dual_post_main["deploy_qre"].to_dict(dual_post_main["deploy_qre_names"]),
                "deploy_minimax_post_main": dm_pm_ser,
                "nash_end": nash_end_dict,
                "deploy_qre_end": dual_end["deploy_qre"].to_dict(dual_end["deploy_qre_names"]),
                "deploy_minimax_end": dm_end_ser,
                "mains_trained": trained_mains,
                "exploiters": exploiter_reports,
                "admitted_exploiters": [e["name"] for e in admitted_exploiters],
                "pruned": pruned,
                "population_end_size": len(population),
            }
        )

    report: Dict[str, Any] = {
        "timestamp_utc": _utc_now(),
        "env": {
            "sim_hash": sim_hash,
            "mask_version": mask_version,
        },
        "config": {
            "arch": args.arch,
            "generations": int(args.generations),
            "updates_per_gen": int(args.updates_per_gen),
            "exploiter_updates": int(args.exploiter_updates),
            "exploiter_target_transitions": int(exp_num_envs * exp_rollout_steps * int(args.exploiter_updates)),
            "seeds": [int(s) for s in args.seeds],
            "enable_reserve": bool(args.enable_reserve),
            "enable_multi_wait": bool(args.enable_multi_wait),
            "rollout_steps": int(args.rollout_steps),
            "gae_lambda": float(args.gae_lambda),
            "num_envs": int(args.num_envs),
            "v4_sparring_dir": str(args.v4_sparring_dir),
            "search_every": 0,
            "baked_w_ckpt": str(args.baked_w_ckpt),
            "max_pop_size": int(args.max_pop_size),
            "min_nash_weight": float(args.min_nash_weight),
            "gate_exploitability": float(gate_exploitability),
            "stretch_exploitability": float(STRETCH_EXPLOITABILITY),
            "admit_exploiter_threshold": float(ADMIT_EXPLOITER_THRESHOLD),
            "unpin_dead_anchors": bool(getattr(args, "unpin_dead_anchors", True)),
            "attack_deploy_minimax": bool(getattr(args, "attack_deploy_minimax", False)),
            "deploy_minimax_min_eff_support": float(getattr(args, "deploy_minimax_min_eff_support", 1.8)),
            "fork_include_bots": bool(getattr(args, "fork_include_bots", False)),
            "meta_solver": str(getattr(args, "meta_solver", "nash")),
            "qre_tau": float(getattr(args, "qre_tau", 0.05)),
            "league_frac": float(getattr(args, "league_frac", 0.60)),
            "pfsp_switch_every": int(getattr(args, "pfsp_switch_every", 1)),
            "no_dual_selfplay": bool(getattr(args, "no_dual_selfplay", False)),
            "distinct_seed_inits": bool(getattr(args, "distinct_seed_inits", False)),
            "dfa_ref_anchor": bool(use_dfa_ref_anchor),
            "mode": int(train_mode),
            "actor_adam_eps": float(actor_adam_eps),
            "map_paths": list(train_map_paths),
            "eval_map_paths": list(eval_map_paths),
            "dry_run": bool(args.dry_run),
        },
        "generations": gen_reports,
        "final_population": population,
        "commands": recorded_cmds,
    }

    sc_json = log_dir / "scorecard.json"
    sc_md = log_dir / "scorecard.md"
    sc_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    sc_md.write_text(_render_scorecard_md(report), encoding="utf-8")
    if args.dry_run:
        (log_dir / "dry_run_plan.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _log(log_dir, f"Saved scorecard -> {sc_md} & {sc_json}")
    return report


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_orchestrator(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
