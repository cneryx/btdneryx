"""
Matched 2-Seed Pure-RL V5 `enable_reserve` A/B (`--enable-reserve` vs `--disable-reserve`)
with `T=256` Multi-Wait (`--enable-multi-wait`) and `--gae-lambda 0.998` from Fresh Init
on `btdb-sim-v2026.5-parity`.

Hard Rules:
  - Frozen simulator (`sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`,
    `btdb-sim-v2026.5-parity`).
  - Pure RL only (`--shaping 0.0`, `--search-every 0`, zero `baked_W` in training, zero logit hacks).
  - Resumable via `.done_<stage>.json` markers under `logs/v5_reserve_ab/`.
  - All evaluations run on fresh unused matched seeds `104001..104200` (400 mirrored games/cell;
    `104001..104400` = 400 distinct seeds for self-play), native `T=1.0`, `sim2real=True`,
    with paired-by-seed bootstrap 95% CIs (5,000 resamples).

Deliverables under `logs/v5_reserve_ab/`:
  - `res_on_s1.log`, `res_off_s1.log`, `res_on_s2.log`, `res_off_s2.log`
  - `scorecard.md`, `scorecard.json`
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.train_spatial import (
    SPATIAL_NUM_TYPES,
    V4_OBS_DIM,
    act_spatial_batch,
    apply_sim2real_obs_mask as apply_v4_sim2real,
    build_sim2real_obs_mask as build_v4_sim2real_mask,
    load_spatial_model,
)
from rl.train_v5 import (
    NUM_TOWER_SLOTS,
    OWN_TOWERS_END,
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_ACTION_NAMES,
    V5_MASK_VERSION,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    v5_obs_to_v4_obs,
    V5_ORACLE_K_DEFAULT,
    V5_P1_COMPACT_DIM,
    V5_PRIV_INTENT_OFFSET,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    _make_v5_swap_cols,
    act_v5_batch,
    apply_sim2real_obs_mask as apply_v5_sim2real,
    build_sim2real_obs_mask as build_v5_sim2real_mask,
    load_v5_model,
    reconstruct_v5_p1_from_compact,
)
from scripts.eval_v5_scoreboard import BOT_MODE_REGISTRY, DEFAULT_BOT_POOL

# =============================================================================
# Frozen Constants & Experiment Specification
# =============================================================================

DATA_DIR = "data"
MAP_PATH = "data/maps/offside.toml"
ORACLE_CACHE_PATH = REPO_ROOT / "data" / "oracle_cache" / "offside_1978f5d76379_k128_f17_v2.json"

EXPECTED_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"
EXPECTED_PHYSICS_VERSION = "btdb-sim-v2026.5-parity"

CKPT_ROOT = REPO_ROOT / "checkpoints_v5_reserve_ab"
V4_SPARRING_POOL_DIR = CKPT_ROOT / "v4_sparring_pool"
LOG_ROOT = REPO_ROOT / "logs" / "v5_reserve_ab"

# Matched 2-arm x 2-seed schedule (sequentially on sole GPU)
RUN_SPECS: List[Dict[str, Any]] = [
    {"name": "res_on_s1", "enable_reserve": True, "seed": 13101, "seed_tag": "s1"},
    {"name": "res_off_s1", "enable_reserve": False, "seed": 13101, "seed_tag": "s1"},
    {"name": "res_on_s2", "enable_reserve": True, "seed": 13102, "seed_tag": "s2"},
    {"name": "res_off_s2", "enable_reserve": False, "seed": 13102, "seed_tag": "s2"},
]

# Clean 4-model V4 sparring pool (NO baked_W, strictly holding out c3_t128_fork25 & c3_post_e2_cross_t128!)
V4_SPARRING_SEEDS: List[Tuple[str, Path]] = [
    ("v4_macro_v1.pt", REPO_ROOT / "checkpoints_macro_v1" / "v4_macro_v1" / "spatial_latest.pt"),
    ("c3_t256_fork25.pt", REPO_ROOT / "checkpoints_phase2_c3" / "c3_t256_fork25" / "spatial_latest.pt"),
    ("s2_stage2_unlocked.pt", REPO_ROOT / "checkpoints_v4_rushlock" / "s2_stage2_unlocked" / "spatial_latest.pt"),
    ("exp_v4_vs_v5_3c.pt", REPO_ROOT / "checkpoints_phase3c" / "exp_v4_vs_v5_3c" / "spatial_latest.pt"),
]

# Eval V4 opponents: In-Pool vs Strictly Held-Out (+ benchmark-only baked_W)
IN_POOL_V4_EVAL: List[Tuple[str, Path]] = [
    ("v4_macro_v1", REPO_ROOT / "checkpoints_macro_v1" / "v4_macro_v1" / "spatial_latest.pt"),
    ("c3_t256_fork25", REPO_ROOT / "checkpoints_phase2_c3" / "c3_t256_fork25" / "spatial_latest.pt"),
    ("s2_stage2_unlocked", REPO_ROOT / "checkpoints_v4_rushlock" / "s2_stage2_unlocked" / "spatial_latest.pt"),
    ("exp_v4_vs_v5_3c", REPO_ROOT / "checkpoints_phase3c" / "exp_v4_vs_v5_3c" / "spatial_latest.pt"),
]

HELD_OUT_V4_EVAL: List[Tuple[str, Path]] = [
    ("c3_t128_fork25", REPO_ROOT / "checkpoints_phase2_c3" / "c3_t128_fork25" / "spatial_latest.pt"),
    ("c3_post_e2_cross_t128", REPO_ROOT / "checkpoints_phase2_c3" / "c3_post_e2_cross_t128" / "spatial_latest.pt"),
    ("baked_W (bench)", REPO_ROOT / "checkpoints_step0" / "v4_bc_weighted_baked.pt"),
]

# Training hyperparameters (matched identically across all 4 runs!)
DEFAULT_UPDATES = 250
TRAIN_NUM_ENVS = 512
TRAIN_ROLLOUT_STEPS = 256
TRAIN_ROLLOUT_CAP_MULT = 3.0
TRAIN_GAMMA = 1.0
TRAIN_GAE_LAMBDA = 0.998
TRAIN_MODE = 23
TRAIN_CYCLE_UPDATES = 150
TRAIN_V4_LEAGUE_FRAC = 0.375
TRAIN_V4_PFSP_EMA_ALPHA = 0.005
TRAIN_ENT_COEF = 0.004
TRAIN_ENT_COEF_END = 0.0005
TRAIN_SUB_ENT_MULT = 0.05
TRAIN_LR = 3e-4
TRAIN_LR_END = 5e-5

# Eval constants (fresh unused matched seeds)
EVAL_H2H_SEEDS: List[int] = list(range(104001, 104201))  # 200 seeds x 2 seats = 400 mirrored games
EVAL_SP_SEEDS: List[int] = list(range(104001, 104401))   # 400 distinct seeds (no duplicate pairs!)
FRAME_SKIP = 6
MAX_TICKS = 20000
BOOT_RESAMPLES = 5000

PER_GAME_STAT_KEYS = (
    "max_farms",
    "net_max_20",
    "net_max_30",
    "upg_farm_p1",
    "upg_farm_p1_direct",
    "upg_farm_p1_reserve",
    "place_farm",
    "smfc_acts",
    "gz_acts",
    "tgt_acts",
    "ace_acts",
    "res_issued",
    "res_completed",
    "res_cancelled",
    "res_upg_issued",
    "res_upg_completed",
    "res_place_issued",
    "res_place_completed",
    "res_farm_upg_p1_issued",
    "res_place_farm_issued",
    "awake_steps",
)


# =============================================================================
# Utilities, Provenance, & Bootstrap CIs
# =============================================================================

def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    line = f"[{_utc_now()}] {msg}"
    print(line, flush=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    with open(LOG_ROOT / "orchestrator.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_short_rev() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True)
        return out.strip()
    except Exception:
        return "unknown"


def _done_path(stage: str) -> Path:
    return LOG_ROOT / f".done_{stage}.json"


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _verify_environment() -> Dict[str, str]:
    sim_h = str(btdb_env.sim_hash(DATA_DIR, [MAP_PATH]))
    phys = str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown"))
    if sim_h != EXPECTED_SIM_HASH:
        raise RuntimeError(f"FATAL sim_hash mismatch: expected={EXPECTED_SIM_HASH}, got={sim_h}")
    if phys != EXPECTED_PHYSICS_VERSION:
        raise RuntimeError(f"FATAL SIM_PHYSICS_VERSION mismatch: expected={EXPECTED_PHYSICS_VERSION}, got={phys}")
    if not ORACLE_CACHE_PATH.exists():
        raise FileNotFoundError(f"Missing oracle cache: {ORACLE_CACHE_PATH}")
    return {
        "git_rev": _git_short_rev(),
        "sim_hash": sim_h,
        "sim_physics_version": phys,
        "v5_mask_version": str(V5_MASK_VERSION),
        "oracle_cache": str(ORACLE_CACHE_PATH.relative_to(REPO_ROOT)).replace("\\", "/"),
        "oracle_cache_sha256": _sha256(ORACLE_CACHE_PATH),
    }


def _prepare_v4_sparring_pool() -> Dict[str, str]:
    forbidden = ("baked", "c3_t128_fork25", "c3_post_e2_cross_t128")
    V4_SPARRING_POOL_DIR.mkdir(parents=True, exist_ok=True)
    expected_names = {nm for nm, _ in V4_SPARRING_SEEDS}
    for stray in V4_SPARRING_POOL_DIR.glob("*.pt"):
        if stray.name not in expected_names:
            stray.unlink()

    shas: Dict[str, str] = {}
    for dst_name, src in V4_SPARRING_SEEDS:
        low = f"{dst_name} {src}".lower()
        for bad in forbidden:
            if bad in low:
                raise RuntimeError(f"FORBIDDEN V4 opponent in training pool: {dst_name} ({src})")
        if not src.exists():
            raise FileNotFoundError(f"Missing V4 sparring checkpoint: {src}")
        ck = torch.load(src, map_location="cpu", weights_only=False)
        if not bool(ck.get("sim2real", False)):
            raise RuntimeError(f"V4 sparring ckpt must have sim2real=True: {src}")
        src_sha = _sha256(src)
        dst = V4_SPARRING_POOL_DIR / dst_name
        if (not dst.exists()) or (_sha256(dst) != src_sha):
            shutil.copy2(src, dst)
        shas[dst_name] = src_sha

    actual = sorted(p.name for p in V4_SPARRING_POOL_DIR.glob("*.pt"))
    if actual != sorted(expected_names):
        raise RuntimeError(f"v4_sparring_pool contents mismatch: {actual} vs {sorted(expected_names)}")
    _log(f"[V4-POOL] Verified {V4_SPARRING_POOL_DIR} ({len(actual)} clean models: {', '.join(actual)})")
    return shas


def bootstrap_mean_ci(
    values: np.ndarray,
    scale: float = 1.0,
    n_resamples: int = BOOT_RESAMPLES,
    boot_seed: int = 20264001,
) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.shape[0])
    if n == 0:
        return 0.0, 0.0, 0.0
    obs = scale * float(np.mean(arr))
    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boots = scale * arr[idx].mean(axis=1)
    lo = float(np.percentile(boots, 2.5))
    hi = float(np.percentile(boots, 97.5))
    return obs, lo, hi


def bootstrap_paired_diff_ci(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    scale: float = 1.0,
    n_resamples: int = BOOT_RESAMPLES,
    boot_seed: int = 20264999,
) -> Dict[str, float]:
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    assert a.shape == b.shape, f"Paired bootstrap shape mismatch: {a.shape} vs {b.shape}"
    diff = a - b
    mean_d, lo_d, hi_d = bootstrap_mean_ci(diff, scale=scale, n_resamples=n_resamples, boot_seed=boot_seed)
    return {
        "mean_a": round(scale * float(np.mean(a)), 3),
        "mean_b": round(scale * float(np.mean(b)), 3),
        "delta": round(mean_d, 3),
        "ci_lo": round(lo_d, 3),
        "ci_hi": round(hi_d, 3),
    }


# =============================================================================
# Stage 1: Training Runner (4 Sequential Pure-RL Runs)
# =============================================================================

def _summarize_train_run(
    spec: Dict[str, Any],
    save_dir: Path,
    metrics_jsonl: Path,
    log_file: Path,
    wall_s: float,
    updates: int,
    rollout_cap_mult: float,
) -> Dict[str, Any]:
    ckpt_path = save_dir / "latest.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    rows = [json.loads(ln) for ln in metrics_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    last = rows[-1] if rows else {}
    mean_gs = float(np.mean([r["rollout_game_s"] for r in rows])) if rows else 0.0
    mean_dt = float(np.mean([r["mean_dt"] for r in rows])) if rows else 1.0
    mean_t_act = float(np.mean([r["rollout_t_act"] for r in rows])) if rows else float(TRAIN_ROLLOUT_STEPS)
    mean_upd_s = float(np.mean([r["upd_s"] for r in rows])) if rows else 0.0
    return {
        "name": spec["name"],
        "enable_reserve": bool(spec["enable_reserve"]),
        "disable_reserve": bool(ckpt.get("disable_reserve", not spec["enable_reserve"])),
        "wait1_only": bool(ckpt.get("wait1_only", False)),
        "seed": int(spec["seed"]),
        "seed_tag": spec["seed_tag"],
        "completed_utc": _utc_now(),
        "ckpt_path": str(ckpt_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "ckpt_sha256": _sha256(ckpt_path),
        "log_file": str(log_file.relative_to(REPO_ROOT)).replace("\\", "/"),
        "metrics_jsonl": str(metrics_jsonl.relative_to(REPO_ROOT)).replace("\\", "/"),
        "sim_hash": str(ckpt.get("sim_hash", "")),
        "updates": int(ckpt.get("update", 0)),
        "target_updates": int(updates),
        "rollout_cap_mult": float(rollout_cap_mult),
        "wall_s": round(float(ckpt.get("elapsed_s", wall_s)), 2),
        "mean_upd_s": round(mean_upd_s, 3),
        "total_awake_decisions": int(ckpt.get("total_awake_decisions", last.get("total_awake_decisions", 0))),
        "total_macro_frames": int(ckpt.get("total_macro_frames", last.get("total_macro_frames", 0))),
        "total_env_game_ticks": int(ckpt.get("total_env_game_ticks", last.get("total_env_game_ticks", 0))),
        "mean_rollout_game_s": round(mean_gs, 2),
        "last_rollout_game_s": round(float(last.get("rollout_game_s", 0.0)), 2),
        "mean_t_act": round(mean_t_act, 1),
        "mean_dt": round(mean_dt, 3),
        "last_wait_pct": [
            round(float(last.get("wait1_pct", 0.0)), 1),
            round(float(last.get("wait4_pct", 0.0)), 1),
            round(float(last.get("wait12_pct", 0.0)), 1),
        ],
        "last_train_wr_pct": round(float(last.get("wr_pct", 0.0)), 2),
        "last_train_avg_r": round(float(last.get("avg_round", 0.0)), 2),
        "last_farm_places_upd": int(last.get("farm_places_upd", 0)),
        "last_reserve_upd": int(last.get("reserve_upd", 0)),
        "last_set_target_upd": int(last.get("set_target_upd", 0)),
        "last_set_ace_upd": int(last.get("set_ace_upd", 0)),
        "last_lr": float(last.get("lr", 0.0)),
        "last_v4_pfsp": last.get("v4_pfsp", {}),
    }


def run_single_training(
    py: str,
    spec: Dict[str, Any],
    updates: int,
    rollout_cap_mult: float,
    force: bool = False,
) -> Dict[str, Any]:
    name = spec["name"]
    stage = f"train_{name}"
    marker = _done_path(stage)

    save_dir = CKPT_ROOT / name
    ckpt_path = save_dir / "latest.pt"
    pool_dir = CKPT_ROOT / f"pool_{name}"
    log_file = LOG_ROOT / f"{name}.log"
    metrics_jsonl = LOG_ROOT / f"{name}_metrics.jsonl"

    if marker.exists() and not force:
        cached = json.loads(marker.read_text(encoding="utf-8"))
        if (
            ckpt_path.exists()
            and cached.get("sim_hash") == EXPECTED_SIM_HASH
            and int(cached.get("updates", 0)) == int(updates)
            and bool(cached.get("enable_reserve")) == bool(spec["enable_reserve"])
            and _sha256(ckpt_path) == cached.get("ckpt_sha256")
        ):
            _log(f"[SKIP] Train `{name}` already complete (u={updates}, sha={cached['ckpt_sha256'][:12]})")
            return cached

    # Clean isolated pool & previous partial logs so fresh-init run is 100% pure
    if pool_dir.exists():
        shutil.rmtree(pool_dir)
    pool_dir.mkdir(parents=True, exist_ok=True)
    save_dir.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    if log_file.exists():
        log_file.unlink()
    if metrics_jsonl.exists():
        metrics_jsonl.unlink()

    reserve_flag = "--enable-reserve" if spec["enable_reserve"] else "--disable-reserve"
    cmd = [
        py,
        str(REPO_ROOT / "rl" / "train_v5.py"),
        "--spatial-arch", "oracle_ptr",
        "--save-dir", str(save_dir),
        "--league-dir", str(pool_dir),
        "--v4-league-dir", str(V4_SPARRING_POOL_DIR),
        "--v4-league-frac", f"{TRAIN_V4_LEAGUE_FRAC:.6f}",
        "--v4-allow-hash-mismatch",
        "--v4-pfsp-ema-alpha", f"{TRAIN_V4_PFSP_EMA_ALPHA:.6f}",
        "--log-jsonl", str(metrics_jsonl),
        "--log-file", str(log_file),
        "--run-name", f"v5_reserve_ab_{name}",
        "--sim2real",
        "--enable-multi-wait",
        reserve_flag,
        "--rollout-cap-mult", f"{rollout_cap_mult:.2f}",
        "--num-envs", str(TRAIN_NUM_ENVS),
        "--rollout-steps", str(TRAIN_ROLLOUT_STEPS),
        "--gamma", f"{TRAIN_GAMMA:.4f}",
        "--gae-lambda", f"{TRAIN_GAE_LAMBDA:.6f}",
        "--shaping", "0.0",
        "--search-every", "0",
        "--mode", str(TRAIN_MODE),
        "--pfsp-mode", "hard",
        "--cycle-updates", str(TRAIN_CYCLE_UPDATES),
        "--ent-coef", f"{TRAIN_ENT_COEF:.6f}",
        "--ent-coef-end", f"{TRAIN_ENT_COEF_END:.6f}",
        "--sub-ent-mult", f"{TRAIN_SUB_ENT_MULT:.4f}",
        "--lr", f"{TRAIN_LR:.6g}",
        "--lr-end", f"{TRAIN_LR_END:.6g}",
        "--updates", str(updates),
        "--log-every", "10",
        "--save-every", "50",
        "--seed", str(spec["seed"]),
    ]

    _log(
        f"[TRAIN START] {name} ({reserve_flag}, seed={spec['seed']}, updates={updates}, "
        f"N={TRAIN_NUM_ENVS}, T={TRAIN_ROLLOUT_STEPS}, cap_mult={rollout_cap_mult}, lam={TRAIN_GAE_LAMBDA})"
    )
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    wall_s = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Training `{name}` failed with rc={proc.returncode} after {wall_s:.1f}s")

    summary = _summarize_train_run(spec, save_dir, metrics_jsonl, log_file, wall_s, updates, rollout_cap_mult)
    if summary["sim_hash"] != EXPECTED_SIM_HASH:
        raise RuntimeError(f"Checkpoint {ckpt_path} has sim_hash={summary['sim_hash']} != {EXPECTED_SIM_HASH}")
    if summary["updates"] != updates:
        raise RuntimeError(f"Checkpoint {ckpt_path} stopped at update={summary['updates']} != {updates}")
    if summary["disable_reserve"] != (not spec["enable_reserve"]):
        raise RuntimeError(f"Checkpoint {ckpt_path} disable_reserve mismatch: {summary['disable_reserve']}")
    if summary["wait1_only"]:
        raise RuntimeError(f"Checkpoint {ckpt_path} unexpectedly has wait1_only=True")

    _write_json_atomic(marker, summary)
    _log(
        f"[TRAIN DONE]  {name} in {summary['wall_s']/60.0:.2f} min ({summary['mean_upd_s']:.2f}s/upd) | "
        f"aw={summary['total_awake_decisions']:,} | gs={summary['mean_rollout_game_s']:.1f}s | "
        f"WR={summary['last_train_wr_pct']:.1f}% R={summary['last_train_avg_r']:.1f} | "
        f"W={summary['last_wait_pct']} F={summary['last_farm_places_upd']} Res={summary['last_reserve_upd']}"
    )
    return summary


# =============================================================================
# Stage 2: Rich V5 Telemetry Tracker (incl. Direct + Reserve Auto-Upgrade & Completion)
# =============================================================================

class V5BatchTelemetry:
    """
    Exact per-env V5 telemetry tracker for evaluation batches of size B.
    Tracks:
      - `max_farms`, net-gained `net_max_20`, `net_max_30`
      - `upg_farm_p1` (BOTH direct UpgradeP1 on Farm AND auto-completed ReserveUpgradeP1 on Farm!)
      - `place_farm`, `smfc_acts`, `gz_acts`, `tgt_acts`, `ace_acts`
      - `res_issued`, `res_completed`, `res_cancelled` (broken down by Upgrade vs Place)
      - Full awake action histogram (`Wait(1/4/12)%`, `Reserve*` share, `Tgt%`, `Ace%`)
    """

    def __init__(self, batch_size: int):
        self.B = int(batch_size)
        self.counters: Dict[str, np.ndarray] = {k: np.zeros(self.B, dtype=np.int32) for k in PER_GAME_STAT_KEYS}
        self.init_f20 = np.zeros(self.B, dtype=np.int32)
        self.init_f30 = np.zeros(self.B, dtype=np.int32)
        self.max_f20 = np.zeros(self.B, dtype=np.int32)
        self.max_f30 = np.zeros(self.B, dtype=np.int32)
        self.initialized = np.zeros(self.B, dtype=bool)
        self.action_hist = np.zeros((V5_NUM_TYPES,), dtype=np.int64)
        self.total_awake = 0

        # Per-step pending state (before env.step -> reconciled after env.step)
        self._prev_present = np.zeros((self.B, NUM_TOWER_SLOTS), dtype=bool)
        self._prev_is_farm = np.zeros((self.B, NUM_TOWER_SLOTS), dtype=bool)
        self._prev_p1 = np.zeros((self.B, NUM_TOWER_SLOTS), dtype=np.int32)
        self._prev_p2 = np.zeros((self.B, NUM_TOWER_SLOTS), dtype=np.int32)
        self._eff_upg_active = np.zeros(self.B, dtype=bool)
        self._eff_upg_path = np.zeros(self.B, dtype=np.int32)
        self._eff_upg_slot = np.zeros(self.B, dtype=np.int32)
        self._direct_upg_farm_p1_step = np.zeros(self.B, dtype=np.int32)
        self._step_active = np.zeros(self.B, dtype=bool)

    @staticmethod
    def _parse_obs_towers(obs_priv_g: torch.Tensor) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        B = obs_priv_g.shape[0]
        tw = obs_priv_g[:, OWN_TOWERS_START:OWN_TOWERS_END].view(B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM).float()
        present = (tw[..., 0] > 0.5).cpu().numpy()
        is_dart = present & (tw[..., 1] > 0.5).cpu().numpy()
        is_farm = present & (tw[..., 2] > 0.5).cpu().numpy()
        is_ace = present & (tw[..., 3] > 0.5).cpu().numpy()
        p1 = torch.round(tw[..., 6] * 4.0).to(torch.int32).cpu().numpy()
        p2 = torch.round(tw[..., 7] * 4.0).to(torch.int32).cpu().numpy()
        return present, is_dart, is_farm, is_ace, p1, p2

    def pre_step(
        self,
        obs_priv_g: torch.Tensor,
        at_np: np.ndarray,
        arg1_np: np.ndarray,
        active_mask: np.ndarray,
        awake_mask: np.ndarray,
    ) -> None:
        present, is_dart, is_farm, is_ace, p1, p2 = self._parse_obs_towers(obs_priv_g)
        self._prev_present = present
        self._prev_is_farm = is_farm
        self._prev_p1 = p1
        self._prev_p2 = p2
        self._step_active = active_mask.copy()
        self._direct_upg_farm_p1_step.fill(0)

        f_cnt = is_farm.sum(axis=1).astype(np.int32)
        f20_cnt = (is_farm & (p1 >= 2)).sum(axis=1).astype(np.int32)
        f30_cnt = (is_farm & (p1 >= 3)).sum(axis=1).astype(np.int32)

        need_init = active_mask & (~self.initialized)
        if need_init.any():
            self.init_f20[need_init] = f20_cnt[need_init]
            self.init_f30[need_init] = f30_cnt[need_init]
            self.max_f20[need_init] = f20_cnt[need_init]
            self.max_f30[need_init] = f30_cnt[need_init]
            self.initialized[need_init] = True

        np.maximum(self.counters["max_farms"], f_cnt * active_mask, out=self.counters["max_farms"])
        np.maximum(self.max_f20, f20_cnt * active_mask, out=self.max_f20)
        np.maximum(self.max_f30, f30_cnt * active_mask, out=self.max_f30)

        # Parse active private Purchase Intent slice obs[:, 994..1004]
        intent = obs_priv_g[:, V5_PRIV_INTENT_OFFSET : V5_PRIV_INTENT_OFFSET + 10].float().cpu().numpy()
        obs_has_intent = intent[:, 0] > 0.5
        obs_kind = np.argmax(intent[:, 1:6], axis=1).astype(np.int32)  # 0=UpgP1, 1=UpgP2, 2=PlDart, 3=PlFarm, 4=PlAce
        obs_slot = np.clip(np.rint(intent[:, 6] * 24.0).astype(np.int32) - 1, 0, NUM_TOWER_SLOTS - 1)

        # Effective Upgrade reserve entering the Rust step (either carried over or newly issued)
        self._eff_upg_active = active_mask & obs_has_intent & (obs_kind <= 1)
        self._eff_upg_path = np.where(self._eff_upg_active, obs_kind, 0)
        self._eff_upg_slot = np.where(self._eff_upg_active, obs_slot, 0)

        act_aw = active_mask & awake_mask
        if not act_aw.any():
            return

        a_sub = at_np[act_aw]
        self.total_awake += int(a_sub.size)
        self.action_hist += np.bincount(a_sub, minlength=V5_NUM_TYPES)
        self.counters["awake_steps"][act_aw] += 1

        self.counters["place_farm"][act_aw & (at_np == 4)] += 1
        self.counters["tgt_acts"][act_aw & (at_np >= 9) & (at_np <= 12)] += 1
        self.counters["ace_acts"][act_aw & (at_np >= 13) & (at_np <= 15)] += 1

        # Direct UpgradeP1 targeting a Banana Farm
        upg1_idx = np.flatnonzero(act_aw & (at_np == 6))
        if upg1_idx.size > 0:
            sl = np.clip(arg1_np[upg1_idx], 0, NUM_TOWER_SLOTS - 1)
            hits = is_farm[upg1_idx, sl]
            if hits.any():
                hit_envs = upg1_idx[hits]
                self.counters["upg_farm_p1_direct"][hit_envs] += 1
                self._direct_upg_farm_p1_step[hit_envs] = 1

        # SMFC (Ability on Dart) & GZ (Ability on Ace)
        ab_idx = np.flatnonzero(act_aw & (at_np == 16))
        if ab_idx.size > 0:
            sl = np.clip(arg1_np[ab_idx], 0, NUM_TOWER_SLOTS - 1)
            self.counters["smfc_acts"][ab_idx[is_dart[ab_idx, sl]]] += 1
            self.counters["gz_acts"][ab_idx[is_ace[ab_idx, sl]]] += 1

        # ReservePlace completion: player had Place intent for kind k and just executed matching Place action
        place_done = (
            act_aw
            & obs_has_intent
            & (obs_kind >= 2)
            & (obs_kind <= 4)
            & (at_np == (obs_kind + 1))  # kind 2->at=3(Dart), 3->at=4(Farm), 4->at=5(Ace)
        )
        if place_done.any():
            self.counters["res_completed"][place_done] += 1
            self.counters["res_place_completed"][place_done] += 1

        # New Reserve* actions issued (18..22) & CancelReserve (23)
        res_upg_mask = act_aw & ((at_np == 18) | (at_np == 19))
        if res_upg_mask.any():
            idx = np.flatnonzero(res_upg_mask)
            sl = np.clip(arg1_np[idx], 0, NUM_TOWER_SLOTS - 1)
            self.counters["res_issued"][idx] += 1
            self.counters["res_upg_issued"][idx] += 1
            farm_r1 = (at_np[idx] == 18) & is_farm[idx, sl]
            if farm_r1.any():
                self.counters["res_farm_upg_p1_issued"][idx[farm_r1]] += 1
            self._eff_upg_active[idx] = True
            self._eff_upg_path[idx] = (at_np[idx] - 18).astype(np.int32)
            self._eff_upg_slot[idx] = sl.astype(np.int32)

        res_pl_mask = act_aw & (at_np >= 20) & (at_np <= 22)
        if res_pl_mask.any():
            self.counters["res_issued"][res_pl_mask] += 1
            self.counters["res_place_issued"][res_pl_mask] += 1
            self.counters["res_place_farm_issued"][act_aw & (at_np == 21)] += 1
            # Overwriting any prior Upgrade intent with a Place intent
            self._eff_upg_active[res_pl_mask] = False

        cancel_mask = act_aw & (at_np == 23)
        if cancel_mask.any():
            self.counters["res_cancelled"][cancel_mask] += 1
            self._eff_upg_active[cancel_mask] = False

    def post_step(self, obs_next_priv_g: torch.Tensor, done_mask: np.ndarray) -> None:
        """
        Reconciles exact post-step state transitions for:
          - Total `upg_farm_p1` (both direct UpgradeP1 AND auto-executed ReserveUpgradeP1)
          - Auto-executed `ReserveUpgradeP1/P2` completions
          - Final `net_max_20` / `net_max_30` update
        """
        present_n, _, is_farm_n, _, p1_n, p2_n = self._parse_obs_towers(obs_next_priv_g)

        alive = self._step_active & (~done_mask)
        if alive.any():
            # Update max simultaneous farms on post-step obs too (captures auto-upgrade on step t!)
            f_cnt = is_farm_n.sum(axis=1).astype(np.int32)
            f20_cnt = (is_farm_n & (p1_n >= 2)).sum(axis=1).astype(np.int32)
            f30_cnt = (is_farm_n & (p1_n >= 3)).sum(axis=1).astype(np.int32)
            np.maximum(self.counters["max_farms"], f_cnt * alive, out=self.counters["max_farms"])
            np.maximum(self.max_f20, f20_cnt * alive, out=self.max_f20)
            np.maximum(self.max_f30, f30_cnt * alive, out=self.max_f30)

            # Exact Farm P1 upgrades applied during this step (same slot remained a Farm and p1 increased)
            same_farm = self._prev_is_farm & is_farm_n
            delta_fp1 = np.maximum(0, p1_n - self._prev_p1) * same_farm
            step_fp1 = delta_fp1.sum(axis=1).astype(np.int32)
            a_idx = np.flatnonzero(alive)
            self.counters["upg_farm_p1"][a_idx] += step_fp1[a_idx]
            res_fp1 = np.maximum(0, step_fp1[a_idx] - self._direct_upg_farm_p1_step[a_idx])
            self.counters["upg_farm_p1_reserve"][a_idx] += res_fp1

            # Check auto-completed ReserveUpgradeP1 / ReserveUpgradeP2
            chk = alive & self._eff_upg_active
            if chk.any():
                c_idx = np.flatnonzero(chk)
                sl = self._eff_upg_slot[c_idx]
                pt = self._eff_upg_path[c_idx]
                still_there = self._prev_present[c_idx, sl] & present_n[c_idx, sl]
                inc_p1 = (pt == 0) & (p1_n[c_idx, sl] > self._prev_p1[c_idx, sl])
                inc_p2 = (pt == 1) & (p2_n[c_idx, sl] > self._prev_p2[c_idx, sl])
                comp = still_there & (inc_p1 | inc_p2)
                if comp.any():
                    comp_envs = c_idx[comp]
                    self.counters["res_completed"][comp_envs] += 1
                    self.counters["res_upg_completed"][comp_envs] += 1

        # On terminal step, obs_next is auto-reset; credit any direct UpgFarmP1 issued on that final step
        term_direct = self._step_active & done_mask & (self._direct_upg_farm_p1_step > 0)
        if term_direct.any():
            self.counters["upg_farm_p1"][term_direct] += self._direct_upg_farm_p1_step[term_direct]

        # Keep net_max_20 / net_max_30 synced
        self.counters["net_max_20"] = np.maximum(0, self.max_f20 - self.init_f20)
        self.counters["net_max_30"] = np.maximum(0, self.max_f30 - self.init_f30)


def _summarize_cell(
    wins: int,
    draws: int,
    losses: int,
    seed_scores: np.ndarray,
    seed_upg_farm_p1: np.ndarray,
    seed_net_max_20: np.ndarray,
    seed_net_max_30: np.ndarray,
    seed_r20: np.ndarray,
    seed_avg_r: np.ndarray,
    term_rounds: List[int],
    max_rounds: List[int],
    game_stats: Dict[str, List[float]],
    action_hist: np.ndarray,
    total_awake: int,
    boot_seed: int,
) -> Dict[str, Any]:
    n = wins + draws + losses
    score_pct, lo_pct, hi_pct = bootstrap_mean_ci(seed_scores, scale=100.0, boot_seed=boot_seed)
    tr_arr = np.asarray(term_rounds, dtype=np.float64) if term_rounds else np.zeros(1, dtype=np.float64)
    mr_arr = np.asarray(max_rounds, dtype=np.float64) if max_rounds else np.zeros(1, dtype=np.float64)
    denom = max(int(total_awake), 1)

    def _m(k: str) -> float:
        vs = game_stats[k]
        return float(np.mean(vs)) if vs else 0.0

    def _s(k: str) -> float:
        vs = game_stats[k]
        return float(np.sum(vs)) if vs else 0.0

    res_iss = _s("res_issued")
    res_comp = _s("res_completed")
    res_canc = _s("res_cancelled")
    res_upg_iss = _s("res_upg_issued")
    res_upg_comp = _s("res_upg_completed")
    res_pl_iss = _s("res_place_issued")
    res_pl_comp = _s("res_place_completed")

    res_all_share = 100.0 * float(action_hist[18:24].sum()) / denom
    res_issue_share = 100.0 * float(action_hist[18:23].sum()) / denom
    res_cancel_share = 100.0 * float(action_hist[23]) / denom
    tgt_share = 100.0 * float(action_hist[9:13].sum()) / denom
    ace_share = 100.0 * float(action_hist[13:16].sum()) / denom

    return {
        "n": int(n),
        "n_seeds": int(seed_scores.shape[0]),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "wdl": f"{wins}-{draws}-{losses}",
        "score_pct": round(score_pct, 2),
        "ci_lo_pct": round(lo_pct, 2),
        "ci_hi_pct": round(hi_pct, 2),
        "avg_r": round(float(np.mean(tr_arr)) if n > 0 else 0.0, 2),
        "r20_pct": round(100.0 * float(np.sum(mr_arr >= 20.0)) / max(n, 1), 2) if n > 0 else 0.0,
        "r25_pct": round(100.0 * float(np.sum(mr_arr >= 25.0)) / max(n, 1), 2) if n > 0 else 0.0,
        "upg_farm_p1": round(_m("upg_farm_p1"), 3),
        "upg_farm_p1_direct": round(_m("upg_farm_p1_direct"), 3),
        "upg_farm_p1_reserve": round(_m("upg_farm_p1_reserve"), 3),
        "net_max_20": round(_m("net_max_20"), 3),
        "net_max_30": round(_m("net_max_30"), 3),
        "max_farms": round(_m("max_farms"), 3),
        "place_farm": round(_m("place_farm"), 3),
        "smfc_acts": round(_m("smfc_acts"), 3),
        "gz_acts": round(_m("gz_acts"), 3),
        "tgt_per_g": round(_m("tgt_acts"), 2),
        "ace_per_g": round(_m("ace_acts"), 2),
        "tgt_pct": round(tgt_share, 2),
        "ace_pct": round(ace_share, 2),
        "res_action_share_pct": round(res_all_share, 2),
        "res_issue_share_pct": round(res_issue_share, 2),
        "res_cancel_share_pct": round(res_cancel_share, 2),
        "res_issued_per_g": round(_m("res_issued"), 2),
        "res_completed_per_g": round(_m("res_completed"), 2),
        "res_cancelled_per_g": round(_m("res_cancelled"), 2),
        "res_completion_pct": round(100.0 * res_comp / res_iss, 1) if res_iss > 0 else 0.0,
        "res_upg_completion_pct": round(100.0 * res_upg_comp / res_upg_iss, 1) if res_upg_iss > 0 else 0.0,
        "res_place_completion_pct": round(100.0 * res_pl_comp / res_pl_iss, 1) if res_pl_iss > 0 else 0.0,
        "res_farm_upg_p1_per_g": round(_m("res_farm_upg_p1_issued"), 3),
        "res_place_farm_per_g": round(_m("res_place_farm_issued"), 3),
        "wait1_pct": round(100.0 * float(action_hist[0]) / denom, 2),
        "wait4_pct": round(100.0 * float(action_hist[1]) / denom, 2),
        "wait12_pct": round(100.0 * float(action_hist[2]) / denom, 2),
        "total_awake_steps": int(total_awake),
        "_seed_scores": [float(x) for x in seed_scores.tolist()],
        "_seed_upg_farm_p1": [float(x) for x in seed_upg_farm_p1.tolist()],
        "_seed_net_max_20": [float(x) for x in seed_net_max_20.tolist()],
        "_seed_net_max_30": [float(x) for x in seed_net_max_30.tolist()],
        "_seed_r20": [float(x) for x in seed_r20.tolist()],
        "_seed_avg_r": [float(x) for x in seed_avg_r.tolist()],
    }


def _strip_private_arrays(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_private_arrays(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_private_arrays(v) for v in obj]
    return obj


# =============================================================================
# Evaluation Primitives (H2H V5-vs-V5, Self-Play, V5-vs-V4, V5-vs-Bot)
# =============================================================================

def eval_v5_vs_v5_mirrored(
    model_a: Any,
    disable_res_a: bool,
    model_b: Any,
    disable_res_b: bool,
    seeds: List[int],
    device: torch.device,
    amp_dtype: torch.dtype,
    v5_s2r_mask: torch.Tensor,
    boot_seed: int,
) -> Dict[str, Any]:
    """
    Mirrored 2 x len(seeds) V5-vs-V5 H2H eval.
    Handles mixed `enable_reserve` vs `disable_reserve` cleanly by enabling reserve at the env
    level whenever EITHER player has reserve enabled, and masking `tm[:, 18:24] = False` per-player
    on the `disable_reserve` side!
    """
    B = len(seeds)
    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)
    v4_sw, tail_sw = _make_v5_swap_cols(device)

    a_wins = a_draws = a_losses = 0
    term_rounds_all: List[int] = []
    max_rounds_all: List[int] = []
    stats_a: Dict[str, List[float]] = {k: [] for k in PER_GAME_STAT_KEYS}
    hist_a = np.zeros((V5_NUM_TYPES,), dtype=np.int64)
    aw_tot_a = 0
    seat_scores_pct: List[float] = []
    per_seed_score = np.zeros((2, B), dtype=np.float64)
    per_seed_ufp1 = np.zeros((2, B), dtype=np.float64)
    per_seed_m20 = np.zeros((2, B), dtype=np.float64)
    per_seed_m30 = np.zeros((2, B), dtype=np.float64)
    per_seed_r20 = np.zeros((2, B), dtype=np.float64)
    per_seed_avgr = np.zeros((2, B), dtype=np.float64)

    for half_idx, a_is_p0 in enumerate((True, False)):
        torch.manual_seed(seeds[0] + 10007 * (half_idx + 1))
        env = btdb_env.VecOffsideEnv(
            DATA_DIR, B, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [MAP_PATH], 0, True, False, seeds[0]
        )
        # Only disable env-wide if BOTH disable reserve; otherwise enforce per-player via mask!
        env.set_disable_reserve(disable_res_a and disable_res_b)
        env.set_wait1_only(False)

        with torch.no_grad():
            cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
            cf_g = torch.from_numpy(cf_np).to(device, dtype=amp_dtype)
            cxy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)
            m0, dr0 = (model_a, disable_res_a) if a_is_p0 else (model_b, disable_res_b)
            m1, dr1 = (model_b, disable_res_b) if a_is_p0 else (model_a, disable_res_a)
            ok0 = m0.encode_oracle_static_keys(cf_g)
            ok1 = m1.encode_oracle_static_keys(cf_g)

        obs0_np = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
        tm0_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
        pm0_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand0_np = np.empty((B, 3, 2), dtype=np.uint64)
        obs1_np = np.empty((B, V5_P1_COMPACT_DIM), dtype=np.uint16)
        tm1_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
        pm1_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand1_np = np.empty((B, 3, 2), dtype=np.uint64)
        rew_np = np.empty((B,), dtype=np.float32)
        done_np = np.empty((B,), dtype=np.float32)
        rnd_np = np.ones((B,), dtype=np.int32)
        win_np = np.empty((B,), dtype=np.int32)
        aw0_np = np.ones((B,), dtype=np.uint8)
        dt0_np = np.ones((B,), dtype=np.uint8)
        aw1_np = np.ones((B,), dtype=np.uint8)
        dt1_np = np.ones((B,), dtype=np.uint8)
        mids_np = np.empty((B,), dtype=np.int64)

        env.reset_v5_into_bf16(
            obs0_np, tm0_np, pm0_np, place_mode="oracle_ptr", cand_bits_p0=cand0_np,
            obs_p1=obs1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=cand1_np, map_ids=mids_np,
        )
        env.reseed_env_opponents(seeds)
        max_r_arr = np.ones((B,), dtype=np.int32)
        h0 = m0.init_hidden(B, device, dtype=amp_dtype)
        h1 = m1.init_hidden(B, device, dtype=amp_dtype)
        finished = np.zeros(B, dtype=bool)
        tel_a = V5BatchTelemetry(B)
        hw = hd = hl = 0
        max_steps = (MAX_TICKS // FRAME_SKIP) + 64

        with torch.no_grad():
            o0_priv = torch.from_numpy(obs0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o1_comp = torch.from_numpy(obs1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o1_priv = reconstruct_v5_p1_from_compact(o0_priv, o1_comp, v4_sw, tail_sw)

            for _ in range(max_steps):
                mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)

                tm0_g = torch.from_numpy(tm0_np).to(device, non_blocking=True)
                if dr0:
                    tm0_g[:, 18:24] = False
                pm0_g = torch.from_numpy(pm0_np.view(np.int32)).to(device, non_blocking=True)
                pb0_g = torch.from_numpy(cand0_np.view(np.int64)).to(device, non_blocking=True)
                aw0_b = aw0_np > 0
                aw0_g = torch.from_numpy(aw0_b).to(device, non_blocking=True)

                tm1_g = torch.from_numpy(tm1_np).to(device, non_blocking=True)
                if dr1:
                    tm1_g[:, 18:24] = False
                pm1_g = torch.from_numpy(pm1_np.view(np.int32)).to(device, non_blocking=True)
                pb1_g = torch.from_numpy(cand1_np.view(np.int64)).to(device, non_blocking=True)
                aw1_b = aw1_np > 0
                aw1_g = torch.from_numpy(aw1_b).to(device, non_blocking=True)

                out0 = act_v5_batch(
                    model=m0, env=env, player_idx=0, env_indices_np=None,
                    obs_actor_gpu=apply_v5_sim2real(o0_priv, v5_s2r_mask), obs_priv_gpu=None,
                    tmask_gpu=tm0_g, pmask_gpu=pm0_g, place_bits_gpu=pb0_g, map_ids_gpu=mi_g,
                    awake_mask_gpu=aw0_g, awake_mask_cpu=aw0_b, h=h0, hc=None,
                    bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
                    oracle_static_keys=ok0, oracle_cand_xy=cxy_g,
                    greedy=False, compute_logp=False, amp_dtype=amp_dtype,
                )
                out1 = act_v5_batch(
                    model=m1, env=env, player_idx=1, env_indices_np=None,
                    obs_actor_gpu=apply_v5_sim2real(o1_priv, v5_s2r_mask), obs_priv_gpu=None,
                    tmask_gpu=tm1_g, pmask_gpu=pm1_g, place_bits_gpu=pb1_g, map_ids_gpu=mi_g,
                    awake_mask_gpu=aw1_g, awake_mask_cpu=aw1_b, h=h1, hc=None,
                    bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
                    oracle_static_keys=ok1, oracle_cand_xy=cxy_g,
                    greedy=False, compute_logp=False, amp_dtype=amp_dtype,
                )
                h0, h1 = out0["h"], out1["h"]

                if a_is_p0:
                    tel_a.pre_step(o0_priv, out0["at_np"], out0["arg1_np"], ~finished, aw0_b)
                else:
                    tel_a.pre_step(o1_priv, out1["at_np"], out1["arg1_np"], ~finished, aw1_b)

                env.step_v5_into_bf16(
                    out0["at_np"], out0["arg1_np"], out0["arg2_np"],
                    out1["at_np"], out1["arg1_np"], out1["arg2_np"],
                    obs0_np, tm0_np, pm0_np, rew_np, done_np, rnd_np, win_np, aw0_np, dt0_np,
                    place_mode="oracle_ptr", cand_bits_p0=cand0_np,
                    obs_p1=obs1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=cand1_np,
                    awake_p1=aw1_np, dt_p1=dt1_np, map_ids=mids_np,
                )

                o0_priv = torch.from_numpy(obs0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o1_comp = torch.from_numpy(obs1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o1_priv = reconstruct_v5_p1_from_compact(o0_priv, o1_comp, v4_sw, tail_sw)
                d_mask = done_np > 0.5

                tel_a.post_step(o0_priv if a_is_p0 else o1_priv, d_mask)

                act_np = ~finished
                max_r_arr[act_np] = np.maximum(max_r_arr[act_np], rnd_np[act_np])
                if d_mask.any():
                    just = d_mask & (~finished)
                    for i in np.flatnonzero(just):
                        finished[i] = True
                        tr = int(rnd_np[i])
                        mr = max(int(max_r_arr[i]), tr)
                        term_rounds_all.append(tr)
                        max_rounds_all.append(mr)
                        wc = int(win_np[i])
                        awc = wc if a_is_p0 else -wc
                        if awc > 0:
                            a_wins += 1; hw += 1; per_seed_score[half_idx, i] = 1.0
                        elif awc < 0:
                            a_losses += 1; hl += 1; per_seed_score[half_idx, i] = 0.0
                        else:
                            a_draws += 1; hd += 1; per_seed_score[half_idx, i] = 0.5
                        per_seed_ufp1[half_idx, i] = float(tel_a.counters["upg_farm_p1"][i])
                        per_seed_m20[half_idx, i] = float(tel_a.counters["net_max_20"][i])
                        per_seed_m30[half_idx, i] = float(tel_a.counters["net_max_30"][i])
                        per_seed_r20[half_idx, i] = 1.0 if mr >= 20 else 0.0
                        per_seed_avgr[half_idx, i] = float(tr)
                        for k in PER_GAME_STAT_KEYS:
                            stats_a[k].append(float(tel_a.counters[k][i]))
                    dg = torch.from_numpy(d_mask).to(device)
                    h0[:, dg, :] = 0.0
                    h1[:, dg, :] = 0.0
                if finished.all():
                    break

        assert finished.all(), f"Not all V5-vs-V5 games finished within {max_steps} steps"
        hist_a += tel_a.action_hist
        aw_tot_a += tel_a.total_awake
        seat_scores_pct.append(round(100.0 * (hw + 0.5 * hd) / max(hw + hd + hl, 1), 2))

    res = _summarize_cell(
        a_wins, a_draws, a_losses,
        0.5 * (per_seed_score[0] + per_seed_score[1]),
        0.5 * (per_seed_ufp1[0] + per_seed_ufp1[1]),
        0.5 * (per_seed_m20[0] + per_seed_m20[1]),
        0.5 * (per_seed_m30[0] + per_seed_m30[1]),
        0.5 * (per_seed_r20[0] + per_seed_r20[1]),
        0.5 * (per_seed_avgr[0] + per_seed_avgr[1]),
        term_rounds_all, max_rounds_all, stats_a, hist_a, aw_tot_a, boot_seed,
    )
    res["as_p0_pct"] = seat_scores_pct[0]
    res["as_p1_pct"] = seat_scores_pct[1]
    return res


def eval_v5_selfplay_distinct(
    model: Any,
    disable_res: bool,
    seeds: List[int],
    device: torch.device,
    amp_dtype: torch.dtype,
    v5_s2r_mask: torch.Tensor,
    boot_seed: int,
    batch_size: int = 200,
) -> Dict[str, Any]:
    """
    Self-play across `len(seeds)` (400) DISTINCT seeds with NO duplicate pairs.
    Reports P0 vs P1 W-D-L (seat symmetry check) and per-player averaged telemetry across BOTH
    seats on every seed (800 player-games across 400 distinct matches).
    """
    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)
    v4_sw, tail_sw = _make_v5_swap_cols(device)

    n_tot = len(seeds)
    p0_wins = draws = p1_wins = 0
    term_rounds_all: List[int] = []
    max_rounds_all: List[int] = []
    stats_all: Dict[str, List[float]] = {k: [] for k in PER_GAME_STAT_KEYS}
    hist_all = np.zeros((V5_NUM_TYPES,), dtype=np.int64)
    aw_tot = 0

    seed_scores = np.zeros(n_tot, dtype=np.float64)
    seed_ufp1 = np.zeros(n_tot, dtype=np.float64)
    seed_m20 = np.zeros(n_tot, dtype=np.float64)
    seed_m30 = np.zeros(n_tot, dtype=np.float64)
    seed_r20 = np.zeros(n_tot, dtype=np.float64)
    seed_avgr = np.zeros(n_tot, dtype=np.float64)

    for start in range(0, n_tot, batch_size):
        chunk = seeds[start : start + batch_size]
        B = len(chunk)
        torch.manual_seed(chunk[0] + 30011)
        env = btdb_env.VecOffsideEnv(
            DATA_DIR, B, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [MAP_PATH], 0, True, False, chunk[0]
        )
        env.set_disable_reserve(disable_res)
        env.set_wait1_only(False)

        with torch.no_grad():
            cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
            ok = model.encode_oracle_static_keys(torch.from_numpy(cf_np).to(device, dtype=amp_dtype))
            cxy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)

        obs0_np = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
        tm0_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
        pm0_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand0_np = np.empty((B, 3, 2), dtype=np.uint64)
        obs1_np = np.empty((B, V5_P1_COMPACT_DIM), dtype=np.uint16)
        tm1_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
        pm1_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand1_np = np.empty((B, 3, 2), dtype=np.uint64)
        rew_np = np.empty((B,), dtype=np.float32)
        done_np = np.empty((B,), dtype=np.float32)
        rnd_np = np.ones((B,), dtype=np.int32)
        win_np = np.empty((B,), dtype=np.int32)
        aw0_np = np.ones((B,), dtype=np.uint8)
        dt0_np = np.ones((B,), dtype=np.uint8)
        aw1_np = np.ones((B,), dtype=np.uint8)
        dt1_np = np.ones((B,), dtype=np.uint8)
        mids_np = np.empty((B,), dtype=np.int64)

        env.reset_v5_into_bf16(
            obs0_np, tm0_np, pm0_np, place_mode="oracle_ptr", cand_bits_p0=cand0_np,
            obs_p1=obs1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=cand1_np, map_ids=mids_np,
        )
        env.reseed_env_opponents(chunk)
        max_r_arr = np.ones((B,), dtype=np.int32)
        h0 = model.init_hidden(B, device, dtype=amp_dtype)
        h1 = model.init_hidden(B, device, dtype=amp_dtype)
        finished = np.zeros(B, dtype=bool)
        tel0 = V5BatchTelemetry(B)
        tel1 = V5BatchTelemetry(B)
        max_steps = (MAX_TICKS // FRAME_SKIP) + 64

        with torch.no_grad():
            o0_priv = torch.from_numpy(obs0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o1_comp = torch.from_numpy(obs1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o1_priv = reconstruct_v5_p1_from_compact(o0_priv, o1_comp, v4_sw, tail_sw)

            for _ in range(max_steps):
                mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
                tm0_g = torch.from_numpy(tm0_np).to(device, non_blocking=True)
                tm1_g = torch.from_numpy(tm1_np).to(device, non_blocking=True)
                if disable_res:
                    tm0_g[:, 18:24] = False
                    tm1_g[:, 18:24] = False
                pm0_g = torch.from_numpy(pm0_np.view(np.int32)).to(device, non_blocking=True)
                pb0_g = torch.from_numpy(cand0_np.view(np.int64)).to(device, non_blocking=True)
                aw0_b = aw0_np > 0
                aw0_g = torch.from_numpy(aw0_b).to(device, non_blocking=True)

                pm1_g = torch.from_numpy(pm1_np.view(np.int32)).to(device, non_blocking=True)
                pb1_g = torch.from_numpy(cand1_np.view(np.int64)).to(device, non_blocking=True)
                aw1_b = aw1_np > 0
                aw1_g = torch.from_numpy(aw1_b).to(device, non_blocking=True)

                out0 = act_v5_batch(
                    model=model, env=env, player_idx=0, env_indices_np=None,
                    obs_actor_gpu=apply_v5_sim2real(o0_priv, v5_s2r_mask), obs_priv_gpu=None,
                    tmask_gpu=tm0_g, pmask_gpu=pm0_g, place_bits_gpu=pb0_g, map_ids_gpu=mi_g,
                    awake_mask_gpu=aw0_g, awake_mask_cpu=aw0_b, h=h0, hc=None,
                    bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
                    oracle_static_keys=ok, oracle_cand_xy=cxy_g,
                    greedy=False, compute_logp=False, amp_dtype=amp_dtype,
                )
                out1 = act_v5_batch(
                    model=model, env=env, player_idx=1, env_indices_np=None,
                    obs_actor_gpu=apply_v5_sim2real(o1_priv, v5_s2r_mask), obs_priv_gpu=None,
                    tmask_gpu=tm1_g, pmask_gpu=pm1_g, place_bits_gpu=pb1_g, map_ids_gpu=mi_g,
                    awake_mask_gpu=aw1_g, awake_mask_cpu=aw1_b, h=h1, hc=None,
                    bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
                    oracle_static_keys=ok, oracle_cand_xy=cxy_g,
                    greedy=False, compute_logp=False, amp_dtype=amp_dtype,
                )
                h0, h1 = out0["h"], out1["h"]
                tel0.pre_step(o0_priv, out0["at_np"], out0["arg1_np"], ~finished, aw0_b)
                tel1.pre_step(o1_priv, out1["at_np"], out1["arg1_np"], ~finished, aw1_b)

                env.step_v5_into_bf16(
                    out0["at_np"], out0["arg1_np"], out0["arg2_np"],
                    out1["at_np"], out1["arg1_np"], out1["arg2_np"],
                    obs0_np, tm0_np, pm0_np, rew_np, done_np, rnd_np, win_np, aw0_np, dt0_np,
                    place_mode="oracle_ptr", cand_bits_p0=cand0_np,
                    obs_p1=obs1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=cand1_np,
                    awake_p1=aw1_np, dt_p1=dt1_np, map_ids=mids_np,
                )

                o0_priv = torch.from_numpy(obs0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o1_comp = torch.from_numpy(obs1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o1_priv = reconstruct_v5_p1_from_compact(o0_priv, o1_comp, v4_sw, tail_sw)
                d_mask = done_np > 0.5
                tel0.post_step(o0_priv, d_mask)
                tel1.post_step(o1_priv, d_mask)

                act_np = ~finished
                max_r_arr[act_np] = np.maximum(max_r_arr[act_np], rnd_np[act_np])
                if d_mask.any():
                    just = d_mask & (~finished)
                    for i in np.flatnonzero(just):
                        finished[i] = True
                        gi = start + int(i)
                        tr = int(rnd_np[i])
                        mr = max(int(max_r_arr[i]), tr)
                        term_rounds_all.append(tr)
                        max_rounds_all.append(mr)
                        wc = int(win_np[i])
                        if wc > 0:
                            p0_wins += 1; seed_scores[gi] = 1.0
                        elif wc < 0:
                            p1_wins += 1; seed_scores[gi] = 0.0
                        else:
                            draws += 1; seed_scores[gi] = 0.5
                        seed_ufp1[gi] = 0.5 * (tel0.counters["upg_farm_p1"][i] + tel1.counters["upg_farm_p1"][i])
                        seed_m20[gi] = 0.5 * (tel0.counters["net_max_20"][i] + tel1.counters["net_max_20"][i])
                        seed_m30[gi] = 0.5 * (tel0.counters["net_max_30"][i] + tel1.counters["net_max_30"][i])
                        seed_r20[gi] = 1.0 if mr >= 20 else 0.0
                        seed_avgr[gi] = float(tr)
                        for k in PER_GAME_STAT_KEYS:
                            stats_all[k].append(float(tel0.counters[k][i]))
                            stats_all[k].append(float(tel1.counters[k][i]))
                    dg = torch.from_numpy(d_mask).to(device)
                    h0[:, dg, :] = 0.0
                    h1[:, dg, :] = 0.0
                if finished.all():
                    break

        assert finished.all(), f"Not all self-play games finished within {max_steps} steps"
        hist_all += tel0.action_hist + tel1.action_hist
        aw_tot += tel0.total_awake + tel1.total_awake

    res = _summarize_cell(
        p0_wins, draws, p1_wins,
        seed_scores, seed_ufp1, seed_m20, seed_m30, seed_r20, seed_avgr,
        term_rounds_all, max_rounds_all, stats_all, hist_all, aw_tot, boot_seed,
    )
    res["draw_pct"] = round(100.0 * draws / max(n_tot, 1), 2)
    return res


def eval_v5_vs_v4_mirrored(
    v5_model: Any,
    disable_res: bool,
    v4_model: Any,
    seeds: List[int],
    device: torch.device,
    amp_dtype: torch.dtype,
    v5_s2r_mask: torch.Tensor,
    v4_s2r_mask: torch.Tensor,
    boot_seed: int,
) -> Dict[str, Any]:
    """Mirrored 2 x len(seeds) V5-vs-V4 eval via `step_mixed_v4_v5_into_bf16`."""
    B = len(seeds)
    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)

    v5_wins = draws = v4_wins = 0
    term_rounds_all: List[int] = []
    max_rounds_all: List[int] = []
    stats_all: Dict[str, List[float]] = {k: [] for k in PER_GAME_STAT_KEYS}
    hist_all = np.zeros((V5_NUM_TYPES,), dtype=np.int64)
    aw_tot = 0
    seat_scores_pct: List[float] = []

    per_seed_score = np.zeros((2, B), dtype=np.float64)
    per_seed_ufp1 = np.zeros((2, B), dtype=np.float64)
    per_seed_m20 = np.zeros((2, B), dtype=np.float64)
    per_seed_m30 = np.zeros((2, B), dtype=np.float64)
    per_seed_r20 = np.zeros((2, B), dtype=np.float64)
    per_seed_avgr = np.zeros((2, B), dtype=np.float64)

    for half_idx, v5_is_p0 in enumerate((True, False)):
        torch.manual_seed(seeds[0] + 20011 * (half_idx + 1))
        env = btdb_env.VecOffsideEnv(
            DATA_DIR, B, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [MAP_PATH], 0, True, False, seeds[0]
        )
        env.set_disable_reserve(disable_res)
        env.set_wait1_only(False)

        with torch.no_grad():
            sp_tab = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
            v4_k_table = v4_model.encode_coarse_table(sp_tab)
            cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
            ok = v5_model.encode_oracle_static_keys(torch.from_numpy(cf_np).to(device, dtype=amp_dtype))
            cxy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)

        obs0_np = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
        tm0_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
        pm0_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand0_np = np.empty((B, 3, 2), dtype=np.uint64)
        obs1_np = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
        tm1_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
        pm1_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand1_np = np.empty((B, 3, 2), dtype=np.uint64)
        v4_tm_np = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
        rew_np = np.empty((B,), dtype=np.float32)
        done_np = np.empty((B,), dtype=np.float32)
        rnd_np = np.ones((B,), dtype=np.int32)
        win_np = np.empty((B,), dtype=np.int32)
        aw0_np = np.ones((B,), dtype=np.uint8)
        aw1_np = np.ones((B,), dtype=np.uint8)
        mids_np = np.empty((B,), dtype=np.int64)

        env.reset_v5_into_bf16(
            obs0_np, tm0_np, pm0_np, place_mode="oracle_ptr", cand_bits_p0=cand0_np,
            obs_p1=obs1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, cand_bits_p1=cand1_np, map_ids=mids_np,
        )
        env.reseed_env_opponents(seeds)
        max_r_arr = np.ones((B,), dtype=np.int32)
        h_v5 = v5_model.init_hidden(B, device, dtype=amp_dtype)
        h_v4 = v4_model.init_hidden(B, device, dtype=amp_dtype)
        finished = np.zeros(B, dtype=bool)
        tel_v5 = V5BatchTelemetry(B)
        v5_pi = 0 if v5_is_p0 else 1
        v4_pi = 1 if v5_is_p0 else 0
        hw = hd = hl = 0
        max_steps = (MAX_TICKS // FRAME_SKIP) + 64

        with torch.no_grad():
            o0_priv = torch.from_numpy(obs0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            o1_priv = torch.from_numpy(obs1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)

            for _ in range(max_steps):
                mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
                o_v5_priv = o0_priv if v5_is_p0 else o1_priv
                o_v4_priv = o1_priv if v5_is_p0 else o0_priv

                tm_v5_g = torch.from_numpy(tm0_np if v5_is_p0 else tm1_np).to(device, non_blocking=True)
                if disable_res:
                    tm_v5_g[:, 18:24] = False
                pm_v5_g = torch.from_numpy((pm0_np if v5_is_p0 else pm1_np).view(np.int32)).to(device, non_blocking=True)
                pb_v5_g = torch.from_numpy((cand0_np if v5_is_p0 else cand1_np).view(np.int64)).to(device, non_blocking=True)
                aw_v5_b = (aw0_np if v5_is_p0 else aw1_np) > 0
                aw_v5_g = torch.from_numpy(aw_v5_b).to(device, non_blocking=True)

                out_v5 = act_v5_batch(
                    model=v5_model, env=env, player_idx=v5_pi, env_indices_np=None,
                    obs_actor_gpu=apply_v5_sim2real(o_v5_priv, v5_s2r_mask), obs_priv_gpu=None,
                    tmask_gpu=tm_v5_g, pmask_gpu=pm_v5_g, place_bits_gpu=pb_v5_g, map_ids_gpu=mi_g,
                    awake_mask_gpu=aw_v5_g, awake_mask_cpu=aw_v5_b, h=h_v5, hc=None,
                    bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
                    oracle_static_keys=ok, oracle_cand_xy=cxy_g,
                    greedy=False, compute_logp=False, amp_dtype=amp_dtype,
                )
                h_v5 = out_v5["h"]
                tel_v5.pre_step(o_v5_priv, out_v5["at_np"], out_v5["arg1_np"], ~finished, aw_v5_b)

                # Native V4 inference (Fix #2 mask_legacy_action_types applied inside act_spatial_batch!)
                o_v4_act = apply_v4_sim2real(v5_obs_to_v4_obs(o_v4_priv), v4_s2r_mask)
                env.get_spatial_type_masks_into(v4_pi, v4_tm_np)
                v4_tm_g = torch.from_numpy(v4_tm_np).to(device, non_blocking=True)
                at4, ac4, af4, _, _, _, _, _, h_v4, _, _ = act_spatial_batch(
                    v4_model, env, v4_pi, None, o_v4_act, v4_tm_g, None, mi_g,
                    v4_k_table, h_v4, bm64, greedy=False, amp_dtype=amp_dtype,
                )

                if v5_is_p0:
                    at0, a10, a20 = out_v5["at_np"], out_v5["arg1_np"], out_v5["arg2_np"]
                    at1, a11, a21 = at4, ac4, af4
                else:
                    at0, a10, a20 = at4, ac4, af4
                    at1, a11, a21 = out_v5["at_np"], out_v5["arg1_np"], out_v5["arg2_np"]

                env.step_mixed_v4_v5_into_bf16(
                    v5_is_p0, (not v5_is_p0),
                    at0, a10, a20, at1, a11, a21,
                    obs0_np, tm0_np, pm0_np, obs1_np, tm1_np, pm1_np,
                    rew_np, done_np, rnd_np, win_np, aw0_np, aw1_np,
                    place_mode="oracle_ptr", cand_bits_p0=cand0_np, cand_bits_p1=cand1_np, map_ids=mids_np,
                )

                o0_priv = torch.from_numpy(obs0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o1_priv = torch.from_numpy(obs1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                d_mask = done_np > 0.5
                tel_v5.post_step(o0_priv if v5_is_p0 else o1_priv, d_mask)

                act_np = ~finished
                max_r_arr[act_np] = np.maximum(max_r_arr[act_np], rnd_np[act_np])
                if d_mask.any():
                    just = d_mask & (~finished)
                    for i in np.flatnonzero(just):
                        finished[i] = True
                        tr = int(rnd_np[i])
                        mr = max(int(max_r_arr[i]), tr)
                        term_rounds_all.append(tr)
                        max_rounds_all.append(mr)
                        wc = int(win_np[i])
                        v5_wc = wc if v5_is_p0 else -wc
                        if v5_wc > 0:
                            v5_wins += 1; hw += 1; per_seed_score[half_idx, i] = 1.0
                        elif v5_wc < 0:
                            v4_wins += 1; hl += 1; per_seed_score[half_idx, i] = 0.0
                        else:
                            draws += 1; hd += 1; per_seed_score[half_idx, i] = 0.5
                        per_seed_ufp1[half_idx, i] = float(tel_v5.counters["upg_farm_p1"][i])
                        per_seed_m20[half_idx, i] = float(tel_v5.counters["net_max_20"][i])
                        per_seed_m30[half_idx, i] = float(tel_v5.counters["net_max_30"][i])
                        per_seed_r20[half_idx, i] = 1.0 if mr >= 20 else 0.0
                        per_seed_avgr[half_idx, i] = float(tr)
                        for k in PER_GAME_STAT_KEYS:
                            stats_all[k].append(float(tel_v5.counters[k][i]))
                    dg = torch.from_numpy(d_mask).to(device)
                    h_v5[:, dg, :] = 0.0
                    h_v4[:, dg, :] = 0.0
                if finished.all():
                    break

        assert finished.all(), f"Not all V5-vs-V4 games finished within {max_steps} steps"
        hist_all += tel_v5.action_hist
        aw_tot += tel_v5.total_awake
        seat_scores_pct.append(round(100.0 * (hw + 0.5 * hd) / max(hw + hd + hl, 1), 2))

    res = _summarize_cell(
        v5_wins, draws, v4_wins,
        0.5 * (per_seed_score[0] + per_seed_score[1]),
        0.5 * (per_seed_ufp1[0] + per_seed_ufp1[1]),
        0.5 * (per_seed_m20[0] + per_seed_m20[1]),
        0.5 * (per_seed_m30[0] + per_seed_m30[1]),
        0.5 * (per_seed_r20[0] + per_seed_r20[1]),
        0.5 * (per_seed_avgr[0] + per_seed_avgr[1]),
        term_rounds_all, max_rounds_all, stats_all, hist_all, aw_tot, boot_seed,
    )
    res["as_p0_pct"] = seat_scores_pct[0]
    res["as_p1_pct"] = seat_scores_pct[1]
    return res


def eval_v5_vs_bot_seeded(
    model: Any,
    disable_res: bool,
    bot_mode: int,
    seeds: List[int],
    device: torch.device,
    amp_dtype: torch.dtype,
    v5_s2r_mask: torch.Tensor,
    boot_seed: int,
) -> Dict[str, Any]:
    B = len(seeds)
    torch.manual_seed(seeds[0] + bot_mode * 31)
    env = btdb_env.VecOffsideEnv(
        DATA_DIR, B, FRAME_SKIP, MAX_TICKS, bot_mode, 0.0, False, [MAP_PATH], 0, True, False, seeds[0]
    )
    env.set_disable_reserve(disable_res)
    env.set_wait1_only(False)

    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)

    with torch.no_grad():
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        ok = model.encode_oracle_static_keys(torch.from_numpy(cf_np).to(device, dtype=amp_dtype))
        cxy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)

    obs_np = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
    tm_np = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
    pm_np = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand_np = np.empty((B, 3, 2), dtype=np.uint64)
    rew_np = np.empty((B,), dtype=np.float32)
    done_np = np.empty((B,), dtype=np.float32)
    rnd_np = np.ones((B,), dtype=np.int32)
    win_np = np.empty((B,), dtype=np.int32)
    aw_np = np.ones((B,), dtype=np.uint8)
    dt_np = np.ones((B,), dtype=np.uint8)
    mids_np = np.empty((B,), dtype=np.int64)

    env.reset_v5_into_bf16(obs_np, tm_np, pm_np, place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np)
    env.reseed_env_opponents(seeds)
    h = model.init_hidden(B, device, dtype=amp_dtype)

    finished = np.zeros(B, dtype=bool)
    tel = V5BatchTelemetry(B)
    max_r_arr = np.ones(B, dtype=np.int32)
    seed_scores = np.zeros(B, dtype=np.float64)
    seed_ufp1 = np.zeros(B, dtype=np.float64)
    seed_m20 = np.zeros(B, dtype=np.float64)
    seed_m30 = np.zeros(B, dtype=np.float64)
    seed_r20 = np.zeros(B, dtype=np.float64)
    seed_avgr = np.zeros(B, dtype=np.float64)
    stats_all: Dict[str, List[float]] = {k: [] for k in PER_GAME_STAT_KEYS}
    wins = draws = losses = 0
    term_rounds: List[int] = []
    max_rounds: List[int] = []
    max_steps = (MAX_TICKS // FRAME_SKIP) + 64

    with torch.no_grad():
        obs_priv = torch.from_numpy(obs_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        for _ in range(max_steps):
            tm_g = torch.from_numpy(tm_np).to(device, non_blocking=True)
            if disable_res:
                tm_g[:, 18:24] = False
            pm_g = torch.from_numpy(pm_np.view(np.int32)).to(device, non_blocking=True)
            pb_g = torch.from_numpy(cand_np.view(np.int64)).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
            aw_b = aw_np > 0
            aw_g = torch.from_numpy(aw_b).to(device, non_blocking=True)

            out = act_v5_batch(
                model=model, env=env, player_idx=0, env_indices_np=None,
                obs_actor_gpu=apply_v5_sim2real(obs_priv, v5_s2r_mask), obs_priv_gpu=None,
                tmask_gpu=tm_g, pmask_gpu=pm_g, place_bits_gpu=pb_g, map_ids_gpu=mi_g,
                awake_mask_gpu=aw_g, awake_mask_cpu=aw_b, h=h, hc=None,
                bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
                oracle_static_keys=ok, oracle_cand_xy=cxy_g,
                greedy=False, compute_logp=False, amp_dtype=amp_dtype,
            )
            h = out["h"]
            tel.pre_step(obs_priv, out["at_np"], out["arg1_np"], ~finished, aw_b)

            env.step_v5_into_bf16(
                out["at_np"], out["arg1_np"], out["arg2_np"],
                None, None, None,
                obs_np, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
                place_mode="oracle_ptr", cand_bits_p0=cand_np, map_ids=mids_np,
            )
            obs_priv = torch.from_numpy(obs_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            d_mask = done_np > 0.5
            tel.post_step(obs_priv, d_mask)

            act_np = ~finished
            max_r_arr[act_np] = np.maximum(max_r_arr[act_np], rnd_np[act_np])
            if d_mask.any():
                just = d_mask & (~finished)
                for i in np.flatnonzero(just):
                    finished[i] = True
                    tr = int(rnd_np[i])
                    mr = max(int(max_r_arr[i]), tr)
                    term_rounds.append(tr)
                    max_rounds.append(mr)
                    wc = int(win_np[i])
                    if wc > 0:
                        wins += 1; seed_scores[i] = 1.0
                    elif wc < 0:
                        losses += 1; seed_scores[i] = 0.0
                    else:
                        draws += 1; seed_scores[i] = 0.5
                    seed_ufp1[i] = float(tel.counters["upg_farm_p1"][i])
                    seed_m20[i] = float(tel.counters["net_max_20"][i])
                    seed_m30[i] = float(tel.counters["net_max_30"][i])
                    seed_r20[i] = 1.0 if mr >= 20 else 0.0
                    seed_avgr[i] = float(tr)
                    for k in PER_GAME_STAT_KEYS:
                        stats_all[k].append(float(tel.counters[k][i]))
                h[:, torch.from_numpy(d_mask).to(device), :] = 0.0
            if finished.all():
                break

    assert finished.all(), f"Not all bot games finished within {max_steps} steps"
    return _summarize_cell(
        wins, draws, losses, seed_scores, seed_ufp1, seed_m20, seed_m30, seed_r20, seed_avgr,
        term_rounds, max_rounds, stats_all, tel.action_hist, tel.total_awake, boot_seed,
    )


def _pool_cells_paired(cells: List[Dict[str, Any]], boot_seed: int) -> Dict[str, Any]:
    """Pools multiple cells evaluated on the EXACT SAME seed vector via paired-by-seed bootstrap."""
    wins = sum(c["wins"] for c in cells)
    draws = sum(c["draws"] for c in cells)
    losses = sum(c["losses"] for c in cells)
    n = sum(c["n"] for c in cells)
    sc_mat = np.mean([np.asarray(c["_seed_scores"], dtype=np.float64) for c in cells], axis=0)
    uf_mat = np.mean([np.asarray(c["_seed_upg_farm_p1"], dtype=np.float64) for c in cells], axis=0)
    m2_mat = np.mean([np.asarray(c["_seed_net_max_20"], dtype=np.float64) for c in cells], axis=0)
    m3_mat = np.mean([np.asarray(c["_seed_net_max_30"], dtype=np.float64) for c in cells], axis=0)
    r2_mat = np.mean([np.asarray(c["_seed_r20"], dtype=np.float64) for c in cells], axis=0)
    ar_mat = np.mean([np.asarray(c["_seed_avg_r"], dtype=np.float64) for c in cells], axis=0)
    score_pct, lo_pct, hi_pct = bootstrap_mean_ci(sc_mat, scale=100.0, boot_seed=boot_seed)

    def _avg_k(k: str) -> float:
        return float(np.mean([c[k] for c in cells]))

    tot_res_iss = sum(c["res_issued_per_g"] * c["n"] for c in cells)
    tot_res_comp = sum(c["res_completed_per_g"] * c["n"] for c in cells)

    return {
        "n": int(n),
        "n_seeds": int(sc_mat.shape[0]),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "wdl": f"{wins}-{draws}-{losses}",
        "score_pct": round(score_pct, 2),
        "ci_lo_pct": round(lo_pct, 2),
        "ci_hi_pct": round(hi_pct, 2),
        "avg_r": round(_avg_k("avg_r"), 2),
        "r20_pct": round(_avg_k("r20_pct"), 2),
        "upg_farm_p1": round(_avg_k("upg_farm_p1"), 3),
        "upg_farm_p1_direct": round(_avg_k("upg_farm_p1_direct"), 3),
        "upg_farm_p1_reserve": round(_avg_k("upg_farm_p1_reserve"), 3),
        "net_max_20": round(_avg_k("net_max_20"), 3),
        "net_max_30": round(_avg_k("net_max_30"), 3),
        "max_farms": round(_avg_k("max_farms"), 3),
        "smfc_acts": round(_avg_k("smfc_acts"), 3),
        "gz_acts": round(_avg_k("gz_acts"), 3),
        "tgt_per_g": round(_avg_k("tgt_per_g"), 2),
        "ace_per_g": round(_avg_k("ace_per_g"), 2),
        "tgt_pct": round(_avg_k("tgt_pct"), 2),
        "ace_pct": round(_avg_k("ace_pct"), 2),
        "res_action_share_pct": round(_avg_k("res_action_share_pct"), 2),
        "res_issued_per_g": round(_avg_k("res_issued_per_g"), 2),
        "res_completion_pct": round(100.0 * tot_res_comp / tot_res_iss, 1) if tot_res_iss > 0 else 0.0,
        "wait1_pct": round(_avg_k("wait1_pct"), 2),
        "wait4_pct": round(_avg_k("wait4_pct"), 2),
        "wait12_pct": round(_avg_k("wait12_pct"), 2),
        "_seed_scores": sc_mat.tolist(),
        "_seed_upg_farm_p1": uf_mat.tolist(),
        "_seed_net_max_20": m2_mat.tolist(),
        "_seed_net_max_30": m3_mat.tolist(),
        "_seed_r20": r2_mat.tolist(),
        "_seed_avg_r": ar_mat.tolist(),
    }


def _paired_arm_comparison(
    on_cells: List[Dict[str, Any]],
    off_cells: List[Dict[str, Any]],
    boot_seed: int,
) -> Dict[str, Any]:
    """Computes paired-by-seed bootstrap 95% CIs for `(enable_reserve - disable_reserve)` pooled across s1 & s2."""
    on_sc = np.mean([np.asarray(c["_seed_scores"], dtype=np.float64) for c in on_cells], axis=0)
    off_sc = np.mean([np.asarray(c["_seed_scores"], dtype=np.float64) for c in off_cells], axis=0)
    on_uf = np.mean([np.asarray(c["_seed_upg_farm_p1"], dtype=np.float64) for c in on_cells], axis=0)
    off_uf = np.mean([np.asarray(c["_seed_upg_farm_p1"], dtype=np.float64) for c in off_cells], axis=0)
    on_m2 = np.mean([np.asarray(c["_seed_net_max_20"], dtype=np.float64) for c in on_cells], axis=0)
    off_m2 = np.mean([np.asarray(c["_seed_net_max_20"], dtype=np.float64) for c in off_cells], axis=0)
    on_m3 = np.mean([np.asarray(c["_seed_net_max_30"], dtype=np.float64) for c in on_cells], axis=0)
    off_m3 = np.mean([np.asarray(c["_seed_net_max_30"], dtype=np.float64) for c in off_cells], axis=0)
    on_r2 = np.mean([np.asarray(c["_seed_r20"], dtype=np.float64) for c in on_cells], axis=0)
    off_r2 = np.mean([np.asarray(c["_seed_r20"], dtype=np.float64) for c in off_cells], axis=0)
    on_ar = np.mean([np.asarray(c["_seed_avg_r"], dtype=np.float64) for c in on_cells], axis=0)
    off_ar = np.mean([np.asarray(c["_seed_avg_r"], dtype=np.float64) for c in off_cells], axis=0)

    return {
        "delta_wr_pp": bootstrap_paired_diff_ci(on_sc, off_sc, scale=100.0, boot_seed=boot_seed + 1),
        "delta_upg_farm_p1": bootstrap_paired_diff_ci(on_uf, off_uf, scale=1.0, boot_seed=boot_seed + 2),
        "delta_net_max_20": bootstrap_paired_diff_ci(on_m2, off_m2, scale=1.0, boot_seed=boot_seed + 3),
        "delta_net_max_30": bootstrap_paired_diff_ci(on_m3, off_m3, scale=1.0, boot_seed=boot_seed + 4),
        "delta_r20_pp": bootstrap_paired_diff_ci(on_r2, off_r2, scale=100.0, boot_seed=boot_seed + 5),
        "delta_avg_r": bootstrap_paired_diff_ci(on_ar, off_ar, scale=1.0, boot_seed=boot_seed + 6),
    }


# =============================================================================
# Stage 3: Full Evaluation Suite (Resumable per Section)
# =============================================================================

def run_full_eval(train_summaries: Dict[str, Dict[str, Any]], force_eval: bool = False) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    v5_s2r = build_v5_sim2real_mask(V5_OBS_DIM, device, amp_dtype)
    v4_s2r = build_v4_sim2real_mask(V4_OBS_DIM, device, amp_dtype)

    # Load all 4 trained V5 models
    v5_models: Dict[str, Any] = {}
    v5_disable_res: Dict[str, bool] = {}
    for spec in RUN_SPECS:
        nm = spec["name"]
        p = REPO_ROOT / train_summaries[nm]["ckpt_path"]
        m, ck = load_v5_model(str(p), device, expected_sim_hash=EXPECTED_SIM_HASH, allow_hash_mismatch=False)
        m = m.to(device=device, dtype=amp_dtype).eval()
        if device.type == "cuda":
            m.gru.flatten_parameters()
            m.critic_gru.flatten_parameters()
        v5_models[nm] = m
        v5_disable_res[nm] = bool(ck.get("disable_reserve", not spec["enable_reserve"]))
        assert v5_disable_res[nm] == (not spec["enable_reserve"])

    ckpt_sig = {nm: train_summaries[nm]["ckpt_sha256"] for nm in v5_models}

    def _load_or_run(stage: str, fn) -> Dict[str, Any]:
        mp = _done_path(stage)
        if mp.exists() and not force_eval:
            cached = json.loads(mp.read_text(encoding="utf-8"))
            if cached.get("ckpt_sig") == ckpt_sig and cached.get("sim_hash") == EXPECTED_SIM_HASH:
                _log(f"[EVAL SKIP] `{stage}` loaded from cache")
                return cached["data"]
        t0 = time.perf_counter()
        data = fn()
        _write_json_atomic(mp, {"stage": stage, "sim_hash": EXPECTED_SIM_HASH, "ckpt_sig": ckpt_sig, "elapsed_s": round(time.perf_counter() - t0, 2), "data": data})
        _log(f"[EVAL DONE] `{stage}` in {time.perf_counter() - t0:.1f}s")
        return data

    # 1. Direct Paired H2H (`res_on` vs `res_off`: same-seed + cross-seed)
    def _eval_h2h() -> Dict[str, Any]:
        pairs = [
            ("res_on_s1_vs_res_off_s1", "res_on_s1", "res_off_s1", 41001),
            ("res_on_s2_vs_res_off_s2", "res_on_s2", "res_off_s2", 41002),
            ("res_on_s1_vs_res_off_s2", "res_on_s1", "res_off_s2", 41003),
            ("res_on_s2_vs_res_off_s1", "res_on_s2", "res_off_s1", 41004),
        ]
        out: Dict[str, Any] = {"pairs": {}}
        for label, a_nm, b_nm, bseed in pairs:
            res = eval_v5_vs_v5_mirrored(
                v5_models[a_nm], v5_disable_res[a_nm],
                v5_models[b_nm], v5_disable_res[b_nm],
                EVAL_H2H_SEEDS, device, amp_dtype, v5_s2r, boot_seed=bseed,
            )
            out["pairs"][label] = res
            _log(
                f"  [H2H] {label}: {res['wdl']} ({res['score_pct']:.2f}% [{res['ci_lo_pct']:.2f}, {res['ci_hi_pct']:.2f}]) "
                f"| AvgR={res['avg_r']:.1f} R20+={res['r20_pct']:.1f}% | UpgFP1={res['upg_farm_p1']:.3f} "
                f"Max20+={res['net_max_20']:.3f} Res={res['res_action_share_pct']:.1f}%(comp={res['res_completion_pct']:.1f}%)"
            )
        out["pooled_same_seed"] = _pool_cells_paired(
            [out["pairs"]["res_on_s1_vs_res_off_s1"], out["pairs"]["res_on_s2_vs_res_off_s2"]], boot_seed=41101
        )
        out["pooled_all_4"] = _pool_cells_paired(list(out["pairs"].values()), boot_seed=41102)
        return out

    h2h_data = _load_or_run("eval_h2h", _eval_h2h)

    # 2. Self-Play (`400` distinct seeds per model, no duplicate pairs)
    def _eval_selfplay() -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for idx, spec in enumerate(RUN_SPECS):
            nm = spec["name"]
            res = eval_v5_selfplay_distinct(
                v5_models[nm], v5_disable_res[nm], EVAL_SP_SEEDS, device, amp_dtype, v5_s2r, boot_seed=42001 + idx
            )
            out[nm] = res
            _log(
                f"  [SELF-PLAY 400g] {nm}: P0={res['wdl']} ({res['score_pct']:.1f}%, D={res['draw_pct']:.1f}%) "
                f"| AvgR={res['avg_r']:.1f} R20+={res['r20_pct']:.1f}% | UpgFP1={res['upg_farm_p1']:.3f} "
                f"(dir={res['upg_farm_p1_direct']:.3f}/res={res['upg_farm_p1_reserve']:.3f}) "
                f"Max20+={res['net_max_20']:.3f} Max30+={res['net_max_30']:.3f} "
                f"| Res={res['res_action_share_pct']:.1f}%(comp={res['res_completion_pct']:.1f}%) "
                f"W={res['wait1_pct']:.0f}/{res['wait4_pct']:.0f}/{res['wait12_pct']:.0f}% "
                f"Tgt={res['tgt_per_g']:.1f} Ace={res['ace_per_g']:.1f} SMFC={res['smfc_acts']:.2f} GZ={res['gz_acts']:.2f}"
            )
        return out

    sp_data = _load_or_run("eval_selfplay", _eval_selfplay)

    # 3 & 4. V4 Opponents (In-Pool + Strictly Held-Out / Benchmark-Only)
    def _load_v4_models(opp_list: List[Tuple[str, Path]]) -> Dict[str, Any]:
        loaded = {}
        for opp_nm, opp_path in opp_list:
            m4, ck4 = load_spatial_model(
                str(opp_path), device, expected_sim_hash=EXPECTED_SIM_HASH, allow_hash_mismatch=True
            )
            assert bool(ck4.get("sim2real", False)), f"V4 eval opp missing sim2real=True: {opp_path}"
            m4 = m4.to(device=device, dtype=amp_dtype).eval()
            if device.type == "cuda":
                m4.gru.flatten_parameters()
            loaded[opp_nm] = m4
        return loaded

    def _eval_v4_group(opp_list: List[Tuple[str, Path]], base_boot_seed: int, tag: str) -> Dict[str, Any]:
        v4_loaded = _load_v4_models(opp_list)
        out: Dict[str, Any] = {"by_model": {}, "pooled_by_model": {}}
        for m_idx, spec in enumerate(RUN_SPECS):
            nm = spec["name"]
            out["by_model"][nm] = {}
            cells: List[Dict[str, Any]] = []
            for o_idx, (opp_nm, _) in enumerate(opp_list):
                res = eval_v5_vs_v4_mirrored(
                    v5_models[nm], v5_disable_res[nm], v4_loaded[opp_nm],
                    EVAL_H2H_SEEDS, device, amp_dtype, v5_s2r, v4_s2r,
                    boot_seed=base_boot_seed + m_idx * 100 + o_idx,
                )
                out["by_model"][nm][opp_nm] = res
                cells.append(res)
                _log(
                    f"  [{tag}] {nm} vs {opp_nm}: {res['wdl']} ({res['score_pct']:.2f}% [{res['ci_lo_pct']:.2f}, {res['ci_hi_pct']:.2f}]) "
                    f"| AvgR={res['avg_r']:.1f} R20+={res['r20_pct']:.1f}% UpgFP1={res['upg_farm_p1']:.3f} "
                    f"Max20+={res['net_max_20']:.3f} Res={res['res_action_share_pct']:.1f}%(comp={res['res_completion_pct']:.1f}%)"
                )
            # For held-out group, pool strictly held-out V4 (excluding benchmark-only baked_W) separately!
            if tag == "HELD-OUT-V4":
                strict_cells = [out["by_model"][nm][k] for k in ("c3_t128_fork25", "c3_post_e2_cross_t128")]
                out["pooled_by_model"][nm] = _pool_cells_paired(strict_cells, boot_seed=base_boot_seed + 900 + m_idx)
            else:
                out["pooled_by_model"][nm] = _pool_cells_paired(cells, boot_seed=base_boot_seed + 900 + m_idx)
        return out

    v4_in_pool = _load_or_run("eval_v4_in_pool", lambda: _eval_v4_group(IN_POOL_V4_EVAL, 43000, "IN-POOL-V4"))
    v4_held_out = _load_or_run("eval_v4_held_out", lambda: _eval_v4_group(HELD_OUT_V4_EVAL, 44000, "HELD-OUT-V4"))

    # 5. 10-Bot Gauntlet (`200` games/bot = `2,000` games/model)
    def _eval_bots() -> Dict[str, Any]:
        bots = [BOT_MODE_REGISTRY[b.lower()] for b in DEFAULT_BOT_POOL]
        out: Dict[str, Any] = {"by_model": {}, "pooled_by_model": {}}
        for m_idx, spec in enumerate(RUN_SPECS):
            nm = spec["name"]
            out["by_model"][nm] = {}
            cells: List[Dict[str, Any]] = []
            for b_idx, (b_label, b_mode) in enumerate(bots):
                res = eval_v5_vs_bot_seeded(
                    v5_models[nm], v5_disable_res[nm], b_mode, EVAL_H2H_SEEDS,
                    device, amp_dtype, v5_s2r, boot_seed=45000 + m_idx * 100 + b_idx,
                )
                out["by_model"][nm][b_label] = res
                cells.append(res)
            pooled = _pool_cells_paired(cells, boot_seed=45900 + m_idx)
            out["pooled_by_model"][nm] = pooled
            _log(
                f"  [10-BOT 2000g] {nm}: {pooled['wdl']} ({pooled['score_pct']:.2f}% [{pooled['ci_lo_pct']:.2f}, {pooled['ci_hi_pct']:.2f}]) "
                f"| AvgR={pooled['avg_r']:.1f} R20+={pooled['r20_pct']:.1f}% UpgFP1={pooled['upg_farm_p1']:.3f} "
                f"Max20+={pooled['net_max_20']:.3f} Res={pooled['res_action_share_pct']:.1f}%(comp={pooled['res_completion_pct']:.1f}%)"
            )
        return out

    bot_data = _load_or_run("eval_10bot", _eval_bots)

    # 6. Paired Arm Comparison (`enable_reserve - disable_reserve`, pooled across both seeds s1 & s2)
    paired_summary: Dict[str, Any] = {
        "direct_h2h_same_seed": {
            "wdl": h2h_data["pooled_same_seed"]["wdl"],
            "score_pct": h2h_data["pooled_same_seed"]["score_pct"],
            "ci_lo_pct": h2h_data["pooled_same_seed"]["ci_lo_pct"],
            "ci_hi_pct": h2h_data["pooled_same_seed"]["ci_hi_pct"],
            "delta_vs_50_pp": round(h2h_data["pooled_same_seed"]["score_pct"] - 50.0, 2),
        },
        "direct_h2h_all_4": {
            "wdl": h2h_data["pooled_all_4"]["wdl"],
            "score_pct": h2h_data["pooled_all_4"]["score_pct"],
            "ci_lo_pct": h2h_data["pooled_all_4"]["ci_lo_pct"],
            "ci_hi_pct": h2h_data["pooled_all_4"]["ci_hi_pct"],
            "delta_vs_50_pp": round(h2h_data["pooled_all_4"]["score_pct"] - 50.0, 2),
        },
        "selfplay": _paired_arm_comparison(
            [sp_data["res_on_s1"], sp_data["res_on_s2"]],
            [sp_data["res_off_s1"], sp_data["res_off_s2"]],
            boot_seed=46000,
        ),
        "v4_in_pool": _paired_arm_comparison(
            [v4_in_pool["pooled_by_model"]["res_on_s1"], v4_in_pool["pooled_by_model"]["res_on_s2"]],
            [v4_in_pool["pooled_by_model"]["res_off_s1"], v4_in_pool["pooled_by_model"]["res_off_s2"]],
            boot_seed=46100,
        ),
        "v4_held_out_strict": _paired_arm_comparison(
            [v4_held_out["pooled_by_model"]["res_on_s1"], v4_held_out["pooled_by_model"]["res_on_s2"]],
            [v4_held_out["pooled_by_model"]["res_off_s1"], v4_held_out["pooled_by_model"]["res_off_s2"]],
            boot_seed=46200,
        ),
        "v4_baked_w_bench": _paired_arm_comparison(
            [v4_held_out["by_model"]["res_on_s1"]["baked_W (bench)"], v4_held_out["by_model"]["res_on_s2"]["baked_W (bench)"]],
            [v4_held_out["by_model"]["res_off_s1"]["baked_W (bench)"], v4_held_out["by_model"]["res_off_s2"]["baked_W (bench)"]],
            boot_seed=46300,
        ),
        "ten_bot_gauntlet": _paired_arm_comparison(
            [bot_data["pooled_by_model"]["res_on_s1"], bot_data["pooled_by_model"]["res_on_s2"]],
            [bot_data["pooled_by_model"]["res_off_s1"], bot_data["pooled_by_model"]["res_off_s2"]],
            boot_seed=46400,
        ),
    }

    return {
        "h2h": h2h_data,
        "selfplay": sp_data,
        "v4_in_pool": v4_in_pool,
        "v4_held_out": v4_held_out,
        "ten_bot": bot_data,
        "paired_comparison": paired_summary,
    }


# =============================================================================
# Stage 4: Markdown & JSON Scorecard Writer (Zero Raw SPS!)
# =============================================================================

def _fmt_cell_metrics(c: Dict[str, Any]) -> str:
    return (
        f"{c['wdl']} | **{c['score_pct']:5.2f}%** [{c['ci_lo_pct']:.2f}, {c['ci_hi_pct']:.2f}] | "
        f"{c['avg_r']:.1f} | {c['r20_pct']:.1f}% | "
        f"{c['upg_farm_p1']:.3f} ({c['upg_farm_p1_direct']:.2f}/{c['upg_farm_p1_reserve']:.2f}) | "
        f"{c['net_max_20']:.3f} / {c['net_max_30']:.3f} | "
        f"{c['res_action_share_pct']:.1f}% ({c['res_completion_pct']:.0f}%) | "
        f"{c['wait1_pct']:.0f}/{c['wait4_pct']:.0f}/{c['wait12_pct']:.0f}% | "
        f"{c['tgt_per_g']:.1f} / {c['ace_per_g']:.1f}"
    )


def _fmt_delta(d: Dict[str, float], unit: str = "") -> str:
    return f"{d['mean_a']:.2f}{unit} vs {d['mean_b']:.2f}{unit} -> **{d['delta']:+.2f}{unit}** [{d['ci_lo']:+.2f}, {d['ci_hi']:+.2f}]"


def _fmt_delta3(d: Dict[str, float]) -> str:
    return f"{d['mean_a']:.3f} vs {d['mean_b']:.3f} -> **{d['delta']:+.3f}** [{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}]"


def write_scorecard(
    prov: Dict[str, str],
    v4_pool_shas: Dict[str, str],
    train_summaries: Dict[str, Dict[str, Any]],
    eval_data: Dict[str, Any],
    updates: int,
    rollout_cap_mult: float,
) -> Tuple[Path, Path]:
    pc = eval_data["paired_comparison"]
    h2h = eval_data["h2h"]
    sp = eval_data["selfplay"]
    v4_in = eval_data["v4_in_pool"]
    v4_ho = eval_data["v4_held_out"]
    bots = eval_data["ten_bot"]

    # Determine whether `enable_reserve` breaks the 0.00 UpgFarmP1 farming wall
    on_uf_vals = [
        sp["res_on_s1"]["upg_farm_p1"], sp["res_on_s2"]["upg_farm_p1"],
        v4_in["pooled_by_model"]["res_on_s1"]["upg_farm_p1"], v4_in["pooled_by_model"]["res_on_s2"]["upg_farm_p1"],
        bots["pooled_by_model"]["res_on_s1"]["upg_farm_p1"], bots["pooled_by_model"]["res_on_s2"]["upg_farm_p1"],
    ]
    off_uf_vals = [
        sp["res_off_s1"]["upg_farm_p1"], sp["res_off_s2"]["upg_farm_p1"],
        v4_in["pooled_by_model"]["res_off_s1"]["upg_farm_p1"], v4_in["pooled_by_model"]["res_off_s2"]["upg_farm_p1"],
        bots["pooled_by_model"]["res_off_s1"]["upg_farm_p1"], bots["pooled_by_model"]["res_off_s2"]["upg_farm_p1"],
    ]
    max_on_uf = max(on_uf_vals)
    max_off_uf = max(off_uf_vals)
    breaks_farm_wall = (
        pc["selfplay"]["delta_upg_farm_p1"]["ci_lo"] > 0.0
        and max_on_uf >= 0.10
    )

    lines: List[str] = [
        "# Matched 2-Seed Pure-RL V5 `enable_reserve` A/B Scorecard (`T=256`, Multi-Wait, `gae_lambda=0.998`, Fresh Init)",
        "",
        "## 1. Provenance & Exact Matched Config",
        f"- **Timestamp (UTC):** `{_utc_now()}` | **Git rev:** `{prov['git_rev']}`",
        f"- **Simulator:** `{prov['sim_physics_version']}` | **sim_hash:** `{prov['sim_hash']}` | **V5 mask:** `{prov['v5_mask_version']}`",
        f"- **Oracle Cache:** `{prov['oracle_cache']}` (`sha256={prov['oracle_cache_sha256'][:12]}`)",
        f"- **Pure RL Verification:** Fresh init (no `--init-ckpt`), `--shaping 0.0`, `--search-every 0`, zero `baked_W` in training, zero logit hacks, `--sim2real`.",
        f"- **Shared Budget:** `--num-envs {TRAIN_NUM_ENVS}`, `--rollout-steps {TRAIN_ROLLOUT_STEPS}`, `--enable-multi-wait`, `--rollout-cap-mult {rollout_cap_mult}`, `--gamma {TRAIN_GAMMA}`, `--gae-lambda {TRAIN_GAE_LAMBDA}`, `--updates {updates}` (100% LR `{TRAIN_LR}->{TRAIN_LR_END}` & entropy `{TRAIN_ENT_COEF}->{TRAIN_ENT_COEF_END}` anneal, zero early cutoff).",
        f"- **League & V4 Sparring:** `--mode {TRAIN_MODE}`, `--pfsp-mode hard`, `--cycle-updates {TRAIN_CYCLE_UPDATES}` (isolated per-run `pool_<run>`), `--v4-league-frac {TRAIN_V4_LEAGUE_FRAC}`, `--v4-pfsp-ema-alpha {TRAIN_V4_PFSP_EMA_ALPHA}` with 4 clean V4 sparring models (`{', '.join(sorted(v4_pool_shas.keys()))}`; strictly holding out `c3_t128_fork25`, `c3_post_e2_cross_t128`, and `baked_W`).",
        f"- **Eval Protocol:** `200` fresh unused matched seeds `104001..104200` x `2` seats = `400` mirrored games/cell (`400` distinct seeds `104001..104400` for self-play; `200` games/bot = `2,000` games/model for 10-Bot Gauntlet), native `T=1.0`, `sim2real=True`, paired-by-seed bootstrap 95% CIs (`{BOOT_RESAMPLES}` resamples).",
        "",
        "## 2. Training Summary (All 4 Fresh-Init Runs)",
        "| Run | Arm | Seed | Upd | Wall (m) | Awake Dec | Macro Frames | Mean gs (s) | Mean T_act | Mean dt | Last WR% | Last R | Last W(1/4/12)% | Last F / Res / Tgt / Ace |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for spec in RUN_SPECS:
        t = train_summaries[spec["name"]]
        arm = "`enable_reserve`" if t["enable_reserve"] else "`disable_reserve`"
        w = t["last_wait_pct"]
        lines.append(
            f"| `{t['name']}` | {arm} | {t['seed']} | {t['updates']} | {t['wall_s']/60.0:.1f} | "
            f"{t['total_awake_decisions']:,} | {t['total_macro_frames']:,} | {t['mean_rollout_game_s']:.1f} | "
            f"{t['mean_t_act']:.1f} | {t['mean_dt']:.2f} | {t['last_train_wr_pct']:.1f}% | {t['last_train_avg_r']:.1f} | "
            f"{w[0]:.0f}/{w[1]:.0f}/{w[2]:.0f}% | "
            f"{t['last_farm_places_upd']} / {t['last_reserve_upd']} / {t['last_set_target_upd']} / {t['last_set_ace_upd']} |"
        )

    lines += [
        "",
        "## 3. Executive Paired Comparison (`enable_reserve - disable_reserve`, Pooled Across Seeds `s1` & `s2`)",
        f"- **Breaks `0.00` `UpgFarmP1` Farming Wall?** **{'YES' if breaks_farm_wall else 'NO'}** (max `UpgFarmP1/g` across suites: `enable_reserve={max_on_uf:.3f}` vs `disable_reserve={max_off_uf:.3f}`).",
        f"- **Direct H2H (`res_on` vs `res_off`, same-seed 800g):** `{pc['direct_h2h_same_seed']['wdl']}` -> **{pc['direct_h2h_same_seed']['score_pct']:.2f}%** [{pc['direct_h2h_same_seed']['ci_lo_pct']:.2f}%, {pc['direct_h2h_same_seed']['ci_hi_pct']:.2f}%] (`{pc['direct_h2h_same_seed']['delta_vs_50_pp']:+.2f} pp` vs 50%).",
        f"- **Direct H2H (`res_on` vs `res_off`, all 4 pairs 1,600g):** `{pc['direct_h2h_all_4']['wdl']}` -> **{pc['direct_h2h_all_4']['score_pct']:.2f}%** [{pc['direct_h2h_all_4']['ci_lo_pct']:.2f}%, {pc['direct_h2h_all_4']['ci_hi_pct']:.2f}%] (`{pc['direct_h2h_all_4']['delta_vs_50_pp']:+.2f} pp` vs 50%).",
        "",
        "| Suite | `ΔWR` (pp) [95% Paired CI] | `ΔUpgFarmP1/g` [95% CI] | `ΔNetMax2-0+` [95% CI] | `ΔNetMax3-0+` [95% CI] | `ΔR20+` (pp) [95% CI] | `ΔAvgR` [95% CI] |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    suite_rows = [
        ("Self-Play (400 distinct seeds)", pc["selfplay"]),
        ("In-Pool V4 (4 opps, 1,600g/arm)", pc["v4_in_pool"]),
        ("Strictly Held-Out V4 (2 opps, 800g/arm)", pc["v4_held_out_strict"]),
        ("Benchmark `baked_W` (400g/arm)", pc["v4_baked_w_bench"]),
        ("10-Bot Gauntlet (2,000g/arm)", pc["ten_bot_gauntlet"]),
    ]
    for label, d in suite_rows:
        lines.append(
            f"| {label} | {_fmt_delta(d['delta_wr_pp'], 'pp')} | {_fmt_delta3(d['delta_upg_farm_p1'])} | "
            f"{_fmt_delta3(d['delta_net_max_20'])} | {_fmt_delta3(d['delta_net_max_30'])} | "
            f"{_fmt_delta(d['delta_r20_pp'], 'pp')} | {_fmt_delta(d['delta_avg_r'], '')} |"
        )

    hdr_cols = (
        "| Matchup / Model | W-D-L | Score% [95% Boot CI] | AvgR | R20+% | UpgFarmP1 (dir/res) | "
        "NetMax 2-0+/3-0+ | Res% (Comp%) | W(1/4/12)% | Tgt/g / Ace/g |"
    )
    hdr_sep = "| :--- | :---: | :---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |"

    # Section 4: Direct Paired H2H
    lines += ["", "## 4. Direct Paired H2H (`res_on` vs `res_off`, 400 Mirrored Games/Pair)", hdr_cols, hdr_sep]
    for k in ("res_on_s1_vs_res_off_s1", "res_on_s2_vs_res_off_s2", "res_on_s1_vs_res_off_s2", "res_on_s2_vs_res_off_s1"):
        lines.append(f"| `{k}` | {_fmt_cell_metrics(h2h['pairs'][k])} |")
    lines.append(f"| **Pooled Same-Seed (800g)** | {_fmt_cell_metrics(h2h['pooled_same_seed'])} |")
    lines.append(f"| **Pooled All 4 Pairs (1,600g)** | {_fmt_cell_metrics(h2h['pooled_all_4'])} |")

    # Section 5: Self-Play (400 distinct seeds)
    lines += [
        "",
        "## 5. Self-Play (`400` Distinct Seeds `104001..104400`, Zero Duplicate Pairs)",
        "| Model | P0 W-D-L (Draw%) | AvgR | R20+% | UpgFarmP1/g (dir/res) | NetMax 2-0+/3-0+ | MaxFarms | Res% (Iss/g, Comp%, UpgComp%/PlComp%) | SMFC/g / GZ/g | W(1/4/12)% | Tgt/g / Ace/g (Tgt%/Ace%) |",
        "| :--- | :---: | ---: | ---: | :---: | :---: | ---: | :---: | :---: | :---: | :---: |",
    ]
    for spec in RUN_SPECS:
        c = sp[spec["name"]]
        lines.append(
            f"| `{spec['name']}` | {c['wdl']} ({c['draw_pct']:.1f}%) | {c['avg_r']:.1f} | {c['r20_pct']:.1f}% | "
            f"{c['upg_farm_p1']:.3f} ({c['upg_farm_p1_direct']:.2f}/{c['upg_farm_p1_reserve']:.2f}) | "
            f"{c['net_max_20']:.3f} / {c['net_max_30']:.3f} | {c['max_farms']:.2f} | "
            f"{c['res_action_share_pct']:.1f}% ({c['res_issued_per_g']:.1f}/g, {c['res_completion_pct']:.0f}%, "
            f"{c['res_upg_completion_pct']:.0f}%/{c['res_place_completion_pct']:.0f}%) | "
            f"{c['smfc_acts']:.2f} / {c['gz_acts']:.2f} | "
            f"{c['wait1_pct']:.0f}/{c['wait4_pct']:.0f}/{c['wait12_pct']:.0f}% | "
            f"{c['tgt_per_g']:.1f} / {c['ace_per_g']:.1f} ({c['tgt_pct']:.1f}%/{c['ace_pct']:.1f}%) |"
        )

    # Section 6: In-Pool V4 Opponents
    lines += ["", "## 6. In-Pool V4 Opponents (`400` Mirrored Games/Cell)", hdr_cols, hdr_sep]
    for spec in RUN_SPECS:
        nm = spec["name"]
        for opp_nm, _ in IN_POOL_V4_EVAL:
            lines.append(f"| `{nm}` vs `{opp_nm}` | {_fmt_cell_metrics(v4_in['by_model'][nm][opp_nm])} |")
        lines.append(f"| **`{nm}` In-Pool V4 Mean (1,600g)** | {_fmt_cell_metrics(v4_in['pooled_by_model'][nm])} |")

    # Section 7: Strictly Held-Out V4 Opponents + Benchmark-Only baked_W
    lines += ["", "## 7. Strictly Held-Out V4 Opponents & Benchmark-Only `baked_W` (`400` Mirrored Games/Cell)", hdr_cols, hdr_sep]
    for spec in RUN_SPECS:
        nm = spec["name"]
        for opp_nm, _ in HELD_OUT_V4_EVAL:
            lines.append(f"| `{nm}` vs `{opp_nm}` | {_fmt_cell_metrics(v4_ho['by_model'][nm][opp_nm])} |")
        lines.append(f"| **`{nm}` Strictly Held-Out V4 Mean (excl. `baked_W`, 800g)** | {_fmt_cell_metrics(v4_ho['pooled_by_model'][nm])} |")

    # Section 8: 10-Bot Gauntlet
    lines += ["", "## 8. 10-Bot Gauntlet (`200` Games/Bot = `2,000` Games/Model)", hdr_cols, hdr_sep]
    for spec in RUN_SPECS:
        nm = spec["name"]
        lines.append(f"| **`{nm}` 10-Bot Pooled (2,000g)** | {_fmt_cell_metrics(bots['pooled_by_model'][nm])} |")

    lines += ["", "### Per-Bot Score% Breakdown (`200` Games/Bot)"]
    b_hdr = "| Model | " + " | ".join(DEFAULT_BOT_POOL) + " | Mean |"
    b_sep = "| :--- | " + " | ".join(["---:"] * len(DEFAULT_BOT_POOL)) + " | ---: |"
    lines += [b_hdr, b_sep]
    for spec in RUN_SPECS:
        nm = spec["name"]
        vals = [f"{bots['by_model'][nm][b]['score_pct']:.1f}%" for b in DEFAULT_BOT_POOL]
        lines.append(f"| `{nm}` | " + " | ".join(vals) + f" | **{bots['pooled_by_model'][nm]['score_pct']:.2f}%** |")

    md_path = LOG_ROOT / "scorecard.md"
    json_path = LOG_ROOT / "scorecard.json"
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    report_json = {
        "timestamp_utc": _utc_now(),
        "provenance": prov,
        "config": {
            "updates": int(updates),
            "num_envs": TRAIN_NUM_ENVS,
            "rollout_steps": TRAIN_ROLLOUT_STEPS,
            "rollout_cap_mult": float(rollout_cap_mult),
            "gamma": TRAIN_GAMMA,
            "gae_lambda": TRAIN_GAE_LAMBDA,
            "mode": TRAIN_MODE,
            "cycle_updates": TRAIN_CYCLE_UPDATES,
            "v4_league_frac": TRAIN_V4_LEAGUE_FRAC,
            "v4_pfsp_ema_alpha": TRAIN_V4_PFSP_EMA_ALPHA,
            "ent_coef": TRAIN_ENT_COEF,
            "ent_coef_end": TRAIN_ENT_COEF_END,
            "sub_ent_mult": TRAIN_SUB_ENT_MULT,
            "lr": TRAIN_LR,
            "lr_end": TRAIN_LR_END,
            "shaping": 0.0,
            "search_every": 0,
            "v4_sparring_pool_shas": v4_pool_shas,
        },
        "breaks_farm_wall": bool(breaks_farm_wall),
        "training": train_summaries,
        "evaluation": _strip_private_arrays(eval_data),
    }
    _write_json_atomic(json_path, report_json)
    _log(f"[SCORECARD] Wrote {md_path} and {json_path}")
    return md_path, json_path


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Matched 2-Seed Pure-RL V5 enable_reserve A/B Runner")
    p.add_argument("--updates", type=int, default=DEFAULT_UPDATES, help="Aligned exact update count for all 4 runs")
    p.add_argument("--rollout-cap-mult", type=float, default=TRAIN_ROLLOUT_CAP_MULT)
    p.add_argument("--force-train", action="store_true", help="Ignore existing train .done markers")
    p.add_argument("--force-eval", action="store_true", help="Ignore existing eval .done markers")
    p.add_argument("--eval-only", action="store_true", help="Skip training and run eval on completed checkpoints")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    t_all = time.perf_counter()
    prov = _verify_environment()
    _log(
        f"[INIT] V5 enable_reserve A/B | git={prov['git_rev']} | sim={prov['sim_physics_version']} "
        f"({prov['sim_hash'][:12]}) | updates={args.updates} | cap_mult={args.rollout_cap_mult}"
    )
    v4_pool_shas = _prepare_v4_sparring_pool()

    train_summaries: Dict[str, Dict[str, Any]] = {}
    for spec in RUN_SPECS:
        nm = spec["name"]
        if args.eval_only:
            marker = _done_path(f"train_{nm}")
            if not marker.exists():
                raise FileNotFoundError(f"--eval-only specified but missing {marker}")
            train_summaries[nm] = json.loads(marker.read_text(encoding="utf-8"))
        else:
            train_summaries[nm] = run_single_training(
                sys.executable, spec, int(args.updates), float(args.rollout_cap_mult), force=bool(args.force_train)
            )

    eval_data = run_full_eval(train_summaries, force_eval=bool(args.force_eval))
    md_path, json_path = write_scorecard(
        prov, v4_pool_shas, train_summaries, eval_data, int(args.updates), float(args.rollout_cap_mult)
    )
    _log(f"[ALL DONE] Total wall={(time.perf_counter() - t_all)/60.0:.2f} min | {md_path} | {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
