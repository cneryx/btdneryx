"""
V4 Rush-Lock / R5-R15 Bridge Probe (2 Seeds on `btdb-sim-v2026.5-parity`).

Follows Section 4 & Open Call of `docs/research_audit_r6_v5_fixes_plan.md`:
  - Frozen physics: `sim_hash = 1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7`
    (`btdb-sim-v2026.5-parity`, `v4-mask-2026.5-ace2s-24sends`).
  - Pure RL only (`--shaping 0.0`, `--bc-kl-coef 0.0`, zero `baked_W` in training, zero logit hacks).
  - Rush-lock (`--rush-lock-until-round 18`) is ONLY a temporary Stage-1 training curriculum mask
    that anneals completely to `0%` full rules in Stage 2 (400+ full updates at 100% full rules).
  - All final evaluations run under 100% FULL AUTHENTIC `v2026.5` RULES (`rush_lock=0`),
    native `T=1.0/stoch`, `sim2real=True`, stateless per-env RNG, GRU reset per game,
    paired-by-seed bootstrap 95% CIs (5,000 resamples).

Stages (resumable via `.done_<stage>.json` under `logs/v4_rush_lock_probe/`):
  1. Stage 1 (2 independent seeds `s1=11101`, `s2=11102`):
       500 updates each (N=512, T=256, L=672 -> 86.0M learner transitions) with 100% rush-lock
       until R18 (`--rush-lock-until-round 18 --rush-lock-prob 1.0 --rush-lock-prob-end 1.0`),
       isolated 4-opp pool (`v4_macro_v1`, `c3_t256_fork25`, `c2_a_lam095`, `v4_psro_g3`).
       Followed by Stage-1 Gate Diagnostic (rush-locked R1 self-play on 200 distinct seeds).
  2. Stage 2 (2 independent seeds `s1=11201`, `s2=11202`):
       600 updates each (N=512, T=256, L=672 -> 103.2M learner transitions) initialized from each
       seed's Stage-1 checkpoint (exact `v2026.5` `sim_hash`). Anneals rush-lock `0.5 -> 0.0` over
       first 200 updates (`--rush-lock-anneal-updates 200`), then 400 updates at `0.0` (100% full rules).
       Isolated 8-opp pool (strictly holding out `c3_t128_fork25`, `c3_post_e2_cross_t128`, and `baked_W`).
  3. Part 3A — Full-Rules Eval (`rush_lock=0`) of ALL 4 checkpoints (`s1_stage1_locked`, `s2_stage1_locked`,
       `s1_stage2_unlocked`, `s2_stage2_unlocked`):
       - Self-play on 400 distinct seeds (`102001..102400`, zero duplicate pairs)
       - Stage-2 vs Stage-1 (and `s1_stage2` vs `s2_stage2`) on 200 mirrored seeds (`102001..102200`) x 2 = 400 games
       - 6 In-Pool V4 Opponents (`v4_macro_v1`, `exp_macro`, `exp_g3`, `v4_psro_g3`, `c3_t256_fork25`, `exp_v4_vs_v5_3c`)
       - Strictly Held-Out V4 Opponents (`c3_t128_fork25`, `c3_post_e2_cross_t128`) + `baked_W` canary (Fix #2 masked)
  4. Part 3B — Fresh Exploitability Check on the better Stage-2 seed (`85.2M` transitions = 650 upd x N=1024, T=128):
       2 fresh full-rules 650-update exploiters (`E1_self` + `E2_cross` from `c3_t256_fork25`),
       logging updates-to-90% WR + 400 mirrored games vs target, round histogram, and top sends.
  5. Writes `logs/v4_rush_lock_probe/scorecard.json` and `logs/v4_rush_lock_probe/scorecard.md`.
"""

from __future__ import annotations

import argparse
import collections
import datetime as _dt
import json
import os
import re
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
    OBS_GLOBAL_DIM,
    SPATIAL_NUM_TYPES,
    V4_MASK_VERSION,
    V4_OBS_DIM,
    V4_P1_COMPACT_DIM,
    SpatialDFAGruPolicy,
    _make_bit_masks_64,
    _make_v4_swap_cols,
    reconstruct_v4_p1_from_compact,
    apply_rush_lock_mask_inplace,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
    load_spatial_model,
    resolve_v4_rush_lock_indices,
)
from scripts.eval_decoding_ablation import _act_spatial_stateless
from scripts.eval_step0_calibration import (
    HEAD_P0_COARSE,
    HEAD_P0_FINE,
    HEAD_P0_TYPE,
    HEAD_P1_COARSE,
    HEAD_P1_FINE,
    HEAD_P1_TYPE,
    bootstrap_mean_across_opps,
    bootstrap_single_ci,
    spatial_temp_of,
)
from scripts.eval_teacher_transfer import (
    V4_ACTION_NAMES,
    git_short_rev,
    sha256_file,
)

# =============================================================================
# Frozen Constants & Canonical Paths
# =============================================================================

DATA_DIR = "data"
MAP_PATH = "data/maps/offside.toml"

EXPECTED_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"
EXPECTED_PHYSICS_VERSION = "btdb-sim-v2026.5-parity"
EXPECTED_MASK_VERSION = "v4-mask-2026.5-ace2s-24sends"

HASH_V2026_3 = "c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228"
HASH_V2026_4 = "f27207811e27c047313f4a43ca43daf1e2b7b95996af71b18ce0527c1ccd1abc"

CKPT_ROOT = Path("checkpoints_v4_rushlock")
LOG_ROOT = Path("logs/v4_rush_lock_probe")

STAGE1_UPDATES = 500
STAGE2_UPDATES = 600
STAGE2_ANNEAL_UPDATES = 200
TRAIN_NUM_ENVS = 512
TRAIN_ROLLOUT_STEPS = 256
TRAIN_EXPECTED_LEARNERS = 672

EXPLOITER_UPDATES = 650
EXP_NUM_ENVS = 1024
EXP_ROLLOUT_STEPS = 128

FRAME_SKIP = 6
MAX_TICKS = 20000

EVAL_H2H_SEED_BASE = 102001
EVAL_H2H_N_SEEDS = 200  # 102001..102200 x 2 seats = 400 mirrored games / cell
EVAL_SP_SEED_BASE = 102001
EVAL_SP_N_SEEDS = 400   # 102001..102400 = 400 DISTINCT seeds (no duplicate pairs!)
DIAG_LOCKED_SEED_BASE = 102501
DIAG_LOCKED_N_SEEDS = 200
BOOT_RESAMPLES = 5000

OWN_TOWERS_START = 220
OWN_TOWERS_END = 508
NUM_TOWER_SLOTS = 24
TOWER_FEAT_DIM = 12

IDX_PLACE_DART = V4_ACTION_NAMES.index("PlaceDart")
IDX_PLACE_FARM = V4_ACTION_NAMES.index("PlaceFarm")
IDX_PLACE_ACE = V4_ACTION_NAMES.index("PlaceAce")
IDX_UPG_FARM_P1 = V4_ACTION_NAMES.index("UpgFarmP1")
IDX_CYCLE_ACE = V4_ACTION_NAMES.index("CycleAcePath")
IDX_SMFC = V4_ACTION_NAMES.index("ActSMFC")
IDX_GZ = V4_ACTION_NAMES.index("ActGZ")
IDX_TB = V4_ACTION_NAMES.index("TowerBoost")
IDX_BB = V4_ACTION_NAMES.index("BloonBoost")
SEND_INDICES = [i for i, n in enumerate(V4_ACTION_NAMES) if n.startswith("Send")]

# Canonical external opponent checkpoints with explicit expected provenance
EXTERNAL_CKPTS: Dict[str, Dict[str, Any]] = {
    "v4_macro_v1": {
        "path": Path("checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt"),
        "expected_hash": HASH_V2026_3,
        "legacy_45": True,
    },
    "exp_macro": {
        "path": Path("checkpoints_macro_v1/exploiter_vs_macro_v1/spatial_latest.pt"),
        "expected_hash": HASH_V2026_3,
        "legacy_45": True,
    },
    "exp_g3": {
        "path": Path("checkpoints_psro/exp_g3/spatial_latest.pt"),
        "expected_hash": HASH_V2026_3,
        "legacy_45": True,
    },
    "v4_psro_g3": {
        "path": Path("checkpoints_psro/v4_psro_g3/spatial_latest.pt"),
        "expected_hash": HASH_V2026_3,
        "legacy_45": True,
    },
    "c3_t256_fork25": {
        "path": Path("checkpoints_phase2_c3/c3_t256_fork25/spatial_latest.pt"),
        "expected_hash": HASH_V2026_4,
        "legacy_45": False,
    },
    "c2_a_lam095": {
        "path": Path("checkpoints_phase2_c2/c2_a_lam095/spatial_latest.pt"),
        "expected_hash": HASH_V2026_4,
        "legacy_45": False,
    },
    "c2_post_e1_self_a": {
        "path": Path("checkpoints_phase2_c2/c2_post_e1_self_a/spatial_latest.pt"),
        "expected_hash": HASH_V2026_4,
        "legacy_45": False,
    },
    "exp_v4_vs_v5_3c": {
        "path": Path("checkpoints_phase3c/exp_v4_vs_v5_3c/spatial_latest.pt"),
        "expected_hash": HASH_V2026_4,
        "legacy_45": False,
    },
    # Strictly held-out V4 models (NEVER in any Stage-1 or Stage-2 training pool!)
    "c3_t128_fork25": {
        "path": Path("checkpoints_phase2_c3/c3_t128_fork25/spatial_latest.pt"),
        "expected_hash": HASH_V2026_4,
        "legacy_45": False,
    },
    "c3_post_e2_cross_t128": {
        "path": Path("checkpoints_phase2_c3/c3_post_e2_cross_t128/spatial_latest.pt"),
        "expected_hash": HASH_V2026_4,
        "legacy_45": False,
    },
    # Benchmark-only canary (NEVER in training; Fix #2 action-45 masked!)
    "baked_W": {
        "path": Path("checkpoints_step0/v4_bc_weighted_baked.pt"),
        "expected_hash": HASH_V2026_3,
        "legacy_45": True,
    },
}

IN_POOL_V4_OPPS = [
    "v4_macro_v1",
    "exp_macro",
    "exp_g3",
    "v4_psro_g3",
    "c3_t256_fork25",
    "exp_v4_vs_v5_3c",
]
HELD_OUT_V4_OPPS = [
    "c3_t128_fork25",
    "c3_post_e2_cross_t128",
]
CANARY_OPPS = ["baked_W"]

SEEDS_CFG = [
    {"tag": "s1", "stage1_seed": 11101, "stage2_seed": 11201},
    {"tag": "s2", "stage1_seed": 11102, "stage2_seed": 11202},
]


# =============================================================================
# Logging, Verification, and File Utilities
# =============================================================================

def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    line = f"[{_utc_now()}] {msg}"
    print(line, flush=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    with open(LOG_ROOT / "orchestrator.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _done_marker(stage: str) -> Path:
    return LOG_ROOT / f".done_{stage}.json"


def _write_done_marker(stage: str, payload: Dict[str, Any]) -> None:
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    p = _done_marker(stage)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def _copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _verify_env_v2026_5() -> Dict[str, str]:
    sim_h = str(btdb_env.sim_hash(DATA_DIR, [MAP_PATH]))
    phys = str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown"))
    if sim_h != EXPECTED_SIM_HASH:
        raise RuntimeError(f"FATAL sim_hash mismatch: expected={EXPECTED_SIM_HASH}, got={sim_h}")
    if phys != EXPECTED_PHYSICS_VERSION:
        raise RuntimeError(f"FATAL SIM_PHYSICS_VERSION mismatch: expected={EXPECTED_PHYSICS_VERSION}, got={phys}")
    if str(V4_MASK_VERSION) != EXPECTED_MASK_VERSION:
        raise RuntimeError(f"FATAL V4_MASK_VERSION mismatch: expected={EXPECTED_MASK_VERSION}, got={V4_MASK_VERSION}")
    if SPATIAL_NUM_TYPES != 46:
        raise RuntimeError(f"Expected SPATIAL_NUM_TYPES=46, got {SPATIAL_NUM_TYPES}")
    return {
        "sim_hash": sim_h,
        "sim_physics_version": phys,
        "v4_mask_version": str(V4_MASK_VERSION),
    }


def _verify_ckpt(path: Path, expected_hash: str) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    h = str(ck.get("sim_hash", ""))
    if h != expected_hash:
        raise RuntimeError(f"sim_hash mismatch for {path}: got '{h}', expected '{expected_hash}'")
    if not bool(ck.get("sim2real", False)):
        raise RuntimeError(f"Checkpoint {path} does not have sim2real=True!")
    num_types = int(ck.get("num_types", 0))
    if expected_hash == EXPECTED_SIM_HASH and num_types != 46:
        raise RuntimeError(f"Expected num_types=46 for v2026.5 ckpt {path}, got {num_types}")
    return {
        "path": str(path).replace("\\", "/"),
        "sha256": sha256_file(path),
        "sim_hash": h,
        "v4_mask_version": str(ck.get("v4_mask_version", "") or ""),
        "update": int(ck.get("update", 0)),
        "num_types": num_types,
        "sim2real": bool(ck.get("sim2real", False)),
    }


def _parse_learners_from_log(log_file: Path) -> Optional[int]:
    if not log_file.exists():
        return None
    for line in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.search(r"learners=(\d+)", line)
        if m:
            return int(m.group(1))
    return None


def _parse_final_pfsp_from_log(log_file: Path) -> str:
    if not log_file.exists():
        return ""
    last = ""
    for line in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("[PFSP-STATS@"):
            last = line.strip()
    return last


def _parse_rush_lock_line(log_file: Path) -> str:
    if not log_file.exists():
        return ""
    for line in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("[RUSH-LOCK]"):
            return line.strip()
    return ""


def _parse_exploiter_curve(log_file: Path) -> Dict[str, Any]:
    """Extracts logged training WR curve and updates-to-90% WR from train_spatial.py stdout log."""
    points: List[Dict[str, Any]] = []
    if not log_file.exists():
        return {
            "first_upd_ge_90": None,
            "sustained2_upd_ge_90": None,
            "peak_wr_pct": 0.0,
            "peak_wr_upd": None,
            "final_wr_pct": 0.0,
            "final_avgr": 0.0,
            "curve_sample": [],
        }
    pat = re.compile(r"upd=\s*(\d+)\s*\|.*?ep=\s*(\d+)\s+WR=\s*([0-9.]+)%\s+avgR=\s*([0-9.]+)")
    for line in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
        m = pat.search(line)
        if m:
            upd = int(m.group(1))
            ep = int(m.group(2))
            wr = float(m.group(3))
            avgr = float(m.group(4))
            if ep >= 10:
                points.append({"upd": upd, "ep": ep, "wr_pct": wr, "avg_r": avgr})

    first_90: Optional[int] = None
    sustained2_90: Optional[int] = None
    consec = 0
    peak_wr = -1.0
    peak_upd: Optional[int] = None
    for pt in points:
        if pt["wr_pct"] > peak_wr:
            peak_wr = pt["wr_pct"]
            peak_upd = pt["upd"]
        if pt["wr_pct"] >= 90.0:
            if first_90 is None:
                first_90 = pt["upd"]
            consec += 1
            if consec >= 2 and sustained2_90 is None:
                sustained2_90 = pt["upd"]
        else:
            consec = 0
    final_wr = points[-1]["wr_pct"] if points else 0.0
    final_avgr = points[-1]["avg_r"] if points else 0.0
    return {
        "first_upd_ge_90": first_90,
        "sustained2_upd_ge_90": sustained2_90,
        "peak_wr_pct": round(max(0.0, peak_wr), 2),
        "peak_wr_upd": peak_upd,
        "final_wr_pct": round(final_wr, 2),
        "final_avgr": round(final_avgr, 2),
        "curve_sample": [pt for pt in points if pt["upd"] in (20, 50, 100, 150, 200, 300, 400, 500, 600, 650)],
    }


def _prepare_pool_dir(pool_dir: Path, entries: Dict[str, Tuple[Path, str]]) -> Dict[str, str]:
    """
    Creates an isolated `--league-dir` containing ONLY the specified entries (removing any stray
    `.pt` files before training, verifying SHA-256 and sim2real on every entry, and asserting
    zero held-out or `baked_W` contamination).
    """
    forbidden_substrings = ("c3_t128_fork25", "c3_post_e2_cross_t128", "baked_w", "baked_W")
    for fname, (src, _) in entries.items():
        low_f = fname.lower()
        low_s = str(src).lower()
        for bad in forbidden_substrings:
            if bad.lower() in low_f or bad.lower() in low_s:
                raise RuntimeError(f"FORBIDDEN opponent leaked into training pool {pool_dir}: {fname} ({src})")

    pool_dir.mkdir(parents=True, exist_ok=True)
    for stray in pool_dir.glob("*.pt"):
        if stray.name not in entries:
            stray.unlink()
    shas: Dict[str, str] = {}
    for fname, (src, exp_hash) in entries.items():
        meta = _verify_ckpt(src, exp_hash)
        dst = pool_dir / fname
        if (not dst.exists()) or (sha256_file(dst) != meta["sha256"]):
            _copy_atomic(src, dst)
        dst_meta = _verify_ckpt(dst, exp_hash)
        assert dst_meta["sha256"] == meta["sha256"]
        shas[fname] = dst_meta["sha256"]
    actual = sorted(p.name for p in pool_dir.glob("*.pt"))
    expected = sorted(entries.keys())
    if actual != expected:
        raise RuntimeError(f"Pool dir {pool_dir} mismatch: actual={actual} vs expected={expected}")
    _log(f"[POOL] Verified isolated pool {pool_dir} ({len(expected)} entries: {', '.join(expected)})")
    return shas


# =============================================================================
# Stage 1 & Stage 2 Training Runners
# =============================================================================

def run_stage1_seed(py: str, seed_cfg: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    tag = seed_cfg["tag"]
    seed_val = int(seed_cfg["stage1_seed"])
    stage = f"stage1_{tag}"
    marker = _done_marker(stage)

    init_spec = EXTERNAL_CKPTS["c3_t256_fork25"]
    init_meta = _verify_ckpt(init_spec["path"], init_spec["expected_hash"])

    save_dir = CKPT_ROOT / f"{tag}_stage1_locked"
    ckpt_path = save_dir / "spatial_latest.pt"
    pool_dir = CKPT_ROOT / f"{tag}_stage1_pool"
    log_file = LOG_ROOT / f"{tag}_stage1_locked.log"

    pool_entries = {
        "v4_macro_v1.pt": (EXTERNAL_CKPTS["v4_macro_v1"]["path"], EXTERNAL_CKPTS["v4_macro_v1"]["expected_hash"]),
        "c3_t256_fork25.pt": (EXTERNAL_CKPTS["c3_t256_fork25"]["path"], EXTERNAL_CKPTS["c3_t256_fork25"]["expected_hash"]),
        "c2_a_lam095.pt": (EXTERNAL_CKPTS["c2_a_lam095"]["path"], EXTERNAL_CKPTS["c2_a_lam095"]["expected_hash"]),
        "v4_psro_g3.pt": (EXTERNAL_CKPTS["v4_psro_g3"]["path"], EXTERNAL_CKPTS["v4_psro_g3"]["expected_hash"]),
    }

    if marker.exists() and not force:
        meta = json.loads(marker.read_text(encoding="utf-8"))
        if (
            ckpt_path.exists()
            and meta.get("sim_hash") == EXPECTED_SIM_HASH
            and meta.get("init_ckpt_sha256") == init_meta["sha256"]
        ):
            cmeta = _verify_ckpt(ckpt_path, EXPECTED_SIM_HASH)
            if cmeta["update"] == STAGE1_UPDATES and cmeta["sha256"] == meta.get("ckpt_sha256"):
                _log(f"[SKIP] Stage `{stage}` already complete (sha={cmeta['sha256'][:12]})")
                return meta

    pool_shas = _prepare_pool_dir(pool_dir, pool_entries)
    if log_file.exists():
        log_file.unlink()

    cmd = [
        py, "rl/train_spatial.py",
        "--init-ckpt", str(init_spec["path"]),
        "--allow-hash-mismatch",
        "--league-allow-hash-mismatch",
        "--critic-arch", "separate_gru",
        "--vf-loss", "bce",
        "--sim2real",
        "--mode", "23",
        "--league-dir", str(pool_dir),
        "--league-frac", "0.5",
        "--cycle", "1",
        "--cycle-updates", "200",
        "--num-envs", str(TRAIN_NUM_ENVS),
        "--rollout-steps", str(TRAIN_ROLLOUT_STEPS),
        "--updates", str(STAGE1_UPDATES),
        "--no-async-ppo",
        "--ppo-epochs", "2",
        "--gamma", "1.0",
        "--gae-lambda", "0.99",
        "--shaping", "0.0",
        "--bc-kl-coef", "0.0",
        "--lr", "1e-4",
        "--lr-end", "2e-5",
        "--lr-schedule", "cosine",
        "--critic-lr", "1e-4",
        "--target-kl", "0.02",
        "--ent-coef", "0.002",
        "--ent-coef-end", "0.0004",
        "--spatial-ent-coef", "0.00005",
        "--spatial-ent-coef-end", "0.00001",
        "--type-explore-eps", "0.01",
        "--coarse-explore-eps", "0.0",
        "--critic-warmup-updates", "15",
        "--pfsp-ema-alpha", "0.005",
        "--rush-lock-until-round", "18",
        "--rush-lock-prob", "1.0",
        "--rush-lock-prob-end", "1.0",
        "--eval-games", "0",
        "--save-every", "50",
        "--log-every", "10",
        "--seed", str(seed_val),
        "--run-name", f"v4_rushlock_{tag}_stage1",
        "--save-dir", str(save_dir),
        "--log-file", str(log_file),
    ]
    _log(f"[START] Stage `{stage}` (seed={seed_val}, updates={STAGE1_UPDATES}, rush_lock=R18 1.0->1.0)")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Stage `{stage}` failed with rc={proc.returncode} after {elapsed:.1f}s")

    cmeta = _verify_ckpt(ckpt_path, EXPECTED_SIM_HASH)
    if cmeta["update"] != STAGE1_UPDATES:
        raise RuntimeError(f"Expected update={STAGE1_UPDATES} in {ckpt_path}, got {cmeta['update']}")
    learners = _parse_learners_from_log(log_file) or TRAIN_EXPECTED_LEARNERS
    total_trans = STAGE1_UPDATES * TRAIN_ROLLOUT_STEPS * learners

    payload = {
        "stage": stage,
        "tag": tag,
        "seed": seed_val,
        "completed_utc": _utc_now(),
        "elapsed_s": round(elapsed, 2),
        "sim_hash": EXPECTED_SIM_HASH,
        "v4_mask_version": cmeta["v4_mask_version"],
        "init_ckpt": init_meta["path"],
        "init_ckpt_sha256": init_meta["sha256"],
        "pool_dir": str(pool_dir).replace("\\", "/"),
        "pool_shas": pool_shas,
        "rush_lock_log": _parse_rush_lock_line(log_file),
        "final_pfsp_stats": _parse_final_pfsp_from_log(log_file),
        "updates": STAGE1_UPDATES,
        "num_envs": TRAIN_NUM_ENVS,
        "rollout_steps": TRAIN_ROLLOUT_STEPS,
        "learners": learners,
        "total_learner_transitions": total_trans,
        "ckpt_path": cmeta["path"],
        "ckpt_sha256": cmeta["sha256"],
        "log_file": str(log_file).replace("\\", "/"),
    }
    _write_done_marker(stage, payload)
    _log(f"[DONE]  Stage `{stage}` in {elapsed/60.0:.2f} min | L={learners} | transitions={total_trans:,}")
    return payload


def run_stage2_seed(py: str, seed_cfg: Dict[str, Any], stage1_meta: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    tag = seed_cfg["tag"]
    seed_val = int(seed_cfg["stage2_seed"])
    stage = f"stage2_{tag}"
    marker = _done_marker(stage)

    init_ckpt = Path(stage1_meta["ckpt_path"])
    init_meta = _verify_ckpt(init_ckpt, EXPECTED_SIM_HASH)

    save_dir = CKPT_ROOT / f"{tag}_stage2_unlocked"
    ckpt_path = save_dir / "spatial_latest.pt"
    pool_dir = CKPT_ROOT / f"{tag}_stage2_pool"
    log_file = LOG_ROOT / f"{tag}_stage2_unlocked.log"

    # Strictly isolated 8-opp pool (holding out c3_t128_fork25, c3_post_e2_cross_t128, and baked_W!)
    pool_entries = {
        "v4_macro_v1.pt": (EXTERNAL_CKPTS["v4_macro_v1"]["path"], EXTERNAL_CKPTS["v4_macro_v1"]["expected_hash"]),
        "exp_macro.pt": (EXTERNAL_CKPTS["exp_macro"]["path"], EXTERNAL_CKPTS["exp_macro"]["expected_hash"]),
        "exp_g3.pt": (EXTERNAL_CKPTS["exp_g3"]["path"], EXTERNAL_CKPTS["exp_g3"]["expected_hash"]),
        "v4_psro_g3.pt": (EXTERNAL_CKPTS["v4_psro_g3"]["path"], EXTERNAL_CKPTS["v4_psro_g3"]["expected_hash"]),
        "c3_t256_fork25.pt": (EXTERNAL_CKPTS["c3_t256_fork25"]["path"], EXTERNAL_CKPTS["c3_t256_fork25"]["expected_hash"]),
        "stage1_locked_self.pt": (init_ckpt, EXPECTED_SIM_HASH),
        "newest_rl_c2_post_e1_self_a.pt": (EXTERNAL_CKPTS["c2_post_e1_self_a"]["path"], EXTERNAL_CKPTS["c2_post_e1_self_a"]["expected_hash"]),
        "newest_rl_exp_v4_vs_v5_3c.pt": (EXTERNAL_CKPTS["exp_v4_vs_v5_3c"]["path"], EXTERNAL_CKPTS["exp_v4_vs_v5_3c"]["expected_hash"]),
    }

    if marker.exists() and not force:
        meta = json.loads(marker.read_text(encoding="utf-8"))
        if (
            ckpt_path.exists()
            and meta.get("sim_hash") == EXPECTED_SIM_HASH
            and meta.get("init_ckpt_sha256") == init_meta["sha256"]
        ):
            cmeta = _verify_ckpt(ckpt_path, EXPECTED_SIM_HASH)
            if cmeta["update"] == STAGE2_UPDATES and cmeta["sha256"] == meta.get("ckpt_sha256"):
                _log(f"[SKIP] Stage `{stage}` already complete (sha={cmeta['sha256'][:12]})")
                return meta

    pool_shas = _prepare_pool_dir(pool_dir, pool_entries)
    if log_file.exists():
        log_file.unlink()

    # Exact v2026.5 sim_hash strictly enforced on --init-ckpt (NO --allow-hash-mismatch!)
    cmd = [
        py, "rl/train_spatial.py",
        "--init-ckpt", str(init_ckpt),
        "--league-allow-hash-mismatch",
        "--critic-arch", "separate_gru",
        "--vf-loss", "bce",
        "--sim2real",
        "--mode", "23",
        "--league-dir", str(pool_dir),
        "--league-frac", "0.5",
        "--pfsp-newest-frac", "0.5",
        "--pfsp-newest-prefix", "newest_rl_",
        "--pfsp-ema-alpha", "0.005",
        "--cycle", "1",
        "--cycle-updates", "300",
        "--num-envs", str(TRAIN_NUM_ENVS),
        "--rollout-steps", str(TRAIN_ROLLOUT_STEPS),
        "--updates", str(STAGE2_UPDATES),
        "--no-async-ppo",
        "--ppo-epochs", "2",
        "--gamma", "1.0",
        "--gae-lambda", "0.99",
        "--shaping", "0.0",
        "--bc-kl-coef", "0.0",
        "--lr", "1e-4",
        "--lr-end", "2e-5",
        "--lr-schedule", "cosine",
        "--critic-lr", "1e-4",
        "--target-kl", "0.02",
        "--ent-coef", "0.002",
        "--ent-coef-end", "0.0004",
        "--spatial-ent-coef", "0.00005",
        "--spatial-ent-coef-end", "0.00001",
        "--type-explore-eps", "0.01",
        "--coarse-explore-eps", "0.0",
        "--critic-warmup-updates", "15",
        "--rush-lock-until-round", "18",
        "--rush-lock-prob", "0.5",
        "--rush-lock-prob-end", "0.0",
        "--rush-lock-anneal-updates", str(STAGE2_ANNEAL_UPDATES),
        "--eval-games", "0",
        "--save-every", "50",
        "--log-every", "10",
        "--seed", str(seed_val),
        "--run-name", f"v4_rushlock_{tag}_stage2",
        "--save-dir", str(save_dir),
        "--log-file", str(log_file),
    ]
    _log(
        f"[START] Stage `{stage}` (seed={seed_val}, updates={STAGE2_UPDATES}, "
        f"rush_lock=R18 0.5->0.0 over {STAGE2_ANNEAL_UPDATES} upd then 400 upd full rules)"
    )
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Stage `{stage}` failed with rc={proc.returncode} after {elapsed:.1f}s")

    cmeta = _verify_ckpt(ckpt_path, EXPECTED_SIM_HASH)
    if cmeta["update"] != STAGE2_UPDATES:
        raise RuntimeError(f"Expected update={STAGE2_UPDATES} in {ckpt_path}, got {cmeta['update']}")
    learners = _parse_learners_from_log(log_file) or TRAIN_EXPECTED_LEARNERS
    total_trans = STAGE2_UPDATES * TRAIN_ROLLOUT_STEPS * learners

    payload = {
        "stage": stage,
        "tag": tag,
        "seed": seed_val,
        "completed_utc": _utc_now(),
        "elapsed_s": round(elapsed, 2),
        "sim_hash": EXPECTED_SIM_HASH,
        "v4_mask_version": cmeta["v4_mask_version"],
        "init_ckpt": init_meta["path"],
        "init_ckpt_sha256": init_meta["sha256"],
        "pool_dir": str(pool_dir).replace("\\", "/"),
        "pool_shas": pool_shas,
        "rush_lock_log": _parse_rush_lock_line(log_file),
        "final_pfsp_stats": _parse_final_pfsp_from_log(log_file),
        "updates": STAGE2_UPDATES,
        "anneal_updates": STAGE2_ANNEAL_UPDATES,
        "full_rules_updates": STAGE2_UPDATES - STAGE2_ANNEAL_UPDATES,
        "num_envs": TRAIN_NUM_ENVS,
        "rollout_steps": TRAIN_ROLLOUT_STEPS,
        "learners": learners,
        "total_learner_transitions": total_trans,
        "ckpt_path": cmeta["path"],
        "ckpt_sha256": cmeta["sha256"],
        "log_file": str(log_file).replace("\\", "/"),
    }
    _write_done_marker(stage, payload)
    _log(f"[DONE]  Stage `{stage}` in {elapsed/60.0:.2f} min | L={learners} | transitions={total_trans:,}")
    return payload


def run_exploiter(
    py: str,
    name: str,
    kind: str,
    target_name: str,
    target_ckpt: Path,
    init_ckpt: Path,
    init_expected_hash: str,
    seed_val: int,
    force: bool = False,
) -> Dict[str, Any]:
    stage = f"exploiter_{name}"
    marker = _done_marker(stage)
    target_meta = _verify_ckpt(target_ckpt, EXPECTED_SIM_HASH)
    init_meta = _verify_ckpt(init_ckpt, init_expected_hash)

    target_dir = CKPT_ROOT / "exploiter_targets" / target_name
    target_dir.mkdir(parents=True, exist_ok=True)
    dst_name = f"target_{target_name}.pt"
    dst_path = target_dir / dst_name
    for stray in target_dir.glob("*.pt"):
        if stray.name != dst_name:
            stray.unlink()
    if (not dst_path.exists()) or (sha256_file(dst_path) != target_meta["sha256"]):
        _copy_atomic(target_ckpt, dst_path)
    assert [p.name for p in target_dir.glob("*.pt")] == [dst_name]

    save_dir = CKPT_ROOT / name
    ckpt_path = save_dir / "spatial_latest.pt"
    log_file = LOG_ROOT / f"{name}.log"

    if marker.exists() and not force:
        meta = json.loads(marker.read_text(encoding="utf-8"))
        if (
            ckpt_path.exists()
            and meta.get("target_ckpt_sha256") == target_meta["sha256"]
            and meta.get("init_ckpt_sha256") == init_meta["sha256"]
            and meta.get("sim_hash") == EXPECTED_SIM_HASH
        ):
            cmeta = _verify_ckpt(ckpt_path, EXPECTED_SIM_HASH)
            if cmeta["update"] == EXPLOITER_UPDATES and cmeta["sha256"] == meta.get("ckpt_sha256"):
                _log(f"[SKIP] Exploiter `{name}` already complete (sha={cmeta['sha256'][:12]})")
                return meta

    if log_file.exists():
        log_file.unlink()

    cmd = [
        py, "rl/train_spatial.py",
        "--init-ckpt", str(init_ckpt),
        "--critic-arch", "separate_gru",
        "--vf-loss", "bce",
        "--sim2real",
        "--mode", "0",
        "--league-dir", str(target_dir),
        "--league-frac", "1.0",
        "--num-envs", str(EXP_NUM_ENVS),
        "--rollout-steps", str(EXP_ROLLOUT_STEPS),
        "--gamma", "1.0",
        "--gae-lambda", "0.95",
        "--shaping", "0.0",
        "--no-async-ppo",
        "--ppo-epochs", "2",
        "--target-kl", "0.02",
        "--lr", "2e-4",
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
        "--rush-lock-until-round", "0",
        "--eval-games", "0",
        "--updates", str(EXPLOITER_UPDATES),
        "--cycle-updates", "0",
        "--save-every", "50",
        "--log-every", "10",
        "--seed", str(seed_val),
        "--run-name", name,
        "--save-dir", str(save_dir),
        "--log-file", str(log_file),
    ]
    if init_expected_hash != EXPECTED_SIM_HASH:
        cmd.append("--allow-hash-mismatch")

    _log(f"[START] Exploiter `{name}` ({kind}, target={target_name}, init={init_ckpt}, seed={seed_val})")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Exploiter `{name}` failed with rc={proc.returncode} after {elapsed:.1f}s")

    cmeta = _verify_ckpt(ckpt_path, EXPECTED_SIM_HASH)
    if cmeta["update"] != EXPLOITER_UPDATES:
        raise RuntimeError(f"Expected update={EXPLOITER_UPDATES} in {ckpt_path}, got {cmeta['update']}")
    learners = _parse_learners_from_log(log_file) or EXP_NUM_ENVS
    total_trans = EXPLOITER_UPDATES * EXP_ROLLOUT_STEPS * learners
    curve = _parse_exploiter_curve(log_file)

    payload = {
        "stage": stage,
        "name": name,
        "kind": kind,
        "target": target_name,
        "target_ckpt": target_meta["path"],
        "target_ckpt_sha256": target_meta["sha256"],
        "init_ckpt": init_meta["path"],
        "init_ckpt_sha256": init_meta["sha256"],
        "seed": seed_val,
        "completed_utc": _utc_now(),
        "elapsed_s": round(elapsed, 2),
        "sim_hash": EXPECTED_SIM_HASH,
        "v4_mask_version": cmeta["v4_mask_version"],
        "updates": EXPLOITER_UPDATES,
        "num_envs": EXP_NUM_ENVS,
        "rollout_steps": EXP_ROLLOUT_STEPS,
        "learners": learners,
        "total_learner_transitions": total_trans,
        "training_curve": curve,
        "ckpt_path": cmeta["path"],
        "ckpt_sha256": cmeta["sha256"],
        "log_file": str(log_file).replace("\\", "/"),
    }
    _write_done_marker(stage, payload)
    _log(
        f"[DONE]  Exploiter `{name}` in {elapsed/60.0:.2f} min | "
        f"upd_to_90%={curve['first_upd_ge_90']} (sustained2={curve['sustained2_upd_ge_90']}) | "
        f"peak_train_WR={curve['peak_wr_pct']:.1f}%@{curve['peak_wr_upd']}"
    )
    return payload


# =============================================================================
# Part 3 Evaluation Engine (100% Full Rules + Optional Stage-1 Locked Diagnostic)
# =============================================================================

def _make_eval_ctx(device: torch.device) -> Dict[str, Any]:
    amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    env_h2h = btdb_env.VecOffsideEnv(
        DATA_DIR, EVAL_H2H_N_SEEDS, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [MAP_PATH], 0, True, False, 1
    )
    env_sp = btdb_env.VecOffsideEnv(
        DATA_DIR, EVAL_SP_N_SEEDS, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [MAP_PATH], 0, True, False, 1
    )
    sp_table = torch.from_numpy(env_h2h.map_spatial_table()).to(device, dtype=amp_dtype)
    rl_indices, _ = resolve_v4_rush_lock_indices(DATA_DIR)
    return {
        "device": device,
        "amp_dtype": amp_dtype,
        "env_h2h": env_h2h,
        "env_sp": env_sp,
        "sp_table": sp_table,
        "s2r_mask": build_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype),
        "bit_masks_64": _make_bit_masks_64(device),
        "swap_cols": _make_v4_swap_cols(device),
        "arange_cache": {},
        "rush_lock_indices": rl_indices,
        "model_cache": {},
    }


def _load_eval_model(
    ctx: Dict[str, Any],
    name: str,
    ckpt_path: Path,
    expected_hash: str,
) -> Tuple[SpatialDFAGruPolicy, torch.Tensor, Dict[str, Any]]:
    cache_key = f"{name}::{ckpt_path}"
    if cache_key in ctx["model_cache"]:
        return ctx["model_cache"][cache_key]
    meta = _verify_ckpt(ckpt_path, expected_hash)
    device = ctx["device"]
    amp_dtype = ctx["amp_dtype"]
    allow_mm = (expected_hash != EXPECTED_SIM_HASH)
    m, _ = load_spatial_model(
        str(ckpt_path),
        device,
        expected_sim_hash=EXPECTED_SIM_HASH,
        allow_hash_mismatch=allow_mm,
        for_training=False,
    )
    m = m.to(device, dtype=amp_dtype).eval()
    m.gru.flatten_parameters()
    with torch.no_grad():
        k_tab = m.encode_coarse_table(ctx["sp_table"]).contiguous()
    entry = (m, k_tab, meta)
    ctx["model_cache"][cache_key] = entry
    return entry


@torch.no_grad()
def _run_batch_games(
    m_p0: SpatialDFAGruPolicy,
    k_p0: torch.Tensor,
    m_p1: SpatialDFAGruPolicy,
    k_p1: torch.Tensor,
    seed_base: int,
    n_seeds: int,
    env: btdb_env.VecOffsideEnv,
    ctx: Dict[str, Any],
    rush_lock_until_round: int = 0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Runs `n_seeds` parallel games from R1 (`seed_base .. seed_base + n_seeds - 1`), native T=1.0/stoch,
    `sim2real=True`, stateless counter-based per-env RNG, Fix #2 legacy action-45 hard mask,
    tracking net-gained `Max 2-0+` & `Max 3-0+` (`max(0, peak - init)`), action counts, and round stats.
    """
    B = int(n_seeds)
    device = ctx["device"]
    amp_dtype = ctx["amp_dtype"]
    s2r_mask = ctx["s2r_mask"]
    bit_masks_64 = ctx["bit_masks_64"]
    swap_cols = ctx["swap_cols"]
    arange_cache = ctx["arange_cache"]
    rl_indices = ctx["rush_lock_indices"]
    ep_all_locked = np.ones((B,), dtype=np.bool_)
    ext_all = np.arange(B, dtype=np.int64)

    env.set_seed(int(seed_base) & 0xFFFFFFFFFFFFFFFF)
    obs0 = np.empty((B, V4_OBS_DIM), dtype=np.uint16)
    tm0 = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
    obs1_c = np.empty((B, V4_P1_COMPACT_DIM), dtype=np.uint16)
    tm1 = np.empty((B, SPATIAL_NUM_TYPES), dtype=np.bool_)
    mids = np.empty((B,), dtype=np.int64)
    rew = np.empty((B,), dtype=np.float32)
    done = np.empty((B,), dtype=np.float32)
    rnd = np.empty((B,), dtype=np.int32)
    win = np.empty((B,), dtype=np.int32)

    env.reset_spatial_into_bf16(obs0, tm0, None, obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids)

    h0 = m_p0.init_hidden(B, device, dtype=amp_dtype)
    h1 = m_p1.init_hidden(B, device, dtype=amp_dtype)
    o1_full = torch.empty((B, V4_OBS_DIM), dtype=amp_dtype, device=device)
    seeds_i64 = torch.arange(seed_base, seed_base + B, dtype=torch.int64, device=device)

    finished = np.zeros(B, dtype=bool)
    outcomes_p0 = np.zeros(B, dtype=np.int32)
    scores_p0 = np.zeros(B, dtype=np.float64)
    term_rounds = np.ones(B, dtype=np.int32)

    p0_acts = np.zeros((B, SPATIAL_NUM_TYPES), dtype=np.int32)
    p1_acts = np.zeros((B, SPATIAL_NUM_TYPES), dtype=np.int32)
    p0_steps = np.zeros(B, dtype=np.int32)
    p1_steps = np.zeros(B, dtype=np.int32)

    init20_p0: Optional[torch.Tensor] = None
    init30_p0: Optional[torch.Tensor] = None
    init20_p1: Optional[torch.Tensor] = None
    init30_p1: Optional[torch.Tensor] = None
    max20_p0 = torch.zeros((B,), dtype=torch.int32, device=device)
    max30_p0 = torch.zeros((B,), dtype=torch.int32, device=device)
    max20_p1 = torch.zeros((B,), dtype=torch.int32, device=device)
    max30_p1 = torch.zeros((B,), dtype=torch.int32, device=device)

    sp_t = spatial_temp_of("stochastic")
    max_steps = (MAX_TICKS // FRAME_SKIP) + 16
    for step in range(max_steps):
        if finished.all():
            break

        if rush_lock_until_round > 0:
            apply_rush_lock_mask_inplace(obs0, tm0, tm1, ext_all, ep_all_locked, rush_lock_until_round, rl_indices)

        o0_raw = torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        o1_g28 = torch.from_numpy(obs1_c).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        reconstruct_v4_p1_from_compact(o0_raw, o1_g28, swap_cols, out=o1_full)

        active_np = ~finished
        active_g = torch.from_numpy(active_np).to(device, non_blocking=True)

        tw0 = o0_raw[:, OWN_TOWERS_START:OWN_TOWERS_END].view(B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
        is_farm0 = (tw0[..., 0] > 0.5) & (tw0[..., 2] > 0.5)
        p1_tier0 = torch.round(tw0[..., 6].float() * 4.0)
        cur20_0 = (is_farm0 & (p1_tier0 >= 2.0)).sum(dim=1, dtype=torch.int32)
        cur30_0 = (is_farm0 & (p1_tier0 >= 3.0)).sum(dim=1, dtype=torch.int32)
        if init20_p0 is None:
            init20_p0 = cur20_0.clone()
            init30_p0 = cur30_0.clone()
        max20_p0 = torch.where(active_g, torch.maximum(max20_p0, cur20_0), max20_p0)
        max30_p0 = torch.where(active_g, torch.maximum(max30_p0, cur30_0), max30_p0)

        tw1 = o1_full[:, OWN_TOWERS_START:OWN_TOWERS_END].view(B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
        is_farm1 = (tw1[..., 0] > 0.5) & (tw1[..., 2] > 0.5)
        p1_tier1 = torch.round(tw1[..., 6].float() * 4.0)
        cur20_1 = (is_farm1 & (p1_tier1 >= 2.0)).sum(dim=1, dtype=torch.int32)
        cur30_1 = (is_farm1 & (p1_tier1 >= 3.0)).sum(dim=1, dtype=torch.int32)
        if init20_p1 is None:
            init20_p1 = cur20_1.clone()
            init30_p1 = cur30_1.clone()
        max20_p1 = torch.where(active_g, torch.maximum(max20_p1, cur20_1), max20_p1)
        max30_p1 = torch.where(active_g, torch.maximum(max30_p1, cur30_1), max30_p1)

        o0_act = apply_sim2real_obs_mask(o0_raw, s2r_mask)
        o1_act = apply_sim2real_obs_mask(o1_full, s2r_mask)
        tm0_g = m_p0.mask_legacy_action_types(torch.from_numpy(tm0).to(device, non_blocking=True))
        tm1_g = m_p1.mask_legacy_action_types(torch.from_numpy(tm1).to(device, non_blocking=True))
        mi_g = torch.from_numpy(mids).to(device, non_blocking=True)

        at0, ac0, af0, h0 = _act_spatial_stateless(
            m_p0, env, 0, o0_act, tm0_g, mi_g, k_p0, h0,
            bit_masks_64, seeds_i64, step, HEAD_P0_TYPE, HEAD_P0_COARSE, HEAD_P0_FINE,
            1.0, sp_t, arange_cache,
        )
        at1, ac1, af1, h1 = _act_spatial_stateless(
            m_p1, env, 1, o1_act, tm1_g, mi_g, k_p1, h1,
            bit_masks_64, seeds_i64, step, HEAD_P1_TYPE, HEAD_P1_COARSE, HEAD_P1_FINE,
            1.0, sp_t, arange_cache,
        )

        act_idx = np.flatnonzero(active_np)
        p0_acts[act_idx, at0[act_idx]] += 1
        p1_acts[act_idx, at1[act_idx]] += 1
        p0_steps[act_idx] += 1
        p1_steps[act_idx] += 1

        env.step_spatial_into_bf16(
            at0, ac0, af0, at1, ac1, af1,
            obs0, tm0, None, rew, done, rnd, win,
            obs_p1=obs1_c, type_mask_p1=tm1, coarse_bits_p1=None, map_ids=mids,
        )

        just_done = active_np & (done > 0.5)
        if just_done.any():
            di = np.flatnonzero(just_done)
            for idx in di.tolist():
                w = int(win[idx])
                outcomes_p0[idx] = w
                scores_p0[idx] = 1.0 if w > 0 else (0.0 if w < 0 else 0.5)
                term_rounds[idx] = int(rnd[idx])
            finished[di] = True

    if not finished.all():
        rem = np.flatnonzero(~finished)
        for idx in rem.tolist():
            outcomes_p0[idx] = 0
            scores_p0[idx] = 0.5
            term_rounds[idx] = int(rnd[idx])

    assert init20_p0 is not None and init30_p0 is not None
    assert init20_p1 is not None and init30_p1 is not None
    net20_p0 = torch.clamp(max20_p0 - init20_p0, min=0).cpu().numpy()
    net30_p0 = torch.clamp(max30_p0 - init30_p0, min=0).cpu().numpy()
    net20_p1 = torch.clamp(max20_p1 - init20_p1, min=0).cpu().numpy()
    net30_p1 = torch.clamp(max30_p1 - init30_p1, min=0).cpu().numpy()

    p0_recs: List[Dict[str, Any]] = []
    p1_recs: List[Dict[str, Any]] = []
    for i in range(B):
        s_id = int(seed_base + i)
        r_term = int(term_rounds[i])
        w0 = int(outcomes_p0[i])
        sc0 = float(scores_p0[i])
        w1 = -w0
        sc1 = 1.0 - sc0

        def _mk_rec(seat: int, w: int, sc: float, acts: np.ndarray, stp: int, n20: int, n30: int) -> Dict[str, Any]:
            sends_dict = {V4_ACTION_NAMES[si]: int(acts[si]) for si in SEND_INDICES if int(acts[si]) > 0}
            return {
                "seed": s_id,
                "seat": seat,
                "outcome": w,
                "score": sc,
                "round": r_term,
                "steps": int(stp),
                "place_dart": int(acts[IDX_PLACE_DART]),
                "place_farm": int(acts[IDX_PLACE_FARM]),
                "place_ace": int(acts[IDX_PLACE_ACE]),
                "upg_farm_p1": int(acts[IDX_UPG_FARM_P1]),
                "net_max_20": int(n20),
                "net_max_30": int(n30),
                "smfc": int(acts[IDX_SMFC]),
                "gz": int(acts[IDX_GZ]),
                "cycle_ace": int(acts[IDX_CYCLE_ACE]),
                "tb": int(acts[IDX_TB]),
                "bb": int(acts[IDX_BB]),
                "sends": sends_dict,
            }

        p0_recs.append(_mk_rec(0, w0, sc0, p0_acts[i], int(p0_steps[i]), int(net20_p0[i]), int(net30_p0[i])))
        p1_recs.append(_mk_rec(1, w1, sc1, p1_acts[i], int(p1_steps[i]), int(net20_p1[i]), int(net30_p1[i])))
    return p0_recs, p1_recs


def _round_histogram(rounds: Sequence[int]) -> Dict[str, int]:
    buckets = collections.OrderedDict(
        [
            ("R1-R9", 0),
            ("R10-R12", 0),
            ("R13-R15", 0),
            ("R16-R17", 0),
            ("R18-R19", 0),
            ("R20-R21", 0),
            ("R22-R24", 0),
            ("R25+", 0),
        ]
    )
    for r in rounds:
        if r <= 9:
            buckets["R1-R9"] += 1
        elif r <= 12:
            buckets["R10-R12"] += 1
        elif r <= 15:
            buckets["R13-R15"] += 1
        elif r <= 17:
            buckets["R16-R17"] += 1
        elif r <= 19:
            buckets["R18-R19"] += 1
        elif r <= 21:
            buckets["R20-R21"] += 1
        elif r <= 24:
            buckets["R22-R24"] += 1
        else:
            buckets["R25+"] += 1
    return dict(buckets)


def _summarize_h2h_cell(recs: List[Dict[str, Any]], boot_seed: int) -> Dict[str, Any]:
    """Summarizes a 400-game mirrored H2H cell (200 seeds x 2 seats) with paired-by-seed bootstrap 95% CI."""
    n = len(recs)
    wins = sum(1 for r in recs if r["outcome"] > 0)
    draws = sum(1 for r in recs if r["outcome"] == 0)
    losses = sum(1 for r in recs if r["outcome"] < 0)
    ci = bootstrap_single_ci(recs, n_resamples=BOOT_RESAMPLES, boot_seed=boot_seed)
    rounds = [int(r["round"]) for r in recs]
    r_arr = np.asarray(rounds, dtype=np.float64)
    send_tot: Dict[str, int] = collections.Counter()
    for r in recs:
        for sn, cnt in r["sends"].items():
            send_tot[sn] += int(cnt)
    top_sends = [
        {"name": sn, "per_game": round(cnt / max(n, 1), 3), "total": int(cnt)}
        for sn, cnt in send_tot.most_common(8)
    ]
    p0_recs = [r for r in recs if r["seat"] == 0]
    p1_recs = [r for r in recs if r["seat"] == 1]
    p0_wr = 100.0 * sum(r["score"] for r in p0_recs) / max(len(p0_recs), 1)
    p1_wr = 100.0 * sum(r["score"] for r in p1_recs) / max(len(p1_recs), 1)

    return {
        "n_games": n,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "wdl": f"{wins}-{draws}-{losses}",
        "wr_pct": ci["mean_pct"],
        "ci95_lo_pct": ci["ci95_lo_pct"],
        "ci95_hi_pct": ci["ci95_hi_pct"],
        "p0_wr_pct": round(p0_wr, 2),
        "p1_wr_pct": round(p1_wr, 2),
        "draw_pct": round(100.0 * draws / max(n, 1), 2),
        "avg_round": round(float(r_arr.mean()), 2),
        "median_round": round(float(np.median(r_arr)), 1),
        "r18_pct": round(100.0 * float((r_arr >= 18).mean()), 1),
        "r20_pct": round(100.0 * float((r_arr >= 20).mean()), 1),
        "r22_pct": round(100.0 * float((r_arr >= 22).mean()), 1),
        "r25_pct": round(100.0 * float((r_arr >= 25).mean()), 1),
        "upg_farm_p1": round(float(np.mean([r["upg_farm_p1"] for r in recs])), 3),
        "net_max_20": round(float(np.mean([r["net_max_20"] for r in recs])), 3),
        "net_max_30": round(float(np.mean([r["net_max_30"] for r in recs])), 3),
        "place_farm": round(float(np.mean([r["place_farm"] for r in recs])), 3),
        "smfc": round(float(np.mean([r["smfc"] for r in recs])), 3),
        "gz": round(float(np.mean([r["gz"] for r in recs])), 3),
        "cycle_ace": round(float(np.mean([r["cycle_ace"] for r in recs])), 3),
        "round_hist": _round_histogram(rounds),
        "top_sends": top_sends,
    }


def _summarize_selfplay_distinct(
    p0_recs: List[Dict[str, Any]],
    p1_recs: List[Dict[str, Any]],
    rush_lock_until_round: int = 0,
) -> Dict[str, Any]:
    """
    Summarizes self-play over `N` DISTINCT games (`N` unique seeds, zero duplicated pairs!).
    Per-player action/farm counts are averaged across all `2*N` player-trajectories (P0 and P1)
    so every metric is directly on a per-player-per-game scale!
    """
    n_games = len(p0_recs)
    assert len(p1_recs) == n_games
    all_players = p0_recs + p1_recs
    n_p = len(all_players)

    p0_wins = sum(1 for r in p0_recs if r["outcome"] > 0)
    draws = sum(1 for r in p0_recs if r["outcome"] == 0)
    p1_wins = sum(1 for r in p0_recs if r["outcome"] < 0)
    rounds = [int(r["round"]) for r in p0_recs]
    r_arr = np.asarray(rounds, dtype=np.float64)

    send_tot: Dict[str, int] = collections.Counter()
    for r in all_players:
        for sn, cnt in r["sends"].items():
            send_tot[sn] += int(cnt)
    top_sends = [
        {"name": sn, "per_player_game": round(cnt / max(n_p, 1), 3), "total": int(cnt)}
        for sn, cnt in send_tot.most_common(8)
    ]

    return {
        "n_distinct_games": n_games,
        "rush_lock_until_round": int(rush_lock_until_round),
        "p0_wins": p0_wins,
        "draws": draws,
        "p1_wins": p1_wins,
        "p0_wdl": f"{p0_wins}-{draws}-{p1_wins}",
        "draw_pct": round(100.0 * draws / max(n_games, 1), 2),
        "avg_round": round(float(r_arr.mean()), 2),
        "median_round": round(float(np.median(r_arr)), 1),
        "r18_pct": round(100.0 * float((r_arr >= 18).mean()), 1),
        "r20_pct": round(100.0 * float((r_arr >= 20).mean()), 1),
        "r22_pct": round(100.0 * float((r_arr >= 22).mean()), 1),
        "r25_pct": round(100.0 * float((r_arr >= 25).mean()), 1),
        "upg_farm_p1": round(float(np.mean([r["upg_farm_p1"] for r in all_players])), 3),
        "net_max_20": round(float(np.mean([r["net_max_20"] for r in all_players])), 3),
        "net_max_30": round(float(np.mean([r["net_max_30"] for r in all_players])), 3),
        "place_farm": round(float(np.mean([r["place_farm"] for r in all_players])), 3),
        "smfc": round(float(np.mean([r["smfc"] for r in all_players])), 3),
        "gz": round(float(np.mean([r["gz"] for r in all_players])), 3),
        "cycle_ace": round(float(np.mean([r["cycle_ace"] for r in all_players])), 3),
        "round_hist": _round_histogram(rounds),
        "top_sends": top_sends,
    }


def eval_mirrored_pair(
    ctx: Dict[str, Any],
    a_name: str,
    a_path: Path,
    a_hash: str,
    b_name: str,
    b_path: Path,
    b_hash: str,
    boot_seed: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    m_a, k_a, _ = _load_eval_model(ctx, a_name, a_path, a_hash)
    m_b, k_b, _ = _load_eval_model(ctx, b_name, b_path, b_hash)
    # Seat 0: A is P0, B is P1
    p0_as_a, _ = _run_batch_games(
        m_a, k_a, m_b, k_b, EVAL_H2H_SEED_BASE, EVAL_H2H_N_SEEDS, ctx["env_h2h"], ctx, rush_lock_until_round=0
    )
    # Seat 1: B is P0, A is P1
    _, p1_as_a = _run_batch_games(
        m_b, k_b, m_a, k_a, EVAL_H2H_SEED_BASE, EVAL_H2H_N_SEEDS, ctx["env_h2h"], ctx, rush_lock_until_round=0
    )
    recs_a = p0_as_a + p1_as_a
    summary = _summarize_h2h_cell(recs_a, boot_seed=boot_seed)
    return summary, recs_a


def eval_selfplay(
    ctx: Dict[str, Any],
    name: str,
    path: Path,
    expected_hash: str,
    seed_base: int,
    n_seeds: int,
    rush_lock_until_round: int = 0,
) -> Dict[str, Any]:
    m, k, _ = _load_eval_model(ctx, name, path, expected_hash)
    env = ctx["env_sp"] if n_seeds == EVAL_SP_N_SEEDS else ctx["env_h2h"]
    assert n_seeds in (EVAL_SP_N_SEEDS, EVAL_H2H_N_SEEDS)
    p0_recs, p1_recs = _run_batch_games(
        m, k, m, k, seed_base, n_seeds, env, ctx, rush_lock_until_round=rush_lock_until_round
    )
    return _summarize_selfplay_distinct(p0_recs, p1_recs, rush_lock_until_round=rush_lock_until_round)


# =============================================================================
# Scorecard Markdown Generator
# =============================================================================

def _fmt_cell(s: Dict[str, Any]) -> str:
    return f"{s['wr_pct']:.2f}% [{s['ci95_lo_pct']:.1f}, {s['ci95_hi_pct']:.1f}] ({s['wdl']})"


def write_scorecard_markdown(sc: Dict[str, Any], out_md: Path) -> None:
    lines: List[str] = []
    lines.append("# V4 Rush-Lock / R5-R15 Bridge Probe Scorecard (`btdb-sim-v2026.5-parity`)")
    lines.append("")
    lines.append(f"- **Timestamp (UTC):** `{sc['completed_utc']}` | **Git:** `{sc['git_rev']}`")
    lines.append(
        f"- **Sim Provenance:** `sim_hash={sc['env']['sim_hash']}` | "
        f"`{sc['env']['sim_physics_version']}` | `{sc['env']['v4_mask_version']}`"
    )
    lines.append(
        "- **Eval Protocol:** 100% FULL AUTHENTIC `v2026.5` RULES (`rush_lock=0`), native `T=1.0/stoch`, "
        "`sim2real=True`, Fix #2 action-45 hard mask on 45-type models, stateless per-env RNG, GRU reset per game, "
        "paired-by-seed bootstrap 95% CIs (`5,000` resamples). H2H: `200` mirrored seeds (`102001..102200`) x 2 = `400` games/cell. "
        "Self-play: `400` distinct seeds (`102001..102400`, zero duplicate pairs)."
    )
    lines.append("")

    # 1. Stage-1 Rush-Lock Gate Diagnostic (Under Rush-Lock)
    lines.append("## 1. Stage-1 Gate Diagnostic (Rush-Locked R1 Self-Play, `200` Distinct Seeds, `rush_lock=R18`)")
    lines.append("")
    lines.append("| Model | Gate (`UpgFP1>=1.0` & `R20+>=25%`) | AvgR | R18+% | R20+% | R22+% | R25+% | Draws% | UpgFP1/g | Net 2-0+ | Net 3-0+ | SMFC/g | GZ/g | CycleAce/g |")
    lines.append("| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for tag in ("s1", "s2"):
        key = f"{tag}_stage1_locked"
        d = sc["stage1_locked_diagnostic"][key]
        gate_ok = (d["upg_farm_p1"] >= 1.0) and (d["r20_pct"] >= 25.0)
        lines.append(
            f"| `{key}` | {'PASS' if gate_ok else 'FAIL'} | {d['avg_round']:.2f} | {d['r18_pct']:.1f}% | "
            f"{d['r20_pct']:.1f}% | {d['r22_pct']:.1f}% | {d['r25_pct']:.1f}% | {d['draw_pct']:.1f}% | "
            f"{d['upg_farm_p1']:.3f} | {d['net_max_20']:.3f} | {d['net_max_30']:.3f} | "
            f"{d['smfc']:.3f} | {d['gz']:.3f} | {d['cycle_ace']:.2f} |"
        )
    lines.append("")

    # 2. Full-Rules Self-Play (400 Distinct Seeds)
    lines.append("## 2. Full-Rules Self-Play (`rush_lock=0`, `400` Distinct Seeds `102001..102400`)")
    lines.append("")
    lines.append("| Model | P0 W-D-L | Draws% | AvgR | R18+% | R20+% | R22+% | R25+% | UpgFP1/g | Net 2-0+ | Net 3-0+ | SMFC/g | GZ/g | CycleAce/g |")
    lines.append("| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for mname in ("s1_stage1_locked", "s2_stage1_locked", "s1_stage2_unlocked", "s2_stage2_unlocked"):
        d = sc["full_rules_selfplay"][mname]
        lines.append(
            f"| `{mname}` | {d['p0_wdl']} | {d['draw_pct']:.1f}% | {d['avg_round']:.2f} | {d['r18_pct']:.1f}% | "
            f"{d['r20_pct']:.1f}% | {d['r22_pct']:.1f}% | {d['r25_pct']:.1f}% | "
            f"{d['upg_farm_p1']:.3f} | {d['net_max_20']:.3f} | {d['net_max_30']:.3f} | "
            f"{d['smfc']:.3f} | {d['gz']:.3f} | {d['cycle_ace']:.2f} |"
        )
    lines.append("")

    # 3. Stage-2 vs Stage-1 & Cross-Seed H2H (Full Rules, 400 Mirrored Games)
    lines.append("## 3. Stage-2 vs Stage-1 & Cross-Seed H2H (Full Rules, `400` Mirrored Games)")
    lines.append("")
    lines.append("| Matchup (A vs B) | W-D-L | (W+0.5D)/N [95% CI] | AvgR | R20+% | R25+% | A UpgFP1/g | A Net 2-0+ | A Net 3-0+ |")
    lines.append("| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for label, d in sc["internal_h2h"].items():
        lines.append(
            f"| `{label}` | {d['wdl']} | **{d['wr_pct']:.2f}%** [{d['ci95_lo_pct']:.1f}, {d['ci95_hi_pct']:.1f}] | "
            f"{d['avg_round']:.2f} | {d['r20_pct']:.1f}% | {d['r25_pct']:.1f}% | "
            f"{d['upg_farm_p1']:.3f} | {d['net_max_20']:.3f} | {d['net_max_30']:.3f} |"
        )
    lines.append("")

    # 4. In-Pool vs Held-Out V4 Summary Table
    lines.append("## 4. Full-Rules Summary: In-Pool V4 vs Strictly Held-Out V4 vs `baked_W` Canary")
    lines.append("")
    lines.append("| Checkpoint | In-Pool Mean (6 Opps) [95% CI] | In-Pool Min | **Held-Out V4 Mean (2 Opps) [95% CI]** | Held-Out Min | `baked_W` Canary [95% CI] |")
    lines.append("| :--- | :---: | ---: | :---: | ---: | :---: |")
    for mname in ("s1_stage1_locked", "s2_stage1_locked", "s1_stage2_unlocked", "s2_stage2_unlocked"):
        ag = sc["aggregates"][mname]
        ip = ag["in_pool_mean"]
        ho = ag["held_out_v4_mean"]
        bw = sc["canary_h2h"][mname]["baked_W"]
        lines.append(
            f"| `{mname}` | {ip['mean_pct']:.2f}% [{ip['ci95_lo_pct']:.1f}, {ip['ci95_hi_pct']:.1f}] | "
            f"{ag['in_pool_min_pct']:.2f}% (`{ag['in_pool_min_opp']}`) | "
            f"**{ho['mean_pct']:.2f}%** [{ho['ci95_lo_pct']:.1f}, {ho['ci95_hi_pct']:.1f}] | "
            f"{ag['held_out_min_pct']:.2f}% (`{ag['held_out_min_opp']}`) | "
            f"{bw['wr_pct']:.2f}% [{bw['ci95_lo_pct']:.1f}, {bw['ci95_hi_pct']:.1f}] ({bw['wdl']}) |"
        )
    lines.append("")

    # 5. Detailed In-Pool V4 Opponents Matrix
    lines.append("## 5. In-Pool V4 Opponents Breakdown (`400` Mirrored Games/Cell, Full Rules)")
    lines.append("")
    hdr = "| Checkpoint | " + " | ".join(f"`{o}`" for o in IN_POOL_V4_OPPS) + " |"
    sep = "| :--- | " + " | ".join(":---:" for _ in IN_POOL_V4_OPPS) + " |"
    lines.append(hdr)
    lines.append(sep)
    for mname in ("s1_stage1_locked", "s2_stage1_locked", "s1_stage2_unlocked", "s2_stage2_unlocked"):
        row = [f"`{mname}`"] + [_fmt_cell(sc["in_pool_h2h"][mname][o]) for o in IN_POOL_V4_OPPS]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")

    # 6. Strictly Held-Out V4 Opponents + Canary Breakdown
    lines.append("## 6. Strictly Held-Out V4 Opponents & `baked_W` Canary Breakdown (`400` Mirrored Games/Cell, Full Rules)")
    lines.append("")
    all_ho = HELD_OUT_V4_OPPS + CANARY_OPPS
    lines.append("| Checkpoint | " + " | ".join(f"`{o}`" for o in all_ho) + " |")
    lines.append("| :--- | " + " | ".join(":---:" for _ in all_ho) + " |")
    for mname in ("s1_stage1_locked", "s2_stage1_locked", "s1_stage2_unlocked", "s2_stage2_unlocked"):
        cells = [_fmt_cell(sc["held_out_h2h"][mname][o]) for o in HELD_OUT_V4_OPPS]
        cells.append(_fmt_cell(sc["canary_h2h"][mname]["baked_W"]))
        lines.append("| `" + mname + "` | " + " | ".join(cells) + " |")
    lines.append("")

    # 7. Fresh Exploitability Check (650 Updates = 85.2M Transitions)
    exp = sc["exploitability"]
    lines.append(f"## 7. Fresh Full-Rules Exploitability Check (Target: `{exp['target_name']}`, `650` upd = `85.2M` Transitions)")
    lines.append("")
    lines.append("| Exploiter | Init | Upd to 90% WR (1st / 2-Consec) | Peak Train WR | Final 400g W-D-L | Exploiter (W+0.5D)/N [95% CI] | AvgR | Round Histogram | Top Sends (/g) |")
    lines.append("| :--- | :--- | :---: | ---: | :---: | :---: | ---: | :--- | :--- |")
    for ek in ("E1_self", "E2_cross"):
        ex = exp["exploiters"][ek]
        ev = ex["eval_vs_target"]
        tr = ex["train_meta"]["training_curve"]
        u90 = f"{tr['first_upd_ge_90']} / {tr['sustained2_upd_ge_90']}"
        rhist = ", ".join(f"{k}:{v}" for k, v in ev["round_hist"].items() if v > 0)
        tsends = ", ".join(f"{s['name']}({s['per_game']:.2f})" for s in ev["top_sends"][:4])
        lines.append(
            f"| `{ex['name']}` ({ek}) | `{ex['init_label']}` | {u90} | {tr['peak_wr_pct']:.1f}%@{tr['peak_wr_upd']} | "
            f"{ev['wdl']} | **{ev['wr_pct']:.2f}%** [{ev['ci95_lo_pct']:.1f}, {ev['ci95_hi_pct']:.1f}] | "
            f"{ev['avg_round']:.2f} | {rhist} | {tsends} |"
        )
    lines.append("")

    # 8. Verdict
    v = sc["verdict"]
    lines.append("## 8. Honest Verdict")
    lines.append("")
    lines.append(f"- **Stage-1 Rush-Lock Unlocked Farming/R20+ (under rush-lock):** `{v['stage1_unlocked_under_lock']}` — {v['stage1_summary']}")
    lines.append(f"- **Survived Unlock to 100% Full Rules (`Stage 2`):** `{v['survived_full_rules_unlock']}` — {v['stage2_summary']}")
    lines.append(f"- **Held-Out & Exploitability Gates:** `{v['strength_robustness_summary']}`")
    lines.append(f"- **Overall Call:** **{v['overall_call']}**")
    lines.append("")

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# Main Orchestrator
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Run V4 Rush-Lock / R5-R15 Bridge Probe (2 Seeds)")
    parser.add_argument("--force", action="store_true", help="Force re-run all stages ignoring .done markers")
    parser.add_argument("--eval-only", action="store_true", help="Skip training stages and run Part 3 eval + scorecard")
    args = parser.parse_args()

    py = sys.executable
    env_info = _verify_env_v2026_5()
    _log(
        f"=== V4 Rush-Lock Probe START | sim_hash={env_info['sim_hash']} | "
        f"{env_info['sim_physics_version']} | {env_info['v4_mask_version']} ==="
    )

    # Pre-verify every external checkpoint upfront (fail fast before spending GPU time!)
    for name, spec in EXTERNAL_CKPTS.items():
        m = _verify_ckpt(spec["path"], spec["expected_hash"])
        _log(f"[PRECHECK] {name:24s} ok (upd={m['update']}, types={m['num_types']}, sha={m['sha256'][:12]})")

    stage1_metas: Dict[str, Dict[str, Any]] = {}
    stage2_metas: Dict[str, Dict[str, Any]] = {}

    if not args.eval_only:
        # Run Stage 1 + Stage 2 sequentially per seed on GPU
        for scfg in SEEDS_CFG:
            tag = scfg["tag"]
            s1_meta = run_stage1_seed(py, scfg, force=args.force)
            stage1_metas[tag] = s1_meta
            s2_meta = run_stage2_seed(py, scfg, s1_meta, force=args.force)
            stage2_metas[tag] = s2_meta
    else:
        for scfg in SEEDS_CFG:
            tag = scfg["tag"]
            stage1_metas[tag] = json.loads(_done_marker(f"stage1_{tag}").read_text(encoding="utf-8"))
            stage2_metas[tag] = json.loads(_done_marker(f"stage2_{tag}").read_text(encoding="utf-8"))

    # Part 3A: Full-Rules Evaluation of all 4 checkpoints + Stage-1 Rush-Locked Gate Diagnostic
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = _make_eval_ctx(device)

    probe_ckpts: Dict[str, Path] = {
        "s1_stage1_locked": Path(stage1_metas["s1"]["ckpt_path"]),
        "s2_stage1_locked": Path(stage1_metas["s2"]["ckpt_path"]),
        "s1_stage2_unlocked": Path(stage2_metas["s1"]["ckpt_path"]),
        "s2_stage2_unlocked": Path(stage2_metas["s2"]["ckpt_path"]),
    }

    _log("=== Part 3A: Stage-1 Gate Diagnostic (Rush-Locked R1 Self-Play, 200 Distinct Seeds) ===")
    stage1_locked_diag: Dict[str, Any] = {}
    for tag in ("s1", "s2"):
        key = f"{tag}_stage1_locked"
        res = eval_selfplay(
            ctx, key, probe_ckpts[key], EXPECTED_SIM_HASH,
            DIAG_LOCKED_SEED_BASE, DIAG_LOCKED_N_SEEDS, rush_lock_until_round=18,
        )
        stage1_locked_diag[key] = res
        _log(
            f"[STAGE1-LOCKED-DIAG] {key}: AvgR={res['avg_round']:.2f} R20+={res['r20_pct']:.1f}% "
            f"R25+={res['r25_pct']:.1f}% UpgFP1={res['upg_farm_p1']:.3f}/g "
            f"Net2-0+={res['net_max_20']:.3f} Net3-0+={res['net_max_30']:.3f} "
            f"SMFC={res['smfc']:.3f} GZ={res['gz']:.3f}"
        )

    _log("=== Part 3A: Full-Rules Self-Play (400 Distinct Seeds 102001..102400, rush_lock=0) ===")
    full_rules_selfplay: Dict[str, Any] = {}
    for mname, mpath in probe_ckpts.items():
        res = eval_selfplay(
            ctx, mname, mpath, EXPECTED_SIM_HASH,
            EVAL_SP_SEED_BASE, EVAL_SP_N_SEEDS, rush_lock_until_round=0,
        )
        full_rules_selfplay[mname] = res
        _log(
            f"[FULL-SP] {mname:20s}: AvgR={res['avg_round']:.2f} R20+={res['r20_pct']:.1f}% "
            f"R22+={res['r22_pct']:.1f}% R25+={res['r25_pct']:.1f}% Draws={res['draw_pct']:.1f}% "
            f"UpgFP1={res['upg_farm_p1']:.3f}/g Net2-0+={res['net_max_20']:.3f} Net3-0+={res['net_max_30']:.3f} "
            f"SMFC={res['smfc']:.3f} GZ={res['gz']:.3f} AceCyc={res['cycle_ace']:.2f}"
        )

    _log("=== Part 3A: Stage-2 vs Stage-1 & Cross-Seed H2H (400 Mirrored Games, Full Rules) ===")
    internal_h2h: Dict[str, Any] = {}
    internal_pairs = [
        ("s1_stage2_unlocked vs s1_stage1_locked", "s1_stage2_unlocked", "s1_stage1_locked", 20261101),
        ("s2_stage2_unlocked vs s2_stage1_locked", "s2_stage2_unlocked", "s2_stage1_locked", 20261102),
        ("s1_stage2_unlocked vs s2_stage2_unlocked", "s1_stage2_unlocked", "s2_stage2_unlocked", 20261103),
    ]
    for label, a_k, b_k, bseed in internal_pairs:
        res, _ = eval_mirrored_pair(
            ctx, a_k, probe_ckpts[a_k], EXPECTED_SIM_HASH, b_k, probe_ckpts[b_k], EXPECTED_SIM_HASH, bseed
        )
        internal_h2h[label] = res
        _log(f"[INT-H2H] {label}: {res['wdl']} | {res['wr_pct']:.2f}% [{res['ci95_lo_pct']:.1f}, {res['ci95_hi_pct']:.1f}] | AvgR={res['avg_round']:.2f}")

    _log("=== Part 3A: In-Pool vs Held-Out V4 vs Canary H2H (400 Mirrored Games/Cell, Full Rules) ===")
    in_pool_h2h: Dict[str, Dict[str, Any]] = {}
    held_out_h2h: Dict[str, Dict[str, Any]] = {}
    canary_h2h: Dict[str, Dict[str, Any]] = {}
    aggregates: Dict[str, Dict[str, Any]] = {}

    bseed_counter = 20261200
    for mname, mpath in probe_ckpts.items():
        in_pool_h2h[mname] = {}
        held_out_h2h[mname] = {}
        canary_h2h[mname] = {}
        ip_recs_by_opp: Dict[str, List[Dict[str, Any]]] = {}
        ho_recs_by_opp: Dict[str, List[Dict[str, Any]]] = {}

        for oname in IN_POOL_V4_OPPS:
            bseed_counter += 1
            spec = EXTERNAL_CKPTS[oname]
            res, recs = eval_mirrored_pair(
                ctx, mname, mpath, EXPECTED_SIM_HASH, oname, spec["path"], spec["expected_hash"], bseed_counter
            )
            in_pool_h2h[mname][oname] = res
            ip_recs_by_opp[oname] = recs
            _log(f"[IN-POOL]  {mname:20s} vs {oname:22s}: {res['wdl']:11s} | {res['wr_pct']:6.2f}% [{res['ci95_lo_pct']:5.1f}, {res['ci95_hi_pct']:5.1f}] | AvgR={res['avg_round']:.2f}")

        for oname in HELD_OUT_V4_OPPS:
            bseed_counter += 1
            spec = EXTERNAL_CKPTS[oname]
            res, recs = eval_mirrored_pair(
                ctx, mname, mpath, EXPECTED_SIM_HASH, oname, spec["path"], spec["expected_hash"], bseed_counter
            )
            held_out_h2h[mname][oname] = res
            ho_recs_by_opp[oname] = recs
            _log(f"[HELD-OUT] {mname:20s} vs {oname:22s}: {res['wdl']:11s} | {res['wr_pct']:6.2f}% [{res['ci95_lo_pct']:5.1f}, {res['ci95_hi_pct']:5.1f}] | AvgR={res['avg_round']:.2f}")

        for oname in CANARY_OPPS:
            bseed_counter += 1
            spec = EXTERNAL_CKPTS[oname]
            res, _ = eval_mirrored_pair(
                ctx, mname, mpath, EXPECTED_SIM_HASH, oname, spec["path"], spec["expected_hash"], bseed_counter
            )
            canary_h2h[mname][oname] = res
            _log(f"[CANARY]   {mname:20s} vs {oname:22s}: {res['wdl']:11s} | {res['wr_pct']:6.2f}% [{res['ci95_lo_pct']:5.1f}, {res['ci95_hi_pct']:5.1f}] | AvgR={res['avg_round']:.2f}")

        ip_mean = bootstrap_mean_across_opps(list(ip_recs_by_opp.values()), n_resamples=BOOT_RESAMPLES, boot_seed=bseed_counter + 1000)
        ho_mean = bootstrap_mean_across_opps(list(ho_recs_by_opp.values()), n_resamples=BOOT_RESAMPLES, boot_seed=bseed_counter + 2000)
        ip_min_opp = min(IN_POOL_V4_OPPS, key=lambda o: in_pool_h2h[mname][o]["wr_pct"])
        ho_min_opp = min(HELD_OUT_V4_OPPS, key=lambda o: held_out_h2h[mname][o]["wr_pct"])
        aggregates[mname] = {
            "in_pool_mean": ip_mean,
            "in_pool_min_opp": ip_min_opp,
            "in_pool_min_pct": in_pool_h2h[mname][ip_min_opp]["wr_pct"],
            "held_out_v4_mean": ho_mean,
            "held_out_min_opp": ho_min_opp,
            "held_out_min_pct": held_out_h2h[mname][ho_min_opp]["wr_pct"],
        }
        _log(
            f"[AGG] {mname:20s}: InPool={ip_mean['mean_pct']:.2f}% (min={in_pool_h2h[mname][ip_min_opp]['wr_pct']:.2f}% vs {ip_min_opp}) | "
            f"HeldOutV4={ho_mean['mean_pct']:.2f}% (min={held_out_h2h[mname][ho_min_opp]['wr_pct']:.2f}% vs {ho_min_opp}) | "
            f"baked_W={canary_h2h[mname]['baked_W']['wr_pct']:.2f}%"
        )

    # Free eval cache before training exploiters to keep VRAM clean
    ctx["model_cache"].clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Select better Stage-2 seed by Held-Out V4 mean WR (tie-broken by In-Pool min WR, then In-Pool mean)
    def _s2_rank_key(mname: str) -> Tuple[float, float, float]:
        ag = aggregates[mname]
        return (
            float(ag["held_out_v4_mean"]["mean_pct"]),
            float(ag["in_pool_min_pct"]),
            float(ag["in_pool_mean"]["mean_pct"]),
        )

    best_s2_name = max(("s1_stage2_unlocked", "s2_stage2_unlocked"), key=_s2_rank_key)
    best_s2_path = probe_ckpts[best_s2_name]
    _log(
        f"=== Part 3B: Selected better Stage-2 seed for Exploitability Check: `{best_s2_name}` "
        f"(HeldOutV4={aggregates[best_s2_name]['held_out_v4_mean']['mean_pct']:.2f}%, "
        f"InPoolMin={aggregates[best_s2_name]['in_pool_min_pct']:.2f}%) ==="
    )

    e1_name = f"exp_e1_self_vs_{best_s2_name}"
    e2_name = f"exp_e2_cross_vs_{best_s2_name}"
    e1_meta = run_exploiter(
        py, e1_name, "E1_self", best_s2_name, best_s2_path, best_s2_path, EXPECTED_SIM_HASH, 11301, force=args.force
    )
    e2_meta = run_exploiter(
        py, e2_name, "E2_cross", best_s2_name, best_s2_path,
        EXTERNAL_CKPTS["c3_t256_fork25"]["path"], EXTERNAL_CKPTS["c3_t256_fork25"]["expected_hash"],
        11302, force=args.force,
    )

    # Evaluate both fresh exploiters under 100% full rules (400 mirrored games vs target!)
    e1_eval, _ = eval_mirrored_pair(
        ctx, e1_name, Path(e1_meta["ckpt_path"]), EXPECTED_SIM_HASH, best_s2_name, best_s2_path, EXPECTED_SIM_HASH, 20261501
    )
    e2_eval, _ = eval_mirrored_pair(
        ctx, e2_name, Path(e2_meta["ckpt_path"]), EXPECTED_SIM_HASH, best_s2_name, best_s2_path, EXPECTED_SIM_HASH, 20261502
    )
    _log(
        f"[EXP-EVAL] {e1_name}: {e1_eval['wdl']} | {e1_eval['wr_pct']:.2f}% [{e1_eval['ci95_lo_pct']:.1f}, {e1_eval['ci95_hi_pct']:.1f}] "
        f"| AvgR={e1_eval['avg_round']:.2f} | upd90={e1_meta['training_curve']['first_upd_ge_90']}"
    )
    _log(
        f"[EXP-EVAL] {e2_name}: {e2_eval['wdl']} | {e2_eval['wr_pct']:.2f}% [{e2_eval['ci95_lo_pct']:.1f}, {e2_eval['ci95_hi_pct']:.1f}] "
        f"| AvgR={e2_eval['avg_round']:.2f} | upd90={e2_meta['training_curve']['first_upd_ge_90']}"
    )

    # Assemble brutally honest verdict
    s1_lock_pass = any(
        stage1_locked_diag[f"{t}_stage1_locked"]["upg_farm_p1"] >= 1.0
        and stage1_locked_diag[f"{t}_stage1_locked"]["r20_pct"] >= 25.0
        for t in ("s1", "s2")
    )
    s2_full_pass = any(
        (full_rules_selfplay[f"{t}_stage2_unlocked"]["upg_farm_p1"] >= 1.0
         or full_rules_selfplay[f"{t}_stage2_unlocked"]["net_max_20"] >= 0.5)
        and full_rules_selfplay[f"{t}_stage2_unlocked"]["r20_pct"] >= 25.0
        for t in ("s1", "s2")
    )
    best_ho = aggregates[best_s2_name]["held_out_v4_mean"]["mean_pct"]
    best_ip_min = aggregates[best_s2_name]["in_pool_min_pct"]
    worst_exp_wr = max(e1_eval["wr_pct"], e2_eval["wr_pct"])

    s1_desc = "; ".join(
        f"{t}: UpgFP1={stage1_locked_diag[f'{t}_stage1_locked']['upg_farm_p1']:.2f}/g, "
        f"Net2-0+={stage1_locked_diag[f'{t}_stage1_locked']['net_max_20']:.2f}, "
        f"R20+={stage1_locked_diag[f'{t}_stage1_locked']['r20_pct']:.1f}%"
        for t in ("s1", "s2")
    )
    s2_desc = "; ".join(
        f"{t}: UpgFP1={full_rules_selfplay[f'{t}_stage2_unlocked']['upg_farm_p1']:.2f}/g, "
        f"Net2-0+={full_rules_selfplay[f'{t}_stage2_unlocked']['net_max_20']:.2f}, "
        f"R20+={full_rules_selfplay[f'{t}_stage2_unlocked']['r20_pct']:.1f}%"
        for t in ("s1", "s2")
    )
    sr_desc = (
        f"Best Stage-2 `{best_s2_name}`: Held-Out V4={best_ho:.2f}% (gate >=55%), "
        f"In-Pool min={best_ip_min:.2f}% (gate >=45%), "
        f"Worst Fresh Exploiter={worst_exp_wr:.2f}% (gate <=75%, "
        f"E1={e1_eval['wr_pct']:.2f}% upd90={e1_meta['training_curve']['first_upd_ge_90']}, "
        f"E2={e2_eval['wr_pct']:.2f}% upd90={e2_meta['training_curve']['first_upd_ge_90']})."
    )

    if s1_lock_pass and s2_full_pass and best_ho >= 55.0 and best_ip_min >= 45.0 and worst_exp_wr <= 75.0:
        overall = "PASS — Rush-lock unlocked R1 farming/R20+ macro AND survived full-rules unlock with strong held-out & exploitability margins."
    elif s1_lock_pass and s2_full_pass:
        overall = "PARTIAL PASS — Rush-lock unlocked R1 farming/R20+ and survived full-rules unlock, but robustness/held-out gates did not all clear."
    elif s1_lock_pass and not s2_full_pass:
        overall = "COLLAPSED ON UNLOCK — Stage 1 unlocked farming/R20+ under rush-lock, but full-rules Stage 2 collapsed back into the R11-R13 rush basin."
    else:
        overall = "FAIL — Even 100% rush-lock until R18 failed to unlock R1 farming/R20+ macro in Stage 1."

    scorecard = {
        "completed_utc": _utc_now(),
        "git_rev": git_short_rev(),
        "env": env_info,
        "training": {
            "stage1": stage1_metas,
            "stage2": stage2_metas,
        },
        "stage1_locked_diagnostic": stage1_locked_diag,
        "full_rules_selfplay": full_rules_selfplay,
        "internal_h2h": internal_h2h,
        "in_pool_h2h": in_pool_h2h,
        "held_out_h2h": held_out_h2h,
        "canary_h2h": canary_h2h,
        "aggregates": aggregates,
        "exploitability": {
            "target_name": best_s2_name,
            "target_ckpt": str(best_s2_path).replace("\\", "/"),
            "exploiters": {
                "E1_self": {
                    "name": e1_name,
                    "init_label": best_s2_name,
                    "train_meta": e1_meta,
                    "eval_vs_target": e1_eval,
                },
                "E2_cross": {
                    "name": e2_name,
                    "init_label": "c3_t256_fork25",
                    "train_meta": e2_meta,
                    "eval_vs_target": e2_eval,
                },
            },
        },
        "verdict": {
            "stage1_unlocked_under_lock": s1_lock_pass,
            "survived_full_rules_unlock": s2_full_pass,
            "stage1_summary": s1_desc,
            "stage2_summary": s2_desc,
            "strength_robustness_summary": sr_desc,
            "overall_call": overall,
        },
    }

    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    sc_json = LOG_ROOT / "scorecard.json"
    sc_md = LOG_ROOT / "scorecard.md"
    sc_json.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    write_scorecard_markdown(scorecard, sc_md)
    _log(f"=== SAVED scorecard -> {sc_json} & {sc_md} ===")
    _log(f"=== VERDICT: {overall} ===")


if __name__ == "__main__":
    main()
