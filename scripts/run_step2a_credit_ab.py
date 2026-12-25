"""
Step 2a — V4 Pure-RL Credit A/B (`--gae-lambda in {0.95, 0.99}` from `v4_macro_v1`, 2 seeds each).

Frozen physics: `sim_hash = c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228`.
Pure RL only (`--shaping 0.0`, `--bc-kl-coef 0.0`), pure R1 starts (`--fork-prob 0.0`, no fork archive).
Baked `W` (`checkpoints_step0/v4_bc_weighted_baked.pt`) is strictly benchmark-only.

Stages (resumable via `.done_<stage>.json` under `logs/step2a_credit_ab/`):
  1. `init_pool`         : Build & verify pruned 6-opponent training league pool (`checkpoints_step2a/init_pool/`).
  2. `train_lam095_s301` : Train `lam095_s301` (`--gae-lambda 0.95 --seed 301`, 650 updates).
  3. `train_lam095_s302` : Train `lam095_s302` (`--gae-lambda 0.95 --seed 302`, 650 updates).
  4. `train_lam099_s301` : Train `lam099_s301` (`--gae-lambda 0.99 --seed 301`, 650 updates).
  5. `train_lam099_s302` : Train `lam099_s302` (`--gae-lambda 0.99 --seed 302`, 650 updates).
  6. `eval_step2a`       : Evaluate all 4 models on 200 fresh matched seeds (`97001..97200`) x 2 seats = 400
                           mirrored games/cell (native `1.0/stoch` vs 5 opponents + `0.5/greedy` decoding
                           gap check vs 3 legacy PPOs), behavioral diagnostics, paired bootstrap CIs,
                           and write `logs/step2a_credit_ab/scorecard.json` & `scorecard.md`.
"""

from __future__ import annotations

import argparse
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
    V4_OBS_DIM,
    V4_P1_COMPACT_DIM,
    SpatialDFAGruPolicy,
    _make_bit_masks_64,
    _make_v4_swap_cols,
    reconstruct_v4_p1_from_compact,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
    load_spatial_model,
)
from scripts.eval_decoding_ablation import _act_spatial_stateless
from scripts.eval_step0_calibration import (
    HEAD_P0_COARSE,
    HEAD_P0_FINE,
    HEAD_P0_TYPE,
    HEAD_P1_COARSE,
    HEAD_P1_FINE,
    HEAD_P1_TYPE,
    bootstrap_diff_across_opps,
    bootstrap_diff_ci,
    bootstrap_mean_across_opps,
    bootstrap_single_ci,
    paired_seed_scores,
    spatial_temp_of,
)
from scripts.eval_teacher_transfer import (
    EXPECTED_SIM_HASH,
    V4_ACTION_NAMES,
    git_short_rev,
    sha256_file,
)

DATA_DIR = "data"
MAP_PATH = "data/maps/offside.toml"
INIT_CKPT = Path("checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt")

CKPT_ROOT = Path("checkpoints_step2a")
POOL_DIR = CKPT_ROOT / "init_pool"
LOG_ROOT = Path("logs/step2a_credit_ab")

UPDATES = 650
NUM_ENVS = 1024
ROLLOUT_STEPS = 128
FRAME_SKIP = 6
MAX_TICKS = 20000

EVAL_SEED_BASE = 97001
EVAL_N_SEEDS = 200  # 97001..97200 x 2 seats = 400 mirrored games / cell
BOOT_RESAMPLES = 5000

# Pruned 6-opponent training league pool (strictly NO baked W!)
INIT_POOL_SPEC: List[Tuple[str, Path]] = [
    ("pool_v4_macro_v1.pt", Path("checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt")),
    ("pool_exp_macro.pt", Path("checkpoints_macro_v1/exploiter_vs_macro_v1/spatial_latest.pt")),
    ("pool_v4_champ_v3.pt", Path("checkpoints_gate4/v4_champ_v3/spatial_latest.pt")),
    ("pool_v4_psro_g3.pt", Path("checkpoints_psro/v4_psro_g3/spatial_latest.pt")),
    ("pool_exp_g2.pt", Path("checkpoints_psro/exp_g2/spatial_latest.pt")),
    ("pool_exp_g3.pt", Path("checkpoints_psro/exp_g3/spatial_latest.pt")),
]

RUNS: List[Dict[str, Any]] = [
    {"name": "lam095_s301", "gae_lambda": 0.95, "arm": "lam095", "seed": 301},
    {"name": "lam095_s302", "gae_lambda": 0.95, "arm": "lam095", "seed": 302},
    {"name": "lam099_s301", "gae_lambda": 0.99, "arm": "lam099", "seed": 301},
    {"name": "lam099_s302", "gae_lambda": 0.99, "arm": "lam099", "seed": 302},
]

EVAL_OPPS_ALL: List[Tuple[str, Path]] = [
    ("v4_macro_v1", Path("checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt")),
    ("exp_macro", Path("checkpoints_macro_v1/exploiter_vs_macro_v1/spatial_latest.pt")),
    ("exp_g3", Path("checkpoints_psro/exp_g3/spatial_latest.pt")),
    ("v4_psro_g3", Path("checkpoints_psro/v4_psro_g3/spatial_latest.pt")),
    ("baked_W", Path("checkpoints_step0/v4_bc_weighted_baked.pt")),
]
LEGACY_PPO_OPPS = ["v4_macro_v1", "exp_macro", "exp_g3"]

# V4 obs tower layout: own towers live at [220..508) = 24 slots x 12 floats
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


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    line = f"[{_utc_now()}] {msg}"
    print(line, flush=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    with open(LOG_ROOT / "orchestrator.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _verify_env_sim_hash() -> str:
    cur_hash = str(btdb_env.sim_hash(DATA_DIR, [MAP_PATH]))
    if cur_hash != EXPECTED_SIM_HASH:
        raise RuntimeError(
            f"FATAL sim_hash mismatch! expected={EXPECTED_SIM_HASH}, got={cur_hash}. "
            "Do NOT modify crates/btdb-sim/, crates/btdb-py/, or data/*.toml!"
        )
    return cur_hash


def _verify_ckpt_sim_hash(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    h = str(ck.get("sim_hash", ""))
    if h != EXPECTED_SIM_HASH:
        raise RuntimeError(
            f"Checkpoint sim_hash mismatch for {path}: got '{h}', expected '{EXPECTED_SIM_HASH}'"
        )
    return {
        "path": str(path),
        "sim_hash": h,
        "sha256": sha256_file(str(path)),
        "update": int(ck.get("update", 0)),
        "sim2real": bool(ck.get("sim2real", False)),
        "critic_arch": str(ck.get("critic_arch", "")),
        "vf_loss": str(ck.get("vf_loss", "")),
    }


def _copy_atomic(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Missing source file: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _done_marker(stage: str) -> Path:
    return LOG_ROOT / f".done_{stage}.json"


def _write_done_marker(stage: str, payload: Dict[str, Any]) -> None:
    marker = _done_marker(stage)
    marker.parent.mkdir(parents=True, exist_ok=True)
    tmp = marker.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, marker)


def _verify_pool_integrity() -> List[str]:
    expected_names = sorted(name for name, _ in INIT_POOL_SPEC)
    actual_files = sorted(p.name for p in POOL_DIR.glob("*.pt"))
    if actual_files != expected_names:
        raise RuntimeError(
            f"Pool integrity violation in {POOL_DIR}: expected {expected_names}, found {actual_files}"
        )
    for name in expected_names:
        _verify_ckpt_sim_hash(POOL_DIR / name)
    return expected_names


def stage_build_init_pool(force: bool = False) -> Dict[str, Any]:
    stage = "init_pool"
    marker = _done_marker(stage)
    if marker.exists() and not force:
        _verify_pool_integrity()
        _log(f"[SKIP] Stage `{stage}` already completed and verified (6 pool ckpts).")
        return json.loads(marker.read_text(encoding="utf-8"))

    _log(f"[START] Stage `{stage}`: building pruned 6-opponent training league pool at {POOL_DIR}")
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    expected_names = {name for name, _ in INIT_POOL_SPEC}
    for stray in POOL_DIR.glob("*.pt"):
        if stray.name not in expected_names:
            stray.unlink()
            _log(f"[POOL] Removed unexpected file {stray}")

    entries: List[Dict[str, Any]] = []
    for dst_name, src_path in INIT_POOL_SPEC:
        src_meta = _verify_ckpt_sim_hash(src_path)
        dst_path = POOL_DIR / dst_name
        _copy_atomic(src_path, dst_path)
        dst_meta = _verify_ckpt_sim_hash(dst_path)
        assert dst_meta["sha256"] == src_meta["sha256"]
        entries.append({
            "pool_file": str(dst_path),
            "source": str(src_path),
            "sha256": dst_meta["sha256"],
            "sim_hash": dst_meta["sim_hash"],
            "sim2real": dst_meta["sim2real"],
        })
        _log(f"[POOL] Copied (atomic) {dst_path} <- {src_path} (sim_hash OK, s2r={dst_meta['sim2real']})")

    _verify_pool_integrity()
    payload = {
        "stage": stage,
        "completed_utc": _utc_now(),
        "sim_hash": EXPECTED_SIM_HASH,
        "pool_dir": str(POOL_DIR),
        "count": len(entries),
        "entries": entries,
    }
    _write_done_marker(stage, payload)
    _log(f"[DONE]  Stage `{stage}`: verified 6 clean non-dead opponents (strictly no baked W).")
    return payload


def _parse_learners_from_log(log_path: Path) -> Optional[int]:
    if not log_path.exists():
        return None
    text = log_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"\[SPATIAL-PPO\][^\n]*learners=(\d+)", text)
    return int(m.group(1)) if m else None


def _build_train_cmd(py: str, run_cfg: Dict[str, Any]) -> Tuple[List[str], Path, Path]:
    name = run_cfg["name"]
    save_dir = CKPT_ROOT / name
    log_file = LOG_ROOT / f"{name}.log"
    cmd = [
        py, "rl/train_spatial.py",
        "--init-ckpt", str(INIT_CKPT),
        "--critic-arch", "separate_gru",
        "--vf-loss", "bce",
        "--sim2real",
        "--gamma", "1.0",
        "--gae-lambda", f"{run_cfg['gae_lambda']:.2f}",
        "--shaping", "0.0",
        "--bc-kl-coef", "0.0",
        "--fork-prob", "0.0",
        "--mode", "23",
        "--league-dir", str(POOL_DIR),
        "--league-frac", "0.5",
        "--pfsp-ema-alpha", "0.02",
        "--cycle-updates", "0",
        "--num-envs", str(NUM_ENVS),
        "--rollout-steps", str(ROLLOUT_STEPS),
        "--no-async-ppo",
        "--ppo-epochs", "2",
        "--target-kl", "0.02",
        "--lr", "1.0e-4",
        "--lr-end", "2.0e-5",
        "--lr-schedule", "cosine",
        "--ent-coef", "0.002",
        "--ent-coef-end", "0.0004",
        "--spatial-ent-coef", "0.00006",
        "--spatial-ent-coef-end", "0.00001",
        "--critic-warmup-updates", "15",
        "--type-explore-eps", "0.0",
        "--coarse-explore-eps", "0.0",
        "--eval-games", "0",
        "--updates", str(UPDATES),
        "--seed", str(run_cfg["seed"]),
        "--run-name", name,
        "--save-dir", str(save_dir),
        "--log-file", str(log_file),
    ]
    return cmd, save_dir / "spatial_latest.pt", log_file


def stage_train_run(py: str, run_cfg: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    name = run_cfg["name"]
    stage = f"train_{name}"
    marker = _done_marker(stage)
    cmd, ckpt_path, log_file = _build_train_cmd(py, run_cfg)

    if marker.exists() and not force:
        meta = json.loads(marker.read_text(encoding="utf-8"))
        _verify_ckpt_sim_hash(ckpt_path)
        _log(
            f"[SKIP] Stage `{stage}` already completed "
            f"(L={meta.get('learners')}, learner_transitions={meta.get('total_learner_transitions'):,})."
        )
        return meta

    _verify_pool_integrity()
    _verify_ckpt_sim_hash(INIT_CKPT)
    _log(f"[START] Stage `{stage}` (gae_lambda={run_cfg['gae_lambda']}, seed={run_cfg['seed']})")
    _log(f"[CMD]   {' '.join(cmd)}")

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        _log(f"[FAIL]  Stage `{stage}` exited with rc={proc.returncode} after {elapsed:.1f}s")
        raise RuntimeError(f"Stage `{stage}` failed with rc={proc.returncode}")

    # Verify pool stayed clean & checkpoint is valid
    _verify_pool_integrity()
    ckpt_meta = _verify_ckpt_sim_hash(ckpt_path)
    if ckpt_meta["update"] != UPDATES:
        raise RuntimeError(f"Expected update={UPDATES} in {ckpt_path}, got {ckpt_meta['update']}")

    learners = _parse_learners_from_log(log_file)
    if learners is None:
        raise RuntimeError(f"Could not parse exact learner count L from {log_file}")
    total_transitions = UPDATES * ROLLOUT_STEPS * learners

    payload = {
        "stage": stage,
        "run_name": name,
        "arm": run_cfg["arm"],
        "gae_lambda": run_cfg["gae_lambda"],
        "seed": run_cfg["seed"],
        "completed_utc": _utc_now(),
        "elapsed_s": round(elapsed, 2),
        "sim_hash": EXPECTED_SIM_HASH,
        "updates": UPDATES,
        "rollout_steps": ROLLOUT_STEPS,
        "num_envs": NUM_ENVS,
        "learners": learners,
        "total_learner_transitions": total_transitions,
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": ckpt_meta["sha256"],
        "log_file": str(log_file),
        "cmd": cmd,
    }
    _write_done_marker(stage, payload)
    _log(
        f"[DONE]  Stage `{stage}` finished in {elapsed/60.0:.2f} min | "
        f"L={learners} learners | total_learner_transitions={total_transitions:,} "
        f"(650 * 128 * {learners}) | ckpt={ckpt_path}"
    )
    return payload


# =============================================================================
# Evaluation Engine (stateless per-env counter RNG, sim2real=True, GRU reset)
# =============================================================================

@torch.no_grad()
def _run_seat_batch_diag(
    m_p0: SpatialDFAGruPolicy,
    k_p0: torch.Tensor,
    t_p0: float,
    sp_p0: str,
    m_p1: SpatialDFAGruPolicy,
    k_p1: torch.Tensor,
    t_p1: float,
    sp_p1: str,
    seed_base: int,
    n_seeds: int,
    env: btdb_env.VecOffsideEnv,
    ctx: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Runs `n_seeds` parallel V4 spatial games with P0=`m_p0` vs P1=`m_p1` on seeds `seed_base..seed_base+n_seeds-1`.
    Returns `(p0_recs, p1_recs)` with per-game outcomes and behavioral diagnostics for both seats.
    """
    B = int(n_seeds)
    device = ctx["device"]
    amp_dtype = ctx["amp_dtype"]
    s2r_mask = ctx["s2r_mask"]
    bit_masks_64 = ctx["bit_masks_64"]
    swap_cols = ctx["swap_cols"]
    arange_cache = ctx["arange_cache"]
    sp_t0 = spatial_temp_of(sp_p0)
    sp_t1 = spatial_temp_of(sp_p1)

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
    term_rounds = np.zeros(B, dtype=np.int32)
    max_rounds = np.zeros(B, dtype=np.int32)

    p0_acts = np.zeros((B, SPATIAL_NUM_TYPES), dtype=np.int32)
    p1_acts = np.zeros((B, SPATIAL_NUM_TYPES), dtype=np.int32)
    p0_steps = np.zeros(B, dtype=np.int32)
    p1_steps = np.zeros(B, dtype=np.int32)

    # Track max concurrent 2-0+, 3-0+, 4-0+ Farms on own board per game (GPU tensors)
    max20_p0 = torch.zeros((B,), dtype=torch.int32, device=device)
    max20_p1 = torch.zeros((B,), dtype=torch.int32, device=device)
    max30_p0 = torch.zeros((B,), dtype=torch.int32, device=device)
    max30_p1 = torch.zeros((B,), dtype=torch.int32, device=device)
    max40_p0 = torch.zeros((B,), dtype=torch.int32, device=device)
    max40_p1 = torch.zeros((B,), dtype=torch.int32, device=device)

    max_steps = (MAX_TICKS // FRAME_SKIP) + 16
    for step in range(max_steps):
        if finished.all():
            break

        o0_raw = torch.from_numpy(obs0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        o1_g28 = torch.from_numpy(obs1_c).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
        reconstruct_v4_p1_from_compact(o0_raw, o1_g28, swap_cols, out=o1_full)

        # Behavioral board state telemetry on active games (before sim2real mask)
        active_np = ~finished
        active_g = torch.from_numpy(active_np).to(device, non_blocking=True)

        tw0 = o0_raw[:, OWN_TOWERS_START:OWN_TOWERS_END].view(B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
        is_farm0 = (tw0[..., 0] > 0.5) & (tw0[..., 2] > 0.5)
        p1_tier0 = torch.round(tw0[..., 6].float() * 4.0)
        n20_0 = (is_farm0 & (p1_tier0 >= 2.0)).sum(dim=1, dtype=torch.int32)
        n30_0 = (is_farm0 & (p1_tier0 >= 3.0)).sum(dim=1, dtype=torch.int32)
        n40_0 = (is_farm0 & (p1_tier0 >= 4.0)).sum(dim=1, dtype=torch.int32)
        max20_p0 = torch.where(active_g, torch.maximum(max20_p0, n20_0), max20_p0)
        max30_p0 = torch.where(active_g, torch.maximum(max30_p0, n30_0), max30_p0)
        max40_p0 = torch.where(active_g, torch.maximum(max40_p0, n40_0), max40_p0)

        tw1 = o1_full[:, OWN_TOWERS_START:OWN_TOWERS_END].view(B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
        is_farm1 = (tw1[..., 0] > 0.5) & (tw1[..., 2] > 0.5)
        p1_tier1 = torch.round(tw1[..., 6].float() * 4.0)
        n20_1 = (is_farm1 & (p1_tier1 >= 2.0)).sum(dim=1, dtype=torch.int32)
        n30_1 = (is_farm1 & (p1_tier1 >= 3.0)).sum(dim=1, dtype=torch.int32)
        n40_1 = (is_farm1 & (p1_tier1 >= 4.0)).sum(dim=1, dtype=torch.int32)
        max20_p1 = torch.where(active_g, torch.maximum(max20_p1, n20_1), max20_p1)
        max30_p1 = torch.where(active_g, torch.maximum(max30_p1, n30_1), max30_p1)
        max40_p1 = torch.where(active_g, torch.maximum(max40_p1, n40_1), max40_p1)

        o0_act = apply_sim2real_obs_mask(o0_raw, s2r_mask)
        o1_act = apply_sim2real_obs_mask(o1_full, s2r_mask)
        tm0_g = torch.from_numpy(tm0).to(device, non_blocking=True)
        tm1_g = torch.from_numpy(tm1).to(device, non_blocking=True)
        mi_g = torch.from_numpy(mids).to(device, non_blocking=True)

        at0, ac0, af0, h0 = _act_spatial_stateless(
            m_p0, env, 0, o0_act, tm0_g, mi_g, k_p0, h0,
            bit_masks_64, seeds_i64, step, HEAD_P0_TYPE, HEAD_P0_COARSE, HEAD_P0_FINE,
            t_p0, sp_t0, arange_cache,
        )
        at1, ac1, af1, h1 = _act_spatial_stateless(
            m_p1, env, 1, o1_act, tm1_g, mi_g, k_p1, h1,
            bit_masks_64, seeds_i64, step, HEAD_P1_TYPE, HEAD_P1_COARSE, HEAD_P1_FINE,
            t_p1, sp_t1, arange_cache,
        )

        active_idx = np.flatnonzero(active_np)
        if active_idx.size > 0:
            p0_acts[active_idx, at0[active_idx]] += 1
            p1_acts[active_idx, at1[active_idx]] += 1
            p0_steps[active_idx] += 1
            p1_steps[active_idx] += 1

        env.step_spatial_into_bf16(
            at0, ac0, af0, at1, ac1, af1,
            obs0, tm0, None, rew, done, rnd, win,
            obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids,
        )

        max_rounds[active_np] = np.maximum(max_rounds[active_np], rnd[active_np])

        d_new = (done > 0.5) & (~finished)
        if d_new.any():
            di = np.flatnonzero(d_new)
            w_arr = win[di]
            outcomes_p0[di] = w_arr
            scores_p0[di] = np.where(w_arr > 0, 1.0, np.where(w_arr < 0, 0.0, 0.5))
            term_rounds[di] = rnd[di]
            max_rounds[di] = np.maximum(max_rounds[di], rnd[di])
            finished[di] = True

            dg = torch.from_numpy(d_new).to(device)
            h0[:, dg, :] = 0.0
            h1[:, dg, :] = 0.0

    assert finished.all(), "Some evaluation games did not finish within max_steps!"

    m20_0 = max20_p0.cpu().numpy()
    m20_1 = max20_p1.cpu().numpy()
    m30_0 = max30_p0.cpu().numpy()
    m30_1 = max30_p1.cpu().numpy()
    m40_0 = max40_p0.cpu().numpy()
    m40_1 = max40_p1.cpu().numpy()

    def _pack_rec(i: int, seat: int, score: float, outcome: str, acts_row: np.ndarray, steps: int,
                  m20: int, m30: int, m40: int) -> Dict[str, Any]:
        tr = int(term_rounds[i])
        mr = int(max_rounds[i])
        return {
            "seed": int(seed_base + i),
            "seat": int(seat),
            "score": float(score),
            "outcome": outcome,
            "terminal_round": tr,
            "max_round": mr,
            "r20_plus": bool(mr >= 20),
            "r25_plus": bool(mr >= 25),
            "steps": int(steps),
            "noop": int(acts_row[0]),
            "UpgFarmP1": int(acts_row[IDX_UPG_FARM_P1]),
            "Max20Plus": int(m20),
            "Max30Plus": int(m30),
            "Max40Plus": int(m40),
            "SMFC": int(acts_row[IDX_SMFC]),
            "CycleAcePath": int(acts_row[IDX_CYCLE_ACE]),
            "PlaceFarm": int(acts_row[IDX_PLACE_FARM]),
            "PlaceAce": int(acts_row[IDX_PLACE_ACE]),
            "PlaceDart": int(acts_row[IDX_PLACE_DART]),
            "GZ": int(acts_row[IDX_GZ]),
            "TB": int(acts_row[IDX_TB]),
            "BB": int(acts_row[IDX_BB]),
        }

    p0_recs: List[Dict[str, Any]] = []
    p1_recs: List[Dict[str, Any]] = []
    for i in range(B):
        out0 = "W" if outcomes_p0[i] > 0 else ("L" if outcomes_p0[i] < 0 else "D")
        out1 = "L" if out0 == "W" else ("W" if out0 == "L" else "D")
        p0_recs.append(_pack_rec(i, 0, float(scores_p0[i]), out0, p0_acts[i], int(p0_steps[i]),
                                 int(m20_0[i]), int(m30_0[i]), int(m40_0[i])))
        p1_recs.append(_pack_rec(i, 1, 1.0 - float(scores_p0[i]), out1, p1_acts[i], int(p1_steps[i]),
                                 int(m20_1[i]), int(m30_1[i]), int(m40_1[i])))
    return p0_recs, p1_recs


def _run_mirrored_cell(
    m_cand: SpatialDFAGruPolicy,
    k_cand: torch.Tensor,
    t_cand: float,
    sp_cand: str,
    m_opp: SpatialDFAGruPolicy,
    k_opp: torch.Tensor,
    t_opp: float,
    sp_opp: str,
    env: btdb_env.VecOffsideEnv,
    ctx: Dict[str, Any],
) -> List[Dict[str, Any]]:
    recs_s0, _ = _run_seat_batch_diag(
        m_cand, k_cand, t_cand, sp_cand,
        m_opp, k_opp, t_opp, sp_opp,
        EVAL_SEED_BASE, EVAL_N_SEEDS, env, ctx,
    )
    _, recs_s1 = _run_seat_batch_diag(
        m_opp, k_opp, t_opp, sp_opp,
        m_cand, k_cand, t_cand, sp_cand,
        EVAL_SEED_BASE, EVAL_N_SEEDS, env, ctx,
    )
    return recs_s0 + recs_s1


def _summarize_cell(recs: List[Dict[str, Any]], boot_seed: int) -> Dict[str, Any]:
    n = len(recs)
    w = sum(1 for r in recs if r["outcome"] == "W")
    d = sum(1 for r in recs if r["outcome"] == "D")
    l = sum(1 for r in recs if r["outcome"] == "L")
    dec_n = w + l
    dec_wr = round(100.0 * w / dec_n, 2) if dec_n > 0 else None
    score_pct = round(100.0 * (w + 0.5 * d) / max(n, 1), 2)
    ci = bootstrap_single_ci(recs, n_resamples=BOOT_RESAMPLES, boot_seed=boot_seed)
    p0 = [r for r in recs if r["seat"] == 0]
    p1 = [r for r in recs if r["seat"] == 1]
    p0_pct = round(100.0 * sum(r["score"] for r in p0) / max(len(p0), 1), 2)
    p1_pct = round(100.0 * sum(r["score"] for r in p1) / max(len(p1), 1), 2)

    def _mean(k: str) -> float:
        return round(float(np.mean([r[k] for r in recs])), 2) if recs else 0.0

    tot_steps = sum(r["steps"] for r in recs)
    tot_noop = sum(r["noop"] for r in recs)
    return {
        "n": n,
        "wins": w,
        "draws": d,
        "losses": l,
        "wdl": f"{w}-{d}-{l}",
        "decisive_wr_pct": dec_wr,
        "score_pct": score_pct,
        "ci95_lo_pct": ci["ci95_lo_pct"],
        "ci95_hi_pct": ci["ci95_hi_pct"],
        "p0_score_pct": p0_pct,
        "p1_score_pct": p1_pct,
        "avg_round": _mean("terminal_round"),
        "r20_plus_pct": round(100.0 * sum(1 for r in recs if r["r20_plus"]) / max(n, 1), 2),
        "r25_plus_pct": round(100.0 * sum(1 for r in recs if r["r25_plus"]) / max(n, 1), 2),
        "upg_farm_p1_per_g": _mean("UpgFarmP1"),
        "max_20_plus_per_g": _mean("Max20Plus"),
        "max_30_plus_per_g": _mean("Max30Plus"),
        "max_40_plus_per_g": _mean("Max40Plus"),
        "smfc_per_g": _mean("SMFC"),
        "cycle_ace_path_per_g": _mean("CycleAcePath"),
        "place_farm_per_g": _mean("PlaceFarm"),
        "place_ace_per_g": _mean("PlaceAce"),
        "place_dart_per_g": _mean("PlaceDart"),
        "gz_per_g": _mean("GZ"),
        "tb_per_g": _mean("TB"),
        "bb_per_g": _mean("BB"),
        "noop_pct": round(100.0 * tot_noop / max(tot_steps, 1), 2),
    }


def _bootstrap_pooled_arm_diff(
    recs_arm_a_by_seed: List[List[List[Dict[str, Any]]]],  # [train_seed_idx][opp_idx] -> recs
    recs_arm_b_by_seed: List[List[List[Dict[str, Any]]]],  # [train_seed_idx][opp_idx] -> recs
    boot_seed: int,
) -> Dict[str, Any]:
    """
    Paired-by-eval-seed bootstrap for `(Arm A - Arm B)` pooled across training seeds and opponents.
    For each eval seed k in 97001..97200:
      arm_a_k = mean over (train_seeds x opps) of mirrored 2-seat score on eval seed k
      arm_b_k = mean over (train_seeds x opps) of mirrored 2-seat score on eval seed k
      diff_k  = 100.0 * (arm_a_k - arm_b_k)
    Resamples the 200 eval seeds 5,000 times.
    """
    assert len(recs_arm_a_by_seed) == len(recs_arm_b_by_seed)
    seed_ref = None
    a_arrs: List[np.ndarray] = []
    b_arrs: List[np.ndarray] = []
    for opps_a, opps_b in zip(recs_arm_a_by_seed, recs_arm_b_by_seed):
        assert len(opps_a) == len(opps_b)
        for ra, rb in zip(opps_a, opps_b):
            sa, aa = paired_seed_scores(ra)
            sb, ab = paired_seed_scores(rb)
            assert sa == sb
            if seed_ref is None:
                seed_ref = sa
            else:
                assert sa == seed_ref
            a_arrs.append(aa)
            b_arrs.append(ab)
    a_mean_per_seed = np.mean(np.stack(a_arrs, axis=0), axis=0)
    b_mean_per_seed = np.mean(np.stack(b_arrs, axis=0), axis=0)
    diffs = 100.0 * (a_mean_per_seed - b_mean_per_seed)
    obs_a = 100.0 * float(np.mean(a_mean_per_seed))
    obs_b = 100.0 * float(np.mean(b_mean_per_seed))
    obs_d = float(np.mean(diffs))
    rng = np.random.default_rng(boot_seed)
    n_s = len(seed_ref)
    idx = rng.integers(0, n_s, size=(BOOT_RESAMPLES, n_s))
    boots_d = diffs[idx].mean(axis=1)
    boots_a = 100.0 * a_mean_per_seed[idx].mean(axis=1)
    boots_b = 100.0 * b_mean_per_seed[idx].mean(axis=1)
    lo = float(np.percentile(boots_d, 2.5))
    hi = float(np.percentile(boots_d, 97.5))
    return {
        "n_eval_seeds": n_s,
        "arm_a_mean_pct": round(obs_a, 2),
        "arm_a_ci95_pct": [round(float(np.percentile(boots_a, 2.5)), 2), round(float(np.percentile(boots_a, 97.5)), 2)],
        "arm_b_mean_pct": round(obs_b, 2),
        "arm_b_ci95_pct": [round(float(np.percentile(boots_b, 2.5)), 2), round(float(np.percentile(boots_b, 97.5)), 2)],
        "mean_diff_pp": round(obs_d, 2),
        "ci95_lo_pp": round(lo, 2),
        "ci95_hi_pp": round(hi, 2),
        "excludes_zero": bool(lo > 0.0 or hi < 0.0),
    }


def _aggregate_diag(recs_list: List[List[Dict[str, Any]]]) -> Dict[str, Any]:
    flat = [r for sub in recs_list for r in sub]
    n = len(flat)
    w = sum(1 for r in flat if r["outcome"] == "W")
    d = sum(1 for r in flat if r["outcome"] == "D")
    l = sum(1 for r in flat if r["outcome"] == "L")
    dec_n = w + l
    tot_steps = sum(r["steps"] for r in flat)
    tot_noop = sum(r["noop"] for r in flat)
    return {
        "n": n,
        "wdl": f"{w}-{d}-{l}",
        "decisive_wr_pct": round(100.0 * w / dec_n, 2) if dec_n > 0 else None,
        "score_pct": round(100.0 * (w + 0.5 * d) / max(n, 1), 2),
        "upg_farm_p1_per_g": round(float(np.mean([r["UpgFarmP1"] for r in flat])), 2),
        "max_20_plus_per_g": round(float(np.mean([r["Max20Plus"] for r in flat])), 2),
        "smfc_per_g": round(float(np.mean([r["SMFC"] for r in flat])), 2),
        "cycle_ace_path_per_g": round(float(np.mean([r["CycleAcePath"] for r in flat])), 2),
        "avg_round": round(float(np.mean([r["terminal_round"] for r in flat])), 2),
        "r20_plus_pct": round(100.0 * sum(1 for r in flat if r["r20_plus"]) / max(n, 1), 2),
        "r25_plus_pct": round(100.0 * sum(1 for r in flat if r["r25_plus"]) / max(n, 1), 2),
        "noop_pct": round(100.0 * tot_noop / max(tot_steps, 1), 2),
    }


def _fmt_dec_wr(v: Optional[float]) -> str:
    return "n/a" if v is None else f"{v:.2f}%"


def _render_scorecard_md(sc: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Step 2a: V4 Pure-RL Credit A/B (`--gae-lambda in {0.95, 0.99}`)",
        "",
        f"- **Generated (UTC):** `{sc['generated_utc']}`",
        f"- **Git Rev:** `{sc['git_rev']}`",
        f"- **Verified `sim_hash`:** `{sc['sim_hash']}`",
        f"- **Init Checkpoint:** `{INIT_CKPT}` (`sim2real=True`, pure R1 starts `--fork-prob 0.0`, pure RL `--shaping 0.0 --bc-kl-coef 0.0`)",
        f"- **Training League Pool:** `{POOL_DIR}` (6 frozen clean checkpoints; baked `W` strictly benchmark-only)",
        f"- **Eval Protocol:** `200` fresh unused matched seeds (`{EVAL_SEED_BASE}..{EVAL_SEED_BASE + EVAL_N_SEEDS - 1}`) x `2` seats = `400` mirrored games/cell | stateless per-env counter RNG | `sim2real=True` | GRU reset per game | R1 Offside (`frame_skip={FRAME_SKIP}`, `max_ticks={MAX_TICKS}`) | paired-by-seed bootstrap 95% CIs (`{BOOT_RESAMPLES}` resamples)",
        "",
        "## 1. Training Runs & Exact Learner Transitions",
        "",
        "| Run | `gae_lambda` | Seed | Updates | Learners (`L`) | Total Learner Transitions (`650 * 128 * L`) | Wall Time (min) | Checkpoint |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in RUNS:
        tm = sc["training_runs"][r["name"]]
        lines.append(
            f"| `{r['name']}` | `{r['gae_lambda']:.2f}` | `{r['seed']}` | `{tm['updates']}` | "
            f"`{tm['learners']}` | `{tm['total_learner_transitions']:,}` | "
            f"{tm['elapsed_s']/60.0:.2f} | `{tm['ckpt_path']}` |"
        )

    lines += [
        "",
        "## 2. Native Evaluation (`T=1.0/stoch` vs `T=1.0/stoch`)",
        "",
        "| Model | Opponent | W-D-L | Decisive WR `W/(W+L)` | Score `(W+0.5D)/N` [95% Boot CI] | P0 / P1 | AvgR | R20+% | R25+% |",
        "| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: | ---: |",
    ]
    for r in RUNS:
        mname = r["name"]
        for opp_name, _ in EVAL_OPPS_ALL:
            c = sc["native_cells"][mname][opp_name]
            lines.append(
                f"| `{mname}` | `{opp_name}` | `{c['wdl']}` | {_fmt_dec_wr(c['decisive_wr_pct'])} | "
                f"**{c['score_pct']:.2f}%** [{c['ci95_lo_pct']:.2f}%, {c['ci95_hi_pct']:.2f}%] | "
                f"{c['p0_score_pct']:.1f}% / {c['p1_score_pct']:.1f}% | "
                f"{c['avg_round']:.2f} | {c['r20_plus_pct']:.1f}% | {c['r25_plus_pct']:.1f}% |"
            )

    lines += [
        "",
        "### Per-Model Native Summary (Mean vs 3 Legacy PPOs & All 5 Opponents)",
        "",
        "| Model | vs Init (`v4_macro_v1`) | Mean vs 3 Legacy PPOs (`v4_macro_v1`, `exp_macro`, `exp_g3`) | Mean vs All 5 (incl. `v4_psro_g3`, `baked_W`) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for r in RUNS:
        mname = r["name"]
        s_init = sc["native_cells"][mname]["v4_macro_v1"]
        s3 = sc["model_aggregates"][mname]["mean_vs_3ppo_native"]
        s5 = sc["model_aggregates"][mname]["mean_vs_all5_native"]
        lines.append(
            f"| `{mname}` | **{s_init['score_pct']:.2f}%** [{s_init['ci95_lo_pct']:.2f}%, {s_init['ci95_hi_pct']:.2f}%] (`{s_init['wdl']}`, dec {_fmt_dec_wr(s_init['decisive_wr_pct'])}) | "
            f"**{s3['mean_pct']:.2f}%** [{s3['ci95_lo_pct']:.2f}%, {s3['ci95_hi_pct']:.2f}%] (`{s3['wdl']}`, dec {_fmt_dec_wr(s3['decisive_wr_pct'])}) | "
            f"**{s5['mean_pct']:.2f}%** [{s5['ci95_lo_pct']:.2f}%, {s5['ci95_hi_pct']:.2f}%] (`{s5['wdl']}`, dec {_fmt_dec_wr(s5['decisive_wr_pct'])}) |"
        )

    lines += [
        "",
        "## 3. Decoding Gap Check (`T=0.5/greedy` vs `T=1.0/stoch` against 3 Legacy PPOs)",
        "",
        "| Model | Opponent (`1.0/stoch`) | `0.5/greedy` W-D-L | `0.5/greedy` Dec WR | `0.5/greedy` Score [95% CI] | `1.0/stoch` Score | Gap (`0.5/g - 1.0/s`) [95% Boot CI] | `< 10 pp`? |",
        "| :--- | :--- | :---: | ---: | :---: | ---: | :---: | :---: |",
    ]
    for r in RUNS:
        mname = r["name"]
        for opp_name in LEGACY_PPO_OPPS:
            g = sc["greedy05_cells"][mname][opp_name]
            n_c = sc["native_cells"][mname][opp_name]
            gap = sc["decoding_gaps"][mname]["per_opp"][opp_name]
            ok = "PASS" if gap["mean_diff_pp"] < 10.0 else "FAIL"
            lines.append(
                f"| `{mname}` | `{opp_name}` | `{g['wdl']}` | {_fmt_dec_wr(g['decisive_wr_pct'])} | "
                f"{g['score_pct']:.2f}% [{g['ci95_lo_pct']:.2f}%, {g['ci95_hi_pct']:.2f}%] | "
                f"{n_c['score_pct']:.2f}% | **{gap['mean_diff_pp']:+.2f} pp** [{gap['ci95_lo_pp']:+.2f}, {gap['ci95_hi_pp']:+.2f}] | {ok} |"
            )
        mg = sc["decoding_gaps"][mname]["mean_vs_3ppo"]
        ok_m = "PASS" if mg["mean_diff_pp"] < 10.0 else "FAIL"
        lines.append(
            f"| **`{mname}` (3-PPO Mean)** | `3 legacy PPOs` | `{mg['greedy05_wdl']}` | {_fmt_dec_wr(mg['greedy05_dec_wr_pct'])} | "
            f"**{mg['greedy05_mean_pct']:.2f}%** | **{mg['native_mean_pct']:.2f}%** | "
            f"**{mg['mean_diff_pp']:+.2f} pp** [{mg['ci95_lo_pp']:+.2f}, {mg['ci95_hi_pp']:+.2f}] | **{ok_m}** |"
        )

    lines += [
        "",
        "## 4. Behavioral Diagnostics (Native `T=1.0/stoch`)",
        "",
        "| Model | Scope | `UpgFarmP1`/g | `Max 2-0+`/g | `SMFC`/g | `CycleAcePath`/g | AvgR | R20+% | R25+% |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in RUNS:
        mname = r["name"]
        for opp_name, _ in EVAL_OPPS_ALL:
            c = sc["native_cells"][mname][opp_name]
            lines.append(
                f"| `{mname}` | vs `{opp_name}` | {c['upg_farm_p1_per_g']:.2f} | {c['max_20_plus_per_g']:.2f} | "
                f"{c['smfc_per_g']:.2f} | {c['cycle_ace_path_per_g']:.2f} | "
                f"{c['avg_round']:.2f} | {c['r20_plus_pct']:.1f}% | {c['r25_plus_pct']:.1f}% |"
            )
        d3 = sc["model_aggregates"][mname]["diag_3ppo_native"]
        d5 = sc["model_aggregates"][mname]["diag_all5_native"]
        lines.append(
            f"| **`{mname}`** | **3-PPO Pooled** | **{d3['upg_farm_p1_per_g']:.2f}** | **{d3['max_20_plus_per_g']:.2f}** | "
            f"**{d3['smfc_per_g']:.2f}** | **{d3['cycle_ace_path_per_g']:.2f}** | "
            f"**{d3['avg_round']:.2f}** | **{d3['r20_plus_pct']:.1f}%** | **{d3['r25_plus_pct']:.1f}%** |"
        )
        lines.append(
            f"| **`{mname}`** | **All-5 Pooled** | **{d5['upg_farm_p1_per_g']:.2f}** | **{d5['max_20_plus_per_g']:.2f}** | "
            f"**{d5['smfc_per_g']:.2f}** | **{d5['cycle_ace_path_per_g']:.2f}** | "
            f"**{d5['avg_round']:.2f}** | **{d5['r20_plus_pct']:.1f}%** | **{d5['r25_plus_pct']:.1f}%** |"
        )

    lines += [
        "",
        "## 5. Paired Comparison (`lam099 - lam095`, Pooled Across Both Seeds `301` & `302`)",
        "",
        "| Scope (Native `1.0/stoch`) | `lam099` Pooled [95% CI] | `lam095` Pooled [95% CI] | Diff `lam099 - lam095` [95% Boot CI] | Excludes 0? | Seed 301 Diff | Seed 302 Diff |",
        "| :--- | :---: | :---: | :---: | :---: | ---: | ---: |",
    ]
    pc = sc["paired_lam099_minus_lam095"]
    for key, label in [
        ("v4_macro_v1", "vs `v4_macro_v1` (init)"),
        ("exp_macro", "vs `exp_macro`"),
        ("exp_g3", "vs `exp_g3`"),
        ("v4_psro_g3", "vs `v4_psro_g3`"),
        ("baked_W", "vs `baked_W` (benchmark)"),
        ("mean_3ppo", "**Mean vs 3 Legacy PPOs**"),
        ("mean_all5", "**Mean vs All 5 Opponents**"),
    ]:
        p = pc["pooled"][key]
        s301 = pc["per_seed"]["s301"][key]
        s302 = pc["per_seed"]["s302"][key]
        lines.append(
            f"| {label} | {p['arm_a_mean_pct']:.2f}% [{p['arm_a_ci95_pct'][0]:.2f}%, {p['arm_a_ci95_pct'][1]:.2f}%] | "
            f"{p['arm_b_mean_pct']:.2f}% [{p['arm_b_ci95_pct'][0]:.2f}%, {p['arm_b_ci95_pct'][1]:.2f}%] | "
            f"**{p['mean_diff_pp']:+.2f} pp** [{p['ci95_lo_pp']:+.2f}, {p['ci95_hi_pp']:+.2f}] | "
            f"{'YES' if p['excludes_zero'] else 'no'} | {s301['mean_diff_pp']:+.2f} pp | {s302['mean_diff_pp']:+.2f} pp |"
        )

    lines += [
        "",
        "## 6. Explicit Step 2a Pass Gate Verdict",
        "",
        "| Arm (`gae_lambda`) | Seed 301 vs Init (`>=55%`) | Seed 302 vs Init (`>=55%`) | Both Seeds vs Init? | Seed 301 3-PPO Mean (`>=55%`) | Seed 302 3-PPO Mean (`>=55%`) | Both Seeds 3-PPO Mean? | Max Decoding Gap (`<10 pp`) | Overall Gate |",
        "| :--- | ---: | ---: | :---: | ---: | ---: | :---: | ---: | :---: |",
    ]
    for arm in ("lam095", "lam099"):
        gv = sc["pass_gate"][arm]
        lines.append(
            f"| `{arm}` (`{gv['gae_lambda']:.2f}`) | {gv['s301_vs_init_pct']:.2f}% | {gv['s302_vs_init_pct']:.2f}% | "
            f"**{'PASS' if gv['pass_init_both_seeds'] else 'FAIL'}** | "
            f"{gv['s301_3ppo_mean_pct']:.2f}% | {gv['s302_3ppo_mean_pct']:.2f}% | "
            f"**{'PASS' if gv['pass_3ppo_both_seeds'] else 'FAIL'}** | "
            f"{gv['max_decoding_gap_pp']:+.2f} pp ({'PASS' if gv['pass_decoding_gap'] else 'FAIL'}) | "
            f"**{gv['overall_verdict']}** |"
        )

    w_info = sc["pass_gate"]["winner"]
    lines += [
        "",
        f"### Winner & Advancement Decision",
        f"- **Selected Arm:** `{w_info['selected_arm']}` (`gae_lambda={w_info['selected_gae_lambda']}`)",
        f"- **Advances to Step 2b:** `{w_info['advances_to_step2b']}`",
        f"- **Rationale:** {w_info['rationale']}",
        "",
    ]
    return "\n".join(lines)


def stage_evaluate(train_metas: Dict[str, Dict[str, Any]], force: bool = False) -> Dict[str, Any]:
    stage = "eval_step2a"
    marker = _done_marker(stage)
    sc_json_path = LOG_ROOT / "scorecard.json"
    sc_md_path = LOG_ROOT / "scorecard.md"
    cache_path = LOG_ROOT / "eval_cells_cache.jsonl"

    if marker.exists() and sc_json_path.exists() and sc_md_path.exists() and not force:
        _log(f"[SKIP] Stage `{stage}` already completed ({sc_json_path}).")
        return json.loads(sc_json_path.read_text(encoding="utf-8"))

    _log(f"[START] Stage `{stage}`: 200 seeds ({EVAL_SEED_BASE}..{EVAL_SEED_BASE + EVAL_N_SEEDS - 1}) x 2 seats = 400 mirrored games/cell")
    t0 = time.perf_counter()

    # Load incremental cache if present and not --force
    cached_recs: Dict[str, List[Dict[str, Any]]] = {}
    if cache_path.exists() and not force:
        with open(cache_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                cached_recs[obj["cell_key"]] = obj["records"]
        _log(f"[EVAL] Loaded {len(cached_recs)} cached cell results from {cache_path}")
    elif force and cache_path.exists():
        cache_path.unlink()

    # Build evaluation plan: 20 native cells + 12 decoding-gap cells = 32 cells total
    eval_jobs: List[Tuple[str, str, str, float, str]] = []
    for r in RUNS:
        for opp_name, _ in EVAL_OPPS_ALL:
            eval_jobs.append((f"native|{r['name']}|{opp_name}", r["name"], opp_name, 1.0, "stochastic"))
    for r in RUNS:
        for opp_name in LEGACY_PPO_OPPS:
            eval_jobs.append((f"greedy05|{r['name']}|{opp_name}", r["name"], opp_name, 0.5, "greedy"))

    missing_jobs = [j for j in eval_jobs if j[0] not in cached_recs]
    if missing_jobs:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        env = btdb_env.VecOffsideEnv(
            DATA_DIR, EVAL_N_SEEDS, FRAME_SKIP, MAX_TICKS, 0, 0.0, False, [MAP_PATH], 0, True, False,
            int(EVAL_SEED_BASE) & 0xFFFFFFFFFFFFFFFF,
        )
        sp_table = torch.from_numpy(env.map_spatial_table()).to(device, dtype=amp_dtype)
        ctx = {
            "device": device,
            "amp_dtype": amp_dtype,
            "s2r_mask": build_sim2real_obs_mask(V4_OBS_DIM, device, amp_dtype),
            "bit_masks_64": _make_bit_masks_64(device),
            "swap_cols": _make_v4_swap_cols(device),
            "arange_cache": {},
        }

        models: Dict[str, Tuple[SpatialDFAGruPolicy, torch.Tensor]] = {}

        def _get_model(label: str, path: Path) -> Tuple[SpatialDFAGruPolicy, torch.Tensor]:
            if label in models:
                return models[label]
            m, _ = load_spatial_model(
                str(path), device, expected_sim_hash=EXPECTED_SIM_HASH, allow_hash_mismatch=False
            )
            m = m.to(device, dtype=amp_dtype).eval()
            m.gru.flatten_parameters()
            with torch.no_grad():
                k_tab = m.encode_coarse_table(sp_table)
            models[label] = (m, k_tab)
            return m, k_tab

        run_paths = {r["name"]: CKPT_ROOT / r["name"] / "spatial_latest.pt" for r in RUNS}
        opp_paths = {name: path for name, path in EVAL_OPPS_ALL}

        for idx_j, (cell_key, mname, opp_name, t_cand, sp_cand) in enumerate(missing_jobs, start=1):
            t_cell = time.perf_counter()
            m_cand, k_cand = _get_model(f"cand:{mname}", run_paths[mname])
            m_opp, k_opp = _get_model(f"opp:{opp_name}", opp_paths[opp_name])
            recs = _run_mirrored_cell(
                m_cand, k_cand, t_cand, sp_cand,
                m_opp, k_opp, 1.0, "stochastic",
                env, ctx,
            )
            cached_recs[cell_key] = recs
            with open(cache_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"cell_key": cell_key, "records": recs}) + "\n")
                fh.flush()
            summ = _summarize_cell(recs, boot_seed=20261000 + idx_j)
            _log(
                f"[EVAL {idx_j:2d}/{len(missing_jobs)}] {cell_key:36s} | "
                f"WDL={summ['wdl']:10s} dec={_fmt_dec_wr(summ['decisive_wr_pct']):>6s} "
                f"score={summ['score_pct']:5.2f}% [{summ['ci95_lo_pct']:5.2f},{summ['ci95_hi_pct']:5.2f}] | "
                f"2-0+={summ['max_20_plus_per_g']:.2f} UpgF1={summ['upg_farm_p1_per_g']:.2f} "
                f"SMFC={summ['smfc_per_g']:.2f} CycAce={summ['cycle_ace_path_per_g']:.2f} "
                f"AvgR={summ['avg_round']:.1f} R20+={summ['r20_plus_pct']:.0f}% R25+={summ['r25_plus_pct']:.0f}% "
                f"({time.perf_counter() - t_cell:.1f}s)"
            )

    # Assemble statistics & scorecard
    native_cells: Dict[str, Dict[str, Any]] = {}
    greedy05_cells: Dict[str, Dict[str, Any]] = {}
    decoding_gaps: Dict[str, Dict[str, Any]] = {}
    model_aggregates: Dict[str, Dict[str, Any]] = {}

    seed_counter = 20262000
    for r in RUNS:
        mname = r["name"]
        native_cells[mname] = {}
        greedy05_cells[mname] = {}
        for opp_name, _ in EVAL_OPPS_ALL:
            seed_counter += 1
            native_cells[mname][opp_name] = _summarize_cell(
                cached_recs[f"native|{mname}|{opp_name}"], boot_seed=seed_counter
            )
        for opp_name in LEGACY_PPO_OPPS:
            seed_counter += 1
            greedy05_cells[mname][opp_name] = _summarize_cell(
                cached_recs[f"greedy05|{mname}|{opp_name}"], boot_seed=seed_counter
            )

        recs_3ppo_nat = [cached_recs[f"native|{mname}|{o}"] for o in LEGACY_PPO_OPPS]
        recs_all5_nat = [cached_recs[f"native|{mname}|{o}"] for o, _ in EVAL_OPPS_ALL]
        recs_3ppo_g05 = [cached_recs[f"greedy05|{mname}|{o}"] for o in LEGACY_PPO_OPPS]

        seed_counter += 1
        m3_boot = bootstrap_mean_across_opps(recs_3ppo_nat, n_resamples=BOOT_RESAMPLES, boot_seed=seed_counter)
        d3_diag = _aggregate_diag(recs_3ppo_nat)
        m3_boot.update({"wdl": d3_diag["wdl"], "decisive_wr_pct": d3_diag["decisive_wr_pct"]})

        seed_counter += 1
        m5_boot = bootstrap_mean_across_opps(recs_all5_nat, n_resamples=BOOT_RESAMPLES, boot_seed=seed_counter)
        d5_diag = _aggregate_diag(recs_all5_nat)
        m5_boot.update({"wdl": d5_diag["wdl"], "decisive_wr_pct": d5_diag["decisive_wr_pct"]})

        model_aggregates[mname] = {
            "mean_vs_3ppo_native": m3_boot,
            "mean_vs_all5_native": m5_boot,
            "diag_3ppo_native": d3_diag,
            "diag_all5_native": d5_diag,
        }

        per_opp_gap: Dict[str, Any] = {}
        for opp_name in LEGACY_PPO_OPPS:
            seed_counter += 1
            per_opp_gap[opp_name] = bootstrap_diff_ci(
                cached_recs[f"greedy05|{mname}|{opp_name}"],
                cached_recs[f"native|{mname}|{opp_name}"],
                n_resamples=BOOT_RESAMPLES,
                boot_seed=seed_counter,
            )
        seed_counter += 1
        gap_3ppo = bootstrap_diff_across_opps(
            recs_3ppo_g05, recs_3ppo_nat, n_resamples=BOOT_RESAMPLES, boot_seed=seed_counter
        )
        g05_3_diag = _aggregate_diag(recs_3ppo_g05)
        gap_3ppo.update({
            "greedy05_mean_pct": g05_3_diag["score_pct"],
            "greedy05_wdl": g05_3_diag["wdl"],
            "greedy05_dec_wr_pct": g05_3_diag["decisive_wr_pct"],
            "native_mean_pct": m3_boot["mean_pct"],
        })
        decoding_gaps[mname] = {"per_opp": per_opp_gap, "mean_vs_3ppo": gap_3ppo}

    # Paired comparison: lam099 - lam095 pooled across both seeds (301 & 302) and per-seed
    paired_pooled: Dict[str, Any] = {}
    paired_per_seed: Dict[str, Dict[str, Any]] = {"s301": {}, "s302": {}}

    for opp_name, _ in EVAL_OPPS_ALL:
        seed_counter += 1
        paired_pooled[opp_name] = _bootstrap_pooled_arm_diff(
            [[cached_recs[f"native|lam099_s301|{opp_name}"]], [cached_recs[f"native|lam099_s302|{opp_name}"]]],
            [[cached_recs[f"native|lam095_s301|{opp_name}"]], [cached_recs[f"native|lam095_s302|{opp_name}"]]],
            boot_seed=seed_counter,
        )
        for s_tag in ("s301", "s302"):
            seed_counter += 1
            paired_per_seed[s_tag][opp_name] = bootstrap_diff_ci(
                cached_recs[f"native|lam099_{s_tag}|{opp_name}"],
                cached_recs[f"native|lam095_{s_tag}|{opp_name}"],
                n_resamples=BOOT_RESAMPLES,
                boot_seed=seed_counter,
            )

    for scope_key, opp_list in [("mean_3ppo", LEGACY_PPO_OPPS), ("mean_all5", [o for o, _ in EVAL_OPPS_ALL])]:
        seed_counter += 1
        paired_pooled[scope_key] = _bootstrap_pooled_arm_diff(
            [
                [cached_recs[f"native|lam099_s301|{o}"] for o in opp_list],
                [cached_recs[f"native|lam099_s302|{o}"] for o in opp_list],
            ],
            [
                [cached_recs[f"native|lam095_s301|{o}"] for o in opp_list],
                [cached_recs[f"native|lam095_s302|{o}"] for o in opp_list],
            ],
            boot_seed=seed_counter,
        )
        for s_tag in ("s301", "s302"):
            seed_counter += 1
            paired_per_seed[s_tag][scope_key] = bootstrap_diff_across_opps(
                [cached_recs[f"native|lam099_{s_tag}|{o}"] for o in opp_list],
                [cached_recs[f"native|lam095_{s_tag}|{o}"] for o in opp_list],
                n_resamples=BOOT_RESAMPLES,
                boot_seed=seed_counter,
            )

    # Explicit Step 2a Pass Gate Verdict per arm
    pass_gate: Dict[str, Any] = {}
    for arm, lam_val in (("lam095", 0.95), ("lam099", 0.99)):
        s301_init = native_cells[f"{arm}_s301"]["v4_macro_v1"]["score_pct"]
        s302_init = native_cells[f"{arm}_s302"]["v4_macro_v1"]["score_pct"]
        s301_3ppo = model_aggregates[f"{arm}_s301"]["mean_vs_3ppo_native"]["mean_pct"]
        s302_3ppo = model_aggregates[f"{arm}_s302"]["mean_vs_3ppo_native"]["mean_pct"]
        max_gap = max(
            decoding_gaps[f"{arm}_s301"]["mean_vs_3ppo"]["mean_diff_pp"],
            decoding_gaps[f"{arm}_s302"]["mean_vs_3ppo"]["mean_diff_pp"],
        )
        max_cell_gap = max(
            decoding_gaps[f"{arm}_{s}"]["per_opp"][o]["mean_diff_pp"]
            for s in ("s301", "s302")
            for o in LEGACY_PPO_OPPS
        )
        pass_init = (s301_init >= 55.0) and (s302_init >= 55.0)
        pass_3ppo = (s301_3ppo >= 55.0) and (s302_3ppo >= 55.0)
        pass_gap = (max_gap < 10.0)
        overall_pass = pass_init and pass_3ppo and pass_gap
        pass_gate[arm] = {
            "gae_lambda": lam_val,
            "s301_vs_init_pct": s301_init,
            "s302_vs_init_pct": s302_init,
            "pass_init_both_seeds": pass_init,
            "s301_3ppo_mean_pct": s301_3ppo,
            "s302_3ppo_mean_pct": s302_3ppo,
            "pass_3ppo_both_seeds": pass_3ppo,
            "max_decoding_gap_pp": round(max_gap, 2),
            "max_cell_decoding_gap_pp": round(max_cell_gap, 2),
            "pass_decoding_gap": pass_gap,
            "pooled_3ppo_mean_pct": round(0.5 * (s301_3ppo + s302_3ppo), 2),
            "pooled_all5_mean_pct": round(
                0.5 * (
                    model_aggregates[f"{arm}_s301"]["mean_vs_all5_native"]["mean_pct"]
                    + model_aggregates[f"{arm}_s302"]["mean_vs_all5_native"]["mean_pct"]
                ),
                2,
            ),
            "overall_verdict": "PASS" if overall_pass else "FAIL",
        }

    p95 = pass_gate["lam095"]
    p99 = pass_gate["lam099"]
    if p95["overall_verdict"] == "PASS" and p99["overall_verdict"] == "FAIL":
        sel_arm, sel_lam, adv = "lam095", 0.95, True
        rat = (
            f"Only lam095 passes all Step 2a gates "
            f"(3-PPO pooled {p95['pooled_3ppo_mean_pct']:.2f}% vs lam099 {p99['pooled_3ppo_mean_pct']:.2f}%)."
        )
    elif p99["overall_verdict"] == "PASS" and p95["overall_verdict"] == "FAIL":
        sel_arm, sel_lam, adv = "lam099", 0.99, True
        rat = (
            f"Only lam099 passes all Step 2a gates "
            f"(3-PPO pooled {p99['pooled_3ppo_mean_pct']:.2f}% vs lam095 {p95['pooled_3ppo_mean_pct']:.2f}%)."
        )
    elif p95["overall_verdict"] == "PASS" and p99["overall_verdict"] == "PASS":
        diff3 = paired_pooled["mean_3ppo"]["mean_diff_pp"]
        if diff3 >= 0.0:
            sel_arm, sel_lam = "lam099", 0.99
        else:
            sel_arm, sel_lam = "lam095", 0.95
        adv = True
        rat = (
            f"Both arms pass all Step 2a gates; {sel_arm} leads on pooled 3-PPO mean "
            f"(lam099 - lam095 = {diff3:+.2f} pp, 95% CI [{paired_pooled['mean_3ppo']['ci95_lo_pp']:+.2f}, "
            f"{paired_pooled['mean_3ppo']['ci95_hi_pp']:+.2f}]; all-5 diff = {paired_pooled['mean_all5']['mean_diff_pp']:+.2f} pp)."
        )
    else:
        diff3 = paired_pooled["mean_3ppo"]["mean_diff_pp"]
        better = "lam099" if diff3 >= 0.0 else "lam095"
        sel_arm, sel_lam, adv = "NONE", None, False
        rat = (
            f"NEITHER arm passes the Step 2a gate (lam095={p95['overall_verdict']}, lam099={p99['overall_verdict']}). "
            f"Higher pooled 3-PPO arm is {better} (lam099 - lam095 = {diff3:+.2f} pp, 95% CI "
            f"[{paired_pooled['mean_3ppo']['ci95_lo_pp']:+.2f}, {paired_pooled['mean_3ppo']['ci95_hi_pp']:+.2f}])."
        )

    pass_gate["winner"] = {
        "selected_arm": sel_arm,
        "selected_gae_lambda": sel_lam,
        "advances_to_step2b": adv,
        "rationale": rat,
    }

    scorecard = {
        "experiment": "step2a_v4_pure_rl_credit_ab",
        "generated_utc": _utc_now(),
        "git_rev": git_short_rev(),
        "sim_hash": EXPECTED_SIM_HASH,
        "init_ckpt": str(INIT_CKPT),
        "pool_dir": str(POOL_DIR),
        "eval_protocol": {
            "seed_base": EVAL_SEED_BASE,
            "n_seeds": EVAL_N_SEEDS,
            "games_per_cell": 2 * EVAL_N_SEEDS,
            "sim2real": True,
            "frame_skip": FRAME_SKIP,
            "max_ticks": MAX_TICKS,
            "bootstrap_resamples": BOOT_RESAMPLES,
            "baked_w_benchmark_only": True,
        },
        "training_runs": train_metas,
        "native_cells": native_cells,
        "greedy05_cells": greedy05_cells,
        "model_aggregates": model_aggregates,
        "decoding_gaps": decoding_gaps,
        "paired_lam099_minus_lam095": {
            "pooled": paired_pooled,
            "per_seed": paired_per_seed,
        },
        "pass_gate": pass_gate,
    }

    sc_json_path.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    sc_md_path.write_text(_render_scorecard_md(scorecard), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    _write_done_marker(stage, {
        "stage": stage,
        "completed_utc": _utc_now(),
        "elapsed_s": round(elapsed, 2),
        "sim_hash": EXPECTED_SIM_HASH,
        "scorecard_json": str(sc_json_path),
        "scorecard_md": str(sc_md_path),
        "winner": pass_gate["winner"],
    })
    _log(f"[DONE]  Stage `{stage}` finished in {elapsed/60.0:.2f} min -> {sc_md_path}")
    return scorecard


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Step 2a: V4 Pure-RL Credit A/B Orchestrator")
    parser.add_argument("--force", action="store_true", help="Re-run all stages ignoring .done markers")
    parser.add_argument("--eval-only", action="store_true", help="Skip training stages and run/rebuild evaluation only")
    parser.add_argument("--pool-only", action="store_true", help="Only build and verify the 6-opponent pool")
    args = parser.parse_args(argv)

    t_all = time.perf_counter()
    py = sys.executable
    sim_h = _verify_env_sim_hash()
    _log("=== Step 2a: V4 Pure-RL Credit A/B (--gae-lambda in {0.95, 0.99}, 2 seeds each) ===")
    _log(f"Python: {py} | Verified sim_hash: {sim_h}")

    stage_build_init_pool(force=args.force and not args.eval_only)
    if args.pool_only:
        return 0

    train_metas: Dict[str, Dict[str, Any]] = {}
    for run_cfg in RUNS:
        if args.eval_only:
            marker = _done_marker(f"train_{run_cfg['name']}")
            if not marker.exists():
                raise FileNotFoundError(f"--eval-only requires completed training marker: {marker}")
            train_metas[run_cfg["name"]] = json.loads(marker.read_text(encoding="utf-8"))
        else:
            train_metas[run_cfg["name"]] = stage_train_run(py, run_cfg, force=args.force)

    scorecard = stage_evaluate(train_metas, force=args.force)
    _log(
        f"=== Step 2a COMPLETE in {(time.perf_counter() - t_all)/60.0:.2f} min | "
        f"Winner: {scorecard['pass_gate']['winner']} ==="
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
