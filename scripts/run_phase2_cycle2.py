"""
Phase 2 Cycle 2: 2-Lineage V4 Pure-RL Push on `btdb-sim-v2026.4-parity`
(`docs/research_audit_r5_pure_rl_plan.md`).

Continues directly from Cycle 1 (`pilot_a_lam095` and `pilot_b_lam099`).
Frozen physics: `sim_hash = f27207811e27c047313f4a43ca43daf1e2b7b95996af71b18ce0527c1ccd1abc`
(`btdb-sim-v2026.4-parity`). Pure RL only (`--shaping 0.0`, `--bc-kl-coef 0.0`, NO `--fork-archive`,
`baked_W` strictly benchmark-only / R20+ canary).

Stages (resumable via `.done_<stage>.json` under `logs/phase2_c2/`):
  - Stage 1: Build strictly isolated 8-opponent pools (`checkpoints_phase2_c2/pool_a`, `pool_b`)
             and train 2 Cycle 2 lineages for 1,000 updates (`172.03M` learner transitions each, `L=1344`):
             `c2_a_lam095` (`--gae-lambda 0.95`, `ent 0.0018 -> 0.00035`, seed `6102`) and
             `c2_b_lam099` (`--gae-lambda 0.99`, `ent 0.0010 -> 0.00025`, seed `6202`).
             Verifies `--cycle 1 --cycle-updates 500` writes `spatial_c1.pt` cleanly inside each
             isolated `--league-dir` without cross-contaminating the other lineage.
  - Stage 2: Post-Cycle-2 fresh exploitability check — 4 fresh 650-update `v2026.4` exploiters
             against frozen `c2_a_lam095` and `c2_b_lam099`
             (`c2_post_e1_self_a`, `c2_post_e2_cross_a`, `c2_post_e1_self_b`, `c2_post_e2_cross_b`).
  - Stage 3: Full `G1-G5` Gate Evaluation + Branch Triggers + Phase 3 V5 Pivot Triggers on
             200 fresh unused matched seeds (`99501..99700` x 2 seats = 400 mirrored games/cell,
             native `T=1.0/stoch`, `sim2real=True`, stateless per-env RNG), writing:
               - `logs/phase2_c2/games.jsonl`
               - `logs/phase2_c2/scorecard.json`
               - `logs/phase2_c2/scorecard.md`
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
from typing import Any, Dict, List, Optional, Tuple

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
    bootstrap_diff_ci,
    bootstrap_mean_across_opps,
    bootstrap_single_ci,
    dec_key,
    spatial_temp_of,
)
from scripts.eval_teacher_transfer import (
    V4_ACTION_NAMES,
    git_short_rev,
    sha256_file,
)

# =============================================================================
# Constants & Checkpoints
# =============================================================================

DATA_DIR = "data"
MAP_PATH = "data/maps/offside.toml"

EXPECTED_SIM_HASH_V2026_4 = "f27207811e27c047313f4a43ca43daf1e2b7b95996af71b18ce0527c1ccd1abc"
EXPECTED_PHYSICS_VERSION = "btdb-sim-v2026.4-parity"
LEGACY_SIM_HASH_V2026_3 = "c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228"

C1_CKPT_ROOT = Path("checkpoints_phase2")
CKPT_ROOT = Path("checkpoints_phase2_c2")
LOG_ROOT = Path("logs/phase2_c2")

CYCLE2_UPDATES = 1000
EXPLOITER_UPDATES = 650
NUM_ENVS = 1024
ROLLOUT_STEPS = 128
FRAME_SKIP = 6
MAX_TICKS = 20000

EVAL_SEED_BASE = 99501
EVAL_N_SEEDS = 200  # 99501..99700 x 2 seats = 400 mirrored games / cell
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
IDX_SEND_ZEBRA = V4_ACTION_NAMES.index("SendGroupedZebras")
IDX_SEND_GRAINBOW = V4_ACTION_NAMES.index("SendGroupedRainbows")
SEND_INDICES = [i for i, n in enumerate(V4_ACTION_NAMES) if n.startswith("Send")]

# Legacy v2026.3 checkpoints (ONLY these may be loaded with allow_hash_mismatch)
LEGACY_CKPTS: Dict[str, Path] = {
    "lam095_s302": Path("checkpoints_step2a/lam095_s302/spatial_latest.pt"),
    "lam099_s301": Path("checkpoints_step2a/lam099_s301/spatial_latest.pt"),
    "v4_macro_v1": Path("checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt"),
    "exp_macro": Path("checkpoints_macro_v1/exploiter_vs_macro_v1/spatial_latest.pt"),
    "exp_g3": Path("checkpoints_psro/exp_g3/spatial_latest.pt"),
    "v4_psro_g3": Path("checkpoints_psro/v4_psro_g3/spatial_latest.pt"),
    "baked_W": Path("checkpoints_step0/v4_bc_weighted_baked.pt"),
}

# Cycle 1 v2026.4 checkpoints (exact v2026.4 sim_hash strictly enforced)
C1_V2026_4_CKPTS: Dict[str, Path] = {
    "pilot_a_lam095": C1_CKPT_ROOT / "pilot_a_lam095" / "spatial_latest.pt",
    "pilot_b_lam099": C1_CKPT_ROOT / "pilot_b_lam099" / "spatial_latest.pt",
    "c1_e2_cross_a": C1_CKPT_ROOT / "c1_e2_cross_a" / "spatial_latest.pt",
    "c1_e2_cross_b": C1_CKPT_ROOT / "c1_e2_cross_b" / "spatial_latest.pt",
    "post_e1_self_a": C1_CKPT_ROOT / "post_e1_self_a" / "spatial_latest.pt",
    "post_e2_cross_a": C1_CKPT_ROOT / "post_e2_cross_a" / "spatial_latest.pt",
    "post_e1_self_b": C1_CKPT_ROOT / "post_e1_self_b" / "spatial_latest.pt",
    "post_e2_cross_b": C1_CKPT_ROOT / "post_e2_cross_b" / "spatial_latest.pt",
}

LEGACY_TRIO = ["v4_macro_v1", "exp_macro", "exp_g3"]
PINNED_4 = ["v4_macro_v1", "exp_macro", "exp_g3", "v4_psro_g3"]
DECODING_SWEEP: List[Tuple[float, str]] = [
    (0.5, "greedy"),
    (0.5, "stochastic"),
    (0.75, "stochastic"),
]

# Stage 1: Cycle 2 Main Training (1,000 updates each, L=1344, 172.03M transitions)
STAGE1_RUNS: List[Dict[str, Any]] = [
    {
        "name": "c2_a_lam095",
        "lineage": "A",
        "phase0_baseline_name": "lam095_s302",
        "prior_self_name": "pilot_a_lam095",
        "old_c1_exp_name": "c1_e2_cross_a",
        "newest_e1_name": "post_e1_self_a",
        "newest_e2_name": "post_e2_cross_a",
        "init_ckpt": C1_V2026_4_CKPTS["pilot_a_lam095"],
        "pool_dir": CKPT_ROOT / "pool_a",
        "other_pool_dir": CKPT_ROOT / "pool_b",
        "gae_lambda": 0.95,
        "ent_coef": 0.0018,
        "ent_coef_end": 0.00035,
        "seed": 6102,
    },
    {
        "name": "c2_b_lam099",
        "lineage": "B",
        "phase0_baseline_name": "lam099_s301",
        "prior_self_name": "pilot_b_lam099",
        "old_c1_exp_name": "c1_e2_cross_b",
        "newest_e1_name": "post_e1_self_b",
        "newest_e2_name": "post_e2_cross_b",
        "init_ckpt": C1_V2026_4_CKPTS["pilot_b_lam099"],
        "pool_dir": CKPT_ROOT / "pool_b",
        "other_pool_dir": CKPT_ROOT / "pool_a",
        "gae_lambda": 0.99,
        "ent_coef": 0.0010,
        "ent_coef_end": 0.00025,
        "seed": 6202,
    },
]

# Stage 2: Post-Cycle-2 Fresh Exploitability Check (4 fresh 650-update exploiters on v2026.4)
STAGE2_RUNS: List[Dict[str, Any]] = [
    {
        "name": "c2_post_e1_self_a",
        "lineage": "A",
        "kind": "E1_self",
        "target": "c2_a_lam095",
        "target_ckpt": CKPT_ROOT / "c2_a_lam095" / "spatial_latest.pt",
        "init_ckpt": CKPT_ROOT / "c2_a_lam095" / "spatial_latest.pt",
        "init_is_legacy": False,
        "target_is_legacy": False,
        "seed": 8101,
    },
    {
        "name": "c2_post_e2_cross_a",
        "lineage": "A",
        "kind": "E2_cross",
        "target": "c2_a_lam095",
        "target_ckpt": CKPT_ROOT / "c2_a_lam095" / "spatial_latest.pt",
        "init_ckpt": LEGACY_CKPTS["exp_g3"],
        "init_is_legacy": True,
        "target_is_legacy": False,
        "seed": 8102,
    },
    {
        "name": "c2_post_e1_self_b",
        "lineage": "B",
        "kind": "E1_self",
        "target": "c2_b_lam099",
        "target_ckpt": CKPT_ROOT / "c2_b_lam099" / "spatial_latest.pt",
        "init_ckpt": CKPT_ROOT / "c2_b_lam099" / "spatial_latest.pt",
        "init_is_legacy": False,
        "target_is_legacy": False,
        "seed": 8201,
    },
    {
        "name": "c2_post_e2_cross_b",
        "lineage": "B",
        "kind": "E2_cross",
        "target": "c2_b_lam099",
        "target_ckpt": CKPT_ROOT / "c2_b_lam099" / "spatial_latest.pt",
        "init_ckpt": LEGACY_CKPTS["exp_macro"],
        "init_is_legacy": True,
        "target_is_legacy": False,
        "seed": 8202,
    },
]


# =============================================================================
# Utilities & Strict Hash Verification
# =============================================================================

def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    line = f"[{_utc_now()}] {msg}"
    print(line, flush=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    with open(LOG_ROOT / "orchestrator.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _verify_env_v2026_4() -> Dict[str, str]:
    sim_h = str(btdb_env.sim_hash(DATA_DIR, [MAP_PATH]))
    phys = str(getattr(btdb_env, "SIM_PHYSICS_VERSION", "unknown"))
    if sim_h != EXPECTED_SIM_HASH_V2026_4:
        raise RuntimeError(
            f"FATAL sim_hash mismatch: expected={EXPECTED_SIM_HASH_V2026_4}, got={sim_h}"
        )
    if phys != EXPECTED_PHYSICS_VERSION:
        raise RuntimeError(
            f"FATAL SIM_PHYSICS_VERSION mismatch: expected={EXPECTED_PHYSICS_VERSION}, got={phys}"
        )
    if SPATIAL_NUM_TYPES != 46:
        raise RuntimeError(f"Expected SPATIAL_NUM_TYPES=46 for v2026.4, got {SPATIAL_NUM_TYPES}")
    return {
        "sim_hash": sim_h,
        "sim_physics_version": phys,
        "v4_mask_version": str(V4_MASK_VERSION),
    }


def _verify_ckpt(path: Path, expect_legacy: bool) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    h = str(ck.get("sim_hash", ""))
    expected = LEGACY_SIM_HASH_V2026_3 if expect_legacy else EXPECTED_SIM_HASH_V2026_4
    if h != expected:
        raise RuntimeError(
            f"Checkpoint sim_hash mismatch for {path}: got '{h}', expected '{expected}' "
            f"(expect_legacy={expect_legacy})"
        )
    if not bool(ck.get("sim2real", False)):
        raise RuntimeError(f"Checkpoint {path} does not have sim2real=True!")
    num_types = int(ck.get("num_types", 0))
    if (not expect_legacy) and num_types != 46:
        raise RuntimeError(f"New v2026.4 checkpoint {path} has num_types={num_types}, expected 46")
    return {
        "path": str(path).replace("\\", "/"),
        "sha256": sha256_file(path),
        "sim_hash": h,
        "update": int(ck.get("update", 0)),
        "sim2real": bool(ck.get("sim2real", False)),
        "num_types": num_types,
        "v4_mask_version": str(ck.get("v4_mask_version", "")),
        "is_legacy": bool(expect_legacy),
    }


def _copy_atomic(src: Path, dst: Path) -> None:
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


def _parse_learners_from_log(log_path: Path) -> Optional[int]:
    if not log_path.exists():
        return None
    text = log_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"\[SPATIAL-PPO\][^\n]*learners=(\d+)", text)
    return int(m.group(1)) if m else None


def _parse_last_pfsp_stats(log_path: Path) -> str:
    if not log_path.exists():
        return ""
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for ln in reversed(lines):
        if "[PFSP-STATS@" in ln:
            return ln.strip()
    return ""


def _dir_pt_snapshot(d: Path) -> Dict[str, str]:
    if not d.exists():
        return {}
    return {p.name: sha256_file(p) for p in sorted(d.glob("*.pt"))}


# =============================================================================
# Stage 1: Isolated 8-Opponent Pools & 2-Lineage 1,000-Update Cycle 2 Training
# =============================================================================

def _pool_spec_for_lineage(cfg: Dict[str, Any]) -> List[Tuple[str, Path, bool]]:
    """Returns exact 8-opponent pool spec: (dst_filename, src_path, is_legacy)."""
    lin = cfg["lineage"].lower()
    return [
        ("v4_macro_v1.pt", LEGACY_CKPTS["v4_macro_v1"], True),
        ("exp_macro.pt", LEGACY_CKPTS["exp_macro"], True),
        ("exp_g3.pt", LEGACY_CKPTS["exp_g3"], True),
        ("v4_psro_g3.pt", LEGACY_CKPTS["v4_psro_g3"], True),
        (f"old_c1_e2_cross_{lin}.pt", C1_V2026_4_CKPTS[cfg["old_c1_exp_name"]], False),
        ("prior_self_c1.pt", C1_V2026_4_CKPTS[cfg["prior_self_name"]], False),
        (f"newest_c2_e1_self_{lin}.pt", C1_V2026_4_CKPTS[cfg["newest_e1_name"]], False),
        (f"newest_c2_e2_cross_{lin}.pt", C1_V2026_4_CKPTS[cfg["newest_e2_name"]], False),
    ]


def _prepare_isolated_c2_pool(cfg: Dict[str, Any]) -> Tuple[Path, List[Dict[str, Any]]]:
    pool_dir: Path = cfg["pool_dir"]
    other_dir: Path = cfg["other_pool_dir"]
    assert pool_dir.resolve() != other_dir.resolve(), "Pool dirs must be strictly isolated!"
    pool_dir.mkdir(parents=True, exist_ok=True)
    spec = _pool_spec_for_lineage(cfg)
    expected_names = sorted(dst for dst, _, _ in spec)

    # Remove ANY stray files (including old spatial_c*.pt from aborted/forced runs)
    for stray in pool_dir.glob("*.pt"):
        if stray.name not in expected_names:
            stray.unlink()
            _log(f"[POOL] Removed stray file {stray}")

    entries: List[Dict[str, Any]] = []
    for dst_name, src_path, is_legacy in spec:
        src_meta = _verify_ckpt(src_path, expect_legacy=is_legacy)
        dst_path = pool_dir / dst_name
        if (not dst_path.exists()) or (sha256_file(dst_path) != src_meta["sha256"]):
            _copy_atomic(src_path, dst_path)
        dst_meta = _verify_ckpt(dst_path, expect_legacy=is_legacy)
        assert dst_meta["sha256"] == src_meta["sha256"]
        entries.append({
            "pool_file": str(dst_path).replace("\\", "/"),
            "name": dst_path.stem,
            "source": str(src_path).replace("\\", "/"),
            "sha256": dst_meta["sha256"],
            "sim_hash": dst_meta["sim_hash"],
            "is_legacy": is_legacy,
        })

    actual = sorted(p.name for p in pool_dir.glob("*.pt"))
    if actual != expected_names:
        raise RuntimeError(f"Pool {pool_dir} mismatch: expected={expected_names}, actual={actual}")
    assert len(actual) == 8, f"Expected exact 8 opponents in {pool_dir}, got {len(actual)}"
    # Explicitly verify baked_W, exp_g2, exploiter_vs_r1 are NOT in pool
    for forbidden in ("baked", "exp_g2", "exploiter_vs_r1"):
        for nm in actual:
            assert forbidden not in nm.lower(), f"Forbidden opponent {nm} found in {pool_dir}"
    # Verify exact 2 newest_c2_ entries
    newest_matches = [nm for nm in actual if nm.startswith("newest_c2_")]
    assert len(newest_matches) == 2, f"Expected 2 newest_c2_ entries in {pool_dir}, got {newest_matches}"
    _log(f"[POOL] Verified isolated 8-opponent pool at {pool_dir}: {actual}")
    return pool_dir, entries


def _build_c2_cmd(py: str, cfg: Dict[str, Any]) -> Tuple[List[str], Path, Path]:
    name = cfg["name"]
    save_dir = CKPT_ROOT / name
    log_file = LOG_ROOT / f"{name}.log"
    # NOTE: Do NOT pass --allow-hash-mismatch! --init-ckpt MUST match v2026.4 exactly.
    # Pass --league-allow-hash-mismatch ONLY for the 4 pinned legacy v2026.3 pool checkpoints.
    cmd = [
        py, "rl/train_spatial.py",
        "--init-ckpt", str(cfg["init_ckpt"]),
        "--league-allow-hash-mismatch",
        "--mode", "23",
        "--league-dir", str(cfg["pool_dir"]),
        "--league-frac", "0.5",
        "--num-envs", str(NUM_ENVS),
        "--rollout-steps", str(ROLLOUT_STEPS),
        "--updates", str(CYCLE2_UPDATES),
        "--no-async-ppo",
        "--ppo-epochs", "2",
        "--gamma", "1.0",
        "--gae-lambda", f"{cfg['gae_lambda']:.2f}",
        "--shaping", "0.0",
        "--bc-kl-coef", "0.0",
        "--vf-loss", "bce",
        "--critic-arch", "separate_gru",
        "--sim2real",
        "--lr", "8e-5",
        "--lr-end", "1.5e-5",
        "--lr-schedule", "cosine",
        "--critic-lr", "1e-4",
        "--target-kl", "0.02",
        "--ent-coef", f"{cfg['ent_coef']}",
        "--ent-coef-end", f"{cfg['ent_coef_end']}",
        "--spatial-ent-coef", "0.00005",
        "--spatial-ent-coef-end", "0.00001",
        "--type-explore-eps", "0.01",
        "--coarse-explore-eps", "0.0",
        "--cycle", "1",
        "--cycle-updates", "500",
        "--critic-warmup-updates", "10",
        "--eval-games", "0",
        "--fork-prob", "0.0",
        "--pfsp-ema-alpha", "0.005",
        "--pfsp-newest-frac", "0.5",
        "--pfsp-newest-prefix", "newest_c2_",
        "--seed", str(cfg["seed"]),
        "--run-name", name,
        "--save-dir", str(save_dir),
        "--log-file", str(log_file),
    ]
    return cmd, save_dir / "spatial_latest.pt", log_file


def run_c2_main_stage(py: str, cfg: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    name = cfg["name"]
    stage = f"stage1_{name}"
    marker = _done_marker(stage)
    # Enforce exact v2026.4 sim_hash on --init-ckpt!
    init_meta = _verify_ckpt(cfg["init_ckpt"], expect_legacy=False)
    spec = _pool_spec_for_lineage(cfg)
    expected_pool_shas = {
        dst: _verify_ckpt(src, expect_legacy=is_leg)["sha256"] for dst, src, is_leg in spec
    }
    cmd, ckpt_path, log_file = _build_c2_cmd(py, cfg)

    if marker.exists() and not force:
        meta = json.loads(marker.read_text(encoding="utf-8"))
        if (
            ckpt_path.exists()
            and meta.get("init_ckpt_sha256") == init_meta["sha256"]
            and meta.get("pool_shas") == expected_pool_shas
            and meta.get("sim_hash") == EXPECTED_SIM_HASH_V2026_4
        ):
            cmeta = _verify_ckpt(ckpt_path, expect_legacy=False)
            if cmeta["update"] == CYCLE2_UPDATES and cmeta["sha256"] == meta.get("ckpt_sha256"):
                _log(
                    f"[SKIP] Stage `{stage}` already completed "
                    f"(L={meta.get('learners')}, transitions={meta.get('total_learner_transitions'):,})."
                )
                return meta

    pool_dir, pool_entries = _prepare_isolated_c2_pool(cfg)
    other_pool_before = _dir_pt_snapshot(cfg["other_pool_dir"])
    if log_file.exists():
        log_file.unlink()
    _log(
        f"[START] Stage `{stage}` (lineage={cfg['lineage']}, lam={cfg['gae_lambda']}, "
        f"ent={cfg['ent_coef']}->{cfg['ent_coef_end']}, seed={cfg['seed']}, pool={pool_dir})"
    )
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Stage `{stage}` failed with rc={proc.returncode} after {elapsed:.1f}s")

    cmeta = _verify_ckpt(ckpt_path, expect_legacy=False)
    if cmeta["update"] != CYCLE2_UPDATES:
        raise RuntimeError(f"Expected update={CYCLE2_UPDATES} in {ckpt_path}, got {cmeta['update']}")

    # Verify --cycle 1 --cycle-updates 500 wrote spatial_c1.pt cleanly inside THIS isolated pool dir
    # without cross-contaminating the other lineage's pool dir!
    c1_snap = pool_dir / "spatial_c1.pt"
    c2_snap = pool_dir / "spatial_c2.pt"
    c1_meta = _verify_ckpt(c1_snap, expect_legacy=False)
    c2_meta = _verify_ckpt(c2_snap, expect_legacy=False)
    if c1_meta["update"] != 500:
        raise RuntimeError(f"Expected spatial_c1.pt update=500 in {pool_dir}, got {c1_meta['update']}")
    if c2_meta["update"] != 1000:
        raise RuntimeError(f"Expected spatial_c2.pt update=1000 in {pool_dir}, got {c2_meta['update']}")
    other_pool_after = _dir_pt_snapshot(cfg["other_pool_dir"])
    if other_pool_after != other_pool_before:
        raise RuntimeError(
            f"ISOLATION VIOLATION: {cfg['other_pool_dir']} changed while running {name}!"
        )
    _log(
        f"[ISOLATION] Verified spatial_c1.pt (upd={c1_meta['update']}) and spatial_c2.pt "
        f"(upd={c2_meta['update']}) written cleanly in {pool_dir}; {cfg['other_pool_dir']} untouched."
    )

    learners = _parse_learners_from_log(log_file)
    if learners is None:
        raise RuntimeError(f"Could not parse exact learner count L from {log_file}")
    total_trans = CYCLE2_UPDATES * ROLLOUT_STEPS * learners
    final_pfsp = _parse_last_pfsp_stats(log_file)

    payload = {
        "stage": stage,
        "run_name": name,
        "lineage": cfg["lineage"],
        "phase0_baseline_name": cfg["phase0_baseline_name"],
        "prior_self_name": cfg["prior_self_name"],
        "gae_lambda": cfg["gae_lambda"],
        "ent_coef": cfg["ent_coef"],
        "ent_coef_end": cfg["ent_coef_end"],
        "seed": cfg["seed"],
        "init_ckpt": str(cfg["init_ckpt"]).replace("\\", "/"),
        "init_ckpt_sha256": init_meta["sha256"],
        "pool_dir": str(pool_dir).replace("\\", "/"),
        "pool_entries": pool_entries,
        "pool_shas": expected_pool_shas,
        "cycle_snapshots": {
            "spatial_c1": {"path": c1_meta["path"], "update": c1_meta["update"], "sha256": c1_meta["sha256"]},
            "spatial_c2": {"path": c2_meta["path"], "update": c2_meta["update"], "sha256": c2_meta["sha256"]},
        },
        "pool_isolation_verified": True,
        "completed_utc": _utc_now(),
        "elapsed_s": round(elapsed, 2),
        "sim_hash": EXPECTED_SIM_HASH_V2026_4,
        "v4_mask_version": cmeta["v4_mask_version"],
        "updates": CYCLE2_UPDATES,
        "num_envs": NUM_ENVS,
        "rollout_steps": ROLLOUT_STEPS,
        "learners": learners,
        "total_learner_transitions": total_trans,
        "ckpt_path": str(ckpt_path).replace("\\", "/"),
        "ckpt_sha256": cmeta["sha256"],
        "log_file": str(log_file).replace("\\", "/"),
        "final_pfsp_stats": final_pfsp,
    }
    _write_done_marker(stage, payload)
    _log(
        f"[DONE]  Stage `{stage}` in {elapsed/60.0:.2f} min | L={learners} | "
        f"transitions={total_trans:,} | {final_pfsp}"
    )
    return payload


# =============================================================================
# Stage 2: Post-Cycle-2 Fresh 650-Update Exploiters
# =============================================================================

def _prepare_isolated_target_dir(
    root: Path, target_name: str, src_path: Path, target_is_legacy: bool
) -> Path:
    tdir = root / target_name
    tdir.mkdir(parents=True, exist_ok=True)
    dst_name = f"target_{target_name}.pt"
    dst_path = tdir / dst_name
    for stray in tdir.glob("*.pt"):
        if stray.name != dst_name:
            stray.unlink()
    src_meta = _verify_ckpt(src_path, expect_legacy=target_is_legacy)
    if (not dst_path.exists()) or (sha256_file(dst_path) != src_meta["sha256"]):
        _copy_atomic(src_path, dst_path)
    dst_meta = _verify_ckpt(dst_path, expect_legacy=target_is_legacy)
    assert dst_meta["sha256"] == src_meta["sha256"]
    actual = [p.name for p in tdir.glob("*.pt")]
    assert actual == [dst_name], f"Target dir {tdir} not isolated: {actual}"
    _log(
        f"[TARGET] Verified isolated dir {tdir} ({dst_name}, sha={dst_meta['sha256'][:12]}, "
        f"legacy={target_is_legacy})"
    )
    return tdir


def _build_exploiter_cmd(
    py: str,
    run_cfg: Dict[str, Any],
    target_dir: Path,
) -> Tuple[List[str], Path, Path]:
    name = run_cfg["name"]
    save_dir = CKPT_ROOT / name
    log_file = LOG_ROOT / f"{name}.log"
    cmd = [
        py, "rl/train_spatial.py",
        "--init-ckpt", str(run_cfg["init_ckpt"]),
        "--critic-arch", "separate_gru",
        "--vf-loss", "bce",
        "--sim2real",
        "--mode", "0",
        "--league-dir", str(target_dir),
        "--league-frac", "1.0",
        "--num-envs", str(NUM_ENVS),
        "--rollout-steps", str(ROLLOUT_STEPS),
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
        "--eval-games", "0",
        "--updates", str(EXPLOITER_UPDATES),
        "--cycle-updates", "0",
        "--fork-prob", "0.0",
        "--seed", str(run_cfg["seed"]),
        "--run-name", name,
        "--save-dir", str(save_dir),
        "--log-file", str(log_file),
    ]
    if run_cfg["init_is_legacy"]:
        cmd.append("--allow-hash-mismatch")
    if run_cfg["target_is_legacy"]:
        cmd.append("--league-allow-hash-mismatch")
    return cmd, save_dir / "spatial_latest.pt", log_file


def run_exploiter_stage(
    py: str,
    run_cfg: Dict[str, Any],
    target_root: Path,
    stage_prefix: str,
    force: bool = False,
) -> Dict[str, Any]:
    name = run_cfg["name"]
    stage = f"{stage_prefix}_{name}"
    marker = _done_marker(stage)
    target_dir = _prepare_isolated_target_dir(
        target_root, run_cfg["target"], run_cfg["target_ckpt"], run_cfg["target_is_legacy"]
    )
    init_meta = _verify_ckpt(run_cfg["init_ckpt"], expect_legacy=run_cfg["init_is_legacy"])
    target_meta = _verify_ckpt(run_cfg["target_ckpt"], expect_legacy=run_cfg["target_is_legacy"])
    cmd, ckpt_path, log_file = _build_exploiter_cmd(py, run_cfg, target_dir)

    if marker.exists() and not force:
        meta = json.loads(marker.read_text(encoding="utf-8"))
        if (
            ckpt_path.exists()
            and meta.get("init_ckpt_sha256") == init_meta["sha256"]
            and meta.get("target_ckpt_sha256") == target_meta["sha256"]
            and meta.get("sim_hash") == EXPECTED_SIM_HASH_V2026_4
        ):
            cmeta = _verify_ckpt(ckpt_path, expect_legacy=False)
            if cmeta["update"] == EXPLOITER_UPDATES and cmeta["sha256"] == meta.get("ckpt_sha256"):
                _log(
                    f"[SKIP] Stage `{stage}` already completed "
                    f"(L={meta.get('learners')}, transitions={meta.get('total_learner_transitions'):,})."
                )
                return meta

    if log_file.exists():
        log_file.unlink()
    _log(
        f"[START] Stage `{stage}` (target={run_cfg['target']}, init={run_cfg['init_ckpt']}, "
        f"seed={run_cfg['seed']}, allow_init_mismatch={run_cfg['init_is_legacy']}, "
        f"allow_league_mismatch={run_cfg['target_is_legacy']})"
    )
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Stage `{stage}` failed with rc={proc.returncode} after {elapsed:.1f}s")

    cmeta = _verify_ckpt(ckpt_path, expect_legacy=False)
    if cmeta["update"] != EXPLOITER_UPDATES:
        raise RuntimeError(f"Expected update={EXPLOITER_UPDATES} in {ckpt_path}, got {cmeta['update']}")

    learners = _parse_learners_from_log(log_file)
    if learners is None:
        learners = NUM_ENVS
    total_trans = EXPLOITER_UPDATES * ROLLOUT_STEPS * learners

    payload = {
        "stage": stage,
        "run_name": name,
        "lineage": run_cfg["lineage"],
        "kind": run_cfg["kind"],
        "target": run_cfg["target"],
        "target_ckpt": str(run_cfg["target_ckpt"]).replace("\\", "/"),
        "target_ckpt_sha256": target_meta["sha256"],
        "init_ckpt": str(run_cfg["init_ckpt"]).replace("\\", "/"),
        "init_ckpt_sha256": init_meta["sha256"],
        "seed": run_cfg["seed"],
        "completed_utc": _utc_now(),
        "elapsed_s": round(elapsed, 2),
        "sim_hash": EXPECTED_SIM_HASH_V2026_4,
        "v4_mask_version": cmeta["v4_mask_version"],
        "updates": EXPLOITER_UPDATES,
        "num_envs": NUM_ENVS,
        "rollout_steps": ROLLOUT_STEPS,
        "learners": learners,
        "total_learner_transitions": total_trans,
        "ckpt_path": str(ckpt_path).replace("\\", "/"),
        "ckpt_sha256": cmeta["sha256"],
        "log_file": str(log_file).replace("\\", "/"),
    }
    _write_done_marker(stage, payload)
    _log(f"[DONE]  Stage `{stage}` in {elapsed/60.0:.2f} min | L={learners} | transitions={total_trans:,}")
    return payload


# =============================================================================
# Stage 3: Evaluation Engine (200 Matched Seeds 99501..99700 x 2 Seats)
# =============================================================================

@torch.no_grad()
def _run_seat_batch(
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

        active_np = ~finished
        active_g = torch.from_numpy(active_np).to(device, non_blocking=True)

        tw0 = o0_raw[:, OWN_TOWERS_START:OWN_TOWERS_END].view(B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
        is_farm0 = (tw0[..., 0] > 0.5) & (tw0[..., 2] > 0.5)
        p1_tier0 = torch.round(tw0[..., 6].float() * 4.0)
        max20_p0 = torch.where(active_g, torch.maximum(max20_p0, (is_farm0 & (p1_tier0 >= 2.0)).sum(dim=1, dtype=torch.int32)), max20_p0)
        max30_p0 = torch.where(active_g, torch.maximum(max30_p0, (is_farm0 & (p1_tier0 >= 3.0)).sum(dim=1, dtype=torch.int32)), max30_p0)
        max40_p0 = torch.where(active_g, torch.maximum(max40_p0, (is_farm0 & (p1_tier0 >= 4.0)).sum(dim=1, dtype=torch.int32)), max40_p0)

        tw1 = o1_full[:, OWN_TOWERS_START:OWN_TOWERS_END].view(B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
        is_farm1 = (tw1[..., 0] > 0.5) & (tw1[..., 2] > 0.5)
        p1_tier1 = torch.round(tw1[..., 6].float() * 4.0)
        max20_p1 = torch.where(active_g, torch.maximum(max20_p1, (is_farm1 & (p1_tier1 >= 2.0)).sum(dim=1, dtype=torch.int32)), max20_p1)
        max30_p1 = torch.where(active_g, torch.maximum(max30_p1, (is_farm1 & (p1_tier1 >= 3.0)).sum(dim=1, dtype=torch.int32)), max30_p1)
        max40_p1 = torch.where(active_g, torch.maximum(max40_p1, (is_farm1 & (p1_tier1 >= 4.0)).sum(dim=1, dtype=torch.int32)), max40_p1)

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

    assert finished.all(), "Some eval games did not finish within max_steps"
    m20_0 = max20_p0.cpu().numpy()
    m20_1 = max20_p1.cpu().numpy()
    m30_0 = max30_p0.cpu().numpy()
    m30_1 = max30_p1.cpu().numpy()
    m40_0 = max40_p0.cpu().numpy()
    m40_1 = max40_p1.cpu().numpy()

    def _pack(
        i: int, seat: int, score: float, outcome: str,
        acts_row: np.ndarray, steps: int, m20: int, m30: int, m40: int
    ) -> Dict[str, Any]:
        tr = int(term_rounds[i])
        mr = int(max_rounds[i])
        sends_dict = {V4_ACTION_NAMES[k]: int(acts_row[k]) for k in SEND_INDICES if acts_row[k] > 0}
        return {
            "seed": int(seed_base + i),
            "seat": int(seat),
            "score": float(score),
            "outcome": outcome,
            "terminal_round": tr,
            "max_round": mr,
            "r18_plus": bool(mr >= 18),
            "r20_plus": bool(mr >= 20),
            "r22_plus": bool(mr >= 22),
            "r25_plus": bool(mr >= 25),
            "steps": int(steps),
            "noop": int(acts_row[0]),
            "UpgFarmP1": int(acts_row[IDX_UPG_FARM_P1]),
            "Max20Plus": int(m20),
            "Max30Plus": int(m30),
            "Max40Plus": int(m40),
            "SMFC": int(acts_row[IDX_SMFC]),
            "GZ": int(acts_row[IDX_GZ]),
            "CycleAcePath": int(acts_row[IDX_CYCLE_ACE]),
            "PlaceFarm": int(acts_row[IDX_PLACE_FARM]),
            "PlaceAce": int(acts_row[IDX_PLACE_ACE]),
            "PlaceDart": int(acts_row[IDX_PLACE_DART]),
            "TB": int(acts_row[IDX_TB]),
            "BB": int(acts_row[IDX_BB]),
            "SendGroupedZebras": int(acts_row[IDX_SEND_ZEBRA]),
            "SendGroupedRainbows": int(acts_row[IDX_SEND_GRAINBOW]),
            "sends": sends_dict,
        }

    p0_recs: List[Dict[str, Any]] = []
    p1_recs: List[Dict[str, Any]] = []
    for i in range(B):
        out0 = "W" if outcomes_p0[i] > 0 else ("L" if outcomes_p0[i] < 0 else "D")
        out1 = "L" if out0 == "W" else ("W" if out0 == "L" else "D")
        p0_recs.append(_pack(i, 0, float(scores_p0[i]), out0, p0_acts[i], int(p0_steps[i]),
                             int(m20_0[i]), int(m30_0[i]), int(m40_0[i])))
        p1_recs.append(_pack(i, 1, 1.0 - float(scores_p0[i]), out1, p1_acts[i], int(p1_steps[i]),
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
    recs_s0, _ = _run_seat_batch(
        m_cand, k_cand, t_cand, sp_cand,
        m_opp, k_opp, t_opp, sp_opp,
        EVAL_SEED_BASE, EVAL_N_SEEDS, env, ctx,
    )
    _, recs_s1 = _run_seat_batch(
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
    score_pct = round(100.0 * (w + 0.5 * d) / max(n, 1), 2)
    draw_pct = round(100.0 * d / max(n, 1), 2)
    ci = bootstrap_single_ci(recs, n_resamples=BOOT_RESAMPLES, boot_seed=boot_seed)

    def _seat_blk(s_idx: int) -> Dict[str, Any]:
        sub = [r for r in recs if r["seat"] == s_idx]
        sw = sum(1 for r in sub if r["outcome"] == "W")
        sd = sum(1 for r in sub if r["outcome"] == "D")
        sl = sum(1 for r in sub if r["outcome"] == "L")
        return {
            "wdl": f"{sw}-{sd}-{sl}",
            "score_pct": round(100.0 * (sw + 0.5 * sd) / max(len(sub), 1), 2),
        }

    win_recs = [r for r in recs if r["outcome"] == "W"]
    all_rnds = [r["terminal_round"] for r in recs]
    win_rnds = [r["terminal_round"] for r in win_recs]
    win_hist = {str(k): int(v) for k, v in sorted(collections.Counter(win_rnds).items())}
    all_hist = {str(k): int(v) for k, v in sorted(collections.Counter(all_rnds).items())}

    send_totals_win: collections.Counter = collections.Counter()
    send_totals_all: collections.Counter = collections.Counter()
    for r in recs:
        for sk, sv in r["sends"].items():
            send_totals_all[sk] += sv
    for r in win_recs:
        for sk, sv in r["sends"].items():
            send_totals_win[sk] += sv

    top_sends_per_win = [
        [k, round(v / max(len(win_recs), 1), 2)]
        for k, v in send_totals_win.most_common(8)
    ] if win_recs else []
    top_sends_per_game = [
        [k, round(v / max(n, 1), 2)]
        for k, v in send_totals_all.most_common(8)
    ] if recs else []

    def _mean(k: str) -> float:
        return round(float(np.mean([r[k] for r in recs])), 2) if recs else 0.0

    gz_games = sum(1 for r in recs if r["SendGroupedZebras"] > 0)
    gr_games = sum(1 for r in recs if r["SendGroupedRainbows"] > 0)
    gz_wins = sum(1 for r in win_recs if r["SendGroupedZebras"] > 0)
    gr_wins = sum(1 for r in win_recs if r["SendGroupedRainbows"] > 0)

    return {
        "n": n,
        "wins": w,
        "draws": d,
        "losses": l,
        "wdl": f"{w}-{d}-{l}",
        "score_pct": score_pct,
        "draw_pct": draw_pct,
        "ci95_lo_pct": ci["ci95_lo_pct"],
        "ci95_hi_pct": ci["ci95_hi_pct"],
        "p0": _seat_blk(0),
        "p1": _seat_blk(1),
        "avg_round": round(float(np.mean(all_rnds)), 2) if all_rnds else 0.0,
        "med_round": round(float(np.median(all_rnds)), 1) if all_rnds else 0.0,
        "avg_win_round": round(float(np.mean(win_rnds)), 2) if win_rnds else None,
        "med_win_round": round(float(np.median(win_rnds)), 1) if win_rnds else None,
        "win_round_hist": win_hist,
        "terminal_round_hist": all_hist,
        "r18_plus_pct": round(100.0 * sum(1 for r in recs if r["r18_plus"]) / max(n, 1), 2),
        "r20_plus_pct": round(100.0 * sum(1 for r in recs if r["r20_plus"]) / max(n, 1), 2),
        "r22_plus_pct": round(100.0 * sum(1 for r in recs if r["r22_plus"]) / max(n, 1), 2),
        "r25_plus_pct": round(100.0 * sum(1 for r in recs if r["r25_plus"]) / max(n, 1), 2),
        "r18_plus_wins_pct": round(100.0 * sum(1 for rv in win_rnds if rv >= 18) / max(len(win_recs), 1), 2) if win_recs else 0.0,
        "bb_per_win": round(float(np.mean([r["BB"] for r in win_recs])), 2) if win_recs else 0.0,
        "tb_per_win": round(float(np.mean([r["TB"] for r in win_recs])), 2) if win_recs else 0.0,
        "top_sends_per_win": top_sends_per_win,
        "top_sends_per_game": top_sends_per_game,
        "send_grouped_zebras_per_g": _mean("SendGroupedZebras"),
        "send_grouped_zebras_games_pct": round(100.0 * gz_games / max(n, 1), 2),
        "send_grouped_zebras_wins_pct": round(100.0 * gz_wins / max(len(win_recs), 1), 2) if win_recs else 0.0,
        "send_grouped_rainbows_per_g": _mean("SendGroupedRainbows"),
        "send_grouped_rainbows_games_pct": round(100.0 * gr_games / max(n, 1), 2),
        "send_grouped_rainbows_wins_pct": round(100.0 * gr_wins / max(len(win_recs), 1), 2) if win_recs else 0.0,
        "upg_farm_p1_per_g": _mean("UpgFarmP1"),
        "max_20_plus_per_g": _mean("Max20Plus"),
        "max_30_plus_per_g": _mean("Max30Plus"),
        "max_40_plus_per_g": _mean("Max40Plus"),
        "smfc_per_g": _mean("SMFC"),
        "gz_per_g": _mean("GZ"),
        "cycle_ace_path_per_g": _mean("CycleAcePath"),
        "place_farm_per_g": _mean("PlaceFarm"),
        "place_ace_per_g": _mean("PlaceAce"),
        "place_dart_per_g": _mean("PlaceDart"),
        "tb_per_g": _mean("TB"),
        "bb_per_g": _mean("BB"),
    }


def _evaluate_all(
    env_info: Dict[str, str],
    stage1_metas: Dict[str, Dict[str, Any]],
    stage2_metas: Dict[str, Dict[str, Any]],
    force: bool = False,
) -> Dict[str, Any]:
    cache_path = LOG_ROOT / "cells_cache.jsonl"
    games_jsonl = LOG_ROOT / "games.jsonl"
    sc_json = LOG_ROOT / "scorecard.json"
    sc_md = LOG_ROOT / "scorecard.md"

    # Resolve all model paths & strict legacy flags
    model_registry: Dict[str, Tuple[Path, bool]] = {
        k: (p, True) for k, p in LEGACY_CKPTS.items()
    }
    for k, p in C1_V2026_4_CKPTS.items():
        model_registry[k] = (p, False)
    for cfg in STAGE1_RUNS:
        model_registry[cfg["name"]] = (CKPT_ROOT / cfg["name"] / "spatial_latest.pt", False)
    for cfg in STAGE2_RUNS:
        model_registry[cfg["name"]] = (CKPT_ROOT / cfg["name"] / "spatial_latest.pt", False)

    ckpt_meta_cache: Dict[str, Dict[str, Any]] = {}
    for mname, (mpath, is_leg) in model_registry.items():
        ckpt_meta_cache[mname] = _verify_ckpt(mpath, expect_legacy=is_leg)

    # Build evaluation job list:
    # (cell_key, group, cand_name, t_cand, sp_cand, opp_name, t_opp, sp_opp)
    jobs: List[Tuple[str, str, str, float, str, str, float, str]] = []

    # 1. G1: Post-Cycle-2 fresh exploiters vs frozen Cycle 2 models (4 cells)
    for cfg in STAGE2_RUNS:
        jobs.append((
            f"g1_exp|{cfg['name']}|{cfg['target']}",
            "g1_post_exploiter",
            cfg["name"], 1.0, "stochastic",
            cfg["target"], 1.0, "stochastic",
        ))

    # 2. Matched-seed baseline drop-check on 99501..99700 (8 cells):
    #    Phase 0.2 (lam095_s302, lam099_s301) AND Cycle 1 (pilot_a_lam095, pilot_b_lam099)
    #    vs v4_macro_v1 and v4_psro_g3
    for base_name in ("lam095_s302", "lam099_s301", "pilot_a_lam095", "pilot_b_lam099"):
        for opp in ("v4_macro_v1", "v4_psro_g3"):
            jobs.append((
                f"base_ref|{base_name}|{opp}",
                "baseline_ref",
                base_name, 1.0, "stochastic",
                opp, 1.0, "stochastic",
            ))

    # 3. G2 + G4 + G5 Native T=1.0/stoch eval for c2_a_lam095 and c2_b_lam099 (20 cells)
    for cfg in STAGE1_RUNS:
        cname = cfg["name"]
        pool8_opps = PINNED_4 + [
            cfg["old_c1_exp_name"],
            cfg["prior_self_name"],
            cfg["newest_e1_name"],
            cfg["newest_e2_name"],
        ]
        for opp in pool8_opps:
            jobs.append((
                f"c2_native|{cname}|{opp}",
                "c2_native_pool8",
                cname, 1.0, "stochastic",
                opp, 1.0, "stochastic",
            ))
        jobs.append((
            f"c2_native|{cname}|baked_W",
            "c2_native_canary",
            cname, 1.0, "stochastic",
            "baked_W", 1.0, "stochastic",
        ))
        jobs.append((
            f"c2_native|{cname}|{cname}",
            "c2_selfplay",
            cname, 1.0, "stochastic",
            cname, 1.0, "stochastic",
        ))

    # Cross-lineage H2H: c2_a_lam095 vs c2_b_lam099 (1 cell)
    jobs.append((
        "c2_h2h|c2_a_lam095|c2_b_lam099",
        "c2_h2h",
        "c2_a_lam095", 1.0, "stochastic",
        "c2_b_lam099", 1.0, "stochastic",
    ))

    # 4. G3: Decoding sweep {0.5/g, 0.5/s, 0.75/s} vs legacy trio + prior Cycle 1 self (24 cells)
    for cfg in STAGE1_RUNS:
        cname = cfg["name"]
        g3_opps = LEGACY_TRIO + [cfg["prior_self_name"]]
        for opp in g3_opps:
            for t_c, sp_c in DECODING_SWEEP:
                dk = dec_key(t_c, sp_c)
                jobs.append((
                    f"g3_dec|{cname}|{dk}|{opp}",
                    "g3_decoding",
                    cname, t_c, sp_c,
                    opp, 1.0, "stochastic",
                ))

    # Provenance-keyed cache
    cached: Dict[str, List[Dict[str, Any]]] = {}
    if cache_path.exists() and not force:
        with open(cache_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                cached[obj["cache_id"]] = obj["records"]
        _log(f"[EVAL] Loaded {len(cached)} cached cells from {cache_path}")
    elif force and cache_path.exists():
        cache_path.unlink()

    job_cache_ids: Dict[str, str] = {}
    missing: List[Tuple[Tuple[str, str, str, float, str, str, float, str], str]] = []
    for j in jobs:
        cell_key, grp, cname, t_c, sp_c, oname, t_o, sp_o = j
        c_sha = ckpt_meta_cache[cname]["sha256"][:16]
        o_sha = ckpt_meta_cache[oname]["sha256"][:16]
        cid = (
            f"{cell_key}|{c_sha}|{o_sha}|{dec_key(t_c, sp_c)}|{dec_key(t_o, sp_o)}|"
            f"{env_info['sim_hash'][:12]}|{env_info['v4_mask_version']}|"
            f"{EVAL_SEED_BASE}:{EVAL_N_SEEDS}"
        )
        job_cache_ids[cell_key] = cid
        if cid not in cached:
            missing.append((j, cid))

    _log(f"[EVAL] Total cells={len(jobs)} | cached={len(jobs) - len(missing)} | to_run={len(missing)}")

    if missing:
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
        loaded_models: Dict[str, Tuple[SpatialDFAGruPolicy, torch.Tensor]] = {}

        def _get_model(mname: str) -> Tuple[SpatialDFAGruPolicy, torch.Tensor]:
            if mname in loaded_models:
                return loaded_models[mname]
            mpath, is_leg = model_registry[mname]
            m, ck = load_spatial_model(
                str(mpath),
                device,
                expected_sim_hash=EXPECTED_SIM_HASH_V2026_4,
                allow_hash_mismatch=is_leg,
            )
            assert bool(ck.get("sim2real", False)), f"Model {mname} must have sim2real=True"
            m = m.to(device, dtype=amp_dtype).eval()
            if device.type == "cuda":
                m.gru.flatten_parameters()
            with torch.no_grad():
                kt = m.encode_coarse_table(sp_table)
            loaded_models[mname] = (m, kt)
            return m, kt

        for idx_m, (j, cid) in enumerate(missing, start=1):
            cell_key, grp, cname, t_c, sp_c, oname, t_o, sp_o = j
            tc = time.perf_counter()
            m_c, k_c = _get_model(cname)
            m_o, k_o = _get_model(oname)
            recs = _run_mirrored_cell(m_c, k_c, t_c, sp_c, m_o, k_o, t_o, sp_o, env, ctx)
            cached[cid] = recs
            with open(cache_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"cache_id": cid, "cell_key": cell_key, "records": recs}) + "\n")
                fh.flush()
            summ = _summarize_cell(recs, boot_seed=20268000 + idx_m)
            _log(
                f"[EVAL {idx_m}/{len(missing)}] {cell_key}: {summ['wdl']} "
                f"score={summ['score_pct']:.2f}% [{summ['ci95_lo_pct']:.2f}%, {summ['ci95_hi_pct']:.2f}%] "
                f"avgR={summ['avg_round']:.2f} R20+={summ['r20_plus_pct']:.1f}% "
                f"UpgF={summ['upg_farm_p1_per_g']:.2f} AceCyc={summ['cycle_ace_path_per_g']:.2f} "
                f"({time.perf_counter()-tc:.1f}s)"
            )

    # Write flat per-game JSONL
    tmp_jsonl = games_jsonl.with_suffix(".jsonl.tmp")
    with open(tmp_jsonl, "w", encoding="utf-8") as fh:
        for j in jobs:
            cell_key, grp, cname, t_c, sp_c, oname, t_o, sp_o = j
            cid = job_cache_ids[cell_key]
            for r in cached[cid]:
                out_r = {
                    "cell_key": cell_key,
                    "group": grp,
                    "candidate": cname,
                    "cand_dec": dec_key(t_c, sp_c),
                    "opponent": oname,
                    "opp_dec": dec_key(t_o, sp_o),
                    **r,
                }
                fh.write(json.dumps(out_r) + "\n")
    os.replace(tmp_jsonl, games_jsonl)
    _log(f"[EVAL] Wrote {len(jobs) * EVAL_N_SEEDS * 2:,} per-game records to {games_jsonl}")

    def _recs(cell_key: str) -> List[Dict[str, Any]]:
        return cached[job_cache_ids[cell_key]]

    boot_counter = 20269000

    def _next_seed() -> int:
        nonlocal boot_counter
        boot_counter += 1
        return boot_counter

    # Summarize G1 post-C2 exploiters
    g1_cells: Dict[str, Any] = {}
    for cfg in STAGE2_RUNS:
        g1_cells[cfg["name"]] = _summarize_cell(_recs(f"g1_exp|{cfg['name']}|{cfg['target']}"), _next_seed())

    # Summarize matched-seed baseline refs
    baseline_refs: Dict[str, Dict[str, Any]] = {}
    for base_name in ("lam095_s302", "lam099_s301", "pilot_a_lam095", "pilot_b_lam099"):
        baseline_refs[base_name] = {}
        for opp in ("v4_macro_v1", "v4_psro_g3"):
            baseline_refs[base_name][opp] = _summarize_cell(_recs(f"base_ref|{base_name}|{opp}"), _next_seed())

    c2_native: Dict[str, Dict[str, Any]] = {}
    c2_g3_cells: Dict[str, Dict[str, Dict[str, Any]]] = {}
    gates_by_lineage: Dict[str, Dict[str, Any]] = {}

    h2h_a_vs_b = _summarize_cell(_recs("c2_h2h|c2_a_lam095|c2_b_lam099"), _next_seed())

    for cfg in STAGE1_RUNS:
        cname = cfg["name"]
        lin = cfg["lineage"].lower()
        phase0_base = cfg["phase0_baseline_name"]
        prior_c1 = cfg["prior_self_name"]
        pool8_opps = PINNED_4 + [
            cfg["old_c1_exp_name"],
            prior_c1,
            cfg["newest_e1_name"],
            cfg["newest_e2_name"],
        ]
        pool7_no_self = [o for o in pool8_opps if o != prior_c1]

        c2_native[cname] = {}
        for opp in pool8_opps + ["baked_W", cname]:
            c2_native[cname][opp] = _summarize_cell(_recs(f"c2_native|{cname}|{opp}"), _next_seed())

        # --- Gate G1: Post-C2 fresh exploitability ---
        e1_post = f"c2_post_e1_self_{lin}"
        e2_post = f"c2_post_e2_cross_{lin}"
        c_e1 = g1_cells[e1_post]
        c_e2 = g1_cells[e2_post]
        e1_ok = (c_e1["score_pct"] <= 75.0) or ((c_e1["med_win_round"] or 0.0) >= 18.0)
        e2_ok = (c_e2["score_pct"] <= 75.0) or ((c_e2["med_win_round"] or 0.0) >= 18.0)
        worst_e_name, worst_e_c = (e1_post, c_e1) if c_e1["score_pct"] >= c_e2["score_pct"] else (e2_post, c_e2)
        g1_pass = bool(e1_ok and e2_ok)
        g1_block = {
            "pass": g1_pass,
            "e1_name": e1_post,
            "e1_score_pct": c_e1["score_pct"],
            "e1_ci95_pct": [c_e1["ci95_lo_pct"], c_e1["ci95_hi_pct"]],
            "e1_wdl": c_e1["wdl"],
            "e1_med_win_round": c_e1["med_win_round"],
            "e1_pass": e1_ok,
            "e2_name": e2_post,
            "e2_score_pct": c_e2["score_pct"],
            "e2_ci95_pct": [c_e2["ci95_lo_pct"], c_e2["ci95_hi_pct"]],
            "e2_wdl": c_e2["wdl"],
            "e2_med_win_round": c_e2["med_win_round"],
            "e2_pass": e2_ok,
            "worst_exploiter": worst_e_name,
            "worst_score_pct": worst_e_c["score_pct"],
            "worst_med_win_round": worst_e_c["med_win_round"],
        }

        # --- Gate G2: Pool Strength ---
        mean_trio = bootstrap_mean_across_opps(
            [_recs(f"c2_native|{cname}|{opp}") for opp in LEGACY_TRIO],
            n_resamples=BOOT_RESAMPLES,
            boot_seed=_next_seed(),
        )
        mean_pool8 = bootstrap_mean_across_opps(
            [_recs(f"c2_native|{cname}|{opp}") for opp in pool8_opps],
            n_resamples=BOOT_RESAMPLES,
            boot_seed=_next_seed(),
        )
        mean_pool7_no_self = bootstrap_mean_across_opps(
            [_recs(f"c2_native|{cname}|{opp}") for opp in pool7_no_self],
            n_resamples=BOOT_RESAMPLES,
            boot_seed=_next_seed(),
        )
        min_pool8_opp = min(pool8_opps, key=lambda o: c2_native[cname][o]["score_pct"])
        min_pool8_val = c2_native[cname][min_pool8_opp]["score_pct"]
        min_pool7_opp = min(pool7_no_self, key=lambda o: c2_native[cname][o]["score_pct"])
        min_pool7_val = c2_native[cname][min_pool7_opp]["score_pct"]

        # Paired-by-seed deltas vs Phase 0.2 (Step 2a) AND vs Cycle 1 (pilot)
        diff_p0_macro = bootstrap_diff_ci(
            _recs(f"c2_native|{cname}|v4_macro_v1"),
            _recs(f"base_ref|{phase0_base}|v4_macro_v1"),
            n_resamples=BOOT_RESAMPLES,
            boot_seed=_next_seed(),
        )
        diff_p0_psro = bootstrap_diff_ci(
            _recs(f"c2_native|{cname}|v4_psro_g3"),
            _recs(f"base_ref|{phase0_base}|v4_psro_g3"),
            n_resamples=BOOT_RESAMPLES,
            boot_seed=_next_seed(),
        )
        diff_c1_macro = bootstrap_diff_ci(
            _recs(f"c2_native|{cname}|v4_macro_v1"),
            _recs(f"base_ref|{prior_c1}|v4_macro_v1"),
            n_resamples=BOOT_RESAMPLES,
            boot_seed=_next_seed(),
        )
        diff_c1_psro = bootstrap_diff_ci(
            _recs(f"c2_native|{cname}|v4_psro_g3"),
            _recs(f"base_ref|{prior_c1}|v4_psro_g3"),
            n_resamples=BOOT_RESAMPLES,
            boot_seed=_next_seed(),
        )

        g2_trio_ok = mean_trio["mean_pct"] >= 55.0
        g2_min8_ok = min_pool8_val >= 45.0
        g2_p0_macro_ok = diff_p0_macro["mean_diff_pp"] >= -5.0
        g2_p0_psro_ok = diff_p0_psro["mean_diff_pp"] >= -5.0
        g2_c1_macro_ok = diff_c1_macro["mean_diff_pp"] >= -5.0
        g2_c1_psro_ok = diff_c1_psro["mean_diff_pp"] >= -5.0
        g2_pass = bool(g2_trio_ok and g2_min8_ok and g2_p0_macro_ok and g2_p0_psro_ok)
        g2_block = {
            "pass": g2_pass,
            "mean_vs_legacy_trio": mean_trio,
            "mean_vs_pool8": mean_pool8,
            "mean_vs_pool7_no_self": mean_pool7_no_self,
            "trio_ge_55": g2_trio_ok,
            "min_pool8_opp": min_pool8_opp,
            "min_pool8_score_pct": min_pool8_val,
            "min_pool8_ge_45": g2_min8_ok,
            "min_pool7_no_self_opp": min_pool7_opp,
            "min_pool7_no_self_score_pct": min_pool7_val,
            "delta_vs_phase0_v4_macro_v1": diff_p0_macro,
            "delta_vs_phase0_v4_psro_g3": diff_p0_psro,
            "no_gt_5pp_drop_phase0_v4_macro_v1": g2_p0_macro_ok,
            "no_gt_5pp_drop_phase0_v4_psro_g3": g2_p0_psro_ok,
            "delta_vs_c1_v4_macro_v1": diff_c1_macro,
            "delta_vs_c1_v4_psro_g3": diff_c1_psro,
            "no_gt_5pp_drop_c1_v4_macro_v1": g2_c1_macro_ok,
            "no_gt_5pp_drop_c1_v4_psro_g3": g2_c1_psro_ok,
        }

        # --- Gate G3: Decoding Gap (< 10 pp per opponent) ---
        g3_opps = LEGACY_TRIO + [prior_c1]
        c2_g3_cells[cname] = {}
        per_opp_g3: Dict[str, Any] = {}
        for opp in g3_opps:
            native_recs = _recs(f"c2_native|{cname}|{opp}")
            native_c = c2_native[cname][opp]
            c2_g3_cells[cname][opp] = {"t1.0/stoch": native_c}
            diffs_by_dec: Dict[str, Any] = {}
            best_dec = "t1.0/stoch"
            best_gap_pp = 0.0
            max_signed_pp = -999.0
            worst_drop_pp = 999.0
            for t_c, sp_c in DECODING_SWEEP:
                dk = dec_key(t_c, sp_c)
                d_recs = _recs(f"g3_dec|{cname}|{dk}|{opp}")
                d_summ = _summarize_cell(d_recs, _next_seed())
                c2_g3_cells[cname][opp][dk] = d_summ
                d_ci = bootstrap_diff_ci(d_recs, native_recs, n_resamples=BOOT_RESAMPLES, boot_seed=_next_seed())
                diffs_by_dec[dk] = d_ci
                if d_ci["mean_diff_pp"] > max_signed_pp:
                    max_signed_pp = d_ci["mean_diff_pp"]
                    best_dec = dk
                if d_ci["mean_diff_pp"] > best_gap_pp:
                    best_gap_pp = d_ci["mean_diff_pp"]
                if d_ci["mean_diff_pp"] < worst_drop_pp:
                    worst_drop_pp = d_ci["mean_diff_pp"]
            per_opp_g3[opp] = {
                "native_score_pct": native_c["score_pct"],
                "diffs_vs_native": diffs_by_dec,
                "best_swept_dec": best_dec,
                "max_signed_diff_pp": round(max_signed_pp, 2),
                "best_T_minus_native_pp": round(best_gap_pp, 2),
                "worst_signed_drop_pp": round(worst_drop_pp, 2),
                "pass_lt_10pp": bool(best_gap_pp < 10.0),
            }
        max_opp_gap = max(v["best_T_minus_native_pp"] for v in per_opp_g3.values())
        g3_pass = all(v["pass_lt_10pp"] for v in per_opp_g3.values())
        g3_block = {
            "pass": g3_pass,
            "opponents": g3_opps,
            "per_opponent": per_opp_g3,
            "max_per_opp_gap_pp": round(max_opp_gap, 2),
        }

        # --- Gate G4: Late-Game Reach & Farming ---
        c_prior = c2_native[cname][prior_c1]
        c_canary = c2_native[cname]["baked_W"]
        c_sp = c2_native[cname][cname]
        g4_r20_ok = c_prior["r20_plus_pct"] >= 25.0
        g4_r22_ok = c_prior["r22_plus_pct"] > 5.0
        g4_farm_ok = (c_prior["upg_farm_p1_per_g"] >= 1.0) or (c_prior["max_20_plus_per_g"] >= 0.5)
        g4_pass = bool(g4_r20_ok and g4_r22_ok and g4_farm_ok)
        g4_block = {
            "pass": g4_pass,
            "vs_prior_self": {
                "opp": prior_c1,
                "wdl": c_prior["wdl"],
                "score_pct": c_prior["score_pct"],
                "r20_plus_pct": c_prior["r20_plus_pct"],
                "r22_plus_pct": c_prior["r22_plus_pct"],
                "r25_plus_pct": c_prior["r25_plus_pct"],
                "upg_farm_p1_per_g": c_prior["upg_farm_p1_per_g"],
                "max_20_plus_per_g": c_prior["max_20_plus_per_g"],
                "smfc_per_g": c_prior["smfc_per_g"],
                "r20_ge_25": g4_r20_ok,
                "r22_gt_5": g4_r22_ok,
                "farm_ok": g4_farm_ok,
            },
            "vs_baked_W_canary": {
                "wdl": c_canary["wdl"],
                "score_pct": c_canary["score_pct"],
                "r20_plus_pct": c_canary["r20_plus_pct"],
                "r22_plus_pct": c_canary["r22_plus_pct"],
                "r25_plus_pct": c_canary["r25_plus_pct"],
                "upg_farm_p1_per_g": c_canary["upg_farm_p1_per_g"],
                "max_20_plus_per_g": c_canary["max_20_plus_per_g"],
                "smfc_per_g": c_canary["smfc_per_g"],
            },
            "vs_selfplay": {
                "wdl": c_sp["wdl"],
                "r20_plus_pct": c_sp["r20_plus_pct"],
                "r22_plus_pct": c_sp["r22_plus_pct"],
                "upg_farm_p1_per_g": c_sp["upg_farm_p1_per_g"],
                "max_20_plus_per_g": c_sp["max_20_plus_per_g"],
                "avg_round": c_sp["avg_round"],
            },
        }

        # --- Gate G5: Cleanliness ---
        draw_cells: Dict[str, float] = {}
        for opp in pool8_opps + ["baked_W", cname]:
            draw_cells[f"vs_{opp}"] = c2_native[cname][opp]["draw_pct"]
        draw_cells["vs_h2h_other_lineage"] = h2h_a_vs_b["draw_pct"]
        draw_cells[f"vs_{e1_post}"] = c_e1["draw_pct"]
        draw_cells[f"vs_{e2_post}"] = c_e2["draw_pct"]
        max_draw_cell = max(draw_cells, key=lambda k: draw_cells[k])
        max_draw_pct = draw_cells[max_draw_cell]

        pool8_flat = [r for opp in pool8_opps for r in _recs(f"c2_native|{cname}|{opp}")]
        all_nat_flat = [r for opp in (pool8_opps + ["baked_W", cname]) for r in _recs(f"c2_native|{cname}|{opp}")]
        ace_pool8 = round(float(np.mean([r["CycleAcePath"] for r in pool8_flat])), 2)
        ace_all = round(float(np.mean([r["CycleAcePath"] for r in all_nat_flat])), 2)
        upg_pool8 = round(float(np.mean([r["UpgFarmP1"] for r in pool8_flat])), 2)
        upg_all = round(float(np.mean([r["UpgFarmP1"] for r in all_nat_flat])), 2)

        g5_draws_ok = max_draw_pct <= 10.0
        g5_ace_ok = (ace_pool8 <= 30.0) and (ace_all <= 30.0)
        g5_pass = bool(g5_draws_ok and g5_ace_ok)
        g5_block = {
            "pass": g5_pass,
            "max_draw_cell": max_draw_cell,
            "max_draw_pct": max_draw_pct,
            "draws_le_10_all_cells": g5_draws_ok,
            "draw_pct_by_cell": draw_cells,
            "cycle_ace_path_pooled_pool8_per_g": ace_pool8,
            "cycle_ace_path_pooled_all_native_per_g": ace_all,
            "cycle_ace_le_30": g5_ace_ok,
            "upg_farm_p1_pooled_pool8_per_g": upg_pool8,
            "upg_farm_p1_pooled_all_native_per_g": upg_all,
        }

        gates_by_lineage[cname] = {
            "G1": g1_block,
            "G2": g2_block,
            "G3": g3_block,
            "G4": g4_block,
            "G5": g5_block,
            "all_pass": bool(g1_pass and g2_pass and g3_pass and g4_pass and g5_pass),
        }

    # =========================================================================
    # Branch Triggers (docs/research_audit_r5_pure_rl_plan.md)
    # =========================================================================
    t1_per_lineage = {
        cname: {
            "fired": bool(gates_by_lineage[cname]["G5"]["max_draw_pct"] > 30.0),
            "max_draw_cell": gates_by_lineage[cname]["G5"]["max_draw_cell"],
            "max_draw_pct": gates_by_lineage[cname]["G5"]["max_draw_pct"],
        }
        for cname in ("c2_a_lam095", "c2_b_lam099")
    }
    t1_fired = any(v["fired"] for v in t1_per_lineage.values())

    t2_per_lineage = {}
    for cname in ("c2_a_lam095", "c2_b_lam099"):
        g = gates_by_lineage[cname]
        g13_pass = bool(g["G1"]["pass"] and g["G2"]["pass"] and g["G3"]["pass"])
        upg_prior = g["G4"]["vs_prior_self"]["upg_farm_p1_per_g"]
        upg_sp = g["G4"]["vs_selfplay"]["upg_farm_p1_per_g"]
        upg_pool8 = g["G5"]["upg_farm_p1_pooled_pool8_per_g"]
        sp_r20 = g["G4"]["vs_selfplay"]["r20_plus_pct"]
        lategame_dead = bool((upg_pool8 < 0.2) and (sp_r20 < 5.0))
        t2_per_lineage[cname] = {
            "g1_g3_pass": g13_pass,
            "upg_farm_p1_pool8_per_g": upg_pool8,
            "upg_farm_p1_prior_per_g": upg_prior,
            "upg_farm_p1_selfplay_per_g": upg_sp,
            "selfplay_r20_plus_pct": sp_r20,
            "lategame_wall_condition_met": lategame_dead,
            "strict_trigger_fired": bool(g13_pass and lategame_dead),
        }
    t2_fired = any(v["strict_trigger_fired"] for v in t2_per_lineage.values())

    ga = gates_by_lineage["c2_a_lam095"]
    gb = gates_by_lineage["c2_b_lam099"]
    cross_lineage_deltas = {
        "G1_worst_exploiter_pp": round(abs(ga["G1"]["worst_score_pct"] - gb["G1"]["worst_score_pct"]), 2),
        "G2_mean_trio_pp": round(abs(ga["G2"]["mean_vs_legacy_trio"]["mean_pct"] - gb["G2"]["mean_vs_legacy_trio"]["mean_pct"]), 2),
        "G2_min_pool8_pp": round(abs(ga["G2"]["min_pool8_score_pct"] - gb["G2"]["min_pool8_score_pct"]), 2),
        "G3_max_gap_pp": round(abs(ga["G3"]["max_per_opp_gap_pp"] - gb["G3"]["max_per_opp_gap_pp"]), 2),
        "G4_prior_r20_pp": round(abs(ga["G4"]["vs_prior_self"]["r20_plus_pct"] - gb["G4"]["vs_prior_self"]["r20_plus_pct"]), 2),
        "G5_max_draw_pp": round(abs(ga["G5"]["max_draw_pct"] - gb["G5"]["max_draw_pct"]), 2),
    }

    branch_triggers = {
        "trigger_1_draws_gt_30pct": {
            "fired": t1_fired,
            "per_lineage": t1_per_lineage,
            "action_if_fired": "Pause and fix R18 double-KO cause (e.g., score double-KO as loss for both sides or add R17 neural-only forks).",
        },
        "trigger_2_g1_g3_pass_but_lategame_dead": {
            "fired": t2_fired,
            "lategame_wall_present_any_lineage": any(v["lategame_wall_condition_met"] for v in t2_per_lineage.values()),
            "per_lineage": t2_per_lineage,
            "action_if_fired": "Stop running R1-only cycles; pull Step 2c forward (15-25% neural-only episode-split R17-R20 forks) and run matched-transition horizon test (T=128 vs T=256/512, >=5-6 paired seeds). If still ~0, add fixed DFAReferenceController as <=15% black-box sparring (pure RL).",
        },
        "trigger_3_same_lineage_seed_divergence_gt_20pp": {
            "fired": None,
            "status": "N/A (1 seed per lineage in Cycle 2: A=6102, B=6202; re-check after expanding to >=2 seeds per lineage)",
            "cross_lineage_A_vs_B_abs_deltas": cross_lineage_deltas,
        },
    }

    # =========================================================================
    # Phase 3 V5 Pivot Triggers (docs/research_audit_r5_pure_rl_plan.md)
    # "After 2-3 V4 cycles (with forks), worst fresh exploiter remains > 75%
    #  (median <= R13), best-T minus T=1.0 > 10 pp on PPO-vs-PPO, or
    #  UpgFarmP1 / late-game defense stays stuck due to slot, targeting, or
    #  wait-length limits."
    # =========================================================================
    v5_per_lineage: Dict[str, Any] = {}
    for cname in ("c2_a_lam095", "c2_b_lam099"):
        g = gates_by_lineage[cname]
        worst_sc = g["G1"]["worst_score_pct"]
        worst_med = g["G1"]["worst_med_win_round"]
        v5_a_exploit = bool((worst_sc > 75.0) and ((worst_med or 0.0) <= 13.0))
        v5_b_dec_gap = bool(g["G3"]["max_per_opp_gap_pp"] > 10.0)
        v5_c_lategame_stuck = bool(
            (g["G5"]["upg_farm_p1_pooled_pool8_per_g"] < 0.2)
            and (g["G4"]["vs_selfplay"]["r20_plus_pct"] < 5.0)
            and (g["G4"]["vs_prior_self"]["r20_plus_pct"] < 5.0)
        )
        v5_per_lineage[cname] = {
            "v5_a_worst_exp_gt_75_and_med_le_r13": v5_a_exploit,
            "worst_exploiter_score_pct": worst_sc,
            "worst_exploiter_med_win_round": worst_med,
            "v5_b_ppo_vs_ppo_dec_gap_gt_10pp": v5_b_dec_gap,
            "max_ppo_vs_ppo_dec_gap_pp": g["G3"]["max_per_opp_gap_pp"],
            "v5_c_lategame_farming_stuck": v5_c_lategame_stuck,
            "upg_farm_p1_pool8_per_g": g["G5"]["upg_farm_p1_pooled_pool8_per_g"],
            "selfplay_r20_plus_pct": g["G4"]["vs_selfplay"]["r20_plus_pct"],
            "prior_r20_plus_pct": g["G4"]["vs_prior_self"]["r20_plus_pct"],
        }

    both_fail_v5_a = all(v["v5_a_worst_exp_gt_75_and_med_le_r13"] for v in v5_per_lineage.values())
    any_fail_v5_b = any(v["v5_b_ppo_vs_ppo_dec_gap_gt_10pp"] for v in v5_per_lineage.values())
    both_fail_v5_c = all(v["v5_c_lategame_farming_stuck"] for v in v5_per_lineage.values())
    # Plan explicitly requires "After 2-3 V4 cycles (with forks)" before pivoting to V5.
    # Cycle 1 & Cycle 2 are 2 V4 cycles WITHOUT forks (R1-only).
    v5_forks_prerequisite_met = False
    v5_raw_symptom_present = bool(both_fail_v5_a or any_fail_v5_b or both_fail_v5_c)
    v5_pivot_now = bool(v5_forks_prerequisite_met and v5_raw_symptom_present)

    phase3_v5_triggers = {
        "cycles_completed_v2026_4": 2,
        "forks_tested_in_v4": False,
        "forks_prerequisite_met": v5_forks_prerequisite_met,
        "per_lineage": v5_per_lineage,
        "both_lineages_hit_v5_a_exploit_le_r13": both_fail_v5_a,
        "any_lineage_hit_v5_b_dec_gap_gt_10pp": any_fail_v5_b,
        "both_lineages_hit_v5_c_lategame_stuck": both_fail_v5_c,
        "raw_symptom_present": v5_raw_symptom_present,
        "strict_v5_pivot_fired": v5_pivot_now,
        "note": (
            "Plan requires 2-3 V4 cycles WITH forks before pivoting to V5 (and fixing the 3 Rust bugs in "
            "crates/btdb-py/src/lib.rs + resolving rl/train_v5.py rollout_steps wait cutoff before launching V5). "
            "Cycle 1 + Cycle 2 were R1-only (no forks)."
        ),
    }

    scorecard = {
        "provenance": {
            "timestamp_utc": _utc_now(),
            "git_rev": git_short_rev(),
            "sim_hash": env_info["sim_hash"],
            "sim_physics_version": env_info["sim_physics_version"],
            "v4_mask_version": env_info["v4_mask_version"],
            "eval_seed_base": EVAL_SEED_BASE,
            "eval_n_seeds": EVAL_N_SEEDS,
            "games_per_cell": EVAL_N_SEEDS * 2,
            "boot_resamples": BOOT_RESAMPLES,
            "games_jsonl": str(games_jsonl).replace("\\", "/"),
            "checkpoints": ckpt_meta_cache,
        },
        "stage1_training": stage1_metas,
        "stage2_training": stage2_metas,
        "g1_post_exploiter_eval": g1_cells,
        "matched_seed_baseline_refs": baseline_refs,
        "c2_native_eval": c2_native,
        "c2_h2h_a_vs_b": h2h_a_vs_b,
        "g3_decoding_eval": c2_g3_cells,
        "gates": gates_by_lineage,
        "branch_triggers": branch_triggers,
        "phase3_v5_triggers": phase3_v5_triggers,
    }

    tmp_json = sc_json.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    os.replace(tmp_json, sc_json)

    md_text = _render_scorecard_md(scorecard)
    tmp_md = sc_md.with_suffix(".md.tmp")
    tmp_md.write_text(md_text, encoding="utf-8")
    os.replace(tmp_md, sc_md)

    _log(f"[DONE] Wrote {sc_json} and {sc_md}")
    return scorecard


# =============================================================================
# Markdown Report Generator (Written Directly from Python)
# =============================================================================

def _fmt_sends(top_sends: List[List[Any]], k: int = 4) -> str:
    if not top_sends:
        return "—"
    return ", ".join(f"{name.replace('Send', '')}:{val:.1f}" for name, val in top_sends[:k])


def _fmt_wr(c: Dict[str, Any]) -> str:
    if c["avg_win_round"] is None:
        return "—"
    return f"R{c['avg_win_round']:.2f} / R{c['med_win_round']:.0f}"


def _render_scorecard_md(sc: Dict[str, Any]) -> str:
    prov = sc["provenance"]
    lines: List[str] = [
        "# Phase 2 Cycle 2: 2-Lineage V4 Pure-RL Push (`btdb-sim-v2026.4-parity`)",
        "",
        f"- **Generated (UTC):** `{prov['timestamp_utc']}`",
        f"- **Git Rev:** `{prov['git_rev']}`",
        f"- **Verified `sim_hash`:** `{prov['sim_hash']}` (`{prov['sim_physics_version']}`)",
        f"- **V4 Mask Version:** `{prov['v4_mask_version']}`",
        f"- **Eval Protocol:** `{prov['eval_n_seeds']}` fresh unused matched seeds (`{EVAL_SEED_BASE}..{EVAL_SEED_BASE + EVAL_N_SEEDS - 1}`) x `2` seats = `{prov['games_per_cell']}` mirrored games/cell | native `T=1.0/stoch` | `sim2real=True` | stateless per-env RNG | GRU reset per game | paired-by-seed bootstrap 95% CIs (`{BOOT_RESAMPLES}` resamples).",
        f"- **Per-Game JSONL:** `{prov['games_jsonl']}`",
        "",
        "## 0. Gate Verdict Summary (`G1-G5`)",
        "",
        "| Lineage | G1 (Exploitability) | G2 (Pool Strength) | G3 (Decoding Gap) | G4 (Late-Game / Farm) | G5 (Cleanliness) | Overall |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cname in ("c2_a_lam095", "c2_b_lam099"):
        g = sc["gates"][cname]
        g1 = g["G1"]
        g2 = g["G2"]
        g3 = g["G3"]
        g4 = g["G4"]
        g5 = g["G5"]
        lines.append(
            f"| `{cname}` | "
            f"**{'PASS' if g1['pass'] else 'FAIL'}** (worst {g1['worst_score_pct']:.2f}%, med R{g1['worst_med_win_round']}) | "
            f"**{'PASS' if g2['pass'] else 'FAIL'}** (trio {g2['mean_vs_legacy_trio']['mean_pct']:.2f}%, min8 {g2['min_pool8_score_pct']:.2f}%) | "
            f"**{'PASS' if g3['pass'] else 'FAIL'}** (max {g3['max_per_opp_gap_pp']:+.2f} pp) | "
            f"**{'PASS' if g4['pass'] else 'FAIL'}** (R20+ {g4['vs_prior_self']['r20_plus_pct']:.1f}%, R22+ {g4['vs_prior_self']['r22_plus_pct']:.1f}%, UpgF {g4['vs_prior_self']['upg_farm_p1_per_g']:.2f}/g) | "
            f"**{'PASS' if g5['pass'] else 'FAIL'}** (maxD {g5['max_draw_pct']:.1f}%, Ace {g5['cycle_ace_path_pooled_pool8_per_g']:.2f}/g) | "
            f"**{'PASS' if g['all_pass'] else 'FAIL'}** |"
        )

    lines += [
        "",
        "## 1. Training Runs Summary (Stages 1 & 2)",
        "",
        "| Stage | Run Name | Target / Lineage | Seed | Updates | Learners (`L`) | Transitions | Wall Time (min) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cfg in STAGE1_RUNS:
        m = sc["stage1_training"][cfg["name"]]
        lines.append(
            f"| Stage 1 (C2 Main) | `{cfg['name']}` | Lin {cfg['lineage']} (`lam={cfg['gae_lambda']}`, `ent={cfg['ent_coef']}->{cfg['ent_coef_end']}`) | "
            f"`{m['seed']}` | `{m['updates']}` | `{m['learners']}` | `{m['total_learner_transitions']:,}` | {m['elapsed_s']/60.0:.2f} |"
        )
    for cfg in STAGE2_RUNS:
        m = sc["stage2_training"][cfg["name"]]
        lines.append(
            f"| Stage 2 (Post-C2 Exp) | `{cfg['name']}` | vs `{cfg['target']}` (Lin {cfg['lineage']}) | "
            f"`{m['seed']}` | `{m['updates']}` | `{m['learners']}` | `{m['total_learner_transitions']:,}` | {m['elapsed_s']/60.0:.2f} |"
        )

    lines += ["", "### Stage 1 Pool Isolation & Final `[PFSP-STATS]`", ""]
    for cfg in STAGE1_RUNS:
        m = sc["stage1_training"][cfg["name"]]
        c1s = m.get("cycle_snapshots", {}).get("spatial_c1", {})
        c2s = m.get("cycle_snapshots", {}).get("spatial_c2", {})
        lines.append(
            f"- **`{cfg['name']}`** (isolation verified=`{m.get('pool_isolation_verified')}`, "
            f"`spatial_c1.pt` upd=`{c1s.get('update')}`, `spatial_c2.pt` upd=`{c2s.get('update')}` in `{m.get('pool_dir')}`): "
            f"`{m.get('final_pfsp_stats', '')}`"
        )

    # Gate G1: Post-C2 Exploiters
    lines += [
        "",
        "## 2. Gate `G1` — Post-Cycle-2 Fresh Exploitability (`<= 75%` or Med Win `>= R18`, Seeds `99501..99700`)",
        "",
        "| Exploiter | Cycle 2 Target | W-D-L | Score `(W+0.5D)/N` [95% CI] | P0 / P1 | Avg / Med Win R | GrpZebra (R11) /g (%wins) | GrpRainbow (R13) /g (%wins) | Top Sends / Win |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for cfg in STAGE2_RUNS:
        c = sc["g1_post_exploiter_eval"][cfg["name"]]
        lines.append(
            f"| `{cfg['name']}` | `{cfg['target']}` | `{c['wdl']}` | "
            f"**{c['score_pct']:.2f}%** [{c['ci95_lo_pct']:.2f}%, {c['ci95_hi_pct']:.2f}%] | "
            f"{c['p0']['score_pct']:.1f}% / {c['p1']['score_pct']:.1f}% | {_fmt_wr(c)} | "
            f"{c['send_grouped_zebras_per_g']:.2f} ({c['send_grouped_zebras_wins_pct']:.1f}%) | "
            f"{c['send_grouped_rainbows_per_g']:.2f} ({c['send_grouped_rainbows_wins_pct']:.1f}%) | "
            f"`{_fmt_sends(c['top_sends_per_win'])}` |"
        )

    lines += ["", "### Post-Cycle-2 Exploiter Winning Round Histograms", ""]
    for cfg in STAGE2_RUNS:
        c = sc["g1_post_exploiter_eval"][cfg["name"]]
        lines.append(f"- **`{cfg['name']}` vs `{cfg['target']}`:** `{c['win_round_hist']}`")

    # Gate G2: Pool-8 + Canary + Self-Play + H2H
    lines += [
        "",
        "## 3. Gate `G2` — Pool-8 Strength & Matched-Seed Drop Check (`99501..99700`, Native `T=1.0/stoch`)",
        "",
        "### 3a. Cycle 2 Native Scorecard vs Pool-8, `baked_W` Canary, Self-Play, and Cross-Lineage H2H",
        "",
        "| Candidate | Opponent | W-D-L | Score `(W+0.5D)/N` [95% CI] | P0 / P1 | Draw% | AvgR | R20+% | R22+% | `UpgFarmP1`/g | `Max20+`/g | `CycleAcePath`/g |",
        "| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cfg in STAGE1_RUNS:
        cname = cfg["name"]
        opps_order = PINNED_4 + [
            cfg["old_c1_exp_name"],
            cfg["prior_self_name"],
            cfg["newest_e1_name"],
            cfg["newest_e2_name"],
            "baked_W",
            cname,
        ]
        for opp in opps_order:
            c = sc["c2_native_eval"][cname][opp]
            lines.append(
                f"| `{cname}` | `{opp}` | `{c['wdl']}` | "
                f"**{c['score_pct']:.2f}%** [{c['ci95_lo_pct']:.2f}%, {c['ci95_hi_pct']:.2f}%] | "
                f"{c['p0']['score_pct']:.1f}% / {c['p1']['score_pct']:.1f}% | {c['draw_pct']:.1f}% | "
                f"{c['avg_round']:.2f} | {c['r20_plus_pct']:.1f}% | {c['r22_plus_pct']:.1f}% | "
                f"{c['upg_farm_p1_per_g']:.2f} | {c['max_20_plus_per_g']:.2f} | {c['cycle_ace_path_per_g']:.2f} |"
            )
    h2h = sc["c2_h2h_a_vs_b"]
    lines.append(
        f"| `c2_a_lam095` | `c2_b_lam099` (H2H) | `{h2h['wdl']}` | "
        f"**{h2h['score_pct']:.2f}%** [{h2h['ci95_lo_pct']:.2f}%, {h2h['ci95_hi_pct']:.2f}%] | "
        f"{h2h['p0']['score_pct']:.1f}% / {h2h['p1']['score_pct']:.1f}% | {h2h['draw_pct']:.1f}% | "
        f"{h2h['avg_round']:.2f} | {h2h['r20_plus_pct']:.1f}% | {h2h['r22_plus_pct']:.1f}% | "
        f"{h2h['upg_farm_p1_per_g']:.2f} | {h2h['max_20_plus_per_g']:.2f} | {h2h['cycle_ace_path_per_g']:.2f} |"
    )

    lines += [
        "",
        "### 3b. Matched-Seed Baselines (`99501..99700`) & Gate `G2` Sub-Checks",
        "",
        "| Model | Mean vs Legacy Trio (`>= 55%`) | Mean vs Pool-8 | Min Pool-8 (`>= 45%`) | Delta vs Phase 0.2 `v4_macro_v1` / `v4_psro_g3` (`>= -5 pp`) | Delta vs Cycle 1 `v4_macro_v1` / `v4_psro_g3` | `G2` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cname in ("c2_a_lam095", "c2_b_lam099"):
        g2 = sc["gates"][cname]["G2"]
        mt = g2["mean_vs_legacy_trio"]
        m8 = g2["mean_vs_pool8"]
        dp0m = g2["delta_vs_phase0_v4_macro_v1"]
        dp0p = g2["delta_vs_phase0_v4_psro_g3"]
        dc1m = g2["delta_vs_c1_v4_macro_v1"]
        dc1p = g2["delta_vs_c1_v4_psro_g3"]
        lines.append(
            f"| `{cname}` | **{mt['mean_pct']:.2f}%** [{mt['ci95_lo_pct']:.2f}%, {mt['ci95_hi_pct']:.2f}%] | "
            f"{m8['mean_pct']:.2f}% [{m8['ci95_lo_pct']:.2f}%, {m8['ci95_hi_pct']:.2f}%] | "
            f"{g2['min_pool8_score_pct']:.2f}% (`{g2['min_pool8_opp']}`) | "
            f"{dp0m['mean_diff_pp']:+.2f} [{dp0m['ci95_lo_pp']:+.2f}, {dp0m['ci95_hi_pp']:+.2f}] / "
            f"{dp0p['mean_diff_pp']:+.2f} [{dp0p['ci95_lo_pp']:+.2f}, {dp0p['ci95_hi_pp']:+.2f}] | "
            f"{dc1m['mean_diff_pp']:+.2f} [{dc1m['ci95_lo_pp']:+.2f}, {dc1m['ci95_hi_pp']:+.2f}] / "
            f"{dc1p['mean_diff_pp']:+.2f} [{dc1p['ci95_lo_pp']:+.2f}, {dc1p['ci95_hi_pp']:+.2f}] | "
            f"**{'PASS' if g2['pass'] else 'FAIL'}** |"
        )

    # Gate G3: Decoding Gap
    lines += [
        "",
        "## 4. Gate `G3` — Decoding Gap Sweep (`{0.5/g, 0.5/s, 0.75/s}` vs Native `1.0/s`, `< 10 pp` per Opponent)",
        "",
        "| Model | Opponent | `t1.0/stoch` | `t0.5/greedy` (Delta [95% CI]) | `t0.5/stoch` (Delta [95% CI]) | `t0.75/stoch` (Delta [95% CI]) | `best-T minus 1.0` | Worst Drop | Pass? |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cfg in STAGE1_RUNS:
        cname = cfg["name"]
        for opp in LEGACY_TRIO + [cfg["prior_self_name"]]:
            po = sc["gates"][cname]["G3"]["per_opponent"][opp]
            cells_o = sc["g3_decoding_eval"][cname][opp]

            def _fmt_dec(dk: str) -> str:
                s = cells_o[dk]["score_pct"]
                d = po["diffs_vs_native"][dk]
                return f"{s:.2f}% ({d['mean_diff_pp']:+.2f} [{d['ci95_lo_pp']:+.2f}, {d['ci95_hi_pp']:+.2f}])"

            lines.append(
                f"| `{cname}` | `{opp}` | **{po['native_score_pct']:.2f}%** | "
                f"{_fmt_dec('t0.5/greedy')} | {_fmt_dec('t0.5/stoch')} | {_fmt_dec('t0.75/stoch')} | "
                f"**{po['best_T_minus_native_pp']:+.2f} pp** | {po['worst_signed_drop_pp']:+.2f} pp | "
                f"**{'PASS' if po['pass_lt_10pp'] else 'FAIL'}** |"
            )

    # Gate G4 & G5
    lines += [
        "",
        "## 5. Gates `G4` (Late-Game Reach & Farming) & `G5` (Cleanliness)",
        "",
        "| Model | vs Prior C1: R20+% (`>=25%`) / R22+% (`>5%`) | vs Prior C1: `UpgFarmP1`/g (`>=1.0`) / `Max20+`/g (`>=0.5`) | `baked_W` Canary: R20+% / R22+% / `UpgFarmP1`/g | Self-Play: R20+% / `UpgFarmP1`/g | Max Draw% (`<=10%`) | Pooled `CycleAcePath`/g (`<=30`) | `G4` / `G5` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cname in ("c2_a_lam095", "c2_b_lam099"):
        g4 = sc["gates"][cname]["G4"]
        g5 = sc["gates"][cname]["G5"]
        vp = g4["vs_prior_self"]
        vc = g4["vs_baked_W_canary"]
        vs = g4["vs_selfplay"]
        lines.append(
            f"| `{cname}` | {vp['r20_plus_pct']:.1f}% / {vp['r22_plus_pct']:.1f}% | "
            f"{vp['upg_farm_p1_per_g']:.2f} / {vp['max_20_plus_per_g']:.2f} | "
            f"{vc['r20_plus_pct']:.1f}% / {vc['r22_plus_pct']:.1f}% / {vc['upg_farm_p1_per_g']:.2f} | "
            f"{vs['r20_plus_pct']:.1f}% / {vs['upg_farm_p1_per_g']:.2f} | "
            f"{g5['max_draw_pct']:.1f}% (`{g5['max_draw_cell']}`) | "
            f"{g5['cycle_ace_path_pooled_pool8_per_g']:.2f} (all: {g5['cycle_ace_path_pooled_all_native_per_g']:.2f}) | "
            f"**{'PASS' if g4['pass'] else 'FAIL'}** / **{'PASS' if g5['pass'] else 'FAIL'}** |"
        )

    # Branch Triggers
    bt = sc["branch_triggers"]
    lines += [
        "",
        "## 6. Branch Triggers (`docs/research_audit_r5_pure_rl_plan.md`)",
        "",
        f"1. **Trigger 1 (Draws > 30%):** **{'FIRED' if bt['trigger_1_draws_gt_30pct']['fired'] else 'NOT FIRED'}** — "
        + ", ".join(
            f"`{k}` max={v['max_draw_pct']:.1f}% (`{v['max_draw_cell']}`)"
            for k, v in bt["trigger_1_draws_gt_30pct"]["per_lineage"].items()
        ),
        f"2. **Trigger 2 (`G1-G3` pass, `UpgFarmP1 < 0.2/g` and self-play `R20+ < 5%`):** "
        f"**{'FIRED' if bt['trigger_2_g1_g3_pass_but_lategame_dead']['fired'] else 'NOT FIRED (strict)'}** "
        f"(late-game wall present: **{bt['trigger_2_g1_g3_pass_but_lategame_dead']['lategame_wall_present_any_lineage']}**) — "
        + ", ".join(
            f"`{k}` G1-3={'PASS' if v['g1_g3_pass'] else 'FAIL'}, UpgF(pool8)={v['upg_farm_p1_pool8_per_g']:.2f}/g, SP R20+={v['selfplay_r20_plus_pct']:.1f}%"
            for k, v in bt["trigger_2_g1_g3_pass_but_lategame_dead"]["per_lineage"].items()
        ),
        f"3. **Trigger 3 (Same-lineage seeds diverge > 20 pp on any gate):** **{bt['trigger_3_same_lineage_seed_divergence_gt_20pp']['status']}** "
        f"| Cross-lineage |A-B| deltas: `{bt['trigger_3_same_lineage_seed_divergence_gt_20pp']['cross_lineage_A_vs_B_abs_deltas']}`",
    ]

    # Phase 3 V5 Pivot Triggers
    v5 = sc["phase3_v5_triggers"]
    lines += [
        "",
        "## 7. Phase 3 V5 Pivot Triggers (`docs/research_audit_r5_pure_rl_plan.md`)",
        "",
        f"- **V4 Cycles Completed (`v2026.4`):** `{v5['cycles_completed_v2026_4']}` | **Forks Tested Yet:** `{v5['forks_tested_in_v4']}` (plan prerequisite: 2-3 V4 cycles **with forks**)",
        f"- **Strict V5 Pivot Trigger Fired Now:** **{'YES' if v5['strict_v5_pivot_fired'] else 'NO (forks prerequisite not yet run)'}** | **Raw V5 Symptom Present:** **{v5['raw_symptom_present']}**",
        "",
        "| Lineage | V5-A: Worst Exp > 75% & Med <= R13 | V5-B: PPO-vs-PPO Dec Gap > 10 pp | V5-C: Late-Game / Farm Stuck |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for cname in ("c2_a_lam095", "c2_b_lam099"):
        pv = v5["per_lineage"][cname]
        lines.append(
            f"| `{cname}` | **{'HIT' if pv['v5_a_worst_exp_gt_75_and_med_le_r13'] else 'CLEAR'}** "
            f"(worst {pv['worst_exploiter_score_pct']:.2f}%, med R{pv['worst_exploiter_med_win_round']}) | "
            f"**{'HIT' if pv['v5_b_ppo_vs_ppo_dec_gap_gt_10pp'] else 'CLEAR'}** "
            f"(max {pv['max_ppo_vs_ppo_dec_gap_pp']:+.2f} pp) | "
            f"**{'HIT' if pv['v5_c_lategame_farming_stuck'] else 'CLEAR'}** "
            f"(UpgF={pv['upg_farm_p1_pool8_per_g']:.2f}/g, SP R20+={pv['selfplay_r20_plus_pct']:.1f}%, Prior R20+={pv['prior_r20_plus_pct']:.1f}%) |"
        )
    lines += [
        "",
        f"> **Note:** {v5['note']}",
        "",
    ]
    return "\n".join(lines)


# =============================================================================
# Main Orchestrator
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2 Cycle 2: 2-Lineage V4 Pure-RL Push on v2026.4")
    ap.add_argument("--stage", choices=("all", "1", "2", "3"), default="all")
    ap.add_argument("--force", action="store_true", help="Ignore existing .done_ markers for requested stage(s)")
    args = ap.parse_args()

    py = sys.executable
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)

    env_info = _verify_env_v2026_4()
    _log(
        f"[INIT] Phase 2 Cycle 2 Orchestrator | git={git_short_rev()} | "
        f"sim_hash={env_info['sim_hash']} ({env_info['sim_physics_version']}) | "
        f"V4_MASK_VERSION={env_info['v4_mask_version']}"
    )

    # Pre-verify all 7 legacy v2026.3 checkpoints and all 8 Cycle 1 v2026.4 checkpoints
    for k, p in LEGACY_CKPTS.items():
        _verify_ckpt(p, expect_legacy=True)
    for k, p in C1_V2026_4_CKPTS.items():
        _verify_ckpt(p, expect_legacy=False)
    _log(
        f"[INIT] Verified {len(LEGACY_CKPTS)} legacy v2026.3 checkpoints and "
        f"{len(C1_V2026_4_CKPTS)} Cycle 1 v2026.4 checkpoints."
    )

    stage1_metas: Dict[str, Dict[str, Any]] = {}
    stage2_metas: Dict[str, Dict[str, Any]] = {}

    if args.stage in ("all", "1"):
        _log("=== STAGE 1: Cycle 2 Main Training (1,000 Updates Each, L=1344, 172.03M Transitions) ===")
        for cfg in STAGE1_RUNS:
            stage1_metas[cfg["name"]] = run_c2_main_stage(py, cfg, force=args.force)
    else:
        for cfg in STAGE1_RUNS:
            m = _done_marker(f"stage1_{cfg['name']}")
            if m.exists():
                stage1_metas[cfg["name"]] = json.loads(m.read_text(encoding="utf-8"))

    if args.stage in ("all", "2"):
        _log("=== STAGE 2: Post-Cycle-2 Fresh Exploitability Check (4 Fresh 650-Update Exploiters) ===")
        for cfg in STAGE2_RUNS:
            stage2_metas[cfg["name"]] = run_exploiter_stage(
                py, cfg, CKPT_ROOT / "stage2_targets", "stage2", force=args.force
            )
    else:
        for cfg in STAGE2_RUNS:
            m = _done_marker(f"stage2_{cfg['name']}")
            if m.exists():
                stage2_metas[cfg["name"]] = json.loads(m.read_text(encoding="utf-8"))

    if args.stage in ("all", "3"):
        _log("=== STAGE 3: Full G1-G5 Gate Evaluation, Branch Triggers & Phase 3 V5 Pivot Triggers ===")
        _evaluate_all(env_info, stage1_metas, stage2_metas, force=args.force)

    _log("[ALL DONE] Phase 2 Cycle 2 Orchestrator finished cleanly.")


if __name__ == "__main__":
    main()
