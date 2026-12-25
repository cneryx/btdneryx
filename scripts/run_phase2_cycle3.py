"""
Phase 2 Cycle 3: Episode-Split Neural-Only Forks (`btdb-sim-v2026.4-parity`)
+ Matched-Transition Horizon Test (`T=128, N=1024` vs `T=256, N=512`)
(`docs/research_audit_r5_pure_rl_plan.md`).

Frozen physics: `sim_hash = f27207811e27c047313f4a43ca43daf1e2b7b95996af71b18ce0527c1ccd1abc`
(`btdb-sim-v2026.4-parity`, `v4-mask-2026.4-ace2s-24sends`).
Pure RL only (`--shaping 0.0`, `--bc-kl-coef 0.0`, `baked_W` strictly benchmark-only / R20+ canary,
NEVER in `--league-dir`).

Stages (resumable via `.done_<stage>.json` under `logs/phase2_c3/`):
  - Stage 2 (Main Training): Start from `checkpoints_phase2_c2/c2_a_lam095/spatial_latest.pt`
      with two strictly isolated per-run 8-opponent pools (`checkpoints_phase2_c3/pool_t128/`,
      `pool_t256/`) and 25% neural-only forks from `data/fork_archives/offside_v2026_4_r16_28_train.btdbarch`:
        * Arm H1 (`c3_t128_fork25`): N=1024, T=128, updates=1000, L=1344 (172,032,000 transitions)
        * Arm H2 (`c3_t256_fork25`): N=512,  T=256, updates=1000, L=672  (172,032,000 transitions)
  - Stage 3 (Post-Cycle-3 Fresh Exploitability): 4 fresh 650-update exploiters on `v2026.4`
      (`N=1024, T=128, updates=650`, 85,196,800 transitions each, isolated single-target `--league-dir`):
        * vs `c3_t128_fork25`: `c3_post_e1_self_t128` (seed 9101), `c3_post_e2_cross_t128` (seed 9102)
        * vs `c3_t256_fork25`: `c3_post_e1_self_t256` (seed 9201), `c3_post_e2_cross_t256` (seed 9202)
  - Stage 4 (Full G1-G5 + Held-Out Episode-Split Fork Eval):
      200 fresh unused matched seeds (`99701..99900`) x 2 seats = 400 mirrored games/cell,
      native `T=1.0/stoch`, `sim2real=True`, stateless per-env RNG, GRU reset per game,
      paired-by-seed bootstrap 95% CIs (5,000 resamples):
        * R1-start: G1, G2, G3, G4, G5, cross-arm H2H (`c3_t256_fork25` vs `c3_t128_fork25`)
        * Held-out Fork (`offside_v2026_4_r16_28_eval.btdbarch`, 200 stratified base snapshots x 2 seats = 400 mirrored games/cell):
          both arms vs `c2_a_lam095` & `v4_macro_v1` (Step 2c gate >= 60%) + cross-arm fork H2H
        * Explicit Phase 3 V5 Pivot Gate Verdict
      Writes `logs/phase2_c3/games.jsonl`, `scorecard.json`, and `scorecard.md` directly from Python.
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
from scripts.build_fork_archive import load_fork_archive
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
EXPECTED_MASK_VERSION = "v4-mask-2026.4-ace2s-24sends"
LEGACY_SIM_HASH_V2026_3 = "c582b611306ca3bf418d34dbd9ce485d7a9545d67c9a990f2fbcfbf752cf8228"

TRAIN_FORK_ARCHIVE = Path("data/fork_archives/offside_v2026_4_r16_28_train.btdbarch")
EVAL_FORK_ARCHIVE = Path("data/fork_archives/offside_v2026_4_r16_28_eval.btdbarch")
ARCHIVE_MANIFEST = Path("logs/phase2_c3/archive_manifest.json")

C1_CKPT_ROOT = Path("checkpoints_phase2")
C2_CKPT_ROOT = Path("checkpoints_phase2_c2")
CKPT_ROOT = Path("checkpoints_phase2_c3")
LOG_ROOT = Path("logs/phase2_c3")

CYCLE3_UPDATES = 1000
EXPLOITER_UPDATES = 650
EXP_NUM_ENVS = 1024
EXP_ROLLOUT_STEPS = 128
FRAME_SKIP = 6
MAX_TICKS_R1 = 20000
MAX_TICKS_FORK = 36000

EVAL_SEED_BASE = 99701
EVAL_N_SEEDS = 200  # 99701..99900 x 2 seats = 400 mirrored games / cell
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
    "v4_macro_v1": Path("checkpoints_macro_v1/v4_macro_v1/spatial_latest.pt"),
    "exp_macro": Path("checkpoints_macro_v1/exploiter_vs_macro_v1/spatial_latest.pt"),
    "exp_g3": Path("checkpoints_psro/exp_g3/spatial_latest.pt"),
    "v4_psro_g3": Path("checkpoints_psro/v4_psro_g3/spatial_latest.pt"),
    "baked_W": Path("checkpoints_step0/v4_bc_weighted_baked.pt"),
}

# Prior v2026.4 checkpoints (exact v2026.4 sim_hash strictly enforced)
PRIOR_V2026_4_CKPTS: Dict[str, Path] = {
    "post_e1_self_a": C1_CKPT_ROOT / "post_e1_self_a" / "spatial_latest.pt",
    "c2_a_lam095": C2_CKPT_ROOT / "c2_a_lam095" / "spatial_latest.pt",
    "c2_post_e1_self_a": C2_CKPT_ROOT / "c2_post_e1_self_a" / "spatial_latest.pt",
    "c2_post_e1_self_b": C2_CKPT_ROOT / "c2_post_e1_self_b" / "spatial_latest.pt",
}

LEGACY_TRIO = ["v4_macro_v1", "exp_macro", "exp_g3"]
PINNED_4 = ["v4_macro_v1", "exp_macro", "exp_g3", "v4_psro_g3"]
POOL8_OPP_NAMES = [
    "v4_macro_v1",
    "exp_macro",
    "exp_g3",
    "v4_psro_g3",
    "post_e1_self_a",
    "c2_a_lam095",
    "c2_post_e1_self_a",
    "c2_post_e1_self_b",
]
DECODING_SWEEP: List[Tuple[float, str]] = [
    (0.5, "greedy"),
    (0.5, "stochastic"),
    (0.75, "stochastic"),
]

# Stage 2: Cycle 3 Main Training — Matched-Transition Horizon Test (172,032,000 transitions each!)
STAGE2_ARMS: List[Dict[str, Any]] = [
    {
        "name": "c3_t128_fork25",
        "arm_label": "H1 (T=128, N=1024)",
        "init_ckpt": PRIOR_V2026_4_CKPTS["c2_a_lam095"],
        "pool_dir": CKPT_ROOT / "pool_t128",
        "other_pool_dir": CKPT_ROOT / "pool_t256",
        "num_envs": 1024,
        "rollout_steps": 128,
        "expected_learners": 1344,
        "seed": 6103,
    },
    {
        "name": "c3_t256_fork25",
        "arm_label": "H2 (T=256, N=512)",
        "init_ckpt": PRIOR_V2026_4_CKPTS["c2_a_lam095"],
        "pool_dir": CKPT_ROOT / "pool_t256",
        "other_pool_dir": CKPT_ROOT / "pool_t128",
        "num_envs": 512,
        "rollout_steps": 256,
        "expected_learners": 672,
        "seed": 6103,
    },
]

# Stage 3: Post-Cycle-3 Fresh Exploitability Check (4 fresh 650-update exploiters on v2026.4)
STAGE3_EXPLOITERS: List[Dict[str, Any]] = [
    {
        "name": "c3_post_e1_self_t128",
        "arm": "c3_t128_fork25",
        "kind": "E1_self",
        "target": "c3_t128_fork25",
        "target_ckpt": CKPT_ROOT / "c3_t128_fork25" / "spatial_latest.pt",
        "init_ckpt": CKPT_ROOT / "c3_t128_fork25" / "spatial_latest.pt",
        "init_is_legacy": False,
        "target_is_legacy": False,
        "seed": 9101,
    },
    {
        "name": "c3_post_e2_cross_t128",
        "arm": "c3_t128_fork25",
        "kind": "E2_cross",
        "target": "c3_t128_fork25",
        "target_ckpt": CKPT_ROOT / "c3_t128_fork25" / "spatial_latest.pt",
        "init_ckpt": PRIOR_V2026_4_CKPTS["c2_post_e1_self_a"],
        "init_is_legacy": False,
        "target_is_legacy": False,
        "seed": 9102,
    },
    {
        "name": "c3_post_e1_self_t256",
        "arm": "c3_t256_fork25",
        "kind": "E1_self",
        "target": "c3_t256_fork25",
        "target_ckpt": CKPT_ROOT / "c3_t256_fork25" / "spatial_latest.pt",
        "init_ckpt": CKPT_ROOT / "c3_t256_fork25" / "spatial_latest.pt",
        "init_is_legacy": False,
        "target_is_legacy": False,
        "seed": 9201,
    },
    {
        "name": "c3_post_e2_cross_t256",
        "arm": "c3_t256_fork25",
        "kind": "E2_cross",
        "target": "c3_t256_fork25",
        "target_ckpt": CKPT_ROOT / "c3_t256_fork25" / "spatial_latest.pt",
        "init_ckpt": PRIOR_V2026_4_CKPTS["c2_post_e1_self_a"],
        "init_is_legacy": False,
        "target_is_legacy": False,
        "seed": 9202,
    },
]


# =============================================================================
# Utilities & Strict Verification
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
        raise RuntimeError(f"FATAL sim_hash mismatch: expected={EXPECTED_SIM_HASH_V2026_4}, got={sim_h}")
    if phys != EXPECTED_PHYSICS_VERSION:
        raise RuntimeError(f"FATAL SIM_PHYSICS_VERSION mismatch: expected={EXPECTED_PHYSICS_VERSION}, got={phys}")
    if str(V4_MASK_VERSION) != EXPECTED_MASK_VERSION:
        raise RuntimeError(f"FATAL V4_MASK_VERSION mismatch: expected={EXPECTED_MASK_VERSION}, got={V4_MASK_VERSION}")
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


def _parse_fork_line(log_path: Path) -> str:
    if not log_path.exists():
        return ""
    for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "[FORK-ARCHIVE]" in ln:
            return ln.strip()
    return ""


def _dir_pt_snapshot(d: Path) -> Dict[str, str]:
    if not d.exists():
        return {}
    return {p.name: sha256_file(p) for p in sorted(d.glob("*.pt"))}


# =============================================================================
# Stage 2: Isolated 8-Opponent Pools & Matched-Transition Horizon Arms
# =============================================================================

def _pool_spec_c3() -> List[Tuple[str, Path, bool]]:
    """Exact 8-opponent pool spec (zero baked_W!): (dst_filename, src_path, is_legacy)."""
    return [
        ("v4_macro_v1.pt", LEGACY_CKPTS["v4_macro_v1"], True),
        ("exp_macro.pt", LEGACY_CKPTS["exp_macro"], True),
        ("exp_g3.pt", LEGACY_CKPTS["exp_g3"], True),
        ("v4_psro_g3.pt", LEGACY_CKPTS["v4_psro_g3"], True),
        ("old_c2_e1_self_a.pt", PRIOR_V2026_4_CKPTS["post_e1_self_a"], False),
        ("prior_self_c2.pt", PRIOR_V2026_4_CKPTS["c2_a_lam095"], False),
        ("newest_c3_e1_self_a.pt", PRIOR_V2026_4_CKPTS["c2_post_e1_self_a"], False),
        ("newest_c3_e1_self_b.pt", PRIOR_V2026_4_CKPTS["c2_post_e1_self_b"], False),
    ]


def _prepare_isolated_c3_pool(cfg: Dict[str, Any]) -> Tuple[Path, List[Dict[str, Any]]]:
    pool_dir: Path = cfg["pool_dir"]
    other_dir: Path = cfg["other_pool_dir"]
    assert pool_dir.resolve() != other_dir.resolve(), "Pool dirs must be strictly isolated!"
    pool_dir.mkdir(parents=True, exist_ok=True)
    spec = _pool_spec_c3()
    expected_names = sorted(dst for dst, _, _ in spec)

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
    for forbidden in ("baked", "exp_g2", "exploiter_vs_r1"):
        for nm in actual:
            assert forbidden not in nm.lower(), f"Forbidden opponent {nm} found in {pool_dir}"
    newest_matches = [nm for nm in actual if nm.startswith("newest_c3_")]
    assert len(newest_matches) == 2, f"Expected 2 newest_c3_ entries in {pool_dir}, got {newest_matches}"
    _log(f"[POOL] Verified isolated 8-opponent pool at {pool_dir}: {actual}")
    return pool_dir, entries


def _build_c3_cmd(py: str, cfg: Dict[str, Any]) -> Tuple[List[str], Path, Path]:
    name = cfg["name"]
    save_dir = CKPT_ROOT / name
    log_file = LOG_ROOT / f"{name}.log"
    cmd = [
        py, "rl/train_spatial.py",
        "--init-ckpt", str(cfg["init_ckpt"]),
        "--league-allow-hash-mismatch",
        "--mode", "23",
        "--league-dir", str(cfg["pool_dir"]),
        "--league-frac", "0.5",
        "--num-envs", str(cfg["num_envs"]),
        "--rollout-steps", str(cfg["rollout_steps"]),
        "--updates", str(CYCLE3_UPDATES),
        "--no-async-ppo",
        "--ppo-epochs", "2",
        "--gamma", "1.0",
        "--gae-lambda", "0.99",
        "--shaping", "0.0",
        "--bc-kl-coef", "0.0",
        "--vf-loss", "bce",
        "--critic-arch", "separate_gru",
        "--sim2real",
        "--fork-archive", str(TRAIN_FORK_ARCHIVE),
        "--fork-prob", "0.25",
        "--fork-burnin", "12",
        "--lr", "8e-5",
        "--lr-end", "1.5e-5",
        "--lr-schedule", "cosine",
        "--critic-lr", "1e-4",
        "--target-kl", "0.02",
        "--ent-coef", "0.0015",
        "--ent-coef-end", "0.0003",
        "--spatial-ent-coef", "0.00005",
        "--spatial-ent-coef-end", "0.00001",
        "--type-explore-eps", "0.01",
        "--coarse-explore-eps", "0.0",
        "--cycle", "1",
        "--cycle-updates", "500",
        "--critic-warmup-updates", "15",
        "--eval-games", "0",
        "--pfsp-ema-alpha", "0.005",
        "--pfsp-newest-frac", "0.5",
        "--pfsp-newest-prefix", "newest_c3_",
        "--seed", str(cfg["seed"]),
        "--run-name", name,
        "--save-dir", str(save_dir),
        "--log-file", str(log_file),
    ]
    return cmd, save_dir / "spatial_latest.pt", log_file


def run_c3_main_arm(py: str, cfg: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    name = cfg["name"]
    stage = f"stage2_{name}"
    marker = _done_marker(stage)
    init_meta = _verify_ckpt(cfg["init_ckpt"], expect_legacy=False)
    train_arch_sha = sha256_file(TRAIN_FORK_ARCHIVE)
    spec = _pool_spec_c3()
    expected_pool_shas = {
        dst: _verify_ckpt(src, expect_legacy=is_leg)["sha256"] for dst, src, is_leg in spec
    }
    cmd, ckpt_path, log_file = _build_c3_cmd(py, cfg)

    if marker.exists() and not force:
        meta = json.loads(marker.read_text(encoding="utf-8"))
        if (
            ckpt_path.exists()
            and meta.get("init_ckpt_sha256") == init_meta["sha256"]
            and meta.get("train_fork_archive_sha256") == train_arch_sha
            and meta.get("pool_shas") == expected_pool_shas
            and meta.get("sim_hash") == EXPECTED_SIM_HASH_V2026_4
        ):
            cmeta = _verify_ckpt(ckpt_path, expect_legacy=False)
            if cmeta["update"] == CYCLE3_UPDATES and cmeta["sha256"] == meta.get("ckpt_sha256"):
                _log(
                    f"[SKIP] Stage `{stage}` already completed "
                    f"(N={meta.get('num_envs')}, T={meta.get('rollout_steps')}, L={meta.get('learners')}, "
                    f"transitions={meta.get('total_learner_transitions'):,})."
                )
                return meta

    pool_dir, pool_entries = _prepare_isolated_c3_pool(cfg)
    other_pool_before = _dir_pt_snapshot(cfg["other_pool_dir"])
    if log_file.exists():
        log_file.unlink()
    _log(
        f"[START] Stage `{stage}` ({cfg['arm_label']}, N={cfg['num_envs']}, T={cfg['rollout_steps']}, "
        f"lam=0.99, fork=0.25, burnin=12, seed={cfg['seed']}, pool={pool_dir})"
    )
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Stage `{stage}` failed with rc={proc.returncode} after {elapsed:.1f}s")

    cmeta = _verify_ckpt(ckpt_path, expect_legacy=False)
    if cmeta["update"] != CYCLE3_UPDATES:
        raise RuntimeError(f"Expected update={CYCLE3_UPDATES} in {ckpt_path}, got {cmeta['update']}")

    # Verify pool isolation & cycle snapshots
    c1_snap = pool_dir / "spatial_c1.pt"
    c2_snap = pool_dir / "spatial_c2.pt"
    c1_meta = _verify_ckpt(c1_snap, expect_legacy=False)
    c2_meta = _verify_ckpt(c2_snap, expect_legacy=False)
    if c1_meta["update"] != 500 or c2_meta["update"] != 1000:
        raise RuntimeError(f"Unexpected cycle snapshot updates in {pool_dir}: c1={c1_meta['update']} c2={c2_meta['update']}")
    other_pool_after = _dir_pt_snapshot(cfg["other_pool_dir"])
    if other_pool_after != other_pool_before:
        raise RuntimeError(f"ISOLATION VIOLATION: {cfg['other_pool_dir']} changed while running {name}!")

    learners = _parse_learners_from_log(log_file)
    if learners is None:
        raise RuntimeError(f"Could not parse exact learner count L from {log_file}")
    assert learners == cfg["expected_learners"], (
        f"Expected L={cfg['expected_learners']} for {name}, got L={learners}"
    )
    total_trans = CYCLE3_UPDATES * int(cfg["rollout_steps"]) * learners
    assert total_trans == 172_032_000, f"Expected exact 172,032,000 transitions, got {total_trans:,}"

    fork_line = _parse_fork_line(log_file)
    assert "[FORK-ARCHIVE]" in fork_line, f"Missing [FORK-ARCHIVE] log line in {log_file}!"
    final_pfsp = _parse_last_pfsp_stats(log_file)

    payload = {
        "stage": stage,
        "run_name": name,
        "arm_label": cfg["arm_label"],
        "gae_lambda": 0.99,
        "fork_archive": str(TRAIN_FORK_ARCHIVE).replace("\\", "/"),
        "train_fork_archive_sha256": train_arch_sha,
        "fork_prob": 0.25,
        "fork_burnin": 12,
        "fork_log_line": fork_line,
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
        "updates": CYCLE3_UPDATES,
        "num_envs": int(cfg["num_envs"]),
        "rollout_steps": int(cfg["rollout_steps"]),
        "learners": learners,
        "total_learner_transitions": total_trans,
        "ckpt_path": str(ckpt_path).replace("\\", "/"),
        "ckpt_sha256": cmeta["sha256"],
        "log_file": str(log_file).replace("\\", "/"),
        "final_pfsp_stats": final_pfsp,
    }
    _write_done_marker(stage, payload)
    _log(
        f"[DONE]  Stage `{stage}` in {elapsed/60.0:.2f} min | N={cfg['num_envs']} T={cfg['rollout_steps']} "
        f"L={learners} | transitions={total_trans:,} | {final_pfsp}"
    )
    return payload


# =============================================================================
# Stage 3: Post-Cycle-3 Fresh 650-Update Exploiters
# =============================================================================

def _prepare_isolated_target_dir(root: Path, target_name: str, src_path: Path) -> Path:
    tdir = root / target_name
    tdir.mkdir(parents=True, exist_ok=True)
    dst_name = f"target_{target_name}.pt"
    dst_path = tdir / dst_name
    for stray in tdir.glob("*.pt"):
        if stray.name != dst_name:
            stray.unlink()
    src_meta = _verify_ckpt(src_path, expect_legacy=False)
    if (not dst_path.exists()) or (sha256_file(dst_path) != src_meta["sha256"]):
        _copy_atomic(src_path, dst_path)
    dst_meta = _verify_ckpt(dst_path, expect_legacy=False)
    assert dst_meta["sha256"] == src_meta["sha256"]
    assert [p.name for p in tdir.glob("*.pt")] == [dst_name]
    _log(f"[TARGET] Verified isolated dir {tdir} ({dst_name}, sha={dst_meta['sha256'][:12]})")
    return tdir


def _build_exploiter_cmd(py: str, run_cfg: Dict[str, Any], target_dir: Path) -> Tuple[List[str], Path, Path]:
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
        "--eval-games", "0",
        "--updates", str(EXPLOITER_UPDATES),
        "--cycle-updates", "0",
        "--fork-prob", "0.0",
        "--seed", str(run_cfg["seed"]),
        "--run-name", name,
        "--save-dir", str(save_dir),
        "--log-file", str(log_file),
    ]
    return cmd, save_dir / "spatial_latest.pt", log_file


def run_exploiter_stage(py: str, run_cfg: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    name = run_cfg["name"]
    stage = f"stage3_{name}"
    marker = _done_marker(stage)
    target_dir = _prepare_isolated_target_dir(CKPT_ROOT / "stage3_targets", run_cfg["target"], run_cfg["target_ckpt"])
    init_meta = _verify_ckpt(run_cfg["init_ckpt"], expect_legacy=False)
    target_meta = _verify_ckpt(run_cfg["target_ckpt"], expect_legacy=False)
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
        f"[START] Stage `{stage}` (target={run_cfg['target']}, init={run_cfg['init_ckpt']}, seed={run_cfg['seed']})"
    )
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Stage `{stage}` failed with rc={proc.returncode} after {elapsed:.1f}s")

    cmeta = _verify_ckpt(ckpt_path, expect_legacy=False)
    if cmeta["update"] != EXPLOITER_UPDATES:
        raise RuntimeError(f"Expected update={EXPLOITER_UPDATES} in {ckpt_path}, got {cmeta['update']}")

    learners = _parse_learners_from_log(log_file) or EXP_NUM_ENVS
    total_trans = EXPLOITER_UPDATES * EXP_ROLLOUT_STEPS * learners

    payload = {
        "stage": stage,
        "run_name": name,
        "arm": run_cfg["arm"],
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
        "num_envs": EXP_NUM_ENVS,
        "rollout_steps": EXP_ROLLOUT_STEPS,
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
# Stage 4: Evaluation Engine (R1-Start + Held-Out Episode-Split Fork Eval)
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
    max_ticks: int = MAX_TICKS_R1,
    fork_snaps: Optional[List[Any]] = None,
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

    if fork_snaps is not None:
        assert len(fork_snaps) == B
        env.restore_groups_from_snapshots(fork_snaps, 1)
        env.extract_obs_spatial_into_bf16(obs0, tm0, None, obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids)
        start_rounds = np.array([int(s.round) for s in fork_snaps], dtype=np.int32)
    else:
        env.reset_spatial_into_bf16(obs0, tm0, None, obs_p1=obs1_c, type_mask_p1=tm1, map_ids=mids)
        start_rounds = np.ones((B,), dtype=np.int32)

    h0 = m_p0.init_hidden(B, device, dtype=amp_dtype)
    h1 = m_p1.init_hidden(B, device, dtype=amp_dtype)
    o1_full = torch.empty((B, V4_OBS_DIM), dtype=amp_dtype, device=device)
    seeds_i64 = torch.arange(seed_base, seed_base + B, dtype=torch.int64, device=device)

    finished = np.zeros(B, dtype=bool)
    outcomes_p0 = np.zeros(B, dtype=np.int32)
    scores_p0 = np.zeros(B, dtype=np.float64)
    term_rounds = start_rounds.copy()
    max_rounds = start_rounds.copy()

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
    init40_p0: Optional[torch.Tensor] = None
    init40_p1: Optional[torch.Tensor] = None

    max_steps = (max_ticks // FRAME_SKIP) + 16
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
        cur40_0 = (is_farm0 & (p1_tier0 >= 4.0)).sum(dim=1, dtype=torch.int32)
        if init40_p0 is None:
            init40_p0 = cur40_0.clone()
        max20_p0 = torch.where(active_g, torch.maximum(max20_p0, (is_farm0 & (p1_tier0 >= 2.0)).sum(dim=1, dtype=torch.int32)), max20_p0)
        max30_p0 = torch.where(active_g, torch.maximum(max30_p0, (is_farm0 & (p1_tier0 >= 3.0)).sum(dim=1, dtype=torch.int32)), max30_p0)
        max40_p0 = torch.where(active_g, torch.maximum(max40_p0, cur40_0), max40_p0)

        tw1 = o1_full[:, OWN_TOWERS_START:OWN_TOWERS_END].view(B, NUM_TOWER_SLOTS, TOWER_FEAT_DIM)
        is_farm1 = (tw1[..., 0] > 0.5) & (tw1[..., 2] > 0.5)
        p1_tier1 = torch.round(tw1[..., 6].float() * 4.0)
        cur40_1 = (is_farm1 & (p1_tier1 >= 4.0)).sum(dim=1, dtype=torch.int32)
        if init40_p1 is None:
            init40_p1 = cur40_1.clone()
        max20_p1 = torch.where(active_g, torch.maximum(max20_p1, (is_farm1 & (p1_tier1 >= 2.0)).sum(dim=1, dtype=torch.int32)), max20_p1)
        max30_p1 = torch.where(active_g, torch.maximum(max30_p1, (is_farm1 & (p1_tier1 >= 3.0)).sum(dim=1, dtype=torch.int32)), max30_p1)
        max40_p1 = torch.where(active_g, torch.maximum(max40_p1, cur40_1), max40_p1)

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
    g40_0 = np.maximum(0, m40_0 - (init40_p0.cpu().numpy() if init40_p0 is not None else 0))
    g40_1 = np.maximum(0, m40_1 - (init40_p1.cpu().numpy() if init40_p1 is not None else 0))

    def _pack(
        i: int, seat: int, score: float, outcome: str,
        acts_row: np.ndarray, steps: int, m20: int, m30: int, m40: int, g40: int
    ) -> Dict[str, Any]:
        tr = int(term_rounds[i])
        mr = int(max_rounds[i])
        sends_dict = {V4_ACTION_NAMES[k]: int(acts_row[k]) for k in SEND_INDICES if acts_row[k] > 0}
        return {
            "seed": int(seed_base + i),
            "seat": int(seat),
            "start_round": int(start_rounds[i]),
            "score": float(score),
            "outcome": outcome,
            "terminal_round": tr,
            "max_round": mr,
            "r18_plus": bool(mr >= 18),
            "r20_plus": bool(mr >= 20),
            "r22_plus": bool(mr >= 22),
            "r25_plus": bool(mr >= 25),
            "r30_plus": bool(mr >= 30),
            "steps": int(steps),
            "noop": int(acts_row[0]),
            "UpgFarmP1": int(acts_row[IDX_UPG_FARM_P1]),
            "Max20Plus": int(m20),
            "Max30Plus": int(m30),
            "Max40Plus": int(m40),
            "Gained40Plus": int(g40),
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
                             int(m20_0[i]), int(m30_0[i]), int(m40_0[i]), int(g40_0[i])))
        p1_recs.append(_pack(i, 1, 1.0 - float(scores_p0[i]), out1, p1_acts[i], int(p1_steps[i]),
                             int(m20_1[i]), int(m30_1[i]), int(m40_1[i]), int(g40_1[i])))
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
    max_ticks: int = MAX_TICKS_R1,
    fork_snaps: Optional[List[Any]] = None,
) -> List[Dict[str, Any]]:
    recs_s0, _ = _run_seat_batch(
        m_cand, k_cand, t_cand, sp_cand,
        m_opp, k_opp, t_opp, sp_opp,
        EVAL_SEED_BASE, EVAL_N_SEEDS, env, ctx,
        max_ticks=max_ticks, fork_snaps=fork_snaps,
    )
    _, recs_s1 = _run_seat_batch(
        m_opp, k_opp, t_opp, sp_opp,
        m_cand, k_cand, t_cand, sp_cand,
        EVAL_SEED_BASE, EVAL_N_SEEDS, env, ctx,
        max_ticks=max_ticks, fork_snaps=fork_snaps,
    )
    return recs_s0 + recs_s1


def _select_stratified_eval_fork_snaps(
    eval_archive_path: Path, n_total: int = EVAL_N_SEEDS, seed: int = EVAL_SEED_BASE
) -> Tuple[List[Any], Dict[str, Any]]:
    """
    Loads `offside_v2026_4_r16_28_eval.btdbarch` via `load_fork_archive` and selects exact
    `n_total` (200) base (non-swapped) snapshots stratified evenly across `R16-18`, `R19-21`,
    `R22-24`, `R25-28` (50 each). Playing each selected snapshot from BOTH seats yields 400
    exact mirrored games with 0.000000 seat skew and paired-by-snapshot bootstrap CIs.
    """
    snaps, hdr = load_fork_archive(eval_archive_path, expected_sim_hash=EXPECTED_SIM_HASH_V2026_4)
    metas = hdr["records_meta"]
    strata_defs = ((16, 18, "R16-18"), (19, 21, "R19-21"), (22, 24, "R22-24"), (25, 28, "R25-28"))

    by_s: Dict[str, List[int]] = {nm: [] for (_, _, nm) in strata_defs}
    for idx, m in enumerate(metas):
        if bool(m.get("swapped_twin", False)):
            continue
        r = int(m["round"])
        for lo, hi, nm in strata_defs:
            if lo <= r <= hi:
                by_s[nm].append(idx)
                break

    per_s = n_total // len(strata_defs)
    rng = np.random.default_rng(seed)
    chosen_indices: List[int] = []
    chosen_strata: Dict[str, int] = {}
    chosen_ep_ids: set = set()
    for (_, _, nm) in strata_defs:
        pool = by_s[nm]
        assert len(pool) >= per_s, f"Eval archive stratum {nm} has only {len(pool)} base snaps, need {per_s}"
        sel = sorted(rng.choice(pool, size=per_s, replace=False).tolist())
        chosen_indices.extend(sel)
        chosen_strata[nm] = len(sel)
        for idx in sel:
            chosen_ep_ids.add(str(metas[idx]["source_episode_id"]))

    assert len(chosen_indices) == n_total
    chosen_snaps = [snaps[i] for i in chosen_indices]
    info = {
        "eval_archive": str(eval_archive_path).replace("\\", "/"),
        "eval_archive_sha256": sha256_file(eval_archive_path),
        "archive_total_records": len(snaps),
        "selected_base_snaps": len(chosen_snaps),
        "mirrored_games_per_cell": len(chosen_snaps) * 2,
        "selected_strata": chosen_strata,
        "selected_unique_episodes": len(chosen_ep_ids),
    }
    return chosen_snaps, info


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
        [k, round(v / max(len(win_recs), 1), 2)] for k, v in send_totals_win.most_common(8)
    ] if win_recs else []
    top_sends_per_game = [
        [k, round(v / max(n, 1), 2)] for k, v in send_totals_all.most_common(8)
    ] if recs else []

    def _mean(k: str) -> float:
        return round(float(np.mean([r[k] for r in recs])), 2) if recs else 0.0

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
        "r30_plus_pct": round(100.0 * sum(1 for r in recs if r.get("r30_plus", False)) / max(n, 1), 2),
        "top_sends_per_win": top_sends_per_win,
        "top_sends_per_game": top_sends_per_game,
        "send_grouped_zebras_per_g": _mean("SendGroupedZebras"),
        "send_grouped_zebras_wins_pct": round(100.0 * gz_wins / max(len(win_recs), 1), 2) if win_recs else 0.0,
        "send_grouped_rainbows_per_g": _mean("SendGroupedRainbows"),
        "send_grouped_rainbows_wins_pct": round(100.0 * gr_wins / max(len(win_recs), 1), 2) if win_recs else 0.0,
        "upg_farm_p1_per_g": _mean("UpgFarmP1"),
        "max_20_plus_per_g": _mean("Max20Plus"),
        "max_30_plus_per_g": _mean("Max30Plus"),
        "max_40_plus_per_g": _mean("Max40Plus"),
        "gained_40_plus_per_g": _mean("Gained40Plus"),
        "brf_42_games_pct": round(100.0 * sum(1 for r in recs if r["Max40Plus"] > 0) / max(n, 1), 2),
        "gained_brf_42_games_pct": round(100.0 * sum(1 for r in recs if r["Gained40Plus"] > 0) / max(n, 1), 2),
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
    stage2_metas: Dict[str, Dict[str, Any]],
    stage3_metas: Dict[str, Dict[str, Any]],
    force: bool = False,
) -> Dict[str, Any]:
    cache_path = LOG_ROOT / "cells_cache.jsonl"
    games_jsonl = LOG_ROOT / "games.jsonl"
    sc_json = LOG_ROOT / "scorecard.json"
    sc_md = LOG_ROOT / "scorecard.md"

    eval_fork_snaps, eval_fork_info = _select_stratified_eval_fork_snaps(EVAL_FORK_ARCHIVE)
    _log(
        f"[EVAL] Loaded {eval_fork_info['selected_base_snaps']} stratified held-out eval base snaps "
        f"(strata={eval_fork_info['selected_strata']}, unique_eps={eval_fork_info['selected_unique_episodes']})"
    )

    model_registry: Dict[str, Tuple[Path, bool]] = {k: (p, True) for k, p in LEGACY_CKPTS.items()}
    for k, p in PRIOR_V2026_4_CKPTS.items():
        model_registry[k] = (p, False)
    for cfg in STAGE2_ARMS:
        model_registry[cfg["name"]] = (CKPT_ROOT / cfg["name"] / "spatial_latest.pt", False)
    for cfg in STAGE3_EXPLOITERS:
        model_registry[cfg["name"]] = (CKPT_ROOT / cfg["name"] / "spatial_latest.pt", False)

    ckpt_meta_cache: Dict[str, Dict[str, Any]] = {}
    for mname, (mpath, is_leg) in model_registry.items():
        ckpt_meta_cache[mname] = _verify_ckpt(mpath, expect_legacy=is_leg)

    # Job tuple: (cell_key, group, is_fork, cand_name, t_cand, sp_cand, opp_name, t_opp, sp_opp)
    jobs: List[Tuple[str, str, bool, str, float, str, str, float, str]] = []

    # 1. G1: Post-Cycle-3 fresh exploiters (4 cells, R1-start)
    for cfg in STAGE3_EXPLOITERS:
        jobs.append((
            f"g1_exp|{cfg['name']}|{cfg['target']}",
            "g1_post_exploiter", False,
            cfg["name"], 1.0, "stochastic",
            cfg["target"], 1.0, "stochastic",
        ))

    # 2. Matched-seed baseline refs on 99701..99900 (4 cells, R1-start)
    for base_name in ("lam095_s302", "c2_a_lam095"):
        for opp in ("v4_macro_v1", "v4_psro_g3"):
            jobs.append((
                f"base_ref|{base_name}|{opp}",
                "baseline_ref", False,
                base_name, 1.0, "stochastic",
                opp, 1.0, "stochastic",
            ))

    # 3. G2 + G4 + G5 Native R1-start T=1.0/stoch for H1 & H2 (20 cells)
    for cfg in STAGE2_ARMS:
        cname = cfg["name"]
        for opp in POOL8_OPP_NAMES:
            jobs.append((
                f"c3_native|{cname}|{opp}",
                "c3_native_pool8", False,
                cname, 1.0, "stochastic",
                opp, 1.0, "stochastic",
            ))
        jobs.append((
            f"c3_native|{cname}|baked_W",
            "c3_native_canary", False,
            cname, 1.0, "stochastic",
            "baked_W", 1.0, "stochastic",
        ))
        jobs.append((
            f"c3_native|{cname}|{cname}",
            "c3_selfplay", False,
            cname, 1.0, "stochastic",
            cname, 1.0, "stochastic",
        ))

    # 4. Cross-arm R1-start H2H: H2 (T=256) vs H1 (T=128) (1 cell)
    jobs.append((
        "c3_h2h_r1|c3_t256_fork25|c3_t128_fork25",
        "c3_h2h_r1", False,
        "c3_t256_fork25", 1.0, "stochastic",
        "c3_t128_fork25", 1.0, "stochastic",
    ))

    # 5. G3 Decoding Sweep {0.5/g, 0.5/s, 0.75/s} vs legacy trio + c2_a_lam095 (24 cells)
    g3_opps = LEGACY_TRIO + ["c2_a_lam095"]
    for cfg in STAGE2_ARMS:
        cname = cfg["name"]
        for opp in g3_opps:
            for t_c, sp_c in DECODING_SWEEP:
                dk = dec_key(t_c, sp_c)
                jobs.append((
                    f"g3_dec|{cname}|{dk}|{opp}",
                    "g3_decoding", False,
                    cname, t_c, sp_c,
                    opp, 1.0, "stochastic",
                ))

    # 6. Step 2c Held-Out Episode-Split Fork Gate (>= 60%) + Cross-arm Fork H2H (5 fork cells!)
    for cfg in STAGE2_ARMS:
        cname = cfg["name"]
        for opp in ("c2_a_lam095", "v4_macro_v1"):
            jobs.append((
                f"fork_eval|{cname}|{opp}",
                "heldout_fork_eval", True,
                cname, 1.0, "stochastic",
                opp, 1.0, "stochastic",
            ))
    jobs.append((
        "fork_h2h|c3_t256_fork25|c3_t128_fork25",
        "heldout_fork_h2h", True,
        "c3_t256_fork25", 1.0, "stochastic",
        "c3_t128_fork25", 1.0, "stochastic",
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

    eval_arch_sha_short = eval_fork_info["eval_archive_sha256"][:16]
    job_cache_ids: Dict[str, str] = {}
    missing: List[Tuple[Tuple[str, str, bool, str, float, str, str, float, str], str]] = []
    for j in jobs:
        cell_key, grp, is_fork, cname, t_c, sp_c, oname, t_o, sp_o = j
        c_sha = ckpt_meta_cache[cname]["sha256"][:16]
        o_sha = ckpt_meta_cache[oname]["sha256"][:16]
        fork_tag = f"fork:{eval_arch_sha_short}" if is_fork else "r1"
        cid = (
            f"{cell_key}|{fork_tag}|{c_sha}|{o_sha}|{dec_key(t_c, sp_c)}|{dec_key(t_o, sp_o)}|"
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

        env_r1 = btdb_env.VecOffsideEnv(
            DATA_DIR, EVAL_N_SEEDS, FRAME_SKIP, MAX_TICKS_R1, 0, 0.0, False, [MAP_PATH], 0, True, False,
            int(EVAL_SEED_BASE) & 0xFFFFFFFFFFFFFFFF,
        )
        env_fork = btdb_env.VecOffsideEnv(
            DATA_DIR, EVAL_N_SEEDS, FRAME_SKIP, MAX_TICKS_FORK, 0, 0.0, False, [MAP_PATH], 0, True, False,
            int(EVAL_SEED_BASE) & 0xFFFFFFFFFFFFFFFF,
        )
        sp_table = torch.from_numpy(env_r1.map_spatial_table()).to(device, dtype=amp_dtype)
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
                str(mpath), device,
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
            cell_key, grp, is_fork, cname, t_c, sp_c, oname, t_o, sp_o = j
            tc = time.perf_counter()
            m_c, k_c = _get_model(cname)
            m_o, k_o = _get_model(oname)
            recs = _run_mirrored_cell(
                m_c, k_c, t_c, sp_c, m_o, k_o, t_o, sp_o,
                env_fork if is_fork else env_r1,
                ctx,
                max_ticks=MAX_TICKS_FORK if is_fork else MAX_TICKS_R1,
                fork_snaps=eval_fork_snaps if is_fork else None,
            )
            cached[cid] = recs
            with open(cache_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"cache_id": cid, "cell_key": cell_key, "records": recs}) + "\n")
                fh.flush()
            summ = _summarize_cell(recs, boot_seed=20269000 + idx_m)
            _log(
                f"[EVAL {idx_m}/{len(missing)}] {cell_key}: {summ['wdl']} "
                f"score={summ['score_pct']:.2f}% [{summ['ci95_lo_pct']:.2f}%, {summ['ci95_hi_pct']:.2f}%] "
                f"avgR={summ['avg_round']:.2f} R20+={summ['r20_plus_pct']:.1f}% R25+={summ['r25_plus_pct']:.1f}% "
                f"UpgF={summ['upg_farm_p1_per_g']:.2f} SMFC={summ['smfc_per_g']:.2f} GZ={summ['gz_per_g']:.2f} "
                f"({time.perf_counter()-tc:.1f}s)"
            )

    # Write flat per-game JSONL
    tmp_jsonl = games_jsonl.with_suffix(".jsonl.tmp")
    with open(tmp_jsonl, "w", encoding="utf-8") as fh:
        for j in jobs:
            cell_key, grp, is_fork, cname, t_c, sp_c, oname, t_o, sp_o = j
            cid = job_cache_ids[cell_key]
            for r in cached[cid]:
                out_r = {
                    "cell_key": cell_key,
                    "group": grp,
                    "is_fork_eval": bool(is_fork),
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

    boot_counter = 20270000

    def _next_seed() -> int:
        nonlocal boot_counter
        boot_counter += 1
        return boot_counter

    # Summarize G1 post-C3 exploiters
    g1_cells: Dict[str, Any] = {}
    for cfg in STAGE3_EXPLOITERS:
        g1_cells[cfg["name"]] = _summarize_cell(_recs(f"g1_exp|{cfg['name']}|{cfg['target']}"), _next_seed())

    # Summarize baseline refs
    baseline_refs: Dict[str, Dict[str, Any]] = {}
    for base_name in ("lam095_s302", "c2_a_lam095"):
        baseline_refs[base_name] = {}
        for opp in ("v4_macro_v1", "v4_psro_g3"):
            baseline_refs[base_name][opp] = _summarize_cell(_recs(f"base_ref|{base_name}|{opp}"), _next_seed())

    c3_native: Dict[str, Dict[str, Any]] = {}
    c3_g3_cells: Dict[str, Dict[str, Dict[str, Any]]] = {}
    fork_eval_cells: Dict[str, Dict[str, Any]] = {}
    gates_by_arm: Dict[str, Dict[str, Any]] = {}

    h2h_r1_t256_vs_t128 = _summarize_cell(_recs("c3_h2h_r1|c3_t256_fork25|c3_t128_fork25"), _next_seed())
    h2h_fork_t256_vs_t128 = _summarize_cell(_recs("fork_h2h|c3_t256_fork25|c3_t128_fork25"), _next_seed())

    for cfg in STAGE2_ARMS:
        cname = cfg["name"]
        tag = "t128" if "t128" in cname else "t256"

        c3_native[cname] = {}
        for opp in POOL8_OPP_NAMES + ["baked_W", cname]:
            c3_native[cname][opp] = _summarize_cell(_recs(f"c3_native|{cname}|{opp}"), _next_seed())

        fork_eval_cells[cname] = {}
        for opp in ("c2_a_lam095", "v4_macro_v1"):
            fork_eval_cells[cname][opp] = _summarize_cell(_recs(f"fork_eval|{cname}|{opp}"), _next_seed())

        # --- Gate G1 ---
        e1_name = f"c3_post_e1_self_{tag}"
        e2_name = f"c3_post_e2_cross_{tag}"
        c_e1 = g1_cells[e1_name]
        c_e2 = g1_cells[e2_name]
        e1_ok = (c_e1["score_pct"] <= 75.0) or ((c_e1["med_win_round"] or 0.0) >= 18.0)
        e2_ok = (c_e2["score_pct"] <= 75.0) or ((c_e2["med_win_round"] or 0.0) >= 18.0)
        worst_e_name, worst_e_c = (e1_name, c_e1) if c_e1["score_pct"] >= c_e2["score_pct"] else (e2_name, c_e2)
        g1_pass = bool(e1_ok and e2_ok)
        g1_block = {
            "pass": g1_pass,
            "e1_name": e1_name,
            "e1_score_pct": c_e1["score_pct"],
            "e1_ci95_pct": [c_e1["ci95_lo_pct"], c_e1["ci95_hi_pct"]],
            "e1_wdl": c_e1["wdl"],
            "e1_med_win_round": c_e1["med_win_round"],
            "e1_pass": e1_ok,
            "e2_name": e2_name,
            "e2_score_pct": c_e2["score_pct"],
            "e2_ci95_pct": [c_e2["ci95_lo_pct"], c_e2["ci95_hi_pct"]],
            "e2_wdl": c_e2["wdl"],
            "e2_med_win_round": c_e2["med_win_round"],
            "e2_pass": e2_ok,
            "worst_exploiter": worst_e_name,
            "worst_score_pct": worst_e_c["score_pct"],
            "worst_med_win_round": worst_e_c["med_win_round"],
        }

        # --- Gate G2 ---
        mean_trio = bootstrap_mean_across_opps(
            [_recs(f"c3_native|{cname}|{opp}") for opp in LEGACY_TRIO],
            n_resamples=BOOT_RESAMPLES, boot_seed=_next_seed(),
        )
        mean_pool8 = bootstrap_mean_across_opps(
            [_recs(f"c3_native|{cname}|{opp}") for opp in POOL8_OPP_NAMES],
            n_resamples=BOOT_RESAMPLES, boot_seed=_next_seed(),
        )
        min_pool8_opp = min(POOL8_OPP_NAMES, key=lambda o: c3_native[cname][o]["score_pct"])
        min_pool8_val = c3_native[cname][min_pool8_opp]["score_pct"]

        diff_p0_macro = bootstrap_diff_ci(
            _recs(f"c3_native|{cname}|v4_macro_v1"), _recs("base_ref|lam095_s302|v4_macro_v1"),
            n_resamples=BOOT_RESAMPLES, boot_seed=_next_seed(),
        )
        diff_p0_psro = bootstrap_diff_ci(
            _recs(f"c3_native|{cname}|v4_psro_g3"), _recs("base_ref|lam095_s302|v4_psro_g3"),
            n_resamples=BOOT_RESAMPLES, boot_seed=_next_seed(),
        )
        diff_c2_macro = bootstrap_diff_ci(
            _recs(f"c3_native|{cname}|v4_macro_v1"), _recs("base_ref|c2_a_lam095|v4_macro_v1"),
            n_resamples=BOOT_RESAMPLES, boot_seed=_next_seed(),
        )
        diff_c2_psro = bootstrap_diff_ci(
            _recs(f"c3_native|{cname}|v4_psro_g3"), _recs("base_ref|c2_a_lam095|v4_psro_g3"),
            n_resamples=BOOT_RESAMPLES, boot_seed=_next_seed(),
        )

        g2_trio_ok = mean_trio["mean_pct"] >= 55.0
        g2_min8_ok = min_pool8_val >= 45.0
        g2_p0_ok = (diff_p0_macro["mean_diff_pp"] >= -5.0) and (diff_p0_psro["mean_diff_pp"] >= -5.0)
        g2_c2_no_reg = (diff_c2_macro["mean_diff_pp"] >= -5.0) and (diff_c2_psro["mean_diff_pp"] >= -5.0)
        g2_pass = bool(g2_trio_ok and g2_min8_ok and g2_p0_ok)
        g2_block = {
            "pass": g2_pass,
            "mean_vs_legacy_trio": mean_trio,
            "mean_vs_pool8": mean_pool8,
            "trio_ge_55": g2_trio_ok,
            "min_pool8_opp": min_pool8_opp,
            "min_pool8_score_pct": min_pool8_val,
            "min_pool8_ge_45": g2_min8_ok,
            "vs_prior_c2_h2h_score_pct": c3_native[cname]["c2_a_lam095"]["score_pct"],
            "vs_prior_c2_h2h_wdl": c3_native[cname]["c2_a_lam095"]["wdl"],
            "delta_vs_phase0_v4_macro_v1": diff_p0_macro,
            "delta_vs_phase0_v4_psro_g3": diff_p0_psro,
            "delta_vs_c2_v4_macro_v1": diff_c2_macro,
            "delta_vs_c2_v4_psro_g3": diff_c2_psro,
            "no_gt_5pp_drop_phase0": g2_p0_ok,
            "no_gt_5pp_drop_c2": g2_c2_no_reg,
        }

        # --- Gate G3 ---
        c3_g3_cells[cname] = {}
        per_opp_g3: Dict[str, Any] = {}
        for opp in g3_opps:
            native_recs = _recs(f"c3_native|{cname}|{opp}")
            native_c = c3_native[cname][opp]
            c3_g3_cells[cname][opp] = {"t1.0/stoch": native_c}
            diffs_by_dec: Dict[str, Any] = {}
            best_dec = "t1.0/stoch"
            best_gap_pp = 0.0
            max_signed_pp = -999.0
            worst_drop_pp = 999.0
            for t_c, sp_c in DECODING_SWEEP:
                dk = dec_key(t_c, sp_c)
                d_recs = _recs(f"g3_dec|{cname}|{dk}|{opp}")
                d_summ = _summarize_cell(d_recs, _next_seed())
                c3_g3_cells[cname][opp][dk] = d_summ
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

        # --- Gate G4 ---
        c_prior = c3_native[cname]["c2_a_lam095"]
        c_canary = c3_native[cname]["baked_W"]
        c_sp = c3_native[cname][cname]
        g4_r20_ok = c_prior["r20_plus_pct"] >= 25.0
        g4_r22_ok = c_prior["r22_plus_pct"] > 5.0
        g4_farm_ok = (c_prior["upg_farm_p1_per_g"] >= 1.0) or (c_prior["max_20_plus_per_g"] >= 0.5)
        g4_pass = bool(g4_r20_ok and g4_r22_ok and g4_farm_ok)
        g4_block = {
            "pass": g4_pass,
            "vs_prior_c2": {
                "opp": "c2_a_lam095",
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

        # --- Gate G5 ---
        draw_cells: Dict[str, float] = {}
        for opp in POOL8_OPP_NAMES + ["baked_W", cname]:
            draw_cells[f"r1_vs_{opp}"] = c3_native[cname][opp]["draw_pct"]
        draw_cells["r1_vs_other_arm"] = h2h_r1_t256_vs_t128["draw_pct"]
        draw_cells[f"r1_vs_{e1_name}"] = c_e1["draw_pct"]
        draw_cells[f"r1_vs_{e2_name}"] = c_e2["draw_pct"]
        draw_cells["fork_vs_c2_a_lam095"] = fork_eval_cells[cname]["c2_a_lam095"]["draw_pct"]
        draw_cells["fork_vs_v4_macro_v1"] = fork_eval_cells[cname]["v4_macro_v1"]["draw_pct"]
        draw_cells["fork_vs_other_arm"] = h2h_fork_t256_vs_t128["draw_pct"]
        max_draw_cell = max(draw_cells, key=lambda k: draw_cells[k])
        max_draw_pct = draw_cells[max_draw_cell]

        pool8_flat = [r for opp in POOL8_OPP_NAMES for r in _recs(f"c3_native|{cname}|{opp}")]
        all_nat_flat = [r for opp in (POOL8_OPP_NAMES + ["baked_W", cname]) for r in _recs(f"c3_native|{cname}|{opp}")]
        ace_pool8 = round(float(np.mean([r["CycleAcePath"] for r in pool8_flat])), 2)
        ace_all = round(float(np.mean([r["CycleAcePath"] for r in all_nat_flat])), 2)
        upg_pool8 = round(float(np.mean([r["UpgFarmP1"] for r in pool8_flat])), 2)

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
        }

        # --- Step 2c Held-Out Fork Gate (>= 60%) ---
        fk_c2 = fork_eval_cells[cname]["c2_a_lam095"]
        fk_mac = fork_eval_cells[cname]["v4_macro_v1"]
        step2c_pass = bool((fk_c2["score_pct"] >= 60.0) and (fk_mac["score_pct"] >= 60.0))
        step2c_block = {
            "pass": step2c_pass,
            "vs_c2_a_lam095_ge_60": bool(fk_c2["score_pct"] >= 60.0),
            "vs_v4_macro_v1_ge_60": bool(fk_mac["score_pct"] >= 60.0),
            "vs_c2_a_lam095": fk_c2,
            "vs_v4_macro_v1": fk_mac,
        }

        gates_by_arm[cname] = {
            "G1": g1_block,
            "G2": g2_block,
            "G3": g3_block,
            "G4": g4_block,
            "G5": g5_block,
            "Step2c_Fork": step2c_block,
            "all_g1_g5_pass": bool(g1_pass and g2_pass and g3_pass and g4_pass and g5_pass),
            "all_pass_with_fork": bool(g1_pass and g2_pass and g3_pass and g4_pass and g5_pass and step2c_pass),
        }

    # Horizon Comparison (T=256 minus T=128 paired-by-seed bootstrap CIs)
    horizon_comparison = {
        "r1_h2h_t256_vs_t128": h2h_r1_t256_vs_t128,
        "fork_h2h_t256_vs_t128": h2h_fork_t256_vs_t128,
        "paired_delta_t256_minus_t128": {
            "r1_vs_c2_a_lam095": bootstrap_diff_ci(
                _recs("c3_native|c3_t256_fork25|c2_a_lam095"),
                _recs("c3_native|c3_t128_fork25|c2_a_lam095"),
                n_resamples=BOOT_RESAMPLES, boot_seed=_next_seed(),
            ),
            "r1_vs_v4_macro_v1": bootstrap_diff_ci(
                _recs("c3_native|c3_t256_fork25|v4_macro_v1"),
                _recs("c3_native|c3_t128_fork25|v4_macro_v1"),
                n_resamples=BOOT_RESAMPLES, boot_seed=_next_seed(),
            ),
            "r1_vs_baked_W": bootstrap_diff_ci(
                _recs("c3_native|c3_t256_fork25|baked_W"),
                _recs("c3_native|c3_t128_fork25|baked_W"),
                n_resamples=BOOT_RESAMPLES, boot_seed=_next_seed(),
            ),
            "fork_vs_c2_a_lam095": bootstrap_diff_ci(
                _recs("fork_eval|c3_t256_fork25|c2_a_lam095"),
                _recs("fork_eval|c3_t128_fork25|c2_a_lam095"),
                n_resamples=BOOT_RESAMPLES, boot_seed=_next_seed(),
            ),
            "fork_vs_v4_macro_v1": bootstrap_diff_ci(
                _recs("fork_eval|c3_t256_fork25|v4_macro_v1"),
                _recs("fork_eval|c3_t128_fork25|v4_macro_v1"),
                n_resamples=BOOT_RESAMPLES, boot_seed=_next_seed(),
            ),
        },
    }

    # =========================================================================
    # Explicit Phase 3 V5 Pivot Gate Verdict (docs/research_audit_r5_pure_rl_plan.md)
    # Now 3 V4 cycles completed on v2026.4 WITH neural-only episode-split forks!
    # =========================================================================
    v5_per_arm: Dict[str, Any] = {}
    for cfg in STAGE2_ARMS:
        cname = cfg["name"]
        g = gates_by_arm[cname]
        worst_sc = g["G1"]["worst_score_pct"]
        worst_med = g["G1"]["worst_med_win_round"]
        v5_a_exploit = bool((worst_sc > 75.0) and ((worst_med or 0.0) <= 13.0))
        v5_b_dec_gap = bool(g["G3"]["max_per_opp_gap_pp"] > 10.0)
        v5_c_lategame_stuck = bool(
            (g["G5"]["upg_farm_p1_pooled_pool8_per_g"] < 0.2)
            and (g["G4"]["vs_selfplay"]["r20_plus_pct"] < 5.0)
            and (g["G4"]["vs_prior_c2"]["r20_plus_pct"] < 5.0)
        )
        v5_per_arm[cname] = {
            "all_g1_g5_pass": g["all_g1_g5_pass"],
            "step2c_fork_pass": g["Step2c_Fork"]["pass"],
            "v5_a_worst_exp_gt_75_and_med_le_r13": v5_a_exploit,
            "worst_exploiter_score_pct": worst_sc,
            "worst_exploiter_med_win_round": worst_med,
            "v5_b_ppo_vs_ppo_dec_gap_gt_10pp": v5_b_dec_gap,
            "max_ppo_vs_ppo_dec_gap_pp": g["G3"]["max_per_opp_gap_pp"],
            "v5_c_lategame_farming_stuck": v5_c_lategame_stuck,
            "upg_farm_p1_pool8_per_g": g["G5"]["upg_farm_p1_pooled_pool8_per_g"],
            "selfplay_r20_plus_pct": g["G4"]["vs_selfplay"]["r20_plus_pct"],
            "prior_r20_plus_pct": g["G4"]["vs_prior_c2"]["r20_plus_pct"],
        }

    any_arm_passed_g1_g5 = any(v["all_g1_g5_pass"] for v in v5_per_arm.values())
    both_arms_hit_v5_a = all(v["v5_a_worst_exp_gt_75_and_med_le_r13"] for v in v5_per_arm.values())
    any_arm_hit_v5_b = any(v["v5_b_ppo_vs_ppo_dec_gap_gt_10pp"] for v in v5_per_arm.values())
    both_arms_hit_v5_c = all(v["v5_c_lategame_farming_stuck"] for v in v5_per_arm.values())
    v5_triggered = bool((not any_arm_passed_g1_g5) and (both_arms_hit_v5_a or any_arm_hit_v5_b or both_arms_hit_v5_c))

    if any_arm_passed_g1_g5:
        verdict_code = "STAY_V4_PASSED_G1_G5"
        verdict_text = "Cycle 3 PASSED G1-G5 on V4 with neural-only forks; continue V4 scaling."
    elif v5_triggered:
        verdict_code = "TRIGGER_PHASE3_V5_PIVOT"
        reasons = []
        if both_arms_hit_v5_a:
            reasons.append("V5-A (worst fresh exploiter > 75% with median win <= R13 on both arms)")
        if any_arm_hit_v5_b:
            reasons.append("V5-B (PPO-vs-PPO decoding gap > 10 pp)")
        if both_arms_hit_v5_c:
            reasons.append("V5-C (R1-start UpgFarmP1 < 0.2/g and R20+ < 5% still stuck on both arms even with 25% R16-R28 forks and T=256 horizon)")
        verdict_text = (
            "FORMALLY TRIGGERED Phase 3 (V5 Semi-MDP + Search Pivot) after 3 V4 cycles on v2026.4 "
            "including episode-split neural-only R16-R28 forks + matched-transition T=256 horizon test. "
            "Triggered criteria: " + "; ".join(reasons) + ". "
            "Required before launching V5: fix the 3 Rust bugs in crates/btdb-py/src/lib.rs "
            "(step_mixed_v4_v5_into_bf16, step_slot_v5, build_awake_packed_gru_plan_into) and resolve "
            "rl/train_v5.py rollout_steps wait cutoff."
        )
    else:
        verdict_code = "INCONCLUSIVE_CONTINUE_V4_DIAGNOSTICS"
        verdict_text = "Did not pass all G1-G5, and strict V5 pivot conditions were not jointly met; inspect per-gate breakdown."

    phase3_v5_verdict = {
        "cycles_completed_v2026_4": 3,
        "forks_tested_in_v4": True,
        "forks_prerequisite_met": True,
        "any_arm_passed_g1_g5": any_arm_passed_g1_g5,
        "both_arms_hit_v5_a_exploit_le_r13": both_arms_hit_v5_a,
        "any_arm_hit_v5_b_dec_gap_gt_10pp": any_arm_hit_v5_b,
        "both_arms_hit_v5_c_lategame_stuck": both_arms_hit_v5_c,
        "strict_v5_pivot_fired": v5_triggered,
        "verdict_code": verdict_code,
        "verdict_text": verdict_text,
        "per_arm": v5_per_arm,
    }

    arch_manifest_data = json.loads(ARCHIVE_MANIFEST.read_text(encoding="utf-8")) if ARCHIVE_MANIFEST.exists() else {}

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
            "eval_fork_selection": eval_fork_info,
            "checkpoints": ckpt_meta_cache,
        },
        "stage1_archive_manifest_summary": {
            "anti_leakage_assertions": arch_manifest_data.get("anti_leakage_assertions", {}),
            "fork_guard_verification": arch_manifest_data.get("fork_guard_verification", {}),
            "train_records": arch_manifest_data.get("train_archive", {}).get("num_records"),
            "eval_records": arch_manifest_data.get("eval_archive", {}).get("num_records"),
            "train_strata": arch_manifest_data.get("train_archive", {}).get("strata"),
            "eval_strata": arch_manifest_data.get("eval_archive", {}).get("strata"),
        },
        "stage2_training": stage2_metas,
        "stage3_training": stage3_metas,
        "g1_post_exploiter_eval": g1_cells,
        "matched_seed_baseline_refs": baseline_refs,
        "c3_native_eval": c3_native,
        "g3_decoding_eval": c3_g3_cells,
        "heldout_fork_eval": fork_eval_cells,
        "horizon_comparison": horizon_comparison,
        "gates": gates_by_arm,
        "phase3_v5_verdict": phase3_v5_verdict,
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
# Markdown Scorecard Generator (Written Directly from Python)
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
    v5 = sc["phase3_v5_verdict"]
    fk_sel = prov["eval_fork_selection"]
    lines: List[str] = [
        "# Phase 2 Cycle 3: Episode-Split Neural-Only Forks (`v2026.4-parity`) + Matched-Transition Horizon Test (`T=128` vs `T=256`)",
        "",
        f"- **Generated (UTC):** `{prov['timestamp_utc']}`",
        f"- **Git Rev:** `{prov['git_rev']}`",
        f"- **Verified `sim_hash`:** `{prov['sim_hash']}` (`{prov['sim_physics_version']}`)",
        f"- **V4 Mask Version:** `{prov['v4_mask_version']}`",
        f"- **R1-Start Eval Protocol:** `{prov['eval_n_seeds']}` fresh unused matched seeds (`{EVAL_SEED_BASE}..{EVAL_SEED_BASE + EVAL_N_SEEDS - 1}`) x `2` seats = `{prov['games_per_cell']}` mirrored games/cell | native `T=1.0/stoch` | `sim2real=True` | stateless per-env RNG | paired-by-seed bootstrap 95% CIs (`{BOOT_RESAMPLES}` resamples).",
        f"- **Held-Out Fork Eval Protocol:** `{fk_sel['selected_base_snaps']}` stratified base snapshots (`{fk_sel['selected_strata']}`, `{fk_sel['selected_unique_episodes']}` held-out episodes from `{fk_sel['eval_archive']}`) x `2` seats = `{fk_sel['mirrored_games_per_cell']}` mirrored games/cell.",
        f"- **Per-Game JSONL:** `{prov['games_jsonl']}`",
        "",
        "## 0. Gate Verdict Summary (`G1-G5` + Step 2c Held-Out Fork Gate + Phase 3 V5 Pivot Verdict)",
        "",
        f"> **Phase 3 V5 Pivot Verdict (`{v5['verdict_code']}`):** {v5['verdict_text']}",
        "",
        "| Arm | G1 (Exploitability) | G2 (Pool Strength) | G3 (Decoding Gap) | G4 (R1 Late-Game/Farm) | G5 (Cleanliness) | Step 2c Held-Out Fork (`>=60%`) | Overall `G1-G5` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cfg in STAGE2_ARMS:
        cname = cfg["name"]
        g = sc["gates"][cname]
        g1, g2, g3, g4, g5, s2c = g["G1"], g["G2"], g["G3"], g["G4"], g["G5"], g["Step2c_Fork"]
        lines.append(
            f"| `{cname}` | "
            f"**{'PASS' if g1['pass'] else 'FAIL'}** (worst {g1['worst_score_pct']:.2f}%, med R{g1['worst_med_win_round']}) | "
            f"**{'PASS' if g2['pass'] else 'FAIL'}** (trio {g2['mean_vs_legacy_trio']['mean_pct']:.2f}%, min8 {g2['min_pool8_score_pct']:.2f}%) | "
            f"**{'PASS' if g3['pass'] else 'FAIL'}** (max {g3['max_per_opp_gap_pp']:+.2f} pp) | "
            f"**{'PASS' if g4['pass'] else 'FAIL'}** (R20+ {g4['vs_prior_c2']['r20_plus_pct']:.1f}%, R22+ {g4['vs_prior_c2']['r22_plus_pct']:.1f}%, UpgF {g4['vs_prior_c2']['upg_farm_p1_per_g']:.2f}/g) | "
            f"**{'PASS' if g5['pass'] else 'FAIL'}** (maxD {g5['max_draw_pct']:.1f}%, Ace {g5['cycle_ace_path_pooled_pool8_per_g']:.2f}/g) | "
            f"**{'PASS' if s2c['pass'] else 'FAIL'}** (vs C2 {s2c['vs_c2_a_lam095']['score_pct']:.2f}%, vs Macro {s2c['vs_v4_macro_v1']['score_pct']:.2f}%) | "
            f"**{'PASS' if g['all_g1_g5_pass'] else 'FAIL'}** |"
        )

    # Stage 1 Archive Summary
    am = sc["stage1_archive_manifest_summary"]
    lines += [
        "",
        "## 1. Stage 1 — Zero-Leakage Episode-Split Fork Archives (`logs/phase2_c3/archive_manifest.json`)",
        "",
        f"- **Train Archive:** `{TRAIN_FORK_ARCHIVE}` — `{am.get('train_records')}` mirrored states (`{am.get('train_strata')}`)",
        f"- **Eval Archive:** `{EVAL_FORK_ARCHIVE}` — `{am.get('eval_records')}` mirrored states (`{am.get('eval_strata')}`)",
        f"- **Anti-Leakage Assertions:** `{am.get('anti_leakage_assertions')}`",
        f"- **Neural-Only Fork Guard:** `{am.get('fork_guard_verification')}`",
    ]

    # Stage 2 & 3 Training Runs
    lines += [
        "",
        "## 2. Training Runs Summary (Stages 2 & 3)",
        "",
        "| Stage | Run Name | Arm / Target | Seed | `N` x `T` | Updates | Learners (`L`) | Transitions | Wall Time (min) |",
        "| :--- | :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: |",
    ]
    for cfg in STAGE2_ARMS:
        m = sc["stage2_training"][cfg["name"]]
        lines.append(
            f"| Stage 2 (C3 Main) | `{cfg['name']}` | {cfg['arm_label']} (`lam=0.99`, `fork=0.25`) | "
            f"`{m['seed']}` | `{m['num_envs']}x{m['rollout_steps']}` | `{m['updates']}` | `{m['learners']}` | "
            f"`{m['total_learner_transitions']:,}` | {m['elapsed_s']/60.0:.2f} |"
        )
    for cfg in STAGE3_EXPLOITERS:
        m = sc["stage3_training"][cfg["name"]]
        lines.append(
            f"| Stage 3 (Post-C3 Exp) | `{cfg['name']}` | {cfg['kind']} vs `{cfg['target']}` | "
            f"`{m['seed']}` | `{m['num_envs']}x{m['rollout_steps']}` | `{m['updates']}` | `{m['learners']}` | "
            f"`{m['total_learner_transitions']:,}` | {m['elapsed_s']/60.0:.2f} |"
        )

    lines += ["", "### Stage 2 Pool Isolation, Fork Load & Final `[PFSP-STATS]`", ""]
    for cfg in STAGE2_ARMS:
        m = sc["stage2_training"][cfg["name"]]
        c1s = m.get("cycle_snapshots", {}).get("spatial_c1", {})
        c2s = m.get("cycle_snapshots", {}).get("spatial_c2", {})
        lines.append(
            f"- **`{cfg['name']}`** (isolation=`{m.get('pool_isolation_verified')}`, "
            f"`spatial_c1.pt` upd=`{c1s.get('update')}`, `spatial_c2.pt` upd=`{c2s.get('update')}` in `{m.get('pool_dir')}`): "
            f"`{m.get('fork_log_line', '')}` | `{m.get('final_pfsp_stats', '')}`"
        )

    # Gate G1
    lines += [
        "",
        "## 3. Gate `G1` — Post-Cycle-3 Fresh Exploitability (`<= 75%` or Med Win `>= R18`, Seeds `99701..99900`)",
        "",
        "| Exploiter | Target Arm | W-D-L | Score `(W+0.5D)/N` [95% CI] | P0 / P1 | Avg / Med Win R | GrpZebra (R11) /g (%wins) | GrpRainbow (R13) /g (%wins) | Top Sends / Win |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for cfg in STAGE3_EXPLOITERS:
        c = sc["g1_post_exploiter_eval"][cfg["name"]]
        lines.append(
            f"| `{cfg['name']}` | `{cfg['target']}` | `{c['wdl']}` | "
            f"**{c['score_pct']:.2f}%** [{c['ci95_lo_pct']:.2f}%, {c['ci95_hi_pct']:.2f}%] | "
            f"{c['p0']['score_pct']:.1f}% / {c['p1']['score_pct']:.1f}% | {_fmt_wr(c)} | "
            f"{c['send_grouped_zebras_per_g']:.2f} ({c['send_grouped_zebras_wins_pct']:.1f}%) | "
            f"{c['send_grouped_rainbows_per_g']:.2f} ({c['send_grouped_rainbows_wins_pct']:.1f}%) | "
            f"`{_fmt_sends(c['top_sends_per_win'])}` |"
        )
    lines += ["", "### Post-Cycle-3 Exploiter Winning Round Histograms", ""]
    for cfg in STAGE3_EXPLOITERS:
        c = sc["g1_post_exploiter_eval"][cfg["name"]]
        lines.append(f"- **`{cfg['name']}` vs `{cfg['target']}`:** `{c['win_round_hist']}`")

    # Gate G2 R1-Start
    lines += [
        "",
        "## 4. Gate `G2` — R1-Start Pool-8 Strength & Regression Check (`99701..99900`, Native `T=1.0/stoch`)",
        "",
        "| Candidate | Opponent | W-D-L | Score `(W+0.5D)/N` [95% CI] | P0 / P1 | Draw% | AvgR | R20+% | R22+% | `UpgFarmP1`/g | `Max20+`/g | `CycleAcePath`/g |",
        "| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cfg in STAGE2_ARMS:
        cname = cfg["name"]
        for opp in POOL8_OPP_NAMES + ["baked_W", cname]:
            c = sc["c3_native_eval"][cname][opp]
            lines.append(
                f"| `{cname}` | `{opp}` | `{c['wdl']}` | "
                f"**{c['score_pct']:.2f}%** [{c['ci95_lo_pct']:.2f}%, {c['ci95_hi_pct']:.2f}%] | "
                f"{c['p0']['score_pct']:.1f}% / {c['p1']['score_pct']:.1f}% | {c['draw_pct']:.1f}% | "
                f"{c['avg_round']:.2f} | {c['r20_plus_pct']:.1f}% | {c['r22_plus_pct']:.1f}% | "
                f"{c['upg_farm_p1_per_g']:.2f} | {c['max_20_plus_per_g']:.2f} | {c['cycle_ace_path_per_g']:.2f} |"
            )
    h2h_r1 = sc["horizon_comparison"]["r1_h2h_t256_vs_t128"]
    lines.append(
        f"| `c3_t256_fork25` | `c3_t128_fork25` (R1 H2H) | `{h2h_r1['wdl']}` | "
        f"**{h2h_r1['score_pct']:.2f}%** [{h2h_r1['ci95_lo_pct']:.2f}%, {h2h_r1['ci95_hi_pct']:.2f}%] | "
        f"{h2h_r1['p0']['score_pct']:.1f}% / {h2h_r1['p1']['score_pct']:.1f}% | {h2h_r1['draw_pct']:.1f}% | "
        f"{h2h_r1['avg_round']:.2f} | {h2h_r1['r20_plus_pct']:.1f}% | {h2h_r1['r22_plus_pct']:.1f}% | "
        f"{h2h_r1['upg_farm_p1_per_g']:.2f} | {h2h_r1['max_20_plus_per_g']:.2f} | {h2h_r1['cycle_ace_path_per_g']:.2f} |"
    )

    lines += [
        "",
        "### 4b. Matched-Seed Baselines (`99701..99900`) & Gate `G2` Sub-Checks",
        "",
        "| Arm | Mean vs Legacy Trio (`>= 55%`) | Mean vs Pool-8 | Min Pool-8 (`>= 45%`) | vs Prior `c2_a_lam095` H2H | Delta vs Phase 0.2 `v4_macro_v1` / `v4_psro_g3` | Delta vs Cycle 2 `v4_macro_v1` / `v4_psro_g3` | `G2` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cfg in STAGE2_ARMS:
        cname = cfg["name"]
        g2 = sc["gates"][cname]["G2"]
        mt = g2["mean_vs_legacy_trio"]
        m8 = g2["mean_vs_pool8"]
        dp0m, dp0p = g2["delta_vs_phase0_v4_macro_v1"], g2["delta_vs_phase0_v4_psro_g3"]
        dc2m, dc2p = g2["delta_vs_c2_v4_macro_v1"], g2["delta_vs_c2_v4_psro_g3"]
        lines.append(
            f"| `{cname}` | **{mt['mean_pct']:.2f}%** [{mt['ci95_lo_pct']:.2f}%, {mt['ci95_hi_pct']:.2f}%] | "
            f"{m8['mean_pct']:.2f}% [{m8['ci95_lo_pct']:.2f}%, {m8['ci95_hi_pct']:.2f}%] | "
            f"{g2['min_pool8_score_pct']:.2f}% (`{g2['min_pool8_opp']}`) | "
            f"{g2['vs_prior_c2_h2h_score_pct']:.2f}% (`{g2['vs_prior_c2_h2h_wdl']}`) | "
            f"{dp0m['mean_diff_pp']:+.2f} [{dp0m['ci95_lo_pp']:+.2f}, {dp0m['ci95_hi_pp']:+.2f}] / "
            f"{dp0p['mean_diff_pp']:+.2f} [{dp0p['ci95_lo_pp']:+.2f}, {dp0p['ci95_hi_pp']:+.2f}] | "
            f"{dc2m['mean_diff_pp']:+.2f} [{dc2m['ci95_lo_pp']:+.2f}, {dc2m['ci95_hi_pp']:+.2f}] / "
            f"{dc2p['mean_diff_pp']:+.2f} [{dc2p['ci95_lo_pp']:+.2f}, {dc2p['ci95_hi_pp']:+.2f}] | "
            f"**{'PASS' if g2['pass'] else 'FAIL'}** |"
        )

    # Gate G3
    lines += [
        "",
        "## 5. Gate `G3` — Decoding Gap Sweep (`{0.5/g, 0.5/s, 0.75/s}` vs Native `1.0/s`, `< 10 pp` per Opponent)",
        "",
        "| Arm | Opponent | `t1.0/stoch` | `t0.5/greedy` (Delta [95% CI]) | `t0.5/stoch` (Delta [95% CI]) | `t0.75/stoch` (Delta [95% CI]) | `best-T minus 1.0` | Worst Drop | Pass? |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cfg in STAGE2_ARMS:
        cname = cfg["name"]
        for opp in LEGACY_TRIO + ["c2_a_lam095"]:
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

    # Gates G4 & G5
    lines += [
        "",
        "## 6. Gates `G4` (R1 Late-Game Reach & Farming) & `G5` (Cleanliness)",
        "",
        "| Arm | vs Prior `c2_a_lam095`: R20+% (`>=25%`) / R22+% (`>5%`) | vs Prior `c2_a_lam095`: `UpgFarmP1`/g (`>=1.0`) / `Max20+`/g (`>=0.5`) | `baked_W` Canary: R20+% / R22+% / `UpgFarmP1`/g | Self-Play: R20+% / `UpgFarmP1`/g | Max Draw% (`<=10%`) | Pooled `CycleAcePath`/g (`<=30`) | `G4` / `G5` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cfg in STAGE2_ARMS:
        cname = cfg["name"]
        g4, g5 = sc["gates"][cname]["G4"], sc["gates"][cname]["G5"]
        vp, vc, vs = g4["vs_prior_c2"], g4["vs_baked_W_canary"], g4["vs_selfplay"]
        lines.append(
            f"| `{cname}` | {vp['r20_plus_pct']:.1f}% / {vp['r22_plus_pct']:.1f}% | "
            f"{vp['upg_farm_p1_per_g']:.2f} / {vp['max_20_plus_per_g']:.2f} | "
            f"{vc['r20_plus_pct']:.1f}% / {vc['r22_plus_pct']:.1f}% / {vc['upg_farm_p1_per_g']:.2f} | "
            f"{vs['r20_plus_pct']:.1f}% / {vs['upg_farm_p1_per_g']:.2f} | "
            f"{g5['max_draw_pct']:.1f}% (`{g5['max_draw_cell']}`) | "
            f"{g5['cycle_ace_path_pooled_pool8_per_g']:.2f} (all: {g5['cycle_ace_path_pooled_all_native_per_g']:.2f}) | "
            f"**{'PASS' if g4['pass'] else 'FAIL'}** / **{'PASS' if g5['pass'] else 'FAIL'}** |"
        )

    # Step 2c Held-Out Episode-Split Fork Evaluation
    lines += [
        "",
        "## 7. Step 2c Held-Out Episode-Split Fork Gate (`offside_v2026_4_r16_28_eval.btdbarch`, 400 Mirrored Games/Cell, Gate `>= 60%`)",
        "",
        "| Candidate | Opponent | W-D-L | Score `(W+0.5D)/N` [95% CI] | P0 / P1 | Draw% | Avg / Med End R | R25+% | `SMFC`/g | `GZ`/g | `UpgFarmP1`/g | `4-2 BRF` Peak (New) /g | Gate `>=60%` |",
        "| :--- | :--- | :---: | :---: | :---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for cfg in STAGE2_ARMS:
        cname = cfg["name"]
        for opp in ("c2_a_lam095", "v4_macro_v1"):
            c = sc["heldout_fork_eval"][cname][opp]
            lines.append(
                f"| `{cname}` | `{opp}` | `{c['wdl']}` | "
                f"**{c['score_pct']:.2f}%** [{c['ci95_lo_pct']:.2f}%, {c['ci95_hi_pct']:.2f}%] | "
                f"{c['p0']['score_pct']:.1f}% / {c['p1']['score_pct']:.1f}% | {c['draw_pct']:.1f}% | "
                f"R{c['avg_round']:.2f} / R{c['med_round']:.0f} | {c['r25_plus_pct']:.1f}% | "
                f"{c['smfc_per_g']:.2f} | {c['gz_per_g']:.2f} | {c['upg_farm_p1_per_g']:.2f} | "
                f"{c['max_40_plus_per_g']:.2f} (+{c['gained_40_plus_per_g']:.2f}) | "
                f"**{'PASS' if c['score_pct'] >= 60.0 else 'FAIL'}** |"
            )
    h2h_fk = sc["horizon_comparison"]["fork_h2h_t256_vs_t128"]
    lines.append(
        f"| `c3_t256_fork25` | `c3_t128_fork25` (Fork H2H) | `{h2h_fk['wdl']}` | "
        f"**{h2h_fk['score_pct']:.2f}%** [{h2h_fk['ci95_lo_pct']:.2f}%, {h2h_fk['ci95_hi_pct']:.2f}%] | "
        f"{h2h_fk['p0']['score_pct']:.1f}% / {h2h_fk['p1']['score_pct']:.1f}% | {h2h_fk['draw_pct']:.1f}% | "
        f"R{h2h_fk['avg_round']:.2f} / R{h2h_fk['med_round']:.0f} | {h2h_fk['r25_plus_pct']:.1f}% | "
        f"{h2h_fk['smfc_per_g']:.2f} | {h2h_fk['gz_per_g']:.2f} | {h2h_fk['upg_farm_p1_per_g']:.2f} | "
        f"{h2h_fk['max_40_plus_per_g']:.2f} (+{h2h_fk['gained_40_plus_per_g']:.2f}) | — |"
    )

    # Horizon Comparison Summary
    hc = sc["horizon_comparison"]["paired_delta_t256_minus_t128"]
    lines += [
        "",
        "## 8. Matched-Transition Horizon Test (`T=256, N=512` minus `T=128, N=1024`, Paired-by-Seed 95% CIs)",
        "",
        f"- **Direct R1-Start H2H (`c3_t256_fork25` vs `c3_t128_fork25`):** `{h2h_r1['wdl']}` -> **{h2h_r1['score_pct']:.2f}%** [{h2h_r1['ci95_lo_pct']:.2f}%, {h2h_r1['ci95_hi_pct']:.2f}%]",
        f"- **Direct Held-Out Fork H2H (`c3_t256_fork25` vs `c3_t128_fork25`):** `{h2h_fk['wdl']}` -> **{h2h_fk['score_pct']:.2f}%** [{h2h_fk['ci95_lo_pct']:.2f}%, {h2h_fk['ci95_hi_pct']:.2f}%]",
        "",
        "| Comparison (`T=256` minus `T=128`) | Delta (pp) [95% Paired CI] |",
        "| :--- | :---: |",
    ]
    for k, d in hc.items():
        lines.append(f"| `{k}` | **{d['mean_diff_pp']:+.2f} pp** [{d['ci95_lo_pp']:+.2f}, {d['ci95_hi_pp']:+.2f}] |")

    # Explicit Phase 3 V5 Pivot Gate Verdict
    lines += [
        "",
        "## 9. Explicit Phase 3 (V5 Semi-MDP + Search) Pivot Gate Verdict",
        "",
        f"- **V4 Cycles Completed (`v2026.4`):** `{v5['cycles_completed_v2026_4']}` | **Forks Tested in V4:** `{v5['forks_tested_in_v4']}` | **Forks Prerequisite Met:** `{v5['forks_prerequisite_met']}`",
        f"- **Any Arm Passed `G1-G5`:** `{v5['any_arm_passed_g1_g5']}` | **Strict Phase 3 V5 Pivot Fired:** **`{v5['strict_v5_pivot_fired']}`**",
        f"- **Verdict (`{v5['verdict_code']}`):** {v5['verdict_text']}",
        "",
        "| Arm | V5-A: Worst Exp > 75% & Med <= R13 | V5-B: PPO-vs-PPO Dec Gap > 10 pp | V5-C: R1 Late-Game / Farm Stuck | Step 2c Fork Gate |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for cfg in STAGE2_ARMS:
        cname = cfg["name"]
        pv = v5["per_arm"][cname]
        lines.append(
            f"| `{cname}` | **{'HIT' if pv['v5_a_worst_exp_gt_75_and_med_le_r13'] else 'CLEAR'}** "
            f"(worst {pv['worst_exploiter_score_pct']:.2f}%, med R{pv['worst_exploiter_med_win_round']}) | "
            f"**{'HIT' if pv['v5_b_ppo_vs_ppo_dec_gap_gt_10pp'] else 'CLEAR'}** "
            f"(max {pv['max_ppo_vs_ppo_dec_gap_pp']:+.2f} pp) | "
            f"**{'HIT' if pv['v5_c_lategame_farming_stuck'] else 'CLEAR'}** "
            f"(UpgF={pv['upg_farm_p1_pool8_per_g']:.2f}/g, SP R20+={pv['selfplay_r20_plus_pct']:.1f}%, Prior R20+={pv['prior_r20_plus_pct']:.1f}%) | "
            f"**{'PASS' if pv['step2c_fork_pass'] else 'FAIL'}** |"
        )
    lines.append("")
    return "\n".join(lines)


# =============================================================================
# Main Orchestrator
# =============================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 2 Cycle 3: Episode-Split Forks + Matched-Transition Horizon Test")
    ap.add_argument("--stage", choices=("all", "2", "3", "4"), default="all")
    ap.add_argument("--force", action="store_true", help="Ignore existing .done_ markers for requested stage(s)")
    args = ap.parse_args()

    py = sys.executable
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)

    env_info = _verify_env_v2026_4()
    _log(
        f"[INIT] Phase 2 Cycle 3 Orchestrator | git={git_short_rev()} | "
        f"sim_hash={env_info['sim_hash']} ({env_info['sim_physics_version']}) | "
        f"V4_MASK_VERSION={env_info['v4_mask_version']}"
    )

    # Verify fork archives exist & load cleanly with exact v2026.4 sim_hash
    for arch in (TRAIN_FORK_ARCHIVE, EVAL_FORK_ARCHIVE):
        if not arch.exists():
            raise FileNotFoundError(f"Missing Stage 1 fork archive: {arch}. Run Stage 1 first!")
        snaps_chk, _ = load_fork_archive(arch, expected_sim_hash=EXPECTED_SIM_HASH_V2026_4)
        _log(f"[INIT] Verified fork archive {arch} ({len(snaps_chk)} snaps, sha={sha256_file(arch)[:12]})")

    # Pre-verify all legacy & prior v2026.4 checkpoints
    for k, p in LEGACY_CKPTS.items():
        _verify_ckpt(p, expect_legacy=True)
    for k, p in PRIOR_V2026_4_CKPTS.items():
        _verify_ckpt(p, expect_legacy=False)
    _log(
        f"[INIT] Verified {len(LEGACY_CKPTS)} legacy v2026.3 checkpoints and "
        f"{len(PRIOR_V2026_4_CKPTS)} prior v2026.4 checkpoints."
    )

    stage2_metas: Dict[str, Dict[str, Any]] = {}
    stage3_metas: Dict[str, Dict[str, Any]] = {}

    if args.stage in ("all", "2"):
        _log("=== STAGE 2: Cycle 3 Main Training (Matched-Transition Horizon Test: T=128 vs T=256, 25% Forks) ===")
        for cfg in STAGE2_ARMS:
            stage2_metas[cfg["name"]] = run_c3_main_arm(py, cfg, force=args.force)
    else:
        for cfg in STAGE2_ARMS:
            m = _done_marker(f"stage2_{cfg['name']}")
            if m.exists():
                stage2_metas[cfg["name"]] = json.loads(m.read_text(encoding="utf-8"))

    if args.stage in ("all", "3"):
        _log("=== STAGE 3: Post-Cycle-3 Fresh Exploitability Check (4 Fresh 650-Update Exploiters on v2026.4) ===")
        for cfg in STAGE3_EXPLOITERS:
            stage3_metas[cfg["name"]] = run_exploiter_stage(py, cfg, force=args.force)
    else:
        for cfg in STAGE3_EXPLOITERS:
            m = _done_marker(f"stage3_{cfg['name']}")
            if m.exists():
                stage3_metas[cfg["name"]] = json.loads(m.read_text(encoding="utf-8"))

    if args.stage in ("all", "4"):
        _log("=== STAGE 4: Full G1-G5 + Held-Out Episode-Split Fork Eval + Phase 3 V5 Pivot Verdict ===")
        _evaluate_all(env_info, stage2_metas, stage3_metas, force=args.force)

    _log("[ALL DONE] Phase 2 Cycle 3 Orchestrator finished cleanly.")


if __name__ == "__main__":
    main()
