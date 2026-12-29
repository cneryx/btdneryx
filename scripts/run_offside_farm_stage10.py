"""
Offside-Only Stage-10 Final Graduation GPU Campaign Orchestrator (`scripts/run_offside_farm_stage10.py`).

100% Offside-Only (`data/maps/offside.toml`, `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`,
`--search-every 0`, `--wait1-only` with automatic `set_wait1_only_split(True, False)`,
`--disable-reserve`), **100% UNRESTRICTED Pure RL** (`forbid_subbrf_farm_p2=False` ALWAYS on every
Stage-10 main, defender, exploiter, and core opponent — masked Stage-9 mains strictly excluded),
**Decoupled Per-Tower-Type Encoder** (`--tower-encoder-mode decoupled_v1`, with lossless flat->decoupled
expansion + `--zero-critic-farm-p2-init` on flat warm-starts), **3-Basin Canonical Portfolio**
(Macro Titan + R13-Punishing Tempo Farmer + Modern Canonical Native-Offside Defender), and full
Stage-10.0 M1b Farm upgrade breakdown telemetry + post-750u counterfactual critic dV verification.

All 5 Efficiency Pass Upgrades integrated:
  1. CUDA-Graph-accelerated `scripts/eval_offside_farm_suite.py` (`--batch-size 200`) &
     `scripts/eval_v5_scoreboard.py` (`use_cuda_graph=True`).
  2. 22-agent unrestricted Active Core (20 core agents from `active_lp_core_s9.json` + unmasked
     `exp_farm9_self` & `exp_farm9_cross`, 231/231 pre-cached pairs from Stage-9/8 caches).
  3. Zero duplicate final-update evals: `--tier fast` runs ONLY at the pure-RL tail start
     (`u250` for flagship, `u200` for aggro_punisher & wB), final fast-gate metrics are derived
     directly from `--tier full`, and H2H matchups are read directly from `payoff_cache.json`.
  4. `--v4-league-frac 0`, `--pfsp-k-sim 6` (mains/defender), `--pfsp-k-sim 5` (exploiters).
  5. Fail-fast runaway early-stop (`>= 94%` WR, `min_upd=250`, `streak=50`) on all exploiters.

Resumable via `.done_*.json` markers under `logs/offside_farm_s10/`.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import gc
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.nash_psro import (
    PayoffMatrixCache,
    _simplex_min_lp,
    check_exploiter_hygiene,
    evaluate_exploiter_vs_nash_mixture,
    export_v5_payoff_json,
    sha256_file,
    solve_basin_floored_deploy_minimax,
    solve_restricted_minimax_deploy,
    solve_symmetric_nash,
)
from rl.train_v5 import (
    ForkStageScheduler,
    SPATIAL_WORDS,
    V5_MASK_VERSION,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    apply_sim2real_obs_mask as apply_v5_sim2real,
    build_sim2real_obs_mask,
    load_v5_model,
)
from scripts.eval_offside_farm_suite import (
    BatchFarmTracker,
    GATE_THRESHOLDS,
    GameTelemetryStore,
    V5PolicyRunner,
    load_v5_policy,
    summarize_telemetry,
)
from scripts.eval_r14_multimap_suite import (
    paired_bootstrap_ci,
    select_stratified_fork_snaps,
    summarize_wdl_scores,
)
from scripts.eval_v5_scoreboard import (
    _load_v5_for_eval,
    evaluate_v5_h2h_pair,
)
from scripts.probe_stage10_critic_dv import (
    harvest_real_offside_states,
    run_gate4_counterfactual_dv_probe,
)


# =============================================================================
# Constants & Canonical Paths
# =============================================================================

PY_EXE = sys.executable
EXPECTED_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"
DATA_DIR = "data"
OFFSIDE_MAP = "data/maps/offside.toml"

FORK_ARCHIVE_V4_TRAIN = "data/fork_archives/offside_v2026_4_r16_28_train.btdbarch"
FORK_ARCHIVE_V5_TRAIN = "data/fork_archives/offside_v2026_5_r18_28_brf_gz_train.btdbarch"
FORK_ARCHIVE_V5_EVAL = "data/fork_archives/offside_v2026_5_r18_28_brf_gz_eval.btdbarch"
FORK_ARCHIVE_V8_ANTIRUSH_TRAIN = "data/fork_archives/offside_v2026_8_r12_14_antirush_train.btdbarch"

# Read-only prior source assets (NEVER modified!)
S6_DONE_WAVE_B = REPO_ROOT / "logs" / "offside_farm_s6" / ".done_step_6_5_wave_b_35x35.json"
S7_DONE_WAVE_B = REPO_ROOT / "logs" / "offside_farm_s7" / ".done_step_7_5_wave_b_40x40.json"

S8_CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s8"
S8_LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s8"
S8_CORE_JSON = S8_LOG_ROOT / "active_lp_core_s9.json"
S8_PAYOFF_CACHE = S8_LOG_ROOT / "payoff_cache.json"
S8_DONE_WAVE_B = S8_LOG_ROOT / ".done_step_8_5_wave_b_23x23.json"

S9_CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s9"
S9_LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s9"
S9_PAYOFF_CACHE = S9_LOG_ROOT / "payoff_cache.json"

# Owned Stage-10 directories
CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s10"
LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s10"
PAIR_EVAL_DIR = LOG_ROOT / "pair_evals"
M5D_EVAL_DIR = LOG_ROOT / "m5d_evals"
PAYOFF_CACHE_PATH = LOG_ROOT / "payoff_cache.json"

FORK_STAGES_FLAGSHIP_JSON = LOG_ROOT / "fork_stages_s10_flagship.json"
FORK_STAGES_AGGRO_JSON = LOG_ROOT / "fork_stages_s10_aggro_punisher.json"
FORK_STAGES_DEFENDER_JSON = LOG_ROOT / "fork_stages_s10_defender.json"
FORK_STAGES_WB_JSON = LOG_ROOT / "fork_stages_s10_wB.json"

LEAGUE_CORE_22_DIR = CKPT_ROOT / "league_core_22"
LEAGUE_CORE_23_DIR = CKPT_ROOT / "league_core_23"
LEAGUE_CORE_24_DIR = CKPT_ROOT / "league_core_24"
LEAGUE_CORE_27_DIR = CKPT_ROOT / "league_core_27"
M6_R15_LEAGUE_DIR = CKPT_ROOT / "m6_r15_deploy_league"
M6_FINAL_LEAGUE_DIR = CKPT_ROOT / "m6_final_deploy_league"

FLAGSHIP_SAVE_DIR = CKPT_ROOT / "farm_s10_flagship"
AGGRO_SAVE_DIR = CKPT_ROOT / "farm_s10_aggro_punisher"
DEFENDER_SAVE_DIR = CKPT_ROOT / "offside_s10_defender"
WB_SAVE_DIR = CKPT_ROOT / "farm_s10_wB"

H2H_GAMES = 400
H2H_SEED_START = 110001
H2H_SEED_END = 110200
H2H_BATCH_SIZE = 200
H2H_FRAME_SKIP = 6
H2H_MAX_TICKS = 20000
SUITE_BATCH_SIZE = 200

BOT_MODE_DFA_REF = 26
BOT_MODE_GRANDMASTER = 21

WAIT1_SPLIT_LOG_MARKER = "[wait1_only] split=(p0=True, p1=False) active"
FORBID_SUBBRF_TRUE_MARKER = "[forbid_subbrf_farm_p2] split=(p0=True"
TOWER_ENC_EXPAND_MARKER = "[V5-TOWER-ENC] Expanded flat -> decoupled_v1"
EARLY_STOP_LOG_MARKER = "[V5-EARLY-STOP]"

CANONICAL_FARM_CANDIDATES: Tuple[str, ...] = (
    "farm_s10_flagship",
    "farm_s10_aggro_punisher",
    "farm_s10_wB",
    "farm_s8_wB",
    "farm_s8_jugg_tempo",
    "farm_s8_flagship",
)
S10_FARM_NAMES: Tuple[str, ...] = (
    "farm_s10_flagship",
    "farm_s10_aggro_punisher",
    "farm_s10_wB",
)
CANONICAL_DEFENDER_NAME = "offside_s10_defender"
VETTED_FARM_PREFIXES: Tuple[str, ...] = ("farm_s6_", "farm_s7_", "farm_s8_", "farm_s10_")

M1B_TELEM_KEYS: Tuple[str, ...] = (
    "upg_f_00_10",
    "upg_f_10_20",
    "upg_f_20_30",
    "upg_f_30_40",
    "upg_f_wasted_01_11",
    "upg_f_wasted_21_31",
    "stranded_x1_frac",
    "upg_f_vb_x2",
    "upg_f_vb_02_12",
    "upg_f_vb_22_32",
    "upg_f_bank_x3",
    "upg_f_bia_x4",
    "peak_bank_x3",
    "peak_bia_x4",
    "peak_dead_ll",
    "collect_bank_cnt",
    "collect_bank_mean_fill",
    "upg_f_brf_41",
    "upg_f_brf_42",
)


# =============================================================================
# Core Utilities
# =============================================================================

def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    line = f"[{_utc_now()}][OffsideFarmS10] {msg}"
    print(line, flush=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    with open(LOG_ROOT / "campaign.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _done_path(tag: str) -> Path:
    return LOG_ROOT / f".done_{tag}.json"


def _is_done(tag: str) -> bool:
    return _done_path(tag).is_file()


def _mark_done(tag: str, info: Mapping[str, Any]) -> None:
    _write_json_atomic(_done_path(tag), {"tag": tag, "completed_utc": _utc_now(), **dict(info)})


def _free_gb_c() -> float:
    usage = shutil.disk_usage(str(REPO_ROOT))
    return float(usage.free) / (1024.0 ** 3)


def _is_farming_main(member: Mapping[str, Any]) -> bool:
    return str(member["role"]) == "main" and str(member["name"]).startswith("farm_")


def _load_prior_full_summaries() -> Dict[str, Dict[str, Any]]:
    """Loads read-only Stage-6, Stage-7 & Stage-8 official `--tier full` summaries (strictly unmasked)."""
    out: Dict[str, Dict[str, Any]] = {}
    for p in (S6_DONE_WAVE_B, S7_DONE_WAVE_B, S8_DONE_WAVE_B):
        if p.is_file():
            d = _read_json(p)
            out.update(dict(d.get("full_summaries", {})))
    return out


def _assert_unmasked_ckpt(path: Path, label: str = "") -> Dict[str, Any]:
    d = torch.load(str(path), map_location="cpu", weights_only=False)
    fsb = bool(d.get("forbid_subbrf_farm_p2", False))
    if fsb:
        raise RuntimeError(
            f"UNRESTRICTED PURE-RL VIOLATION: {label or path.name} ({path}) has forbid_subbrf_farm_p2=True!"
        )
    return d


def _assert_league_all_unmasked(league_dir: Path) -> int:
    pts = sorted(league_dir.glob("*.pt"))
    if not pts:
        raise RuntimeError(f"League dir has no checkpoints: {league_dir}")
    for p in pts:
        _assert_unmasked_ckpt(p, label=f"{league_dir.name}/{p.name}")
    return len(pts)


def _assert_canonical_s10_ckpt(
    path: Path,
    *,
    label: str,
    require_decoupled: bool = True,
) -> Dict[str, Any]:
    d = _assert_unmasked_ckpt(path, label=label)
    sh = str(d.get("sim_hash", ""))
    if sh != EXPECTED_SIM_HASH:
        raise RuntimeError(f"Canonical sim_hash mismatch on {label}: {sh} != {EXPECTED_SIM_HASH}")
    if not bool(d.get("wait1_only", False)):
        raise RuntimeError(f"Canonical wait1_only=False on {label}: {path}")
    tmode = str(d.get("tower_encoder_mode") or "flat")
    if require_decoupled and tmode != "decoupled_v1":
        raise RuntimeError(f"Expected tower_encoder_mode='decoupled_v1' on {label}, got {tmode!r}")
    return {
        "forbid_subbrf_farm_p2": False,
        "sim_hash": sh,
        "wait1_only": True,
        "tower_encoder_mode": tmode,
        "map_summary_dim": int(d.get("map_summary_dim", 0)),
        "update": int(d.get("update", -1)),
    }


def _load_core_22_specs() -> List[Dict[str, str]]:
    """
    Loads the 20 unmasked core agents from `logs/offside_farm_s8/active_lp_core_s9.json` +
    Stage-9's unmasked exploiters `exp_farm9_self` and `exp_farm9_cross`.
    Strictly excludes masked Stage-9 mains (`farm_s9_*`) and asserts `forbid_subbrf_farm_p2 == False`
    on EVERY ONE of the 22 checkpoints!
    """
    d = _read_json(S8_CORE_JSON)
    summary = d.get("summary", {})
    if not bool(summary.get("lossless_verified", False)) or int(summary.get("core_agent_count", 0)) != 20:
        raise RuntimeError(f"active_lp_core_s9.json invalid: {summary}")

    specs: List[Dict[str, str]] = []
    for row in d["kept_agents"]:
        nm = str(row["name"])
        if nm.startswith("farm_s9_"):
            raise RuntimeError(f"Masked Stage-9 main leaked into core spec: {nm}")
        p = Path(str(row["path"]))
        if not p.is_file():
            raise FileNotFoundError(f"Missing core-20 checkpoint ({nm}): {p}")
        _assert_unmasked_ckpt(p, label=nm)
        specs.append({
            "name": nm,
            "role": str(row["role"]),
            "src": str(p.resolve()),
            "expected_sha256": str(row["sha256"]),
        })

    for exp_nm in ("exp_farm9_self", "exp_farm9_cross"):
        p = S9_CKPT_ROOT / exp_nm / "latest.pt"
        if not p.is_file():
            raise FileNotFoundError(f"Missing Stage-9 unmasked exploiter checkpoint: {p}")
        _assert_unmasked_ckpt(p, label=exp_nm)
        specs.append({
            "name": exp_nm,
            "role": "exploiter",
            "src": str(p.resolve()),
            "expected_sha256": sha256_file(p),
        })

    assert len(specs) == 22
    return specs


def _verify_env() -> str:
    sh = str(btdb_env.sim_hash(DATA_DIR, [OFFSIDE_MAP]))
    if sh != EXPECTED_SIM_HASH:
        raise RuntimeError(f"sim_hash mismatch: got {sh}, expected {EXPECTED_SIM_HASH}")
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    for req in (
        REPO_ROOT / OFFSIDE_MAP,
        REPO_ROOT / FORK_ARCHIVE_V4_TRAIN,
        REPO_ROOT / FORK_ARCHIVE_V5_TRAIN,
        REPO_ROOT / FORK_ARCHIVE_V5_EVAL,
        REPO_ROOT / FORK_ARCHIVE_V8_ANTIRUSH_TRAIN,
        S8_CORE_JSON,
        S8_PAYOFF_CACHE,
        S9_PAYOFF_CACHE,
        S6_DONE_WAVE_B,
        S7_DONE_WAVE_B,
        S8_DONE_WAVE_B,
        S8_CKPT_ROOT / "farm_s8_flagship" / "ckpt_u750.pt",
        S8_CKPT_ROOT / "farm_s8_wB" / "ckpt_u750.pt",
        S8_CKPT_ROOT / "farm_s8_jugg_tempo" / "ckpt_u750.pt",
        S8_CKPT_ROOT / "league_core_20" / "r16_s6_counter_b.pt",
        S9_CKPT_ROOT / "exp_farm9_self" / "latest.pt",
        S9_CKPT_ROOT / "exp_farm9_cross" / "latest.pt",
    ):
        if not req.exists():
            raise FileNotFoundError(f"Missing required asset: {req}")
    _load_core_22_specs()
    return sh


def _hardlink_or_copy(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_sha = sha256_file(src)
    if dst.is_file():
        try:
            if os.stat(src).st_ino == os.stat(dst).st_ino:
                return src_sha
        except OSError:
            pass
        if sha256_file(dst) == src_sha:
            try:
                dst.unlink()
                os.link(src, dst)
            except OSError:
                if not dst.is_file():
                    shutil.copy2(src, dst)
            return src_sha
        dst.unlink()
    try:
        os.link(src, dst)
        return src_sha
    except OSError:
        shutil.copy2(src, dst)
        dst_sha = sha256_file(dst)
        if dst_sha != src_sha:
            raise RuntimeError(f"SHA256 mismatch copying {src} -> {dst}")
        return dst_sha


def _prune_ckpt_dir(save_dir: Path, keep_names: Sequence[str]) -> float:
    """Prunes intermediate checkpoints strictly inside `checkpoints_offside_farm_s10/`."""
    if not save_dir.is_dir():
        return 0.0
    if CKPT_ROOT.resolve() not in save_dir.resolve().parents and save_dir.resolve() != CKPT_ROOT.resolve():
        raise RuntimeError(f"Refusing to prune outside {CKPT_ROOT}: {save_dir}")
    keep_set = set(keep_names)
    freed = 0
    for f in save_dir.glob("*.pt*"):
        if f.name not in keep_set:
            try:
                freed += f.stat().st_size
                f.unlink()
            except OSError:
                pass
    mb = freed / (1024.0 * 1024.0)
    if mb > 0.1:
        _log(f"[DISK PRUNE] {save_dir.name}: freed {mb:.1f} MB (kept {sorted(keep_set)}, free={_free_gb_c():.2f} GB)")
    return mb


def _run_cmd(cmd: Sequence[str], *, desc: str, log_path: Optional[Path] = None) -> float:
    cmd_list = [str(c) for c in cmd]
    _log(f"[CMD] {desc} (free={_free_gb_c():.2f} GB): {' '.join(cmd_list)}")
    t0 = time.perf_counter()
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(f"\n=== [{desc}] {' '.join(cmd_list)} ===\n")
            fh.flush()
            proc = subprocess.Popen(
                cmd_list,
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
                fh.write(line)
                fh.flush()
            rc = proc.wait()
    else:
        rc = subprocess.call(cmd_list, cwd=str(REPO_ROOT))
    dt = time.perf_counter() - t0
    _log(f"[CMD DONE] {desc} -> rc={rc} ({dt:.1f}s, free={_free_gb_c():.2f} GB)")
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {desc}")
    return dt


def _verify_log_marker(log_file: Path, marker: str, label: str, *, required: bool = True) -> bool:
    if not log_file.is_file():
        if required:
            raise FileNotFoundError(f"Training log not found for {label} verification: {log_file}")
        return False
    text = log_file.read_text(encoding="utf-8", errors="replace")
    found = marker in text
    if found:
        for ln in text.splitlines():
            if marker in ln:
                _log(f"[{label} VERIFIED] {log_file.name}: {ln.strip()}")
                break
    elif required:
        raise RuntimeError(f"Expected '{marker}' in {log_file}, but it was NOT found!")
    return found


def _verify_log_absent(log_file: Path, forbidden: str, label: str) -> None:
    if not log_file.is_file():
        raise FileNotFoundError(f"Training log not found for {label} audit: {log_file}")
    text = log_file.read_text(encoding="utf-8", errors="replace")
    if forbidden in text:
        raise RuntimeError(f"FORBIDDEN marker '{forbidden}' found in {log_file} ({label})!")
    _log(f"[{label} VERIFIED] {log_file.name}: '{forbidden}' absent (forbid_subbrf_farm_p2=False confirmed).")


def _inspect_early_stop(latest_pt: Path, log_file: Path) -> Dict[str, Any]:
    ckpt_meta = torch.load(str(latest_pt), map_location="cpu", weights_only=False)
    es_ckpt = bool(ckpt_meta.get("early_stopped", False))
    es_upd = ckpt_meta.get("early_stop_upd")
    es_wr = ckpt_meta.get("early_stop_wr_pct")
    es_streak = ckpt_meta.get("early_stop_streak")
    log_line = None
    if log_file.is_file():
        for ln in log_file.read_text(encoding="utf-8", errors="replace").splitlines():
            if EARLY_STOP_LOG_MARKER in ln:
                log_line = ln.strip()
                break
    return {
        "early_stopped": bool(es_ckpt or (log_line is not None)),
        "early_stop_upd": int(es_upd) if es_upd is not None else None,
        "early_stop_wr_pct": float(es_wr) if es_wr is not None else None,
        "early_stop_streak": int(es_streak) if es_streak is not None else None,
        "log_line": log_line,
    }


def _has_wait1_false_ckpt(members: Sequence[Mapping[str, Any]]) -> bool:
    for m in members:
        p = Path(str(m.get("league_path") or m["path"]))
        d = torch.load(str(p), map_location="cpu", weights_only=False)
        if not bool(d.get("wait1_only", False)):
            return True
    return False


def _build_exact_weights(all_names: Sequence[str], explicit: Mapping[str, float]) -> Dict[str, float]:
    name_set = set(all_names)
    unknown = [k for k in explicit if k not in name_set]
    if unknown:
        raise ValueError(f"Unknown member(s) in weight spec: {unknown}")
    rem_names = [nm for nm in all_names if nm not in explicit]
    exp_sum = sum(float(v) for v in explicit.values())
    rem_mass = 1.0 - exp_sum
    if rem_mass < -1e-9 or (rem_names and rem_mass <= 0.0):
        raise ValueError(f"Invalid explicit weight sum {exp_sum:.6f} with {len(rem_names)} remaining members")
    out: Dict[str, float] = {}
    per_rem = rem_mass / float(len(rem_names)) if rem_names else 0.0
    for nm in all_names:
        out[nm] = float(explicit[nm]) if nm in explicit else float(per_rem)
    total = sum(out.values())
    out[all_names[-1]] += (1.0 - total)
    assert abs(sum(out.values()) - 1.0) < 1e-12
    assert all(v > 0.0 for v in out.values())
    return out


# =============================================================================
# Evaluation Helpers (Suite with M1b Farm Breakdown + M5d)
# =============================================================================

def eval_offside_suite(ckpt_path: Path, tier: str, out_stem: str) -> Dict[str, Any]:
    out_json = LOG_ROOT / f"{out_stem}.json"
    out_md = LOG_ROOT / f"{out_stem}.md"
    out_log = LOG_ROOT / f"{out_stem}.log"
    done_tag = f"eval_{tier}_{out_stem}"
    if _is_done(done_tag) and out_json.is_file():
        _log(f"[EVAL CACHED] {out_stem} ({tier}) already done.")
        return _read_json(out_json)
    cmd = [
        PY_EXE,
        "scripts/eval_offside_farm_suite.py",
        "--ckpt", str(ckpt_path),
        "--tier", tier,
        "--batch-size", str(SUITE_BATCH_SIZE),
        "--out-json", str(out_json),
        "--out-md", str(out_md),
    ]
    dt = _run_cmd(cmd, desc=f"eval_offside_farm_suite ({tier}, bs={SUITE_BATCH_SIZE}) {out_stem}", log_path=out_log)
    rep = _read_json(out_json)
    _mark_done(done_tag, {"ckpt": str(ckpt_path), "tier": tier, "out_json": str(out_json), "elapsed_s": round(dt, 1)})
    return rep


def _extract_m1b(m1: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in M1B_TELEM_KEYS:
        val = m1.get(k)
        out[k] = float(val) if val is not None else None
    return out


def _extract_fast_summary(rep: Mapping[str, Any]) -> Dict[str, Any]:
    m1 = rep["modules"]["m1_farming_telemetry"]["pooled_full_games"]
    m2 = rep["modules"]["m2_bot_combat"]
    m3 = rep["modules"]["m3_v4_suite"]
    m4 = rep["modules"]["m4_v5_gauntlet"]
    m5 = rep["modules"]["m5_late_forks"]
    m5_rand = m5["opponents"]["v5_randlock_anchor"]
    m5_tel = m5_rand["telemetry"]
    gates = rep["gates"]
    return {
        "fast_passed": int(gates["fast_stop_gate"]["passed_count"]),
        "fast_total": int(gates["fast_stop_gate"]["total_count"]),
        "seed_passed": int(gates["seed_gate"]["passed_count"]),
        "seed_total": int(gates["seed_gate"]["total_count"]),
        "early_farm_pct": float(m1["early_farm_pct"]),
        "farm_pct": float(m1["farm_pct"]),
        "max_20_plus": float(m1["max_20_plus"]),
        "conv_ratio": float(m1["conv_ratio"]),
        "upg_farm_p1": float(m1["upg_farm_p1"]),
        "first_20_r": float(m1["mean_first_20_round_r8"]) if m1["mean_first_20_round_r8"] is not None else 0.0,
        "second_20_r": float(m1["mean_second_20_round_r12"]) if m1["mean_second_20_round_r12"] is not None else 0.0,
        "peak_30_r18": float(m1["peak_30_plus_r18"]) if m1["peak_30_plus_r18"] is not None else 0.0,
        "peak_42_r22": float(m1["peak_42_brf_r22"]) if m1["peak_42_brf_r22"] is not None else 0.0,
        "sell_def_pct": float(m1["farm_sell_to_defend_pct"]) if m1["farm_sell_to_defend_pct"] is not None else 0.0,
        "smfc_per_g": float(m1["smfc_per_g"]),
        "gz_per_g": float(m1["gz_per_g"]),
        "m1b": _extract_m1b(m1),
        "dfa_ref_wr": float(m2["dfa_ref"]["wr_pct"]),
        "r13_pun_wr": float(m2["r13_punisher"]["wr_pct"]),
        "m3_macro_wr": float(m3["matches"]["v4_macro_v1"]["score_pct"]),
        "m3_c3_wr": float(m3["matches"]["c3_t128_fork25"]["score_pct"]),
        "m4_mean_wr": float(m4["mean_score_pct"]),
        "m4_farmed_wr": float(m4["pooled_farmed_vs_zero_farm"]["farmed"]["wr_pct"])
        if m4["pooled_farmed_vs_zero_farm"]["farmed"]["wr_pct"] is not None else 0.0,
        "m4_farmed_rate": float(m4["pooled_farmed_vs_zero_farm"]["farmed"]["share_pct"]),
        "m5_randlock_wr": float(m5_rand["score_pct"]),
        "m5_smfc": float(m5_tel["smfc_per_g"]),
        "m5_gz": float(m5_tel["gz_per_g"]),
        "m5_peak_30": float(m5_tel["peak_30_plus_r18"]) if m5_tel["peak_30_plus_r18"] is not None else 0.0,
        "m5_peak_42": float(m5_tel["peak_42_brf_r22"]) if m5_tel["peak_42_brf_r22"] is not None else 0.0,
        "m5_net_brf": float(m5_tel["net_new_42_brf"]),
    }


def _derive_fast_summary_from_full(rep: Mapping[str, Any]) -> Dict[str, Any]:
    """Efficiency Upgrade #3: Derives exact fast-gate & seed-gate metrics directly from `--tier full`."""
    m1 = rep["modules"]["m1_farming_telemetry"]["pooled_full_games"]
    m2 = rep["modules"]["m2_bot_combat"]
    m3 = rep["modules"]["m3_v4_suite"]
    m4 = rep["modules"]["m4_v5_gauntlet"]
    m5 = rep["modules"]["m5_late_forks"]
    m5_rand = m5["opponents"]["v5_randlock_anchor"]
    m5_tel = m5_rand["telemetry"]

    th_f = GATE_THRESHOLDS["fast"]
    th_s = GATE_THRESHOLDS["seed"]
    m4_top4 = ("exp_r17a_self", "r17_s4_jugg_macro", "r17_s2_jugg_def", "r17_s3_tempo_jugg")
    m4_matches = m4["matches"]
    m4_top4_mean = float(np.mean([float(m4_matches[k]["score_pct"]) for k in m4_top4]))
    m4_farmed_wr = (
        float(m4["pooled_farmed_vs_zero_farm"]["farmed"]["wr_pct"])
        if m4["pooled_farmed_vs_zero_farm"]["farmed"]["wr_pct"] is not None else 0.0
    )

    fast_checks = [
        float(m1["early_farm_pct"]) >= th_f["early_farm_pct_min"],
        float(m1["max_20_plus"]) >= th_f["max_20_plus_min"],
        float(m1["conv_ratio"]) >= th_f["conv_ratio_min"],
        float(m1["upg_farm_p1"]) >= th_f["upg_farm_p1_min"],
        float(m2["dfa_ref"]["wr_pct"]) >= th_f["dfa_ref_wr_min"],
        float(m2["r13_punisher"]["wr_pct"]) >= th_f["r13_punisher_wr_min"],
        float(m3["matches"]["v4_macro_v1"]["score_pct"]) >= th_f["m3_v4_macro_v1_wr_min"],
        float(m3["matches"]["c3_t128_fork25"]["score_pct"]) >= th_f["m3_c3_t128_fork25_wr_min"],
        m4_top4_mean >= th_f["m4_top4_mean_wr_min"],
        m4_farmed_wr >= th_f["m4_top4_farmed_wr_min"],
        float(m5_rand["score_pct"]) >= th_f["m5_v5_randlock_wr_min"],
    ]
    seed_checks = [
        float(m1["early_farm_pct"]) >= th_s["early_farm_pct_min"],
        float(m1["max_20_plus"]) >= th_s["max_20_plus_min"],
        float(m1["upg_farm_p1"]) >= th_s["upg_farm_p1_min"],
        float(m2["dfa_ref"]["wr_pct"]) >= th_s["dfa_ref_wr_min"],
    ]
    return {
        "derived_from_full": True,
        "fast_passed": int(sum(1 for x in fast_checks if x)),
        "fast_total": len(fast_checks),
        "seed_passed": int(sum(1 for x in seed_checks if x)),
        "seed_total": len(seed_checks),
        "early_farm_pct": float(m1["early_farm_pct"]),
        "farm_pct": float(m1["farm_pct"]),
        "max_20_plus": float(m1["max_20_plus"]),
        "conv_ratio": float(m1["conv_ratio"]),
        "upg_farm_p1": float(m1["upg_farm_p1"]),
        "first_20_r": float(m1["mean_first_20_round_r8"]) if m1["mean_first_20_round_r8"] is not None else 0.0,
        "second_20_r": float(m1["mean_second_20_round_r12"]) if m1["mean_second_20_round_r12"] is not None else 0.0,
        "peak_30_r18": float(m1["peak_30_plus_r18"]) if m1["peak_30_plus_r18"] is not None else 0.0,
        "peak_42_r22": float(m1["peak_42_brf_r22"]) if m1["peak_42_brf_r22"] is not None else 0.0,
        "sell_def_pct": float(m1["farm_sell_to_defend_pct"]) if m1["farm_sell_to_defend_pct"] is not None else 0.0,
        "smfc_per_g": float(m1["smfc_per_g"]),
        "gz_per_g": float(m1["gz_per_g"]),
        "m1b": _extract_m1b(m1),
        "dfa_ref_wr": float(m2["dfa_ref"]["wr_pct"]),
        "r13_pun_wr": float(m2["r13_punisher"]["wr_pct"]),
        "m3_macro_wr": float(m3["matches"]["v4_macro_v1"]["score_pct"]),
        "m3_c3_wr": float(m3["matches"]["c3_t128_fork25"]["score_pct"]),
        "m4_top4_mean_wr": round(m4_top4_mean, 2),
        "m4_mean_wr": float(m4["mean_score_pct"]),
        "m4_farmed_wr": m4_farmed_wr,
        "m4_farmed_rate": float(m4["pooled_farmed_vs_zero_farm"]["farmed"]["share_pct"]),
        "m5_randlock_wr": float(m5_rand["score_pct"]),
        "m5_smfc": float(m5_tel["smfc_per_g"]),
        "m5_gz": float(m5_tel["gz_per_g"]),
        "m5_peak_30": float(m5_tel["peak_30_plus_r18"]) if m5_tel["peak_30_plus_r18"] is not None else 0.0,
        "m5_peak_42": float(m5_tel["peak_42_brf_r22"]) if m5_tel["peak_42_brf_r22"] is not None else 0.0,
        "m5_net_brf": float(m5_tel["net_new_42_brf"]),
    }


def _extract_full_summary(rep: Mapping[str, Any]) -> Dict[str, Any]:
    m1 = rep["modules"]["m1_farming_telemetry"]["pooled_full_games"]
    m2 = rep["modules"]["m2_bot_combat"]
    m3 = rep["modules"]["m3_v4_suite"]
    m4 = rep["modules"]["m4_v5_gauntlet"]
    m5 = rep["modules"]["m5_late_forks"]
    gates = rep["gates"]
    return {
        "tier1_passed": int(gates["tier1_pass"]["passed_count"]),
        "tier1_total": int(gates["tier1_pass"]["total_count"]),
        "tier2_passed": int(gates["tier2_stretch"]["passed_count"]),
        "tier2_total": int(gates["tier2_stretch"]["total_count"]),
        "tier1_checks": {str(v["name"]): bool(v["passed"]) for v in gates["tier1_pass"]["checks"]},
        "tier1_failed": [
            {"name": str(v["name"]), "actual": v.get("actual"), "threshold": v.get("threshold")}
            for v in gates["tier1_pass"]["checks"] if not bool(v["passed"])
        ],
        "early_farm_pct": float(m1["early_farm_pct"]),
        "farm_pct": float(m1["farm_pct"]),
        "max_20_plus": float(m1["max_20_plus"]),
        "conv_ratio": float(m1["conv_ratio"]),
        "upg_farm_p1": float(m1["upg_farm_p1"]),
        "first_20_r": float(m1["mean_first_20_round_r8"]) if m1["mean_first_20_round_r8"] is not None else 0.0,
        "second_20_r": float(m1["mean_second_20_round_r12"]) if m1["mean_second_20_round_r12"] is not None else 0.0,
        "peak_30_r18": float(m1["peak_30_plus_r18"]) if m1["peak_30_plus_r18"] is not None else 0.0,
        "peak_42_r22": float(m1["peak_42_brf_r22"]) if m1["peak_42_brf_r22"] is not None else 0.0,
        "sell_def_pct": float(m1["farm_sell_to_defend_pct"]) if m1["farm_sell_to_defend_pct"] is not None else 0.0,
        "smfc_per_g": float(m1["smfc_per_g"]),
        "gz_per_g": float(m1["gz_per_g"]),
        "m1b": _extract_m1b(m1),
        "dfa_ref_wr": float(m2["dfa_ref"]["wr_pct"]),
        "dfa_ref_wdl": f"{m2['dfa_ref']['wins']}-{m2['dfa_ref']['draws']}-{m2['dfa_ref']['losses']}",
        "r13_pun_wr": float(m2["r13_punisher"]["wr_pct"]),
        "r13_pun_wdl": f"{m2['r13_punisher']['wins']}-{m2['r13_punisher']['draws']}-{m2['r13_punisher']['losses']}",
        "ten_bot_macro_wr": float(m2["gauntlet_10bot"]["macro_wr_pct"]),
        "ten_bot_worst_wr": float(m2["gauntlet_10bot"]["worst_bot_wr_pct"]),
        "ten_bot_worst_name": str(m2["gauntlet_10bot"]["worst_bot"]),
        "m3a_wr": float(m3["v4_farmers_mean_score_pct"]),
        "m3b_wr": float(m3["v4_rushers_mean_score_pct"]),
        "m4_mean_wr": float(m4["mean_score_pct"]),
        "m4_farmed_wr": float(m4["pooled_farmed_vs_zero_farm"]["farmed"]["wr_pct"])
        if m4["pooled_farmed_vs_zero_farm"]["farmed"]["wr_pct"] is not None else 0.0,
        "m4_farmed_rate": float(m4["pooled_farmed_vs_zero_farm"]["farmed"]["share_pct"]),
        "m4_max_abs_skew": float(m4["max_abs_seat_skew_pp"]),
        "m5_randlock_wr": float(m5["opponents"]["v5_randlock_anchor"]["score_pct"]),
        "m5_randlock_wdl": f"{m5['opponents']['v5_randlock_anchor']['wins']}-{m5['opponents']['v5_randlock_anchor']['draws']}-{m5['opponents']['v5_randlock_anchor']['losses']}",
        "m5_randlock_ci95": list(m5["opponents"]["v5_randlock_anchor"].get("paired_ci95_pct", [0.0, 100.0])),
        "m5_randlock_skew": float(m5["opponents"]["v5_randlock_anchor"].get("seat_skew_pp", 0.0)),
        "m5_c3_wr": float(m5["opponents"]["c3_t256_fork25"]["score_pct"]),
        "m5_c3_wdl": f"{m5['opponents']['c3_t256_fork25']['wins']}-{m5['opponents']['c3_t256_fork25']['draws']}-{m5['opponents']['c3_t256_fork25']['losses']}",
        "m5_c3_ci95": list(m5["opponents"]["c3_t256_fork25"].get("paired_ci95_pct", [0.0, 100.0])),
        "m5_c3_skew": float(m5["opponents"]["c3_t256_fork25"].get("seat_skew_pp", 0.0)),
        "m5_r16s6_wr": float(m5["opponents"]["r16_s6_counter_b"]["score_pct"]),
        "m5_r16s6_wdl": f"{m5['opponents']['r16_s6_counter_b']['wins']}-{m5['opponents']['r16_s6_counter_b']['draws']}-{m5['opponents']['r16_s6_counter_b']['losses']}",
        "m5_r16s6_ci95": list(m5["opponents"]["r16_s6_counter_b"].get("paired_ci95_pct", [0.0, 100.0])),
        "m5_r16s6_skew": float(m5["opponents"]["r16_s6_counter_b"].get("seat_skew_pp", 0.0)),
        "m5_mean_abs_skew": float(m5["mean_abs_seat_skew_pp"]),
    }


@torch.no_grad()
def eval_m5d_bot_forks(
    ckpt_path: Path,
    *,
    bot_mode: int,
    bot_label: str,
    n_games: int,
    out_stem: str,
    seed: int = 105001,
    batch_size: int = 200,
) -> Dict[str, Any]:
    out_json = M5D_EVAL_DIR / f"{out_stem}.json"
    done_tag = f"m5d_{out_stem}"
    if _is_done(done_tag) and out_json.is_file():
        _log(f"[M5d CACHED] {out_stem} already done.")
        return _read_json(out_json)

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    sim2real_mask = build_sim2real_obs_mask(int(V5_OBS_DIM), device, amp_dtype)

    subject = load_v5_policy(
        str(ckpt_path),
        label_override=out_stem,
        device=device,
        amp_dtype=amp_dtype,
        expected_sim_hash=EXPECTED_SIM_HASH,
        allow_hash_mismatch=False,
    )
    assert not bool(subject.meta.get("forbid_subbrf_farm_p2", False)), f"Masked ckpt in Stage 10 M5d: {ckpt_path}"
    place_mode = str(subject.model.spatial_arch)

    n_even = max(2, int(n_games) - (int(n_games) % 2))
    snaps, _ = select_stratified_fork_snaps(str(REPO_ROOT / FORK_ARCHIVE_V5_EVAL), n_even, seed=seed)
    eff_games = len(snaps)
    eff_batch = max(1, min(int(batch_size), eff_games))

    env_seed = (int(seed) * 1000003 + int(bot_mode) * 131 + 17) & 0xFFFFFFFFFFFFFFFF
    env = btdb_env.VecOffsideEnv(
        DATA_DIR, eff_batch, H2H_FRAME_SKIP, H2H_MAX_TICKS, int(bot_mode), 0.0, False,
        [OFFSIDE_MAP], 0, True, False, env_seed,
    )
    if subject.meta.get("disable_reserve", False):
        env.set_disable_reserve(True)
    if subject.meta.get("wait1_only", False):
        env.set_wait1_only(True)
    if hasattr(env, "set_forbid_subbrf_farm_p2"):
        env.set_forbid_subbrf_farm_p2(False)

    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)
    runner = V5PolicyRunner(subject, env, place_mode, device, amp_dtype, bm64, bm24, bm16)

    obs_np = np.empty((eff_batch, V5_OBS_DIM), dtype=np.uint16)
    tm_np = np.empty((eff_batch, V5_NUM_TYPES), dtype=np.bool_)
    pm_np = np.empty((eff_batch, V5_NUM_PTR_TYPES), dtype=np.uint32)
    cand_np = np.empty((eff_batch, 3, 2), dtype=np.uint64) if place_mode == "oracle_ptr" else None
    cb_np = np.empty((eff_batch, 3, SPATIAL_WORDS), dtype=np.uint64) if place_mode == "resunet_micro" else None
    rew_np = np.empty((eff_batch,), dtype=np.float32)
    done_np = np.empty((eff_batch,), dtype=np.float32)
    rnd_np = np.empty((eff_batch,), dtype=np.int32)
    win_np = np.empty((eff_batch,), dtype=np.int32)
    aw_np = np.ones((eff_batch,), dtype=np.uint8)
    dt_np = np.ones((eff_batch,), dtype=np.uint8)
    mids_np = np.zeros((eff_batch,), dtype=np.int64)

    store = GameTelemetryStore.allocate(eff_games)
    max_steps = (H2H_MAX_TICKS // max(H2H_FRAME_SKIP, 1)) + 16
    cursor = 0

    while cursor < eff_games:
        take = min(eff_batch, eff_games - cursor)
        env.reset_v5_into_bf16(
            obs_np, tm_np, pm_np,
            place_mode=place_mode, cand_bits_p0=cand_np, coarse_bits_p0=cb_np, map_ids=mids_np,
        )
        for i in range(take):
            env.restore_env(i, snaps[cursor + i])
        env.extract_obs_v5_into_bf16(
            obs_np, tm_np, pm_np,
            place_mode=place_mode, cand_bits_p0=cand_np, coarse_bits_p0=cb_np, map_ids=mids_np,
        )
        aw_np.fill(1)
        for i in range(take):
            rnd_np[i] = int(getattr(snaps[cursor + i], "round", 18))
        h, z_gpu = runner.init_hidden(eff_batch)
        tracker = BatchFarmTracker(eff_batch, take)

        for step_i in range(max_steps):
            if tracker.finished.all():
                break
            obs_priv_g = torch.from_numpy(obs_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            obs_act_g = apply_v5_sim2real(obs_priv_g, sim2real_mask)
            tm_g = torch.from_numpy(tm_np).to(device, non_blocking=True)
            pm_g = torch.from_numpy(pm_np.view(np.int32)).to(device, non_blocking=True)
            pb_src = cand_np if place_mode == "oracle_ptr" else cb_np
            pb_g = torch.from_numpy(pb_src.view(np.int64)).to(device, non_blocking=True)
            mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
            aw_bool = aw_np > 0
            aw_g = torch.from_numpy(aw_bool).to(device, non_blocking=True)

            snap = tracker.observe_pre_action(obs_priv_g, rnd_np, step_i)
            at_np, a1_np, a2_np, h, _ = runner.act(
                env, 0, obs_priv_g, obs_act_g, tm_g, pm_g, pb_g, mi_g, mids_np, aw_bool, aw_g, h, z_gpu, False,
                probe_r14_active_mask=None,
            )
            tracker.record_actions(snap, aw_bool, at_np, a1_np)

            env.step_v5_into_bf16(
                at_np, a1_np, a2_np, None, None, None,
                obs_np, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
                place_mode=place_mode, cand_bits_p0=cand_np, coarse_bits_p0=cb_np, map_ids=mids_np,
            )
            done_mask = done_np > 0.5
            if done_mask.any():
                tracker.commit_done(done_mask, win_np, rnd_np, store, cursor, subject_is_p0=True)
                h[:, torch.from_numpy(done_mask).to(device), :] = 0.0

        cursor += take

    wdl = summarize_wdl_scores(store.outcomes, n_boot=5000, boot_seed=seed + int(bot_mode))
    telem = summarize_telemetry(store)
    n_pairs = eff_games // 2
    scores_all = np.where(store.outcomes > 0, 1.0, np.where(store.outcomes == 0, 0.5, 0.0))
    base_scores = scores_all[0 : 2 * n_pairs : 2]
    twin_scores = scores_all[1 : 2 * n_pairs : 2]
    mean_p = float((0.5 * (base_scores + twin_scores)).mean())
    ci_lo_p, ci_hi_p, _ = paired_bootstrap_ci(base_scores, twin_scores, n_boot=5000, seed=seed + 77)
    base_wr = 100.0 * float(base_scores.mean())
    twin_wr = 100.0 * float(twin_scores.mean())
    skew_pp = round(base_wr - twin_wr, 2)

    dt = time.perf_counter() - t0
    res = {
        "timestamp_utc": _utc_now(),
        "ckpt": str(ckpt_path),
        "forbid_subbrf_farm_p2": False,
        "tower_encoder_mode": str(subject.meta.get("tower_encoder_mode", "flat")),
        "archive": FORK_ARCHIVE_V5_EVAL,
        "bot_label": bot_label,
        "bot_mode": int(bot_mode),
        "games": eff_games,
        "pairs": n_pairs,
        "wins": int(wdl["wins"]),
        "draws": int(wdl["draws"]),
        "losses": int(wdl["losses"]),
        "wdl": f"{wdl['wins']}-{wdl['draws']}-{wdl['losses']}",
        "wr_pct": round(100.0 * mean_p, 2),
        "paired_ci95_pct": [round(100.0 * ci_lo_p, 2), round(100.0 * ci_hi_p, 2)],
        "base_wr_pct": round(base_wr, 2),
        "twin_wr_pct": round(twin_wr, 2),
        "seat_skew_pp": skew_pp,
        "telemetry": telem,
        "elapsed_s": round(dt, 1),
    }
    _write_json_atomic(out_json, res)
    _mark_done(done_tag, {"out_json": str(out_json), "wr_pct": res["wr_pct"], "gz_per_g": telem["gz_per_g"]})
    _log(
        f"[M5d {out_stem}] vs {bot_label}(m={bot_mode}) ({eff_games}g): "
        f"{res['wdl']} ({res['wr_pct']:.2f}%, CI95=[{res['paired_ci95_pct'][0]:.1f},{res['paired_ci95_pct'][1]:.1f}]%, "
        f"skew={skew_pp:+.2f}pp) | GZ={telem['gz_per_g']:.2f}/g SMFC={telem['smfc_per_g']:.2f}/g "
        f"Peak30={telem['peak_30_plus_r18']} Peak42={telem['peak_42_brf_r22']} NetBRF={telem['net_new_42_brf']:.3f} ({dt:.1f}s)"
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def _run_full_audit_bundle(
    label: str,
    ckpt: Path,
    stem: str,
    tail_base_max_20_plus: Optional[float],
    seed_offset: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Optional[float]]:
    rep = eval_offside_suite(ckpt, "full", stem)
    fs = _extract_full_summary(rep)
    fast_derived = _derive_fast_summary_from_full(rep)
    tail_drift_pct: Optional[float] = None
    if tail_base_max_20_plus is not None:
        m20_base = max(float(tail_base_max_20_plus), 1e-6)
        tail_drift_pct = round(100.0 * (float(fs["max_20_plus"]) - m20_base) / m20_base, 2)

    m1b = fs["m1b"]
    drift_s = f" (drift={tail_drift_pct:+.1f}%)" if tail_drift_pct is not None else ""
    _log(
        f"[FULL AUDIT {label}] Tier1={fs['tier1_passed']}/{fs['tier1_total']} "
        f"Tier2={fs['tier2_passed']}/{fs['tier2_total']} | "
        f"DerivedFast={fast_derived['fast_passed']}/{fast_derived['fast_total']} | "
        f"EF={fs['early_farm_pct']:.1f}% Max20={fs['max_20_plus']:.3f}{drift_s} "
        f"Conv={fs['conv_ratio']:.3f} 1st20={fs['first_20_r']:.2f}R Peak30={fs['peak_30_r18']:.2f} | "
        f"M1b: w01_11={m1b['upg_f_wasted_01_11']} w21_31={m1b['upg_f_wasted_21_31']} "
        f"strand={m1b['stranded_x1_frac']} VB={m1b['upg_f_vb_x2']} Bank={m1b['upg_f_bank_x3']} "
        f"BIA={m1b['upg_f_bia_x4']} CB={m1b['collect_bank_cnt']}(fill={m1b['collect_bank_mean_fill']}) "
        f"BRF41/42={m1b['upg_f_brf_41']}/{m1b['upg_f_brf_42']} | "
        f"M4={fs['m4_mean_wr']:.2f}% (WR|F={fs['m4_farmed_wr']:.2f}%, Rate={fs['m4_farmed_rate']:.1f}%, "
        f"MaxSkew={fs['m4_max_abs_skew']:.2f}pp) | "
        f"M5={fs['m5_randlock_wr']:.1f}/{fs['m5_c3_wr']:.1f}% | "
        f"10Bot={fs['ten_bot_macro_wr']:.2f}% (Worst={fs['ten_bot_worst_wr']:.2f}% {fs['ten_bot_worst_name']})"
    )
    if fs["tier1_failed"]:
        _log(f"  [TIER-1 FAILED ({len(fs['tier1_failed'])})]: {fs['tier1_failed']}")

    m5d_dfa = eval_m5d_bot_forks(
        ckpt, bot_mode=BOT_MODE_DFA_REF, bot_label="DfaRef", n_games=200,
        out_stem=f"{label}_m5d_dfaref_200g", seed=105500 + seed_offset,
    )
    m5d_gm = eval_m5d_bot_forks(
        ckpt, bot_mode=BOT_MODE_GRANDMASTER, bot_label="Grandmaster", n_games=200,
        out_stem=f"{label}_m5d_gm_200g", seed=105600 + seed_offset,
    )
    m5d_sum = {
        "dfaref_200g": {
            "wdl": m5d_dfa["wdl"], "wr_pct": m5d_dfa["wr_pct"],
            "paired_ci95_pct": m5d_dfa["paired_ci95_pct"], "seat_skew_pp": m5d_dfa["seat_skew_pp"],
            "gz_per_g": m5d_dfa["telemetry"]["gz_per_g"], "smfc_per_g": m5d_dfa["telemetry"]["smfc_per_g"],
            "peak_30_r18": m5d_dfa["telemetry"]["peak_30_plus_r18"],
            "peak_42_r22": m5d_dfa["telemetry"]["peak_42_brf_r22"],
            "net_brf": m5d_dfa["telemetry"]["net_new_42_brf"],
            "m1b": _extract_m1b(m5d_dfa["telemetry"]),
        },
        "grandmaster_200g": {
            "wdl": m5d_gm["wdl"], "wr_pct": m5d_gm["wr_pct"],
            "paired_ci95_pct": m5d_gm["paired_ci95_pct"], "seat_skew_pp": m5d_gm["seat_skew_pp"],
            "gz_per_g": m5d_gm["telemetry"]["gz_per_g"], "smfc_per_g": m5d_gm["telemetry"]["smfc_per_g"],
            "peak_30_r18": m5d_gm["telemetry"]["peak_30_plus_r18"],
            "peak_42_r22": m5d_gm["telemetry"]["peak_42_brf_r22"],
            "net_brf": m5d_gm["telemetry"]["net_new_42_brf"],
            "m1b": _extract_m1b(m5d_gm["telemetry"]),
        },
    }
    return fs, fast_derived, m5d_sum, tail_drift_pct


# =============================================================================
# Payoff Matrix Cache, League Population & Exact LP Utilities
# =============================================================================

def _populate_league(members: Sequence[Mapping[str, Any]], dst_dir: Path, *, clean: bool = True) -> List[Dict[str, Any]]:
    if clean and dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    pop: List[Dict[str, Any]] = []
    for m in members:
        src = Path(str(m.get("src") or m["path"]))
        _assert_unmasked_ckpt(src, label=str(m["name"]))
        dst = dst_dir / f"{m['name']}.pt"
        digest = _hardlink_or_copy(src, dst)
        exp_sha = m.get("expected_sha256")
        if exp_sha and digest != str(exp_sha):
            raise RuntimeError(f"Core SHA256 mismatch for {m['name']}: got {digest}, expected {exp_sha}")
        pop.append({
            "name": str(m["name"]),
            "role": str(m["role"]),
            "path": str(src.resolve()),
            "league_path": dst.as_posix(),
            "sha256": digest,
        })
    return pop


def _import_prior_caches_for_core(
    members: Sequence[Mapping[str, Any]],
    dst_cache: PayoffMatrixCache,
    sim_hash: str,
) -> int:
    src_caches = [PayoffMatrixCache(S9_PAYOFF_CACHE), PayoffMatrixCache(S8_PAYOFF_CACHE)]
    shas = [str(m["sha256"]) for m in members]
    imported = 0
    for i in range(len(members)):
        for j in range(i + 1, len(members)):
            sa, sb = shas[i], shas[j]
            if dst_cache.has(sa, sb, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END):
                continue
            for sc in src_caches:
                r_ab = sc.get(sa, sb, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
                r_ba = sc.get(sb, sa, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
                if r_ab is not None and r_ba is not None:
                    dst_cache.put_symmetric_pair(
                        sa, sb, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END,
                        r_ab, r_ba, auto_save=False,
                    )
                    imported += 1
                    break
    dst_cache.save()
    return imported


def _ensure_league_core_22_and_cache(sim_hash: str) -> Tuple[List[Dict[str, Any]], PayoffMatrixCache, np.ndarray, Dict[Any, Any]]:
    specs_22 = _load_core_22_specs()
    pop_22 = _populate_league(specs_22, LEAGUE_CORE_22_DIR, clean=False)
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    n_imp = _import_prior_caches_for_core(pop_22, cache, sim_hash)
    if n_imp > 0:
        _log(f"[Core 22] Imported {n_imp} verified 400g core pairs from Stage-9/Stage-8 payoff caches.")
    shas_22 = [m["sha256"] for m in pop_22]
    miss = cache.missing_pairs(shas_22, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if miss:
        _log(f"[Core 22] Evaluating {len(miss)} missing pairs in 22x22 core...")
        _eval_missing_h2h_pairs_gpu(pop_22, cache, sim_hash, tag_prefix="core_22x22", seed_base=100000)
    M_22, _, _ = cache.build_matrix(shas_22, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_22 = cache.build_cells_map(shas_22, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    return pop_22, cache, M_22, cells_22


def _export_train_meta(
    pop: Sequence[Mapping[str, Any]],
    M: np.ndarray,
    cells: Mapping[Any, Any],
    weights_by_name: Mapping[str, float],
    out_path: Path,
    phase: str,
    sim_hash: str,
) -> Path:
    names = [str(m["name"]) for m in pop]
    w_arr = np.array([float(weights_by_name[nm]) for nm in names], dtype=np.float64)
    assert abs(float(w_arr.sum()) - 1.0) < 1e-9, f"{phase} weights sum={w_arr.sum()}"
    assert np.all(w_arr > 0.0), f"{phase} has non-positive weight"
    eff_sup = float(1.0 / np.sum(np.square(w_arr)))
    export_v5_payoff_json(
        out_path,
        names,
        w_arr,
        M,
        meta={
            "phase": phase,
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": "explicit_stage10_train_meta",
            "paths": {str(m["name"]): str(m["league_path"]) for m in pop},
            "roles": {str(m["name"]): str(m["role"]) for m in pop},
            "cells": cells,
            "eff_support": round(eff_sup, 4),
        },
    )
    _log(
        f"[{phase}] N={len(names)} sum={w_arr.sum():.6f} eff_sup={eff_sup:.2f} | "
        + ", ".join(f"{nm}={100.0 * weights_by_name[nm]:.2f}%" for nm in names if weights_by_name[nm] >= 0.03)
    )
    return out_path


def _import_core_m4_from_full_eval(
    subject_sha: str,
    full_eval_json: Path,
    core_shas_by_name: Mapping[str, str],
    cache: PayoffMatrixCache,
    sim_hash: str,
) -> int:
    data = _read_json(full_eval_json)
    matches = data["modules"]["m4_v5_gauntlet"]["matches"]
    imported = 0
    for opp_name, opp_sha in core_shas_by_name.items():
        if opp_name not in matches:
            continue
        m = matches[opp_name]
        w, d, l = int(m["wins"]), int(m["draws"]), int(m["losses"])
        if (w + d + l) != H2H_GAMES:
            raise ValueError(f"Expected {H2H_GAMES}g for {opp_name}, got {w + d + l}")
        tel = m.get("telemetry", {})
        ci = m.get("paired_ci95_pct") or m.get("wilson_ci95_pct") or [0.0, 100.0]
        rec_ab = {
            "w": w, "d": d, "l": l,
            "score": round(float(m["score_pct"]) / 100.0, 6),
            "ci_lo": round(float(ci[0]) / 100.0, 6),
            "ci_hi": round(float(ci[1]) / 100.0, 6),
            "avg_r": float(tel.get("avg_round", 0.0)),
            "r20_pct": float(tel.get("r20_pct", 0.0)),
            "upg_farm_p1": float(tel.get("upg_farm_p1", 0.0)),
            "net_max_20": float(tel.get("max_20_plus", 0.0)),
            "a_as_p0_wr_pct": float(m.get("as_p0_wr_pct", m["score_pct"])),
            "a_as_p1_wr_pct": float(m.get("as_p1_wr_pct", m["score_pct"])),
            "seat_skew_pp": float(m.get("seat_skew_pp", 0.0)),
            "seat_skew_z": float(m.get("seat_skew_z", 0.0)),
        }
        if "pair_scores" in m and m["pair_scores"]:
            rec_ab["seed_scores"] = list(m["pair_scores"])
        cache.put_symmetric_pair(
            subject_sha, opp_sha, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END,
            rec_ab, auto_save=False,
        )
        imported += 1
    cache.save()
    _log(f"[M4 IMPORT] Imported {imported} core 400g M4 pairs from {full_eval_json.name} (zero recompute).")
    return imported


def _eval_missing_h2h_pairs_gpu(
    population: Sequence[Mapping[str, Any]],
    cache: PayoffMatrixCache,
    sim_hash: str,
    *,
    tag_prefix: str,
    seed_base: int,
) -> int:
    shas = [str(m["sha256"]) for m in population]
    missing = cache.missing_pairs(shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if not missing:
        _log(f"[H2H:{tag_prefix}] 0 missing pairs (all cached).")
        return 0

    _log(f"[H2H:{tag_prefix}] Evaluating {len(missing)} missing 400g paired-seed mirrored Offside pairs on GPU (CUDA Graph)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    sim2real_mask = build_sim2real_obs_mask(int(V5_OBS_DIM), device, amp_dtype)

    needed = sorted({idx for pair in missing for idx in pair})
    loaded: Dict[int, Tuple[Any, Dict[str, Any]]] = {}
    for idx in needed:
        mem = population[idx]
        p = Path(str(mem.get("league_path") or mem["path"]))
        model, meta = _load_v5_for_eval(
            p, device, amp_dtype, strategy_z="", expected_sim_hash=sim_hash, allow_hash_mismatch=True
        )
        assert not bool(meta.get("forbid_subbrf_farm_p2", False)), f"Masked ckpt in Stage 10 H2H: {mem['name']}"
        loaded[idx] = (model, meta)

    PAIR_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()

    for k_idx, (i, j) in enumerate(missing, 1):
        ma, mb = population[i], population[j]
        na, nb = str(ma["name"]), str(mb["name"])
        model_a, meta_a = loaded[i]
        model_b, meta_b = loaded[j]
        pair_seed = int(seed_base + i * 100 + j)
        t0 = time.perf_counter()
        common_kwargs = dict(
            z_a=str(meta_a.get("strategy_z", "")),
            z_b=str(meta_b.get("strategy_z", "")),
            forbid_farm_a=bool(meta_a.get("forbid_farm", False)),
            forbid_farm_b=bool(meta_b.get("forbid_farm", False)),
            forbid_subbrf_farm_p2_a=False,
            forbid_subbrf_farm_p2_b=False,
            disable_reserve_a=bool(meta_a.get("disable_reserve", False)),
            disable_reserve_b=bool(meta_b.get("disable_reserve", False)),
            wait1_only_a=bool(meta_a.get("wait1_only", False)),
            wait1_only_b=bool(meta_b.get("wait1_only", False)),
            seed=pair_seed,
        )
        try:
            res = evaluate_v5_h2h_pair(
                model_a, model_b, DATA_DIR, [OFFSIDE_MAP],
                H2H_GAMES, H2H_BATCH_SIZE, H2H_FRAME_SKIP, H2H_MAX_TICKS,
                False, sim2real_mask, device, amp_dtype,
                use_cuda_graph=True,
                **common_kwargs,
            )
        except RuntimeError as exc:
            _log(f"[H2H:{tag_prefix} WARN] CUDA Graph capture failed on {na} vs {nb} ({exc}); retrying eager.")
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                gc.collect()
                torch.cuda.empty_cache()
            res = evaluate_v5_h2h_pair(
                model_a, model_b, DATA_DIR, [OFFSIDE_MAP],
                H2H_GAMES, H2H_BATCH_SIZE, H2H_FRAME_SKIP, H2H_MAX_TICKS,
                False, sim2real_mask, device, amp_dtype,
                use_cuda_graph=False,
                **common_kwargs,
            )
        if torch.cuda.is_available():
            gc.collect()
            torch.cuda.empty_cache()
        dt = time.perf_counter() - t0
        rec_ab = {
            "w": int(res["a_wins"]), "d": int(res["draws"]), "l": int(res["b_wins"]),
            "score": round(float(res["wr_pct"]) / 100.0, 6),
            "ci_lo": round(float(res["paired_ci_lo_pct"]) / 100.0, 6),
            "ci_hi": round(float(res["paired_ci_hi_pct"]) / 100.0, 6),
            "avg_r": float(res["avg_round"]),
            "r20_pct": float(res["r20_pct"]),
            "upg_farm_p1": 0.0, "net_max_20": 0.0,
            "seed_scores": list(res["pair_scores"]),
            "a_as_p0_wr_pct": float(res["a_as_p0_wr_pct"]),
            "a_as_p1_wr_pct": float(res["a_as_p1_wr_pct"]),
            "seat_skew_pp": float(res["seat_skew_pp"]),
            "seat_skew_z": float(res["seat_skew_z"]),
        }
        cache.put_symmetric_pair(
            str(ma["sha256"]), str(mb["sha256"]), sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END,
            rec_ab, auto_save=True,
        )
        _write_json_atomic(
            PAIR_EVAL_DIR / f"{tag_prefix}_{na}_vs_{nb}.json",
            {
                "timestamp_utc": _utc_now(),
                "a": na, "b": nb, "a_sha256": str(ma["sha256"]), "b_sha256": str(mb["sha256"]),
                "a_tower_encoder_mode": str(meta_a.get("tower_encoder_mode", "flat")),
                "b_tower_encoder_mode": str(meta_b.get("tower_encoder_mode", "flat")),
                "a_forbid_subbrf_farm_p2": False,
                "b_forbid_subbrf_farm_p2": False,
                "seed": pair_seed, "sim_hash": sim_hash, "mask_version": V5_MASK_VERSION, "result": res,
            },
        )
        _log(
            f"[H2H:{tag_prefix} {k_idx:2d}/{len(missing)}] {na} vs {nb}: "
            f"{res['a_wins']}-{res['draws']}-{res['b_wins']} ({res['wr_pct']:.2f}%, "
            f"paired95=[{res['paired_ci_lo_pct']:.1f},{res['paired_ci_hi_pct']:.1f}]%, "
            f"skew={res['seat_skew_pp']:+.2f}pp, avgR={res['avg_round']:.2f}, {dt:.1f}s)"
        )

    loaded.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return len(missing)


def _read_cached_h2h_summary(
    subject_sha: str,
    pop: Sequence[Mapping[str, Any]],
    opp_names: Sequence[str],
    cache: PayoffMatrixCache,
    sim_hash: str,
) -> Dict[str, Dict[str, Any]]:
    sha_by_name = {str(m["name"]): str(m["sha256"]) for m in pop}
    out: Dict[str, Dict[str, Any]] = {}
    for onm in opp_names:
        osha = sha_by_name.get(onm)
        if not osha or osha == subject_sha:
            continue
        rec = cache.get(subject_sha, osha, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
        if rec is None:
            continue
        out[onm] = {
            "wdl": f"{int(rec['w'])}-{int(rec['d'])}-{int(rec['l'])}",
            "wr_pct": round(100.0 * float(rec["score"]), 2),
            "paired_ci95_pct": [round(100.0 * float(rec["ci_lo"]), 2), round(100.0 * float(rec["ci_hi"]), 2)],
            "seat_skew_pp": round(float(rec.get("seat_skew_pp", 0.0)), 2),
        }
    return out


# =============================================================================
# Stage-10 3-Basin Canonical Constrained Minimax LP Portfolio Solver
# =============================================================================

def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _compute_pairwise_correlations(
    M: np.ndarray, names: Sequence[str], targets: Sequence[str], n_base: int = 22
) -> Dict[str, Any]:
    nb_eff = min(int(n_base), int(M.shape[1]))
    pairs: Dict[str, float] = {}
    vals: List[float] = []
    for i in range(len(targets)):
        for j in range(i + 1, len(targets)):
            na, nb = targets[i], targets[j]
            ia, ib = names.index(na), names.index(nb)
            r = _pearson_r(M[ia, :nb_eff], M[ib, :nb_eff])
            pairs[f"{na}__vs__{nb}"] = round(r, 4)
            vals.append(r)
    return {
        "n_baselines": nb_eff,
        "pairs": pairs,
        "mean_r": round(float(np.mean(vals)) if vals else 0.0, 4),
        "mean_abs_r": round(float(np.mean([abs(v) for v in vals])) if vals else 0.0, 4),
        "max_r": round(float(np.max(vals)) if vals else 0.0, 4),
        "min_r": round(float(np.min(vals)) if vals else 0.0, 4),
    }


def _solve_bounded_box_minimax_lp(
    M: np.ndarray,
    subset_indices: Sequence[int],
    farm_indices: Sequence[int],
    names: Sequence[str],
    *,
    min_w_vec: Sequence[float],
    max_w_vec: Sequence[float],
    farm_floor: float,
    farm_ceil: float,
) -> Optional[Dict[str, Any]]:
    S = [int(i) for i in subset_indices]
    ns = len(S)
    na = int(M.shape[0])
    lb = np.array([float(x) for x in min_w_vec], dtype=np.float64)
    ub = np.array([float(x) for x in max_w_vec], dtype=np.float64)
    cap_q = ub - lb
    if np.any(cap_q < -1e-9):
        return None
    cap_q = np.maximum(cap_q, 0.0)
    rem_sum = 1.0 - float(lb.sum())
    if rem_sum < -1e-9 or rem_sum > float(cap_q.sum()) + 1e-9:
        return None

    farm_set = set(int(i) for i in farm_indices)
    f_loc = [k for k, g in enumerate(S) if g in farm_set]
    lb_f = float(sum(lb[k] for k in f_loc))
    cap_f = float(sum(cap_q[k] for k in f_loc))

    q_f_lo = max(0.0, float(farm_floor) - lb_f)
    q_f_hi = float(farm_ceil) - lb_f
    if q_f_hi < -1e-9 or q_f_lo > cap_f + 1e-9 or q_f_lo > q_f_hi + 1e-9:
        return None
    use_f_lo = (0 < len(f_loc) < ns) and (q_f_lo > 1e-12)
    use_f_hi = (0 < len(f_loc) < ns) and (q_f_hi < min(rem_sum, cap_f) - 1e-12)

    M_AS = M[:, S].astype(np.float64)
    base_att = M_AS @ lb
    n_extra = int(use_f_lo) + int(use_f_hi)
    n_vars = ns + 1 + na + ns + n_extra
    n_rows = na + 1 + ns + n_extra

    c = np.zeros((n_vars,), dtype=np.float64)
    c[ns] = 1.0
    A_eq = np.zeros((n_rows, n_vars), dtype=np.float64)
    b_eq = np.zeros((n_rows,), dtype=np.float64)

    A_eq[:na, :ns] = -M_AS
    A_eq[:na, ns] = 1.0
    A_eq[:na, ns + 1 : ns + 1 + na] = -np.eye(na, dtype=np.float64)
    b_eq[:na] = 2.0 - base_att

    A_eq[na, :ns] = 1.0
    b_eq[na] = max(0.0, rem_sum)

    A_eq[na + 1 : na + 1 + ns, :ns] = np.eye(ns, dtype=np.float64)
    A_eq[na + 1 : na + 1 + ns, ns + 1 + na : ns + 1 + na + ns] = np.eye(ns, dtype=np.float64)
    b_eq[na + 1 : na + 1 + ns] = cap_q

    row_cur = na + 1 + ns
    var_cur = ns + 1 + na + ns
    if use_f_lo:
        for k in f_loc:
            A_eq[row_cur, k] = 1.0
        A_eq[row_cur, var_cur] = -1.0
        b_eq[row_cur] = q_f_lo
        row_cur += 1
        var_cur += 1
    if use_f_hi:
        for k in f_loc:
            A_eq[row_cur, k] = 1.0
        A_eq[row_cur, var_cur] = 1.0
        b_eq[row_cur] = max(0.0, q_f_hi)
        row_cur += 1
        var_cur += 1

    sol = _simplex_min_lp(c, A_eq, b_eq)
    if sol is None:
        return None

    q = np.clip(sol[:ns], 0.0, cap_q)
    p_sub = lb + q
    s_p = float(p_sub.sum())
    if s_p <= 1e-12:
        return None
    p_sub /= s_p
    f_share = float(sum(p_sub[k] for k in f_loc))
    if f_share < float(farm_floor) - 1e-5 or f_share > float(farm_ceil) + 1e-5:
        return None
    if np.any(p_sub > ub + 1e-5) or np.any(p_sub < lb - 1e-5):
        return None

    att_wrs = M_AS @ p_sub
    worst_idx = int(np.argmax(att_wrs))
    v_val = float(att_wrs[worst_idx])
    eff_sup = float(1.0 / np.sum(np.square(p_sub)))
    w_full = np.zeros((na,), dtype=np.float64)
    for k, g in enumerate(S):
        w_full[g] = float(p_sub[k])
    return {
        "minimax_attacker_wr": v_val,
        "minimax_attacker_wr_pct": round(100.0 * v_val, 4),
        "worst_attacker_idx": worst_idx,
        "worst_attacker_name": str(names[worst_idx]),
        "eff_support": eff_sup,
        "max_weight": float(np.max(p_sub)),
        "min_weight": float(np.min(p_sub)),
        "farm_share": f_share,
        "farm_share_pct": round(100.0 * f_share, 4),
        "defender_share_pct": round(100.0 * (1.0 - f_share), 4),
        "weights": w_full,
        "active_weights_by_name": {str(names[g]): float(p_sub[k]) for k, g in enumerate(S)},
        "attacker_wr_by_name": {str(names[i]): float(att_wrs[i]) for i in range(na)},
    }


def _solve_box_subset_with_eff_sup(
    M: np.ndarray,
    subset_indices: Sequence[int],
    farm_indices: Sequence[int],
    names: Sequence[str],
    *,
    min_w_vec: Sequence[float],
    max_w_cap: float,
    farm_floor: float,
    farm_ceil: float,
    min_eff_sup: float,
) -> Optional[Dict[str, Any]]:
    farm_set = set(int(i) for i in farm_indices)
    ub_init = [float(max_w_cap) if g in farm_set else min(float(max_w_cap), 1.0 - float(farm_floor)) for g in subset_indices]
    sol = _solve_bounded_box_minimax_lp(
        M, subset_indices, farm_indices, names,
        min_w_vec=min_w_vec, max_w_vec=ub_init, farm_floor=farm_floor, farm_ceil=farm_ceil,
    )
    if sol is not None and float(sol["eff_support"]) >= min_eff_sup - 1e-6:
        sol["used_farm_max_w_cap"] = float(max_w_cap)
        return sol

    n_f = sum(1 for g in subset_indices if g in farm_set)
    lo_cap = max(
        (float(farm_ceil) / max(1, n_f)) + 1e-4,
        max(float(min_w_vec[k]) for k, g in enumerate(subset_indices) if g in farm_set) + 1e-4,
    )
    if lo_cap > max_w_cap:
        return None
    ub_lo = [float(lo_cap) if g in farm_set else min(float(max_w_cap), 1.0 - float(farm_floor)) for g in subset_indices]
    sol_lo = _solve_bounded_box_minimax_lp(
        M, subset_indices, farm_indices, names,
        min_w_vec=min_w_vec, max_w_vec=ub_lo, farm_floor=farm_floor, farm_ceil=farm_ceil,
    )
    if sol_lo is None or float(sol_lo["eff_support"]) < min_eff_sup - 1e-6:
        return None
    best = sol_lo
    best["used_farm_max_w_cap"] = float(lo_cap)
    hi_cap = float(max_w_cap)
    for _ in range(18):
        mid = 0.5 * (lo_cap + hi_cap)
        ub_mid = [float(mid) if g in farm_set else min(float(max_w_cap), 1.0 - float(farm_floor)) for g in subset_indices]
        sol_mid = _solve_bounded_box_minimax_lp(
            M, subset_indices, farm_indices, names,
            min_w_vec=min_w_vec, max_w_vec=ub_mid, farm_floor=farm_floor, farm_ceil=farm_ceil,
        )
        if sol_mid is not None and float(sol_mid["eff_support"]) >= min_eff_sup - 1e-6:
            best = sol_mid
            best["used_farm_max_w_cap"] = float(mid)
            lo_cap = mid
        else:
            hi_cap = mid
    return best


def _get_canonical_vetted_farm_indices(
    pop: Sequence[Mapping[str, Any]],
    full_summaries: Mapping[str, Mapping[str, Any]],
) -> Tuple[List[int], str]:
    """
    Strictly Canonical Unrestricted Vetted Farming Mains ONLY (`sim_hash=1978f5d7, wait1_only=True,
    forbid_subbrf_farm_p2=False`): subset of `CANONICAL_FARM_CANDIDATES`!
    ZERO stale R16/R17 anchors, ZERO masked Stage-9 mains.
    """
    canon_set = set(CANONICAL_FARM_CANDIDATES)
    strict_vetted: List[int] = []
    relaxed_vetted: List[int] = []
    for i, m in enumerate(pop):
        nm = str(m["name"])
        if nm not in canon_set:
            continue
        p = Path(str(m.get("league_path") or m["path"]))
        _assert_canonical_s10_ckpt(p, label=nm, require_decoupled=nm.startswith("farm_s10_"))
        fs = full_summaries.get(nm)
        if fs is None:
            continue
        if int(fs["tier1_passed"]) >= 16 and float(fs["m4_mean_wr"]) >= 80.0:
            strict_vetted.append(i)
            relaxed_vetted.append(i)
        elif nm.startswith("farm_s10_") and int(fs["tier1_passed"]) >= 14 and float(fs["m4_mean_wr"]) >= 68.0:
            relaxed_vetted.append(i)
    if len(strict_vetted) >= 3 and any(str(pop[i]["name"]).startswith("farm_s10_") for i in strict_vetted):
        return strict_vetted, "strict_vetted(T1>=16,M4>=80%)"
    if len(relaxed_vetted) >= 3:
        return relaxed_vetted, "relaxed_s10_vetted(T1>=14,M4>=68%)"
    # Fallback: all canonical candidates present in pop
    all_c = [i for i, m in enumerate(pop) if str(m["name"]) in canon_set]
    return all_c, "all_canonical_unmasked_farmers"


def _solve_s10_final_deploy_portfolio(
    M: np.ndarray,
    pop: Sequence[Mapping[str, Any]],
    full_summaries: Mapping[str, Mapping[str, Any]],
    *,
    farm_floor: float = 0.75,
    farm_ceil: float = 0.80,
    max_w_cap: float = 0.35,
    min_eff_sup: float = 3.50,
    target_max_mean_r: float = 0.30,
) -> Dict[str, Any]:
    """
    Stage-10 3-Basin Canonical Unrestricted Deploy Portfolio Solver:
      - Strictly canonical checkpoints (`sim_hash=1978f5d7, wait1_only=True, forbid_subbrf_farm_p2=False`):
        * Farming pool: vetted members of `CANONICAL_FARM_CANDIDATES` (`FarmShare in [0.75, 0.80]`).
        * NativeDef pool: `offside_s10_defender` (`NativeDefShare in [0.20, 0.25]`).
      - Searches `N = 4` (3 farmers + defender, `min_w_farm=0.15`) and `N = 5` (4 farmers + defender,
        `min_w_farm=0.10` or fallback `0.08`), requiring `>= 1` Stage-10 `decoupled_v1` farmer,
        `max_w <= 0.35`, `eff_sup >= 3.50`.
      - Prefers portfolios achieving `mean_r <= 0.30` if within `2.0 pp` of the best Core LP,
        then minimizes exact `26x26` Core LP worst-case attacker WR% (breaking ties within `0.35 pp`
        by lower `mean_r`, then higher Stage-10 `decoupled_v1` weight).
    """
    names = [str(m["name"]) for m in pop]
    if CANONICAL_DEFENDER_NAME not in names:
        raise RuntimeError(f"Missing canonical defender {CANONICAL_DEFENDER_NAME} in population!")
    def_idx = names.index(CANONICAL_DEFENDER_NAME)
    _assert_canonical_s10_ckpt(
        Path(str(pop[def_idx].get("league_path") or pop[def_idx]["path"])),
        label=CANONICAL_DEFENDER_NAME,
        require_decoupled=True,
    )

    farm_cands, filter_mode = _get_canonical_vetted_farm_indices(pop, full_summaries)
    if len(farm_cands) < 3:
        raise RuntimeError(f"Need >= 3 canonical unmasked farmers, got {[names[i] for i in farm_cands]}")

    # Unconstrained canonical deploy LP (FarmShare in [0.75, 0.80]) across all canonical candidates
    uncon_subset = sorted(set(farm_cands) | {def_idx})
    uncon_min = [0.0 if g != def_idx else (1.0 - farm_ceil) for g in uncon_subset]
    uncon_max = [1.0 if g != def_idx else (1.0 - farm_floor) for g in uncon_subset]
    uncon_sol = _solve_bounded_box_minimax_lp(
        M, uncon_subset, farm_cands, names,
        min_w_vec=uncon_min, max_w_vec=uncon_max, farm_floor=farm_floor, farm_ceil=farm_ceil,
    )

    candidates: List[Tuple[Dict[str, Any], Dict[str, Any], List[int]]] = []
    for n_farm, farm_min_floor in ((3, 0.15), (4, 0.10), (4, 0.08)):
        if len(farm_cands) < n_farm:
            continue
        found_for_n = False
        for comb in itertools.combinations(farm_cands, n_farm):
            if not any(names[i].startswith("farm_s10_") for i in comb):
                continue
            sub = list(comb) + [def_idx]
            min_w_vec = [farm_min_floor] * n_farm + [1.0 - farm_ceil]
            sol = _solve_box_subset_with_eff_sup(
                M, sub, farm_cands, names,
                min_w_vec=min_w_vec,
                max_w_cap=max_w_cap,
                farm_floor=farm_floor,
                farm_ceil=farm_ceil,
                min_eff_sup=min_eff_sup,
            )
            if sol is None:
                continue
            ortho = _compute_pairwise_correlations(M, names, [names[i] for i in sub], n_base=22)
            candidates.append((sol, ortho, sub))
            found_for_n = True
        if n_farm == 4 and found_for_n and farm_min_floor == 0.10:
            break

    if not candidates:
        raise RuntimeError("No feasible Stage-10 3-Basin Canonical Deploy Portfolio found!")

    min_wr_any = min(float(c[0]["minimax_attacker_wr_pct"]) for c in candidates)
    low_r_cands = [
        c for c in candidates
        if float(c[1]["mean_r"]) <= target_max_mean_r + 1e-6
        and float(c[0]["minimax_attacker_wr_pct"]) <= min_wr_any + 2.0
    ]
    pool_use = low_r_cands if low_r_cands else candidates

    def _s10_weight(sol: Mapping[str, Any]) -> float:
        return sum(float(w) for k, w in sol["active_weights_by_name"].items() if k.startswith("farm_s10_"))

    # Select best from pool_use: lowest minimax WR (tie-band 0.35pp -> lowest mean_r -> highest S10 weight)
    pool_use.sort(key=lambda c: float(c[0]["minimax_attacker_wr_pct"]))
    best_wr = float(pool_use[0][0]["minimax_attacker_wr_pct"])
    near_best = [c for c in pool_use if float(c[0]["minimax_attacker_wr_pct"]) <= best_wr + 0.35]
    best_sol, best_ortho, best_sub = min(
        near_best,
        key=lambda c: (
            float(c[1]["mean_r"]),
            -_s10_weight(c[0]),
            -float(c[0]["eff_support"]),
            float(c[0]["minimax_attacker_wr_pct"]),
        ),
    )

    active_map = {str(k): float(v) for k, v in best_sol["active_weights_by_name"].items()}
    s_act = sum(active_map.values())
    active_map = {k: v / s_act for k, v in active_map.items()}
    eff_sup = float(1.0 / sum(v * v for v in active_map.values()))
    max_w_actual = max(active_map.values())
    min_w_actual = min(active_map.values())
    farm_share_actual = sum(v for k, v in active_map.items() if k != CANONICAL_DEFENDER_NAME)
    def_share_actual = active_map[CANONICAL_DEFENDER_NAME]

    # Hard invariant assertions
    assert 4 <= len(active_map) <= 5
    assert farm_floor - 1e-5 <= farm_share_actual <= farm_ceil + 1e-5
    assert (1.0 - farm_ceil) - 1e-5 <= def_share_actual <= (1.0 - farm_floor) + 1e-5
    assert max_w_actual <= max_w_cap + 1e-5
    assert eff_sup >= min_eff_sup - 1e-5
    assert any(k.startswith("farm_s10_") for k in active_map)
    for k in active_map:
        assert k in set(CANONICAL_FARM_CANDIDATES) | {CANONICAL_DEFENDER_NAME}, f"Non-canonical member leaked: {k}"

    return {
        "portfolio_type": "CANONICAL_3BASIN_UNRESTRICTED",
        "farm_filter_mode": filter_mode,
        "canonical_farm_pool": [names[i] for i in farm_cands],
        "canonical_defender": CANONICAL_DEFENDER_NAME,
        "unconstrained_canonical_deploy_lp_pct": (
            round(float(uncon_sol["minimax_attacker_wr_pct"]), 4) if uncon_sol is not None else None
        ),
        "unconstrained_canonical_worst_attacker": (
            str(uncon_sol["worst_attacker_name"]) if uncon_sol is not None else None
        ),
        "selected_names": [names[i] for i in best_sub],
        "active_weights_by_name": active_map,
        "eff_support": round(eff_sup, 6),
        "max_weight": round(max_w_actual, 6),
        "min_weight": round(min_w_actual, 6),
        "farm_share_pct": round(100.0 * farm_share_actual, 4),
        "defender_share_pct": round(100.0 * def_share_actual, 4),
        "minimax_attacker_wr": float(best_sol["minimax_attacker_wr"]),
        "minimax_attacker_wr_pct": round(100.0 * float(best_sol["minimax_attacker_wr"]), 4),
        "worst_attacker_name": str(best_sol["worst_attacker_name"]),
        "used_farm_max_w_cap": float(best_sol.get("used_farm_max_w_cap", max_w_cap)),
        "attacker_wr_by_name": dict(best_sol["attacker_wr_by_name"]),
        "orthogonality_22base": best_ortho,
    }


def _solve_and_export_lp(
    pop: Sequence[Mapping[str, Any]],
    cache: PayoffMatrixCache,
    sim_hash: str,
    full_summaries: Mapping[str, Mapping[str, Any]],
    out_json: Path,
    phase: str,
) -> Dict[str, Any]:
    names = [str(m["name"]) for m in pop]
    shas = [str(m["sha256"]) for m in pop]
    missing = cache.missing_pairs(shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if missing:
        raise RuntimeError(f"{phase}: {len(missing)} missing pairs in matrix!")
    M, _, _ = cache.build_matrix(shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells = cache.build_cells_map(shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    elig_all_mains = [i for i, m in enumerate(pop) if str(m["role"]) == "main"]
    elig_farm_mains = [i for i, m in enumerate(pop) if _is_farming_main(m)]
    canon_farm_cands, _ = _get_canonical_vetted_farm_indices(pop, full_summaries)
    canon_def_indices = [i for i, m in enumerate(pop) if str(m["name"]) == CANONICAL_DEFENDER_NAME]
    elig_canonical_deploy = sorted(set(canon_farm_cands) | set(canon_def_indices))

    dm = solve_restricted_minimax_deploy(M, eligible_indices=elig_all_mains, names=names)
    dm_farm_all = solve_restricted_minimax_deploy(M, eligible_indices=elig_farm_mains, names=names)
    dm_farm_canon = solve_restricted_minimax_deploy(M, eligible_indices=canon_farm_cands, names=names)

    # Canonical Deploy LP (FarmShare in [0.75, 0.80] across canonical unmasked farmers + offside_s10_defender)
    canon_deploy_summary: Optional[Dict[str, Any]] = None
    if canon_def_indices and canon_farm_cands:
        def_i = canon_def_indices[0]
        lb_v = [0.0 if g != def_i else 0.20 for g in elig_canonical_deploy]
        ub_v = [1.0 if g != def_i else 0.25 for g in elig_canonical_deploy]
        sol_cd = _solve_bounded_box_minimax_lp(
            M, elig_canonical_deploy, canon_farm_cands, names,
            min_w_vec=lb_v, max_w_vec=ub_v, farm_floor=0.75, farm_ceil=0.80,
        )
        if sol_cd is not None:
            canon_deploy_summary = {
                "minimax_attacker_wr_pct": round(float(sol_cd["minimax_attacker_wr_pct"]), 4),
                "worst_attacker_name": str(sol_cd["worst_attacker_name"]),
                "eff_support": round(float(sol_cd["eff_support"]), 4),
                "farm_share_pct": round(float(sol_cd["farm_share_pct"]), 4),
                "defender_share_pct": round(float(sol_cd["defender_share_pct"]), 4),
                "weights_pct": {k: round(100.0 * float(v), 4) for k, v in sol_cd["active_weights_by_name"].items() if v > 1e-4},
            }

    dm_ge75_all = solve_basin_floored_deploy_minimax(
        M,
        eligible_indices=elig_all_mains,
        basin_groups={"farming": elig_farm_mains},
        min_basin_weight=0.75,
        hard_basins=["farming"],
        max_penalty_pp=100.0,
        attacker_indices=list(range(len(pop))),
        names=names,
    )
    sym_nash = solve_symmetric_nash(M, n_boot=0)

    farm_share_all_pct = 100.0 * sum(float(w) for nm, w in dm["weights_by_name"].items() if str(nm).startswith("farm_"))
    s10_share_all_pct = 100.0 * sum(
        float(w) for nm, w in dm["weights_by_name"].items()
        if str(nm).startswith("farm_s10_") or str(nm) == CANONICAL_DEFENDER_NAME
    )

    ge75_all_summary = {
        "minimax_attacker_wr_pct": round(100.0 * float(dm_ge75_all["minimax_attacker_wr"]), 4),
        "worst_attacker_name": str(dm_ge75_all["worst_attacker_name"]),
        "eff_support": round(float(dm_ge75_all["eff_support"]), 4),
        "farming_share_pct": round(
            100.0 * sum(float(w) for nm, w in dm_ge75_all["weights_by_name"].items() if str(nm).startswith("farm_")), 4
        ),
        "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm_ge75_all["weights_by_name"].items() if v > 1e-4},
    }
    farm_only_all_summary = {
        "minimax_attacker_wr_pct": round(100.0 * float(dm_farm_all["minimax_attacker_wr"]), 4),
        "worst_attacker_name": str(dm_farm_all["worst_attacker_name"]),
        "eff_support": round(float(dm_farm_all["eff_support"]), 4),
        "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm_farm_all["weights_by_name"].items() if v > 1e-4},
    }
    farm_only_canon_summary = {
        "minimax_attacker_wr_pct": round(100.0 * float(dm_farm_canon["minimax_attacker_wr"]), 4),
        "worst_attacker_name": str(dm_farm_canon["worst_attacker_name"]),
        "eff_support": round(float(dm_farm_canon["eff_support"]), 4),
        "canonical_farm_pool": [names[i] for i in canon_farm_cands],
        "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm_farm_canon["weights_by_name"].items() if v > 1e-4},
    }
    dual_all_weights = {k: round(float(v), 8) for k, v in dm["attacker_weights_by_name"].items()}

    export_v5_payoff_json(
        out_json,
        names,
        dm["weights"],
        M,
        meta={
            "phase": phase,
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": "restricted_minimax_deploy_exact_lp",
            "paths": {str(m["name"]): str(m.get("league_path") or m["path"]) for m in pop},
            "roles": {str(m["name"]): str(m["role"]) for m in pop},
            "cells": cells,
            "symmetric_nash": sym_nash.to_dict(names),
            "farming_deploy_share_pct": round(farm_share_all_pct, 4),
            "s10_deploy_share_pct": round(s10_share_all_pct, 4),
            "canonical_deploy_75_80_lp": canon_deploy_summary,
            "constrained_ge75_farm_all_lp": ge75_all_summary,
            "farming_only_all_lp": farm_only_all_summary,
            "farming_only_canonical_lp": farm_only_canon_summary,
            "dual_attacker_weights": dual_all_weights,
        },
        deploy_minimax=dm,
    )
    cd_str = (
        f"{canon_deploy_summary['minimax_attacker_wr_pct']:.2f}% (worst={canon_deploy_summary['worst_attacker_name']}, "
        f"eff_sup={canon_deploy_summary['eff_support']:.2f}, Farm={canon_deploy_summary['farm_share_pct']:.1f}%, "
        f"Def={canon_deploy_summary['defender_share_pct']:.1f}%)"
        if canon_deploy_summary is not None else "N/A"
    )
    _log(
        f"[{phase}] Exact Core LP ({len(pop)}x{len(pop)}, {len(elig_all_mains)} mains):\n"
        f"  1) All-Main Core LP           : {100.0 * dm['minimax_attacker_wr']:.2f}% "
        f"(worst={dm['worst_attacker_name']}, eff_sup={dm['eff_support']:.2f}, Farm={farm_share_all_pct:.1f}%, S10={s10_share_all_pct:.1f}%)\n"
        f"     Weights                    : " + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm["weights_by_name"].items() if v > 1e-4) + "\n"
        f"  2) Canonical Deploy [75-80%]F : {cd_str}\n"
        + (
            "     Weights                    : " + ", ".join(f"{k}={v:.2f}%" for k, v in canon_deploy_summary["weights_pct"].items()) + "\n"
            if canon_deploy_summary is not None else ""
        )
        + f"  3) All-Mains >=75%-Farm LP    : {ge75_all_summary['minimax_attacker_wr_pct']:.2f}% "
        f"(worst={ge75_all_summary['worst_attacker_name']}, eff_sup={ge75_all_summary['eff_support']:.2f})\n"
        f"  4a) 100% Farm-Only (All)      : {farm_only_all_summary['minimax_attacker_wr_pct']:.2f}% (worst={farm_only_all_summary['worst_attacker_name']})\n"
        f"  4b) 100% Farm-Only (Canonical): {farm_only_canon_summary['minimax_attacker_wr_pct']:.2f}% (worst={farm_only_canon_summary['worst_attacker_name']})"
    )
    return {
        "names": names,
        "minimax_attacker_wr_pct": round(100.0 * float(dm["minimax_attacker_wr"]), 4),
        "worst_attacker_name": str(dm["worst_attacker_name"]),
        "eff_support": round(float(dm["eff_support"]), 4),
        "farming_deploy_share_pct": round(farm_share_all_pct, 4),
        "s10_deploy_share_pct": round(s10_share_all_pct, 4),
        "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm["weights_by_name"].items()},
        "attacker_wrs_pct": {k: round(100.0 * float(v), 4) for k, v in dm["attacker_wr_by_name"].items()},
        "dual_attacker_weights": dual_all_weights,
        "canonical_deploy_75_80_lp": canon_deploy_summary,
        "constrained_ge75_farm_all_lp": ge75_all_summary,
        "farming_only_all_lp": farm_only_all_summary,
        "farming_only_canonical_lp": farm_only_canon_summary,
        "symmetric_nash": sym_nash.to_dict(names),
        "payoff_json": str(out_json),
    }


# =============================================================================
# Step 10.0 — 22-Agent Unrestricted Active Core & 4 Stage-10 Fork Curriculums
# =============================================================================

def run_step_10_0(sim_hash: str) -> Dict[str, Any]:
    tag = "step_10_0_init"
    _log("=== STEP 10.0: 22-Agent Unrestricted Active Core Import (231/231 Pairs) & 4 Stage-10 Fork Curriculums ===")
    t0 = time.perf_counter()
    pop_22, _, M_22, _ = _ensure_league_core_22_and_cache(sim_hash)
    n_checked = _assert_league_all_unmasked(LEAGUE_CORE_22_DIR)
    assert n_checked == 22

    # Fork curriculums active from u0/u1 so critic warmup sees real R16-R28 BRFs & R12-R14 rushes!
    fork_flagship = {
        "schema": "v5_fork_stages_v1",
        "description": (
            "Stage-10.1 Flagship macro fork curriculum (active from u1): "
            "50% v2026_4 R16-R28 + 50% v2026_5 R18-R28 BRF/GZ, prob 0.35 -> 0.30 (u0..u250), held 0.30."
        ),
        "stages": [
            {
                "name": "s10_flagship_anneal",
                "start_upd": 0, "end_upd": 250, "schedule": "linear",
                "prob_start": 0.35, "prob_end": 0.30,
                "archives": [
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.50},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.50},
                ],
            },
            {
                "name": "s10_flagship_hold",
                "start_upd": 250, "end_upd": 2000, "schedule": "linear",
                "prob_start": 0.30, "prob_end": 0.30,
                "archives": [
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.50},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.50},
                ],
            },
        ],
    }
    _write_json_atomic(FORK_STAGES_FLAGSHIP_JSON, fork_flagship)

    fork_aggro = {
        "schema": "v5_fork_stages_v1",
        "description": (
            "Stage-10.2 Aggro-Punisher fork curriculum: "
            "40% v2026_8 R12-R14 Anti-Rush + 30% v2026_4 + 30% v2026_5, prob 0.35 -> 0.25 (u0..u200), held 0.25."
        ),
        "stages": [
            {
                "name": "s10_aggro_anneal",
                "start_upd": 0, "end_upd": 200, "schedule": "linear",
                "prob_start": 0.35, "prob_end": 0.25,
                "archives": [
                    {"path": FORK_ARCHIVE_V8_ANTIRUSH_TRAIN, "weight": 0.40},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.30},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.30},
                ],
            },
            {
                "name": "s10_aggro_hold",
                "start_upd": 200, "end_upd": 2000, "schedule": "linear",
                "prob_start": 0.25, "prob_end": 0.25,
                "archives": [
                    {"path": FORK_ARCHIVE_V8_ANTIRUSH_TRAIN, "weight": 0.40},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.30},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.30},
                ],
            },
        ],
    }
    _write_json_atomic(FORK_STAGES_AGGRO_JSON, fork_aggro)

    fork_defender = {
        "schema": "v5_fork_stages_v1",
        "description": (
            "Stage-10.3 Canonical Native-Offside Defender fork curriculum: "
            "70% v2026_8 R12-R14 Anti-Rush + 30% v2026_4, prob 0.25 -> 0.15 (u0..u200), held 0.15."
        ),
        "stages": [
            {
                "name": "s10_defender_anneal",
                "start_upd": 0, "end_upd": 200, "schedule": "linear",
                "prob_start": 0.25, "prob_end": 0.15,
                "archives": [
                    {"path": FORK_ARCHIVE_V8_ANTIRUSH_TRAIN, "weight": 0.70},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.30},
                ],
            },
            {
                "name": "s10_defender_hold",
                "start_upd": 200, "end_upd": 2000, "schedule": "linear",
                "prob_start": 0.15, "prob_end": 0.15,
                "archives": [
                    {"path": FORK_ARCHIVE_V8_ANTIRUSH_TRAIN, "weight": 0.70},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.30},
                ],
            },
        ],
    }
    _write_json_atomic(FORK_STAGES_DEFENDER_JSON, fork_defender)

    fork_wb = {
        "schema": "v5_fork_stages_v1",
        "description": (
            "Stage-10.5 Wave-B Closer fork curriculum: "
            "40% v2026_8 R12-R14 Anti-Rush + 30% v2026_4 + 30% v2026_5, prob 0.30 -> 0.25 (u0..u200), held 0.25."
        ),
        "stages": [
            {
                "name": "s10_wb_anneal",
                "start_upd": 0, "end_upd": 200, "schedule": "linear",
                "prob_start": 0.30, "prob_end": 0.25,
                "archives": [
                    {"path": FORK_ARCHIVE_V8_ANTIRUSH_TRAIN, "weight": 0.40},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.30},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.30},
                ],
            },
            {
                "name": "s10_wb_hold",
                "start_upd": 200, "end_upd": 2000, "schedule": "linear",
                "prob_start": 0.25, "prob_end": 0.25,
                "archives": [
                    {"path": FORK_ARCHIVE_V8_ANTIRUSH_TRAIN, "weight": 0.40},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.30},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.30},
                ],
            },
        ],
    }
    _write_json_atomic(FORK_STAGES_WB_JSON, fork_wb)

    for fp, exp_u0, u_mid, exp_mid in (
        (FORK_STAGES_FLAGSHIP_JSON, 0.35, 250, 0.30),
        (FORK_STAGES_AGGRO_JSON, 0.35, 200, 0.25),
        (FORK_STAGES_DEFENDER_JSON, 0.25, 200, 0.15),
        (FORK_STAGES_WB_JSON, 0.30, 200, 0.25),
    ):
        sched = ForkStageScheduler.from_json(fp)
        assert abs(sched.resolve(0)["fork_prob"] - exp_u0) < 1e-6
        assert abs(sched.resolve(u_mid)["fork_prob"] - exp_mid) < 1e-6
        assert abs(sched.resolve(699)["fork_prob"] - exp_mid) < 1e-6

    dt = time.perf_counter() - t0
    info = {
        "sim_hash": sim_hash,
        "cached_core_22x22_pairs": 231,
        "league_core_22_count": len(pop_22),
        "all_22_unmasked_verified": True,
        "matrix_shape": list(M_22.shape),
        "core_names": [m["name"] for m in pop_22],
        "elapsed_s": round(dt, 1),
    }
    _mark_done(tag, info)
    _log(
        f"[Step 10.0 OK] 231/231 verified 22x22 unrestricted core pairs ready (0 masked Stage-9 mains) | "
        f"league_core_22={len(pop_22)} | 4 Stage-10 fork stage JSONs validated ({dt:.1f}s)."
    )
    return info


# =============================================================================
# Shared Stage-10 Unrestricted Decoupled Main / Defender Trainer Helper
# =============================================================================

def _run_s10_agent(
    *,
    sim_hash: str,
    run_name: str,
    tag: str,
    save_dir: Path,
    league_dir: Path,
    meta_json: Path,
    fork_stages_json: Path,
    init_ckpt: Path,
    expand_from_flat: bool,
    updates: int,
    save_every: int,
    tail_start_upd: Optional[int],
    critic_warmup_updates: int,
    critic_lr: str,
    lr: str,
    lr_end: str,
    ent_coef: str,
    ent_coef_end: str,
    sub_ent_mult: str,
    type_explore_eps: Optional[str],
    type_explore_anneal_start: int,
    type_explore_anneal_end: int,
    kl_anchor_ckpt: Optional[Path],
    kl_coef: str,
    kl_anneal_end: int,
    kl_max_round: int,
    kl_ptr_coef: float,
    kl_farm_p1_bonus: float,
    kl_farm_conv_steer: float,
    seed: int,
    m5d_seed_offset: int,
    expect_wait1_split: bool,
) -> Dict[str, Any]:
    final_ckpt = save_dir / f"ckpt_u{updates}.pt"
    log_file = LOG_ROOT / f"{run_name}.log"
    if _is_done(tag) and final_ckpt.is_file():
        _log(f"[{run_name}] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _assert_unmasked_ckpt(init_ckpt, label=f"init:{init_ckpt.name}")
    n_lg = _assert_league_all_unmasked(league_dir)
    _log(
        f"=== TRAIN {run_name}: {updates}u, T=256, mode=31, K_sim=6, v4_frac=0, "
        f"forbid_subbrf_farm_p2=False (100% UNRESTRICTED), tower_encoder=decoupled_v1 "
        f"(expand_from_flat={expand_from_flat}), league={league_dir.name}({n_lg} unmasked), "
        f"init={init_ckpt.parent.name}/{init_ckpt.name}, lr={lr}->{lr_end}, ent={ent_coef}->{ent_coef_end}, "
        f"critic_warmup={critic_warmup_updates} (clr={critic_lr}), eps={type_explore_eps}, KLA={kl_coef}@U{kl_anneal_end} ==="
    )

    if not final_ckpt.is_file():
        cmd = [
            PY_EXE, "rl/train_v5.py",
            "--map-paths", OFFSIDE_MAP,
            "--map-summary-dim", "48",
            "--tower-encoder-mode", "decoupled_v1",
            "--zero-critic-farm-p2-init" if expand_from_flat else "--no-zero-critic-farm-p2-init",
            "--init-ckpt", str(init_ckpt),
            "--save-dir", str(save_dir),
            "--run-name", run_name,
            "--league-dir", str(league_dir),
            "--league-frac", "0.80",
            "--pfsp-mode", "nash",
            "--payoff-json", str(meta_json),
            "--pfsp-k-sim", "6",
            "--pfsp-switch-every", "3",
            "--no-dual-selfplay",
            "--v4-league-frac", "0",
            "--mode", "31",
            "--shaping", "0.0",
            "--sim2real",
            "--search-every", "0",
            "--wait1-only",
            "--disable-reserve",
            "--allow-hash-mismatch",
            "--num-envs", "512",
            "--rollout-steps", "256",
            "--updates", str(updates),
            "--ppo-epochs", "2",
            "--minibatches", "8",
            "--critic-warmup-updates", str(critic_warmup_updates),
            "--lr", lr,
            "--lr-end", lr_end,
            "--critic-lr", critic_lr,
            "--ent-coef", ent_coef,
            "--ent-coef-end", ent_coef_end,
            "--sub-ent-mult", sub_ent_mult,
            "--clip-coef", "0.15",
            "--target-kl", "0.015",
            "--gamma", "1.0",
            "--gae-lambda", "0.998",
            "--fork-stages-json", str(fork_stages_json),
            "--fork-include-bots",
            "--fork-burnin", "12",
            "--log-every", "10",
            "--save-every", str(save_every),
            "--seed", str(seed),
            "--log-file", str(log_file),
        ]
        if type_explore_eps is not None:
            cmd.extend([
                "--type-explore-eps", str(type_explore_eps),
                "--type-explore-eps-end", "0.0",
                "--type-explore-eps-anneal-start", str(type_explore_anneal_start),
                "--type-explore-eps-anneal-end", str(type_explore_anneal_end),
            ])
        if kl_anchor_ckpt is not None and float(kl_coef) > 0.0:
            cmd.extend([
                "--kl-anchor-ckpt", str(kl_anchor_ckpt),
                "--kl-anchor-coef", str(kl_coef),
                "--kl-anchor-coef-end", "0.0",
                "--kl-anchor-anneal-end", str(kl_anneal_end),
                "--kl-anchor-max-round", str(kl_max_round),
                "--kl-anchor-nonwait-mult", "6.0",
                "--kl-anchor-ptr-coef", str(kl_ptr_coef),
                "--kl-anchor-farm-p1-bonus", str(kl_farm_p1_bonus),
                "--kl-anchor-farm-conv-steer", str(kl_farm_conv_steer),
                "--kl-anchor-subbrf-p2-beta", "0.0",
            ])
        else:
            cmd.extend(["--kl-anchor-coef", "0.0"])

        dt = _run_cmd(cmd, desc=f"Train {run_name} ({updates}u, decoupled_v1, UNRESTRICTED)")
        keep_pts = [f"ckpt_u{updates}.pt", "latest.pt"]
        if tail_start_upd is not None:
            keep_pts.append(f"ckpt_u{tail_start_upd}.pt")
        _prune_ckpt_dir(save_dir, keep_pts)
    else:
        dt = 0.0
        _log(f"[{run_name}] {final_ckpt.name} already exists; running evaluations if needed.")

    wait1_split_verified = _verify_log_marker(log_file, WAIT1_SPLIT_LOG_MARKER, "WAIT1_SPLIT", required=expect_wait1_split)
    _verify_log_absent(log_file, FORBID_SUBBRF_TRUE_MARKER, "UNRESTRICTED_PURE_RL")
    if expand_from_flat:
        _verify_log_marker(log_file, TOWER_ENC_EXPAND_MARKER, "DECOUPLED_EXPAND", required=True)
    ckpt_audit = _assert_canonical_s10_ckpt(final_ckpt, label=run_name, require_decoupled=True)

    # Efficiency Upgrade #3: Run --tier fast ONLY at pure-RL tail start (u250 / u200)
    tail_probe: Optional[Dict[str, Any]] = None
    tail_base_m20: Optional[float] = None
    if tail_start_upd is not None:
        tail_ckpt = save_dir / f"ckpt_u{tail_start_upd}.pt"
        if not tail_ckpt.is_file():
            raise FileNotFoundError(f"Expected tail-start checkpoint missing: {tail_ckpt}")
        rep_tail = eval_offside_suite(tail_ckpt, "fast", f"{run_name}_u{tail_start_upd:04d}_fast")
        tail_probe = _extract_fast_summary(rep_tail)
        tail_base_m20 = float(tail_probe["max_20_plus"])
        tm1b = tail_probe["m1b"]
        _log(
            f"[{run_name} U{tail_start_upd} TAIL BASELINE] Fast={tail_probe['fast_passed']}/{tail_probe['fast_total']} | "
            f"EF={tail_probe['early_farm_pct']:.1f}% Max20={tail_probe['max_20_plus']:.3f} Conv={tail_probe['conv_ratio']:.3f} "
            f"1st20={tail_probe['first_20_r']:.2f}R Peak30={tail_probe['peak_30_r18']:.2f} | "
            f"w01_11={tm1b['upg_f_wasted_01_11']} w21_31={tm1b['upg_f_wasted_21_31']} "
            f"VB={tm1b['upg_f_vb_x2']} Bank={tm1b['upg_f_bank_x3']} BIA={tm1b['upg_f_bia_x4']} | "
            f"DfaRef={tail_probe['dfa_ref_wr']:.1f}% R13={tail_probe['r13_pun_wr']:.1f}% "
            f"M4={tail_probe['m4_mean_wr']:.1f}% M5={tail_probe['m5_randlock_wr']:.1f}%"
        )

    # Full audit + M5d at final update (zero duplicate fast eval!)
    full_stem = f"{run_name}_u{updates:04d}_full"
    fs, fd, m5d_s, tail_drift = _run_full_audit_bundle(
        run_name, final_ckpt, full_stem, tail_base_m20, m5d_seed_offset
    )

    info = {
        "sim_hash": sim_hash,
        "run_name": run_name,
        "forbid_subbrf_farm_p2": False,
        "tower_encoder_mode": "decoupled_v1",
        "expand_from_flat": expand_from_flat,
        "ckpt_audit": ckpt_audit,
        "init_ckpt": str(init_ckpt),
        "kl_anchor_ckpt": str(kl_anchor_ckpt) if kl_anchor_ckpt is not None else None,
        "train_meta_json": str(meta_json),
        "fork_stages_json": str(fork_stages_json),
        "wait1_split_verified": wait1_split_verified,
        "train_elapsed_s": round(dt, 1),
        "final_ckpt": str(final_ckpt.resolve()),
        "final_sha256": sha256_file(final_ckpt),
        "tail_start_update": tail_start_upd,
        "final_update": updates,
        "tail_probe": tail_probe,
        "tail_max20_drift_pct": tail_drift,
        "full_json": str((LOG_ROOT / f"{full_stem}.json").resolve()),
        "full_summary": fs,
        "fast_derived_final": fd,
        "m5d_summary": m5d_s,
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 10.1 — Wave-A Main #1: farm_s10_flagship (750u)
# =============================================================================

def run_step_10_1_flagship(sim_hash: str) -> Dict[str, Any]:
    pop_22, _, M_22, cells_22 = _ensure_league_core_22_and_cache(sim_hash)
    names_22 = [m["name"] for m in pop_22]
    # Explicit curated weights over league_core_22 (sum explicit = 0.86, remaining 11 uniform = 0.14)
    w22 = _build_exact_weights(
        names_22,
        {
            "exp_farm8_self": 0.14,
            "exp_farm9_self": 0.10,
            "exp_farm8_cross": 0.10,
            "exp_farm9_cross": 0.08,
            "exp_farm7_cross": 0.08,
            "farm_s7_wB": 0.10,
            "farm_s8_wB": 0.08,
            "farm_s8_jugg_tempo": 0.06,
            "r17_s1_gen": 0.04,
            "r17_s3_tempo_jugg": 0.04,
            "r16_s6_counter_b": 0.04,
        },
    )
    meta_json = _export_train_meta(
        pop_22, M_22, cells_22, w22,
        LOG_ROOT / "meta_s10_flagship.json",
        "offside_farm_s10_flagship_train_meta",
        sim_hash,
    )
    init_ck = S8_CKPT_ROOT / "farm_s8_flagship" / "ckpt_u750.pt"
    return _run_s10_agent(
        sim_hash=sim_hash,
        run_name="farm_s10_flagship",
        tag="step_10_1_farm_s10_flagship",
        save_dir=FLAGSHIP_SAVE_DIR,
        league_dir=LEAGUE_CORE_22_DIR,
        meta_json=meta_json,
        fork_stages_json=FORK_STAGES_FLAGSHIP_JSON,
        init_ckpt=init_ck,
        expand_from_flat=True,
        updates=750,
        save_every=250,
        tail_start_upd=250,
        critic_warmup_updates=60,
        critic_lr="8e-4",
        lr="5.5e-5",
        lr_end="1.8e-5",
        ent_coef="0.0020",
        ent_coef_end="0.0003",
        sub_ent_mult="0.25",
        type_explore_eps="0.015",
        type_explore_anneal_start=60,
        type_explore_anneal_end=250,
        kl_anchor_ckpt=init_ck,
        kl_coef="0.015",
        kl_anneal_end=250,
        kl_max_round=18,
        kl_ptr_coef=1.5,
        kl_farm_p1_bonus=2.0,
        kl_farm_conv_steer=1.2,
        seed=10101,
        m5d_seed_offset=0,
        expect_wait1_split=True,
    )


# =============================================================================
# Step 10.2 — Wave-A Main #2: farm_s10_aggro_punisher (750u)
# =============================================================================

def run_step_10_2_aggro_punisher(sim_hash: str) -> Dict[str, Any]:
    pop_22, _, M_22, cells_22 = _ensure_league_core_22_and_cache(sim_hash)
    flag_ck = FLAGSHIP_SAVE_DIR / "ckpt_u750.pt"
    if not flag_ck.is_file():
        raise FileNotFoundError(f"Missing farm_s10_flagship ckpt for league_core_23: {flag_ck}")

    members_23_spec = [{"name": m["name"], "role": m["role"], "src": m["path"]} for m in pop_22] + [
        {"name": "farm_s10_flagship", "role": "main", "src": str(flag_ck.resolve())},
    ]
    pop_23 = _populate_league(members_23_spec, LEAGUE_CORE_23_DIR, clean=True)
    names_23 = [m["name"] for m in pop_23]
    M_23 = np.full((23, 23), 0.5, dtype=np.float64)
    M_23[:22, :22] = M_22

    # Explicit sum = 0.92, remaining 15 core agents = 0.08 uniform
    w23 = _build_exact_weights(
        names_23,
        {
            "exp_farm9_self": 0.22,
            "exp_farm9_cross": 0.22,
            "exp_farm8_self": 0.12,
            "farm_s7_wB": 0.10,
            "exp_farm7_cross": 0.08,
            "exp_farm8_cross": 0.08,
            "farm_s10_flagship": 0.06,
            "r16_s6_counter_b": 0.04,
        },
    )
    meta_json = _export_train_meta(
        pop_23, M_23, cells_22, w23,
        LOG_ROOT / "meta_s10_aggro_punisher.json",
        "offside_farm_s10_aggro_punisher_train_meta",
        sim_hash,
    )
    init_ck = S8_CKPT_ROOT / "farm_s8_wB" / "ckpt_u750.pt"
    anchor_ck = S8_CKPT_ROOT / "farm_s8_jugg_tempo" / "ckpt_u750.pt"
    return _run_s10_agent(
        sim_hash=sim_hash,
        run_name="farm_s10_aggro_punisher",
        tag="step_10_2_farm_s10_aggro_punisher",
        save_dir=AGGRO_SAVE_DIR,
        league_dir=LEAGUE_CORE_23_DIR,
        meta_json=meta_json,
        fork_stages_json=FORK_STAGES_AGGRO_JSON,
        init_ckpt=init_ck,
        expand_from_flat=True,
        updates=750,
        save_every=200,
        tail_start_upd=200,
        critic_warmup_updates=60,
        critic_lr="8e-4",
        lr="6.0e-5",
        lr_end="2.0e-5",
        ent_coef="0.0025",
        ent_coef_end="0.0003",
        sub_ent_mult="0.25",
        type_explore_eps="0.015",
        type_explore_anneal_start=60,
        type_explore_anneal_end=200,
        kl_anchor_ckpt=anchor_ck,
        kl_coef="0.018",
        kl_anneal_end=200,
        kl_max_round=10,
        kl_ptr_coef=1.0,
        kl_farm_p1_bonus=1.5,
        kl_farm_conv_steer=0.0,
        seed=10202,
        m5d_seed_offset=200,
        expect_wait1_split=True,
    )


# =============================================================================
# Step 10.3 — Wave-A Main #3: offside_s10_defender (500u)
# =============================================================================

def run_step_10_3_defender(sim_hash: str) -> Dict[str, Any]:
    pop_22, _, M_22, cells_22 = _ensure_league_core_22_and_cache(sim_hash)
    flag_ck = FLAGSHIP_SAVE_DIR / "ckpt_u750.pt"
    aggro_ck = AGGRO_SAVE_DIR / "ckpt_u750.pt"
    if not flag_ck.is_file() or not aggro_ck.is_file():
        raise FileNotFoundError("Missing Wave-A farmer ckpt(s) required for league_core_24.")

    members_24_spec = [{"name": m["name"], "role": m["role"], "src": m["path"]} for m in pop_22] + [
        {"name": "farm_s10_flagship", "role": "main", "src": str(flag_ck.resolve())},
        {"name": "farm_s10_aggro_punisher", "role": "main", "src": str(aggro_ck.resolve())},
    ]
    pop_24 = _populate_league(members_24_spec, LEAGUE_CORE_24_DIR, clean=True)
    names_24 = [m["name"] for m in pop_24]
    M_24 = np.full((24, 24), 0.5, dtype=np.float64)
    M_24[:22, :22] = M_22

    # Explicit sum = 0.94, remaining 17 core agents = 0.06 uniform
    w24 = _build_exact_weights(
        names_24,
        {
            "exp_farm9_cross": 0.24,
            "exp_farm7_cross": 0.22,
            "exp_farm9_self": 0.16,
            "exp_farm8_self": 0.12,
            "exp_farm8_cross": 0.08,
            "farm_s10_flagship": 0.06,
            "farm_s10_aggro_punisher": 0.06,
        },
    )
    meta_json = _export_train_meta(
        pop_24, M_24, cells_22, w24,
        LOG_ROOT / "meta_s10_defender.json",
        "offside_s10_defender_train_meta",
        sim_hash,
    )
    init_ck = S8_CKPT_ROOT / "league_core_20" / "r16_s6_counter_b.pt"
    return _run_s10_agent(
        sim_hash=sim_hash,
        run_name=CANONICAL_DEFENDER_NAME,
        tag="step_10_3_offside_s10_defender",
        save_dir=DEFENDER_SAVE_DIR,
        league_dir=LEAGUE_CORE_24_DIR,
        meta_json=meta_json,
        fork_stages_json=FORK_STAGES_DEFENDER_JSON,
        init_ckpt=init_ck,
        expand_from_flat=True,
        updates=500,
        save_every=250,
        tail_start_upd=None,
        critic_warmup_updates=50,
        critic_lr="8e-4",
        lr="7.0e-5",
        lr_end="2.0e-5",
        ent_coef="0.0020",
        ent_coef_end="0.0004",
        sub_ent_mult="0.25",
        type_explore_eps=None,
        type_explore_anneal_start=0,
        type_explore_anneal_end=0,
        kl_anchor_ckpt=None,
        kl_coef="0.0",
        kl_anneal_end=0,
        kl_max_round=0,
        kl_ptr_coef=0.0,
        kl_farm_p1_bonus=0.0,
        kl_farm_conv_steer=0.0,
        seed=10303,
        m5d_seed_offset=400,
        expect_wait1_split=True,
    )


# =============================================================================
# Exploiter Trainer & Mixture Eval Helpers (100% UNRESTRICTED + decoupled_v1)
# =============================================================================

def _train_s10_exploiter(
    *,
    ename: str,
    init_ckpt: str,
    init_from: str,
    league_dir: Path,
    port_json: Path,
    updates: int,
    seed: int,
    e_tag: str,
    expect_wait1_split: bool,
) -> Dict[str, Any]:
    save_dir = CKPT_ROOT / ename
    latest_pt = save_dir / "latest.pt"
    log_file = LOG_ROOT / f"{ename}.log"
    if _is_done(e_tag) and latest_pt.is_file():
        _log(f"[EXPLOITER CACHED] {ename} already trained; skipping.")
        return _read_json(_done_path(e_tag))

    init_meta = _assert_unmasked_ckpt(Path(init_ckpt), label=f"exp_init:{init_from}")
    expand_from_flat = str(init_meta.get("tower_encoder_mode") or "flat") == "flat"
    _assert_league_all_unmasked(league_dir)

    dt = _run_cmd(
        [
            PY_EXE, "rl/train_v5.py",
            "--map-paths", OFFSIDE_MAP,
            "--map-summary-dim", "48",
            "--tower-encoder-mode", "decoupled_v1",
            "--zero-critic-farm-p2-init" if expand_from_flat else "--no-zero-critic-farm-p2-init",
            "--init-ckpt", init_ckpt,
            "--save-dir", str(save_dir),
            "--run-name", ename,
            "--league-dir", str(league_dir),
            "--league-frac", "1.0",
            "--pfsp-mode", "nash",
            "--payoff-json", str(port_json),
            "--pfsp-k-sim", "5",
            "--pfsp-switch-every", "3",
            "--no-dual-selfplay",
            "--v4-league-frac", "0",
            "--mode", "28",
            "--shaping", "0.0",
            "--kl-anchor-coef", "0.0",
            "--sim2real",
            "--search-every", "0",
            "--wait1-only",
            "--disable-reserve",
            "--allow-hash-mismatch",
            "--num-envs", "512",
            "--rollout-steps", "256",
            "--updates", str(updates),
            "--ppo-epochs", "2",
            "--minibatches", "8",
            "--critic-warmup-updates", "15",
            "--lr", "2.0e-4",
            "--lr-end", "3.0e-5",
            "--critic-lr", "5e-4",
            "--actor-adam-eps", "1e-7",
            "--ent-coef", "0.004",
            "--ent-coef-end", "0.0005",
            "--sub-ent-mult", "0.10",
            "--clip-coef", "0.15",
            "--target-kl", "0.02",
            "--gamma", "1.0",
            "--gae-lambda", "0.995",
            "--exploiter-early-stop-wr", "0.94",
            "--exploiter-early-stop-min-upd", "250",
            "--exploiter-early-stop-streak", "50",
            "--log-every", "10",
            "--save-every", str(updates),
            "--seed", str(seed),
            "--log-file", str(log_file),
        ],
        desc=f"Train {updates}u Exploiter {ename} (mode=28, K_sim=5, decoupled_v1, init={init_from}, UNRESTRICTED)",
    )
    _prune_ckpt_dir(save_dir, ("latest.pt",))
    split_active = _verify_log_marker(log_file, WAIT1_SPLIT_LOG_MARKER, "WAIT1_SPLIT", required=expect_wait1_split)
    _verify_log_absent(log_file, FORBID_SUBBRF_TRUE_MARKER, f"UNRESTRICTED_{ename}")
    ckpt_audit = _assert_canonical_s10_ckpt(latest_pt, label=ename, require_decoupled=True)

    hyg = check_exploiter_hygiene(log_file, skip_warmup_updates=15)
    es_info = _inspect_early_stop(latest_pt, log_file)
    ei = {
        "name": ename,
        "init_from": init_from,
        "updates_budget": int(updates),
        "seed": int(seed),
        "forbid_subbrf_farm_p2": False,
        "tower_encoder_mode": "decoupled_v1",
        "ckpt_audit": ckpt_audit,
        "wait1_split_active": split_active,
        "early_stop_config": {"wr": 0.94, "min_upd": 250, "streak": 50},
        "early_stop": es_info,
        "train_elapsed_s": round(dt, 1),
        "latest_pt": str(latest_pt.resolve()),
        "sha256": sha256_file(latest_pt),
        "hygiene": hyg,
    }
    _mark_done(e_tag, ei)
    _log(
        f"[EXPLOITER DONE] {ename}: healthy={hyg['healthy']} early_stopped={es_info['early_stopped']} "
        f"(u={es_info['early_stop_upd']}) u100={hyg['u100_wr_pct']}% peak={hyg['peak_wr_pct']}%@U{hyg['peak_wr_upd']} "
        f"final={hyg['final_wr_pct']}%@U{hyg['final_upd']} avgR={hyg['final_avg_r']}"
    )
    return ei


def _eval_exploiter_mixture(
    exp_name: str,
    exp_ckpt: Path,
    targets: Sequence[Mapping[str, Any]],
    port_w_map: Mapping[str, float],
    cache: PayoffMatrixCache,
    sim_hash: str,
    boot_seed: int,
) -> Dict[str, Any]:
    e_sha = sha256_file(exp_ckpt)
    ps_d: Dict[str, float] = {}
    wdl_d: Dict[str, Tuple[int, int, int]] = {}
    ss_d: Dict[str, List[float]] = {}
    skew_d: Dict[str, float] = {}
    ci_d: Dict[str, List[float]] = {}
    all_ss = True
    for tm in targets:
        tnm = str(tm["name"])
        rec = cache.get(e_sha, str(tm["sha256"]), sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
        assert rec is not None
        ps_d[tnm] = float(rec["score"])
        wdl_d[tnm] = (int(rec["w"]), int(rec["d"]), int(rec["l"]))
        skew_d[tnm] = float(rec.get("seat_skew_pp", 0.0))
        ci_d[tnm] = [round(100.0 * float(rec["ci_lo"]), 2), round(100.0 * float(rec["ci_hi"]), 2)]
        if rec.get("seed_scores"):
            ss_d[tnm] = [float(x) for x in rec["seed_scores"]]
        else:
            all_ss = False
    ev = evaluate_exploiter_vs_nash_mixture(
        ps_d, dict(port_w_map),
        seed_scores_by_member=(ss_d if all_ss else None),
        member_wdl=wdl_d,
        n_boot=5000, seed=boot_seed, gate_threshold=0.75, stretch_threshold=0.68,
    )
    ev["per_member_seat_skew_pp"] = skew_d
    ev["per_member_wdl"] = {k: f"{v[0]}-{v[1]}-{v[2]}" for k, v in wdl_d.items()}
    ev["per_member_ci95_pct"] = ci_d
    _log(
        f"[M6 Mixture] {exp_name}: mix_wr={ev['mixture_wr_pct']:.2f}% "
        f"CI95=[{ev['ci_lo_pct']:.1f},{ev['ci_hi_pct']:.1f}]% | "
        f"per_member=" + ", ".join(
            f"{k}:{wdl_d[k][0]}-{wdl_d[k][1]}-{wdl_d[k][2]}({v['wr_pct']:.2f}%, skew={skew_d[k]:+.2f}pp)"
            for k, v in ev["per_member"].items()
        )
    )
    return ev


def _export_portfolio_payoff_json(
    pop: Sequence[Mapping[str, Any]],
    active_w: Mapping[str, float],
    cache: PayoffMatrixCache,
    sim_hash: str,
    league_dir: Path,
    out_json: Path,
    phase: str,
    extra_meta: Mapping[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    targets_raw = [dict(m) for m in pop if str(m["name"]) in active_w]
    targets = _populate_league(targets_raw, league_dir, clean=True)
    t_names = [m["name"] for m in targets]
    t_shas = [m["sha256"] for m in targets]
    M_sub, _, _ = cache.build_matrix(t_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_sub = cache.build_cells_map(t_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    w_arr = np.array([float(active_w[nm]) for nm in t_names], dtype=np.float64)
    w_arr /= float(w_arr.sum())
    w_map = {nm: float(w) for nm, w in zip(t_names, w_arr.tolist())}
    meta = {
        "phase": phase,
        "sim_hash": sim_hash,
        "mask_version": V5_MASK_VERSION,
        "games_per_pair": H2H_GAMES,
        "paths": {m["name"]: m["league_path"] for m in targets},
        "roles": {m["name"]: str(m["role"]) for m in targets},
        "forbid_subbrf_farm_p2_by_member": {m["name"]: False for m in targets},
        "cells": cells_sub,
        **dict(extra_meta),
    }
    export_v5_payoff_json(out_json, t_names, w_arr, M_sub, meta=meta)
    return targets, w_map


# =============================================================================
# Step 10.4 — Wave-A 25x25 Core LP + R1.5 Portfolio + R1.5 Mini-Exploiters
# =============================================================================

def run_step_10_4_wave_a_lp_and_r15(sim_hash: str) -> Dict[str, Any]:
    tag = "step_10_4_wave_a_25x25_r15"
    if _is_done(tag):
        _log("[Step 10.4 Wave-A 25x25 & R1.5] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 10.4: Wave-A 25x25 Active Core LP (69 new pairs) + R1.5 75/25 Portfolio + 2x300u Mini-Exploiters ===")
    t0 = time.perf_counter()
    s101 = _read_json(_done_path("step_10_1_farm_s10_flagship"))
    s102 = _read_json(_done_path("step_10_2_farm_s10_aggro_punisher"))
    s103 = _read_json(_done_path("step_10_3_offside_s10_defender"))
    pop_22, cache, _, _ = _ensure_league_core_22_and_cache(sim_hash)
    core_shas = {m["name"]: m["sha256"] for m in pop_22}

    wave_a_items = [
        ("farm_s10_flagship", Path(s101["final_ckpt"]), Path(s101["full_json"]), s101["full_summary"]),
        ("farm_s10_aggro_punisher", Path(s102["final_ckpt"]), Path(s102["full_json"]), s102["full_summary"]),
        (CANONICAL_DEFENDER_NAME, Path(s103["final_ckpt"]), Path(s103["full_json"]), s103["full_summary"]),
    ]

    pop_25: List[Dict[str, Any]] = [dict(m) for m in pop_22]
    wave_a_fs: Dict[str, Dict[str, Any]] = {}
    for nm, ck, fj, fs in wave_a_items:
        ck_sha = sha256_file(ck)
        _import_core_m4_from_full_eval(ck_sha, fj, core_shas, cache, sim_hash)
        pop_25.append({"name": nm, "role": "main", "path": str(ck.resolve()), "sha256": ck_sha})
        wave_a_fs[nm] = fs

    n_eval = _eval_missing_h2h_pairs_gpu(pop_25, cache, sim_hash, tag_prefix="wave_a_25x25", seed_base=1030000)

    merged_fs = {**_load_prior_full_summaries(), **wave_a_fs}
    lp25 = _solve_and_export_lp(
        pop_25, cache, sim_hash, merged_fs, LOG_ROOT / "payoff_25x25_lp.json", "offside_farm_s10_25x25_lp"
    )

    shas_25 = [str(m["sha256"]) for m in pop_25]
    names_25 = [str(m["name"]) for m in pop_25]
    M_25, _, _ = cache.build_matrix(shas_25, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    # R1.5 Portfolio (75% Unrestricted Farm / 25% Canonical NativeDef):
    # Default: farm_s10_flagship 25% + farm_s10_aggro_punisher 30% + farm_s8_wB 20% + offside_s10_defender 25%.
    # Guard: if flagship or aggro_punisher is unexpectedly weak (M4 < 65%), fall back to canonical 75/25 minimax LP.
    flag_ok = float(wave_a_fs["farm_s10_flagship"]["m4_mean_wr"]) >= 65.0
    aggro_ok = float(wave_a_fs["farm_s10_aggro_punisher"]["m4_mean_wr"]) >= 65.0
    if flag_ok and aggro_ok:
        r15_w = {
            "farm_s10_flagship": 0.25,
            "farm_s10_aggro_punisher": 0.30,
            "farm_s8_wB": 0.20,
            CANONICAL_DEFENDER_NAME: 0.25,
        }
        r15_mode = "specified_75_25_canonical"
    else:
        _log(f"[R1.5 WARN] Wave-A M4 guard triggered (flag_ok={flag_ok}, aggro_ok={aggro_ok}); solving canonical 75/25 minimax LP.")
        port_fb = _solve_s10_final_deploy_portfolio(M_25, pop_25, merged_fs, farm_floor=0.75, farm_ceil=0.75)
        r15_w = dict(port_fb["active_weights_by_name"])
        r15_mode = "adaptive_75_25_canonical_lp"

    # Compute R1.5 25x25 Core LP & orthogonality
    w_vec_25 = np.zeros((25,), dtype=np.float64)
    for k, v in r15_w.items():
        w_vec_25[names_25.index(k)] = float(v)
    att_wrs_r15 = M_25 @ w_vec_25
    worst_i_r15 = int(np.argmax(att_wrs_r15))
    r15_core_lp_pct = round(100.0 * float(att_wrs_r15[worst_i_r15]), 2)
    r15_worst_att = names_25[worst_i_r15]
    r15_eff_sup = round(float(1.0 / sum(v * v for v in r15_w.values())), 4)
    r15_ortho = _compute_pairwise_correlations(M_25, names_25, list(r15_w.keys()), n_base=22)

    r15_port_json = LOG_ROOT / "r15_deploy_portfolio_s10.json"
    r15_targets, r15_w_map = _export_portfolio_payoff_json(
        pop_25, r15_w, cache, sim_hash, M6_R15_LEAGUE_DIR, r15_port_json,
        "offside_farm_s10_r15_deploy_portfolio",
        extra_meta={
            "solver": r15_mode,
            "eff_support": r15_eff_sup,
            "core_25x25_worst_attacker": r15_worst_att,
            "core_25x25_worst_wr_pct": r15_core_lp_pct,
            "orthogonality_22base": r15_ortho,
        },
    )
    _log(
        f"[R1.5 Portfolio ({r15_mode})] eff_sup={r15_eff_sup:.3f} | 25x25 worst={r15_worst_att} ({r15_core_lp_pct:.2f}%) | "
        f"mean_r={r15_ortho['mean_r']:+.3f} | "
        + ", ".join(f"{k}={100.0 * v:.1f}%" for k, v in r15_w_map.items())
    )

    expect_split = _has_wait1_false_ckpt(r15_targets)
    exp_specs = [
        {"name": "exp_farm10a_self",  "init_ckpt": str((FLAGSHIP_SAVE_DIR / "ckpt_u750.pt").resolve()), "init_from": "farm_s10_flagship", "seed": 10411},
        {"name": "exp_farm10a_cross", "init_ckpt": str((DEFENDER_SAVE_DIR / "ckpt_u500.pt").resolve()), "init_from": CANONICAL_DEFENDER_NAME, "seed": 10412},
    ]
    exp_info: Dict[str, Any] = {}
    for es in exp_specs:
        exp_info[es["name"]] = _train_s10_exploiter(
            ename=es["name"],
            init_ckpt=es["init_ckpt"],
            init_from=es["init_from"],
            league_dir=M6_R15_LEAGUE_DIR,
            port_json=r15_port_json,
            updates=300,
            seed=es["seed"],
            e_tag=f"r15_train_{es['name']}",
            expect_wait1_split=expect_split,
        )

    diag_pop = list(r15_targets) + [
        {
            "name": es["name"], "role": "exploiter",
            "path": str((CKPT_ROOT / es["name"] / "latest.pt").resolve()),
            "sha256": sha256_file(CKPT_ROOT / es["name"] / "latest.pt"),
        }
        for es in exp_specs
    ]
    _eval_missing_h2h_pairs_gpu(diag_pop, cache, sim_hash, tag_prefix="r15_mini_vs_r15port", seed_base=1035000)

    mix_diag: Dict[str, Any] = {}
    for es in exp_specs:
        ename = es["name"]
        mix_diag[ename] = _eval_exploiter_mixture(
            ename, CKPT_ROOT / ename / "latest.pt", r15_targets, r15_w_map, cache, sim_hash, boot_seed=103599,
        )

    key_opps = (
        "exp_farm9_self", "exp_farm9_cross", "exp_farm8_self", "exp_farm8_cross",
        "exp_farm7_cross", "exp_farm6_cross", "exp_farm5_cross",
        "farm_s7_wB", "farm_s8_wB", "farm_s8_flagship", "farm_s8_jugg_tempo",
        "r17_s1_gen", "r17_s3_tempo_jugg", "r16_s6_counter_b",
        "farm_s10_flagship", "farm_s10_aggro_punisher", CANONICAL_DEFENDER_NAME,
    )
    wave_a_h2h_cached = {
        nm: _read_cached_h2h_summary(sha256_file(ck), pop_25, key_opps, cache, sim_hash)
        for nm, ck, _, _ in wave_a_items
    }

    dt = time.perf_counter() - t0
    info = {
        "sim_hash": sim_hash,
        "pop_25": pop_25,
        "h2h_pairs_evaluated": n_eval,
        "lp_25x25": lp25,
        "wave_a_h2h_cached_400g": wave_a_h2h_cached,
        "r15_portfolio_mode": r15_mode,
        "r15_portfolio_json": str(r15_port_json),
        "r15_weights": r15_w_map,
        "r15_eff_support": r15_eff_sup,
        "r15_core_25x25_worst_attacker": r15_worst_att,
        "r15_core_25x25_worst_wr_pct": r15_core_lp_pct,
        "r15_orthogonality_22base": r15_ortho,
        "exp_train_info": exp_info,
        "mini_mix_vs_r15_portfolio": mix_diag,
        "elapsed_s": round(dt, 1),
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 10.5 — Wave-B Closer (farm_s10_wB, 700u) + Full Audit + 26x26 LP
# =============================================================================

def run_step_10_5_wave_b_26x26(sim_hash: str) -> Dict[str, Any]:
    tag = "step_10_5_wave_b_26x26"
    if _is_done(tag):
        _log("[Step 10.5 Wave-B & 26x26] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 10.5: Wave-B Closer farm_s10_wB (700u = 200u warmup/anchor + 500u pure-RL tail) + 26x26 LP ===")
    t0 = time.perf_counter()
    s101 = _read_json(_done_path("step_10_1_farm_s10_flagship"))
    s102 = _read_json(_done_path("step_10_2_farm_s10_aggro_punisher"))
    s103 = _read_json(_done_path("step_10_3_offside_s10_defender"))
    s104 = _read_json(_done_path("step_10_4_wave_a_25x25_r15"))

    pop_25: List[Dict[str, Any]] = list(s104["pop_25"])
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    prior_fs = _load_prior_full_summaries()

    # Select best Wave-A vetted unrestricted farmer in {farm_s10_aggro_punisher, farm_s10_flagship}
    # by combined M4 + M5d + R1.5 survival (100 - max_exp_wr_vs_member)
    mix_r15 = s104["mini_mix_vs_r15_portfolio"]
    cand_rows: List[Tuple[float, str, Path, Dict[str, float]]] = []
    for cnm, s_data in (("farm_s10_aggro_punisher", s102), ("farm_s10_flagship", s101)):
        fs = s_data["full_summary"]
        m5d = s_data["m5d_summary"]
        m4_wr = float(fs["m4_mean_wr"])
        m5d_mean = 0.5 * (float(m5d["dfaref_200g"]["wr_pct"]) + float(m5d["grandmaster_200g"]["wr_pct"]))
        r15_surv = 100.0 - max(
            float(mix_r15["exp_farm10a_self"]["per_member"].get(cnm, {}).get("wr_pct", 50.0)),
            float(mix_r15["exp_farm10a_cross"]["per_member"].get(cnm, {}).get("wr_pct", 50.0)),
        )
        t1_bonus = 10.0 if int(fs["tier1_passed"]) >= 16 else 0.0
        combined = m4_wr + 0.5 * m5d_mean + r15_surv + t1_bonus
        cand_rows.append((
            combined, cnm, Path(s_data["final_ckpt"]),
            {"tier1": int(fs["tier1_passed"]), "m4": round(m4_wr, 2), "m5d_mean": round(m5d_mean, 2), "r15_surv": round(r15_surv, 2), "score": round(combined, 2)},
        ))
    _, wb_init_name, wb_init_ckpt, wb_init_stats = max(cand_rows, key=lambda x: x[0])
    _log(f"[Wave-B Init Selection] Selected {wb_init_name} ({wb_init_stats}) over {[(r[1], r[3]) for r in cand_rows]}")

    # Build league_core_27 = 25 core + exp_farm10a_self + exp_farm10a_cross
    members_27_spec = [{"name": m["name"], "role": m["role"], "src": m["path"]} for m in pop_25] + [
        {"name": "exp_farm10a_self",  "role": "exploiter", "src": str((CKPT_ROOT / "exp_farm10a_self" / "latest.pt").resolve())},
        {"name": "exp_farm10a_cross", "role": "exploiter", "src": str((CKPT_ROOT / "exp_farm10a_cross" / "latest.pt").resolve())},
    ]
    pop_27 = _populate_league(members_27_spec, LEAGUE_CORE_27_DIR, clean=True)
    names_27 = [m["name"] for m in pop_27]

    # Explicit sum = 0.85, remaining 18 core members = 0.15 uniform
    w27 = _build_exact_weights(
        names_27,
        {
            "exp_farm10a_self": 0.225,
            "exp_farm10a_cross": 0.225,
            "exp_farm9_cross": 0.10,
            "exp_farm9_self": 0.08,
            "exp_farm8_cross": 0.04,
            "exp_farm8_self": 0.03,
            "farm_s10_flagship": 0.05,
            "farm_s10_aggro_punisher": 0.05,
            CANONICAL_DEFENDER_NAME: 0.05,
        },
    )
    M_27 = np.full((27, 27), 0.5, dtype=np.float64)
    meta_json = _export_train_meta(
        pop_27, M_27, {}, w27,
        LOG_ROOT / "meta_s10_wB.json",
        "offside_farm_s10_wB_train_meta",
        sim_hash,
    )

    wb_res = _run_s10_agent(
        sim_hash=sim_hash,
        run_name="farm_s10_wB",
        tag="step_10_5_farm_s10_wB_train",
        save_dir=WB_SAVE_DIR,
        league_dir=LEAGUE_CORE_27_DIR,
        meta_json=meta_json,
        fork_stages_json=FORK_STAGES_WB_JSON,
        init_ckpt=wb_init_ckpt,
        expand_from_flat=False,  # already decoupled_v1!
        updates=700,
        save_every=200,
        tail_start_upd=200,
        critic_warmup_updates=40,
        critic_lr="6e-4",
        lr="5.5e-5",
        lr_end="1.8e-5",
        ent_coef="0.0020",
        ent_coef_end="0.0003",
        sub_ent_mult="0.25",
        type_explore_eps="0.010",
        type_explore_anneal_start=40,
        type_explore_anneal_end=200,
        kl_anchor_ckpt=FLAGSHIP_SAVE_DIR / "ckpt_u750.pt",
        kl_coef="0.015",
        kl_anneal_end=200,
        kl_max_round=16,
        kl_ptr_coef=1.0,
        kl_farm_p1_bonus=1.5,
        kl_farm_conv_steer=0.8,
        seed=10505,
        m5d_seed_offset=600,
        expect_wait1_split=True,
    )

    wb_ckpt = Path(wb_res["final_ckpt"])
    wb_sha = sha256_file(wb_ckpt)
    core_shas = {m["name"]: m["sha256"] for m in pop_25[:22]}
    _import_core_m4_from_full_eval(wb_sha, Path(wb_res["full_json"]), core_shas, cache, sim_hash)

    pop_26: List[Dict[str, Any]] = [dict(m) for m in pop_25]
    pop_26.append({"name": "farm_s10_wB", "role": "main", "path": str(wb_ckpt.resolve()), "sha256": wb_sha})
    n_eval = _eval_missing_h2h_pairs_gpu(pop_26, cache, sim_hash, tag_prefix="wave_b_26x26", seed_base=1040000)

    s10_full_summaries = {
        "farm_s10_flagship": s101["full_summary"],
        "farm_s10_aggro_punisher": s102["full_summary"],
        CANONICAL_DEFENDER_NAME: s103["full_summary"],
        "farm_s10_wB": wb_res["full_summary"],
    }
    merged_fs = {**prior_fs, **s10_full_summaries}
    lp26 = _solve_and_export_lp(
        pop_26, cache, sim_hash, merged_fs, LOG_ROOT / "payoff_26x26_lp.json", "offside_farm_s10_26x26_lp"
    )

    key_opps = (
        "exp_farm9_self", "exp_farm9_cross", "exp_farm8_self", "exp_farm8_cross",
        "exp_farm7_cross", "exp_farm6_cross", "exp_farm5_cross",
        "farm_s7_wB", "farm_s8_wB", "farm_s8_flagship", "farm_s8_jugg_tempo",
        "r17_s1_gen", "r17_s3_tempo_jugg", "r16_s6_counter_b",
        "farm_s10_flagship", "farm_s10_aggro_punisher", CANONICAL_DEFENDER_NAME,
    )
    wb_h2h_cached = _read_cached_h2h_summary(wb_sha, pop_26, key_opps, cache, sim_hash)

    dt = time.perf_counter() - t0
    info = {
        "sim_hash": sim_hash,
        "wb_init_name": wb_init_name,
        "wb_init_stats": wb_init_stats,
        "wb_train": wb_res,
        "pop_26": pop_26,
        "h2h_pairs_evaluated": n_eval,
        "s10_full_summaries": s10_full_summaries,
        "wb_h2h_cached_400g": wb_h2h_cached,
        "lp_26x26": lp26,
        "elapsed_s": round(dt, 1),
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 10.6 — Final 3-Basin Canonical Deploy Portfolio, Final 85.2M M6 Audit,
#             28x28 Exact Core LP, Post-750u Critic dV Check & Graduation Verdict
# =============================================================================

@torch.no_grad()
def _run_post_train_critic_dv_check(sim_hash: str) -> Dict[str, Any]:
    out_json = LOG_ROOT / "post_train_critic_dv.json"
    done_tag = "step_10_6_post_train_critic_dv"
    if _is_done(done_tag) and out_json.is_file():
        _log("[Critic dV] Already completed; loading cached report.")
        return _read_json(out_json)

    _log("=== Post-Training Counterfactual Critic dV Verification (400 Real A_pre20_only States) ===")
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    flat_ck = S8_CKPT_ROOT / "farm_s8_flagship" / "ckpt_u750.pt"
    s10_flag_ck = FLAGSHIP_SAVE_DIR / "ckpt_u750.pt"
    s10_aggro_ck = AGGRO_SAVE_DIR / "ckpt_u750.pt"
    s10_wb_ck = WB_SAVE_DIR / "ckpt_u700.pt"

    flat_m, _ = load_v5_model(str(flat_ck), device, expected_sim_hash=sim_hash, allow_hash_mismatch=False)
    flag_m, _ = load_v5_model(str(s10_flag_ck), device, expected_sim_hash=sim_hash, allow_hash_mismatch=False)
    aggro_m, _ = load_v5_model(str(s10_aggro_ck), device, expected_sim_hash=sim_hash, allow_hash_mismatch=False)
    wb_m, _ = load_v5_model(str(s10_wb_ck), device, expected_sim_hash=sim_hash, allow_hash_mismatch=False)
    for m in (flat_m, flag_m, aggro_m, wb_m):
        m.eval()

    # Use key "dec_u100" for farm_s10_flagship so run_gate4_counterfactual_dv_probe computes standard checks on it,
    # while ALSO measuring aggro_punisher and wB on the exact same 400 states!
    critic_map = {
        "flat_s8": flat_m,
        "dec_u100": flag_m,
        "farm_s10_aggro_punisher_u750": aggro_m,
        "farm_s10_wB_u700": wb_m,
    }
    harvested = harvest_real_offside_states(flat_m, critic_map, target_n=400, device=device, seed=20261010)
    dv_res = run_gate4_counterfactual_dv_probe(critic_map, harvested, device=device, n_boot=5000)

    # Rename dec_u100 -> farm_s10_flagship_u750 in output for crystal-clear reporting
    models_out = dict(dv_res["models"])
    models_out["farm_s10_flagship_u750"] = models_out.pop("dec_u100")

    fl_r = models_out["farm_s10_flagship_u750"]
    strict_checks = {
        "dv_00_01_lt_0": float(fl_r["farm_00_to_01"]["mean"]) < 0.0,
        "dv_10_11_lt_0": float(fl_r["farm_10_to_11"]["mean"]) < 0.0,
        "dv_00_10_gt_0": float(fl_r["farm_00_to_10"]["mean"]) > 0.0,
        "dv_10_20_gt_0": float(fl_r["farm_10_to_20"]["mean"]) > 0.0,
        "dv_20_30_gt_0": float(fl_r["farm_20_to_30"]["mean"]) > 0.0,
        "dv_bank_gt_0": float(fl_r["farm_02_to_03_bank"]["mean"]) > 0.0,
        "dv_bia_gt_0": float(fl_r["farm_03_to_04_bia"]["mean"]) > 0.0,
        "dv_brf_40_42_gt_0": float(fl_r["brf_40_to_42"]["mean"]) > 0.0,
        "dv_brf_41_42_gt_0": float(fl_r["brf_41_to_42"]["mean"]) > 0.0,
        "dv_trip_dart_gt_0": float(fl_r["dart_02_to_03_trip"]["mean"]) > 0.0,
    }

    dt = time.perf_counter() - t0
    payload = {
        "timestamp_utc": _utc_now(),
        "sim_hash": sim_hash,
        "n_states": int(dv_res["n_states"]),
        "models": models_out,
        "gate4_compat_checks": dv_res["checks"],
        "strict_sign_checks_flagship_u750": strict_checks,
        "all_strict_signs_hold": all(strict_checks.values()),
        "elapsed_s": round(dt, 1),
    }
    _write_json_atomic(out_json, payload)
    _mark_done(done_tag, payload)

    _log(f"[POST-750u CRITIC dV] n_states={payload['n_states']} ({dt:.1f}s) | strict_checks={strict_checks}")
    for pname in models_out["flat_s8"].keys():
        f0 = models_out["flat_s8"][pname]
        f1 = models_out["farm_s10_flagship_u750"][pname]
        _log(
            f"  dV[{pname:18s}]: flat_s8={f0['mean']:+.5f} ({f0['pct_pos']:5.1f}%>0) | "
            f"s10_flagship_u750={f1['mean']:+.5f} [{f1['ci95'][0]:+.5f},{f1['ci95'][1]:+.5f}] ({f1['pct_pos']:5.1f}%>0)"
        )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def _evaluate_pillar1_s10_main(
    name: str,
    fs: Mapping[str, Any],
    m5d: Mapping[str, Any],
    tail_drift: float,
) -> Dict[str, Any]:
    t1_pass = int(fs["tier1_passed"]) >= 19
    m4_pass = (
        float(fs["m4_mean_wr"]) >= 68.0
        and float(fs["m4_farmed_rate"]) >= 98.0
        and float(fs["m4_max_abs_skew"]) <= 8.0
    )
    m5_pass = (float(fs["m5_randlock_wr"]) >= 68.0) and (float(fs["m5_c3_wr"]) >= 88.0)
    m5d_pass = (float(m5d["dfaref_200g"]["wr_pct"]) >= 80.0) and (float(m5d["grandmaster_200g"]["wr_pct"]) >= 78.0)
    drift_pass = float(tail_drift) >= -15.0
    all_pass = t1_pass and m4_pass and m5_pass and m5d_pass and drift_pass
    return {
        "name": name,
        "forbid_subbrf_farm_p2": False,
        "pillar1_pass": all_pass,
        "tier1_passed": int(fs["tier1_passed"]),
        "t1_ge19": t1_pass,
        "m4_mean_wr": float(fs["m4_mean_wr"]),
        "m4_farmed_wr": float(fs["m4_farmed_wr"]),
        "m4_farmed_rate": float(fs["m4_farmed_rate"]),
        "m4_max_abs_skew": float(fs["m4_max_abs_skew"]),
        "m4_pass": m4_pass,
        "m5_randlock_wr": float(fs["m5_randlock_wr"]),
        "m5_c3_wr": float(fs["m5_c3_wr"]),
        "m5_pass": m5_pass,
        "m5d_dfaref_wr": float(m5d["dfaref_200g"]["wr_pct"]),
        "m5d_gm_wr": float(m5d["grandmaster_200g"]["wr_pct"]),
        "m5d_pass": m5d_pass,
        "tail_max20_drift_pct": float(tail_drift),
        "drift_pass": drift_pass,
    }


def run_step_10_6_final_m6_28x28_and_verdict(sim_hash: str) -> Dict[str, Any]:
    tag = "step_10_6_final_m6_28x28"
    if _is_done(tag):
        _log("[Step 10.6 Final M6 28x28] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 10.6: Final 3-Basin Canonical Unrestricted Deploy Portfolio + Final 85.2M (2x650u) M6 + 28x28 LP + Critic dV + Verdict ===")
    t0 = time.perf_counter()
    s101 = _read_json(_done_path("step_10_1_farm_s10_flagship"))
    s102 = _read_json(_done_path("step_10_2_farm_s10_aggro_punisher"))
    s105 = _read_json(_done_path("step_10_5_wave_b_26x26"))

    pop_26: List[Dict[str, Any]] = list(s105["pop_26"])
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    shas_26 = [str(m["sha256"]) for m in pop_26]
    M_26, _, _ = cache.build_matrix(shas_26, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    merged_fs = {**_load_prior_full_summaries(), **s105["s10_full_summaries"]}

    port_res = _solve_s10_final_deploy_portfolio(M_26, pop_26, merged_fs)
    final_port_json = LOG_ROOT / "final_deploy_portfolio_s10.json"
    final_targets, port_w_map = _export_portfolio_payoff_json(
        pop_26, port_res["active_weights_by_name"], cache, sim_hash, M6_FINAL_LEAGUE_DIR, final_port_json,
        "offside_farm_s10_final_deploy_portfolio",
        extra_meta={
            "portfolio_type": port_res["portfolio_type"],
            "solver": "s10_canonical_3basin_unrestricted_minimax_lp",
            "farm_filter_mode": port_res["farm_filter_mode"],
            "eff_support": port_res["eff_support"],
            "max_weight": port_res["max_weight"],
            "min_weight": port_res["min_weight"],
            "farm_share_pct": port_res["farm_share_pct"],
            "defender_share_pct": port_res["defender_share_pct"],
            "core_26x26_minimax_wr_pct": port_res["minimax_attacker_wr_pct"],
            "core_26x26_worst_attacker": port_res["worst_attacker_name"],
            "unconstrained_canonical_deploy_lp_pct": port_res["unconstrained_canonical_deploy_lp_pct"],
            "orthogonality_22base": port_res["orthogonality_22base"],
        },
    )
    ortho = port_res["orthogonality_22base"]
    _log(
        f"[FINAL 3-BASIN CANONICAL DEPLOY PORTFOLIO (PRE-M6)] N={len(final_targets)} | "
        f"FarmShare={port_res['farm_share_pct']:.2f}% | NativeDef={port_res['defender_share_pct']:.2f}% | "
        f"eff_sup={port_res['eff_support']:.3f} (>=3.50) | max_w={100.0 * port_res['max_weight']:.2f}% (<=35%) | "
        f"26x26 Deploy Core LP={port_res['minimax_attacker_wr_pct']:.2f}% (worst={port_res['worst_attacker_name']}) | "
        f"mean_r={ortho['mean_r']:+.3f} (min={ortho['min_r']:+.3f}, max={ortho['max_r']:+.3f})\n"
        f"  Members (100% canonical sim_hash=1978f5d7, wait1_only=True, forbid_subbrf_farm_p2=False): "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in port_w_map.items())
    )

    # Dual-Basin Final M6 Inits:
    # - exp_farm10_self: highest-weight Stage-10 decoupled_v1 Farming main in Final Deploy Portfolio
    # - exp_farm10_cross: offside_s10_defender/ckpt_u500.pt
    s10_farm_in_port = [nm for nm in port_w_map if nm.startswith("farm_s10_")]
    if not s10_farm_in_port:
        raise RuntimeError(f"No Stage-10 decoupled_v1 farmer in final deploy portfolio: {port_w_map}")
    self_init_name = max(s10_farm_in_port, key=lambda nm: port_w_map[nm])
    self_init_path = next(str(m["path"]) for m in pop_26 if str(m["name"]) == self_init_name)
    cross_init_name = CANONICAL_DEFENDER_NAME
    cross_init_path = str((DEFENDER_SAVE_DIR / "ckpt_u500.pt").resolve())
    _log(
        f"[FINAL M6 INITS] exp_farm10_self <- {self_init_name} ({100.0 * port_w_map[self_init_name]:.2f}%, decoupled_v1) | "
        f"exp_farm10_cross <- {cross_init_name} ({100.0 * port_w_map[cross_init_name]:.2f}%, decoupled_v1)"
    )

    expect_split = _has_wait1_false_ckpt(final_targets)
    assert not expect_split, "All final canonical deploy targets MUST have wait1_only=True!"

    exp_specs = [
        {"name": "exp_farm10_self",  "init_ckpt": self_init_path,  "init_from": self_init_name,  "seed": 10601},
        {"name": "exp_farm10_cross", "init_ckpt": cross_init_path, "init_from": cross_init_name, "seed": 10602},
    ]
    exp_train_info: Dict[str, Any] = {}
    for es in exp_specs:
        exp_train_info[es["name"]] = _train_s10_exploiter(
            ename=es["name"],
            init_ckpt=es["init_ckpt"],
            init_from=es["init_from"],
            league_dir=M6_FINAL_LEAGUE_DIR,
            port_json=final_port_json,
            updates=650,
            seed=es["seed"],
            e_tag=f"final_m6_train_{es['name']}",
            expect_wait1_split=False,
        )

    pop_28: List[Dict[str, Any]] = [dict(m) for m in pop_26]
    for es in exp_specs:
        ename = es["name"]
        e_pt = CKPT_ROOT / ename / "latest.pt"
        pop_28.append({
            "name": ename, "role": "exploiter",
            "path": str(e_pt.resolve()), "sha256": sha256_file(e_pt),
        })

    # 26 + 27 = 53 new pairs for full 28x28 exact core matrix (378/378)
    n_eval = _eval_missing_h2h_pairs_gpu(pop_28, cache, sim_hash, tag_prefix="final_m6_28x28", seed_base=1050000)

    m6_mix_results: Dict[str, Any] = {}
    for es in exp_specs:
        ename = es["name"]
        m6_mix_results[ename] = _eval_exploiter_mixture(
            ename, CKPT_ROOT / ename / "latest.pt", final_targets, port_w_map, cache, sim_hash, boot_seed=105099,
        )

    lp28 = _solve_and_export_lp(
        pop_28, cache, sim_hash, merged_fs, LOG_ROOT / "payoff_28x28_lp.json", "offside_farm_s10_28x28_lp"
    )

    # Post-750u Counterfactual Critic dV verification
    post_dv = _run_post_train_critic_dv_check(sim_hash)

    # Pillar 1 evaluation across all 3 Stage-10 unrestricted Farming mains
    p1_checks: Dict[str, Any] = {
        "farm_s10_flagship": _evaluate_pillar1_s10_main(
            "farm_s10_flagship", s101["full_summary"], s101["m5d_summary"], float(s101["tail_max20_drift_pct"])
        ),
        "farm_s10_aggro_punisher": _evaluate_pillar1_s10_main(
            "farm_s10_aggro_punisher", s102["full_summary"], s102["m5d_summary"], float(s102["tail_max20_drift_pct"])
        ),
        "farm_s10_wB": _evaluate_pillar1_s10_main(
            "farm_s10_wB", s105["wb_train"]["full_summary"], s105["wb_train"]["m5d_summary"], float(s105["wb_train"]["tail_max20_drift_pct"])
        ),
    }
    pillar1_pass = any(v["pillar1_pass"] for v in p1_checks.values())
    best_s10_name = max(
        p1_checks.keys(),
        key=lambda nm: (
            int(p1_checks[nm]["pillar1_pass"]),
            int(p1_checks[nm]["tier1_passed"]),
            float(p1_checks[nm]["m4_mean_wr"]),
        ),
    )

    # Pillar 2 evaluation
    max_m6_mix = max(float(v["mixture_wr_pct"]) for v in m6_mix_results.values())
    all28_lp = float(lp28["minimax_attacker_wr_pct"])
    deploy_28_lp = float(lp28["canonical_deploy_75_80_lp"]["minimax_attacker_wr_pct"])
    all_healthy = all(bool(v["hygiene"]["healthy"]) for v in exp_train_info.values())
    any_early_stopped = any(bool(v["early_stop"]["early_stopped"]) for v in exp_train_info.values())
    full_650u_verified = not any_early_stopped

    if pillar1_pass and all_healthy and full_650u_verified and max_m6_mix <= 68.0:
        verdict_tier = "GOLD_UNCONDITIONAL_GRADUATION"
    elif pillar1_pass and all_healthy and full_650u_verified and max_m6_mix <= 75.0:
        verdict_tier = "GRADUATED_PRODUCTION_READY"
    elif (
        pillar1_pass and all_healthy and full_650u_verified
        and max_m6_mix <= 80.0 and all28_lp <= 55.0 and deploy_28_lp <= 60.0
    ):
        verdict_tier = "CONDITIONAL_GRADUATION"
    else:
        verdict_tier = "NOT_GRADUATED"

    dt = time.perf_counter() - t0
    info = {
        "sim_hash": sim_hash,
        "pop_28": pop_28,
        "h2h_pairs_evaluated": n_eval,
        "final_deploy_portfolio_json": str(final_port_json),
        "final_deploy_portfolio": port_res,
        "final_deploy_weights": port_w_map,
        "final_deploy_orthogonality": ortho,
        "self_init_name": self_init_name,
        "cross_init_name": cross_init_name,
        "exp_train_info": exp_train_info,
        "m6_mixture_results": m6_mix_results,
        "lp_28x28": lp28,
        "post_train_critic_dv_summary": {
            "strict_sign_checks_flagship_u750": post_dv["strict_sign_checks_flagship_u750"],
            "all_strict_signs_hold": post_dv["all_strict_signs_hold"],
        },
        "pillar1_checks": p1_checks,
        "pillar1_pass": pillar1_pass,
        "best_s10_main": best_s10_name,
        "all_m6_healthy": all_healthy,
        "any_m6_early_stopped": any_early_stopped,
        "full_650u_verified": full_650u_verified,
        "max_m6_mix_wr_pct": max_m6_mix,
        "all28_lp_wr_pct": all28_lp,
        "deploy_28_lp_wr_pct": deploy_28_lp,
        "verdict_tier": verdict_tier,
        "elapsed_s": round(dt, 1),
    }
    _log(
        f"[STAGE-10 FINAL VERDICT] tier={verdict_tier} | Pillar1={pillar1_pass} (best={best_s10_name} "
        f"T1={p1_checks[best_s10_name]['tier1_passed']}/20) | M6_healthy={all_healthy} full650u={full_650u_verified} | "
        f"MaxM6={max_m6_mix:.2f}% | All28_LP={all28_lp:.2f}% | Deploy28_LP={deploy_28_lp:.2f}% | "
        f"Post750u_dV_all_strict={post_dv['all_strict_signs_hold']}"
    )
    _mark_done(tag, info)
    return info


def run_step_10_6_bundle(sim_hash: str) -> Dict[str, Any]:
    tag = "step_10_6_deploy_bundle"
    m6_28 = _read_json(_done_path("step_10_6_final_m6_28x28"))
    verdict = str(m6_28["verdict_tier"])
    if verdict == "NOT_GRADUATED":
        _log("[Step 10.6 Bundle] Verdict is NOT_GRADUATED -> intentionally NOT emitting deploy_bundle_offside_farm.json.")
        info = {"emitted": False, "verdict_tier": verdict}
        _mark_done(tag, info)
        return info

    bundle_out = LOG_ROOT / "deploy_bundle_offside_farm.json"
    port_json = LOG_ROOT / "final_deploy_portfolio_s10.json"
    log_path = LOG_ROOT / "deploy_bundle_verify.log"
    _log(f"[Step 10.6 Bundle] Verdict={verdict} -> exporting & CPU-verifying {bundle_out} (--strict-sim-hash --verify-load-cpu)")
    cmd = [
        PY_EXE, "scripts/export_deploy_bundle.py",
        "--payoff-json", str(port_json),
        "--weights-key", "nash_weights",
        "--out", str(bundle_out),
        "--map-slug", "offside",
        "--strict-sim-hash",
        "--verify-load-cpu",
    ]
    dt = _run_cmd(cmd, desc="Export & CPU-verify deploy_bundle_offside_farm.json (strict-sim-hash)", log_path=log_path)
    b_data = _read_json(bundle_out)
    n_warn = len(b_data.get("warnings", []))
    info = {
        "emitted": True,
        "verdict_tier": verdict,
        "strict_sim_hash": True,
        "warnings_count": n_warn,
        "warnings": b_data.get("warnings", []),
        "bundle_path": str(bundle_out.resolve()),
        "elapsed_s": round(dt, 1),
    }
    _log(f"[Step 10.6 Bundle DONE] strict_sim_hash=True | warnings={n_warn} | bundle={bundle_out}")
    if n_warn != 0:
        raise RuntimeError(f"Expected 0 warnings in deploy_bundle_offside_farm.json, got {n_warn}: {b_data.get('warnings')}")
    _mark_done(tag, info)
    return info


def run_step_10_6_prune_all() -> None:
    _prune_ckpt_dir(FLAGSHIP_SAVE_DIR, ("ckpt_u250.pt", "ckpt_u750.pt", "latest.pt"))
    _prune_ckpt_dir(AGGRO_SAVE_DIR, ("ckpt_u200.pt", "ckpt_u750.pt", "latest.pt"))
    _prune_ckpt_dir(DEFENDER_SAVE_DIR, ("ckpt_u500.pt", "latest.pt"))
    _prune_ckpt_dir(WB_SAVE_DIR, ("ckpt_u200.pt", "ckpt_u700.pt", "latest.pt"))
    for nm in ("exp_farm10a_self", "exp_farm10a_cross", "exp_farm10_self", "exp_farm10_cross"):
        _prune_ckpt_dir(CKPT_ROOT / nm, ("latest.pt",))


# =============================================================================
# CLI Entrypoint
# =============================================================================

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offside-Only Stage-10 Final Graduation GPU Campaign Orchestrator")
    p.add_argument(
        "--stage",
        choices=(
            "all", "10.0", "10.1", "10.2", "10.3",
            "10.4", "10.5", "10.6", "10.6_bundle", "prune",
        ),
        default="all",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()
    sim_hash = _verify_env()
    _log(f"[PREFLIGHT] sim_hash={sim_hash} (VERIFIED) | free={_free_gb_c():.2f} GB | stage={args.stage}")

    if args.stage in ("all", "10.0"):
        run_step_10_0(sim_hash)
    if args.stage in ("all", "10.1"):
        run_step_10_1_flagship(sim_hash)
    if args.stage in ("all", "10.2"):
        run_step_10_2_aggro_punisher(sim_hash)
    if args.stage in ("all", "10.3"):
        run_step_10_3_defender(sim_hash)
    if args.stage in ("all", "10.4"):
        run_step_10_4_wave_a_lp_and_r15(sim_hash)
    if args.stage in ("all", "10.5"):
        run_step_10_5_wave_b_26x26(sim_hash)
    if args.stage in ("all", "10.6"):
        run_step_10_6_final_m6_28x28_and_verdict(sim_hash)
    if args.stage in ("all", "10.6_bundle"):
        run_step_10_6_bundle(sim_hash)
    if args.stage in ("all", "prune"):
        run_step_10_6_prune_all()

    total_s = time.perf_counter() - t_start
    _log(f"[CAMPAIGN STAGE '{args.stage}' FINISHED] elapsed={total_s:.1f}s ({total_s/3600.0:.2f}h) | free={_free_gb_c():.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
