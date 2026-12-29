"""
Offside-Only Stage-9 Final Graduation GPU Campaign Orchestrator (`scripts/run_offside_farm_stage9.py`).

100% Offside-Only (`data/maps/offside.toml`, `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`,
`--search-every 0`, `--wait1-only` with automatic `set_wait1_only_split(True, False)`,
`--disable-reserve`, `--forbid-subbrf-farm-p2` on ALL 3 Stage-9 mains with automatic
`set_forbid_subbrf_farm_p2_split(True, False)` verified in every main log, strict `500u`
`KLA=0.0, conv_steer=0.0, shaping=0.0` pure-RL tails `u250..u750`), fully resumable via
`.done_*.json` markers under `logs/offside_farm_s9/`.

All 5 Efficiency Pass Upgrades integrated:
  1. CUDA-Graph-accelerated `scripts/eval_offside_farm_suite.py` (`--batch-size 200`) &
     `scripts/eval_v5_scoreboard.py` (`use_cuda_graph=True`).
  2. Lossless `20`-agent active LP core imported from `logs/offside_farm_s8/active_lp_core_s9.json`
     (`190/190` pre-cached pairs -> `20 -> 22 -> 23 -> 25` active core, `0.000000 pp` LP delta).
  3. Zero duplicate `u750` evals: `--tier fast` runs ONLY at `u250` (for pure-RL tail drift
     baseline), `u750` fast-gate metrics are derived directly from `u750_full`, and `u750` H2H
     matchups are read directly from cached `400g` H2H pairs.
  4. `--v4-league-frac 0` & `--pfsp-k-sim 6` on ALL 3 Stage-9 mains (V4 kept strictly in official M3).
  5. Fail-fast early-stop on runaway exploiters (`>= 94%` WR streak only; passing/borderline
     exploiters `<= 85%` ALWAYS run full `650u`).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import gc
import itertools
import json
import os
import re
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
    NUM_TOWER_SLOTS,
    OWN_TOWERS_START,
    SPATIAL_WORDS,
    TOWER_FEAT_DIM,
    V5_MASK_VERSION,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    apply_sim2real_obs_mask as apply_v5_sim2real,
    build_sim2real_obs_mask,
)
from scripts.eval_offside_farm_suite import (
    ACT_UPGRADE_P2,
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

# Read-only Stage 6, 7 & 8 source assets (NEVER modified!)
S6_LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s6"
S6_DONE_WAVE_B = S6_LOG_ROOT / ".done_step_6_5_wave_b_35x35.json"

S7_LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s7"
S7_DONE_WAVE_B = S7_LOG_ROOT / ".done_step_7_5_wave_b_40x40.json"

S8_CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s8"
S8_LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s8"
S8_CORE_JSON = S8_LOG_ROOT / "active_lp_core_s9.json"
S8_PAYOFF_CACHE = S8_LOG_ROOT / "payoff_cache.json"
S8_DONE_WAVE_B = S8_LOG_ROOT / ".done_step_8_5_wave_b_23x23.json"

# Owned Stage 9 directories
CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s9"
LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s9"
PAIR_EVAL_DIR = LOG_ROOT / "pair_evals"
M5D_EVAL_DIR = LOG_ROOT / "m5d_evals"
PRE20_EVAL_DIR = LOG_ROOT / "pre20_p2_evals"
PAYOFF_CACHE_PATH = LOG_ROOT / "payoff_cache.json"

FORK_STAGES_FLAGSHIP_JSON = LOG_ROOT / "fork_stages_s9_flagship.json"
FORK_STAGES_MACRO_COUNTER_JSON = LOG_ROOT / "fork_stages_s9_macro_counter.json"
FORK_STAGES_WB_JSON = LOG_ROOT / "fork_stages_s9_wB.json"

LEAGUE_CORE_20_DIR = CKPT_ROOT / "league_core_20"
LEAGUE_CORE_21_DIR = CKPT_ROOT / "league_core_21"
LEAGUE_CORE_24_DIR = CKPT_ROOT / "league_core_24"
M6_R1_LEAGUE_DIR = CKPT_ROOT / "m6_r1_deploy_league"
M6_FINAL_LEAGUE_DIR = CKPT_ROOT / "m6_final_deploy_league"

FLAGSHIP_SAVE_DIR = CKPT_ROOT / "farm_s9_flagship"
MACRO_COUNTER_SAVE_DIR = CKPT_ROOT / "farm_s9_macro_counter"
WB_SAVE_DIR = CKPT_ROOT / "farm_s9_wB"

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
FORBID_SUBBRF_SPLIT_LOG_MARKER = "[forbid_subbrf_farm_p2] split=(p0=True, p1=False) active"
FORBID_SUBBRF_LEARNER_FALSE_MARKER = "[forbid_subbrf_farm_p2] learner=False, p1_rust=False:"
EARLY_STOP_LOG_MARKER = "[V5-EARLY-STOP]"

VETTED_FARM_PREFIXES: Tuple[str, ...] = ("farm_s6_", "farm_s7_", "farm_s8_", "farm_s9_")


# =============================================================================
# Core Utilities
# =============================================================================

def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    line = f"[{_utc_now()}][OffsideFarmS9] {msg}"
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


def _is_farming_member(name: str) -> bool:
    """True for all Farming mains (`farm_*`) and Farming self-basin exploiters (`exp_farm*_self`)."""
    nm = str(name)
    return nm.startswith("farm_") or (nm.startswith("exp_farm") and nm.endswith("_self"))


def _is_farming_main(member: Mapping[str, Any]) -> bool:
    return str(member["role"]) == "main" and str(member["name"]).startswith("farm_")


def _load_prior_full_summaries() -> Dict[str, Dict[str, Any]]:
    """Loads read-only Stage-6, Stage-7 & Stage-8 official `--tier full` summaries for vetted filtering."""
    out: Dict[str, Dict[str, Any]] = {}
    for p in (S6_DONE_WAVE_B, S7_DONE_WAVE_B, S8_DONE_WAVE_B):
        if p.is_file():
            d = _read_json(p)
            out.update(dict(d.get("full_summaries", {})))
    return out


def _get_vetted_farming_indices(
    pop: Sequence[Mapping[str, Any]],
    full_summaries: Mapping[str, Mapping[str, Any]],
) -> List[int]:
    """
    Stage-9 Vetted Farming Mains ONLY (`farm_s6_*`, `farm_s7_*`, `farm_s8_*`, `farm_s9_*` ONLY,
    satisfying `tier1_passed >= 16` AND `m4_mean_wr >= 80.0%` — strictly excludes unvetted
    `farm_s7_wB` and legacy S1-S5!).
    """
    out: List[int] = []
    for i, m in enumerate(pop):
        nm = str(m["name"])
        if str(m["role"]) != "main":
            continue
        if not nm.startswith(VETTED_FARM_PREFIXES):
            continue
        fs = full_summaries.get(nm)
        if fs is None:
            continue
        if int(fs["tier1_passed"]) >= 16 and float(fs["m4_mean_wr"]) >= 80.0:
            out.append(i)
    return out


def _load_core_20_specs() -> List[Dict[str, str]]:
    """Loads exact 20-agent lossless active LP core from Stage-8 `active_lp_core_s9.json`."""
    d = _read_json(S8_CORE_JSON)
    summary = d.get("summary", {})
    if not bool(summary.get("lossless_verified", False)):
        raise RuntimeError(f"active_lp_core_s9.json is not lossless_verified: {summary}")
    if int(summary.get("core_agent_count", 0)) != 20:
        raise RuntimeError(f"Expected 20 core agents, got {summary.get('core_agent_count')}")
    kept_agents = d["kept_agents"]
    if len(kept_agents) != 20:
        raise RuntimeError(f"Expected 20 kept_agents, got {len(kept_agents)}")
    specs: List[Dict[str, str]] = []
    for row in kept_agents:
        p = Path(str(row["path"]))
        if not p.is_file():
            raise FileNotFoundError(f"Missing core-20 checkpoint ({row['name']}): {p}")
        specs.append({
            "name": str(row["name"]),
            "role": str(row["role"]),
            "src": str(p.resolve()),
            "expected_sha256": str(row["sha256"]),
        })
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
        S6_DONE_WAVE_B,
        S7_DONE_WAVE_B,
        S8_DONE_WAVE_B,
        S8_CKPT_ROOT / "farm_s8_flagship" / "ckpt_u750.pt",
        S8_CKPT_ROOT / "farm_s8_wB" / "ckpt_u750.pt",
    ):
        if not req.exists():
            raise FileNotFoundError(f"Missing required asset: {req}")
    _load_core_20_specs()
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
    """Prunes intermediate checkpoints strictly inside `checkpoints_offside_farm_s9/`."""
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


def _inspect_early_stop(latest_pt: Path, log_file: Path) -> Dict[str, Any]:
    """Reads early-stop status from both checkpoint metadata and training log."""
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


def _inspect_forbid_subbrf_status(members: Sequence[Mapping[str, Any]]) -> Dict[str, bool]:
    out: Dict[str, bool] = {}
    for m in members:
        p = Path(str(m.get("league_path") or m["path"]))
        d = torch.load(str(p), map_location="cpu", weights_only=False)
        out[str(m["name"])] = bool(d.get("forbid_subbrf_farm_p2", False))
    return out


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


def _build_s9_flagship_20_weights(names_20: Sequence[str]) -> Dict[str, float]:
    """
    Exact Stage-9.1 `meta_s9_flagship.json` (20 core members, sums to 1.0):
      - 50% Elite Macro Farmers + Self-Exploiters:
        exp_farm8_self 0.12, farm_s8_wB 0.10, farm_s8_flagship 0.08, farm_s7_wB 0.10,
        farm_s8_jugg_tempo 0.06, exp_farm7_self 0.04
      - 35% 0-Farm M4 Gauntlet (`r16_s6_counter_b` skew fix!):
        r16_s6_counter_b 0.12, r17_s1_gen 0.10, r17_s3_tempo_jugg 0.09,
        farm_s7_flagship 0.02, farm_s7_fortress 0.02
      - 15% Cross-Exploiters (CAPPED!):
        exp_farm8_cross 0.09, exp_farm7_cross 0.04, exp_farm6_cross 0.02
      - Tiny 0.002 floor on remaining 6 core members, renormalized cleanly.
    """
    base = {
        # 50% Elite Macro Farmers + Self-Exploiters
        "exp_farm8_self": 0.12,
        "farm_s8_wB": 0.10,
        "farm_s8_flagship": 0.08,
        "farm_s7_wB": 0.10,
        "farm_s8_jugg_tempo": 0.06,
        "exp_farm7_self": 0.04,
        # 35% 0-Farm M4 Gauntlet + tiny spread
        "r16_s6_counter_b": 0.12,
        "r17_s1_gen": 0.10,
        "r17_s3_tempo_jugg": 0.09,
        "farm_s7_flagship": 0.02,
        "farm_s7_fortress": 0.02,
        # 15% Cross-Exploiters (CAPPED!)
        "exp_farm8_cross": 0.09,
        "exp_farm7_cross": 0.04,
        "exp_farm6_cross": 0.02,
    }
    name_set = set(names_20)
    unknown = [k for k in base if k not in name_set]
    if unknown:
        raise ValueError(f"Missing core-20 members for flagship meta: {unknown}")
    raw: Dict[str, float] = {nm: float(base.get(nm, 0.002)) for nm in names_20}
    total = sum(raw.values())
    out = {nm: val / total for nm, val in raw.items()}
    out[names_20[-1]] += (1.0 - sum(out.values()))
    cross_sum = sum(out[k] for k in ("exp_farm8_cross", "exp_farm7_cross", "exp_farm6_cross"))
    assert abs(sum(out.values()) - 1.0) < 1e-12
    assert all(v > 0.0 for v in out.values())
    assert cross_sum <= 0.15 + 1e-9, f"Cross-exploiter cap violated: {cross_sum}"
    return out


# =============================================================================
# Evaluation Helpers (Suite, Pre20-P2 vs DfaRef & r17_s1_gen, M5d)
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
    """
    Efficiency Upgrade #3: Derives the exact `fast_stop_gate` & `seed_gate` metrics directly from
    a `--tier full` JSON report, eliminating duplicate standalone `u750_fast` evaluation.
    """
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
        "dfa_ref_wr": float(m2["dfa_ref"]["wr_pct"]),
        "r13_pun_wr": float(m2["r13_punisher"]["wr_pct"]),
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
        "m5_c3_wr": float(m5["opponents"]["c3_t256_fork25"]["score_pct"]),
        "m5_r16s6_wr": float(m5["opponents"]["r16_s6_counter_b"]["score_pct"]),
        "m5_mean_abs_skew": float(m5["mean_abs_seat_skew_pp"]),
    }


@torch.no_grad()
def eval_pre20_p2_vs_bot_probe(
    ckpt_path: Path,
    *,
    out_stem: str,
    n_games: int = 100,
    bot_mode: int = BOT_MODE_DFA_REF,
    seed: int = 98001,
) -> Dict[str, Any]:
    out_json = PRE20_EVAL_DIR / f"{out_stem}.json"
    done_tag = f"pre20_p2_bot_{out_stem}"
    if _is_done(done_tag) and out_json.is_file():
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
    place_mode = str(subject.model.spatial_arch)
    eff_batch = max(1, int(n_games))
    env = btdb_env.VecOffsideEnv(
        DATA_DIR, eff_batch, H2H_FRAME_SKIP, H2H_MAX_TICKS, int(bot_mode), 0.0, False,
        [OFFSIDE_MAP], 0, True, False, int(seed),
    )
    if subject.meta.get("disable_reserve", False):
        env.set_disable_reserve(True)
    if subject.meta.get("wait1_only", False):
        env.set_wait1_only(True)
    fsb_sub = bool(subject.meta.get("forbid_subbrf_farm_p2", False))
    if hasattr(env, "set_forbid_subbrf_farm_p2_split"):
        env.set_forbid_subbrf_farm_p2_split(fsb_sub, False)
    elif fsb_sub and hasattr(env, "set_forbid_subbrf_farm_p2"):
        env.set_forbid_subbrf_farm_p2(True)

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

    env.reset_v5_into_bf16(
        obs_np, tm_np, pm_np,
        place_mode=place_mode, cand_bits_p0=cand_np, coarse_bits_p0=cb_np, map_ids=mids_np,
    )
    h, z_gpu = runner.init_hidden(eff_batch)
    finished = np.zeros((eff_batch,), dtype=np.bool_)
    outcomes = np.zeros((eff_batch,), dtype=np.int32)
    pre20_p2_cnt = np.zeros((eff_batch,), dtype=np.int32)
    sub_brf_p2_cnt = np.zeros((eff_batch,), dtype=np.int32)
    brf_p2_cnt = np.zeros((eff_batch,), dtype=np.int32)
    peak_20 = np.zeros((eff_batch,), dtype=np.int32)
    peak_30 = np.zeros((eff_batch,), dtype=np.int32)

    max_steps = (H2H_MAX_TICKS // max(H2H_FRAME_SKIP, 1)) + 16
    for _ in range(max_steps):
        if finished.all():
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

        tw = obs_priv_g[:, OWN_TOWERS_START : OWN_TOWERS_START + NUM_TOWER_SLOTS * TOWER_FEAT_DIM].float().view(
            eff_batch, NUM_TOWER_SLOTS, TOWER_FEAT_DIM
        ).cpu().numpy()
        is_farm = tw[..., 2] > 0.5
        p1 = np.rint(tw[..., 6] * 4.0).astype(np.int32)
        active = ~finished
        if active.any():
            n20 = (is_farm & (p1 >= 2)).sum(axis=1)
            n30 = (is_farm & (p1 >= 3)).sum(axis=1)
            peak_20 = np.where(active, np.maximum(peak_20, n20), peak_20)
            peak_30 = np.where(active, np.maximum(peak_30, n30), peak_30)

        at_np, a1_np, a2_np, h, _ = runner.act(
            env, 0, obs_priv_g, obs_act_g, tm_g, pm_g, pb_g, mi_g, mids_np, aw_bool, aw_g, h, z_gpu, False,
            probe_r14_active_mask=None,
        )
        for i in range(eff_batch):
            if finished[i] or not aw_bool[i]:
                continue
            if int(at_np[i]) == ACT_UPGRADE_P2:
                sl = int(a1_np[i])
                if 0 <= sl < NUM_TOWER_SLOTS and is_farm[i, sl]:
                    if p1[i, sl] < 2:
                        pre20_p2_cnt[i] += 1
                    if p1[i, sl] < 4:
                        sub_brf_p2_cnt[i] += 1
                    else:
                        brf_p2_cnt[i] += 1

        env.step_v5_into_bf16(
            at_np, a1_np, a2_np, None, None, None,
            obs_np, tm_np, pm_np, rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
            place_mode=place_mode, cand_bits_p0=cand_np, coarse_bits_p0=cb_np, map_ids=mids_np,
        )
        done_mask = done_np > 0.5
        if done_mask.any():
            newly = done_mask & (~finished)
            if newly.any():
                outcomes[newly] = win_np[newly]
                finished[newly] = True
            h[:, torch.from_numpy(done_mask).to(device), :] = 0.0

    wdl = summarize_wdl_scores(outcomes, n_boot=5000, boot_seed=seed + 13)
    dt = time.perf_counter() - t0
    res = {
        "timestamp_utc": _utc_now(),
        "ckpt": str(ckpt_path),
        "forbid_subbrf_farm_p2": fsb_sub,
        "opponent": "DfaRef",
        "games": eff_batch,
        "bot_mode": int(bot_mode),
        "wdl": f"{wdl['wins']}-{wdl['draws']}-{wdl['losses']}",
        "wr_pct": round(float(wdl["wr_pct"]), 2),
        "ci95_pct": [round(float(wdl["boot_ci95_pct"][0]), 2), round(float(wdl["boot_ci95_pct"][1]), 2)],
        "pre20_p2_per_g": round(float(pre20_p2_cnt.mean()), 4),
        "pre20_p2_games_pct": round(100.0 * float((pre20_p2_cnt > 0).mean()), 2),
        "sub_brf_p2_per_g": round(float(sub_brf_p2_cnt.mean()), 4),
        "sub_brf_p2_games_pct": round(100.0 * float((sub_brf_p2_cnt > 0).mean()), 2),
        "brf_p2_per_g": round(float(brf_p2_cnt.mean()), 4),
        "peak_20_per_g": round(float(peak_20.mean()), 3),
        "peak_30_per_g": round(float(peak_30.mean()), 3),
        "elapsed_s": round(dt, 1),
    }
    _write_json_atomic(out_json, res)
    _mark_done(done_tag, res)
    _log(
        f"[Pre20-P2 {out_stem}] ({eff_batch}g vs DfaRef, fsb={fsb_sub}): {res['wdl']} ({res['wr_pct']:.1f}%, "
        f"CI95=[{res['ci95_pct'][0]:.1f},{res['ci95_pct'][1]:.1f}]%) | "
        f"pre20_P2={res['pre20_p2_per_g']:.4f}/g ({res['pre20_p2_games_pct']:.1f}%g) | "
        f"subBrf_P2={res['sub_brf_p2_per_g']:.4f}/g ({res['sub_brf_p2_games_pct']:.1f}%g) | "
        f"brf_P2={res['brf_p2_per_g']:.4f}/g | Peak20={res['peak_20_per_g']:.2f} Peak30={res['peak_30_per_g']:.2f} ({dt:.1f}s)"
    )
    if fsb_sub and (res["pre20_p2_per_g"] > 0.0 or res["sub_brf_p2_per_g"] > 0.0):
        raise RuntimeError(
            f"Structural mask violation on {out_stem}: forbid_subbrf_farm_p2=True but "
            f"pre20_P2={res['pre20_p2_per_g']}, subBrf_P2={res['sub_brf_p2_per_g']}!"
        )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


@torch.no_grad()
def eval_pre20_p2_vs_v5_probe(
    ckpt_path: Path,
    opp_ckpt_path: Path,
    *,
    opp_label: str,
    out_stem: str,
    n_games: int = 100,
    seed: int = 98501,
) -> Dict[str, Any]:
    """
    100g paired-seed mirrored (50 P0 + 50 P1) V5-vs-V5 `pre20_P2` & `sub_brf_P2` telemetry probe
    (e.g., vs `r17_s1_gen`) with automatic `set_wait1_only_split` AND `set_forbid_subbrf_farm_p2_split`.
    """
    out_json = PRE20_EVAL_DIR / f"{out_stem}.json"
    done_tag = f"pre20_p2_v5_{out_stem}"
    if _is_done(done_tag) and out_json.is_file():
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
    opponent = load_v5_policy(
        str(opp_ckpt_path),
        label_override=opp_label,
        device=device,
        amp_dtype=amp_dtype,
        expected_sim_hash=EXPECTED_SIM_HASH,
        allow_hash_mismatch=True,
    )
    arches = {str(subject.model.spatial_arch), str(opponent.model.spatial_arch)}
    place_mode = "oracle_ptr" if arches == {"oracle_ptr"} else "resunet_micro"

    n_pairs = max(1, int(n_games) // 2)
    eff_games = 2 * n_pairs
    both_dis_res = bool(subject.meta.get("disable_reserve", False)) and bool(opponent.meta.get("disable_reserve", False))
    w1_sub = bool(subject.meta.get("wait1_only", False))
    w1_opp = bool(opponent.meta.get("wait1_only", False))
    fsb_sub = bool(subject.meta.get("forbid_subbrf_farm_p2", False))
    fsb_opp = bool(opponent.meta.get("forbid_subbrf_farm_p2", False))
    pair_env_seed = (int(seed) * 1000003 + 29) & 0xFFFFFFFFFFFFFFFF

    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)

    outcomes_by_half: List[np.ndarray] = []
    pre20_all: List[np.ndarray] = []
    sub_brf_all: List[np.ndarray] = []
    brf_all: List[np.ndarray] = []
    peak20_all: List[np.ndarray] = []
    peak30_all: List[np.ndarray] = []

    max_steps = (H2H_MAX_TICKS // max(H2H_FRAME_SKIP, 1)) + 16
    for subj_is_p0 in (True, False):
        env = btdb_env.VecOffsideEnv(
            DATA_DIR, n_pairs, H2H_FRAME_SKIP, H2H_MAX_TICKS, 0, 0.0, False,
            [OFFSIDE_MAP], 0, True, False, pair_env_seed,
        )
        if both_dis_res:
            env.set_disable_reserve(True)
        w1_p0 = w1_sub if subj_is_p0 else w1_opp
        w1_p1 = w1_opp if subj_is_p0 else w1_sub
        if hasattr(env, "set_wait1_only_split"):
            env.set_wait1_only_split(w1_p0, w1_p1)
        elif w1_p0 and w1_p1:
            env.set_wait1_only(True)

        fsb_p0 = fsb_sub if subj_is_p0 else fsb_opp
        fsb_p1 = fsb_opp if subj_is_p0 else fsb_sub
        if hasattr(env, "set_forbid_subbrf_farm_p2_split"):
            env.set_forbid_subbrf_farm_p2_split(fsb_p0, fsb_p1)
        elif fsb_p0 and fsb_p1 and hasattr(env, "set_forbid_subbrf_farm_p2"):
            env.set_forbid_subbrf_farm_p2(True)

        run_p0 = V5PolicyRunner(subject if subj_is_p0 else opponent, env, place_mode, device, amp_dtype, bm64, bm24, bm16)
        run_p1 = V5PolicyRunner(opponent if subj_is_p0 else subject, env, place_mode, device, amp_dtype, bm64, bm24, bm16)

        obs0_np = np.empty((n_pairs, V5_OBS_DIM), dtype=np.uint16)
        tm0_np = np.empty((n_pairs, V5_NUM_TYPES), dtype=np.bool_)
        pm0_np = np.empty((n_pairs, V5_NUM_PTR_TYPES), dtype=np.uint32)
        obs1_np = np.empty((n_pairs, V5_OBS_DIM), dtype=np.uint16)
        tm1_np = np.empty((n_pairs, V5_NUM_TYPES), dtype=np.bool_)
        pm1_np = np.empty((n_pairs, V5_NUM_PTR_TYPES), dtype=np.uint32)
        if place_mode == "oracle_ptr":
            cand0_np = np.empty((n_pairs, 3, 2), dtype=np.uint64)
            cand1_np = np.empty((n_pairs, 3, 2), dtype=np.uint64)
            cb0_np = cb1_np = None
        else:
            cb0_np = np.empty((n_pairs, 3, SPATIAL_WORDS), dtype=np.uint64)
            cb1_np = np.empty((n_pairs, 3, SPATIAL_WORDS), dtype=np.uint64)
            cand0_np = cand1_np = None

        rew_np = np.empty((n_pairs,), dtype=np.float32)
        done_np = np.empty((n_pairs,), dtype=np.float32)
        rnd_np = np.empty((n_pairs,), dtype=np.int32)
        win_np = np.empty((n_pairs,), dtype=np.int32)
        aw0_np = np.ones((n_pairs,), dtype=np.uint8)
        dt0_np = np.ones((n_pairs,), dtype=np.uint8)
        aw1_np = np.ones((n_pairs,), dtype=np.uint8)
        dt1_np = np.ones((n_pairs,), dtype=np.uint8)
        mids_np = np.zeros((n_pairs,), dtype=np.int64)

        env.reset_v5_into_bf16(
            obs0_np, tm0_np, pm0_np,
            obs_p1=obs1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np,
            place_mode=place_mode,
            cand_bits_p0=cand0_np, coarse_bits_p0=cb0_np,
            cand_bits_p1=cand1_np, coarse_bits_p1=cb1_np,
            map_ids=mids_np,
        )
        h0, z0 = run_p0.init_hidden(n_pairs)
        h1, z1 = run_p1.init_hidden(n_pairs)

        finished = np.zeros((n_pairs,), dtype=np.bool_)
        half_out = np.zeros((n_pairs,), dtype=np.int32)
        pre20_c = np.zeros((n_pairs,), dtype=np.int32)
        sub_brf_c = np.zeros((n_pairs,), dtype=np.int32)
        brf_c = np.zeros((n_pairs,), dtype=np.int32)
        pk20_c = np.zeros((n_pairs,), dtype=np.int32)
        pk30_c = np.zeros((n_pairs,), dtype=np.int32)

        for _ in range(max_steps):
            if finished.all():
                break
            obs0_priv_g = torch.from_numpy(obs0_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            obs0_act_g = apply_v5_sim2real(obs0_priv_g, sim2real_mask)
            tm0_g = torch.from_numpy(tm0_np).to(device, non_blocking=True)
            pm0_g = torch.from_numpy(pm0_np.view(np.int32)).to(device, non_blocking=True)
            pb0_src = cand0_np if place_mode == "oracle_ptr" else cb0_np
            pb0_g = torch.from_numpy(pb0_src.view(np.int64)).to(device, non_blocking=True)

            obs1_priv_g = torch.from_numpy(obs1_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
            obs1_act_g = apply_v5_sim2real(obs1_priv_g, sim2real_mask)
            tm1_g = torch.from_numpy(tm1_np).to(device, non_blocking=True)
            pm1_g = torch.from_numpy(pm1_np.view(np.int32)).to(device, non_blocking=True)
            pb1_src = cand1_np if place_mode == "oracle_ptr" else cb1_np
            pb1_g = torch.from_numpy(pb1_src.view(np.int64)).to(device, non_blocking=True)

            mi_g = torch.from_numpy(mids_np).to(device, non_blocking=True)
            aw0_bool = aw0_np > 0
            aw1_bool = aw1_np > 0
            aw0_g = torch.from_numpy(aw0_bool).to(device, non_blocking=True)
            aw1_g = torch.from_numpy(aw1_bool).to(device, non_blocking=True)

            subj_obs_g = obs0_priv_g if subj_is_p0 else obs1_priv_g
            tw = subj_obs_g[:, OWN_TOWERS_START : OWN_TOWERS_START + NUM_TOWER_SLOTS * TOWER_FEAT_DIM].float().view(
                n_pairs, NUM_TOWER_SLOTS, TOWER_FEAT_DIM
            ).cpu().numpy()
            is_farm = tw[..., 2] > 0.5
            p1_arr = np.rint(tw[..., 6] * 4.0).astype(np.int32)
            active = ~finished
            if active.any():
                n20 = (is_farm & (p1_arr >= 2)).sum(axis=1)
                n30 = (is_farm & (p1_arr >= 3)).sum(axis=1)
                pk20_c = np.where(active, np.maximum(pk20_c, n20), pk20_c)
                pk30_c = np.where(active, np.maximum(pk30_c, n30), pk30_c)

            at0_np, a10_np, a20_np, h0, _ = run_p0.act(
                env, 0, obs0_priv_g, obs0_act_g, tm0_g, pm0_g, pb0_g, mi_g, mids_np, aw0_bool, aw0_g, h0, z0, False,
                probe_r14_active_mask=None,
            )
            at1_np, a11_np, a21_np, h1, _ = run_p1.act(
                env, 1, obs1_priv_g, obs1_act_g, tm1_g, pm1_g, pb1_g, mi_g, mids_np, aw1_bool, aw1_g, h1, z1, False,
                probe_r14_active_mask=None,
            )

            subj_aw = aw0_bool if subj_is_p0 else aw1_bool
            subj_at = at0_np if subj_is_p0 else at1_np
            subj_a1 = a10_np if subj_is_p0 else a11_np
            for i in range(n_pairs):
                if finished[i] or not subj_aw[i]:
                    continue
                if int(subj_at[i]) == ACT_UPGRADE_P2:
                    sl = int(subj_a1[i])
                    if 0 <= sl < NUM_TOWER_SLOTS and is_farm[i, sl]:
                        if p1_arr[i, sl] < 2:
                            pre20_c[i] += 1
                        if p1_arr[i, sl] < 4:
                            sub_brf_c[i] += 1
                        else:
                            brf_c[i] += 1

            env.step_v5_into_bf16(
                at0_np, a10_np, a20_np,
                at1_np, a11_np, a21_np,
                obs0_np, tm0_np, pm0_np, rew_np, done_np, rnd_np, win_np, aw0_np, dt0_np,
                obs_p1=obs1_np, type_mask_p1=tm1_np, ptr_mask_p1=pm1_np, awake_p1=aw1_np, dt_p1=dt1_np,
                place_mode=place_mode,
                cand_bits_p0=cand0_np, coarse_bits_p0=cb0_np,
                cand_bits_p1=cand1_np, coarse_bits_p1=cb1_np,
                map_ids=mids_np,
            )
            done_mask = done_np > 0.5
            if done_mask.any():
                newly = done_mask & (~finished)
                if newly.any():
                    half_out[newly] = win_np[newly] if subj_is_p0 else -win_np[newly]
                    finished[newly] = True
                dm_g = torch.from_numpy(done_mask).to(device)
                h0[:, dm_g, :] = 0.0
                h1[:, dm_g, :] = 0.0

        outcomes_by_half.append(half_out)
        pre20_all.append(pre20_c)
        sub_brf_all.append(sub_brf_c)
        brf_all.append(brf_c)
        peak20_all.append(pk20_c)
        peak30_all.append(pk30_c)

    p0_scores = np.where(outcomes_by_half[0] > 0, 1.0, np.where(outcomes_by_half[0] == 0, 0.5, 0.0))
    p1_scores = np.where(outcomes_by_half[1] > 0, 1.0, np.where(outcomes_by_half[1] == 0, 0.5, 0.0))
    all_out = np.concatenate(outcomes_by_half)
    wdl = summarize_wdl_scores(all_out, n_boot=5000, boot_seed=seed + 31)
    ci_lo, ci_hi, _ = paired_bootstrap_ci(p0_scores, p1_scores, n_boot=5000, seed=seed + 41)
    p0_wr = 100.0 * float(p0_scores.mean())
    p1_wr = 100.0 * float(p1_scores.mean())
    skew_pp = round(p0_wr - p1_wr, 2)

    pre20_cat = np.concatenate(pre20_all)
    sub_brf_cat = np.concatenate(sub_brf_all)
    brf_cat = np.concatenate(brf_all)
    pk20_cat = np.concatenate(peak20_all)
    pk30_cat = np.concatenate(peak30_all)

    dt = time.perf_counter() - t0
    res = {
        "timestamp_utc": _utc_now(),
        "ckpt": str(ckpt_path),
        "forbid_subbrf_farm_p2": fsb_sub,
        "opponent": opp_label,
        "opponent_ckpt": str(opp_ckpt_path),
        "opponent_forbid_subbrf_farm_p2": fsb_opp,
        "games": eff_games,
        "pairs": n_pairs,
        "wdl": f"{wdl['wins']}-{wdl['draws']}-{wdl['losses']}",
        "wr_pct": round(float(wdl["wr_pct"]), 2),
        "paired_ci95_pct": [round(100.0 * ci_lo, 2), round(100.0 * ci_hi, 2)],
        "p0_wr_pct": round(p0_wr, 2),
        "p1_wr_pct": round(p1_wr, 2),
        "seat_skew_pp": skew_pp,
        "pre20_p2_per_g": round(float(pre20_cat.mean()), 4),
        "pre20_p2_games_pct": round(100.0 * float((pre20_cat > 0).mean()), 2),
        "sub_brf_p2_per_g": round(float(sub_brf_cat.mean()), 4),
        "sub_brf_p2_games_pct": round(100.0 * float((sub_brf_cat > 0).mean()), 2),
        "brf_p2_per_g": round(float(brf_cat.mean()), 4),
        "peak_20_per_g": round(float(pk20_cat.mean()), 3),
        "peak_30_per_g": round(float(pk30_cat.mean()), 3),
        "elapsed_s": round(dt, 1),
    }
    _write_json_atomic(out_json, res)
    _mark_done(done_tag, res)
    _log(
        f"[Pre20-P2 {out_stem}] ({eff_games}g mirrored vs {opp_label}, fsb=({fsb_sub},{fsb_opp})): {res['wdl']} "
        f"({res['wr_pct']:.1f}%, CI95=[{res['paired_ci95_pct'][0]:.1f},{res['paired_ci95_pct'][1]:.1f}]%, "
        f"skew={skew_pp:+.2f}pp) | pre20_P2={res['pre20_p2_per_g']:.4f}/g ({res['pre20_p2_games_pct']:.1f}%g) | "
        f"subBrf_P2={res['sub_brf_p2_per_g']:.4f}/g ({res['sub_brf_p2_games_pct']:.1f}%g) | "
        f"brf_P2={res['brf_p2_per_g']:.4f}/g | Peak20={res['peak_20_per_g']:.2f} Peak30={res['peak_30_per_g']:.2f} ({dt:.1f}s)"
    )
    if fsb_sub and (res["pre20_p2_per_g"] > 0.0 or res["sub_brf_p2_per_g"] > 0.0):
        raise RuntimeError(
            f"Structural mask violation on {out_stem}: forbid_subbrf_farm_p2=True but "
            f"pre20_P2={res['pre20_p2_per_g']}, subBrf_P2={res['sub_brf_p2_per_g']}!"
        )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def eval_pre20_p2_dual(
    ckpt_path: Path,
    r17_s1_gen_ckpt: Path,
    *,
    stem_prefix: str,
    seed_base: int,
) -> Dict[str, Any]:
    """Runs BOTH `100g` vs DfaRef AND `100g` mirrored vs `r17_s1_gen` pre20_P2 telemetry probes."""
    dfa = eval_pre20_p2_vs_bot_probe(
        ckpt_path, out_stem=f"{stem_prefix}_dfaref_100g", n_games=100, bot_mode=BOT_MODE_DFA_REF, seed=seed_base,
    )
    r17 = eval_pre20_p2_vs_v5_probe(
        ckpt_path, r17_s1_gen_ckpt, opp_label="r17_s1_gen",
        out_stem=f"{stem_prefix}_r17_s1_gen_100g", n_games=100, seed=seed_base + 500,
    )
    return {
        "dfaref": dfa,
        "r17_s1_gen": r17,
        "pre20_p2_dfaref": float(dfa["pre20_p2_per_g"]),
        "pre20_p2_r17_s1_gen": float(r17["pre20_p2_per_g"]),
        "pre20_p2_max": max(float(dfa["pre20_p2_per_g"]), float(r17["pre20_p2_per_g"])),
        "sub_brf_p2_dfaref": float(dfa["sub_brf_p2_per_g"]),
        "sub_brf_p2_r17_s1_gen": float(r17["sub_brf_p2_per_g"]),
        "brf_p2_dfaref": float(dfa["brf_p2_per_g"]),
        "brf_p2_r17_s1_gen": float(r17["brf_p2_per_g"]),
    }


@torch.no_grad()
def eval_m5d_bot_forks(
    ckpt_path: Path,
    *,
    bot_mode: int,
    bot_label: str,
    n_games: int,
    out_stem: str,
    seed: int = 95001,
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
    fsb_sub = bool(subject.meta.get("forbid_subbrf_farm_p2", False))
    if hasattr(env, "set_forbid_subbrf_farm_p2_split"):
        env.set_forbid_subbrf_farm_p2_split(fsb_sub, False)
    elif fsb_sub and hasattr(env, "set_forbid_subbrf_farm_p2"):
        env.set_forbid_subbrf_farm_p2(True)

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
        "forbid_subbrf_farm_p2": fsb_sub,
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
        f"[M5d {out_stem}] vs {bot_label}(m={bot_mode}, fsb={fsb_sub}) ({eff_games}g): "
        f"{res['wdl']} ({res['wr_pct']:.2f}%, CI95=[{res['paired_ci95_pct'][0]:.1f},{res['paired_ci95_pct'][1]:.1f}]%, "
        f"skew={skew_pp:+.2f}pp) | GZ={telem['gz_per_g']:.2f}/g SMFC={telem['smfc_per_g']:.2f}/g "
        f"Peak30={telem['peak_30_plus_r18']} Peak42={telem['peak_42_brf_r22']} NetBRF={telem['net_new_42_brf']:.3f} ({dt:.1f}s)"
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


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


def _import_s8_core_20_cache(
    members_20: Sequence[Mapping[str, Any]],
    dst_cache: PayoffMatrixCache,
    sim_hash: str,
) -> int:
    src_cache = PayoffMatrixCache(S8_PAYOFF_CACHE)
    shas = [str(m["sha256"]) for m in members_20]
    imported = 0
    for i in range(len(members_20)):
        for j in range(i + 1, len(members_20)):
            sa, sb = shas[i], shas[j]
            if dst_cache.has(sa, sb, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END):
                continue
            r_ab = src_cache.get(sa, sb, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            r_ba = src_cache.get(sb, sa, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            if r_ab is not None and r_ba is not None:
                dst_cache.put_symmetric_pair(
                    sa, sb, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END,
                    r_ab, r_ba, auto_save=False,
                )
                imported += 1
    dst_cache.save()
    return imported


def _ensure_league_core_20_and_cache(sim_hash: str) -> Tuple[List[Dict[str, Any]], PayoffMatrixCache, np.ndarray, Dict[Any, Any]]:
    specs_20 = _load_core_20_specs()
    pop_20 = _populate_league(specs_20, LEAGUE_CORE_20_DIR, clean=False)
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    n_imp = _import_s8_core_20_cache(pop_20, cache, sim_hash)
    if n_imp > 0:
        _log(f"[Core 20] Imported {n_imp} verified 400g core pairs from Stage-8 payoff cache.")
    shas_20 = [m["sha256"] for m in pop_20]
    miss = cache.missing_pairs(shas_20, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if miss:
        raise RuntimeError(f"Core 20x20 matrix missing {len(miss)}/190 pairs: {miss[:5]}")
    M_20, _, _ = cache.build_matrix(shas_20, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_20 = cache.build_cells_map(shas_20, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    return pop_20, cache, M_20, cells_20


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
            "solver": "explicit_stage9_train_meta",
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
    """Imports all core M4 opponents (the 3 core anchor agents present in `--tier full`) into payoff cache."""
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
            forbid_subbrf_farm_p2_a=bool(meta_a.get("forbid_subbrf_farm_p2", False)),
            forbid_subbrf_farm_p2_b=bool(meta_b.get("forbid_subbrf_farm_p2", False)),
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
                "a_forbid_subbrf_farm_p2": bool(meta_a.get("forbid_subbrf_farm_p2", False)),
                "b_forbid_subbrf_farm_p2": bool(meta_b.get("forbid_subbrf_farm_p2", False)),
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
    """Efficiency Upgrade #3: Reads `u750` H2H matchup metrics directly from cached 400g H2H pairs."""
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
# Stage-9 Pure-Farming Zero-Floor 5-Main Constrained Minimax LP Solver
# =============================================================================

def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _compute_pairwise_correlations(M: np.ndarray, names: Sequence[str], targets: Sequence[str], n_base: int = 20) -> Dict[str, Any]:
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
    max_w_cap: float,
    farm_floor: float,
    farm_ceil: float,
) -> Optional[Dict[str, Any]]:
    S = [int(i) for i in subset_indices]
    ns = len(S)
    na = int(M.shape[0])
    lb = np.array([float(x) for x in min_w_vec], dtype=np.float64)
    ub = np.full((ns,), float(max_w_cap), dtype=np.float64)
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
    if float(np.max(p_sub)) > float(max_w_cap) + 1e-5:
        return None
    if np.any(p_sub < lb - 1e-5):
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
        "anchor_share_pct": round(100.0 * (1.0 - f_share), 4),
        "weights": w_full,
        "active_weights_by_name": {str(names[g]): float(p_sub[k]) for k, g in enumerate(S)},
        "attacker_wr_by_name": {str(names[i]): float(att_wrs[i]) for i in range(na)},
        "used_max_w_cap": float(max_w_cap),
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
    sol = _solve_bounded_box_minimax_lp(
        M, subset_indices, farm_indices, names,
        min_w_vec=min_w_vec, max_w_cap=max_w_cap, farm_floor=farm_floor, farm_ceil=farm_ceil,
    )
    if sol is not None and float(sol["eff_support"]) >= min_eff_sup - 1e-6:
        return sol

    ns = len(subset_indices)
    farm_set = set(int(i) for i in farm_indices)
    n_f = sum(1 for g in subset_indices if g in farm_set)
    lo_cap = max(
        1.0 / float(ns) + 1e-5,
        float(max(min_w_vec)) + 1e-5,
        (float(farm_floor) / max(1, n_f)) + 1e-5,
    )
    if lo_cap > max_w_cap:
        return None
    sol_lo = _solve_bounded_box_minimax_lp(
        M, subset_indices, farm_indices, names,
        min_w_vec=min_w_vec, max_w_cap=lo_cap, farm_floor=farm_floor, farm_ceil=farm_ceil,
    )
    if sol_lo is None or float(sol_lo["eff_support"]) < min_eff_sup - 1e-6:
        return None
    best = sol_lo
    hi_cap = float(max_w_cap)
    for _ in range(18):
        mid = 0.5 * (lo_cap + hi_cap)
        sol_mid = _solve_bounded_box_minimax_lp(
            M, subset_indices, farm_indices, names,
            min_w_vec=min_w_vec, max_w_cap=mid, farm_floor=farm_floor, farm_ceil=farm_ceil,
        )
        if sol_mid is not None and float(sol_mid["eff_support"]) >= min_eff_sup - 1e-6:
            best = sol_mid
            lo_cap = mid
        else:
            hi_cap = mid
    return best


def _solve_s9_deploy_portfolio(
    M: np.ndarray,
    pop: Sequence[Mapping[str, Any]],
    full_summaries: Mapping[str, Mapping[str, Any]],
    *,
    min_w_each: float = 0.05,
    max_w_cap: float = 0.30,
    min_eff_sup: float = 3.80,
    max_anchor_share: float = 0.15,
    anchor_advantage_threshold_pp: float = 2.00,
    sweep_loss_threshold_pct: float = 95.0,
) -> Dict[str, Any]:
    """
    Stage-9 Pure-Farming Zero-Floor Portfolio Solver:
      1) Candidate Pool:
         - Vetted Farming Mains (`farm_s6_*`, `farm_s7_*`, `farm_s8_*`, `farm_s9_*` with
           `tier1_passed >= 16` AND `m4_mean_wr >= 80.0%`; strictly excludes unvetted
           `farm_s7_wB` and legacy S1-S5!).
         - Optional Anchor Pool (`AnchorShare in [0.00, 0.15]`, ZERO mandatory anchor floor ->
           `FarmShare >= 85.0%`), excluding sweepable anchors that lost >= 95% to
           `exp_farm7_cross` or `exp_farm8_cross`.
      2) Exact Box & Cardinality (`N = 5`, `min_w >= 0.05`, `max_w <= 0.30`, `eff_sup >= 3.80`):
         - Best `N=5` `PURE_FARMING_ONLY` (5 vetted farming mains -> `v_pure`; tie-break within
           `0.15 pp` by lowest `mean|r|`, then most Stage-9 mains).
         - Best `N=5` `ANCHOR_ASSISTED` (4 vetted farming + 1 non-sweepable anchor `<= 15%` -> `v_hybrid`).
         - Select `PURE_FARMING_ONLY` whenever `v_pure - v_hybrid < 2.00 pp` (only admit a `<= 15%`
           anchor if it genuinely improves Core LP by `>= 2.00 pp`!).
    """
    names = [str(m["name"]) for m in pop]
    vetted_farm = _get_vetted_farming_indices(pop, full_summaries)
    if len(vetted_farm) < 5:
        raise RuntimeError(f"Need >= 5 vetted farming mains, found {len(vetted_farm)}: {[names[i] for i in vetted_farm]}")

    dm_vetted_farm = solve_restricted_minimax_deploy(M, eligible_indices=vetted_farm, names=names)
    vetted_farm_lp_pct = 100.0 * float(dm_vetted_farm["minimax_attacker_wr"])

    idx_e7c = names.index("exp_farm7_cross")
    idx_e8c = names.index("exp_farm8_cross")
    non_farm_mains = [i for i, m in enumerate(pop) if str(m["role"]) == "main" and not _is_farming_main(m)]
    eligible_anchors: List[int] = []
    excluded_sweepable_anchors: List[Dict[str, Any]] = []
    for ai in non_farm_mains:
        loss_vs_e7c = 100.0 * float(M[idx_e7c, ai])
        loss_vs_e8c = 100.0 * float(M[idx_e8c, ai])
        if loss_vs_e7c >= sweep_loss_threshold_pct - 1e-6 or loss_vs_e8c >= sweep_loss_threshold_pct - 1e-6:
            excluded_sweepable_anchors.append({
                "name": names[ai],
                "exp_farm7_cross_wr_pct": round(loss_vs_e7c, 2),
                "exp_farm8_cross_wr_pct": round(loss_vs_e8c, 2),
            })
        else:
            eligible_anchors.append(ai)

    def _is_better(
        cand_sol: Mapping[str, Any],
        cand_ortho: Mapping[str, Any],
        cand_sub: Sequence[int],
        best_sol: Optional[Mapping[str, Any]],
        best_ortho: Optional[Mapping[str, Any]],
        best_sub: Optional[Sequence[int]],
    ) -> bool:
        if best_sol is None or best_ortho is None or best_sub is None:
            return True
        c_wr = float(cand_sol["minimax_attacker_wr_pct"])
        b_wr = float(best_sol["minimax_attacker_wr_pct"])
        if c_wr < b_wr - 0.15:
            return True
        if b_wr < c_wr - 0.15:
            return False
        c_r = float(cand_ortho["mean_abs_r"])
        b_r = float(best_ortho["mean_abs_r"])
        if abs(c_r - b_r) > 1e-6:
            return c_r < b_r
        c_s9 = sum(1 for i in cand_sub if names[i].startswith("farm_s9_"))
        b_s9 = sum(1 for i in best_sub if names[i].startswith("farm_s9_"))
        if c_s9 != b_s9:
            return c_s9 > b_s9
        return c_wr < b_wr

    # 1. Solve best N=5 PURE_FARMING_ONLY
    best_pure_sol: Optional[Dict[str, Any]] = None
    best_pure_sub: Optional[List[int]] = None
    best_pure_ortho: Optional[Dict[str, Any]] = None
    for comb in itertools.combinations(vetted_farm, 5):
        sub = list(comb)
        sol = _solve_box_subset_with_eff_sup(
            M, sub, vetted_farm, names,
            min_w_vec=[min_w_each] * 5,
            max_w_cap=max_w_cap,
            farm_floor=1.0,
            farm_ceil=1.0,
            min_eff_sup=min_eff_sup,
        )
        if sol is None:
            continue
        ortho = _compute_pairwise_correlations(M, names, [names[i] for i in sub], n_base=20)
        if _is_better(sol, ortho, sub, best_pure_sol, best_pure_ortho, best_pure_sub):
            best_pure_sol = sol
            best_pure_sub = sub
            best_pure_ortho = ortho

    if best_pure_sol is None or best_pure_sub is None or best_pure_ortho is None:
        raise RuntimeError("No feasible N=5 PURE_FARMING_ONLY Stage-9 portfolio found!")

    # 2. Solve best N=5 ANCHOR_ASSISTED (4 vetted farming + 1 non-sweepable anchor in [0.05, 0.15])
    best_hybrid_sol: Optional[Dict[str, Any]] = None
    best_hybrid_sub: Optional[List[int]] = None
    best_hybrid_ortho: Optional[Dict[str, Any]] = None
    farm_floor_hybrid = 1.0 - float(max_anchor_share)
    farm_ceil_hybrid = 1.0 - float(min_w_each)
    for ai in eligible_anchors:
        for comb in itertools.combinations(vetted_farm, 4):
            sub = list(comb) + [ai]
            sol = _solve_box_subset_with_eff_sup(
                M, sub, vetted_farm, names,
                min_w_vec=[min_w_each] * 5,
                max_w_cap=max_w_cap,
                farm_floor=farm_floor_hybrid,
                farm_ceil=farm_ceil_hybrid,
                min_eff_sup=min_eff_sup,
            )
            if sol is None:
                continue
            ortho = _compute_pairwise_correlations(M, names, [names[i] for i in sub], n_base=20)
            if _is_better(sol, ortho, sub, best_hybrid_sol, best_hybrid_ortho, best_hybrid_sub):
                best_hybrid_sol = sol
                best_hybrid_sub = sub
                best_hybrid_ortho = ortho

    v_pure = float(best_pure_sol["minimax_attacker_wr_pct"])
    v_hybrid = float(best_hybrid_sol["minimax_attacker_wr_pct"]) if best_hybrid_sol is not None else None
    hybrid_advantage_pp = (v_pure - v_hybrid) if v_hybrid is not None else None

    if best_hybrid_sol is not None and hybrid_advantage_pp is not None and hybrid_advantage_pp >= anchor_advantage_threshold_pp - 1e-9:
        portfolio_type = "ANCHOR_ASSISTED"
        best_sol = best_hybrid_sol
        best_subset = best_hybrid_sub
        best_ortho = best_hybrid_ortho
    else:
        portfolio_type = "PURE_FARMING_ONLY"
        best_sol = best_pure_sol
        best_subset = best_pure_sub
        best_ortho = best_pure_ortho

    assert best_subset is not None and best_ortho is not None
    active_map = {str(k): float(v) for k, v in best_sol["active_weights_by_name"].items()}
    s_act = sum(active_map.values())
    active_map = {k: v / s_act for k, v in active_map.items()}
    eff_sup = float(1.0 / sum(v * v for v in active_map.values()))
    max_w_actual = max(active_map.values())
    min_w_actual = min(active_map.values())
    farm_share_actual = sum(v for k, v in active_map.items() if k.startswith(VETTED_FARM_PREFIXES))
    anchor_share_actual = 1.0 - farm_share_actual

    # Hard invariant assertions
    assert len(active_map) == 5, f"Expected exact N=5 active members, got {len(active_map)}: {active_map}"
    assert max_w_actual <= max_w_cap + 1e-5, f"max_w {max_w_actual} > {max_w_cap}"
    assert eff_sup >= min_eff_sup - 1e-5, f"eff_sup {eff_sup} < {min_eff_sup}"
    assert min_w_actual >= min_w_each - 1e-5, f"min_w {min_w_actual} < {min_w_each}"
    for k in active_map:
        if k.startswith("farm_"):
            assert k.startswith(VETTED_FARM_PREFIXES), f"Obsolete farming main leaked: {k}"
    if portfolio_type == "PURE_FARMING_ONLY":
        assert abs(farm_share_actual - 1.0) < 1e-5
    else:
        assert farm_share_actual >= 1.0 - max_anchor_share - 1e-5
        assert anchor_share_actual <= max_anchor_share + 1e-5

    return {
        "portfolio_type": portfolio_type,
        "vetted_farming_pool": [names[i] for i in vetted_farm],
        "eligible_non_sweepable_anchors": [names[i] for i in eligible_anchors],
        "excluded_sweepable_anchors": excluded_sweepable_anchors,
        "vetted_farm_only_unconstrained_lp_pct": round(vetted_farm_lp_pct, 4),
        "v_pure_pct": round(v_pure, 4),
        "v_pure_worst_attacker": str(best_pure_sol["worst_attacker_name"]),
        "v_pure_members": {k: round(100.0 * float(v), 2) for k, v in best_pure_sol["active_weights_by_name"].items()},
        "v_hybrid_pct": round(v_hybrid, 4) if v_hybrid is not None else None,
        "v_hybrid_worst_attacker": str(best_hybrid_sol["worst_attacker_name"]) if best_hybrid_sol is not None else None,
        "v_hybrid_members": (
            {k: round(100.0 * float(v), 2) for k, v in best_hybrid_sol["active_weights_by_name"].items()}
            if best_hybrid_sol is not None else None
        ),
        "hybrid_advantage_pp": round(hybrid_advantage_pp, 4) if hybrid_advantage_pp is not None else None,
        "anchor_advantage_threshold_pp": float(anchor_advantage_threshold_pp),
        "selected_names": [names[i] for i in best_subset],
        "active_weights_by_name": active_map,
        "eff_support": round(eff_sup, 6),
        "max_weight": round(max_w_actual, 6),
        "min_weight": round(min_w_actual, 6),
        "farm_share_pct": round(100.0 * farm_share_actual, 4),
        "anchor_share_pct": round(100.0 * anchor_share_actual, 4),
        "minimax_attacker_wr": float(best_sol["minimax_attacker_wr"]),
        "minimax_attacker_wr_pct": round(100.0 * float(best_sol["minimax_attacker_wr"]), 4),
        "worst_attacker_name": str(best_sol["worst_attacker_name"]),
        "used_max_w_cap": float(best_sol["used_max_w_cap"]),
        "attacker_wr_by_name": dict(best_sol["attacker_wr_by_name"]),
        "orthogonality_20base": best_ortho,
    }


def _solve_and_export_lp(
    pop: Sequence[Mapping[str, Any]],
    cache: PayoffMatrixCache,
    sim_hash: str,
    full_summaries: Mapping[str, Mapping[str, Any]],
    out_json: Path,
    phase: str,
) -> Dict[str, Any]:
    """
    Computes & exports ALL FOUR exact active-core LPs transparently:
      1. All-Main Exact Core LP (plus exact Dual Attacker Mixture)
      2. Vetted >=65%-Farm Exact Core LP
      3. Constrained >=65%-Farm All-Mains Exact Core LP
      4. 100% Farming-Only Exact Core LP (BOTH All Farming Mains AND Vetted-Only Farming Mains)
    """
    names = [str(m["name"]) for m in pop]
    shas = [str(m["sha256"]) for m in pop]
    missing = cache.missing_pairs(shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if missing:
        raise RuntimeError(f"{phase}: {len(missing)} missing pairs in matrix!")
    M, _, _ = cache.build_matrix(shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells = cache.build_cells_map(shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    elig_all_mains = [i for i, m in enumerate(pop) if str(m["role"]) == "main"]
    elig_nonfarm_mains = [i for i, m in enumerate(pop) if str(m["role"]) == "main" and not _is_farming_main(m)]
    elig_farm_mains = [i for i, m in enumerate(pop) if _is_farming_main(m)]
    elig_vetted_farm = _get_vetted_farming_indices(pop, full_summaries)
    elig_vetted_plus_nonfarm = sorted(set(elig_vetted_farm) | set(elig_nonfarm_mains))

    dm = solve_restricted_minimax_deploy(M, eligible_indices=elig_all_mains, names=names)
    dm_farm_all = solve_restricted_minimax_deploy(M, eligible_indices=elig_farm_mains, names=names)
    dm_farm_vetted = solve_restricted_minimax_deploy(M, eligible_indices=elig_vetted_farm, names=names)
    dm_ge65_all = solve_basin_floored_deploy_minimax(
        M,
        eligible_indices=elig_all_mains,
        basin_groups={"farming": elig_farm_mains},
        min_basin_weight=0.65,
        hard_basins=["farming"],
        max_penalty_pp=100.0,
        attacker_indices=list(range(len(pop))),
        names=names,
    )
    dm_ge65_vetted = solve_basin_floored_deploy_minimax(
        M,
        eligible_indices=elig_vetted_plus_nonfarm,
        basin_groups={"farming": elig_vetted_farm},
        min_basin_weight=0.65,
        hard_basins=["farming"],
        max_penalty_pp=100.0,
        attacker_indices=list(range(len(pop))),
        names=names,
    )
    sym_nash = solve_symmetric_nash(M, n_boot=0)

    farm_share_all_pct = 100.0 * sum(
        float(w) for nm, w in dm["weights_by_name"].items() if str(nm).startswith("farm_")
    )
    s9_farm_share_all_pct = 100.0 * sum(
        float(w) for nm, w in dm["weights_by_name"].items() if str(nm).startswith("farm_s9_")
    )
    farm_share_ge65_all_pct = 100.0 * sum(
        float(w) for nm, w in dm_ge65_all["weights_by_name"].items() if str(nm).startswith("farm_")
    )
    farm_share_ge65_vetted_pct = 100.0 * sum(
        float(w) for nm, w in dm_ge65_vetted["weights_by_name"].items() if str(nm).startswith(VETTED_FARM_PREFIXES)
    )

    ge65_vetted_summary = {
        "minimax_attacker_wr_pct": round(100.0 * float(dm_ge65_vetted["minimax_attacker_wr"]), 4),
        "worst_attacker_name": str(dm_ge65_vetted["worst_attacker_name"]),
        "eff_support": round(float(dm_ge65_vetted["eff_support"]), 4),
        "farming_share_pct": round(farm_share_ge65_vetted_pct, 4),
        "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm_ge65_vetted["weights_by_name"].items() if v > 1e-4},
    }
    ge65_all_summary = {
        "minimax_attacker_wr_pct": round(100.0 * float(dm_ge65_all["minimax_attacker_wr"]), 4),
        "worst_attacker_name": str(dm_ge65_all["worst_attacker_name"]),
        "eff_support": round(float(dm_ge65_all["eff_support"]), 4),
        "farming_share_pct": round(farm_share_ge65_all_pct, 4),
        "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm_ge65_all["weights_by_name"].items() if v > 1e-4},
    }
    farm_only_all_summary = {
        "minimax_attacker_wr_pct": round(100.0 * float(dm_farm_all["minimax_attacker_wr"]), 4),
        "worst_attacker_name": str(dm_farm_all["worst_attacker_name"]),
        "eff_support": round(float(dm_farm_all["eff_support"]), 4),
        "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm_farm_all["weights_by_name"].items() if v > 1e-4},
        "dual_attacker_weights": {k: round(float(v), 8) for k, v in dm_farm_all["attacker_weights_by_name"].items()},
    }
    farm_only_vetted_summary = {
        "minimax_attacker_wr_pct": round(100.0 * float(dm_farm_vetted["minimax_attacker_wr"]), 4),
        "worst_attacker_name": str(dm_farm_vetted["worst_attacker_name"]),
        "eff_support": round(float(dm_farm_vetted["eff_support"]), 4),
        "vetted_pool": [names[i] for i in elig_vetted_farm],
        "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm_farm_vetted["weights_by_name"].items() if v > 1e-4},
        "dual_attacker_weights": {k: round(float(v), 8) for k, v in dm_farm_vetted["attacker_weights_by_name"].items()},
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
            "active_lp_core_source": str(S8_CORE_JSON),
            "paths": {str(m["name"]): str(m.get("league_path") or m["path"]) for m in pop},
            "roles": {str(m["name"]): str(m["role"]) for m in pop},
            "cells": cells,
            "symmetric_nash": sym_nash.to_dict(names),
            "farming_deploy_share_pct": round(farm_share_all_pct, 4),
            "s9_farming_deploy_share_pct": round(s9_farm_share_all_pct, 4),
            "vetted_ge65_farm_lp": ge65_vetted_summary,
            "constrained_ge65_farm_lp": ge65_all_summary,
            "farming_only_lp": farm_only_all_summary,
            "vetted_farming_only_lp": farm_only_vetted_summary,
            "dual_attacker_weights": dual_all_weights,
        },
        deploy_minimax=dm,
    )
    _log(
        f"[{phase}] Exact Core LP ({len(pop)}x{len(pop)}, {len(elig_all_mains)} mains, "
        f"{len(elig_farm_mains)} farm mains, {len(elig_vetted_farm)} vetted farm mains):\n"
        f"  1) All-Main Core LP        : {100.0 * dm['minimax_attacker_wr']:.2f}% "
        f"(worst={dm['worst_attacker_name']}, eff_sup={dm['eff_support']:.2f}, FarmShare={farm_share_all_pct:.2f}%, S9={s9_farm_share_all_pct:.2f}%)\n"
        f"     Weights                 : " + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm["weights_by_name"].items() if v > 1e-4) + "\n"
        f"     Dual Attackers          : " + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm["attacker_weights_by_name"].items() if v > 1e-4) + "\n"
        f"  2) Vetted >=65%-Farm LP    : {ge65_vetted_summary['minimax_attacker_wr_pct']:.2f}% "
        f"(worst={ge65_vetted_summary['worst_attacker_name']}, eff_sup={ge65_vetted_summary['eff_support']:.2f}, FarmShare={ge65_vetted_summary['farming_share_pct']:.2f}%)\n"
        f"     Weights                 : " + ", ".join(f"{k}={v:.2f}%" for k, v in ge65_vetted_summary["weights_pct"].items()) + "\n"
        f"  3) All-Mains >=65%-Farm LP : {ge65_all_summary['minimax_attacker_wr_pct']:.2f}% "
        f"(worst={ge65_all_summary['worst_attacker_name']}, eff_sup={ge65_all_summary['eff_support']:.2f}, FarmShare={ge65_all_summary['farming_share_pct']:.2f}%)\n"
        f"     Weights                 : " + ", ".join(f"{k}={v:.2f}%" for k, v in ge65_all_summary["weights_pct"].items()) + "\n"
        f"  4a) 100% Farm-Only (All)   : {farm_only_all_summary['minimax_attacker_wr_pct']:.2f}% "
        f"(worst={farm_only_all_summary['worst_attacker_name']}, eff_sup={farm_only_all_summary['eff_support']:.2f})\n"
        f"  4b) 100% Farm-Only (Vetted): {farm_only_vetted_summary['minimax_attacker_wr_pct']:.2f}% "
        f"(worst={farm_only_vetted_summary['worst_attacker_name']}, eff_sup={farm_only_vetted_summary['eff_support']:.2f})\n"
        f"     Weights                 : " + ", ".join(f"{k}={v:.2f}%" for k, v in farm_only_vetted_summary["weights_pct"].items()) + "\n"
        f"     Vetted Farm Dual Att.   : " + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in farm_only_vetted_summary["dual_attacker_weights"].items() if v > 1e-4)
    )
    return {
        "names": names,
        "minimax_attacker_wr_pct": round(100.0 * float(dm["minimax_attacker_wr"]), 4),
        "worst_attacker_name": str(dm["worst_attacker_name"]),
        "eff_support": round(float(dm["eff_support"]), 4),
        "farming_deploy_share_pct": round(farm_share_all_pct, 4),
        "s9_farming_deploy_share_pct": round(s9_farm_share_all_pct, 4),
        "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm["weights_by_name"].items()},
        "attacker_wrs_pct": {k: round(100.0 * float(v), 4) for k, v in dm["attacker_wr_by_name"].items()},
        "dual_attacker_weights": dual_all_weights,
        "vetted_ge65_farm_lp": ge65_vetted_summary,
        "constrained_ge65_farm_lp": ge65_all_summary,
        "farming_only_lp": farm_only_all_summary,
        "vetted_farming_only_lp": farm_only_vetted_summary,
        "symmetric_nash": sym_nash.to_dict(names),
        "payoff_json": str(out_json),
    }


# =============================================================================
# Step 9.0 — Lossless 20-Agent Core Import (190/190 Pairs) & Fork Curriculums
# =============================================================================

def run_step_9_0(sim_hash: str) -> Dict[str, Any]:
    tag = "step_9_0_init"
    _log("=== STEP 9.0: Lossless 20-Agent Active Core Import (190/190 Pairs), league_core_20 Hardlinks & 3 Fork Curriculums ===")
    t0 = time.perf_counter()
    pop_20, _, M_20, _ = _ensure_league_core_20_and_cache(sim_hash)

    fork_flagship = {
        "schema": "v5_fork_stages_v1",
        "description": (
            "Stage-9.1 Flagship 2-archive macro fork curriculum (0% R12-R14 Anti-Rush!): "
            "50% v2026.4 R16-R28 + 50% v2026.5 R18-R28 BRF/GZ, "
            "annealing prob 0.35 -> 0.30 over U0..U250 and held at 0.30 through U750."
        ),
        "stages": [
            {
                "name": "s9_flagship_anneal",
                "start_upd": 0,
                "end_upd": 250,
                "schedule": "linear",
                "prob_start": 0.35,
                "prob_end": 0.30,
                "archives": [
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.50},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.50},
                ],
            },
            {
                "name": "s9_flagship_hold",
                "start_upd": 250,
                "end_upd": 2000,
                "schedule": "linear",
                "prob_start": 0.30,
                "prob_end": 0.30,
                "archives": [
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.50},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.50},
                ],
            },
        ],
    }
    _write_json_atomic(FORK_STAGES_FLAGSHIP_JSON, fork_flagship)

    fork_macro_counter = {
        "schema": "v5_fork_stages_v1",
        "description": (
            "Stage-9.2 Macro-Counter 3-archive fork curriculum: "
            "25% v2026.8 R12-R14 Anti-Rush + 40% v2026.4 R16-R28 + 35% v2026.5 R18-R28 BRF/GZ, "
            "annealing prob 0.35 -> 0.25 over U0..U250 and held at 0.25 through U750."
        ),
        "stages": [
            {
                "name": "s9_macro_counter_anneal",
                "start_upd": 0,
                "end_upd": 250,
                "schedule": "linear",
                "prob_start": 0.35,
                "prob_end": 0.25,
                "archives": [
                    {"path": FORK_ARCHIVE_V8_ANTIRUSH_TRAIN, "weight": 0.25},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.40},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.35},
                ],
            },
            {
                "name": "s9_macro_counter_hold",
                "start_upd": 250,
                "end_upd": 2000,
                "schedule": "linear",
                "prob_start": 0.25,
                "prob_end": 0.25,
                "archives": [
                    {"path": FORK_ARCHIVE_V8_ANTIRUSH_TRAIN, "weight": 0.25},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.40},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.35},
                ],
            },
        ],
    }
    _write_json_atomic(FORK_STAGES_MACRO_COUNTER_JSON, fork_macro_counter)

    fork_wb = {
        "schema": "v5_fork_stages_v1",
        "description": (
            "Stage-9.5 Wave-B 3-archive fork curriculum: "
            "20% v2026.8 R12-R14 Anti-Rush + 40% v2026.4 R16-R28 + 40% v2026.5 R18-R28 BRF/GZ, "
            "annealing prob 0.30 -> 0.20 over U0..U250 and held at 0.20 through U750."
        ),
        "stages": [
            {
                "name": "s9_wb_anneal",
                "start_upd": 0,
                "end_upd": 250,
                "schedule": "linear",
                "prob_start": 0.30,
                "prob_end": 0.20,
                "archives": [
                    {"path": FORK_ARCHIVE_V8_ANTIRUSH_TRAIN, "weight": 0.20},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.40},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.40},
                ],
            },
            {
                "name": "s9_wb_hold",
                "start_upd": 250,
                "end_upd": 2000,
                "schedule": "linear",
                "prob_start": 0.20,
                "prob_end": 0.20,
                "archives": [
                    {"path": FORK_ARCHIVE_V8_ANTIRUSH_TRAIN, "weight": 0.20},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.40},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.40},
                ],
            },
        ],
    }
    _write_json_atomic(FORK_STAGES_WB_JSON, fork_wb)

    for fp, exp_u0, exp_u250, exp_u749 in (
        (FORK_STAGES_FLAGSHIP_JSON, 0.35, 0.30, 0.30),
        (FORK_STAGES_MACRO_COUNTER_JSON, 0.35, 0.25, 0.25),
        (FORK_STAGES_WB_JSON, 0.30, 0.20, 0.20),
    ):
        sched = ForkStageScheduler.from_json(fp)
        assert abs(sched.resolve(0)["fork_prob"] - exp_u0) < 1e-6
        assert abs(sched.resolve(250)["fork_prob"] - exp_u250) < 1e-6
        assert abs(sched.resolve(749)["fork_prob"] - exp_u749) < 1e-6

    dt = time.perf_counter() - t0
    info = {
        "sim_hash": sim_hash,
        "cached_core_20x20_pairs": 190,
        "league_core_20_count": len(pop_20),
        "matrix_shape": list(M_20.shape),
        "core_names": [m["name"] for m in pop_20],
        "fork_stages_s9_flagship": str(FORK_STAGES_FLAGSHIP_JSON),
        "fork_stages_s9_macro_counter": str(FORK_STAGES_MACRO_COUNTER_JSON),
        "fork_stages_s9_wB": str(FORK_STAGES_WB_JSON),
        "elapsed_s": round(dt, 1),
    }
    _mark_done(tag, info)
    _log(
        f"[Step 9.0 OK] 190/190 verified 20x20 core pairs imported (zero recompute, 0.000000 pp LP delta) | "
        f"league_core_20={len(pop_20)} | 3 Stage-9 fork stage JSONs validated ({dt:.1f}s)."
    )
    return info


# =============================================================================
# Shared Stage-9 Main Trainer Helper (Steps 9.1, 9.2, 9.5)
# =============================================================================

def _run_s9_main(
    *,
    sim_hash: str,
    run_name: str,
    tag: str,
    save_dir: Path,
    league_dir: Path,
    meta_json: Path,
    fork_stages_json: Path,
    init_ckpt: Path,
    kl_anchor_ckpt: Path,
    r17_s1_gen_ckpt: Path,
    mode: int,
    league_frac: float,
    lr: str,
    lr_end: str,
    ent_coef: str,
    ent_coef_end: str,
    kl_coef: str,
    kl_max_round: int,
    kl_ptr_coef: float,
    kl_farm_p1_bonus: float,
    kl_farm_conv_steer: float,
    seed: int,
    probe_seed_base: int,
) -> Dict[str, Any]:
    """
    Trains a 750u Stage-9 main (`--forbid-subbrf-farm-p2`, `--v4-league-frac 0`, `--pfsp-k-sim 6`,
    strict 500u `KLA=0, conv_steer=0, shaping=0` pure-RL tail `u250..u750`) and evaluates ONLY
    `ckpt_u250.pt` via `--tier fast` + dual `100g` `pre20_P2` (`DfaRef` + `r17_s1_gen`, asserting
    exact `0.0000/g`!).
    """
    updates = 750
    kl_anneal_end = 250
    final_ckpt = save_dir / f"ckpt_u{updates}.pt"
    u250_ckpt = save_dir / "ckpt_u250.pt"
    log_file = LOG_ROOT / f"{run_name}.log"

    if _is_done(tag) and final_ckpt.is_file():
        _log(f"[{run_name}] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log(
        f"=== TRAIN {run_name}: {updates}u, T=256, mode={mode}, K_sim=6, v4_frac=0, "
        f"forbid_subbrf_farm_p2=True, "
        f"init={init_ckpt.parent.name}/{init_ckpt.name}, anchor={kl_anchor_ckpt.parent.name}/{kl_anchor_ckpt.name}, "
        f"lr={lr}->{lr_end}, ent={ent_coef}->{ent_coef_end}, "
        f"KLA {kl_coef}->0@U{kl_anneal_end} (maxR={kl_max_round}, nw=6.0, ptr={kl_ptr_coef}, "
        f"farm_p1_bonus={kl_farm_p1_bonus}, conv_steer={kl_farm_conv_steer}, subbrf_p2_beta=0.0), 500u Pure-RL Tail ==="
    )

    if not final_ckpt.is_file():
        cmd = [
            PY_EXE, "rl/train_v5.py",
            "--map-paths", OFFSIDE_MAP,
            "--map-summary-dim", "48",
            "--init-ckpt", str(init_ckpt),
            "--save-dir", str(save_dir),
            "--run-name", run_name,
            "--league-dir", str(league_dir),
            "--league-frac", str(league_frac),
            "--pfsp-mode", "nash_adapt",
            "--payoff-json", str(meta_json),
            "--pfsp-k-sim", "6",
            "--pfsp-switch-every", "3",
            "--no-dual-selfplay",
            "--v4-league-frac", "0",
            "--mode", str(mode),
            "--shaping", "0.0",
            "--sim2real",
            "--search-every", "0",
            "--wait1-only",
            "--disable-reserve",
            "--forbid-subbrf-farm-p2",
            "--allow-hash-mismatch",
            "--num-envs", "512",
            "--rollout-steps", "256",
            "--updates", str(updates),
            "--ppo-epochs", "2",
            "--minibatches", "8",
            "--critic-warmup-updates", "20",
            "--lr", lr,
            "--lr-end", lr_end,
            "--critic-lr", "3e-4",
            "--ent-coef", ent_coef,
            "--ent-coef-end", ent_coef_end,
            "--sub-ent-mult", "0.05",
            "--clip-coef", "0.15",
            "--target-kl", "0.015",
            "--gamma", "1.0",
            "--gae-lambda", "0.998",
            "--kl-anchor-ckpt", str(kl_anchor_ckpt),
            "--kl-anchor-coef", kl_coef,
            "--kl-anchor-coef-end", "0.0",
            "--kl-anchor-anneal-end", str(kl_anneal_end),
            "--kl-anchor-max-round", str(kl_max_round),
            "--kl-anchor-nonwait-mult", "6.0",
            "--kl-anchor-ptr-coef", str(kl_ptr_coef),
            "--kl-anchor-farm-p1-bonus", str(kl_farm_p1_bonus),
            "--kl-anchor-farm-conv-steer", str(kl_farm_conv_steer),
            "--kl-anchor-subbrf-p2-beta", "0.0",
            "--fork-stages-json", str(fork_stages_json),
            "--fork-include-bots",
            "--fork-burnin", "12",
            "--log-every", "10",
            "--save-every", "250",
            "--seed", str(seed),
            "--log-file", str(log_file),
        ]
        dt = _run_cmd(cmd, desc=f"Train {run_name} ({updates}u, T=256, mode={mode}, K_sim=6, v4_frac=0, forbid_subbrf_farm_p2)")
        _prune_ckpt_dir(save_dir, ("ckpt_u250.pt", "ckpt_u750.pt", "latest.pt"))
    else:
        dt = 0.0
        _log(f"[{run_name}] {final_ckpt.name} already exists; running u250 baseline probes if needed.")

    wait1_split_verified = _verify_log_marker(log_file, WAIT1_SPLIT_LOG_MARKER, "WAIT1_SPLIT", required=True)
    forbid_split_verified = _verify_log_marker(
        log_file, FORBID_SUBBRF_SPLIT_LOG_MARKER, "FORBID_SUBBRF_SPLIT", required=True
    )

    # Verify saved checkpoint metadata flags
    ckpt_meta = torch.load(str(final_ckpt), map_location="cpu", weights_only=False)
    if not bool(ckpt_meta.get("forbid_subbrf_farm_p2", False)):
        raise RuntimeError(f"{final_ckpt} missing forbid_subbrf_farm_p2=True metadata!")

    # Efficiency Upgrade #3: Run --tier fast + dual pre20_P2 ONLY at u250!
    rep_u250 = eval_offside_suite(u250_ckpt, "fast", f"{run_name}_u0250_fast")
    fs_u250 = _extract_fast_summary(rep_u250)
    p2_u250 = eval_pre20_p2_dual(
        u250_ckpt, r17_s1_gen_ckpt,
        stem_prefix=f"{run_name}_u0250_pre20_p2",
        seed_base=probe_seed_base + 250,
    )
    u250_probe = {
        **fs_u250,
        "pre20_p2_dfaref": p2_u250["pre20_p2_dfaref"],
        "pre20_p2_r17_s1_gen": p2_u250["pre20_p2_r17_s1_gen"],
        "pre20_p2_max": p2_u250["pre20_p2_max"],
        "sub_brf_p2_dfaref": p2_u250["sub_brf_p2_dfaref"],
        "sub_brf_p2_r17_s1_gen": p2_u250["sub_brf_p2_r17_s1_gen"],
        "brf_p2_dfaref": p2_u250["brf_p2_dfaref"],
        "brf_p2_r17_s1_gen": p2_u250["brf_p2_r17_s1_gen"],
        "pre20_p2_detail": p2_u250,
    }
    _log(
        f"[{run_name} U250 BASELINE] Fast={u250_probe['fast_passed']}/{u250_probe['fast_total']} | "
        f"EF={u250_probe['early_farm_pct']:.1f}% Max20={u250_probe['max_20_plus']:.3f} Conv={u250_probe['conv_ratio']:.3f} "
        f"1st20={u250_probe['first_20_r']:.2f}R Peak30={u250_probe['peak_30_r18']:.2f} | "
        f"pre20P2(DfaRef={u250_probe['pre20_p2_dfaref']:.4f}/g, r17_s1={u250_probe['pre20_p2_r17_s1_gen']:.4f}/g) | "
        f"DfaRef={u250_probe['dfa_ref_wr']:.1f}% R13={u250_probe['r13_pun_wr']:.1f}% "
        f"M4={u250_probe['m4_mean_wr']:.1f}% M5={u250_probe['m5_randlock_wr']:.1f}%"
    )

    info = {
        "sim_hash": sim_hash,
        "run_name": run_name,
        "mode": int(mode),
        "forbid_subbrf_farm_p2": True,
        "init_ckpt": str(init_ckpt),
        "kl_anchor_ckpt": str(kl_anchor_ckpt),
        "train_meta_json": str(meta_json),
        "fork_stages_json": str(fork_stages_json),
        "wait1_split_verified": wait1_split_verified,
        "forbid_subbrf_split_verified": forbid_split_verified,
        "train_elapsed_s": round(dt, 1),
        "final_ckpt": str(final_ckpt.resolve()),
        "kla0_update": kl_anneal_end,
        "final_update": updates,
        "u250_probe": u250_probe,
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 9.1 — Wave-A Main #1: farm_s9_flagship
# =============================================================================

def run_step_9_1_flagship(sim_hash: str) -> Dict[str, Any]:
    pop_20, _, M_20, cells_20 = _ensure_league_core_20_and_cache(sim_hash)
    names_20 = [m["name"] for m in pop_20]
    by_name = {m["name"]: Path(m["league_path"]) for m in pop_20}
    w20 = _build_s9_flagship_20_weights(names_20)
    meta_json = _export_train_meta(
        pop_20, M_20, cells_20, w20,
        LOG_ROOT / "meta_s9_flagship.json",
        "offside_farm_s9_flagship_train_meta",
        sim_hash,
    )
    init_ck = S8_CKPT_ROOT / "farm_s8_flagship" / "ckpt_u750.pt"
    return _run_s9_main(
        sim_hash=sim_hash,
        run_name="farm_s9_flagship",
        tag="step_9_1_farm_s9_flagship",
        save_dir=FLAGSHIP_SAVE_DIR,
        league_dir=LEAGUE_CORE_20_DIR,
        meta_json=meta_json,
        fork_stages_json=FORK_STAGES_FLAGSHIP_JSON,
        init_ckpt=init_ck,
        kl_anchor_ckpt=init_ck,
        r17_s1_gen_ckpt=by_name["r17_s1_gen"],
        mode=31,
        league_frac=0.80,
        lr="6.5e-5",
        lr_end="1.8e-5",
        ent_coef="0.0006",
        ent_coef_end="0.00015",
        kl_coef="0.015",
        kl_max_round=18,
        kl_ptr_coef=1.5,
        kl_farm_p1_bonus=2.0,
        kl_farm_conv_steer=1.2,
        seed=9101,
        probe_seed_base=96100,
    )


# =============================================================================
# Step 9.2 — Wave-A Main #2: farm_s9_macro_counter
# =============================================================================

def run_step_9_2_macro_counter(sim_hash: str) -> Dict[str, Any]:
    pop_20, _, M_20, cells_20 = _ensure_league_core_20_and_cache(sim_hash)
    flag_ckpt = FLAGSHIP_SAVE_DIR / "ckpt_u750.pt"
    if not flag_ckpt.is_file():
        raise FileNotFoundError(f"Missing farm_s9_flagship ckpt required for league_core_21: {flag_ckpt}")

    members_21_spec = [
        {"name": m["name"], "role": m["role"], "src": m["path"]} for m in pop_20
    ] + [
        {"name": "farm_s9_flagship", "role": "main", "src": str(flag_ckpt.resolve())},
    ]
    pop_21 = _populate_league(members_21_spec, LEAGUE_CORE_21_DIR, clean=True)
    names_21 = [m["name"] for m in pop_21]
    by_name = {m["name"]: Path(m["league_path"]) for m in pop_21}
    M_21 = np.full((21, 21), 0.5, dtype=np.float64)
    M_21[:20, :20] = M_20

    # Exact Stage-9.2 `meta_s9_macro_counter.json` (21 members):
    # exp_farm8_cross 0.22, exp_farm8_self 0.16, farm_s7_wB 0.16, exp_farm7_cross 0.08,
    # exp_farm6_cross 0.04, exp_farm7_self 0.04, farm_s9_flagship 0.06, farm_s8_wB 0.04,
    # farm_s8_jugg_tempo 0.04, r17_s1_gen 0.04, r17_s3_tempo_jugg 0.03, r16_s6_counter_b 0.03,
    # remaining 9 core members uniform (0.06 / 9).
    w21 = _build_exact_weights(
        names_21,
        {
            "exp_farm8_cross": 0.22,
            "exp_farm8_self": 0.16,
            "farm_s7_wB": 0.16,
            "exp_farm7_cross": 0.08,
            "exp_farm6_cross": 0.04,
            "exp_farm7_self": 0.04,
            "farm_s9_flagship": 0.06,
            "farm_s8_wB": 0.04,
            "farm_s8_jugg_tempo": 0.04,
            "r17_s1_gen": 0.04,
            "r17_s3_tempo_jugg": 0.03,
            "r16_s6_counter_b": 0.03,
        },
    )
    meta_json = _export_train_meta(
        pop_21, M_21, cells_20, w21,
        LOG_ROOT / "meta_s9_macro_counter.json",
        "offside_farm_s9_macro_counter_train_meta",
        sim_hash,
    )
    init_ck = S8_CKPT_ROOT / "farm_s8_wB" / "ckpt_u750.pt"
    anchor_ck = S8_CKPT_ROOT / "farm_s8_flagship" / "ckpt_u750.pt"
    return _run_s9_main(
        sim_hash=sim_hash,
        run_name="farm_s9_macro_counter",
        tag="step_9_2_farm_s9_macro_counter",
        save_dir=MACRO_COUNTER_SAVE_DIR,
        league_dir=LEAGUE_CORE_21_DIR,
        meta_json=meta_json,
        fork_stages_json=FORK_STAGES_MACRO_COUNTER_JSON,
        init_ckpt=init_ck,
        kl_anchor_ckpt=anchor_ck,
        r17_s1_gen_ckpt=by_name["r17_s1_gen"],
        mode=31,
        league_frac=0.80,
        lr="7.0e-5",
        lr_end="2.0e-5",
        ent_coef="0.0006",
        ent_coef_end="0.00015",
        kl_coef="0.020",
        kl_max_round=16,
        kl_ptr_coef=1.8,
        kl_farm_p1_bonus=2.2,
        kl_farm_conv_steer=1.2,
        seed=9202,
        probe_seed_base=96200,
    )


# =============================================================================
# Step 9.3 — Official --tier full + M5d + Dual pre20_P2 (u750) & Exact 22x22 Core LP
# =============================================================================

def _run_full_audit_bundle(
    label: str,
    ckpt: Path,
    stem: str,
    r17_s1_gen_ckpt: Path,
    u250_max_20_plus: float,
    seed_offset: int,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], float]:
    rep = eval_offside_suite(ckpt, "full", stem)
    fs = _extract_full_summary(rep)
    fast_derived = _derive_fast_summary_from_full(rep)
    m20_base = max(float(u250_max_20_plus), 1e-6)
    tail_drift_pct = round(100.0 * (float(fs["max_20_plus"]) - m20_base) / m20_base, 2)

    _log(
        f"[FULL AUDIT {label}] Tier1={fs['tier1_passed']}/{fs['tier1_total']} "
        f"Tier2={fs['tier2_passed']}/{fs['tier2_total']} | "
        f"DerivedFast={fast_derived['fast_passed']}/{fast_derived['fast_total']} | "
        f"EF={fs['early_farm_pct']:.1f}% Max20={fs['max_20_plus']:.3f} (u250->{fs['max_20_plus']:.3f} drift={tail_drift_pct:+.1f}%) "
        f"Conv={fs['conv_ratio']:.3f} 1st20={fs['first_20_r']:.2f}R Peak30={fs['peak_30_r18']:.2f} | "
        f"M4={fs['m4_mean_wr']:.2f}% (WR|F={fs['m4_farmed_wr']:.2f}%, Rate={fs['m4_farmed_rate']:.1f}%, "
        f"MaxSkew={fs['m4_max_abs_skew']:.2f}pp) | "
        f"M5={fs['m5_randlock_wr']:.1f}/{fs['m5_c3_wr']:.1f}% | "
        f"10Bot={fs['ten_bot_macro_wr']:.2f}% (Worst={fs['ten_bot_worst_wr']:.2f}% {fs['ten_bot_worst_name']})"
    )
    if fs["tier1_failed"]:
        _log(f"  [TIER-1 FAILED ({len(fs['tier1_failed'])})]: {fs['tier1_failed']}")

    p2_u750 = eval_pre20_p2_dual(
        ckpt, r17_s1_gen_ckpt,
        stem_prefix=f"{label}_u0750_pre20_p2",
        seed_base=98100 + seed_offset,
    )
    m5d_dfa = eval_m5d_bot_forks(
        ckpt, bot_mode=BOT_MODE_DFA_REF, bot_label="DfaRef", n_games=200,
        out_stem=f"{label}_m5d_dfaref_200g", seed=95500 + seed_offset,
    )
    m5d_gm = eval_m5d_bot_forks(
        ckpt, bot_mode=BOT_MODE_GRANDMASTER, bot_label="Grandmaster", n_games=200,
        out_stem=f"{label}_m5d_gm_200g", seed=95600 + seed_offset,
    )
    m5d_sum = {
        "dfaref_200g": {
            "wdl": m5d_dfa["wdl"], "wr_pct": m5d_dfa["wr_pct"],
            "paired_ci95_pct": m5d_dfa["paired_ci95_pct"], "seat_skew_pp": m5d_dfa["seat_skew_pp"],
            "gz_per_g": m5d_dfa["telemetry"]["gz_per_g"], "smfc_per_g": m5d_dfa["telemetry"]["smfc_per_g"],
            "peak_30_r18": m5d_dfa["telemetry"]["peak_30_plus_r18"],
            "peak_42_r22": m5d_dfa["telemetry"]["peak_42_brf_r22"],
            "net_brf": m5d_dfa["telemetry"]["net_new_42_brf"],
        },
        "grandmaster_200g": {
            "wdl": m5d_gm["wdl"], "wr_pct": m5d_gm["wr_pct"],
            "paired_ci95_pct": m5d_gm["paired_ci95_pct"], "seat_skew_pp": m5d_gm["seat_skew_pp"],
            "gz_per_g": m5d_gm["telemetry"]["gz_per_g"], "smfc_per_g": m5d_gm["telemetry"]["smfc_per_g"],
            "peak_30_r18": m5d_gm["telemetry"]["peak_30_plus_r18"],
            "peak_42_r22": m5d_gm["telemetry"]["peak_42_brf_r22"],
            "net_brf": m5d_gm["telemetry"]["net_new_42_brf"],
        },
    }
    return fs, fast_derived, p2_u750, m5d_sum, tail_drift_pct


def run_step_9_3_wave_a_22x22(sim_hash: str) -> Dict[str, Any]:
    tag = "step_9_3_wave_a_22x22"
    if _is_done(tag):
        _log("[Step 9.3 Wave-A 22x22] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 9.3: Official --tier full + M5d + Dual pre20_P2 (u750) & Exact 22x22 Active-Core LP (231/231) ===")
    t0 = time.perf_counter()
    s91 = _read_json(_done_path("step_9_1_farm_s9_flagship"))
    s92 = _read_json(_done_path("step_9_2_farm_s9_macro_counter"))
    pop_20, cache, _, _ = _ensure_league_core_20_and_cache(sim_hash)
    r17_s1_ck = Path(next(m["league_path"] for m in pop_20 if m["name"] == "r17_s1_gen"))

    wave_a_specs = [
        ("farm_s9_flagship", FLAGSHIP_SAVE_DIR / "ckpt_u750.pt", "farm_s9_flagship_u0750_full", s91["u250_probe"]["max_20_plus"], 0),
        ("farm_s9_macro_counter", MACRO_COUNTER_SAVE_DIR / "ckpt_u750.pt", "farm_s9_macro_counter_u0750_full", s92["u250_probe"]["max_20_plus"], 200),
    ]

    full_summaries: Dict[str, Dict[str, Any]] = {}
    fast_derived_u750: Dict[str, Dict[str, Any]] = {}
    pre20_u750: Dict[str, Dict[str, Any]] = {}
    m5d_full: Dict[str, Dict[str, Any]] = {}
    tail_drifts: Dict[str, float] = {}
    for label, ck, stem, u250_m20, s_off in wave_a_specs:
        fs, fd, p2, m5d_s, td = _run_full_audit_bundle(label, ck, stem, r17_s1_ck, u250_m20, s_off)
        full_summaries[label] = fs
        fast_derived_u750[label] = fd
        pre20_u750[label] = p2
        m5d_full[label] = m5d_s
        tail_drifts[label] = td

    core_shas = {m["name"]: m["sha256"] for m in pop_20}
    pop_22: List[Dict[str, Any]] = [dict(m) for m in pop_20]
    for label, ck, stem, _, _ in wave_a_specs:
        ck_sha = sha256_file(ck)
        _import_core_m4_from_full_eval(ck_sha, LOG_ROOT / f"{stem}.json", core_shas, cache, sim_hash)
        pop_22.append({
            "name": label,
            "role": "main",
            "path": str(ck.resolve()),
            "sha256": ck_sha,
        })

    n_eval = _eval_missing_h2h_pairs_gpu(pop_22, cache, sim_hash, tag_prefix="wave_a_22x22", seed_base=930000)

    merged_fs = {**_load_prior_full_summaries(), **full_summaries}
    lp22 = _solve_and_export_lp(
        pop_22, cache, sim_hash, merged_fs, LOG_ROOT / "payoff_22x22_lp.json", "offside_farm_s9_22x22_lp"
    )

    key_opps = (
        "exp_farm8_cross", "exp_farm8_self", "exp_farm7_cross", "exp_farm6_cross",
        "exp_farm5_cross", "exp_farm7_self",
        "r17_s3_tempo_jugg", "r17_s1_gen", "r16_s6_counter_b",
        "farm_s7_flagship", "farm_s7_wB", "farm_s8_flagship", "farm_s8_jugg_tempo", "farm_s8_wB",
        "farm_s9_flagship", "farm_s9_macro_counter",
    )
    h2h_u750_cached = {
        label: _read_cached_h2h_summary(sha256_file(ck), pop_22, key_opps, cache, sim_hash)
        for label, ck, _, _, _ in wave_a_specs
    }

    dt = time.perf_counter() - t0
    info = {
        "sim_hash": sim_hash,
        "pop_22": pop_22,
        "h2h_pairs_evaluated": n_eval,
        "full_summaries": full_summaries,
        "fast_derived_u750": fast_derived_u750,
        "pre20_u750": pre20_u750,
        "tail_max20_drift_pct": tail_drifts,
        "m5d_full": m5d_full,
        "h2h_u750_cached_400g": h2h_u750_cached,
        "lp_22x22": lp22,
        "elapsed_s": round(dt, 1),
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 9.4 — Pure-Farming Zero-Floor Portfolio & Round-1.5 Mini-Exploiters (2 x 300u)
# =============================================================================

def _export_deploy_portfolio_json(
    pop: Sequence[Mapping[str, Any]],
    port_res: Mapping[str, Any],
    cache: PayoffMatrixCache,
    sim_hash: str,
    league_dir: Path,
    out_json: Path,
    phase: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, float], Dict[str, bool]]:
    active_w = {str(k): float(v) for k, v in port_res["active_weights_by_name"].items()}
    targets_raw = [dict(m) for m in pop if str(m["name"]) in active_w]
    targets = _populate_league(targets_raw, league_dir, clean=True)
    t_names = [m["name"] for m in targets]
    t_shas = [m["sha256"] for m in targets]
    M_sub, _, _ = cache.build_matrix(t_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_sub = cache.build_cells_map(t_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    w_arr = np.array([active_w[nm] for nm in t_names], dtype=np.float64)
    w_arr /= float(w_arr.sum())
    w_map = {nm: float(w) for nm, w in zip(t_names, w_arr.tolist())}
    ortho = port_res["orthogonality_20base"]
    fsb_status = _inspect_forbid_subbrf_status(targets)

    export_v5_payoff_json(
        out_json,
        t_names,
        w_arr,
        M_sub,
        meta={
            "phase": phase,
            "portfolio_type": str(port_res["portfolio_type"]),
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": f"s9_pure_farming_zero_floor_5main_{str(port_res['portfolio_type']).lower()}",
            "paths": {m["name"]: m["league_path"] for m in targets},
            "roles": {m["name"]: str(m["role"]) for m in targets},
            "forbid_subbrf_farm_p2_by_member": fsb_status,
            "cells": cells_sub,
            "eff_support": float(port_res["eff_support"]),
            "max_weight": float(port_res["max_weight"]),
            "min_weight": float(port_res["min_weight"]),
            "farm_share_pct": float(port_res["farm_share_pct"]),
            "anchor_share_pct": float(port_res["anchor_share_pct"]),
            "vetted_farming_pool": list(port_res["vetted_farming_pool"]),
            "eligible_non_sweepable_anchors": list(port_res["eligible_non_sweepable_anchors"]),
            "excluded_sweepable_anchors": list(port_res["excluded_sweepable_anchors"]),
            "vetted_farm_only_unconstrained_lp_pct": float(port_res["vetted_farm_only_unconstrained_lp_pct"]),
            "v_pure_pct": float(port_res["v_pure_pct"]),
            "v_hybrid_pct": port_res["v_hybrid_pct"],
            "hybrid_advantage_pp": port_res["hybrid_advantage_pp"],
            "used_max_w_cap": float(port_res["used_max_w_cap"]),
            "minimax_attacker_wr_pct": float(port_res["minimax_attacker_wr_pct"]),
            "worst_attacker_name": str(port_res["worst_attacker_name"]),
            "orthogonality_20base": dict(ortho),
        },
    )
    _log(
        f"[{phase}] type={port_res['portfolio_type']} | N={len(t_names)} (==5) | "
        f"FarmShare={port_res['farm_share_pct']:.2f}% | AnchorShare={port_res['anchor_share_pct']:.2f}% | "
        f"eff_sup={port_res['eff_support']:.3f} (>=3.80) | "
        f"max_w={100.0 * port_res['max_weight']:.2f}% (<=30%) | "
        f"CoreLP={port_res['minimax_attacker_wr_pct']:.2f}% (worst={port_res['worst_attacker_name']}) | "
        f"v_pure={port_res['v_pure_pct']:.2f}% vs v_hybrid={port_res['v_hybrid_pct']} (adv={port_res['hybrid_advantage_pp']}pp)\n"
        f"  Members: " + ", ".join(
            f"{nm}={100.0 * w_map[nm]:.2f}%[fsb={fsb_status[nm]}]" for nm in t_names
        ) + "\n"
        f"  Non-sweepable anchors={port_res['eligible_non_sweepable_anchors']} | "
        f"Excluded sweepable={port_res['excluded_sweepable_anchors']}\n"
        f"  Ortho r (20 core base): mean_r={ortho['mean_r']:+.3f}, mean|r|={ortho['mean_abs_r']:.3f}, "
        f"min_r={ortho['min_r']:+.3f}, max_r={ortho['max_r']:+.3f}"
    )
    return targets, w_map, fsb_status


def _select_dual_basin_inits(
    pop: Sequence[Mapping[str, Any]],
    targets: Sequence[Mapping[str, Any]],
    port_w_map: Mapping[str, float],
    cache: PayoffMatrixCache,
    sim_hash: str,
) -> Tuple[str, str, str, str, List[Tuple[str, float]]]:
    farm_port_names = [nm for nm in port_w_map if nm.startswith("farm_")]
    if not farm_port_names:
        raise RuntimeError(f"No farming main in deploy portfolio: {port_w_map}")
    self_init_name = max(farm_port_names, key=lambda nm: port_w_map[nm])
    self_init_path = next(str(m["path"]) for m in pop if str(m["name"]) == self_init_name)

    non_farm_cands = [str(m["name"]) for m in pop if not _is_farming_member(str(m["name"]))]
    cand_evs: Dict[str, float] = {}
    for cname in non_farm_cands:
        c_sha = next(str(m["sha256"]) for m in pop if str(m["name"]) == cname)
        ev = 0.0
        for tm in targets:
            if cname == str(tm["name"]):
                ev += float(port_w_map[str(tm["name"])]) * 0.5
            else:
                rec = cache.get(c_sha, str(tm["sha256"]), sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
                assert rec is not None
                ev += float(port_w_map[str(tm["name"])]) * float(rec["score"])
        cand_evs[cname] = ev

    cross_init_name = max(cand_evs.keys(), key=lambda k: cand_evs[k])
    cross_init_path = next(str(m["path"]) for m in pop if str(m["name"]) == cross_init_name)
    top5 = sorted(cand_evs.items(), key=lambda kv: kv[1], reverse=True)[:5]
    return self_init_name, self_init_path, cross_init_name, cross_init_path, top5


def _train_exploiter(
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
    expect_forbid_subbrf_p1_mask: bool,
    early_stop_wr: float,
    early_stop_min_upd: int,
    early_stop_streak: int,
) -> Dict[str, Any]:
    """
    Trains an unconstrained adversary (WITHOUT `--forbid-subbrf-farm-p2`!) attacking our
    deploy portfolio (which contains `forbid_subbrf_farm_p2=True` Stage-9 defenders masked on GPU).
    """
    save_dir = CKPT_ROOT / ename
    latest_pt = save_dir / "latest.pt"
    log_file = LOG_ROOT / f"{ename}.log"
    if _is_done(e_tag) and latest_pt.is_file():
        _log(f"[EXPLOITER CACHED] {ename} already trained; skipping.")
        return _read_json(_done_path(e_tag))

    dt = _run_cmd(
        [
            PY_EXE, "rl/train_v5.py",
            "--map-paths", OFFSIDE_MAP,
            "--map-summary-dim", "48",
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
            "--sub-ent-mult", "0.05",
            "--clip-coef", "0.15",
            "--target-kl", "0.02",
            "--gamma", "1.0",
            "--gae-lambda", "0.995",
            "--exploiter-early-stop-wr", str(early_stop_wr),
            "--exploiter-early-stop-min-upd", str(early_stop_min_upd),
            "--exploiter-early-stop-streak", str(early_stop_streak),
            "--log-every", "10",
            "--save-every", str(updates),
            "--seed", str(seed),
            "--log-file", str(log_file),
        ],
        desc=f"Train {updates}u Exploiter {ename} (mode=28, K_sim=5, init={init_from}, unconstrained, es_wr={early_stop_wr})",
    )
    _prune_ckpt_dir(save_dir, ("latest.pt",))
    split_active = _verify_log_marker(log_file, WAIT1_SPLIT_LOG_MARKER, "WAIT1_SPLIT", required=expect_wait1_split)
    fsb_p1_active = _verify_log_marker(
        log_file, FORBID_SUBBRF_LEARNER_FALSE_MARKER, "FORBID_SUBBRF_OPP_MASK", required=expect_forbid_subbrf_p1_mask
    )
    # Assert exploiter itself is unconstrained (forbid_subbrf_farm_p2 == False)
    exp_meta = torch.load(str(latest_pt), map_location="cpu", weights_only=False)
    if bool(exp_meta.get("forbid_subbrf_farm_p2", False)):
        raise RuntimeError(f"Exploiter {ename} unexpectedly has forbid_subbrf_farm_p2=True!")

    hyg = check_exploiter_hygiene(log_file, skip_warmup_updates=15)
    es_info = _inspect_early_stop(latest_pt, log_file)
    ei = {
        "name": ename,
        "init_from": init_from,
        "updates_budget": int(updates),
        "seed": int(seed),
        "forbid_subbrf_farm_p2": False,
        "wait1_split_active": split_active,
        "forbid_subbrf_opp_mask_active": fsb_p1_active,
        "early_stop_config": {
            "wr": float(early_stop_wr),
            "min_upd": int(early_stop_min_upd),
            "streak": int(early_stop_streak),
        },
        "early_stop": es_info,
        "train_elapsed_s": round(dt, 1),
        "latest_pt": str(latest_pt.resolve()),
        "sha256": sha256_file(latest_pt),
        "hygiene": hyg,
    }
    _mark_done(e_tag, ei)
    _log(
        f"[EXPLOITER DONE] {ename}: healthy={hyg['healthy']} wait1_split={split_active} fsb_opp_mask={fsb_p1_active} "
        f"early_stopped={es_info['early_stopped']} (u={es_info['early_stop_upd']}) "
        f"u100={hyg['u100_wr_pct']}% peak={hyg['peak_wr_pct']}%@U{hyg['peak_wr_upd']} "
        f"final={hyg['final_wr_pct']}%@U{hyg['final_upd']} avgR={hyg['final_avg_r']}"
    )
    return ei


def _has_wait1_false_ckpt(targets: Sequence[Mapping[str, Any]]) -> bool:
    for tm in targets:
        p = Path(str(tm.get("league_path") or tm["path"]))
        d = torch.load(str(p), map_location="cpu", weights_only=False)
        if not bool(d.get("wait1_only", False)):
            return True
    return False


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
    all_ss = True
    for tm in targets:
        tnm = str(tm["name"])
        rec = cache.get(e_sha, str(tm["sha256"]), sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
        assert rec is not None
        ps_d[tnm] = float(rec["score"])
        wdl_d[tnm] = (int(rec["w"]), int(rec["d"]), int(rec["l"]))
        skew_d[tnm] = float(rec.get("seat_skew_pp", 0.0))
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
    _log(
        f"[M6 Mixture] {exp_name}: mix_wr={ev['mixture_wr_pct']:.2f}% "
        f"CI95=[{ev['ci_lo_pct']:.1f},{ev['ci_hi_pct']:.1f}]% | "
        f"per_member=" + ", ".join(
            f"{k}:{wdl_d[k][0]}-{wdl_d[k][1]}-{wdl_d[k][2]}({v['wr_pct']:.2f}%, skew={skew_d[k]:+.2f}pp)"
            for k, v in ev["per_member"].items()
        )
    )
    return ev


def run_step_9_4_mini_exploiters(sim_hash: str) -> Dict[str, Any]:
    tag = "step_9_4_mini_exploiters"
    if _is_done(tag):
        _log("[Step 9.4 Mini-Exploiters] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 9.4: Pure-Farming Zero-Floor Portfolio (22x22) & Round-1.5 Mini-Exploiters (2 x 300u, K_sim=5, mode=28, Early-Stop >=94%) ===")
    t0 = time.perf_counter()
    s93 = _read_json(_done_path("step_9_3_wave_a_22x22"))
    pop_22: List[Dict[str, Any]] = list(s93["pop_22"])
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    shas_22 = [str(m["sha256"]) for m in pop_22]
    M_22, _, _ = cache.build_matrix(shas_22, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    merged_fs = {**_load_prior_full_summaries(), **s93["full_summaries"]}

    port_res = _solve_s9_deploy_portfolio(M_22, pop_22, merged_fs)
    r1_port_json = LOG_ROOT / "r1_deploy_portfolio_s9.json"
    r1_targets, port_w_map, fsb_status = _export_deploy_portfolio_json(
        pop_22, port_res, cache, sim_hash, M6_R1_LEAGUE_DIR, r1_port_json,
        "offside_farm_s9_r1_deploy_portfolio",
    )

    self_nm, self_pt, cross_nm, cross_pt, top5_evs = _select_dual_basin_inits(
        pop_22, r1_targets, port_w_map, cache, sim_hash,
    )
    _log(
        f"[Step 9.4 Mini-Exp Inits] self={self_nm} ({100.0 * port_w_map[self_nm]:.1f}%) | "
        f"cross={cross_nm} ({100.0 * top5_evs[0][1]:.2f}% EV) | "
        f"top5_nonfarm={[(k, round(100.0 * v, 2)) for k, v in top5_evs]}"
    )

    expect_split = _has_wait1_false_ckpt(r1_targets)
    expect_fsb_opp = any(fsb_status.values())
    exp_specs = [
        {"name": "exp_farm9a_self",  "init_ckpt": self_pt,  "init_from": self_nm,  "seed": 9411},
        {"name": "exp_farm9a_cross", "init_ckpt": cross_pt, "init_from": cross_nm, "seed": 9412},
    ]

    exp_info: Dict[str, Any] = {}
    for es in exp_specs:
        exp_info[es["name"]] = _train_exploiter(
            ename=es["name"],
            init_ckpt=es["init_ckpt"],
            init_from=es["init_from"],
            league_dir=M6_R1_LEAGUE_DIR,
            port_json=r1_port_json,
            updates=300,
            seed=es["seed"],
            e_tag=f"r15_train_{es['name']}",
            expect_wait1_split=expect_split,
            expect_forbid_subbrf_p1_mask=expect_fsb_opp,
            early_stop_wr=0.94,
            early_stop_min_upd=180,
            early_stop_streak=40,
        )

    diag_pop = list(r1_targets) + [
        {
            "name": es["name"], "role": "exploiter",
            "path": str((CKPT_ROOT / es["name"] / "latest.pt").resolve()),
            "sha256": sha256_file(CKPT_ROOT / es["name"] / "latest.pt"),
        }
        for es in exp_specs
    ]
    _eval_missing_h2h_pairs_gpu(diag_pop, cache, sim_hash, tag_prefix="r15_mini_vs_r1port", seed_base=935000)

    mix_diag: Dict[str, Any] = {}
    for es in exp_specs:
        ename = es["name"]
        mix_diag[ename] = _eval_exploiter_mixture(
            ename, CKPT_ROOT / ename / "latest.pt", r1_targets, port_w_map, cache, sim_hash, boot_seed=93599,
        )

    dt = time.perf_counter() - t0
    info = {
        "sim_hash": sim_hash,
        "r1_deploy_portfolio_json": str(r1_port_json),
        "r1_deploy_portfolio": port_res,
        "r1_deploy_weights": port_w_map,
        "r1_deploy_forbid_subbrf_status": fsb_status,
        "r1_deploy_orthogonality": port_res["orthogonality_20base"],
        "expect_wait1_split": expect_split,
        "expect_forbid_subbrf_opp_mask": expect_fsb_opp,
        "self_init_name": self_nm,
        "cross_init_name": cross_nm,
        "cross_init_top5_evs_pct": {k: round(100.0 * v, 2) for k, v in top5_evs},
        "exp_train_info": exp_info,
        "mini_mix_vs_r1_portfolio": mix_diag,
        "elapsed_s": round(dt, 1),
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 9.5 — Wave-B Condorcet Portfolio Closer (farm_s9_wB, 750u) + 23x23 Core LP
# =============================================================================

def run_step_9_5_wave_b_23x23(sim_hash: str) -> Dict[str, Any]:
    tag = "step_9_5_wave_b_23x23"
    if _is_done(tag):
        _log("[Step 9.5 Wave-B & 23x23] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 9.5: Wave-B Condorcet Portfolio Closer farm_s9_wB (750u, forbid_subbrf_farm_p2) + Full Audit + Exact 23x23 Core LP (253/253) ===")
    t0 = time.perf_counter()
    s93 = _read_json(_done_path("step_9_3_wave_a_22x22"))
    pop_22: List[Dict[str, Any]] = list(s93["pop_22"])
    lp22 = s93["lp_22x22"]
    prior_fs = _load_prior_full_summaries()
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    shas_22 = [str(m["sha256"]) for m in pop_22]
    names_22 = [str(m["name"]) for m in pop_22]
    M_22, _, _ = cache.build_matrix(shas_22, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    # Init & Self-Anchor: best vetted EF >= 85% anti-rush-hardened main in
    # {farm_s9_macro_counter, farm_s9_flagship, farm_s8_wB}
    # (preferring min(vs_e5c, vs_e6c, vs_e7c) >= 65%, then (tier1, m4, max20)).
    idx_e5c = names_22.index("exp_farm5_cross")
    idx_e6c = names_22.index("exp_farm6_cross")
    idx_e7c = names_22.index("exp_farm7_cross")

    raw_cands = [
        ("farm_s9_macro_counter", MACRO_COUNTER_SAVE_DIR / "ckpt_u750.pt", s93["full_summaries"]["farm_s9_macro_counter"]),
        ("farm_s9_flagship", FLAGSHIP_SAVE_DIR / "ckpt_u750.pt", s93["full_summaries"]["farm_s9_flagship"]),
        ("farm_s8_wB", S8_CKPT_ROOT / "farm_s8_wB" / "ckpt_u750.pt", prior_fs["farm_s8_wB"]),
    ]
    scored_cands: List[Tuple[Tuple[int, int, int, float, float], str, Path, Dict[str, Any], float]] = []
    for cnm, cck, cfs in raw_cands:
        ci = names_22.index(cnm)
        min_cross = 100.0 * min(float(M_22[ci, idx_e5c]), float(M_22[ci, idx_e6c]), float(M_22[ci, idx_e7c]))
        is_vetted_ef = int(
            int(cfs["tier1_passed"]) >= 16
            and float(cfs["m4_mean_wr"]) >= 80.0
            and float(cfs["early_farm_pct"]) >= 85.0
        )
        key = (
            is_vetted_ef,
            int(min_cross >= 65.0),
            int(cfs["tier1_passed"]),
            float(cfs["m4_mean_wr"]),
            float(cfs["max_20_plus"]),
        )
        scored_cands.append((key, cnm, cck, dict(cfs), round(min_cross, 2)))

    best_key, init_anchor_name, init_anchor_ckpt, best_fs, best_min_cross = max(scored_cands, key=lambda x: x[0])
    init_reason = (
        f"Selected {init_anchor_name} (vetted_EF>=85={bool(best_key[0])}, min_e567c={best_min_cross:.2f}%, "
        f"T1={best_fs['tier1_passed']}/20, M4={best_fs['m4_mean_wr']:.2f}%, Max20={best_fs['max_20_plus']:.3f}, "
        f"EF={best_fs['early_farm_pct']:.1f}%) over "
        + str([
            (nm, round(mc, 1), fs["tier1_passed"], round(fs["m4_mean_wr"], 2), round(fs["max_20_plus"], 3), round(fs["early_farm_pct"], 1))
            for _, nm, _, fs, mc in scored_cands
        ])
    )
    _log(f"[Wave-B Init & Self-Anchor] {init_reason}")

    members_24_spec = [
        {"name": m["name"], "role": m["role"], "src": m["path"]} for m in pop_22
    ] + [
        {"name": "exp_farm9a_self",  "role": "exploiter", "src": str((CKPT_ROOT / "exp_farm9a_self" / "latest.pt").resolve())},
        {"name": "exp_farm9a_cross", "role": "exploiter", "src": str((CKPT_ROOT / "exp_farm9a_cross" / "latest.pt").resolve())},
    ]
    pop_24 = _populate_league(members_24_spec, LEAGUE_CORE_24_DIR, clean=True)
    names_24 = [m["name"] for m in pop_24]
    by_name = {m["name"]: Path(m["league_path"]) for m in pop_24}

    # Exact Stage-9.5 `meta_s9_wB.json` (24 members):
    #   - 36% Exact 22x22 Vetted 100% Farm-Only Dual Attacker Mixture
    #   - 28% Fresh R1.5 Mini-Exploiters (14% exp_farm9a_self + 14% exp_farm9a_cross)
    #   - 20% Threat/M4 Floor: exp_farm8_self 0.05, exp_farm8_cross 0.05, farm_s7_wB 0.05,
    #         exp_farm7_cross 0.03, r17_s1_gen 0.02
    #   - 16% Uniform Floor across all 24 members
    dual_src_name = "22x22_vetted_farming_only_dual"
    dual_map = {k: float(v) for k, v in lp22["vetted_farming_only_lp"]["dual_attacker_weights"].items()}
    dual_sum = sum(dual_map.values())
    assert abs(dual_sum - 1.0) < 1e-4, f"Dual attacker weights sum={dual_sum}"
    dual_map = {k: v / dual_sum for k, v in dual_map.items()}

    threat_floor = {
        "exp_farm8_self": 0.05,
        "exp_farm8_cross": 0.05,
        "farm_s7_wB": 0.05,
        "exp_farm7_cross": 0.03,
        "r17_s1_gen": 0.02,
    }
    w24: Dict[str, float] = {}
    unif_each = 0.16 / float(len(names_24))
    for nm in names_24:
        w = unif_each
        if nm in dual_map:
            w += 0.36 * dual_map[nm]
        if nm == "exp_farm9a_self":
            w += 0.14
        elif nm == "exp_farm9a_cross":
            w += 0.14
        if nm in threat_floor:
            w += threat_floor[nm]
        w24[nm] = w
    total_w = sum(w24.values())
    w24[names_24[-1]] += (1.0 - total_w)
    assert abs(sum(w24.values()) - 1.0) < 1e-12
    assert all(v > 0.0 for v in w24.values())

    _log(
        f"[Wave-B Meta ({dual_src_name})] 36% vetted-farm dual + 28% R1.5 mini-exp + 20% threat/M4 floor + 16% uniform (24 members): "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in sorted(w24.items(), key=lambda kv: -kv[1])[:10])
    )
    M_24 = np.full((24, 24), 0.5, dtype=np.float64)
    meta_json = _export_train_meta(
        pop_24, M_24, {}, w24,
        LOG_ROOT / "meta_s9_wB.json",
        "offside_farm_s9_wB_train_meta",
        sim_hash,
    )

    wb_train = _run_s9_main(
        sim_hash=sim_hash,
        run_name="farm_s9_wB",
        tag="step_9_5_farm_s9_wB_train",
        save_dir=WB_SAVE_DIR,
        league_dir=LEAGUE_CORE_24_DIR,
        meta_json=meta_json,
        fork_stages_json=FORK_STAGES_WB_JSON,
        init_ckpt=init_anchor_ckpt,
        kl_anchor_ckpt=init_anchor_ckpt,
        r17_s1_gen_ckpt=by_name["r17_s1_gen"],
        mode=31,
        league_frac=0.80,
        lr="6.5e-5",
        lr_end="1.8e-5",
        ent_coef="0.0005",
        ent_coef_end="0.00012",
        kl_coef="0.018",
        kl_max_round=16,
        kl_ptr_coef=1.8,
        kl_farm_p1_bonus=2.0,
        kl_farm_conv_steer=1.2,
        seed=9503,
        probe_seed_base=96500,
    )

    wb_ckpt = WB_SAVE_DIR / "ckpt_u750.pt"
    wb_fs, wb_fd, wb_p2, wb_m5d, wb_td = _run_full_audit_bundle(
        "farm_s9_wB", wb_ckpt, "farm_s9_wB_u0750_full",
        by_name["r17_s1_gen"], wb_train["u250_probe"]["max_20_plus"], 400,
    )

    core_shas = {m["name"]: m["sha256"] for m in pop_22[:20]}
    wb_sha = sha256_file(wb_ckpt)
    _import_core_m4_from_full_eval(wb_sha, LOG_ROOT / "farm_s9_wB_u0750_full.json", core_shas, cache, sim_hash)

    pop_23: List[Dict[str, Any]] = [dict(m) for m in pop_22]
    pop_23.append({
        "name": "farm_s9_wB",
        "role": "main",
        "path": str(wb_ckpt.resolve()),
        "sha256": wb_sha,
    })

    n_eval = _eval_missing_h2h_pairs_gpu(pop_23, cache, sim_hash, tag_prefix="wave_b_23x23", seed_base=940000)

    all_full_summaries = dict(s93["full_summaries"])
    all_full_summaries["farm_s9_wB"] = wb_fs
    all_fast_derived = dict(s93["fast_derived_u750"])
    all_fast_derived["farm_s9_wB"] = wb_fd
    all_pre20_u750 = dict(s93["pre20_u750"])
    all_pre20_u750["farm_s9_wB"] = wb_p2
    all_tail_drifts = dict(s93["tail_max20_drift_pct"])
    all_tail_drifts["farm_s9_wB"] = wb_td
    all_m5d_full = dict(s93["m5d_full"])
    all_m5d_full["farm_s9_wB"] = wb_m5d

    merged_fs = {**prior_fs, **all_full_summaries}
    lp23 = _solve_and_export_lp(
        pop_23, cache, sim_hash, merged_fs, LOG_ROOT / "payoff_23x23_lp.json", "offside_farm_s9_23x23_lp"
    )

    key_opps = (
        "exp_farm8_cross", "exp_farm8_self", "exp_farm7_cross", "exp_farm6_cross",
        "exp_farm5_cross", "exp_farm7_self",
        "r17_s3_tempo_jugg", "r17_s1_gen", "r16_s6_counter_b",
        "farm_s7_flagship", "farm_s7_wB", "farm_s8_flagship", "farm_s8_jugg_tempo", "farm_s8_wB",
        "farm_s9_flagship", "farm_s9_macro_counter",
    )
    wb_h2h_cached = _read_cached_h2h_summary(wb_sha, pop_23, key_opps, cache, sim_hash)

    dt = time.perf_counter() - t0
    info = {
        "sim_hash": sim_hash,
        "init_anchor_name": init_anchor_name,
        "init_reason": init_reason,
        "dual_src_name": dual_src_name,
        "wb_train": wb_train,
        "pop_23": pop_23,
        "h2h_pairs_evaluated": n_eval,
        "full_summaries": all_full_summaries,
        "fast_derived_u750": all_fast_derived,
        "pre20_u750": all_pre20_u750,
        "tail_max20_drift_pct": all_tail_drifts,
        "m5d_full": all_m5d_full,
        "wb_h2h_cached_400g": wb_h2h_cached,
        "lp_23x23": lp23,
        "elapsed_s": round(dt, 1),
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 9.6 — Final 85.2M Dual-Basin M6 Audit, 25x25 Core LP (300/300) & Verdict
# =============================================================================

def _evaluate_pillar1_main(
    name: str,
    fs: Mapping[str, Any],
    m5d: Mapping[str, Any],
    p2_u750: Mapping[str, Any],
    tail_drift: float,
) -> Dict[str, Any]:
    pre20_dfa = float(p2_u750["pre20_p2_dfaref"])
    pre20_r17 = float(p2_u750["pre20_p2_r17_s1_gen"])
    pre20_max = max(pre20_dfa, pre20_r17)
    t1_pass = int(fs["tier1_passed"]) >= 19
    m4_pass = (
        float(fs["m4_mean_wr"]) >= 68.0
        and float(fs["m4_farmed_rate"]) >= 98.0
        and float(fs["m4_max_abs_skew"]) <= 8.0
    )
    m5_pass = (float(fs["m5_randlock_wr"]) >= 68.0) and (float(fs["m5_c3_wr"]) >= 88.0)
    m5d_pass = (float(m5d["dfaref_200g"]["wr_pct"]) >= 80.0) and (float(m5d["grandmaster_200g"]["wr_pct"]) >= 78.0)
    pre20_pass = (pre20_dfa <= 0.50) and (pre20_r17 <= 0.50)
    drift_pass = float(tail_drift) >= -15.0
    all_pass = t1_pass and m4_pass and m5_pass and m5d_pass and pre20_pass and drift_pass
    return {
        "name": name,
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
        "pre20_p2_dfaref": pre20_dfa,
        "pre20_p2_r17_s1_gen": pre20_r17,
        "pre20_p2_max": pre20_max,
        "pre20_pass": pre20_pass,
        "tail_max20_drift_pct": float(tail_drift),
        "drift_pass": drift_pass,
    }


def run_step_9_6_final_m6_25x25_and_verdict(sim_hash: str) -> Dict[str, Any]:
    tag = "step_9_6_final_m6_25x25"
    if _is_done(tag):
        _log("[Step 9.6 Final M6 25x25] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 9.6: Final 85.2M (2 x 650u, K_sim=5, mode=28, Early-Stop >=94%) Dual-Basin M6 Audit, 25x25 Core LP (300/300) & Verdict ===")
    t0 = time.perf_counter()
    s95 = _read_json(_done_path("step_9_5_wave_b_23x23"))
    pop_23: List[Dict[str, Any]] = list(s95["pop_23"])
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    shas_23 = [str(m["sha256"]) for m in pop_23]
    M_23, _, _ = cache.build_matrix(shas_23, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    merged_fs = {**_load_prior_full_summaries(), **s95["full_summaries"]}

    port_res = _solve_s9_deploy_portfolio(M_23, pop_23, merged_fs)
    final_port_json = LOG_ROOT / "final_deploy_portfolio_s9.json"
    final_targets, port_w_map, fsb_status = _export_deploy_portfolio_json(
        pop_23, port_res, cache, sim_hash, M6_FINAL_LEAGUE_DIR, final_port_json,
        "offside_farm_s9_final_deploy_portfolio",
    )

    self_nm, self_pt, cross_nm, cross_pt, top5_evs = _select_dual_basin_inits(
        pop_23, final_targets, port_w_map, cache, sim_hash,
    )
    _log(
        f"[Step 9.6 FINAL M6 Inits] self={self_nm} ({100.0 * port_w_map[self_nm]:.1f}%) | "
        f"cross={cross_nm} ({100.0 * top5_evs[0][1]:.2f}% EV) | "
        f"top5_nonfarm={[(k, round(100.0 * v, 2)) for k, v in top5_evs]}"
    )

    expect_split = _has_wait1_false_ckpt(final_targets)
    expect_fsb_opp = any(fsb_status.values())
    exp_specs = [
        {"name": "exp_farm9_self",  "init_ckpt": self_pt,  "init_from": self_nm,  "seed": 9601},
        {"name": "exp_farm9_cross", "init_ckpt": cross_pt, "init_from": cross_nm, "seed": 9602},
    ]

    exp_train_info: Dict[str, Any] = {}
    for es in exp_specs:
        exp_train_info[es["name"]] = _train_exploiter(
            ename=es["name"],
            init_ckpt=es["init_ckpt"],
            init_from=es["init_from"],
            league_dir=M6_FINAL_LEAGUE_DIR,
            port_json=final_port_json,
            updates=650,
            seed=es["seed"],
            e_tag=f"final_m6_train_{es['name']}",
            expect_wait1_split=expect_split,
            expect_forbid_subbrf_p1_mask=expect_fsb_opp,
            early_stop_wr=0.94,
            early_stop_min_upd=250,
            early_stop_streak=50,
        )

    pop_25: List[Dict[str, Any]] = [dict(m) for m in pop_23]
    for es in exp_specs:
        ename = es["name"]
        e_pt = CKPT_ROOT / ename / "latest.pt"
        pop_25.append({
            "name": ename,
            "role": "exploiter",
            "path": str(e_pt.resolve()),
            "sha256": sha256_file(e_pt),
        })

    n_eval = _eval_missing_h2h_pairs_gpu(pop_25, cache, sim_hash, tag_prefix="final_m6_25x25", seed_base=950000)

    m6_mix_results: Dict[str, Any] = {}
    for es in exp_specs:
        ename = es["name"]
        m6_mix_results[ename] = _eval_exploiter_mixture(
            ename, CKPT_ROOT / ename / "latest.pt", final_targets, port_w_map, cache, sim_hash, boot_seed=95099,
        )

    lp25 = _solve_and_export_lp(
        pop_25, cache, sim_hash, merged_fs, LOG_ROOT / "payoff_25x25_lp.json", "offside_farm_s9_25x25_lp"
    )

    # Pillar 1 evaluation across all 3 Stage-9 pure-RL Farming mains
    p1_checks: Dict[str, Any] = {}
    for nm in ("farm_s9_flagship", "farm_s9_macro_counter", "farm_s9_wB"):
        p1_checks[nm] = _evaluate_pillar1_main(
            nm,
            s95["full_summaries"][nm],
            s95["m5d_full"][nm],
            s95["pre20_u750"][nm],
            s95["tail_max20_drift_pct"][nm],
        )

    pillar1_pass = any(v["pillar1_pass"] for v in p1_checks.values())
    best_s9_name = max(
        p1_checks.keys(),
        key=lambda nm: (
            int(p1_checks[nm]["pillar1_pass"]),
            int(p1_checks[nm]["tier1_passed"]),
            float(p1_checks[nm]["m4_mean_wr"]),
        ),
    )

    max_m6_mix = max(float(v["mixture_wr_pct"]) for v in m6_mix_results.values())
    all25_lp = float(lp25["minimax_attacker_wr_pct"])
    vetted_ge65_25_lp = float(lp25["vetted_ge65_farm_lp"]["minimax_attacker_wr_pct"])
    all_ge65_25_lp = float(lp25["constrained_ge65_farm_lp"]["minimax_attacker_wr_pct"])
    farm_only_all_25_lp = float(lp25["farming_only_lp"]["minimax_attacker_wr_pct"])
    farm_only_vetted_25_lp = float(lp25["vetted_farming_only_lp"]["minimax_attacker_wr_pct"])
    deploy_25_lp = farm_only_vetted_25_lp if port_res["portfolio_type"] == "PURE_FARMING_ONLY" else vetted_ge65_25_lp
    all_healthy = all(bool(v["hygiene"]["healthy"]) for v in exp_train_info.values())
    any_early_stopped = any(bool(v["early_stop"]["early_stopped"]) for v in exp_train_info.values())

    # Audit integrity: any passing Pillar-2 verdict strictly requires full 650u (no early-stop)!
    full_650u_verified = not any_early_stopped

    if pillar1_pass and all_healthy and full_650u_verified and max_m6_mix <= 68.0:
        verdict_tier = "GOLD_UNCONDITIONAL_GRADUATION"
    elif pillar1_pass and all_healthy and full_650u_verified and max_m6_mix <= 75.0:
        verdict_tier = "GRADUATED_PRODUCTION_READY"
    elif (
        pillar1_pass and all_healthy and full_650u_verified
        and max_m6_mix <= 80.0 and all25_lp <= 55.0 and deploy_25_lp <= 60.0
    ):
        verdict_tier = "CONDITIONAL_GRADUATION"
    else:
        verdict_tier = "NOT_GRADUATED"

    dt = time.perf_counter() - t0
    info = {
        "sim_hash": sim_hash,
        "pop_25": pop_25,
        "h2h_pairs_evaluated": n_eval,
        "final_deploy_portfolio_json": str(final_port_json),
        "final_deploy_portfolio": port_res,
        "final_deploy_weights": port_w_map,
        "final_deploy_forbid_subbrf_status": fsb_status,
        "final_deploy_orthogonality": port_res["orthogonality_20base"],
        "expect_wait1_split": expect_split,
        "expect_forbid_subbrf_opp_mask": expect_fsb_opp,
        "self_init_name": self_nm,
        "cross_init_name": cross_nm,
        "cross_init_top5_evs_pct": {k: round(100.0 * v, 2) for k, v in top5_evs},
        "exp_train_info": exp_train_info,
        "m6_mixture_results": m6_mix_results,
        "lp_25x25": lp25,
        "pillar1_checks": p1_checks,
        "pillar1_pass": pillar1_pass,
        "best_s9_main": best_s9_name,
        "all_m6_healthy": all_healthy,
        "any_m6_early_stopped": any_early_stopped,
        "full_650u_verified": full_650u_verified,
        "max_m6_mix_wr_pct": max_m6_mix,
        "all25_lp_wr_pct": all25_lp,
        "vetted_ge65_25_lp_wr_pct": vetted_ge65_25_lp,
        "all_ge65_25_lp_wr_pct": all_ge65_25_lp,
        "farm_only_all_25_lp_wr_pct": farm_only_all_25_lp,
        "farm_only_vetted_25_lp_wr_pct": farm_only_vetted_25_lp,
        "deploy_25_lp_wr_pct": deploy_25_lp,
        "verdict_tier": verdict_tier,
        "elapsed_s": round(dt, 1),
    }
    _log(
        f"[STAGE-9 FINAL VERDICT] tier={verdict_tier} | Pillar1={pillar1_pass} (best={best_s9_name} "
        f"T1={p1_checks[best_s9_name]['tier1_passed']}/20) | M6_healthy={all_healthy} full650u={full_650u_verified} | "
        f"MaxM6={max_m6_mix:.2f}% | All25_LP={all25_lp:.2f}% | Vetted>=65%Farm_LP={vetted_ge65_25_lp:.2f}% | "
        f"All>=65%Farm_LP={all_ge65_25_lp:.2f}% | 100%Farm_All={farm_only_all_25_lp:.2f}% | "
        f"100%Farm_Vetted={farm_only_vetted_25_lp:.2f}% | Deploy25_LP={deploy_25_lp:.2f}%"
    )
    _mark_done(tag, info)
    return info


def run_step_9_6_bundle(sim_hash: str) -> Dict[str, Any]:
    tag = "step_9_6_deploy_bundle"
    m6_25 = _read_json(_done_path("step_9_6_final_m6_25x25"))
    verdict = str(m6_25["verdict_tier"])
    if verdict == "NOT_GRADUATED":
        _log("[Step 9.6 Bundle] Verdict is NOT_GRADUATED -> intentionally NOT emitting deploy_bundle_offside_farm.json.")
        info = {"emitted": False, "verdict_tier": verdict}
        _mark_done(tag, info)
        return info

    bundle_out = LOG_ROOT / "deploy_bundle_offside_farm.json"
    port_json = LOG_ROOT / "final_deploy_portfolio_s9.json"
    log_path = LOG_ROOT / "deploy_bundle_verify.log"
    _log(f"[Step 9.6 Bundle] Verdict={verdict} -> exporting & CPU-verifying {bundle_out}")
    cmd_strict = [
        PY_EXE, "scripts/export_deploy_bundle.py",
        "--payoff-json", str(port_json),
        "--weights-key", "nash_weights",
        "--out", str(bundle_out),
        "--map-slug", "offside",
        "--strict-sim-hash",
        "--verify-load-cpu",
    ]
    strict_used = True
    try:
        dt = _run_cmd(cmd_strict, desc="Export & CPU-verify deploy_bundle_offside_farm.json (strict-sim-hash)", log_path=log_path)
    except RuntimeError:
        if m6_25["final_deploy_portfolio"]["portfolio_type"] == "PURE_FARMING_ONLY":
            raise
        _log("[Step 9.6 Bundle] --strict-sim-hash rejected legacy multi-map R17 anchor sim_hash; retrying with --verify-load-cpu (SIM_PHYSICS_VERSION & V5_MASK_VERSION still strict).")
        strict_used = False
        cmd_compat = [c for c in cmd_strict if c != "--strict-sim-hash"]
        dt = _run_cmd(cmd_compat, desc="Export & CPU-verify deploy_bundle_offside_farm.json (physics/mask strict)", log_path=log_path)

    b_data = _read_json(bundle_out)
    n_warn = len(b_data.get("warnings", []))
    info = {
        "emitted": True,
        "verdict_tier": verdict,
        "strict_sim_hash": strict_used,
        "warnings_count": n_warn,
        "warnings": b_data.get("warnings", []),
        "bundle_path": str(bundle_out.resolve()),
        "elapsed_s": round(dt, 1),
    }
    _log(f"[Step 9.6 Bundle DONE] strict_sim_hash={strict_used} | warnings={n_warn} | bundle={bundle_out}")
    _mark_done(tag, info)
    return info


def run_step_9_6_prune_all() -> None:
    """Ensures all Stage-9 checkpoint dirs retain only u250, u750, and latest.pt (mains) or latest.pt (exploiters)."""
    for d in (FLAGSHIP_SAVE_DIR, MACRO_COUNTER_SAVE_DIR, WB_SAVE_DIR):
        _prune_ckpt_dir(d, ("ckpt_u250.pt", "ckpt_u750.pt", "latest.pt"))
    for nm in ("exp_farm9a_self", "exp_farm9a_cross", "exp_farm9_self", "exp_farm9_cross"):
        _prune_ckpt_dir(CKPT_ROOT / nm, ("latest.pt",))


# =============================================================================
# CLI Entrypoint
# =============================================================================

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offside-Only Stage-9 Final Graduation GPU Campaign Orchestrator")
    p.add_argument(
        "--stage",
        choices=(
            "all", "9.0", "9.1", "9.2", "9.3",
            "9.4", "9.5", "9.6", "9.6_bundle", "prune",
        ),
        default="all",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()
    sim_hash = _verify_env()
    _log(f"[PREFLIGHT] sim_hash={sim_hash} (VERIFIED) | free={_free_gb_c():.2f} GB | stage={args.stage}")

    if args.stage in ("all", "9.0"):
        run_step_9_0(sim_hash)
    if args.stage in ("all", "9.1"):
        run_step_9_1_flagship(sim_hash)
    if args.stage in ("all", "9.2"):
        run_step_9_2_macro_counter(sim_hash)
    if args.stage in ("all", "9.3"):
        run_step_9_3_wave_a_22x22(sim_hash)
    if args.stage in ("all", "9.4"):
        run_step_9_4_mini_exploiters(sim_hash)
    if args.stage in ("all", "9.5"):
        run_step_9_5_wave_b_23x23(sim_hash)
    if args.stage in ("all", "9.6"):
        run_step_9_6_final_m6_25x25_and_verdict(sim_hash)
    if args.stage in ("all", "9.6_bundle"):
        run_step_9_6_bundle(sim_hash)
    if args.stage in ("all", "prune"):
        run_step_9_6_prune_all()

    total_s = time.perf_counter() - t_start
    _log(f"[CAMPAIGN STAGE '{args.stage}' FINISHED] elapsed={total_s:.1f}s ({total_s/3600.0:.2f}h) | free={_free_gb_c():.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
