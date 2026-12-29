"""
Offside-Only Stage-11 Unrestricted Pure-RL Final Graduation GPU Campaign Orchestrator
(`scripts/run_offside_farm_stage11.py`).

100% Offside-Only (`data/maps/offside.toml`, `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`,
`--search-every 0`, `--wait1-only` with automatic `set_wait1_only_split(True, False)`,
`--disable-reserve`), **100% UNRESTRICTED Pure RL** (`forbid_subbrf_farm_p2=False` ALWAYS on every
Stage-11 main, defender, exploiter, and all 19 core opponents — masked Stage-9 mains strictly excluded),
**Stage-11.0 1.52x Bit-Exact `decoupled_v1` Speedups**, **`--kl-anchor-dead-ll-only`** (surgical
early dead Long-Life cleanup strictly annealing to `0.0` at `u200`, leaving VB/Bank/BIA/BRF 100%
untouched at ALL updates with a strict `500u-550u` `KLA=0, beta=0, conv_steer=0, eps=0, shaping=0`
pure-RL tail), **`--reset-critic-farm-residuals-init`**, **`v2026_11` R11.0-R15.5 Anti-Rush Forks**,
**Dual Orthogonal Canonical NativeDef** (`offside_s10_defender` + `offside_s11_jugg_defender`), and
**Two-Tier Archetype-Aware Canonical Deploy Portfolio Selector**.

All Efficiency Pass Upgrades active:
  1. CUDA-Graph-accelerated `scripts/eval_offside_farm_suite.py` (`--batch-size 200`) &
     `scripts/eval_v5_scoreboard.py` (`use_cuda_graph=True`).
  2. Lossless 19-agent unrestricted Active Core (`logs/offside_farm_s10/active_lp_core_s11.json`,
     `171/171` pre-cached 400g pairs, `0.000000 pp` delta across all 7 LP variants).
  3. Zero duplicate final-update evals: `--tier fast` runs ONLY at the `u200` pure-RL tail start;
     final fast-gate metrics are derived directly from `--tier full`; H2H matchups are read from
     `payoff_cache.json`.
  4. `--v4-league-frac 0`, `--pfsp-k-sim 6` (mains/defender), `--pfsp-k-sim 5` (exploiters).
  5. Fail-fast runaway early-stop (`>= 94%` WR, `min_upd=250`, `streak=50`) on all exploiters.

Resumable via `.done_*.json` markers under `logs/offside_farm_s11/`.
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
    harvest_lategame_brf_states,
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
FORK_ARCHIVE_V11_ANTIRUSH_TRAIN = "data/fork_archives/offside_v2026_11_r11_15_antirush_train.btdbarch"

# Read-only prior source assets (NEVER modified!)
S6_DONE_WAVE_B = REPO_ROOT / "logs" / "offside_farm_s6" / ".done_step_6_5_wave_b_35x35.json"
S7_DONE_WAVE_B = REPO_ROOT / "logs" / "offside_farm_s7" / ".done_step_7_5_wave_b_40x40.json"
S8_CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s8"
S8_DONE_WAVE_B = REPO_ROOT / "logs" / "offside_farm_s8" / ".done_step_8_5_wave_b_23x23.json"
S10_CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s10"
S10_LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s10"
S10_CORE_S11_JSON = S10_LOG_ROOT / "active_lp_core_s11.json"
S10_PAYOFF_CACHE = S10_LOG_ROOT / "payoff_cache.json"
S10_DONE_WAVE_B = S10_LOG_ROOT / ".done_step_10_5_wave_b_26x26.json"

# Owned Stage-11 directories
CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s11"
LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s11"
PAIR_EVAL_DIR = LOG_ROOT / "pair_evals"
M5D_EVAL_DIR = LOG_ROOT / "m5d_evals"
PAYOFF_CACHE_PATH = LOG_ROOT / "payoff_cache.json"

FORK_STAGES_FLAGSHIP_JSON = LOG_ROOT / "fork_stages_s11_flagship.json"
FORK_STAGES_AGGRO_JSON = LOG_ROOT / "fork_stages_s11_aggro_tempo.json"
FORK_STAGES_JUGG_DEF_JSON = LOG_ROOT / "fork_stages_s11_jugg_defender.json"
FORK_STAGES_WB_JSON = LOG_ROOT / "fork_stages_s11_wB.json"

LEAGUE_CORE_19_DIR = CKPT_ROOT / "league_core_19"
LEAGUE_CORE_20_DIR = CKPT_ROOT / "league_core_20"
LEAGUE_CORE_21_DIR = CKPT_ROOT / "league_core_21"
LEAGUE_CORE_24_DIR = CKPT_ROOT / "league_core_24"
M6_R15_LEAGUE_DIR = CKPT_ROOT / "m6_r15_deploy_league"
M6_FINAL_LEAGUE_DIR = CKPT_ROOT / "m6_final_deploy_league"

FLAGSHIP_SAVE_DIR = CKPT_ROOT / "farm_s11_flagship"
AGGRO_SAVE_DIR = CKPT_ROOT / "farm_s11_aggro_tempo"
JUGG_DEF_SAVE_DIR = CKPT_ROOT / "offside_s11_jugg_defender"
WB_SAVE_DIR = CKPT_ROOT / "farm_s11_wB"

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
CRITIC_RESID_RESET_MARKER = "[V5-TOWER-ENC] Reset critic farm residuals & critic_enc_farm p2 cols on warm-start"
EARLY_STOP_LOG_MARKER = "[V5-EARLY-STOP]"

PASSIVE_FLAGSHIP_NAMES: Tuple[str, ...] = (
    "farm_s11_flagship",
    "farm_s10_flagship",
    "farm_s8_flagship",
)
TIER_B_FARM_CANDIDATES: Tuple[str, ...] = (
    "farm_s11_aggro_tempo",
    "farm_s11_wB",
    "farm_s10_aggro_punisher",
    "farm_s10_wB",
    "farm_s8_wB",
    "farm_s8_jugg_tempo",
)
CANONICAL_FARM_CANDIDATES: Tuple[str, ...] = PASSIVE_FLAGSHIP_NAMES + TIER_B_FARM_CANDIDATES
S11_FARM_NAMES: Tuple[str, ...] = (
    "farm_s11_flagship",
    "farm_s11_aggro_tempo",
    "farm_s11_wB",
)
DEFENDER_S10_NAME = "offside_s10_defender"
DEFENDER_S11_NAME = "offside_s11_jugg_defender"
CANONICAL_DEFENDER_NAMES: Tuple[str, ...] = (DEFENDER_S10_NAME, DEFENDER_S11_NAME)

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
    line = f"[{_utc_now()}][OffsideFarmS11] {msg}"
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
    """Loads read-only Stage-6, Stage-7, Stage-8 & Stage-10 official `--tier full` summaries (strictly unmasked)."""
    out: Dict[str, Dict[str, Any]] = {}
    for p, key in (
        (S6_DONE_WAVE_B, "full_summaries"),
        (S7_DONE_WAVE_B, "full_summaries"),
        (S8_DONE_WAVE_B, "full_summaries"),
        (S10_DONE_WAVE_B, "s10_full_summaries"),
    ):
        if p.is_file():
            d = _read_json(p)
            out.update(dict(d.get(key, {})))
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
        if p.stem.startswith("farm_s9_"):
            raise RuntimeError(f"Masked Stage-9 main leaked into league {league_dir}: {p.name}")
        _assert_unmasked_ckpt(p, label=f"{league_dir.name}/{p.name}")
    return len(pts)


def _assert_canonical_s11_ckpt(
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


def _load_core_19_specs() -> List[Dict[str, str]]:
    """
    Loads the lossless 19-agent unrestricted core from `logs/offside_farm_s10/active_lp_core_s11.json`.
    Strictly excludes masked Stage-9 mains (`farm_s9_*`) and asserts `forbid_subbrf_farm_p2 == False`
    on EVERY ONE of the 19 checkpoints!
    """
    d = _read_json(S10_CORE_S11_JSON)
    summary = d.get("summary", {})
    if not bool(summary.get("lossless_verified", False)) or int(summary.get("core_agent_count", 0)) != 19:
        raise RuntimeError(f"active_lp_core_s11.json invalid: {summary}")
    if float(summary.get("max_lp_delta_pp", 99.0)) != 0.0:
        raise RuntimeError(f"active_lp_core_s11.json not exact lossless: {summary}")

    specs: List[Dict[str, str]] = []
    for row in d["kept_agents"]:
        nm = str(row["name"])
        if nm.startswith("farm_s9_"):
            raise RuntimeError(f"Masked Stage-9 main leaked into core spec: {nm}")
        p = Path(str(row["path"]))
        if not p.is_file():
            raise FileNotFoundError(f"Missing core-19 checkpoint ({nm}): {p}")
        _assert_unmasked_ckpt(p, label=nm)
        specs.append({
            "name": nm,
            "role": str(row["role"]),
            "src": str(p.resolve()),
            "expected_sha256": str(row["sha256"]),
        })

    assert len(specs) == 19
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
        REPO_ROOT / FORK_ARCHIVE_V11_ANTIRUSH_TRAIN,
        S10_CORE_S11_JSON,
        S10_PAYOFF_CACHE,
        S10_DONE_WAVE_B,
        S8_DONE_WAVE_B,
        S10_CKPT_ROOT / "farm_s10_flagship" / "ckpt_u750.pt",
        S10_CKPT_ROOT / "offside_s10_defender" / "ckpt_u500.pt",
        S8_CKPT_ROOT / "league_core_20" / "r17_s1_gen.pt",
    ):
        if not req.exists():
            raise FileNotFoundError(f"Missing required asset: {req}")
    _load_core_19_specs()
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
    """Prunes intermediate checkpoints strictly inside `checkpoints_offside_farm_s11/`."""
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
    """Derives exact fast-gate & seed-gate metrics directly from `--tier full` (zero duplicate eval)."""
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
        "m5_randlock_m1b": _extract_m1b(m5["opponents"]["v5_randlock_anchor"]["telemetry"]),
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
    seed: int = 115001,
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
    assert not bool(subject.meta.get("forbid_subbrf_farm_p2", False)), f"Masked ckpt in Stage 11 M5d: {ckpt_path}"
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
        out_stem=f"{label}_m5d_dfaref_200g", seed=115500 + seed_offset,
    )
    m5d_gm = eval_m5d_bot_forks(
        ckpt, bot_mode=BOT_MODE_GRANDMASTER, bot_label="Grandmaster", n_games=200,
        out_stem=f"{label}_m5d_gm_200g", seed=115600 + seed_offset,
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
        nm = str(m["name"])
        if nm.startswith("farm_s9_"):
            raise RuntimeError(f"Masked Stage-9 main excluded from Stage-11 league: {nm}")
        src = Path(str(m.get("src") or m["path"]))
        _assert_unmasked_ckpt(src, label=nm)
        dst = dst_dir / f"{nm}.pt"
        digest = _hardlink_or_copy(src, dst)
        exp_sha = m.get("expected_sha256")
        if exp_sha and digest != str(exp_sha):
            raise RuntimeError(f"Core SHA256 mismatch for {nm}: got {digest}, expected {exp_sha}")
        pop.append({
            "name": nm,
            "role": str(m["role"]),
            "path": str(src.resolve()),
            "league_path": dst.as_posix(),
            "sha256": digest,
        })
    return pop


def _import_s10_cache_for_core(
    members: Sequence[Mapping[str, Any]],
    dst_cache: PayoffMatrixCache,
    sim_hash: str,
) -> int:
    src_cache = PayoffMatrixCache(S10_PAYOFF_CACHE)
    shas = [str(m["sha256"]) for m in members]
    imported = 0
    for i in range(len(members)):
        for j in range(i + 1, len(members)):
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


def _ensure_league_core_19_and_cache(sim_hash: str) -> Tuple[List[Dict[str, Any]], PayoffMatrixCache, np.ndarray, Dict[Any, Any]]:
    specs_19 = _load_core_19_specs()
    pop_19 = _populate_league(specs_19, LEAGUE_CORE_19_DIR, clean=False)
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    n_imp = _import_s10_cache_for_core(pop_19, cache, sim_hash)
    if n_imp > 0:
        _log(f"[Core 19] Imported {n_imp} verified 400g core pairs from Stage-10 payoff cache.")
    shas_19 = [m["sha256"] for m in pop_19]
    miss = cache.missing_pairs(shas_19, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if miss:
        raise RuntimeError(f"Expected 0 missing pairs in lossless 19x19 core (171/171), got {len(miss)}!")
    M_19, _, _ = cache.build_matrix(shas_19, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_19 = cache.build_cells_map(shas_19, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    return pop_19, cache, M_19, cells_19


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
            "solver": "explicit_stage11_train_meta",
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
        assert not bool(meta.get("forbid_subbrf_farm_p2", False)), f"Masked ckpt in Stage 11 H2H: {mem['name']}"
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
# Two-Tier Archetype-Aware Canonical Dual-Def Minimax LP Portfolio Selector
# =============================================================================

def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _compute_pairwise_correlations(
    M: np.ndarray, names: Sequence[str], targets: Sequence[str], n_base: int = 19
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
    names: Sequence[str],
    *,
    min_w_vec: Sequence[float],
    max_w_vec: Sequence[float],
    group_bounds: Sequence[Tuple[Sequence[int], Optional[float], Optional[float]]] = (),
) -> Optional[Dict[str, Any]]:
    """
    Solves exact bounded minimax LP over `subset_indices`:
      min_{p, v} v
      s.t. M[:, S] p <= v * 1
           sum(p) = 1
           lb <= p <= ub
           for each (G_global, g_lo, g_hi) in group_bounds:
             g_lo <= sum_{k: S[k] in G_global} p_k <= g_hi
    """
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

    # Build extra linear inequality constraints on q = p - lb
    extra_rows: List[Tuple[List[int], float, float]] = []  # (loc_indices, slack_sign, rhs)
    for g_indices, g_lo, g_hi in group_bounds:
        g_set = set(int(i) for i in g_indices)
        g_loc = [k for k, g in enumerate(S) if g in g_set]
        lb_g = float(sum(lb[k] for k in g_loc))
        cap_g = float(sum(cap_q[k] for k in g_loc))
        if g_lo is not None:
            q_lo = float(g_lo) - lb_g
            if q_lo > cap_g + 1e-9:
                return None
            if q_lo > 1e-12:
                if not g_loc:
                    return None
                extra_rows.append((g_loc, -1.0, q_lo))
        if g_hi is not None:
            q_hi = float(g_hi) - lb_g
            if q_hi < -1e-9:
                return None
            if q_hi < min(rem_sum, cap_g) - 1e-12 and g_loc:
                extra_rows.append((g_loc, 1.0, max(0.0, q_hi)))

    M_AS = M[:, S].astype(np.float64)
    base_att = M_AS @ lb
    n_extra = len(extra_rows)
    n_vars = ns + 1 + na + ns + n_extra
    n_rows = na + 1 + ns + n_extra

    c = np.zeros((n_vars,), dtype=np.float64)
    c[ns] = 1.0
    A_eq = np.zeros((n_rows, n_vars), dtype=np.float64)
    b_eq = np.zeros((n_rows,), dtype=np.float64)

    A_eq[:na, :ns] = -M_AS
    A_eq[:na, ns] = 1.0
    A_eq[:na, ns + 1 : ns + 1 + na] = -np.eye(na, dtype=np.float64)
    b_eq[:na] = 2.0 + base_att

    A_eq[na, :ns] = 1.0
    b_eq[na] = max(0.0, rem_sum)

    A_eq[na + 1 : na + 1 + ns, :ns] = np.eye(ns, dtype=np.float64)
    A_eq[na + 1 : na + 1 + ns, ns + 1 + na : ns + 1 + na + ns] = np.eye(ns, dtype=np.float64)
    b_eq[na + 1 : na + 1 + ns] = cap_q

    row_cur = na + 1 + ns
    var_cur = ns + 1 + na + ns
    for g_loc, slack_sign, rhs in extra_rows:
        for k in g_loc:
            A_eq[row_cur, k] = 1.0
        A_eq[row_cur, var_cur] = slack_sign
        b_eq[row_cur] = rhs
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
    if np.any(p_sub > ub + 1e-5) or np.any(p_sub < lb - 1e-5):
        return None
    for g_indices, g_lo, g_hi in group_bounds:
        g_set = set(int(i) for i in g_indices)
        g_share = float(sum(p_sub[k] for k, g in enumerate(S) if g in g_set))
        if g_lo is not None and g_share < float(g_lo) - 1e-5:
            return None
        if g_hi is not None and g_share > float(g_hi) + 1e-5:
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
    max_w_vec: Sequence[float],
    group_bounds: Sequence[Tuple[Sequence[int], Optional[float], Optional[float]]],
    min_eff_sup: float,
) -> Optional[Dict[str, Any]]:
    sol = _solve_bounded_box_minimax_lp(
        M, subset_indices, names,
        min_w_vec=min_w_vec, max_w_vec=max_w_vec, group_bounds=group_bounds,
    )
    if sol is not None and float(sol["eff_support"]) >= min_eff_sup - 1e-6:
        sol["used_farm_max_w_cap"] = float(max(max_w_vec))
        return sol

    farm_set = set(int(i) for i in farm_indices)
    max_cap_hi = max(float(max_w_vec[k]) for k, g in enumerate(subset_indices) if g in farm_set)
    lo_cap = max(float(min_w_vec[k]) for k, g in enumerate(subset_indices) if g in farm_set) + 1e-4
    if lo_cap > max_cap_hi:
        return None
    best: Optional[Dict[str, Any]] = None
    hi_cap = float(max_cap_hi)
    # Binary search on uniform farm cap to satisfy eff_sup >= min_eff_sup
    # First check if a tighter cap even satisfies eff_sup
    probe_caps = np.linspace(lo_cap, hi_cap, 12)
    feasible_lo: Optional[float] = None
    for pc in probe_caps:
        ub_p = [min(float(max_w_vec[k]), float(pc)) if g in farm_set else float(max_w_vec[k]) for k, g in enumerate(subset_indices)]
        s_p = _solve_bounded_box_minimax_lp(
            M, subset_indices, names, min_w_vec=min_w_vec, max_w_vec=ub_p, group_bounds=group_bounds,
        )
        if s_p is not None and float(s_p["eff_support"]) >= min_eff_sup - 1e-6:
            feasible_lo = float(pc)
            best = s_p
            best["used_farm_max_w_cap"] = float(pc)
            break
    if feasible_lo is None or best is None:
        return None
    lo_c = feasible_lo
    hi_c = hi_cap
    for _ in range(14):
        mid = 0.5 * (lo_c + hi_c)
        ub_m = [min(float(max_w_vec[k]), float(mid)) if g in farm_set else float(max_w_vec[k]) for k, g in enumerate(subset_indices)]
        s_m = _solve_bounded_box_minimax_lp(
            M, subset_indices, names, min_w_vec=min_w_vec, max_w_vec=ub_m, group_bounds=group_bounds,
        )
        if s_m is not None and float(s_m["eff_support"]) >= min_eff_sup - 1e-6:
            if float(s_m["minimax_attacker_wr"]) <= float(best["minimax_attacker_wr"]) + 1e-9:
                best = s_m
                best["used_farm_max_w_cap"] = float(mid)
            lo_c = mid
        else:
            hi_c = mid
    return best


def _passes_tier_b_criteria(fs: Mapping[str, Any]) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    if float(fs.get("farm_pct", 0.0)) < 98.0:
        reasons.append(f"Farm%={fs.get('farm_pct')}<98")
    if float(fs.get("early_farm_pct", 0.0)) < 75.0:
        reasons.append(f"EarlyFarm={fs.get('early_farm_pct')}<75")
    if float(fs.get("max_20_plus", 0.0)) < 1.15:
        reasons.append(f"Max20+={fs.get('max_20_plus')}<1.15")
    if float(fs.get("m4_mean_wr", 0.0)) < 75.0:
        reasons.append(f"M4={fs.get('m4_mean_wr')}<75")
    if float(fs.get("m4_farmed_rate", 0.0)) < 98.0:
        reasons.append(f"M4_Rate={fs.get('m4_farmed_rate')}<98")
    if float(fs.get("ten_bot_worst_wr", 0.0)) < 90.0:
        reasons.append(f"10BotWorst={fs.get('ten_bot_worst_wr')}<90")
    if float(fs.get("m4_max_abs_skew", 99.0)) > 10.0:
        reasons.append(f"M4_Skew={fs.get('m4_max_abs_skew')}>10")
    return (len(reasons) == 0), reasons


def _count_severe_exploiter_losses(
    M: np.ndarray,
    pop: Sequence[Mapping[str, Any]],
    agent_idx: int,
    loss_thresh: float = 0.90,
) -> Tuple[int, List[str]]:
    """Counts active exploiters in `pop` that beat `agent_idx` at >= `loss_thresh` (90.0%)."""
    hits: List[str] = []
    for i, m in enumerate(pop):
        if str(m["role"]) == "exploiter" and float(M[i, agent_idx]) >= loss_thresh - 1e-9:
            hits.append(f"{m['name']}({100.0 * float(M[i, agent_idx]):.2f}%)")
    return len(hits), hits


def _get_canonical_tier_pools(
    M: np.ndarray,
    pop: Sequence[Mapping[str, Any]],
    full_summaries: Mapping[str, Mapping[str, Any]],
    pillar1_pass_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Classifies canonical unrestricted (`sim_hash=1978f5d7, wait1_only=True, forbid_subbrf_farm_p2=False`)
    agents into Tier-A Flagships, Tier-B Supporting Farmers (with Anti-Weak-Agent Guard), and Dual NativeDef.
    """
    names = [str(m["name"]) for m in pop]
    p1_set = set(pillar1_pass_names or ())

    tier_a_all: List[int] = []
    tier_a_guarded: List[int] = []
    tier_b_eligible: List[int] = []
    tier_b_disqualified: Dict[str, Any] = {}
    all_canon_farmers: List[int] = []

    for i, m in enumerate(pop):
        nm = str(m["name"])
        if nm not in set(CANONICAL_FARM_CANDIDATES):
            continue
        p = Path(str(m.get("league_path") or m["path"]))
        _assert_canonical_s11_ckpt(p, label=nm, require_decoupled=(nm.startswith("farm_s11_") or nm.startswith("farm_s10_")))
        all_canon_farmers.append(i)
        n_sev, sev_list = _count_severe_exploiter_losses(M, pop, i, loss_thresh=0.90)
        fs = full_summaries.get(nm)

        if nm in PASSIVE_FLAGSHIP_NAMES:
            tier_a_all.append(i)
            if n_sev < 2:
                tier_a_guarded.append(i)
        elif nm in TIER_B_FARM_CANDIDATES:
            if fs is None:
                tier_b_disqualified[nm] = ["missing_full_summary"]
                continue
            ok_b, reasons = _passes_tier_b_criteria(fs)
            if n_sev >= 2:
                ok_b = False
                reasons.append(f"anti_weak_agent_guard({n_sev}>=2 exp>=90%: {', '.join(sev_list)})")
            if ok_b:
                tier_b_eligible.append(i)
            else:
                tier_b_disqualified[nm] = reasons

    # Tier-A priority: Pillar-1 passing S11 flagship(s) -> any S11 flagship -> best canonical flagship
    p1_flagships = [i for i in tier_a_all if names[i] in p1_set]
    s11_flagships = [i for i in tier_a_all if names[i].startswith("farm_s11_")]
    if p1_flagships:
        tier_a_primary = [i for i in p1_flagships if i in tier_a_guarded] or p1_flagships
        tier_a_mode = "pillar1_pass_flagship"
    elif s11_flagships:
        tier_a_primary = [i for i in s11_flagships if i in tier_a_guarded] or s11_flagships
        tier_a_mode = "highest_t1_s11_flagship_fallback"
    else:
        tier_a_primary = tier_a_guarded or tier_a_all
        tier_a_mode = "canonical_flagship_fallback"

    # Also allow Pillar-1 passing S11 non-flagship farmers as Tier-A if flagship didn't pass Pillar 1
    p1_s11_nonflag = [i for i in tier_b_eligible if names[i] in p1_set and names[i].startswith("farm_s11_")]
    if not p1_flagships and p1_s11_nonflag:
        tier_a_primary = list(dict.fromkeys(p1_s11_nonflag + tier_a_primary))
        tier_a_mode = "pillar1_pass_s11_farmer_plus_flagship"

    # Dual Canonical NativeDef check
    def_indices: List[int] = []
    def_warnings: List[str] = []
    for dnm in CANONICAL_DEFENDER_NAMES:
        if dnm in names:
            di = names.index(dnm)
            _assert_canonical_s11_ckpt(
                Path(str(pop[di].get("league_path") or pop[di]["path"])),
                label=dnm,
                require_decoupled=True,
            )
            def_indices.append(di)

    def_pair_r: Optional[float] = None
    if len(def_indices) == 2:
        nb_eff = min(19, int(M.shape[1]))
        def_pair_r = round(_pearson_r(M[def_indices[0], :nb_eff], M[def_indices[1], :nb_eff]), 4)
        if def_pair_r > 0.35:
            def_warnings.append(f"dual_def_corr_gt_0.35 (r={def_pair_r:+.4f})")

    # Broken defender check: a defender is considered broken ONLY if it loses > 80% to ALL of
    # exp_farm10_cross, exp_farm9_cross, exp_farm8_cross AND exp_farm9_self
    healthy_defs: List[int] = []
    for di in def_indices:
        dnm = names[di]
        key_exps = [nm for nm in ("exp_farm10_cross", "exp_farm9_cross", "exp_farm8_cross", "exp_farm9_self") if nm in names]
        beats = sum(1 for enm in key_exps if float(M[di, names.index(enm)]) >= 0.50)
        if beats == 0 and len(key_exps) >= 3:
            def_warnings.append(f"broken_defender_excluded:{dnm}(beats=0/{len(key_exps)})")
        else:
            healthy_defs.append(di)
    if not healthy_defs:
        healthy_defs = list(def_indices)

    return {
        "tier_a_primary": tier_a_primary,
        "tier_a_mode": tier_a_mode,
        "tier_a_names": [names[i] for i in tier_a_primary],
        "tier_b_eligible": tier_b_eligible,
        "tier_b_names": [names[i] for i in tier_b_eligible],
        "tier_b_disqualified": tier_b_disqualified,
        "all_canon_farmers": all_canon_farmers,
        "defender_indices": healthy_defs,
        "defender_names": [names[i] for i in healthy_defs],
        "defender_pair_r": def_pair_r,
        "defender_warnings": def_warnings,
    }


def _solve_s11_two_tier_deploy_portfolio(
    M: np.ndarray,
    pop: Sequence[Mapping[str, Any]],
    full_summaries: Mapping[str, Mapping[str, Any]],
    *,
    pillar1_pass_names: Optional[Sequence[str]] = None,
    farm_floor: float = 0.75,
    farm_ceil: float = 0.80,
    tier_a_floor: float = 0.20,
    tier_a_ceil: float = 0.30,
    tier_b_floor: float = 0.45,
    tier_b_ceil: float = 0.55,
    passive_flagship_ceil: float = 0.30,
    def_each_lo: float = 0.10,
    def_each_hi: float = 0.15,
    def_total_lo: float = 0.20,
    def_total_hi: float = 0.25,
    max_w_cap: float = 0.35,
    min_w_floor: float = 0.10,
    min_eff_sup: float = 3.80,
    max_pair_r_cap: float = 0.80,
    require_s11_farm: bool = True,
    force_include_names: Sequence[str] = (),
) -> Dict[str, Any]:
    """
    Stage-11 Two-Tier Archetype-Aware Canonical Dual-Def Deploy Portfolio Selector (Reviewer #3 Spec):
      1. Strictly canonical checkpoints (`sim_hash=1978f5d7, wait1_only=True, forbid_subbrf_farm_p2=False`).
      2. Tier-A Flagship Slot (`20%-30%`): >= 1 Pillar-1 Flagship (fallback: highest-T1 S11 flagship).
         Combined passive `*_flagship` capped at `<= 30%`.
      3. Tier-B Supporting Farmers (`45%-55%` across `2-3` distinct farmers): satisfies Farm>=98%,
         EarlyFarm>=75%, Max20+>=1.15, M4>=75%, M4_Rate>=98%, 10BotWorst>=90%, M4_Skew<=10pp,
         plus Anti-Weak-Agent Guard (disqualifies any farmer losing >= 90% to >= 2 active exploiters).
      4. Dual Orthogonal Canonical NativeDef (`20%-25%` total): `offside_s10_defender` in `[10%, 15%]`
         + `offside_s11_jugg_defender` in `[10%, 15%]` (fallback to single defender `[20%, 25%]` ONLY
         if one defender is broken).
      5. `N = 5` or `6` members, `FarmShare in [75%, 80%]`, `max_w <= 35%`, `min_w >= 10%`,
         `eff_sup >= 3.80`, pairwise clone cap `max_r <= 0.80`, minimizing exact pruned-core
         worst-case attacker WR% (ties within `0.35 pp` broken by lower `mean_r`, higher Stage-11
         `decoupled_v1` weight, then higher `eff_sup`).
    """
    names = [str(m["name"]) for m in pop]
    pools = _get_canonical_tier_pools(M, pop, full_summaries, pillar1_pass_names=pillar1_pass_names)
    tier_a_cands: List[int] = pools["tier_a_primary"]
    tier_b_cands: List[int] = pools["tier_b_eligible"]
    def_indices: List[int] = pools["defender_indices"]
    passive_global = [i for i, nm in enumerate(names) if nm in PASSIVE_FLAGSHIP_NAMES]

    if not tier_a_cands:
        raise RuntimeError("No Tier-A canonical flagship candidate available!")
    if len(tier_b_cands) < 2:
        raise RuntimeError(
            f"Need >= 2 Tier-B supporting canonical farmers, got {pools['tier_b_names']} "
            f"(disqualified={pools['tier_b_disqualified']})"
        )
    if not def_indices:
        raise RuntimeError("No canonical NativeDef available in population!")

    dual_def_active = (len(def_indices) == 2)
    force_set = set(force_include_names)

    # Unconstrained canonical deploy LP across all eligible Tier-A + Tier-B + Def
    all_farm_pool = sorted(set(tier_a_cands) | set(tier_b_cands))
    uncon_sub = sorted(set(all_farm_pool) | set(def_indices))
    uncon_lb = [0.0 for _ in uncon_sub]
    uncon_ub = [1.0 for _ in uncon_sub]
    uncon_gb = [
        (all_farm_pool, farm_floor, farm_ceil),
        (def_indices, def_total_lo, def_total_hi),
    ]
    uncon_sol = _solve_bounded_box_minimax_lp(
        M, uncon_sub, names, min_w_vec=uncon_lb, max_w_vec=uncon_ub, group_bounds=uncon_gb,
    )

    def _search_candidates(r_cap: float, eff_floor: float) -> List[Tuple[Dict[str, Any], Dict[str, Any], List[int]]]:
        found: List[Tuple[Dict[str, Any], Dict[str, Any], List[int]]] = []
        # N = 5 (1 Tier-A + 2 Tier-B + 2 Def) and N = 6 (1 Tier-A + 3 Tier-B + 2 Def)
        # (If single-def fallback, adjust N accordingly)
        for ta in tier_a_cands:
            tb_pool = [i for i in tier_b_cands if i != ta]
            for n_b in (2, 3):
                if len(tb_pool) < n_b:
                    continue
                for tb_comb in itertools.combinations(tb_pool, n_b):
                    sub = [ta] + list(tb_comb) + list(def_indices)
                    sub_names = [names[i] for i in sub]
                    if force_set and not force_set.issubset(set(sub_names)):
                        continue
                    if require_s11_farm and not any(nm.startswith("farm_s11_") for nm in sub_names):
                        continue
                    ortho = _compute_pairwise_correlations(M, names, sub_names, n_base=19)
                    if float(ortho["max_r"]) > r_cap + 1e-6:
                        continue

                    min_w_vec: List[float] = []
                    max_w_vec: List[float] = []
                    for g in sub:
                        if g == ta:
                            min_w_vec.append(max(min_w_floor, tier_a_floor))
                            max_w_vec.append(min(max_w_cap, tier_a_ceil))
                        elif g in tb_comb:
                            min_w_vec.append(min_w_floor)
                            max_w_vec.append(max_w_cap)
                        else:
                            if dual_def_active:
                                min_w_vec.append(def_each_lo)
                                max_w_vec.append(def_each_hi)
                            else:
                                min_w_vec.append(def_total_lo)
                                max_w_vec.append(def_total_hi)

                    farm_in_sub = [ta] + list(tb_comb)
                    group_bounds: List[Tuple[Sequence[int], Optional[float], Optional[float]]] = [
                        (farm_in_sub, farm_floor, farm_ceil),
                        (list(tb_comb), tier_b_floor, tier_b_ceil),
                        (list(def_indices), def_total_lo, def_total_hi),
                        (passive_global, None, passive_flagship_ceil),
                    ]
                    sol = _solve_box_subset_with_eff_sup(
                        M, sub, farm_in_sub, names,
                        min_w_vec=min_w_vec,
                        max_w_vec=max_w_vec,
                        group_bounds=group_bounds,
                        min_eff_sup=eff_floor,
                    )
                    if sol is None:
                        continue
                    found.append((sol, ortho, sub))
        return found

    relax_note = "strict_spec"
    candidates = _search_candidates(max_pair_r_cap, min_eff_sup)
    if not candidates:
        relax_note = "relaxed_max_r_0.86"
        _log(f"[PORTFOLIO WARN] 0 candidates with max_r<={max_pair_r_cap:.2f}; relaxing max_r cap to 0.86.")
        candidates = _search_candidates(0.86, min_eff_sup)
    if not candidates:
        relax_note = "relaxed_max_r_0.95_eff_3.50"
        _log("[PORTFOLIO WARN] 0 candidates with max_r<=0.86; relaxing max_r<=0.95 & eff_sup>=3.50.")
        candidates = _search_candidates(0.95, 3.50)
    if not candidates:
        raise RuntimeError("No feasible Stage-11 Two-Tier Canonical Dual-Def Portfolio found!")

    def _s11_weight(sol: Mapping[str, Any]) -> float:
        return sum(
            float(w) for k, w in sol["active_weights_by_name"].items()
            if k.startswith("farm_s11_") or k == DEFENDER_S11_NAME
        )

    # Objective: minimize exact pruned-core worst-case attacker WR%
    # Ties within 0.35 pp broken by: lower mean_r, higher Stage-11 decoupled_v1 weight, higher eff_sup
    candidates.sort(key=lambda c: float(c[0]["minimax_attacker_wr_pct"]))
    best_wr = float(candidates[0][0]["minimax_attacker_wr_pct"])
    near_best = [c for c in candidates if float(c[0]["minimax_attacker_wr_pct"]) <= best_wr + 0.35]
    best_sol, best_ortho, best_sub = min(
        near_best,
        key=lambda c: (
            float(c[1]["mean_r"]),
            -_s11_weight(c[0]),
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
    farm_share_actual = sum(v for k, v in active_map.items() if k not in CANONICAL_DEFENDER_NAMES)
    def_share_actual = sum(v for k, v in active_map.items() if k in CANONICAL_DEFENDER_NAMES)
    passive_share_actual = sum(v for k, v in active_map.items() if k in PASSIVE_FLAGSHIP_NAMES)
    s11_share_actual = sum(
        v for k, v in active_map.items() if k.startswith("farm_s11_") or k == DEFENDER_S11_NAME
    )

    # Hard invariant assertions
    assert farm_floor - 1e-5 <= farm_share_actual <= farm_ceil + 1e-5
    assert def_total_lo - 1e-5 <= def_share_actual <= def_total_hi + 1e-5
    assert passive_share_actual <= passive_flagship_ceil + 1e-5
    assert max_w_actual <= max_w_cap + 1e-5
    assert min_w_actual >= min_w_floor - 1e-5
    for k in active_map:
        assert k in set(CANONICAL_FARM_CANDIDATES) | set(CANONICAL_DEFENDER_NAMES), f"Non-canonical member leaked: {k}"

    return {
        "portfolio_type": "CANONICAL_TWOTIER_DUALDEF_UNRESTRICTED",
        "selection_regime": relax_note,
        "tier_pools": {
            "tier_a_mode": pools["tier_a_mode"],
            "tier_a_names": pools["tier_a_names"],
            "tier_b_names": pools["tier_b_names"],
            "tier_b_disqualified": pools["tier_b_disqualified"],
            "defender_names": pools["defender_names"],
            "defender_pair_r": pools["defender_pair_r"],
            "defender_warnings": pools["defender_warnings"],
        },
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
        "passive_flagship_share_pct": round(100.0 * passive_share_actual, 4),
        "s11_share_pct": round(100.0 * s11_share_actual, 4),
        "minimax_attacker_wr": float(best_sol["minimax_attacker_wr"]),
        "minimax_attacker_wr_pct": round(100.0 * float(best_sol["minimax_attacker_wr"]), 4),
        "worst_attacker_name": str(best_sol["worst_attacker_name"]),
        "used_farm_max_w_cap": float(best_sol.get("used_farm_max_w_cap", max_w_cap)),
        "attacker_wr_by_name": dict(best_sol["attacker_wr_by_name"]),
        "orthogonality_19base": best_ortho,
        "num_feasible_candidates": len(candidates),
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
    pools = _get_canonical_tier_pools(M, pop, full_summaries)
    canon_farm_cands = sorted(set(pools["tier_a_primary"]) | set(pools["tier_b_eligible"]))
    if not canon_farm_cands:
        canon_farm_cands = pools["all_canon_farmers"]
    canon_def_indices = pools["defender_indices"]
    elig_canonical_deploy = sorted(set(canon_farm_cands) | set(canon_def_indices))

    dm = solve_restricted_minimax_deploy(M, eligible_indices=elig_all_mains, names=names)
    dm_farm_all = solve_restricted_minimax_deploy(M, eligible_indices=elig_farm_mains, names=names)
    dm_farm_canon = solve_restricted_minimax_deploy(M, eligible_indices=canon_farm_cands, names=names)

    # Canonical Deploy LP (FarmShare in [0.75, 0.80] across canonical Tier-A/B farmers + canonical Dual-Def)
    canon_deploy_summary: Optional[Dict[str, Any]] = None
    if canon_def_indices and canon_farm_cands:
        lb_v = [0.0 for _ in elig_canonical_deploy]
        ub_v = [1.0 for _ in elig_canonical_deploy]
        sol_cd = _solve_bounded_box_minimax_lp(
            M, elig_canonical_deploy, names,
            min_w_vec=lb_v, max_w_vec=ub_v,
            group_bounds=[
                (canon_farm_cands, 0.75, 0.80),
                (canon_def_indices, 0.20, 0.25),
            ],
        )
        if sol_cd is not None:
            f_sh = 100.0 * sum(
                float(v) for k, v in sol_cd["active_weights_by_name"].items() if k not in CANONICAL_DEFENDER_NAMES
            )
            d_sh = 100.0 * sum(
                float(v) for k, v in sol_cd["active_weights_by_name"].items() if k in CANONICAL_DEFENDER_NAMES
            )
            canon_deploy_summary = {
                "minimax_attacker_wr_pct": round(float(sol_cd["minimax_attacker_wr_pct"]), 4),
                "worst_attacker_name": str(sol_cd["worst_attacker_name"]),
                "eff_support": round(float(sol_cd["eff_support"]), 4),
                "farm_share_pct": round(f_sh, 4),
                "defender_share_pct": round(d_sh, 4),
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
    s11_share_all_pct = 100.0 * sum(
        float(w) for nm, w in dm["weights_by_name"].items()
        if str(nm).startswith("farm_s11_") or str(nm) == DEFENDER_S11_NAME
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
            "s11_deploy_share_pct": round(s11_share_all_pct, 4),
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
        f"(worst={dm['worst_attacker_name']}, eff_sup={dm['eff_support']:.2f}, Farm={farm_share_all_pct:.1f}%, S11={s11_share_all_pct:.1f}%)\n"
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
        "s11_deploy_share_pct": round(s11_share_all_pct, 4),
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
# Step 11.0 — Lossless 19-Agent Unrestricted Core & 4 Stage-11 Fork Curriculums
# =============================================================================

def run_step_11_0(sim_hash: str) -> Dict[str, Any]:
    tag = "step_11_0_init"
    _log("=== STEP 11.0: Import Lossless 19-Agent Unrestricted Core (171/171 Pairs) & 4 Stage-11 Fork Curriculums ===")
    t0 = time.perf_counter()
    pop_19, _, M_19, _ = _ensure_league_core_19_and_cache(sim_hash)
    n_checked = _assert_league_all_unmasked(LEAGUE_CORE_19_DIR)
    assert n_checked == 19

    fork_flagship = {
        "schema": "v5_fork_stages_v1",
        "description": (
            "Stage-11.1 Flagship macro fork curriculum: "
            "50% v2026_4 R16-R28 + 50% v2026_5 R18-R28 BRF/GZ, prob 0.35 -> 0.30 (u0..u200), held 0.30."
        ),
        "stages": [
            {
                "name": "s11_flagship_anneal",
                "start_upd": 0, "end_upd": 200, "schedule": "linear",
                "prob_start": 0.35, "prob_end": 0.30,
                "archives": [
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.50},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.50},
                ],
            },
            {
                "name": "s11_flagship_hold",
                "start_upd": 200, "end_upd": 2000, "schedule": "linear",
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
            "Stage-11.2 Aggro-Tempo fork curriculum: "
            "35% v2026_11 R11-R15 Anti-Rush + 35% v2026_4 + 30% v2026_5, prob 0.35 -> 0.25 (u0..u200), held 0.25."
        ),
        "stages": [
            {
                "name": "s11_aggro_anneal",
                "start_upd": 0, "end_upd": 200, "schedule": "linear",
                "prob_start": 0.35, "prob_end": 0.25,
                "archives": [
                    {"path": FORK_ARCHIVE_V11_ANTIRUSH_TRAIN, "weight": 0.35},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.35},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.30},
                ],
            },
            {
                "name": "s11_aggro_hold",
                "start_upd": 200, "end_upd": 2000, "schedule": "linear",
                "prob_start": 0.25, "prob_end": 0.25,
                "archives": [
                    {"path": FORK_ARCHIVE_V11_ANTIRUSH_TRAIN, "weight": 0.35},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.35},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.30},
                ],
            },
        ],
    }
    _write_json_atomic(FORK_STAGES_AGGRO_JSON, fork_aggro)

    fork_jugg_def = {
        "schema": "v5_fork_stages_v1",
        "description": (
            "Stage-11.3 Jugg-Defender fork curriculum: "
            "60% v2026_11 R11-R15 Anti-Rush + 20% v2026_8 R12-R14 Anti-Rush + 20% v2026_4, prob 0.25 -> 0.15 (u0..u150), held 0.15."
        ),
        "stages": [
            {
                "name": "s11_jugg_def_anneal",
                "start_upd": 0, "end_upd": 150, "schedule": "linear",
                "prob_start": 0.25, "prob_end": 0.15,
                "archives": [
                    {"path": FORK_ARCHIVE_V11_ANTIRUSH_TRAIN, "weight": 0.60},
                    {"path": FORK_ARCHIVE_V8_ANTIRUSH_TRAIN, "weight": 0.20},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.20},
                ],
            },
            {
                "name": "s11_jugg_def_hold",
                "start_upd": 150, "end_upd": 2000, "schedule": "linear",
                "prob_start": 0.15, "prob_end": 0.15,
                "archives": [
                    {"path": FORK_ARCHIVE_V11_ANTIRUSH_TRAIN, "weight": 0.60},
                    {"path": FORK_ARCHIVE_V8_ANTIRUSH_TRAIN, "weight": 0.20},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.20},
                ],
            },
        ],
    }
    _write_json_atomic(FORK_STAGES_JUGG_DEF_JSON, fork_jugg_def)

    fork_wb = {
        "schema": "v5_fork_stages_v1",
        "description": (
            "Stage-11.5 Wave-B Closer fork curriculum: "
            "40% v2026_11 R11-R15 Anti-Rush + 30% v2026_4 + 30% v2026_5, prob 0.30 -> 0.25 (u0..u200), held 0.25."
        ),
        "stages": [
            {
                "name": "s11_wb_anneal",
                "start_upd": 0, "end_upd": 200, "schedule": "linear",
                "prob_start": 0.30, "prob_end": 0.25,
                "archives": [
                    {"path": FORK_ARCHIVE_V11_ANTIRUSH_TRAIN, "weight": 0.40},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.30},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.30},
                ],
            },
            {
                "name": "s11_wb_hold",
                "start_upd": 200, "end_upd": 2000, "schedule": "linear",
                "prob_start": 0.25, "prob_end": 0.25,
                "archives": [
                    {"path": FORK_ARCHIVE_V11_ANTIRUSH_TRAIN, "weight": 0.40},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.30},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.30},
                ],
            },
        ],
    }
    _write_json_atomic(FORK_STAGES_WB_JSON, fork_wb)

    for fp, exp_u0, u_mid, exp_mid in (
        (FORK_STAGES_FLAGSHIP_JSON, 0.35, 200, 0.30),
        (FORK_STAGES_AGGRO_JSON, 0.35, 200, 0.25),
        (FORK_STAGES_JUGG_DEF_JSON, 0.25, 150, 0.15),
        (FORK_STAGES_WB_JSON, 0.30, 200, 0.25),
    ):
        sched = ForkStageScheduler.from_json(fp)
        assert abs(sched.resolve(0)["fork_prob"] - exp_u0) < 1e-6
        assert abs(sched.resolve(u_mid)["fork_prob"] - exp_mid) < 1e-6
        assert abs(sched.resolve(699)["fork_prob"] - exp_mid) < 1e-6

    dt = time.perf_counter() - t0
    info = {
        "sim_hash": sim_hash,
        "cached_core_19x19_pairs": 171,
        "league_core_19_count": len(pop_19),
        "all_19_unmasked_verified": True,
        "matrix_shape": list(M_19.shape),
        "core_names": [m["name"] for m in pop_19],
        "elapsed_s": round(dt, 1),
    }
    _mark_done(tag, info)
    _log(
        f"[Step 11.0 OK] 171/171 verified 19x19 lossless unrestricted core pairs ready (0 missing, 0 masked Stage-9 mains) | "
        f"league_core_19={len(pop_19)} | 4 Stage-11 fork stage JSONs validated ({dt:.1f}s)."
    )
    return info


# =============================================================================
# Shared Stage-11 Unrestricted Decoupled Main / Defender Trainer Helper
# =============================================================================

def _run_s11_agent(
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
    reset_critic_farm_residuals: bool,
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
    kl_nonwait_mult: float,
    kl_ptr_coef: float,
    kl_farm_p1_bonus: float,
    kl_farm_conv_steer: float,
    kl_dead_ll_only: bool,
    kl_subbrf_p2_beta: float,
    kl_subbrf_p2_hold_frac: float,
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
        f"(expand_from_flat={expand_from_flat}, reset_critic_farm_res={reset_critic_farm_residuals}), "
        f"league={league_dir.name}({n_lg} unmasked), init={init_ckpt.parent.name}/{init_ckpt.name}, "
        f"lr={lr}->{lr_end}, ent={ent_coef}->{ent_coef_end}, critic_warmup={critic_warmup_updates} (clr={critic_lr}), "
        f"eps={type_explore_eps}, KLA={kl_coef}@U{kl_anneal_end}(dead_ll={kl_dead_ll_only}, beta={kl_subbrf_p2_beta}) ==="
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
        if reset_critic_farm_residuals:
            cmd.append("--reset-critic-farm-residuals-init")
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
                "--kl-anchor-nonwait-mult", str(kl_nonwait_mult),
            ])
            if kl_ptr_coef > 0.0:
                cmd.extend(["--kl-anchor-ptr-coef", str(kl_ptr_coef)])
            if kl_farm_p1_bonus > 0.0:
                cmd.extend(["--kl-anchor-farm-p1-bonus", str(kl_farm_p1_bonus)])
            if kl_farm_conv_steer > 0.0:
                cmd.extend(["--kl-anchor-farm-conv-steer", str(kl_farm_conv_steer)])
            if kl_dead_ll_only:
                cmd.extend([
                    "--kl-anchor-mask-subbrf-farm-p2",
                    "--kl-anchor-dead-ll-only",
                    "--kl-anchor-subbrf-p2-beta", str(kl_subbrf_p2_beta),
                    "--kl-anchor-subbrf-p2-hold-frac", str(kl_subbrf_p2_hold_frac),
                ])
            else:
                cmd.extend(["--kl-anchor-subbrf-p2-beta", "0.0"])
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
    if reset_critic_farm_residuals:
        _verify_log_marker(log_file, CRITIC_RESID_RESET_MARKER, "CRITIC_RESID_RESET", required=True)
    ckpt_audit = _assert_canonical_s11_ckpt(final_ckpt, label=run_name, require_decoupled=True)

    # Run --tier fast ONLY at u200 pure-RL tail start (confirm dead-LL cleanup!)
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
            f"w01_11={tm1b['upg_f_wasted_01_11']} w21_31={tm1b['upg_f_wasted_21_31']} strand={tm1b['stranded_x1_frac']} "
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
        "reset_critic_farm_residuals": reset_critic_farm_residuals,
        "kl_dead_ll_only": kl_dead_ll_only,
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
# Step 11.1 — Wave-A Main #1: farm_s11_flagship (750u)
# =============================================================================

def run_step_11_1_flagship(sim_hash: str) -> Dict[str, Any]:
    pop_19, _, M_19, cells_19 = _ensure_league_core_19_and_cache(sim_hash)
    names_19 = [m["name"] for m in pop_19]
    # Explicit sum = 0.94 (13 agents), remaining 6 core agents = 0.06 uniform
    w19 = _build_exact_weights(
        names_19,
        {
            "exp_farm10_cross": 0.14,
            "exp_farm10_self": 0.12,
            "exp_farm9_self": 0.10,
            "exp_farm9_cross": 0.08,
            "exp_farm8_self": 0.08,
            "exp_farm8_cross": 0.06,
            "exp_farm7_self": 0.06,
            "exp_farm7_cross": 0.06,
            "farm_s7_wB": 0.06,
            "farm_s8_wB": 0.06,
            "farm_s10_aggro_punisher": 0.04,
            DEFENDER_S10_NAME: 0.04,
            "r17_s1_gen": 0.04,
        },
    )
    meta_json = _export_train_meta(
        pop_19, M_19, cells_19, w19,
        LOG_ROOT / "meta_s11_flagship.json",
        "offside_farm_s11_flagship_train_meta",
        sim_hash,
    )
    init_ck = S10_CKPT_ROOT / "farm_s10_flagship" / "ckpt_u750.pt"
    return _run_s11_agent(
        sim_hash=sim_hash,
        run_name="farm_s11_flagship",
        tag="step_11_1_farm_s11_flagship",
        save_dir=FLAGSHIP_SAVE_DIR,
        league_dir=LEAGUE_CORE_19_DIR,
        meta_json=meta_json,
        fork_stages_json=FORK_STAGES_FLAGSHIP_JSON,
        init_ckpt=init_ck,
        expand_from_flat=False,
        reset_critic_farm_residuals=True,
        updates=750,
        save_every=50,
        tail_start_upd=200,
        critic_warmup_updates=40,
        critic_lr="4e-4",
        lr="7.0e-5",
        lr_end="2.0e-5",
        ent_coef="0.0022",
        ent_coef_end="0.0003",
        sub_ent_mult="0.25",
        type_explore_eps="0.004",
        type_explore_anneal_start=40,
        type_explore_anneal_end=150,
        kl_anchor_ckpt=init_ck,
        kl_coef="0.012",
        kl_anneal_end=200,
        kl_max_round=18,
        kl_nonwait_mult=4.0,
        kl_ptr_coef=1.0,
        kl_farm_p1_bonus=2.0,
        kl_farm_conv_steer=1.2,
        kl_dead_ll_only=True,
        kl_subbrf_p2_beta=0.08,
        kl_subbrf_p2_hold_frac=0.45,
        seed=11101,
        m5d_seed_offset=0,
        expect_wait1_split=True,
    )


# =============================================================================
# Step 11.2 — Wave-A Main #2: farm_s11_aggro_tempo (750u)
# =============================================================================

def run_step_11_2_aggro_tempo(sim_hash: str) -> Dict[str, Any]:
    pop_19, _, M_19, cells_19 = _ensure_league_core_19_and_cache(sim_hash)
    flag_ck = FLAGSHIP_SAVE_DIR / "ckpt_u750.pt"
    if not flag_ck.is_file():
        raise FileNotFoundError(f"Missing farm_s11_flagship ckpt for league_core_20: {flag_ck}")

    members_20_spec = [{"name": m["name"], "role": m["role"], "src": m["path"]} for m in pop_19] + [
        {"name": "farm_s11_flagship", "role": "main", "src": str(flag_ck.resolve())},
    ]
    pop_20 = _populate_league(members_20_spec, LEAGUE_CORE_20_DIR, clean=True)
    names_20 = [m["name"] for m in pop_20]
    M_20 = np.full((20, 20), 0.5, dtype=np.float64)
    M_20[:19, :19] = M_19

    # Balanced 55% Anti-Rush / 45% Macro (explicit sum = 0.96, remaining 9 core = 0.04 uniform)
    w20 = _build_exact_weights(
        names_20,
        {
            # 55% Anti-Rush
            "exp_farm10_cross": 0.22,
            "exp_farm10_self": 0.10,
            "exp_farm9_cross": 0.10,
            "exp_farm9_self": 0.07,
            "exp_farm8_cross": 0.04,
            DEFENDER_S10_NAME: 0.02,
            # 45% Macro (41% explicit + 4% remaining 9 core agents)
            "farm_s11_flagship": 0.14,
            "farm_s8_wB": 0.10,
            "farm_s7_wB": 0.08,
            "farm_s8_jugg_tempo": 0.05,
            "r17_s1_gen": 0.04,
        },
    )
    meta_json = _export_train_meta(
        pop_20, M_20, cells_19, w20,
        LOG_ROOT / "meta_s11_aggro_tempo.json",
        "offside_farm_s11_aggro_tempo_train_meta",
        sim_hash,
    )
    return _run_s11_agent(
        sim_hash=sim_hash,
        run_name="farm_s11_aggro_tempo",
        tag="step_11_2_farm_s11_aggro_tempo",
        save_dir=AGGRO_SAVE_DIR,
        league_dir=LEAGUE_CORE_20_DIR,
        meta_json=meta_json,
        fork_stages_json=FORK_STAGES_AGGRO_JSON,
        init_ckpt=flag_ck,
        expand_from_flat=False,
        reset_critic_farm_residuals=True,
        updates=750,
        save_every=50,
        tail_start_upd=200,
        critic_warmup_updates=40,
        critic_lr="5e-4",
        lr="5.5e-5",
        lr_end="1.8e-5",
        ent_coef="0.0020",
        ent_coef_end="0.0003",
        sub_ent_mult="0.25",
        type_explore_eps="0.004",
        type_explore_anneal_start=40,
        type_explore_anneal_end=150,
        kl_anchor_ckpt=flag_ck,
        kl_coef="0.015",
        kl_anneal_end=200,
        kl_max_round=16,
        kl_nonwait_mult=4.0,
        kl_ptr_coef=1.2,
        kl_farm_p1_bonus=2.0,
        kl_farm_conv_steer=0.8,
        kl_dead_ll_only=True,
        kl_subbrf_p2_beta=0.05,
        kl_subbrf_p2_hold_frac=0.45,
        seed=11202,
        m5d_seed_offset=200,
        expect_wait1_split=True,
    )


# =============================================================================
# Step 11.3 — Wave-A Main #3: offside_s11_jugg_defender (500u)
# =============================================================================

def run_step_11_3_jugg_defender(sim_hash: str) -> Dict[str, Any]:
    pop_19, _, M_19, cells_19 = _ensure_league_core_19_and_cache(sim_hash)
    flag_ck = FLAGSHIP_SAVE_DIR / "ckpt_u750.pt"
    aggro_ck = AGGRO_SAVE_DIR / "ckpt_u750.pt"
    if not flag_ck.is_file() or not aggro_ck.is_file():
        raise FileNotFoundError("Missing Wave-A farmer ckpt(s) required for league_core_21.")

    members_21_spec = [{"name": m["name"], "role": m["role"], "src": m["path"]} for m in pop_19] + [
        {"name": "farm_s11_flagship", "role": "main", "src": str(flag_ck.resolve())},
        {"name": "farm_s11_aggro_tempo", "role": "main", "src": str(aggro_ck.resolve())},
    ]
    pop_21 = _populate_league(members_21_spec, LEAGUE_CORE_21_DIR, clean=True)
    names_21 = [m["name"] for m in pop_21]
    M_21 = np.full((21, 21), 0.5, dtype=np.float64)
    M_21[:19, :19] = M_19

    # Explicit sum = 0.98 (10 agents), remaining 11 core agents = 0.02 uniform
    w21 = _build_exact_weights(
        names_21,
        {
            "exp_farm10_cross": 0.22,
            "exp_farm10_self": 0.16,
            "exp_farm9_cross": 0.12,
            "exp_farm9_self": 0.12,
            "exp_farm8_cross": 0.10,
            "exp_farm7_cross": 0.08,
            "exp_farm8_self": 0.06,
            DEFENDER_S10_NAME: 0.04,
            "farm_s11_flagship": 0.04,
            "farm_s11_aggro_tempo": 0.04,
        },
    )
    meta_json = _export_train_meta(
        pop_21, M_21, cells_19, w21,
        LOG_ROOT / "meta_s11_jugg_defender.json",
        "offside_s11_jugg_defender_train_meta",
        sim_hash,
    )
    init_ck = S8_CKPT_ROOT / "league_core_20" / "r17_s1_gen.pt"
    return _run_s11_agent(
        sim_hash=sim_hash,
        run_name=DEFENDER_S11_NAME,
        tag="step_11_3_offside_s11_jugg_defender",
        save_dir=JUGG_DEF_SAVE_DIR,
        league_dir=LEAGUE_CORE_21_DIR,
        meta_json=meta_json,
        fork_stages_json=FORK_STAGES_JUGG_DEF_JSON,
        init_ckpt=init_ck,
        expand_from_flat=True,
        reset_critic_farm_residuals=False,
        updates=500,
        save_every=50,
        tail_start_upd=None,
        critic_warmup_updates=50,
        critic_lr="6e-4",
        lr="6.5e-5",
        lr_end="1.8e-5",
        ent_coef="0.0020",
        ent_coef_end="0.0004",
        sub_ent_mult="0.25",
        type_explore_eps=None,
        type_explore_anneal_start=0,
        type_explore_anneal_end=0,
        kl_anchor_ckpt=init_ck,
        kl_coef="0.012",
        kl_anneal_end=120,
        kl_max_round=14,
        kl_nonwait_mult=4.0,
        kl_ptr_coef=0.0,
        kl_farm_p1_bonus=0.0,
        kl_farm_conv_steer=0.0,
        kl_dead_ll_only=False,
        kl_subbrf_p2_beta=0.0,
        kl_subbrf_p2_hold_frac=0.60,
        seed=11303,
        m5d_seed_offset=400,
        expect_wait1_split=True,
    )


# =============================================================================
# Exploiter Trainer & Mixture Eval Helpers (100% UNRESTRICTED + decoupled_v1)
# =============================================================================

def _train_s11_exploiter(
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
    ckpt_audit = _assert_canonical_s11_ckpt(latest_pt, label=ename, require_decoupled=True)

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


def _evaluate_pillar1_s11_main(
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


# =============================================================================
# Step 11.4 — Wave-A 19 -> 22 Exact Core LP + Dual-Def R1.5 Portfolio + R1.5 Mini-Exploiters
# =============================================================================

def run_step_11_4_wave_a_lp_and_r15(sim_hash: str) -> Dict[str, Any]:
    tag = "step_11_4_wave_a_22x22_r15"
    if _is_done(tag):
        _log("[Step 11.4 Wave-A 22x22 & R1.5] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 11.4: Wave-A 19->22 Exact Core LP + Dual-Def R1.5 Portfolio + 2x300u Mini-Exploiters ===")
    t0 = time.perf_counter()
    s111 = _read_json(_done_path("step_11_1_farm_s11_flagship"))
    s112 = _read_json(_done_path("step_11_2_farm_s11_aggro_tempo"))
    s113 = _read_json(_done_path("step_11_3_offside_s11_jugg_defender"))
    pop_19, cache, _, _ = _ensure_league_core_19_and_cache(sim_hash)
    core_shas = {m["name"]: m["sha256"] for m in pop_19}

    wave_a_items = [
        ("farm_s11_flagship", Path(s111["final_ckpt"]), Path(s111["full_json"]), s111["full_summary"]),
        ("farm_s11_aggro_tempo", Path(s112["final_ckpt"]), Path(s112["full_json"]), s112["full_summary"]),
        (DEFENDER_S11_NAME, Path(s113["final_ckpt"]), Path(s113["full_json"]), s113["full_summary"]),
    ]

    pop_22: List[Dict[str, Any]] = [dict(m) for m in pop_19]
    wave_a_fs: Dict[str, Dict[str, Any]] = {}
    for nm, ck, fj, fs in wave_a_items:
        ck_sha = sha256_file(ck)
        _import_core_m4_from_full_eval(ck_sha, fj, core_shas, cache, sim_hash)
        pop_22.append({"name": nm, "role": "main", "path": str(ck.resolve()), "sha256": ck_sha})
        wave_a_fs[nm] = fs

    n_eval = _eval_missing_h2h_pairs_gpu(pop_22, cache, sim_hash, tag_prefix="wave_a_22x22", seed_base=1130000)

    merged_fs = {**_load_prior_full_summaries(), **wave_a_fs}
    lp22 = _solve_and_export_lp(
        pop_22, cache, sim_hash, merged_fs, LOG_ROOT / "payoff_22x22_lp.json", "offside_farm_s11_22x22_lp"
    )

    shas_22 = [str(m["sha256"]) for m in pop_22]
    names_22 = [str(m["name"]) for m in pop_22]
    M_22, _, _ = cache.build_matrix(shas_22, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    # Log exact pairwise correlation r(offside_s10_defender, offside_s11_jugg_defender) & anti-exploiter WR
    i_d10 = names_22.index(DEFENDER_S10_NAME)
    i_d11 = names_22.index(DEFENDER_S11_NAME)
    r_def_19 = round(_pearson_r(M_22[i_d10, :19], M_22[i_d11, :19]), 4)
    r_def_22 = round(_pearson_r(M_22[i_d10, :], M_22[i_d11, :]), 4)
    jugg_def_key_opps = (
        "exp_farm10_cross", "exp_farm10_self", "exp_farm9_cross",
        "exp_farm9_self", "exp_farm8_cross", "exp_farm7_cross",
        DEFENDER_S10_NAME, "r17_s1_gen", "farm_s11_flagship", "farm_s11_aggro_tempo",
    )
    jugg_def_h2h = _read_cached_h2h_summary(sha256_file(Path(s113["final_ckpt"])), pop_22, jugg_def_key_opps, cache, sim_hash)
    _log(
        f"[DUAL-DEF ORTHOGONALITY] r({DEFENDER_S10_NAME}, {DEFENDER_S11_NAME}) = {r_def_19:+.4f} (19-base) / {r_def_22:+.4f} (22-full) | "
        + ", ".join(f"vs {k}={v['wr_pct']:.2f}%({v['wdl']})" for k, v in jugg_def_h2h.items() if k.startswith("exp_"))
    )

    # Check Wave-A Pillar-1 status for Tier-A slot preference
    p1_flag = _evaluate_pillar1_s11_main(
        "farm_s11_flagship", s111["full_summary"], s111["m5d_summary"], float(s111["tail_max20_drift_pct"])
    )
    p1_aggro = _evaluate_pillar1_s11_main(
        "farm_s11_aggro_tempo", s112["full_summary"], s112["m5d_summary"], float(s112["tail_max20_drift_pct"])
    )
    p1_pass_names = [r["name"] for r in (p1_flag, p1_aggro) if r["pillar1_pass"]]

    # Build R1.5 Dual-Def Portfolio (75% Farm / 25% Dual Canonical NativeDef: 12.5% + 12.5%)
    # Prefer including both farm_s11_flagship and farm_s11_aggro_tempo if aggro passes Tier-B; otherwise use Two-Tier Selector cleanly.
    r15_force = ["farm_s11_flagship"]
    if "farm_s11_aggro_tempo" in _get_canonical_tier_pools(M_22, pop_22, merged_fs, p1_pass_names)["tier_b_names"]:
        r15_force.append("farm_s11_aggro_tempo")

    try:
        r15_port_res = _solve_s11_two_tier_deploy_portfolio(
            M_22, pop_22, merged_fs,
            pillar1_pass_names=p1_pass_names,
            farm_floor=0.75, farm_ceil=0.75,
            tier_a_floor=0.20, tier_a_ceil=0.30,
            tier_b_floor=0.45, tier_b_ceil=0.55,
            def_each_lo=0.125, def_each_hi=0.125,
            def_total_lo=0.25, def_total_hi=0.25,
            max_w_cap=0.35, min_w_floor=0.10, min_eff_sup=3.80,
            force_include_names=r15_force,
        )
    except RuntimeError as exc:
        _log(f"[R1.5 WARN] Forced R1.5 dual-def spec failed ({exc}); relaxing force_include to Two-Tier Selector.")
        r15_port_res = _solve_s11_two_tier_deploy_portfolio(
            M_22, pop_22, merged_fs,
            pillar1_pass_names=p1_pass_names,
            farm_floor=0.75, farm_ceil=0.80,
            def_each_lo=0.10, def_each_hi=0.15,
            def_total_lo=0.20, def_total_hi=0.25,
            max_w_cap=0.35, min_w_floor=0.10, min_eff_sup=3.80,
        )

    r15_w = dict(r15_port_res["active_weights_by_name"])
    r15_ortho = r15_port_res["orthogonality_19base"]
    r15_port_json = LOG_ROOT / "r15_deploy_portfolio_s11.json"
    r15_targets, r15_w_map = _export_portfolio_payoff_json(
        pop_22, r15_w, cache, sim_hash, M6_R15_LEAGUE_DIR, r15_port_json,
        "offside_farm_s11_r15_deploy_portfolio",
        extra_meta={
            "portfolio_type": r15_port_res["portfolio_type"],
            "solver": "s11_two_tier_dualdef_r15_minimax_lp",
            "eff_support": r15_port_res["eff_support"],
            "core_22x22_worst_attacker": r15_port_res["worst_attacker_name"],
            "core_22x22_worst_wr_pct": r15_port_res["minimax_attacker_wr_pct"],
            "orthogonality_19base": r15_ortho,
        },
    )
    _log(
        f"[R1.5 Dual-Def Portfolio] N={len(r15_targets)} | eff_sup={r15_port_res['eff_support']:.3f} | "
        f"22x22 worst={r15_port_res['worst_attacker_name']} ({r15_port_res['minimax_attacker_wr_pct']:.2f}%) | "
        f"mean_r={r15_ortho['mean_r']:+.3f} max_r={r15_ortho['max_r']:+.3f} | "
        + ", ".join(f"{k}={100.0 * v:.1f}%" for k, v in r15_w_map.items())
    )

    expect_split = _has_wait1_false_ckpt(r15_targets)
    assert not expect_split, "All R1.5 canonical deploy targets MUST have wait1_only=True!"
    exp_specs = [
        {"name": "exp_farm11a_self",  "init_ckpt": str((FLAGSHIP_SAVE_DIR / "ckpt_u750.pt").resolve()), "init_from": "farm_s11_flagship", "seed": 11411},
        {"name": "exp_farm11a_cross", "init_ckpt": str((JUGG_DEF_SAVE_DIR / "ckpt_u500.pt").resolve()), "init_from": DEFENDER_S11_NAME, "seed": 11412},
    ]
    exp_info: Dict[str, Any] = {}
    for es in exp_specs:
        exp_info[es["name"]] = _train_s11_exploiter(
            ename=es["name"],
            init_ckpt=es["init_ckpt"],
            init_from=es["init_from"],
            league_dir=M6_R15_LEAGUE_DIR,
            port_json=r15_port_json,
            updates=300,
            seed=es["seed"],
            e_tag=f"r15_train_{es['name']}",
            expect_wait1_split=False,
        )

    diag_pop = list(r15_targets) + [
        {
            "name": es["name"], "role": "exploiter",
            "path": str((CKPT_ROOT / es["name"] / "latest.pt").resolve()),
            "sha256": sha256_file(CKPT_ROOT / es["name"] / "latest.pt"),
        }
        for es in exp_specs
    ]
    _eval_missing_h2h_pairs_gpu(diag_pop, cache, sim_hash, tag_prefix="r15_mini_vs_r15port", seed_base=1135000)

    mix_diag: Dict[str, Any] = {}
    for es in exp_specs:
        ename = es["name"]
        mix_diag[ename] = _eval_exploiter_mixture(
            ename, CKPT_ROOT / ename / "latest.pt", r15_targets, r15_w_map, cache, sim_hash, boot_seed=113599,
        )

    key_opps = (
        "exp_farm10_cross", "exp_farm10_self", "exp_farm9_self", "exp_farm9_cross",
        "exp_farm8_self", "exp_farm8_cross", "exp_farm7_self", "exp_farm7_cross",
        "farm_s10_flagship", "farm_s10_aggro_punisher", "farm_s10_wB", DEFENDER_S10_NAME,
        "farm_s8_wB", "farm_s8_flagship", "farm_s8_jugg_tempo", "farm_s7_wB",
        "r17_s1_gen", "r16_s6_counter_b",
        "farm_s11_flagship", "farm_s11_aggro_tempo", DEFENDER_S11_NAME,
    )
    wave_a_h2h_cached = {
        nm: _read_cached_h2h_summary(sha256_file(ck), pop_22, key_opps, cache, sim_hash)
        for nm, ck, _, _ in wave_a_items
    }

    dt = time.perf_counter() - t0
    info = {
        "sim_hash": sim_hash,
        "pop_22": pop_22,
        "h2h_pairs_evaluated": n_eval,
        "lp_22x22": lp22,
        "dual_def_corr_19base": r_def_19,
        "dual_def_corr_22full": r_def_22,
        "jugg_def_h2h_400g": jugg_def_h2h,
        "wave_a_h2h_cached_400g": wave_a_h2h_cached,
        "wave_a_pillar1_checks": {"farm_s11_flagship": p1_flag, "farm_s11_aggro_tempo": p1_aggro},
        "r15_portfolio_res": r15_port_res,
        "r15_portfolio_json": str(r15_port_json),
        "r15_weights": r15_w_map,
        "r15_eff_support": r15_port_res["eff_support"],
        "r15_core_22x22_worst_attacker": r15_port_res["worst_attacker_name"],
        "r15_core_22x22_worst_wr_pct": r15_port_res["minimax_attacker_wr_pct"],
        "r15_orthogonality_19base": r15_ortho,
        "exp_train_info": exp_info,
        "mini_mix_vs_r15_portfolio": mix_diag,
        "elapsed_s": round(dt, 1),
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 11.5 — Adaptive Wave-B Closer (farm_s11_wB, 700u) + 23x23 LP
# =============================================================================

def run_step_11_5_wave_b_23x23(sim_hash: str) -> Dict[str, Any]:
    tag = "step_11_5_wave_b_23x23"
    if _is_done(tag):
        _log("[Step 11.5 Wave-B & 23x23] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    t0 = time.perf_counter()
    s111 = _read_json(_done_path("step_11_1_farm_s11_flagship"))
    s112 = _read_json(_done_path("step_11_2_farm_s11_aggro_tempo"))
    s113 = _read_json(_done_path("step_11_3_offside_s11_jugg_defender"))
    s114 = _read_json(_done_path("step_11_4_wave_a_22x22_r15"))

    pop_22: List[Dict[str, Any]] = list(s114["pop_22"])
    mix_r15 = s114["mini_mix_vs_r15_portfolio"]
    max_r15_wr = max(float(v["mixture_wr_pct"]) for v in mix_r15.values())
    flag_p1 = s114["wave_a_pillar1_checks"]["farm_s11_flagship"]

    # Adaptive 3+1 Fast-Path check
    fast_path_skip = bool(flag_p1["pillar1_pass"]) and (max_r15_wr <= 68.0)
    if fast_path_skip:
        _log(
            f"=== STEP 11.5 ADAPTIVE 3+1 FAST-PATH TRIGGERED! ===\n"
            f"  farm_s11_flagship ALREADY passed Pillar 1 (T1={flag_p1['tier1_passed']}/20) AND "
            f"R1.5 max exploiter WR = {max_r15_wr:.2f}% <= 68.0% -> skipping Wave-B straight to Step 11.6 (22->24)!"
        )
        s11_full_summaries = {
            "farm_s11_flagship": s111["full_summary"],
            "farm_s11_aggro_tempo": s112["full_summary"],
            DEFENDER_S11_NAME: s113["full_summary"],
        }
        info = {
            "sim_hash": sim_hash,
            "skipped_fast_path": True,
            "fast_path_reason": f"flagship_pillar1_pass=True & max_r15_wr={max_r15_wr:.2f}%<=68.0%",
            "pop_pre_m6": pop_22,
            "s11_full_summaries": s11_full_summaries,
            "lp_pre_m6": s114["lp_22x22"],
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        _mark_done(tag, info)
        return info

    _log(
        f"=== STEP 11.5: Wave-B Closer farm_s11_wB (700u = 200u warmup/anchor + 500u pure-RL tail) + 23x23 LP ===\n"
        f"  (Adaptive Fast-Path NOT taken: flagship_pillar1_pass={flag_p1['pillar1_pass']}, max_r15_wr={max_r15_wr:.2f}%)"
    )
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    prior_fs = _load_prior_full_summaries()

    # Init: best Wave-A vetted farmer (farm_s11_aggro_tempo or farm_s11_flagship) by combined M4 + R1.5 survival
    cand_rows: List[Tuple[float, str, Path, Dict[str, float]]] = []
    for cnm, s_data in (("farm_s11_aggro_tempo", s112), ("farm_s11_flagship", s111)):
        fs = s_data["full_summary"]
        m4_wr = float(fs["m4_mean_wr"])
        r15_surv = 100.0 - max(
            float(mix_r15["exp_farm11a_self"]["per_member"].get(cnm, {}).get("wr_pct", 50.0)),
            float(mix_r15["exp_farm11a_cross"]["per_member"].get(cnm, {}).get("wr_pct", 50.0)),
        )
        t1_bonus = 8.0 if int(fs["tier1_passed"]) >= 17 else 0.0
        combined = m4_wr + r15_surv + t1_bonus
        cand_rows.append((
            combined, cnm, Path(s_data["final_ckpt"]),
            {"tier1": int(fs["tier1_passed"]), "m4": round(m4_wr, 2), "r15_surv": round(r15_surv, 2), "score": round(combined, 2)},
        ))
    _, wb_init_name, wb_init_ckpt, wb_init_stats = max(cand_rows, key=lambda x: x[0])
    _log(f"[Wave-B Init Selection] Selected {wb_init_name} ({wb_init_stats}) over {[(r[1], r[3]) for r in cand_rows]}")

    # Build league_core_24 = 22 core + exp_farm11a_self + exp_farm11a_cross
    members_24_spec = [{"name": m["name"], "role": m["role"], "src": m["path"]} for m in pop_22] + [
        {"name": "exp_farm11a_self",  "role": "exploiter", "src": str((CKPT_ROOT / "exp_farm11a_self" / "latest.pt").resolve())},
        {"name": "exp_farm11a_cross", "role": "exploiter", "src": str((CKPT_ROOT / "exp_farm11a_cross" / "latest.pt").resolve())},
    ]
    pop_24 = _populate_league(members_24_spec, LEAGUE_CORE_24_DIR, clean=True)
    names_24 = [m["name"] for m in pop_24]

    # Explicit sum = 0.95 (10 agents), remaining 14 core agents = 0.05 uniform
    w24 = _build_exact_weights(
        names_24,
        {
            "exp_farm11a_self": 0.225,
            "exp_farm11a_cross": 0.225,
            "exp_farm10_cross": 0.12,
            "exp_farm9_self": 0.10,
            "exp_farm10_self": 0.08,
            "exp_farm7_self": 0.06,
            "farm_s11_flagship": 0.04,
            "farm_s11_aggro_tempo": 0.04,
            DEFENDER_S11_NAME: 0.03,
            DEFENDER_S10_NAME: 0.03,
        },
    )
    M_24 = np.full((24, 24), 0.5, dtype=np.float64)
    meta_json = _export_train_meta(
        pop_24, M_24, {}, w24,
        LOG_ROOT / "meta_s11_wB.json",
        "offside_farm_s11_wB_train_meta",
        sim_hash,
    )

    wb_res = _run_s11_agent(
        sim_hash=sim_hash,
        run_name="farm_s11_wB",
        tag="step_11_5_farm_s11_wB_train",
        save_dir=WB_SAVE_DIR,
        league_dir=LEAGUE_CORE_24_DIR,
        meta_json=meta_json,
        fork_stages_json=FORK_STAGES_WB_JSON,
        init_ckpt=wb_init_ckpt,
        expand_from_flat=False,
        reset_critic_farm_residuals=True,
        updates=700,
        save_every=50,
        tail_start_upd=200,
        critic_warmup_updates=40,
        critic_lr="4e-4",
        lr="5.5e-5",
        lr_end="1.8e-5",
        ent_coef="0.0020",
        ent_coef_end="0.0003",
        sub_ent_mult="0.25",
        type_explore_eps="0.004",
        type_explore_anneal_start=40,
        type_explore_anneal_end=150,
        kl_anchor_ckpt=FLAGSHIP_SAVE_DIR / "ckpt_u750.pt",
        kl_coef="0.015",
        kl_anneal_end=200,
        kl_max_round=16,
        kl_nonwait_mult=4.0,
        kl_ptr_coef=1.0,
        kl_farm_p1_bonus=2.0,
        kl_farm_conv_steer=0.8,
        kl_dead_ll_only=True,
        kl_subbrf_p2_beta=0.05,
        kl_subbrf_p2_hold_frac=0.45,
        seed=11505,
        m5d_seed_offset=600,
        expect_wait1_split=True,
    )

    wb_ckpt = Path(wb_res["final_ckpt"])
    wb_sha = sha256_file(wb_ckpt)
    core_shas = {m["name"]: m["sha256"] for m in pop_22[:19]}
    _import_core_m4_from_full_eval(wb_sha, Path(wb_res["full_json"]), core_shas, cache, sim_hash)

    pop_23: List[Dict[str, Any]] = [dict(m) for m in pop_22]
    pop_23.append({"name": "farm_s11_wB", "role": "main", "path": str(wb_ckpt.resolve()), "sha256": wb_sha})
    n_eval = _eval_missing_h2h_pairs_gpu(pop_23, cache, sim_hash, tag_prefix="wave_b_23x23", seed_base=1140000)

    s11_full_summaries = {
        "farm_s11_flagship": s111["full_summary"],
        "farm_s11_aggro_tempo": s112["full_summary"],
        DEFENDER_S11_NAME: s113["full_summary"],
        "farm_s11_wB": wb_res["full_summary"],
    }
    merged_fs = {**prior_fs, **s11_full_summaries}
    lp23 = _solve_and_export_lp(
        pop_23, cache, sim_hash, merged_fs, LOG_ROOT / "payoff_23x23_lp.json", "offside_farm_s11_23x23_lp"
    )

    key_opps = (
        "exp_farm10_cross", "exp_farm10_self", "exp_farm9_self", "exp_farm9_cross",
        "exp_farm8_self", "exp_farm8_cross", "exp_farm7_self", "exp_farm7_cross",
        "farm_s10_flagship", "farm_s10_aggro_punisher", "farm_s10_wB", DEFENDER_S10_NAME,
        "farm_s8_wB", "farm_s8_flagship", "farm_s8_jugg_tempo", "farm_s7_wB",
        "r17_s1_gen", "r16_s6_counter_b",
        "farm_s11_flagship", "farm_s11_aggro_tempo", DEFENDER_S11_NAME,
    )
    wb_h2h_cached = _read_cached_h2h_summary(wb_sha, pop_23, key_opps, cache, sim_hash)

    dt = time.perf_counter() - t0
    info = {
        "sim_hash": sim_hash,
        "skipped_fast_path": False,
        "wb_init_name": wb_init_name,
        "wb_init_stats": wb_init_stats,
        "wb_train": wb_res,
        "pop_pre_m6": pop_23,
        "h2h_pairs_evaluated": n_eval,
        "s11_full_summaries": s11_full_summaries,
        "wb_h2h_cached_400g": wb_h2h_cached,
        "lp_pre_m6": lp23,
        "elapsed_s": round(dt, 1),
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 11.6 — Upgraded Post-Training Critic dV Check + Final Dual-Def Portfolio
#             + Final 85.2M (2x650u) M6 + Exact Core LP + Honest Verdict & Bundle
# =============================================================================

@torch.no_grad()
def _run_post_train_critic_dv_check(sim_hash: str, include_wb: bool) -> Dict[str, Any]:
    out_json = LOG_ROOT / "post_train_critic_dv.json"
    done_tag = "step_11_6_post_train_critic_dv"
    if _is_done(done_tag) and out_json.is_file():
        _log("[Critic dV] Already completed; loading cached report.")
        return _read_json(out_json)

    _log("=== Upgraded Post-Training Counterfactual Critic dV Probe (dV_net / dV_gross / dV_cash_only + R20-R26 BRF) ===")
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    flat_ck = S8_CKPT_ROOT / "farm_s8_flagship" / "ckpt_u750.pt"
    s10_flag_ck = S10_CKPT_ROOT / "farm_s10_flagship" / "ckpt_u750.pt"
    s11_flag_ck = FLAGSHIP_SAVE_DIR / "ckpt_u750.pt"
    s11_aggro_ck = AGGRO_SAVE_DIR / "ckpt_u750.pt"

    flat_m, _ = load_v5_model(str(flat_ck), device, expected_sim_hash=sim_hash, allow_hash_mismatch=False)
    s10_flag_m, _ = load_v5_model(str(s10_flag_ck), device, expected_sim_hash=sim_hash, allow_hash_mismatch=False)
    s11_flag_m, _ = load_v5_model(str(s11_flag_ck), device, expected_sim_hash=sim_hash, allow_hash_mismatch=False)
    s11_aggro_m, _ = load_v5_model(str(s11_aggro_ck), device, expected_sim_hash=sim_hash, allow_hash_mismatch=False)
    for m in (flat_m, s10_flag_m, s11_flag_m, s11_aggro_m):
        m.eval()

    critic_map: Dict[str, Any] = {
        "flat_s8": flat_m,
        "farm_s10_flagship_u750": s10_flag_m,
        "dec_u100": s11_flag_m,
        "farm_s11_aggro_tempo_u750": s11_aggro_m,
    }
    if include_wb and (WB_SAVE_DIR / "ckpt_u700.pt").is_file():
        s11_wb_m, _ = load_v5_model(
            str(WB_SAVE_DIR / "ckpt_u700.pt"), device, expected_sim_hash=sim_hash, allow_hash_mismatch=False
        )
        s11_wb_m.eval()
        critic_map["farm_s11_wB_u700"] = s11_wb_m

    harvested = harvest_real_offside_states(flat_m, critic_map, target_n=400, device=device, seed=20261111)
    lategame_harvested = harvest_lategame_brf_states(
        str(REPO_ROOT / FORK_ARCHIVE_V5_EVAL),
        min_round=20,
        max_round=26,
        device=device,
        expected_sim_hash=sim_hash,
    )
    dv_res = run_gate4_counterfactual_dv_probe(
        critic_map,
        harvested,
        device=device,
        n_boot=5000,
        lategame_harvested=lategame_harvested,
        lategame_archive=str(REPO_ROOT / FORK_ARCHIVE_V5_EVAL),
        lategame_min_round=20,
        lategame_max_round=26,
    )

    models_out = dict(dv_res["models"])
    models_out["farm_s11_flagship_u750"] = models_out.pop("dec_u100")

    fl_r = models_out["farm_s11_flagship_u750"]
    strict_checks = {
        "dv_00_01_net_lt_0": float(fl_r["farm_00_to_01"]["mean"]) < 0.0,
        "dv_10_11_net_lt_0": float(fl_r["farm_10_to_11"]["mean"]) < 0.0,
        "dv_00_10_gross_gt_0": float(fl_r["farm_00_to_10"]["dV_gross"]["mean"]) > 0.0,
        "dv_10_20_gross_gt_0": float(fl_r["farm_10_to_20"]["dV_gross"]["mean"]) > 0.0,
        "dv_20_30_gross_gt_0": float(fl_r["farm_20_to_30"]["dV_gross"]["mean"]) > 0.0,
        "dv_bank_gross_gt_0": float(fl_r["farm_02_to_03_bank"]["dV_gross"]["mean"]) > 0.0,
        "dv_bia_gross_gt_0": float(fl_r["farm_03_to_04_bia"]["dV_gross"]["mean"]) > 0.0,
        "dv_brf_40_42_lg_gross_gt_0": float(fl_r["brf_40_to_42_lategame"]["dV_gross"]["mean"]) > 0.0,
        "dv_brf_41_42_lg_gross_gt_0": float(fl_r["brf_41_to_42_lategame"]["dV_gross"]["mean"]) > 0.0,
        "dv_trip_dart_gross_gt_0": float(fl_r["dart_02_to_03_trip"]["dV_gross"]["mean"]) > 0.0,
    }

    dt = time.perf_counter() - t0
    payload = {
        "timestamp_utc": _utc_now(),
        "sim_hash": sim_hash,
        "n_states": int(dv_res["n_states"]),
        "lategame_brf_meta": dv_res.get("lategame_brf_meta"),
        "models": models_out,
        "gate4_compat_checks": dv_res["checks"],
        "strict_sign_checks_flagship_u750": strict_checks,
        "all_strict_signs_hold": all(strict_checks.values()),
        "elapsed_s": round(dt, 1),
    }
    _write_json_atomic(out_json, payload)
    _mark_done(done_tag, payload)

    _log(
        f"[POST-750u UPGRADED CRITIC dV] n_states={payload['n_states']} "
        f"lg_meta={payload['lategame_brf_meta']} ({dt:.1f}s) | strict_checks={strict_checks}"
    )
    for pname in models_out["farm_s11_flagship_u750"].keys():
        f10 = models_out["farm_s10_flagship_u750"][pname]
        f11 = models_out["farm_s11_flagship_u750"][pname]
        _log(
            f"  dV[{pname:22s}]: s10_net={f10['mean']:+.5f}/gross={f10['dV_gross']['mean']:+.5f} | "
            f"s11_flag net={f11['mean']:+.5f}({f11['pct_pos']:5.1f}%>0) "
            f"gross={f11['dV_gross']['mean']:+.5f}({f11['dV_gross']['pct_pos']:5.1f}%>0) "
            f"cash={f11['dV_cash_only']['mean']:+.5f}"
        )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def run_step_11_6_final_m6_and_verdict(sim_hash: str) -> Dict[str, Any]:
    tag = "step_11_6_final_m6"
    if _is_done(tag):
        _log("[Step 11.6 Final M6] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 11.6: Final Canonical Dual-Def Portfolio + Final 85.2M (2x650u) M6 + Exact Core LP + Critic dV + Verdict ===")
    t0 = time.perf_counter()
    s111 = _read_json(_done_path("step_11_1_farm_s11_flagship"))
    s112 = _read_json(_done_path("step_11_2_farm_s11_aggro_tempo"))
    s115 = _read_json(_done_path("step_11_5_wave_b_23x23"))

    skipped_wb = bool(s115.get("skipped_fast_path", False))
    pop_pre: List[Dict[str, Any]] = list(s115["pop_pre_m6"])
    n_pre = len(pop_pre)
    n_post = n_pre + 2
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    shas_pre = [str(m["sha256"]) for m in pop_pre]
    M_pre, _, _ = cache.build_matrix(shas_pre, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    merged_fs = {**_load_prior_full_summaries(), **s115["s11_full_summaries"]}

    # Pillar-1 evaluation across Stage-11 unrestricted Farming mains
    p1_checks: Dict[str, Any] = {
        "farm_s11_flagship": _evaluate_pillar1_s11_main(
            "farm_s11_flagship", s111["full_summary"], s111["m5d_summary"], float(s111["tail_max20_drift_pct"])
        ),
        "farm_s11_aggro_tempo": _evaluate_pillar1_s11_main(
            "farm_s11_aggro_tempo", s112["full_summary"], s112["m5d_summary"], float(s112["tail_max20_drift_pct"])
        ),
    }
    if not skipped_wb:
        p1_checks["farm_s11_wB"] = _evaluate_pillar1_s11_main(
            "farm_s11_wB",
            s115["wb_train"]["full_summary"],
            s115["wb_train"]["m5d_summary"],
            float(s115["wb_train"]["tail_max20_drift_pct"]),
        )
    p1_pass_names = [nm for nm, v in p1_checks.items() if v["pillar1_pass"]]

    # Two-Tier Archetype-Aware Canonical Dual-Def Deploy Portfolio Selector
    port_res = _solve_s11_two_tier_deploy_portfolio(
        M_pre, pop_pre, merged_fs,
        pillar1_pass_names=p1_pass_names,
        farm_floor=0.75, farm_ceil=0.80,
        tier_a_floor=0.20, tier_a_ceil=0.30,
        tier_b_floor=0.45, tier_b_ceil=0.55,
        passive_flagship_ceil=0.30,
        def_each_lo=0.10, def_each_hi=0.15,
        def_total_lo=0.20, def_total_hi=0.25,
        max_w_cap=0.35, min_w_floor=0.10, min_eff_sup=3.80,
        max_pair_r_cap=0.80,
        require_s11_farm=True,
    )
    final_port_json = LOG_ROOT / "final_deploy_portfolio_s11.json"
    final_targets, port_w_map = _export_portfolio_payoff_json(
        pop_pre, port_res["active_weights_by_name"], cache, sim_hash, M6_FINAL_LEAGUE_DIR, final_port_json,
        "offside_farm_s11_final_deploy_portfolio",
        extra_meta={
            "portfolio_type": port_res["portfolio_type"],
            "solver": "s11_two_tier_dualdef_canonical_minimax_lp",
            "selection_regime": port_res["selection_regime"],
            "tier_pools": port_res["tier_pools"],
            "eff_support": port_res["eff_support"],
            "max_weight": port_res["max_weight"],
            "min_weight": port_res["min_weight"],
            "farm_share_pct": port_res["farm_share_pct"],
            "defender_share_pct": port_res["defender_share_pct"],
            "passive_flagship_share_pct": port_res["passive_flagship_share_pct"],
            "s11_share_pct": port_res["s11_share_pct"],
            "core_pre_m6_minimax_wr_pct": port_res["minimax_attacker_wr_pct"],
            "core_pre_m6_worst_attacker": port_res["worst_attacker_name"],
            "unconstrained_canonical_deploy_lp_pct": port_res["unconstrained_canonical_deploy_lp_pct"],
            "orthogonality_19base": port_res["orthogonality_19base"],
        },
    )
    ortho = port_res["orthogonality_19base"]
    _log(
        f"[FINAL CANONICAL DUAL-DEF DEPLOY PORTFOLIO (PRE-M6, {n_pre}x{n_pre})] N={len(final_targets)} | "
        f"FarmShare={port_res['farm_share_pct']:.2f}% (PassiveFlag={port_res['passive_flagship_share_pct']:.2f}%<=30%) | "
        f"DualDef={port_res['defender_share_pct']:.2f}% | S11={port_res['s11_share_pct']:.2f}% | "
        f"eff_sup={port_res['eff_support']:.3f} (>=3.80) | max_w={100.0 * port_res['max_weight']:.2f}% (<=35%) | "
        f"{n_pre}x{n_pre} Deploy Core LP={port_res['minimax_attacker_wr_pct']:.2f}% (worst={port_res['worst_attacker_name']}) | "
        f"mean_r={ortho['mean_r']:+.3f} (min={ortho['min_r']:+.3f}, max={ortho['max_r']:+.3f})\n"
        f"  Members (100% canonical sim_hash=1978f5d7, wait1_only=True, forbid_subbrf_farm_p2=False): "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in port_w_map.items())
    )

    # Final Dual-Basin M6 Inits:
    # - exp_farm11_self: highest-weight Stage-11 decoupled_v1 Farming main in Final Deploy Portfolio
    # - exp_farm11_cross: offside_s11_jugg_defender (or whichever canonical defender has higher portfolio weight; if tied, offside_s11_jugg_defender)
    s11_farm_in_port = [nm for nm in port_w_map if nm.startswith("farm_s11_")]
    if not s11_farm_in_port:
        raise RuntimeError(f"No Stage-11 decoupled_v1 farmer in final deploy portfolio: {port_w_map}")
    self_init_name = max(s11_farm_in_port, key=lambda nm: port_w_map[nm])
    self_init_path = next(str(m["path"]) for m in pop_pre if str(m["name"]) == self_init_name)

    w_d10 = float(port_w_map.get(DEFENDER_S10_NAME, 0.0))
    w_d11 = float(port_w_map.get(DEFENDER_S11_NAME, 0.0))
    if w_d10 > w_d11 + 1e-6:
        cross_init_name = DEFENDER_S10_NAME
    else:
        cross_init_name = DEFENDER_S11_NAME
    cross_init_path = next(str(m["path"]) for m in pop_pre if str(m["name"]) == cross_init_name)
    _log(
        f"[FINAL M6 INITS] exp_farm11_self <- {self_init_name} ({100.0 * port_w_map[self_init_name]:.2f}%, decoupled_v1) | "
        f"exp_farm11_cross <- {cross_init_name} ({100.0 * port_w_map.get(cross_init_name, 0.0):.2f}%, decoupled_v1)"
    )

    expect_split = _has_wait1_false_ckpt(final_targets)
    assert not expect_split, "All final canonical deploy targets MUST have wait1_only=True!"

    exp_specs = [
        {"name": "exp_farm11_self",  "init_ckpt": self_init_path,  "init_from": self_init_name,  "seed": 11601},
        {"name": "exp_farm11_cross", "init_ckpt": cross_init_path, "init_from": cross_init_name, "seed": 11602},
    ]
    exp_train_info: Dict[str, Any] = {}
    for es in exp_specs:
        exp_train_info[es["name"]] = _train_s11_exploiter(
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

    pop_post: List[Dict[str, Any]] = [dict(m) for m in pop_pre]
    for es in exp_specs:
        ename = es["name"]
        e_pt = CKPT_ROOT / ename / "latest.pt"
        pop_post.append({
            "name": ename, "role": "exploiter",
            "path": str(e_pt.resolve()), "sha256": sha256_file(e_pt),
        })

    n_eval = _eval_missing_h2h_pairs_gpu(
        pop_post, cache, sim_hash, tag_prefix=f"final_m6_{n_post}x{n_post}", seed_base=1150000
    )

    m6_mix_results: Dict[str, Any] = {}
    for es in exp_specs:
        ename = es["name"]
        m6_mix_results[ename] = _eval_exploiter_mixture(
            ename, CKPT_ROOT / ename / "latest.pt", final_targets, port_w_map, cache, sim_hash, boot_seed=115099,
        )

    lp_post = _solve_and_export_lp(
        pop_post, cache, sim_hash, merged_fs,
        LOG_ROOT / f"payoff_{n_post}x{n_post}_lp.json",
        f"offside_farm_s11_{n_post}x{n_post}_lp",
    )

    # Post-training upgraded counterfactual critic dV probe (dV_net / dV_gross / dV_cash_only + R20-R26 BRF)
    post_dv = _run_post_train_critic_dv_check(sim_hash, include_wb=(not skipped_wb))

    pillar1_pass = any(v["pillar1_pass"] for v in p1_checks.values())
    best_s11_name = max(
        p1_checks.keys(),
        key=lambda nm: (
            int(p1_checks[nm]["pillar1_pass"]),
            int(p1_checks[nm]["tier1_passed"]),
            float(p1_checks[nm]["m4_mean_wr"]),
        ),
    )

    # Pillar 2 evaluation
    max_m6_mix = max(float(v["mixture_wr_pct"]) for v in m6_mix_results.values())
    all_post_lp = float(lp_post["minimax_attacker_wr_pct"])
    deploy_post_lp = float(lp_post["canonical_deploy_75_80_lp"]["minimax_attacker_wr_pct"])
    all_healthy = all(bool(v["hygiene"]["healthy"]) for v in exp_train_info.values())
    any_early_stopped = any(bool(v["early_stop"]["early_stopped"]) for v in exp_train_info.values())
    full_650u_verified = not any_early_stopped

    if pillar1_pass and all_healthy and full_650u_verified and max_m6_mix <= 68.0:
        verdict_tier = "GOLD_UNCONDITIONAL_GRADUATION"
    elif pillar1_pass and all_healthy and full_650u_verified and max_m6_mix <= 75.0:
        verdict_tier = "GRADUATED_PRODUCTION_READY"
    elif (
        pillar1_pass and all_healthy and full_650u_verified
        and max_m6_mix <= 80.0 and all_post_lp <= 55.0 and deploy_post_lp <= 60.0
    ):
        verdict_tier = "CONDITIONAL_GRADUATION"
    else:
        verdict_tier = "NOT_GRADUATED"

    dt = time.perf_counter() - t0
    info = {
        "sim_hash": sim_hash,
        "skipped_wave_b": skipped_wb,
        "matrix_dim_pre_m6": n_pre,
        "matrix_dim_post_m6": n_post,
        "pop_post_m6": pop_post,
        "h2h_pairs_evaluated": n_eval,
        "final_deploy_portfolio_json": str(final_port_json),
        "final_deploy_portfolio": port_res,
        "final_deploy_weights": port_w_map,
        "final_deploy_orthogonality": ortho,
        "self_init_name": self_init_name,
        "cross_init_name": cross_init_name,
        "exp_train_info": exp_train_info,
        "m6_mixture_results": m6_mix_results,
        "lp_post_m6": lp_post,
        "post_train_critic_dv_summary": {
            "strict_sign_checks_flagship_u750": post_dv["strict_sign_checks_flagship_u750"],
            "all_strict_signs_hold": post_dv["all_strict_signs_hold"],
        },
        "pillar1_checks": p1_checks,
        "pillar1_pass": pillar1_pass,
        "best_s11_main": best_s11_name,
        "all_m6_healthy": all_healthy,
        "any_m6_early_stopped": any_early_stopped,
        "full_650u_verified": full_650u_verified,
        "max_m6_mix_wr_pct": max_m6_mix,
        "all_core_lp_wr_pct": all_post_lp,
        "deploy_core_lp_wr_pct": deploy_post_lp,
        "verdict_tier": verdict_tier,
        "elapsed_s": round(dt, 1),
    }
    _log(
        f"[STAGE-11 FINAL VERDICT] tier={verdict_tier} | Pillar1={pillar1_pass} (best={best_s11_name} "
        f"T1={p1_checks[best_s11_name]['tier1_passed']}/20) | M6_healthy={all_healthy} full650u={full_650u_verified} | "
        f"MaxM6={max_m6_mix:.2f}% | All{n_post}_LP={all_post_lp:.2f}% | Deploy{n_post}_LP={deploy_post_lp:.2f}% | "
        f"Post750u_dV_all_strict={post_dv['all_strict_signs_hold']}"
    )
    _mark_done(tag, info)
    return info


def run_step_11_6_bundle(sim_hash: str) -> Dict[str, Any]:
    tag = "step_11_6_deploy_bundle"
    m6_done = _read_json(_done_path("step_11_6_final_m6"))
    verdict = str(m6_done["verdict_tier"])
    if verdict == "NOT_GRADUATED":
        _log("[Step 11.6 Bundle] Verdict is NOT_GRADUATED -> intentionally NOT emitting deploy_bundle_offside_farm.json.")
        info = {"emitted": False, "verdict_tier": verdict}
        _mark_done(tag, info)
        return info

    bundle_out = LOG_ROOT / "deploy_bundle_offside_farm.json"
    port_json = LOG_ROOT / "final_deploy_portfolio_s11.json"
    log_path = LOG_ROOT / "deploy_bundle_verify.log"
    _log(f"[Step 11.6 Bundle] Verdict={verdict} -> exporting & CPU-verifying {bundle_out} (--strict-sim-hash --verify-load-cpu)")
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
        "verification": b_data.get("verification"),
        "elapsed_s": round(dt, 1),
    }
    _log(f"[Step 11.6 Bundle DONE] strict_sim_hash=True | warnings={n_warn} | bundle={bundle_out}")
    if n_warn != 0:
        raise RuntimeError(f"Expected 0 warnings in deploy_bundle_offside_farm.json, got {n_warn}: {b_data.get('warnings')}")
    _mark_done(tag, info)
    return info


def run_step_11_6_prune_all() -> None:
    _prune_ckpt_dir(FLAGSHIP_SAVE_DIR, ("ckpt_u200.pt", "ckpt_u750.pt", "latest.pt"))
    _prune_ckpt_dir(AGGRO_SAVE_DIR, ("ckpt_u200.pt", "ckpt_u750.pt", "latest.pt"))
    _prune_ckpt_dir(JUGG_DEF_SAVE_DIR, ("ckpt_u500.pt", "latest.pt"))
    if WB_SAVE_DIR.is_dir():
        _prune_ckpt_dir(WB_SAVE_DIR, ("ckpt_u200.pt", "ckpt_u700.pt", "latest.pt"))
    for nm in ("exp_farm11a_self", "exp_farm11a_cross", "exp_farm11_self", "exp_farm11_cross"):
        if (CKPT_ROOT / nm).is_dir():
            _prune_ckpt_dir(CKPT_ROOT / nm, ("latest.pt",))


# =============================================================================
# CLI Entrypoint
# =============================================================================

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offside-Only Stage-11 Unrestricted Pure-RL Final Graduation GPU Campaign Orchestrator")
    p.add_argument(
        "--stage",
        choices=(
            "all", "11.0", "11.1", "11.2", "11.3",
            "11.4", "11.5", "11.6", "11.6_bundle", "prune",
        ),
        default="all",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()
    sim_hash = _verify_env()
    _log(f"[PREFLIGHT] sim_hash={sim_hash} (VERIFIED) | free={_free_gb_c():.2f} GB | stage={args.stage}")

    if args.stage in ("all", "11.0"):
        run_step_11_0(sim_hash)
    if args.stage in ("all", "11.1"):
        run_step_11_1_flagship(sim_hash)
    if args.stage in ("all", "11.2"):
        run_step_11_2_aggro_tempo(sim_hash)
    if args.stage in ("all", "11.3"):
        run_step_11_3_jugg_defender(sim_hash)
    if args.stage in ("all", "11.4"):
        run_step_11_4_wave_a_lp_and_r15(sim_hash)
    if args.stage in ("all", "11.5"):
        run_step_11_5_wave_b_23x23(sim_hash)
    if args.stage in ("all", "11.6"):
        run_step_11_6_final_m6_and_verdict(sim_hash)
    if args.stage in ("all", "11.6_bundle"):
        run_step_11_6_bundle(sim_hash)
    if args.stage in ("all", "prune"):
        run_step_11_6_prune_all()

    total_s = time.perf_counter() - t_start
    _log(f"[CAMPAIGN STAGE '{args.stage}' FINISHED] elapsed={total_s:.1f}s ({total_s/3600.0:.2f}h) | free={_free_gb_c():.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
