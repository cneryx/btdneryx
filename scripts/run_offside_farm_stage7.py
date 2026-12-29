"""
Offside-Only Stage-7 Final Graduation GPU Campaign Orchestrator (`scripts/run_offside_farm_stage7.py`).

100% Offside-Only (`data/maps/offside.toml`, `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`,
`--search-every 0`, `--wait1-only` with automatic `set_wait1_only_split(True, False)` when any
`wait1_only=False` opponent is in the league, `--disable-reserve`), fully resumable via
`.done_*.json` markers under `logs/offside_farm_s7/` and cached 400g mirrored Offside H2H payoffs.
Uses zero-byte NTFS hardlinks for all league directories and prunes intermediate checkpoints
strictly inside `checkpoints_offside_farm_s7/` (keeping `ckpt_u250.pt`, `ckpt_u750.pt`, and
`latest.pt` for Stage-7 mains, and `latest.pt` for Stage-7 exploiters).
"""

from __future__ import annotations

import argparse
import datetime as _dt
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
FORK_ARCHIVE_V7_ANTIRUSH_TRAIN = "data/fork_archives/offside_v2026_7_r12_14_antirush_train.btdbarch"

S6_CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s6"
S6_LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s6"
S6_PAYOFF_CACHE = S6_LOG_ROOT / "payoff_cache.json"
S6_PAYOFF_37X37_LP = S6_LOG_ROOT / "payoff_37x37_lp.json"
S6_DONE_WAVE_B = S6_LOG_ROOT / ".done_step_6_5_wave_b_35x35.json"
V4_SPARRING_S6_DIR = S6_CKPT_ROOT / "v4_sparring_pool_s6"

CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s7"
LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s7"
PAIR_EVAL_DIR = LOG_ROOT / "pair_evals"
M5D_EVAL_DIR = LOG_ROOT / "m5d_evals"
PROBE_H2H_DIR = LOG_ROOT / "probe_h2h"
PRE20_EVAL_DIR = LOG_ROOT / "pre20_p2_evals"
PAYOFF_CACHE_PATH = LOG_ROOT / "payoff_cache.json"

FORK_STAGES_FLAGSHIP_JSON = LOG_ROOT / "fork_stages_s7_flagship.json"
FORK_STAGES_FORTRESS_JSON = LOG_ROOT / "fork_stages_s7_fortress.json"
FORK_STAGES_WB_JSON = LOG_ROOT / "fork_stages_s7_wB.json"

LEAGUE_37_DIR = CKPT_ROOT / "league_37"
LEAGUE_38_DIR = CKPT_ROOT / "league_38"
LEAGUE_41_DIR = CKPT_ROOT / "league_41"
M6_R1_LEAGUE_DIR = CKPT_ROOT / "m6_r1_deploy_league"
M6_FINAL_LEAGUE_DIR = CKPT_ROOT / "m6_final_deploy_league"

FLAGSHIP_SAVE_DIR = CKPT_ROOT / "farm_s7_flagship"
FORTRESS_SAVE_DIR = CKPT_ROOT / "farm_s7_fortress"
WB_SAVE_DIR = CKPT_ROOT / "farm_s7_wB"

H2H_GAMES = 400
H2H_SEED_START = 110001
H2H_SEED_END = 110200
H2H_BATCH_SIZE = 256
H2H_FRAME_SKIP = 6
H2H_MAX_TICKS = 20000

BOT_MODE_DFA_REF = 26
BOT_MODE_GRANDMASTER = 21

WAIT1_SPLIT_LOG_MARKER = "[wait1_only] split=(p0=True, p1=False) active"
MANDATORY_ANCHOR_NAMES = ("r16_s6_counter_b", "r17_s1_gen")


# =============================================================================
# Core Utilities
# =============================================================================

def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    line = f"[{_utc_now()}][OffsideFarmS7] {msg}"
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


def _load_s6_full_summaries() -> Dict[str, Dict[str, Any]]:
    d = _read_json(S6_DONE_WAVE_B)
    return dict(d["full_summaries"])


def _get_vetted_farming_indices(
    pop: Sequence[Mapping[str, Any]],
    full_summaries: Mapping[str, Mapping[str, Any]],
) -> List[int]:
    """
    Stage-7 Hard Invariant #1: Vetted Farming Mains ONLY (`farm_s6_*` & `farm_s7_*` ONLY,
    satisfying `tier1_passed >= 16` AND `m4_mean_wr >= 80.0%` — NEVER obsolete `farm_s1..s5`!).
    """
    out: List[int] = []
    for i, m in enumerate(pop):
        nm = str(m["name"])
        if str(m["role"]) != "main":
            continue
        if not nm.startswith(("farm_s6_", "farm_s7_")):
            continue
        fs = full_summaries.get(nm)
        if fs is None:
            continue
        if int(fs["tier1_passed"]) >= 16 and float(fs["m4_mean_wr"]) >= 80.0:
            out.append(i)
    return out


def _load_baseline_37_specs() -> List[Dict[str, str]]:
    """Loads exact 37-agent roster (order, role, path) from Stage-6 `payoff_37x37_lp.json`."""
    d = _read_json(S6_PAYOFF_37X37_LP)
    meta = d["meta"]
    paths = meta["paths"]
    roles = meta["roles"]
    specs: List[Dict[str, str]] = []
    for nm, raw_p in paths.items():
        p = Path(str(raw_p))
        if not p.is_file():
            raise FileNotFoundError(f"Missing Stage-6 37x37 member checkpoint ({nm}): {p}")
        specs.append({
            "name": str(nm),
            "role": str(roles[nm]),
            "src": str(p.resolve()),
        })
    if len(specs) != 37:
        raise RuntimeError(f"Expected 37 members in {S6_PAYOFF_37X37_LP}, got {len(specs)}")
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
        REPO_ROOT / FORK_ARCHIVE_V7_ANTIRUSH_TRAIN,
        V4_SPARRING_S6_DIR,
        S6_PAYOFF_CACHE,
        S6_PAYOFF_37X37_LP,
        S6_DONE_WAVE_B,
        S6_CKPT_ROOT / "farm_s6_aggro_macro" / "ckpt_u750.pt",
        S6_CKPT_ROOT / "farm_s6_anti_rush" / "ckpt_u750.pt",
        S6_CKPT_ROOT / "farm_s6_wB" / "ckpt_u750.pt",
    ):
        if not req.exists():
            raise FileNotFoundError(f"Missing required asset: {req}")
    actual_v4 = sorted(p.name for p in V4_SPARRING_S6_DIR.glob("*.pt"))
    if len(actual_v4) != 7:
        raise RuntimeError(f"Expected 7 V4 models in {V4_SPARRING_S6_DIR}, found {len(actual_v4)}: {actual_v4}")
    _load_baseline_37_specs()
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
    """Prunes intermediate checkpoints strictly inside `checkpoints_offside_farm_s7/`."""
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


def _verify_wait1_split_logged(log_file: Path, *, required: bool = True) -> bool:
    """Checks that `[wait1_only] split=(p0=True, p1=False) active` appears in a training log."""
    if not log_file.is_file():
        if required:
            raise FileNotFoundError(f"Training log not found for wait1_only split verification: {log_file}")
        return False
    text = log_file.read_text(encoding="utf-8", errors="replace")
    found = WAIT1_SPLIT_LOG_MARKER in text
    if found:
        for ln in text.splitlines():
            if WAIT1_SPLIT_LOG_MARKER in ln:
                _log(f"[WAIT1_SPLIT VERIFIED] {log_file.name}: {ln.strip()}")
                break
    elif required:
        raise RuntimeError(f"Expected '{WAIT1_SPLIT_LOG_MARKER}' in {log_file}, but it was NOT found!")
    return found


def _parse_subp2_trajectory(log_file: Path, *, anneal_end: int = 250) -> Dict[str, Any]:
    """Parses `subP2=` trajectory during u21..u250 and verifies exact zero / absence in u251..u750."""
    if not log_file.is_file():
        return {"points": [], "tail_clean": False}
    text = log_file.read_text(encoding="utf-8", errors="replace")
    re_upd = re.compile(r"\[U\s*(\d+)/")
    re_sub = re.compile(r"\bsubP2=([0-9]+(?:\.[0-9]+)?)")
    pts: List[Tuple[int, float]] = []
    tail_subp2_hits: List[Tuple[int, float]] = []
    for ln in text.splitlines():
        mu = re_upd.search(ln)
        ms = re_sub.search(ln)
        if mu and ms:
            u = int(mu.group(1))
            v = float(ms.group(1))
            if u <= anneal_end:
                pts.append((u, v))
            else:
                tail_subp2_hits.append((u, v))
    summary: Dict[str, Any] = {
        "num_points": len(pts),
        "first": {"upd": pts[0][0], "subP2": pts[0][1]} if pts else None,
        "last": {"upd": pts[-1][0], "subP2": pts[-1][1]} if pts else None,
        "min": {"upd": min(pts, key=lambda x: x[1])[0], "subP2": min(pts, key=lambda x: x[1])[1]} if pts else None,
        "samples": [{"upd": u, "subP2": v} for u, v in pts if u in (30, 50, 100, 150, 200, 240, 250)],
        "tail_subp2_hits": len(tail_subp2_hits),
        "tail_clean": len(tail_subp2_hits) == 0,
    }
    _log(
        f"[SUBP2 TRAJECTORY] {log_file.name}: n={len(pts)} "
        f"first={summary['first']} min={summary['min']} last={summary['last']} "
        f"tail_clean={summary['tail_clean']} (hits_after_u{anneal_end}={len(tail_subp2_hits)})"
    )
    if not summary["tail_clean"]:
        raise RuntimeError(f"Non-zero subP2 logged after u{anneal_end} in {log_file}: {tail_subp2_hits[:5]}")
    return summary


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


def _build_flagship_37_weights(names_37: Sequence[str]) -> Dict[str, float]:
    """
    Exact Stage-7.1 `meta_s7_flagship.json` (37 members, sums to 1.0):
      - 35% Elite Farmers: farm_s6_aggro_macro 0.10, farm_s6_anti_rush 0.08,
        exp_farm6_self 0.09, exp_farm5_self 0.05, remaining farmers split 0.03.
      - 65% Late-Pressure / Rushers: exp_farm6_cross 0.14, exp_farm5_cross 0.12,
        r16_s6_counter_b 0.12, r17_s1_gen 0.10, exp_r16_self 0.08,
        r17_s3_tempo_jugg 0.05, remaining non-farm split 0.04.
    """
    exp_farm = {
        "farm_s6_aggro_macro": 0.10,
        "farm_s6_anti_rush": 0.08,
        "exp_farm6_self": 0.09,
        "exp_farm5_self": 0.05,
    }
    exp_nonfarm = {
        "exp_farm6_cross": 0.14,
        "exp_farm5_cross": 0.12,
        "r16_s6_counter_b": 0.12,
        "r17_s1_gen": 0.10,
        "exp_r16_self": 0.08,
        "r17_s3_tempo_jugg": 0.05,
    }
    rem_farm = [nm for nm in names_37 if _is_farming_member(nm) and nm not in exp_farm]
    rem_nonfarm = [nm for nm in names_37 if (not _is_farming_member(nm)) and nm not in exp_nonfarm]
    assert len(rem_farm) > 0 and len(rem_nonfarm) > 0
    out: Dict[str, float] = {}
    for nm in names_37:
        if nm in exp_farm:
            out[nm] = exp_farm[nm]
        elif nm in exp_nonfarm:
            out[nm] = exp_nonfarm[nm]
        elif _is_farming_member(nm):
            out[nm] = 0.03 / float(len(rem_farm))
        else:
            out[nm] = 0.04 / float(len(rem_nonfarm))
    farm_sum = sum(out[nm] for nm in names_37 if _is_farming_member(nm))
    nonfarm_sum = sum(out[nm] for nm in names_37 if not _is_farming_member(nm))
    assert abs(farm_sum - 0.35) < 1e-12, f"Expected 35% farm sum, got {farm_sum}"
    assert abs(nonfarm_sum - 0.65) < 1e-12, f"Expected 65% nonfarm sum, got {nonfarm_sum}"
    total = sum(out.values())
    out[names_37[-1]] += (1.0 - total)
    assert abs(sum(out.values()) - 1.0) < 1e-12
    assert all(v > 0.0 for v in out.values())
    return out


# =============================================================================
# Evaluation Helpers (Suite, Pre20-P2, M5d, 100g Probe H2H)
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
        "--out-json", str(out_json),
        "--out-md", str(out_md),
    ]
    dt = _run_cmd(cmd, desc=f"eval_offside_farm_suite ({tier}) {out_stem}", log_path=out_log)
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
def eval_pre20_p2_probe(
    ckpt_path: Path,
    *,
    out_stem: str,
    n_games: int = 100,
    bot_mode: int = BOT_MODE_DFA_REF,
    seed: int = 78001,
) -> Dict[str, Any]:
    out_json = PRE20_EVAL_DIR / f"{out_stem}.json"
    done_tag = f"pre20_p2_{out_stem}"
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
    pre20_p2_cnt = np.zeros((eff_batch,), dtype=np.int32)
    sub_brf_p2_cnt = np.zeros((eff_batch,), dtype=np.int32)
    brf_p2_cnt = np.zeros((eff_batch,), dtype=np.int32)
    peak_20 = np.zeros((eff_batch,), dtype=np.int32)
    peak_30 = np.zeros((eff_batch,), dtype=np.int32)
    wins, draws, losses = 0, 0, 0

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
                w_arr = win_np[newly]
                wins += int((w_arr == 1).sum())
                draws += int((w_arr == 0).sum())
                losses += int((w_arr == -1).sum())
                finished[newly] = True
            h[:, torch.from_numpy(done_mask).to(device), :] = 0.0

    dt = time.perf_counter() - t0
    score_pct = 100.0 * (float(wins) + 0.5 * float(draws)) / float(eff_batch)
    res = {
        "timestamp_utc": _utc_now(),
        "ckpt": str(ckpt_path),
        "games": eff_batch,
        "bot_mode": int(bot_mode),
        "wdl": f"{wins}-{draws}-{losses}",
        "wr_pct": round(score_pct, 2),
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
        f"[Pre20-P2 {out_stem}] ({eff_batch}g vs DfaRef): {res['wdl']} ({res['wr_pct']:.1f}%) | "
        f"pre20_P2={res['pre20_p2_per_g']:.4f}/g ({res['pre20_p2_games_pct']:.1f}%g) | "
        f"subBrf_P2={res['sub_brf_p2_per_g']:.4f}/g ({res['sub_brf_p2_games_pct']:.1f}%g) | "
        f"Peak20={res['peak_20_per_g']:.2f} Peak30={res['peak_30_per_g']:.2f} ({dt:.1f}s)"
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


@torch.no_grad()
def eval_m5d_bot_forks(
    ckpt_path: Path,
    *,
    bot_mode: int,
    bot_label: str,
    n_games: int,
    out_stem: str,
    seed: int = 75001,
    batch_size: int = 128,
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


@torch.no_grad()
def eval_probe_h2h_100g(
    subject_ckpt: Path,
    opp_ckpt: Path,
    *,
    opp_label: str,
    out_stem: str,
    sim_hash: str,
    seed: int = 76001,
    n_games: int = 100,
) -> Dict[str, Any]:
    out_json = PROBE_H2H_DIR / f"{out_stem}.json"
    done_tag = f"probe_h2h_{out_stem}"
    if _is_done(done_tag) and out_json.is_file():
        return _read_json(out_json)

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    sim2real_mask = build_sim2real_obs_mask(int(V5_OBS_DIM), device, amp_dtype)

    model_a, meta_a = _load_v5_for_eval(
        subject_ckpt, device, amp_dtype, strategy_z="", expected_sim_hash=sim_hash, allow_hash_mismatch=True
    )
    model_b, meta_b = _load_v5_for_eval(
        opp_ckpt, device, amp_dtype, strategy_z="", expected_sim_hash=sim_hash, allow_hash_mismatch=True
    )
    res = evaluate_v5_h2h_pair(
        model_a, model_b, DATA_DIR, [OFFSIDE_MAP],
        n_games, min(H2H_BATCH_SIZE, n_games), H2H_FRAME_SKIP, H2H_MAX_TICKS,
        False, sim2real_mask, device, amp_dtype,
        z_a=str(meta_a.get("strategy_z", "")),
        z_b=str(meta_b.get("strategy_z", "")),
        forbid_farm_a=bool(meta_a.get("forbid_farm", False)),
        forbid_farm_b=bool(meta_b.get("forbid_farm", False)),
        disable_reserve_a=bool(meta_a.get("disable_reserve", False)),
        disable_reserve_b=bool(meta_b.get("disable_reserve", False)),
        wait1_only_a=bool(meta_a.get("wait1_only", False)),
        wait1_only_b=bool(meta_b.get("wait1_only", False)),
        seed=seed,
    )
    dt = time.perf_counter() - t0
    payload = {
        "timestamp_utc": _utc_now(),
        "subject": str(subject_ckpt),
        "opponent": opp_label,
        "opponent_ckpt": str(opp_ckpt),
        "games": n_games,
        "wdl": f"{res['a_wins']}-{res['draws']}-{res['b_wins']}",
        "wr_pct": float(res["wr_pct"]),
        "paired_ci95_pct": [float(res["paired_ci_lo_pct"]), float(res["paired_ci_hi_pct"])],
        "seat_skew_pp": float(res["seat_skew_pp"]),
        "avg_round": float(res["avg_round"]),
        "elapsed_s": round(dt, 1),
    }
    _write_json_atomic(out_json, payload)
    _mark_done(done_tag, {"out_json": str(out_json), "wr_pct": payload["wr_pct"]})
    _log(
        f"[ProbeH2H {out_stem}] vs {opp_label} ({n_games}g): {payload['wdl']} "
        f"({payload['wr_pct']:.2f}%, CI95=[{payload['paired_ci95_pct'][0]:.1f},{payload['paired_ci95_pct'][1]:.1f}]%, "
        f"skew={payload['seat_skew_pp']:+.2f}pp, avgR={payload['avg_round']:.1f}, {dt:.1f}s)"
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


# =============================================================================
# Payoff Matrix Cache, League Population & Exact LP Utilities
# =============================================================================

def _populate_league(members: Sequence[Mapping[str, str]], dst_dir: Path, *, clean: bool = True) -> List[Dict[str, Any]]:
    if clean and dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    pop: List[Dict[str, Any]] = []
    for m in members:
        src = Path(m.get("src") or m["path"])
        dst = dst_dir / f"{m['name']}.pt"
        digest = _hardlink_or_copy(src, dst)
        pop.append({
            "name": str(m["name"]),
            "role": str(m["role"]),
            "path": str(src.resolve()),
            "league_path": dst.as_posix(),
            "sha256": digest,
        })
    return pop


def _import_s6_37x37_cache(
    members_37: Sequence[Mapping[str, Any]],
    dst_cache: PayoffMatrixCache,
    sim_hash: str,
) -> int:
    src_cache = PayoffMatrixCache(S6_PAYOFF_CACHE)
    shas = [str(m["sha256"]) for m in members_37]
    imported = 0
    for i in range(len(members_37)):
        for j in range(i + 1, len(members_37)):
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


def _ensure_league_37_and_cache(sim_hash: str) -> Tuple[List[Dict[str, Any]], PayoffMatrixCache, np.ndarray, Dict[Any, Any]]:
    specs_37 = _load_baseline_37_specs()
    pop_37 = _populate_league(specs_37, LEAGUE_37_DIR, clean=False)
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    n_imp = _import_s6_37x37_cache(pop_37, cache, sim_hash)
    if n_imp > 0:
        _log(f"[League 37] Imported {n_imp} verified 400g pairs from Stage-6 payoff cache.")
    shas_37 = [m["sha256"] for m in pop_37]
    miss = cache.missing_pairs(shas_37, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if miss:
        raise RuntimeError(f"Baseline 37x37 matrix missing {len(miss)}/666 pairs: {miss[:5]}")
    M_37, _, _ = cache.build_matrix(shas_37, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_37 = cache.build_cells_map(shas_37, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    return pop_37, cache, M_37, cells_37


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
            "solver": "explicit_stage7_train_meta",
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


def _import_m4_from_full_eval(
    subject_sha: str,
    full_eval_json: Path,
    m4_shas_by_name: Mapping[str, str],
    cache: PayoffMatrixCache,
    sim_hash: str,
) -> int:
    data = _read_json(full_eval_json)
    matches = data["modules"]["m4_v5_gauntlet"]["matches"]
    imported = 0
    for opp_name, opp_sha in m4_shas_by_name.items():
        if opp_name not in matches:
            raise KeyError(f"Missing M4 opponent '{opp_name}' in {full_eval_json}")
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

    _log(f"[H2H:{tag_prefix}] Evaluating {len(missing)} missing 400g paired-seed mirrored Offside pairs on GPU...")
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
    for k_idx, (i, j) in enumerate(missing, 1):
        ma, mb = population[i], population[j]
        na, nb = str(ma["name"]), str(mb["name"])
        model_a, meta_a = loaded[i]
        model_b, meta_b = loaded[j]
        pair_seed = int(seed_base + i * 100 + j)
        t0 = time.perf_counter()
        res = evaluate_v5_h2h_pair(
            model_a, model_b, DATA_DIR, [OFFSIDE_MAP],
            H2H_GAMES, H2H_BATCH_SIZE, H2H_FRAME_SKIP, H2H_MAX_TICKS,
            False, sim2real_mask, device, amp_dtype,
            z_a=str(meta_a.get("strategy_z", "")),
            z_b=str(meta_b.get("strategy_z", "")),
            forbid_farm_a=bool(meta_a.get("forbid_farm", False)),
            forbid_farm_b=bool(meta_b.get("forbid_farm", False)),
            disable_reserve_a=bool(meta_a.get("disable_reserve", False)),
            disable_reserve_b=bool(meta_b.get("disable_reserve", False)),
            wait1_only_a=bool(meta_a.get("wait1_only", False)),
            wait1_only_b=bool(meta_b.get("wait1_only", False)),
            seed=pair_seed,
        )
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


# =============================================================================
# Stage-7 Hardened Vetted 5-Main Constrained Minimax LP Solver
# =============================================================================

def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _compute_pairwise_correlations(M: np.ndarray, names: Sequence[str], targets: Sequence[str], n_base: int = 32) -> Dict[str, Any]:
    pairs: Dict[str, float] = {}
    vals: List[float] = []
    for i in range(len(targets)):
        for j in range(i + 1, len(targets)):
            na, nb = targets[i], targets[j]
            ia, ib = names.index(na), names.index(nb)
            r = _pearson_r(M[ia, :n_base], M[ib, :n_base])
            pairs[f"{na}__vs__{nb}"] = round(r, 4)
            vals.append(r)
    return {
        "n_baselines": n_base,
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
    """
    Exact pure-NumPy Two-Phase Simplex LP minimizing `v = max_a (M[a, S] @ p)` subject to:
      - `sum_{i in S} p_i == 1.0`
      - `min_w_vec[k] <= p_k <= max_w_cap` for each local index `k`
      - `farm_floor <= sum_{k in F_loc} p_k <= farm_ceil`
    Implemented via exact variable shift `q_k = p_k - min_w_vec[k] >= 0` so all LP variables
    are non-negative and all RHS values are strictly >= 0.
    """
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
    # Shift u = v + 2.0 >= 1.0 so RHS `2.0 - base_att` is strictly positive (> 1.0):
    #   1) -M_AS @ q + u * 1_na - s_att = 2.0 - base_att     (na rows)
    #   2)  1_ns^T q                    = rem_sum            (1 row)
    #   3)  q_k + s_cap_k               = cap_q[k]           (ns rows)
    #   4)  sum_{F} q_k - s_flo         = q_f_lo             (if use_f_lo)
    #   5)  sum_{F} q_k + s_fhi         = q_f_hi             (if use_f_hi)
    n_extra = int(use_f_lo) + int(use_f_hi)
    n_vars = ns + 1 + na + ns + n_extra
    n_rows = na + 1 + ns + n_extra

    c = np.zeros((n_vars,), dtype=np.float64)
    c[ns] = 1.0
    A_eq = np.zeros((n_rows, n_vars), dtype=np.float64)
    b_eq = np.zeros((n_rows,), dtype=np.float64)

    # 1) Attacker upper bounds
    A_eq[:na, :ns] = -M_AS
    A_eq[:na, ns] = 1.0
    A_eq[:na, ns + 1 : ns + 1 + na] = -np.eye(na, dtype=np.float64)
    b_eq[:na] = 2.0 - base_att

    # 2) Sum of q
    A_eq[na, :ns] = 1.0
    b_eq[na] = max(0.0, rem_sum)

    # 3) Upper caps q_k <= cap_q[k]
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


def _solve_s7_deploy_portfolio(
    M: np.ndarray,
    pop: Sequence[Mapping[str, Any]],
    full_summaries: Mapping[str, Mapping[str, Any]],
    *,
    farm_only_lp_threshold_pct: float = 52.0,
    cross_clear_wr_pct: float = 70.0,
    farm_floor_majority: float = 0.65,
    farm_ceil_majority: float = 0.70,
    anchor_min_each: float = 0.15,
    farm_min_each: float = 0.05,
    max_w_cap: float = 0.30,
    min_eff_sup: float = 3.8,
) -> Dict[str, Any]:
    """
    Stage-7 Hardened Vetted 5-Main Portfolio Solver enforcing ALL 4 hard invariants:
      1) Vetted Farming Mains ONLY (`farm_s6_*` & `farm_s7_*`, `tier1_passed >= 16`, `m4_mean_wr >= 80.0%`).
      2) Never Drop Anti-Rush Prematurely: `MAJORITY_FARMING_NASH` (`FarmShare in [65%, 70%]`,
         `AnchorShare in [30%, 35%]`) unless Vetted-Only 100% Farm LP <= 52.0% AND >= 2 distinct
         vetted farming mains independently achieve >= 70.0% vs `exp_farm5_cross` AND >= 70.0% vs `exp_farm6_cross`.
      3) Mandatory Dual-Anchor Floor: in `MAJORITY_FARMING_NASH`, include BOTH `r16_s6_counter_b` (`w >= 0.15`)
         AND `r17_s1_gen` (`w >= 0.15`), total anchors `0.30..0.35`.
      4) Strict 5-Main Diversity: exact `N = 5` active members (`3` vetted orthogonal Farming mains +
         `2` Anti-Rush anchors, or `5` vetted Farming mains if `PURE_FARMING_ONLY`), `max_w <= 0.30`, `eff_sup >= 3.8`.
    """
    names = [str(m["name"]) for m in pop]
    vetted_farm = _get_vetted_farming_indices(pop, full_summaries)
    if len(vetted_farm) < 3:
        raise RuntimeError(f"Need >= 3 vetted farming mains, found {len(vetted_farm)}: {[names[i] for i in vetted_farm]}")

    dm_vetted_farm = solve_restricted_minimax_deploy(M, eligible_indices=vetted_farm, names=names)
    vetted_farm_lp_pct = 100.0 * float(dm_vetted_farm["minimax_attacker_wr"])

    idx_exp5_cross = names.index("exp_farm5_cross")
    idx_exp6_cross = names.index("exp_farm6_cross")
    dual_cross_clearers: List[Dict[str, Any]] = []
    for fi in vetted_farm:
        wr5 = 100.0 * float(M[fi, idx_exp5_cross])
        wr6 = 100.0 * float(M[fi, idx_exp6_cross])
        if wr5 >= cross_clear_wr_pct and wr6 >= cross_clear_wr_pct:
            dual_cross_clearers.append({
                "name": names[fi],
                "vs_exp_farm5_cross_pct": round(wr5, 2),
                "vs_exp_farm6_cross_pct": round(wr6, 2),
            })

    pure_trigger = (
        vetted_farm_lp_pct <= farm_only_lp_threshold_pct
        and len(dual_cross_clearers) >= 2
        and len(vetted_farm) >= 5
    )

    best_sol: Optional[Dict[str, Any]] = None
    best_subset: Optional[List[int]] = None
    best_ortho: Optional[Dict[str, Any]] = None
    best_score_key: Optional[Tuple[float, float, int]] = None

    if pure_trigger:
        portfolio_type = "PURE_FARMING_ONLY"
        for comb in itertools.combinations(vetted_farm, 5):
            sub = list(comb)
            sol = _solve_box_subset_with_eff_sup(
                M, sub, vetted_farm, names,
                min_w_vec=[farm_min_each] * 5,
                max_w_cap=max_w_cap,
                farm_floor=1.0,
                farm_ceil=1.0,
                min_eff_sup=min_eff_sup,
            )
            if sol is None:
                continue
            ortho = _compute_pairwise_correlations(M, names, [names[i] for i in sub], n_base=32)
            # Round minimax WR to 0.15pp buckets for near-tie orthogonality preference
            wr_pct = float(sol["minimax_attacker_wr_pct"])
            n_s7 = sum(1 for i in sub if names[i].startswith("farm_s7_"))
            key = (round(wr_pct / 0.15) * 0.15, float(ortho["mean_abs_r"]), -n_s7)
            if best_sol is None or (
                wr_pct < float(best_sol["minimax_attacker_wr_pct"]) - 0.15
                or (abs(wr_pct - float(best_sol["minimax_attacker_wr_pct"])) <= 0.15 and key < best_score_key)
            ):
                best_sol = sol
                best_subset = sub
                best_ortho = ortho
                best_score_key = key
    else:
        portfolio_type = "MAJORITY_FARMING_NASH"
        anchor_idxs = [names.index(a) for a in MANDATORY_ANCHOR_NAMES]
        for comb in itertools.combinations(vetted_farm, 3):
            sub = list(comb) + anchor_idxs
            min_w_vec = [farm_min_each, farm_min_each, farm_min_each, anchor_min_each, anchor_min_each]
            sol = _solve_box_subset_with_eff_sup(
                M, sub, vetted_farm, names,
                min_w_vec=min_w_vec,
                max_w_cap=max_w_cap,
                farm_floor=farm_floor_majority,
                farm_ceil=farm_ceil_majority,
                min_eff_sup=min_eff_sup,
            )
            if sol is None:
                continue
            ortho = _compute_pairwise_correlations(M, names, [names[i] for i in sub], n_base=32)
            wr_pct = float(sol["minimax_attacker_wr_pct"])
            n_s7 = sum(1 for i in comb if names[i].startswith("farm_s7_"))
            key = (round(wr_pct / 0.15) * 0.15, float(ortho["mean_abs_r"]), -n_s7)
            if best_sol is None or (
                wr_pct < float(best_sol["minimax_attacker_wr_pct"]) - 0.15
                or (abs(wr_pct - float(best_sol["minimax_attacker_wr_pct"])) <= 0.15 and key < best_score_key)
            ):
                best_sol = sol
                best_subset = sub
                best_ortho = ortho
                best_score_key = key

    if best_sol is None or best_subset is None or best_ortho is None:
        raise RuntimeError(f"No feasible 5-main Stage-7 portfolio found for {portfolio_type}!")

    active_map = {str(k): float(v) for k, v in best_sol["active_weights_by_name"].items()}
    s_act = sum(active_map.values())
    active_map = {k: v / s_act for k, v in active_map.items()}
    eff_sup = float(1.0 / sum(v * v for v in active_map.values()))
    max_w_actual = max(active_map.values())
    min_w_actual = min(active_map.values())
    farm_share_actual = sum(v for k, v in active_map.items() if k.startswith(("farm_s6_", "farm_s7_")))
    anchor_share_actual = 1.0 - farm_share_actual

    # Hard invariant assertions
    assert len(active_map) == 5, f"Expected exact N=5 active members, got {len(active_map)}: {active_map}"
    assert max_w_actual <= max_w_cap + 1e-5, f"max_w {max_w_actual} > {max_w_cap}"
    assert eff_sup >= min_eff_sup - 1e-5, f"eff_sup {eff_sup} < {min_eff_sup}"
    assert min_w_actual >= farm_min_each - 1e-5, f"min_w {min_w_actual} < {farm_min_each}"
    for k in active_map:
        if k.startswith("farm_"):
            assert k.startswith(("farm_s6_", "farm_s7_")), f"Obsolete farming main leaked: {k}"
    if portfolio_type == "MAJORITY_FARMING_NASH":
        assert farm_floor_majority - 1e-5 <= farm_share_actual <= farm_ceil_majority + 1e-5, (
            f"FarmShare {farm_share_actual:.4f} outside [{farm_floor_majority}, {farm_ceil_majority}]"
        )
        for anm in MANDATORY_ANCHOR_NAMES:
            assert anm in active_map and active_map[anm] >= anchor_min_each - 1e-5, (
                f"Mandatory anchor {anm} below {anchor_min_each}: {active_map}"
            )
    else:
        assert abs(farm_share_actual - 1.0) < 1e-5

    return {
        "portfolio_type": portfolio_type,
        "vetted_farming_pool": [names[i] for i in vetted_farm],
        "vetted_farm_only_unconstrained_lp_pct": round(vetted_farm_lp_pct, 4),
        "dual_cross_70_clearers": dual_cross_clearers,
        "pure_farming_triggered": pure_trigger,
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
        "orthogonality_32base": best_ortho,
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
    Computes & exports ALL FOUR exact LPs transparently:
      1. All-Main Exact LP (plus exact Dual Attacker Mixture)
      2. Vetted >=65%-Farm Exact LP (vetted farm_s6/s7 mains + non-farming mains, FarmShare >= 65%)
      3. Constrained >=65%-Farm All-Mains Exact LP
      4. 100% Farming-Only Exact LP (BOTH All Farming Mains AND Vetted-Only Farming Mains)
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
    s7_farm_share_all_pct = 100.0 * sum(
        float(w) for nm, w in dm["weights_by_name"].items() if str(nm).startswith("farm_s7_")
    )
    farm_share_ge65_all_pct = 100.0 * sum(
        float(w) for nm, w in dm_ge65_all["weights_by_name"].items() if str(nm).startswith("farm_")
    )
    farm_share_ge65_vetted_pct = 100.0 * sum(
        float(w) for nm, w in dm_ge65_vetted["weights_by_name"].items() if str(nm).startswith(("farm_s6_", "farm_s7_"))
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
            "paths": {str(m["name"]): str(m.get("league_path") or m["path"]) for m in pop},
            "roles": {str(m["name"]): str(m["role"]) for m in pop},
            "cells": cells,
            "symmetric_nash": sym_nash.to_dict(names),
            "farming_deploy_share_pct": round(farm_share_all_pct, 4),
            "s7_farming_deploy_share_pct": round(s7_farm_share_all_pct, 4),
            "vetted_ge65_farm_lp": ge65_vetted_summary,
            "constrained_ge65_farm_lp": ge65_all_summary,
            "farming_only_lp": farm_only_all_summary,
            "vetted_farming_only_lp": farm_only_vetted_summary,
            "dual_attacker_weights": dual_all_weights,
        },
        deploy_minimax=dm,
    )
    _log(
        f"[{phase}] Exact LP ({len(pop)}x{len(pop)}, {len(elig_all_mains)} mains, "
        f"{len(elig_farm_mains)} farm mains, {len(elig_vetted_farm)} vetted farm mains):\n"
        f"  1) All-Main LP             : {100.0 * dm['minimax_attacker_wr']:.2f}% "
        f"(worst={dm['worst_attacker_name']}, eff_sup={dm['eff_support']:.2f}, FarmShare={farm_share_all_pct:.2f}%, S7={s7_farm_share_all_pct:.2f}%)\n"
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
        f"     Weights                 : " + ", ".join(f"{k}={v:.2f}%" for k, v in farm_only_vetted_summary["weights_pct"].items())
    )
    return {
        "names": names,
        "minimax_attacker_wr_pct": round(100.0 * float(dm["minimax_attacker_wr"]), 4),
        "worst_attacker_name": str(dm["worst_attacker_name"]),
        "eff_support": round(float(dm["eff_support"]), 4),
        "farming_deploy_share_pct": round(farm_share_all_pct, 4),
        "s7_farming_deploy_share_pct": round(s7_farm_share_all_pct, 4),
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
# Step 7.0 — Lossless 37x37 Import (666/666 Pairs) & Fork Curriculums
# =============================================================================

def run_step_7_0(sim_hash: str) -> Dict[str, Any]:
    tag = "step_7_0_init"
    _log("=== STEP 7.0: Lossless 37x37 Import (666/666 Pairs), league_37 Hardlinks & 3 Validated Fork Curriculums ===")
    pop_37, _, M_37, _ = _ensure_league_37_and_cache(sim_hash)
    actual_v4 = sorted(p.name for p in V4_SPARRING_S6_DIR.glob("*.pt"))

    fork_flagship = {
        "schema": "v5_fork_stages_v1",
        "description": (
            "Stage-7.1 Flagship 3-archive fork curriculum: 55% v2026.4 R16-R28 + "
            "30% v2026.5 R18-R28 BRF/GZ + 15% v2026.7 R12-R14 Anti-Rush, "
            "annealing prob 0.35 -> 0.25 over U0..U250 and held at 0.25 through U750."
        ),
        "stages": [
            {
                "name": "s7_flagship_anneal",
                "start_upd": 0,
                "end_upd": 250,
                "schedule": "linear",
                "prob_start": 0.35,
                "prob_end": 0.25,
                "archives": [
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.55},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.30},
                    {"path": FORK_ARCHIVE_V7_ANTIRUSH_TRAIN, "weight": 0.15},
                ],
            },
            {
                "name": "s7_flagship_hold",
                "start_upd": 250,
                "end_upd": 2000,
                "schedule": "linear",
                "prob_start": 0.25,
                "prob_end": 0.25,
                "archives": [
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.55},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.30},
                    {"path": FORK_ARCHIVE_V7_ANTIRUSH_TRAIN, "weight": 0.15},
                ],
            },
        ],
    }
    _write_json_atomic(FORK_STAGES_FLAGSHIP_JSON, fork_flagship)

    fork_fortress = {
        "schema": "v5_fork_stages_v1",
        "description": (
            "Stage-7.2 Fortress 3-archive fork curriculum: 50% v2026.7 R12-R14 Anti-Rush + "
            "25% v2026.4 R16-R28 + 25% v2026.5 R18-R28 BRF/GZ, "
            "annealing prob 0.35 -> 0.25 over U0..U250 and held at 0.25 through U750."
        ),
        "stages": [
            {
                "name": "s7_fortress_anneal",
                "start_upd": 0,
                "end_upd": 250,
                "schedule": "linear",
                "prob_start": 0.35,
                "prob_end": 0.25,
                "archives": [
                    {"path": FORK_ARCHIVE_V7_ANTIRUSH_TRAIN, "weight": 0.50},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.25},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.25},
                ],
            },
            {
                "name": "s7_fortress_hold",
                "start_upd": 250,
                "end_upd": 2000,
                "schedule": "linear",
                "prob_start": 0.25,
                "prob_end": 0.25,
                "archives": [
                    {"path": FORK_ARCHIVE_V7_ANTIRUSH_TRAIN, "weight": 0.50},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.25},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.25},
                ],
            },
        ],
    }
    _write_json_atomic(FORK_STAGES_FORTRESS_JSON, fork_fortress)

    fork_wb = {
        "schema": "v5_fork_stages_v1",
        "description": (
            "Stage-7.5 Wave-B equal 3-archive fork curriculum: v2026.7 R12-R14 Anti-Rush + "
            "v2026.4 R16-R28 + v2026.5 R18-R28 BRF/GZ, "
            "annealing prob 0.30 -> 0.20 over U0..U250 and held at 0.20 through U750."
        ),
        "stages": [
            {
                "name": "s7_wb_anneal",
                "start_upd": 0,
                "end_upd": 250,
                "schedule": "linear",
                "prob_start": 0.30,
                "prob_end": 0.20,
                "archives": [
                    {"path": FORK_ARCHIVE_V7_ANTIRUSH_TRAIN, "weight": 1.0 / 3.0},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 1.0 / 3.0},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 1.0 / 3.0},
                ],
            },
            {
                "name": "s7_wb_hold",
                "start_upd": 250,
                "end_upd": 2000,
                "schedule": "linear",
                "prob_start": 0.20,
                "prob_end": 0.20,
                "archives": [
                    {"path": FORK_ARCHIVE_V7_ANTIRUSH_TRAIN, "weight": 1.0 / 3.0},
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 1.0 / 3.0},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 1.0 / 3.0},
                ],
            },
        ],
    }
    _write_json_atomic(FORK_STAGES_WB_JSON, fork_wb)

    # Validate all 3 ForkStageSchedulers
    for fp, exp_u0, exp_u250, exp_u749 in (
        (FORK_STAGES_FLAGSHIP_JSON, 0.35, 0.25, 0.25),
        (FORK_STAGES_FORTRESS_JSON, 0.35, 0.25, 0.25),
        (FORK_STAGES_WB_JSON, 0.30, 0.20, 0.20),
    ):
        sched = ForkStageScheduler.from_json(fp)
        assert abs(sched.resolve(0)["fork_prob"] - exp_u0) < 1e-6
        assert abs(sched.resolve(250)["fork_prob"] - exp_u250) < 1e-6
        assert abs(sched.resolve(749)["fork_prob"] - exp_u749) < 1e-6

    info = {
        "sim_hash": sim_hash,
        "cached_37x37_pairs": 666,
        "league_37_count": len(pop_37),
        "matrix_shape": list(M_37.shape),
        "v4_sparring_pool_s6": actual_v4,
        "fork_stages_s7_flagship": str(FORK_STAGES_FLAGSHIP_JSON),
        "fork_stages_s7_fortress": str(FORK_STAGES_FORTRESS_JSON),
        "fork_stages_s7_wB": str(FORK_STAGES_WB_JSON),
    }
    _mark_done(tag, info)
    _log(
        f"[Step 7.0 OK] 666/666 verified 37x37 pairs imported (zero recompute) | league_37={len(pop_37)} | "
        f"v4_sparring_pool_s6={len(actual_v4)} ({actual_v4}) | 3 Stage-7 fork stage JSONs validated."
    )
    return info


# =============================================================================
# Shared Stage-7 Main Trainer Helper (Steps 7.1, 7.2, 7.5)
# =============================================================================

def _run_s7_main(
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
    mode: int,
    league_frac: float,
    v4_league_frac: float,
    kl_coef: str,
    kl_max_round: int,
    kl_ptr_coef: float,
    kl_farm_p1_bonus: float,
    kl_subbrf_p2_beta: float,
    kl_farm_conv_steer: float,
    seed: int,
    probe_seed_base: int,
    probe_opps: Sequence[Tuple[str, Path]],
) -> Dict[str, Any]:
    updates = 750
    kl_anneal_end = 250
    probe_updates = (250, 750)
    final_ckpt = save_dir / f"ckpt_u{updates}.pt"
    log_file = LOG_ROOT / f"{run_name}.log"

    if _is_done(tag) and final_ckpt.is_file():
        _log(f"[{run_name}] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log(
        f"=== TRAIN {run_name}: {updates}u, T=256, mode={mode}, "
        f"init={init_ckpt.parent.name}/{init_ckpt.name}, anchor={kl_anchor_ckpt.parent.name}/{kl_anchor_ckpt.name}, "
        f"KLA {kl_coef}->0@U{kl_anneal_end} (maxR={kl_max_round}, nw=6.0, ptr={kl_ptr_coef}, "
        f"mask_subbrf_p2=True, farm_p1_bonus={kl_farm_p1_bonus}, "
        f"subbrf_p2_beta={kl_subbrf_p2_beta}, conv_steer={kl_farm_conv_steer}), 500u Pure-RL Tail ==="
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
            "--pfsp-k-sim", "8",
            "--pfsp-switch-every", "3",
            "--no-dual-selfplay",
            "--v4-league-dir", str(V4_SPARRING_S6_DIR),
            "--v4-league-frac", str(v4_league_frac),
            "--v4-allow-hash-mismatch",
            "--mode", str(mode),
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
            "--critic-warmup-updates", "20",
            "--lr", "9e-5",
            "--lr-end", "2.5e-5",
            "--critic-lr", "3e-4",
            "--ent-coef", "0.0020",
            "--ent-coef-end", "0.0004",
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
            "--kl-anchor-mask-subbrf-farm-p2",
            "--kl-anchor-farm-p1-bonus", str(kl_farm_p1_bonus),
            "--kl-anchor-subbrf-p2-beta", str(kl_subbrf_p2_beta),
            "--kl-anchor-farm-conv-steer", str(kl_farm_conv_steer),
            "--fork-stages-json", str(fork_stages_json),
            "--fork-include-bots",
            "--fork-burnin", "12",
            "--log-every", "10",
            "--save-every", "250",
            "--seed", str(seed),
            "--log-file", str(log_file),
        ]
        dt = _run_cmd(cmd, desc=f"Train {run_name} ({updates}u, T=256, mode={mode})")
        # Keep u250, u750, and latest.pt
        _prune_ckpt_dir(save_dir, ("ckpt_u250.pt", "ckpt_u750.pt", "latest.pt"))
    else:
        dt = 0.0
        _log(f"[{run_name}] {final_ckpt.name} already exists; running any missing probes.")

    split_verified = _verify_wait1_split_logged(log_file, required=True)
    subp2_traj = _parse_subp2_trajectory(log_file, anneal_end=kl_anneal_end)

    probes: Dict[str, Any] = {}
    for u in probe_updates:
        ck = save_dir / f"ckpt_u{u}.pt"
        rep = eval_offside_suite(ck, "fast", f"{run_name}_u{u:04d}_fast")
        fs = _extract_fast_summary(rep)
        p2 = eval_pre20_p2_probe(ck, out_stem=f"{run_name}_u{u:04d}_pre20_p2", n_games=100, seed=probe_seed_base + u)
        opp_res: Dict[str, Any] = {}
        for o_idx, (o_lbl, o_path) in enumerate(probe_opps):
            h = eval_probe_h2h_100g(
                ck, o_path, opp_label=o_lbl,
                out_stem=f"{run_name}_u{u:04d}_vs_{o_lbl}_100g",
                sim_hash=sim_hash, seed=probe_seed_base + 1000 * (o_idx + 1) + u,
            )
            opp_res[f"vs_{o_lbl}_wr"] = float(h["wr_pct"])
            opp_res[f"vs_{o_lbl}_wdl"] = h["wdl"]
            opp_res[f"vs_{o_lbl}_ci95"] = h["paired_ci95_pct"]
            opp_res[f"vs_{o_lbl}_skew"] = float(h["seat_skew_pp"])
        probes[f"u{u}"] = {
            **fs,
            "pre20_p2_per_g": p2["pre20_p2_per_g"],
            "sub_brf_p2_per_g": p2["sub_brf_p2_per_g"],
            **opp_res,
        }
        ps = probes[f"u{u}"]
        _log(
            f"[{run_name} U{u}] Fast={ps['fast_passed']}/{ps['fast_total']} | "
            f"EF={ps['early_farm_pct']:.1f}% Max20={ps['max_20_plus']:.2f} Conv={ps['conv_ratio']:.3f} "
            f"1st20={ps['first_20_r']:.2f}R Peak30={ps['peak_30_r18']:.2f} pre20P2={ps['pre20_p2_per_g']:.4f}/g | "
            f"DfaRef={ps['dfa_ref_wr']:.1f}% R13={ps['r13_pun_wr']:.1f}% M4={ps['m4_mean_wr']:.1f}% M5={ps['m5_randlock_wr']:.1f}%"
        )

    p_kla0 = probes["u250"]
    p_fin = probes["u750"]
    m20_base = max(float(p_kla0["max_20_plus"]), 1e-6)
    tail_drift_pct = 100.0 * (float(p_fin["max_20_plus"]) - m20_base) / m20_base

    info = {
        "sim_hash": sim_hash,
        "run_name": run_name,
        "mode": int(mode),
        "init_ckpt": str(init_ckpt),
        "kl_anchor_ckpt": str(kl_anchor_ckpt),
        "train_meta_json": str(meta_json),
        "fork_stages_json": str(fork_stages_json),
        "wait1_split_verified": split_verified,
        "subp2_trajectory": subp2_traj,
        "train_elapsed_s": round(dt, 1),
        "final_ckpt": str(final_ckpt.resolve()),
        "kla0_update": kl_anneal_end,
        "final_update": updates,
        "tail_max20_drift_pct": round(tail_drift_pct, 2),
        "probes": probes,
    }
    _log(
        f"[{run_name} TAIL DELTA U250->U750] "
        f"Max20: {p_kla0['max_20_plus']:.3f}->{p_fin['max_20_plus']:.3f} ({tail_drift_pct:+.1f}%) | "
        f"EF: {p_kla0['early_farm_pct']:.1f}%->{p_fin['early_farm_pct']:.1f}% | "
        f"Conv: {p_kla0['conv_ratio']:.3f}->{p_fin['conv_ratio']:.3f} | "
        f"Peak30: {p_kla0['peak_30_r18']:.2f}->{p_fin['peak_30_r18']:.2f} | "
        f"pre20P2: {p_kla0['pre20_p2_per_g']:.4f}->{p_fin['pre20_p2_per_g']:.4f}/g | "
        f"M4: {p_kla0['m4_mean_wr']:.1f}%->{p_fin['m4_mean_wr']:.1f}%"
    )
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 7.1 — Wave-A Main #1: farm_s7_flagship
# =============================================================================

def run_step_7_1_flagship(sim_hash: str) -> Dict[str, Any]:
    pop_37, _, M_37, cells_37 = _ensure_league_37_and_cache(sim_hash)
    names_37 = [m["name"] for m in pop_37]
    by_name = {m["name"]: Path(m["league_path"]) for m in pop_37}
    w37 = _build_flagship_37_weights(names_37)
    meta_json = _export_train_meta(
        pop_37, M_37, cells_37, w37,
        LOG_ROOT / "meta_s7_flagship.json",
        "offside_farm_s7_flagship_train_meta",
        sim_hash,
    )
    init_ck = S6_CKPT_ROOT / "farm_s6_aggro_macro" / "ckpt_u750.pt"
    return _run_s7_main(
        sim_hash=sim_hash,
        run_name="farm_s7_flagship",
        tag="step_7_1_farm_s7_flagship",
        save_dir=FLAGSHIP_SAVE_DIR,
        league_dir=LEAGUE_37_DIR,
        meta_json=meta_json,
        fork_stages_json=FORK_STAGES_FLAGSHIP_JSON,
        init_ckpt=init_ck,
        kl_anchor_ckpt=init_ck,
        mode=30,
        league_frac=0.80,
        v4_league_frac=0.0625,
        kl_coef="0.025",
        kl_max_round=18,
        kl_ptr_coef=2.0,
        kl_farm_p1_bonus=1.5,
        kl_subbrf_p2_beta=0.15,
        kl_farm_conv_steer=1.0,
        seed=7101,
        probe_seed_base=76100,
        probe_opps=[
            ("exp_farm6_self", by_name["exp_farm6_self"]),
            ("exp_farm6_cross", by_name["exp_farm6_cross"]),
            ("exp_farm5_cross", by_name["exp_farm5_cross"]),
            ("r16_s6_counter_b", by_name["r16_s6_counter_b"]),
            ("r17_s1_gen", by_name["r17_s1_gen"]),
            ("farm_s6_wB", by_name["farm_s6_wB"]),
        ],
    )


# =============================================================================
# Step 7.2 — Wave-A Main #2: farm_s7_fortress
# =============================================================================

def run_step_7_2_fortress(sim_hash: str) -> Dict[str, Any]:
    pop_37, _, M_37, cells_37 = _ensure_league_37_and_cache(sim_hash)
    flag_ckpt = FLAGSHIP_SAVE_DIR / "ckpt_u750.pt"
    if not flag_ckpt.is_file():
        raise FileNotFoundError(f"Missing farm_s7_flagship ckpt required for league_38: {flag_ckpt}")

    members_38_spec = [
        {"name": m["name"], "role": m["role"], "src": m["path"]} for m in pop_37
    ] + [
        {"name": "farm_s7_flagship", "role": "main", "src": str(flag_ckpt.resolve())},
    ]
    pop_38 = _populate_league(members_38_spec, LEAGUE_38_DIR, clean=True)
    names_38 = [m["name"] for m in pop_38]
    by_name = {m["name"]: Path(m["league_path"]) for m in pop_38}
    M_38 = np.full((38, 38), 0.5, dtype=np.float64)
    M_38[:37, :37] = M_37

    w38 = _build_exact_weights(
        names_38,
        {
            "exp_farm6_cross": 0.20,
            "exp_farm5_cross": 0.12,
            "exp_farm6_self": 0.14,
            "r17_s3_tempo_jugg": 0.10,
            "r17_s1_gen": 0.10,
            "r16_s6_counter_b": 0.10,
            "farm_s7_flagship": 0.08,
            "farm_s6_anti_rush": 0.06,
        },
    )
    meta_json = _export_train_meta(
        pop_38, M_38, cells_37, w38,
        LOG_ROOT / "meta_s7_fortress.json",
        "offside_farm_s7_fortress_train_meta",
        sim_hash,
    )
    init_ck = S6_CKPT_ROOT / "farm_s6_wB" / "ckpt_u750.pt"
    anchor_ck = S6_CKPT_ROOT / "farm_s6_anti_rush" / "ckpt_u750.pt"
    return _run_s7_main(
        sim_hash=sim_hash,
        run_name="farm_s7_fortress",
        tag="step_7_2_farm_s7_fortress",
        save_dir=FORTRESS_SAVE_DIR,
        league_dir=LEAGUE_38_DIR,
        meta_json=meta_json,
        fork_stages_json=FORK_STAGES_FORTRESS_JSON,
        init_ckpt=init_ck,
        kl_anchor_ckpt=anchor_ck,
        mode=31,
        league_frac=0.80,
        v4_league_frac=0.0625,
        kl_coef="0.025",
        kl_max_round=12,
        kl_ptr_coef=1.5,
        kl_farm_p1_bonus=1.0,
        kl_subbrf_p2_beta=0.15,
        kl_farm_conv_steer=0.8,
        seed=7202,
        probe_seed_base=76200,
        probe_opps=[
            ("exp_farm6_cross", by_name["exp_farm6_cross"]),
            ("exp_farm5_cross", by_name["exp_farm5_cross"]),
            ("exp_farm6_self", by_name["exp_farm6_self"]),
            ("r17_s3_tempo_jugg", by_name["r17_s3_tempo_jugg"]),
            ("r17_s1_gen", by_name["r17_s1_gen"]),
            ("farm_s7_flagship", by_name["farm_s7_flagship"]),
        ],
    )


# =============================================================================
# Step 7.3 — Official --tier full + M5d on Wave-A Mains & Exact 39x39 LP (741/741)
# =============================================================================

def _run_full_audit_bundle(label: str, ckpt: Path, stem: str, seed_offset: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    rep = eval_offside_suite(ckpt, "full", stem)
    fs = _extract_full_summary(rep)
    _log(
        f"[FULL AUDIT {label}] Tier1={fs['tier1_passed']}/{fs['tier1_total']} "
        f"Tier2={fs['tier2_passed']}/{fs['tier2_total']} | "
        f"EF={fs['early_farm_pct']:.1f}% Max20={fs['max_20_plus']:.2f} Conv={fs['conv_ratio']:.3f} "
        f"1st20={fs['first_20_r']:.2f}R Peak30={fs['peak_30_r18']:.2f} | "
        f"M4={fs['m4_mean_wr']:.2f}% (WR|F={fs['m4_farmed_wr']:.2f}%, Rate={fs['m4_farmed_rate']:.1f}%, "
        f"MaxSkew={fs['m4_max_abs_skew']:.2f}pp) | "
        f"M5={fs['m5_randlock_wr']:.1f}/{fs['m5_c3_wr']:.1f}% | "
        f"10Bot={fs['ten_bot_macro_wr']:.2f}% (Worst={fs['ten_bot_worst_wr']:.2f}% {fs['ten_bot_worst_name']})"
    )
    if fs["tier1_failed"]:
        _log(f"  [TIER-1 FAILED ({len(fs['tier1_failed'])})]: {fs['tier1_failed']}")
    m5d_dfa = eval_m5d_bot_forks(
        ckpt, bot_mode=BOT_MODE_DFA_REF, bot_label="DfaRef", n_games=200,
        out_stem=f"{label}_m5d_dfaref_200g", seed=75500 + seed_offset,
    )
    m5d_gm = eval_m5d_bot_forks(
        ckpt, bot_mode=BOT_MODE_GRANDMASTER, bot_label="Grandmaster", n_games=200,
        out_stem=f"{label}_m5d_gm_200g", seed=75600 + seed_offset,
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
    return fs, m5d_sum


def run_step_7_3_wave_a_39x39(sim_hash: str) -> Dict[str, Any]:
    tag = "step_7_3_wave_a_39x39"
    if _is_done(tag):
        _log("[Step 7.3 Wave-A 39x39] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 7.3: Official --tier full + M5d on Wave-A Mains & Exact 39x39 LP (741/741) ===")
    wave_a_specs = [
        ("farm_s7_flagship", FLAGSHIP_SAVE_DIR / "ckpt_u750.pt", "farm_s7_flagship_u0750_full", 0),
        ("farm_s7_fortress", FORTRESS_SAVE_DIR / "ckpt_u750.pt", "farm_s7_fortress_u0750_full", 200),
    ]

    full_summaries: Dict[str, Dict[str, Any]] = {}
    m5d_full: Dict[str, Dict[str, Any]] = {}
    for label, ck, stem, s_off in wave_a_specs:
        fs, m5d_s = _run_full_audit_bundle(label, ck, stem, s_off)
        full_summaries[label] = fs
        m5d_full[label] = m5d_s

    pop_37, cache, _, _ = _ensure_league_37_and_cache(sim_hash)
    m4_shas = {m["name"]: m["sha256"] for m in pop_37[:10]}
    pop_39: List[Dict[str, Any]] = [dict(m) for m in pop_37]
    for label, ck, stem, _ in wave_a_specs:
        ck_sha = sha256_file(ck)
        _import_m4_from_full_eval(ck_sha, LOG_ROOT / f"{stem}.json", m4_shas, cache, sim_hash)
        pop_39.append({
            "name": label,
            "role": "main",
            "path": str(ck.resolve()),
            "sha256": ck_sha,
        })

    _eval_missing_h2h_pairs_gpu(pop_39, cache, sim_hash, tag_prefix="wave_a_39x39", seed_base=730000)

    merged_fs = {**_load_s6_full_summaries(), **full_summaries}
    lp39 = _solve_and_export_lp(
        pop_39, cache, sim_hash, merged_fs, LOG_ROOT / "payoff_39x39_lp.json", "offside_farm_s7_39x39_lp"
    )

    info = {
        "sim_hash": sim_hash,
        "pop_39": pop_39,
        "full_summaries": full_summaries,
        "m5d_full": m5d_full,
        "lp_39x39": lp39,
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 7.4 — Hardened Vetted 5-Main Portfolio & Round-1.5 Mini-Exploiters (2 x 300u)
# =============================================================================

def _export_deploy_portfolio_json(
    pop: Sequence[Mapping[str, Any]],
    port_res: Mapping[str, Any],
    cache: PayoffMatrixCache,
    sim_hash: str,
    league_dir: Path,
    out_json: Path,
    phase: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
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
    ortho = port_res["orthogonality_32base"]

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
            "solver": f"s7_vetted_5main_minimax_{str(port_res['portfolio_type']).lower()}",
            "paths": {m["name"]: m["league_path"] for m in targets},
            "roles": {m["name"]: str(m["role"]) for m in targets},
            "cells": cells_sub,
            "eff_support": float(port_res["eff_support"]),
            "max_weight": float(port_res["max_weight"]),
            "min_weight": float(port_res["min_weight"]),
            "farm_share_pct": float(port_res["farm_share_pct"]),
            "anchor_share_pct": float(port_res["anchor_share_pct"]),
            "vetted_farming_pool": list(port_res["vetted_farming_pool"]),
            "vetted_farm_only_unconstrained_lp_pct": float(port_res["vetted_farm_only_unconstrained_lp_pct"]),
            "dual_cross_70_clearers": list(port_res["dual_cross_70_clearers"]),
            "used_max_w_cap": float(port_res["used_max_w_cap"]),
            "minimax_attacker_wr_pct": float(port_res["minimax_attacker_wr_pct"]),
            "worst_attacker_name": str(port_res["worst_attacker_name"]),
            "orthogonality_32base": dict(ortho),
        },
    )
    _log(
        f"[{phase}] type={port_res['portfolio_type']} | N={len(t_names)} (==5) | "
        f"FarmShare={port_res['farm_share_pct']:.2f}% | AnchorShare={port_res['anchor_share_pct']:.2f}% | "
        f"eff_sup={port_res['eff_support']:.3f} (>=3.8) | "
        f"max_w={100.0 * port_res['max_weight']:.2f}% (<=30%) | "
        f"LP={port_res['minimax_attacker_wr_pct']:.2f}% (worst={port_res['worst_attacker_name']})\n"
        f"  Members: " + ", ".join(f"{nm}={100.0 * w_map[nm]:.2f}%" for nm in t_names) + "\n"
        f"  Ortho r (32 base): mean_r={ortho['mean_r']:+.3f}, mean|r|={ortho['mean_abs_r']:.3f}, "
        f"min_r={ortho['min_r']:+.3f}, max_r={ortho['max_r']:+.3f}"
    )
    return targets, w_map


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
) -> Dict[str, Any]:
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
            "--log-every", "10",
            "--save-every", str(updates),
            "--seed", str(seed),
            "--log-file", str(log_file),
        ],
        desc=f"Train {updates}u Exploiter {ename} (mode=28, K_sim=5, init={init_from})",
    )
    _prune_ckpt_dir(save_dir, ("latest.pt",))
    split_active = _verify_wait1_split_logged(log_file, required=expect_wait1_split)
    hyg = check_exploiter_hygiene(log_file, skip_warmup_updates=15)
    ei = {
        "name": ename,
        "init_from": init_from,
        "updates": int(updates),
        "seed": int(seed),
        "wait1_split_active": split_active,
        "train_elapsed_s": round(dt, 1),
        "latest_pt": str(latest_pt.resolve()),
        "sha256": sha256_file(latest_pt),
        "hygiene": hyg,
    }
    _mark_done(e_tag, ei)
    _log(
        f"[EXPLOITER DONE] {ename}: healthy={hyg['healthy']} split={split_active} "
        f"u100={hyg['u100_wr_pct']}% peak={hyg['peak_wr_pct']}%@U{hyg['peak_wr_upd']} "
        f"final={hyg['final_wr_pct']}% avgR={hyg['final_avg_r']}"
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


def run_step_7_4_mini_exploiters(sim_hash: str) -> Dict[str, Any]:
    tag = "step_7_4_mini_exploiters"
    if _is_done(tag):
        _log("[Step 7.4 Mini-Exploiters] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 7.4: Hardened Vetted 5-Main Portfolio (39x39) & Round-1.5 Mini-Exploiters (2 x 300u, K_sim=5, mode=28) ===")
    s73 = _read_json(_done_path("step_7_3_wave_a_39x39"))
    pop_39: List[Dict[str, Any]] = list(s73["pop_39"])
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    shas_39 = [str(m["sha256"]) for m in pop_39]
    M_39, _, _ = cache.build_matrix(shas_39, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    merged_fs = {**_load_s6_full_summaries(), **s73["full_summaries"]}

    port_res = _solve_s7_deploy_portfolio(M_39, pop_39, merged_fs)
    r1_port_json = LOG_ROOT / "r1_deploy_portfolio_s7.json"
    r1_targets, port_w_map = _export_deploy_portfolio_json(
        pop_39, port_res, cache, sim_hash, M6_R1_LEAGUE_DIR, r1_port_json,
        "offside_farm_s7_r1_deploy_portfolio",
    )

    self_nm, self_pt, cross_nm, cross_pt, top5_evs = _select_dual_basin_inits(
        pop_39, r1_targets, port_w_map, cache, sim_hash,
    )
    _log(
        f"[Step 7.4 Mini-Exp Inits] self={self_nm} ({100.0 * port_w_map[self_nm]:.1f}%) | "
        f"cross={cross_nm} ({100.0 * top5_evs[0][1]:.2f}% EV) | "
        f"top5_nonfarm={[(k, round(100.0 * v, 2)) for k, v in top5_evs]}"
    )

    expect_split = _has_wait1_false_ckpt(r1_targets)
    exp_specs = [
        {"name": "exp_farm7a_self",  "init_ckpt": self_pt,  "init_from": self_nm,  "seed": 7411},
        {"name": "exp_farm7a_cross", "init_ckpt": cross_pt, "init_from": cross_nm, "seed": 7412},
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
        )

    diag_pop = list(r1_targets) + [
        {
            "name": es["name"], "role": "exploiter",
            "path": str((CKPT_ROOT / es["name"] / "latest.pt").resolve()),
            "sha256": sha256_file(CKPT_ROOT / es["name"] / "latest.pt"),
        }
        for es in exp_specs
    ]
    _eval_missing_h2h_pairs_gpu(diag_pop, cache, sim_hash, tag_prefix="r15_mini_vs_r1port", seed_base=735000)

    mix_diag: Dict[str, Any] = {}
    for es in exp_specs:
        ename = es["name"]
        mix_diag[ename] = _eval_exploiter_mixture(
            ename, CKPT_ROOT / ename / "latest.pt", r1_targets, port_w_map, cache, sim_hash, boot_seed=73599,
        )

    info = {
        "sim_hash": sim_hash,
        "r1_deploy_portfolio_json": str(r1_port_json),
        "r1_deploy_portfolio": port_res,
        "r1_deploy_weights": port_w_map,
        "r1_deploy_orthogonality": port_res["orthogonality_32base"],
        "expect_wait1_split": expect_split,
        "self_init_name": self_nm,
        "cross_init_name": cross_nm,
        "cross_init_top5_evs_pct": {k: round(100.0 * v, 2) for k, v in top5_evs},
        "exp_train_info": exp_info,
        "mini_mix_vs_r1_portfolio": mix_diag,
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 7.5 — Wave-B Closer (farm_s7_wB, 750u) + --tier full + 40x40 Exact LP (780/780)
# =============================================================================

def run_step_7_5_wave_b_40x40(sim_hash: str) -> Dict[str, Any]:
    tag = "step_7_5_wave_b_40x40"
    if _is_done(tag):
        _log("[Step 7.5 Wave-B & 40x40] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 7.5: Wave-B Closer farm_s7_wB (750u, Anti-Forgetting Meta) + Full Audit + 40x40 LP (780/780) ===")
    s73 = _read_json(_done_path("step_7_3_wave_a_39x39"))
    s74 = _read_json(_done_path("step_7_4_mini_exploiters"))
    pop_39: List[Dict[str, Any]] = list(s73["pop_39"])
    lp39 = s73["lp_39x39"]
    fs_flag = s73["full_summaries"]["farm_s7_flagship"]
    fs_fort = s73["full_summaries"]["farm_s7_fortress"]

    flag_ckpt = FLAGSHIP_SAVE_DIR / "ckpt_u750.pt"
    fort_ckpt = FORTRESS_SAVE_DIR / "ckpt_u750.pt"

    key_flag = (int(fs_flag["tier1_passed"]), float(fs_flag["m4_mean_wr"]))
    key_fort = (int(fs_fort["tier1_passed"]), float(fs_fort["m4_mean_wr"]))
    if key_fort > key_flag:
        init_anchor_ckpt = fort_ckpt
        init_anchor_name = "farm_s7_fortress"
        init_reason = f"farm_s7_fortress higher (T1={key_fort[0]}/20, M4={key_fort[1]:.2f}%) vs flagship (T1={key_flag[0]}/20, M4={key_flag[1]:.2f}%)"
    else:
        init_anchor_ckpt = flag_ckpt
        init_anchor_name = "farm_s7_flagship"
        init_reason = f"farm_s7_flagship stronger/default (T1={key_flag[0]}/20, M4={key_flag[1]:.2f}%) vs fortress (T1={key_fort[0]}/20, M4={key_fort[1]:.2f}%)"
    _log(f"[Wave-B Init & Self-Anchor] {init_anchor_name}: {init_reason}")

    members_41_spec = [
        {"name": m["name"], "role": m["role"], "src": m["path"]} for m in pop_39
    ] + [
        {"name": "exp_farm7a_self",  "role": "exploiter", "src": str((CKPT_ROOT / "exp_farm7a_self" / "latest.pt").resolve())},
        {"name": "exp_farm7a_cross", "role": "exploiter", "src": str((CKPT_ROOT / "exp_farm7a_cross" / "latest.pt").resolve())},
    ]
    pop_41 = _populate_league(members_41_spec, LEAGUE_41_DIR, clean=True)
    names_41 = [m["name"] for m in pop_41]
    by_name = {m["name"]: Path(m["league_path"]) for m in pop_41}

    # Exact Stage-7.5 `meta_s7_wB.json` (41 members — Anti-Forgetting Fix!):
    #   - 38% Exact 39x39 Dual Attacker Mixture
    #   - 24% Round-1.5 Mini-Exploiters (12% exp_farm7a_self + 12% exp_farm7a_cross)
    #   - 20% Mandatory M4 0-Farm Anti-Forgetting Floor (r17_s3_tempo_jugg 6%, r17_s1_gen 6%, r16_s6_counter_b 5%, exp_r16_self 3%)
    #   - 18% Uniform Floor across all 41 members
    if bool(s74["r1_deploy_portfolio"].get("pure_farming_triggered", False)):
        dual_src_name = "39x39_vetted_farming_only_dual"
        dual_map = {k: float(v) for k, v in lp39["vetted_farming_only_lp"]["dual_attacker_weights"].items()}
    else:
        dual_src_name = "39x39_all_main_dual"
        dual_map = {k: float(v) for k, v in lp39["dual_attacker_weights"].items()}
    dual_sum = sum(dual_map.values())
    assert abs(dual_sum - 1.0) < 1e-4, f"Dual attacker weights sum={dual_sum}"
    dual_map = {k: v / dual_sum for k, v in dual_map.items()}

    m4_floor = {
        "r17_s3_tempo_jugg": 0.06,
        "r17_s1_gen": 0.06,
        "r16_s6_counter_b": 0.05,
        "exp_r16_self": 0.03,
    }
    w41: Dict[str, float] = {}
    unif_each = 0.18 / float(len(names_41))
    for nm in names_41:
        w = unif_each
        if nm in dual_map:
            w += 0.38 * dual_map[nm]
        if nm == "exp_farm7a_self":
            w += 0.12
        elif nm == "exp_farm7a_cross":
            w += 0.12
        if nm in m4_floor:
            w += m4_floor[nm]
        w41[nm] = w
    total_w = sum(w41.values())
    w41[names_41[-1]] += (1.0 - total_w)
    assert abs(sum(w41.values()) - 1.0) < 1e-12
    assert all(v > 0.0 for v in w41.values())

    _log(
        f"[Wave-B Meta ({dual_src_name})] 38% dual + 24% R1.5 mini-exp + 20% M4 anti-forgetting + 18% uniform (41 members): "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in sorted(w41.items(), key=lambda kv: -kv[1])[:10])
    )
    M_41 = np.full((41, 41), 0.5, dtype=np.float64)
    meta_json = _export_train_meta(
        pop_41, M_41, {}, w41,
        LOG_ROOT / "meta_s7_wB.json",
        "offside_farm_s7_wB_train_meta",
        sim_hash,
    )

    wb_train = _run_s7_main(
        sim_hash=sim_hash,
        run_name="farm_s7_wB",
        tag="step_7_5_farm_s7_wB_train",
        save_dir=WB_SAVE_DIR,
        league_dir=LEAGUE_41_DIR,
        meta_json=meta_json,
        fork_stages_json=FORK_STAGES_WB_JSON,
        init_ckpt=init_anchor_ckpt,
        kl_anchor_ckpt=init_anchor_ckpt,
        mode=31,
        league_frac=0.80,
        v4_league_frac=0.0625,
        kl_coef="0.020",
        kl_max_round=14,
        kl_ptr_coef=1.5,
        kl_farm_p1_bonus=1.0,
        kl_subbrf_p2_beta=0.12,
        kl_farm_conv_steer=0.6,
        seed=7503,
        probe_seed_base=76500,
        probe_opps=[
            ("exp_farm7a_self", by_name["exp_farm7a_self"]),
            ("exp_farm7a_cross", by_name["exp_farm7a_cross"]),
            ("exp_farm6_self", by_name["exp_farm6_self"]),
            ("exp_farm6_cross", by_name["exp_farm6_cross"]),
            ("r16_s6_counter_b", by_name["r16_s6_counter_b"]),
            ("r17_s1_gen", by_name["r17_s1_gen"]),
        ],
    )

    wb_ckpt = WB_SAVE_DIR / "ckpt_u750.pt"
    wb_fs, wb_m5d = _run_full_audit_bundle("farm_s7_wB", wb_ckpt, "farm_s7_wB_u0750_full", 400)

    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    m4_shas = {m["name"]: m["sha256"] for m in pop_39[:10]}
    wb_sha = sha256_file(wb_ckpt)
    _import_m4_from_full_eval(wb_sha, LOG_ROOT / "farm_s7_wB_u0750_full.json", m4_shas, cache, sim_hash)

    pop_40: List[Dict[str, Any]] = [dict(m) for m in pop_39]
    pop_40.append({
        "name": "farm_s7_wB",
        "role": "main",
        "path": str(wb_ckpt.resolve()),
        "sha256": wb_sha,
    })

    _eval_missing_h2h_pairs_gpu(pop_40, cache, sim_hash, tag_prefix="wave_b_40x40", seed_base=740000)

    all_full_summaries = dict(s73["full_summaries"])
    all_full_summaries["farm_s7_wB"] = wb_fs
    all_m5d_full = dict(s73["m5d_full"])
    all_m5d_full["farm_s7_wB"] = wb_m5d

    merged_fs = {**_load_s6_full_summaries(), **all_full_summaries}
    lp40 = _solve_and_export_lp(
        pop_40, cache, sim_hash, merged_fs, LOG_ROOT / "payoff_40x40_lp.json", "offside_farm_s7_40x40_lp"
    )

    info = {
        "sim_hash": sim_hash,
        "init_anchor_name": init_anchor_name,
        "init_reason": init_reason,
        "dual_src_name": dual_src_name,
        "wb_train": wb_train,
        "pop_40": pop_40,
        "full_summaries": all_full_summaries,
        "m5d_full": all_m5d_full,
        "lp_40x40": lp40,
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 7.6 — Final 85.2M Dual-Basin M6 Audit, 42x42 Exact LP (861/861) & Verdict
# =============================================================================

def _evaluate_pillar1_main(
    name: str,
    fs: Mapping[str, Any],
    m5d: Mapping[str, Any],
    train_info: Mapping[str, Any],
) -> Dict[str, Any]:
    pre20_u750 = float(train_info["probes"]["u750"]["pre20_p2_per_g"])
    tail_drift = float(train_info["tail_max20_drift_pct"])
    t1_pass = int(fs["tier1_passed"]) >= 19
    m4_pass = (
        float(fs["m4_mean_wr"]) >= 68.0
        and float(fs["m4_farmed_rate"]) >= 98.0
        and float(fs["m4_max_abs_skew"]) <= 8.0
    )
    m5_pass = (float(fs["m5_randlock_wr"]) >= 68.0) and (float(fs["m5_c3_wr"]) >= 88.0)
    m5d_pass = (float(m5d["dfaref_200g"]["wr_pct"]) >= 80.0) and (float(m5d["grandmaster_200g"]["wr_pct"]) >= 78.0)
    pre20_pass = pre20_u750 <= 0.50
    # Stage-7 Bug Fix: upward pure-RL farming growth is healthy; only collapse (< -15.0%) fails!
    drift_pass = tail_drift >= -15.0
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
        "pre20_p2_u750": pre20_u750,
        "pre20_pass": pre20_pass,
        "tail_max20_drift_pct": tail_drift,
        "drift_pass": drift_pass,
    }


def run_step_7_6_final_m6_42x42_and_verdict(sim_hash: str) -> Dict[str, Any]:
    tag = "step_7_6_final_m6_42x42"
    if _is_done(tag):
        _log("[Step 7.6 Final M6 42x42] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 7.6: Final 85.2M (2 x 650u, K_sim=5, mode=28) Dual-Basin M6 Audit, 42x42 LP (861/861) & Verdict ===")
    s71 = _read_json(_done_path("step_7_1_farm_s7_flagship"))
    s72 = _read_json(_done_path("step_7_2_farm_s7_fortress"))
    s75 = _read_json(_done_path("step_7_5_wave_b_40x40"))
    pop_40: List[Dict[str, Any]] = list(s75["pop_40"])
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    shas_40 = [str(m["sha256"]) for m in pop_40]
    M_40, _, _ = cache.build_matrix(shas_40, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    merged_fs = {**_load_s6_full_summaries(), **s75["full_summaries"]}

    port_res = _solve_s7_deploy_portfolio(M_40, pop_40, merged_fs)
    final_port_json = LOG_ROOT / "final_deploy_portfolio_s7.json"
    final_targets, port_w_map = _export_deploy_portfolio_json(
        pop_40, port_res, cache, sim_hash, M6_FINAL_LEAGUE_DIR, final_port_json,
        "offside_farm_s7_final_deploy_portfolio",
    )

    self_nm, self_pt, cross_nm, cross_pt, top5_evs = _select_dual_basin_inits(
        pop_40, final_targets, port_w_map, cache, sim_hash,
    )
    _log(
        f"[Step 7.6 FINAL M6 Inits] self={self_nm} ({100.0 * port_w_map[self_nm]:.1f}%) | "
        f"cross={cross_nm} ({100.0 * top5_evs[0][1]:.2f}% EV) | "
        f"top5_nonfarm={[(k, round(100.0 * v, 2)) for k, v in top5_evs]}"
    )

    expect_split = _has_wait1_false_ckpt(final_targets)
    exp_specs = [
        {"name": "exp_farm7_self",  "init_ckpt": self_pt,  "init_from": self_nm,  "seed": 7601},
        {"name": "exp_farm7_cross", "init_ckpt": cross_pt, "init_from": cross_nm, "seed": 7602},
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
        )

    pop_42: List[Dict[str, Any]] = [dict(m) for m in pop_40]
    for es in exp_specs:
        ename = es["name"]
        e_pt = CKPT_ROOT / ename / "latest.pt"
        pop_42.append({
            "name": ename,
            "role": "exploiter",
            "path": str(e_pt.resolve()),
            "sha256": sha256_file(e_pt),
        })

    _eval_missing_h2h_pairs_gpu(pop_42, cache, sim_hash, tag_prefix="final_m6_42x42", seed_base=750000)

    m6_mix_results: Dict[str, Any] = {}
    for es in exp_specs:
        ename = es["name"]
        m6_mix_results[ename] = _eval_exploiter_mixture(
            ename, CKPT_ROOT / ename / "latest.pt", final_targets, port_w_map, cache, sim_hash, boot_seed=75099,
        )

    lp42 = _solve_and_export_lp(
        pop_42, cache, sim_hash, merged_fs, LOG_ROOT / "payoff_42x42_lp.json", "offside_farm_s7_42x42_lp"
    )

    # Pillar 1 evaluation across all 3 Stage-7 pure-RL Farming mains
    train_map = {
        "farm_s7_flagship": s71,
        "farm_s7_fortress": s72,
        "farm_s7_wB": s75["wb_train"],
    }
    p1_checks: Dict[str, Any] = {}
    for nm in ("farm_s7_flagship", "farm_s7_fortress", "farm_s7_wB"):
        p1_checks[nm] = _evaluate_pillar1_main(
            nm, s75["full_summaries"][nm], s75["m5d_full"][nm], train_map[nm],
        )

    pillar1_pass = any(v["pillar1_pass"] for v in p1_checks.values())
    best_s7_name = max(
        p1_checks.keys(),
        key=lambda nm: (
            int(p1_checks[nm]["pillar1_pass"]),
            int(p1_checks[nm]["tier1_passed"]),
            float(p1_checks[nm]["m4_mean_wr"]),
        ),
    )

    max_m6_mix = max(float(v["mixture_wr_pct"]) for v in m6_mix_results.values())
    all42_lp = float(lp42["minimax_attacker_wr_pct"])
    vetted_ge65_42_lp = float(lp42["vetted_ge65_farm_lp"]["minimax_attacker_wr_pct"])
    all_ge65_42_lp = float(lp42["constrained_ge65_farm_lp"]["minimax_attacker_wr_pct"])
    farm_only_all_42_lp = float(lp42["farming_only_lp"]["minimax_attacker_wr_pct"])
    farm_only_vetted_42_lp = float(lp42["vetted_farming_only_lp"]["minimax_attacker_wr_pct"])
    deploy_42_lp = farm_only_vetted_42_lp if port_res["portfolio_type"] == "PURE_FARMING_ONLY" else vetted_ge65_42_lp
    all_healthy = all(bool(v["hygiene"]["healthy"]) for v in exp_train_info.values())

    if pillar1_pass and all_healthy and max_m6_mix <= 68.0:
        verdict_tier = "GOLD_UNCONDITIONAL_GRADUATION"
    elif pillar1_pass and all_healthy and max_m6_mix <= 75.0:
        verdict_tier = "GRADUATED_PRODUCTION_READY"
    elif pillar1_pass and all_healthy and max_m6_mix <= 82.0 and all42_lp <= 53.0 and deploy_42_lp <= 58.0:
        verdict_tier = "CONDITIONAL_GRADUATION"
    else:
        verdict_tier = "NOT_GRADUATED"

    info = {
        "sim_hash": sim_hash,
        "pop_42": pop_42,
        "final_deploy_portfolio_json": str(final_port_json),
        "final_deploy_portfolio": port_res,
        "final_deploy_weights": port_w_map,
        "final_deploy_orthogonality": port_res["orthogonality_32base"],
        "expect_wait1_split": expect_split,
        "self_init_name": self_nm,
        "cross_init_name": cross_nm,
        "cross_init_top5_evs_pct": {k: round(100.0 * v, 2) for k, v in top5_evs},
        "exp_train_info": exp_train_info,
        "m6_mixture_results": m6_mix_results,
        "lp_42x42": lp42,
        "pillar1_checks": p1_checks,
        "pillar1_pass": pillar1_pass,
        "best_s7_main": best_s7_name,
        "all_m6_healthy": all_healthy,
        "max_m6_mix_wr_pct": max_m6_mix,
        "all42_lp_wr_pct": all42_lp,
        "vetted_ge65_42_lp_wr_pct": vetted_ge65_42_lp,
        "all_ge65_42_lp_wr_pct": all_ge65_42_lp,
        "farm_only_all_42_lp_wr_pct": farm_only_all_42_lp,
        "farm_only_vetted_42_lp_wr_pct": farm_only_vetted_42_lp,
        "deploy_42_lp_wr_pct": deploy_42_lp,
        "verdict_tier": verdict_tier,
    }
    _log(
        f"[STAGE-7 FINAL VERDICT] tier={verdict_tier} | Pillar1={pillar1_pass} (best={best_s7_name} "
        f"T1={p1_checks[best_s7_name]['tier1_passed']}/20) | M6_healthy={all_healthy} | "
        f"MaxM6={max_m6_mix:.2f}% | All42_LP={all42_lp:.2f}% | Vetted>=65%Farm_LP={vetted_ge65_42_lp:.2f}% | "
        f"All>=65%Farm_LP={all_ge65_42_lp:.2f}% | 100%Farm_All={farm_only_all_42_lp:.2f}% | "
        f"100%Farm_Vetted={farm_only_vetted_42_lp:.2f}% | Deploy42_LP={deploy_42_lp:.2f}%"
    )
    _mark_done(tag, info)
    return info


def run_step_7_6_bundle(sim_hash: str) -> Dict[str, Any]:
    tag = "step_7_6_deploy_bundle"
    m6_42 = _read_json(_done_path("step_7_6_final_m6_42x42"))
    verdict = str(m6_42["verdict_tier"])
    if verdict == "NOT_GRADUATED":
        _log("[Step 7.6 Bundle] Verdict is NOT_GRADUATED -> intentionally NOT emitting deploy_bundle_offside_farm.json.")
        info = {"emitted": False, "verdict_tier": verdict}
        _mark_done(tag, info)
        return info

    bundle_out = LOG_ROOT / "deploy_bundle_offside_farm.json"
    port_json = LOG_ROOT / "final_deploy_portfolio_s7.json"
    log_path = LOG_ROOT / "deploy_bundle_verify.log"
    _log(f"[Step 7.6 Bundle] Verdict={verdict} -> exporting & CPU-verifying {bundle_out}")
    cmd_strict = [
        PY_EXE, "scripts/export_deploy_bundle.py",
        "--payoff-json", str(port_json),
        "--weights-key", "nash_weights",
        "--out", str(bundle_out),
        "--map-slug", "offside",
        "--verify-load-cpu",
        "--strict-sim-hash",
    ]
    strict_used = True
    try:
        dt = _run_cmd(cmd_strict, desc="Export & CPU-verify deploy_bundle_offside_farm.json (strict-sim-hash)", log_path=log_path)
    except RuntimeError:
        if m6_42["final_deploy_portfolio"]["portfolio_type"] == "PURE_FARMING_ONLY":
            raise
        _log("[Step 7.6 Bundle] --strict-sim-hash rejected legacy multi-map R16/R17 anchor sim_hash; retrying with --verify-load-cpu (SIM_PHYSICS_VERSION & V5_MASK_VERSION still strict).")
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
    _log(f"[Step 7.6 Bundle DONE] strict_sim_hash={strict_used} | warnings={n_warn} | bundle={bundle_out}")
    _mark_done(tag, info)
    return info


def run_step_7_6_prune_all() -> None:
    """Ensures all Stage-7 checkpoint dirs retain only u250, u750, and latest.pt (mains) or latest.pt (exploiters)."""
    for d in (FLAGSHIP_SAVE_DIR, FORTRESS_SAVE_DIR, WB_SAVE_DIR):
        _prune_ckpt_dir(d, ("ckpt_u250.pt", "ckpt_u750.pt", "latest.pt"))
    for nm in ("exp_farm7a_self", "exp_farm7a_cross", "exp_farm7_self", "exp_farm7_cross"):
        _prune_ckpt_dir(CKPT_ROOT / nm, ("latest.pt",))


# =============================================================================
# CLI Entrypoint
# =============================================================================

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offside-Only Stage-7 Final Graduation GPU Campaign Orchestrator")
    p.add_argument(
        "--stage",
        choices=(
            "all", "7.0", "7.1", "7.2", "7.3",
            "7.4", "7.5", "7.6", "7.6_bundle", "prune",
        ),
        default="all",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    sim_hash = _verify_env()
    _log(f"[PREFLIGHT] sim_hash={sim_hash} (VERIFIED) | free={_free_gb_c():.2f} GB | stage={args.stage}")

    if args.stage in ("all", "7.0"):
        run_step_7_0(sim_hash)
    if args.stage in ("all", "7.1"):
        run_step_7_1_flagship(sim_hash)
    if args.stage in ("all", "7.2"):
        run_step_7_2_fortress(sim_hash)
    if args.stage in ("all", "7.3"):
        run_step_7_3_wave_a_39x39(sim_hash)
    if args.stage in ("all", "7.4"):
        run_step_7_4_mini_exploiters(sim_hash)
    if args.stage in ("all", "7.5"):
        run_step_7_5_wave_b_40x40(sim_hash)
    if args.stage in ("all", "7.6"):
        run_step_7_6_final_m6_42x42_and_verdict(sim_hash)
    if args.stage in ("all", "7.6_bundle"):
        run_step_7_6_bundle(sim_hash)
    if args.stage in ("all", "prune"):
        run_step_7_6_prune_all()

    _log(f"[CAMPAIGN STAGE '{args.stage}' FINISHED] free={_free_gb_c():.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
