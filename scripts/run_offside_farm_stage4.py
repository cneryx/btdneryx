"""
Offside-Only Stage-4 Farming Graduation GPU Campaign Orchestrator (`scripts/run_offside_farm_stage4.py`).

100% Offside-Only (`data/maps/offside.toml`, `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`,
`--search-every 0`, `--wait1-only`, `--disable-reserve`), fully resumable via `.done_*.json`
markers under `logs/offside_farm_s4/` and cached 400g mirrored Offside H2H payoffs.
Uses zero-byte NTFS hardlinks for league folders and prunes unprobed intermediate checkpoints
strictly inside `checkpoints_offside_farm_s4/` to minimize disk footprint.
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
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import btdb_env
from rl.nash_psro import (
    PayoffMatrixCache,
    check_exploiter_hygiene,
    evaluate_exploiter_vs_nash_mixture,
    export_v5_payoff_json,
    sha256_file,
    solve_basin_floored_deploy_minimax,
    solve_capped_anchored_train_meta,
    solve_restricted_minimax_deploy,
    solve_symmetric_nash,
)
from rl.train_v5 import (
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
)
from scripts.eval_offside_farm_suite import (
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
FORK_ARCHIVE_TRAIN = "data/fork_archives/offside_v2026_5_r18_28_brf_gz_train.btdbarch"
FORK_ARCHIVE_EVAL = "data/fork_archives/offside_v2026_5_r18_28_brf_gz_eval.btdbarch"
V4_SPARRING_DIR = "checkpoints_v5_nash_psro_r8/v4_sparring_pool"

R17_WAVE_B_DIR = REPO_ROOT / "checkpoints_r17_gen8" / "wave_b_league"
S2_CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s2"
S3_CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s3"
S3_LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s3"
S3_PAYOFF_CACHE = S3_LOG_ROOT / "payoff_cache.json"
S3_PAYOFF_20X20_LP = S3_LOG_ROOT / "payoff_20x20_lp.json"

CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s4"
LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s4"
PAIR_EVAL_DIR = LOG_ROOT / "pair_evals"
M5D_EVAL_DIR = LOG_ROOT / "m5d_evals"
PROBE_H2H_DIR = LOG_ROOT / "probe_h2h"
PAYOFF_CACHE_PATH = LOG_ROOT / "payoff_cache.json"

SEED_V4_CKPT = CKPT_ROOT / "v5_farm_seed_v4.pt"
LEAGUE_20_DIR = CKPT_ROOT / "league_20"
M6_TARGET_LEAGUE_DIR = CKPT_ROOT / "m6_target_league"
LEAGUE_25_DIR = CKPT_ROOT / "league_25"

FOUNDATION_SAVE_DIR = CKPT_ROOT / "farm_s4_foundation"
MACRO_SAVE_DIR = CKPT_ROOT / "farm_s4_macro"
TEMPO_SAVE_DIR = CKPT_ROOT / "farm_s4_tempo"
COUNTER_SAVE_DIR = CKPT_ROOT / "farm_s4_counter"
WB_SAVE_DIR = CKPT_ROOT / "farm_s4_wB"

H2H_GAMES = 400
H2H_SEED_START = 110001
H2H_SEED_END = 110200
H2H_BATCH_SIZE = 256
H2H_FRAME_SKIP = 6
H2H_MAX_TICKS = 20000

BOT_MODE_DFA_REF = 26
BOT_MODE_GRANDMASTER = 21

# Canonical 20 baseline policies (matching logs/offside_farm_s3/payoff_20x20_lp.json)
BASELINE_20_MEMBERS: List[Dict[str, str]] = [
    {"name": "exp_r17a_self",     "role": "exploiter", "src": str(R17_WAVE_B_DIR / "exp_r17a_self.pt")},
    {"name": "exp_r17a_cross",    "role": "exploiter", "src": str(R17_WAVE_B_DIR / "exp_r17a_cross.pt")},
    {"name": "r17_s4_jugg_macro", "role": "main",      "src": str(R17_WAVE_B_DIR / "r17_s4_jugg_macro.pt")},
    {"name": "r17_s2_jugg_def",   "role": "main",      "src": str(R17_WAVE_B_DIR / "r17_s2_jugg_def.pt")},
    {"name": "r17_s1_gen",        "role": "main",      "src": str(R17_WAVE_B_DIR / "r17_s1_gen.pt")},
    {"name": "r17_s3_tempo_jugg", "role": "main",      "src": str(R17_WAVE_B_DIR / "r17_s3_tempo_jugg.pt")},
    {"name": "exp_r16_self",      "role": "exploiter", "src": str(R17_WAVE_B_DIR / "exp_r16_self.pt")},
    {"name": "r16_s6_counter_b",  "role": "main",      "src": str(R17_WAVE_B_DIR / "r16_s6_counter_b.pt")},
    {"name": "r16_s1_gen",        "role": "main",      "src": str(R17_WAVE_B_DIR / "r16_s1_gen.pt")},
    {"name": "r14_s2_jugg",       "role": "main",      "src": str(R17_WAVE_B_DIR / "r14_s2_jugg.pt")},
    {"name": "farm_s1_macro",     "role": "main",      "src": str(S2_CKPT_ROOT / "farm_s1_macro" / "ckpt_u1200.pt")},
    {"name": "farm_s2_combat",    "role": "main",      "src": str(S2_CKPT_ROOT / "farm_s2_combat" / "ckpt_u1000.pt")},
    {"name": "exp_farm2_self",    "role": "exploiter", "src": str(S2_CKPT_ROOT / "exp_farm2_self" / "latest.pt")},
    {"name": "exp_farm2_cross",   "role": "exploiter", "src": str(S2_CKPT_ROOT / "exp_farm2_cross" / "latest.pt")},
    {"name": "farm_wB_counter",   "role": "main",      "src": str(S2_CKPT_ROOT / "farm_wB_counter" / "ckpt_u900.pt")},
    {"name": "farm_s3_macro",     "role": "main",      "src": str(S3_CKPT_ROOT / "farm_s3_macro" / "ckpt_u1200.pt")},
    {"name": "farm_s3_combat",    "role": "main",      "src": str(S3_CKPT_ROOT / "farm_s3_combat" / "ckpt_u1100.pt")},
    {"name": "exp_farm3_self",    "role": "exploiter", "src": str(S3_CKPT_ROOT / "exp_farm3_self" / "latest.pt")},
    {"name": "exp_farm3_cross",   "role": "exploiter", "src": str(S3_CKPT_ROOT / "exp_farm3_cross" / "latest.pt")},
    {"name": "farm_s3_wB",        "role": "main",      "src": str(S3_CKPT_ROOT / "farm_s3_wB" / "ckpt_u1000.pt")},
]

BASELINE_20_NAMES: List[str] = [m["name"] for m in BASELINE_20_MEMBERS]


def _build_exact_20_weights(explicit: Mapping[str, float]) -> Dict[str, float]:
    unknown = [k for k in explicit if k not in BASELINE_20_NAMES]
    if unknown:
        raise ValueError(f"Unknown member(s) in weight spec: {unknown}")
    rem_names = [nm for nm in BASELINE_20_NAMES if nm not in explicit]
    exp_sum = sum(float(v) for v in explicit.values())
    rem_mass = 1.0 - exp_sum
    if rem_mass < -1e-9 or (rem_names and rem_mass <= 0.0):
        raise ValueError(f"Invalid explicit weight sum {exp_sum:.6f} with {len(rem_names)} remaining members")
    out: Dict[str, float] = {}
    per_rem = rem_mass / float(len(rem_names)) if rem_names else 0.0
    for nm in BASELINE_20_NAMES:
        out[nm] = float(explicit[nm]) if nm in explicit else float(per_rem)
    total = sum(out.values())
    out[BASELINE_20_NAMES[-1]] += (1.0 - total)
    assert abs(sum(out.values()) - 1.0) < 1e-12
    assert all(v > 0.0 for v in out.values())
    return out


# Step 4.2A Foundation (30% S3 Farm Mirrors, 30% M4 Mid-Table, 28% All-4 Farm Exps, 12% floor = 0.015 x 8)
FOUNDATION_20_WEIGHTS: Dict[str, float] = _build_exact_20_weights({
    "farm_s3_macro": 0.10, "farm_s3_combat": 0.10, "farm_s3_wB": 0.10,
    "r17_s1_gen": 0.08, "r16_s1_gen": 0.08, "r17_s3_tempo_jugg": 0.06,
    "exp_r16_self": 0.04, "r16_s6_counter_b": 0.04,
    "exp_farm3_cross": 0.09, "exp_farm2_cross": 0.09, "exp_farm3_self": 0.06, "exp_r17a_cross": 0.04,
})

# Step 4.2B Basin M: farm_s4_macro (30% S3 Mirrors, 34% M4 Mid-Table, 26% All-4 Exps, 10% floor = 0.0125 x 8)
MACRO_20_WEIGHTS: Dict[str, float] = _build_exact_20_weights({
    "farm_s3_macro": 0.10, "farm_s3_combat": 0.10, "farm_s3_wB": 0.10,
    "r17_s1_gen": 0.08, "r16_s1_gen": 0.08, "r17_s3_tempo_jugg": 0.07,
    "exp_r16_self": 0.06, "r16_s6_counter_b": 0.05,
    "exp_farm3_cross": 0.09, "exp_farm3_self": 0.06, "exp_farm2_cross": 0.06, "exp_r17a_cross": 0.05,
})

# Step 4.2B Basin T: farm_s4_tempo (36% Anti-Gen/Tempo, 31% All-4 Exps, 20% S3 Mirrors, 13% rest)
TEMPO_20_WEIGHTS: Dict[str, float] = _build_exact_20_weights({
    "r17_s1_gen": 0.12, "r16_s1_gen": 0.12, "r17_s3_tempo_jugg": 0.07, "r16_s6_counter_b": 0.05,
    "exp_farm2_cross": 0.10, "exp_farm3_cross": 0.10, "exp_farm3_self": 0.07, "exp_farm2_self": 0.04,
    "farm_s3_wB": 0.10, "farm_s3_macro": 0.05, "farm_s3_combat": 0.05,
    "exp_r17a_cross": 0.05, "exp_r16_self": 0.04,
})

# Step 4.2B Basin C: farm_s4_counter (42% All-4 Exps, 18% Anti-Gen, 20% S3 Mirrors, 20% rest = 0.06+0.05+9*0.01)
COUNTER_20_WEIGHTS: Dict[str, float] = _build_exact_20_weights({
    "exp_farm2_cross": 0.13, "exp_farm3_cross": 0.13, "exp_farm3_self": 0.11, "exp_farm2_self": 0.05,
    "r17_s1_gen": 0.09, "r16_s1_gen": 0.09,
    "farm_s3_wB": 0.12, "farm_s3_macro": 0.04, "farm_s3_combat": 0.04,
    "exp_r17a_cross": 0.06, "exp_r16_self": 0.05,
})

# Conditional Wave-B explicit floors (25-member pool)
S4_WAVE_B_FLOORS: Dict[str, float] = {
    "exp_farm4_cross": 0.18,
    "exp_farm4_self": 0.18,
    "exp_farm2_cross": 0.10,
    "exp_farm3_cross": 0.10,
    "r17_s1_gen": 0.08,
    "r16_s1_gen": 0.08,
    "exp_r17a_cross": 0.05,
    "farm_s4_macro": 0.04,
    "farm_s4_tempo": 0.04,
    "farm_s4_counter": 0.04,
}

S4_WAVE_A_MAINS = ("farm_s4_macro", "farm_s4_tempo", "farm_s4_counter")


# =============================================================================
# Core Utilities
# =============================================================================

def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    line = f"[{_utc_now()}][OffsideFarmS4] {msg}"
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


def _verify_env() -> str:
    sh = str(btdb_env.sim_hash(DATA_DIR, [OFFSIDE_MAP]))
    if sh != EXPECTED_SIM_HASH:
        raise RuntimeError(f"sim_hash mismatch: got {sh}, expected {EXPECTED_SIM_HASH}")
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    for req in (
        REPO_ROOT / OFFSIDE_MAP,
        REPO_ROOT / FORK_ARCHIVE_TRAIN,
        REPO_ROOT / FORK_ARCHIVE_EVAL,
        REPO_ROOT / V4_SPARRING_DIR,
        S3_PAYOFF_CACHE,
        S3_PAYOFF_20X20_LP,
        S3_CKPT_ROOT / "farm_s3_macro" / "ckpt_u1200.pt",
        S3_CKPT_ROOT / "farm_s3_combat" / "ckpt_u1100.pt",
        S3_CKPT_ROOT / "farm_s3_wB" / "ckpt_u500.pt",
        S3_CKPT_ROOT / "exp_farm3_cross" / "latest.pt",
    ):
        if not req.exists():
            raise FileNotFoundError(f"Missing required asset: {req}")
    for m in BASELINE_20_MEMBERS:
        if not Path(m["src"]).is_file():
            raise FileNotFoundError(f"Missing required baseline ckpt ({m['name']}): {m['src']}")
    return sh


def _copy_if_changed(src: Path, dst: Path) -> str:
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
    if not save_dir.is_dir():
        return 0.0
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
        _log(f"[DISK PRUNE] {save_dir.name}: freed {mb:.1f} MB (kept {sorted(keep_set)})")
    return mb


def reclaim_stage4_disk_space() -> None:
    """Reclaims disk space strictly inside checkpoints_offside_farm_s4/ via NTFS hardlinks & intermediate pruning."""
    _prune_ckpt_dir(FOUNDATION_SAVE_DIR, ("ckpt_u400.pt", "ckpt_u700.pt"))
    _prune_ckpt_dir(MACRO_SAVE_DIR, ("ckpt_u400.pt", "ckpt_u700.pt", "ckpt_u1200.pt"))
    if (TEMPO_SAVE_DIR / "ckpt_u1050.pt").is_file():
        _prune_ckpt_dir(TEMPO_SAVE_DIR, ("ckpt_u400.pt", "ckpt_u550.pt", "ckpt_u1050.pt"))
    elif (TEMPO_SAVE_DIR / "ckpt_u900.pt").is_file():
        _prune_ckpt_dir(TEMPO_SAVE_DIR, ("ckpt_u400.pt", "ckpt_u550.pt", "ckpt_u900.pt"))
    if (COUNTER_SAVE_DIR / "ckpt_u1000.pt").is_file():
        _prune_ckpt_dir(COUNTER_SAVE_DIR, ("ckpt_u400.pt", "ckpt_u500.pt", "ckpt_u1000.pt"))
    for ename in ("exp_farm4_self", "exp_farm4_cross"):
        if (CKPT_ROOT / ename / "latest.pt").is_file():
            _prune_ckpt_dir(CKPT_ROOT / ename, ("latest.pt",))
    if (WB_SAVE_DIR / "ckpt_u950.pt").is_file():
        _prune_ckpt_dir(WB_SAVE_DIR, ("ckpt_u450.pt", "ckpt_u950.pt"))
    if LEAGUE_20_DIR.is_dir():
        for m in BASELINE_20_MEMBERS:
            _copy_if_changed(Path(m["src"]), LEAGUE_20_DIR / f"{m['name']}.pt")


def _run_cmd(cmd: Sequence[str], *, desc: str, log_path: Optional[Path] = None) -> float:
    cmd_list = [str(c) for c in cmd]
    _log(f"[CMD] {desc}: {' '.join(cmd_list)}")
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
    _log(f"[CMD DONE] {desc} -> rc={rc} ({dt:.1f}s)")
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {desc}")
    return dt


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


# =============================================================================
# M5d Stress Probe (R18-R28 BRF+ZOMG Archive vs DfaRef / Grandmaster)
# =============================================================================

@torch.no_grad()
def eval_m5d_bot_forks(
    ckpt_path: Path,
    *,
    bot_mode: int,
    bot_label: str,
    n_games: int,
    out_stem: str,
    seed: int = 45001,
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
    snaps, _ = select_stratified_fork_snaps(str(REPO_ROOT / FORK_ARCHIVE_EVAL), n_even, seed=seed)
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
        "archive": FORK_ARCHIVE_EVAL,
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
    seed: int = 46001,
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
        digest = _copy_if_changed(src, dst)
        pop.append({
            "name": m["name"],
            "role": m["role"],
            "path": str(src.resolve()),
            "league_path": dst.as_posix(),
            "sha256": digest,
        })
    return pop


def _import_s3_20x20_cache(
    members_20: Sequence[Mapping[str, Any]],
    dst_cache: PayoffMatrixCache,
    sim_hash: str,
) -> int:
    src_cache = PayoffMatrixCache(S3_PAYOFF_CACHE)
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


def _ensure_league_20_and_cache(sim_hash: str) -> Tuple[List[Dict[str, Any]], PayoffMatrixCache, np.ndarray, Dict[Any, Any]]:
    pop_20 = _populate_league(BASELINE_20_MEMBERS, LEAGUE_20_DIR, clean=False)
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    n_imp = _import_s3_20x20_cache(pop_20, cache, sim_hash)
    if n_imp > 0:
        _log(f"[League 20] Imported {n_imp} verified 400g pairs from Stage-3 payoff cache.")
    shas_20 = [m["sha256"] for m in pop_20]
    miss = cache.missing_pairs(shas_20, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if miss:
        raise RuntimeError(f"Baseline 20x20 matrix missing {len(miss)} pairs: {miss[:5]}")
    M_20, _, _ = cache.build_matrix(shas_20, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_20 = cache.build_cells_map(shas_20, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    return pop_20, cache, M_20, cells_20


def _export_20_train_meta(
    pop_20: Sequence[Mapping[str, Any]],
    M_20: np.ndarray,
    cells_20: Mapping[Any, Any],
    weights_by_name: Mapping[str, float],
    out_path: Path,
    phase: str,
    sim_hash: str,
) -> Path:
    names_20 = [str(m["name"]) for m in pop_20]
    w_arr = np.array([float(weights_by_name[nm]) for nm in names_20], dtype=np.float64)
    assert abs(float(w_arr.sum()) - 1.0) < 1e-9, f"{phase} weights sum={w_arr.sum()}"
    assert np.all(w_arr > 0.0), f"{phase} has non-positive weight"
    eff_sup = float(1.0 / np.sum(np.square(w_arr)))
    export_v5_payoff_json(
        out_path,
        names_20,
        w_arr,
        M_20,
        meta={
            "phase": phase,
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": "explicit_stage4_orthogonal_train_meta",
            "paths": {str(m["name"]): str(m["league_path"]) for m in pop_20},
            "roles": {str(m["name"]): str(m["role"]) for m in pop_20},
            "cells": cells_20,
            "eff_support": round(eff_sup, 4),
        },
    )
    _log(
        f"[{phase}] sum={w_arr.sum():.6f} eff_sup={eff_sup:.2f} | "
        + ", ".join(f"{nm}={100.0 * weights_by_name[nm]:.2f}%" for nm in names_20 if weights_by_name[nm] >= 0.03)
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


def _solve_and_export_lp(
    pop: Sequence[Mapping[str, Any]],
    cache: PayoffMatrixCache,
    sim_hash: str,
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
    elig_farm_mains = [i for i, m in enumerate(pop) if str(m["role"]) == "main" and str(m["name"]).startswith("farm_")]
    elig_s4_mains = [i for i, m in enumerate(pop) if str(m["role"]) == "main" and str(m["name"]).startswith("farm_s4_")]

    dm = solve_restricted_minimax_deploy(M, eligible_indices=elig_all_mains, names=names)
    dm_farm = solve_restricted_minimax_deploy(M, eligible_indices=elig_farm_mains, names=names)
    dm_s4 = solve_restricted_minimax_deploy(M, eligible_indices=elig_s4_mains, names=names) if elig_s4_mains else None
    sym_nash = solve_symmetric_nash(M, n_boot=0)

    farm_share_pct = 100.0 * sum(
        float(w) for nm, w in dm["weights_by_name"].items() if str(nm).startswith("farm_")
    )
    s4_farm_share_pct = 100.0 * sum(
        float(w) for nm, w in dm["weights_by_name"].items() if str(nm).startswith("farm_s4_")
    )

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
            "farming_deploy_share_pct": round(farm_share_pct, 4),
            "s4_farming_deploy_share_pct": round(s4_farm_share_pct, 4),
            "farming_only_lp": {
                "minimax_attacker_wr_pct": round(100.0 * float(dm_farm["minimax_attacker_wr"]), 4),
                "worst_attacker_name": str(dm_farm["worst_attacker_name"]),
                "eff_support": round(float(dm_farm["eff_support"]), 4),
                "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm_farm["weights_by_name"].items() if v > 1e-4},
            },
            "s4_only_lp": (
                {
                    "minimax_attacker_wr_pct": round(100.0 * float(dm_s4["minimax_attacker_wr"]), 4),
                    "worst_attacker_name": str(dm_s4["worst_attacker_name"]),
                    "eff_support": round(float(dm_s4["eff_support"]), 4),
                    "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm_s4["weights_by_name"].items() if v > 1e-4},
                }
                if dm_s4 is not None else None
            ),
        },
        deploy_minimax=dm,
    )
    _log(
        f"[{phase}] Exact LP ({len(pop)}x{len(pop)}, {len(elig_all_mains)} mains): "
        f"minimax_att_wr={100.0 * dm['minimax_attacker_wr']:.2f}% (worst={dm['worst_attacker_name']}, "
        f"eff_sup={dm['eff_support']:.2f}, FarmShare={farm_share_pct:.2f}%, S4Share={s4_farm_share_pct:.2f}%) | "
        f"FarmOnlyLP={100.0 * dm_farm['minimax_attacker_wr']:.2f}% (worst={dm_farm['worst_attacker_name']}, "
        f"eff_sup={dm_farm['eff_support']:.2f})\n"
        f"  Deploy Weights: "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm["weights_by_name"].items() if v > 1e-4)
    )
    return {
        "names": names,
        "minimax_attacker_wr_pct": round(100.0 * float(dm["minimax_attacker_wr"]), 4),
        "worst_attacker_name": str(dm["worst_attacker_name"]),
        "eff_support": round(float(dm["eff_support"]), 4),
        "farming_deploy_share_pct": round(farm_share_pct, 4),
        "s4_farming_deploy_share_pct": round(s4_farm_share_pct, 4),
        "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm["weights_by_name"].items()},
        "attacker_wrs_pct": {k: round(100.0 * float(v), 4) for k, v in dm["attacker_wr_by_name"].items()},
        "farming_only_lp": {
            "minimax_attacker_wr_pct": round(100.0 * float(dm_farm["minimax_attacker_wr"]), 4),
            "worst_attacker_name": str(dm_farm["worst_attacker_name"]),
            "eff_support": round(float(dm_farm["eff_support"]), 4),
            "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm_farm["weights_by_name"].items() if v > 1e-4},
            "attacker_wrs_pct": {k: round(100.0 * float(v), 4) for k, v in dm_farm["attacker_wr_by_name"].items()},
        },
        "s4_only_lp": (
            {
                "minimax_attacker_wr_pct": round(100.0 * float(dm_s4["minimax_attacker_wr"]), 4),
                "worst_attacker_name": str(dm_s4["worst_attacker_name"]),
                "eff_support": round(float(dm_s4["eff_support"]), 4),
                "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm_s4["weights_by_name"].items() if v > 1e-4},
            }
            if dm_s4 is not None else None
        ),
        "symmetric_nash": sym_nash.to_dict(names),
        "payoff_json": str(out_json),
    }


def _parse_dagger_metrics(log_path: Path) -> Dict[str, Any]:
    if not log_path.is_file():
        return {}
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    dagger_lines = [ln for ln in lines if "[DAGGER " in ln]
    if not dagger_lines:
        return {}
    first = dagger_lines[0]
    last = dagger_lines[-1]

    def _extract_leak(ln: str) -> Optional[str]:
        m = re.search(r"SubBrfP2Leak=\s*([0-9.]+%|n/a)", ln)
        return m.group(1) if m else None

    out: Dict[str, Any] = {
        "first_line": first,
        "final_line": last,
        "sub_brf_p2_leak_start": _extract_leak(first),
        "sub_brf_p2_leak_final": _extract_leak(last),
    }
    m_acc = re.search(r"Acc\(all/nw/ptr/cand\)=\s*([0-9.]+)/\s*([0-9.]+)/\s*([0-9.]+)/\s*([0-9.]+)%", last)
    if m_acc:
        out["acc_all_pct"] = float(m_acc.group(1))
        out["acc_nw_pct"] = float(m_acc.group(2))
        out["acc_ptr_pct"] = float(m_acc.group(3))
        out["acc_cand_pct"] = float(m_acc.group(4))
    m_fg = re.search(r"Acc\(FarmUpg/GZ\)=\s*([0-9.]+%|n/a)/\s*([0-9.]+%|n/a)", last)
    if m_fg:
        out["acc_farm_upg"] = m_fg.group(1)
        out["acc_gz"] = m_fg.group(2)
    m_vf = re.search(r"VF_BCE=([0-9.]+)", last)
    if m_vf:
        out["vf_bce"] = float(m_vf.group(1))
    m_rwr = re.search(r"RollWR=\s*([0-9.]+)%", last)
    if m_rwr:
        out["roll_wr_pct"] = float(m_rwr.group(1))
    return out


# =============================================================================
# Step 4.1 — 0-1-Free Class-Weighted DAgger v4 (`v5_farm_seed_v4.pt`)
# =============================================================================

def run_step_4_1(sim_hash: str) -> Dict[str, Any]:
    tag = "step_4_1_seed_v4"
    if _is_done(tag) and SEED_V4_CKPT.is_file() and (LOG_ROOT / "seed_v4_fast.json").is_file():
        _log("[Step 4.1] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 4.1: 0-1-Free Class-Weighted DAgger v4 -> v5_farm_seed_v4.pt (mode=34, 350u) ===")
    opp_ckpts = [
        str(R17_WAVE_B_DIR / "exp_r17a_cross.pt"),
        str(R17_WAVE_B_DIR / "r17_s1_gen.pt"),
        str(R17_WAVE_B_DIR / "r17_s3_tempo_jugg.pt"),
        str(R17_WAVE_B_DIR / "r16_s1_gen.pt"),
        str(S3_CKPT_ROOT / "exp_farm3_cross" / "latest.pt"),
        str(S3_CKPT_ROOT / "farm_s3_combat" / "ckpt_u1100.pt"),
    ]
    log_file = LOG_ROOT / "step4_1_dagger_v4.log"
    if not SEED_V4_CKPT.is_file():
        dt = _run_cmd(
            [
                PY_EXE, "rl/clone_v4_to_v5.py",
                "--teacher-mode", "dfa_ref",
                "--map-summary-dim", "48",
                "--map-paths", OFFSIDE_MAP,
                "--mode", "34",
                "--nonwait-weight", "3.0",
                "--macro-verb-weight", "8.0",
                "--upg-p2-farm-ptr-weight", "4.0",
                "--label-smooth", "0.005",
                "--label-smooth-wait-only",
                "--fork-archive", FORK_ARCHIVE_TRAIN,
                "--fork-prob", "0.35",
                "--fork-include-bots",
                "--fork-burnin", "12",
                "--opp-v5-ckpts", *opp_ckpts,
                "--allow-hash-mismatch",
                "--num-envs", "512",
                "--rollout-steps", "128",
                "--updates", "350",
                "--epochs", "3",
                "--minibatches", "8",
                "--beta-start", "1.0",
                "--beta-end", "0.10",
                "--lr", "1.5e-3",
                "--lr-end", "1.5e-4",
                "--sim2real",
                "--wait1-only",
                "--disable-reserve",
                "--seed", "442",
                "--log-every", "10",
                "--save-every", "50",
                "--tag", "v5_farm_seed_v4",
                "--out", str(SEED_V4_CKPT),
                "--log-file", str(log_file),
            ],
            desc="Step 4.1 0-1-Free Class-Weighted DAgger v4 -> v5_farm_seed_v4.pt",
        )
    else:
        dt = 0.0
        _log(f"[Step 4.1] Reusing existing {SEED_V4_CKPT}")

    dagger_m = _parse_dagger_metrics(log_file)
    seed_rep = eval_offside_suite(SEED_V4_CKPT, "seed", "seed_v4_seed")
    fast_rep = eval_offside_suite(SEED_V4_CKPT, "fast", "seed_v4_fast")
    fast_sum = _extract_fast_summary(fast_rep)
    seed_m1 = seed_rep["modules"]["m1_farming_telemetry"]["pooled_full_games"]
    m5d_res = eval_m5d_bot_forks(
        SEED_V4_CKPT,
        bot_mode=BOT_MODE_DFA_REF,
        bot_label="DfaRef",
        n_games=100,
        out_stem="seed_v4_m5d_dfaref_100g",
        seed=45101,
    )

    info = {
        "sim_hash": sim_hash,
        "ckpt": str(SEED_V4_CKPT),
        "dagger_elapsed_s": round(dt, 1),
        "dagger_metrics": dagger_m,
        "seed_gate_passed": int(seed_rep["gates"]["seed_gate"]["passed_count"]),
        "seed_gate_total": int(seed_rep["gates"]["seed_gate"]["total_count"]),
        "seed_m1": {
            "early_farm_pct": float(seed_m1["early_farm_pct"]),
            "max_20_plus": float(seed_m1["max_20_plus"]),
            "conv_ratio": float(seed_m1["conv_ratio"]),
            "upg_farm_p1": float(seed_m1["upg_farm_p1"]),
            "first_20_r": seed_m1["mean_first_20_round_r8"],
            "peak_30_r18": seed_m1["peak_30_plus_r18"],
        },
        "fast_summary": fast_sum,
        "m5d_dfaref_100g": {
            "wdl": m5d_res["wdl"],
            "wr_pct": m5d_res["wr_pct"],
            "paired_ci95_pct": m5d_res["paired_ci95_pct"],
            "seat_skew_pp": m5d_res["seat_skew_pp"],
            "gz_per_g": m5d_res["telemetry"]["gz_per_g"],
            "smfc_per_g": m5d_res["telemetry"]["smfc_per_g"],
            "peak_30_r18": m5d_res["telemetry"]["peak_30_plus_r18"],
            "peak_42_r22": m5d_res["telemetry"]["peak_42_brf_r22"],
            "net_brf": m5d_res["telemetry"]["net_new_42_brf"],
        },
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 4.2A — Stage-4 Macro-Republic Foundation (`farm_s4_foundation`, 700u)
# =============================================================================

def run_step_4_2a(sim_hash: str) -> Dict[str, Any]:
    tag = "step_4_2a_foundation"
    if _is_done(tag) and (FOUNDATION_SAVE_DIR / "ckpt_u700.pt").is_file():
        _log("[Step 4.2A] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 4.2A: Stage-4 Macro-Republic Foundation (farm_s4_foundation, 700u, T=256, mode=34, maxR=18) ===")
    pop_20, _, M_20, cells_20 = _ensure_league_20_and_cache(sim_hash)
    meta_json = _export_20_train_meta(
        pop_20, M_20, cells_20, FOUNDATION_20_WEIGHTS,
        LOG_ROOT / "foundation_train_meta.json",
        "offside_farm_s4_foundation_train_meta",
        sim_hash,
    )

    if not (FOUNDATION_SAVE_DIR / "ckpt_u700.pt").is_file():
        log_file = LOG_ROOT / "farm_s4_foundation.log"
        dt = _run_cmd(
            [
                PY_EXE, "rl/train_v5.py",
                "--map-paths", OFFSIDE_MAP,
                "--map-summary-dim", "48",
                "--init-ckpt", str(SEED_V4_CKPT),
                "--save-dir", str(FOUNDATION_SAVE_DIR),
                "--run-name", "farm_s4_foundation",
                "--league-dir", str(LEAGUE_20_DIR),
                "--league-frac", "0.72",
                "--pfsp-mode", "nash_adapt",
                "--payoff-json", str(meta_json),
                "--pfsp-k-sim", "8",
                "--pfsp-switch-every", "3",
                "--no-dual-selfplay",
                "--v4-league-dir", V4_SPARRING_DIR,
                "--v4-league-frac", "0.125",
                "--v4-allow-hash-mismatch",
                "--mode", "34",
                "--shaping", "0.0",
                "--sim2real",
                "--search-every", "0",
                "--wait1-only",
                "--disable-reserve",
                "--allow-hash-mismatch",
                "--num-envs", "512",
                "--rollout-steps", "256",
                "--updates", "700",
                "--ppo-epochs", "2",
                "--minibatches", "8",
                "--critic-warmup-updates", "40",
                "--lr", "1.1e-4",
                "--lr-end", "4e-5",
                "--critic-lr", "3e-4",
                "--ent-coef", "0.0022",
                "--ent-coef-end", "0.0005",
                "--sub-ent-mult", "0.05",
                "--clip-coef", "0.15",
                "--target-kl", "0.015",
                "--gamma", "1.0",
                "--gae-lambda", "0.998",
                "--kl-anchor-ckpt", str(SEED_V4_CKPT),
                "--kl-anchor-coef", "0.040",
                "--kl-anchor-coef-end", "0.015",
                "--kl-anchor-anneal-end", "700",
                "--kl-anchor-max-round", "18",
                "--kl-anchor-nonwait-mult", "8.0",
                "--fork-archive", FORK_ARCHIVE_TRAIN,
                "--fork-prob", "0.25",
                "--fork-prob-end", "0.15",
                "--fork-anneal-start", "200",
                "--fork-anneal-end", "650",
                "--fork-schedule", "linear",
                "--fork-include-bots",
                "--fork-burnin", "12",
                "--log-every", "10",
                "--save-every", "100",
                "--seed", "4101",
                "--log-file", str(log_file),
            ],
            desc="Step 4.2A Train farm_s4_foundation (700u, T=256, mode=34, maxR=18)",
        )
        _prune_ckpt_dir(FOUNDATION_SAVE_DIR, ("ckpt_u400.pt", "ckpt_u700.pt"))
    else:
        dt = 0.0
        _log("[Step 4.2A] ckpt_u700.pt already exists; running any missing probes.")

    exp_f2x = S2_CKPT_ROOT / "exp_farm2_cross" / "latest.pt"
    exp_f3x = S3_CKPT_ROOT / "exp_farm3_cross" / "latest.pt"
    probes: Dict[str, Any] = {}
    for u in (400, 700):
        ck = FOUNDATION_SAVE_DIR / f"ckpt_u{u}.pt"
        rep = eval_offside_suite(ck, "fast", f"foundation_u{u:04d}_fast")
        fs = _extract_fast_summary(rep)
        h2 = eval_probe_h2h_100g(
            ck, exp_f2x, opp_label="exp_farm2_cross",
            out_stem=f"foundation_u{u:04d}_vs_exp_farm2_cross_100g",
            sim_hash=sim_hash, seed=46100 + u,
        )
        h3 = eval_probe_h2h_100g(
            ck, exp_f3x, opp_label="exp_farm3_cross",
            out_stem=f"foundation_u{u:04d}_vs_exp_farm3_cross_100g",
            sim_hash=sim_hash, seed=46200 + u,
        )
        probes[f"u{u}"] = {
            **fs,
            "vs_exp_farm2_cross_wr": float(h2["wr_pct"]),
            "vs_exp_farm2_cross_wdl": h2["wdl"],
            "vs_exp_farm3_cross_wr": float(h3["wr_pct"]),
            "vs_exp_farm3_cross_wdl": h3["wdl"],
        }

    p400, p700 = probes["u400"], probes["u700"]
    u700_degraded = (
        (p700["max_20_plus"] < 0.85 * p400["max_20_plus"] and p700["max_20_plus"] < 1.80)
        or (p700["early_farm_pct"] < 85.0 and p400["early_farm_pct"] >= 90.0)
    )
    if u700_degraded and p400["dfa_ref_wr"] >= 70.0:
        best_u = 400
        reason = f"u700 degraded on farming; selecting ckpt_u400.pt"
    else:
        best_u = 700
        reason = f"u700 retained strong macro-republic foundation (EF={p700['early_farm_pct']:.1f}%, Max20={p700['max_20_plus']:.2f})"

    best_ckpt = FOUNDATION_SAVE_DIR / f"ckpt_u{best_u}.pt"
    info = {
        "sim_hash": sim_hash,
        "train_elapsed_s": round(dt, 1),
        "train_meta_json": str(meta_json),
        "probes": probes,
        "best_foundation_u": best_u,
        "best_foundation_ckpt": str(best_ckpt.resolve()),
        "best_foundation_max20": float(probes[f"u{best_u}"]["max_20_plus"]),
        "selection_reason": reason,
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 4.2B — 3 Orthogonal Wave-A Farming Mains (`macro`, `tempo`, `counter`)
# =============================================================================

def _run_wave_a_main(
    *,
    sim_hash: str,
    run_name: str,
    tag: str,
    save_dir: Path,
    init_ckpt: Path,
    kl_anchor_ckpt: Path,
    weights_20: Mapping[str, float],
    meta_filename: str,
    mode: int,
    league_frac: float,
    v4_league_frac: float,
    updates: int,
    lr: str,
    lr_end: str,
    ent_coef: str,
    ent_coef_end: str,
    kl_coef: str,
    kl_anneal_end: int,
    kl_max_round: int,
    kl_nw_mult: str,
    fork_prob: str,
    fork_prob_end: str,
    fork_anneal_end: int,
    save_every: int,
    probe_updates: Sequence[int],
    seed: int,
    probe_seed_base: int,
) -> Dict[str, Any]:
    final_ckpt = save_dir / f"ckpt_u{updates}.pt"
    if _is_done(tag) and final_ckpt.is_file():
        _log(f"[Step 4.2B {run_name}] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log(
        f"=== STEP 4.2B {run_name}: {updates}u, T=256, mode={mode}, "
        f"KLA {kl_coef}->0@U{kl_anneal_end} (maxR={kl_max_round}, nw={kl_nw_mult}), "
        f"{updates - kl_anneal_end}u Pure-RL Tail ==="
    )
    pop_20, _, M_20, cells_20 = _ensure_league_20_and_cache(sim_hash)
    meta_json = _export_20_train_meta(
        pop_20, M_20, cells_20, weights_20,
        LOG_ROOT / meta_filename,
        f"offside_farm_s4_{run_name}_train_meta",
        sim_hash,
    )

    if not final_ckpt.is_file():
        log_file = LOG_ROOT / f"{run_name}.log"
        resume_ck: Optional[Path] = None
        resume_u = 0
        if save_dir.is_dir():
            for cand in save_dir.glob("ckpt_u*.pt"):
                m_u = re.match(r"^ckpt_u(\d+)\.pt$", cand.name)
                if m_u:
                    u_val = int(m_u.group(1))
                    if 0 < u_val < updates and u_val > resume_u:
                        resume_u = u_val
                        resume_ck = cand

        if resume_ck is not None:
            rem_updates = updates - resume_u
            frac_done = float(resume_u) / float(updates)
            lr0, lr1 = float(lr), float(lr_end)
            e0, e1 = float(ent_coef), float(ent_coef_end)
            eff_lr = f"{lr0 + frac_done * (lr1 - lr0):.6g}"
            eff_ent = f"{e0 + frac_done * (e1 - e0):.6g}"
            eff_kla = "0.0" if resume_u >= kl_anneal_end else kl_coef
            eff_fp = fork_prob_end if resume_u >= fork_anneal_end else fork_prob
            eff_save_every = rem_updates if resume_u >= kl_anneal_end else min(save_every, rem_updates)
            _log(
                f"[RESUME {run_name}] Resuming from {resume_ck.name} (U{resume_u}->{updates}, "
                f"rem={rem_updates}u, lr={eff_lr}->{lr_end}, ent={eff_ent}->{ent_coef_end}, kla={eff_kla})"
            )
            cmd_train = [
                PY_EXE, "rl/train_v5.py",
                "--map-paths", OFFSIDE_MAP,
                "--map-summary-dim", "48",
                "--init-ckpt", str(resume_ck),
                "--resume",
                "--save-dir", str(save_dir),
                "--run-name", run_name,
                "--league-dir", str(LEAGUE_20_DIR),
                "--league-frac", str(league_frac),
                "--pfsp-mode", "nash_adapt",
                "--payoff-json", str(meta_json),
                "--pfsp-k-sim", "8",
                "--pfsp-switch-every", "3",
                "--no-dual-selfplay",
                "--v4-league-dir", V4_SPARRING_DIR,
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
                "--updates", str(rem_updates),
                "--ppo-epochs", "2",
                "--minibatches", "8",
                "--critic-warmup-updates", "0",
                "--lr", eff_lr,
                "--lr-end", lr_end,
                "--critic-lr", "3e-4",
                "--ent-coef", eff_ent,
                "--ent-coef-end", ent_coef_end,
                "--sub-ent-mult", "0.05",
                "--clip-coef", "0.15",
                "--target-kl", "0.015",
                "--gamma", "1.0",
                "--gae-lambda", "0.998",
                "--kl-anchor-coef", eff_kla,
                "--fork-archive", FORK_ARCHIVE_TRAIN,
                "--fork-prob", eff_fp,
                "--fork-prob-end", fork_prob_end,
                "--fork-anneal-start", "0",
                "--fork-anneal-end", str(rem_updates),
                "--fork-schedule", "linear",
                "--fork-include-bots",
                "--fork-burnin", "12",
                "--log-every", "10",
                "--save-every", str(eff_save_every),
                "--seed", str(seed + resume_u),
                "--log-file", str(log_file),
            ]
            if float(eff_kla) > 0.0:
                cmd_train.extend([
                    "--kl-anchor-ckpt", str(kl_anchor_ckpt),
                    "--kl-anchor-coef-end", "0.0",
                    "--kl-anchor-anneal-end", str(max(1, kl_anneal_end - resume_u)),
                    "--kl-anchor-max-round", str(kl_max_round),
                    "--kl-anchor-nonwait-mult", kl_nw_mult,
                ])
            dt = _run_cmd(cmd_train, desc=f"Step 4.2B Resume {run_name} (U{resume_u}->{updates}, mode={mode})")
        else:
            dt = _run_cmd(
                [
                    PY_EXE, "rl/train_v5.py",
                    "--map-paths", OFFSIDE_MAP,
                    "--map-summary-dim", "48",
                    "--init-ckpt", str(init_ckpt),
                    "--save-dir", str(save_dir),
                    "--run-name", run_name,
                    "--league-dir", str(LEAGUE_20_DIR),
                    "--league-frac", str(league_frac),
                    "--pfsp-mode", "nash_adapt",
                    "--payoff-json", str(meta_json),
                    "--pfsp-k-sim", "8",
                    "--pfsp-switch-every", "3",
                    "--no-dual-selfplay",
                    "--v4-league-dir", V4_SPARRING_DIR,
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
                    "--critic-warmup-updates", "40",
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
                    "--kl-anchor-nonwait-mult", kl_nw_mult,
                    "--fork-archive", FORK_ARCHIVE_TRAIN,
                    "--fork-prob", fork_prob,
                    "--fork-prob-end", fork_prob_end,
                    "--fork-anneal-start", "200",
                    "--fork-anneal-end", str(fork_anneal_end),
                    "--fork-schedule", "linear",
                    "--fork-include-bots",
                    "--fork-burnin", "12",
                    "--log-every", "10",
                    "--save-every", str(save_every),
                    "--seed", str(seed),
                    "--log-file", str(log_file),
                ],
                desc=f"Step 4.2B Train {run_name} ({updates}u, T=256, mode={mode})",
            )
        _prune_ckpt_dir(save_dir, [f"ckpt_u{u}.pt" for u in probe_updates])
    else:
        dt = 0.0
        _log(f"[Step 4.2B {run_name}] {final_ckpt.name} already exists; running any missing probes.")

    exp_f2x = S2_CKPT_ROOT / "exp_farm2_cross" / "latest.pt"
    exp_f3x = S3_CKPT_ROOT / "exp_farm3_cross" / "latest.pt"
    probes: Dict[str, Any] = {}
    for u in probe_updates:
        ck = save_dir / f"ckpt_u{u}.pt"
        rep = eval_offside_suite(ck, "fast", f"{run_name}_u{u:04d}_fast")
        fs = _extract_fast_summary(rep)
        h2 = eval_probe_h2h_100g(
            ck, exp_f2x, opp_label="exp_farm2_cross",
            out_stem=f"{run_name}_u{u:04d}_vs_exp_farm2_cross_100g",
            sim_hash=sim_hash, seed=probe_seed_base + u,
        )
        h3 = eval_probe_h2h_100g(
            ck, exp_f3x, opp_label="exp_farm3_cross",
            out_stem=f"{run_name}_u{u:04d}_vs_exp_farm3_cross_100g",
            sim_hash=sim_hash, seed=probe_seed_base + 5000 + u,
        )
        probes[f"u{u}"] = {
            **fs,
            "vs_exp_farm2_cross_wr": float(h2["wr_pct"]),
            "vs_exp_farm2_cross_wdl": h2["wdl"],
            "vs_exp_farm3_cross_wr": float(h3["wr_pct"]),
            "vs_exp_farm3_cross_wdl": h3["wdl"],
        }
        ps = probes[f"u{u}"]
        _log(
            f"[{run_name} U{u}] Fast={ps['fast_passed']}/{ps['fast_total']} | "
            f"EF={ps['early_farm_pct']:.1f}% Max20={ps['max_20_plus']:.2f} Conv={ps['conv_ratio']:.3f} "
            f"1st20={ps['first_20_r']:.2f}R Peak30={ps['peak_30_r18']:.2f} | "
            f"DfaRef={ps['dfa_ref_wr']:.1f}% R13={ps['r13_pun_wr']:.1f}% | "
            f"M4={ps['m4_mean_wr']:.1f}% (F={ps['m4_farmed_wr']:.1f}%, {ps['m4_farmed_rate']:.0f}%) | "
            f"vs_F2X={ps['vs_exp_farm2_cross_wr']:.1f}% vs_F3X={ps['vs_exp_farm3_cross_wr']:.1f}%"
        )

    p_kla0 = probes[f"u{kl_anneal_end}"]
    p_fin = probes[f"u{updates}"]
    m20_base = max(float(p_kla0["max_20_plus"]), 1e-6)
    tail_drift_pct = 100.0 * (float(p_fin["max_20_plus"]) - m20_base) / m20_base

    info = {
        "sim_hash": sim_hash,
        "run_name": run_name,
        "init_ckpt": str(init_ckpt),
        "kl_anchor_ckpt": str(kl_anchor_ckpt),
        "train_meta_json": str(meta_json),
        "train_elapsed_s": round(dt, 1),
        "final_ckpt": str(final_ckpt.resolve()),
        "kla0_update": kl_anneal_end,
        "final_update": updates,
        "tail_max20_drift_pct": round(tail_drift_pct, 2),
        "probes": probes,
    }
    _log(
        f"[{run_name} TAIL DELTA U{kl_anneal_end}->U{updates}] "
        f"Max20: {p_kla0['max_20_plus']:.3f}->{p_fin['max_20_plus']:.3f} ({tail_drift_pct:+.1f}%) | "
        f"EF: {p_kla0['early_farm_pct']:.1f}%->{p_fin['early_farm_pct']:.1f}% | "
        f"Conv: {p_kla0['conv_ratio']:.3f}->{p_fin['conv_ratio']:.3f} | "
        f"Peak30: {p_kla0['peak_30_r18']:.2f}->{p_fin['peak_30_r18']:.2f} | "
        f"M4: {p_kla0['m4_mean_wr']:.1f}%->{p_fin['m4_mean_wr']:.1f}%"
    )
    _mark_done(tag, info)
    return info


def run_step_4_2b_macro(sim_hash: str) -> Dict[str, Any]:
    f_info = _read_json(_done_path("step_4_2a_foundation"))
    best_f = Path(str(f_info["best_foundation_ckpt"]))
    return _run_wave_a_main(
        sim_hash=sim_hash,
        run_name="farm_s4_macro",
        tag="step_4_2b_farm_s4_macro",
        save_dir=MACRO_SAVE_DIR,
        init_ckpt=best_f,
        kl_anchor_ckpt=best_f,
        weights_20=MACRO_20_WEIGHTS,
        meta_filename="meta_s4_macro.json",
        mode=34,
        league_frac=0.78,
        v4_league_frac=0.09375,
        updates=1200,
        lr="9e-5",
        lr_end="3e-5",
        ent_coef="0.0020",
        ent_coef_end="0.0004",
        kl_coef="0.032",
        kl_anneal_end=700,
        kl_max_round=18,
        kl_nw_mult="6.0",
        fork_prob="0.25",
        fork_prob_end="0.15",
        fork_anneal_end=900,
        save_every=100,
        probe_updates=(400, 700, 1200),
        seed=4201,
        probe_seed_base=46300,
    )


def run_step_4_2b_tempo(sim_hash: str) -> Dict[str, Any]:
    f_info = _read_json(_done_path("step_4_2a_foundation"))
    best_f = Path(str(f_info["best_foundation_ckpt"]))
    return _run_wave_a_main(
        sim_hash=sim_hash,
        run_name="farm_s4_tempo",
        tag="step_4_2b_farm_s4_tempo",
        save_dir=TEMPO_SAVE_DIR,
        init_ckpt=S3_CKPT_ROOT / "farm_s3_macro" / "ckpt_u1200.pt",
        kl_anchor_ckpt=best_f,
        weights_20=TEMPO_20_WEIGHTS,
        meta_filename="meta_s4_tempo.json",
        mode=34,
        league_frac=0.80,
        v4_league_frac=0.0625,
        updates=1050,
        lr="1.0e-4",
        lr_end="3.5e-5",
        ent_coef="0.0022",
        ent_coef_end="0.0005",
        kl_coef="0.030",
        kl_anneal_end=550,
        kl_max_round=16,
        kl_nw_mult="6.0",
        fork_prob="0.25",
        fork_prob_end="0.15",
        fork_anneal_end=750,
        save_every=50,
        probe_updates=(400, 550, 1050),
        seed=4302,
        probe_seed_base=46400,
    )


def run_step_4_2b_counter(sim_hash: str) -> Dict[str, Any]:
    f_info = _read_json(_done_path("step_4_2a_foundation"))
    best_f = Path(str(f_info["best_foundation_ckpt"]))
    return _run_wave_a_main(
        sim_hash=sim_hash,
        run_name="farm_s4_counter",
        tag="step_4_2b_farm_s4_counter",
        save_dir=COUNTER_SAVE_DIR,
        init_ckpt=S3_CKPT_ROOT / "farm_s3_wB" / "ckpt_u500.pt",
        kl_anchor_ckpt=best_f,
        weights_20=COUNTER_20_WEIGHTS,
        meta_filename="meta_s4_counter.json",
        mode=30,
        league_frac=0.82,
        v4_league_frac=0.0625,
        updates=1000,
        lr="1.0e-4",
        lr_end="3.5e-5",
        ent_coef="0.0022",
        ent_coef_end="0.0005",
        kl_coef="0.032",
        kl_anneal_end=500,
        kl_max_round=14,
        kl_nw_mult="8.0",
        fork_prob="0.22",
        fork_prob_end="0.12",
        fork_anneal_end=700,
        save_every=100,
        probe_updates=(400, 500, 1000),
        seed=4403,
        probe_seed_base=46500,
    )


# =============================================================================
# Step 4.3 Part 1 — Full Audits, 23x23 LP, Orthogonality & Basin-Floored Portfolio
# =============================================================================

def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def run_step_4_3_audit(sim_hash: str) -> Dict[str, Any]:
    tag = "step_4_3_audit_23x23"
    if _is_done(tag):
        _log("[Step 4.3 Audit] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 4.3 PART 1: Full M1-M5 + M5d (200g) Audits, 23x23 Exact LP & Basin-Floored Portfolio ===")
    wave_a_specs = [
        ("farm_s4_macro", MACRO_SAVE_DIR / "ckpt_u1200.pt", "farm_s4_macro_u1200_full", 0),
        ("farm_s4_tempo", TEMPO_SAVE_DIR / "ckpt_u1050.pt", "farm_s4_tempo_u1050_full", 200),
        ("farm_s4_counter", COUNTER_SAVE_DIR / "ckpt_u1000.pt", "farm_s4_counter_u1000_full", 400),
    ]

    full_summaries: Dict[str, Dict[str, Any]] = {}
    m5d_full: Dict[str, Any] = {}
    for label, ck, stem, s_off in wave_a_specs:
        rep = eval_offside_suite(ck, "full", stem)
        full_summaries[label] = _extract_full_summary(rep)
        fs = full_summaries[label]
        _log(
            f"[FULL AUDIT {label}] Tier1={fs['tier1_passed']}/{fs['tier1_total']} "
            f"Tier2={fs['tier2_passed']}/{fs['tier2_total']} | "
            f"EF={fs['early_farm_pct']:.1f}% Max20={fs['max_20_plus']:.2f} Conv={fs['conv_ratio']:.3f} "
            f"1st20={fs['first_20_r']:.2f}R Peak30={fs['peak_30_r18']:.2f} | "
            f"M4={fs['m4_mean_wr']:.2f}% (WR|F={fs['m4_farmed_wr']:.2f}%, Rate={fs['m4_farmed_rate']:.1f}%, "
            f"MaxSkew={fs['m4_max_abs_skew']:.2f}pp) | "
            f"10Bot={fs['ten_bot_macro_wr']:.2f}% (Worst={fs['ten_bot_worst_wr']:.2f}% {fs['ten_bot_worst_name']})"
        )
        m5d_dfa = eval_m5d_bot_forks(
            ck, bot_mode=BOT_MODE_DFA_REF, bot_label="DfaRef", n_games=200,
            out_stem=f"{label}_m5d_dfaref_200g", seed=45500 + s_off,
        )
        m5d_gm = eval_m5d_bot_forks(
            ck, bot_mode=BOT_MODE_GRANDMASTER, bot_label="Grandmaster", n_games=200,
            out_stem=f"{label}_m5d_gm_200g", seed=45600 + s_off,
        )
        m5d_full[label] = {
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

    pop_20, cache, _, _ = _ensure_league_20_and_cache(sim_hash)
    m4_shas = {m["name"]: m["sha256"] for m in pop_20[:10]}
    pop_23: List[Dict[str, Any]] = [dict(m) for m in pop_20]
    for label, ck, stem, _ in wave_a_specs:
        ck_sha = sha256_file(ck)
        _import_m4_from_full_eval(ck_sha, LOG_ROOT / f"{stem}.json", m4_shas, cache, sim_hash)
        pop_23.append({
            "name": label,
            "role": "main",
            "path": str(ck.resolve()),
            "sha256": ck_sha,
        })

    _eval_missing_h2h_pairs_gpu(pop_23, cache, sim_hash, tag_prefix="wave_a_23x23", seed_base=430000)

    lp23 = _solve_and_export_lp(pop_23, cache, sim_hash, LOG_ROOT / "payoff_23x23_lp.json", "offside_farm_s4_23x23_lp")

    names_23 = [m["name"] for m in pop_23]
    shas_23 = [m["sha256"] for m in pop_23]
    M_23, _, _ = cache.build_matrix(shas_23, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    idx_M = names_23.index("farm_s4_macro")
    idx_T = names_23.index("farm_s4_tempo")
    idx_C = names_23.index("farm_s4_counter")
    v_M = M_23[idx_M, :20]
    v_T = M_23[idx_T, :20]
    v_C = M_23[idx_C, :20]
    ortho_corr = {
        "macro_vs_tempo_r": round(_pearson_r(v_M, v_T), 4),
        "macro_vs_counter_r": round(_pearson_r(v_M, v_C), 4),
        "tempo_vs_counter_r": round(_pearson_r(v_T, v_C), 4),
        "mean_abs_r": round(
            float(np.mean([abs(_pearson_r(v_M, v_T)), abs(_pearson_r(v_M, v_C)), abs(_pearson_r(v_T, v_C))])), 4
        ),
    }
    _log(
        f"[ORTHOGONALITY r across 20 baseline opps] "
        f"M-T={ortho_corr['macro_vs_tempo_r']:+.3f}, M-C={ortho_corr['macro_vs_counter_r']:+.3f}, "
        f"T-C={ortho_corr['tempo_vs_counter_r']:+.3f} (mean|r|={ortho_corr['mean_abs_r']:.3f})"
    )

    vetted_names: List[str] = []
    vetting_notes: Dict[str, str] = {}
    for nm in S4_WAVE_A_MAINS:
        fs = full_summaries[nm]
        ok = (fs["early_farm_pct"] >= 85.0) and (fs["max_20_plus"] >= 1.50)
        vetting_notes[nm] = (
            f"VETTED (EF={fs['early_farm_pct']:.1f}%, Max20={fs['max_20_plus']:.2f})"
            if ok
            else f"BELOW_STRICT_VET (EF={fs['early_farm_pct']:.1f}%, Max20={fs['max_20_plus']:.2f})"
        )
        if ok:
            vetted_names.append(nm)

    used_fallback = False
    if len(vetted_names) < 3:
        used_fallback = True
        _log(f"[Basin Portfolio Vetting] Strict vetted={vetted_names}; falling back to all 3 S4 mains: {vetting_notes}")
        portfolio_names = list(S4_WAVE_A_MAINS)
    else:
        portfolio_names = list(vetted_names)
        _log(f"[Basin Portfolio Vetting] All 3 S4 Wave-A mains strictly vetted: {vetting_notes}")

    elig_s4_idx = [names_23.index(nm) for nm in portfolio_names]
    basin_groups = {
        "macro": [idx_M],
        "tempo": [idx_T],
        "counter": [idx_C],
    }

    bf_soft = solve_basin_floored_deploy_minimax(
        M_23,
        eligible_indices=elig_s4_idx,
        basin_groups=basin_groups,
        min_basin_weight=0.20,
        max_penalty_pp=3.0,
        attacker_indices=list(range(23)),
        names=names_23,
    )
    soft_w_s4 = [float(bf_soft["weights_by_name"][nm]) for nm in portfolio_names]
    soft_eff_sup = float(bf_soft["eff_support"])
    soft_max_w = max(soft_w_s4)

    if soft_eff_sup >= 2.25 - 1e-6 and soft_max_w <= 0.60 + 1e-6:
        bf_used = bf_soft
        bf_mode = "soft_max_penalty_3pp"
    else:
        _log(
            f"[Basin Portfolio] Soft max_penalty_pp=3.0 yielded eff_sup={soft_eff_sup:.3f}, "
            f"max_w={soft_max_w:.3f}; enforcing hard 0.20 basin floors to satisfy eff_sup>=2.25 & max_w<=0.60."
        )
        bf_used = solve_basin_floored_deploy_minimax(
            M_23,
            eligible_indices=elig_s4_idx,
            basin_groups=basin_groups,
            min_basin_weight=0.20,
            hard_basins=["macro", "tempo", "counter"],
            max_penalty_pp=3.0,
            attacker_indices=list(range(23)),
            names=names_23,
        )
        bf_mode = "hard_020_basin_floors"

    if M6_TARGET_LEAGUE_DIR.exists():
        shutil.rmtree(M6_TARGET_LEAGUE_DIR)
    M6_TARGET_LEAGUE_DIR.mkdir(parents=True, exist_ok=True)
    m6_targets = [dict(m) for m in pop_23 if m["name"] in portfolio_names]
    for m in m6_targets:
        dst = M6_TARGET_LEAGUE_DIR / f"{m['name']}.pt"
        _copy_if_changed(Path(m["path"]), dst)
        m["league_path"] = dst.as_posix()

    t_names = [m["name"] for m in m6_targets]
    t_shas = [m["sha256"] for m in m6_targets]
    M_3, _, _ = cache.build_matrix(t_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_3 = cache.build_cells_map(t_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    w_port = np.array([float(bf_used["weights_by_name"][nm]) for nm in t_names], dtype=np.float64)
    w_port = w_port / float(w_port.sum())
    port_eff_sup = float(1.0 / np.sum(np.square(w_port)))
    port_max_w = float(np.max(w_port))

    assert port_eff_sup >= 2.25 - 1e-6, f"Portfolio eff_sup={port_eff_sup:.4f} < 2.25!"
    assert port_max_w <= 0.60 + 1e-6, f"Portfolio max_weight={port_max_w:.4f} > 0.60!"

    m6_portfolio_json = LOG_ROOT / "m6_target_portfolio.json"
    export_v5_payoff_json(
        m6_portfolio_json,
        t_names,
        w_port,
        M_3,
        meta={
            "phase": "offside_farm_s4_m6_target_portfolio",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": f"basin_floored_deploy_minimax_{bf_mode}",
            "paths": {m["name"]: m["league_path"] for m in m6_targets},
            "roles": {m["name"]: "main" for m in m6_targets},
            "cells": cells_3,
            "eff_support": round(port_eff_sup, 6),
            "max_weight": round(port_max_w, 6),
            "used_vetting_fallback": used_fallback,
            "vetting_notes": vetting_notes,
            "minimax_attacker_wr_vs_23_pct": round(100.0 * float(bf_used["minimax_attacker_wr"]), 4),
            "worst_attacker_vs_23": str(bf_used["worst_attacker_name"]),
            "lp_penalty_pp": round(float(bf_used.get("lp_penalty_pp", 0.0)), 4),
            "soft_solver_summary": {
                "eff_support": round(soft_eff_sup, 4),
                "max_weight": round(soft_max_w, 4),
                "minimax_attacker_wr_pct": round(100.0 * float(bf_soft["minimax_attacker_wr"]), 4),
                "lp_penalty_pp": round(float(bf_soft.get("lp_penalty_pp", 0.0)), 4),
                "weights_pct": {nm: round(100.0 * float(bf_soft["weights_by_name"][nm]), 2) for nm in t_names},
            },
        },
    )
    port_w_map = {nm: float(w) for nm, w in zip(t_names, w_port.tolist())}
    _log(
        f"[M6 Target Basin-Floored Portfolio ({bf_mode})] VERIFIED eff_sup={port_eff_sup:.3f} (>=2.25), "
        f"max_w={100.0 * port_max_w:.2f}% (<=60%) | minimax_vs_23={100.0 * bf_used['minimax_attacker_wr']:.2f}% "
        f"(worst={bf_used['worst_attacker_name']}, penalty={bf_used.get('lp_penalty_pp', 0.0):+.2f}pp) | "
        + ", ".join(f"{nm}={100.0 * port_w_map[nm]:.2f}%" for nm in t_names)
    )

    def _main_rank(nm: str) -> Tuple[int, float, float]:
        fs = full_summaries[nm]
        return (int(fs["tier1_passed"]), float(fs["m4_mean_wr"]), float(fs["max_20_plus"]))

    best_wave_a = max(S4_WAVE_A_MAINS, key=_main_rank)
    info = {
        "sim_hash": sim_hash,
        "pop_23": pop_23,
        "full_summaries": full_summaries,
        "m5d_full": m5d_full,
        "orthogonality": ortho_corr,
        "vetting_notes": vetting_notes,
        "used_vetting_fallback": used_fallback,
        "best_wave_a_main": best_wave_a,
        "m6_portfolio_json": str(m6_portfolio_json),
        "m6_portfolio_mode": bf_mode,
        "m6_portfolio_weights": port_w_map,
        "m6_portfolio_eff_support": round(port_eff_sup, 4),
        "m6_portfolio_max_weight": round(port_max_w, 4),
        "m6_portfolio_minimax_vs_23_pct": round(100.0 * float(bf_used["minimax_attacker_wr"]), 4),
        "m6_portfolio_lp_penalty_pp": round(float(bf_used.get("lp_penalty_pp", 0.0)), 4),
        "lp_23x23": lp23,
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 4.3 Part 2 — M6 Fresh 85.2M Dual-Basin Exploiters + 25x25 Exact LP
# =============================================================================

def run_step_4_3_m6(sim_hash: str) -> Dict[str, Any]:
    tag = "step_4_3_m6_25x25"
    if _is_done(tag):
        _log("[Step 4.3 M6] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 4.3 PART 2: M6 Fresh 85.2M (650u) Dual-Basin Exploiters vs 3-Main Portfolio + 25x25 Exact LP ===")
    aud = _read_json(_done_path("step_4_3_audit_23x23"))
    pop_23: List[Dict[str, Any]] = list(aud["pop_23"])
    port_w_map: Dict[str, float] = {k: float(v) for k, v in aud["m6_portfolio_weights"].items()}
    m6_portfolio_json = Path(str(aud["m6_portfolio_json"]))

    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    m6_targets = [m for m in pop_23 if m["name"] in port_w_map]

    self_init_name = max(port_w_map.keys(), key=lambda nm: port_w_map[nm])
    self_init_path = next(m["path"] for m in pop_23 if m["name"] == self_init_name)

    cross_cands = ("exp_r17a_cross", "exp_farm2_cross", "exp_farm3_cross", "r17_s1_gen", "r16_s1_gen")
    cand_evs: Dict[str, float] = {}
    for cname in cross_cands:
        c_sha = next(m["sha256"] for m in pop_23 if m["name"] == cname)
        ev = 0.0
        for tm in m6_targets:
            rec = cache.get(c_sha, tm["sha256"], sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            assert rec is not None
            ev += port_w_map[tm["name"]] * float(rec["score"])
        cand_evs[cname] = ev
    cross_init_name = max(cand_evs.keys(), key=lambda k: cand_evs[k])
    cross_init_path = next(m["path"] for m in pop_23 if m["name"] == cross_init_name)
    _log(
        f"[M6 Inits] self={self_init_name} ({100.0 * port_w_map[self_init_name]:.1f}% port weight) | "
        f"cross={cross_init_name} (EVs vs portfolio: "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in cand_evs.items()) + ")"
    )

    exp_specs = [
        {"name": "exp_farm4_self",  "init_ckpt": self_init_path,  "init_from": self_init_name,  "seed": 4501},
        {"name": "exp_farm4_cross", "init_ckpt": cross_init_path, "init_from": cross_init_name, "seed": 4502},
    ]

    exp_train_info: Dict[str, Any] = {}
    for es in exp_specs:
        ename = es["name"]
        save_dir = CKPT_ROOT / ename
        latest_pt = save_dir / "latest.pt"
        log_file = LOG_ROOT / f"{ename}.log"
        e_tag = f"m6_train_{ename}"
        if _is_done(e_tag) and latest_pt.is_file():
            _log(f"[M6] {ename} already trained; skipping.")
            exp_train_info[ename] = _read_json(_done_path(e_tag))
            continue

        dt = _run_cmd(
            [
                PY_EXE, "rl/train_v5.py",
                "--map-paths", OFFSIDE_MAP,
                "--map-summary-dim", "48",
                "--init-ckpt", es["init_ckpt"],
                "--save-dir", str(save_dir),
                "--run-name", ename,
                "--league-dir", str(M6_TARGET_LEAGUE_DIR),
                "--league-frac", "1.0",
                "--pfsp-mode", "nash",
                "--payoff-json", str(m6_portfolio_json),
                "--pfsp-k-sim", "3",
                "--pfsp-switch-every", "3",
                "--no-dual-selfplay",
                "--mode", "0",
                "--shaping", "0.0",
                "--kl-anchor-coef", "0.0",
                "--sim2real",
                "--search-every", "0",
                "--wait1-only",
                "--disable-reserve",
                "--allow-hash-mismatch",
                "--num-envs", "512",
                "--rollout-steps", "256",
                "--updates", "650",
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
                "--save-every", "650",
                "--seed", str(es["seed"]),
                "--log-file", str(log_file),
            ],
            desc=f"M6 Train 85.2M (650u) Exploiter {ename} (init={es['init_from']})",
        )
        _prune_ckpt_dir(save_dir, ("latest.pt",))
        hyg = check_exploiter_hygiene(log_file, skip_warmup_updates=15)
        e_info = {
            "name": ename,
            "init_from": es["init_from"],
            "seed": es["seed"],
            "train_elapsed_s": round(dt, 1),
            "latest_pt": str(latest_pt.resolve()),
            "sha256": sha256_file(latest_pt),
            "hygiene": hyg,
        }
        _mark_done(e_tag, e_info)
        exp_train_info[ename] = e_info
        _log(
            f"[M6 DONE] {ename}: healthy={hyg['healthy']} u100={hyg['u100_wr_pct']}% "
            f"peak={hyg['peak_wr_pct']}%@U{hyg['peak_wr_upd']} final={hyg['final_wr_pct']}% "
            f"avgR={hyg['final_avg_r']}"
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

    _eval_missing_h2h_pairs_gpu(pop_25, cache, sim_hash, tag_prefix="m6_25x25", seed_base=431000)

    m6_mix_results: Dict[str, Any] = {}
    for es in exp_specs:
        ename = es["name"]
        e_sha = sha256_file(CKPT_ROOT / ename / "latest.pt")
        per_scores: Dict[str, float] = {}
        per_wdl: Dict[str, Tuple[int, int, int]] = {}
        seed_scores: Dict[str, List[float]] = {}
        has_all_seeds = True
        for tm in m6_targets:
            rec = cache.get(e_sha, tm["sha256"], sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            assert rec is not None
            per_scores[tm["name"]] = float(rec["score"])
            per_wdl[tm["name"]] = (int(rec["w"]), int(rec["d"]), int(rec["l"]))
            if rec.get("seed_scores"):
                seed_scores[tm["name"]] = [float(x) for x in rec["seed_scores"]]
            else:
                has_all_seeds = False
        ev_mix = evaluate_exploiter_vs_nash_mixture(
            per_scores,
            port_w_map,
            seed_scores_by_member=(seed_scores if has_all_seeds else None),
            member_wdl=per_wdl,
            n_boot=5000,
            seed=43199,
            gate_threshold=0.68,
            stretch_threshold=0.62,
        )
        m6_mix_results[ename] = ev_mix
        _log(
            f"[M6 vs 3-Main Portfolio] {ename}: mix_wr={ev_mix['mixture_wr_pct']:.2f}% "
            f"CI95=[{ev_mix['ci_lo_pct']:.1f},{ev_mix['ci_hi_pct']:.1f}]% | "
            f"per_member={ {k: v['wr_pct'] for k, v in ev_mix['per_member'].items()} }"
        )

    lp25 = _solve_and_export_lp(pop_25, cache, sim_hash, LOG_ROOT / "payoff_25x25_lp.json", "offside_farm_s4_25x25_lp")

    max_m6_mix = max(float(v["mixture_wr_pct"]) for v in m6_mix_results.values())
    lp25_att_wr = float(lp25["minimax_attacker_wr_pct"])
    lp25_eff_sup = float(lp25["eff_support"])
    lp25_farm_share = float(lp25["farming_deploy_share_pct"])
    lp25_farm_only_wr = float(lp25["farming_only_lp"]["minimax_attacker_wr_pct"])
    best_t1 = max(int(aud["full_summaries"][nm]["tier1_passed"]) for nm in S4_WAVE_A_MAINS)

    pillar_failures: List[str] = []
    if best_t1 < 18:
        pillar_failures.append(f"best_tier1={best_t1}/20 (<18)")
    if lp25_att_wr > 54.0:
        pillar_failures.append(f"lp25_minimax={lp25_att_wr:.2f}% (>54.0%)")
    if lp25_eff_sup < 2.3:
        pillar_failures.append(f"lp25_eff_sup={lp25_eff_sup:.2f} (<2.3)")
    if lp25_farm_share < 65.0:
        pillar_failures.append(f"lp25_farm_share={lp25_farm_share:.2f}% (<65.0%)")
    if lp25_farm_only_wr > 60.0:
        pillar_failures.append(f"lp25_farm_only={lp25_farm_only_wr:.2f}% (>60.0%)")
    if max_m6_mix > 68.0:
        pillar_failures.append(f"max_m6_mix={max_m6_mix:.2f}% (>68.0%)")

    trigger_wave_b = len(pillar_failures) > 0

    info = {
        "sim_hash": sim_hash,
        "pop_25": pop_25,
        "m6_portfolio_weights": port_w_map,
        "self_init_name": self_init_name,
        "cross_init_name": cross_init_name,
        "cross_init_evs_pct": {k: round(100.0 * v, 2) for k, v in cand_evs.items()},
        "exp_train_info": exp_train_info,
        "m6_mixture_results": m6_mix_results,
        "lp_25x25": lp25,
        "max_m6_mix_wr_pct": max_m6_mix,
        "best_wave_a_tier1_passed": best_t1,
        "pillar_failures": pillar_failures,
        "trigger_wave_b": trigger_wave_b,
    }
    _log(
        f"[Step 4.3 M6 VERDICT] max_m6_mix={max_m6_mix:.2f}% | 25x25_LP={lp25_att_wr:.2f}% "
        f"(eff_sup={lp25_eff_sup:.2f}, FarmShare={lp25_farm_share:.2f}%) | "
        f"FarmOnlyLP={lp25_farm_only_wr:.2f}% | best_T1={best_t1}/20 | "
        f"trigger_wave_b={trigger_wave_b} ({pillar_failures})"
    )
    _mark_done(tag, info)
    return info


# =============================================================================
# Step 4.3 Part 3 — Conditional Wave-B Counter-Farm (`farm_s4_wB`, 950u)
# =============================================================================

def run_step_4_3_wave_b(sim_hash: str, *, force: bool = False) -> Dict[str, Any]:
    tag = "step_4_3_wave_b_26x26"
    if _is_done(tag):
        _log("[Step 4.3 Wave-B] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    m6_info = _read_json(_done_path("step_4_3_m6_25x25"))
    aud = _read_json(_done_path("step_4_3_audit_23x23"))
    f_info = _read_json(_done_path("step_4_2a_foundation"))
    if not force and not bool(m6_info.get("trigger_wave_b", False)):
        _log("[Step 4.3 Wave-B] All Graduation Pillars PASSED in Wave-A; skipping Wave-B!")
        info = {"skipped": True, "reason": "all_graduation_pillars_passed"}
        _mark_done(tag, info)
        return info

    _log("=== STEP 4.3 PART 3: Conditional Wave-B Counter-Farm farm_s4_wB (950u, T=256, mode=34, nash_adapt K_sim=8, 500u Pure-RL Tail) ===")
    pop_25: List[Dict[str, Any]] = [dict(m) for m in m6_info["pop_25"]]
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)

    if LEAGUE_25_DIR.exists():
        shutil.rmtree(LEAGUE_25_DIR)
    LEAGUE_25_DIR.mkdir(parents=True, exist_ok=True)
    for m in pop_25:
        dst = LEAGUE_25_DIR / f"{m['name']}.pt"
        _copy_if_changed(Path(m["path"]), dst)
        m["league_path"] = dst.as_posix()

    names_25 = [m["name"] for m in pop_25]
    shas_25 = [m["sha256"] for m in pop_25]
    M_25, _, _ = cache.build_matrix(shas_25, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_25 = cache.build_cells_map(shas_25, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    elig_s4 = [nm in S4_WAVE_A_MAINS for nm in names_25]
    capped_wb = solve_capped_anchored_train_meta(
        M_25,
        names_25,
        elig_s4,
        dual_weight=0.50,
        qre_tau=0.14,
        single_cap=0.22,
        min_floor=0.005,
        explicit_floors=S4_WAVE_B_FLOORS,
    )
    w_wb = capped_wb["weights_by_name"]

    assert w_wb["exp_farm4_cross"] >= 0.16 - 1e-6, f"exp_farm4_cross {w_wb['exp_farm4_cross']} < 0.16"
    assert w_wb["exp_farm4_self"] >= 0.16 - 1e-6, f"exp_farm4_self {w_wb['exp_farm4_self']} < 0.16"
    assert w_wb["exp_farm2_cross"] >= 0.10 - 1e-6, f"exp_farm2_cross {w_wb['exp_farm2_cross']} < 0.10"
    assert w_wb["exp_farm3_cross"] >= 0.10 - 1e-6, f"exp_farm3_cross {w_wb['exp_farm3_cross']} < 0.10"
    assert w_wb["r17_s1_gen"] >= 0.08 - 1e-6, f"r17_s1_gen {w_wb['r17_s1_gen']} < 0.08"
    assert w_wb["r16_s1_gen"] >= 0.08 - 1e-6, f"r16_s1_gen {w_wb['r16_s1_gen']} < 0.08"

    wb_meta_json = LOG_ROOT / "wave_b_s4_train_meta.json"
    export_v5_payoff_json(
        wb_meta_json,
        names_25,
        capped_wb["weights"],
        M_25,
        meta={
            "phase": "offside_farm_s4_wave_b_train_meta",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": capped_wb["solver"],
            "eligible_farming_mains": list(S4_WAVE_A_MAINS),
            "paths": {m["name"]: m["league_path"] for m in pop_25},
            "roles": {m["name"]: m["role"] for m in pop_25},
            "cells": cells_25,
            "explicit_floors": S4_WAVE_B_FLOORS,
            "eff_support": round(float(capped_wb["eff_support"]), 4),
        },
    )
    _log(
        f"[Wave-B S4 Train Meta] VERIFIED ASSERTS | eff_sup={capped_wb['eff_support']:.2f} | "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in w_wb.items() if v >= 0.03)
    )

    best_wave_a = str(aud["best_wave_a_main"])
    best_wave_a_path = Path(next(m["path"] for m in pop_25 if m["name"] == best_wave_a))
    best_fs = aud["full_summaries"][best_wave_a]
    if float(best_fs["max_20_plus"]) >= 1.80 and float(best_fs["early_farm_pct"]) >= 95.0:
        kla_ckpt = best_wave_a_path
        kla_label = f"{best_wave_a} (Max20={best_fs['max_20_plus']:.2f}, EF={best_fs['early_farm_pct']:.1f}%)"
    else:
        kla_ckpt = Path(str(f_info["best_foundation_ckpt"]))
        kla_label = f"foundation_u{f_info['best_foundation_u']} ({best_wave_a} Max20={best_fs['max_20_plus']:.2f}, EF={best_fs['early_farm_pct']:.1f}%)"
    _log(f"[Wave-B S4 Init/KLA] init={best_wave_a} | kl_anchor={kla_label}")

    wb_final_ckpt = WB_SAVE_DIR / "ckpt_u950.pt"
    if not wb_final_ckpt.is_file():
        log_file = LOG_ROOT / "farm_s4_wB.log"
        dt = _run_cmd(
            [
                PY_EXE, "rl/train_v5.py",
                "--map-paths", OFFSIDE_MAP,
                "--map-summary-dim", "48",
                "--init-ckpt", str(best_wave_a_path),
                "--save-dir", str(WB_SAVE_DIR),
                "--run-name", "farm_s4_wB",
                "--league-dir", str(LEAGUE_25_DIR),
                "--league-frac", "0.80",
                "--pfsp-mode", "nash_adapt",
                "--payoff-json", str(wb_meta_json),
                "--pfsp-k-sim", "8",
                "--pfsp-switch-every", "3",
                "--no-dual-selfplay",
                "--v4-league-dir", V4_SPARRING_DIR,
                "--v4-league-frac", "0.0625",
                "--v4-allow-hash-mismatch",
                "--mode", "34",
                "--shaping", "0.0",
                "--sim2real",
                "--search-every", "0",
                "--wait1-only",
                "--disable-reserve",
                "--allow-hash-mismatch",
                "--num-envs", "512",
                "--rollout-steps", "256",
                "--updates", "950",
                "--ppo-epochs", "2",
                "--minibatches", "8",
                "--critic-warmup-updates", "40",
                "--lr", "9.5e-5",
                "--lr-end", "3.0e-5",
                "--critic-lr", "3e-4",
                "--ent-coef", "0.0020",
                "--ent-coef-end", "0.0004",
                "--sub-ent-mult", "0.05",
                "--clip-coef", "0.15",
                "--target-kl", "0.015",
                "--gamma", "1.0",
                "--gae-lambda", "0.998",
                "--kl-anchor-ckpt", str(kla_ckpt),
                "--kl-anchor-coef", "0.028",
                "--kl-anchor-coef-end", "0.0",
                "--kl-anchor-anneal-end", "450",
                "--kl-anchor-max-round", "16",
                "--kl-anchor-nonwait-mult", "6.0",
                "--fork-archive", FORK_ARCHIVE_TRAIN,
                "--fork-prob", "0.22",
                "--fork-prob-end", "0.12",
                "--fork-anneal-start", "150",
                "--fork-anneal-end", "650",
                "--fork-schedule", "linear",
                "--fork-include-bots",
                "--fork-burnin", "12",
                "--log-every", "10",
                "--save-every", "450",
                "--seed", "4604",
                "--log-file", str(log_file),
            ],
            desc="Step 4.3 Wave-B Train farm_s4_wB (950u, T=256, mode=34, nash_adapt K_sim=8)",
        )
        _prune_ckpt_dir(WB_SAVE_DIR, ("ckpt_u450.pt", "ckpt_u950.pt"))
    else:
        dt = 0.0
        _log("[Step 4.3 Wave-B] ckpt_u950.pt already exists.")

    exp_f4s = CKPT_ROOT / "exp_farm4_self" / "latest.pt"
    exp_f4x = CKPT_ROOT / "exp_farm4_cross" / "latest.pt"
    probes: Dict[str, Any] = {}
    for u in (450, 950):
        ck = WB_SAVE_DIR / f"ckpt_u{u}.pt"
        rep = eval_offside_suite(ck, "fast", f"farm_s4_wB_u{u:04d}_fast")
        fs = _extract_fast_summary(rep)
        h4s = eval_probe_h2h_100g(
            ck, exp_f4s, opp_label="exp_farm4_self",
            out_stem=f"farm_s4_wB_u{u:04d}_vs_exp_farm4_self_100g",
            sim_hash=sim_hash, seed=46600 + u,
        )
        h4x = eval_probe_h2h_100g(
            ck, exp_f4x, opp_label="exp_farm4_cross",
            out_stem=f"farm_s4_wB_u{u:04d}_vs_exp_farm4_cross_100g",
            sim_hash=sim_hash, seed=46700 + u,
        )
        probes[f"u{u}"] = {
            **fs,
            "vs_exp_farm4_self_wr": float(h4s["wr_pct"]),
            "vs_exp_farm4_self_wdl": h4s["wdl"],
            "vs_exp_farm4_cross_wr": float(h4x["wr_pct"]),
            "vs_exp_farm4_cross_wdl": h4x["wdl"],
        }
        ps = probes[f"u{u}"]
        _log(
            f"[farm_s4_wB U{u}] Fast={ps['fast_passed']}/{ps['fast_total']} | "
            f"EF={ps['early_farm_pct']:.1f}% Max20={ps['max_20_plus']:.2f} Conv={ps['conv_ratio']:.3f} "
            f"Peak30={ps['peak_30_r18']:.2f} | M4={ps['m4_mean_wr']:.1f}% | "
            f"vs_F4S={ps['vs_exp_farm4_self_wr']:.1f}% vs_F4X={ps['vs_exp_farm4_cross_wr']:.1f}%"
        )

    rep_wb = eval_offside_suite(wb_final_ckpt, "full", "farm_s4_wB_u0950_full")
    wb_fs = _extract_full_summary(rep_wb)
    m5d_wb_dfa = eval_m5d_bot_forks(
        wb_final_ckpt, bot_mode=BOT_MODE_DFA_REF, bot_label="DfaRef", n_games=200,
        out_stem="farm_s4_wB_m5d_dfaref_200g", seed=45800,
    )
    m5d_wb_gm = eval_m5d_bot_forks(
        wb_final_ckpt, bot_mode=BOT_MODE_GRANDMASTER, bot_label="Grandmaster", n_games=200,
        out_stem="farm_s4_wB_m5d_gm_200g", seed=45900,
    )

    m4_shas = {m["name"]: m["sha256"] for m in pop_25[:10]}
    wb_sha = sha256_file(wb_final_ckpt)
    _import_m4_from_full_eval(wb_sha, LOG_ROOT / "farm_s4_wB_u0950_full.json", m4_shas, cache, sim_hash)

    pop_26: List[Dict[str, Any]] = [dict(m) for m in pop_25]
    pop_26.append({
        "name": "farm_s4_wB",
        "role": "main",
        "path": str(wb_final_ckpt.resolve()),
        "sha256": wb_sha,
    })
    _eval_missing_h2h_pairs_gpu(pop_26, cache, sim_hash, tag_prefix="wave_b_26x26", seed_base=441000)

    lp26 = _solve_and_export_lp(pop_26, cache, sim_hash, LOG_ROOT / "payoff_26x26_lp.json", "offside_farm_s4_26x26_lp")

    s4_names = [*S4_WAVE_A_MAINS, "farm_s4_wB"]
    names_26 = [m["name"] for m in pop_26]
    shas_26 = [m["sha256"] for m in pop_26]
    M_26, _, _ = cache.build_matrix(shas_26, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    dm_s4_26 = solve_restricted_minimax_deploy(
        M_26, eligible_indices=[names_26.index(nm) for nm in s4_names], names=names_26
    )
    s4_w_map = {nm: float(dm_s4_26["weights_by_name"][nm]) for nm in s4_names}
    m6_vs_s4_26: Dict[str, Any] = {}
    for ename in ("exp_farm4_self", "exp_farm4_cross"):
        e_sha = next(m["sha256"] for m in pop_26 if m["name"] == ename)
        ps_d: Dict[str, float] = {}
        wdl_d: Dict[str, Tuple[int, int, int]] = {}
        ss_d: Dict[str, List[float]] = {}
        all_ss = True
        for nm in s4_names:
            fm = next(m for m in pop_26 if m["name"] == nm)
            rec = cache.get(e_sha, fm["sha256"], sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            assert rec is not None
            ps_d[nm] = float(rec["score"])
            wdl_d[nm] = (int(rec["w"]), int(rec["d"]), int(rec["l"]))
            if rec.get("seed_scores"):
                ss_d[nm] = [float(x) for x in rec["seed_scores"]]
            else:
                all_ss = False
        m6_vs_s4_26[ename] = evaluate_exploiter_vs_nash_mixture(
            ps_d, s4_w_map, seed_scores_by_member=(ss_d if all_ss else None), member_wdl=wdl_d,
            n_boot=5000, seed=44199, gate_threshold=0.68, stretch_threshold=0.62,
        )

    p450, p950 = probes["u450"], probes["u950"]
    tail_drift = 100.0 * (float(p950["max_20_plus"]) - max(float(p450["max_20_plus"]), 1e-6)) / max(float(p450["max_20_plus"]), 1e-6)

    info = {
        "skipped": False,
        "sim_hash": sim_hash,
        "init_from": best_wave_a,
        "kl_anchor": kla_label,
        "train_elapsed_s": round(dt, 1),
        "tail_max20_drift_pct": round(tail_drift, 2),
        "probes": probes,
        "full_summary": wb_fs,
        "m5d_full": {
            "dfaref_200g": {
                "wdl": m5d_wb_dfa["wdl"], "wr_pct": m5d_wb_dfa["wr_pct"],
                "paired_ci95_pct": m5d_wb_dfa["paired_ci95_pct"], "seat_skew_pp": m5d_wb_dfa["seat_skew_pp"],
                "gz_per_g": m5d_wb_dfa["telemetry"]["gz_per_g"], "smfc_per_g": m5d_wb_dfa["telemetry"]["smfc_per_g"],
                "peak_30_r18": m5d_wb_dfa["telemetry"]["peak_30_plus_r18"],
                "peak_42_r22": m5d_wb_dfa["telemetry"]["peak_42_brf_r22"],
                "net_brf": m5d_wb_dfa["telemetry"]["net_new_42_brf"],
            },
            "grandmaster_200g": {
                "wdl": m5d_wb_gm["wdl"], "wr_pct": m5d_wb_gm["wr_pct"],
                "paired_ci95_pct": m5d_wb_gm["paired_ci95_pct"], "seat_skew_pp": m5d_wb_gm["seat_skew_pp"],
                "gz_per_g": m5d_wb_gm["telemetry"]["gz_per_g"], "smfc_per_g": m5d_wb_gm["telemetry"]["smfc_per_g"],
                "peak_30_r18": m5d_wb_gm["telemetry"]["peak_30_plus_r18"],
                "peak_42_r22": m5d_wb_gm["telemetry"]["peak_42_brf_r22"],
                "net_brf": m5d_wb_gm["telemetry"]["net_new_42_brf"],
            },
        },
        "wave_b_train_meta_json": str(wb_meta_json),
        "pop_26": pop_26,
        "lp_26x26": lp26,
        "s4_26_deploy_weights": s4_w_map,
        "m6_vs_s4_26_deploy": m6_vs_s4_26,
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# CLI Entrypoint
# =============================================================================

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offside-Only Stage-4 Farming Graduation GPU Campaign Orchestrator")
    p.add_argument(
        "--stage",
        choices=("all", "4.1", "4.2a", "4.2b_macro", "4.2b_tempo", "4.2b_counter", "4.3_audit", "4.3_m6", "4.3_waveb"),
        default="all",
    )
    p.add_argument("--force-wave-b", action="store_true", help="Force Wave-B even if trigger condition is not met")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    reclaim_stage4_disk_space()
    sim_hash = _verify_env()
    _log(f"[PREFLIGHT] sim_hash={sim_hash} (VERIFIED) | stage={args.stage}")

    if args.stage in ("all", "4.1"):
        run_step_4_1(sim_hash)
    if args.stage in ("all", "4.2a"):
        run_step_4_2a(sim_hash)
    if args.stage in ("all", "4.2b_macro"):
        run_step_4_2b_macro(sim_hash)
    if args.stage in ("all", "4.2b_tempo"):
        run_step_4_2b_tempo(sim_hash)
    if args.stage in ("all", "4.2b_counter"):
        run_step_4_2b_counter(sim_hash)
    if args.stage in ("all", "4.3_audit"):
        run_step_4_3_audit(sim_hash)
    if args.stage in ("all", "4.3_m6"):
        run_step_4_3_m6(sim_hash)
    if args.stage in ("all", "4.3_waveb"):
        run_step_4_3_wave_b(sim_hash, force=bool(args.force_wave_b))

    _log(f"[CAMPAIGN STAGE '{args.stage}' FINISHED]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
