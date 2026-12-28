"""
Offside-Only Stage-5 Final Graduation GPU Campaign Orchestrator (`scripts/run_offside_farm_stage5.py`).

100% Offside-Only (`data/maps/offside.toml`, `map_summary_dim=48`, `--sim2real`, `--shaping 0.0`,
`--search-every 0`, `--wait1-only`, `--disable-reserve`), fully resumable via `.done_*.json`
markers under `logs/offside_farm_s5/` and cached 400g mirrored Offside H2H payoffs.
Uses zero-byte NTFS hardlinks for all league directories and prunes unprobed intermediate
checkpoints strictly inside `checkpoints_offside_farm_s5/` to stay ultra-lean on disk.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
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
V4_SPARRING_DIR = "checkpoints_v5_nash_psro_r8/v4_sparring_pool"

R17_WAVE_B_DIR = REPO_ROOT / "checkpoints_r17_gen8" / "wave_b_league"
S2_CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s2"
S3_CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s3"
S4_CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s4"
S4_LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s4"
S4_PAYOFF_CACHE = S4_LOG_ROOT / "payoff_cache.json"
S4_PAYOFF_26X26_LP = S4_LOG_ROOT / "payoff_26x26_lp.json"

CKPT_ROOT = REPO_ROOT / "checkpoints_offside_farm_s5"
LOG_ROOT = REPO_ROOT / "logs" / "offside_farm_s5"
PAIR_EVAL_DIR = LOG_ROOT / "pair_evals"
M5D_EVAL_DIR = LOG_ROOT / "m5d_evals"
PROBE_H2H_DIR = LOG_ROOT / "probe_h2h"
PRE20_EVAL_DIR = LOG_ROOT / "pre20_p2_evals"
PAYOFF_CACHE_PATH = LOG_ROOT / "payoff_cache.json"
FORK_STAGES_JSON = LOG_ROOT / "fork_stages_50_50.json"

SEED_V5_CKPT = CKPT_ROOT / "v5_farm_seed_v5.pt"
LEAGUE_26_DIR = CKPT_ROOT / "league_26"
LEAGUE_27_DIR = CKPT_ROOT / "league_27"
LEAGUE_31_DIR = CKPT_ROOT / "league_31"
M6_R1_4MAIN_LEAGUE_DIR = CKPT_ROOT / "m6_r1_4main_league"
M6_FINAL_5MAIN_LEAGUE_DIR = CKPT_ROOT / "m6_final_5main_league"

FOUNDATION_SAVE_DIR = CKPT_ROOT / "farm_s5_foundation"
MACRO_SAVE_DIR = CKPT_ROOT / "farm_s5_macro"
JUGG_DEF_SAVE_DIR = CKPT_ROOT / "farm_s5_jugg_def"
AGGRO_TEMPO_SAVE_DIR = CKPT_ROOT / "farm_s5_aggro_tempo"
WB_SAVE_DIR = CKPT_ROOT / "farm_s5_wB"

H2H_GAMES = 400
H2H_SEED_START = 110001
H2H_SEED_END = 110200
H2H_BATCH_SIZE = 256
H2H_FRAME_SKIP = 6
H2H_MAX_TICKS = 20000

BOT_MODE_DFA_REF = 26
BOT_MODE_GRANDMASTER = 21

# Canonical 26 baseline policies (exact order & paths from logs/offside_farm_s4/payoff_26x26_lp.json)
BASELINE_26_MEMBERS: List[Dict[str, str]] = [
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
    {"name": "farm_s4_macro",     "role": "main",      "src": str(S4_CKPT_ROOT / "farm_s4_macro" / "ckpt_u1200.pt")},
    {"name": "farm_s4_tempo",     "role": "main",      "src": str(S4_CKPT_ROOT / "farm_s4_tempo" / "ckpt_u1050.pt")},
    {"name": "farm_s4_counter",   "role": "main",      "src": str(S4_CKPT_ROOT / "farm_s4_counter" / "ckpt_u1000.pt")},
    {"name": "exp_farm4_self",    "role": "exploiter", "src": str(S4_CKPT_ROOT / "exp_farm4_self" / "latest.pt")},
    {"name": "exp_farm4_cross",   "role": "exploiter", "src": str(S4_CKPT_ROOT / "exp_farm4_cross" / "latest.pt")},
    {"name": "farm_s4_wB",        "role": "main",      "src": str(S4_CKPT_ROOT / "farm_s4_wB" / "ckpt_u950.pt")},
]

BASELINE_26_NAMES: List[str] = [m["name"] for m in BASELINE_26_MEMBERS]
R1_4MAIN_PORTFOLIO_NAMES = ("farm_s4_wB", "farm_s5_macro", "farm_s5_jugg_def", "farm_s5_aggro_tempo")
FINAL_5MAIN_PORTFOLIO_NAMES = ("farm_s4_wB", "farm_s5_macro", "farm_s5_jugg_def", "farm_s5_aggro_tempo", "farm_s5_wB")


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


# Step 5.2A Foundation (26 members, explicit sum = 0.90, 14 remaining at 0.10/14)
FOUNDATION_26_WEIGHTS: Dict[str, float] = _build_exact_weights(
    BASELINE_26_NAMES,
    {
        "r16_s6_counter_b": 0.10, "exp_r16_self": 0.10,
        "exp_farm4_cross": 0.10, "exp_farm4_self": 0.08,
        "farm_s4_wB": 0.10, "farm_s4_tempo": 0.08, "farm_s4_counter": 0.06,
        "r17_s1_gen": 0.08, "r16_s1_gen": 0.06,
        "exp_farm3_cross": 0.05, "exp_farm2_cross": 0.05, "exp_r17a_cross": 0.04,
    },
)

# Step 5.2B Macro (26 members, explicit sum = 0.94, 13 remaining at 0.06/13)
MACRO_26_WEIGHTS: Dict[str, float] = _build_exact_weights(
    BASELINE_26_NAMES,
    {
        "r16_s6_counter_b": 0.10, "exp_r16_self": 0.10,
        "exp_farm4_cross": 0.09, "exp_farm4_self": 0.08,
        "farm_s4_wB": 0.10, "farm_s4_tempo": 0.08, "farm_s4_counter": 0.07, "farm_s3_macro": 0.05,
        "r17_s1_gen": 0.07, "r16_s1_gen": 0.07, "r17_s3_tempo_jugg": 0.05,
        "exp_farm3_cross": 0.04, "exp_farm2_cross": 0.04,
    },
)

# Step 5.3 Archetype #3 jugg_def (26 members, explicit sum = 0.88, 18 remaining at 0.12/18)
JUGG_DEF_26_WEIGHTS: Dict[str, float] = _build_exact_weights(
    BASELINE_26_NAMES,
    {
        "r16_s6_counter_b": 0.18, "exp_r16_self": 0.18,
        "exp_farm4_cross": 0.14, "r17_s1_gen": 0.10,
        "exp_farm4_self": 0.08, "farm_s4_wB": 0.08,
        "exp_farm3_cross": 0.06, "exp_farm2_cross": 0.06,
    },
)

# Step 5.3 Archetype #4 aggro_tempo (27 members = 26 + farm_s5_macro, explicit sum = 0.86, 19 remaining at 0.14/19)
AGGRO_TEMPO_27_EXPLICIT: Dict[str, float] = {
    "farm_s4_wB": 0.16, "farm_s5_macro": 0.12, "exp_farm4_self": 0.14,
    "r16_s6_counter_b": 0.10, "exp_r16_self": 0.10, "r17_s1_gen": 0.10,
    "exp_farm4_cross": 0.08, "r16_s1_gen": 0.06,
}

# Step 5.4 Round-2 Wave-B (31 members = 29 + exp_farm5a_self + exp_farm5a_cross, explicit sum = 0.88, 22 remaining at 0.12/22)
WB_31_EXPLICIT: Dict[str, float] = {
    "exp_farm5a_self": 0.18, "exp_farm5a_cross": 0.18,
    "r16_s6_counter_b": 0.12, "exp_r16_self": 0.12,
    "exp_farm4_cross": 0.08, "exp_farm4_self": 0.08,
    "farm_s5_macro": 0.04, "farm_s5_jugg_def": 0.04, "farm_s5_aggro_tempo": 0.04,
}


# =============================================================================
# Core Utilities
# =============================================================================

def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    line = f"[{_utc_now()}][OffsideFarmS5] {msg}"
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
        REPO_ROOT / V4_SPARRING_DIR,
        S4_PAYOFF_CACHE,
        S4_PAYOFF_26X26_LP,
        S4_LOG_ROOT / "farm_s4_wB_u0950_full.json",
    ):
        if not req.exists():
            raise FileNotFoundError(f"Missing required asset: {req}")
    for m in BASELINE_26_MEMBERS:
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
    """Prunes unprobed checkpoints strictly inside checkpoints_offside_farm_s5/."""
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
# Lightweight Pre-2-0 Farm UpgradeP2 (`pre20_P2`) Verification Probe
# =============================================================================

@torch.no_grad()
def eval_pre20_p2_probe(
    ckpt_path: Path,
    *,
    out_stem: str,
    n_games: int = 100,
    bot_mode: int = BOT_MODE_DFA_REF,
    seed: int = 58001,
) -> Dict[str, Any]:
    """
    Runs `n_games` full Offside games vs `DfaRef` (`mode=26`) to directly measure
    `pre20_P2/g` (UpgradeP2 on a Farm with path1 < 2, i.e., `0-1`/`1-1` leak) and
    `sub_brf_P2/g` (UpgradeP2 on a Farm with path1 < 4), plus `Peak 3-0+` & `Max 2-0+`.
    """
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
    wins = 0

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
                wins += int((win_np[newly] == 1).sum())
                finished[newly] = True
            h[:, torch.from_numpy(done_mask).to(device), :] = 0.0

    dt = time.perf_counter() - t0
    res = {
        "timestamp_utc": _utc_now(),
        "ckpt": str(ckpt_path),
        "games": eff_batch,
        "bot_mode": int(bot_mode),
        "wr_pct": round(100.0 * float(wins) / float(eff_batch), 2),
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
        f"[Pre20-P2 {out_stem}] ({eff_batch}g vs DfaRef): WR={res['wr_pct']:.1f}% | "
        f"pre20_P2={res['pre20_p2_per_g']:.4f}/g ({res['pre20_p2_games_pct']:.1f}%g) | "
        f"subBrf_P2={res['sub_brf_p2_per_g']:.4f}/g ({res['sub_brf_p2_games_pct']:.1f}%g) | "
        f"Peak20={res['peak_20_per_g']:.2f} Peak30={res['peak_30_per_g']:.2f} ({dt:.1f}s)"
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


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
    seed: int = 55001,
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
    seed: int = 56001,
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


def _import_s4_26x26_cache(
    members_26: Sequence[Mapping[str, Any]],
    dst_cache: PayoffMatrixCache,
    sim_hash: str,
) -> int:
    src_cache = PayoffMatrixCache(S4_PAYOFF_CACHE)
    shas = [str(m["sha256"]) for m in members_26]
    imported = 0
    for i in range(len(members_26)):
        for j in range(i + 1, len(members_26)):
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


def _ensure_league_26_and_cache(sim_hash: str) -> Tuple[List[Dict[str, Any]], PayoffMatrixCache, np.ndarray, Dict[Any, Any]]:
    pop_26 = _populate_league(BASELINE_26_MEMBERS, LEAGUE_26_DIR, clean=False)
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    n_imp = _import_s4_26x26_cache(pop_26, cache, sim_hash)
    if n_imp > 0:
        _log(f"[League 26] Imported {n_imp} verified 400g pairs from Stage-4 payoff cache.")
    shas_26 = [m["sha256"] for m in pop_26]
    miss = cache.missing_pairs(shas_26, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if miss:
        raise RuntimeError(f"Baseline 26x26 matrix missing {len(miss)} pairs: {miss[:5]}")
    M_26, _, _ = cache.build_matrix(shas_26, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_26 = cache.build_cells_map(shas_26, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    return pop_26, cache, M_26, cells_26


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
            "solver": "explicit_stage5_train_meta",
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


def _solve_bounded_minimax_lp(
    M: np.ndarray,
    eligible_indices: Sequence[int],
    names: Sequence[str],
    *,
    min_w: float,
    max_w: float,
) -> Dict[str, Any]:
    """
    Exact Two-Phase Simplex LP (pure NumPy via `rl.nash_psro._simplex_min_lp`) minimizing
    max_a (M[a, S] @ p) subject to: sum(p) == 1.0 and min_w <= p_i <= max_w for all i in S.
    """
    S = list(eligible_indices)
    n_s = len(S)
    n_a = M.shape[0]
    assert n_s * min_w <= 1.0 + 1e-9 and n_s * max_w >= 1.0 - 1e-9
    M_AS = M[:, S].astype(np.float64)
    # Substitute p_i = min_w + q_i, with 0 <= q_i <= (max_w - min_w)
    # Variables x = [q (n_s), v (1), s_att (n_a), u_cap (n_s)] >= 0
    n_vars = n_s + 1 + n_a + n_s
    n_rows = n_a + 1 + n_s
    c = np.zeros(n_vars, dtype=np.float64)
    c[n_s] = 1.0
    A_eq = np.zeros((n_rows, n_vars), dtype=np.float64)
    b_eq = np.zeros(n_rows, dtype=np.float64)

    # 1) M_AS @ q - v + s_att = -(M_AS @ (min_w * 1))
    A_eq[:n_a, :n_s] = M_AS
    A_eq[:n_a, n_s] = -1.0
    A_eq[:n_a, n_s + 1 : n_s + 1 + n_a] = np.eye(n_a, dtype=np.float64)
    b_eq[:n_a] = -(M_AS @ np.full(n_s, min_w, dtype=np.float64))

    # 2) sum(q) = 1.0 - n_s * min_w
    A_eq[n_a, :n_s] = 1.0
    b_eq[n_a] = 1.0 - n_s * min_w

    # 3) q_i + u_i = max_w - min_w
    A_eq[n_a + 1 :, :n_s] = np.eye(n_s, dtype=np.float64)
    A_eq[n_a + 1 :, n_s + 1 + n_a :] = np.eye(n_s, dtype=np.float64)
    b_eq[n_a + 1 :] = max_w - min_w

    sol = _simplex_min_lp(c, A_eq, b_eq)
    if sol is None:
        raise RuntimeError(f"Bounded minimax simplex LP failed for [{min_w}, {max_w}]")
    p_sub = np.clip(min_w + sol[:n_s], min_w, max_w)
    p_sub /= float(p_sub.sum())
    att_wrs = M_AS @ p_sub
    worst_idx = int(np.argmax(att_wrs))
    v_val = float(att_wrs[worst_idx])
    eff_sup = float(1.0 / np.sum(np.square(p_sub)))
    w_full = np.zeros(M.shape[0], dtype=np.float64)
    for loc_i, glob_i in enumerate(S):
        w_full[glob_i] = float(p_sub[loc_i])
    return {
        "solver": f"simplex_bounded_minimax_lp_[{min_w:.2f},{max_w:.2f}]",
        "minimax_attacker_wr": v_val,
        "minimax_attacker_wr_pct": round(100.0 * v_val, 4),
        "worst_attacker_idx": worst_idx,
        "worst_attacker_name": str(names[worst_idx]),
        "eff_support": eff_sup,
        "max_weight": float(np.max(p_sub)),
        "min_weight": float(np.min(p_sub)),
        "weights": w_full,
        "weights_by_name": {str(names[i]): float(w_full[i]) for i in range(len(names))},
        "sub_weights_by_name": {str(names[glob_i]): float(p_sub[loc_i]) for loc_i, glob_i in enumerate(S)},
        "attacker_wr_by_name": {str(names[i]): float(att_wrs[i]) for i in range(len(names))},
    }


def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _compute_pairwise_correlations(M: np.ndarray, names: Sequence[str], targets: Sequence[str], n_base: int = 26) -> Dict[str, Any]:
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
    elig_s45_mains = [
        i for i, m in enumerate(pop)
        if str(m["role"]) == "main" and (str(m["name"]).startswith("farm_s4_") or str(m["name"]).startswith("farm_s5_"))
    ]

    dm = solve_restricted_minimax_deploy(M, eligible_indices=elig_all_mains, names=names)
    dm_farm = solve_restricted_minimax_deploy(M, eligible_indices=elig_farm_mains, names=names)
    dm_s45 = solve_restricted_minimax_deploy(M, eligible_indices=elig_s45_mains, names=names) if elig_s45_mains else None
    sym_nash = solve_symmetric_nash(M, n_boot=0)

    farm_share_pct = 100.0 * sum(
        float(w) for nm, w in dm["weights_by_name"].items() if str(nm).startswith("farm_")
    )
    s5_farm_share_pct = 100.0 * sum(
        float(w) for nm, w in dm["weights_by_name"].items() if str(nm).startswith("farm_s5_")
    )
    s45_farm_share_pct = 100.0 * sum(
        float(w) for nm, w in dm["weights_by_name"].items()
        if str(nm).startswith("farm_s4_") or str(nm).startswith("farm_s5_")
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
            "s5_farming_deploy_share_pct": round(s5_farm_share_pct, 4),
            "s45_farming_deploy_share_pct": round(s45_farm_share_pct, 4),
            "farming_only_lp": {
                "minimax_attacker_wr_pct": round(100.0 * float(dm_farm["minimax_attacker_wr"]), 4),
                "worst_attacker_name": str(dm_farm["worst_attacker_name"]),
                "eff_support": round(float(dm_farm["eff_support"]), 4),
                "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm_farm["weights_by_name"].items() if v > 1e-4},
            },
            "s45_only_lp": (
                {
                    "minimax_attacker_wr_pct": round(100.0 * float(dm_s45["minimax_attacker_wr"]), 4),
                    "worst_attacker_name": str(dm_s45["worst_attacker_name"]),
                    "eff_support": round(float(dm_s45["eff_support"]), 4),
                    "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm_s45["weights_by_name"].items() if v > 1e-4},
                }
                if dm_s45 is not None else None
            ),
        },
        deploy_minimax=dm,
    )
    _log(
        f"[{phase}] Exact LP ({len(pop)}x{len(pop)}, {len(elig_all_mains)} mains): "
        f"All={100.0 * dm['minimax_attacker_wr']:.2f}% (worst={dm['worst_attacker_name']}, "
        f"eff_sup={dm['eff_support']:.2f}, FarmShare={farm_share_pct:.2f}%, S4+5={s45_farm_share_pct:.2f}%) | "
        f"FarmOnly={100.0 * dm_farm['minimax_attacker_wr']:.2f}% (worst={dm_farm['worst_attacker_name']}, "
        f"eff_sup={dm_farm['eff_support']:.2f}) | "
        f"S4+5Only={100.0 * dm_s45['minimax_attacker_wr']:.2f}%\n"
        f"  All-Main Deploy: "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm["weights_by_name"].items() if v > 1e-4)
        + "\n  Farm-Only Deploy: "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm_farm["weights_by_name"].items() if v > 1e-4)
    )
    return {
        "names": names,
        "minimax_attacker_wr_pct": round(100.0 * float(dm["minimax_attacker_wr"]), 4),
        "worst_attacker_name": str(dm["worst_attacker_name"]),
        "eff_support": round(float(dm["eff_support"]), 4),
        "farming_deploy_share_pct": round(farm_share_pct, 4),
        "s5_farming_deploy_share_pct": round(s5_farm_share_pct, 4),
        "s45_farming_deploy_share_pct": round(s45_farm_share_pct, 4),
        "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm["weights_by_name"].items()},
        "attacker_wrs_pct": {k: round(100.0 * float(v), 4) for k, v in dm["attacker_wr_by_name"].items()},
        "farming_only_lp": {
            "minimax_attacker_wr_pct": round(100.0 * float(dm_farm["minimax_attacker_wr"]), 4),
            "worst_attacker_name": str(dm_farm["worst_attacker_name"]),
            "eff_support": round(float(dm_farm["eff_support"]), 4),
            "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm_farm["weights_by_name"].items() if v > 1e-4},
            "attacker_wrs_pct": {k: round(100.0 * float(v), 4) for k, v in dm_farm["attacker_wr_by_name"].items()},
        },
        "s45_only_lp": (
            {
                "minimax_attacker_wr_pct": round(100.0 * float(dm_s45["minimax_attacker_wr"]), 4),
                "worst_attacker_name": str(dm_s45["worst_attacker_name"]),
                "eff_support": round(float(dm_s45["eff_support"]), 4),
                "weights_pct": {k: round(100.0 * float(v), 4) for k, v in dm_s45["weights_by_name"].items() if v > 1e-4},
                "attacker_wrs_pct": {k: round(100.0 * float(v), 4) for k, v in dm_s45["attacker_wr_by_name"].items()},
            }
            if dm_s45 is not None else None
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
        m = re.search(r"SubBrfP2Leak=\s*([0-9.]+%\([0-9]+/[0-9]+\)|[0-9.]+%|n/a(?:\(0/0\))?)", ln)
        return m.group(1) if m else None

    def _extract_repov(ln: str) -> Optional[str]:
        m = re.search(r"RepOv=\(([0-9]+/[0-9]+)\)", ln)
        return m.group(1) if m else None

    rep30_sum, pre10_sum = 0, 0
    for ln in dagger_lines:
        m_ov = re.search(r"RepOv=\(([0-9]+)/([0-9]+)\)", ln)
        if m_ov:
            rep30_sum += int(m_ov.group(1))
            pre10_sum += int(m_ov.group(2))

    out: Dict[str, Any] = {
        "first_line": first,
        "final_line": last,
        "sub_brf_p2_leak_start": _extract_leak(first),
        "sub_brf_p2_leak_final": _extract_leak(last),
        "repov_start": _extract_repov(first),
        "repov_final": _extract_repov(last),
        "repov_logged_sum_rep30": rep30_sum,
        "repov_logged_sum_pre10": pre10_sum,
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
# Step 5.0 — Lossless Cache Import & Shared 50/50 Mixed Fork JSON
# =============================================================================

def run_step_5_0(sim_hash: str) -> Dict[str, Any]:
    tag = "step_5_0_init_and_fork_json"
    _log("=== STEP 5.0: Lossless 325/325 Cache Import, Admit farm_s4_wB (Archetype #2), Shared 50/50 Fork JSON ===")
    pop_26, _, M_26, _ = _ensure_league_26_and_cache(sim_hash)

    fork_cfg = {
        "schema": "v5_fork_stages_v1",
        "description": (
            "Stage-5 shared 50/50 mixed fork curriculum: equal weight on R16-R28 v2026.4 "
            "(pre-MOAB SMFC setups) and R18-R28 v2026.5 (BRF+ZOMG stress), annealing "
            "prob 0.30 -> 0.20 over U0..U250 and holding 0.20 through the entire 500u KLA=0 pure-RL tail."
        ),
        "stages": [
            {
                "name": "s5_50_50_anneal",
                "start_upd": 0,
                "end_upd": 250,
                "schedule": "linear",
                "prob_start": 0.30,
                "prob_end": 0.20,
                "archives": [
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.5},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.5},
                ],
            },
            {
                "name": "s5_50_50_tail_hold",
                "start_upd": 250,
                "end_upd": 2000,
                "schedule": "linear",
                "prob_start": 0.20,
                "prob_end": 0.20,
                "archives": [
                    {"path": FORK_ARCHIVE_V4_TRAIN, "weight": 0.5},
                    {"path": FORK_ARCHIVE_V5_TRAIN, "weight": 0.5},
                ],
            },
        ],
    }
    _write_json_atomic(FORK_STAGES_JSON, fork_cfg)

    # Validate ForkStageScheduler parses cleanly
    from rl.train_v5 import ForkStageScheduler
    sched = ForkStageScheduler.from_json(FORK_STAGES_JSON)
    r0 = sched.resolve(0)
    r250 = sched.resolve(250)
    r1049 = sched.resolve(1049)
    assert abs(r0["fork_prob"] - 0.30) < 1e-6, f"Unexpected u=0 fork_prob={r0['fork_prob']}"
    assert abs(r250["fork_prob"] - 0.20) < 1e-6, f"Unexpected u=250 fork_prob={r250['fork_prob']}"
    assert abs(r1049["fork_prob"] - 0.20) < 1e-6, f"Unexpected u=1049 fork_prob={r1049['fork_prob']}"

    # Verify farm_s4_wB (Archetype #2) full audit summary
    s4_wb_full = _extract_full_summary(_read_json(S4_LOG_ROOT / "farm_s4_wB_u0950_full.json"))
    info = {
        "sim_hash": sim_hash,
        "cached_26x26_pairs": 325,
        "league_26_count": len(pop_26),
        "matrix_shape": list(M_26.shape),
        "fork_stages_json": str(FORK_STAGES_JSON),
        "fork_prob_check": {"u0": r0["fork_prob"], "u250": r250["fork_prob"], "u1049": r1049["fork_prob"]},
        "archetype2_farm_s4_wB": {
            "ckpt": str((S4_CKPT_ROOT / "farm_s4_wB" / "ckpt_u950.pt").resolve()),
            "tier1_passed": s4_wb_full["tier1_passed"],
            "m4_mean_wr": s4_wb_full["m4_mean_wr"],
            "early_farm_pct": s4_wb_full["early_farm_pct"],
        },
    }
    _mark_done(tag, info)
    _log(
        f"[Step 5.0 OK] 325/325 26x26 pairs verified | fork_stages_50_50.json validated "
        f"(u0={r0['fork_prob']:.2f}, u250={r250['fork_prob']:.2f}, u1049={r1049['fork_prob']:.2f}) | "
        f"Archetype #2 farm_s4_wB admitted (T1={s4_wb_full['tier1_passed']}/20, M4={s4_wb_full['m4_mean_wr']:.2f}%)"
    )
    return info


# =============================================================================
# Step 5.1 — 0-1-Free, Early-Republic (R12-R16), 50/50-Fork DAgger v5
# =============================================================================

def run_step_5_1(sim_hash: str) -> Dict[str, Any]:
    tag = "step_5_1_seed_v5"
    if _is_done(tag) and SEED_V5_CKPT.is_file() and (LOG_ROOT / "seed_v5_fast.json").is_file():
        _log("[Step 5.1] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 5.1: 0-1-Free, Early-Republic (R12-R16), 50/50-Fork DAgger v5 -> v5_farm_seed_v5.pt ===")
    opp_ckpts = [
        str(S4_CKPT_ROOT / "exp_farm4_cross" / "latest.pt"),
        str(R17_WAVE_B_DIR / "r16_s6_counter_b.pt"),
        str(R17_WAVE_B_DIR / "exp_r16_self.pt"),
        str(R17_WAVE_B_DIR / "exp_r17a_cross.pt"),
        str(R17_WAVE_B_DIR / "r17_s1_gen.pt"),
        str(S4_CKPT_ROOT / "farm_s4_wB" / "ckpt_u950.pt"),
    ]
    log_file = LOG_ROOT / "step5_1_dagger_v5.log"
    if not SEED_V5_CKPT.is_file():
        dt = _run_cmd(
            [
                PY_EXE, "rl/clone_v4_to_v5.py",
                "--teacher-mode", "dfa_ref",
                "--map-summary-dim", "48",
                "--map-paths", OFFSIDE_MAP,
                "--mode", "34",
                "--nonwait-weight", "3.0",
                "--macro-verb-weight", "8.0",
                "--farm-only-p2-neg-weight", "6.0",
                "--upg-p2-farm-ptr-weight", "4.0",
                "--teacher-early-republic",
                "--rep30-ptr-weight", "6.0",
                "--label-smooth", "0.005",
                "--label-smooth-wait-only",
                "--fork-archive", f"{FORK_ARCHIVE_V4_TRAIN},{FORK_ARCHIVE_V5_TRAIN}",
                "--fork-prob", "0.35",
                "--fork-include-bots",
                "--fork-burnin", "12",
                "--allow-hash-mismatch",
                "--opp-v5-ckpts", *opp_ckpts,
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
                "--seed", "542",
                "--log-every", "10",
                "--save-every", "350",
                "--tag", "v5_farm_seed_v5",
                "--out", str(SEED_V5_CKPT),
                "--log-file", str(log_file),
            ],
            desc="Step 5.1 DAgger v5 (0-1-Free, Early-Republic, 50/50 Forks) -> v5_farm_seed_v5.pt",
        )
    else:
        dt = 0.0
        _log(f"[Step 5.1] Reusing existing {SEED_V5_CKPT}")

    dagger_m = _parse_dagger_metrics(log_file)
    seed_rep = eval_offside_suite(SEED_V5_CKPT, "seed", "seed_v5_seed")
    fast_rep = eval_offside_suite(SEED_V5_CKPT, "fast", "seed_v5_fast")
    fast_sum = _extract_fast_summary(fast_rep)
    seed_m1 = seed_rep["modules"]["m1_farming_telemetry"]["pooled_full_games"]
    pre20 = eval_pre20_p2_probe(SEED_V5_CKPT, out_stem="seed_v5_pre20_p2", n_games=100, seed=58101)
    m5d_res = eval_m5d_bot_forks(
        SEED_V5_CKPT, bot_mode=BOT_MODE_DFA_REF, bot_label="DfaRef", n_games=100,
        out_stem="seed_v5_m5d_dfaref_100g", seed=55101,
    )

    info = {
        "sim_hash": sim_hash,
        "ckpt": str(SEED_V5_CKPT),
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
        "pre20_p2": pre20,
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
    _log(
        f"[Step 5.1 SUMMARY] SubBrfP2Leak: {dagger_m.get('sub_brf_p2_leak_start')} -> {dagger_m.get('sub_brf_p2_leak_final')} | "
        f"RepOv(final)={dagger_m.get('repov_final')} | SeedGate={info['seed_gate_passed']}/{info['seed_gate_total']} | "
        f"Seed M1: Max20={info['seed_m1']['max_20_plus']:.2f}, 1st20={info['seed_m1']['first_20_r']}R, "
        f"Peak30={info['seed_m1']['peak_30_r18']} | Fast M1: Max20={fast_sum['max_20_plus']:.2f}, "
        f"Conv={fast_sum['conv_ratio']:.3f}, 1st20={fast_sum['first_20_r']:.2f}R, Peak30={fast_sum['peak_30_r18']:.2f} | "
        f"pre20_P2={pre20['pre20_p2_per_g']:.4f}/g"
    )
    return info


# =============================================================================
# Step 5.2 — Archetype #1 Flagship Deep-Macro Branch (foundation 650u -> macro 1050u)
# =============================================================================

def run_step_5_2a_foundation(sim_hash: str) -> Dict[str, Any]:
    tag = "step_5_2a_foundation"
    fin_ckpt = FOUNDATION_SAVE_DIR / "ckpt_u650.pt"
    if _is_done(tag) and fin_ckpt.is_file():
        _log("[Step 5.2A] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 5.2A: farm_s5_foundation (650u, T=256, mode=34, maxR=20, ptr_coef=0.5, 50/50 forks) ===")
    pop_26, _, M_26, cells_26 = _ensure_league_26_and_cache(sim_hash)
    meta_json = _export_train_meta(
        pop_26, M_26, cells_26, FOUNDATION_26_WEIGHTS,
        LOG_ROOT / "meta_s5_foundation.json",
        "offside_farm_s5_foundation_train_meta",
        sim_hash,
    )

    if not fin_ckpt.is_file():
        log_file = LOG_ROOT / "farm_s5_foundation.log"
        dt = _run_cmd(
            [
                PY_EXE, "rl/train_v5.py",
                "--map-paths", OFFSIDE_MAP,
                "--map-summary-dim", "48",
                "--init-ckpt", str(SEED_V5_CKPT),
                "--save-dir", str(FOUNDATION_SAVE_DIR),
                "--run-name", "farm_s5_foundation",
                "--league-dir", str(LEAGUE_26_DIR),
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
                "--updates", "650",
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
                "--kl-anchor-ckpt", str(SEED_V5_CKPT),
                "--kl-anchor-coef", "0.045",
                "--kl-anchor-coef-end", "0.018",
                "--kl-anchor-anneal-end", "650",
                "--kl-anchor-max-round", "20",
                "--kl-anchor-nonwait-mult", "8.0",
                "--kl-anchor-ptr-coef", "0.5",
                "--fork-stages-json", str(FORK_STAGES_JSON),
                "--fork-include-bots",
                "--fork-burnin", "12",
                "--log-every", "10",
                "--save-every", "650",
                "--seed", "5101",
                "--log-file", str(log_file),
            ],
            desc="Step 5.2A Train farm_s5_foundation (650u, T=256, mode=34, ptr_coef=0.5)",
        )
        _prune_ckpt_dir(FOUNDATION_SAVE_DIR, ("ckpt_u650.pt",))
    else:
        dt = 0.0
        _log("[Step 5.2A] ckpt_u650.pt already exists; running probes.")

    rep = eval_offside_suite(fin_ckpt, "fast", "foundation_u0650_fast")
    fs = _extract_fast_summary(rep)
    pre20 = eval_pre20_p2_probe(fin_ckpt, out_stem="foundation_u0650_pre20_p2", n_games=100, seed=58201)
    h_r16 = eval_probe_h2h_100g(
        fin_ckpt, R17_WAVE_B_DIR / "r16_s6_counter_b.pt", opp_label="r16_s6_counter_b",
        out_stem="foundation_u0650_vs_r16_s6_100g", sim_hash=sim_hash, seed=56101,
    )
    h_er16 = eval_probe_h2h_100g(
        fin_ckpt, R17_WAVE_B_DIR / "exp_r16_self.pt", opp_label="exp_r16_self",
        out_stem="foundation_u0650_vs_exp_r16_self_100g", sim_hash=sim_hash, seed=56102,
    )

    info = {
        "sim_hash": sim_hash,
        "train_elapsed_s": round(dt, 1),
        "train_meta_json": str(meta_json),
        "ckpt": str(fin_ckpt.resolve()),
        "fast_summary": fs,
        "pre20_p2": pre20,
        "vs_r16_s6_100g": {"wr_pct": h_r16["wr_pct"], "wdl": h_r16["wdl"]},
        "vs_exp_r16_self_100g": {"wr_pct": h_er16["wr_pct"], "wdl": h_er16["wdl"]},
    }
    _mark_done(tag, info)
    _log(
        f"[Step 5.2A U650] Fast={fs['fast_passed']}/{fs['fast_total']} | "
        f"EF={fs['early_farm_pct']:.1f}% Max20={fs['max_20_plus']:.2f} Conv={fs['conv_ratio']:.3f} "
        f"1st20={fs['first_20_r']:.2f}R Peak30={fs['peak_30_r18']:.2f} | pre20_P2={pre20['pre20_p2_per_g']:.4f}/g | "
        f"DfaRef={fs['dfa_ref_wr']:.1f}% R13={fs['r13_pun_wr']:.1f}% M4={fs['m4_mean_wr']:.1f}% M5={fs['m5_randlock_wr']:.1f}% | "
        f"vs_r16s6={h_r16['wr_pct']:.1f}% vs_expR16={h_er16['wr_pct']:.1f}%"
    )
    return info


def _run_s5_main(
    *,
    sim_hash: str,
    run_name: str,
    tag: str,
    save_dir: Path,
    league_dir: Path,
    meta_json: Path,
    init_ckpt: Path,
    kl_anchor_ckpt: Path,
    mode: int,
    league_frac: float,
    v4_league_frac: float,
    updates: int,
    critic_warmup: int,
    lr: str,
    lr_end: str,
    ent_coef: str,
    ent_coef_end: str,
    kl_coef: str,
    kl_anneal_end: int,
    kl_max_round: int,
    kl_nw_mult: str,
    kl_ptr_coef: float,
    save_every: int,
    probe_updates: Sequence[int],
    seed: int,
    probe_seed_base: int,
    probe_opps: Sequence[Tuple[str, Path]],
) -> Dict[str, Any]:
    final_ckpt = save_dir / f"ckpt_u{updates}.pt"
    if _is_done(tag) and final_ckpt.is_file():
        _log(f"[{run_name}] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log(
        f"=== TRAIN {run_name}: {updates}u, T=256, mode={mode}, "
        f"init={init_ckpt.parent.name}/{init_ckpt.name}, anchor={kl_anchor_ckpt.parent.name}/{kl_anchor_ckpt.name}, "
        f"KLA {kl_coef}->0@U{kl_anneal_end} (maxR={kl_max_round}, nw={kl_nw_mult}, ptr={kl_ptr_coef}), "
        f"{updates - kl_anneal_end}u Pure-RL Tail ==="
    )

    if not final_ckpt.is_file():
        log_file = LOG_ROOT / f"{run_name}.log"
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
            "--critic-warmup-updates", str(critic_warmup),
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
            "--fork-stages-json", str(FORK_STAGES_JSON),
            "--fork-include-bots",
            "--fork-burnin", "12",
            "--log-every", "10",
            "--save-every", str(save_every),
            "--seed", str(seed),
            "--log-file", str(log_file),
        ]
        if kl_ptr_coef > 0.0:
            cmd.extend(["--kl-anchor-ptr-coef", str(kl_ptr_coef)])
        dt = _run_cmd(cmd, desc=f"Train {run_name} ({updates}u, T=256, mode={mode})")
        _prune_ckpt_dir(save_dir, [f"ckpt_u{u}.pt" for u in probe_updates])
    else:
        dt = 0.0
        _log(f"[{run_name}] {final_ckpt.name} already exists; running any missing probes.")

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
        probes[f"u{u}"] = {**fs, "pre20_p2_per_g": p2["pre20_p2_per_g"], "sub_brf_p2_per_g": p2["sub_brf_p2_per_g"], **opp_res}
        ps = probes[f"u{u}"]
        _log(
            f"[{run_name} U{u}] Fast={ps['fast_passed']}/{ps['fast_total']} | "
            f"EF={ps['early_farm_pct']:.1f}% Max20={ps['max_20_plus']:.2f} Conv={ps['conv_ratio']:.3f} "
            f"1st20={ps['first_20_r']:.2f}R Peak30={ps['peak_30_r18']:.2f} pre20P2={ps['pre20_p2_per_g']:.4f} | "
            f"DfaRef={ps['dfa_ref_wr']:.1f}% R13={ps['r13_pun_wr']:.1f}% M4={ps['m4_mean_wr']:.1f}% M5={ps['m5_randlock_wr']:.1f}%"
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


def run_step_5_2b_macro(sim_hash: str) -> Dict[str, Any]:
    pop_26, _, M_26, cells_26 = _ensure_league_26_and_cache(sim_hash)
    meta_json = _export_train_meta(
        pop_26, M_26, cells_26, MACRO_26_WEIGHTS,
        LOG_ROOT / "meta_s5_macro.json",
        "offside_farm_s5_macro_train_meta",
        sim_hash,
    )
    f_ckpt = FOUNDATION_SAVE_DIR / "ckpt_u650.pt"
    return _run_s5_main(
        sim_hash=sim_hash,
        run_name="farm_s5_macro",
        tag="step_5_2b_farm_s5_macro",
        save_dir=MACRO_SAVE_DIR,
        league_dir=LEAGUE_26_DIR,
        meta_json=meta_json,
        init_ckpt=f_ckpt,
        kl_anchor_ckpt=f_ckpt,
        mode=34,
        league_frac=0.78,
        v4_league_frac=0.09375,
        updates=1050,
        critic_warmup=40,
        lr="9e-5",
        lr_end="3e-5",
        ent_coef="0.0020",
        ent_coef_end="0.0004",
        kl_coef="0.032",
        kl_anneal_end=550,
        kl_max_round=18,
        kl_nw_mult="6.0",
        kl_ptr_coef=0.5,
        save_every=550,
        probe_updates=(550, 1050),
        seed=5201,
        probe_seed_base=56200,
        probe_opps=[
            ("r16_s6", R17_WAVE_B_DIR / "r16_s6_counter_b.pt"),
            ("exp_r16_self", R17_WAVE_B_DIR / "exp_r16_self.pt"),
            ("exp_farm4_cross", S4_CKPT_ROOT / "exp_farm4_cross" / "latest.pt"),
        ],
    )


# =============================================================================
# Step 5.3 — TWO Genuinely Orthogonal Distinct-Lineage Farming Specialists
# =============================================================================

def run_step_5_3_jugg_def(sim_hash: str) -> Dict[str, Any]:
    pop_26, _, M_26, cells_26 = _ensure_league_26_and_cache(sim_hash)
    meta_json = _export_train_meta(
        pop_26, M_26, cells_26, JUGG_DEF_26_WEIGHTS,
        LOG_ROOT / "meta_s5_jugg_def.json",
        "offside_farm_s5_jugg_def_train_meta",
        sim_hash,
    )
    init_ck = S2_CKPT_ROOT / "farm_s2_combat" / "ckpt_u1000.pt"
    return _run_s5_main(
        sim_hash=sim_hash,
        run_name="farm_s5_jugg_def",
        tag="step_5_3_farm_s5_jugg_def",
        save_dir=JUGG_DEF_SAVE_DIR,
        league_dir=LEAGUE_26_DIR,
        meta_json=meta_json,
        init_ckpt=init_ck,
        kl_anchor_ckpt=init_ck,
        mode=34,
        league_frac=0.80,
        v4_league_frac=0.0625,
        updates=750,
        critic_warmup=30,
        lr="1.0e-4",
        lr_end="3.5e-5",
        ent_coef="0.0022",
        ent_coef_end="0.0005",
        kl_coef="0.018",
        kl_anneal_end=250,
        kl_max_round=12,
        kl_nw_mult="6.0",
        kl_ptr_coef=0.0,
        save_every=250,
        probe_updates=(250, 750),
        seed=5302,
        probe_seed_base=56300,
        probe_opps=[
            ("r16_s6", R17_WAVE_B_DIR / "r16_s6_counter_b.pt"),
            ("exp_r16_self", R17_WAVE_B_DIR / "exp_r16_self.pt"),
            ("exp_farm4_cross", S4_CKPT_ROOT / "exp_farm4_cross" / "latest.pt"),
        ],
    )


def run_step_5_3_aggro_tempo(sim_hash: str) -> Dict[str, Any]:
    pop_26, _, M_26, cells_26 = _ensure_league_26_and_cache(sim_hash)
    macro_ckpt = MACRO_SAVE_DIR / "ckpt_u1050.pt"
    if not macro_ckpt.is_file():
        raise FileNotFoundError(f"Missing farm_s5_macro ckpt required for 27-member league: {macro_ckpt}")

    members_27_spec = list(BASELINE_26_MEMBERS) + [
        {"name": "farm_s5_macro", "role": "main", "src": str(macro_ckpt)},
    ]
    pop_27 = _populate_league(members_27_spec, LEAGUE_27_DIR, clean=True)
    names_27 = [m["name"] for m in pop_27]
    M_27 = np.full((27, 27), 0.5, dtype=np.float64)
    M_27[:26, :26] = M_26
    weights_27 = _build_exact_weights(names_27, AGGRO_TEMPO_27_EXPLICIT)
    meta_json = _export_train_meta(
        pop_27, M_27, cells_26, weights_27,
        LOG_ROOT / "meta_s5_aggro_tempo.json",
        "offside_farm_s5_aggro_tempo_train_meta",
        sim_hash,
    )
    init_ck = S4_CKPT_ROOT / "farm_s4_counter" / "ckpt_u1000.pt"
    return _run_s5_main(
        sim_hash=sim_hash,
        run_name="farm_s5_aggro_tempo",
        tag="step_5_3_farm_s5_aggro_tempo",
        save_dir=AGGRO_TEMPO_SAVE_DIR,
        league_dir=LEAGUE_27_DIR,
        meta_json=meta_json,
        init_ckpt=init_ck,
        kl_anchor_ckpt=init_ck,
        mode=30,
        league_frac=0.82,
        v4_league_frac=0.0625,
        updates=750,
        critic_warmup=30,
        lr="1.0e-4",
        lr_end="3.5e-5",
        ent_coef="0.0022",
        ent_coef_end="0.0005",
        kl_coef="0.015",
        kl_anneal_end=250,
        kl_max_round=10,
        kl_nw_mult="6.0",
        kl_ptr_coef=0.0,
        save_every=250,
        probe_updates=(250, 750),
        seed=5403,
        probe_seed_base=56400,
        probe_opps=[
            ("farm_s4_wB", S4_CKPT_ROOT / "farm_s4_wB" / "ckpt_u950.pt"),
            ("farm_s5_macro", macro_ckpt),
            ("r16_s6", R17_WAVE_B_DIR / "r16_s6_counter_b.pt"),
        ],
    )


# =============================================================================
# Step 5.4 — Round-1 29x29 H2H, Round-1.5 Mini-Exploiters & Round-2 Wave-B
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
    m5d_dfa = eval_m5d_bot_forks(
        ckpt, bot_mode=BOT_MODE_DFA_REF, bot_label="DfaRef", n_games=200,
        out_stem=f"{label}_m5d_dfaref_200g", seed=55500 + seed_offset,
    )
    m5d_gm = eval_m5d_bot_forks(
        ckpt, bot_mode=BOT_MODE_GRANDMASTER, bot_label="Grandmaster", n_games=200,
        out_stem=f"{label}_m5d_gm_200g", seed=55600 + seed_offset,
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


def run_step_5_4_r1_29x29(sim_hash: str) -> Dict[str, Any]:
    tag = "step_5_4_r1_29x29"
    if _is_done(tag):
        _log("[Step 5.4 R1 29x29] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 5.4 PART 1: Round-1 Full Audits (3 S5 Mains) + Incremental 29x29 H2H & 4-Main Portfolio ===")
    r1_specs = [
        ("farm_s5_macro", MACRO_SAVE_DIR / "ckpt_u1050.pt", "farm_s5_macro_u1050_full", 0),
        ("farm_s5_jugg_def", JUGG_DEF_SAVE_DIR / "ckpt_u750.pt", "farm_s5_jugg_def_u0750_full", 200),
        ("farm_s5_aggro_tempo", AGGRO_TEMPO_SAVE_DIR / "ckpt_u750.pt", "farm_s5_aggro_tempo_u0750_full", 400),
    ]

    full_summaries: Dict[str, Dict[str, Any]] = {}
    m5d_full: Dict[str, Dict[str, Any]] = {}
    for label, ck, stem, s_off in r1_specs:
        fs, m5d_s = _run_full_audit_bundle(label, ck, stem, s_off)
        full_summaries[label] = fs
        m5d_full[label] = m5d_s

    pop_26, cache, _, _ = _ensure_league_26_and_cache(sim_hash)
    m4_shas = {m["name"]: m["sha256"] for m in pop_26[:10]}
    pop_29: List[Dict[str, Any]] = [dict(m) for m in pop_26]
    for label, ck, stem, _ in r1_specs:
        ck_sha = sha256_file(ck)
        _import_m4_from_full_eval(ck_sha, LOG_ROOT / f"{stem}.json", m4_shas, cache, sim_hash)
        pop_29.append({
            "name": label,
            "role": "main",
            "path": str(ck.resolve()),
            "sha256": ck_sha,
        })

    _eval_missing_h2h_pairs_gpu(pop_29, cache, sim_hash, tag_prefix="r1_29x29", seed_base=530000)
    lp29 = _solve_and_export_lp(pop_29, cache, sim_hash, LOG_ROOT / "payoff_29x29_lp.json", "offside_farm_s5_29x29_lp")

    names_29 = [m["name"] for m in pop_29]
    shas_29 = [m["sha256"] for m in pop_29]
    M_29, _, _ = cache.build_matrix(shas_29, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    ortho_4 = _compute_pairwise_correlations(M_29, names_29, R1_4MAIN_PORTFOLIO_NAMES, n_base=26)
    _log(
        f"[R1 4-Main Orthogonality r across 26 baselines] "
        f"mean_r={ortho_4['mean_r']:+.3f}, mean|r|={ortho_4['mean_abs_r']:.3f}, "
        f"max_r={ortho_4['max_r']:+.3f}, min_r={ortho_4['min_r']:+.3f} | {ortho_4['pairs']}"
    )

    elig_4 = [names_29.index(nm) for nm in R1_4MAIN_PORTFOLIO_NAMES]
    basin_4 = {nm: [names_29.index(nm)] for nm in R1_4MAIN_PORTFOLIO_NAMES}
    bf4_hard = solve_basin_floored_deploy_minimax(
        M_29,
        eligible_indices=elig_4,
        basin_groups=basin_4,
        min_basin_weight=0.15,
        hard_basins=list(R1_4MAIN_PORTFOLIO_NAMES),
        max_penalty_pp=3.0,
        attacker_indices=list(range(29)),
        names=names_29,
    )
    if float(bf4_hard["eff_support"]) >= 3.2 - 1e-6:
        r1_port = bf4_hard
        r1_mode = "basin_floored_hard_015"
    else:
        _log(
            f"[R1 4-Main Portfolio] Hard 0.15 floor gave eff_sup={bf4_hard['eff_support']:.3f} (<3.2); "
            f"solving bounded minimax LP [0.15, 0.42] to guarantee eff_sup >= 3.2."
        )
        r1_port = _solve_bounded_minimax_lp(M_29, elig_4, names_29, min_w=0.15, max_w=0.42)
        r1_mode = "bounded_minimax_015_042"

    r1_targets = [dict(m) for m in pop_29 if m["name"] in R1_4MAIN_PORTFOLIO_NAMES]
    r1_targets = _populate_league(r1_targets, M6_R1_4MAIN_LEAGUE_DIR, clean=True)
    t_names = [m["name"] for m in r1_targets]
    t_shas = [m["sha256"] for m in r1_targets]
    M_4, _, _ = cache.build_matrix(t_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_4 = cache.build_cells_map(t_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    w_port = np.array([float(r1_port["weights_by_name"][nm]) for nm in t_names], dtype=np.float64)
    w_port /= float(w_port.sum())
    eff_sup_4 = float(1.0 / np.sum(np.square(w_port)))
    assert eff_sup_4 >= 3.2 - 1e-6, f"R1 4-main portfolio eff_sup={eff_sup_4:.3f} < 3.2"

    r1_port_json = LOG_ROOT / "r1_4main_portfolio.json"
    export_v5_payoff_json(
        r1_port_json,
        t_names,
        w_port,
        M_4,
        meta={
            "phase": "offside_farm_s5_r1_4main_portfolio",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": r1_mode,
            "paths": {m["name"]: m["league_path"] for m in r1_targets},
            "roles": {m["name"]: "main" for m in r1_targets},
            "cells": cells_4,
            "eff_support": round(eff_sup_4, 6),
            "minimax_attacker_wr_vs_29_pct": round(100.0 * float(r1_port["minimax_attacker_wr"]), 4),
            "worst_attacker_vs_29": str(r1_port["worst_attacker_name"]),
        },
    )
    port_w_map = {nm: float(w) for nm, w in zip(t_names, w_port.tolist())}
    _log(
        f"[R1 4-Main Portfolio ({r1_mode})] eff_sup={eff_sup_4:.3f} (>=3.2) | "
        f"minimax_vs_29={100.0 * r1_port['minimax_attacker_wr']:.2f}% (worst={r1_port['worst_attacker_name']}) | "
        + ", ".join(f"{nm}={100.0 * port_w_map[nm]:.2f}%" for nm in t_names)
    )

    info = {
        "sim_hash": sim_hash,
        "pop_29": pop_29,
        "full_summaries": full_summaries,
        "m5d_full": m5d_full,
        "orthogonality_4main": ortho_4,
        "lp_29x29": lp29,
        "r1_4main_portfolio_json": str(r1_port_json),
        "r1_4main_portfolio_mode": r1_mode,
        "r1_4main_weights": port_w_map,
        "r1_4main_eff_support": round(eff_sup_4, 4),
        "r1_4main_minimax_vs_29_pct": round(100.0 * float(r1_port["minimax_attacker_wr"]), 4),
        "r1_4main_worst_attacker": str(r1_port["worst_attacker_name"]),
    }
    _mark_done(tag, info)
    return info


def run_step_5_4_mini_exploiters(sim_hash: str) -> Dict[str, Any]:
    tag = "step_5_4_mini_exploiters"
    if _is_done(tag):
        _log("[Step 5.4 Mini-Exploiters] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 5.4 PART 2: Round-1.5 Fast Dual-Basin Mini-Exploiters (2 x 350u @ T=256, K_sim=4) ===")
    r1 = _read_json(_done_path("step_5_4_r1_29x29"))
    pop_29: List[Dict[str, Any]] = list(r1["pop_29"])
    port_w_map: Dict[str, float] = {k: float(v) for k, v in r1["r1_4main_weights"].items()}
    r1_port_json = Path(str(r1["r1_4main_portfolio_json"]))
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    r1_targets = [m for m in pop_29 if m["name"] in port_w_map]

    self_init_name = max(port_w_map.keys(), key=lambda nm: port_w_map[nm])
    self_init_path = next(m["path"] for m in pop_29 if m["name"] == self_init_name)

    non_s5_cands = [m["name"] for m in pop_29 if not m["name"].startswith("farm_s5_")]
    cand_evs: Dict[str, float] = {}
    for cname in non_s5_cands:
        c_sha = next(m["sha256"] for m in pop_29 if m["name"] == cname)
        ev = 0.0
        for tm in r1_targets:
            if cname == tm["name"]:
                ev += port_w_map[tm["name"]] * 0.5
            else:
                rec = cache.get(c_sha, tm["sha256"], sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
                assert rec is not None
                ev += port_w_map[tm["name"]] * float(rec["score"])
        cand_evs[cname] = ev
    # Prefer highest-EV non-farming (or non-portfolio) attacker for genuine cross-basin init
    cross_pool = [c for c in non_s5_cands if not c.startswith("farm_")]
    cross_init_name = max(cross_pool, key=lambda k: cand_evs[k])
    cross_init_path = next(m["path"] for m in pop_29 if m["name"] == cross_init_name)
    top5_evs = sorted(cand_evs.items(), key=lambda kv: kv[1], reverse=True)[:5]
    _log(
        f"[R1.5 Mini-Exp Inits] self={self_init_name} ({100.0 * port_w_map[self_init_name]:.1f}%) | "
        f"cross={cross_init_name} ({100.0 * cand_evs[cross_init_name]:.2f}% EV) | "
        f"top5={[(k, round(100.0 * v, 2)) for k, v in top5_evs]}"
    )

    exp_specs = [
        {"name": "exp_farm5a_self",  "init_ckpt": self_init_path,  "init_from": self_init_name,  "seed": 5511},
        {"name": "exp_farm5a_cross", "init_ckpt": cross_init_path, "init_from": cross_init_name, "seed": 5512},
    ]

    exp_info: Dict[str, Any] = {}
    for es in exp_specs:
        ename = es["name"]
        save_dir = CKPT_ROOT / ename
        latest_pt = save_dir / "latest.pt"
        log_file = LOG_ROOT / f"{ename}.log"
        e_tag = f"r15_train_{ename}"
        if _is_done(e_tag) and latest_pt.is_file():
            _log(f"[R1.5] {ename} already trained; skipping.")
            exp_info[ename] = _read_json(_done_path(e_tag))
            continue
        dt = _run_cmd(
            [
                PY_EXE, "rl/train_v5.py",
                "--map-paths", OFFSIDE_MAP,
                "--map-summary-dim", "48",
                "--init-ckpt", es["init_ckpt"],
                "--save-dir", str(save_dir),
                "--run-name", ename,
                "--league-dir", str(M6_R1_4MAIN_LEAGUE_DIR),
                "--league-frac", "1.0",
                "--pfsp-mode", "nash",
                "--payoff-json", str(r1_port_json),
                "--pfsp-k-sim", "4",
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
                "--updates", "350",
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
                "--save-every", "350",
                "--seed", str(es["seed"]),
                "--log-file", str(log_file),
            ],
            desc=f"R1.5 Train 350u Mini-Exploiter {ename} (init={es['init_from']})",
        )
        _prune_ckpt_dir(save_dir, ("latest.pt",))
        hyg = check_exploiter_hygiene(log_file, skip_warmup_updates=15)
        ei = {
            "name": ename,
            "init_from": es["init_from"],
            "seed": es["seed"],
            "train_elapsed_s": round(dt, 1),
            "latest_pt": str(latest_pt.resolve()),
            "sha256": sha256_file(latest_pt),
            "hygiene": hyg,
        }
        _mark_done(e_tag, ei)
        exp_info[ename] = ei
        _log(
            f"[R1.5 DONE] {ename}: healthy={hyg['healthy']} u100={hyg['u100_wr_pct']}% "
            f"peak={hyg['peak_wr_pct']}%@U{hyg['peak_wr_upd']} final={hyg['final_wr_pct']}% avgR={hyg['final_avg_r']}"
        )

    # Evaluate mini-exploiters vs the 4-main portfolio (8 pairs total) for diagnostic visibility
    diag_pop = list(r1_targets) + [
        {"name": es["name"], "role": "exploiter", "path": str((CKPT_ROOT / es["name"] / "latest.pt").resolve()),
         "sha256": sha256_file(CKPT_ROOT / es["name"] / "latest.pt")}
        for es in exp_specs
    ]
    _eval_missing_h2h_pairs_gpu(diag_pop, cache, sim_hash, tag_prefix="r15_mini_vs_4main", seed_base=535000)

    mix_diag: Dict[str, Any] = {}
    for es in exp_specs:
        ename = es["name"]
        e_sha = sha256_file(CKPT_ROOT / ename / "latest.pt")
        ps_d: Dict[str, float] = {}
        wdl_d: Dict[str, Tuple[int, int, int]] = {}
        ss_d: Dict[str, List[float]] = {}
        all_ss = True
        for tm in r1_targets:
            rec = cache.get(e_sha, tm["sha256"], sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            assert rec is not None
            ps_d[tm["name"]] = float(rec["score"])
            wdl_d[tm["name"]] = (int(rec["w"]), int(rec["d"]), int(rec["l"]))
            if rec.get("seed_scores"):
                ss_d[tm["name"]] = [float(x) for x in rec["seed_scores"]]
            else:
                all_ss = False
        ev = evaluate_exploiter_vs_nash_mixture(
            ps_d, port_w_map, seed_scores_by_member=(ss_d if all_ss else None), member_wdl=wdl_d,
            n_boot=5000, seed=53599, gate_threshold=0.75, stretch_threshold=0.68,
        )
        mix_diag[ename] = ev
        _log(
            f"[R1.5 Mini-Exp vs 4-Main] {ename}: mix_wr={ev['mixture_wr_pct']:.2f}% "
            f"CI95=[{ev['ci_lo_pct']:.1f},{ev['ci_hi_pct']:.1f}]% | "
            f"per_member={ {k: v['wr_pct'] for k, v in ev['per_member'].items()} }"
        )

    info = {
        "sim_hash": sim_hash,
        "self_init_name": self_init_name,
        "cross_init_name": cross_init_name,
        "exp_train_info": exp_info,
        "mini_mix_vs_4main": mix_diag,
    }
    _mark_done(tag, info)
    return info


def run_step_5_4_wave_b(sim_hash: str) -> Dict[str, Any]:
    tag = "step_5_4_farm_s5_wB"
    wb_final = WB_SAVE_DIR / "ckpt_u750.pt"
    if _is_done(tag) and wb_final.is_file():
        _log("[Step 5.4 Wave-B] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 5.4 PART 3: Round-2 Wave-B farm_s5_wB (750u, T=256, mode=34, 50/50 forks, 500u Pure-RL Tail) ===")
    r1 = _read_json(_done_path("step_5_4_r1_29x29"))
    pop_29: List[Dict[str, Any]] = list(r1["pop_29"])
    macro_fs = r1["full_summaries"]["farm_s5_macro"]
    s4_wb_fs = _extract_full_summary(_read_json(S4_LOG_ROOT / "farm_s4_wB_u0950_full.json"))

    macro_ckpt = MACRO_SAVE_DIR / "ckpt_u1050.pt"
    s4_wb_ckpt = S4_CKPT_ROOT / "farm_s4_wB" / "ckpt_u950.pt"
    found_ckpt = FOUNDATION_SAVE_DIR / "ckpt_u650.pt"

    # Decide Init & Anchor cleanly per Stage-5 design:
    # - Init = best of {farm_s5_macro, farm_s4_wB} (use farm_s4_wB if macro is slower on R13/M4 defense)
    # - Anchor = farm_s4_wB if farm_s5_macro already hit >=19/20 (preserves orthogonality vs macro!),
    #   else anchor to farm_s5_foundation if macro did not reach >=19/20 and we want macro-lift.
    if macro_fs["tier1_passed"] >= 19:
        anchor_ckpt = s4_wb_ckpt
        anchor_reason = f"farm_s5_macro already {macro_fs['tier1_passed']}/20 Tier-1 -> anchor wB to farm_s4_wB for orthogonality"
    elif macro_fs["max_20_plus"] >= 1.80 and macro_fs["peak_30_r18"] >= 0.80:
        anchor_ckpt = s4_wb_ckpt
        anchor_reason = f"farm_s5_macro cleared deep-macro ({macro_fs['max_20_plus']:.2f}, P30={macro_fs['peak_30_r18']:.2f}) -> anchor wB to farm_s4_wB for orthogonality"
    else:
        anchor_ckpt = found_ckpt
        anchor_reason = f"farm_s5_macro at {macro_fs['tier1_passed']}/20 (Max20={macro_fs['max_20_plus']:.2f}, P30={macro_fs['peak_30_r18']:.2f}) -> anchor wB to farm_s5_foundation"

    if macro_fs["m4_mean_wr"] >= s4_wb_fs["m4_mean_wr"] - 2.0 and macro_fs["r13_pun_wr"] >= 95.0:
        init_ckpt = macro_ckpt
        init_reason = f"farm_s5_macro strong on M4 ({macro_fs['m4_mean_wr']:.1f}%) & R13 ({macro_fs['r13_pun_wr']:.1f}%)"
    else:
        init_ckpt = s4_wb_ckpt
        init_reason = f"farm_s4_wB stronger on M4 ({s4_wb_fs['m4_mean_wr']:.1f}% vs {macro_fs['m4_mean_wr']:.1f}%) / R13 defense"

    _log(f"[Wave-B Init/Anchor] init={init_ckpt.parent.name}/{init_ckpt.name} ({init_reason}) | anchor={anchor_ckpt.parent.name}/{anchor_ckpt.name} ({anchor_reason})")

    members_31_spec = [
        {"name": m["name"], "role": m["role"], "src": m["path"]} for m in pop_29
    ] + [
        {"name": "exp_farm5a_self",  "role": "exploiter", "src": str((CKPT_ROOT / "exp_farm5a_self" / "latest.pt").resolve())},
        {"name": "exp_farm5a_cross", "role": "exploiter", "src": str((CKPT_ROOT / "exp_farm5a_cross" / "latest.pt").resolve())},
    ]
    pop_31 = _populate_league(members_31_spec, LEAGUE_31_DIR, clean=True)
    names_31 = [m["name"] for m in pop_31]
    M_31 = np.full((31, 31), 0.5, dtype=np.float64)
    weights_31 = _build_exact_weights(names_31, WB_31_EXPLICIT)
    meta_json = _export_train_meta(
        pop_31, M_31, {}, weights_31,
        LOG_ROOT / "meta_s5_wB.json",
        "offside_farm_s5_wB_train_meta",
        sim_hash,
    )

    res = _run_s5_main(
        sim_hash=sim_hash,
        run_name="farm_s5_wB",
        tag="step_5_4_farm_s5_wB_train",
        save_dir=WB_SAVE_DIR,
        league_dir=LEAGUE_31_DIR,
        meta_json=meta_json,
        init_ckpt=init_ckpt,
        kl_anchor_ckpt=anchor_ckpt,
        mode=34,
        league_frac=0.80,
        v4_league_frac=0.0625,
        updates=750,
        critic_warmup=30,
        lr="9.5e-5",
        lr_end="3.0e-5",
        ent_coef="0.0020",
        ent_coef_end="0.0004",
        kl_coef="0.020",
        kl_anneal_end=250,
        kl_max_round=12,
        kl_nw_mult="6.0",
        kl_ptr_coef=0.0,
        save_every=250,
        probe_updates=(250, 750),
        seed=5504,
        probe_seed_base=56500,
        probe_opps=[
            ("exp_farm5a_self", CKPT_ROOT / "exp_farm5a_self" / "latest.pt"),
            ("exp_farm5a_cross", CKPT_ROOT / "exp_farm5a_cross" / "latest.pt"),
            ("r16_s6", R17_WAVE_B_DIR / "r16_s6_counter_b.pt"),
        ],
    )
    res["init_reason"] = init_reason
    res["anchor_reason"] = anchor_reason
    _mark_done(tag, res)
    return res


# =============================================================================
# Step 5.5 — Full Audits, 30x30 Matrix, Final 5-Main Portfolio, M6 32x32 & Bundle
# =============================================================================

def run_step_5_5_30x30_and_5main(sim_hash: str) -> Dict[str, Any]:
    tag = "step_5_5_30x30_5main"
    if _is_done(tag):
        _log("[Step 5.5 30x30 & 5-Main] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 5.5 PART 1: Full Audit of farm_s5_wB, Clean 30x30 Exact LP & Final 5-Main Farming Portfolio ===")
    r1 = _read_json(_done_path("step_5_4_r1_29x29"))
    pop_29: List[Dict[str, Any]] = list(r1["pop_29"])
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)

    wb_ckpt = WB_SAVE_DIR / "ckpt_u750.pt"
    wb_fs, wb_m5d = _run_full_audit_bundle("farm_s5_wB", wb_ckpt, "farm_s5_wB_u0750_full", 600)

    # Also verify pre20_P2 on farm_s4_wB for complete comparative telemetry
    eval_pre20_p2_probe(S4_CKPT_ROOT / "farm_s4_wB" / "ckpt_u950.pt", out_stem="farm_s4_wB_u0950_pre20_p2", n_games=100, seed=58901)

    m4_shas = {m["name"]: m["sha256"] for m in pop_29[:10]}
    wb_sha = sha256_file(wb_ckpt)
    _import_m4_from_full_eval(wb_sha, LOG_ROOT / "farm_s5_wB_u0750_full.json", m4_shas, cache, sim_hash)

    pop_30: List[Dict[str, Any]] = [dict(m) for m in pop_29]
    pop_30.append({
        "name": "farm_s5_wB",
        "role": "main",
        "path": str(wb_ckpt.resolve()),
        "sha256": wb_sha,
    })

    _eval_missing_h2h_pairs_gpu(pop_30, cache, sim_hash, tag_prefix="final_30x30", seed_base=540000)
    lp30 = _solve_and_export_lp(pop_30, cache, sim_hash, LOG_ROOT / "payoff_30x30_lp.json", "offside_farm_s5_30x30_lp")

    names_30 = [m["name"] for m in pop_30]
    shas_30 = [m["sha256"] for m in pop_30]
    M_30, _, _ = cache.build_matrix(shas_30, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    ortho_5 = _compute_pairwise_correlations(M_30, names_30, FINAL_5MAIN_PORTFOLIO_NAMES, n_base=26)
    _log(
        f"[Final 5-Main Orthogonality r across 26 baselines] "
        f"mean_r={ortho_5['mean_r']:+.3f}, mean|r|={ortho_5['mean_abs_r']:.3f}, "
        f"max_r={ortho_5['max_r']:+.3f}, min_r={ortho_5['min_r']:+.3f}\n  pairs={ortho_5['pairs']}"
    )

    # Check EarlyFarm >= 90% across all 5 portfolio mains
    all_full_summaries: Dict[str, Dict[str, Any]] = dict(r1["full_summaries"])
    all_full_summaries["farm_s5_wB"] = wb_fs
    all_full_summaries["farm_s4_wB"] = _extract_full_summary(_read_json(S4_LOG_ROOT / "farm_s4_wB_u0950_full.json"))
    all_m5d_full: Dict[str, Dict[str, Any]] = dict(r1["m5d_full"])
    all_m5d_full["farm_s5_wB"] = wb_m5d

    ef_vet = {nm: round(float(all_full_summaries[nm]["early_farm_pct"]), 2) for nm in FINAL_5MAIN_PORTFOLIO_NAMES}
    _log(f"[Final 5-Main EarlyFarm% Audit] {ef_vet}")

    elig_5 = [names_30.index(nm) for nm in FINAL_5MAIN_PORTFOLIO_NAMES]
    basin_5 = {nm: [names_30.index(nm)] for nm in FINAL_5MAIN_PORTFOLIO_NAMES}

    # 1. Standard solve_basin_floored_deploy_minimax (hard 0.12 floor per basin)
    bf5_raw = solve_basin_floored_deploy_minimax(
        M_30,
        eligible_indices=elig_5,
        basin_groups=basin_5,
        min_basin_weight=0.12,
        hard_basins=list(FINAL_5MAIN_PORTFOLIO_NAMES),
        max_penalty_pp=3.0,
        attacker_indices=list(range(30)),
        names=names_30,
    )
    raw_max_w = max(float(bf5_raw["weights_by_name"][nm]) for nm in FINAL_5MAIN_PORTFOLIO_NAMES)
    raw_eff_sup = float(bf5_raw["eff_support"])

    if raw_max_w <= 0.35 + 1e-6 and raw_eff_sup >= 3.5 - 1e-6:
        port5 = bf5_raw
        port5_mode = "basin_floored_hard_012"
    else:
        _log(
            f"[Final 5-Main Portfolio] Uncapped hard-0.12 gave max_w={100.0 * raw_max_w:.2f}%, "
            f"eff_sup={raw_eff_sup:.3f}; solving exact bounded minimax LP [0.12, 0.35] (guarantees eff_sup >= 4.0)!"
        )
        port5 = _solve_bounded_minimax_lp(M_30, elig_5, names_30, min_w=0.12, max_w=0.35)
        port5_mode = "bounded_minimax_012_035"

    p5_targets = [dict(m) for m in pop_30 if m["name"] in FINAL_5MAIN_PORTFOLIO_NAMES]
    p5_targets = _populate_league(p5_targets, M6_FINAL_5MAIN_LEAGUE_DIR, clean=True)
    t_names = [m["name"] for m in p5_targets]
    t_shas = [m["sha256"] for m in p5_targets]
    M_5, _, _ = cache.build_matrix(t_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_5 = cache.build_cells_map(t_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    w_port = np.array([float(port5["weights_by_name"][nm]) for nm in t_names], dtype=np.float64)
    w_port /= float(w_port.sum())
    eff_sup_5 = float(1.0 / np.sum(np.square(w_port)))
    max_w_5 = float(np.max(w_port))
    min_w_5 = float(np.min(w_port))
    assert eff_sup_5 >= 3.5 - 1e-6, f"5-Main portfolio eff_sup={eff_sup_5:.3f} < 3.5!"
    assert max_w_5 <= 0.35 + 1e-6, f"5-Main portfolio max_w={max_w_5:.4f} > 0.35!"
    assert min_w_5 >= 0.12 - 1e-6, f"5-Main portfolio min_w={min_w_5:.4f} < 0.12!"

    port5_json = LOG_ROOT / "final_5main_farm_portfolio.json"
    export_v5_payoff_json(
        port5_json,
        t_names,
        w_port,
        M_5,
        meta={
            "phase": "offside_farm_s5_final_5main_portfolio",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": port5_mode,
            "paths": {m["name"]: m["league_path"] for m in p5_targets},
            "roles": {m["name"]: "main" for m in p5_targets},
            "cells": cells_5,
            "eff_support": round(eff_sup_5, 6),
            "max_weight": round(max_w_5, 6),
            "min_weight": round(min_w_5, 6),
            "early_farm_pct_by_member": ef_vet,
            "orthogonality_26base": ortho_5,
            "minimax_attacker_wr_vs_30_pct": round(100.0 * float(port5["minimax_attacker_wr"]), 4),
            "worst_attacker_vs_30": str(port5["worst_attacker_name"]),
            "uncapped_hard012_summary": {
                "eff_support": round(raw_eff_sup, 4),
                "max_weight": round(raw_max_w, 4),
                "minimax_attacker_wr_pct": round(100.0 * float(bf5_raw["minimax_attacker_wr"]), 4),
                "weights_pct": {nm: round(100.0 * float(bf5_raw["weights_by_name"][nm]), 2) for nm in t_names},
            },
        },
    )
    port_w_map = {nm: float(w) for nm, w in zip(t_names, w_port.tolist())}
    _log(
        f"[FINAL 5-MAIN PORTFOLIO ({port5_mode})] eff_sup={eff_sup_5:.3f} (>=3.5) "
        f"min_w={100.0 * min_w_5:.2f}% max_w={100.0 * max_w_5:.2f}% (<=35%) | "
        f"minimax_vs_30={100.0 * port5['minimax_attacker_wr']:.2f}% (worst={port5['worst_attacker_name']}) | "
        + ", ".join(f"{nm}={100.0 * port_w_map[nm]:.2f}%" for nm in t_names)
    )

    info = {
        "sim_hash": sim_hash,
        "pop_30": pop_30,
        "full_summaries": all_full_summaries,
        "m5d_full": all_m5d_full,
        "orthogonality_5main": ortho_5,
        "lp_30x30": lp30,
        "final_5main_portfolio_json": str(port5_json),
        "final_5main_portfolio_mode": port5_mode,
        "final_5main_weights": port_w_map,
        "final_5main_eff_support": round(eff_sup_5, 4),
        "final_5main_max_weight": round(max_w_5, 4),
        "final_5main_min_weight": round(min_w_5, 4),
        "final_5main_minimax_vs_30_pct": round(100.0 * float(port5["minimax_attacker_wr"]), 4),
        "final_5main_worst_attacker": str(port5["worst_attacker_name"]),
    }
    _mark_done(tag, info)
    return info


def run_step_5_5_final_m6_32x32(sim_hash: str) -> Dict[str, Any]:
    tag = "step_5_5_final_m6_32x32"
    if _is_done(tag):
        _log("[Step 5.5 Final M6 32x32] Already completed; loading summary.")
        return _read_json(_done_path(tag))

    _log("=== STEP 5.5 PART 2: Final Fresh 85.2M (650u) Dual-Basin M6 Audit vs 5-Main Portfolio (--pfsp-k-sim 5) & 32x32 LP ===")
    s30 = _read_json(_done_path("step_5_5_30x30_5main"))
    pop_30: List[Dict[str, Any]] = list(s30["pop_30"])
    port_w_map: Dict[str, float] = {k: float(v) for k, v in s30["final_5main_weights"].items()}
    port5_json = Path(str(s30["final_5main_portfolio_json"]))
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    p5_targets = [m for m in pop_30 if m["name"] in port_w_map]

    self_init_name = max(port_w_map.keys(), key=lambda nm: port_w_map[nm])
    self_init_path = next(m["path"] for m in pop_30 if m["name"] == self_init_name)

    non_farm_cands = [m["name"] for m in pop_30 if not m["name"].startswith("farm_")]
    cand_evs: Dict[str, float] = {}
    for cname in non_farm_cands:
        c_sha = next(m["sha256"] for m in pop_30 if m["name"] == cname)
        ev = 0.0
        for tm in p5_targets:
            rec = cache.get(c_sha, tm["sha256"], sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            assert rec is not None
            ev += port_w_map[tm["name"]] * float(rec["score"])
        cand_evs[cname] = ev
    cross_init_name = max(cand_evs.keys(), key=lambda k: cand_evs[k])
    cross_init_path = next(m["path"] for m in pop_30 if m["name"] == cross_init_name)
    top5_evs = sorted(cand_evs.items(), key=lambda kv: kv[1], reverse=True)[:5]
    _log(
        f"[FINAL M6 Inits] self={self_init_name} ({100.0 * port_w_map[self_init_name]:.1f}%) | "
        f"cross={cross_init_name} ({100.0 * cand_evs[cross_init_name]:.2f}% EV) | "
        f"top5_nonfarm={[(k, round(100.0 * v, 2)) for k, v in top5_evs]}"
    )

    exp_specs = [
        {"name": "exp_farm5_self",  "init_ckpt": self_init_path,  "init_from": self_init_name,  "seed": 5601},
        {"name": "exp_farm5_cross", "init_ckpt": cross_init_path, "init_from": cross_init_name, "seed": 5602},
    ]

    exp_train_info: Dict[str, Any] = {}
    for es in exp_specs:
        ename = es["name"]
        save_dir = CKPT_ROOT / ename
        latest_pt = save_dir / "latest.pt"
        log_file = LOG_ROOT / f"{ename}.log"
        e_tag = f"final_m6_train_{ename}"
        if _is_done(e_tag) and latest_pt.is_file():
            _log(f"[FINAL M6] {ename} already trained; skipping.")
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
                "--league-dir", str(M6_FINAL_5MAIN_LEAGUE_DIR),
                "--league-frac", "1.0",
                "--pfsp-mode", "nash",
                "--payoff-json", str(port5_json),
                "--pfsp-k-sim", "5",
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
            desc=f"FINAL M6 Train 85.2M (650u, K_sim=5) Exploiter {ename} (init={es['init_from']})",
        )
        _prune_ckpt_dir(save_dir, ("latest.pt",))
        hyg = check_exploiter_hygiene(log_file, skip_warmup_updates=15)
        ei = {
            "name": ename,
            "init_from": es["init_from"],
            "seed": es["seed"],
            "train_elapsed_s": round(dt, 1),
            "latest_pt": str(latest_pt.resolve()),
            "sha256": sha256_file(latest_pt),
            "hygiene": hyg,
        }
        _mark_done(e_tag, ei)
        exp_train_info[ename] = ei
        _log(
            f"[FINAL M6 DONE] {ename}: healthy={hyg['healthy']} u100={hyg['u100_wr_pct']}% "
            f"peak={hyg['peak_wr_pct']}%@U{hyg['peak_wr_upd']} final={hyg['final_wr_pct']}% avgR={hyg['final_avg_r']}"
        )

    pop_32: List[Dict[str, Any]] = [dict(m) for m in pop_30]
    for es in exp_specs:
        ename = es["name"]
        e_pt = CKPT_ROOT / ename / "latest.pt"
        pop_32.append({
            "name": ename,
            "role": "exploiter",
            "path": str(e_pt.resolve()),
            "sha256": sha256_file(e_pt),
        })

    _eval_missing_h2h_pairs_gpu(pop_32, cache, sim_hash, tag_prefix="final_m6_32x32", seed_base=550000)

    m6_mix_results: Dict[str, Any] = {}
    for es in exp_specs:
        ename = es["name"]
        e_sha = sha256_file(CKPT_ROOT / ename / "latest.pt")
        ps_d: Dict[str, float] = {}
        wdl_d: Dict[str, Tuple[int, int, int]] = {}
        ss_d: Dict[str, List[float]] = {}
        all_ss = True
        for tm in p5_targets:
            rec = cache.get(e_sha, tm["sha256"], sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            assert rec is not None
            ps_d[tm["name"]] = float(rec["score"])
            wdl_d[tm["name"]] = (int(rec["w"]), int(rec["d"]), int(rec["l"]))
            if rec.get("seed_scores"):
                ss_d[tm["name"]] = [float(x) for x in rec["seed_scores"]]
            else:
                all_ss = False
        ev_mix = evaluate_exploiter_vs_nash_mixture(
            ps_d, port_w_map, seed_scores_by_member=(ss_d if all_ss else None), member_wdl=wdl_d,
            n_boot=5000, seed=55099, gate_threshold=0.75, stretch_threshold=0.68,
        )
        m6_mix_results[ename] = ev_mix
        _log(
            f"[FINAL M6 vs 5-Main Portfolio] {ename}: mix_wr={ev_mix['mixture_wr_pct']:.2f}% "
            f"CI95=[{ev_mix['ci_lo_pct']:.1f},{ev_mix['ci_hi_pct']:.1f}]% | "
            f"per_member={ {k: v['wr_pct'] for k, v in ev_mix['per_member'].items()} }"
        )

    lp32 = _solve_and_export_lp(pop_32, cache, sim_hash, LOG_ROOT / "payoff_32x32_lp.json", "offside_farm_s5_32x32_lp")

    # Compute Graduation Verdict cleanly
    full_s = s30["full_summaries"]
    best_t1 = max(int(full_s[nm]["tier1_passed"]) for nm in FINAL_5MAIN_PORTFOLIO_NAMES)
    best_t1_name = max(FINAL_5MAIN_PORTFOLIO_NAMES, key=lambda nm: (int(full_s[nm]["tier1_passed"]), float(full_s[nm]["m4_mean_wr"])))
    max_m6_mix = max(float(v["mixture_wr_pct"]) for v in m6_mix_results.values())
    all32_lp = float(lp32["minimax_attacker_wr_pct"])
    farm_only_lp = float(lp32["farming_only_lp"]["minimax_attacker_wr_pct"])
    s45_only_lp = float(lp32["s45_only_lp"]["minimax_attacker_wr_pct"])

    # Pillar 1 check: best single Stage-5 main reaches >= 19/20 Frozen Tier-1 (or >= 18/20)
    pillar1_pass_19 = best_t1 >= 19
    pillar1_pass_18 = best_t1 >= 18
    if pillar1_pass_19 and all32_lp <= 52.0 and farm_only_lp <= 55.0 and max_m6_mix <= 68.0:
        verdict_tier = "GOLD_UNCONDITIONAL"
    elif pillar1_pass_19 and all32_lp <= 52.0 and farm_only_lp <= 55.0 and max_m6_mix <= 75.0:
        verdict_tier = "GRADUATED_PRODUCTION_READY"
    elif pillar1_pass_19 and farm_only_lp <= 53.0 and max_m6_mix <= 82.0:
        verdict_tier = "CONDITIONAL_GRADUATION"
    else:
        verdict_tier = "NOT_GRADUATED"

    info = {
        "sim_hash": sim_hash,
        "pop_32": pop_32,
        "final_5main_weights": port_w_map,
        "self_init_name": self_init_name,
        "cross_init_name": cross_init_name,
        "cross_init_top5_evs_pct": {k: round(100.0 * v, 2) for k, v in top5_evs},
        "exp_train_info": exp_train_info,
        "m6_mixture_results": m6_mix_results,
        "lp_32x32": lp32,
        "best_tier1_passed": best_t1,
        "best_tier1_name": best_t1_name,
        "max_m6_mix_wr_pct": max_m6_mix,
        "all32_lp_wr_pct": all32_lp,
        "farm_only_lp_wr_pct": farm_only_lp,
        "s45_only_lp_wr_pct": s45_only_lp,
        "pillar1_pass_19": pillar1_pass_19,
        "pillar1_pass_18": pillar1_pass_18,
        "verdict_tier": verdict_tier,
    }
    _log(
        f"[FINAL VERDICT] tier={verdict_tier} | best_T1={best_t1}/20 ({best_t1_name}) | "
        f"All32_LP={all32_lp:.2f}% | FarmOnly_LP={farm_only_lp:.2f}% | S4+5_LP={s45_only_lp:.2f}% | "
        f"MaxM6_5Main={max_m6_mix:.2f}%"
    )
    _mark_done(tag, info)
    return info


def run_step_5_5_bundle(sim_hash: str) -> Dict[str, Any]:
    tag = "step_5_5_deploy_bundle"
    m6_32 = _read_json(_done_path("step_5_5_final_m6_32x32"))
    verdict = str(m6_32["verdict_tier"])
    if verdict == "NOT_GRADUATED":
        _log("[Step 5.5 Bundle] Verdict is NOT_GRADUATED -> intentionally NOT emitting deploy_bundle_offside_farm.json.")
        info = {"emitted": False, "verdict_tier": verdict}
        _mark_done(tag, info)
        return info

    bundle_out = LOG_ROOT / "deploy_bundle_offside_farm.json"
    port5_json = LOG_ROOT / "final_5main_farm_portfolio.json"
    _log(f"[Step 5.5 Bundle] Verdict={verdict} -> emitting & CPU-verifying {bundle_out} via scripts/export_deploy_bundle.py")
    dt = _run_cmd(
        [
            PY_EXE, "scripts/export_deploy_bundle.py",
            "--payoff-json", str(port5_json),
            "--weights-key", "nash_weights",
            "--out", str(bundle_out),
            "--map-slug", "offside",
            "--verify-load-cpu",
            "--strict-sim-hash",
        ],
        desc="Export & CPU-verify deploy_bundle_offside_farm.json",
        log_path=LOG_ROOT / "deploy_bundle_verify.log",
    )
    info = {
        "emitted": True,
        "verdict_tier": verdict,
        "bundle_path": str(bundle_out.resolve()),
        "elapsed_s": round(dt, 1),
    }
    _mark_done(tag, info)
    return info


# =============================================================================
# CLI Entrypoint
# =============================================================================

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offside-Only Stage-5 Final Graduation GPU Campaign Orchestrator")
    p.add_argument(
        "--stage",
        choices=(
            "all", "5.0", "5.1", "5.2a", "5.2b_macro",
            "5.3_jugg_def", "5.3_aggro_tempo",
            "5.4_r1_29x29", "5.4_mini_exp", "5.4_wave_b",
            "5.5_30x30", "5.5_m6_32x32", "5.5_bundle",
        ),
        default="all",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    sim_hash = _verify_env()
    _log(f"[PREFLIGHT] sim_hash={sim_hash} (VERIFIED) | free={_free_gb_c():.2f} GB | stage={args.stage}")

    if args.stage in ("all", "5.0"):
        run_step_5_0(sim_hash)
    if args.stage in ("all", "5.1"):
        run_step_5_1(sim_hash)
    if args.stage in ("all", "5.2a"):
        run_step_5_2a_foundation(sim_hash)
    if args.stage in ("all", "5.2b_macro"):
        run_step_5_2b_macro(sim_hash)
    if args.stage in ("all", "5.3_jugg_def"):
        run_step_5_3_jugg_def(sim_hash)
    if args.stage in ("all", "5.3_aggro_tempo"):
        run_step_5_3_aggro_tempo(sim_hash)
    if args.stage in ("all", "5.4_r1_29x29"):
        run_step_5_4_r1_29x29(sim_hash)
    if args.stage in ("all", "5.4_mini_exp"):
        run_step_5_4_mini_exploiters(sim_hash)
    if args.stage in ("all", "5.4_wave_b"):
        run_step_5_4_wave_b(sim_hash)
    if args.stage in ("all", "5.5_30x30"):
        run_step_5_5_30x30_and_5main(sim_hash)
    if args.stage in ("all", "5.5_m6_32x32"):
        run_step_5_5_final_m6_32x32(sim_hash)
    if args.stage in ("all", "5.5_bundle"):
        run_step_5_5_bundle(sim_hash)

    _log(f"[CAMPAIGN STAGE '{args.stage}' FINISHED] free={_free_gb_c():.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
