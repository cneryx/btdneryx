"""
R16 (Gen 7) 2-Round Mini-PSRO Unified QRE-PSRO GPU Campaign Orchestrator (`scripts/run_r16_gen7.py`).

100% resumable via per-stage `.done_*.json` markers under `logs/r16_gen7/` and cached H2H payoff reuse.
Pure RL only (`--shaping 0.0`, `--search-every 0`, `--sim2real`, 0% map leakage into OOD25).

Stages:
  - Stage 0   : Lossless K=10 seed pool (imported from R15 with 0 redundant H2H evals),
                fresh 400g R16 Stage-0A BRF/ZOMG DfaReferenceBot evals (`dfa_ref_r16_stage0a`),
                capped & anchored `train_meta_pre_main.json`.
  - Stage 1   : Round 1 (Wave A) — 4 unified D_map=48 Gen-7 mains (`r16_s1_gen`, `r16_s2_moab`,
                `r16_s3_tempo`, `r16_s4_early`) with `--pfsp-k-sim 4 --pfsp-switch-every 3`,
                verified `[V5-PFSP] Startup K_sim=4 slots:`, zero-leakage M=32 pools.
  - Stage 1.5 : Decoupled Offside Route Vetting (`OOD8 >= 80%`, `OOD9 >= 70%`) + conditional
                150u `mode=29` auto-polish safety valve (non-regressing overwrite only);
                46 new Wave-A 400g mirrored Offside H2H pairs; Wave-A Exact LP & Basin-Floored
                (`min_basin_weight=0.15, max_penalty_pp=6.0`) `deploy_minimax`;
                2 fast Round-1 mini-exploiters (`exp_r16a_self`, `exp_r16a_cross`, 350u = 45.9M each,
                strict `--mode 0 --pfsp-k-sim 4 --pfsp-switch-every 3`); 29 H2H pairs + BRF/ZOMG DfaRef.
  - Stage 2   : Round 2 (Wave B) — Admit `exp_r16a_self`/`exp_r16a_cross` into 16-member `wave_b_league/`,
                solve `train_meta_wave_b.json` (capped/anchored with 25%+25% fresh exploit floors),
                train 2 orthogonal 700u Counter-Mains (`r16_s5_counter_a`, `r16_s6_counter_b`),
                decoupled vetting (+ conditional auto-polish), 33 new H2H pairs, Post-Wave-B Exact LP &
                Basin-Floored (`min_basin_weight=0.12, max_penalty_pp=5.0`) `deploy_minimax` +
                `deploy_bundle_post_main.json` (`--verify-load-cpu`).
  - Stage 3   : Final Dual-Basin Full 85.2M (650u) strict `--mode 0` Offside audit exploiters
                (`exp_r16_self`, `exp_r16_cross`) vs Post-Wave-B Basin-Floored `deploy_minimax`;
                37 new H2H pairs + BRF/ZOMG DfaRef; paired-by-seed 95% bootstrap CIs & hygiene;
                Official R16 End `deploy_minimax` (Exact LP + Basin-Floored check);
                CPU-verified exports of `deploy_bundle_offside.json`, `deploy_bundle_multimap.json`
                (with strict incumbent protection vs `r15_s1_gen`), and `deploy_router.json`.
  - Stage 4   : Full 6-Dimension + Zero-Leakage OOD25 + Exact Mirror-Balanced Forks + True
                Game-Sampled Unified Ensemble Audits (`eval_r14_multimap_suite.py --suites all,ood_ext`)
                + 20g Forensics (`scripts/forensics_matchup.py`).

Usage:
  .venv/Scripts/python.exe scripts/run_r16_gen7.py --stage all
  .venv/Scripts/python.exe scripts/run_r16_gen7.py --stage 0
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
from rl.map_partitions import assert_zero_leakage, build_weighted_train_pool
from rl.nash_psro import (
    DFA_REF_MEMBER_NAME,
    PayoffMatrixCache,
    check_exploiter_hygiene,
    evaluate_exploiter_vs_nash_mixture,
    export_v5_payoff_json,
    sha256_file,
    solve_basin_floored_deploy_minimax,
    solve_capped_anchored_train_meta,
    solve_qre_equilibrium,
    solve_restricted_minimax_deploy,
    wilson_ci,
)
from rl.train_v5 import (
    V5_MASK_VERSION,
    V5_OBS_DIM,
    build_sim2real_obs_mask,
)
from scripts.eval_v5_scoreboard import (
    _load_v5_for_eval,
    evaluate_v5_h2h_pair,
)


# =============================================================================
# Campaign Constants & Paths
# =============================================================================

PY_EXE = sys.executable
DATA_DIR = "data"
OFFSIDE_MAP = "data/maps/offside.toml"
BLOON_CIRCLES_MAP = "data/maps/bloon_circles.toml"
FORK_ARCHIVE_TRAIN = "data/fork_archives/offside_v2026_4_r16_28_train.btdbarch"
V4_SPARRING_DIR = "checkpoints_v5_nash_psro_r8/v4_sparring_pool"

R15_PAYOFF_CACHE = Path("logs/r15_gen6/payoff_cache.json")

CKPT_ROOT = Path("checkpoints_r16_gen7")
SEED_POOL_DIR = CKPT_ROOT / "seed_pool"
WAVE_A_LEAGUE_DIR = CKPT_ROOT / "wave_a_league"
WAVE_B_LEAGUE_DIR = CKPT_ROOT / "wave_b_league"
POST_WAVE_B_LEAGUE_DIR = CKPT_ROOT / "post_wave_b_league"
END_LEAGUE_DIR = CKPT_ROOT / "end_league"

LOG_ROOT = Path("logs/r16_gen7")
PAIR_EVAL_DIR = LOG_ROOT / "pair_evals"
VETTING_DIR = LOG_ROOT / "vetting"
EXP_EVAL_DIR = LOG_ROOT / "exp_evals"
AUDIT_DIR = LOG_ROOT / "audit"
FORENSICS_DIR = LOG_ROOT / "forensics"
PAYOFF_CACHE_PATH = LOG_ROOT / "payoff_cache.json"

H2H_GAMES = 400
H2H_SEED_START = 110001
H2H_SEED_END = 110200  # exact R13/R14/R15 cache key for 0 redundant evals on imported pairs
H2H_BATCH_SIZE = 256
H2H_FRAME_SKIP = 6
H2H_MAX_TICKS = 20000

# Stage 0 capped & anchored train_meta parameters
STAGE0_DUAL_WEIGHT = 0.50
STAGE0_QRE_TAU = 0.14
STAGE0_SINGLE_CAP = 0.32
STAGE0_MIN_FLOOR = 0.02
STAGE0_EXPLICIT_FLOORS: Dict[str, float] = {
    "r12_s1": 0.08,
    "exp_r15_self": 0.18,
    "r15_s4_early": 0.06,
    "exp_r14_end_diag": 0.05,
    "r15_s3_tempo": 0.05,
}

# Round 1.5 Wave-A Basin-Floored deploy_minimax parameters
WAVE_A_MIN_BASIN_WEIGHT = 0.15
WAVE_A_MAX_PENALTY_PP = 6.0

# Round 2 Wave-B capped & anchored train_meta parameters
WAVE_B_DUAL_WEIGHT = 0.50
WAVE_B_QRE_TAU = 0.14
WAVE_B_SINGLE_CAP = 0.30
WAVE_B_MIN_FLOOR = 0.015
WAVE_B_EXPLICIT_FLOORS: Dict[str, float] = {
    "exp_r16a_self": 0.25,
    "exp_r16a_cross": 0.25,
    "r12_s1": 0.08,
    "exp_r15_cross": 0.08,
    "exp_r15_self": 0.08,
}

# Round 2 Post-Wave-B Basin-Floored deploy_minimax parameters
POST_WAVE_B_MIN_BASIN_WEIGHT = 0.12
POST_WAVE_B_MAX_PENALTY_PP = 5.0

# Lossless Pruned K=10 Seed Pool (0.0000 pp LP loss vs full 16x16 R15 End matrix)
K10_SEEDS: List[Dict[str, Any]] = [
    {"name": "r15_s1_gen", "role": "main", "tier": "r15_main", "basin": "gen", "source": "checkpoints_r15_gen6/r15_s1_gen/latest.pt"},
    {"name": "r15_s2_jugg", "role": "main", "tier": "r15_main", "basin": "moab_jugg", "source": "checkpoints_r15_gen6/r15_s2_jugg/latest.pt"},
    {"name": "r15_s3_tempo", "role": "main", "tier": "r15_main", "basin": "tempo", "source": "checkpoints_r15_gen6/r15_s3_tempo/latest.pt"},
    {"name": "r15_s4_early", "role": "main", "tier": "r15_main", "basin": "early", "source": "checkpoints_r15_gen6/r15_s4_early/latest.pt"},
    {"name": "exp_r15_cross", "role": "exploiter", "tier": "r15_exploiter", "basin": "moab_jugg", "source": "checkpoints_r15_gen6/exp_r15_cross/latest.pt"},
    {"name": "exp_r15_self", "role": "exploiter", "tier": "r15_exploiter", "basin": "r15_self", "source": "checkpoints_r15_gen6/exp_r15_self/latest.pt"},
    {"name": "r14_s2_jugg", "role": "main", "tier": "r14_anchor", "basin": "moab_jugg", "source": "checkpoints_r15_gen6/seed_pool/r14_s2_jugg.pt"},
    {"name": "r14_s3_tempo", "role": "main", "tier": "r14_anchor", "basin": "tempo", "source": "checkpoints_r15_gen6/seed_pool/r14_s3_tempo.pt"},
    {"name": "r12_s1", "role": "main", "tier": "r12_anchor", "basin": "r12s1", "source": "checkpoints_r15_gen6/seed_pool/r12_s1.pt"},
    {"name": "exp_r14_end_diag", "role": "exploiter", "tier": "r14_diag_anchor", "basin": "diag", "source": "checkpoints_r15_gen6/seed_pool/exp_r14_end_diag.pt"},
]

# Zero-leakage M=32 map pools (verified against OOD25 via assert_zero_leakage)
R16_POOL_GEN_23: Tuple[str, ...] = (
    "roadblock", "roadblock", "marsh", "vortex", "mondrian", "concrete_alley",
    "in_ruins", "race_track", "bloonarius", "farmyard", "riverside", "area_52",
    "moon_landing", "water_hazard", "inlets", "dreadbloon", "lily_pads", "swamp",
    "sprinkler", "shapes", "circuit_board", "ghostly_coast", "a_game",
)
R16_POOL_SPEC_16: Tuple[str, ...] = (
    "roadblock", "vortex", "marsh", "mondrian", "concrete_alley", "water_hazard",
    "dreadbloon", "inlets", "in_ruins", "a_game", "sprinkler", "ghostly_coast",
    "moon_landing", "shapes", "bloonarius", "farmyard",
)
R16_POOL_POLISH_20: Tuple[str, ...] = R16_POOL_GEN_23[:20]

# Round 1 (Wave A): 4 Unified D_map=48 Gen-7 Mains
WAVE_A_MAINS: List[Dict[str, Any]] = [
    {
        "name": "r16_s1_gen",
        "basin": "gen",
        "seed": 2001,
        "init_seed_name": "r15_s1_gen",
        "mode": 29,
        "updates": 1200,
        "lr": "1.6e-4",
        "lr_end": "1.8e-5",
        "ent_coef": "0.0035",
        "ent_coef_end": "0.0010",
        "v4_frac": 0.10,
        "league_frac": 0.75,
        "fork_prob": 0.18,
        "offside_copies": 9,
        "peer_slugs": R16_POOL_GEN_23,
    },
    {
        "name": "r16_s2_moab",
        "basin": "moab_jugg",
        "seed": 2002,
        "init_seed_name": "exp_r15_cross",
        "mode": 28,
        "updates": 1000,
        "lr": "1.8e-4",
        "lr_end": "2.0e-5",
        "ent_coef": "0.0050",
        "ent_coef_end": "0.0018",
        "v4_frac": 0.08,
        "league_frac": 0.86,
        "fork_prob": 0.12,
        "offside_copies": 16,
        "peer_slugs": R16_POOL_SPEC_16,
    },
    {
        "name": "r16_s3_tempo",
        "basin": "tempo",
        "seed": 2003,
        "init_seed_name": "r15_s3_tempo",
        "mode": 28,
        "updates": 1000,
        "lr": "1.8e-4",
        "lr_end": "2.0e-5",
        "ent_coef": "0.0050",
        "ent_coef_end": "0.0018",
        "v4_frac": 0.08,
        "league_frac": 0.86,
        "fork_prob": 0.10,
        "offside_copies": 16,
        "peer_slugs": R16_POOL_SPEC_16,
    },
    {
        "name": "r16_s4_early",
        "basin": "early",
        "seed": 2004,
        "init_seed_name": "r15_s4_early",
        "mode": 27,
        "updates": 1000,
        "lr": "1.8e-4",
        "lr_end": "2.0e-5",
        "ent_coef": "0.0050",
        "ent_coef_end": "0.0018",
        "v4_frac": 0.08,
        "league_frac": 0.84,
        "fork_prob": 0.08,
        "offside_copies": 16,
        "peer_slugs": R16_POOL_SPEC_16,
    },
]

BASIN_MAP: Dict[str, str] = {
    "r16_s1_gen": "gen",
    "r15_s1_gen": "gen",
    "r16_s2_moab": "moab_jugg",
    "r15_s2_jugg": "moab_jugg",
    "r14_s2_jugg": "moab_jugg",
    "r16_s3_tempo": "tempo",
    "r15_s3_tempo": "tempo",
    "r14_s3_tempo": "tempo",
    "r16_s4_early": "early",
    "r15_s4_early": "early",
    "r16_s5_counter_a": "counter_a",
    "r16_s6_counter_b": "counter_b",
    "r12_s1": "r12s1",
    "exp_r15_cross": "moab_jugg",
    "exp_r15_self": "r15_self",
    "exp_r14_end_diag": "diag",
    "exp_r16a_self": "exp_r16a_self",
    "exp_r16a_cross": "exp_r16a_cross",
}

WAVE_A_BASIN_MEMBERS: Dict[str, Tuple[str, ...]] = {
    "gen": ("r16_s1_gen", "r15_s1_gen"),
    "moab_jugg": ("r16_s2_moab", "r15_s2_jugg", "r14_s2_jugg"),
    "tempo": ("r16_s3_tempo", "r15_s3_tempo", "r14_s3_tempo"),
    "early": ("r16_s4_early", "r15_s4_early"),
}

POST_WAVE_B_BASIN_MEMBERS: Dict[str, Tuple[str, ...]] = {
    **WAVE_A_BASIN_MEMBERS,
    "counter_a": ("r16_s5_counter_a",),
    "counter_b": ("r16_s6_counter_b",),
}


# =============================================================================
# Core Helpers
# =============================================================================

def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    line = f"[{_utc_now()}][R16-Gen7] {msg}"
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
    payload = {"tag": tag, "completed_utc": _utc_now(), **dict(info)}
    _write_json_atomic(_done_path(tag), payload)


def _run_cmd(cmd: Sequence[str], *, desc: str, check: bool = True) -> subprocess.CompletedProcess:
    _log(f"[CMD] {desc}: {' '.join(str(c) for c in cmd)}")
    t0 = time.perf_counter()
    res = subprocess.run([str(c) for c in cmd], cwd=str(REPO_ROOT))
    dt = time.perf_counter() - t0
    _log(f"[CMD DONE] {desc} -> rc={res.returncode} ({dt:.1f}s)")
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed (rc={res.returncode}): {desc}")
    return res


def _get_offside_sim_hash() -> str:
    return str(btdb_env.sim_hash(DATA_DIR, [OFFSIDE_MAP]))


def _dfa_ref_sha(sim_hash: str) -> str:
    # Distinct SHA namespace for R16 Stage-0A BRF/ZOMG DfaReferenceBot
    return f"rust_bot:dfa_ref_r16_stage0a:{sim_hash}"


def _copy_if_changed(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_sha = sha256_file(src)
    if dst.is_file() and sha256_file(dst) == src_sha:
        return src_sha
    shutil.copy2(src, dst)
    dst_sha = sha256_file(dst)
    if dst_sha != src_sha:
        raise RuntimeError(f"SHA256 mismatch copying {src} -> {dst}")
    return dst_sha


def _import_r15_pairs(
    entries: Sequence[Mapping[str, Any]],
    r15_cache: PayoffMatrixCache,
    r16_cache: PayoffMatrixCache,
    sim_hash: str,
) -> int:
    shas = [str(e["sha256"]) for e in entries]
    imported = 0
    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            sha_i, sha_j = shas[i], shas[j]
            if r16_cache.has(sha_i, sha_j, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END):
                continue
            rec_ij = r15_cache.get(sha_i, sha_j, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            rec_ji = r15_cache.get(sha_j, sha_i, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            if rec_ij is not None and rec_ji is not None:
                r16_cache.put_symmetric_pair(
                    sha_i, sha_j, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END,
                    rec_ij, rec_ji, auto_save=False,
                )
                imported += 1
    r16_cache.save()
    return imported


def _eval_h2h_missing_pairs_gpu(
    population: Sequence[Mapping[str, Any]],
    cache: PayoffMatrixCache,
    sim_hash: str,
    *,
    tag_prefix: str,
    seed_base: int = 160000,
) -> int:
    """
    Evaluates every missing neural pair in `population` via GPU-batched `evaluate_v5_h2h_pair`
    with exact `seed_ab == seed_ba`, `pair_scores`, and `seat_skew_pp`.
    Saves to `payoff_cache.json` + `pair_evals/` after EVERY single pair for full resumability.
    """
    shas = [str(m["sha256"]) for m in population]
    missing = cache.missing_pairs(shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if not missing:
        _log(f"[H2H:{tag_prefix}] 0 missing pairs (all cached).")
        return 0

    _log(f"[H2H:{tag_prefix}] Evaluating {len(missing)} missing 400g mirrored Offside pairs on GPU...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    sim2real_mask = build_sim2real_obs_mask(int(V5_OBS_DIM), device, amp_dtype)

    needed_indices = sorted({idx for pair in missing for idx in pair})
    loaded: Dict[int, Tuple[Any, Dict[str, Any]]] = {}
    for idx in needed_indices:
        mem = population[idx]
        p = Path(str(mem["league_path"] if "league_path" in mem else mem["path"]))
        model, meta = _load_v5_for_eval(
            p,
            device,
            amp_dtype,
            strategy_z="",
            expected_sim_hash=sim_hash,
            allow_hash_mismatch=True,
        )
        loaded[idx] = (model, meta)

    PAIR_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    for k_idx, (i, j) in enumerate(missing, 1):
        ma = population[i]
        mb = population[j]
        na, nb = str(ma["name"]), str(mb["name"])
        model_a, meta_a = loaded[i]
        model_b, meta_b = loaded[j]
        pair_seed = int(seed_base + i * 100 + j)
        t0 = time.perf_counter()
        res = evaluate_v5_h2h_pair(
            model_a,
            model_b,
            DATA_DIR,
            [OFFSIDE_MAP],
            H2H_GAMES,
            H2H_BATCH_SIZE,
            H2H_FRAME_SKIP,
            H2H_MAX_TICKS,
            False,  # stochastic sampling (exact production H2H standard)
            sim2real_mask,
            device,
            amp_dtype,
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
            "w": int(res["a_wins"]),
            "d": int(res["draws"]),
            "l": int(res["b_wins"]),
            "score": round(float(res["wr_pct"]) / 100.0, 6),
            "ci_lo": round(float(res["ci_lo_pct"]) / 100.0, 6),
            "ci_hi": round(float(res["ci_hi_pct"]) / 100.0, 6),
            "avg_r": float(res["avg_round"]),
            "r20_pct": float(res["r20_pct"]),
            "upg_farm_p1": 0.0,
            "net_max_20": 0.0,
            "seed_scores": list(res["pair_scores"]),
            "a_as_p0_wr_pct": float(res["a_as_p0_wr_pct"]),
            "a_as_p1_wr_pct": float(res["a_as_p1_wr_pct"]),
            "seat_skew_pp": float(res["seat_skew_pp"]),
            "seat_skew_z": float(res["seat_skew_z"]),
        }
        cache.put_symmetric_pair(
            str(ma["sha256"]),
            str(mb["sha256"]),
            sim_hash,
            V5_MASK_VERSION,
            H2H_GAMES,
            H2H_SEED_START,
            H2H_SEED_END,
            rec_ab,
            auto_save=True,
        )
        pair_json = PAIR_EVAL_DIR / f"{tag_prefix}_{na}_vs_{nb}.json"
        _write_json_atomic(
            pair_json,
            {
                "timestamp_utc": _utc_now(),
                "a": na,
                "b": nb,
                "a_sha256": str(ma["sha256"]),
                "b_sha256": str(mb["sha256"]),
                "seed": pair_seed,
                "sim_hash": sim_hash,
                "mask_version": V5_MASK_VERSION,
                "result": res,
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


def _eval_dfa_ref_batch(
    members: Sequence[Mapping[str, Any]],
    out_json: Path,
    out_md: Path,
    *,
    games: int = 400,
    seed: int = 160500,
) -> Dict[str, Dict[str, Any]]:
    ckpts_args = [str(m["league_path"] if "league_path" in m else m["path"]) for m in members]
    _run_cmd(
        [
            PY_EXE,
            "scripts/eval_v5_scoreboard.py",
            "--ckpts",
            *ckpts_args,
            "--dfa-ref-only",
            "--games",
            str(games),
            "--batch-size",
            "256",
            "--sim2real",
            "--allow-hash-mismatch",
            "--seed",
            str(seed),
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ],
        desc=f"R16 Stage-0A BRF/ZOMG DfaRef ({games}g) for {len(members)} ckpts",
    )
    data = _read_json(out_json)
    out: Dict[str, Dict[str, Any]] = {}
    for mem, ck_rec in zip(members, data["checkpoints"]):
        out[str(mem["name"])] = ck_rec["bots"]["DfaReferenceBot"]
    return out


def _store_dfa_ref_in_cache(
    cache: PayoffMatrixCache,
    member_sha: str,
    dfa_sha: str,
    sim_hash: str,
    bot_d: Mapping[str, Any],
) -> None:
    w = int(bot_d["wins"])
    d = int(bot_d["draws"])
    l = int(bot_d["losses"])
    n = max(1, w + d + l)
    p, lo, hi = wilson_ci(w + 0.5 * d, n)
    rec = {
        "w": w,
        "d": d,
        "l": l,
        "score": round(p, 6),
        "ci_lo": round(lo, 6),
        "ci_hi": round(hi, 6),
        "avg_r": float(bot_d.get("avg_round", 0.0)),
        "r20_pct": float(bot_d.get("r20_pct", 0.0)),
        "upg_farm_p1": float(bot_d.get("upg_farm_p1", 0.0)),
        "net_max_20": float(bot_d.get("net_max_20", 0.0)),
    }
    cache.put_symmetric_pair(
        member_sha,
        dfa_sha,
        sim_hash,
        V5_MASK_VERSION,
        H2H_GAMES,
        H2H_SEED_START,
        H2H_SEED_END,
        rec,
        auto_save=True,
    )


def _build_basin_groups(
    population: Sequence[Mapping[str, Any]],
    basin_members_map: Mapping[str, Sequence[str]],
) -> Dict[str, List[int]]:
    name_to_idx = {str(e["name"]): i for i, e in enumerate(population)}
    groups: Dict[str, List[int]] = {}
    for b_name, member_names in basin_members_map.items():
        idxs = [
            name_to_idx[nm]
            for nm in member_names
            if nm in name_to_idx and bool(population[name_to_idx[nm]].get("eligible_for_deploy_minimax", False))
        ]
        if idxs:
            groups[b_name] = idxs
    return groups


def _summarize_dm(dm: Mapping[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "solver": str(dm["solver"]),
        "minimax_attacker_wr_pct": round(100.0 * float(dm["minimax_attacker_wr"]), 4),
        "worst_attacker_name": str(dm["worst_attacker_name"]),
        "eff_support": round(float(dm["eff_support"]), 6),
        "eligible_names": list(dm["eligible_names"]),
        "weights_by_name": {k: round(float(v), 8) for k, v in dm["weights_by_name"].items()},
        "attacker_wr_by_name": {k: round(100.0 * float(v), 3) for k, v in dm["attacker_wr_by_name"].items()},
    }
    if "dual_value" in dm and dm["dual_value"] is not None:
        out["dual_value_pct"] = round(100.0 * float(dm["dual_value"]), 4)
    if "attacker_weights_by_name" in dm:
        out["attacker_weights_by_name"] = {k: round(float(v), 8) for k, v in dm["attacker_weights_by_name"].items()}
    if "basin_floor_applied" in dm:
        out["basin_floor_applied"] = bool(dm["basin_floor_applied"])
        out["unconstrained_minimax_attacker_wr_pct"] = round(100.0 * float(dm["unconstrained_minimax_attacker_wr"]), 4)
        out["lp_penalty_pp"] = round(float(dm["lp_penalty_pp"]), 4)
        out["requested_min_basin_weight"] = round(float(dm["requested_min_basin_weight"]), 6)
        out["effective_min_basin_weight"] = round(float(dm["effective_min_basin_weight"]), 6)
        out["max_penalty_pp"] = round(float(dm["max_penalty_pp"]), 4)
        out["basin_weights"] = {k: round(float(v), 6) for k, v in dm["basin_weights"].items()}
        out["active_basin_names"] = {k: list(v) for k, v in dm.get("active_basin_names", {}).items()}
    return out


def _verify_train_log(
    log_path: Path,
    ckpt_path: Path,
    run_name: str,
    *,
    expected_top1: Optional[str] = None,
    require_k_sim: int = 4,
) -> Dict[str, Any]:
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    pfsp_lines = [ln.strip() for ln in txt.splitlines() if "[V5-PFSP]" in ln]
    prov_lines = [ln.strip() for ln in txt.splitlines() if "[PROVENANCE]" in ln]
    upd_lines = [ln.strip() for ln in txt.splitlines() if re.search(r"\[U\s+\d+/\d+\]", ln)]

    needle = f"[V5-PFSP] Startup K_sim={require_k_sim} slots:"
    startup_line = next((ln for ln in pfsp_lines if needle in ln), "")
    if not startup_line:
        raise AssertionError(
            f"{run_name}: missing `{needle}` in PFSP log lines! Found: {pfsp_lines[:4]}"
        )
    if expected_top1 is not None and f"slot0={expected_top1}" not in startup_line:
        raise AssertionError(
            f"{run_name}: unexpected PFSP startup slot0 (expected {expected_top1}): {startup_line!r}"
        )

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"{run_name}: missing trained checkpoint {ckpt_path}")
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    msd = int(ck.get("map_summary_dim", 0))
    if msd != 48:
        raise AssertionError(f"{run_name}: checkpoint map_summary_dim={msd}, expected 48")
    upd = int(ck.get("update", -1))
    return {
        "map_summary_dim": msd,
        "update": upd,
        "sha256": sha256_file(ckpt_path),
        "startup_pfsp_line": startup_line,
        "provenance": prov_lines,
        "pfsp_lines": pfsp_lines,
        "last_update_line": upd_lines[-1] if upd_lines else "",
    }


def _select_dual_basin_inits(
    dm_summary: Mapping[str, Any],
    M: np.ndarray,
    names: Sequence[str],
) -> Tuple[Tuple[str, str], Tuple[str, str]]:
    dm_w = dm_summary["weights_by_name"]
    eligible_names = list(dm_summary["eligible_names"])

    active_sorted = sorted(
        [(nm, float(w)) for nm, w in dm_w.items() if float(w) >= 1e-4],
        key=lambda kv: (-kv[1], kv[0]),
    )
    if not active_sorted:
        raise RuntimeError("deploy_minimax has zero active defenders")

    self_name = active_sorted[0][0]
    self_basin = BASIN_MAP.get(self_name, self_name)

    cross_name: Optional[str] = None
    for nm, _w in active_sorted[1:]:
        if BASIN_MAP.get(nm, nm) != self_basin:
            cross_name = nm
            break

    if cross_name is None:
        name_to_idx = {nm: i for i, nm in enumerate(names)}
        cands = [nm for nm in eligible_names if BASIN_MAP.get(nm, nm) != self_basin]
        if not cands:
            cands = [nm for nm in eligible_names if nm != self_name]
        cross_name = max(cands, key=lambda nm: float(np.mean(M[name_to_idx[nm]])))

    cross_basin = BASIN_MAP.get(cross_name, cross_name)
    assert cross_name != self_name, f"Dual-basin init collision: {self_name}"
    return (self_name, self_basin), (cross_name, cross_basin)


def _vet_single_main_decoupled(name: str, ckpt_path: Path, suffix: str = "", seed_offset: int = 0) -> Dict[str, Any]:
    """
    Runs ALL 5 R16 Decoupled Offside Route Vetting Gates:
      1. Offside 2,000g 10-Bot Gauntlet: macro >= 95.0% & min bot >= 80.0%
      2. Offside 400g R16 Stage-0A BRF/ZOMG DfaRef: >= 75.0%
      3. Offside 400g mirrored baked_W: >= 99.0%
      4. 3-HO V4 (400g mirr. x 3): mean >= 75.0% & min single V4 >= 65.0%
      5. Decoupled Anti-Collapse Multi-Map Floor: OOD8 >= 80.0% AND OOD9 >= 70.0%
    """
    VETTING_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{name}{suffix}"
    g10_json = VETTING_DIR / f"vet_{tag}_10bot.json"
    g10_md = VETTING_DIR / f"vet_{tag}_10bot.md"
    dfa_json = VETTING_DIR / f"vet_{tag}_dfaref.json"
    dfa_md = VETTING_DIR / f"vet_{tag}_dfaref.md"
    mm_json = VETTING_DIR / f"vet_{tag}_ood9_v4.json"
    mm_md = VETTING_DIR / f"vet_{tag}_ood9_v4.md"

    # 1. Offside 2,000g 10-Bot Gauntlet
    _run_cmd(
        [
            PY_EXE, "scripts/eval_v5_scoreboard.py",
            "--ckpts", str(ckpt_path),
            "--games", "200",
            "--batch-size", "256",
            "--sim2real",
            "--allow-hash-mismatch",
            "--seed", str(162001 + seed_offset),
            "--out-json", str(g10_json),
            "--out-md", str(g10_md),
        ],
        desc=f"Vet 10-Bot (2000g) {tag}",
    )
    g10 = _read_json(g10_json)["checkpoints"][0]
    agg10 = g10["aggregate"]
    bots10 = g10["bots"]
    worst_bot_name, worst_bot_d = min(bots10.items(), key=lambda kv: float(kv[1]["wr_pct"]))
    ten_bot_macro = float(agg10["macro_wr_pct"])
    worst_bot_wr = float(worst_bot_d["wr_pct"])

    # 2. Offside 400g R16 Stage-0A BRF/ZOMG DfaReferenceBot
    _run_cmd(
        [
            PY_EXE, "scripts/eval_v5_scoreboard.py",
            "--ckpts", str(ckpt_path),
            "--dfa-ref-only",
            "--games", "400",
            "--batch-size", "256",
            "--sim2real",
            "--allow-hash-mismatch",
            "--seed", str(162101 + seed_offset),
            "--out-json", str(dfa_json),
            "--out-md", str(dfa_md),
        ],
        desc=f"Vet BRF/ZOMG DfaRef (400g) {tag}",
    )
    dfa_d = _read_json(dfa_json)["checkpoints"][0]["bots"]["DfaReferenceBot"]
    dfa_wr = float(dfa_d["wr_pct"])

    # 3-5. OOD9 (incl. OOD8) + 3-HO V4 + baked_W canary
    _run_cmd(
        [
            PY_EXE, "scripts/eval_r14_multimap_suite.py",
            "--ckpts", f"{tag}={ckpt_path.as_posix()}",
            "--suites", "ood9,v4_heldout",
            "--batch-size", "256",
            "--seed", str(162201 + seed_offset),
            "--out-json", str(mm_json),
            "--out-md", str(mm_md),
        ],
        desc=f"Vet OOD9/OOD8 + 3-HO V4 + baked_W {tag}",
    )
    mm_sub = _read_json(mm_json)["subjects"][0]["suites"]
    ood9_agg = mm_sub["ood9"]["ood9"]
    ood8_agg = mm_sub["ood9"]["ood8"]
    ood9_wr = float(ood9_agg["wr_pct"])
    ood8_wr = float(ood8_agg["wr_pct"])
    v4_suite = mm_sub["v4_heldout"]
    v4_matches = v4_suite["matches"]
    ho3_mean_wr = float(v4_suite["ho3_mean_score_pct"])
    ho3_scores = {
        k: float(v["score_pct"])
        for k, v in v4_matches.items()
        if not bool(v.get("is_canary", False))
    }
    worst_v4_name, worst_v4_wr = min(ho3_scores.items(), key=lambda kv: kv[1])
    bw_m = v4_matches["baked_W"]
    bw_wr = float(bw_m["score_pct"])
    bw_wdl = str(bw_m["wdl"])

    passes_10bot = (ten_bot_macro >= 95.0) and (worst_bot_wr >= 80.0)
    passes_dfa = dfa_wr >= 75.0
    passes_baked_w = bw_wr >= 99.0
    passes_v4 = (ho3_mean_wr >= 75.0) and (worst_v4_wr >= 65.0)
    passes_ood = (ood8_wr >= 80.0) and (ood9_wr >= 70.0)
    eligible = passes_10bot and passes_dfa and passes_baked_w and passes_v4 and passes_ood
    gate_pass_count = sum(int(x) for x in (passes_10bot, passes_dfa, passes_baked_w, passes_v4, passes_ood))

    return {
        "ckpt": ckpt_path.as_posix(),
        "sha256": sha256_file(ckpt_path),
        "ten_bot_macro_wr_pct": ten_bot_macro,
        "ten_bot_wdl": f"{agg10['wins']}-{agg10['draws']}-{agg10['losses']}",
        "ten_bot_ci95": [agg10["pooled_ci_lo_pct"], agg10["pooled_ci_hi_pct"]],
        "worst_bot_name": worst_bot_name,
        "worst_bot_wr_pct": worst_bot_wr,
        "per_bot_wr_pct": {k: float(v["wr_pct"]) for k, v in bots10.items()},
        "dfa_ref_raw": dfa_d,
        "dfa_ref_wr_pct": dfa_wr,
        "dfa_ref_wdl": f"{dfa_d['wins']}-{dfa_d['draws']}-{dfa_d['losses']}",
        "dfa_ref_ci95": [dfa_d["ci_lo_pct"], dfa_d["ci_hi_pct"]],
        "dfa_ref_avg_r": float(dfa_d["avg_round"]),
        "baked_w_wr_pct": bw_wr,
        "baked_w_wdl": bw_wdl,
        "ood9_wr_pct": ood9_wr,
        "ood9_wdl": str(ood9_agg["wdl"]),
        "ood9_ci95": list(ood9_agg["boot_ci95_pct"]),
        "ood8_wr_pct": ood8_wr,
        "ood8_wdl": str(ood8_agg["wdl"]),
        "ood8_ci95": list(ood8_agg["boot_ci95_pct"]),
        "ho3_v4_mean_wr_pct": ho3_mean_wr,
        "ho3_v4_per_opp": ho3_scores,
        "worst_v4_name": worst_v4_name,
        "worst_v4_wr_pct": worst_v4_wr,
        "passes_10bot": passes_10bot,
        "passes_dfa": passes_dfa,
        "passes_baked_w": passes_baked_w,
        "passes_v4": passes_v4,
        "passes_ood": passes_ood,
        "gate_pass_count": gate_pass_count,
        "eligible_for_deploy_minimax": eligible,
    }


def _strip_dfa_raw(vet: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in vet.items() if k != "dfa_ref_raw"}


def _should_accept_polish(name: str, pre: Mapping[str, Any], post: Mapping[str, Any]) -> Tuple[bool, str]:
    """
    Accepts auto-polish ONLY if it strictly improves gate pass count / target metric
    without regressing eligibility.
    """
    pre_elig = bool(pre["eligible_for_deploy_minimax"])
    post_elig = bool(post["eligible_for_deploy_minimax"])
    if pre_elig and not post_elig:
        return False, "rejected: post-polish regressed Offside Route eligibility"

    if not pre_elig and post_elig:
        return True, "accepted: achieved full Offside Route eligibility"

    if pre_elig and post_elig:
        # Only triggered for r16_s1_gen when OOD9 < 88.0%
        if float(post["ood9_wr_pct"]) > float(pre["ood9_wr_pct"]) + 1e-6:
            return True, f"accepted: preserved eligibility and raised OOD9 ({pre['ood9_wr_pct']:.2f}% -> {post['ood9_wr_pct']:.2f}%)"
        return False, f"rejected: did not improve OOD9 ({pre['ood9_wr_pct']:.2f}% -> {post['ood9_wr_pct']:.2f}%)"

    # Neither eligible: accept only if strictly more gates pass
    if int(post["gate_pass_count"]) > int(pre["gate_pass_count"]):
        return True, f"accepted: improved gate_pass_count ({pre['gate_pass_count']} -> {post['gate_pass_count']})"
    return False, f"rejected: did not improve gate_pass_count ({pre['gate_pass_count']} -> {post['gate_pass_count']})"


def _run_conditional_auto_polish(
    name: str,
    seed: int,
    fork_prob: float,
    pre_vet: Mapping[str, Any],
    *,
    league_dir: Path,
    payoff_json: Path,
) -> Dict[str, Any]:
    """
    150u mode=29 auto-polish safety valve (12x offside + 20 peers, v4_frac=0.10,
    league_frac=0.75, lr 8e-5 -> 1e-5, K_sim=4, switch=3). Preserves `pre_polish.pt`
    and ONLY overwrites `latest.pt` if post-polish strictly improves without regressing eligibility.
    """
    main_dir = CKPT_ROOT / name
    latest_pt = main_dir / "latest.pt"
    pre_polish_pt = main_dir / "pre_polish.pt"
    polish_dir = CKPT_ROOT / f"{name}_polish"
    polish_log = LOG_ROOT / f"{name}_polish.log"

    _copy_if_changed(latest_pt, pre_polish_pt)
    map_paths = build_weighted_train_pool(offside_copies=12, peer_slugs=R16_POOL_POLISH_20)
    leak = assert_zero_leakage(map_paths)
    assert leak["ok"] and len(map_paths) == 32

    _log(f"[AUTO-POLISH] Triggering 150u mode=29 polish for {name} (saved pre_polish.pt).")
    _run_cmd(
        [
            PY_EXE, "rl/train_v5.py",
            "--save-dir", str(polish_dir),
            "--log-jsonl", str(polish_dir / "train_metrics.jsonl"),
            "--log-file", str(polish_log),
            "--run-name", f"{name}_polish",
            "--seed", str(int(seed) + 100),
            "--init-ckpt", pre_polish_pt.as_posix(),
            "--map-summary-dim", "48",
            "--data-dir", DATA_DIR,
            "--spatial-arch", "oracle_ptr",
            "--map-paths", *map_paths,
            "--num-envs", "512",
            "--rollout-steps", "256",
            "--updates", "150",
            "--minibatches", "8",
            "--ppo-epochs", "2",
            "--mode", "29",
            "--sim2real",
            "--no-dual-selfplay",
            "--shaping", "0.0",
            "--search-every", "0",
            "--gamma", "1.0",
            "--gae-lambda", "0.995",
            "--ent-coef", "0.0020",
            "--ent-coef-end", "0.0008",
            "--sub-ent-mult", "0.05",
            "--lr", "8e-5",
            "--lr-end", "1e-5",
            "--critic-lr", "3e-4",
            "--actor-adam-eps", "1e-7",
            "--target-kl", "0.02",
            "--pfsp-mode", "nash",
            "--payoff-json", str(payoff_json),
            "--league-dir", str(league_dir),
            "--league-frac", "0.75",
            "--pfsp-k-sim", "4",
            "--pfsp-switch-every", "3",
            "--v4-league-dir", V4_SPARRING_DIR,
            "--v4-league-frac", "0.10",
            "--v4-allow-hash-mismatch",
            "--disable-reserve",
            "--enable-multi-wait",
            "--rollout-cap-mult", "4.0",
            "--allow-hash-mismatch",
            "--log-every", "10",
            "--save-every", "150",
            "--fork-archive", FORK_ARCHIVE_TRAIN,
            "--fork-prob", str(fork_prob),
            "--fork-burnin", "12",
            "--fork-include-bots",
        ],
        desc=f"Auto-polish mode=29 (150u, K_sim=4, v4=0.10, 21-map) {name}",
    )

    polished_pt = polish_dir / "latest.pt"
    post_vet = _vet_single_main_decoupled(name, polished_pt, suffix="_polished", seed_offset=50)
    accept, reason = _should_accept_polish(name, pre_vet, post_vet)
    _log(f"[AUTO-POLISH DECISION] {name}: {reason}")

    if accept:
        _copy_if_changed(polished_pt, latest_pt)
        chosen = dict(post_vet)
        chosen["ckpt"] = latest_pt.as_posix()
        chosen["sha256"] = sha256_file(latest_pt)
        chosen["auto_polish_triggered"] = True
        chosen["auto_polish_accepted"] = True
        chosen["auto_polish_reason"] = reason
        chosen["pre_polish_pt"] = pre_polish_pt.as_posix()
        chosen["pre_polish_vet"] = _strip_dfa_raw(pre_vet)
        return chosen
    else:
        chosen = dict(pre_vet)
        chosen["auto_polish_triggered"] = True
        chosen["auto_polish_accepted"] = False
        chosen["auto_polish_reason"] = reason
        chosen["pre_polish_pt"] = pre_polish_pt.as_posix()
        chosen["rejected_polish_vet"] = _strip_dfa_raw(post_vet)
        return chosen


def _run_full_audit_job(tag: str, mode: str, *, ckpt_spec: str = "", ensemble_json: str = "", ensemble_label: str = "") -> Path:
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    done_tag = f"stage4_audit_{tag}"
    out_j = AUDIT_DIR / f"audit_{tag}.json"
    out_m = AUDIT_DIR / f"audit_{tag}.md"
    if _is_done(done_tag) and out_j.is_file():
        _log(f"[Audit] {tag} already completed; reusing {out_j.as_posix()}.")
        return out_j

    cmd = [
        PY_EXE, "scripts/eval_r14_multimap_suite.py",
        "--suites", "all,ood_ext",
        "--batch-size", "256",
        "--seed", "164001",
        "--out-json", str(out_j),
        "--out-md", str(out_m),
    ]
    if mode == "ckpt":
        cmd.extend(["--ckpts", ckpt_spec])
    else:
        cmd.extend(["--ensemble-json", ensemble_json, "--ensemble-label", ensemble_label])

    t_j = time.perf_counter()
    _run_cmd(cmd, desc=f"Full 6-Dim+OOD25+MirrorForks Audit: {tag}")
    _mark_done(
        done_tag,
        {
            "elapsed_s": round(time.perf_counter() - t_j, 1),
            "out_json": out_j.as_posix(),
            "out_md": out_m.as_posix(),
        },
    )
    return out_j


# =============================================================================
# Stage 0 — Lossless K=10 Seed Pool + Fresh BRF/ZOMG DfaRef + Capped/Anchored train_meta
# =============================================================================

def run_stage0() -> Dict[str, Any]:
    if _is_done("stage0_setup"):
        _log("[Stage 0] Already completed (.done_stage0_setup.json found); loading.")
        return _read_json(LOG_ROOT / "stage0_summary.json")

    _log("=== STAGE 0: Lossless K=10 Seed Pool + BRF/ZOMG DfaRef + Capped/Anchored train_meta ===")
    t0 = time.perf_counter()
    sim_hash = _get_offside_sim_hash()
    dfa_sha = _dfa_ref_sha(sim_hash)
    SEED_POOL_DIR.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)

    r15_cache = PayoffMatrixCache(R15_PAYOFF_CACHE)
    r16_cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)

    seed_entries: List[Dict[str, Any]] = []
    for spec in K10_SEEDS:
        src = Path(spec["source"])
        if not src.is_file():
            raise FileNotFoundError(f"Missing R16 K=10 seed checkpoint: {src}")
        dst = SEED_POOL_DIR / f"{spec['name']}.pt"
        digest = _copy_if_changed(src, dst)
        seed_entries.append(
            {
                "name": spec["name"],
                "role": spec["role"],
                "tier": spec["tier"],
                "basin": spec["basin"],
                "source": spec["source"],
                "path": dst.as_posix(),
                "league_path": dst.as_posix(),
                "sha256": digest,
                "generation": 0,
                "is_fixed_bot": False,
                "eligible_for_deploy_minimax": spec["role"] == "main",
            }
        )

    assert len(seed_entries) == 10
    imported = _import_r15_pairs(seed_entries, r15_cache, r16_cache, sim_hash)
    seed_shas = [e["sha256"] for e in seed_entries]
    missing = r16_cache.missing_pairs(seed_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if missing:
        raise RuntimeError(f"Expected 0 missing neural pairs in K=10 seed pool after R15 import, got {len(missing)}")
    _log(f"[Stage 0] Imported {imported} cached neural pairs from R15 (45/45 complete, 0 redundant H2H evals).")

    manifest = {
        "created_utc": _utc_now(),
        "sim_hash": sim_hash,
        "mask_version": V5_MASK_VERSION,
        "dfa_ref_sha": dfa_sha,
        "seeds": seed_entries,
    }
    _write_json_atomic(LOG_ROOT / "seed_manifest.json", manifest)

    # Fresh 400g R16 Stage-0A BRF/ZOMG DfaReferenceBot evals for all K=10 seeds
    dfa_json = LOG_ROOT / "pre_main_dfa_ref_10seeds.json"
    dfa_md = LOG_ROOT / "pre_main_dfa_ref_10seeds.md"
    dfa_results = _eval_dfa_ref_batch(seed_entries, dfa_json, dfa_md, games=400, seed=160300)
    for ent in seed_entries:
        bd = dfa_results[ent["name"]]
        _store_dfa_ref_in_cache(r16_cache, ent["sha256"], dfa_sha, sim_hash, bd)
        _log(
            f"[Stage 0 BRF/ZOMG DfaRef] {ent['name']:17s}: {bd['wins']}-{bd['draws']}-{bd['losses']} "
            f"({bd['wr_pct']:.2f}%, AvgR={bd['avg_round']:.2f}, R18+={bd['r18_pct']:.1f}%, R20+={bd['r20_pct']:.1f}%)"
        )

    # Solve Capped & Anchored Pre-Main train_meta
    M_neural, _, _ = r16_cache.build_matrix(seed_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    names_neural = [e["name"] for e in seed_entries]
    eligible_mask = [bool(e["eligible_for_deploy_minimax"]) for e in seed_entries]
    eligible_indices = [i for i, flg in enumerate(eligible_mask) if flg]

    dm_pre = solve_restricted_minimax_deploy(M_neural, eligible_indices=eligible_indices, names=names_neural)
    capped = solve_capped_anchored_train_meta(
        M_neural,
        names_neural,
        eligible_mask,
        dual_weight=STAGE0_DUAL_WEIGHT,
        qre_tau=STAGE0_QRE_TAU,
        single_cap=STAGE0_SINGLE_CAP,
        min_floor=STAGE0_MIN_FLOOR,
        explicit_floors=STAGE0_EXPLICIT_FLOORS,
    )
    w_map = capped["weights_by_name"]
    ranked = sorted(w_map.items(), key=lambda kv: -kv[1])
    _log(
        f"[Stage 0] Pre-Main K=10 deploy_minimax={100.0 * dm_pre['minimax_attacker_wr']:.2f}% "
        f"(worst={dm_pre['worst_attacker_name']}, eff_supp={capped['eff_support']:.3f})"
    )
    _log(
        "[Stage 0] Capped/Anchored train_meta_pre_main: "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in ranked)
    )

    cells_neural = r16_cache.build_cells_map(seed_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    paths_neural = {e["name"]: e["path"] for e in seed_entries}
    roles_neural = {e["name"]: e["role"] for e in seed_entries}

    export_v5_payoff_json(
        LOG_ROOT / "train_meta_pre_main.json",
        names_neural,
        capped["weights"],
        M_neural,
        meta={
            "phase": "r16_pre_main_capped_anchored_train_meta",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": capped["solver"],
            "dual_weight": STAGE0_DUAL_WEIGHT,
            "qre_tau": STAGE0_QRE_TAU,
            "single_cap": STAGE0_SINGLE_CAP,
            "min_floor": STAGE0_MIN_FLOOR,
            "explicit_floors": STAGE0_EXPLICIT_FLOORS,
            "eff_support": round(float(capped["eff_support"]), 6),
            "paths": paths_neural,
            "roles": roles_neural,
            "cells": cells_neural,
            "q_star": {k: round(float(v), 6) for k, v in capped["q_star_by_name"].items()},
            "qre_tau014": capped["qre_result"].to_dict(names_neural),
            "dfa_ref_r16_stage0a_400g": {
                nm: {
                    "wdl": f"{d['wins']}-{d['draws']}-{d['losses']}",
                    "wr_pct": d["wr_pct"],
                    "avg_round": d["avg_round"],
                    "r18_pct": d["r18_pct"],
                    "r20_pct": d["r20_pct"],
                }
                for nm, d in dfa_results.items()
            },
        },
        deploy_minimax=dm_pre,
    )

    # Export 11-member (10 neural + R16 Stage-0A BRF/ZOMG dfa_ref) matrix for audit
    names_11 = names_neural + [DFA_REF_MEMBER_NAME]
    shas_11 = seed_shas + [dfa_sha]
    M_11, _, _ = r16_cache.build_matrix(shas_11, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    qre_11 = solve_qre_equilibrium(M_11, tau=STAGE0_QRE_TAU)
    cells_11 = r16_cache.build_cells_map(shas_11, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    export_v5_payoff_json(
        LOG_ROOT / "payoff_pre_main.json",
        names_11,
        qre_11.weights,
        M_11,
        meta={
            "phase": "r16_pre_main_11member_with_brf_zomg_dfaref",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": qre_11.solver,
            "paths": {**paths_neural, DFA_REF_MEMBER_NAME: ""},
            "roles": {**roles_neural, DFA_REF_MEMBER_NAME: "fixed_bot_anchor"},
            "cells": cells_11,
        },
        meta_solver="qre",
        qre_tau=STAGE0_QRE_TAU,
    )

    dt = round(time.perf_counter() - t0, 2)
    summary = {
        "elapsed_s": dt,
        "sim_hash": sim_hash,
        "mask_version": V5_MASK_VERSION,
        "dfa_ref_sha": dfa_sha,
        "imported_r15_pairs": imported,
        "seed_names": names_neural,
        "pre_main_deploy_minimax_wr_pct": round(100.0 * dm_pre["minimax_attacker_wr"], 4),
        "pre_main_worst_attacker": dm_pre["worst_attacker_name"],
        "train_meta_eff_support": round(float(capped["eff_support"]), 4),
        "train_meta_weights": {k: round(float(v), 6) for k, v in w_map.items()},
        "q_star": {k: round(float(v), 6) for k, v in capped["q_star_by_name"].items()},
        "dfa_ref_r16_stage0a": {
            nm: {
                "wdl": f"{d['wins']}-{d['draws']}-{d['losses']}",
                "wr_pct": d["wr_pct"],
                "avg_round": d["avg_round"],
                "r18_pct": d["r18_pct"],
                "r20_pct": d["r20_pct"],
            }
            for nm, d in dfa_results.items()
        },
    }
    _write_json_atomic(LOG_ROOT / "stage0_summary.json", summary)
    _mark_done("stage0_setup", summary)
    _log(f"=== STAGE 0 COMPLETE ({dt:.1f}s) ===")
    return summary


# =============================================================================
# Stage 1 (Round 1 / Wave A) — Train 4 Unified D_map=48 Gen-7 Mains (K_sim=4)
# =============================================================================

def run_stage1_wave_a() -> Dict[str, Any]:
    _log("=== STAGE 1 (ROUND 1 / WAVE A): 4 Unified D_map=48 Gen-7 Mains (K_sim=4, switch=3) ===")
    t0_all = time.perf_counter()
    s0 = _read_json(LOG_ROOT / "stage0_summary.json")
    ranked_meta = sorted(s0["train_meta_weights"].items(), key=lambda kv: -kv[1])
    expected_top1 = ranked_meta[0][0]
    runs_summary: Dict[str, Any] = {}

    for spec in WAVE_A_MAINS:
        name = spec["name"]
        done_tag = f"stage1_{name}"
        save_dir = CKPT_ROOT / name
        latest_pt = save_dir / "latest.pt"
        log_file = LOG_ROOT / f"{name}.log"

        if _is_done(done_tag) and latest_pt.is_file():
            _log(f"[Wave A] {name} already done (.done_{done_tag}.json); skipping.")
            runs_summary[name] = _read_json(_done_path(done_tag))
            continue

        map_paths = build_weighted_train_pool(
            offside_copies=int(spec["offside_copies"]),
            peer_slugs=spec["peer_slugs"],
        )
        leak_audit = assert_zero_leakage(map_paths)
        assert leak_audit["ok"] and len(map_paths) == 32, f"Bad map pool for {name}: {leak_audit}"

        init_ckpt = (SEED_POOL_DIR / f"{spec['init_seed_name']}.pt").as_posix()
        cmd = [
            PY_EXE,
            "rl/train_v5.py",
            "--save-dir", str(save_dir),
            "--log-jsonl", str(save_dir / "train_metrics.jsonl"),
            "--log-file", str(log_file),
            "--run-name", name,
            "--seed", str(spec["seed"]),
            "--init-ckpt", init_ckpt,
            "--map-summary-dim", "48",
            "--data-dir", DATA_DIR,
            "--spatial-arch", "oracle_ptr",
            "--map-paths", *map_paths,
            "--num-envs", "512",
            "--rollout-steps", "256",
            "--updates", str(spec["updates"]),
            "--minibatches", "8",
            "--ppo-epochs", "2",
            "--mode", str(spec["mode"]),
            "--sim2real",
            "--no-dual-selfplay",
            "--shaping", "0.0",
            "--search-every", "0",
            "--gamma", "1.0",
            "--gae-lambda", "0.995",
            "--ent-coef", str(spec["ent_coef"]),
            "--ent-coef-end", str(spec["ent_coef_end"]),
            "--sub-ent-mult", "0.05",
            "--lr", str(spec["lr"]),
            "--lr-end", str(spec["lr_end"]),
            "--critic-lr", "5e-4",
            "--actor-adam-eps", "1e-7",
            "--target-kl", "0.02",
            "--pfsp-mode", "nash",
            "--pfsp-k-sim", "4",
            "--pfsp-switch-every", "3",
            "--payoff-json", str(LOG_ROOT / "train_meta_pre_main.json"),
            "--league-dir", str(SEED_POOL_DIR),
            "--league-frac", str(spec["league_frac"]),
            "--v4-league-dir", V4_SPARRING_DIR,
            "--v4-league-frac", str(spec["v4_frac"]),
            "--v4-allow-hash-mismatch",
            "--disable-reserve",
            "--enable-multi-wait",
            "--rollout-cap-mult", "4.0",
            "--allow-hash-mismatch",
            "--log-every", "10",
            "--save-every", "200",
            "--fork-archive", FORK_ARCHIVE_TRAIN,
            "--fork-prob", str(spec["fork_prob"]),
            "--fork-burnin", "12",
            "--fork-include-bots",
        ]

        t0 = time.perf_counter()
        _run_cmd(
            cmd,
            desc=(
                f"Train Wave-A Main {name} (init={spec['init_seed_name']}, mode={spec['mode']}, "
                f"U={spec['updates']}, K_sim=4, v4={spec['v4_frac']}, maps={leak_audit['unique_maps']})"
            ),
        )
        dt = round(time.perf_counter() - t0, 1)

        ver = _verify_train_log(log_file, latest_pt, name, expected_top1=expected_top1, require_k_sim=4)
        info = {
            "name": name,
            "basin": spec["basin"],
            "seed": spec["seed"],
            "mode": spec["mode"],
            "updates": spec["updates"],
            "init_seed_name": spec["init_seed_name"],
            "init_ckpt": init_ckpt,
            "v4_frac": spec["v4_frac"],
            "league_frac": spec["league_frac"],
            "fork_prob": spec["fork_prob"],
            "ent_coef": spec["ent_coef"],
            "ent_coef_end": spec["ent_coef_end"],
            "unique_maps": leak_audit["unique_maps"],
            "offside_slots": leak_audit["offside_slots"],
            "elapsed_s": dt,
            "latest_pt": latest_pt.as_posix(),
            **ver,
        }
        _mark_done(done_tag, info)
        runs_summary[name] = info
        _log(
            f"[Wave A VERIFIED] {name}: D_map={ver['map_summary_dim']}, U={ver['update']}, "
            f"wall={dt:.1f}s | {ver['startup_pfsp_line']}"
        )

    out_sum = {
        "updated_utc": _utc_now(),
        "total_elapsed_s": round(time.perf_counter() - t0_all, 1),
        "runs": runs_summary,
    }
    _write_json_atomic(LOG_ROOT / "stage1_wave_a_summary.json", out_sum)
    _log(f"=== STAGE 1 (WAVE A) COMPLETE ({out_sum['total_elapsed_s']:.1f}s) ===")
    return out_sum


# =============================================================================
# Stage 1.5 (Round 1.5) — Decoupled Vetting, Wave-A Basin-Floored deploy_minimax,
#                         and Fast 350u Round-1 Mini-Exploiters
# =============================================================================

def run_stage1_5() -> Dict[str, Any]:
    if _is_done("stage1_5_wave_a_mini_exp"):
        _log("[Stage 1.5] Already completed (.done_stage1_5_wave_a_mini_exp.json found); loading.")
        return _read_json(LOG_ROOT / "stage1_5_summary.json")

    _log("=== STAGE 1.5: Decoupled Vetting + Wave-A 46-Pair H2H + Basin-Floored + Fast 350u Mini-Exploiters ===")
    t0 = time.perf_counter()
    sim_hash = _get_offside_sim_hash()
    dfa_sha = _dfa_ref_sha(sim_hash)
    seed_manifest = _read_json(LOG_ROOT / "seed_manifest.json")
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)

    # 1. Decoupled Vetting (+ conditional 150u mode=29 auto-polish) on all 4 Wave-A mains
    vetting_results: Dict[str, Dict[str, Any]] = {}
    for spec in WAVE_A_MAINS:
        name = spec["name"]
        v_tag = f"stage1_5_vet_{name}"
        if _is_done(v_tag):
            vet = _read_json(_done_path(v_tag))
            _log(
                f"[Wave A Vet cached] {name}: 10-Bot={vet['ten_bot_macro_wr_pct']:.2f}% "
                f"(min={vet['worst_bot_name']} {vet['worst_bot_wr_pct']:.1f}%), "
                f"DfaRef={vet['dfa_ref_wr_pct']:.2f}%, baked_W={vet['baked_w_wr_pct']:.2f}%, "
                f"OOD8={vet['ood8_wr_pct']:.2f}%, OOD9={vet['ood9_wr_pct']:.2f}%, "
                f"3-HO V4={vet['ho3_v4_mean_wr_pct']:.2f}% (min={vet['worst_v4_name']} {vet['worst_v4_wr_pct']:.1f}%), "
                f"eligible={vet['eligible_for_deploy_minimax']}"
            )
            vetting_results[name] = vet
            continue

        latest_pt = CKPT_ROOT / name / "latest.pt"
        vet = _vet_single_main_decoupled(name, latest_pt)
        vet["auto_polish_triggered"] = False
        vet["auto_polish_accepted"] = False
        _log(
            f"[Wave A Vet] {name}: 10-Bot={vet['ten_bot_macro_wr_pct']:.2f}% "
            f"(min={vet['worst_bot_name']} {vet['worst_bot_wr_pct']:.1f}%), "
            f"DfaRef={vet['dfa_ref_wr_pct']:.2f}%, baked_W={vet['baked_w_wr_pct']:.2f}%, "
            f"OOD8={vet['ood8_wr_pct']:.2f}%, OOD9={vet['ood9_wr_pct']:.2f}%, "
            f"3-HO V4={vet['ho3_v4_mean_wr_pct']:.2f}% (min={vet['worst_v4_name']} {vet['worst_v4_wr_pct']:.1f}%), "
            f"eligible={vet['eligible_for_deploy_minimax']}"
        )

        need_polish = (not vet["eligible_for_deploy_minimax"]) or (
            name == "r16_s1_gen" and float(vet["ood9_wr_pct"]) < 88.0
        )
        if need_polish:
            vet = _run_conditional_auto_polish(
                name,
                int(spec["seed"]),
                float(spec["fork_prob"]),
                vet,
                league_dir=SEED_POOL_DIR,
                payoff_json=LOG_ROOT / "train_meta_pre_main.json",
            )
            _log(
                f"[Wave A Post-Polish Final] {name}: accepted={vet['auto_polish_accepted']} | "
                f"10-Bot={vet['ten_bot_macro_wr_pct']:.2f}%, DfaRef={vet['dfa_ref_wr_pct']:.2f}%, "
                f"baked_W={vet['baked_w_wr_pct']:.2f}%, OOD8={vet['ood8_wr_pct']:.2f}%, "
                f"OOD9={vet['ood9_wr_pct']:.2f}%, 3-HO V4={vet['ho3_v4_mean_wr_pct']:.2f}%, "
                f"eligible={vet['eligible_for_deploy_minimax']}"
            )

        if "dfa_ref_raw" in vet:
            _store_dfa_ref_in_cache(cache, vet["sha256"], dfa_sha, sim_hash, vet["dfa_ref_raw"])
        _mark_done(v_tag, _strip_dfa_raw(vet))
        vetting_results[name] = _strip_dfa_raw(vet)

    # 2. Assemble 14-member Wave-A population + wave_a_league/
    WAVE_A_LEAGUE_DIR.mkdir(parents=True, exist_ok=True)
    wave_a_pop: List[Dict[str, Any]] = []
    for ent in seed_manifest["seeds"]:
        dst = WAVE_A_LEAGUE_DIR / f"{ent['name']}.pt"
        _copy_if_changed(Path(ent["path"]), dst)
        row = dict(ent)
        row["league_path"] = dst.as_posix()
        wave_a_pop.append(row)

    for spec in WAVE_A_MAINS:
        name = spec["name"]
        src = CKPT_ROOT / name / "latest.pt"
        dst = WAVE_A_LEAGUE_DIR / f"{name}.pt"
        digest = _copy_if_changed(src, dst)
        vet = vetting_results[name]
        wave_a_pop.append(
            {
                "name": name,
                "role": "main",
                "tier": "gen7_wave_a_main",
                "basin": spec["basin"],
                "path": src.as_posix(),
                "league_path": dst.as_posix(),
                "sha256": digest,
                "generation": 1,
                "is_fixed_bot": False,
                "eligible_for_deploy_minimax": bool(vet["eligible_for_deploy_minimax"]),
            }
        )

    # 3. Run all 46 new Wave-A neural H2H pairs (400g mirrored Offside)
    _eval_h2h_missing_pairs_gpu(wave_a_pop, cache, sim_hash, tag_prefix="wave_a", seed_base=161500)

    # 4. Solve BOTH Wave-A Exact LP AND Wave-A Basin-Floored deploy_minimax
    names_14 = [e["name"] for e in wave_a_pop]
    shas_14 = [e["sha256"] for e in wave_a_pop]
    M_14, _, _ = cache.build_matrix(shas_14, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    elig_14 = [i for i, e in enumerate(wave_a_pop) if bool(e.get("eligible_for_deploy_minimax", False))]
    basin_groups_14 = _build_basin_groups(wave_a_pop, WAVE_A_BASIN_MEMBERS)

    dm_wa_exact = solve_restricted_minimax_deploy(M_14, eligible_indices=elig_14, names=names_14)
    dm_wa_floored = solve_basin_floored_deploy_minimax(
        M_14,
        eligible_indices=elig_14,
        basin_groups=basin_groups_14,
        min_basin_weight=WAVE_A_MIN_BASIN_WEIGHT,
        max_penalty_pp=WAVE_A_MAX_PENALTY_PP,
        names=names_14,
    )
    use_floored_wa = bool(dm_wa_floored["basin_floor_applied"])
    dm_wa_active = dm_wa_floored if use_floored_wa else dm_wa_exact

    cells_14 = cache.build_cells_map(shas_14, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    paths_14 = {e["name"]: e["league_path"] for e in wave_a_pop}
    roles_14 = {e["name"]: e["role"] for e in wave_a_pop}

    wa_json = LOG_ROOT / "payoff_wave_a_deploy_minimax.json"
    export_v5_payoff_json(
        wa_json,
        names_14,
        dm_wa_active["weights"],
        M_14,
        meta={
            "phase": "r16_wave_a_deploy_minimax",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": "basin_floored_deploy_minimax" if use_floored_wa else "deploy_minimax_simplex_lp",
            "active_deploy_policy": "basin_floored" if use_floored_wa else "exact_lp",
            "paths": paths_14,
            "roles": roles_14,
            "cells": cells_14,
            "exact_lp_deploy_minimax": _summarize_dm(dm_wa_exact),
            "basin_floored_deploy_minimax": _summarize_dm(dm_wa_floored),
        },
        deploy_minimax=dm_wa_active,
        deploy_minimax_basin_floored=dm_wa_floored,
    )
    _log(
        f"[Wave A] Exact LP deploy_minimax={100.0 * dm_wa_exact['minimax_attacker_wr']:.2f}% "
        f"(worst={dm_wa_exact['worst_attacker_name']}, eff_supp={dm_wa_exact['eff_support']:.3f}): "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm_wa_exact["weights_by_name"].items() if v > 1e-4)
    )
    _log(
        f"[Wave A] Basin-Floored deploy_minimax={100.0 * dm_wa_floored['minimax_attacker_wr']:.2f}% "
        f"(applied={use_floored_wa}, penalty={dm_wa_floored['lp_penalty_pp']:+.3f}pp, "
        f"eff_eps={dm_wa_floored['effective_min_basin_weight']:.4f}, eff_supp={dm_wa_floored['eff_support']:.3f}): "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm_wa_floored["weights_by_name"].items() if v > 1e-4)
    )

    # 5. Fast Round-1 Mini-Exploiters (2 x 350u = 45.9M each vs Wave-A Basin-Floored deploy_minimax)
    dm_wa_active_sum = _summarize_dm(dm_wa_active)
    (self_init, self_basin), (cross_init, cross_basin) = _select_dual_basin_inits(dm_wa_active_sum, M_14, names_14)
    _log(
        f"[Round 1.5 Mini-Exp Inits] exp_r16a_self <- {self_init} (basin={self_basin}), "
        f"exp_r16a_cross <- {cross_init} (basin={cross_basin})"
    )

    mini_specs = [
        {"name": "exp_r16a_self", "seed": 2041, "init_from": self_init, "init_basin": self_basin},
        {"name": "exp_r16a_cross", "seed": 2042, "init_from": cross_init, "init_basin": cross_basin},
    ]

    mini_train_info: Dict[str, Dict[str, Any]] = {}
    for es in mini_specs:
        ename = es["name"]
        d_tag = f"stage1_5_{ename}"
        save_dir = CKPT_ROOT / ename
        latest_pt = save_dir / "latest.pt"
        log_file = LOG_ROOT / f"{ename}.log"
        init_pt = (WAVE_A_LEAGUE_DIR / f"{es['init_from']}.pt").as_posix()

        if _is_done(d_tag) and latest_pt.is_file():
            _log(f"[Round 1.5] {ename} already trained (.done_{d_tag}.json); skipping.")
            mini_train_info[ename] = _read_json(_done_path(d_tag))
            continue

        t_tr = time.perf_counter()
        _run_cmd(
            [
                PY_EXE, "rl/train_v5.py",
                "--data-dir", DATA_DIR,
                "--map-paths", OFFSIDE_MAP,
                "--spatial-arch", "oracle_ptr",
                "--map-summary-dim", "48",
                "--save-dir", str(save_dir),
                "--league-dir", str(WAVE_A_LEAGUE_DIR),
                "--log-jsonl", str(save_dir / "train_metrics.jsonl"),
                "--log-file", str(log_file),
                "--run-name", ename,
                "--num-envs", "512",
                "--rollout-steps", "256",
                "--updates", "350",
                "--minibatches", "8",
                "--ppo-epochs", "2",
                "--mode", "0",
                "--sim2real",
                "--gamma", "1.0",
                "--gae-lambda", "0.995",
                "--shaping", "0.0",
                "--pfsp-mode", "nash",
                "--pfsp-k-sim", "4",
                "--pfsp-switch-every", "3",
                "--payoff-json", str(wa_json),
                "--league-frac", "1.0",
                "--no-dual-selfplay",
                "--search-every", "0",
                "--ent-coef", "0.004",
                "--ent-coef-end", "0.0005",
                "--sub-ent-mult", "0.05",
                "--lr", "2.0e-4",
                "--lr-end", "3.0e-5",
                "--critic-lr", "5e-4",
                "--actor-adam-eps", "1e-7",
                "--critic-warmup-updates", "15",
                "--target-kl", "0.02",
                "--log-every", "10",
                "--save-every", "100",
                "--seed", str(es["seed"]),
                "--allow-hash-mismatch",
                "--init-ckpt", init_pt,
                "--disable-reserve",
                "--enable-multi-wait",
                "--rollout-cap-mult", "4.0",
            ],
            desc=f"Train Round-1.5 fast 350u mini-exploiter {ename} (init={es['init_from']}, K_sim=4)",
        )
        tr_dt = round(time.perf_counter() - t_tr, 1)
        ver = _verify_train_log(log_file, latest_pt, ename, require_k_sim=4)
        hyg = check_exploiter_hygiene(log_file, skip_warmup_updates=15)
        info = {
            "name": ename,
            "seed": es["seed"],
            "init_from": es["init_from"],
            "init_basin": es["init_basin"],
            "train_elapsed_s": tr_dt,
            "latest_pt": latest_pt.as_posix(),
            **ver,
            "hygiene": hyg,
        }
        _mark_done(d_tag, info)
        mini_train_info[ename] = info
        _log(
            f"[Round 1.5 MINI-EXP DONE] {ename}: wall={tr_dt:.1f}s, healthy={hyg['healthy']}, "
            f"u100={hyg['u100_wr_pct']}%, peak={hyg['peak_wr_pct']}%@U{hyg['peak_wr_upd']}, "
            f"final={hyg['final_wr_pct']}%"
        )

    # 6. Assemble 16-member Wave-B league directory & evaluate all 29 new mini-exploiter H2H pairs + DfaRef
    WAVE_B_LEAGUE_DIR.mkdir(parents=True, exist_ok=True)
    wave_b_seed_pop: List[Dict[str, Any]] = []
    for ent in wave_a_pop:
        dst = WAVE_B_LEAGUE_DIR / f"{ent['name']}.pt"
        _copy_if_changed(Path(ent["league_path"]), dst)
        row = dict(ent)
        row["league_path"] = dst.as_posix()
        wave_b_seed_pop.append(row)

    mini_entries: List[Dict[str, Any]] = []
    for es in mini_specs:
        ename = es["name"]
        src = CKPT_ROOT / ename / "latest.pt"
        dst = WAVE_B_LEAGUE_DIR / f"{ename}.pt"
        digest = _copy_if_changed(src, dst)
        e_row = {
            "name": ename,
            "role": "exploiter",
            "tier": "gen7_r1_mini_exploiter",
            "init_from": es["init_from"],
            "init_basin": es["init_basin"],
            "basin": ename,
            "path": src.as_posix(),
            "league_path": dst.as_posix(),
            "sha256": digest,
            "generation": 1,
            "is_fixed_bot": False,
            "eligible_for_deploy_minimax": False,
        }
        wave_b_seed_pop.append(e_row)
        mini_entries.append(e_row)

    _eval_h2h_missing_pairs_gpu(wave_b_seed_pop, cache, sim_hash, tag_prefix="r1_mini_exp", seed_base=161800)

    EXP_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    mini_dfa = _eval_dfa_ref_batch(
        mini_entries,
        EXP_EVAL_DIR / "exp_r16a_dfa_ref_400g.json",
        EXP_EVAL_DIR / "exp_r16a_dfa_ref_400g.md",
        games=400,
        seed=161900,
    )
    for er in mini_entries:
        _store_dfa_ref_in_cache(cache, er["sha256"], dfa_sha, sim_hash, mini_dfa[er["name"]])

    # Compute exact paired-bootstrap WR vs Wave-A Basin-Floored deploy_minimax (and Exact LP)
    shas_16 = [e["sha256"] for e in wave_b_seed_pop]
    names_16 = [e["name"] for e in wave_b_seed_pop]
    M_16, _, _ = cache.build_matrix(shas_16, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_16 = cache.build_cells_map(shas_16, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    dm_wa_w = dm_wa_active_sum["weights_by_name"]
    dm_wa_exact_w = _summarize_dm(dm_wa_exact)["weights_by_name"]

    mini_report: Dict[str, Any] = {}
    for e_local_idx, er in enumerate(mini_entries):
        ename = er["name"]
        e_idx = 14 + e_local_idx
        per_member_scores: Dict[str, float] = {}
        seed_scores_by_member: Dict[str, Sequence[float]] = {}
        member_wdl: Dict[str, Tuple[int, int, int]] = {}
        per_opp_detail: Dict[str, Any] = {}

        for j in range(14):
            opp_name = names_14[j]
            cell = cells_16[(e_idx, j)]
            per_member_scores[opp_name] = float(M_16[e_idx, j])
            member_wdl[opp_name] = (int(cell["w"]), int(cell["d"]), int(cell["l"]))
            if cell.get("seed_scores") is not None and len(cell["seed_scores"]) > 0:
                seed_scores_by_member[opp_name] = cell["seed_scores"]
            per_opp_detail[opp_name] = {
                "wdl": f"{cell['w']}-{cell['d']}-{cell['l']}",
                "wr_pct": round(100.0 * float(M_16[e_idx, j]), 3),
                "ci95": [round(100.0 * float(cell["ci_lo"]), 3), round(100.0 * float(cell["ci_hi"]), 3)],
                "avg_round": round(float(cell["avg_r"]), 2),
                "seat_skew_pp": cell.get("seat_skew_pp"),
                "dm_weight": float(dm_wa_w[opp_name]),
            }

        mix_eval = evaluate_exploiter_vs_nash_mixture(
            per_member_scores,
            dm_wa_w,
            seed_scores_by_member=seed_scores_by_member,
            member_wdl=member_wdl,
            n_boot=5000,
            seed=16199 + e_local_idx,
        )
        mix_eval_exact = evaluate_exploiter_vs_nash_mixture(
            per_member_scores,
            dm_wa_exact_w,
            seed_scores_by_member=seed_scores_by_member,
            member_wdl=member_wdl,
            n_boot=5000,
            seed=16299 + e_local_idx,
        )
        hyg = check_exploiter_hygiene(LOG_ROOT / f"{ename}.log", skip_warmup_updates=15)
        dfa_bd = mini_dfa[ename]
        mini_report[ename] = {
            "init_from": er["init_from"],
            "init_basin": er["init_basin"],
            "train_elapsed_s": mini_train_info[ename]["train_elapsed_s"],
            "startup_pfsp_line": mini_train_info[ename]["startup_pfsp_line"],
            "hygiene": hyg,
            "mixture_eval": mix_eval,
            "mixture_eval_vs_exact_lp": mix_eval_exact,
            "mixture_wr_pct": mix_eval["mixture_wr_pct"],
            "mixture_boot_ci95": [mix_eval["ci_lo_pct"], mix_eval["ci_hi_pct"]],
            "wave_a_mains_wr_pct": {
                m["name"]: per_opp_detail[m["name"]]["wr_pct"] for m in WAVE_A_MAINS
            },
            "per_opponent": per_opp_detail,
            "dfa_ref_r16_stage0a_offside": {
                "wdl": f"{dfa_bd['wins']}-{dfa_bd['draws']}-{dfa_bd['losses']}",
                "wr_pct": dfa_bd["wr_pct"],
                "ci95": [dfa_bd["ci_lo_pct"], dfa_bd["ci_hi_pct"]],
                "avg_round": dfa_bd["avg_round"],
                "r18_pct": dfa_bd["r18_pct"],
                "r20_pct": dfa_bd["r20_pct"],
            },
        }
        _log(
            f"[Round 1.5 MIXTURE] {ename} vs Wave-A Basin-Floored deploy_minimax: "
            f"{mix_eval['mixture_wr_pct']:.2f}% (paired 95% CI [{mix_eval['ci_lo_pct']:.2f}%, {mix_eval['ci_hi_pct']:.2f}%]) | "
            f"vs Exact LP: {mix_eval_exact['mixture_wr_pct']:.2f}% | BRF/ZOMG DfaRef={dfa_bd['wr_pct']:.2f}%"
        )

    # Also compute Wave-A Post-Mini-Exp exact LP for wave-to-wave progression tracking
    elig_16 = [i for i, e in enumerate(wave_b_seed_pop) if bool(e.get("eligible_for_deploy_minimax", False))]
    dm_wa_after_mini = solve_restricted_minimax_deploy(M_16, eligible_indices=elig_16, names=names_16)
    _log(
        f"[Round 1.5 Wave-A After Mini-Exp LP] minimax_attacker_wr={100.0 * dm_wa_after_mini['minimax_attacker_wr']:.2f}% "
        f"(worst={dm_wa_after_mini['worst_attacker_name']}, eff_supp={dm_wa_after_mini['eff_support']:.3f})"
    )

    summary = {
        "updated_utc": _utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "vetting_wave_a": vetting_results,
        "wave_a_population": wave_a_pop,
        "wave_b_seed_population": wave_b_seed_pop,
        "active_deploy_policy_wave_a": "basin_floored" if use_floored_wa else "exact_lp",
        "deploy_minimax_wave_a_exact": _summarize_dm(dm_wa_exact),
        "deploy_minimax_wave_a_basin_floored": _summarize_dm(dm_wa_floored),
        "deploy_minimax_wave_a": dm_wa_active_sum,
        "deploy_minimax_wave_a_after_mini_exp": _summarize_dm(dm_wa_after_mini),
        "mini_exploiters": mini_report,
    }
    _write_json_atomic(LOG_ROOT / "stage1_5_summary.json", summary)
    _mark_done(
        "stage1_5_wave_a_mini_exp",
        {
            "elapsed_s": summary["elapsed_s"],
            "wave_a_exact_minimax_wr_pct": summary["deploy_minimax_wave_a_exact"]["minimax_attacker_wr_pct"],
            "wave_a_active_minimax_wr_pct": summary["deploy_minimax_wave_a"]["minimax_attacker_wr_pct"],
            "exp_r16a_self_mix_wr_pct": mini_report["exp_r16a_self"]["mixture_wr_pct"],
            "exp_r16a_cross_mix_wr_pct": mini_report["exp_r16a_cross"]["mixture_wr_pct"],
        },
    )
    _log(f"=== STAGE 1.5 COMPLETE ({summary['elapsed_s']:.1f}s) ===")
    return summary


# =============================================================================
# Stage 2 (Round 2 / Wave B) — Counter-Hardening (2 x 700u Counter-Mains) &
#                              Post-Wave-B deploy_minimax
# =============================================================================

def _select_wave_b_counter_inits(s15: Mapping[str, Any]) -> Tuple[str, str]:
    """
    Selects distinct Wave-A vetted mains:
      - `r16_s5_counter_a`: Wave-A vetted main scoring LOWEST against `exp_r16a_self`
      - `r16_s6_counter_b`: DISTINCT Wave-A vetted main scoring LOWEST against `exp_r16a_cross`
    """
    vet_wa = s15["vetting_wave_a"]
    wa_names = [m["name"] for m in WAVE_A_MAINS]
    vetted_wa = [nm for nm in wa_names if bool(vet_wa[nm]["eligible_for_deploy_minimax"])]
    cands = vetted_wa if len(vetted_wa) >= 2 else wa_names

    # Note: mini_exploiters[exp]["per_opponent"][cand]["wr_pct"] is the EXPLOITER's WR against cand.
    # So cand's WR against exploiter is 100.0 - exploiter_wr_pct!
    exp_self_vs = s15["mini_exploiters"]["exp_r16a_self"]["per_opponent"]
    exp_cross_vs = s15["mini_exploiters"]["exp_r16a_cross"]["per_opponent"]

    cand_wr_vs_self = {nm: round(100.0 - float(exp_self_vs[nm]["wr_pct"]), 3) for nm in cands}
    cand_wr_vs_cross = {nm: round(100.0 - float(exp_cross_vs[nm]["wr_pct"]), 3) for nm in cands}

    init_a = min(cands, key=lambda nm: (cand_wr_vs_self[nm], nm))
    rem_cands = [nm for nm in cands if nm != init_a]
    init_b = min(rem_cands, key=lambda nm: (cand_wr_vs_cross[nm], nm))

    _log(
        f"[Wave B Counter Init Selection] candidates={cands} | "
        f"WR vs exp_r16a_self={cand_wr_vs_self} -> counter_a={init_a} | "
        f"WR vs exp_r16a_cross={cand_wr_vs_cross} -> counter_b={init_b}"
    )
    assert init_a != init_b
    return init_a, init_b


def run_stage2_wave_b() -> Dict[str, Any]:
    if _is_done("stage2_wave_b_post_main"):
        _log("[Stage 2] Already completed (.done_stage2_wave_b_post_main.json found); loading.")
        return _read_json(LOG_ROOT / "stage2_summary.json")

    _log("=== STAGE 2 (ROUND 2 / WAVE B): Capped/Anchored Wave-B Meta + 2x700u Counter-Mains + Post-Wave-B deploy_minimax ===")
    t0 = time.perf_counter()
    sim_hash = _get_offside_sim_hash()
    dfa_sha = _dfa_ref_sha(sim_hash)
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    s15 = _read_json(LOG_ROOT / "stage1_5_summary.json")
    wave_b_seed_pop: List[Dict[str, Any]] = list(s15["wave_b_seed_population"])

    # 1. Solve train_meta_wave_b.json over the 16-member wave_b_league
    names_16 = [e["name"] for e in wave_b_seed_pop]
    shas_16 = [e["sha256"] for e in wave_b_seed_pop]
    elig_mask_16 = [bool(e.get("eligible_for_deploy_minimax", False)) for e in wave_b_seed_pop]
    M_16, _, _ = cache.build_matrix(shas_16, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_16 = cache.build_cells_map(shas_16, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    capped_wb = solve_capped_anchored_train_meta(
        M_16,
        names_16,
        elig_mask_16,
        dual_weight=WAVE_B_DUAL_WEIGHT,
        qre_tau=WAVE_B_QRE_TAU,
        single_cap=WAVE_B_SINGLE_CAP,
        min_floor=WAVE_B_MIN_FLOOR,
        explicit_floors=WAVE_B_EXPLICIT_FLOORS,
    )
    wb_meta_json = LOG_ROOT / "train_meta_wave_b.json"
    export_v5_payoff_json(
        wb_meta_json,
        names_16,
        capped_wb["weights"],
        M_16,
        meta={
            "phase": "r16_wave_b_capped_anchored_train_meta",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": capped_wb["solver"],
            "dual_weight": WAVE_B_DUAL_WEIGHT,
            "qre_tau": WAVE_B_QRE_TAU,
            "single_cap": WAVE_B_SINGLE_CAP,
            "min_floor": WAVE_B_MIN_FLOOR,
            "explicit_floors": WAVE_B_EXPLICIT_FLOORS,
            "eff_support": round(float(capped_wb["eff_support"]), 6),
            "paths": {e["name"]: e["league_path"] for e in wave_b_seed_pop},
            "roles": {e["name"]: e["role"] for e in wave_b_seed_pop},
            "cells": cells_16,
            "q_star": {k: round(float(v), 6) for k, v in capped_wb["q_star_by_name"].items()},
            "qre_tau014": capped_wb["qre_result"].to_dict(names_16),
        },
    )
    ranked_wb = sorted(capped_wb["weights_by_name"].items(), key=lambda kv: -kv[1])
    _log(
        f"[Wave B] train_meta_wave_b (eff_supp={capped_wb['eff_support']:.3f}): "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in ranked_wb[:8])
    )

    # 2. Train 2 Orthogonal Wave-B Counter-Mains (700u each, mode=28, K_sim=4, switch=3)
    init_a, init_b = _select_wave_b_counter_inits(s15)
    wave_b_mains = [
        {"name": "r16_s5_counter_a", "basin": "counter_a", "seed": 2051, "init_from": init_a, "target_exp": "exp_r16a_self"},
        {"name": "r16_s6_counter_b", "basin": "counter_b", "seed": 2052, "init_from": init_b, "target_exp": "exp_r16a_cross"},
    ]

    map_paths_spec = build_weighted_train_pool(offside_copies=16, peer_slugs=R16_POOL_SPEC_16)
    leak_spec = assert_zero_leakage(map_paths_spec)
    assert leak_spec["ok"] and len(map_paths_spec) == 32

    wb_train_runs: Dict[str, Any] = {}
    for spec in wave_b_mains:
        name = spec["name"]
        done_tag = f"stage2_train_{name}"
        save_dir = CKPT_ROOT / name
        latest_pt = save_dir / "latest.pt"
        log_file = LOG_ROOT / f"{name}.log"
        init_pt = (WAVE_B_LEAGUE_DIR / f"{spec['init_from']}.pt").as_posix()

        if _is_done(done_tag) and latest_pt.is_file():
            _log(f"[Wave B] {name} already trained (.done_{done_tag}.json); skipping.")
            wb_train_runs[name] = _read_json(_done_path(done_tag))
            continue

        t_tr = time.perf_counter()
        _run_cmd(
            [
                PY_EXE, "rl/train_v5.py",
                "--save-dir", str(save_dir),
                "--log-jsonl", str(save_dir / "train_metrics.jsonl"),
                "--log-file", str(log_file),
                "--run-name", name,
                "--seed", str(spec["seed"]),
                "--init-ckpt", init_pt,
                "--map-summary-dim", "48",
                "--data-dir", DATA_DIR,
                "--spatial-arch", "oracle_ptr",
                "--map-paths", *map_paths_spec,
                "--num-envs", "512",
                "--rollout-steps", "256",
                "--updates", "700",
                "--minibatches", "8",
                "--ppo-epochs", "2",
                "--mode", "28",
                "--sim2real",
                "--no-dual-selfplay",
                "--shaping", "0.0",
                "--search-every", "0",
                "--gamma", "1.0",
                "--gae-lambda", "0.995",
                "--ent-coef", "0.0050",
                "--ent-coef-end", "0.0018",
                "--sub-ent-mult", "0.05",
                "--lr", "1.6e-4",
                "--lr-end", "1.8e-5",
                "--critic-lr", "5e-4",
                "--actor-adam-eps", "1e-7",
                "--target-kl", "0.02",
                "--pfsp-mode", "nash",
                "--pfsp-k-sim", "4",
                "--pfsp-switch-every", "3",
                "--payoff-json", str(wb_meta_json),
                "--league-dir", str(WAVE_B_LEAGUE_DIR),
                "--league-frac", "0.86",
                "--v4-league-dir", V4_SPARRING_DIR,
                "--v4-league-frac", "0.08",
                "--v4-allow-hash-mismatch",
                "--disable-reserve",
                "--enable-multi-wait",
                "--rollout-cap-mult", "4.0",
                "--allow-hash-mismatch",
                "--log-every", "10",
                "--save-every", "200",
                "--fork-archive", FORK_ARCHIVE_TRAIN,
                "--fork-prob", "0.10",
                "--fork-burnin", "12",
                "--fork-include-bots",
            ],
            desc=f"Train Wave-B Counter-Main {name} (init={spec['init_from']}, mode=28, U=700, K_sim=4)",
        )
        tr_dt = round(time.perf_counter() - t_tr, 1)
        ver = _verify_train_log(log_file, latest_pt, name, require_k_sim=4)
        info = {
            "name": name,
            "basin": spec["basin"],
            "seed": spec["seed"],
            "init_from": spec["init_from"],
            "target_exp": spec["target_exp"],
            "mode": 28,
            "updates": 700,
            "elapsed_s": tr_dt,
            "latest_pt": latest_pt.as_posix(),
            **ver,
        }
        _mark_done(done_tag, info)
        wb_train_runs[name] = info
        _log(f"[Wave B VERIFIED] {name}: D_map={ver['map_summary_dim']}, U={ver['update']}, wall={tr_dt:.1f}s | {ver['startup_pfsp_line']}")

    # 3. Decoupled Vetting (+ conditional 150u mode=29 auto-polish) for both Wave-B counter-mains
    wb_vetting: Dict[str, Dict[str, Any]] = {}
    for spec in wave_b_mains:
        name = spec["name"]
        v_tag = f"stage2_vet_{name}"
        if _is_done(v_tag):
            vet = _read_json(_done_path(v_tag))
            _log(
                f"[Wave B Vet cached] {name}: 10-Bot={vet['ten_bot_macro_wr_pct']:.2f}%, "
                f"DfaRef={vet['dfa_ref_wr_pct']:.2f}%, baked_W={vet['baked_w_wr_pct']:.2f}%, "
                f"OOD8={vet['ood8_wr_pct']:.2f}%, OOD9={vet['ood9_wr_pct']:.2f}%, "
                f"3-HO V4={vet['ho3_v4_mean_wr_pct']:.2f}%, eligible={vet['eligible_for_deploy_minimax']}"
            )
            wb_vetting[name] = vet
            continue

        latest_pt = CKPT_ROOT / name / "latest.pt"
        vet = _vet_single_main_decoupled(name, latest_pt, seed_offset=200)
        vet["auto_polish_triggered"] = False
        vet["auto_polish_accepted"] = False
        _log(
            f"[Wave B Vet] {name}: 10-Bot={vet['ten_bot_macro_wr_pct']:.2f}% "
            f"(min={vet['worst_bot_name']} {vet['worst_bot_wr_pct']:.1f}%), "
            f"DfaRef={vet['dfa_ref_wr_pct']:.2f}%, baked_W={vet['baked_w_wr_pct']:.2f}%, "
            f"OOD8={vet['ood8_wr_pct']:.2f}%, OOD9={vet['ood9_wr_pct']:.2f}%, "
            f"3-HO V4={vet['ho3_v4_mean_wr_pct']:.2f}% (min={vet['worst_v4_name']} {vet['worst_v4_wr_pct']:.1f}%), "
            f"eligible={vet['eligible_for_deploy_minimax']}"
        )
        if not vet["eligible_for_deploy_minimax"]:
            vet = _run_conditional_auto_polish(
                name,
                int(spec["seed"]),
                0.10,
                vet,
                league_dir=WAVE_B_LEAGUE_DIR,
                payoff_json=wb_meta_json,
            )
            _log(
                f"[Wave B Post-Polish Final] {name}: accepted={vet['auto_polish_accepted']} | "
                f"10-Bot={vet['ten_bot_macro_wr_pct']:.2f}%, DfaRef={vet['dfa_ref_wr_pct']:.2f}%, "
                f"OOD8={vet['ood8_wr_pct']:.2f}%, OOD9={vet['ood9_wr_pct']:.2f}%, "
                f"3-HO V4={vet['ho3_v4_mean_wr_pct']:.2f}%, eligible={vet['eligible_for_deploy_minimax']}"
            )
        if "dfa_ref_raw" in vet:
            _store_dfa_ref_in_cache(cache, vet["sha256"], dfa_sha, sim_hash, vet["dfa_ref_raw"])
        _mark_done(v_tag, _strip_dfa_raw(vet))
        wb_vetting[name] = _strip_dfa_raw(vet)

    # 4. Assemble 18-member post_wave_b_league/ & run all 33 new Wave-B H2H pairs
    POST_WAVE_B_LEAGUE_DIR.mkdir(parents=True, exist_ok=True)
    post_wb_pop: List[Dict[str, Any]] = []
    for ent in wave_b_seed_pop:
        dst = POST_WAVE_B_LEAGUE_DIR / f"{ent['name']}.pt"
        _copy_if_changed(Path(ent["league_path"]), dst)
        row = dict(ent)
        row["league_path"] = dst.as_posix()
        post_wb_pop.append(row)

    for spec in wave_b_mains:
        name = spec["name"]
        src = CKPT_ROOT / name / "latest.pt"
        dst = POST_WAVE_B_LEAGUE_DIR / f"{name}.pt"
        digest = _copy_if_changed(src, dst)
        vet = wb_vetting[name]
        post_wb_pop.append(
            {
                "name": name,
                "role": "main",
                "tier": "gen7_wave_b_counter_main",
                "basin": spec["basin"],
                "init_from": spec["init_from"],
                "path": src.as_posix(),
                "league_path": dst.as_posix(),
                "sha256": digest,
                "generation": 2,
                "is_fixed_bot": False,
                "eligible_for_deploy_minimax": bool(vet["eligible_for_deploy_minimax"]),
            }
        )

    assert len(post_wb_pop) == 18
    _eval_h2h_missing_pairs_gpu(post_wb_pop, cache, sim_hash, tag_prefix="wave_b", seed_base=162500)

    # 5. Solve BOTH Post-Wave-B Exact LP AND Basin-Floored deploy_minimax
    names_18 = [e["name"] for e in post_wb_pop]
    shas_18 = [e["sha256"] for e in post_wb_pop]
    M_18, _, _ = cache.build_matrix(shas_18, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    elig_18 = [i for i, e in enumerate(post_wb_pop) if bool(e.get("eligible_for_deploy_minimax", False))]
    basin_groups_18 = _build_basin_groups(post_wb_pop, POST_WAVE_B_BASIN_MEMBERS)

    dm_pm_exact = solve_restricted_minimax_deploy(M_18, eligible_indices=elig_18, names=names_18)
    dm_pm_floored = solve_basin_floored_deploy_minimax(
        M_18,
        eligible_indices=elig_18,
        basin_groups=basin_groups_18,
        min_basin_weight=POST_WAVE_B_MIN_BASIN_WEIGHT,
        max_penalty_pp=POST_WAVE_B_MAX_PENALTY_PP,
        names=names_18,
    )
    use_floored_pm = bool(dm_pm_floored["basin_floor_applied"])
    dm_pm_active = dm_pm_floored if use_floored_pm else dm_pm_exact

    qre_18_008 = solve_qre_equilibrium(M_18, tau=0.08)
    qre_18_014 = solve_qre_equilibrium(M_18, tau=0.14)
    cells_18 = cache.build_cells_map(shas_18, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    paths_18 = {e["name"]: e["league_path"] for e in post_wb_pop}
    roles_18 = {e["name"]: e["role"] for e in post_wb_pop}

    pm_json = LOG_ROOT / "payoff_post_main_deploy_minimax.json"
    export_v5_payoff_json(
        pm_json,
        names_18,
        dm_pm_active["weights"],
        M_18,
        meta={
            "phase": "r16_post_wave_b_deploy_minimax",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": "basin_floored_deploy_minimax" if use_floored_pm else "deploy_minimax_simplex_lp",
            "active_deploy_policy": "basin_floored" if use_floored_pm else "exact_lp",
            "paths": paths_18,
            "roles": roles_18,
            "cells": cells_18,
            "exact_lp_deploy_minimax": _summarize_dm(dm_pm_exact),
            "basin_floored_deploy_minimax": _summarize_dm(dm_pm_floored),
            "deploy_qre_18_tau008": qre_18_008.to_dict(names_18),
            "deploy_qre_18_tau014": qre_18_014.to_dict(names_18),
        },
        deploy_minimax=dm_pm_active,
        deploy_minimax_basin_floored=dm_pm_floored,
    )
    _log(
        f"[Post-Wave-B] Exact LP deploy_minimax={100.0 * dm_pm_exact['minimax_attacker_wr']:.2f}% "
        f"(worst={dm_pm_exact['worst_attacker_name']}, eff_supp={dm_pm_exact['eff_support']:.3f}): "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm_pm_exact["weights_by_name"].items() if v > 1e-4)
    )
    _log(
        f"[Post-Wave-B] Basin-Floored deploy_minimax={100.0 * dm_pm_floored['minimax_attacker_wr']:.2f}% "
        f"(applied={use_floored_pm}, penalty={dm_pm_floored['lp_penalty_pp']:+.3f}pp, "
        f"eff_eps={dm_pm_floored['effective_min_basin_weight']:.4f}, eff_supp={dm_pm_floored['eff_support']:.3f}): "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm_pm_floored["weights_by_name"].items() if v > 1e-4)
    )

    # 6. Export & CPU-verify deploy_bundle_post_main.json
    bundle_pm = LOG_ROOT / "deploy_bundle_post_main.json"
    _run_cmd(
        [
            PY_EXE, "scripts/export_deploy_bundle.py",
            "--payoff-json", str(pm_json),
            "--out", str(bundle_pm),
            "--min-weight", "1e-4",
            "--verify-load-cpu",
        ],
        desc="Export & verify-load-cpu deploy_bundle_post_main.json",
    )

    summary = {
        "updated_utc": _utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "wave_b_train_meta_weights": {k: round(float(v), 6) for k, v in capped_wb["weights_by_name"].items()},
        "wave_b_train_meta_eff_support": round(float(capped_wb["eff_support"]), 4),
        "wave_b_runs": wb_train_runs,
        "vetting_wave_b": wb_vetting,
        "post_wave_b_population": post_wb_pop,
        "active_deploy_policy": "basin_floored" if use_floored_pm else "exact_lp",
        "deploy_minimax_post_main_exact": _summarize_dm(dm_pm_exact),
        "deploy_minimax_post_main_basin_floored": _summarize_dm(dm_pm_floored),
        "deploy_minimax_post_main": _summarize_dm(dm_pm_active),
        "deploy_bundle_post_main": bundle_pm.as_posix(),
    }
    _write_json_atomic(LOG_ROOT / "stage2_summary.json", summary)
    _mark_done(
        "stage2_wave_b_post_main",
        {
            "elapsed_s": summary["elapsed_s"],
            "exact_minimax_wr_pct": summary["deploy_minimax_post_main_exact"]["minimax_attacker_wr_pct"],
            "active_minimax_wr_pct": summary["deploy_minimax_post_main"]["minimax_attacker_wr_pct"],
            "basin_floor_applied": use_floored_pm,
        },
    )
    _log(f"=== STAGE 2 (WAVE B) COMPLETE ({summary['elapsed_s']:.1f}s) ===")
    return summary


# =============================================================================
# Stage 3 — Final Dual-Basin Full 85.2M (650u) Strict --mode 0 Audit Exploiters,
#           Official End deploy_minimax, and Verified Production Deploy Artifacts
# =============================================================================

def run_stage3() -> Dict[str, Any]:
    if _is_done("stage3_eval_end"):
        _log("[Stage 3] Already completed (.done_stage3_eval_end.json found); loading.")
        return _read_json(LOG_ROOT / "stage3_summary.json")

    _log("=== STAGE 3: Final Dual-Basin 85.2M Audit Exploiters + 37-Pair H2H + End deploy_minimax + Deploy Router ===")
    t0 = time.perf_counter()
    sim_hash = _get_offside_sim_hash()
    dfa_sha = _dfa_ref_sha(sim_hash)
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    s15 = _read_json(LOG_ROOT / "stage1_5_summary.json")
    s2 = _read_json(LOG_ROOT / "stage2_summary.json")
    post_wb_pop: List[Dict[str, Any]] = list(s2["post_wave_b_population"])
    names_18 = [e["name"] for e in post_wb_pop]
    shas_18 = [e["sha256"] for e in post_wb_pop]
    M_18, _, _ = cache.build_matrix(shas_18, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    (self_init, self_basin), (cross_init, cross_basin) = _select_dual_basin_inits(
        s2["deploy_minimax_post_main"], M_18, names_18
    )
    _log(
        f"[Stage 3] Dual-basin 85.2M exploiter inits: "
        f"exp_r16_self <- {self_init} (basin={self_basin}), "
        f"exp_r16_cross <- {cross_init} (basin={cross_basin})"
    )

    exp_specs = [
        {"name": "exp_r16_self", "seed": 2061, "init_from": self_init, "init_basin": self_basin},
        {"name": "exp_r16_cross", "seed": 2062, "init_from": cross_init, "init_basin": cross_basin},
    ]

    train_meta_info: Dict[str, Dict[str, Any]] = {}
    for es in exp_specs:
        ename = es["name"]
        d_tag = f"stage3_{ename}"
        save_dir = CKPT_ROOT / ename
        latest_pt = save_dir / "latest.pt"
        log_file = LOG_ROOT / f"{ename}.log"
        init_pt = (POST_WAVE_B_LEAGUE_DIR / f"{es['init_from']}.pt").as_posix()

        if _is_done(d_tag) and latest_pt.is_file():
            _log(f"[Stage 3] {ename} already trained (.done_{d_tag}.json); skipping.")
            train_meta_info[ename] = _read_json(_done_path(d_tag))
            continue

        t_tr = time.perf_counter()
        _run_cmd(
            [
                PY_EXE, "rl/train_v5.py",
                "--data-dir", DATA_DIR,
                "--map-paths", OFFSIDE_MAP,
                "--spatial-arch", "oracle_ptr",
                "--map-summary-dim", "48",
                "--save-dir", str(save_dir),
                "--league-dir", str(POST_WAVE_B_LEAGUE_DIR),
                "--log-jsonl", str(save_dir / "train_metrics.jsonl"),
                "--log-file", str(log_file),
                "--run-name", ename,
                "--num-envs", "512",
                "--rollout-steps", "256",
                "--updates", "650",
                "--minibatches", "8",
                "--ppo-epochs", "2",
                "--mode", "0",
                "--sim2real",
                "--gamma", "1.0",
                "--gae-lambda", "0.995",
                "--shaping", "0.0",
                "--pfsp-mode", "nash",
                "--pfsp-k-sim", "4",
                "--pfsp-switch-every", "3",
                "--payoff-json", str(LOG_ROOT / "payoff_post_main_deploy_minimax.json"),
                "--league-frac", "1.0",
                "--no-dual-selfplay",
                "--search-every", "0",
                "--ent-coef", "0.004",
                "--ent-coef-end", "0.0005",
                "--sub-ent-mult", "0.05",
                "--lr", "2.0e-4",
                "--lr-end", "3.0e-5",
                "--critic-lr", "5e-4",
                "--actor-adam-eps", "1e-7",
                "--critic-warmup-updates", "15",
                "--target-kl", "0.02",
                "--log-every", "10",
                "--save-every", "100",
                "--seed", str(es["seed"]),
                "--allow-hash-mismatch",
                "--init-ckpt", init_pt,
                "--disable-reserve",
                "--enable-multi-wait",
                "--rollout-cap-mult", "4.0",
            ],
            desc=f"Train final 85.2M audit exploiter {ename} (init={es['init_from']}, K_sim=4)",
        )
        tr_dt = round(time.perf_counter() - t_tr, 1)
        ver = _verify_train_log(log_file, latest_pt, ename, require_k_sim=4)
        hyg = check_exploiter_hygiene(log_file, skip_warmup_updates=15)
        info = {
            "name": ename,
            "seed": es["seed"],
            "init_from": es["init_from"],
            "init_basin": es["init_basin"],
            "train_elapsed_s": tr_dt,
            "latest_pt": latest_pt.as_posix(),
            **ver,
            "hygiene": hyg,
        }
        _mark_done(d_tag, info)
        train_meta_info[ename] = info
        _log(
            f"[Stage 3 DONE] {ename}: wall={tr_dt:.1f}s, healthy={hyg['healthy']}, "
            f"u100={hyg['u100_wr_pct']}%, peak={hyg['peak_wr_pct']}%@U{hyg['peak_wr_upd']}, "
            f"upd90={hyg['upd_to_90_pct']}, final={hyg['final_wr_pct']}%"
        )

    # Assemble 20-member End population & end_league/
    END_LEAGUE_DIR.mkdir(parents=True, exist_ok=True)
    end_pop: List[Dict[str, Any]] = []
    for ent in post_wb_pop:
        dst = END_LEAGUE_DIR / f"{ent['name']}.pt"
        _copy_if_changed(Path(ent["league_path"]), dst)
        row = dict(ent)
        row["league_path"] = dst.as_posix()
        end_pop.append(row)

    exp_entries: List[Dict[str, Any]] = []
    for es in exp_specs:
        ename = es["name"]
        src = CKPT_ROOT / ename / "latest.pt"
        dst = END_LEAGUE_DIR / f"{ename}.pt"
        digest = _copy_if_changed(src, dst)
        e_row = {
            "name": ename,
            "role": "exploiter",
            "tier": "gen7_end_exploiter",
            "init_from": es["init_from"],
            "init_basin": es["init_basin"],
            "basin": ename,
            "path": src.as_posix(),
            "league_path": dst.as_posix(),
            "sha256": digest,
            "generation": 2,
            "is_fixed_bot": False,
            "eligible_for_deploy_minimax": False,
        }
        end_pop.append(e_row)
        exp_entries.append(e_row)

    assert len(end_pop) == 20
    # Evaluate all 37 new pairs (18 + 18 + 1) on GPU with exact pair_scores + seat_skew_pp
    _eval_h2h_missing_pairs_gpu(end_pop, cache, sim_hash, tag_prefix="end_exp", seed_base=163500)

    # Evaluate both exploiters against R16 Stage-0A BRF/ZOMG DfaReferenceBot (400g Offside)
    EXP_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    exp_dfa = _eval_dfa_ref_batch(
        exp_entries,
        EXP_EVAL_DIR / "exp_r16_dfa_ref_400g.json",
        EXP_EVAL_DIR / "exp_r16_dfa_ref_400g.md",
        games=400,
        seed=163900,
    )
    for er in exp_entries:
        _store_dfa_ref_in_cache(cache, er["sha256"], dfa_sha, sim_hash, exp_dfa[er["name"]])

    # Compute paired-by-seed 95% bootstrap CIs vs active Post-Wave-B deploy mixture (and exact LP)
    dm_pm_weights = s2["deploy_minimax_post_main"]["weights_by_name"]
    dm_pm_exact_weights = s2["deploy_minimax_post_main_exact"]["weights_by_name"]
    names_20 = [e["name"] for e in end_pop]
    shas_20 = [e["sha256"] for e in end_pop]
    M_20, _, _ = cache.build_matrix(shas_20, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_20 = cache.build_cells_map(shas_20, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    all_gen7_main_names = [m["name"] for m in WAVE_A_MAINS] + ["r16_s5_counter_a", "r16_s6_counter_b"]
    exploiters_report: Dict[str, Any] = {}
    for e_local_idx, er in enumerate(exp_entries):
        ename = er["name"]
        e_idx = 18 + e_local_idx
        per_member_scores: Dict[str, float] = {}
        seed_scores_by_member: Dict[str, Sequence[float]] = {}
        member_wdl: Dict[str, Tuple[int, int, int]] = {}
        per_opp_detail: Dict[str, Any] = {}

        for j in range(18):
            opp_name = names_18[j]
            cell = cells_20[(e_idx, j)]
            per_member_scores[opp_name] = float(M_20[e_idx, j])
            member_wdl[opp_name] = (int(cell["w"]), int(cell["d"]), int(cell["l"]))
            if cell.get("seed_scores") is not None and len(cell["seed_scores"]) > 0:
                seed_scores_by_member[opp_name] = cell["seed_scores"]
            per_opp_detail[opp_name] = {
                "wdl": f"{cell['w']}-{cell['d']}-{cell['l']}",
                "wins": int(cell["w"]),
                "draws": int(cell["d"]),
                "losses": int(cell["l"]),
                "wr_pct": round(100.0 * float(M_20[e_idx, j]), 3),
                "ci95": [round(100.0 * float(cell["ci_lo"]), 3), round(100.0 * float(cell["ci_hi"]), 3)],
                "avg_round": round(float(cell["avg_r"]), 2),
                "seat_skew_pp": cell.get("seat_skew_pp"),
                "dm_weight": float(dm_pm_weights[opp_name]),
            }

        assert len(seed_scores_by_member) == 18, (
            f"Expected paired seed_scores for all 18 Post-Wave-B members for {ename}, got {len(seed_scores_by_member)}"
        )
        mix_eval = evaluate_exploiter_vs_nash_mixture(
            per_member_scores,
            dm_pm_weights,
            seed_scores_by_member=seed_scores_by_member,
            member_wdl=member_wdl,
            n_boot=5000,
            seed=16399 + e_local_idx,
        )
        mix_eval_exact = evaluate_exploiter_vs_nash_mixture(
            per_member_scores,
            dm_pm_exact_weights,
            seed_scores_by_member=seed_scores_by_member,
            member_wdl=member_wdl,
            n_boot=5000,
            seed=16499 + e_local_idx,
        )
        assert mix_eval["ci_lo"] is not None and mix_eval["ci_hi"] is not None
        assert mix_eval["ci_method"] == "paired_seed_bootstrap"

        hyg = check_exploiter_hygiene(LOG_ROOT / f"{ename}.log", skip_warmup_updates=15)
        dfa_bd = exp_dfa[ename]
        exploiters_report[ename] = {
            "init_from": er["init_from"],
            "init_basin": er["init_basin"],
            "train_elapsed_s": train_meta_info[ename]["train_elapsed_s"],
            "startup_pfsp_line": train_meta_info[ename]["startup_pfsp_line"],
            "hygiene": hyg,
            "mixture_eval": mix_eval,
            "mixture_eval_vs_exact_lp": mix_eval_exact,
            "mixture_wr_pct": mix_eval["mixture_wr_pct"],
            "mixture_boot_ci95": [mix_eval["ci_lo_pct"], mix_eval["ci_hi_pct"]],
            "ci_method": mix_eval["ci_method"],
            "gen7_mains_wr_pct": {nm: per_opp_detail[nm]["wr_pct"] for nm in all_gen7_main_names},
            "per_opponent": per_opp_detail,
            "dfa_ref_r16_stage0a_offside": {
                "wdl": f"{dfa_bd['wins']}-{dfa_bd['draws']}-{dfa_bd['losses']}",
                "wr_pct": dfa_bd["wr_pct"],
                "ci95": [dfa_bd["ci_lo_pct"], dfa_bd["ci_hi_pct"]],
                "avg_round": dfa_bd["avg_round"],
                "r18_pct": dfa_bd["r18_pct"],
                "r20_pct": dfa_bd["r20_pct"],
            },
        }
        _log(
            f"[Stage 3 MIXTURE] {ename} vs Post-Wave-B ({s2['active_deploy_policy']}): "
            f"{mix_eval['mixture_wr_pct']:.2f}% (paired 95% CI [{mix_eval['ci_lo_pct']:.2f}%, {mix_eval['ci_hi_pct']:.2f}%]) | "
            f"vs Exact LP: {mix_eval_exact['mixture_wr_pct']:.2f}% | BRF/ZOMG DfaRef={dfa_bd['wr_pct']:.2f}%"
        )

    exp_h2h_cell = cells_20[(18, 19)]

    # Solve Official R16 End deploy_minimax (Exact LP + Basin-Floored check)
    elig_20 = [i for i, e in enumerate(end_pop) if bool(e.get("eligible_for_deploy_minimax", False))]
    basin_groups_20 = _build_basin_groups(end_pop, POST_WAVE_B_BASIN_MEMBERS)
    dm_end_exact = solve_restricted_minimax_deploy(M_20, eligible_indices=elig_20, names=names_20)
    dm_end_floored = solve_basin_floored_deploy_minimax(
        M_20,
        eligible_indices=elig_20,
        basin_groups=basin_groups_20,
        min_basin_weight=POST_WAVE_B_MIN_BASIN_WEIGHT,
        max_penalty_pp=POST_WAVE_B_MAX_PENALTY_PP,
        names=names_20,
    )
    qre_20_008 = solve_qre_equilibrium(M_20, tau=0.08)
    qre_20_014 = solve_qre_equilibrium(M_20, tau=0.14)

    paths_20 = {e["name"]: e["league_path"] for e in end_pop}
    roles_20 = {e["name"]: e["role"] for e in end_pop}
    end_json = LOG_ROOT / "payoff_end_deploy_minimax.json"
    export_v5_payoff_json(
        end_json,
        names_20,
        dm_end_exact["weights"],
        M_20,
        meta={
            "phase": "r16_end_deploy_minimax",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": "deploy_minimax_simplex_lp",
            "paths": paths_20,
            "roles": roles_20,
            "cells": cells_20,
            "exact_lp_deploy_minimax": _summarize_dm(dm_end_exact),
            "basin_floored_deploy_minimax": _summarize_dm(dm_end_floored),
            "deploy_qre_20_tau008": qre_20_008.to_dict(names_20),
            "deploy_qre_20_tau014": qre_20_014.to_dict(names_20),
        },
        deploy_minimax=dm_end_exact,
        deploy_minimax_basin_floored=dm_end_floored,
    )
    _log(
        f"[Stage 3 END deploy_minimax Exact LP] minimax_attacker_wr={100.0 * dm_end_exact['minimax_attacker_wr']:.2f}% "
        f"(target <=58%, worst={dm_end_exact['worst_attacker_name']}, eff_supp={dm_end_exact['eff_support']:.3f}): "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm_end_exact["weights_by_name"].items() if v > 1e-4)
    )
    _log(
        f"[Stage 3 END Basin-Floored Check] minimax_attacker_wr={100.0 * dm_end_floored['minimax_attacker_wr']:.2f}% "
        f"(applied={dm_end_floored['basin_floor_applied']}, penalty={dm_end_floored['lp_penalty_pp']:+.3f}pp, "
        f"eff_eps={dm_end_floored['effective_min_basin_weight']:.4f}, eff_supp={dm_end_floored['eff_support']:.3f}): "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm_end_floored["weights_by_name"].items() if v > 1e-4)
    )

    # Export & CPU-verify Production Deploy Artifacts:
    # 1. deploy_bundle_offside.json
    bundle_offside = LOG_ROOT / "deploy_bundle_offside.json"
    _run_cmd(
        [
            PY_EXE, "scripts/export_deploy_bundle.py",
            "--payoff-json", str(end_json),
            "--out", str(bundle_offside),
            "--min-weight", "1e-4",
            "--verify-load-cpu",
        ],
        desc="Export & verify-load-cpu deploy_bundle_offside.json",
    )

    # 2. Multi-Map Default Route Selection with Strict Incumbent Protection vs r15_s1_gen
    #    Run full OOD25+DfaRef audit on r15_s1_gen + r16_s1_gen + any Gen-7 main with vetting OOD9 >= 88.0%
    #    (saved to Stage-4 audit paths & markers so Stage 4 reuses with 0 duplicate evals!)
    vet_all = {**s15["vetting_wave_a"], **s2["vetting_wave_b"]}
    mm_candidates: List[Tuple[str, str, Path]] = [
        ("r15_s1_gen_rebaseline", "r15_s1_gen", END_LEAGUE_DIR / "r15_s1_gen.pt"),
        ("r16_s1_gen", "r16_s1_gen", END_LEAGUE_DIR / "r16_s1_gen.pt"),
    ]
    for nm in all_gen7_main_names:
        if nm == "r16_s1_gen":
            continue
        if float(vet_all[nm]["ood9_wr_pct"]) >= 88.0:
            mm_candidates.append((nm, nm, END_LEAGUE_DIR / f"{nm}.pt"))

    mm_eval_table: Dict[str, Dict[str, Any]] = {}
    for tag, label, ck_p in mm_candidates:
        aj = _run_full_audit_job(tag, "ckpt", ckpt_spec=f"{label}={ck_p.as_posix()}")
        sub = _read_json(aj)["subjects"][0]
        splits = sub["ood_splits_summary"]
        ood25 = float(splits["OOD25"]["wr_pct"])
        ood9 = float(splits["OOD9"]["wr_pct"])
        bp_dfa = float(sub["suites"]["dfa_ref"]["per_map"]["battle_park"]["wr_pct"])
        passes_mm = (ood25 >= 94.0) and (ood9 >= 88.0) and (bp_dfa >= 90.0)
        mm_eval_table[label] = {
            "label": label,
            "ckpt": ck_p.as_posix(),
            "ood25_wr_pct": ood25,
            "ood9_wr_pct": ood9,
            "battle_park_dfa_ref_wr_pct": bp_dfa,
            "passes_multimap_gate": passes_mm,
        }
        _log(
            f"[Multi-Map Candidate] {label:16s}: OOD25={ood25:.2f}%, OOD9={ood9:.2f}%, "
            f"battle_park_DfaRef={bp_dfa:.2f}%, passes_gate={passes_mm}"
        )

    incumbent = mm_eval_table["r15_s1_gen"]
    inc_ood25 = float(incumbent["ood25_wr_pct"])
    passing_gen7 = [
        rec for lbl, rec in mm_eval_table.items()
        if lbl != "r15_s1_gen" and rec["passes_multimap_gate"] and float(rec["ood25_wr_pct"]) >= inc_ood25
    ]
    if passing_gen7:
        selected_mm = max(
            passing_gen7,
            key=lambda r: (float(r["ood25_wr_pct"]), float(r["ood9_wr_pct"]), float(r["battle_park_dfa_ref_wr_pct"])),
        )
        mm_selection_reason = (
            f"Selected Gen-7 main {selected_mm['label']} (OOD25={selected_mm['ood25_wr_pct']:.2f}% >= "
            f"incumbent r15_s1_gen {inc_ood25:.2f}%, OOD9={selected_mm['ood9_wr_pct']:.2f}%, "
            f"bp_DfaRef={selected_mm['battle_park_dfa_ref_wr_pct']:.2f}%)"
        )
    else:
        selected_mm = incumbent
        mm_selection_reason = (
            f"Incumbent protection triggered: retained r15_s1_gen (OOD25={inc_ood25:.2f}%, "
            f"OOD9={incumbent['ood9_wr_pct']:.2f}%, bp_DfaRef={incumbent['battle_park_dfa_ref_wr_pct']:.2f}%) "
            f"because no Gen-7 main passed all gates with OOD25 >= incumbent"
        )
    _log(f"[Multi-Map Default Route] {mm_selection_reason}")

    bundle_multimap = LOG_ROOT / "deploy_bundle_multimap.json"
    deploy_router = LOG_ROOT / "deploy_router.json"
    _run_cmd(
        [
            PY_EXE, "scripts/export_deploy_bundle.py",
            "--single-ckpt", str(selected_mm["ckpt"]),
            "--member-name", str(selected_mm["label"]),
            "--out", str(bundle_multimap),
            "--map-slug", "battle_park",
            "--verify-load-cpu",
        ],
        desc=f"Export & verify-load-cpu deploy_bundle_multimap.json ({selected_mm['label']})",
    )
    _run_cmd(
        [
            PY_EXE, "scripts/export_deploy_bundle.py",
            "--export-router",
            "--offside-bundle", str(bundle_offside),
            "--multimap-bundle", str(bundle_multimap),
            "--out", str(deploy_router),
            "--verify-load-cpu",
        ],
        desc="Export & verify-load-cpu deploy_router.json (v5_deploy_router_v1)",
    )

    summary = {
        "updated_utc": _utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "exploiters": exploiters_report,
        "exp_h2h_self_vs_cross": {
            "wdl": f"{exp_h2h_cell['w']}-{exp_h2h_cell['d']}-{exp_h2h_cell['l']}",
            "wr_pct": round(100.0 * float(M_20[18, 19]), 3),
            "ci95": [round(100.0 * float(exp_h2h_cell["ci_lo"]), 3), round(100.0 * float(exp_h2h_cell["ci_hi"]), 3)],
            "seat_skew_pp": exp_h2h_cell.get("seat_skew_pp"),
        },
        "end_population": end_pop,
        "deploy_minimax_end": _summarize_dm(dm_end_exact),
        "deploy_minimax_end_basin_floored": _summarize_dm(dm_end_floored),
        "multimap_route_candidates": mm_eval_table,
        "multimap_route_selected": selected_mm,
        "multimap_route_reason": mm_selection_reason,
        "deploy_bundle_offside": bundle_offside.as_posix(),
        "deploy_bundle_multimap": bundle_multimap.as_posix(),
        "deploy_router": deploy_router.as_posix(),
    }
    _write_json_atomic(LOG_ROOT / "stage3_summary.json", summary)
    _mark_done(
        "stage3_eval_end",
        {
            "elapsed_s": summary["elapsed_s"],
            "end_minimax_wr_pct": summary["deploy_minimax_end"]["minimax_attacker_wr_pct"],
            "end_basin_floored_wr_pct": summary["deploy_minimax_end_basin_floored"]["minimax_attacker_wr_pct"],
            "multimap_selected": selected_mm["label"],
        },
    )
    _log(f"=== STAGE 3 COMPLETE ({summary['elapsed_s']:.1f}s) ===")
    return summary


# =============================================================================
# Stage 4 — Full 6-Dim + OOD25 + Mirror-Balanced Forks + True Game-Sampled
#           Unified Ensemble Audits + 20g Forensics
# =============================================================================

def run_stage4() -> Dict[str, Any]:
    _log("=== STAGE 4: Full 6-Dim + OOD25 + Exact Mirror-Balanced Forks + Unified Ensemble Audit + 20g Forensics ===")
    t0 = time.perf_counter()
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    FORENSICS_DIR.mkdir(parents=True, exist_ok=True)
    s2 = _read_json(LOG_ROOT / "stage2_summary.json")

    jobs: List[Dict[str, Any]] = [
        {"tag": "r16_s1_gen", "mode": "ckpt", "spec": f"r16_s1_gen={(END_LEAGUE_DIR / 'r16_s1_gen.pt').as_posix()}"},
        {"tag": "r16_s2_moab", "mode": "ckpt", "spec": f"r16_s2_moab={(END_LEAGUE_DIR / 'r16_s2_moab.pt').as_posix()}"},
        {"tag": "r16_s3_tempo", "mode": "ckpt", "spec": f"r16_s3_tempo={(END_LEAGUE_DIR / 'r16_s3_tempo.pt').as_posix()}"},
        {"tag": "r16_s4_early", "mode": "ckpt", "spec": f"r16_s4_early={(END_LEAGUE_DIR / 'r16_s4_early.pt').as_posix()}"},
        {"tag": "r16_s5_counter_a", "mode": "ckpt", "spec": f"r16_s5_counter_a={(END_LEAGUE_DIR / 'r16_s5_counter_a.pt').as_posix()}"},
        {"tag": "r16_s6_counter_b", "mode": "ckpt", "spec": f"r16_s6_counter_b={(END_LEAGUE_DIR / 'r16_s6_counter_b.pt').as_posix()}"},
        {"tag": "exp_r16_self", "mode": "ckpt", "spec": f"exp_r16_self={(END_LEAGUE_DIR / 'exp_r16_self.pt').as_posix()}"},
        {"tag": "exp_r16_cross", "mode": "ckpt", "spec": f"exp_r16_cross={(END_LEAGUE_DIR / 'exp_r16_cross.pt').as_posix()}"},
        {"tag": "r15_s1_gen_rebaseline", "mode": "ckpt", "spec": f"r15_s1_gen={(END_LEAGUE_DIR / 'r15_s1_gen.pt').as_posix()}"},
        {
            "tag": "post_wave_b_deploy_minimax",
            "mode": "ensemble",
            "json": str(LOG_ROOT / "payoff_post_main_deploy_minimax.json"),
            "label": "post_wave_b_deploy_minimax",
        },
        {
            "tag": "end_deploy_minimax",
            "mode": "ensemble",
            "json": str(LOG_ROOT / "payoff_end_deploy_minimax.json"),
            "label": "end_deploy_minimax",
        },
    ]

    audit_index: Dict[str, str] = {}
    for j in jobs:
        out_j = _run_full_audit_job(
            j["tag"],
            j["mode"],
            ckpt_spec=j.get("spec", ""),
            ensemble_json=j.get("json", ""),
            ensemble_label=j.get("label", ""),
        )
        audit_index[j["tag"]] = out_j.as_posix()

    # 20g Forensics (resumable per matchup)
    pm_w = s2["deploy_minimax_post_main"]["weights_by_name"]
    top_def = max(pm_w.items(), key=lambda kv: (float(kv[1]), kv[0]))[0]
    forensics_specs = [
        {
            "tag": "r16_s1_gen_bloon_circles_vs_Grandmaster",
            "ckpt_a": END_LEAGUE_DIR / "r16_s1_gen.pt",
            "bot_mode": "Grandmaster",
            "map_path": BLOON_CIRCLES_MAP,
            "mirrored": False,
        },
        {
            "tag": "r16_s2_moab_vs_r12_s1",
            "ckpt_a": END_LEAGUE_DIR / "r16_s2_moab.pt",
            "ckpt_b": END_LEAGUE_DIR / "r12_s1.pt",
            "map_path": OFFSIDE_MAP,
            "mirrored": True,
        },
        {
            "tag": f"exp_r16_self_vs_{top_def}",
            "ckpt_a": END_LEAGUE_DIR / "exp_r16_self.pt",
            "ckpt_b": END_LEAGUE_DIR / f"{top_def}.pt",
            "map_path": OFFSIDE_MAP,
            "mirrored": True,
        },
        {
            "tag": f"exp_r16_cross_vs_{top_def}",
            "ckpt_a": END_LEAGUE_DIR / "exp_r16_cross.pt",
            "ckpt_b": END_LEAGUE_DIR / f"{top_def}.pt",
            "map_path": OFFSIDE_MAP,
            "mirrored": True,
        },
    ]

    forensics_out: Dict[str, Any] = {}
    for fs in forensics_specs:
        ftag = fs["tag"]
        f_done = f"stage4_forensic_{ftag}"
        f_json = FORENSICS_DIR / f"forensic_{ftag}_20g.json"
        f_md = FORENSICS_DIR / f"forensic_{ftag}_20g.md"
        if _is_done(f_done) and f_json.is_file():
            _log(f"[Stage 4] Forensics {ftag} already completed; skipping.")
        else:
            cmd = [
                PY_EXE, "scripts/forensics_matchup.py",
                "--ckpt-a", str(fs["ckpt_a"]),
                "--map-path", str(fs["map_path"]),
                "--games", "20",
                "--device", "cuda",
                "--out-json", str(f_json),
                "--out-md", str(f_md),
            ]
            if "bot_mode" in fs:
                cmd.extend(["--bot-mode", str(fs["bot_mode"])])
            else:
                cmd.extend(["--ckpt-b", str(fs["ckpt_b"])])
            if fs.get("mirrored", False):
                cmd.append("--mirrored")
            _run_cmd(cmd, desc=f"Forensics 20g: {ftag}")
            _mark_done(f_done, {"out_json": f_json.as_posix(), "out_md": f_md.as_posix()})

        f_data = _read_json(f_json)
        forensics_out[ftag] = {
            "out_json": f_json.as_posix(),
            "out_md": f_md.as_posix(),
            "summary": f_data.get("summary", f_data.get("aggregate", {})),
        }

    summary = {
        "updated_utc": _utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "audits": audit_index,
        "forensics_20g": forensics_out,
    }
    _write_json_atomic(LOG_ROOT / "stage4_summary.json", summary)
    _mark_done("stage4_complete", {"elapsed_s": summary["elapsed_s"], "num_audits": len(audit_index)})
    _log(f"=== STAGE 4 COMPLETE ({summary['elapsed_s']:.1f}s) ===")
    return summary


# =============================================================================
# CLI Entrypoint
# =============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="R16 (Gen 7) 2-Round Mini-PSRO Unified QRE-PSRO GPU Campaign")
    ap.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=("all", "0", "1", "1.5", "2", "3", "4"),
        help="Stage to run (default: all).",
    )
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    st = args.stage
    if st in ("all", "0"):
        run_stage0()
    if st in ("all", "1"):
        run_stage1_wave_a()
    if st in ("all", "1.5"):
        run_stage1_5()
    if st in ("all", "2"):
        run_stage2_wave_b()
    if st in ("all", "3"):
        run_stage3()
    if st in ("all", "4"):
        run_stage4()

    _log(f"[R16 CAMPAIGN EXIT] stage={st} total_wall={time.perf_counter() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
