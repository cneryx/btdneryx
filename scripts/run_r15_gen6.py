"""
R15 (Gen 6) Unified 4-Main Orthogonal QRE-PSRO GPU Campaign Orchestrator (`scripts/run_r15_gen6.py`).

Fully resumable via per-stage `.done_*.json` markers under `logs/r15_gen6/`.
Implements Stages 0-4 end-to-end:
  - Stage 0: Fresh 85.2M diagnostic exploiter `exp_r14_end_diag` vs R14 End `deploy_minimax`
             (63.56%); lossless pruned K=10 seed pool (smart admission of `exp_r14_end_diag`
             if >68.0% WR & healthy=True, else keep `exp_r13_cross`); 0-redundant H2H cache
             import from R14; fresh 400g Stage-0A DfaReferenceBot evals for all K=10 seeds;
             Dual-LP + QRE blended `train_meta_pre_main.json` (`dual_weight=0.60, qre_tau=0.12,
             min_floor=0.01`).
  - Stage 1: 4 Unified `D_map=48` Gen-6 mains (`r15_s1_gen`, `r15_s2_jugg`, `r15_s3_tempo`,
             `r15_s4_early`) with `--sim2real --no-dual-selfplay --shaping 0.0`, V4 sparring
             on ALL 4 mains, and broad zero-leakage M=32 map pools (`POOL_GEN_24`, `POOL_SPEC_16`).
  - Stage 2: Upgraded mandatory vetting on ALL 4 mains (Offside 2000g 10-Bot >=95% / min>=80%,
             400g Stage-0A DfaRef >=75%, 400g mirrored baked_W >=99%, OOD9 >=80%, 3-HO V4
             mean >=75% & min >=65%) + 150u mode=27 unification auto-polish safety valve;
             46 new mirrored 400g H2H pairs (`pair_scores`, `seat_skew_pp`); exact LP +
             basin-floored (`min_basin_weight=0.10, max_penalty_pp=2.0`) Post-Main
             `deploy_minimax` + `deploy_bundle_post_main.json` (`--verify-load-cpu`);
             20g mirrored Offside forensics (`r15_s1_gen` vs `exp_r14_cross` & `r14_s4_early`,
             `r15_s2_jugg` vs `r12_s1`).
  - Stage 3: Dual-basin fresh 85.2M (650u) strict `--mode 0` Offside exploiters (`exp_r15_self`,
             `exp_r15_cross`) vs active Post-Main deploy mixture; 29 new mirrored 400g H2H pairs
             + 400g Stage-0A DfaRef; paired-by-seed 95% bootstrap CIs, `check_exploiter_hygiene`;
             Post-Admission End `deploy_minimax` (exact LP + basin-floored check); verified CPU
             exports of `deploy_bundle_offside.json`, `deploy_bundle_multimap.json`, and
             `deploy_router.json` (`v5_deploy_router_v1`).
  - Stage 4: Full 6-dimension + zero-leakage `OOD25` + exact mirror-balanced forks audit
             (`eval_r14_multimap_suite.py --suites all,ood_ext`) on all 4 Gen-6 mains, both
             Stage-3 exploiters, `exp_r14_end_diag` (if admitted), paired `r14_s1_gen`
             re-baseline, and true game-by-game sampled `Post-Main` & `End` deploy ensembles.

Usage:
  .venv/Scripts/python.exe scripts/run_r15_gen6.py --stage all
  .venv/Scripts/python.exe scripts/run_r15_gen6.py --stage 0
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
    solve_blended_train_meta,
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
FORK_ARCHIVE_TRAIN = "data/fork_archives/offside_v2026_4_r16_28_train.btdbarch"
V4_SPARRING_DIR = "checkpoints_v5_nash_psro_r8/v4_sparring_pool"

R14_PAYOFF_CACHE = Path("logs/r14_gen5/payoff_cache.json")
R14_END_PAYOFF_JSON = Path("logs/r14_gen5/payoff_end_deploy_minimax.json")
R14_END_LEAGUE_DIR = Path("checkpoints_r14_gen5/end_league")

CKPT_ROOT = Path("checkpoints_r15_gen6")
SEED_POOL_DIR = CKPT_ROOT / "seed_pool"
POST_MAIN_LEAGUE_DIR = CKPT_ROOT / "post_main_league"
END_LEAGUE_DIR = CKPT_ROOT / "end_league"

LOG_ROOT = Path("logs/r15_gen6")
PAIR_EVAL_DIR = LOG_ROOT / "pair_evals"
VETTING_DIR = LOG_ROOT / "vetting"
EXP_EVAL_DIR = LOG_ROOT / "exp_evals"
AUDIT_DIR = LOG_ROOT / "audit"
PAYOFF_CACHE_PATH = LOG_ROOT / "payoff_cache.json"

H2H_GAMES = 400
H2H_SEED_START = 110001
H2H_SEED_END = 110200  # exact R13/R14 cache key for 0 redundant evals on imported pairs
H2H_BATCH_SIZE = 256
H2H_FRAME_SKIP = 6
H2H_MAX_TICKS = 20000

STAGE0_DIAG_ADMIT_WR_PCT = 68.0
STAGE0_DUAL_WEIGHT = 0.60
STAGE0_QRE_TAU = 0.12
STAGE0_MIN_FLOOR = 0.01

BASIN_FLOOR_MIN_WEIGHT = 0.10
BASIN_FLOOR_MAX_PENALTY_PP = 2.0

# Core 9 lossless-pruned seeds from R14 End (pruned 6 dominated policies with 0.0000pp LP loss)
CORE_9_SEEDS: List[Dict[str, Any]] = [
    {"name": "r14_s1_gen", "role": "main", "tier": "r14_main", "basin": "gen", "source": "checkpoints_r14_gen5/end_league/r14_s1_gen.pt"},
    {"name": "r14_s2_jugg", "role": "main", "tier": "r14_main", "basin": "jugg", "source": "checkpoints_r14_gen5/end_league/r14_s2_jugg.pt"},
    {"name": "r14_s3_tempo", "role": "main", "tier": "r14_main", "basin": "tempo", "source": "checkpoints_r14_gen5/end_league/r14_s3_tempo.pt"},
    {"name": "r14_s4_early", "role": "main", "tier": "r14_main", "basin": "early", "source": "checkpoints_r14_gen5/end_league/r14_s4_early.pt"},
    {"name": "r13_s1_gen", "role": "main", "tier": "r13_main", "basin": "gen", "source": "checkpoints_r14_gen5/end_league/r13_s1_gen.pt"},
    {"name": "r11_g2_s2", "role": "main", "tier": "backup_main", "basin": "r11g2s2", "source": "checkpoints_r14_gen5/end_league/r11_g2_s2.pt"},
    {"name": "r12_s1", "role": "main", "tier": "vetted_main", "basin": "r12s1", "source": "checkpoints_r14_gen5/end_league/r12_s1.pt"},
    {"name": "exp_r14_self", "role": "exploiter", "tier": "r14_exploiter", "basin": "tempo", "source": "checkpoints_r14_gen5/end_league/exp_r14_self.pt"},
    {"name": "exp_r14_cross", "role": "exploiter", "tier": "r14_exploiter", "basin": "jugg", "source": "checkpoints_r14_gen5/end_league/exp_r14_cross.pt"},
]

FALLBACK_10TH_SEED: Dict[str, Any] = {
    "name": "exp_r13_cross",
    "role": "exploiter",
    "tier": "r13_exploiter",
    "basin": "jugg",
    "source": "checkpoints_r14_gen5/end_league/exp_r13_cross.pt",
}

# Zero-leakage M=32 map pools (verified against OOD25 via assert_zero_leakage)
POOL_GEN_24: Tuple[str, ...] = (
    "vortex", "marsh", "mondrian", "roadblock", "concrete_alley", "water_hazard",
    "lily_pads", "dreadbloon", "inlets", "in_ruins", "area_52", "a_game",
    "riverside", "sprinkler", "ghostly_coast", "circuit_board", "moon_landing",
    "hot_tub", "blastapopoulos", "patch", "frozen_river", "shallow_river",
    "pinball_wizard", "baggage_claim",
)
POOL_SPEC_16: Tuple[str, ...] = (
    "vortex", "marsh", "mondrian", "concrete_alley", "water_hazard", "dreadbloon",
    "inlets", "in_ruins", "a_game", "sprinkler", "ghostly_coast", "moon_landing",
    "hot_tub", "blastapopoulos", "patch", "frozen_river",
)
POOL_POLISH_20: Tuple[str, ...] = POOL_GEN_24[:20]

# Stage-1 4 Unified Gen-6 Mains (ALL D_map=48, ALL with V4 sparring, ALL broad M=32 pools)
GEN6_MAINS: List[Dict[str, Any]] = [
    {
        "name": "r15_s1_gen",
        "basin": "gen",
        "seed": 1901,
        "init_seed_name": "r14_s1_gen",
        "mode": 27,
        "updates": 1200,
        "lr": "1.8e-4",
        "lr_end": "2.0e-5",
        "fork_prob": 0.18,
        "league_frac": 0.80,
        "v4_frac": 0.10,
        "v4_dir": V4_SPARRING_DIR,
        "offside_copies": 8,
        "peer_slugs": POOL_GEN_24,
    },
    {
        "name": "r15_s2_jugg",
        "basin": "jugg",
        "seed": 1902,
        "init_seed_name": "r14_s2_jugg",
        "mode": 28,
        "updates": 1200,
        "lr": "1.8e-4",
        "lr_end": "2.0e-5",
        "fork_prob": 0.10,
        "league_frac": 0.88,
        "v4_frac": 0.06,
        "v4_dir": V4_SPARRING_DIR,
        "offside_copies": 16,
        "peer_slugs": POOL_SPEC_16,
    },
    {
        "name": "r15_s3_tempo",
        "basin": "tempo",
        "seed": 1903,
        "init_seed_name": "exp_r14_self",
        "mode": 28,
        "updates": 1200,
        "lr": "2.0e-4",
        "lr_end": "2.5e-5",
        "fork_prob": 0.10,
        "league_frac": 0.88,
        "v4_frac": 0.06,
        "v4_dir": V4_SPARRING_DIR,
        "offside_copies": 16,
        "peer_slugs": POOL_SPEC_16,
    },
    {
        "name": "r15_s4_early",
        "basin": "early",
        "seed": 1904,
        "init_seed_name": "r14_s4_early",
        "mode": 27,
        "updates": 1100,
        "lr": "2.0e-4",
        "lr_end": "2.5e-5",
        "fork_prob": 0.08,
        "league_frac": 0.84,
        "v4_frac": 0.08,
        "v4_dir": V4_SPARRING_DIR,
        "offside_copies": 16,
        "peer_slugs": POOL_SPEC_16,
    },
]

BASIN_MAP: Dict[str, str] = {
    "r15_s1_gen": "gen",
    "r14_s1_gen": "gen",
    "r13_s1_gen": "gen",
    "r15_s2_jugg": "jugg",
    "r14_s2_jugg": "jugg",
    "r15_s3_tempo": "tempo",
    "r14_s3_tempo": "tempo",
    "r15_s4_early": "early",
    "r14_s4_early": "early",
    "r11_g2_s2": "r11g2s2",
    "r12_s1": "r12s1",
    "exp_r14_self": "tempo",
    "exp_r14_cross": "jugg",
    "exp_r13_cross": "jugg",
    "exp_r14_end_diag": "diag",
}

# Exact 4 orthogonal Gen-6 (+ R14 parent) basin groups for solve_basin_floored_deploy_minimax
FOUR_BASIN_MEMBERS: Dict[str, Tuple[str, ...]] = {
    "gen": ("r15_s1_gen", "r14_s1_gen"),
    "jugg": ("r15_s2_jugg", "r14_s2_jugg"),
    "tempo": ("r15_s3_tempo", "r14_s3_tempo"),
    "early": ("r15_s4_early", "r14_s4_early"),
}


# =============================================================================
# Helpers
# =============================================================================

def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    line = f"[{_utc_now()}][R15-Gen6] {msg}"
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
    # Distinct SHA namespace for R15 Stage-0A DfaReferenceBot (R20-R26 farm/GZ/BFB fix)
    return f"rust_bot:dfa_ref_r15_stage0a:{sim_hash}"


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


def _eval_h2h_missing_pairs_gpu(
    population: Sequence[Mapping[str, Any]],
    cache: PayoffMatrixCache,
    sim_hash: str,
    *,
    tag_prefix: str,
    seed_base: int = 150000,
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
    seed: int = 150500,
) -> Dict[str, Dict[str, Any]]:
    """Runs `scripts/eval_v5_scoreboard.py --dfa-ref-only` and returns `{name: dfa_bot_dict}`."""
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
        desc=f"Stage-0A DfaRef ({games}g) for {len(members)} ckpts",
    )
    data = _read_json(out_json)
    out: Dict[str, Dict[str, Any]] = {}
    for mem, ck_rec in zip(members, data["checkpoints"]):
        bot_d = ck_rec["bots"]["DfaReferenceBot"]
        out[str(mem["name"])] = bot_d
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


def _import_r14_pairs(
    entries: Sequence[Mapping[str, Any]],
    r14_cache: PayoffMatrixCache,
    r15_cache: PayoffMatrixCache,
    sim_hash: str,
) -> int:
    """Imports every available neural pair from R14's payoff_cache.json into R15's cache."""
    shas = [str(e["sha256"]) for e in entries]
    imported = 0
    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            sha_i, sha_j = shas[i], shas[j]
            if r15_cache.has(sha_i, sha_j, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END):
                continue
            rec_ij = r14_cache.get(sha_i, sha_j, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            rec_ji = r14_cache.get(sha_j, sha_i, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            if rec_ij is not None and rec_ji is not None:
                r15_cache.put_symmetric_pair(
                    sha_i, sha_j, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END,
                    rec_ij, rec_ji, auto_save=False
                )
                imported += 1
    r15_cache.save()
    return imported


def _build_four_basin_groups(population: Sequence[Mapping[str, Any]]) -> Dict[str, List[int]]:
    """Builds `{basin_name: [global_idx, ...]}` for the 4 orthogonal Gen-6 (+ R14 parent) basins."""
    name_to_idx = {str(e["name"]): i for i, e in enumerate(population)}
    groups: Dict[str, List[int]] = {}
    for b_name, member_names in FOUR_BASIN_MEMBERS.items():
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


# =============================================================================
# Stage 0 — R14 End Diagnostic Exploiter + Lossless K=10 Seed Pool + dw=0.60 train_meta
# =============================================================================

def run_stage0() -> Dict[str, Any]:
    if _is_done("stage0_setup"):
        _log("[Stage 0] Already completed (.done_stage0_setup.json found); loading.")
        return _read_json(_done_path("stage0_setup"))

    _log("=== STAGE 0: R14 End Diagnostic Exploiter + Lossless K=10 Seed Pool + dw=0.60 Blended train_meta ===")
    t0 = time.perf_counter()
    sim_hash = _get_offside_sim_hash()
    dfa_sha = _dfa_ref_sha(sim_hash)
    SEED_POOL_DIR.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)

    r14_cache = PayoffMatrixCache(R14_PAYOFF_CACHE)
    r15_cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)

    # 1. Stage-0 Diagnostic Exploiter (`exp_r14_end_diag`, 650u = 85.2M vs R14 End deploy_minimax)
    diag_name = "exp_r14_end_diag"
    diag_dir = CKPT_ROOT / diag_name
    diag_latest = diag_dir / "latest.pt"
    diag_log = LOG_ROOT / f"{diag_name}.log"
    diag_done_tag = "stage0_exp_r14_end_diag"

    if _is_done(diag_done_tag) and diag_latest.is_file():
        _log(f"[Stage 0] {diag_name} already trained (.done_{diag_done_tag}.json); skipping training.")
        diag_train_info = _read_json(_done_path(diag_done_tag))
    else:
        t_tr = time.perf_counter()
        _run_cmd(
            [
                PY_EXE, "rl/train_v5.py",
                "--data-dir", DATA_DIR,
                "--map-paths", OFFSIDE_MAP,
                "--spatial-arch", "oracle_ptr",
                "--map-summary-dim", "48",
                "--save-dir", str(diag_dir),
                "--league-dir", str(R14_END_LEAGUE_DIR),
                "--log-jsonl", str(diag_dir / "train_metrics.jsonl"),
                "--log-file", str(diag_log),
                "--run-name", diag_name,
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
                "--payoff-json", str(R14_END_PAYOFF_JSON),
                "--league-frac", "1.0",
                "--pfsp-switch-every", "5",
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
                "--seed", "1900",
                "--allow-hash-mismatch",
                "--init-ckpt", "checkpoints_r14_gen5/r14_s3_tempo/latest.pt",
                "--disable-reserve",
                "--enable-multi-wait",
                "--rollout-cap-mult", "4.0",
            ],
            desc="Train Stage-0 diagnostic 85.2M exploiter exp_r14_end_diag vs R14 End deploy_minimax",
        )
        tr_dt = round(time.perf_counter() - t_tr, 1)
        log_txt = diag_log.read_text(encoding="utf-8", errors="replace")
        pfsp_lines = [ln.strip() for ln in log_txt.splitlines() if "[V5-PFSP]" in ln]
        hyg = check_exploiter_hygiene(diag_log, skip_warmup_updates=15)
        diag_train_info = {
            "name": diag_name,
            "seed": 1900,
            "init_from": "r14_s3_tempo",
            "train_elapsed_s": tr_dt,
            "latest_pt": diag_latest.as_posix(),
            "sha256": sha256_file(diag_latest),
            "pfsp_lines": pfsp_lines,
            "hygiene": hyg,
        }
        _mark_done(diag_done_tag, diag_train_info)
        _log(
            f"[Stage 0 DIAG DONE] {diag_name}: wall={tr_dt:.1f}s, healthy={hyg['healthy']}, "
            f"u100={hyg['u100_wr_pct']}%, peak={hyg['peak_wr_pct']}%@U{hyg['peak_wr_upd']}, "
            f"upd90={hyg['upd_to_90_pct']}, final={hyg['final_wr_pct']}%"
        )

    # 2. Prepare Core 9 entries & import all 36/36 Core-9 pairs from R14 cache (0 redundant evals!)
    core9_entries: List[Dict[str, Any]] = []
    for spec in CORE_9_SEEDS:
        src = Path(spec["source"])
        if not src.is_file():
            raise FileNotFoundError(f"Missing core seed checkpoint: {src}")
        dst = SEED_POOL_DIR / f"{spec['name']}.pt"
        digest = _copy_if_changed(src, dst)
        core9_entries.append(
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

    imported_core = _import_r14_pairs(core9_entries, r14_cache, r15_cache, sim_hash)
    core9_shas = [e["sha256"] for e in core9_entries]
    missing_core = r15_cache.missing_pairs(core9_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if missing_core:
        raise RuntimeError(f"Expected 0 missing Core-9 pairs after R14 import, got {len(missing_core)}")
    _log(f"[Stage 0] Imported {imported_core} Core-9 pairs from R14 cache (36/36 complete, 0 redundant evals).")

    # 3. Evaluate exp_r14_end_diag against the 9 core seeds (9 pairs, 400g mirrored) + Stage-0A DfaRef (400g)
    diag_entry: Dict[str, Any] = {
        "name": diag_name,
        "role": "exploiter",
        "tier": "stage0_diag_exploiter",
        "basin": "diag",
        "source": diag_latest.as_posix(),
        "path": diag_latest.as_posix(),
        "league_path": diag_latest.as_posix(),
        "sha256": sha256_file(diag_latest),
        "generation": 0,
        "is_fixed_bot": False,
        "eligible_for_deploy_minimax": False,
    }
    diag_eval_pop = core9_entries + [diag_entry]
    _eval_h2h_missing_pairs_gpu(diag_eval_pop, r15_cache, sim_hash, tag_prefix="stage0_diag", seed_base=150100)

    EXP_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    diag_dfa_map = _eval_dfa_ref_batch(
        [diag_entry],
        EXP_EVAL_DIR / "exp_r14_end_diag_dfa_ref_400g.json",
        EXP_EVAL_DIR / "exp_r14_end_diag_dfa_ref_400g.md",
        games=400,
        seed=150200,
    )
    diag_dfa_bd = diag_dfa_map[diag_name]
    _store_dfa_ref_in_cache(r15_cache, diag_entry["sha256"], dfa_sha, sim_hash, diag_dfa_bd)

    # Compute exact paired-by-seed bootstrap WR vs R14 End deploy_minimax
    r14_end_data = _read_json(R14_END_PAYOFF_JSON)
    r14_end_dm_weights_all: Dict[str, float] = r14_end_data["meta"]["deploy_minimax"]["weights"]
    core9_names = [e["name"] for e in core9_entries]
    r14_end_dm_weights_core9 = {nm: float(r14_end_dm_weights_all.get(nm, 0.0)) for nm in core9_names}
    active_w_sum = sum(r14_end_dm_weights_core9.values())
    assert abs(active_w_sum - 1.0) < 1e-5, f"Core-9 does not cover 100% of R14 End deploy_minimax support: sum={active_w_sum}"

    diag_shas = [e["sha256"] for e in diag_eval_pop]
    M_diag, _, _ = r15_cache.build_matrix(diag_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_diag = r15_cache.build_cells_map(diag_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    per_member_scores: Dict[str, float] = {}
    seed_scores_by_member: Dict[str, Sequence[float]] = {}
    member_wdl: Dict[str, Tuple[int, int, int]] = {}
    diag_per_opp: Dict[str, Any] = {}
    for j, opp_name in enumerate(core9_names):
        cell = cells_diag[(9, j)]
        per_member_scores[opp_name] = float(M_diag[9, j])
        member_wdl[opp_name] = (int(cell["w"]), int(cell["d"]), int(cell["l"]))
        if cell.get("seed_scores") is not None and len(cell["seed_scores"]) > 0:
            seed_scores_by_member[opp_name] = cell["seed_scores"]
        diag_per_opp[opp_name] = {
            "wdl": f"{cell['w']}-{cell['d']}-{cell['l']}",
            "wr_pct": round(100.0 * float(M_diag[9, j]), 3),
            "ci95": [round(100.0 * float(cell["ci_lo"]), 3), round(100.0 * float(cell["ci_hi"]), 3)],
            "avg_round": round(float(cell["avg_r"]), 2),
            "seat_skew_pp": cell.get("seat_skew_pp"),
            "r14_end_dm_weight": round(float(r14_end_dm_weights_core9[opp_name]), 6),
        }

    diag_mix = evaluate_exploiter_vs_nash_mixture(
        per_member_scores,
        r14_end_dm_weights_core9,
        seed_scores_by_member=seed_scores_by_member,
        member_wdl=member_wdl,
        n_boot=5000,
        seed=150299,
    )
    diag_hyg = check_exploiter_hygiene(diag_log, skip_warmup_updates=15)
    diag_wr_pct = float(diag_mix["mixture_wr_pct"])
    admit_diag = (diag_wr_pct > STAGE0_DIAG_ADMIT_WR_PCT) and bool(diag_hyg["healthy"])

    _log(
        f"[Stage 0 DIAG EVAL] exp_r14_end_diag vs R14 End deploy_minimax: "
        f"{diag_wr_pct:.2f}% (paired 95% CI [{diag_mix['ci_lo_pct']:.2f}%, {diag_mix['ci_hi_pct']:.2f}%]) | "
        f"healthy={diag_hyg['healthy']} | Stage-0A DfaRef={diag_dfa_bd['wr_pct']:.2f}% | "
        f"ADMIT (>68.0% & healthy)={admit_diag}"
    )

    # 4. Smart Admission Rule -> exact K=10 seed pool
    seed_entries = list(core9_entries)
    if admit_diag:
        dst_diag = SEED_POOL_DIR / f"{diag_name}.pt"
        digest_diag = _copy_if_changed(diag_latest, dst_diag)
        seed_10 = dict(diag_entry)
        seed_10["path"] = dst_diag.as_posix()
        seed_10["league_path"] = dst_diag.as_posix()
        seed_10["sha256"] = digest_diag
        seed_entries.append(seed_10)
        # Ensure fallback exp_r13_cross is NOT left over in seed_pool/ from any earlier run
        stale_fb = SEED_POOL_DIR / f"{FALLBACK_10TH_SEED['name']}.pt"
        if stale_fb.exists():
            stale_fb.unlink()
        _log("[Stage 0 ADMISSION] Admitted exp_r14_end_diag as 10th seed (replacing exp_r13_cross).")
    else:
        src_fb = Path(FALLBACK_10TH_SEED["source"])
        dst_fb = SEED_POOL_DIR / f"{FALLBACK_10TH_SEED['name']}.pt"
        digest_fb = _copy_if_changed(src_fb, dst_fb)
        seed_entries.append(
            {
                "name": FALLBACK_10TH_SEED["name"],
                "role": FALLBACK_10TH_SEED["role"],
                "tier": FALLBACK_10TH_SEED["tier"],
                "basin": FALLBACK_10TH_SEED["basin"],
                "source": FALLBACK_10TH_SEED["source"],
                "path": dst_fb.as_posix(),
                "league_path": dst_fb.as_posix(),
                "sha256": digest_fb,
                "generation": 0,
                "is_fixed_bot": False,
                "eligible_for_deploy_minimax": False,
            }
        )
        stale_diag = SEED_POOL_DIR / f"{diag_name}.pt"
        if stale_diag.exists():
            stale_diag.unlink()
        imported_fb = _import_r14_pairs(seed_entries, r14_cache, r15_cache, sim_hash)
        _log(f"[Stage 0 ADMISSION] Kept exp_r13_cross as 10th seed (imported {imported_fb} pairs from R14 cache).")

    assert len(seed_entries) == 10, f"Expected exact K=10 seed pool, got {len(seed_entries)}"
    seed_shas = [e["sha256"] for e in seed_entries]
    missing_10 = r15_cache.missing_pairs(seed_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if missing_10:
        raise RuntimeError(f"Expected 0 missing pairs in K=10 seed pool, got {len(missing_10)}")

    manifest = {
        "created_utc": _utc_now(),
        "sim_hash": sim_hash,
        "mask_version": V5_MASK_VERSION,
        "dfa_ref_sha": dfa_sha,
        "exp_r14_end_diag_admitted": admit_diag,
        "seeds": seed_entries,
    }
    _write_json_atomic(LOG_ROOT / "seed_manifest.json", manifest)

    # 5. Fresh 400g R15 Stage-0A DfaReferenceBot evals for all K=10 seeds
    dfa_json = LOG_ROOT / "pre_main_dfa_ref_10seeds.json"
    dfa_md = LOG_ROOT / "pre_main_dfa_ref_10seeds.md"
    dfa_results = _eval_dfa_ref_batch(seed_entries, dfa_json, dfa_md, games=400, seed=150300)
    for ent in seed_entries:
        bd = dfa_results[ent["name"]]
        _store_dfa_ref_in_cache(r15_cache, ent["sha256"], dfa_sha, sim_hash, bd)
        _log(
            f"[Stage 0 DfaRef-0A] {ent['name']:17s}: {bd['wins']}-{bd['draws']}-{bd['losses']} "
            f"({bd['wr_pct']:.2f}%, AvgR={bd['avg_round']:.2f}, R18+={bd['r18_pct']:.1f}%, R20+={bd['r20_pct']:.1f}%)"
        )

    # 6. Solve R15 Pre-Main Dual-LP Blended train_meta (dw=0.60, qre_tau=0.12, min_floor=0.01)
    M_neural, _, _ = r15_cache.build_matrix(seed_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    names_neural = [e["name"] for e in seed_entries]
    eligible_mask = [bool(e["eligible_for_deploy_minimax"]) for e in seed_entries]
    eligible_indices = [i for i, flg in enumerate(eligible_mask) if flg]

    dm_pre = solve_restricted_minimax_deploy(M_neural, eligible_indices=eligible_indices, names=names_neural)
    blended = solve_blended_train_meta(
        M_neural,
        names_neural,
        eligible_mask,
        dual_weight=STAGE0_DUAL_WEIGHT,
        qre_tau=STAGE0_QRE_TAU,
        min_floor=STAGE0_MIN_FLOOR,
    )
    w_map = blended["weights_by_name"]
    ranked = sorted(w_map.items(), key=lambda kv: -kv[1])
    _log(f"[Stage 0] Pre-Main K=10 deploy_minimax={100.0 * dm_pre['minimax_attacker_wr']:.2f}% (worst={dm_pre['worst_attacker_name']})")
    _log("[Stage 0] Pre-Main Dual q*: " + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in sorted(blended["q_star_by_name"].items(), key=lambda kv: -kv[1]) if v > 1e-4))
    _log("[Stage 0] Blended train_meta_pre_main (dw=0.60): " + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in ranked))

    cells_neural = r15_cache.build_cells_map(seed_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    paths_neural = {e["name"]: e["path"] for e in seed_entries}
    roles_neural = {e["name"]: e["role"] for e in seed_entries}

    export_v5_payoff_json(
        LOG_ROOT / "train_meta_pre_main.json",
        names_neural,
        blended["weights"],
        M_neural,
        meta={
            "phase": "r15_pre_main_blended_train_meta",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": blended["solver"],
            "dual_weight": STAGE0_DUAL_WEIGHT,
            "qre_tau": STAGE0_QRE_TAU,
            "min_floor": STAGE0_MIN_FLOOR,
            "exp_r14_end_diag_admitted": admit_diag,
            "paths": paths_neural,
            "roles": roles_neural,
            "cells": cells_neural,
            "q_star": {k: round(float(v), 6) for k, v in blended["q_star_by_name"].items()},
            "qre_tau012": blended["qre_result"].to_dict(names_neural),
            "dfa_ref_stage0a_400g": {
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

    # Export full 11-member (10 neural + Stage-0A dfa_ref) matrix for audit
    names_11 = names_neural + [DFA_REF_MEMBER_NAME]
    shas_11 = seed_shas + [dfa_sha]
    M_11, _, _ = r15_cache.build_matrix(shas_11, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    qre_11 = solve_qre_equilibrium(M_11, tau=STAGE0_QRE_TAU)
    cells_11 = r15_cache.build_cells_map(shas_11, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    export_v5_payoff_json(
        LOG_ROOT / "payoff_pre_main.json",
        names_11,
        qre_11.weights,
        M_11,
        meta={
            "phase": "r15_pre_main_11member_with_stage0a_dfaref",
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
        "exp_r14_end_diag": {
            "admitted": admit_diag,
            "admit_threshold_wr_pct": STAGE0_DIAG_ADMIT_WR_PCT,
            "train_elapsed_s": diag_train_info["train_elapsed_s"],
            "hygiene": diag_hyg,
            "mixture_eval_vs_r14_end_dm": diag_mix,
            "mixture_wr_pct": diag_wr_pct,
            "mixture_boot_ci95": [diag_mix["ci_lo_pct"], diag_mix["ci_hi_pct"]],
            "per_opponent_core9": diag_per_opp,
            "dfa_ref_stage0a_offside": {
                "wdl": f"{diag_dfa_bd['wins']}-{diag_dfa_bd['draws']}-{diag_dfa_bd['losses']}",
                "wr_pct": diag_dfa_bd["wr_pct"],
                "ci95": [diag_dfa_bd["ci_lo_pct"], diag_dfa_bd["ci_hi_pct"]],
                "avg_round": diag_dfa_bd["avg_round"],
                "r18_pct": diag_dfa_bd["r18_pct"],
                "r20_pct": diag_dfa_bd["r20_pct"],
            },
        },
        "seed_names": names_neural,
        "pre_main_deploy_minimax_wr_pct": round(100.0 * dm_pre["minimax_attacker_wr"], 4),
        "pre_main_worst_attacker": dm_pre["worst_attacker_name"],
        "blended_train_meta_weights": {k: round(float(v), 6) for k, v in w_map.items()},
        "q_star": {k: round(float(v), 6) for k, v in blended["q_star_by_name"].items()},
        "dfa_ref_stage0a": {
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
# Stage 1 — Train 4 Unified D_map=48 Gen-6 Mains
# =============================================================================

def _verify_main_train_log(log_path: Path, ckpt_path: Path, main_name: str, expected_top1: str) -> Dict[str, Any]:
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    pfsp_lines = [ln.strip() for ln in txt.splitlines() if "[V5-PFSP]" in ln]
    prov_lines = [ln.strip() for ln in txt.splitlines() if "[PROVENANCE]" in ln]
    upd_lines = [ln.strip() for ln in txt.splitlines() if re.search(r"\[U\s+\d+/\d+\]", ln)]

    startup_line = next((ln for ln in pfsp_lines if "Startup slots:" in ln), "")
    if not startup_line or f"slot0={expected_top1}" not in startup_line:
        raise AssertionError(
            f"{main_name}: unexpected PFSP startup slots (expected slot0={expected_top1}): {startup_line!r}"
        )

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"{main_name}: missing trained checkpoint {ckpt_path}")
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    msd = int(ck.get("map_summary_dim", 0))
    if msd != 48:
        raise AssertionError(f"{main_name}: checkpoint map_summary_dim={msd}, expected 48")
    upd = int(ck.get("update", -1))
    return {
        "map_summary_dim": msd,
        "update": upd,
        "sha256": sha256_file(ckpt_path),
        "provenance": prov_lines,
        "pfsp_lines": pfsp_lines,
        "last_update_line": upd_lines[-1] if upd_lines else "",
    }


def run_stage1() -> Dict[str, Any]:
    _log("=== STAGE 1: Training 4 Unified D_map=48 Gen-6 Mains (V4 Sparring + Broad Zero-Leakage M=32) ===")
    t0_all = time.perf_counter()
    s0 = _read_json(LOG_ROOT / "stage0_summary.json")
    ranked_meta = sorted(s0["blended_train_meta_weights"].items(), key=lambda kv: -kv[1])
    expected_top1 = ranked_meta[0][0]
    runs_summary: Dict[str, Any] = {}

    for spec in GEN6_MAINS:
        name = spec["name"]
        done_tag = f"stage1_{name}"
        save_dir = CKPT_ROOT / name
        latest_pt = save_dir / "latest.pt"
        log_file = LOG_ROOT / f"{name}.log"

        if _is_done(done_tag) and latest_pt.is_file():
            _log(f"[Stage 1] {name} already done (.done_{done_tag}.json); skipping.")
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
            "--ent-coef", "0.0030",
            "--ent-coef-end", "0.0006",
            "--sub-ent-mult", "0.05",
            "--lr", str(spec["lr"]),
            "--lr-end", str(spec["lr_end"]),
            "--critic-lr", "5e-4",
            "--actor-adam-eps", "1e-7",
            "--target-kl", "0.02",
            "--pfsp-mode", "nash",
            "--payoff-json", str(LOG_ROOT / "train_meta_pre_main.json"),
            "--league-dir", str(SEED_POOL_DIR),
            "--league-frac", str(spec["league_frac"]),
            "--pfsp-switch-every", "5",
            "--v4-league-dir", str(spec["v4_dir"]),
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
                f"Train Gen-6 Main {name} (mode={spec['mode']}, U={spec['updates']}, "
                f"v4={spec['v4_frac']}, maps={leak_audit['unique_maps']}, D_map=48)"
            ),
        )
        dt = round(time.perf_counter() - t0, 1)

        ver = _verify_main_train_log(log_file, latest_pt, name, expected_top1=expected_top1)
        info = {
            "name": name,
            "basin": spec["basin"],
            "seed": spec["seed"],
            "mode": spec["mode"],
            "updates": spec["updates"],
            "init_ckpt": init_ckpt,
            "v4_frac": spec["v4_frac"],
            "league_frac": spec["league_frac"],
            "fork_prob": spec["fork_prob"],
            "unique_maps": leak_audit["unique_maps"],
            "offside_slots": leak_audit["offside_slots"],
            "elapsed_s": dt,
            "latest_pt": latest_pt.as_posix(),
            **ver,
        }
        _mark_done(done_tag, info)
        runs_summary[name] = info
        _log(
            f"[Stage 1 VERIFIED] {name}: D_map={ver['map_summary_dim']}, U={ver['update']}, "
            f"wall={dt:.1f}s | {ver['pfsp_lines'][0] if ver['pfsp_lines'] else ''}"
        )

    out_sum = {
        "updated_utc": _utc_now(),
        "total_elapsed_s": round(time.perf_counter() - t0_all, 1),
        "runs": runs_summary,
    }
    _write_json_atomic(LOG_ROOT / "stage1_mains_summary.json", out_sum)
    _log(f"=== STAGE 1 COMPLETE ({out_sum['total_elapsed_s']:.1f}s) ===")
    return out_sum


# =============================================================================
# Stage 2 — Upgraded Vetting (+ Unification Auto-Polish), 46-Pair H2H,
#           Exact LP + Basin-Floored Post-Main deploy_minimax & Forensics
# =============================================================================

def _vet_single_main(name: str, ckpt_path: Path, suffix: str = "") -> Dict[str, Any]:
    """
    Runs ALL 5 R15 mandatory vetting gates:
      1. Offside 2,000g 10-Bot Gauntlet: macro >= 95.0% & min bot >= 80.0%
      2. Offside 400g Stage-0A DfaRef: >= 75.0%
      3. Offside 400g mirrored baked_W: >= 99.0% (evaluated inside v4_heldout suite)
      4. OOD9 (900g): >= 80.0%
      5. 3-HO V4 (400g mirr. each): mean >= 75.0% & min single V4 >= 65.0%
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
            "--seed", "152001",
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

    # 2. Offside 400g Stage-0A DfaReferenceBot
    _run_cmd(
        [
            PY_EXE, "scripts/eval_v5_scoreboard.py",
            "--ckpts", str(ckpt_path),
            "--dfa-ref-only",
            "--games", "400",
            "--batch-size", "256",
            "--sim2real",
            "--allow-hash-mismatch",
            "--seed", "152101",
            "--out-json", str(dfa_json),
            "--out-md", str(dfa_md),
        ],
        desc=f"Vet Stage-0A DfaRef (400g) {tag}",
    )
    dfa_d = _read_json(dfa_json)["checkpoints"][0]["bots"]["DfaReferenceBot"]
    dfa_wr = float(dfa_d["wr_pct"])

    # 3-5. OOD9 (900g) + 3-HO V4 (400g mirr. x 3) + baked_W canary (400g mirr.)
    _run_cmd(
        [
            PY_EXE, "scripts/eval_r14_multimap_suite.py",
            "--ckpts", f"{tag}={ckpt_path.as_posix()}",
            "--suites", "ood9,v4_heldout",
            "--batch-size", "256",
            "--seed", "152201",
            "--out-json", str(mm_json),
            "--out-md", str(mm_md),
        ],
        desc=f"Vet OOD9 + 3-HO V4 + baked_W {tag}",
    )
    mm_sub = _read_json(mm_json)["subjects"][0]["suites"]
    ood9_agg = mm_sub["ood9"]["ood9"]
    ood9_wr = float(ood9_agg["wr_pct"])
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
    passes_ood9 = ood9_wr >= 80.0
    passes_v4 = (ho3_mean_wr >= 75.0) and (worst_v4_wr >= 65.0)
    eligible = passes_10bot and passes_dfa and passes_baked_w and passes_ood9 and passes_v4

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
        "ho3_v4_mean_wr_pct": ho3_mean_wr,
        "ho3_v4_per_opp": ho3_scores,
        "worst_v4_name": worst_v4_name,
        "worst_v4_wr_pct": worst_v4_wr,
        "passes_10bot": passes_10bot,
        "passes_dfa": passes_dfa,
        "passes_baked_w": passes_baked_w,
        "passes_ood9": passes_ood9,
        "passes_v4": passes_v4,
        "eligible_for_deploy_minimax": eligible,
    }


def _run_unification_auto_polish(spec: Mapping[str, Any]) -> Dict[str, Any]:
    """
    150-update mode=27 --no-dual-selfplay unification polish safety valve
    (12x offside + first 20 of POOL_GEN_24, v4_frac=0.10, league_frac=0.78, lr 8e-5 -> 1e-5).
    Preserves `pre_polish.pt`.
    """
    name = str(spec["name"])
    main_dir = CKPT_ROOT / name
    latest_pt = main_dir / "latest.pt"
    pre_polish_pt = main_dir / "pre_polish.pt"
    polish_dir = CKPT_ROOT / f"{name}_polish"
    polish_log = LOG_ROOT / f"{name}_polish.log"

    _copy_if_changed(latest_pt, pre_polish_pt)
    map_paths = build_weighted_train_pool(
        offside_copies=12,
        peer_slugs=POOL_POLISH_20,
    )
    leak = assert_zero_leakage(map_paths)
    assert leak["ok"] and len(map_paths) == 32

    _log(f"[Stage 2 AUTO-POLISH] Triggering 150u mode=27 unification polish for {name} (saved pre_polish.pt).")
    _run_cmd(
        [
            PY_EXE, "rl/train_v5.py",
            "--save-dir", str(polish_dir),
            "--log-jsonl", str(polish_dir / "train_metrics.jsonl"),
            "--log-file", str(polish_log),
            "--run-name", f"{name}_polish",
            "--seed", str(int(spec["seed"]) + 100),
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
            "--mode", "27",
            "--sim2real",
            "--no-dual-selfplay",
            "--shaping", "0.0",
            "--search-every", "0",
            "--gamma", "1.0",
            "--gae-lambda", "0.995",
            "--ent-coef", "0.0015",
            "--ent-coef-end", "0.0005",
            "--sub-ent-mult", "0.05",
            "--lr", "8e-5",
            "--lr-end", "1e-5",
            "--critic-lr", "3e-4",
            "--actor-adam-eps", "1e-7",
            "--target-kl", "0.02",
            "--pfsp-mode", "nash",
            "--payoff-json", str(LOG_ROOT / "train_meta_pre_main.json"),
            "--league-dir", str(SEED_POOL_DIR),
            "--league-frac", "0.78",
            "--pfsp-switch-every", "5",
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
            "--fork-prob", str(spec["fork_prob"]),
            "--fork-burnin", "12",
            "--fork-include-bots",
        ],
        desc=f"Unification auto-polish mode=27 (150u, v4=0.10, 21-map) {name}",
    )
    polished_pt = polish_dir / "latest.pt"
    _copy_if_changed(polished_pt, latest_pt)
    re_vet = _vet_single_main(name, latest_pt, suffix="_polished")
    re_vet["auto_polished"] = True
    re_vet["pre_polish_pt"] = pre_polish_pt.as_posix()
    return re_vet


def run_stage2() -> Dict[str, Any]:
    if _is_done("stage2_post_main"):
        _log("[Stage 2] Already completed (.done_stage2_post_main.json found); loading.")
        return _read_json(LOG_ROOT / "stage2_summary.json")

    _log("=== STAGE 2: Upgraded Vetting (+ Unification Polish) + 46-Pair H2H + Basin-Floored Post-Main + Forensics ===")
    t0 = time.perf_counter()
    sim_hash = _get_offside_sim_hash()
    dfa_sha = _dfa_ref_sha(sim_hash)
    seed_manifest = _read_json(LOG_ROOT / "seed_manifest.json")
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)

    # 1. Vet all 4 Gen-6 mains (resumable per main)
    vetting_results: Dict[str, Dict[str, Any]] = {}
    for spec in GEN6_MAINS:
        name = spec["name"]
        v_tag = f"stage2_vet_{name}"
        if _is_done(v_tag):
            vet = _read_json(_done_path(v_tag))
            _log(
                f"[Stage 2 Vet cached] {name}: 10-Bot={vet['ten_bot_macro_wr_pct']:.2f}% "
                f"(min={vet['worst_bot_name']} {vet['worst_bot_wr_pct']:.1f}%), "
                f"DfaRef-0A={vet['dfa_ref_wr_pct']:.2f}%, baked_W={vet['baked_w_wr_pct']:.2f}%, "
                f"OOD9={vet['ood9_wr_pct']:.2f}%, 3-HO V4={vet['ho3_v4_mean_wr_pct']:.2f}% "
                f"(min={vet['worst_v4_name']} {vet['worst_v4_wr_pct']:.1f}%), "
                f"eligible={vet['eligible_for_deploy_minimax']}"
            )
            vetting_results[name] = vet
            continue

        latest_pt = CKPT_ROOT / name / "latest.pt"
        vet = _vet_single_main(name, latest_pt)
        vet["auto_polished"] = False
        _log(
            f"[Stage 2 Vet] {name}: 10-Bot={vet['ten_bot_macro_wr_pct']:.2f}% "
            f"(min={vet['worst_bot_name']} {vet['worst_bot_wr_pct']:.1f}%), "
            f"DfaRef-0A={vet['dfa_ref_wr_pct']:.2f}%, baked_W={vet['baked_w_wr_pct']:.2f}%, "
            f"OOD9={vet['ood9_wr_pct']:.2f}%, 3-HO V4={vet['ho3_v4_mean_wr_pct']:.2f}% "
            f"(min={vet['worst_v4_name']} {vet['worst_v4_wr_pct']:.1f}%), "
            f"eligible={vet['eligible_for_deploy_minimax']}"
        )

        # Unification Auto-Polish Safety Valve: passes Offside DfaRef & baked_W, fails 10-Bot, OOD9, OR 3-HO V4
        if (
            vet["passes_dfa"]
            and vet["passes_baked_w"]
            and (not vet["passes_10bot"] or not vet["passes_ood9"] or not vet["passes_v4"])
        ):
            pre_vet_copy = dict(vet)
            vet = _run_unification_auto_polish(spec)
            vet["pre_polish_vet"] = {
                "ten_bot_macro_wr_pct": pre_vet_copy["ten_bot_macro_wr_pct"],
                "worst_bot_name": pre_vet_copy["worst_bot_name"],
                "worst_bot_wr_pct": pre_vet_copy["worst_bot_wr_pct"],
                "dfa_ref_wr_pct": pre_vet_copy["dfa_ref_wr_pct"],
                "baked_w_wr_pct": pre_vet_copy["baked_w_wr_pct"],
                "ood9_wr_pct": pre_vet_copy["ood9_wr_pct"],
                "ho3_v4_mean_wr_pct": pre_vet_copy["ho3_v4_mean_wr_pct"],
                "worst_v4_name": pre_vet_copy["worst_v4_name"],
                "worst_v4_wr_pct": pre_vet_copy["worst_v4_wr_pct"],
            }
            _log(
                f"[Stage 2 Post-Polish Vet] {name}: 10-Bot={vet['ten_bot_macro_wr_pct']:.2f}% "
                f"(min={vet['worst_bot_name']} {vet['worst_bot_wr_pct']:.1f}%), "
                f"DfaRef-0A={vet['dfa_ref_wr_pct']:.2f}%, baked_W={vet['baked_w_wr_pct']:.2f}%, "
                f"OOD9={vet['ood9_wr_pct']:.2f}%, 3-HO V4={vet['ho3_v4_mean_wr_pct']:.2f}% "
                f"(min={vet['worst_v4_name']} {vet['worst_v4_wr_pct']:.1f}%), "
                f"eligible={vet['eligible_for_deploy_minimax']}"
            )

        _mark_done(v_tag, vet)
        vetting_results[name] = vet

    # 2. Assemble 14-member Post-Main neural population + post_main_league/ directory
    POST_MAIN_LEAGUE_DIR.mkdir(parents=True, exist_ok=True)
    post_main_pop: List[Dict[str, Any]] = []
    for ent in seed_manifest["seeds"]:
        dst = POST_MAIN_LEAGUE_DIR / f"{ent['name']}.pt"
        _copy_if_changed(Path(ent["path"]), dst)
        row = dict(ent)
        row["league_path"] = dst.as_posix()
        post_main_pop.append(row)

    for spec in GEN6_MAINS:
        name = spec["name"]
        src = CKPT_ROOT / name / "latest.pt"
        dst = POST_MAIN_LEAGUE_DIR / f"{name}.pt"
        digest = _copy_if_changed(src, dst)
        vet = vetting_results[name]
        if "dfa_ref_raw" in vet:
            _store_dfa_ref_in_cache(cache, digest, dfa_sha, sim_hash, vet["dfa_ref_raw"])
        post_main_pop.append(
            {
                "name": name,
                "role": "main",
                "tier": "gen6_main",
                "basin": spec["basin"],
                "path": src.as_posix(),
                "league_path": dst.as_posix(),
                "sha256": digest,
                "generation": 1,
                "is_fixed_bot": False,
                "eligible_for_deploy_minimax": bool(vet["eligible_for_deploy_minimax"]),
            }
        )

    # 3. Run all 46 new neural H2H pairs (400g mirrored Offside, exact pair_scores + seat_skew)
    _eval_h2h_missing_pairs_gpu(post_main_pop, cache, sim_hash, tag_prefix="post_main", seed_base=152500)

    # 4. Solve BOTH Exact Unconstrained LP AND Basin-Floored Post-Main deploy_minimax
    names_14 = [e["name"] for e in post_main_pop]
    shas_14 = [e["sha256"] for e in post_main_pop]
    M_14, _, _ = cache.build_matrix(shas_14, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    elig_14 = [i for i, e in enumerate(post_main_pop) if bool(e.get("eligible_for_deploy_minimax", False))]
    basin_groups_14 = _build_four_basin_groups(post_main_pop)

    dm_pm_exact = solve_restricted_minimax_deploy(M_14, eligible_indices=elig_14, names=names_14)
    dm_pm_floored = solve_basin_floored_deploy_minimax(
        M_14,
        eligible_indices=elig_14,
        basin_groups=basin_groups_14,
        min_basin_weight=BASIN_FLOOR_MIN_WEIGHT,
        max_penalty_pp=BASIN_FLOOR_MAX_PENALTY_PP,
        names=names_14,
    )
    use_floored_pm = bool(dm_pm_floored["basin_floor_applied"])
    dm_pm_active = dm_pm_floored if use_floored_pm else dm_pm_exact

    qre_14_008 = solve_qre_equilibrium(M_14, tau=0.08)
    qre_14_012 = solve_qre_equilibrium(M_14, tau=0.12)
    cells_14 = cache.build_cells_map(shas_14, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    paths_14 = {e["name"]: e["league_path"] for e in post_main_pop}
    roles_14 = {e["name"]: e["role"] for e in post_main_pop}

    pm_json = LOG_ROOT / "payoff_post_main_deploy_minimax.json"
    export_v5_payoff_json(
        pm_json,
        names_14,
        dm_pm_active["weights"],
        M_14,
        meta={
            "phase": "r15_post_main_deploy_minimax",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": "basin_floored_deploy_minimax" if use_floored_pm else "deploy_minimax_simplex_lp",
            "active_deploy_policy": "basin_floored" if use_floored_pm else "exact_lp",
            "paths": paths_14,
            "roles": roles_14,
            "cells": cells_14,
            "exact_lp_deploy_minimax": _summarize_dm(dm_pm_exact),
            "basin_floored_deploy_minimax": _summarize_dm(dm_pm_floored),
            "deploy_qre_14_tau008": qre_14_008.to_dict(names_14),
            "deploy_qre_14_tau012": qre_14_012.to_dict(names_14),
        },
        deploy_minimax=dm_pm_active,
    )
    _log(
        f"[Stage 2] Exact LP Post-Main deploy_minimax={100.0 * dm_pm_exact['minimax_attacker_wr']:.2f}% "
        f"(worst={dm_pm_exact['worst_attacker_name']}, eff_supp={dm_pm_exact['eff_support']:.3f}): "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm_pm_exact["weights_by_name"].items() if v > 1e-4)
    )
    _log(
        f"[Stage 2] Basin-Floored Post-Main deploy_minimax={100.0 * dm_pm_floored['minimax_attacker_wr']:.2f}% "
        f"(applied={use_floored_pm}, penalty={dm_pm_floored['lp_penalty_pp']:+.3f}pp, "
        f"eff_eps={dm_pm_floored['effective_min_basin_weight']:.4f}, eff_supp={dm_pm_floored['eff_support']:.3f}): "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm_pm_floored["weights_by_name"].items() if v > 1e-4)
    )
    _log(
        "[Stage 2] Active Post-Main Basin Weights: "
        + ", ".join(f"{b}={100.0 * w:.2f}%" for b, w in dm_pm_floored["basin_weights"].items())
    )

    # 5. Export & CPU-verify deploy_bundle_post_main.json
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

    # 6. 20g mirrored Offside forensics on R14 blind-spot closure matchups
    forensics_specs = [
        ("r15_s1_gen", "exp_r14_cross"),
        ("r15_s1_gen", "r14_s4_early"),
        ("r15_s2_jugg", "r12_s1"),
    ]
    forensics_out: Dict[str, Any] = {}
    for ca, cb in forensics_specs:
        f_json = LOG_ROOT / f"forensic_{ca}_vs_{cb}_20g.json"
        f_md = LOG_ROOT / f"forensic_{ca}_vs_{cb}_20g.md"
        _run_cmd(
            [
                PY_EXE, "scripts/forensics_matchup.py",
                "--ckpt-a", str(POST_MAIN_LEAGUE_DIR / f"{ca}.pt"),
                "--ckpt-b", str(POST_MAIN_LEAGUE_DIR / f"{cb}.pt"),
                "--map-path", OFFSIDE_MAP,
                "--games", "20",
                "--mirrored",
                "--device", "cuda",
                "--out-json", str(f_json),
                "--out-md", str(f_md),
            ],
            desc=f"Forensics 20g mirrored {ca} vs {cb}",
        )
        f_data = _read_json(f_json)
        forensics_out[f"{ca}_vs_{cb}"] = f_data.get("summary", f_data.get("aggregate", {}))

    summary = {
        "updated_utc": _utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "vetting": {
            k: {vk: vv for vk, vv in v.items() if vk != "dfa_ref_raw"}
            for k, v in vetting_results.items()
        },
        "post_main_population": post_main_pop,
        "active_deploy_policy": "basin_floored" if use_floored_pm else "exact_lp",
        "deploy_minimax_post_main_exact": _summarize_dm(dm_pm_exact),
        "deploy_minimax_post_main_basin_floored": _summarize_dm(dm_pm_floored),
        "deploy_minimax_post_main": _summarize_dm(dm_pm_active),
        "deploy_bundle_post_main": bundle_pm.as_posix(),
        "forensics_20g": forensics_out,
    }
    _write_json_atomic(LOG_ROOT / "stage2_summary.json", summary)
    _mark_done(
        "stage2_post_main",
        {
            "elapsed_s": summary["elapsed_s"],
            "exact_minimax_wr_pct": summary["deploy_minimax_post_main_exact"]["minimax_attacker_wr_pct"],
            "active_minimax_wr_pct": summary["deploy_minimax_post_main"]["minimax_attacker_wr_pct"],
            "basin_floor_applied": use_floored_pm,
        },
    )
    _log(f"=== STAGE 2 COMPLETE ({summary['elapsed_s']:.1f}s) ===")
    return summary


# =============================================================================
# Stage 3 — Dual-Basin Fresh 85.2M Strict --mode 0 Exploiters, End deploy_minimax,
#           and Deploy Bundles + Map-Aware Router Export (--verify-load-cpu)
# =============================================================================

def _select_dual_basin_inits(
    stage2_summary: Mapping[str, Any],
    M_14: np.ndarray,
    names_14: Sequence[str],
) -> Tuple[Tuple[str, str], Tuple[str, str]]:
    """
    Returns `((self_init_name, self_basin), (cross_init_name, cross_basin))` guaranteeing
    strictly different basins from the active Post-Main deploy mixture.
    """
    dm_w = stage2_summary["deploy_minimax_post_main"]["weights_by_name"]
    eligible_names = list(stage2_summary["deploy_minimax_post_main"]["eligible_names"])

    active_sorted = sorted(
        [(nm, float(w)) for nm, w in dm_w.items() if float(w) >= 1e-4],
        key=lambda kv: (-kv[1], kv[0]),
    )
    if not active_sorted:
        raise RuntimeError("Post-Main deploy_minimax has zero active defenders")

    self_name = active_sorted[0][0]
    self_basin = BASIN_MAP.get(self_name, self_name)

    cross_name: Optional[str] = None
    for nm, _w in active_sorted[1:]:
        if BASIN_MAP.get(nm, nm) != self_basin:
            cross_name = nm
            break

    if cross_name is None:
        name_to_idx = {nm: i for i, nm in enumerate(names_14)}
        cands = [nm for nm in eligible_names if BASIN_MAP.get(nm, nm) != self_basin]
        if not cands:
            cands = [nm for nm in eligible_names if nm != self_name]
        cross_name = max(cands, key=lambda nm: float(np.mean(M_14[name_to_idx[nm]])))

    cross_basin = BASIN_MAP.get(cross_name, cross_name)
    assert cross_name != self_name, f"Dual-basin init collision: {self_name}"
    return (self_name, self_basin), (cross_name, cross_basin)


def run_stage3() -> Dict[str, Any]:
    if _is_done("stage3_eval_end"):
        _log("[Stage 3] Already completed (.done_stage3_eval_end.json found); loading.")
        return _read_json(LOG_ROOT / "stage3_summary.json")

    _log("=== STAGE 3: Dual-Basin 85.2M Exploiters + 29-Pair H2H + End deploy_minimax + Deploy Router ===")
    t0 = time.perf_counter()
    sim_hash = _get_offside_sim_hash()
    dfa_sha = _dfa_ref_sha(sim_hash)
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    s2 = _read_json(LOG_ROOT / "stage2_summary.json")
    post_main_pop: List[Dict[str, Any]] = list(s2["post_main_population"])
    names_14 = [e["name"] for e in post_main_pop]
    shas_14 = [e["sha256"] for e in post_main_pop]
    M_14, _, _ = cache.build_matrix(shas_14, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    (self_init, self_basin), (cross_init, cross_basin) = _select_dual_basin_inits(s2, M_14, names_14)
    _log(
        f"[Stage 3] Dual-basin exploiter inits: "
        f"exp_r15_self <- {self_init} (basin={self_basin}), "
        f"exp_r15_cross <- {cross_init} (basin={cross_basin})"
    )

    exp_specs = [
        {"name": "exp_r15_self", "seed": 1951, "init_from": self_init, "init_basin": self_basin},
        {"name": "exp_r15_cross", "seed": 1952, "init_from": cross_init, "init_basin": cross_basin},
    ]

    train_meta_info: Dict[str, Dict[str, Any]] = {}
    for es in exp_specs:
        ename = es["name"]
        d_tag = f"stage3_{ename}"
        save_dir = CKPT_ROOT / ename
        latest_pt = save_dir / "latest.pt"
        log_file = LOG_ROOT / f"{ename}.log"
        init_pt = (POST_MAIN_LEAGUE_DIR / f"{es['init_from']}.pt").as_posix()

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
                "--league-dir", str(POST_MAIN_LEAGUE_DIR),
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
                "--payoff-json", str(LOG_ROOT / "payoff_post_main_deploy_minimax.json"),
                "--league-frac", "1.0",
                "--pfsp-switch-every", "5",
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
            desc=f"Train fresh 85.2M exploiter {ename} (init={es['init_from']})",
        )
        tr_dt = round(time.perf_counter() - t_tr, 1)
        log_txt = log_file.read_text(encoding="utf-8", errors="replace")
        pfsp_lines = [ln.strip() for ln in log_txt.splitlines() if "[V5-PFSP]" in ln]
        hyg = check_exploiter_hygiene(log_file, skip_warmup_updates=15)
        info = {
            "name": ename,
            "seed": es["seed"],
            "init_from": es["init_from"],
            "init_basin": es["init_basin"],
            "train_elapsed_s": tr_dt,
            "latest_pt": latest_pt.as_posix(),
            "sha256": sha256_file(latest_pt),
            "pfsp_lines": pfsp_lines,
            "hygiene": hyg,
        }
        _mark_done(d_tag, info)
        train_meta_info[ename] = info
        _log(
            f"[Stage 3 DONE] {ename}: wall={tr_dt:.1f}s, healthy={hyg['healthy']}, "
            f"u100={hyg['u100_wr_pct']}%, peak={hyg['peak_wr_pct']}%@U{hyg['peak_wr_upd']}, "
            f"upd90={hyg['upd_to_90_pct']}, final={hyg['final_wr_pct']}%"
        )

    # Assemble 16-member End population & end_league/ directory
    END_LEAGUE_DIR.mkdir(parents=True, exist_ok=True)
    end_pop: List[Dict[str, Any]] = []
    for ent in post_main_pop:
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
            "tier": "gen6_exploiter",
            "init_from": es["init_from"],
            "init_basin": es["init_basin"],
            "basin": es["init_basin"],
            "path": src.as_posix(),
            "league_path": dst.as_posix(),
            "sha256": digest,
            "generation": 1,
            "is_fixed_bot": False,
            "eligible_for_deploy_minimax": False,
        }
        end_pop.append(e_row)
        exp_entries.append(e_row)

    # Evaluate all 29 new pairs (14 + 14 + 1) on GPU with exact pair_scores + seat_skew_pp
    _eval_h2h_missing_pairs_gpu(end_pop, cache, sim_hash, tag_prefix="end_exp", seed_base=153500)

    # Evaluate both exploiters against Stage-0A DfaReferenceBot (400g Offside)
    EXP_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    exp_dfa = _eval_dfa_ref_batch(
        exp_entries,
        EXP_EVAL_DIR / "exp_r15_dfa_ref_400g.json",
        EXP_EVAL_DIR / "exp_r15_dfa_ref_400g.md",
        games=400,
        seed=153900,
    )
    for er in exp_entries:
        _store_dfa_ref_in_cache(cache, er["sha256"], dfa_sha, sim_hash, exp_dfa[er["name"]])

    # Compute paired-by-seed 95% bootstrap CIs vs active Post-Main deploy mixture (and exact LP)
    dm_pm_weights = s2["deploy_minimax_post_main"]["weights_by_name"]
    dm_pm_exact_weights = s2["deploy_minimax_post_main_exact"]["weights_by_name"]
    names_16 = [e["name"] for e in end_pop]
    shas_16 = [e["sha256"] for e in end_pop]
    M_16, _, _ = cache.build_matrix(shas_16, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_16 = cache.build_cells_map(shas_16, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    exploiters_report: Dict[str, Any] = {}
    for e_local_idx, er in enumerate(exp_entries):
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
                "wins": int(cell["w"]),
                "draws": int(cell["d"]),
                "losses": int(cell["l"]),
                "wr_pct": round(100.0 * float(M_16[e_idx, j]), 3),
                "ci95": [round(100.0 * float(cell["ci_lo"]), 3), round(100.0 * float(cell["ci_hi"]), 3)],
                "avg_round": round(float(cell["avg_r"]), 2),
                "seat_skew_pp": cell.get("seat_skew_pp"),
                "dm_weight": float(dm_pm_weights[opp_name]),
            }

        assert len(seed_scores_by_member) == 14, (
            f"Expected paired seed_scores for all 14 Post-Main members for {ename}, got {len(seed_scores_by_member)}"
        )
        mix_eval = evaluate_exploiter_vs_nash_mixture(
            per_member_scores,
            dm_pm_weights,
            seed_scores_by_member=seed_scores_by_member,
            member_wdl=member_wdl,
            n_boot=5000,
            seed=15399 + e_local_idx,
        )
        mix_eval_exact = evaluate_exploiter_vs_nash_mixture(
            per_member_scores,
            dm_pm_exact_weights,
            seed_scores_by_member=seed_scores_by_member,
            member_wdl=member_wdl,
            n_boot=5000,
            seed=15499 + e_local_idx,
        )
        assert mix_eval["ci_lo"] is not None and mix_eval["ci_hi"] is not None
        assert mix_eval["ci_method"] == "paired_seed_bootstrap"

        hyg = check_exploiter_hygiene(LOG_ROOT / f"{ename}.log", skip_warmup_updates=15)
        dfa_bd = exp_dfa[ename]
        exploiters_report[ename] = {
            "init_from": er["init_from"],
            "init_basin": er["init_basin"],
            "train_elapsed_s": train_meta_info[ename]["train_elapsed_s"],
            "pfsp_lines": train_meta_info[ename]["pfsp_lines"],
            "hygiene": hyg,
            "mixture_eval": mix_eval,
            "mixture_eval_vs_exact_lp": mix_eval_exact,
            "mixture_wr_pct": mix_eval["mixture_wr_pct"],
            "mixture_boot_ci95": [mix_eval["ci_lo_pct"], mix_eval["ci_hi_pct"]],
            "ci_method": mix_eval["ci_method"],
            "gen6_mains_wr_pct": {
                m["name"]: per_opp_detail[m["name"]]["wr_pct"] for m in GEN6_MAINS
            },
            "per_opponent": per_opp_detail,
            "dfa_ref_stage0a_offside": {
                "wdl": f"{dfa_bd['wins']}-{dfa_bd['draws']}-{dfa_bd['losses']}",
                "wr_pct": dfa_bd["wr_pct"],
                "ci95": [dfa_bd["ci_lo_pct"], dfa_bd["ci_hi_pct"]],
                "avg_round": dfa_bd["avg_round"],
                "r18_pct": dfa_bd["r18_pct"],
                "r20_pct": dfa_bd["r20_pct"],
            },
        }
        _log(
            f"[Stage 3 MIXTURE] {ename} vs Post-Main ({s2['active_deploy_policy']}): "
            f"{mix_eval['mixture_wr_pct']:.2f}% (paired 95% CI [{mix_eval['ci_lo_pct']:.2f}%, {mix_eval['ci_hi_pct']:.2f}%]) | "
            f"vs Exact LP: {mix_eval_exact['mixture_wr_pct']:.2f}% | DfaRef-0A={dfa_bd['wr_pct']:.2f}%"
        )

    exp_h2h_cell = cells_16[(14, 15)]

    # Solve Post-Admission End deploy_minimax (Exact LP + Basin-Floored Check)
    elig_16 = [i for i, e in enumerate(end_pop) if bool(e.get("eligible_for_deploy_minimax", False))]
    basin_groups_16 = _build_four_basin_groups(end_pop)
    dm_end_exact = solve_restricted_minimax_deploy(M_16, eligible_indices=elig_16, names=names_16)
    dm_end_floored = solve_basin_floored_deploy_minimax(
        M_16,
        eligible_indices=elig_16,
        basin_groups=basin_groups_16,
        min_basin_weight=BASIN_FLOOR_MIN_WEIGHT,
        max_penalty_pp=BASIN_FLOOR_MAX_PENALTY_PP,
        names=names_16,
    )
    qre_16_008 = solve_qre_equilibrium(M_16, tau=0.08)
    qre_16_012 = solve_qre_equilibrium(M_16, tau=0.12)
    blended_next = solve_blended_train_meta(
        M_16,
        names_16,
        [bool(e.get("eligible_for_deploy_minimax", False)) for e in end_pop],
        dual_weight=STAGE0_DUAL_WEIGHT,
        qre_tau=STAGE0_QRE_TAU,
        min_floor=STAGE0_MIN_FLOOR,
    )

    paths_16 = {e["name"]: e["league_path"] for e in end_pop}
    roles_16 = {e["name"]: e["role"] for e in end_pop}
    end_json = LOG_ROOT / "payoff_end_deploy_minimax.json"
    export_v5_payoff_json(
        end_json,
        names_16,
        dm_end_exact["weights"],
        M_16,
        meta={
            "phase": "r15_end_deploy_minimax",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": "deploy_minimax_simplex_lp",
            "paths": paths_16,
            "roles": roles_16,
            "cells": cells_16,
            "exact_lp_deploy_minimax": _summarize_dm(dm_end_exact),
            "basin_floored_deploy_minimax": _summarize_dm(dm_end_floored),
            "deploy_qre_16_tau008": qre_16_008.to_dict(names_16),
            "deploy_qre_16_tau012": qre_16_012.to_dict(names_16),
            "next_gen_blended_train_meta": {
                "solver": blended_next["solver"],
                "weights": {k: round(float(v), 6) for k, v in blended_next["weights_by_name"].items()},
                "q_star": {k: round(float(v), 6) for k, v in blended_next["q_star_by_name"].items()},
            },
        },
        deploy_minimax=dm_end_exact,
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
    _log(
        "[Stage 3 END dual attacker q*] "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm_end_exact["attacker_weights_by_name"].items() if v > 1e-4)
    )

    # Export & CPU-verify all 3 production deployment artifacts:
    #   1. deploy_bundle_offside.json (from payoff_end_deploy_minimax.json)
    #   2. deploy_bundle_multimap.json (single-ckpt r15_s1_gen)
    #   3. deploy_router.json (v5_deploy_router_v1 combining offside + multimap)
    bundle_offside = LOG_ROOT / "deploy_bundle_offside.json"
    bundle_multimap = LOG_ROOT / "deploy_bundle_multimap.json"
    deploy_router = LOG_ROOT / "deploy_router.json"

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
    _run_cmd(
        [
            PY_EXE, "scripts/export_deploy_bundle.py",
            "--single-ckpt", str(CKPT_ROOT / "r15_s1_gen" / "latest.pt"),
            "--member-name", "r15_s1_gen",
            "--out", str(bundle_multimap),
            "--map-slug", "battle_park",
            "--verify-load-cpu",
        ],
        desc="Export & verify-load-cpu deploy_bundle_multimap.json (r15_s1_gen)",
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
            "wr_pct": round(100.0 * float(M_16[14, 15]), 3),
            "ci95": [round(100.0 * float(exp_h2h_cell["ci_lo"]), 3), round(100.0 * float(exp_h2h_cell["ci_hi"]), 3)],
            "seat_skew_pp": exp_h2h_cell.get("seat_skew_pp"),
        },
        "end_population": end_pop,
        "deploy_minimax_end": _summarize_dm(dm_end_exact),
        "deploy_minimax_end_basin_floored": _summarize_dm(dm_end_floored),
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
        },
    )
    _log(f"=== STAGE 3 COMPLETE ({summary['elapsed_s']:.1f}s) ===")
    return summary


# =============================================================================
# Stage 4 — Full 6-Dimension + Zero-Leakage OOD25 + Exact Mirror-Balanced Forks
#           + True Game-Sampled Ensembles Audit
# =============================================================================

def run_stage4() -> Dict[str, Any]:
    _log("=== STAGE 4: Full 6-Dim + Zero-Leakage OOD25 + Exact Mirror-Balanced Forks + Unified Ensemble Audit ===")
    t0 = time.perf_counter()
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    s0 = _read_json(LOG_ROOT / "stage0_summary.json")
    diag_admitted = bool(s0["exp_r14_end_diag"]["admitted"])

    jobs: List[Dict[str, Any]] = [
        {"tag": "r15_s1_gen", "mode": "ckpt", "spec": f"r15_s1_gen={END_LEAGUE_DIR / 'r15_s1_gen.pt'}"},
        {"tag": "r15_s2_jugg", "mode": "ckpt", "spec": f"r15_s2_jugg={END_LEAGUE_DIR / 'r15_s2_jugg.pt'}"},
        {"tag": "r15_s3_tempo", "mode": "ckpt", "spec": f"r15_s3_tempo={END_LEAGUE_DIR / 'r15_s3_tempo.pt'}"},
        {"tag": "r15_s4_early", "mode": "ckpt", "spec": f"r15_s4_early={END_LEAGUE_DIR / 'r15_s4_early.pt'}"},
        {"tag": "exp_r15_self", "mode": "ckpt", "spec": f"exp_r15_self={END_LEAGUE_DIR / 'exp_r15_self.pt'}"},
        {"tag": "exp_r15_cross", "mode": "ckpt", "spec": f"exp_r15_cross={END_LEAGUE_DIR / 'exp_r15_cross.pt'}"},
    ]
    if diag_admitted:
        jobs.append(
            {"tag": "exp_r14_end_diag", "mode": "ckpt", "spec": f"exp_r14_end_diag={END_LEAGUE_DIR / 'exp_r14_end_diag.pt'}"}
        )
    jobs.extend([
        {"tag": "r14_s1_gen_rebaseline", "mode": "ckpt", "spec": f"r14_s1_gen={END_LEAGUE_DIR / 'r14_s1_gen.pt'}"},
        {
            "tag": "post_main_deploy_minimax",
            "mode": "ensemble",
            "json": str(LOG_ROOT / "payoff_post_main_deploy_minimax.json"),
            "label": "post_main_deploy_minimax",
        },
        {
            "tag": "end_deploy_minimax",
            "mode": "ensemble",
            "json": str(LOG_ROOT / "payoff_end_deploy_minimax.json"),
            "label": "end_deploy_minimax",
        },
    ])

    audit_index: Dict[str, str] = {}
    for j in jobs:
        tag = j["tag"]
        done_tag = f"stage4_audit_{tag}"
        out_j = AUDIT_DIR / f"audit_{tag}.json"
        out_m = AUDIT_DIR / f"audit_{tag}.md"
        if _is_done(done_tag) and out_j.is_file():
            _log(f"[Stage 4] Audit {tag} already completed; skipping.")
            audit_index[tag] = out_j.as_posix()
            continue

        cmd = [
            PY_EXE, "scripts/eval_r14_multimap_suite.py",
            "--suites", "all,ood_ext",
            "--batch-size", "256",
            "--seed", "154001",
            "--out-json", str(out_j),
            "--out-md", str(out_m),
        ]
        if j["mode"] == "ckpt":
            cmd.extend(["--ckpts", j["spec"]])
        else:
            cmd.extend(["--ensemble-json", j["json"], "--ensemble-label", j["label"]])

        t_j = time.perf_counter()
        _run_cmd(cmd, desc=f"Stage-4 Full 6-Dim+OOD25+MirrorForks Audit: {tag}")
        _mark_done(done_tag, {"elapsed_s": round(time.perf_counter() - t_j, 1), "out_json": out_j.as_posix(), "out_md": out_m.as_posix()})
        audit_index[tag] = out_j.as_posix()

    summary = {
        "updated_utc": _utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "audits": audit_index,
    }
    _write_json_atomic(LOG_ROOT / "stage4_summary.json", summary)
    _mark_done("stage4_complete", summary)
    _log(f"=== STAGE 4 COMPLETE ({summary['elapsed_s']:.1f}s) ===")
    return summary


# =============================================================================
# CLI Entrypoint
# =============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="R15 (Gen 6) Unified 4-Main Orthogonal QRE-PSRO GPU Campaign")
    ap.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=("all", "0", "1", "2", "3", "4"),
        help="Stage to run (default: all).",
    )
    args = ap.parse_args(argv)

    t_start = time.perf_counter()
    st = args.stage
    if st in ("all", "0"):
        run_stage0()
    if st in ("all", "1"):
        run_stage1()
    if st in ("all", "2"):
        run_stage2()
    if st in ("all", "3"):
        run_stage3()
    if st in ("all", "4"):
        run_stage4()

    _log(f"[R15 CAMPAIGN EXIT] stage={st} total_wall={time.perf_counter() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
