"""
R14 (Gen 5) 4-Main Orthogonal QRE-PSRO GPU Campaign Orchestrator (`scripts/run_r14_gen5.py`).

Fully resumable via per-stage `.done_*.json` markers under `logs/r14_gen5/`.
Implements Stages 0-4 end-to-end:
  - Stage 0: Pruned 10-neural seed pool (SHA256 manifest), 45/45 cached H2H import from R13,
             fresh 400g Stage-0D DfaReferenceBot evals for all 10 seeds, Dual-LP + QRE
             blended `train_meta_pre_main.json` (`dual_weight=0.70, qre_tau=0.12, min_floor=0.01`).
  - Stage 1: 4 orthogonal Gen-5 mains (`r14_s1_gen`, `r14_s2_jugg`, `r14_s3_tempo`, `r14_s4_early`)
             with `--map-summary-dim 48 --sim2real --no-dual-selfplay --shaping 0.0`,
             zero-leakage `M=32` pools, verifying `[V5-MAP-SUMMARY]` warm-start and
             `[V5-PFSP]` startup slots (`slot0=exp_r13_self`, `slot1=exp_r13_cross`).
  - Stage 2: Mandatory Offside vetting (2000g 10-Bot, 400g Stage-0D DfaRef, 400g baked_W) +
             150-update `mode=27` auto-polish valve if a `mode=28` main fails ONLY 10-Bot;
             46 new mirrored 400g H2H pairs (`pair_scores`, `seat_skew_pp`) into `payoff_cache.json`;
             Post-Main `deploy_minimax` LP + `deploy_bundle_post_main.json` (`--verify-load-cpu`);
             20g mirrored Offside forensics (`r14_s2_jugg vs exp_r13_cross`, `r14_s3_tempo vs exp_r13_self`).
  - Stage 3: Dual-basin fresh 85.2M (`650` updates) strict `--mode 0` Offside exploiters
             (`exp_r14_self`, `exp_r14_cross`) vs Post-Main `deploy_minimax`; 29 new mirrored 400g
             H2H pairs + 400g Stage-0D DfaRef; paired-by-seed 95% bootstrap CIs (`evaluate_exploiter_vs_nash_mixture`),
             `check_exploiter_hygiene(..., skip_warmup_updates=15)`, End `deploy_minimax` +
             `deploy_bundle_end.json` (`--verify-load-cpu`).
  - Stage 4: Full 6-dimension + zero-leakage `OOD25` (`eval_r14_multimap_suite.py --suites all,ood_ext`)
             on all 4 Gen-5 mains, both exploiters, paired `r13_s1_gen` re-baseline, and true
             game-by-game sampled `Post-Main deploy_minimax` & `End deploy_minimax` ensembles.

Usage:
  .venv/Scripts/python.exe scripts/run_r14_gen5.py --stage all
  .venv/Scripts/python.exe scripts/run_r14_gen5.py --stage 2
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
    solve_blended_train_meta,
    solve_qre_equilibrium,
    solve_restricted_minimax_deploy,
    solve_symmetric_nash,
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
BAKED_W_CKPT = "checkpoints_step0/v4_bc_weighted_baked.pt"

R13_PAYOFF_CACHE = Path("logs/r13_orthogonal/payoff_cache.json")

CKPT_ROOT = Path("checkpoints_r14_gen5")
SEED_POOL_DIR = CKPT_ROOT / "seed_pool"
POST_MAIN_LEAGUE_DIR = CKPT_ROOT / "post_main_league"
END_LEAGUE_DIR = CKPT_ROOT / "end_league"

LOG_ROOT = Path("logs/r14_gen5")
PAIR_EVAL_DIR = LOG_ROOT / "pair_evals"
VETTING_DIR = LOG_ROOT / "vetting"
EXP_EVAL_DIR = LOG_ROOT / "exp_evals"
AUDIT_DIR = LOG_ROOT / "audit"
PAYOFF_CACHE_PATH = LOG_ROOT / "payoff_cache.json"

H2H_GAMES = 400
H2H_SEED_START = 110001
H2H_SEED_END = 110200  # matches R13 cache key for 0 redundant evals on 45/45 seed pairs
H2H_BATCH_SIZE = 256
H2H_FRAME_SKIP = 6
H2H_MAX_TICKS = 20000

# Pruned 10-neural seed pool (exact R14 plan)
PRUNED_SEEDS: List[Dict[str, Any]] = [
    # 5 Vetted Mains
    {"name": "r13_s1_gen", "role": "main", "tier": "vetted_main", "basin": "gen", "source": "checkpoints_r13_orthogonal/r13_s1_gen/latest.pt"},
    {"name": "r13_s2_jugg", "role": "main", "tier": "vetted_main", "basin": "jugg", "source": "checkpoints_r13_orthogonal/r13_s2_jugg/latest.pt"},
    {"name": "r13_s3_tempo", "role": "main", "tier": "vetted_main", "basin": "tempo", "source": "checkpoints_r13_orthogonal/r13_s3_tempo/latest.pt"},
    {"name": "r11_g1_s2", "role": "main", "tier": "vetted_main", "basin": "early", "source": "checkpoints_r13_orthogonal/seed_pool/r11_g1_s2.pt"},
    {"name": "r12_s1", "role": "main", "tier": "vetted_main", "basin": "r12s1", "source": "checkpoints_r13_orthogonal/seed_pool/r12_s1.pt"},
    # 1 Backup Main
    {"name": "r11_g2_s2", "role": "main", "tier": "backup_main", "basin": "r11g2s2", "source": "checkpoints_r13_orthogonal/seed_pool/r11_g2_s2.pt"},
    # 4 Exploiters
    {"name": "exp_r13_self", "role": "exploiter", "tier": "exploiter", "basin": "tempo", "source": "checkpoints_r13_orthogonal/exp_r13_self/latest.pt"},
    {"name": "exp_r13_cross", "role": "exploiter", "tier": "exploiter", "basin": "jugg", "source": "checkpoints_r13_orthogonal/exp_r13_cross/latest.pt"},
    {"name": "exp_r12_self", "role": "exploiter", "tier": "exploiter", "basin": "tempo", "source": "checkpoints_r13_orthogonal/seed_pool/exp_r12_self.pt"},
    {"name": "exp_r12_cross", "role": "exploiter", "tier": "exploiter", "basin": "jugg", "source": "checkpoints_r13_orthogonal/seed_pool/exp_r12_cross.pt"},
]

# Zero-leakage M=32 map pools
POOL_GEN_PEERS: Tuple[str, ...] = (
    "battle_sands", "water_hazard", "roadblock", "concrete_alley", "lily_pads",
    "dreadbloon", "vortex", "mondrian", "race_track", "circuit_board",
    "marsh", "inlets", "in_ruins", "area_52", "a_game",
    "shapes", "bloonarius", "riverside", "sprinkler", "swamp", "ghostly_coast",
)
POOL_OFFSIDE_PEERS: Tuple[str, ...] = ("marsh", "inlets", "a_game", "sprinkler")

# Stage-1 4 Orthogonal Gen-5 Mains
GEN5_MAINS: List[Dict[str, Any]] = [
    {
        "name": "r14_s1_gen",
        "basin": "gen",
        "seed": 1801,
        "init_seed_name": "r13_s1_gen",
        "mode": 27,
        "updates": 1000,
        "lr": "2.0e-4",
        "lr_end": "2.5e-5",
        "fork_prob": 0.15,
        "league_frac": 0.85,
        "v4_frac": 0.08,
        "v4_dir": V4_SPARRING_DIR,
        "offside_copies": 11,
        "peer_slugs": POOL_GEN_PEERS,
        "auto_polish_eligible": False,
    },
    {
        "name": "r14_s2_jugg",
        "basin": "jugg",
        "seed": 1802,
        "init_seed_name": "exp_r13_cross",
        "mode": 28,
        "updates": 1200,
        "lr": "2.0e-4",
        "lr_end": "2.5e-5",
        "fork_prob": 0.08,
        "league_frac": 0.90,
        "v4_frac": 0.0,
        "v4_dir": "",
        "offside_copies": 28,
        "peer_slugs": POOL_OFFSIDE_PEERS,
        "auto_polish_eligible": True,
    },
    {
        "name": "r14_s3_tempo",
        "basin": "tempo",
        "seed": 1803,
        "init_seed_name": "exp_r13_self",
        "mode": 28,
        "updates": 1200,
        "lr": "2.0e-4",
        "lr_end": "2.5e-5",
        "fork_prob": 0.08,
        "league_frac": 0.90,
        "v4_frac": 0.0,
        "v4_dir": "",
        "offside_copies": 28,
        "peer_slugs": POOL_OFFSIDE_PEERS,
        "auto_polish_eligible": True,
    },
    {
        "name": "r14_s4_early",
        "basin": "early",
        "seed": 1804,
        "init_seed_name": "r11_g1_s2",
        "mode": 28,
        "updates": 1200,
        "lr": "2.5e-4",
        "lr_end": "2.5e-5",
        "fork_prob": 0.05,
        "league_frac": 0.90,
        "v4_frac": 0.0,
        "v4_dir": "",
        "offside_copies": 28,
        "peer_slugs": POOL_OFFSIDE_PEERS,
        "auto_polish_eligible": True,
    },
]

BASIN_MAP: Dict[str, str] = {
    "r14_s1_gen": "gen",
    "r13_s1_gen": "gen",
    "r14_s2_jugg": "jugg",
    "r13_s2_jugg": "jugg",
    "exp_r13_cross": "jugg",
    "r14_s3_tempo": "tempo",
    "r13_s3_tempo": "tempo",
    "exp_r13_self": "tempo",
    "r14_s4_early": "early",
    "r11_g1_s2": "early",
    "r12_s1": "r12s1",
    "r11_g2_s2": "r11g2s2",
    "exp_r12_self": "tempo",
    "exp_r12_cross": "jugg",
}


# =============================================================================
# Helpers
# =============================================================================

def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    line = f"[{_utc_now()}][R14-Gen5] {msg}"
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
    return f"rust_bot:dfa_ref_r14_stage0d:{sim_hash}"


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
    seed_base: int = 140000,
) -> int:
    """
    Evaluates every missing neural pair in `population` via GPU-batched `evaluate_v5_h2h_pair`
    with exact `seed_ab == seed_ba`, `pair_scores`, and `seat_skew_pp`.
    Loads each required checkpoint ONCE into GPU memory and saves to `payoff_cache.json`
    + `pair_evals/` after EVERY single pair for full resumability.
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

    # Free GPU memory cleanly before any training subprocesses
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
    seed: int = 140500,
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
        desc=f"Stage-0D DfaRef ({games}g) for {len(members)} ckpts",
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


# =============================================================================
# Stage 0 — Setup & Pre-Main Dual-LP Blended train_meta
# =============================================================================

def run_stage0() -> Dict[str, Any]:
    if _is_done("stage0_setup"):
        _log("[Stage 0] Already completed (.done_stage0_setup.json found); loading.")
        return _read_json(_done_path("stage0_setup"))

    _log("=== STAGE 0: Pruned 10-Neural Seed Pool + 45/45 Cache Import + Fresh Stage-0D DfaRef + Blended train_meta ===")
    t0 = time.perf_counter()
    sim_hash = _get_offside_sim_hash()
    dfa_sha = _dfa_ref_sha(sim_hash)
    SEED_POOL_DIR.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)

    # 1. Copy 10 pruned neural seeds into checkpoints_r14_gen5/seed_pool/ with SHA256 manifest
    seed_entries: List[Dict[str, Any]] = []
    for spec in PRUNED_SEEDS:
        src = Path(spec["source"])
        if not src.is_file():
            raise FileNotFoundError(f"Missing seed checkpoint: {src}")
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

    manifest = {
        "created_utc": _utc_now(),
        "sim_hash": sim_hash,
        "mask_version": V5_MASK_VERSION,
        "dfa_ref_sha": dfa_sha,
        "seeds": seed_entries,
    }
    _write_json_atomic(LOG_ROOT / "seed_manifest.json", manifest)
    _log(f"[Stage 0] Wrote seed_manifest.json with {len(seed_entries)} pruned neural seeds.")

    # 2. Import 45/45 neural pairs from R13 payoff_cache.json (0 redundant H2H evals!)
    r13_cache = PayoffMatrixCache(R13_PAYOFF_CACHE)
    r14_cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    seed_shas = [e["sha256"] for e in seed_entries]
    imported_pairs = 0
    for i in range(len(seed_entries)):
        for j in range(i + 1, len(seed_entries)):
            sha_i, sha_j = seed_shas[i], seed_shas[j]
            if r14_cache.has(sha_i, sha_j, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END):
                continue
            rec_ij = r13_cache.get(sha_i, sha_j, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            rec_ji = r13_cache.get(sha_j, sha_i, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            if rec_ij is None or rec_ji is None:
                raise KeyError(
                    f"Expected R13 cached pair ({seed_entries[i]['name']}, {seed_entries[j]['name']}) not found in {R13_PAYOFF_CACHE}"
                )
            r14_cache.put_symmetric_pair(
                sha_i, sha_j, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END,
                rec_ij, rec_ji, auto_save=False
            )
            imported_pairs += 1
    r14_cache.save()
    missing_after = r14_cache.missing_pairs(seed_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if missing_after:
        raise RuntimeError(f"Expected 0 missing seed pairs after R13 import, got {len(missing_after)}")
    _log(f"[Stage 0] Imported {imported_pairs} new neural pairs from R13 cache (45/45 complete, 0 redundant evals).")

    # 3. Fresh 400g Stage-0D DfaReferenceBot evals for all 10 seeds
    dfa_json = LOG_ROOT / "pre_main_dfa_ref_10seeds.json"
    dfa_md = LOG_ROOT / "pre_main_dfa_ref_10seeds.md"
    dfa_results = _eval_dfa_ref_batch(seed_entries, dfa_json, dfa_md, games=400, seed=140010)
    for ent in seed_entries:
        bd = dfa_results[ent["name"]]
        _store_dfa_ref_in_cache(r14_cache, ent["sha256"], dfa_sha, sim_hash, bd)
        _log(
            f"[Stage 0 DfaRef-0D] {ent['name']:15s}: {bd['wins']}-{bd['draws']}-{bd['losses']} "
            f"({bd['wr_pct']:.2f}%, AvgR={bd['avg_round']:.2f}, R18+={bd['r18_pct']:.1f}%, R20+={bd['r20_pct']:.1f}%)"
        )

    # 4. Solve Pre-Main Dual-LP Blended train_meta & verify weights
    M_neural, _, _ = r14_cache.build_matrix(seed_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    names_neural = [e["name"] for e in seed_entries]
    eligible_mask = [bool(e["eligible_for_deploy_minimax"]) for e in seed_entries]
    eligible_indices = [i for i, flg in enumerate(eligible_mask) if flg]

    dm_pre = solve_restricted_minimax_deploy(M_neural, eligible_indices=eligible_indices, names=names_neural)
    blended = solve_blended_train_meta(
        M_neural,
        names_neural,
        eligible_mask,
        dual_weight=0.70,
        qre_tau=0.12,
        min_floor=0.01,
    )
    w_map = blended["weights_by_name"]
    ranked = sorted(w_map.items(), key=lambda kv: -kv[1])
    _log(f"[Stage 0] Pre-Main 10-seed deploy_minimax={100.0 * dm_pre['minimax_attacker_wr']:.2f}% (target ~78.35%)")
    _log("[Stage 0] Blended train_meta_pre_main weights: " + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in ranked))

    # Strict verification per R14 plan
    assert ranked[0][0] == "exp_r13_self" and 0.48 <= ranked[0][1] <= 0.58, f"Unexpected #1 weight: {ranked[0]}"
    assert ranked[1][0] == "exp_r13_cross" and 0.18 <= ranked[1][1] <= 0.28, f"Unexpected #2 weight: {ranked[1]}"
    assert ranked[2][0] == "r13_s2_jugg" and 0.12 <= ranked[2][1] <= 0.20, f"Unexpected #3 weight: {ranked[2]}"

    cells_neural = r14_cache.build_cells_map(seed_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    paths_neural = {e["name"]: e["path"] for e in seed_entries}
    roles_neural = {e["name"]: e["role"] for e in seed_entries}

    # Export train_meta_pre_main.json directly consumable by rl/train_v5.py --pfsp-mode nash --payoff-json
    export_v5_payoff_json(
        LOG_ROOT / "train_meta_pre_main.json",
        names_neural,
        blended["weights"],
        M_neural,
        meta={
            "phase": "r14_pre_main_blended_train_meta",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": blended["solver"],
            "dual_weight": 0.70,
            "qre_tau": 0.12,
            "min_floor": 0.01,
            "paths": paths_neural,
            "roles": roles_neural,
            "cells": cells_neural,
            "q_star": {k: round(float(v), 6) for k, v in blended["q_star_by_name"].items()},
            "qre_tau012": blended["qre_result"].to_dict(names_neural),
            "dfa_ref_stage0d_400g": {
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

    # Also export full 11-member (10 neural + Stage-0D dfa_ref) matrix for full audit
    names_11 = names_neural + [DFA_REF_MEMBER_NAME]
    shas_11 = seed_shas + [dfa_sha]
    M_11, _, _ = r14_cache.build_matrix(shas_11, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    qre_11 = solve_qre_equilibrium(M_11, tau=0.12)
    cells_11 = r14_cache.build_cells_map(shas_11, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    export_v5_payoff_json(
        LOG_ROOT / "payoff_pre_main.json",
        names_11,
        qre_11.weights,
        M_11,
        meta={
            "phase": "r14_pre_main_11member_with_stage0d_dfaref",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": qre_11.solver,
            "paths": {**paths_neural, DFA_REF_MEMBER_NAME: ""},
            "roles": {**roles_neural, DFA_REF_MEMBER_NAME: "fixed_bot_anchor"},
            "cells": cells_11,
        },
        meta_solver="qre",
        qre_tau=0.12,
    )

    dt = round(time.perf_counter() - t0, 2)
    summary = {
        "elapsed_s": dt,
        "sim_hash": sim_hash,
        "mask_version": V5_MASK_VERSION,
        "pre_main_deploy_minimax_wr_pct": round(100.0 * dm_pre["minimax_attacker_wr"], 4),
        "blended_train_meta_weights": {k: round(float(v), 6) for k, v in w_map.items()},
        "q_star": {k: round(float(v), 6) for k, v in blended["q_star_by_name"].items()},
        "dfa_ref_stage0d": {
            nm: {"wdl": f"{d['wins']}-{d['draws']}-{d['losses']}", "wr_pct": d["wr_pct"], "avg_round": d["avg_round"]}
            for nm, d in dfa_results.items()
        },
    }
    _mark_done("stage0_setup", summary)
    _log(f"=== STAGE 0 COMPLETE ({dt:.1f}s) ===")
    return summary


# =============================================================================
# Stage 1 — Train 4 Orthogonal Gen-5 Mains
# =============================================================================

def _verify_main_train_log(log_path: Path, ckpt_path: Path, main_name: str) -> Dict[str, Any]:
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    ms_lines = [ln.strip() for ln in txt.splitlines() if "[V5-MAP-SUMMARY]" in ln]
    pfsp_lines = [ln.strip() for ln in txt.splitlines() if "[V5-PFSP]" in ln]
    prov_lines = [ln.strip() for ln in txt.splitlines() if "[PROVENANCE]" in ln]
    upd_lines = [ln.strip() for ln in txt.splitlines() if re.search(r"\[U\s+\d+/\d+\]", ln)]

    if not any("Warm-started legacy map_summary_dim=0 -> 48" in ln for ln in ms_lines):
        raise AssertionError(f"{main_name}: missing '[V5-MAP-SUMMARY] Warm-started legacy map_summary_dim=0 -> 48' in {log_path}")
    startup_line = next((ln for ln in pfsp_lines if "Startup slots:" in ln), "")
    if "slot0=exp_r13_self" not in startup_line or "slot1=exp_r13_cross" not in startup_line:
        raise AssertionError(f"{main_name}: unexpected PFSP startup slots: {startup_line!r}")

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
        "map_summary_lines": ms_lines,
        "pfsp_lines": pfsp_lines,
        "last_update_line": upd_lines[-1] if upd_lines else "",
    }


def run_stage1() -> Dict[str, Any]:
    _log("=== STAGE 1: Training 4 Orthogonal Gen-5 Mains (D_map=48, Pure RL, Zero-Leakage M=32) ===")
    t0_all = time.perf_counter()
    runs_summary: Dict[str, Any] = {}

    for spec in GEN5_MAINS:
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
        if float(spec["v4_frac"]) > 0.0 and spec["v4_dir"]:
            cmd.extend([
                "--v4-league-dir", str(spec["v4_dir"]),
                "--v4-league-frac", str(spec["v4_frac"]),
                "--v4-allow-hash-mismatch",
            ])

        t0 = time.perf_counter()
        _run_cmd(cmd, desc=f"Train Gen-5 Main {name} (mode={spec['mode']}, U={spec['updates']}, D_map=48)")
        dt = round(time.perf_counter() - t0, 1)

        ver = _verify_main_train_log(log_file, latest_pt, name)
        info = {
            "name": name,
            "basin": spec["basin"],
            "seed": spec["seed"],
            "mode": spec["mode"],
            "updates": spec["updates"],
            "init_ckpt": init_ckpt,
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
# Stage 2 — Mandatory Vetting (+ Auto-Polish), 46-Pair H2H, Post-Main deploy_minimax & Forensics
# =============================================================================

def _vet_single_main(name: str, ckpt_path: Path, suffix: str = "") -> Dict[str, Any]:
    """Runs Offside 2000g 10-Bot Gauntlet, 400g Stage-0D DfaRef, and 400g baked_W canary."""
    VETTING_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{name}{suffix}"
    g10_json = VETTING_DIR / f"vet_{tag}_10bot.json"
    g10_md = VETTING_DIR / f"vet_{tag}_10bot.md"
    dfa_json = VETTING_DIR / f"vet_{tag}_dfaref.json"
    dfa_md = VETTING_DIR / f"vet_{tag}_dfaref.md"
    bw_json = VETTING_DIR / f"vet_{tag}_baked_w.json"
    bw_md = VETTING_DIR / f"vet_{tag}_baked_w.md"

    # 1. 2,000g 10-Bot Gauntlet (200g x 10 bots)
    _run_cmd(
        [
            PY_EXE, "scripts/eval_v5_scoreboard.py",
            "--ckpts", str(ckpt_path),
            "--games", "200",
            "--batch-size", "256",
            "--sim2real",
            "--allow-hash-mismatch",
            "--seed", "142001",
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

    # 2. 400g Stage-0D DfaReferenceBot
    _run_cmd(
        [
            PY_EXE, "scripts/eval_v5_scoreboard.py",
            "--ckpts", str(ckpt_path),
            "--dfa-ref-only",
            "--games", "400",
            "--batch-size", "256",
            "--sim2real",
            "--allow-hash-mismatch",
            "--seed", "142101",
            "--out-json", str(dfa_json),
            "--out-md", str(dfa_md),
        ],
        desc=f"Vet Stage-0D DfaRef (400g) {tag}",
    )
    dfa_d = _read_json(dfa_json)["checkpoints"][0]["bots"]["DfaReferenceBot"]
    dfa_wr = float(dfa_d["wr_pct"])

    # 3. 400g baked_W canary
    _run_cmd(
        [
            PY_EXE, "scripts/eval_v4_vs_v5_h2h.py",
            "--v5-ckpt", str(ckpt_path),
            "--v4-ckpts", BAKED_W_CKPT,
            "--games", "400",
            "--batch-size", "256",
            "--sim2real",
            "--allow-hash-mismatch",
            "--seed", "142201",
            "--out-json", str(bw_json),
            "--out-md", str(bw_md),
        ],
        desc=f"Vet baked_W (400g) {tag}",
    )
    bw_raw = _read_json(bw_json)
    bw_m = bw_raw["matches"][0]
    bw_wr = float(bw_m["v5_wr_pct"])
    bw_wdl = f"{bw_m['v5_wins']}-{bw_m['draws']}-{bw_m['v4_wins']}"

    passes_10bot = (ten_bot_macro >= 95.0) and (worst_bot_wr >= 80.0)
    passes_dfa = dfa_wr >= 75.0
    passes_baked_w = bw_wr >= 99.0
    eligible = passes_10bot and passes_dfa and passes_baked_w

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
        "passes_10bot": passes_10bot,
        "passes_dfa": passes_dfa,
        "passes_baked_w": passes_baked_w,
        "eligible_for_deploy_minimax": eligible,
    }


def _run_auto_polish_valve(spec: Mapping[str, Any]) -> Dict[str, Any]:
    """150-update mode=27 --no-dual-selfplay polish if a mode=28 main fails ONLY the 10-Bot gate."""
    name = str(spec["name"])
    main_dir = CKPT_ROOT / name
    latest_pt = main_dir / "latest.pt"
    pre_polish_pt = main_dir / "pre_polish.pt"
    polish_dir = CKPT_ROOT / f"{name}_polish"
    polish_log = LOG_ROOT / f"{name}_polish.log"

    _copy_if_changed(latest_pt, pre_polish_pt)
    map_paths = build_weighted_train_pool(
        offside_copies=int(spec["offside_copies"]),
        peer_slugs=spec["peer_slugs"],
    )
    assert_zero_leakage(map_paths)

    _log(f"[Stage 2 AUTO-POLISH] Triggering 150-update mode=27 polish for {name} (saved pre_polish.pt).")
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
            "--league-frac", "0.80",
            "--pfsp-switch-every", "5",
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
        desc=f"Auto-polish mode=27 (150u) {name}",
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

    _log("=== STAGE 2: Vetting (+ Auto-Polish) + 46-Pair H2H + Post-Main deploy_minimax + Forensics ===")
    t0 = time.perf_counter()
    sim_hash = _get_offside_sim_hash()
    dfa_sha = _dfa_ref_sha(sim_hash)
    seed_manifest = _read_json(LOG_ROOT / "seed_manifest.json")
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)

    # 1. Vet all 4 Gen-5 mains (resumable per main)
    vetting_results: Dict[str, Dict[str, Any]] = {}
    for spec in GEN5_MAINS:
        name = spec["name"]
        v_tag = f"stage2_vet_{name}"
        if _is_done(v_tag):
            vet = _read_json(_done_path(v_tag))
            _log(
                f"[Stage 2 Vet cached] {name}: 10-Bot={vet['ten_bot_macro_wr_pct']:.2f}% "
                f"(min={vet['worst_bot_name']} {vet['worst_bot_wr_pct']:.1f}%), "
                f"DfaRef-0D={vet['dfa_ref_wr_pct']:.2f}%, baked_W={vet['baked_w_wr_pct']:.2f}%, "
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
            f"DfaRef-0D={vet['dfa_ref_wr_pct']:.2f}%, baked_W={vet['baked_w_wr_pct']:.2f}%, "
            f"eligible={vet['eligible_for_deploy_minimax']}"
        )

        # Auto-polish valve: if mode=28 main failed ONLY 10-Bot gate
        if (
            bool(spec["auto_polish_eligible"])
            and (not vet["passes_10bot"])
            and vet["passes_dfa"]
            and vet["passes_baked_w"]
        ):
            pre_vet_copy = dict(vet)
            vet = _run_auto_polish_valve(spec)
            vet["pre_polish_vet"] = {
                "ten_bot_macro_wr_pct": pre_vet_copy["ten_bot_macro_wr_pct"],
                "worst_bot_name": pre_vet_copy["worst_bot_name"],
                "worst_bot_wr_pct": pre_vet_copy["worst_bot_wr_pct"],
                "dfa_ref_wr_pct": pre_vet_copy["dfa_ref_wr_pct"],
                "baked_w_wr_pct": pre_vet_copy["baked_w_wr_pct"],
            }
            _log(
                f"[Stage 2 Post-Polish Vet] {name}: 10-Bot={vet['ten_bot_macro_wr_pct']:.2f}% "
                f"(min={vet['worst_bot_name']} {vet['worst_bot_wr_pct']:.1f}%), "
                f"DfaRef-0D={vet['dfa_ref_wr_pct']:.2f}%, baked_W={vet['baked_w_wr_pct']:.2f}%, "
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

    for spec in GEN5_MAINS:
        name = spec["name"]
        src = CKPT_ROOT / name / "latest.pt"
        dst = POST_MAIN_LEAGUE_DIR / f"{name}.pt"
        digest = _copy_if_changed(src, dst)
        vet = vetting_results[name]
        # Store fresh Stage-0D DfaRef result in payoff cache
        if "dfa_ref_raw" in vet:
            _store_dfa_ref_in_cache(cache, digest, dfa_sha, sim_hash, vet["dfa_ref_raw"])
        post_main_pop.append(
            {
                "name": name,
                "role": "main",
                "tier": "gen5_main",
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
    _eval_h2h_missing_pairs_gpu(post_main_pop, cache, sim_hash, tag_prefix="post_main", seed_base=142500)

    # 4. Solve Post-Main deploy_minimax over the 14 neural policies
    names_14 = [e["name"] for e in post_main_pop]
    shas_14 = [e["sha256"] for e in post_main_pop]
    M_14, _, _ = cache.build_matrix(shas_14, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    elig_14 = [i for i, e in enumerate(post_main_pop) if bool(e.get("eligible_for_deploy_minimax", False))]
    dm_pm = solve_restricted_minimax_deploy(M_14, eligible_indices=elig_14, names=names_14)
    qre_14_008 = solve_qre_equilibrium(M_14, tau=0.08)
    qre_14_012 = solve_qre_equilibrium(M_14, tau=0.12)

    cells_14 = cache.build_cells_map(shas_14, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    paths_14 = {e["name"]: e["league_path"] for e in post_main_pop}
    roles_14 = {e["name"]: e["role"] for e in post_main_pop}

    pm_json = LOG_ROOT / "payoff_post_main_deploy_minimax.json"
    export_v5_payoff_json(
        pm_json,
        names_14,
        dm_pm["weights"],
        M_14,
        meta={
            "phase": "r14_post_main_deploy_minimax",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": "deploy_minimax_simplex_lp",
            "paths": paths_14,
            "roles": roles_14,
            "cells": cells_14,
            "deploy_qre_14_tau008": qre_14_008.to_dict(names_14),
            "deploy_qre_14_tau012": qre_14_012.to_dict(names_14),
        },
        deploy_minimax=dm_pm,
    )
    _log(
        f"[Stage 2] Post-Main deploy_minimax={100.0 * dm_pm['minimax_attacker_wr']:.2f}% "
        f"(worst={dm_pm['worst_attacker_name']}, eff_supp={dm_pm['eff_support']:.3f}): "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm_pm["weights_by_name"].items() if v > 1e-4)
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

    # 6. 20g mirrored Offside forensics on blind-spot closure matchups
    forensics_specs = [
        ("r14_s2_jugg", "exp_r13_cross"),
        ("r14_s3_tempo", "exp_r13_self"),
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
        "deploy_minimax_post_main": {
            "solver": dm_pm["solver"],
            "minimax_attacker_wr_pct": round(100.0 * dm_pm["minimax_attacker_wr"], 4),
            "dual_value_pct": round(100.0 * dm_pm["dual_value"], 4),
            "worst_attacker_name": dm_pm["worst_attacker_name"],
            "eff_support": round(float(dm_pm["eff_support"]), 6),
            "eligible_names": dm_pm["eligible_names"],
            "weights_by_name": {k: round(float(v), 8) for k, v in dm_pm["weights_by_name"].items()},
            "attacker_weights_by_name": {k: round(float(v), 8) for k, v in dm_pm["attacker_weights_by_name"].items()},
            "attacker_wr_by_name": {k: round(100.0 * float(v), 3) for k, v in dm_pm["attacker_wr_by_name"].items()},
        },
        "deploy_bundle_post_main": bundle_pm.as_posix(),
        "forensics_20g": forensics_out,
    }
    _write_json_atomic(LOG_ROOT / "stage2_summary.json", summary)
    _mark_done("stage2_post_main", {"elapsed_s": summary["elapsed_s"], "minimax_wr_pct": summary["deploy_minimax_post_main"]["minimax_attacker_wr_pct"]})
    _log(f"=== STAGE 2 COMPLETE ({summary['elapsed_s']:.1f}s) ===")
    return summary


# =============================================================================
# Stage 3 — Dual-Basin Fresh 85.2M Strict --mode 0 Offside Exploiters & End deploy_minimax
# =============================================================================

def _select_dual_basin_inits(stage2_summary: Mapping[str, Any], M_14: np.ndarray, names_14: Sequence[str]) -> Tuple[Tuple[str, str], Tuple[str, str]]:
    """
    Returns `((self_init_name, self_basin), (cross_init_name, cross_basin))` guaranteeing
    strictly different basins for `exp_r14_self` and `exp_r14_cross`.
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

    # Prefer highest-weight active defender from a strictly different basin
    cross_name: Optional[str] = None
    for nm, _w in active_sorted[1:]:
        if BASIN_MAP.get(nm, nm) != self_basin:
            cross_name = nm
            break

    # Fallback: strongest orthogonal vetted main by mean H2H WR vs the 14-member pool
    if cross_name is None:
        name_to_idx = {nm: i for i, nm in enumerate(names_14)}
        cands = [nm for nm in eligible_names if BASIN_MAP.get(nm, nm) != self_basin]
        if not cands:
            cands = [nm for nm in eligible_names if nm != self_name]
        best_nm = max(cands, key=lambda nm: float(np.mean(M_14[name_to_idx[nm]])))
        cross_name = best_nm

    cross_basin = BASIN_MAP.get(cross_name, cross_name)
    assert cross_name != self_name, f"Dual-basin init collision: {self_name}"
    return (self_name, self_basin), (cross_name, cross_basin)


def run_stage3() -> Dict[str, Any]:
    if _is_done("stage3_eval_end"):
        _log("[Stage 3] Already completed (.done_stage3_eval_end.json found); loading.")
        return _read_json(LOG_ROOT / "stage3_summary.json")

    _log("=== STAGE 3: Dual-Basin 85.2M Strict --mode 0 Offside Exploiters + 29-Pair H2H + End deploy_minimax ===")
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
        f"exp_r14_self <- {self_init} (basin={self_basin}), "
        f"exp_r14_cross <- {cross_init} (basin={cross_basin})"
    )

    exp_specs = [
        {"name": "exp_r14_self", "seed": 1851, "init_from": self_init, "init_basin": self_basin},
        {"name": "exp_r14_cross", "seed": 1852, "init_from": cross_init, "init_basin": cross_basin},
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
            "tier": "gen5_exploiter",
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
    _eval_h2h_missing_pairs_gpu(end_pop, cache, sim_hash, tag_prefix="end_exp", seed_base=143500)

    # Evaluate both exploiters against Stage-0D DfaReferenceBot (400g Offside)
    EXP_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    exp_dfa = _eval_dfa_ref_batch(
        exp_entries,
        EXP_EVAL_DIR / "exp_r14_dfa_ref_400g.json",
        EXP_EVAL_DIR / "exp_r14_dfa_ref_400g.md",
        games=400,
        seed=143900,
    )
    for er in exp_entries:
        _store_dfa_ref_in_cache(cache, er["sha256"], dfa_sha, sim_hash, exp_dfa[er["name"]])

    # Compute paired-by-seed 95% bootstrap CIs vs Post-Main deploy_minimax
    dm_pm_weights = s2["deploy_minimax_post_main"]["weights_by_name"]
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
            seed=14399 + e_local_idx,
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
            "mixture_wr_pct": mix_eval["mixture_wr_pct"],
            "mixture_boot_ci95": [mix_eval["ci_lo_pct"], mix_eval["ci_hi_pct"]],
            "ci_method": mix_eval["ci_method"],
            "gen5_mains_wr_pct": {
                m["name"]: per_opp_detail[m["name"]]["wr_pct"] for m in GEN5_MAINS
            },
            "per_opponent": per_opp_detail,
            "dfa_ref_stage0d_offside": {
                "wdl": f"{dfa_bd['wins']}-{dfa_bd['draws']}-{dfa_bd['losses']}",
                "wr_pct": dfa_bd["wr_pct"],
                "ci95": [dfa_bd["ci_lo_pct"], dfa_bd["ci_hi_pct"]],
                "avg_round": dfa_bd["avg_round"],
            },
        }
        _log(
            f"[Stage 3 MIXTURE] {ename} vs Post-Main deploy_minimax: "
            f"{mix_eval['mixture_wr_pct']:.2f}% (paired 95% CI [{mix_eval['ci_lo_pct']:.2f}%, {mix_eval['ci_hi_pct']:.2f}%]) | "
            f"DfaRef-0D={dfa_bd['wr_pct']:.2f}%"
        )

    # Exploiter H2H
    exp_h2h_cell = cells_16[(14, 15)]

    # Solve Post-Admission End deploy_minimax over all 16 neural members
    elig_16 = [i for i, e in enumerate(end_pop) if bool(e.get("eligible_for_deploy_minimax", False))]
    dm_end = solve_restricted_minimax_deploy(M_16, eligible_indices=elig_16, names=names_16)
    qre_16_008 = solve_qre_equilibrium(M_16, tau=0.08)
    qre_16_012 = solve_qre_equilibrium(M_16, tau=0.12)
    blended_next = solve_blended_train_meta(
        M_16,
        names_16,
        [bool(e.get("eligible_for_deploy_minimax", False)) for e in end_pop],
        dual_weight=0.70,
        qre_tau=0.12,
        min_floor=0.01,
    )

    paths_16 = {e["name"]: e["league_path"] for e in end_pop}
    roles_16 = {e["name"]: e["role"] for e in end_pop}
    end_json = LOG_ROOT / "payoff_end_deploy_minimax.json"
    export_v5_payoff_json(
        end_json,
        names_16,
        dm_end["weights"],
        M_16,
        meta={
            "phase": "r14_end_deploy_minimax",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": "deploy_minimax_simplex_lp",
            "paths": paths_16,
            "roles": roles_16,
            "cells": cells_16,
            "deploy_qre_16_tau008": qre_16_008.to_dict(names_16),
            "deploy_qre_16_tau012": qre_16_012.to_dict(names_16),
            "next_gen_blended_train_meta": {
                "solver": blended_next["solver"],
                "weights": {k: round(float(v), 6) for k, v in blended_next["weights_by_name"].items()},
                "q_star": {k: round(float(v), 6) for k, v in blended_next["q_star_by_name"].items()},
            },
        },
        deploy_minimax=dm_end,
    )
    _log(
        f"[Stage 3 END deploy_minimax] minimax_attacker_wr={100.0 * dm_end['minimax_attacker_wr']:.2f}% "
        f"(target <=65%, worst={dm_end['worst_attacker_name']}, eff_supp={dm_end['eff_support']:.3f}): "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm_end["weights_by_name"].items() if v > 1e-4)
    )
    _log(
        "[Stage 3 END dual attacker q*] "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm_end["attacker_weights_by_name"].items() if v > 1e-4)
    )

    # Export & CPU-verify deploy_bundle_end.json
    bundle_end = LOG_ROOT / "deploy_bundle_end.json"
    _run_cmd(
        [
            PY_EXE, "scripts/export_deploy_bundle.py",
            "--payoff-json", str(end_json),
            "--out", str(bundle_end),
            "--min-weight", "1e-4",
            "--verify-load-cpu",
        ],
        desc="Export & verify-load-cpu deploy_bundle_end.json",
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
        "deploy_minimax_end": {
            "solver": dm_end["solver"],
            "minimax_attacker_wr_pct": round(100.0 * dm_end["minimax_attacker_wr"], 4),
            "dual_value_pct": round(100.0 * dm_end["dual_value"], 4),
            "worst_attacker_name": dm_end["worst_attacker_name"],
            "eff_support": round(float(dm_end["eff_support"]), 6),
            "eligible_names": dm_end["eligible_names"],
            "weights_by_name": {k: round(float(v), 8) for k, v in dm_end["weights_by_name"].items()},
            "attacker_weights_by_name": {k: round(float(v), 8) for k, v in dm_end["attacker_weights_by_name"].items()},
            "attacker_wr_by_name": {k: round(100.0 * float(v), 3) for k, v in dm_end["attacker_wr_by_name"].items()},
        },
        "deploy_bundle_end": bundle_end.as_posix(),
    }
    _write_json_atomic(LOG_ROOT / "stage3_summary.json", summary)
    _mark_done("stage3_eval_end", {"elapsed_s": summary["elapsed_s"], "end_minimax_wr_pct": summary["deploy_minimax_end"]["minimax_attacker_wr_pct"]})
    _log(f"=== STAGE 3 COMPLETE ({summary['elapsed_s']:.1f}s) ===")
    return summary


# =============================================================================
# Stage 4 — Full 6-Dimension + Zero-Leakage OOD25 + True Game-Sampled Ensembles Audit
# =============================================================================

def run_stage4() -> Dict[str, Any]:
    _log("=== STAGE 4: Full 6-Dimension + Zero-Leakage OOD25 + True Game-Sampled deploy_minimax Audit ===")
    t0 = time.perf_counter()
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    # Individual resumable audit jobs so zero GPU eval work is ever lost
    jobs: List[Dict[str, Any]] = [
        {"tag": "r14_s1_gen", "mode": "ckpt", "spec": f"r14_s1_gen={END_LEAGUE_DIR / 'r14_s1_gen.pt'}"},
        {"tag": "r14_s2_jugg", "mode": "ckpt", "spec": f"r14_s2_jugg={END_LEAGUE_DIR / 'r14_s2_jugg.pt'}"},
        {"tag": "r14_s3_tempo", "mode": "ckpt", "spec": f"r14_s3_tempo={END_LEAGUE_DIR / 'r14_s3_tempo.pt'}"},
        {"tag": "r14_s4_early", "mode": "ckpt", "spec": f"r14_s4_early={END_LEAGUE_DIR / 'r14_s4_early.pt'}"},
        {"tag": "exp_r14_self", "mode": "ckpt", "spec": f"exp_r14_self={END_LEAGUE_DIR / 'exp_r14_self.pt'}"},
        {"tag": "exp_r14_cross", "mode": "ckpt", "spec": f"exp_r14_cross={END_LEAGUE_DIR / 'exp_r14_cross.pt'}"},
        {"tag": "r13_s1_gen_rebaseline", "mode": "ckpt", "spec": f"r13_s1_gen={END_LEAGUE_DIR / 'r13_s1_gen.pt'}"},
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
    ]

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
            "--seed", "144001",
            "--out-json", str(out_j),
            "--out-md", str(out_m),
        ]
        if j["mode"] == "ckpt":
            cmd.extend(["--ckpts", j["spec"]])
        else:
            cmd.extend(["--ensemble-json", j["json"], "--ensemble-label", j["label"]])

        t_j = time.perf_counter()
        _run_cmd(cmd, desc=f"Stage-4 Full 6-Dim+OOD25 Audit: {tag}")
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
    ap = argparse.ArgumentParser(description="R14 (Gen 5) 4-Main Orthogonal QRE-PSRO GPU Campaign")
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

    _log(f"[R14 CAMPAIGN EXIT] stage={st} total_wall={time.perf_counter() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
