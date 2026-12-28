"""
R17 (Gen 8) 2-Round Mini-PSRO Unified QRE-PSRO GPU Campaign Orchestrator (`scripts/run_r17_gen8.py`).

100% resumable via per-stage `.done_*.json` markers under `logs/r17_gen8/` and cached H2H payoff reuse.
Pure RL only (`--shaping 0.0`, `--search-every 0`, `--sim2real`, `--no-dual-selfplay`, 0% map leakage into OOD25).

Stages:
  - Stage 0   : Strictly lossless K=13 seed pool (imports all 78/78 cached pairs from R16 -> 0.0000 pp LP loss
                vs 20x20 R16 End 72.3945%), seed baselines vs R17 BRF/ZOMG DfaRef (mode=26, 400g) &
                standalone R13AllOutPunisherBot (mode=32, 400g + J13 forensics), capped & anchored
                `train_meta_pre_main.json` (`exp_r16_self + exp_r16_cross >= 0.52`).
  - Stage 1   : Round 1 (Wave A) — 4 unified D_map=48 Gen-8 mains (`r17_s1_gen`, `r17_s2_jugg_def`,
                `r17_s3_tempo_jugg`, `r17_s4_jugg_macro`) with `--pfsp-k-sim 4 --pfsp-switch-every 3`,
                verified `[V5-PFSP] Startup K_sim=4 slots:`, zero-leakage M=32 pools (`R17_POOL_GEN_24`,
                `R17_POOL_SPEC_16`), `mode=31` / `mode=30` with R13AllOutPunisherBot.
  - Stage 1.5 : Decoupled Offside Route Vetting (+ conditional 150u `mode=31` auto-polish safety valve,
                non-regressing overwrite only) + `mode=32` 200g diagnostic; 58 new Wave-A 400g mirrored
                Offside H2H pairs (17x17 matrix); Strict Two-Part `jugg_r13_def` Classification;
                Wave-A Asymmetric Hard-Basin `deploy_minimax` (`hard_basins=("jugg_r13_def",)`,
                `jugg_r13_def >= 0.25`, other active basins `>= 0.08`, `max_penalty_pp=8.0`);
                2 fast Round-1 mini-exploiters (`exp_r17a_self`, `exp_r17a_cross`, 350u = 45.9M each,
                strict `--mode 0 --pfsp-k-sim 4 --pfsp-switch-every 3`); 35 new H2H pairs (19x19 matrix)
                + DfaRef + mode=32.
  - Stage 2   : Round 2 (Wave B) — Admit `exp_r17a_self`/`exp_r17a_cross` into 19-member `wave_b_league/`,
                solve `train_meta_wave_b.json` (explicit floors: `exp_r17a_self:0.25`, `exp_r17a_cross:0.25`,
                `exp_r16_self:0.10`, `exp_r16_cross:0.10`, `r12_s1:0.06`, `r16_s3_tempo:0.06`, `single_cap=0.28`);
                train 2 orthogonal 800u Counter-Mains (`r17_s5_counter_jugg`, `r17_s6_counter_tempo`, `mode=30`);
                decoupled vetting (+ conditional 150u `mode=31` polish), 39 new H2H pairs (21x21 matrix),
                2-part `jugg_r13_def` classification.
  - Stage 3   : Post-Wave-B Asymmetric Hard-Basin `deploy_minimax` (`hard_basins=("jugg_r13_def",)`,
                `jugg_r13_def >= 0.20`, other active basins `>= 0.06`, `max_penalty_pp=8.5`) +
                `deploy_bundle_post_main.json` (`--verify-load-cpu`);
                Fresh 85.2M (650u) Dual-Basin Audit Exploiters (`exp_r17_self`, `exp_r17_cross`, strict `--mode 0`);
                43 new H2H pairs (23x23 End matrix) + exact paired-bootstrap W-D-L vs Post-Wave-B mixture;
                Official R17 End `deploy_minimax` (Exact LP + Asymmetric Hard-Basin LP);
                CPU-verified `deploy_bundle_offside.json`, `deploy_bundle_multimap.json` (strict incumbent
                protection vs `r16_s1_gen`), and `deploy_router.json` (`v5_deploy_router_v1`).
  - Stage 4   : Full 6-Dimension + Zero-Leakage OOD25 + Exact Mirror-Balanced Forks + True Game-Sampled
                Unified Ensemble Audits (including true game-sampled Offside portfolio vs `exp_r17_self`/`exp_r17_cross`)
                + 20g Forensics (`scripts/forensics_matchup.py`).

Usage:
  .venv/Scripts/python.exe scripts/run_r17_gen8.py --stage all
  .venv/Scripts/python.exe scripts/run_r17_gen8.py --stage 0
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
from rl.cand_map_summary import build_cand_map_summary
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
    NUM_TOWER_SLOTS,
    OWN_TOWERS_END,
    OWN_TOWERS_START,
    TOWER_FEAT_DIM,
    V5_MASK_VERSION,
    V5_NUM_PTR_TYPES,
    V5_NUM_TYPES,
    V5_OBS_DIM,
    V5_ORACLE_K_DEFAULT,
    _make_bit_masks_16,
    _make_bit_masks_24,
    _make_bit_masks_64,
    act_v5_batch,
    apply_sim2real_obs_mask,
    build_sim2real_obs_mask,
)
from scripts.eval_v5_scoreboard import (
    _load_v5_for_eval,
    evaluate_v5_h2h_pair,
    evaluate_v5_vs_bot,
)


# =============================================================================
# Campaign Constants & Paths
# =============================================================================

PY_EXE = sys.executable
EXPECTED_SIM_HASH = "1978f5d76379096deb806be6d4bd4d9ad12676d44e38e1c998e270b089ddc7e7"
DATA_DIR = "data"
OFFSIDE_MAP = "data/maps/offside.toml"
BLOON_CIRCLES_MAP = "data/maps/bloon_circles.toml"
FORK_ARCHIVE_TRAIN = "data/fork_archives/offside_v2026_4_r16_28_train.btdbarch"
V4_SPARRING_DIR = "checkpoints_v5_nash_psro_r8/v4_sparring_pool"

R16_PAYOFF_CACHE = Path("logs/r16_gen7/payoff_cache.json")
R16_END_LEAGUE = Path("checkpoints_r16_gen7/end_league")

CKPT_ROOT = Path("checkpoints_r17_gen8")
SEED_POOL_DIR = CKPT_ROOT / "seed_pool"
WAVE_A_LEAGUE_DIR = CKPT_ROOT / "wave_a_league"
WAVE_B_LEAGUE_DIR = CKPT_ROOT / "wave_b_league"
POST_WAVE_B_LEAGUE_DIR = CKPT_ROOT / "post_wave_b_league"
END_LEAGUE_DIR = CKPT_ROOT / "end_league"

LOG_ROOT = Path("logs/r17_gen8")
PAIR_EVAL_DIR = LOG_ROOT / "pair_evals"
VETTING_DIR = LOG_ROOT / "vetting"
EXP_EVAL_DIR = LOG_ROOT / "exp_evals"
AUDIT_DIR = LOG_ROOT / "audit"
FORENSICS_DIR = LOG_ROOT / "forensics"
R13_DIAG_DIR = LOG_ROOT / "r13_diagnostics"
PAYOFF_CACHE_PATH = LOG_ROOT / "payoff_cache.json"

H2H_GAMES = 400
H2H_SEED_START = 110001
H2H_SEED_END = 110200  # exact R13/R14/R15/R16 cache key for 0 redundant evals on imported pairs
H2H_BATCH_SIZE = 256
H2H_FRAME_SKIP = 6
H2H_MAX_TICKS = 20000

# Stage 0 capped & anchored train_meta parameters
STAGE0_DUAL_WEIGHT = 0.50
STAGE0_QRE_TAU = 0.14
STAGE0_SINGLE_CAP = 0.30
STAGE0_MIN_FLOOR = 0.015
STAGE0_EXPLICIT_FLOORS: Dict[str, float] = {
    "exp_r16_self": 0.27,
    "exp_r16_cross": 0.25,
    "r16_s3_tempo": 0.09,
    "r12_s1": 0.08,
    "exp_r15_cross": 0.07,
    "r16_s2_moab": 0.06,
}

# Round 1.5 Wave-A Asymmetric Hard-Basin deploy_minimax parameters
WAVE_A_HARD_BASINS: Tuple[str, ...] = ("jugg_r13_def",)
WAVE_A_JUGG_FLOOR = 0.25
WAVE_A_OTHER_BASIN_FLOOR = 0.08
WAVE_A_MAX_PENALTY_PP = 8.0

# Round 2 Wave-B capped & anchored train_meta parameters
WAVE_B_DUAL_WEIGHT = 0.50
WAVE_B_QRE_TAU = 0.14
WAVE_B_SINGLE_CAP = 0.28
WAVE_B_REQ_MIN_FLOOR = 0.015
WAVE_B_EXPLICIT_FLOORS: Dict[str, float] = {
    "exp_r17a_self": 0.25,
    "exp_r17a_cross": 0.25,
    "exp_r16_self": 0.10,
    "exp_r16_cross": 0.10,
    "r12_s1": 0.06,
    "r16_s3_tempo": 0.06,
}

# Stage 3 Post-Wave-B Asymmetric Hard-Basin deploy_minimax parameters
POST_WAVE_B_HARD_BASINS: Tuple[str, ...] = ("jugg_r13_def",)
POST_WAVE_B_JUGG_FLOOR = 0.20
POST_WAVE_B_OTHER_BASIN_FLOOR = 0.06
POST_WAVE_B_MAX_PENALTY_PP = 8.5

# Strictly Lossless K=13 Seed Pool (0.0000 pp LP loss vs 20x20 R16 End 72.3945%)
K13_SEEDS: List[Dict[str, Any]] = [
    {"name": "r14_s2_jugg",      "role": "main",      "tier": "r14_jugg_anchor",  "base_basin": "jugg_r13_def",   "source": "checkpoints_r16_gen7/end_league/r14_s2_jugg.pt"},
    {"name": "r16_s6_counter_b", "role": "main",      "tier": "r16_counter_main", "base_basin": "tempo_adaptive", "source": "checkpoints_r16_gen7/end_league/r16_s6_counter_b.pt"},
    {"name": "r15_s3_tempo",     "role": "main",      "tier": "r15_main",         "base_basin": "tempo_adaptive", "source": "checkpoints_r16_gen7/end_league/r15_s3_tempo.pt"},
    {"name": "r16_s1_gen",       "role": "main",      "tier": "r16_main",         "base_basin": "generalist",     "source": "checkpoints_r16_gen7/end_league/r16_s1_gen.pt"},
    {"name": "r15_s1_gen",       "role": "main",      "tier": "r15_main",         "base_basin": "generalist",     "source": "checkpoints_r16_gen7/end_league/r15_s1_gen.pt"},
    {"name": "r16_s2_moab",      "role": "main",      "tier": "r16_main",         "base_basin": "moab_midgame",   "source": "checkpoints_r16_gen7/end_league/r16_s2_moab.pt"},
    {"name": "r16_s3_tempo",     "role": "main",      "tier": "r16_main",         "base_basin": "tempo_adaptive", "source": "checkpoints_r16_gen7/end_league/r16_s3_tempo.pt"},
    {"name": "exp_r16_self",     "role": "exploiter", "tier": "r16_exploiter",    "base_basin": "exp_r16_self",   "source": "checkpoints_r16_gen7/end_league/exp_r16_self.pt"},
    {"name": "exp_r16_cross",    "role": "exploiter", "tier": "r16_exploiter",    "base_basin": "exp_r16_cross",  "source": "checkpoints_r16_gen7/end_league/exp_r16_cross.pt"},
    {"name": "exp_r14_end_diag", "role": "exploiter", "tier": "r14_diag_anchor",  "base_basin": "diag",           "source": "checkpoints_r16_gen7/end_league/exp_r14_end_diag.pt"},
    {"name": "exp_r16a_cross",   "role": "exploiter", "tier": "r16a_exploiter",   "base_basin": "exp_r16a_cross", "source": "checkpoints_r16_gen7/end_league/exp_r16a_cross.pt"},
    {"name": "r12_s1",           "role": "main",      "tier": "r12_anchor",       "base_basin": "early_rush",     "source": "checkpoints_r16_gen7/end_league/r12_s1.pt"},
    {"name": "exp_r15_cross",    "role": "exploiter", "tier": "r15_exploiter",    "base_basin": "exp_r15_cross",  "source": "checkpoints_r16_gen7/end_league/exp_r15_cross.pt"},
]

SEED_KEY_BASELINE_NAMES: Tuple[str, ...] = (
    "r16_s1_gen",
    "r14_s2_jugg",
    "r16_s6_counter_b",
    "r16_s3_tempo",
    "r16_s2_moab",
    "r15_s3_tempo",
    "r15_s1_gen",
    "r12_s1",
)

# Exact Zero-Leakage M=32 Map Pools (verified against OOD25 via assert_zero_leakage)
# R17_POOL_GEN_24: 8x offside + 24 peers = 32 slots (excludes short ms48 clones hot_tub, blastapopoulos, shallow_river)
R17_POOL_GEN_24_PEERS: Tuple[str, ...] = (
    "roadblock", "roadblock", "vortex", "vortex", "marsh", "mondrian",
    "concrete_alley", "in_ruins", "bloonarius", "riverside", "area_52", "snowfall",
    "patch", "water_hazard", "inlets", "park", "dreadbloon", "lily_pads",
    "swamp", "sprinkler", "shapes", "pinball_wizard", "ghostly_coast", "a_game",
)
# R17_POOL_SPEC_16: 16x offside + 16 peers = 32 slots
R17_POOL_SPEC_16_PEERS: Tuple[str, ...] = (
    "roadblock", "vortex", "marsh", "mondrian", "concrete_alley", "water_hazard",
    "dreadbloon", "inlets", "in_ruins", "a_game", "sprinkler", "ghostly_coast",
    "patch", "shapes", "bloonarius", "pinball_wizard",
)
R17_POOL_POLISH_20_PEERS: Tuple[str, ...] = R17_POOL_GEN_24_PEERS[:20]

# Round 1 (Wave A): 4 Unified D_map=48 Gen-8 Mains
WAVE_A_MAINS: List[Dict[str, Any]] = [
    {
        "name": "r17_s1_gen",
        "default_basin": "generalist",
        "force_non_jugg_basin": True,  # generalist always remains in generalist basin
        "seed": 3001,
        "init_seed_name": "r16_s1_gen",
        "mode": 31,
        "updates": 1200,
        "lr": "1.4e-4",
        "lr_end": "1.5e-5",
        "ent_coef": "0.0040",
        "ent_coef_end": "0.0012",
        "v4_frac": 0.10,
        "league_frac": 0.68,
        "fork_prob": 0.22,
        "fork_prob_end": 0.14,
        "offside_copies": 8,
        "peer_slugs": R17_POOL_GEN_24_PEERS,
    },
    {
        "name": "r17_s2_jugg_def",
        "default_basin": "moab_midgame",  # enters jugg_r13_def ONLY if it passes 2-part proof!
        "force_non_jugg_basin": False,
        "seed": 3002,
        "init_seed_name": "r14_s2_jugg",
        "mode": 30,
        "updates": 1200,
        "lr": "1.6e-4",
        "lr_end": "1.8e-5",
        "ent_coef": "0.0035",
        "ent_coef_end": "0.0012",
        "v4_frac": 0.08,
        "league_frac": 0.86,
        "fork_prob": 0.10,
        "fork_prob_end": -1.0,
        "offside_copies": 16,
        "peer_slugs": R17_POOL_SPEC_16_PEERS,
    },
    {
        "name": "r17_s3_tempo_jugg",
        "default_basin": "tempo_adaptive",
        "force_non_jugg_basin": False,
        "seed": 3003,
        "init_seed_name": "r16_s3_tempo",
        "mode": 30,
        "updates": 1000,
        "lr": "1.8e-4",
        "lr_end": "2.0e-5",
        "ent_coef": "0.0040",
        "ent_coef_end": "0.0014",
        "v4_frac": 0.08,
        "league_frac": 0.86,
        "fork_prob": 0.10,
        "fork_prob_end": -1.0,
        "offside_copies": 16,
        "peer_slugs": R17_POOL_SPEC_16_PEERS,
    },
    {
        "name": "r17_s4_jugg_macro",
        "default_basin": "moab_midgame",
        "force_non_jugg_basin": False,
        "seed": 3004,
        "init_seed_name": "r14_s2_jugg",
        "mode": 30,
        "updates": 1000,
        "lr": "2.0e-4",
        "lr_end": "2.0e-5",
        "ent_coef": "0.0045",
        "ent_coef_end": "0.0015",
        "v4_frac": 0.08,
        "league_frac": 0.84,
        "fork_prob": 0.14,
        "fork_prob_end": -1.0,
        "offside_copies": 16,
        "peer_slugs": R17_POOL_SPEC_16_PEERS,
    },
]


# =============================================================================
# Core Helpers
# =============================================================================

def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _log(msg: str) -> None:
    line = f"[{_utc_now()}][R17-Gen8] {msg}"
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


def _verify_offside_sim_hash() -> str:
    h = str(btdb_env.sim_hash(DATA_DIR, [OFFSIDE_MAP]))
    if h != EXPECTED_SIM_HASH:
        raise RuntimeError(f"sim_hash mismatch: got {h}, expected {EXPECTED_SIM_HASH}")
    return h


def _dfa_ref_sha(sim_hash: str) -> str:
    return f"rust_bot:dfa_ref_r17_gen8:{sim_hash}"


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


def _import_r16_pairs(
    entries: Sequence[Mapping[str, Any]],
    r16_cache: PayoffMatrixCache,
    r17_cache: PayoffMatrixCache,
    sim_hash: str,
) -> int:
    shas = [str(e["sha256"]) for e in entries]
    imported = 0
    for i in range(len(entries)):
        for j in range(i + 1, len(entries)):
            sha_i, sha_j = shas[i], shas[j]
            if r17_cache.has(sha_i, sha_j, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END):
                continue
            rec_ij = r16_cache.get(sha_i, sha_j, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            rec_ji = r16_cache.get(sha_j, sha_i, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
            if rec_ij is not None and rec_ji is not None:
                r17_cache.put_symmetric_pair(
                    sha_i, sha_j, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END,
                    rec_ij, rec_ji, auto_save=False,
                )
                imported += 1
    r17_cache.save()
    return imported


def _eval_h2h_missing_pairs_gpu(
    population: Sequence[Mapping[str, Any]],
    cache: PayoffMatrixCache,
    sim_hash: str,
    *,
    tag_prefix: str,
    seed_base: int = 170000,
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
    seed: int = 170500,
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
        desc=f"R17 BRF/ZOMG DfaRef mode=26 ({games}g) for {len(members)} ckpts",
    )
    data = _read_json(out_json)
    out: Dict[str, Dict[str, Any]] = {}
    for mem, ck_rec in zip(members, data["checkpoints"]):
        out[str(mem["name"])] = ck_rec["bots"]["DfaReferenceBot"]
    return out


def _eval_mode32_punisher_gpu(
    ckpt_path: Path,
    *,
    n_games: int = 200,
    seed: int = 170700,
    sim_hash: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evaluates a checkpoint on Offside vs standalone `R13AllOutPunisherBot` (`mode=32`)
    AND measures exact live Juggernaut / Lead-popping telemetry at R13 (`J13_mode32`,
    `ZERO_LEAD_POP_mode32`) in a single GPU-batched pass.
    """
    sh = sim_hash or _verify_offside_sim_hash()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    sim2real_mask = build_sim2real_obs_mask(int(V5_OBS_DIM), device, amp_dtype)
    model, meta = _load_v5_for_eval(
        ckpt_path,
        device,
        amp_dtype,
        strategy_z="",
        expected_sim_hash=sh,
        allow_hash_mismatch=True,
    )

    eff_batch = min(int(H2H_BATCH_SIZE), int(n_games))
    env_seed = (int(seed) * 1000003 + 32 * 97 + 1) & 0xFFFFFFFFFFFFFFFF
    env = btdb_env.VecOffsideEnv(
        DATA_DIR, eff_batch, H2H_FRAME_SKIP, H2H_MAX_TICKS, 32, 0.0, False, [OFFSIDE_MAP], 0, True, False, env_seed
    )
    if bool(meta.get("disable_reserve", False)):
        env.set_disable_reserve(True)
    if bool(meta.get("wait1_only", False)):
        env.set_wait1_only(True)

    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)

    wins = draws = losses = 0
    rounds_list: List[int] = []
    j_entry_list: List[bool] = []
    j_end13_list: List[bool] = []
    lead_end13_list: List[bool] = []

    with torch.no_grad():
        cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
        cf_g = torch.from_numpy(cf_np).to(device, dtype=amp_dtype)
        ms_g = build_cand_map_summary(cf_g).to(device, dtype=amp_dtype)
        ok_g = model.encode_oracle_static_keys(cf_g)
        cxy_g = torch.from_numpy(cxy_np).to(device, dtype=torch.float32)

        obs_np = np.empty((eff_batch, V5_OBS_DIM), dtype=np.uint16)
        tm_np = np.empty((eff_batch, V5_NUM_TYPES), dtype=np.bool_)
        pm_np = np.empty((eff_batch, V5_NUM_PTR_TYPES), dtype=np.uint32)
        cand_np = np.empty((eff_batch, 3, 2), dtype=np.uint64)
        rew_np = np.empty((eff_batch,), dtype=np.float32)
        done_np = np.empty((eff_batch,), dtype=np.float32)
        rnd_np = np.empty((eff_batch,), dtype=np.int32)
        win_np = np.empty((eff_batch,), dtype=np.int32)
        aw_np = np.ones((eff_batch,), dtype=np.uint8)
        dt_np = np.ones((eff_batch,), dtype=np.uint8)
        mids_np = np.empty((eff_batch,), dtype=np.int64)

        remaining = int(n_games)
        max_steps = (H2H_MAX_TICKS // H2H_FRAME_SKIP) + 16
        while remaining > 0:
            take = min(eff_batch, remaining)
            env.reset_v5_into_bf16(
                obs_np, tm_np, pm_np,
                place_mode="oracle_ptr",
                cand_bits_p0=cand_np,
                map_ids=mids_np,
            )
            aw_np.fill(1)
            h = model.init_hidden(eff_batch, device, dtype=amp_dtype)
            fin = np.zeros(eff_batch, dtype=bool)
            if take < eff_batch:
                fin[take:] = True
            seen_r13 = np.zeros(eff_batch, dtype=bool)
            j_entry = np.zeros(eff_batch, dtype=bool)
            rec_r14 = np.zeros(eff_batch, dtype=bool)
            j_end13 = np.zeros(eff_batch, dtype=bool)
            l_end13 = np.zeros(eff_batch, dtype=bool)

            for _ in range(max_steps):
                obs_g = torch.from_numpy(obs_np).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                cur_r = np.rint(obs_g[:, 0].float().cpu().numpy() * 40.0).astype(np.int32)
                tw = obs_g[:, OWN_TOWERS_START:OWN_TOWERS_END].view(eff_batch, NUM_TOWER_SLOTS, TOWER_FEAT_DIM).float()
                pres = tw[..., 0] > 0.5
                is_dart = tw[..., 1] > 0.5
                is_ace = tw[..., 3] > 0.5
                p1 = torch.round(tw[..., 6] * 4.0).to(torch.int32)
                j_cnt = (pres & is_dart & (p1 >= 4)).sum(dim=1).cpu().numpy()
                l_cnt = (pres & (is_dart | is_ace) & (p1 >= 4)).sum(dim=1).cpu().numpy()

                act = ~fin
                first13 = act & (~seen_r13) & (cur_r >= 13)
                j_entry[first13] = j_cnt[first13] >= 1
                seen_r13 |= first13
                first14 = act & (~rec_r14) & (cur_r >= 14)
                j_end13[first14] = j_cnt[first14] >= 1
                l_end13[first14] = l_cnt[first14] >= 1
                rec_r14 |= first14

                out = act_v5_batch(
                    model=model,
                    env=env,
                    player_idx=0,
                    env_indices_np=None,
                    obs_actor_gpu=apply_sim2real_obs_mask(obs_g, sim2real_mask),
                    obs_priv_gpu=None,
                    tmask_gpu=torch.from_numpy(tm_np).to(device, non_blocking=True),
                    pmask_gpu=torch.from_numpy(pm_np.view(np.int32)).to(device, non_blocking=True),
                    place_bits_gpu=torch.from_numpy(cand_np.view(np.int64)).to(device, non_blocking=True),
                    map_ids_gpu=torch.from_numpy(mids_np).to(device, non_blocking=True),
                    awake_mask_gpu=torch.from_numpy(aw_np > 0).to(device, non_blocking=True),
                    h=h,
                    hc=None,
                    bit_masks_64=bm64,
                    bit_masks_24=bm24,
                    bit_masks_16=bm16,
                    oracle_static_keys=ok_g,
                    oracle_cand_xy=cxy_g,
                    static_map_grid=None,
                    map_summaries=ms_g,
                    greedy=False,
                    compute_logp=False,
                    amp_dtype=amp_dtype,
                )
                h = out["h"]
                env.step_v5_into_bf16(
                    out["at_np"], out["arg1_np"], out["arg2_np"],
                    None, None, None,
                    obs_np, tm_np, pm_np,
                    rew_np, done_np, rnd_np, win_np, aw_np, dt_np,
                    place_mode="oracle_ptr",
                    cand_bits_p0=cand_np,
                    map_ids=mids_np,
                )
                dm = done_np > 0.5
                if dm.any():
                    jd = dm & (~fin)
                    for i in np.flatnonzero(jd):
                        if not rec_r14[i]:
                            j_end13[i] = j_cnt[i] >= 1
                            l_end13[i] = l_cnt[i] >= 1
                            rec_r14[i] = True
                        fin[i] = True
                        rounds_list.append(int(rnd_np[i]))
                        j_entry_list.append(bool(j_entry[i]))
                        j_end13_list.append(bool(j_end13[i]))
                        lead_end13_list.append(bool(l_end13[i]))
                        if int(win_np[i]) > 0:
                            wins += 1
                        elif int(win_np[i]) < 0:
                            losses += 1
                        else:
                            draws += 1
                    h[:, torch.from_numpy(dm).to(device), :] = 0.0
                if fin.all():
                    break
            remaining -= take

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    n = max(1, wins + draws + losses)
    wr, lo, hi = wilson_ci(wins + 0.5 * draws, n)
    j13_end = float(np.mean(j_end13_list)) if j_end13_list else 0.0
    l13_end = float(np.mean(lead_end13_list)) if lead_end13_list else 0.0
    j13_ent = float(np.mean(j_entry_list)) if j_entry_list else 0.0
    r_arr = np.asarray(rounds_list, dtype=np.float64) if rounds_list else np.zeros((1,))
    return {
        "completed": int(wins + draws + losses),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "wdl": f"{wins}-{draws}-{losses}",
        "wr_pct": round(100.0 * wr, 3),
        "ci_lo_pct": round(100.0 * lo, 3),
        "ci_hi_pct": round(100.0 * hi, 3),
        "avg_round": round(float(np.mean(r_arr)), 2),
        "r18_pct": round(100.0 * float(np.mean(r_arr >= 18.0)), 2),
        "r20_pct": round(100.0 * float(np.mean(r_arr >= 20.0)), 2),
        "j13_entry": round(j13_ent, 4),
        "j13_end13": round(j13_end, 4),
        "zero_lead_pop_end13": round(1.0 - l13_end, 4),
    }


def _eval_j13_vs_r16_exploiters_gpu(
    cand_path: Path,
    exp_self_path: Path,
    exp_cross_path: Path,
    *,
    n_games_each: int = 64,
    seed: int = 170800,
    sim_hash: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Measures exact R13 Juggernaut retention (`J13_end13`, `ZERO_LEAD_POP`) for `cand_path`
    against BOTH `exp_r16_self` and `exp_r16_cross` (mirrored P0+P1, `n_games_each` per opponent).
    Captures whether the candidate RETAINS a live Juggernaut through R13 (never selling it
    off at R13 like `r16_s6_counter_b` did!).
    """
    sh = sim_hash or _verify_offside_sim_hash()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    mask = build_sim2real_obs_mask(int(V5_OBS_DIM), device, amp_dtype)
    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)
    bm16 = _make_bit_masks_16(device)

    ma, meta_a = _load_v5_for_eval(cand_path, device, amp_dtype, expected_sim_hash=sh, allow_hash_mismatch=True)

    def _run_half(mb: Any, meta_b: Mapping[str, Any], cand_is_p0: bool, n_g: int, sd: int) -> Tuple[float, float, float]:
        env = btdb_env.VecOffsideEnv(DATA_DIR, n_g, H2H_FRAME_SKIP, H2H_MAX_TICKS, 0, 0.0, False, [OFFSIDE_MAP], 0, True, False, sd)
        if bool(meta_a.get("disable_reserve", False)) or bool(meta_b.get("disable_reserve", False)):
            env.set_disable_reserve(True)
        m0, m1 = (ma, mb) if cand_is_p0 else (mb, ma)
        with torch.no_grad():
            cf, cxy = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
            cf_g = torch.from_numpy(cf).to(device, dtype=amp_dtype)
            ms_g = build_cand_map_summary(cf_g).to(device, dtype=amp_dtype)
            ok0 = m0.encode_oracle_static_keys(cf_g)
            ok1 = m1.encode_oracle_static_keys(cf_g)
            cxy_g = torch.from_numpy(cxy).to(device, dtype=torch.float32)

            o0 = np.empty((n_g, V5_OBS_DIM), dtype=np.uint16)
            o1 = np.empty((n_g, V5_OBS_DIM), dtype=np.uint16)
            tm0 = np.empty((n_g, V5_NUM_TYPES), dtype=np.bool_)
            tm1 = np.empty((n_g, V5_NUM_TYPES), dtype=np.bool_)
            pm0 = np.empty((n_g, V5_NUM_PTR_TYPES), dtype=np.uint32)
            pm1 = np.empty((n_g, V5_NUM_PTR_TYPES), dtype=np.uint32)
            c0 = np.empty((n_g, 3, 2), dtype=np.uint64)
            c1 = np.empty((n_g, 3, 2), dtype=np.uint64)
            rew = np.empty((n_g,), dtype=np.float32)
            done = np.empty((n_g,), dtype=np.float32)
            rnd = np.empty((n_g,), dtype=np.int32)
            win = np.empty((n_g,), dtype=np.int32)
            aw0 = np.ones((n_g,), dtype=np.uint8)
            aw1 = np.ones((n_g,), dtype=np.uint8)
            dt0 = np.ones((n_g,), dtype=np.uint8)
            dt1 = np.ones((n_g,), dtype=np.uint8)
            mids = np.empty((n_g,), dtype=np.int64)

            env.reset_v5_into_bf16(
                o0, tm0, pm0,
                obs_p1=o1, type_mask_p1=tm1, ptr_mask_p1=pm1,
                place_mode="oracle_ptr", cand_bits_p0=c0, cand_bits_p1=c1, map_ids=mids,
            )
            h0 = m0.init_hidden(n_g, device, dtype=amp_dtype)
            h1 = m1.init_hidden(n_g, device, dtype=amp_dtype)
            fin = np.zeros(n_g, dtype=bool)
            seen_r13 = np.zeros(n_g, dtype=bool)
            j_entry = np.zeros(n_g, dtype=bool)
            rec_r14 = np.zeros(n_g, dtype=bool)
            j_end13 = np.zeros(n_g, dtype=bool)
            l_end13 = np.zeros(n_g, dtype=bool)

            for _ in range((H2H_MAX_TICKS // H2H_FRAME_SKIP) + 16):
                o0_g = torch.from_numpy(o0).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                o1_g = torch.from_numpy(o1).view(torch.bfloat16).to(device, dtype=amp_dtype, non_blocking=True)
                cand_obs_g = o0_g if cand_is_p0 else o1_g
                cur_r = np.rint(cand_obs_g[:, 0].float().cpu().numpy() * 40.0).astype(np.int32)
                tw = cand_obs_g[:, OWN_TOWERS_START:OWN_TOWERS_END].view(n_g, NUM_TOWER_SLOTS, TOWER_FEAT_DIM).float()
                pres = tw[..., 0] > 0.5
                is_dart = tw[..., 1] > 0.5
                is_ace = tw[..., 3] > 0.5
                p1 = torch.round(tw[..., 6] * 4.0).to(torch.int32)
                j_cnt = (pres & is_dart & (p1 >= 4)).sum(dim=1).cpu().numpy()
                l_cnt = (pres & (is_dart | is_ace) & (p1 >= 4)).sum(dim=1).cpu().numpy()

                act = ~fin
                f13 = act & (~seen_r13) & (cur_r >= 13)
                j_entry[f13] = j_cnt[f13] >= 1
                seen_r13 |= f13
                f14 = act & (~rec_r14) & (cur_r >= 14)
                j_end13[f14] = j_cnt[f14] >= 1
                l_end13[f14] = l_cnt[f14] >= 1
                rec_r14 |= f14

                out0 = act_v5_batch(
                    model=m0, env=env, player_idx=0, env_indices_np=None,
                    obs_actor_gpu=apply_sim2real_obs_mask(o0_g, mask), obs_priv_gpu=None,
                    tmask_gpu=torch.from_numpy(tm0).to(device, non_blocking=True),
                    pmask_gpu=torch.from_numpy(pm0.view(np.int32)).to(device, non_blocking=True),
                    place_bits_gpu=torch.from_numpy(c0.view(np.int64)).to(device, non_blocking=True),
                    map_ids_gpu=torch.from_numpy(mids).to(device, non_blocking=True),
                    awake_mask_gpu=torch.from_numpy(aw0 > 0).to(device, non_blocking=True),
                    h=h0, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
                    oracle_static_keys=ok0, oracle_cand_xy=cxy_g, static_map_grid=None,
                    map_summaries=ms_g, greedy=False, compute_logp=False, amp_dtype=amp_dtype,
                )
                out1 = act_v5_batch(
                    model=m1, env=env, player_idx=1, env_indices_np=None,
                    obs_actor_gpu=apply_sim2real_obs_mask(o1_g, mask), obs_priv_gpu=None,
                    tmask_gpu=torch.from_numpy(tm1).to(device, non_blocking=True),
                    pmask_gpu=torch.from_numpy(pm1.view(np.int32)).to(device, non_blocking=True),
                    place_bits_gpu=torch.from_numpy(c1.view(np.int64)).to(device, non_blocking=True),
                    map_ids_gpu=torch.from_numpy(mids).to(device, non_blocking=True),
                    awake_mask_gpu=torch.from_numpy(aw1 > 0).to(device, non_blocking=True),
                    h=h1, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=bm16,
                    oracle_static_keys=ok1, oracle_cand_xy=cxy_g, static_map_grid=None,
                    map_summaries=ms_g, greedy=False, compute_logp=False, amp_dtype=amp_dtype,
                )
                h0, h1 = out0["h"], out1["h"]
                env.step_v5_into_bf16(
                    out0["at_np"], out0["arg1_np"], out0["arg2_np"],
                    out1["at_np"], out1["arg1_np"], out1["arg2_np"],
                    o0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
                    obs_p1=o1, type_mask_p1=tm1, ptr_mask_p1=pm1, awake_p1=aw1, dt_p1=dt1,
                    place_mode="oracle_ptr", cand_bits_p0=c0, cand_bits_p1=c1, map_ids=mids,
                )
                dm = done > 0.5
                if dm.any():
                    jd = dm & (~fin)
                    for i in np.flatnonzero(jd):
                        if not rec_r14[i]:
                            j_end13[i] = j_cnt[i] >= 1
                            l_end13[i] = l_cnt[i] >= 1
                            rec_r14[i] = True
                        fin[i] = True
                    h0[:, torch.from_numpy(dm).to(device), :] = 0.0
                    h1[:, torch.from_numpy(dm).to(device), :] = 0.0
                if fin.all() or rec_r14.all():
                    break
        return float(j_entry.mean()), float(j_end13.mean()), float(1.0 - l_end13.mean())

    half = max(16, int(n_games_each) // 2)
    out: Dict[str, Any] = {}
    for k_i, (lbl, opp_p) in enumerate((("vs_exp_r16_self", exp_self_path), ("vs_exp_r16_cross", exp_cross_path))):
        mb, meta_b = _load_v5_for_eval(opp_p, device, amp_dtype, expected_sim_hash=sh, allow_hash_mismatch=True)
        je0, j13_0, zlp0 = _run_half(mb, meta_b, True, half, seed + k_i * 100 + 1)
        je1, j13_1, zlp1 = _run_half(mb, meta_b, False, half, seed + k_i * 100 + 2)
        out[lbl] = {
            "j13_entry": round(0.5 * (je0 + je1), 4),
            "j13_end13": round(0.5 * (j13_0 + j13_1), 4),
            "zero_lead_pop": round(0.5 * (zlp0 + zlp1), 4),
        }
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    j13_min = min(out["vs_exp_r16_self"]["j13_end13"], out["vs_exp_r16_cross"]["j13_end13"])
    j13_mean = 0.5 * (out["vs_exp_r16_self"]["j13_end13"] + out["vs_exp_r16_cross"]["j13_end13"])
    zlp_max = max(out["vs_exp_r16_self"]["zero_lead_pop"], out["vs_exp_r16_cross"]["zero_lead_pop"])
    out["j13_min_end13"] = round(j13_min, 4)
    out["j13_mean_end13"] = round(j13_mean, 4)
    out["zero_lead_pop_max"] = round(zlp_max, 4)
    return out


def _classify_jugg_r13_def_two_part(
    name: str,
    *,
    is_seed: bool,
    default_basin: str,
    force_non_jugg_basin: bool,
    j13_diag: Mapping[str, Any],
    wr_vs_exp_r16_self: float,
    wr_vs_exp_r16_cross: float,
    wr_vs_mode32: float,
) -> Dict[str, Any]:
    """
    Strict Two-Part `jugg_r13_def` Basin Classification:
      - Canonical seed policies keep their R16 archetype basins (so `r16_s2_moab` stays in
        `moab_midgame`, `r14_s2_jugg` stays in `jugg_r13_def`, `r16_s1_gen` stays in `generalist`,
        preventing `r16_s2_moab` from ever stealing the Jugg floor!).
      - For every new Gen-8 main (unless `force_non_jugg_basin=True`, i.e., `r17_s1_gen`):
          (a) Structural proof: `J13 >= 0.80` (`ZERO_LEAD_POP <= 0.20`), using `j13_min_end13`
              across mirrored `exp_r16_self` & `exp_r16_cross` so R13-selling rushers fail.
          (b) Empirical hold proof: `(wr_vs_exp_r16_self >= 0.40 AND wr_vs_exp_r16_cross >= 0.40)`.
              (Also logs `wr_vs_mode32 >= 0.55` for transparency, noting empirically that
              `r16_s2_moab` counter-rushes `mode=32` at 99% while losing 98% to `exp_r16_self/cross`,
              so neural exploiter hold proof is required to prevent floor hijacking.)
    """
    j13_val = float(j13_diag["j13_min_end13"])
    zlp_val = float(j13_diag["zero_lead_pop_max"])
    pass_struct = (j13_val >= 0.80) and (zlp_val <= 0.20)
    pass_hold_neural = (wr_vs_exp_r16_self >= 0.40) and (wr_vs_exp_r16_cross >= 0.40)
    pass_hold_mode32 = wr_vs_mode32 >= 0.55

    if is_seed:
        assigned = default_basin
        reason = f"canonical_seed_basin ({default_basin})"
    elif force_non_jugg_basin:
        assigned = default_basin
        reason = f"dedicated_generalist_basin ({default_basin})"
    elif pass_struct and pass_hold_neural:
        assigned = "jugg_r13_def"
        reason = (
            f"PASSED 2-part jugg_r13_def (J13={j13_val:.3f}>=0.80, ZLP={zlp_val:.3f}<=0.20; "
            f"vs_self={100*wr_vs_exp_r16_self:.1f}%>=40%, vs_cross={100*wr_vs_exp_r16_cross:.1f}%>=40%, "
            f"mode32={100*wr_vs_mode32:.1f}%)"
        )
    else:
        assigned = default_basin
        reason = (
            f"assigned {default_basin} (struct={pass_struct} [J13={j13_val:.3f}, ZLP={zlp_val:.3f}], "
            f"hold_neural={pass_hold_neural} [vs_self={100*wr_vs_exp_r16_self:.1f}%, "
            f"vs_cross={100*wr_vs_exp_r16_cross:.1f}%], mode32={100*wr_vs_mode32:.1f}%)"
        )

    return {
        "name": name,
        "assigned_basin": assigned,
        "default_basin": default_basin,
        "pass_structural_j13": pass_struct,
        "pass_hold_neural": pass_hold_neural,
        "pass_hold_mode32": pass_hold_mode32,
        "j13_min_end13": j13_val,
        "zero_lead_pop_max": zlp_val,
        "wr_vs_exp_r16_self_pct": round(100.0 * wr_vs_exp_r16_self, 2),
        "wr_vs_exp_r16_cross_pct": round(100.0 * wr_vs_exp_r16_cross, 2),
        "wr_vs_mode32_pct": round(100.0 * wr_vs_mode32, 2),
        "reason": reason,
    }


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


def _build_basin_groups_from_pop(population: Sequence[Mapping[str, Any]]) -> Dict[str, List[int]]:
    groups: Dict[str, List[int]] = {}
    for i, e in enumerate(population):
        if not bool(e.get("eligible_for_deploy_minimax", False)):
            continue
        b = str(e.get("basin", "other"))
        groups.setdefault(b, []).append(i)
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
        out["requested_basin_floors"] = {k: round(float(v), 6) for k, v in dm.get("requested_basin_floors", {}).items()}
        out["effective_basin_floors"] = {k: round(float(v), 6) for k, v in dm.get("effective_basin_floors", {}).items()}
        out["hard_basins"] = list(dm.get("hard_basins", []))
        out["hard_basins_exceeded_cap"] = bool(dm.get("hard_basins_exceeded_cap", False))
        out["effective_soft_scale"] = round(float(dm.get("effective_soft_scale", 1.0)), 6)
        out["max_penalty_pp"] = round(float(dm["max_penalty_pp"]), 4)
        out["basin_weights"] = {k: round(float(v), 6) for k, v in dm["basin_weights"].items()}
        out["active_basin_names"] = {k: list(v) for k, v in dm.get("active_basin_names", {}).items()}
        if "diagnostic_note" in dm:
            out["diagnostic_note"] = str(dm["diagnostic_note"])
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


def _select_dual_basin_inits_r17(
    dm_summary: Mapping[str, Any],
    population: Sequence[Mapping[str, Any]],
    M: np.ndarray,
    *,
    prefer_cross_anchor: str = "r12_s1",
) -> Tuple[Tuple[str, str], Tuple[str, str]]:
    """
    Selects dual-basin exploiter initializations:
      - `self_init`: highest-weight active defender in `deploy_minimax`.
      - `cross_init`: `r12_s1` (if distinct basin from `self_init` and present), else
        strongest orthogonal-basin active/eligible policy.
    """
    dm_w = dm_summary["weights_by_name"]
    basin_of = {str(e["name"]): str(e.get("basin", e["name"])) for e in population}
    name_to_idx = {str(e["name"]): i for i, e in enumerate(population)}
    eligible_names = list(dm_summary["eligible_names"])

    active_sorted = sorted(
        [(nm, float(w)) for nm, w in dm_w.items() if float(w) >= 1e-4],
        key=lambda kv: (-kv[1], kv[0]),
    )
    if not active_sorted:
        raise RuntimeError("deploy_minimax has zero active defenders")

    self_name = active_sorted[0][0]
    self_basin = basin_of.get(self_name, self_name)

    cross_name: Optional[str] = None
    if prefer_cross_anchor in basin_of and basin_of[prefer_cross_anchor] != self_basin:
        cross_name = prefer_cross_anchor
    else:
        for nm, _w in active_sorted[1:]:
            if basin_of.get(nm, nm) != self_basin:
                cross_name = nm
                break
        if cross_name is None:
            cands = [nm for nm in eligible_names if basin_of.get(nm, nm) != self_basin]
            if not cands:
                cands = [nm for nm in eligible_names if nm != self_name]
            cross_name = max(cands, key=lambda nm: float(np.mean(M[name_to_idx[nm]])))

    cross_basin = basin_of.get(cross_name, cross_name)
    assert cross_name != self_name, f"Dual-basin init collision: {self_name}"
    return (self_name, self_basin), (cross_name, cross_basin)


def _vet_single_main_decoupled(
    name: str,
    ckpt_path: Path,
    *,
    suffix: str = "",
    seed_offset: int = 0,
    sim_hash: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Runs ALL 5 Decoupled Offside Route Vetting Gates + R17 `mode=32` `R13AllOutPunisherBot` diagnostic:
      1. Offside 2,000g 10-Bot Gauntlet: macro >= 95.0% & min bot >= 80.0%
      2. Offside 400g R17 BRF/ZOMG DfaRef (mode=26): >= 75.0%
      3. Offside 400g mirrored baked_W: >= 99.0%
      4. 3-HO V4 (400g mirr. x 3): mean >= 75.0% & min single V4 >= 65.0%
      5. Decoupled Anti-Collapse Multi-Map Floor: OOD8 >= 80.0% AND OOD9 >= 70.0%
      + Diagnostic: Offside 200g `mode=32` `R13AllOutPunisherBot` (WR + J13)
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
            "--seed", str(172001 + seed_offset),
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

    # 2. Offside 400g R17 BRF/ZOMG DfaReferenceBot (mode=26)
    _run_cmd(
        [
            PY_EXE, "scripts/eval_v5_scoreboard.py",
            "--ckpts", str(ckpt_path),
            "--dfa-ref-only",
            "--games", "400",
            "--batch-size", "256",
            "--sim2real",
            "--allow-hash-mismatch",
            "--seed", str(172101 + seed_offset),
            "--out-json", str(dfa_json),
            "--out-md", str(dfa_md),
        ],
        desc=f"Vet BRF/ZOMG DfaRef mode=26 (400g) {tag}",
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
            "--seed", str(172201 + seed_offset),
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

    # 6. Diagnostic: Offside 200g mode=32 R13AllOutPunisherBot
    m32 = _eval_mode32_punisher_gpu(ckpt_path, n_games=200, seed=172301 + seed_offset, sim_hash=sim_hash)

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
        "mode32_r13_punisher": m32,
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
    pre_elig = bool(pre["eligible_for_deploy_minimax"])
    post_elig = bool(post["eligible_for_deploy_minimax"])
    if pre_elig and not post_elig:
        return False, "rejected: post-polish regressed Offside Route eligibility"
    if not pre_elig and post_elig:
        return True, "accepted: achieved full Offside Route eligibility"
    if pre_elig and post_elig:
        if float(post["ood9_wr_pct"]) > float(pre["ood9_wr_pct"]) + 1e-6:
            return True, f"accepted: preserved eligibility and raised OOD9 ({pre['ood9_wr_pct']:.2f}% -> {post['ood9_wr_pct']:.2f}%)"
        return False, f"rejected: did not improve OOD9 ({pre['ood9_wr_pct']:.2f}% -> {post['ood9_wr_pct']:.2f}%)"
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
    sim_hash: str,
) -> Dict[str, Any]:
    """
    150u `mode=31` auto-polish safety valve (12x offside + 20 peers, v4_frac=0.10,
    league_frac=0.75, lr 8e-5 -> 1e-5, K_sim=4, switch=3). Preserves `pre_polish.pt`
    and ONLY overwrites `latest.pt` if post-polish strictly improves without regressing eligibility.
    """
    main_dir = CKPT_ROOT / name
    latest_pt = main_dir / "latest.pt"
    pre_polish_pt = main_dir / "pre_polish.pt"
    polish_dir = CKPT_ROOT / f"{name}_polish"
    polish_log = LOG_ROOT / f"{name}_polish.log"

    _copy_if_changed(latest_pt, pre_polish_pt)
    map_paths = build_weighted_train_pool(offside_copies=12, peer_slugs=R17_POOL_POLISH_20_PEERS)
    leak = assert_zero_leakage(map_paths)
    assert leak["ok"] and len(map_paths) == 32

    _log(f"[AUTO-POLISH] Triggering 150u mode=31 polish for {name} (saved pre_polish.pt).")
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
            "--mode", "31",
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
        desc=f"Auto-polish mode=31 (150u, K_sim=4, v4=0.10) {name}",
    )

    polished_pt = polish_dir / "latest.pt"
    post_vet = _vet_single_main_decoupled(name, polished_pt, suffix="_polished", seed_offset=50, sim_hash=sim_hash)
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
        "--seed", "174001",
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


def _eval_true_game_sampled_portfolio_vs_ckpt(
    payoff_json_path: Path,
    opponent_ckpt: Path,
    *,
    n_games: int = 400,
    seed: int = 174900,
    sim_hash: Optional[str] = None,
) -> Dict[str, Any]:
    """
    True game-sampled Offside mirrored evaluation of a `deploy_minimax` portfolio against a
    single neural opponent (e.g., `exp_r17_self` / `exp_r17_cross`), allocating exact mirrored
    game counts proportionally to active defender weights and reporting exact W-D-L, `(W+0.5D)/N`,
    Wilson 95% CI, paired bootstrap 95% CI, and `seat_skew_pp`.
    """
    sh = sim_hash or _verify_offside_sim_hash()
    pj = _read_json(payoff_json_path)
    dm = pj.get("meta", {}).get("deploy_minimax") or pj.get("deploy_minimax") or {}
    weights_map: Dict[str, float] = {}
    if "weights_by_name" in dm:
        weights_map = {k: float(v) for k, v in dm["weights_by_name"].items() if float(v) >= 1e-4}
    else:
        for ck in pj.get("checkpoints", []):
            w = float(ck.get("nash_weight", 0.0))
            if w >= 1e-4:
                weights_map[str(ck["label"])] = w
    paths_map = pj.get("meta", {}).get("paths", {})
    if not weights_map:
        raise RuntimeError(f"No active weights found in {payoff_json_path}")

    tot_w = sum(weights_map.values())
    norm_items = sorted(((k, v / tot_w) for k, v in weights_map.items()), key=lambda kv: (-kv[1], kv[0]))

    # Allocate even number of games (mirror pairs) per member via largest-remainder over n_pairs
    n_pairs = max(1, int(n_games) // 2)
    raw_pairs = [(nm, w * n_pairs) for nm, w in norm_items]
    alloc_pairs = {nm: int(math.floor(rp)) for nm, rp in raw_pairs}
    rem = n_pairs - sum(alloc_pairs.values())
    for nm, _ in sorted(raw_pairs, key=lambda kv: -(kv[1] - math.floor(kv[1])))[:rem]:
        alloc_pairs[nm] += 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    sim2real_mask = build_sim2real_obs_mask(int(V5_OBS_DIM), device, amp_dtype)
    opp_model, opp_meta = _load_v5_for_eval(opponent_ckpt, device, amp_dtype, expected_sim_hash=sh, allow_hash_mismatch=True)

    tot_w_cnt = tot_d_cnt = tot_l_cnt = 0
    tot_p0_eff = tot_p0_n = 0.0
    tot_p1_eff = tot_p1_n = 0.0
    all_pair_scores: List[float] = []
    per_member: Dict[str, Any] = {}

    for idx_m, (nm, w_norm) in enumerate(norm_items):
        mp = alloc_pairs[nm]
        if mp <= 0:
            continue
        m_games = mp * 2
        m_path = Path(str(paths_map[nm]))
        m_model, m_meta = _load_v5_for_eval(m_path, device, amp_dtype, expected_sim_hash=sh, allow_hash_mismatch=True)
        res = evaluate_v5_h2h_pair(
            m_model, opp_model, DATA_DIR, [OFFSIDE_MAP], m_games,
            min(H2H_BATCH_SIZE, m_games), H2H_FRAME_SKIP, H2H_MAX_TICKS,
            False, sim2real_mask, device, amp_dtype,
            z_a=str(m_meta.get("strategy_z", "")), z_b=str(opp_meta.get("strategy_z", "")),
            forbid_farm_a=bool(m_meta.get("forbid_farm", False)), forbid_farm_b=bool(opp_meta.get("forbid_farm", False)),
            disable_reserve_a=bool(m_meta.get("disable_reserve", False)), disable_reserve_b=bool(opp_meta.get("disable_reserve", False)),
            wait1_only_a=bool(m_meta.get("wait1_only", False)), wait1_only_b=bool(opp_meta.get("wait1_only", False)),
            seed=seed + idx_m * 101,
        )
        tot_w_cnt += int(res["a_wins"])
        tot_d_cnt += int(res["draws"])
        tot_l_cnt += int(res["b_wins"])
        ab_n = float(res["ab_completed"])
        ba_n = float(res["ba_completed"])
        tot_p0_eff += float(res["a_as_p0_wr_pct"]) / 100.0 * ab_n
        tot_p0_n += ab_n
        tot_p1_eff += float(res["a_as_p1_wr_pct"]) / 100.0 * ba_n
        tot_p1_n += ba_n
        all_pair_scores.extend(float(x) for x in res["pair_scores"])
        per_member[nm] = {
            "weight": round(w_norm, 6),
            "games": m_games,
            "wdl": f"{res['a_wins']}-{res['draws']}-{res['b_wins']}",
            "wr_pct": float(res["wr_pct"]),
            "seat_skew_pp": float(res["seat_skew_pp"]),
        }

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    n_tot = max(1, tot_w_cnt + tot_d_cnt + tot_l_cnt)
    wr, lo, hi = wilson_ci(tot_w_cnt + 0.5 * tot_d_cnt, n_tot)
    p0_wr = 100.0 * tot_p0_eff / max(1.0, tot_p0_n)
    p1_wr = 100.0 * tot_p1_eff / max(1.0, tot_p1_n)
    ps_arr = np.asarray(all_pair_scores, dtype=np.float64)
    rng_b = np.random.default_rng(seed + 777)
    idx_b = rng_b.integers(0, ps_arr.size, size=(5000, ps_arr.size))
    b_means = ps_arr[idx_b].mean(axis=1)
    return {
        "n_games": int(tot_w_cnt + tot_d_cnt + tot_l_cnt),
        "portfolio_wdl": f"{tot_w_cnt}-{tot_d_cnt}-{tot_l_cnt}",
        "portfolio_wr_pct": round(100.0 * wr, 3),
        "portfolio_ci95_wilson": [round(100.0 * lo, 3), round(100.0 * hi, 3)],
        "portfolio_ci95_paired_boot": [round(100.0 * float(np.percentile(b_means, 2.5)), 3), round(100.0 * float(np.percentile(b_means, 97.5)), 3)],
        "opponent_wr_pct": round(100.0 * (1.0 - wr), 3),
        "opponent_wdl": f"{tot_l_cnt}-{tot_d_cnt}-{tot_w_cnt}",
        "portfolio_p0_wr_pct": round(p0_wr, 2),
        "portfolio_p1_wr_pct": round(p1_wr, 2),
        "seat_skew_pp": round(p0_wr - p1_wr, 2),
        "per_member": per_member,
    }


# =============================================================================
# Stage 0 — Lossless K=13 Seed Pool + Pre-Main train_meta + Seed Bot Baselines
# =============================================================================

def run_stage0() -> Dict[str, Any]:
    if _is_done("stage0_setup"):
        _log("[Stage 0] Already completed (.done_stage0_setup.json found); loading.")
        return _read_json(LOG_ROOT / "stage0_summary.json")

    _log("=== STAGE 0: Lossless K=13 Seed Pool + R17 Pre-Main train_meta + Seed Bot Baselines ===")
    t0 = time.perf_counter()
    sim_hash = _verify_offside_sim_hash()
    _log(f"[Stage 0] Verified Offside sim_hash == {sim_hash}")

    # Verify zero-leakage of ALL R17 training map pools up front!
    gen_pool = build_weighted_train_pool(offside_copies=8, peer_slugs=R17_POOL_GEN_24_PEERS)
    spec_pool = build_weighted_train_pool(offside_copies=16, peer_slugs=R17_POOL_SPEC_16_PEERS)
    polish_pool = build_weighted_train_pool(offside_copies=12, peer_slugs=R17_POOL_POLISH_20_PEERS)
    for pname, mpaths in (("R17_POOL_GEN_24", gen_pool), ("R17_POOL_SPEC_16", spec_pool), ("R17_POOL_POLISH_20", polish_pool)):
        aud = assert_zero_leakage(mpaths)
        assert aud["ok"] and len(mpaths) == 32, f"Map pool failed zero-leakage or M=32 check: {pname}"
        _log(f"[Stage 0] Verified zero-leakage {pname}: slots={aud['total_slots']}, unique={aud['unique_maps']}, offside={aud['offside_slots']}")

    dfa_sha = _dfa_ref_sha(sim_hash)
    SEED_POOL_DIR.mkdir(parents=True, exist_ok=True)
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    R13_DIAG_DIR.mkdir(parents=True, exist_ok=True)

    r16_cache = PayoffMatrixCache(R16_PAYOFF_CACHE)
    r17_cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)

    seed_entries: List[Dict[str, Any]] = []
    for spec in K13_SEEDS:
        src = Path(spec["source"])
        if not src.is_file():
            raise FileNotFoundError(f"Missing R17 K=13 seed checkpoint: {src}")
        dst = SEED_POOL_DIR / f"{spec['name']}.pt"
        digest = _copy_if_changed(src, dst)
        seed_entries.append(
            {
                "name": spec["name"],
                "role": spec["role"],
                "tier": spec["tier"],
                "basin": spec["base_basin"],
                "base_basin": spec["base_basin"],
                "is_seed": True,
                "source": spec["source"],
                "path": dst.as_posix(),
                "league_path": dst.as_posix(),
                "sha256": digest,
                "generation": 0,
                "is_fixed_bot": False,
                "eligible_for_deploy_minimax": spec["role"] == "main",
            }
        )

    assert len(seed_entries) == 13
    imported = _import_r16_pairs(seed_entries, r16_cache, r17_cache, sim_hash)
    seed_shas = [e["sha256"] for e in seed_entries]
    missing = r17_cache.missing_pairs(seed_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    if missing:
        _log(f"[Stage 0] {len(missing)} missing pairs in K=13 seed pool; evaluating on GPU...")
        _eval_h2h_missing_pairs_gpu(seed_entries, r17_cache, sim_hash, tag_prefix="stage0_seed", seed_base=170000)
    else:
        _log(f"[Stage 0] Losslessly imported {imported} cached neural pairs from R16 (78/78 complete, 0 redundant H2H evals).")

    M_neural, _, _ = r17_cache.build_matrix(seed_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    names_neural = [e["name"] for e in seed_entries]
    eligible_mask = [bool(e["eligible_for_deploy_minimax"]) for e in seed_entries]
    eligible_indices = [i for i, flg in enumerate(eligible_mask) if flg]

    dm_pre = solve_restricted_minimax_deploy(M_neural, eligible_indices=eligible_indices, names=names_neural)
    lp_wr_pct = round(100.0 * float(dm_pre["minimax_attacker_wr"]), 4)
    lp_loss_pp = round(abs(lp_wr_pct - 72.3945), 4)
    _log(
        f"[Stage 0] K=13 Pre-Main Exact LP deploy_minimax = {lp_wr_pct:.4f}% "
        f"(loss vs 20x20 R16 End 72.3945% = {lp_loss_pp:.4f} pp, worst={dm_pre['worst_attacker_name']})"
    )
    assert lp_loss_pp < 0.01, f"K=13 seed pool not lossless! Got {lp_wr_pct:.4f}% vs 72.3945%"

    # Pre-Main train_meta_pre_main.json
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
    exp_r16_sum = float(w_map["exp_r16_self"]) + float(w_map["exp_r16_cross"])
    assert exp_r16_sum >= 0.52 - 1e-6, f"Expected exp_r16_self + exp_r16_cross >= 0.52, got {exp_r16_sum:.4f}"
    ranked = sorted(w_map.items(), key=lambda kv: -kv[1])
    _log(
        f"[Stage 0] Capped/Anchored train_meta_pre_main (eff_supp={capped['eff_support']:.3f}, "
        f"exp_r16_self+cross={100.0*exp_r16_sum:.2f}%): "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in ranked)
    )

    # Seed Baseline vs R17 New Bots (Offside 400g diagnostic, cached)
    key_seed_entries = [e for e in seed_entries if e["name"] in SEED_KEY_BASELINE_NAMES]
    dfa_json = LOG_ROOT / "pre_main_dfa_ref_seeds_400g.json"
    dfa_md = LOG_ROOT / "pre_main_dfa_ref_seeds_400g.md"
    if dfa_json.is_file():
        dfa_raw = _read_json(dfa_json)
        dfa_results = {ent["name"]: ck["bots"]["DfaReferenceBot"] for ent, ck in zip(key_seed_entries, dfa_raw["checkpoints"])}
    else:
        dfa_results = _eval_dfa_ref_batch(key_seed_entries, dfa_json, dfa_md, games=400, seed=170300)
    for ent in key_seed_entries:
        bd = dfa_results[ent["name"]]
        _store_dfa_ref_in_cache(r17_cache, ent["sha256"], dfa_sha, sim_hash, bd)
        _log(
            f"[Stage 0 DfaRef mode=26 400g] {ent['name']:17s}: {bd['wins']}-{bd['draws']}-{bd['losses']} "
            f"({bd['wr_pct']:.2f}%, AvgR={bd['avg_round']:.2f}, R20+={bd['r20_pct']:.1f}%)"
        )

    m32_cache_json = LOG_ROOT / "pre_main_mode32_seeds_400g.json"
    if m32_cache_json.is_file():
        mode32_results = _read_json(m32_cache_json)
    else:
        mode32_results = {}
        for idx_s, ent in enumerate(key_seed_entries):
            m32 = _eval_mode32_punisher_gpu(Path(ent["path"]), n_games=400, seed=170400 + idx_s * 17, sim_hash=sim_hash)
            mode32_results[ent["name"]] = m32
            _log(
                f"[Stage 0 R13Punisher mode=32 400g] {ent['name']:17s}: {m32['wdl']} "
                f"({m32['wr_pct']:.2f}% [{m32['ci_lo_pct']:.1f},{m32['ci_hi_pct']:.1f}]%, "
                f"AvgR={m32['avg_round']:.2f}, J13={m32['j13_end13']:.3f}, ZLP={m32['zero_lead_pop_end13']:.3f})"
            )
        _write_json_atomic(m32_cache_json, mode32_results)

    manifest = {
        "created_utc": _utc_now(),
        "sim_hash": sim_hash,
        "mask_version": V5_MASK_VERSION,
        "dfa_ref_sha": dfa_sha,
        "seeds": seed_entries,
    }
    _write_json_atomic(LOG_ROOT / "seed_manifest.json", manifest)

    cells_neural = r17_cache.build_cells_map(seed_shas, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    paths_neural = {e["name"]: e["path"] for e in seed_entries}
    roles_neural = {e["name"]: e["role"] for e in seed_entries}

    export_v5_payoff_json(
        LOG_ROOT / "train_meta_pre_main.json",
        names_neural,
        capped["weights"],
        M_neural,
        meta={
            "phase": "r17_pre_main_capped_anchored_train_meta",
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
        },
        deploy_minimax=dm_pre,
    )

    dt = round(time.perf_counter() - t0, 2)
    summary = {
        "elapsed_s": dt,
        "sim_hash": sim_hash,
        "mask_version": V5_MASK_VERSION,
        "dfa_ref_sha": dfa_sha,
        "imported_r16_pairs": imported,
        "seed_names": names_neural,
        "pre_main_deploy_minimax_wr_pct": lp_wr_pct,
        "pre_main_lp_loss_vs_r16_end_pp": lp_loss_pp,
        "pre_main_worst_attacker": dm_pre["worst_attacker_name"],
        "train_meta_eff_support": round(float(capped["eff_support"]), 4),
        "exp_r16_self_plus_cross_pct": round(100.0 * exp_r16_sum, 2),
        "train_meta_weights": {k: round(float(v), 6) for k, v in w_map.items()},
        "q_star": {k: round(float(v), 6) for k, v in capped["q_star_by_name"].items()},
        "seed_dfa_ref_mode26_400g": {
            nm: {
                "wdl": f"{d['wins']}-{d['draws']}-{d['losses']}",
                "wr_pct": d["wr_pct"],
                "ci95": [d["ci_lo_pct"], d["ci_hi_pct"]],
                "avg_round": d["avg_round"],
                "r20_pct": d["r20_pct"],
            }
            for nm, d in dfa_results.items()
        },
        "seed_mode32_punisher_400g": mode32_results,
    }
    _write_json_atomic(LOG_ROOT / "stage0_summary.json", summary)
    _mark_done("stage0_setup", summary)
    _log(f"=== STAGE 0 COMPLETE ({dt:.1f}s) ===")
    return summary


# =============================================================================
# Stage 1 (Round 1 / Wave A) — Train 4 Unified D_map=48 Gen-8 Mains (K_sim=4)
# =============================================================================

def run_stage1_wave_a() -> Dict[str, Any]:
    _log("=== STAGE 1 (ROUND 1 / WAVE A): 4 Unified D_map=48 Gen-8 Mains (K_sim=4, switch=3) ===")
    t0_all = time.perf_counter()
    _verify_offside_sim_hash()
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
        if float(spec.get("fork_prob_end", -1.0)) >= 0.0:
            cmd.extend(["--fork-prob-end", str(spec["fork_prob_end"])])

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
            "default_basin": spec["default_basin"],
            "seed": spec["seed"],
            "mode": spec["mode"],
            "updates": spec["updates"],
            "init_seed_name": spec["init_seed_name"],
            "init_ckpt": init_ckpt,
            "v4_frac": spec["v4_frac"],
            "league_frac": spec["league_frac"],
            "fork_prob": spec["fork_prob"],
            "fork_prob_end": spec.get("fork_prob_end", -1.0),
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
# Stage 1.5 (Round 1.5) — Decoupled Vetting, 2-Part jugg_r13_def Classification,
#                         Wave-A Asymmetric Hard-Basin LP & 2x 350u Mini-Exploiters
# =============================================================================

def run_stage1_5() -> Dict[str, Any]:
    if _is_done("stage1_5_wave_a_mini_exp"):
        _log("[Stage 1.5] Already completed (.done_stage1_5_wave_a_mini_exp.json found); loading.")
        return _read_json(LOG_ROOT / "stage1_5_summary.json")

    _log("=== STAGE 1.5: Wave-A Decoupled Vetting + 58-Pair H2H + 2-Part jugg_r13_def + Hard-Basin LP + Mini-Exploiters ===")
    t0 = time.perf_counter()
    sim_hash = _verify_offside_sim_hash()
    dfa_sha = _dfa_ref_sha(sim_hash)
    seed_manifest = _read_json(LOG_ROOT / "seed_manifest.json")
    s0 = _read_json(LOG_ROOT / "stage0_summary.json")
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)

    # 1. Decoupled Vetting (+ conditional 150u mode=31 auto-polish) on all 4 Wave-A mains
    vetting_results: Dict[str, Dict[str, Any]] = {}
    for idx_m, spec in enumerate(WAVE_A_MAINS):
        name = spec["name"]
        v_tag = f"stage1_5_vet_{name}"
        if _is_done(v_tag):
            vet = _read_json(_done_path(v_tag))
            _log(
                f"[Wave A Vet cached] {name}: 10-Bot={vet['ten_bot_macro_wr_pct']:.2f}% "
                f"(min={vet['worst_bot_name']} {vet['worst_bot_wr_pct']:.1f}%), "
                f"DfaRef={vet['dfa_ref_wr_pct']:.2f}%, mode32={vet['mode32_r13_punisher']['wr_pct']:.1f}%, "
                f"baked_W={vet['baked_w_wr_pct']:.2f}%, OOD8={vet['ood8_wr_pct']:.2f}%, OOD9={vet['ood9_wr_pct']:.2f}%, "
                f"3-HO V4={vet['ho3_v4_mean_wr_pct']:.2f}%, eligible={vet['eligible_for_deploy_minimax']}"
            )
            vetting_results[name] = vet
            continue

        latest_pt = CKPT_ROOT / name / "latest.pt"
        vet = _vet_single_main_decoupled(name, latest_pt, seed_offset=idx_m * 10, sim_hash=sim_hash)
        vet["auto_polish_triggered"] = False
        vet["auto_polish_accepted"] = False
        _log(
            f"[Wave A Vet] {name}: 10-Bot={vet['ten_bot_macro_wr_pct']:.2f}% "
            f"(min={vet['worst_bot_name']} {vet['worst_bot_wr_pct']:.1f}%), "
            f"DfaRef={vet['dfa_ref_wr_pct']:.2f}%, mode32={vet['mode32_r13_punisher']['wr_pct']:.1f}% "
            f"(J13={vet['mode32_r13_punisher']['j13_end13']:.2f}), baked_W={vet['baked_w_wr_pct']:.2f}%, "
            f"OOD8={vet['ood8_wr_pct']:.2f}%, OOD9={vet['ood9_wr_pct']:.2f}%, "
            f"3-HO V4={vet['ho3_v4_mean_wr_pct']:.2f}% (min={vet['worst_v4_name']} {vet['worst_v4_wr_pct']:.1f}%), "
            f"eligible={vet['eligible_for_deploy_minimax']}"
        )

        need_polish = (not vet["eligible_for_deploy_minimax"]) or (
            name == "r17_s1_gen" and float(vet["ood9_wr_pct"]) < 90.0
        )
        if need_polish:
            vet = _run_conditional_auto_polish(
                name,
                int(spec["seed"]),
                float(spec["fork_prob"]),
                vet,
                league_dir=SEED_POOL_DIR,
                payoff_json=LOG_ROOT / "train_meta_pre_main.json",
                sim_hash=sim_hash,
            )
            _log(
                f"[Wave A Post-Polish Final] {name}: accepted={vet['auto_polish_accepted']} | "
                f"10-Bot={vet['ten_bot_macro_wr_pct']:.2f}%, DfaRef={vet['dfa_ref_wr_pct']:.2f}%, "
                f"mode32={vet['mode32_r13_punisher']['wr_pct']:.1f}%, OOD8={vet['ood8_wr_pct']:.2f}%, "
                f"OOD9={vet['ood9_wr_pct']:.2f}%, 3-HO V4={vet['ho3_v4_mean_wr_pct']:.2f}%, "
                f"eligible={vet['eligible_for_deploy_minimax']}"
            )

        if "dfa_ref_raw" in vet:
            _store_dfa_ref_in_cache(cache, vet["sha256"], dfa_sha, sim_hash, vet["dfa_ref_raw"])
        _mark_done(v_tag, _strip_dfa_raw(vet))
        vetting_results[name] = _strip_dfa_raw(vet)

    # 2. Assemble 17-member Wave-A population + wave_a_league/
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
                "tier": "gen8_wave_a_main",
                "basin": spec["default_basin"],
                "default_basin": spec["default_basin"],
                "force_non_jugg_basin": bool(spec["force_non_jugg_basin"]),
                "is_seed": False,
                "path": src.as_posix(),
                "league_path": dst.as_posix(),
                "sha256": digest,
                "generation": 1,
                "is_fixed_bot": False,
                "eligible_for_deploy_minimax": bool(vet["eligible_for_deploy_minimax"]),
            }
        )

    assert len(wave_a_pop) == 17
    # 3. Run all 58 new Wave-A neural H2H pairs (400g mirrored Offside)
    _eval_h2h_missing_pairs_gpu(wave_a_pop, cache, sim_hash, tag_prefix="wave_a", seed_base=171500)

    # 4. Strict Two-Part `jugg_r13_def` Classification on every candidate main
    names_17 = [e["name"] for e in wave_a_pop]
    shas_17 = [e["sha256"] for e in wave_a_pop]
    M_17, _, _ = cache.build_matrix(shas_17, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    idx_self = names_17.index("exp_r16_self")
    idx_cross = names_17.index("exp_r16_cross")
    exp_self_pt = WAVE_A_LEAGUE_DIR / "exp_r16_self.pt"
    exp_cross_pt = WAVE_A_LEAGUE_DIR / "exp_r16_cross.pt"

    basin_classification_wa: Dict[str, Any] = {}
    R13_DIAG_DIR.mkdir(parents=True, exist_ok=True)
    for i, ent in enumerate(wave_a_pop):
        if ent["role"] != "main":
            continue
        nm = ent["name"]
        j_cache = R13_DIAG_DIR / f"j13_{nm}.json"
        if j_cache.is_file():
            j13_diag = _read_json(j_cache)
        else:
            j13_diag = _eval_j13_vs_r16_exploiters_gpu(
                Path(ent["league_path"]), exp_self_pt, exp_cross_pt, n_games_each=64, seed=171600 + i * 19, sim_hash=sim_hash
            )
            _write_json_atomic(j_cache, j13_diag)

        wr_self = float(M_17[i, idx_self])
        wr_cross = float(M_17[i, idx_cross])
        if nm in vetting_results:
            wr_m32 = float(vetting_results[nm]["mode32_r13_punisher"]["wr_pct"]) / 100.0
        elif nm in s0["seed_mode32_punisher_400g"]:
            wr_m32 = float(s0["seed_mode32_punisher_400g"][nm]["wr_pct"]) / 100.0
        else:
            wr_m32 = 0.0

        cls = _classify_jugg_r13_def_two_part(
            nm,
            is_seed=bool(ent.get("is_seed", False)),
            default_basin=str(ent.get("default_basin", ent.get("base_basin", ent["basin"]))),
            force_non_jugg_basin=bool(ent.get("force_non_jugg_basin", False)),
            j13_diag=j13_diag,
            wr_vs_exp_r16_self=wr_self,
            wr_vs_exp_r16_cross=wr_cross,
            wr_vs_mode32=wr_m32,
        )
        ent["basin"] = cls["assigned_basin"]
        basin_classification_wa[nm] = {**cls, "j13_detail": j13_diag}
        _log(f"[Wave A Basin] {nm:18s} -> {cls['assigned_basin']:15s} | {cls['reason']}")

    # 5. Solve Wave-A Exact LP AND Wave-A Asymmetric Hard-Basin deploy_minimax
    elig_17 = [i for i, e in enumerate(wave_a_pop) if bool(e.get("eligible_for_deploy_minimax", False))]
    basin_groups_17 = _build_basin_groups_from_pop(wave_a_pop)
    assert "jugg_r13_def" in basin_groups_17 and len(basin_groups_17["jugg_r13_def"]) >= 1, (
        f"jugg_r13_def basin missing from Wave-A eligible groups: {basin_groups_17}"
    )
    wa_min_weights = {
        b: (WAVE_A_JUGG_FLOOR if b == "jugg_r13_def" else WAVE_A_OTHER_BASIN_FLOOR)
        for b in basin_groups_17
    }

    dm_wa_exact = solve_restricted_minimax_deploy(M_17, eligible_indices=elig_17, names=names_17)
    dm_wa_floored = solve_basin_floored_deploy_minimax(
        M_17,
        eligible_indices=elig_17,
        basin_groups=basin_groups_17,
        min_basin_weights=wa_min_weights,
        hard_basins=WAVE_A_HARD_BASINS,
        max_penalty_pp=WAVE_A_MAX_PENALTY_PP,
        names=names_17,
    )
    jugg_w_wa = float(dm_wa_floored["basin_weights"].get("jugg_r13_def", 0.0))
    _log(
        f"[Wave A Asymmetric Hard-Basin LP] minimax={100.0*dm_wa_floored['minimax_attacker_wr']:.2f}% "
        f"(unconstrained={100.0*dm_wa_exact['minimax_attacker_wr']:.2f}%, pen={dm_wa_floored['lp_penalty_pp']:+.3f}pp, "
        f"soft_scale={dm_wa_floored['effective_soft_scale']:.3f}, hard_exceeded={dm_wa_floored['hard_basins_exceeded_cap']})\n"
        f"  Basin weights: { {k: round(100*v, 2) for k, v in dm_wa_floored['basin_weights'].items()} }\n"
        f"  Active weights: "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm_wa_floored["weights_by_name"].items() if v > 1e-4)
    )
    assert jugg_w_wa >= WAVE_A_JUGG_FLOOR - 1e-6, (
        f"Wave-A jugg_r13_def weight {jugg_w_wa:.4f} < required hard floor {WAVE_A_JUGG_FLOOR}!"
    )

    dm_wa_active = dm_wa_floored
    cells_17 = cache.build_cells_map(shas_17, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    paths_17 = {e["name"]: e["league_path"] for e in wave_a_pop}
    roles_17 = {e["name"]: e["role"] for e in wave_a_pop}

    wa_json = LOG_ROOT / "payoff_wave_a_deploy_minimax.json"
    export_v5_payoff_json(
        wa_json,
        names_17,
        dm_wa_active["weights"],
        M_17,
        meta={
            "phase": "r17_wave_a_asymmetric_hard_basin_deploy_minimax",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": "asymmetric_hard_basin_deploy_minimax",
            "active_deploy_policy": "asymmetric_hard_basin",
            "paths": paths_17,
            "roles": roles_17,
            "cells": cells_17,
            "basin_classification": basin_classification_wa,
            "exact_lp_deploy_minimax": _summarize_dm(dm_wa_exact),
            "basin_floored_deploy_minimax": _summarize_dm(dm_wa_floored),
        },
        deploy_minimax=dm_wa_active,
        deploy_minimax_basin_floored=dm_wa_floored,
    )

    # 6. Wave-A Dual-Basin Mini-Exploiters (2 x 350u = 45.9M each vs Wave-A Hard-Basin deploy_minimax)
    dm_wa_active_sum = _summarize_dm(dm_wa_active)
    (self_init, self_basin), (cross_init, cross_basin) = _select_dual_basin_inits_r17(
        dm_wa_active_sum, wave_a_pop, M_17, prefer_cross_anchor="r12_s1"
    )
    _log(
        f"[Round 1.5 Mini-Exp Inits] exp_r17a_self <- {self_init} (basin={self_basin}), "
        f"exp_r17a_cross <- {cross_init} (basin={cross_basin})"
    )

    mini_specs = [
        {"name": "exp_r17a_self", "seed": 3041, "init_from": self_init, "init_basin": self_basin},
        {"name": "exp_r17a_cross", "seed": 3042, "init_from": cross_init, "init_basin": cross_basin},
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

    # 7. Assemble 19-member Wave-B league directory & evaluate all 35 new mini-exploiter H2H pairs + DfaRef + mode=32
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
            "tier": "gen8_r1_mini_exploiter",
            "init_from": es["init_from"],
            "init_basin": es["init_basin"],
            "basin": ename,
            "is_seed": False,
            "path": src.as_posix(),
            "league_path": dst.as_posix(),
            "sha256": digest,
            "generation": 1,
            "is_fixed_bot": False,
            "eligible_for_deploy_minimax": False,
        }
        wave_b_seed_pop.append(e_row)
        mini_entries.append(e_row)

    assert len(wave_b_seed_pop) == 19
    _eval_h2h_missing_pairs_gpu(wave_b_seed_pop, cache, sim_hash, tag_prefix="r1_mini_exp", seed_base=171800)

    EXP_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    mini_dfa = _eval_dfa_ref_batch(
        mini_entries,
        EXP_EVAL_DIR / "exp_r17a_dfa_ref_400g.json",
        EXP_EVAL_DIR / "exp_r17a_dfa_ref_400g.md",
        games=400,
        seed=171900,
    )
    mini_m32: Dict[str, Any] = {}
    for k_i, er in enumerate(mini_entries):
        _store_dfa_ref_in_cache(cache, er["sha256"], dfa_sha, sim_hash, mini_dfa[er["name"]])
        mini_m32[er["name"]] = _eval_mode32_punisher_gpu(Path(er["league_path"]), n_games=200, seed=171950 + k_i * 11, sim_hash=sim_hash)

    # Exact paired-bootstrap WR vs Wave-A Hard-Basin deploy_minimax (and Exact LP)
    shas_19 = [e["sha256"] for e in wave_b_seed_pop]
    names_19 = [e["name"] for e in wave_b_seed_pop]
    M_19, _, _ = cache.build_matrix(shas_19, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_19 = cache.build_cells_map(shas_19, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    dm_wa_w = dm_wa_active_sum["weights_by_name"]
    dm_wa_exact_w = _summarize_dm(dm_wa_exact)["weights_by_name"]

    mini_report: Dict[str, Any] = {}
    for e_local_idx, er in enumerate(mini_entries):
        ename = er["name"]
        e_idx = 17 + e_local_idx
        per_member_scores: Dict[str, float] = {}
        seed_scores_by_member: Dict[str, Sequence[float]] = {}
        member_wdl: Dict[str, Tuple[int, int, int]] = {}
        per_opp_detail: Dict[str, Any] = {}

        for j in range(17):
            opp_name = names_17[j]
            cell = cells_19[(e_idx, j)]
            per_member_scores[opp_name] = float(M_19[e_idx, j])
            member_wdl[opp_name] = (int(cell["w"]), int(cell["d"]), int(cell["l"]))
            if cell.get("seed_scores") is not None and len(cell["seed_scores"]) > 0:
                seed_scores_by_member[opp_name] = cell["seed_scores"]
            per_opp_detail[opp_name] = {
                "wdl": f"{cell['w']}-{cell['d']}-{cell['l']}",
                "wr_pct": round(100.0 * float(M_19[e_idx, j]), 3),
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
            seed=17199 + e_local_idx,
        )
        mix_eval_exact = evaluate_exploiter_vs_nash_mixture(
            per_member_scores,
            dm_wa_exact_w,
            seed_scores_by_member=seed_scores_by_member,
            member_wdl=member_wdl,
            n_boot=5000,
            seed=17299 + e_local_idx,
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
            "wave_a_mains_wr_pct": {m["name"]: per_opp_detail[m["name"]]["wr_pct"] for m in WAVE_A_MAINS},
            "per_opponent": per_opp_detail,
            "dfa_ref_offside": {
                "wdl": f"{dfa_bd['wins']}-{dfa_bd['draws']}-{dfa_bd['losses']}",
                "wr_pct": dfa_bd["wr_pct"],
                "ci95": [dfa_bd["ci_lo_pct"], dfa_bd["ci_hi_pct"]],
                "avg_round": dfa_bd["avg_round"],
                "r20_pct": dfa_bd["r20_pct"],
            },
            "mode32_r13_punisher": mini_m32[ename],
        }
        _log(
            f"[Round 1.5 MIXTURE] {ename} vs Wave-A Hard-Basin deploy_minimax: "
            f"{mix_eval['mixture_wr_pct']:.2f}% (paired 95% CI [{mix_eval['ci_lo_pct']:.2f}%, {mix_eval['ci_hi_pct']:.2f}%]) | "
            f"vs Exact LP: {mix_eval_exact['mixture_wr_pct']:.2f}% | DfaRef={dfa_bd['wr_pct']:.2f}%"
        )

    elig_19 = [i for i, e in enumerate(wave_b_seed_pop) if bool(e.get("eligible_for_deploy_minimax", False))]
    dm_wa_after_mini = solve_restricted_minimax_deploy(M_19, eligible_indices=elig_19, names=names_19)
    _log(
        f"[Round 1.5 Post-Mini-Exp 19x19 Exact LP] minimax_attacker_wr={100.0 * dm_wa_after_mini['minimax_attacker_wr']:.2f}% "
        f"(worst={dm_wa_after_mini['worst_attacker_name']}, eff_supp={dm_wa_after_mini['eff_support']:.3f})"
    )

    summary = {
        "updated_utc": _utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "vetting_wave_a": vetting_results,
        "basin_classification_wave_a": basin_classification_wa,
        "wave_a_population": wave_a_pop,
        "wave_b_seed_population": wave_b_seed_pop,
        "active_deploy_policy_wave_a": "asymmetric_hard_basin",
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
            "wave_a_hard_basin_minimax_wr_pct": summary["deploy_minimax_wave_a"]["minimax_attacker_wr_pct"],
            "wave_a_jugg_basin_weight_pct": round(100.0 * jugg_w_wa, 2),
            "exp_r17a_self_mix_wr_pct": mini_report["exp_r17a_self"]["mixture_wr_pct"],
            "exp_r17a_cross_mix_wr_pct": mini_report["exp_r17a_cross"]["mixture_wr_pct"],
        },
    )
    _log(f"=== STAGE 1.5 COMPLETE ({summary['elapsed_s']:.1f}s) ===")
    return summary


# =============================================================================
# Stage 2 (Round 2 / Wave B) — 2 Targeted Counter-Mains (2x 800u, mode=30)
# =============================================================================

def _select_wave_b_inits_r17(s15: Mapping[str, Any], M_19: np.ndarray, names_19: Sequence[str]) -> Tuple[str, str]:
    """
    Selects orthogonal Wave-B counter-main initializations:
      1. `r17_s5_counter_jugg`: best vetted `jugg_r13_def` Wave-A main (ranked by mean WR vs
         `{exp_r17a_self, exp_r17a_cross, exp_r16_self, exp_r16_cross}`), fallback `r17_s2_jugg_def`.
      2. `r17_s6_counter_tempo`: best orthogonal non-Jugg Wave-A/seed main among
         `r17_s3_tempo_jugg`, `r16_s3_tempo`, `r17_s1_gen` (distinct from `s5` init).
    """
    vet_wa = s15["vetting_wave_a"]
    b_cls = s15["basin_classification_wave_a"]
    idx_of = {nm: i for i, nm in enumerate(names_19)}
    threat_idxs = [idx_of[t] for t in ("exp_r17a_self", "exp_r17a_cross", "exp_r16_self", "exp_r16_cross") if t in idx_of]

    def _mean_vs_threats(nm: str) -> float:
        i = idx_of[nm]
        return float(np.mean([M_19[i, ti] for ti in threat_idxs]))

    wa_names = [m["name"] for m in WAVE_A_MAINS]
    vetted_jugg_wa = [
        nm for nm in wa_names
        if bool(vet_wa[nm]["eligible_for_deploy_minimax"])
        and b_cls.get(nm, {}).get("assigned_basin") == "jugg_r13_def"
    ]
    if vetted_jugg_wa:
        init_jugg = max(vetted_jugg_wa, key=lambda nm: (_mean_vs_threats(nm), nm))
    else:
        init_jugg = "r17_s2_jugg_def"

    non_jugg_pool = [
        nm for nm in ("r17_s3_tempo_jugg", "r16_s3_tempo", "r17_s1_gen", "r16_s6_counter_b")
        if nm != init_jugg
        and nm in idx_of
        and b_cls.get(nm, {}).get("assigned_basin") != "jugg_r13_def"
        and (nm not in vet_wa or bool(vet_wa[nm]["eligible_for_deploy_minimax"]))
    ]
    if not non_jugg_pool:
        non_jugg_pool = [nm for nm in ("r17_s3_tempo_jugg", "r16_s3_tempo", "r17_s1_gen") if nm != init_jugg]
    init_tempo = max(non_jugg_pool, key=lambda nm: (_mean_vs_threats(nm), nm))

    _log(
        f"[Wave B Init Selection] vetted_jugg_wa={vetted_jugg_wa} -> r17_s5_counter_jugg init={init_jugg} "
        f"(mean_vs_4exps={100*_mean_vs_threats(init_jugg):.2f}%) | "
        f"non_jugg_pool={non_jugg_pool} -> r17_s6_counter_tempo init={init_tempo} "
        f"(mean_vs_4exps={100*_mean_vs_threats(init_tempo):.2f}%)"
    )
    assert init_jugg != init_tempo
    return init_jugg, init_tempo


def run_stage2_wave_b() -> Dict[str, Any]:
    if _is_done("stage2_wave_b_complete"):
        _log("[Stage 2] Already completed (.done_stage2_wave_b_complete.json found); loading.")
        return _read_json(LOG_ROOT / "stage2_summary.json")

    _log("=== STAGE 2 (ROUND 2 / WAVE B): Wave-B Meta + 2x800u Counter-Mains (mode=30) + Vetting + 21x21 H2H ===")
    t0 = time.perf_counter()
    sim_hash = _verify_offside_sim_hash()
    dfa_sha = _dfa_ref_sha(sim_hash)
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    s0 = _read_json(LOG_ROOT / "stage0_summary.json")
    s15 = _read_json(LOG_ROOT / "stage1_5_summary.json")
    wave_b_seed_pop: List[Dict[str, Any]] = list(s15["wave_b_seed_population"])

    # 1. Solve train_meta_wave_b.json over the 19-member wave_b_league
    names_19 = [e["name"] for e in wave_b_seed_pop]
    shas_19 = [e["sha256"] for e in wave_b_seed_pop]
    elig_mask_19 = [bool(e.get("eligible_for_deploy_minimax", False)) for e in wave_b_seed_pop]
    M_19, _, _ = cache.build_matrix(shas_19, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_19 = cache.build_cells_map(shas_19, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    # Guarantee feasibility of sum(lo) <= 1.0 when K=19 and 6 explicit floors sum to 0.82
    active_exp_sum = sum(v for k, v in WAVE_B_EXPLICIT_FLOORS.items() if k in names_19)
    n_non_exp = sum(1 for nm in names_19 if nm not in WAVE_B_EXPLICIT_FLOORS)
    max_feas_mf = (1.0 - active_exp_sum) / max(1, n_non_exp)
    if active_exp_sum + n_non_exp * WAVE_B_REQ_MIN_FLOOR > 0.99:
        eff_min_floor = round(max(0.005, math.floor((max_feas_mf - 0.0015) * 10000.0) / 10000.0), 4)
        _log(
            f"[Wave B] Adjusted min_floor {WAVE_B_REQ_MIN_FLOOR} -> {eff_min_floor} for K=19 simplex feasibility "
            f"(explicit floors sum={active_exp_sum:.2f} + {n_non_exp}*{eff_min_floor:.4f}="
            f"{active_exp_sum + n_non_exp * eff_min_floor:.4f} <= 1.0, preserving all 6 explicit floors verbatim)."
        )
    else:
        eff_min_floor = WAVE_B_REQ_MIN_FLOOR

    capped_wb = solve_capped_anchored_train_meta(
        M_19,
        names_19,
        elig_mask_19,
        dual_weight=WAVE_B_DUAL_WEIGHT,
        qre_tau=WAVE_B_QRE_TAU,
        single_cap=WAVE_B_SINGLE_CAP,
        min_floor=eff_min_floor,
        explicit_floors=WAVE_B_EXPLICIT_FLOORS,
    )
    wb_meta_json = LOG_ROOT / "train_meta_wave_b.json"
    export_v5_payoff_json(
        wb_meta_json,
        names_19,
        capped_wb["weights"],
        M_19,
        meta={
            "phase": "r17_wave_b_capped_anchored_train_meta",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": capped_wb["solver"],
            "dual_weight": WAVE_B_DUAL_WEIGHT,
            "qre_tau": WAVE_B_QRE_TAU,
            "single_cap": WAVE_B_SINGLE_CAP,
            "requested_min_floor": WAVE_B_REQ_MIN_FLOOR,
            "effective_min_floor": eff_min_floor,
            "explicit_floors": WAVE_B_EXPLICIT_FLOORS,
            "eff_support": round(float(capped_wb["eff_support"]), 6),
            "paths": {e["name"]: e["league_path"] for e in wave_b_seed_pop},
            "roles": {e["name"]: e["role"] for e in wave_b_seed_pop},
            "cells": cells_19,
            "q_star": {k: round(float(v), 6) for k, v in capped_wb["q_star_by_name"].items()},
            "qre_tau014": capped_wb["qre_result"].to_dict(names_19),
        },
    )
    ranked_wb = sorted(capped_wb["weights_by_name"].items(), key=lambda kv: -kv[1])
    _log(
        f"[Wave B] train_meta_wave_b (eff_supp={capped_wb['eff_support']:.3f}): "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in ranked_wb[:8])
    )

    # 2. Train 2 Orthogonal Wave-B Counter-Mains (800u each, mode=30, K_sim=4, switch=3, R17_POOL_SPEC_16)
    init_jugg, init_tempo = _select_wave_b_inits_r17(s15, M_19, names_19)
    wave_b_mains = [
        {
            "name": "r17_s5_counter_jugg",
            "default_basin": "moab_midgame",
            "force_non_jugg_basin": False,
            "seed": 3051,
            "init_from": init_jugg,
            "lr": "1.4e-4",
            "lr_end": "1.5e-5",
            "ent_coef": "0.0030",
            "ent_coef_end": "0.0010",
        },
        {
            "name": "r17_s6_counter_tempo",
            "default_basin": "tempo_adaptive",
            "force_non_jugg_basin": False,
            "seed": 3052,
            "init_from": init_tempo,
            "lr": "1.6e-4",
            "lr_end": "1.8e-5",
            "ent_coef": "0.0035",
            "ent_coef_end": "0.0012",
        },
    ]

    map_paths_spec = build_weighted_train_pool(offside_copies=16, peer_slugs=R17_POOL_SPEC_16_PEERS)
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
                "--updates", "800",
                "--minibatches", "8",
                "--ppo-epochs", "2",
                "--mode", "30",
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
            desc=f"Train Wave-B Counter-Main {name} (init={spec['init_from']}, mode=30, U=800, K_sim=4)",
        )
        tr_dt = round(time.perf_counter() - t_tr, 1)
        ver = _verify_train_log(log_file, latest_pt, name, require_k_sim=4)
        info = {
            "name": name,
            "default_basin": spec["default_basin"],
            "seed": spec["seed"],
            "init_from": spec["init_from"],
            "mode": 30,
            "updates": 800,
            "lr": spec["lr"],
            "lr_end": spec["lr_end"],
            "ent_coef": spec["ent_coef"],
            "ent_coef_end": spec["ent_coef_end"],
            "elapsed_s": tr_dt,
            "latest_pt": latest_pt.as_posix(),
            **ver,
        }
        _mark_done(done_tag, info)
        wb_train_runs[name] = info
        _log(f"[Wave B VERIFIED] {name}: D_map={ver['map_summary_dim']}, U={ver['update']}, wall={tr_dt:.1f}s | {ver['startup_pfsp_line']}")

    # 3. Decoupled Vetting (+ conditional 150u mode=31 auto-polish) for both Wave-B counter-mains
    wb_vetting: Dict[str, Dict[str, Any]] = {}
    for idx_b, spec in enumerate(wave_b_mains):
        name = spec["name"]
        v_tag = f"stage2_vet_{name}"
        if _is_done(v_tag):
            vet = _read_json(_done_path(v_tag))
            _log(
                f"[Wave B Vet cached] {name}: 10-Bot={vet['ten_bot_macro_wr_pct']:.2f}%, "
                f"DfaRef={vet['dfa_ref_wr_pct']:.2f}%, mode32={vet['mode32_r13_punisher']['wr_pct']:.1f}%, "
                f"baked_W={vet['baked_w_wr_pct']:.2f}%, OOD8={vet['ood8_wr_pct']:.2f}%, OOD9={vet['ood9_wr_pct']:.2f}%, "
                f"3-HO V4={vet['ho3_v4_mean_wr_pct']:.2f}%, eligible={vet['eligible_for_deploy_minimax']}"
            )
            wb_vetting[name] = vet
            continue

        latest_pt = CKPT_ROOT / name / "latest.pt"
        vet = _vet_single_main_decoupled(name, latest_pt, seed_offset=200 + idx_b * 10, sim_hash=sim_hash)
        vet["auto_polish_triggered"] = False
        vet["auto_polish_accepted"] = False
        _log(
            f"[Wave B Vet] {name}: 10-Bot={vet['ten_bot_macro_wr_pct']:.2f}% "
            f"(min={vet['worst_bot_name']} {vet['worst_bot_wr_pct']:.1f}%), "
            f"DfaRef={vet['dfa_ref_wr_pct']:.2f}%, mode32={vet['mode32_r13_punisher']['wr_pct']:.1f}% "
            f"(J13={vet['mode32_r13_punisher']['j13_end13']:.2f}), baked_W={vet['baked_w_wr_pct']:.2f}%, "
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
                sim_hash=sim_hash,
            )
            _log(
                f"[Wave B Post-Polish Final] {name}: accepted={vet['auto_polish_accepted']} | "
                f"10-Bot={vet['ten_bot_macro_wr_pct']:.2f}%, DfaRef={vet['dfa_ref_wr_pct']:.2f}%, "
                f"mode32={vet['mode32_r13_punisher']['wr_pct']:.1f}%, OOD8={vet['ood8_wr_pct']:.2f}%, "
                f"OOD9={vet['ood9_wr_pct']:.2f}%, 3-HO V4={vet['ho3_v4_mean_wr_pct']:.2f}%, "
                f"eligible={vet['eligible_for_deploy_minimax']}"
            )
        if "dfa_ref_raw" in vet:
            _store_dfa_ref_in_cache(cache, vet["sha256"], dfa_sha, sim_hash, vet["dfa_ref_raw"])
        _mark_done(v_tag, _strip_dfa_raw(vet))
        wb_vetting[name] = _strip_dfa_raw(vet)

    # 4. Assemble 21-member post_wave_b_league/ & run all 39 new Wave-B H2H pairs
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
                "tier": "gen8_wave_b_counter_main",
                "basin": spec["default_basin"],
                "default_basin": spec["default_basin"],
                "force_non_jugg_basin": bool(spec["force_non_jugg_basin"]),
                "is_seed": False,
                "init_from": spec["init_from"],
                "path": src.as_posix(),
                "league_path": dst.as_posix(),
                "sha256": digest,
                "generation": 2,
                "is_fixed_bot": False,
                "eligible_for_deploy_minimax": bool(vet["eligible_for_deploy_minimax"]),
            }
        )

    assert len(post_wb_pop) == 21
    _eval_h2h_missing_pairs_gpu(post_wb_pop, cache, sim_hash, tag_prefix="wave_b", seed_base=172500)

    # 5. Strict Two-Part `jugg_r13_def` Classification on Wave-B counter-mains (keeping Wave-A classifications)
    names_21 = [e["name"] for e in post_wb_pop]
    shas_21 = [e["sha256"] for e in post_wb_pop]
    M_21, _, _ = cache.build_matrix(shas_21, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    idx_self = names_21.index("exp_r16_self")
    idx_cross = names_21.index("exp_r16_cross")
    exp_self_pt = POST_WAVE_B_LEAGUE_DIR / "exp_r16_self.pt"
    exp_cross_pt = POST_WAVE_B_LEAGUE_DIR / "exp_r16_cross.pt"

    basin_classification_wb: Dict[str, Any] = dict(s15["basin_classification_wave_a"])
    for spec_i, spec in enumerate(wave_b_mains):
        nm = spec["name"]
        i = names_21.index(nm)
        ent = post_wb_pop[i]
        j_cache = R13_DIAG_DIR / f"j13_{nm}.json"
        if j_cache.is_file():
            j13_diag = _read_json(j_cache)
        else:
            j13_diag = _eval_j13_vs_r16_exploiters_gpu(
                Path(ent["league_path"]), exp_self_pt, exp_cross_pt, n_games_each=64, seed=172700 + spec_i * 19, sim_hash=sim_hash
            )
            _write_json_atomic(j_cache, j13_diag)

        cls = _classify_jugg_r13_def_two_part(
            nm,
            is_seed=False,
            default_basin=str(spec["default_basin"]),
            force_non_jugg_basin=bool(spec["force_non_jugg_basin"]),
            j13_diag=j13_diag,
            wr_vs_exp_r16_self=float(M_21[i, idx_self]),
            wr_vs_exp_r16_cross=float(M_21[i, idx_cross]),
            wr_vs_mode32=float(wb_vetting[nm]["mode32_r13_punisher"]["wr_pct"]) / 100.0,
        )
        ent["basin"] = cls["assigned_basin"]
        basin_classification_wb[nm] = {**cls, "j13_detail": j13_diag}
        _log(f"[Wave B Basin] {nm:18s} -> {cls['assigned_basin']:15s} | {cls['reason']}")

    summary = {
        "updated_utc": _utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "wave_b_train_meta_weights": {k: round(float(v), 6) for k, v in capped_wb["weights_by_name"].items()},
        "wave_b_train_meta_eff_support": round(float(capped_wb["eff_support"]), 4),
        "wave_b_effective_min_floor": eff_min_floor,
        "wave_b_runs": wb_train_runs,
        "vetting_wave_b": wb_vetting,
        "basin_classification_post_wave_b": basin_classification_wb,
        "post_wave_b_population": post_wb_pop,
    }
    _write_json_atomic(LOG_ROOT / "stage2_summary.json", summary)
    _mark_done("stage2_wave_b_complete", {"elapsed_s": summary["elapsed_s"], "pool_size": len(post_wb_pop)})
    _log(f"=== STAGE 2 (WAVE B) COMPLETE ({summary['elapsed_s']:.1f}s) ===")
    return summary


# =============================================================================
# Stage 3 — Post-Wave-B Asymmetric Hard-Basin deploy_minimax, Fresh 85.2M (650u)
#           Dual-Basin Audit Exploiters, End deploy_minimax, Bundles & Router
# =============================================================================

def run_stage3() -> Dict[str, Any]:
    if _is_done("stage3_eval_end"):
        _log("[Stage 3] Already completed (.done_stage3_eval_end.json found); loading.")
        return _read_json(LOG_ROOT / "stage3_summary.json")

    _log("=== STAGE 3: Post-Wave-B Hard-Basin LP + 2x85.2M Audit Exploiters + 23x23 End LP + Deploy Artifacts ===")
    t0 = time.perf_counter()
    sim_hash = _verify_offside_sim_hash()
    dfa_sha = _dfa_ref_sha(sim_hash)
    cache = PayoffMatrixCache(PAYOFF_CACHE_PATH)
    s15 = _read_json(LOG_ROOT / "stage1_5_summary.json")
    s2 = _read_json(LOG_ROOT / "stage2_summary.json")
    post_wb_pop: List[Dict[str, Any]] = list(s2["post_wave_b_population"])
    names_21 = [e["name"] for e in post_wb_pop]
    shas_21 = [e["sha256"] for e in post_wb_pop]
    M_21, _, _ = cache.build_matrix(shas_21, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_21 = cache.build_cells_map(shas_21, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    # 1. Post-Wave-B Asymmetric Hard-Basin deploy_minimax
    elig_21 = [i for i, e in enumerate(post_wb_pop) if bool(e.get("eligible_for_deploy_minimax", False))]
    basin_groups_21 = _build_basin_groups_from_pop(post_wb_pop)
    assert "jugg_r13_def" in basin_groups_21 and len(basin_groups_21["jugg_r13_def"]) >= 1
    pm_min_weights = {
        b: (POST_WAVE_B_JUGG_FLOOR if b == "jugg_r13_def" else POST_WAVE_B_OTHER_BASIN_FLOOR)
        for b in basin_groups_21
    }

    dm_pm_exact = solve_restricted_minimax_deploy(M_21, eligible_indices=elig_21, names=names_21)
    dm_pm_floored = solve_basin_floored_deploy_minimax(
        M_21,
        eligible_indices=elig_21,
        basin_groups=basin_groups_21,
        min_basin_weights=pm_min_weights,
        hard_basins=POST_WAVE_B_HARD_BASINS,
        max_penalty_pp=POST_WAVE_B_MAX_PENALTY_PP,
        names=names_21,
    )
    jugg_w_pm = float(dm_pm_floored["basin_weights"].get("jugg_r13_def", 0.0))
    _log(
        f"[Post-Wave-B Asymmetric Hard-Basin LP] minimax={100.0*dm_pm_floored['minimax_attacker_wr']:.2f}% "
        f"(unconstrained={100.0*dm_pm_exact['minimax_attacker_wr']:.2f}%, pen={dm_pm_floored['lp_penalty_pp']:+.3f}pp, "
        f"soft_scale={dm_pm_floored['effective_soft_scale']:.3f}, hard_exceeded={dm_pm_floored['hard_basins_exceeded_cap']})\n"
        f"  Basin weights: { {k: round(100*v, 2) for k, v in dm_pm_floored['basin_weights'].items()} }\n"
        f"  Active weights: "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm_pm_floored["weights_by_name"].items() if v > 1e-4)
    )
    assert jugg_w_pm >= POST_WAVE_B_JUGG_FLOOR - 1e-6, (
        f"Post-Wave-B jugg_r13_def weight {jugg_w_pm:.4f} < required hard floor {POST_WAVE_B_JUGG_FLOOR}!"
    )

    dm_pm_active = dm_pm_floored
    qre_21_008 = solve_qre_equilibrium(M_21, tau=0.08)
    qre_21_014 = solve_qre_equilibrium(M_21, tau=0.14)
    pm_json = LOG_ROOT / "payoff_post_main_deploy_minimax.json"
    export_v5_payoff_json(
        pm_json,
        names_21,
        dm_pm_active["weights"],
        M_21,
        meta={
            "phase": "r17_post_wave_b_asymmetric_hard_basin_deploy_minimax",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": "asymmetric_hard_basin_deploy_minimax",
            "active_deploy_policy": "asymmetric_hard_basin",
            "paths": {e["name"]: e["league_path"] for e in post_wb_pop},
            "roles": {e["name"]: e["role"] for e in post_wb_pop},
            "cells": cells_21,
            "basin_classification": s2["basin_classification_post_wave_b"],
            "exact_lp_deploy_minimax": _summarize_dm(dm_pm_exact),
            "basin_floored_deploy_minimax": _summarize_dm(dm_pm_floored),
            "deploy_qre_21_tau008": qre_21_008.to_dict(names_21),
            "deploy_qre_21_tau014": qre_21_014.to_dict(names_21),
        },
        deploy_minimax=dm_pm_active,
        deploy_minimax_basin_floored=dm_pm_floored,
    )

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

    # 2. Fresh 85.2M (650u) Dual-Basin Audit Exploiters vs Post-Wave-B Hard-Basin deploy_minimax
    dm_pm_active_sum = _summarize_dm(dm_pm_active)
    (self_init, self_basin), (cross_init, cross_basin) = _select_dual_basin_inits_r17(
        dm_pm_active_sum, post_wb_pop, M_21, prefer_cross_anchor="r12_s1"
    )
    _log(
        f"[Stage 3] Dual-basin 85.2M audit exploiter inits: "
        f"exp_r17_self <- {self_init} (basin={self_basin}), "
        f"exp_r17_cross <- {cross_init} (basin={cross_basin})"
    )

    exp_specs = [
        {"name": "exp_r17_self", "seed": 3061, "init_from": self_init, "init_basin": self_basin},
        {"name": "exp_r17_cross", "seed": 3062, "init_from": cross_init, "init_basin": cross_basin},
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
                "--payoff-json", str(pm_json),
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

    # 3. Assemble 23-member End population & end_league/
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
            "tier": "gen8_end_exploiter",
            "init_from": es["init_from"],
            "init_basin": es["init_basin"],
            "basin": ename,
            "is_seed": False,
            "path": src.as_posix(),
            "league_path": dst.as_posix(),
            "sha256": digest,
            "generation": 2,
            "is_fixed_bot": False,
            "eligible_for_deploy_minimax": False,
        }
        end_pop.append(e_row)
        exp_entries.append(e_row)

    assert len(end_pop) == 23
    # Evaluate all 43 new pairs (21 + 21 + 1) on GPU with exact pair_scores + seat_skew_pp
    _eval_h2h_missing_pairs_gpu(end_pop, cache, sim_hash, tag_prefix="end_exp", seed_base=173500)

    # Evaluate both exploiters against R17 DfaRef (mode=26, 400g) & R13AllOutPunisherBot (mode=32, 200g)
    EXP_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    exp_dfa = _eval_dfa_ref_batch(
        exp_entries,
        EXP_EVAL_DIR / "exp_r17_dfa_ref_400g.json",
        EXP_EVAL_DIR / "exp_r17_dfa_ref_400g.md",
        games=400,
        seed=173900,
    )
    exp_m32: Dict[str, Any] = {}
    for k_i, er in enumerate(exp_entries):
        _store_dfa_ref_in_cache(cache, er["sha256"], dfa_sha, sim_hash, exp_dfa[er["name"]])
        exp_m32[er["name"]] = _eval_mode32_punisher_gpu(Path(er["league_path"]), n_games=200, seed=173950 + k_i * 11, sim_hash=sim_hash)

    # Compute paired-by-seed 95% bootstrap CIs vs active Post-Wave-B Hard-Basin mixture (and Exact LP)
    dm_pm_weights = dm_pm_active_sum["weights_by_name"]
    dm_pm_exact_weights = _summarize_dm(dm_pm_exact)["weights_by_name"]
    names_23 = [e["name"] for e in end_pop]
    shas_23 = [e["sha256"] for e in end_pop]
    M_23, _, _ = cache.build_matrix(shas_23, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)
    cells_23 = cache.build_cells_map(shas_23, sim_hash, V5_MASK_VERSION, H2H_GAMES, H2H_SEED_START, H2H_SEED_END)

    all_gen8_main_names = [m["name"] for m in WAVE_A_MAINS] + ["r17_s5_counter_jugg", "r17_s6_counter_tempo"]
    exploiters_report: Dict[str, Any] = {}
    for e_local_idx, er in enumerate(exp_entries):
        ename = er["name"]
        e_idx = 21 + e_local_idx
        per_member_scores: Dict[str, float] = {}
        seed_scores_by_member: Dict[str, Sequence[float]] = {}
        member_wdl: Dict[str, Tuple[int, int, int]] = {}
        per_opp_detail: Dict[str, Any] = {}

        for j in range(21):
            opp_name = names_21[j]
            cell = cells_23[(e_idx, j)]
            per_member_scores[opp_name] = float(M_23[e_idx, j])
            member_wdl[opp_name] = (int(cell["w"]), int(cell["d"]), int(cell["l"]))
            if cell.get("seed_scores") is not None and len(cell["seed_scores"]) > 0:
                seed_scores_by_member[opp_name] = cell["seed_scores"]
            per_opp_detail[opp_name] = {
                "wdl": f"{cell['w']}-{cell['d']}-{cell['l']}",
                "wins": int(cell["w"]),
                "draws": int(cell["d"]),
                "losses": int(cell["l"]),
                "wr_pct": round(100.0 * float(M_23[e_idx, j]), 3),
                "ci95": [round(100.0 * float(cell["ci_lo"]), 3), round(100.0 * float(cell["ci_hi"]), 3)],
                "avg_round": round(float(cell["avg_r"]), 2),
                "seat_skew_pp": cell.get("seat_skew_pp"),
                "dm_weight": float(dm_pm_weights[opp_name]),
            }

        assert len(seed_scores_by_member) == 21
        mix_eval = evaluate_exploiter_vs_nash_mixture(
            per_member_scores,
            dm_pm_weights,
            seed_scores_by_member=seed_scores_by_member,
            member_wdl=member_wdl,
            n_boot=5000,
            seed=17399 + e_local_idx,
        )
        mix_eval_exact = evaluate_exploiter_vs_nash_mixture(
            per_member_scores,
            dm_pm_exact_weights,
            seed_scores_by_member=seed_scores_by_member,
            member_wdl=member_wdl,
            n_boot=5000,
            seed=17499 + e_local_idx,
        )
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
            "gen8_mains_wr_pct": {nm: per_opp_detail[nm]["wr_pct"] for nm in all_gen8_main_names},
            "per_opponent": per_opp_detail,
            "dfa_ref_offside": {
                "wdl": f"{dfa_bd['wins']}-{dfa_bd['draws']}-{dfa_bd['losses']}",
                "wr_pct": dfa_bd["wr_pct"],
                "ci95": [dfa_bd["ci_lo_pct"], dfa_bd["ci_hi_pct"]],
                "avg_round": dfa_bd["avg_round"],
                "r20_pct": dfa_bd["r20_pct"],
            },
            "mode32_r13_punisher": exp_m32[ename],
        }
        _log(
            f"[Stage 3 MIXTURE] {ename} vs Post-Wave-B Hard-Basin: "
            f"{mix_eval['mixture_wr_pct']:.2f}% (paired 95% CI [{mix_eval['ci_lo_pct']:.2f}%, {mix_eval['ci_hi_pct']:.2f}%]) | "
            f"vs Exact LP: {mix_eval_exact['mixture_wr_pct']:.2f}% | DfaRef={dfa_bd['wr_pct']:.2f}%"
        )

    exp_h2h_cell = cells_23[(21, 22)]

    # 4. Official R17 End deploy_minimax (BOTH Exact LP AND Asymmetric Hard-Basin LP)
    elig_23 = [i for i, e in enumerate(end_pop) if bool(e.get("eligible_for_deploy_minimax", False))]
    basin_groups_23 = _build_basin_groups_from_pop(end_pop)
    end_min_weights = {
        b: (POST_WAVE_B_JUGG_FLOOR if b == "jugg_r13_def" else POST_WAVE_B_OTHER_BASIN_FLOOR)
        for b in basin_groups_23
    }
    dm_end_exact = solve_restricted_minimax_deploy(M_23, eligible_indices=elig_23, names=names_23)
    dm_end_floored = solve_basin_floored_deploy_minimax(
        M_23,
        eligible_indices=elig_23,
        basin_groups=basin_groups_23,
        min_basin_weights=end_min_weights,
        hard_basins=POST_WAVE_B_HARD_BASINS,
        max_penalty_pp=POST_WAVE_B_MAX_PENALTY_PP,
        names=names_23,
    )
    qre_23_008 = solve_qre_equilibrium(M_23, tau=0.08)
    qre_23_014 = solve_qre_equilibrium(M_23, tau=0.14)

    end_json = LOG_ROOT / "payoff_end_deploy_minimax.json"
    export_v5_payoff_json(
        end_json,
        names_23,
        dm_end_exact["weights"],
        M_23,
        meta={
            "phase": "r17_end_deploy_minimax",
            "sim_hash": sim_hash,
            "mask_version": V5_MASK_VERSION,
            "games_per_pair": H2H_GAMES,
            "solver": "deploy_minimax_simplex_lp",
            "paths": {e["name"]: e["league_path"] for e in end_pop},
            "roles": {e["name"]: e["role"] for e in end_pop},
            "cells": cells_23,
            "basin_classification": s2["basin_classification_post_wave_b"],
            "exact_lp_deploy_minimax": _summarize_dm(dm_end_exact),
            "basin_floored_deploy_minimax": _summarize_dm(dm_end_floored),
            "deploy_qre_23_tau008": qre_23_008.to_dict(names_23),
            "deploy_qre_23_tau014": qre_23_014.to_dict(names_23),
        },
        deploy_minimax=dm_end_exact,
        deploy_minimax_basin_floored=dm_end_floored,
    )
    end_exact_pct = 100.0 * float(dm_end_exact["minimax_attacker_wr"])
    end_bf_pct = 100.0 * float(dm_end_floored["minimax_attacker_wr"])
    _log(
        f"[Stage 3 END Exact LP] minimax_attacker_wr={end_exact_pct:.2f}% "
        f"(release<=68%, stretch<=65%, target<=58%; R16=72.39%; worst={dm_end_exact['worst_attacker_name']}, "
        f"eff_supp={dm_end_exact['eff_support']:.3f}): "
        + ", ".join(f"{k}={100.0 * v:.2f}%" for k, v in dm_end_exact["weights_by_name"].items() if v > 1e-4)
    )
    _log(
        f"[Stage 3 END Asymmetric Hard-Basin LP] minimax_attacker_wr={end_bf_pct:.2f}% "
        f"(penalty={dm_end_floored['lp_penalty_pp']:+.3f}pp, eff_supp={dm_end_floored['eff_support']:.3f}, "
        f"basins={ {k: round(100*v, 2) for k, v in dm_end_floored['basin_weights'].items()} })"
    )

    # 5. Export & CPU-verify Production Deploy Artifacts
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

    # Strict Incumbent Protection vs r16_s1_gen on Multi-Map Default Route
    vet_all = {**s15["vetting_wave_a"], **s2["vetting_wave_b"]}
    mm_candidates: List[Tuple[str, str, Path]] = [
        ("r16_s1_gen_rebaseline", "r16_s1_gen", END_LEAGUE_DIR / "r16_s1_gen.pt"),
        ("r17_s1_gen", "r17_s1_gen", END_LEAGUE_DIR / "r17_s1_gen.pt"),
    ]
    for nm in all_gen8_main_names:
        if nm == "r17_s1_gen":
            continue
        if float(vet_all[nm]["ood9_wr_pct"]) >= 90.0:
            mm_candidates.append((nm, nm, END_LEAGUE_DIR / f"{nm}.pt"))

    mm_eval_table: Dict[str, Dict[str, Any]] = {}
    for tag, label, ck_p in mm_candidates:
        aj = _run_full_audit_job(tag, "ckpt", ckpt_spec=f"{label}={ck_p.as_posix()}")
        sub = _read_json(aj)["subjects"][0]
        splits = sub["ood_splits_summary"]
        ood25 = float(splits["OOD25"]["wr_pct"])
        ood9 = float(splits["OOD9"]["wr_pct"])
        bp_dfa = float(sub["suites"]["dfa_ref"]["per_map"]["battle_park"]["wr_pct"])
        g10_wr = float(sub["suites"]["gauntlet_10bot"]["macro_wr_pct"])
        v4_wr = float(sub["suites"]["v4_heldout"]["ho3_mean_score_pct"])
        bc_wr = float(sub["suites"]["ood9"]["per_map"]["bloon_circles"]["wr_pct"])
        passes_mm = (ood25 >= 94.0) and (ood9 >= 88.0) and (bp_dfa >= 90.0)
        mm_eval_table[label] = {
            "label": label,
            "ckpt": ck_p.as_posix(),
            "ood25_wr_pct": ood25,
            "ood9_wr_pct": ood9,
            "bloon_circles_wr_pct": bc_wr,
            "battle_park_dfa_ref_wr_pct": bp_dfa,
            "ten_bot_macro_wr_pct": g10_wr,
            "ho3_v4_mean_wr_pct": v4_wr,
            "passes_multimap_gate": passes_mm,
        }
        _log(
            f"[Multi-Map Candidate] {label:16s}: OOD25={ood25:.2f}%, OOD9={ood9:.2f}%, "
            f"bloon_circles={bc_wr:.1f}%, bp_DfaRef={bp_dfa:.1f}%, 10-Bot={g10_wr:.2f}%, "
            f"3-HO_V4={v4_wr:.2f}%, passes_gate={passes_mm}"
        )

    inc = mm_eval_table["r16_s1_gen"]
    inc_ood25 = float(inc["ood25_wr_pct"])
    inc_ood9 = float(inc["ood9_wr_pct"])
    inc_10bot = float(inc["ten_bot_macro_wr_pct"])
    inc_v4 = float(inc["ho3_v4_mean_wr_pct"])
    passing_gen8 = [
        rec for lbl, rec in mm_eval_table.items()
        if lbl != "r16_s1_gen"
        and rec["passes_multimap_gate"]
        and float(rec["ood25_wr_pct"]) > inc_ood25
        and float(rec["ood9_wr_pct"]) >= inc_ood9 - 0.5
        and float(rec["ten_bot_macro_wr_pct"]) >= inc_10bot - 0.5
        and float(rec["ho3_v4_mean_wr_pct"]) >= inc_v4 - 1.5
    ]
    if passing_gen8:
        selected_mm = max(
            passing_gen8,
            key=lambda r: (float(r["ood25_wr_pct"]), float(r["ood9_wr_pct"]), float(r["battle_park_dfa_ref_wr_pct"])),
        )
        mm_selection_reason = (
            f"Promoted Gen-8 {selected_mm['label']} (OOD25={selected_mm['ood25_wr_pct']:.2f}% > "
            f"incumbent r16_s1_gen {inc_ood25:.2f}%, OOD9={selected_mm['ood9_wr_pct']:.2f}% vs {inc_ood9:.2f}%, "
            f"10-Bot={selected_mm['ten_bot_macro_wr_pct']:.2f}%, V4={selected_mm['ho3_v4_mean_wr_pct']:.2f}%)"
        )
    else:
        selected_mm = inc
        mm_selection_reason = (
            f"Strict incumbent protection retained r16_s1_gen (OOD25={inc_ood25:.2f}%, "
            f"OOD9={inc_ood9:.2f}%, 10-Bot={inc_10bot:.2f}%, V4={inc_v4:.2f}%) "
            f"because no Gen-8 candidate strictly beat OOD25 without regressing OOD9/10-Bot/V4"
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

    # Extra CPU verification via btdb_live/v5_adapter.py directly
    _run_cmd(
        [
            PY_EXE, "-c",
            (
                "import btdb_live.v5_adapter as va; "
                f"r = va.load_v5_deploy_router('{deploy_router.as_posix()}', device='cpu'); "
                "print('[CPU-VERIFY] Router loaded:', type(r).__name__, 'offside:', r.select_bundle('offside') is not None, "
                "'battle_park:', r.select_bundle('battle_park') is not None)"
            ),
        ],
        desc="CPU-verify deploy_router.json via btdb_live/v5_adapter.py",
        check=False,
    )

    summary = {
        "updated_utc": _utc_now(),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "deploy_minimax_post_main_exact": _summarize_dm(dm_pm_exact),
        "deploy_minimax_post_main_basin_floored": _summarize_dm(dm_pm_floored),
        "deploy_minimax_post_main": dm_pm_active_sum,
        "deploy_bundle_post_main": bundle_pm.as_posix(),
        "exploiters": exploiters_report,
        "exp_h2h_self_vs_cross": {
            "wdl": f"{exp_h2h_cell['w']}-{exp_h2h_cell['d']}-{exp_h2h_cell['l']}",
            "wr_pct": round(100.0 * float(M_23[21, 22]), 3),
            "ci95": [round(100.0 * float(exp_h2h_cell["ci_lo"]), 3), round(100.0 * float(exp_h2h_cell["ci_hi"]), 3)],
            "seat_skew_pp": exp_h2h_cell.get("seat_skew_pp"),
        },
        "end_population": end_pop,
        "deploy_minimax_end": _summarize_dm(dm_end_exact),
        "deploy_minimax_end_basin_floored": _summarize_dm(dm_end_floored),
        "improved_over_r16_offside": bool(end_exact_pct < 72.3945),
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
            "post_main_exact_minimax_wr_pct": summary["deploy_minimax_post_main_exact"]["minimax_attacker_wr_pct"],
            "post_main_hard_basin_minimax_wr_pct": summary["deploy_minimax_post_main"]["minimax_attacker_wr_pct"],
            "end_minimax_wr_pct": summary["deploy_minimax_end"]["minimax_attacker_wr_pct"],
            "end_basin_floored_wr_pct": summary["deploy_minimax_end_basin_floored"]["minimax_attacker_wr_pct"],
            "multimap_selected": selected_mm["label"],
        },
    )
    _log(f"=== STAGE 3 COMPLETE ({summary['elapsed_s']:.1f}s) ===")
    return summary


# =============================================================================
# Stage 4 — Full 6-Dim + OOD25 + Mirror-Balanced Forks + True Game-Sampled
#           Unified Ensemble Audits + True Game-Sampled vs Exploiters + 20g Forensics
# =============================================================================

def run_stage4() -> Dict[str, Any]:
    _log("=== STAGE 4: Full 6-Dim + OOD25 + MirrorForks + Game-Sampled Ensembles + 20g Forensics ===")
    t0 = time.perf_counter()
    sim_hash = _verify_offside_sim_hash()
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    FORENSICS_DIR.mkdir(parents=True, exist_ok=True)
    s3 = _read_json(LOG_ROOT / "stage3_summary.json")

    jobs: List[Dict[str, Any]] = [
        {"tag": "r17_s1_gen", "mode": "ckpt", "spec": f"r17_s1_gen={(END_LEAGUE_DIR / 'r17_s1_gen.pt').as_posix()}"},
        {"tag": "r17_s2_jugg_def", "mode": "ckpt", "spec": f"r17_s2_jugg_def={(END_LEAGUE_DIR / 'r17_s2_jugg_def.pt').as_posix()}"},
        {"tag": "r17_s3_tempo_jugg", "mode": "ckpt", "spec": f"r17_s3_tempo_jugg={(END_LEAGUE_DIR / 'r17_s3_tempo_jugg.pt').as_posix()}"},
        {"tag": "r17_s4_jugg_macro", "mode": "ckpt", "spec": f"r17_s4_jugg_macro={(END_LEAGUE_DIR / 'r17_s4_jugg_macro.pt').as_posix()}"},
        {"tag": "r17_s5_counter_jugg", "mode": "ckpt", "spec": f"r17_s5_counter_jugg={(END_LEAGUE_DIR / 'r17_s5_counter_jugg.pt').as_posix()}"},
        {"tag": "r17_s6_counter_tempo", "mode": "ckpt", "spec": f"r17_s6_counter_tempo={(END_LEAGUE_DIR / 'r17_s6_counter_tempo.pt').as_posix()}"},
        {"tag": "exp_r17_self", "mode": "ckpt", "spec": f"exp_r17_self={(END_LEAGUE_DIR / 'exp_r17_self.pt').as_posix()}"},
        {"tag": "exp_r17_cross", "mode": "ckpt", "spec": f"exp_r17_cross={(END_LEAGUE_DIR / 'exp_r17_cross.pt').as_posix()}"},
        {"tag": "r16_s1_gen_rebaseline", "mode": "ckpt", "spec": f"r16_s1_gen={(END_LEAGUE_DIR / 'r16_s1_gen.pt').as_posix()}"},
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

    # True Game-Sampled Offside Portfolios vs exp_r17_self & exp_r17_cross (400g mirrored each)
    gs_exp_json = AUDIT_DIR / "game_sampled_portfolios_vs_exp_r17.json"
    if _is_done("stage4_gs_vs_exp") and gs_exp_json.is_file():
        gs_vs_exp = _read_json(gs_exp_json)
    else:
        gs_vs_exp: Dict[str, Any] = {}
        for p_lbl, p_json in (
            ("post_wave_b_hard_basin", LOG_ROOT / "payoff_post_main_deploy_minimax.json"),
            ("end_exact_lp", LOG_ROOT / "payoff_end_deploy_minimax.json"),
        ):
            gs_vs_exp[p_lbl] = {}
            for e_i, e_lbl in enumerate(("exp_r17_self", "exp_r17_cross")):
                res = _eval_true_game_sampled_portfolio_vs_ckpt(
                    p_json, END_LEAGUE_DIR / f"{e_lbl}.pt", n_games=400, seed=174800 + e_i * 50, sim_hash=sim_hash
                )
                gs_vs_exp[p_lbl][e_lbl] = res
                _log(
                    f"[True Game-Sampled] {p_lbl} vs {e_lbl}: portfolio={res['portfolio_wdl']} "
                    f"({res['portfolio_wr_pct']:.2f}% [{res['portfolio_ci95_paired_boot'][0]:.1f},{res['portfolio_ci95_paired_boot'][1]:.1f}]%, "
                    f"skew={res['seat_skew_pp']:+.2f}pp) | {e_lbl} WR={res['opponent_wr_pct']:.2f}%"
                )
        _write_json_atomic(gs_exp_json, gs_vs_exp)
        _mark_done("stage4_gs_vs_exp", {"out_json": gs_exp_json.as_posix()})

    # 20g Forensics (resumable per matchup)
    pm_w = s3["deploy_minimax_post_main"]["weights_by_name"]
    top_def = max(pm_w.items(), key=lambda kv: (float(kv[1]), kv[0]))[0]
    forensics_specs = [
        {
            "tag": "r17_s1_gen_bloon_circles_vs_Grandmaster",
            "ckpt_a": END_LEAGUE_DIR / "r17_s1_gen.pt",
            "bot_mode": "Grandmaster",
            "map_path": BLOON_CIRCLES_MAP,
            "mirrored": False,
        },
        {
            "tag": "r17_s2_jugg_def_vs_exp_r16_self",
            "ckpt_a": END_LEAGUE_DIR / "r17_s2_jugg_def.pt",
            "ckpt_b": END_LEAGUE_DIR / "exp_r16_self.pt",
            "map_path": OFFSIDE_MAP,
            "mirrored": True,
        },
        {
            "tag": "r17_s2_jugg_def_vs_exp_r16_cross",
            "ckpt_a": END_LEAGUE_DIR / "r17_s2_jugg_def.pt",
            "ckpt_b": END_LEAGUE_DIR / "exp_r16_cross.pt",
            "map_path": OFFSIDE_MAP,
            "mirrored": True,
        },
        {
            "tag": "r17_s2_jugg_def_vs_mode32_punisher",
            "ckpt_a": END_LEAGUE_DIR / "r17_s2_jugg_def.pt",
            "bot_mode": "32",
            "map_path": OFFSIDE_MAP,
            "mirrored": False,
        },
        {
            "tag": f"exp_r17_self_vs_{top_def}",
            "ckpt_a": END_LEAGUE_DIR / "exp_r17_self.pt",
            "ckpt_b": END_LEAGUE_DIR / f"{top_def}.pt",
            "map_path": OFFSIDE_MAP,
            "mirrored": True,
        },
        {
            "tag": f"exp_r17_cross_vs_{top_def}",
            "ckpt_a": END_LEAGUE_DIR / "exp_r17_cross.pt",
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
        "game_sampled_portfolios_vs_exp_r17": gs_vs_exp,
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
    ap = argparse.ArgumentParser(description="R17 (Gen 8) 2-Round Mini-PSRO Unified QRE-PSRO GPU Campaign")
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

    _log(f"[R17 CAMPAIGN EXIT] stage={st} total_wall={time.perf_counter() - t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
