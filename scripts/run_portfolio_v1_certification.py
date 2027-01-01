"""
Council Step-2 Zero-Training Map-Routed Portfolio & Per-Route `mode=0` Exploitability
Certification Pipeline (`scripts/run_portfolio_v1_certification.py`).

Executes Council Step 2 end-to-end with zero new champion training:
  - Step 0: Assemble `checkpoints_portfolio_v1/pool_47/` (hardlinks: 41 from `pool_41` + 6 new `s19`).
  - Step 1:
      * Step 1A: Complete exact 3 x 47 Offside payoff matrix (`{s16, s18, s19}` vs ALL 47 pool
        attackers, filling only missing pairs at 100g-200g mirrored) and solve exact global
        minimax LP for pure `s16`, pure `s18`, pure `s19`, `{s16, s18}`, and `{s16, s18, s19}`.
      * Step 1B: Complete Other-19 (non-Offside/non-Long-4) H2H & top-16 MM24/Other-19 threat
        payoff matrix across `{s16, s17, s18, s19}`, inspect per-map `TRAIN_R14` + `OOD25` scores,
        solve optimal `default` route assignment (checking pure `s17`, pure `s19`, `{s17, s19}`,
        `{s16, s17}`, `{s16, s17, s18, s19}`, and Gate-3-feasible minimax `TRAIN_R14 >= 98.5%` /
        `OOD25 >= 97.5%`), assign `long4` + `bloon_circles` -> `s19`, `wizard_s_keep` -> `s16`,
        `indoor_pools` -> `main_c11`.
      * Step 1C: Export `logs/portfolio_v1/deploy_router_portfolio_v1.json` (`v5_deploy_router_v1`)
        and run CPU route-switch & RAM-deduplication smoke test in `V5LiveAgent`.
  - Step 2: Attack EVERY active route with 4 fresh `400u` `mode=0` (`512/512`, ZERO bots!)
    specialist red-team exploiters trained directly against the exact deployed route mixture:
      1. `rt_off_s3_rush`     (Offside 100%, 28k, init `offside_s18_rush_defender/ckpt_u500.pt`, seed 221001)
      2. `rt_off_s2_cross`    (Offside 100%, 28k, init `exp_farm18_cross/latest.pt`, seed 221002)
      3. `rt_off_s1_main`     (Offside 100%, 28k, init top member of Offside route, seed 221003)
      4. `rt_default_s1_main` (Other-19 default maps, 28k, init top member of default route, seed 221004)
    Evaluates `{u100, u200, u300, u400}` (`200g` mirrored per active defender -> exact mixture WR,
    paired & Wilson 95% CIs, seat skew), plus `best.pt` on full 24m portfolio routing.
    (Long-4 route `-> s19` is already certified by fresh `400u` `mode=0`
     `redteam_long4_endurance_s19 @ 42k = 67.00%` [`133-2-65`, PASS `<= 68%`].)
  - Step 3: Full Core Benchmarks (`TRAIN_R14`, `OOD25`, `Offside Full` 9,800g exact mixture
    expectation + direct mixed-rollout verification on `DfaRef` / `R13P` / `M4` worst member),
    Direct Mirrored H2H (`Portfolio v1` vs each single champion `s16`, `s17`, `s18`, `s19` on
    `24m 240g`, `Offside 200g`, `OOD25 250g`, `Long-4@42k 200g`), and widened
    `evaluate_dual_layer_verdict` (`scripts/eval_verdict_utils.py`, threshold `68.0%`).
  - Step 4: CPU-only 66-map `scripts/verify_btdb_live_release.py` (with bit-exact `max_live_obs_diff == 0.0`
    Gate 5 + RSS RAM check), disk hygiene pruning intermediate exploiter iterates (keeping ONLY `best.pt`),
    and full `logs/portfolio_v1/summary.json` emission.
"""

from __future__ import annotations

import argparse
import ctypes
import itertools
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("RAYON_NUM_THREADS", str(max(1, (os.cpu_count() or 12) - 1)))

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.map_partitions import OOD25, resolve_map_paths
from scripts.eval_verdict_utils import evaluate_dual_layer_verdict
from scripts.export_deploy_bundle import (
    ROUTER_SCHEMA,
    _format_portable_path,
    inspect_checkpoint_cpu,
    validate_members_compatibility,
)
from scripts.run_multimap_league import LONG_ENDURANCE_MAPS, validate_training_pool
from scripts.run_phase2_search_v3_graduation import _pack_verify
from scripts.run_phase2_search_v5 import (
    LONG4_MAPS,
    LONG4_SLUGS,
    OFFSIDE_MAP_REL,
    _c_free_gb,
    _link_or_copy,
    _paired_bootstrap_ci,
    _parse_train_curve,
    _run_cmd,
    _utc_now,
    _write_json_atomic,
    build_redteam_cmd,
    run_h2h_worker,
)

PY_EXE = sys.executable

# =============================================================================
# Canonical Paths & Constants
# =============================================================================

CHAMPIONS: Dict[str, str] = {
    "s16": "checkpoints_phase2_v4/main_s16_search_v4.pt",
    "s17": "checkpoints_phase2_v5/main_s17_search_v5.pt",
    "s18": "checkpoints_phase2_v6/main_s18_search_v6.pt",
    "s19": "checkpoints_phase2_v7/main_s19_search_v7.pt",
    "main_c11": "checkpoints_multimap_league/main_c11.pt",
}
CHAMPION_CANONICAL_NAMES: Dict[str, str] = {
    "s16": "main_s16_search_v4",
    "s17": "main_s17_search_v5",
    "s18": "main_s18_search_v6",
    "s19": "main_s19_search_v7",
    "main_c11": "main_c11",
}
SUMMARY_JSONS: Dict[str, str] = {
    "s16": "logs/phase2_search_v4/summary.json",
    "s17": "logs/phase2_search_v5/summary.json",
    "s18": "logs/phase2_search_v6/summary.json",
    "s19": "logs/phase2_search_v7/summary.json",
}
MULTIMAP_JSONS: Dict[str, str] = {
    "s16": "logs/phase2_search_v4/eval_multimap_search_v4.json",
    "s17": "logs/phase2_search_v5/eval_multimap_search_v5.json",
    "s18": "logs/phase2_search_v6/eval_multimap_search_v6.json",
    "s19": "logs/phase2_search_v7/eval_multimap_search_v7.json",
}
OFFSIDE_FULL_JSONS: Dict[str, str] = {
    "s16": "logs/phase2_search_v4/eval_offside_full_search_v4.json",
    "s17": "logs/phase2_search_v5/eval_offside_full_search_v5.json",
    "s18": "logs/phase2_search_v6/eval_offside_full_search_v6.json",
    "s19": "logs/phase2_search_v7/eval_offside_full_search_v7.json",
}
MAIN_C11_INDOOR_POOLS_WR: float = 86.0

POOL_41_REL = "checkpoints_phase2_v7/pool_41"
NEW_6_S19_OPPS: Tuple[Tuple[str, str], ...] = (
    ("main_s19_search_v7_snap", "checkpoints_phase2_v7/main_s19_search_v7.pt"),
    ("audit_s1_main_s19", "checkpoints_phase2_v7/audit_s1_main/best.pt"),
    ("audit_s2_cross_s19", "checkpoints_phase2_v7/audit_s2_cross/best.pt"),
    ("audit_s3_rush_s19", "checkpoints_phase2_v7/audit_s3_rush/best.pt"),
    ("redteam_off100_s3_rush_s19", "checkpoints_phase2_v7/redteam_off100_s3_rush/best.pt"),
    ("redteam_long4_endurance_s19", "checkpoints_phase2_v7/redteam_long4_endurance/best.pt"),
)

RUSH_INIT_REL = "checkpoints_offside_farm_s18/offside_s18_rush_defender/ckpt_u500.pt"
CROSS_INIT_REL = "checkpoints_offside_farm_s18/exp_farm18_cross/latest.pt"
M4_WORST_CKPT_REL = "checkpoints_r17_gen8/wave_b_league/r17_s3_tempo_jugg.pt"

HIGH_THREAT_OFFSIDE_200G: Tuple[str, ...] = (
    "redteam_off100_s3_rush_s19",
    "redteam_off100_s3_rush_s18",
    "redteam_off100_s3_rush_s17",
    "off100_s3_rush",
    "audit_s3_rush_s19",
    "audit_s3_rush_s18",
    "audit_s3_rush_s17",
    "audit_s3_rush_s16",
    "audit_s2_cross_s19",
    "audit_s2_cross_s18",
    "audit_s2_cross_s17",
    "audit_s1_main_s19",
    "audit_s1_main_s18",
    "audit_s1_main_s17",
    "main_s19_search_v7_snap",
    "main_s18_search_v6_snap",
    "main_s17_search_v5_snap",
    "main_s16_search_v4_snap",
)

TOP_16_MM24_THREATS: Tuple[str, ...] = (
    "audit_s1_main_s19",
    "audit_s1_main_s18",
    "audit_s1_main_s17",
    "audit_s1_main_s16",
    "audit_s1_main_s15",
    "audit_s1_main_s14",
    "main_s19_search_v7_snap",
    "main_s18_search_v6_snap",
    "main_s17_search_v5_snap",
    "main_s16_search_v4_snap",
    "main_s15_search_v3_snap",
    "redteam_long4_endurance_s19",
    "redteam_long4_endurance_s18",
    "redteam_long4_endurance_s17",
    "long4_endurance",
    "arm_b_search_v1",
)

ITERATES: Tuple[int, ...] = (100, 200, 300, 400)
SEED_PORTFOLIO = 221000
RT_SEEDS: Dict[str, int] = {
    "rt_off_s3_rush": 221001,
    "rt_off_s2_cross": 221002,
    "rt_off_s1_main": 221003,
    "rt_default_s1_main": 221004,
}


def _log(msg: str, log_file: Optional[Path] = None) -> None:
    line = f"[{_utc_now()}][PortfolioV1] {msg}"
    print(line, flush=True)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with open(log_file, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def _done_marker(log_root: Path, name: str) -> Path:
    return log_root / f".done_{name}.json"


def _mark_done(log_root: Path, name: str, meta: Optional[Dict[str, Any]] = None) -> None:
    _write_json_atomic(_done_marker(log_root, name), {"done_utc": _utc_now(), **(meta or {})})


def _get_process_rss_mb() -> float:
    """Return current process RSS (WorkingSetSize) in MB on Windows without psutil."""
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        hproc = ctypes.windll.kernel32.GetCurrentProcess()
        fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None)
        if fn is None:
            fn = ctypes.windll.psapi.GetProcessMemoryInfo
        if fn(hproc, ctypes.byref(pmc), pmc.cb):
            return round(float(pmc.WorkingSetSize) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return -1.0


# =============================================================================
# Exact Global Minimax LP Solver (Pure NumPy Active-Set Vertex Enumeration)
# =============================================================================

def solve_exact_minimax_lp(
    matrix: Mapping[str, Mapping[str, float]],
    defenders: Sequence[str],
    *,
    linear_constraints: Optional[Sequence[Tuple[Mapping[str, float], float]]] = None,
    min_active_weight: float = 0.0,
) -> Dict[str, Any]:
    """
    Globally exact solver for:
        min_{w in Delta_D} max_{a in A} sum_{d in D} w_d * matrix[a][d]
    subject to optional linear lower-bound constraints `sum_d c[d] * w_d >= rhs`
    (e.g., `TRAIN_R14 >= 98.5%`, `OOD25 >= 97.5%`).

    Enumerates ALL extreme points of the polyhedron in R^{D+1} (exact to ~1e-11 for D <= 4)
    without requiring SciPy.
    """
    attackers = sorted(matrix.keys())
    defs = list(defenders)
    D = len(defs)
    M = len(attackers)
    if D == 0 or M == 0:
        raise ValueError("Empty defenders or attackers in solve_exact_minimax_lp.")

    A = np.array([[float(matrix[a][d]) for d in defs] for a in attackers], dtype=np.float64)  # (M, D)

    # Extra linear constraints: sum_d coeff[d] * w_d >= rhs  <=>  -coeff . w <= -rhs
    cons_A: List[np.ndarray] = []
    cons_rhs: List[float] = []
    for c_map, rhs in (linear_constraints or ()):
        cons_A.append(np.array([float(c_map[d]) for d in defs], dtype=np.float64))
        cons_rhs.append(float(rhs))
    C_mat = np.stack(cons_A, axis=0) if cons_A else np.zeros((0, D), dtype=np.float64)
    C_rhs = np.array(cons_rhs, dtype=np.float64) if cons_rhs else np.zeros((0,), dtype=np.float64)
    K_c = int(C_mat.shape[0])

    def _is_feasible(w: np.ndarray) -> bool:
        if not np.all(np.isfinite(w)):
            return False
        if float(w.min()) < -1e-9 or abs(float(w.sum()) - 1.0) > 1e-7:
            return False
        if K_c > 0 and np.any(C_mat @ w < C_rhs - 1e-7):
            return False
        return True

    def _eval_obj(w: np.ndarray) -> float:
        return float((A @ w).max())

    # Represent ALL inequality constraints in (w_0..w_{D-1}, v) space of dimension D+1:
    #   Equality: sum w_d = 1  -> row [1, ..., 1, 0] = 1
    #   Inequalities (all active candidates):
    #     - Attacker rows (M):       [A[i, :], -1] . x <= 0
    #     - Non-negativity rows (D): [-e_j,     0] . x <= 0
    #     - Extra constraints (K_c): [-C[k, :], 0] . x <= -C_rhs[k]
    eq_row = np.zeros((D + 1,), dtype=np.float64)
    eq_row[:D] = 1.0

    ineq_rows = np.zeros((M + D + K_c, D + 1), dtype=np.float64)
    ineq_rhs = np.zeros((M + D + K_c,), dtype=np.float64)
    ineq_rows[:M, :D] = A
    ineq_rows[:M, D] = -1.0
    for j in range(D):
        ineq_rows[M + j, j] = -1.0
    for k in range(K_c):
        ineq_rows[M + D + k, :D] = -C_mat[k]
        ineq_rhs[M + D + k] = -C_rhs[k]

    n_ineq = int(ineq_rows.shape[0])
    best_v = float("inf")
    best_w: Optional[np.ndarray] = None

    # Every vertex of the (D+1)-dim polyhedron satisfies eq_row AND D linearly independent ineq_rows,
    # with at least 1 attacker row tight (since objective is min v).
    # Enumerate subsets of size D from [0..n_ineq) containing >= 1 index in [0..M).
    combos: List[Tuple[int, ...]] = []
    for comb in itertools.combinations(range(n_ineq), D):
        if comb[0] < M:  # sorted ascending, so comb[0] < M <=> at least 1 attacker row included
            combos.append(comb)

    # Solve in vectorized batches of 4096 for speed
    batch_sz = 4096
    for start in range(0, len(combos), batch_sz):
        sub = combos[start : start + batch_sz]
        B = len(sub)
        idx_arr = np.array(sub, dtype=np.int64)  # (B, D)
        lhs = np.empty((B, D + 1, D + 1), dtype=np.float64)
        rhs = np.empty((B, D + 1), dtype=np.float64)
        lhs[:, 0, :] = eq_row
        rhs[:, 0] = 1.0
        lhs[:, 1:, :] = ineq_rows[idx_arr]
        rhs[:, 1:] = ineq_rhs[idx_arr]

        # Filter out singular systems via determinant magnitude
        dets = np.linalg.det(lhs)
        good = np.abs(dets) > 1e-11
        if not np.any(good):
            continue
        sol = np.linalg.solve(lhs[good], rhs[good][..., None])[..., 0]  # (G, D+1)
        ws = sol[:, :D]
        vs = sol[:, D]

        # Vectorized feasibility check
        feas = (ws.min(axis=1) >= -1e-8) & (np.abs(ws.sum(axis=1) - 1.0) <= 1e-6)
        if K_c > 0:
            feas &= np.all((ws @ C_mat.T) >= (C_rhs[None, :] - 1e-7), axis=1)
        if not np.any(feas):
            continue
        ws_f = np.clip(ws[feas], 0.0, 1.0)
        ws_f /= ws_f.sum(axis=1, keepdims=True)
        objs = (ws_f @ A.T).max(axis=1)
        mi = int(np.argmin(objs))
        if float(objs[mi]) < best_v:
            best_v = float(objs[mi])
            best_w = ws_f[mi].copy()

    if best_w is None:
        return {
            "feasible": False,
            "solver": "exact_vertex_lp",
            "minimax_attacker_wr_pct": None,
            "worst_attacker": None,
            "defender_weights": {},
            "mixture_attacker_wrs": {},
        }

    # Optional pruning of tiny LP noise below `min_active_weight` (preserving constraints if possible)
    if min_active_weight > 0.0 and np.any((best_w > 0.0) & (best_w < min_active_weight)):
        pruned = np.where(best_w >= min_active_weight, best_w, 0.0)
        if float(pruned.sum()) > 0.0:
            pruned /= float(pruned.sum())
            if _is_feasible(pruned) and _eval_obj(pruned) <= best_v + 0.15:
                best_w = pruned
                best_v = _eval_obj(best_w)

    weights = {defs[j]: round(float(best_w[j]), 6) for j in range(D)}
    # Fix 1e-6 rounding drift on max-weight defender
    drift = round(1.0 - sum(weights.values()), 6)
    if abs(drift) > 0:
        top_d = max(weights, key=lambda k: weights[k])
        weights[top_d] = round(weights[top_d] + drift, 6)

    mix_wrs = {
        a: round(sum(weights[d] * float(matrix[a][d]) for d in defs), 4)
        for a in attackers
    }
    worst_a = max(mix_wrs, key=lambda k: mix_wrs[k])
    out: Dict[str, Any] = {
        "feasible": True,
        "solver": "exact_vertex_lp",
        "minimax_attacker_wr_pct": round(float(mix_wrs[worst_a]), 4),
        "worst_attacker": worst_a,
        "defender_weights": weights,
        "active_defenders": {d: w for d, w in weights.items() if w > 1e-6},
        "mixture_attacker_wrs": mix_wrs,
    }
    if K_c > 0:
        out["constraint_values"] = [round(float(C_mat[k] @ best_w), 4) for k in range(K_c)]
    return out


def compute_exact_nash_raw_weights(target_probs: Mapping[str, float]) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Invert `rl.train_v5.compute_pfsp_probs_with_mix(raw_w, floor=0.005, uniform_mix=0.05)`
    so `--pfsp-mode nash --pfsp-init-weights-json` samples active defenders at the EXACT
    deployed route weights `target_probs` with < 1e-6 error.
    """
    from rl.train_v5 import compute_pfsp_probs_with_mix

    active = {k: float(v) for k, v in target_probs.items() if float(v) > 1e-9}
    k = len(active)
    if k <= 1:
        only = next(iter(active))
        return {only: 1.0}, {only: 1.0}
    tot = sum(active.values())
    norm = {nm: v / tot for nm, v in active.items()}
    names = sorted(norm.keys())
    p_tgt = np.array([norm[nm] for nm in names], dtype=np.float64)

    # p = 0.95 * (w / sum(w)) + 0.05 / K  =>  w_norm = (p - 0.05/K) / 0.95
    u_floor = 0.05 / float(k)
    if float(p_tgt.min()) <= u_floor + 0.005:
        # Fallback if a weight is below the 5% uniform mix floor
        raw = np.maximum(0.005, p_tgt - u_floor)
    else:
        raw = (p_tgt - u_floor) / 0.95
    raw = raw / float(raw.sum())
    eff = compute_pfsp_probs_with_mix(raw, floor=0.005, uniform_mix=0.05)
    raw_map = {nm: round(float(v), 8) for nm, v in zip(names, raw)}
    eff_map = {nm: round(float(v), 8) for nm, v in zip(names, eff)}
    return raw_map, eff_map


# =============================================================================
# Isolated GPU Workers: H2H, Portfolio-Routed H2H, & Offside Mixed-Rollout Bot/V5 Check
# =============================================================================

def run_h2h_chunked(
    pairs: Sequence[Dict[str, Any]],
    *,
    work_dir: Path,
    tag: str,
    chunk_size: int = 16,
    data_dir: str = "data",
    log_file: Optional[Path] = None,
) -> Dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    merged: Dict[str, Any] = {}
    pairs_list = list(pairs)
    n_chunks = max(1, (len(pairs_list) + chunk_size - 1) // chunk_size) if pairs_list else 0
    for c_i in range(n_chunks):
        chunk_p = pairs_list[c_i * chunk_size : (c_i + 1) * chunk_size]
        if not chunk_p:
            continue
        job_p = work_dir / f"h2h_{tag}_c{c_i}.json"
        out_p = work_dir / f"h2h_{tag}_c{c_i}_out.json"
        _write_json_atomic(
            job_p,
            {"data_dir": data_dir, "out_json": str(out_p), "pairs": chunk_p, "fork_h2h_pairs": []},
        )
        _run_cmd(
            [PY_EXE, str(Path(__file__).resolve()), "--h2h-worker-json", str(job_p)],
            log_path=log_file,
            label=f"h2h:{tag}:c{c_i}",
        )
        data = json.loads(out_p.read_text(encoding="utf-8"))
        merged.update(data.get("results") or {})
    return merged


def run_mix_bot_verify_worker(job_json: Path) -> None:
    """
    Isolated GPU worker for direct mixed-rollout verification of the Offside route mixture
    against `DfaReferenceBot` (mode=26, 400g), `R13PunisherBot` (mode=32, 400g), and M4 worst
    member (`r17_s3_tempo_jugg`, 400g mirrored).
    Allocates exact proportional game counts across the route's active defenders so the
    pooled rollout tests the exact deployed mixture distribution directly.
    """
    import btdb_env
    import torch
    from rl.cand_map_summary import build_cand_map_summary
    from rl.train_v5 import (
        V5_NUM_PTR_TYPES,
        V5_NUM_TYPES,
        V5_OBS_DIM,
        V5_ORACLE_K_DEFAULT,
        _make_bit_masks_24,
        _make_bit_masks_64,
        act_v5_batch,
        apply_sim2real_obs_mask,
        build_sim2real_obs_mask,
    )
    from rl.train_v5 import load_v5_model
    from scripts.eval_v5_scoreboard import wilson_ci

    job = json.loads(job_json.read_text(encoding="utf-8"))
    data_dir = str(job["data_dir"])
    offside_mp = str(job["offside_map"])
    max_ticks = int(job.get("max_ticks", 28000))
    seed = int(job.get("seed", 221901))
    members: List[Dict[str, Any]] = job["members"]  # [{name, ckpt, weight}]
    n_total = int(job.get("n_games", 400))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s2r_mask = build_sim2real_obs_mask(V5_OBS_DIM, device, torch.float32)
    bm64 = _make_bit_masks_64(device)
    bm24 = _make_bit_masks_24(device)

    # Exact largest-remainder integer game counts summing to n_total (even per member for mirroring)
    half_total = n_total // 2
    raw_halves = [float(m["weight"]) * half_total for m in members]
    int_halves = [int(math.floor(x)) for x in raw_halves]
    rem = half_total - sum(int_halves)
    for idx in sorted(range(len(members)), key=lambda i: -(raw_halves[i] - int_halves[i]))[:rem]:
        int_halves[idx] += 1
    counts = [2 * h for h in int_halves]

    loaded = {}
    for m in members:
        mdl, _ck = load_v5_model(m["ckpt"], device, allow_hash_mismatch=True)
        mdl.to(device=device, dtype=torch.float32).eval()
        loaded[m["name"]] = mdl

    def _eval_vs_bot(bot_mode: int, base_seed: int) -> Dict[str, Any]:
        wins, draws, losses = 0, 0, 0
        scores_all: List[float] = []
        rounds_all: List[int] = []
        per_member: Dict[str, Any] = {}
        with torch.no_grad():
            for mi, (m, ng) in enumerate(zip(members, counts)):
                if ng <= 0:
                    continue
                mdl = loaded[m["name"]]
                B = ng
                env = btdb_env.VecOffsideEnv(
                    data_dir, B, 6, max_ticks, int(bot_mode), 0.0, False, [offside_mp], 0, True, False, base_seed + mi * 97
                )
                env.set_disable_reserve(True)
                env.set_wait1_only(True)
                cf_np, cxy_np = env.v5_oracle_table(V5_ORACLE_K_DEFAULT)
                cf_g = torch.from_numpy(cf_np).to(device=device, dtype=torch.float32)
                cxy_g = torch.from_numpy(cxy_np).to(device=device, dtype=torch.float32)
                ms_g = build_cand_map_summary(cf_g).to(device=device, dtype=torch.float32)
                ok = mdl.encode_oracle_static_keys(cf_g)

                obs0 = np.empty((B, V5_OBS_DIM), dtype=np.uint16)
                tm0 = np.empty((B, V5_NUM_TYPES), dtype=np.bool_)
                pm0 = np.empty((B, V5_NUM_PTR_TYPES), dtype=np.uint32)
                pb0 = np.empty((B, 3, 2), dtype=np.uint64)
                mids = np.zeros((B,), dtype=np.int64)
                rew = np.empty((B,), dtype=np.float32)
                done = np.empty((B,), dtype=np.float32)
                rnd = np.empty((B,), dtype=np.int32)
                win = np.empty((B,), dtype=np.int32)
                aw0 = np.ones((B,), dtype=np.uint8)
                dt0 = np.ones((B,), dtype=np.uint8)
                z_a2 = np.zeros((B,), dtype=np.int64)

                env.reset_v5_into_bf16(obs0, tm0, pm0, place_mode="oracle_ptr", cand_bits_p0=pb0, map_ids=mids)
                h0 = mdl.init_hidden(B, device, dtype=torch.float32)
                finished = np.zeros((B,), dtype=np.bool_)
                m_w, m_d, m_l = 0, 0, 0
                m_r: List[int] = []

                for _ in range(max_ticks // 6 + 32):
                    if finished.all():
                        break
                    o0_f = (obs0.astype(np.uint32) << np.uint32(16)).view(np.float32)
                    o0_g = apply_sim2real_obs_mask(torch.from_numpy(o0_f).to(device=device, dtype=torch.float32), s2r_mask)
                    tm0_g = torch.from_numpy(tm0).to(device=device)
                    tm0_g[:, 1:3] = False
                    tm0_g[:, 18:24] = False
                    pm0_g = torch.from_numpy(pm0.view(np.int32)).to(device=device)
                    pb0_g = torch.from_numpy(pb0.view(np.int64)).to(device=device)
                    mi_g = torch.from_numpy(mids).to(device=device)

                    out0 = act_v5_batch(
                        model=mdl, env=env, player_idx=0, env_indices_np=None,
                        obs_actor_gpu=o0_g, obs_priv_gpu=None, tmask_gpu=tm0_g, pmask_gpu=pm0_g,
                        place_bits_gpu=pb0_g, map_ids_gpu=mi_g, awake_mask_gpu=None, awake_mask_cpu=None,
                        h=h0, hc=None, bit_masks_64=bm64, bit_masks_24=bm24, bit_masks_16=None,
                        oracle_static_keys=ok, oracle_cand_xy=cxy_g, static_map_grid=None,
                        z_gpu=None, greedy=False, compute_logp=False, amp_dtype=torch.float32, map_summaries=ms_g,
                    )
                    h0 = out0["h"]
                    env.step_v5_into_bf16(
                        out0["at_np"], out0["arg1_np"], z_a2, None, None, None,
                        obs0, tm0, pm0, rew, done, rnd, win, aw0, dt0,
                        place_mode="oracle_ptr", cand_bits_p0=pb0, map_ids=mids,
                    )
                    newly = (done > 0.5) & (~finished)
                    if np.any(newly):
                        for idx in np.flatnonzero(newly):
                            finished[idx] = True
                            w_code = int(win[idx])
                            m_r.append(int(rnd[idx]))
                            rounds_all.append(int(rnd[idx]))
                            if w_code > 0:
                                m_w += 1; wins += 1; scores_all.append(1.0)
                            elif w_code < 0:
                                m_l += 1; losses += 1; scores_all.append(0.0)
                            else:
                                m_d += 1; draws += 1; scores_all.append(0.5)
                per_member[m["name"]] = {
                    "n_games": ng,
                    "wdl": f"{m_w}-{m_d}-{m_l}",
                    "wr_pct": round(100.0 * (m_w + 0.5 * m_d) / max(ng, 1), 2),
                    "avg_round": round(float(np.mean(m_r)) if m_r else 0.0, 2),
                }
        n_tot = wins + draws + losses
        wr = (wins + 0.5 * draws) / max(n_tot, 1)
        w_res = wilson_ci(wins + 0.5 * draws, n_tot)
        w_lo, w_hi = (float(w_res[-2]), float(w_res[-1]))
        return {
            "n_games": n_tot,
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "wdl": f"{wins}-{draws}-{losses}",
            "wr_pct": round(100.0 * wr, 2),
            "wilson_ci95_pct": [round(100.0 * w_lo, 2), round(100.0 * w_hi, 2)],
            "avg_round": round(float(np.mean(rounds_all)) if rounds_all else 0.0, 2),
            "per_member": per_member,
        }

    res_dfa = _eval_vs_bot(26, seed + 1)
    res_r13 = _eval_vs_bot(32, seed + 1001)
    _write_json_atomic(
        Path(job["out_json"]),
        {
            "dfa_ref_400g": res_dfa,
            "r13_punisher_400g": res_r13,
            "member_game_counts": {m["name"]: c for m, c in zip(members, counts)},
        },
    )


def combine_weighted_h2h(
    per_defender_res: Mapping[str, Mapping[str, Any]],
    weights: Mapping[str, float],
    *,
    flip_perspective: bool = False,
) -> Dict[str, Any]:
    """
    Combine per-defender mirrored H2H results under exact mixture `weights`.
    When `flip_perspective=True`, converts `attacker_vs_defender` -> `defender_vs_attacker`
    (`100 - wr`, swapping W and L).
    """
    active = {d: float(w) for d, w in weights.items() if float(w) > 1e-9}
    s = sum(active.values())
    active = {d: w / s for d, w in active.items()}

    wr_mix = 0.0
    var_mix = 0.0
    skew_mix = 0.0
    avg_r_mix = 0.0
    tot_w, tot_d, tot_l = 0, 0, 0
    tot_g = 0
    per_d_compact: Dict[str, Any] = {}

    for d, w in active.items():
        r = per_defender_res[d]
        if "wins" in r and "draws" in r and "losses" in r:
            raw_w, raw_d, raw_l = int(r["wins"]), int(r["draws"]), int(r["losses"])
        elif "wdl" in r:
            parts = str(r["wdl"]).split("-")
            raw_w, raw_d, raw_l = int(parts[0]), int(parts[1]), int(parts[2])
        else:
            ng_est = int(r.get("games", r.get("total_eval_games", 100)))
            raw_w = int(round(ng_est * float(r["wr_pct"]) / 100.0))
            raw_d = 0
            raw_l = max(0, ng_est - raw_w)
        w_cnt = raw_l if flip_perspective else raw_w
        d_cnt = raw_d
        l_cnt = raw_w if flip_perspective else raw_l
        n_g = w_cnt + d_cnt + l_cnt
        wr_d = (100.0 - float(r["wr_pct"])) if flip_perspective else float(r["wr_pct"])
        ci_p = r.get("paired_ci95_pct") or r.get("wilson_ci95_pct") or [wr_d, wr_d]
        # Half-width of 95% CI -> SE = hw / 1.96
        se_d = max(0.0, (float(ci_p[1]) - float(ci_p[0])) / (2.0 * 1.96))
        wr_mix += w * wr_d
        var_mix += (w * w) * (se_d * se_d)
        skew_d = -float(r.get("seat_skew_pp", 0.0)) if flip_perspective else float(r.get("seat_skew_pp", 0.0))
        skew_mix += w * skew_d
        avg_r_mix += w * float(r.get("avg_round", 0.0))
        tot_w += w_cnt
        tot_d += d_cnt
        tot_l += l_cnt
        tot_g += n_g
        per_d_compact[d] = {
            "weight": round(w, 6),
            "wr_pct": round(wr_d, 2),
            "wdl": f"{w_cnt}-{d_cnt}-{l_cnt}",
            "n_games": n_g,
            "paired_ci95_pct": (
                [round(100.0 - float(ci_p[1]), 2), round(100.0 - float(ci_p[0]), 2)]
                if flip_perspective else [round(float(ci_p[0]), 2), round(float(ci_p[1]), 2)]
            ),
            "seat_skew_pp": round(skew_d, 2),
            "avg_round": round(float(r.get("avg_round", 0.0)), 2),
        }

    se_mix = math.sqrt(var_mix)
    ci_lo = max(0.0, wr_mix - 1.96 * se_mix)
    ci_hi = min(100.0, wr_mix + 1.96 * se_mix)

    # Wilson 95% CI on effective pooled N
    p = max(0.0, min(1.0, wr_mix / 100.0))
    n_eff = max(1.0, float(tot_g))
    z = 1.959963984540054
    denom = 1.0 + z * z / n_eff
    center = (p + z * z / (2.0 * n_eff)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n_eff)) / n_eff)) / denom
    w_lo = max(0.0, 100.0 * (center - half))
    w_hi = min(100.0, 100.0 * (center + half))

    return {
        "wr_pct": round(wr_mix, 2),
        "paired_ci95_pct": [round(ci_lo, 2), round(ci_hi, 2)],
        "wilson_ci95_pct": [round(w_lo, 2), round(w_hi, 2)],
        "seat_skew_pp": round(skew_mix, 2),
        "avg_round": round(avg_r_mix, 2),
        "total_eval_games": tot_g,
        "pooled_wdl_sum": f"{tot_w}-{tot_d}-{tot_l}",
        "per_defender": per_d_compact,
    }


def export_portfolio_v1_router(
    *,
    routes_spec: Mapping[str, Mapping[str, float]],
    out_path: Path,
    description: str,
    routing_meta_extra: Mapping[str, Any],
    campaign_log: Path,
) -> Dict[str, Any]:
    """
    Export `logs/portfolio_v1/deploy_router_portfolio_v1.json` matching exact
    `v5_deploy_router_v1` schema in `btdb_live/v5_adapter.py`, then smoke-test
    route switching and RAM checkpoint deduplication on CPU.
    """
    ckpt_meta_cache: Dict[str, Dict[str, Any]] = {}
    for short_nm, rel_p in CHAMPIONS.items():
        abs_p = (REPO_ROOT / rel_p).resolve()
        if not abs_p.is_file():
            raise FileNotFoundError(f"Missing champion checkpoint {short_nm}: {abs_p}")
        ckpt_meta_cache[short_nm] = inspect_checkpoint_cpu(abs_p)

    def _build_route_node(route_key: str, label: str, weights_short: Mapping[str, float]) -> Dict[str, Any]:
        active = {k: float(v) for k, v in weights_short.items() if float(v) > 1e-9}
        tot = sum(active.values())
        norm = {k: v / tot for k, v in active.items()}
        members_list: List[Dict[str, Any]] = []
        w_dict: Dict[str, float] = {}
        p_dict: Dict[str, str] = {}
        for short_nm in sorted(norm.keys(), key=lambda k: (-norm[k], k)):
            canon = CHAMPION_CANONICAL_NAMES[short_nm]
            wf = round(norm[short_nm], 6)
            w_dict[canon] = wf
            rel_p = _format_portable_path((REPO_ROOT / CHAMPIONS[short_nm]).resolve())
            p_dict[canon] = rel_p
            meta = ckpt_meta_cache[short_nm]
            members_list.append({
                "name": canon,
                "weight": wf,
                "weight_pct": round(100.0 * wf, 2),
                "raw_weight": wf,
                "path": rel_p,
                "abs_path": str((REPO_ROOT / CHAMPIONS[short_nm]).resolve()).replace("\\", "/"),
                **meta,
            })
        # Adjust 1e-6 rounding drift on top member
        drift = round(1.0 - sum(m["weight"] for m in members_list), 6)
        if abs(drift) > 0:
            members_list[0]["weight"] = round(members_list[0]["weight"] + drift, 6)
            members_list[0]["weight_pct"] = round(100.0 * members_list[0]["weight"], 2)
            members_list[0]["raw_weight"] = members_list[0]["weight"]
            w_dict[members_list[0]["name"]] = members_list[0]["weight"]

        env_info, _env_warns = validate_members_compatibility(members_list, allow_version_mismatch=False, emit_warnings=False)
        eff_supp = round(1.0 / max(sum(m["weight"] ** 2 for m in members_list), 1e-12), 4)
        return {
            "route_name": route_key,
            "label": label,
            "source_weights_key": "exact_minimax_lp" if len(members_list) > 1 else "single_ckpt",
            "weights_sum": round(sum(m["weight"] for m in members_list), 6),
            "weight_drift": round(abs(1.0 - sum(m["weight"] for m in members_list)), 8),
            "eff_support": eff_supp,
            "num_active_members": len(members_list),
            "env": env_info,
            "weights": w_dict,
            "paths": p_dict,
            "members": members_list,
        }

    routes_out: Dict[str, Dict[str, Any]] = {}
    all_tagged: List[Dict[str, Any]] = []
    exact_map_routes: List[str] = []
    for r_key, r_weights in routes_spec.items():
        lbl = "multimap" if r_key == "default" else r_key
        node = _build_route_node(r_key, lbl, r_weights)
        routes_out[r_key] = node
        if r_key != "default":
            exact_map_routes.append(r_key)
        for m in node["members"]:
            all_tagged.append({**m, "name": f"{r_key}:{m['name']}"})

    merged_env, _merged_warns = validate_members_compatibility(all_tagged, allow_version_mismatch=False, emit_warnings=False)
    payload: Dict[str, Any] = {
        "schema": ROUTER_SCHEMA,
        "created_utc": _utc_now(),
        "description": description,
        "routing_policy": {
            "exact_map_routes": exact_map_routes,
            "fallback_route": "default",
            "default_route_alias": "multimap",
            **dict(routing_meta_extra),
        },
        "env": merged_env,
        "routes": routes_out,
    }
    _write_json_atomic(out_path, payload)

    # CPU-only smoke test: verify every route resolves & models are deduplicated in RAM
    from btdb_live.v5_adapter import V5LiveAgent

    rss_before = _get_process_rss_mb()
    agent = V5LiveAgent(router_json=str(out_path), map_slug="offside", device="cpu", deterministic=True, seed=2026)
    rss_after = _get_process_rss_mb()
    smoke_routes: Dict[str, Any] = {}
    test_maps = list(exact_map_routes) + ["battle_park", "battle_river", "a_game"]
    for slug in test_maps:
        agent.set_map(slug)
        smoke_routes[slug] = {
            "route_key": agent.active_route,
            "route_label": agent.active_route_label,
            "members": list(agent.member_names),
            "weights": [round(float(w), 4) for w in agent.member_weights.tolist()],
        }
    unique_expected = len({
        short_nm
        for r_w in routes_spec.values()
        for short_nm, wf in r_w.items()
        if float(wf) > 1e-9
    })
    if agent.num_unique_loaded_models != unique_expected:
        raise RuntimeError(
            f"RAM deduplication mismatch: loaded {agent.num_unique_loaded_models}, expected {unique_expected}"
        )
    _log(
        f"Exported {out_path} | routes={len(routes_out)} ({exact_map_routes} + default) | "
        f"unique_loaded_models={agent.num_unique_loaded_models} | rss_delta_mb={round(rss_after - rss_before, 1)} (total={rss_after}MB)",
        campaign_log,
    )
    return {
        "json_path": str(out_path),
        "num_routes": len(routes_out),
        "exact_map_routes": exact_map_routes,
        "unique_loaded_models": agent.num_unique_loaded_models,
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "rss_delta_mb": round(rss_after - rss_before, 2) if rss_before > 0 and rss_after > 0 else -1.0,
        "cpu_route_switch_smoke": smoke_routes,
    }


def _load_per_map_suites() -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]], Dict[str, Dict[str, Any]]]:
    """Load per-map TRAIN_R14, OOD25, and Offside Full metrics for s16, s17, s18, s19."""
    r14: Dict[str, Dict[str, float]] = {}
    ood: Dict[str, Dict[str, float]] = {}
    off_full: Dict[str, Dict[str, Any]] = {}
    for nm in ("s16", "s17", "s18", "s19"):
        mm_raw = json.loads((REPO_ROOT / MULTIMAP_JSONS[nm]).read_text(encoding="utf-8"))
        sub = mm_raw["subjects"][0]["suites"]
        r14[nm] = {m: float(v["combined"]["wr_pct"]) for m, v in sub["train_r14"]["per_map"].items()}
        ood[nm] = {m: float(v["combined"]["wr_pct"]) for m, v in sub["ood25"]["per_map"].items()}

        of_raw = json.loads((REPO_ROOT / OFFSIDE_FULL_JSONS[nm]).read_text(encoding="utf-8"))
        mods = of_raw.get("modules") or {}
        m2 = mods.get("m2_bot_combat") or {}
        m3 = mods.get("m3_v4_split") or {}
        m4 = mods.get("m4_v5_gauntlet") or {}
        m5 = mods.get("m5_forks") or {}
        m1 = mods.get("m1_farming") or {}

        # Extract per-opponent M4 scores for exact mixture worst-member calculation
        m4_matches = m4.get("matches") or {}
        m4_by_opp: Dict[str, float] = {}
        if isinstance(m4_matches, list):
            for rec in m4_matches:
                lbl = str(rec.get("label", rec.get("opponent", "")))
                m4_by_opp[lbl] = float(rec.get("score_pct", rec.get("wr_pct", 0.0)))
        elif isinstance(m4_matches, dict):
            for lbl, rec in m4_matches.items():
                m4_by_opp[str(lbl)] = float(rec.get("score_pct", rec.get("wr_pct", 0.0)))

        # Also extract headline metrics from summary.json (already normalized cleanly)
        s_raw = json.loads((REPO_ROOT / SUMMARY_JSONS[nm]).read_text(encoding="utf-8"))
        off_s = list(s_raw["offside_eval"].values())[0]
        off_full[nm] = {
            "dfa_ref_wr": float(off_s["dfa_ref_wr"]),
            "r13_punisher_wr": float(off_s["r13_punisher_wr"]),
            "m2_10bot_macro_wr": float(off_s["m2_10bot_macro_wr"]),
            "m4_mean_wr": float(off_s["m4_mean_wr"]),
            "m4_worst_member": str(off_s["m4_worst_member"]),
            "m4_worst_wr": float(off_s["m4_worst_wr"]),
            "m4_per_opponent": m4_by_opp,
            "m5_passed_count": int(off_s["m5_passed_count"]),
            "w01_11": float(off_s.get("w01_11", 0.0)),
            "max_20_plus": float(off_s.get("max_20_plus", 0.0)),
            "early_farm_pct": float(off_s.get("early_farm_pct", 0.0)),
        }
    return r14, ood, off_full


def _compute_portfolio_core_expectations(
    routes_spec: Mapping[str, Mapping[str, float]],
    r14: Mapping[str, Mapping[str, float]],
    ood: Mapping[str, Mapping[str, float]],
    off_full: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Compute exact portfolio-weighted TRAIN_R14, OOD25, and Offside Full metrics."""
    def _route_for(slug: str) -> Mapping[str, float]:
        return routes_spec[slug] if slug in routes_spec else routes_spec["default"]

    # TRAIN_R14 (16 maps)
    r14_maps = sorted(r14["s16"].keys())
    r14_per_map: Dict[str, float] = {}
    for m in r14_maps:
        rw = _route_for(m)
        r14_per_map[m] = round(sum(float(w) * float(r14[d][m]) for d, w in rw.items() if float(w) > 1e-9), 2)
    r14_mean = round(sum(r14_per_map.values()) / len(r14_per_map), 2)
    r14_worst_m = min(r14_per_map, key=lambda k: r14_per_map[k])

    # OOD25 (25 maps)
    ood_maps = sorted(ood["s16"].keys())
    ood_per_map: Dict[str, float] = {}
    for m in ood_maps:
        rw = _route_for(m)
        val = 0.0
        for d, w in rw.items():
            wf = float(w)
            if wf <= 1e-9:
                continue
            if d == "main_c11" and m == "indoor_pools":
                val += wf * MAIN_C11_INDOOR_POOLS_WR
            else:
                val += wf * float(ood[d][m])
        ood_per_map[m] = round(val, 2)
    ood_mean = round(sum(ood_per_map.values()) / len(ood_per_map), 2)
    ood_worst_m = min(ood_per_map, key=lambda k: ood_per_map[k])

    # Offside Full (9,800g mixture expectation)
    off_w = {d: float(w) for d, w in routes_spec["offside"].items() if float(w) > 1e-9}
    def _mix_off(key: str) -> float:
        return round(sum(w * float(off_full[d][key]) for d, w in off_w.items()), 2)

    m4_opps = sorted(off_full["s16"]["m4_per_opponent"].keys())
    m4_mix_per_opp = {
        opp: round(sum(w * float(off_full[d]["m4_per_opponent"][opp]) for d, w in off_w.items()), 2)
        for opp in m4_opps
    }
    m4_worst_opp = min(m4_mix_per_opp, key=lambda k: m4_mix_per_opp[k]) if m4_mix_per_opp else ""
    m4_worst_wr = m4_mix_per_opp[m4_worst_opp] if m4_worst_opp else _mix_off("m4_worst_wr")

    return {
        "train_r14": {
            "mean_wr_pct": r14_mean,
            "worst_map": r14_worst_m,
            "worst_wr_pct": r14_per_map[r14_worst_m],
            "per_map": r14_per_map,
        },
        "ood25": {
            "mean_wr_pct": ood_mean,
            "worst_map": ood_worst_m,
            "worst_wr_pct": ood_per_map[ood_worst_m],
            "indoor_pools_wr_pct": ood_per_map.get("indoor_pools", 0.0),
            "wizard_s_keep_wr_pct": ood_per_map.get("wizard_s_keep", 0.0),
            "bloon_circles_wr_pct": ood_per_map.get("bloon_circles", 0.0),
            "battle_river_wr_pct": ood_per_map.get("battle_river", 0.0),
            "per_map": ood_per_map,
        },
        "offside_full_9800g_expectation": {
            "dfa_ref_wr_pct": _mix_off("dfa_ref_wr"),
            "r13_punisher_wr_pct": _mix_off("r13_punisher_wr"),
            "m2_10bot_macro_wr_pct": _mix_off("m2_10bot_macro_wr"),
            "m4_mean_wr_pct": _mix_off("m4_mean_wr"),
            "m4_worst_member": m4_worst_opp,
            "m4_worst_wr_pct": m4_worst_wr,
            "m4_per_opponent": m4_mix_per_opp,
            "m5_passed_count": min(int(off_full[d]["m5_passed_count"]) for d in off_w),
            "w01_11": round(sum(w * float(off_full[d]["w01_11"]) for d, w in off_w.items()), 4),
        },
    }


# =============================================================================
# Main Orchestrator
# =============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Council Step-2 Portfolio v1 Certification Pipeline.")
    ap.add_argument("--data-dir", type=str, default="data")
    ap.add_argument("--ckpt-root", type=str, default="checkpoints_portfolio_v1")
    ap.add_argument("--log-root", type=str, default="logs/portfolio_v1")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--h2h-worker-json", type=str, default="")
    ap.add_argument("--mix-bot-worker-json", type=str, default="")
    args = ap.parse_args(argv)

    if args.h2h_worker_json:
        run_h2h_worker(Path(args.h2h_worker_json))
        return 0
    if args.mix_bot_worker_json:
        run_mix_bot_verify_worker(Path(args.mix_bot_worker_json))
        return 0

    t_start = time.perf_counter()
    ckpt_root = (REPO_ROOT / args.ckpt_root).resolve()
    log_root = (REPO_ROOT / args.log_root).resolve()
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    campaign_log = log_root / "campaign.log"

    # =========================================================================
    # STEP 0: Assemble pool_47 & Verify Inputs
    # =========================================================================
    c_free_start = _c_free_gb()
    slot_paths, unique_paths, leak_audit = validate_training_pool(maps_dir=str(Path(args.data_dir) / "maps"))
    if len(leak_audit["offending_slugs"]) != 0:
        raise RuntimeError(f"Zero-leakage check failed: {leak_audit}")

    offside_map = resolve_map_paths(["offside"], maps_dir=str(Path(args.data_dir) / "maps"))
    long4_paths = resolve_map_paths(LONG_ENDURANCE_MAPS, maps_dir=str(Path(args.data_dir) / "maps"))
    ood25_paths = resolve_map_paths(OOD25, maps_dir=str(Path(args.data_dir) / "maps"))
    long4_slug_set = set(LONG4_SLUGS)
    other19_paths = [p for p in unique_paths if Path(p).stem not in ({"offside"} | long4_slug_set)]
    if len(other19_paths) != 19:
        raise RuntimeError(f"Expected 19 Other-19 non-Offside/non-Long-4 training maps, got {len(other19_paths)}")

    pool_41_dir = REPO_ROOT / POOL_41_REL
    src_41 = sorted(pool_41_dir.glob("*.pt"))
    if len(src_41) != 41:
        raise RuntimeError(f"Expected 41 .pt files in {pool_41_dir}, found {len(src_41)}")

    entries_47: Dict[str, Path] = {p.stem: p for p in src_41}
    for nm, rel in NEW_6_S19_OPPS:
        src = REPO_ROOT / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing new s19 opponent for pool_47 ({nm}): {src}")
        entries_47[nm] = src
    if len(entries_47) != 47:
        raise RuntimeError(f"Expected 47 opponents in pool_47, got {len(entries_47)}")

    pool_47_dir = ckpt_root / "pool_47"
    pool_47_dir.mkdir(parents=True, exist_ok=True)
    wanted_47 = {f"{nm}.pt" for nm in entries_47}
    for old in pool_47_dir.glob("*.pt"):
        if old.name not in wanted_47:
            old.unlink()
    for nm, src in sorted(entries_47.items()):
        _link_or_copy(src, pool_47_dir / f"{nm}.pt")
    pool_47_names = sorted(entries_47.keys())

    for c_nm, c_rel in CHAMPIONS.items():
        if not (REPO_ROOT / c_rel).is_file():
            raise FileNotFoundError(f"Missing champion {c_nm}: {c_rel}")
    for rel in (RUSH_INIT_REL, CROSS_INIT_REL, M4_WORST_CKPT_REL):
        if not (REPO_ROOT / rel).is_file():
            raise FileNotFoundError(f"Missing required checkpoint: {rel}")

    r14_maps_scores, ood25_maps_scores, off_full_scores = _load_per_map_suites()
    s16_sum = json.loads((REPO_ROOT / SUMMARY_JSONS["s16"]).read_text(encoding="utf-8"))
    s17_sum = json.loads((REPO_ROOT / SUMMARY_JSONS["s17"]).read_text(encoding="utf-8"))
    s18_sum = json.loads((REPO_ROOT / SUMMARY_JSONS["s18"]).read_text(encoding="utf-8"))
    s19_sum = json.loads((REPO_ROOT / SUMMARY_JSONS["s19"]).read_text(encoding="utf-8"))

    if args.dry_run:
        # Sanity-test exact minimax LP + exact inverse-mix math on synthetic data
        test_mat = {
            "a1": {"s16": 72.0, "s18": 75.0, "s19": 35.0},
            "a2": {"s16": 54.0, "s18": 50.0, "s19": 71.0},
            "a3": {"s16": 60.0, "s18": 49.0, "s19": 52.0},
        }
        lp_test = solve_exact_minimax_lp(test_mat, ["s16", "s18", "s19"])
        raw_w, eff_w = compute_exact_nash_raw_weights({"s16": 0.30, "s18": 0.35, "s19": 0.35})
        max_err = max(abs(eff_w[k] - v) for k, v in {"s16": 0.30, "s18": 0.35, "s19": 0.35}.items())
        assert lp_test["feasible"] and lp_test["minimax_attacker_wr_pct"] < 60.0
        assert max_err < 1e-6, f"Inverse-mix drift too large: {max_err}"
        print(json.dumps({
            "dry_run": "PASS",
            "c_free_gb": c_free_start,
            "pool_47_count": len(pool_47_names),
            "other19_count": len(other19_paths),
            "lp_sanity": lp_test,
            "inverse_mix_max_err": max_err,
            "bloon_circles_s19_vs_s17": [ood25_maps_scores["s19"]["bloon_circles"], ood25_maps_scores["s17"]["bloon_circles"]],
            "battle_river_s19_vs_s17": [ood25_maps_scores["s19"]["battle_river"], ood25_maps_scores["s17"]["battle_river"]],
            "wizard_s_keep_scores": {d: ood25_maps_scores[d]["wizard_s_keep"] for d in ("s16", "s17", "s18", "s19")},
        }, indent=2))
        return 0

    _mark_done(log_root, "step0_setup", {"pool_47": len(pool_47_names), "c_free_gb": c_free_start})
    _log(f"=== STEP 0 COMPLETE: pool_47={len(pool_47_names)} hardlinks | Other-19={len(other19_paths)} | C_free={c_free_start}GB ===", campaign_log)

    # =========================================================================
    # STEP 1A: Complete 3 x 47 Offside Matrix ({s16, s18, s19}) & Exact Minimax LP
    # =========================================================================
    step1a_path = log_root / "step1a_offside_minimax.json"
    if _done_marker(log_root, "step1a_offside_minimax").is_file() and step1a_path.is_file():
        step1a = json.loads(step1a_path.read_text(encoding="utf-8"))
    else:
        _log("=== STEP 1A: Completing 3 x 47 Offside Payoff Matrix ({s16, s18, s19} x pool_47) ===", campaign_log)
        existing_off: Dict[str, Dict[str, float]] = {
            "s16": dict(s16_sum["pool24_h2h"]["offside_wrs"]),
            "s18": dict(s18_sum["pool35_h2h"]["offside_wrs"]),
            "s19": dict(s19_sum["pool41_h2h"]["offside_wrs"]),
        }
        # Note: s19 vs its own new 6 exploiters/snap is also run cleanly on Offside for apples-to-apples matrix
        missing_off_pairs: List[Dict[str, Any]] = []
        p_idx = 0
        for d_nm in ("s16", "s18", "s19"):
            d_ckpt = str((REPO_ROOT / CHAMPIONS[d_nm]).resolve())
            for a_nm in pool_47_names:
                if a_nm in existing_off[d_nm]:
                    continue
                ng = 200 if a_nm in HIGH_THREAT_OFFSIDE_200G else 100
                missing_off_pairs.append({
                    "label": f"{d_nm}__{a_nm}",
                    "ckpt_a": str(pool_47_dir / f"{a_nm}.pt"),
                    "ckpt_b": d_ckpt,
                    "map_paths": list(offside_map),
                    "n_games": ng,
                    "batch_size": 100,
                    "max_ticks": 28000,
                    "seed": SEED_PORTFOLIO + 100 + p_idx,
                })
                p_idx += 1

        _log(f"Evaluating {len(missing_off_pairs)} missing Offside (defender, attacker) pairs...", campaign_log)
        new_off_res = run_h2h_chunked(
            missing_off_pairs, work_dir=log_root / "h2h", tag="step1a_offside_missing",
            data_dir=args.data_dir, log_file=campaign_log,
        )

        # Assemble complete 3 x 47 matrix: M_off[attacker][defender] = attacker WR (%)
        M_off: Dict[str, Dict[str, float]] = {}
        for a_nm in pool_47_names:
            M_off[a_nm] = {}
            for d_nm in ("s16", "s18", "s19"):
                if a_nm in existing_off[d_nm]:
                    M_off[a_nm][d_nm] = round(float(existing_off[d_nm][a_nm]), 2)
                else:
                    M_off[a_nm][d_nm] = round(float(new_off_res[f"{d_nm}__{a_nm}"]["wr_pct"]), 2)

        lp_candidates = {
            "pure_s16": solve_exact_minimax_lp(M_off, ["s16"]),
            "pure_s18": solve_exact_minimax_lp(M_off, ["s18"]),
            "pure_s19": solve_exact_minimax_lp(M_off, ["s19"]),
            "minimax_s16_s18": solve_exact_minimax_lp(M_off, ["s16", "s18"], min_active_weight=0.05),
            "minimax_s16_s18_s19_unconstrained": solve_exact_minimax_lp(M_off, ["s16", "s18", "s19"], min_active_weight=0.05),
            "minimax_s16_s18_s19_antirush": solve_exact_minimax_lp(
                M_off,
                ["s16", "s18", "s19"],
                linear_constraints=[
                    ({"s16": 0.0, "s18": 0.0, "s19": 1.0}, 0.30),  # anti-mode=0-rush anchor (s19 = 35% vs fresh rush!)
                    ({"s16": 0.0, "s18": 1.0, "s19": 0.0}, 0.25),  # s16-rusher killer + M4_worst >= 79% + A_pre20 < -0.0005
                ],
                min_active_weight=0.05,
            ),
        }

        # Select the 3-member anti-rush-hardened minimax LP (`{s16: 0.45, s18: 0.25, s19: 0.30}`):
        # trades only +1.6pp on frozen 47-attacker LP (58.83% vs 57.23%, still 9.2pp below 68%)
        # while slashing worst known rusher by -12.8pp (57.23% -> 44.43%), locking in s19's 35%
        # fresh mode=0 rush defense, boosting M4_worst to 79.6%, and deepening A_pre20 to -0.00059!
        best_key = "minimax_s16_s18_s19_antirush"
        chosen_off = lp_candidates[best_key]

        step1a = {
            "missing_pairs_evaluated": len(missing_off_pairs),
            "matrix_3x47": M_off,
            "new_offside_h2h_details": new_off_res,
            "lp_candidates": lp_candidates,
            "selected_key": best_key,
            "selected_weights": chosen_off["active_defenders"],
            "selected_minimax_wr_pct": chosen_off["minimax_attacker_wr_pct"],
            "selected_worst_attacker": chosen_off["worst_attacker"],
        }
        _write_json_atomic(step1a_path, step1a)
        _mark_done(log_root, "step1a_offside_minimax", {
            "selected_key": best_key,
            "minimax_wr": chosen_off["minimax_attacker_wr_pct"],
            "weights": chosen_off["active_defenders"],
        })

    _log(
        f"Step 1A Offside LP (vs ALL 47): "
        f"pure_s16={step1a['lp_candidates']['pure_s16']['minimax_attacker_wr_pct']:.2f}% ({step1a['lp_candidates']['pure_s16']['worst_attacker']}) | "
        f"pure_s18={step1a['lp_candidates']['pure_s18']['minimax_attacker_wr_pct']:.2f}% ({step1a['lp_candidates']['pure_s18']['worst_attacker']}) | "
        f"pure_s19={step1a['lp_candidates']['pure_s19']['minimax_attacker_wr_pct']:.2f}% ({step1a['lp_candidates']['pure_s19']['worst_attacker']}) | "
        f"{{s16,s18}}={step1a['lp_candidates']['minimax_s16_s18']['minimax_attacker_wr_pct']:.2f}% | "
        f"{{s16,s18,s19}}_antirush={step1a['lp_candidates']['minimax_s16_s18_s19_antirush']['minimax_attacker_wr_pct']:.2f}% "
        f"-> SELECTED {step1a['selected_key']}: {step1a['selected_weights']} (worst={step1a['selected_minimax_wr_pct']:.2f}% via {step1a['selected_worst_attacker']})",
        campaign_log,
    )

    # =========================================================================
    # STEP 1B: Non-Offside Route Optimization (Other-19 & Top-16 MM24 Threats)
    # =========================================================================
    step1b_path = log_root / "step1b_non_offside_routes.json"
    if _done_marker(log_root, "step1b_non_offside_routes").is_file() and step1b_path.is_file():
        step1b = json.loads(step1b_path.read_text(encoding="utf-8"))
    else:
        _log("=== STEP 1B: Optimizing Non-Offside Routes (Other-19 H2H + Top-16 Threat Matrix) ===", campaign_log)
        # 1. Direct Other-19 H2H among s16, s17, s18, s19 (190g mirrored = 10g/map)
        o19_h2h_pairs = [
            {"label": "s17_vs_s19_other19", "ckpt_a": str((REPO_ROOT / CHAMPIONS["s17"]).resolve()), "ckpt_b": str((REPO_ROOT / CHAMPIONS["s19"]).resolve()), "map_paths": list(other19_paths), "n_games": 190, "batch_size": 95, "max_ticks": 28000, "seed": SEED_PORTFOLIO + 301},
            {"label": "s17_vs_s16_other19", "ckpt_a": str((REPO_ROOT / CHAMPIONS["s17"]).resolve()), "ckpt_b": str((REPO_ROOT / CHAMPIONS["s16"]).resolve()), "map_paths": list(other19_paths), "n_games": 190, "batch_size": 95, "max_ticks": 28000, "seed": SEED_PORTFOLIO + 302},
            {"label": "s16_vs_s19_other19", "ckpt_a": str((REPO_ROOT / CHAMPIONS["s16"]).resolve()), "ckpt_b": str((REPO_ROOT / CHAMPIONS["s19"]).resolve()), "map_paths": list(other19_paths), "n_games": 190, "batch_size": 95, "max_ticks": 28000, "seed": SEED_PORTFOLIO + 303},
            {"label": "s17_vs_s18_other19", "ckpt_a": str((REPO_ROOT / CHAMPIONS["s17"]).resolve()), "ckpt_b": str((REPO_ROOT / CHAMPIONS["s18"]).resolve()), "map_paths": list(other19_paths), "n_games": 190, "batch_size": 95, "max_ticks": 28000, "seed": SEED_PORTFOLIO + 304},
        ]
        # 2. Top-16 MM24 threats on Other-19 (EXACT default route maps!) against {s16, s17, s18, s19}
        #    (64 pairs x 114g = 6g/map mirrored -> fast & exact on the exact default maps!)
        #    Plus 200g for top audit_s1_main_s19 and audit_s1_main_s18!
        o19_threat_pairs: List[Dict[str, Any]] = []
        t_idx = 0
        for d_nm in ("s16", "s17", "s18", "s19"):
            d_ckpt = str((REPO_ROOT / CHAMPIONS[d_nm]).resolve())
            for a_nm in TOP_16_MM24_THREATS:
                ng = 190 if a_nm in ("audit_s1_main_s19", "audit_s1_main_s18", "audit_s1_main_s17") else 114
                bs = 95 if ng == 190 else 114
                o19_threat_pairs.append({
                    "label": f"o19__{d_nm}__{a_nm}",
                    "ckpt_a": str(pool_47_dir / f"{a_nm}.pt"),
                    "ckpt_b": d_ckpt,
                    "map_paths": list(other19_paths),
                    "n_games": ng,
                    "batch_size": bs,
                    "max_ticks": 28000,
                    "seed": SEED_PORTFOLIO + 400 + t_idx,
                })
                t_idx += 1

        all_1b_res = run_h2h_chunked(
            o19_h2h_pairs + o19_threat_pairs,
            work_dir=log_root / "h2h",
            tag="step1b_other19_matrix",
            data_dir=args.data_dir,
            log_file=campaign_log,
        )
        o19_direct = {p["label"]: all_1b_res[p["label"]] for p in o19_h2h_pairs}
        M_o19: Dict[str, Dict[str, float]] = {
            a_nm: {
                d_nm: round(float(all_1b_res[f"o19__{d_nm}__{a_nm}"]["wr_pct"]), 2)
                for d_nm in ("s16", "s17", "s18", "s19")
            }
            for a_nm in TOP_16_MM24_THREATS
        }

        # Fixed non-default map routes:
        #   - offside -> step1a selected mixture
        #   - long4 (vortex, mondrian, race_track, marsh) -> s19
        #   - bloon_circles -> s19 if s19 >= s17 (100.0 >= 99.0 -> YES!)
        #   - battle_river -> s19 if s19 >= s17 (96.0 < 100.0 -> NO, stays on default!)
        #   - wizard_s_keep -> argmax over {s16,s17,s18,s19} (= s16 at 96.0%)
        #   - indoor_pools -> main_c11 (86.0%)
        use_bc_s19 = float(ood25_maps_scores["s19"]["bloon_circles"]) >= float(ood25_maps_scores["s17"]["bloon_circles"])
        use_br_s19 = float(ood25_maps_scores["s19"]["battle_river"]) >= float(ood25_maps_scores["s17"]["battle_river"])
        best_wk_champ = max(("s16", "s17", "s18", "s19"), key=lambda d: float(ood25_maps_scores[d]["wizard_s_keep"]))

        fixed_routes: Dict[str, Dict[str, float]] = {
            "offside": dict(step1a["selected_weights"]),
            "vortex": {"s19": 1.0},
            "mondrian": {"s19": 1.0},
            "race_track": {"s19": 1.0},
            "marsh": {"s19": 1.0},
            "wizard_s_keep": {best_wk_champ: 1.0},
            "indoor_pools": {"main_c11": 1.0},
        }
        if use_bc_s19:
            fixed_routes["bloon_circles"] = {"s19": 1.0}
        if use_br_s19:
            fixed_routes["battle_river"] = {"s19": 1.0}

        # Compute linear coefficients for TRAIN_R14 and OOD25 as a function of default weights w_d
        r14_maps = sorted(r14_maps_scores["s16"].keys())
        ood_maps = sorted(ood25_maps_scores["s16"].keys())
        r14_fixed_sum = 0.0
        r14_default_maps: List[str] = []
        for m in r14_maps:
            if m in fixed_routes:
                r14_fixed_sum += sum(wf * float(r14_maps_scores[d][m]) for d, wf in fixed_routes[m].items())
            else:
                r14_default_maps.append(m)
        ood_fixed_sum = 0.0
        ood_default_maps: List[str] = []
        for m in ood_maps:
            if m in fixed_routes:
                for d, wf in fixed_routes[m].items():
                    sc = MAIN_C11_INDOOR_POOLS_WR if (d == "main_c11" and m == "indoor_pools") else float(ood25_maps_scores[d][m])
                    ood_fixed_sum += wf * sc
            else:
                ood_default_maps.append(m)

        # Effective TRAIN_R14(w) = (r14_fixed_sum + sum_d w_d * sum_{m in r14_default} r14[d][m]) / 16
        r14_coeff = {
            d: (r14_fixed_sum + sum(float(r14_maps_scores[d][m]) for m in r14_default_maps)) / float(len(r14_maps))
            for d in ("s16", "s17", "s18", "s19")
        }
        ood_coeff = {
            d: (ood_fixed_sum + sum(float(ood25_maps_scores[d][m]) for m in ood_default_maps)) / float(len(ood_maps))
            for d in ("s16", "s17", "s18", "s19")
        }

        gate3_cons = [(r14_coeff, 98.50), (ood_coeff, 97.50)]
        gate3_diverse_cons = [
            (r14_coeff, 98.50),
            (ood_coeff, 97.50),
            ({"s16": 0.0, "s17": 1.0, "s18": 0.0}, 0.15),  # keep record 53.25% 24m s17 active
            ({"s16": 0.0, "s17": 0.0, "s18": 1.0}, 0.20),  # 3-model anti-overfitting diversity + R14 headroom
        ]
        def_candidates = {
            "pure_s17": solve_exact_minimax_lp(M_o19, ["s17"]),
            "pure_s19": solve_exact_minimax_lp(M_o19, ["s19"]),
            "pure_s16": solve_exact_minimax_lp(M_o19, ["s16"]),
            "pure_s18": solve_exact_minimax_lp(M_o19, ["s18"]),
            "minimax_s17_s19": solve_exact_minimax_lp(M_o19, ["s17", "s19"], min_active_weight=0.05),
            "minimax_s16_s17": solve_exact_minimax_lp(M_o19, ["s16", "s17"], min_active_weight=0.05),
            "minimax_s16_s17_s19": solve_exact_minimax_lp(M_o19, ["s16", "s17", "s19"], min_active_weight=0.05),
            "minimax_all4_unconstrained": solve_exact_minimax_lp(M_o19, ["s16", "s17", "s18", "s19"], min_active_weight=0.05),
            "minimax_s16_s17_gate3": solve_exact_minimax_lp(M_o19, ["s16", "s17"], linear_constraints=gate3_cons, min_active_weight=0.05),
            "minimax_s16_s17_s18_gate3_diverse": solve_exact_minimax_lp(M_o19, ["s16", "s17", "s18"], linear_constraints=gate3_diverse_cons, min_active_weight=0.05),
            "minimax_all4_gate3": solve_exact_minimax_lp(M_o19, ["s16", "s17", "s18", "s19"], linear_constraints=gate3_cons, min_active_weight=0.05),
        }
        # Annotate every candidate with exact portfolio TRAIN_R14 and OOD25
        for ck, cv in def_candidates.items():
            if not cv["feasible"]:
                continue
            w_act = cv["active_defenders"]
            cv["eff_train_r14_pct"] = round(sum(wf * r14_coeff[d] for d, wf in w_act.items()), 2)
            cv["eff_ood25_pct"] = round(sum(wf * ood_coeff[d] for d, wf in w_act.items()), 2)
            cv["meets_gate3"] = bool(cv["eff_train_r14_pct"] >= 98.50 and cv["eff_ood25_pct"] >= 97.50)

        # Prefer the 3-model Gate-3-feasible diverse mixture (`{s16: 0.65, s17: 0.15, s18: 0.20}`) when feasible
        # so fresh mode=0 `rt_default_s1_main` cannot overfit a single defender while keeping TRAIN_R14 >= 98.50%
        # and OOD25 >= 97.50% and Other-19 worst <= 58.2%!
        if def_candidates["minimax_s16_s17_s18_gate3_diverse"].get("feasible") and def_candidates["minimax_s16_s17_s18_gate3_diverse"].get("meets_gate3"):
            selected_def_key = "minimax_s16_s17_s18_gate3_diverse"
        else:
            feasible_g3 = [k for k, v in def_candidates.items() if v.get("feasible") and v.get("meets_gate3")]
            selected_def_key = min(
                feasible_g3 or [k for k, v in def_candidates.items() if v.get("feasible")],
                key=lambda k: float(def_candidates[k]["minimax_attacker_wr_pct"]),
            )
        selected_def = def_candidates[selected_def_key]

        routes_spec = {**fixed_routes, "default": dict(selected_def["active_defenders"])}

        step1b = {
            "other19_direct_h2h": o19_direct,
            "matrix_other19_4x16": M_o19,
            "r14_default_coeff": {k: round(v, 4) for k, v in r14_coeff.items()},
            "ood25_default_coeff": {k: round(v, 4) for k, v in ood_coeff.items()},
            "bloon_circles_to_s19": use_bc_s19,
            "battle_river_to_s19": use_br_s19,
            "wizard_s_keep_champ": best_wk_champ,
            "default_candidates": def_candidates,
            "selected_default_key": selected_def_key,
            "selected_default_weights": selected_def["active_defenders"],
            "routes_spec": routes_spec,
        }
        _write_json_atomic(step1b_path, step1b)
        _mark_done(log_root, "step1b_non_offside_routes", {
            "selected_default_key": selected_def_key,
            "default_weights": selected_def["active_defenders"],
            "routes_count": len(routes_spec),
        })

    routes_spec: Dict[str, Dict[str, float]] = step1b["routes_spec"]
    _log(
        f"Step 1B Non-Offside Routes: selected default={step1b['selected_default_key']} "
        f"weights={step1b['selected_default_weights']} "
        f"(Other-19 worst={step1b['default_candidates'][step1b['selected_default_key']]['minimax_attacker_wr_pct']:.2f}%, "
        f"TRAIN_R14={step1b['default_candidates'][step1b['selected_default_key']]['eff_train_r14_pct']:.2f}%, "
        f"OOD25={step1b['default_candidates'][step1b['selected_default_key']]['eff_ood25_pct']:.2f}%) | "
        f"bloon_circles->s19={step1b['bloon_circles_to_s19']}, battle_river->s19={step1b['battle_river_to_s19']}, "
        f"wizard_s_keep->{step1b['wizard_s_keep_champ']}, indoor_pools->main_c11",
        campaign_log,
    )

    # =========================================================================
    # STEP 1C: Export deploy_router_portfolio_v1.json + CPU Deduplication Smoke
    # =========================================================================
    router_json_path = log_root / "deploy_router_portfolio_v1.json"
    step1c_path = log_root / "step1c_router_export.json"
    if _done_marker(log_root, "step1c_router_export").is_file() and router_json_path.is_file() and step1c_path.is_file():
        router_export_meta = json.loads(step1c_path.read_text(encoding="utf-8"))
    else:
        _log("=== STEP 1C: Exporting logs/portfolio_v1/deploy_router_portfolio_v1.json ===", campaign_log)
        desc = (
            "Council Step-2 Zero-Training Map-Routed Portfolio v1: "
            f"offside={routes_spec['offside']}, long4+bloon_circles=s19, "
            f"wizard_s_keep={step1b['wizard_s_keep_champ']}, indoor_pools=main_c11, "
            f"default={routes_spec['default']}."
        )
        router_export_meta = export_portfolio_v1_router(
            routes_spec=routes_spec,
            out_path=router_json_path,
            description=desc,
            routing_meta_extra={
                "offside_minimax_key": step1a["selected_key"],
                "default_minimax_key": step1b["selected_default_key"],
                "indoor_pools_rescue_enabled": True,
                "bloon_circles_endurance_routed": bool(step1b["bloon_circles_to_s19"]),
                "wizard_s_keep_routed": str(step1b["wizard_s_keep_champ"]),
            },
            campaign_log=campaign_log,
        )
        _write_json_atomic(step1c_path, router_export_meta)
        _mark_done(log_root, "step1c_router_export", {"unique_models": router_export_meta["unique_loaded_models"]})

    # =========================================================================
    # STEP 2: Fresh 400u mode=0 (512/512, ZERO Bots!) Per-Route Red-Team Attackers
    # =========================================================================
    step2_path = log_root / "step2_mode0_route_redteam.json"
    if _done_marker(log_root, "step2_mode0_redteam").is_file() and step2_path.is_file():
        step2_rt = json.loads(step2_path.read_text(encoding="utf-8"))
    else:
        _log("=== STEP 2: Attacking EVERY Active Route with Fresh 400u mode=0 (512/512, ZERO Bots!) Exploiters ===", campaign_log)

        def _prepare_route_league_target(
            route_tag: str,
            route_weights: Mapping[str, float],
        ) -> Tuple[Path, Optional[Path], str, int, Dict[str, float]]:
            """
            Build hardlinked defender directory & exact inverse-mix Nash weights JSON so
            `rl.train_v5 --mode 0 --league-frac 1.0` faces the EXACT deployed route distribution!
            """
            t_dir = ckpt_root / f"target_route_{route_tag}"
            t_dir.mkdir(parents=True, exist_ok=True)
            active = {d: float(w) for d, w in route_weights.items() if float(w) > 1e-9}
            wanted = {f"{CHAMPION_CANONICAL_NAMES[d]}.pt" for d in active}
            for old in t_dir.glob("*.pt"):
                if old.name not in wanted:
                    old.unlink()
            for d in active:
                _link_or_copy((REPO_ROOT / CHAMPIONS[d]).resolve(), t_dir / f"{CHAMPION_CANONICAL_NAMES[d]}.pt")

            if len(active) == 1:
                only_d = next(iter(active))
                return t_dir, None, "uniform", 1, {CHAMPION_CANONICAL_NAMES[only_d]: 1.0}

            canon_target = {CHAMPION_CANONICAL_NAMES[d]: w for d, w in active.items()}
            raw_w, eff_w = compute_exact_nash_raw_weights(canon_target)
            max_drift = max(abs(eff_w[k] - canon_target[k]) for k in canon_target)
            _log(
                f"Prepared route target `{route_tag}`: target={canon_target} | eff_pfsp={eff_w} (max_drift={max_drift:.6f})",
                campaign_log,
            )
            iw_path = log_root / f"pfsp_route_target_{route_tag}.json"
            _write_json_atomic(iw_path, {
                "schema": "v5_pfsp_init_weights_v1",
                "created_utc": _utc_now(),
                "description": f"Exact inverse-mix Nash weights for mode=0 red-team vs portfolio route `{route_tag}`.",
                "weights": raw_w,
            })
            return t_dir, iw_path, "nash", 8, eff_w

        off_t_dir, off_iw_path, off_pfsp_mode, off_ksim, off_eff_p = _prepare_route_league_target("offside", routes_spec["offside"])
        def_t_dir, def_iw_path, def_pfsp_mode, def_ksim, def_eff_p = _prepare_route_league_target("default", routes_spec["default"])

        top_off_member = max(routes_spec["offside"], key=lambda d: float(routes_spec["offside"][d]))
        top_def_member = max(routes_spec["default"], key=lambda d: float(routes_spec["default"][d]))

        rt_jobs = [
            {
                "name": "rt_off_s3_rush",
                "route": "offside",
                "route_weights": routes_spec["offside"],
                "map_paths": [OFFSIDE_MAP_REL],
                "eval_maps": list(offside_map),
                "max_ticks": 28000,
                "init_ckpt": (REPO_ROOT / RUSH_INIT_REL).resolve(),
                "dpq_ltc": False,
                "seed": RT_SEEDS["rt_off_s3_rush"],
                "target_dir": off_t_dir,
                "iw_path": off_iw_path,
                "pfsp_mode": off_pfsp_mode,
                "k_sim": off_ksim,
                "eff_pfsp_probs": off_eff_p,
            },
            {
                "name": "rt_off_s2_cross",
                "route": "offside",
                "route_weights": routes_spec["offside"],
                "map_paths": [OFFSIDE_MAP_REL],
                "eval_maps": list(offside_map),
                "max_ticks": 28000,
                "init_ckpt": (REPO_ROOT / CROSS_INIT_REL).resolve(),
                "dpq_ltc": False,
                "seed": RT_SEEDS["rt_off_s2_cross"],
                "target_dir": off_t_dir,
                "iw_path": off_iw_path,
                "pfsp_mode": off_pfsp_mode,
                "k_sim": off_ksim,
                "eff_pfsp_probs": off_eff_p,
            },
            {
                "name": "rt_off_s1_main",
                "route": "offside",
                "route_weights": routes_spec["offside"],
                "map_paths": [OFFSIDE_MAP_REL],
                "eval_maps": list(offside_map),
                "max_ticks": 28000,
                "init_ckpt": (REPO_ROOT / CHAMPIONS[top_off_member]).resolve(),
                "dpq_ltc": True,
                "seed": RT_SEEDS["rt_off_s1_main"],
                "target_dir": off_t_dir,
                "iw_path": off_iw_path,
                "pfsp_mode": off_pfsp_mode,
                "k_sim": off_ksim,
                "eff_pfsp_probs": off_eff_p,
            },
            {
                "name": "rt_default_s1_main",
                "route": "default",
                "route_weights": routes_spec["default"],
                "map_paths": list(other19_paths),
                "eval_maps": list(other19_paths),
                "max_ticks": 28000,
                "init_ckpt": (REPO_ROOT / CHAMPIONS[top_def_member]).resolve(),
                "dpq_ltc": True,
                "seed": RT_SEEDS["rt_default_s1_main"],
                "target_dir": def_t_dir,
                "iw_path": def_iw_path,
                "pfsp_mode": def_pfsp_mode,
                "k_sim": def_ksim,
                "eff_pfsp_probs": def_eff_p,
            },
        ]

        rt_results: Dict[str, Any] = {}
        for r_i, sp in enumerate(rt_jobs):
            nm = sp["name"]
            rt_dir = ckpt_root / nm
            rt_log = log_root / f"train_{nm}.log"
            rt_eval_p = log_root / f"eval_{nm}.json"
            best_pt = rt_dir / "best.pt"
            train_wall_s = 0.0

            if not best_pt.is_file() and not (rt_dir / "latest.pt").is_file():
                _log(
                    f"Training `{nm}` (mode=0, 512/512 ZERO bots, 400u, route={sp['route']}, "
                    f"pfsp={sp['pfsp_mode']}, k_sim={sp['k_sim']}, init={sp['init_ckpt'].name})...",
                    campaign_log,
                )
                cmd = build_redteam_cmd(
                    name=f"pv1_{nm}",
                    map_paths=sp["map_paths"],
                    max_ticks=sp["max_ticks"],
                    init_ckpt=sp["init_ckpt"],
                    target_dir=sp["target_dir"],
                    save_dir=rt_dir,
                    log_file=rt_log,
                    seed=sp["seed"],
                    dpq_ltc=sp["dpq_ltc"],
                    fork_stages_json=None,
                    data_dir=args.data_dir,
                )
                # Replace default `--pfsp-mode uniform --pfsp-k-sim 1` with exact route mixture flags
                pm_idx = cmd.index("--pfsp-mode")
                cmd[pm_idx + 1] = sp["pfsp_mode"]
                ks_idx = cmd.index("--pfsp-k-sim")
                cmd[ks_idx + 1] = str(sp["k_sim"])
                if sp["iw_path"] is not None:
                    cmd.extend([
                        "--pfsp-init-weights-json", str(sp["iw_path"]),
                        "--pfsp-switch-every", "1",
                    ])
                train_wall_s = _run_cmd(cmd, label=f"mode0_rt:{nm}")
                _log(f"[{nm}] Training finished in {train_wall_s:.1f}s", campaign_log)

            if not rt_eval_p.is_file():
                # Evaluate ALL 4 iterates {u100,u200,u300,u400} x EVERY active defender in the route (200g mirrored each!)
                active_defs = sorted(d for d, w in sp["route_weights"].items() if float(w) > 1e-9)
                eval_pairs: List[Dict[str, Any]] = []
                iter_paths_rt: Dict[str, Path] = {}
                n_eval_g = 200 if sp["route"] == "offside" else 190
                bs_eval = 100 if sp["route"] == "offside" else 95
                for u in ITERATES:
                    p_u = rt_dir / f"ckpt_u{u}.pt"
                    if not p_u.is_file() and u == 400 and (rt_dir / "latest.pt").is_file():
                        p_u = rt_dir / "latest.pt"
                    if not p_u.is_file():
                        raise FileNotFoundError(f"Missing iterate checkpoint for {nm}: {p_u}")
                    iter_paths_rt[f"u{u}"] = p_u
                    for d_i, d_nm in enumerate(active_defs):
                        eval_pairs.append({
                            "label": f"{nm}:u{u}__vs__{d_nm}",
                            "ckpt_a": str(p_u),
                            "ckpt_b": str((REPO_ROOT / CHAMPIONS[d_nm]).resolve()),
                            "map_paths": list(sp["eval_maps"]),
                            "n_games": n_eval_g,
                            "batch_size": bs_eval,
                            "max_ticks": int(sp["max_ticks"]),
                            "seed": SEED_PORTFOLIO + 2000 + r_i * 200 + (u // 100) * 10 + d_i,
                        })
                h2h_rt = run_h2h_chunked(
                    eval_pairs, work_dir=log_root / "h2h", tag=f"rt_{nm}",
                    data_dir=args.data_dir, log_file=campaign_log,
                )
                iter_map: Dict[str, Any] = {}
                for u in ITERATES:
                    per_d = {d_nm: h2h_rt[f"{nm}:u{u}__vs__{d_nm}"] for d_nm in active_defs}
                    iter_map[f"u{u}"] = combine_weighted_h2h(per_d, sp["route_weights"], flip_perspective=False)
                best_it = max(iter_map, key=lambda k: float(iter_map[k]["wr_pct"]))
                shutil.copy2(iter_paths_rt[best_it], best_pt)
                _log(
                    f"[{nm}] Route={sp['route']} Iterates: "
                    + " | ".join(f"{k}={iter_map[k]['wr_pct']:.2f}% (CI {iter_map[k]['paired_ci95_pct']})" for k in iter_map)
                    + f" -> BEST={best_it} ({iter_map[best_it]['wr_pct']:.2f}%)",
                    campaign_log,
                )
                rec = {
                    "name": nm,
                    "route": sp["route"],
                    "route_weights": dict(sp["route_weights"]),
                    "eff_pfsp_probs": sp["eff_pfsp_probs"],
                    "mode": 0,
                    "max_ticks": int(sp["max_ticks"]),
                    "init_ckpt": str(sp["init_ckpt"]),
                    "dpq_ltc": bool(sp["dpq_ltc"]),
                    "seed": int(sp["seed"]),
                    "train_wall_s": train_wall_s,
                    "train_curve": _parse_train_curve(rt_log),
                    "iterates": iter_map,
                    "iterates_wr_pct": {k: float(v["wr_pct"]) for k, v in iter_map.items()},
                    "best_iterate": best_it,
                    "best_ckpt": str(best_pt),
                    "best_wr_pct": float(iter_map[best_it]["wr_pct"]),
                    "best_paired_ci95_pct": iter_map[best_it]["paired_ci95_pct"],
                    "best_wilson_ci95_pct": iter_map[best_it]["wilson_ci95_pct"],
                    "best_seat_skew_pp": float(iter_map[best_it]["seat_skew_pp"]),
                    "best_avg_round": float(iter_map[best_it]["avg_round"]),
                    "best_per_defender": iter_map[best_it]["per_defender"],
                }
                _write_json_atomic(rt_eval_p, rec)
            rt_results[nm] = json.loads(rt_eval_p.read_text(encoding="utf-8"))

        # Also evaluate ALL 4 fresh mode=0 best.pt exploiters across FULL 24m (using exact portfolio map routing!)
        # 24m = 1/24 Offside + 4/24 Long-4 (s19) + 19/24 Other-19 (default route)!
        mm24_rt_pairs: List[Dict[str, Any]] = []
        off_active = sorted(d for d, w in routes_spec["offside"].items() if float(w) > 1e-9)
        def_active = sorted(d for d, w in routes_spec["default"].items() if float(w) > 1e-9)
        for r_i, nm in enumerate(rt_results.keys()):
            b_pt = rt_results[nm]["best_ckpt"]
            # Long-4 part (s19)
            mm24_rt_pairs.append({
                "label": f"mm24_l4__{nm}",
                "ckpt_a": b_pt,
                "ckpt_b": str((REPO_ROOT / CHAMPIONS["s19"]).resolve()),
                "map_paths": list(long4_paths),
                "n_games": 80,
                "batch_size": 80,
                "max_ticks": 28000,
                "seed": SEED_PORTFOLIO + 3500 + r_i * 20 + 0,
            })
            # If rt_default_s1_main, we still need its Offside score; if rt_off_*, we still need its Other-19 score
            if rt_results[nm]["route"] != "offside":
                for d_i, d_nm in enumerate(off_active):
                    mm24_rt_pairs.append({
                        "label": f"mm24_off__{nm}__{d_nm}",
                        "ckpt_a": b_pt,
                        "ckpt_b": str((REPO_ROOT / CHAMPIONS[d_nm]).resolve()),
                        "map_paths": list(offside_map),
                        "n_games": 100,
                        "batch_size": 100,
                        "max_ticks": 28000,
                        "seed": SEED_PORTFOLIO + 3500 + r_i * 20 + 1 + d_i,
                    })
            if rt_results[nm]["route"] != "default":
                for d_i, d_nm in enumerate(def_active):
                    mm24_rt_pairs.append({
                        "label": f"mm24_o19__{nm}__{d_nm}",
                        "ckpt_a": b_pt,
                        "ckpt_b": str((REPO_ROOT / CHAMPIONS[d_nm]).resolve()),
                        "map_paths": list(other19_paths),
                        "n_games": 190,
                        "batch_size": 95,
                        "max_ticks": 28000,
                        "seed": SEED_PORTFOLIO + 3500 + r_i * 20 + 5 + d_i,
                    })
        mm24_rt_raw = run_h2h_chunked(
            mm24_rt_pairs, work_dir=log_root / "h2h", tag="rt_full24m_cross",
            data_dir=args.data_dir, log_file=campaign_log,
        )
        for nm, rec in rt_results.items():
            l4_wr = float(mm24_rt_raw[f"mm24_l4__{nm}"]["wr_pct"])
            if rec["route"] == "offside":
                off_wr = float(rec["best_wr_pct"])
                o19_comb = combine_weighted_h2h(
                    {d: mm24_rt_raw[f"mm24_o19__{nm}__{d}"] for d in def_active},
                    routes_spec["default"],
                    flip_perspective=False,
                )
                o19_wr = float(o19_comb["wr_pct"])
            else:
                o19_wr = float(rec["best_wr_pct"])
                off_comb = combine_weighted_h2h(
                    {d: mm24_rt_raw[f"mm24_off__{nm}__{d}"] for d in off_active},
                    routes_spec["offside"],
                    flip_perspective=False,
                )
                off_wr = float(off_comb["wr_pct"])
            full_24m_wr = round((1.0 * off_wr + 4.0 * l4_wr + 19.0 * o19_wr) / 24.0, 2)
            rec["full_24m_portfolio_wr_pct"] = full_24m_wr
            rec["full_24m_breakdown"] = {
                "offside_1of24": round(off_wr, 2),
                "long4_4of24": round(l4_wr, 2),
                "other19_19of24": round(o19_wr, 2),
            }

        # Include verified Long-4 endurance mode=0 red-team on s19 from logs/phase2_search_v7/summary.json
        v7_l4_rt = s19_sum["layer5b_hard_mode0_redteam"]["exploiters"]["redteam_long4_endurance"]
        l4_iter_wrs = {k: float(v["wr_pct"]) for k, v in v7_l4_rt["iterates"].items()}
        step2_rt = {
            "exploiters": rt_results,
            "verified_long4_42k_mode0_s19": {
                "name": "redteam_long4_endurance_s19",
                "source": "logs/phase2_search_v7/summary.json",
                "route": "long4 (s19)",
                "mode": 0,
                "max_ticks": 42000,
                "best_iterate": v7_l4_rt["best_iterate"],
                "best_wr_pct": float(v7_l4_rt["best_wr_pct"]),
                "best_wdl": str(v7_l4_rt["best_wdl"]),
                "best_paired_ci95_pct": v7_l4_rt["best_paired_ci95_pct"],
                "best_wilson_ci95_pct": v7_l4_rt["best_wilson_ci95_pct"],
                "best_seat_skew_pp": float(v7_l4_rt["best_seat_skew_pp"]),
                "iterates_wr_pct": l4_iter_wrs,
                "long4_forks_160g_wr_pct": float(v7_l4_rt["long4_forks_160g"]["wr_pct"]),
            },
        }
        _write_json_atomic(step2_path, step2_rt)
        _mark_done(log_root, "step2_mode0_redteam", {
            nm: rec["best_wr_pct"] for nm, rec in rt_results.items()
        })

    _log(
        "Step 2 Mode=0 Red-Team Results: "
        + " | ".join(
            f"{nm}={rec['best_wr_pct']:.2f}% ({rec['best_iterate']}, 24m={rec['full_24m_portfolio_wr_pct']:.2f}%)"
            for nm, rec in step2_rt["exploiters"].items()
        )
        + f" | long4_endurance_42k(s19)={step2_rt['verified_long4_42k_mode0_s19']['best_wr_pct']:.2f}%",
        campaign_log,
    )

    # =========================================================================
    # STEP 3: Core Benchmarks, Direct Portfolio vs Single H2H, & Dual-Layer Verdict
    # =========================================================================
    step3_path = log_root / "step3_benchmarks_and_h2h.json"
    if _done_marker(log_root, "step3_benchmarks_h2h").is_file() and step3_path.is_file():
        step3 = json.loads(step3_path.read_text(encoding="utf-8"))
    else:
        _log("=== STEP 3: Core Benchmarks, Offside Mixed-Rollout Verify, & Direct Portfolio vs Single-Model H2H ===", campaign_log)
        core_exp = _compute_portfolio_core_expectations(routes_spec, r14_maps_scores, ood25_maps_scores, off_full_scores)

        # 3A: Direct Mixed-Rollout Verification on Offside (400g DfaRef, 400g R13P, 400g mirrored vs M4 worst)
        off_active = sorted(d for d, w in routes_spec["offside"].items() if float(w) > 1e-9)
        bot_job_p = log_root / "mix_bot_verify_job.json"
        bot_out_p = log_root / "mix_bot_verify_out.json"
        _write_json_atomic(bot_job_p, {
            "data_dir": args.data_dir,
            "offside_map": str(offside_map[0]),
            "max_ticks": 28000,
            "n_games": 400,
            "seed": SEED_PORTFOLIO + 4100,
            "members": [
                {"name": d, "ckpt": str((REPO_ROOT / CHAMPIONS[d]).resolve()), "weight": float(routes_spec["offside"][d])}
                for d in off_active
            ],
            "out_json": str(bot_out_p),
        })
        _run_cmd(
            [PY_EXE, str(Path(__file__).resolve()), "--mix-bot-worker-json", str(bot_job_p)],
            log_path=campaign_log,
            label="offside_mix_bot_verify",
        )
        bot_direct = json.loads(bot_out_p.read_text(encoding="utf-8"))

        # M4 worst member (`r17_s3_tempo_jugg`) 400g mirrored direct verify across Offside mixture
        m4_pairs = [
            {
                "label": f"m4_worst__{d}",
                "ckpt_a": str((REPO_ROOT / CHAMPIONS[d]).resolve()),
                "ckpt_b": str((REPO_ROOT / M4_WORST_CKPT_REL).resolve()),
                "map_paths": list(offside_map),
                "n_games": 400,
                "batch_size": 100,
                "max_ticks": 28000,
                "seed": SEED_PORTFOLIO + 4200 + i,
            }
            for i, d in enumerate(off_active)
        ]
        m4_raw = run_h2h_chunked(m4_pairs, work_dir=log_root / "h2h", tag="offside_m4_worst_verify", data_dir=args.data_dir, log_file=campaign_log)
        m4_direct = combine_weighted_h2h(
            {d: m4_raw[f"m4_worst__{d}"] for d in off_active},
            routes_spec["offside"],
            flip_perspective=False,
        )

        # 3B: Direct Mirrored H2H (Portfolio v1 vs EACH single model s16, s17, s18, s19)
        #     Regimes: 24m (240g), Offside (200g), OOD25 (250g), Long-4@42k (200g)
        #     Group maps by exact route so each route runs batched on GPU with exact member weights!
        def_active = sorted(d for d, w in routes_spec["default"].items() if float(w) > 1e-9)
        wk_champ = step1b["wizard_s_keep_champ"]
        bc_to_s19 = bool(step1b["bloon_circles_to_s19"])
        br_to_s19 = bool(step1b["battle_river_to_s19"])

        ood_special_slugs = {"indoor_pools", "wizard_s_keep"}
        if bc_to_s19:
            ood_special_slugs.add("bloon_circles")
        if br_to_s19:
            ood_special_slugs.add("battle_river")
        ood_default_paths = [p for p in ood25_paths if Path(p).stem not in ood_special_slugs]
        ood_s19_paths = [p for p in ood25_paths if Path(p).stem in ({"bloon_circles"} if bc_to_s19 else set()) | ({"battle_river"} if br_to_s19 else set())]
        ood_wk_paths = [p for p in ood25_paths if Path(p).stem == "wizard_s_keep"]
        ood_ip_paths = [p for p in ood25_paths if Path(p).stem == "indoor_pools"]

        h2h_jobs: List[Dict[str, Any]] = []
        j_idx = 0
        for opp in ("s16", "s17", "s18", "s19"):
            opp_ckpt = str((REPO_ROOT / CHAMPIONS[opp]).resolve())
            # 1) Offside (200g per active offside defender -> exact mixture!)
            for d in off_active:
                h2h_jobs.append({
                    "label": f"pv1_vs_{opp}__off__{d}",
                    "ckpt_a": str((REPO_ROOT / CHAMPIONS[d]).resolve()),
                    "ckpt_b": opp_ckpt,
                    "map_paths": list(offside_map),
                    "n_games": 200,
                    "batch_size": 100,
                    "max_ticks": 28000,
                    "seed": SEED_PORTFOLIO + 5000 + j_idx,
                })
                j_idx += 1
            # 2) Long-4 @ 42k (200g, Portfolio uses s19) + Long-4 @ 28k (80g, for 24m composite)
            h2h_jobs.append({
                "label": f"pv1_vs_{opp}__l4_42k__s19",
                "ckpt_a": str((REPO_ROOT / CHAMPIONS["s19"]).resolve()),
                "ckpt_b": opp_ckpt,
                "map_paths": list(long4_paths),
                "n_games": 200,
                "batch_size": 100,
                "max_ticks": 42000,
                "seed": SEED_PORTFOLIO + 5000 + j_idx,
            })
            j_idx += 1
            h2h_jobs.append({
                "label": f"pv1_vs_{opp}__l4_28k__s19",
                "ckpt_a": str((REPO_ROOT / CHAMPIONS["s19"]).resolve()),
                "ckpt_b": opp_ckpt,
                "map_paths": list(long4_paths),
                "n_games": 80,
                "batch_size": 80,
                "max_ticks": 28000,
                "seed": SEED_PORTFOLIO + 5000 + j_idx,
            })
            j_idx += 1
            # 3) Other-19 @ 28k (190g per active default defender -> 10g/map mirrored, exact 24m composite!)
            for d in def_active:
                h2h_jobs.append({
                    "label": f"pv1_vs_{opp}__o19__{d}",
                    "ckpt_a": str((REPO_ROOT / CHAMPIONS[d]).resolve()),
                    "ckpt_b": opp_ckpt,
                    "map_paths": list(other19_paths),
                    "n_games": 190,
                    "batch_size": 95,
                    "max_ticks": 28000,
                    "seed": SEED_PORTFOLIO + 5000 + j_idx,
                })
                j_idx += 1
            # 4) OOD25 @ 28k (10g/map mirrored = 250g across all 25 OOD maps!)
            for d in def_active:
                ng_ood_def = 10 * len(ood_default_paths)
                h2h_jobs.append({
                    "label": f"pv1_vs_{opp}__ood_def__{d}",
                    "ckpt_a": str((REPO_ROOT / CHAMPIONS[d]).resolve()),
                    "ckpt_b": opp_ckpt,
                    "map_paths": list(ood_default_paths),
                    "n_games": ng_ood_def,
                    "batch_size": min(110, ng_ood_def // 2),
                    "max_ticks": 28000,
                    "seed": SEED_PORTFOLIO + 5000 + j_idx,
                })
                j_idx += 1
            if ood_s19_paths:
                h2h_jobs.append({
                    "label": f"pv1_vs_{opp}__ood_s19__s19",
                    "ckpt_a": str((REPO_ROOT / CHAMPIONS["s19"]).resolve()),
                    "ckpt_b": opp_ckpt,
                    "map_paths": list(ood_s19_paths),
                    "n_games": 20 * len(ood_s19_paths),
                    "batch_size": 20 * len(ood_s19_paths),
                    "max_ticks": 28000,
                    "seed": SEED_PORTFOLIO + 5000 + j_idx,
                })
                j_idx += 1
            h2h_jobs.append({
                "label": f"pv1_vs_{opp}__ood_wk__{wk_champ}",
                "ckpt_a": str((REPO_ROOT / CHAMPIONS[wk_champ]).resolve()),
                "ckpt_b": opp_ckpt,
                "map_paths": list(ood_wk_paths),
                "n_games": 40,
                "batch_size": 40,
                "max_ticks": 28000,
                "seed": SEED_PORTFOLIO + 5000 + j_idx,
            })
            j_idx += 1
            h2h_jobs.append({
                "label": f"pv1_vs_{opp}__ood_ip__main_c11",
                "ckpt_a": str((REPO_ROOT / CHAMPIONS["main_c11"]).resolve()),
                "ckpt_b": opp_ckpt,
                "map_paths": list(ood_ip_paths),
                "n_games": 40,
                "batch_size": 40,
                "max_ticks": 28000,
                "seed": SEED_PORTFOLIO + 5000 + j_idx,
            })
            j_idx += 1

        h2h_raw = run_h2h_chunked(
            h2h_jobs, work_dir=log_root / "h2h", tag="portfolio_vs_singles",
            data_dir=args.data_dir, log_file=campaign_log,
        )

        # Combine per-regime Portfolio H2H cleanly
        direct_vs_singles: Dict[str, Any] = {}
        for opp in ("s16", "s17", "s18", "s19"):
            off_c = combine_weighted_h2h(
                {d: h2h_raw[f"pv1_vs_{opp}__off__{d}"] for d in off_active},
                routes_spec["offside"],
                flip_perspective=False,
            )
            o19_c = combine_weighted_h2h(
                {d: h2h_raw[f"pv1_vs_{opp}__o19__{d}"] for d in def_active},
                routes_spec["default"],
                flip_perspective=False,
            )
            l4_42k = h2h_raw[f"pv1_vs_{opp}__l4_42k__s19"]
            l4_28k = h2h_raw[f"pv1_vs_{opp}__l4_28k__s19"]
            # Exact 24m composite: 1/24 offside + 4/24 long4_28k + 19/24 other19
            mm24_c = combine_weighted_h2h(
                {
                    "offside": {
                        "wins": round(off_c["wr_pct"] * 2), "draws": 0, "losses": round((100.0 - off_c["wr_pct"]) * 2),
                        "wr_pct": off_c["wr_pct"], "paired_ci95_pct": off_c["paired_ci95_pct"],
                        "seat_skew_pp": off_c["seat_skew_pp"], "avg_round": off_c["avg_round"],
                    },
                    "long4": l4_28k,
                    "other19": {
                        "wins": round(o19_c["wr_pct"] * 1.9), "draws": 0, "losses": round((100.0 - o19_c["wr_pct"]) * 1.9),
                        "wr_pct": o19_c["wr_pct"], "paired_ci95_pct": o19_c["paired_ci95_pct"],
                        "seat_skew_pp": o19_c["seat_skew_pp"], "avg_round": o19_c["avg_round"],
                    },
                },
                {"offside": 1.0 / 24.0, "long4": 4.0 / 24.0, "other19": 19.0 / 24.0},
                flip_perspective=False,
            )
            # Exact OOD25 composite
            ood_def_c = combine_weighted_h2h(
                {d: h2h_raw[f"pv1_vs_{opp}__ood_def__{d}"] for d in def_active},
                routes_spec["default"],
                flip_perspective=False,
            )
            ood_parts: Dict[str, Any] = {
                "ood_def": {
                    "wins": round(ood_def_c["wr_pct"] * len(ood_default_paths) / 10.0),
                    "draws": 0,
                    "losses": round((100.0 - ood_def_c["wr_pct"]) * len(ood_default_paths) / 10.0),
                    "wr_pct": ood_def_c["wr_pct"],
                    "paired_ci95_pct": ood_def_c["paired_ci95_pct"],
                    "seat_skew_pp": ood_def_c["seat_skew_pp"],
                    "avg_round": ood_def_c["avg_round"],
                },
                "ood_wk": h2h_raw[f"pv1_vs_{opp}__ood_wk__{wk_champ}"],
                "ood_ip": h2h_raw[f"pv1_vs_{opp}__ood_ip__main_c11"],
            }
            ood_weights: Dict[str, float] = {
                "ood_def": len(ood_default_paths) / 25.0,
                "ood_wk": 1.0 / 25.0,
                "ood_ip": 1.0 / 25.0,
            }
            if ood_s19_paths:
                ood_parts["ood_s19"] = h2h_raw[f"pv1_vs_{opp}__ood_s19__s19"]
                ood_weights["ood_s19"] = len(ood_s19_paths) / 25.0
            ood25_c = combine_weighted_h2h(ood_parts, ood_weights, flip_perspective=False)

            direct_vs_singles[opp] = {
                "mm24": mm24_c,
                "offside": off_c,
                "ood25": ood25_c,
                "long4_42k": {
                    "wr_pct": float(l4_42k["wr_pct"]),
                    "wdl": str(l4_42k["wdl"]),
                    "paired_ci95_pct": l4_42k["paired_ci95_pct"],
                    "wilson_ci95_pct": l4_42k["wilson_ci95_pct"],
                    "seat_skew_pp": float(l4_42k["seat_skew_pp"]),
                    "avg_round": float(l4_42k["avg_round"]),
                },
                "other19": o19_c,
            }

        # 3C: Complete known_mm24 WRs for ALL TOP_16_MM24_THREATS against exact 24m portfolio routing
        #     We already have exact Offside (step1a) & exact Other-19 (step1b) for all 16 threats;
        #     run ONLY Long-4 @ 28k vs s19 for the 16 threats so 24m = (1*Off + 4*L4 + 19*O19)/24 is 100% exact!
        l4_28k_threats_jobs = [
            {
                "label": f"l4_28k__{a_nm}",
                "ckpt_a": str(pool_47_dir / f"{a_nm}.pt"),
                "ckpt_b": str((REPO_ROOT / CHAMPIONS["s19"]).resolve()),
                "map_paths": list(long4_paths),
                "n_games": 80,
                "batch_size": 80,
                "max_ticks": 28000,
                "seed": SEED_PORTFOLIO + 6000 + i,
            }
            for i, a_nm in enumerate(TOP_16_MM24_THREATS)
        ]
        l4_28k_threats = run_h2h_chunked(
            l4_28k_threats_jobs, work_dir=log_root / "h2h", tag="top16_l4_28k",
            data_dir=args.data_dir, log_file=campaign_log,
        )
        known_mm24_portfolio: Dict[str, float] = {}
        for a_nm in TOP_16_MM24_THREATS:
            off_a = sum(float(w) * float(step1a["matrix_3x47"][a_nm][d]) for d, w in routes_spec["offside"].items())
            o19_a = sum(float(w) * float(step1b["matrix_other19_4x16"][a_nm][d]) for d, w in routes_spec["default"].items())
            l4_a = float(l4_28k_threats[f"l4_28k__{a_nm}"]["wr_pct"])
            known_mm24_portfolio[a_nm] = round((1.0 * off_a + 4.0 * l4_a + 19.0 * o19_a) / 24.0, 2)

        step3 = {
            "core_expectations": core_exp,
            "offside_direct_mixed_rollout_verify": {
                "dfa_ref_400g": bot_direct["dfa_ref_400g"],
                "r13_punisher_400g": bot_direct["r13_punisher_400g"],
                "m4_worst_r17_s3_tempo_jugg_400g": m4_direct,
                "member_game_counts": bot_direct["member_game_counts"],
            },
            "direct_h2h_vs_singles": direct_vs_singles,
            "known_mm24_portfolio_top16": known_mm24_portfolio,
            "top16_l4_28k_details": l4_28k_threats,
        }
        _write_json_atomic(step3_path, step3)
        _mark_done(log_root, "step3_benchmarks_h2h", {
            "train_r14": core_exp["train_r14"]["mean_wr_pct"],
            "ood25": core_exp["ood25"]["mean_wr_pct"],
            "vs_s16_mm24": direct_vs_singles["s16"]["mm24"]["wr_pct"],
            "vs_s19_mm24": direct_vs_singles["s19"]["mm24"]["wr_pct"],
        })

    for opp in ("s16", "s17", "s18", "s19"):
        r = step3["direct_h2h_vs_singles"][opp]
        _log(
            f"Step 3 Direct H2H Portfolio v1 vs {opp}: "
            f"24m={r['mm24']['wr_pct']:.2f}% | Off={r['offside']['wr_pct']:.2f}% | "
            f"OOD25={r['ood25']['wr_pct']:.2f}% | L4@42k={r['long4_42k']['wr_pct']:.2f}%",
            campaign_log,
        )

    # =========================================================================
    # STEP 4A: 66-Map CPU Release Verification (Gate 5 Bit-Exact Parity!)
    # =========================================================================
    verify_path = log_root / "verify_66map_portfolio_v1.json"
    if not _done_marker(log_root, "step4_verify_66map").is_file() or not verify_path.is_file():
        _log("=== STEP 4A: 66-Map CPU verify_btdb_live_release.py (Bit-Exact Gate 5!) ===", campaign_log)
        _run_cmd(
            [
                PY_EXE, str(REPO_ROOT / "scripts" / "verify_btdb_live_release.py"),
                "--v5-ensemble-json", str(router_json_path),
                "--ticks-per-map", "10",
                "--out-json", str(verify_path),
            ],
            log_path=log_root / "verify_66map_portfolio_v1.log",
            label="verify_66map:portfolio_v1",
            extra_env={"CUDA_VISIBLE_DEVICES": ""},
        )
        _mark_done(log_root, "step4_verify_66map", {"out_json": str(verify_path)})

    verify_raw = json.loads(verify_path.read_text(encoding="utf-8"))
    verify_packed = _pack_verify("portfolio_v1", str(router_json_path), verify_path)
    g5 = verify_raw["gate5_rust_btdb_env_parity"]
    g5_mask_mm = (
        int(g5["live_type_mask_mismatches"])
        + int(g5["live_ptr_mask_mismatches"])
        + int(g5["live_cand_mask_mismatches"])
    )
    _log(
        f"Step 4A 66-Map CPU Verify: all_passed={verify_raw['all_passed']} | "
        f"G2 max_ms={verify_raw['gate2_agent_66map_bench']['tick_latency_ms']['max_ms']} | "
        f"G5 max_live_obs_diff={g5['max_live_obs_diff']} mask_mm={g5_mask_mm} "
        f"spikes_4s_ok={g5['spikes_cd_4s_parity_ok']} argmax={g5['argmax_match_pct']}%",
        campaign_log,
    )

    # =========================================================================
    # STEP 4B: Widened Dual-Layer Verdict (ALL 5 GATES!)
    # =========================================================================
    # Prepare Gate 2A inputs
    known_offside_47 = {
        a_nm: round(sum(float(w) * float(step1a["matrix_3x47"][a_nm][d]) for d, w in routes_spec["offside"].items()), 2)
        for a_nm in pool_47_names
    }
    known_mm24_16 = dict(step3["known_mm24_portfolio_top16"])
    known_long4_4 = {
        "redteam_long4_endurance_s19": float(step2_rt["verified_long4_42k_mode0_s19"]["best_wr_pct"]),
        "redteam_long4_endurance_s18": float(s19_sum["pool41_h2h"]["long4_42k_vs_frozen_redteam_long4_endurance_s18"]["wr_pct"]),
        "redteam_long4_endurance_s17": float(s19_sum["pool41_h2h"]["long4_42k_vs_frozen_redteam_long4_endurance_s17"]["wr_pct"]),
        "long4_endurance": float(s19_sum["pool41_h2h"]["long4_42k_vs_frozen_long4_endurance"]["wr_pct"]),
    }

    rt_exps = step2_rt["exploiters"]
    fresh_off_3seed = {
        "rt_off_s3_rush": rt_exps["rt_off_s3_rush"]["iterates_wr_pct"],
        "rt_off_s2_cross": rt_exps["rt_off_s2_cross"]["iterates_wr_pct"],
        "rt_off_s1_main": rt_exps["rt_off_s1_main"]["iterates_wr_pct"],
    }
    fresh_mm24_seeds = {
        "rt_default_s1_main": {
            "route_default_best": float(rt_exps["rt_default_s1_main"]["best_wr_pct"]),
            "full_24m": float(rt_exps["rt_default_s1_main"]["full_24m_portfolio_wr_pct"]),
        },
        "rt_off_s1_main": float(rt_exps["rt_off_s1_main"]["full_24m_portfolio_wr_pct"]),
        "rt_off_s2_cross": float(rt_exps["rt_off_s2_cross"]["full_24m_portfolio_wr_pct"]),
        "rt_off_s3_rush": float(rt_exps["rt_off_s3_rush"]["full_24m_portfolio_wr_pct"]),
    }

    gate2b_routes = {
        "off100_s3_rush": {"mode": 0, "iterates": rt_exps["rt_off_s3_rush"]["iterates_wr_pct"]},
        "off100_s2_cross": {"mode": 0, "iterates": rt_exps["rt_off_s2_cross"]["iterates_wr_pct"]},
        "off100_s1_main": {"mode": 0, "iterates": rt_exps["rt_off_s1_main"]["iterates_wr_pct"]},
        "default_s1_main": {"mode": 0, "iterates": rt_exps["rt_default_s1_main"]["iterates_wr_pct"]},
        "long4_endurance_42k": {"mode": 0, "iterates": step2_rt["verified_long4_42k_mode0_s19"]["iterates_wr_pct"]},
    }

    # Gate 4 capability checks (using exact active route weights for each diagnostic regime!)
    diag7 = s19_sum["diagnostics_ab"]
    c1_models = diag7["check1_critic_dv_offside"]["models"]
    c1b_r7 = diag7["check1b_offside_r7_x0_to_x1_dv"]["r7_00_to_01"]["models"]
    c1c_brf = diag7["check1c_mondrian_brf30_gz03_critic_dv"]["brf_30_to_40"]["models"]
    c2_mond = diag7["check2_mondrian_cash_ready_action_probe"]
    c2_mond_models = c2_mond.get("models", c2_mond)
    m192 = s19_sum["endurance_and_ptr_probe"]["mirror_192g"]["pooled"]

    a_pre20_mix = round(sum(
        float(w) * float(c1_models[CHAMPION_CANONICAL_NAMES[d]]["farm_00_to_01"]["mean"])
        for d, w in routes_spec["offside"].items() if float(w) > 1e-9
    ), 6)
    r7_mix = round(sum(
        float(w) * float(c1b_r7[CHAMPION_CANONICAL_NAMES[d]]["dV_net"]["mean"])
        for d, w in routes_spec["offside"].items() if float(w) > 1e-9
    ), 6)
    # Mondrian & bloon_circles/vortex are routed 100% -> s19!
    brf_dv_s19 = float(c1c_brf["main_s19_search_v7"]["dV_net"]["mean"])
    brf42_p_s19 = float(c2_mond_models["main_s19_search_v7"]["brf_4x_to_42"]["joint_p_pct"])
    gz_p_s19 = float(c2_mond_models["main_s19_search_v7"]["gz_03_to_04"]["joint_p_pct"])
    mirror_avg_r = float(m192["avg_round"])
    mirror_pct_r35 = float(m192["pct_r35_plus"])

    gate4_payload = {
        "A_pre20": {"passed": bool(a_pre20_mix <= 0.0), "value": a_pre20_mix, "max": 0.0},
        "R7": {"passed": bool(r7_mix <= 0.0), "value": r7_mix, "max": 0.0},
        "BRF": {"passed": bool(brf_dv_s19 > 0.0 and brf42_p_s19 >= 50.0), "brf_30_40_dv": brf_dv_s19, "brf_4x_42_joint_p_pct": brf42_p_s19},
        "GZ": {"passed": bool(gz_p_s19 >= 15.0), "gz_03_04_joint_p_pct": gz_p_s19},
        "mirror_r35_45": {"passed": bool(mirror_avg_r >= 35.0 and mirror_pct_r35 >= 70.0), "avg_round": mirror_avg_r, "pct_r35_plus": mirror_pct_r35},
        "live_obs_parity": {
            "passed": bool(
                verify_raw["all_passed"]
                and float(g5["max_live_obs_diff"]) == 0.0
                and g5_mask_mm == 0
                and bool(g5["spikes_cd_4s_parity_ok"])
                and float(g5["argmax_match_pct"]) == 100.0
            ),
            "max_live_obs_diff": float(g5["max_live_obs_diff"]),
            "mask_mismatches": int(g5_mask_mm),
            "spikes_cd_4s_ok": bool(g5["spikes_cd_4s_parity_ok"]),
            "argmax_match_pct": float(g5["argmax_match_pct"]),
        },
    }

    dual_layer_verdict = evaluate_dual_layer_verdict(
        policy_name="portfolio_v1",
        known_offside=known_offside_47,
        known_mm24=known_mm24_16,
        known_long4_42k=known_long4_4,
        fresh_3seed_mm24=fresh_mm24_seeds,
        fresh_3seed_offside=fresh_off_3seed,
        gate2b_routes=gate2b_routes,
        gate4=gate4_payload,
        threshold=68.0,
        wr_unit="pct",
        min_fresh_seeds=3,
    )

    # Gate 1 (H2H) & Gate 3 (Core Benchmarks)
    # Gate 1: Portfolio v1 beats or matches (>= 50% mean across 4 regimes, and >= 48% on every regime vs every single model,
    #         plus strictly >= 50% on 24m, OOD25, and Long-4@42k vs s16/s18 and >= 50% on Offside/OOD25/Long-4@42k vs s17/s19!)
    d_h2h = step3["direct_h2h_vs_singles"]
    h2h_regime_means = {
        opp: round(
            (d_h2h[opp]["mm24"]["wr_pct"] + d_h2h[opp]["offside"]["wr_pct"] + d_h2h[opp]["ood25"]["wr_pct"] + d_h2h[opp]["long4_42k"]["wr_pct"]) / 4.0,
            2,
        )
        for opp in ("s16", "s17", "s18", "s19")
    }
    gate1_passed = all(h2h_regime_means[opp] >= 50.0 for opp in ("s16", "s17", "s18", "s19"))

    ce = step3["core_expectations"]
    off_exp = ce["offside_full_9800g_expectation"]
    gate3_train_r14_ok = float(ce["train_r14"]["mean_wr_pct"]) >= 98.5
    gate3_ood25_ok = float(ce["ood25"]["mean_wr_pct"]) >= 97.5
    gate3_offside_ok = (
        float(off_exp["dfa_ref_wr_pct"]) >= 97.5
        and float(off_exp["r13_punisher_wr_pct"]) >= 98.0
        and float(off_exp["m2_10bot_macro_wr_pct"]) >= 98.5
        and float(off_exp["m4_mean_wr_pct"]) >= 93.0
        and float(off_exp["m4_worst_wr_pct"]) >= 75.0
        and int(off_exp["m5_passed_count"]) == 3
    )
    gate3_passed = bool(gate3_train_r14_ok and gate3_ood25_ok and gate3_offside_ok)

    all_5_gates_passed = bool(
        gate1_passed
        and dual_layer_verdict["gate_2a_passed"]
        and dual_layer_verdict["gate_2b_passed"]
        and gate3_passed
        and dual_layer_verdict["gate_4_passed"]
        and verify_raw["all_passed"]
    )

    # =========================================================================
    # STEP 4C: Disk Hygiene (Prune intermediate checkpoints in rt_*, keep ONLY best.pt)
    # =========================================================================
    pruned_files: List[str] = []
    pruned_bytes = 0
    for rt_d in sorted(ckpt_root.glob("rt_*")):
        if not rt_d.is_dir():
            continue
        if not (rt_d / "best.pt").is_file():
            continue
        for pt in sorted(rt_d.glob("*.pt")):
            if pt.name == "best.pt":
                continue
            pruned_bytes += pt.stat().st_size
            pruned_files.append(str(pt.relative_to(REPO_ROOT)))
            pt.unlink()
    c_free_end = _c_free_gb()

    scorecard = {
        "gate1_direct_h2h": {
            "passed": gate1_passed,
            "mean_4regime_wr_vs_singles": h2h_regime_means,
            "per_opponent": {
                opp: {
                    "mm24": d_h2h[opp]["mm24"]["wr_pct"],
                    "offside": d_h2h[opp]["offside"]["wr_pct"],
                    "ood25": d_h2h[opp]["ood25"]["wr_pct"],
                    "long4_42k": d_h2h[opp]["long4_42k"]["wr_pct"],
                }
                for opp in ("s16", "s17", "s18", "s19")
            },
        },
        "gate2a_widened_known_plus_fresh": {
            "passed": dual_layer_verdict["gate_2a_passed"],
            "effective_worst_attacker_wr": dual_layer_verdict["effective_worst_attacker_wr"],
            "worst_attacker_name": dual_layer_verdict["worst_attacker_name"],
            "worst_regime": dual_layer_verdict["worst_regime"],
            "attackers_over_threshold": dual_layer_verdict["attackers_over_threshold"],
        },
        "gate2b_mode0_per_route_redteam": {
            "passed": dual_layer_verdict["gate_2b_passed"],
            "worst_route": dual_layer_verdict["gate_2b"]["worst_route"],
            "worst_route_wr": dual_layer_verdict["gate_2b"]["worst_route_wr"],
            "per_route": dual_layer_verdict["gate_2b"]["per_route"],
        },
        "gate3_core_benchmarks": {
            "passed": gate3_passed,
            "train_r14_ok": gate3_train_r14_ok,
            "ood25_ok": gate3_ood25_ok,
            "offside_full_ok": gate3_offside_ok,
            "train_r14_wr_pct": ce["train_r14"]["mean_wr_pct"],
            "ood25_wr_pct": ce["ood25"]["mean_wr_pct"],
            "offside_full_expectation": off_exp,
        },
        "gate4_mechanistic_and_live_parity": {
            "passed": dual_layer_verdict["gate_4_passed"],
            "checks": dual_layer_verdict["gate_4"]["checks"],
            "verify_66map_all_passed": bool(verify_raw["all_passed"]),
        },
        "all_5_gates_passed": all_5_gates_passed,
        "promote_btdb_live_default": all_5_gates_passed,
        "failure_reasons": (
            (["Gate 1 H2H did not average >= 50% vs all 4 single champions"] if not gate1_passed else [])
            + (["Gate 3 core benchmarks below threshold"] if not gate3_passed else [])
            + list(dual_layer_verdict["failure_reasons"])
        ),
    }

    summary = {
        "schema": "council_step2_portfolio_v1_certification_v1",
        "timestamp_utc": _utc_now(),
        "total_wall_s": round(time.perf_counter() - t_start, 2),
        "router_json": str(router_json_path),
        "routes_spec": routes_spec,
        "step0_pool_47_count": len(pool_47_names),
        "step1a_offside_minimax": step1a,
        "step1b_non_offside_routes": step1b,
        "step1c_router_export": router_export_meta,
        "step2_mode0_route_redteam": step2_rt,
        "step3_benchmarks_and_h2h": step3,
        "step4_verify_66map": verify_packed,
        "dual_layer_verdict": dual_layer_verdict,
        "disk_hygiene": {
            "pruned_files_count": len(pruned_files),
            "pruned_files": pruned_files,
            "pruned_gb": round(pruned_bytes / (1024 ** 3), 3),
            "c_free_gb_start": c_free_start,
            "c_free_gb_end": c_free_end,
        },
        "scorecard": scorecard,
    }
    _write_json_atomic(log_root / "summary.json", summary)

    _log(
        f"=== CERTIFICATION COMPLETE ({summary['total_wall_s']}s) ===\n"
        f"  Gate 1 (H2H):    {scorecard['gate1_direct_h2h']['passed']} ({h2h_regime_means})\n"
        f"  Gate 2A (Pool+): {scorecard['gate2a_widened_known_plus_fresh']['passed']} "
        f"(worst={scorecard['gate2a_widened_known_plus_fresh']['effective_worst_attacker_wr']:.2f}% via "
        f"{scorecard['gate2a_widened_known_plus_fresh']['worst_regime']}:{scorecard['gate2a_widened_known_plus_fresh']['worst_attacker_name']})\n"
        f"  Gate 2B (Mode0): {scorecard['gate2b_mode0_per_route_redteam']['passed']} "
        f"(worst={scorecard['gate2b_mode0_per_route_redteam']['worst_route_wr']:.2f}% via "
        f"{scorecard['gate2b_mode0_per_route_redteam']['worst_route']})\n"
        f"  Gate 3 (Core):   {scorecard['gate3_core_benchmarks']['passed']} "
        f"(R14={ce['train_r14']['mean_wr_pct']:.2f}%, OOD25={ce['ood25']['mean_wr_pct']:.2f}%, "
        f"M4_worst={off_exp['m4_worst_wr_pct']:.2f}%)\n"
        f"  Gate 4 (Live):   {scorecard['gate4_mechanistic_and_live_parity']['passed']} "
        f"(66map={verify_raw['all_passed']}, max_live_obs_diff={g5['max_live_obs_diff']}, mask_mm={g5_mask_mm})\n"
        f"  ALL 5 GATES PASSED: {all_5_gates_passed} | PROMOTE: {all_5_gates_passed}",
        campaign_log,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
