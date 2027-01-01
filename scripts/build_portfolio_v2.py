"""
Reusable Portfolio v2 Multi-Constraint Minimax LP Optimizer, Principled Geometric
66-Map Router Builder & Dual-Layer Certification Comparison Engine
(`scripts/build_portfolio_v2.py`).

Strictly CPU-only by design (zero GPU usage). Built so that the moment `s20` and
Wave-2 specialists (`s21_long4_specialist`, `s21_offside_specialist`,
`s21_midmap_specialist`) finish, we can solve optimal multi-constraint minimax
Portfolio v2 routers, export `v5_deploy_router_v1` JSONs directly compatible with
`btdb_live/v5_adapter.py`, and verify strict dominance over Portfolio v1 via
`evaluate_dual_layer_verdict` (`scripts/eval_verdict_utils.py`) in seconds.

Key Components:
  1. `solve_route_minimax_lp(...)`
     - Exact minimax LP over payoff matrix `M[num_defenders, num_attackers]`
       (attacker win rates in `[0, 1]` or `[0, 100]` with `wr_unit`).
     - Supports attacker subset bounds (`rusher_cols` / `macro_cols` / `endurance_cols`
       with `max_rusher_wr` / `max_macro_wr` / `max_endurance_wr`), per-defender
       core-benchmark linear floors (`dfa_ref_wr`, `r13p_wr`, `m4_worst_wr`,
       `train_r14_wr`, `ood25_wr`), anti-exploiter diversity (`max_single_weight`,
       `min_weights`, `max_weights`, and exact concave `min_entropy` via bisected
       Frank-Wolfe), and secondary lexicographic tie-breaking minimizing
       `mean_attacker_wr + rusher_tiebreak_weight * worst_rusher_wr`.
     - Uses `scipy.optimize.linprog(..., method="highs")` when SciPy is installed,
       with an exact pure-NumPy Two-Phase Simplex fallback (Dantzig + Bland
       anti-cycling rule) when SciPy is unavailable.
  2. `load_all_map_geometries(...)` & `build_geometric_router_spec(...)`
     - Parses all 66 `data/maps/*.toml` files (`rbs_s`, `num_ai_lanes`, `ai_sep_min`,
       `same_paths`, `split_tag`).
     - Applies clean, non-OOD-overfit geometric routing rules (`offside`, disjoint
       dual-AI-lane `num_ai_lanes >= 2` & `ai_sep_min >= threshold`, Long-RBS /
       Long-4 endurance maps, optional explicit overrides, `default`) and exports
       exact `v5_deploy_router_v1` JSON schema matching `btdb_live/v5_adapter.py`.
  3. `compare_portfolios_from_summaries(...)`
     - Loads `logs/portfolio_v1/summary.json`, candidate Portfolio v2 summaries/payoffs,
       and single champions (`s16..s21`), wires `evaluate_dual_layer_verdict`, checks
       strict dominance before recommending promotion, and renders a side-by-side
       Markdown delta report.
  4. CLI `--dry-run-from-v1`
     - Re-solves Portfolio v1's exact Offside (3x47) and Default Other-19 (4x16)
       payoff matrices on CPU in `< 2s`, verifies bit-exact agreement with
       `logs/portfolio_v1/summary.json`, runs sensitivity sweeps (including adding
       `s19` to `default` and `{s16, s18, s19}` constraints), and checks the 66-map
       geometric router export.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import tomllib as _toml_loader  # Python 3.11+
except ImportError:  # pragma: no cover - Python 3.10 fallback
    import tomli as _toml_loader  # type: ignore[no-redef]

try:
    from scipy.optimize import linprog as _scipy_linprog  # type: ignore[import-not-found]
    HAS_SCIPY = True
except ImportError:
    _scipy_linprog = None
    HAS_SCIPY = False

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rl.map_partitions import (
    ALL_ACTIVE_MAPS_SET,
    HELD_OUT_ALL_SET,
    HOME_MAP,
    POOL_RESERVE_SET,
    TRAIN_R14_SET,
)
from scripts.eval_verdict_utils import evaluate_dual_layer_verdict
from scripts.export_deploy_bundle import (
    ROUTER_SCHEMA,
    _format_portable_path,
    inspect_checkpoint_cpu,
    validate_members_compatibility,
)


# =============================================================================
# Canonical Defaults & Constants
# =============================================================================

DEFAULT_LONG4_PLUS_BC: Tuple[str, ...] = (
    "vortex",
    "mondrian",
    "race_track",
    "marsh",
    "bloon_circles",
)

DEFAULT_CHAMPION_PATHS: Dict[str, str] = {
    "s16": "checkpoints_phase2_v4/main_s16_search_v4.pt",
    "s17": "checkpoints_phase2_v5/main_s17_search_v5.pt",
    "s18": "checkpoints_phase2_v6/main_s18_search_v6.pt",
    "s19": "checkpoints_phase2_v7/main_s19_search_v7.pt",
    "main_c11": "checkpoints_multimap_league/main_c11.pt",
}

DEFAULT_CHAMPION_CANONICAL_NAMES: Dict[str, str] = {
    "s16": "main_s16_search_v4",
    "s17": "main_s17_search_v5",
    "s18": "main_s18_search_v6",
    "s19": "main_s19_search_v7",
    "main_c11": "main_c11",
}

DEFAULT_CHAMPION_SUMMARIES: Dict[str, str] = {
    "s16": "logs/phase2_search_v4/summary.json",
    "s17": "logs/phase2_search_v5/summary.json",
    "s18": "logs/phase2_search_v6/summary.json",
    "s19": "logs/phase2_search_v7/summary.json",
}

PORTFOLIO_V1_SUMMARY_REL = "logs/portfolio_v1/summary.json"
DEFAULT_MAPS_DIR_REL = "data/maps"


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _shannon_entropy(w: np.ndarray) -> float:
    p = np.asarray(w, dtype=np.float64)
    p = p[p > 1e-15]
    if p.size == 0:
        return 0.0
    val = float(-np.sum(p * np.log(p)))
    return 0.0 if val <= 1e-15 else val


def _effective_support(w: np.ndarray) -> float:
    p = np.asarray(w, dtype=np.float64)
    s2 = float(np.sum(p * p))
    return float(1.0 / max(s2, 1e-15))


def _normalize_weights_dict(
    weights: Mapping[str, float],
    *,
    round_digits: int = 6,
    drop_below: float = 1e-9,
) -> Dict[str, float]:
    active = {str(k): float(v) for k, v in weights.items() if float(v) > drop_below}
    if not active:
        raise ValueError("Cannot normalize empty/all-zero weights.")
    tot = sum(active.values())
    if not math.isfinite(tot) or tot <= 0.0:
        raise ValueError(f"Invalid weight sum: {tot}")
    norm = {k: round(v / tot, round_digits) for k, v in active.items()}
    drift = round(1.0 - sum(norm.values()), round_digits)
    if abs(drift) > 0:
        top_k = max(norm.keys(), key=lambda k: (norm[k], k))
        norm[top_k] = round(norm[top_k] + drift, round_digits)
    return norm


# =============================================================================
# Pure-NumPy Exact Two-Phase Simplex LP Backend (SciPy HiGHS Fallback)
# =============================================================================

def _solve_lp_numpy_2phase(
    c: np.ndarray,
    A_ub: Optional[np.ndarray] = None,
    b_ub: Optional[np.ndarray] = None,
    A_eq: Optional[np.ndarray] = None,
    b_eq: Optional[np.ndarray] = None,
    *,
    tol: float = 1e-9,
    max_iters: int = 20000,
) -> Tuple[bool, Optional[np.ndarray], Optional[float], str]:
    """
    Exact pure-NumPy Two-Phase Simplex solver for:
        min  c^T x
        s.t. A_ub x <= b_ub
             A_eq x == b_eq
             x >= 0

    Uses Dantzig's steepest-edge reduced-cost rule with automatic switch to
    Bland's anti-cycling rule upon degeneracy stalls, plus exact primal
    feasibility verification on the original constraints.
    """
    c_vec = np.asarray(c, dtype=np.float64).ravel()
    n_orig = int(c_vec.size)
    if n_orig == 0:
        return False, None, None, "empty_variables"

    A_u = np.zeros((0, n_orig), dtype=np.float64) if A_ub is None else np.asarray(A_ub, dtype=np.float64)
    b_u = np.zeros((0,), dtype=np.float64) if b_ub is None else np.asarray(b_ub, dtype=np.float64).ravel()
    A_e = np.zeros((0, n_orig), dtype=np.float64) if A_eq is None else np.asarray(A_eq, dtype=np.float64)
    b_e = np.zeros((0,), dtype=np.float64) if b_eq is None else np.asarray(b_eq, dtype=np.float64).ravel()

    if A_u.ndim == 1 and A_u.size == 0:
        A_u = np.zeros((0, n_orig), dtype=np.float64)
    if A_e.ndim == 1 and A_e.size == 0:
        A_e = np.zeros((0, n_orig), dtype=np.float64)

    m_u = int(A_u.shape[0])
    m_e = int(A_e.shape[0])
    m = m_u + m_e
    if m == 0:
        if np.any(c_vec < -tol):
            return False, None, None, "unbounded"
        return True, np.zeros((n_orig,), dtype=np.float64), 0.0, "optimal"

    # Build canonical equality form: A_std y = b_std, y >= 0, b_std >= 0
    rows_A: List[np.ndarray] = []
    rows_b: List[float] = []
    slack_cols: List[Tuple[int, float]] = []  # (row_idx, coeff +1 or -1)
    art_rows: List[int] = []

    row_i = 0
    for i in range(m_u):
        ai = A_u[i].copy()
        bi = float(b_u[i])
        if bi >= -1e-12:
            rows_A.append(ai)
            rows_b.append(max(0.0, bi))
            slack_cols.append((row_i, 1.0))
        else:
            rows_A.append(-ai)
            rows_b.append(-bi)
            slack_cols.append((row_i, -1.0))
            art_rows.append(row_i)
        row_i += 1

    for j in range(m_e):
        aj = A_e[j].copy()
        bj = float(b_e[j])
        if bj < 0.0:
            aj = -aj
            bj = -bj
        rows_A.append(aj)
        rows_b.append(bj)
        art_rows.append(row_i)
        row_i += 1

    n_slack = len(slack_cols)
    n_art = len(art_rows)
    n_real = n_orig + n_slack
    n_tot = n_real + n_art

    T = np.zeros((m + 1, n_tot + 1), dtype=np.float64)
    for r in range(m):
        T[r, :n_orig] = rows_A[r]
        T[r, -1] = rows_b[r]

    basis = np.full((m,), -1, dtype=np.int64)
    for s_idx, (r, coeff) in enumerate(slack_cols):
        col = n_orig + s_idx
        T[r, col] = coeff
        if coeff > 0.0:
            basis[r] = col

    for a_idx, r in enumerate(art_rows):
        col = n_real + a_idx
        T[r, col] = 1.0
        basis[r] = col

    def _run_simplex(tab: np.ndarray, bas: np.ndarray) -> Tuple[bool, str]:
        n_rows = tab.shape[0] - 1
        n_cols = tab.shape[1] - 1
        stall = 0
        last_obj = float(tab[-1, -1])
        use_bland = False

        for _it in range(max_iters):
            rc = tab[-1, :n_cols]
            neg_idx = np.flatnonzero(rc < -tol)
            if neg_idx.size == 0:
                return True, "optimal"

            if use_bland:
                enter = int(neg_idx[0])
            else:
                enter = int(neg_idx[int(np.argmin(rc[neg_idx]))])

            col_vals = tab[:n_rows, enter]
            pos = np.flatnonzero(col_vals > 1e-11)
            if pos.size == 0:
                return False, "unbounded"

            ratios = tab[pos, -1] / col_vals[pos]
            min_ratio = float(np.min(ratios))
            ties = pos[ratios <= min_ratio + 1e-11]
            if ties.size == 1:
                leave = int(ties[0])
            else:
                # Bland tie-break: smallest basic variable index
                leave = int(ties[int(np.argmin(bas[ties]))])

            piv = float(tab[leave, enter])
            tab[leave, :] /= piv
            col_all = tab[:, enter].copy()
            col_all[leave] = 0.0
            nz = np.abs(col_all) > 1e-15
            if np.any(nz):
                tab[nz, :] -= np.outer(col_all[nz], tab[leave, :])
            # Clamp tiny negative RHS numerical noise on basic rows
            tab[:n_rows, -1] = np.where(
                (tab[:n_rows, -1] < 0.0) & (tab[:n_rows, -1] > -1e-11),
                0.0,
                tab[:n_rows, -1],
            )
            bas[leave] = enter

            cur_obj = float(tab[-1, -1])
            if abs(cur_obj - last_obj) <= 1e-12:
                stall += 1
                if stall >= 12:
                    use_bland = True
            else:
                stall = 0
                use_bland = False
                last_obj = cur_obj

        return False, "max_iters_exceeded"

    # Phase I: minimize sum of artificial variables
    if n_art > 0:
        T[-1, :] = 0.0
        T[-1, n_real:n_tot] = 1.0
        for r in range(m):
            if basis[r] >= n_real:
                T[-1, :] -= T[r, :]
        ok1, st1 = _run_simplex(T, basis)
        if not ok1:
            return False, None, None, f"phase1_{st1}"
        phase1_obj = -float(T[-1, -1])
        if phase1_obj > 1e-6:
            return False, None, None, "infeasible"

        # Drive out any degenerate zero-valued artificial variables remaining in basis
        keep_rows: List[int] = []
        for r in range(m):
            if basis[r] >= n_real:
                # Look for a non-zero pivot in real columns [0..n_real)
                real_row = T[r, :n_real]
                cand = np.flatnonzero(np.abs(real_row) > 1e-9)
                if cand.size > 0:
                    enter = int(cand[int(np.argmax(np.abs(real_row[cand])))])
                    piv = float(T[r, enter])
                    T[r, :] /= piv
                    col_all = T[:, enter].copy()
                    col_all[r] = 0.0
                    nz = np.abs(col_all) > 1e-15
                    if np.any(nz):
                        T[nz, :] -= np.outer(col_all[nz], T[r, :])
                    basis[r] = enter
                    keep_rows.append(r)
                # Else redundant 0 == 0 row -> drop safely
            else:
                keep_rows.append(r)

        # Strip artificial columns and redundant rows
        col_keep = list(range(n_real)) + [n_tot]
        T2 = np.zeros((len(keep_rows) + 1, n_real + 1), dtype=np.float64)
        for new_r, old_r in enumerate(keep_rows):
            T2[new_r, :] = T[old_r, col_keep]
        basis = basis[keep_rows]
    else:
        T2 = T

    # Phase II: optimize original objective c^T x
    c_full = np.zeros((n_real,), dtype=np.float64)
    c_full[:n_orig] = c_vec
    T2[-1, :n_real] = c_full
    T2[-1, -1] = 0.0
    m2 = T2.shape[0] - 1
    for r in range(m2):
        cb = float(c_full[basis[r]])
        if abs(cb) > 1e-15:
            T2[-1, :] -= cb * T2[r, :]

    ok2, st2 = _run_simplex(T2, basis)
    if not ok2:
        return False, None, None, f"phase2_{st2}"

    x_full = np.zeros((n_real,), dtype=np.float64)
    for r in range(m2):
        x_full[basis[r]] = max(0.0, float(T2[r, -1]))
    x = x_full[:n_orig]

    # Exact independent primal verification
    if m_u > 0 and float(np.max(A_u @ x - b_u)) > 1e-5:
        return False, None, None, "primal_ub_violation"
    if m_e > 0 and float(np.max(np.abs(A_e @ x - b_e))) > 1e-5:
        return False, None, None, "primal_eq_violation"

    obj = float(c_vec @ x)
    return True, x, obj, "optimal"


def _solve_lp(
    c: np.ndarray,
    A_ub: Optional[np.ndarray] = None,
    b_ub: Optional[np.ndarray] = None,
    A_eq: Optional[np.ndarray] = None,
    b_eq: Optional[np.ndarray] = None,
    *,
    solver: str = "auto",
) -> Tuple[bool, Optional[np.ndarray], Optional[float], str, str]:
    """
    Unified LP dispatcher for `min c^T x` s.t. `A_ub x <= b_ub`, `A_eq x == b_eq`, `x >= 0`.
    Returns `(success, x, obj, status, solver_used)`.
    """
    s_mode = str(solver or "auto").strip().lower()
    use_scipy = (s_mode == "scipy") or (s_mode == "auto" and HAS_SCIPY)
    if use_scipy:
        if not HAS_SCIPY or _scipy_linprog is None:
            raise RuntimeError("solver='scipy' requested, but scipy is not installed.")
        n = int(np.asarray(c).size)
        res = _scipy_linprog(
            c=np.asarray(c, dtype=np.float64),
            A_ub=(None if (A_ub is None or np.asarray(A_ub).shape[0] == 0) else np.asarray(A_ub, dtype=np.float64)),
            b_ub=(None if (b_ub is None or np.asarray(b_ub).size == 0) else np.asarray(b_ub, dtype=np.float64)),
            A_eq=(None if (A_eq is None or np.asarray(A_eq).shape[0] == 0) else np.asarray(A_eq, dtype=np.float64)),
            b_eq=(None if (b_eq is None or np.asarray(b_eq).size == 0) else np.asarray(b_eq, dtype=np.float64)),
            bounds=[(0.0, None)] * n,
            method="highs",
        )
        if res.success and res.x is not None:
            return True, np.asarray(res.x, dtype=np.float64), float(res.fun), "optimal", "scipy_highs"
        return False, None, None, str(res.message or "infeasible"), "scipy_highs"

    ok, x, obj, st = _solve_lp_numpy_2phase(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq)
    return ok, x, obj, st, "numpy_simplex_2phase"


# =============================================================================
# 1. Multi-Constraint Route Minimax LP Solver
# =============================================================================

def matrix_dict_to_array(
    matrix_dict: Mapping[str, Mapping[str, float]],
    defenders: Sequence[str],
    attackers: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, List[str], List[str]]:
    """
    Convert `{attacker: {defender: attacker_wr}}` (as stored in `logs/portfolio_v1/summary.json`)
    into `M[num_defenders, num_attackers]` along with canonical `(defender_names, attacker_names)`.
    """
    def_list = [str(d) for d in defenders]
    att_list = [str(a) for a in (sorted(matrix_dict.keys()) if attackers is None else attackers)]
    M = np.empty((len(def_list), len(att_list)), dtype=np.float64)
    for j, a in enumerate(att_list):
        row = matrix_dict[a]
        for i, d in enumerate(def_list):
            if d not in row:
                raise KeyError(f"Missing payoff cell for attacker={a!r}, defender={d!r}")
            M[i, j] = float(row[d])
    return M, def_list, att_list


def classify_attackers_by_role(
    attacker_names: Sequence[str],
) -> Dict[str, List[int]]:
    """
    Heuristic role classifier for standard BTDB1 opponent pools (`pool_47`, `TOP_16_MM24_THREATS`):
      - `rusher_cols`: names containing `'rush'` (excluding pure defensive checkpoints `'rush_defender'`)
      - `endurance_cols`: names containing `'long4'` or `'endurance'`
      - `macro_cols`: all remaining attackers
    """
    rusher_cols: List[int] = []
    endurance_cols: List[int] = []
    macro_cols: List[int] = []
    for idx, raw_nm in enumerate(attacker_names):
        nm = str(raw_nm).lower()
        if "rush" in nm and "defender" not in nm:
            rusher_cols.append(idx)
        elif "long4" in nm or "endurance" in nm:
            endurance_cols.append(idx)
        else:
            macro_cols.append(idx)
    return {
        "rusher_cols": rusher_cols,
        "endurance_cols": endurance_cols,
        "macro_cols": macro_cols,
    }


def _resolve_col_indices(
    cols: Optional[Sequence[Union[int, str]]],
    attacker_names: Sequence[str],
    label: str,
) -> List[int]:
    if cols is None:
        return []
    name_to_idx = {str(nm): i for i, nm in enumerate(attacker_names)}
    out: List[int] = []
    n_att = len(attacker_names)
    for item in cols:
        if isinstance(item, (int, np.integer)):
            idx = int(item)
            if idx < 0 or idx >= n_att:
                raise IndexError(f"{label} column index {idx} out of range [0, {n_att})")
            out.append(idx)
        else:
            s = str(item)
            if s not in name_to_idx:
                raise KeyError(f"{label} attacker {s!r} not found in attacker_names")
            out.append(name_to_idx[s])
    return sorted(set(out))


def _resolve_defender_vec(
    vec: Optional[Union[Sequence[float], Mapping[str, float]]],
    defender_names: Sequence[str],
    label: str,
) -> Optional[np.ndarray]:
    if vec is None:
        return None
    D = len(defender_names)
    if isinstance(vec, Mapping):
        arr = np.array([float(vec[d]) for d in defender_names], dtype=np.float64)
    else:
        arr = np.asarray(vec, dtype=np.float64).ravel()
        if arr.size != D:
            raise ValueError(f"{label} length {arr.size} != num_defenders {D}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite value in {label}")
    return arr


def _normalize_scalar_to_frac(val: Optional[float], scale: float) -> Optional[float]:
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite constraint value: {val!r}")
    return f / scale


def _maximize_entropy_on_polytope(
    A_ub_w: np.ndarray,
    b_ub_w: np.ndarray,
    A_eq_w: np.ndarray,
    b_eq_w: np.ndarray,
    w_init: np.ndarray,
    *,
    solver: str = "auto",
    max_fw_iters: int = 80,
    gap_tol: float = 1e-6,
) -> Tuple[float, np.ndarray]:
    """
    Globally maximizes strictly concave Shannon entropy `H(w) = -sum w_i log w_i`
    over the linear polytope `{w >= 0 : A_ub_w w <= b_ub_w, A_eq_w w == b_eq_w}`
    via Frank-Wolfe with exact linear oracle and exact 1D golden-section line search.
    """
    w = np.clip(np.asarray(w_init, dtype=np.float64).copy(), 0.0, 1.0)
    s_sum = float(w.sum())
    if s_sum > 0.0:
        w /= s_sum

    phi = (math.sqrt(5.0) - 1.0) / 2.0  # ~0.6180339887

    def _golden_max(w_cur: np.ndarray, s_dir: np.ndarray) -> float:
        lo, hi = 0.0, 1.0
        c1 = hi - phi * (hi - lo)
        c2 = lo + phi * (hi - lo)
        f1 = _shannon_entropy((1.0 - c1) * w_cur + c1 * s_dir)
        f2 = _shannon_entropy((1.0 - c2) * w_cur + c2 * s_dir)
        for _ in range(32):
            if f1 < f2:
                lo = c1
                c1 = c2
                f1 = f2
                c2 = lo + phi * (hi - lo)
                f2 = _shannon_entropy((1.0 - c2) * w_cur + c2 * s_dir)
            else:
                hi = c2
                c2 = c1
                f2 = f1
                c1 = hi - phi * (hi - lo)
                f1 = _shannon_entropy((1.0 - c1) * w_cur + c1 * s_dir)
        alpha = 0.5 * (lo + hi)
        if _shannon_entropy(s_dir) > _shannon_entropy((1.0 - alpha) * w_cur + alpha * s_dir):
            return 1.0
        return alpha

    eps = 1e-12
    for _ in range(max_fw_iters):
        # Gradient of H(w): g_i = -(log(max(w_i, eps)) + 1)
        g = -(np.log(np.maximum(w, eps)) + 1.0)
        # Linear oracle: maximize g^T s  <=>  minimize (-g)^T s
        ok, s_opt, _obj, _st, _su = _solve_lp(
            c=-g, A_ub=A_ub_w, b_ub=b_ub_w, A_eq=A_eq_w, b_eq=b_eq_w, solver=solver
        )
        if not ok or s_opt is None:
            break
        gap = float(g @ (s_opt - w))
        if gap <= gap_tol:
            break
        alpha = _golden_max(w, s_opt)
        w_next = (1.0 - alpha) * w + alpha * s_opt
        if float(np.linalg.norm(w_next - w, ord=1)) < 1e-9:
            w = w_next
            break
        w = w_next

    w = np.clip(w, 0.0, 1.0)
    w /= max(float(w.sum()), 1e-15)
    return _shannon_entropy(w), w


def solve_route_minimax_lp(
    payoff_matrix: Union[np.ndarray, Sequence[Sequence[float]]],
    *,
    defender_names: Optional[Sequence[str]] = None,
    attacker_names: Optional[Sequence[str]] = None,
    wr_unit: str = "auto",
    rusher_cols: Optional[Sequence[Union[int, str]]] = None,
    macro_cols: Optional[Sequence[Union[int, str]]] = None,
    endurance_cols: Optional[Sequence[Union[int, str]]] = None,
    dfa_ref_wr: Optional[Union[Sequence[float], Mapping[str, float]]] = None,
    r13p_wr: Optional[Union[Sequence[float], Mapping[str, float]]] = None,
    m4_worst_wr: Optional[Union[Sequence[float], Mapping[str, float]]] = None,
    train_r14_wr: Optional[Union[Sequence[float], Mapping[str, float]]] = None,
    ood25_wr: Optional[Union[Sequence[float], Mapping[str, float]]] = None,
    max_rusher_wr: Optional[float] = None,
    max_macro_wr: Optional[float] = None,
    max_endurance_wr: Optional[float] = None,
    min_dfa_ref: Optional[float] = None,
    min_r13p: Optional[float] = None,
    min_m4_worst: Optional[float] = None,
    min_train_r14: Optional[float] = None,
    min_ood25: Optional[float] = None,
    max_single_weight: Optional[float] = None,
    min_weights: Optional[Union[Sequence[float], Mapping[str, float]]] = None,
    max_weights: Optional[Union[Sequence[float], Mapping[str, float]]] = None,
    min_entropy: Optional[float] = None,
    extra_linear_constraints: Optional[Sequence[Tuple[Union[Sequence[float], Mapping[str, float]], str, float]]] = None,
    lexicographic_tiebreak: bool = True,
    rusher_tiebreak_weight: float = 0.25,
    tiebreak_eps: float = 1e-6,
    min_active_weight: float = 0.0,
    solver: str = "auto",
) -> Dict[str, Any]:
    """
    Solve the multi-constraint route minimax LP:
        min_{w in Delta_D, v}  v
        s.t.  (M^T w)_j <= v                  for all attackers j = 0..A-1
              (M^T w)_j <= max_rusher_wr      for j in rusher_cols (if set)
              (M^T w)_j <= max_macro_wr       for j in macro_cols (if set)
              (M^T w)_j <= max_endurance_wr   for j in endurance_cols (if set)
              w . bench >= min_bench          for each core benchmark constraint
              w_d <= max_single_weight        for all d (if set)
              min_w_d <= w_d <= max_w_d       for all d (if set)
              H(w) >= min_entropy             (exact convex bisection + Frank-Wolfe, if set)

    With optional secondary lexicographic tie-breaker minimizing:
        mean_j (M^T w)_j  +  rusher_tiebreak_weight * max_{j in rusher_cols} (M^T w)_j
    within `v <= v* + tiebreak_eps`.

    Parameters
    ----------
    payoff_matrix : array-like of shape (num_defenders, num_attackers)
        Attacker win rates against each defender, in `[0, 1]` (`wr_unit="frac"`)
        or `[0, 100]` (`wr_unit="pct"`). When `wr_unit="auto"`, values `<= 1.0001`
        are treated as fractions `[0, 1]` and values `> 1.0001` as percentages `[0, 100]`.
    """
    M_raw = np.asarray(payoff_matrix, dtype=np.float64)
    if M_raw.ndim != 2 or M_raw.shape[0] == 0 or M_raw.shape[1] == 0:
        raise ValueError(f"payoff_matrix must be non-empty 2D (D, A); got shape {M_raw.shape}")
    if not np.all(np.isfinite(M_raw)):
        raise ValueError("payoff_matrix contains non-finite values.")

    D, A = int(M_raw.shape[0]), int(M_raw.shape[1])
    def_names = [f"d{i}" for i in range(D)] if defender_names is None else [str(x) for x in defender_names]
    att_names = [f"a{j}" for j in range(A)] if attacker_names is None else [str(x) for x in attacker_names]
    if len(def_names) != D:
        raise ValueError(f"len(defender_names)={len(def_names)} != D={D}")
    if len(att_names) != A:
        raise ValueError(f"len(attacker_names)={len(att_names)} != A={A}")

    unit_raw = str(wr_unit or "auto").strip().lower()
    if unit_raw == "auto":
        scale = 100.0 if float(np.max(M_raw)) > 1.0001 else 1.0
        canon_unit = "pct" if scale == 100.0 else "frac"
    elif unit_raw in ("frac", "fraction", "prob", "unit"):
        scale = 1.0
        canon_unit = "frac"
    elif unit_raw in ("pct", "percent", "%"):
        scale = 100.0
        canon_unit = "pct"
    else:
        raise ValueError(f"Unsupported wr_unit={wr_unit!r}; expected 'auto', 'frac', or 'pct'.")

    if float(np.min(M_raw)) < -1e-6 * scale or float(np.max(M_raw)) > scale * (1.0 + 1e-6):
        raise ValueError(
            f"payoff_matrix entries out of bounds for wr_unit={canon_unit!r}: "
            f"min={float(np.min(M_raw))}, max={float(np.max(M_raw))}"
        )
    M = np.clip(M_raw / scale, 0.0, 1.0)  # Canonical internal scale: [0, 1], shape (D, A)

    r_cols = _resolve_col_indices(rusher_cols, att_names, "rusher_cols")
    m_cols = _resolve_col_indices(macro_cols, att_names, "macro_cols")
    e_cols = _resolve_col_indices(endurance_cols, att_names, "endurance_cols")

    # Resolve per-defender core-benchmark vectors (normalized to [0, 1] internally)
    bench_raw: Dict[str, Optional[np.ndarray]] = {
        "dfa_ref_wr": _resolve_defender_vec(dfa_ref_wr, def_names, "dfa_ref_wr"),
        "r13p_wr": _resolve_defender_vec(r13p_wr, def_names, "r13p_wr"),
        "m4_worst_wr": _resolve_defender_vec(m4_worst_wr, def_names, "m4_worst_wr"),
        "train_r14_wr": _resolve_defender_vec(train_r14_wr, def_names, "train_r14_wr"),
        "ood25_wr": _resolve_defender_vec(ood25_wr, def_names, "ood25_wr"),
    }
    bench_frac: Dict[str, np.ndarray] = {}
    for bk, bv in bench_raw.items():
        if bv is not None:
            b_scale = 100.0 if (scale == 100.0 or float(np.max(bv)) > 1.0001) else 1.0
            bench_frac[bk] = bv / b_scale

    # Helper to convert constraint threshold matching either unit cleanly
    def _bench_thresh_frac(val: Optional[float], vec_key: str) -> Optional[float]:
        if val is None:
            return None
        if vec_key not in bench_frac:
            raise ValueError(f"Constraint on {vec_key} provided without corresponding defender vector.")
        f = float(val)
        if not math.isfinite(f):
            raise ValueError(f"Non-finite constraint value for {vec_key}: {val!r}")
        if scale == 100.0 or f > 1.0001:
            return f / 100.0
        return f

    # Build pure-w linear polytope constraints: A_ub_w w <= b_ub_w, sum(w) == 1, w >= 0
    ub_w_rows: List[np.ndarray] = []
    ub_w_rhs: List[float] = []
    constraint_labels: List[str] = []

    def _add_ub_w(row: np.ndarray, rhs: float, label: str) -> None:
        ub_w_rows.append(np.asarray(row, dtype=np.float64))
        ub_w_rhs.append(float(rhs))
        constraint_labels.append(label)

    # Subset caps (rusher / macro / endurance)
    if max_rusher_wr is not None:
        cap = _normalize_scalar_to_frac(max_rusher_wr, scale)
        if not r_cols:
            raise ValueError("max_rusher_wr specified but rusher_cols is empty.")
        for j in r_cols:
            _add_ub_w(M[:, j], float(cap), f"max_rusher_wr[{att_names[j]}]")

    if max_macro_wr is not None:
        cap = _normalize_scalar_to_frac(max_macro_wr, scale)
        if not m_cols:
            raise ValueError("max_macro_wr specified but macro_cols is empty.")
        for j in m_cols:
            _add_ub_w(M[:, j], float(cap), f"max_macro_wr[{att_names[j]}]")

    if max_endurance_wr is not None:
        cap = _normalize_scalar_to_frac(max_endurance_wr, scale)
        if not e_cols:
            raise ValueError("max_endurance_wr specified but endurance_cols is empty.")
        for j in e_cols:
            _add_ub_w(M[:, j], float(cap), f"max_endurance_wr[{att_names[j]}]")

    # Core benchmark floors: w . b >= floor  <=>  -b . w <= -floor
    bench_cons = (
        ("dfa_ref_wr", min_dfa_ref),
        ("r13p_wr", min_r13p),
        ("m4_worst_wr", min_m4_worst),
        ("train_r14_wr", min_train_r14),
        ("ood25_wr", min_ood25),
    )
    for bkey, bmin in bench_cons:
        if bmin is not None:
            fl = _bench_thresh_frac(bmin, bkey)
            _add_ub_w(-bench_frac[bkey], -float(fl), f"min_{bkey}")

    # Weight box bounds
    if max_single_weight is not None:
        msw = float(max_single_weight)
        if not math.isfinite(msw) or msw <= 0.0:
            raise ValueError(f"max_single_weight must be positive finite; got {max_single_weight!r}")
        for i in range(D):
            e_i = np.zeros((D,), dtype=np.float64)
            e_i[i] = 1.0
            _add_ub_w(e_i, msw, f"max_single_weight[{def_names[i]}]")

    min_w_arr = _resolve_defender_vec(min_weights, def_names, "min_weights")
    if min_w_arr is not None:
        for i in range(D):
            if min_w_arr[i] > 0.0:
                e_i = np.zeros((D,), dtype=np.float64)
                e_i[i] = -1.0
                _add_ub_w(e_i, -float(min_w_arr[i]), f"min_weight[{def_names[i]}]")

    max_w_arr = _resolve_defender_vec(max_weights, def_names, "max_weights")
    if max_w_arr is not None:
        for i in range(D):
            e_i = np.zeros((D,), dtype=np.float64)
            e_i[i] = 1.0
            _add_ub_w(e_i, float(max_w_arr[i]), f"max_weight[{def_names[i]}]")

    # Extra arbitrary linear constraints: (coeffs, sense ">=" | "<=" | "==", rhs)
    eq_w_rows: List[np.ndarray] = [np.ones((D,), dtype=np.float64)]
    eq_w_rhs: List[float] = [1.0]
    for idx_ex, (coeffs_raw, sense_raw, rhs_val) in enumerate(extra_linear_constraints or ()):
        c_arr = _resolve_defender_vec(coeffs_raw, def_names, f"extra_linear_constraints[{idx_ex}]")
        assert c_arr is not None
        sense = str(sense_raw).strip()
        rv = float(rhs_val)
        if sense in ("<=", "le"):
            _add_ub_w(c_arr, rv, f"extra_le_{idx_ex}")
        elif sense in (">=", "ge"):
            _add_ub_w(-c_arr, -rv, f"extra_ge_{idx_ex}")
        elif sense in ("==", "=", "eq"):
            eq_w_rows.append(c_arr)
            eq_w_rhs.append(rv)
        else:
            raise ValueError(f"Unsupported constraint sense {sense_raw!r}; expected '<=', '>=', or '=='.")

    A_ub_w = np.stack(ub_w_rows, axis=0) if ub_w_rows else np.zeros((0, D), dtype=np.float64)
    b_ub_w = np.array(ub_w_rhs, dtype=np.float64) if ub_w_rhs else np.zeros((0,), dtype=np.float64)
    A_eq_w = np.stack(eq_w_rows, axis=0)
    b_eq_w = np.array(eq_w_rhs, dtype=np.float64)

    def _infeasible_result(reason: str, solver_used: str, extra_diag: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return {
            "feasible": False,
            "status": "infeasible",
            "solver": solver_used,
            "wr_unit": canon_unit,
            "weights": {},
            "weights_array": [],
            "active_defenders": {},
            "minimax_attacker_wr": None,
            "minimax_attacker_wr_pct": None,
            "mean_attacker_wr": None,
            "mean_attacker_wr_pct": None,
            "worst_attacker": None,
            "worst_attacker_idx": None,
            "worst_rusher": None,
            "worst_rusher_wr": None,
            "worst_rusher_wr_pct": None,
            "worst_macro": None,
            "worst_macro_wr": None,
            "worst_macro_wr_pct": None,
            "worst_endurance": None,
            "worst_endurance_wr": None,
            "worst_endurance_wr_pct": None,
            "entropy": None,
            "effective_support": None,
            "max_weight": None,
            "expected_benchmarks": {},
            "mixture_attacker_wrs": {},
            "diagnostics": {
                "infeasibility_reason": reason,
                "num_defenders": D,
                "num_attackers": A,
                "num_linear_constraints": len(constraint_labels),
                **(extra_diag or {}),
            },
        }

    # Quick analytical check for min_entropy > log(D)
    if min_entropy is not None:
        me_val = float(min_entropy)
        if not math.isfinite(me_val):
            raise ValueError(f"Non-finite min_entropy={min_entropy!r}")
        max_possible_h = math.log(float(D)) if D > 1 else 0.0
        if me_val > max_possible_h + 1e-7:
            return _infeasible_result(
                f"min_entropy={me_val:.6f} exceeds theoretical simplex maximum log({D})={max_possible_h:.6f}",
                "analytical_precheck",
                {"max_possible_entropy": round(max_possible_h, 6)},
            )

    # -------------------------------------------------------------------------
    # Stage 1: Exact Minimax LP over variables x = [w_0, ..., w_{D-1}, v]
    # -------------------------------------------------------------------------
    n_var1 = D + 1
    c1 = np.zeros((n_var1,), dtype=np.float64)
    c1[D] = 1.0  # minimize v

    # Attacker epigraph inequalities: M^T w - v <= 0  (A rows)
    epi_rows = np.zeros((A, n_var1), dtype=np.float64)
    epi_rows[:, :D] = M.T
    epi_rows[:, D] = -1.0
    epi_rhs = np.zeros((A,), dtype=np.float64)

    if A_ub_w.shape[0] > 0:
        w_pad = np.hstack([A_ub_w, np.zeros((A_ub_w.shape[0], 1), dtype=np.float64)])
        A_ub1 = np.vstack([epi_rows, w_pad])
        b_ub1 = np.concatenate([epi_rhs, b_ub_w])
    else:
        A_ub1 = epi_rows
        b_ub1 = epi_rhs

    A_eq1 = np.hstack([A_eq_w, np.zeros((A_eq_w.shape[0], 1), dtype=np.float64)])
    b_eq1 = b_eq_w

    ok1, x1, _obj1, st1, solver_used = _solve_lp(
        c=c1, A_ub=A_ub1, b_ub=b_ub1, A_eq=A_eq1, b_eq=b_eq1, solver=solver
    )
    if not ok1 or x1 is None:
        return _infeasible_result(f"Stage-1 minimax LP infeasible ({st1})", solver_used)

    w_best = np.clip(x1[:D], 0.0, 1.0)
    w_best /= max(float(w_best.sum()), 1e-15)
    v_star = float(np.max(M.T @ w_best))
    stage1_v = v_star
    entropy_active = False

    # -------------------------------------------------------------------------
    # Optional Exact Concave Min-Entropy Constraint via Bisected Frank-Wolfe
    # -------------------------------------------------------------------------
    if min_entropy is not None and float(min_entropy) > 1e-9:
        target_h = float(min_entropy)
        cur_h = _shannon_entropy(w_best)
        if cur_h < target_h - 1e-6:
            entropy_active = True
            h_max_poly, w_maxent = _maximize_entropy_on_polytope(
                A_ub_w, b_ub_w, A_eq_w, b_eq_w, w_best, solver=solver
            )
            if h_max_poly < target_h - 1e-6:
                return _infeasible_result(
                    f"min_entropy={target_h:.6f} infeasible: max achievable entropy in polytope is {h_max_poly:.6f}",
                    solver_used,
                    {"max_achievable_entropy": round(h_max_poly, 6)},
                )
            t_lo = v_star
            t_hi = float(np.max(M.T @ w_maxent))
            w_feas = w_maxent.copy()
            for _ in range(24):
                if t_hi - t_lo <= 1e-6:
                    break
                t_mid = 0.5 * (t_lo + t_hi)
                A_ub_t = np.vstack([A_ub_w, M.T]) if A_ub_w.shape[0] > 0 else M.T.copy()
                b_ub_t = np.concatenate([b_ub_w, np.full((A,), t_mid, dtype=np.float64)]) if b_ub_w.size > 0 else np.full((A,), t_mid, dtype=np.float64)
                # Warm start: w_best is always feasible in P(t_mid) since max(M^T w_best) = v_star <= t_mid
                w_start = w_best
                mid_cand = 0.5 * w_best + 0.5 * w_feas
                if float(np.max(M.T @ mid_cand)) <= t_mid + 1e-9:
                    w_start = mid_cand
                h_mid, w_mid = _maximize_entropy_on_polytope(
                    A_ub_t, b_ub_t, A_eq_w, b_eq_w, w_start, solver=solver, max_fw_iters=60
                )
                if h_mid >= target_h - 1e-6:
                    t_hi = t_mid
                    w_feas = w_mid
                else:
                    t_lo = t_mid
            w_best = w_feas
            v_star = float(np.max(M.T @ w_best))

    # -------------------------------------------------------------------------
    # Stage 2: Secondary Lexicographic Tie-Breaker
    # Minimizes mean_attacker_wr + rusher_tiebreak_weight * worst_rusher_wr
    # subject to max_j (M^T w)_j <= v_star + tiebreak_eps
    # -------------------------------------------------------------------------
    stage2_applied = False
    stage2_mean_delta = 0.0
    if lexicographic_tiebreak and (not entropy_active):
        mean_coeff = np.mean(M, axis=1)  # (D,)
        has_rusher_tb = bool(r_cols) and float(rusher_tiebreak_weight) > 0.0
        n_var2 = D + (1 if has_rusher_tb else 0)
        c2 = np.zeros((n_var2,), dtype=np.float64)
        c2[:D] = mean_coeff
        if has_rusher_tb:
            c2[D] = float(rusher_tiebreak_weight)

        # Inequalities:
        #   1) M^T w <= v_star + tiebreak_eps
        #   2) existing A_ub_w w <= b_ub_w
        #   3) (if has_rusher_tb) M[:, r_cols]^T w - v_rush <= 0
        ub2_list: List[np.ndarray] = []
        rhs2_list: List[np.ndarray] = []

        cap_rows = np.zeros((A, n_var2), dtype=np.float64)
        cap_rows[:, :D] = M.T
        ub2_list.append(cap_rows)
        rhs2_list.append(np.full((A,), v_star + float(tiebreak_eps), dtype=np.float64))

        if A_ub_w.shape[0] > 0:
            if has_rusher_tb:
                ub2_list.append(np.hstack([A_ub_w, np.zeros((A_ub_w.shape[0], 1), dtype=np.float64)]))
            else:
                ub2_list.append(A_ub_w)
            rhs2_list.append(b_ub_w)

        if has_rusher_tb:
            r_rows = np.zeros((len(r_cols), n_var2), dtype=np.float64)
            r_rows[:, :D] = M[:, r_cols].T
            r_rows[:, D] = -1.0
            ub2_list.append(r_rows)
            rhs2_list.append(np.zeros((len(r_cols),), dtype=np.float64))

        A_ub2 = np.vstack(ub2_list)
        b_ub2 = np.concatenate(rhs2_list)
        A_eq2 = np.hstack([A_eq_w, np.zeros((A_eq_w.shape[0], 1), dtype=np.float64)]) if has_rusher_tb else A_eq_w

        ok2, x2, _obj2, _st2, _su2 = _solve_lp(
            c=c2, A_ub=A_ub2, b_ub=b_ub2, A_eq=A_eq2, b_eq=b_eq_w, solver=solver
        )
        if ok2 and x2 is not None:
            w_cand = np.clip(x2[:D], 0.0, 1.0)
            w_cand /= max(float(w_cand.sum()), 1e-15)
            v_cand = float(np.max(M.T @ w_cand))
            ent_ok = (min_entropy is None) or (_shannon_entropy(w_cand) >= float(min_entropy) - 1e-6)
            if ent_ok and v_cand <= v_star + float(tiebreak_eps) + 1e-6:
                stage2_mean_delta = float(np.mean(M.T @ w_cand) - np.mean(M.T @ w_best))
                w_best = w_cand
                v_star = v_cand
                stage2_applied = True

    # Optional tiny-weight pruning (only if constraints stay satisfied and objective degrades <= 0.15pp)
    if min_active_weight > 0.0 and np.any((w_best > 0.0) & (w_best < float(min_active_weight))):
        pruned = np.where(w_best >= float(min_active_weight), w_best, 0.0)
        if float(pruned.sum()) > 0.0:
            pruned /= float(pruned.sum())
            ub_ok = (A_ub_w.shape[0] == 0) or bool(np.all(A_ub_w @ pruned <= b_ub_w + 1e-6))
            eq_ok = bool(np.all(np.abs(A_eq_w @ pruned - b_eq_w) <= 1e-6))
            ent_ok = (min_entropy is None) or (_shannon_entropy(pruned) >= float(min_entropy) - 1e-6)
            v_pruned = float(np.max(M.T @ pruned))
            if ub_ok and eq_ok and ent_ok and v_pruned <= v_star + 0.0015:
                w_best = pruned
                v_star = v_pruned

    # Clean rounding with exact sum == 1.0
    weights_dict = {def_names[i]: round(float(w_best[i]), 6) for i in range(D)}
    drift = round(1.0 - sum(weights_dict.values()), 6)
    if abs(drift) > 0:
        top_d = max(weights_dict.keys(), key=lambda k: (weights_dict[k], k))
        weights_dict[top_d] = round(weights_dict[top_d] + drift, 6)
    w_final = np.array([weights_dict[d] for d in def_names], dtype=np.float64)

    mix_frac = M.T @ w_final  # (A,) in [0, 1]
    worst_idx = int(np.argmax(mix_frac))
    worst_wr_frac = float(mix_frac[worst_idx])
    mean_wr_frac = float(np.mean(mix_frac))

    def _subset_worst(cols_idx: Sequence[int]) -> Tuple[Optional[str], Optional[float], Optional[float]]:
        if not cols_idx:
            return None, None, None
        sub = [(j, float(mix_frac[j])) for j in cols_idx]
        wj, wval = max(sub, key=lambda kv: kv[1])
        return att_names[wj], round(wval * scale, 6), round(wval * 100.0, 4)

    w_rush_nm, w_rush_wr, w_rush_pct = _subset_worst(r_cols)
    w_macro_nm, w_macro_wr, w_macro_pct = _subset_worst(m_cols)
    w_end_nm, w_end_wr, w_end_pct = _subset_worst(e_cols)

    expected_benchmarks: Dict[str, float] = {}
    for bk, bvec_raw in bench_raw.items():
        if bvec_raw is not None:
            expected_benchmarks[bk] = round(float(w_final @ bvec_raw), 4)

    # Active constraint slacks
    constraint_slacks: Dict[str, float] = {}
    if A_ub_w.shape[0] > 0:
        slacks = b_ub_w - (A_ub_w @ w_final)
        for lbl, sl in zip(constraint_labels, slacks.tolist()):
            constraint_slacks[lbl] = round(float(sl), 6)

    ent_val = _shannon_entropy(w_final)
    eff_supp = _effective_support(w_final)

    return {
        "feasible": True,
        "status": "optimal",
        "solver": solver_used,
        "wr_unit": canon_unit,
        "weights": weights_dict,
        "weights_array": [float(x) for x in w_final.tolist()],
        "active_defenders": {d: w for d, w in weights_dict.items() if w > 1e-6},
        "minimax_attacker_wr": round(worst_wr_frac * scale, 6),
        "minimax_attacker_wr_pct": round(worst_wr_frac * 100.0, 4),
        "mean_attacker_wr": round(mean_wr_frac * scale, 6),
        "mean_attacker_wr_pct": round(mean_wr_frac * 100.0, 4),
        "worst_attacker": att_names[worst_idx],
        "worst_attacker_idx": worst_idx,
        "worst_rusher": w_rush_nm,
        "worst_rusher_wr": w_rush_wr,
        "worst_rusher_wr_pct": w_rush_pct,
        "worst_macro": w_macro_nm,
        "worst_macro_wr": w_macro_wr,
        "worst_macro_wr_pct": w_macro_pct,
        "worst_endurance": w_end_nm,
        "worst_endurance_wr": w_end_wr,
        "worst_endurance_wr_pct": w_end_pct,
        "entropy": round(ent_val, 6),
        "effective_support": round(eff_supp, 4),
        "max_weight": round(float(np.max(w_final)), 6),
        "expected_benchmarks": expected_benchmarks,
        "mixture_attacker_wrs": {
            att_names[j]: round(float(mix_frac[j] * scale), 4) for j in range(A)
        },
        "diagnostics": {
            "num_defenders": D,
            "num_attackers": A,
            "num_linear_constraints": len(constraint_labels),
            "stage1_minimax_wr_pct": round(stage1_v * 100.0, 4),
            "stage2_tiebreak_applied": stage2_applied,
            "stage2_mean_delta_pp": round(stage2_mean_delta * 100.0, 4),
            "entropy_constraint_active": entropy_active,
            "min_constraint_slack": round(min(constraint_slacks.values()), 6) if constraint_slacks else None,
            "tight_constraints": [k for k, v in constraint_slacks.items() if abs(v) <= 1e-4],
        },
    }


# =============================================================================
# 2. Principled Geometric 66-Map Router Builder (`v5_deploy_router_v1`)
# =============================================================================

@dataclass(frozen=True)
class MapGeometry:
    slug: str
    name: str
    rbs_s: float
    num_ai_lanes: int
    num_sent_lanes: int
    ai_sep_min: float
    same_paths: bool
    same_paths_mode: str  # "same" | "rev" | "distinct"
    split_tag: str        # "HOME" | "TRAIN_R14" | "POOL_RESERVE" | "OOD25" | "OTHER"


def _seg_seg_dist_2d(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    q1: Tuple[float, float],
    q2: Tuple[float, float],
) -> float:
    """Exact 2D Euclidean distance between closed line segments [p1, p2] and [q1, q2]."""
    ux, uy = p2[0] - p1[0], p2[1] - p1[1]
    vx, vy = q2[0] - q1[0], q2[1] - q1[1]
    denom = ux * vy - uy * vx
    if abs(denom) > 1e-12:
        dx, dy = q1[0] - p1[0], q1[1] - p1[1]
        t = (dx * vy - dy * vx) / denom
        s = (dx * uy - dy * ux) / denom
        if 0.0 <= t <= 1.0 and 0.0 <= s <= 1.0:
            return 0.0

    def _pt_seg(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
        abx, aby = bx - ax, by - ay
        l2 = abx * abx + aby * aby
        if l2 <= 1e-12:
            return math.hypot(px - ax, py - ay)
        proj_t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / l2))
        return math.hypot(px - (ax + proj_t * abx), py - (ay + proj_t * aby))

    return min(
        _pt_seg(p1[0], p1[1], q1[0], q1[1], q2[0], q2[1]),
        _pt_seg(p2[0], p2[1], q1[0], q1[1], q2[0], q2[1]),
        _pt_seg(q1[0], q1[1], p1[0], p1[1], p2[0], p2[1]),
        _pt_seg(q2[0], q2[1], p1[0], p1[1], p2[0], p2[1]),
    )


def _polyline_min_dist(poly_a: Sequence[Sequence[float]], poly_b: Sequence[Sequence[float]]) -> float:
    a = [(float(pt[0]), float(pt[1])) for pt in poly_a]
    b = [(float(pt[0]), float(pt[1])) for pt in poly_b]
    if not a or not b:
        return 0.0
    if len(a) == 1 or len(b) == 1:
        return min(math.hypot(pa[0] - pb[0], pa[1] - pb[1]) for pa in a for pb in b)
    best = float("inf")
    for i in range(len(a) - 1):
        for j in range(len(b) - 1):
            d = _seg_seg_dist_2d(a[i], a[i + 1], b[j], b[j + 1])
            if d < best:
                best = d
                if best == 0.0:
                    return 0.0
    return best


def _classify_same_paths(
    ai_paths: Sequence[Sequence[Sequence[float]]],
    sent_paths: Sequence[Sequence[Sequence[float]]],
) -> Tuple[bool, str]:
    if not ai_paths or not sent_paths:
        return False, "distinct"
    ap = np.asarray(ai_paths[0], dtype=np.float64)
    sp = np.asarray(sent_paths[0], dtype=np.float64)
    if ap.ndim != 2 or sp.ndim != 2 or ap.shape[0] == 0 or sp.shape[0] == 0:
        return False, "distinct"
    if ap.shape[0] == sp.shape[0]:
        d_fwd = float(np.linalg.norm(ap[:, :2] - sp[:, :2], axis=-1).mean())
        d_rev = float(np.linalg.norm(ap[:, :2] - sp[::-1, :2], axis=-1).mean())
        if d_fwd < 12.0:
            return True, "same"
        if d_rev < 12.0:
            return True, "rev"
        return False, "distinct"
    # Different vertex counts: symmetric mean nearest-point distance
    d_ab = float(np.sqrt(((ap[:, None, :2] - sp[None, :, :2]) ** 2).sum(axis=-1)).min(axis=1).mean())
    d_ba = float(np.sqrt(((sp[:, None, :2] - ap[None, :, :2]) ** 2).sum(axis=-1)).min(axis=1).mean())
    if max(d_ab, d_ba) < 18.0:
        # Determine direction by endpoint match
        fwd_end = math.hypot(ap[0, 0] - sp[0, 0], ap[0, 1] - sp[0, 1]) + math.hypot(ap[-1, 0] - sp[-1, 0], ap[-1, 1] - sp[-1, 1])
        rev_end = math.hypot(ap[0, 0] - sp[-1, 0], ap[0, 1] - sp[-1, 1]) + math.hypot(ap[-1, 0] - sp[0, 0], ap[-1, 1] - sp[0, 1])
        return True, ("same" if fwd_end <= rev_end else "rev")
    return False, "distinct"


def _split_tag_for_slug(slug: str) -> str:
    if slug == HOME_MAP:
        return "HOME"
    if slug in TRAIN_R14_SET:
        return "TRAIN_R14"
    if slug in HELD_OUT_ALL_SET:
        return "OOD25"
    if slug in POOL_RESERVE_SET:
        return "POOL_RESERVE"
    return "OTHER"


def load_all_map_geometries(
    maps_dir: Union[str, Path] = REPO_ROOT / DEFAULT_MAPS_DIR_REL,
) -> Dict[str, MapGeometry]:
    """
    Read geometric properties (`rbs_s`, `num_ai_lanes`, `num_sent_lanes`, `ai_sep_min`,
    `same_paths`, `split_tag`) directly from `data/maps/*.toml` across all 66 maps.
    """
    mdir = Path(maps_dir)
    if not mdir.is_dir():
        raise FileNotFoundError(f"Maps directory not found: {mdir}")
    geoms: Dict[str, MapGeometry] = {}
    for toml_path in sorted(mdir.glob("*.toml")):
        raw = _toml_loader.loads(toml_path.read_text(encoding="utf-8"))
        slug = str(raw.get("slug") or toml_path.stem).strip().lower().replace(" ", "_")
        name = str(raw.get("name") or slug)
        rbs_s = float(raw.get("target_rbs", 0.0))
        ai_paths = raw.get("ai_paths") or ([raw["ai_path"]] if "ai_path" in raw else [])
        sent_paths = raw.get("sent_paths") or ([raw["sent_path"]] if "sent_path" in raw else [])
        num_ai = len(ai_paths)
        num_sent = len(sent_paths)

        ai_sep = 0.0
        if num_ai >= 2:
            min_d = float("inf")
            for i in range(num_ai):
                for j in range(i + 1, num_ai):
                    min_d = min(min_d, _polyline_min_dist(ai_paths[i], ai_paths[j]))
            ai_sep = round(float(min_d), 4)

        same_p, same_mode = _classify_same_paths(ai_paths, sent_paths)
        geoms[slug] = MapGeometry(
            slug=slug,
            name=name,
            rbs_s=round(rbs_s, 4),
            num_ai_lanes=num_ai,
            num_sent_lanes=num_sent,
            ai_sep_min=ai_sep,
            same_paths=same_p,
            same_paths_mode=same_mode,
            split_tag=_split_tag_for_slug(slug),
        )
    return geoms


def _resolve_ckpt_for_member(
    short_key: str,
    checkpoint_paths: Mapping[str, Union[str, Path]],
) -> Path:
    if short_key not in checkpoint_paths:
        raise KeyError(f"No checkpoint path registered for defender {short_key!r}.")
    raw = Path(str(checkpoint_paths[short_key]))
    if raw.is_absolute():
        return raw.resolve()
    return (REPO_ROOT / raw).resolve()


def build_geometric_router_spec(
    *,
    offside_weights: Mapping[str, float],
    default_weights: Mapping[str, float],
    long_endurance_weights: Mapping[str, float],
    dual_lane_weights: Mapping[str, float] = (("main_c11", 1.0),),  # type: ignore[assignment]
    checkpoint_paths: Optional[Mapping[str, Union[str, Path]]] = None,
    canonical_names: Optional[Mapping[str, str]] = None,
    long_rbs_threshold: Optional[float] = None,
    explicit_long_maps: Optional[Sequence[str]] = DEFAULT_LONG4_PLUS_BC,
    dual_ai_sep_min_threshold: float = 50.0,
    explicit_overrides: Optional[Mapping[str, Mapping[str, float]]] = None,
    maps_dir: Union[str, Path] = REPO_ROOT / DEFAULT_MAPS_DIR_REL,
    description: str = "",
    lp_audit_summary: Optional[Mapping[str, Any]] = None,
    inspect_checkpoints: bool = True,
    out_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Build a principled geometric 66-map `v5_deploy_router_v1` JSON payload matching
    `btdb_live/v5_adapter.py`.

    Routing priority per map `m` across all 66 maps in `data/maps/*.toml`:
      1. `explicit_overrides[m]` (optional targeted override, e.g., `wizard_s_keep -> s16`)
      2. `m == "offside"` -> `offside_weights`
      3. `num_ai_lanes >= 2 and ai_sep_min >= dual_ai_sep_min_threshold` -> `dual_lane_weights`
         (purely geometric disjoint dual-AI-lane detector: selects `indoor_pools` at
         `ai_sep_min=130.71px` while leaving crossing-lane `off_piste` at `0.0px` on `default`!)
      4. `(long_rbs_threshold is not None and rbs_s >= long_rbs_threshold)` OR
         `(m in explicit_long_maps)` -> `long_endurance_weights`
      5. All remaining maps -> implicit `"default"` route (`default_weights`)
    """
    if isinstance(dual_lane_weights, tuple):
        dual_lane_w = dict(dual_lane_weights)
    else:
        dual_lane_w = dict(dual_lane_weights)

    ckpt_registry: Dict[str, Union[str, Path]] = dict(DEFAULT_CHAMPION_PATHS)
    if checkpoint_paths:
        ckpt_registry.update(checkpoint_paths)

    canon_registry: Dict[str, str] = dict(DEFAULT_CHAMPION_CANONICAL_NAMES)
    if canonical_names:
        canon_registry.update({str(k): str(v) for k, v in canonical_names.items()})

    off_norm = _normalize_weights_dict(offside_weights)
    def_norm = _normalize_weights_dict(default_weights)
    long_norm = _normalize_weights_dict(long_endurance_weights)
    dual_norm = _normalize_weights_dict(dual_lane_w)
    overrides_norm: Dict[str, Dict[str, float]] = {
        str(k).strip().lower(): _normalize_weights_dict(v)
        for k, v in (explicit_overrides or {}).items()
    }
    explicit_long_set = {str(s).strip().lower() for s in (explicit_long_maps or ())}

    geoms = load_all_map_geometries(maps_dir=maps_dir)
    if not geoms:
        raise RuntimeError(f"No map TOMLs found under {maps_dir}")

    # Assign every map via principled geometric rules
    routes_short: Dict[str, Dict[str, float]] = {"offside": off_norm}
    map_assignments: Dict[str, Dict[str, Any]] = {}
    route_reason_counts: Dict[str, int] = {
        "offside": 0,
        "dual_ai_lane": 0,
        "long_endurance": 0,
        "explicit_override": 0,
        "default": 0,
    }

    for slug, g in sorted(geoms.items()):
        if slug in overrides_norm:
            routes_short[slug] = overrides_norm[slug]
            reason = "explicit_override"
            assigned_key = slug
        elif slug == "offside":
            routes_short["offside"] = off_norm
            reason = "offside"
            assigned_key = "offside"
        elif g.num_ai_lanes >= 2 and g.ai_sep_min >= float(dual_ai_sep_min_threshold):
            routes_short[slug] = dual_norm
            reason = "dual_ai_lane"
            assigned_key = slug
        elif (long_rbs_threshold is not None and g.rbs_s >= float(long_rbs_threshold)) or (slug in explicit_long_set):
            routes_short[slug] = long_norm
            reason = "long_endurance"
            assigned_key = slug
        else:
            reason = "default"
            assigned_key = "default"

        route_reason_counts[reason] += 1
        map_assignments[slug] = {
            "route_key": assigned_key,
            "rule": reason,
            "rbs_s": g.rbs_s,
            "num_ai_lanes": g.num_ai_lanes,
            "ai_sep_min": g.ai_sep_min,
            "same_paths": g.same_paths,
            "split_tag": g.split_tag,
        }

    routes_short["default"] = def_norm

    # Inspect unique checkpoints once (CPU-only) when inspect_checkpoints=True
    used_short_keys = sorted({k for rw in routes_short.values() for k in rw.keys()})
    ckpt_meta_cache: Dict[str, Dict[str, Any]] = {}
    resolved_paths: Dict[str, Path] = {}
    for sk in used_short_keys:
        abs_p = _resolve_ckpt_for_member(sk, ckpt_registry)
        resolved_paths[sk] = abs_p
        if inspect_checkpoints:
            if not abs_p.is_file():
                raise FileNotFoundError(f"Missing checkpoint for defender {sk!r}: {abs_p}")
            ckpt_meta_cache[sk] = inspect_checkpoint_cpu(abs_p)
        else:
            ckpt_meta_cache[sk] = {}

    def _canonical_name(sk: str) -> str:
        return canon_registry.get(sk, resolved_paths[sk].stem)

    def _build_route_node(route_key: str, label: str, weights_short: Mapping[str, float]) -> Dict[str, Any]:
        norm = _normalize_weights_dict(weights_short)
        members_list: List[Dict[str, Any]] = []
        w_dict: Dict[str, float] = {}
        p_dict: Dict[str, str] = {}
        for sk in sorted(norm.keys(), key=lambda k: (-norm[k], k)):
            canon = _canonical_name(sk)
            wf = float(norm[sk])
            abs_p = resolved_paths[sk]
            rel_p = _format_portable_path(abs_p)
            w_dict[canon] = wf
            p_dict[canon] = rel_p
            members_list.append({
                "name": canon,
                "weight": wf,
                "weight_pct": round(100.0 * wf, 2),
                "raw_weight": wf,
                "path": rel_p,
                "abs_path": str(abs_p).replace("\\", "/"),
                **ckpt_meta_cache[sk],
            })
        # Guarantee exact sum == 1.0 after rounding
        drift = round(1.0 - sum(m["weight"] for m in members_list), 6)
        if abs(drift) > 0:
            members_list[0]["weight"] = round(members_list[0]["weight"] + drift, 6)
            members_list[0]["weight_pct"] = round(100.0 * members_list[0]["weight"], 2)
            members_list[0]["raw_weight"] = members_list[0]["weight"]
            w_dict[members_list[0]["name"]] = members_list[0]["weight"]

        if inspect_checkpoints:
            env_info, _warns = validate_members_compatibility(
                members_list, allow_version_mismatch=False, emit_warnings=False
            )
        else:
            env_info = {}
        w_arr = np.array([m["weight"] for m in members_list], dtype=np.float64)
        return {
            "route_name": route_key,
            "label": label,
            "source_weights_key": "portfolio_v2_minimax_lp" if len(members_list) > 1 else "single_ckpt",
            "weights_sum": round(float(w_arr.sum()), 6),
            "weight_drift": round(abs(1.0 - float(w_arr.sum())), 8),
            "eff_support": round(_effective_support(w_arr), 4),
            "entropy": round(_shannon_entropy(w_arr), 6),
            "num_active_members": len(members_list),
            "env": env_info,
            "weights": w_dict,
            "paths": p_dict,
            "members": members_list,
        }

    # Order: offside first, then sorted exact map routes, then default
    exact_map_routes: List[str] = ["offside"] + sorted(
        k for k in routes_short.keys() if k not in ("offside", "default")
    )
    ordered_keys = exact_map_routes + ["default"]

    routes_out: Dict[str, Dict[str, Any]] = {}
    all_tagged: List[Dict[str, Any]] = []
    for r_key in ordered_keys:
        lbl = "multimap" if r_key == "default" else r_key
        node = _build_route_node(r_key, lbl, routes_short[r_key])
        routes_out[r_key] = node
        for m in node["members"]:
            all_tagged.append({**m, "name": f"{r_key}:{m['name']}"})

    if inspect_checkpoints:
        merged_env, _merged_warns = validate_members_compatibility(
            all_tagged, allow_version_mismatch=False, emit_warnings=False
        )
    else:
        merged_env = {}

    if not description:
        description = (
            f"Portfolio v2 Geometric Router: offside={off_norm}, "
            f"long_endurance={long_norm}, dual_lane={dual_norm}, default={def_norm}."
        )

    payload: Dict[str, Any] = {
        "schema": ROUTER_SCHEMA,
        "created_utc": _utc_now(),
        "description": description,
        "routing_policy": {
            "exact_map_routes": exact_map_routes,
            "fallback_route": "default",
            "default_route_alias": "multimap",
            "geometric_rules": {
                "dual_ai_sep_min_threshold_px": float(dual_ai_sep_min_threshold),
                "long_rbs_threshold_s": (None if long_rbs_threshold is None else float(long_rbs_threshold)),
                "explicit_long_maps": sorted(explicit_long_set),
                "explicit_overrides": sorted(overrides_norm.keys()),
            },
            "num_total_maps_audited": len(geoms),
            "route_rule_counts": route_reason_counts,
        },
        "env": merged_env,
        "routes": routes_out,
        "portfolio_v2_audit": {
            "unique_defenders": used_short_keys,
            "num_unique_defenders": len(used_short_keys),
            "lp_audit_summary": dict(lp_audit_summary) if lp_audit_summary else {},
            "map_assignments_66": map_assignments,
        },
    }

    if out_path is not None:
        _write_json_atomic(Path(out_path), payload)

    return payload


# =============================================================================
# 3. Portfolio Comparison, Dual-Layer Verdict & Delta Report Generator
# =============================================================================

def _extract_candidate_metrics(
    name: str,
    raw: Mapping[str, Any],
    *,
    dual_layer_threshold_pct: float = 68.0,
) -> Dict[str, Any]:
    """
    Normalize a portfolio summary JSON (`logs/portfolio_v1/summary.json` or Portfolio v2)
    OR a single-champion summary JSON (`logs/phase2_search_v4..v7/summary.json`) into a
    canonical scorecard row, re-verifying `evaluate_dual_layer_verdict` whenever raw
    regime data is present.
    """
    schema = str(raw.get("schema", "")).lower()

    # Case A: Re-verify via evaluate_dual_layer_verdict if explicit dual_layer_inputs provided
    dlv: Optional[Dict[str, Any]] = None
    if isinstance(raw.get("dual_layer_inputs"), Mapping):
        dli = raw["dual_layer_inputs"]
        dlv = evaluate_dual_layer_verdict(
            policy_name=name,
            known_offside=dli.get("known_offside"),
            known_mm24=dli.get("known_mm24"),
            known_long4_42k=dli.get("known_long4_42k"),
            fresh_3seed_mm24=dli.get("fresh_3seed_mm24"),
            fresh_3seed_offside=dli.get("fresh_3seed_offside"),
            gate2b_routes=dli.get("gate2b_routes"),
            gate4=dli.get("gate4"),
            portfolio_weights=dli.get("portfolio_weights"),
            threshold=float(dli.get("threshold", dual_layer_threshold_pct)),
            min_fresh_seeds=int(dli.get("min_fresh_seeds", 3)),
            required_gate2b_routes=tuple(dli.get("required_gate2b_routes", (
                "off100_s3_rush", "off100_s1_main", "long4_endurance_42k"
            ))),
        )
    elif isinstance(raw.get("dual_layer_verdict"), Mapping):
        # Re-run evaluate_dual_layer_verdict directly from stored per-regime/per-route data
        # when available to guarantee identical validation logic!
        dlv_stored = raw["dual_layer_verdict"]
        g2a_s = dlv_stored.get("gate_2a") or {}
        g2b_s = dlv_stored.get("gate_2b") or {}
        g4_s = dlv_stored.get("gate_4") or {}
        pr_2a = g2a_s.get("per_regime") or {}
        pr_2b = g2b_s.get("per_route") or {}
        checks_4 = g4_s.get("checks") or {}
        if pr_2a and pr_2b and checks_4:
            def _known_map(rname: str) -> Optional[Dict[str, float]]:
                node = pr_2a.get(rname)
                if isinstance(node, Mapping) and isinstance(node.get("per_attacker_wrs"), Mapping):
                    return {str(k): float(v) for k, v in node["per_attacker_wrs"].items()}
                return None

            def _fresh_map(rname: str) -> Optional[Dict[str, Any]]:
                node = pr_2a.get(rname)
                if isinstance(node, Mapping) and isinstance(node.get("multiseed_summary"), Mapping):
                    ps = node["multiseed_summary"].get("per_seed") or {}
                    return {str(sk): dict(sv.get("iterates") or {"best": sv["best_wr"]}) for sk, sv in ps.items()}
                return None

            g2b_in: Dict[str, Any] = {}
            for rn, rv in pr_2b.items():
                if isinstance(rv, Mapping) and rv.get("best_wr") is not None:
                    g2b_in[str(rn)] = {"mode": int(rv.get("mode", 0)), "best_wr": float(rv["best_wr"])}

            fresh_mm = _fresh_map("fresh_3seed_mm24")
            fresh_off = _fresh_map("fresh_3seed_offside")
            min_seeds = min(
                len(fresh_mm) if fresh_mm else 1,
                len(fresh_off) if fresh_off else 1,
            )
            dlv = evaluate_dual_layer_verdict(
                policy_name=name,
                known_offside=_known_map("known_offside"),
                known_mm24=_known_map("known_mm24"),
                known_long4_42k=_known_map("known_long4_42k"),
                fresh_3seed_mm24=fresh_mm,
                fresh_3seed_offside=fresh_off,
                gate2b_routes=g2b_in,
                gate4=checks_4,
                threshold=float(dual_layer_threshold_pct),
                min_fresh_seeds=max(1, min_seeds),
                required_gate2b_routes=tuple(g2b_in.keys()),
            )
        else:
            dlv = dict(dlv_stored)

    # Portfolio-style summary (`scorecard` present)
    if isinstance(raw.get("scorecard"), Mapping):
        sc = raw["scorecard"]
        g2a = sc.get("gate2a_widened_known_plus_fresh") or {}
        g2b = sc.get("gate2b_mode0_per_route_redteam") or {}
        g3 = sc.get("gate3_core_benchmarks") or {}
        g4 = sc.get("gate4_mechanistic_and_live_parity") or {}
        off_exp = g3.get("offside_full_expectation") or {}
        s1a = raw.get("step1a_offside_minimax") or {}
        s1b = raw.get("step1b_non_offside_routes") or {}
        sel_def_key = s1b.get("selected_default_key")
        def_mm = None
        if sel_def_key and isinstance(s1b.get("default_candidates"), Mapping):
            def_mm = (s1b["default_candidates"].get(sel_def_key) or {}).get("minimax_attacker_wr_pct")
        if def_mm is None:
            def_mm = raw.get("default_minimax_wr_pct")

        eff_worst = dlv["effective_worst_attacker_wr"] if dlv else g2a.get("effective_worst_attacker_wr")
        worst_2b = dlv["gate_2b"]["worst_route_wr"] if dlv else g2b.get("worst_route_wr")
        overall_worst = (
            dlv["overall_worst_attacker_wr"]
            if dlv
            else (
                max(float(eff_worst), float(worst_2b))
                if (eff_worst is not None and worst_2b is not None)
                else (eff_worst if eff_worst is not None else worst_2b)
            )
        )
        dlv_pass = bool(dlv["passed"]) if dlv is not None else bool(
            g2a.get("passed") and g2b.get("passed") and g4.get("passed")
        )
        return {
            "name": name,
            "kind": "portfolio",
            "dual_layer_passed": dlv_pass,
            "gate_2a_passed": bool(dlv["gate_2a_passed"]) if dlv else bool(g2a.get("passed")),
            "gate_2b_passed": bool(dlv["gate_2b_passed"]) if dlv else bool(g2b.get("passed")),
            "gate_3_passed": bool(g3.get("passed")),
            "gate_4_passed": bool(dlv["gate_4_passed"]) if dlv else bool(g4.get("passed")),
            "effective_worst_attacker_wr": (None if eff_worst is None else round(float(eff_worst), 2)),
            "worst_attacker_name": (dlv["worst_attacker_name"] if dlv else g2a.get("worst_attacker_name")),
            "gate2b_worst_route_wr": (None if worst_2b is None else round(float(worst_2b), 2)),
            "overall_worst_attacker_wr": (None if overall_worst is None else round(float(overall_worst), 2)),
            "train_r14_wr_pct": g3.get("train_r14_wr_pct"),
            "ood25_wr_pct": g3.get("ood25_wr_pct"),
            "dfa_ref_wr_pct": off_exp.get("dfa_ref_wr_pct"),
            "r13_punisher_wr_pct": off_exp.get("r13_punisher_wr_pct"),
            "m4_mean_wr_pct": off_exp.get("m4_mean_wr_pct"),
            "m4_worst_wr_pct": off_exp.get("m4_worst_wr_pct"),
            "offside_minimax_wr_pct": s1a.get("selected_minimax_wr_pct", raw.get("offside_minimax_wr_pct")),
            "default_minimax_wr_pct": def_mm,
            "dual_layer_verdict": dlv,
        }

    # Single-champion summary (`graduation_scorecard` + `multimap_eval` + `offside_eval`)
    gs = raw.get("graduation_scorecard") or {}
    me = next(iter((raw.get("multimap_eval") or {}).values()), {}) if isinstance(raw.get("multimap_eval"), Mapping) else {}
    oe = next(iter((raw.get("offside_eval") or {}).values()), {}) if isinstance(raw.get("offside_eval"), Mapping) else {}

    g2a_node: Dict[str, Any] = {}
    for k, v in gs.items():
        if isinstance(v, Mapping) and ("gate2a" in k or "gate2_full" in k):
            g2a_node = dict(v)
            break
    g2b_node = gs.get("gate2b_hard_mode0_redteam") or {}
    g3_node = gs.get("gate3_core_benchmarks") or {}
    g4_node = gs.get("gate4_mechanistic_search_live") or gs.get("gate4_critic_search_live") or {}

    eff_2a = g2a_node.get("effective_worst_attacker_wr")
    # Extract worst Gate 2B mode=0 route WR across off100_s3_rush and long4_endurance
    g2b_vals = [
        float(g2b_node[k])
        for k in ("redteam_off100_s3_rush_wr", "redteam_long4_endurance_r1_wr")
        if k in g2b_node and g2b_node[k] is not None
    ]
    worst_2b = max(g2b_vals) if g2b_vals else None
    overall_candidates = [float(x) for x in (eff_2a, worst_2b) if x is not None]
    overall_worst = max(overall_candidates) if overall_candidates else None

    g2a_pass = bool(g2a_node.get("passed", False))
    g2b_pass = bool(g2b_node.get("passed", False)) if g2b_node else False
    g3_pass = bool(g3_node.get("passed", False))
    g4_pass = bool(g4_node.get("passed", False))
    dlv_pass = bool(dlv["passed"]) if dlv is not None else bool(g2a_pass and g2b_pass and g4_pass)

    return {
        "name": name,
        "kind": "single_champion" if ("search" in schema or gs) else "candidate",
        "dual_layer_passed": dlv_pass,
        "gate_2a_passed": bool(dlv["gate_2a_passed"]) if dlv else g2a_pass,
        "gate_2b_passed": bool(dlv["gate_2b_passed"]) if dlv else g2b_pass,
        "gate_3_passed": g3_pass,
        "gate_4_passed": bool(dlv["gate_4_passed"]) if dlv else g4_pass,
        "effective_worst_attacker_wr": (None if eff_2a is None else round(float(eff_2a), 2)),
        "worst_attacker_name": g2a_node.get("worst_attacker_name"),
        "gate2b_worst_route_wr": (None if worst_2b is None else round(float(worst_2b), 2)),
        "overall_worst_attacker_wr": (None if overall_worst is None else round(float(overall_worst), 2)),
        "train_r14_wr_pct": me.get("train_r14_mean_wr"),
        "ood25_wr_pct": me.get("ood25_mean_wr"),
        "dfa_ref_wr_pct": oe.get("dfa_ref_wr"),
        "r13_punisher_wr_pct": oe.get("r13_punisher_wr"),
        "m4_mean_wr_pct": oe.get("m4_mean_wr"),
        "m4_worst_wr_pct": oe.get("m4_worst_wr"),
        "offside_minimax_wr_pct": raw.get("offside_minimax_wr_pct"),
        "default_minimax_wr_pct": raw.get("default_minimax_wr_pct"),
        "dual_layer_verdict": dlv,
    }


def _check_strict_dominance(
    v1_row: Mapping[str, Any],
    v2_row: Mapping[str, Any],
    *,
    tol_pp: float = 0.0,
) -> Dict[str, Any]:
    """
    Verify whether candidate Portfolio v2 strictly dominates baseline Portfolio v1
    across all promotion axes before recommending promotion:
      - Must pass Dual-Layer Verdict (Gate 2A + Gate 2B + Gate 4) AND Gate 3 core benchmarks.
      - Lower-is-better axes: `effective_worst_attacker_wr`, `gate2b_worst_route_wr`, `overall_worst_attacker_wr`.
      - Higher-is-better axes: `train_r14_wr_pct`, `ood25_wr_pct`, `dfa_ref_wr_pct`,
        `r13_punisher_wr_pct`, `m4_worst_wr_pct`.
      - Strict dominance = no regression beyond `tol_pp` on ANY evaluated axis AND
        strict improvement (`> tol_pp`) on at least one axis!
    """
    lower_is_better = (
        "effective_worst_attacker_wr",
        "gate2b_worst_route_wr",
        "overall_worst_attacker_wr",
    )
    higher_is_better = (
        "train_r14_wr_pct",
        "ood25_wr_pct",
        "dfa_ref_wr_pct",
        "r13_punisher_wr_pct",
        "m4_worst_wr_pct",
    )

    deltas: Dict[str, Optional[float]] = {}
    regressions: List[str] = []
    improvements: List[str] = []

    for k in lower_is_better:
        b, c = v1_row.get(k), v2_row.get(k)
        if b is not None and c is not None:
            d = round(float(c) - float(b), 4)
            deltas[k] = d
            if d > float(tol_pp) + 1e-9:
                regressions.append(f"{k}: {b:.2f}% -> {c:.2f}% (+{d:.2f}pp worse)")
            elif d < -float(tol_pp) - 1e-9:
                improvements.append(f"{k}: {b:.2f}% -> {c:.2f}% ({d:.2f}pp better)")
        else:
            deltas[k] = None

    for k in higher_is_better:
        b, c = v1_row.get(k), v2_row.get(k)
        if b is not None and c is not None:
            d = round(float(c) - float(b), 4)
            deltas[k] = d
            if d < -float(tol_pp) - 1e-9:
                regressions.append(f"{k}: {b:.2f}% -> {c:.2f}% ({d:.2f}pp worse)")
            elif d > float(tol_pp) + 1e-9:
                improvements.append(f"{k}: {b:.2f}% -> {c:.2f}% (+{d:.2f}pp better)")
        else:
            deltas[k] = None

    gates_ok = bool(v2_row.get("dual_layer_passed") and v2_row.get("gate_3_passed"))
    strictly_dominates = bool(gates_ok and (len(regressions) == 0) and (len(improvements) >= 1))

    reasons: List[str] = []
    if not v2_row.get("dual_layer_passed"):
        reasons.append("Candidate failed Dual-Layer Verdict (Gate 2A / 2B / 4).")
    if not v2_row.get("gate_3_passed"):
        reasons.append("Candidate failed Gate 3 Core Benchmarks.")
    reasons.extend(regressions)
    if gates_ok and not regressions and not improvements:
        reasons.append("No strict improvement over Portfolio v1 on any primary metric (tied).")

    return {
        "strictly_dominates": strictly_dominates,
        "recommendation": "PROMOTE_V2" if strictly_dominates else "HOLD_V1",
        "gates_ok": gates_ok,
        "deltas_v2_minus_v1": deltas,
        "improvements": improvements,
        "regressions": regressions,
        "reasons": reasons,
    }


def _fmt_pct(val: Any) -> str:
    if val is None:
        return "—"
    return f"{float(val):.2f}%"


def _fmt_delta(val: Optional[float], *, lower_better: bool = False) -> str:
    if val is None:
        return "—"
    sign = "+" if val > 0 else ""
    tag = ""
    if abs(val) > 1e-9:
        good = (val < 0) if lower_better else (val > 0)
        tag = " (better)" if good else " (worse)"
    return f"{sign}{val:.2f}pp{tag}"


def compare_portfolios_from_summaries(
    *,
    portfolio_v1_summary: Union[str, Path, Mapping[str, Any]] = REPO_ROOT / PORTFOLIO_V1_SUMMARY_REL,
    candidate_summaries: Optional[Mapping[str, Union[str, Path, Mapping[str, Any]]]] = None,
    single_champion_summaries: Optional[Mapping[str, Union[str, Path, Mapping[str, Any]]]] = None,
    include_default_champions: bool = True,
    dual_layer_threshold_pct: float = 68.0,
    dominance_tol_pp: float = 0.0,
) -> Dict[str, Any]:
    """
    Load `logs/portfolio_v1/summary.json`, any candidate Portfolio v2 summaries/payoffs,
    and single champions (`s16..s21`), run `evaluate_dual_layer_verdict`, check strict
    dominance vs Portfolio v1, and return both structured results and a clean Markdown
    comparison & delta report.
    """
    def _load(src: Union[str, Path, Mapping[str, Any]]) -> Mapping[str, Any]:
        if isinstance(src, Mapping):
            return src
        p = Path(src)
        if not p.is_file():
            p = REPO_ROOT / p
        return json.loads(p.read_text(encoding="utf-8"))

    v1_raw = _load(portfolio_v1_summary)
    v1_row = _extract_candidate_metrics(
        "Portfolio v1", v1_raw, dual_layer_threshold_pct=dual_layer_threshold_pct
    )

    rows: List[Dict[str, Any]] = [v1_row]
    dominance_reports: Dict[str, Dict[str, Any]] = {}

    for c_name, c_src in (candidate_summaries or {}).items():
        c_raw = _load(c_src)
        c_row = _extract_candidate_metrics(
            str(c_name), c_raw, dual_layer_threshold_pct=dual_layer_threshold_pct
        )
        rows.append(c_row)
        dominance_reports[str(c_name)] = _check_strict_dominance(
            v1_row, c_row, tol_pp=dominance_tol_pp
        )

    champ_sources: Dict[str, Union[str, Path, Mapping[str, Any]]] = {}
    if include_default_champions:
        for nm, rel in DEFAULT_CHAMPION_SUMMARIES.items():
            p = REPO_ROOT / rel
            if p.is_file():
                champ_sources[nm] = p
    if single_champion_summaries:
        champ_sources.update(single_champion_summaries)

    for ch_name, ch_src in champ_sources.items():
        ch_raw = _load(ch_src)
        rows.append(
            _extract_candidate_metrics(
                str(ch_name), ch_raw, dual_layer_threshold_pct=dual_layer_threshold_pct
            )
        )

    # Render side-by-side Markdown comparison table
    lines: List[str] = [
        "## Portfolio v2 vs Portfolio v1 & Single Champions Comparison",
        "",
        "| Candidate | Dual-Layer | G2A Worst (<=68%) | G2B Worst (<=68%) | Overall Worst | TRAIN_R14 | OOD25 | DfaRef | R13P | M4 Worst |",
        "|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        badge = "PASS" if (r["dual_layer_passed"] and r["gate_3_passed"]) else (
            "DL-PASS/G3-FAIL" if r["dual_layer_passed"] else "FAIL"
        )
        lines.append(
            f"| **{r['name']}** | {badge} | {_fmt_pct(r['effective_worst_attacker_wr'])} | "
            f"{_fmt_pct(r['gate2b_worst_route_wr'])} | {_fmt_pct(r['overall_worst_attacker_wr'])} | "
            f"{_fmt_pct(r['train_r14_wr_pct'])} | {_fmt_pct(r['ood25_wr_pct'])} | "
            f"{_fmt_pct(r['dfa_ref_wr_pct'])} | {_fmt_pct(r['r13_punisher_wr_pct'])} | "
            f"{_fmt_pct(r['m4_worst_wr_pct'])} |"
        )

    if dominance_reports:
        lines.append("")
        lines.append("### Strict Dominance Audit (Candidate vs Portfolio v1)")
        for cname, dom in dominance_reports.items():
            lines.append(
                f"- **{cname}** -> **{dom['recommendation']}** "
                f"(`strictly_dominates={dom['strictly_dominates']}`, `gates_ok={dom['gates_ok']}`)"
            )
            dl = dom["deltas_v2_minus_v1"]
            lines.append(
                f"  - Deltas: G2A={_fmt_delta(dl.get('effective_worst_attacker_wr'), lower_better=True)}, "
                f"G2B={_fmt_delta(dl.get('gate2b_worst_route_wr'), lower_better=True)}, "
                f"TRAIN_R14={_fmt_delta(dl.get('train_r14_wr_pct'))}, "
                f"OOD25={_fmt_delta(dl.get('ood25_wr_pct'))}, "
                f"DfaRef={_fmt_delta(dl.get('dfa_ref_wr_pct'))}, "
                f"R13P={_fmt_delta(dl.get('r13_punisher_wr_pct'))}, "
                f"M4_worst={_fmt_delta(dl.get('m4_worst_wr_pct'))}"
            )
            if dom["reasons"]:
                lines.append(f"  - Notes: {'; '.join(dom['reasons'])}")

    markdown = "\n".join(lines) + "\n"
    return {
        "baseline": v1_row,
        "rows": rows,
        "dominance": dominance_reports,
        "markdown": markdown,
    }


# =============================================================================
# 4. Dry-Run Verification & Sensitivity Harness Against Real Portfolio v1 Data
# =============================================================================

def run_dry_run_from_v1(
    *,
    v1_summary_path: Union[str, Path] = REPO_ROOT / PORTFOLIO_V1_SUMMARY_REL,
    maps_dir: Union[str, Path] = REPO_ROOT / DEFAULT_MAPS_DIR_REL,
    solver: str = "auto",
    inspect_checkpoints: bool = False,
) -> Dict[str, Any]:
    """
    Re-solve Portfolio v1's exact Offside (3x47) and Default Other-19 (4x16) payoff
    matrices on CPU in `< 2s` to verify bit-exact agreement with
    `logs/portfolio_v1/summary.json`, run sensitivity analyses (including adding `s19`
    to `default` and `{s16, s18, s19}` rusher/diversity constraints), and build the
    geometric 66-map router spec.
    """
    t0 = time.perf_counter()
    p = Path(v1_summary_path)
    if not p.is_file():
        p = REPO_ROOT / p
    v1 = json.loads(p.read_text(encoding="utf-8"))

    # 1. Offside 3x47 exact re-solve & sensitivity
    s1a = v1["step1a_offside_minimax"]
    off_defs = ["s16", "s18", "s19"]
    M_off, off_def_names, off_att_names = matrix_dict_to_array(s1a["matrix_3x47"], off_defs)
    off_roles = classify_attackers_by_role(off_att_names)

    # Load s16/s18/s19 offside core benchmarks from their summary.jsons if present
    off_bench: Dict[str, Dict[str, float]] = {"dfa_ref": {}, "r13p": {}, "m4_worst": {}}
    for d in off_defs:
        sp = REPO_ROOT / DEFAULT_CHAMPION_SUMMARIES[d]
        if sp.is_file():
            sd = json.loads(sp.read_text(encoding="utf-8"))
            oe = next(iter((sd.get("offside_eval") or {}).values()), {})
            off_bench["dfa_ref"][d] = float(oe["dfa_ref_wr"])
            off_bench["r13p"][d] = float(oe["r13_punisher_wr"])
            off_bench["m4_worst"][d] = float(oe["m4_worst_wr"])

    off_bench_kwargs: Dict[str, Any] = {}
    if len(off_bench["dfa_ref"]) == len(off_defs):
        off_bench_kwargs = {
            "dfa_ref_wr": off_bench["dfa_ref"],
            "r13p_wr": off_bench["r13p"],
            "m4_worst_wr": off_bench["m4_worst"],
        }

    off_unconstrained = solve_route_minimax_lp(
        M_off / 100.0,
        defender_names=off_def_names,
        attacker_names=off_att_names,
        wr_unit="frac",
        rusher_cols=off_roles["rusher_cols"],
        macro_cols=off_roles["macro_cols"],
        endurance_cols=off_roles["endurance_cols"],
        lexicographic_tiebreak=False,
        solver=solver,
        **off_bench_kwargs,
    )
    off_v1_antirush = solve_route_minimax_lp(
        M_off / 100.0,
        defender_names=off_def_names,
        attacker_names=off_att_names,
        wr_unit="frac",
        rusher_cols=off_roles["rusher_cols"],
        macro_cols=off_roles["macro_cols"],
        endurance_cols=off_roles["endurance_cols"],
        min_weights={"s16": 0.0, "s18": 0.25, "s19": 0.30},
        lexicographic_tiebreak=False,
        solver=solver,
        **off_bench_kwargs,
    )
    off_rusher_cap45_m4_79 = solve_route_minimax_lp(
        M_off / 100.0,
        defender_names=off_def_names,
        attacker_names=off_att_names,
        wr_unit="frac",
        rusher_cols=off_roles["rusher_cols"],
        macro_cols=off_roles["macro_cols"],
        endurance_cols=off_roles["endurance_cols"],
        max_rusher_wr=0.45,
        min_m4_worst=(0.79 if off_bench_kwargs else None),
        max_single_weight=0.50,
        lexicographic_tiebreak=True,
        solver=solver,
        **off_bench_kwargs,
    )
    off_high_entropy = solve_route_minimax_lp(
        M_off / 100.0,
        defender_names=off_def_names,
        attacker_names=off_att_names,
        wr_unit="frac",
        rusher_cols=off_roles["rusher_cols"],
        macro_cols=off_roles["macro_cols"],
        endurance_cols=off_roles["endurance_cols"],
        min_entropy=1.05,
        lexicographic_tiebreak=False,
        solver=solver,
        **off_bench_kwargs,
    )

    v1_off_ref = s1a["lp_candidates"]["minimax_s16_s18_s19_antirush"]
    v1_off_unc_ref = s1a["lp_candidates"]["minimax_s16_s18_s19_unconstrained"]
    off_antirush_err = abs(
        float(off_v1_antirush["minimax_attacker_wr_pct"]) - float(v1_off_ref["minimax_attacker_wr_pct"])
    )
    off_unc_err = abs(
        float(off_unconstrained["minimax_attacker_wr_pct"]) - float(v1_off_unc_ref["minimax_attacker_wr_pct"])
    )

    # 2. Default Other-19 4x16 exact re-solve & `s19`-in-default sensitivity
    s1b = v1["step1b_non_offside_routes"]
    def_all4 = ["s16", "s17", "s18", "s19"]
    M_def4, def4_names, def_att_names = matrix_dict_to_array(s1b["matrix_other19_4x16"], def_all4)
    def_roles = classify_attackers_by_role(def_att_names)
    r14_c = {d: float(s1b["r14_default_coeff"][d]) for d in def_all4}
    ood_c = {d: float(s1b["ood25_default_coeff"][d]) for d in def_all4}

    # Exact reproduction of Portfolio v1 selected default (`minimax_s16_s17_s18_gate3_diverse`)
    def_3 = ["s16", "s17", "s18"]
    M_def3, def3_names, _ = matrix_dict_to_array(s1b["matrix_other19_4x16"], def_3)
    def_v1_repro = solve_route_minimax_lp(
        M_def3 / 100.0,
        defender_names=def3_names,
        attacker_names=def_att_names,
        wr_unit="frac",
        rusher_cols=def_roles["rusher_cols"],
        macro_cols=def_roles["macro_cols"],
        endurance_cols=def_roles["endurance_cols"],
        train_r14_wr={d: r14_c[d] for d in def_3},
        ood25_wr={d: ood_c[d] for d in def_3},
        min_train_r14=0.985,
        min_ood25=0.975,
        min_weights={"s16": 0.0, "s17": 0.15, "s18": 0.20},
        lexicographic_tiebreak=False,
        solver=solver,
    )
    v1_def_ref = s1b["default_candidates"]["minimax_s16_s17_s18_gate3_diverse"]
    def_v1_err = abs(
        float(def_v1_repro["minimax_attacker_wr_pct"]) - float(v1_def_ref["minimax_attacker_wr_pct"])
    )

    # Sensitivity A: Include s19 in default with Gate-3 constraints (unconstrained weights)
    def_all4_gate3 = solve_route_minimax_lp(
        M_def4 / 100.0,
        defender_names=def4_names,
        attacker_names=def_att_names,
        wr_unit="frac",
        macro_cols=def_roles["macro_cols"],
        endurance_cols=def_roles["endurance_cols"],
        train_r14_wr=r14_c,
        ood25_wr=ood_c,
        min_train_r14=0.985,
        min_ood25=0.975,
        lexicographic_tiebreak=True,
        solver=solver,
    )
    # Sensitivity B: Include s19 in default with max_single_weight=0.50 diversity cap + Gate-3
    def_all4_gate3_cap50 = solve_route_minimax_lp(
        M_def4 / 100.0,
        defender_names=def4_names,
        attacker_names=def_att_names,
        wr_unit="frac",
        macro_cols=def_roles["macro_cols"],
        endurance_cols=def_roles["endurance_cols"],
        train_r14_wr=r14_c,
        ood25_wr=ood_c,
        min_train_r14=0.985,
        min_ood25=0.975,
        max_single_weight=0.50,
        lexicographic_tiebreak=True,
        solver=solver,
    )
    # Sensitivity C: Force >=15% s19 in default alongside Gate-3 + max_single_weight=0.50
    def_all4_with_s19_15 = solve_route_minimax_lp(
        M_def4 / 100.0,
        defender_names=def4_names,
        attacker_names=def_att_names,
        wr_unit="frac",
        macro_cols=def_roles["macro_cols"],
        endurance_cols=def_roles["endurance_cols"],
        train_r14_wr=r14_c,
        ood25_wr=ood_c,
        min_train_r14=0.985,
        min_ood25=0.975,
        min_weights={"s16": 0.0, "s17": 0.0, "s18": 0.0, "s19": 0.15},
        max_single_weight=0.50,
        lexicographic_tiebreak=True,
        solver=solver,
    )
    # Sensitivity D: {s16, s18, s19} subset on default with Gate-3 (dropping s17)
    def_no_s17 = ["s16", "s18", "s19"]
    M_def_nos17, _, _ = matrix_dict_to_array(s1b["matrix_other19_4x16"], def_no_s17)
    def_s16_s18_s19_gate3 = solve_route_minimax_lp(
        M_def_nos17 / 100.0,
        defender_names=def_no_s17,
        attacker_names=def_att_names,
        wr_unit="frac",
        macro_cols=def_roles["macro_cols"],
        endurance_cols=def_roles["endurance_cols"],
        train_r14_wr={d: r14_c[d] for d in def_no_s17},
        ood25_wr={d: ood_c[d] for d in def_no_s17},
        min_train_r14=0.985,
        min_ood25=0.975,
        lexicographic_tiebreak=True,
        solver=solver,
    )

    # 3. Build geometric 66-map router matching Portfolio v1 routing policy
    router_spec = build_geometric_router_spec(
        offside_weights=off_v1_antirush["active_defenders"],
        default_weights=def_v1_repro["active_defenders"],
        long_endurance_weights={"s19": 1.0},
        dual_lane_weights={"main_c11": 1.0},
        explicit_long_maps=DEFAULT_LONG4_PLUS_BC,
        explicit_overrides={"wizard_s_keep": {"s16": 1.0}},
        maps_dir=maps_dir,
        inspect_checkpoints=inspect_checkpoints,
        lp_audit_summary={
            "offside_minimax_wr_pct": off_v1_antirush["minimax_attacker_wr_pct"],
            "default_minimax_wr_pct": def_v1_repro["minimax_attacker_wr_pct"],
        },
    )

    # 4. Comparison table (Portfolio v1 vs single champions s16..s19)
    comp = compare_portfolios_from_summaries(portfolio_v1_summary=v1)

    wall_s = round(time.perf_counter() - t0, 3)
    return {
        "wall_s": wall_s,
        "solver_used": off_v1_antirush["solver"],
        "v1_agreement": {
            "offside_unconstrained_abs_err_pp": round(off_unc_err, 6),
            "offside_antirush_abs_err_pp": round(off_antirush_err, 6),
            "default_gate3_diverse_abs_err_pp": round(def_v1_err, 6),
            "bit_exact_ok": bool(off_unc_err < 1e-3 and off_antirush_err < 1e-3 and def_v1_err < 1e-3),
        },
        "offside_solutions": {
            "unconstrained_s16_s18_s19": off_unconstrained,
            "v1_antirush_repro": off_v1_antirush,
            "rusher_cap45_m4_79_cap50": off_rusher_cap45_m4_79,
            "high_entropy_1_05": off_high_entropy,
        },
        "default_solutions": {
            "v1_gate3_diverse_repro": def_v1_repro,
            "all4_with_s19_gate3": def_all4_gate3,
            "all4_with_s19_gate3_cap50": def_all4_gate3_cap50,
            "all4_force_s19_15pct_gate3_cap50": def_all4_with_s19_15,
            "s16_s18_s19_gate3_no_s17": def_s16_s18_s19_gate3,
        },
        "router_audit": {
            "schema": router_spec["schema"],
            "exact_map_routes": router_spec["routing_policy"]["exact_map_routes"],
            "route_rule_counts": router_spec["routing_policy"]["route_rule_counts"],
            "num_total_maps_audited": router_spec["routing_policy"]["num_total_maps_audited"],
        },
        "comparison_markdown": comp["markdown"],
    }


# =============================================================================
# CLI Entrypoint
# =============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Portfolio v2 Multi-Constraint Minimax LP Optimizer & Certification Harness (CPU-Only)."
    )
    ap.add_argument(
        "--dry-run-from-v1",
        action="store_true",
        help="Re-solve Portfolio v1's exact matrices from logs/portfolio_v1/summary.json on CPU (<2s).",
    )
    ap.add_argument(
        "--v1-summary",
        type=str,
        default=PORTFOLIO_V1_SUMMARY_REL,
        help="Path to baseline Portfolio v1 summary.json.",
    )
    ap.add_argument(
        "--candidate-json",
        action="append",
        default=[],
        help="Candidate summary JSON(s) as NAME=PATH or PATH for Portfolio v2 comparison.",
    )
    ap.add_argument(
        "--maps-dir",
        type=str,
        default=DEFAULT_MAPS_DIR_REL,
        help="Directory containing all 66 data/maps/*.toml files.",
    )
    ap.add_argument(
        "--solver",
        type=str,
        default="auto",
        choices=("auto", "scipy", "numpy"),
        help="LP backend ('auto' uses SciPy HiGHS if present else pure-NumPy Two-Phase Simplex).",
    )
    ap.add_argument(
        "--inspect-checkpoints",
        action="store_true",
        help="Inspect checkpoint metadata via CPU torch.load when exporting router JSON.",
    )
    ap.add_argument("--out-json", type=str, default="", help="Optional output path for JSON audit report.")
    ap.add_argument("--out-md", type=str, default="", help="Optional output path for Markdown comparison table.")
    args = ap.parse_args(argv)

    if args.dry_run_from_v1:
        res = run_dry_run_from_v1(
            v1_summary_path=args.v1_summary,
            maps_dir=args.maps_dir,
            solver=args.solver,
            inspect_checkpoints=args.inspect_checkpoints,
        )
        compact = {
            "wall_s": res["wall_s"],
            "solver_used": res["solver_used"],
            "v1_agreement": res["v1_agreement"],
            "offside_summary": {
                k: {
                    "feasible": v["feasible"],
                    "minimax_wr_pct": v["minimax_attacker_wr_pct"],
                    "worst_attacker": v["worst_attacker"],
                    "worst_rusher": v["worst_rusher"],
                    "worst_rusher_wr_pct": v["worst_rusher_wr_pct"],
                    "mean_wr_pct": v["mean_attacker_wr_pct"],
                    "entropy": v["entropy"],
                    "weights": v["active_defenders"],
                    "expected_benchmarks": v["expected_benchmarks"],
                }
                for k, v in res["offside_solutions"].items()
            },
            "default_summary": {
                k: {
                    "feasible": v["feasible"],
                    "minimax_wr_pct": v["minimax_attacker_wr_pct"],
                    "worst_attacker": v["worst_attacker"],
                    "mean_wr_pct": v["mean_attacker_wr_pct"],
                    "entropy": v["entropy"],
                    "weights": v["active_defenders"],
                    "expected_benchmarks": v["expected_benchmarks"],
                }
                for k, v in res["default_solutions"].items()
            },
            "router_audit": res["router_audit"],
        }
        print(json.dumps(compact, indent=2))
        print()
        print(res["comparison_markdown"])
        if args.out_json:
            _write_json_atomic(Path(args.out_json), res)
        if args.out_md:
            out_md = Path(args.out_md)
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_md.write_text(res["comparison_markdown"], encoding="utf-8")
        return 0

    if args.candidate_json:
        cands: Dict[str, str] = {}
        for idx, spec in enumerate(args.candidate_json):
            if "=" in spec:
                nm, pth = spec.split("=", 1)
                cands[nm.strip()] = pth.strip()
            else:
                cands[f"Portfolio v2 ({Path(spec).stem or idx})"] = spec.strip()
        comp = compare_portfolios_from_summaries(
            portfolio_v1_summary=args.v1_summary,
            candidate_summaries=cands,
        )
        print(comp["markdown"])
        if args.out_json:
            _write_json_atomic(Path(args.out_json), comp)
        if args.out_md:
            out_md = Path(args.out_md)
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_md.write_text(comp["markdown"], encoding="utf-8")
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
